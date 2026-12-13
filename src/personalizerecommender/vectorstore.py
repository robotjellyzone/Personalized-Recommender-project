"""Qdrant vector store used by the PersonalizeRecommender retrieval-augmented copilot.

The vector database stores policy chunks, article metadata and privacy-safe
aggregate event summaries. User-level event identifiers are never indexed.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

class QdrantVectorStore:
  """Qdrant adapter with lazy SentenceTransformer loading.

  Parameters are injectable so the adapter can be unit-tested without a live
  Qdrant process or downloading the embedding model.
  """
  def __init__(
    self,
    url: str = "http://localhost:6333",
    collection: str = "personalizerecommender-rag",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    api_key: str | None = None,
    timeout: float = 120.0,
    *,
    client: Any | None = None,
    embedder: Any | None = None,
  ) -> None:
    self.url = url.rstrip("/")
    self.collection = collection
    self.embedding_model_name = embedding_model
    self.api_key = api_key
    self.timeout = timeout
    self._client = client
    self._embedder = embedder
    self._vector_size: int | None = None

  @property
  def client(self):
    if self._client is None:
      try:
        from qdrant_client import QdrantClient
      except ImportError as exc:
        raise RuntimeError(
            "Qdrant client is unavailable. Install `pip install -e '.[llm]'`."
        ) from exc
      self._client = QdrantClient(
        url=self.url,
        api_key=self.api_key,
        timeout=self.timeout,
      )
    return self._client

  @property
  def embedder(self):
    if self._embedder is None:
      try:
        from sentence_transformers import SentenceTransformer
      except ImportError as exc:
        raise RuntimeError(
          "SentenceTransformers is unavailable. Install `pip install -e '.[llm]'`."
        ) from exc
      self._embedder = SentenceTransformer(self.embedding_model_name)
    return self._embedder

  def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
    
    clean_texts = [str(text).strip() for text in texts]
    if not clean_texts or any(not text for text in clean_texts):
      raise ValueError("texts must contain non-empty strings")

    vectors = self.embedder.encode(
      clean_texts,
      batch_size = 64,
      show_progress_bar = False,
      convert_to_numpy = True,
      normalize_embeddings = True,
    )

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(clean_texts):
      raise ValueError("Embedding model returned an invalid matrix shape")
    if not np.isfinite(vectors).all():
      raise ValueError("Embedding model returned NaN or infinite values")
    if np.any(np.linalg.norm(vectors, axis=1) == 0):
      raise ValueError("Embedding model returned a zero vector")
    return vectors

  def ensure_collection(self, vector_size: int | None = None) -> None:
    """Create the collection on first ingestion; reject dimension drift."""
    try:
      from qdrant_client.models import Distance, VectorParams
    except ImportError as exc:
      raise RuntimeError(
        "Qdrant client is unavailable. Install `pip install -e '.[llm]'`."
      ) from exc

    if vector_size is None:
      vector_size = int(self.embed_texts(["dimension probe"]).shape[1])

    self._vector_size = vector_size

    if self.client.collection_exists(self.collection):
      info = self.client.get_collection(self.collection)
      vectors = info.config.params.vectors
      existing_size = getattr(vectors, "size", None)
      if existing_size is None:
        raise RuntimeError(
          f"Collection {self.collection!r} uses named vectors; this adapter expects one dense vector."
        )
      if int(existing_size) != self._vector_size:
        raise ValueError(
          f"Qdrant collection dimension mismatch: existing={existing_size}, "
          f"requested={self._vector_size}. Recreate the collection after checking the model."
        )
      return

    self.client.create_collection(
      collection_name=self.collection,
      vectors_config=VectorParams(
        size=self._vector_size,
        distance=Distance.COSINE,
      ),
    )
    logger.info(
      "qdrant_collection_created",
      extra={"collection": self.collection, "vector_size": self._vector_size},
    )

  def recreate_collection(self, vector_size: int | None = None) -> None:
    if self.client.collection_exists(self.collection):
      self.client.delete_collection(self.collection)
    self.ensure_collection(vector_size=vector_size)

  def _upsert_points(self, points: list[Any]) -> None:
    from qdrant_client.http.exceptions import ResponseHandlingException

    for attempt in range(3):
      try:
        self.client.upsert(
          collection_name=self.collection,
          points=points,
          wait=True,
        )
        return
      except ResponseHandlingException:
        if attempt == 2:
          raise
        delay = 0.5 * (2**attempt)
        logger.warning(
          "qdrant_upsert_response_retrying",
          extra={"collection": self.collection, "attempt": attempt + 1},
        )
        time.sleep(delay)

  @staticmethod
  def _point_id(document: dict[str, Any], collection: str) -> str:
    identity = "|".join(
      [
        collection,
        str(document.get("source_id", "unknown")),
        str(document.get("chunk_index", 0)),
      ]
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))

  def upsert_documents(
    self,
    documents: Sequence[dict[str, Any]],
    *,
    batch_size: int = 64,
  ) -> int:
    """Embed and upsert documents, returning the number of indexed chunks."""
    if not documents:
      return 0
    if batch_size < 1:
      raise ValueError("batch_size must be >= 1")

    try:
      from qdrant_client.models import PointStruct
    except ImportError as exc:
      raise RuntimeError(
        "Qdrant client is unavailable. Install `pip install -e '.[llm]'`."
      ) from exc

    total = 0
    collection_ready = False
    for offset in range(0, len(documents), batch_size):
      batch = list(documents[offset : offset + batch_size])
      texts = [str(row.get("text", "")).strip() for row in batch]
      vectors = self.embed_texts(texts)
      vector_size = int(vectors.shape[1])
      if not collection_ready:
        self.ensure_collection(vector_size=vector_size)
        collection_ready = True
      elif vector_size != self._vector_size:
        raise ValueError(
          f"Embedding dimension changed within ingestion: "
          f"expected={self._vector_size}, received={vector_size}"
      )

      points = []
      for row, vector in zip(batch, vectors, strict=True):
        if not row.get("source_id"):
          raise ValueError("Every RAG document must have source_id")
        payload = {
          key: value
          for key, value in row.items()
          if key != "text" and value is not None
        }
        payload["text"] = row["text"]
        points.append(
          PointStruct(
            id=self._point_id(row, self.collection),
            vector=vector.tolist(),
            payload=payload,
          )
        )
      self._upsert_points(points)
      
      total += len(points)

    if total:
      from .monitoring import RAG_DOCUMENTS_INGESTED

      RAG_DOCUMENTS_INGESTED.inc(total)

    return total

  def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Return the highest cosine-similarity documents with their metadata."""
    if not query or not query.strip():
      raise ValueError("query must not be empty")
    if limit < 1 or limit > 100:
      raise ValueError("limit must be between 1 and 100")
    
    import time

    from .monitoring import RAG_RETRIEVAL_LATENCY, RAG_RETRIEVAL_TOTAL

    started = time.perf_counter()
    status = "error"

    try:

      if not self.client.collection_exists(self.collection):
        raise RuntimeError(
          f"Qdrant collection {self.collection!r} does not exist. "
          "Run scripts/ops/ingest_rag_documents.py first."
        )

      vector = self.embed_texts([query])[0].tolist()
      
      response = self.client.query_points(
          collection_name=self.collection,
          query=vector,
          limit=limit,
          with_payload=True,
      )

      results = []
      for point in response.points:
        payload = dict(point.payload or {})
        results.append(
          {
            "text": str(payload.pop("text", "")),
            "score": float(point.score),
            **payload,
          }
        )
      status = "success"
      return results
    finally:
      RAG_RETRIEVAL_TOTAL.labels(status=status).inc()
      RAG_RETRIEVAL_LATENCY.observe(time.perf_counter() - started)
      
  def count(self) -> int:
    if not self.client.collection_exists(self.collection):
      return 0
    return int(
      self.client.count(collection_name=self.collection, exact=True).count
    )

  def health(self) -> bool:
    try:
      self.client.get_collections()
      return True
    except Exception as exc:  # noqa: BLE001 - health maps any Qdrant client failure to unavailable.
      logger.debug(
        "qdrant_health_check_failed",
        extra={"error_type": type(exc).__name__},
      )
      return False

  def close(self) -> None:
    if self._client is not None and hasattr(self._client, "close"):
      self._client.close()


# Backward compatibility with the Stage 10 prototype name.
QdrantPolicyStore = QdrantVectorStore
