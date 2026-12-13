from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import json

from .metrics import ann_vs_exact_recall, latency_summary, retrieval_recall_at_k


class BruteForceIndex:
  """Exact cosine-equivalent retrieval over the saved item embeddings."""

  def __init__(self, vectors: np.ndarray, ids: list[str] | None = None):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
      raise ValueError("vectors must be 2D")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
      raise ValueError("Zero-norm item vector found")
    self.vectors = vectors / norms
    self.ids = ids if ids is not None else [str(i) for i in range(len(vectors))]

  def search(self, query: np.ndarray, k: int):
    # converting to numpy array
    q = np.asarray(query, dtype=np.float32).reshape(1, -1)

    # calculating vector query's length
    norm = np.linalg.norm(q)
    if norm == 0:
      raise ValueError("Zero-norm query vector")
    # normalize it - to make it of length 1
    q = q / norm
    # cosine similarity to find k most similar query - by comparing query against every stored vector
    scores = self.vectors @ q[0]
    # taking k within number of vectors
    k = min(int(k), len(scores))
    # finding top k vectors
    indices = np.argpartition(-scores, k - 1)[:k]
    # sorting k results
    indices = indices[np.argsort(-scores[indices], kind="stable")]
    # returning ids and scores
    return [(self.ids[int(i)], float(scores[i])) for i in indices]


class FaissIndex:
  """Load an already-built FAISS index from Notebook 05."""

  def __init__(self, path: str | Path, ids: list[str]):
    try:
      import faiss
    except ImportError as exc:
      raise RuntimeError(
            "FAISS is required to load the saved ANN artifacts. "
            "Install faiss-cpu."
      ) from exc
    
    path = Path(path)
    if not path.exists():
      raise FileNotFoundError(path)
    
    self.faiss = faiss
    self.path = path
    self.ids = ids
    self.index = faiss.read_index(str(path))
    self.ids = list(ids)
    if self.index.ntotal != len(self.ids):
      raise ValueError(
        f"FAISS index size {self.index.ntotal} != ID count {len(self.ids)}"
      )
    
    if hasattr(self.index, "hnsw"):
      self.index.hnsw.efSearch = getattr(self.index.hnsw, "efSearch", 64)


  def set_ef_search(self, value: int) -> None:
    if hasattr(self.index, "hnsw"):
      self.index.hnsw.efSearch = int(value)


  def search(self, query: np.ndarray, k: int):
    q = np.asarray(query, dtype=np.float32).reshape(1, -1).copy()
    norm = np.linalg.norm(q)
    if norm == 0:
      raise ValueError("Zero-norm query vector")
    q /= norm
    k = min(int(k), int(self.index.ntotal))
    scores, indices = self.index.search(q, k)
    result = []
    for idx, score in zip(indices[0], scores[0]):
      if idx < 0:
        continue
      result.append((self.ids[int(idx)], float(score)))
    return result


@dataclass(frozen=True)
class ANNBenchmarkResult:
  brute_force: dict[str, float]
  faiss_hnsw: dict[str, float]
  p50_speedup: float
  p95_speedup: float
  ann_vs_exact_recall_at_100: float
  faiss_test_recall_at_100: float | None = None
  brute_force_test_recall_at_100: float | None = None

  def to_dict(self) -> dict:
      return {
          "brute_force": self.brute_force,
          "faiss_hnsw": self.faiss_hnsw,
          "p50_speedup": self.p50_speedup,
          "p95_speedup": self.p95_speedup,
          "ann_vs_exact_recall_at_100": self.ann_vs_exact_recall_at_100,
          "faiss_test_recall_at_100": self.faiss_test_recall_at_100,
          "brute_force_test_recall_at_100": self.brute_force_test_recall_at_100,
      }


def benchmark_indices(
  brute_force: BruteForceIndex,
  faiss_hnsw: FaissIndex,
  user_embeddings: np.ndarray,
  benchmark_user_indices: list[int],
  k: int = 100,
) -> tuple[dict[str, float], dict[str, float]]:
  bf_latencies = []
  faiss_latencies = []

  for user_idx in benchmark_user_indices:
    query = user_embeddings[int(user_idx)]

    start = time.perf_counter()
    brute_force.search(query, k)
    bf_latencies.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    faiss_hnsw.search(query, k)
    faiss_latencies.append((time.perf_counter() - start) * 1000)

  return latency_summary(bf_latencies), latency_summary(faiss_latencies)


def evaluate_saved_retrieval_artifacts(
    models_dir: str | Path,
    data_dir: str | Path,
    user_indices_for_benchmark: list[int],
    k: int = 100,
    ef_search: int = 64,
) -> dict:
  """Benchmark the exact same saved vectors/indexes produced by Notebook 05."""
  models = Path(models_dir)
  data = Path(data_dir)

  item_embeddings = np.asarray(np.load(models / "item_embeddings.npy"), dtype=np.float32)
  user_embeddings = np.asarray(np.load(models / "user_embeddings.npy"), dtype=np.float32)
  item_map = __import__("json").loads(
      (data / "processed/item_to_idx.json").read_text(encoding="utf-8")
  )
  idx_to_item = {int(v): str(k) for k, v in item_map.items()}
  ids = [idx_to_item[i] for i in range(len(idx_to_item))]

  bf = BruteForceIndex(item_embeddings, ids=ids)
  ann = FaissIndex(models / "faiss" / "items_hnsw_ip.faiss", ids=ids)
  ann.set_ef_search(ef_search)

  bf_latency, ann_latency = benchmark_indices(
    bf,
    ann,
    user_embeddings,
    user_indices_for_benchmark,
    k=k,
  )

  exact_by_user = {}
  ann_by_user = {}
  for user_idx in user_indices_for_benchmark:
      query = user_embeddings[int(user_idx)]
      exact_by_user[int(user_idx)] = [
        int(item_map[news_id])
        for news_id, _ in bf.search(query, k)
      ]
      ann_by_user[int(user_idx)] = [
        int(item_map[news_id])
        for news_id, _ in ann.search(query, k)
      ]

  return {
    "top_k": k,
    "faiss": {
      "index": "HNSWFlat",
      "efSearch": ef_search,
      "items": int(ann.index.ntotal),
      "embedding_dimension": int(item_embeddings.shape[1]),
    },
    "latency_ms": {
      "brute_force": bf_latency,
      "faiss_hnsw": ann_latency,
    },
    "speedup": {
      "p50": float(bf_latency["p50_ms"] / ann_latency["p50_ms"]),
      "p95": float(bf_latency["p95_ms"] / ann_latency["p95_ms"]),
    },
    "ann_vs_exact_recall_at_100": float(
      ann_vs_exact_recall(exact_by_user, ann_by_user)
    ),
    "benchmark_users": len(user_indices_for_benchmark),
  }





























