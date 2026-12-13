from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any

import numpy as np
import pandas as pd

from .preprocessing import build_content_text, build_item_popularity

@dataclass(frozen=True)
class ColdStartConfig:
  """Exactly the main Notebook 06 cold-start parameters."""

  exploration_ratio: float = 0.20
  content_weight: float = 0.80
  popularity_weight: float = 0.20
  seed: int = 42
  content_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
  embedding_batch_size: int = 64
  content_top_k: int = 10
  max_recommendation_k: int = 100
  cache_dir: str | None = None

  def __post_init__(self) -> None:
    if not 0.0 <= self.exploration_ratio <= 1.0:
      raise ValueError("exploration_ratio must be between 0 and 1")
    if not 0.0 <= self.content_weight <= 1.0:
      raise ValueError("content_weight must be between 0 and 1")
    if not np.isclose(self.content_weight + self.popularity_weight, 1.0):
      raise ValueError("content_weight + popularity_weight must equal 1.0")
    if self.embedding_batch_size <= 0:
      raise ValueError("embedding_batch_size must be positive")
    if self.content_top_k <= 0:
      raise ValueError("content_top_k must be positive")
    if self.max_recommendation_k <= 0:
      raise ValueError("max_recommendation_k must be positive")


class ColdStartRecommender:
  """
  Notebook 06 cold-start implementation.

  New user:
      popularity + exploration

  New article:
      SentenceTransformer(all-MiniLM-L6-v2) query/content embedding
      -> FAISS cosine-equivalent similarity search - saved FAISS content index
      -> content similarity + popularity hybrid score

  The SentenceTransformer model and FAISS content index are loaded lazily.
  This keeps normal warm-user serving and CI lightweight until a cold-item
  request actually needs semantic encoding.
  
  Important: the catalog content embeddings and FAISS index are loaded from
  models/cold_start/ and are not rebuilt during serving.
  """

  def __init__(
      self, 
      news: pd.DataFrame, 
      train_interactions: pd.DataFrame,
      models_dir: str | Path,
      config: ColdStartConfig | None = None,
  ) -> None:

    self.config = config or ColdStartConfig()

    if "news_id" not in news.columns:
      raise ValueError("news data must contain news_id")

    self.news = news.copy().reset_index(drop=True)
    self.news["news_id"] = self.news["news_id"].astype(str)

    if self.news["news_id"].duplicated().any():
      raise ValueError("Duplicate news_id values found")

    self.news_ids = self.news["news_id"].tolist()
    self.news_id_to_idx = {
      news_id: idx
      for idx, news_id in enumerate(self.news_ids)
    }

    self.models_dir = Path(models_dir)
    self.content_dir = self.models_dir / "cold_start"

    # Notebook 06 derives popularity from training clicks.
    self.popularity = build_item_popularity(train_interactions)
    self.popularity = self.popularity.set_index("news_id")

    # Lazy semantic model and FAISS index.
    self._content_model = None
    self._content_index = None
    self._content_embeddings: np.ndarray | None = None

    # Lazy resources: built only when recommend_new_article() or
    # recommend_similar_item() is called.
    #self._content_model = None
    #self._content_embeddings: np.ndarray | None = None
    #self._content_index = None

    #self._cache_dir = (
    #    Path(self.config.cache_dir)
    #    if self.config.cache_dir
    #    else None
    #)

  # New User: Popularity + Exploration
  def recommend_new_user(self, k: int = 10, exclude : set[str] | None = None) -> list[dict]:
    """
    New-User strategy:

    - reserve approximately 20% of slots for exploration
    - fill the rest with the most popular items
    - sample exploration deterministically for reproducibility
    """

    k = max(1, min(int(k), self.config.max_recommendation_k))
    excluded = {str(item) for item in (exclude or set())}

    candidates = self.news[["news_id"]].copy()
    candidates["click_count"] = candidates["news_id"].map(self.popularity["click_count"]).fillna(0.0)
    max_count = float(candidates["click_count"].max())
    candidates["popularity_score"] = (
      candidates["click_count"] / max_count if max_count > 0 else 0.0
    )

    candidates = candidates[
      ~candidates["news_id"].isin(excluded)
    ].copy()

    if candidates.empty:
      return []

    exploration_k = (
      max(1, int(round(k * self.config.exploration_ratio)))
      if k > 1 and self.config.exploration_ratio > 0
      else 0
    )
    exploration_k = min(exploration_k, max(0, k - 1))
    popular_k = k - exploration_k

    popular = candidates.sort_values(["popularity_score","news_id"], ascending=[False,True], kind="stable").head(popular_k).copy()

    popular["recommendation_reason"] = "popular_content"

    popular_ids = set(popular["news_id"])
    remaining = candidates[~candidates["news_id"].isin(popular_ids)].copy()

    if exploration_k > 0 and not remaining.empty:
      rng = np.random.default_rng(self.config.seed)
      sample_size = min(exploration_k, len(remaining))
      sampled_indices = rng.choice(remaining.index.to_numpy(), size = sample_size, replace=False)
      exploration = remaining.loc[sampled_indices].copy()
      exploration["recommendation_reason"] = "exploration"
    else:
      exploration = remaining.iloc[0:0].copy()

    result = pd.concat([popular, exploration], ignore_index=True).drop_duplicates("news_id")

    result = result.head(k).copy()
    result["rank"] = np.arange(1, len(result) + 1)
    result["score"] = result["popularity_score"].astype(float)
    result["recommendation_reason"] = np.where(result.index < len(popular), "popular_content", "exploration")

    return self._attach_metadata(result)

  # Sentence Transformer Content Representation
  # New article: SentenceTransformer + saved FAISS content index
  @staticmethod
  def _context_text(article: dict[str, Any]) -> str:
    # concatenating all the required text into one
    category = str(article.get("category", "") or "")
    title = str(article.get("title", "") or "")
    return f"{category} {title}".strip()

  def _load_content_resources(self):
    """Loading saved embeddings and faiss index"""
    if self._content_embeddings is None:
      embeddings_path = (
          self.content_dir / "article_content_embeddings.npy"
      )
      if not embeddings_path.exists():
          raise FileNotFoundError(embeddings_path)
      self._content_embeddings = np.asarray(
          np.load(embeddings_path),
          dtype=np.float32,
      )
      if self._content_embeddings.ndim != 2:
          raise ValueError("article_content_embeddings.npy must be 2D")
      if self._content_embeddings.shape[0] != len(self.news):
          raise ValueError(
              "Content embedding rows must match news.parquet row order"
          )

    if self._content_index is None:
      try:
          import faiss
      except ImportError as exc:
          raise RuntimeError(
              "FAISS is required for Notebook 06 new-item retrieval. "
              "Install faiss-cpu."
          ) from exc
      index_path = self.content_dir / "article_content.faiss"
      if not index_path.exists():
          raise FileNotFoundError(index_path)
      self._content_index = faiss.read_index(str(index_path))
      if self._content_index.ntotal != len(self.news):
          raise ValueError(
              "Content FAISS index size must equal news catalog size"
          )
    return self._content_embeddings, self._content_index

  def _load_sentence_transformer(self):
    if self._content_model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "SentenceTransformer for new item cold-start retrieval requires the "
                "sentence-transformers package. Install with: "
                "pip install -e '.[llm]'"
            ) from exc

        self._content_model = SentenceTransformer(
            self.config.content_model_name
        )

    return self._content_model


  # New-item cold start: SentenceTransformer -> FAISS -> hybrid score
  def recommend_new_article(
      self, 
      title: str,
      category: str = "",
      k: int = 10,
  ) -> list[dict]:
    """
    Recommend existing articles similar to a brand-new article.

    The article has no interaction history. Its embedding is generated
    with all-MiniLM-L6-v2 and searched against the catalog content index.
    Final ranking uses:

      combined = content_weight * similarity
                  + popularity_weight * popularity_score
    """
    k = max(1, min(int(k), self.config.max_recommendation_k),)
    model = self._load_sentence_transformer()
    _, content_index = self._load_content_resources()

    query_text = self._context_text(
      {"title": title, "category": category}
    )

    embedding = model.encode(
      [query_text],
      batch_size=1,
      normalize_embeddings=True,
      show_progress_bar=False,
    )

    embedding = np.asarray(embedding, dtype=np.float32)
    similarity_scores, indices = content_index.search(embedding, k)

    result = pd.DataFrame(
      {
        "news_id": [self.news_ids[int(i)] for i in indices[0] if i >= 0],
        "content_similarity": [
            float(s) for i, s in zip(indices[0], similarity_scores[0]) if i >= 0
        ],
      }
    )
    if result.empty:
        return []

    popularity_map = self.popularity["popularity_score"].to_dict()
    result["popularity_score"] = result["news_id"].map(popularity_map).fillna(0.0)
    result["combined_score"] = (
        self.config.content_weight * result["content_similarity"]
        + self.config.popularity_weight * result["popularity_score"]
    )

    result = result.sort_values(
            "combined_score",
            ascending=False,
            kind="stable",
    ).head(k).reset_index(drop=True)

    result["score"] = result["combined_score"].astype(float)
    result["rank"] = np.arange(1, len(result) + 1)
    result["recommendation_reason"] = "content_similarity_plus_popularity"

    return self._attach_metadata(result)


    # Existing Item content similarity
  def recommend_similar_item(
    self, 
    news_id: str, 
    k: int = 10,
  ) -> list[dict]:
    """Recommend catalog neighbors for an existing article."""

    news_id = str(news_id)
    row = self.news[self.news["news_id"].eq(news_id)]
    if row.empty:
      raise KeyError(f"Unknown news_id: {news_id}")

    article = row.iloc[0]
    result = self.recommend_new_article(
        title=str(article.get("title", "")),
        category=str(article.get("category", "")),
        k=min(k + 1, self.config.max_recommendation_k),
    )

    return [x for x in result if x["news_id"] != news_id][:k]

  # helper func
  def _attach_metadata(self, result: pd.DataFrame) -> list[dict[str, Any]]:
    metadata_columns = [
      column
      for column in (
          "title",
          "category",
          "subcategory",
          "abstract",
          "url",
      )
      if column in self.news.columns
    ]
    if metadata_columns:
      metadata = self.news[["news_id"] + metadata_columns]
      result = result.merge(metadata, on="news_id", how="left")
    return result.to_dict(orient="records")


  def cold_start_metrics(self) -> dict[str, float | int | str]:
    """Metadata describing the configuration."""
    return {
      "exploration_ratio": self.config.exploration_ratio,
      "content_weight": self.config.content_weight,
      "popularity_weight": self.config.popularity_weight,
      "content_model_name": self.config.content_model_name,
      "catalog_size": len(self.news),
    }
    




    









  

    


