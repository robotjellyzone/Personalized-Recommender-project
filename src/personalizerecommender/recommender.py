from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .ann import BruteForceIndex, FaissIndex
from .cold_start import ColdStartConfig, ColdStartRecommender
from .model import TwoTowerArtifactModel


class Recommender:
  """
  Online recommendation facade.

  Warm user:
      precomputed two-tower user embedding -> item embeddings -> ranking

  New user: (Cold-Start)
      popularity + exploration from ColdStartRecommender

  New article: (Cold-Start)
      SentenceTransformer embedding -> content retrieval ->
      content similarity + popularity hybrid ranking
  """
  def __init__(
      self, 
      artifacts: str | Path, 
      models_dir: str | Path | None = None, 
      data_dir: str | Path | None = None,
  ) -> None :
    self.artifacts_path = Path(artifacts)
    project_root = self.artifacts_path.parent.parent
    self.data_path = Path(data_dir) if data_dir else project_root / "data"
    self.models_path = Path(models_dir) if models_dir else project_root / "models"

    if not (self.models_path / "user_embeddings.npy").exists():
      if (self.artifacts_path / "user_embeddings.npy").exists():
          self.models_path = self.artifacts_path
      else:
          raise FileNotFoundError(
              f"Could not find user_embeddings.npy in {self.models_path} "
              f"or {self.artifacts_path}"
          )

    self.model = TwoTowerArtifactModel.load(
      self.models_path,
      self.data_path,
    )

    self.news = pd.read_parquet(self.data_path / "processed/news.parquet").copy()
    self.news["news_id"] = self.news["news_id"].astype(str)
    self.idx_to_item = {
        int(idx): news_id
        for news_id, idx in self.model.item_to_idx.items()
    }

    required_faiss = self.models_path / "faiss" / "items_hnsw_ip.faiss"
    flat_faiss = self.models_path / "faiss" / "items_flat_ip.faiss"
    retrieval: FaissIndex | BruteForceIndex | None = None
    self._retrieval_mode = "brute_force"

    ids = [self.idx_to_item[i] for i in range(len(self.idx_to_item))]

    try:
      if required_faiss.exists():
          retrieval = FaissIndex(required_faiss, ids=ids)
          self._retrieval_mode = "faiss_hnsw"
      elif flat_faiss.exists():
          retrieval = FaissIndex(flat_faiss, ids=ids)
          self._retrieval_mode = "faiss_flat"
    except RuntimeError:
      # FAISS is optional at import time; fall back to exact NumPy search.
      retrieval = None

    if retrieval is None:
      retrieval = BruteForceIndex(
          self.model.item_embeddings,
          ids=ids,
      )
    self._retrieval: FaissIndex | BruteForceIndex = retrieval

    train_interactions = pd.read_parquet(self.data_path / "processed/train_interactions.parquet")

    self.cold_start_recommender = ColdStartRecommender(
      self.news,
      train_interactions,
      self.models_path,
      config=ColdStartConfig(
          exploration_ratio=0.20,
          content_weight=0.80,
          popularity_weight=0.20,
          seed=42,
          content_model_name="sentence-transformers/all-MiniLM-L6-v2",
          embedding_batch_size=64,
          content_top_k=10,
          max_recommendation_k=100,
      ),
    )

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

    self.news_lookup = (
      self.news.set_index("news_id")[metadata_columns].to_dict(orient="index")
      if metadata_columns
      else {}
    )

  def recommend_new_user(
    self,
    k: int = 10,
    exclude: set[str] | None = None,
  ) -> list[dict[str, Any]]:
    
    return self.cold_start_recommender.recommend_new_user(
      k=k,
      exclude=exclude,
    )

  def recommend(
    self,
    user_id: str,
    k: int = 10,
    exclude: set[str] | None = None,
  ) -> list[dict[str, Any]]:
    
    k = max(1, min(int(k), 100))
    excluded = {str(item) for item in (exclude or set())}

    if user_id not in self.model.user_to_idx:
      return self.recommend_new_user(k=k, exclude=excluded)

    user_idx = self.model.user_to_idx[user_id]
    user_vector = self.model.user_embeddings[user_idx]
    search_k = min(
        self.model.item_embeddings.shape[0],
        max(k + len(excluded), k),
    )
    results = self._retrieval.search(user_vector, search_k)

    output: list[dict[str, Any]] = []
    for news_id, score in results:
      if news_id in excluded:
        continue
      row: dict[str, Any] = {
        "news_id": news_id,
        "score": float(score),
        "recommendation_reason": "two_tower",
      }
      for key, value in self.news_lookup.get(news_id, {}).items():
        row[key] = value
      output.append(row)
      if len(output) >= k:
        break

    for rank, row in enumerate(output, start=1):
        row["rank"] = rank
    
    return output


  def recommend_new_article(
    self,
    title: str,
    category: str = "",
    k: int = 10,
  ) -> list[dict[str, Any]]:
    return self.cold_start_recommender.recommend_new_article(
      title=title,
      category=category,
      k=k,
    )


  def recommend_similar_item(
    self,
    news_id: str,
    k: int = 10,
  ) -> list[dict[str, Any]]:
    return self.cold_start_recommender.recommend_similar_item(
      news_id=news_id,
      k=k,
    )

  def cold_start(
    self,
    user_id: str | None = None,
    new_article: dict[str, Any] | None = None,
    k: int = 10,
  ) -> list[dict[str, Any]]:

    if new_article is not None:
      return self.recommend_new_article(
        title=str(new_article.get("title", "")),
        category=str(new_article.get("category", "")),
        k = k,
      )

    return self.recommend_new_user(k=k) if user_id is None else self.recommend(user_id, k=k)

  def profile(self, user_id: str) -> dict[str, Any]:
    
    if user_id not in self.model.user_to_idx:
      return {
        "user_id": user_id,
        "known_user": False,
        "history": [],
      }

    history_path = self.data_path / "processed/train_history.parquet"
    history = pd.read_parquet(history_path)
    user_idx = self.model.user_to_idx[user_id]

    candidates = history[
      history["user_idx"].eq(user_idx)
      if "user_idx" in history.columns
      else history["user_id"].astype(str).eq(str(user_id))
    ].copy()

    if "news_id" in candidates.columns:
      ids = candidates["news_id"].astype(str).tolist()
    elif "history" in candidates.columns:
      ids = []
      for value in candidates["history"].fillna(""):
        ids.extend([x for x in str(value).split() if x])
    else:
        ids = []

    return {
      "user_id": user_id,
      "known_user": True,
      "history_count": len(ids),
      "history": ids[-50:],
      "retrieval_mode": self._retrieval_mode,
    }

    



    




