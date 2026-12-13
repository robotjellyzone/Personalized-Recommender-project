from __future__ import annotations

import numpy as np
import pandas as pd

from dataclasses import dataclass
from pathlib import Path
import json

@dataclass
class TwoTowerArtifactModel:
  """Inference-only view of the saved Notebook 04 two-tower artifacts."""

  user_embeddings: np.ndarray
  item_embeddings: np.ndarray
  user_to_idx: dict[str, int]
  item_to_idx: dict[str, int]
  metadata: dict

  @classmethod
  def load(cls, models_dir: str | Path, data_dir: str | Path) -> "TwoTowerArtifactModel":
    models = Path(models_dir)
    data = Path(data_dir)

    user_embeddings = np.asarray(
      np.load(models / "user_embeddings.npy"),
      dtype=np.float32
    )

    item_embeddings = np.asarray(
      np.load(models / "item_embeddings.npy"),
      dtype=np.float32,
    )

    user_to_idx = {
      str(k): int(v)
      for k, v in json.loads(
        (data / "processed/user_to_idx.json").read_text(encoding = "utf-8")
      ).items()
    }

    item_to_idx = {
      str(k): int(v)
      for k, v in json.loads(
        (data / "processed/item_to_idx.json").read_text(encoding="utf-8")
      ).items()
    }

    metadata_path = models / "two_tower_metadata.json"

    metadata = (
      json.loads(metadata_path.read_text(encoding="utf-8"))
      if metadata_path.exists()
      else {}
    )

    instance = cls(
      user_embeddings=user_embeddings,
      item_embeddings=item_embeddings,
      user_to_idx=user_to_idx,
      item_to_idx=item_to_idx,
      metadata=metadata,
    )

    instance.validate()

    return instance

  def validate(self) -> None:
    if self.user_embeddings.ndim != 2 or self.item_embeddings.ndim != 2:
      raise ValueError("Saved embeddings must be 2D")
    if self.user_embeddings.shape[0] != len(self.user_to_idx):
      raise ValueError("user embedding rows do not match user_to_idx")
    if self.item_embeddings.shape[0] != len(self.item_to_idx):
      raise ValueError("item embedding rows do not match item_to_idx")
    if self.user_embeddings.shape[1] != self.item_embeddings.shape[1]:
      raise ValueError("User/item embedding dimensions differ")
    if not np.isfinite(self.user_embeddings).all():
      raise ValueError("user_embeddings contain NaN/Inf")
    if not np.isfinite(self.item_embeddings).all():
      raise ValueError("item_embeddings contain NaN/Inf")

  @property
  def embedding_dimension(self) -> int:
    return int(self.item_embeddings.shape[1])

  def score_user(self, user_id: str) -> np.ndarray:
    if user_id not in self.user_to_idx:
      raise KeyError(f"Unknown user_id: {user_id}")

    vector = self.user_embeddings[self.user_to_idx[user_id]].astype(np.float32)
    item_vectors = self.item_embeddings.astype(np.float32)

    user_norm = np.linalg.norm(vector)
    item_norm = np.linalg.norm(item_vectors, axis=1)

    if user_norm == 0 or np.any(item_norm == 0):
      raise ValueError("Cannot normalize zero-norm embeddings")

    user_vector = vector / user_norm
    item_vectors = item_vectors / item_norm[:, None]

    return item_vectors @ user_vector

  def score_interactions(self, interactions) -> np.ndarray:
    
    user_idx = np.asarray(interactions["user_idx"], dtype=np.int64)
    item_idx = np.asarray(interactions["item_idx"], dtype=np.int64)
    users = self.user_embeddings[user_idx].astype(np.float32)
    items = self.item_embeddings[item_idx].astype(np.float32)

    users /= np.linalg.norm(users, axis=1, keepdims=True)
    items /= np.linalg.norm(items, axis=1, keepdims=True)

    return np.sum(users * items, axis=1)


