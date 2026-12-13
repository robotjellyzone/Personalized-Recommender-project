from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProcessedDataPaths:
  """Canonical paths produced by Notebooks 01-02."""

  root: Path

  @property
  def dataset_metadata(self) -> Path:
      return self.root / "processed/dataset_metadata.json"

  @property
  def user_to_idx(self) -> Path:
      return self.root / "processed/user_to_idx.json"

  @property
  def item_to_idx(self) -> Path:
      return self.root / "processed/item_to_idx.json"

  @property
  def news(self) -> Path:
      return self.root / "processed/news.parquet"

  @property
  def train_interactions(self) -> Path:
      return self.root / "processed/train_interactions.parquet"

  @property
  def validation_interactions(self) -> Path:
      return self.root / "processed/validation_interactions.parquet"

  @property
  def test_interactions(self) -> Path:
      return self.root / "processed/test_interactions.parquet"

  @property
  def train_history(self) -> Path:
      return self.root / "processed/train_history.parquet"

@dataclass
class ProcessedData:
  """Artifact bundle."""

  paths: ProcessedDataPaths
  metadata: dict
  user_to_idx: dict[str, int]
  item_to_idx: dict[str, int]
  news: pd.DataFrame
  train_interactions: pd.DataFrame
  validation_interactions: pd.DataFrame
  test_interactions: pd.DataFrame
  train_history: pd.DataFrame

def _read_json(path: Path) -> dict:
  if not path.exists():
      raise FileNotFoundError(path)
  payload = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(payload, dict):
      raise ValueError(f"Expected JSON object in {path}")
  return payload


def _read_parquet(path: Path) -> pd.DataFrame:
  if not path.exists():
      raise FileNotFoundError(path)
  return pd.read_parquet(path)

def _validate_mapping(mapping: dict, name: str) -> dict[str, int]:
  result = {str(k): int(v) for k, v in mapping.items()}
  values = list(result.values())
  if len(values) != len(set(values)):
      raise ValueError(f"Duplicate indices found in {name}")
  if values and set(values) != set(range(len(values))):
      raise ValueError(
          f"{name} must contain contiguous indices 0..N-1"
      )
  return result

def _validate_news(news: pd.DataFrame) -> None:
  required = {"news_id", "title"}
  missing = required - set(news.columns)
  if missing:
      raise ValueError(f"news.parquet missing columns: {sorted(missing)}")
  if news["news_id"].astype(str).duplicated().any():
      raise ValueError("Duplicate news_id values found")

def _validate_interactions(df: pd.DataFrame, name: str) -> None:
  required = {"user_idx", "item_idx", "news_id", "label"}
  missing = required - set(df.columns)
  if missing:
      raise ValueError(f"{name} missing columns: {sorted(missing)}")
  if df.empty:
      raise ValueError(f"{name} is empty")
  if not set(pd.Series(df["label"]).dropna().unique()).issubset({0, 1}):
      raise ValueError(f"{name}.label must be binary 0/1")

def load_processed_data(data_dir: str | Path) -> ProcessedData:
  """Load exactly the processed artifacts produced by Notebooks 01-02."""
  paths = ProcessedDataPaths(Path(data_dir))
  metadata = _read_json(paths.dataset_metadata)
  user_to_idx = _validate_mapping(_read_json(paths.user_to_idx), "user_to_idx")
  item_to_idx = _validate_mapping(_read_json(paths.item_to_idx), "item_to_idx")

  news = _read_parquet(paths.news)
  train_interactions = _read_parquet(paths.train_interactions)
  validation_interactions = _read_parquet(paths.validation_interactions)
  test_interactions = _read_parquet(paths.test_interactions)
  train_history = _read_parquet(paths.train_history)

  _validate_news(news)
  _validate_interactions(train_interactions, "train_interactions")
  _validate_interactions(validation_interactions, "validation_interactions")
  _validate_interactions(test_interactions, "test_interactions")

  if len(user_to_idx) == 0 or len(item_to_idx) == 0:
      raise ValueError("Processed mappings must not be empty")

  return ProcessedData(
      paths=paths,
      metadata=metadata,
      user_to_idx=user_to_idx,
      item_to_idx=item_to_idx,
      news=news,
      train_interactions=train_interactions,
      validation_interactions=validation_interactions,
      test_interactions=test_interactions,
      train_history=train_history,
  )

def validate_saved_artifacts(
    data_dir: str | Path,
    models_dir: str | Path,
    artifacts_dir: str | Path,
) -> dict[str, object]:
  """Validate the Stage 2 artifact contract without retraining anything."""
  data = load_processed_data(data_dir)
  models = Path(models_dir)
  artifacts = Path(artifacts_dir)

  required_model_files = {
      "item_embeddings.npy",
      "user_embeddings.npy",
      "two_tower_best.pt",
      "two_tower_metadata.json",
  }
  missing_models = [x for x in required_model_files if not (models / x).exists()]
  if missing_models:
      raise FileNotFoundError(f"Missing model artifacts: {missing_models}")

  required_stage_artifacts = {
      "ann_retrieval_metrics.json",
      "baseline_experiment.json",
      "baseline_metrics.json",
      "cold_start_metrics.json",
      "two_tower_test_predictions.parquet",
      "two_tower_training_history.csv",
  }
  missing_stage = [x for x in required_stage_artifacts if not (artifacts / x).exists()]
  if missing_stage:
      raise FileNotFoundError(f"Missing Stage 2 artifacts: {missing_stage}")

  user_embeddings = np.load(models / "user_embeddings.npy", mmap_mode="r")
  item_embeddings = np.load(models / "item_embeddings.npy", mmap_mode="r")
  if user_embeddings.ndim != 2 or item_embeddings.ndim != 2:
      raise ValueError("Saved embeddings must be 2D")
  if user_embeddings.shape[0] != len(data.user_to_idx):
      raise ValueError("user_embeddings row count != user_to_idx size")
  if item_embeddings.shape[0] != len(data.item_to_idx):
      raise ValueError("item_embeddings row count != item_to_idx size")
  if user_embeddings.shape[1] != item_embeddings.shape[1]:
      raise ValueError("User/item embedding dimensions do not match")

  cold_start_dir = models / "cold_start"
  faiss_dir = models / "faiss"
  required_index_files = {
      "cold_start/article_content_embeddings.npy": cold_start_dir / "article_content_embeddings.npy",
      "cold_start/article_content.faiss": cold_start_dir / "article_content.faiss",
      "faiss/items_flat_ip.faiss": faiss_dir / "items_flat_ip.faiss",
      "faiss/items_hnsw_ip.faiss": faiss_dir / "items_hnsw_ip.faiss",
  }
  missing_indexes = [label for label, path in required_index_files.items() if not path.exists()]
  if missing_indexes:
      raise FileNotFoundError(f"Missing index artifacts: {missing_indexes}")

  return {
      "n_users": len(data.user_to_idx),
      "n_items": len(data.item_to_idx),
      "embedding_dimension": int(item_embeddings.shape[1]),
      "train_rows": int(len(data.train_interactions)),
      "validation_rows": int(len(data.validation_interactions)),
      "test_rows": int(len(data.test_interactions)),
      "artifact_contract": "ok",
  }