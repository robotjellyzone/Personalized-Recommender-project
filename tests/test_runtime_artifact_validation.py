from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ops.validate_runtime_artifacts import validate_artifacts


def _mock_faiss_reader(monkeypatch):
  monkeypatch.setitem(
    sys.modules,
    "faiss",
    SimpleNamespace(
      read_index=lambda _path: SimpleNamespace(ntotal=3, d=2),
    ),
  )


def _create_artifact_layout(root: Path):
  data_dir = root / "data"
  models_dir = root / "models"
  artifacts_dir = root / "artifacts"
  (models_dir / "faiss").mkdir(parents=True)
  artifacts_dir.mkdir(parents=True)

  processed_dir = data_dir / "processed"
  processed_dir.mkdir(parents=True)
  # The Parquet reader is monkeypatched in these tests; create path sentinels.
  (processed_dir / "news.parquet").write_bytes(b"mock-parquet")
  (processed_dir / "train_interactions.parquet").write_bytes(b"mock-parquet")
  (processed_dir / "user_to_idx.json").write_text(
    json.dumps({"user-a": 0, "user-b": 1}), encoding="utf-8"
  )
  (processed_dir / "item_to_idx.json").write_text(
    json.dumps({"news-a": 0, "news-b": 1, "news-c": 2}), encoding="utf-8"
  )
  np.save(models_dir / "user_embeddings.npy", np.asarray([[1, 0], [0, 1]], dtype=np.float32))
  np.save(models_dir / "item_embeddings.npy", np.asarray([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32))
  (models_dir / "faiss" / "items_hnsw_ip.faiss").write_bytes(b"test-index-placeholder")

  news = pd.DataFrame(
    {
      "news_id": ["news-a", "news-b", "news-c"],
      "title": ["A", "B", "C"],
      "category": ["tech", "sport", "news"],
    }
  )
  train = pd.DataFrame(
    {
      "user_idx": [0, 1, 0],
      "item_idx": [0, 1, 2],
      "news_id": ["news-a", "news-b", "news-c"],
      "label": [1, 1, 0],
    }
  )
  return data_dir, models_dir, artifacts_dir, news, train


def test_validate_artifacts_accepts_existing_notebook_contract(tmp_path, monkeypatch):
  data_dir, models_dir, artifacts_dir, news, train = _create_artifact_layout(tmp_path)
  _mock_faiss_reader(monkeypatch)

  def fake_read_parquet(path):
      return news.copy() if Path(path).name == "news.parquet" else train.copy()

  monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
  report = validate_artifacts(data_dir, models_dir, artifacts_dir, require_hnsw=True)

  assert report["status"] == "passed"
  assert report["users"] == 2
  assert report["items"] == 3
  assert report["positive_training_interactions"] == 2
  assert report["retrieval_index"] == "items_hnsw_ip.faiss"

def test_validate_artifacts_fails_for_mismatched_embedding_map(tmp_path, monkeypatch):
  data_dir, models_dir, artifacts_dir, news, train = _create_artifact_layout(tmp_path)
  np.save(models_dir / "item_embeddings.npy", np.ones((2, 2), dtype=np.float32))

  def fake_read_parquet(path):
    return news.copy() if Path(path).name == "news.parquet" else train.copy()

  monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
  with pytest.raises(ValueError, match="Item map has"):
    validate_artifacts(data_dir, models_dir, artifacts_dir)


def test_validate_artifacts_requires_content_index_when_requested(tmp_path, monkeypatch):
  data_dir, models_dir, artifacts_dir, news, train = _create_artifact_layout(tmp_path)
  _mock_faiss_reader(monkeypatch)

  def fake_read_parquet(path):
    return news.copy() if Path(path).name == "news.parquet" else train.copy()

  monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
  with pytest.raises(FileNotFoundError, match="New-article cold start requires"):
    validate_artifacts(
      data_dir,
      models_dir,
      artifacts_dir,
      require_content_index=True,
    )