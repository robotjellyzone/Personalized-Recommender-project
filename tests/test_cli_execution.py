from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from src.personalizerecommender.baselines import evaluate_baselines

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def load_cli(filename: str):
  path = SCRIPTS_DIR / filename
  module_name = "test_cli_" + filename.removesuffix(".py").replace("-", "_")
  spec = importlib.util.spec_from_file_location(module_name, path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module

def set_argv(monkeypatch, filename: str, *args: str) -> None:
  monkeypatch.setattr(sys, "argv", [filename, *args])

def small_interactions() -> pd.DataFrame:
  return pd.DataFrame(
    {
        "user_idx": [0, 0, 1],
        "item_idx": [0, 1, 1],
        "news_id": ["n1", "n2", "n2"],
        "label": [1, 0, 1],
    }
  )

def processed_data_stub():
  interactions = small_interactions()
  news = pd.DataFrame(
    {
        "news_id": ["n1", "n2"],
        "title": ["AI news", "Science news"],
        "category": ["technology", "science"],
    }
  )
  return SimpleNamespace(
    user_to_idx={"u1": 0, "u2": 1},
    item_to_idx={"n1": 0, "n2": 1},
    news=news,
    train_interactions=interactions,
    validation_interactions=interactions.copy(),
    test_interactions=interactions.copy(),
    train_history=pd.DataFrame({"user_idx": [0], "history": ["n1"]}),
  )

def test_cli_01_validate_data_writes_report(monkeypatch, tmp_path, capsys):
  cli = load_cli("01_validate_data.py")
  monkeypatch.setattr(
    cli,
    "validate_saved_artifacts",
    lambda **kwargs: {"n_users": 2, "n_items": 2, "artifact_contract": "ok"},
  )
  output = tmp_path / "reports" / "data.json"
  set_argv(
    monkeypatch,
    "01_validate_data.py",
    "--data-dir", "data-fixture",
    "--models-dir", "models-fixture",
    "--artifacts-dir", "artifacts-fixture",
    "--output", str(output),
  )

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["status"] == "passed"
  assert payload["n_items"] == 2
  assert "artifact_contract" in capsys.readouterr().out

def test_cli_02_preprocess_summary(monkeypatch, tmp_path):
  cli = load_cli("02_preprocess_summary.py")
  monkeypatch.setattr(cli, "load_processed_data", lambda _: processed_data_stub())
  output = tmp_path / "preprocessing.json"
  set_argv(monkeypatch, "02_preprocess_summary.py", "--data-dir", "unused", "--output", str(output))

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["catalog"]["news_rows"] == 2
  assert payload["splits"]["train"]["rows"] == 3
  assert payload["popularity"]["popular_items"] == 2

def test_cli_03_evaluate_baselines(monkeypatch, tmp_path):
  cli = load_cli("03_evaluate_baselines.py")
  monkeypatch.setattr(cli, "load_processed_data", lambda _: processed_data_stub())
  monkeypatch.setattr(cli, "evaluate_baselines", lambda *a, **kw: {"test": {"auc": 0.7}})
  monkeypatch.setattr(cli, "load_saved_baseline_artifacts", lambda _: {"saved": True})
  output = tmp_path / "baseline.json"
  set_argv(
      monkeypatch,
      "03_evaluate_baselines.py",
      "--k-values", "3,5",
      "--compare-saved",
      "--output", str(output),
  )

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["k_values"] == [3, 5]
  assert payload["recomputed"]["test"]["auc"] == 0.7
  assert payload["saved"]["saved"] is True


def test_evaluate_baselines_returns_metrics_for_both_splits():
  train = pd.DataFrame(
    {
      "news_id": ["n1", "n2"],
      "label": [1, 0],
      "impression_id": ["train-1", "train-1"],
    }
  )
  validation = pd.DataFrame(
    {
      "news_id": ["n1", "n2"],
      "label": [1, 0],
      "impression_id": ["validation-1", "validation-1"],
    }
  )
  test = pd.DataFrame(
    {
      "news_id": ["n1", "n2"],
      "label": [1, 0],
      "impression_id": ["test-1", "test-1"],
    }
  )

  results = evaluate_baselines(train, validation, test, k_values=(1,))

  assert set(results) == {
    "popularity_validation",
    "random_validation",
    "popularity_test",
    "random_test",
  }

def test_cli_04_inspect_model(monkeypatch, tmp_path):
  cli = load_cli("04_inspect_model.py")

  class FakeModel:
    user_embeddings = np.ones((2, 4), dtype=np.float32)
    item_embeddings = np.ones((3, 4), dtype=np.float32)
    user_to_idx: ClassVar[dict[str, int]] = {"u1": 0, "u2": 1}
    item_to_idx: ClassVar[dict[str, int]] = {"n1": 0, "n2": 1, "n3": 2}
    embedding_dimension = 4
    metadata: ClassVar[dict[str, str]] = {"version": "test"}

    def score_user(self, user_id):
      assert user_id == "u1"
      return np.array([0.1, 0.9, 0.2])

  monkeypatch.setattr(cli.TwoTowerArtifactModel, "load", lambda *a: FakeModel())
  output = tmp_path / "model.json"
  set_argv(monkeypatch, "04_inspect_model.py", "--user-id", "u1", "--output", str(output))

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["embedding_dimension"] == 4
  assert payload["top_10_for_user"][0]["news_id"] == "n2"

def test_cli_05_validate_two_tower(monkeypatch, tmp_path):
  cli = load_cli("05_validate_two_tower.py")
  run = SimpleNamespace(
      checkpoint=tmp_path / "two_tower_best.pt",
      metadata=tmp_path / "two_tower_metadata.json",
      history=tmp_path / "history.csv",
      predictions=tmp_path / "predictions.parquet",
      models_dir=tmp_path,
  )
  model = SimpleNamespace(
      user_embeddings=np.zeros((2, 3)),
      item_embeddings=np.zeros((4, 3)),
      embedding_dimension=3,
  )

  monkeypatch.setattr(cli, "load_two_tower_run", lambda **kw: (run, model))
  monkeypatch.setattr(cli, "training_history_summary", lambda _: {"epochs_recorded": 2})
  monkeypatch.setattr(cli, "checkpoint_metadata", lambda _: {"seed": 42})
  output = tmp_path / "two-tower-validation.json"
  set_argv(monkeypatch, "05_validate_two_tower.py", "--output", str(output))

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["status"] == "passed"
  assert payload["model"]["users"] == 2
  assert payload["checkpoint_metadata"]["seed"] == 42


def test_cli_06_metrics_report(monkeypatch, tmp_path):
  cli = load_cli("06_metrics_report.py")
  for filename in (
      "ann_retrieval_metrics.json",
      "baseline_metrics.json",
      "baseline_experiment.json",
      "cold_start_metrics.json",
  ):
      (tmp_path / filename).write_text(json.dumps({"source": filename}), encoding="utf-8")
  (tmp_path / "two_tower_training_history.csv").write_text("loss\n0.5\n", encoding="utf-8")
  (tmp_path / "two_tower_test_predictions.parquet").touch()
  monkeypatch.setattr(cli, "training_history_summary", lambda _: {"epochs_recorded": 1})
  monkeypatch.setattr(cli, "_count_rows", lambda _: 7)
  output = tmp_path / "metrics-report.json"
  set_argv(monkeypatch, "06_metrics_report.py", "--artifacts-dir", str(tmp_path), "--output", str(output))

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["files"]["ann_retrieval_metrics.json"]["source"] == "ann_retrieval_metrics.json"
  assert payload["training_history"]["epochs_recorded"] == 1
  assert payload["two_tower_predictions"]["rows"] == 7


def test_cli_07_evaluate_two_tower(monkeypatch, tmp_path):
  cli = load_cli("07_evaluate_two_tower.py")
  monkeypatch.setattr(cli, "load_processed_data", lambda _: processed_data_stub())
  monkeypatch.setattr(cli.TwoTowerArtifactModel, "load", lambda *a: object())
  monkeypatch.setattr(cli, "evaluate_saved_two_tower_predictions", lambda *a, **kw: {"mrr": 0.4})
  monkeypatch.setattr(cli, "evaluate_two_tower_from_embeddings", lambda *a, **kw: {"mrr": 0.5})
  monkeypatch.setattr(cli, "load_and_compare_two_tower", lambda _: {"lift": 0.1})
  output = tmp_path / "evaluation.json"
  set_argv(monkeypatch, "07_evaluate_two_tower.py", "--k-values", "2,5", "--output", str(output))

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["k_values"] == [2, 5]
  assert payload["saved_prediction_metrics"]["mrr"] == 0.4
  assert payload["recomputed_embedding_metrics"]["mrr"] == 0.5


def test_cli_08_benchmark_retrieval(monkeypatch, tmp_path):
  cli = load_cli("08_benchmark_retrieval.py")
  data = processed_data_stub()
  data.user_to_idx = {"u1": 0, "u2": 1}
  data.test_interactions = pd.DataFrame(
    {"user_idx": [0, 1], "item_idx": [0, 1], "news_id": ["n1", "n2"], "label": [1, 1]}
  )
  monkeypatch.setattr(cli, "load_processed_data", lambda _: data)
  monkeypatch.setattr(
    cli,
    "evaluate_saved_retrieval_artifacts",
    lambda **kwargs: {
        "latency_ms": {"brute_force": {"p50_ms": 1.0}, "faiss_hnsw": {"p50_ms": 0.5}},
        "ann_vs_exact_recall_at_100": 0.9,
    },
  )

  class FakeExact:
    def __init__(self, vectors, ids):
      self.ids = ids

    def search(self, query, k):
      return [("n1", 0.9)]

  class FakeFaiss:
    def __init__(self, path, ids):
      self.ids = ids

    def set_ef_search(self, value):
      self.ef_search = value

    def search(self, query, k):
      return [("n1", 0.8)]

  monkeypatch.setattr(cli, "BruteForceIndex", FakeExact)
  monkeypatch.setattr(cli, "FaissIndex", FakeFaiss)
  models = tmp_path / "models"
  data_dir = tmp_path / "data"
  models.mkdir()
  data_dir.mkdir()
  np.save(models / "item_embeddings.npy", np.array([[1, 0], [0, 1]], dtype=np.float32))
  np.save(models / "user_embeddings.npy", np.array([[1, 0], [0, 1]], dtype=np.float32))
  (data_dir / "item_to_idx.json").write_text(json.dumps({"n1": 0, "n2": 1}), encoding="utf-8")
  output = tmp_path / "benchmark.json"
  set_argv(
      monkeypatch,
      "08_benchmark_retrieval.py",
      "--models-dir", str(models), "--data-dir", str(data_dir),
      "--queries", "2", "--k", "1", "--output", str(output),
  )

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["test_recall_at_k"]["users"] == 2
  assert payload["test_recall_at_k"]["brute_force"] == 0.5
  assert payload["test_recall_at_k"]["faiss_hnsw"] == 0.5


def test_cli_09_cold_start_new_article(monkeypatch, tmp_path):
    cli = load_cli("09_cold_start.py")
    news = pd.DataFrame({"news_id": ["n1"], "title": ["AI"], "category": ["technology"]})
    train = small_interactions()
    monkeypatch.setattr(cli.pd, "read_parquet", lambda path: news if Path(path).name == "news.parquet" else train)

    class FakeColdStartRecommender:
        def __init__(self, news_df, train_df, models_dir, config=None):
            self.config = config

        def recommend_new_user(self, k=10):
            return [{"news_id": "n1"}]

        def recommend_new_article(self, title, category="", k=10):
            return [{"news_id": "n1", "query_title": title, "category": category}]

        def recommend_similar_item(self, news_id, k=10):
            return [{"news_id": "n1"}]

        def cold_start_metrics(self):
            return {"catalog_size": 1}

    monkeypatch.setattr(cli, "ColdStartRecommender", FakeColdStartRecommender)
    output = tmp_path / "cold-start.json"
    set_argv(
        monkeypatch,
        "09_cold_start.py",
        "--mode", "new-article", "--title", "New AI story",
        "--category", "technology", "--output", str(output),
    )

    cli.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["mode"] == "new-article"
    assert payload["result"][0]["query_title"] == "New AI story"


def test_cli_10_recommend_new_article(monkeypatch, tmp_path):
  cli = load_cli("10_recommend.py")

  class FakeRecommender:
    def __init__(self, artifacts, data_dir=None, models_dir=None):
      self.init_args = (artifacts, data_dir, models_dir)

    def recommend_new_article(self, title, category="", k=10):
      return [{"news_id": "n2", "title": title, "category": category}]

  monkeypatch.setattr(cli, "Recommender", FakeRecommender)
  output = tmp_path / "recommendations.json"
  set_argv(
    monkeypatch,
    "10_recommend.py",
    "--new-article", '{"title":"New article","category":"tech"}',
    "--k", "3", "--output", str(output),
  )

  cli.main()

  payload = json.loads(output.read_text(encoding="utf-8"))
  assert payload["mode"] == "new-article"
  assert payload["recommendations"][0]["title"] == "New article"


@pytest.mark.parametrize(
  "filename",
  [
    "01_validate_data.py", "02_preprocess_summary.py", "03_evaluate_baselines.py",
    "04_inspect_model.py", "05_validate_two_tower.py", "06_metrics_report.py",
    "07_evaluate_two_tower.py", "08_benchmark_retrieval.py", "09_cold_start.py",
    "10_recommend.py",
  ],
)
def test_cli_modules_parse_help(filename):
  """Every CLI has a working argparse help contract."""
  import subprocess

  result = subprocess.run(
    [sys.executable, str(SCRIPTS_DIR/ filename), "--help"],
    cwd = PROJECT_ROOT,
    env = {**__import__("os").environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
    capture_output=True,
    text=True,
    check=False,
  )

  assert result.returncode == 0, result.stderr
  assert "usage:" in result.stdout.lower()