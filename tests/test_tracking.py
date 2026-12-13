from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.personalizerecommender.tracking import (
  flatten_numeric_metrics,
  flatten_params,
  log_run
)

def test_flatten_metrics_keeps_only_finite_numeric_values():
  metrics = flatten_numeric_metrics(
    {
      "ranking": {"ndcg@10": 0.75, "recall@100": 0.9},
      "text": "not a metric",
      "bad": float("nan"),
      "enabled": True
    }
  )

  assert metrics == {"ranking.ndcg@10": 0.75, "ranking.recall@100": 0.9}

def test_flatten_params_stringifies_nested_scalars():
  params = flatten_params({"model": {"dim": 64, "kind": "two-tower"}, "enabled": True})
  assert params["model.dim"] == "64"
  assert params["model.kind"] == "two-tower"
  assert params["enabled"] == "True"

def test_log_run_fails_loudly_without_tracking_uri(monkeypatch):
  fake_mlflow = SimpleNamespace()
  monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
  monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
  with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
    log_run(metrics={"auc": 0.9}, params={})

def test_log_run_logs_params_metrics_tags_and_existing_artifacts(tmp_path, monkeypatch):
  calls = {"params": None, "metrics": None, "tags": None, "artifacts": []}
  info = SimpleNamespace(run_id="run-test-123")

  @contextmanager
  def start_run(run_name=None):
    yield SimpleNamespace(info=info)

  fake_mlflow = SimpleNamespace(
    set_tracking_uri=lambda uri: calls.update(uri=uri),
    set_experiment=lambda name: calls.update(experiment=name),
    start_run=start_run,
    log_params=lambda params: calls.update(params=params),
    log_metrics=lambda metrics: calls.update(metrics=metrics),
    set_tags=lambda tags: calls.update(tags=tags),
    log_artifact=lambda path: calls["artifacts"].append(path),
  )
  monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
  artifact = tmp_path / "result.json"
  artifact.write_text("{}", encoding="utf-8")

  result = log_run(
    metrics={"retrieval": {"recall@100": 0.8}},
    params={"seed": 42},
    artifact_paths=[artifact],
    experiment_name="test-exp",
    run_name="test-run",
    tags={"stage": "8"},
    tracking_uri="http://mlflow:5000",
  )

  assert result["tracked"] is True
  assert result["run_id"] == "run-test-123"
  assert calls["metrics"] == {"retrieval.recall@100": 0.8}
  assert calls["params"] == {"seed": "42"}
  assert calls["tags"] == {"stage": "8"}
  assert calls["artifacts"] == [str(artifact)]

def test_import_saved_notebook_experiments_logs_existing_artifacts(tmp_path, monkeypatch):
  from contextlib import contextmanager
  import json
  import pandas as pd

  calls = {"runs": [], "artifacts": []}

  class RunContext:
    def __init__(self, run_name):
      self.info = SimpleNamespace(run_id=f"run-{run_name}")

    def __enter__(self):
      calls["runs"].append(self.info.run_id)
      return self

    def __exit__(self, exc_type, exc, tb):
      return False

  fake_mlflow = SimpleNamespace(
    set_tracking_uri=lambda uri: None,
    set_experiment=lambda name: None,
    start_run=lambda run_name=None: RunContext(run_name or "unnamed"),
    log_params=lambda params: None,
    log_metrics=lambda metrics: None,
    set_tags=lambda tags: None,
    log_artifact=lambda path: calls["artifacts"].append(Path(path).name),
  )
  monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

  artifacts = tmp_path / "artifacts"
  models = tmp_path / "models"
  artifacts.mkdir()
  models.mkdir()
  for filename in (
    "baseline_metrics.json",
    "baseline_experiment.json",
    "ann_retrieval_metrics.json",
    "cold_start_metrics.json",
  ):
    (artifacts / filename).write_text(json.dumps({"metric": 0.75}), encoding="utf-8")
  
  pd.DataFrame({"epoch": [1, 2], "train_loss": [0.8, 0.4]}).to_csv(
    artifacts / "two_tower_training_history.csv", index=False
  )
  (models / "two_tower_metadata.json").write_text(
    json.dumps({"embedding_dim": 64}), encoding="utf-8"
  )
  (models / "two_tower_best.pt").write_bytes(b"fake-checkpoint")
  (artifacts / "two_tower_test_predictions.parquet").write_bytes(b"fake-parquet")

  from src.personalizerecommender.tracking import log_saved_notebook_experiments

  runs = log_saved_notebook_experiments(
    artifacts_dir=artifacts,
    models_dir=models,
    tracking_uri="http://mlflow:5000",
  )
  assert len(runs) == 5
  assert all(run["tracked"] for run in runs)
  assert "two_tower_best.pt" in calls["artifacts"]
  assert "ann_retrieval_metrics.json" in calls["artifacts"]
