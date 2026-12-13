from __future__ import annotations

import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _flatten_scalars(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
  flattened: dict[str, Any] = {}
  for key, value in values.items():
    name = f"{prefix}.{key}" if prefix else str(key)
    if isinstance(value, dict):
      flattened.update(_flatten_scalars(value, name))
    elif isinstance(value, (list, tuple)):
      # Lists are useful as params when short; numeric arrays should not
      # accidentally become MLflow metrics.
      if len(value) <= 20 and all(
        isinstance(item, (str, int, float, bool)) for item in value
      ):
        flattened[name] = ",".join(str(item) for item in value)
    elif isinstance(value, (str, int, float, bool)) or value is None:
      flattened[name] = value
  return flattened


def flatten_numeric_metrics(values: dict[str, Any]) -> dict[str, float]:
  """Flatten nested dictionaries and retain finite numeric leaves only."""
  flattened = _flatten_scalars(values)
  metrics: dict[str, float] = {}
  for key, value in flattened.items():
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      continue
    numeric = float(value)
    if math.isfinite(numeric):
      safe_key = key.replace(" ", "_").replace("@", "_at_")[:250]
      metrics[safe_key] = numeric
  return metrics


def flatten_params(values: dict[str, Any]) -> dict[str, str]:
  """Convert nested scalar values to bounded string MLflow parameters."""
  flattened = _flatten_scalars(values)
  params: dict[str, str] = {}
  for key, value in flattened.items():
    if value is None:
      continue
    safe_key = key.replace(" ", "_").replace("@","_at_")[:250]
    params[safe_key] = str(value)[:500]
  return params


def log_run(
  metrics: dict[str, Any],
  params: dict[str, Any],
  artifact_dir: str | Path | None = None,
  *,
  artifact_paths: Iterable[str | Path] = (),
  experiment_name: str = "personalized-recommender",
  run_name: str | None = None,
  tags: dict[str, str] | None = None,
  tracking_uri: str | None = None,
  strict: bool = True,
) -> dict[str, Any]:
  """Log a single experiment run and selected files to MLflow.

  When `strict=True` (the CLI default for an explicit --mlflow request),
  failures are raised so a caller cannot mistake an untracked run for a
  tracked run. Set strict=False for best-effort integrations.
  """
  try:
    import mlflow
  except ImportError as exc:
    message = "MLflow is not installed; install with pip install -e '.[tracking]'"
    if strict:
      raise RuntimeError(message) from exc
    return {"tracked": False, "reason": message}

  uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "").strip()
  if not uri:
    message = "MLFLOW_TRACKING_URI is not set"
    if strict:
      raise RuntimeError(message)
    return {"tracked": False, "reason": message}

  try:
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as active_run:
      safe_params = flatten_params(params)
      if safe_params:
        mlflow.log_params(safe_params)

      safe_metrics = flatten_numeric_metrics(metrics)
      if safe_metrics:
        mlflow.log_metrics(safe_metrics)

      if tags:
        mlflow.set_tags({str(k)[:250]: str(v)[:500] for k, v in tags.items()})

      if artifact_dir is not None:
        directory = Path(artifact_dir)
        if directory.exists() and directory.is_dir():
          mlflow.log_artifacts(str(directory))

      logged_paths: list[str] = []
      for raw_path in artifact_paths:
        path = Path(raw_path)
        if path.exists() and path.is_file():
          mlflow.log_artifact(str(path))
          logged_paths.append(str(path))

      return {
        "tracked": True,
        "tracking_uri": uri,
        "experiment_name": experiment_name,
        "run_id": active_run.info.run_id,
        "metrics_logged": len(safe_metrics),
        "params_logged": len(safe_params),
        "artifacts_logged": logged_paths,
      }
  except Exception:
    if strict:
      raise
    return {"tracked": False, "reason": "MLflow logging failed"}


def log_saved_notebook_experiments(
  *,
  artifacts_dir: str | Path,
  models_dir: str | Path,
  experiment_name: str = "personalized-recommender",
  tracking_uri: str | None = None,
  include_checkpoint: bool = True,
) -> list[dict[str, Any]]:
  """Import existing Notebook 03-06 results into MLflow without retraining."""
  import json

  artifacts_root = Path(artifacts_dir)
  models_root = Path(models_dir)
  runs: list[dict[str, Any]] = []

  json_runs = (
    ("baseline-metrics", "baseline_metrics.json", "notebook_03"),
    ("baseline-experiment", "baseline_experiment.json", "notebook_03"),
    ("ann-retrieval", "ann_retrieval_metrics.json", "notebook_05"),
    ("cold-start", "cold_start_metrics.json", "notebook_06"),
  )
  for run_name, filename, source_notebook in json_runs:
    path = artifacts_root / filename
    if not path.exists():
      continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
      raise TypeError(f"Expected a JSON object in {path}")
    runs.append(
      log_run(
        metrics=payload,
        params={"source_notebook": source_notebook, "source_file": filename},
        artifact_paths=[path],
        experiment_name=experiment_name,
        run_name=run_name,
        tags={"stage": "notebook-artifact-import", "source": "saved-notebook-output"},
        tracking_uri=tracking_uri,
      )
    )

  history = artifacts_root / "two_tower_training_history.csv"
  metadata = models_root / "two_tower_metadata.json"
  checkpoint = models_root / "two_tower_best.pt"
  predictions = artifacts_root / "two_tower_test_predictions.parquet"
  if history.exists() or metadata.exists():
    import pandas as pd

    params: dict[str, Any] = {"source_notebook": "notebook_04"}
    if metadata.exists():
      metadata_payload = json.loads(metadata.read_text(encoding="utf-8"))
      if isinstance(metadata_payload, dict):
        params.update(metadata_payload)

    metrics: dict[str, Any] = {}
    if history.exists():
      history_df = pd.read_csv(history)
      if not history_df.empty:
        final = history_df.iloc[-1]
        metrics = {
          str(column): float(final[column])
          for column in history_df.columns
          if pd.api.types.is_numeric_dtype(history_df[column])
          and pd.notna(final[column])
        }
        metrics["epochs_recorded"] = len(history_df)

    files: list[Path] = [path for path in (history, metadata, predictions) if path.exists()]
    if include_checkpoint and checkpoint.exists():
      files.append(checkpoint)
    runs.append(
      log_run(
      metrics=metrics,
      params=params,
      artifact_paths=files,
      experiment_name=experiment_name,
      run_name="two-tower-notebook-04",
      tags={"stage": "notebook-artifact-import", "source": "saved-notebook-output"},
      tracking_uri=tracking_uri,
      )
    )

  if not runs:
    raise FileNotFoundError(
      f"No supported Notebook 03-06 experiment artifacts found in {artifacts_root}"
    )
  return runs