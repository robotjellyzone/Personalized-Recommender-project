"""Daily artifact validation and evaluation for PersonalizeRecommender.

This DAG is intentionally artifact-first: it validates and evaluates the
outputs produced by Notebooks 01-06. It does not retrain or overwrite the
canonical notebook artifacts. Run-specific reports go under
artifacts/airflow/<logical-date>/.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT_ROOT = Path(os.getenv("PERSONALIZERECOMMENDER_HOME", "/opt/personalizerecommender"))
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = f"{ARTIFACTS_DIR}/airflow/{{{{ ts_nodash }}}}"


# Keep the default benchmark bounded for a daily scheduled run. Increase this
# environment variable for a manual, more exhaustive run.
try: 
  ANN_BENCHMARK_QUERIES = int(os.getenv("AIRFLOW_ANN_BENCHMARK_QUERIES", "250"))
except ValueError as exc:
  raise ValueError("AIRFLOW_ANN_BENCHMARK_QUERIES must be an integer") from exc

if not 25 <= ANN_BENCHMARK_QUERIES <= 5000:
  raise ValueError("AIRFLOW_ANN_BENCHMARK_QUERIES must be between 25 and 5000")

LOG_TO_MLFLOW = os.getenv("AIRFLOW_ENABLE_MLFLOW_LOGGING", "false").strip().lower() == "true"
MLFLOW_FLAG = " --mlflow" if LOG_TO_MLFLOW else ""

DEFAULT_ARGS = {
  "owner": "personalizerecommender",
  "depends_on_past": False,
  "retries": 2,
  "retry_delay": timedelta(minutes=5),
}

COMMON_ENV = {
  "PYTHONPATH": "/opt/personalizerecommender/src",
  "PERSONALIZERECOMMENDER_DATA_DIR": DATA_DIR,
  "PERSONALIZERECOMMENDER_MODELS_DIR": MODELS_DIR,
  "PERSONALIZERECOMMENDER_ARTIFACTS": ARTIFACTS_DIR,
  "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
  "REPORT_DIR": REPORT_DIR,
}

def _bash_task(task_id: str, command: str, timeout_minutes: int = 45) -> BashOperator:
  """Create a consistent, retryable command-line task."""
  return BashOperator(
    task_id=task_id,
    bash_command=(
      "set -euo pipefail\n"
      'mkdir -p "$REPORT_DIR"\n'
      f"{command}"
    ),
    cwd=PROJECT_ROOT,
    env=COMMON_ENV,
    append_env=True,
    retries=2,
    retry_delay=timedelta(minutes=5),
    execution_timeout=timedelta(minutes=timeout_minutes),
    do_xcom_push=False,
  )

with DAG(
  dag_id="personalizerecommender_daily_artifact_quality",
  description=(
    "Validate saved Notebook 01-06 artifacts, recompute evaluation reports, "
    "benchmark retrieval, and consolidate metrics. No model retraining."
  ),
  start_date=pendulum.datetime(2026, 12, 2, tz="Asia/Kolkata"),
  schedule="0 2 * * *",
  catchup=False,
  max_active_runs=1,
  max_active_tasks=2,
  default_args=DEFAULT_ARGS,
  dagrun_timeout=timedelta(hours=3),
  tags=["personalizerecommender", "recommendation", "artifact-validation", "mlops"],
) as dag:
  validate_artifacts = _bash_task(
  "validate_saved_artifacts",
  "python scripts/01_validate_data.py "
  f"--data-dir {DATA_DIR} --models-dir {MODELS_DIR} "
  f"--artifacts-dir {ARTIFACTS_DIR} "
  f"--output {REPORT_DIR}/artifact_validation.json",
  timeout_minutes=20,
  )

  preprocessing_summary = _bash_task(
    "summarize_processed_data",
    "python scripts/02_preprocess_summary.py "
    f"--data-dir {DATA_DIR} --output {REPORT_DIR}/preprocessing_summary.json",
    timeout_minutes=30,
  )

  baseline_evaluation = _bash_task(
    "evaluate_baselines",
    "python scripts/03_evaluate_baselines.py "
    f"--data-dir {DATA_DIR} --artifacts-dir {ARTIFACTS_DIR} "
    f"--compare-saved --output {REPORT_DIR}/baseline_evaluation.json{MLFLOW_FLAG}",
    timeout_minutes=60,
  )

  inspect_model = _bash_task(
    "inspect_two_tower_model",
    "python scripts/04_inspect_model.py "
    f"--models-dir {MODELS_DIR} --data-dir {DATA_DIR} "
    f"--output {REPORT_DIR}/model_inspection.json",
    timeout_minutes=20,
  )

  validate_two_tower = _bash_task(
    "validate_two_tower_artifacts",
    "python scripts/05_validate_two_tower.py "
    f"--models-dir {MODELS_DIR} --data-dir {DATA_DIR} "
    f"--artifacts-dir {ARTIFACTS_DIR} "
    f"--output {REPORT_DIR}/two_tower_validation.json",
    timeout_minutes=30,
  )

  evaluate_two_tower = _bash_task(
    "evaluate_two_tower",
    "python scripts/07_evaluate_two_tower.py "
    f"--data-dir {DATA_DIR} --models-dir {MODELS_DIR} "
    f"--artifacts-dir {ARTIFACTS_DIR} "
    f"--output {REPORT_DIR}/two_tower_evaluation.json{MLFLOW_FLAG}",
    timeout_minutes=60,
  )

  benchmark_retrieval = _bash_task(
    "benchmark_ann_retrieval",
    "python scripts/08_benchmark_retrieval.py "
    f"--data-dir {DATA_DIR} --models-dir {MODELS_DIR} "
    f"--artifacts-dir {ARTIFACTS_DIR} "
    f"--queries {ANN_BENCHMARK_QUERIES} --k 100 "
    f"--output {REPORT_DIR}/ann_benchmark.json{MLFLOW_FLAG}",
    timeout_minutes=90,
  )

  consolidate_metrics = _bash_task(
    "consolidate_metric_reports",
    "python scripts/06_metrics_report.py "
    f"--artifacts-dir {ARTIFACTS_DIR} "
    f"--output {REPORT_DIR}/consolidated_metrics.json",
    timeout_minutes=30,
  )

  validate_artifacts >> [preprocessing_summary, baseline_evaluation, inspect_model, validate_two_tower]
  [inspect_model, validate_two_tower] >> evaluate_two_tower
  evaluate_two_tower >> benchmark_retrieval
  [preprocessing_summary, baseline_evaluation, evaluate_two_tower, benchmark_retrieval] >> consolidate_metrics