from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from src.personalizerecommender.tracking import log_run


def main() -> None:
  parser = argparse.ArgumentParser(description="Write and verify a small MLflow smoke-test run.")
  parser.add_argument(
    "--tracking-uri",
    default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
  )
  parser.add_argument("--experiment-name", default="personalized-recommender")
  args = parser.parse_args()

  with tempfile.TemporaryDirectory(prefix="personalizerecommender-mlflow-") as temp_dir:
    artifact = Path(temp_dir) / "smoke-test.json"
    artifact.write_text(
      json.dumps({"service": "mlflow", "status": "ok"}, indent=2),
      encoding="utf-8",
    )
    result = log_run(
      metrics={"smoke_test": 1.0},
      params={"stage": 8, "component": "mlflow-tracking"},
      artifact_paths=[artifact],
      experiment_name=args.experiment_name,
      run_name="stage-8-mlflow-smoke-test",
      tags={"stage": "8", "purpose": "connectivity-check"},
      tracking_uri=args.tracking_uri,
      strict=True,
    )
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()