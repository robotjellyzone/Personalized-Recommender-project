from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.baselines import load_saved_baseline_artifacts
from src.personalizerecommender.train import training_history_summary

def read_json(path: Path) -> dict:
  if not path.exists():
    raise FileNotFoundError(path)
  return json.loads(path.read_text(encoding="utf-8"))


def _count_rows(path: Path) -> int:
  import pandas as pd

  return int(len(pd.read_parquet(path, columns=["impression_id"])))


def main() -> None:

  parser = argparse.ArgumentParser(
    description="Produce a consolidated report from the saved Stage 2 metric artifacts."
  )
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--output", default=None)

  args = parser.parse_args()

  root = Path(args.artifacts_dir)

  result: dict[str, object] = {
    "command": "06_metrics_report",
    "files": {},
  }

  for filename in (
    "ann_retrieval_metrics.json",
    "baseline_metrics.json",
    "baseline_experiment.json",
    "cold_start_metrics.json",
  ):
    path = root / filename
    result["files"][filename] = read_json(path)

  result["training_history"] = training_history_summary(
    root / "two_tower_training_history.csv"
  )

  prediction_path = root / "two_tower_test_predictions.parquet"
  if not prediction_path.exists():
    raise FileNotFoundError(prediction_path)
  result["two_tower_predictions"] = {
    "path": str(prediction_path),
    "rows": _count_rows(prediction_path),
  }

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved consolidated metrics report: {path}")


if __name__ == "__main__":
  main()