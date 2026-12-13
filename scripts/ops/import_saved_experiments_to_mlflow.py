from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.tracking import log_saved_notebook_experiments


def main() -> None:

  parser = argparse.ArgumentParser(
    description=(
      "Import existing Notebook 03-06 experiment outputs into MLflow. "
      "This command does not retrain models or modify the source artifacts."
    )
  )

  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--experiment-name", default="personalized-recommender")
  parser.add_argument("--tracking-uri", default=None)
  parser.add_argument("--skip-checkpoint", action="store_true", help="Do not upload two_tower_best.pt as an MLflow artifact.",)
  parser.add_argument("--output", default=None)

  args = parser.parse_args()

  runs = log_saved_notebook_experiments(
    artifacts_dir=args.artifacts_dir,
    models_dir=args.models_dir,
    experiment_name=args.experiment_name,
    tracking_uri=args.tracking_uri,
    include_checkpoint=not args.skip_checkpoint,
  )
  result = {
    "command": "import_saved_experiments_to_mlflow",
    "experiment_name": args.experiment_name,
    "runs_imported": len(runs),
    "runs": runs,
  }
  text = json.dumps(result, indent=2, default=str)
  print(text)
  if args.output:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()