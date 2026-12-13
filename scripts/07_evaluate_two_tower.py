from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.data import load_processed_data
from src.personalizerecommender.evaluation import (
    evaluate_saved_two_tower_predictions,
    evaluate_two_tower_from_embeddings,
    load_and_compare_two_tower,
)
from src.personalizerecommender.model import TwoTowerArtifactModel

def parse_k_values(value: str) -> tuple[int, ...]:
  values = tuple(sorted({int(x.strip()) for x in value.split(",") if x.strip()}))
  if not values or any(x <= 0 for x in values):
      raise argparse.ArgumentTypeError("k-values must contain positive integers")
  return values

def main() -> None:
  parser = argparse.ArgumentParser(
      description="Evaluate the saved Notebook 04 two-tower predictions and embeddings."
  )
  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--k-values", type=parse_k_values, default=(5, 10))
  parser.add_argument("--output", default=None)
  parser.add_argument("--mlflow", action="store_true", help="Log this evaluation to the configured MLflow server.")
  parser.add_argument("--mlflow-experiment", default="personalized-recommender")
  
  args = parser.parse_args()

  data = load_processed_data(args.data_dir)
  model = TwoTowerArtifactModel.load(args.models_dir, args.data_dir)
  prediction_path = Path(args.artifacts_dir) / "two_tower_test_predictions.parquet"

  saved_prediction_metrics = evaluate_saved_two_tower_predictions(
    prediction_path,
    k_values=args.k_values,
  )

  embedding_metrics = evaluate_two_tower_from_embeddings(
    model,
    data.test_interactions,
    k_values=args.k_values,
  )

  comparison = load_and_compare_two_tower(args.artifacts_dir)

  result = {
    "command": "07_evaluate_two_tower",
    "k_values": list(args.k_values),
    "saved_prediction_metrics": saved_prediction_metrics,
    "recomputed_embedding_metrics": embedding_metrics,
    "baseline_vs_two_tower": comparison,
  }

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved two-tower evaluation report: {path}")

  if args.mlflow:
    from personalizerecommender.tracking import log_run

    tracking_result = log_run(
      metrics=result,
      params={"command": "07_evaluate_two_tower", "k_values": args.k_values},
      artifact_paths=[args.output] if args.output else [],
      experiment_name=args.mlflow_experiment,
      run_name="two-tower-evaluation",
      tags={"source": "cli", "notebook_stage": "04"},
      strict=True,
    )
    print(json.dumps({"mlflow": tracking_result}, indent=2))


if __name__ == "__main__":
  main()


