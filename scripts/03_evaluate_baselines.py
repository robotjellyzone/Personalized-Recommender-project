from __future__ import annotations

from pathlib import Path
import json
import argparse

from src.personalizerecommender.baselines import (
  evaluate_baselines,
  load_saved_baseline_artifacts
)

from src.personalizerecommender.data import load_processed_data

def parse_k_values(value: str) -> tuple[int, ...]:
  values = tuple(sorted({int(x.strip()) for x in value.split(",") if x.strip()}))

  if not values or any(x <= 0 for x in values):
    raise argparse.ArgumentTypeError("k-values must contain positive integers")

  return values


def main() -> None:
  parser = argparse.ArgumentParser(description="Recompute Notebook 03 baseline metrics from saved processed interactions.")

  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--k-values", type=parse_k_values, default=(5, 10))
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output", default=None)
  parser.add_argument("--mlflow", action="store_true", help="Log this evaluation to the configured MLflow server.")
  parser.add_argument("--mlflow-experiment", default="personalized-recommender")

  parser.add_argument(
    "--compare-saved",
    action="store_true",
    help="Also load baseline_metrics.json and baseline_experiment.json without overwriting them.",
  )

  args = parser.parse_args()

  data = load_processed_data(args.data_dir)

  recomputed = evaluate_baselines(
    data.train_interactions,
    data.validation_interactions,
    data.test_interactions,
    k_values=args.k_values,
    seed=args.seed,
  )

  result: dict[str, object] = {
    "command": "03_evaluate_baselines",
    "k_values": list(args.k_values),
    "seed": args.seed,
    "recomputed": recomputed,
  }

  if args.compare_saved:
    result["saved"] = load_saved_baseline_artifacts(args.artifacts_dir)

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved baseline report: {path}")

  if args.mlflow:
    from src.personalizerecommender.tracking import log_run

    tracking_result = log_run(
      metrics=result,
      params={"command": "03_evaluate_baselines", "seed": args.seed, "k_values": args.k_values},
      artifact_paths=[args.output] if args.output else [],
      experiment_name=args.mlflow_experiment,
      run_name="baseline-evaluation",
      tags={"source": "cli", "notebook_stage": "03"},
      strict=True,
    )
    print(json.dumps({"mlflow": tracking_result}, indent=2))


if __name__ == "__main__":
  main()