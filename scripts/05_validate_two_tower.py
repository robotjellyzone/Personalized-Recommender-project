from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.train import (
  checkpoint_metadata,
  load_two_tower_run,
  training_history_summary,
)


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Validate the saved Notebook 04 two-tower run without retraining."
  )

  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--output", default=None)
  
  args = parser.parse_args()

  run, model = load_two_tower_run(
    models_dir=args.models_dir,
    data_dir=args.data_dir,
    artifacts_dir=args.artifacts_dir,
  )

  history = training_history_summary(run.history)
  metadata = checkpoint_metadata(run.models_dir)

  result = {
    "command": "05_validate_two_tower",
    "status": "passed",
    "artifacts": {
        "checkpoint": str(run.checkpoint),
        "metadata": str(run.metadata),
        "history": str(run.history),
        "predictions": str(run.predictions),
    },
    "model": {
        "users": int(model.user_embeddings.shape[0]),
        "items": int(model.item_embeddings.shape[0]),
        "embedding_dimension": model.embedding_dimension,
    },
    "training_history": history,
    "checkpoint_metadata": metadata,
  }

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved two-tower validation report: {path}")


if __name__ == "__main__":
  main()