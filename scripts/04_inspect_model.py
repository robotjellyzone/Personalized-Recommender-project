from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.model import TwoTowerArtifactModel


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Inspect the saved Notebook 04 two-tower inference artifacts."
  )
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--user-id", default=None)
  parser.add_argument("--output", default=None)

  args = parser.parse_args()

  model = TwoTowerArtifactModel.load(args.models_dir, args.data_dir)

  result: dict[str, object] = {
    "command": "04_inspect_model",
    "users": int(model.user_embeddings.shape[0]),
    "items": int(model.item_embeddings.shape[0]),
    "embedding_dimension": model.embedding_dimension,
    "user_embedding_shape": list(model.user_embeddings.shape),
    "item_embedding_shape": list(model.item_embeddings.shape),
    "metadata": model.metadata,
  }

  if args.user_id is not None:
    if args.user_id not in model.user_to_idx:
      raise SystemExit(f"Unknown user_id: {args.user_id}")
    scores = model.score_user(args.user_id)
    top = scores.argsort()[::-1][:10]
    idx_to_item = {v: k for k, v in model.item_to_idx.items()}
    result["top_10_for_user"] = [
      {
        "news_id": idx_to_item[int(i)],
        "score": float(scores[int(i)]),
      }
      for i in top
    ]

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved model inspection report: {path}")


if __name__ == "__main__":
  main()