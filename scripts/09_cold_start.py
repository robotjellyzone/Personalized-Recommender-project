from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.personalizerecommender.cold_start import ColdStartConfig, ColdStartRecommender


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run Notebook 06 cold-start strategies from the saved data/index artifacts."
  )
  parser.add_argument(
    "--mode",
    choices=("new-user", "new-article", "similar-item", "metrics"),
    required=True,
  )
  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--k", type=int, default=10)
  parser.add_argument("--title", default="")
  parser.add_argument("--category", default="")
  parser.add_argument("--news-id", default="")
  parser.add_argument("--output", default=None)

  args = parser.parse_args()

  data_root = Path(args.data_dir)
  models_root = Path(args.models_dir)
  news = pd.read_parquet(data_root / "processed/news.parquet")
  train = pd.read_parquet(data_root / "processed/train_interactions.parquet")

  recommender = ColdStartRecommender(
    news,
    train,
    models_root,
    config=ColdStartConfig(
        exploration_ratio=0.20,
        content_weight=0.80,
        popularity_weight=0.20,
        seed=42,
        content_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_batch_size=64,
        content_top_k=max(args.k, 10),
        max_recommendation_k=100,
    ),
  )

  if args.mode == "new-user":
    result = recommender.recommend_new_user(k=args.k)
  elif args.mode == "new-article":
    if not args.title.strip():
      raise SystemExit("--title is required for --mode new-article")
    result = recommender.recommend_new_article(
      title=args.title,
      category=args.category,
      k=args.k,
    )
  elif args.mode == "similar-item":
    if not args.news_id:
      raise SystemExit("--news-id is required for --mode similar-item")
    result = recommender.recommend_similar_item(
      news_id=args.news_id,
      k=args.k,
    )
  else:
    result = recommender.cold_start_metrics()

  payload = {
    "command": "09_cold_start",
    "mode": args.mode,
    "result": result,
  }
  text = json.dumps(payload, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved cold-start output: {path}")


if __name__ == "__main__":
  main()