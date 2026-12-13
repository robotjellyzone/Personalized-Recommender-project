from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.data import load_processed_data
from src.personalizerecommender.preprocessing import (
  build_content_text,
  build_item_popularity,
  summarize_interactions,
)

def summary_for_split(df) -> dict[str, object]:
  return summarize_interactions(df).__dict__


def main() -> None:

  parser = argparse.ArgumentParser(description="Summarize the saved processed data and Notebook 02/06 preprocessing signals.")
  parser.add_argument("--data-dir", default="data")
  parser.add_argument(
    "--output",
    default=None,
    help="Optional JSON report path. No source artifacts are overwritten.",
  )

  args = parser.parse_args()

  data = load_processed_data(args.data_dir)
  popularity = build_item_popularity(data.train_interactions)
  content = build_content_text(data.news)

  result = {
    "command": "02_preprocess_summary",
    "data_dir": str(Path(args.data_dir)),
    "catalog": {
      "users": len(data.user_to_idx),
      "items": len(data.item_to_idx),
      "news_rows": len(data.news),
      "news_with_title": int(data.news["title"].fillna("").astype(str).str.len().gt(0).sum()),
      "content_text_non_empty": int(content.str.len().gt(0).sum()),
    },
    "splits": {
      "train": summary_for_split(data.train_interactions),
      "validation": summary_for_split(data.validation_interactions),
      "test": summary_for_split(data.test_interactions),
    },
    "train_history_rows": len(data.train_history),
    "popularity": {
      "popular_items": int(len(popularity)),
      "top_items": popularity.head(10).to_dict(orient="records"),
    },
  }

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved preprocessing report: {path}")


if __name__ == "__main__":
  main()