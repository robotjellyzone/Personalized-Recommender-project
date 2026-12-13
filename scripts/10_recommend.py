from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.recommender import Recommender


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run the unified Personalized recommender from the command line."
  )

  parser.add_argument("--artifacts", default="artifacts")
  parser.add_argument("--data-dir", default=None)
  parser.add_argument("--models-dir", default=None)
  parser.add_argument("--user-id", default=None)
  parser.add_argument("--similar-news-id", default=None)
  parser.add_argument("--new-article", default=None, help='JSON object, e.g. {"title":"...","category":"technology"}')
  parser.add_argument("--profile", action="store_true")
  parser.add_argument("--k", type=int, default=10)
  parser.add_argument("--exclude", default="", help="Comma-separated news IDs to exclude.")
  parser.add_argument("--output", default=None)

  args = parser.parse_args()

  if not args.user_id and not args.similar_news_id and not args.new_article:
    raise SystemExit("Provide --user-id, --similar-news-id, or --new-article")

  recommender = Recommender(
      artifacts=args.artifacts,
      data_dir=args.data_dir,
      models_dir=args.models_dir,
  )

  if args.similar_news_id:

    result = {
      "mode": "similar-item",
      "news_id": args.similar_news_id,
      "recommendations": recommender.recommend_similar_item(
          args.similar_news_id,
          k=args.k,
      ),
    }

  elif args.new_article:
    try:
      article = json.loads(args.new_article)
    except json.JSONDecodeError as exc:
      raise SystemExit(f"Invalid --new-article JSON: {exc}") from exc
    if not isinstance(article, dict):
        raise SystemExit("--new-article must decode to a JSON object")
    result = {
        "mode": "new-article",
        "recommendations": recommender.recommend_new_article(
            title=str(article.get("title", "")),
            category=str(article.get("category", "")),
            k=args.k,
        ),
    }
  else:
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
    if args.profile:
      result = {
          "mode": "user-profile",
          "profile": recommender.profile(args.user_id),
          "recommendations": recommender.recommend(
              args.user_id,
              k=args.k,
              exclude=exclude,
          ),
      }
    else:
      result = {
      "mode": "user",
      "user_id": args.user_id,
      "recommendations": recommender.recommend(
          args.user_id,
          k=args.k,
          exclude=exclude,
        ),
      }

  text = json.dumps(result, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved recommendation output: {path}")


if __name__ == "__main__":
  main()