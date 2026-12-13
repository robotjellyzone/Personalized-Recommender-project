from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.personalizerecommender.config import settings
from src.personalizerecommender.rag import build_rag_documents
from src.personalizerecommender.vectorstore import QdrantVectorStore


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Index policy Markdown, news metadata and aggregate Kafka events into Qdrant."
  )
  parser.add_argument("--policy-dir", default="docs/rag")
  parser.add_argument("--news-path", default="data/news.parquet")
  parser.add_argument("--events-jsonl", action="append", default=[])
  parser.add_argument("--max-news-documents", type=int, default=None)
  parser.add_argument("--recreate", action="store_true")
  parser.add_argument("--qdrant-url", default=settings.qdrant_url)
  parser.add_argument("--collection", default=settings.qdrant_collection)
  parser.add_argument("--embedding-model", default=settings.embedding_model)
  parser.add_argument("--wait-seconds", type=float, default=60.0)
  args = parser.parse_args()

  if args.max_news_documents is not None and args.max_news_documents < 1:
    parser.error("--max-news-documents must be >= 1")

  news_path = Path(args.news_path)
  documents = build_rag_documents(
    policy_dir=args.policy_dir,
    news_path=news_path if news_path.exists() else None,
    event_paths=args.events_jsonl,
    max_news_documents=args.max_news_documents,
  )
  if not documents:
    raise SystemExit("No RAG documents found; check policy-dir/news-path arguments")

  if args.wait_seconds < 0:
    parser.error("--wait-seconds must be >= 0")

  store = QdrantVectorStore(
    url=args.qdrant_url,
    collection=args.collection,
    embedding_model=args.embedding_model,
    api_key=os.getenv("QDRANT_API_KEY") or None,
  )
  deadline = time.monotonic() + args.wait_seconds
  while True:
    if store.health():
      break
    if time.monotonic() >= deadline:
      raise SystemExit(
        f"Qdrant at {args.qdrant_url} was not ready after {args.wait_seconds:.1f}s"
      )
    time.sleep(2.0)

  if args.recreate:
    store.recreate_collection()
  indexed = store.upsert_documents(documents)
  result = {
    "collection": args.collection,
    "documents_prepared": len(documents),
    "documents_indexed": indexed,
    "collection_count": store.count(),
    "source_types": sorted({str(doc.get("source_type")) for doc in documents}),
  }
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()