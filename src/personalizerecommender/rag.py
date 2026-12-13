"""RAG document preparation and ingestion for policies, news and event aggregates."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

def _clean_value(value: Any) -> str:
  """Convert nullable pandas/Python values to a safe trimmed string."""
  if value is None:
    return ""
  try:
    if pd.isna(value):
      return ""
  except (TypeError, ValueError):
    pass
  text = str(value).strip()
  return "" if text.lower() in {"nan", "none", "<na>"} else text


def chunk_text(
  text: str,
  *,
  chunk_size: int = 1200,
  overlap: int = 160,
) -> list[str]:
  """Split text into deterministic character chunks with bounded overlap."""
  if chunk_size < 100:
    raise ValueError("chunk_size must be at least 100")
  if overlap < 0 or overlap >= chunk_size:
    raise ValueError("overlap must be >= 0 and smaller than chunk_size")
  normalized = re.sub(r"\s+", " ", str(text)).strip()
  if not normalized:
    return []
  chunks: list[str] = []
  start = 0
  while start < len(normalized):
    end = min(start + chunk_size, len(normalized))
    if end < len(normalized):
      boundary = normalized.rfind(" ", start, end)
      if boundary > start + chunk_size // 2:
        end = boundary
    piece = normalized[start:end].strip()
    if piece:
      chunks.append(piece)
    if end >= len(normalized):
      break
    start = max(start + 1, end - overlap)
  return chunks


def load_policy_documents(
  policy_dir: str | Path,
  *,
  chunk_size: int = 1200,
  overlap: int = 160
) -> list[dict[str, Any]]:
  """Load the repository's Markdown RAG policies as searchable chunks."""
  root = Path(policy_dir)
  if not root.exists():
    return []

  documents: list[dict[str, Any]] = []
  for path in sorted(root.glob("*.md")):
    content = path.read_text(encoding="utf-8")
    title = path.stem.replace("_", " ").replace("-", " ").title()

    for line in content.splitlines():
      if line.strip().startswith("# "):
        title = line.strip()[2:].strip()
        break

    for index, chunk in enumerate(chunk_text(content, chunk_size = chunk_size, overlap = overlap)):
      documents.append(
        {
          "source_id": f"policy:{path.stem}",
          "source_type": "policy",
          "title": title,
          "chunk_index": index,
          "text": chunk,
        }
      )

  return documents

def load_news_documents(
  news_path: str | Path,
  *,
  max_documents: int | None = None,
) -> list[dict[str, Any]]:
  """Convert saved news metadata to documents; does not use user interactions."""
  path = Path(news_path)
  if not path.exists():
    return []
  if path.suffix.lower() == ".parquet":
    frame = pd.read_parquet(path)
  elif path.suffix.lower() == ".csv":
    frame = pd.read_csv(path)
  else:
    raise ValueError("news_path must be a parquet or CSV file")

  if "news_id" not in frame.columns or "title" not in frame.columns:
    raise ValueError("news catalog must contain news_id and title columns")
  if max_documents is not None:
    if max_documents < 1:
      raise ValueError("max_documents must be >= 1 when specified")
    frame = frame.head(max_documents)

  docs: list[dict[str, Any]] = []
  for row in frame.to_dict(orient="records"):
    news_id = _clean_value(row.get("news_id"))
    title = _clean_value(row.get("title"))
    if not news_id or not title:
      continue
    abstract = _clean_value(row.get("abstract"))
    category = _clean_value(row.get("category"))
    subcategory = _clean_value(row.get("subcategory"))
    pieces = [f"Title: {title}"]
    if category:
      pieces.append(f"Category: {category}")
    if subcategory:
      pieces.append(f"Subcategory: {subcategory}")
    if abstract and abstract.lower() != "nan":
      pieces.append(f"Description: {abstract}")
    docs.append(
      {
        "source_id": f"news:{news_id}",
        "source_type": "news_article",
        "news_id": news_id,
        "title": title,
        "category": category,
        "text": "\n".join(pieces),
        "chunk_index": 0,
      }
    )
  return docs

def load_event_aggregate_document(
  event_paths: Iterable[str | Path],
  news_path: str | Path,
) -> list[dict[str, Any]]:
  
  """Create category-level event summaries without user keys or raw identifiers."""
  news_file = Path(news_path)
  if not news_file.exists():
    return []
  
  news = (
    pd.read_parquet(news_file)
    if news_file.suffix.lower() == ".parquet"
    else pd.read_csv(news_file)
  )
  if not {"news_id", "category"}.issubset(news.columns):
    return []

  category_by_news: dict[str, str] = {}
  for row in news[["news_id", "category"]].itertuples(index=False):
    news_id = _clean_value(row.news_id)
    category = _clean_value(row.category) or "uncategorized"
    if news_id:
      category_by_news[news_id] = category

  counts: dict[str, Counter[str]] = defaultdict(Counter)
  for raw_path in event_paths:
    path = Path(raw_path)
    if not path.exists():
      continue

    with path.open("r", encoding="utf-8") as handle:
      for line in handle:
        if not line.strip():
          continue
        try:
          event = json.loads(line)
        except json.JSONDecodeError:
          logger.warning("invalid_event_jsonl_row_skipped")
          continue
        if not isinstance(event, dict):
          logger.warning("non_object_event_jsonl_row_skipped")
          continue
        payload = event.get("payload") or {}
        if not isinstance(payload, dict):
          continue
        event_type = _clean_value(
          event.get("event_type") or payload.get("event_type") or "unknown"
        )
        # Both interaction events (news_id) and recommendation events
        # (news_ids) contribute only category-level counts. Never read
        # event.user_key or retain any individual user identifier.
        raw_news_ids = payload.get("news_ids") or []
        if not isinstance(raw_news_ids, list):
          raw_news_ids = []
        single_news_id = payload.get("news_id")
        news_ids = list(raw_news_ids)
        if single_news_id:
          news_ids.append(single_news_id)
        for raw_news_id in {_clean_value(item) for item in news_ids}:
          matched_category = category_by_news.get(raw_news_id)
          if matched_category:
            counts[matched_category][event_type] += 1

  documents: list[dict[str, Any]] = []
  for category, event_counts in sorted(counts.items()):
    summary = ", ".join(
      f"{event_type}: {count} events"
      for event_type, count in sorted(event_counts.items())
    )
    documents.append(
      {
        "source_id": f"engagement-summary:{category}",
        "source_type": "aggregate_engagement",
        "category": category,
        "title": f"Aggregate engagement summary for {category}",
        "chunk_index": 0,
        "text": (
            f"Aggregate event activity for the {category} category: {summary}. "
            "These are catalog-level aggregate counts, not individual user profiles."
        ),
      }
    )
  return documents


def build_rag_documents(
  *,
  policy_dir: str | Path,
  news_path: str | Path | None = None,
  event_paths: Iterable[str | Path] = (),
  max_news_documents: int | None = None,
) -> list[dict[str, Any]]:
  docs = load_policy_documents(policy_dir)
  if news_path is not None:
    docs.extend(
      load_news_documents(news_path, max_documents=max_news_documents)
    )
    docs.extend(load_event_aggregate_document(event_paths, news_path))
  return docs