from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

@dataclass(frozen=True)
class InteractionSummary:
  rows: int
  users: int
  items: int
  positives: int
  positive_rate: float


def canonicalize_interactions(df: pd.DataFrame) -> pd.DataFrame:
  """Apply the same canonical types expected by the saved processed data."""
  required = {"user_idx", "item_idx", "news_id", "label"}
  missing = required - set(df.columns)
  if missing:
      raise ValueError(f"Missing columns: {sorted(missing)}")

  out = df.copy()
  out["user_idx"] = pd.to_numeric(out["user_idx"], errors="raise").astype("int64")
  out["item_idx"] = pd.to_numeric(out["item_idx"], errors="raise").astype("int64")
  out["news_id"] = out["news_id"].astype(str)
  out["label"] = pd.to_numeric(out["label"], errors="raise").astype("int8")
  return out


def summarize_interactions(df: pd.DataFrame) -> InteractionSummary:
  df = canonicalize_interactions(df)
  positives = int(df['label'].eq(1).sum())
  return InteractionSummary(
    rows = int(len(df)),
    users=int(df["user_idx"].nunique()),
    items=int(df["item_idx"].nunique()),
    positives=positives,
    positive_rate=float(positives / len(df)) if len(df) else 0.0,
  )


def build_item_popularity(train_interactions: pd.DataFrame) -> pd.DataFrame:
  """Notebook 06 popularity signal: positive training interactions per news_id."""
  train = canonicalize_interactions(train_interactions)
  counts = (
      train.loc[train["label"].eq(1)]
      .groupby("news_id")
      .size()
      .rename("click_count")
      .reset_index()
  )
  if counts.empty:
      return pd.DataFrame(columns=["news_id", "click_count", "popularity_score"])

  counts["popularity_score"] = (
      counts["click_count"] / counts["click_count"].max()
  ).astype("float32")
  return counts.sort_values(
      ["click_count", "news_id"],
      ascending=[False, True],
      kind="stable",
  ).reset_index(drop=True)


def build_content_text(news: pd.DataFrame) -> pd.Series:
  """Notebook 06 representation: category + title."""
  if "news_id" not in news.columns or "title" not in news.columns:
      raise ValueError("news must contain news_id and title")
  title = news["title"].fillna("").astype(str)
  if "category" in news.columns:
      category = news["category"].fillna("").astype(str)
      return (category + " " + title).str.strip()
  return title.str.strip()