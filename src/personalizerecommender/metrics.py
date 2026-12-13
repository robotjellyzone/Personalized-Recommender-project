from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def ranking_metrics(
    labels: Iterable[int],
    scores: Iterable[float],
    k_values: tuple[int, ...] = (5, 10),
) -> dict[str, float]:

  labels_arr = np.asarray(list(labels), dtype=int)
  scores_arr = np.asarray(list(scores), dtype=float)

  if len(labels_arr) != len(scores_arr):
    raise ValueError("labels and scores must have equal length")
  if len(labels_arr) == 0:
    return {}

  order = np.argsort(-scores_arr, kind='stable')
  y = labels_arr[order]

  result: dict[str, float] = {}

  if np.unique(labels_arr).size > 1:
    result["auc"] = float(roc_auc_score(labels_arr, scores_arr))

  positive_positions = np.flatnonzero(y==1)
  if positive_positions.size:
    result["mrr"] = float(1.0 / (positive_positions[0] + 1))

  for k in sorted({int(x) for x in k_values}):
    top = y[:k]
    gains = (2 ** top - 1).astype(float)
    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
    dcg = float(np.sum(gains * discounts))

    ideal = np.sort(labels_arr)[::-1][:k]
    ideal_discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
    idcg = float(np.sum((2 ** ideal - 1) * ideal_discounts))

    result[f"ndcg@{k}"] = float(dcg / idcg) if idcg else 0.0
    result[f"recall@{k}"] = float(top.sum() > 0)

  return result


def evaluate_impressions(
    df: pd.DataFrame,
    scores: np.ndarray,
    k_values: tuple[int, ...] = (5, 10),
) -> dict[str, float | int]:
  """Evaluate per-impression ranking, preserving Notebook 03/04 semantics."""
  required = {"impression_id", "label"}
  missing = required - set(df.columns)
  if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

  frame = df.reset_index(drop=True)
  scores = np.asarray(scores, dtype=float)
  if len(frame) != len(scores):
    raise ValueError("scores length does not match dataframe")

  per_impression: list[dict[str, float]] = []
  for _, group in frame.groupby("impression_id", sort=False):
    idx = group.index.to_numpy()
    per_impression.append(
        ranking_metrics(
            group["label"].to_numpy(),
            scores[idx],
            k_values=k_values,
        )
    )

  result: dict[str, float | int] = {"impressions": len(per_impression)}
  for metric in ["auc", "mrr"]:
    values = [x[metric] for x in per_impression if metric in x]
    if values:
      result[metric] = float(np.mean(values))

  for k in k_values:
    for metric in (f"ndcg@{k}", f"recall@{k}"):
      values = [x[metric] for x in per_impression if metric in x]
      if values:
        result[metric] = float(np.mean(values))

  return result


def retrieval_recall_at_k(
    actual_by_user: dict[int, set[int]],
    retrieved_by_user: dict[int, Iterable[int]],
) -> float:
  
  values = []
  for user_id, actual in actual_by_user.items():
    if not actual:
      continue
    retrieved = {int(x) for x in retrieved_by_user.get(user_id, [])}
    values.append(len(actual & retrieved) / len(actual))
  
  return float(np.mean(values)) if values else 0.0


def ann_vs_exact_recall(
    exact_by_user: Mapping[int, Iterable[int]],
    ann_by_user: Mapping[int, Iterable[int]],
) -> float:
  
  values = []

  for user_id, exact in exact_by_user.items():
      exact_set = {int(x) for x in exact}
      ann_set = {int(x) for x in ann_by_user.get(user_id, [])}
      if exact_set:
          values.append(len(exact_set & ann_set) / len(exact_set))
  
  return float(np.mean(values)) if values else 0.0


def latency_summary(latencies_ms: Iterable[float]) -> dict[str, float]:

  arr = np.asarray(list(latencies_ms), dtype=float)

  if arr.size == 0:
      raise ValueError("No latency observations")
  
  return {
      "mean_ms": float(arr.mean()),
      "p50_ms": float(np.percentile(arr, 50)),
      "p95_ms": float(np.percentile(arr, 95)),
      "p99_ms": float(np.percentile(arr, 99)),
      "max_ms": float(arr.max()),
  }


def catalog_coverage(recommendations: list[list[str]], catalog_size: int) -> float:
  if catalog_size <= 0:
    return 0.0
  unique_items = {item for row in recommendations for item in row}
  return len(unique_items) / catalog_size


def intra_list_diversity(
    recommendations: list[list[str]],
    categories: dict[str, str],
) -> float:
  
  values = []
  for row in recommendations:
      if len(row) < 2:
          continue
      total_pairs = 0
      different = 0
      for i in range(len(row)):
          for j in range(i + 1, len(row)):
              total_pairs += 1
              different += int(categories.get(row[i]) != categories.get(row[j]))
      if total_pairs:
          values.append(different / total_pairs)
  
  return float(np.mean(values)) if values else 0.0