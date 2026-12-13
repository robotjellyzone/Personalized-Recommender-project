from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate_impressions


def popularity_scores(
    train_interactions: pd.DataFrame, 
    eval_interactions: pd.DataFrame
) -> np.ndarray:
  
  counts = Counter(
      train_interactions.loc[train_interactions["label"].eq(1), "news_id"]
  )

  return np.asarray(
    [counts.get(str(x), 0) for x in eval_interactions["news_id"]],
    dtype=float
  )


def random_scores(
    eval_interactions: pd.DataFrame, 
    seed: int = 42,
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.random(len(eval_interactions))


def evaluate_baselines(
    train_interactions: pd.DataFrame,
    validation_interactions: pd.DataFrame,
    test_interactions: pd.DataFrame,
    k_values: tuple[int, ...] = (5, 10),
    seed: int = 42,
) -> dict[str, dict]:
  """Recompute Notebook 03 baseline metrics from the saved processed data."""
  outputs: dict[str, dict] = {}

  for split_name, eval_df in (
     ("validation", validation_interactions),
      ("test", test_interactions),
  ):
    
    popularity = popularity_scores(train_interactions, eval_df)
    random = random_scores(eval_df, seed=seed)
    outputs[f"popularity_{split_name}"] = evaluate_impressions(
        eval_df,
        popularity,
        k_values=k_values,
    )
    outputs[f"random_{split_name}"] = evaluate_impressions(
        eval_df,
        random,
        k_values=k_values,
    )
    
    return outputs


def load_saved_baseline_artifacts(artifacts_dir: str | Path) -> dict[str, object]:
  """Load, rather than recreate, the Notebook 03 JSON outputs."""

  root = Path(artifacts_dir)

  result: dict[str, object] = {}

  for filename in ("baseline_metrics.json", "baseline_experiment.json"):
    path = root / filename

    if not path.exists():
      raise FileNotFoundError(path)

    result[filename] = json.loads(path.read_text(encoding="utf-8"))

  return result