from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from .metrics import evaluate_impressions, catalog_coverage
from .model import TwoTowerArtifactModel

def _find_score_column(df: pd.DataFrame) -> str | None:
  for name in ("score", "prediction", "probability", "y_score", "logit"):
    if name in df.columns:
      return name
  return None


def load_two_tower_predictions(
  predictions_path: str | Path,
) -> pd.DataFrame:
  path = Path(predictions_path)
  if not path.exists():
    raise FileNotFoundError(path)
  df = pd.read_parquet(path)
  required = {"label", "impression_id"}
  missing = required - set(df.columns)
  if missing:
    raise ValueError(f"Prediction artifact missing columns: {sorted(missing)}")
  if _find_score_column(df) is None:
    raise ValueError("Prediction artifact has no recognized score column")
  return df.reset_index(drop=True)


def evaluate_saved_two_tower_predictions(
  predictions_path: str | Path,
  k_values: tuple[int, ...] = (5, 10),
) -> dict[str, float | int]:
  df = load_two_tower_predictions(predictions_path)
  score_col = _find_score_column(df)
  assert score_col is not None
  return evaluate_impressions(
    df,
    df[score_col].to_numpy(dtype=float),
    k_values=k_values,
  )


def evaluate_two_tower_from_embeddings(
  model: TwoTowerArtifactModel,
  test_interactions: pd.DataFrame,
  k_values: tuple[int, ...] = (5, 10),
) -> dict[str, float | int]:
  scores = model.score_interactions(test_interactions)
  if "impression_id" not in test_interactions.columns:
    raise ValueError("test_interactions requires impression_id for ranking evaluation")
  return evaluate_impressions(
    test_interactions.reset_index(drop=True),
    scores,
    k_values=k_values,
  )


def load_and_compare_two_tower(
  artifacts_dir: str | Path,
) -> dict[str, object]:
  root = Path(artifacts_dir)
  baseline_metrics = json.loads(
    (root / "baseline_metrics.json").read_text(encoding="utf-8")
  )
  two_tower_metrics = evaluate_saved_two_tower_predictions(
    root / "two_tower_test_predictions.parquet"
  )
  return {
    "baseline_metrics": baseline_metrics,
    "two_tower_test_metrics": two_tower_metrics,
  }


def evaluate_embedding_coverage(
  model: TwoTowerArtifactModel,
  recommendations: list[list[str]],
) -> float:
  return catalog_coverage(
      recommendations,
      catalog_size=len(model.item_to_idx),
  )