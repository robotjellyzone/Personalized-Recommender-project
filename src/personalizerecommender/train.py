from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pandas as pd

from .model import TwoTowerArtifactModel

@dataclass(frozen=True)
class TwoTowerRunArtifacts:
  """Saved outputs from Notebook 04; no retraining occurs here."""

  models_dir: Path
  data_dir: Path
  artifacts_dir: Path

  @property
  def checkpoint(self) -> Path:
    return self.models_dir / "two_tower_best.pt"

  @property
  def metadata(self) -> Path:
    return self.models_dir / "two_tower_metadata.json"

  @property
  def history(self) -> Path:
    return self.artifacts_dir / "two_tower_training_history.csv"

  @property
  def predictions(self) -> Path:
    return self.artifacts_dir / "two_tower_test_predictions.parquet"


def load_two_tower_run(
  models_dir: str | Path,
  data_dir: str | Path,
  artifacts_dir: str | Path,
) -> tuple[TwoTowerRunArtifacts, TwoTowerArtifactModel]:

  run = TwoTowerRunArtifacts(
    models_dir=Path(models_dir),
    data_dir=Path(data_dir),
    artifacts_dir=Path(artifacts_dir),
  )

  for path in (run.checkpoint, run.metadata, run.history, run.predictions):
    if not path.exists():
      raise FileNotFoundError(path)

  model = TwoTowerArtifactModel.load(run.models_dir, run.data_dir)

  return run, model


def training_history_summary(history_path: str | Path) -> dict[str, float | int]:
  
  df = pd.read_csv(history_path)
  result: dict[str, float | int] = {"epochs_recorded": int(len(df))}
  
  for column in ("loss", "train_loss", "validation_loss", "val_loss"):
    if column in df.columns and len(df):
      result[f"final_{column}"] = float(df[column].iloc[-1])
  
  return result


def checkpoint_metadata(models_dir: str | Path) -> dict:
  path = Path(models_dir) / "two_tower_metadata.json"
  return json.loads(path.read_text(encoding="utf-8")) 