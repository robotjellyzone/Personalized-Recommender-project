from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.personalizerecommender.data import validate_saved_artifacts


def main() -> None:

  parser = argparse.ArgumentParser(description="Validate artifact contract...")

  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--output", default=None, help="Optional JSON report path.")

  args = parser.parse_args()

  result = validate_saved_artifacts(
      data_dir=args.data_dir,
      models_dir=args.models_dir,
      artifacts_dir=args.artifacts_dir
  )

  payload = {
    "command": "01_validate_data",
    "status": "passed",
    **result,
  }

  text = json.dumps(payload, indent=2, sort_keys=True)

  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved validation report: {path}")


if __name__ == "__main__":
  main()