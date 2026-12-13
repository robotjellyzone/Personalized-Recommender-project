#!/usr/bin/env python3
"""Preflight the saved Notebook 01-06 artifacts required by the API container."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_artifacts(
    data_dir: Path,
    models_dir: Path,
    artifacts_dir: Path,
    require_content_index: bool = False,
    require_hnsw: bool = False,
) -> dict[str, Any]:
    required = [
        data_dir / "processed/news.parquet",
        data_dir / "processed/train_interactions.parquet",
        data_dir / "processed/user_to_idx.json",
        data_dir / "processed/item_to_idx.json",
        models_dir / "user_embeddings.npy",
        models_dir / "item_embeddings.npy",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required API artifacts:\n  - " + "\n  - ".join(missing)
        )
    if not artifacts_dir.exists() or not artifacts_dir.is_dir():
        raise FileNotFoundError(f"Artifacts directory does not exist: {artifacts_dir}")

    users = _read_json(data_dir / "processed/user_to_idx.json")
    items = _read_json(data_dir / "processed/item_to_idx.json")
    user_embeddings = np.load(models_dir / "user_embeddings.npy", mmap_mode="r")
    item_embeddings = np.load(models_dir / "item_embeddings.npy", mmap_mode="r")

    if user_embeddings.ndim != 2 or item_embeddings.ndim != 2:
        raise ValueError("user_embeddings.npy and item_embeddings.npy must be 2D")
    if user_embeddings.shape[0] != len(users):
        raise ValueError(
            f"User map has {len(users)} rows but user_embeddings has "
            f"{user_embeddings.shape[0]}"
        )
    if item_embeddings.shape[0] != len(items):
        raise ValueError(
            f"Item map has {len(items)} rows but item_embeddings has "
            f"{item_embeddings.shape[0]}"
        )
    if user_embeddings.shape[1] != item_embeddings.shape[1]:
        raise ValueError("User and item embedding dimensions do not match")
    if not np.isfinite(user_embeddings).all() or not np.isfinite(item_embeddings).all():
        raise ValueError("Saved user/item embeddings contain NaN or Inf")

    user_indices = sorted(int(value) for value in users.values())
    item_indices = sorted(int(value) for value in items.values())
    if user_indices != list(range(len(users))):
        raise ValueError("user_to_idx.json indices must be contiguous from zero")
    if item_indices != list(range(len(items))):
        raise ValueError("item_to_idx.json indices must be contiguous from zero")

    news = pd.read_parquet(data_dir / "processed/news.parquet")
    train = pd.read_parquet(data_dir / "processed/train_interactions.parquet")
    if "news_id" not in news.columns:
        raise ValueError("news.parquet must contain news_id")
    if news["news_id"].astype(str).duplicated().any():
        raise ValueError("news.parquet contains duplicate news_id values")
    required_interaction_columns = {"user_idx", "item_idx", "news_id", "label"}
    missing_columns = required_interaction_columns - set(train.columns)
    if missing_columns:
        raise ValueError(
            "train_interactions.parquet is missing columns: "
            + ", ".join(sorted(missing_columns))
        )
    news_ids = set(news["news_id"].astype(str))
    item_ids = set(str(key) for key in items)
    if news_ids != item_ids:
        raise ValueError(
            "news.parquet news_id values and item_to_idx.json keys do not match"
        )

    hnsw_path = models_dir / "faiss" / "items_hnsw_ip.faiss"
    flat_path = models_dir / "faiss" / "items_flat_ip.faiss"
    chosen_index = hnsw_path if hnsw_path.is_file() else flat_path
    if require_hnsw and not hnsw_path.is_file():
        raise FileNotFoundError(f"Required HNSW index not found: {hnsw_path}")
    if not chosen_index.is_file():
        raise FileNotFoundError(
            "Neither models/faiss/items_hnsw_ip.faiss nor "
            "models/faiss/items_flat_ip.faiss exists"
        )

    index_validation = "not_checked_faiss_not_installed"
    try:
        import faiss  # type: ignore[import-not-found]

        index = faiss.read_index(str(chosen_index))
        if int(index.ntotal) != len(items):
            raise ValueError(
                f"FAISS index contains {index.ntotal} vectors, expected {len(items)}"
            )
        if int(index.d) != int(item_embeddings.shape[1]):
            raise ValueError(
                f"FAISS dimension {index.d} differs from item embedding dimension "
                f"{item_embeddings.shape[1]}"
            )
        index_validation = "passed"
    except ImportError:
        pass

    content_dir = models_dir / "cold_start"
    content_embeddings_path = content_dir / "article_content_embeddings.npy"
    content_index_path = content_dir / "article_content.faiss"
    content_status = "not_required"
    if require_content_index or content_embeddings_path.exists() or content_index_path.exists():
        if not content_embeddings_path.is_file() or not content_index_path.is_file():
            if require_content_index:
                raise FileNotFoundError(
                    "New-article cold start requires both "
                    f"{content_embeddings_path} and {content_index_path}"
                )
            content_status = "incomplete_optional_content_index"
        else:
            content_embeddings = np.load(content_embeddings_path, mmap_mode="r")
            if content_embeddings.ndim != 2 or content_embeddings.shape[0] != len(news):
                raise ValueError(
                    "article_content_embeddings.npy must be 2D and have one row per news item"
                )
            try:
                import faiss  # type: ignore[import-not-found]

                content_index = faiss.read_index(str(content_index_path))
                if int(content_index.ntotal) != len(news):
                    raise ValueError(
                        "Content FAISS index size must equal news catalog size"
                    )
                if int(content_index.d) != int(content_embeddings.shape[1]):
                    raise ValueError(
                        "Content FAISS dimension differs from content embedding dimension"
                    )
                content_status = "passed"
            except ImportError:
                content_status = "files_present_faiss_not_installed_for_preflight"

    optional_artifacts = [
        "ann_retrieval_metrics.json",
        "baseline_experiment.json",
        "baseline_metrics.json",
        "cold_start_metrics.json",
        "two_tower_test_predictions.parquet",
        "two_tower_training_history.csv",
    ]
    optional_present = [name for name in optional_artifacts if (artifacts_dir / name).is_file()]

    return {
        "status": "passed",
        "data_dir": str(data_dir.resolve()),
        "models_dir": str(models_dir.resolve()),
        "artifacts_dir": str(artifacts_dir.resolve()),
        "users": len(users),
        "items": len(items),
        "news_rows": int(len(news)),
        "training_interaction_rows": int(len(train)),
        "positive_training_interactions": int((train["label"] == 1).sum()),
        "embedding_dimension": int(item_embeddings.shape[1]),
        "retrieval_index": chosen_index.name,
        "retrieval_index_validation": index_validation,
        "content_index_validation": content_status,
        "optional_experiment_artifacts_present": optional_present,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--require-content-index", action="store_true")
    parser.add_argument("--require-hnsw", action="store_true")
    args = parser.parse_args()

    try:
        report = validate_artifacts(
            args.data_dir,
            args.models_dir,
            args.artifacts_dir,
            require_content_index=args.require_content_index,
            require_hnsw=args.require_hnsw,
        )
    except Exception as exc:  # CLI boundary: produce a concise diagnostic.
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
