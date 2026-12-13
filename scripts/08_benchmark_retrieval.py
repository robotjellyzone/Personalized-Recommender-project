from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.personalizerecommender.ann import (
  BruteForceIndex,
  FaissIndex,
  evaluate_saved_retrieval_artifacts,
)
from src.personalizerecommender.data import load_processed_data
from src.personalizerecommender.metrics import retrieval_recall_at_k


def choose_users(n_users: int, queries: int, seed: int) -> list[int]:
  if n_users <= 0:
      raise ValueError("No users available")
  count = min(int(queries), n_users)
  rng = np.random.default_rng(seed)
  return rng.choice(n_users, size=count, replace=False).astype(int).tolist()


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Benchmark saved brute-force vs FAISS HNSW retrieval and compute Recall@K."
  )
  parser.add_argument("--models-dir", default="models")
  parser.add_argument("--data-dir", default="data")
  parser.add_argument("--artifacts-dir", default="artifacts")
  parser.add_argument("--queries", type=int, default=1000)
  parser.add_argument("--k", type=int, default=100)
  parser.add_argument("--ef-search", type=int, default=64)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output", default=None)
  parser.add_argument("--mlflow", action="store_true", help="Log this benchmark to the configured MLflow server.")
  parser.add_argument("--mlflow-experiment", default="personalized-recommender")

  args = parser.parse_args()

  data = load_processed_data(args.data_dir)
  n_users = len(data.user_to_idx)
  users = choose_users(n_users, args.queries, args.seed)

  benchmark = evaluate_saved_retrieval_artifacts(
    models_dir=args.models_dir,
    data_dir=args.data_dir,
    user_indices_for_benchmark=users,
    k=args.k,
    ef_search=args.ef_search,
  )

  item_embeddings = np.asarray(
        np.load(Path(args.models_dir) / "item_embeddings.npy"),
        dtype=np.float32,
  )

  user_embeddings = np.asarray(
      np.load(Path(args.models_dir) / "user_embeddings.npy"),
      dtype=np.float32,
  )
  item_map_path = Path(args.data_dir) / "processed" / "item_to_idx.json"
  if not item_map_path.exists():
      item_map_path = Path(args.data_dir) / "item_to_idx.json"
  item_map = json.loads(item_map_path.read_text(encoding="utf-8"))
  idx_to_item = {int(v): str(k) for k, v in item_map.items()}
  ids = [idx_to_item[i] for i in range(len(idx_to_item))]

  brute = BruteForceIndex(item_embeddings, ids=ids)
  ann = FaissIndex(
      Path(args.models_dir) / "faiss" / "items_hnsw_ip.faiss",
      ids=ids,
  )
  ann.set_ef_search(args.ef_search)

  positive_by_user = (
    data.test_interactions[data.test_interactions["label"].eq(1)]
    .groupby("user_idx")["item_idx"]
    .apply(set)
    .to_dict()
  )

  benchmark_test_users = [u for u in users if u in positive_by_user]
  exact_by_user = {}
  ann_by_user = {}

  benchmark_test_users = [u for u in users if u in positive_by_user]
  exact_by_user = {}
  ann_by_user = {}
  for user_idx in benchmark_test_users:
    query = user_embeddings[user_idx]
    exact = brute.search(query, args.k)
    approx = ann.search(query, args.k)
    exact_by_user[user_idx] = [int(item_map[news_id]) for news_id, _ in exact]
    ann_by_user[user_idx] = [int(item_map[news_id]) for news_id, _ in approx]

  # Reuse the shared retrieval metric semantics for test Recall@K.
  brute_test_recall = retrieval_recall_at_k(
      {u: positive_by_user[u] for u in benchmark_test_users},
      exact_by_user,
  )
  ann_test_recall = retrieval_recall_at_k(
      {u: positive_by_user[u] for u in benchmark_test_users},
      ann_by_user,
  )

  benchmark["test_recall_at_k"] = {
    "k": args.k,
    "users": len(benchmark_test_users),
    "brute_force": brute_test_recall,
    "faiss_hnsw": ann_test_recall,
  }

  text = json.dumps(benchmark, indent=2, default=str)
  print(text)

  if args.output:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved retrieval benchmark: {path}")

  if args.mlflow:
    from personalizerecommender.tracking import log_run

    tracking_result = log_run(
      metrics=benchmark,
      params={"command": "08_benchmark_retrieval", "k": args.k, "queries": args.queries, "ef_search": args.ef_search, "seed": args.seed},
      artifact_paths=[args.output] if args.output else [],
      experiment_name=args.mlflow_experiment,
      run_name="ann-retrieval-benchmark",
      tags={"source": "cli", "notebook_stage": "05"},
      strict=True,
    )
    print(json.dumps({"mlflow": tracking_result}, indent=2))


if __name__ == "__main__":
  main()