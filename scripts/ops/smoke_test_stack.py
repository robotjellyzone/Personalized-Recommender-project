#!/usr/bin/env python3
"""Exercise the running Docker API using the mounted, saved Notebook artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def _request_json(base_url: str, path: str, method: str = "GET", payload: dict | None = None):
  body = None if payload is None else json.dumps(payload).encode("utf-8")
  headers = {"Accept": "application/json"}
  if body is not None:
    headers["Content-Type"] = "application/json"
  request = Request(base_url.rstrip("/") + path, data=body, headers=headers, method=method)
  try:
    with urlopen(request, timeout=30) as response:
      raw = response.read().decode("utf-8")
      return response.status, json.loads(raw) if raw else {}
  except HTTPError as exc:
    raw = exc.read().decode("utf-8", errors="replace")
    try:
      detail = json.loads(raw)
    except json.JSONDecodeError:
      detail = raw
    return exc.code, detail
  except URLError as exc:
      raise RuntimeError(f"Cannot connect to API at {base_url}: {exc}") from exc


def _read_known_user(data_dir: Path) -> str:
  path = data_dir / "processed/user_to_idx.json"
  if not path.is_file():
    raise FileNotFoundError(
      f"Cannot discover a known user: {path} is missing. "
      "Run this script from the project root or pass --data-dir."
    )
  mapping = json.loads(path.read_text(encoding="utf-8"))
  if not mapping:
    raise ValueError("user_to_idx.json is empty")
  return str(next(iter(mapping)))


def run_smoke_test(
  base_url: str,
  data_dir: Path,
  user_id: str | None = None,
  k: int = 5,
  include_semantic: bool = False,
  article_title: str = "Open-source AI models and recommendation systems",
  article_category: str = "technology",
) -> dict[str, Any]:
  known_user_id = user_id or _read_known_user(data_dir)
  results: dict[str, Any] = {}

  status, payload = _request_json(base_url, "/health")
  if status != 200 or payload.get("status") != "ok":
    raise AssertionError(f"Liveness check failed: HTTP {status}, {payload}")
  results["health"] = "passed"

  status, payload = _request_json(base_url, "/ready")
  if status != 200 or payload.get("status") != "ready":
    raise AssertionError(f"Readiness check failed: HTTP {status}, {payload}")
  results["ready"] = {
    "status": "passed",
    "retrieval_mode": payload.get("retrieval_mode"),
  }

  encoded_user = quote(known_user_id, safe="")
  status, payload = _request_json(
    base_url,
    f"/recommendations/{encoded_user}?k={k}",
  )
  if status != 200 or not payload.get("recommendations"):
    raise AssertionError(
      f"Known-user recommendation failed: HTTP {status}, {payload}"
    )
  results["known_user_recommendations"] = {
    "status": "passed",
    "count": payload.get("count"),
    "mode": payload.get("mode"),
  }

  status, payload = _request_json(
    base_url,
    "/recommendations/cold-start/new-user",
    method="POST",
    payload={"k": k, "exclude": []},
  )
  if status != 200 or not payload.get("recommendations"):
    raise AssertionError(
      f"Cold-start new-user recommendation failed: HTTP {status}, {payload}"
    )
  results["new_user_cold_start"] = {
    "status": "passed",
    "count": payload.get("count"),
    "mode": payload.get("mode"),
  }

  if include_semantic:
    status, payload = _request_json(
      base_url,
      "/recommendations/cold-start/new-article",
      method="POST",
      payload={
          "title": article_title,
          "category": article_category,
          "k": k,
      },
    )
    if status != 200 or not payload.get("recommendations"):
      raise AssertionError(
        f"New-article semantic recommendation failed: HTTP {status}, {payload}"
      )
    results["new_article_semantic_cold_start"] = {
      "status": "passed",
      "count": payload.get("count"),
    }

  # Produce a known 4xx event so the error counter can be checked in the scrape.
  status, _ = _request_json(
    base_url,
    f"/recommendations/{encoded_user}?k=0",
  )
  if status != 422:
    raise AssertionError(f"Expected validation HTTP 422, received {status}")

  request = Request(base_url.rstrip("/") + "/metrics", headers={"Accept": "text/plain"})
  with urlopen(request, timeout=30) as response:
    if response.status != 200:
      raise AssertionError(f"Metrics endpoint returned HTTP {response.status}")
    metrics_text = response.read().decode("utf-8", errors="replace")
  results["metrics"] = "passed"
  required_metrics = (
    "personalizerecommender_requests_total",
    "personalizerecommender_recommendation_latency_seconds",
    "personalizerecommender_errors_total",
    "personalizerecommender_app_up",
    "personalizerecommender_app_ready",
  )
  missing = [name for name in required_metrics if name not in metrics_text]
  if missing:
    raise AssertionError(f"Metrics exposition is missing: {missing}")
  results["required_metrics"] = {name: "present" for name in required_metrics}
  return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--user-id", default=None)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument(
        "--include-semantic",
        action="store_true",
        help="Also execute new-article SentenceTransformer + FAISS inference.",
    )
    parser.add_argument("--article-title", default="Open-source AI models and recommendation systems")
    parser.add_argument("--article-category", default="technology")
    args = parser.parse_args()

    try:
        report = run_smoke_test(
            base_url=args.base_url,
            data_dir=args.data_dir,
            user_id=args.user_id,
            k=args.k,
            include_semantic=args.include_semantic,
            article_title=args.article_title,
            article_category=args.article_category,
        )
    except (AssertionError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1

    print(json.dumps({"status": "passed", "checks": report}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
