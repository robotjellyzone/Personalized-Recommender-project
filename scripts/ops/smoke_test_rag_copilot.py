from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test a real-user RAG copilot request.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--user-map", default="data/processed/user_to_idx.json")
    parser.add_argument("--question", default="What does the recommendation diversity policy say?")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    import json as json_module
    mapping = json_module.loads(Path(args.user_map).read_text(encoding="utf-8"))
    if not mapping:
        raise SystemExit("User mapping is empty")
    user_id = next(iter(mapping))
    response = httpx.post(
        f"{args.api_url.rstrip('/')}/copilot",
        json={"user_id": str(user_id), "question": args.question},
        timeout=args.timeout,
    )
    response.raise_for_status()
    result = response.json()
    output = {
        "user_id_source": "first entry in saved user_to_idx mapping",
        "provider": result.get("provider"),
        "orchestration": result.get("orchestration", "legacy"),
        "answer_present": bool(result.get("answer")),
        "source_count": len(result.get("sources", [])),
        "answer": result.get("answer"),
    }
    print(json.dumps(output, indent=2))
    if not output["answer_present"]:
        raise SystemExit("Copilot returned an empty answer")


if __name__ == "__main__":
    main()
