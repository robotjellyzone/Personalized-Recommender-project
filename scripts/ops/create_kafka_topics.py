from __future__ import annotations

import argparse
import json
import os

from src.personalizerecommender.streaming import DEFAULT_TOPICS


def main() -> None:
  parser = argparse.ArgumentParser(description="Create PersonalizeRecommender Kafka topics if missing.")
  parser.add_argument(
    "--bootstrap-servers",
    default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
  )
  parser.add_argument("--partitions", type=int, default=3)
  parser.add_argument("--replication-factor", type=int, default=1)
  args = parser.parse_args()

  if args.partitions < 1 or args.replication_factor < 1:
    raise SystemExit("partitions and replication-factor must be positive")

  try:
    from confluent_kafka.admin import AdminClient, NewTopic
  except ImportError as exc:
    raise SystemExit("Install Kafka support: pip install -e '.[streaming]'") from exc

  admin = AdminClient({"bootstrap.servers": args.bootstrap_servers})
  metadata = admin.list_topics(timeout=10)
  existing = set(metadata.topics)
  requested = [topic for topic in DEFAULT_TOPICS if topic not in existing]
  if not requested:
    print(json.dumps({"created": [], "existing": list(DEFAULT_TOPICS)}, indent=2))
    return

  futures = admin.create_topics(
    [
      NewTopic(
        topic,
        num_partitions=args.partitions,
        replication_factor=args.replication_factor,
      )
      for topic in requested
    ],
    request_timeout=15,
  )

  created = []
  for topic, future in futures.items():
    future.result()
    created.append(topic)
  print(json.dumps({"created": created, "existing": sorted(existing)}, indent=2))

if __name__ == "__main__":
  main()
