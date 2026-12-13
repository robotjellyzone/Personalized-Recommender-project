from __future__ import annotations

import argparse
import json
import os

from src.personalizerecommender.streaming import (
  RECOMMENDATION_EVENTS_TOPIC,
  USER_INTERACTIONS_TOPIC,
  KafkaEventConsumer,
)


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Consume Personalized Recommender Kafka events into an append-only JSONL sink."
  )

  parser.add_argument(
    "--topic",
    choices=(USER_INTERACTIONS_TOPIC, RECOMMENDATION_EVENTS_TOPIC),
    default=USER_INTERACTIONS_TOPIC,
  )
  parser.add_argument(
    "--bootstrap-servers",
    default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
  )

  parser.add_argument("--group-id", default="personalizerecommender-local-event-sink")
  parser.add_argument("--output", default="data/events/kafka-events.jsonl")
  parser.add_argument(
    "--max-messages",
    type=int,
    default=100,
    help="Stop after this many records; use 0 to consume until interrupted.",
  )

  parser.add_argument("--poll-timeout", type=float, default=1.0)
    
  args = parser.parse_args()

  if args.max_messages < 0 or args.poll_timeout <= 0:
    raise SystemExit("max-messages must be >= 0 and poll-timeout must be > 0")

  consumer = KafkaEventConsumer(
    bootstrap_servers=args.bootstrap_servers,
    group_id=args.group_id,
  )
  count = consumer.consume_to_jsonl(
    topic=args.topic,
    output_path=args.output,
    max_messages=args.max_messages,
    poll_timeout=args.poll_timeout,
  )
  
  print(json.dumps({"topic": args.topic, "messages_written": count, "output": args.output}))


if __name__ == "__main__":
  main()
