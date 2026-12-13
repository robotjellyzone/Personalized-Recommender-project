from __future__ import annotations

import argparse
import json
import os

from src.personalizerecommender.streaming import (
  USER_INTERACTIONS_TOPIC,
  build_event,
)


def main() -> None:

  parser = argparse.ArgumentParser(description="Publish a synthetic event to Kafka for testing.")
  parser.add_argument("--bootstrap-servers", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
  parser.add_argument("--topic", default=USER_INTERACTIONS_TOPIC)
  parser.add_argument("--event-type", default="click")
  parser.add_argument("--user-id", default="demo-user-001")
  parser.add_argument("--news-id", default="demo-news-001")

  args = parser.parse_args()

  # Use a one-off publisher so the explicit bootstrap override is honored.
  from src.personalizerecommender.streaming import KafkaEventPublisher

  publisher = KafkaEventPublisher(args.bootstrap_servers, client_id="personalizedrecommender-demo-producer")

  event = build_event(
    args.event_type,
    {"news_id": args.news_id, "source": "demo-cli"},
    user_id=args.user_id,
  )

  try:
    event_id = publisher.publish(
      event,
      topic=args.topic,
      key=event["user_key"],
      wait_for_delivery=True,
    )

    print(
      json.dumps(
        {"published": True, "event_id": event_id, "topic": args.topic},
        indent=2,
      )
    )
  finally:
    publisher.close()


if __name__ == "__main__":
  main()