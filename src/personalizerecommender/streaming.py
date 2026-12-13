"""Kafka event streaming adapters for PersonalizeRecommender.

Events use a versioned JSON envelope. User identifiers are pseudonymized with
HMAC-SHA-256 before they leave the API process; raw user IDs and request
bodies are never put on Kafka.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .logging_config import get_request_id

logger = logging.getLogger(__name__)

USER_INTERACTIONS_TOPIC = "user-interactions"
RECOMMENDATION_EVENTS_TOPIC = "recommendation-events"
DEAD_LETTER_TOPIC = "dead-letter-events"

DEFAULT_TOPICS = (
  USER_INTERACTIONS_TOPIC,
  RECOMMENDATION_EVENTS_TOPIC,
  DEAD_LETTER_TOPIC,
)

_publisher: KafkaEventPublisher | None = None
_publisher_lock = threading.Lock()

def _user_key(user_id: str | None, salt: str | None = None) -> str | None:
  
  if not user_id:
    return None

  secret = salt if salt is not None else os.getenv("EVENT_USER_HASH_SALT", "")

  if not secret.strip():
    raise ValueError(
      "EVENT_USER_HASH_SALT must be set to a non-empty secret before "
      "publishing events containing a user identifier."
    )

  return hmac.new(
    secret.encode("utf-8"),
    user_id.encode("utf-8"),
    hashlib.sha256
  ).hexdigest()


def build_event(
    event_type: str,
    payload: dict[str, Any],
    *,
    user_id: str | None = None,
    request_id: str | None = None,
    occurred_at: datetime | None = None
) -> dict[str, Any]:
  """Create a privacy-conscious event envelope for Kafka."""
  timestamp = occurred_at or datetime.now(UTC)

  if timestamp.tzinfo is None:
    timestamp = timestamp.replace(tzinfo=UTC)

  return {
    "schema_version": 1,
    "event_id": str(uuid.uuid4()),
    "event_type": event_type,
    "occurred_at": timestamp.astimezone(UTC).isoformat(),
    "request_id": request_id or get_request_id(),
    "user_key": _user_key(user_id),
    "payload": payload,
  }


class KafkaEventPublisher:
  """Small wrapper around confluent-kafka Producer with explicit delivery."""
  def __init__(
    self,
    bootstrap_servers: str | None = None,
    *,
    client_id: str = "personalizerecommender-api"
  ) -> None:
    try:
      from confluent_kafka import Producer
    except ImportError as exc:
      raise RuntimeError(
        "Kafka client is unavailable; install pip install -e '.[streaming]'"
      ) from exc

    self._producer = Producer(
      {
        "bootstrap.servers": bootstrap_servers
        or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        "client.id": client_id,
        "acks": "all",
        "enable.idempotence": True,
        "retries": 5,
        "linger.ms": 5,
      }
    )

    self._poll_stop = threading.Event()
    self._poll_thread = threading.Thread(
      target=self._poll_loop,
      name="personalizerecommender-kafka-poll",
      daemon=True,
    )

    self._poll_thread.start()

  def _poll_loop(self) -> None:
    # confluent-kafka dispatches delivery callbacks when poll() is called.
    while not self._poll_stop.wait(0.1):
      self._producer.poll(0)

  def publish(
    self,
    event: dict[str, Any],
    *,
    topic: str = USER_INTERACTIONS_TOPIC,
    key: str | None = None,
    wait_for_delivery: bool = False,
    timeout: float = 5.0,
  ) -> str:
    
    event_id = str(event.get("event_id") or uuid.uuid4())
    serialised = json.dumps(
      event,
      ensure_ascii=False,
      separators=(",", ":"),
      default=str
    ).encode("utf-8")

    delivery: dict[str, Any] = {"error": None}

    def on_delivery(error, message) -> None:
      from .monitoring import KAFKA_EVENTS_FAILED, KAFKA_EVENTS_PUBLISHED

      if error is not None:
        delivery["error"] = str(error)
        KAFKA_EVENTS_FAILED.labels(topic=topic).inc()
        logger.error(
          "kafka_event_delivery_failed",
          extra={"event": "kafka_delivery_failed", "error_type": type(error).__name__},
        )
      else:
        KAFKA_EVENTS_PUBLISHED.labels(topic=topic).inc()
        logger.debug(
          "kafka_event_delivered",
          extra={"event": "kafka_delivery_succeeded"}
        )

    try:
      self._producer.produce(
        topic=topic,
        key=key.encode("utf-8") if key else None,
        value=serialised,
        on_delivery=on_delivery
      )
    except BufferError:
      self._producer.poll(0.5)
      try:
        self._producer.produce(
          topic=topic,
          key=key.encode("utf-8") if key else None,
          value=serialised,
          on_delivery=on_delivery,
        )
      except Exception:
        from .monitoring import KAFKA_EVENTS_FAILED
        KAFKA_EVENTS_FAILED.labels(topic=topic).inc()
        raise
    except Exception:
      from .monitoring import KAFKA_EVENTS_FAILED
      KAFKA_EVENTS_FAILED.labels(topic=topic).inc()
      raise 

    self._producer.poll(0)
    if wait_for_delivery:
      remaining = self._producer.flush(timeout)
      if remaining:
        raise TimeoutError(f"Kafka delivery timed out with {remaining} message(s) pending")
      if delivery["error"]:
        raise RuntimeError(f"Kafka delivery failed: {delivery['error']}")
    
    return event_id

  def flush(self, timeout: float = 10.0) -> int:
    return int(self._producer.flush(timeout))

  def close(self, timeout: float = 10.0) -> int:
    self._poll_stop.set()
    self._poll_thread.join(timeout=0.1)
    return self.flush(timeout)


class KafkaEventConsumer:
  """Manual-commit consumer that can safely sink events to JSONL."""

  def __init__(
    self, 
    *, 
    bootstrap_servers: str|None = None, 
    group_id: str = "personalizerecommender-event-sink", 
    auto_offset_reset: str = "earliest"
  ) -> None:
    try:
      from confluent_kafka import Consumer
    except ImportError as exc:
      raise RuntimeError(
        "Kafka client is unavailable; install pip install -e '.[streaming]'"
      ) from exc
    
    self._consumer = Consumer(
      {
        "bootstrap.servers": bootstrap_servers
        or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        "group.id": group_id,
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
        "auto.offset.reset": auto_offset_reset,
      }
    )

  def consume_to_jsonl(
    self,
    *,
    topic: str,
    output_path: str | Path,
    max_messages: int = 100,
    poll_timeout: float = 1.0,
    processor: Callable[[dict[str, Any]], None] | None = None,
  ) -> int:
    from confluent_kafka import KafkaError

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    self._consumer.subscribe([topic])
    consumed = 0
    try:
      with output.open("a", encoding="utf-8") as handler:
        while max_messages <= 0 or consumed < max_messages:
          message = self._consumer.poll(poll_timeout)
          if message is None:
            continue
          message_error = message.error()
          if message_error is not None:
            if message_error.code() == KafkaError._PARTITION_EOF:
              continue
            raise RuntimeError(f"Kafka consume error: {message_error}")

          message_value = message.value()
          if message_value is None:
            raise ValueError("Kafka message has no value")
          event = json.loads(message_value.decode("utf-8"))
          if not isinstance(event, dict):
            raise TypeError("Kafka event must be a JSON object")
          if processor is not None:
            processor(event)
          handler.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
          handler.flush()
          self._consumer.commit(message=message, asynchronous=False)

          from .monitoring import KAFKA_EVENTS_CONSUMED
          KAFKA_EVENTS_CONSUMED.labels(topic=topic).inc()
          consumed += 1

    finally:
      self._consumer.close()

    logger.info(
      "kafka_consume_completed",
      extra={"event": "kafka_consume_completed"},
    )

    return consumed
    
  def close(self) -> None:
    self._consumer.close()
    

def events_enabled() -> bool:
  return os.getenv("KAFKA_EVENTS_ENABLED", "false").strip().lower() in {
    "1", "true", "yes", "on"
  }


def get_publisher() -> KafkaEventPublisher:
  """Return the process-wide producer, initializing it exactly once."""
  with _publisher_lock:
    if _publisher is None:
      return KafkaEventPublisher()
    return _publisher

def close_publisher() -> None:
  """Detach and flush the process-wide producer during API shutdown."""
  global _publisher
  with _publisher_lock:
    publisher = _publisher
    _publisher = None

  if publisher is not None:
    remaining = publisher.close(timeout = 10.0)
    if remaining:
      logger.warning(
        "kafka_shutdown_pending_messages",
        extra = {"event": "kafka_shutdown_pending"},
      )


def publish_event(
  event: dict[str, Any],
  topic: str = USER_INTERACTIONS_TOPIC,
  *,
  key: str | None = None,
  wait_for_delivery: bool = False,
  timeout: float = 5.0,
) -> str:
  """Publish one event using the process-level producer."""
  return get_publisher().publish(
    event,
    topic = topic,
    key = key,
    wait_for_delivery = wait_for_delivery,
    timeout = timeout,
  )

