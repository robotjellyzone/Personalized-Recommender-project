from __future__ import annotations

import hashlib
import hmac
import json
import sys
from types import SimpleNamespace

import pytest

from src.personalizerecommender.streaming import (
  KafkaEventPublisher,
  build_event,
  events_enabled,
)


def test_build_event_hashes_user_and_does_not_include_raw_user_id(monkeypatch):
  monkeypatch.setenv("EVENT_USER_HASH_SALT", "test-secret")
  event = build_event(
      "user_click",
      {"news_id": "N42", "event_type": "click"},
      user_id="user-private-123",
      request_id="req-123",
  )
  assert event["event_type"] == "user_click"
  assert event["request_id"] == "req-123"
  expected = hmac.new(
      b"test-secret",
      b"user-private-123",
      hashlib.sha256,
  ).hexdigest()
  assert event["user_key"] == expected
  assert "user-private-123" not in json.dumps(event)
  assert event["schema_version"] == 1

def test_user_key_is_stable_per_salt_and_changes_when_salt_changes():
  from src.personalizerecommender.streaming import _user_key

  first = _user_key("user-1", "salt-a")
  assert first == _user_key("user-1", "salt-a")
  assert first != _user_key("user-1", "salt-b")
  assert first != _user_key("user-2", "salt-a")

def test_build_event_requires_secret_for_user_identifiers(monkeypatch):
  monkeypatch.delenv("EVENT_USER_HASH_SALT", raising=False)
  with pytest.raises(ValueError, match="EVENT_USER_HASH_SALT"):
    build_event("user_click", {"news_id": "N1"}, user_id="user-1")


def test_events_enabled_is_false_by_default(monkeypatch):
  monkeypatch.delenv("KAFKA_EVENTS_ENABLED", raising=False)
  assert events_enabled() is False
  monkeypatch.setenv("KAFKA_EVENTS_ENABLED", "true")
  assert events_enabled() is True

def test_kafka_publisher_produce_and_confirm_delivery(monkeypatch):
  monkeypatch.setenv("EVENT_USER_HASH_SALT", "test-secret")
  calls = {"config": None, "record": None, "flushed": False}

  class FakeProducer:
      def __init__(self, config):
          calls["config"] = config

      def produce(self, **kwargs):
          calls["record"] = kwargs
          kwargs["on_delivery"](None, SimpleNamespace(topic=lambda: kwargs["topic"]))

      def poll(self, timeout):
          return 0

      def flush(self, timeout):
          calls["flushed"] = True
          return 0

  fake_module = SimpleNamespace(Producer=FakeProducer)
  monkeypatch.setitem(sys.modules, "confluent_kafka", fake_module)
  publisher = KafkaEventPublisher("localhost:9092")
  event = build_event("user_click", {"news_id": "N1"}, user_id="U1")
  event_id = publisher.publish(
      event,
      topic="user-interactions",
      key=event["user_key"],
      wait_for_delivery=True,
  )
  assert event_id == event["event_id"]
  assert calls["config"]["bootstrap.servers"] == "localhost:9092"
  assert calls["record"]["topic"] == "user-interactions"
  assert calls["flushed"] is True
  publisher.close()


def test_missing_kafka_client_has_actionable_error(monkeypatch):
  monkeypatch.setitem(sys.modules, "confluent_kafka", None)
  with pytest.raises(RuntimeError, match="streaming"):
    KafkaEventPublisher("localhost:9092")


def test_consumer_writes_event_before_committing_offset(tmp_path, monkeypatch):
  class FakeKafkaError:
    _PARTITION_EOF = -191

  class FakeMessage:
    def __init__(self):
      self._value = json.dumps({"event_id": "e-1", "event_type": "user_click"}).encode()

    def error(self):
      return None

    def value(self):
      return self._value

  class FakeConsumer:
    def __init__(self, config):
      self.config = config
      self.message = FakeMessage()
      self.commits = 0
      self.closed = False

    def subscribe(self, topics):
      self.topics = topics

    def poll(self, timeout):
      if self.message is not None:
        result, self.message = self.message, None
        return result
      return None

    def commit(self, message=None, asynchronous=True):
      self.commits += 1

    def close(self):
      self.closed = True

  fake_module = SimpleNamespace(Consumer=FakeConsumer, KafkaError=FakeKafkaError)
  monkeypatch.setitem(sys.modules, "confluent_kafka", fake_module)
  from src.personalizerecommender.streaming import KafkaEventConsumer

  consumer = KafkaEventConsumer(bootstrap_servers="localhost:9092")
  output = tmp_path / "events.jsonl"
  consumed = consumer.consume_to_jsonl(
    topic="user-interactions",
    output_path=output,
    max_messages=1,
    poll_timeout=0.01,
  )
  assert consumed == 1
  assert json.loads(output.read_text(encoding="utf-8").strip())["event_id"] == "e-1"
  assert consumer._consumer.commits == 1
  assert consumer._consumer.closed is True


def test_consumer_rejects_message_without_value(tmp_path, monkeypatch):
  class FakeMessage:
    def error(self):
      return None

    def value(self):
      return None

  class FakeConsumer:
    def __init__(self, config):
      self.message = FakeMessage()

    def subscribe(self, topics):
      pass

    def poll(self, timeout):
      return self.message

    def close(self):
      pass

  class FakeKafkaError:
    _PARTITION_EOF = -191

  fake_module = SimpleNamespace(Consumer=FakeConsumer, KafkaError=FakeKafkaError)
  monkeypatch.setitem(sys.modules, "confluent_kafka", fake_module)
  from src.personalizerecommender.streaming import KafkaEventConsumer

  consumer = KafkaEventConsumer(bootstrap_servers="localhost:9092")
  with pytest.raises(ValueError, match="Kafka message has no value"):
    consumer.consume_to_jsonl(
      topic="user-interactions",
      output_path=tmp_path / "events.jsonl",
      max_messages=1,
    )