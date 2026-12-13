from __future__ import annotations

from fastapi.testclient import TestClient


def test_interaction_endpoint_requires_kafka_enabled(monkeypatch):
    from src.personalizerecommender import api

    monkeypatch.setattr(api, "events_enabled", lambda: False)
    response = TestClient(api.app).post(
        "/events/interactions",
        json={"user_id": "u1", "news_id": "n1", "event_type": "click"},
    )
    assert response.status_code == 503


def test_interaction_endpoint_publishes_hashed_user_event(monkeypatch):
    from src.personalizerecommender import api

    captured = {}
    monkeypatch.setattr(api, "events_enabled", lambda: True)

    def fake_build_event(event_type, payload, **kwargs):
        captured["build_kwargs"] = kwargs
        return {
            "event_id": "event-123",
            "event_type": event_type,
            "user_key": "hashed-user-key",
            "payload": payload,
        }

    monkeypatch.setattr(api, "build_event", fake_build_event)

    def fake_publish(event, topic, **kwargs):
        captured.update(event=event, topic=topic, kwargs=kwargs)
        return event["event_id"]

    monkeypatch.setattr(api, "publish_event", fake_publish)
    response = TestClient(api.app).post(
        "/events/interactions",
        json={"user_id": "u-private", "news_id": "n1", "event_type": "click"},
    )
    assert response.status_code == 202
    assert response.json()["accepted"] is True
    assert captured["topic"] == "user-interactions"
    assert captured["kwargs"]["wait_for_delivery"] is True
    assert captured["event"]["user_key"] == "hashed-user-key"
    assert captured["build_kwargs"]["user_id"] == "u-private"
    assert "u-private" not in str(captured["event"])


def test_interaction_endpoint_returns_503_when_delivery_fails(monkeypatch):
    from src.personalizerecommender import api

    monkeypatch.setattr(api, "events_enabled", lambda: True)
    monkeypatch.setattr(api, "build_event", lambda *args, **kwargs: {"event_id": "e1"})
    monkeypatch.setattr(api, "publish_event", lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("timeout")))
    response = TestClient(api.app).post(
        "/events/interactions",
        json={"user_id": "u1", "news_id": "n1", "event_type": "impression"},
    )
    assert response.status_code == 503


def test_interaction_endpoint_returns_503_when_user_hash_salt_is_missing(monkeypatch):
    from src.personalizerecommender import api

    monkeypatch.setattr(api, "events_enabled", lambda: True)
    monkeypatch.delenv("EVENT_USER_HASH_SALT", raising=False)
    monkeypatch.setattr(api, "publish_event", lambda *args, **kwargs: "should-not-publish")
    response = TestClient(api.app).post(
        "/events/interactions",
        json={"user_id": "u1", "news_id": "n1", "event_type": "click"},
    )
    assert response.status_code == 503
    assert "delivery" in response.json()["detail"].lower()
