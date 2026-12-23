from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


class StubRecommender:
  def __init__(self):
    self.model = SimpleNamespace(user_to_idx={"u1": 0})
    self._retrieval_mode = "faiss_hnsw"
    self.last_call = None

  def recommend(self, user_id, k=10, exclude=None):
    self.last_call = ("recommend", user_id, k, exclude)
    excluded = set(exclude or set())
    candidates = [
        {"news_id": f"n{i}", "score": 1.0 / (i + 1)}
        for i in range(10)
        if f"n{i}" not in excluded
    ]
    return candidates[:k]

  def profile(self, user_id):
    self.last_call = ("profile", user_id)
    return {"user_id": user_id, "known_user": user_id in self.model.user_to_idx, "history": []}

  def recommend_new_user(self, k=10, exclude=None):
    self.last_call = ("new_user", k, exclude)
    return [{"news_id": f"popular{i}", "recommendation_reason": "popular_content"} for i in range(k)]

  def recommend_new_article(self, title, category="", k=10):
    self.last_call = ("new_article", title, category, k)
    return [{"news_id": f"article{i}", "title": title, "category": category} for i in range(k)]

  def recommend_similar_item(self, news_id, k=10):
    self.last_call = ("similar_item", news_id, k)
    if news_id == "missing":
        raise KeyError("Unknown news_id: missing")
    return [{"news_id": f"neighbor{i}"} for i in range(k)]


def client_with_stub(monkeypatch):
  from src.personalizerecommender import api

  stub = StubRecommender()
  monkeypatch.setattr(api, "_recommender", stub)
  return api, stub, TestClient(api.app)


def test_api_health_readiness_and_recommendation_contract(monkeypatch):
  _api, stub, client = client_with_stub(monkeypatch)

  health = client.get("/health")
  assert health.status_code == 200
  assert health.json()["status"] == "ok"

  ready = client.get("/ready")
  assert ready.status_code == 200
  assert ready.json()["retrieval_mode"] == "faiss_hnsw"

  response = client.get("/recommendations/u1?k=3&exclude=n1,n2")
  assert response.status_code == 200
  payload = response.json()
  assert payload["mode"] == "two_tower"
  assert payload["count"] == 3
  assert len(payload["recommendations"]) == 3
  assert stub.last_call == ("recommend", "u1", 3, {"n1", "n2"})

  profile = client.get("/users/u1/profile")
  assert profile.status_code == 200
  assert profile.json()["known_user"] is True

  assert client.get("/recommendations/u1?k=0").status_code == 422


def test_unknown_user_uses_cold_start_mode(monkeypatch):
  _, _, client = client_with_stub(monkeypatch)

  response = client.get("/recommendations/new-user?k=2")

  assert response.status_code == 200
  assert response.json()["mode"] == "cold_start_popularity_exploration"
  assert len(response.json()["recommendations"]) == 2


def test_explicit_new_user_cold_start_endpoint(monkeypatch):
  _, stub, client = client_with_stub(monkeypatch)

  response = client.post(
      "/recommendations/cold-start/new-user",
      json={"k": 3, "exclude": ["popular1"]},
  )

  assert response.status_code == 200
  assert response.json()["mode"] == "popularity_plus_exploration"
  assert response.json()["count"] == 3
  assert stub.last_call == ("new_user", 3, {"popular1"})
  assert client.post(
      "/recommendations/cold-start/new-user", json={"k": 101}
  ).status_code == 422


def test_new_article_and_similar_item_endpoints(monkeypatch):
  _, stub, client = client_with_stub(monkeypatch)

  response = client.post(
    "/recommendations/cold-start/new-article",
    json={"title": "  Open source AI  ", "category": " technology ", "k": 2},
  )
  assert response.status_code == 200
  assert response.json()["mode"] == "content_embedding_plus_popularity"
  assert response.json()["count"] == 2
  assert stub.last_call == ("new_article", "Open source AI", "technology", 2)

  similar = client.get("/recommendations/similar/n1?k=2")
  assert similar.status_code == 200
  assert similar.json()["count"] == 2
  assert stub.last_call == ("similar_item", "n1", 2)

  missing = client.get("/recommendations/similar/missing")
  assert missing.status_code == 404

  empty_title = client.post(
    "/recommendations/cold-start/new-article",
    json={"title": "", "category": "technology", "k": 2},
  )
  assert empty_title.status_code == 422


def test_api_translates_missing_runtime_dependencies(monkeypatch):
  _, stub, client = client_with_stub(monkeypatch)

  def missing_model(*args, **kwargs):
    raise RuntimeError("sentence-transformers is required")

  monkeypatch.setattr(stub, "recommend_new_article", missing_model)
  response = client.post(
    "/recommendations/cold-start/new-article",
    json={"title": "AI", "category": "technology", "k": 2},
  )
  assert response.status_code == 503
  assert "sentence-transformers" in response.json()["detail"]


def test_copilot_endpoint_uses_service(monkeypatch):
  api, _, client = client_with_stub(monkeypatch)
  monkeypatch.setattr(
      api,
      "answer",
      lambda recommender, user_id, question: {
          "answer": "Evidence-backed answer",
          "provider": "fallback",
      },
  )

  response = client.post(
      "/copilot",
      json={"user_id": "u1", "question": "Why was this article recommended?"},
  )
  assert response.status_code == 200
  assert response.json()["provider"] == "fallback"
  assert response.json()["answer"] == "Evidence-backed answer"


def test_model_api_traces_cover_routes_without_storing_sensitive_values(monkeypatch):
  api, _, client = client_with_stub(monkeypatch)
  traces = []

  class TraceSpan:
    def __init__(self, record):
      self.record = record

    def set_outputs(self, outputs):
      self.record["outputs"] = outputs

  @contextmanager
  def capture_trace(name, inputs):
    record = {"name": name, "inputs": inputs}
    traces.append(record)
    yield TraceSpan(record)

  monkeypatch.setattr(api, "trace_api_model_call", capture_trace)
  monkeypatch.setattr(
    api,
    "answer",
    lambda recommender, user_id, question: {
      "answer": "private-answer",
      "provider": "fallback",
      "sources": [{"source_id": "private-source"}],
    },
  )

  assert client.get(
    "/recommendations/private-user?k=2&exclude=private-news"
  ).status_code == 200
  assert client.post(
    "/recommendations/cold-start/new-user",
    json={"k": 2, "exclude": ["private-news"]},
  ).status_code == 200
  assert client.post(
    "/recommendations/cold-start/new-article",
    json={"title": "private-title", "category": "private-category", "k": 2},
  ).status_code == 200
  assert client.get("/recommendations/similar/private-news?k=2").status_code == 200
  assert client.post(
    "/copilot",
    json={"user_id": "private-user", "question": "private-question"},
  ).status_code == 200

  assert [trace["name"] for trace in traces] == [
    "api.recommendations",
    "api.cold_start.new_user",
    "api.cold_start.new_article",
    "api.recommendations.similar_item",
    "api.copilot",
  ]
  serialized_traces = repr(traces)
  for sensitive_value in (
    "private-user",
    "private-news",
    "private-title",
    "private-category",
    "private-question",
    "private-answer",
    "private-source",
  ):
    assert sensitive_value not in serialized_traces
  assert traces[0]["inputs"]["user_id"] == "[REDACTED]"
  assert traces[2]["inputs"]["title"] == "[REDACTED]"
  assert traces[4]["inputs"]["question"] == "[REDACTED]"
  assert traces[4]["outputs"]["provider"] == "fallback"


def test_liveness_does_not_require_artifacts(monkeypatch):
  from src.personalizerecommender import api

  monkeypatch.setattr(api, "_recommender", None)

  def should_not_load():
      pytest.fail("/health must not initialize the recommender")

  monkeypatch.setattr(api, "get_recommender", should_not_load)
  response = TestClient(api.app).get("/health")
  assert response.status_code == 200


def test_api_readiness_returns_503_when_artifacts_cannot_load(monkeypatch):
  from src.personalizerecommender import api

  monkeypatch.setattr(api, "_recommender", None)

  def unavailable_recommender(*args, **kwargs):
    raise FileNotFoundError("user_embeddings.npy missing")

  monkeypatch.setattr(api, "Recommender", unavailable_recommender)
  response = TestClient(api.app).get("/ready")
  assert response.status_code == 503
  assert "artifacts are not ready" in response.json()["detail"].lower()


def test_prometheus_metrics_endpoint_is_mounted(monkeypatch):
  _, _, client = client_with_stub(monkeypatch)
  response = client.get("/metrics")
  assert response.status_code == 200
  assert "personalizerecommender_requests_total" in response.text


def test_request_id_is_returned_and_metrics_include_recommendation_latency(monkeypatch):
    _, _, client = client_with_stub(monkeypatch)

    response = client.get(
        "/recommendations/u1?k=2",
        headers={"X-Request-ID": "trace-abc-123"},
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-abc-123"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert 'personalizerecommender_recommendation_latency_seconds_count{endpoint="/recommendations/{user_id}"}' in metrics.text
    assert 'personalizerecommender_requests_total{endpoint="/recommendations/{user_id}",method="GET",status="200"}' in metrics.text


def test_invalid_request_id_is_replaced_and_client_errors_are_counted(monkeypatch):
    _, _, client = client_with_stub(monkeypatch)

    response = client.get(
        "/recommendations/u1?k=0",
        headers={"X-Request-ID": "invalid\r\ninjected"},
    )
    assert response.status_code == 422
    request_id = response.headers["X-Request-ID"]
    assert request_id
    assert "\r" not in request_id and "\n" not in request_id

    metrics = client.get("/metrics")
    assert 'personalizerecommender_errors_total{endpoint="/recommendations/{user_id}",error_type="http_4xx",method="GET",status="422"}' in metrics.text


def test_unhandled_api_error_is_logged_and_counted_as_server_error(monkeypatch):
    _, stub, client = client_with_stub(monkeypatch)

    def unexpected_failure(user_id):
        raise TypeError("unexpected test failure")

    monkeypatch.setattr(stub, "profile", unexpected_failure)
    response = client.get(
        "/users/u1/profile",
        headers={"X-Request-ID": "error-trace-1"},
    )

    assert response.status_code == 500
    assert response.json()["request_id"] == "error-trace-1"
    assert response.headers["X-Request-ID"] == "error-trace-1"

    metrics = client.get("/metrics")
    assert 'personalizerecommender_errors_total{endpoint="/users/{user_id}/profile",error_type="http_5xx",method="GET",status="500"}' in metrics.text


def test_app_readiness_gauge_tracks_readiness_endpoint(monkeypatch):
    from src.personalizerecommender.monitoring import APP_READY

    _, _, client = client_with_stub(monkeypatch)
    APP_READY.set(0)

    health = client.get("/health")
    assert health.status_code == 200
    assert APP_READY._value.get() == 0

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert APP_READY._value.get() == 1

    metrics = client.get("/metrics")
    assert "personalizerecommender_app_ready 1.0" in metrics.text
