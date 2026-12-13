"""Prometheus metrics for API traffic and recommendation serving."""

from __future__ import annotations

import os

from prometheus_client import (
  CONTENT_TYPE_LATEST,
  Counter,
  Gauge,
  Histogram,
  generate_latest,
  make_asgi_app,
)

# Keep labels low-cardinality: endpoint values must be route templates such as
# /recommendations/{user_id}, never concrete paths containing user/article IDs.
REQUESTS = Counter(
  "personalizerecommender_requests_total",
  "Total HTTP requests served by the Personalize Recommender API.",
  labelnames=("endpoint", "method", "status"),
)

LATENCY = Histogram(
  "personalizerecommender_request_latency_seconds",
  "End-to-end HTTP request latency in seconds.",
  labelnames=("endpoint",),
  buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

ERROR_COUNT = Counter(
  "personalizerecommender_errors_total",
  "HTTP error responses (4xx and 5xx), grouped by route and error class.",
  labelnames=("endpoint", "method", "status", "error_type"),
)

RECOMMENDATION_REQUESTS = Counter(
  "personalizerecommender_recommendation_requests_total",
  "Requests handled by recommendation endpoints.",
  labelnames=("endpoint", "status"),
)

RECOMMENDATION_LATENCY = Histogram(
  "personalizerecommender_recommendation_latency_seconds",
  "Latency of recommendation endpoints in seconds.",
  labelnames=("endpoint",),
  buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

COPILOT = Counter(
  "personalizerecommender_copilot_total",
  "Copilot calls grouped by provider.",
  labelnames=("provider",),
)
FALLBACK = Counter(
  "personalizerecommender_llm_fallback_total",
  "Number of copilot LLM fallbacks to deterministic responses.",
)

APP_UP = Gauge(
  "personalizerecommender_app_up",
  "Whether the PersonalizeRecommender API process has initialized its ASGI app (1=up).",
)
APP_READY = Gauge(
  "personalizerecommender_app_ready",
  "Whether the core artifact-backed recommender has initialized (1=ready).",
)
APP_INFO = Gauge(
  "personalizerecommender_app_info",
  "Static personalizerecommender application metadata; model_version is a label.",
  labelnames=("model_version",),
)

APP_UP.set(1)
APP_READY.set(0)
APP_INFO.labels(model_version=os.getenv("MODEL_VERSION", "dev")).set(1)

RECOMMENDATION_ROUTE_PREFIX = "/recommendations"


def normalize_route(request) -> str:
  """Get a stable Starlette route template for metric labels and logs."""
  route = request.scope.get("route")
  route_path = getattr(route, "path", None)
  if route_path:
      return str(route_path)

  # Mounted applications (e.g. /metrics) may not expose a normal APIRoute.
  path = request.url.path
  if path == "/metrics" or path.startswith("/metrics/"):
      return "/metrics"
  return "/unmatched"


def record_request(
  *,
  endpoint: str,
  method: str,
  status_code: int,
  duration_seconds: float,
) -> None:
  """Record general HTTP, error, and recommendation metrics."""
  status = str(status_code)
  REQUESTS.labels(endpoint=endpoint, method=method, status=status).inc()
  LATENCY.labels(endpoint=endpoint).observe(duration_seconds)

  if status_code >= 400:
    error_type = "http_5xx" if status_code >= 500 else "http_4xx"
    ERROR_COUNT.labels(
      endpoint=endpoint,
      method=method,
      status=status,
      error_type=error_type,
    ).inc()

  if endpoint.startswith(RECOMMENDATION_ROUTE_PREFIX):
    RECOMMENDATION_REQUESTS.labels(endpoint=endpoint, status=status).inc()
    RECOMMENDATION_LATENCY.labels(endpoint=endpoint).observe(duration_seconds)


def render_metrics() -> tuple[bytes, str]:
  """Return Prometheus text exposition without a trailing-slash redirect."""
  return generate_latest(), CONTENT_TYPE_LATEST


def metrics_app():
  """Return the Prometheus ASGI exposition app for external integrations."""
  return make_asgi_app()


KAFKA_EVENTS_PUBLISHED = Counter(
  "personalizerecommender_kafka_events_published_total",
  "Kafka events successfully delivered by the Personalized Recommender producer.",
  labelnames=("topic",),
)

KAFKA_EVENTS_FAILED = Counter(
  "personalizerecommender_kafka_events_failed_total",
  "Kafka event publishing failures.",
  labelnames=("topic",),
)

KAFKA_EVENTS_CONSUMED = Counter(
  "personalizerecommender_kafka_events_consumed_total",
  "Kafka events successfully processed by a consumer.",
  labelnames=("topic",),
)

RAG_RETRIEVAL_TOTAL = Counter(
  "personalizerecommender_rag_retrieval_total",
  "RAG retrieval operations by outcome.",
  labelnames=("status",),
)

RAG_RETRIEVAL_LATENCY = Histogram(
  "personalizerecommender_rag_retrieval_latency_seconds",
  "Qdrant plus embedding retrieval latency in seconds.",
  buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)

RAG_DOCUMENTS_INGESTED = Counter(
  "personalizerecommender_rag_documents_ingested_total",
  "Number of RAG document chunks successfully indexed.",
)

OLLAMA_REQUESTS = Counter(
  "personalizerecommender_ollama_requests_total",
  "Ollama model requests by outcome.",
  labelnames=("status",),
)

OLLAMA_LATENCY = Histogram(
  "personalizerecommender_ollama_request_latency_seconds",
  "Ollama request latency in seconds.",
  buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
)