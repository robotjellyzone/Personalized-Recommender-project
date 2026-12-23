from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .copilot import answer, close_copilot, copilot_health
from .logging_config import configure_logging, reset_request_id, set_request_id
from .monitoring import APP_READY, normalize_route, record_request, render_metrics
from .tracing import set_trace_outputs, trace_api_model_call

# from .observability import LATENCY, REQUESTS, configure_logging, metrics_apps
from .recommender import Recommender
from .streaming import (
  RECOMMENDATION_EVENTS_TOPIC,
  USER_INTERACTIONS_TOPIC,
  build_event,
  events_enabled,
  publish_event,
)

configure_logging()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI):
  """Flush queued Kafka messages as the API process shuts down."""
  try:
    yield
  finally:
    from .streaming import close_publisher

    try:
      close_copilot()
    finally:
      close_publisher()

app = FastAPI(
  title="PersonalizeRecommender API",
  version="2.0.0",
  description=(
    "Personalized article discovery with two-tower retrieval, cold-start "
    "recommendations, and a grounded recommendation copilot."
  ),
  lifespan=lifespan,
)
_recommender: Recommender | Any | None = None
_recommender_lock = threading.Lock()


class CopilotRequest(BaseModel):
  user_id: str = Field(min_length=1, max_length=128)
  question: str = Field(min_length=1, max_length=2000)


class NewUserRequest(BaseModel):
  k: int = Field(default=10, ge=1, le=100)
  exclude: list[str] = Field(default_factory=list, max_length=500)


class NewArticleRequest(BaseModel):
  title: str = Field(min_length=1, max_length=1000)
  category: str = Field(default="", max_length=100)
  k: int = Field(default=10, ge=1, le=100)

  @field_validator("title")
  @classmethod
  def title_must_not_be_whitespace(cls, value: str) -> str:
    if not value.strip():
      raise ValueError("title must contain non-whitespace characters")
    return value

class InteractionEventRequest(BaseModel):
  """A user action submitted by a client for asynchronous downstream use."""

  user_id: str = Field(min_length=1, max_length=128)
  news_id: str = Field(min_length=1, max_length=128)
  event_type: Literal["impression", "click", "dismiss", "save", "share"]
  occurred_at: datetime | None = None

def get_recommender():
  """Load the artifact-backed recommender lazily on the first request."""
  global _recommender
  if _recommender is None:
    with _recommender_lock:
      if _recommender is None:
        try:
          _recommender = Recommender(
            settings.artifacts,
            data_dir=settings.data_dir,
            models_dir=settings.models_dir,
          )
          APP_READY.set(1)
        except Exception as exc:  # fail closed; /health remains a liveness check
          APP_READY.set(0)
          logger.exception("recommender_artifact_load_failed")
          raise HTTPException(
            status_code=503,
            detail=(
              "Recommendation artifacts are not ready. Check the data/, "
              "models/, and artifacts/ paths and required dependencies."
            ),
          ) from exc
  return _recommender


def _safe_call(callable_, *args, **kwargs):
    """Translate expected domain/runtime failures into appropriate HTTP codes."""
    try:
      return callable_(*args, **kwargs)
    except KeyError as exc:
      raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except ValueError as exc:
      raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
      logger.exception("recommendation_dependency_unavailable")
      raise HTTPException(status_code=503, detail=str(exc)) from exc


_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
REQUEST_ID_HEADER = "X-Request-ID"


def _resolve_request_id(request: Request) -> str:
    """Accept a safe caller request ID or generate a UUID for this request."""
    supplied = request.headers.get(REQUEST_ID_HEADER, "").strip()
    if supplied and _REQUEST_ID_PATTERN.fullmatch(supplied):
        return supplied
    return str(uuid.uuid4())


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
  """Attach a request ID, record metrics, and emit one structured access log."""
  request_id = _resolve_request_id(request)
  request.state.request_id = request_id
  context_token = set_request_id(request_id)
  started_at = time.perf_counter()
  route = "/unmatched"
  status_code = 500
  response = None
  failure: Exception | None = None

  try:
    response = await call_next(request)
    status_code = response.status_code
    route = normalize_route(request)
  except Exception as exc:  # noqa: BLE001 - convert unexpected errors to a safe 500
    failure = exc
    status_code = 500
    route = normalize_route(request)
    response = JSONResponse(
      status_code=500,
      content={
        "detail": "Internal server error",
        "request_id": request_id,
      },
    )
  finally:
    elapsed_seconds = time.perf_counter() - started_at
    duration_ms = round(elapsed_seconds * 1000.0, 3)
    route = route or normalize_route(request)

    record_request(
      endpoint=route,
      method=request.method,
      status_code=status_code,
      duration_seconds=elapsed_seconds,
    )

    log_fields = {
      "request_id": request_id,
      "http_method": request.method,
      "http_route": route,
      "http_status_code": status_code,
      "duration_ms": duration_ms,
    }

    if failure is not None:
      log_fields["error_type"] = type(failure).__name__
      logger.error(
        "http_request_failed",
        extra=log_fields,
        exc_info=(type(failure), failure, failure.__traceback__),
      )
    elif status_code >= 500:
      logger.error("http_request_completed_with_server_error", extra=log_fields)
    elif status_code >= 400:
      logger.warning("http_request_completed_with_client_error", extra=log_fields)
    else:
      logger.info("http_request_completed", extra=log_fields)

    reset_request_id(context_token)

  assert response is not None
  response.headers[REQUEST_ID_HEADER] = request_id
  return response


def _publish_recommendation_event(
  event_type: str,
  payload: dict[str, Any],
  *,
  user_id: str | None = None,
) -> None:
  """Best-effort side-channel event; recommendation responses never depend on Kafka."""
  if not events_enabled():
    return
  topic = RECOMMENDATION_EVENTS_TOPIC
  try:
    event = build_event(event_type, payload, user_id=user_id)
    publish_event(
        event,
        topic=topic,
        key=event.get("user_key"),
        wait_for_delivery=False,
    )
  except Exception as exc:
    logger.exception("recommendation_event_publish_failed", extra={"error_type": type(exc).__name__})


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
  """Liveness endpoint; does not load model artifacts."""
  return {"status": "ok", "model_version": settings.model_version}


@app.get("/ready", tags=["operations"])
def ready() -> dict[str, str]:
  """Readiness endpoint; verifies recommendation artifacts can load."""
  recommender = get_recommender()
  APP_READY.set(1)
  mode = getattr(recommender, "_retrieval_mode", "configured")
  return {
    "status": "ready",
    "model_version": settings.model_version,
    "retrieval_mode": str(mode),
  }


@app.get("/recommendations/{user_id}", tags=["recommendations"])
def recommendations(
    user_id: str,
    k: int = Query(default=10, ge=1, le=100),
    exclude: str = Query(default="", description="Comma-separated news IDs to exclude."),
) -> dict[str, Any]:
  """Return personalized results; unknown users use the cold-start fallback."""
  excluded = {item.strip() for item in exclude.split(",") if item.strip()}
  with trace_api_model_call(
    "api.recommendations",
    {
      "model_version": settings.model_version,
      "user_id": "[REDACTED]",
      "k": k,
      "exclude_count": len(excluded),
    },
  ) as trace:
    recommender = get_recommender()
    result = _safe_call(recommender.recommend, user_id, k=k, exclude=excluded)
    if not result:
      raise HTTPException(status_code=404, detail="No recommendations available")

    model = getattr(recommender, "model", None)
    user_map = getattr(model, "user_to_idx", {})
    mode = "two_tower" if user_id in user_map else "cold_start_popularity_exploration"

    _publish_recommendation_event(
      "recommendation_served",
      {
        "mode": mode,
        "result_count": len(result),
        "news_ids": [str(row.get("news_id")) for row in result if row.get("news_id")],
      },
      user_id=user_id,
    )

    set_trace_outputs(
      trace,
      {
        "model_version": settings.model_version,
        "mode": mode,
        "recommendation_count": len(result),
      },
      trace_name="api.recommendations",
    )
    return {
      "user_id": user_id,
      "mode": mode,
      "count": len(result),
      "recommendations": result,
    }


@app.get("/users/{user_id}/profile", tags=["recommendations"])
def profile(user_id: str) -> dict[str, Any]:
  return _safe_call(get_recommender().profile, user_id)


@app.post("/recommendations/cold-start/new-user", tags=["cold-start"])
def new_user_recommendations(request: NewUserRequest) -> dict[str, Any]:
  """Popularity + deterministic exploration for a user with no history."""
  excluded = {item.strip() for item in request.exclude if item.strip()}
  with trace_api_model_call(
    "api.cold_start.new_user",
    {
      "model_version": settings.model_version,
      "k": request.k,
      "exclude_count": len(excluded),
    },
  ) as trace:
    recommender = get_recommender()
    results = _safe_call(
      recommender.recommend_new_user,
      k=request.k,
      exclude=excluded,
    )

    _publish_recommendation_event(
      "cold_start_new_user_recommendations_served",
      {"result_count": len(results), "news_ids": [str(row.get("news_id")) for row in results if row.get("news_id")]},
    )

    set_trace_outputs(
      trace,
      {
        "model_version": settings.model_version,
        "mode": "popularity_plus_exploration",
        "recommendation_count": len(results),
      },
      trace_name="api.cold_start.new_user",
    )
    return {
      "mode": "popularity_plus_exploration",
      "count": len(results),
      "recommendations": results,
    }


@app.post("/recommendations/cold-start/new-article", tags=["cold-start"])
def new_article_recommendations(request: NewArticleRequest) -> dict[str, Any]:
  """Find catalog neighbors for a new article using SentenceTransformer + FAISS."""
  title = request.title.strip()
  category = request.category.strip()
  with trace_api_model_call(
    "api.cold_start.new_article",
    {
      "model_version": settings.model_version,
      "title": "[REDACTED]",
      "title_length": len(title),
      "category": "[REDACTED]",
      "category_length": len(category),
      "k": request.k,
    },
  ) as trace:
    recommender = get_recommender()
    results = _safe_call(
      recommender.recommend_new_article,
      title=title,
      category=category,
      k=request.k,
    )

    _publish_recommendation_event(
      "cold_start_new_article_recommendations_served",
      {
        "category": category,
        "result_count": len(results),
        "news_ids": [str(row.get("news_id")) for row in results if row.get("news_id")],
      },
    )

    set_trace_outputs(
      trace,
      {
        "model_version": settings.model_version,
        "mode": "content_embedding_plus_popularity",
        "recommendation_count": len(results),
      },
      trace_name="api.cold_start.new_article",
    )
    return {
      "mode": "content_embedding_plus_popularity",
      "count": len(results),
      "recommendations": results,
    }


@app.get("/recommendations/similar/{news_id}", tags=["cold-start"])
def similar_item_recommendations(
    news_id: str,
    k: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
  """Find semantically similar catalog items for an existing article."""
  with trace_api_model_call(
    "api.recommendations.similar_item",
    {
      "model_version": settings.model_version,
      "news_id": "[REDACTED]",
      "k": k,
    },
  ) as trace:
    results = _safe_call(get_recommender().recommend_similar_item, news_id, k=k)
    set_trace_outputs(
      trace,
      {
        "model_version": settings.model_version,
        "mode": "content_embedding_plus_popularity",
        "recommendation_count": len(results),
      },
      trace_name="api.recommendations.similar_item",
    )
    return {
      "news_id": news_id,
      "mode": "content_embedding_plus_popularity",
      "count": len(results),
      "recommendations": results,
    }


@app.post("/events/interactions", status_code=202, tags=['events'])
def ingest_interaction_event(request: InteractionEventRequest) -> dict[str, Any]:
  """Accept a user interaction and synchronously confirm Kafka delivery."""

  if not events_enabled():
    raise HTTPException(status_code=503, detail="Kafka event publishing is disabled")

  topic = USER_INTERACTIONS_TOPIC

  try:
    event = build_event(
      f"user_{request.event_type}",
      {"news_id": request.news_id, "event_type": request.event_type},
      user_id=request.user_id,
      occurred_at=request.occurred_at,
    )

    event_id = publish_event(
      event,
      topic=topic,
      key=event.get("user_key"),
      wait_for_delivery=True,
      timeout = 5.0,
    )

  except Exception as exc:
    logger.exception("interaction_event_publish_failed", extra={"error_type": type(exc).__name__})
    raise HTTPException(
      status_code=503,
      detail="Kafka could not confirm interaction event delivery",
    ) from exc

  return {"accepted": True, "event_id": event_id, "topic": topic}

@app.post("/copilot", tags=["copilot"])
def copilot(request: CopilotRequest) -> dict[str, Any]:
  """Explain results from recommender evidence and the local policy knowledge base."""
  with trace_api_model_call(
    "api.copilot",
    {
      "model_version": settings.model_version,
      "user_id": "[REDACTED]",
      "question": "[REDACTED]",
      "question_length": len(request.question),
    },
  ) as trace:
    recommender = get_recommender()
    result = answer(recommender, request.user_id, request.question)
    sources = result.get("sources", [])
    set_trace_outputs(
      trace,
      {
        "model_version": settings.model_version,
        "provider": str(result.get("provider", "unknown")),
        "answer_length": len(str(result.get("answer", ""))),
        "source_count": len(sources) if isinstance(sources, list) else 0,
      },
      trace_name="api.copilot",
    )
    return result

@app.get("/copilot/health", tags=["copilot", "operations"])
def copilot_status() -> dict[str, Any]:
    """Report optional RAG/LLM dependency state without blocking core readiness."""
    return copilot_health()

@app.get("/metrics", include_in_schema=False, tags=["operations"])
def prometheus_metrics() -> Response:
  """Expose Prometheus metrics at the exact /metrics path."""
  body, content_type = render_metrics()
  return Response(content=body, media_type=content_type)

# app.mount("/metrics", metrics_app())