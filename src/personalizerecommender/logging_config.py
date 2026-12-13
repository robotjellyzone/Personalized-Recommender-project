"""Structured JSON logging and request-scoped context for personalizerecommender.

Only explicitly approved fields are serialized. Do not add user IDs, request
bodies, authorization headers, prompts, or other sensitive values here.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

SERVICE_NAME = "personalizerecommender-api"
request_id_context: ContextVar[str] = ContextVar("personalizerecommender_request_id", default="-")

# Keep this list deliberately small to avoid accidentally logging PII/secrets.
_ALLOWED_EXTRA_FIELDS = {
    "request_id",
    "http_method",
    "http_route",
    "http_status_code",
    "duration_ms",
    "error_type",
    "model_version",
    "recommendation_mode",
    "event",
}

def get_request_id() -> str:
  """Return the request ID for the current request context, if any."""
  return request_id_context.get()


def set_request_id(request_id: str) -> Token[str]:
  """Bind a request ID to the current async context and return its token."""
  return request_id_context.set(request_id)


def reset_request_id(token: Token[str]) -> None:
  """Restore the previous request ID context."""
  request_id_context.reset(token)


class JsonFormatter(logging.Formatter):
  """Format log records as one JSON object per line."""

  def format(self, record: logging.LogRecord) -> str:
    timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc)
    payload: dict[str, Any] = {
      "timestamp": timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
      "level": record.levelname,
      "logger": record.name,
      "message": record.getMessage(),
      "service": SERVICE_NAME,
    }

    request_id = getattr(record, "request_id", None) or get_request_id()
    if request_id and request_id != "-":
      payload["request_id"] = request_id

    for field in _ALLOWED_EXTRA_FIELDS - {"request_id"}:
      value = getattr(record, field, None)
      if value is not None:
        payload[field] = value

    if record.exc_info:
      exception_type = record.exc_info[0]
      payload["exception"] = {
        "type": exception_type.__name__ if exception_type else "Exception",
        "message": str(record.exc_info[1]) if record.exc_info[1] else "",
        "stacktrace": self.formatException(record.exc_info),
      }
    elif record.exc_text:
      payload["exception"] = {"stacktrace": record.exc_text}

    if record.stack_info:
      payload["stack"] = self.formatStack(record.stack_info)

    return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))


def configure_logging(level: str | None = None) -> logging.Logger:
  """Configure a single JSON stream handler on the root logger.

  Repeated calls (for example, from tests or application reloads) do not add
  duplicate handlers. Uvicorn and application loggers propagate to this
  handler unless explicitly configured otherwise.
  """
  root = logging.getLogger()
  log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
  root.setLevel(getattr(logging, log_level, logging.INFO))

  existing = [
    handler
    for handler in root.handlers
    if getattr(handler, "_personalizerecommender_json_handler", False)
  ]
  if existing:
    # Refresh its formatter/level without duplicating the stream.
    existing[0].setFormatter(JsonFormatter())
    existing[0].setLevel(root.level)
    for duplicate in existing[1:]:
        root.removeHandler(duplicate)
    return root

  handler = logging.StreamHandler(sys.stdout)
  handler.setFormatter(JsonFormatter())
  handler.setLevel(root.level)
  handler._personalizerecommender_json_handler = True  # type: ignore[attr-defined]
  root.addHandler(handler)
  return root