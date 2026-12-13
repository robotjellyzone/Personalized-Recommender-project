from __future__ import annotations

import json
import logging

from personalizerecommender.logging_config import (
  JsonFormatter,
  get_request_id,
  reset_request_id,
  set_request_id,
)


def test_json_formatter_includes_request_context_and_safe_http_fields():
  token = set_request_id("req-test-001")
  try:
    record = logging.LogRecord(
      name="personalizerecommender.api",
      level=logging.INFO,
      pathname=__file__,
      lineno=10,
      msg="http_request_completed",
      args=(),
      exc_info=None,
    )
    record.http_method = "GET"
    record.http_route = "/recommendations/{user_id}"
    record.http_status_code = 200
    record.duration_ms = 12.5
    record.user_id = "must-not-be-serialized"

    payload = json.loads(JsonFormatter().format(record))

    assert payload["request_id"] == "req-test-001"
    assert payload["message"] == "http_request_completed"
    assert payload["http_route"] == "/recommendations/{user_id}"
    assert payload["http_status_code"] == 200
    assert payload["duration_ms"] == 12.5
    assert "user_id" not in payload
    assert payload["service"] == "personalizerecommender-api"
  finally:
    reset_request_id(token)


def test_request_id_context_is_restored_after_reset():
  assert get_request_id() == "-"
  token = set_request_id("req-context")
  assert get_request_id() == "req-context"
  reset_request_id(token)
  assert get_request_id() == "-"


def test_json_formatter_includes_exception_type_message_and_stacktrace():
  try:
    raise RuntimeError("simulated recommendation failure")
  except RuntimeError as exc:
    record = logging.LogRecord(
      name="personalizerecommender.api",
      level=logging.ERROR,
      pathname=__file__,
      lineno=50,
      msg="http_request_failed",
      args=(),
      exc_info=(type(exc), exc, exc.__traceback__),
    )

  payload = json.loads(JsonFormatter().format(record))
  assert payload["exception"]["type"] == "RuntimeError"
  assert payload["exception"]["message"] == "simulated recommendation failure"
  assert "RuntimeError: simulated recommendation failure" in payload["exception"]["stacktrace"]
