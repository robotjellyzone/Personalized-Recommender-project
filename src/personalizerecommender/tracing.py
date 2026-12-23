from __future__ import annotations

import logging
import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

_EXPERIMENT_NAME = "personalized-recommender"
_configuration_lock = threading.Lock()
_configured_tracking_uri: str | None = None


def _configure_mlflow(mlflow: Any, tracking_uri: str) -> None:
  global _configured_tracking_uri
  with _configuration_lock:
    if _configured_tracking_uri != tracking_uri:
      mlflow.set_tracking_uri(tracking_uri)
      mlflow.set_experiment(_EXPERIMENT_NAME)
      _configured_tracking_uri = tracking_uri


@contextmanager
def trace_api_model_call(
  name: str,
  inputs: dict[str, Any],
) -> Generator[Any | None, None, None]:
  tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
  if not tracking_uri:
    yield None
    return

  try:
    import mlflow
  except ImportError as exc:
    logger.warning(
      "mlflow_tracing_unavailable",
      extra={"mlflow_trace_name": name, "error_type": type(exc).__name__},
    )
    yield None
    return

  span_context = None
  span = None
  entered = False
  try:
    _configure_mlflow(mlflow, tracking_uri)
    span_context = mlflow.start_span(name=name, span_type="CHAIN")
    span = span_context.__enter__()
    entered = True
    span.set_inputs(inputs)
  except Exception as exc:
    if entered and span_context is not None:
      try:
        span_context.__exit__(type(exc), exc, exc.__traceback__)
      except Exception:
        logger.exception(
          "mlflow_trace_finalize_failed",
          extra={"mlflow_trace_name": name},
        )
    logger.error(
      "mlflow_trace_start_failed",
      extra={"mlflow_trace_name": name, "error_type": type(exc).__name__},
      exc_info=(type(exc), exc, exc.__traceback__),
    )
    yield None
    return

  try:
    yield span
  except BaseException as exc:
    try:
      span_context.__exit__(type(exc), exc, exc.__traceback__)
    except Exception:
      logger.exception(
        "mlflow_trace_finalize_failed",
        extra={"mlflow_trace_name": name},
      )
    raise
  else:
    try:
      span_context.__exit__(None, None, None)
    except Exception:
      logger.exception(
        "mlflow_trace_finalize_failed",
        extra={"mlflow_trace_name": name},
      )


def set_trace_outputs(
  span: Any | None,
  outputs: dict[str, Any],
  *,
  trace_name: str,
) -> None:
  if span is None:
    return
  try:
    span.set_outputs(outputs)
  except Exception:
    logger.exception(
      "mlflow_trace_output_failed",
      extra={"mlflow_trace_name": trace_name},
    )
