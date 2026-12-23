from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

from src.personalizerecommender import tracing


def test_trace_api_model_call_configures_mlflow_and_records_redacted_values(monkeypatch):
  calls = []

  class FakeSpan:
    def set_inputs(self, inputs):
      calls.append(("inputs", inputs))

    def set_outputs(self, outputs):
      calls.append(("outputs", outputs))

  @contextmanager
  def start_span(name, span_type):
    calls.append(("span", name, span_type))
    yield FakeSpan()

  fake_mlflow = SimpleNamespace(
    set_tracking_uri=lambda uri: calls.append(("tracking_uri", uri)),
    set_experiment=lambda name: calls.append(("experiment", name)),
    start_span=start_span,
  )
  monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
  monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
  monkeypatch.setattr(tracing, "_configured_tracking_uri", None)

  with tracing.trace_api_model_call(
    "api.copilot",
    {"user_id": "[REDACTED]", "question": "[REDACTED]"},
  ) as span:
    tracing.set_trace_outputs(
      span,
      {"provider": "fallback"},
      trace_name="api.copilot",
    )

  assert calls == [
    ("tracking_uri", "http://mlflow:5000"),
    ("experiment", "personalized-recommender"),
    ("span", "api.copilot", "CHAIN"),
    ("inputs", {"user_id": "[REDACTED]", "question": "[REDACTED]"}),
    ("outputs", {"provider": "fallback"}),
  ]


def test_trace_setup_failure_does_not_interrupt_api_call(monkeypatch, caplog):
  fake_mlflow = SimpleNamespace(
    set_tracking_uri=lambda uri: None,
    set_experiment=lambda name: (_ for _ in ()).throw(ConnectionError("unavailable")),
  )
  monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
  monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
  monkeypatch.setattr(tracing, "_configured_tracking_uri", None)
  continued = False

  with tracing.trace_api_model_call("api.recommendations", {}) as span:
    continued = True
    assert span is None

  assert continued
  assert "mlflow_trace_start_failed" in caplog.text
