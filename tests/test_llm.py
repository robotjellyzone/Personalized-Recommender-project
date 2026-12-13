from __future__ import annotations

from src.personalizerecommender.llm import OllamaClient


def test_ollama_generation_bounds_output_and_keeps_model_warm(monkeypatch):
  request = {}

  class Response:
    def raise_for_status(self):
      return None

    def json(self):
      return {"message": {"content": "Grounded answer"}}

  def post(url, *, json, timeout):
    request.update(url=url, payload=json, timeout=timeout)
    return Response()

  monkeypatch.setattr("httpx.post", post)

  answer = OllamaClient().generate_grounded_answer(
    question="Why was this recommended?",
    recommendation_evidence=[],
    rag_documents=[],
  )

  assert answer == "Grounded answer"
  assert request["payload"]["keep_alive"] == "30m"
  assert request["payload"]["options"]["num_predict"] == 256
