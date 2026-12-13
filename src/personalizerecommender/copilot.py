"""Recommendation copilot with deterministic fallback and optional Qdrant RAG."""

from __future__ import annotations

import logging
import threading
from typing import Any

from .config import settings
from .observability import COPILOT, FALLBACK

logger = logging.getLogger(__name__)

_GRAPH = None
_GRAPH_KEY: tuple[Any, ...] | None = None
_GRAPH_RESOURCES: tuple[Any, ...] = ()
_GRAPH_LOCK = threading.Lock()

def get_user_profile(recommender, user_id: str):
  return recommender.profile(user_id)

def get_recommendations(recommender, user_id: str, k: int = 5):
  return recommender.recommend(user_id, k=k)

def search_policies(query: str):
  """Small deterministic fallback knowledge set used when RAG is disabled."""
  policies = {
    "cold start": "New items should use content signals until sufficient interaction data exists.",
    "diversity": "Avoid returning only one category when multiple relevant categories are available.",
    "explanation": "Explanations must cite observable recommendation evidence and should not invent user attributes.",
  }

  q = query.lower()
  return [
    {"topic": key, "text": value, "source_id": f"builtin:{key.replace(' ', '-')}", "source_type": "builtin_policy"}
    for key, value in policies.items()
    if any(token in (key + " " + value).lower() for token in q.split())
  ][:3]


def fallback_answer(
  user_id: str, 
  question: str, 
  profile: dict, 
  recommendations: list[dict],
  knowledge_documents: list[dict] | None = None,
):
  """Deterministic, evidence-grounded response when Qdrant/Ollama is unavailable."""
  FALLBACK.inc()
  titles = [
    str(row.get("title") or row.get("news_id") or "an article")
    for row in recommendations[:3]
  ]
  if not titles:
    return (
      "I do not have enough recommendation evidence to explain a result yet. "
      "Try requesting recommendations first."
    )

  sources = [
    str(doc.get("source_id"))
    for doc in (knowledge_documents or [])[:3]
    if doc.get("source_id")
  ]
  answer_text = (
    "The current recommendation results include: "
    + ", ".join(titles)
    + ". The explanation is limited to the items returned by the recommendation service."
  )
  if sources:
      answer_text += " Retrieved knowledge sources: " + ", ".join(sources) + "."
  answer_text += " No additional personal attributes are inferred."
  return answer_text

def _get_rag_graph(recommender):
  global _GRAPH, _GRAPH_KEY, _GRAPH_RESOURCES
  from .agent_graph import build_graph
  from .llm import OllamaClient
  from .vectorstore import QdrantVectorStore

  key = (
    id(recommender),
    settings.qdrant_url,
    settings.qdrant_collection,
    settings.embedding_model,
    settings.ollama_base_url,
    settings.ollama_model,
    settings.ollama_timeout_seconds,
    settings.rag_top_k,
  )
  with _GRAPH_LOCK:
    if _GRAPH is not None and _GRAPH_KEY == key:
      return _GRAPH
    for resource in _GRAPH_RESOURCES:
      close = getattr(resource, "close", None)
      if callable(close):
        try:
          close()
        except Exception:
          logger.debug("rag_resource_close_failed", exc_info=True)
    store = QdrantVectorStore(
      url=settings.qdrant_url,
      collection=settings.qdrant_collection,
      embedding_model=settings.embedding_model,
      api_key=settings.qdrant_api_key,
    )
    llm = OllamaClient(
      base_url=settings.ollama_base_url,
      model=settings.ollama_model,
      timeout=settings.ollama_timeout_seconds,
    )
    _GRAPH = build_graph(
      recommender,
      store,
      llm,
      top_k=settings.rag_top_k,
    )
    _GRAPH_KEY = key
    _GRAPH_RESOURCES = (store, llm)
    return _GRAPH


def close_copilot() -> None:
  """Close cached optional-service clients during graceful API shutdown."""
  global _GRAPH, _GRAPH_KEY, _GRAPH_RESOURCES
  with _GRAPH_LOCK:
    resources = _GRAPH_RESOURCES
    _GRAPH = None
    _GRAPH_KEY = None
    _GRAPH_RESOURCES = ()
  for resource in resources:
    close = getattr(resource, "close", None)
    if callable(close):
      try:
        close()
      except Exception:
        logger.debug("rag_resource_close_failed", exc_info=True)

def answer(recommender, user_id: str, question: str):
  """Run LangGraph + Qdrant + Ollama when enabled; otherwise deterministic fallback."""
  if settings.rag_enabled:
    try:
      graph = _get_rag_graph(recommender)
      result = graph.invoke({"user_id": user_id, "question": question})
      provider = str(result.get("provider", "fallback"))
      COPILOT.labels(provider=provider).inc()
      evidence = {
        "profile": result.get("profile", {}),
        "recommendations": result.get("recommendations", []),
        "retrieved_documents": result.get("sources", []),
      }
      return {
        "answer": result.get("answer", "No answer was generated."),
        "evidence": evidence,
        "sources": result.get("sources", []),
        "provider": provider,
        "orchestration": "langgraph",
      }
    except Exception as exc:
      logger.exception("rag_copilot_failed", extra={"error_type": type(exc).__name__})
  
  profile = get_user_profile(recommender, user_id)
  recommendations = get_recommendations(recommender, user_id, 5)
  policies = search_policies(question)

  if settings.llm_provider == "ollama" and not settings.rag_enabled:
    # Preserve a safe Ollama-only mode for local debugging; RAG is preferred.
    from .llm import OllamaClient
    try:
      text = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
      ).generate_grounded_answer(
        question=question,
        recommendation_evidence=recommendations,
        rag_documents=policies,
      )
      COPILOT.labels(provider="ollama").inc()
      return {
        "answer": text,
        "evidence": {"profile": profile, "recommendations": recommendations, "policies": policies},
        "provider": "ollama",
      }
    except Exception:
      logger.exception("ollama_request_failed")

  COPILOT.labels(provider="fallback").inc()
  return {
    "answer": fallback_answer(user_id, question, profile, recommendations, policies),
    "evidence": {"profile": profile, "recommendations": recommendations, "policies": policies},
    "provider": "fallback",
  }

def copilot_health() -> dict[str, Any]:
  if not settings.rag_enabled:
    return {"rag_enabled": False, "provider": settings.llm_provider}
  from .llm import OllamaClient
  from .vectorstore import QdrantVectorStore

  store = QdrantVectorStore(
    url=settings.qdrant_url,
    collection=settings.qdrant_collection,
    embedding_model=settings.embedding_model,
    api_key=settings.qdrant_api_key,
  )
  ollama = OllamaClient(
    base_url=settings.ollama_base_url,
    model=settings.ollama_model,
    timeout=settings.ollama_timeout_seconds,
  )
  try:
    qdrant_ok = store.health()
    ollama_status = ollama.health()
    document_count: int | None = 0
    document_count_error: str | None = None
    if qdrant_ok:
      try:
        document_count = store.count()
      except Exception as exc:  # noqa: BLE001 - health reports optional Qdrant failures.
        logger.warning(
          "qdrant_document_count_failed",
          extra={"error_type": type(exc).__name__},
        )
        document_count = None
        document_count_error = type(exc).__name__
    return {
      "rag_enabled": True,
      "qdrant_available": qdrant_ok,
      "qdrant_collection": settings.qdrant_collection,
      "qdrant_document_count": document_count,
      "qdrant_document_count_error": document_count_error,
      "ollama": ollama_status,
      "ollama_model": settings.ollama_model,
    }
  finally:
    store.close()
  