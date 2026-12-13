"""Evidence-first LangGraph workflow for the Personalize-Recommender RAG copilot."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

class AgentState(TypedDict, total=False):
  user_id: str
  question: str
  profile: dict[str, Any]
  recommendations: list[dict[str, Any]]
  retrieved_documents: list[dict[str, Any]]
  retrieval_error: str
  answer: str
  provider: str
  sources: list[dict[str, Any]]

def build_graph(recommender, vector_store, llm_client, *, top_k: int = 5):
  """Build and compile a deterministic evidence -> retrieve -> generate graph.

  LangGraph controls the flow; Qdrant supplies external knowledge and Ollama
  generates the final answer. The LLM never receives the raw user identifier.
  """

  try:
    from langgraph.graph import END, START, StateGraph
  except ImportError as exc:
    raise RuntimeError(
      "LangGraph is unavailable. Install `pip install -e '.[llm]'`."
    ) from exc

  from .copilot import fallback_answer
  from .observability import FALLBACK

  def recommendation_evidence_node(state: AgentState) -> dict[str, Any]:
    user_id = state["user_id"]
    return {
      "profile": recommender.profile(user_id),
      "recommendations": recommender.recommend(user_id, k=top_k),
    }

  def retrieve_knowledge_node(state: AgentState) -> dict[str, Any]:
    try:
      docs = vector_store.search(
        state["question"],
        limit=top_k,
      )

      sources = [
        {
          "source_id": doc.get("source_id"),
          "source_type": doc.get("source_type"),
          "title": doc.get("title"),
          "score": doc.get("score"),
        }
        for doc in docs
      ]

      return {"retrieved_documents": docs, "sources": sources}
    except Exception as exc:  # noqa: BLE001 - optional RAG failures use the evidence fallback.
      logger.warning(
        "rag_retrieval_failed",
        extra={"error_type": type(exc).__name__},
      )

      return {
        "retrieved_documents": [],
        "sources": [],
        "retrieval_error": type(exc).__name__,
      }

  def generate_answer_node(state: AgentState) -> dict[str, Any]:
    if state.get("retrieval_error"):
      FALLBACK.inc()
      return {
        "answer": (
          "I could not retrieve the knowledge index for this request. "
          "The recommendation evidence is still available, but policy/news "
          "context could not be checked. Verify Qdrant and the ingestion "
          "status before relying on a policy-specific explanation."
        ),
        "provider": "fallback"
      }

    recommendations = state.get("recommendations", [])
    documents = state.get("retrieved_documents", [])

    try:
      answer_text = llm_client.generate_grounded_answer(
        question = state["question"],
        recommendation_evidence = recommendations,
        rag_documents = documents, 
      )
      return {"answer": answer_text, "provider": "ollama"}
    except Exception as exc:
      logger.exception(
        "ollama_generation_failed",
        extra={"error": type(exc).__name__},
      )

      answer_text = fallback_answer(
        state["user_id"],
        state["question"],
        state.get("profile", {}),
        recommendations,
        knowledge_documents=documents,
      )

      return {"answer": answer_text, "provider": "fallback"}

  graph = StateGraph(AgentState)

  graph.add_node("recommendation_evidence", recommendation_evidence_node)
  graph.add_node("retrieve_knowledge", retrieve_knowledge_node)
  graph.add_node("generate_answer", generate_answer_node)
  graph.add_edge(START, "recommendation_evidence")
  graph.add_edge("recommendation_evidence", "retrieve_knowledge")
  graph.add_edge("retrieve_knowledge", "generate_answer")
  graph.add_edge("generate_answer", END)

  return graph.compile()