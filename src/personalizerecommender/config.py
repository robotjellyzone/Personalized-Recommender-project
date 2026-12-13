from __future__ import annotations

import os
from dataclasses import dataclass


def _optional_path(name: str, fallback_name: str | None = None) -> str | None:
  value = os.getenv(name, "").strip()
  if not value and fallback_name:
    value = os.getenv(fallback_name, "").strip()
  return value or None


@dataclass(frozen=True)
class Settings:
  """Runtime settings for the API and optional integrations.

    The defaults match the layout at the root level:
    data/, models/, and artifacts/. Paths can be overridden independently
    for local development, containers, and deployment environments.
  """
  artifacts: str = os.getenv(
    "PERSONALIZERECOMMENDER_ARTIFACTS", os.getenv("ARTIFACTS", "artifacts")
  )
  data_dir: str | None = _optional_path("PERSONALIZERECOMMENDER_DATA_DIR", "DATA_DIR")
  models_dir: str | None = _optional_path(
    "PERSONALIZERECOMMENDER_MODELS_DIR", "MODELS_DIR"
  )
  model_version : str = os.getenv("MODEL_VERSION", "dev")
  llm_provider : str = os.getenv("LLM_PROVIDER", "fallback")
  ollama_model : str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
  qdrant_url : str = os.getenv("QDRANT_URL", "http://localhost:6333")
  kafka_bootstrap : str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
  rag_enabled: bool = os.getenv("RAG_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
  qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "personalizerecommender-rag")
  qdrant_api_key: str | None = _optional_path("QDRANT_API_KEY")
  embedding_model: str = os.getenv(
    "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
  )
  ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
  ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))
  rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))


settings = Settings()