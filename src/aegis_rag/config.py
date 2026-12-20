"""Centralized application settings loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for AegisRAG."""

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"

    # LLM settings
    llm_provider: Literal["offline", "openai"] = "offline"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 30.0

    # Embedding settings
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 384

    # Ingestion & chunking
    chunk_size: int = Field(default=450, ge=100)
    chunk_overlap: int = Field(default=80, ge=0)

    # Retrieval & rerank hyperparameters
    retrieval_top_k: int = Field(default=12, ge=1)
    rerank_top_n: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)

    # Agentic reflection & hallucination guardrails
    relevance_threshold: float = Field(default=0.22, ge=0.0, le=1.0)
    faithfulness_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_rewrite_retries: int = Field(default=2, ge=0, le=5)

    # Observability & data paths
    trace_path: Path = Path(".aegis_data/traces.jsonl")
    default_kb_dir: Path = Path("data/enterprise_kb")


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
