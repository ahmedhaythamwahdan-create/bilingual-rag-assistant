"""Configuration loaded from environment variables with safe defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "local").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    retrieval: str = os.getenv("RETRIEVAL", "keywords").lower()
    min_embedding_score: float = float(os.getenv("MIN_EMBEDDING_SCORE", "0.55"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", "1000000"))

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "450"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    min_relevance_score: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.14"))

    docs_dir: Path = BASE_DIR / "sample_docs"
    upload_dir: Path = BASE_DIR / os.getenv("UPLOAD_DIR", "data/uploads")


settings = Settings()
