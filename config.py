"""Central, environment-driven configuration for the local RAG knowledge base.

All paths are resolved relative to the project root unless an absolute path is
provided. Values are validated once at startup so misconfiguration fails fast.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration. Override individual fields with dataclasses.replace()."""

    project_root: Path = PROJECT_ROOT
    docs_dir: Path = _env_path("DOCS_DIR", PROJECT_ROOT / "docs")
    persist_dir: Path = _env_path("CHROMA_DIR", PROJECT_ROOT / "chroma_db")
    collection_name: str = _env_str("COLLECTION_NAME", "knowledge_base")
    chroma_anonymized_telemetry: bool = _env_bool(
        "CHROMA_ANONYMIZED_TELEMETRY", False
    )

    embedding_model: str = _env_str(
        "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )
    embedding_device: str = _env_str("EMBEDDING_DEVICE", "cpu")
    embedding_batch_size: int = _env_int("EMBEDDING_BATCH_SIZE", 32)

    chunk_size: int = _env_int("CHUNK_SIZE", 512)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 64)

    min_similarity: float = _env_float("MIN_SIMILARITY", 0.65)
    top_k: int = _env_int("TOP_K", 6)
    candidate_k: int = _env_int("CANDIDATE_K", 30)
    keyword_k: int = _env_int("KEYWORD_K", 30)
    rrf_k: int = _env_int("RRF_K", 60)
    max_context_chars: int = _env_int("MAX_CONTEXT_CHARS", 14000)

    llm_provider: str = _env_str("LLM_PROVIDER", "ollama").lower()
    ollama_base_url: str = _env_str(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    ).rstrip("/")
    ollama_model: str = _env_str("OLLAMA_MODEL", "llama3.1:8b")
    openai_base_url: str = _env_str(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    ).rstrip("/")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = _env_str("OPENAI_MODEL", "gpt-4o-mini")
    llm_timeout_seconds: float = _env_float("LLM_TIMEOUT_SECONDS", 180.0)
    llm_temperature: float = _env_float("LLM_TEMPERATURE", 0.0)
    llm_max_tokens: int = _env_int("LLM_MAX_TOKENS", 1024)
    allow_extractive_fallback: bool = _env_bool(
        "ALLOW_EXTRACTIVE_FALLBACK", True
    )

    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 25)
    host: str = _env_str("HOST", "127.0.0.1")
    port: int = _env_int("PORT", 8000)
    log_level: str = _env_str("LOG_LEVEL", "INFO").upper()

    def __post_init__(self) -> None:
        if self.chunk_size < 32:
            raise ValueError("CHUNK_SIZE must be at least 32 tokens")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE"
            )
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError("MIN_SIMILARITY must be between 0.0 and 1.0")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1")
        if self.candidate_k < self.top_k:
            raise ValueError("CANDIDATE_K must be >= TOP_K")
        if self.keyword_k < 1:
            raise ValueError("KEYWORD_K must be at least 1")
        if self.rrf_k < 1:
            raise ValueError("RRF_K must be at least 1")
        if self.embedding_batch_size < 1:
            raise ValueError("EMBEDDING_BATCH_SIZE must be at least 1")
        if self.llm_provider not in {"ollama", "openai", "none"}:
            raise ValueError(
                "LLM_PROVIDER must be one of: ollama, openai, none"
            )
        if self.llm_provider == "openai" and not self.openai_base_url:
            raise ValueError("OPENAI_BASE_URL is required for the openai provider")
        if self.max_upload_mb < 1:
            raise ValueError("MAX_UPLOAD_MB must be at least 1")
        if not 0 <= self.port <= 65535:
            raise ValueError("PORT must be between 0 and 65535")

    def ensure_directories(self) -> None:
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
