"""Application configuration loader for PolicyMind AI."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root reliably across Windows 11 and POSIX systems
# settings.py lives at <project_root>/backend/config/settings.py -> 3 parents up
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Centralized runtime settings loaded from environment variables."""

    APP_NAME: str = "PolicyMind AI"
    APP_ENV: str = os.getenv("APP_ENV", "development")
    APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    APP_URL: str = os.getenv("APP_URL", "http://127.0.0.1:8000")

    # Google OAuth 2.0 / OpenID Connect (Continue with Google)
    GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    GOOGLE_CLIENT_SECRET: str = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()

    # Ephemeral fallback secret if none is provided in environment
    SECRET_KEY: str = os.getenv("POLICYMIND_SECRET_KEY") or secrets.token_hex(32)

    # SQLite persistent storage
    SQLITE_DB_PATH: Path = (
        PROJECT_ROOT / os.getenv("SQLITE_DB_PATH", "storage/database/policymind.db")
    ).resolve()

    # Session expiration windows
    SESSION_TTL_HOURS: int = int(os.getenv("SESSION_TTL_HOURS", "8"))
    REMEMBER_ME_TTL_HOURS: int = int(os.getenv("REMEMBER_ME_TTL_HOURS", "336"))
    SESSION_COOKIE_NAME: str = "policymind_session"

    # Paths reserved for Stage 2 (Policy PDF upload & local vector index)
    UPLOAD_DIR: Path = (
        PROJECT_ROOT / os.getenv("UPLOAD_DIR", "storage/uploads/policies")
    ).resolve()
    CHROMA_PERSIST_DIR: Path = (
        PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "storage/vector_db")
    ).resolve()

    # Local open-source AI settings (Stage 5 — 100% Free & Local, optimized for 8 GB RAM)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    OLLAMA_TIMEOUT_SECONDS: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "90"))
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    OLLAMA_MAX_TOKENS: int = int(os.getenv("OLLAMA_MAX_TOKENS", "512"))
    OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "5m")

    # RAG retrieval & grounding parameters
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))
    RAG_MIN_RELEVANCE: float = float(os.getenv("RAG_MIN_RELEVANCE", "0.24"))
    RAG_MAX_HISTORY_TURNS: int = int(os.getenv("RAG_MAX_HISTORY_TURNS", "6"))

    # Frontend static directory
    FRONTEND_DIR: Path = (PROJECT_ROOT / "frontend").resolve()


settings = Settings()
