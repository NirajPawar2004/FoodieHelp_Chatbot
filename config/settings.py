"""
Settings and Configuration for FoodieHelp AI
Centralizes application settings, file paths, model configurations, and environment variables.
"""

from __future__ import annotations

import os
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the repository (d:\Foodie)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env file cleanly (never overrides real host env vars like Railway)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _clean_env(name: str, default: str = "") -> str:
    val = os.getenv(name, "")
    if not val:
        return default
    return val.strip().strip('"').strip("'").strip()


def _detect_volume_mount() -> Optional[str]:
    explicit = _clean_env("DATA_DIR") or _clean_env("RAILWAY_VOLUME_MOUNT_PATH")
    if explicit:
        return explicit
    # If running on container with mounted Railway /data volume (even when DATABASE_PATH=/data/foodiehelp.db)
    db_override = _clean_env("DATABASE_PATH")
    if db_override and Path(db_override).is_absolute():
        return str(Path(db_override).parent)
    if os.name != "nt" and Path("/data").is_dir() and os.access("/data", os.W_OK):
        return "/data"
    return None


class Settings:
    """Application-wide settings with fallback defaults."""

    # Persistent data directory (Railway Volume / DATA_DIR) & Serverless detection
    DATA_DIR_ENV: Optional[str] = _detect_volume_mount()
    IS_SERVERLESS: bool = (
        _clean_env("VERCEL") == "1"
        or _clean_env("NETLIFY") == "true"
        or bool(_clean_env("AWS_LAMBDA_FUNCTION_NAME"))
    )
    IS_VERCEL: bool = IS_SERVERLESS

    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_BASE_DIR: Path = BASE_DIR / _clean_env("KNOWLEDGE_BASE_DIR", "data/knowledge_base")
    PRECOMPUTED_INDEX_FILE: Path = DATA_DIR / "knowledge_base_index.json"

    _db_env_raw: str = _clean_env("DATABASE_PATH")
    if _db_env_raw and Path(_db_env_raw).is_absolute():
        DATABASE_PATH: Path = Path(_db_env_raw)
        CHROMA_PERSIST_DIR: Path = (Path(DATA_DIR_ENV) / "chroma_db") if DATA_DIR_ENV else (DATABASE_PATH.parent / "chroma_db")
    elif DATA_DIR_ENV:
        DATABASE_PATH: Path = Path(DATA_DIR_ENV) / "foodiehelp.db"
        CHROMA_PERSIST_DIR: Path = Path(DATA_DIR_ENV) / "chroma_db"
    elif IS_SERVERLESS:
        DATABASE_PATH: Path = Path("/tmp/foodiehelp.db")
        CHROMA_PERSIST_DIR: Path = Path("/tmp/chroma_db")
    else:
        DATABASE_PATH: Path = BASE_DIR / (_db_env_raw or "data/foodiehelp.db")
        CHROMA_PERSIST_DIR: Path = BASE_DIR / _clean_env("CHROMA_PERSIST_DIR", "data/chroma_db")

    SAMPLE_ORDERS_FILE: Path = DATA_DIR / "sample_orders.json"
    SAMPLE_CUSTOMERS_FILE: Path = DATA_DIR / "sample_customers.json"

    # Vector store & Embeddings
    CHROMA_COLLECTION_NAME: str = "foodiehelp_policies"
    EMBEDDING_MODEL_NAME: str = _clean_env("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    SIMILARITY_THRESHOLD: float = float(_clean_env("SIMILARITY_THRESHOLD", "0.35"))
    TOP_K_CHUNKS: int = int(_clean_env("TOP_K_CHUNKS", "4"))
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 80

    # LLM Settings (Configurable via GEMINI_MODEL env var; supports GEMINI_API_KEY or GOOGLE_API_KEY)
    GEMINI_API_KEY: str = _clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY")
    GEMINI_MODEL: str = _clean_env("GEMINI_MODEL", "gemini-3.1-flash-lite") or "gemini-3.1-flash-lite"
    GEMINI_TEMPERATURE: float = 0.2

    # Session, Cache, Observability & Rate Limit Settings
    SESSION_TTL_MINUTES: int = int(_clean_env("SESSION_TTL_MINUTES", "60"))
    RAG_CACHE_TTL_SECONDS: int = int(_clean_env("RAG_CACHE_TTL_SECONDS", "120"))
    RATE_LIMIT_PER_MINUTE: int = int(_clean_env("RATE_LIMIT_PER_MINUTE", "60"))
    ADMIN_DIAGNOSTICS_TOKEN: str = _clean_env("ADMIN_DIAGNOSTICS_TOKEN")

    @classmethod
    def is_persistent_volume(cls) -> bool:
        """Report honestly whether storage points to an external/mounted persistent volume."""
        return bool(cls.DATA_DIR_ENV)

    @classmethod
    def reload_env(cls) -> None:
        """Reload configuration from disk (.env) and runtime environment cleanly."""
        load_dotenv(dotenv_path=cls.BASE_DIR / ".env", override=False)
        cls.DATA_DIR_ENV = _detect_volume_mount()
        db_raw = _clean_env("DATABASE_PATH")
        if db_raw and Path(db_raw).is_absolute():
            cls.DATABASE_PATH = Path(db_raw)
        elif cls.DATA_DIR_ENV:
            cls.DATABASE_PATH = Path(cls.DATA_DIR_ENV) / "foodiehelp.db"
        cls.GEMINI_API_KEY = _clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY")
        cls.GEMINI_MODEL = _clean_env("GEMINI_MODEL", "gemini-3.1-flash-lite") or "gemini-3.1-flash-lite"
        cls.SIMILARITY_THRESHOLD = float(_clean_env("SIMILARITY_THRESHOLD", "0.35"))
        cls.TOP_K_CHUNKS = int(_clean_env("TOP_K_CHUNKS", "4"))
        cls.ADMIN_DIAGNOSTICS_TOKEN = _clean_env("ADMIN_DIAGNOSTICS_TOKEN")
        # Keep module singleton instance synchronized even if tests monkeypatched instance attrs
        inst = globals().get("settings")
        if inst is not None:
            inst.DATA_DIR_ENV = cls.DATA_DIR_ENV
            inst.DATABASE_PATH = cls.DATABASE_PATH
            inst.GEMINI_API_KEY = cls.GEMINI_API_KEY
            inst.GEMINI_MODEL = cls.GEMINI_MODEL
            inst.SIMILARITY_THRESHOLD = cls.SIMILARITY_THRESHOLD
            inst.TOP_K_CHUNKS = cls.TOP_K_CHUNKS
            inst.ADMIN_DIAGNOSTICS_TOKEN = cls.ADMIN_DIAGNOSTICS_TOKEN

    @classmethod
    def is_gemini_configured(cls) -> bool:
        """Check if a valid non-placeholder Gemini API key is provided."""
        key = (_clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY") or cls.GEMINI_API_KEY or "").strip()
        if not key:
            return False
        if key.lower() in ("your_gemini_api_key_here", "todo", "your_api_key", "none", "null", "changeme"):
            return False
        return len(key) > 15


settings = Settings()

