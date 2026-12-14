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

# Load environment variables from .env file
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


class Settings:
    """Application-wide settings with fallback defaults."""

    # Persistent data directory (Railway Volume / DATA_DIR) & Serverless detection
    DATA_DIR_ENV: Optional[str] = os.getenv("DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    IS_SERVERLESS: bool = (
        os.getenv("VERCEL") == "1"
        or os.getenv("NETLIFY") == "true"
        or os.getenv("AWS_LAMBDA_FUNCTION_NAME") is not None
    )
    IS_VERCEL: bool = IS_SERVERLESS

    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_BASE_DIR: Path = BASE_DIR / os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")
    PRECOMPUTED_INDEX_FILE: Path = DATA_DIR / "knowledge_base_index.json"

    if DATA_DIR_ENV:
        DATABASE_PATH: Path = Path(DATA_DIR_ENV) / "foodiehelp.db"
        CHROMA_PERSIST_DIR: Path = Path(DATA_DIR_ENV) / "chroma_db"
    elif IS_SERVERLESS:
        DATABASE_PATH: Path = Path("/tmp/foodiehelp.db")
        CHROMA_PERSIST_DIR: Path = Path("/tmp/chroma_db")
    else:
        DATABASE_PATH: Path = BASE_DIR / os.getenv("DATABASE_PATH", "data/foodiehelp.db")
        CHROMA_PERSIST_DIR: Path = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")

    SAMPLE_ORDERS_FILE: Path = DATA_DIR / "sample_orders.json"
    SAMPLE_CUSTOMERS_FILE: Path = DATA_DIR / "sample_customers.json"

    # Vector store & Embeddings
    CHROMA_COLLECTION_NAME: str = "foodiehelp_policies"
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
    TOP_K_CHUNKS: int = int(os.getenv("TOP_K_CHUNKS", "4"))
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 80

    # LLM Settings (Configurable via GEMINI_MODEL env var)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_TEMPERATURE: float = 0.2

    # Session, Cache & Rate Limit Settings
    SESSION_TTL_MINUTES: int = int(os.getenv("SESSION_TTL_MINUTES", "60"))
    RAG_CACHE_TTL_SECONDS: int = int(os.getenv("RAG_CACHE_TTL_SECONDS", "120"))
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

    @classmethod
    def reload_env(cls) -> None:
        """Reload configuration from disk (.env)."""
        load_dotenv(dotenv_path=cls.BASE_DIR / ".env", override=True)
        cls.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
        cls.GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        cls.SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
        cls.TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "4"))

    @classmethod
    def is_gemini_configured(cls) -> bool:
        """Check if a non-placeholder Gemini API key is provided."""
        key = cls.GEMINI_API_KEY
        if not key:
            return False
        # Catch common placeholder text
        if key in ("your_gemini_api_key_here", "TODO", "YOUR_API_KEY"):
            return False
        return len(key) > 15


settings = Settings()

