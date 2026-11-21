"""
Application configuration for Wellbeing Detective.
All configurable constants are defined here.
Loaded from environment variables via pydantic-settings.
"""
from __future__ import annotations
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).parent.parent  # project root


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_ENV: str = "development"
    SECRET_KEY: str = "dev-secret-key-replace-in-production"
    DEBUG: bool = True
    APP_TITLE: str = "Wellbeing Detective"
    APP_VERSION: str = "1.0.0"

    # Database
    DATABASE_URL: str = "sqlite:///./data/wellbeing.db"

    # NLP Models
    SENTENCE_TRANSFORMER_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMOTION_MODEL: str = "j-hartmann/emotion-english-distilroberta-base"
    SPACY_MODEL: str = "en_core_web_sm"

    # Similarity thresholds (adjustable during testing without code changes)
    SEMANTIC_SIMILARITY_THRESHOLD: float = 0.65
    EVIDENCE_RETRIEVAL_THRESHOLD: float = 0.50
    TOP_K_SIMILAR: int = 5

    # Pattern discovery thresholds
    MIN_ENTRIES_FOR_CLUSTERING: int = 10
    MIN_ENTRIES_FOR_PATTERN: int = 3

    # DBSCAN parameters
    DBSCAN_EPS: float = 0.35
    DBSCAN_MIN_SAMPLES: int = 3

    # Embedding storage
    EMBEDDINGS_DIR: Path = BASE_DIR / "data" / "embeddings"

    # Pagination
    DEFAULT_PAGE_SIZE: int = 20

    @property
    def db_path(self) -> Path:
        """Return the filesystem path to the SQLite database."""
        url = self.DATABASE_URL.replace("sqlite:///", "")
        return BASE_DIR / url if not url.startswith("/") else Path(url)


# Single instance used throughout the application
settings = Settings()

# Ensure required directories exist
settings.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(parents=True, exist_ok=True)
