"""
Model Registry — Wellbeing Detective Hybrid Architecture (Architecture B)

Manages local NLP models loaded ONCE at application startup and exposes
Gemini LLM configuration readiness:
  1. all-MiniLM-L6-v2 (sentence-transformers) — local 384-d embeddings & semantic search
  2. spaCy en_core_web_sm (optional) — local sentence segmentation utility
  3. Gemini API (cloud LLM) — configuration & readiness status (never exposes API key)
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

# Prioritize local offline cache for SentenceTransformer (MiniLM)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Singleton registry for local NLP models and Gemini configuration status.
    """

    _initialized: bool = False

    spacy_nlp: Optional[Any] = None
    sentence_transformer: Optional[Any] = None
    _settings: Optional[Any] = None

    @classmethod
    def initialize(cls, settings: Any) -> None:
        """
        Load local NLP models once during FastAPI startup.
        Idempotent — subsequent calls are no-ops.
        """
        cls._settings = settings
        if cls._initialized:
            logger.debug("ModelRegistry already initialized — skipping.")
            return

        # 1. spaCy (optional sentence segmentation helper)
        cls._load_spacy(settings.SPACY_MODEL)

        # 2. Sentence Transformer (MiniLM — required for local embeddings & semantic search)
        cls._load_sentence_transformer(settings.SENTENCE_TRANSFORMER_MODEL)

        cls._initialized = True
        gemini_ready = bool(getattr(settings, "is_gemini_configured", False))
        logger.info(
            "ModelRegistry initialization complete. "
            f"MiniLM loaded: {cls.sentence_transformer is not None}, "
            f"Gemini configured: {gemini_ready} (model={getattr(settings, 'GEMINI_MODEL', 'unknown')})"
        )

    @classmethod
    def _load_spacy(cls, model_name: str) -> None:
        """Load spaCy language model for sentence segmentation (falls back to regex if absent)."""
        try:
            import spacy  # type: ignore[import]

            logger.info(f"Loading spaCy model '{model_name}'...")
            cls.spacy_nlp = spacy.load(model_name)
            logger.info(f"✓ spaCy '{model_name}' loaded.")
        except Exception as exc:
            logger.warning(
                f"spaCy model '{model_name}' unavailable ({exc}). "
                "Using regex sentence segmentation fallback."
            )
            cls.spacy_nlp = None

    @classmethod
    def _load_sentence_transformer(cls, model_name: str) -> None:
        """Load Sentence Transformer model (uses local cache first, auto-downloads if needed)."""
        from sentence_transformers import SentenceTransformer  # type: ignore[import]

        logger.info(f"Loading SentenceTransformer '{model_name}'...")
        try:
            try:
                cls.sentence_transformer = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                cls.sentence_transformer = SentenceTransformer(model_name)
            logger.info(f"✓ SentenceTransformer '{model_name}' loaded.")
        except Exception as exc:
            msg = f"Failed to load SentenceTransformer '{model_name}': {exc}"
            logger.critical(msg)
            raise RuntimeError(msg) from exc

    @classmethod
    def get_spacy(cls) -> Optional[Any]:
        """Return the loaded spaCy Language object, or None if unavailable."""
        return cls.spacy_nlp

    @classmethod
    def get_sentence_transformer(cls) -> Any:
        """Return the loaded SentenceTransformer instance."""
        if cls.sentence_transformer is None:
            raise RuntimeError(
                "ModelRegistry not initialized. Call ModelRegistry.initialize() first."
            )
        return cls.sentence_transformer

    @classmethod
    def status(cls) -> dict[str, Any]:
        """Return a safe status dict for /api/models/status (never exposes API keys)."""
        from app.config import settings as default_settings

        cfg = cls._settings or default_settings
        gemini_configured = bool(getattr(cfg, "is_gemini_configured", False))
        gemini_model = getattr(cfg, "GEMINI_MODEL", None)
        st_loaded = cls.sentence_transformer is not None

        return {
            "initialized": cls._initialized,
            "architecture": "hybrid_llm_local_nlp",
            "gemini_configured": gemini_configured,
            "gemini_status": "configured" if gemini_configured else "missing_api_key",
            "gemini_model": gemini_model,
            "sentence_transformer": st_loaded,
            "embedding_model": getattr(cfg, "SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            "embedding_dim": 384,
            "spacy": cls.spacy_nlp is not None,
            "spacy_model": cls.spacy_nlp.meta.get("name") if cls.spacy_nlp else None,
            "overall_ready": st_loaded and gemini_configured,
        }
