"""
Model Registry — Wellbeing Detective NLP Pipeline

Loads all NLP models ONCE at application startup and exposes them as
module-level singletons. Every NLP module imports from here rather than
loading models independently.

With 18 GB RAM available, all three models are loaded eagerly:
  1. spaCy en_core_web_sm       ~12 MB   <1s
  2. all-MiniLM-L6-v2           ~90 MB   ~3s
  3. emotion-english-distilroberta-base  ~250 MB  ~8s

If the DistilRoBERTa model fails to load (network issue, corrupted cache,
insufficient memory), the registry logs a warning and sets
emotion_fallback_active=True. The application continues with VADER-based
sentiment as a fallback. All other modules remain fully operational.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

# Prioritize local offline cache to guarantee private, zero-latency inference
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Singleton registry for all NLP models.

    Usage:
        # At startup:
        ModelRegistry.initialize(settings)

        # In NLP modules:
        nlp = ModelRegistry.get_spacy()
        st  = ModelRegistry.get_sentence_transformer()
        ep  = ModelRegistry.get_emotion_pipeline()   # None if fallback active
    """

    _initialized: bool = False

    # Model instances
    spacy_nlp: Optional[Any] = None
    sentence_transformer: Optional[Any] = None
    emotion_pipeline: Optional[Any] = None

    # Fallback flag — True when DistilRoBERTa could not be loaded
    emotion_fallback_active: bool = False

    @classmethod
    def initialize(cls, settings: Any) -> None:
        """
        Load all NLP models. Called once during FastAPI startup.
        Idempotent — subsequent calls are no-ops.

        Args:
            settings: Application settings object (app.config.Settings).

        Raises:
            RuntimeError: If spaCy model is missing (requires manual download).
            RuntimeError: If SentenceTransformer fails (network or disk issue).
        """
        if cls._initialized:
            logger.debug("ModelRegistry already initialized — skipping.")
            return

        # -----------------------------------------------------------------
        # 1. spaCy — required; raises if model not downloaded
        # -----------------------------------------------------------------
        cls._load_spacy(settings.SPACY_MODEL)

        # -----------------------------------------------------------------
        # 2. Sentence Transformer — required; auto-downloads from HuggingFace
        # -----------------------------------------------------------------
        cls._load_sentence_transformer(settings.SENTENCE_TRANSFORMER_MODEL)

        # -----------------------------------------------------------------
        # 3. Emotion model — optional; falls back to VADER on failure
        # -----------------------------------------------------------------
        cls._load_emotion_model(settings.EMOTION_MODEL)

        cls._initialized = True
        logger.info(
            "ModelRegistry initialization complete. "
            f"Emotion fallback active: {cls.emotion_fallback_active}"
        )

    @classmethod
    def _load_spacy(cls, model_name: str) -> None:
        """Load spaCy language model."""
        import spacy  # type: ignore[import]

        logger.info(f"Loading spaCy model '{model_name}'...")
        try:
            cls.spacy_nlp = spacy.load(model_name)
            logger.info(f"✓ spaCy '{model_name}' loaded.")
        except OSError as exc:
            msg = (
                f"spaCy model '{model_name}' not found. "
                f"Run:  python -m spacy download {model_name}"
            )
            logger.critical(msg)
            raise RuntimeError(msg) from exc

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
    def _load_emotion_model(cls, model_name: str) -> None:
        """
        Load HuggingFace emotion classification model.
        Falls back to VADER if the model cannot be loaded.
        """
        logger.info(f"Loading emotion model '{model_name}'...")
        try:
            from transformers import pipeline  # type: ignore[import]

            try:
                cls.emotion_pipeline = pipeline(
                    "text-classification",
                    model=model_name,
                    top_k=None,  # Return all class scores, not just the top one
                    device=-1,   # CPU (device=0 for GPU if available)
                    truncation=True,
                    max_length=512,
                    model_kwargs={"local_files_only": True},
                )
            except Exception:
                cls.emotion_pipeline = pipeline(
                    "text-classification",
                    model=model_name,
                    top_k=None,
                    device=-1,
                    truncation=True,
                    max_length=512,
                )
            cls.emotion_fallback_active = False
            logger.info(f"✓ Emotion model '{model_name}' loaded.")
        except Exception as exc:
            logger.warning(
                f"Could not load emotion model '{model_name}': {exc}\n"
                "Activating VADER-based emotion fallback. "
                "Emotion labels will be less precise but the application is fully functional."
            )
            cls.emotion_pipeline = None
            cls.emotion_fallback_active = True

    # -----------------------------------------------------------------
    # Accessors — used by NLP modules
    # -----------------------------------------------------------------

    @classmethod
    def get_spacy(cls) -> Any:
        """Return the loaded spaCy Language object."""
        if cls.spacy_nlp is None:
            raise RuntimeError(
                "ModelRegistry not initialized. Call ModelRegistry.initialize() first."
            )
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
    def get_emotion_pipeline(cls) -> Optional[Any]:
        """
        Return the HuggingFace emotion pipeline, or None if fallback is active.
        Callers must check for None and use VADER fallback if so.
        """
        return cls.emotion_pipeline

    @classmethod
    def status(cls) -> dict[str, Any]:
        """Return a status dict for the /api/models/status endpoint."""
        return {
            "initialized": cls._initialized,
            "spacy": cls.spacy_nlp is not None,
            "spacy_model": cls.spacy_nlp.meta.get("name") if cls.spacy_nlp else None,
            "sentence_transformer": cls.sentence_transformer is not None,
            "emotion_model": cls.emotion_pipeline is not None,
            "emotion_fallback_active": cls.emotion_fallback_active,
        }
