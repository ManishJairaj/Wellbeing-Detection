"""
System API router — health check, model status, stats, export and data deletion.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.journal import JournalEntry
from app.models.experience import ExtractedExperience, ExtractedRelation, SentenceEmbedding
from app.models.pattern import DiscoveredPattern
from app.services.consent_service import get_consent_status_dict, set_consent

try:
    from app.nlp.model_registry import ModelRegistry
except ImportError:
    class ModelRegistry:  # type: ignore
        """Fallback status provider when model registry is not yet created."""
        @classmethod
        def status(cls) -> dict[str, str]:
            return {"status": "uninitialized", "models": "pending Stage 1"}

        @classmethod
        def initialize(cls, settings) -> None:
            pass

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["system"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    """Check application health, database connectivity, and hybrid model readiness."""
    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {e}"

    entries_count = db.scalar(select(func.count(JournalEntry.id))) or 0
    model_status = ModelRegistry.status()

    return {
        "status": "ok",
        "db": db_status,
        "entries_count": entries_count,
        "architecture": model_status.get("architecture", "hybrid_llm_local_nlp"),
        "gemini_configured": model_status.get("gemini_configured", False),
        "embedding_model_loaded": model_status.get("sentence_transformer", False),
        "overall_ready": model_status.get("overall_ready", False) and db_status == "connected",
    }


# ---------------------------------------------------------------------------
# Privacy Consent (External Gemini API transmission)
# ---------------------------------------------------------------------------

class ConsentUpdateRequest(BaseModel):
    """Request body for granting or revoking Gemini API transmission consent."""
    consent_given: bool


@router.get("/system/consent")
def get_privacy_consent(db: Session = Depends(get_db)):
    """Return current explicit consent status and disclosure text."""
    return get_consent_status_dict(db)


@router.post("/system/consent")
def update_privacy_consent(
    payload: ConsentUpdateRequest,
    db: Session = Depends(get_db),
):
    """Grant or revoke explicit consent to transmit journal entries to Gemini API."""
    set_consent(db, payload.consent_given)
    return get_consent_status_dict(db)


# ---------------------------------------------------------------------------
# Model status
# ---------------------------------------------------------------------------

@router.get("/models/status")
def models_status():
    """Return the loaded status of all NLP models."""
    return ModelRegistry.status()


# ---------------------------------------------------------------------------
# System stats
# ---------------------------------------------------------------------------

@router.get("/system/stats")
def system_stats(db: Session = Depends(get_db)):
    """
    Return real database and filesystem statistics.

    Fields:
      - total_entries, processed_entries, failed_entries, pending_entries
      - extracted_experiences, discovered_patterns, stored_embeddings
      - embedding_files_on_disk, embedding_storage_bytes
    """
    total_entries = db.scalar(select(func.count(JournalEntry.id))) or 0
    processed_entries = db.scalar(
        select(func.count(JournalEntry.id)).where(
            JournalEntry.processing_status == "processed"
        )
    ) or 0
    failed_entries = db.scalar(
        select(func.count(JournalEntry.id)).where(
            JournalEntry.processing_status == "failed"
        )
    ) or 0
    pending_entries = db.scalar(
        select(func.count(JournalEntry.id)).where(
            JournalEntry.processing_status == "pending"
        )
    ) or 0
    extracted_experiences = db.scalar(select(func.count(ExtractedExperience.id))) or 0
    discovered_patterns = db.scalar(select(func.count(DiscoveredPattern.id))) or 0
    stored_embeddings = db.scalar(select(func.count(SentenceEmbedding.id))) or 0

    # Filesystem embedding files
    from app.config import settings as app_settings
    embeddings_dir = Path(app_settings.EMBEDDINGS_DIR)
    npz_files = list(embeddings_dir.glob("*.npz")) if embeddings_dir.exists() else []
    embedding_files_on_disk = len(npz_files)
    embedding_storage_bytes = sum(f.stat().st_size for f in npz_files)

    return {
        "total_entries": total_entries,
        "processed_entries": processed_entries,
        "failed_entries": failed_entries,
        "pending_entries": pending_entries,
        "extracted_experiences": extracted_experiences,
        "discovered_patterns": discovered_patterns,
        "stored_embeddings": stored_embeddings,
        "embedding_files_on_disk": embedding_files_on_disk,
        "embedding_storage_bytes": embedding_storage_bytes,
    }


# ---------------------------------------------------------------------------
# Data export
# ---------------------------------------------------------------------------

@router.get("/system/export")
def export_data(db: Session = Depends(get_db)):
    """
    Export all journal entries and patterns as a downloadable JSON archive.

    Includes:
      - All journal entries with their extracted experiences and relations.
      - All discovered patterns.
    """
    # Entries
    entries_orm = db.execute(select(JournalEntry).order_by(JournalEntry.entry_date)).scalars().all()

    entries_export = []
    for entry in entries_orm:
        # Experiences
        exps = db.execute(
            select(ExtractedExperience).where(ExtractedExperience.entry_id == entry.id)
        ).scalars().all()
        exp_list = [
            {
                "id": ex.id,
                "aspect": ex.aspect,
                "extracted_phrase": ex.extracted_phrase,
                "sentence_text": ex.sentence_text,
                "negated": ex.negated,
                "polarity": ex.polarity,
                "emotion": ex.emotion,
                "emotion_confidence": ex.emotion_confidence,
                "emotion_model_used": ex.emotion_model_used,
                "is_uncertain": ex.is_uncertain,
                "emotion_reason": ex.emotion_reason,
                "evidence_text": ex.evidence_text,
                "extraction_model": ex.extraction_model,
                "validation_status": ex.validation_status,
            }
            for ex in exps
        ]

        # Relations
        rels = db.execute(
            select(ExtractedRelation).where(ExtractedRelation.entry_id == entry.id)
        ).scalars().all()
        rel_list = [
            {
                "id": r.id,
                "source_aspect": r.source_aspect,
                "target_aspect": r.target_aspect,
                "relation_type": r.relation_type,
                "cue_word": r.cue_word,
                "source_phrase": r.source_phrase,
                "target_phrase": r.target_phrase,
                "sentence_index": r.sentence_index,
                "evidence_text": r.evidence_text,
            }
            for r in rels
        ]

        entries_export.append(
            {
                "id": entry.id,
                "entry_date": entry.entry_date.isoformat() if entry.entry_date else None,
                "entry_text": entry.entry_text,
                "processing_status": entry.processing_status,
                "processing_error": entry.processing_error,
                "is_demo": entry.is_demo,
                "created_at": entry.created_at.isoformat() if entry.created_at else None,
                "updated_at": entry.updated_at.isoformat() if entry.updated_at else None,
                "experiences": exp_list,
                "relations": rel_list,
            }
        )

    # Patterns
    patterns_orm = db.execute(select(DiscoveredPattern)).scalars().all()
    patterns_export = [
        {
            "id": p.id,
            "pattern_type": p.pattern_type,
            "title": p.title,
            "explanation": p.explanation,
            "supporting_entry_ids": p.supporting_entry_ids,
            "relevant_aspects": p.relevant_aspects,
            "evidence_type": p.evidence_type,
            "evidence_count": p.evidence_count,
            "date_range_start": p.date_range_start.isoformat() if p.date_range_start else None,
            "date_range_end": p.date_range_end.isoformat() if p.date_range_end else None,
            "limitations": p.limitations,
            "created_at": p.created_at.isoformat() if p.created_at else None,
        }
        for p in patterns_orm
    ]

    payload = {
        "export_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_entries": len(entries_export),
        "total_patterns": len(patterns_export),
        "entries": entries_export,
        "patterns": patterns_export,
    }

    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    date_str = datetime.date.today().isoformat()
    filename = f"wellbeing-export-{date_str}.json"

    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Delete all data
# ---------------------------------------------------------------------------

@router.delete("/system/data")
def delete_all_data(db: Session = Depends(get_db)):
    """
    Permanently delete ALL journal entries, experiences, relations, embeddings,
    patterns and .npz files from disk.

    SQLite cascade delete handles child tables when JournalEntry rows are
    deleted (requires PRAGMA foreign_keys=ON, enforced in database.py).
    """
    # Count before deletion for the response
    deleted_entries = db.scalar(select(func.count(JournalEntry.id))) or 0
    deleted_patterns = db.scalar(select(func.count(DiscoveredPattern.id))) or 0

    # Delete patterns first (no FK back to journal)
    db.execute(DiscoveredPattern.__table__.delete())

    # Delete journal entries — cascade handles ExtractedExperience, ExtractedRelation,
    # SentenceEmbedding, TemporalContext via SQLAlchemy relationship cascade or SQLite FK.
    db.execute(JournalEntry.__table__.delete())
    db.commit()

    # Delete embedding .npz files from disk
    from app.config import settings as app_settings
    embeddings_dir = Path(app_settings.EMBEDDINGS_DIR)
    deleted_embedding_files = 0
    if embeddings_dir.exists():
        for npz_file in embeddings_dir.glob("*.npz"):
            try:
                npz_file.unlink()
                deleted_embedding_files += 1
            except OSError as exc:
                logger.warning(f"Could not delete embedding file {npz_file}: {exc}")

    logger.info(
        f"Data deletion complete: {deleted_entries} entries, "
        f"{deleted_patterns} patterns, {deleted_embedding_files} embedding files."
    )

    return {
        "deleted_entries": deleted_entries,
        "deleted_patterns": deleted_patterns,
        "deleted_embedding_files": deleted_embedding_files,
        "message": "All data permanently deleted.",
    }
