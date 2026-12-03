"""
Analysis API router — NLP analysis results for journal entries.

GET /api/analysis/{id}
  Returns the full NLP analysis including processing_status.
  Correction #2: Frontend polls this endpoint until status is not "pending".
  Returns 200 (not 202) even when pending — processing_status field drives client behavior.

GET /api/analysis/{id}/similar
  Returns semantically similar previous entries (Stage 2 — returns empty list in Stage 1).
"""
from __future__ import annotations
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.nlp.llm_extractor import LLMExtractor
from app.schemas.analysis import AnalysisResponse, ExtractedExperienceSchema, ExtractedRelationSchema, SimilarEntrySchema
from app.services.analysis_service import find_similar_entries
from app.services.journal_service import get_entry

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/analysis", tags=["analysis"])


@router.get("/{entry_id}", response_model=AnalysisResponse)
def get_analysis(entry_id: int, db: Session = Depends(get_db)):
    """
    Retrieve the NLP analysis for a journal entry.

    Returns processing_status="pending" if NLP is still running.
    Frontend should poll this endpoint until status is "processed" or "failed".
    Max recommended poll interval: 1 second for up to 30 seconds.
    """
    entry = get_entry(db, entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")

    experiences = [
        ExtractedExperienceSchema.model_validate(exp)
        for exp in entry.experiences
    ]

    relations = [
        ExtractedRelationSchema.model_validate(rel)
        for rel in entry.relations
    ]

    # Compute aspect counts summary
    aspect_counts: dict[str, int] = {}
    has_negation = False
    for exp in entry.experiences:
        aspect_counts[exp.aspect] = aspect_counts.get(exp.aspect, 0) + 1
        if exp.negated:
            has_negation = True

    similar_entries = []
    if entry.processing_status == "processed":
        similar_entries = find_similar_entries(db, entry_id=entry.id, top_k=5)

    sentences = LLMExtractor.split_sentences(entry.entry_text)
    has_contrast = LLMExtractor.detect_contrast(sentences)

    return AnalysisResponse(
        entry_id=entry.id,
        entry_date=entry.entry_date,
        entry_text=entry.entry_text,
        processing_status=entry.processing_status,
        processing_error=entry.processing_error,
        experiences=experiences,
        relations=relations,
        similar_entries=similar_entries,
        aspect_counts=aspect_counts,
        has_negation=has_negation,
        has_contrast=has_contrast,
        sentence_count=len(entry.embeddings) if entry.embeddings else len(sentences),
    )


@router.get("/{entry_id}/similar")
def get_similar_entries(entry_id: int, db: Session = Depends(get_db)):
    """
    Return semantically similar previous entries.
    """
    entry = get_entry(db, entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")

    similar = find_similar_entries(db, entry_id=entry.id, top_k=5)
    return {
        "entry_id": entry_id,
        "similar_entries": similar,
    }
