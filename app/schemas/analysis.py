"""
Pydantic schemas for NLP analysis results.

Correction #2: AnalysisResponse includes processing_status so the frontend
can implement polling without blocking the HTTP response.

Correction #3: emotion and polarity fields are Optional throughout — they
are None in Stage 1 and populated after Stage 2 is implemented.
"""
from __future__ import annotations
import datetime
from typing import Optional
from pydantic import BaseModel


class ExtractedExperienceSchema(BaseModel):
    """A single extracted wellbeing experience."""
    model_config = {"from_attributes": True}

    id: int
    aspect: str
    extracted_phrase: str
    normalized_value: Optional[str] = None
    negated: bool
    polarity: Optional[str] = None       # Correction #3: nullable
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    emotion_model_used: Optional[str] = None
    is_uncertain: bool = False
    emotion_reason: Optional[str] = None
    context: Optional[str] = None
    temporal_reference: Optional[str] = None
    quantity: Optional[str] = None
    evidence_text: Optional[str] = None
    extraction_model: Optional[str] = None
    analysis_version: Optional[str] = None
    validation_status: Optional[str] = None
    processing_timestamp: Optional[datetime.datetime] = None
    sentence_index: int
    sentence_text: Optional[str] = None


class ExtractedRelationSchema(BaseModel):
    """A relationship between two wellbeing aspects."""
    model_config = {"from_attributes": True}

    id: int
    source_aspect: str
    target_aspect: str
    source_phrase: str
    target_phrase: str
    relation_type: str   # explicit_causal | explicit_temporal | co_occurrence
    cue_word: Optional[str] = None
    sentence_index: Optional[int] = None
    sentence_text: Optional[str] = None
    evidence_text: Optional[str] = None


class SimilarEntrySchema(BaseModel):
    """A semantically similar previous entry found by the semantic engine."""
    entry_id: int
    entry_date: datetime.date
    matched_sentence: str
    similarity: float
    entry_preview: str


class AnalysisResponse(BaseModel):
    """
    Full NLP analysis for a journal entry.

    Correction #2: processing_status field drives frontend polling.
    Frontend calls GET /api/analysis/{id} repeatedly until
    processing_status is "processed" or "failed".
    """
    model_config = {"from_attributes": True}

    entry_id: int
    entry_date: datetime.date
    entry_text: str
    processing_status: str   # pending | processed | failed
    processing_error: Optional[str] = None

    experiences: list[ExtractedExperienceSchema] = []
    relations: list[ExtractedRelationSchema] = []
    similar_entries: list[SimilarEntrySchema] = []

    # Summary counts for dashboard
    aspect_counts: dict[str, int] = {}
    has_negation: bool = False
    has_contrast: bool = False
    sentence_count: int = 0
