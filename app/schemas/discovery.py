"""
Pydantic schemas for pattern discovery results.
"""
from __future__ import annotations
import datetime
from typing import Optional
from pydantic import BaseModel


class DiscoveredPatternSchema(BaseModel):
    """A discovered pattern with supporting evidence."""
    model_config = {"from_attributes": True}

    id: int
    pattern_type: str
    title: str
    explanation: str
    supporting_entry_ids: str   # JSON string — parsed by frontend
    relevant_aspects: str       # JSON string
    evidence_type: str
    evidence_count: int
    date_range_start: Optional[datetime.date] = None
    date_range_end: Optional[datetime.date] = None
    limitations: str
    created_at: datetime.datetime


class DiscoveryListResponse(BaseModel):
    """Response for GET /api/discoveries."""
    patterns: list[DiscoveredPatternSchema]
    total: int
    entries_analyzed: int
    # Correction #4: message present when evidence is insufficient
    message: Optional[str] = None  # e.g. "Insufficient data — fewer than 10 processed entries."


class PatternDetailResponse(BaseModel):
    """Single pattern with full supporting entry texts."""
    model_config = {"from_attributes": True}

    id: int
    pattern_type: str
    title: str
    explanation: str
    relevant_aspects: str
    evidence_type: str
    evidence_count: int
    limitations: str
    supporting_entries: list[dict]  # {id, date, preview, text}
    created_at: datetime.datetime


class SearchRequest(BaseModel):
    """Request body for semantic search."""
    query: str
    top_k: int = 5


class SearchResultItem(BaseModel):
    """A single semantic search result."""
    entry_id: int
    entry_date: datetime.date
    matched_sentence: str
    similarity: float
    entry_preview: str


class SearchResponse(BaseModel):
    """Response for POST /api/search."""
    query: str
    results: list[SearchResultItem]
    message: Optional[str] = None  # Set when no results found
