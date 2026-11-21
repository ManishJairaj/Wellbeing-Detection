"""
Semantic Search API — Stage 4.

GET /api/search?q=<query>&top_k=10&threshold=0.40

Embeds the query with the same MiniLM model used for journal entries,
then computes cosine similarity against all stored sentence embeddings.
Returns the top-k results above threshold, ranked by similarity.

No LLM, no cloud API — pure local cosine similarity.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.experience import SentenceEmbedding
from app.models.journal import JournalEntry
from app.nlp.semantic_engine import semantic_engine
from app.nlp.model_registry import ModelRegistry
from app.schemas.discovery import SearchResponse, SearchResultItem

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/search", tags=["search"])

DEFAULT_THRESHOLD = 0.35
DEFAULT_TOP_K = 10
MAX_TOP_K = 50


@router.get("", response_model=SearchResponse)
def semantic_search(
    q: str = Query(..., min_length=2, description="Natural language search query"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K),
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
) -> SearchResponse:
    """
    Retrieve journal sentences semantically similar to the query.

    Implementation:
      1. Embed the query with all-MiniLM-L6-v2 (same model used for entries).
      2. Load candidate embeddings from stored .npz files.
      3. Compute cosine similarity; keep results >= threshold.
      4. Sort descending; return top_k.

    Does NOT perform keyword matching, LLM inference, or any cloud call.
    """
    # Ensure the model is ready
    if not ModelRegistry._initialized:
        raise HTTPException(status_code=503, detail="NLP models not yet initialised.")

    # Embed the query
    query_vec = semantic_engine.embed_text(q)
    if query_vec is None:
        return SearchResponse(
            query=q,
            results=[],
            message="Could not embed query — sentence transformer unavailable.",
        )

    # Load all stored sentence embeddings with their journal entry data
    stmt = (
        select(
            SentenceEmbedding.entry_id,
            SentenceEmbedding.sentence_index,
            SentenceEmbedding.sentence_text,
            SentenceEmbedding.embedding_path,
            SentenceEmbedding.text_hash,
            JournalEntry.entry_date,
            JournalEntry.entry_text,
        )
        .join(JournalEntry, JournalEntry.id == SentenceEmbedding.entry_id)
        .where(JournalEntry.processing_status == "processed")
    )
    rows = db.execute(stmt).all()

    if not rows:
        return SearchResponse(
            query=q,
            results=[],
            message="No processed journal entries found. Write and process some entries first.",
        )

    # Build candidate list for semantic_engine.find_similar()
    candidates = []
    for row in rows:
        candidates.append(
            {
                "entry_id": row.entry_id,
                "sentence_index": row.sentence_index,
                "sentence_text": row.sentence_text or "",
                "embedding_path": row.embedding_path,
                "text_hash": row.text_hash,
                # Metadata passed through for result building
                "_entry_date": row.entry_date,
                "_entry_text": row.entry_text,
            }
        )

    if not candidates:
        return SearchResponse(query=q, results=[], message="No embeddings available.")

    # Run similarity search
    matches = semantic_engine.find_similar(
        query=query_vec,
        candidates=candidates,
        top_k=top_k,
        threshold=threshold,
    )

    # Build a lookup from (entry_id, sentence_index) → metadata
    meta = {
        (c["entry_id"], c["sentence_index"]): c
        for c in candidates
    }

    results: list[SearchResultItem] = []
    for match in matches:
        c = meta.get((match.entry_id, match.sentence_index), {})
        entry_text = c.get("_entry_text", "")
        preview = entry_text[:200].rsplit(" ", 1)[0] + "…" if len(entry_text) > 200 else entry_text
        results.append(
            SearchResultItem(
                entry_id=match.entry_id,
                entry_date=c.get("_entry_date"),
                matched_sentence=match.sentence_text,
                similarity=match.similarity_score,
                entry_preview=preview,
            )
        )

    message: Optional[str] = None
    if not results:
        message = f"No results found above similarity threshold {threshold:.0%}. Try a lower threshold or rephrase your query."

    return SearchResponse(query=q, results=results, message=message)
