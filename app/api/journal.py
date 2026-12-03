"""
Journal API router — CRUD endpoints for journal entries.

POST /api/journal   → creates entry, triggers NLP as BackgroundTask
  Returns immediately with processing_status="pending".
  Frontend polls GET /api/analysis/{id} to get results.
  Correction #2: Never blocks response waiting for NLP.
"""
from __future__ import annotations
import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.schemas.journal import (
    JournalEntryCreate,
    JournalEntryResponse,
    JournalEntryUpdate,
    JournalListResponse,
)
from app.services import journal_service
from app.services.analysis_service import analysis_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/journal", tags=["journal"])


@router.post("", response_model=JournalEntryResponse, status_code=201)
def create_journal_entry(
    payload: JournalEntryCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Create a new journal entry and trigger NLP processing in the background.

    Returns immediately with processing_status="pending".
    The client should poll GET /api/analysis/{id} to retrieve results.
    """
    entry = journal_service.create_entry(db, payload)

    # Trigger NLP as a background task — does NOT block the HTTP response
    background_tasks.add_task(analysis_service.run, entry.id, db)

    return entry


@router.get("", response_model=JournalListResponse)
def list_journal_entries(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """Return paginated journal entries, most recent first."""
    items, total = journal_service.get_entries(db, page=page, page_size=page_size, search=search)
    list_items = [journal_service.build_list_item(e) for e in items]
    return JournalListResponse(
        items=list_items,
        total=total,
        page=page,
        page_size=page_size,
        has_more=(page * page_size) < total,
    )


@router.get("/{entry_id}", response_model=JournalEntryResponse)
def get_journal_entry(entry_id: int, db: Session = Depends(get_db)):
    """Retrieve a single journal entry by ID."""
    entry = journal_service.get_entry(db, entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")
    return entry


@router.put("/{entry_id}", response_model=JournalEntryResponse)
def update_journal_entry(
    entry_id: int,
    payload: JournalEntryUpdate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Update a journal entry and re-trigger NLP processing."""
    entry = journal_service.update_entry(db, entry_id, payload)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")

    if payload.entry_text is not None:
        background_tasks.add_task(analysis_service.run, entry_id, db)

    return entry


@router.delete("/{entry_id}", status_code=204)
def delete_journal_entry(entry_id: int, db: Session = Depends(get_db)):
    """
    Delete a journal entry and all associated NLP results.

    CASCADE DELETE removes extracted_experiences, extracted_relations,
    sentence_embeddings, and temporal_contexts automatically via
    SQLite PRAGMA foreign_keys=ON (enforced in database.py).
    """
    deleted = journal_service.delete_entry(db, entry_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found")


@router.post("/seed-demo")
def seed_demo_data(db: Session = Depends(get_db)):
    """
    Seed the database with longitudinal demo entries and run hybrid NLP analysis.
    Requires explicit user consent before transmitting entries to the Gemini API.
    """
    from app.config import settings
    from app.services.consent_service import is_consent_granted

    if settings.REQUIRE_LLM_CONSENT and not is_consent_granted(db):
        raise HTTPException(
            status_code=403,
            detail="Explicit user consent is required before analyzing demo entries with the Gemini API.",
        )

    from app.scripts.seed_demo_data import seed_dataset
    count = seed_dataset(clear_existing=True)
    return {"message": f"Successfully seeded and analyzed {count} demo entries.", "count": count}
