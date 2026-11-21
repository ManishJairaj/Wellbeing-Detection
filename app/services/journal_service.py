"""
Journal service — CRUD business logic for journal entries.

Keeps database operations out of API route handlers.
All methods take a SQLAlchemy Session as the first argument.
"""
from __future__ import annotations
import datetime
import logging
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.journal import JournalEntry
from app.schemas.journal import JournalEntryCreate, JournalEntryListItem, JournalEntryUpdate

logger = logging.getLogger(__name__)


def create_entry(db: Session, payload: JournalEntryCreate) -> JournalEntry:
    """Create a new journal entry with processing_status='pending'."""
    entry = JournalEntry(
        entry_text=payload.entry_text,
        entry_date=payload.entry_date,
        processing_status="pending",
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    logger.info(f"Created JournalEntry id={entry.id} date={entry.entry_date}")
    return entry


def get_entry(db: Session, entry_id: int) -> Optional[JournalEntry]:
    """Retrieve a single entry by ID."""
    return db.get(JournalEntry, entry_id)


def get_entries(
    db: Session,
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
) -> tuple[list[JournalEntry], int]:
    """
    Return paginated journal entries, most recent first.
    Optional full-text search on entry_text.
    Returns (items, total_count).
    """
    stmt = select(JournalEntry).order_by(JournalEntry.entry_date.desc(), JournalEntry.id.desc())

    if search:
        stmt = stmt.where(JournalEntry.entry_text.contains(search))

    total = db.scalar(select(func.count()).select_from(stmt.subquery()))

    offset = (page - 1) * page_size
    items = db.scalars(stmt.offset(offset).limit(page_size)).all()

    return list(items), total or 0


def update_entry(db: Session, entry_id: int, payload: JournalEntryUpdate) -> Optional[JournalEntry]:
    """Update entry text and/or date. Resets processing_status to 'pending'."""
    entry = db.get(JournalEntry, entry_id)
    if not entry:
        return None

    if payload.entry_text is not None:
        entry.entry_text = payload.entry_text
        entry.processing_status = "pending"  # Re-trigger NLP
    if payload.entry_date is not None:
        entry.entry_date = payload.entry_date

    entry.updated_at = datetime.datetime.utcnow()
    db.commit()
    db.refresh(entry)
    logger.info(f"Updated JournalEntry id={entry_id}")
    return entry


def delete_entry(db: Session, entry_id: int) -> bool:
    """
    Delete a journal entry and all cascaded records.

    SQLite CASCADE DELETE will remove:
    - extracted_experiences (and their temporal_contexts)
    - extracted_relations
    - sentence_embeddings

    This requires PRAGMA foreign_keys=ON (enforced in database.py).
    """
    entry = db.get(JournalEntry, entry_id)
    if not entry:
        return False

    db.delete(entry)
    db.commit()
    logger.info(f"Deleted JournalEntry id={entry_id} with all cascaded records")
    return True


def mark_processing_status(
    db: Session,
    entry_id: int,
    status: str,
    error_message: Optional[str] = None,
) -> None:
    """Update processing_status. Called by the background NLP task."""
    entry = db.get(JournalEntry, entry_id)
    if entry:
        entry.processing_status = status
        entry.processing_error = error_message
        db.commit()


def build_list_item(entry: JournalEntry) -> JournalEntryListItem:
    """Convert a JournalEntry ORM object to a list-view schema."""
    preview = entry.entry_text[:150]
    if len(entry.entry_text) > 150:
        preview += "…"
    return JournalEntryListItem(
        id=entry.id,
        entry_date=entry.entry_date,
        entry_preview=preview,
        processing_status=entry.processing_status,
        is_demo=entry.is_demo,
        created_at=entry.created_at,
    )
