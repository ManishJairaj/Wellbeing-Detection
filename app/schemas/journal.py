"""
Pydantic schemas for journal entry request/response validation.
"""
from __future__ import annotations
import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class JournalEntryCreate(BaseModel):
    """Request body for creating a new journal entry."""
    entry_text: str = Field(..., min_length=10, max_length=50000, description="Journal entry text")
    entry_date: datetime.date = Field(default_factory=datetime.date.today)

    @field_validator("entry_text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class JournalEntryUpdate(BaseModel):
    """Request body for updating an existing journal entry."""
    entry_text: Optional[str] = Field(None, min_length=10, max_length=50000)
    entry_date: Optional[datetime.date] = None

    @field_validator("entry_text")
    @classmethod
    def strip_whitespace(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v else v


class JournalEntryResponse(BaseModel):
    """Response schema for a journal entry."""
    model_config = {"from_attributes": True}

    id: int
    entry_text: str
    entry_date: datetime.date
    processing_status: str  # pending | processed | failed
    processing_error: Optional[str] = None
    is_demo: bool
    created_at: datetime.datetime
    updated_at: datetime.datetime


class JournalEntryListItem(BaseModel):
    """Compact entry representation for list views."""
    model_config = {"from_attributes": True}

    id: int
    entry_date: datetime.date
    entry_preview: str  # First 150 chars
    processing_status: str
    is_demo: bool
    created_at: datetime.datetime


class JournalListResponse(BaseModel):
    """Paginated list of journal entries."""
    items: list[JournalEntryListItem]
    total: int
    page: int
    page_size: int
    has_more: bool
