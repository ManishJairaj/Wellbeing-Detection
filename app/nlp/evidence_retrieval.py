"""
Evidence Retrieval Module — Wellbeing Detective NLP Pipeline

Retrieves ground-truth journal entries and sentence-level evidence supporting
discovered patterns. Never fabricates entries or returns simulated data.
"""
from __future__ import annotations

import datetime
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.journal import JournalEntry

logger = logging.getLogger(__name__)


@dataclass
class SupportingEvidenceItem:
    """Detailed evidence unit linking a pattern to a real journal entry."""
    entry_id: int
    entry_date: datetime.date
    entry_text: str
    entry_preview: str
    matched_sentences: List[str]
    matched_aspects: List[str]
    relevance_score: Optional[float] = None


class EvidenceRetrievalService:
    """
    Retrieves and formats real supporting entries for discovered patterns.
    """

    @staticmethod
    def retrieve_evidence_for_pattern(
        db: Session,
        supporting_entry_ids: Union[List[int], str],
        relevant_aspects: Optional[Union[List[str], str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch full journal entries and highlight relevant sentences and aspects.
        """
        # Parse entry IDs
        if isinstance(supporting_entry_ids, str):
            try:
                entry_ids: List[int] = json.loads(supporting_entry_ids)
            except Exception:
                entry_ids = []
        else:
            entry_ids = list(supporting_entry_ids)

        if not entry_ids:
            return []

        # Parse aspects
        if isinstance(relevant_aspects, str):
            try:
                aspect_filter: List[str] = json.loads(relevant_aspects)
            except Exception:
                aspect_filter = []
        elif relevant_aspects:
            aspect_filter = list(relevant_aspects)
        else:
            aspect_filter = []

        aspect_filter_set = set(a.lower() for a in aspect_filter)

        # Retrieve entries from database
        stmt = select(JournalEntry).where(JournalEntry.id.in_(entry_ids)).order_by(JournalEntry.entry_date.desc())
        entries = db.scalars(stmt).all()

        evidence_items: List[Dict[str, Any]] = []

        for entry in entries:
            # Gather aspect mentions and sentences
            found_aspects = []
            matched_sentences: List[str] = []

            for exp in entry.experiences:
                found_aspects.append(exp.aspect)
                if not aspect_filter_set or exp.aspect.lower() in aspect_filter_set:
                    if exp.sentence_text and exp.sentence_text not in matched_sentences:
                        matched_sentences.append(exp.sentence_text)

            # Fallback if no specific sentence isolated
            if not matched_sentences and entry.entry_text:
                matched_sentences.append(entry.entry_text.split(".")[0] + ".")

            preview = entry.entry_text.strip()
            if len(preview) > 130:
                preview = preview[:130] + "..."

            evidence_items.append({
                "entry_id": entry.id,
                "entry_date": entry.entry_date.isoformat() if entry.entry_date else None,
                "entry_text": entry.entry_text,
                "entry_preview": preview,
                "matched_sentences": matched_sentences,
                "matched_aspects": sorted(list(set(found_aspects))),
            })

        return evidence_items


# Singleton instance
evidence_retriever = EvidenceRetrievalService()
