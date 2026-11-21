"""
Discovery Service — Orchestrates Pattern Discovery, Persistence, and Evidence Retrieval.

Follows Correction #4:
  - Only generates and saves patterns when evidence meets the minimum empirical threshold (N >= 10).
  - Returns explicit, helpful feedback when data is insufficient.
  - Clears stale pattern records upon refreshing to ensure pattern freshness.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.experience import ExtractedRelation
from app.models.journal import JournalEntry
from app.models.pattern import DiscoveredPattern
from app.nlp.evidence_retrieval import evidence_retriever
from app.nlp.pattern_discovery import MIN_ENTRIES_FOR_DISCOVERY, pattern_discovery_engine

logger = logging.getLogger(__name__)


class DiscoveryService:
    """
    Coordinates multi-method pattern discovery and database synchronization.
    """

    def run_discovery(
        self,
        db: Session,
        min_entries: int = MIN_ENTRIES_FOR_DISCOVERY,
    ) -> Tuple[List[DiscoveredPattern], int, Optional[str]]:
        """
        Execute the full discovery pipeline across all processed entries.
        Replaces existing persisted patterns with newly discovered findings.
        """
        # Fetch all processed journal entries
        stmt = (
            select(JournalEntry)
            .where(JournalEntry.processing_status == "processed")
            .order_by(JournalEntry.entry_date.asc())
        )
        entries = db.scalars(stmt).all()
        total_processed = len(entries)

        if total_processed < min_entries:
            msg = (
                f"Insufficient data: {total_processed} of {min_entries} required entries recorded. "
                "The system requires at least 10 journal entries before discovering statistically valid recurring patterns."
            )
            # Clear any stale patterns if entries dropped below threshold
            db.execute(delete(DiscoveredPattern))
            db.commit()
            return [], total_processed, msg

        # Prepare entry payload for discovery engine
        entries_data: List[Dict[str, Any]] = []
        for e in entries:
            aspects = [exp.aspect for exp in e.experiences]
            sentences = [
                {
                    "text": emb.sentence_text,
                    "embedding_path": emb.embedding_path,
                    "text_hash": emb.text_hash,
                }
                for emb in e.embeddings
            ]
            entries_data.append({
                "id": e.id,
                "date": e.entry_date,
                "text": e.entry_text,
                "aspects": aspects,
                "experiences": [
                    {
                        "aspect": exp.aspect,
                        "phrase": exp.extracted_phrase,
                        "polarity": exp.polarity,
                        "emotion": exp.emotion,
                    }
                    for exp in e.experiences
                ],
                "sentences": sentences,
            })

        # Fetch relations
        rel_stmt = select(ExtractedRelation)
        relations = db.scalars(rel_stmt).all()
        relations_data = [
            {
                "entry_id": r.entry_id,
                "source_aspect": r.source_aspect,
                "target_aspect": r.target_aspect,
                "source_phrase": r.source_phrase,
                "target_phrase": r.target_phrase,
                "relation_type": r.relation_type,
                "cue_word": r.cue_word,
            }
            for r in relations
        ]

        # Execute discovery algorithms
        candidates, message = pattern_discovery_engine.discover_patterns(
            entries_data=entries_data,
            relations_data=relations_data,
            min_entries=min_entries,
        )

        # Clear existing patterns
        db.execute(delete(DiscoveredPattern))

        persisted_patterns: List[DiscoveredPattern] = []
        for cand in candidates:
            pattern_orm = DiscoveredPattern(
                pattern_type=cand.pattern_type,
                title=cand.title,
                explanation=cand.explanation,
                supporting_entry_ids=json.dumps(cand.supporting_entry_ids),
                relevant_aspects=json.dumps(cand.relevant_aspects),
                evidence_type=cand.evidence_type,
                evidence_count=cand.evidence_count,
                date_range_start=cand.date_range_start,
                date_range_end=cand.date_range_end,
                limitations=cand.limitations,
            )
            db.add(pattern_orm)
            persisted_patterns.append(pattern_orm)

        db.commit()

        # Refresh instances from DB
        for p in persisted_patterns:
            db.refresh(p)

        logger.info(
            f"Pattern discovery completed: {len(persisted_patterns)} patterns found from {total_processed} entries."
        )
        return persisted_patterns, total_processed, message

    def get_discoveries(
        self,
        db: Session,
    ) -> Tuple[List[DiscoveredPattern], int, Optional[str]]:
        """
        Get all current discovered patterns. Runs discovery if not yet executed.
        """
        stmt = select(DiscoveredPattern).order_by(DiscoveredPattern.evidence_count.desc())
        patterns = db.scalars(stmt).all()

        count_stmt = select(JournalEntry).where(JournalEntry.processing_status == "processed")
        processed_entries = db.scalars(count_stmt).all()
        total_processed = len(processed_entries)

        if not patterns and total_processed >= MIN_ENTRIES_FOR_DISCOVERY:
            return self.run_discovery(db)

        if total_processed < MIN_ENTRIES_FOR_DISCOVERY:
            msg = (
                f"Insufficient data: {total_processed} of {MIN_ENTRIES_FOR_DISCOVERY} required entries recorded. "
                "The system requires at least 10 journal entries before discovering statistically valid recurring patterns."
            )
            return list(patterns), total_processed, msg

        return list(patterns), total_processed, None

    def get_pattern_with_evidence(
        self,
        db: Session,
        pattern_id: int,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve a single pattern along with its real ground-truth supporting entries.
        """
        pattern = db.get(DiscoveredPattern, pattern_id)
        if not pattern:
            return None

        evidence_items = evidence_retriever.retrieve_evidence_for_pattern(
            db=db,
            supporting_entry_ids=pattern.supporting_entry_ids,
            relevant_aspects=pattern.relevant_aspects,
        )

        return {
            "id": pattern.id,
            "pattern_type": pattern.pattern_type,
            "title": pattern.title,
            "explanation": pattern.explanation,
            "relevant_aspects": pattern.relevant_aspects,
            "evidence_type": pattern.evidence_type,
            "evidence_count": pattern.evidence_count,
            "limitations": pattern.limitations,
            "supporting_entries": evidence_items,
            "created_at": pattern.created_at,
        }


# Singleton instance
discovery_service = DiscoveryService()
