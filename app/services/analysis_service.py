"""
Analysis Service — Orchestrates the Hybrid Architecture B Pipeline for a Journal Entry.

Pipeline:
  1. Verify explicit user consent for external Gemini API transmission
  2. Gemini LLM API (1 structured request) + Python Validation Layer (llm_extractor)
  3. Clear previous derived records for idempotency
  4. Persist validated ExtractedExperience rows + resolved TemporalContext rows
  5. Persist validated explicit relations + intra-entry co_occurrence relations
  6. Generate & cache 384-d MiniLM sentence embeddings (.npz + SQLite metadata)
  7. Mark processing_status = "processed"

Error Handling:
  Never invents fake rule-based fallback analyses if Gemini fails.
  Rolls back DB transaction, preserves original JournalEntry, and sets
  processing_status = "failed" with a safe error message.
"""
from __future__ import annotations

import datetime
import logging
import os
from typing import List, Optional, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models.database import SessionLocal
from app.models.experience import (
    ExtractedExperience,
    ExtractedRelation,
    SentenceEmbedding,
    TemporalContext,
)
from app.models.journal import JournalEntry
from app.nlp.llm_client import LLMError
from app.nlp.llm_extractor import LLMExtractor, llm_extractor as default_llm_extractor
from app.nlp.semantic_engine import semantic_engine
from app.nlp.temporal_analyzer import temporal_analyzer
from app.schemas.analysis import SimilarEntrySchema
from app.services.consent_service import is_consent_granted
from app.services.journal_service import mark_processing_status

logger = logging.getLogger(__name__)


class AnalysisService:
    """
    Orchestrates LLM-based language understanding, Python validation,
    temporal resolution, and local MiniLM embedding generation.
    """

    def __init__(self, extractor: Optional[LLMExtractor] = None) -> None:
        self._extractor = extractor

    def _get_extractor(self) -> LLMExtractor:
        return self._extractor or default_llm_extractor

    def run_in_background(self, entry_id: int) -> None:
        """
        Safe FastAPI BackgroundTask entrypoint that manages its own DB session.
        """
        db = SessionLocal()
        try:
            self.run(entry_id=entry_id, db=db)
        finally:
            db.close()

    def run(self, entry_id: int, db: Session) -> None:
        """
        Run the hybrid NLP pipeline for `entry_id` within `db`.
        """
        entry: Optional[JournalEntry] = db.get(JournalEntry, entry_id)
        if not entry:
            logger.error(f"AnalysisService.run: entry {entry_id} not found in DB")
            return

        try:
            logger.info(f"Starting hybrid analysis for entry {entry_id}")

            # Step 1: Verify explicit user consent before transmitting to Gemini
            if settings.REQUIRE_LLM_CONSENT and not is_consent_granted(db):
                msg = (
                    "Consent required: External Gemini API analysis requires explicit user consent. "
                    "Please grant consent in Settings or on the Journal page and retry."
                )
                logger.warning(f"Analysis blocked for entry {entry_id}: user consent not granted.")
                mark_processing_status(db, entry_id, "failed", msg)
                return

            # Step 2: Gemini Language Understanding + Python Validation
            extractor = self._get_extractor()
            extraction_result = extractor.extract(
                entry_text=entry.entry_text,
                entry_date=entry.entry_date,
            )
            validated = extraction_result.analysis
            sentences = extraction_result.sentences

            # Step 3: Clear existing derived data for idempotency (re-processing)
            for exp in list(entry.experiences):
                db.delete(exp)
            for rel in list(entry.relations):
                db.delete(rel)
            for emb in list(entry.embeddings):
                if emb.embedding_path and os.path.exists(emb.embedding_path):
                    try:
                        os.remove(emb.embedding_path)
                    except OSError:
                        pass
                db.delete(emb)
            db.flush()

            now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

            # Step 4: Persist validated ExtractedExperience & resolved TemporalContext
            for exp_data in validated.experiences:
                exp_orm = ExtractedExperience(
                    entry_id=entry_id,
                    aspect=exp_data.aspect,
                    extracted_phrase=exp_data.extracted_phrase,
                    normalized_value=exp_data.normalized_value,
                    negated=exp_data.negated,
                    polarity=exp_data.polarity,
                    emotion=exp_data.emotion,
                    emotion_confidence=exp_data.emotion_confidence,
                    emotion_model_used="gemini",
                    is_uncertain=exp_data.is_uncertain,
                    emotion_reason=exp_data.emotion_reason,
                    context=exp_data.context,
                    temporal_reference=exp_data.temporal_reference,
                    quantity=exp_data.quantity,
                    evidence_text=exp_data.evidence_text,
                    extraction_model=settings.GEMINI_MODEL,
                    analysis_version=settings.ANALYSIS_VERSION,
                    validation_status="validated",
                    processing_timestamp=now,
                    sentence_index=exp_data.sentence_index,
                    sentence_text=exp_data.sentence_text,
                )
                db.add(exp_orm)
                db.flush()

                if exp_data.temporal_reference:
                    resolved = temporal_analyzer.resolve_temporal_reference(
                        exp_data.temporal_reference, entry.entry_date
                    )
                    temp_ctx = TemporalContext(
                        experience_id=exp_orm.id,
                        entry_id=entry_id,
                        time_expression=exp_data.temporal_reference,
                        anchor_date=resolved.anchor_date,
                        resolved=resolved.resolved,
                        recurrence_candidate=resolved.resolved,
                    )
                    db.add(temp_ctx)

            # Step 5: Persist validated explicit relations + intra-entry co_occurrence
            explicit_pairs: Set[Tuple[str, str]] = set()
            relation_count = 0

            for rel_data in validated.relations:
                pair = tuple(sorted([rel_data.source_aspect, rel_data.target_aspect]))
                explicit_pairs.add((pair[0], pair[1]))
                rel_orm = ExtractedRelation(
                    entry_id=entry_id,
                    source_aspect=rel_data.source_aspect,
                    target_aspect=rel_data.target_aspect,
                    source_phrase=rel_data.source_phrase,
                    target_phrase=rel_data.target_phrase,
                    relation_type=rel_data.relation_type,
                    cue_word=rel_data.cue_word,
                    sentence_index=rel_data.sentence_index,
                    sentence_text=rel_data.sentence_text,
                    evidence_text=rel_data.evidence_text,
                )
                db.add(rel_orm)
                relation_count += 1

            co_occ_relations = _build_co_occurrence_relations(
                experiences=validated.experiences,
                entry_id=entry_id,
                exclude_pairs=explicit_pairs,
            )
            for co_rel in co_occ_relations:
                db.add(co_rel)
                relation_count += 1

            # Step 6: Generate and cache local 384-d MiniLM sentence embeddings
            for sent_idx, sent_text in enumerate(sentences):
                cleaned_sent = sent_text.strip()
                if not cleaned_sent:
                    continue

                text_hash = semantic_engine.compute_hash(cleaned_sent)
                expected_path = semantic_engine.get_embedding_path(entry_id, sent_idx)

                cached_vec = semantic_engine.load_embedding(expected_path, expected_hash=text_hash)
                if cached_vec is None:
                    vec = semantic_engine.embed_text(cleaned_sent)
                    saved_path = semantic_engine.save_embedding(entry_id, sent_idx, cleaned_sent, vec)
                else:
                    saved_path = str(expected_path)

                emb_orm = SentenceEmbedding(
                    entry_id=entry_id,
                    sentence_index=sent_idx,
                    sentence_text=cleaned_sent,
                    embedding_path=saved_path,
                    text_hash=text_hash,
                )
                db.add(emb_orm)

            db.commit()
            mark_processing_status(db, entry_id, "processed")
            logger.info(
                f"Entry {entry_id} processed: "
                f"{len(validated.experiences)} experiences, "
                f"{relation_count} relations, "
                f"{len(sentences)} embeddings"
            )

        except LLMError as exc:
            db.rollback()
            error_msg = f"{type(exc).__name__}: {str(exc)}"
            logger.error(f"Gemini analysis failed for entry {entry_id}: {error_msg}")
            mark_processing_status(db, entry_id, "failed", error_msg)

        except Exception as exc:
            db.rollback()
            error_msg = f"{type(exc).__name__}: {str(exc)}"
            logger.exception(f"Hybrid pipeline failed for entry {entry_id}: {error_msg}")
            mark_processing_status(db, entry_id, "failed", error_msg)


def find_similar_entries(
    db: Session,
    entry_id: int,
    top_k: int = 5,
    threshold: float = 0.50,
) -> List[SimilarEntrySchema]:
    """
    Find semantically similar past journal entries using local MiniLM embeddings.
    """
    current_entry = db.get(JournalEntry, entry_id)
    if not current_entry or not current_entry.embeddings:
        return []

    other_embeddings = db.scalars(
        select(SentenceEmbedding).where(SentenceEmbedding.entry_id != entry_id)
    ).all()

    if not other_embeddings:
        return []

    candidates = [
        {
            "entry_id": emb.entry_id,
            "sentence_index": emb.sentence_index,
            "sentence_text": emb.sentence_text,
            "embedding_path": emb.embedding_path,
            "text_hash": emb.text_hash,
        }
        for emb in other_embeddings
    ]

    best_matches_by_entry: dict[int, Tuple[float, str]] = {}

    for emb in current_entry.embeddings:
        vec = semantic_engine.load_embedding(emb.embedding_path, expected_hash=emb.text_hash)
        if vec is None:
            vec = semantic_engine.embed_text(emb.sentence_text)

        matches = semantic_engine.find_similar(
            query=vec,
            candidates=candidates,
            top_k=top_k * 2,
            threshold=threshold,
        )

        for match in matches:
            if match.entry_id not in best_matches_by_entry:
                best_matches_by_entry[match.entry_id] = (match.similarity_score, match.sentence_text)
            else:
                existing_score, _ = best_matches_by_entry[match.entry_id]
                if match.similarity_score > existing_score:
                    best_matches_by_entry[match.entry_id] = (match.similarity_score, match.sentence_text)

    if not best_matches_by_entry:
        return []

    sorted_matched_entries = sorted(
        best_matches_by_entry.items(), key=lambda kv: kv[1][0], reverse=True
    )[:top_k]

    results: List[SimilarEntrySchema] = []
    for other_id, (sim_score, matched_sent) in sorted_matched_entries:
        other_entry = db.get(JournalEntry, other_id)
        if not other_entry:
            continue

        preview = other_entry.entry_text.strip()
        if len(preview) > 130:
            preview = preview[:130] + "..."

        results.append(
            SimilarEntrySchema(
                entry_id=other_entry.id,
                entry_date=other_entry.entry_date,
                matched_sentence=matched_sent,
                similarity=round(sim_score, 4),
                entry_preview=preview,
            )
        )

    return results


def _build_co_occurrence_relations(
    experiences: list,
    entry_id: int,
    exclude_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> list[ExtractedRelation]:
    """
    Build intra-entry co-occurrence relations for distinct aspects in the same entry.
    Never labels co-occurrence as explicit causation.
    """
    relations = []
    seen_pairs: Set[Tuple[str, str]] = set(exclude_pairs or set())

    for i, exp_a in enumerate(experiences):
        for exp_b in experiences[i + 1:]:
            if exp_a.aspect == exp_b.aspect:
                continue

            pair = tuple(sorted([exp_a.aspect, exp_b.aspect]))
            if pair in seen_pairs:
                continue
            seen_pairs.add((pair[0], pair[1]))

            relations.append(
                ExtractedRelation(
                    entry_id=entry_id,
                    source_aspect=exp_a.aspect,
                    target_aspect=exp_b.aspect,
                    source_phrase=exp_a.extracted_phrase,
                    target_phrase=exp_b.extracted_phrase,
                    relation_type="co_occurrence",
                    cue_word=None,
                    sentence_index=None,
                    sentence_text=None,
                    evidence_text=None,
                )
            )

    return relations


# Single shared instance
analysis_service = AnalysisService()
