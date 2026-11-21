"""
Analysis service — orchestrates the NLP pipeline for a single journal entry.

Stage 1 + Stage 2 pipeline:
  1. preprocessing.py    → ProcessedEntry (negation, contrast, tokens)
  2. experience_extractor.py → List[ExtractedExperienceData]
  3. emotion_analyzer.py → EmotionResult per aspect-specific span
  4. Save ExtractedExperience rows (with emotion, confidence, model provenance)
  5. semantic_engine.py  → SentenceEmbedding rows + .npz files with SHA-256 caching
  6. Save ExtractedRelation rows (co-occurrences)
  7. Update processing_status to "processed"

Error Handling:
  Catches all exceptions, sets processing_status="failed", records processing_error,
  and rolls back DB transaction so frontend polling receives a definitive response.
"""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.experience import (
    ExtractedExperience,
    ExtractedRelation,
    SentenceEmbedding,
    TemporalContext,
)
from app.models.journal import JournalEntry
from app.nlp.emotion_analyzer import emotion_analyzer
from app.nlp.experience_extractor import ExperienceExtractor
from app.nlp.preprocessing import TextPreprocessor
from app.nlp.relation_extractor import relation_extractor
from app.nlp.semantic_engine import semantic_engine
from app.nlp.temporal_analyzer import temporal_analyzer
from app.schemas.analysis import SimilarEntrySchema
from app.services.journal_service import mark_processing_status

logger = logging.getLogger(__name__)


class AnalysisService:
    """
    Orchestrates all NLP modules for a single journal entry.
    Instantiated once; preprocessor, extractor, emotion analyzer, and semantic engine
    are reused across calls.
    """

    def __init__(self) -> None:
        self._preprocessor: Optional[TextPreprocessor] = None
        self._extractor: Optional[ExperienceExtractor] = None

    def _get_preprocessor(self) -> TextPreprocessor:
        if self._preprocessor is None:
            self._preprocessor = TextPreprocessor()
        return self._preprocessor

    def _get_extractor(self) -> ExperienceExtractor:
        if self._extractor is None:
            self._extractor = ExperienceExtractor()
        return self._extractor

    def run(self, entry_id: int, db: Session) -> None:
        """
        Run the full NLP pipeline for entry_id.

        Called as a FastAPI BackgroundTask. Catches all exceptions,
        sets processing_status="failed" so the frontend polling gets a
        definitive result rather than waiting indefinitely.
        """
        entry: Optional[JournalEntry] = db.get(JournalEntry, entry_id)
        if not entry:
            logger.error(f"AnalysisService.run: entry {entry_id} not found in DB")
            return

        try:
            logger.info(f"Starting NLP analysis for entry {entry_id}")

            # Step 1: Preprocessing
            preprocessor = self._get_preprocessor()
            processed = preprocessor.process(entry.entry_text)

            # Step 2: Experience extraction
            extractor = self._get_extractor()
            experience_data_list = extractor.extract(processed, entry.entry_date)

            # Step 3: Aspect-level Emotion Analysis (Stage 2)
            for exp_data in experience_data_list:
                sent_text = exp_data.sentence_text or entry.entry_text
                emo_result = emotion_analyzer.analyze_experience(
                    sentence_text=sent_text,
                    extracted_phrase=exp_data.extracted_phrase,
                    aspect=exp_data.aspect,
                )
                exp_data.emotion = emo_result.primary_emotion
                exp_data.emotion_confidence = emo_result.confidence
                # Store model provenance: "distilroberta" or "vader_fallback"
                setattr(exp_data, "emotion_model_used", emo_result.model_used)

                # Ensure polarity is populated
                if not exp_data.polarity or exp_data.polarity == "uncertain":
                    if emo_result.primary_emotion == "joy":
                        exp_data.polarity = "negative" if exp_data.negated else "positive"
                    elif emo_result.primary_emotion in ("sadness", "fear", "anger", "disgust"):
                        exp_data.polarity = "positive" if exp_data.negated else "negative"
                    elif emo_result.primary_emotion == "neutral":
                        exp_data.polarity = "neutral"
                    elif emo_result.is_uncertain:
                        exp_data.polarity = "uncertain"

            # Step 4: Clear existing data for idempotency (if entry re-processed)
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

            # Step 5: Save extracted experiences and resolved temporal contexts
            for exp_data in experience_data_list:
                exp_orm = ExtractedExperience(
                    entry_id=entry_id,
                    aspect=exp_data.aspect,
                    extracted_phrase=exp_data.extracted_phrase,
                    normalized_value=exp_data.normalized_value,
                    negated=exp_data.negated,
                    polarity=exp_data.polarity,
                    emotion=exp_data.emotion,
                    emotion_confidence=exp_data.emotion_confidence,
                    emotion_model_used=getattr(exp_data, "emotion_model_used", "distilroberta"),
                    context=exp_data.context,
                    temporal_reference=exp_data.temporal_reference,
                    quantity=exp_data.quantity,
                    sentence_index=exp_data.sentence_index,
                    sentence_text=exp_data.sentence_text,
                )
                db.add(exp_orm)
                db.flush()  # obtain exp_orm.id for TemporalContext

                # Resolve and persist TemporalContext if temporal expression present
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

            # Step 6: Save relations (explicit causal, explicit temporal, co-occurrences)
            extracted_relations = relation_extractor.extract_relations(
                processed=processed,
                experiences=experience_data_list,
                entry_id=entry_id,
            )
            for rel_data in extracted_relations:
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
                )
                db.add(rel_orm)

            # Step 7: Generate and persist Sentence Embeddings (Stage 2)
            for sent_idx, sent in enumerate(processed.sentences):
                sent_text = sent.text.strip()
                if not sent_text:
                    continue

                text_hash = semantic_engine.compute_hash(sent_text)
                expected_path = semantic_engine.get_embedding_path(entry_id, sent_idx)

                # Check if cached on disk
                cached_vec = semantic_engine.load_embedding(expected_path, expected_hash=text_hash)
                if cached_vec is None:
                    vec = semantic_engine.embed_text(sent_text)
                    saved_path = semantic_engine.save_embedding(entry_id, sent_idx, sent_text, vec)
                else:
                    saved_path = str(expected_path)

                emb_orm = SentenceEmbedding(
                    entry_id=entry_id,
                    sentence_index=sent_idx,
                    sentence_text=sent_text,
                    embedding_path=saved_path,
                    text_hash=text_hash,
                )
                db.add(emb_orm)

            db.commit()

            mark_processing_status(db, entry_id, "processed")
            logger.info(
                f"Entry {entry_id} processed: "
                f"{len(experience_data_list)} experiences, "
                f"{len(extracted_relations)} relations, "
                f"{len(processed.sentences)} embeddings"
            )

        except Exception as exc:
            db.rollback()
            error_msg = f"{type(exc).__name__}: {str(exc)}"
            logger.exception(f"NLP pipeline failed for entry {entry_id}: {error_msg}")
            mark_processing_status(db, entry_id, "failed", error_msg)


def find_similar_entries(
    db: Session,
    entry_id: int,
    top_k: int = 5,
    threshold: float = 0.50,
) -> List[SimilarEntrySchema]:
    """
    Find semantically similar past journal entries for a given entry.

    Loads the current entry's embeddings, compares against all other entries
    stored in the database, and returns the top matching entries.
    """
    current_entry = db.get(JournalEntry, entry_id)
    if not current_entry or not current_entry.embeddings:
        return []

    # Get all other embeddings from the database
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

    # For each sentence in current entry, find matches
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

    # Sort other entry IDs by similarity descending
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
    experiences: list, entry_id: int
) -> list[ExtractedRelation]:
    """
    Build co-occurrence relations for experiences from the same entry.
    These are Stage 1 relations — no causal inference.
    """
    relations = []
    seen_pairs: Set[Tuple[str, str]] = set()

    for i, exp_a in enumerate(experiences):
        for exp_b in experiences[i + 1:]:
            if exp_a.aspect == exp_b.aspect:
                continue

            pair = tuple(sorted([exp_a.aspect, exp_b.aspect]))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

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
                )
            )

    return relations


# Single shared instance
analysis_service = AnalysisService()
