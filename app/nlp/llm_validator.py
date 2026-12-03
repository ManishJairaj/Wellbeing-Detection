"""
Python Validation Layer for Gemini LLM Outputs — Wellbeing Detective.

Independently verifies every structured experience and relationship returned by
Gemini against the original journal sentences before anything is persisted to SQLite.

Prevents:
  - Invented aspects, polarities, or emotions
  - Out-of-bounds sentence indices
  - Hallucinated phrases or evidence not grounded in the original entry
  - Uncalibrated confidence passed off without uncertainty handling
  - Co-occurrence mislabeled as explicit causation
  - Unsupported causal/temporal relations lacking textual cues
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from app.config import settings as default_settings
from app.nlp.llm_schemas import (
    ExperienceOutput,
    JournalLLMAnalysis,
    PERMITTED_ASPECTS,
    PERMITTED_EMOTIONS,
    PERMITTED_POLARITIES,
    RelationOutput,
)

logger = logging.getLogger(__name__)

CAUSAL_CUE_PATTERNS: Tuple[str, ...] = (
    "because of",
    "because",
    "due to",
    "owing to",
    "as a result of",
    "as a result",
    "therefore",
    "consequently",
    "thus",
    "hence",
    "caused",
    "causing",
    "led to",
    "leads to",
    "lead to",
    "since",
    "so",
    "made me",
    "left me",
)

TEMPORAL_CUE_PATTERNS: Tuple[str, ...] = (
    "afterwards",
    "after",
    "before",
    "following",
    "then",
    "once",
    "when",
    "subsequently",
    "prior to",
    "earlier",
    "later",
    "until",
)

CONTRAST_MARKERS: Tuple[str, ...] = (
    "but",
    "however",
    "although",
    "though",
    "yet",
    "while",
    "whereas",
    "despite",
    "nevertheless",
    "nonetheless",
)


@dataclass
class RejectedRecord:
    """Diagnostic record for a rejected experience or relation (no raw journal text)."""
    kind: str  # "experience" | "relation"
    reason: str
    sentence_index: Optional[int] = None


@dataclass
class ValidationResult:
    """Result of validating a JournalLLMAnalysis against the original sentences."""
    analysis: JournalLLMAnalysis
    rejected: List[RejectedRecord] = field(default_factory=list)

    @property
    def has_rejections(self) -> bool:
        return len(self.rejected) > 0


class LLMOutputValidator:
    """
    Validates structured LLM outputs against original journal sentences.
    """

    def __init__(self, uncertainty_threshold: Optional[float] = None) -> None:
        self.uncertainty_threshold = (
            uncertainty_threshold
            if uncertainty_threshold is not None
            else default_settings.EMOTION_UNCERTAINTY_THRESHOLD
        )

    def validate(
        self,
        raw_analysis: JournalLLMAnalysis,
        sentences: List[str],
    ) -> ValidationResult:
        """
        Validate all experiences and relations in `raw_analysis` against `sentences`.
        """
        valid_experiences: List[ExperienceOutput] = []
        rejected: List[RejectedRecord] = []

        for exp in raw_analysis.experiences:
            validated_exp, reason = self._validate_experience(exp, sentences)
            if validated_exp is not None:
                valid_experiences.append(validated_exp)
            else:
                rejected.append(
                    RejectedRecord(
                        kind="experience",
                        reason=reason or "Unknown validation error",
                        sentence_index=exp.sentence_index,
                    )
                )

        valid_aspects: Set[str] = {exp.aspect for exp in valid_experiences}
        valid_relations: List[RelationOutput] = []

        for rel in raw_analysis.relations:
            validated_rel, reason = self._validate_relation(rel, sentences, valid_aspects)
            if validated_rel is not None:
                valid_relations.append(validated_rel)
            else:
                rejected.append(
                    RejectedRecord(
                        kind="relation",
                        reason=reason or "Unknown validation error",
                        sentence_index=rel.sentence_index,
                    )
                )

        if rejected:
            logger.info(
                f"LLMOutputValidator rejected {len(rejected)} record(s): "
                + "; ".join(f"{r.kind}@sent[{r.sentence_index}]: {r.reason}" for r in rejected[:5])
            )

        return ValidationResult(
            analysis=JournalLLMAnalysis(
                experiences=valid_experiences,
                relations=valid_relations,
            ),
            rejected=rejected,
        )

    def _validate_experience(
        self,
        exp: ExperienceOutput,
        sentences: List[str],
    ) -> Tuple[Optional[ExperienceOutput], Optional[str]]:
        """Validate a single ExperienceOutput."""
        if exp.aspect not in PERMITTED_ASPECTS:
            return None, f"Unsupported aspect '{exp.aspect}'"

        if exp.polarity not in PERMITTED_POLARITIES:
            return None, f"Unsupported polarity '{exp.polarity}'"

        if exp.emotion not in PERMITTED_EMOTIONS:
            return None, f"Unsupported emotion '{exp.emotion}'"

        if exp.sentence_index < 0 or exp.sentence_index >= len(sentences):
            return None, f"sentence_index {exp.sentence_index} out of range (0..{len(sentences) - 1})"

        actual_sentence = sentences[exp.sentence_index]

        # Verify evidence_text or extracted_phrase is grounded in the original sentence
        if not self._is_grounded(exp.evidence_text, actual_sentence):
            if not self._is_grounded(exp.extracted_phrase, actual_sentence):
                return None, "Neither evidence_text nor extracted_phrase is grounded in sentence"

        # Verify temporal_reference is grounded if provided
        temporal_ref = exp.temporal_reference
        if temporal_ref and not self._is_grounded(temporal_ref, actual_sentence, min_overlap=0.5):
            temporal_ref = None

        # Verify quantity is grounded if provided
        quantity = exp.quantity
        if quantity and not self._is_grounded(quantity, actual_sentence, min_overlap=0.5):
            quantity = None

        # Enforce uncertainty rules
        emotion = exp.emotion
        is_uncertain = exp.is_uncertain
        confidence = exp.emotion_confidence

        if confidence is not None:
            if not (0.0 <= confidence <= 1.0):
                return None, f"Invalid emotion_confidence {confidence}"
            if confidence < self.uncertainty_threshold:
                emotion = "uncertain"
                is_uncertain = True

        if emotion == "uncertain":
            is_uncertain = True
        elif is_uncertain:
            emotion = "uncertain"

        return (
            ExperienceOutput(
                aspect=exp.aspect,
                extracted_phrase=exp.extracted_phrase,
                normalized_value=exp.normalized_value,
                sentence_index=exp.sentence_index,
                sentence_text=actual_sentence,
                polarity=exp.polarity,
                negated=exp.negated,
                emotion=emotion,
                emotion_confidence=confidence,
                is_uncertain=is_uncertain,
                emotion_reason=exp.emotion_reason,
                context=exp.context,
                temporal_reference=temporal_ref,
                quantity=quantity,
                evidence_text=exp.evidence_text,
            ),
            None,
        )

    def _validate_relation(
        self,
        rel: RelationOutput,
        sentences: List[str],
        valid_aspects: Set[str],
    ) -> Tuple[Optional[RelationOutput], Optional[str]]:
        """Validate a single RelationOutput."""
        if rel.source_aspect not in PERMITTED_ASPECTS or rel.target_aspect not in PERMITTED_ASPECTS:
            return None, "Unsupported source or target aspect"

        if rel.source_aspect == rel.target_aspect:
            return None, "Self-referential relation rejected"

        if valid_aspects and (rel.source_aspect not in valid_aspects or rel.target_aspect not in valid_aspects):
            return None, "Relation references an aspect without a validated experience"

        if rel.sentence_index < 0 or rel.sentence_index >= len(sentences):
            return None, f"sentence_index {rel.sentence_index} out of range"

        actual_sentence = sentences[rel.sentence_index]

        if not self._is_grounded(rel.evidence_text, actual_sentence):
            if not (
                self._is_grounded(rel.source_phrase, actual_sentence)
                and self._is_grounded(rel.target_phrase, actual_sentence)
            ):
                return None, "Relation phrases/evidence not grounded in sentence"

        # Explicit causal and temporal relations MUST have a valid textual cue in the sentence
        if rel.relation_type == "explicit_causal":
            cue = self._find_valid_cue(rel.cue_word, actual_sentence, CAUSAL_CUE_PATTERNS)
            if not cue:
                return None, "explicit_causal relation lacks a valid causal cue in sentence"
            if self._crosses_contrast_without_cue_span(
                rel.source_phrase, rel.target_phrase, cue, actual_sentence
            ):
                return None, "explicit_causal relation improperly crosses contrast boundary"
            validated_cue = cue

        elif rel.relation_type == "explicit_temporal":
            cue = self._find_valid_cue(rel.cue_word, actual_sentence, TEMPORAL_CUE_PATTERNS)
            if not cue:
                return None, "explicit_temporal relation lacks a valid temporal cue in sentence"
            validated_cue = cue

        else:
            validated_cue = rel.cue_word

        return (
            RelationOutput(
                source_aspect=rel.source_aspect,
                target_aspect=rel.target_aspect,
                source_phrase=rel.source_phrase,
                target_phrase=rel.target_phrase,
                relation_type=rel.relation_type,
                cue_word=validated_cue,
                sentence_index=rel.sentence_index,
                sentence_text=actual_sentence,
                evidence_text=rel.evidence_text,
            ),
            None,
        )

    @staticmethod
    def _normalize_tokens(text: str) -> List[str]:
        return re.findall(r"[a-z0-9']+", text.lower())

    @classmethod
    def _is_grounded(
        cls,
        candidate: Optional[str],
        sentence: str,
        min_overlap: float = 0.60,
    ) -> bool:
        """
        Verify that `candidate` is grounded in `sentence`.
        Uses exact substring match first, then conservative token-overlap ratio.
        """
        if not candidate or not sentence:
            return False

        cand_clean = re.sub(r"\s+", " ", candidate.strip().lower())
        sent_clean = re.sub(r"\s+", " ", sentence.strip().lower())

        if cand_clean in sent_clean:
            return True

        cand_tokens = cls._normalize_tokens(cand_clean)
        sent_tokens = set(cls._normalize_tokens(sent_clean))
        if not cand_tokens or not sent_tokens:
            return False

        matched = sum(1 for tok in cand_tokens if tok in sent_tokens)
        overlap = matched / len(cand_tokens)
        return overlap >= min_overlap

    @staticmethod
    def _find_valid_cue(
        proposed_cue: Optional[str],
        sentence: str,
        allowed_cues: Tuple[str, ...],
    ) -> Optional[str]:
        """Verify that an explicit cue word from `allowed_cues` actually appears in `sentence`."""
        sent_lower = sentence.lower()

        if proposed_cue:
            prop_lower = proposed_cue.strip().lower()
            for cue in allowed_cues:
                if cue == prop_lower or cue in prop_lower:
                    if re.search(rf"\b{re.escape(cue)}\b", sent_lower):
                        return cue

        # Check if any allowed cue is present in the sentence if proposed_cue was slightly phrased differently
        if proposed_cue:
            for cue in allowed_cues:
                if re.search(rf"\b{re.escape(cue)}\b", sent_lower):
                    return cue

        return None

    @staticmethod
    def _crosses_contrast_without_cue_span(
        source_phrase: str,
        target_phrase: str,
        cue: str,
        sentence: str,
    ) -> bool:
        """
        Prevent linking clauses across a contrast marker (e.g. 'but', 'however')
        when the causal cue does not actually connect those two clauses.
        """
        sent_lower = sentence.lower()
        contrast_pos = -1
        for marker in CONTRAST_MARKERS:
            match = re.search(rf"\b{re.escape(marker)}\b", sent_lower)
            if match:
                contrast_pos = match.start()
                break

        if contrast_pos == -1:
            return False

        src_pos = sent_lower.find(source_phrase.lower()[:20])
        tgt_pos = sent_lower.find(target_phrase.lower()[:20])
        cue_match = re.search(rf"\b{re.escape(cue)}\b", sent_lower)

        if src_pos == -1 or tgt_pos == -1 or not cue_match:
            return False

        # If source and target are on opposite sides of the contrast marker,
        # reject if the causal cue is not even between them.
        opposite_sides = (src_pos < contrast_pos < tgt_pos) or (tgt_pos < contrast_pos < src_pos)
        if not opposite_sides:
            return False

        cue_pos = cue_match.start()
        between = (min(src_pos, tgt_pos) < cue_pos < max(src_pos, tgt_pos))
        return not between


llm_validator = LLMOutputValidator()
