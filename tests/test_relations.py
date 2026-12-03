"""
Unit Tests for Relation Extraction Validation & Co-occurrence Separation.

Tests:
  - Explicit causal relations with genuine causal cues
  - Explicit temporal relations with genuine temporal cues
  - Rejection of explicit_causal lacking causal cues (co-occurrence != causation)
  - Rejection of causal relations improperly crossing contrast boundaries
  - Intra-entry co-occurrence building without causal mislabeling
"""
from __future__ import annotations

from app.nlp.llm_schemas import ExperienceOutput, JournalLLMAnalysis, RelationOutput
from app.nlp.llm_validator import LLMOutputValidator
from app.services.analysis_service import _build_co_occurrence_relations


def _exp(aspect: str, phrase: str, sent: str) -> ExperienceOutput:
    return ExperienceOutput(
        aspect=aspect,
        extracted_phrase=phrase,
        sentence_index=0,
        sentence_text=sent,
        polarity="negative",
        negated=False,
        emotion="neutral",
        emotion_confidence=0.8,
        is_uncertain=False,
        evidence_text=phrase,
    )


class TestRelationValidation:
    def test_explicit_causal_with_valid_cue_accepted(self):
        sent = "I couldn't sleep because of my workload."
        exps = [
            _exp("workload", "my workload", sent),
            _exp("sleep", "couldn't sleep", sent),
        ]
        rel = RelationOutput(
            source_aspect="workload",
            target_aspect="sleep",
            source_phrase="my workload",
            target_phrase="couldn't sleep",
            relation_type="explicit_causal",
            cue_word="because of",
            sentence_index=0,
            sentence_text=sent,
            evidence_text="couldn't sleep because of my workload",
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps, relations=[rel]), [sent])
        assert len(res.analysis.relations) == 1
        assert res.analysis.relations[0].relation_type == "explicit_causal"
        assert res.analysis.relations[0].cue_word == "because of"

    def test_explicit_temporal_with_valid_cue_accepted(self):
        sent = "After exercising I felt energetic."
        exps = [
            _exp("physical_activity", "exercising", sent),
            _exp("energy", "felt energetic", sent),
        ]
        rel = RelationOutput(
            source_aspect="physical_activity",
            target_aspect="energy",
            source_phrase="exercising",
            target_phrase="felt energetic",
            relation_type="explicit_temporal",
            cue_word="after",
            sentence_index=0,
            sentence_text=sent,
            evidence_text="After exercising I felt energetic",
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps, relations=[rel]), [sent])
        assert len(res.analysis.relations) == 1
        assert res.analysis.relations[0].relation_type == "explicit_temporal"

    def test_missing_causal_cue_rejected(self):
        sent = "I had poor sleep and high workload."
        exps = [
            _exp("sleep", "poor sleep", sent),
            _exp("workload", "high workload", sent),
        ]
        unsupported_causal = RelationOutput(
            source_aspect="workload",
            target_aspect="sleep",
            source_phrase="high workload",
            target_phrase="poor sleep",
            relation_type="explicit_causal",
            cue_word="because",
            sentence_index=0,
            sentence_text=sent,
            evidence_text="poor sleep and high workload",
        )
        res = LLMOutputValidator().validate(
            JournalLLMAnalysis(experiences=exps, relations=[unsupported_causal]), [sent]
        )
        assert len(res.analysis.relations) == 0
        assert res.has_rejections

    def test_cross_contrast_causal_without_connecting_cue_rejected(self):
        sent = "I wasn't stressed, but I felt exhausted because I skipped lunch."
        exps = [
            _exp("stress", "wasn't stressed", sent),
            _exp("energy", "felt exhausted", sent),
        ]
        bad_rel = RelationOutput(
            source_aspect="stress",
            target_aspect="energy",
            source_phrase="wasn't stressed",
            target_phrase="felt exhausted",
            relation_type="explicit_causal",
            cue_word="because",
            sentence_index=0,
            sentence_text=sent,
            evidence_text=sent,
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps, relations=[bad_rel]), [sent])
        assert len(res.analysis.relations) == 0
        assert res.has_rejections

    def test_co_occurrence_builder_never_labels_causation(self):
        sent = "I had poor sleep and high workload."
        exps = [
            _exp("sleep", "poor sleep", sent),
            _exp("workload", "high workload", sent),
        ]
        rels = _build_co_occurrence_relations(exps, entry_id=1)
        assert len(rels) == 1
        assert rels[0].relation_type == "co_occurrence"
        assert rels[0].cue_word is None
