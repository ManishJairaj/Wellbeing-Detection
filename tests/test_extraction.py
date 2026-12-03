"""
Unit Tests for LLM-Based Experience Extraction + Python Validation Layer.

Tests:
  - Eight permitted aspect extraction
  - Missing aspects not invented
  - Multiple aspects in one sentence
  - Negation & double negation
  - Contrast clauses
  - Quantity extraction
  - Evidence grounding verification & unsupported experience rejection
  - Out-of-bounds sentence index rejection
"""
from __future__ import annotations

import datetime
import pytest
from pydantic import ValidationError

from app.nlp.llm_client import LLMValidationError
from app.nlp.llm_extractor import LLMExtractor
from app.nlp.llm_schemas import ExperienceOutput, JournalLLMAnalysis, PERMITTED_ASPECTS
from app.nlp.llm_validator import LLMOutputValidator


def _make_exp(**kwargs) -> ExperienceOutput:
    defaults = dict(
        aspect="sleep",
        extracted_phrase="slept only four hours",
        normalized_value="4 hours",
        sentence_index=0,
        sentence_text="I slept only four hours last night.",
        polarity="negative",
        negated=False,
        emotion="sadness",
        emotion_confidence=0.82,
        is_uncertain=False,
        temporal_reference="last night",
        quantity="four hours",
        evidence_text="slept only four hours",
    )
    defaults.update(kwargs)
    return ExperienceOutput(**defaults)


class TestExperienceSchemaAndAspects:
    def test_all_eight_aspects_permitted(self):
        assert len(PERMITTED_ASPECTS) == 8
        for asp in ("sleep", "stress", "energy", "concentration", "physical_activity", "mood", "workload", "food"):
            assert asp in PERMITTED_ASPECTS

    def test_unsupported_aspect_rejected_by_pydantic(self):
        with pytest.raises(ValidationError):
            _make_exp(aspect="finances")

    def test_unsupported_polarity_rejected_by_pydantic(self):
        with pytest.raises(ValidationError):
            _make_exp(polarity="mixed")


class TestExperienceValidator:
    def test_valid_eight_aspect_extraction(self):
        sentences = [
            "I slept only four hours and felt exhausted.",
            "I had a heavy workload, wasn't stressed, and couldn't focus.",
            "I went for a 30-minute run, ate two meals, and felt happy.",
        ]
        exps = [
            _make_exp(aspect="sleep", extracted_phrase="slept only four hours", quantity="four hours",
                      sentence_index=0, sentence_text=sentences[0], evidence_text="slept only four hours"),
            _make_exp(aspect="energy", extracted_phrase="felt exhausted", quantity=None,
                      sentence_index=0, sentence_text=sentences[0], evidence_text="felt exhausted"),
            _make_exp(aspect="workload", extracted_phrase="heavy workload", quantity=None,
                      sentence_index=1, sentence_text=sentences[1], evidence_text="heavy workload"),
            _make_exp(aspect="stress", extracted_phrase="wasn't stressed", polarity="positive", negated=True,
                      emotion="neutral", quantity=None, sentence_index=1, sentence_text=sentences[1], evidence_text="wasn't stressed"),
            _make_exp(aspect="concentration", extracted_phrase="couldn't focus", negated=True,
                      quantity=None, sentence_index=1, sentence_text=sentences[1], evidence_text="couldn't focus"),
            _make_exp(aspect="physical_activity", extracted_phrase="30-minute run", polarity="positive",
                      emotion="joy", quantity="30-minute", sentence_index=2, sentence_text=sentences[2], evidence_text="30-minute run"),
            _make_exp(aspect="food", extracted_phrase="ate two meals", polarity="neutral",
                      emotion="neutral", quantity="two meals", sentence_index=2, sentence_text=sentences[2], evidence_text="ate two meals"),
            _make_exp(aspect="mood", extracted_phrase="felt happy", polarity="positive",
                      emotion="joy", quantity=None, sentence_index=2, sentence_text=sentences[2], evidence_text="felt happy"),
        ]
        validator = LLMOutputValidator()
        res = validator.validate(JournalLLMAnalysis(experiences=exps), sentences)
        assert len(res.analysis.experiences) == 8
        assert {e.aspect for e in res.analysis.experiences} == set(PERMITTED_ASPECTS)

    def test_negation_and_double_negation_preserved(self):
        sentences = ["I wasn't stressed, and I am not unhappy."]
        exps = [
            _make_exp(
                aspect="stress",
                extracted_phrase="wasn't stressed",
                polarity="positive",
                negated=True,
                emotion="neutral",
                sentence_index=0,
                sentence_text=sentences[0],
                evidence_text="wasn't stressed",
            ),
            _make_exp(
                aspect="mood",
                extracted_phrase="not unhappy",
                polarity="positive",
                negated=True,
                emotion="joy",
                sentence_index=0,
                sentence_text=sentences[0],
                evidence_text="not unhappy",
            ),
        ]
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps), sentences)
        assert len(res.analysis.experiences) == 2
        assert res.analysis.experiences[0].polarity == "positive"
        assert res.analysis.experiences[0].negated is True
        assert res.analysis.experiences[1].polarity == "positive"
        assert res.analysis.experiences[1].negated is True

    def test_contrast_clauses_independent(self):
        sentences = ["I wasn't stressed, but I felt anxious."]
        exps = [
            _make_exp(
                aspect="stress",
                extracted_phrase="wasn't stressed",
                polarity="positive",
                negated=True,
                emotion="neutral",
                sentence_index=0,
                sentence_text=sentences[0],
                evidence_text="wasn't stressed",
            ),
            _make_exp(
                aspect="mood",
                extracted_phrase="felt anxious",
                polarity="negative",
                negated=False,
                emotion="fear",
                sentence_index=0,
                sentence_text=sentences[0],
                evidence_text="felt anxious",
            ),
        ]
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps), sentences)
        assert len(res.analysis.experiences) == 2
        assert res.analysis.experiences[0].negated is True
        assert res.analysis.experiences[1].negated is False

    def test_ungrounded_hallucinated_experience_rejected(self):
        sentences = ["I went for a walk in the park."]
        hallucinated = _make_exp(
            aspect="sleep",
            extracted_phrase="slept ten hours straight",
            sentence_index=0,
            sentence_text=sentences[0],
            evidence_text="slept ten hours straight",
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=[hallucinated]), sentences)
        assert len(res.analysis.experiences) == 0
        assert res.has_rejections

    def test_out_of_bounds_sentence_index_rejected(self):
        sentences = ["I slept well."]
        bad_idx = _make_exp(
            aspect="sleep",
            extracted_phrase="slept well",
            sentence_index=5,
            sentence_text=sentences[0],
            evidence_text="slept well",
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=[bad_idx]), sentences)
        assert len(res.analysis.experiences) == 0
        assert res.has_rejections

    def test_extractor_retries_once_on_total_validation_failure(self):
        class FakeClient:
            def __init__(self):
                self.calls = 0

            def analyze_journal(self, user_prompt, system_instruction, model_override=None):
                self.calls += 1
                if self.calls == 1:
                    return JournalLLMAnalysis(experiences=[
                        _make_exp(
                            aspect="sleep",
                            extracted_phrase="hallucinated phrase",
                            sentence_index=0,
                            sentence_text="I walked in the park.",
                            evidence_text="hallucinated phrase",
                        )
                    ])
                return JournalLLMAnalysis(experiences=[
                    _make_exp(
                        aspect="physical_activity",
                        extracted_phrase="walked in the park",
                        polarity="positive",
                        emotion="joy",
                        sentence_index=0,
                        sentence_text="I walked in the park.",
                        evidence_text="walked in the park",
                    )
                ])

        client = FakeClient()
        extractor = LLMExtractor(client=client, validator=LLMOutputValidator())
        result = extractor.extract("I walked in the park.", datetime.date(2026, 12, 1))
        assert client.calls == 2
        assert len(result.analysis.experiences) == 1
        assert result.analysis.experiences[0].aspect == "physical_activity"

    def test_extractor_raises_when_retry_also_fails_validation(self):
        class AlwaysBadClient:
            def analyze_journal(self, user_prompt, system_instruction, model_override=None):
                return JournalLLMAnalysis(experiences=[
                    _make_exp(
                        aspect="sleep",
                        extracted_phrase="completely fabricated text",
                        sentence_index=0,
                        sentence_text="I walked in the park.",
                        evidence_text="completely fabricated text",
                    )
                ])

        extractor = LLMExtractor(client=AlwaysBadClient(), validator=LLMOutputValidator())
        with pytest.raises(LLMValidationError):
            extractor.extract("I walked in the park.", datetime.date(2026, 12, 1), max_validation_retries=1)
