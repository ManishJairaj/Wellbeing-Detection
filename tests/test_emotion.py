"""
Unit Tests for Aspect-Specific Emotion Interpretation & Uncertainty Rules.

Tests:
  - All 7 permitted emotion labels + 'uncertain'
  - Aspect-specific emotions in contrast clauses
  - Low-confidence / ambiguous emotion forced to 'uncertain'
  - Invalid emotion labels & out-of-range confidence rejected
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.nlp.llm_schemas import ExperienceOutput, JournalLLMAnalysis, PERMITTED_EMOTIONS
from app.nlp.llm_validator import LLMOutputValidator


def _make_exp(**kwargs) -> ExperienceOutput:
    defaults = dict(
        aspect="mood",
        extracted_phrase="felt happy",
        sentence_index=0,
        sentence_text="I felt happy about my progress but anxious about tomorrow's presentation.",
        polarity="positive",
        negated=False,
        emotion="joy",
        emotion_confidence=0.85,
        is_uncertain=False,
        evidence_text="felt happy",
    )
    defaults.update(kwargs)
    return ExperienceOutput(**defaults)


class TestEmotionValidation:
    def test_all_seven_emotions_plus_uncertain_supported(self):
        expected = {"anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise", "uncertain"}
        assert set(PERMITTED_EMOTIONS) == expected
        for emo in expected:
            exp = _make_exp(emotion=emo)
            assert exp.emotion == emo

    def test_invalid_emotion_rejected(self):
        with pytest.raises(ValidationError):
            _make_exp(emotion="euphoria")

    def test_invalid_confidence_rejected(self):
        with pytest.raises(ValidationError):
            _make_exp(emotion_confidence=1.5)
        with pytest.raises(ValidationError):
            _make_exp(emotion_confidence=-0.1)

    def test_aspect_specific_emotions_in_contrast(self):
        sent = "I felt happy about my progress but anxious about tomorrow's presentation."
        exps = [
            _make_exp(
                aspect="mood",
                extracted_phrase="felt happy about my progress",
                polarity="positive",
                emotion="joy",
                emotion_confidence=0.88,
                evidence_text="felt happy",
            ),
            _make_exp(
                aspect="stress",
                extracted_phrase="anxious about tomorrow's presentation",
                polarity="negative",
                emotion="fear",
                emotion_confidence=0.86,
                evidence_text="anxious",
            ),
        ]
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=exps), [sent])
        assert len(res.analysis.experiences) == 2
        assert res.analysis.experiences[0].emotion == "joy"
        assert res.analysis.experiences[1].emotion == "fear"

    def test_low_confidence_enforces_uncertain_emotion(self):
        sent = "My day was okay, I suppose."
        exp = _make_exp(
            aspect="mood",
            extracted_phrase="day was okay",
            polarity="neutral",
            emotion="joy",
            emotion_confidence=0.30,  # below threshold 0.45
            is_uncertain=False,
            sentence_text=sent,
            evidence_text="day was okay",
        )
        res = LLMOutputValidator(uncertainty_threshold=0.45).validate(
            JournalLLMAnalysis(experiences=[exp]), [sent]
        )
        assert len(res.analysis.experiences) == 1
        validated = res.analysis.experiences[0]
        assert validated.emotion == "uncertain"
        assert validated.is_uncertain is True

    def test_is_uncertain_flag_forces_uncertain_label(self):
        sent = "I felt weird after lunch."
        exp = _make_exp(
            aspect="food",
            extracted_phrase="after lunch",
            polarity="neutral",
            emotion="surprise",
            emotion_confidence=0.60,
            is_uncertain=True,
            sentence_text=sent,
            evidence_text="after lunch",
        )
        res = LLMOutputValidator().validate(JournalLLMAnalysis(experiences=[exp]), [sent])
        assert res.analysis.experiences[0].emotion == "uncertain"
        assert res.analysis.experiences[0].is_uncertain is True
