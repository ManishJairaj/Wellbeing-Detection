"""
Tests for Emotion Analyzer Module (Stage 2).

Tests verify:
1. All 7 original emotion labels (anger, disgust, fear, joy, neutral, sadness, surprise)
2. Emotion category mappings
3. DistilRoBERTa primary model predictions
4. VADER + aspect lexicon fallback behavior
5. Low-confidence / uncertainty preservation
6. Aspect-level clause span resolution (preventing emotion leakage across contrast boundaries)
"""
from __future__ import annotations

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.nlp.emotion_analyzer import (
    EmotionAnalyzer,
    EmotionResult,
    ORIGINAL_EMOTIONS,
    EMOTION_MAPPING,
)
from app.nlp.model_registry import ModelRegistry


@pytest.fixture(scope="module")
def analyzer():
    """Ensure ModelRegistry is initialized and return EmotionAnalyzer."""
    from app.config import settings
    ModelRegistry.initialize(settings)
    return EmotionAnalyzer()


class TestEmotionLabelsAndMappings:
    """Verify emotion labels and internal mappings conform to specification."""

    def test_all_seven_emotions_defined(self):
        expected = {"anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"}
        assert set(ORIGINAL_EMOTIONS) == expected

    def test_internal_mapping_coverage(self):
        for emo in ORIGINAL_EMOTIONS:
            assert emo in EMOTION_MAPPING
            assert isinstance(EMOTION_MAPPING[emo], str)


class TestDistilRoBERTaClassification:
    """Tests using the local DistilRoBERTa emotion classifier."""

    def test_joy_prediction(self, analyzer):
        res = analyzer.analyze_text("I had a fantastic, relaxing day and felt overjoyed!")
        assert isinstance(res, EmotionResult)
        assert res.primary_emotion == "joy"
        assert res.confidence >= 0.50
        assert res.model_used == "distilroberta"
        assert "joy" in res.all_scores

    def test_fear_anxiety_prediction(self, analyzer):
        res = analyzer.analyze_text("I was trembling and panicking about the exam tomorrow.")
        assert res.primary_emotion == "fear"
        assert res.confidence >= 0.40

    def test_sadness_exhaustion_prediction(self, analyzer):
        res = analyzer.analyze_text("I felt miserable, hopeless, and utterly drained of energy.")
        assert res.primary_emotion == "sadness"
        assert res.confidence >= 0.40

    def test_anger_prediction(self, analyzer):
        res = analyzer.analyze_text("I am furious and irritated with this unfair grading!")
        assert res.primary_emotion == "anger"
        assert res.confidence >= 0.40

    def test_surprise_prediction(self, analyzer):
        res = analyzer.analyze_text("I was completely stunned and astonished by the unexpected test results!")
        assert res.primary_emotion == "surprise"
        assert res.confidence >= 0.40

    def test_neutral_prediction(self, analyzer):
        res = analyzer.analyze_text("The library was open from 9am until 5pm.")
        assert res.primary_emotion in ("neutral", "surprise")
        assert res.confidence >= 0.30


class TestAspectLevelEmotionAssignment:
    """
    Critical research requirement:
    Emotions must be assigned to aspect-specific text spans,
    preventing one clause's emotion from contaminating contrasting clauses.
    """

    def test_contrast_clause_span_resolution(self):
        sentence = "I was exhausted and sad in the morning, but after exercising I felt joyful."
        span_sad = EmotionAnalyzer.resolve_aspect_span(sentence, "exhausted and sad")
        span_joy = EmotionAnalyzer.resolve_aspect_span(sentence, "felt joyful")

        assert "joyful" not in span_sad.lower()
        assert "exhausted" not in span_joy.lower()

    def test_aspect_specific_emotions_in_contrast_sentence(self, analyzer):
        sentence = (
            "I felt exhausted and depressed throughout the morning, "
            "but after exercising I felt cheerful and energetic."
        )

        # 1. Analyze first aspect (low energy / sad)
        res_sad = analyzer.analyze_experience(
            sentence_text=sentence,
            extracted_phrase="felt exhausted and depressed",
            aspect="energy",
        )
        assert res_sad.primary_emotion in ("sadness", "neutral")
        assert res_sad.primary_emotion != "joy"

        # 2. Analyze second aspect (exercise / positive energy)
        res_joy = analyzer.analyze_experience(
            sentence_text=sentence,
            extracted_phrase="felt cheerful and energetic",
            aspect="physical_activity",
        )
        assert res_joy.primary_emotion == "joy"
        assert res_joy.primary_emotion != "sadness"


class TestFallbackMechanism:
    """Verify automatic VADER + aspect lexicon fallback when transformer is unavailable."""

    def test_vader_fallback_execution(self, monkeypatch):
        # Temporarily mock pipeline as None to trigger fallback
        analyzer_fb = EmotionAnalyzer()
        monkeypatch.setattr(analyzer_fb._registry, "get_emotion_pipeline", lambda: None)

        res_pos = analyzer_fb.analyze_text("I went for a wonderful walk and felt delighted.")
        assert res_pos.model_used == "vader_fallback"
        assert res_pos.primary_emotion == "joy"

        res_neg = analyzer_fb.analyze_text("I was extremely worried and anxious about deadlines.", aspect="stress")
        assert res_neg.model_used == "vader_fallback"
        assert res_neg.primary_emotion == "fear"

    def test_low_confidence_uncertainty(self, analyzer):
        """Verify that when prediction confidence is insufficient, uncertainty is preserved."""
        # Simulated low-confidence output where top score is below threshold (0.35)
        mock_low_scores = [
            [
                {"label": "neutral", "score": 0.24},
                {"label": "joy", "score": 0.22},
                {"label": "sadness", "score": 0.18},
                {"label": "fear", "score": 0.14},
                {"label": "anger", "score": 0.10},
                {"label": "surprise", "score": 0.08},
                {"label": "disgust", "score": 0.04},
            ]
        ]
        res = analyzer._analyze_with_transformer("ambiguous text", lambda text: mock_low_scores)
        assert res.is_uncertain is True
        assert res.primary_emotion == "uncertain"
        assert res.confidence == 0.24
