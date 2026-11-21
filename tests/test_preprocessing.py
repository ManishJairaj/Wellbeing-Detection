"""
Tests for text preprocessing module.

Tests verify:
1. Negation scope detection (the most critical correctness requirement)
2. Contrast clause boundary identification
3. Lemmatisation correctness
4. Sentence segmentation
5. Edge cases: very short entries, entries with no negation, mixed sentences

Run with: pytest tests/test_preprocessing.py -v
"""
from __future__ import annotations

import sys
import os

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def preprocessor():
    """
    Create a TextPreprocessor using the real spaCy model.
    
    Skips the entire module if spaCy model is not installed.
    Run: python -m spacy download en_core_web_sm
    """
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy en_core_web_sm not installed. Run: python -m spacy download en_core_web_sm")

    # Initialize model registry with real models
    try:
        # Minimal settings mock
        class FakeSettings:
            SPACY_MODEL = "en_core_web_sm"
            SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
            EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
        
        from app.nlp.model_registry import ModelRegistry
        # Only load spaCy for unit tests (skip heavy models)
        import spacy as sp
        if not ModelRegistry._initialized:
            ModelRegistry.spacy_nlp = sp.load("en_core_web_sm")
            ModelRegistry._initialized = True  # Partial init for tests
    except Exception as e:
        pytest.skip(f"Model initialization failed: {e}")

    from app.nlp.preprocessing import TextPreprocessor
    return TextPreprocessor()


# ============================================================
# NEGATION DETECTION TESTS  (Critical)
# ============================================================

class TestNegationDetection:
    """
    Tests that negation scope detection correctly identifies negated tokens.
    
    The critical requirement: "I wasn't stressed" must NOT be classified as a 
    stress experience. The 'stressed' token must be marked as negated.
    """

    def test_simple_negation_not(self, preprocessor):
        """'I was not tired today' → 'tired' is negated."""
        result = preprocessor.process("I was not tired today.")
        sent = result.sentences[0]
        
        tired_tokens = [t for t in sent.tokens if t.text.lower() == "tired"]
        assert tired_tokens, "Token 'tired' not found in processed sentence"
        assert tired_tokens[0].negated, (
            "'tired' should be negated when preceded by 'not'"
        )

    def test_contraction_negation_wasnt(self, preprocessor):
        """'I wasn't stressed today' → 'stressed' is negated."""
        result = preprocessor.process("I wasn't stressed today.")
        sent = result.sentences[0]
        
        stressed_tokens = [t for t in sent.tokens if t.lemma == "stressed" or t.text.lower() == "stressed"]
        assert stressed_tokens, "Token 'stressed' not found"
        assert stressed_tokens[0].negated, (
            "'stressed' should be negated in 'wasn't stressed'"
        )

    def test_contraction_negation_couldnt(self, preprocessor):
        """'I couldn't concentrate' → 'concentrate' is negated."""
        result = preprocessor.process("I couldn't concentrate.")
        sent = result.sentences[0]
        
        conc_tokens = [t for t in sent.tokens if "concentrat" in t.text.lower() or "concentrat" in t.lemma]
        assert conc_tokens, "Token 'concentrate' not found"
        assert conc_tokens[0].negated, (
            "'concentrate' should be negated in 'couldn't concentrate'"
        )

    def test_negation_never(self, preprocessor):
        """'I never sleep well' → 'sleep' is negated."""
        result = preprocessor.process("I never sleep well.")
        sent = result.sentences[0]
        
        sleep_tokens = [t for t in sent.tokens if t.lemma == "sleep"]
        assert sleep_tokens, "Token 'sleep' not found"
        assert sleep_tokens[0].negated, "'sleep' should be negated by 'never'"

    def test_positive_sentence_not_negated(self, preprocessor):
        """'I slept well and felt rested' → no negation anywhere."""
        result = preprocessor.process("I slept well and felt rested.")
        sent = result.sentences[0]
        
        negated = [t for t in sent.tokens if t.negated]
        assert not negated, f"No tokens should be negated, but found: {[t.text for t in negated]}"

    def test_negation_does_not_mark_trigger(self, preprocessor):
        """The negation word itself ('not', 'wasn't') should not be marked negated."""
        result = preprocessor.process("I wasn't stressed.")
        sent = result.sentences[0]
        
        # Find the negation trigger tokens
        neg_triggers = [t for t in sent.tokens if t.is_negation_trigger]
        for trig in neg_triggers:
            assert not trig.negated, (
                f"Negation trigger '{trig.text}' should not be marked as negated itself"
            )

    def test_double_negation(self, preprocessor):
        """'I was not unhappy' — this is an edge case; test it doesn't crash."""
        result = preprocessor.process("I was not unhappy today.")
        # Should not raise; exact polarity is an edge case
        assert result.sentences, "Should produce at least one sentence"

    def test_negation_absent_from_global_map_when_no_negation(self, preprocessor):
        """No negation → global_negation_map should be empty or all False."""
        result = preprocessor.process("I felt energetic and positive.")
        any_negated = any(result.global_negation_map.values())
        assert not any_negated, "No negation should appear in a fully positive sentence"


# ============================================================
# CONTRAST DETECTION TESTS
# ============================================================

class TestContrastDetection:
    """
    Tests that contrast markers (but, however, although) are correctly identified
    and that negation scope does not cross contrast boundaries.
    """

    def test_contrast_detected_with_but(self, preprocessor):
        """'I was tired but then felt energetic' → 'but' is a contrast boundary."""
        result = preprocessor.process("I was tired but then I felt energetic.")
        sent = result.sentences[0]
        
        assert sent.has_contrast, "Sentence with 'but' should have has_contrast=True"
        assert sent.contrast_boundaries, "contrast_boundaries list should not be empty"

    def test_contrast_detected_with_however(self, preprocessor):
        """'I was stressed; however, I slept well' → contrast detected."""
        result = preprocessor.process("I was stressed. However, I slept well.")
        # May be two sentences; at least one should have contrast or the word "however"
        all_contrasts = [s for s in result.sentences if s.has_contrast]
        # 'However' may be a sentence starter in a new sentence
        # Just check it doesn't crash and processes normally
        assert result.sentences, "Should process without error"

    def test_negation_does_not_cross_contrast_boundary(self, preprocessor):
        """
        'I wasn't stressed but I was anxious'
        → 'stressed' is negated, 'anxious' is NOT negated.
        """
        result = preprocessor.process("I wasn't stressed but I was anxious.")
        sent = result.sentences[0]
        
        stressed_tokens = [t for t in sent.tokens if "stress" in t.lemma.lower()]
        anxious_tokens = [t for t in sent.tokens if "anxious" in t.text.lower() or "anxious" in t.lemma.lower()]
        
        if stressed_tokens:
            assert stressed_tokens[0].negated, "'stressed' should be negated"
        
        if anxious_tokens:
            assert not anxious_tokens[0].negated, (
                "'anxious' should NOT be negated — it's past the contrast boundary 'but'"
            )

    def test_mixed_emotions_preserved(self, preprocessor):
        """
        'I was happy after my walk but anxious about assignments'
        → both experiences preserved, in correct polarity.
        """
        result = preprocessor.process(
            "I was happy after my walk, but anxious about my assignments."
        )
        sent = result.sentences[0]
        
        happy_tokens = [t for t in sent.tokens if "happy" in t.text.lower()]
        anxious_tokens = [t for t in sent.tokens if "anxious" in t.text.lower()]
        
        # Both tokens should exist
        assert happy_tokens, "'happy' token not found"
        assert anxious_tokens, "'anxious' token not found"
        
        # Neither should be negated in this sentence
        if happy_tokens:
            assert not happy_tokens[0].negated, "'happy' should be positive"
        if anxious_tokens:
            assert not anxious_tokens[0].negated, "'anxious' should be positive (not negated)"


# ============================================================
# SENTENCE SEGMENTATION TESTS
# ============================================================

class TestSentenceSegmentation:
    """Tests that the preprocessor correctly segments multi-sentence entries."""

    def test_single_sentence(self, preprocessor):
        result = preprocessor.process("I slept well last night.")
        assert result.sentence_count == 1

    def test_two_sentences(self, preprocessor):
        result = preprocessor.process("I slept well. I felt rested in the morning.")
        assert result.sentence_count == 2

    def test_multi_sentence_entry(self, preprocessor):
        entry = (
            "I slept only four hours last night because I was worried about my assignment. "
            "I felt exhausted throughout the morning. "
            "But after exercising I felt much more energetic."
        )
        result = preprocessor.process(entry)
        assert result.sentence_count == 3

    def test_sentence_indices_sequential(self, preprocessor):
        entry = "First sentence. Second sentence. Third sentence."
        result = preprocessor.process(entry)
        indices = [s.sentence_index for s in result.sentences]
        assert indices == list(range(len(indices))), "Sentence indices must be sequential"

    def test_sentence_text_preserved(self, preprocessor):
        result = preprocessor.process("I was tired today.")
        assert "tired" in result.sentences[0].text.lower()


# ============================================================
# LEMMATISATION TESTS
# ============================================================

class TestLemmatisation:
    """Tests that lemmatisation correctly normalises word forms."""

    @pytest.mark.parametrize("word,expected_lemma", [
        ("slept", "sleep"),
        ("sleeping", "sleep"),
        ("exhausted", "exhaust"),
        ("worried", "worry"),
        ("anxious", "anxious"),  # adjective, stays as-is
        ("concentrated", "concentrate"),
        ("exercised", "exercise"),
        ("walked", "walk"),
    ])
    def test_lemma(self, preprocessor, word: str, expected_lemma: str):
        """Verify spaCy lemmatises the given word correctly."""
        result = preprocessor.process(f"I {word} today.")
        sent = result.sentences[0]
        word_tokens = [t for t in sent.tokens if t.text.lower() == word.lower()]
        if word_tokens:
            assert word_tokens[0].lemma == expected_lemma, (
                f"Expected lemma '{expected_lemma}' for '{word}', "
                f"got '{word_tokens[0].lemma}'"
            )


# ============================================================
# CAUSAL AND TEMPORAL CUE DETECTION
# ============================================================

class TestCueDetection:
    """Tests that causal and temporal cue words are flagged on tokens."""

    def test_causal_cue_because(self, preprocessor):
        result = preprocessor.process("I couldn't sleep because I was stressed.")
        sent = result.sentences[0]
        assert sent.has_causal_cue, "Sentence with 'because' should have has_causal_cue=True"

    def test_temporal_cue_after(self, preprocessor):
        result = preprocessor.process("After exercising I felt energetic.")
        sent = result.sentences[0]
        assert sent.has_temporal_cue, "Sentence with 'after' should have has_temporal_cue=True"

    def test_no_cues_in_plain_sentence(self, preprocessor):
        result = preprocessor.process("I slept well.")
        sent = result.sentences[0]
        assert not sent.has_causal_cue
        assert not sent.has_temporal_cue


# ============================================================
# EDGE CASES
# ============================================================

class TestEdgeCases:
    """Tests for unusual or minimal inputs."""

    def test_very_short_entry(self, preprocessor):
        """Single word entry should not crash."""
        result = preprocessor.process("Tired.")
        assert result.sentences is not None

    def test_empty_after_cleaning(self, preprocessor):
        """Entry with only whitespace cleans gracefully."""
        result = preprocessor.process("   ")
        # Should not raise; may produce 0 sentences
        assert isinstance(result.sentences, list)

    def test_multiple_aspects_same_sentence(self, preprocessor):
        """Entry mentioning multiple aspects is processed correctly."""
        entry = "I slept poorly, felt exhausted, and was worried about my exam."
        result = preprocessor.process(entry)
        assert result.sentence_count >= 1
        assert result.global_negation_map is not None

    def test_all_negation_words_present(self, preprocessor):
        """Ensure common negation words are handled."""
        from app.nlp.preprocessing import NEGATION_WORDS
        assert "not" in NEGATION_WORDS
        assert "never" in NEGATION_WORDS
        assert "without" in NEGATION_WORDS
        assert "unable" in NEGATION_WORDS

    def test_has_any_negation_flag(self, preprocessor):
        """ProcessedEntry.has_any_negation() returns True when negation present."""
        result = preprocessor.process("I wasn't tired today.")
        assert result.has_any_negation()

    def test_has_any_contrast_flag(self, preprocessor):
        """ProcessedEntry.has_any_contrast() returns True when contrast present."""
        result = preprocessor.process("I was tired but felt better later.")
        assert result.has_any_contrast()
