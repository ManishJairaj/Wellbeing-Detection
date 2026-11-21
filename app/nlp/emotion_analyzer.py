"""
Emotion Analysis Module — Wellbeing Detective NLP Pipeline

This module classifies emotional tone in journal entries using:
  1. DistilRoBERTa (j-hartmann/emotion-english-distilroberta-base) [Primary]
     Predicts: anger, disgust, fear, joy, neutral, sadness, surprise
  2. VADER + Aspect Lexicon [Fallback]
     Activated automatically when DistilRoBERTa is unavailable or fails.

═══════════════════════════════════════════════════════════════════════════════
 ASPECT-SPECIFIC SPAN EXTRACTION
═══════════════════════════════════════════════════════════════════════════════
A major research flaw is assigning a full compound sentence's emotion uniformly
to every aspect inside it. For example:
  "I felt exhausted throughout the morning, but after exercising I felt energetic."
  - Sentence-level classification might collapse to "joy" or "neutral".
  - Aspect-level classification:
      - Energy (exhausted)  → span: "I felt exhausted throughout the morning" → sadness/neutral
      - Physical/Energetic  → span: "after exercising I felt energetic"        → joy
This module extracts the aspect's governing clause or phrase span before running
the emotion pipeline.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Canonical DistilRoBERTa emotion labels
ORIGINAL_EMOTIONS: Tuple[str, ...] = (
    "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"
)

# Internal mapping for wellbeing categories
EMOTION_MAPPING: Dict[str, str] = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",           # High correlation with anxiety and academic worry
    "joy": "joy",             # High correlation with vitality, accomplishment
    "neutral": "neutral",     # Factual descriptions
    "sadness": "sadness",     # Low energy, depressive state, feeling down
    "surprise": "surprise",
}

# Lexicon for VADER fallback emotion categorization
FALLBACK_EMOTION_LEXICON: Dict[str, frozenset[str]] = {
    "fear": frozenset({
        "anxious", "anxiety", "worried", "worry", "panic", "panicked",
        "scared", "fear", "fearful", "nervous", "nervousness", "dread",
        "overwhelmed", "stress", "stressed", "tense", "tension", "uneasy",
    }),
    "sadness": frozenset({
        "sad", "sadness", "depressed", "depression", "miserable", "lonely",
        "exhausted", "drained", "hopeless", "unhappy", "crying", "down",
        "gloomy", "fatigued", "burnout", "tired",
    }),
    "anger": frozenset({
        "angry", "anger", "frustrated", "frustration", "irritated", "annoyed",
        "furious", "mad", "upset", "rage", "bitter", "resentful",
    }),
    "joy": frozenset({
        "happy", "joy", "glad", "excited", "energetic", "peaceful", "calm",
        "refreshed", "content", "grateful", "proud", "relieved", "wonderful",
    }),
    "disgust": frozenset({
        "disgusted", "gross", "sick", "nauseated", "revolted",
    }),
    "surprise": frozenset({
        "surprised", "shocked", "amazed", "astonished", "unexpected",
    }),
}

# Thresholds
CONFIDENCE_THRESHOLD = 0.35  # Scores below this are flagged as uncertain
AMBIGUITY_DELTA = 0.04       # If top-2 scores differ by less than this, mark uncertain


@dataclass
class EmotionResult:
    """Standardized emotion prediction output."""
    primary_emotion: str                   # Canonical emotion label or 'uncertain'
    original_label: Optional[str]          # Unmapped label from model
    confidence: float                      # Score between 0.0 and 1.0
    all_scores: Dict[str, float]           # Full distribution across all 7 emotions
    model_used: str                        # "distilroberta" or "vader_fallback"
    span_analyzed: str                     # The exact text span given to the model
    is_uncertain: bool = False             # True if confidence is low or ambiguous


class EmotionAnalyzer:
    """
    Emotion classifier supporting DistilRoBERTa with automated VADER fallback.
    Analyzes aspect-specific text spans to preserve clause distinctions.
    """

    def __init__(self) -> None:
        from app.nlp.model_registry import ModelRegistry
        self._registry = ModelRegistry
        self._vader_analyzer: Optional[Any] = None

    def _get_vader(self) -> Any:
        if self._vader_analyzer is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader_analyzer = SentimentIntensityAnalyzer()
        return self._vader_analyzer

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_text(
        self,
        text: str,
        aspect: Optional[str] = None,
        extracted_phrase: Optional[str] = None,
    ) -> EmotionResult:
        """
        Analyze emotion for a text segment.
        If an extracted_phrase or aspect is provided, resolve the aspect-specific
        clause span before scoring.
        """
        span = self.resolve_aspect_span(text, extracted_phrase)
        if not span or not span.strip():
            span = text.strip() or "neutral"

        # Check if neural model is available
        pipeline = self._registry.get_emotion_pipeline()

        if pipeline is not None and not self._registry.emotion_fallback_active:
            try:
                return self._analyze_with_transformer(span, pipeline)
            except Exception as e:
                logger.warning(
                    f"DistilRoBERTa inference failed for span '{span[:40]}...': {e}. "
                    "Falling back to VADER."
                )

        return self._analyze_with_vader(span, aspect)

    def analyze_experience(
        self,
        sentence_text: str,
        extracted_phrase: str,
        aspect: str,
    ) -> EmotionResult:
        """
        Convenience method to score an extracted experience within its sentence.
        """
        return self.analyze_text(
            text=sentence_text,
            aspect=aspect,
            extracted_phrase=extracted_phrase,
        )

    # ------------------------------------------------------------------
    # Aspect-Specific Span Resolution
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_aspect_span(sentence_text: str, phrase: Optional[str]) -> str:
        """
        Extract the specific clause or span surrounding the extracted phrase.
        Splits on contrast markers ('but', 'however', 'although', 'yet') and
        clause delimiters (';', ', but', ', however') so contrasting emotions
        within one compound sentence are analyzed independently.
        """
        if not phrase or not sentence_text:
            return sentence_text

        text_lower = sentence_text.lower()
        phrase_lower = phrase.lower().strip()

        # If phrase is not in text, return full text
        if phrase_lower not in text_lower:
            return sentence_text

        # Split sentence into candidate contrast clauses
        # Regex splits on coordinating conjunctions with contrast or semicolons
        clauses = re.split(r"(?<=[,;.\s])\b(?:but|however|although|though|yet|while|whereas)\b", sentence_text, flags=re.IGNORECASE)

        if len(clauses) > 1:
            for clause in clauses:
                clean_clause = clause.strip(" ,;.")
                if phrase_lower in clean_clause.lower():
                    # If clause is substantial (> 10 chars), return it
                    if len(clean_clause) >= 10:
                        return clean_clause

        # If no clause boundary isolated the phrase, but the phrase has >= 3 words,
        # return the phrase itself to keep focused analysis
        if len(phrase.split()) >= 3:
            return phrase

        return sentence_text

    # ------------------------------------------------------------------
    # DistilRoBERTa Inference
    # ------------------------------------------------------------------

    def _analyze_with_transformer(self, text: str, pipeline_fn: Any) -> EmotionResult:
        """Score text using DistilRoBERTa pipeline."""
        raw_output = pipeline_fn(text)
        # pipeline with top_k=None returns list of dicts: [{'label': 'joy', 'score': 0.95}, ...]
        if isinstance(raw_output, list) and len(raw_output) > 0:
            if isinstance(raw_output[0], list):
                scores_list = raw_output[0]
            else:
                scores_list = raw_output
        else:
            scores_list = []

        scores_dict: Dict[str, float] = {}
        for item in scores_list:
            lbl = item["label"].lower()
            scores_dict[lbl] = float(item["score"])

        # Ensure all 7 labels exist in dict
        for emo in ORIGINAL_EMOTIONS:
            scores_dict.setdefault(emo, 0.0)

        # Sort by score descending
        sorted_emotions = sorted(scores_dict.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_score = sorted_emotions[0]
        second_score = sorted_emotions[1][1] if len(sorted_emotions) > 1 else 0.0

        mapped_label = EMOTION_MAPPING.get(top_label, top_label)

        # Uncertainty evaluation
        is_uncertain = False
        if top_score < CONFIDENCE_THRESHOLD or (top_score - second_score < AMBIGUITY_DELTA):
            is_uncertain = True

        return EmotionResult(
            primary_emotion=mapped_label if not is_uncertain else "uncertain",
            original_label=top_label,
            confidence=round(top_score, 4),
            all_scores={k: round(v, 4) for k, v in scores_dict.items()},
            model_used="distilroberta",
            span_analyzed=text,
            is_uncertain=is_uncertain,
        )

    # ------------------------------------------------------------------
    # VADER + Lexicon Fallback
    # ------------------------------------------------------------------

    def _analyze_with_vader(self, text: str, aspect: Optional[str] = None) -> EmotionResult:
        """
        Rule-based sentiment and emotion classification using VADER + domain lexicon.
        """
        vader = self._get_vader()
        vs = vader.polarity_scores(text)
        compound = vs["compound"]
        pos = vs["pos"]
        neg = vs["neg"]
        neu = vs["neu"]

        text_lower = text.lower()
        tokens = set(re.findall(r"\b\w+\b", text_lower))

        # Check aspect and lexicon hints
        scores_dict: Dict[str, float] = {e: 0.05 for e in ORIGINAL_EMOTIONS}

        matched_emotion: Optional[str] = None
        for emo, keywords in FALLBACK_EMOTION_LEXICON.items():
            overlap = tokens & keywords
            if overlap:
                matched_emotion = emo
                scores_dict[emo] += 0.45 * len(overlap)

        if matched_emotion is None:
            if compound >= 0.25:
                matched_emotion = "joy"
                scores_dict["joy"] += 0.5 + compound * 0.3
            elif compound <= -0.25:
                if aspect in ("stress", "workload"):
                    matched_emotion = "fear"
                    scores_dict["fear"] += 0.5 + abs(compound) * 0.3
                else:
                    matched_emotion = "sadness"
                    scores_dict["sadness"] += 0.5 + abs(compound) * 0.3
            else:
                matched_emotion = "neutral"
                scores_dict["neutral"] += 0.6

        # Normalize scores to sum to 1.0
        total_score = sum(scores_dict.values())
        norm_scores = {k: round(v / total_score, 4) for k, v in scores_dict.items()}

        confidence = norm_scores[matched_emotion]
        is_uncertain = confidence < 0.30

        return EmotionResult(
            primary_emotion=matched_emotion if not is_uncertain else "uncertain",
            original_label=matched_emotion,
            confidence=round(confidence, 4),
            all_scores=norm_scores,
            model_used="vader_fallback",
            span_analyzed=text,
            is_uncertain=is_uncertain,
        )


# Global singleton instance
emotion_analyzer = EmotionAnalyzer()
