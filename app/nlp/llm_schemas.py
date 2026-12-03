"""
Pydantic v2 Schemas for Structured Gemini LLM Output — Wellbeing Detective.

Defines the strict structured output contract expected from the Gemini API
and validated by the Python validation layer before any database persistence.
"""
from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


PERMITTED_ASPECTS: tuple[str, ...] = (
    "sleep",
    "stress",
    "energy",
    "concentration",
    "physical_activity",
    "mood",
    "workload",
    "food",
)

PERMITTED_POLARITIES: tuple[str, ...] = (
    "positive",
    "negative",
    "neutral",
)

PERMITTED_EMOTIONS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
    "uncertain",
)

PERMITTED_RELATION_TYPES: tuple[str, ...] = (
    "explicit_causal",
    "explicit_temporal",
    "co_occurrence",
    "repeated_co_occurrence",
)

AspectType = Literal[
    "sleep",
    "stress",
    "energy",
    "concentration",
    "physical_activity",
    "mood",
    "workload",
    "food",
]

PolarityType = Literal["positive", "negative", "neutral"]

EmotionType = Literal[
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
    "uncertain",
]

LLMRelationType = Literal[
    "explicit_causal",
    "explicit_temporal",
    "co_occurrence",
]


class ExperienceOutput(BaseModel):
    """Structured wellbeing experience extracted from a single sentence."""

    aspect: AspectType = Field(
        ...,
        description="One of the 8 permitted wellbeing aspects.",
    )
    extracted_phrase: str = Field(
        ...,
        min_length=1,
        description="Descriptive phrase from the journal entry representing this experience.",
    )
    normalized_value: Optional[str] = Field(
        default=None,
        description="Concise normalized summary or value (e.g., '4 hours', 'high stress').",
    )
    sentence_index: int = Field(
        ...,
        ge=0,
        description="0-based index of the sentence containing this experience.",
    )
    sentence_text: str = Field(
        ...,
        min_length=1,
        description="Exact text of the sentence from which the experience was extracted.",
    )
    polarity: PolarityType = Field(
        ...,
        description="Wellbeing polarity of this experience: positive, negative, or neutral.",
    )
    negated: bool = Field(
        ...,
        description="True if linguistic negation was present in the clause.",
    )
    emotion: EmotionType = Field(
        ...,
        description="Aspect-specific emotion label or 'uncertain' when ambiguous.",
    )
    emotion_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model-estimated confidence in [0.0, 1.0]; not calibrated probability.",
    )
    is_uncertain: bool = Field(
        default=False,
        description="True if emotional evidence is ambiguous or confidence is low.",
    )
    emotion_reason: Optional[str] = Field(
        default=None,
        description="Brief evidence-based reason for the assigned emotion.",
    )
    context: Optional[str] = Field(
        default=None,
        description="Surrounding contextual phrase within the sentence.",
    )
    temporal_reference: Optional[str] = Field(
        default=None,
        description="Raw temporal expression if mentioned (e.g., 'last night', 'yesterday', 'sometimes').",
    )
    quantity: Optional[str] = Field(
        default=None,
        description="Numeric or measurable quantity if explicitly stated (e.g., 'four hours', '30 minutes').",
    )
    evidence_text: str = Field(
        ...,
        min_length=1,
        description="Exact span from the original journal sentence supporting this extraction.",
    )

    @field_validator("extracted_phrase", "sentence_text", "evidence_text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned


class RelationOutput(BaseModel):
    """Structured relationship between two wellbeing aspects in a sentence."""

    source_aspect: AspectType = Field(..., description="Source wellbeing aspect.")
    target_aspect: AspectType = Field(..., description="Target wellbeing aspect.")
    source_phrase: str = Field(..., min_length=1, description="Phrase for source aspect.")
    target_phrase: str = Field(..., min_length=1, description="Phrase for target aspect.")
    relation_type: LLMRelationType = Field(
        ...,
        description="explicit_causal, explicit_temporal, or co_occurrence.",
    )
    cue_word: Optional[str] = Field(
        default=None,
        description="Explicit causal or temporal cue word present in the sentence.",
    )
    sentence_index: int = Field(
        ...,
        ge=0,
        description="0-based index of the sentence containing this relation.",
    )
    sentence_text: str = Field(
        ...,
        min_length=1,
        description="Exact text of the sentence supporting this relation.",
    )
    evidence_text: str = Field(
        ...,
        min_length=1,
        description="Exact span from the sentence demonstrating the relationship and cue.",
    )

    @field_validator("source_phrase", "target_phrase", "sentence_text", "evidence_text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned


class JournalLLMAnalysis(BaseModel):
    """Top-level structured response returned by Gemini for a single journal entry."""

    experiences: List[ExperienceOutput] = Field(default_factory=list)
    relations: List[RelationOutput] = Field(default_factory=list)
