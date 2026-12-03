"""
LLM Extractor — Wellbeing Detective.

Coordinates:
  1. Sentence segmentation of the journal entry
  2. Single structured Gemini API call per entry
  3. Independent Python validation against original sentences
  4. Bounded retry if validation rejects all/critical outputs

Never invents fallback rule-based experiences if Gemini fails.
"""
from __future__ import annotations

import datetime
import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from app.nlp.llm_client import (
    GeminiClient,
    LLMMalformedResponseError,
    LLMValidationError,
    gemini_client as default_gemini_client,
)
from app.nlp.llm_prompts import SYSTEM_INSTRUCTION, build_user_prompt
from app.nlp.llm_schemas import JournalLLMAnalysis
from app.nlp.llm_validator import LLMOutputValidator, ValidationResult, llm_validator as default_validator

logger = logging.getLogger(__name__)


@dataclass
class ExtractionPipelineResult:
    """Validated extraction output along with sentence list and diagnostics."""
    sentences: List[str]
    analysis: JournalLLMAnalysis
    rejected_count: int = 0
    has_contrast: bool = False


class LLMExtractor:
    """
    High-level orchestrator for Gemini-based language understanding + Python validation.
    """

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        validator: Optional[LLMOutputValidator] = None,
    ) -> None:
        self._client = client or default_gemini_client
        self._validator = validator or default_validator

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """
        Split journal entry text into clean sentences.
        Uses spaCy if initialized in ModelRegistry, otherwise falls back to regex segmentation.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        try:
            from app.nlp.model_registry import ModelRegistry

            if ModelRegistry.spacy_nlp is not None:
                doc = ModelRegistry.spacy_nlp(cleaned)
                sents = [s.text.strip() for s in doc.sents if s.text.strip()]
                if sents:
                    return sents
        except Exception:
            pass

        # Regex fallback sentence splitter
        parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def detect_contrast(sentences: List[str]) -> bool:
        """Return True if any sentence contains a contrast marker."""
        pattern = re.compile(
            r"\b(but|however|although|though|yet|while|whereas|despite|nevertheless|nonetheless)\b",
            re.IGNORECASE,
        )
        return any(bool(pattern.search(s)) for s in sentences)

    def extract(
        self,
        entry_text: str,
        entry_date: Optional[datetime.date] = None,
        max_validation_retries: int = 1,
    ) -> ExtractionPipelineResult:
        """
        Extract and validate wellbeing experiences and explicit relations for a single entry.

        Raises LLMError subclasses if the API fails or output remains invalid after retries.
        """
        sentences = self.split_sentences(entry_text)
        if not sentences:
            return ExtractionPipelineResult(
                sentences=[],
                analysis=JournalLLMAnalysis(experiences=[], relations=[]),
                rejected_count=0,
                has_contrast=False,
            )

        user_prompt = build_user_prompt(sentences=sentences, entry_date=entry_date)
        has_contrast = self.detect_contrast(sentences)

        last_validation_result: Optional[ValidationResult] = None
        attempts = max(0, max_validation_retries) + 1

        for attempt in range(attempts):
            raw_analysis = self._client.analyze_journal(
                user_prompt=user_prompt,
                system_instruction=SYSTEM_INSTRUCTION,
            )
            validation_result = self._validator.validate(raw_analysis, sentences)
            last_validation_result = validation_result

            # If Gemini returned experiences and ALL were rejected, retry once
            if raw_analysis.experiences and not validation_result.analysis.experiences:
                if attempt < attempts - 1:
                    logger.warning(
                        f"All {len(raw_analysis.experiences)} LLM experiences failed validation; "
                        f"retrying extraction (attempt {attempt + 2}/{attempts})."
                    )
                    continue
                raise LLMValidationError(
                    "LLM output failed evidence grounding validation after retry."
                )

            return ExtractionPipelineResult(
                sentences=sentences,
                analysis=validation_result.analysis,
                rejected_count=len(validation_result.rejected),
                has_contrast=has_contrast,
            )

        # Should not reach here, but guard defensively
        if last_validation_result is not None:
            return ExtractionPipelineResult(
                sentences=sentences,
                analysis=last_validation_result.analysis,
                rejected_count=len(last_validation_result.rejected),
                has_contrast=has_contrast,
            )
        raise LLMMalformedResponseError("Extraction failed without a valid result.")


llm_extractor = LLMExtractor()
