"""
Gemini API Client — Wellbeing Detective.

Uses the official Google Gen AI Python SDK (`google-genai`) with structured JSON
output (`response_mime_type="application/json"` + `response_schema=JournalLLMAnalysis`).

Handles:
  - Missing or placeholder API key
  - Authentication failures (401/403)
  - Rate limiting (429) with bounded retries
  - Timeouts and temporary provider failures (5xx) with bounded retries
  - Unavailable models (404)
  - Malformed JSON / schema mismatches

Never logs API keys or full personal journal text.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import ValidationError

from app.config import Settings, settings as default_settings
from app.nlp.llm_schemas import JournalLLMAnalysis

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------

class LLMError(Exception):
    """Base exception for Gemini LLM integration failures."""


class LLMConfigError(LLMError):
    """Raised when GEMINI_API_KEY is missing or invalidly configured."""


class LLMAuthError(LLMError):
    """Raised when Gemini rejects the configured API key (401/403)."""


class LLMRateLimitError(LLMError):
    """Raised when Gemini rate limits or quota are exceeded (429)."""


class LLMTimeoutError(LLMError):
    """Raised when the Gemini request times out."""


class LLMModelUnavailableError(LLMError):
    """Raised when the configured Gemini model is not found or unavailable (404)."""


class LLMServiceError(LLMError):
    """Raised on temporary Gemini provider/network failures (5xx, connection errors)."""


class LLMMalformedResponseError(LLMError):
    """Raised when Gemini returns empty or malformed JSON that fails schema parsing."""


class LLMValidationError(LLMError):
    """Raised when the Python validation layer rejects the LLM output."""


# ---------------------------------------------------------------------------
# Gemini Client
# ---------------------------------------------------------------------------

class GeminiClient:
    """Wrapper around `google.genai.Client` with structured output and bounded retries."""

    def __init__(self, app_settings: Optional[Settings] = None) -> None:
        self._settings = app_settings or default_settings
        self._client: Optional[genai.Client] = None
        self._configured_key: Optional[str] = None

    def _get_client(self) -> genai.Client:
        """Lazily construct or refresh the `genai.Client` without logging secrets."""
        if not self._settings.is_gemini_configured:
            raise LLMConfigError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in your .env file or environment."
            )

        api_key = (self._settings.GEMINI_API_KEY or "").strip()
        if self._client is None or self._configured_key != api_key:
            timeout_ms = max(1000, int(self._settings.GEMINI_TIMEOUT_SECONDS * 1000))
            self._client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )
            self._configured_key = api_key
        return self._client

    def analyze_journal(
        self,
        user_prompt: str,
        system_instruction: str,
        model_override: Optional[str] = None,
    ) -> JournalLLMAnalysis:
        """
        Send a single structured-output request to Gemini and parse into JournalLLMAnalysis.

        Applies bounded retries only for transient errors (rate limits, timeouts, 5xx, malformed JSON).
        """
        client = self._get_client()
        model_name = (model_override or self._settings.GEMINI_MODEL).strip()
        if not model_name:
            raise LLMConfigError("GEMINI_MODEL is empty. Configure a valid Gemini model identifier.")

        max_retries = max(0, int(self._settings.GEMINI_MAX_RETRIES))
        last_error: Optional[Exception] = None

        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=JournalLLMAnalysis,
            temperature=0.1,
        )

        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=config,
                )
                return self._parse_response(response)

            except (LLMConfigError, LLMAuthError, LLMModelUnavailableError):
                # Non-retryable configuration/auth/model errors
                raise

            except (LLMRateLimitError, LLMTimeoutError, LLMServiceError, LLMMalformedResponseError) as exc:
                last_error = exc
                if attempt < max_retries:
                    backoff = min(2.0 ** attempt, 4.0)
                    logger.warning(
                        f"Gemini transient error (attempt {attempt + 1}/{max_retries + 1}): "
                        f"{type(exc).__name__}. Retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    continue
                raise

            except genai_errors.APIError as exc:
                mapped = self._map_api_error(exc, model_name)
                last_error = mapped
                if isinstance(mapped, (LLMAuthError, LLMModelUnavailableError, LLMConfigError)):
                    raise mapped
                if attempt < max_retries:
                    backoff = min(2.0 ** attempt, 4.0)
                    logger.warning(
                        f"Gemini API error (attempt {attempt + 1}/{max_retries + 1}, code={getattr(exc, 'code', None)}). "
                        f"Retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    continue
                raise mapped from exc

            except TimeoutError as exc:
                mapped = LLMTimeoutError(
                    f"Gemini API request timed out after {self._settings.GEMINI_TIMEOUT_SECONDS}s."
                )
                last_error = mapped
                if attempt < max_retries:
                    time.sleep(min(2.0 ** attempt, 4.0))
                    continue
                raise mapped from exc

            except Exception as exc:
                err_name = type(exc).__name__.lower()
                if "timeout" in err_name or "timed out" in str(exc).lower():
                    mapped = LLMTimeoutError(f"Gemini API request timed out: {type(exc).__name__}")
                else:
                    mapped = LLMServiceError(f"Gemini provider communication failed: {type(exc).__name__}")
                last_error = mapped
                if attempt < max_retries:
                    time.sleep(min(2.0 ** attempt, 4.0))
                    continue
                raise mapped from exc

        if last_error:
            raise last_error
        raise LLMServiceError("Gemini request failed unexpectedly.")

    @staticmethod
    def _parse_response(response: Any) -> JournalLLMAnalysis:
        """Parse and Pydantic-validate the Gemini response."""
        raw_text = getattr(response, "text", None)
        if raw_text and isinstance(raw_text, str):
            try:
                return JournalLLMAnalysis.model_validate_json(raw_text)
            except (ValidationError, ValueError) as exc:
                raise LLMMalformedResponseError(
                    f"Gemini returned invalid structured JSON: {type(exc).__name__}"
                ) from exc

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            try:
                return JournalLLMAnalysis.model_validate(parsed)
            except ValidationError as exc:
                raise LLMMalformedResponseError(
                    f"Gemini parsed output failed schema validation: {type(exc).__name__}"
                ) from exc

        raise LLMMalformedResponseError("Gemini returned an empty response body.")

    @staticmethod
    def _map_api_error(exc: genai_errors.APIError, model_name: str) -> LLMError:
        """Map google-genai APIError status codes to typed LLMError subclasses."""
        code = getattr(exc, "code", None)
        msg = str(exc)
        lower_msg = msg.lower()

        if code in (401, 403) or "api key" in lower_msg or "permission" in lower_msg or "unauthenticated" in lower_msg:
            return LLMAuthError("Gemini API authentication failed. Verify your GEMINI_API_KEY.")
        if code == 404 or "not found" in lower_msg or "not_found" in lower_msg:
            return LLMModelUnavailableError(
                f"Configured Gemini model '{model_name}' is unavailable or not found."
            )
        if code == 429 or "quota" in lower_msg or "rate" in lower_msg or "resource_exhausted" in lower_msg:
            return LLMRateLimitError("Gemini API rate limit or quota exceeded. Please try again shortly.")
        if code in (408, 504) or "timeout" in lower_msg or "deadline" in lower_msg:
            return LLMTimeoutError("Gemini API request timed out.")
        return LLMServiceError(f"Gemini API error (status={code}): temporary service failure.")


# Shared default client instance
gemini_client = GeminiClient()
