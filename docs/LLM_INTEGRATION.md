# Gemini LLM Integration (`google-genai`)

## Overview
Wellbeing Detective uses the official `google-genai` Python SDK (`GeminiClient` in `app/nlp/llm_client.py`) with structured JSON output (`response_mime_type="application/json"` and `response_schema=JournalLLMAnalysis`).

## Request Strategy
- **One primary request per journal entry**: Extracts all aspects, polarity, negation, emotions, temporal references, quantities, and explicit relations in a single call.
- **Minimal data transmission**: Sends only the numbered sentences of the current entry and its `entry_date`. Never sends historical entries or user metadata.
- **Consent Gate**: `AnalysisService.run()` checks `PrivacyConsent` in SQLite before calling Gemini.

## Error Handling & Retries
- **Non-retryable errors** (fail fast): `LLMConfigError` (missing key), `LLMAuthError` (401/403), `LLMModelUnavailableError` (404).
- **Retryable errors** (bounded retries via `GEMINI_MAX_RETRIES`): `LLMRateLimitError` (429), `LLMTimeoutError`, `LLMServiceError` (5xx), `LLMMalformedResponseError`.
- **No fabricated fallbacks**: If Gemini fails, the journal entry is preserved and marked `processing_status="failed"` with a safe error message.
