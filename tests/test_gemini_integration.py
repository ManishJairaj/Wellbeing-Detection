"""
Unit & Optional Integration Tests for Gemini API Client & Hybrid Failure Handling.

Normal pytest runs use mocked Gemini responses and error simulations.
An optional live integration test is marked with @pytest.mark.integration and
skipped unless RUN_GEMINI_INTEGRATION=1 and GEMINI_API_KEY are set.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.config import Settings
from app.models.database import SessionLocal, create_all_tables
from app.models.journal import JournalEntry
from app.nlp.llm_client import (
    GeminiClient,
    LLMAuthError,
    LLMConfigError,
    LLMMalformedResponseError,
    LLMModelUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.nlp.llm_prompts import SYSTEM_INSTRUCTION, build_user_prompt
from app.services.analysis_service import AnalysisService
from app.services.consent_service import set_consent


class TestGeminiClientErrorHandling:
    def test_missing_api_key_raises_config_error(self):
        cfg = Settings(GEMINI_API_KEY=None)
        client = GeminiClient(app_settings=cfg)
        with pytest.raises(LLMConfigError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)

    def test_placeholder_api_key_raises_config_error(self):
        cfg = Settings(GEMINI_API_KEY="your_api_key")
        client = GeminiClient(app_settings=cfg)
        with pytest.raises(LLMConfigError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)

    def test_malformed_json_retries_and_raises(self, monkeypatch):
        cfg = Settings(GEMINI_API_KEY="fake-key-for-mock", GEMINI_MAX_RETRIES=1)
        client = GeminiClient(app_settings=cfg)
        calls = {"n": 0}

        class FakeModels:
            def generate_content(self, **kwargs):
                calls["n"] += 1
                return SimpleNamespace(text="{not valid json", parsed=None)

        monkeypatch.setattr(client, "_get_client", lambda: SimpleNamespace(models=FakeModels()))
        monkeypatch.setattr("app.nlp.llm_client.time.sleep", lambda _: None)

        with pytest.raises(LLMMalformedResponseError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)
        assert calls["n"] == 2  # initial + 1 retry

    def test_timeout_retries_and_raises(self, monkeypatch):
        cfg = Settings(GEMINI_API_KEY="fake-key-for-mock", GEMINI_MAX_RETRIES=1)
        client = GeminiClient(app_settings=cfg)
        calls = {"n": 0}

        class FakeModels:
            def generate_content(self, **kwargs):
                calls["n"] += 1
                raise TimeoutError("timed out")

        monkeypatch.setattr(client, "_get_client", lambda: SimpleNamespace(models=FakeModels()))
        monkeypatch.setattr("app.nlp.llm_client.time.sleep", lambda _: None)

        with pytest.raises(LLMTimeoutError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)
        assert calls["n"] == 2

    def test_rate_limit_retries_and_raises(self, monkeypatch):
        cfg = Settings(GEMINI_API_KEY="fake-key-for-mock", GEMINI_MAX_RETRIES=1)
        client = GeminiClient(app_settings=cfg)
        calls = {"n": 0}

        class FakeModels:
            def generate_content(self, **kwargs):
                calls["n"] += 1
                raise genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})

        monkeypatch.setattr(client, "_get_client", lambda: SimpleNamespace(models=FakeModels()))
        monkeypatch.setattr("app.nlp.llm_client.time.sleep", lambda _: None)

        with pytest.raises(LLMRateLimitError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)
        assert calls["n"] == 2

    def test_auth_error_does_not_retry(self, monkeypatch):
        cfg = Settings(GEMINI_API_KEY="fake-key-for-mock", GEMINI_MAX_RETRIES=2)
        client = GeminiClient(app_settings=cfg)
        calls = {"n": 0}

        class FakeModels:
            def generate_content(self, **kwargs):
                calls["n"] += 1
                raise genai_errors.APIError(401, {"error": {"message": "API key not valid"}})

        monkeypatch.setattr(client, "_get_client", lambda: SimpleNamespace(models=FakeModels()))

        with pytest.raises(LLMAuthError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)
        assert calls["n"] == 1

    def test_unavailable_model_does_not_retry(self, monkeypatch):
        cfg = Settings(GEMINI_API_KEY="fake-key-for-mock", GEMINI_MAX_RETRIES=2)
        client = GeminiClient(app_settings=cfg)

        class FakeModels:
            def generate_content(self, **kwargs):
                raise genai_errors.APIError(404, {"error": {"message": "Model not found"}})

        monkeypatch.setattr(client, "_get_client", lambda: SimpleNamespace(models=FakeModels()))

        with pytest.raises(LLMModelUnavailableError):
            client.analyze_journal("test", SYSTEM_INSTRUCTION)


class TestConsentAndFailurePreservation:
    def test_consent_denied_marks_failed_and_preserves_entry(self):
        create_all_tables()
        db = SessionLocal()
        try:
            set_consent(db, False)
            entry = JournalEntry(
                entry_text="I slept poorly last night and felt exhausted.",
                entry_date=__import__("datetime").date(2026, 12, 1),
                processing_status="pending",
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)

            AnalysisService().run(entry.id, db)
            db.refresh(entry)
            assert entry.processing_status == "failed"
            assert "consent" in (entry.processing_error or "").lower()
            assert entry.entry_text == "I slept poorly last night and felt exhausted."
        finally:
            set_consent(db, True)
            if "entry" in locals() and entry.id:
                db.delete(entry)
                db.commit()
            db.close()


@pytest.mark.integration
def test_live_gemini_integration_optional():
    """
    Optional live Gemini API test.
    Run manually with: RUN_GEMINI_INTEGRATION=1 GEMINI_API_KEY=... pytest -m integration
    """
    if os.environ.get("RUN_GEMINI_INTEGRATION") != "1" or not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("Live Gemini integration test disabled (set RUN_GEMINI_INTEGRATION=1 and GEMINI_API_KEY).")

    client = GeminiClient()
    prompt = build_user_prompt(["I slept only four hours last night because I was worried about deadlines."])
    result = client.analyze_journal(prompt, SYSTEM_INSTRUCTION)
    assert len(result.experiences) >= 1
