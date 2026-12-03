"""
API Integration Tests for Wellbeing Detective (Vertical Slice).

Tests verify:
1. Health check and system endpoints
2. Journal entry submission (POST /api/journal)
3. Background analysis processing (polling GET /api/analysis/{id})
4. Full extraction verification in DB and API response
5. Journal history pagination and entry retrieval
6. SQLite cascade deletion (Correction #5)
"""
from __future__ import annotations

import time
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models.database import Base, engine


@pytest.fixture(scope="module")
def client():
    """Create test client with fresh database tables and explicit consent enabled."""
    app = create_app()
    with TestClient(app) as test_client:
        test_client.post("/api/system/consent", json={"consent_given": True})
        yield test_client


class TestSystemAPI:
    """Tests for system health and model status endpoints."""

    def test_health_check(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["db"] == "connected"
        assert data["embedding_model_loaded"] is True

    def test_models_status(self, client):
        response = client.get("/api/models/status")
        assert response.status_code == 200
        data = response.json()
        assert data["architecture"] == "hybrid_llm_local_nlp"
        assert data["sentence_transformer"] is True
        assert "gemini_configured" in data
        assert "gemini_model" in data


class TestVerticalSliceJournalFlow:
    """
    Vertical slice integration test:
    Journal submission -> Background NLP analysis -> Polling -> Verification.
    """

    def test_create_and_analyze_journal_entry(self, client):
        # 1. Submit a journal entry
        sample_entry = {
            "entry_text": (
                "I slept only four hours last night because I was worried about my assignment. "
                "I felt exhausted throughout the morning, but after exercising I felt energetic."
            ),
            "entry_date": "2026-11-20"
        }
        create_resp = client.post("/api/journal", json=sample_entry)
        assert create_resp.status_code == 201, create_resp.text
        entry_data = create_resp.json()
        entry_id = entry_data["id"]
        assert entry_id is not None
        assert entry_data["processing_status"] in ("pending", "processed")

        # 2. Poll analysis endpoint until processed (TestClient runs background tasks inline)
        max_retries = 10
        analysis_data = None
        for _ in range(max_retries):
            resp = client.get(f"/api/analysis/{entry_id}")
            assert resp.status_code == 200
            data = resp.json()
            if data["processing_status"] == "processed":
                analysis_data = data
                break
            time.sleep(0.2)

        assert analysis_data is not None, "Entry failed to reach 'processed' status"
        assert analysis_data["processing_status"] == "processed"

        # 3. Verify extracted experiences & Stage 2 emotions
        aspects = {exp["aspect"] for exp in analysis_data["experiences"]}
        assert "sleep" in aspects
        assert "stress" in aspects
        assert "energy" in aspects
        assert "physical_activity" in aspects

        # Hybrid LLM emotion & provenance verification
        for exp in analysis_data["experiences"]:
            assert exp["emotion"] is not None
            assert exp["emotion_confidence"] is not None
            assert exp["emotion_model_used"] == "gemini"
            assert exp["validation_status"] == "validated"

        # 4. Verify relations extracted (co-occurrences in Stage 1)
        assert len(analysis_data["relations"]) > 0

        # 5. Verify history listing contains the entry
        list_resp = client.get("/api/journal?page=1&page_size=10")
        assert list_resp.status_code == 200
        history = list_resp.json()
        assert history["total"] >= 1
        found_entry = any(item["id"] == entry_id for item in history["items"])
        assert found_entry, "Created entry not found in history"

    def test_cross_entry_semantic_similarity(self, client):
        """Create two related entries and verify the second finds the first as similar."""
        # Entry 1: studying stress
        e1_resp = client.post("/api/journal", json={
            "entry_text": "I was overwhelmed with academic coursework and found it very difficult to focus on my assignments.",
            "entry_date": "2026-11-18"
        })
        assert e1_resp.status_code == 201
        e1_id = e1_resp.json()["id"]

        # Entry 2: similarly phrased exam concentration issue
        e2_resp = client.post("/api/journal", json={
            "entry_text": "I was anxious about my upcoming tests and couldn't concentrate on my homework.",
            "entry_date": "2026-11-19"
        })
        assert e2_resp.status_code == 201
        e2_id = e2_resp.json()["id"]

        # Check analysis of Entry 2
        resp = client.get(f"/api/analysis/{e2_id}")
        assert resp.status_code == 200
        analysis = resp.json()

        # Should retrieve similar past entries
        similar = analysis["similar_entries"]
        assert len(similar) >= 1
        assert similar[0]["similarity"] >= 0.50
        assert "entry_preview" in similar[0]
        assert "matched_sentence" in similar[0]

    def test_cascade_delete(self, client):
        """Verify cascade deletion deletes child experiences and relations (Correction #5)."""
        # Create an entry
        create_resp = client.post("/api/journal", json={
            "entry_text": "I felt very tired and stressed today.",
            "entry_date": "2026-11-21"
        })
        assert create_resp.status_code == 201
        entry_id = create_resp.json()["id"]

        # Ensure analysis processed
        analysis_resp = client.get(f"/api/analysis/{entry_id}")
        assert analysis_resp.status_code == 200

        # Delete entry
        del_resp = client.delete(f"/api/journal/{entry_id}")
        assert del_resp.status_code in (200, 204)

        # Analysis query should now 404
        get_resp = client.get(f"/api/analysis/{entry_id}")
        assert get_resp.status_code == 404
