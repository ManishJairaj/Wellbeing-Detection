"""
Integration Tests for Discoveries API Endpoints — Stage 3

Validates:
1. GET /api/discoveries returns honest empty list and warning when < 10 entries exist.
2. POST /api/journal/seed-demo seeds longitudinal demo entries and processes them.
3. GET /api/discoveries returns mined patterns when >= 10 entries exist.
4. POST /api/discoveries/refresh forces re-mining and updates DB.
5. GET /api/discoveries/{id} returns 404 for missing pattern, or full detail with supporting entries.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.database import SessionLocal
from app.models.journal import JournalEntry
from app.models.pattern import DiscoveredPattern


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


class TestDiscoveriesAPI:
    def test_get_discoveries_insufficient_data(self, client):
        # Clear entries to test clean insufficient data state
        db = SessionLocal()
        try:
            for p in db.query(DiscoveredPattern).all():
                db.delete(p)
            for e in db.query(JournalEntry).all():
                db.delete(e)
            db.commit()
        finally:
            db.close()

        resp = client.get("/api/discoveries")
        assert resp.status_code == 200
        data = resp.json()

        assert data["total"] == 0
        assert data["patterns"] == []
        assert data["entries_analyzed"] == 0
        assert data["message"] is not None
        assert "Insufficient data" in data["message"]

    def test_seed_demo_data_and_verify_discoveries(self, client):
        # 0. Grant explicit consent for Gemini API processing
        consent_resp = client.post("/api/system/consent", json={"consent_given": True})
        assert consent_resp.status_code == 200
        assert consent_resp.json()["consent_given"] is True

        # 1. Trigger seeding
        seed_resp = client.post("/api/journal/seed-demo")
        assert seed_resp.status_code == 200
        seed_data = seed_resp.json()
        assert seed_data["count"] >= 10

        # 2. Query discoveries
        disc_resp = client.get("/api/discoveries")
        assert disc_resp.status_code == 200
        disc_data = disc_resp.json()

        assert disc_data["entries_analyzed"] >= 10
        assert disc_data["total"] > 0
        assert len(disc_data["patterns"]) > 0
        assert disc_data["message"] is None

        # Verify pattern schema integrity
        first_pat = disc_data["patterns"][0]
        assert "id" in first_pat
        assert "pattern_type" in first_pat
        assert "title" in first_pat
        assert "explanation" in first_pat
        assert "limitations" in first_pat
        assert first_pat["evidence_count"] >= 2

    def test_refresh_discoveries(self, client):
        refresh_resp = client.post("/api/discoveries/refresh")
        assert refresh_resp.status_code == 200
        data = refresh_resp.json()

        assert data["entries_analyzed"] >= 10
        assert data["total"] > 0
        assert len(data["patterns"]) > 0

    def test_get_single_discovery_detail(self, client):
        # First get list of patterns
        disc_resp = client.get("/api/discoveries")
        patterns = disc_resp.json()["patterns"]
        assert len(patterns) > 0
        pat_id = patterns[0]["id"]

        # Fetch detail
        detail_resp = client.get(f"/api/discoveries/{pat_id}")
        assert detail_resp.status_code == 200
        detail_data = detail_resp.json()

        assert detail_data["id"] == pat_id
        assert "supporting_entries" in detail_data
        assert len(detail_data["supporting_entries"]) > 0

        # Check evidence ground-truth
        entry_item = detail_data["supporting_entries"][0]
        assert "entry_id" in entry_item
        assert "entry_date" in entry_item
        assert "entry_text" in entry_item
        assert "matched_aspects" in entry_item
        assert "matched_sentences" in entry_item

    def test_get_invalid_discovery_id_returns_404(self, client):
        resp = client.get("/api/discoveries/999999")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()
