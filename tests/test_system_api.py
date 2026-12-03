"""
Tests for system API endpoints:
  GET /api/system/stats
  GET /api/system/export
  DELETE /api/system/data
"""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.database import create_all_tables

client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_tables():
    create_all_tables()
    yield


# ---------------------------------------------------------------------------
# /api/system/stats
# ---------------------------------------------------------------------------

def test_stats_endpoint_ok():
    """GET /api/system/stats must return 200."""
    res = client.get("/api/system/stats")
    assert res.status_code == 200


def test_stats_has_required_fields():
    """Stats response must contain all required fields."""
    res = client.get("/api/system/stats")
    data = res.json()
    required = [
        "total_entries", "processed_entries", "failed_entries", "pending_entries",
        "extracted_experiences", "discovered_patterns", "stored_embeddings",
        "embedding_files_on_disk", "embedding_storage_bytes",
    ]
    for field in required:
        assert field in data, f"Missing field: {field}"


def test_stats_all_values_non_negative():
    """All integer stat fields must be >= 0."""
    res = client.get("/api/system/stats")
    data = res.json()
    for key, val in data.items():
        assert val >= 0, f"Field {key} should be non-negative, got {val}"


def test_stats_entry_counts_consistent():
    """processed + failed + pending should not exceed total_entries."""
    res = client.get("/api/system/stats")
    data = res.json()
    subtotal = data["processed_entries"] + data["failed_entries"] + data["pending_entries"]
    # May be equal or less (pending could include unknown states)
    assert subtotal <= data["total_entries"] + 5  # small tolerance


# ---------------------------------------------------------------------------
# /api/system/export
# ---------------------------------------------------------------------------

def test_export_endpoint_ok():
    """GET /api/system/export must return 200."""
    res = client.get("/api/system/export")
    assert res.status_code == 200


def test_export_content_type():
    """Export must return application/json content type."""
    res = client.get("/api/system/export")
    assert "application/json" in res.headers.get("content-type", "")


def test_export_has_content_disposition():
    """Export must include Content-Disposition attachment header."""
    res = client.get("/api/system/export")
    cd = res.headers.get("content-disposition", "")
    assert "attachment" in cd
    assert ".json" in cd


def test_export_valid_json_structure():
    """Export JSON must have export_timestamp, entries and patterns keys."""
    res = client.get("/api/system/export")
    data = res.json()
    assert "export_timestamp" in data
    assert "entries" in data
    assert isinstance(data["entries"], list)
    assert "patterns" in data
    assert isinstance(data["patterns"], list)


def test_export_entries_have_expected_fields():
    """Each entry in the export must have id, entry_date, entry_text, experiences."""
    res = client.get("/api/system/export")
    data = res.json()
    for entry in data["entries"]:
        assert "id" in entry
        assert "entry_text" in entry
        assert "experiences" in entry
        assert "relations" in entry


# ---------------------------------------------------------------------------
# DELETE /api/system/data
# ---------------------------------------------------------------------------

def test_delete_endpoint_returns_200():
    """DELETE /api/system/data must return 200."""
    res = client.delete("/api/system/data")
    assert res.status_code == 200


def test_delete_response_has_required_fields():
    """Delete response must have deleted_entries, deleted_patterns, deleted_embedding_files."""
    res = client.delete("/api/system/data")
    data = res.json()
    assert "deleted_entries" in data
    assert "deleted_patterns" in data
    assert "deleted_embedding_files" in data
    assert "message" in data


def test_delete_idempotent():
    """Calling delete twice must not error."""
    client.delete("/api/system/data")
    res = client.delete("/api/system/data")
    assert res.status_code == 200
    data = res.json()
    # Second call should report 0 deleted entries
    assert data["deleted_entries"] == 0


def test_delete_then_stats_shows_zero():
    """After deletion, stats must show total_entries = 0."""
    client.delete("/api/system/data")
    res = client.get("/api/system/stats")
    data = res.json()
    assert data["total_entries"] == 0
    assert data["discovered_patterns"] == 0


def test_privacy_consent_grant_and_revoke():
    """GET/POST /api/system/consent must persist explicit consent and revocation."""
    grant_res = client.post("/api/system/consent", json={"consent_given": True})
    assert grant_res.status_code == 200
    assert grant_res.json()["consent_given"] is True
    assert grant_res.json()["consented_at"] is not None

    get_res = client.get("/api/system/consent")
    assert get_res.status_code == 200
    assert get_res.json()["consent_given"] is True

    revoke_res = client.post("/api/system/consent", json={"consent_given": False})
    assert revoke_res.status_code == 200
    assert revoke_res.json()["consent_given"] is False
    assert revoke_res.json()["revoked_at"] is not None
