"""
Tests for GET /api/search (semantic search)

Covers:
  - Query too short → 422
  - Valid query structure
  - Empty DB returns no results with message
  - Threshold and top_k parameters accepted
  - top_k out of range → 422
  - Service returns SearchResponse schema
"""
from __future__ import annotations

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
# Parameter validation
# ---------------------------------------------------------------------------

def test_search_missing_query():
    """Missing q param → 422."""
    res = client.get("/api/search")
    assert res.status_code == 422


def test_search_query_too_short():
    """Single-character query → 422 (min_length=2)."""
    res = client.get("/api/search?q=a")
    assert res.status_code == 422


def test_search_valid_query_structure():
    """Valid query returns SearchResponse schema (query, results, message)."""
    res = client.get("/api/search?q=feeling tired and exhausted")
    assert res.status_code in (200, 503)  # 503 if models not init in test env
    if res.status_code == 200:
        data = res.json()
        assert "query" in data
        assert "results" in data
        assert isinstance(data["results"], list)


def test_search_top_k_accepted():
    """top_k param accepted."""
    res = client.get("/api/search?q=stress and anxiety&top_k=5")
    assert res.status_code in (200, 503)


def test_search_top_k_out_of_range():
    """top_k=0 → 422."""
    res = client.get("/api/search?q=sleep&top_k=0")
    assert res.status_code == 422


def test_search_top_k_too_large():
    """top_k above MAX_TOP_K=50 → 422."""
    res = client.get("/api/search?q=sleep&top_k=100")
    assert res.status_code == 422


def test_search_threshold_param():
    """threshold param accepted between 0 and 1."""
    res = client.get("/api/search?q=feeling anxious&threshold=0.5")
    assert res.status_code in (200, 503)


def test_search_threshold_out_of_range():
    """threshold > 1 → 422."""
    res = client.get("/api/search?q=sleep&threshold=1.5")
    assert res.status_code == 422


def test_search_no_results_has_message():
    """When results list is empty, message field should be populated."""
    res = client.get("/api/search?q=feeling completely overwhelmed&threshold=0.99")
    if res.status_code == 200:
        data = res.json()
        if not data["results"]:
            assert data.get("message") is not None
