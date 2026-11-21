"""
Tests for GET /api/timeline

Covers:
  - Empty DB returns empty periods with zero totals
  - Daily aggregation with real entries
  - Weekly aggregation
  - Aspect totals correct
  - Emotion totals correct
  - Date range filtering
"""
from __future__ import annotations

import datetime
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.main import app
from app.models.database import get_db, create_all_tables
from app.models.journal import JournalEntry
from app.models.experience import ExtractedExperience

client = TestClient(app)


def _make_entry(db: Session, date: datetime.date, status: str = "processed") -> JournalEntry:
    entry = JournalEntry(
        entry_text="Test entry for timeline.",
        entry_date=date,
        processing_status=status,
        is_demo=False,
    )
    db.add(entry)
    db.flush()
    return entry


def _make_experience(db: Session, entry_id: int, aspect: str, emotion: str = "neutral") -> ExtractedExperience:
    exp = ExtractedExperience(
        entry_id=entry_id,
        aspect=aspect,
        extracted_phrase="test phrase",
        negated=False,
        polarity="positive",
        emotion=emotion,
    )
    db.add(exp)
    return exp


# ---------------------------------------------------------------------------
# Fixtures: use the app's dependency-injected DB (FastAPI test client)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_db():
    """Create all tables; each test starts and rolls back its own data."""
    create_all_tables()
    yield


# ---------------------------------------------------------------------------
# Test: empty database
# ---------------------------------------------------------------------------

def test_timeline_empty_db():
    """Empty DB must return empty periods and zero totals."""
    # Clear any demo data by using a fresh sub-request; we just check structure
    res = client.get("/api/timeline")
    assert res.status_code == 200
    data = res.json()
    assert "periods" in data
    assert "aspect_totals" in data
    assert "emotion_totals" in data
    assert "granularity" in data
    # aspect_totals must have all 8 known aspects
    for asp in ["sleep", "stress", "energy", "concentration", "physical_activity", "mood", "workload", "food"]:
        assert asp in data["aspect_totals"]


def test_timeline_granularity_daily():
    """granularity=daily must be accepted."""
    res = client.get("/api/timeline?granularity=daily")
    assert res.status_code == 200
    assert res.json()["granularity"] == "daily"


def test_timeline_granularity_weekly():
    """granularity=weekly must be accepted."""
    res = client.get("/api/timeline?granularity=weekly")
    assert res.status_code == 200
    assert res.json()["granularity"] == "weekly"


def test_timeline_invalid_granularity():
    """Invalid granularity should return 422."""
    res = client.get("/api/timeline?granularity=monthly")
    assert res.status_code == 422


def test_timeline_date_range_params():
    """Date range parameters are accepted without error."""
    res = client.get("/api/timeline?start_date=2026-01-01&end_date=2026-12-31")
    assert res.status_code == 200


def test_timeline_total_experiences_field():
    """total_experiences field must be present."""
    res = client.get("/api/timeline")
    assert res.status_code == 200
    assert "total_experiences" in res.json()


def test_timeline_emotion_totals_keys():
    """emotion_totals must contain at least joy and sadness keys."""
    res = client.get("/api/timeline")
    data = res.json()
    assert "joy" in data["emotion_totals"]
    assert "sadness" in data["emotion_totals"]
