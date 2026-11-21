"""
Timeline API — experience trends over time.

GET /api/timeline
  ?granularity=daily|weekly
  &start_date=YYYY-MM-DD  (optional)
  &end_date=YYYY-MM-DD    (optional)

Returns aggregated aspect counts and emotion counts per period.
All queries run against ExtractedExperience JOIN JournalEntry.
Handles empty DB gracefully.
"""
from __future__ import annotations

import datetime
import logging
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.experience import ExtractedExperience
from app.models.journal import JournalEntry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/timeline", tags=["timeline"])

ASPECTS = [
    "sleep", "stress", "energy", "concentration",
    "physical_activity", "mood", "workload", "food",
]

EMOTIONS = [
    "joy", "sadness", "fear", "anger",
    "disgust", "surprise", "neutral", "uncertain",
]


def _iso_week_start(d: datetime.date) -> str:
    """Return the Monday of the ISO week containing d, as YYYY-MM-DD."""
    monday = d - datetime.timedelta(days=d.weekday())
    return monday.isoformat()


@router.get("")
def get_timeline(
    granularity: str = Query("daily", pattern="^(daily|weekly)$"),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """
    Return aggregated experience / emotion counts grouped by period.

    Periods are calendar days (granularity=daily) or ISO-week Mondays
    (granularity=weekly).  Empty DB returns empty periods with zero totals.
    """
    # ----- parse optional date range -----
    parsed_start: Optional[datetime.date] = None
    parsed_end: Optional[datetime.date] = None
    try:
        if start_date:
            parsed_start = datetime.date.fromisoformat(start_date)
        if end_date:
            parsed_end = datetime.date.fromisoformat(end_date)
    except ValueError:
        pass  # ignore malformed dates

    # ----- query experiences with their entry dates -----
    stmt = (
        select(
            JournalEntry.entry_date,
            JournalEntry.id.label("entry_id"),
            ExtractedExperience.aspect,
            ExtractedExperience.emotion,
        )
        .join(ExtractedExperience, ExtractedExperience.entry_id == JournalEntry.id)
        .where(JournalEntry.processing_status == "processed")
    )
    if parsed_start:
        stmt = stmt.where(JournalEntry.entry_date >= parsed_start)
    if parsed_end:
        stmt = stmt.where(JournalEntry.entry_date <= parsed_end)

    rows = db.execute(stmt).all()

    if not rows:
        return {
            "periods": [],
            "aspect_totals": {a: 0 for a in ASPECTS},
            "emotion_totals": {e: 0 for e in EMOTIONS},
            "date_range_start": start_date,
            "date_range_end": end_date,
            "granularity": granularity,
            "total_experiences": 0,
        }

    # ----- aggregate by period -----
    # period_key → { "entries": set(entry_ids), "aspects": {}, "emotions": {} }
    period_map: dict[str, dict] = {}

    for row in rows:
        entry_date: datetime.date = row.entry_date
        if granularity == "weekly":
            period_key = _iso_week_start(entry_date)
        else:
            period_key = entry_date.isoformat()

        if period_key not in period_map:
            period_map[period_key] = {
                "date": period_key,
                "entries": set(),
                "aspects": {a: 0 for a in ASPECTS},
                "emotions": {e: 0 for e in EMOTIONS},
            }

        period = period_map[period_key]
        period["entries"].add(row.entry_id)

        asp = (row.aspect or "").lower()
        if asp in period["aspects"]:
            period["aspects"][asp] += 1

        emo = (row.emotion or "").lower()
        if emo in period["emotions"]:
            period["emotions"][emo] += 1

    # ----- build sorted period list -----
    periods = []
    for key in sorted(period_map.keys()):
        p = period_map[key]
        periods.append({
            "date": p["date"],
            "entry_count": len(p["entries"]),
            "aspects": p["aspects"],
            "emotions": p["emotions"],
        })

    # ----- compute totals -----
    aspect_totals = {a: sum(p["aspects"][a] for p in periods) for a in ASPECTS}
    emotion_totals = {e: sum(p["emotions"][e] for p in periods) for e in EMOTIONS}

    actual_dates = [datetime.date.fromisoformat(p["date"]) for p in periods]

    return {
        "periods": periods,
        "aspect_totals": aspect_totals,
        "emotion_totals": emotion_totals,
        "date_range_start": min(actual_dates).isoformat() if actual_dates else None,
        "date_range_end": max(actual_dates).isoformat() if actual_dates else None,
        "granularity": granularity,
        "total_experiences": sum(aspect_totals.values()),
    }
