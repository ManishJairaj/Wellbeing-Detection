"""
Tests for Temporal Analysis — Stage 3

Validates:
1. Relative date resolution anchored to journal entry date (yesterday, last night, today).
2. Preservation of unresolved vague temporal expressions (sometimes, rarely, often).
3. Day-of-week and longitudinal aggregation.
4. Recurrence pattern detection (e.g., weekend vs weekday mentions).
5. Trend detection over split temporal windows (increasing, decreasing, stable).
"""
from __future__ import annotations

import datetime
import pytest

from app.nlp.temporal_analyzer import TemporalAnalyzer, temporal_analyzer


class TestRelativeDateResolution:
    def test_resolve_today(self):
        entry_date = datetime.date(2024, 10, 15)
        res = temporal_analyzer.resolve_temporal_reference("today", entry_date)
        assert res.resolved is True
        assert res.anchor_date == entry_date

    def test_resolve_yesterday(self):
        entry_date = datetime.date(2024, 10, 15)
        res = temporal_analyzer.resolve_temporal_reference("yesterday", entry_date)
        assert res.resolved is True
        assert res.anchor_date == datetime.date(2024, 10, 14)

    def test_resolve_last_night(self):
        entry_date = datetime.date(2024, 10, 15)
        res = temporal_analyzer.resolve_temporal_reference("last night", entry_date)
        assert res.resolved is True
        assert res.anchor_date == datetime.date(2024, 10, 14)

    def test_preserve_vague_expressions_unresolved(self):
        entry_date = datetime.date(2024, 10, 15)
        vague_cases = ["sometimes", "rarely", "often", "frequently", "always", "never"]
        for expr in vague_cases:
            res = temporal_analyzer.resolve_temporal_reference(expr, entry_date)
            assert res.resolved is False
            assert res.anchor_date is None
            assert res.time_expression == expr

    def test_empty_or_none_expression(self):
        entry_date = datetime.date(2024, 10, 15)
        assert temporal_analyzer.resolve_temporal_reference("", entry_date).resolved is False
        assert temporal_analyzer.resolve_temporal_reference(None, entry_date).resolved is False


class TestTemporalAggregationAndRecurrence:
    def test_aggregate_by_day(self):
        entries = [
            {"date": datetime.date(2024, 10, 7), "aspects": ["stress", "workload"]},
            {"date": datetime.date(2024, 10, 7), "aspects": ["sleep"]},
            {"date": datetime.date(2024, 10, 9), "aspects": ["energy"]},
        ]

        daily_counts = temporal_analyzer.aggregate_by_day(entries)
        assert daily_counts["2024-10-07"]["stress"] == 1
        assert daily_counts["2024-10-07"]["sleep"] == 1
        assert daily_counts["2024-10-09"]["energy"] == 1

    def test_detect_day_of_week_recurrence(self):
        # Stress on 3 distinct Mondays out of 5 total stress mentions
        entries = [
            {"date": datetime.date(2024, 10, 7), "aspects": ["stress"]},   # Monday
            {"date": datetime.date(2024, 10, 14), "aspects": ["stress"]},  # Monday
            {"date": datetime.date(2024, 10, 21), "aspects": ["stress"]},  # Monday
            {"date": datetime.date(2024, 10, 8), "aspects": ["stress"]},   # Tuesday
            {"date": datetime.date(2024, 10, 9), "aspects": ["stress"]},   # Wednesday
        ]

        recurrences = temporal_analyzer.detect_weekday_recurrence(entries, min_occurrences=3, concentration_threshold=0.40)
        assert len(recurrences) >= 1
        stress_mon = next((r for r in recurrences if r["aspect"] == "stress" and r["day_of_week"] == "Monday"), None)
        assert stress_mon is not None
        assert stress_mon["day_count"] == 3


class TestLongitudinalTrendDetection:
    def test_increasing_trend(self):
        # Stress mentioned 1 time in first half, 4 times in second half
        entries = [
            {"date": datetime.date(2024, 10, 1), "aspects": ["stress"]},
            {"date": datetime.date(2024, 10, 2), "aspects": ["sleep"]},
            {"date": datetime.date(2024, 10, 3), "aspects": ["mood"]},
            {"date": datetime.date(2024, 10, 4), "aspects": ["stress"]},
            {"date": datetime.date(2024, 10, 5), "aspects": ["stress"]},
            {"date": datetime.date(2024, 10, 6), "aspects": ["stress"]},
            {"date": datetime.date(2024, 10, 7), "aspects": ["stress"]},
        ]

        trends = temporal_analyzer.calculate_trends(entries, min_total_mentions=4)
        stress_trend = next((t for t in trends if t["aspect"] == "stress"), None)
        assert stress_trend is not None
        assert stress_trend["direction"] == "increasing"

    def test_decreasing_trend(self):
        # Energy mentioned 4 times in first half, 0 in second half
        entries = [
            {"date": datetime.date(2024, 10, 1), "aspects": ["energy"]},
            {"date": datetime.date(2024, 10, 2), "aspects": ["energy"]},
            {"date": datetime.date(2024, 10, 3), "aspects": ["energy"]},
            {"date": datetime.date(2024, 10, 4), "aspects": ["energy"]},
            {"date": datetime.date(2024, 10, 5), "aspects": ["sleep"]},
            {"date": datetime.date(2024, 10, 6), "aspects": ["sleep"]},
            {"date": datetime.date(2024, 10, 7), "aspects": ["sleep"]},
            {"date": datetime.date(2024, 10, 8), "aspects": ["sleep"]},
        ]

        trends = temporal_analyzer.calculate_trends(entries, min_total_mentions=4)
        energy_trend = next((t for t in trends if t["aspect"] == "energy"), None)
        assert energy_trend is not None
        assert energy_trend["direction"] == "decreasing"
