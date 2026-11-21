"""
Temporal Analysis Module — Wellbeing Detective NLP Pipeline

Handles:
  1. Relative date resolution anchored to journal entry dates via dateparser.
  2. Preservation of unresolved temporal expressions (no date hallucination).
  3. Daily and weekly aspect aggregations.
  4. Recurrence pattern detection (e.g., day-of-week clustering).
  5. Longitudinal frequency trends across configurable time windows.
"""
from __future__ import annotations

import datetime
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import dateparser

logger = logging.getLogger(__name__)

# Non-anchorable vague temporal words that must remain unresolved
VAGUE_TEMPORAL_WORDS = frozenset({
    "always", "never", "sometimes", "often", "frequently", "rarely",
    "occasionally", "recently", "lately", "nowadays", "usually",
    "generally", "seldom", "constantly", "continually", "whenever",
})


@dataclass
class ResolvedDate:
    """Structure representing a parsed temporal expression."""
    time_expression: str
    resolved: bool
    anchor_date: Optional[datetime.date]
    day_of_week: Optional[str] = None     # Monday, Tuesday, ...


class TemporalAnalyzer:
    """
    Analyzes temporal references and computes time-series trends across entries.
    """

    # ------------------------------------------------------------------
    # 1. Relative Date Resolution
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_temporal_reference(
        time_expression: Optional[str],
        entry_date: datetime.date,
    ) -> ResolvedDate:
        """
        Resolve a relative temporal reference (e.g., 'yesterday', 'last night', 'two days ago')
        by anchoring it to the journal entry's date.

        If the expression is absent, vague, or cannot be resolved with certainty,
        resolved is set to False and anchor_date is None. Never invents dates.
        """
        if not time_expression or not time_expression.strip():
            return ResolvedDate(time_expression="", resolved=False, anchor_date=None)

        clean_expr = time_expression.strip().lower()

        # Check for vague expressions that should NOT be anchored to a specific calendar date
        tokens = set(re.findall(r"\b\w+\b", clean_expr))
        if tokens & VAGUE_TEMPORAL_WORDS:
            return ResolvedDate(time_expression=time_expression, resolved=False, anchor_date=None)

        # Handle specific common idioms directly for exact precision
        if clean_expr in ("today", "this morning", "this afternoon", "this evening", "tonight"):
            return ResolvedDate(
                time_expression=time_expression,
                resolved=True,
                anchor_date=entry_date,
                day_of_week=entry_date.strftime("%A"),
            )

        if clean_expr in ("yesterday", "last night"):
            resolved_day = entry_date - datetime.timedelta(days=1)
            return ResolvedDate(
                time_expression=time_expression,
                resolved=True,
                anchor_date=resolved_day,
                day_of_week=resolved_day.strftime("%A"),
            )

        # Parse with dateparser anchored to entry_date
        relative_base = datetime.datetime.combine(entry_date, datetime.time(12, 0))
        try:
            parsed_dt = dateparser.parse(
                clean_expr,
                settings={
                    "RELATIVE_BASE": relative_base,
                    "PREFER_DATES_FROM": "past",
                    "RETURN_AS_TIMEZONE_AWARE": False,
                },
            )

            if parsed_dt is not None:
                parsed_date = parsed_dt.date()
                # Relative expressions in journal entries typically refer to the past or today
                if parsed_date <= entry_date:
                    return ResolvedDate(
                        time_expression=time_expression,
                        resolved=True,
                        anchor_date=parsed_date,
                        day_of_week=parsed_date.strftime("%A"),
                    )

        except Exception as exc:
            logger.debug(f"Dateparser failed on '{clean_expr}': {exc}")

        return ResolvedDate(time_expression=time_expression, resolved=False, anchor_date=None)

    # ------------------------------------------------------------------
    # 2. Daily & Weekly Aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate_by_day(
        entries_with_aspects: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, int]]:
        """
        Aggregate aspect counts by calendar date (YYYY-MM-DD).
        """
        daily: Dict[str, Dict[str, int]] = {}

        for item in entries_with_aspects:
            date_str = str(item.get("date", ""))
            aspects = item.get("aspects", [])
            if not date_str:
                continue

            day_dict = daily.setdefault(date_str, {})
            for asp in aspects:
                day_dict[asp] = day_dict.get(asp, 0) + 1

        return daily

    @staticmethod
    def aggregate_by_week(
        entries_with_aspects: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, int]]:
        """
        Aggregate aspect counts by ISO calendar week (YYYY-Www).
        """
        weekly: Dict[str, Dict[str, int]] = {}

        for item in entries_with_aspects:
            dt_val = item.get("date")
            if isinstance(dt_val, str):
                try:
                    dt_val = datetime.date.fromisoformat(dt_val)
                except ValueError:
                    continue

            if not isinstance(dt_val, (datetime.date, datetime.datetime)):
                continue

            week_key = dt_val.strftime("%Y-W%U")
            aspects = item.get("aspects", [])

            week_dict = weekly.setdefault(week_key, {})
            for asp in aspects:
                week_dict[asp] = week_dict.get(asp, 0) + 1

        return weekly

    # ------------------------------------------------------------------
    # 3. Recurrence & Day-of-Week Patterns
    # ------------------------------------------------------------------

    @staticmethod
    def detect_weekday_recurrence(
        entries_with_aspects: List[Dict[str, Any]],
        min_occurrences: int = 3,
        concentration_threshold: float = 0.40,
    ) -> List[Dict[str, Any]]:
        """
        Detect aspects that cluster disproportionately on specific days of the week.
        E.g., high stress consistently on Sundays or Mondays.
        """
        weekday_aspect_counts: Dict[str, Dict[str, int]] = {}
        total_aspect_mentions: Dict[str, int] = {}

        for item in entries_with_aspects:
            dt_val = item.get("date")
            if isinstance(dt_val, str):
                try:
                    dt_val = datetime.date.fromisoformat(dt_val)
                except ValueError:
                    continue

            if not isinstance(dt_val, (datetime.date, datetime.datetime)):
                continue

            day_name = dt_val.strftime("%A")
            aspects = item.get("aspects", [])

            day_dict = weekday_aspect_counts.setdefault(day_name, {})
            for asp in aspects:
                day_dict[asp] = day_dict.get(asp, 0) + 1
                total_aspect_mentions[asp] = total_aspect_mentions.get(asp, 0) + 1

        recurrences = []
        for day_name, counts in weekday_aspect_counts.items():
            for asp, count in counts.items():
                total = total_aspect_mentions.get(asp, 0)
                if count >= min_occurrences and total >= 4:
                    ratio = count / total
                    if ratio >= concentration_threshold:
                        recurrences.append({
                            "aspect": asp,
                            "day_of_week": day_name,
                            "day_count": count,
                            "total_count": total,
                            "concentration": round(ratio, 4),
                        })

        recurrences.sort(key=lambda r: r["concentration"], reverse=True)
        return recurrences

    # ------------------------------------------------------------------
    # 4. Longitudinal Frequency Trends
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_trends(
        entries_with_aspects: List[Dict[str, Any]],
        min_total_mentions: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Calculate direction and rate of change (increasing/decreasing/stable)
        by splitting the time-ordered entry stream into first and second halves.
        """
        if len(entries_with_aspects) < 4:
            return []

        # Sort entries by date ascending
        sorted_entries = sorted(
            [e for e in entries_with_aspects if e.get("date")],
            key=lambda e: str(e["date"]),
        )

        midpoint = len(sorted_entries) // 2
        first_half = sorted_entries[:midpoint]
        second_half = sorted_entries[midpoint:]

        first_counts: Dict[str, int] = {}
        for e in first_half:
            for asp in e.get("aspects", []):
                first_counts[asp] = first_counts.get(asp, 0) + 1

        second_counts: Dict[str, int] = {}
        for e in second_half:
            for asp in e.get("aspects", []):
                second_counts[asp] = second_counts.get(asp, 0) + 1

        all_aspects = set(first_counts.keys()) | set(second_counts.keys())
        trends = []

        for asp in all_aspects:
            c1 = first_counts.get(asp, 0)
            c2 = second_counts.get(asp, 0)
            total = c1 + c2

            if total < min_total_mentions:
                continue

            delta = c2 - c1
            pct_change = (delta / max(c1, 1)) * 100

            if delta > 1 and pct_change >= 40:
                direction = "increasing"
            elif delta < -1 and pct_change <= -40:
                direction = "decreasing"
            else:
                direction = "stable"

            trends.append({
                "aspect": asp,
                "direction": direction,
                "first_half_count": c1,
                "second_half_count": c2,
                "percent_change": round(pct_change, 1),
                "total_mentions": total,
            })

        return trends


# Singleton instance
temporal_analyzer = TemporalAnalyzer()
