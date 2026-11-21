"""
Pattern Explainer Module — Wellbeing Detective NLP Pipeline

Generates transparent, academically grounded explanations for discovered patterns
using deterministic templates. Ensures statistical associations are never
misrepresented as medical advice or proven causal truths.
"""
from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional


class PatternExplainer:
    """
    Produces structured, human-readable explanations and academic limitations
    for discovered patterns.
    """

    @staticmethod
    def explain_co_occurrence(
        aspect_a: str,
        aspect_b: str,
        joint_count: int,
        total_entries: int,
        support: float,
        confidence: float,
        lift: float,
        date_start: Optional[datetime.date] = None,
        date_end: Optional[datetime.date] = None,
    ) -> Dict[str, str]:
        """Generate structured explanation for an aspect co-occurrence pattern."""
        a_name = aspect_a.replace("_", " ")
        b_name = aspect_b.replace("_", " ")
        pct = round(support * 100, 1)
        conf_pct = round(confidence * 100, 1)

        title = f"Frequent Co-occurrence: {a_name.capitalize()} & {b_name.capitalize()}"

        time_frame = ""
        if date_start and date_end:
            time_frame = f" between {date_start.strftime('%d %b %Y')} and {date_end.strftime('%d %b %Y')}"

        narrative = (
            f"Over {total_entries} analyzed journal entries{time_frame}, your descriptions of {a_name} "
            f"and {b_name} frequently appeared together across {joint_count} separate entries. "
            f"When you mentioned {a_name}, {b_name} was also described {conf_pct}% of the time "
            f"(Support: {pct}%, Lift: {lift})."
        )

        limitations = (
            "Statistical association only. Co-occurrence indicates that these two topics are frequently "
            "discussed in the same timeframe, but does NOT establish a direct biological or causal relationship. "
            "External factors (such as academic deadlines or schedule changes) may independently influence both."
        )

        return {
            "title": title,
            "explanation": narrative,
            "limitations": limitations,
        }

    @staticmethod
    def explain_explicit_relation(
        source_aspect: str,
        target_aspect: str,
        relation_type: str,
        evidence_count: int,
        sample_phrase: Optional[str] = None,
    ) -> Dict[str, str]:
        """Generate explanation for repeated explicit causal or temporal relations."""
        src = source_aspect.replace("_", " ")
        tgt = target_aspect.replace("_", " ")
        is_causal = relation_type == "explicit_causal"

        link_phrase = "directly influenced or contributed to" if is_causal else "temporally preceded"
        title = f"Repeated {'Causal' if is_causal else 'Temporal'} Link: {src.capitalize()} → {tgt.capitalize()}"

        narrative = (
            f"In {evidence_count} separate journal entries, your wording explicitly linked {src} as having "
            f"{link_phrase} {tgt}."
        )
        if sample_phrase:
            narrative += f" For example: \"{sample_phrase}\"."

        limitations = (
            "Derived from your subjective reflections and natural language statements. While explicitly noted "
            "in your writing, personal perceptions of causation may be influenced by recall bias and mood at the time of writing."
        )

        return {
            "title": title,
            "explanation": narrative,
            "limitations": limitations,
        }

    @staticmethod
    def explain_semantic_cluster(
        theme_summary: str,
        cluster_count: int,
        aspects: List[str],
    ) -> Dict[str, str]:
        """Generate explanation for a recurring semantic theme."""
        aspect_list = ", ".join(a.replace("_", " ") for a in aspects) if aspects else "wellbeing"
        title = f"Recurring Experience Theme: {theme_summary[:50]}..."

        narrative = (
            f"NLP semantic analysis identified {cluster_count} entries expressing closely matching "
            f"underlying experiences regarding {aspect_list}, even though different sentence structures and wording were used."
        )

        limitations = (
            "Semantic similarity is computed via dense 384-dimensional sentence embeddings (all-MiniLM-L6-v2). "
            "Nuances and contextual details between different days may not be completely captured by sentence vector proximity."
        )

        return {
            "title": title,
            "explanation": narrative,
            "limitations": limitations,
        }

    @staticmethod
    def explain_temporal_recurrence(
        aspect: str,
        day_of_week: str,
        occurrence_count: int,
        concentration_pct: float,
    ) -> Dict[str, str]:
        """Generate explanation for day-of-week clustering."""
        asp_name = aspect.replace("_", " ")
        title = f"Weekly Pattern: {asp_name.capitalize()} on {day_of_week}s"

        narrative = (
            f"Mentions of {asp_name} recurred {occurrence_count} times on {day_of_week}s, "
            f"accounting for {concentration_pct}% of all your recorded {asp_name} reflections."
        )

        limitations = (
            f"Day-of-week patterns usually reflect routine external schedules (such as class timetables, "
            f"work shifts, or weekend habits) rather than intrinsic cyclical factors."
        )

        return {
            "title": title,
            "explanation": narrative,
            "limitations": limitations,
        }

    @staticmethod
    def explain_trend(
        aspect: str,
        direction: str,
        pct_change: float,
        first_count: int,
        second_count: int,
    ) -> Dict[str, str]:
        """Generate explanation for longitudinal frequency trends."""
        asp_name = aspect.replace("_", " ")
        dir_title = "Increase" if direction == "increasing" else "Decrease"
        title = f"Longitudinal Trend: {dir_title} in {asp_name.capitalize()} ({pct_change}%)"

        narrative = (
            f"A notable {direction} trend was observed in your mentions of {asp_name}, "
            f"shifting from {first_count} mentions during earlier entries to {second_count} in recent entries "
            f"({pct_change}% rate of change)."
        )

        limitations = (
            "Frequency trends evaluate the volume of written mentions in your journal. "
            "A decrease in mentions may reflect either an actual reduction in the experience or reduced tendency to write about it."
        )

        return {
            "title": title,
            "explanation": narrative,
            "limitations": limitations,
        }


# Singleton instance
pattern_explainer = PatternExplainer()
