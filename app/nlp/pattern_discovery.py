"""
Pattern Discovery Engine — Wellbeing Detective NLP Pipeline

Implements multi-method unsupervised pattern discovery:
  1. Semantic Clustering       : Groups semantically synonymous experiences across days.
  2. Aspect Co-occurrence       : Association Rule Mining (Support, Confidence, Lift).
  3. Temporal Recurrence        : Day-of-week and longitudinal recurring combinations.
  4. Longitudinal Trends       : Frequency evolution over time.
  5. Explicit Relations        : Aggregation of explicitly stated causal and temporal links.

═══════════════════════════════════════════════════════════════════════════════
 EVIDENCE GATING & HONEST REPORTING
═══════════════════════════════════════════════════════════════════════════════
- Requires at least 10 processed entries for statistical validity (Correction #4).
- Distinguishes statistical co-occurrence (Lift > 1.0) from explicit causation.
- Never fabricates patterns to meet an arbitrary quota.
- Returns an explicit insufficient-data message when evidence is inadequate.
"""
from __future__ import annotations

import datetime
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from app.nlp.semantic_engine import semantic_engine
from app.nlp.temporal_analyzer import temporal_analyzer

logger = logging.getLogger(__name__)

MIN_ENTRIES_FOR_DISCOVERY = 10
MIN_CLUSTER_SIZE = 3
MIN_ASSOCIATION_COUNT = 3
MIN_LIFT = 1.15
MIN_CONFIDENCE = 0.50


@dataclass
class CandidatePattern:
    """Structure for an unpersisted discovered pattern."""
    pattern_type: str        # semantic_cluster | co_occurrence | temporal_recurrence | trend | explicit_relation
    title: str
    explanation: str
    supporting_entry_ids: List[int]
    relevant_aspects: List[str]
    evidence_type: str       # semantic_similarity | co_occurrence | temporal | explicit_causal
    evidence_count: int
    date_range_start: Optional[datetime.date]
    date_range_end: Optional[datetime.date]
    limitations: str
    metrics: Dict[str, Any] = field(default_factory=dict)


class PatternDiscoveryEngine:
    """
    Mines cross-entry wellbeing patterns when sufficient empirical evidence exists.
    """

    def discover_patterns(
        self,
        entries_data: List[Dict[str, Any]],
        relations_data: Optional[List[Dict[str, Any]]] = None,
        min_entries: int = MIN_ENTRIES_FOR_DISCOVERY,
    ) -> Tuple[List[CandidatePattern], Optional[str]]:
        """
        Main discovery entry point.

        Args:
            entries_data: List of dicts representing processed entries:
                [
                    {
                        "id": int,
                        "date": datetime.date,
                        "text": str,
                        "aspects": List[str],
                        "experiences": List[Dict[str, Any]],
                        "sentences": List[Dict[str, Any]],  # text, embedding
                    }, ...
                ]
            relations_data: Optional list of explicit ExtractedRelation dicts.
            min_entries: Minimum entry threshold (defaults to 10).

        Returns:
            (patterns_list, message)
            If entries < min_entries, patterns_list is empty and message explains why.
        """
        total_entries = len(entries_data)
        if total_entries < min_entries:
            msg = (
                f"Insufficient data: {total_entries} of {min_entries} required entries recorded. "
                "The system requires at least 10 journal entries before discovering statistically valid recurring patterns."
            )
            return [], msg

        patterns: List[CandidatePattern] = []

        # 1. Explicit Relations Aggregation
        if relations_data:
            explicit_patterns = self._mine_explicit_relations(relations_data, entries_data)
            patterns.extend(explicit_patterns)

        # 2. Aspect Co-occurrence (Association Rules)
        co_occurrence_patterns = self._mine_co_occurrences(entries_data)
        patterns.extend(co_occurrence_patterns)

        # 3. Semantic Clustering
        semantic_patterns = self._mine_semantic_clusters(entries_data)
        patterns.extend(semantic_patterns)

        # 4. Temporal Recurrence
        temporal_patterns = self._mine_temporal_recurrences(entries_data)
        patterns.extend(temporal_patterns)

        # 5. Longitudinal Trends
        trend_patterns = self._mine_trends(entries_data)
        patterns.extend(trend_patterns)

        # Sort patterns by evidence count descending
        patterns.sort(key=lambda p: p.evidence_count, reverse=True)

        return patterns, None

    # ------------------------------------------------------------------
    # 1. Explicit Relationships Mining
    # ------------------------------------------------------------------

    def _mine_explicit_relations(
        self,
        relations_data: List[Dict[str, Any]],
        entries_data: List[Dict[str, Any]],
    ) -> List[CandidatePattern]:
        """
        Find repeated explicitly stated causal or temporal links.
        """
        explicit_links = [
            r for r in relations_data if r.get("relation_type") in ("explicit_causal", "explicit_temporal")
        ]

        grouped: Dict[Tuple[str, str, str], List[int]] = {}
        for r in explicit_links:
            key = (r["source_aspect"], r["target_aspect"], r["relation_type"])
            grouped.setdefault(key, []).append(r["entry_id"])

        patterns = []
        for (src, tgt, rel_type), entry_ids in grouped.items():
            unique_ids = sorted(list(set(entry_ids)))
            if len(unique_ids) >= 2:
                dates = self._get_dates_for_entries(unique_ids, entries_data)
                is_causal = rel_type == "explicit_causal"

                title = f"Repeated {rel_type.replace('_', ' ').capitalize()}: {src.replace('_', ' ')} → {tgt.replace('_', ' ')}"
                explanation = (
                    f"Across {len(unique_ids)} journal entries, you explicitly noted that {src.replace('_', ' ')} "
                    f"{'directly influenced' if is_causal else 'temporally preceded'} {tgt.replace('_', ' ')}."
                )

                patterns.append(
                    CandidatePattern(
                        pattern_type="explicit_relation",
                        title=title,
                        explanation=explanation,
                        supporting_entry_ids=unique_ids,
                        relevant_aspects=[src, tgt],
                        evidence_type="explicit_causal" if is_causal else "temporal",
                        evidence_count=len(unique_ids),
                        date_range_start=min(dates) if dates else None,
                        date_range_end=max(dates) if dates else None,
                        limitations="Based on self-reported explicit causal phrasing; subject to personal perception and recall bias.",
                        metrics={"relation_type": rel_type, "distinct_entries": len(unique_ids)},
                    )
                )

        return patterns

    # ------------------------------------------------------------------
    # 2. Aspect Co-occurrence (Association Rule Mining)
    # ------------------------------------------------------------------

    def _mine_co_occurrences(
        self,
        entries_data: List[Dict[str, Any]],
    ) -> List[CandidatePattern]:
        """
        Calculate Support, Confidence, and Lift for aspect pairs across entries.
        """
        total_n = len(entries_data)
        if total_n == 0:
            return []

        # Count aspect occurrences per entry
        entry_aspects: Dict[int, Set[str]] = {}
        aspect_entry_counts: Dict[str, Set[int]] = {}

        for e in entries_data:
            eid = e["id"]
            asps = set(e.get("aspects", []))
            entry_aspects[eid] = asps
            for a in asps:
                aspect_entry_counts.setdefault(a, set()).add(eid)

        all_aspects = sorted(list(aspect_entry_counts.keys()))
        patterns = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for i, a1 in enumerate(all_aspects):
            for a2 in all_aspects[i + 1:]:
                pair = tuple(sorted([a1, a2]))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                s1 = aspect_entry_counts[a1]
                s2 = aspect_entry_counts[a2]
                joint_entries = sorted(list(s1 & s2))
                joint_count = len(joint_entries)

                if joint_count < MIN_ASSOCIATION_COUNT:
                    continue

                support = joint_count / total_n
                conf_1_to_2 = joint_count / len(s1)
                conf_2_to_1 = joint_count / len(s2)
                lift = support / ((len(s1) / total_n) * (len(s2) / total_n))

                if lift >= MIN_LIFT and (conf_1_to_2 >= MIN_CONFIDENCE or conf_2_to_1 >= MIN_CONFIDENCE):
                    dates = self._get_dates_for_entries(joint_entries, entries_data)
                    best_conf = max(conf_1_to_2, conf_2_to_1)

                    title = f"Frequent Co-occurrence: {a1.replace('_', ' ')} & {a2.replace('_', ' ')}"
                    explanation = (
                        f"{a1.replace('_', ' ').capitalize()} and {a2.replace('_', ' ')} co-occurred in "
                        f"{joint_count} of {total_n} journal entries ({round(support * 100, 1)}% support, "
                        f"{round(best_conf * 100, 1)}% confidence, lift: {round(lift, 2)})."
                    )

                    patterns.append(
                        CandidatePattern(
                            pattern_type="co_occurrence",
                            title=title,
                            explanation=explanation,
                            supporting_entry_ids=joint_entries,
                            relevant_aspects=[a1, a2],
                            evidence_type="co_occurrence",
                            evidence_count=joint_count,
                            date_range_start=min(dates) if dates else None,
                            date_range_end=max(dates) if dates else None,
                            limitations="Statistical co-occurrence only. Does NOT establish direct causation.",
                            metrics={
                                "support": round(support, 4),
                                "confidence": round(best_conf, 4),
                                "lift": round(lift, 2),
                                "joint_count": joint_count,
                                "total_entries": total_n,
                            },
                        )
                    )

        return patterns

    # ------------------------------------------------------------------
    # 3. Semantic Clustering
    # ------------------------------------------------------------------

    def _mine_semantic_clusters(
        self,
        entries_data: List[Dict[str, Any]],
        similarity_threshold: float = 0.70,
    ) -> List[CandidatePattern]:
        """
        Group semantically synonymous sentences across entries.
        """
        # Collect sentences with vectors
        sentence_pool: List[Dict[str, Any]] = []
        for e in entries_data:
            eid = e["id"]
            for sent_idx, s in enumerate(e.get("sentences", [])):
                text = s.get("text", "").strip()
                vec = s.get("embedding")
                if vec is None and "embedding_path" in s:
                    vec = semantic_engine.load_embedding(s["embedding_path"], s.get("text_hash"))
                if vec is None and text:
                    vec = semantic_engine.embed_text(text)

                if vec is not None and len(text) >= 15:
                    sentence_pool.append({
                        "entry_id": eid,
                        "sentence_index": sent_idx,
                        "text": text,
                        "vector": vec,
                    })

        if len(sentence_pool) < MIN_CLUSTER_SIZE:
            return []

        # Simple greedy agglomerative clustering based on cosine similarity
        clusters: List[List[Dict[str, Any]]] = []
        assigned = [False] * len(sentence_pool)

        for i, s1 in enumerate(sentence_pool):
            if assigned[i]:
                continue
            current_cluster = [s1]
            assigned[i] = True

            for j in range(i + 1, len(sentence_pool)):
                if assigned[j]:
                    continue
                s2 = sentence_pool[j]
                # Compare similarity to cluster centroid / seed
                sim = semantic_engine.cosine_similarity(s1["vector"], s2["vector"])
                if sim >= similarity_threshold:
                    current_cluster.append(s2)
                    assigned[j] = True

            # Keep clusters with entries from multiple distinct days
            distinct_entries = set(c["entry_id"] for c in current_cluster)
            if len(distinct_entries) >= MIN_CLUSTER_SIZE:
                clusters.append(current_cluster)

        patterns = []
        for cl in clusters:
            unique_eids = sorted(list(set(c["entry_id"] for c in cl)))
            seed_text = cl[0]["text"]
            dates = self._get_dates_for_entries(unique_eids, entries_data)

            # Extract common aspects
            aspects_found: Set[str] = set()
            for eid in unique_eids:
                entry = next((e for e in entries_data if e["id"] == eid), None)
                if entry:
                    aspects_found.update(entry.get("aspects", []))

            title = f"Recurring Experience Theme: '{seed_text[:50]}...'"
            explanation = (
                f"You recorded semantically equivalent experiences across {len(unique_eids)} different days. "
                f"Sample mention: \"{seed_text}\""
            )

            patterns.append(
                CandidatePattern(
                    pattern_type="semantic_cluster",
                    title=title,
                    explanation=explanation,
                    supporting_entry_ids=unique_eids,
                    relevant_aspects=sorted(list(aspects_found))[:3],
                    evidence_type="semantic_similarity",
                    evidence_count=len(unique_eids),
                    date_range_start=min(dates) if dates else None,
                    date_range_end=max(dates) if dates else None,
                    limitations="Based on dense vector embedding similarity (cosine distance >= 0.70). Individual contextual variations may exist.",
                    metrics={"cluster_size": len(cl), "distinct_entries": len(unique_eids)},
                )
            )

        return patterns

    # ------------------------------------------------------------------
    # 4. Temporal Recurrence
    # ------------------------------------------------------------------

    def _mine_temporal_recurrences(
        self,
        entries_data: List[Dict[str, Any]],
    ) -> List[CandidatePattern]:
        """
        Identify aspects disproportionately mentioned on specific weekdays.
        """
        weekday_patterns = temporal_analyzer.detect_weekday_recurrence(
            entries_with_aspects=entries_data,
            min_occurrences=3,
            concentration_threshold=0.35,
        )

        patterns = []
        for rec in weekday_patterns:
            asp = rec["aspect"]
            day = rec["day_of_week"]
            conc_pct = round(rec["concentration"] * 100, 1)

            # Gather supporting entry IDs
            supporting = [
                e["id"] for e in entries_data
                if asp in e.get("aspects", []) and e.get("date") and e["date"].strftime("%A") == day
            ]

            dates = self._get_dates_for_entries(supporting, entries_data)

            title = f"Weekly Pattern: {asp.replace('_', ' ').capitalize()} Recurring on {day}s"
            explanation = (
                f"{asp.replace('_', ' ').capitalize()} was reported {rec['day_count']} times on {day}s, "
                f"representing {conc_pct}% of all your recorded {asp.replace('_', ' ')} mentions."
            )

            patterns.append(
                CandidatePattern(
                    pattern_type="temporal_recurrence",
                    title=title,
                    explanation=explanation,
                    supporting_entry_ids=supporting,
                    relevant_aspects=[asp],
                    evidence_type="temporal",
                    evidence_count=len(supporting),
                    date_range_start=min(dates) if dates else None,
                    date_range_end=max(dates) if dates else None,
                    limitations="Day-of-week clustering may reflect regular scheduled commitments rather than biological rhythms.",
                    metrics=rec,
                )
            )

        return patterns

    # ------------------------------------------------------------------
    # 5. Longitudinal Trends
    # ------------------------------------------------------------------

    def _mine_trends(
        self,
        entries_data: List[Dict[str, Any]],
    ) -> List[CandidatePattern]:
        """
        Identify aspects with significant upward or downward trends over time.
        """
        raw_trends = temporal_analyzer.calculate_trends(entries_data, min_total_mentions=4)
        patterns = []

        for tr in raw_trends:
            if tr["direction"] in ("increasing", "decreasing"):
                asp = tr["aspect"]
                dir_word = "Increase" if tr["direction"] == "increasing" else "Decrease"
                pct = abs(tr["percent_change"])

                supporting = [
                    e["id"] for e in entries_data if asp in e.get("aspects", [])
                ]
                dates = self._get_dates_for_entries(supporting, entries_data)

                title = f"Trend Observed: {dir_word} in {asp.replace('_', ' ').capitalize()} ({pct}%)"
                explanation = (
                    f"Mentions of {asp.replace('_', ' ')} showed a {tr['direction']} trend across your journal, "
                    f"moving from {tr['first_half_count']} in the earlier half to {tr['second_half_count']} in the recent half."
                )

                patterns.append(
                    CandidatePattern(
                        pattern_type="trend",
                        title=title,
                        explanation=explanation,
                        supporting_entry_ids=supporting,
                        relevant_aspects=[asp],
                        evidence_type="temporal",
                        evidence_count=len(supporting),
                        date_range_start=min(dates) if dates else None,
                        date_range_end=max(dates) if dates else None,
                        limitations="Trend direction is evaluated across the recorded window; unrecorded periods cannot be accounted for.",
                        metrics=tr,
                    )
                )

        return patterns

    # ------------------------------------------------------------------
    # Helper Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _get_dates_for_entries(
        entry_ids: List[int], entries_data: List[Dict[str, Any]]
    ) -> List[datetime.date]:
        """Collect dates for a list of entry IDs."""
        id_set = set(entry_ids)
        dates = []
        for e in entries_data:
            if e["id"] in id_set and e.get("date"):
                dates.append(e["date"])
        return dates


# Singleton instance
pattern_discovery_engine = PatternDiscoveryEngine()
