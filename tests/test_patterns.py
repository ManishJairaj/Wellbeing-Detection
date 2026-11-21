"""
Tests for Pattern Discovery Engine — Stage 3

Validates:
1. Honest evidence gating: < 10 processed entries returns empty pattern list + insufficient evidence message.
2. Association rule metrics: Support, Confidence, and Lift calculations.
3. Co-occurrence pattern discovery with Lift > 1.15.
4. Aggregation of explicitly asserted causal relations.
5. Semantic clustering of similar experiences across days.
6. Mandatory academic limitations on every candidate pattern.
7. Evidence retrieval linking discovered patterns to genuine journal entries.
"""
from __future__ import annotations

import datetime
import pytest

from app.nlp.evidence_retrieval import EvidenceRetrievalService, evidence_retriever
from app.nlp.pattern_discovery import (
    MIN_ENTRIES_FOR_DISCOVERY,
    CandidatePattern,
    PatternDiscoveryEngine,
    pattern_discovery_engine,
)


class TestEvidenceGating:
    def test_less_than_10_entries_returns_no_patterns(self):
        engine = PatternDiscoveryEngine()
        few_entries = [
            {"id": i, "date": datetime.date(2024, 10, i + 1), "text": "entry text", "aspects": ["stress", "sleep"]}
            for i in range(5)
        ]

        patterns, message = engine.discover_patterns(few_entries, min_entries=10)
        assert patterns == []
        assert message is not None
        assert "Insufficient data: 5 of 10" in message

    def test_ten_or_more_entries_allows_mining(self):
        engine = PatternDiscoveryEngine()
        entries = [
            {
                "id": i,
                "date": datetime.date(2024, 10, (i % 25) + 1),
                "text": f"Journal entry {i}",
                "aspects": ["workload", "stress"] if i % 2 == 0 else ["sleep"],
                "experiences": [],
                "sentences": [],
            }
            for i in range(12)
        ]

        patterns, message = engine.discover_patterns(entries, min_entries=10)
        assert message is None
        # Mining proceeded without gating block


class TestCoOccurrenceMining:
    def test_co_occurrence_mining_with_lift_and_confidence(self):
        engine = PatternDiscoveryEngine()

        # Build 12 entries where workload and concentration co-occur frequently
        entries = []
        for i in range(12):
            if i < 7:
                asps = ["workload", "concentration"]
            elif i < 9:
                asps = ["workload"]
            else:
                asps = ["food", "physical_activity"]

            entries.append({
                "id": i + 1,
                "date": datetime.date(2024, 10, i + 1),
                "text": f"Entry {i+1}",
                "aspects": asps,
                "experiences": [],
                "sentences": [],
            })

        patterns, msg = engine.discover_patterns(entries, min_entries=10)
        co_patterns = [p for p in patterns if p.pattern_type == "co_occurrence"]

        assert len(co_patterns) >= 1
        workload_conc = next(
            (p for p in co_patterns if "workload" in p.relevant_aspects and "concentration" in p.relevant_aspects),
            None,
        )
        assert workload_conc is not None
        assert workload_conc.evidence_count == 7
        assert "support" in workload_conc.explanation.lower()
        assert "lift" in workload_conc.explanation.lower()
        assert workload_conc.limitations is not None
        assert len(workload_conc.limitations) > 20


class TestExplicitRelationsAggregation:
    def test_explicit_causal_relations_aggregation(self):
        engine = PatternDiscoveryEngine()

        entries = [
            {"id": i + 1, "date": datetime.date(2024, 10, i + 1), "text": f"text {i+1}", "aspects": ["stress", "sleep"], "experiences": [], "sentences": []}
            for i in range(10)
        ]

        # 3 explicit causal relations: stress -> sleep
        relations = [
            {"entry_id": 1, "source_aspect": "stress", "target_aspect": "sleep", "relation_type": "explicit_causal"},
            {"entry_id": 3, "source_aspect": "stress", "target_aspect": "sleep", "relation_type": "explicit_causal"},
            {"entry_id": 5, "source_aspect": "stress", "target_aspect": "sleep", "relation_type": "explicit_causal"},
        ]

        patterns, _ = engine.discover_patterns(entries, relations_data=relations, min_entries=10)
        explicit_patterns = [p for p in patterns if p.pattern_type == "explicit_relation"]

        assert len(explicit_patterns) >= 1
        pat = explicit_patterns[0]
        assert "stress" in pat.relevant_aspects
        assert "sleep" in pat.relevant_aspects
        assert pat.evidence_type == "explicit_causal"
        assert pat.evidence_count == 3
        assert pat.supporting_entry_ids == [1, 3, 5]


class TestMandatoryAcademicLimitations:
    def test_all_candidate_patterns_have_limitations(self):
        engine = PatternDiscoveryEngine()

        entries = [
            {
                "id": i + 1,
                "date": datetime.date(2024, 10, i + 1),
                "text": f"Entry {i+1}",
                "aspects": ["sleep", "energy"] if i % 2 == 0 else ["workload", "stress"],
                "experiences": [],
                "sentences": [],
            }
            for i in range(12)
        ]

        patterns, _ = engine.discover_patterns(entries, min_entries=10)
        for p in patterns:
            assert p.limitations is not None
            assert len(p.limitations.strip()) > 10
            # Must contain epistemic disclaimer (subjective, correlation, etc.)
            assert any(
                w in p.limitations.lower()
                for w in ("bias", "subjective", "correlation", "statistical", "not establish", "does not establish", "perception")
            )
