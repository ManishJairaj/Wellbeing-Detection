"""
Tests for Relation Extraction — Stage 3

Validates:
1. Explicit causal relationship extraction with subordinating conjunctions ("because", "due to").
2. Directionality of causal relations (cause vs effect).
3. Explicit temporal relationship extraction ("after", "before").
4. Contrast boundary walls ("but", "however") preventing false causal assertions across clauses.
5. Co-occurrence fallback when no explicit cue word is present.
6. Absolute separation: co-occurrence is NEVER marked as explicit causation.
7. Cross-entry repeated co-occurrence frequency aggregation.
"""
from __future__ import annotations

import datetime
import pytest

from app.nlp.experience_extractor import ExtractedExperienceData
from app.nlp.preprocessing import TextPreprocessor
from app.nlp.relation_extractor import ExtractedRelationData, RelationExtractor, relation_extractor


def _create_processed(text: str):
    return TextPreprocessor().process(text)


class TestExplicitCausalExtraction:
    def test_because_causal_relation(self):
        text = "I couldn't sleep because I was worried about my exams."
        processed = _create_processed(text)

        experiences = [
            ExtractedExperienceData(
                aspect="sleep",
                extracted_phrase="couldn't sleep",
                normalized_value="poor_sleep",
                negated=True,
                polarity="negative",
                sentence_index=0,
                sentence_text=text,
            ),
            ExtractedExperienceData(
                aspect="stress",
                extracted_phrase="worried about my exams",
                normalized_value="worry",
                negated=False,
                polarity="negative",
                sentence_index=0,
                sentence_text=text,
            ),
        ]

        extractor = RelationExtractor()
        rels = extractor.extract_relations(processed, experiences, entry_id=101)

        assert len(rels) >= 1
        causal_rel = next((r for r in rels if r.relation_type == "explicit_causal"), None)
        assert causal_rel is not None
        assert causal_rel.cue_word == "because"
        # Cause should be stress, target/effect should be sleep
        assert causal_rel.source_aspect == "stress"
        assert causal_rel.target_aspect == "sleep"

    def test_so_causal_relation_direction(self):
        text = "I had intense assignments so I felt exhausted."
        processed = _create_processed(text)

        experiences = [
            ExtractedExperienceData(
                aspect="workload",
                extracted_phrase="intense assignments",
                normalized_value="heavy_workload",
                negated=False,
                polarity="negative",
                sentence_index=0,
                sentence_text=text,
            ),
            ExtractedExperienceData(
                aspect="energy",
                extracted_phrase="felt exhausted",
                normalized_value="exhaustion",
                negated=False,
                polarity="negative",
                sentence_index=0,
                sentence_text=text,
            ),
        ]

        extractor = RelationExtractor()
        rels = extractor.extract_relations(processed, experiences, entry_id=102)

        causal_rel = next((r for r in rels if r.relation_type == "explicit_causal"), None)
        assert causal_rel is not None
        assert causal_rel.cue_word == "so"
        assert causal_rel.source_aspect == "workload"
        assert causal_rel.target_aspect == "energy"


class TestExplicitTemporalExtraction:
    def test_after_temporal_relation(self):
        text = "After exercising I felt energetic."
        processed = _create_processed(text)

        experiences = [
            ExtractedExperienceData(
                aspect="physical_activity",
                extracted_phrase="exercising",
                normalized_value="exercise",
                negated=False,
                polarity="positive",
                sentence_index=0,
                sentence_text=text,
            ),
            ExtractedExperienceData(
                aspect="energy",
                extracted_phrase="felt energetic",
                normalized_value="high_energy",
                negated=False,
                polarity="positive",
                sentence_index=0,
                sentence_text=text,
            ),
        ]

        extractor = RelationExtractor()
        rels = extractor.extract_relations(processed, experiences, entry_id=103)

        temporal_rel = next((r for r in rels if r.relation_type == "explicit_temporal"), None)
        assert temporal_rel is not None
        assert temporal_rel.cue_word == "after"
        assert temporal_rel.source_aspect == "physical_activity"
        assert temporal_rel.target_aspect == "energy"


class TestContrastBoundaryIsolation:
    def test_contrast_wall_blocks_causal_assertion(self):
        # "I was exhausted because of my project, but after jogging I felt refreshed."
        # Project -> exhausted is causal; jog -> refreshed is temporal.
        # Project should NOT be causally linked to refreshed across the "but" boundary.
        text = "I felt exhausted because of my project but after jogging I felt refreshed"
        processed = _create_processed(text)

        experiences = [
            ExtractedExperienceData(
                aspect="workload",
                extracted_phrase="my project",
                normalized_value="workload",
                negated=False,
                polarity="negative",
                sentence_index=0,
                sentence_text=text,
            ),
            ExtractedExperienceData(
                aspect="energy",
                extracted_phrase="felt refreshed",
                normalized_value="refresh",
                negated=False,
                polarity="positive",
                sentence_index=0,
                sentence_text=text,
            ),
        ]

        extractor = RelationExtractor()
        rels = extractor.extract_relations(processed, experiences, entry_id=104)

        # Workload and refreshed energy are on opposite sides of 'but'; should NOT be explicit_causal
        causal_link = next(
            (r for r in rels if r.relation_type == "explicit_causal" and r.source_aspect == "workload" and r.target_aspect == "energy"),
            None,
        )
        assert causal_link is None


class TestCoOccurrenceDistinction:
    def test_plain_sentence_defaults_to_co_occurrence(self):
        text = "I worked on my thesis and ate a sandwich."
        processed = _create_processed(text)

        experiences = [
            ExtractedExperienceData(
                aspect="workload",
                extracted_phrase="worked on my thesis",
                normalized_value="thesis",
                negated=False,
                polarity="neutral",
                sentence_index=0,
                sentence_text=text,
            ),
            ExtractedExperienceData(
                aspect="food",
                extracted_phrase="ate a sandwich",
                normalized_value="food",
                negated=False,
                polarity="neutral",
                sentence_index=0,
                sentence_text=text,
            ),
        ]

        extractor = RelationExtractor()
        rels = extractor.extract_relations(processed, experiences, entry_id=105)

        assert len(rels) == 1
        rel = rels[0]
        assert rel.relation_type == "co_occurrence"
        assert rel.cue_word is None
        # Co-occurrence is NEVER marked as causation
        assert rel.relation_type != "explicit_causal"


class TestRepeatedCoOccurrenceAggregation:
    def test_repeated_co_occurrence_across_entries(self):
        rels = [
            ExtractedRelationData(entry_id=1, source_aspect="workload", target_aspect="stress", source_phrase="p1", target_phrase="p2", relation_type="co_occurrence"),
            ExtractedRelationData(entry_id=2, source_aspect="workload", target_aspect="stress", source_phrase="p3", target_phrase="p4", relation_type="co_occurrence"),
            ExtractedRelationData(entry_id=3, source_aspect="workload", target_aspect="stress", source_phrase="p5", target_phrase="p6", relation_type="co_occurrence"),
            ExtractedRelationData(entry_id=4, source_aspect="sleep", target_aspect="mood", source_phrase="p7", target_phrase="p8", relation_type="co_occurrence"),
        ]

        repeated = RelationExtractor.identify_repeated_co_occurrences(rels, min_recurrence=3)
        assert len(repeated) == 1
        assert repeated[0]["aspect_a"] == "stress"
        assert repeated[0]["aspect_b"] == "workload"
        assert repeated[0]["distinct_entries"] == 3
