"""
Relation Extraction Module — Wellbeing Detective NLP Pipeline

Extracts relationships between wellbeing aspects within and across journal entries.

Relation Types:
  1. explicit_causal   : Syntactically or lexically asserted causal links
                         (e.g., "I couldn't sleep because I was worried")
  2. explicit_temporal : Syntactically or lexically asserted temporal sequence
                         (e.g., "After exercising I felt energetic")
  3. co_occurrence     : Two aspects mentioned in the same entry without explicit link
  4. repeated_co_occurrence : Aspects consistently appearing together across multiple entries

═══════════════════════════════════════════════════════════════════════════════
 ACADEMIC INTEGRITY & CAUSATION VS CO-OCCURRENCE
═══════════════════════════════════════════════════════════════════════════════
Simple co-occurrence is NEVER classified as causation. Explicit causal links
require syntactic evidence (clausal dependency, subordinating causal conjunctions)
and are strictly confined to the clause boundaries where the cue applies.
Contrast boundaries ("but", "however", "yet") act as isolation barriers.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from app.nlp.experience_extractor import ExtractedExperienceData
from app.nlp.preprocessing import ProcessedEntry, ProcessedSentence

logger = logging.getLogger(__name__)

# Causal indicators (subordinating conjunctions, prepositions, and verbs)
CAUSAL_CONJUNCTIONS: Dict[str, str] = {
    "because": "because",
    "since": "since",
    "as a result of": "as a result",
    "due to": "due to",
    "owing to": "owing to",
    "caused": "caused",
    "causing": "causing",
    "causes": "causes",
    "led to": "led to",
    "leads to": "leads to",
    "made me": "made me",
    "makes me": "makes me",
    "therefore": "therefore",
    "so": "so",
}

# Temporal indicators
TEMPORAL_CONJUNCTIONS: Dict[str, str] = {
    "after": "after",
    "before": "before",
    "following": "following",
    "prior to": "prior to",
    "subsequently": "subsequently",
    "afterwards": "afterwards",
    "then": "then",
    "once": "once",
}

# Contrast markers that act as causal/temporal boundary walls
CONTRAST_WALLS = frozenset({"but", "however", "although", "though", "yet", "while", "whereas"})


@dataclass
class ExtractedRelationData:
    """Standardized extracted relationship structure."""
    entry_id: int
    source_aspect: str
    target_aspect: str
    source_phrase: str
    target_phrase: str
    relation_type: str        # explicit_causal | explicit_temporal | co_occurrence | repeated_co_occurrence
    cue_word: Optional[str] = None
    sentence_index: Optional[int] = None
    sentence_text: Optional[str] = None


class RelationExtractor:
    """
    Extracts explicit causal, temporal, and co-occurrence relations between wellbeing aspects.
    """

    def extract_relations(
        self,
        processed: ProcessedEntry,
        experiences: List[ExtractedExperienceData],
        entry_id: int,
    ) -> List[ExtractedRelationData]:
        """
        Extract all relations for a single entry.
        Prioritizes explicit causal/temporal relations, then completes with co-occurrences.
        """
        if len(experiences) < 2:
            return []

        relations: List[ExtractedRelationData] = []
        explicit_aspect_pairs: Set[Tuple[str, str]] = set()

        # Group experiences by sentence index
        exps_by_sentence: Dict[int, List[ExtractedExperienceData]] = {}
        for exp in experiences:
            exps_by_sentence.setdefault(exp.sentence_index, []).append(exp)

        # 1. Within-sentence explicit extraction (Causal & Temporal)
        for sent_idx, sent_exps in exps_by_sentence.items():
            if sent_idx >= len(processed.sentences):
                continue
            proc_sent = processed.sentences[sent_idx]

            # If multiple aspects exist in the same sentence, check for causal / temporal cues
            explicit_rels = self._extract_sentence_explicit_relations(
                proc_sent=proc_sent,
                sent_exps=sent_exps,
                entry_id=entry_id,
            )

            for rel in explicit_rels:
                relations.append(rel)
                pair = tuple(sorted([rel.source_aspect, rel.target_aspect]))
                explicit_aspect_pairs.add(pair)

        # 2. Within-entry Co-occurrences
        # Add co-occurrence for distinct aspect pairs not already explicitly linked
        seen_co_pairs: Set[Tuple[str, str]] = set()

        for i, exp_a in enumerate(experiences):
            for exp_b in experiences[i + 1:]:
                if exp_a.aspect == exp_b.aspect:
                    continue

                pair = tuple(sorted([exp_a.aspect, exp_b.aspect]))
                # If already explicitly connected or already paired, skip
                if pair in explicit_aspect_pairs or pair in seen_co_pairs:
                    continue
                seen_co_pairs.add(pair)

                relations.append(
                    ExtractedRelationData(
                        entry_id=entry_id,
                        source_aspect=exp_a.aspect,
                        target_aspect=exp_b.aspect,
                        source_phrase=exp_a.extracted_phrase,
                        target_phrase=exp_b.extracted_phrase,
                        relation_type="co_occurrence",
                        cue_word=None,
                        sentence_index=exp_a.sentence_index if exp_a.sentence_index == exp_b.sentence_index else None,
                        sentence_text=exp_a.sentence_text if exp_a.sentence_index == exp_b.sentence_index else None,
                    )
                )

        return relations

    def _extract_sentence_explicit_relations(
        self,
        proc_sent: ProcessedSentence,
        sent_exps: List[ExtractedExperienceData],
        entry_id: int,
    ) -> List[ExtractedRelationData]:
        """
        Identify causal or temporal relations between aspects within a single sentence.
        """
        if len(sent_exps) < 2:
            return []

        results: List[ExtractedRelationData] = []
        sent_text = proc_sent.text
        sent_lower = sent_text.lower()

        # Check for contrast walls in sentence
        # Experiences on opposite sides of a contrast wall should not be linked causally
        contrast_positions = [
            m.start() for m in re.finditer(r"\b(but|however|although|though|yet|while)\b", sent_lower)
        ]

        # Check Causal Cues
        found_causal_cue: Optional[Tuple[str, int]] = None
        for cue in sorted(CAUSAL_CONJUNCTIONS.keys(), key=len, reverse=True):
            match = re.search(r"\b" + re.escape(cue) + r"\b", sent_lower)
            if match:
                found_causal_cue = (cue, match.start())
                break

        # Check Temporal Cues
        found_temporal_cue: Optional[Tuple[str, int]] = None
        for cue in sorted(TEMPORAL_CONJUNCTIONS.keys(), key=len, reverse=True):
            match = re.search(r"\b" + re.escape(cue) + r"\b", sent_lower)
            if match:
                found_temporal_cue = (cue, match.start())
                break

        # Pairwise evaluation
        for i, exp_a in enumerate(sent_exps):
            for exp_b in sent_exps[i + 1:]:
                if exp_a.aspect == exp_b.aspect:
                    continue

                pos_a = sent_lower.find(exp_a.extracted_phrase.lower())
                pos_b = sent_lower.find(exp_b.extracted_phrase.lower())
                if pos_a == -1 or pos_b == -1:
                    continue

                # Ensure order
                if pos_a > pos_b:
                    first_exp, second_exp = exp_b, exp_a
                    first_pos, second_pos = pos_b, pos_a
                else:
                    first_exp, second_exp = exp_a, exp_b
                    first_pos, second_pos = pos_a, pos_b

                # Check if a contrast wall lies strictly between the two expressions
                has_contrast_between = any(
                    first_pos < c_pos < second_pos for c_pos in contrast_positions
                )
                if has_contrast_between:
                    # Contrast breaks causal propagation
                    continue

                # Causal check
                if found_causal_cue:
                    cue_word, cue_pos = found_causal_cue
                    # Pattern 1: [Effect] because [Cause] (e.g. couldn't sleep because worried)
                    if cue_word in ("because", "since", "due to", "as a result of", "owing to"):
                        if first_pos < cue_pos < second_pos:
                            cause_exp = second_exp
                            effect_exp = first_exp
                            results.append(
                                ExtractedRelationData(
                                    entry_id=entry_id,
                                    source_aspect=cause_exp.aspect,
                                    target_aspect=effect_exp.aspect,
                                    source_phrase=cause_exp.extracted_phrase,
                                    target_phrase=effect_exp.extracted_phrase,
                                    relation_type="explicit_causal",
                                    cue_word=cue_word,
                                    sentence_index=proc_sent.sentence_index,
                                    sentence_text=sent_text,
                                )
                            )
                            continue
                    # Pattern 2: [Cause] so / therefore / caused [Effect]
                    elif cue_word in ("so", "therefore", "thus", "caused", "causing", "led to"):
                        if first_pos < cue_pos < second_pos:
                            cause_exp = first_exp
                            effect_exp = second_exp
                            results.append(
                                ExtractedRelationData(
                                    entry_id=entry_id,
                                    source_aspect=cause_exp.aspect,
                                    target_aspect=effect_exp.aspect,
                                    source_phrase=cause_exp.extracted_phrase,
                                    target_phrase=effect_exp.extracted_phrase,
                                    relation_type="explicit_causal",
                                    cue_word=cue_word,
                                    sentence_index=proc_sent.sentence_index,
                                    sentence_text=sent_text,
                                )
                            )
                            continue

                # Temporal check
                if found_temporal_cue:
                    cue_word, cue_pos = found_temporal_cue
                    # Pattern: After [Activity], [Outcome] (e.g. after exercising I felt energetic)
                    if cue_word in ("after", "following", "once"):
                        if cue_pos <= first_pos < second_pos:
                            results.append(
                                ExtractedRelationData(
                                    entry_id=entry_id,
                                    source_aspect=first_exp.aspect,
                                    target_aspect=second_exp.aspect,
                                    source_phrase=first_exp.extracted_phrase,
                                    target_phrase=second_exp.extracted_phrase,
                                    relation_type="explicit_temporal",
                                    cue_word=cue_word,
                                    sentence_index=proc_sent.sentence_index,
                                    sentence_text=sent_text,
                                )
                            )
                            continue
                    elif cue_word in ("before", "prior to"):
                        if first_pos < cue_pos <= second_pos:
                            results.append(
                                ExtractedRelationData(
                                    entry_id=entry_id,
                                    source_aspect=second_exp.aspect,
                                    target_aspect=first_exp.aspect,
                                    source_phrase=second_exp.extracted_phrase,
                                    target_phrase=first_exp.extracted_phrase,
                                    relation_type="explicit_temporal",
                                    cue_word=cue_word,
                                    sentence_index=proc_sent.sentence_index,
                                    sentence_text=sent_text,
                                )
                            )
                            continue

        return results

    @staticmethod
    def identify_repeated_co_occurrences(
        all_relations: List[ExtractedRelationData],
        min_recurrence: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Analyze relations across entries to identify recurring aspect combinations.
        Returns aggregated frequency stats per aspect pair.
        """
        pair_counts: Dict[Tuple[str, str], int] = {}
        pair_entries: Dict[Tuple[str, str], Set[int]] = {}

        for rel in all_relations:
            pair = tuple(sorted([rel.source_aspect, rel.target_aspect]))
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            pair_entries.setdefault(pair, set()).add(rel.entry_id)

        repeated = []
        for pair, count in pair_counts.items():
            unique_entries = len(pair_entries.get(pair, set()))
            if unique_entries >= min_recurrence:
                repeated.append({
                    "aspect_a": pair[0],
                    "aspect_b": pair[1],
                    "total_relations": count,
                    "distinct_entries": unique_entries,
                    "relation_type": "repeated_co_occurrence",
                })

        repeated.sort(key=lambda r: r["distinct_entries"], reverse=True)
        return repeated


# Singleton instance
relation_extractor = RelationExtractor()
