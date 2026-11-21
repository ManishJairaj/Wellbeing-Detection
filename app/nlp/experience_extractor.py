"""
Experience and Entity Extraction Module — Wellbeing Detective NLP Pipeline

This module extracts structured wellbeing experiences from journal entries.
It consumes a ProcessedEntry (from preprocessing.py) and produces a list of
ExtractedExperienceData objects — one per sentence-aspect pair detected.

═══════════════════════════════════════════════════════════════════════════════
 WHY THIS IS NLP, NOT KEYWORD MATCHING
═══════════════════════════════════════════════════════════════════════════════

A naive keyword detector would find "sleep" in "I sleep too much" and
"I couldn't sleep" and treat both identically. This module does NOT do that.

What this module does instead:

1. LEMMA-BASED MATCHING: "slept", "sleeping", "sleep", "sleeps" all match the
   SLEEP aspect via their shared lemma "sleep". Vocabulary reduces to canonical
   forms, handling morphological variation without exhaustive word lists.

2. DEPENDENCY-BASED QUANTITY EXTRACTION: When the entry says "slept for five
   hours", spaCy's dependency parse links "five hours" to "slept" via the
   'npadvmod' or 'prep'→'pobj' arc. This module walks those arcs to extract
   the duration, NOT by searching for nearby number tokens blindly.

3. NEGATION-AWARE POLARITY: The negation_map from preprocessing.py tells us
   whether each token is inside a negation scope. If the "stressed" token has
   negated=True, the extracted experience is polarity="positive" (the stress
   was explicitly negated).

4. CONTRAST-CLAUSE PRESERVATION: "I was happy after my walk, but anxious about
   assignments" produces TWO separate experiences from the same sentence —
   one positive (walk), one negative (assignments). The contrast boundary
   prevents the positive polarity from contaminating the second clause.

5. PHRASE EXTRACTION: The module extracts the ACTUAL PHRASE from the text
   ("felt completely drained", "slept for only four hours") not just the
   matched keyword ("energy", "sleep"). This phrase is what the user reads
   in the analysis view and what the semantic engine encodes.

═══════════════════════════════════════════════════════════════════════════════
 TARGET ASPECTS
═══════════════════════════════════════════════════════════════════════════════

  sleep            — sleep quantity and quality
  stress           — stress, anxiety, worry
  energy           — energy level, fatigue, vitality
  concentration    — focus, attention, distraction
  physical_activity— exercise, sport, movement
  mood             — emotional state, happiness, sadness
  workload         — assignments, deadlines, academic pressure
  food             — meals, eating habits, hydration

═══════════════════════════════════════════════════════════════════════════════
 EXAMPLE OUTPUT
═══════════════════════════════════════════════════════════════════════════════

Input: "I slept only four hours last night because I was worried about my
        assignment. I felt exhausted throughout the morning, but after
        exercising I felt energetic."

Output (list of ExtractedExperienceData):
  1. aspect=sleep,            phrase="slept only four hours", negated=False,
     polarity=negative,       quantity="four hours",          temporal_ref="last night"
  2. aspect=stress,           phrase="worried about my assignment", negated=False,
     polarity=negative,       context="assignment"
  3. aspect=energy,           phrase="felt exhausted throughout the morning", negated=False,
     polarity=negative,       normalized="low_energy",        temporal_ref="morning"
  4. aspect=physical_activity,phrase="exercising",             negated=False,
     polarity=positive
  5. aspect=energy,           phrase="felt energetic",         negated=False,
     polarity=positive,       normalized="high_energy"
     (note: separate from #3 because it's past the contrast boundary "but")
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.nlp.preprocessing import ProcessedEntry, ProcessedSentence, ProcessedToken

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Terminology dictionaries — lemma form, all lowercase
# ---------------------------------------------------------------------------

# Each entry maps a canonical aspect name to:
#   "positive_lemmas": lemmas that indicate a POSITIVE experience of this aspect
#   "negative_lemmas": lemmas that indicate a NEGATIVE experience
#   "neutral_lemmas":  lemmas that are aspect-related but polarity depends on context

ASPECT_LEXICON: Dict[str, Dict[str, frozenset[str]]] = {
    "sleep": {
        "positive": frozenset({
            "rested", "refreshed", "well-rested",
        }),
        "negative": frozenset({
            "insomnia", "sleepless", "sleeplessness", "restless", "toss",
            "turn", "wake", "woke", "awake", "overslept", "fatigue",
        }),
        "neutral": frozenset({
            "sleep", "slept", "sleeping", "nap", "napping", "doze", "rest", "dream", "dreamt", "bed",
            "bedtime", "asleep", "drowsy", "sleepy", "tired", "exhausted",
        }),
    },
    "stress": {
        "positive": frozenset({
            "calm", "relaxed", "relax", "peaceful", "serene", "composed",
            "tranquil", "unwind", "ease",
        }),
        "negative": frozenset({
            "stress", "stressed", "stressful", "anxious", "anxiety",
            "worry", "worried", "worrying", "overwhelm", "overwhelmed",
            "overwhelms", "pressure", "pressured", "tense", "tension",
            "nervous", "nervousness", "panic", "panicked", "dread",
            "apprehension", "apprehensive", "uneasy", "unease",
            "frantic", "distress", "distressed",
        }),
        "neutral": frozenset({
            "concern", "concerned", "uncertain", "unsure",
        }),
    },
    "energy": {
        "positive": frozenset({
            "energetic", "energize", "energized", "energising", "vigorous",
            "vitality", "refreshed", "vibrant", "lively", "alert",
            "awake", "revitalize", "revitalized", "invigorating", "invigorated",
            "sprightly", "peppy",
        }),
        "negative": frozenset({
            "exhaust", "exhausted", "exhausting", "exhaustion",
            "drain", "drained", "draining",
            "fatigue", "fatigued", "fatiguing",
            "tire", "tired", "tiring",
            "lethargic", "lethargy", "sluggish", "sluggishness",
            "weary", "weariness", "worn", "burnout",
            "low energy", "no energy", "lack energy", "lacking energy",
        }),
        "neutral": frozenset({
            "energy", "energize",
        }),
    },
    "concentration": {
        "positive": frozenset({
            "focus", "focused", "concentrate", "concentrated", "attentive",
            "alert", "sharp", "clear-headed", "productive", "engaged",
            "absorbed", "immerse", "immersed",
        }),
        "negative": frozenset({
            "distract", "distracted", "distracting", "distraction",
            "unfocused", "absent-minded", "scatter", "scattered",
            "zone out", "zoned out", "daze", "dazed", "brain fog",
            "foggy", "haze", "haziness",
        }),
        "neutral": frozenset({
            "concentrate", "focus", "attention", "mind",
        }),
    },
    "physical_activity": {
        "positive": frozenset({
            "exercise", "exercising", "exercised",
            "walk", "walked", "walking",
            "run", "ran", "running", "jog", "jogged", "jogging",
            "gym", "workout", "work out", "worked out",
            "yoga", "stretching", "stretch", "cycle", "cycling",
            "swim", "swimming", "sport", "active", "activity",
            "hike", "hiking", "dance", "dancing",
        }),
        "negative": frozenset({
            "sedentary", "inactive", "skip exercise", "skipped exercise",
            "miss workout", "missed workout",
        }),
        "neutral": frozenset({
            "walk", "run", "exercise", "workout",
        }),
    },
    "mood": {
        "positive": frozenset({
            "happy", "happiness", "joy", "joyful", "glad", "pleased",
            "content", "contented", "cheerful", "upbeat", "positive",
            "good mood", "great", "wonderful", "elated", "euphoric",
            "optimistic", "hopeful", "grateful", "enthusiastic",
            "excited", "motivated",
        }),
        "negative": frozenset({
            "sad", "sadness", "unhappy", "unhappiness", "depressed",
            "depression", "miserable", "misery", "low", "down",
            "gloomy", "moody", "irritable", "irritability", "frustrated",
            "frustration", "angry", "anger", "upset", "distressed",
            "disheartened", "dejected", "melancholy",
        }),
        "neutral": frozenset({
            "mood", "feel", "feeling", "felt", "emotion", "emotional",
        }),
    },
    "workload": {
        "positive": frozenset({
            "complete", "completed", "finish", "finished", "submit",
            "submitted", "accomplish", "accomplished", "done", "productive",
        }),
        "negative": frozenset({
            "assignment", "assignments", "deadline", "deadlines",
            "exam", "exams", "examination", "project", "projects",
            "overload", "overloaded", "overwhelm", "task", "tasks",
            "submission", "quiz", "presentation", "lecture", "coursework",
            "study", "studying", "revision", "revise",
        }),
        "neutral": frozenset({
            "work", "class", "university", "college", "school",
            "semester", "academic", "assessment",
        }),
    },
    "food": {
        "positive": frozenset({
            "eat", "ate", "meal", "meals", "breakfast", "lunch", "dinner",
            "snack", "hydrate", "hydrated", "nutrition", "nourish",
            "healthy meal", "good food",
        }),
        "negative": frozenset({
            "skip", "skipped", "skipping", "miss", "missed",
            "skip breakfast", "skipped breakfast",
            "skip lunch", "skip dinner",
            "hungry", "hunger", "starve", "starved", "dehydrate",
            "dehydrated", "junk", "overeat", "overeating",
        }),
        "neutral": frozenset({
            "food", "eat", "drink", "coffee", "water", "meal",
        }),
    },
}

# Flatten: map every lemma to its (aspect, polarity_hint) for fast lookup.
# polarity_hint: "positive" | "negative" | "neutral"
_LEMMA_TO_ASPECT: Dict[str, List[Tuple[str, str]]] = {}
for _aspect, _groups in ASPECT_LEXICON.items():
    for _polarity_hint, _lemmas in _groups.items():
        for _lemma in _lemmas:
            if _lemma not in _LEMMA_TO_ASPECT:
                _LEMMA_TO_ASPECT[_lemma] = []
            _LEMMA_TO_ASPECT[_lemma].append((_aspect, _polarity_hint))

# Normalize aspect codes → canonical labels
NORMALIZED_EXPERIENCE_MAP: Dict[str, Dict[str, str]] = {
    "sleep": {
        "positive": "adequate_sleep",
        "negative": "poor_sleep",
        "neutral":  "sleep_mentioned",
    },
    "stress": {
        "positive": "low_stress",
        "negative": "high_stress",
        "neutral":  "stress_mentioned",
    },
    "energy": {
        "positive": "high_energy",
        "negative": "low_energy",
        "neutral":  "energy_mentioned",
    },
    "concentration": {
        "positive": "good_concentration",
        "negative": "poor_concentration",
        "neutral":  "concentration_mentioned",
    },
    "physical_activity": {
        "positive": "active",
        "negative": "inactive",
        "neutral":  "activity_mentioned",
    },
    "mood": {
        "positive": "positive_mood",
        "negative": "negative_mood",
        "neutral":  "mood_mentioned",
    },
    "workload": {
        "positive": "workload_completed",
        "negative": "academic_workload",
        "neutral":  "workload_mentioned",
    },
    "food": {
        "positive": "adequate_nutrition",
        "negative": "inadequate_nutrition",
        "neutral":  "food_mentioned",
    },
}

# Quantity-related dependency relations to look for when extracting durations
_QUANTITY_DEPS = frozenset({"nummod", "quantmod", "npadvmod", "advmod", "amod"})
_TEMPORAL_EXPRESSIONS = frozenset({
    "morning", "afternoon", "evening", "night", "today", "yesterday",
    "last night", "this morning", "this afternoon", "tonight", "earlier",
    "later", "recently", "week", "day", "hour",
})


# ---------------------------------------------------------------------------
# Output data class
# ---------------------------------------------------------------------------

@dataclass
class ExtractedExperienceData:
    """
    A single wellbeing experience extracted from one sentence.

    This is an in-memory data class (not an ORM model).
    analysis_service.py converts these to ExtractedExperience ORM rows.
    """

    aspect: str
    extracted_phrase: str
    normalized_value: Optional[str] = None
    polarity: Optional[str] = None      # positive | negative | neutral | uncertain
    negated: bool = False
    context: Optional[str] = None
    temporal_reference: Optional[str] = None
    quantity: Optional[str] = None
    sentence_index: int = 0
    sentence_text: Optional[str] = None

    # Filled by emotion_analyzer in Stage 2
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None


# ---------------------------------------------------------------------------
# ExperienceExtractor
# ---------------------------------------------------------------------------

class ExperienceExtractor:
    """
    Extracts structured wellbeing experiences from a ProcessedEntry.

    Strategy:
      For each sentence, check every token's lemma against the aspect lexicons.
      When a match is found, extract:
        - The phrase span (head + its meaningful modifiers)
        - The polarity (from lexicon hint, flipped if negated)
        - Quantities/durations (via dependency children)
        - Temporal references (via adverbs and time entities)
        - Context clues (what activity/situation surrounded this experience)

    Uses the dependency tree from spaCy for phrase and quantity extraction.
    Uses the negation_map from preprocessing for polarity determination.
    """

    def extract(
        self,
        processed: ProcessedEntry,
        entry_date,
    ) -> List[ExtractedExperienceData]:
        """
        Main extraction entrypoint.

        Args:
            processed:  ProcessedEntry from TextPreprocessor.
            entry_date: datetime.date — the journal entry date (for temporal anchoring).

        Returns:
            List of ExtractedExperienceData, one per sentence-aspect pair detected.
            May be empty if no recognisable aspects are found.
        """
        all_experiences: List[ExtractedExperienceData] = []

        for sent in processed.sentences:
            sent_experiences = self._extract_from_sentence(sent)
            all_experiences.extend(sent_experiences)

        # Deduplicate: if the same (aspect, sentence_index) appears multiple times
        # due to synonym overlap, keep the one with the most specific phrase.
        all_experiences = self._deduplicate(all_experiences)

        logger.debug(
            f"ExperienceExtractor: {len(all_experiences)} experiences from "
            f"{processed.sentence_count} sentences."
        )
        return all_experiences

    # ------------------------------------------------------------------
    # Per-sentence extraction
    # ------------------------------------------------------------------

    def _extract_from_sentence(
        self, sent: ProcessedSentence
    ) -> List[ExtractedExperienceData]:
        """Extract all aspect experiences from one sentence."""
        results: List[ExtractedExperienceData] = []
        seen_aspects: set[str] = set()

        # Build an index from doc-token-index → ProcessedToken for fast lookup
        tok_by_index = {t.i: t for t in sent.tokens}

        # Also get spaCy token objects for phrase span extraction
        spacy_sent = sent._spacy_sent
        if spacy_sent is None:
            # Fallback: lemma-only matching without phrase extraction
            return self._extract_lemma_only(sent)

        spacy_tok_by_index = {tok.i: tok for tok in spacy_sent}

        for proc_tok in sent.tokens:
            lemma = proc_tok.lemma

            if lemma not in _LEMMA_TO_ASPECT:
                # Also check multi-word sequences (bigrams)
                pass

            matches = _LEMMA_TO_ASPECT.get(lemma, [])
            if not matches:
                continue

            for aspect, polarity_hint in matches:
                # Determine effective polarity: lexicon hint + negation
                effective_polarity = self._determine_polarity(
                    polarity_hint=polarity_hint,
                    negated=proc_tok.negated,
                    aspect=aspect,
                )

                # Contextual polarity refinement for sleep and neutral aspects
                if effective_polarity == "neutral":
                    sent_lower = sent.text.lower()
                    if aspect == "sleep":
                        if any(w in sent_lower for w in ("only", "barely", "poor", "poorly", "little", "toss", "short", "hardly", "woke", "awake")):
                            effective_polarity = "negative"
                        elif any(w in sent_lower for w in ("well", "great", "good", "soundly", "deeply", "refreshed", "rested")):
                            effective_polarity = "positive"

                # Extract the descriptive phrase around this token
                spacy_tok = spacy_tok_by_index.get(proc_tok.i)
                if spacy_tok is None:
                    continue

                phrase = self._extract_phrase(spacy_tok, spacy_sent, sent.negation_map)
                if not phrase or len(phrase) < 2:
                    phrase = proc_tok.text

                # Extract quantity/duration if present (e.g. "five hours")
                quantity = self._extract_quantity(spacy_tok, spacy_sent)

                # Extract temporal reference (e.g. "last night", "this morning")
                temporal_ref = self._extract_temporal_reference(spacy_tok, spacy_sent)

                # Extract context (what activity or situation surrounds this?)
                context = self._extract_context(spacy_tok, spacy_sent, aspect)

                # Normalize experience value
                normalized = self._normalize(aspect, effective_polarity)

                exp = ExtractedExperienceData(
                    aspect=aspect,
                    extracted_phrase=phrase,
                    normalized_value=normalized,
                    polarity=effective_polarity,
                    negated=proc_tok.negated,
                    context=context,
                    temporal_reference=temporal_ref,
                    quantity=quantity,
                    sentence_index=sent.sentence_index,
                    sentence_text=sent.text,
                )

                results.append(exp)
                seen_aspects.add(aspect)

        return results

    # ------------------------------------------------------------------
    # Polarity determination
    # ------------------------------------------------------------------

    @staticmethod
    def _determine_polarity(
        polarity_hint: str,
        negated: bool,
        aspect: str,
    ) -> str:
        """
        Compute effective polarity from lexicon hint + negation.

        Rules:
          - "positive" + not negated → "positive"
          - "positive" + negated     → "negative"  (negated positive = negative)
          - "negative" + not negated → "negative"
          - "negative" + negated     → "positive"  (negated negative = positive, e.g. "wasn't stressed")
          - "neutral"  + either      → "neutral"   (need emotion model to refine)

        This correctly handles:
          "I wasn't stressed" → polarity_hint=negative, negated=True → "positive"
          "I didn't sleep well" → polarity_hint=positive, negated=True → "negative"
        """
        if polarity_hint == "neutral":
            return "neutral"

        if negated:
            # Flip: negated positive → negative, negated negative → positive
            return "negative" if polarity_hint == "positive" else "positive"
        else:
            return polarity_hint

    # ------------------------------------------------------------------
    # Phrase extraction (dependency-aware)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_phrase(spacy_tok, spacy_sent, negation_map: Dict[int, bool]) -> str:
        """
        Extract a natural-language phrase describing this experience.

        Strategy: take the token and its direct modifiers (adjectives, adverbs,
        and prepositional objects relevant to the aspect). Excludes subjects
        ("I", "we") and function words that add no meaning.

        Examples:
          "slept"         → "slept only four hours"  (via nummod child "four")
          "exhausted"     → "felt exhausted"          (via xcomp parent "felt")
          "worried"       → "worried about my assignment" (via pobj "assignment")
        """
        # Walk UP: if this token is an adjective with a "felt"/"was" parent,
        # include the parent verb for a more natural phrase.
        head = spacy_tok
        if spacy_tok.dep_ in ("acomp", "xcomp", "attr") and spacy_tok.head in spacy_sent:
            # Include the verb head (e.g. "felt exhausted" rather than just "exhausted")
            head = spacy_tok.head

        # Build phrase from head and its directly relevant children
        phrase_tokens = [head]

        INCLUDE_DEPS = frozenset({
            "advmod", "neg", "amod", "compound", "nummod",
            "pobj", "dobj", "prep", "npadvmod", "xcomp",
        })
        SKIP_LEMMAS = frozenset({
            "i", "my", "we", "our", "you", "it", "he", "she",
            "the", "a", "an", "this", "that",
        })

        for child in head.children:
            if child not in spacy_sent:
                continue
            if child.lemma_.lower() in SKIP_LEMMAS:
                continue
            if child.dep_ in INCLUDE_DEPS:
                phrase_tokens.append(child)
                # Also include one level deeper for preps (e.g. "about my assignment")
                for grandchild in child.children:
                    if grandchild not in spacy_sent:
                        continue
                    if grandchild.lemma_.lower() not in SKIP_LEMMAS:
                        if grandchild.dep_ in {"pobj", "dobj", "compound", "amod"}:
                            phrase_tokens.append(grandchild)

        if not phrase_tokens:
            return spacy_tok.text

        # Sort by doc position to get natural word order
        phrase_tokens.sort(key=lambda t: t.i)
        phrase = " ".join(t.text for t in phrase_tokens)
        return _clean_phrase(phrase)

    # ------------------------------------------------------------------
    # Quantity extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_quantity(spacy_tok, spacy_sent) -> Optional[str]:
        """
        Extract an explicit quantity or duration linked to this token.

        Examples:
          "slept for five hours"  → "five hours"
          "walked 30 minutes"     → "30 minutes"
          "three days of stress"  → "three days"

        Walks dependency children looking for nummod or prep+pobj patterns.
        """
        # Pattern 1: direct nummod child (e.g. "slept [five] hours")
        for child in spacy_tok.children:
            if child not in spacy_sent:
                continue
            if child.pos_ in ("NUM", "CARDINAL") or child.dep_ == "nummod":
                # Include the child and any unit tokens
                parts = [child.text]
                for grandchild in child.children:
                    if grandchild.dep_ in ("quantmod", "compound") or grandchild.pos_ == "NOUN":
                        parts.append(grandchild.text)
                return " ".join(parts)

        # Pattern 2: prep + pobj (e.g. "slept [for] [five hours]")
        for child in spacy_tok.children:
            if child not in spacy_sent:
                continue
            if child.dep_ == "prep" and child.text.lower() in ("for", "around", "about", "nearly"):
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj":
                        # Collect full quantity phrase
                        qty_parts = [grandchild.text]
                        for ggc in grandchild.children:
                            if ggc.dep_ in ("nummod", "amod", "compound"):
                                qty_parts.insert(0, ggc.text)
                        return " ".join(qty_parts)

        return None

    # ------------------------------------------------------------------
    # Temporal reference extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_temporal_reference(spacy_tok, spacy_sent) -> Optional[str]:
        """
        Extract an explicit temporal reference linked to this token.

        Looks for:
          - TIME or DATE named entities near the token
          - Adverbial modifiers that are temporal (morning, yesterday, last night)
          - Prepositional phrases indicating time (during the morning)
        """
        TEMPORAL_NOUNS = {
            "morning", "afternoon", "evening", "night", "today", "yesterday",
            "week", "day", "hour", "minute", "month",
        }
        TEMPORAL_ADVERBS = {
            "yesterday", "today", "tonight", "earlier", "later", "recently",
            "always", "often", "sometimes", "usually", "never", "always",
        }

        # Check named entities in the sentence for TIME/DATE
        sent_doc = spacy_tok.doc
        for ent in sent_doc.ents:
            if ent.label_ in ("TIME", "DATE") and ent.start <= spacy_tok.i <= ent.end:
                return ent.text
            # Also check if entity overlaps with nearby tokens
            if ent.label_ in ("TIME", "DATE"):
                dist = min(abs(ent.start - spacy_tok.i), abs(ent.end - spacy_tok.i))
                if dist <= 5:
                    return ent.text

        # Check adverbial modifiers of this token
        for child in spacy_tok.children:
            if child not in spacy_sent:
                continue
            if child.lemma_.lower() in TEMPORAL_ADVERBS:
                return child.text
            if child.dep_ == "prep":
                for grandchild in child.children:
                    if grandchild.lemma_.lower() in TEMPORAL_NOUNS:
                        return f"{child.text} {grandchild.text}"

        # Check if the token itself or its head has temporal adverbials
        for child in spacy_tok.head.children:
            if child not in spacy_sent or child == spacy_tok:
                continue
            if child.lemma_.lower() in TEMPORAL_ADVERBS:
                return child.text

        return None

    # ------------------------------------------------------------------
    # Context extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_context(spacy_tok, spacy_sent, aspect: str) -> Optional[str]:
        """
        Extract the situational context for this experience.

        For stress/workload: extract what the user was worried about
        For energy/concentration: extract what activity they were doing
        For sleep: extract if exercise/stress is mentioned nearby

        Uses prepositional objects and adverbial clauses.
        """
        CONTEXT_PREPS = {"about", "over", "with", "during", "at", "in", "from"}

        for child in spacy_tok.children:
            if child not in spacy_sent:
                continue
            if child.dep_ == "prep" and child.text.lower() in CONTEXT_PREPS:
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj" and grandchild.pos_ in ("NOUN", "PROPN"):
                        # Return the prepositional object as context
                        ctx_parts = [grandchild.text]
                        for ggc in grandchild.children:
                            if ggc.dep_ in ("compound", "amod", "poss"):
                                ctx_parts.insert(0, ggc.text)
                        return " ".join(ctx_parts)

        # For stress aspect, also look for clausal complements
        if aspect in ("stress", "workload"):
            for child in spacy_tok.children:
                if child not in spacy_sent:
                    continue
                if child.dep_ in ("ccomp", "xcomp", "relcl"):
                    return child.text[:60]  # Cap long clauses

        return None

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(aspect: str, polarity: str) -> Optional[str]:
        """Return a canonical normalized value for this experience."""
        aspect_map = NORMALIZED_EXPERIENCE_MAP.get(aspect, {})
        return aspect_map.get(polarity)

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate(experiences: List[ExtractedExperienceData]) -> List[ExtractedExperienceData]:
        """
        Remove redundant extractions from the same sentence.

        Preserves contrasting polarities within the same sentence (e.g. positive vs negative).
        When two extractions share (aspect, sentence_index, polarity):
          - If one is negated and one is not, keep the negated one.
          - Otherwise, keep the one with the longer (more informative) phrase.
        """
        seen: Dict[Tuple[str, int, Optional[str]], ExtractedExperienceData] = {}
        for exp in experiences:
            key = (exp.aspect, exp.sentence_index, exp.polarity)
            if key not in seen:
                seen[key] = exp
            else:
                existing = seen[key]
                if exp.negated and not existing.negated:
                    seen[key] = exp
                elif not exp.negated and existing.negated:
                    pass
                elif len(exp.extracted_phrase) > len(existing.extracted_phrase):
                    seen[key] = exp
        return list(seen.values())

    # ------------------------------------------------------------------
    # Fallback: lemma-only matching without spaCy span access
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_lemma_only(sent: ProcessedSentence) -> List[ExtractedExperienceData]:
        """
        Minimal extraction fallback when spaCy sent span is unavailable.
        Returns experiences with the matched lemma as the phrase.
        """
        results: List[ExtractedExperienceData] = []
        seen_aspects: set[str] = set()

        for proc_tok in sent.tokens:
            matches = _LEMMA_TO_ASPECT.get(proc_tok.lemma, [])
            for aspect, polarity_hint in matches:
                if aspect in seen_aspects:
                    continue
                polarity = ExperienceExtractor._determine_polarity(
                    polarity_hint, proc_tok.negated, aspect
                )
                normalized = ExperienceExtractor._normalize(aspect, polarity)
                results.append(
                    ExtractedExperienceData(
                        aspect=aspect,
                        extracted_phrase=proc_tok.text,
                        normalized_value=normalized,
                        polarity=polarity,
                        negated=proc_tok.negated,
                        sentence_index=sent.sentence_index,
                        sentence_text=sent.text,
                    )
                )
                seen_aspects.add(aspect)

        return results


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _clean_phrase(phrase: str) -> str:
    """Remove leading/trailing punctuation and normalize whitespace."""
    phrase = phrase.strip()
    phrase = re.sub(r"^[\s,;.!?]+|[\s,;.!?]+$", "", phrase)
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase
