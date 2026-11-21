"""
Text Preprocessing Module — Wellbeing Detective NLP Pipeline

This module performs all foundational linguistic analysis on a raw journal
entry string. Its output — a ProcessedEntry — is consumed by every downstream
NLP module (experience_extractor, relation_extractor, temporal_analyzer, etc.).

═══════════════════════════════════════════════════════════════════════════════
 NEGATION DETECTION  (the most critical correctness requirement)
═══════════════════════════════════════════════════════════════════════════════

Wellbeing analysis lives or dies on negation. "I wasn't stressed" must NOT
be classified as a stress experience. This module implements scope-aware
negation detection using the spaCy dependency tree.

Algorithm:
  1. Walk every token in the sentence.
  2. If a token is a negation trigger (dep_=="neg", text in NEGATION_WORDS,
     or text ends with "n't"), locate its HEAD in the dependency tree.
  3. Walk the ENTIRE SUBTREE of that head, marking every token as negated.
  4. STOP at sentence boundaries (never cross into a different sentence).
  5. STOP at contrast-marker boundaries (but, however, although, yet, etc.).
     Tokens on the OPPOSITE side of a contrast marker are NOT negated by
     a pre-contrast negation.

This correctly handles:
  "I wasn't stressed"
      → 'stressed' is in negation scope ✓

  "I wasn't stressed but I was anxious"
      → 'stressed' is negated; 'anxious' is NOT negated (past contrast) ✓

  "I couldn't concentrate because I was worried"
      → 'concentrate' is negated; 'worried' is positive ✓

  "I never sleep well"
      → 'sleep' and 'well' are negated ✓

═══════════════════════════════════════════════════════════════════════════════
 CONTRAST DETECTION
═══════════════════════════════════════════════════════════════════════════════

"I was happy after my morning walk, but anxious about my assignments."

The contrast boundary at 'but' ensures:
  - Clause 1 (happy, walk): positive experience
  - Clause 2 (anxious, assignments): negative experience, independent
Both experiences are preserved.

═══════════════════════════════════════════════════════════════════════════════
 OUTPUT CONTRACT
═══════════════════════════════════════════════════════════════════════════════

process(text: str) → ProcessedEntry
  .sentences: list[ProcessedSentence]
    .text: str                       original sentence text
    .sentence_index: int             0-based position in entry
    .tokens: list[ProcessedToken]    all tokens with linguistic annotations
    .negation_map: dict[int, bool]   doc-level token index → is_negated
    .contrast_boundaries: list[int]  doc-level token indices of contrast markers
    .has_contrast: bool
  .global_negation_map: dict[int, bool]  full-document negation index
  .original_text: str
  .cleaned_text: str

Each ProcessedSentence also has ._spacy_sent set (a spacy.tokens.Span)
so downstream modules can run additional dependency queries.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Linguistic constants
# ---------------------------------------------------------------------------

# Negation trigger words (all lowercase lemmas / surface forms).
# "lack" and "unable" are semantic negations — they negate their
# complement even without a grammatical negation marker.
NEGATION_WORDS: frozenset[str] = frozenset({
    "not", "never", "no", "neither", "nor", "nobody", "nothing",
    "nowhere", "hardly", "barely", "scarcely", "without", "lack",
    "lacking", "unable", "impossible", "fail", "failed", "absent",
    "absence", "none", "zero",
})

# Token surface-form patterns indicating negation contraction.
NEGATION_CONTRACTIONS: Tuple[str, ...] = ("n't",)

# Contrast markers — negation scope is NOT propagated past these tokens.
# When a sentence contains "but anxious", the token "but" acts as a wall:
# the negation before it does not reach "anxious".
CONTRAST_MARKERS: frozenset[str] = frozenset({
    "but", "however", "although", "though", "yet", "while",
    "whereas", "nevertheless", "nonetheless", "despite", "except",
    "even", "still", "instead", "rather",
})

# Causal cue words (used by relation_extractor; exposed here for reuse).
CAUSAL_CUES: frozenset[str] = frozenset({
    "because", "since", "so", "therefore", "thus", "hence",
    "consequently", "as a result", "due to", "owing to",
    "which caused", "which led", "which made", "causing",
})

# Temporal cue words (used by relation_extractor).
TEMPORAL_CUES: frozenset[str] = frozenset({
    "after", "before", "when", "while", "following", "prior",
    "then", "subsequently", "afterwards", "earlier", "later",
    "once", "until", "since",
})


# ---------------------------------------------------------------------------
# Data classes — the output contract for all downstream modules
# ---------------------------------------------------------------------------

@dataclass
class ProcessedToken:
    """Single token with full linguistic annotations and negation status."""

    text: str
    lemma: str
    pos: str               # Universal POS tag: NOUN, VERB, ADJ, ADV, …
    dep: str               # Dependency relation: nsubj, dobj, neg, advmod, …
    head_i: int            # Index of this token's syntactic head
    i: int                 # Doc-level token index (unique across the document)
    negated: bool          # True if this token falls within a negation scope
    is_contrast_marker: bool   # True if this token is a contrast boundary word
    is_negation_trigger: bool  # True if this token IS the negation word itself
    is_causal_cue: bool = False
    is_temporal_cue: bool = False


@dataclass
class ProcessedSentence:
    """
    A single sentence with all linguistic annotations.

    negation_map uses DOC-LEVEL token indices (consistent with the full document).
    contrast_boundaries uses DOC-LEVEL token indices.
    """

    text: str
    sentence_index: int
    tokens: List[ProcessedToken]
    negation_map: Dict[int, bool]       # doc_index → is_negated
    contrast_boundaries: List[int]      # doc_indices of contrast marker tokens
    has_contrast: bool
    has_causal_cue: bool = False
    has_temporal_cue: bool = False

    # Assigned by ProcessedEntry.set_doc() after construction
    _spacy_sent: object = field(default=None, repr=False, compare=False)

    def get_negated_tokens(self) -> List[ProcessedToken]:
        return [t for t in self.tokens if t.negated]

    def get_non_negated_tokens(self) -> List[ProcessedToken]:
        return [t for t in self.tokens if not t.negated]

    def get_tokens_by_pos(self, pos: str) -> List[ProcessedToken]:
        return [t for t in self.tokens if t.pos == pos]

    def is_token_negated(self, doc_index: int) -> bool:
        return self.negation_map.get(doc_index, False)


@dataclass
class ProcessedEntry:
    """
    Complete preprocessed journal entry.

    This is the primary output of the TextPreprocessor and the primary
    input to all downstream NLP modules.
    """

    original_text: str
    cleaned_text: str
    sentences: List[ProcessedSentence]
    global_negation_map: Dict[int, bool]  # across all sentences, doc-level

    # Assigned by set_doc()
    _doc: object = field(default=None, repr=False, compare=False)

    def set_doc(self, doc: object) -> None:
        """Store the spaCy Doc and distribute sentence spans."""
        self._doc = doc
        import spacy  # type: ignore[import]

        spacy_sents = list(doc.sents)  # type: ignore[attr-defined]
        for proc_sent, spacy_sent in zip(self.sentences, spacy_sents):
            proc_sent._spacy_sent = spacy_sent

    def get_doc(self) -> object:
        return self._doc

    @property
    def sentence_count(self) -> int:
        return len(self.sentences)

    def get_sentence_text(self, index: int) -> str:
        if 0 <= index < len(self.sentences):
            return self.sentences[index].text
        return ""

    def has_any_negation(self) -> bool:
        return any(self.global_negation_map.values())

    def has_any_contrast(self) -> bool:
        return any(s.has_contrast for s in self.sentences)


# ---------------------------------------------------------------------------
# TextPreprocessor
# ---------------------------------------------------------------------------

class TextPreprocessor:
    """
    Preprocesses journal entry text using spaCy.

    Instantiated once and reused (the spaCy model is loaded from ModelRegistry).
    Thread-safe for read operations after initialization.
    """

    def __init__(self) -> None:
        from app.nlp.model_registry import ModelRegistry

        self._nlp = ModelRegistry.get_spacy()
        logger.debug("TextPreprocessor initialised with spaCy model.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, text: str) -> ProcessedEntry:
        """
        Run the full preprocessing pipeline on a raw journal entry string.

        Steps:
          1. Clean and normalize text.
          2. Run spaCy pipeline (tokenize, POS, dep, lemma, sentences).
          3. Detect contrast boundaries per sentence.
          4. Detect negation scope per sentence.
          5. Build ProcessedEntry with all annotations.

        Args:
            text: Raw journal entry text from the user.

        Returns:
            ProcessedEntry with all linguistic annotations.
        """
        cleaned = self._clean_text(text)
        doc = self._nlp(cleaned)

        global_negation_map: Dict[int, bool] = {}
        processed_sentences: List[ProcessedSentence] = []

        for sent_idx, spacy_sent in enumerate(doc.sents):
            contrast_boundaries = self._find_contrast_boundaries(spacy_sent)
            contrast_set = set(contrast_boundaries)

            negation_map = self._detect_negation_scope(spacy_sent, contrast_set)
            global_negation_map.update(negation_map)

            has_causal = any(
                tok.text.lower() in CAUSAL_CUES for tok in spacy_sent
            )
            has_temporal = any(
                tok.text.lower() in TEMPORAL_CUES for tok in spacy_sent
            )

            tokens = [
                ProcessedToken(
                    text=tok.text,
                    lemma=tok.lemma_.lower(),
                    pos=tok.pos_,
                    dep=tok.dep_,
                    head_i=tok.head.i,
                    i=tok.i,
                    negated=negation_map.get(tok.i, False),
                    is_contrast_marker=tok.i in contrast_set,
                    is_negation_trigger=self._is_negation_trigger(tok),
                    is_causal_cue=tok.text.lower() in CAUSAL_CUES,
                    is_temporal_cue=tok.text.lower() in TEMPORAL_CUES,
                )
                for tok in spacy_sent
            ]

            processed_sentences.append(
                ProcessedSentence(
                    text=spacy_sent.text.strip(),
                    sentence_index=sent_idx,
                    tokens=tokens,
                    negation_map=negation_map,
                    contrast_boundaries=contrast_boundaries,
                    has_contrast=bool(contrast_boundaries),
                    has_causal_cue=has_causal,
                    has_temporal_cue=has_temporal,
                )
            )

        entry = ProcessedEntry(
            original_text=text,
            cleaned_text=cleaned,
            sentences=processed_sentences,
            global_negation_map=global_negation_map,
        )
        entry.set_doc(doc)
        return entry

    # ------------------------------------------------------------------
    # Text cleaning
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Normalize raw text without destroying linguistic information.

        Rules:
          - Normalize unicode whitespace and line endings to single spaces.
          - Remove leading/trailing whitespace.
          - Collapse multiple spaces into one.
          - Preserve contractions (don't → don't, wasn't → wasn't).
          - Do NOT lowercase (casing is used by spaCy NER and POS tagging).
          - Do NOT remove punctuation (dependency parsing needs it).
        """
        text = text.strip()
        # Normalize all whitespace variants to a plain space
        text = re.sub(r"[\r\n\t\u00a0\u2009\u200b]+", " ", text)
        # Collapse runs of spaces
        text = re.sub(r" {2,}", " ", text)
        # Normalize smart quotes to ASCII
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        return text

    # ------------------------------------------------------------------
    # Contrast boundary detection
    # ------------------------------------------------------------------

    @staticmethod
    def _find_contrast_boundaries(sent) -> List[int]:
        """
        Return doc-level token indices of contrast markers in this sentence.

        Contrast markers act as negation scope walls. Any negation on one side
        of a contrast marker does NOT affect tokens on the other side.
        """
        boundaries: List[int] = []
        for tok in sent:
            if tok.text.lower() in CONTRAST_MARKERS:
                boundaries.append(tok.i)
        return boundaries

    # ------------------------------------------------------------------
    # Negation scope detection (dependency-tree based)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_negation_trigger(tok) -> bool:
        """
        Return True if this token initiates a negation scope.

        Three sources of negation:
        1. Grammatical: dep_ == "neg" (spaCy labels "not", "n't", "never")
        2. Lexical: token text in NEGATION_WORDS
        3. Contraction: token text ends with "n't" (doesn't, wasn't, couldn't)
        """
        lower = tok.text.lower()
        return (
            tok.dep_ == "neg"
            or lower in NEGATION_WORDS
            or any(lower.endswith(suffix) for suffix in NEGATION_CONTRACTIONS)
        )

    @staticmethod
    def _get_contrast_wall(
        trigger_i: int,
        contrast_set: set[int],
        sent_start: int,
        sent_end: int,
    ) -> Tuple[int, int]:
        """
        Given a negation trigger index, return (left_wall, right_wall) —
        the doc-level index range within which negation scope is confined.

        The range is bounded by:
          - The start and end of the sentence.
          - The nearest contrast markers on either side of the trigger.

        Tokens OUTSIDE this range are not marked negated.
        """
        # Find the nearest contrast marker to the LEFT of trigger
        left_wall = sent_start
        for cidx in sorted(contrast_set):
            if cidx < trigger_i:
                left_wall = cidx + 1  # exclusive: contrast token itself not negated

        # Find the nearest contrast marker to the RIGHT of trigger
        right_wall = sent_end
        for cidx in sorted(contrast_set):
            if cidx > trigger_i:
                right_wall = cidx  # exclusive: stop before the contrast token
                break

        return left_wall, right_wall

    def _detect_negation_scope(
        self, sent, contrast_set: set[int]
    ) -> Dict[int, bool]:
        """
        Compute the negation status of every token in this sentence.

        For each negation trigger found:
          1. Identify the HEAD of the trigger in the dependency tree.
          2. Collect all tokens in the subtree of that head.
          3. Restrict those tokens to the negation wall defined by contrast
             markers (so negation doesn't cross "but", "however", etc.).
          4. Mark each qualifying token as negated.

        Args:
            sent:         A spaCy Span representing one sentence.
            contrast_set: Set of doc-level indices of contrast markers.

        Returns:
            Dict mapping doc-level token index → True (negated).
            Tokens absent from the dict are NOT negated.
        """
        negation_map: Dict[int, bool] = {}

        sent_start = sent.start
        sent_end = sent.end

        for tok in sent:
            if not self._is_negation_trigger(tok):
                continue

            # Find the head of this negation trigger
            head = tok.head

            # Determine scope walls imposed by contrast markers
            left_wall, right_wall = self._get_contrast_wall(
                tok.i, contrast_set, sent_start, sent_end
            )

            # Walk the subtree of the head, mark tokens within scope walls
            for subtree_tok in head.subtree:
                # Only mark tokens within the same sentence
                if subtree_tok.i < sent_start or subtree_tok.i >= sent_end:
                    continue
                # Only mark tokens within the contrast-bounded window
                if subtree_tok.i < left_wall or subtree_tok.i >= right_wall:
                    continue
                # Do not mark the negation trigger itself as "negated"
                # (it is a syntactic marker, not an experience)
                if subtree_tok.i == tok.i:
                    continue
                negation_map[subtree_tok.i] = True

        return negation_map

    # ------------------------------------------------------------------
    # Utility — used by downstream modules
    # ------------------------------------------------------------------

    @staticmethod
    def get_phrase_text(spacy_span) -> str:
        """Return clean string from a spaCy span, stripping leading/trailing punct."""
        text = spacy_span.text.strip()
        return re.sub(r"^[\s,;.!?]+|[\s,;.!?]+$", "", text)
