# Wellbeing Detective — NLP & Statistical Pipeline

## 1. Sentence Segmentation
`LLMExtractor.split_sentences()` segments each journal entry into 0-indexed sentences using spaCy (`en_core_web_sm`) when available, with a regex fallback.

## 2. Gemini Language Understanding (`app/nlp/llm_extractor.py`)
A single structured-output request (`JournalLLMAnalysis`) extracts:
- **8 Permitted Aspects**: `sleep`, `stress`, `energy`, `concentration`, `physical_activity`, `mood`, `workload`, `food`
- **Polarity & Negation**: `positive`, `negative`, `neutral` with `negated: bool`
- **Contrast Awareness**: Independent clause interpretation across `but`, `however`, `although`, `though`, `yet`, `while`, `whereas`, `despite`
- **Aspect-Specific Emotion**: `anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`, or `uncertain`
- **Temporal References & Quantities**: Raw expressions without inventing dates or numbers
- **Explicit Relations**: `explicit_causal` (e.g., `because`, `due to`) and `explicit_temporal` (e.g., `after`, `before`)

## 3. Python Validation Layer (`app/nlp/llm_validator.py`)
Every record is independently verified before database persistence:
- Pydantic v2 schema & enum enforcement
- `sentence_index` bounds check
- Grounding check (`evidence_text` / `extracted_phrase` against the actual sentence)
- Emotion uncertainty enforcement (`emotion_confidence < EMOTION_UNCERTAINTY_THRESHOLD` -> `uncertain`)
- Explicit relation cue verification & contrast-boundary protection

## 4. Local Temporal Resolution (`app/nlp/temporal_analyzer.py`)
`dateparser` resolves concrete relative expressions (`yesterday`, `last night`, `two days ago`) anchored to `entry_date`. Vague expressions (`sometimes`, `always`, `often`) remain unresolved (`resolved=False`, `anchor_date=None`).

## 5. Local Sentence Embeddings (`app/nlp/semantic_engine.py`)
`sentence-transformers/all-MiniLM-L6-v2` generates 384-dimensional float32 L2-normalized vectors cached as compressed `.npz` files with SHA-256 hash verification.

## 6. Statistical Pattern Discovery (`app/nlp/pattern_discovery.py`)
Runs locally across processed entries when `N >= 10` (`MIN_ENTRIES_FOR_DISCOVERY`):
1. Explicit Relations Aggregation (`>= 2` entries)
2. Association Rule Mining (`MIN_ASSOCIATION_COUNT = 3`, `MIN_CONFIDENCE = 0.50`, `MIN_LIFT = 1.15`)
3. Semantic Clustering (`similarity_threshold = 0.70`, `MIN_CLUSTER_SIZE = 3`)
4. Temporal Recurrence (`min_occurrences = 3`, `concentration_threshold = 0.35`)
5. Longitudinal Trends (`min_total_mentions = 4`)
