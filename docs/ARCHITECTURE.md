# Wellbeing Detective — System Architecture (Architecture B)

## Overview

Wellbeing Detective uses a **Hybrid Architecture (Architecture B)** combining:
1. **Cloud-Based LLM Language Understanding (Google Gemini API via `google-genai`)**: Extracts structured wellbeing experiences across 8 aspects, polarity, negation, contrast boundaries, aspect-specific emotions, temporal expressions, quantities, and explicit causal/temporal relationships.
2. **Python Validation Layer**: Independently verifies every LLM output with Pydantic v2 schemas, sentence-index bounds checking, evidence grounding, uncertainty thresholds, and relation cue verification.
3. **Local NLP & Machine Learning (`all-MiniLM-L6-v2` + `dateparser`)**: Generates 384-dimensional L2-normalized sentence embeddings for semantic search/clustering and resolves relative temporal expressions anchored to entry dates.
4. **Local Statistical Pattern Discovery**: Discovers recurring hidden patterns across longitudinal entries using explicit relation aggregation, association rule mining (Support, Confidence, Lift), semantic clustering, temporal recurrence, and longitudinal trends—strictly gated by `MIN_ENTRIES_FOR_DISCOVERY = 10`.

```mermaid
flowchart TD
    U[User Journal Entry] --> F[FastAPI Backend]
    F --> C{Explicit Consent Granted?}
    C -- No --> ERR1[Mark Failed: Consent Required]
    C -- Yes --> G[Gemini LLM API - 1 Structured Request]
    G --> V[Python Validation Layer]
    V -- Invalid / Ungrounded --> R[Bounded Retry / Reject]
    V -- Validated --> T[dateparser Temporal Resolution]
    T --> M[Local MiniLM 384-d Embeddings]
    M --> DB[(SQLite Database + .npz Cache)]
    DB --> PD[Statistical Pattern Discovery Engine]
    PD --> UI[Existing Bootstrap + Plotly Frontend]
```

## Privacy & Data Boundaries

- **External Transmission**: Only the current journal entry text and its entry date are sent to Google's Gemini API, and **only after explicit user consent** is granted via `/api/system/consent`.
- **Local Processing**: Sentence embeddings (`.npz`), SQLite storage, semantic search, and statistical pattern discovery remain 100% local.
- **No Medical Diagnosis**: Wellbeing Detective is an analytical journal system, not a medical or psychiatric diagnostic tool.
