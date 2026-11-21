# Wellbeing Detective — System Architecture

## 1. System Overview

**Wellbeing Detective** is an offline, privacy-first personal wellbeing analysis and hidden pattern discovery system. It processes unstructured natural language reflections, extracts aspect-level wellbeing experiences, tracks multi-aspect trajectories, and discovers recurring temporal and correlational relationships.

The architecture emphasizes:
1. **Strict Local Operation**: Zero telemetry, zero cloud inference, zero external API dependencies. All computation executes locally on CPU/GPU.
2. **Modular Layered Architecture**: Separation between presentation (Jinja2/Bootstrap/Plotly), application services (FastAPI/Services), computational intelligence (spaCy, Sentence Transformers, HuggingFace Transformers), and storage (SQLite, compressed `.npz` vector stores).
3. **Robust Fallbacks & Gating**: Graceful degradation (e.g., VADER fallback if DistilRoBERTa is unavailable) and minimum evidence gating ($N \ge 10$ entries) to prevent specious pattern assertions.

```
┌─────────────────────────────────────────────────────────────┐
│                      Client Browser                         │
│  Jinja2 Templates · Bootstrap 5 · Plotly.js · Vanilla ES6   │
└──────────────┬──────────────────────────────▲───────────────┘
               │ HTTP Requests                │ HTML / JSON
               ▼                              │
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Application                     │
│  Routers: /api/journal, /api/analysis, /api/discoveries,    │
│           /api/timeline, /api/search, /api/system           │
└──────────────┬──────────────────────────────▲───────────────┘
               │                              │
       ┌───────┴──────────────┐       ┌───────┴──────────────┐
       ▼                      ▼       │                      ▲
┌──────────────┐      ┌──────────────┐│                      │
│ Service Layer│      │Model Registry││                      │
│ - Journal    │      │- spaCy       ││                      │
│ - Analysis   │      │- MiniLM-L6-v2││                      │
│ - Discovery  │      │- DistilRoBERT││                      │
└──────┬───────┘      └──────┬───────┘│                      │
       │                     │        │                      │
       ▼                     ▼        │                      │
┌──────────────┐      ┌──────────────┐│                      │
│  NLP Engine  │      │Persistence   ││                      │
│ - Preprocess │      │- SQLite DB   ├┘                      │
│ - Extraction │      │  (Foreign    │                       │
│ - Emotion    │      │   Keys ON)   │                       │
│ - Semantic   │      │- Vector Index│                       │
│ - Relations  │      │  (.npz files)│                       │
│ - Patterns   │      └──────────────┘                       │
└──────────────┘                                             │
```

---

## 2. Core Modules & Component Architecture

### A. Model Registry (`app/nlp/model_registry.py`)
- **Singleton Lifecycle Pattern**: Models are loaded once at startup during the FastAPI lifespan hook to prevent repeated model instantiation.
- **Eager Loading**:
  - `en_core_web_sm` (spaCy): Tokenization, POS tagging, dependency parsing, lemmatization.
  - `sentence-transformers/all-MiniLM-L6-v2`: 384-dimensional dense sentence embeddings.
  - `j-hartmann/emotion-english-distilroberta-base`: 7-class emotion classification.
- **Dynamic Emotion Fallback**: If the DistilRoBERTa transformer fails to load (due to memory, offline cache, or corrupt weights), the system flags `emotion_fallback_active = True` and transparently routes through VADER sentiment analysis + emotion lexicon mapping.

### B. NLP Pipeline
1. **Linguistic Preprocessing (`preprocessing.py`)**:
   - Sentence boundary detection and clause-level contrast splitting (`but`, `however`, `although`, `yet`).
   - Dependency-guided negation scope tracking (binding negation triggers `not`, `never`, `unable`, `n't` to syntactic subtrees without leaking across clause boundaries).
2. **Aspect-Level Experience Extraction (`experience_extractor.py`)**:
   - 8 wellbeing dimensions: `sleep`, `stress`, `energy`, `concentration`, `physical_activity`, `mood`, `workload`, `food`.
   - Polarity detection with negation inversion (e.g., *"not tired"* $\rightarrow$ positive energy).
   - Quantity extraction (e.g., *"slept for 5 hours"* $\rightarrow$ `quantity: "5 hours"`, `normalized_value: 5.0`).
3. **Emotion Classifier (`emotion_analyzer.py`)**:
   - Classifies aspect-specific spans rather than attributing whole-entry emotion indiscriminately.
   - Outputs confidence scores and models provenance.
4. **Semantic Engine (`semantic_engine.py`)**:
   - Computes 384-dimensional sentence vectors.
   - SHA-256 cache integrity verification.
   - Persists normalized embeddings to compressed `.npz` files under `data/embeddings/`.
5. **Relation Extractor (`relation_extractor.py`)**:
   - Differentiates explicit causal relations (`because`, `due to`, `resulted in`), explicit temporal sequences (`before`, `after`, `then`), and co-occurrences.
6. **Temporal Analyzer (`temporal_analyzer.py`)**:
   - Resolves relative temporal markers anchored to journal entry dates (`yesterday`, `last night`, `today`).
   - Weekly/daily aggregations and recurrence pattern detection.
7. **Pattern Discovery Engine (`pattern_discovery.py`)**:
   - Association Rule Mining (support, confidence, lift) on co-occurrences.
   - Temporal lag correlation across consecutive days ($T \rightarrow T+1$).
   - Semantic clustering across historical experiences using DBSCAN / K-Means.
   - Strict gating: reports insufficient evidence if $N < 10$ processed entries exist.

---

## 3. Database Schema & Persistence

The relational database is implemented in **SQLite 3** via **SQLAlchemy 2.0 ORM** with mandatory foreign-key enforcement (`PRAGMA foreign_keys=ON`).

### Entity Relationship Model

1. **`journal_entries`**
   - `id`: Integer Primary Key
   - `entry_date`: Date
   - `entry_text`: Text
   - `processing_status`: Enum (`pending`, `processed`, `failed`)
   - `processing_error`: Text (nullable)
   - `is_demo`: Boolean
   - `created_at`, `updated_at`: DateTime

2. **`extracted_experiences`**
   - `id`: Integer Primary Key
   - `entry_id`: Foreign Key (`journal_entries.id`, `ON DELETE CASCADE`)
   - `aspect`: String (e.g., `sleep`, `stress`, `energy`)
   - `extracted_phrase`: Text
   - `sentence_index`: Integer
   - `sentence_text`: Text
   - `negated`: Boolean
   - `polarity`: String (`positive`, `negative`, `neutral`)
   - `emotion`: String (`joy`, `sadness`, `fear`, `anger`, `disgust`, `surprise`, `neutral`, `uncertain`)
   - `emotion_confidence`: Float
   - `quantity`: String (nullable)
   - `normalized_value`: Float (nullable)

3. **`extracted_relations`**
   - `id`: Integer Primary Key
   - `entry_id`: Foreign Key (`journal_entries.id`, `ON DELETE CASCADE`)
   - `source_aspect`: String
   - `target_aspect`: String
   - `relation_type`: String (`explicit_causal`, `explicit_temporal`, `co_occurrence`)
   - `cue_word`: String (nullable)
   - `source_phrase`: Text
   - `target_phrase`: Text
   - `sentence_index`: Integer

4. **`sentence_embeddings`**
   - `id`: Integer Primary Key
   - `entry_id`: Foreign Key (`journal_entries.id`, `ON DELETE CASCADE`)
   - `sentence_index`: Integer
   - `sentence_text`: Text
   - `embedding_path`: String (path to `.npz` file)
   - `text_hash`: String (SHA-256)

5. **`temporal_contexts`**
   - `id`: Integer Primary Key
   - `experience_id`: Foreign Key (`extracted_experiences.id`, `ON DELETE CASCADE`)
   - `raw_expression`: String
   - `resolved_date`: Date (nullable)
   - `resolution_confidence`: Float

6. **`discovered_patterns`**
   - `id`: Integer Primary Key
   - `pattern_type`: String (`temporal_lag`, `association_rule`, `semantic_cluster`, `contradiction`, `granger_causal`)
   - `title`: String
   - `explanation`: Text
   - `supporting_entry_ids`: JSON String
   - `relevant_aspects`: JSON String
   - `evidence_type`: String
   - `evidence_count`: Integer
   - `limitations`: Text
   - `created_at`: DateTime

---

## 4. API Endpoints Specification

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Application status & SQLite connection verification |
| `GET` | `/api/models/status` | Real-time status of spaCy, SentenceTransformer, & DistilRoBERTa |
| `GET` | `/api/journal` | Paginated listing of journal entries |
| `POST` | `/api/journal` | Create journal entry and trigger background NLP analysis |
| `GET` | `/api/journal/{id}` | Retrieve individual entry details |
| `DELETE`| `/api/journal/{id}` | Delete entry (cascades to experiences, relations, and embeddings) |
| `POST` | `/api/journal/seed-demo` | Seeds 14 longitudinal entries and executes full pipeline |
| `GET` | `/api/analysis/{id}` | Structured NLP analysis results for an entry |
| `GET` | `/api/analysis/{id}/similar` | Top-$k$ semantically similar historical entries |
| `GET` | `/api/discoveries` | Retrieve discovered patterns (gated at $N \ge 10$) |
| `POST` | `/api/discoveries/refresh` | Trigger re-mining of patterns across all entries |
| `GET` | `/api/discoveries/{id}` | Detailed discovery explanation with supporting entries |
| `GET` | `/api/timeline` | Aspect & emotion longitudinal time-series (daily/weekly) |
| `GET` | `/api/search` | Dense vector semantic search against sentence embeddings |
| `GET` | `/api/system/stats` | Real-time statistics across entries, aspects, and embeddings |
| `GET` | `/api/system/export` | Downloadable JSON archive of all entries and patterns |
| `DELETE`| `/api/system/data` | Complete data wipe (DB rows + `.npz` vector files) |

---

## 5. Security & Privacy Model

- **Zero External Egress**: No telemetry, no third-party logging, and no cloud-hosted model inferences.
- **Sovereign Data Storage**: SQLite database file and `.npz` compressed embeddings remain under local user ownership.
- **Deterministic Purging**: The `/api/system/data` deletion routine executes atomic database cascading and directory traversal file unlinking to ensure no residual vector or text artifacts remain.
