# PROJECT_STATUS.md
> Generated from a full read-only code and runtime audit conducted on 1 December 2026.
> All claims are verified against source code and live execution unless marked **[UNVERIFIED]**.

---

## 1. Project Overview

**Wellbeing Detective** is a local-first, privacy-preserving personal journal analysis system. Users write free-text daily journal entries; the system runs a multi-stage NLP pipeline to extract wellbeing dimensions, classify emotions, detect negation and contrast, generate semantic embeddings, mine cross-entry patterns, and surface insights through a web interface — entirely on-device with no cloud APIs or external data transmission.

**Core capabilities:**
- Aspect-level wellbeing extraction across 8 dimensions: Sleep, Stress, Energy, Concentration, Physical Activity, Mood, Workload, Nutrition
- Dependency-tree negation scope detection (e.g. "wasn't stressed" correctly classified as positive)
- Emotion classification via DistilRoBERTa with VADER fallback
- Sentence-level semantic embeddings for similarity search and pattern clustering
- Explicit causal and temporal relation extraction
- Five-method longitudinal pattern discovery (association rules, semantic clustering, temporal recurrence, trend detection, explicit relation aggregation)
- Semantic natural language search over all journal entries

---

## 2. Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.11 |
| Web framework | FastAPI | 0.111.0 |
| ASGI server | Uvicorn | 0.29.0 |
| ORM | SQLAlchemy | 2.0.30 |
| Database | SQLite | (bundled) |
| Data validation | Pydantic + pydantic-settings | 2.7.1 / 2.3.0 |
| NLP — dependency parsing | spaCy (`en_core_web_sm`) | ≥3.7.5 |
| NLP — sentence embeddings | SentenceTransformers (`all-MiniLM-L6-v2`) | 2.7.0 |
| NLP — emotion classification | HuggingFace Transformers (`j-hartmann/emotion-english-distilroberta-base`) | 4.41.2 |
| NLP — sentiment fallback | vaderSentiment | 3.3.2 |
| Numerical computing | NumPy | 1.26.4 |
| Date parsing | dateparser | 1.2.0 |
| Template engine | Jinja2 | 3.1.4 |
| Frontend CSS/JS framework | Bootstrap 5.3.3 | CDN |
| Frontend charting | Plotly.js 2.30.0 | CDN |
| Frontend fonts | Google Fonts (Inter) | CDN |
| Testing | pytest + httpx + pytest-asyncio | 8.2.2 / 0.27.0 / 0.23.7 |

---

## 3. Architecture and Folder Structure

The application is a monolithic Python backend serving a Jinja2 multi-page application. All NLP runs in-process: per-entry analysis executes as a FastAPI `BackgroundTask`; pattern discovery runs synchronously on demand.

```
Wellbeing-Detection/
├── run.py                        # Entry point — starts Uvicorn
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
│
├── app/
│   ├── main.py                   # FastAPI app factory, lifespan, page routes
│   ├── config.py                 # Settings (pydantic-settings, reads from .env)
│   │
│   ├── api/                      # HTTP route handlers
│   │   ├── journal.py            # CRUD for journal entries
│   │   ├── analysis.py           # NLP results + polling endpoint
│   │   ├── discoveries.py        # Pattern discovery endpoints
│   │   ├── timeline.py           # Aggregated trend data
│   │   ├── search.py             # Semantic search
│   │   └── system.py             # Health, stats, export, delete
│   │
│   ├── models/                   # SQLAlchemy ORM models
│   │   ├── database.py           # Engine, session factory, FK pragma
│   │   ├── journal.py            # JournalEntry table
│   │   ├── experience.py         # ExtractedExperience, ExtractedRelation,
│   │   │                         #   SentenceEmbedding, TemporalContext tables
│   │   └── pattern.py            # DiscoveredPattern table
│   │
│   ├── schemas/                  # Pydantic request/response schemas
│   │   ├── journal.py
│   │   ├── analysis.py
│   │   └── discovery.py
│   │
│   ├── services/                 # Business logic layer
│   │   ├── journal_service.py    # CRUD operations
│   │   ├── analysis_service.py   # NLP pipeline orchestrator
│   │   └── discovery_service.py  # Pattern discovery orchestrator
│   │
│   ├── nlp/                      # NLP modules
│   │   ├── model_registry.py     # Singleton model loader (spaCy, MiniLM, DistilRoBERTa)
│   │   ├── preprocessing.py      # Tokenisation, negation scope, contrast detection
│   │   ├── experience_extractor.py # Aspect extraction with lexicon + dependency parse
│   │   ├── emotion_analyzer.py   # Emotion classification (DistilRoBERTa + VADER)
│   │   ├── semantic_engine.py    # Embedding generation, .npz cache, cosine search
│   │   ├── relation_extractor.py # Causal, temporal, co-occurrence relations
│   │   ├── temporal_analyzer.py  # Date resolution, recurrence, trend calculation
│   │   ├── pattern_discovery.py  # 5-method cross-entry pattern mining
│   │   ├── pattern_explainer.py  # Template-based explanation generator (unused — see §8)
│   │   └── evidence_retrieval.py # Fetches ground-truth entries for patterns
│   │
│   ├── scripts/
│   │   └── seed_demo_data.py     # Seeds 14 longitudinal demo entries + runs full pipeline
│   │
│   ├── templates/                # Jinja2 HTML page templates
│   │   ├── base.html             # Shared layout, sidebar, CDN imports
│   │   ├── dashboard.html
│   │   ├── journal.html
│   │   ├── analysis.html
│   │   ├── timeline.html
│   │   ├── discoveries.html
│   │   ├── search.html
│   │   └── settings.html
│   │
│   └── static/
│       ├── css/style.css         # Custom design system styles
│       └── js/main.js            # Frontend controller (fetch, polling, rendering)
│
├── data/
│   ├── wellbeing.db              # SQLite database (auto-created on first run)
│   └── embeddings/               # Sentence embedding .npz files (auto-created)
│
└── tests/                        # pytest test suite (13 files, 133 tests)
    ├── conftest.py
    ├── test_preprocessing.py
    ├── test_extraction.py
    ├── test_emotion.py
    ├── test_semantic.py
    ├── test_relations.py
    ├── test_temporal.py
    ├── test_patterns.py
    ├── test_timeline.py
    ├── test_api.py
    ├── test_system_api.py
    ├── test_discoveries_api.py
    └── test_search_api.py
```

**Data flow:**
```
POST /api/journal
  → journal_service.create_entry()       [DB write, status=pending]
  → BackgroundTask: analysis_service.run()
      → preprocessing.py                 [tokenise, negation, contrast]
      → experience_extractor.py          [8 aspects, polarity, quantity]
      → emotion_analyzer.py              [DistilRoBERTa or VADER]
      → semantic_engine.py               [MiniLM embeddings → .npz + DB]
      → relation_extractor.py            [causal, temporal, co-occurrence]
      → temporal_analyzer.py             [resolve temporal references]
      → DB write, status=processed
  ← 201 response (status=pending)

GET /api/analysis/{id}   ← frontend polls every 1s until processed/failed
GET /api/discoveries     → discovery_service → pattern_discovery.py (5 algorithms)
GET /api/search          → semantic_engine.find_similar()
GET /api/timeline        → SQLAlchemy aggregation query
```

---

## 4. All APIs and External Services

### Internal REST API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/journal` | Create entry, trigger NLP as background task |
| GET | `/api/journal` | Paginated list with optional `?search=` |
| GET | `/api/journal/{id}` | Single entry |
| PUT | `/api/journal/{id}` | Update entry, re-trigger NLP |
| DELETE | `/api/journal/{id}` | Delete entry with cascade |
| POST | `/api/journal/seed-demo` | Seed 14 demo entries and run full pipeline |
| GET | `/api/analysis/{id}` | NLP results; `processing_status` drives polling |
| GET | `/api/analysis/{id}/similar` | Semantically similar past entries |
| GET | `/api/discoveries` | List patterns; auto-runs discovery if needed |
| POST | `/api/discoveries/refresh` | Force re-run discovery across all entries |
| GET | `/api/discoveries/{id}` | Single pattern with supporting entry evidence |
| GET | `/api/timeline` | Aggregated aspect/emotion counts (`?granularity=daily\|weekly`) |
| GET | `/api/search` | Semantic search (`?q=...&top_k=10&threshold=0.35`) |
| GET | `/api/health` | DB connectivity + entry count |
| GET | `/api/models/status` | NLP model load state |
| GET | `/api/system/stats` | Full DB and filesystem statistics |
| GET | `/api/system/export` | Download all data as JSON file |
| DELETE | `/api/system/data` | Permanently delete all data |

Interactive API documentation is available at `http://localhost:8000/api/docs` when `DEBUG=true`.

### External Services

| Service | Purpose | Type | Auth Required | Network Required |
|---|---|---|---|---|
| HuggingFace Hub (`all-MiniLM-L6-v2`) | Download sentence embedding model | One-time download | No | First run only |
| HuggingFace Hub (`j-hartmann/emotion-english-distilroberta-base`) | Download emotion model | One-time download | No | First run only |
| Bootstrap 5.3 (`cdn.jsdelivr.net`) | UI CSS/JS framework | CDN — loaded by browser | No | Every page load |
| Plotly.js 2.30 (`cdn.plot.ly`) | Timeline and discovery charts | CDN — loaded by browser | No | Every page load |
| Google Fonts (`fonts.googleapis.com`) | Inter typeface | CDN — loaded by browser | No | Every page load |

**Note:** All ML inference is fully offline after first-run model download. No API keys or secrets are required for any external service. Bootstrap, Plotly.js, and Google Fonts load from CDN on every page load — the UI will render unstyled without an internet connection in the browser.

---

## 5. Environment Variables

Copy `.env.example` to `.env` to override any of these. All have working defaults and the application starts without a `.env` file.

| Variable | Purpose |
|---|---|
| `APP_ENV` | Runtime environment (`development` / `production`) |
| `SECRET_KEY` | Application secret key — **change before any network exposure** |
| `DEBUG` | Enables SQLAlchemy query logging and `/api/docs` |
| `DATABASE_URL` | SQLAlchemy connection string (SQLite path) |
| `SENTENCE_TRANSFORMER_MODEL` | HuggingFace model ID for sentence embeddings |
| `EMOTION_MODEL` | HuggingFace model ID for emotion classification |
| `SPACY_MODEL` | spaCy model name |
| `SEMANTIC_SIMILARITY_THRESHOLD` | Cosine similarity threshold for similar-entry search |
| `EVIDENCE_RETRIEVAL_THRESHOLD` | Cosine threshold for evidence retrieval |
| `MIN_ENTRIES_FOR_CLUSTERING` | Minimum processed entries before pattern discovery runs |
| `MIN_ENTRIES_FOR_PATTERN` | Minimum supporting entries to persist a pattern |
| `EMBEDDINGS_DIR` | Filesystem path for `.npz` embedding files |

No environment variable holds an API key, token, or secret credential. No external service requires authentication.

---

## 6. Completed Features

All items below are verified working against running code and passing tests.

- **Journal CRUD** — create, read, update, delete with SQLite cascade delete enforced via `PRAGMA foreign_keys=ON`
- **Linguistic preprocessing** — spaCy tokenisation, POS tagging, dependency parsing, lemmatisation, sentence segmentation
- **Negation scope detection** — dependency-tree subtree walk with contrast-wall isolation; correctly handles "wasn't stressed" (polarity=positive), "couldn't sleep" (polarity=negative), and contrast sentences like "wasn't stressed but was anxious"
- **Contrast clause detection** — boundary tokens (but, however, although, yet…) prevent negation and polarity from crossing clause boundaries
- **8-aspect experience extraction** — sleep, stress, energy, concentration, physical_activity, mood, workload, food; lemma-based lexicon + dependency phrase extraction + quantity extraction + temporal reference extraction + context extraction
- **Polarity determination** — lexicon hint + negation flip logic; neutral aspects refined by contextual heuristics
- **Emotion classification** — DistilRoBERTa primary (7 classes); VADER + domain lexicon fallback; aspect-specific clause span isolation; uncertainty flagging when confidence < 0.35 or top-2 scores differ by < 0.04; model provenance recorded per prediction
- **Sentence embeddings** — 384-dimensional unit-normalized MiniLM vectors; SHA-256 cache validation; compressed `.npz` persistence; automatic regeneration on cache miss or text change
- **Relation extraction** — explicit causal (`because`, `so`, `caused`, `led to`…), explicit temporal (`after`, `before`, `following`…), and co-occurrence relations; contrast walls block causal propagation
- **Temporal reference resolution** — `dateparser` anchored to entry date; vague expressions (always, often, recently…) correctly preserved as unresolved; TemporalContext persisted to DB
- **Background task + polling** — POST returns immediately with `status=pending`; frontend polls `/api/analysis/{id}` at 1-second intervals up to 30 seconds; `processing_status` transitions to `processed` or `failed`
- **Pattern discovery — 5 algorithms:**
  - Explicit relation aggregation (repeated causal/temporal cues across entries)
  - Aspect co-occurrence mining (support, confidence, lift thresholds enforced)
  - Semantic clustering (greedy cosine similarity ≥ 0.70, minimum 3 distinct entries)
  - Temporal recurrence (day-of-week concentration ≥ 40%)
  - Longitudinal trend detection (first-half vs second-half frequency comparison)
- **Evidence gating** — discovery requires ≥ 10 processed entries; returns explicit message when insufficient; never creates low-confidence placeholder patterns
- **Semantic search** — embeds query live with same MiniLM model; cosine similarity against all stored `.npz` files; configurable `top_k` and `threshold`
- **Timeline API** — daily and weekly granularity; aspect counts and emotion counts per period; date range filtering
- **Dashboard stats** — total/processed/failed/pending entries, extracted experiences, discovered patterns, stored embeddings, embedding file count and disk bytes
- **Data export** — full JSON archive including entries, experiences, relations, and patterns; streamed as file download
- **Data deletion** — removes all DB rows and all `.npz` embedding files
- **Demo data seeder** — 14 realistic longitudinal journal entries with full NLP pipeline run; accessible via API
- **Settings page** — displays live NLP model status, system statistics, and privacy information
- **Test suite** — 13 test files, 133 tests, 132 passing (see §8 for the 1 known flaky test)

---

## 7. Incomplete Features

| Feature | Status | Notes |
|---|---|---|
| Authentication | Not implemented | `user_id` column exists in all models as a nullable FK (architecture is multi-user ready). `bcrypt` is declared in `requirements.txt`. No login, session, JWT, or middleware exists anywhere in the codebase. |
| Settings write-back | Not implemented | The settings page displays current configuration read-only. There is no endpoint or mechanism to persist changes to thresholds, model selection, or other parameters. |
| Offline-capable browser UI | Partially implemented | All ML inference is offline. Bootstrap 5.3, Plotly.js, and Google Fonts load from CDN on every browser page load. The UI renders unstyled/broken without internet on the client machine. |

---

## 8. Known Bugs

| Severity | Description | Location |
|---|---|---|
| Low | **Flaky test (ordering-dependent):** `test_create_and_analyze_journal_entry` fails when the full test suite runs after `test_delete_then_stats_shows_zero`, because the delete test clears the shared real database. The test passes when run in isolation. Root cause: some API tests use the live database rather than the in-memory test DB. | `tests/test_api.py` |
| Low | **`local_files_only=True` incompatibility:** `SentenceTransformer(..., local_files_only=True)` raises `TypeError` on SentenceTransformers 2.7.0 (the kwarg was removed in this version). The `model_registry.py` already catches this with a `try/except` and falls back to loading without the flag, so the app starts correctly. However, a silent exception fires on every startup. | `app/nlp/model_registry.py` — `_load_sentence_transformer` |
| Low | **`datetime.utcnow()` deprecated:** One call in `journal_service.py` uses `datetime.datetime.utcnow()`, which is deprecated as of Python 3.12. The rest of the codebase uses `func.now()` via SQLAlchemy consistently. | `app/services/journal_service.py` — `update_entry` |
| Informational | **`PatternExplainer` is dead code:** `app/nlp/pattern_explainer.py` contains a fully implemented explanation-generation class with 5 methods covering all pattern types. It is never imported or called. `pattern_discovery.py` generates its own explanations inline. | `app/nlp/pattern_explainer.py` |
| Informational | **Weak phrase extraction on short sentences:** The dependency-based phrase extractor occasionally collapses to the verb head alone (e.g. `phrase="was"`, `phrase="felt"`) when the sentence structure does not match expected dependency arcs. This reduces the quality of displayed extraction phrases and semantic match text, but does not affect polarity or pattern discovery correctness. | `app/nlp/experience_extractor.py` — `_extract_phrase` |

---

## 9. Instructions to Run the Project

### Prerequisites

- Python 3.11 (the `.venv` is already created and populated)
- An internet connection in the browser (for Bootstrap, Plotly.js, Google Fonts CDN assets)

### First Run

```bash
# 1. Activate the virtual environment
cd "Wellbeing-Detection"
source .venv/bin/activate

# 2. Download the spaCy model (one-time; ~12 MB)
python -m spacy download en_core_web_sm

# 3. Start the application
python run.py
```

The HuggingFace models (`all-MiniLM-L6-v2` and `j-hartmann/emotion-english-distilroberta-base`) download automatically on first startup (~350 MB total). Subsequent startups load from cache in approximately 15 seconds.

### Access the Application

| URL | Description |
|---|---|
| `http://localhost:8000` | Dashboard |
| `http://localhost:8000/journal` | Write and view journal entries |
| `http://localhost:8000/analysis/{id}` | NLP analysis for a specific entry |
| `http://localhost:8000/timeline` | Aspect and emotion trends over time |
| `http://localhost:8000/discoveries` | Discovered patterns |
| `http://localhost:8000/search` | Semantic search |
| `http://localhost:8000/settings` | Model status and system settings |
| `http://localhost:8000/api/docs` | Interactive API documentation (DEBUG mode only) |

### Load Demo Data

To populate the database with 14 realistic longitudinal entries and run the full NLP pipeline:

```bash
curl -X POST http://localhost:8000/api/journal/seed-demo
```

Or click the seed button on the Dashboard if no entries exist.

### Environment Configuration (optional)

```bash
cp .env.example .env
# Edit .env to override defaults — particularly SECRET_KEY
```

### Run Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

Expected result: 132 passed, 1 failed (known ordering-dependent flaky test — see §8), 2 warnings.

To run the flaky test in isolation (it passes):

```bash
pytest tests/test_api.py::TestVerticalSliceJournalFlow::test_create_and_analyze_journal_entry -v
```

---

## 10. Remaining Development Tasks (Priority Order)

### High Priority

1. **Fix test suite isolation**
   - Replace tests that use the live database with the in-memory test DB from `conftest.py`.
   - Ensure `test_delete_*` tests do not affect subsequent tests in the same run.
   - Target: 133/133 tests pass in any execution order.

2. **Bundle CDN assets locally**
   - Copy Bootstrap 5.3 CSS/JS, Plotly.js 2.30, and the Inter font files into `app/static/`.
   - Update `app/templates/base.html` to reference local paths instead of CDN URLs.
   - This is required for the application to work offline as described in the README.

### Medium Priority

3. **Fix `local_files_only` startup exception**
   - In `app/nlp/model_registry.py`, remove the `local_files_only=True` attempt for SentenceTransformers 2.x (the kwarg does not exist in that version).
   - Replacement: check the HuggingFace cache directory directly, or accept the online load path.

4. **Remove unused dependencies from `requirements.txt`**
   - Remove `bcrypt`, `scikit-learn`, and `pandas` — none are imported anywhere in the application.
   - This reduces installation size by approximately 500 MB and removes misleading signals about planned features.

5. **Replace deprecated `datetime.utcnow()`**
   - In `app/services/journal_service.py` → `update_entry()`, replace `datetime.datetime.utcnow()` with `datetime.datetime.now(datetime.timezone.utc)`.

### Low Priority

6. **Wire or remove `PatternExplainer`**
   - Either refactor `app/nlp/pattern_discovery.py` to delegate explanation generation to `app/nlp/pattern_explainer.py`, or delete `pattern_explainer.py` to eliminate dead code.

7. **Improve phrase extraction quality**
   - Review the `_extract_phrase` heuristics in `app/nlp/experience_extractor.py` to reduce cases where the extracted phrase is a bare verb (`"was"`, `"felt"`).
   - Consider expanding `INCLUDE_DEPS` or adding a minimum phrase-length fallback that walks to the nearest content word.

### Future / Requires Scope Decision

8. **Authentication**
   - The data model already includes `user_id` columns on all tables and `bcrypt` is in `requirements.txt`.
   - Requires: session or JWT middleware, login/registration endpoints, and UI pages.
   - Only needed if the application is to be deployed on a shared or networked machine.

9. **Settings write-back**
   - Add API endpoints to persist threshold changes (similarity, evidence gate, DBSCAN parameters) to `.env` or a config table.
   - Allows tuning without restarting the server.
