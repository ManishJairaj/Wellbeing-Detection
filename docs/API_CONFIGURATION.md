# API & Environment Configuration

## Environment Variables (`.env`)
Copy `.env.example` to `.env` and configure:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_TIMEOUT_SECONDS=30.0
GEMINI_MAX_RETRIES=2
EMOTION_UNCERTAINTY_THRESHOLD=0.45
REQUIRE_LLM_CONSENT=true
```

Never commit `.env` or actual API keys to version control.

## Key API Endpoints
- `POST /api/journal` — Create entry (`processing_status="pending"`) and queue background analysis
- `GET /api/analysis/{id}` — Poll analysis status and retrieve validated experiences, relations, and similar entries
- `GET /api/search?q=...&top_k=10&threshold=0.35` — Local MiniLM semantic search
- `GET /api/discoveries` / `POST /api/discoveries/refresh` — Statistical pattern discovery (`N >= 10` gate)
- `GET /api/timeline` — Daily/weekly aspect and emotion aggregations
- `GET /api/system/consent` / `POST /api/system/consent` — Explicit Gemini API transmission consent
- `GET /api/health` / `GET /api/models/status` — System readiness (never exposes `GEMINI_API_KEY`)
- `GET /api/system/export` / `DELETE /api/system/data` — Full JSON export and permanent deletion
