# Project Workflow

## End-to-End Execution Flow
1. **User submits journal entry** (`POST /api/journal`): Saved to SQLite with `processing_status="pending"`.
2. **Background Analysis** (`AnalysisService.run`):
   - Verifies explicit user consent (`PrivacyConsent`).
   - Calls `LLMExtractor.extract()` -> `GeminiClient.analyze_journal()` -> `LLMOutputValidator.validate()`.
   - Clears any prior derived rows for idempotency.
   - Persists `ExtractedExperience` (`emotion_model_used="gemini"`, `validation_status="validated"`), `TemporalContext` (via `dateparser`), `ExtractedRelation` (explicit + `co_occurrence`), and `SentenceEmbedding` (via `all-MiniLM-L6-v2` `.npz` cache).
   - Marks `processing_status="processed"` (or `"failed"` on error, preserving the entry).
3. **Frontend Polling** (`GET /api/analysis/{id}`): Renders validated experiences, negation/uncertainty badges, relations, and similar entries.
4. **Pattern Discovery** (`GET /api/discoveries`): Runs local statistical algorithms when `>= 10` processed entries exist and retrieves ground-truth supporting entries via `EvidenceRetrievalService`.

## Running the Application
```bash
.venv/bin/python run.py
```
Visit `http://localhost:8000`.
