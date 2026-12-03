# Wellbeing Detective — Evaluation

## Automated Test Suite
Automated tests use mocked Gemini responses (`tests/mock_gemini.py`) so normal `pytest` runs never make paid external API calls:

```bash
.venv/bin/pytest -q -m "not integration"
```

Optional live Gemini integration test:

```bash
RUN_GEMINI_INTEGRATION=1 GEMINI_API_KEY=your_key .venv/bin/pytest -m integration
```

## Fixed Evaluation Dataset (`app/scripts/eval_dataset.json`)
A manually labelled evaluation dataset measures:
- Aspect extraction Precision, Recall, and F1
- Polarity classification accuracy
- Negation interpretation accuracy
- Emotion classification accuracy
- Temporal resolution accuracy
- Relation extraction Precision and Recall

Run offline mock evaluation:
```bash
.venv/bin/python app/scripts/evaluate_pipeline.py --mock
```

Run live Gemini evaluation (requires `GEMINI_API_KEY`):
```bash
.venv/bin/python app/scripts/evaluate_pipeline.py
```

## Model Limitations
- LLM-generated `emotion_confidence` is a heuristic score, not a statistically calibrated probability; low-confidence or ambiguous cases are mapped to `uncertain`.
- Statistical pattern discovery requires at least 10 processed entries (`MIN_ENTRIES_FOR_DISCOVERY = 10`) and never equates statistical co-occurrence with causation.
