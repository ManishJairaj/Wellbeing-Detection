# Wellbeing Detective 🔍
### An NLP-Based Personal Wellbeing Experience and Hidden Pattern Discovery System

Wellbeing Detective is a local-first personal reflection and natural language analysis system. It processes unstructured daily journal entries, extracts semantic experiences across multiple wellbeing dimensions, connects recurring observations across time, and discovers hidden patterns without relying on paid APIs or external AI servers.

---

## Key Features
- **Linguistic Preprocessing & Negation Scope Analysis**: Dependency-tree based negation tracking prevents false inferences (e.g. *"I wasn't stressed"* correctly classified as low stress).
- **Aspect-Level Experience Extraction**: Analyzes 8 dimensions: Sleep, Stress, Energy, Concentration, Physical Activity, Mood, Academic/Workload, and Nutrition.
- **Local Neural Intelligence**:
  - `en_core_web_sm` (spaCy) for dependency parsing and morphology.
  - `all-MiniLM-L6-v2` (Sentence Transformers) for 384-dimensional dense semantic embeddings.
  - `j-hartmann/emotion-english-distilroberta-base` for 7-class emotion classification with dynamic VADER fallback.
- **Academic Pattern Discovery**: Association rule mining (support, confidence, lift) and temporal lag correlation with strict evidence thresholds ($N \ge 10$) to prevent spurious discoveries.
- **Privacy Guaranteed**: Fully on-device inference with SQLite storage and vector persistence.

---

## Installation & Setup

### Prerequisites
- macOS, Linux, or Windows with **Python 3.11** installed.
- 8GB+ RAM (16GB+ recommended).

### 1. Create Virtual Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Run Application
```bash
python run.py
```
Open your browser at `http://localhost:8000` to access the Wellbeing Detective interface.

---

## Running Test Suite
```bash
pytest tests/ -v
```
