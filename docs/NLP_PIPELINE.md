# Wellbeing Detective — NLP Pipeline Architecture & Evaluation

## 1. Research Overview
**Wellbeing Detective** is an NLP-driven personal wellbeing experience and pattern discovery system. The primary academic research objective is:
> *Can Natural Language Processing identify meaningful semantic relationships and recurring patterns in an individual's everyday wellbeing experiences using unstructured natural-language journal entries?*

The system rejects simplistic whole-document sentiment analysis or keyword counters in favor of a structured, multi-stage NLP pipeline.

---

## 2. Pipeline Stages

```
Raw Journal Entry Text
          │
          ▼
┌─────────────────────────────────┐
│ 1. Text Preprocessing           │
│    - Tokenization & Lemmatization│
│    - POS tagging & Dep parsing  │
│    - Contrast Boundary Detection │
│    - Negation Scope Analysis    │
└────────────────┬────────────────┘
                 │ ProcessedEntry
                 ▼
┌─────────────────────────────────┐
│ 2. Experience Extraction        │
│    - 8 Wellbeing Dimensions     │
│    - Lemma & Dependency Linking │
│    - Negation Polarity Inversion│
│    - Quantity & Temporal Parsing│
└────────────────┬────────────────┘
                 │ List[ExtractedExperienceData]
                 ▼
┌─────────────────────────────────┐
│ 3. Emotion Analysis (Stage 2)   │
│    - DistilRoBERTa 7-class      │
│    - Dynamic VADER Fallback     │
└────────────────┬────────────────┘
                 │ List[ExtractedExperience ORM]
                 ▼
┌─────────────────────────────────┐
│ 4. Semantic Similarity (Stage 2)│
│    - all-MiniLM-L6-v2 (384-dim) │
│    - Local cosine vector index  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 5. Relation Extraction (Stage 3)│
│    - Co-occurrence              │
│    - Explicit Causal Parsing    │
│    - Temporal Associations      │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 6. Pattern Discovery (Stage 3)  │
│    - Association Rule Mining    │
│    - Temporal Lag Analysis      │
│    - Insufficient Evidence Gate │
└─────────────────────────────────┘
```

---

## 3. Linguistic Grounding & The Negation Problem

A fundamental failure mode in personal health text analysis is mishandling negation:
- *"I was not stressed today"* must **not** register as a high-stress experience.
- *"I didn't sleep well"* must **not** register as positive sleep.

### Negation Algorithm:
1. Identify negation triggers (grammatical `dep_ == "neg"`, lexical triggers `not`, `never`, `unable`, and contractions `n't`).
2. Traverse the dependency tree to find the syntactic head of the negation trigger.
3. Propagate negation across the subtree governed by the head.
4. Confine the propagation within strict boundaries:
   - Sentence boundaries (never leak into neighboring sentences).
   - Contrast markers (`but`, `however`, `although`, `yet`). Tokens beyond a contrast marker remain unaffected.
5. Invert polarity accordingly:
   - Negated negative (`wasn't stressed`) $\rightarrow$ `positive` (low stress).
   - Negated positive (`didn't sleep well`) $\rightarrow$ `negative` (poor sleep).

---

## 4. Evaluation Methodology

The pipeline is quantitatively evaluated on:
1. **Aspect Detection**: Precision, Recall, and F1-Score against a benchmark set of annotated sentences.
2. **Polarity Accuracy**: Verifying that positive, negative, and negated expressions receive their true semantic polarity.
3. **Pattern Validity**: Distinguishing statistical co-occurrence from causation, avoiding spurious assertions when $N < 10$.
