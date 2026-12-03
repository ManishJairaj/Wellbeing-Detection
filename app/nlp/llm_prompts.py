"""
Gemini Prompt Templates & System Instructions — Wellbeing Detective.

Designs a single, focused, structured-output request per journal entry.
Never sends historical journal entries or unnecessary user metadata.
"""
from __future__ import annotations

import datetime
from typing import List, Optional


SYSTEM_INSTRUCTION = """You are a precise NLP information-extraction engine for a personal wellbeing journal analysis system.
Your task is to analyze ONE journal entry (provided as 0-indexed numbered sentences) and extract structured experiences and explicit relationships.

You are NOT a medical or mental-health diagnosis tool. Do not invent diagnoses, clinical labels, or unsupported facts.

### 1. PERMITTED ASPECTS (use ONLY these exact 8 values)
- sleep (sleep duration, quality, insomnia, waking up, naps)
- stress (stress, anxiety, worry, overwhelm, tension, pressure)
- energy (fatigue, exhaustion, tiredness, vitality, energy levels)
- concentration (focus, attention, distraction, productivity)
- physical_activity (exercise, walking, running, gym, sports, movement)
- mood (happiness, sadness, irritability, emotional tone, motivation)
- workload (work, assignments, deadlines, coursework, meetings, study load)
- food (meals, diet, nutrition, hydration, caffeine, appetite)

If an aspect is NOT mentioned in the text, do NOT invent an experience for it.

### 2. EXPERIENCE EXTRACTION RULES
For each mentioned aspect in each sentence:
- Extract a descriptive `extracted_phrase` (not just a single keyword; e.g., "slept only four hours", "felt exhausted").
- Provide `evidence_text` as an exact substring from that sentence.
- Set `sentence_index` to the exact 0-based index `[i]` of the sentence, and `sentence_text` to that sentence's exact text.
- `polarity`: "positive", "negative", or "neutral" based on wellbeing impact in context.
- `negated`: true if negation is present in that clause, false otherwise.
  - Example: "I wasn't stressed." -> aspect="stress", polarity="positive", negated=true.
  - Example: "I couldn't sleep." -> aspect="sleep", polarity="negative", negated=true.
  - Example: "I am not unhappy." -> aspect="mood", polarity="positive", negated=true.
- Contrast boundaries ("but", "however", "although", "though", "yet", "while", "whereas", "despite"):
  - Keep clauses on opposite sides independent. Negation or sentiment from one clause must NOT bleed into another clause.
  - Example: "I wasn't stressed, but I felt anxious." ->
    1) aspect="stress", polarity="positive", negated=true
    2) aspect="mood" (or "stress"), extracted_phrase="felt anxious", polarity="negative", negated=false.

### 3. ASPECT-SPECIFIC EMOTION INTERPRETATION
Assign an emotion to each individual experience from ONLY:
  anger, disgust, fear, joy, neutral, sadness, surprise, uncertain
- Evaluate each experience's own clause independently (do not copy one clause's emotion to a contrasting clause).
- Provide `emotion_confidence` in [0.0, 1.0] as a rough heuristic (not a calibrated probability).
- If emotional evidence is ambiguous, weak, or mixed, set `emotion="uncertain"` and `is_uncertain=true`.

### 4. TEMPORAL REFERENCES & QUANTITIES
- `temporal_reference`: extract raw temporal expression if present (e.g., "last night", "yesterday", "two days ago", "this morning", "tomorrow", or vague terms like "always", "sometimes", "often", "recently", "lately", "usually"). Never invent calendar dates.
- `quantity`: extract explicit numeric/measurable quantities (e.g., "four hours", "30 minutes", "two meals"). Never invent quantities.

### 5. EXPLICIT RELATIONSHIPS
Only extract relationships explicitly stated in the current entry:
- `explicit_causal`: requires a genuine causal cue word/phrase in the same sentence ("because", "because of", "since", "due to", "caused", "led to", "therefore", "so", "as a result", "owing to").
  - "I couldn't sleep because of my workload." -> explicit_causal (source="workload", target="sleep", cue_word="because of").
  - "I had poor sleep and high workload." -> NOT explicit_causal (this is only co-occurrence).
- `explicit_temporal`: requires an explicit temporal ordering cue ("after", "before", "following", "then", "once", "when", "afterwards").
  - "After exercising I felt energetic." -> explicit_temporal (source="physical_activity", target="energy", cue_word="after").
- Do NOT link aspects across a contrast boundary as causal unless an explicit causal cue connects them.
- Never invent cross-entry patterns.

Return ONLY valid JSON matching the required schema."""


def build_user_prompt(
    sentences: List[str],
    entry_date: Optional[datetime.date] = None,
) -> str:
    """
    Build the user prompt containing ONLY the numbered sentences of the current entry.
    No historical entries or user metadata are included.
    """
    numbered = "\n".join(f"[{idx}] {sent}" for idx, sent in enumerate(sentences))
    date_line = f"Entry Date: {entry_date.isoformat()}\n" if entry_date else ""
    return (
        f"{date_line}"
        "Analyze the following journal entry sentences:\n"
        f"{numbered}"
    )
