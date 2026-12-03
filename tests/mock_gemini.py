"""
Deterministic Mock Gemini Analyzer for Automated Tests.

Simulates structured `JournalLLMAnalysis` outputs grounded in the exact
input sentences without making any external/paid Gemini API calls.
"""
from __future__ import annotations

import re
from typing import List

from app.nlp.llm_schemas import ExperienceOutput, JournalLLMAnalysis, RelationOutput


def _extract_numbered_sentences(user_prompt: str) -> List[str]:
    sentences: List[str] = []
    for line in user_prompt.splitlines():
        m = re.match(r"^\[(\d+)\]\s+(.*)$", line.strip())
        if m:
            sentences.append(m.group(2).strip())
    return sentences


def mock_analyze_journal(user_prompt: str, system_instruction: str = "", model_override=None) -> JournalLLMAnalysis:
    """
    Produce deterministic, grounded `JournalLLMAnalysis` for test sentences.
    """
    sentences = _extract_numbered_sentences(user_prompt)
    experiences: List[ExperienceOutput] = []
    relations: List[RelationOutput] = []

    for idx, sent in enumerate(sentences):
        lower = sent.lower()
        sent_exps: List[ExperienceOutput] = []

        # Sleep
        if any(w in lower for w in ("slept", "sleep", "insomnia")):
            neg = any(w in lower for w in ("couldn't sleep", "not sleep", "never sleep", "unable to sleep"))
            pol = "negative" if any(w in lower for w in ("only", "poor", "restless", "barely", "couldn't", "broken")) else "positive"
            emo = "sadness" if pol == "negative" else "joy"
            q_match = re.search(r"(\b(?:four|five|six|seven|eight|\d+)\s+hours?\b)", lower)
            t_match = re.search(r"\b(last night|yesterday|this morning|today)\b", lower)
            phrase = q_match.group(1) if q_match else ("couldn't sleep" if neg else "sleep")
            sent_exps.append(ExperienceOutput(
                aspect="sleep",
                extracted_phrase=f"slept {phrase}" if "slept" in lower and phrase != "sleep" else phrase,
                sentence_index=idx,
                sentence_text=sent,
                polarity=pol,
                negated=neg,
                emotion=emo,
                emotion_confidence=0.82,
                is_uncertain=False,
                temporal_reference=t_match.group(1) if t_match else None,
                quantity=q_match.group(1) if q_match else None,
                evidence_text=phrase if phrase in lower else sent[:40],
            ))

        # Stress
        if any(w in lower for w in ("stressed", "stress", "worried", "anxious", "overwhelmed")):
            neg = bool(re.search(r"\b(wasn't|not|never)\s+stressed\b", lower))
            pol = "positive" if neg else "negative"
            emo = "neutral" if neg else "fear"
            kw = next(w for w in ("stressed", "stress", "worried", "anxious", "overwhelmed") if w in lower)
            sent_exps.append(ExperienceOutput(
                aspect="stress",
                extracted_phrase=f"wasn't {kw}" if neg else kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity=pol,
                negated=neg,
                emotion=emo,
                emotion_confidence=0.84,
                is_uncertain=False,
                evidence_text=kw,
            ))

        # Energy
        if any(w in lower for w in ("exhausted", "energetic", "energized", "energy", "sluggish", "tired", "refreshed")):
            kw = next(w for w in ("exhausted", "energetic", "energized", "energy", "sluggish", "tired", "refreshed") if w in lower)
            pos = kw in ("energetic", "energized", "refreshed") or ("boosted my energy" in lower or "boost my energy" in lower)
            pol = "positive" if pos else "negative"
            emo = "joy" if pos else "sadness"
            sent_exps.append(ExperienceOutput(
                aspect="energy",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity=pol,
                negated=False,
                emotion=emo,
                emotion_confidence=0.80,
                is_uncertain=False,
                evidence_text=kw,
            ))

        # Physical activity
        if any(w in lower for w in ("exercising", "exercise", "jog", "walk", "run", "gym", "working out", "weight training")):
            kw = next(w for w in ("exercising", "exercise", "jog", "walk", "run", "gym", "working out", "weight training") if w in lower)
            q_match = re.search(r"(\b\d+-minute\b|\bthirty minutes\b)", lower)
            sent_exps.append(ExperienceOutput(
                aspect="physical_activity",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity="positive",
                negated=False,
                emotion="joy",
                emotion_confidence=0.85,
                is_uncertain=False,
                quantity=q_match.group(1) if q_match else None,
                evidence_text=kw,
            ))

        # Workload
        if any(w in lower for w in ("assignment", "assignments", "workload", "coursework", "exams", "deadlines", "paper", "slides", "presentation")):
            kw = next(w for w in ("assignments", "assignment", "workload", "coursework", "exams", "deadlines", "paper", "slides", "presentation") if w in lower)
            sent_exps.append(ExperienceOutput(
                aspect="workload",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity="negative",
                negated=False,
                emotion="fear",
                emotion_confidence=0.76,
                is_uncertain=False,
                evidence_text=kw,
            ))

        # Concentration
        if any(w in lower for w in ("concentrate", "concentration", "focus", "focused")):
            neg = any(w in lower for w in ("couldn't", "difficult to", "struggled", "unable", "impossible"))
            kw = next(w for w in ("concentrate", "concentration", "focus", "focused") if w in lower)
            sent_exps.append(ExperienceOutput(
                aspect="concentration",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity="negative" if neg else "positive",
                negated=neg,
                emotion="sadness" if neg else "joy",
                emotion_confidence=0.78,
                is_uncertain=False,
                evidence_text=kw,
            ))

        # Mood
        if any(w in lower for w in ("happy", "motivated", "mood", "sad", "unhappy")):
            kw = next(w for w in ("happy", "motivated", "mood", "sad", "unhappy") if w in lower)
            pos = kw in ("happy", "motivated") or "lifted my mood" in lower
            sent_exps.append(ExperienceOutput(
                aspect="mood",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity="positive" if pos else "negative",
                negated=False,
                emotion="joy" if pos else "sadness",
                emotion_confidence=0.82,
                is_uncertain=False,
                evidence_text=kw,
            ))

        # Food
        if any(w in lower for w in ("ate", "meal", "meals", "coffee", "salad", "food", "water")):
            kw = next(w for w in ("ate", "meals", "meal", "coffee", "salad", "food", "water") if w in lower)
            sent_exps.append(ExperienceOutput(
                aspect="food",
                extracted_phrase=kw,
                sentence_index=idx,
                sentence_text=sent,
                polarity="neutral",
                negated=False,
                emotion="neutral",
                emotion_confidence=0.75,
                is_uncertain=False,
                evidence_text=kw,
            ))

        experiences.extend(sent_exps)

        # Explicit causal / temporal relations within the sentence
        aspect_map = {e.aspect: e for e in sent_exps}
        if "because of" in lower or "because" in lower or "due to" in lower:
            cue = "because of" if "because of" in lower else ("because" if "because" in lower else "due to")
            if "workload" in aspect_map and "sleep" in aspect_map:
                relations.append(RelationOutput(
                    source_aspect="workload",
                    target_aspect="sleep",
                    source_phrase=aspect_map["workload"].extracted_phrase,
                    target_phrase=aspect_map["sleep"].extracted_phrase,
                    relation_type="explicit_causal",
                    cue_word=cue,
                    sentence_index=idx,
                    sentence_text=sent,
                    evidence_text=cue,
                ))
            elif "stress" in aspect_map and "sleep" in aspect_map:
                relations.append(RelationOutput(
                    source_aspect="stress",
                    target_aspect="sleep",
                    source_phrase=aspect_map["stress"].extracted_phrase,
                    target_phrase=aspect_map["sleep"].extracted_phrase,
                    relation_type="explicit_causal",
                    cue_word=cue,
                    sentence_index=idx,
                    sentence_text=sent,
                    evidence_text=cue,
                ))
        if "after" in lower and "physical_activity" in aspect_map and "energy" in aspect_map:
            cue = "afterward" if "afterward" in lower else "after"
            if re.search(r"\bafter\b", lower):
                relations.append(RelationOutput(
                    source_aspect="physical_activity",
                    target_aspect="energy",
                    source_phrase=aspect_map["physical_activity"].extracted_phrase,
                    target_phrase=aspect_map["energy"].extracted_phrase,
                    relation_type="explicit_temporal",
                    cue_word="after",
                    sentence_index=idx,
                    sentence_text=sent,
                    evidence_text="after",
                ))

    return JournalLLMAnalysis(experiences=experiences, relations=relations)
