"""
Evaluation Script for Wellbeing Detective Hybrid Pipeline (Architecture B).

Evaluates a manually labelled fixed dataset (`app/scripts/eval_dataset.json`) on:
  - Aspect extraction Precision, Recall, F1
  - Polarity classification accuracy
  - Negation interpretation accuracy
  - Emotion classification accuracy
  - Relation extraction Precision, Recall
  - Temporal resolution accuracy

Usage:
  .venv/bin/python app/scripts/evaluate_pipeline.py          # Uses live Gemini if GEMINI_API_KEY is set
  .venv/bin/python app/scripts/evaluate_pipeline.py --mock   # Uses deterministic mock Gemini (no API calls)
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.nlp.llm_extractor import LLMExtractor
from app.nlp.llm_validator import LLMOutputValidator
from app.nlp.temporal_analyzer import temporal_analyzer


def evaluate(use_mock: bool = False) -> dict:
    dataset_path = Path(__file__).parent / "eval_dataset.json"
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))

    if use_mock:
        from tests.mock_gemini import mock_analyze_journal

        class _MockClient:
            def analyze_journal(self, user_prompt, system_instruction, model_override=None):
                return mock_analyze_journal(user_prompt, system_instruction)

        extractor = LLMExtractor(client=_MockClient(), validator=LLMOutputValidator())
    else:
        if not settings.is_gemini_configured:
            raise RuntimeError("GEMINI_API_KEY not configured. Pass --mock to evaluate offline mock.")
        extractor = LLMExtractor()

    tp_asp = fp_asp = fn_asp = 0
    pol_total = pol_correct = 0
    neg_total = neg_correct = 0
    emo_total = emo_correct = 0
    temp_total = temp_correct = 0
    tp_rel = fp_rel = fn_rel = 0

    for item in samples:
        entry_date = datetime.date.fromisoformat(item["entry_date"])
        res = extractor.extract(item["entry_text"], entry_date)
        pred_exps = res.analysis.experiences
        pred_rels = res.analysis.relations

        exp_by_aspect = {e.aspect: e for e in pred_exps}
        gold_by_aspect = {e["aspect"]: e for e in item["expected_experiences"]}

        pred_aspects = set(exp_by_aspect.keys())
        gold_aspects = set(gold_by_aspect.keys())

        tp_asp += len(pred_aspects & gold_aspects)
        fp_asp += len(pred_aspects - gold_aspects)
        fn_asp += len(gold_aspects - pred_aspects)

        for asp in pred_aspects & gold_aspects:
            pe = exp_by_aspect[asp]
            ge = gold_by_aspect[asp]
            pol_total += 1
            if pe.polarity == ge["polarity"]:
                pol_correct += 1
            neg_total += 1
            if pe.negated == ge["negated"]:
                neg_correct += 1
            emo_total += 1
            if pe.emotion == ge["emotion"]:
                emo_correct += 1
            if "resolved_date" in ge:
                temp_total += 1
                resolved = temporal_analyzer.resolve_temporal_reference(pe.temporal_reference, entry_date)
                pred_date = resolved.anchor_date.isoformat() if resolved.resolved and resolved.anchor_date else None
                if pred_date == ge["resolved_date"]:
                    temp_correct += 1

        pred_rel_set = {(r.source_aspect, r.target_aspect, r.relation_type) for r in pred_rels}
        gold_rel_set = {(r["source_aspect"], r["target_aspect"], r["relation_type"]) for r in item["expected_relations"]}
        tp_rel += len(pred_rel_set & gold_rel_set)
        fp_rel += len(pred_rel_set - gold_rel_set)
        fn_rel += len(gold_rel_set - pred_rel_set)

    asp_p = tp_asp / (tp_asp + fp_asp) if (tp_asp + fp_asp) else 0.0
    asp_r = tp_asp / (tp_asp + fn_asp) if (tp_asp + fn_asp) else 0.0
    asp_f1 = (2 * asp_p * asp_r / (asp_p + asp_r)) if (asp_p + asp_r) else 0.0
    rel_p = tp_rel / (tp_rel + fp_rel) if (tp_rel + fp_rel) else 1.0
    rel_r = tp_rel / (tp_rel + fn_rel) if (tp_rel + fn_rel) else 1.0

    metrics = {
        "mode": "mock" if use_mock else f"live:{settings.GEMINI_MODEL}",
        "samples": len(samples),
        "aspect_precision": round(asp_p, 4),
        "aspect_recall": round(asp_r, 4),
        "aspect_f1": round(asp_f1, 4),
        "polarity_accuracy": round(pol_correct / pol_total, 4) if pol_total else 0.0,
        "negation_accuracy": round(neg_correct / neg_total, 4) if neg_total else 0.0,
        "emotion_accuracy": round(emo_correct / emo_total, 4) if emo_total else 0.0,
        "temporal_resolution_accuracy": round(temp_correct / temp_total, 4) if temp_total else 0.0,
        "relation_precision": round(rel_p, 4),
        "relation_recall": round(rel_r, 4),
    }
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Evaluate using deterministic mock Gemini client")
    args = parser.parse_args()
    print(json.dumps(evaluate(use_mock=args.mock), indent=2))
