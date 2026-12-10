"""Scoring of generated predictions (Phase 3 onward). Pure functions, CPU only.

Primary metrics (pre-registered, IMPLEMENTATION_LOG.md Phase 3):
* QA: token F1, v2 normalisation, STRICT abstention, max over gold answers.
  Secondary: lenient abstention; EM; answerable F1; no-answer accuracy.
  Post-hoc sensitivity only: "variant" abstention (no-answer sentence without final ہے).
* Summarisation: ROUGE-L F1 with the Urdu tokenizer (v2). Secondary: ROUGE-1/2.
* Instructions: chrF++ on v2-normalised text (sacrebleu). Secondary: ROUGE-L, by category;
  for label-style categories (sentiment, classification) also label_match / label_exact.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from .data_prep import arabic_letter_ratio
from .metrics import (
    QAConfig,
    aggregate_qa,
    make_rouge_scorer,
    mean_percent,
    score_qa_item,
    score_summary_item,
)
from .normalize import normalize, tokenize

PRIMARY = {"qa": "token_f1", "summarization": "rougeL", "instruction": "chrf"}


def align(rows: Sequence[Dict], predictions: Dict[str, Dict]) -> List[Dict]:
    """Predictions in the order of ``rows``. Raises if any item is missing."""
    missing = [r["id"] for r in rows if r["id"] not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} predictions missing (e.g. {missing[:3]}). Re-run generation to complete.")
    return [predictions[r["id"]] for r in rows]


def gold_answers(row: Dict) -> List[str]:
    return list(row.get("answers") or ([row["answer"]] if row.get("answer") else []))


def score_qa(rows: Sequence[Dict], preds: Sequence[Dict], abstention: str = "strict") -> Dict:
    config = QAConfig(protocol="v2", abstention=abstention)
    items = []
    for row, pred in zip(rows, preds):
        golds = gold_answers(row)
        s = score_qa_item(pred["prediction"], golds[0] if golds else "", row["is_impossible"], config,
                          references=golds or None)
        items.append({"id": row["id"], "is_impossible": row["is_impossible"], **s})
    return {"aggregate": aggregate_qa(rows, items), "items": items}


def score_summaries(rows: Sequence[Dict], preds: Sequence[Dict], scorer=None) -> Dict:
    scorer = scorer or make_rouge_scorer("v2")
    items = [{"id": r["id"], **score_summary_item(scorer, p["prediction"], r["summary"])} for r, p in zip(rows, preds)]
    aggregate = {"n": len(items)}
    for key in ("rouge1", "rouge2", "rougeL"):
        aggregate[key] = mean_percent(i[key] for i in items)
    return {"aggregate": aggregate, "items": items}


def make_chrf() -> Optional[Callable[[str, str], float]]:
    """chrF++ (character 6-grams + word 2-grams, beta=2) on v2-normalised text; None if sacrebleu is absent."""
    try:
        from sacrebleu.metrics import CHRF
    except ImportError:
        return None
    metric = CHRF(word_order=2)
    return lambda hypothesis, reference: metric.sentence_score(
        normalize(hypothesis, "v2"), [normalize(reference, "v2")]
    ).score / 100.0


def label_scores(prediction: str, reference: str) -> Dict[str, float]:
    """For one-word/short label references (e.g. خوشی, سائنس), on v2 tokens:

    * label_match: the reference tokens occur contiguously in the prediction
      (a correct answer with an explanation still counts);
    * label_exact: the prediction is exactly the label (punctuation ignored).

    label_match is lenient: an answer that lists several options also matches; label_exact
    is the strict counterpart. Report both.
    """
    pred, ref = tokenize(prediction, "v2"), tokenize(reference, "v2")
    if not ref:
        return {"label_match": 0.0, "label_exact": 0.0}
    n = len(ref)
    match = any(pred[i : i + n] == ref for i in range(len(pred) - n + 1))
    return {"label_match": float(match), "label_exact": float(pred == ref)}


def score_instructions(rows: Sequence[Dict], preds: Sequence[Dict], scorer=None, chrf=None,
                       label_categories: Sequence[str] = ()) -> Dict:
    scorer = scorer or make_rouge_scorer("v2")
    items = []
    for row, pred in zip(rows, preds):
        item = {
            "id": row["id"],
            "category": row.get("category", "unknown"),
            "rougeL": score_summary_item(scorer, pred["prediction"], row["output"])["rougeL"],
            "urdu_script_ratio": arabic_letter_ratio(pred["prediction"]),
        }
        if chrf is not None:
            item["chrf"] = chrf(pred["prediction"], row["output"])
        if item["category"] in label_categories:
            item.update(label_scores(pred["prediction"], row["output"]))
        items.append(item)
    keys = ["rougeL"] + (["chrf"] if chrf is not None else [])

    def summarise(subset):
        out = {"n": len(subset)}
        for key in keys:
            out[key] = mean_percent(i[key] for i in subset)
        out["mostly_urdu_pct"] = mean_percent(i["urdu_script_ratio"] >= 0.6 for i in subset)
        labelled = [i for i in subset if "label_match" in i]
        if labelled:
            out["n_label"] = len(labelled)
            out["label_match"] = mean_percent(i["label_match"] for i in labelled)
            out["label_exact"] = mean_percent(i["label_exact"] for i in labelled)
        return out

    by_category = {}
    for item in items:
        by_category.setdefault(item["category"], []).append(item)
    return {
        "aggregate": {**summarise(items), "by_category": {c: summarise(v) for c, v in sorted(by_category.items())}},
        "items": items,
    }


def diagnostics(preds: Sequence[Dict]) -> Dict:
    n = len(preds)
    return {
        "n": n,
        "input_truncated": sum(bool(p.get("input_truncated")) for p in preds),
        "hit_output_limit": sum(p.get("finish_reason") == "length" for p in preds),
        "empty": sum(not p["prediction"].strip() for p in preds),
        "not_mostly_urdu_script": sum(arabic_letter_ratio(p["prediction"]) < 0.6 for p in preds if p["prediction"].strip()),
        "mean_output_tokens": round(sum(p.get("n_output_tokens", 0) for p in preds) / n, 1) if n else None,
    }


def per_item_vector(items: Sequence[Dict], key: str) -> List[float]:
    return [float(i[key]) for i in items]


def select_on_dev(dev_primary: Dict[str, Dict[str, float]], models_with_test: Sequence[str] = ()) -> Dict[str, str]:
    """For each model, the setting with the highest DEV primary metric (ties -> zero_shot).

    Models in ``models_with_test`` without any dev result (the 8B models' reduced plan for
    summaries and instructions) ran zero-shot only, so zero_shot is their baseline by design.
    """
    chosen = {}
    for model, by_setting in dev_primary.items():
        ranked = sorted(by_setting.items(), key=lambda kv: (-kv[1], kv[0] != "zero_shot"))
        chosen[model] = ranked[0][0]
    for model in models_with_test:
        chosen.setdefault(model, "zero_shot")
    return chosen
