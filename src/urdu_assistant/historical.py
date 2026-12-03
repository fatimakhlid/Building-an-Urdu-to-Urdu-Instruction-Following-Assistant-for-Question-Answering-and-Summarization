"""Load and re-score the historical Kaggle baseline runs without modifying them.

The historical files (read-only inputs):
    frozen/uqa_eval_100.jsonl, frozen/xlsum_urdu_test_50.jsonl
    results/{qwen,llama,alif}/{qa_predictions,summary_predictions}.jsonl
    results/{qwen,llama,alif}/baseline_metrics.json
    prototype/pilot_report.json

``evaluate_run(..., protocol="v1", abstention="strict")`` must reproduce the
``metrics`` block of each ``baseline_metrics.json`` exactly; ``parity_mismatches``
lists any difference. All new numbers go to a separate output directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .io_utils import read_jsonl, verify_frozen_files
from .metrics import (
    QAConfig,
    aggregate_qa,
    aggregate_summaries,
    aggregate_transliteration,
    make_rouge_scorer,
    output_diagnostics,
    score_qa_item,
    score_summary_item,
    transliteration_item,
)

MANIFEST = Path("data/manifests/frozen_eval_v1.json")
HISTORICAL_MODELS = {"qwen": "results/qwen", "llama": "results/llama", "alif": "results/alif"}
SLICES = ("all_selected", "excluding_original_smoke")
PRIMARY_SLICE = "excluding_original_smoke"
# Keys that exist in the historical schema; extra keys we add are ignored for parity.
_HISTORICAL_QA_KEYS = (
    "n",
    "exact_match",
    "token_f1",
    "answerable",
    "unanswerable",
    "false_abstentions",
    "answers_on_unanswerable",
    "always_abstain_em_and_f1",
    "diagnostics",
)


def summary_sample_id(row: Dict) -> str:
    return row["gem_id"] or f"urdu-test-row-{row['source_row']}"


def load_frozen(root: Path) -> Dict:
    """Verify hashes, then load the frozen sets and the smoke IDs."""
    root = Path(root)
    verification = verify_frozen_files(root / MANIFEST, root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    return {
        "qa": read_jsonl(root / "frozen/uqa_eval_100.jsonl"),
        "summarization": read_jsonl(root / "frozen/xlsum_urdu_test_50.jsonl"),
        "smoke_ids": manifest["original_smoke_ids"],
        "verification": verification,
    }


def load_run(root: Path, name: str, frozen: Dict) -> Dict:
    """Load one historical run and check it lines up with the frozen rows."""
    folder = Path(root) / HISTORICAL_MODELS[name]
    report = json.loads((folder / "baseline_metrics.json").read_text(encoding="utf-8"))
    qa = read_jsonl(folder / "qa_predictions.jsonl")
    summaries = read_jsonl(folder / "summary_predictions.jsonl")

    expected_qa_ids = [row["id"] for row in frozen["qa"]]
    expected_summary_ids = [summary_sample_id(row) for row in frozen["summarization"]]
    if [row["sample_id"] for row in qa] != expected_qa_ids:
        raise ValueError(f"{name}: QA prediction IDs/order differ from the frozen file.")
    if [row["sample_id"] for row in summaries] != expected_summary_ids:
        raise ValueError(f"{name}: summary prediction IDs/order differ from the frozen file.")
    for prediction, source in zip(qa, frozen["qa"]):
        if prediction["reference"] != source["answer"] or prediction["is_impossible"] != source["is_impossible"]:
            raise ValueError(f"{name}: QA reference mismatch for {prediction['sample_id']}.")
    for prediction, source in zip(summaries, frozen["summarization"]):
        if prediction["reference"] != source["summary"]:
            raise ValueError(f"{name}: summary reference mismatch for {prediction['sample_id']}.")
    return {"name": name, "report": report, "qa": qa, "summarization": summaries}


def select_slice(rows: Sequence[Dict], smoke_ids: Sequence[str], slice_name: str) -> List[Dict]:
    if slice_name == "all_selected":
        return list(rows)
    if slice_name == "excluding_original_smoke":
        smoke = set(smoke_ids)
        return [row for row in rows if row["sample_id"] not in smoke]
    raise ValueError(f"Unknown slice {slice_name!r}.")


def evaluate_rows(
    qa_rows: Sequence[Dict],
    summary_rows: Sequence[Dict],
    protocol: str,
    abstention: str,
    rouge_scorer=None,
    with_diagnostics: bool = True,
) -> Tuple[Dict, List[Dict], List[Dict]]:
    """Score prediction rows. Returns (aggregates, per-item QA, per-item summary)."""
    config = QAConfig(protocol=protocol, abstention=abstention)
    qa_scores = [
        score_qa_item(row["prediction"], row["reference"], row["is_impossible"], config) for row in qa_rows
    ]
    scorer = rouge_scorer or make_rouge_scorer(protocol)
    summary_scores = [score_summary_item(scorer, row["prediction"], row["reference"]) for row in summary_rows]

    qa_metrics = aggregate_qa(qa_rows, qa_scores)
    summary_metrics = aggregate_summaries(summary_scores)
    if with_diagnostics:
        qa_metrics["diagnostics"] = output_diagnostics(qa_rows)
        summary_metrics["diagnostics"] = output_diagnostics(summary_rows)
    metrics = {"qa": qa_metrics, "summarization": summary_metrics}

    qa_items = [
        {"sample_id": row["sample_id"], "is_impossible": row["is_impossible"], **score}
        for row, score in zip(qa_rows, qa_scores)
    ]
    summary_items = [{"sample_id": row["sample_id"], **score} for row, score in zip(summary_rows, summary_scores)]
    return metrics, qa_items, summary_items


def evaluate_run(run: Dict, smoke_ids: Dict, protocol: str, abstention: str, rouge_scorer=None) -> Dict:
    """Metrics for both historical slices, in the historical schema (plus extras)."""
    scorer = rouge_scorer or make_rouge_scorer(protocol)
    output = {}
    for slice_name in SLICES:
        metrics, _, _ = evaluate_rows(
            select_slice(run["qa"], smoke_ids["qa"], slice_name),
            select_slice(run["summarization"], smoke_ids["summarization"], slice_name),
            protocol,
            abstention,
            scorer,
        )
        output[slice_name] = metrics
    return output


def _historical_view(metrics: Dict) -> Dict:
    return {
        "qa": {key: metrics["qa"][key] for key in _HISTORICAL_QA_KEYS if key in metrics["qa"]},
        "summarization": metrics["summarization"],
    }


def _compare(expected, actual, path: str, mismatches: List[str], tolerance: float) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            mismatches.append(f"{path}: expected an object, got {actual!r}")
            return
        for key, value in expected.items():
            if key not in actual:
                mismatches.append(f"{path}.{key}: missing")
            else:
                _compare(value, actual[key], f"{path}.{key}", mismatches, tolerance)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if expected != actual:
            mismatches.append(f"{path}: expected {expected!r}, got {actual!r}")
    elif isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or abs(float(expected) - float(actual)) > tolerance:
            mismatches.append(f"{path}: expected {expected!r}, got {actual!r}")
    elif expected != actual:
        mismatches.append(f"{path}: expected {expected!r}, got {actual!r}")


def parity_mismatches(run: Dict, recomputed_v1_strict: Dict, tolerance: float = 1e-6) -> List[str]:
    """Differences between the archived metrics and the v1/strict recomputation."""
    mismatches: List[str] = []
    archived = run["report"]["metrics"]
    for slice_name in SLICES:
        if slice_name not in archived:
            mismatches.append(f"{run['name']}.{slice_name}: missing in archived report")
            continue
        _compare(
            archived[slice_name],
            _historical_view(recomputed_v1_strict[slice_name]),
            f"{run['name']}.{slice_name}",
            mismatches,
            tolerance,
        )
    return mismatches


# ---------------------------------------------------------------------------
# Roman Urdu pilot
# ---------------------------------------------------------------------------
def pilot_pairs(pilot_report: Dict) -> List[Dict]:
    pairs = []
    for row in pilot_report["transliteration_probes"]:
        pairs.append({"id": row["id"], "reference": row["reference_urdu"], "prediction": row["transliteration"]["text"]})
    for row in pilot_report["paired_task_cases"]:
        pairs.append({"id": row["id"], "reference": row["reference_urdu"], "prediction": row["transliteration"]["text"]})
    return pairs


def rescore_pilot(pilot_report: Dict, protocol: str) -> Dict:
    items = [
        {"id": pair["id"], **transliteration_item(pair["reference"], pair["prediction"], protocol)}
        for pair in pilot_pairs(pilot_report)
    ]
    return {"protocol": protocol, "summary": aggregate_transliteration(items), "items": items}


def pilot_parity_mismatches(pilot_report: Dict, rescored_v1: Dict, tolerance: float = 1e-9) -> List[str]:
    archived = pilot_report["metrics"]["transliteration"]
    mismatches = []
    for key in ("n", "exact_match_pct", "cer_pct", "wer_pct"):
        expected, actual = archived[key], rescored_v1["summary"][key]
        if actual is None or abs(float(expected) - float(actual)) > tolerance:
            mismatches.append(f"pilot.transliteration.{key}: expected {expected!r}, got {actual!r}")
    return mismatches


def per_item_vector(items: Sequence[Dict], key: str, only_impossible: Optional[bool] = None) -> List[float]:
    """Extract one per-item score (0–1 scale), optionally filtering by answerability."""
    selected = items if only_impossible is None else [i for i in items if i["is_impossible"] == only_impossible]
    return [float(item[key]) for item in selected]
