#!/usr/bin/env python
"""Phase 1: re-score the historical Kaggle baselines into a NEW directory.

What it does (read-only on all historical files):
  1. Verifies the frozen evaluation files against data/manifests/frozen_eval_v1.json.
  2. Loads results/{qwen,llama,alif} and checks IDs/references against the frozen rows.
  3. PARITY: recomputes metrics with protocol v1 + strict abstention and compares them
     to each archived baseline_metrics.json. Any difference is reported and the
     script exits with code 1.
  4. Re-scores with protocol v2 (strict and lenient abstention).
  5. Scores the always-abstain and Lead-1/Lead-2 baselines.
  6. Bootstrap 95% CIs and paired tests (Holm-corrected) on the primary 95/45 slice.
  7. Lists items whose score changes between protocols (for the C3 analysis).
  8. Re-scores the Roman Urdu pilot transliteration (v1 parity + v2).

Usage (from the project root, i.e. the Group-12 folder):
    python scripts/rescore_historical.py
    python scripts/rescore_historical.py --output-dir results_v2/phase1_rescored_historical --overwrite

Outputs go to results_v2/phase1_rescored_historical/ by default. The script refuses
to write inside results/ (historical) or frozen/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from urdu_assistant import baselines, historical, stats  # noqa: E402
from urdu_assistant.env import describe_environment  # noqa: E402
from urdu_assistant.io_utils import prepare_output_dir, write_json, write_jsonl  # noqa: E402
from urdu_assistant.metrics import NO_ANSWER_URDU, make_rouge_scorer  # noqa: E402

VARIANTS = (("v1", "strict"), ("v2", "strict"), ("v2", "lenient"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Allow reusing a non-empty output directory.")
    parser.add_argument("--n-resamples", type=int, default=stats.DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=stats.DEFAULT_SEED)
    return parser.parse_args()


def baseline_rows(frozen: dict) -> dict:
    """Prediction rows (historical schema) for the non-neural baselines."""
    qa_rows = [
        {
            "sample_id": row["id"],
            "reference": row["answer"],
            "is_impossible": row["is_impossible"],
            "prediction": prediction,
        }
        for row, prediction in zip(frozen["qa"], baselines.always_abstain(frozen["qa"]))
    ]
    summaries = {}
    for k in (1, 2):
        summaries[f"lead{k}"] = [
            {
                "sample_id": historical.summary_sample_id(row),
                "reference": row["summary"],
                "prediction": prediction,
            }
            for row, prediction in zip(frozen["summarization"], baselines.lead_predictions(frozen["summarization"], k))
        ]
    return {"always_abstain_qa": qa_rows, **summaries}


def pct(result: dict, keys=("mean", "ci_low", "ci_high", "difference", "mean_a", "mean_b")) -> dict:
    """Convert 0–1 values to percentages (rounded to 2 decimals) for readability."""
    out = dict(result)
    for key in keys:
        if key in out and isinstance(out[key], float):
            out[key] = round(100 * out[key], 2)
    return out


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    output_dir = prepare_output_dir(
        args.output_dir or root / "results_v2" / "phase1_rescored_historical",
        overwrite=args.overwrite,
        protected=[root / "results", root / "frozen", root / "notebooks", root / "prototype"],
    )
    print(f"Project root: {root}\nOutput dir:   {output_dir}")

    frozen = historical.load_frozen(root)
    print("Frozen files verified:", [(v["path"], v["ok"]) for v in frozen["verification"]])
    smoke = frozen["smoke_ids"]
    runs = {name: historical.load_run(root, name, frozen) for name in historical.HISTORICAL_MODELS}
    print("Loaded historical runs:", ", ".join(runs))

    scorers = {"v1": make_rouge_scorer("v1"), "v2": make_rouge_scorer("v2")}
    rescored, parity, per_item_qa, per_item_summary = {}, {}, {}, {}

    # ---- Historical model runs ---------------------------------------------------
    for name, run in runs.items():
        rescored[name] = {}
        for protocol, abstention in VARIANTS:
            label = f"{protocol}_{abstention}"
            rescored[name][label] = historical.evaluate_run(run, smoke, protocol, abstention, scorers[protocol])
            _, qa_items, summary_items = historical.evaluate_rows(
                historical.select_slice(run["qa"], smoke["qa"], historical.PRIMARY_SLICE),
                historical.select_slice(run["summarization"], smoke["summarization"], historical.PRIMARY_SLICE),
                protocol,
                abstention,
                scorers[protocol],
                with_diagnostics=False,
            )
            per_item_qa[(name, label)] = qa_items
            per_item_summary[(name, protocol)] = summary_items
        parity[name] = historical.parity_mismatches(run, rescored[name]["v1_strict"])
        status = "OK" if not parity[name] else f"{len(parity[name])} MISMATCHES"
        print(f"Parity v1/strict vs archived metrics for {name}: {status}")

    # ---- Non-neural baselines ----------------------------------------------------
    base = baseline_rows(frozen)
    for protocol, abstention in VARIANTS:
        label = f"{protocol}_{abstention}"
        qa_slice = historical.select_slice(base["always_abstain_qa"], smoke["qa"], historical.PRIMARY_SLICE)
        metrics, qa_items, _ = historical.evaluate_rows(
            qa_slice, [], protocol, abstention, scorers[protocol], with_diagnostics=False
        )
        rescored.setdefault("always_abstain", {})[label] = {historical.PRIMARY_SLICE: {"qa": metrics["qa"]}}
        per_item_qa[("always_abstain", label)] = qa_items
    for k in (1, 2):
        name = f"lead{k}"
        for protocol in ("v1", "v2"):
            summary_slice = historical.select_slice(base[name], smoke["summarization"], historical.PRIMARY_SLICE)
            metrics, _, summary_items = historical.evaluate_rows(
                [], summary_slice, protocol, "strict", scorers[protocol], with_diagnostics=False
            )
            rescored.setdefault(name, {})[protocol] = {historical.PRIMARY_SLICE: {"summarization": metrics["summarization"]}}
            per_item_summary[(name, protocol)] = summary_items

    # ---- Confidence intervals (primary slice) -----------------------------------
    ci = {}
    for (name, label), items in per_item_qa.items():
        ci.setdefault(name, {})[label] = {
            "qa_exact_match": pct(stats.bootstrap_ci(historical.per_item_vector(items, "exact_match"), args.n_resamples, seed=args.seed)),
            "qa_token_f1": pct(stats.bootstrap_ci(historical.per_item_vector(items, "token_f1"), args.n_resamples, seed=args.seed)),
            "has_ans_f1": pct(stats.bootstrap_ci(historical.per_item_vector(items, "token_f1", False), args.n_resamples, seed=args.seed)),
            "no_ans_accuracy": pct(stats.bootstrap_ci(historical.per_item_vector(items, "exact_match", True), args.n_resamples, seed=args.seed)),
        }
    for (name, protocol), items in per_item_summary.items():
        ci.setdefault(name, {}).setdefault(f"{protocol}_rouge", {})
        for key in ("rouge1", "rouge2", "rougeL"):
            ci[name][f"{protocol}_rouge"][key] = pct(
                stats.bootstrap_ci([item[key] for item in items], args.n_resamples, seed=args.seed)
            )

    # ---- Paired comparisons (v2 strict, primary slice), Holm-corrected ----------
    comparisons = [
        ("qa_token_f1", "llama", "always_abstain"),
        ("qa_token_f1", "llama", "qwen"),
        ("qa_token_f1", "llama", "alif"),
        ("qa_token_f1", "qwen", "always_abstain"),
        ("rougeL", "llama", "qwen"),
        ("rougeL", "llama", "alif"),
        ("rougeL", "llama", "lead1"),
        ("rougeL", "llama", "lead2"),
    ]
    paired = []
    for metric, system_a, system_b in comparisons:
        if metric == "qa_token_f1":
            a_items, b_items = per_item_qa[(system_a, "v2_strict")], per_item_qa[(system_b, "v2_strict")]
            a, b = [i["token_f1"] for i in a_items], [i["token_f1"] for i in b_items]
            mcnemar = stats.mcnemar_exact([i["exact_match"] == 1.0 for i in a_items], [i["exact_match"] == 1.0 for i in b_items])
        else:
            a_items, b_items = per_item_summary[(system_a, "v2")], per_item_summary[(system_b, "v2")]
            a, b = [i[metric] for i in a_items], [i[metric] for i in b_items]
            mcnemar = None
        if [i["sample_id"] for i in a_items] != [i["sample_id"] for i in b_items]:
            raise RuntimeError(f"Paired comparison {system_a} vs {system_b}: items are not aligned.")
        entry = {
            "metric": metric,
            "system_a": system_a,
            "system_b": system_b,
            "paired_bootstrap": pct(stats.paired_bootstrap(a, b, args.n_resamples, seed=args.seed)),
            "paired_permutation": pct(stats.paired_permutation(a, b, args.n_resamples, seed=args.seed), keys=("difference",)),
        }
        if mcnemar is not None:
            entry["mcnemar_exact_on_em"] = mcnemar
        paired.append(entry)
    adjusted = stats.holm_bonferroni([entry["paired_permutation"]["p_value"] for entry in paired])
    for entry, p_holm in zip(paired, adjusted):
        entry["permutation_p_holm"] = p_holm

    # ---- Protocol-change listing (C3) -------------------------------------------
    changes = []
    for name in runs:
        v1_items = {i["sample_id"]: i for i in per_item_qa[(name, "v1_strict")]}
        v2s_items = {i["sample_id"]: i for i in per_item_qa[(name, "v2_strict")]}
        v2l_items = {i["sample_id"]: i for i in per_item_qa[(name, "v2_lenient")]}
        predictions = {row["sample_id"]: row for row in run_rows(runs[name])}
        for sample_id, v1_item in v1_items.items():
            a, b, c = v1_item, v2s_items[sample_id], v2l_items[sample_id]
            if (a["token_f1"], a["abstained"]) != (b["token_f1"], b["abstained"]) or (
                b["token_f1"],
                b["abstained"],
            ) != (c["token_f1"], c["abstained"]):
                row = predictions[sample_id]
                changes.append(
                    {
                        "model": name,
                        "sample_id": sample_id,
                        "is_impossible": row["is_impossible"],
                        "reference": row["reference"],
                        "prediction": row["prediction"],
                        "lenient_scored_text": c["scored_text"],
                        "f1": {"v1_strict": a["token_f1"], "v2_strict": b["token_f1"], "v2_lenient": c["token_f1"]},
                        "abstained": {"v1_strict": a["abstained"], "v2_strict": b["abstained"], "v2_lenient": c["abstained"]},
                    }
                )

    # ---- Roman Urdu pilot ---------------------------------------------------------
    pilot_path = root / "prototype" / "pilot_report.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    pilot_v1, pilot_v2 = historical.rescore_pilot(pilot, "v1"), historical.rescore_pilot(pilot, "v2")
    pilot_parity = historical.pilot_parity_mismatches(pilot, pilot_v1)
    print("Parity v1 vs archived Roman pilot:", "OK" if not pilot_parity else pilot_parity)

    # ---- Write everything ---------------------------------------------------------
    all_parity_ok = not any(parity.values()) and not pilot_parity
    write_json(output_dir / "environment.json", {**describe_environment(), "run_utc": datetime.now(timezone.utc).isoformat()})
    write_json(output_dir / "frozen_verification.json", frozen["verification"])
    write_json(output_dir / "parity_report.json", {"all_ok": all_parity_ok, "models": parity, "roman_pilot": pilot_parity})
    write_json(output_dir / "rescored_metrics.json", rescored)
    write_json(output_dir / "confidence_intervals_primary_slice.json", ci)
    write_json(output_dir / "paired_tests_primary_slice.json", paired)
    write_json(output_dir / "roman_pilot_rescored.json", {"v1": pilot_v1, "v2": pilot_v2})
    write_jsonl(output_dir / "protocol_changes_qa.jsonl", changes)
    write_jsonl(
        output_dir / "per_item_qa_primary_slice.jsonl",
        ({"system": name, "variant": label, **item} for (name, label), items in per_item_qa.items() for item in items),
    )
    write_jsonl(
        output_dir / "per_item_summary_primary_slice.jsonl",
        ({"system": name, "protocol": protocol, **item} for (name, protocol), items in per_item_summary.items() for item in items),
    )
    summary_md = render_summary(rescored, ci, paired, all_parity_ok, parity, pilot_v1, pilot_v2, len(changes))
    (output_dir / "SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)
    print(f"\nAll outputs written to {output_dir}")
    return 0 if all_parity_ok else 1


def run_rows(run: dict) -> list:
    return run["qa"]


def render_summary(rescored, ci, paired, all_parity_ok, parity, pilot_v1, pilot_v2, n_changes) -> str:
    primary = historical.PRIMARY_SLICE
    lines = [
        "# Phase 1 — Historical re-scoring summary",
        "",
        f"Parity with archived metrics (v1/strict): **{'PASS' if all_parity_ok else 'FAIL'}**",
    ]
    for name, mismatches in parity.items():
        if mismatches:
            lines.append(f"- {name}: " + "; ".join(mismatches[:10]))
    lines += [
        "",
        f"## QA, primary slice ({primary}) — point estimate [95% bootstrap CI]",
        "",
        "| System | Variant | Overall F1 | EM | HasAns F1 | NoAns acc |",
        "|---|---|---|---|---|---|",
    ]

    def fmt(entry):
        return f"{entry['mean']:.2f} [{entry['ci_low']:.2f}, {entry['ci_high']:.2f}]"

    for name in ("qwen", "llama", "alif", "always_abstain"):
        for variant in ("v1_strict", "v2_strict", "v2_lenient"):
            entry = ci[name][variant]
            lines.append(
                f"| {name} | {variant} | {fmt(entry['qa_token_f1'])} | {fmt(entry['qa_exact_match'])} | "
                f"{fmt(entry['has_ans_f1'])} | {fmt(entry['no_ans_accuracy'])} |"
            )
    lines += [
        "",
        "## Summarisation ROUGE-L, primary slice — point estimate [95% CI]",
        "",
        "| System | v1 | v2 |",
        "|---|---|---|",
    ]
    for name in ("qwen", "llama", "alif", "lead1", "lead2"):
        lines.append(f"| {name} | {fmt(ci[name]['v1_rouge']['rougeL'])} | {fmt(ci[name]['v2_rouge']['rougeL'])} |")
    lines += [
        "",
        "## Paired comparisons (v2 strict), difference A − B in points",
        "",
        "| Metric | A | B | Diff | 95% CI | perm. p | Holm p |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in paired:
        boot = entry["paired_bootstrap"]
        lines.append(
            f"| {entry['metric']} | {entry['system_a']} | {entry['system_b']} | {boot['difference']:.2f} | "
            f"[{boot['ci_low']:.2f}, {boot['ci_high']:.2f}] | {entry['paired_permutation']['p_value']:.4f} | "
            f"{entry['permutation_p_holm']:.4f} |"
        )
    lines += [
        "",
        "## Roman Urdu pilot transliteration (13 pairs)",
        "",
        "| Protocol | EM % | CER % | CER (no spaces) % | WER % |",
        "|---|---|---|---|---|",
    ]
    for result in (pilot_v1, pilot_v2):
        s = result["summary"]
        lines.append(
            f"| {result['protocol']} | {s['exact_match_pct']:.2f} | {s['cer_pct']:.2f} | "
            f"{s['cer_nospace_pct']:.2f} | {s['wer_pct']:.2f} |"
        )
    lines += ["", f"QA items whose score changes across protocols: {n_changes} (see protocol_changes_qa.jsonl)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
