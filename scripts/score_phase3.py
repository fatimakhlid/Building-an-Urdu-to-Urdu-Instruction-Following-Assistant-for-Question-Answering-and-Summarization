#!/usr/bin/env python
"""Phase 3 (local, CPU): score the baseline predictions.

Reads results_v2/phase3_generations/ (or *_smoke with --smoke) and writes
results_v2/phase3_scores/ (always regenerated; it is derived data):

  scores.json        aggregates, 95 % bootstrap CIs, diagnostics, dev-based selection
  comparisons.json   pre-registered paired tests on the TEST splits, Holm-corrected
  per_item/*.jsonl   per-item scores (for any later statistic)
  SUMMARY.md         readable tables

Missing or incomplete prediction files are reported and skipped, so partial
results can be scored while generation is still running.

Usage:  python scripts/score_phase3.py [--smoke]
        python scripts/score_phase3.py --config configs/phase4_qlora.yaml   (Phase 4)

A config may set ``scores_dir`` (default results_v2/phase3_scores), its own pre-registered
``scoring.comparisons`` (default: the Phase 3 family below) and ``scoring.reference_generations``
(earlier generations scored again as reference systems, read-only).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.baselines import lead_k  # noqa: E402
from urdu_assistant.io_utils import read_jsonl, write_json, write_jsonl  # noqa: E402
from urdu_assistant.metrics import NO_ANSWER_URDU, make_rouge_scorer  # noqa: E402
from urdu_assistant.scoring import (  # noqa: E402
    PRIMARY,
    align,
    diagnostics,
    make_chrf,
    per_item_vector,
    score_instructions,
    score_qa,
    score_summaries,
    select_on_dev,
)
from urdu_assistant.stats import bootstrap_ci, holm_bonferroni, paired_bootstrap, paired_permutation  # noqa: E402

HISTORICAL = {"hist_qwen1.5b": "results/qwen", "hist_llama8b_nf4": "results/llama", "hist_alif3b_gguf": "results/alif"}

# Pre-registered comparison family on TEST splits (a, b, task). Holm over all available ones.
# Local amendment (phase3_local_v1, before any output): the 8B models no longer run few-shot
# summaries, so those two tests are replaced by Qwen-1.5B tests (the Phase 4 fine-tuning base).
# Still 12 comparisons.
COMPARISONS = [
    (("llama8b", "zero_shot"), ("always_abstain", "baseline"), "qa"),
    (("alif8b", "zero_shot"), ("always_abstain", "baseline"), "qa"),
    (("qwen1.5b", "zero_shot"), ("always_abstain", "baseline"), "qa"),
    (("llama8b", "zero_shot"), ("alif8b", "zero_shot"), "qa"),
    (("llama8b", "few_shot"), ("llama8b", "zero_shot"), "qa"),
    (("alif8b", "few_shot"), ("alif8b", "zero_shot"), "qa"),
    (("llama8b", "zero_shot"), ("lead2", "baseline"), "summarization"),
    (("alif8b", "zero_shot"), ("lead2", "baseline"), "summarization"),
    (("llama8b", "zero_shot"), ("alif8b", "zero_shot"), "summarization"),
    (("qwen1.5b", "zero_shot"), ("lead2", "baseline"), "summarization"),
    (("qwen1.5b", "few_shot"), ("qwen1.5b", "zero_shot"), "summarization"),
    (("llama8b", "zero_shot"), ("alif8b", "zero_shot"), "instruction"),
]


def config_comparisons(config):
    """The config's pre-registered family, else the Phase 3 one. Entries: [[model, setting], [model, setting], task]."""
    custom = (config.get("scoring") or {}).get("comparisons")
    if not custom:
        return COMPARISONS
    return [(tuple(a), tuple(b), task) for a, b, task in custom]


def ci(values):
    result = bootstrap_ci([100 * v for v in values])
    return [round(result["ci_low"], 2), round(result["ci_high"], 2)]


def score_task(task, rows, preds, rouge, chrf, label_categories=()):
    if task == "qa":
        strict = score_qa(rows, preds, "strict")
        lenient = score_qa(rows, preds, "lenient")
        # POST-HOC sensitivity analysis (abstention without final "ہے"), never the primary metric.
        variant = score_qa(rows, preds, "variant")
        return strict["aggregate"], strict["items"], {
            "lenient": lenient["aggregate"], "abstention_variant": variant["aggregate"],
            "_variant_items": variant["items"],
        }
    if task == "summarization":
        result = score_summaries(rows, preds, rouge)
        return result["aggregate"], result["items"], {}
    result = score_instructions(rows, preds, rouge, chrf, label_categories)
    return result["aggregate"], result["items"], {}


def primary_key(task, chrf):
    return "rougeL" if task == "instruction" and chrf is None else PRIMARY[task]


VARIANT_NOTE = ("† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md "
                "'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final "
                "'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.")


def variant_cell(record):
    v = record["abstention_variant"]
    low, high = v["primary_ci95"]
    return f"{fmt(v['token_f1'])} [{low:.1f}, {high:.1f}]"


def fmt(value):
    return "–" if value is None else f"{value:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase3_baselines.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    suffix = "_smoke" if args.smoke else ""
    gen_dir = PROJECT_ROOT / (config["output_dir"] + suffix)
    out_dir = PROJECT_ROOT / (config.get("scores_dir", "results_v2/phase3_scores") + suffix)
    comparison_family = config_comparisons(config)
    if out_dir.exists():
        shutil.rmtree(out_dir)  # derived data: always rebuilt from the predictions
    (out_dir / "per_item").mkdir(parents=True)

    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, config["data_manifest"], config["frozen_manifest"])
    rouge, chrf = make_rouge_scorer("v2"), make_chrf()
    if chrf is None:
        print("NOTE: sacrebleu not installed -> instruction primary metric falls back to ROUGE-L "
              "(pip install -r requirements-phase3.txt).")

    label_categories = tuple((config.get("scoring") or {}).get("label_categories") or ())
    runs_by_model = {model: evalsets.model_runs(config, model) for model in config["models"]}
    results, vectors, variant_vectors, status = {}, {}, {}, []
    splits_by_task = {}
    for runs in [config["runs"], *runs_by_model.values()]:
        for setting_runs in runs.values():
            for task, splits in setting_runs.items():
                splits_by_task.setdefault(task, set()).update(splits)

    for task, splits in splits_by_task.items():
        key = primary_key(task, chrf)
        for split in sorted(splits):
            rows = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, task, split)
            if args.smoke:
                rows = rows[:5]
            entries = {}
            # trivial baselines
            if task == "qa":
                preds = [{"prediction": NO_ANSWER_URDU} for _ in rows]
                entries[("always_abstain", "baseline")] = (preds, None)
            if task == "summarization":
                for k in (1, 2):
                    preds = [{"prediction": lead_k(r["text"], k)} for r in rows]
                    entries[(f"lead{k}", "baseline")] = (preds, None)
            # historical midterm predictions on the frozen sets
            if split == "frozen" and not args.smoke:
                for name, folder in HISTORICAL.items():
                    file = PROJECT_ROOT / folder / ("qa_predictions.jsonl" if task == "qa" else "summary_predictions.jsonl")
                    by_id = {r["sample_id"]: r for r in read_jsonl(file)}
                    entries[(name, "historical")] = (align(rows, by_id), None)
            # Phase 3 generations
            for model, runs in runs_by_model.items():
                for setting, setting_runs in runs.items():
                    if split not in setting_runs.get(task, []):
                        continue
                    path = evalsets.predictions_path(gen_dir, model, setting, task, split)
                    if not path.is_file():
                        status.append(f"missing: {path.relative_to(PROJECT_ROOT)}")
                        continue
                    by_id = {r["id"]: r for r in read_jsonl(path)}
                    try:
                        preds = align(rows, by_id)
                    except ValueError as error:
                        status.append(f"incomplete: {path.relative_to(PROJECT_ROOT)} ({error})")
                        continue
                    entries[(model, setting)] = (preds, diagnostics(preds))
            # earlier generations as read-only reference systems (Phase 4: the Phase 3 baselines)
            for ref in (config.get("scoring") or {}).get("reference_generations") or []:
                for setting in ref["settings"]:
                    path = evalsets.predictions_path(PROJECT_ROOT / ref["dir"], ref["model"], setting, task, split)
                    if not path.is_file():
                        continue
                    by_id = {r["id"]: r for r in read_jsonl(path)}
                    try:
                        entries[(ref["name"], setting)] = (align(rows, by_id), diagnostics(align(rows, by_id)))
                    except ValueError as error:
                        status.append(f"incomplete reference: {path.relative_to(PROJECT_ROOT)} ({error})")

            for (model, setting), (preds, diag) in entries.items():
                aggregate, items, extra = score_task(task, rows, preds, rouge, chrf, label_categories)
                variant_items = extra.pop("_variant_items", None)
                vector = per_item_vector(items, key)
                record = {
                    "task": task, "split": split, "model": model, "setting": setting,
                    "primary_metric": key, "primary": round(100 * sum(vector) / len(vector), 2),
                    "primary_ci95": ci(vector), "aggregate": aggregate, **extra,
                }
                if diag:
                    record["diagnostics"] = diag
                results[f"{model}|{setting}|{task}|{split}"] = record
                vectors[(model, setting, task, split)] = vector
                if variant_items is not None:
                    variant_vectors[(model, setting, task, split)] = per_item_vector(variant_items, key)
                    record["abstention_variant"]["primary_ci95"] = ci(variant_vectors[(model, setting, task, split)])
                write_jsonl(out_dir / "per_item" / f"{model}__{setting}__{task}_{split}.jsonl", items)

    # model selection on DEV (which setting carries forward as "the" baseline of each model)
    selection = {}
    for task in splits_by_task:
        dev, with_test = {}, []
        for (model, setting, t, split), vector in vectors.items():
            if t != task or model not in runs_by_model:
                continue
            if split == "dev":
                dev.setdefault(model, {})[setting] = sum(vector) / len(vector)
            elif split == "test":
                with_test.append(model)
        selection[task] = select_on_dev(dev, sorted(set(with_test)))

    # pre-registered paired tests on TEST
    comparisons = []
    for a, b, task in comparison_family:
        va, vb = vectors.get((*a, task, "test")), vectors.get((*b, task, "test"))
        if va is None or vb is None:
            continue
        perm = paired_permutation([100 * x for x in va], [100 * x for x in vb])
        boot = paired_bootstrap([100 * x for x in va], [100 * x for x in vb])
        comparisons.append({
            "task": task, "a": "/".join(a), "b": "/".join(b), "metric": primary_key(task, chrf),
            "difference": round(boot["difference"], 2), "ci95": [round(boot["ci_low"], 2), round(boot["ci_high"], 2)],
            "p_permutation": perm["p_value"],
        })
    for comparison, adjusted in zip(comparisons, holm_bonferroni([c["p_permutation"] for c in comparisons])):
        comparison["p_holm"] = adjusted

    # POST-HOC sensitivity: the same QA comparisons with the abstention-variant metric.
    # Own family (Holm over these 6 only); reported separately, never replaces the table above.
    sensitivity = []
    for a, b, task in comparison_family:
        if task != "qa":
            continue
        va, vb = variant_vectors.get((*a, task, "test")), variant_vectors.get((*b, task, "test"))
        if va is None or vb is None:
            continue
        perm = paired_permutation([100 * x for x in va], [100 * x for x in vb])
        boot = paired_bootstrap([100 * x for x in va], [100 * x for x in vb])
        sensitivity.append({
            "task": task, "a": "/".join(a), "b": "/".join(b), "metric": "token_f1 (abstention variant, post-hoc)",
            "difference": round(boot["difference"], 2), "ci95": [round(boot["ci_low"], 2), round(boot["ci_high"], 2)],
            "p_permutation": perm["p_value"],
        })
    for comparison, adjusted in zip(sensitivity, holm_bonferroni([c["p_permutation"] for c in sensitivity])):
        comparison["p_holm"] = adjusted
    write_json(out_dir / "comparisons_abstention_variant.json", sensitivity)

    variant_selection = {}
    dev = {}
    for (model, setting, t, split), vector in variant_vectors.items():
        if t == "qa" and split == "dev" and model in runs_by_model:
            dev.setdefault(model, {})[setting] = sum(vector) / len(vector)
    with_test = sorted({m for (m, _, t, sp) in variant_vectors if t == "qa" and sp == "test" and m in runs_by_model})
    variant_selection["qa"] = select_on_dev(dev, with_test)

    write_json(out_dir / "scores.json", {"results": results, "selected_on_dev": selection,
                                          "selected_on_dev_abstention_variant": variant_selection, "status": status})
    write_json(out_dir / "comparisons.json", comparisons)

    # readable summary
    title = "Phase 3 — Baseline scores" if "scores_dir" not in config else f"Scores — {config['version']}"
    lines = [f"# {title}" + (" (SMOKE: 5 items per split, not results)" if args.smoke else ""), ""]
    lines += ["Primary metrics: QA token F1 (v2, strict, multi-reference) · summaries ROUGE-L (v2) · "
              f"instructions {primary_key('instruction', chrf)}. 95 % bootstrap CIs in brackets.", ""]
    for task in ("qa", "summarization", "instruction"):
        if task not in splits_by_task:
            continue
        for split in ("test", "dev", "frozen"):
            recs = [r for r in results.values() if r["task"] == task and r["split"] == split]
            if not recs:
                continue
            lines += [f"## {task} · {split}", ""]
            if task == "qa":
                lines += ["| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |",
                          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            elif task == "summarization":
                lines += ["| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |", "|---|---|---|---:|---:|---:|---:|"]
            else:
                lines += ["| model | setting | primary [CI] | ROUGE-L | label match | label exact | mostly Urdu % | at limit |",
                          "|---|---|---|---:|---:|---:|---:|---:|"]
            for r in sorted(recs, key=lambda r: -r["primary"]):
                agg, d = r["aggregate"], r.get("diagnostics", {})
                head = f"| {r['model']} | {r['setting']} | {r['primary']:.2f} [{r['primary_ci95'][0]:.1f}, {r['primary_ci95'][1]:.1f}]"
                if task == "qa":
                    lines.append(f"{head} | {fmt(agg['exact_match'])} | {fmt(agg['has_ans_f1'])} | {fmt(agg['no_ans_accuracy'])} | "
                                 f"{fmt(r['lenient']['token_f1'])} | {variant_cell(r)} | {fmt(r['abstention_variant']['no_ans_accuracy'])} | "
                                 f"{d.get('input_truncated', '–')} | {d.get('hit_output_limit', '–')} |")
                elif task == "summarization":
                    lines.append(f"{head} | {fmt(agg['rouge1'])} | {fmt(agg['rouge2'])} | {d.get('input_truncated', '–')} | {d.get('hit_output_limit', '–')} |")
                else:
                    lines.append(f"{head} | {fmt(agg['rougeL'])} | {fmt(agg.get('label_match'))} | {fmt(agg.get('label_exact'))} | "
                                 f"{fmt(agg['mostly_urdu_pct'])} | {d.get('hit_output_limit', '–')} |")
            lines.append("")
            if task == "qa":
                lines += [VARIANT_NOTE, ""]
            if task == "instruction":
                lines += [f"Label match/exact: only the {', '.join(label_categories) or '–'} items (one-word references).", ""]
                cats = sorted({c for r in recs for c in r["aggregate"].get("by_category", {})})
                if cats and any(r["setting"] != "baseline" for r in recs):
                    key = primary_key(task, chrf)
                    lines += [f"By category ({key}; label match in brackets where defined):", "",
                              "| model | setting | " + " | ".join(cats) + " |", "|---|---|" + "---:|" * len(cats)]
                    for r in sorted(recs, key=lambda r: -r["primary"]):
                        cells = []
                        for c in cats:
                            cat = r["aggregate"]["by_category"].get(c, {})
                            cell = fmt(cat.get(key))
                            if cat.get("label_match") is not None:
                                cell += f" ({cat['label_match']:.0f})"
                            cells.append(cell)
                        lines.append(f"| {r['model']} | {r['setting']} | " + " | ".join(cells) + " |")
                    lines.append("")
    lines += ["## Setting selected on DEV (carried forward as each model's baseline)", "",
              "Models without a dev run for a task ran zero-shot only there (reduced 8B plan) -> zero_shot.", ""]
    for task, chosen in selection.items():
        lines.append(f"- {task}: " + ", ".join(f"{m} → {s}" for m, s in sorted(chosen.items())))
    lines += ["", "## Pre-registered paired tests (TEST splits, permutation p, Holm-corrected)", "",
              "| task | A | B | metric | A − B [95 % CI] | p | p (Holm) |", "|---|---|---|---|---|---:|---:|"]
    for c in comparisons:
        lines.append(f"| {c['task']} | {c['a']} | {c['b']} | {c['metric']} | {c['difference']:+.2f} "
                     f"[{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['p_permutation']:.4f} | {c['p_holm']:.4f} |")
    lines += ["", "## Post-hoc sensitivity: QA tests with the abstention variant† (TEST, own Holm family)", "",
              VARIANT_NOTE, "",
              f"| task | A | B | A − B [95 % CI] | p | p (Holm, {len(sensitivity)}) |", "|---|---|---|---|---:|---:|"]
    for c in sensitivity:
        lines.append(f"| {c['task']} | {c['a']} | {c['b']} | {c['difference']:+.2f} "
                     f"[{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['p_permutation']:.4f} | {c['p_holm']:.4f} |")
    lines += ["", "QA setting selected on DEV with the variant†: "
              + ", ".join(f"{m} → {s}" for m, s in sorted(variant_selection.get("qa", {}).items()))]
    if status:
        lines += ["", "## Not scored", ""] + [f"- {s}" for s in status]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out_dir.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
