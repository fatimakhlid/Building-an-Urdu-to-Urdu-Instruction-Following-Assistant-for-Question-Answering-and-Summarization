#!/usr/bin/env python
"""Phase 6, step 3 (CPU): Roman Urdu results.

Reads the Phase 6 data (hash-checked) and generations, writes results_v2/phase6_scores/:
  SUMMARY.md, scores.json, per_item/<model>.jsonl, f1_by_condition.png (if matplotlib is installed)

Reports (pre-registered, IMPLEMENTATION_LOG.md "Phase 6 — pre-registration phase6_v1"):
  QA strict F1 / answerable F1 / no-answer accuracy per condition (bootstrap CIs); cross-script consistency
  with the Urdu condition; F1 by CER bucket of the back-transliterated question (error propagation);
  transliteration quality (round trip on the 300 questions, Dakshina human romanizations);
  4 paired permutation tests with Holm correction; engine effect vs Phase 4 on the same items (descriptive).

Usage:  python scripts/score_phase6.py     (or --smoke after a smoke generation)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.io_utils import read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402
from urdu_assistant.metrics import aggregate_transliteration, tokenize, transliteration_item  # noqa: E402
from urdu_assistant.roman import CONDITIONS, NOISE_LEVELS, bucket_labels, cer_bucket  # noqa: E402
from urdu_assistant.scoring import align, score_qa  # noqa: E402
from urdu_assistant.stats import bootstrap_ci, holm_bonferroni, paired_permutation  # noqa: E402

SMOKE_ITEMS = 3


def ci(values):
    r = bootstrap_ci([100 * v for v in values])
    return [round(r["ci_low"], 2), round(r["ci_high"], 2)]


def cer_pct(item: dict) -> float:
    return 100 * item["character_edits"] / item["reference_characters"] if item["reference_characters"] else 0.0


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase6_roman.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = yaml.safe_load((PROJECT_ROOT / config["source_config"]).read_text(encoding="utf-8"))
    suffix = "_smoke" if args.smoke else ""
    gen_dir, out_dir = PROJECT_ROOT / (config["output_dir"] + suffix), PROJECT_ROOT / (config["scores_dir"] + suffix)
    edges = config["scoring"]["cer_buckets"]

    manifest = json.loads((PROJECT_ROOT / config["manifest"]).read_text(encoding="utf-8"))
    files = {}
    for key, entry in manifest["files"].items():
        path = PROJECT_ROOT / entry["path"]
        if sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"{path} does not match its manifest.")
        files[key] = read_jsonl(path)
    items = files["qa_roman"][:SMOKE_ITEMS] if args.smoke else files["qa_roman"]
    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, source["data_manifest"], source["frozen_manifest"])
    test = {r["id"]: r for r in evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", config["items"]["split"])}
    rows = [test[i["id"]] for i in items]

    # Transliteration quality (model-only; independent of the QA model)
    translit = {}
    for variant in ["clean"] + [f"noisy{k}" for k in NOISE_LEVELS]:
        per = [transliteration_item(i["q_urdu"], i[f"q_back_{variant}"]) for i in items]
        translit[f"round_trip_{variant}"] = aggregate_transliteration(per)
        for i, p in zip(items, per):
            i[f"cer_{variant}"] = cer_pct(p)
    if "dakshina" in files:
        translit["dakshina_roman_to_urdu"] = aggregate_transliteration(
            [transliteration_item(d["reference_urdu"], d["prediction_urdu"]) for d in files["dakshina"]])
    noise_stats = {f"noisy{k}": sum(i[f"noisy{k}_words_changed"] for i in items) / len(items) for k in NOISE_LEVELS}

    results, tests_all = {}, {}
    model_dirs = sorted(p for p in gen_dir.glob("*/qa_conditions.jsonl")) if gen_dir.is_dir() else []
    if not model_dirs:
        raise SystemExit(f"No generations in {gen_dir}. Run: python scripts/generate_roman_qa.py{' --smoke' if args.smoke else ''}")
    for path in model_dirs:
        model = path.parent.name
        by_cond = {}
        for r in read_jsonl(path):
            by_cond.setdefault(r["condition"], {})[r["id"]] = r
        missing = [c for c in CONDITIONS if c not in by_cond]
        if missing:
            raise SystemExit(f"{model}: conditions missing {missing}. Finish generation first (it resumes).")
        scored = {c: score_qa(rows, align(rows, by_cond[c]), "strict") for c in CONDITIONS}
        f1 = {c: [x["token_f1"] for x in scored[c]["items"]] for c in CONDITIONS}
        urdu_items = scored["urdu"]["items"]
        res = {"conditions": {}, "cer_buckets": {}}
        for c in CONDITIONS:
            agg, its = scored[c]["aggregate"], scored[c]["items"]
            preds = align(rows, by_cond[c])
            urdu_preds = align(rows, by_cond["urdu"])
            res["conditions"][c] = {
                "token_f1": agg["token_f1"], "ci": ci(f1[c]), "exact_match": agg["exact_match"],
                "answerable_f1": agg["has_ans_f1"], "no_answer_accuracy": agg["no_ans_accuracy"],
                "same_answer_as_urdu_pct": round(100 * sum(tokenize(p["prediction"]) == tokenize(u["prediction"])
                                                           for p, u in zip(preds, urdu_preds)) / len(rows), 2),
                "same_decision_as_urdu_pct": round(100 * sum(a["abstained"] == b["abstained"]
                                                             for a, b in zip(its, urdu_items)) / len(rows), 2),
            }
        for variant in ["clean"] + [f"noisy{k}" for k in NOISE_LEVELS]:
            cond = "roman_pipeline" if variant == "clean" else f"{variant}_pipeline"
            buckets = {label: [] for label in bucket_labels(edges)}
            for item, value in zip(items, f1[cond]):
                buckets[cer_bucket(item[f"cer_{variant}"], edges)].append(value)
            res["cer_buckets"][cond] = {k: {"n": len(v), "token_f1": round(100 * sum(v) / len(v), 2) if v else None}
                                        for k, v in buckets.items()}
        tests = []
        for a, b in config["scoring"]["comparisons"]:
            p = paired_permutation([100 * v for v in f1[a]], [100 * v for v in f1[b]])
            tests.append({"a": a, "b": b, "difference": round(p["difference"], 2), "p": p["p_value"]})
        for t, adj in zip(tests, holm_bonferroni([t["p"] for t in tests])):
            t["p_holm"] = adj
        tests_all[model] = tests
        # engine effect: Phase 4 bf16 output of the same model on the same items (descriptive)
        p4 = evalsets.predictions_path(PROJECT_ROOT / source["output_dir"], model, "zero_shot", "qa", config["items"]["split"])
        if p4.is_file():
            p4_scored = score_qa(rows, align(rows, {r["id"]: r for r in read_jsonl(p4)}), "strict")["aggregate"]
            res["phase4_bf16_same_items_f1"] = p4_scored["token_f1"]
        results[model] = res
        write_jsonl(out_dir / "per_item" / f"{model}.jsonl", [
            {"id": i["id"], "is_impossible": i["is_impossible"], **{f"cer_{v}": round(i[f"cer_{v}"], 2) for v in
             ["clean"] + [f"noisy{k}" for k in NOISE_LEVELS]},
             **{f"f1_{c}": f1[c][n] for c in CONDITIONS}} for n, i in enumerate(items)])

    write_json(out_dir / "scores.json", {"config_version": config["version"], "smoke": args.smoke, "n_items": len(items),
                                         "transliteration": translit, "noise_words_changed_mean": noise_stats,
                                         "models": results, "tests": tests_all})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for model, res in results.items():
            fig, ax = plt.subplots(figsize=(6, 3.5))
            vals = [res["conditions"][c]["token_f1"] for c in CONDITIONS]
            ax.bar(range(len(CONDITIONS)), vals, color=["#4c72b0"] + ["#dd8452", "#55a868"] * 4)
            ax.set_xticks(range(len(CONDITIONS)))
            ax.set_xticklabels(CONDITIONS, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("QA F1 (strict)")
            ax.set_title(f"{model}: question script / spelling noise")
            fig.tight_layout()
            fig.savefig(out_dir / f"f1_by_condition_{model}.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("matplotlib not installed: plot skipped.")

    md = [f"# Phase 6 — Roman Urdu input (C2) · {config['version']}{' · SMOKE' if args.smoke else ''}", "",
          f"{len(items)} QA test items (contexts in Urdu script). Roman Urdu questions are SYNTHETIC "
          "(M2M100 Urdu→Roman + rule-based spelling noise); no human-written Roman questions. Strict token F1, 95 % bootstrap CIs.",
          "", "## Transliteration quality", "", "| set | n | CER % | WER % | exact % |", "|---|---:|---:|---:|---:|"]
    for name, agg in translit.items():
        md.append(f"| {name} | {agg['n']} | {fmt(agg['cer_pct'])} | {fmt(agg['wer_pct'])} | {fmt(agg['exact_match_pct'])} |")
    md += ["", "Round trip = Urdu question → Roman → Urdu with the same model family (optimistic). Dakshina = human "
           "romanizations; the models were fine-tuned on Dakshina and held-out sentences are undocumented, so this is an upper bound.",
           f"Mean words changed by noise: " + ", ".join(f"{k} {v:.2f}" for k, v in noise_stats.items()) + "."]
    for model, res in results.items():
        md += ["", f"## {model}: QA by condition", "",
               "| condition | F1 [CI] | EM | answerable F1 | no-answer acc | same answer as Urdu % | same answer/abstain decision % |",
               "|---|---|---:|---:|---:|---:|---:|"]
        for c in CONDITIONS:
            d = res["conditions"][c]
            md.append(f"| {c} | {fmt(d['token_f1'])} [{d['ci'][0]}, {d['ci'][1]}] | {fmt(d['exact_match'])} | "
                      f"{fmt(d['answerable_f1'])} | {fmt(d['no_answer_accuracy'])} | {fmt(d['same_answer_as_urdu_pct'])} | "
                      f"{fmt(d['same_decision_as_urdu_pct'])} |")
        if "phase4_bf16_same_items_f1" in res:
            md.append(f"\nEngine effect (descriptive): Phase 4 bf16 on the same items F1 {res['phase4_bf16_same_items_f1']:.2f} "
                      f"vs this run's Urdu condition {res['conditions']['urdu']['token_f1']:.2f}.")
        md += ["", "### Error propagation: pipeline F1 by CER of the back-transliterated question", "",
               "| condition | " + " | ".join(bucket_labels(edges)) + " |", "|---|" + "---:|" * len(bucket_labels(edges))]
        for cond, b in res["cer_buckets"].items():
            md.append(f"| {cond} | " + " | ".join(f"{fmt(v['token_f1'])} (n={v['n']})" for v in b.values()) + " |")
        md += ["", "### Pre-registered paired tests (strict F1, permutation p, Holm over 4)", "",
               "| A | B | A − B | p | p (Holm) |", "|---|---|---:|---:|---:|"]
        for t in tests_all[model]:
            md.append(f"| {t['a']} | {t['b']} | {t['difference']:+.2f} | {t['p']:.4f} | {t['p_holm']:.4f} |")
    (out_dir / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWritten to {out_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
