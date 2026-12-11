#!/usr/bin/env python
"""Phase 5 (C1), CPU part: threshold on dev, then answerability results on test/frozen.

Reads the confidence files of scripts/compute_confidence.py and the Phase 4 greedy
outputs (read-only), and writes results_v2/phase5_scores/:
  scores.json                    all numbers
  SUMMARY.md                     tables for the report
  per_item/<model>__<split>.jsonl  margin, decision, prediction, F1 per item
  risk_coverage_test.png, reliability_test.png   (if matplotlib is installed)

No GPU, no model. Pre-registered rules: IMPLEMENTATION_LOG.md "Phase 5 — pre-registration phase5_v1".

Usage:
  python scripts/score_phase5.py            # after compute_confidence.py finished for both models
  python scripts/score_phase5.py --smoke    # check the pipeline on the smoke outputs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import answerability as ans  # noqa: E402
from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.io_utils import read_jsonl, write_json, write_jsonl  # noqa: E402
from urdu_assistant.metrics import NO_ANSWER_URDU, QAConfig, score_qa_item  # noqa: E402
from urdu_assistant.scoring import align, gold_answers, score_qa  # noqa: E402
from urdu_assistant.stats import bootstrap_ci, holm_bonferroni, paired_permutation  # noqa: E402

SMOKE_ITEMS = 5
STRICT = QAConfig(protocol="v2", abstention="strict")


def item_table(rows, records):
    """Per item: margin, best answer and the F1 it would get when answering / abstaining."""
    table = []
    for row, rec in zip(rows, records):
        best = ans.best_answer(rec["candidates"])
        golds = gold_answers(row)
        f1_answer = 0.0
        if best is not None:
            f1_answer = score_qa_item(best["text"], golds[0] if golds else "", row["is_impossible"], STRICT,
                                      references=golds or None)["token_f1"]
        m = ans.margin(rec["lp_abstain"], best["lp_seq"] if best else None)
        rank1 = next((c for c in rec["candidates"] if c["rank"] == 1), None)
        table.append({
            "id": row["id"],
            "is_impossible": bool(row["is_impossible"]),
            "lp_abstain": rec["lp_abstain"],
            "lp_answer": best["lp_seq"] if best else None,
            "margin": m,
            "p_unanswerable": ans.sigmoid(m),
            "best_answer": best["text"] if best else None,
            "best_answer_rank": best["rank"] if best else None,
            "f1_answer": f1_answer,
            "f1_abstain": 1.0 if row["is_impossible"] else 0.0,
            "rank1_text": rank1["text"] if rank1 else "",
        })
    return table


def json_safe(x):
    """Our JSON writer refuses inf/NaN: write +-inf as the strings "+inf" / "-inf"."""
    if isinstance(x, float) and not math.isfinite(x):
        return "+inf" if x > 0 else ("-inf" if x < 0 else None)
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def ci(values):
    r = bootstrap_ci([100 * v for v in values])
    return [round(r["ci_low"], 2), round(r["ci_high"], 2)]


def fmt(x, digits=2):
    if x is None:
        return "–"
    if isinstance(x, float) and math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase5_answerability.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = yaml.safe_load((PROJECT_ROOT / config["source_config"]).read_text(encoding="utf-8"))
    suffix = "_smoke" if args.smoke else ""
    conf_dir = PROJECT_ROOT / (config["output_dir"] + suffix)
    out_dir = PROJECT_ROOT / (config["scores_dir"] + suffix)
    gen_dir = PROJECT_ROOT / config["phase4_generations"]
    n_bins = int(config["calibration"]["ece_bins"])

    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, source["data_manifest"], source["frozen_manifest"])
    rows_by_split = {}
    for split in config["splits"]:
        rows = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", split)
        rows_by_split[split] = rows[:SMOKE_ITEMS] if args.smoke else rows

    results, per_item_f1 = {}, {}
    curves = {}
    for model in config["models"]:
        tables = {}
        for split, rows in rows_by_split.items():
            path = conf_dir / model / f"qa_{split}.jsonl"
            if not path.is_file():
                raise SystemExit(f"Missing {path}. Run on the GPU first: python scripts/compute_confidence.py{' --smoke' if args.smoke else ''}")
            records = align(rows, {r["id"]: r for r in read_jsonl(path)})
            tables[split] = item_table(rows, records)

        dev = tables["dev"]
        chosen = ans.select_threshold([t["margin"] for t in dev], [t["f1_answer"] for t in dev],
                                      [t["f1_abstain"] for t in dev])
        tau = chosen["tau"]
        results[model] = {"tau": tau, "dev_selection": chosen, "splits": {}}

        for split, table in tables.items():
            rows = rows_by_split[split]
            abstain = ans.decide([t["margin"] for t in table], tau)
            preds = [{"prediction": NO_ANSWER_URDU if a else t["best_answer"]} for a, t in zip(abstain, table)]
            thr = score_qa(rows, preds, "strict")

            greedy_path = evalsets.predictions_path(gen_dir, model, "zero_shot", "qa", split)
            greedy_preds = align(rows, {r["id"]: r for r in read_jsonl(greedy_path)})
            greedy = score_qa(rows, greedy_preds, "strict")
            agree = sum(t["rank1_text"].strip() == g["prediction"].strip() for t, g in zip(table, greedy_preds))

            margins = [t["margin"] for t in table]
            labels = [t["is_impossible"] for t in table]
            probs = [t["p_unanswerable"] for t in table]
            f1_ans = [t["f1_answer"] for t in table]
            rc = ans.risk_coverage(margins, f1_ans)
            summary = {}
            for name, scored in (("greedy", greedy), ("threshold", thr)):
                agg = scored["aggregate"]
                vec = [i["token_f1"] for i in scored["items"]]
                per_item_f1[(model, name, split)] = vec
                summary[name] = {
                    "token_f1": agg["token_f1"], "ci": ci(vec), "exact_match": agg["exact_match"],
                    "answerable_f1": agg["has_ans_f1"], "no_answer_accuracy": agg["no_ans_accuracy"],
                    "false_abstentions": agg["false_abstentions"],
                    "answers_on_unanswerable": agg["answers_on_unanswerable"],
                    "n_answerable": agg["answerable"]["n"],
                }
            results[model]["splits"][split] = {
                **summary,
                "n": len(rows),
                "no_answer_candidate_items": sum(t["best_answer"] is None for t in table),
                "rank1_reproduces_phase4_greedy": round(agree / len(rows), 4),
                "aurc": rc["aurc"],
                "oracle_aurc": ans.oracle_aurc(f1_ans),
                "auroc_unanswerable": ans.auroc(margins, labels),
                "ece": ans.expected_calibration_error(probs, labels, n_bins),
                "brier": ans.brier_score(probs, labels),
                "reliability": ans.reliability_bins(probs, labels, n_bins),
            }
            if split == "test":
                curves[model] = rc
            write_jsonl(out_dir / "per_item" / f"{model}__{split}.jsonl",
                        [json_safe({**t, "abstain": a, "prediction": p["prediction"],
                          "token_f1_threshold": i["token_f1"]}) for t, a, p, i in zip(table, abstain, preds, thr["items"])])

    # Pre-registered tests on TEST
    tests = []
    for a, b in config["comparisons"]:
        (ma, sa), (mb, sb) = a.split("/"), b.split("/")
        x, y = per_item_f1[(ma, sa, "test")], per_item_f1[(mb, sb, "test")]
        p = paired_permutation([100 * v for v in x], [100 * v for v in y])
        tests.append({"a": a, "b": b, "difference": round(p["difference"], 2), "p": p["p_value"]})
    for t, adj in zip(tests, holm_bonferroni([t["p"] for t in tests])):
        t["p_holm"] = adj
    write_json(out_dir / "scores.json", json_safe({"config_version": config["version"], "smoke": args.smoke,
                                                   "models": results, "tests": tests}))

    out_dir.mkdir(parents=True, exist_ok=True)
    # Plots (optional dependency)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        for model, rc in curves.items():
            ax.plot(rc["coverage"], rc["risk"], label=f"{model} (AURC {rc['aurc']:.3f})")
        ax.set_xlabel("coverage (fraction of questions answered)")
        ax.set_ylabel("risk (1 − mean F1 of answered)")
        ax.set_title("Risk–coverage, QA test")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "risk_coverage_test.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
        for model in results:
            bins = [b for b in results[model]["splits"]["test"]["reliability"] if b["n"]]
            ax.plot([b["mean_confidence"] for b in bins], [b["fraction_unanswerable"] for b in bins], marker="o",
                    label=f"{model} (ECE {results[model]['splits']['test']['ece']:.3f})")
        ax.set_xlabel("predicted P(unanswerable) = sigmoid(margin)")
        ax.set_ylabel("observed fraction unanswerable")
        ax.set_title("Reliability, QA test")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "reliability_test.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: plots skipped (numbers are in scores.json).")

    # SUMMARY.md
    lines = [f"# Phase 5 — answerability (C1) · {config['version']}{' · SMOKE' if args.smoke else ''}", "",
             "Decision: abstain if margin = logP(no-answer sentence) − logP(best non-abstention answer) ≥ τ; "
             "τ chosen on DEV (max strict F1). Greedy = the Phase 4 outputs. Strict token F1; 95 % bootstrap CIs.", ""]
    for model, res in results.items():
        lines.append(f"- **{model}**: τ = {fmt(res['tau'], 3)} (dev F1 at τ {100 * res['dev_selection']['dev_score']:.2f})")
    for split in config["splits"]:
        lines += ["", f"## qa · {split}", "",
                  "| model | decision | F1 [CI] | EM | answerable F1 | no-answer acc | false abstentions | answers on unanswerable |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for model, res in results.items():
            s = res["splits"][split]
            for name in ("greedy", "threshold"):
                d = s[name]
                lines.append(f"| {model} | {name} | {fmt(d['token_f1'])} [{d['ci'][0]}, {d['ci'][1]}] | {fmt(d['exact_match'])} | "
                             f"{fmt(d['answerable_f1'])} | {fmt(d['no_answer_accuracy'])} | "
                             f"{d['false_abstentions']}/{d['n_answerable']} | {d['answers_on_unanswerable']}/{s['n'] - d['n_answerable']} |")
        lines += ["", "| model | AURC ↓ | oracle AURC | AUROC (unanswerable) | ECE ↓ | Brier ↓ | items without an answer candidate | rank-1 = Phase 4 greedy |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for model, res in results.items():
            s = res["splits"][split]
            lines.append(f"| {model} | {fmt(s['aurc'], 3)} | {fmt(s['oracle_aurc'], 3)} | {fmt(s['auroc_unanswerable'], 3)} | "
                         f"{fmt(s['ece'], 3)} | {fmt(s['brier'], 3)} | {s['no_answer_candidate_items']} | "
                         f"{100 * s['rank1_reproduces_phase4_greedy']:.1f} % |")
    lines += ["", "## Pre-registered paired tests (TEST, strict F1, permutation p, Holm over 3)", "",
              "| A | B | A − B | p | p (Holm) |", "|---|---|---:|---:|---:|"]
    for t in tests:
        lines.append(f"| {t['a']} | {t['b']} | {t['difference']:+.2f} | {t['p']:.4f} | {t['p_holm']:.4f} |")
    lines += ["", "Limitations: no length normalisation of log-probs; best answer searched among the top-"
              f"{config['confidence']['top_k_first_tokens']} first tokens only; sigmoid(margin) is a relative "
              "probability (two options), so ECE describes that score, not a true P(unanswerable)."]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
