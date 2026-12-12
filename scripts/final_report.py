#!/usr/bin/env python
"""Phase 7 (tasks 7.2 + 7.5): consolidated result tables and efficiency report.

CPU only, a few seconds. Reads ONLY files that earlier phases wrote (never changes them):
  results_v2/phase3_scores/{scores,comparisons}.json
  results_v2/phase4_scores/{scores,comparisons}.json
  results_v2/phase5_scores/scores.json
  results_v2/phase6_scores/scores.json (optional; Roman Urdu section is added when it exists)
  results_v2/phase3_generations/*/run_info.json, phase4_generations/*/run_info.json,
  results_v2/phase4_training/train_info.json, phase5_confidence/*/run_info.json, phase6_generations/*/run_info.json
and writes results_v2/final_report/:
  RESULTS.md            main test table, frozen continuity table, every pre-registered test, efficiency
  main_results_test.csv the main table as CSV (for the paper / spreadsheets)
  efficiency.csv

Every number is copied from those files; nothing is recomputed or re-rounded beyond 2 decimals.

Usage:  python scripts/final_report.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
R = PROJECT_ROOT / "results_v2"
OUT = R / "final_report"

# (label shown in the paper, scores file, key prefix "model|setting")
SYSTEMS = [
    ("Always abstain (QA) / lead-2 (summaries)", None, None),
    ("Qwen2.5-1.5B fp16, zero-shot", "phase3", "qwen1.5b|zero_shot"),
    ("Qwen2.5-1.5B fp16, few-shot", "phase3", "qwen1.5b|few_shot"),
    ("Alif-1.0-8B Q4, zero-shot", "phase3", "alif8b|zero_shot"),
    ("Alif-1.0-8B Q4, few-shot", "phase3", "alif8b|few_shot"),
    ("Llama-3.1-8B Q4, zero-shot", "phase3", "llama8b|zero_shot"),
    ("Llama-3.1-8B Q4, few-shot", "phase3", "llama8b|few_shot"),
    ("Llama-3.1-8B bf16, zero-shot (control)", "phase4", "llama8b_bf16|zero_shot"),
    ("Llama-3.1-8B + QLoRA (ours), zero-shot", "phase4", "llama8b_qlora|zero_shot"),
]
THRESHOLD_SYSTEMS = [  # Phase 5: QA only
    ("Llama-3.1-8B bf16 + dev threshold", "llama8b_bf16"),
    ("Llama-3.1-8B + QLoRA + dev threshold (ours)", "llama8b_qlora"),
]
TASKS = [("qa", "QA F1"), ("summarization", "Summ. ROUGE-L"), ("instruction", "Instr. chrF++")]


def load(path: Path):
    if not path.is_file():
        raise SystemExit(f"Missing {path.relative_to(PROJECT_ROOT)}. Pull the latest results (git pull) first.")
    return json.loads(path.read_text(encoding="utf-8"))


def num(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def with_ci(value, ci):
    return "–" if value is None else f"{value:.2f} [{ci[0]:.1f}, {ci[1]:.1f}]"


def cell(results: dict, prefix: str, task: str, split: str = "test"):
    return results.get(f"{prefix}|{task}|{split}")


def main_rows(scores: dict, phase5: dict, split: str = "test") -> list:
    """One dict per system: primary metric + CI per task, and QA/instruction secondary numbers."""
    rows = []
    for label, phase, prefix in SYSTEMS:
        res = scores["phase4"]["results"] if phase in (None, "phase4") else scores["phase3"]["results"]
        if prefix is None:  # trivial baselines
            qa, summ, ins = (cell(res, "always_abstain|baseline", "qa", split),
                             cell(res, "lead2|baseline", "summarization", split), None)
        else:
            qa, summ, ins = (cell(res, prefix, t, split) for t, _ in TASKS)
        if not any((qa, summ, ins)):
            continue
        rows.append({
            "system": label,
            "qa_f1": qa and qa["primary"], "qa_ci": qa and qa["primary_ci95"],
            "qa_answerable_f1": qa and qa["aggregate"].get("has_ans_f1"),
            "qa_no_answer_acc": qa and qa["aggregate"].get("no_ans_accuracy"),
            "summ_rougeL": summ and summ["primary"], "summ_ci": summ and summ["primary_ci95"],
            "instr_chrf": ins and ins["primary"], "instr_ci": ins and ins["primary_ci95"],
            "instr_label_match": ins and ins["aggregate"].get("label_match"),
        })
    for label, model in THRESHOLD_SYSTEMS:
        s = phase5["models"][model]["splits"].get(split)
        if not s:
            continue
        t = s["threshold"]
        rows.append({
            "system": label, "qa_f1": t["token_f1"], "qa_ci": t["ci"],
            "qa_answerable_f1": t["answerable_f1"], "qa_no_answer_acc": t["no_answer_accuracy"],
            "summ_rougeL": None, "summ_ci": None, "instr_chrf": None, "instr_ci": None, "instr_label_match": None,
        })
    return rows


def all_tests(phase3_cmp: list, phase4_cmp: list, phase5: dict) -> list:
    """Every pre-registered test, tagged with its Holm family (each family corrected on its own)."""
    out = []
    for family, comparisons in (("Phase 3 (12 tests)", phase3_cmp), ("Phase 4 (8 tests)", phase4_cmp)):
        for c in comparisons:
            out.append({"family": family, "task": c["task"], "a": c["a"], "b": c["b"], "metric": c["metric"],
                        "difference": c["difference"], "ci95": c.get("ci95"), "p": c["p_permutation"], "p_holm": c["p_holm"]})
    for t in phase5["tests"]:
        out.append({"family": "Phase 5 (3 tests)", "task": "qa", "a": t["a"], "b": t["b"], "metric": "token_f1",
                    "difference": t["difference"], "ci95": None, "p": t["p"], "p_holm": t["p_holm"]})
    p6_path = R / "phase6_scores" / "scores.json"
    if p6_path.is_file() and not load(p6_path).get("smoke"):
        for model, tests in load(p6_path)["tests"].items():
            for t in tests:
                out.append({"family": f"Phase 6 ({len(tests)} tests, {model}, Q4)", "task": "qa", "a": t["a"],
                            "b": t["b"], "metric": "token_f1", "difference": t["difference"], "ci95": None,
                            "p": t["p"], "p_holm": t["p_holm"]})
    return out


def efficiency_rows() -> list:
    rows = []
    train = load(R / "phase4_training" / "train_info.json")
    rows.append({
        "stage": "Phase 4 QLoRA training (Llama-3.1-8B)", "hardware": train["environment"]["gpu"]["gpu_name"],
        "engine": "transformers + PEFT, NF4", "items": train["data"]["train"]["total_examples"],
        "minutes": round(train["seconds"] / 60, 1), "seconds_per_item": None, "output_tokens_per_second": None,
        "peak_vram_gb": train.get("peak_vram_gb"),
        "notes": f"{train['global_steps']} steps, {train['seconds_per_step']} s/step, "
                 f"{train['trainable_parameters'] / 1e6:.1f} M trainable parameters, "
                 f"{train['data']['train']['total_tokens'] / 1e6:.2f} M training tokens",
    })
    for phase in ("phase3_generations", "phase4_generations"):
        for info_path in sorted((R / phase).glob("*/run_info.json")):
            if info_path.parent.name.endswith("_partial"):
                continue  # rejected NF4 Qwen run (kept for the record, not a result)
            info = load(info_path)
            run = info.get("runs", {}).get("zero_shot/qa_test")
            if not run:
                continue
            resumed = run.get("generated_now") not in (None, run.get("items"))
            rows.append({
                "stage": f"Phase {phase[5]} generation, QA test: {info_path.parent.name}",
                "hardware": info["environment"]["gpu"].get("gpu_name"), "engine": info.get("engine"),
                "items": run.get("items"), "minutes": round(run.get("seconds", 0) / 60, 1),
                "seconds_per_item": run.get("seconds_per_item"),
                "output_tokens_per_second": run.get("output_tokens_per_second"), "peak_vram_gb": None,
                "notes": (f"GGUF {info['gguf']['file']}" if info.get("gguf") else f"weights {info.get('dtype')}")
                         + (f"; timing = last session only ({run.get('generated_now')} items)" if resumed else ""),
            })
    for info_path in sorted((R / "phase5_confidence").glob("*/run_info.json")):
        info = load(info_path)
        run = info["runs"].get("qa_test", {})
        rows.append({
            "stage": f"Phase 5 confidence scores, QA test: {info_path.parent.name}",
            "hardware": info["environment"]["gpu"].get("gpu_name"), "engine": "vllm",
            "items": run.get("items"), "minutes": round(run.get("seconds", 0) / 60, 1),
            "seconds_per_item": round(run["seconds"] / run["items"], 3) if run.get("items") else None,
            "output_tokens_per_second": None, "peak_vram_gb": None,
            "notes": f"top-{info['top_k_first_tokens']} first tokens + teacher-forced abstention",
        })
    for info_path in sorted((R / "phase6_generations").glob("*/run_info.json")):
        info = load(info_path)
        n, seconds = info.get("generated_last_session"), info.get("seconds_last_session")
        rows.append({
            "stage": f"Phase 6 generation, 300 QA x 9 conditions: {info_path.parent.name}",
            "hardware": info["environment"]["gpu"].get("gpu_name"), "engine": info.get("engine"),
            "items": n, "minutes": round(seconds / 60, 1) if seconds else None,
            "seconds_per_item": round(seconds / n, 3) if n and seconds else None,
            "output_tokens_per_second": None, "peak_vram_gb": None,
            "notes": f"GGUF {info['engine_config']['gguf']['file']} + GGUF LoRA, "
                     f"{info['engine_config'].get('n_gpu_layers')} GPU layers; timing = last session only",
        })
    return rows


def phase6_section() -> list:
    """Roman Urdu (Phase 6) tables, copied from results_v2/phase6_scores/scores.json; [] if not scored yet."""
    path = R / "phase6_scores" / "scores.json"
    if not path.is_file():
        return []
    p6 = load(path)
    if p6.get("smoke"):
        raise SystemExit("phase6_scores is a SMOKE run. Score the full run first: python scripts/score_phase6.py")
    md = ["", "## Roman Urdu input (Phase 6, laptop Q4 GGUF + GGUF LoRA)", "",
          f"{p6['n_items']} QA test items (150 answerable / 150 unanswerable); Urdu-script contexts. Roman questions are "
          "SYNTHETIC (M2M100 Urdu→Roman + rule-based spelling noise). Strict token F1, 95 % bootstrap CIs. "
          "Engine differs from Phases 4–5 (Q4 llama.cpp vs bf16 vLLM); compare conditions within this table.", "",
          "| Model | Condition | QA F1 [CI] | answerable F1 | no-answer acc | same answer/abstain decision as Urdu % |",
          "|---|---|---|---:|---:|---:|"]
    for model, res in p6["models"].items():
        for cond, d in res["conditions"].items():
            md.append(f"| {model} | {cond} | {with_ci(d['token_f1'], d['ci'])} | {num(d['answerable_f1'])} | "
                      f"{num(d['no_answer_accuracy'])} | {num(d['same_decision_as_urdu_pct'])} |")
        if res.get("phase4_bf16_same_items_f1") is not None:
            md.append(f"\nEngine effect ({model}, same 300 items): Phase 4 bf16 F1 {res['phase4_bf16_same_items_f1']:.2f} "
                      f"vs Q4 Urdu condition {res['conditions']['urdu']['token_f1']:.2f}.")
    md += ["", "| Transliteration set | n | CER % | WER % | exact % |", "|---|---:|---:|---:|---:|"]
    for name, a in p6["transliteration"].items():
        md.append(f"| {name} | {a['n']} | {num(a['cer_pct'])} | {num(a['wer_pct'])} | {num(a['exact_match_pct'])} |")
    md += ["", "Round trip uses the same transliteration model family in both directions (optimistic). Dakshina = "
           "human romanizations, but the transliterators were trained on Dakshina: an upper bound."]
    return md


def main() -> int:
    scores = {"phase3": load(R / "phase3_scores" / "scores.json"), "phase4": load(R / "phase4_scores" / "scores.json")}
    phase5 = load(R / "phase5_scores" / "scores.json")
    if phase5.get("smoke"):
        raise SystemExit("phase5_scores is a SMOKE run. Score the full run first: python scripts/score_phase5.py")
    tests = all_tests(load(R / "phase3_scores" / "comparisons.json"), load(R / "phase4_scores" / "comparisons.json"), phase5)
    rows = main_rows(scores, phase5, "test")
    frozen = main_rows(scores, phase5, "frozen")
    eff = efficiency_rows()
    OUT.mkdir(parents=True, exist_ok=True)

    md = ["# Final results (Group 12, Urdu assistant)", "",
          "Generated by `scripts/final_report.py` from the committed score files; no number is recomputed.",
          "Strict primary metrics, 95 % bootstrap CIs. Q4 = GGUF Q4_K_M via llama.cpp (Phase 3); "
          "bf16 = vLLM (Phases 4–5). Phase 3 rows and bf16 rows differ in precision/engine.", "",
          "## Test sets", "",
          "| System | QA F1 [CI] | answerable F1 | no-answer acc | Summ. ROUGE-L [CI] | Instr. chrF++ [CI] | label match |",
          "|---|---|---:|---:|---|---|---:|"]
    for r in rows:
        md.append(f"| {r['system']} | {with_ci(r['qa_f1'], r['qa_ci'])} | {num(r['qa_answerable_f1'])} | "
                  f"{num(r['qa_no_answer_acc'])} | {with_ci(r['summ_rougeL'], r['summ_ci'])} | "
                  f"{with_ci(r['instr_chrf'], r['instr_ci'])} | {num(r['instr_label_match'])} |")
    variant_notes = []
    for label, phase, prefix in SYSTEMS:
        if prefix is None:
            continue
        res = scores[phase]["results"].get(f"{prefix}|qa|test") or {}
        var = (res.get("abstention_variant") or {}).get("token_f1")
        if var is not None and abs(var - res["primary"]) >= 0.5:
            variant_notes.append(f"{label}: {res['primary']:.2f} strict → {var:.2f} with the variant")
    if variant_notes:
        md += ["", "Post-hoc abstention variant† (no-answer sentence without its final ہے also counts as an "
               "abstention; sensitivity analysis only, strict F1 stays the result): " + "; ".join(variant_notes) + "."]
    md += ["", "QA is 50 % unanswerable, so always-abstain scores 50 F1: read F1 together with answerable F1 and "
           "no-answer accuracy. Alif-1.0-8B was fine-tuned on the source of our instruction data (possible overlap).",
           "", "## Frozen midterm sets (continuity)", "",
           "| System | QA F1 [CI] (100 items) | Summ. ROUGE-L [CI] (50 items) |", "|---|---|---|"]
    hist = scores["phase4"]["results"]
    for name in ("hist_qwen1.5b", "hist_llama8b_nf4", "hist_alif3b_gguf"):
        qa, summ = cell(hist, f"{name}|historical", "qa", "frozen"), cell(hist, f"{name}|historical", "summarization", "frozen")
        md.append(f"| Midterm: {name[5:]} | {with_ci(qa and qa['primary'], qa and qa['primary_ci95'])} | "
                  f"{with_ci(summ and summ['primary'], summ and summ['primary_ci95'])} |")
    for r in frozen:
        md.append(f"| {r['system']} | {with_ci(r['qa_f1'], r['qa_ci'])} | {with_ci(r['summ_rougeL'], r['summ_ci'])} |")
    md += ["", "## All pre-registered paired tests (TEST; permutation p; Holm within each family)", "",
           "| Family | Task | A | B | A − B [CI] | p | p (Holm) |", "|---|---|---|---|---|---:|---:|"]
    for t in tests:
        ci = f" [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]" if t["ci95"] else ""
        md.append(f"| {t['family']} | {t['task']} | {t['a']} | {t['b']} | {t['difference']:+.2f}{ci} | "
                  f"{t['p']:.4f} | {t['p_holm']:.4f} |")
    md += phase6_section()
    md += ["", "## Efficiency", "",
           "| Stage | Hardware | Engine | Items | Minutes | s / item | output tok/s | Peak VRAM (GB) | Notes |",
           "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for e in eff:
        md.append(f"| {e['stage']} | {e['hardware']} | {e['engine']} | {e['items']} | {e['minutes']} | "
                  f"{num(e['seconds_per_item'])} | {num(e['output_tokens_per_second'], 1)} | {num(e['peak_vram_gb'], 1)} | {e['notes']} |")
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with (OUT / "main_results_test.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["system", "qa_f1", "qa_ci", "qa_answerable_f1", "qa_no_answer_acc", "summ_rougeL", "summ_ci",
                  "instr_chrf", "instr_ci", "instr_label_match"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (OUT / "efficiency.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eff[0]))
        w.writeheader()
        w.writerows(eff)
    print("\n".join(md))
    print(f"\nWritten to {OUT.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
