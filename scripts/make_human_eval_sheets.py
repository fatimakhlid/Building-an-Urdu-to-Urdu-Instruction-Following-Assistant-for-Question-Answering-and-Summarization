#!/usr/bin/env python
"""Phase 7.3: blinded evaluation sheets for native Urdu speakers (CPU only, seconds).

Builds three CSV sheets (UTF-8 with BOM, so Excel / Google Sheets show Urdu correctly) from the
frozen test data and the existing model outputs. All rating columns are EMPTY: the team's raters
fill them in (plan task 7.4). Nothing here is a result.

  results_v2/human_eval/blank_sheets/
    1_qa_gold_audit.csv          200 QA test items (100 answerable, 100 unanswerable): is the gold label right?
    2_summaries_rating.csv       60 test articles x 3 systems (blind A/B/C): fluency, faithfulness, coverage 1-5
    3_instructions_pairwise.csv  60 instruction test items (10 per category), fine-tuned vs base (blind A/B)
    ANNOTATOR_GUIDE.md
  results_v2/human_eval/KEY_do_not_share/   which letter is which system (for scoring only; do NOT give to raters)

Refuses to overwrite existing sheets (filled-in sheets must never be lost); use --overwrite only
before any rater has started.

Usage:  python scripts/make_human_eval_sheets.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.data_prep import stable_rng  # noqa: E402
from urdu_assistant.human_eval import blind_order, even_split, stratified_sample  # noqa: E402
from urdu_assistant.io_utils import read_jsonl  # noqa: E402

SEED = 20261212
OUT = PROJECT_ROOT / "results_v2" / "human_eval"
SUMMARY_SYSTEMS = {  # name -> predictions file (test split)
    "llama8b_qlora": "results_v2/phase4_generations/llama8b_qlora/zero_shot/summarization_test.jsonl",
    "llama8b_bf16": "results_v2/phase4_generations/llama8b_bf16/zero_shot/summarization_test.jsonl",
    "alif8b_q4": "results_v2/phase3_generations/alif8b/zero_shot/summarization_test.jsonl",
}
INSTRUCTION_SYSTEMS = {
    "llama8b_qlora": "results_v2/phase4_generations/llama8b_qlora/zero_shot/instruction_test.jsonl",
    "llama8b_bf16": "results_v2/phase4_generations/llama8b_bf16/zero_shot/instruction_test.jsonl",
}
N_QA, N_SUMMARIES, N_INSTRUCTIONS = 200, 60, 60

GUIDE = """# Guide for raters (native Urdu speakers)

Thank you for helping. Please work ALONE (do not discuss items with the other rater) and rate every row.
Each sheet is rated by TWO raters. Make a copy of each CSV named with your initials, e.g.
`2_summaries_rating_FK.csv`, and fill in only the empty columns. Do not change any other column.
The system names are hidden on purpose (A/B/C are shuffled per row). Do not try to guess them.

## Sheet 1: QA gold audit (`1_qa_gold_audit.csv`)
For each question and its text (متن):
- `gold_is_correct`: is the gold answer correct and supported by the text? `yes` / `no` / `partly`.
  For items labelled unanswerable, write `NA`.
- `really_unanswerable`: can the question NOT be answered from the text? `yes` / `no`.
- `better_answer`: if the gold answer is wrong or incomplete, write the correct short answer copied from the text.
- `notes`: optional (e.g. the question is unclear, bad translation).

## Sheet 2: summaries (`2_summaries_rating.csv`)
Read the article, then rate each summary A, B and C from 1 (very bad) to 5 (very good):
- `fluency`: is it natural, grammatical Urdu?
- `faithfulness`: is everything in the summary supported by the article? (5 = no invented or wrong facts)
- `coverage`: does it state the main event of the article?

## Sheet 3: instructions (`3_instructions_pairwise.csv`)
The reference answer is shown only as a guide; other good answers are possible.
- `correct_A`, `correct_B`: 1–5, is the response correct and does it follow the instruction?
- `urdu_quality_A`, `urdu_quality_B`: 1–5, is it clear, natural Urdu?
- `preference`: which response is better overall? `A`, `B` or `tie`.

Expected time: about 2 minutes per QA item, 4 minutes per summary row, 2 minutes per instruction row.
"""


def write_csv(path: Path, rows, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def predictions(rel: str) -> dict:
    path = PROJECT_ROOT / rel
    if not path.is_file():
        raise SystemExit(f"Missing {rel}. Pull the latest results first (git pull).")
    return {r["id"]: r["prediction"] for r in read_jsonl(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="only before any rater has started")
    args = parser.parse_args()
    sheets = OUT / "blank_sheets"
    if sheets.exists() and any(sheets.iterdir()) and not args.overwrite:
        raise SystemExit(f"{sheets.relative_to(PROJECT_ROOT)} already exists; not overwriting (raters may be using it).")

    import yaml
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "phase4_qlora.yaml").read_text(encoding="utf-8"))
    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, config["data_manifest"], config["frozen_manifest"])

    def split(task):
        return evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, task, "test")

    # 1. QA gold audit
    qa = stratified_sample(split("qa"), lambda r: "unanswerable" if r["is_impossible"] else "answerable",
                           {"answerable": N_QA // 2, "unanswerable": N_QA - N_QA // 2}, stable_rng(SEED, "human_qa"))
    write_csv(sheets / "1_qa_gold_audit.csv", [{
        "item_no": i, "id": r["id"], "title": r.get("title", ""), "context": r["context"], "question": r["question"],
        "gold_answers": " | ".join(r.get("answers") or ([r["answer"]] if r.get("answer") else [])),
        "labelled_unanswerable": "yes" if r["is_impossible"] else "no",
        "gold_is_correct": "", "really_unanswerable": "", "better_answer": "", "notes": "",
    } for i, r in enumerate(qa, 1)], ["item_no", "id", "title", "context", "question", "gold_answers",
                                       "labelled_unanswerable", "gold_is_correct", "really_unanswerable",
                                       "better_answer", "notes"])

    # 2. Summaries, 3 systems, blind
    preds = {name: predictions(rel) for name, rel in SUMMARY_SYSTEMS.items()}
    articles = stratified_sample(split("summarization"), lambda r: "all", {"all": N_SUMMARIES},
                                 stable_rng(SEED, "human_summaries"))
    rng = stable_rng(SEED, "human_summaries_order")
    rows, key = [], []
    for i, r in enumerate(articles, 1):
        row = {"item_no": i, "id": r["id"], "article": r["text"]}
        for letter, system in blind_order(list(SUMMARY_SYSTEMS), rng):
            row[f"summary_{letter}"] = preds[system][r["id"]]
            key.append({"sheet": "summaries", "item_no": i, "id": r["id"], "letter": letter, "system": system})
        for letter in "ABC":
            for crit in ("fluency", "faithfulness", "coverage"):
                row[f"{crit}_{letter}"] = ""
        row["notes"] = ""
        rows.append(row)
    write_csv(sheets / "2_summaries_rating.csv", rows, list(rows[0]))

    # 3. Instructions, fine-tuned vs base, blind, 10 per category
    preds = {name: predictions(rel) for name, rel in INSTRUCTION_SYSTEMS.items()}
    test = split("instruction")
    items = stratified_sample(test, lambda r: r["category"], even_split(N_INSTRUCTIONS, {r["category"] for r in test}),
                              stable_rng(SEED, "human_instructions"))
    rng = stable_rng(SEED, "human_instructions_order")
    rows = []
    for i, r in enumerate(items, 1):
        row = {"item_no": i, "id": r["id"], "category": r["category"], "instruction": r["instruction"],
               "input": r.get("input", ""), "reference_answer_for_guidance": r["output"]}
        for letter, system in blind_order(list(INSTRUCTION_SYSTEMS), rng):
            row[f"response_{letter}"] = preds[system][r["id"]]
            key.append({"sheet": "instructions", "item_no": i, "id": r["id"], "letter": letter, "system": system})
        row.update({"correct_A": "", "correct_B": "", "urdu_quality_A": "", "urdu_quality_B": "", "preference": "",
                    "notes": ""})
        rows.append(row)
    write_csv(sheets / "3_instructions_pairwise.csv", rows, list(rows[0]))

    (sheets / "ANNOTATOR_GUIDE.md").write_text(GUIDE, encoding="utf-8")
    write_csv(OUT / "KEY_do_not_share" / "system_key.csv", key, ["sheet", "item_no", "id", "letter", "system"])
    (OUT / "KEY_do_not_share" / "info.json").write_text(json.dumps(
        {"seed": SEED, "summary_systems": SUMMARY_SYSTEMS, "instruction_systems": INSTRUCTION_SYSTEMS,
         "n": {"qa": len(qa), "summaries": len(articles), "instructions": len(items)}}, indent=2), encoding="utf-8")
    print(f"Sheets: {sheets.relative_to(PROJECT_ROOT)}/  (give these + ANNOTATOR_GUIDE.md to the raters)")
    print(f"Key:    {(OUT / 'KEY_do_not_share').relative_to(PROJECT_ROOT)}/  (keep private until scoring)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
