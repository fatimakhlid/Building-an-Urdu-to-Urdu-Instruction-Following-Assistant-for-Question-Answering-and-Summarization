#!/usr/bin/env python
"""Phase 7.4 (reduced): a smaller, balanced human-evaluation subset + a new QA-answer sheet. CPU, seconds.

Why: the full sheets (200 QA + 60 summary rows + 60 instruction rows, 2 raters each) need about 25 rater-hours.
This script fixes a smaller subset BEFORE any rating starts. The rule is deterministic and uses only the
sheets' existing random row order (item_no), never the outputs or ratings:

  1_qa_gold_audit.csv          first 30 labelled-answerable + first 30 labelled-unanswerable rows by item_no  (60)
  2_summaries_rating.csv       rows item_no 1-30                                                               (30)
  3_instructions_pairwise.csv  first 5 rows of each of the 6 categories by item_no                             (30)
  4_qa_answers_pairwise.csv    NEW: 30 QA test items (15 answerable / 15 unanswerable, seeded), blinded A/B:
                               final system (QLoRA + dev threshold, Phase 5) vs untuned Llama bf16 (Phase 4 control)

Rows 1-3 are copied VERBATIM from results_v2/human_eval/blank_sheets/ (same item_no and the same hidden A/B/C
letters), so the existing key still applies. The blank sheets are never changed.

Writes (refuses to overwrite):
  results_v2/human_eval/subset_v1/   the 4 sheets, ANNOTATOR_GUIDE.md, SUBSET_INFO.md   (give to raters)
  results_v2/human_eval/KEY_do_not_share/system_key_qa_answers.csv                      (git-ignored; private)

Usage:  python scripts/make_human_eval_subset.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.data_prep import stable_rng  # noqa: E402
from urdu_assistant.human_eval import blind_order, stratified_sample  # noqa: E402
from urdu_assistant.io_utils import read_jsonl  # noqa: E402

SEED = 20261215
HE = PROJECT_ROOT / "results_v2" / "human_eval"
BLANK, OUT, KEY = HE / "blank_sheets", HE / "subset_v1", HE / "KEY_do_not_share"
QA_SYSTEMS = {  # name -> per-item predictions (test split)
    "llama8b_qlora_threshold": "results_v2/phase5_scores/per_item/llama8b_qlora__test.jsonl",
    "llama8b_bf16_greedy": "results_v2/phase4_generations/llama8b_bf16/zero_shot/qa_test.jsonl",
}
N_QA_ANSWERS = 30

GUIDE_SHEET4 = """
## Sheet 4: model answers to questions (`4_qa_answers_pairwise.csv`)
Read the text (متن) and the question. Two systems answered (A and B, order shuffled). An answer may be the
sentence "متن میں اس سوال کا جواب موجود نہیں ہے۔" (= the system says the text does not answer the question).
Judge from the TEXT only; no reference answer is shown on purpose.
- `correct_A`, `correct_B`: `yes` / `partly` / `no`. A refusal is `yes` only if the text really does not answer.
- `grounded_A`, `grounded_B`: is the answer taken from / supported by the text? `yes` / `no`; `NA` for a refusal.
- `abstention_ok_A`, `abstention_ok_B`: was the decision to answer or to refuse the right one? `yes` / `no`.
- `preference`: which is better overall? `A`, `B` or `tie`.
Expected time: about 2.5 minutes per row.
"""


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list, fields: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def by_item_no(rows: list) -> list:
    return sorted(rows, key=lambda r: int(r["item_no"]))


def subset_qa_audit(rows: list, per_label: int = 30) -> list:
    rows = by_item_no(rows)
    return by_item_no([r for r in rows if r["labelled_unanswerable"] == "no"][:per_label]
                      + [r for r in rows if r["labelled_unanswerable"] == "yes"][:per_label])


def subset_summaries(rows: list, n: int = 30) -> list:
    return by_item_no(rows)[:n]


def subset_instructions(rows: list, per_category: int = 5) -> list:
    groups = defaultdict(list)
    for r in by_item_no(rows):
        if len(groups[r["category"]]) < per_category:
            groups[r["category"]].append(r)
    return by_item_no([r for g in groups.values() for r in g])


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT.relative_to(PROJECT_ROOT)} already exists; not overwriting (raters may be using it).")
    if (KEY / "system_key_qa_answers.csv").exists():
        raise SystemExit("KEY_do_not_share/system_key_qa_answers.csv already exists; not overwriting.")

    sheets = {
        "1_qa_gold_audit.csv": subset_qa_audit,
        "2_summaries_rating.csv": subset_summaries,
        "3_instructions_pairwise.csv": subset_instructions,
    }
    counts = {}
    for name, rule in sheets.items():
        rows = read_csv(BLANK / name)
        chosen = rule(rows)
        write_csv(OUT / name, chosen, list(rows[0]))
        counts[name] = len(chosen)

    # Sheet 4: model QA answers, blinded
    import yaml
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "phase4_qlora.yaml").read_text(encoding="utf-8"))
    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, config["data_manifest"], config["frozen_manifest"])
    test = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", "test")
    preds = {}
    for name, rel in QA_SYSTEMS.items():
        path = PROJECT_ROOT / rel
        if not path.is_file():
            raise SystemExit(f"Missing {rel}.")
        preds[name] = {r["id"]: r["prediction"] for r in read_jsonl(path)}
    half = N_QA_ANSWERS // 2
    items = stratified_sample(test, lambda r: "unanswerable" if r["is_impossible"] else "answerable",
                              {"answerable": half, "unanswerable": N_QA_ANSWERS - half}, stable_rng(SEED, "qa_answers"))
    rng = stable_rng(SEED, "qa_answers_order")
    rows, key = [], []
    for i, r in enumerate(items, 1):
        row = {"item_no": i, "id": r["id"], "context": r["context"], "question": r["question"]}
        for letter, system in blind_order(list(QA_SYSTEMS), rng):
            row[f"answer_{letter}"] = preds[system][r["id"]]
            key.append({"sheet": "qa_answers", "item_no": i, "id": r["id"], "letter": letter, "system": system,
                        "labelled_unanswerable": "yes" if r["is_impossible"] else "no"})
        row.update({f: "" for f in ("correct_A", "correct_B", "grounded_A", "grounded_B", "abstention_ok_A",
                                    "abstention_ok_B", "preference", "notes")})
        rows.append(row)
    write_csv(OUT / "4_qa_answers_pairwise.csv", rows, list(rows[0]))
    write_csv(KEY / "system_key_qa_answers.csv", key, list(key[0]))
    counts["4_qa_answers_pairwise.csv"] = len(rows)

    guide = (BLANK / "ANNOTATOR_GUIDE.md").read_text(encoding="utf-8").rstrip() + "\n" + GUIDE_SHEET4
    (OUT / "ANNOTATOR_GUIDE.md").write_text(guide, encoding="utf-8")
    minutes = {"1_qa_gold_audit.csv": 2, "2_summaries_rating.csv": 4, "3_instructions_pairwise.csv": 2,
               "4_qa_answers_pairwise.csv": 2.5}
    lines = ["# Human evaluation, reduced subset (subset_v1)", "",
             "Fixed before any rating started, by `scripts/make_human_eval_subset.py` (rule in its docstring).",
             "The full blank sheets remain in `../blank_sheets/` unchanged.", "",
             "| Sheet | Rows | Minutes per row | Hours per rater |", "|---|---:|---:|---:|"]
    for name, n in counts.items():
        lines.append(f"| {name} | {n} | {minutes[name]} | {n * minutes[name] / 60:.1f} |")
    lines += ["", "Every row is rated by TWO raters independently. Suggested split for four people:",
              "- Raters 1 and 2: sheets 2 and 4 (about 3.3 h each).",
              "- Raters 3 and 4: sheets 1 and 3 (about 3.0 h each).",
              "", "Save each filled copy as `<sheet name>_<INITIALS>.csv` (e.g. `2_summaries_rating_FK.csv`) in",
              "`results_v2/human_eval/ratings/`, then run `python scripts/score_human_eval.py`."]
    (OUT / "SUBSET_INFO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
