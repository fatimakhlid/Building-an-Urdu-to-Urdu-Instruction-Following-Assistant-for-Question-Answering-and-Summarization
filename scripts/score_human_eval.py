#!/usr/bin/env python
"""Phase 7.4: score the completed human-evaluation sheets (CPU, seconds). Never invents ratings.

Input: the raters' filled copies in results_v2/human_eval/ratings/, named <sheet stem>_<INITIALS>.csv, e.g.
  1_qa_gold_audit_FK.csv  2_summaries_rating_AB.csv  3_instructions_pairwise_CD.csv  4_qa_answers_pairwise_EF.csv
and the private keys in results_v2/human_eval/KEY_do_not_share/ (letter -> system).

Checks every file first: item ids must match the key / blank sheet, ratings must be allowed values.
Empty cells are reported and left out (never filled in).

Output: results_v2/human_eval/scores/{SUMMARY.md, scores.json}
  QA gold audit       % gold answers correct / partly / wrong; % "unanswerable" labels confirmed
  Summaries           mean fluency / faithfulness / coverage per system; win/tie/loss of ours vs each system
  Instructions        mean correctness / Urdu quality per system; preference win/tie/loss
  QA answers (sheet 4) correct / grounded / right abstention decision per system; preference win/tie/loss
  Agreement (2 raters per sheet): % agreement, Cohen's kappa (labels), quadratic-weighted kappa (1-5 ratings)

Usage:  python scripts/score_human_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from urdu_assistant.human_eval import (clean_label, clean_score, cohen_kappa, percent_agreement,  # noqa: E402
                                       preference_to_system, win_tie_loss)

HE = PROJECT_ROOT / "results_v2" / "human_eval"
OURS = {"summaries": "llama8b_qlora", "instructions": "llama8b_qlora", "qa_answers": "llama8b_qlora_threshold"}
SHEETS = {  # stem -> (key sheet name or None, blank sheet for the id check)
    "1_qa_gold_audit": None,
    "2_summaries_rating": "summaries",
    "3_instructions_pairwise": "instructions",
    "4_qa_answers_pairwise": "qa_answers",
}
LABELS = {"gold_is_correct": {"yes", "no", "partly", "na"}, "really_unanswerable": {"yes", "no"},
          "correct": {"yes", "partly", "no"}, "grounded": {"yes", "no", "na"}, "abstention_ok": {"yes", "no"}}
CORRECT_VALUE = {"yes": 1.0, "partly": 0.5, "no": 0.0}
SCALE = [1, 2, 3, 4, 5]


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def r2(x):
    return None if x is None else round(x, 2)


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def load_keys() -> dict:
    """{(sheet, item_no): {"id", "letters": {A: system}, "labelled_unanswerable"}}"""
    keys = {}
    for name in ("system_key.csv", "system_key_qa_answers.csv"):
        path = HE / "KEY_do_not_share" / name
        if not path.is_file():
            continue
        for row in read_csv(path):
            entry = keys.setdefault((row["sheet"], int(row["item_no"])), {"id": row["id"], "letters": {}})
            entry["letters"][row["letter"]] = row["system"]
            if row.get("labelled_unanswerable"):
                entry["labelled_unanswerable"] = row["labelled_unanswerable"]
    return keys


def load_ratings(ratings_dir: Path, keys: dict) -> tuple:
    """{stem: {rater: {item_no: row}}} plus a list of problems (empty if all files are valid)."""
    data, problems = {}, []
    blank_ids = {}
    for stem in SHEETS:
        for folder in ("subset_v1", "blank_sheets"):
            path = HE / folder / f"{stem}.csv"
            if path.is_file():
                blank_ids.setdefault(stem, {}).update({int(r["item_no"]): r["id"] for r in read_csv(path)})
    for path in sorted(ratings_dir.glob("*.csv")):
        stem = next((s for s in SHEETS if path.stem.startswith(s + "_")), None)
        if stem is None:
            problems.append(f"{path.name}: name must be <sheet>_<INITIALS>.csv")
            continue
        rater = path.stem[len(stem) + 1:]
        rows = {}
        for row in read_csv(path):
            item = int(row["item_no"])
            expected = blank_ids.get(stem, {}).get(item)
            key = keys.get((SHEETS[stem], item)) if SHEETS[stem] else None
            if expected is not None and row["id"] != expected:
                problems.append(f"{path.name} item {item}: id {row['id']} does not match the sheet ({expected})")
            if key is not None and row["id"] != key["id"]:
                problems.append(f"{path.name} item {item}: id does not match the private key")
            if SHEETS[stem] and key is None:
                problems.append(f"{path.name} item {item}: no key entry (was the key regenerated?)")
            rows[item] = row
        data.setdefault(stem, {})[rater] = rows
    return data, problems


def field_values(rows: dict, field: str, kind: str, problems: list, where: str) -> dict:
    """{item_no: clean value or None}; invalid values go to ``problems``."""
    out = {}
    for item, row in rows.items():
        raw = row.get(field, "")
        try:
            if kind == "score":
                out[item] = clean_score(raw)
            else:
                value = clean_label(raw)
                if value is not None and value not in LABELS[kind]:
                    raise ValueError(f"{raw!r} not in {sorted(LABELS[kind])}")
                out[item] = value
        except ValueError as error:
            problems.append(f"{where} item {item} {field}: {error}")
            out[item] = None
    return out


def agreement(per_rater: dict, field: str, kind: str, problems: list, stem: str, map_fn=None) -> list:
    """Pairwise agreement between raters on one field (normally exactly one pair)."""
    results = []
    for (ra, rows_a), (rb, rows_b) in combinations(sorted(per_rater.items()), 2):
        items = sorted(set(rows_a) & set(rows_b))
        va = field_values(rows_a, field, kind, problems, f"{stem}_{ra}")
        vb = field_values(rows_b, field, kind, problems, f"{stem}_{rb}")
        a = [map_fn(i, va[i]) if map_fn else va[i] for i in items]
        b = [map_fn(i, vb[i]) if map_fn else vb[i] for i in items]
        both = sum(x is not None and y is not None for x, y in zip(a, b))
        weighted = kind == "score"
        results.append({"field": field, "raters": f"{ra}–{rb}", "n": both,
                        "agreement_pct": r2(percent_agreement(a, b)),
                        "kappa": r2(cohen_kappa(a, b, "quadratic" if weighted else None, SCALE if weighted else None)),
                        "kappa_type": "quadratic-weighted" if weighted else "Cohen"})
    return results


def score_qa_audit(per_rater: dict, problems: list) -> dict:
    stem = "1_qa_gold_audit"
    out = {"raters": sorted(per_rater), "per_rater": {}, "agreement": []}
    for rater, rows in per_rater.items():
        gold = field_values(rows, "gold_is_correct", "gold_is_correct", problems, f"{stem}_{rater}")
        unans = field_values(rows, "really_unanswerable", "really_unanswerable", problems, f"{stem}_{rater}")
        answerable = [i for i, r in rows.items() if r["labelled_unanswerable"] == "no"]
        unanswerable = [i for i, r in rows.items() if r["labelled_unanswerable"] == "yes"]
        g = [gold[i] for i in answerable if gold[i] is not None]
        u = [unans[i] for i in unanswerable if unans[i] is not None]
        ua = [unans[i] for i in answerable if unans[i] is not None]
        out["per_rater"][rater] = {
            "answerable_rated": len(g),
            "gold_correct_pct": r2(100 * g.count("yes") / len(g)) if g else None,
            "gold_partly_pct": r2(100 * g.count("partly") / len(g)) if g else None,
            "gold_wrong_pct": r2(100 * g.count("no") / len(g)) if g else None,
            "answerable_judged_unanswerable_pct": r2(100 * ua.count("yes") / len(ua)) if ua else None,
            "unanswerable_rated": len(u),
            "unanswerable_confirmed_pct": r2(100 * u.count("yes") / len(u)) if u else None,
            "missing_cells": sum(gold[i] is None for i in answerable) + sum(unans[i] is None for i in rows),
        }
    answerable = {i for rows in per_rater.values() for i, r in rows.items() if r["labelled_unanswerable"] == "no"}
    only_answerable = {r: {i: row for i, row in rows.items() if i in answerable} for r, rows in per_rater.items()}
    out["agreement"] += agreement(only_answerable, "gold_is_correct", "gold_is_correct", [], stem)
    out["agreement"] += agreement(per_rater, "really_unanswerable", "really_unanswerable", [], stem)
    return out


def item_means(per_rater: dict, field_of: callable, kind: str, keys: dict, sheet: str, problems: list, stem: str) -> dict:
    """{system: {item_no: mean over raters}} for a per-letter field (``field_of(letter)``)."""
    collected = {}
    for rater, rows in per_rater.items():
        for item, row in rows.items():
            key = keys.get((sheet, item))
            if key is None:
                continue
            for letter, system in key["letters"].items():
                raw = row.get(field_of(letter), "")
                try:
                    if kind == "score":
                        value = clean_score(raw)
                    else:
                        label = clean_label(raw)
                        if label is not None and label not in LABELS[kind]:
                            raise ValueError(f"{raw!r} not in {sorted(LABELS[kind])}")
                        value = CORRECT_VALUE.get(label) if kind == "correct" else (
                            None if label in (None, "na") else float(label == "yes"))
                except ValueError as error:
                    problems.append(f"{stem}_{rater} item {item} {field_of(letter)}: {error}")
                    value = None
                if value is not None:
                    collected.setdefault(system, {}).setdefault(item, []).append(value)
    return {s: {i: mean(v) for i, v in items.items()} for s, items in collected.items()}


def letter_agreement(per_rater: dict, field_of: callable, kind: str, keys: dict, sheet: str, stem: str) -> list:
    """Agreement on a per-letter field, pooling all letters of all items (one value per item x letter)."""
    flat = {}
    for rater, rows in per_rater.items():
        flat[rater] = {}
        for item, row in rows.items():
            key = keys.get((sheet, item))
            for letter in (key["letters"] if key else []):
                flat[rater][(item, letter)] = {"v": row.get(field_of(letter), "")}
    return agreement(flat, "v", kind, [], stem)


def preferences(per_rater: dict, keys: dict, sheet: str, ours: str, problems: list, stem: str) -> dict:
    judgments, by_rater = [], {}
    for rater, rows in per_rater.items():
        by_rater[rater] = {}
        for item, row in rows.items():
            key = keys.get((sheet, item))
            if key is None:
                continue
            try:
                choice = preference_to_system(row.get("preference"), key["letters"])
            except ValueError as error:
                problems.append(f"{stem}_{rater} item {item}: {error}")
                choice = None
            if choice is None:
                continue
            value = 0.5 if choice == "tie" else (1.0 if choice == ours else 0.0)
            judgments.append(value)
            by_rater[rater][item] = value
    wtl = win_tie_loss(judgments, [0.5] * len(judgments))
    agree = []
    for (ra, a), (rb, b) in combinations(sorted(by_rater.items()), 2):
        items = sorted(set(a) & set(b))
        agree.append({"field": "preference", "raters": f"{ra}–{rb}", "n": len(items),
                      "agreement_pct": r2(percent_agreement([a[i] for i in items], [b[i] for i in items])),
                      "kappa": r2(cohen_kappa([a[i] for i in items], [b[i] for i in items])), "kappa_type": "Cohen"})
    return {"pooled_judgments": wtl, "agreement": agree}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ratings", type=Path, default=HE / "ratings")
    parser.add_argument("--out", type=Path, default=HE / "scores")
    args = parser.parse_args()
    if not args.ratings.is_dir() or not any(args.ratings.glob("*.csv")):
        raise SystemExit(f"No rating files in {args.ratings}. Raters save filled sheets there as <sheet>_<INITIALS>.csv.")
    keys = load_keys()
    data, problems = load_ratings(args.ratings, keys)
    id_problems = list(problems)
    if id_problems:
        print("Fix these first (wrong rows or a regenerated key):\n  " + "\n  ".join(id_problems))
        return 1

    results, md = {}, ["# Human evaluation results", "",
                       "Scored by `scripts/score_human_eval.py` from the raters' files; empty cells are left out.", ""]

    if "1_qa_gold_audit" in data:
        res = results["qa_gold_audit"] = score_qa_audit(data["1_qa_gold_audit"], problems)
        md += ["## QA reference audit", "",
               "| Rater | answerable rated | gold correct % | partly % | wrong % | answerable judged unanswerable % | "
               "unanswerable rated | unanswerable label confirmed % |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for rater, d in res["per_rater"].items():
            md.append(f"| {rater} | {d['answerable_rated']} | {fmt(d['gold_correct_pct'])} | {fmt(d['gold_partly_pct'])} | "
                      f"{fmt(d['gold_wrong_pct'])} | {fmt(d['answerable_judged_unanswerable_pct'])} | "
                      f"{d['unanswerable_rated']} | {fmt(d['unanswerable_confirmed_pct'])} |")
        md.append("")

    def system_table(title, sheet, stem, fields, kind, ours):
        per_rater = data[stem]
        res = {"raters": sorted(per_rater), "means": {}, "win_tie_loss": {}, "agreement": []}
        per_field = {}
        for field in fields:
            per_field[field] = item_means(per_rater, lambda L, f=field: f"{f}_{L}", kind[field], keys, sheet, problems, stem)
            pairs = letter_agreement(per_rater, lambda L, f=field: f"{f}_{L}", kind[field], keys, sheet, stem)
            for a in pairs:
                a["field"] = field
            res["agreement"] += pairs
        systems = sorted({s for f in per_field.values() for s in f})
        for system in systems:
            res["means"][system] = {f: r2(mean(per_field[f][system].values())) if per_field[f].get(system) else None
                                    for f in fields}
            res["means"][system]["n_items"] = max((len(per_field[f].get(system, {})) for f in fields), default=0)
        overall = {s: {} for s in systems}
        for s in systems:
            items = set().union(*(per_field[f].get(s, {}).keys() for f in fields))
            for i in items:
                vals = [per_field[f][s][i] for f in fields if i in per_field[f].get(s, {})]
                if len(vals) == len(fields):
                    overall[s][i] = mean(vals)
        for other in systems:
            if other == ours:
                continue
            items = sorted(set(overall.get(ours, {})) & set(overall[other]))
            res["win_tie_loss"][other] = win_tie_loss([overall[ours][i] for i in items], [overall[other][i] for i in items])
        md.extend([f"## {title}", "", "| System | items | " + " | ".join(fields) + " |",
                   "|---|---:|" + "---:|" * len(fields)])
        for s in systems:
            md.append(f"| {s}{' (ours)' if s == ours else ''} | {res['means'][s]['n_items']} | "
                      + " | ".join(fmt(res["means"][s][f]) for f in fields) + " |")
        if res["win_tie_loss"]:
            md.extend(["", f"Per item, mean of all criteria and raters, {ours} vs:", "",
                       "| Other system | n | win % | tie % | loss % |", "|---|---:|---:|---:|---:|"])
            for other, w in res["win_tie_loss"].items():
                md.append(f"| {other} | {w['n']} | {fmt(w['win_pct'], 1)} | {fmt(w['tie_pct'], 1)} | {fmt(w['loss_pct'], 1)} |")
        md.append("")
        return res

    if "2_summaries_rating" in data:
        results["summaries"] = system_table("Summaries (1–5)", "summaries", "2_summaries_rating",
                                            ["fluency", "faithfulness", "coverage"],
                                            {f: "score" for f in ("fluency", "faithfulness", "coverage")}, OURS["summaries"])
    if "3_instructions_pairwise" in data:
        res = results["instructions"] = system_table("Instructions (1–5)", "instructions", "3_instructions_pairwise",
                                                     ["correct", "urdu_quality"], {"correct": "score", "urdu_quality": "score"},
                                                     OURS["instructions"])
        res["preference"] = preferences(data["3_instructions_pairwise"], keys, "instructions", OURS["instructions"],
                                        problems, "3_instructions_pairwise")
    if "4_qa_answers_pairwise" in data:
        res = results["qa_answers"] = system_table(
            "Model QA answers (share of yes; partly = 0.5 for correctness; NA grounding = refusal, left out)",
            "qa_answers", "4_qa_answers_pairwise", ["correct", "grounded", "abstention_ok"],
            {"correct": "correct", "grounded": "grounded", "abstention_ok": "abstention_ok"}, OURS["qa_answers"])
        res["preference"] = preferences(data["4_qa_answers_pairwise"], keys, "qa_answers", OURS["qa_answers"],
                                        problems, "4_qa_answers_pairwise")

    prefs = [(n, results[n]["preference"]) for n in ("instructions", "qa_answers") if n in results]
    if prefs:
        md += ["## Overall preference (all rater judgments pooled)", "",
               "| Sheet | judgments | ours preferred % | tie % | other preferred % |", "|---|---:|---:|---:|---:|"]
        for name, p in prefs:
            w = p["pooled_judgments"]
            md.append(f"| {name} | {w['n']} | {fmt(w['win_pct'], 1)} | {fmt(w['tie_pct'], 1)} | {fmt(w['loss_pct'], 1)} |")
        md.append("")
    md += ["## Inter-annotator agreement (before any discussion)", "",
           "| Sheet | field | raters | n | agreement % | kappa | type |", "|---|---|---|---:|---:|---:|---|"]
    for name, res in results.items():
        for a in res.get("agreement", []) + (res.get("preference") or {}).get("agreement", []):
            md.append(f"| {name} | {a['field']} | {a['raters']} | {a['n']} | {fmt(a['agreement_pct'], 1)} | "
                      f"{fmt(a['kappa'])} | {a['kappa_type']} |")
    md += ["", "Kappa is undefined (–) when chance agreement is 1, e.g. both raters gave one identical label to every item.",
           "Values are copied from the rating files; no rating was changed or filled in."]
    if problems:
        md += ["", "## Problems found (left out of the scores)", ""] + [f"- {p}" for p in sorted(set(problems))]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps({"results": results, "problems": sorted(set(problems))},
                                                     indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
