#!/usr/bin/env python
"""Phase 2, step A: inspect the data sources BEFORE building any split.

Reports, for each source: resolved commit, card licence, files, split sizes,
column names, a few truncated sample rows and task-specific statistics:
  * UQA: rows vs unique question IDs per split (tests the "one row per gold
    answer" hypothesis), answerable/unanswerable counts, answers per question.
  * XL-Sum Urdu: parquet files at the pinned revision, rows and length statistics.
  * urdu-instruct: splits, columns, category counts, translation-category counts.
  * Roman-Urdu-Parl split (for Phase 6): files and licence only.

Writes results_v2/phase2_source_inspection/{inspection.json, INSPECTION.md}.
Read-only with respect to the project; downloads go to the Hugging Face cache.

Usage:  python scripts/inspect_sources.py [--config configs/data_v1.yaml] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import data_sources as ds  # noqa: E402
from urdu_assistant.io_utils import prepare_output_dir, write_json  # noqa: E402

ROMAN_URDU_REPO = "Mavkif/Roman-Urdu-Parl-split"


def truncate(value, limit=160):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def sample_rows(rows, k=2):
    return [{key: truncate(value) for key, value in row.items()} for row in rows[:k]]


def length_stats(values):
    values = list(values)
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(mean(values), 1),
        "median": median(values),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
        "max": ordered[-1],
    }


def safe(section, function):
    try:
        return function()
    except Exception as error:  # keep inspecting the other sources
        print(f"[{section}] ERROR: {type(error).__name__}: {error}")
        return {"error": f"{type(error).__name__}: {error}"}


def inspect_uqa(cfg):
    meta = ds.dataset_metadata(cfg["repo_id"], cfg["revision"])
    splits = ds.load_hf_splits(cfg["repo_id"], cfg["revision"])
    report = {"metadata": meta, "splits": {}}
    for name, rows in splits.items():
        ids = Counter(str(row.get("id")) for row in rows)
        per_question = Counter(ids.values())
        report["splits"][name] = {
            "rows": len(rows),
            "unique_ids": len(ids),
            "rows_per_id_distribution": dict(sorted(per_question.items())),
            "is_impossible_rows": dict(Counter(str(row.get("is_impossible")) for row in rows)),
            "unique_titles": len({row.get("title") for row in rows}),
            "unique_contexts": len({row.get("context") for row in rows}),
            "columns": sorted(rows[0].keys()) if rows else [],
            "context_words": length_stats(len((row.get("context") or "").split()) for row in rows[:20000]),
            "answer_words_answerable": length_stats(
                len((row.get("answer") or "").split()) for row in rows[:20000] if row.get("is_impossible") is False
            ),
            "samples": sample_rows(rows),
        }
    return report


def inspect_xlsum(cfg):
    meta = ds.dataset_metadata(cfg["repo_id"], cfg["revision"])
    files = ds.list_dataset_files(cfg["repo_id"], cfg["revision"])
    urdu_files = [f for f in files if f.startswith(cfg["language_dir"] + "/")]
    report = {"metadata": meta, "urdu_files": urdu_files, "splits": {}}
    for split, token in cfg["files"].items():
        chosen = ds.pick_split_files(files, cfg["language_dir"], token)
        rows = ds.load_parquet_files(cfg["repo_id"], cfg["revision"], chosen)
        report["splits"][split] = {
            "files": chosen,
            "rows": len(rows),
            "columns": sorted(rows[0].keys()) if rows else [],
            "article_words": length_stats(len((row.get("text") or "").split()) for row in rows),
            "summary_words": length_stats(len((row.get("summary") or "").split()) for row in rows),
            "unique_urls": len({row.get("url") for row in rows}),
            "samples": sample_rows(rows, 1),
        }
    return report


def inspect_urdu_instruct(cfg):
    meta = ds.dataset_metadata(cfg["repo_id"], cfg["revision"])
    splits = ds.load_hf_splits(cfg["repo_id"], meta["resolved_sha"])
    report = {"metadata": meta, "splits": {}}
    for name, rows in splits.items():
        columns = sorted(rows[0].keys()) if rows else []
        category_column = next(
            (c for c in columns if c.casefold() in [x.casefold() for x in cfg["column_candidates"]["category"]]), None
        )
        categories = Counter(str(row.get(category_column)) for row in rows) if category_column else {}
        report["splits"][name] = {
            "rows": len(rows),
            "columns": columns,
            "category_column": category_column,
            "category_counts": dict(categories.most_common()),
            "samples": sample_rows(rows),
        }
    return report


def inspect_roman_urdu():
    meta = ds.dataset_metadata(ROMAN_URDU_REPO, None)
    return {"metadata": meta, "files": ds.list_dataset_files(ROMAN_URDU_REPO, None)}


def render(report) -> str:
    lines = ["# Phase 2 — Source inspection", ""]
    for source, data in report.items():
        lines.append(f"## {source}")
        if "error" in data:
            lines += [f"**ERROR:** {data['error']}", ""]
            continue
        meta = data.get("metadata", {})
        lines.append(
            f"- resolved sha: `{meta.get('resolved_sha')}` · card licence: `{meta.get('card_license')}` · gated: `{meta.get('gated')}`"
        )
        for split, info in data.get("splits", {}).items():
            extra = ""
            if "unique_ids" in info:
                extra = f", unique ids {info['unique_ids']}, rows/id {info['rows_per_id_distribution']}, is_impossible {info['is_impossible_rows']}"
            if info.get("category_counts"):
                extra = f", categories {info['category_counts']}"
            if "files" in info:
                extra = f", files {info['files']}, summary words {info['summary_words']}, article words {info['article_words']}"
            lines.append(f"- **{split}**: {info['rows']} rows, columns {info['columns']}{extra}")
        if "files" in data and "splits" not in data:
            lines.append(f"- files: {data['files'][:30]}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "data_v1.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results_v2" / "phase2_source_inspection")
    parser.add_argument("--overwrite", action="store_true", help="kept for compatibility; replacing is now the default")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # The inspection report is a diagnostic that can always be regenerated, so an
    # earlier (possibly failed) report is simply replaced. Protected folders stay protected.
    output_dir = prepare_output_dir(
        args.output_dir, overwrite=True, protected=[PROJECT_ROOT / "results", PROJECT_ROOT / "frozen"]
    )
    sources = config["sources"]
    report = {
        "uqa": safe("uqa", lambda: inspect_uqa(sources["uqa"])),
        "xlsum": safe("xlsum", lambda: inspect_xlsum(sources["xlsum"])),
        "urdu_instruct": safe("urdu_instruct", lambda: inspect_urdu_instruct(sources["urdu_instruct"])),
        "roman_urdu_parl_split": safe("roman_urdu", inspect_roman_urdu),
    }
    write_json(output_dir / "inspection.json", report)
    markdown = render(report)
    (output_dir / "INSPECTION.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved to {output_dir}")
    return 1 if any("error" in value for value in report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
