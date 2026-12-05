#!/usr/bin/env python
"""Phase 2, step B: build the data_v1 evaluation and training splits.

Reads configs/data_v1.yaml, downloads the sources at pinned revisions, and writes:

  data/processed/data_v1/
      qa_test.jsonl            1,000  UQA validation (= translated SQuAD 2.0 dev), 500/500
      qa_dev.jsonl               600  held-out UQA *train articles*, 300/300
      qa_train_pool.jsonl      9,000  6,000 answerable + 3,000 unanswerable, with pool_rank
      qa_train_main.jsonl      6,000  3,000/3,000 (50 % unanswerable)  = rank prefix of the pool
      qa_train_ratio33.jsonl   6,000  4,000/2,000 (33 % unanswerable)  = rank prefix of the pool
      qa_train_ratio00.jsonl   6,000  6,000/0     (0 % unanswerable)   = rank prefix of the pool
      summary_test.jsonl         500  XL-Sum Urdu official test minus the frozen 50
      summary_dev.jsonl          300  XL-Sum Urdu official validation
      summary_train.jsonl      3,000  XL-Sum Urdu official train (quality-filtered)
      instruction_dev.jsonl      100  urdu-instruct held-out split (translation removed)
      instruction_test.jsonl     200
      instruction_train.jsonl  3,000
  data/manifests/splits_data_v1.json      hashes, counts, resolved revisions, licences
  results_v2/phase2_data_build/
      build_report.json, contamination_report.json, DATA_REPORT.md,
      review_samples/*.jsonl  (blank fields for HUMAN review — never auto-filled)

The frozen historical sets (frozen/*.jsonl) are verified by hash first and are
only READ: their IDs, contexts, articles and titles are excluded from every new split.

Usage:  python scripts/build_datasets.py [--config configs/data_v2.yaml] [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import data_sources as ds  # noqa: E402
from urdu_assistant.data_prep import (  # noqa: E402
    NgramIndex,
    balanced_sample,
    clean_text,
    detect_columns,
    exact_keys,
    exact_overlap_field,
    group_qa_rows,
    instruction_filter,
    qa_training_filter,
    sample_balanced_by_context,
    stable_rng,
    strip_english_scaffold,
    stratified_sample,
    summary_hygiene,
    summary_training_filter,
    title_key,
)
from urdu_assistant.io_utils import (  # noqa: E402
    prepare_output_dir,
    read_jsonl,
    sha256_file,
    verify_frozen_files,
    write_json,
    write_jsonl,
)
from urdu_assistant.metrics import NO_ANSWER_URDU  # noqa: E402
from urdu_assistant.normalize import comparison_key  # noqa: E402

FROZEN_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "frozen_eval_v1.json"
FROZEN_QA = PROJECT_ROOT / "frozen" / "uqa_eval_100.jsonl"
FROZEN_SUMMARY = PROJECT_ROOT / "frozen" / "xlsum_urdu_test_50.jsonl"
REVIEW_SAMPLE_SIZE = 15


def log(message: str) -> None:
    print(message, flush=True)


def length_stats(values):
    values = sorted(values)
    if not values:
        return {}
    return {
        "n": len(values),
        "mean": round(mean(values), 1),
        "median": median(values),
        "p95": values[int(0.95 * (len(values) - 1))],
        "max": values[-1],
    }


def class_counts(records):
    return {
        "answerable": sum(not r["is_impossible"] for r in records),
        "unanswerable": sum(bool(r["is_impossible"]) for r in records),
    }


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------
def qa_output(record, split, cfg_src, version):
    answers = record["answers"]
    return {
        "id": record["id"],
        "task": "qa",
        "split": split,
        "title": record["title"],
        "context": record["context"],
        "question": record["question"],
        "is_impossible": record["is_impossible"],
        "answers": answers,
        "answer_starts": record["answer_starts"],
        # Single-answer fields keep the historical schema usable by Phase 1 code.
        "answer": answers[0] if answers else "",
        "answer_start": record["answer_starts"][0] if answers else -1,
        # Training target (Phase 4 formats it into the chat template).
        "target": NO_ANSWER_URDU if record["is_impossible"] else answers[0],
        "source_dataset": cfg_src["repo_id"],
        "source_revision": cfg_src["revision"],
        "source_split": record["source_split"],
        "source_rows": record["source_rows"],
        "data_version": version,
    }


def build_qa(config, frozen_qa, report):
    cfg_src, sizes, qa_cfg, leak = config["sources"]["uqa"], config["sizes"], config["qa"], config["leakage"]
    seed, version = config["seed"], config["version"]

    log("[qa] loading UQA ...")
    splits = ds.load_hf_splits(cfg_src["repo_id"], cfg_src["revision"])
    resolve = bool(qa_cfg.get("resolve_context_variants", False))  # False reproduces data_v1
    test_records, test_counts = group_qa_rows(
        splits[cfg_src["test_source_split"]], cfg_src["test_source_split"], resolve_variants=resolve
    )
    train_records, train_counts = group_qa_rows(
        splits[cfg_src["train_split"]], cfg_src["train_split"], resolve_variants=resolve
    )
    del splits
    report["qa"] = {
        "grouping": {"test_source": dict(test_counts), "train_source": dict(train_counts)},
        "resolve_context_variants": resolve,
        "test_source_pool_before_sampling": class_counts(test_records),
    }

    frozen_ids = {r["id"] for r in frozen_qa}
    frozen_ctx = {comparison_key(r["context"]) for r in frozen_qa}
    frozen_titles = {title_key(r["title"]) for r in frozen_qa}
    ctx_key = {}
    for r in test_records + train_records:
        if r["context"] not in ctx_key:  # contexts repeat ~5-10x; normalise once
            ctx_key[r["context"]] = comparison_key(r["context"])
    tkey = {r["id"]: title_key(r["title"]) for r in train_records}

    # ---- test: UQA validation (SQuAD dev articles are disjoint from train articles by design)
    test_pool = [r for r in test_records if r["id"] not in frozen_ids and ctx_key[r["context"]] not in frozen_ctx]
    n_test = sizes["qa_test_per_class"]
    qa_test = sample_balanced_by_context(
        test_pool, {False: n_test, True: n_test}, stable_rng(seed, "qa_test"), qa_cfg["eval_max_per_context_per_class"]
    )

    # ---- dev: whole held-out train ARTICLES (never seen in training), frozen articles excluded
    has_class = {}
    for r in train_records:
        has_class.setdefault(tkey[r["id"]], set()).add(r["is_impossible"])
    eligible_titles = sorted(t for t, cls in has_class.items() if t and len(cls) == 2 and t not in frozen_titles)
    stable_rng(seed, "qa_dev_titles").shuffle(eligible_titles)
    n_dev, n_titles = sizes["qa_dev_per_class"], qa_cfg["dev_num_titles"]
    while True:
        holdout = set(eligible_titles[:n_titles])
        dev_pool = [
            r
            for r in train_records
            if tkey[r["id"]] in holdout and r["id"] not in frozen_ids and ctx_key[r["context"]] not in frozen_ctx
        ]
        try:
            qa_dev = sample_balanced_by_context(
                dev_pool, {False: n_dev, True: n_dev}, stable_rng(seed, "qa_dev"), qa_cfg["eval_max_per_context_per_class"]
            )
            break
        except ValueError:
            if n_titles >= len(eligible_titles):
                raise
            n_titles = min(n_titles + 10, len(eligible_titles))
            log(f"[qa] dev needs more articles; trying {n_titles} held-out titles")
    report["qa"]["dev_heldout_titles"] = {"configured": qa_cfg["dev_num_titles"], "used": n_titles}

    # ---- training pools
    eval_records = qa_test + qa_dev + frozen_qa
    eval_ids = {r["id"] for r in eval_records}
    eval_ctx = {comparison_key(r["context"]) for r in eval_records}
    index = NgramIndex(leak["ngram_n"], leak["boilerplate_doc_freq"])
    for context in sorted({r["context"] for r in eval_records}):
        index.add(f"ctx:{comparison_key(context)[:40]}", context)
    index.finalise()

    reasons, overlap_cache, examples, candidates = Counter(), {}, [], []
    for r in train_records:
        if tkey[r["id"]] in holdout:
            reasons["heldout_dev_article"] += 1
            continue
        if tkey[r["id"]] in frozen_titles:
            reasons["frozen_eval_article"] += 1
            continue
        if r["id"] in eval_ids:
            reasons["eval_id"] += 1
            continue
        if ctx_key[r["context"]] in eval_ctx:
            reasons["eval_context_exact"] += 1
            continue
        reason = qa_training_filter(r, qa_cfg["train_max_answer_words"], qa_cfg["train_max_context_words"])
        if reason:
            reasons[reason] += 1
            continue
        if r["context"] not in overlap_cache:
            overlap_cache[r["context"]] = index.overlap(r["context"])
        shared, owner = overlap_cache[r["context"]]
        if shared > leak["max_shared_ngrams"]:
            reasons["eval_context_ngram_overlap"] += 1
            if len(examples) < 20:
                examples.append({"train_id": r["id"], "shared_ngrams": shared, "eval_doc": owner})
            continue
        candidates.append(r)
    report["qa"]["train_filter"] = dict(reasons)
    report["qa"]["train_candidates"] = class_counts(candidates)

    pool = sample_balanced_by_context(
        candidates,
        {False: sizes["qa_train_answerable"], True: sizes["qa_train_unanswerable"]},
        stable_rng(seed, "qa_train_pool"),
        qa_cfg["train_max_per_context_per_class"],
    )
    ranked = {False: [], True: []}
    for r in pool:
        ranked[r["is_impossible"]].append(r)

    def subset(n_ans, n_unans, name):
        rows = ranked[False][:n_ans] + ranked[True][:n_unans]
        stable_rng(seed, name).shuffle(rows)
        return rows

    m = sizes["qa_train_main_per_class"]
    total = 2 * m
    outputs = {
        "qa_test": [qa_output(r, "test", cfg_src, version) for r in qa_test],
        "qa_dev": [qa_output(r, "dev", cfg_src, version) for r in qa_dev],
    }
    pool_rows = []
    for label in (False, True):
        for rank, r in enumerate(ranked[label]):
            row = qa_output(r, "train", cfg_src, version)
            row["pool_rank"] = rank
            pool_rows.append(row)
    outputs["qa_train_pool"] = pool_rows
    outputs["qa_train_main"] = [qa_output(r, "train", cfg_src, version) for r in subset(m, m, "qa_main")]
    n33 = round(total / 3)
    outputs["qa_train_ratio33"] = [
        qa_output(r, "train", cfg_src, version) for r in subset(total - n33, n33, "qa_ratio33")
    ]
    outputs["qa_train_ratio00"] = [qa_output(r, "train", cfg_src, version) for r in subset(total, 0, "qa_ratio00")]

    title_overlap = len({title_key(r["title"]) for r in test_records} & set(tkey.values()))
    report["qa"]["diagnostics"] = {
        "validation_titles_also_in_train_titles": title_overlap,
        "context_words_test": length_stats(len(r["context"].split()) for r in qa_test),
        "context_words_train_main": length_stats(len(r["context"].split()) for r in outputs["qa_train_main"]),
        "answers_per_test_question": dict(Counter(len(r["answers"]) for r in qa_test if not r["is_impossible"])),
        "answers_per_question_in_test_source_pool": dict(
            Counter(len(r["answers"]) for r in test_records if not r["is_impossible"])
        ),
    }
    contamination = {"ngram_index_size": index.size, "boilerplate_ngrams": index.boilerplate_size, "examples": examples}
    return outputs, contamination


# ---------------------------------------------------------------------------
# Summarisation
# ---------------------------------------------------------------------------
def summary_output(row, split, cfg_src, files, version):
    return {
        "id": row["gem_id"],
        "task": "summarization",
        "split": split,
        "gem_id": row["gem_id"],
        "url": row.get("url"),
        "title": row.get("title"),
        "text": row["text"],
        "summary": row["summary"],
        "source_dataset": cfg_src["repo_id"],
        "source_revision": cfg_src["revision"],
        "source_files": files,
        "data_version": version,
    }


def build_summaries(config, frozen_summaries, report):
    cfg_src, sizes, cfg, leak = (
        config["sources"]["xlsum"],
        config["sizes"],
        config["summarization"],
        config["leakage"],
    )
    seed, version = config["seed"], config["version"]
    hyg = (cfg["hygiene_min_article_words"], tuple(cfg["hygiene_summary_words"]))
    all_files = ds.list_dataset_files(cfg_src["repo_id"], cfg_src["revision"])
    data, files_used = {}, {}
    for split, token in cfg_src["files"].items():
        files_used[split] = ds.pick_split_files(all_files, cfg_src["language_dir"], token)
        log(f"[summary] loading {split}: {files_used[split]}")
        data[split] = ds.load_parquet_files(cfg_src["repo_id"], cfg_src["revision"], files_used[split])
    report["summary"] = {"files_used": files_used, "rows_in": {k: len(v) for k, v in data.items()}}

    frozen_keys = exact_keys(frozen_summaries, ["gem_id", "url", "text"])

    def hygiene_pass(rows, name):
        kept, reasons = [], Counter()
        for row in rows:
            if not row.get("gem_id"):
                reasons["missing_id"] += 1
                continue
            reason = summary_hygiene(row.get("text") or "", row.get("summary") or "", *hyg)
            if reason:
                reasons[reason] += 1
                continue
            field = exact_overlap_field(row, frozen_keys)
            if field:
                reasons[f"frozen_overlap_{field}"] += 1
                continue
            kept.append(row)
        report["summary"][f"hygiene_{name}"] = dict(reasons)
        kept.sort(key=lambda r: r["gem_id"])
        return kept

    test_pool = hygiene_pass(data["test"], "test")
    stable_rng(seed, "summary_test").shuffle(test_pool)
    summary_test = test_pool[: sizes["summary_test"]]
    dev_pool = hygiene_pass(data["validation"], "dev")
    stable_rng(seed, "summary_dev").shuffle(dev_pool)
    summary_dev = dev_pool[: sizes["summary_dev"]]
    for name, rows, need in (("test", summary_test, sizes["summary_test"]), ("dev", summary_dev, sizes["summary_dev"])):
        if len(rows) < need:
            raise ValueError(f"Only {len(rows)} summary {name} items after hygiene; need {need}.")

    evaluation = summary_test + summary_dev + frozen_summaries
    protected = exact_keys(evaluation, ["gem_id", "url", "text", "summary"])
    index = NgramIndex(leak["ngram_n"], leak["boilerplate_doc_freq"])
    for row in evaluation:
        index.add(f"{row['gem_id']}#text", row["text"])
        index.add(f"{row['gem_id']}#summary", row["summary"])
    index.finalise()

    train_pool = hygiene_pass(data["train"], "train")
    stable_rng(seed, "summary_train").shuffle(train_pool)
    reasons, examples, seen_urls, seen_text, summary_train = Counter(), [], set(), set(), []
    for row in train_pool:  # lazy: stop once enough clean items are accepted
        if len(summary_train) >= sizes["summary_train"]:
            break
        reason = summary_training_filter(
            row["text"],
            row["summary"],
            cfg["train_max_article_words"],
            tuple(cfg["train_summary_words"]),
            cfg["train_min_unigram_precision"],
        )
        if reason:
            reasons[reason] += 1
            continue
        field = exact_overlap_field(row, protected)
        if field:
            reasons[f"eval_exact_{field}"] += 1
            continue
        text_key = comparison_key(row["text"])
        if row.get("url") in seen_urls or text_key in seen_text:
            reasons["duplicate_within_train"] += 1
            continue
        shared_text, owner_text = index.overlap(row["text"])
        shared_summary, owner_summary = index.overlap(row["summary"])
        if shared_text + shared_summary > leak["max_shared_ngrams"]:
            reasons["eval_ngram_overlap"] += 1
            if len(examples) < 20:
                examples.append(
                    {"train_id": row["gem_id"], "shared_ngrams": shared_text + shared_summary,
                     "eval_doc": owner_text or owner_summary}
                )
            continue
        seen_urls.add(row.get("url"))
        seen_text.add(text_key)
        summary_train.append(row)
    if len(summary_train) < sizes["summary_train"]:
        raise ValueError(f"Only {len(summary_train)} clean summary training items; need {sizes['summary_train']}.")
    report["summary"]["train_filter_until_target"] = dict(reasons)
    report["summary"]["diagnostics"] = {
        f"{name}_{field}_words": length_stats(len(r[field].split()) for r in rows)
        for name, rows in (("test", summary_test), ("dev", summary_dev), ("train", summary_train))
        for field in ("text", "summary")
    }
    outputs = {
        "summary_test": [summary_output(r, "test", cfg_src, files_used["test"], version) for r in summary_test],
        "summary_dev": [summary_output(r, "dev", cfg_src, files_used["validation"], version) for r in summary_dev],
        "summary_train": [summary_output(r, "train", cfg_src, files_used["train"], version) for r in summary_train],
    }
    contamination = {"ngram_index_size": index.size, "boilerplate_ngrams": index.boilerplate_size, "examples": examples}
    return outputs, contamination


# ---------------------------------------------------------------------------
# Instruction following
# ---------------------------------------------------------------------------
def prompt_key(record):
    return comparison_key(f"{record['instruction']} {record['input']}")


def build_instructions(config, resolved_sha, task_eval_index, report):
    cfg_src, sizes, cfg, leak = (
        config["sources"]["urdu_instruct"],
        config["sizes"],
        config["instruction"],
        config["leakage"],
    )
    seed, version = config["seed"], config["version"]
    log("[instruction] loading urdu-instruct ...")
    splits = ds.load_hf_splits(cfg_src["repo_id"], resolved_sha)
    columns = sorted({key for rows in splits.values() for key in (rows[0].keys() if rows else [])})
    mapping = detect_columns(columns, cfg_src["column_candidates"])
    report["instruction"] = {"splits_available": {k: len(v) for k, v in splits.items()}, "columns": columns,
                             "column_mapping": mapping}
    if not mapping["instruction"] or not mapping["output"]:
        raise ValueError(
            f"Could not find instruction/output columns in {columns}. "
            "Add the real column names to sources.urdu_instruct.column_candidates in a NEW config version."
        )

    def to_record(row, split, index):
        def field(name):
            column = mapping.get(name)
            return clean_text(str(row.get(column) or "")) if column else ""

        # keep line breaks of the output (lists, steps); only strip the ends
        output_raw = str(row.get(mapping["output"]) or "").strip()
        return {
            "id": f"urdu_instruct-{split}-{index}",
            "instruction": field("instruction"),
            "input": field("input"),
            "output": output_raw,
            "category": field("category") or "unknown",
            "source_split": split,
            "source_row": index,
        }

    strip_labels = bool(cfg.get("strip_english_labels", False))  # False reproduces data_v1
    sampling = cfg.get("sampling", "proportional")  # "proportional" (data_v1) or "balanced"
    sampler = {"proportional": stratified_sample, "balanced": balanced_sample}[sampling]
    report["instruction"]["sampling"] = sampling
    report["instruction"]["strip_english_labels"] = strip_labels

    filtered = {}
    for split, rows in splits.items():
        kept, reasons = [], Counter()
        stripped = 0
        for index, row in enumerate(rows):
            record = to_record(row, split, index)
            if strip_labels:
                record["output"], changed = strip_english_scaffold(record["output"])
                stripped += changed
            reason = instruction_filter(
                record,
                cfg["min_output_arabic_ratio"],
                cfg["min_instruction_arabic_ratio"],
                tuple(cfg["output_words"]),
                cfg_src["excluded_categories"],
            )
            if reason:
                reasons[reason] += 1
                continue
            kept.append(record)
        filtered[split] = kept
        report["instruction"][f"filter_{split}"] = dict(reasons)
        report["instruction"][f"english_labels_stripped_{split}"] = stripped
        report["instruction"][f"categories_after_filter_{split}"] = dict(
            Counter(r["category"] for r in kept).most_common()
        )
        report["instruction"][f"categories_before_{split}"] = dict(
            Counter(to_record(r, split, i)["category"] for i, r in enumerate(rows)).most_common()
        )
    del splits

    def dedup(records):
        seen, out = set(), []
        for r in records:
            key = prompt_key(r)
            if key and key not in seen:
                seen.add(key)
                out.append(r)
        return out

    category = lambda r: r["category"]  # noqa: E731
    if "test" in filtered:
        heldout_pool, train_source = dedup(filtered["test"]), filtered.get("train", [])
        report["instruction"]["heldout_source"] = "official test split"
    else:
        train_all = dedup(filtered["train"])
        held = sampler(train_all, cfg["fallback_holdout_if_no_test_split"], category,
                       stable_rng(seed, "instruction_fallback"))
        held_ids = {r["id"] for r in held}
        heldout_pool = held
        train_source = [r for r in filtered["train"] if r["id"] not in held_ids]
        report["instruction"]["heldout_source"] = "fallback: stratified hold-out from train (no test split)"

    n_dev, n_test = sizes["instruction_dev"], sizes["instruction_test"]
    selected = sampler(heldout_pool, n_dev + n_test, category, stable_rng(seed, "instruction_eval"))
    dev = sampler(selected, n_dev, category, stable_rng(seed, "instruction_dev"))
    dev_ids = {r["id"] for r in dev}
    test = [r for r in selected if r["id"] not in dev_ids]

    # Protect the WHOLE held-out pool (not only the 300 sampled items): any held-out
    # prompt may be used later for qualitative checks.
    protected_prompts = {prompt_key(r) for r in heldout_pool}
    protected_outputs = {comparison_key(r["output"]) for r in heldout_pool}
    index = NgramIndex(leak["ngram_n"], leak["boilerplate_doc_freq"])
    for r in heldout_pool:
        index.add(r["id"], f"{r['instruction']} {r['input']} {r['output']}")
    index.finalise()

    reasons, examples, candidates = Counter(), [], []
    for r in dedup(train_source):
        if prompt_key(r) in protected_prompts:
            reasons["heldout_prompt_exact"] += 1
            continue
        if comparison_key(r["output"]) in protected_outputs:
            reasons["heldout_output_exact"] += 1
            continue
        text = f"{r['instruction']} {r['input']} {r['output']}"
        shared, owner = index.overlap(text)
        if shared > leak["max_shared_ngrams"]:
            reasons["heldout_ngram_overlap"] += 1
            if len(examples) < 20:
                examples.append({"train_id": r["id"], "shared_ngrams": shared, "eval_doc": owner})
            continue
        shared, owner = task_eval_index.overlap(text)
        if shared > leak["max_shared_ngrams"]:
            reasons["qa_or_summary_eval_ngram_overlap"] += 1
            if len(examples) < 20:
                examples.append({"train_id": r["id"], "shared_ngrams": shared, "eval_doc": owner})
            continue
        candidates.append(r)
    report["instruction"]["train_filter"] = dict(reasons)
    train = sampler(candidates, sizes["instruction_train"], category, stable_rng(seed, "instruction_train"))

    def out(record, split):
        return {
            **record,
            "task": "instruction",
            "split": split,
            "source_dataset": cfg_src["repo_id"],
            "source_revision": resolved_sha,
            "data_version": version,
        }

    outputs = {
        "instruction_dev": [out(r, "dev") for r in dev],
        "instruction_test": [out(r, "test") for r in test],
        "instruction_train": [out(r, "train") for r in train],
    }
    for name, rows in outputs.items():
        report["instruction"][f"categories_{name}"] = dict(Counter(r["category"] for r in rows).most_common())
        by_category = {}
        for r in rows:
            by_category.setdefault(r["category"], []).append(len(r["output"].split()))
        report["instruction"][f"output_words_by_category_{name}"] = {
            c: length_stats(v) for c, v in sorted(by_category.items())
        }
    contamination = {"ngram_index_size": index.size, "boilerplate_ngrams": index.boilerplate_size, "examples": examples}
    return outputs, contamination


# ---------------------------------------------------------------------------
# Final independent checks
# ---------------------------------------------------------------------------
def final_checks(outputs, frozen_qa, frozen_summaries):
    """Re-check isolation on the WRITTEN records. Any failure aborts the build."""
    checks = {}

    def keys(rows, fn):
        return {fn(r) for r in rows}

    qa_eval = outputs["qa_test"] + outputs["qa_dev"] + frozen_qa
    qa_train = outputs["qa_train_pool"]
    checks["qa_train_vs_eval_ids"] = len(keys(qa_train, lambda r: r["id"]) & keys(qa_eval, lambda r: r["id"]))
    checks["qa_train_vs_eval_contexts"] = len(
        keys(qa_train, lambda r: comparison_key(r["context"])) & keys(qa_eval, lambda r: comparison_key(r["context"]))
    )
    checks["qa_train_vs_dev_and_frozen_titles"] = len(
        keys(qa_train, lambda r: title_key(r["title"]))
        & keys(outputs["qa_dev"] + frozen_qa, lambda r: title_key(r["title"]))
    )
    checks["qa_test_vs_dev_ids"] = len(keys(outputs["qa_test"], lambda r: r["id"]) & keys(outputs["qa_dev"], lambda r: r["id"]))

    s_eval = outputs["summary_test"] + outputs["summary_dev"] + frozen_summaries
    s_train = outputs["summary_train"]
    for field in ("gem_id", "url"):
        checks[f"summary_train_vs_eval_{field}"] = len(keys(s_train, lambda r: r.get(field)) & keys(s_eval, lambda r: r.get(field)))
    checks["summary_train_vs_eval_text"] = len(
        keys(s_train, lambda r: comparison_key(r["text"])) & keys(s_eval, lambda r: comparison_key(r["text"]))
    )
    checks["summary_test_vs_frozen_gem_id"] = len(
        keys(outputs["summary_test"], lambda r: r["gem_id"]) & keys(frozen_summaries, lambda r: r["gem_id"])
    )

    i_eval = outputs["instruction_dev"] + outputs["instruction_test"]
    checks["instruction_train_vs_eval_prompts"] = len(
        keys(outputs["instruction_train"], prompt_key) & keys(i_eval, prompt_key)
    )
    checks["instruction_dev_vs_test_ids"] = len(
        keys(outputs["instruction_dev"], lambda r: r["id"]) & keys(outputs["instruction_test"], lambda r: r["id"])
    )

    for name, rows in outputs.items():
        ids = [r["id"] for r in rows]
        checks[f"duplicate_ids_in_{name}"] = len(ids) - len(set(ids))
    failed = {k: v for k, v in checks.items() if v}
    return checks, failed


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_review_samples(outputs, report_dir):
    """First N rows of every eval/train file, with BLANK fields for a human reviewer."""
    sample_dir = report_dir / "review_samples"
    for name, rows in outputs.items():
        if name in ("qa_train_pool", "qa_train_ratio33", "qa_train_ratio00"):
            continue
        sample = []
        for row in rows[:REVIEW_SAMPLE_SIZE]:
            item = {k: row[k] for k in row if k not in ("source_rows", "answer_starts", "source_files")}
            item["human_review"] = {"reviewer": None, "fluent_urdu": None, "label_correct": None, "notes": ""}
            sample.append(item)
        write_jsonl(sample_dir / f"{name}.jsonl", sample)


def render_report(manifest, report, contamination, checks) -> str:
    lines = [f"# Phase 2 — Data build report ({manifest['version']})", ""]
    lines += ["## Files", "", "| file | rows | composition | sha256 (first 12) |", "|---|---:|---|---|"]
    for name, entry in manifest["files"].items():
        lines.append(f"| `{entry['path']}` | {entry['rows']} | {entry.get('composition', '')} | `{entry['sha256'][:12]}` |")
    lines += ["", "## Sources", ""]
    for name, src in manifest["sources"].items():
        lines.append(
            f"- **{name}**: `{src['repo_id']}` @ `{src['resolved_sha']}` · card licence `{src['card_license']}` · note: {src['license_note']}"
        )
    lines += ["", "## Filtering and grouping", "", "```json"]
    lines += [json.dumps(report, ensure_ascii=False, indent=2), "```", "", "## Contamination", "", "```json"]
    lines += [json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in contamination.items()},
                         ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Final isolation checks (all must be 0)", ""]
    lines += [f"- {k}: {v}" for k, v in checks.items()]
    lines += [
        "",
        "## Human review (to be done by the team — not automated)",
        "",
        f"`review_samples/` holds the first {REVIEW_SAMPLE_SIZE} rows of each split with blank `human_review` fields.",
        "Fill them by hand (fluent Urdu? label/answer correct?) and report the counts. Do not auto-fill.",
    ]
    return "\n".join(lines) + "\n"


def verify_existing_build(manifest_path: Path, version: str) -> int:
    """Check every file of a completed build against its manifest (hash + rows)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for name, entry in manifest["files"].items():
        path = PROJECT_ROOT / entry["path"]
        if not path.is_file():
            bad.append(f"{name}: missing")
        elif sha256_file(path) != entry["sha256"]:
            bad.append(f"{name}: hash differs")
    if bad:
        log(f"[{version}] completed build exists but does NOT match its manifest: {bad}")
        log("Restore the files (git checkout data/) or rebuild with --overwrite.")
        return 3
    log(f"[{version}] already built; all {len(manifest['files'])} files match {manifest_path.name}. Nothing to do.")
    log("Use --overwrite only if you really intend to rebuild this version.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "data_v2.yaml")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing build of the SAME version")
    args = parser.parse_args()

    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    protected = [PROJECT_ROOT / "results", PROJECT_ROOT / "frozen"]
    manifest_path = PROJECT_ROOT / config["output"]["manifest"]
    # The manifest is written LAST, so it exists only after a complete build.
    # A completed build is protected (needs --overwrite); leftovers of an
    # interrupted or failed build are replaced automatically.
    if manifest_path.exists() and not args.overwrite:
        # Re-running a finished build is not an error: verify it and stop.
        return verify_existing_build(manifest_path, config["version"])
    replace = True
    data_dir = prepare_output_dir(PROJECT_ROOT / config["output"]["data_dir"], replace, protected)
    report_dir = prepare_output_dir(PROJECT_ROOT / config["output"]["report_dir"], replace, protected)

    log("[frozen] verifying hashes ...")
    frozen_status = verify_frozen_files(FROZEN_MANIFEST, PROJECT_ROOT)
    frozen_qa, frozen_summaries = read_jsonl(FROZEN_QA), read_jsonl(FROZEN_SUMMARY)

    log("[sources] resolving revisions and licences ...")
    sources_meta = {}
    for name, src in config["sources"].items():
        meta = ds.dataset_metadata(src["repo_id"], src["revision"])
        if src["revision"] and meta["resolved_sha"] != src["revision"]:
            raise ValueError(f"{name}: requested {src['revision']} but resolved {meta['resolved_sha']}")
        sources_meta[name] = {**meta, "license_note": src["license_note"]}

    report, contamination, outputs = {}, {}, {}
    qa_out, contamination["qa"] = build_qa(config, frozen_qa, report)
    outputs.update(qa_out)
    sum_out, contamination["summary"] = build_summaries(config, frozen_summaries, report)
    outputs.update(sum_out)

    leak = config["leakage"]
    task_eval_index = NgramIndex(leak["ngram_n"], leak["boilerplate_doc_freq"])
    for row in outputs["qa_test"] + outputs["qa_dev"] + frozen_qa:
        task_eval_index.add(row["id"], row["context"])
    for row in outputs["summary_test"] + outputs["summary_dev"] + frozen_summaries:
        task_eval_index.add(row["gem_id"], f"{row['text']} {row['summary']}")
    task_eval_index.finalise()
    inst_out, contamination["instruction"] = build_instructions(
        config, sources_meta["urdu_instruct"]["resolved_sha"], task_eval_index, report
    )
    outputs.update(inst_out)

    checks, failed = final_checks(outputs, frozen_qa, frozen_summaries)
    contamination["final_checks"] = checks
    write_json(report_dir / "contamination_report.json", contamination)
    write_json(report_dir / "build_report.json", report)
    if failed:
        log(f"FAILED isolation checks: {failed}. Nothing was written to {data_dir}.")
        return 2

    files = {}
    for name, rows in outputs.items():
        path = data_dir / f"{name}.jsonl"
        write_jsonl(path, rows)
        entry = {"path": str(path.relative_to(PROJECT_ROOT)), "rows": len(rows), "sha256": sha256_file(path)}
        if name.startswith("qa_"):
            counts = class_counts(rows)
            entry["composition"] = f"{counts['answerable']} answerable / {counts['unanswerable']} unanswerable"
        files[name] = entry
        log(f"  wrote {entry['path']}  ({len(rows)} rows)")

    manifest = {
        "version": config["version"],
        "seed": config["seed"],
        "config_file": args.config.name,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "frozen_sets_verified": frozen_status,
        "sources": sources_meta,
        "files": files,
        "usage_rules": {
            "test_files": "qa_test, summary_test, instruction_test: final evaluation ONLY; never for training, "
            "prompt tuning, checkpoint or threshold selection.",
            "dev_files": "model/checkpoint/threshold selection.",
            "nesting": "qa_train_main / ratio33 / ratio00 are pool_rank prefixes of qa_train_pool (same total size).",
            "license": "Non-commercial research use (UQA paper CC BY-NC 4.0; XL-Sum CC BY-NC-SA 4.0).",
        },
    }
    write_json(manifest_path, manifest)
    write_review_samples(outputs, report_dir)
    (report_dir / "DATA_REPORT.md").write_text(render_report(manifest, report, contamination, checks), encoding="utf-8")
    log(f"Manifest: {manifest_path}\nReport:   {report_dir / 'DATA_REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
