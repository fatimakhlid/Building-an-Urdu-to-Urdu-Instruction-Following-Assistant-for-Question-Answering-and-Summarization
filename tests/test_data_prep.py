"""Tests for urdu_assistant.data_prep and the pure helper in data_sources.

Written by the assistant and NOT executed by it. Synthetic data only: no
network, no Hugging Face downloads.
"""

import pytest

from urdu_assistant.data_prep import (
    NgramIndex,
    arabic_letter_ratio,
    choose_holdout_titles,
    clean_text,
    detect_columns,
    exact_keys,
    exact_overlap_field,
    group_qa_rows,
    instruction_filter,
    locate_answer,
    qa_training_filter,
    sample_balanced_by_context,
    stable_rng,
    stratified_sample,
    summary_hygiene,
    summary_training_filter,
    title_key,
    unigram_precision,
)
from urdu_assistant.data_sources import pick_split_files

# 25 distinct two-letter Urdu "words" (no characters touched by v2 normalisation).
WORDS = [a + b for a in "بپتٹج" for b in "دڈرزس"]


def sentence(start, length):
    return " ".join(WORDS[(start + i) % len(WORDS)] for i in range(length))


# ---------------------------------------------------------------------------
# keys and helpers
# ---------------------------------------------------------------------------
def test_title_key_merges_underscores_and_doubled_titles():
    assert title_key("امریکن_آئیڈل امریکن_آئیڈل") == title_key("امریکن آئیڈل")
    assert title_key("امریکن_آئیڈل") == title_key("امریکن  آئیڈل")
    assert title_key(None) == ""


def test_clean_text_collapses_whitespace_only():
    assert clean_text("  اردو \n زبان\t") == "اردو زبان"
    assert clean_text(None) == ""


def test_stable_rng_is_reproducible_and_independent():
    a = [stable_rng(1, "x").random() for _ in range(2)]
    assert a[0] == a[1]
    assert stable_rng(1, "x").random() != stable_rng(1, "y").random()


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------
def test_locate_answer_trusts_matching_offset_and_falls_back():
    context = "لاہور پاکستان کا شہر ہے اور لاہور بڑا ہے"
    assert locate_answer(context, "لاہور", 0) == 0
    second = context.rfind("لاہور")
    assert locate_answer(context, "لاہور", second) == second
    assert locate_answer(context, "لاہور", 5) == 0  # wrong offset -> first occurrence
    assert locate_answer(context, "کراچی", None) is None
    assert locate_answer(context, "", 0) is None


def _row(qid, answer="", start=None, impossible=False, context="لاہور پاکستان کا ایک بڑا شہر ہے", question="شہر کون سا ہے؟"):
    return {
        "id": qid,
        "title": "شہر",
        "context": context,
        "question": question,
        "is_impossible": impossible,
        "answer": answer,
        "answer_start": start,
    }


def test_group_qa_rows_merges_multiple_gold_answers():
    rows = [_row("q1", "لاہور", 0), _row("q1", "لاہور پاکستان", 0), _row("q1", "لاہور", 0)]
    records, counts = group_qa_rows(rows, "validation")
    assert len(records) == 1
    assert records[0]["answers"] == ["لاہور", "لاہور پاکستان"]
    assert records[0]["source_rows"] == [0, 1, 2]
    assert counts["questions_with_multiple_rows"] == 1


def test_group_qa_rows_drops_conflicts_missing_answers_and_malformed_rows():
    rows = [
        _row("conflict", "لاہور", 0),
        _row("conflict", "لاہور", 0, question="دوسرا سوال؟"),
        _row("missing", "کراچی", None),  # answer not in context
        _row("unans", impossible=True),
        {**_row("bad"), "is_impossible": "False"},  # not a bool
    ]
    records, counts = group_qa_rows(rows, "train")
    assert [r["id"] for r in records] == ["unans"]
    assert records[0]["answers"] == []
    assert counts["dropped_conflicting_rows"] == 1
    assert counts["dropped_no_valid_answer"] == 1
    assert counts["answer_not_in_context"] == 1
    assert counts["dropped_malformed_row"] == 1


def test_qa_training_filter():
    record = {"context": sentence(0, 20), "is_impossible": False, "answers": [sentence(0, 5)]}
    assert qa_training_filter(record, max_answer_words=10, max_context_words=30) is None
    assert qa_training_filter(record, max_answer_words=3, max_context_words=30) == "answer_too_long"
    assert qa_training_filter(record, max_answer_words=10, max_context_words=10) == "context_too_long"
    unanswerable = {"context": sentence(0, 20), "is_impossible": True, "answers": []}
    assert qa_training_filter(unanswerable, max_answer_words=1, max_context_words=30) is None


def _qa_pool():
    records = []
    for c in range(10):  # 10 contexts, 3 answerable + 3 unanswerable questions each
        context = sentence(c, 15)
        for k in range(3):
            records.append({"id": f"a{c}{k}", "context": context, "is_impossible": False})
            records.append({"id": f"u{c}{k}", "context": context, "is_impossible": True})
    return records


def test_sample_balanced_by_context_respects_counts_and_cap():
    sample = sample_balanced_by_context(_qa_pool(), {False: 8, True: 8}, stable_rng(0, "t"), 1)
    assert sum(not r["is_impossible"] for r in sample) == 8
    assert sum(r["is_impossible"] for r in sample) == 8
    per_key = {}
    for r in sample:
        key = (r["context"], r["is_impossible"])
        per_key[key] = per_key.get(key, 0) + 1
    assert max(per_key.values()) == 1


def test_sample_balanced_by_context_is_deterministic():
    first = sample_balanced_by_context(_qa_pool(), {False: 5, True: 5}, stable_rng(7, "t"), 2)
    second = sample_balanced_by_context(_qa_pool(), {False: 5, True: 5}, stable_rng(7, "t"), 2)
    assert [r["id"] for r in first] == [r["id"] for r in second]


def test_sample_balanced_by_context_raises_when_cap_makes_it_impossible():
    with pytest.raises(ValueError):
        sample_balanced_by_context(_qa_pool(), {False: 11, True: 1}, stable_rng(0, "t"), 1)


def test_choose_holdout_titles():
    titles = ["ب", "پ", "ت", "", "ب"]
    first = choose_holdout_titles(titles, 2, stable_rng(1, "h"))
    assert first == choose_holdout_titles(list(reversed(titles)), 2, stable_rng(1, "h"))
    assert len(first) == 2 and "" not in first
    with pytest.raises(ValueError):
        choose_holdout_titles(titles, 4, stable_rng(1, "h"))


# ---------------------------------------------------------------------------
# summarisation
# ---------------------------------------------------------------------------
def test_summary_hygiene():
    article = sentence(0, 60)
    assert summary_hygiene(article, sentence(1, 10), 50, (5, 100)) is None
    assert summary_hygiene("", sentence(1, 10), 50, (5, 100)) == "empty"
    assert summary_hygiene(sentence(0, 20), sentence(1, 10), 50, (5, 100)) == "article_too_short"
    assert summary_hygiene(article, sentence(1, 3), 50, (5, 100)) == "summary_length_out_of_range"


def test_unigram_precision():
    assert unigram_precision("بد بڈ", "بد تر") == pytest.approx(0.5)
    assert unigram_precision("", "بد") == 0.0


def test_summary_training_filter():
    article = sentence(0, 50)
    # all words occur in the article, but in reversed order, so it is not a copied span
    supported = " ".join(reversed(sentence(5, 12).split()))
    assert summary_training_filter(article, supported, 900, (10, 60), 0.5) is None
    copied = " ".join(article.split()[5:17])
    assert summary_training_filter(article, copied, 900, (10, 60), 0.5) == "summary_copied_from_article"
    unsupported = " ".join(["اجنبی"] * 12)
    assert summary_training_filter(article, unsupported, 900, (10, 60), 0.5) == "low_summary_support_in_article"
    assert summary_training_filter(article, supported, 40, (10, 60), 0.5) == "article_too_long"
    assert summary_training_filter(article, sentence(0, 5), 900, (10, 60), 0.5) == "summary_length_out_of_range"


# ---------------------------------------------------------------------------
# instruction data
# ---------------------------------------------------------------------------
def _instruction(**overrides):
    record = {
        "instruction": "پاکستان کے دارالحکومت کے بارے میں بتائیں",
        "input": "",
        "output": "اسلام آباد پاکستان کا دارالحکومت ہے",
        "category": "general_qa",
    }
    record.update(overrides)
    return record


ARGS = dict(min_output_arabic_ratio=0.6, min_instruction_arabic_ratio=0.5, output_words=(3, 600),
            excluded_categories=["translation", "ترجمہ"])


def test_instruction_filter_accepts_urdu_item():
    assert instruction_filter(_instruction(), **ARGS) is None


def test_instruction_filter_removes_translation_by_category_and_keyword():
    assert instruction_filter(_instruction(category="Translation"), **ARGS) == "excluded_category"
    keyword = _instruction(instruction="اس جملے کا انگریزی میں ترجمہ کریں")
    assert instruction_filter(keyword, **ARGS) == "translation_or_english_request"
    english = _instruction(instruction="Translate into English", input="میں گھر جا رہا ہوں")
    assert instruction_filter(english, **ARGS) == "translation_or_english_request"


def test_instruction_filter_script_and_length_checks():
    assert instruction_filter(_instruction(output="The capital is Islamabad"), **ARGS) == "output_not_urdu_script"
    assert instruction_filter(_instruction(instruction="Tell me about the capital"), **ARGS) == "instruction_not_urdu_script"
    assert instruction_filter(_instruction(output="جی ہاں"), **ARGS) == "output_length_out_of_range"
    assert instruction_filter(_instruction(output=""), **ARGS) == "empty_field"


def test_arabic_letter_ratio():
    assert arabic_letter_ratio("اردو") == 1.0
    assert arabic_letter_ratio("abc") == 0.0
    assert arabic_letter_ratio("اردو ab") == pytest.approx(4 / 6)
    assert arabic_letter_ratio("123") == 0.0


def test_detect_columns_is_case_insensitive_and_reports_missing():
    mapping = detect_columns(["Instruction", "Output", "id"], {"instruction": ["instruction"], "output": ["response", "output"], "category": ["category"]})
    assert mapping == {"instruction": "Instruction", "output": "Output", "category": None}


def test_stratified_sample_proportions_and_determinism():
    records = [{"id": i, "c": "a" if i < 80 else "b"} for i in range(100)]
    sample = stratified_sample(records, 10, lambda r: r["c"], stable_rng(3, "s"))
    assert len(sample) == 10 and len({r["id"] for r in sample}) == 10
    assert sum(r["c"] == "a" for r in sample) == 8
    again = stratified_sample(records, 10, lambda r: r["c"], stable_rng(3, "s"))
    assert [r["id"] for r in sample] == [r["id"] for r in again]
    with pytest.raises(ValueError):
        stratified_sample(records, 101, lambda r: r["c"], stable_rng(3, "s"))


def test_stratified_sample_redistributes_small_strata():
    records = [{"id": i, "c": "a"} for i in range(9)] + [{"id": 100, "c": "b"}]
    sample = stratified_sample(records, 10, lambda r: r["c"], stable_rng(0, "s"))
    assert len(sample) == 10


# ---------------------------------------------------------------------------
# leakage detection
# ---------------------------------------------------------------------------
def test_ngram_index_detects_copied_passage():
    index = NgramIndex(n=13, boilerplate_doc_freq=5)
    index.add("eval-1", sentence(0, 30))
    shared, owner = index.overlap("نیا " + sentence(2, 20) + " آخر")
    assert shared == 20 - 13 + 1
    assert owner == "eval-1"
    assert index.overlap(sentence(0, 12))[0] == 0  # shorter than n


def test_ngram_index_ignores_boilerplate():
    footer = sentence(0, 13)
    index = NgramIndex(n=13, boilerplate_doc_freq=2)
    index.add("eval-1", footer + " اول")
    index.add("eval-2", footer + " دوم")
    index.finalise()  # the boilerplate set is computed here
    assert index.boilerplate_size == 1
    assert index.overlap(footer)[0] == 0


def test_ngram_index_rejects_additions_after_finalise():
    index = NgramIndex(n=13)
    index.finalise()
    with pytest.raises(RuntimeError):
        index.add("x", sentence(0, 20))


def test_exact_keys_and_overlap_field():
    protected = exact_keys(
        [{"url": "https://bbc.com/urdu/1", "text": "یہ  خبر ہے"}], ["url", "text"]
    )
    assert exact_overlap_field({"url": "https://bbc.com/urdu/1", "text": "دوسری"}, protected) == "url"
    assert exact_overlap_field({"url": "https://bbc.com/urdu/2", "text": "یہ خبر ہے"}, protected) == "text"
    assert exact_overlap_field({"url": "https://bbc.com/urdu/2", "text": "دوسری"}, protected) is None


# ---------------------------------------------------------------------------
# data_sources pure helper
# ---------------------------------------------------------------------------
def test_pick_split_files_with_fallback_and_error():
    files = ["urdu/train-00000.parquet", "urdu/val-00000.parquet", "urdu/test-00000.parquet", "english/train.parquet"]
    assert pick_split_files(files, "urdu", "train") == ["urdu/train-00000.parquet"]
    assert pick_split_files(files, "urdu", "validation") == ["urdu/val-00000.parquet"]
    with pytest.raises(FileNotFoundError):
        pick_split_files(files, "hindi", "train")


# ---------------------------------------------------------------------------
# data_v2 additions
# ---------------------------------------------------------------------------
from urdu_assistant.data_prep import balanced_sample, strip_english_scaffold  # noqa: E402


def test_group_qa_rows_resolves_translation_variants():
    canonical = "لاہور پاکستان کا ایک بڑا شہر ہے"
    variant = "لاہور پاکستان کا بڑا شہر ہے"
    rows = [
        _row("q1", "لاہور", 0, context=canonical),
        _row("q1", "بڑا شہر", 0, context=variant),       # occurs in canonical too -> kept
        _row("q1", "شہر ہے", 0, context=variant, question="کون سا شہر؟"),
        _row("q1", "کراچی", None, context=variant),       # not in canonical -> skipped
    ]
    dropped, counts_v1 = group_qa_rows(rows, "validation", resolve_variants=False)
    assert dropped == [] and counts_v1["dropped_conflicting_rows"] == 1
    records, counts = group_qa_rows(rows, "validation", resolve_variants=True)
    assert len(records) == 1
    record = records[0]
    assert record["context"] == canonical and record["question"] == "شہر کون سا ہے؟"
    assert record["answers"] == ["لاہور", "بڑا شہر", "شہر ہے"]
    assert all(canonical[s : s + len(a)] == a for a, s in zip(record["answers"], record["answer_starts"]))
    assert counts["variant_rows_context"] == 3
    assert counts["variant_rows_question"] == 1
    assert counts["variant_answer_not_in_canonical_context"] == 1


def test_group_qa_rows_label_disagreement_is_always_dropped():
    rows = [_row("q1", "لاہور", 0), _row("q1", impossible=True)]
    records, counts = group_qa_rows(rows, "validation", resolve_variants=True)
    assert records == [] and counts["variant_rows_label"] == 1


def test_balanced_sample_equal_shares_and_redistribution():
    records = [{"id": i, "c": "a"} for i in range(50)] + [{"id": 100 + i, "c": "b"} for i in range(50)]
    records += [{"id": 200 + i, "c": "c"} for i in range(3)]
    sample = balanced_sample(records, 30, lambda r: r["c"], stable_rng(1, "b"))
    counts = {k: sum(r["c"] == k for r in sample) for k in "abc"}
    assert len(sample) == 30 and counts["c"] == 3
    assert abs(counts["a"] - counts["b"]) <= 1 and counts["a"] + counts["b"] == 27
    again = balanced_sample(records, 30, lambda r: r["c"], stable_rng(1, "b"))
    assert [r["id"] for r in sample] == [r["id"] for r in again]
    with pytest.raises(ValueError):
        balanced_sample(records, 104, lambda r: r["c"], stable_rng(1, "b"))


def test_balanced_sample_can_take_everything():
    records = [{"id": i, "c": "a" if i < 7 else "b"} for i in range(10)]
    assert len(balanced_sample(records, 10, lambda r: r["c"], stable_rng(0, "b"))) == 10


def test_strip_english_scaffold():
    text, changed = strip_english_scaffold("Reasoning: علی کا وزن 60 ہے Answer: 70 کلوگرام")
    assert changed and text == "علی کا وزن 60 ہے\n70 کلوگرام"
    text, changed = strip_english_scaffold("final answer : جواب یہ ہے")
    assert changed and text == "جواب یہ ہے"
    text, changed = strip_english_scaffold("یہ بیان 'طب' کے زمرے میں آتا ہے")
    assert not changed and text == "یہ بیان 'طب' کے زمرے میں آتا ہے"
