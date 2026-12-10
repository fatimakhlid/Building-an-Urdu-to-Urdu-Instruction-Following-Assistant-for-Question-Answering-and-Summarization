"""Tests for urdu_assistant.scoring (written by the assistant, NOT executed by it)."""

import pytest

from urdu_assistant.metrics import NO_ANSWER_URDU, NO_ANSWER_VARIANT_URDU
from urdu_assistant.scoring import (
    align,
    diagnostics,
    label_scores,
    score_instructions,
    score_qa,
    score_summaries,
    select_on_dev,
)

QA_ROWS = [
    {"id": "a", "is_impossible": False, "answers": ["کراچی", "لاہور"], "answer": "کراچی"},
    {"id": "b", "is_impossible": True, "answers": [], "answer": ""},
    {"id": "c", "is_impossible": False, "answer": "اسلام آباد"},  # frozen-style single answer
]


def test_align_orders_and_reports_missing():
    preds = {"b": {"prediction": "x"}, "a": {"prediction": "y"}}
    assert [p["prediction"] for p in align(QA_ROWS[:2], preds)] == ["y", "x"]
    with pytest.raises(ValueError):
        align(QA_ROWS, preds)


def test_score_qa_uses_all_gold_answers_and_strict_abstention():
    preds = [{"prediction": "لاہور"}, {"prediction": NO_ANSWER_URDU}, {"prediction": "اسلام آباد"}]
    result = score_qa(QA_ROWS, preds)
    assert [i["exact_match"] for i in result["items"]] == [1.0, 1.0, 1.0]
    assert result["aggregate"]["token_f1"] == 100.0


def test_score_qa_lenient_accepts_padded_abstention():
    preds = [{"prediction": "x"}, {"prediction": "معذرت، " + NO_ANSWER_URDU}, {"prediction": "y"}]
    strict = score_qa(QA_ROWS, preds, "strict")["items"][1]
    lenient = score_qa(QA_ROWS, preds, "lenient")["items"][1]
    assert strict["exact_match"] == 0.0 and lenient["exact_match"] == 1.0


def test_score_qa_variant_only_changes_variant_items():
    preds = [{"prediction": "لاہور"}, {"prediction": NO_ANSWER_VARIANT_URDU}, {"prediction": "اسلام آباد"}]
    strict = score_qa(QA_ROWS, preds, "strict")
    variant = score_qa(QA_ROWS, preds, "variant")
    assert strict["items"][1]["token_f1"] == 0.0 and variant["items"][1]["token_f1"] == 1.0
    for i in (0, 2):
        assert strict["items"][i] == variant["items"][i]


def test_score_summaries_identity_is_perfect():
    rows = [{"id": "s", "summary": "یہ ایک خبر ہے"}]
    result = score_summaries(rows, [{"prediction": "یہ ایک خبر ہے"}])
    assert result["aggregate"]["rougeL"] == 100.0


def test_score_instructions_by_category_and_optional_chrf():
    rows = [{"id": "1", "category": "qa", "output": "اسلام آباد"}, {"id": "2", "category": "ethics", "output": "نہیں"}]
    preds = [{"prediction": "اسلام آباد"}, {"prediction": "No"}]
    result = score_instructions(rows, preds, chrf=lambda h, r: 1.0 if h == r else 0.0)
    agg = result["aggregate"]
    assert agg["chrf"] == 50.0 and agg["by_category"]["qa"]["rougeL"] == 100.0
    assert agg["mostly_urdu_pct"] == 50.0
    without = score_instructions(rows, preds, chrf=None)
    assert "chrf" not in without["aggregate"]


def test_diagnostics_counts():
    preds = [
        {"prediction": "", "input_truncated": True, "finish_reason": "length", "n_output_tokens": 48},
        {"prediction": "English only", "input_truncated": False, "finish_reason": "stop", "n_output_tokens": 2},
        {"prediction": "اردو", "finish_reason": "stop", "n_output_tokens": 1},
    ]
    d = diagnostics(preds)
    assert (d["input_truncated"], d["hit_output_limit"], d["empty"], d["not_mostly_urdu_script"]) == (1, 1, 1, 1)


def test_select_on_dev_prefers_higher_and_breaks_ties_to_zero_shot():
    chosen = select_on_dev({"m1": {"zero_shot": 0.4, "few_shot": 0.5}, "m2": {"zero_shot": 0.3, "few_shot": 0.3}})
    assert chosen == {"m1": "few_shot", "m2": "zero_shot"}


def test_select_on_dev_defaults_models_without_dev_to_zero_shot():
    chosen = select_on_dev({"qwen": {"zero_shot": 0.2, "few_shot": 0.3}}, ["qwen", "llama8b"])
    assert chosen == {"qwen": "few_shot", "llama8b": "zero_shot"}


def test_label_scores_match_and_exact():
    assert label_scores("خوشی", "خوشی") == {"label_match": 1.0, "label_exact": 1.0}
    assert label_scores("یہ جذبہ خوشی ہے۔", "خوشی") == {"label_match": 1.0, "label_exact": 0.0}
    assert label_scores("خوشی۔", "خوشی")["label_exact"] == 1.0          # punctuation ignored
    assert label_scores("غم", "خوشی") == {"label_match": 0.0, "label_exact": 0.0}
    assert label_scores("ترقیاتی کام", "ترقیاتی کام")["label_exact"] == 1.0
    assert label_scores("کام ترقیاتی", "ترقیاتی کام")["label_match"] == 0.0  # contiguous, in order
    assert label_scores("خوشیاں", "خوشی")["label_match"] == 0.0         # whole words only


def test_score_instructions_label_metric_only_for_label_categories():
    rows = [{"id": "1", "category": "sentiment", "output": "خوشی"},
            {"id": "2", "category": "qa", "output": "خوشی"}]
    preds = [{"prediction": "جواب: خوشی"}, {"prediction": "خوشی"}]
    result = score_instructions(rows, preds, chrf=None, label_categories=["sentiment"])
    agg = result["aggregate"]
    assert agg["n_label"] == 1 and agg["label_match"] == 100.0 and agg["label_exact"] == 0.0
    assert "label_match" not in result["items"][1]
    assert "label_match" not in agg["by_category"]["qa"]
