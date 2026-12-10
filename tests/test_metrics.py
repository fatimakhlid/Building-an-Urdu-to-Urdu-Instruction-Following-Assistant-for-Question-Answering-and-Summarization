"""Tests for urdu_assistant.metrics (written by the assistant, NOT executed by it).

The lenient-abstention cases are real output patterns copied from
results/{alif,llama}/qa_predictions.jsonl.
"""

import pytest

from urdu_assistant.metrics import (
    ANSWER_EXISTS_URDU,
    NO_ANSWER_URDU,
    NO_ANSWER_VARIANT_URDU,
    QAConfig,
    aggregate_qa,
    aggregate_summaries,
    aggregate_transliteration,
    edit_distance,
    extract_answer_lenient,
    is_arabic_script_only,
    make_rouge_scorer,
    mean_percent,
    output_diagnostics,
    score_qa_item,
    score_summary_item,
    token_f1,
    transliteration_item,
)

STRICT_V1 = QAConfig(protocol="v1", abstention="strict")
STRICT_V2 = QAConfig(protocol="v2", abstention="strict")
LENIENT_V2 = QAConfig(protocol="v2", abstention="lenient")
VARIANT_V2 = QAConfig(protocol="v2", abstention="variant")


# ---------------------------------------------------------------- token F1 / EM
def test_token_f1_basic_cases():
    assert token_f1(["a", "b"], ["a", "b"]) == 1.0
    assert token_f1(["a"], ["b"]) == 0.0
    assert token_f1(["a", "b"], ["a"]) == pytest.approx(2 * 1 / 3)
    assert token_f1([], []) == 1.0
    assert token_f1(["a"], []) == 0.0


def test_answerable_scoring_matches_historical_rule():
    result = score_qa_item("جرمن سلطنت نے یوکرائن پر فتح حاصل کی۔", "جرمن سلطنت", False, STRICT_V1)
    assert result["exact_match"] == 0.0
    # 8 predicted tokens (جرمن سلطنت نے یوکرائن پر فتح حاصل کی), 2 gold tokens, 2 shared.
    assert result["token_f1"] == pytest.approx(2 * 2 / (2 + 8))
    exact = score_qa_item("جرمن سلطنت۔", "جرمن سلطنت", False, STRICT_V1)
    assert exact["exact_match"] == 1.0 and exact["token_f1"] == 1.0


def test_answerable_item_with_abstention_scores_zero():
    result = score_qa_item(NO_ANSWER_URDU, "ملک", False, STRICT_V2)
    assert result["abstained"] and result["exact_match"] == 0.0 and result["token_f1"] == 0.0


def test_unanswerable_item_requires_abstention():
    assert score_qa_item(NO_ANSWER_URDU, "", True, STRICT_V2)["exact_match"] == 1.0
    assert score_qa_item("1.32 ملین", "", True, STRICT_V2)["exact_match"] == 0.0


def test_empty_answerable_reference_raises():
    with pytest.raises(ValueError):
        score_qa_item("کچھ", "   ", False, STRICT_V2)


@pytest.mark.parametrize(
    "prediction",
    [
        "متن میں اس سوال کا جواب موجود نہیں ہے۔",
        "متن میں اس سوال کا جواب موجود نہیں ہے.",  # ASCII period (seen in Qwen output)
        "  متن میں اس سوال کا جواب موجود نہیں ہے  ",
    ],
)
def test_strict_abstention_ignores_punctuation_and_spaces(prediction):
    for config in (STRICT_V1, STRICT_V2):
        assert score_qa_item(prediction, "", True, config)["abstained"]


# ---------------------------------------------------------------- lenient rules
def test_lenient_accepts_leading_nahin():
    prediction = "نہیں، متن میں اس سوال کا جواب موجود نہیں ہے۔"  # Alif, item 5acfc62a...
    assert not score_qa_item(prediction, "", True, STRICT_V2)["abstained"]
    assert score_qa_item(prediction, "", True, LENIENT_V2)["abstained"]


def test_lenient_cuts_english_continuation_block():
    prediction = "متن میں اس سوال کا جواب موجود نہیں ہے۔\n\nAnswer:\nمتن میں اس سوال کا جواب موجود نہیں"
    assert not score_qa_item(prediction, "", True, STRICT_V2)["abstained"]
    assert score_qa_item(prediction, "", True, LENIENT_V2)["abstained"]


def test_lenient_cuts_reasoning_block_for_answers():
    prediction = "ساؤتھمپٹن کنسرٹ آرکسٹرا\n\nReasoning:\nساؤتھمپٹن کنسرٹ آرکسٹرا گلڈ ہال میں"
    assert extract_answer_lenient(prediction) == "ساؤتھمپٹن کنسرٹ آرکسٹرا"


def test_lenient_strips_answer_exists_prefix_same_line():
    prediction = "متن میں اس سوال کا جواب موجود ہے۔ 1500-2000 کیلوری۔"  # Llama, item 5acd299b...
    assert extract_answer_lenient(prediction) == "1500-2000 کیلوری۔"


def test_lenient_strips_answer_exists_prefix_and_label_next_line():
    prediction = "متن میں اس سوال کا جواب موجود ہے۔\n\nمتن سے مختصر جواب: گھر، جہاز"  # Llama, item 56fb824d...
    assert extract_answer_lenient(prediction) == "گھر، جہاز"
    result = score_qa_item(prediction, "گھر", False, LENIENT_V2)
    assert result["token_f1"] == pytest.approx(2 * 1 / 3)
    assert score_qa_item(prediction, "گھر", False, STRICT_V2)["token_f1"] < result["token_f1"]


def test_lenient_keeps_answer_exists_sentence_when_nothing_follows():
    assert extract_answer_lenient(ANSWER_EXISTS_URDU) == ANSWER_EXISTS_URDU
    assert not score_qa_item(ANSWER_EXISTS_URDU, "", True, LENIENT_V2)["abstained"]


def test_lenient_never_strips_the_negated_sentence():
    assert extract_answer_lenient(NO_ANSWER_URDU) == NO_ANSWER_URDU


def test_lenient_does_not_turn_long_answers_into_abstentions():
    prediction = NO_ANSWER_URDU + " لیکن ورجل نے اکثر دیہی زندگی کے بارے میں لکھا"
    assert not score_qa_item(prediction, "", True, LENIENT_V2)["abstained"]


def test_invalid_abstention_mode():
    with pytest.raises(ValueError):
        QAConfig(abstention="fuzzy")


# ---------------------------------------------------------------- post-hoc abstention variant
def test_variant_sentence_is_the_no_answer_sentence_without_final_copula():
    assert NO_ANSWER_VARIANT_URDU.rstrip("۔").split() == NO_ANSWER_URDU.rstrip("۔").split()[:-1]


def test_variant_mode_accepts_the_variant_on_unanswerable_items():
    for prediction in (NO_ANSWER_VARIANT_URDU, "متن میں اس سوال کا جواب موجود نہیں", NO_ANSWER_URDU):
        item = score_qa_item(prediction, "", True, VARIANT_V2)
        assert item["abstained"] and item["exact_match"] == item["token_f1"] == 1.0


def test_strict_and_lenient_still_reject_the_variant():
    # The primary (strict) metric and the pre-registered lenient metric are unchanged.
    assert not score_qa_item(NO_ANSWER_VARIANT_URDU, "", True, STRICT_V2)["abstained"]
    assert not score_qa_item(NO_ANSWER_VARIANT_URDU, "", True, LENIENT_V2)["abstained"]


def test_variant_on_answerable_item_is_a_false_abstention():
    item = score_qa_item(NO_ANSWER_VARIANT_URDU, "کراچی", False, VARIANT_V2)
    assert item["abstained"] and item["token_f1"] == 0.0 and not item["answered"]


def test_variant_mode_matches_the_whole_prediction_only():
    # No lenient extraction: extra words, other negations or padding are not abstentions.
    for prediction in ("نہیں، " + NO_ANSWER_VARIANT_URDU, NO_ANSWER_VARIANT_URDU + " لاہور", "جواب موجود نہیں۔"):
        assert not score_qa_item(prediction, "", True, VARIANT_V2)["abstained"]


def test_variant_mode_equals_strict_for_ordinary_answers():
    for prediction, reference in (("لاہور", "لاہور"), ("شہر لاہور", "لاہور"), ("", "کراچی")):
        assert score_qa_item(prediction, reference, False, VARIANT_V2) == score_qa_item(prediction, reference, False, STRICT_V2)


# ---------------------------------------------------------------- aggregation
def test_aggregate_qa_schema_and_counts():
    rows = [
        {"is_impossible": False},
        {"is_impossible": False},
        {"is_impossible": True},
        {"is_impossible": True},
    ]
    scores = [
        score_qa_item("جرمن سلطنت", "جرمن سلطنت", False, STRICT_V2),
        score_qa_item(NO_ANSWER_URDU, "ملک", False, STRICT_V2),
        score_qa_item(NO_ANSWER_URDU, "", True, STRICT_V2),
        score_qa_item("جنوب کی طرف", "", True, STRICT_V2),
    ]
    result = aggregate_qa(rows, scores)
    assert result["n"] == 4
    assert result["exact_match"] == 50.0
    assert result["answerable"] == {"n": 2, "exact_match": 50.0, "token_f1": 50.0}
    assert result["unanswerable"] == {"n": 2, "exact_match": 50.0, "token_f1": 50.0}
    assert result["false_abstentions"] == 1
    assert result["answers_on_unanswerable"] == 1
    assert result["always_abstain_em_and_f1"] == 50.0
    assert result["has_ans_f1"] == 50.0 and result["no_ans_accuracy"] == 50.0


def test_mean_percent_rounding_and_empty():
    assert mean_percent([1, 0, 0]) == 33.33
    assert mean_percent([]) is None


# ---------------------------------------------------------------- ROUGE
def test_rouge_with_urdu_tokenizer():
    scorer = make_rouge_scorer("v2")
    same = score_summary_item(scorer, "ایران نے یورینیم کی افزودگی شروع کی", "ایران نے یورینیم کی افزودگی شروع کی")
    assert same == {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}
    disjoint = score_summary_item(scorer, "کراچی", "لاہور")
    assert disjoint["rouge1"] == 0.0
    assert aggregate_summaries([same, disjoint]) == {"n": 2, "rouge1_f1": 50.0, "rouge2_f1": 50.0, "rougeL_f1": 50.0}


def test_default_rouge_tokenizer_is_unusable_for_urdu():
    # Justifies the custom tokenizer: rouge_score's default tokenizer keeps only
    # [a-z0-9], so two identical Urdu sentences score 0.
    from rouge_score import rouge_scorer

    default = rouge_scorer.RougeScorer(["rouge1"])
    text = "ایران نے یورینیم کی افزودگی شروع کی"
    assert default.score(text, text)["rouge1"].fmeasure == 0.0


def test_rouge_v2_matches_heh_variant_but_v1_does_not():
    v1, v2 = make_rouge_scorer("v1"), make_rouge_scorer("v2")
    assert score_summary_item(v2, "اس نے یہ بات نهیں کہی", "اس نے یہ بات نہیں کہی")["rouge1"] == 1.0
    assert score_summary_item(v1, "اس نے یہ بات نهیں کہی", "اس نے یہ بات نہیں کہی")["rouge1"] < 1.0


# ---------------------------------------------------------------- CER / WER
def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_transliteration_pilot_heh_case():
    # Pilot "negation" probe: reference vs transliterator output.
    v1 = transliteration_item("اس نے یہ بات نہیں کہی۔", "اس نے یہ بات نهیں کہی.", "v1")
    v2 = transliteration_item("اس نے یہ بات نہیں کہی۔", "اس نے یہ بات نهیں کہی.", "v2")
    assert v1["word_edits"] == 1 and not v1["exact_match"]
    assert v2["word_edits"] == 0 and v2["exact_match"]


def test_space_free_cer_ignores_word_merging():
    item = transliteration_item("بچے چھت پر کھڑے تھے", "بچے چھت پر کھڑےتھے", "v2")
    assert item["character_edits"] == 1  # one deleted space
    assert item["character_edits_nospace"] == 0


def test_aggregate_transliteration_is_corpus_level():
    items = [
        {"exact_match": True, "character_edits": 0, "reference_characters": 10, "character_edits_nospace": 0,
         "reference_characters_nospace": 8, "word_edits": 0, "reference_words": 3},
        {"exact_match": False, "character_edits": 3, "reference_characters": 20, "character_edits_nospace": 2,
         "reference_characters_nospace": 16, "word_edits": 1, "reference_words": 5},
    ]
    result = aggregate_transliteration(items)
    assert result["n"] == 2
    assert result["exact_match_pct"] == 50.0
    assert result["cer_pct"] == pytest.approx(100 * 3 / 30)
    assert result["cer_nospace_pct"] == pytest.approx(100 * 2 / 24)
    assert result["wer_pct"] == pytest.approx(100 * 1 / 8)


# ---------------------------------------------------------------- diagnostics
def test_arabic_script_detection():
    assert is_arabic_script_only("جرمن سلطنت 1918")
    assert not is_arabic_script_only("Answer: جرمن")
    assert not is_arabic_script_only("123")


def test_output_diagnostics_counts():
    rows = [
        {"prediction": "جواب", "generation_settings": {"input_truncated": False, "stop_reason": "eos", "oom_retry": False}},
        {"prediction": " ", "generation_settings": {"input_truncated": True, "stop_reason": "max_new_tokens", "oom_retry": True}},
    ]
    assert output_diagnostics(rows) == {
        "input_truncated": 1,
        "max_new_tokens_stop": 1,
        "oom_retries": 1,
        "empty_predictions": 1,
        "arabic_script_only_predictions": 1,
    }


# --- multi-reference QA scoring (Phase 2: UQA dev has several gold answers) ---
def test_multi_reference_takes_maximum():
    result = score_qa_item("لاہور", "کراچی", False, STRICT_V2, references=["کراچی", "لاہور"])
    assert result["exact_match"] == 1.0
    assert result["token_f1"] == 1.0


def test_multi_reference_partial_f1_is_best_match():
    result = score_qa_item("لاہور شہر", "x", False, STRICT_V2, references=["کراچی", "لاہور"])
    assert result["exact_match"] == 0.0
    assert result["token_f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)


def test_single_reference_unchanged_without_references():
    a = score_qa_item("لاہور شہر", "لاہور", False, STRICT_V1)
    b = score_qa_item("لاہور شہر", "لاہور", False, STRICT_V1, references=None)
    assert a == b


def test_multi_reference_abstention_on_answerable_scores_zero():
    result = score_qa_item(NO_ANSWER_URDU, "x", False, STRICT_V2, references=["لاہور"])
    assert result["exact_match"] == 0.0 and result["abstained"]
