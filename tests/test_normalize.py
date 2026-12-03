"""Tests for urdu_assistant.normalize (written by the assistant, NOT executed by it)."""

import pytest

from urdu_assistant.normalize import (
    UrduWordTokenizer,
    comparison_key,
    normalize,
    normalize_v2,
    tokenize,
    tokenize_v1,
    tokenize_v2,
    urdu_punctuation,
)

NO_ANSWER = "متن میں اس سوال کا جواب موجود نہیں ہے۔"
NO_ANSWER_TOKENS = ["متن", "میں", "اس", "سوال", "کا", "جواب", "موجود", "نہیں", "ہے"]


# ---------------------------------------------------------------- v1 (historical)
def test_v1_tokenizes_no_answer_sentence():
    assert tokenize_v1(NO_ANSWER) == NO_ANSWER_TOKENS


def test_v1_maps_only_arabic_yeh_and_kaf():
    assert tokenize_v1("كتاب") == tokenize_v1("کتاب")
    assert tokenize_v1("علي") == tokenize_v1("علی")


def test_v1_keeps_the_arabic_heh_bug():
    # Documents the historical behaviour found in prototype/pilot_report.json.
    assert tokenize_v1("نهیں") != tokenize_v1("نہیں")


def test_v1_does_not_fold_urdu_digits():
    assert tokenize_v1("۳۰") != tokenize_v1("30")


def test_v1_splits_word_at_unhandled_combining_mark():
    # U+0658 (noon ghunna mark) is a combining mark not removed by v1 and not
    # matched by \w, so v1 breaks the word in two. Documents audit item B5.
    assert tokenize_v1("می٘ں") == ["می", "ں"]


# ---------------------------------------------------------------- v2 (corrected)
def test_v2_tokenizes_no_answer_sentence_like_v1():
    assert tokenize_v2(NO_ANSWER) == NO_ANSWER_TOKENS


@pytest.mark.parametrize(
    "variant, standard",
    [
        ("نهیں", "نہیں"),  # Arabic heh -> heh goal
        ("كتاب", "کتاب"),  # Arabic kaf
        ("علي", "علی"),  # Arabic yeh
        ("موسى", "موسی"),  # alef maksura
        ("گیٔے", "گئے"),  # yeh + combining hamza -> ئ
        ("جاۓ", "جائے"),  # yeh barree with hamza -> ئے
        ("نقطۂ", "نقطہ"),  # izafat hamza on heh goal folded
        ("أحمد", "احمد"),  # alef with hamza above
        ("اُردُو", "اردو"),  # harakat removed
        ("می٘ں", "میں"),  # Urdu combining mark removed, word kept whole
        ("کر‌دی", "کردی"),  # ZWNJ removed
        ("‏اردو", "اردو"),  # RLM removed
        ("ﻻ", "لا"),  # presentation-form ligature via NFKC
    ],
)
def test_v2_folds_variants(variant, standard):
    assert tokenize_v2(variant) == tokenize_v2(standard)


@pytest.mark.parametrize("digits", ["۳۰", "٣٠", "30"])
def test_v2_folds_digits_to_ascii(digits):
    assert tokenize_v2(digits) == ["30"]


@pytest.mark.parametrize(
    "first, second",
    [
        ("بھائی", "بہائی"),  # do-chashmi he must stay distinct from heh goal
        ("آپ", "اپ"),  # alef madda is a distinct letter
        ("ہے", "ہی"),  # yeh barree vs choti yeh
    ],
)
def test_v2_keeps_distinct_urdu_letters(first, second):
    assert tokenize_v2(first) != tokenize_v2(second)


def test_v2_splits_digits_from_letters():
    assert tokenize_v2("17ویں") == ["17", "ویں"]
    assert tokenize_v2("17ویں") == tokenize_v2("17 ویں")
    assert tokenize_v1("17ویں") == ["17ویں"]  # historical behaviour differs


def test_punctuation_and_latin_handling():
    assert tokenize_v2("۔،؟!؛") == []
    assert tokenize_v2("Hello World") == ["hello", "world"]
    assert tokenize_v2("1.32 ملین") == ["1", "32", "ملین"]


def test_empty_and_none_inputs():
    assert tokenize_v2(None) == []
    assert tokenize_v2("") == []
    assert tokenize_v1(None) == []


@pytest.mark.parametrize("text", [NO_ANSWER, "نهیں ۳۰ گیٔے نقطۂ", "Mixed اردو text ١٢"])
def test_v2_is_idempotent(text):
    assert normalize_v2(normalize_v2(text)) == normalize_v2(text)


def test_protocol_dispatch_and_errors():
    assert tokenize("نهیں", "v1") != tokenize("نهیں", "v2")
    with pytest.raises(ValueError):
        normalize("x", "v3")
    with pytest.raises(ValueError):
        tokenize("x", "v3")
    with pytest.raises(ValueError):
        UrduWordTokenizer("v3")


def test_rouge_adapter_and_comparison_key():
    assert UrduWordTokenizer("v2").tokenize("نهیں") == ["نہیں"]
    assert comparison_key("  کتاب   ۔ ") == comparison_key("كتاب")


def test_urdu_punctuation_mapping():
    assert urdu_punctuation("آپ کیسے ہیں?") == "آپ کیسے ہیں؟"
    assert urdu_punctuation("1.32 ملین.") == "1.32 ملین۔"
    assert urdu_punctuation("ایک, دو") == "ایک، دو"
