"""Tests for urdu_assistant.baselines (written by the assistant, NOT executed by it)."""

import pytest

from urdu_assistant.baselines import always_abstain, lead_k, lead_predictions, split_sentences
from urdu_assistant.metrics import NO_ANSWER_URDU

TEXT = (
    "مختصر سرخی\n\n"
    "پہلا جملہ یہاں ختم ہوتا ہے۔ کھیل نے 1.32 ملین کاپیاں فروخت کیں۔ "
    "کیا تیسرا جملہ سوال ہے؟ چوتھا جملہ بھی موجود ہے۔"
)


def test_split_sentences_rules():
    sentences = split_sentences(TEXT)
    assert sentences[0] == "پہلا جملہ یہاں ختم ہوتا ہے۔"  # short headline dropped (< 4 words)
    assert sentences[1] == "کھیل نے 1.32 ملین کاپیاں فروخت کیں۔"  # decimal kept intact
    assert sentences[2] == "کیا تیسرا جملہ سوال ہے؟"
    assert len(sentences) == 4


def test_min_words_parameter():
    assert "مختصر سرخی" in split_sentences(TEXT, min_words=1)


def test_lead_k():
    assert lead_k(TEXT, 1) == "پہلا جملہ یہاں ختم ہوتا ہے۔"
    assert lead_k(TEXT, 2) == "پہلا جملہ یہاں ختم ہوتا ہے۔ کھیل نے 1.32 ملین کاپیاں فروخت کیں۔"
    with pytest.raises(ValueError):
        lead_k(TEXT, 0)


def test_lead_k_fallback_without_full_sentences():
    assert lead_k("صرف دو", 1) == "صرف دو"


def test_ascii_period_ends_sentence_but_not_decimal():
    assert split_sentences("یہ پہلا انگریزی طرز کا جملہ. یہ دوسرا جملہ 2.5 فیصد ہے.") == [
        "یہ پہلا انگریزی طرز کا جملہ.",
        "یہ دوسرا جملہ 2.5 فیصد ہے.",
    ]


def test_always_abstain_and_lead_predictions():
    rows = [{"text": TEXT}, {"text": TEXT}]
    assert always_abstain(rows) == [NO_ANSWER_URDU, NO_ANSWER_URDU]
    assert lead_predictions(rows, 1) == [lead_k(TEXT, 1)] * 2
