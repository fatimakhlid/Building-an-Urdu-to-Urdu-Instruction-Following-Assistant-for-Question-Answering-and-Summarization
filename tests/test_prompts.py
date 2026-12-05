"""Tests for urdu_assistant.prompts (written by the assistant, NOT executed by it).

A tiny whitespace "tokenizer" stands in for real Hugging Face tokenizers, so no
model is downloaded and no GPU is needed.
"""

import pytest

from urdu_assistant.data_prep import stable_rng
from urdu_assistant.metrics import NO_ANSWER_URDU
from urdu_assistant.prompts import (
    ALPACA_HEADER,
    build_messages,
    cut_at_stop_strings,
    plan_prompt,
    prompt_style,
    render,
    select_qa_exemplars,
    select_summary_exemplars,
    stop_token_ids,
    target_text,
    truncate_source,
    user_text,
)

PROMPTS = {
    "qa": {"system": "نظام", "user": "متن:\n{context}\n\nسوال: {question}\nجواب:"},
    "summarization": {"system": "خلاصہ", "user": "خبر:\n{text}\n\nخلاصہ لکھیں۔"},
    "instruction": {"system": "معاون", "user": "{instruction}"},
}


class FakeTokenizer:
    """Whitespace tokenizer with a minimal chat template."""

    def __init__(self, chat=True):
        self.vocab = {"<bos>": 0, "<eos>": 1, "<|eot_id|>": 2}
        self.chat_template = "fake" if chat else None
        self.eos_token_id = 1

    def _id(self, word):
        return self.vocab.setdefault(word, len(self.vocab))

    def __call__(self, text, add_special_tokens=True):
        ids = [self._id(w) for w in text.split()]
        return {"input_ids": ([0] if add_special_tokens else []) + ids}

    def decode(self, ids, skip_special_tokens=True):
        inverse = {v: k for k, v in self.vocab.items()}
        return " ".join(inverse[i] for i in ids if not (skip_special_tokens and i in (0, 1, 2)))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        body = " ".join(f"<{m['role']}> {m['content']}" for m in messages)
        return "<bos> " + body + (" <assistant>" if add_generation_prompt else "")

    def get_vocab(self):
        return dict(self.vocab)


def qa_row(i, impossible=False, words=10, answer="جواب"):
    context = " ".join(f"لفظ{i}x{k}" for k in range(words)) + f" {answer}"
    return {"id": f"q{i}", "context": context, "question": "کیا؟", "is_impossible": impossible,
            "answers": [] if impossible else [answer]}


def test_user_text_and_targets():
    row = qa_row(1)
    assert "سوال: کیا؟" in user_text("qa", PROMPTS["qa"]["user"], row)
    assert user_text("qa", PROMPTS["qa"]["user"], row, source="نیا").startswith("متن:\nنیا")
    assert target_text("qa", row) == "جواب"
    assert target_text("qa", qa_row(2, impossible=True)) == NO_ANSWER_URDU
    assert target_text("summarization", {"summary": "خ"}) == "خ"


def test_build_messages_structure_with_exemplars():
    shots = [qa_row(1), qa_row(2, impossible=True)]
    messages = build_messages("qa", PROMPTS, qa_row(3), shots)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[2]["content"] == "جواب" and messages[4]["content"] == NO_ANSWER_URDU
    assert "لفظ3x0" in messages[-1]["content"]


def test_truncate_source_cuts_from_the_end():
    tok = FakeTokenizer()
    text, kept, total = truncate_source(tok, "a b c d e", 3)
    assert (text, kept, total) == ("a b c", 3, 5)
    assert truncate_source(tok, "a b", 3) == ("a b", 2, 2)
    with pytest.raises(ValueError):
        truncate_source(tok, "a b", 0)


def test_plan_prompt_respects_budget_and_marks_truncation():
    tok = FakeTokenizer()
    row = qa_row(1, words=200)
    plan = plan_prompt("qa", row, PROMPTS, tok, "chat", input_budget=60)
    assert plan["input_truncated"] and plan["n_input_tokens"] <= 60
    short = plan_prompt("qa", qa_row(2, words=5), PROMPTS, tok, "chat", input_budget=60)
    assert not short["input_truncated"] and short["source_tokens_kept"] == short["source_tokens_total"]


def test_few_shot_truncates_target_exactly_like_zero_shot():
    tok = FakeTokenizer()
    row = qa_row(1, words=200)
    shots = [qa_row(7), qa_row(8, impossible=True)]
    zero = plan_prompt("qa", row, PROMPTS, tok, "chat", 60)
    few = plan_prompt("qa", row, PROMPTS, tok, "chat", 60, exemplars=shots)
    assert zero["source_tokens_kept"] == few["source_tokens_kept"]
    assert few["n_input_tokens"] > zero["n_input_tokens"]


def test_plain_style_when_no_chat_template():
    tok = FakeTokenizer(chat=False)
    assert prompt_style(tok) == "plain" and prompt_style(FakeTokenizer()) == "chat"
    text = render(tok, build_messages("instruction", PROMPTS, {"instruction": "لکھیں"}), "plain")
    assert text.startswith("Instruction:\nمعاون") and text.endswith("Response:\n")
    plan = plan_prompt("instruction", {"instruction": "لکھیں"}, PROMPTS, tok, "plain", 50)
    assert plan["prompt_ids"][0] == 0  # plain prompts get the BOS token from the tokenizer


def test_chat_prompt_has_single_bos():
    tok = FakeTokenizer()
    plan = plan_prompt("instruction", {"instruction": "لکھیں"}, PROMPTS, tok, "chat", 50)
    assert plan["prompt_ids"].count(0) == 1


def test_qa_exemplars_balanced_short_distinct_and_deterministic():
    rows = [qa_row(i, impossible=i % 3 == 0, words=5 if i % 2 else 300) for i in range(60)]
    cfg = {"answerable": 2, "unanswerable": 2, "max_context_words": 120, "max_answer_words": 5}
    shots = select_qa_exemplars(rows, cfg, stable_rng(1, "fs"))
    assert [r["is_impossible"] for r in shots] == [False, True, False, True]
    assert all(len(r["context"].split()) <= 120 for r in shots)
    assert len({r["context"] for r in shots}) == 4
    again = select_qa_exemplars(list(reversed(rows)), cfg, stable_rng(1, "fs"))
    assert [r["id"] for r in shots] == [r["id"] for r in again]


def test_qa_exemplars_raise_when_impossible():
    rows = [qa_row(i, words=300) for i in range(5)]
    cfg = {"answerable": 1, "unanswerable": 1, "max_context_words": 120, "max_answer_words": 5}
    with pytest.raises(ValueError):
        select_qa_exemplars(rows, cfg, stable_rng(1, "fs"))


def test_summary_exemplars_length_window():
    rows = [{"id": f"s{i}", "text": " ".join(["خ"] * (100 + 20 * i)), "summary": " ".join(["ص"] * 30)} for i in range(15)]
    cfg = {"examples": 1, "article_words": [150, 300], "summary_words": [20, 40]}
    (shot,) = select_summary_exemplars(rows, cfg, stable_rng(2, "fs"))
    assert 150 <= len(shot["text"].split()) <= 300


def test_stop_token_ids_union():
    tok = FakeTokenizer()
    assert stop_token_ids(tok, [1, 5]) == [1, 2, 5]
    assert stop_token_ids(tok, None) == [1, 2]


def test_alpaca_style_matches_alif_training_template():
    tok = FakeTokenizer(chat=False)
    messages = build_messages("instruction", PROMPTS, {"instruction": "لکھیں"})
    text = render(tok, messages, "alpaca")
    assert text == f"{ALPACA_HEADER}\n\n### Instruction:\nمعاون\n\n### Input:\nلکھیں\n\n### Response:\n"
    assert prompt_style(tok, "alpaca") == "alpaca" and prompt_style(FakeTokenizer(), "alpaca") == "alpaca"
    with pytest.raises(ValueError):
        prompt_style(tok, "unknown")


def test_alpaca_few_shot_and_bos():
    tok = FakeTokenizer(chat=False)
    shots = [qa_row(1), qa_row(2, impossible=True)]
    text = render(tok, build_messages("qa", PROMPTS, qa_row(3), shots), "alpaca")
    assert text.count("### Input:") == 3 and text.count("### Response:") == 3 and text.endswith("### Response:\n")
    plan = plan_prompt("qa", qa_row(3), PROMPTS, tok, "alpaca", 200)
    assert plan["prompt_ids"].count(0) == 1 and plan["prompt_ids"][0] == 0


def test_instruction_input_field_is_appended_when_present():
    template = PROMPTS["instruction"]["user"]
    assert user_text("instruction", template, {"instruction": "ا", "input": ""}) == "ا"
    assert user_text("instruction", template, {"instruction": "ا", "input": "ب"}) == "ا\n\nب"


def test_cut_at_stop_strings_earliest():
    assert cut_at_stop_strings("جواب\n### Input:\nx ### Response:", ["### Response:", "### Input:"]) == ("جواب\n", True)
    assert cut_at_stop_strings("جواب", ["### Input:"]) == ("جواب", False)
    assert cut_at_stop_strings("a<|eot_id|>b", ["<|eot_id|>", ""]) == ("a", True)
