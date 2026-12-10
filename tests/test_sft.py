"""Tests for urdu_assistant.sft (Phase 4 training examples). Written by the assistant, NOT executed by it.

The key property (plan task 4.1, "mask unit test"): the loss only sees the answer tokens,
and the prompt is byte-identical to the Phase 3 zero-shot evaluation prompt.
"""

from urdu_assistant.metrics import NO_ANSWER_URDU
from urdu_assistant.prompts import plan_prompt
from urdu_assistant.sft import (
    IGNORE_INDEX,
    build_example,
    dev_subset,
    end_of_turn_id,
    mix_and_shuffle,
    pad_batch,
    summarise_examples,
)

PROMPTS = {
    "qa": {"system": "نظام", "user": "متن:\n{context}\n\nسوال: {question}\nجواب:"},
    "summarization": {"system": "خلاصہ", "user": "خبر:\n{text}\n\nخلاصہ لکھیں۔"},
    "instruction": {"system": "معاون", "user": "{instruction}"},
}
BUDGETS = {"qa": {"input": 200, "output": 4}, "summarization": {"input": 60, "output": 5},
           "instruction": {"input": 100, "output": 8}}


class FakeTokenizer:
    """Whitespace tokenizer with a minimal chat template (same as tests/test_prompts.py)."""

    def __init__(self):
        self.vocab = {"<bos>": 0, "<eos>": 1, "<|eot_id|>": 2}
        self.chat_template = "fake"
        self.eos_token_id = 1

    def _id(self, word):
        return self.vocab.setdefault(word, len(self.vocab))

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([0] if add_special_tokens else []) + [self._id(w) for w in text.split()]}

    def decode(self, ids, skip_special_tokens=True):
        inverse = {v: k for k, v in self.vocab.items()}
        return " ".join(inverse[i] for i in ids if not (skip_special_tokens and i in (0, 1, 2)))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        body = " ".join(f"<{m['role']}> {m['content']}" for m in messages)
        return "<bos> " + body + (" <assistant>" if add_generation_prompt else "")

    def get_vocab(self):
        return dict(self.vocab)


def qa(i, impossible=False, answer="لاہور شہر"):
    return {"id": f"q{i}", "context": "یہ ایک متن ہے " * 3, "question": "کہاں؟", "is_impossible": impossible,
            "answers": [] if impossible else [answer], "answer": "" if impossible else answer}


def test_end_of_turn_prefers_eot_token():
    tok = FakeTokenizer()
    assert end_of_turn_id(tok) == 2


def test_prompt_is_identical_to_the_phase3_evaluation_prompt():
    tok = FakeTokenizer()
    row = qa(1)
    example = build_example("qa", row, PROMPTS, tok, "chat", BUDGETS["qa"], 2)
    plan = plan_prompt("qa", row, PROMPTS, tok, "chat", BUDGETS["qa"]["input"])
    assert example["input_ids"][: example["n_prompt_tokens"]] == plan["prompt_ids"]


def test_loss_mask_covers_only_answer_and_end_of_turn():
    tok = FakeTokenizer()
    e = build_example("qa", qa(1), PROMPTS, tok, "chat", BUDGETS["qa"], 2)
    n = e["n_prompt_tokens"]
    assert len(e["input_ids"]) == len(e["labels"])
    assert e["labels"][:n] == [IGNORE_INDEX] * n
    assert e["labels"][n:] == e["input_ids"][n:]
    assert tok.decode(e["labels"][n:-1]) == "لاہور شہر" and e["labels"][-1] == 2


def test_unanswerable_target_is_the_exact_no_answer_sentence():
    tok = FakeTokenizer()
    e = build_example("qa", qa(2, impossible=True), PROMPTS, tok, "chat", {"input": 200, "output": 48}, 2)
    answer = e["labels"][e["n_prompt_tokens"]:]
    assert tok.decode(answer[:-1]) == NO_ANSWER_URDU and answer[-1] == 2


def test_long_answer_is_cut_to_output_budget_without_end_of_turn():
    tok = FakeTokenizer()
    row = {"id": "i", "instruction": "لکھیں", "output": " ".join(["لفظ"] * 20), "category": "generation"}
    e = build_example("instruction", row, PROMPTS, tok, "chat", BUDGETS["instruction"], 2)
    assert e["answer_truncated"] and e["n_answer_tokens"] == 8 and 2 not in e["labels"][e["n_prompt_tokens"]:]


def test_long_source_is_truncated_like_at_evaluation():
    tok = FakeTokenizer()
    row = {"id": "s", "text": " ".join(f"w{i}" for i in range(500)), "summary": "مختصر خلاصہ"}
    e = build_example("summarization", row, PROMPTS, tok, "chat", BUDGETS["summarization"], 2)
    assert e["input_truncated"] and e["n_prompt_tokens"] <= BUDGETS["summarization"]["input"]


def test_mix_is_reproducible_and_complete():
    by_task = {"qa": [{"id": f"q{i}"} for i in range(5)], "summarization": [{"id": f"s{i}"} for i in range(3)]}
    a, b = mix_and_shuffle(by_task, 7), mix_and_shuffle(dict(reversed(list(by_task.items()))), 7)
    assert [e["id"] for e in a] == [e["id"] for e in b]
    assert sorted(e["id"] for e in a) == sorted([f"q{i}" for i in range(5)] + [f"s{i}" for i in range(3)])


def test_dev_subset_balances_qa_and_is_seeded():
    rows = [qa(i, impossible=i % 3 == 0) for i in range(60)]
    chosen = dev_subset(rows, 10, 1)
    assert len(chosen) == 10 and sum(r["is_impossible"] for r in chosen) == 5
    assert [r["id"] for r in chosen] == [r["id"] for r in dev_subset(rows, 10, 1)]
    plain = [{"id": str(i)} for i in range(5)]
    assert len(dev_subset(plain, 10, 1)) == 5


def test_pad_batch_masks_padding():
    batch = [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [5], "labels": [5]}]
    out = pad_batch(batch, 9)
    assert out["input_ids"][1] == [5, 9, 9]
    assert out["labels"][1] == [5, -100, -100]
    assert out["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_summarise_examples_counts():
    tok = FakeTokenizer()
    examples = [build_example("qa", qa(i), PROMPTS, tok, "chat", BUDGETS["qa"], 2) for i in range(3)]
    summary = summarise_examples(examples)
    assert summary["total_examples"] == 3 and summary["by_task"]["qa"]["n"] == 3
    assert summary["total_tokens"] == sum(len(e["input_ids"]) for e in examples)
