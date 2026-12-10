"""Supervised fine-tuning examples for Phase 4 (pure functions, testable with a fake tokenizer).

Each example is the Phase 3 zero-shot prompt (``prompts.plan_prompt``: same system
message, chat template, date string and source truncation) followed by the reference
answer and the end-of-turn token. Only the answer tokens carry a loss; prompt tokens
get the label -100 (ignored by the cross-entropy loss).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

from .prompts import plan_prompt, target_text

IGNORE_INDEX = -100
END_OF_TURN_TOKENS = ("<|eot_id|>", "<|im_end|>")


def end_of_turn_id(tokenizer) -> int:
    """The token that closes an assistant turn in the chat template (Llama-3: <|eot_id|>)."""
    vocab = tokenizer.get_vocab()
    for token in END_OF_TURN_TOKENS:
        if token in vocab:
            return vocab[token]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no end-of-turn or EOS token.")
    return tokenizer.eos_token_id


def build_example(
    task: str,
    row: Dict,
    prompts: Dict,
    tokenizer,
    style: str,
    budget: Dict,
    eot_id: int,
    date_string: Optional[str] = None,
) -> Dict:
    """``{"input_ids", "labels", ...}`` for one training row.

    The answer is cut to the task's OUTPUT budget (the model never learns to write
    longer than it may at evaluation time); the end-of-turn token is only added when
    the answer was not cut, so the model is never taught to stop mid-answer.
    """
    plan = plan_prompt(task, row, prompts, tokenizer, style, budget["input"], (), date_string)
    answer = list(tokenizer(target_text(task, row), add_special_tokens=False)["input_ids"])
    cut = len(answer) > budget["output"]
    answer = answer[: budget["output"]] if cut else answer + [eot_id]
    prompt_ids = plan["prompt_ids"]
    return {
        "id": row["id"],
        "task": task,
        "input_ids": prompt_ids + answer,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer,
        "n_prompt_tokens": len(prompt_ids),
        "n_answer_tokens": len(answer),
        "answer_truncated": cut,
        "input_truncated": plan["input_truncated"],
    }


def mix_and_shuffle(examples_by_task: Dict[str, Sequence[Dict]], seed: int) -> List[Dict]:
    """One multitask list, shuffled reproducibly (task order of the dict does not matter)."""
    mixed = [e for task in sorted(examples_by_task) for e in examples_by_task[task]]
    random.Random(seed).shuffle(mixed)
    return mixed


def dev_subset(rows: Sequence[Dict], n: int, seed: int) -> List[Dict]:
    """``n`` dev rows chosen with a fixed seed; for QA half answerable, half unanswerable."""
    rng = random.Random(seed)
    if rows and "is_impossible" in rows[0]:
        answerable = [r for r in rows if not r["is_impossible"]]
        unanswerable = [r for r in rows if r["is_impossible"]]
        half = n // 2
        return rng.sample(answerable, min(half, len(answerable))) + rng.sample(unanswerable, min(n - half, len(unanswerable)))
    return rng.sample(list(rows), min(n, len(rows)))


def pad_batch(batch: Sequence[Dict], pad_id: int) -> Dict[str, List[List[int]]]:
    """Right-pad ``input_ids`` (pad_id), ``labels`` (-100) and build the attention mask."""
    width = max(len(e["input_ids"]) for e in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for e in batch:
        n = len(e["input_ids"])
        out["input_ids"].append(list(e["input_ids"]) + [pad_id] * (width - n))
        out["labels"].append(list(e["labels"]) + [IGNORE_INDEX] * (width - n))
        out["attention_mask"].append([1] * n + [0] * (width - n))
    return out


def summarise_examples(examples: Sequence[Dict]) -> Dict:
    """Counts for the training log (lengths in tokens)."""
    by_task: Dict[str, Dict] = {}
    for e in examples:
        s = by_task.setdefault(e["task"], {"n": 0, "tokens": 0, "max_tokens": 0, "answer_truncated": 0,
                                           "input_truncated": 0})
        n = len(e["input_ids"])
        s["n"] += 1
        s["tokens"] += n
        s["max_tokens"] = max(s["max_tokens"], n)
        s["answer_truncated"] += int(e["answer_truncated"])
        s["input_truncated"] += int(e["input_truncated"])
    return {"total_examples": len(examples), "total_tokens": sum(s["tokens"] for s in by_task.values()),
            "by_task": by_task}
