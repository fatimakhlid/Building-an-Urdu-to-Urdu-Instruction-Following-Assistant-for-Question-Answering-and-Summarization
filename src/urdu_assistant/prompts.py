"""Prompt construction for the baselines (Phase 3) and, later, fine-tuning (Phase 4).

Pure functions plus a thin tokenizer interface, so everything is unit-testable
with a fake tokenizer (no model download, no GPU).

Design (see IMPLEMENTATION_LOG.md, Phase 3):
* One prompt per task for every model; each model's own chat template renders it.
* Only the SOURCE text (QA context, article, instruction) is truncated, from the
  end, to the task's input budget. The budget covers the target turn only, so a
  few-shot prompt truncates the target text exactly like the zero-shot prompt.
* Few-shot exemplars come from TRAINING files only and are fixed for all items.

Prompt styles (``render``):
* ``chat``   - the checkpoint's own chat template (Qwen, Llama-3.1-Instruct).
* ``alpaca`` - the template Alif-1.0-8B-Instruct was fine-tuned with (it ships no chat
  template). Source: ``prompt_with_input`` in traversaal-ai/alif-urdu-llm,
  Training/train_ft.py. Our system prompt is the "Instruction", the user turn the "Input".
* ``plain``  - generic fallback for any other checkpoint without a chat template.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .metrics import NO_ANSWER_URDU

SOURCE_FIELD = {"qa": "context", "summarization": "text", "instruction": "instruction"}


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
def user_text(task: str, template: str, row: Dict, source: Optional[str] = None) -> str:
    """Fill the task's user template. ``source`` replaces the row's source field."""
    values = dict(row)
    if source is not None:
        values[SOURCE_FIELD[task]] = source
    if task == "qa":
        return template.format(context=values["context"], question=values["question"])
    if task == "summarization":
        return template.format(text=values["text"])
    if task == "instruction":
        text = template.format(instruction=values["instruction"])
        extra = (values.get("input") or "").strip()  # empty in data_v2, kept for other datasets
        return f"{text}\n\n{extra}" if extra else text
    raise ValueError(f"Unknown task {task!r}")


def target_text(task: str, row: Dict) -> str:
    """Reference answer used for few-shot exemplars (and training targets later)."""
    if task == "qa":
        return NO_ANSWER_URDU if row["is_impossible"] else (row.get("answers") or [row["answer"]])[0]
    if task == "summarization":
        return row["summary"]
    if task == "instruction":
        return row["output"]
    raise ValueError(f"Unknown task {task!r}")


def build_messages(
    task: str, prompts: Dict, row: Dict, exemplars: Sequence[Dict] = (), source: Optional[str] = None
) -> List[Dict[str, str]]:
    """System message, optional exemplar turns, then the target user turn."""
    spec = prompts[task]
    messages = [{"role": "system", "content": spec["system"]}]
    for example in exemplars:
        messages.append({"role": "user", "content": user_text(task, spec["user"], example)})
        messages.append({"role": "assistant", "content": target_text(task, example)})
    messages.append({"role": "user", "content": user_text(task, spec["user"], row, source)})
    return messages


# ---------------------------------------------------------------------------
# Few-shot exemplars (training data only)
# ---------------------------------------------------------------------------
def _words(text: str) -> int:
    return len((text or "").split())


def select_qa_exemplars(train_rows: Sequence[Dict], cfg: Dict, rng: random.Random) -> List[Dict]:
    """``cfg['answerable']`` + ``cfg['unanswerable']`` short exemplars from different contexts.

    Order alternates answerable / unanswerable so neither label is systematically last.
    """
    short = [r for r in train_rows if _words(r["context"]) <= cfg["max_context_words"]]
    answerable = sorted(
        (r for r in short if not r["is_impossible"] and _words(r["answers"][0]) <= cfg["max_answer_words"]),
        key=lambda r: r["id"],
    )
    unanswerable = sorted((r for r in short if r["is_impossible"]), key=lambda r: r["id"])
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    chosen: Dict[bool, List[Dict]] = {False: [], True: []}
    used_contexts = set()
    for label, pool, need in ((False, answerable, cfg["answerable"]), (True, unanswerable, cfg["unanswerable"])):
        for r in pool:
            if len(chosen[label]) >= need:
                break
            if r["context"] in used_contexts:
                continue
            used_contexts.add(r["context"])
            chosen[label].append(r)
        if len(chosen[label]) < need:
            raise ValueError(f"Not enough short QA exemplars for is_impossible={label}.")
    ordered = []
    for i in range(max(len(chosen[False]), len(chosen[True]))):
        ordered += chosen[False][i : i + 1] + chosen[True][i : i + 1]
    return ordered


def select_summary_exemplars(train_rows: Sequence[Dict], cfg: Dict, rng: random.Random) -> List[Dict]:
    lo, hi = cfg["article_words"]
    slo, shi = cfg["summary_words"]
    pool = sorted(
        (r for r in train_rows if lo <= _words(r["text"]) <= hi and slo <= _words(r["summary"]) <= shi),
        key=lambda r: r["id"],
    )
    if len(pool) < cfg["examples"]:
        raise ValueError("Not enough summary exemplars in the requested length range.")
    rng.shuffle(pool)
    return pool[: cfg["examples"]]


# ---------------------------------------------------------------------------
# Rendering and truncation (tokenizer interface)
# ---------------------------------------------------------------------------
STYLES = ("chat", "alpaca", "plain")

ALPACA_HEADER = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request."
)
# Alif sometimes continues with a new block instead of stopping; these end the answer.
ALPACA_STOP_STRINGS = ("### Instruction:", "### Input:", "### Response:")


def prompt_style(tokenizer, override: Optional[str] = None) -> str:
    """``override`` if given (config ``prompt_format``), else 'chat' when the checkpoint
    ships a chat template, else 'plain' completion."""
    if override:
        if override not in STYLES:
            raise ValueError(f"Unknown prompt_format {override!r}; use one of {STYLES}.")
        return override
    return "chat" if getattr(tokenizer, "chat_template", None) else "plain"


def render_alpaca(messages: Sequence[Dict[str, str]]) -> str:
    """Alif's fine-tuning template; few-shot turns become extra Input/Response pairs."""
    parts = [ALPACA_HEADER, f"### Instruction:\n{messages[0]['content']}"]
    for message in messages[1:]:
        label = "### Input:" if message["role"] == "user" else "### Response:"
        parts.append(f"{label}\n{message['content']}")
    return "\n\n".join(parts) + "\n\n### Response:\n"


def render(tokenizer, messages: Sequence[Dict[str, str]], style: str, date_string: Optional[str] = None) -> str:
    if style == "chat":
        kwargs = {"date_string": date_string} if date_string else {}
        return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **kwargs)
    if style == "alpaca":
        return render_alpaca(messages)
    parts = [f"Instruction:\n{messages[0]['content']}"]
    for message in messages[1:]:
        label = "Input" if message["role"] == "user" else "Response"
        parts.append(f"{label}:\n{message['content']}")
    return "\n\n".join(parts) + "\n\nResponse:\n"


def encode(tokenizer, text: str, style: str) -> List[int]:
    # Chat templates already contain the BOS token; alpaca/plain prompts need the tokenizer to add it.
    return list(tokenizer(text, add_special_tokens=(style != "chat"))["input_ids"])


def truncate_source(tokenizer, source: str, max_tokens: int) -> Tuple[str, int, int]:
    """Cut ``source`` to at most ``max_tokens`` tokens from the end. Returns (text, kept, total)."""
    ids = list(tokenizer(source, add_special_tokens=False)["input_ids"])
    if max_tokens <= 0:
        raise ValueError("Input budget is smaller than the prompt without any source text.")
    if len(ids) <= max_tokens:
        return source, len(ids), len(ids)
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True), max_tokens, len(ids)


def plan_prompt(
    task: str,
    row: Dict,
    prompts: Dict,
    tokenizer,
    style: str,
    input_budget: int,
    exemplars: Sequence[Dict] = (),
    date_string: Optional[str] = None,
) -> Dict:
    """Token IDs for one item plus truncation bookkeeping."""
    empty = render(tokenizer, build_messages(task, prompts, row, (), source=""), style, date_string)
    overhead = len(encode(tokenizer, empty, style))
    source, kept, total = truncate_source(tokenizer, row[SOURCE_FIELD[task]], input_budget - overhead)
    text = render(tokenizer, build_messages(task, prompts, row, exemplars, source=source), style, date_string)
    ids = encode(tokenizer, text, style)
    return {
        "prompt_ids": ids,
        "n_input_tokens": len(ids),
        "source_tokens_total": total,
        "source_tokens_kept": kept,
        "input_truncated": kept < total,
        "prompt_sha1": hashlib.sha1(" ".join(map(str, ids)).encode()).hexdigest()[:16],
        "prompt_text": text,
    }


def stop_token_ids(tokenizer, generation_eos: Optional[Sequence[int]] = None) -> List[int]:
    """EOS IDs from the generation config, the tokenizer and known end-of-turn tokens."""
    ids: List[Optional[int]] = list(generation_eos or []) + [tokenizer.eos_token_id]
    vocab = tokenizer.get_vocab()
    for token in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|eom_id|>"):
        ids.append(vocab.get(token))
    return sorted({i for i in ids if isinstance(i, int)})



def cut_at_stop_strings(text: str, stop_strings: Sequence[str]) -> Tuple[str, bool]:
    """Text before the earliest stop string (and whether one was found)."""
    positions = [text.find(stop) for stop in stop_strings if stop and stop in text]
    if not positions:
        return text, False
    return text[: min(positions)], True
