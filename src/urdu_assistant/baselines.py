"""Non-neural reference systems.

* Always-abstain: outputs the fixed no-answer sentence for every QA item. On a
  balanced test set it scores exactly the unanswerable share on EM and F1.
* Lead-k: the first k sentences of the article. XL-Sum summaries are written by
  journalists and removed from the article body, so Lead-k is a meaningful but
  not trivial reference point.

Sentence splitting rule (documented, deterministic):
  1. Split on newlines and after the Urdu full stop "۔", "؟", "?", "!", and an
     ASCII "." that is not between two digits (decimals such as 1.32 are kept).
  2. Strip whitespace and drop fragments with fewer than ``min_words`` words
     (default 4). This skips short headline-like fragments and captions that
     often start XL-Sum article bodies.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .metrics import NO_ANSWER_URDU

_TERMINATORS = set("۔؟?!")


def split_sentences(text: str, min_words: int = 4) -> List[str]:
    text = text or ""
    pieces: List[str] = []
    current: List[str] = []

    def flush() -> None:
        piece = "".join(current).strip()
        if piece:
            pieces.append(piece)
        current.clear()

    for index, char in enumerate(text):
        if char == "\n":
            flush()
            continue
        current.append(char)
        if char in _TERMINATORS:
            flush()
        elif char == ".":
            between_digits = (
                index > 0 and text[index - 1].isdigit() and index + 1 < len(text) and text[index + 1].isdigit()
            )
            if not between_digits:
                flush()
    flush()
    return [piece for piece in pieces if len(piece.split()) >= min_words]


def lead_k(text: str, k: int, min_words: int = 4) -> str:
    """Join the first ``k`` sentences with a space. Falls back to the raw text start."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    sentences = split_sentences(text, min_words=min_words)
    if not sentences:
        return " ".join((text or "").split()[:40])
    return " ".join(sentences[:k])


def always_abstain(qa_rows: Sequence[Dict], no_answer: str = NO_ANSWER_URDU) -> List[str]:
    return [no_answer for _ in qa_rows]


def lead_predictions(summary_rows: Sequence[Dict], k: int, text_field: str = "text") -> List[str]:
    return [lead_k(row[text_field], k) for row in summary_rows]
