from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from .answerability import best_answer, margin
from .metrics import NO_ANSWER_URDU
from .roman import is_mostly_roman

GREEDY_NOTE = ("Greedy decoding, 4-bit GGUF model + fine-tuned adapter (laptop). This is the Phase 4 fine-tuned "
               "system in 4-bit, NOT the best experimental system (bf16 + Phase 5 confidence threshold).")
THRESHOLD_NOTE = ("bf16 model + fine-tuned adapter with the Phase 5 confidence threshold (tau chosen on dev): "
                  "the best experimental system.")


def prepare_input(text: str, to_urdu: Optional[Callable[[List[str]], List[str]]]) -> Dict:
    """Transliterate a mostly-Roman input with ``to_urdu`` (list -> list); Urdu input is returned unchanged."""
    text = (text or "").strip()
    if not text or to_urdu is None or not is_mostly_roman(text):
        return {"original": text, "model_input": text, "was_roman": False}
    return {"original": text, "model_input": to_urdu([text])[0], "was_roman": True}


def threshold_decision(lp_abstain: float, candidates: Sequence[Dict], tau: float) -> Dict:
    """Phase 5 rule for one item. ``candidates``: ``[{"text", "lp_seq", "rank"}]`` (top-k first tokens, continued)."""
    best = best_answer(candidates)
    m = margin(lp_abstain, best["lp_seq"] if best else None)
    abstain = m >= tau
    return {"answer": NO_ANSWER_URDU if abstain else best["text"], "abstained": abstain, "margin": m, "tau": tau,
            "best_candidate": best["text"] if best else None}


def is_abstention(text: str) -> bool:
    from .answerability import looks_like_abstention

    return looks_like_abstention(text)
