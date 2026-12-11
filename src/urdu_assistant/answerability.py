"""Phase 5 (C1): confidence-based answer/abstain decisions. Pure functions, CPU only.

Per QA item the GPU script (``scripts/compute_confidence.py``) stores:
* ``lp_abstain``  log P(no-answer sentence | prompt), teacher-forced;
* ``candidates``  the top-k first tokens, each continued greedily:
  ``{"rank", "text", "lp_seq", ...}``.

This module turns that into one decision score per item and evaluates it:

* ``margin = lp_abstain - lp_answer`` (higher = more likely unanswerable), where
  ``lp_answer`` is the best NON-abstention candidate;
* a threshold ``tau`` chosen on dev (abstain if margin >= tau);
* risk-coverage curve and AURC, AUROC for detecting unanswerable items,
  and calibration (ECE, Brier, reliability bins) of ``sigmoid(margin)``.

Pre-registered in IMPLEMENTATION_LOG.md, "Phase 5 — pre-registration phase5_v1".
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .metrics import NO_ANSWER_URDU, NO_ANSWER_VARIANT_URDU, _contains_subsequence
from .normalize import tokenize

NEG_INF = float("-inf")
POS_INF = float("inf")


# ---------------------------------------------------------------------------
# Item level
# ---------------------------------------------------------------------------
def looks_like_abstention(text: str, protocol: str = "v2") -> bool:
    """True for the strict no-answer sentence, the post-hoc variant (without final ہے),
    or any text that contains the full no-answer sentence. Used only to decide which
    candidates are NOT answers; scoring itself stays strict."""
    tokens = tokenize(text or "", protocol)
    if not tokens:
        return False
    strict = tokenize(NO_ANSWER_URDU, protocol)
    variant = tokenize(NO_ANSWER_VARIANT_URDU, protocol)
    return tokens == strict or tokens == variant or _contains_subsequence(tokens, strict)


def best_answer(candidates: Sequence[Dict], protocol: str = "v2") -> Optional[Dict]:
    """Highest ``lp_seq`` candidate that is a non-empty, non-abstention answer (None if none)."""
    answers = [c for c in candidates if (c.get("text") or "").strip() and not looks_like_abstention(c["text"], protocol)]
    if not answers:
        return None
    return max(answers, key=lambda c: (c["lp_seq"], -c.get("rank", 0)))


def margin(lp_abstain: float, lp_answer: Optional[float]) -> float:
    """``lp_abstain - lp_answer``; +inf when there is no non-abstention answer."""
    if lp_answer is None or lp_answer == NEG_INF:
        return POS_INF
    return float(lp_abstain) - float(lp_answer)


def sigmoid(x: float) -> float:
    """P(abstain) / (P(abstain) + P(answer)) for x = margin; safe for +-inf and large |x|."""
    if x == POS_INF:
        return 1.0
    if x == NEG_INF:
        return 0.0
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ---------------------------------------------------------------------------
# Threshold (chosen on dev only)
# ---------------------------------------------------------------------------
def candidate_thresholds(margins: Sequence[float]) -> List[float]:
    """-inf, every midpoint between distinct sorted finite margins, and +inf.
    (Any tau between two neighbouring margins gives the same decisions.)"""
    finite = sorted({m for m in margins if math.isfinite(m)})
    mids = [(a + b) / 2 for a, b in zip(finite, finite[1:])]
    return sorted({NEG_INF, POS_INF, *mids})


def decide(margins: Sequence[float], tau: float) -> List[bool]:
    """True = abstain (margin >= tau)."""
    return [m >= tau for m in margins]


def mean_score(abstain: Sequence[bool], f1_answer: Sequence[float], f1_abstain: Sequence[float]) -> float:
    """Mean per-item score (0-1) when the items marked True abstain and the rest answer."""
    if not abstain:
        raise ValueError("No items.")
    return sum(b if a else x for a, x, b in zip(abstain, f1_answer, f1_abstain)) / len(abstain)


def select_threshold(margins: Sequence[float], f1_answer: Sequence[float], f1_abstain: Sequence[float]) -> Dict:
    """tau maximising mean F1 on the given (dev) items; ties -> tau closest to 0.

    ``f1_answer[i]``: F1 of the best non-abstention answer (0 for unanswerable items);
    ``f1_abstain[i]``: 1 for unanswerable items, else 0.
    """
    if not (len(margins) == len(f1_answer) == len(f1_abstain)) or not margins:
        raise ValueError("Expected three non-empty sequences of equal length.")
    best: Optional[Tuple[float, float, float]] = None  # (score, -|tau|, tau)
    for tau in candidate_thresholds(margins):
        score = mean_score(decide(margins, tau), f1_answer, f1_abstain)
        key = (round(score, 12), -abs(tau), tau)
        if best is None or key > best:
            best = key
    score, _, tau = best
    return {"tau": tau, "dev_score": score, "n_candidates": len(candidate_thresholds(margins))}


# ---------------------------------------------------------------------------
# Selective prediction: risk-coverage, AURC
# ---------------------------------------------------------------------------
def risk_coverage(margins: Sequence[float], f1_answer: Sequence[float]) -> Dict:
    """Answer items in order of increasing margin (most confident answer first).

    At coverage k/n the k answered items contribute their answer F1 (0 on unanswerable
    items); risk = 1 - mean F1 of the answered items. AURC = mean risk over k = 1..n.
    Ties in margin are broken by item order (stable sort) - deterministic.
    """
    n = len(margins)
    if n == 0 or n != len(f1_answer):
        raise ValueError("Expected two non-empty sequences of equal length.")
    order = sorted(range(n), key=lambda i: margins[i])
    coverage, risk, running = [], [], 0.0
    for k, i in enumerate(order, start=1):
        running += f1_answer[i]
        coverage.append(k / n)
        risk.append(1.0 - running / k)
    return {"coverage": coverage, "risk": risk, "aurc": sum(risk) / n}


def oracle_aurc(f1_answer: Sequence[float]) -> float:
    """AURC of a perfect ranking (best answers first): the lower bound for these answers."""
    return risk_coverage([-x for x in f1_answer], f1_answer)["aurc"]


# ---------------------------------------------------------------------------
# Detection and calibration of "unanswerable"
# ---------------------------------------------------------------------------
def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """P(score of a random positive > score of a random negative), ties count 1/2.
    Positives = unanswerable items. None if one class is missing."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    # rank-based (Mann-Whitney U) with average ranks for ties; inf values rank correctly
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    u = rank_sum - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def reliability_bins(probs: Sequence[float], labels: Sequence[bool], n_bins: int = 10) -> List[Dict]:
    """Equal-width bins on [0, 1]; prob 1.0 goes into the last bin."""
    bins = [{"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": 0, "sum_p": 0.0, "sum_y": 0.0} for b in range(n_bins)]
    for p, y in zip(probs, labels):
        b = min(int(p * n_bins), n_bins - 1)
        bins[b]["n"] += 1
        bins[b]["sum_p"] += p
        bins[b]["sum_y"] += float(y)
    out = []
    for b in bins:
        n = b["n"]
        out.append({"lo": b["lo"], "hi": b["hi"], "n": n,
                    "mean_confidence": b["sum_p"] / n if n else None,
                    "fraction_unanswerable": b["sum_y"] / n if n else None})
    return out


def expected_calibration_error(probs: Sequence[float], labels: Sequence[bool], n_bins: int = 10) -> float:
    """sum_b (n_b / N) * |mean p_b - fraction positive_b| over equal-width bins."""
    if not probs or len(probs) != len(labels):
        raise ValueError("Expected two non-empty sequences of equal length.")
    total = len(probs)
    return sum(
        b["n"] / total * abs(b["mean_confidence"] - b["fraction_unanswerable"])
        for b in reliability_bins(probs, labels, n_bins) if b["n"]
    )


def brier_score(probs: Sequence[float], labels: Sequence[bool]) -> float:
    if not probs or len(probs) != len(labels):
        raise ValueError("Expected two non-empty sequences of equal length.")
    return sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)
