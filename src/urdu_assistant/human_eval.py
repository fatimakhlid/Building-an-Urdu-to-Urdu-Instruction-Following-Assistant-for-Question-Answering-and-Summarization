"""Phase 7.3: building blinded native-speaker evaluation sheets. Pure functions, CPU only.

The sheets only SHOW existing data and model outputs; every rating is left empty for
the human raters (the assistant never fills in or invents ratings).
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

LETTERS = "ABCDEFGH"


def stratified_sample(rows: Sequence[Dict], group: Callable[[Dict], str], per_group: Dict[str, int],
                      rng: random.Random) -> List[Dict]:
    """``per_group[g]`` rows from each group (without replacement), then shuffled together.

    Rows are first sorted by id so the result depends only on the seed, not on file order.
    """
    chosen: List[Dict] = []
    for name, n in sorted(per_group.items()):
        pool = sorted((r for r in rows if group(r) == name), key=lambda r: r["id"])
        if len(pool) < n:
            raise ValueError(f"group {name!r}: only {len(pool)} rows, {n} requested")
        chosen.extend(rng.sample(pool, n))
    rng.shuffle(chosen)
    return chosen


def blind_order(systems: Sequence[str], rng: random.Random) -> List[Tuple[str, str]]:
    """Random letter -> system assignment for one item, e.g. [("A", "llama8b_bf16"), ("B", ...)]."""
    if len(systems) > len(LETTERS):
        raise ValueError("too many systems")
    order = list(systems)
    rng.shuffle(order)
    return list(zip(LETTERS, order))


def even_split(total: int, groups: Sequence[str]) -> Dict[str, int]:
    """``total`` items spread as evenly as possible over ``groups`` (first groups get the remainder)."""
    groups = sorted(groups)
    base, extra = divmod(total, len(groups))
    return {g: base + (1 if i < extra else 0) for i, g in enumerate(groups)}


# ---------------------------------------------------------------------------
# Phase 7.4: scoring completed rating sheets (pure functions; never invent ratings)
# ---------------------------------------------------------------------------
def clean_label(value) -> Optional[str]:
    """Lower-cased, stripped label; None for an empty cell."""
    text = str(value if value is not None else "").strip().lower()
    return text or None


def clean_score(value, low: int = 1, high: int = 5) -> Optional[int]:
    """Integer rating in [low, high]; None for an empty cell. Raises ValueError for anything else."""
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    number = float(text)
    if number != int(number) or not low <= number <= high:
        raise ValueError(f"rating {text!r} is not an integer from {low} to {high}")
    return int(number)


def percent_agreement(a: Sequence, b: Sequence) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return 100.0 * sum(x == y for x, y in pairs) / len(pairs) if pairs else None


def cohen_kappa(a: Sequence, b: Sequence, weights: Optional[str] = None,
                categories: Optional[Sequence] = None) -> Optional[float]:
    """Cohen's kappa for two raters over items both rated (None cells skipped).

    ``weights=None``: nominal kappa. ``weights="quadratic"``: weighted kappa for ordinal ratings
    (``categories`` gives the full ordered scale, e.g. 1..5). Returns None when undefined
    (no shared items, or chance agreement is 1 because both raters used a single identical label).
    """
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    cats = list(categories) if categories is not None else sorted({v for p in pairs for v in p}, key=str)
    index = {c: i for i, c in enumerate(cats)}
    k, n = len(cats), len(pairs)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in pairs:
        observed[index[x]][index[y]] += 1.0 / n
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    if weights is None:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    elif weights == "quadratic":
        if k < 2:
            return None
        w = [[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)]
    else:
        raise ValueError(f"unknown weights {weights!r}")
    disagree_obs = sum(w[i][j] * observed[i][j] for i in range(k) for j in range(k))
    disagree_exp = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k))
    if disagree_exp == 0:
        return None
    return 1.0 - disagree_obs / disagree_exp


def win_tie_loss(ours: Sequence[Optional[float]], other: Sequence[Optional[float]]) -> Dict[str, float]:
    """Per-item comparison of two systems' scores (items with a missing score are skipped)."""
    pairs = [(x, y) for x, y in zip(ours, other) if x is not None and y is not None]
    n = len(pairs)
    win, tie = sum(x > y for x, y in pairs), sum(x == y for x, y in pairs)
    out = {"n": n, "win": win, "tie": tie, "loss": n - win - tie}
    for name in ("win", "tie", "loss"):
        out[f"{name}_pct"] = round(100.0 * out[name] / n, 1) if n else None
    return out


def preference_to_system(preference: Optional[str], letter_to_system: Dict[str, str]) -> Optional[str]:
    """'A' / 'B' / 'tie' on a blinded sheet -> system name or 'tie' (None if empty)."""
    p = clean_label(preference)
    if p is None:
        return None
    if p == "tie":
        return "tie"
    letter = p.upper()
    if letter not in letter_to_system:
        raise ValueError(f"preference {preference!r} is not A, B or tie")
    return letter_to_system[letter]
