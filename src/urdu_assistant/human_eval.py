"""Phase 7.3: building blinded native-speaker evaluation sheets. Pure functions, CPU only.

The sheets only SHOW existing data and model outputs; every rating is left empty for
the human raters (the assistant never fills in or invents ratings).
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple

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
