"""Phase 6 (C2): Roman Urdu helpers. Pure functions, CPU only, no models.

* script detection and splitting mixed Roman/Urdu text into runs (plan 6.2);
* punctuation mapping after transliteration (``?`` -> ``؟`` ...);
* rule-based Roman Urdu spelling noise in three levels (plan 6.3);
* which question text each Phase 6 condition uses;
* CER buckets for the error-propagation analysis (plan 6.6).

The models (M2M100 transliterators) live in ``transliteration.py``.
"""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Dict, List, Sequence, Tuple

LATIN_WORD = re.compile(r"[A-Za-z]+")
VOWELS = "aeiou"


# ---------------------------------------------------------------------------
# Script detection
# ---------------------------------------------------------------------------
def _script(char: str) -> str:
    name = unicodedata.name(char, "")
    if "LATIN" in name:
        return "latin"
    if "ARABIC" in name:
        return "arabic"
    return "other"


def latin_ratio(text: str) -> float:
    """Share of letters that are Latin (0 when there are no letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(_script(c) == "latin" for c in letters) / len(letters)


def is_mostly_roman(text: str, threshold: float = 0.5) -> bool:
    return latin_ratio(text) >= threshold


def split_script_runs(text: str) -> List[Tuple[bool, str]]:
    """Split into consecutive runs: ``[(is_latin, segment), ...]``; joining the segments gives ``text``.

    Spaces, digits and punctuation stay with the run they are in, so a Latin run keeps its
    inner spaces ("kya haal hai") and can be transliterated as one phrase.
    """
    runs: List[Tuple[bool, str]] = []
    current, current_latin = "", None
    for char in text:
        script = _script(char) if char.isalpha() else None
        if script is not None and current_latin is not None and (script == "latin") != current_latin:
            runs.append((current_latin, current))
            current = ""
        if script is not None:
            current_latin = script == "latin"
        current += char
    if current:
        runs.append((bool(current_latin), current))
    return runs


# ---------------------------------------------------------------------------
# Punctuation
# ---------------------------------------------------------------------------
_FULL_STOP = re.compile(r"(?<!\d)\.(?!\d)")


def map_punctuation_to_urdu(text: str) -> str:
    """ASCII punctuation the transliterator may leave -> Urdu punctuation (decimals untouched)."""
    text = text.replace("?", "؟").replace(",", "،").replace(";", "؛")
    return _FULL_STOP.sub("۔", text)


# ---------------------------------------------------------------------------
# Spelling noise (common Roman Urdu spelling variation; one change per selected word)
# ---------------------------------------------------------------------------
SPELLING_RULES: Sequence[Tuple[str, "re.Pattern[str]", str]] = (
    ("aa->a", re.compile(r"aa"), "a"),                         # baat -> bat
    ("a->aa", re.compile(r"(?<=[^aeiou])a(?=[^aeiou])"), "aa"),  # kab -> kaab
    ("ee->i", re.compile(r"ee"), "i"),                         # theek -> thik
    ("i$->ee", re.compile(r"(?<=[^aeiou])i$"), "ee"),          # bhi -> bhee
    ("oo->u", re.compile(r"oo"), "u"),                         # hoon -> hun
    ("u->oo", re.compile(r"(?<=[^aeiou])u(?=[^aeiou]|$)"), "oo"),  # tum -> toom
    ("ain->en", re.compile(r"ain"), "en"),                     # hain -> hen
    ("ai->e", re.compile(r"ai"), "e"),                         # kaise -> kese
    ("e$->ay", re.compile(r"(?<=[^aeiou])e$"), "ay"),          # rahe -> rahay
    ("ay->e", re.compile(r"ay"), "e"),                         # gaya -> gea
    ("w->v", re.compile(r"w"), "v"),                           # wapas -> vapas
    ("q->k", re.compile(r"q"), "k"),                           # qadam -> kadam
)


def _drop_inner_vowel(word: str, rng: random.Random) -> str:
    positions = [i for i in range(1, len(word) - 1) if word[i] in VOWELS]
    if len(word) < 4 or not positions:
        return word
    i = rng.choice(positions)
    return word[:i] + word[i + 1 :]                             # kitab -> ktab


def noisy_word(word: str, rng: random.Random) -> str:
    """One random applicable change (a regex rule or dropping an inner vowel); lower-cases the word."""
    lower = word.lower()
    options = [(name, pattern, repl) for name, pattern, repl in SPELLING_RULES if pattern.search(lower)]
    can_drop = len(lower) >= 4 and any(c in VOWELS for c in lower[1:-1])
    n = len(options) + (1 if can_drop else 0)
    if n == 0:
        return word
    pick = rng.randrange(n)
    if pick == len(options):
        return _drop_inner_vowel(lower, rng)
    _, pattern, repl = options[pick]
    return pattern.sub(repl, lower, count=1)


def add_spelling_noise(text: str, probability: float, rng: random.Random) -> Tuple[str, int]:
    """Change each Latin word with ``probability``; returns (new text, number of changed words)."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    changed = 0

    def repl(match: "re.Match[str]") -> str:
        nonlocal changed
        word = match.group(0)
        if rng.random() < probability:
            new = noisy_word(word, rng)
            if new.lower() != word.lower():
                changed += 1
            return new
        return word

    return LATIN_WORD.sub(repl, text), changed


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
NOISE_LEVELS = (1, 2, 3)
CONDITIONS = ("urdu", "roman_direct", "roman_pipeline") + tuple(
    f"noisy{k}_{mode}" for k in NOISE_LEVELS for mode in ("direct", "pipeline")
)


def question_field(condition: str) -> str:
    """Field of a Phase 6 item that holds the question text for ``condition``."""
    if condition == "urdu":
        return "q_urdu"
    if condition in ("roman_direct", "roman_pipeline"):
        variant = "clean"
    elif condition.startswith("noisy") and condition[5:6].isdigit() and condition.endswith(("_direct", "_pipeline")):
        variant = f"noisy{condition[5]}"
    else:
        raise ValueError(f"Unknown condition {condition!r}")
    return f"q_roman_{variant}" if condition.endswith("_direct") else f"q_back_{variant}"


def question_for(item: Dict, condition: str) -> str:
    return item[question_field(condition)]


# ---------------------------------------------------------------------------
# Error propagation
# ---------------------------------------------------------------------------
def cer_bucket(cer_pct: float, edges: Sequence[float]) -> str:
    """Label of the half-open bucket containing ``cer_pct``, e.g. edges [5, 15, 30] -> "[5,15)"."""
    bounds = [0.0, *edges, float("inf")]
    for lo, hi in zip(bounds, bounds[1:]):
        if lo <= cer_pct < hi:
            return f"[{lo:g},{'inf' if hi == float('inf') else f'{hi:g}'})"
    raise ValueError(f"CER must be >= 0, got {cer_pct}")


def bucket_labels(edges: Sequence[float]) -> List[str]:
    bounds = [0.0, *edges, float("inf")]
    return [f"[{lo:g},{'inf' if hi == float('inf') else f'{hi:g}'})" for lo, hi in zip(bounds, bounds[1:])]
