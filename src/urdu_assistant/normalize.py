"""Urdu text normalisation and word tokenisation.

Two protocols are provided:

``v1`` — byte-for-byte the rule used in the historical Kaggle notebooks
         (``qwen_full_mode.ipynb`` / ``lama_full_mode.ipynb`` / ``alif_full_mode.ipynb``
         §7 and ``prototype/roman_urdu_executed.ipynb`` cell 11). Use it ONLY to
         reproduce historical numbers. Do not "improve" it.

``v2`` — the corrected protocol used for all new experiments. Fixes found in the
         audit (report/PROJECT_AUDIT.md §4, item B5):
           * Arabic heh  ه U+0647  -> Urdu heh goal  ہ U+06C1
             (verified in prototype/pilot_report.json: نهیں was scored as an error)
           * Arabic/Persian letter variants: ي ى -> ی, ك -> ک, ة -> ۃ, ە -> ہ,
             أ إ ٱ -> ا
           * Hamza forms: ی + U+0654 -> ئ ; ۓ -> ئے ; ۂ / ۀ -> ہ (izafat hamza is
             written inconsistently, so it is folded away for matching)
           * Urdu (U+06F0–U+06F9) and Arabic-Indic (U+0660–U+0669) digits -> ASCII
           * Removes all Arabic combining marks U+064B–U+065F (this includes hamza
             above/below U+0654/U+0655 and the Urdu marks U+0656–U+065F), U+0670,
             Quranic marks U+06D6–U+06ED, tatweel, ZWNJ/ZWJ, LRM/RLM, BOM
           * Tokeniser splits digit runs from letter runs ("17ویں" -> "17", "ویں"),
             because spacing between numbers and suffixes is inconsistent in Urdu.

What is deliberately NOT changed in v2:
  * do-chashmi he  ھ U+06BE is kept distinct from ہ U+06C1 (different letters).
  * alef madda  آ U+0622 is kept (distinct letter in Urdu).
  * yeh barree  ے U+06D2 is kept distinct from ی U+06CC.
  * No stemming, no stop-word removal, no merging of split compounds
    ("کر دی" vs "کردی" remain different tokens); use the space-free CER in
    metrics.py when spacing should be ignored.

Normalisation is applied only for MATCHING/SCORING/DEDUP. Never feed normalised
text to a model and never write it back into a dataset.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

PROTOCOLS = ("v1", "v2")

# ---------------------------------------------------------------------------
# v1: historical protocol (copied verbatim from the Kaggle notebooks)
# ---------------------------------------------------------------------------
_V1_LETTER_MAP = str.maketrans({"ي": "ی", "ك": "ک"})
_V1_MARKS = re.compile(r"[ـً-ْٰ‌‍]")
_V1_WORD = re.compile(r"[^\W_]+")


def normalize_v1(text: str | None) -> str:
    """Historical normalisation: NFKC, casefold, 2 letter maps, mark removal."""
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return _V1_MARKS.sub("", normalized.translate(_V1_LETTER_MAP))


def tokenize_v1(text: str | None) -> List[str]:
    """Historical word tokeniser (UrduWordTokenizer.tokenize in the notebooks)."""
    return _V1_WORD.findall(normalize_v1(text))


# ---------------------------------------------------------------------------
# v2: corrected protocol
# ---------------------------------------------------------------------------
# Multi-character replacements applied after NFKC and before the letter map.
_V2_SEQUENCES = (
    ("یٔ", "ئ"),  # ی + hamza above  -> ئ
    ("ئ", "ئ"),  # ي + hamza above  -> ئ (NFKC usually composes this already)
    ("ۓ", "ئے"),  # ۓ  -> ئے
    ("ۓ", "ئے"),  # ے + hamza above -> ئے
)

_V2_LETTER_MAP = str.maketrans(
    {
        "ي": "ی",  # ي Arabic yeh        -> ی Farsi/Urdu yeh
        "ى": "ی",  # ى alef maksura      -> ی
        "ك": "ک",  # ك Arabic kaf        -> ک keheh
        "ه": "ہ",  # ه Arabic heh        -> ہ heh goal
        "ە": "ہ",  # ە ae                -> ہ
        "ۂ": "ہ",  # ۂ heh goal + hamza  -> ہ
        "ۀ": "ہ",  # ۀ heh + yeh above   -> ہ
        "ة": "ۃ",  # ة teh marbuta       -> ۃ teh marbuta goal
        "أ": "ا",  # أ alef hamza above  -> ا
        "إ": "ا",  # إ alef hamza below  -> ا
        "ٱ": "ا",  # ٱ alef wasla        -> ا
        # Extended Arabic-Indic (Urdu) digits
        **{chr(0x06F0 + i): str(i) for i in range(10)},
        # Arabic-Indic digits
        **{chr(0x0660 + i): str(i) for i in range(10)},
    }
)

_V2_REMOVE = re.compile(
    "["
    "ـ"  # tatweel
    "ً-ٟ"  # harakat, hamza above/below, Urdu marks (incl. noon ghunna mark U+0658)
    "ٰ"  # superscript alef
    "ۖ-ۭ"  # Quranic annotation marks
    "​-‏"  # ZWSP, ZWNJ, ZWJ, LRM, RLM
    "‪-‮"  # bidi embedding controls
    "⁦-⁩"  # bidi isolates
    "﻿"  # BOM
    "]"
)

# Digit runs and letter runs become separate tokens.
_V2_WORD = re.compile(r"\d+|[^\W\d_]+")


def normalize_v2(text: str | None) -> str:
    """Corrected normalisation (see module docstring)."""
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    for source, target in _V2_SEQUENCES:
        normalized = normalized.replace(source, target)
    normalized = normalized.translate(_V2_LETTER_MAP)
    normalized = _V2_REMOVE.sub("", normalized)
    return normalized


def tokenize_v2(text: str | None) -> List[str]:
    return _V2_WORD.findall(normalize_v2(text))


# ---------------------------------------------------------------------------
# Protocol dispatch
# ---------------------------------------------------------------------------
def normalize(text: str | None, protocol: str = "v2") -> str:
    if protocol == "v1":
        return normalize_v1(text)
    if protocol == "v2":
        return normalize_v2(text)
    raise ValueError(f"Unknown normalisation protocol {protocol!r}; use one of {PROTOCOLS}.")


def tokenize(text: str | None, protocol: str = "v2") -> List[str]:
    if protocol == "v1":
        return tokenize_v1(text)
    if protocol == "v2":
        return tokenize_v2(text)
    raise ValueError(f"Unknown normalisation protocol {protocol!r}; use one of {PROTOCOLS}.")


class UrduWordTokenizer:
    """Adapter with a ``tokenize`` method, as required by ``rouge_score``."""

    def __init__(self, protocol: str = "v2") -> None:
        if protocol not in PROTOCOLS:
            raise ValueError(f"Unknown normalisation protocol {protocol!r}.")
        self.protocol = protocol

    def tokenize(self, text: str | None) -> List[str]:
        return tokenize(text, self.protocol)


def comparison_key(text: str | None) -> str:
    """Key for exact-duplicate / overlap detection (v2 tokens joined by spaces)."""
    return " ".join(tokenize_v2(text))


# Punctuation mapping for transliteration output (ASCII -> Urdu). Used only by the
# Roman Urdu pipeline before display/scoring; it does not affect word tokens.
URDU_PUNCTUATION = str.maketrans({"?": "؟", ",": "،", ";": "؛"})


def urdu_punctuation(text: str) -> str:
    """Map ASCII punctuation to Urdu equivalents; a sentence-final '.' becomes '۔'.

    Periods between digits (decimals such as 1.32) are kept.
    """
    text = text.translate(URDU_PUNCTUATION)
    return re.sub(r"(?<!\d)\.(?!\d)", "۔", text)
