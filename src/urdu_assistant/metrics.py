"""Shared evaluation metrics.

QA
--
* Token-level Exact Match and F1 (SQuAD-style, but with the Urdu tokeniser from
  ``normalize.py`` and no English article stripping).
* Unanswerable items are correct only if the system abstains.
* Two abstention detectors:
    - ``strict``  (historical): the normalised prediction tokens must equal the
      normalised tokens of the fixed no-answer sentence.
    - ``lenient`` (new, pre-registered, secondary metric): see
      ``extract_answer_lenient``. It removes known format artefacts before the
      strict test so that, e.g., "نہیں، متن میں اس سوال کا جواب موجود نہیں ہے۔"
      or an abstention followed by an English "Answer:" block is recognised.
    - ``variant`` (POST-HOC sensitivity analysis, added 2026-12-10 after the
      Phase 3 outputs were seen, see IMPLEMENTATION_LOG.md "Phase 3 — abstention
      variant"): exactly the strict rule, except that a prediction whose
      normalised tokens equal ``NO_ANSWER_VARIANT_URDU`` (the no-answer sentence
      without its final copula "ہے") also counts as an abstention. Nothing else
      changes. It is NOT a primary metric and must never replace strict.
  Always report strict and lenient side by side; never only the better one.

Summarisation
-------------
* ROUGE-1/2/L F1 via ``rouge_score`` with the Urdu tokeniser (the default
  ``rouge_score`` tokeniser drops non-ASCII characters and must not be used).

Transliteration
---------------
* CER / WER with corpus-level aggregation (total edits / total reference length),
  plus a space-free CER that ignores word-boundary differences.

Diagnostics
-----------
* ``output_diagnostics`` reproduces the historical diagnostics block exactly.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from statistics import fmean
from typing import Dict, Iterable, List, Optional, Sequence

from .normalize import UrduWordTokenizer, tokenize

NO_ANSWER_URDU = "متن میں اس سوال کا جواب موجود نہیں ہے۔"
# Same sentence without the final copula "ہے" (Llama-3.1-8B Q4_K_M zero-shot: 120/1000 test,
# 76/600 dev, 11/100 frozen outputs). Only used by the post-hoc "variant" abstention mode.
NO_ANSWER_VARIANT_URDU = "متن میں اس سوال کا جواب موجود نہیں۔"
# The model sometimes writes the *positive* version of the abstention sentence
# ("the text does contain the answer") before answering (12/100 Llama outputs).
ANSWER_EXISTS_URDU = "متن میں اس سوال کا جواب موجود ہے۔"
# Label echoed from the QA prompt suffix ("short answer from the text:").
ANSWER_LABEL_URDU = "متن سے مختصر جواب:"

# Markers after which a completion-style model starts a new, unrequested block.
# Observed in results/alif/qa_predictions.jsonl (17/100 outputs).
_CONTINUATION_MARKERS = re.compile(
    r"\n\s*(?:#{1,4}\s*)?(?:Answer|Reasoning|Response|Instruction|Explanation|Input|Question)\s*:",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def token_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    """Harmonic mean of token precision and recall (bag-of-tokens overlap)."""
    if not gold and not predicted:
        return 1.0
    if not gold or not predicted:
        return 0.0
    shared = sum((Counter(gold) & Counter(predicted)).values())
    return 2 * shared / (len(gold) + len(predicted))


def _contains_subsequence(tokens: Sequence[str], pattern: Sequence[str]) -> bool:
    n = len(pattern)
    return n > 0 and any(list(tokens[i : i + n]) == list(pattern) for i in range(len(tokens) - n + 1))


def mean_percent(values: Iterable[float]) -> Optional[float]:
    """Historical aggregation: round(100 * mean, 2); None for empty input."""
    values = list(values)
    return round(100 * fmean(values), 2) if values else None


# ---------------------------------------------------------------------------
# Lenient answer extraction (pre-registered rules; do not tune on test data)
# ---------------------------------------------------------------------------
def _phrase_prefix_pattern(sentence: str) -> "re.Pattern[str]":
    """Regex matching ``sentence`` at the start of a text with flexible spacing."""
    words = sentence.rstrip("۔.:").split()
    return re.compile(r"^\s*" + r"\s+".join(map(re.escape, words)) + r"\s*[۔.:]?\s*")


# Positive sentence: "متن میں اس سوال کا جواب موجود ہے". Because the pattern requires
# "موجود" to be followed directly by "ہے", the negated no-answer sentence
# ("موجود نہیں ہے") can never match it.
_ANSWER_EXISTS_PREFIX = _phrase_prefix_pattern(ANSWER_EXISTS_URDU)
_ANSWER_LABEL_PREFIX = _phrase_prefix_pattern(ANSWER_LABEL_URDU)


def extract_answer_lenient(prediction: str, protocol: str = "v2") -> str:
    """Apply the fixed lenient post-processing rules, in this order:

    1. Cut at the first continuation marker (newline + "Answer:", "Reasoning:",
       "### Response:", ...).
    2. Remove a leading "the text contains the answer" sentence
       ("متن میں اس سوال کا جواب موجود ہے۔"), if anything follows it.
    3. Remove a leading echoed answer label ("متن سے مختصر جواب:").
    4. Keep the first non-empty line, then repeat step 3 on it.
    5. If that line contains the full no-answer sentence and has at most 3 extra
       tokens (e.g. a leading "نہیں،"), return exactly the no-answer sentence.

    The function returns text (not tokens) so callers can log it.
    """
    text = prediction or ""
    match = _CONTINUATION_MARKERS.search(text)
    if match:
        text = text[: match.start()]

    stripped = _ANSWER_EXISTS_PREFIX.sub("", text, count=1)
    if stripped.strip():
        text = stripped
    text = _ANSWER_LABEL_PREFIX.sub("", text, count=1)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = lines[0] if lines else ""
    text = _ANSWER_LABEL_PREFIX.sub("", text, count=1).strip()

    no_answer_tokens = tokenize(NO_ANSWER_URDU, protocol)
    tokens = tokenize(text, protocol)
    if _contains_subsequence(tokens, no_answer_tokens) and len(tokens) <= len(no_answer_tokens) + 3:
        return NO_ANSWER_URDU
    return text


# ---------------------------------------------------------------------------
# QA scoring
# ---------------------------------------------------------------------------
ABSTENTION_MODES = ("strict", "lenient", "variant")


@dataclass(frozen=True)
class QAConfig:
    protocol: str = "v2"  # "v1" reproduces the historical numbers
    abstention: str = "strict"  # "strict" | "lenient" | "variant" (post-hoc sensitivity)
    no_answer: str = NO_ANSWER_URDU

    def __post_init__(self) -> None:
        if self.abstention not in ABSTENTION_MODES:
            raise ValueError(f"abstention must be one of {ABSTENTION_MODES}.")


def score_qa_item(
    prediction: str,
    reference: str,
    is_impossible: bool,
    config: QAConfig = QAConfig(),
    references: Optional[Sequence[str]] = None,
) -> Dict:
    """Score one QA prediction. Mirrors the historical ``score_qa`` for strict/v1.

    ``references`` (optional) holds several gold answers, as in SQuAD/UQA dev data;
    EM and F1 are then the maximum over references (standard SQuAD practice).
    When omitted, the single ``reference`` is used, exactly as before.
    """
    text = extract_answer_lenient(prediction, config.protocol) if config.abstention == "lenient" else prediction
    predicted = tokenize(text, config.protocol)
    no_answer_tokens = tokenize(config.no_answer, config.protocol)
    if config.abstention == "variant" and predicted == tokenize(NO_ANSWER_VARIANT_URDU, config.protocol):
        text, predicted = config.no_answer, no_answer_tokens  # whole prediction == variant sentence only
    abstained = predicted == no_answer_tokens

    if is_impossible:
        exact_match = f1 = float(abstained)
    else:
        golds = [tokenize(r, config.protocol) for r in (references if references else [reference])]
        golds = [gold for gold in golds if gold]
        if not golds:
            raise ValueError("Answerable item has an empty normalised reference.")
        if abstained:
            exact_match = f1 = 0.0
        else:
            exact_match = max(float(predicted == gold) for gold in golds)
            f1 = max(token_f1(gold, predicted) for gold in golds)
    return {
        "exact_match": exact_match,
        "token_f1": f1,
        "abstained": abstained,
        "answered": bool(predicted) and not abstained,
        "scored_text": text,
        "n_pred_tokens": len(predicted),
    }


def _qa_means(scores: List[Dict]) -> Dict:
    return {
        "n": len(scores),
        "exact_match": mean_percent(s["exact_match"] for s in scores),
        "token_f1": mean_percent(s["token_f1"] for s in scores),
    }


def aggregate_qa(rows: Sequence[Dict], scores: Sequence[Dict]) -> Dict:
    """Aggregate per-item QA scores in the historical schema plus SQuAD-2 names.

    ``rows`` must contain ``is_impossible``; ``scores`` are from ``score_qa_item``.
    """
    if len(rows) != len(scores):
        raise ValueError("rows and scores differ in length.")
    scores = list(scores)
    answerable = [s for r, s in zip(rows, scores) if not r["is_impossible"]]
    unanswerable = [s for r, s in zip(rows, scores) if r["is_impossible"]]
    result = {
        **_qa_means(scores),
        "answerable": _qa_means(answerable),
        "unanswerable": _qa_means(unanswerable),
        "false_abstentions": sum(s["abstained"] for s in answerable),
        "answers_on_unanswerable": sum(s["answered"] for s in unanswerable),
        "always_abstain_em_and_f1": round(100 * len(unanswerable) / len(scores), 2) if scores else None,
    }
    # Aliases with SQuAD 2.0 terminology (same numbers, clearer names).
    result["has_ans_f1"] = result["answerable"]["token_f1"]
    result["no_ans_accuracy"] = result["unanswerable"]["exact_match"]
    return result


# ---------------------------------------------------------------------------
# ROUGE
# ---------------------------------------------------------------------------
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


def make_rouge_scorer(protocol: str = "v2"):
    """Return a ``rouge_score.RougeScorer`` that uses the Urdu tokeniser."""
    from rouge_score import rouge_scorer  # imported lazily: optional for QA-only use

    return rouge_scorer.RougeScorer(ROUGE_TYPES, tokenizer=UrduWordTokenizer(protocol))


def score_summary_item(scorer, prediction: str, reference: str) -> Dict[str, float]:
    """ROUGE F-measures for one item (target first, prediction second)."""
    return {key: value.fmeasure for key, value in scorer.score(reference, prediction).items()}


def aggregate_summaries(scores: Sequence[Dict[str, float]]) -> Dict:
    return {"n": len(scores), **{f"{key}_f1": mean_percent(s[key] for s in scores) for key in ROUGE_TYPES}}


# ---------------------------------------------------------------------------
# Edit-distance metrics (CER / WER)
# ---------------------------------------------------------------------------
def edit_distance(reference: Sequence, prediction: Sequence) -> int:
    """Levenshtein distance (unit costs) between two sequences."""
    previous = list(range(len(prediction) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, pred_item in enumerate(prediction, 1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_item != pred_item),  # substitution
                )
            )
        previous = current
    return previous[-1]


def transliteration_item(reference: str, prediction: str, protocol: str = "v2") -> Dict:
    """Edit counts for one transliteration pair (normalised words joined by one space)."""
    ref_words, pred_words = tokenize(reference, protocol), tokenize(prediction, protocol)
    ref_text, pred_text = " ".join(ref_words), " ".join(pred_words)
    ref_nospace, pred_nospace = "".join(ref_words), "".join(pred_words)
    return {
        "exact_match": ref_words == pred_words,
        "character_edits": edit_distance(ref_text, pred_text),
        "reference_characters": len(ref_text),
        "character_edits_nospace": edit_distance(ref_nospace, pred_nospace),
        "reference_characters_nospace": len(ref_nospace),
        "word_edits": edit_distance(ref_words, pred_words),
        "reference_words": len(ref_words),
    }


def aggregate_transliteration(items: Sequence[Dict]) -> Dict:
    """Corpus-level CER/WER (total edits / total reference length), in percent."""

    def ratio(edits: str, length: str) -> Optional[float]:
        total = sum(item[length] for item in items)
        return 100 * sum(item[edits] for item in items) / total if total else None

    return {
        "n": len(items),
        "exact_match_pct": 100 * fmean(item["exact_match"] for item in items) if items else None,
        "cer_pct": ratio("character_edits", "reference_characters"),
        "cer_nospace_pct": ratio("character_edits_nospace", "reference_characters_nospace"),
        "wer_pct": ratio("word_edits", "reference_words"),
    }


# ---------------------------------------------------------------------------
# Output diagnostics (historical schema)
# ---------------------------------------------------------------------------
def is_arabic_script_only(text: str) -> bool:
    letters = [char for char in unicodedata.normalize("NFKC", text) if char.isalpha()]
    return bool(letters) and all("ARABIC" in unicodedata.name(char, "") for char in letters)


def output_diagnostics(rows: Sequence[Dict]) -> Dict:
    """Same counts as the historical notebooks; rows need ``generation_settings``."""
    return {
        "input_truncated": sum(bool(row["generation_settings"]["input_truncated"]) for row in rows),
        "max_new_tokens_stop": sum(row["generation_settings"]["stop_reason"] == "max_new_tokens" for row in rows),
        "oom_retries": sum(bool(row["generation_settings"].get("oom_retry", False)) for row in rows),
        "empty_predictions": sum(not row["prediction"].strip() for row in rows),
        "arabic_script_only_predictions": sum(is_arabic_script_only(row["prediction"]) for row in rows),
    }
