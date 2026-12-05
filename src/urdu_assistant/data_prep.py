"""Pure data-preparation functions (no network access, unit-testable).

Used by ``scripts/build_datasets.py``. Every function is deterministic given its
inputs and an explicit ``random.Random`` instance.

Design rules (see IMPLEMENTATION_LOG.md, Phase 2):
* Normalised text (``comparison_key``) is used ONLY for matching, dedup and
  leakage checks. Records written to disk keep the original source text.
* Evaluation sets get only structural hygiene (broken / empty items removed).
  Quality filters that change the data distribution are applied to TRAINING data
  only, so test sets stay representative of the source benchmark.
* At most one question per (context, answerability class) in QA dev/test sets:
  SQuAD-style data has ~5–10 questions per paragraph, and correlated items make
  bootstrap confidence intervals too narrow.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .normalize import comparison_key, tokenize_v2


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
def title_key(title: Optional[str]) -> str:
    """Article key from a (noisy) UQA title.

    Underscores become spaces, whitespace is collapsed, and a title consisting of
    the same string twice (seen in UQA: "X_Y X_Y") is reduced to one copy.
    """
    text = " ".join((title or "").replace("_", " ").split())
    words = text.split()
    half = len(words) // 2
    if words and len(words) % 2 == 0 and words[:half] == words[half:]:
        text = " ".join(words[:half])
    return comparison_key(text)


def clean_text(value: Optional[str]) -> str:
    """Collapse whitespace; keep the original characters (no normalisation)."""
    return " ".join((value or "").split())


def stable_rng(seed: int, name: str) -> random.Random:
    """Independent, reproducible random stream per purpose (str seeds are stable)."""
    return random.Random(f"{seed}:{name}")


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------
def locate_answer(context: str, answer: str, answer_start: Optional[int]) -> Optional[int]:
    """Return the character offset of ``answer`` in ``context`` or None.

    Trusts ``answer_start`` when it matches exactly; otherwise falls back to the
    first occurrence (UQA answers sometimes carry surrounding spaces).
    """
    if not answer:
        return None
    if answer_start is not None and answer_start >= 0 and context[answer_start : answer_start + len(answer)] == answer:
        return answer_start
    position = context.find(answer)
    return position if position >= 0 else None


def group_qa_rows(
    rows: Iterable[Dict], source_split: str, resolve_variants: bool = False
) -> Tuple[List[Dict], Counter]:
    """Merge rows sharing a question ID (UQA dev lists one row per gold answer).

    Returns (records, counts). Each record has a list ``answers`` of distinct,
    whitespace-cleaned answers that occur in the context, plus provenance.

    Rows of one ID can disagree because UQA translated each (context, question,
    answer) triple separately, so the same paragraph/question can appear in
    slightly different Urdu wordings.

    * ``resolve_variants=False`` (data_v1): any disagreement drops the question.
    * ``resolve_variants=True`` (data_v2): the FIRST row's context and question
      are canonical; answers from variant rows are kept only if they occur
      verbatim in the canonical context. Questions whose rows disagree on
      answerability are still dropped.
    Disagreement types are counted either way (``variant_rows_*``).
    """
    counts: Counter = Counter()
    grouped: Dict[str, Dict] = {}
    order: List[str] = []
    for index, row in enumerate(rows):
        counts["rows_in"] += 1
        qid = clean_text(str(row.get("id") or ""))
        context, question = row.get("context") or "", row.get("question") or ""
        impossible = row.get("is_impossible")
        if not qid or not context.strip() or not question.strip() or not isinstance(impossible, bool):
            counts["dropped_malformed_row"] += 1
            continue
        record = grouped.get(qid)
        if record is None:
            record = {
                "id": qid,
                "title": row.get("title") or "",
                "context": context,
                "question": question,
                "is_impossible": impossible,
                "answers": [],
                "answer_starts": [],
                "source_split": source_split,
                "source_rows": [],
                "_conflict": False,
            }
            grouped[qid] = record
            order.append(qid)
        variant = False
        if record["source_rows"]:  # not the first row of this ID
            if record["is_impossible"] != impossible:
                counts["variant_rows_label"] += 1
                record["_conflict"] = True
            if record["context"] != context:
                counts["variant_rows_context"] += 1
                variant = True
            if record["question"] != question:
                counts["variant_rows_question"] += 1
                variant = True
            if variant and not resolve_variants:
                record["_conflict"] = True
        record["source_rows"].append(index)
        if not impossible:
            raw_answer = row.get("answer") or ""
            answer = clean_text(raw_answer)
            start = row.get("answer_start")
            if variant:
                # the offset refers to this row's own context wording; search the canonical one
                context, start = record["context"], None
            located = locate_answer(context, raw_answer, start if isinstance(start, int) else None)
            if located is None:
                located = locate_answer(context, answer, None)
            if variant and answer and located is None:
                counts["variant_answer_not_in_canonical_context"] += 1
                continue
            if answer and located is not None and answer not in record["answers"]:
                record["answers"].append(answer)
                record["answer_starts"].append(located)
            elif answer and located is None:
                counts["answer_not_in_context"] += 1

    records = []
    for qid in order:
        record = grouped[qid]
        if record.pop("_conflict"):
            counts["dropped_conflicting_rows"] += 1
            continue
        if not record["is_impossible"] and not record["answers"]:
            counts["dropped_no_valid_answer"] += 1
            continue
        if len(record["source_rows"]) > 1:
            counts["questions_with_multiple_rows"] += 1
        records.append(record)
    counts["questions_out"] = len(records)
    return records, counts


def qa_training_filter(record: Dict, max_answer_words: int, max_context_words: int) -> Optional[str]:
    """Return a rejection reason for a TRAINING QA record, or None if it passes."""
    if len(record["context"].split()) > max_context_words:
        return "context_too_long"
    if not record["is_impossible"]:
        if len(record["answers"][0].split()) > max_answer_words:
            return "answer_too_long"
    return None


def sample_balanced_by_context(
    records: Sequence[Dict],
    per_class: Dict[bool, int],
    rng: random.Random,
    max_per_context_per_class: int = 1,
) -> List[Dict]:
    """Sample ``per_class[is_impossible]`` records with a per-context cap.

    Records are shuffled with ``rng``; the output is re-shuffled so classes are
    interleaved. Raises ValueError if a class cannot be filled.
    """
    shuffled = list(records)
    rng.shuffle(shuffled)
    taken: Dict[bool, List[Dict]] = {False: [], True: []}
    per_context: Counter = Counter()
    for record in shuffled:
        label = record["is_impossible"]
        if len(taken[label]) >= per_class.get(label, 0):
            continue
        key = (comparison_key(record["context"]), label)
        if per_context[key] >= max_per_context_per_class:
            continue
        per_context[key] += 1
        taken[label].append(record)
        if all(len(taken[c]) >= per_class.get(c, 0) for c in (False, True)):
            break
    for label, target in per_class.items():
        if len(taken[label]) < target:
            raise ValueError(
                f"Only {len(taken[label])} records available for is_impossible={label}, need {target}. "
                "Relax max_per_context_per_class or the filters."
            )
    result = taken[False] + taken[True]
    rng.shuffle(result)
    return result


def choose_holdout_titles(title_keys: Iterable[str], n_titles: int, rng: random.Random) -> Set[str]:
    """Pick ``n_titles`` article keys (sorted first, so the choice is reproducible)."""
    unique = sorted(set(title_keys) - {""})
    if n_titles > len(unique):
        raise ValueError(f"Requested {n_titles} hold-out titles but only {len(unique)} exist.")
    rng.shuffle(unique)
    return set(unique[:n_titles])


# ---------------------------------------------------------------------------
# Summarisation
# ---------------------------------------------------------------------------
def summary_hygiene(text: str, summary: str, min_article_words: int, summary_words: Tuple[int, int]) -> Optional[str]:
    """Structural checks applied to ALL summarisation splits (incl. test)."""
    if not (text or "").strip() or not (summary or "").strip():
        return "empty"
    if len(text.split()) < min_article_words:
        return "article_too_short"
    n = len(summary.split())
    if n < summary_words[0] or n > summary_words[1]:
        return "summary_length_out_of_range"
    return None


def unigram_precision(summary: str, article: str) -> float:
    """Share of summary tokens (v2) that appear anywhere in the article."""
    summary_tokens = tokenize_v2(summary)
    if not summary_tokens:
        return 0.0
    article_vocab = set(tokenize_v2(article))
    return sum(token in article_vocab for token in summary_tokens) / len(summary_tokens)


def summary_training_filter(
    text: str,
    summary: str,
    max_article_words: int,
    summary_words: Tuple[int, int],
    min_unigram_precision: float,
) -> Optional[str]:
    """Quality filters for TRAINING summaries only."""
    n = len(summary.split())
    if n < summary_words[0] or n > summary_words[1]:
        return "summary_length_out_of_range"
    if len(text.split()) > max_article_words:
        return "article_too_long"
    if comparison_key(summary) and comparison_key(summary) in comparison_key(text):
        return "summary_copied_from_article"
    if unigram_precision(summary, text) < min_unigram_precision:
        return "low_summary_support_in_article"
    return None


# ---------------------------------------------------------------------------
# Instruction data
# ---------------------------------------------------------------------------
TRANSLATION_PATTERN = re.compile(
    r"ترجم|translat|انگریزی\s*میں|انگریزی\s*زبان\s*میں|انگلش\s*میں|in\s+english|into\s+urdu|into\s+english",
    flags=re.IGNORECASE,
)


def arabic_letter_ratio(text: str) -> float:
    """Share of alphabetic characters that belong to the Arabic script block."""
    letters = [char for char in unicodedata.normalize("NFKC", text or "") if char.isalpha()]
    if not letters:
        return 0.0
    return sum("ARABIC" in unicodedata.name(char, "") for char in letters) / len(letters)


def instruction_filter(
    record: Dict,
    min_output_arabic_ratio: float,
    min_instruction_arabic_ratio: float,
    output_words: Tuple[int, int],
    excluded_categories: Sequence[str],
) -> Optional[str]:
    """Return a rejection reason for an instruction record, or None.

    ``record`` must have keys instruction, input, output, category.
    Translation is removed by category AND by keyword so mislabelled
    translation prompts are also caught. Prompts that request English output
    are removed because the project is Urdu-to-Urdu.
    """
    category = (record.get("category") or "").casefold()
    if any(excluded.casefold() in category for excluded in excluded_categories):
        return "excluded_category"
    prompt_text = f"{record.get('instruction') or ''}\n{record.get('input') or ''}"
    if TRANSLATION_PATTERN.search(prompt_text):
        return "translation_or_english_request"
    if not (record.get("instruction") or "").strip() or not (record.get("output") or "").strip():
        return "empty_field"
    if arabic_letter_ratio(record.get("instruction") or "") < min_instruction_arabic_ratio:
        return "instruction_not_urdu_script"
    if arabic_letter_ratio(record["output"]) < min_output_arabic_ratio:
        return "output_not_urdu_script"
    n = len(record["output"].split())
    if n < output_words[0] or n > output_words[1]:
        return "output_length_out_of_range"
    return None


def detect_columns(column_names: Sequence[str], candidates: Dict[str, Sequence[str]]) -> Dict[str, Optional[str]]:
    """Map logical fields (instruction, input, output, category) to actual columns."""
    lowered = {name.casefold(): name for name in column_names}
    mapping: Dict[str, Optional[str]] = {}
    for field, options in candidates.items():
        mapping[field] = next((lowered[o.casefold()] for o in options if o.casefold() in lowered), None)
    return mapping


def stratified_sample(
    records: Sequence[Dict], total: int, key: Callable[[Dict], str], rng: random.Random
) -> List[Dict]:
    """Proportional stratified sample (largest-remainder allocation).

    If a stratum is too small, its shortfall is redistributed to the others.
    """
    if total > len(records):
        raise ValueError(f"Requested {total} records but only {len(records)} are available.")
    strata: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        strata[key(record)].append(record)
    names = sorted(strata)
    for name in names:
        rng.shuffle(strata[name])
    size = len(records)
    quotas = {name: total * len(strata[name]) / size for name in names}
    allocation = {name: min(len(strata[name]), math.floor(quotas[name])) for name in names}
    remaining = total - sum(allocation.values())
    by_remainder = sorted(names, key=lambda n: (quotas[n] - math.floor(quotas[n]), n), reverse=True)
    while remaining > 0:
        progressed = False
        for name in by_remainder:
            if remaining == 0:
                break
            if allocation[name] < len(strata[name]):
                allocation[name] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise ValueError("Could not allocate the stratified sample.")
    result = [record for name in names for record in strata[name][: allocation[name]]]
    rng.shuffle(result)
    return result


def balanced_sample(
    records: Sequence[Dict], total: int, key: Callable[[Dict], str], rng: random.Random
) -> List[Dict]:
    """Equal-allocation stratified sample ("water filling").

    Every stratum gets the same quota; strata that are too small give their
    unused quota to the others, so the result has exactly ``total`` records
    whenever enough records exist. Remainders go to strata in name order.
    """
    if total > len(records):
        raise ValueError(f"Requested {total} records but only {len(records)} are available.")
    strata: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        strata[key(record)].append(record)
    names = sorted(strata)
    for name in names:
        rng.shuffle(strata[name])
    allocation = {name: 0 for name in names}
    remaining = total
    open_strata = [n for n in names if strata[n]]
    while remaining > 0 and open_strata:
        share, extra = divmod(remaining, len(open_strata))
        for i, name in enumerate(open_strata):
            want = share + (1 if i < extra else 0)
            give = min(want, len(strata[name]) - allocation[name])
            allocation[name] += give
            remaining -= give
        open_strata = [n for n in open_strata if allocation[n] < len(strata[n])]
    result = [record for name in names for record in strata[name][: allocation[name]]]
    rng.shuffle(result)
    return result


_ENGLISH_SCAFFOLD = re.compile(
    r"\b(?:final\s+answer|answer|reasoning|explanation|solution)\s*:\s*", flags=re.IGNORECASE
)


def strip_english_scaffold(text: str) -> Tuple[str, bool]:
    """Remove English section labels ("Reasoning:", "Answer:", ...) from Urdu outputs.

    urdu-instruct reasoning items are written as "Reasoning: ... Answer: ...".
    Training on them teaches a model to emit English markers, which the project
    explicitly avoids (Urdu-only outputs) and which the historical Alif/Llama
    outputs already showed. Each label becomes a line break; the Urdu content
    is unchanged. Returns (text, changed).
    """
    if not _ENGLISH_SCAFFOLD.search(text or ""):
        return text or "", False  # untouched, including its original line breaks
    cleaned = _ENGLISH_SCAFFOLD.sub("\n", text)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines() if line.strip())
    return cleaned, True


# ---------------------------------------------------------------------------
# Leakage detection
# ---------------------------------------------------------------------------
def _ngram_hashes(tokens: Sequence[str], n: int) -> Set[int]:
    hashes = set()
    for i in range(len(tokens) - n + 1):
        digest = hashlib.blake2b(" ".join(tokens[i : i + n]).encode("utf-8"), digest_size=8).digest()
        hashes.add(int.from_bytes(digest, "big"))
    return hashes


class NgramIndex:
    """Index of word n-grams (v2 tokens) from protected (evaluation) documents.

    N-grams that occur in at least ``boilerplate_doc_freq`` different protected
    documents are treated as boilerplate (e.g. recurring BBC Urdu footer lines)
    and ignored when counting overlaps.
    """

    def __init__(self, n: int = 13, boilerplate_doc_freq: int = 5) -> None:
        self.n = n
        self.boilerplate_doc_freq = boilerplate_doc_freq
        self._doc_freq: Counter = Counter()
        self._owner: Dict[int, str] = {}
        self._frozen = False
        self._boilerplate: Set[int] = set()

    def add(self, doc_id: str, text: str) -> None:
        if self._frozen:
            raise RuntimeError("Index is finalised; create a new one to add documents.")
        for h in _ngram_hashes(tokenize_v2(text), self.n):
            self._doc_freq[h] += 1
            self._owner.setdefault(h, doc_id)

    def finalise(self) -> None:
        self._boilerplate = {h for h, df in self._doc_freq.items() if df >= self.boilerplate_doc_freq}
        self._frozen = True

    @property
    def size(self) -> int:
        return len(self._doc_freq)

    @property
    def boilerplate_size(self) -> int:
        """Number of boilerplate n-grams (only meaningful after ``finalise()``)."""
        if not self._frozen:
            raise RuntimeError("Call finalise() before reading boilerplate_size.")
        return len(self._boilerplate)

    def overlap(self, text: str) -> Tuple[int, Optional[str]]:
        """(number of shared non-boilerplate n-grams, one matching protected doc id)."""
        if not self._frozen:
            self.finalise()
        shared, example = 0, None
        for h in _ngram_hashes(tokenize_v2(text), self.n):
            if h in self._doc_freq and h not in self._boilerplate:
                shared += 1
                example = example or self._owner[h]
        return shared, example


def exact_keys(records: Iterable[Dict], fields: Sequence[str]) -> Dict[str, Set[str]]:
    """Normalised exact-match keys per field, for dedup against protected sets."""
    keys: Dict[str, Set[str]] = {field: set() for field in fields}
    for record in records:
        for field in fields:
            value = record.get(field)
            if value:
                key = comparison_key(str(value)) if field not in ("id", "url", "gem_id") else clean_text(str(value))
                if key:
                    keys[field].add(key)
    return keys


def exact_overlap_field(record: Dict, protected: Dict[str, Set[str]]) -> Optional[str]:
    """Name of the first field whose key appears in ``protected``, else None."""
    for field, values in protected.items():
        value = record.get(field)
        if not value:
            continue
        key = comparison_key(str(value)) if field not in ("id", "url", "gem_id") else clean_text(str(value))
        if key and key in values:
            return field
    return None
