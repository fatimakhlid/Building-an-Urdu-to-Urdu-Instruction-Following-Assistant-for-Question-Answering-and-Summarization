"""Statistical utilities for small evaluation sets.

All functions work on per-item score arrays (one value per test item) and use a
fixed random seed so results are reproducible.

* ``bootstrap_ci``          percentile bootstrap CI for a mean
* ``bootstrap_ratio_ci``    CI for a corpus-level ratio (e.g. CER = edits / chars)
* ``paired_bootstrap``      CI and two-sided p-value for mean(a) - mean(b), same items
* ``paired_permutation``    sign-flip permutation test for mean(a) - mean(b)
* ``mcnemar_exact``         exact McNemar test for paired binary outcomes (EM, abstention)
* ``holm_bonferroni``       family-wise error correction for several comparisons

Scores can be given on the 0–1 or 0–100 scale; outputs use the same scale.
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Sequence

import numpy as np

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 12_345


def _as_array(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Expected a non-empty one-dimensional sequence of scores.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Scores must be finite numbers.")
    return array


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Percentile bootstrap confidence interval for the mean."""
    array = _as_array(values)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    means = array[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    return {
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1 - alpha)),
        "n": int(array.size),
        "n_resamples": n_resamples,
        "confidence": confidence,
    }


def bootstrap_ratio_ci(
    numerators: Sequence[float],
    denominators: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """CI for sum(numerators) / sum(denominators), resampling items."""
    num, den = _as_array(numerators), _as_array(denominators)
    if num.size != den.size:
        raise ValueError("numerators and denominators differ in length.")
    if den.sum() <= 0:
        raise ValueError("Denominators must have a positive sum.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, num.size, size=(n_resamples, num.size))
    den_sums = den[indices].sum(axis=1)
    ratios = np.divide(num[indices].sum(axis=1), den_sums, out=np.zeros(n_resamples), where=den_sums > 0)
    alpha = (1 - confidence) / 2
    return {
        "ratio": float(num.sum() / den.sum()),
        "ci_low": float(np.quantile(ratios, alpha)),
        "ci_high": float(np.quantile(ratios, 1 - alpha)),
        "n": int(num.size),
        "n_resamples": n_resamples,
        "confidence": confidence,
    }


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Paired bootstrap for mean(a) - mean(b) on the same items.

    The two-sided p-value is 2 * min(P(diff* <= 0), P(diff* >= 0)), capped at 1,
    the usual percentile-bootstrap approximation.
    """
    x, y = _as_array(a), _as_array(b)
    if x.size != y.size:
        raise ValueError("Paired arrays must have the same length (same items, same order).")
    differences = x - y
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(n_resamples, differences.size))
    resampled = differences[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    p_value = min(1.0, 2 * min(float(np.mean(resampled <= 0)), float(np.mean(resampled >= 0))))
    return {
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "difference": float(differences.mean()),
        "ci_low": float(np.quantile(resampled, alpha)),
        "ci_high": float(np.quantile(resampled, 1 - alpha)),
        "p_value": p_value,
        "n": int(x.size),
        "n_resamples": n_resamples,
    }


def paired_permutation(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Two-sided sign-flip permutation test for mean(a) - mean(b).

    Uses the (count + 1) / (n_resamples + 1) correction so p is never exactly 0.
    """
    x, y = _as_array(a), _as_array(b)
    if x.size != y.size:
        raise ValueError("Paired arrays must have the same length (same items, same order).")
    differences = x - y
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, differences.size))
    permuted = np.abs((signs * differences).mean(axis=1))
    count = int(np.sum(permuted >= observed - 1e-12))
    return {
        "difference": float(differences.mean()),
        "p_value": (count + 1) / (n_resamples + 1),
        "n": int(x.size),
        "n_resamples": n_resamples,
    }


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, float]:
    """Exact (binomial) two-sided McNemar test on paired binary outcomes."""
    if len(a_correct) != len(b_correct) or not a_correct:
        raise ValueError("Expected two non-empty sequences of equal length.")
    only_a = sum(1 for x, y in zip(a_correct, b_correct) if bool(x) and not bool(y))
    only_b = sum(1 for x, y in zip(a_correct, b_correct) if bool(y) and not bool(x))
    discordant = only_a + only_b
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(comb(discordant, k) for k in range(min(only_a, only_b) + 1))
        p_value = min(1.0, 2 * tail / 2**discordant)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "discordant": discordant, "p_value": p_value}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted
