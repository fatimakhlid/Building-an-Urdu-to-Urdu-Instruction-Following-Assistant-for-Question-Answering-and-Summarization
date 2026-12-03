"""Tests for urdu_assistant.stats (written by the assistant, NOT executed by it)."""

import pytest

from urdu_assistant.stats import (
    bootstrap_ci,
    bootstrap_ratio_ci,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    paired_permutation,
)


def test_bootstrap_constant_values_has_zero_width():
    result = bootstrap_ci([0.5] * 20, n_resamples=500)
    assert result["mean"] == 0.5
    assert result["ci_low"] == pytest.approx(0.5) and result["ci_high"] == pytest.approx(0.5)


def test_bootstrap_contains_mean_and_is_deterministic():
    values = [0, 1] * 25
    first, second = bootstrap_ci(values, n_resamples=2000), bootstrap_ci(values, n_resamples=2000)
    assert first == second
    assert first["mean"] == 0.5
    assert first["ci_low"] < 0.5 < first["ci_high"]
    # Binomial SE for n=50, p=0.5 is ~0.07, so the 95% CI is roughly ±0.14.
    assert 0.08 < (first["ci_high"] - first["ci_low"]) / 2 < 0.2


def test_bootstrap_ratio():
    result = bootstrap_ratio_ci([1, 1, 1], [10, 10, 10], n_resamples=500)
    assert result["ratio"] == pytest.approx(0.1)
    assert result["ci_low"] == pytest.approx(0.1) and result["ci_high"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        bootstrap_ratio_ci([1], [1, 2])


def test_paired_bootstrap_identical_systems():
    result = paired_bootstrap([0.2, 0.4, 0.9], [0.2, 0.4, 0.9], n_resamples=500)
    assert result["difference"] == 0.0
    assert result["p_value"] == 1.0


def test_paired_bootstrap_clear_difference():
    result = paired_bootstrap([1.0] * 40, [0.0] * 40, n_resamples=1000)
    assert result["difference"] == 1.0
    assert result["p_value"] < 0.01
    assert result["ci_low"] > 0


def test_paired_permutation():
    same = paired_permutation([0.3, 0.6, 0.1], [0.3, 0.6, 0.1], n_resamples=500)
    assert same["p_value"] == 1.0
    different = paired_permutation([1.0] * 30, [0.0] * 30, n_resamples=2000)
    assert different["p_value"] < 0.01


def test_paired_tests_require_equal_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1])
    with pytest.raises(ValueError):
        paired_permutation([1, 2], [1])


def test_mcnemar_exact_values():
    a = [True] * 10 + [False] * 5
    b = [False] * 10 + [False] * 5
    result = mcnemar_exact(a, b)
    assert result["only_a_correct"] == 10 and result["only_b_correct"] == 0
    assert result["p_value"] == pytest.approx(2 / 1024)

    balanced = mcnemar_exact([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
    assert balanced["p_value"] == 1.0

    no_discordance = mcnemar_exact([True, False], [True, False])
    assert no_discordance["p_value"] == 1.0


def test_holm_bonferroni():
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_bonferroni([0.5]) == [0.5]
    assert holm_bonferroni([0.9, 0.9]) == [1.0, 1.0]


def test_input_validation():
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([float("nan")])
