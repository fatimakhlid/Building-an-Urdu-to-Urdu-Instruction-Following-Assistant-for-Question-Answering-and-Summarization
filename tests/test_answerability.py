"""Phase 5 answer/abstain functions (written by the assistant, NOT executed by it). Pure CPU checks."""

import math

import pytest

from urdu_assistant import answerability as ans
from urdu_assistant.metrics import NO_ANSWER_URDU, NO_ANSWER_VARIANT_URDU


def cand(rank, text, lp):
    return {"rank": rank, "text": text, "lp_seq": lp}


# --- abstention detection and best answer ---
def test_abstention_forms_are_recognised():
    assert ans.looks_like_abstention(NO_ANSWER_URDU)
    assert ans.looks_like_abstention(NO_ANSWER_VARIANT_URDU)
    assert ans.looks_like_abstention("نہیں، " + NO_ANSWER_URDU)
    assert not ans.looks_like_abstention("لاہور")
    assert not ans.looks_like_abstention("")


def test_best_answer_skips_abstentions_and_empty_text():
    cands = [cand(1, NO_ANSWER_URDU, -0.1), cand(2, "", -0.5), cand(3, "لاہور", -2.0), cand(4, "کراچی", -3.0)]
    assert ans.best_answer(cands)["text"] == "لاہور"


def test_best_answer_none_when_all_candidates_abstain():
    assert ans.best_answer([cand(1, NO_ANSWER_URDU, -0.1), cand(2, NO_ANSWER_VARIANT_URDU, -1.0)]) is None


def test_margin_and_sigmoid():
    assert ans.margin(-1.0, -3.0) == pytest.approx(2.0)
    assert ans.margin(-1.0, None) == math.inf
    assert ans.sigmoid(0.0) == pytest.approx(0.5)
    assert ans.sigmoid(math.inf) == 1.0 and ans.sigmoid(-math.inf) == 0.0
    assert ans.sigmoid(-1000.0) == pytest.approx(0.0) and ans.sigmoid(1000.0) == pytest.approx(1.0)


# --- threshold ---
def test_thresholds_cover_every_possible_decision():
    taus = ans.candidate_thresholds([3.0, 1.0, 2.0, math.inf])
    assert taus == [-math.inf, 1.5, 2.5, math.inf]
    assert ans.decide([1.0, 2.0], -math.inf) == [True, True]   # abstain on everything
    assert ans.decide([1.0, 2.0, math.inf], math.inf) == [False, False, True]


def test_select_threshold_separable_case():
    # answerable items (good answers) have low margins, unanswerable ones high margins
    margins = [-3.0, -2.0, 2.0, 3.0]
    f1_answer = [1.0, 1.0, 0.0, 0.0]
    f1_abstain = [0.0, 0.0, 1.0, 1.0]
    chosen = ans.select_threshold(margins, f1_answer, f1_abstain)
    assert chosen["dev_score"] == pytest.approx(1.0)
    assert chosen["tau"] == pytest.approx(0.0)   # midpoint between -2 and 2


def test_select_threshold_tie_prefers_tau_closest_to_zero():
    # all items unanswerable: abstaining on all is best; -inf, -0.5 (mid of -1,0)... tie only at full abstention
    margins = [-1.0, 0.0, 5.0]
    chosen = ans.select_threshold(margins, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert chosen["tau"] == -math.inf and chosen["dev_score"] == pytest.approx(1.0)
    # two thresholds with the same score: picks the one nearer 0
    margins = [-4.0, -2.0, 2.0, 4.0]
    f1_answer = [1.0, 0.0, 0.0, 0.0]
    f1_abstain = [0.0, 0.0, 0.0, 1.0]     # item 2,3 score 0 either way
    chosen = ans.select_threshold(margins, f1_answer, f1_abstain)
    assert chosen["dev_score"] == pytest.approx(0.5)
    assert chosen["tau"] == pytest.approx(0.0)  # -3, 0 and 3 all give 0.5; 0 is closest to zero


def test_select_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        ans.select_threshold([], [], [])
    with pytest.raises(ValueError):
        ans.select_threshold([1.0], [1.0, 0.0], [0.0])


# --- risk-coverage ---
def test_risk_coverage_and_aurc():
    rc = ans.risk_coverage([0.0, 1.0], [1.0, 0.0])
    assert rc["coverage"] == [0.5, 1.0]
    assert rc["risk"] == pytest.approx([0.0, 0.5])
    assert rc["aurc"] == pytest.approx(0.25)
    worse = ans.risk_coverage([1.0, 0.0], [1.0, 0.0])
    assert worse["aurc"] > rc["aurc"]
    assert ans.oracle_aurc([1.0, 0.0]) == pytest.approx(0.25)


def test_infinite_margins_are_answered_last():
    rc = ans.risk_coverage([math.inf, 0.0], [0.0, 1.0])
    assert rc["risk"][0] == pytest.approx(0.0)


# --- detection and calibration ---
def test_auroc_perfect_random_and_ties():
    assert ans.auroc([3, 4], [True, True]) is None
    assert ans.auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == pytest.approx(1.0)
    assert ans.auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == pytest.approx(0.0)
    assert ans.auroc([0.5, 0.5], [True, False]) == pytest.approx(0.5)
    assert ans.auroc([math.inf, 0.0], [True, False]) == pytest.approx(1.0)


def test_ece_brier_and_bins():
    probs, labels = [0.0, 1.0], [False, True]
    assert ans.expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert ans.brier_score(probs, labels) == pytest.approx(0.0)
    probs, labels = [0.9, 0.9], [False, False]
    assert ans.expected_calibration_error(probs, labels) == pytest.approx(0.9)
    assert ans.brier_score(probs, labels) == pytest.approx(0.81)
    bins = ans.reliability_bins([1.0, 0.05], [True, False], 10)
    assert bins[-1]["n"] == 1 and bins[0]["n"] == 1 and len(bins) == 10
