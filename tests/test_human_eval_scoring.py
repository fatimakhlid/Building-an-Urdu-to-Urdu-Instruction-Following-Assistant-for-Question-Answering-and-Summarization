"""Human-evaluation scoring (Phase 7.4). Toy inputs only; no real ratings are created or used."""

import csv
import importlib.util
from pathlib import Path

import pytest

from urdu_assistant import human_eval as he

ROOT = Path(__file__).resolve().parents[1]


def test_kappa_perfect_and_chance():
    assert he.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    # textbook example: po = 0.7, pe = 0.5 -> 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y", "y", "y", "n", "n", "n", "n", "n", "y", "y"]
    po = sum(x == y for x, y in zip(a, b)) / 10
    pe = 0.5 * 0.5 + 0.5 * 0.5
    assert he.cohen_kappa(a, b) == pytest.approx((po - pe) / (1 - pe))


def test_kappa_skips_missing_and_undefined_cases():
    assert he.cohen_kappa(["a", None, "b"], ["a", "b", "b"]) == pytest.approx(1.0)
    assert he.cohen_kappa(["a", "a"], ["a", "a"]) is None          # chance agreement 1
    assert he.cohen_kappa([None], ["a"]) is None


def test_weighted_kappa_penalises_far_disagreement_more():
    near = he.cohen_kappa([1, 2, 3, 4, 5], [2, 2, 3, 4, 5], "quadratic", [1, 2, 3, 4, 5])
    far = he.cohen_kappa([1, 2, 3, 4, 5], [5, 2, 3, 4, 5], "quadratic", [1, 2, 3, 4, 5])
    assert he.cohen_kappa([1, 3, 5], [1, 3, 5], "quadratic", [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert near > far


def test_clean_values():
    assert he.clean_score(" 4 ") == 4 and he.clean_score("") is None and he.clean_score("3.0") == 3
    with pytest.raises(ValueError):
        he.clean_score("6")
    with pytest.raises(ValueError):
        he.clean_score("3.5")
    assert he.clean_label(" Yes ") == "yes" and he.clean_label("") is None


def test_win_tie_loss_and_preference():
    w = he.win_tie_loss([3, 2, 4, None], [2, 2, 5, 1])
    assert (w["n"], w["win"], w["tie"], w["loss"]) == (3, 1, 1, 1)
    letters = {"A": "ours", "B": "base"}
    assert he.preference_to_system("a", letters) == "ours"
    assert he.preference_to_system("TIE", letters) == "tie"
    assert he.preference_to_system("", letters) is None
    with pytest.raises(ValueError):
        he.preference_to_system("C", letters)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_scorer_end_to_end_on_toy_files(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("score_human_eval", ROOT / "scripts" / "score_human_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HE", tmp_path)
    _write(tmp_path / "KEY_do_not_share" / "system_key.csv", [
        {"sheet": "instructions", "item_no": 1, "id": "x1", "letter": "A", "system": "llama8b_qlora"},
        {"sheet": "instructions", "item_no": 1, "id": "x1", "letter": "B", "system": "llama8b_bf16"},
        {"sheet": "instructions", "item_no": 2, "id": "x2", "letter": "A", "system": "llama8b_bf16"},
        {"sheet": "instructions", "item_no": 2, "id": "x2", "letter": "B", "system": "llama8b_qlora"},
    ])
    blank = [{"item_no": 1, "id": "x1"}, {"item_no": 2, "id": "x2"}]
    _write(tmp_path / "blank_sheets" / "3_instructions_pairwise.csv", blank)
    for rater, pref in (("R1", ["A", "B"]), ("R2", ["A", "tie"])):
        _write(tmp_path / "ratings" / f"3_instructions_pairwise_{rater}.csv", [
            {"item_no": 1, "id": "x1", "correct_A": 5, "correct_B": 3, "urdu_quality_A": 4, "urdu_quality_B": 4,
             "preference": pref[0]},
            {"item_no": 2, "id": "x2", "correct_A": 2, "correct_B": 4, "urdu_quality_A": 3, "urdu_quality_B": "",
             "preference": pref[1]},
        ])
    monkeypatch.setattr("sys.argv", ["x", "--ratings", str(tmp_path / "ratings"), "--out", str(tmp_path / "scores")])
    assert mod.main() == 0
    import json
    res = json.loads((tmp_path / "scores" / "scores.json").read_text(encoding="utf-8"))["results"]["instructions"]
    assert res["means"]["llama8b_qlora"]["correct"] == pytest.approx(4.5)   # (5+5)/2 and (4+4)/2
    assert res["means"]["llama8b_bf16"]["correct"] == pytest.approx(2.5)
    pref = res["preference"]["pooled_judgments"]
    assert (pref["n"], pref["win"], pref["tie"], pref["loss"]) == (4, 3, 1, 0)


def test_scorer_rejects_rows_that_do_not_match_the_sheet(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("score_human_eval", ROOT / "scripts" / "score_human_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HE", tmp_path)
    _write(tmp_path / "blank_sheets" / "1_qa_gold_audit.csv", [{"item_no": 1, "id": "q1"}])
    _write(tmp_path / "ratings" / "1_qa_gold_audit_R1.csv", [
        {"item_no": 1, "id": "WRONG", "labelled_unanswerable": "no", "gold_is_correct": "yes", "really_unanswerable": "no"}])
    monkeypatch.setattr("sys.argv", ["x", "--ratings", str(tmp_path / "ratings"), "--out", str(tmp_path / "scores")])
    assert mod.main() == 1


def test_scorer_qa_answers_sheet(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("score_human_eval", ROOT / "scripts" / "score_human_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "HE", tmp_path)
    _write(tmp_path / "KEY_do_not_share" / "system_key_qa_answers.csv", [
        {"sheet": "qa_answers", "item_no": 1, "id": "q1", "letter": "A", "system": "llama8b_qlora_threshold",
         "labelled_unanswerable": "yes"},
        {"sheet": "qa_answers", "item_no": 1, "id": "q1", "letter": "B", "system": "llama8b_bf16_greedy",
         "labelled_unanswerable": "yes"},
    ])
    _write(tmp_path / "subset_v1" / "4_qa_answers_pairwise.csv", [{"item_no": 1, "id": "q1"}])
    for rater in ("R1", "R2"):
        _write(tmp_path / "ratings" / f"4_qa_answers_pairwise_{rater}.csv", [
            {"item_no": 1, "id": "q1", "correct_A": "yes", "correct_B": "partly", "grounded_A": "NA",
             "grounded_B": "no", "abstention_ok_A": "yes", "abstention_ok_B": "no", "preference": "A"}])
    monkeypatch.setattr("sys.argv", ["x", "--ratings", str(tmp_path / "ratings"), "--out", str(tmp_path / "scores")])
    assert mod.main() == 0
    import json
    res = json.loads((tmp_path / "scores" / "scores.json").read_text(encoding="utf-8"))["results"]["qa_answers"]
    ours, base = res["means"]["llama8b_qlora_threshold"], res["means"]["llama8b_bf16_greedy"]
    assert ours["correct"] == 1.0 and base["correct"] == 0.5
    assert ours["grounded"] is None and base["grounded"] == 0.0      # NA (refusal) left out
    assert res["preference"]["pooled_judgments"]["win"] == 2
