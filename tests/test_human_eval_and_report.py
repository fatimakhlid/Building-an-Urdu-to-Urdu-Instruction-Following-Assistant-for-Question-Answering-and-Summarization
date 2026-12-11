"""Phase 7.2/7.3 helpers (written by the assistant, NOT executed by it). Pure CPU checks, no real data."""

import importlib.util
import random
from pathlib import Path

import pytest

from urdu_assistant.human_eval import blind_order, even_split, stratified_sample

ROOT = Path(__file__).resolve().parents[1]


def load_report():
    spec = importlib.util.spec_from_file_location("final_report", ROOT / "scripts" / "final_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS = [{"id": f"x{i:03d}", "g": "a" if i % 2 else "b"} for i in range(40)]


def test_stratified_sample_counts_and_reproducibility():
    one = stratified_sample(ROWS, lambda r: r["g"], {"a": 5, "b": 3}, random.Random(1))
    two = stratified_sample(list(reversed(ROWS)), lambda r: r["g"], {"a": 5, "b": 3}, random.Random(1))
    assert [r["id"] for r in one] == [r["id"] for r in two]          # independent of file order
    assert sum(r["g"] == "a" for r in one) == 5 and sum(r["g"] == "b" for r in one) == 3
    assert len({r["id"] for r in one}) == 8                          # no duplicates


def test_stratified_sample_rejects_too_large_request():
    with pytest.raises(ValueError):
        stratified_sample(ROWS, lambda r: r["g"], {"a": 21}, random.Random(1))


def test_blind_order_is_a_permutation_with_letters():
    order = blind_order(["s1", "s2", "s3"], random.Random(3))
    assert [letter for letter, _ in order] == ["A", "B", "C"]
    assert sorted(system for _, system in order) == ["s1", "s2", "s3"]


def test_blind_order_varies_across_items():
    rng = random.Random(7)
    firsts = {blind_order(["s1", "s2", "s3"], rng)[0][1] for _ in range(50)}
    assert len(firsts) > 1


def test_even_split():
    assert even_split(60, ["b", "a", "c", "d", "e", "f"]) == {g: 10 for g in "abcdef"}
    assert even_split(7, ["x", "y"]) == {"x": 4, "y": 3}


def test_report_main_rows_copies_numbers_unchanged():
    report = load_report()

    def entry(primary, extra=None):
        return {"primary": primary, "primary_ci95": [primary - 1, primary + 1], "aggregate": extra or {}}

    phase4 = {"results": {
        "always_abstain|baseline|qa|test": entry(50.0, {"has_ans_f1": 0.0, "no_ans_accuracy": 100.0}),
        "lead2|baseline|summarization|test": entry(18.18),
        "llama8b_qlora|zero_shot|qa|test": entry(69.69, {"has_ans_f1": 50.59, "no_ans_accuracy": 88.8}),
        "llama8b_qlora|zero_shot|summarization|test": entry(31.76),
        "llama8b_qlora|zero_shot|instruction|test": entry(31.86, {"label_match": 80.6}),
    }}
    phase5 = {"models": {"llama8b_qlora": {"splits": {"test": {"threshold": {
        "token_f1": 71.95, "ci": [69.26, 74.58], "answerable_f1": 61.31, "no_answer_accuracy": 82.6}}}},
        "llama8b_bf16": {"splits": {}}}}
    rows = report.main_rows({"phase3": {"results": {}}, "phase4": phase4}, phase5, "test")
    by_name = {r["system"]: r for r in rows}
    ours = by_name["Llama-3.1-8B + QLoRA (ours), zero-shot"]
    assert (ours["qa_f1"], ours["summ_rougeL"], ours["instr_chrf"], ours["instr_label_match"]) == (69.69, 31.76, 31.86, 80.6)
    assert by_name["Llama-3.1-8B + QLoRA + dev threshold (ours)"]["qa_f1"] == 71.95
    assert by_name["Always abstain (QA) / lead-2 (summaries)"]["summ_rougeL"] == 18.18
    assert "Qwen2.5-1.5B fp16, zero-shot" not in by_name   # systems without results are left out
