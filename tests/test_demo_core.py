"""Demo logic (Phase 7.6) without models: Roman detection and the Phase 5 decision rule."""

import json
from pathlib import Path

from urdu_assistant.assistant import prepare_input, threshold_decision
from urdu_assistant.metrics import NO_ANSWER_URDU

ROOT = Path(__file__).resolve().parents[1]


def test_prepare_input_converts_only_roman():
    calls = []

    def fake(texts):
        calls.append(texts)
        return ["اردو"]

    assert prepare_input("kya haal hai?", fake) == {"original": "kya haal hai?", "model_input": "اردو", "was_roman": True}
    assert prepare_input("کیا حال ہے؟", fake)["was_roman"] is False
    assert prepare_input("kya haal hai?", None)["model_input"] == "kya haal hai?"
    assert len(calls) == 1


def test_threshold_decision_matches_phase5_rule():
    cands = [{"rank": 1, "text": NO_ANSWER_URDU, "lp_seq": -0.1},
             {"rank": 2, "text": "ویلش", "lp_seq": -2.0}]
    # margin = lp_abstain - lp(best non-abstention) = -0.5 - (-2.0) = 1.5
    assert threshold_decision(-0.5, cands, tau=1.0)["abstained"] is True
    answer = threshold_decision(-0.5, cands, tau=2.0)
    assert answer["abstained"] is False and answer["answer"] == "ویلش" and answer["margin"] == 1.5
    only_abstain = threshold_decision(-0.5, cands[:1], tau=100.0)        # no answer candidate -> +inf margin
    assert only_abstain["abstained"] is True and only_abstain["answer"] == NO_ANSWER_URDU


def test_demo_examples_file():
    examples = json.loads((ROOT / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]
    tasks = [e["task"] for e in examples]
    assert len(examples) >= 6 and {"qa", "summarization", "instruction"} <= set(tasks)
    assert any("FAILURE" in e["note"] for e in examples)
    for e in examples:
        assert e["saved_outputs"] and e["reference"]
        needed = {"qa": ["context", "question"], "summarization": ["text"], "instruction": ["instruction"]}[e["task"]]
        assert all(e.get(k) for k in needed)
