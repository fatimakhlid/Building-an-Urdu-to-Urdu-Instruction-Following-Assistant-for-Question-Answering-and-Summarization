"""Integration tests on the real repository files (written by the assistant, NOT executed by it).

The most important test here is ``test_v1_strict_reproduces_archived_metrics``:
the shared metric code, run with the historical protocol, must reproduce every
number in results/*/baseline_metrics.json. If it fails, the new code has a bug
(or a dependency version differs) and nothing in Phase 2+ should be trusted.
"""

import json

import pytest

from urdu_assistant import historical
from urdu_assistant.baselines import lead_k
from urdu_assistant.io_utils import prepare_output_dir, sha256_file, verify_frozen_files
from urdu_assistant.metrics import make_rouge_scorer

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def frozen(project_root):
    return historical.load_frozen(project_root)


@pytest.fixture(scope="module")
def scorer_v1():
    return make_rouge_scorer("v1")


def test_frozen_hashes_match_manifest(project_root):
    results = verify_frozen_files(project_root / historical.MANIFEST, project_root)
    assert all(entry["ok"] for entry in results)


def test_manifest_hashes_match_archived_metadata(project_root):
    manifest = json.loads((project_root / historical.MANIFEST).read_text(encoding="utf-8"))
    by_task = {entry["task"]: entry["sha256"] for entry in manifest["files"]}
    for name in historical.HISTORICAL_MODELS:
        report = json.loads((project_root / historical.HISTORICAL_MODELS[name] / "baseline_metrics.json").read_text("utf-8"))
        assert report["evaluation_files"]["qa"]["sha256"] == by_task["qa"]
        assert report["evaluation_files"]["summarization"]["sha256"] == by_task["summarization"]


def test_frozen_qa_composition(frozen):
    rows = frozen["qa"]
    assert len(rows) == 100
    assert sum(row["is_impossible"] for row in rows) == 50
    assert len({row["id"] for row in rows}) == 100
    for row in rows:
        if not row["is_impossible"]:
            start = row["answer_start"]
            assert row["context"][start : start + len(row["answer"])] == row["answer"]


def test_frozen_summary_composition(frozen):
    rows = frozen["summarization"]
    assert len(rows) == 50
    assert len({historical.summary_sample_id(row) for row in rows}) == 50
    assert all(row["text"].strip() and row["summary"].strip() for row in rows)


def test_smoke_ids_are_in_frozen_sets(frozen):
    qa_ids = {row["id"] for row in frozen["qa"]}
    summary_ids = {historical.summary_sample_id(row) for row in frozen["summarization"]}
    assert set(frozen["smoke_ids"]["qa"]) <= qa_ids
    assert set(frozen["smoke_ids"]["summarization"]) <= summary_ids


@pytest.mark.parametrize("name", sorted(historical.HISTORICAL_MODELS))
def test_v1_strict_reproduces_archived_metrics(project_root, frozen, scorer_v1, name):
    run = historical.load_run(project_root, name, frozen)
    recomputed = historical.evaluate_run(run, frozen["smoke_ids"], "v1", "strict", scorer_v1)
    assert historical.parity_mismatches(run, recomputed) == []


def test_headline_numbers_from_mid_report(project_root, frozen, scorer_v1):
    """Table I of the mid report (primary 95/45 slice)."""
    expected = {
        "qwen": (30.53, 34.46, 7.95, 60.42, 18.41),
        "llama": (37.89, 51.57, 57.44, 45.83, 22.89),
        "alif": (6.32, 13.59, 16.84, 10.42, 20.61),
    }
    for name, (em, f1, has_ans, no_ans, rouge_l) in expected.items():
        run = historical.load_run(project_root, name, frozen)
        primary = historical.evaluate_run(run, frozen["smoke_ids"], "v1", "strict", scorer_v1)["excluding_original_smoke"]
        assert primary["qa"]["exact_match"] == pytest.approx(em)
        assert primary["qa"]["token_f1"] == pytest.approx(f1)
        assert primary["qa"]["has_ans_f1"] == pytest.approx(has_ans)
        assert primary["qa"]["no_ans_accuracy"] == pytest.approx(no_ans)
        assert primary["summarization"]["rougeL_f1"] == pytest.approx(rouge_l)
        assert primary["qa"]["always_abstain_em_and_f1"] == pytest.approx(50.53)


def test_roman_pilot_v1_parity(project_root):
    pilot = json.loads((project_root / "prototype" / "pilot_report.json").read_text(encoding="utf-8"))
    rescored = historical.rescore_pilot(pilot, "v1")
    assert historical.pilot_parity_mismatches(pilot, rescored) == []
    assert rescored["summary"]["n"] == 13


def test_roman_pilot_v2_is_not_worse_on_heh_case(project_root):
    pilot = json.loads((project_root / "prototype" / "pilot_report.json").read_text(encoding="utf-8"))
    v1 = {item["id"]: item for item in historical.rescore_pilot(pilot, "v1")["items"]}
    v2 = {item["id"]: item for item in historical.rescore_pilot(pilot, "v2")["items"]}
    assert v1["negation"]["word_edits"] == 1
    assert v2["negation"]["word_edits"] == 0


def test_lead1_defined_for_every_frozen_article(frozen):
    assert all(lead_k(row["text"], 1).strip() for row in frozen["summarization"])


def test_rescoring_never_touches_historical_files(project_root, frozen, scorer_v1):
    paths = [project_root / "frozen" / "uqa_eval_100.jsonl", project_root / "frozen" / "xlsum_urdu_test_50.jsonl"]
    for name, folder in historical.HISTORICAL_MODELS.items():
        paths += [project_root / folder / f for f in ("qa_predictions.jsonl", "summary_predictions.jsonl", "baseline_metrics.json")]
    before = {p: sha256_file(p) for p in paths}
    for name in historical.HISTORICAL_MODELS:
        run = historical.load_run(project_root, name, frozen)
        historical.evaluate_run(run, frozen["smoke_ids"], "v2", "lenient")
    assert {p: sha256_file(p) for p in paths} == before


def test_prepare_output_dir_guards(tmp_path):
    protected = tmp_path / "results"
    protected.mkdir()
    with pytest.raises(PermissionError):
        prepare_output_dir(protected / "new_run", protected=[protected])
    occupied = tmp_path / "out"
    occupied.mkdir()
    (occupied / "file.txt").write_text("x")
    with pytest.raises(FileExistsError):
        prepare_output_dir(occupied)
    assert prepare_output_dir(occupied, overwrite=True) == occupied.resolve()
