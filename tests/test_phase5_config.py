"""Consistency checks for configs/phase5_answerability.yaml (written by the assistant, NOT executed by it).

Pure file checks: no model, no GPU.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "phase5_answerability.yaml").read_text(encoding="utf-8"))
SOURCE = yaml.safe_load((ROOT / CONFIG["source_config"]).read_text(encoding="utf-8"))


def test_reuses_the_phase4_systems_and_engine():
    assert CONFIG["source_config"] == "configs/phase4_qlora.yaml"
    for model in CONFIG["models"]:
        assert model in SOURCE["models"], model
        assert SOURCE["models"][model]["engine"] == "vllm", "log-probabilities need vLLM"
    assert SOURCE["models"]["llama8b_qlora"].get("lora"), "the fine-tuned system must carry the adapter"


def test_threshold_is_chosen_on_dev_and_results_need_test():
    assert CONFIG["decision"]["select_on"] == "dev"
    assert {"dev", "test"} <= set(CONFIG["splits"])
    assert set(CONFIG["splits"]) <= set(SOURCE["runs"]["zero_shot"]["qa"]), "Phase 4 greedy outputs must exist"


def test_outputs_are_separate_from_earlier_phases():
    for key in ("output_dir", "scores_dir"):
        assert "phase5" in CONFIG[key]
        assert CONFIG[key] not in (SOURCE["output_dir"], SOURCE["scores_dir"])


def test_comparisons_are_valid_and_three():
    assert len(CONFIG["comparisons"]) == 3
    for pair in CONFIG["comparisons"]:
        for system in pair:
            model, decision = system.split("/")
            assert model in CONFIG["models"] and decision in ("greedy", "threshold")


def test_confidence_settings():
    assert CONFIG["confidence"]["top_k_first_tokens"] >= 2
    assert CONFIG["calibration"]["ece_bins"] == 10
