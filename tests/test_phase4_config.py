"""Consistency checks for configs/phase4_qlora.yaml (written by the assistant, NOT executed by it).

Pure file checks: no model download, no GPU.
"""

import importlib.util
from pathlib import Path

import yaml

from urdu_assistant.evalsets import TASKS, TRAIN_FILE, model_runs

ROOT = Path(__file__).resolve().parents[1]
P4 = yaml.safe_load((ROOT / "configs" / "phase4_qlora.yaml").read_text(encoding="utf-8"))
P3 = yaml.safe_load((ROOT / "configs" / "phase3_baselines.yaml").read_text(encoding="utf-8"))
LLAMA_REV = P3["models"]["llama8b"]["revision"]


def load_score_script():
    spec = importlib.util.spec_from_file_location("score_phase3", ROOT / "scripts" / "score_phase3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prompts_budgets_and_template_date_identical_to_phase3():
    # Training and evaluation must use exactly the Phase 3 zero-shot prompts.
    assert P4["prompts"] == P3["prompts"]
    assert P4["budgets"] == P3["budgets"]
    assert P4["chat_template_date"] == P3["chat_template_date"]
    assert P4["data_manifest"] == P3["data_manifest"] and P4["frozen_manifest"] == P3["frozen_manifest"]
    assert P4["decoding"]["temperature"] == 0.0


def test_same_base_revision_everywhere():
    assert P4["training"]["base"]["revision"] == LLAMA_REV
    for key, spec in P4["models"].items():
        assert spec["repo_id"] == "meta-llama/Llama-3.1-8B-Instruct" and spec["revision"] == LLAMA_REV, key
        assert spec["engine"] == "vllm", key


def test_control_and_finetuned_differ_only_by_the_adapter():
    base, tuned = dict(P4["models"]["llama8b_bf16"]), dict(P4["models"]["llama8b_qlora"])
    lora = tuned.pop("lora")
    assert base == tuned
    assert lora["path"].startswith(P4["training"]["adapter_dir"]) and lora["path"].endswith("adapter_best")
    assert lora["max_rank"] >= P4["training"]["lora"]["r"]


def test_training_uses_only_training_files():
    assert set(P4["training"]["train_files"]) == set(TASKS) == set(TRAIN_FILE)
    assert TRAIN_FILE["qa"] == "qa_train_main"  # the 50 % unanswerable mix


def test_pre_registered_hyperparameters():
    t = P4["training"]
    assert t["lora"] == {"r": 16, "alpha": 32, "dropout": 0.05,
                         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
    o = t["optimisation"]
    assert o["learning_rate"] == 2.0e-4 and o["epochs"] == 1
    assert o["per_device_batch_size"] * o["gradient_accumulation"] == 16
    assert t["quantization"]["quant_type"] == "nf4"


def test_eval_runs_and_context_fit():
    runs = model_runs(P4, "llama8b_qlora")
    assert set(runs) == {"zero_shot"}
    assert runs == model_runs(P4, "llama8b_bf16")
    max_len = P4["engines"]["vllm"]["max_model_len"]
    for task in runs["zero_shot"]:
        assert P4["budgets"][task]["input"] + P4["budgets"][task]["output"] <= max_len, task


def test_scores_go_to_a_new_folder():
    assert P4["scores_dir"] != "results_v2/phase3_scores"
    assert P4["output_dir"] != P3["output_dir"]
    assert not P4["training"]["adapter_dir"].startswith(P3["output_dir"])


def test_comparisons_refer_to_existing_systems():
    module = load_score_script()
    family = module.config_comparisons(P4)
    assert len(family) == 8
    refs = {r["name"]: r for r in P4["scoring"]["reference_generations"]}
    baselines = {"always_abstain", "lead2"}
    for a, b, task in family:
        for model, setting in (a, b):
            if model in baselines:
                assert setting == "baseline"
            elif model in refs:
                p3_model = refs[model]["model"]
                assert setting in refs[model]["settings"]
                assert "test" in model_runs(P3, p3_model)[setting][task], (model, setting, task)
            else:
                assert "test" in model_runs(P4, model)[setting][task], (model, setting, task)


def test_phase3_family_unchanged_without_custom_comparisons():
    module = load_score_script()
    assert module.config_comparisons(P3) == module.COMPARISONS and len(module.COMPARISONS) == 12
