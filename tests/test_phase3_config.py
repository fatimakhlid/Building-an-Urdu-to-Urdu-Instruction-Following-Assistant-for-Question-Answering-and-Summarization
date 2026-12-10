"""Consistency checks for configs/phase3_baselines.yaml (written by the assistant, NOT executed by it).

Pure file checks: no model download, no GPU.
"""

import importlib.util
from pathlib import Path

import yaml

from urdu_assistant.evalsets import TASKS, model_runs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "phase3_baselines.yaml").read_text(encoding="utf-8"))


def load_score_script():
    spec = importlib.util.spec_from_file_location("score_phase3", ROOT / "scripts" / "score_phase3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_model_has_a_valid_engine_and_pinned_revisions():
    for key, spec in CONFIG["models"].items():
        assert spec["engine"] in CONFIG["engines"], key
        assert spec["revision"], f"{key}: revision must be pinned"
        if spec["engine"] == "llamacpp":
            gguf = spec["gguf"]
            assert gguf["revision"] and gguf["file"].endswith(".gguf"), key


def test_model_runs_override_and_fallback():
    assert model_runs(CONFIG, "qwen1.5b") == CONFIG["runs"]
    runs_8b = model_runs(CONFIG, "llama8b")
    assert runs_8b == model_runs(CONFIG, "alif8b")
    assert "summarization" not in runs_8b["few_shot"]
    for runs in (CONFIG["runs"], runs_8b):
        for setting, by_task in runs.items():
            assert setting in ("zero_shot", "few_shot")
            for task, splits in by_task.items():
                assert task in TASKS and set(splits) <= {"test", "dev", "frozen"}
                if setting == "few_shot":
                    assert "frozen" not in splits


def test_llamacpp_context_fits_the_largest_8b_prompt():
    n_ctx = CONFIG["engines"]["llamacpp"]["n_ctx"]
    budgets = CONFIG["budgets"]
    runs_8b = model_runs(CONFIG, "llama8b")
    for setting, by_task in runs_8b.items():
        for task in by_task:
            exemplar_margin = 1500 if setting == "few_shot" else 0
            if setting == "few_shot" and task == "qa":
                exemplar_margin = 1600  # 4 contexts <= 120 words (~375 Llama-3 tokens each)
            needed = budgets[task]["input"] + budgets[task]["output"] + exemplar_margin
            assert needed <= n_ctx, (setting, task, needed, n_ctx)


def test_alif_uses_its_training_template():
    alif = CONFIG["models"]["alif8b"]
    assert alif["prompt_format"] == "alpaca"
    assert "### Input:" in alif["stop_strings"]


def test_comparisons_refer_to_planned_runs_and_keep_family_size():
    module = load_score_script()
    assert len(module.COMPARISONS) == 12
    baselines = {("always_abstain", "baseline"), ("lead2", "baseline")}
    for a, b, task in module.COMPARISONS:
        for model, setting in (a, b):
            if (model, setting) in baselines:
                continue
            assert "test" in model_runs(CONFIG, model)[setting][task], (model, setting, task)


def test_qwen_runs_in_16_bit_like_the_historical_run():
    qwen = CONFIG["models"]["qwen1.5b"]
    assert qwen["engine"] == "llamacpp" and qwen["gguf"]["file"].endswith("fp16.gguf")


def test_qwen_context_fits_few_shot_summaries():
    n_ctx = {**CONFIG["engines"]["llamacpp"], **CONFIG["models"]["qwen1.5b"]["engine_options"]}["n_ctx"]
    budget = CONFIG["budgets"]["summarization"]
    assert "summarization" in model_runs(CONFIG, "qwen1.5b")["few_shot"]
    assert budget["input"] + budget["output"] + 1500 <= n_ctx


def test_score_task_reports_strict_primary_and_variant_separately():
    from urdu_assistant.metrics import NO_ANSWER_VARIANT_URDU

    module = load_score_script()
    rows = [{"id": "u", "is_impossible": True, "answers": [], "answer": ""}]
    preds = [{"prediction": NO_ANSWER_VARIANT_URDU}]
    aggregate, items, extra = module.score_task("qa", rows, preds, None, None)
    assert aggregate["token_f1"] == 0.0 and items[0]["token_f1"] == 0.0   # primary: strict, unchanged
    assert extra["lenient"]["token_f1"] == 0.0
    assert extra["abstention_variant"]["token_f1"] == 100.0
    assert extra["_variant_items"][0]["abstained"]
