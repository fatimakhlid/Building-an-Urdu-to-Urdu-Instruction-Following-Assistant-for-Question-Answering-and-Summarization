#!/usr/bin/env python
"""Phase 3 (local RTX 3050, 4 GB): generate zero-shot and few-shot baseline predictions.

Reads configs/phase3_baselines.yaml, verifies the data hashes, loads each model
ONCE and runs every (setting, task, split) of that model's run plan. Output:

  results_v2/phase3_generations/<model>/<setting>/<task>_<split>.jsonl
  results_v2/phase3_generations/<model>/run_info.json   (versions, GPU, revisions, prompts, timing)

Engines per model come from the config: llama.cpp (GGUF Q4_K_M, partial GPU
offload) for the 8B models, transformers + NF4 for Qwen-1.5B.

Resumable: items already present in an output file are skipped, so re-running
after a crash, a reboot or Ctrl+C continues where it stopped. Each model runs in
its own child process so GPU memory is fully released between models.

Usage:
  python scripts/generate_baselines.py --smoke                     # 5 items per split, separate folder
  python scripts/generate_baselines.py --models qwen1.5b           # one model, its whole plan
  python scripts/generate_baselines.py --models llama8b --settings zero_shot --tasks qa
  python scripts/generate_baselines.py --models alif8b --n-gpu-layers 16   # if VRAM is short
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.data_prep import stable_rng  # noqa: E402
from urdu_assistant.env import describe_environment, recommended_compute_dtype  # noqa: E402
from urdu_assistant.io_utils import read_jsonl, sha256_file, write_json  # noqa: E402
from urdu_assistant.prompts import (  # noqa: E402
    cut_at_stop_strings,
    plan_prompt,
    prompt_style,
    select_qa_exemplars,
    select_summary_exemplars,
    stop_token_ids,
)

SMOKE_ITEMS = 5


def log(message: str) -> None:
    print(message, flush=True)


def load_dotenv_if_present() -> None:
    """Project .env wins over an HF_TOKEN already in the shell (pod templates often set a stale one)."""
    env = PROJECT_ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip('"').strip("'")
    token = os.environ.get("HF_TOKEN", "")
    source = ".env" if env.is_file() and "HF_TOKEN" in env.read_text(encoding="utf-8") else "shell environment"
    log(f"HF_TOKEN: {'set (' + token[:5] + '…, from ' + source + ')' if token.startswith('hf_') else 'MISSING or invalid'}"
        + ("" if token.startswith("hf_") else f" -> create {env} with the line HF_TOKEN=hf_... (gated Llama needs it)"))


def pick(value: str, available, label: str):
    if value == "all":
        return list(available)
    chosen = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [v for v in chosen if v not in available]
    if unknown:
        raise SystemExit(f"Unknown {label}: {unknown}. Available: {list(available)}")
    return chosen


def append_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def done_ids(path: Path) -> set:
    if not path.is_file():
        return set()
    try:
        return {row["id"] for row in read_jsonl(path)}
    except ValueError:
        # a crash can leave a half-written last line: drop it and continue
        lines = path.read_text(encoding="utf-8").splitlines()
        good = []
        for line in lines:
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                break
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good), encoding="utf-8")
        log(f"  repaired {path.name}: kept {len(good)} complete lines")
        return {row["id"] for row in good}


SYSTEM_LIBSTDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"


def _cuda_lib_dirs():
    """lib folders of the CUDA runtime/cuBLAS pip packages that come with PyTorch (nvidia/*/lib)."""
    import site
    dirs = []
    for base in site.getsitepackages():
        for sub in ("cuda_runtime", "cublas"):
            lib = Path(base) / "nvidia" / sub / "lib"
            if lib.is_dir():
                dirs.append(str(lib))
    return dirs


def ensure_llama_cpp_loads() -> None:
    """Make the llama.cpp CUDA wheel loadable in a conda env, without changing the env:
    * libcudart.so.12 / libcublas.so.12 not found -> add PyTorch's nvidia/*/lib to LD_LIBRARY_PATH;
    * GLIBCXX_3.4.30 not found (old conda libstdc++) -> preload the newer system libstdc++.
    If a fix is needed, the process restarts itself once with the fixed environment."""
    def probe(env):
        return subprocess.run([sys.executable, "-c", "import llama_cpp"], capture_output=True, text=True, env=env)

    result = probe(os.environ)
    if result.returncode == 0:
        return
    if os.environ.get("GROUP12_LLAMA_ENV_FIXED"):
        raise SystemExit("Cannot import llama_cpp even after the automatic fix:\n" + result.stderr[-2000:])
    env = dict(os.environ, GROUP12_LLAMA_ENV_FIXED="1")
    lib_dirs = _cuda_lib_dirs()
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    if Path(SYSTEM_LIBSTDCXX).is_file() and not env.get("LD_PRELOAD"):
        env["LD_PRELOAD"] = SYSTEM_LIBSTDCXX
    if probe(env).returncode == 0:
        log("llama_cpp: restarting with PyTorch's CUDA libraries on LD_LIBRARY_PATH (and the system libstdc++)")
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)
    raise SystemExit("Cannot import llama_cpp:\n" + probe(env).stderr[-2000:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase3_baselines.yaml")
    parser.add_argument("--models", default="all")
    parser.add_argument("--settings", default="all", help="zero_shot, few_shot or all")
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--splits", default="all")
    parser.add_argument("--engine", choices=["hf", "llamacpp", "vllm"], default=None,
                        help="override the per-model engine from the config (rarely needed)")
    parser.add_argument("--n-gpu-layers", type=int, default=None, help="llama.cpp: layers on the GPU (config default 18)")
    parser.add_argument("--hf-batch-size", type=int, default=None, help="transformers engine batch size (config default 4)")
    parser.add_argument("--smoke", action="store_true", help=f"{SMOKE_ITEMS} items per split, separate output folder")
    args = parser.parse_args()

    load_dotenv_if_present()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    # One child process per model: GPU memory (llama.cpp, torch, vLLM) is only reliably
    # released when the process ends.
    models = pick(args.models, config["models"], "models")
    if len(models) > 1:
        status = 0
        for model_key in models:
            argv = [a for a in sys.argv[1:]]
            if "--models" in argv:
                i = argv.index("--models")
                del argv[i : i + 2]
            log(f"\n##### starting child process for {model_key} #####")
            code = subprocess.run([sys.executable, str(Path(__file__).resolve()), *argv, "--models", model_key]).returncode
            if code != 0:
                log(f"##### {model_key} failed with exit code {code}; continuing with the next model #####")
                status = code
        return status

    (model_key,) = models
    spec = config["models"][model_key]
    engine_name = args.engine or spec.get("engine", "hf")
    if engine_name == "llamacpp":
        ensure_llama_cpp_loads()
    engine_cfg = {**config["engines"][engine_name], **(spec.get("engine_options") or {})}
    if args.n_gpu_layers is not None:
        engine_cfg["n_gpu_layers"] = args.n_gpu_layers
    if args.hf_batch_size is not None:
        engine_cfg["batch_size"] = args.hf_batch_size
    output_dir = PROJECT_ROOT / (config["output_dir"] + ("_smoke" if args.smoke else ""))

    environment = describe_environment()
    gpu = environment["gpu"]
    if not gpu.get("torch_installed"):
        raise SystemExit(f"PyTorch is not installed in this Python ({sys.executable}). Wrong environment? "
                         "Run `conda activate astar` (the notebook's kernel) and try again.")
    if not gpu.get("cuda_available"):
        raise SystemExit("No CUDA GPU visible to PyTorch. Check `nvidia-smi` and that the CUDA build of torch is installed.")
    dtype = recommended_compute_dtype(gpu)
    log(f"GPU: {gpu.get('gpu_name')} · {gpu.get('total_vram_gb')} GB ({gpu.get('free_vram_gb')} GB free) · "
        f"dtype {dtype} · engine {engine_name}")
    if engine_name == "vllm" and gpu.get("total_vram_gb", 0) < 20:
        raise SystemExit("vLLM needs a >= 20 GB GPU for these models; use the config's engines (llamacpp / hf).")
    if gpu.get("free_vram_gb", 0) < 3.0:
        log("WARNING: < 3 GB VRAM free. Close other GPU programs (browser with hardware acceleration, games) "
            "or lower --n-gpu-layers.")

    data_manifest, frozen_manifest = evalsets.load_manifests(
        PROJECT_ROOT, config["data_manifest"], config["frozen_manifest"]
    )
    seed = config["seed"]
    exemplars = {
        "qa": select_qa_exemplars(
            evalsets.load_train(PROJECT_ROOT, data_manifest, "qa"), config["few_shot"]["qa"], stable_rng(seed, "fewshot_qa")
        ),
        "summarization": select_summary_exemplars(
            evalsets.load_train(PROJECT_ROOT, data_manifest, "summarization"),
            config["few_shot"]["summarization"],
            stable_rng(seed, "fewshot_summarization"),
        ),
    }
    log("Few-shot exemplars: " + json.dumps({k: [e["id"] for e in v] for k, v in exemplars.items()}))

    runs = evalsets.model_runs(config, model_key)
    settings = pick(args.settings, runs, f"settings for {model_key}")
    tasks_filter = pick(args.tasks, evalsets.TASKS, "tasks")
    splits_filter = None if args.splits == "all" else set(args.splits.split(","))

    from transformers import AutoTokenizer

    from urdu_assistant.generation import (  # GPU-side imports
        download_gguf,
        download_model,
        download_tokenizer,
        generation_eos_ids,
        make_engine,
        resolve_model_revision,
    )

    def pinned(repo_id, requested):
        resolved = resolve_model_revision(repo_id, requested)
        if requested and resolved != requested:
            raise SystemExit(f"{repo_id}: requested {requested} but resolved {resolved}")
        return resolved

    revision = pinned(spec["repo_id"], spec["revision"])
    log(f"\n=== {model_key}: {spec['repo_id']} @ {revision} ({engine_name}) ===")
    started = time.time()
    gguf_info = None
    if engine_name == "llamacpp":
        tokenizer_path = download_tokenizer(spec["repo_id"], revision)
        g = spec["gguf"]
        gguf_revision = pinned(g["repo_id"], g["revision"])
        weights_path = download_gguf(g["repo_id"], gguf_revision, g["file"])
        gguf_info = {**g, "resolved_revision": gguf_revision, "bytes": Path(weights_path).stat().st_size}
    else:
        tokenizer_path = weights_path = download_model(spec["repo_id"], revision)
    log(f"downloads ready in {time.time() - started:.0f}s")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    style = prompt_style(tokenizer, spec.get("prompt_format"))
    stops = stop_token_ids(tokenizer, generation_eos_ids(tokenizer_path))
    special_stops = [t for t in tokenizer.convert_ids_to_tokens(stops) if t]
    stop_strings = list(spec.get("stop_strings") or []) + special_stops
    lora_path, lora_info = None, None
    if spec.get("lora"):  # Phase 4: fine-tuned adapter on top of the base model
        lora_dir = PROJECT_ROOT / spec["lora"]["path"]
        adapter_file = lora_dir / "adapter_model.safetensors"
        if not adapter_file.is_file():
            raise SystemExit(f"LoRA adapter not found: {adapter_file}. Train first: python scripts/finetune_qlora.py")
        lora_path = str(lora_dir)
        lora_info = {**spec["lora"], "adapter_sha256": sha256_file(adapter_file)}
        log(f"LoRA adapter: {lora_dir} (sha256 {lora_info['adapter_sha256'][:12]})")
    engine = make_engine(engine_name, weights_path, dtype, engine_cfg, seed, lora_path,
                         int((spec.get("lora") or {}).get("max_rank", 16)))
    use_logprobs = bool(config["decoding"]["logprobs"]) and engine_name != "llamacpp"

    info_path = output_dir / model_key / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {"runs": {}}
    info.update(
        {
            "config_version": config["version"],
            "model": {k: v for k, v in spec.items() if k != "runs"},
            "resolved_revision": revision,
            "gguf": gguf_info,
            "lora": lora_info,
            "prompt_style": style,
            "stop_token_ids": stops,
            "stop_strings": stop_strings,
            "engine": engine_name,
            "engine_config": {**engine_cfg, **({"n_gpu_layers": engine.n_gpu_layers} if engine_name == "llamacpp" else {})},
            "dtype": dtype,
            "logprobs": use_logprobs,
            "environment": environment,
            "few_shot_exemplar_ids": {k: [e["id"] for e in v] for k, v in exemplars.items()},
            "data_manifest_version": data_manifest["version"],
        }
    )
    if style == "plain":
        log("WARNING: no chat template and no prompt_format in the config; using the generic plain format.")

    for setting in settings:
        for task, splits in runs[setting].items():
            if task not in tasks_filter:
                continue
            shots = exemplars.get(task, []) if setting == "few_shot" else []
            budget = config["budgets"][task]
            for split in splits:
                if splits_filter and split not in splits_filter:
                    continue
                rows = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, task, split)
                if args.smoke:
                    rows = rows[:SMOKE_ITEMS]
                path = evalsets.predictions_path(output_dir, model_key, setting, task, split)
                finished = done_ids(path)
                todo = [r for r in rows if r["id"] not in finished]
                tag = f"{model_key}/{setting}/{task}_{split}"
                if not todo:
                    log(f"[{tag}] complete ({len(rows)} items)")
                    continue
                log(f"[{tag}] {len(todo)} to generate ({len(finished)} already done)")
                plans = [
                    plan_prompt(task, r, config["prompts"], tokenizer, style, budget["input"], shots,
                                config.get("chat_template_date"))
                    for r in todo
                ]
                run_key = f"{setting}/{task}_{split}"
                run_info = info["runs"].setdefault(run_key, {})
                run_info["example_prompt"] = plans[0]["prompt_text"]
                if engine_name == "llamacpp":
                    # the GGUF has its own copy of the tokenizer: check it agrees with the HF one
                    agree = engine.tokenize(plans[0]["prompt_text"], add_bos=(style != "chat")) == plans[0]["prompt_ids"]
                    run_info["gguf_tokenizer_agrees"] = agree
                    if not agree:
                        log("WARNING: GGUF and Hugging Face tokenizers disagree on the first prompt "
                            "(token counts may differ slightly; recorded in run_info.json).")
                t0, out_tokens = time.time(), 0
                step = int(engine_cfg.get("write_every", 64))
                for start in range(0, len(todo), step):
                    chunk_rows, chunk_plans = todo[start : start + step], plans[start : start + step]
                    outputs = engine.generate(
                        [p["prompt_ids"] for p in chunk_plans], budget["output"], stops, use_logprobs,
                        stop_strings=stop_strings,
                    )
                    records = []
                    for row, plan, out in zip(chunk_rows, chunk_plans, outputs):
                        out_tokens += out["n_output_tokens"]
                        text, was_cut = cut_at_stop_strings(out["text"], stop_strings)
                        records.append(
                            {
                                "id": row["id"],
                                "model": model_key,
                                "setting": setting,
                                "task": task,
                                "split": split,
                                "prediction": text.strip(),
                                "n_input_tokens": plan["n_input_tokens"],
                                "input_truncated": plan["input_truncated"],
                                "source_tokens_total": plan["source_tokens_total"],
                                "source_tokens_kept": plan["source_tokens_kept"],
                                "n_output_tokens": out["n_output_tokens"],
                                "finish_reason": "stop" if was_cut else out["finish_reason"],
                                "stop_string_cut": was_cut,
                                "logprob_sum": out["logprob_sum"],
                                "prompt_sha1": plan["prompt_sha1"],
                            }
                        )
                    append_jsonl(path, records)
                    done = start + len(chunk_rows)
                    elapsed = time.time() - t0
                    log(f"[{tag}] {done}/{len(todo)} saved · {elapsed / 60:.1f} min · "
                        f"ETA {elapsed / done * (len(todo) - done) / 60:.0f} min")
                seconds = time.time() - t0
                run_info.update(
                    {"items": len(rows), "generated_now": len(todo), "seconds": round(seconds, 1),
                     "seconds_per_item": round(seconds / len(todo), 2),
                     "output_tokens_per_second": round(out_tokens / max(seconds, 1e-9), 1),
                     "truncated_inputs": sum(p["input_truncated"] for p in plans)}
                )
                write_json(info_path, info)
                log(f"[{tag}] done in {seconds / 60:.1f} min ({out_tokens / max(seconds, 1e-9):.1f} output tok/s)")
    info["model_seconds_total_last_session"] = round(time.time() - started, 1)
    write_json(info_path, info)
    log(f"\nAll requested runs for {model_key} finished. Score with: python scripts/score_phase3.py"
        + ("" if args.config.name == "phase3_baselines.yaml" else f" --config configs/{args.config.name}")
        + (" --smoke" if args.smoke else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
