#!/usr/bin/env python
"""Phase 6, step 2: answer the 300 QA items under the 9 question conditions (Urdu / Roman / noisy, direct / pipeline).

Engines:
  --engine llamacpp  (default, LAPTOP RTX 3050 4 GB): Q4_K_M GGUF of the same Llama revision + the Phase 4
                     adapter converted to GGUF (see COLAB_EXECUTION_GUIDE.md, Phase 6). ~3-5 h for 2,700 answers;
                     the 9 conditions of an item share the context prefix, which llama.cpp reuses from its cache.
  --engine vllm      (rented >= 24 GB GPU): bf16 + PEFT adapter, exactly as Phase 4. A few minutes.

Same prompts, chat template and budgets as Phase 4 (read from configs/phase4_qlora.yaml).
Output (resumable; finished (item, condition) pairs are skipped):
  results_v2/phase6_generations/<model>/qa_conditions.jsonl
  results_v2/phase6_generations/<model>/run_info.json

Usage:
  python scripts/generate_roman_qa.py --smoke                 # 3 items x 9 conditions, separate folder
  python scripts/generate_roman_qa.py                         # llama8b_qlora on the laptop
  python scripts/generate_roman_qa.py --n-gpu-layers 16       # if loading runs out of GPU memory
  python scripts/generate_roman_qa.py --engine vllm           # on a rented GPU
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.env import describe_environment, recommended_compute_dtype  # noqa: E402
from urdu_assistant.io_utils import read_jsonl, sha256_file, write_json  # noqa: E402
from urdu_assistant.prompts import cut_at_stop_strings, plan_prompt, prompt_style, stop_token_ids  # noqa: E402
from urdu_assistant.roman import CONDITIONS, question_for  # noqa: E402

SMOKE_ITEMS = 3


def _generation_helpers():
    spec = importlib.util.spec_from_file_location("generate_baselines", PROJECT_ROOT / "scripts" / "generate_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _generation_helpers()
log = gen.log


def ensure_llama_cpp_loads() -> None:
    """Same automatic fix as generate_baselines.py (PyTorch's CUDA libs / system libstdc++), but restarting
    THIS script (the helper there restarts its own file)."""
    import os
    import subprocess

    def probe(env):
        return subprocess.run([sys.executable, "-c", "import llama_cpp"], capture_output=True, text=True, env=env)

    if probe(os.environ).returncode == 0:
        return
    if os.environ.get("GROUP12_LLAMA_ENV_FIXED"):
        raise SystemExit("Cannot import llama_cpp even after the automatic fix:\n" + probe(os.environ).stderr[-2000:])
    env = dict(os.environ, GROUP12_LLAMA_ENV_FIXED="1")
    lib_dirs = gen._cuda_lib_dirs()
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    if Path(gen.SYSTEM_LIBSTDCXX).is_file() and not env.get("LD_PRELOAD"):
        env["LD_PRELOAD"] = gen.SYSTEM_LIBSTDCXX
    if probe(env).returncode == 0:
        log("llama_cpp: restarting with PyTorch's CUDA libraries (and the system libstdc++)")
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)
    raise SystemExit("Cannot import llama_cpp:\n" + probe(env).stderr[-2000:])


def load_items(config: dict) -> list:
    manifest = json.loads((PROJECT_ROOT / config["manifest"]).read_text(encoding="utf-8"))
    entry = manifest["files"]["qa_roman"]
    path = PROJECT_ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise SystemExit(f"{path} does not match its manifest. Do not edit Phase 6 data; rebuild it instead.")
    return read_jsonl(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase6_roman.yaml")
    parser.add_argument("--models", default=None, help="default: the config's models (llama8b_qlora)")
    parser.add_argument("--engine", choices=["llamacpp", "vllm"], default="llamacpp")
    parser.add_argument("--n-gpu-layers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    gen.load_dotenv_if_present()
    if args.engine == "llamacpp":
        ensure_llama_cpp_loads()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = yaml.safe_load((PROJECT_ROOT / config["source_config"]).read_text(encoding="utf-8"))
    models = args.models.split(",") if args.models else list(config["models"])
    if len(models) != 1:
        raise SystemExit("Run one model per call (GPU memory is only freed when the process ends).")
    (model_key,) = models
    spec = source["models"][model_key]
    engine_cfg = dict(config["engines"][args.engine])
    if args.n_gpu_layers is not None:
        engine_cfg["n_gpu_layers"] = args.n_gpu_layers
    output_dir = PROJECT_ROOT / (config["output_dir"] + ("_smoke" if args.smoke else ""))
    budget = source["budgets"]["qa"]

    environment = describe_environment()
    gpu = environment["gpu"]
    if not gpu.get("cuda_available"):
        raise SystemExit("No CUDA GPU visible. Run `conda activate astar` and check `nvidia-smi`.")
    if args.engine == "vllm" and gpu.get("total_vram_gb", 0) < 20:
        raise SystemExit("vLLM needs a >= 20 GB GPU; on the laptop use the default --engine llamacpp.")
    dtype = recommended_compute_dtype(gpu)
    log(f"GPU: {gpu.get('gpu_name')} · {gpu.get('total_vram_gb')} GB · engine {args.engine}")

    items = load_items(config)
    if args.smoke:
        items = items[:SMOKE_ITEMS]
    data_manifest, frozen_manifest = evalsets.load_manifests(PROJECT_ROOT, source["data_manifest"], source["frozen_manifest"])
    rows = {r["id"]: r for r in evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", config["items"]["split"])}

    from transformers import AutoTokenizer

    from urdu_assistant.generation import (download_gguf, download_model, download_tokenizer, generation_eos_ids,
                                           make_engine, resolve_model_revision)

    revision = resolve_model_revision(spec["repo_id"], spec["revision"])
    if revision != spec["revision"]:
        raise SystemExit(f"{spec['repo_id']}: requested {spec['revision']} but resolved {revision}")
    lora_info = None
    if args.engine == "llamacpp":
        tokenizer_path = download_tokenizer(spec["repo_id"], revision)
        g = engine_cfg["gguf"]
        weights_path = download_gguf(g["repo_id"], g["revision"], g["file"])
        lora_path = None
        if spec.get("lora"):
            lora_file = PROJECT_ROOT / engine_cfg["lora_gguf"]
            if not lora_file.is_file():
                raise SystemExit(f"GGUF adapter not found: {lora_file}\nConvert the Phase 4 adapter first "
                                 "(COLAB_EXECUTION_GUIDE.md, Phase 6, step 2).")
            lora_path = str(lora_file)
            lora_info = {"gguf_adapter": engine_cfg["lora_gguf"], "sha256": sha256_file(lora_file),
                         "peft_adapter_sha256_source": None}
            peft_file = PROJECT_ROOT / spec["lora"]["path"] / "adapter_model.safetensors"
            if peft_file.is_file():
                lora_info["peft_adapter_sha256_source"] = sha256_file(peft_file)
    else:
        tokenizer_path = weights_path = download_model(spec["repo_id"], revision)
        lora_path = None
        if spec.get("lora"):
            lora_dir = PROJECT_ROOT / spec["lora"]["path"]
            if not (lora_dir / "adapter_model.safetensors").is_file():
                raise SystemExit(f"LoRA adapter not found in {lora_dir}.")
            lora_path = str(lora_dir)
            lora_info = {"peft_adapter": spec["lora"]["path"], "sha256": sha256_file(lora_dir / "adapter_model.safetensors")}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    style = prompt_style(tokenizer, spec.get("prompt_format"))
    stops = stop_token_ids(tokenizer, generation_eos_ids(tokenizer_path))
    stop_strings = [t for t in tokenizer.convert_ids_to_tokens(stops) if t]
    engine = make_engine(args.engine, weights_path, dtype, engine_cfg, source["seed"], lora_path,
                         int((spec.get("lora") or {}).get("max_rank", 16)))

    path = output_dir / model_key / "qa_conditions.jsonl"
    done = set()
    if path.is_file():
        gen.done_ids(path)  # repairs a half-written last line if needed
        done = {(r["id"], r["condition"]) for r in read_jsonl(path)}
    # item-major order: the 9 prompts of one item share the context prefix (llama.cpp reuses its KV cache)
    jobs = [(item, cond) for item in items for cond in CONDITIONS if (item["id"], cond) not in done]
    log(f"{model_key}: {len(jobs)} answers to generate ({len(done)} already done)")
    info_path = output_dir / model_key / "run_info.json"
    info = {"config_version": config["version"], "source_config_version": source["version"], "model": model_key,
            "resolved_revision": revision, "engine": args.engine,
            "engine_config": {**engine_cfg, **({"n_gpu_layers": engine.n_gpu_layers} if args.engine == "llamacpp" else {})},
            "lora": lora_info, "prompt_style": style, "stop_token_ids": stops, "dtype": dtype,
            "environment": environment, "phase6_manifest_sha256": sha256_file(PROJECT_ROOT / config["manifest"]),
            "conditions": list(CONDITIONS)}
    write_json(info_path, info)

    t0, step = time.time(), int(engine_cfg.get("write_every", 27))
    for start in range(0, len(jobs), step):
        chunk = jobs[start : start + step]
        plans = [plan_prompt("qa", {**rows[item["id"]], "question": question_for(item, cond)}, source["prompts"],
                             tokenizer, style, budget["input"], (), source.get("chat_template_date"))
                 for item, cond in chunk]
        outputs = engine.generate([p["prompt_ids"] for p in plans], budget["output"], stops, False,
                                  stop_strings=stop_strings)
        records = []
        for (item, cond), plan, out in zip(chunk, plans, outputs):
            text, was_cut = cut_at_stop_strings(out["text"], stop_strings)
            records.append({"id": item["id"], "condition": cond, "model": model_key,
                            "question": question_for(item, cond), "prediction": text.strip(),
                            "n_input_tokens": plan["n_input_tokens"], "input_truncated": plan["input_truncated"],
                            "n_output_tokens": out["n_output_tokens"],
                            "finish_reason": "stop" if was_cut else out["finish_reason"],
                            "prompt_sha1": plan["prompt_sha1"]})
        gen.append_jsonl(path, records)
        n = start + len(chunk)
        elapsed = time.time() - t0
        log(f"[{model_key}] {n}/{len(jobs)} saved · {elapsed / 60:.1f} min · ETA {elapsed / n * (len(jobs) - n) / 60:.0f} min")
    info["seconds_last_session"] = round(time.time() - t0, 1)
    info["generated_last_session"] = len(jobs)
    write_json(info_path, info)
    log(f"\nDone. Score with: python scripts/score_phase6.py{' --smoke' if args.smoke else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
