#!/usr/bin/env python
"""Phase 5 (C1), GPU part: log-probabilities for the answer/abstain decision.

For every QA item (dev, test, frozen) and each Phase 4 system (fine-tuned and base),
with the SAME prompts, chat template, adapter and vLLM bf16 engine as Phase 4:

  1. lp_abstain  = log P(exact no-answer sentence | prompt)          (teacher-forced)
  2. top-k first answer tokens, each continued greedily to the 48-token budget,
     with the sequence log-probability of every candidate.

Nothing is decided here; scripts/score_phase5.py (CPU) does the threshold, curves and tests.

Output (resumable; items already written are skipped):
  results_v2/phase5_confidence/<model>/qa_<split>.jsonl
  results_v2/phase5_confidence/<model>/run_info.json

Usage (on the GPU pod, after Phase 4; needs the adapter in results_v2/phase4_adapters/...):
  python scripts/compute_confidence.py --smoke        # 5 items per split, separate folder
  python scripts/compute_confidence.py                # both models, all splits (~1 h on a 24-32 GB GPU)
  python scripts/compute_confidence.py --models llama8b_qlora --splits dev
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.env import describe_environment, recommended_compute_dtype  # noqa: E402
from urdu_assistant.io_utils import sha256_file, write_json  # noqa: E402
from urdu_assistant.metrics import NO_ANSWER_URDU  # noqa: E402
from urdu_assistant.prompts import plan_prompt, prompt_style, stop_token_ids  # noqa: E402

SMOKE_ITEMS = 5


def _generation_helpers():
    """Reuse the small helpers of the generation script (.env loading, resumable JSONL)."""
    spec = importlib.util.spec_from_file_location("generate_baselines", PROJECT_ROOT / "scripts" / "generate_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _generation_helpers()
log = gen.log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase5_answerability.yaml")
    parser.add_argument("--models", default="all")
    parser.add_argument("--splits", default="all")
    parser.add_argument("--smoke", action="store_true", help=f"{SMOKE_ITEMS} items per split, separate output folder")
    args = parser.parse_args()

    gen.load_dotenv_if_present()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = yaml.safe_load((PROJECT_ROOT / config["source_config"]).read_text(encoding="utf-8"))

    models = gen.pick(args.models, config["models"], "models")
    if len(models) > 1:  # one child process per model: GPU memory is only freed when a process ends
        status = 0
        for model_key in models:
            argv = list(sys.argv[1:])
            if "--models" in argv:
                i = argv.index("--models")
                del argv[i : i + 2]
            log(f"\n##### starting child process for {model_key} #####")
            code = subprocess.run([sys.executable, str(Path(__file__).resolve()), *argv, "--models", model_key]).returncode
            if code != 0:
                log(f"##### {model_key} failed with exit code {code} #####")
                status = code
        return status

    (model_key,) = models
    spec = source["models"][model_key]
    if spec.get("engine") != "vllm":
        raise SystemExit(f"{model_key}: Phase 5 needs log-probabilities from vLLM (engine in {config['source_config']}).")
    splits = gen.pick(args.splits, config["splits"], "splits")
    output_dir = PROJECT_ROOT / (config["output_dir"] + ("_smoke" if args.smoke else ""))
    top_k = int(config["confidence"]["top_k_first_tokens"])
    step = int(config["confidence"]["write_every"])
    budget = source["budgets"]["qa"]

    environment = describe_environment()
    gpu = environment["gpu"]
    if not gpu.get("cuda_available"):
        raise SystemExit("No CUDA GPU visible to PyTorch. Check `nvidia-smi` and the environment.")
    if gpu.get("total_vram_gb", 0) < 20:
        raise SystemExit("vLLM with Llama-8B in bf16 needs a >= 20 GB GPU (use the rented pod).")
    dtype = recommended_compute_dtype(gpu)
    log(f"GPU: {gpu.get('gpu_name')} · {gpu.get('total_vram_gb')} GB · dtype {dtype}")

    data_manifest, frozen_manifest = evalsets.load_manifests(
        PROJECT_ROOT, source["data_manifest"], source["frozen_manifest"]
    )

    from transformers import AutoTokenizer

    from urdu_assistant.generation import download_model, generation_eos_ids, make_engine, resolve_model_revision

    revision = resolve_model_revision(spec["repo_id"], spec["revision"])
    if revision != spec["revision"]:
        raise SystemExit(f"{spec['repo_id']}: requested {spec['revision']} but resolved {revision}")
    weights_path = download_model(spec["repo_id"], revision)
    tokenizer = AutoTokenizer.from_pretrained(weights_path)
    style = prompt_style(tokenizer, spec.get("prompt_format"))
    stops = stop_token_ids(tokenizer, generation_eos_ids(weights_path))
    abstain_ids = list(tokenizer(NO_ANSWER_URDU, add_special_tokens=False)["input_ids"])

    lora_path, lora_info = None, None
    if spec.get("lora"):
        lora_dir = PROJECT_ROOT / spec["lora"]["path"]
        adapter_file = lora_dir / "adapter_model.safetensors"
        if not adapter_file.is_file():
            raise SystemExit(f"LoRA adapter not found: {adapter_file}. Copy the Phase 4 adapter there first.")
        lora_path = str(lora_dir)
        lora_info = {**spec["lora"], "adapter_sha256": sha256_file(adapter_file)}
        log(f"LoRA adapter: {lora_dir} (sha256 {lora_info['adapter_sha256'][:12]})")
    engine = make_engine("vllm", weights_path, dtype, source["engines"]["vllm"], source["seed"], lora_path,
                         int((spec.get("lora") or {}).get("max_rank", 16)))

    info_path = output_dir / model_key / "run_info.json"
    previous_runs = {}
    if info_path.is_file():  # resumed session: keep the timing of earlier sessions
        import json
        previous_runs = json.loads(info_path.read_text(encoding="utf-8")).get("runs", {})
    info = {
        "config_version": config["version"],
        "source_config_version": source["version"],
        "model": spec,
        "resolved_revision": revision,
        "lora": lora_info,
        "prompt_style": style,
        "stop_token_ids": stops,
        "abstain_token_ids": abstain_ids,
        "top_k_first_tokens": top_k,
        "dtype": dtype,
        "environment": environment,
        "data_manifest_version": data_manifest["version"],
        "runs": previous_runs,
    }
    started = time.time()
    for split in splits:
        rows = evalsets.load_split(PROJECT_ROOT, data_manifest, frozen_manifest, "qa", split)
        if args.smoke:
            rows = rows[:SMOKE_ITEMS]
        path = output_dir / model_key / f"qa_{split}.jsonl"
        finished = gen.done_ids(path)
        todo = [r for r in rows if r["id"] not in finished]
        tag = f"{model_key}/qa_{split}"
        if not todo:
            log(f"[{tag}] complete ({len(rows)} items)")
            continue
        log(f"[{tag}] {len(todo)} to score ({len(finished)} already done)")
        t0 = time.time()
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            plans = [plan_prompt("qa", r, source["prompts"], tokenizer, style, budget["input"], (),
                                 source.get("chat_template_date")) for r in chunk]
            prompts = [p["prompt_ids"] for p in plans]

            lp_abstain = engine.continuation_logprob(prompts, [abstain_ids] * len(prompts))
            firsts = engine.first_token_topk(prompts, top_k)

            # continue every first token that is not itself an end-of-turn token
            jobs = [(i, c) for i, cands in enumerate(firsts) for c in cands if c["token_id"] not in stops]
            conts = engine.greedy_tokens([prompts[i] + [c["token_id"]] for i, c in jobs], budget["output"] - 1, stops)
            by_item = {i: [] for i in range(len(chunk))}
            for (i, c), out in zip(jobs, conts):
                ids = [c["token_id"]] + out["token_ids"]
                by_item[i].append({
                    "token_id": c["token_id"],
                    "lp_first": c["logprob"],
                    "text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    "lp_seq": c["logprob"] + out["logprob_sum"],
                    "n_tokens": len(ids),
                    "finish_reason": out["finish_reason"],
                })
            records = []
            for i, (row, plan) in enumerate(zip(chunk, plans)):
                ranked = sorted(by_item[i], key=lambda c: -c["lp_first"])
                for rank, cand in enumerate(ranked, start=1):
                    cand["rank"] = rank
                eot_first = [c for c in firsts[i] if c["token_id"] in stops]
                records.append({
                    "id": row["id"],
                    "model": model_key,
                    "split": split,
                    "is_impossible": bool(row["is_impossible"]),
                    "lp_abstain": lp_abstain[i],
                    "n_abstain_tokens": len(abstain_ids),
                    "candidates": ranked,
                    "lp_first_end_of_turn": eot_first[0]["logprob"] if eot_first else None,
                    "prompt_sha1": plan["prompt_sha1"],
                })
            gen.append_jsonl(path, records)
            done = start + len(chunk)
            elapsed = time.time() - t0
            log(f"[{tag}] {done}/{len(todo)} saved · {elapsed / 60:.1f} min · "
                f"ETA {elapsed / done * (len(todo) - done) / 60:.0f} min")
        info["runs"][f"qa_{split}"] = {"items": len(rows), "scored_now": len(todo),
                                       "seconds": round(time.time() - t0, 1)}
        write_json(info_path, info)
    info["seconds_total_last_session"] = round(time.time() - started, 1)
    write_json(info_path, info)
    log(f"\n{model_key} done. Score on any machine with: python scripts/score_phase5.py"
        + (" --smoke" if args.smoke else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
