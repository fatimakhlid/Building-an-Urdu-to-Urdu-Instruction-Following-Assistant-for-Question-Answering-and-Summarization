#!/usr/bin/env python
"""Phase 4: QLoRA fine-tuning of Llama-3.1-8B-Instruct on the data_v2 multitask mix.

Everything is read from configs/phase4_qlora.yaml (pre-registered in IMPLEMENTATION_LOG.md,
"Phase 4 — amendment phase4_v1"). Needs a >= 20 GB CUDA GPU with bf16 (Ampere or newer).

    python scripts/finetune_qlora.py --smoke      # 20 steps on 64 examples, separate folder: checks + speed
    python scripts/finetune_qlora.py              # full run (resumes automatically from the last checkpoint)

Outputs (adapter_dir in the config, NOT in git):
    checkpoint-*/        Trainer checkpoints (resume)
    adapter_best/        LoRA adapter with the lowest dev loss (used by the evaluation)
    train_info.json      config, data counts, dev-loss curve, best step, timings, environment
Copy of train_info.json + the log go to results_v2/phase4_training/ (small, committed).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml  # noqa: E402

from urdu_assistant import evalsets  # noqa: E402
from urdu_assistant.env import describe_environment  # noqa: E402
from urdu_assistant.io_utils import sha256_file, write_json  # noqa: E402
from urdu_assistant.prompts import prompt_style  # noqa: E402
from urdu_assistant.sft import (  # noqa: E402
    build_example,
    dev_subset,
    end_of_turn_id,
    mix_and_shuffle,
    pad_batch,
    summarise_examples,
)

SMOKE_EXAMPLES, SMOKE_STEPS = 64, 20


def log(message: str) -> None:
    print(message, flush=True)


def load_dotenv_if_present() -> None:
    env = PROJECT_ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip('"').strip("'")  # .env wins
    log("HF_TOKEN: " + ("set" if os.environ.get("HF_TOKEN", "").startswith("hf_") else
                        f"MISSING -> create {env} with HF_TOKEN=hf_..."))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase4_qlora.yaml")
    parser.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps on {SMOKE_EXAMPLES} examples")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="per-device batch; accumulation is adjusted so the effective batch stays the same")
    args = parser.parse_args()
    load_dotenv_if_present()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tcfg, opt = config["training"], config["training"]["optimisation"]
    seed = config["seed"]
    effective_batch = opt["per_device_batch_size"] * opt["gradient_accumulation"]
    batch = args.batch_size or opt["per_device_batch_size"]
    if effective_batch % batch:
        raise SystemExit(f"--batch-size must divide the effective batch {effective_batch}")
    accumulation = effective_batch // batch

    import torch

    environment = describe_environment(("torch", "transformers", "peft", "bitsandbytes", "accelerate"))
    gpu = environment["gpu"]
    if not gpu.get("cuda_available"):
        raise SystemExit("No CUDA GPU visible. Run on the rented GPU (nvidia-smi must show it).")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU has no bf16 support (needs Ampere or newer, e.g. RTX 3090/4090, A5000, A100).")
    if gpu.get("total_vram_gb", 0) < 20:
        raise SystemExit(f"8B QLoRA needs a >= 20 GB GPU; this one has {gpu.get('total_vram_gb')} GB.")
    log(f"GPU: {gpu.get('gpu_name')} · {gpu.get('total_vram_gb')} GB · batch {batch} x accumulation {accumulation}")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    from urdu_assistant.generation import download_model, resolve_model_revision

    base = tcfg["base"]
    revision = resolve_model_revision(base["repo_id"], base["revision"])
    if revision != base["revision"]:
        raise SystemExit(f"{base['repo_id']}: requested {base['revision']} but resolved {revision}")
    t0 = time.time()
    model_path = download_model(base["repo_id"], revision)
    log(f"base model ready in {time.time() - t0:.0f}s: {base['repo_id']} @ {revision}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    style = prompt_style(tokenizer)
    if style != "chat":
        raise SystemExit("Expected a chat template for Llama-3.1-Instruct.")
    eot = end_of_turn_id(tokenizer)
    pad_id = tokenizer.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    if not isinstance(pad_id, int) or pad_id == tokenizer.unk_token_id:
        pad_id = tokenizer.eos_token_id  # padded positions are masked anyway (attention 0, label -100)

    # ------------------------------------------------------------------ data
    data_manifest, _ = evalsets.load_manifests(PROJECT_ROOT, config["data_manifest"], config["frozen_manifest"])
    date = config.get("chat_template_date")
    train_by_task, dev_by_task = {}, {}
    for task in tcfg["train_files"]:
        budget = config["budgets"][task]
        rows = evalsets.load_train(PROJECT_ROOT, data_manifest, task)
        dev_rows = dev_subset(
            evalsets.load_split(PROJECT_ROOT, data_manifest, {}, task, "dev"), tcfg["dev_subset_per_task"], seed
        )
        train_by_task[task] = [build_example(task, r, config["prompts"], tokenizer, style, budget, eot, date) for r in rows]
        dev_by_task[task] = [build_example(task, r, config["prompts"], tokenizer, style, budget, eot, date) for r in dev_rows]
        log(f"{task}: {len(rows)} train / {len(dev_rows)} dev examples")
    train = mix_and_shuffle(train_by_task, seed)
    dev = mix_and_shuffle(dev_by_task, seed)
    if args.smoke:
        train, dev = train[:SMOKE_EXAMPLES], dev[:16]
    data_summary = {"train": summarise_examples(train), "dev": summarise_examples(dev),
                    "first_train_ids": [e["id"] for e in train[:5]]}
    log(json.dumps(data_summary["train"], ensure_ascii=False))

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, examples):
            self.examples = examples

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, i):
            e = self.examples[i]
            return {"input_ids": e["input_ids"], "labels": e["labels"]}

    def collate(features):
        return {k: torch.tensor(v) for k, v in pad_batch(features, pad_id).items()}

    # ------------------------------------------------------------------ model
    q = tcfg["quantization"]
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q["quant_type"],
            bnb_4bit_use_double_quant=q["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]),
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=opt["gradient_checkpointing"])
    lcfg = tcfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=list(lcfg["target_modules"]), bias="none", task_type="CAUSAL_LM",
    ))
    trainable, total = model.get_nb_trainable_parameters()
    log(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f} %)")

    out_dir = PROJECT_ROOT / (tcfg["adapter_dir"] + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    class ProgressCallback(TrainerCallback):
        def __init__(self):
            self.started = None

        def on_train_begin(self, args_, state, control, **kwargs):
            self.started = time.time()

        def on_log(self, args_, state, control, logs=None, **kwargs):
            if not logs or not state.max_steps or not state.global_step:
                return
            elapsed = time.time() - self.started
            done = state.global_step / state.max_steps
            log(f"step {state.global_step}/{state.max_steps} · {elapsed / 60:.1f} min · "
                f"ETA {elapsed / max(done, 1e-9) * (1 - done) / 60:.0f} min · "
                + " · ".join(f"{k} {v:.4g}" for k, v in logs.items() if isinstance(v, (int, float))))

    every = 5 if args.smoke else tcfg["eval_every_steps"]
    # Warm-up as an explicit step count (newer transformers removed ``warmup_ratio``): same 3 %.
    total_steps = SMOKE_STEPS if args.smoke else -(-len(train) // effective_batch) * opt["epochs"]
    warmup_steps = max(1, round(opt["warmup_ratio"] * total_steps))
    log(f"optimiser steps: {total_steps} (warm-up {warmup_steps})")
    arg_values = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accumulation,
        learning_rate=opt["learning_rate"],
        lr_scheduler_type=opt["lr_scheduler"],
        warmup_steps=warmup_steps,
        weight_decay=opt["weight_decay"],
        max_grad_norm=opt["max_grad_norm"],
        optim=opt["optimizer"],
        num_train_epochs=opt["epochs"],
        max_steps=SMOKE_STEPS if args.smoke else -1,
        bf16=True,
        gradient_checkpointing=opt["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if args.smoke else tcfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=every,
        save_strategy="steps",
        save_steps=every,
        save_total_limit=tcfg["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=2,
    )
    import inspect

    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    unknown = sorted(k for k in arg_values if k not in accepted)
    if unknown:
        raise SystemExit(f"This transformers version does not accept: {unknown}. Paste this line to get the fix.")
    training_args = TrainingArguments(**arg_values)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train),
        eval_dataset=ListDataset(dev),
        data_collator=collate,
        callbacks=[ProgressCallback()],
    )

    resume = any(out_dir.glob("checkpoint-*"))
    log(("Resuming from the last checkpoint in " if resume else "Starting fresh in ") + str(out_dir))
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    seconds = time.time() - started

    best_dir = out_dir / "adapter_best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    trainer.save_model(str(best_dir))  # load_best_model_at_end -> the lowest-dev-loss adapter

    history = trainer.state.log_history
    adapter_file = best_dir / "adapter_model.safetensors"
    info = {
        "config_version": config["version"],
        "smoke": args.smoke,
        "base": {**base, "resolved_revision": revision},
        "training_config": tcfg,
        "batch": {"per_device": batch, "accumulation": accumulation, "effective": effective_batch},
        "data": data_summary,
        "data_manifest_version": data_manifest["version"],
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_dev_loss": trainer.state.best_metric,
        "global_steps": trainer.state.global_step,
        "train_loss": result.training_loss,
        "dev_loss_curve": [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in history if "eval_loss" in h],
        "train_loss_curve": [{"step": h["step"], "loss": h["loss"]} for h in history if "loss" in h],
        "seconds": round(seconds, 1),
        "seconds_per_step": round(seconds / max(trainer.state.global_step, 1), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "trainable_parameters": trainable,
        "adapter_sha256": sha256_file(adapter_file) if adapter_file.is_file() else None,
        "environment": environment,
    }
    write_json(out_dir / "train_info.json", info)
    record_dir = PROJECT_ROOT / ("results_v2/phase4_training" + ("_smoke" if args.smoke else ""))
    record_dir.mkdir(parents=True, exist_ok=True)
    write_json(record_dir / "train_info.json", info)

    log(f"\nDone in {seconds / 60:.1f} min ({info['seconds_per_step']} s/step, peak {info['peak_vram_gb']} GB). "
        f"Best dev loss {info['best_dev_loss']} at {info['best_checkpoint']}.\nAdapter: {best_dir}")
    if args.smoke:
        full_steps = -(-12000 // effective_batch)
        log(f"Estimated full run: {full_steps} steps x {info['seconds_per_step']} s ≈ "
            f"{full_steps * info['seconds_per_step'] / 3600:.1f} h (+ dev evaluations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
