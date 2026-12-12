"""Text generation engines (imported lazily by the generation script; never used by tests).

Engines take token-ID prompts and return, per prompt:
``{"text", "n_output_tokens", "finish_reason", "logprob_sum"}``.

* ``LlamaCppEngine`` (8B models on a 4 GB laptop GPU): GGUF Q4_K_M weights through
  llama-cpp-python, with only part of the layers on the GPU (the rest on the CPU).
  One prompt at a time; consecutive prompts reuse their common prefix (system prompt,
  few-shot exemplars) from the KV cache. No log-probabilities (``logprob_sum`` = None).
* ``HFEngine``: plain ``transformers`` greedy generation in length-sorted batches,
  optionally with 4-bit NF4 weights (bitsandbytes) - the same loading path the
  Phase 4 QLoRA models are evaluated with. Batch halving on out-of-memory.
* ``VLLMEngine``: for large GPUs only (not used on the RTX 3050). Phase 4: optional LoRA
  adapter applied on the bf16 base (``lora_path``), the same engine for base and fine-tuned model.
  ``HFEngine`` accepts the same ``lora_path`` (PEFT) as a slower fallback.

All use greedy decoding, so outputs are deterministic up to floating-point
non-associativity in GPU kernels (documented limitation).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence


def resolve_model_revision(repo_id: str, revision: Optional[str]) -> str:
    """Commit SHA for ``revision`` (or the current main), via the Hub API."""
    from huggingface_hub import HfApi

    from .data_sources import hf_token

    return HfApi().model_info(repo_id, revision=revision, token=hf_token()).sha


def download_model(repo_id: str, revision: str) -> str:
    """Download weights + tokenizer once into the HF cache; returns the local path."""
    from huggingface_hub import snapshot_download

    from .data_sources import hf_token

    return snapshot_download(
        repo_id,
        revision=revision,
        token=hf_token(),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.jinja"],
    )


TOKENIZER_PATTERNS = ["*.json", "*.model", "*.txt", "*.tiktoken", "*.jinja"]


def download_tokenizer(repo_id: str, revision: str) -> str:
    """Tokenizer, chat template and generation config only (no weights)."""
    from huggingface_hub import snapshot_download

    from .data_sources import hf_token

    return snapshot_download(repo_id, revision=revision, token=hf_token(), allow_patterns=TOKENIZER_PATTERNS)


def download_gguf(repo_id: str, revision: str, filename: str) -> str:
    """One GGUF file at a pinned commit; returns its local path."""
    from huggingface_hub import hf_hub_download

    from .data_sources import hf_token

    return hf_hub_download(repo_id, filename, revision=revision, token=hf_token())


def generation_eos_ids(local_path: str) -> List[int]:
    try:
        from transformers import GenerationConfig

        eos = GenerationConfig.from_pretrained(local_path).eos_token_id
    except Exception:
        return []
    if eos is None:
        return []
    return [eos] if isinstance(eos, int) else list(eos)


class VLLMEngine:
    name = "vllm"

    def __init__(self, local_path: str, dtype: str, max_model_len: int, gpu_memory_utilization: float, seed: int,
                 lora_path: Optional[str] = None, max_lora_rank: int = 16):
        from vllm import LLM

        lora_kwargs = {"enable_lora": True, "max_lora_rank": max_lora_rank, "max_loras": 1} if lora_path else {}
        self.llm = LLM(
            model=local_path,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            trust_remote_code=False,
            **lora_kwargs,
        )
        self.lora_request = None
        if lora_path:
            from vllm.lora.request import LoRARequest

            self.lora_request = LoRARequest("phase4_adapter", 1, lora_path)

    def generate(
        self, prompts: Sequence[List[int]], max_new_tokens: int, stop_ids: Sequence[int], logprobs: bool,
        stop_strings: Sequence[str] = (),
    ) -> List[Dict]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            stop_token_ids=list(stop_ids),
            logprobs=1 if logprobs else None,
            skip_special_tokens=True,
        )
        outputs = self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], params, use_tqdm=True,
                                    lora_request=self.lora_request)
        results = []
        for output in outputs:
            completion = output.outputs[0]
            logprob_sum = None
            if logprobs and completion.logprobs:
                logprob_sum = 0.0
                for token_id, candidates in zip(completion.token_ids, completion.logprobs):
                    entry = candidates.get(token_id) if candidates else None
                    if entry is not None and token_id not in stop_ids:
                        logprob_sum += float(entry.logprob)
            n_tokens = sum(1 for t in completion.token_ids if t not in stop_ids)
            results.append(
                {
                    "text": completion.text,
                    "n_output_tokens": n_tokens,
                    "finish_reason": "length" if completion.finish_reason == "length" else "stop",
                    "logprob_sum": logprob_sum,
                }
            )
        return results

    # --- Phase 5 (confidence scores). Greedy everywhere; log-probs are the model's own. ---
    def _run(self, prompts: Sequence[List[int]], params) -> list:
        return self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], params, use_tqdm=True,
                                 lora_request=self.lora_request)

    def first_token_topk(self, prompts: Sequence[List[int]], k: int) -> List[List[Dict]]:
        """Per prompt: the ``k`` most likely first answer tokens, ``[{"token_id", "logprob"}]``, best first."""
        from vllm import SamplingParams

        outputs = self._run(prompts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=k))
        results = []
        for output in outputs:
            candidates = output.outputs[0].logprobs[0]  # {token_id: Logprob}
            ranked = sorted(((int(t), float(lp.logprob)) for t, lp in candidates.items()), key=lambda x: -x[1])[:k]
            results.append([{"token_id": t, "logprob": lp} for t, lp in ranked])
        return results

    def continuation_logprob(self, prompts: Sequence[List[int]], continuations: Sequence[List[int]]) -> List[float]:
        """Teacher-forced log P(continuation | prompt): sum of the prompt log-probs of the appended tokens."""
        from vllm import SamplingParams

        joined = [list(p) + list(c) for p, c in zip(prompts, continuations)]
        outputs = self._run(joined, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1))
        results = []
        for output, ids, cont in zip(outputs, joined, continuations):
            entries = output.prompt_logprobs
            total = 0.0
            for position in range(len(ids) - len(cont), len(ids)):
                total += float(entries[position][ids[position]].logprob)
            results.append(total)
        return results

    def greedy_tokens(self, prompts: Sequence[List[int]], max_new_tokens: int, stop_ids: Sequence[int]) -> List[Dict]:
        """Greedy continuation with its token IDs and log-prob sum (stop tokens excluded from both)."""
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop_token_ids=list(stop_ids), logprobs=1)
        results = []
        for output in self._run(prompts, params):
            completion = output.outputs[0]
            ids, total = [], 0.0
            for token_id, candidates in zip(completion.token_ids, completion.logprobs or []):
                if token_id in stop_ids:
                    continue
                ids.append(int(token_id))
                total += float(candidates[token_id].logprob)
            results.append({"token_ids": ids, "logprob_sum": total,
                            "finish_reason": "length" if completion.finish_reason == "length" else "stop"})
        return results


class LlamaCppEngine:
    name = "llamacpp"

    def __init__(self, gguf_path: str, cfg: Dict, seed: int):
        try:
            import torch  # noqa: F401  (loads the CUDA runtime libraries the llama.cpp wheel links against)
        except ImportError:
            pass
        from llama_cpp import Llama, llama_supports_gpu_offload

        if not llama_supports_gpu_offload():
            raise SystemExit(
                "llama-cpp-python was installed WITHOUT CUDA support, so the 8B model would run on the CPU only "
                "(~10x slower). Reinstall the CUDA wheel (see COLAB_EXECUTION_GUIDE.md, Phase 3)."
            )
        self.n_ctx = int(cfg["n_ctx"])
        layers = int(cfg["n_gpu_layers"])
        while True:
            try:
                self.llm = Llama(
                    model_path=gguf_path,
                    n_gpu_layers=layers,
                    n_ctx=self.n_ctx,
                    n_batch=int(cfg.get("n_batch", 512)),
                    n_threads=cfg.get("n_threads"),
                    flash_attn=bool(cfg.get("flash_attn", True)),
                    seed=seed,
                    logits_all=False,
                    verbose=bool(cfg.get("verbose", False)),
                    **({"lora_path": cfg["lora_path"]} if cfg.get("lora_path") else {}),  # Phase 6: GGUF adapter
                )
                break
            except (ValueError, RuntimeError) as error:  # usually: CUDA buffer allocation failed
                if layers <= 0:
                    raise
                layers = max(0, layers - 2)
                print(f"[llamacpp] load failed ({error}); retrying with n_gpu_layers={layers}", flush=True)
        self.n_gpu_layers = layers
        print(f"[llamacpp] n_gpu_layers={layers} n_ctx={self.n_ctx}", flush=True)

    def tokenize(self, text: str, add_bos: bool) -> List[int]:
        return list(self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=True))

    def generate(self, prompts, max_new_tokens, stop_ids, logprobs, stop_strings=()):
        results = []
        started = time.time()
        for i, prompt in enumerate(prompts, 1):
            if len(prompt) + max_new_tokens > self.n_ctx:
                raise ValueError(
                    f"Prompt of {len(prompt)} tokens + {max_new_tokens} output tokens exceeds n_ctx={self.n_ctx}. "
                    "Raise engines.llamacpp.n_ctx in the config."
                )
            out = self.llm.create_completion(
                prompt=list(prompt),
                max_tokens=max_new_tokens,
                temperature=0.0,      # greedy
                top_k=1,
                top_p=1.0,
                min_p=0.0,
                repeat_penalty=1.0,   # llama.cpp default is 1.1; 1.0 = plain greedy like the other engines
                stop=list(stop_strings) or None,
            )
            choice = out["choices"][0]
            results.append(
                {
                    "text": choice["text"],
                    "n_output_tokens": int(out["usage"]["completion_tokens"]),
                    "finish_reason": "length" if choice.get("finish_reason") == "length" else "stop",
                    "logprob_sum": None,
                }
            )
            if i % 10 == 0 or i == len(prompts):
                rate = (time.time() - started) / i
                print(f"  [llamacpp] {i}/{len(prompts)} · {rate:.1f}s/item · chunk ETA {rate * (len(prompts) - i) / 60:.0f} min",
                      flush=True)
        return results


class HFEngine:
    name = "hf"

    def __init__(self, local_path: str, dtype: str, batch_size: int = 8, quantization: Optional[str] = None,
                 lora_path: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(local_path)
        kwargs = {}
        if quantization == "nf4":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=getattr(torch, dtype),
            )
        elif quantization:
            raise ValueError(f"Unknown quantization {quantization!r} (use nf4 or null)")
        self.model = AutoModelForCausalLM.from_pretrained(
            local_path, dtype=getattr(torch, dtype), device_map={"": 0}, attn_implementation="sdpa", **kwargs
        )
        if lora_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.batch_size = batch_size

    def _batch(self, prompts, max_new_tokens, stop_ids, logprobs):
        torch = self.torch
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):  # left padding
            input_ids[i, width - len(p) :] = torch.tensor(p)
            attention[i, width - len(p) :] = 1
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids.to(self.model.device),
                attention_mask=attention.to(self.model.device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=list(stop_ids),
                pad_token_id=self.pad_id,
                output_scores=logprobs,
                return_dict_in_generate=True,
            )
        scores = None
        if logprobs:
            scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True).cpu()
        results = []
        for i in range(len(prompts)):
            generated = out.sequences[i, width:].tolist()
            n, finish = len(generated), "length"
            for j, token in enumerate(generated):
                if token in stop_ids:
                    n, finish = j, "stop"
                    break
            text = self.tokenizer.decode(generated[:n], skip_special_tokens=True)
            logprob_sum = float(scores[i, :n].sum()) if scores is not None else None
            results.append({"text": text, "n_output_tokens": n, "finish_reason": finish, "logprob_sum": logprob_sum})
        return results

    def generate(self, prompts, max_new_tokens, stop_ids, logprobs, stop_strings=()):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: List[Optional[Dict]] = [None] * len(prompts)
        start, size = 0, self.batch_size
        while start < len(order):
            chunk = order[start : start + size]
            try:
                outputs = self._batch([prompts[i] for i in chunk], max_new_tokens, stop_ids, logprobs)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"[hf] out of memory; batch size -> {size}", flush=True)
                continue
            for i, result in zip(chunk, outputs):
                results[i] = result
            start += len(chunk)
        return results


def make_engine(name: str, weights_path: str, dtype: str, engine_cfg: Dict, seed: int,
                lora_path: Optional[str] = None, max_lora_rank: int = 16):
    """``weights_path``: HF snapshot folder (hf, vllm) or a .gguf file (llamacpp).
    ``lora_path``: optional PEFT adapter folder (vllm, hf) or a GGUF LoRA file (llamacpp, Phase 6)."""
    started = time.time()
    if name == "vllm":
        engine = VLLMEngine(
            weights_path, dtype, engine_cfg["max_model_len"], engine_cfg["gpu_memory_utilization"], seed,
            lora_path, max_lora_rank,
        )
    elif name == "hf":
        engine = HFEngine(weights_path, dtype, int(engine_cfg.get("batch_size", 4)), engine_cfg.get("quantization"),
                          lora_path)
    elif name == "llamacpp":
        if lora_path and not str(lora_path).endswith(".gguf"):
            raise ValueError("llama.cpp needs the LoRA adapter converted to GGUF (see COLAB_EXECUTION_GUIDE.md, Phase 6).")
        engine = LlamaCppEngine(weights_path, {**engine_cfg, **({"lora_path": str(lora_path)} if lora_path else {})}, seed)
    else:
        raise ValueError(f"Unknown engine {name!r}")
    print(f"[{name}] model loaded in {time.time() - started:.0f}s", flush=True)
    return engine
