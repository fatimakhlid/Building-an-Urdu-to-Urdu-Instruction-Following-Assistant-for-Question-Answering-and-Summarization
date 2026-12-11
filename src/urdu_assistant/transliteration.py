"""Phase 6: M2M100 Roman Urdu <-> Urdu transliterators (Butt, Varanasi & Neumann, LoResMT 2025).

Same calling convention as the midterm prototype (prototype/roman_urdu_executed.ipynb):
input = [source language tag, tokens..., </s>], ``forced_bos_token_id`` = target language tag,
greedy decoding. The models are small (418 M parameters): fp16 on the laptop GPU, or fp32 on the CPU.
Imported lazily by the Phase 6 scripts; never by the tests.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .roman import map_punctuation_to_urdu, split_script_runs

ROMAN_TAG, URDU_TAG = "__roman-ur__", "__ur__"


class Transliterator:
    def __init__(self, tokenizer_spec: Dict, model_spec: Dict, source_tag: str, target_tag: str,
                 max_tokens: int = 256, device: str | None = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, M2M100Tokenizer

        from .data_sources import hf_token

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = M2M100Tokenizer.from_pretrained(tokenizer_spec["repo_id"], revision=tokenizer_spec["revision"],
                                                         token=hf_token())
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_spec["repo_id"], revision=model_spec["revision"],
                                                           torch_dtype=dtype, token=hf_token()).to(self.device).eval()
        self.source_id = self.tokenizer.convert_tokens_to_ids(source_tag)
        self.target_id = self.tokenizer.convert_tokens_to_ids(target_tag)
        if max(self.source_id, self.target_id) >= self.model.config.vocab_size:
            raise RuntimeError("Transliteration checkpoint and tokenizer do not match (language tags missing).")
        self.max_tokens = max_tokens

    def __call__(self, texts: Sequence[str], batch_size: int = 16) -> List[Dict]:
        """Greedy transliteration; per text ``{"text", "hit_limit", "input_cut"}``."""
        torch = self.torch
        eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id
        results: List[Dict] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            ids, cut = [], []
            for text in batch:
                tokens = self.tokenizer.encode(text.strip(), add_special_tokens=False)
                cut.append(len(tokens) > self.max_tokens - 2)
                ids.append([self.source_id, *tokens[: self.max_tokens - 2], eos])
            width = max(len(x) for x in ids)
            input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=self.device)
            attention = (input_ids != pad).long()
            with torch.inference_mode():
                out = self.model.generate(input_ids=input_ids, attention_mask=attention,
                                          forced_bos_token_id=self.target_id, max_new_tokens=self.max_tokens,
                                          do_sample=False, num_beams=1)
            for row, was_cut in zip(out.tolist(), cut):
                row = row[1:]  # decoder start token
                ended = eos in row
                text = self.tokenizer.decode(row, skip_special_tokens=True).strip()
                results.append({"text": text, "hit_limit": not ended, "input_cut": was_cut})
        return results


def roman_to_urdu_mixed(transliterator: Transliterator, texts: Sequence[str], batch_size: int = 16) -> List[str]:
    """Pipeline input step: transliterate only the Latin runs of each text, keep Urdu-script runs,
    then map punctuation. A fully Roman question is one Latin run (transliterated as a whole)."""
    plans = [split_script_runs(t) for t in texts]
    latin = [seg.strip() for runs in plans for is_latin, seg in runs if is_latin and seg.strip()]
    converted = iter(r["text"] for r in transliterator(latin, batch_size)) if latin else iter(())
    outputs = []
    for runs in plans:
        parts = []
        for is_latin, seg in runs:
            if is_latin and seg.strip():
                lead, trail = seg[: len(seg) - len(seg.lstrip())], seg[len(seg.rstrip()):]
                parts.append(lead + next(converted) + trail)
            else:
                parts.append(seg)
        outputs.append(map_punctuation_to_urdu("".join(parts)).strip())
    return outputs
