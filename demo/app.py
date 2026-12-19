#!/usr/bin/env python
"""Group 12 demo: Urdu QA (with "no answer"), Roman Urdu questions, summaries and instructions.

Uses the trained Phase 4 adapter, the project's own prompts/chat template/budgets (configs/phase4_qlora.yaml)
and, for Roman Urdu, the Phase 6 transliterator (run on the CPU so the GPU keeps its memory for Llama).

Two engines (choose with --engine):
  llamacpp (default, laptop, 4 GB GPU): Q4_K_M GGUF + GGUF adapter, GREEDY decoding = the Phase 4 system in 4-bit.
                                       It is NOT the best experimental system; the UI says so.
  vllm     (rented >= 24 GB GPU): bf16 + PEFT adapter + the Phase 5 confidence threshold (tau from
                                       results_v2/phase5_scores/scores.json) = the best experimental system for QA.

Usage (project root):
  python demo/app.py                         # laptop; open the printed http://127.0.0.1:7860 link
  python demo/app.py --engine vllm --share   # pod; --share prints a public gradio.live link
  python demo/app.py --check                 # no UI: run demo/examples.json once and save the outputs
                                             #   to results_v2/demo/example_outputs_<engine>.jsonl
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

from urdu_assistant.assistant import GREEDY_NOTE, THRESHOLD_NOTE, is_abstention, prepare_input, threshold_decision  # noqa: E402
from urdu_assistant.metrics import NO_ANSWER_URDU  # noqa: E402
from urdu_assistant.prompts import cut_at_stop_strings, plan_prompt, prompt_style, stop_token_ids  # noqa: E402

CONFIG = yaml.safe_load((PROJECT_ROOT / "configs" / "phase4_qlora.yaml").read_text(encoding="utf-8"))
PHASE6 = yaml.safe_load((PROJECT_ROOT / "configs" / "phase6_roman.yaml").read_text(encoding="utf-8"))
PHASE5 = yaml.safe_load((PROJECT_ROOT / "configs" / "phase5_answerability.yaml").read_text(encoding="utf-8"))
EXAMPLES = json.loads((PROJECT_ROOT / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]
SPEC = CONFIG["models"]["llama8b_qlora"]


def load_dotenv() -> None:
    env = PROJECT_ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip("'\"")


def ensure_llama_cpp_loads() -> None:
    """Same automatic library fix as the Phase 3/6 scripts (PyTorch's CUDA libs / system libstdc++)."""
    def probe(env):
        return subprocess.run([sys.executable, "-c", "import llama_cpp"], capture_output=True, text=True, env=env)

    if probe(os.environ).returncode == 0:
        return
    if os.environ.get("GROUP12_LLAMA_ENV_FIXED"):
        raise SystemExit("Cannot import llama_cpp:\n" + probe(os.environ).stderr[-2000:])
    import site
    env = dict(os.environ, GROUP12_LLAMA_ENV_FIXED="1")
    libs = [str(p) for base in site.getsitepackages() for p in Path(base).glob("nvidia/*/lib") if p.is_dir()]
    if libs:
        env["LD_LIBRARY_PATH"] = ":".join(libs + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    libstdcxx = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
    if Path(libstdcxx).is_file() and not env.get("LD_PRELOAD"):
        env["LD_PRELOAD"] = libstdcxx
    if probe(env).returncode == 0:
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)
    raise SystemExit("Cannot import llama_cpp:\n" + probe(env).stderr[-2000:])


class Assistant:
    def __init__(self, engine_name: str, n_gpu_layers: int, n_ctx: int, roman: bool = True):
        from transformers import AutoTokenizer

        from urdu_assistant.generation import (download_gguf, download_model, download_tokenizer, generation_eos_ids,
                                               make_engine)
        from urdu_assistant.io_utils import sha256_file

        self.engine_name = engine_name
        revision = SPEC["revision"]
        if engine_name == "llamacpp":
            cfg = dict(PHASE6["engines"]["llamacpp"], n_gpu_layers=n_gpu_layers, n_ctx=n_ctx)
            tokenizer_path = download_tokenizer(SPEC["repo_id"], revision)
            g = cfg["gguf"]
            weights = download_gguf(g["repo_id"], g["revision"], g["file"])
            adapter = PROJECT_ROOT / cfg["lora_gguf"]
            if not adapter.is_file():
                raise SystemExit(f"Missing {adapter.relative_to(PROJECT_ROOT)}: see GPU_EXECUTION_GUIDE.md, 'Adapter files'.")
            self.n_ctx = n_ctx
            self.tau = None
        else:
            cfg = dict(CONFIG["engines"]["vllm"])
            tokenizer_path = weights = download_model(SPEC["repo_id"], revision)
            adapter = PROJECT_ROOT / SPEC["lora"]["path"]
            if not (adapter / "adapter_model.safetensors").is_file():
                raise SystemExit(f"Missing {adapter.relative_to(PROJECT_ROOT)}/adapter_model.safetensors: see "
                                 "GPU_EXECUTION_GUIDE.md, 'Adapter files'.")
            self.n_ctx = int(cfg["max_model_len"])
            scores = json.loads((PROJECT_ROOT / "results_v2/phase5_scores/scores.json").read_text(encoding="utf-8"))
            self.tau = float(scores["models"]["llama8b_qlora"]["tau"])
        adapter_file = adapter if adapter.is_file() else adapter / "adapter_model.safetensors"
        self.adapter_sha = sha256_file(adapter_file)[:8]
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.style = prompt_style(self.tokenizer, SPEC.get("prompt_format"))
        self.stops = stop_token_ids(self.tokenizer, generation_eos_ids(tokenizer_path))
        self.stop_strings = [t for t in self.tokenizer.convert_ids_to_tokens(self.stops) if t]
        self.abstain_ids = list(self.tokenizer(NO_ANSWER_URDU, add_special_tokens=False)["input_ids"])
        self.engine = make_engine(engine_name, weights, "bfloat16", cfg, CONFIG["seed"], str(adapter),
                                  int(SPEC["lora"].get("max_rank", 16)))
        self.to_urdu = None
        if roman:
            from urdu_assistant.transliteration import ROMAN_TAG, URDU_TAG, Transliterator, roman_to_urdu_mixed

            xl = PHASE6["transliteration"]
            model = Transliterator(xl["tokenizer"], xl["roman_to_urdu"], ROMAN_TAG, URDU_TAG, xl["max_tokens"], device="cpu")
            self.to_urdu = lambda texts: roman_to_urdu_mixed(model, texts, 8)

    def describe(self) -> str:
        mode = THRESHOLD_NOTE if self.tau is not None else GREEDY_NOTE
        return f"{mode} Adapter sha256 {self.adapter_sha}…; engine {self.engine_name}."

    def _plan(self, task: str, row: dict) -> dict:
        budget = CONFIG["budgets"][task]
        input_budget = min(budget["input"], self.n_ctx - budget["output"])  # laptop: smaller context than Phase 4
        return plan_prompt(task, row, CONFIG["prompts"], self.tokenizer, self.style, input_budget, (),
                           CONFIG.get("chat_template_date"))

    def _greedy(self, task: str, plan: dict) -> str:
        out = self.engine.generate([plan["prompt_ids"]], CONFIG["budgets"][task]["output"], self.stops, False,
                                   stop_strings=self.stop_strings)[0]
        return cut_at_stop_strings(out["text"], self.stop_strings)[0].strip()

    def qa(self, context: str, question: str) -> dict:
        t0 = time.time()
        q = prepare_input(question, self.to_urdu)
        plan = self._plan("qa", {"context": context, "question": q["model_input"]})
        if self.tau is None:
            answer = self._greedy("qa", plan)
            result = {"answer": answer, "abstained": is_abstention(answer), "margin": None}
        else:  # Phase 5, exactly as scripts/compute_confidence.py + score_phase5.py
            prompt = plan["prompt_ids"]
            lp_abstain = self.engine.continuation_logprob([prompt], [self.abstain_ids])[0]
            firsts = [c for c in self.engine.first_token_topk([prompt], int(PHASE5["confidence"]["top_k_first_tokens"]))[0]
                      if c["token_id"] not in self.stops]
            conts = self.engine.greedy_tokens([prompt + [c["token_id"]] for c in firsts],
                                              CONFIG["budgets"]["qa"]["output"] - 1, self.stops)
            cands = [{"rank": r, "text": self.tokenizer.decode([c["token_id"]] + o["token_ids"], skip_special_tokens=True).strip(),
                      "lp_seq": c["logprob"] + o["logprob_sum"]} for r, (c, o) in enumerate(zip(firsts, conts), 1)]
            result = threshold_decision(lp_abstain, cands, self.tau)
        return {**q, **result, "context_truncated": plan["input_truncated"], "seconds": round(time.time() - t0, 1)}

    def summarize(self, text: str) -> dict:
        t0 = time.time()
        plan = self._plan("summarization", {"text": text})
        return {"answer": self._greedy("summarization", plan), "context_truncated": plan["input_truncated"],
                "seconds": round(time.time() - t0, 1)}

    def instruct(self, instruction: str) -> dict:
        t0 = time.time()
        q = prepare_input(instruction, self.to_urdu)
        plan = self._plan("instruction", {"instruction": q["model_input"], "input": ""})
        return {**q, "answer": self._greedy("instruction", plan), "context_truncated": plan["input_truncated"],
                "seconds": round(time.time() - t0, 1)}

    def run_example(self, ex: dict) -> dict:
        if ex["task"] == "qa":
            return self.qa(ex["context"], ex["question"])
        if ex["task"] == "summarization":
            return self.summarize(ex["text"])
        return self.instruct(ex["instruction"])


def check(assistant: Assistant) -> None:
    out = PROJECT_ROOT / "results_v2" / "demo" / f"example_outputs_{assistant.engine_name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in EXAMPLES:
            res = assistant.run_example(ex)
            record = {"name": ex["name"], "source_id": ex["source_id"], "mode": assistant.describe(), **res,
                      "reference": ex["reference"], "saved_outputs": ex["saved_outputs"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"\n== {ex['name']} ({res['seconds']} s)")
            if res.get("was_roman"):
                print(f"   Roman -> Urdu: {res['model_input']}")
            print(f"   output:    {res['answer']}\n   reference: {' | '.join(ex['reference'])}")
    print(f"\nSaved to {out.relative_to(PROJECT_ROOT)}")


def build_ui(assistant: Assistant):
    import gradio as gr

    rtl = {"rtl": True}

    def qa_fn(context, question):
        r = assistant.qa(context, question)
        shown = r["model_input"] if r["was_roman"] else "(Urdu input, no conversion)"
        status = "❌ The model says the passage does not answer this question." if r["abstained"] else "✅ Answered from the passage."
        if r.get("margin") is not None:
            status += f"  margin {r['margin']:.2f} vs τ {r['tau']:.2f}"
        if r["context_truncated"]:
            status += "  (passage was shortened to fit the context window)"
        return shown, r["answer"], f"{status}  ·  {r['seconds']} s"

    def sum_fn(text):
        r = assistant.summarize(text)
        return r["answer"], f"{r['seconds']} s" + ("  (article shortened to fit)" if r["context_truncated"] else "")

    def ins_fn(instruction):
        r = assistant.instruct(instruction)
        return (r["model_input"] if r["was_roman"] else "(Urdu input, no conversion)"), r["answer"], f"{r['seconds']} s"

    qa_ex = [[e["context"], e["question"]] for e in EXAMPLES if e["task"] == "qa"]
    with gr.Blocks(title="Group 12 Urdu assistant", css="footer {display: none !important;}") as ui:
        gr.Markdown("## اردو معاون · Urdu assistant (LUMS NLP, Group 12)\n")
        with gr.Tab("سوال جواب · QA"):
            context = gr.Textbox(label="متن (passage)", lines=8, **rtl)
            question = gr.Textbox(label="سوال (question, Urdu or Roman Urdu)", **rtl)
            go = gr.Button("جواب", variant="primary")
            shown = gr.Textbox(label="Question given to the model (after Roman→Urdu conversion)", **rtl)
            answer = gr.Textbox(label="جواب (answer)", **rtl)
            status = gr.Markdown()
            go.click(qa_fn, [context, question], [shown, answer, status])
            gr.Examples(qa_ex, [context, question], label="Examples (test set; 6 is a known failure)")
        with gr.Tab("خلاصہ · Summary"):
            text = gr.Textbox(label="خبر (news article)", lines=12, **rtl)
            go2 = gr.Button("خلاصہ", variant="primary")
            summary, info2 = gr.Textbox(label="خلاصہ (summary)", **rtl), gr.Markdown()
            go2.click(sum_fn, [text], [summary, info2])
            gr.Examples([[e["text"]] for e in EXAMPLES if e["task"] == "summarization"], [text])
        with gr.Tab("ہدایت · Instruction"):
            instr = gr.Textbox(label="ہدایت (instruction, Urdu or Roman Urdu)", lines=3, **rtl)
            go3 = gr.Button("جواب", variant="primary")
            shown3 = gr.Textbox(label="Instruction given to the model", **rtl)
            out3, info3 = gr.Textbox(label="جواب", lines=6, **rtl), gr.Markdown()
            go3.click(ins_fn, [instr], [shown3, out3, info3])
            gr.Examples([[e["instruction"]] for e in EXAMPLES if e["task"] == "instruction"], [instr])
    return ui


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=["llamacpp", "vllm"], default="llamacpp")
    parser.add_argument("--n-gpu-layers", type=int, default=16, help="llamacpp only; lower it if loading runs out of memory")
    parser.add_argument("--n-ctx", type=int, default=4352, help="llamacpp only; 4352 = full summary budget (4096 + 256)")
    parser.add_argument("--no-roman", action="store_true", help="skip loading the transliterator")
    parser.add_argument("--check", action="store_true", help="run demo/examples.json without the UI and save outputs")
    parser.add_argument("--share", action="store_true", help="public gradio.live link (pod)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    load_dotenv()
    if args.engine == "llamacpp":
        ensure_llama_cpp_loads()
    assistant = Assistant(args.engine, args.n_gpu_layers, args.n_ctx, roman=not args.no_roman)
    print(assistant.describe(), flush=True)
    if args.check:
        check(assistant)
        return 0
    build_ui(assistant).launch(server_name="0.0.0.0" if args.share else "127.0.0.1", server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
