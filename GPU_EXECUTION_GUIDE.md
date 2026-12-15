# GPU execution guide (final demo)

All experiments are finished. The only GPU work left is the **demo**. Two ways to run it:

| | Laptop (RTX 3050, 4 GB) | Rented GPU (recommended: **RTX A5000 24 GB, $0.27/h**) |
|---|---|---|
| Command | `python demo/app.py` | `python demo/app.py --engine vllm --share` |
| Model | Q4_K_M GGUF + GGUF adapter, greedy | bf16 + PEFT adapter + Phase 5 threshold |
| Matches | the Phase 4 fine-tuned system, in 4-bit (as in Phase 6) | **the best experimental system** (QA F1 71.95) |
| Speed | QA 5–30 s, summary ~1–2 min | a few seconds |
| Cost | free | about $0.30–0.60 for one session |

Use the laptop for the live presentation if the room has no reliable internet. Rent a GPU once to record
the best system (backup video) and to save `--check` outputs. **Say in the presentation which one is running**
(the UI prints it at the top).

Any 24 GB card works (A5000, 3090, 4090). 48 GB cards (A40, A6000) work too but are unnecessary.
Do not use cards older than Ampere (no bf16).

## Adapter files (needed for both)

The trained adapter is not in git (GitHub's 100 MB limit). It is on the laptop of the team member who ran Phase 6:

| File | Where (laptop) | SHA-256 starts with |
|---|---|---|
| PEFT adapter folder `adapter_best/` (`adapter_config.json`, `adapter_model.safetensors`, `README.md`, `training_args.bin`) | `results_v2/phase4_adapters/llama8b_qlora/adapter_best/` (also `~/Downloads/adapter_best.zip`) | `b0e582d1` (`adapter_model.safetensors`) |
| GGUF adapter (laptop demo only) | `results_v2/phase6_lora_gguf/llama8b_qlora_adapter_f16.gguf` | `2a285dc5` |

To share with a teammate: upload `adapter_best.zip` (168 MB) to a private Google Drive folder. The receiver
unzips it and checks the hash:
```bash
mkdir -p results_v2/phase4_adapters/llama8b_qlora
```
```bash
unzip adapter_best.zip -d results_v2/phase4_adapters/llama8b_qlora/
```
```bash
sha256sum results_v2/phase4_adapters/llama8b_qlora/adapter_best/adapter_model.safetensors
```
The GGUF adapter can be shared the same way, or rebuilt from the PEFT folder (2 min, CPU; needs Llama access in `.env`):
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp && pip install gguf
```
```bash
set -a; source .env; set +a
```
```bash
python ~/llama.cpp/convert_lora_to_gguf.py results_v2/phase4_adapters/llama8b_qlora/adapter_best --base-model-id meta-llama/Llama-3.1-8B-Instruct --outtype f16 --outfile results_v2/phase6_lora_gguf/llama8b_qlora_adapter_f16.gguf
```

`.env` holds one line `HF_TOKEN=hf_...` (no quotes) from an account that accepted the Llama-3.1 licence.
Never commit it or paste it into a notebook.

## A. Laptop demo (`conda activate astar`)

```bash
pip install -r requirements-demo.txt
```
```bash
python demo/app.py --check
```
`--check` runs the 7 examples in `demo/examples.json` once without the UI and saves the outputs to
`results_v2/demo/example_outputs_llamacpp.jsonl` (about 5 min). Then start the UI and open the printed link:
```bash
python demo/app.py
```
Out of GPU memory while loading → `python demo/app.py --n-gpu-layers 12`. The engine also lowers the layers by itself.

## B. Rented GPU (one session, about 1–1.5 h)

1. Create a pod with the RTX A5000, a PyTorch/CUDA 12 template and **≥ 60 GB disk** (the bf16 model is 16 GB).
   Open its web terminal.
2. Setup (about 10–15 min):
```bash
cd /workspace && git clone https://github.com/fatimakhlid/Building-an-Urdu-to-Urdu-Instruction-Following-Assistant-for-Question-Answering-and-Summarization.git Group-12 && cd Group-12
```
```bash
pip install vllm && pip install -r requirements-phase1.txt -r requirements-phase2.txt -r requirements-phase3.txt -r requirements-phase4.txt -r requirements-demo.txt
```
(If pip says "Cannot uninstall PyJWT": `pip install --ignore-installed PyJWT`, then repeat.)
```bash
export HF_HOME=/workspace/hf_cache
```
```bash
nano .env
```
3. Upload `adapter_best.zip` with the pod's file browser (Jupyter: Upload) into `/workspace/Group-12`, then:
```bash
mkdir -p results_v2/phase4_adapters/llama8b_qlora && unzip adapter_best.zip -d results_v2/phase4_adapters/llama8b_qlora/ && sha256sum results_v2/phase4_adapters/llama8b_qlora/adapter_best/adapter_model.safetensors
```
4. Smoke test (CPU tests, then the 7 examples once; the first run downloads the 16 GB model, ~5–10 min):
```bash
python -m pytest -q
```
```bash
python demo/app.py --engine vllm --check 2>&1 | tee results_v2/logs/demo_check_vllm.txt
```
   Expected: a line "bf16 model + fine-tuned adapter with the Phase 5 confidence threshold", then for each
   example an Urdu output; example 2 should print the no-answer sentence.
5. Live demo with a public link (load the model once and keep it running; record the screen now):
```bash
python demo/app.py --engine vllm --share
```
   Open the printed `https://….gradio.live` link on any computer. Stop with Ctrl+C.
6. Retrieve the outputs before stopping the pod: download `results_v2/demo/example_outputs_vllm.jsonl` and
   `results_v2/logs/demo_check_vllm.txt` with the file browser (right-click → Download), and put them in the same
   folders on the laptop. Then **stop and delete the pod** (billing continues while it exists).

## Diagnostics

| Symptom | Command / fix |
|---|---|
| Which GPU, how much memory free | `nvidia-smi` |
| vLLM / torch versions, GPU visible | `python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))"` |
| `No module named vllm` | `pip install vllm` (then requirements-phase4.txt again) |
| 401 / 403 from Hugging Face | wrong token, quotes in `.env`, or that account has no Llama-3.1 access |
| Disk full while downloading | `df -h /workspace`; create the pod with more disk |
| Out of memory in vLLM | another process uses the GPU: `nvidia-smi`, kill it; or use a 24 GB+ card |
| llama.cpp: `GPU offload: False` / very slow (laptop) | CPU-only build installed: reinstall the CUDA wheel, see `requirements-phase3-local.txt` |
| Port busy (laptop) | `python demo/app.py --port 7861` |

## Cost estimate (RTX A5000, $0.27/h)

| Step | Time |
|---|---|
| Setup + model download | 15–25 min |
| `--check` (7 examples) | 2–5 min |
| Recording / live demo | 30–45 min |
| **Total** | **about 1–1.5 h ≈ $0.30–0.45** (RTX 3090 ≈ $0.75, RTX 4090 ≈ $1.35) |

Nothing else needs a GPU: all scoring, tables, human-evaluation sheets and the paper run on a laptop CPU.
