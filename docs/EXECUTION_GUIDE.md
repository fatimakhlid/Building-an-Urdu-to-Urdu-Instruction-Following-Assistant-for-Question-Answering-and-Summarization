> Copy of the team's execution guide (the working copy `COLAB_EXECUTION_GUIDE.md` is not tracked). For the final demo and GPU steps, use `GPU_EXECUTION_GUIDE.md` in the project root.

# COLAB_EXECUTION_GUIDE.md — run guide (local VS Code, local RTX 3050 GPU)

This guide is updated after each phase. Run **only** the steps listed for the current phase, then send back the files named under "Return to the assistant". (The file name is historical: since Phase 2 everything runs locally in VS Code, including the GPU work on the laptop's RTX 3050 Laptop GPU, 4 GB. No rented GPU, no Colab.)

General rules:
- **Close open notebooks in VS Code before pulling or receiving new code.** VS Code keeps its own copy of an open notebook and saving it overwrites the updated file (this caused the repeated Cell 5 error in Phase 2).
- Never edit files in `frozen/`, `results/`, `data/processed/`, the original `notebooks/*_full_mode.ipynb` or `prototype/`.
- Tokens live only in `.env` (git-ignored): one line `HF_TOKEN=hf_...`. Never paste them into notebooks or commit them.
- Notebooks find the project folder by themselves. If that fails, set `GROUP12_PROJECT_DIR` in `.env`.

---

## Phase 1 — Evaluation infrastructure (completed 2026-12-03)

**Runtime:** CPU (*Runtime → Change runtime type → CPU*). GPU is not needed. **Time:** about 2–5 min.

**Notebook:** `notebooks/colab/01_phase1_evaluation.ipynb`

| Cell | What it does | Expected output |
|---|---|---|
| 1 | Mount Drive | `Mounted at /content/drive` |
| 2 | Set `PROJECT_DIR`, check required files | `OK — working directory: …/Group-12` |
| 3 | Install `rouge-score==0.1.2`, `numpy`, `pytest` | Quiet install; a restart prompt is OK (re-run Cells 1–2 afterwards) |
| 4 | Environment report | JSON with Python and package versions; `cuda_available: false` on CPU |
| 5 | Verify frozen hashes | Two lines ending `ok: True` |
| 6 | `pytest -v` | Every test `PASSED`; final line like `== N passed in …s ==`; no `FAILED` or `ERROR` |
| 7 | Re-score historical runs | `Parity … qwen: OK`, `… llama: OK`, `… alif: OK`, `Parity v1 vs archived Roman pilot: OK`, then a Markdown summary |
| 8 | Zip outputs | `Created …/results_v2/phase1_outputs.zip` and the printed `parity_report.json` with `"all_ok": true` |

**Acceptance criteria (all must hold before Phase 2):**
1. Cell 5 prints `ok: True` for both files.
2. Cell 6 shows 0 failed and 0 errors.
3. Cell 7 shows parity OK for qwen, llama, alif and the Roman pilot, and `parity_report.json` has `"all_ok": true`.
4. `SUMMARY.md` shows, for the `v1_strict` rows: Llama overall F1 = 51.57, Qwen = 34.46, Alif = 13.59, always-abstain = 50.53, with confidence intervals around each.
5. No file under `results/` or `frozen/` changed. The tests check this; you can also compare Drive's "last modified" dates.

**Return to the assistant:**
- `results_v2/logs/phase1_pytest.txt` (complete)
- `results_v2/logs/phase1_rescore.txt` (complete)
- `results_v2/phase1_outputs.zip`, or at least `parity_report.json`, `SUMMARY.md` and `protocol_changes_qa.jsonl` from `results_v2/phase1_rescored_historical/`
- Any error traceback, in full

**If something fails:** do not edit the code yourself; send the full log. The most informative failures are:
- `test_v1_strict_reproduces_archived_metrics`: the assertion message lists each mismatching number.
- `test_v1_splits_word_at_unhandled_combining_mark` or `test_default_rouge_tokenizer_is_unusable_for_urdu`: these check assumptions about Python and `rouge_score` behaviour, not our logic. A failure changes a documented claim, not the metrics.

---

## Phase 2 — Datasets (completed 2026-12-05 for data_v1; superseded by Phase 2b)

**Runtime:** CPU, internet required. Colab or local both work (the notebook detects which). **Time:** about 15–40 min, mostly downloads (~1–2 GB to the Hugging Face cache). **HF token:** optional (all sources are public).

**Notebook:** `notebooks/colab/02_phase2_data.ipynb`

| Cell | What it does | Expected output |
|---|---|---|
| 1 | Mount Drive (Colab only), find `PROJECT_DIR`, check files | `Project: …/Group-12 | Colab: True/False` |
| 2 | Install `requirements-phase1.txt` + `requirements-phase2.txt` | Quiet install |
| 2b | Pre-flight import check (restart the kernel first if NumPy was upgraded) | `numpy 2.x …` then `Pre-flight OK` |
| 3 | Optional `HF_TOKEN` from Colab Secrets | `HF token set: True/False` (both are fine) |
| 4 | `pytest -q` | All tests pass (~95 Phase 1 + ~35 Phase 2), 0 failed |
| 5 | `scripts/inspect_sources.py` | A Markdown inspection report per source; exit code 0 |
| 6 | `scripts/build_datasets.py` | Progress lines, then `wrote data/processed/data_v1/… (N rows)` × 12 and the manifest path |
| 7 | Check counts and isolation | 12 lines starting `OK`; `Non-zero isolation checks: none` |
| 8 | Zip reports + manifest | `Created …/results_v2/phase2_outputs.zip` |

**Stop after Cell 5 and look** at `results_v2/phase2_source_inspection/INSPECTION.md` if any source shows `ERROR`. Do not change `configs/data_v1.yaml` to work around it; send the report.

**Acceptance criteria:**
1. Cell 4: 0 failed, 0 errors.
2. Cell 5: no `ERROR` sections; urdu-instruct column mapping found.
3. Cell 7: all 12 row counts match; QA files show the expected answerable/unanswerable split; no non-zero isolation check.
4. Cell 1 of the Phase 1 notebook (or `verify_frozen_files`) still reports both frozen files `ok: True`. The builder also checks this first.
5. `results/` and `frozen/` unchanged.

**Return to the assistant:**
- Full output of Cells 4–7 (copy, or save the notebook with outputs)
- `results_v2/phase2_outputs.zip` (inspection report, build/contamination reports, `DATA_REPORT.md`, review samples, manifest)
- Optional but recommended: a team member fills `human_review` in a few `review_samples/*.jsonl` files (fluent Urdu? answer/label correct?). Never fill these automatically.

Do **not** send the data files themselves; they are reproducible from the manifest and config.

---

## Phase 2b — Rebuild data as data_v2 (completed 2026-12-05, commit e706bdd)

Reviewed and accepted: all 12 files verified, isolation checks all zero, instruction categories balanced (dev 16–17, test 33–34 per category), QA pool 11,466 questions (no question lost to translation variants), 138 answerable test questions with ≥ 2 gold answers. Details: `IMPLEMENTATION_LOG.md`, "Phase 2b — review".
Re-running `notebooks/02b_phase2_data_v2.ipynb` only re-verifies the hashes (it never rebuilds without `--overwrite`).

---

## Phase 3 — Baselines on your laptop GPU (current)

**Hardware:** RTX 3050 Laptop GPU (4 GB), 14 GB RAM. No rented GPU, no Colab.
**Why the setup looks like this:** an 8B model needs 16 GB in 16-bit and ≈5 GB in 4-bit, so it cannot sit entirely in 4 GB. The 8B models therefore run as GGUF Q4_K_M files through llama.cpp with ≈18 of 33 layers on the GPU and the rest on the CPU. That works but is slow (several seconds per item), so the 8B models run a reduced plan (below) and each takes about one night. Qwen-1.5B runs in full 16-bit like the midterm run, from Qwen's official fp16 GGUF (28 of 29 layers on the GPU). Its first 4-bit (NF4) run failed the reproduction check against the midterm Qwen (F1 12.7 vs 33.7 on the frozen QA set), so it was replaced; those files are kept as `qwen1.5b_nf4_partial`.

**Disk:** ≈14 GB of downloads (Hugging Face cache, once). **Notebook:** `notebooks/03_phase3_baselines.ipynb`.

### Part A — checks (5 min)
1. **Close the notebook in VS Code**, then pull the new code.
2. In `.env`: `HF_TOKEN=hf_...`. The account must have accepted the licence on `meta-llama/Llama-3.1-8B-Instruct` (only its tokenizer/chat template is downloaded; the GGUF weights come from a non-gated repo).
3. Cells A1–A5. Expected: all tests pass (0 failed); `data_v2 verified`; 2 answerable + 2 unanswerable QA exemplars and 1 summary exemplar; an Alif prompt starting with `Below is an instruction that describes a task…` and containing `### Instruction:`, `### Input:`, `### Response:`.

### Part B — generation
**B1–B2 (notebook, once, ≈5 min; skip if already done).** Installs `bitsandbytes`, `accelerate` and the CUDA wheel of `llama-cpp-python==0.3.19`. Cell B2 must print `GPU offload: True` and ≥ 3.3 GB free.

**B3 smoke run (notebook, ≈45–60 min the first time, mostly downloads).** 5 items per split for all three models into `results_v2/phase3_generations_smoke/`. Then run Cell C1 with `SMOKE = True`. Check:
- the log ends with `All requested runs for … finished` for each model, with no `failed with exit code`;
- `[llamacpp] n_gpu_layers=28` for Qwen and `18` for the 8B models (or lower if it had to back off);
- Qwen's QA answers on `qa_frozen` are short spans or the exact abstention sentence (no long sentences hitting the limit);
- no `GGUF and Hugging Face tokenizers disagree` warning;
- `results_v2/phase3_generations_smoke/alif8b/zero_shot/qa_test.jsonl` contains Urdu answers (not `### Input:` blocks);
- the `s/item` lines: multiply by the item counts below for your real time estimate.

**B4 full runs (terminal, one model per session).** Open a VS Code terminal in the project folder (with the same Python environment as the notebook kernel, `conda activate astar`), plug in the charger, close the browser and anything else using the GPU, then:
```bash
systemd-inhibit --what=sleep:idle python scripts/generate_baselines.py --models qwen1.5b 2>&1 | tee -a results_v2/logs/phase3_gen_qwen1.5b.txt
```
```bash
systemd-inhibit --what=sleep:idle python scripts/generate_baselines.py --models llama8b 2>&1 | tee -a results_v2/logs/phase3_gen_llama8b.txt
```
```bash
systemd-inhibit --what=sleep:idle python scripts/generate_baselines.py --models alif8b 2>&1 | tee -a results_v2/logs/phase3_gen_alif8b.txt
```
- **Resumable:** Ctrl+C, a crash or a reboot loses at most the current chunk (10 items for llama.cpp). Run the same line again to continue.
- **Progress:** notebook Cell B5 (safe while the terminal run is going), or `tail -f results_v2/logs/phase3_gen_llama8b.txt`.
- **Heat:** laptops throttle when hot. Keep it on a hard surface; `nvidia-smi` shows the temperature (sustained > 87 °C: raise the laptop or use a cooling pad).

| model | engine | plan | items | expected time |
|---|---|---|---:|---|
| qwen1.5b | llama.cpp fp16 GGUF, 28 GPU layers | zero-shot QA test/dev/frozen, summaries test/dev/frozen, instructions test/dev; few-shot QA and summaries test/dev | 5,250 | ≈4–6 h |
| llama8b | llama.cpp Q4_K_M, 18 GPU layers | zero-shot QA test/dev/frozen, summaries test/frozen, instructions test; few-shot QA test/dev | 4,050 | ≈8–12 h |
| alif8b | same as llama8b | same as llama8b | 4,050 | ≈8–12 h |

Estimates are ±50 %; the smoke speeds are the real numbers. Summaries and instructions dominate the 8B time (long inputs, long outputs).

**Troubleshooting**
- `GPU offload: False`, or the 8B run is extremely slow and `nvidia-smi` shows no python process: the CPU-only llama-cpp-python is installed. Fix: `pip uninstall -y llama-cpp-python`, then repeat Cell B1.
- `GLIBCXX_3.4.30' not found (required by …/llama_cpp/lib/libggml-cuda.so)`: the conda env ships an old `libstdc++` (libstdcxx-ng 11.2). `generate_baselines.py` detects this and restarts itself with the system `libstdc++` preloaded (log line `restarting with LD_PRELOAD=…`); Cell B2 does the same. Nothing to do. Permanent fix if you prefer: `conda install -n astar libstdcxx-ng=15.2.0` (matches the env's libgcc 15.2), then restart the kernel.
- `libcudart.so.12` / `libcublas.so.12` not found when importing llama_cpp: run this once in the terminal, then retry:
  ```bash
  export LD_LIBRARY_PATH=$(python -c "import nvidia.cublas, nvidia.cuda_runtime, os; print(':'.join(os.path.join(os.path.dirname(m.__file__), 'lib') for m in (nvidia.cublas, nvidia.cuda_runtime)))"):$LD_LIBRARY_PATH
  ```
- `CUDA out of memory` / `failed to allocate` in llama.cpp: the script already backs off by 2 layers at load time; if it still fails, add `--n-gpu-layers 14`. More free VRAM (≥ 600 MB free during a run in `nvidia-smi`) → try `--n-gpu-layers 22` for speed. Either is fine; record nothing — `run_info.json` stores the value used.
- Qwen `out of memory`: it backs off by 2 layers automatically. Never pass `--n-gpu-layers` on the Qwen command (that flag would replace Qwen's 28 by the 8B value).
- `401`/`403` on `meta-llama/...`: the licence is not approved for the account that owns `HF_TOKEN`.

### Part B on Google Colab instead of the laptop (optional)
Notebook `notebooks/colab/03b_phase3_colab.ipynb` runs all three models on a Colab T4 and writes everything to Google Drive as it goes (resumable across disconnects). Upload `Group12_pod_upload.zip` to `MyDrive/group12/` first; add `HF_TOKEN` in Colab Secrets. At the end, Cell 7 creates `MyDrive/group12/phase3_results_colab.zip`: download it, unzip inside `Group-12`, and score locally (notebook 03, C1–C2). Qwen runs in 16-bit float16 like the midterm run (the 4-bit laptop setting failed the frozen-set reproduction check).

### Part B on RunPod instead of the laptop (optional)
Same code, same config, same models and quantisation, so the results are identical in kind to laptop results. Only `--n-gpu-layers 99` differs (all layers fit on a 24 GB GPU), which changes speed, not the method.

**What to rent:** RunPod does not offer an RTX 3050 (and it would be no faster than your laptop). Rent one **RTX 3090, RTX A5000 or RTX 4090 (24 GB)**, "PyTorch 2.x" template, **volume ≥ 40 GB** at `/workspace`, and make sure the pod's Connect panel offers **"SSH over exposed TCP"** (the plain `ssh.runpod.io` proxy does not support file copying). Expected: all three models in ≈2–3 h in total.

**1. Laptop, once — SSH key:**
```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
```
```bash
cat ~/.ssh/id_ed25519.pub
```
Paste the printed line into RunPod → Settings → SSH Public Keys, *before* deploying the pod.

**2. Laptop — copy the project to the pod** (IP and PORT from Connect → SSH over exposed TCP):
```bash
bash scripts/remote/push_to_pod.sh IP PORT
```

**3. Connect VS Code:** Ctrl+Shift+P → *Remote-SSH: Connect to Host…* → `ssh root@IP -p PORT -i ~/.ssh/id_ed25519` → Open Folder `/workspace/Group-12`. The VS Code terminal now runs on the pod.

**4. Pod terminal — install and check (≈5 min):**
```bash
cd /workspace/Group-12 && bash scripts/remote/pod_setup.sh
```
Expected: your GPU name, `GPU offload: True`, tests 0 failed. Then create `.env` on the pod with one line `HF_TOKEN=hf_...`.

**5. Pod terminal — smoke run, then everything, inside `tmux`** (a dropped connection does not stop it):
```bash
tmux new -s p3
```
```bash
python scripts/generate_baselines.py --smoke --n-gpu-layers 99 2>&1 | tee results_v2/logs/phase3_gen_smoke.txt
```
```bash
python scripts/generate_baselines.py --n-gpu-layers 99 2>&1 | tee -a results_v2/logs/phase3_gen_all.txt
```
The second line runs all three models one after another. Detach: Ctrl+B then D. Reattach: `tmux attach -t p3`. If anything stops it, run the same line again (finished items are skipped).

**6. Laptop — save the results locally** (any time, also while it runs; always once at the end):
```bash
bash scripts/remote/pull_from_pod.sh IP PORT
```
Then score on the laptop: notebook Cells C1–C2.

**7. Terminate the pod** in RunPod (and delete its volume) once the pull is done. A stopped pod with a volume still costs money.

### Part C — scoring (5 min)
Cells C1 (`SMOKE = False`) and C2. Expected: tables per task and split, the dev-selected setting per model, the 12 pre-registered paired tests, and an empty "Not scored" list.

**Acceptance criteria**
1. "Not scored" is empty.
2. Every `run_info.json` shows the pinned revisions; Llama `prompt_style: chat`, Alif `prompt_style: alpaca`, Qwen `chat`; `gguf_tokenizer_agrees: true` for the 8B runs.
3. Summary `trunc` column a few per cent at most; `at limit` small for QA (48-token cap).
4. Frozen-set tables show the historical midterm rows next to the new runs.

**Return to the assistant:** `results_v2/phase3_outputs.zip` (created by Cell C2: scores, comparisons, `run_info.json` files and all `phase3_*` logs). Smoke results alone are worth sending if something looks wrong.

---

## Phase 4 onward
Not yet released. Added after the Phase 3 results are reviewed. Note: an 8B model cannot be fine-tuned in 4 GB, so the Phase 4 plan needs a decision (see `IMPLEMENTATION_PLAN.md`, "Local hardware").

## Phase 5 — answerability (C1) on the GPU pod (~1 h GPU, then scoring on the laptop)
1. Pod (24–32 GB GPU), in `/workspace/Group-12`: `git pull`; if it is a new pod, install as in Phase 4 (`pip install vllm`, `pip install -r requirements-phase4.txt`, `.env` with HF_TOKEN).
2. Put the Phase 4 adapter on the pod at `results_v2/phase4_adapters/llama8b_qlora/adapter_best/` (drag the folder from the laptop into the VS Code explorer, or `huggingface-cli download` from your private HF repo). The script checks it is there.
3. `tmux new -s p5`, then `python scripts/compute_confidence.py --smoke`, then `python scripts/compute_confidence.py` (both models, dev/test/frozen; resumable).
4. `git add results_v2/phase5_confidence results_v2/logs && git commit -m "Phase 5 confidence" && git push`; laptop: `git pull`.
5. Laptop: `python scripts/score_phase5.py` → `results_v2/phase5_scores/SUMMARY.md` (+ two PNG plots).

## Phase 6 — Roman Urdu (C2) on the LAPTOP (RTX 3050), `conda activate astar`
1. **Data (few minutes, small models):** `python scripts/build_roman_data.py`
   (streams the ~2 GB Dakshina archive once and keeps only two Urdu text files; with a local copy: `--dakshina-tar PATH`; to skip: `--skip-dakshina`). Then look at 3 rows: `head -3 data/processed/phase6_roman_v1/qa_roman_300.jsonl`.
2. **Convert the Phase 4 adapter to GGUF (once, ~2 min, CPU):**
   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
   pip install gguf
   set -a; source .env; set +a          # NOT export $(grep ...): that keeps the quotes and breaks the token
   mkdir -p results_v2/phase6_lora_gguf
   python ~/llama.cpp/convert_lora_to_gguf.py results_v2/phase4_adapters/llama8b_qlora/adapter_best --base-model-id meta-llama/Llama-3.1-8B-Instruct --outtype f16 --outfile results_v2/phase6_lora_gguf/llama8b_qlora_adapter_f16.gguf
   ```
   (`--base-model-id` reads only the base model's config and weight-file headers from Hugging Face; a local folder
   with only the config files fails with recent llama.cpp because it looks for the weight files. The token in `.env`
   must belong to an account with Llama 3.1 access, otherwise 403.)
   The `.gguf` adapter is git-ignored.
3. **Smoke:** `python scripts/generate_roman_qa.py --smoke` (3 items × 9 conditions). Look at the answers in `results_v2/phase6_generations_smoke/llama8b_qlora/qa_conditions.jsonl`: Urdu answers, not gibberish (gibberish = adapter not applied correctly).
4. **Full run (~3–5 h, resumable, run overnight in a terminal):** `python scripts/generate_roman_qa.py 2>&1 | tee results_v2/logs/phase6_gen.txt`. If loading fails with out-of-memory: add `--n-gpu-layers 16` (or 14).
5. **Score (CPU):** `python scripts/score_phase6.py` → `results_v2/phase6_scores/SUMMARY.md`.
   Rented GPU instead (minutes): steps 1, 3–5 with `--engine vllm` and the PEFT adapter folder; no GGUF conversion needed.
