# Urdu-to-Urdu Instruction-Following Assistant for Question Answering and Summarization

LUMS NLP course project, Group 12. We fine-tune **Llama-3.1-8B-Instruct** with **QLoRA** on Urdu question answering (with unanswerable questions), news summarization and general instructions. A **confidence threshold**, chosen on dev data, then decides when the model should say *"متن میں اس سوال کا جواب موجود نہیں ہے۔"* ("the text does not contain the answer"). Roman Urdu questions are handled by transliterating them to Urdu script first.

**Quick links:** [final result tables](results_v2/final_report/RESULTS.md) · [demo](#demo) · [GPU guide](GPU_EXECUTION_GUIDE.md) · [final paper](report/final_paper.tex) · [human evaluation](results_v2/human_eval/subset_v1/SUBSET_INFO.md) · [error analysis](results_v2/error_analysis/README.md) · [project log](docs/PROJECT_LOG.md)

All numbers below are copied from [`results_v2/final_report/RESULTS.md`](results_v2/final_report/RESULTS.md), which `scripts/final_report.py` generates from the committed score files.

## Main results (test sets)

| System | QA F1 | answerable F1 | no-answer acc | Summ. ROUGE-L | Instr. chrF++ |
|---|---:|---:|---:|---:|---:|
| Always abstain / lead-2 baseline | 50.00 | 0.00 | 100.00 | 18.18 | – |
| Alif-1.0-8B (Q4), zero-shot | 50.54 | 10.69 | 90.40 | 21.77 | 30.90 |
| Llama-3.1-8B (Q4), few-shot | 57.24 | 60.67 | 53.80 | – | – |
| Llama-3.1-8B bf16, zero-shot (control) | 53.06 | 59.12 | 47.00 | 23.22 | 25.46 |
| **Llama-3.1-8B + QLoRA (ours)** | 69.69 | 50.59 | 88.80 | **31.76** | **31.86** |
| **Llama-3.1-8B + QLoRA + dev threshold (ours)** | **71.95** | 61.31 | 82.60 | – | – |

- Compared with the same model without fine-tuning: QA +16.6, summaries +8.5, instructions +6.4 (paired permutation tests, Holm-corrected, p_Holm < 0.001). These comparisons were fixed in the configs and the [project log](docs/PROJECT_LOG.md) before the outputs existed; this is an internal plan, not a public preregistration.
- Fine-tuning mostly improved **refusing** unanswerable questions; before the threshold it *lowered* answerable F1 (59.12 → 50.59). The threshold adds +2.3 F1 (p_Holm = 0.014) and recovers answers the fine-tuned model wrongly refused (false refusals 205 → 129 of 500). With a threshold on both, fine-tuning still adds +7.5 F1 (64.48 → 71.95).
- **Caveats:** the QA test set is 50 % unanswerable, so always abstaining scores 50 F1. Part of the summary gain comes from shorter summaries closer to the reference length. On instructions our model ties with Alif-1.0-8B (p = 0.30); Alif was trained on the same source dataset as our instruction data.

### Roman Urdu (Phase 6; 300 QA test items, laptop 4-bit engine, greedy)

| Question given as | QA F1 | answerable F1 |
|---|---:|---:|
| Urdu script (control) | 64.01 | 40.01 |
| Roman Urdu, directly | 54.67 | 28.01 |
| Roman → Urdu transliteration → model (pipeline) | 62.54 | 36.41 |
| Heavy spelling noise, pipeline | 57.14 | 25.61 |

Direct Roman input loses 9.3 F1 (p_Holm = 0.0004); the pipeline recovers 7.9 of it (p_Holm = 0.001); its gap to Urdu (−1.5) is not significant. The Roman questions are **synthetic** (machine-romanized + rule-based noise), and the same transliterator family is used in both directions, so the clean pipeline result is optimistic. These numbers use a different engine and item set than the 71.95 above. Details: [`results_v2/phase6_scores/SUMMARY.md`](results_v2/phase6_scores/SUMMARY.md).

**Not completed:** the native-speaker evaluation was prepared (blinded sheets in [`results_v2/human_eval/subset_v1/`](results_v2/human_eval/subset_v1/SUBSET_INFO.md), scorer `scripts/score_human_eval.py`) but no ratings were collected before submission; all reported results are automatic.

## Demo

`demo/app.py` is a small Gradio app with three tabs: QA (Urdu or Roman Urdu question; shows the transliterated question and whether the model refused), summary, and instruction. `demo/examples.json` holds 6 test-set examples plus a spare, including genuine failures.

| Where | Command | What runs |
|---|---|---|
| Laptop, 4 GB GPU | `python demo/app.py` | 4-bit GGUF + adapter, greedy (the Phase 4 system in 4-bit; **not** the best system) |
| Rented 24 GB GPU | `python demo/app.py --engine vllm --share` | bf16 + adapter + Phase 5 threshold (**the best system**) |
| Either, no UI | add `--check` | runs the examples once, saves `results_v2/demo/example_outputs_<engine>.jsonl` |

Install: `pip install -r requirements-demo.txt` on top of the engine's requirements. Full steps, adapter retrieval and costs: [GPU_EXECUTION_GUIDE.md](GPU_EXECUTION_GUIDE.md).

## Final vs historical work

| | Folders | Status |
|---|---|---|
| **Final experiments (this submission)** | `configs/`, `data/processed/data_v2/`, `data/processed/phase6_roman_v1/`, `results_v2/phase3_*` … `phase6_*`, `results_v2/final_report/`, `demo/` | used in the paper |
| Midterm (historical, never edited) | `results/`, `frozen/`, `notebooks/*_full_mode.ipynb`, `NLP MID REPORT.pdf` (local) | reported only for continuity |
| Earlier pilots / rejected runs | `prototype/` (Qwen Roman Urdu pilot), `data/processed/data_v1/`, `results_v2/phase3_scores_nf4_partial/`, `*_smoke/` folders, `results_v2/phase*_outputs.zip` | not results; kept for the record |

## Repository layout

| Path | Contents |
|---|---|
| `src/urdu_assistant/` | Library code: normalisation, metrics, prompts, data preparation, generation engines, SFT, answerability, statistics |
| `scripts/` | One script per step (see "Reproducing") |
| `configs/` | One configuration per phase, fixed before its outputs: `data_v2.yaml`, `phase3_baselines.yaml`, `phase4_qlora.yaml`, `phase5_answerability.yaml`, `phase6_roman.yaml` |
| `data/processed/data_v2/` + `data/manifests/` | Train, dev and test splits, with SHA-256 hashes checked on every load |
| `frozen/` | The 100 QA + 50 summary items of the midterm evaluation, never edited |
| `results/` | Historical midterm outputs, never edited |
| `results_v2/` | Everything produced by this project: generations, scores, logs, the final report, human-evaluation sheets |
| `tests/` | `pytest` unit tests (CPU only, no model downloads) |
| `demo/` | Gradio demo and its examples |
| `docs/` | [Execution guide](docs/EXECUTION_GUIDE.md) and [project log](docs/PROJECT_LOG.md) |
| `progress-review/` | [Supplementary analysis](progress-review/PROGRESS_AUDIT.md) and the script used to select the 30 review cases |
| `notebooks/` | Notebooks used to run Phases 1–3; `*_full_mode.ipynb` are the original midterm baselines |

## Data

Built by `scripts/build_datasets.py` (`configs/data_v2.yaml`). See [`data/README.md`](data/README.md) for sources, licences and what was changed.

| Task | Source | Train | Dev | Test |
|---|---|---:|---:|---:|
| QA (50 % unanswerable) | UQA, Urdu SQuAD 2.0 (CC BY-NC 4.0) | 6,000 | 600 | 1,000 |
| Summarization | XL-Sum Urdu (CC BY-NC-SA 4.0) | 3,000 | 300 | 500 |
| Instructions | `large-traversaal/urdu-instruct` (CC BY-SA 4.0) | 3,000 | 100 | 200 |
| Roman Urdu QA (Phase 6) | 300 QA test items, questions romanized by M2M100 + rule-based noise | – | – | 300 |
| Transliteration check | Dakshina v1.0, Urdu romanized test sentences (CC BY-SA 4.0) | – | – | 500 |

Rules we followed throughout:
- Test splits are used only for final evaluation.
- Every choice (few-shot vs zero-shot, checkpoint, threshold) is made on dev.
- Each phase's configuration, comparisons and metrics were written down in its config and the project log ([`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md)) before its outputs existed (an internal record, not a public preregistration). Analyses added afterwards are labelled post-hoc.

## Setup

Python 3.11/3.12. Each phase adds its own requirements:

```bash
pip install -r requirements-phase1.txt -r requirements-phase2.txt -r requirements-phase3.txt
```
```bash
python -m pytest -q
```

That is enough to re-score everything on a CPU (see "Verify the results without a GPU"). GPU steps add `requirements-phase3-local.txt` (llama.cpp CUDA wheel; laptop) or `pip install vllm` + `requirements-phase4.txt` (rented GPU); the demo adds `requirements-demo.txt`.

**Windows:** clone with `git clone -c core.autocrlf=false <url>`. The data files are checked against SHA-256 hashes, and converted line endings break the check (`.gitattributes` also prevents this for new clones).

Create a `.env` file in the project root with your Hugging Face token (`HF_TOKEN=hf_...`). Llama-3.1 is gated, so accept its licence on Hugging Face first. `.env` is git-ignored; never commit it.

## Reproducing

Run every command from the project root. Training and bf16 inference used rented GPUs with at least 24 GB of memory. The Q4 demo and Roman Urdu evaluation also run on a 4 GB laptop GPU.

| Step | Command | Hardware | Output |
|---|---|---|---|
| 1. Re-score the midterm outputs | `python scripts/rescore_historical.py` | CPU | `results_v2/phase1_rescored_historical/` |
| 2. Build the data | `python scripts/build_datasets.py --config configs/data_v2.yaml` | CPU | `data/processed/data_v2/` |
| 3. Baselines | `python scripts/generate_baselines.py --n-gpu-layers 99` (needs `requirements-phase3-local.txt` and the llama.cpp CUDA wheel, see that file) | GPU | `results_v2/phase3_generations/` |
| 3. Score baselines | `python scripts/score_phase3.py` | CPU | `results_v2/phase3_scores/` |
| 4. QLoRA training | `pip install vllm` then `pip install -r requirements-phase4.txt`, then `python scripts/finetune_qlora.py` | GPU, ~3.5 h | `results_v2/phase4_adapters/` (not in git, ~170 MB) |
| 4. Generate and score | `python scripts/generate_baselines.py --config configs/phase4_qlora.yaml`, then `python scripts/score_phase3.py --config configs/phase4_qlora.yaml` | GPU, then CPU | `results_v2/phase4_generations/`, `phase4_scores/` |
| 5. Confidence scores | `python scripts/compute_confidence.py` | GPU, ~20 min | `results_v2/phase5_confidence/` |
| 5. Threshold and analysis | `python scripts/score_phase5.py` | CPU | `results_v2/phase5_scores/` |
| 6. Roman Urdu data | `python scripts/build_roman_data.py` | GPU or CPU, minutes | `data/processed/phase6_roman_v1/` |
| 6. Roman Urdu answers | convert the adapter to GGUF (see GPU guide), then `python scripts/generate_roman_qa.py` | laptop GPU, ~3 h | `results_v2/phase6_generations/` |
| 6. Score | `python scripts/score_phase6.py` | CPU | `results_v2/phase6_scores/` |
| 7. Final tables | `python scripts/final_report.py` | CPU | `results_v2/final_report/` |
| 7. Human-evaluation sheets | `python scripts/make_human_eval_sheets.py` (full), `python scripts/make_human_eval_subset.py` (reduced subset + model-answer sheet) | CPU | `results_v2/human_eval/` |
| 7. Score human ratings | `python scripts/score_human_eval.py` | CPU | `results_v2/human_eval/scores/` |
| 7. Demo | `python demo/app.py` | laptop or rented GPU | – |

### Verify the results without a GPU

The scorers read only committed outputs. To avoid touching the committed results, run them in a **separate copy** of the repository (some scorers rebuild their output folder):
```bash
git clone <url> verify-copy && cd verify-copy && pip install -r requirements-phase1.txt -r requirements-phase2.txt -r requirements-phase3.txt
```
```bash
python -m pytest -q && python scripts/score_phase5.py && python scripts/score_phase6.py && python scripts/final_report.py && git status
```
`git status` should show no changed result files.

Every GPU script has a `--smoke` option (5 items) for testing the setup first. Every GPU script can also be resumed: run it again after an interruption and it continues where it stopped. If you install vLLM on a Debian-based pod and pip says it "Cannot uninstall PyJWT", run `pip install --ignore-installed PyJWT` first.

The trained adapter is not in git because of GitHub's 100 MB file limit. Its SHA-256 (`b0e582d1…`) is recorded in `results_v2/phase4_training/train_info.json` and in every run that used it. How to obtain it from the team and check it: [GPU_EXECUTION_GUIDE.md, "Adapter files"](GPU_EXECUTION_GUIDE.md#adapter-files-needed-for-both).

## Known limitations

- Phase 3 baselines use 4-bit GGUF weights (llama.cpp); Phases 4–5 use bf16 (vLLM). The matched bf16 control row isolates the effect of fine-tuning.
- Hyperparameters were not tuned (standard QLoRA settings, one epoch). The checkpoint was selected by dev loss.
- Automatic metrics only: the native-speaker evaluation was prepared but not carried out.
- Roman Urdu questions are synthetic; no human-typed Roman questions were collected. Phase 6 uses the 4-bit engine and greedy decoding, not the Phase 5 threshold.
- The maximum article length for summary training examples (1,100 words) was set to cover the length distribution of the TEST articles (95th percentile about 1,016 words; aggregate statistic only, see `configs/data_v2.yaml`). No test content or reference was used.
- The Phase 5 confidence score is a relative log-probability margin. It is not a calibrated probability (ECE 0.17).

## Licence and use

Code: for course and research use. Data and outputs follow the non-commercial licences of their sources (see `data/README.md`).
