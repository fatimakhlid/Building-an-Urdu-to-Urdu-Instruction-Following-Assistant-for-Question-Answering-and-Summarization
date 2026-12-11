# Urdu-to-Urdu Instruction-Following Assistant for Question Answering and Summarization

LUMS NLP course project, Group 12. We fine-tune **Llama-3.1-8B-Instruct** with **QLoRA** on Urdu question answering (with unanswerable questions), news summarization and general instructions. We then add a **confidence threshold**, chosen on dev data, that decides when the model should say *"متن میں اس سوال کا جواب موجود نہیں ہے۔"* ("the text does not contain the answer").

All numbers below are copied from [`results_v2/final_report/RESULTS.md`](results_v2/final_report/RESULTS.md), which is generated from the committed score files by `scripts/final_report.py`.

## Main results (test sets)

| System | QA F1 | answerable F1 | no-answer acc | Summ. ROUGE-L | Instr. chrF++ |
|---|---:|---:|---:|---:|---:|
| Always abstain / lead-2 baseline | 50.00 | 0.00 | 100.00 | 18.18 | – |
| Alif-1.0-8B (Q4), zero-shot | 50.54 | 10.69 | 90.40 | 21.77 | 30.90 |
| Llama-3.1-8B (Q4), few-shot | 57.24 | 60.67 | 53.80 | – | – |
| Llama-3.1-8B bf16, zero-shot (control) | 53.06 | 59.12 | 47.00 | 23.22 | 25.46 |
| **Llama-3.1-8B + QLoRA (ours)** | 69.69 | 50.59 | 88.80 | **31.76** | **31.86** |
| **Llama-3.1-8B + QLoRA + dev threshold (ours)** | **71.95** | 61.31 | 82.60 | – | – |

- Compared with the same model without fine-tuning: QA +16.6, summaries +8.5, instructions +6.4. All three are pre-registered paired permutation tests with Holm correction, p_Holm < 0.001.
- The threshold adds a further +2.3 F1 (p_Holm = 0.014). It recovers answers the fine-tuned model wrongly refused: false abstentions drop from 205 to 129 of 500.
- **Caveats** (details in `RESULTS.md`):
  - The QA test set is 50 % unanswerable, so a system that always abstains already scores 50 F1.
  - Part of the summary gain comes from producing summaries closer to the reference length.
  - On instructions, our model ties with Alif-1.0-8B (p = 0.30). Alif was trained on the same source dataset as our instruction data.

Not yet available: native-speaker evaluation (the sheets are ready, ratings are pending) and the Roman Urdu experiments (Phase 6).

## Repository layout

| Path | Contents |
|---|---|
| `src/urdu_assistant/` | Library code: normalisation, metrics, prompts, data preparation, generation engines, SFT, answerability, statistics |
| `scripts/` | One script per step (see "Reproducing") |
| `configs/` | Pre-registered configurations: `data_v2.yaml`, `phase3_baselines.yaml`, `phase4_qlora.yaml`, `phase5_answerability.yaml` |
| `data/processed/data_v2/` + `data/manifests/` | Train, dev and test splits, with SHA-256 hashes checked on every load |
| `frozen/` | The 100 QA + 50 summary items of the midterm evaluation, never edited |
| `results/` | Historical midterm outputs, never edited |
| `results_v2/` | Everything produced by this project: generations, scores, logs, the final report, human-evaluation sheets |
| `tests/` | `pytest` unit tests (CPU only, no model downloads) |
| `notebooks/` | Notebooks used to run the steps (Phase 1–3) |

## Data

Built by `scripts/build_datasets.py` (`configs/data_v2.yaml`). See [`data/README.md`](data/README.md) for sources, licences and what was changed.

| Task | Source | Train | Dev | Test |
|---|---|---:|---:|---:|
| QA (50 % unanswerable) | UQA, Urdu SQuAD 2.0 (CC BY-NC 4.0) | 6,000 | 600 | 1,000 |
| Summarization | XL-Sum Urdu (CC BY-NC-SA 4.0) | 3,000 | 300 | 500 |
| Instructions | `large-traversaal/urdu-instruct` (CC BY-SA 4.0) | 3,000 | 100 | 200 |

Rules we followed throughout:
- Test splits are used only for final evaluation.
- Every choice (few-shot vs zero-shot, checkpoint, threshold) is made on dev.
- Each phase's configuration, comparisons and metrics were written down in `IMPLEMENTATION_LOG.md` before its outputs existed. One analysis added afterwards is labelled post-hoc everywhere it appears.

## Setup

Python 3.11/3.12. Each phase adds its own requirements:

```bash
pip install -r requirements-phase1.txt -r requirements-phase2.txt -r requirements-phase3.txt
```
```bash
python -m pytest -q
```

Create a `.env` file in the project root with your Hugging Face token (`HF_TOKEN=hf_...`). Llama-3.1 is gated, so accept its licence on Hugging Face first. `.env` is git-ignored; never commit it.

## Reproducing

Run every command from the project root. GPU steps need one GPU with at least 24 GB of memory (we rented RTX A5000 and RTX PRO 4000/4500 Blackwell cards). CPU steps also run on a laptop.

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
| 7. Final tables | `python scripts/final_report.py` | CPU | `results_v2/final_report/` |
| 7. Human-evaluation sheets | `python scripts/make_human_eval_sheets.py` | CPU | `results_v2/human_eval/blank_sheets/` |

Every GPU script has a `--smoke` option (5 items) for testing the setup first. Every GPU script can also be resumed: run it again after an interruption and it continues where it stopped. If you install vLLM on a Debian-based pod and pip says it "Cannot uninstall PyJWT", run `pip install --ignore-installed PyJWT` first.

The trained adapter is not in git because of GitHub's 100 MB file limit. Its SHA-256 (`b0e582d1…`) is recorded in `results_v2/phase4_training/train_info.json` and in every run that used it.

## Known limitations

- Phase 3 baselines use 4-bit GGUF weights (llama.cpp); Phases 4–5 use bf16 (vLLM). The matched bf16 control row isolates the effect of fine-tuning.
- Hyperparameters were not tuned (standard QLoRA settings, one epoch). The checkpoint was selected by dev loss.
- Automatic metrics only, until the native-speaker ratings are in.
- The Phase 5 confidence score is a relative log-probability margin. It is not a calibrated probability (ECE 0.17).

## Licence and use

Code: for course and research use. Data and outputs follow the non-commercial licences of their sources (see `data/README.md`).
