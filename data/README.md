# Data in this repository

| Folder / file | What it is | Status |
|---|---|---|
| `../frozen/*.jsonl` | The original 100 QA + 50 summary evaluation items from the midterm report | Frozen, never edited (hashes in `manifests/frozen_eval_v1.json`) |
| `processed/data_v1/` | First Phase 2 build | **Superseded** before any model was evaluated on it (see `IMPLEMENTATION_LOG.md`, Phase 2 results review). Kept for traceability only. |
| `processed/data_v2/` | Current evaluation and training splits | Use this from Phase 3 onward (hashes in `manifests/splits_data_v2.json`) |

Rules: `*_test.jsonl` files are for final evaluation only (no training, prompt tuning, checkpoint or threshold selection). Use `*_dev.jsonl` for every choice.

## Sources, attribution and licences

All files are derived from public datasets and keep the licence of their source. Use is limited to **non-commercial research**.

| Files | Source | Licence |
|---|---|---|
| `qa_*.jsonl` | UQA (Arif et al., LREC-COLING 2024), `uqa/UQA` on Hugging Face: SQuAD 2.0 translated into Urdu | The paper states CC BY-NC 4.0 (the HF card says CC BY 4.0). We follow the stricter CC BY-NC 4.0. SQuAD 2.0 itself is CC BY-SA 4.0. |
| `summary_*.jsonl` | XL-Sum (Hasan et al., Findings of ACL 2021), Urdu portion, `GEM/xlsum` | CC BY-NC-SA 4.0 |
| `instruction_*.jsonl` | `large-traversaal/urdu-instruct` | CC BY-SA 4.0 |

Changes made: filtering, sampling, deduplication, removal of translation tasks and (data_v2) removal of English section labels such as "Reasoning:" / "Answer:" from instruction outputs. No text was rewritten otherwise.
