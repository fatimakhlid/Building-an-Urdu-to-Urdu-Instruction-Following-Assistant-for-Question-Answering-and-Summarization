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

## Phase 6 (Roman Urdu) data: `data/processed/phase6_roman_v1/`

Built by `scripts/build_roman_data.py` (`configs/phase6_roman.yaml`); hashes in `data/manifests/phase6_roman_v1.json`.

| File | Rows | Content |
|---|---:|---|
| `qa_roman_300.jsonl` | 300 | 150 answerable + 150 unanswerable QA **test** questions (seeded sample). Per item: the Urdu question, a machine-romanized version (`Mavkif/m2m100_rup_ur_to_rur`), three noisy versions (rule-based spelling changes, 15/30/50 % of words), and each Roman version transliterated back to Urdu (`Mavkif/m2m100_rup_rur_to_ur`). Contexts stay in Urdu script. |
| `dakshina_test_sample.jsonl` | 500 | Seeded sample of the Urdu romanized test sentences of the **Dakshina** dataset v1.0 (Roark et al., LREC 2020; CC BY-SA 4.0; `https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar`), with the transliterator's Urdu output. Used only to measure transliteration quality. |

The Roman questions are synthetic, not written by people. Both transliteration models were trained on
Roman-Urdu-Parl and Dakshina (Butt, Varanasi & Neumann, LoResMT 2025), so the Dakshina score may be optimistic.
