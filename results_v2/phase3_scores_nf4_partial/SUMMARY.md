# Phase 3 — Baseline scores

Primary metrics: QA token F1 (v2, strict, multi-reference) · summaries ROUGE-L (v2) · instructions chrf. 95 % bootstrap CIs in brackets.

## qa · test

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| always_abstain | baseline | 50.00 [46.9, 53.1] | 50.00 | 0.00 | 100.00 | 50.00 | – | – |
| qwen1.5b | zero_shot | 13.63 [11.9, 15.4] | 6.90 | 15.27 | 12.00 | 13.63 | 7 | 347 |

## qa · dev

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| always_abstain | baseline | 50.00 [46.0, 54.0] | 50.00 | 0.00 | 100.00 | 50.00 | – | – |
| qwen1.5b | zero_shot | 13.93 [11.7, 16.2] | 6.83 | 15.52 | 12.33 | 13.94 | 0 | 196 |

## qa · frozen

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| hist_llama8b_nf4 | historical | 51.23 [42.6, 59.8] | 38.00 | 56.46 | 46.00 | 53.15 | – | – |
| always_abstain | baseline | 50.00 [40.0, 60.0] | 50.00 | 0.00 | 100.00 | 50.00 | – | – |
| hist_qwen1.5b | historical | 33.74 [25.2, 42.5] | 30.00 | 7.48 | 60.00 | 33.54 | – | – |
| hist_alif3b_gguf | historical | 13.36 [8.5, 18.8] | 6.00 | 16.72 | 10.00 | 17.79 | – | – |
| qwen1.5b | zero_shot | 12.69 [7.9, 18.1] | 5.00 | 19.37 | 6.00 | 12.69 | 0 | 31 |

## summarization · test

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| lead2 | baseline | 18.18 [17.6, 18.8] | 27.27 | 7.25 | – | – |
| lead1 | baseline | 18.02 [17.3, 18.8] | 24.14 | 6.12 | – | – |

## summarization · dev

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| lead2 | baseline | 18.91 [18.2, 19.7] | 27.82 | 7.66 | – | – |
| lead1 | baseline | 18.44 [17.4, 19.4] | 24.75 | 6.75 | – | – |

## summarization · frozen

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| hist_llama8b_nf4 | historical | 22.48 [20.3, 24.8] | 31.27 | 9.61 | – | – |
| hist_alif3b_gguf | historical | 20.41 [18.3, 22.6] | 27.90 | 7.39 | – | – |
| lead2 | baseline | 18.68 [16.9, 20.6] | 28.12 | 7.14 | – | – |
| hist_qwen1.5b | historical | 18.07 [16.4, 19.9] | 27.94 | 7.77 | – | – |
| lead1 | baseline | 17.30 [15.1, 19.6] | 24.21 | 5.34 | – | – |

## Setting selected on DEV (carried forward as each model's baseline)

Models without a dev run for a task ran zero-shot only there (reduced 8B plan) -> zero_shot.

- qa: qwen1.5b → zero_shot
- summarization: 
- instruction: 

## Pre-registered paired tests (TEST splits, permutation p, Holm-corrected)

| task | A | B | metric | A − B [95 % CI] | p | p (Holm) |
|---|---|---|---|---|---:|---:|
| qa | qwen1.5b/zero_shot | always_abstain/baseline | token_f1 | -36.37 [-39.99, -32.77] | 0.0001 | 0.0001 |

## Not scored

- missing: results_v2/phase3_generations/qwen1.5b/few_shot/qa_dev.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/qa_dev.jsonl
- missing: results_v2/phase3_generations/llama8b/few_shot/qa_dev.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/qa_dev.jsonl
- missing: results_v2/phase3_generations/alif8b/few_shot/qa_dev.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/qa_frozen.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/qa_frozen.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/few_shot/qa_test.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/qa_test.jsonl
- missing: results_v2/phase3_generations/llama8b/few_shot/qa_test.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/qa_test.jsonl
- missing: results_v2/phase3_generations/alif8b/few_shot/qa_test.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/zero_shot/summarization_dev.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/few_shot/summarization_dev.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/zero_shot/summarization_frozen.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/summarization_frozen.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/summarization_frozen.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/zero_shot/summarization_test.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/few_shot/summarization_test.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/summarization_test.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/summarization_test.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/zero_shot/instruction_dev.jsonl
- missing: results_v2/phase3_generations/qwen1.5b/zero_shot/instruction_test.jsonl
- missing: results_v2/phase3_generations/llama8b/zero_shot/instruction_test.jsonl
- missing: results_v2/phase3_generations/alif8b/zero_shot/instruction_test.jsonl
