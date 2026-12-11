# Scores — phase4_v1

Primary metrics: QA token F1 (v2, strict, multi-reference) · summaries ROUGE-L (v2) · instructions chrf. 95 % bootstrap CIs in brackets.

## qa · test

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 69.69 [67.0, 72.4] | 65.10 | 50.59 | 88.80 | 69.69 | 69.69 [67.0, 72.4] | 88.80 | 6 | 3 |
| p3_llama8b_q4 | few_shot | 57.24 [54.4, 60.1] | 47.70 | 60.67 | 53.80 | 57.24 | 57.24 [54.4, 60.1] | 53.80 | 6 | 42 |
| llama8b_bf16 | zero_shot | 53.06 [50.3, 55.8] | 40.10 | 59.12 | 47.00 | 53.10 | 53.16 [50.4, 55.9] | 47.20 | 6 | 110 |
| p3_alif8b_q4 | zero_shot | 50.54 [47.6, 53.6] | 47.70 | 10.69 | 90.40 | 50.54 | 50.54 [47.6, 53.6] | 90.40 | 7 | 40 |
| always_abstain | baseline | 50.00 [46.9, 53.1] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [46.9, 53.1] | 100.00 | – | – |
| p3_llama8b_q4 | zero_shot | 37.48 [34.8, 40.2] | 25.00 | 60.76 | 14.20 | 37.48 | 48.15 [45.4, 51.0] | 35.60 | 6 | 151 |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## qa · dev

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 69.62 [66.0, 73.1] | 64.33 | 52.23 | 87.00 | 69.62 | 69.62 [66.0, 73.1] | 87.00 | 0 | 2 |
| p3_llama8b_q4 | few_shot | 56.18 [52.5, 59.9] | 46.67 | 63.02 | 49.33 | 56.18 | 56.18 [52.5, 59.9] | 49.33 | 0 | 11 |
| llama8b_bf16 | zero_shot | 51.20 [47.6, 54.6] | 36.50 | 58.40 | 44.00 | 51.20 | 51.20 [47.6, 54.6] | 44.00 | 0 | 49 |
| p3_alif8b_q4 | zero_shot | 50.83 [47.0, 54.7] | 47.67 | 12.66 | 89.00 | 50.80 | 50.83 [47.0, 54.7] | 89.00 | 0 | 36 |
| always_abstain | baseline | 50.00 [46.0, 54.0] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [46.0, 54.0] | 100.00 | – | – |
| p3_llama8b_q4 | zero_shot | 35.99 [32.6, 39.4] | 22.50 | 59.98 | 12.00 | 36.05 | 47.99 [44.5, 51.6] | 36.00 | 0 | 67 |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## qa · frozen

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 70.00 [61.4, 78.4] | 64.00 | 46.00 | 94.00 | 70.00 | 70.00 [61.4, 78.4] | 94.00 | 0 | 1 |
| hist_llama8b_nf4 | historical | 51.23 [42.6, 59.8] | 38.00 | 56.46 | 46.00 | 53.15 | 51.23 [42.6, 59.8] | 46.00 | – | – |
| p3_alif8b_q4 | zero_shot | 51.01 [41.5, 60.4] | 48.00 | 10.01 | 92.00 | 51.01 | 51.01 [41.5, 60.4] | 92.00 | 0 | 5 |
| always_abstain | baseline | 50.00 [40.0, 60.0] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [40.0, 60.0] | 100.00 | – | – |
| llama8b_bf16 | zero_shot | 48.74 [40.1, 57.4] | 36.00 | 59.48 | 38.00 | 48.74 | 48.74 [40.1, 57.4] | 38.00 | 0 | 8 |
| p3_llama8b_q4 | zero_shot | 38.12 [29.7, 46.7] | 29.00 | 64.23 | 12.00 | 38.12 | 48.12 [39.2, 57.0] | 32.00 | 0 | 13 |
| hist_qwen1.5b | historical | 33.74 [25.2, 42.5] | 30.00 | 7.48 | 60.00 | 33.54 | 33.74 [25.2, 42.5] | 60.00 | – | – |
| hist_alif3b_gguf | historical | 13.36 [8.5, 18.8] | 6.00 | 16.72 | 10.00 | 17.79 | 13.36 [8.5, 18.8] | 10.00 | – | – |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## summarization · test

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 31.76 [30.6, 33.0] | 39.17 | 17.02 | 8 | 1 |
| llama8b_bf16 | zero_shot | 23.22 [22.5, 24.0] | 32.22 | 11.34 | 8 | 18 |
| p3_llama8b_q4 | zero_shot | 23.18 [22.4, 24.0] | 31.86 | 10.95 | 8 | 20 |
| p3_alif8b_q4 | zero_shot | 21.77 [21.0, 22.5] | 30.57 | 9.53 | 8 | 17 |
| lead2 | baseline | 18.18 [17.6, 18.8] | 27.27 | 7.25 | – | – |
| lead1 | baseline | 18.02 [17.3, 18.8] | 24.14 | 6.12 | – | – |

## summarization · dev

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 31.03 [29.5, 32.6] | 38.62 | 16.73 | 2 | 2 |
| llama8b_bf16 | zero_shot | 23.21 [22.3, 24.2] | 32.36 | 11.07 | 2 | 11 |
| lead2 | baseline | 18.91 [18.2, 19.7] | 27.82 | 7.66 | – | – |
| lead1 | baseline | 18.44 [17.4, 19.4] | 24.75 | 6.75 | – | – |

## summarization · frozen

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 30.78 [27.8, 33.9] | 39.26 | 15.72 | 1 | 0 |
| hist_llama8b_nf4 | historical | 22.48 [20.3, 24.8] | 31.27 | 9.61 | – | – |
| llama8b_bf16 | zero_shot | 22.22 [20.0, 24.5] | 31.10 | 9.47 | 1 | 5 |
| p3_llama8b_q4 | zero_shot | 21.97 [19.5, 24.6] | 30.93 | 9.28 | 1 | 3 |
| p3_alif8b_q4 | zero_shot | 20.48 [18.4, 22.6] | 29.40 | 7.65 | 1 | 4 |
| hist_alif3b_gguf | historical | 20.41 [18.3, 22.6] | 27.90 | 7.39 | – | – |
| lead2 | baseline | 18.68 [16.9, 20.6] | 28.12 | 7.14 | – | – |
| hist_qwen1.5b | historical | 18.07 [16.4, 19.9] | 27.94 | 7.77 | – | – |
| lead1 | baseline | 17.30 [15.1, 19.6] | 24.21 | 5.34 | – | – |

## instruction · test

| model | setting | primary [CI] | ROUGE-L | label match | label exact | mostly Urdu % | at limit |
|---|---|---|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 31.86 [29.0, 34.8] | 31.58 | 80.60 | 0.00 | 100.00 | 3 |
| p3_alif8b_q4 | zero_shot | 30.90 [28.4, 33.6] | 30.06 | 89.55 | 0.00 | 98.00 | 3 |
| llama8b_bf16 | zero_shot | 25.46 [23.2, 27.9] | 19.99 | 83.58 | 0.00 | 100.00 | 57 |
| p3_llama8b_q4 | zero_shot | 25.29 [23.0, 27.8] | 20.03 | 82.09 | 0.00 | 99.50 | 55 |

Label match/exact: only the sentiment, classification items (one-word references).

By category (chrf; label match in brackets where defined):

| model | setting | classification | ethics | generation | qa | reasoning | sentiment |
|---|---|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 15.12 (79) | 39.58 | 27.17 | 54.15 | 43.73 | 11.64 (82) |
| p3_alif8b_q4 | zero_shot | 15.59 (82) | 39.73 | 27.42 | 55.71 | 32.31 | 15.06 (97) |
| llama8b_bf16 | zero_shot | 23.03 (76) | 19.46 | 23.15 | 42.82 | 29.26 | 15.23 (91) |
| p3_llama8b_q4 | zero_shot | 22.24 (73) | 19.82 | 22.57 | 43.78 | 26.51 | 17.05 (91) |

## instruction · dev

| model | setting | primary [CI] | ROUGE-L | label match | label exact | mostly Urdu % | at limit |
|---|---|---|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 34.58 [30.2, 38.9] | 35.24 | 93.94 | 0.00 | 100.00 | 0 |
| llama8b_bf16 | zero_shot | 23.94 [21.1, 26.8] | 18.75 | 81.82 | 0.00 | 100.00 | 28 |

Label match/exact: only the sentiment, classification items (one-word references).

By category (chrf; label match in brackets where defined):

| model | setting | classification | ethics | generation | qa | reasoning | sentiment |
|---|---|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | zero_shot | 14.14 (94) | 48.08 | 26.84 | 61.04 | 44.32 | 12.33 (94) |
| llama8b_bf16 | zero_shot | 19.53 (76) | 17.72 | 22.45 | 40.76 | 31.32 | 11.55 (88) |

## Setting selected on DEV (carried forward as each model's baseline)

Models without a dev run for a task ran zero-shot only there (reduced 8B plan) -> zero_shot.

- qa: llama8b_bf16 → zero_shot, llama8b_qlora → zero_shot
- summarization: llama8b_bf16 → zero_shot, llama8b_qlora → zero_shot
- instruction: llama8b_bf16 → zero_shot, llama8b_qlora → zero_shot

## Pre-registered paired tests (TEST splits, permutation p, Holm-corrected)

| task | A | B | metric | A − B [95 % CI] | p | p (Holm) |
|---|---|---|---|---|---:|---:|
| qa | llama8b_qlora/zero_shot | llama8b_bf16/zero_shot | token_f1 | +16.63 [+13.33, +20.02] | 0.0001 | 0.0008 |
| summarization | llama8b_qlora/zero_shot | llama8b_bf16/zero_shot | rougeL | +8.54 [+7.50, +9.60] | 0.0001 | 0.0008 |
| instruction | llama8b_qlora/zero_shot | llama8b_bf16/zero_shot | chrf | +6.40 [+3.98, +8.90] | 0.0001 | 0.0008 |
| qa | llama8b_qlora/zero_shot | p3_llama8b_q4/few_shot | token_f1 | +12.46 [+9.14, +15.70] | 0.0001 | 0.0008 |
| summarization | llama8b_qlora/zero_shot | p3_llama8b_q4/zero_shot | rougeL | +8.59 [+7.54, +9.66] | 0.0001 | 0.0008 |
| instruction | llama8b_qlora/zero_shot | p3_alif8b_q4/zero_shot | chrf | +0.96 [-0.80, +2.77] | 0.2992 | 0.2992 |
| qa | llama8b_qlora/zero_shot | always_abstain/baseline | token_f1 | +19.69 [+16.59, +22.84] | 0.0001 | 0.0008 |
| summarization | llama8b_qlora/zero_shot | lead2/baseline | rougeL | +13.59 [+12.47, +14.75] | 0.0001 | 0.0008 |

## Post-hoc sensitivity: QA tests with the abstention variant† (TEST, own Holm family)

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

| task | A | B | A − B [95 % CI] | p | p (Holm, 3) |
|---|---|---|---|---:|---:|
| qa | llama8b_qlora/zero_shot | llama8b_bf16/zero_shot | +16.53 [+13.24, +19.91] | 0.0001 | 0.0003 |
| qa | llama8b_qlora/zero_shot | p3_llama8b_q4/few_shot | +12.46 [+9.14, +15.70] | 0.0001 | 0.0003 |
| qa | llama8b_qlora/zero_shot | always_abstain/baseline | +19.69 [+16.59, +22.84] | 0.0001 | 0.0003 |

QA setting selected on DEV with the variant†: llama8b_bf16 → zero_shot, llama8b_qlora → zero_shot
