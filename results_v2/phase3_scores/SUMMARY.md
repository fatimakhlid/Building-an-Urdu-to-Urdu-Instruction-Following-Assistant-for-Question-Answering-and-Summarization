# Phase 3 — Baseline scores

Primary metrics: QA token F1 (v2, strict, multi-reference) · summaries ROUGE-L (v2) · instructions chrf. 95 % bootstrap CIs in brackets.

## qa · test

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama8b | few_shot | 57.24 [54.4, 60.1] | 47.70 | 60.67 | 53.80 | 57.24 | 57.24 [54.4, 60.1] | 53.80 | 6 | 42 |
| alif8b | zero_shot | 50.54 [47.6, 53.6] | 47.70 | 10.69 | 90.40 | 50.54 | 50.54 [47.6, 53.6] | 90.40 | 7 | 40 |
| always_abstain | baseline | 50.00 [46.9, 53.1] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [46.9, 53.1] | 100.00 | – | – |
| alif8b | few_shot | 47.32 [44.5, 50.2] | 39.10 | 39.04 | 55.60 | 47.32 | 47.32 [44.5, 50.2] | 55.60 | 7 | 83 |
| qwen1.5b | zero_shot | 38.50 [35.6, 41.5] | 35.60 | 6.40 | 70.60 | 39.40 | 38.50 [35.6, 41.5] | 70.60 | 7 | 186 |
| llama8b | zero_shot | 37.48 [34.8, 40.2] | 25.00 | 60.76 | 14.20 | 37.48 | 48.15 [45.4, 51.0] | 35.60 | 6 | 151 |
| qwen1.5b | few_shot | 32.77 [30.1, 35.5] | 26.40 | 26.74 | 38.80 | 32.77 | 32.77 [30.1, 35.5] | 38.80 | 7 | 123 |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## qa · dev

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama8b | few_shot | 56.18 [52.5, 59.9] | 46.67 | 63.02 | 49.33 | 56.18 | 56.18 [52.5, 59.9] | 49.33 | 0 | 11 |
| alif8b | zero_shot | 50.83 [47.0, 54.7] | 47.67 | 12.66 | 89.00 | 50.80 | 50.83 [47.0, 54.7] | 89.00 | 0 | 36 |
| always_abstain | baseline | 50.00 [46.0, 54.0] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [46.0, 54.0] | 100.00 | – | – |
| alif8b | few_shot | 46.84 [43.2, 50.5] | 39.00 | 43.69 | 50.00 | 46.84 | 46.84 [43.2, 50.5] | 50.00 | 0 | 50 |
| qwen1.5b | zero_shot | 38.59 [35.0, 42.2] | 35.50 | 6.85 | 70.33 | 39.81 | 38.59 [35.0, 42.2] | 70.33 | 0 | 107 |
| llama8b | zero_shot | 35.99 [32.6, 39.4] | 22.50 | 59.98 | 12.00 | 36.05 | 47.99 [44.5, 51.6] | 36.00 | 0 | 67 |
| qwen1.5b | few_shot | 29.67 [26.3, 33.2] | 24.67 | 27.34 | 32.00 | 29.84 | 29.67 [26.3, 33.2] | 32.00 | 0 | 63 |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## qa · frozen

| model | setting | F1 [CI] | EM | answerable F1 | no-answer acc | F1 lenient | F1 variant† [CI] | no-answer acc variant† | trunc | at limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hist_llama8b_nf4 | historical | 51.23 [42.6, 59.8] | 38.00 | 56.46 | 46.00 | 53.15 | 51.23 [42.6, 59.8] | 46.00 | – | – |
| alif8b | zero_shot | 51.01 [41.5, 60.4] | 48.00 | 10.01 | 92.00 | 51.01 | 51.01 [41.5, 60.4] | 92.00 | 0 | 5 |
| always_abstain | baseline | 50.00 [40.0, 60.0] | 50.00 | 0.00 | 100.00 | 50.00 | 50.00 [40.0, 60.0] | 100.00 | – | – |
| llama8b | zero_shot | 38.12 [29.7, 46.7] | 29.00 | 64.23 | 12.00 | 38.12 | 48.12 [39.2, 57.0] | 32.00 | 0 | 13 |
| qwen1.5b | zero_shot | 35.65 [26.8, 44.8] | 33.00 | 5.29 | 66.00 | 36.17 | 35.65 [26.8, 44.8] | 66.00 | 0 | 21 |
| hist_qwen1.5b | historical | 33.74 [25.2, 42.5] | 30.00 | 7.48 | 60.00 | 33.54 | 33.74 [25.2, 42.5] | 60.00 | – | – |
| hist_alif3b_gguf | historical | 13.36 [8.5, 18.8] | 6.00 | 16.72 | 10.00 | 17.79 | 13.36 [8.5, 18.8] | 10.00 | – | – |

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

## summarization · test

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| llama8b | zero_shot | 23.18 [22.4, 24.0] | 31.86 | 10.95 | 8 | 20 |
| alif8b | zero_shot | 21.77 [21.0, 22.5] | 30.57 | 9.53 | 8 | 17 |
| lead2 | baseline | 18.18 [17.6, 18.8] | 27.27 | 7.25 | – | – |
| lead1 | baseline | 18.02 [17.3, 18.8] | 24.14 | 6.12 | – | – |
| qwen1.5b | few_shot | 17.87 [17.2, 18.5] | 25.27 | 6.54 | 9 | 104 |
| qwen1.5b | zero_shot | 16.67 [16.1, 17.2] | 25.58 | 7.27 | 9 | 392 |

## summarization · dev

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| lead2 | baseline | 18.91 [18.2, 19.7] | 27.82 | 7.66 | – | – |
| qwen1.5b | few_shot | 18.64 [17.9, 19.5] | 26.40 | 7.08 | 3 | 59 |
| lead1 | baseline | 18.44 [17.4, 19.4] | 24.75 | 6.75 | – | – |
| qwen1.5b | zero_shot | 17.49 [16.8, 18.2] | 26.18 | 7.59 | 3 | 234 |

## summarization · frozen

| model | setting | ROUGE-L [CI] | R-1 | R-2 | trunc | at limit |
|---|---|---|---:|---:|---:|---:|
| hist_llama8b_nf4 | historical | 22.48 [20.3, 24.8] | 31.27 | 9.61 | – | – |
| llama8b | zero_shot | 21.97 [19.5, 24.6] | 30.93 | 9.28 | 1 | 3 |
| alif8b | zero_shot | 20.48 [18.4, 22.6] | 29.40 | 7.65 | 1 | 4 |
| hist_alif3b_gguf | historical | 20.41 [18.3, 22.6] | 27.90 | 7.39 | – | – |
| lead2 | baseline | 18.68 [16.9, 20.6] | 28.12 | 7.14 | – | – |
| hist_qwen1.5b | historical | 18.07 [16.4, 19.9] | 27.94 | 7.77 | – | – |
| qwen1.5b | zero_shot | 17.83 [16.4, 19.4] | 27.21 | 6.95 | 1 | 40 |
| lead1 | baseline | 17.30 [15.1, 19.6] | 24.21 | 5.34 | – | – |

## instruction · test

| model | setting | primary [CI] | ROUGE-L | label match | label exact | mostly Urdu % | at limit |
|---|---|---|---:|---:|---:|---:|---:|
| alif8b | zero_shot | 30.90 [28.4, 33.6] | 30.06 | 89.55 | 0.00 | 98.00 | 3 |
| llama8b | zero_shot | 25.29 [23.0, 27.8] | 20.03 | 82.09 | 0.00 | 99.50 | 55 |
| qwen1.5b | zero_shot | 20.62 [18.2, 23.2] | 18.14 | 59.70 | 2.99 | 98.50 | 25 |

Label match/exact: only the sentiment, classification items (one-word references).

By category (chrf; label match in brackets where defined):

| model | setting | classification | ethics | generation | qa | reasoning | sentiment |
|---|---|---:|---:|---:|---:|---:|---:|
| alif8b | zero_shot | 15.59 (82) | 39.73 | 27.42 | 55.71 | 32.31 | 15.06 (97) |
| llama8b | zero_shot | 22.24 (73) | 19.82 | 22.57 | 43.78 | 26.51 | 17.05 (91) |
| qwen1.5b | zero_shot | 14.80 (61) | 19.35 | 15.81 | 30.49 | 23.25 | 19.94 (59) |

## instruction · dev

| model | setting | primary [CI] | ROUGE-L | label match | label exact | mostly Urdu % | at limit |
|---|---|---|---:|---:|---:|---:|---:|
| qwen1.5b | zero_shot | 19.92 [16.9, 23.1] | 17.58 | 60.61 | 0.00 | 100.00 | 20 |

Label match/exact: only the sentiment, classification items (one-word references).

By category (chrf; label match in brackets where defined):

| model | setting | classification | ethics | generation | qa | reasoning | sentiment |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen1.5b | zero_shot | 17.60 (59) | 16.78 | 12.37 | 32.57 | 23.48 | 16.72 (62) |

## Setting selected on DEV (carried forward as each model's baseline)

Models without a dev run for a task ran zero-shot only there (reduced 8B plan) -> zero_shot.

- qa: alif8b → zero_shot, llama8b → few_shot, qwen1.5b → zero_shot
- summarization: alif8b → zero_shot, llama8b → zero_shot, qwen1.5b → few_shot
- instruction: alif8b → zero_shot, llama8b → zero_shot, qwen1.5b → zero_shot

## Pre-registered paired tests (TEST splits, permutation p, Holm-corrected)

| task | A | B | metric | A − B [95 % CI] | p | p (Holm) |
|---|---|---|---|---|---:|---:|
| qa | llama8b/zero_shot | always_abstain/baseline | token_f1 | -12.52 [-17.58, -7.50] | 0.0001 | 0.0012 |
| qa | alif8b/zero_shot | always_abstain/baseline | token_f1 | +0.54 [-1.27, +2.42] | 0.5558 | 0.5558 |
| qa | qwen1.5b/zero_shot | always_abstain/baseline | token_f1 | -11.50 [-13.97, -9.12] | 0.0001 | 0.0012 |
| qa | llama8b/zero_shot | alif8b/zero_shot | token_f1 | -13.06 [-17.76, -8.40] | 0.0001 | 0.0012 |
| qa | llama8b/few_shot | llama8b/zero_shot | token_f1 | +19.76 [+16.73, +22.83] | 0.0001 | 0.0012 |
| qa | alif8b/few_shot | alif8b/zero_shot | token_f1 | -3.22 [-6.69, +0.14] | 0.0642 | 0.1284 |
| summarization | llama8b/zero_shot | lead2/baseline | rougeL | +5.00 [+4.27, +5.74] | 0.0001 | 0.0012 |
| summarization | alif8b/zero_shot | lead2/baseline | rougeL | +3.60 [+2.90, +4.29] | 0.0001 | 0.0012 |
| summarization | llama8b/zero_shot | alif8b/zero_shot | rougeL | +1.41 [+0.64, +2.17] | 0.0002 | 0.0012 |
| summarization | qwen1.5b/zero_shot | lead2/baseline | rougeL | -1.51 [-2.01, -1.00] | 0.0001 | 0.0012 |
| summarization | qwen1.5b/few_shot | qwen1.5b/zero_shot | rougeL | +1.20 [+0.58, +1.78] | 0.0001 | 0.0012 |
| instruction | llama8b/zero_shot | alif8b/zero_shot | chrf | -5.60 [-8.03, -3.18] | 0.0002 | 0.0012 |

## Post-hoc sensitivity: QA tests with the abstention variant† (TEST, own Holm family)

† POST-HOC sensitivity analysis (added after the Phase 3 outputs were seen, IMPLEMENTATION_LOG.md 'Phase 3 — abstention variant'): strict scoring, except that the no-answer sentence WITHOUT its final 'ہے' also counts as an abstention, for every model. Not a primary metric; the strict F1 stays the result.

| task | A | B | A − B [95 % CI] | p | p (Holm, 6) |
|---|---|---|---|---:|---:|
| qa | llama8b/zero_shot | always_abstain/baseline | -1.85 [-6.55, +2.86] | 0.4472 | 0.8943 |
| qa | alif8b/zero_shot | always_abstain/baseline | +0.54 [-1.27, +2.42] | 0.5558 | 0.8943 |
| qa | qwen1.5b/zero_shot | always_abstain/baseline | -11.50 [-13.97, -9.12] | 0.0001 | 0.0006 |
| qa | llama8b/zero_shot | alif8b/zero_shot | -2.39 [-6.74, +1.98] | 0.2842 | 0.8525 |
| qa | llama8b/few_shot | llama8b/zero_shot | +9.08 [+6.47, +11.72] | 0.0001 | 0.0006 |
| qa | alif8b/few_shot | alif8b/zero_shot | -3.22 [-6.69, +0.14] | 0.0642 | 0.2568 |

QA setting selected on DEV with the variant†: alif8b → zero_shot, llama8b → few_shot, qwen1.5b → zero_shot
