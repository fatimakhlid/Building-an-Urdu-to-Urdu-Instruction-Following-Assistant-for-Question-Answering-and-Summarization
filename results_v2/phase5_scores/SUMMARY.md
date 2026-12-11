# Phase 5 — answerability (C1) · phase5_v1

Decision: abstain if margin = logP(no-answer sentence) − logP(best non-abstention answer) ≥ τ; τ chosen on DEV (max strict F1). Greedy = the Phase 4 outputs. Strict token F1; 95 % bootstrap CIs.

- **llama8b_qlora**: τ = 0.870 (dev F1 at τ 71.18)
- **llama8b_bf16**: τ = -4.750 (dev F1 at τ 63.76)

## qa · dev

| model | decision | F1 [CI] | EM | answerable F1 | no-answer acc | false abstentions | answers on unanswerable |
|---|---|---|---:|---:|---:|---:|---:|
| llama8b_qlora | greedy | 69.62 [66.0, 73.14] | 64.33 | 52.23 | 87.00 | 120/300 | 39/300 |
| llama8b_qlora | threshold | 71.18 [67.71, 74.56] | 64.67 | 62.03 | 80.33 | 78/300 | 59/300 |
| llama8b_bf16 | greedy | 51.20 [47.61, 54.62] | 36.50 | 58.40 | 44.00 | 18/300 | 168/300 |
| llama8b_bf16 | threshold | 63.76 [60.24, 67.28] | 53.17 | 44.84 | 82.67 | 103/300 | 52/300 |

| model | AURC ↓ | oracle AURC | AUROC (unanswerable) | ECE ↓ | Brier ↓ | items without an answer candidate | rank-1 = Phase 4 greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | 0.374 | 0.245 | 0.853 | 0.160 | 0.189 | 0 | 99.0 % |
| llama8b_bf16 | 0.510 | 0.345 | 0.816 | 0.224 | 0.243 | 0 | 93.8 % |

## qa · test

| model | decision | F1 [CI] | EM | answerable F1 | no-answer acc | false abstentions | answers on unanswerable |
|---|---|---|---:|---:|---:|---:|---:|
| llama8b_qlora | greedy | 69.69 [66.97, 72.37] | 65.10 | 50.59 | 88.80 | 205/500 | 56/500 |
| llama8b_qlora | threshold | 71.95 [69.26, 74.58] | 66.30 | 61.31 | 82.60 | 129/500 | 87/500 |
| llama8b_bf16 | greedy | 53.06 [50.32, 55.82] | 40.10 | 59.12 | 47.00 | 28/500 | 265/500 |
| llama8b_bf16 | threshold | 64.48 [61.72, 67.27] | 55.50 | 47.75 | 81.20 | 170/500 | 94/500 |

| model | AURC ↓ | oracle AURC | AUROC (unanswerable) | ECE ↓ | Brier ↓ | items without an answer candidate | rank-1 = Phase 4 greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | 0.369 | 0.261 | 0.866 | 0.166 | 0.187 | 0 | 99.1 % |
| llama8b_bf16 | 0.477 | 0.323 | 0.824 | 0.218 | 0.229 | 0 | 93.3 % |

## qa · frozen

| model | decision | F1 [CI] | EM | answerable F1 | no-answer acc | false abstentions | answers on unanswerable |
|---|---|---|---:|---:|---:|---:|---:|
| llama8b_qlora | greedy | 70.00 [61.38, 78.36] | 64.00 | 46.00 | 94.00 | 23/50 | 3/50 |
| llama8b_qlora | threshold | 76.66 [68.76, 84.23] | 70.00 | 65.33 | 88.00 | 13/50 | 6/50 |
| llama8b_bf16 | greedy | 48.74 [40.1, 57.35] | 36.00 | 59.48 | 38.00 | 3/50 | 31/50 |
| llama8b_bf16 | threshold | 62.34 [53.7, 70.81] | 53.00 | 48.68 | 76.00 | 14/50 | 12/50 |

| model | AURC ↓ | oracle AURC | AUROC (unanswerable) | ECE ↓ | Brier ↓ | items without an answer candidate | rank-1 = Phase 4 greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama8b_qlora | 0.308 | 0.229 | 0.923 | 0.175 | 0.163 | 0 | 100.0 % |
| llama8b_bf16 | 0.511 | 0.337 | 0.828 | 0.279 | 0.266 | 0 | 93.0 % |

## Pre-registered paired tests (TEST, strict F1, permutation p, Holm over 3)

| A | B | A − B | p | p (Holm) |
|---|---|---:|---:|---:|
| llama8b_qlora/threshold | llama8b_qlora/greedy | +2.26 | 0.0141 | 0.0141 |
| llama8b_bf16/threshold | llama8b_bf16/greedy | +11.42 | 0.0001 | 0.0003 |
| llama8b_qlora/threshold | llama8b_bf16/threshold | +7.48 | 0.0001 | 0.0003 |

Limitations: no length normalisation of log-probs; best answer searched among the top-5 first tokens only; sigmoid(margin) is a relative probability (two options), so ECE describes that score, not a true P(unanswerable).
