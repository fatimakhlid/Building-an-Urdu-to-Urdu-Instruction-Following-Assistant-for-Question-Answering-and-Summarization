# Phase 6 — Roman Urdu input (C2) · phase6_v1

300 QA test items (contexts in Urdu script). Roman Urdu questions are SYNTHETIC (M2M100 Urdu→Roman + rule-based spelling noise); no human-written Roman questions. Strict token F1, 95 % bootstrap CIs.

## Transliteration quality

| set | n | CER % | WER % | exact % |
|---|---:|---:|---:|---:|
| round_trip_clean | 300 | 5.32 | 7.00 | 46.33 |
| round_trip_noisy1 | 300 | 8.66 | 13.97 | 21.67 |
| round_trip_noisy2 | 300 | 10.10 | 17.53 | 16.33 |
| round_trip_noisy3 | 300 | 13.46 | 26.02 | 4.00 |
| dakshina_roman_to_urdu | 500 | 9.25 | 20.79 | 15.00 |

Round trip = Urdu question → Roman → Urdu with the same model family (optimistic). Dakshina = human romanizations; the models were fine-tuned on Dakshina and held-out sentences are undocumented, so this is an upper bound.
Mean words changed by noise: noisy1 1.58, noisy2 2.81, noisy3 4.88.

## llama8b_qlora: QA by condition

| condition | F1 [CI] | EM | answerable F1 | no-answer acc | same answer as Urdu % | same answer/abstain decision % |
|---|---|---:|---:|---:|---:|---:|
| urdu | 64.01 [58.69, 69.17] | 60.67 | 40.01 | 88.00 | 100.00 | 100.00 |
| roman_direct | 54.67 [48.99, 60.24] | 53.33 | 28.01 | 81.33 | 79.00 | 81.67 |
| roman_pipeline | 62.54 [57.11, 67.82] | 59.67 | 36.41 | 88.67 | 92.33 | 93.00 |
| noisy1_direct | 54.37 [48.75, 59.87] | 52.67 | 25.40 | 83.33 | 79.67 | 82.67 |
| noisy1_pipeline | 62.56 [57.22, 67.92] | 60.00 | 35.79 | 89.33 | 92.67 | 93.33 |
| noisy2_direct | 53.98 [48.34, 59.52] | 52.67 | 23.95 | 84.00 | 78.67 | 80.67 |
| noisy2_pipeline | 59.00 [53.39, 64.43] | 57.67 | 29.33 | 88.67 | 86.33 | 87.00 |
| noisy3_direct | 52.48 [46.77, 58.02] | 51.33 | 22.96 | 82.00 | 76.33 | 78.33 |
| noisy3_pipeline | 57.14 [51.55, 62.63] | 55.33 | 25.61 | 88.67 | 83.00 | 83.67 |

Engine effect (descriptive): Phase 4 bf16 on the same items F1 65.23 vs this run's Urdu condition 64.01.

### Error propagation: pipeline F1 by CER of the back-transliterated question

| condition | [0,5) | [5,15) | [15,30) | [30,inf) |
|---|---:|---:|---:|---:|
| roman_pipeline | 65.89 (n=196) | 53.74 (n=66) | 60.00 (n=30) | 62.50 (n=8) |
| noisy1_pipeline | 63.42 (n=139) | 62.40 (n=105) | 60.98 (n=41) | 60.00 (n=15) |
| noisy2_pipeline | 67.47 (n=107) | 53.93 (n=122) | 48.28 (n=58) | 84.62 (n=13) |
| noisy3_pipeline | 59.81 (n=72) | 58.67 (n=116) | 55.52 (n=87) | 48.00 (n=25) |

### Pre-registered paired tests (strict F1, permutation p, Holm over 4)

| A | B | A − B | p | p (Holm) |
|---|---|---:|---:|---:|
| roman_direct | urdu | -9.33 | 0.0001 | 0.0004 |
| roman_pipeline | urdu | -1.47 | 0.2770 | 0.2770 |
| roman_pipeline | roman_direct | +7.87 | 0.0004 | 0.0012 |
| noisy3_pipeline | roman_pipeline | -5.40 | 0.0058 | 0.0116 |
