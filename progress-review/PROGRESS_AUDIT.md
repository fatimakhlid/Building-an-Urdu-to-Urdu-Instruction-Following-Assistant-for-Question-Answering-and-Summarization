# Supplementary analysis of saved predictions

**14 December 2026** · [GitHub main at ac4e5b9](https://github.com/fatimakhlid/Building-an-Urdu-to-Urdu-Instruction-Following-Assistant-for-Question-Answering-and-Summarization/tree/ac4e5b9b8310f8f88d5831a411c13a892567a94e) · pushed work through 12 December

## Question answering and related tasks

See the [matched comparison](../results_v2/phase4_scores/SUMMARY.md) and [QA decision results](../results_v2/phase5_scores/SUMMARY.md). The QA test has 500 answerable and 500 unanswerable questions, so always refusing scores 50 F1.

| Same bf16 Llama model | QA F1 | Answerable F1 | No-answer accuracy | False refusals / 500 | Answers on unanswerable / 500 |
|---|---:|---:|---:|---:|---:|
| Untuned, greedy | 53.06 | 59.12 | 47.00 | 28 | 265 |
| QLoRA, greedy | 69.69 | 50.59 | 88.80 | 205 | 56 |
| Untuned, dev threshold | 64.48 | 47.75 | 81.20 | 170 | 94 |
| QLoRA, dev threshold | **71.95** | **61.31** | 82.60 | 129 | 87 |

- **Main finding.** QLoRA improved refusal on unanswerable questions and hurt answerable F1 by 8.53 points before thresholding. With the threshold on both systems, fine-tuning still adds 7.48 overall F1. This is a stronger comparison than attributing the entire 53.06 to 71.95 change to training.
- **What the threshold recovered.** Of 76 newly attempted answerable questions, 45 received full token F1, 18 partial credit and 13 zero. It also introduced 31 answers to questions labelled unanswerable. Phase 5 searches five first-token candidates and changes the decision rule. The +2.26 measures the change from greedy decoding to this combined procedure.
- **Additional check for this review.** On the 500 answerable items, the final system's 61.31 versus the untuned greedy control's 59.12 gives +2.19 points with a paired 95% bootstrap interval of −1.58 to +5.93. The evidence for better answer extraction alone is weak. This is an exploratory comparison using 10,000 item resamples, seed 12345.
- **Summarization.** ROUGE-L rose from 23.22 to 31.76. The median output shrank from 49 to 26 words against 32 in the references. QLoRA scores 39.17/17.02 on ROUGE-1/2 and 66.30 QA EM with the threshold.
- **Instructions.** Mean sentence chrF++ improved from 25.46 to 31.86. The difference from Alif at 30.90 was inconclusive (adjusted p = 0.2992). On the 67 classification/sentiment items, the tuned model included the reference label in 54 answers and returned the exact label alone in zero. The corresponding loose match rates are 80.60% tuned, 83.58% control and 89.55% Alif. The training references often explain a label, while test references are short. A response can mention multiple options, so label inclusion cannot establish correctness.

**Script consistency.** The threshold system produced 22/1,000 QA answers containing ASCII letters. For 23/500 answerable questions every reference contains ASCII letters. Copying a span exactly can conflict with the Urdu-only script instruction.

## Roman Urdu

On the [same 300 questions and Q4 engine](../results_v2/phase6_scores/SUMMARY.md), QA F1 was 64.01 in Urdu, 54.67 for direct synthetic Roman input and 62.54 after conversion back to Urdu. The pipeline gained 7.87 over direct input (adjusted p = 0.0012). Heavy noise lowered it to 57.14. The remaining 1.47-point gap to Urdu was inconclusive. **71.95 is a different experiment**, using bf16, 1,000 Urdu questions and a decision threshold.

Both conversion directions use related models. Dakshina CER was 9.25%, but the repository says the transliterators trained on Dakshina and their exact holdout is unclear. Potential training overlap may make this estimate optimistic.

Of 35 clean pipeline questions with the same prompt hash as the original Urdu input, three changed the answer/abstain decision. The cause is unknown.

| UQA item | Urdu output | Pipeline output |
|---|---|---|
| `572812e74b864d19001643d1` | استعفیٰ دیں | Abstained |
| `573010fab2c2fd14005687d7` | کنزرویٹو مسلمانوں | Abstained |
| `572856beff5b5019007da190` | Abstained | چھ |

## Midterm comparison

The full historical evaluation contains 100 questions and 50 summaries. The following comparison excludes the original five prompt-development IDs per task using the frozen manifest and averages the saved v2 per-item scores.

| Original evaluation slice | Historical Llama | QLoRA | QLoRA with threshold |
|---|---:|---:|---:|
| 95 QA items, strict F1 | 51.57 | 70.52 | 77.54 |
| 45 summaries, ROUGE-L | 22.89 | 31.26 | — |

The historical model used a different engine and precision. The matched controls above isolate training effects.

## Qualitative review

The [30 diagnostic cases](../results_v2/error_analysis/review_cases.html) include a missed date range (05), a distinction between less than 2% and exactly 2% (06), zero overlap for بل versus بلز (12), loss of the election reference in عام انتخابات (18), omission of the reason for a ban (25) and a morning walk classified as travel (28). The sample was selected by error type and cannot estimate error rates.

## Verification on 14 December 2026

The audit compared all three original baseline notebooks and nine result files with the local midterm copy. Their text matched. All 226 tests passed. The audit verified the 28 data hashes and row counts, checked disjoint train/dev/test IDs and found no exact normalized QA-context, summary-text or instruction-prompt overlap across the corresponding v2 splits. This does not rule out semantic overlap or model pretraining exposure.

In a separate temporary copy, the audit reran the historical parity check, both Phase 3 and Phase 4 scoring configurations, Phase 5 and Phase 6 scoring, final table generation and blank sheet generation. The score summaries, final tables and blank sheets matched the committed versions. Training, generation, human ratings and live GPU inference were outside the scope of that audit.

The [audit script](check_results.py) uses Python and NumPy. It expects the audited checkout in a sibling directory named `github-project`. It selects cases deterministically from the saved outputs.
