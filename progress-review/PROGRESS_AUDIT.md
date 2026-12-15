# Group 12 progress review

**14 December 2026** · [GitHub main at ac4e5b9](https://github.com/fatimakhlid/Building-an-Urdu-to-Urdu-Instruction-Following-Assistant-for-Question-Answering-and-Summarization/tree/ac4e5b9b8310f8f88d5831a411c13a892567a94e) · pushed work through 12 December

**Keep the current models. Secure the trained adapter and start the human review first.** The project has enough automatic experiments for a strong research argument. The submission still needs a working demonstration, credible human evidence and a paper that explains what changed and where the method fails.

## How I would mark the current evidence

These are readiness judgments on a ten-point scale. The course gives 15 points to the initial meeting/proposal, 15 to progress meetings, 35 to the 15-minute presentation/demo/viva and 35 to the final paper. Meetings, oral performance and work kept off GitHub cannot be graded from this snapshot.

| Area | Readiness | Reason |
|---|---:|---|
| Automatic experiments | 8.5/10 | Strong matched control, larger splits, real training logs, paired tests, confidence intervals and nine Roman input conditions. Human validity and generation consistency remain open. |
| Final paper | 6/10 | Substantial methods and results. The draft lacks a finished research argument, qualitative analysis, human results, complete citations and conclusion. |
| Presentation and demo | 2/10 | Useful tables, figures and an earlier Qwen pilot. No final presentation, recording or tested command for a new user input with the trained assistant was evident. |
| Reproducibility | 6/10 | Scores reproduce from saved outputs. Fresh inference depends on missing adapter files and undocumented setup steps. |

The two equally weighted final deliverables are at roughly **4/10 readiness** on the evidence available. This is a planning estimate. It does not predict a course mark.

## What changed since the mid-report

| Commitment | Evidence in the checkout | Verdict |
|---|---|---|
| Expand evaluation and quantify uncertainty | 1,000 QA items, 500 summaries and 200 instructions. Bootstrap intervals and paired permutation tests with Holm correction. | Done. UQA's validation split serves as the new test set. The historical 100 were held out of training. |
| Rerun Alif 8B | Alif-1.0-8B-Instruct with an Alpaca prompt and Q4_K_M GGUF, matched to the Phase 3 Llama Q4 engine. | Done with a change from NF4. Training Alif was never the promised rerun. |
| Train a translation-filtered QLoRA model | Llama-3.1-8B-**Instruct**, 6,000 QA + 3,000 summaries + 3,000 instructions. 10,001 translation-category rows removed from the source training data. Rank 16, one epoch, 750 steps. Lowest dev loss at step 375. | Done with changes from base Llama and about 20,000 examples. Explain the choice and compute limits. Only checkpoint loss was used for selection. |
| Integrate Roman Urdu with tuned Llama | 300 actual UQA test questions converted to synthetic Roman script, three noise levels, Urdu passages, 2,700 outputs. Separate transliteration check on 500 human-romanized Dakshina sentences. | Batch QA demonstrated. No independent human-typed Roman QA set, separate held-out Roman-Urdu-Parl result or test of Roman input with the Phase 5 threshold. |
| Native-speaker judgment | Three blank sheets and a guide. | Pending. The QA sheet evaluates reference quality only. |
| Urdu-only responses | Urdu prompts and script diagnostics. The threshold system produced 22/1,000 QA answers containing ASCII letters. For 23/500 answerable questions every reference contains ASCII letters. | Define how to treat names, abbreviations and extracted Latin terms. Strict copying and Urdu-only script can conflict. |
| Speech | A stretch goal in the mid-report. | Safe to defer. |

## What the results actually show

Use the [matched comparison](../github-project/results_v2/phase4_scores/SUMMARY.md) and [QA decision results](../github-project/results_v2/phase5_scores/SUMMARY.md). The QA test has 500 answerable and 500 unanswerable questions, so always refusing scores 50 F1.

| Same bf16 Llama model | QA F1 | Answerable F1 | No-answer accuracy | False refusals / 500 | Answers on unanswerable / 500 |
|---|---:|---:|---:|---:|---:|
| Untuned, greedy | 53.06 | 59.12 | 47.00 | 28 | 265 |
| QLoRA, greedy | 69.69 | 50.59 | 88.80 | 205 | 56 |
| Untuned, dev threshold | 64.48 | 47.75 | 81.20 | 170 | 94 |
| QLoRA, dev threshold | **71.95** | **61.31** | 82.60 | 129 | 87 |

- **Main finding.** QLoRA improved refusal on unanswerable questions and hurt answerable F1 by 8.53 points before thresholding. With the threshold on both systems, fine-tuning still adds 7.48 overall F1. This is a stronger comparison than attributing the entire 53.06 to 71.95 change to training.
- **What the threshold recovered.** Of 76 newly attempted answerable questions, 45 received full token F1, 18 partial credit and 13 zero. It also introduced 31 answers to questions labelled unanswerable. Phase 5 searches five first-token candidates and changes the decision rule. Describe the +2.26 as the change from greedy decoding to this combined procedure.
- **Additional check for this review.** On the 500 answerable items, the final system's 61.31 versus the untuned greedy control's 59.12 gives +2.19 points with a paired 95% bootstrap interval of −1.58 to +5.93. The evidence for better answer extraction alone is weak. This is an exploratory comparison using 10,000 item resamples, seed 12345.
- **Summarization.** ROUGE-L rose from 23.22 to 31.76. The median output shrank from 49 to 26 words against 32 in the references. Check factuality and coverage with raters. Add ROUGE-1/2 and QA EM to the main table or appendix as promised. QLoRA scores 39.17/17.02 on ROUGE-1/2 and 66.30 QA EM with the threshold.
- **Instructions.** Mean sentence chrF++ improved from 25.46 to 31.86. The difference from Alif at 30.90 was inconclusive (adjusted p = 0.2992). On the 67 classification/sentiment items, the tuned model included the reference label in 54 answers and returned the exact label alone in zero. The corresponding loose match rates are 80.60% tuned, 83.58% control and 89.55% Alif. The training references often explain a label, while test references are short. A response can mention multiple options, so label inclusion cannot establish correctness.

### Roman Urdu needs a narrower claim

On the [same 300 questions and Q4 engine](../github-project/results_v2/phase6_scores/SUMMARY.md), QA F1 was 64.01 in Urdu, 54.67 for direct synthetic Roman input and 62.54 after conversion back to Urdu. The pipeline gained 7.87 over direct input (adjusted p = 0.0012). Heavy noise lowered it to 57.14. The remaining 1.47-point gap to Urdu was inconclusive. **71.95 is a different experiment**, using bf16, 1,000 Urdu questions and a decision threshold.

Both conversion directions use related models. Dakshina CER was 9.25%, but the repository says the transliterators trained on Dakshina and their exact holdout is unclear. Report potential overlap and optimistic bias. No formal bound on real-world error follows. For stronger evidence, have speakers independently type a small balanced set of Roman questions without seeing the synthetic versions. Keep the passage, engine and comparison conditions fixed. If time is short, state the limitation.

**Generation consistency needs checking.** Of 35 clean pipeline questions with the same prompt hash as the original Urdu input, three changed the answer/abstain decision. The cause is unknown. Repeat these prompts with the same weights, restart the engine between runs and reverse condition order. Keep the original outputs and report any variability. Do not classify those flips as transliteration errors.

| UQA item | Urdu output | Pipeline output |
|---|---|---|
| `572812e74b864d19001643d1` | استعفیٰ دیں | Abstained |
| `573010fab2c2fd14005687d7` | کنزرویٹو مسلمانوں | Abstained |
| `572856beff5b5019007da190` | Abstained | چھ |

### Keep the midterm comparison honest

The original paper excluded five prompt-development examples per task. The current draft uses the full 100/50 for continuity, including those examples. Label these as descriptive. For a like-for-like item comparison, I excluded the same IDs using the frozen manifest and averaged the stored v2 per-item scores.

| Original evaluation slice | Historical Llama | QLoRA | QLoRA with threshold |
|---|---:|---:|---:|
| 95 QA items, strict F1 | 51.57 | 70.52 | 77.54 |
| 45 summaries, ROUGE-L | 22.89 | 31.26 | — |

The historical model used a different engine and precision. Use the new matched controls to isolate training effects.

## What to finish, in order

### 1. Secure a working demonstration and prepare the viva

- [ ] Get the full PEFT `adapter_best/` directory, including config and weights, or the converted GGUF adapter for the laptop. The recorded SHA-256 prefixes are `b0e582d1` for PEFT and `2a285dc5` for GGUF. Confirm them against the [training record](../github-project/results_v2/phase4_training/train_info.json) and [Roman run](../github-project/results_v2/phase6_generations/llama8b_qlora/run_info.json). Store the access instructions separately from credentials.
- [ ] Provide one notebook or command accepting a new passage and question, an article or an instruction. Demonstrate an answer, a correct refusal, a Roman question with the intermediate Urdu text, a summary and one failure. A polished UI is unnecessary. Confirm which engine actually runs. A laptop Q4 demo cannot substantiate the bf16 threshold result on its own.
- [ ] Rehearse the 15-minute slot. Suggested split is 2 minutes for the question, 3 for data and controls, 4 for results and limitations, 4 for the demo and 2 for viva or contingencies. Keep a recording as backup. Label any replay clearly.

### 2. Start independent human review in parallel

- [ ] The [guide and sheets](../github-project/results_v2/human_eval/blank_sheets/) specify two independent native speakers, 200 QA reference checks, 60 articles with three blinded summaries each and 60 paired instructions. At the guide's estimates, that is 12 hours 40 minutes per rater, **25 hours 20 minutes total**, before analysis. Split items across four people with two independent judgments per item if needed. Report any smaller sample and selection method.
- [ ] Add a balanced, blinded sample of model QA responses with correctness, passage support, appropriateness of refusal and Urdu quality. If scope is reduced, distinguish the gold audit from human judgment of model answers. Do not give the unblinded case review to raters before they finish.
- [ ] Recover the private system key, verify it matches the exact sheets, validate missing values and report agreement before resolving differences. Report agreement rates and Cohen's kappa for categorical ratings, weighted kappa for 1–5 ratings, per-system scores and win/tie/loss counts. The repository generates sheets but lacks a completed aggregation step. Regenerate the key in a separate copy with an empty human-evaluation output directory to protect completed work.

### 3. Turn the results into a research argument

- [ ] State a testable hypothesis on overall QA, answerability and summarization. Report Roman robustness separately. Show the four QA rows above as an ablation and the direct/pipeline/noise comparisons as a second ablation. The 0% and 33% unanswerable training files exist, but their training runs are absent. A ratio sweep would test *why* refusal changes. It is optional if you avoid a causal claim about the training ratio.
- [ ] The course guidelines recommend examining roughly 20–50 failures. Open the [30-case review](review_cases.html), verify the passage, assign a cause or flag ambiguity, count categories and include representative Urdu examples. The sample is stratified for diagnosis. Its category frequencies cannot estimate test error rates.
- [ ] Good starting cases are 05 (the passage contains the date range, yet the model refuses), 06 (the text says less than 2%, the question asks about 2%), 12 (بل versus بلز earns zero overlap), 18 (عام انتخابات loses the election reference), 25 (summary covers the ban but omits its justification) and 28 (a morning walk is classified as travel). These are review observations, not human ratings.
- [ ] Finish the [IEEE paper draft](../github-project/report/final_paper.tex). Lines 19, 44, 52, 158, 182 and 193 contain author, motivation, related work, human evaluation, conclusion and Alif citation placeholders. Verify the bibliography, cite the transliteration models and Dakshina, add a short Roman result to the abstract, compile and inspect the PDF.
- [ ] Restrict the draft's “no model beats always-abstain” statement to the Phase 3 zero-shot comparison and specify statistical significance. The bf16 control reached 53.06. Explain the switch from base to Instruct, 20k to 12k, and NF4 to GGUF for the baseline. The [v2 config](../github-project/configs/data_v2.yaml) says the summary training length cap used the test length distribution. Disclose this aggregate information separately from dev-only checkpoint and threshold selection.

### 4. Make a fresh checkout usable

- [ ] Fix [README](../github-project/README.md) line 25 and the reproduction table. Add Phase 6 data, generation and scoring, adapter conversion or retrieval, actual CUDA llama-cpp-python and transliteration dependencies, and a CPU-only score verification path. Document Dakshina in the data README. Separate old archives, partial runs and the Qwen pilot from the final workflow.
- [ ] The log and execution guide cited in the code are ignored in Git. Provide sanitized documentation or point to the committed configs and their history. The config commits precede the corresponding output commits. Avoid claiming a public preregistration record unless one is available.
- [ ] Preserve LF endings for hashed inputs via `.gitattributes`. On this Windows checkout Git initially converted all 28 manifested data files to CRLF and the loader rejected them. The new local clone uses repository-local `core.autocrlf=false` and matches the tracked Git blobs. A new Windows clone can use `git clone -c core.autocrlf=false <repository-url>`.
- [ ] Separate rescoring from new generation. Some default commands refuse nonempty folders, some skip existing predictions, and the Phase 3/4 scorer rebuilds its output directory. Use a separate working copy for verification. Never overwrite live rating sheets.

## Verification boundary

I compared all three original baseline notebooks and nine result files with the local midterm copy. Their text matched. All 226 tests passed. I verified the 28 data hashes and row counts, checked disjoint train/dev/test IDs and found no exact normalized QA-context, summary-text or instruction-prompt overlap across the corresponding v2 splits. This does not rule out semantic overlap or model pretraining exposure.

In a separate temporary copy, I reran the historical parity check, both Phase 3 and Phase 4 scoring configurations, Phase 5 and Phase 6 scoring, final table generation and blank sheet generation. The score summaries, final tables and blank sheets matched the committed versions. I did not retrain, regenerate model outputs, perform human ratings or verify a live GPU demo.

The [additional checks](check_results.py) run with Python and NumPy beside the local clone. The case selection is deterministic. To rebuild it at a new path, run `python progress-review/check_results.py --cases cases-copy.html` from the workspace root.

**Course sources** · [Course project, pp. 1–2](../../../../project%20.pdf) · [Guidelines, pp. 8–9](../../../../project_ideas_guidelines.pdf) · [Proposal, pp. 1–2](../../../../Mid%20Report/Group_12_Project_proposal.pdf) · [Mid-report, pp. 1–3](../../../../Mid%20Report/NLP%20MID%20REPORT.pdf)
