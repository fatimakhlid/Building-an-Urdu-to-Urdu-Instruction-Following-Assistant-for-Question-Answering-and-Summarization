> Copy of the internal project log (working copy `IMPLEMENTATION_LOG.md` is not tracked). Each phase's comparisons and metrics were written here and in its config before that phase's outputs existed. This is an internal log with dates, not a public, time-stamped preregistration; the git history shows when configs and outputs were committed.

# IMPLEMENTATION_LOG.md

All code below was written by the assistant and **reviewed statically only**. None of it has been executed: no test run, no import check, no compile step. The status changes to "verified" only after the team returns Colab outputs.

---

## Phase 1 — Evaluation infrastructure (2026-12-03)

### Read-only verification performed by the assistant
- `sha256sum frozen/uqa_eval_100.jsonl` → `c55bb687…306a0` and `sha256sum frozen/xlsum_urdu_test_50.jsonl` → `8c68cdb1…b3960`. Both match `evaluation_files.*.sha256` in all three `results/*/baseline_metrics.json` files.
- `frozen/uqa_eval_100.jsonl`: 100 rows; all 50 answerable answers satisfy `context[answer_start : answer_start + len(answer)] == answer` (checked with `jq`).
- Character census (`grep`): the frozen sets contain no Arabic heh U+0647. Model outputs do: Qwen 1×; precomposed ۂ U+06C2: Qwen 2×, Llama 1×. The heh issue therefore mainly affects scoring of *model outputs* and transliterations, not the references.
- The historical metrics schema is identical across the three runs (same keys in `all_selected` / `excluding_original_smoke`, same diagnostics keys).

### Files created
| File | Purpose |
|---|---|
| `IMPLEMENTATION_PLAN.md` | Phases, tasks, dependencies, GPU estimates, checkboxes |
| `IMPLEMENTATION_LOG.md` | This file |
| `COLAB_EXECUTION_GUIDE.md` | Exact run order and what to send back |
| `requirements-phase1.txt` | `rouge-score==0.1.2`, `numpy`, `pytest` (CPU only) |
| `pytest.ini` | Test discovery and the `integration` marker |
| `data/manifests/frozen_eval_v1.json` | Hashes, row counts, sources and smoke IDs of the frozen sets |
| `src/urdu_assistant/__init__.py` | Package marker and module overview |
| `src/urdu_assistant/normalize.py` | `v1` (historical, verbatim) and `v2` (fixed) normalisation and tokenisation |
| `src/urdu_assistant/metrics.py` | QA EM/F1, strict and lenient abstention, ROUGE, CER/WER (incl. space-free CER), diagnostics |
| `src/urdu_assistant/stats.py` | Bootstrap CI, ratio CI, paired bootstrap, sign-flip permutation, exact McNemar, Holm |
| `src/urdu_assistant/baselines.py` | Always-abstain, sentence splitter, Lead-k |
| `src/urdu_assistant/io_utils.py` | JSONL I/O (atomic), SHA-256, protected output dirs, frozen-set verification |
| `src/urdu_assistant/env.py` | Python, package, GPU, VRAM, CUDA and BF16 detection (CPU-safe) |
| `src/urdu_assistant/historical.py` | Loading, validating and re-scoring historical runs; parity checks; pilot re-scoring |
| `scripts/rescore_historical.py` | CLI producing `results_v2/phase1_rescored_historical/` |
| `tests/conftest.py` | Adds `src/` to the import path |
| `tests/test_normalize.py` | v1 behaviour (including its documented bugs) and v2 fixes |
| `tests/test_metrics.py` | EM/F1, strict and lenient rules on real failure strings, ROUGE, CER/WER, diagnostics |
| `tests/test_stats.py` | Statistical functions with hand-computed expectations |
| `tests/test_baselines.py` | Sentence splitting, Lead-k, always-abstain |
| `tests/test_historical_parity.py` | Integration: frozen hashes, composition, **exact v1 parity with archived metrics**, pilot parity, no writes to historical files |
| `tests/test_env.py` | Environment detection (CPU-safe) |
| `notebooks/colab/01_phase1_evaluation.ipynb` | Colab runner: Drive, path checks, install, env, hashes, pytest, rescoring, zip |

### Files modified
None. The original notebooks, prototype, proposal, mid report, `results/` and `frozen/` are untouched.

### Technical decisions
1. **Two normalisation protocols.** `v1` is copied verbatim from the notebooks so that historical numbers can be reproduced exactly. `v2` is used for every new number. Papers can then report "v1 (historical) vs v2 (corrected)" transparently.
2. **v2 letter folding:** ه→ہ, ي/ى→ی, ك→ک, ة→ۃ, ە→ہ, أ/إ/ٱ→ا, ی+ٔ→ئ, ۓ→ئے, ۂ/ۀ→ہ. Urdu and Arabic-Indic digits are folded to ASCII. All Arabic combining marks U+064B–U+065F, U+0670, U+06D6–U+06ED, tatweel and bidi/zero-width controls are removed.
   - Kept distinct: ھ vs ہ, آ vs ا, ے vs ی. These are different letters in Urdu, and merging them would create false matches.
3. **Digit/letter token split in v2** (`17ویں` → `17`, `ویں`). This is a new decision, not in the audit. Spacing between numerals and ordinal suffixes varies in Urdu, and splitting makes `17ویں` and `17 ویں` equivalent.
4. **Lenient abstention is a fixed, documented rule list** (`extract_answer_lenient`), applied in this order:
   1. Cut at English continuation markers such as `Answer:` or `Reasoning:`.
   2. Strip a leading "answer exists" sentence.
   3. Strip an echoed answer label.
   4. Keep only the first line.
   5. Treat the output as an abstention if it contains the full no-answer sentence plus at most 3 extra tokens.

   It is a **secondary** metric; strict scoring stays primary.
5. **Statistics:** paired sign-flip permutation p-values are used for the Holm correction; paired-bootstrap CIs are reported for effect sizes. McNemar is exact (binomial), with no large-sample approximation. Fixed seed `12345`, 10,000 resamples.
6. **Lead-k sentence splitter:** a plain character loop rather than a regex. It splits on `۔ ؟ ? !`, on newlines, and on ASCII `.` except between digits, and it drops fragments shorter than 4 words (XL-Sum bodies often start with short headline-like lines).
7. **Output safety:** `prepare_output_dir` refuses to write inside `results/`, `frozen/`, `notebooks/` or `prototype/`, and refuses non-empty folders unless `--overwrite` is given. JSON and JSONL writes are atomic.
8. **Rescoring writes per-item scores** so that later phases (and the paper) can compute any additional statistic without re-running inference.

### Deviations from `report/PROJECT_AUDIT.md`
| Audit proposal | What was done | Why |
|---|---|---|
| Move historical results to `results/baselines_v1_kaggle/` | Left in `results/`; new outputs go to `results_v2/` | The team asked not to move or overwrite historical files; a separate top-level folder makes the separation obvious |
| Frozen data in `data/frozen/` | Kept in `frozen/`, where the team placed it | Preserves the supplied location; the manifest points to it |
| chrF++, BERTScore and LaBSE in the metric set | Deferred to Phase 7 | Not needed for Phase 1 parity, and adds heavy dependencies (BERTScore and LaBSE need torch and model downloads) |
| — | Digit/letter split in v2 tokeniser | New finding during implementation (see decision 3) |

### Known limitations
- **The lenient rules were designed after looking at outputs on the frozen 100-item set.** That set is now effectively a development set for the post-processor, so a lenient score on the frozen set is slightly optimistic. Mitigations:
  - the rules are generic format fixes, not answer-specific;
  - they are frozen now, before any new test set exists;
  - strict scoring remains the primary metric.
- The space-free CER is computed on normalised tokens, so punctuation differences never count as errors. This is intentional, but it must be stated in the paper.
- Bootstrap p-values are approximate. Permutation p-values are the ones used for significance.
- The choice of 8 comparisons in the Phase 1 Holm family is a pre-specified but arbitrary set. The Phase 7 family will be defined before the final runs.

### Unverified assumptions (each one is checked by a test)
- Python's `re` `\w` does not match the combining mark U+0658, so v1 splits the word (`test_v1_splits_word_at_unhandled_combining_mark`).
- NFKC composes ی/ے/ہ + U+0654 the way the code expects. v2 handles both the composed and decomposed forms, so either outcome is safe (`test_v2_folds_variants`).
- `rouge_score==0.1.2`'s default tokenizer discards Urdu (`test_default_rouge_tokenizer_is_unusable_for_urdu`).
- The shared code reproduces every archived number (`test_v1_strict_reproduces_archived_metrics`, `test_headline_numbers_from_mid_report`, `test_roman_pilot_v1_parity`).

### Tests written but not executed
`tests/test_normalize.py`, `tests/test_metrics.py`, `tests/test_stats.py`, `tests/test_baselines.py`, `tests/test_historical_parity.py`, `tests/test_env.py`. Each test was traced by hand against the code; several expected values were computed manually, for example the McNemar p-value of 2/1024 and the Holm-adjusted values. None of these traces is a substitute for a real run.

### Outstanding issues (resolved 2026-12-03)
- ~~Waiting for the Phase 1 Colab outputs.~~ Received; see the review below.
- Phase 2 starts with a licence, split and schema verification run (task 2.1, `scripts/inspect_sources.py`).

---

## Phase 1 — Results review (2026-12-03)

**Verdict: Phase 1 is complete.** The team ran the notebook locally (RTX 3050 laptop, 3.7 GB VRAM, CPU-only work) rather than on Colab: 95/95 tests passed, `parity_report.json` has `all_ok: true`, and v1 strict scoring reproduces every archived number exactly.

### What the results changed (challenging the audit)
1. **v2 normalisation had no measurable effect on historical QA F1 or ROUGE-L.** The audit predicted that the ه/ہ and diacritic issues inflated or deflated scores. On these 150 items they do not; 16 QA items change token sets, with no change in aggregate conclusions. v2 remains the protocol for new work because it is correct, not because it moves numbers.
2. **Llama vs always-abstain is not significant** (F1 +1.05, 95 % CI [−13.4, 15.3], permutation p = 0.88). The mid-report's headline number is indistinguishable from a trivial baseline on 100 items. This strengthens the case for C1 and for the 1,000-item test set.
3. **Lead-2 (18.91 ROUGE-L) beats zero-shot Qwen (18.41).** Lead-k must appear in every summarisation table.
4. **The lenient rule is not monotonic.** One Qwen item drops from F1 0.2 to 0 because the first-line rule removes a multi-line answer, and the rule misses the short label `جواب:` (one Llama item). **Decision: do not modify the lenient rules.** Changing them after seeing the frozen-set outputs would be tuning on test data. The behaviour is documented as a limitation; strict scoring stays primary.

### Fix made during the review
- `score_qa_item` gained an optional `references` argument (maximum EM/F1 over several gold answers, standard SQuAD practice) for the new UQA test set. Without it, behaviour is unchanged, so historical parity holds. Tests: `test_multi_reference_*` in `tests/test_metrics.py` (written, not executed by the assistant).

---

## Phase 2 — Dataset preparation (code written 2026-12-03, NOT executed)

### Files
- `configs/data_v1.yaml`: every size, filter threshold and seed. Changing a value after a build means a new version (`data_v2.yaml`), never an in-place edit.
- `src/urdu_assistant/data_prep.py`: pure functions (grouping, filters, sampling, leakage index). No network.
- `src/urdu_assistant/data_sources.py`: thin Hugging Face loaders, imported lazily.
- `scripts/inspect_sources.py`: step A, writes `results_v2/phase2_source_inspection/`.
- `scripts/build_datasets.py`: step B, writes `data/processed/data_v1/`, `data/manifests/splits_data_v1.json`, `results_v2/phase2_data_build/`.
- `tests/test_data_prep.py` (synthetic data, no network) and 4 new tests in `tests/test_metrics.py`.
- `notebooks/colab/02_phase2_data.ipynb`, `requirements-phase2.txt`, `.gitignore`.

### Decisions
1. **QA test = UQA `validation`** (translated SQuAD 2.0 dev, never used historically). SQuAD dev and train articles are disjoint by construction, so this is an article-level split for free. The build also reports how many validation titles also appear among train titles (diagnostic).
2. **Grouping by question ID with multiple gold answers.** UQA validation has 16,824 rows vs 11,873 SQuAD dev questions, which suggests one row per gold answer (hypothesis; the inspection report confirms or refutes it). Rows are merged by ID, answers deduplicated, answers not found in the context dropped, and IDs whose rows disagree on context/question/label dropped.
3. **At most one question per paragraph and class in dev/test.** SQuAD has ~5 questions per paragraph; correlated items make bootstrap CIs too narrow. Training allows 2.
4. **QA dev = whole held-out train articles** (≥60 titles, grown in steps of 10 until 300/300 can be filled; the number used is recorded). Articles of the frozen 100 are excluded from dev and from training. This is article-level separation for model selection.
5. **Nested QA training pools.** One pool (6,000 answerable + 3,000 unanswerable) with a random `pool_rank`; the 50 %, 33 % and 0 % unanswerable sets are rank prefixes with the same total (6,000). The C1 ablation then varies only the label ratio, not the questions or the data size.
6. **Training target for unanswerable questions** = the exact no-answer sentence used by the evaluator (`NO_ANSWER_URDU`); for answerable questions, the first gold answer.
7. **Evaluation sets get hygiene filters only** (empty, too short, implausible summary length). Quality filters (article ≤900 words, summary 10–60 words, summary not copied, unigram precision ≥0.5, answer ≤15 words, context ≤450 words) apply to training data only, so test sets stay representative of the benchmark.
8. **Instruction dev/test come from the urdu-instruct `test` split.** Alif-8B was trained on urdu-instruct, so its *train* split cannot be used to evaluate Alif fairly. If no test split exists, the builder holds out 400 stratified items from train and records it. Translation is removed by category **and** by keyword, and prompts requesting English are removed (Urdu-to-Urdu scope). Machine translation is never a target task.
9. **urdu-instruct revision is resolved at build time** and recorded in the manifest, because no revision was pinned historically. UQA and XL-Sum use the historical pinned revisions; the builder aborts if they resolve to a different commit.
10. **Leakage detection**: exact matches on ID, URL, `gem_id`, normalised context/article/summary/prompt/output; article titles for QA; plus word 13-grams (v2 tokens). A training item sharing more than 2 non-boilerplate 13-grams with any evaluation document is dropped. 13-grams found in ≥5 evaluation documents are treated as boilerplate (e.g. recurring BBC footer lines) so they do not cause false positives. Instruction training items are also checked against QA and summary evaluation sets (cross-task leakage).
11. **Final isolation checks** are recomputed on the written records (IDs, contexts, titles, URLs, texts, prompts, duplicate IDs). If any is non-zero, no data file is written.
12. **Human-review samples** (15 rows per split) are written with blank fields. They must be filled by team members; the assistant never fills them.

### Deviations from the audit / Turn-2 plan
| Plan | What was done | Why |
|---|---|---|
| QA train 6k, 50/50 | 9k pool, three nested 6k sets (50/33/0 %) | Required by the C1 ratio ablation without changing data size |
| Dev "grouped by cleaned title" | Whole held-out articles, number grown automatically if needed | Guarantees the 300/300 target can be met without hand-tuning |
| Dakshina in the licence check | Deferred to Phase 6 | Not needed to build Phase 2 splits |
| Instruction eval from Alif Urdu-Instruct | From its official `test` split only | Alif-8B saw the train split; using it would favour Alif |

### Known limitations
- UQA answers were machine-aligned (EATS); some gold spans are imperfect. The per-split human-review samples are the only check; a full gold audit is a Phase 7 human task.
- XL-Sum summaries are BBC intros, not always faithful to the article body. The unigram-precision filter (training only) removes the worst cases but is a heuristic.
- Instruction evaluation has no automatic metric yet; Phase 3 will define one (reference-based metric plus human ratings). The test split is built now so it is fixed before any model is tuned.
- 13-gram detection misses paraphrased leakage. It is a standard but conservative check.

### Unverified assumptions (each checked by the inspection run or a guard in the code)
- UQA `is_impossible` is a boolean (else rows are counted as `dropped_malformed_row` and sampling fails loudly).
- XL-Sum Urdu parquet names contain `train`/`validation` (or `val`/`dev`)/`test` (else `FileNotFoundError` listing the files).
- urdu-instruct column names are among the configured candidates (else a clear error with the real column list).
- urdu-instruct has a `test` split (else the documented fallback is used and recorded).

### Tests written but not executed
`tests/test_data_prep.py`, `test_multi_reference_*` in `tests/test_metrics.py`. The assistant only byte-compiled the new files (`python -m py_compile`, a syntax check that runs no project code).

### Phase 2 first run (2026-12-03): two problems, both fixed in code, not re-run
1. **`test_ngram_index_ignores_boilerplate` failed (124 passed, 1 failed).** This was a test bug: the boilerplate set is computed in `finalise()`, and the test read `boilerplate_size` before calling it. The build script always finalises before use, so the pipeline was not affected. Fix: the test now calls `finalise()`, and `boilerplate_size` raises if read too early instead of silently returning 0.
2. **All Hugging Face loads failed: `pyarrow requires NumPy 2.0 or newer, found 1.26.4`** (local `astar` environment). `requirements-phase2.txt` now requires `numpy>=2.0` and `pandas>=2.2.2`. The notebook has a new pre-flight cell (2b) that checks the imports in a subprocess before any download. The project code uses no NumPy-1-only APIs (grep-checked). The Roman-Urdu-Parl listing succeeded (licence apache-2.0, has train/validation/test CSVs), because it does not need pyarrow.

---

## Phase 2 — Results review (2026-12-05)

The team's run passed: 125/125 tests, all 22 final isolation checks equal to 0, and all 12 files have the expected row counts. Isolation is sound. The **content** of three splits still had problems, so I rebuilt the data as **data_v2** before any model touches it. data_v1 stays in the repo unchanged and is marked superseded. No model has been evaluated on data_v1, so replacing it is not test-set tuning.

### Findings
1. **QA test selection bias (most important).** UQA validation has 11,466 question IDs, and 2,993 of them have several rows (one row per gold answer). Grouping dropped **2,531 IDs (22 %)** as "conflicting": UQA translated every (context, question, answer) triple separately, so rows of one question differ in Urdu wording. Only answerable questions have several rows, so the drop was not random:
   - It removed almost every multi-annotator question. Only 29 of the 500 answerable test items ended up with 2 gold answers.
   - The answerable pool shrank to roughly the questions where only one answer survived alignment.

   That skews the answerable half of the test set and defeats multi-reference scoring. **Fix:** the first row's context and question are canonical. Answers from variant rows are kept when they occur verbatim in the canonical context. A question is still dropped only if its rows disagree on answerability. The builder now counts each disagreement type (`variant_rows_context / _question / _label`) so the hypothesis can be checked.
2. **Instruction category imbalance.**
   - Dev had classification 1 and sentiment 0; test had 1 and 1, against about 150 of each in the source test split.
   - Cause: `output_words: [3, 600]` removed short label answers (`output_length_out_of_range`: 223 of 1,084 test rows), and proportional sampling copied the skew.
   - **Fix:** minimum 1 word, and **balanced** sampling (equal share per category, shortfall redistributed) for dev, test and train.
3. **English scaffolds in instruction outputs.** urdu-instruct reasoning items read "Reasoning: … Answer: …". These are the same English markers the historical Alif/Llama outputs produced, and the lenient QA extractor has to cut them. Training on them would teach English labels. **Fix:** labels removed and replaced by line breaks (`strip_english_scaffold`); the count is reported.
4. **Summary length mismatch.** Training articles were capped at 900 words (mean 396) while the test set has mean 484 and p95 1,016. **Fix:** the cap is raised to 1,100 words.
5. **Not problems (checked):** boilerplate 13-grams never fired (0), so there were no false-positive drops. QA dev/test article separation holds (0 validation titles in train). Summary train/eval overlap removed 34 near-duplicate stories. The QA training pool is 2:1 answerable:unanswerable by design (for the nested ratio sets).

### Engineering fixes
- **Hard-coded paths.** `notebooks/colab/01` and `02` had `<a personal Downloads folder>`, which broke when the repository moved. Every notebook now searches upwards for `pytest.ini`. The override is the environment variable `GROUP12_PROJECT_DIR`; Colab mounts Drive automatically.
- **Re-run errors.**
  - Re-running `build_datasets.py` after a finished build now **verifies** every file against the manifest and exits 0, instead of raising `FileExistsError`.
  - Leftovers from an interrupted build are replaced automatically.
  - `inspect_sources.py` always regenerates its report.
- **Version pinning:** the urdu-instruct revision is now pinned (`ef3bd1c3…`) in data_v2.
- **Licences:** `data/README.md` records attribution and licences for the processed data, which is in the public GitHub repository.
- **Superseded notebook:** `02_phase2_data.ipynb` is marked superseded and only verifies data_v1. The new notebook is `notebooks/02b_phase2_data_v2.ipynb`.

### Tests (written, not executed)
`test_group_qa_rows_resolves_translation_variants`, `test_group_qa_rows_label_disagreement_is_always_dropped`, `test_balanced_sample_*`, `test_strip_english_scaffold` in `tests/test_data_prep.py`.

---

## Phase 3 — Baselines (code written 2026-12-05, NOT executed)

### Correction to the record
The midterm "Alif" baseline was **Alif-1.0-3B-Instruct, GGUF Q4_K_M**, not Alif-8B, and the midterm Llama ran in **4-bit NF4 on a T4**. In the score tables these appear as `hist_alif3b_gguf` and `hist_llama8b_nf4`. Phase 3 runs Alif-1.0-**8B** and Llama-8B (precision: see the local amendment below — GGUF Q4_K_M, not BF16), so the paper must not present the midterm numbers as Alif-8B results.

### Decisions
> Decisions 1, 3 and 9 (rented GPU, BF16, vLLM) are **superseded** by "Phase 3 — local RTX 3050 amendment" below. Kept here as the record of the original pre-registration; no output was produced under them.

1. **One rented RTX 4090 (24 GB) with vLLM.** Arithmetic per model:
   - zero-shot: about 1.7k QA prompts × ≤48 tokens, 850 summaries × ≤256 tokens and 300 instructions × ≤512 tokens, i.e. about 0.25 M output tokens and 3 M prompt tokens;
   - plus few-shot.

   With continuous batching this is minutes per model. Downloads dominate: about 35 GB, and only safetensors are fetched, which skips Llama's 16 GB `original/` folder. Expected 1–1.5 GPU-hours in total. A 4090 supports BF16, fits 8B in 16-bit with KV cache at 6k context, and is also enough for Phase 4 QLoRA. An A100 or H100 would cost 3–6× more for no benefit at this scale.
2. **Scoring runs locally on CPU** (VS Code), so the GPU is rented only for generation.
3. **No 4-bit for the main comparison.** NF4 changes model quality, and the historical runs mixed NF4 (Llama) with GGUF Q4 (Alif). All Phase 3 models run in the same precision (BF16).
4. **Prompts:** the historical QA and summary prompts, unchanged, for comparability. A new Urdu system prompt is used for instructions. Each model's own chat template renders the prompts. If a checkpoint has no template, a documented plain format is used and recorded in `run_info.json`.
5. **Budgets:** historical QA 2048/48 and summary 4096/256 tokens; instructions 1024/512. Only the source text is truncated, from the end. The budget applies to the target turn, so few-shot and zero-shot see the same amount of the target text.
6. **Few-shot:** QA 4-shot (2 answerable + 2 unanswerable), which deviates from the planned 3-shot; a 2:1 mix would bias the model toward answering. Summaries are 1-shot. Exemplars are short, from training files only, fixed by seed, and their IDs are logged. There is no few-shot for instructions, because the tasks are heterogeneous. Few-shot now runs for all three models, not only Llama and Alif: Qwen is nearly free.
7. **Pre-registered evaluation:**
   - Primary metrics: QA token F1 (v2, strict, multi-reference); summaries ROUGE-L (v2); instructions chrF++ on v2-normalised text, with ROUGE-L and per-category scores as secondary.
   - 12 paired tests on the TEST splits (permutation p, Holm), fixed in `scripts/score_phase3.py`.
   - Which setting (zero-shot or few-shot) becomes each model's baseline for later phases is chosen on **dev** only.
8. **Per-output log-probabilities** are stored now, so Phase 5 (C1) can draw baseline risk–coverage curves without re-generating.
9. **Robustness:**
   - Each model runs in its own child process, because vLLM does not free GPU memory reliably.
   - Outputs are flushed every 256 items and runs are resumable; a half-written last line is repaired.
   - `run_info.json` records the resolved revision, GPU, versions, stop tokens, the example prompt per run, throughput and truncation counts.

### Deviations from the plan
| Plan | Done | Why |
|---|---|---|
| NF4 fallback when VRAM < 18 GB | Dropped; a 24 GB GPU is required for 8B | Mixed precision would confound the model comparison; a 24 GB rental is cheap |
| 3-shot QA | 4-shot balanced | Avoids shifting the answer/abstain prior |
| Few-shot for Llama and Alif only | All three models | Qwen costs almost nothing |
| Colab notebooks | Local VS Code notebooks + terminal on the rented GPU (VS Code Remote-SSH, `tmux`) | Team request; notebook kernels die on SSH drops, `tmux` jobs do not |

### Known limitations
- Greedy decoding in batched kernels is deterministic only up to floating-point effects; reruns can differ in rare tokens.
- The instruction metrics are reference-based. Open-ended answers can be good and still score low, so human ratings (Phase 7) remain necessary.
- Alif-8B's revision is resolved at run time (not verified in advance) and recorded.
- The Llama-3.1 template date is fixed to "26 Jul 2024", as in the historical runs.

### Tests (written, not executed)
`tests/test_prompts.py` (fake tokenizer: truncation, budgets, few-shot structure, BOS handling, exemplar selection) and `tests/test_scoring.py`.

## Phase 2b — review of the team's data_v2 run (2026-12-05)
Inputs: `results_v2/phase2_data_build_v2/*`, `results_v2/logs/phase2b_build_v2.txt`, commit e706bdd. **Accepted.**
- **Translation-variant hypothesis confirmed.** 4,437 QA rows differ from their question's first row only in the Urdu context wording (0 label variants, 0 question variants). With variants resolved, all 11,466 questions are kept (pool: 5,811 answerable / 5,655 unanswerable). Answerable test questions with ≥ 2 gold answers: 138 (data_v1: 29), so multi-reference F1 now matters.
- 1,796 variant answers were not found verbatim in the canonical context and were skipped (they remain answers of other rows; no question lost).
- Instruction categories are balanced: train 500 each, dev 16–17, test 33–34. English scaffold labels stripped: 9,587 train, 166 test outputs.
- All isolation checks are zero; QA boilerplate n-grams: 292.
- **New issue found:** in test, the *sentiment* and *classification* references are one-word labels (mean 1.1–1.2 words; e.g. خوشی, سائنس) while the training outputs of the same categories are explanations (~23 words). chrF++/ROUGE-L would punish a correct answer with an explanation. Fix (pre-registered before any model output): secondary metrics `label_match` (reference words appear contiguously in the answer) and `label_exact`, for these two categories only; the primary metric is unchanged. Training data is not changed (that would be a data_v3).

## Phase 3 — local RTX 3050 amendment (2026-12-05, before any model output; config `phase3_local_v1`)
The team runs everything on one laptop GPU (RTX 3050 Laptop, 4 GB VRAM, 3.68 GB usable; 14 GB RAM; Python 3.11, torch 2.9.1+cu128). The rented-GPU plan is replaced. At the time of this amendment only the trivial baselines and historical runs had been scored (`results_v2/phase3_scores/`, every generation file "missing"), so this is not a post-hoc change.

### Decisions
1. **8B models (Llama-3.1-8B-Instruct, Alif-1.0-8B-Instruct): GGUF Q4_K_M through llama.cpp** (`llama-cpp-python==0.3.19`, prebuilt CUDA wheel) with 18 of 33 layers on the GPU (automatic back-off by 2 if loading fails; recorded in `run_info.json`). 16-bit (16 GB) is impossible; bitsandbytes 4-bit cannot offload layers to the CPU usefully with 14 GB RAM.
   - Files, pinned by commit: `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF@bf5b95e9…` `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (third-party conversion; tokenizer/chat template from `meta-llama/Llama-3.1-8B-Instruct@0e9e39f2…`), and `large-traversaal/Alif-1.0-8B-Instruct@03d549fb…` `model-Q4_K_M.gguf` (official).
   - Prompts are tokenized with the Hugging Face tokenizer (same truncation code for every model) and passed to llama.cpp as token IDs; the first prompt of every run is checked against the GGUF's own tokenizer (`gguf_tokenizer_agrees`).
   - Greedy as before (`temperature 0`, `repeat_penalty 1.0`, top-k 1). No log-probabilities from llama.cpp (they need `logits_all`, too much memory); Phase 5 confidence work will use the HF engine.
2. **Qwen2.5-1.5B-Instruct: transformers + bitsandbytes NF4** (double quantisation, bf16 compute), batch 4. bf16 weights (3.1 GB) leave no room for the 4k-token KV cache. NF4 is also exactly how the Phase 4 fine-tuned model will be loaded, so baseline vs fine-tuned is like-for-like.
3. **Alif prompt format.** Alif-8B ships no chat template. Its fine-tuning script (traversaal-ai/alif-urdu-llm, `Training/train_ft.py`, `prompt_with_input`) uses the Alpaca template: English header, `### Instruction:`, `### Input:`, `### Response:`, EOS. We render our system prompt as the Instruction and the user turn as the Input; few-shot turns become extra Input/Response pairs. Generation also stops at `### Instruction:` / `### Input:` / `### Response:` (`stop_string_cut` recorded per item). This replaces the generic plain fallback, which would have under-rated Alif.
4. **Reduced plan for the 8B models** (llama.cpp, one prompt at a time, est. 3–20 s/item): zero-shot QA test/dev/frozen, summaries test/frozen, instructions test; few-shot QA test/dev. Dropped for 8B: summary and instruction dev runs (only needed to choose zero- vs few-shot) and few-shot summaries (1-shot adds ≈1,100 prompt tokens to the slowest task). Qwen keeps the full plan. ≈4,050 items per 8B model (≈5–7 h), 5,250 for Qwen (≈2–4 h).
5. **Comparison family stays at 12.** The two 8B few-shot-summary tests are replaced by Qwen zero-shot vs Lead-2 and Qwen few-shot vs zero-shot (summaries). Dev selection: a model without a dev run for a task is zero-shot by design.
6. **Label metric** for sentiment/classification (see Phase 2b review) and a per-category instruction table in `SUMMARY.md`.
7. Long runs go in a terminal (`systemd-inhibit … | tee -a log`), one model per session, resumable every 10 items (llama.cpp) / 64 items (HF).

### Consequences for the paper
- The 8B results are **4-bit (Q4_K_M) results**, not BF16. They are comparable with each other (same quantisation, same engine) but not with published BF16 numbers. Qwen is NF4. State this in the paper's setup section.
- Mixed engines (llama.cpp for 8B, transformers for Qwen) are a documented confound for cross-size comparisons; the pre-registered tests that matter most (Llama vs Alif; each model vs trivial baselines; few- vs zero-shot within a model) are within-engine.

### Open decision — Phase 4
QLoRA of an 8B model needs ≈10–16 GB VRAM; impossible on 4 GB. Proposal: fine-tune **Qwen2.5-1.5B-Instruct** (QLoRA NF4, r 16, sequence length ≤ 1,536, batch 1 + accumulation, gradient checkpointing), compare it against its own Phase 3 baseline and against the 8B zero-shot references. Needs team confirmation before Phase 4 code is written.

### Tests (written, not executed)
`tests/test_prompts.py` (+ Alpaca template, BOS, input field, stop strings), `tests/test_scoring.py` (+ label metric, missing-dev selection), new `tests/test_phase3_config.py` (engines, pinned revisions, run plans, context fits, comparisons refer to planned runs).

## Phase 3 — amendment phase3_local_v2 (2026-12-10): Qwen back to 16-bit
**Observation.** The first Qwen run (laptop, NF4, zero-shot QA only) scored F1 12.69 on the frozen UQA set, against 33.74 for the historical midterm Qwen run with the **same revision, chat template and prompt** but float16 weights. The NF4 model abstained on 6 % of items (historical: 60 %) and 31 % of its answers hit the 48-token limit (sentences instead of spans). On test: F1 13.63, 347/1,000 at the limit.
**Interpretation.** This is a reproduction-check failure of the setup, not a property of Qwen: 4-bit NF4 changes a 1.5B model's behaviour substantially. NF4 had been chosen only to fit the 4 GB laptop GPU.
**Decision.** Qwen runs in 16-bit on the laptop: Qwen's official **fp16 GGUF** (`Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad511…`, `qwen2.5-1.5b-instruct-fp16.gguf`) through llama.cpp, 28 of 29 layers on the 4 GB GPU, n_ctx 6144 (Qwen keeps few-shot summaries). transformers fp16 (3.1 GB + KV cache) does not fit reliably in 3.68 GB. Weights are the same fp16 values as the historical run; the engine differs (llama.cpp vs transformers), so small token-level differences are expected. No log-probabilities for Qwen in Phase 3 (Phase 5 recomputes them if needed). Not a result-driven change of the method: the criterion is agreement with the historical run of the same model, which the frozen set exists for. The NF4 files are kept, renamed `qwen1.5b_nf4_partial`, and reported as a quantisation note (not part of the comparison family).
**Implication for Phase 4.** Evaluate fine-tuned Qwen with merged LoRA weights in 16-bit, not on an NF4 base, and re-check the frozen-set reproduction first.


## Phase 3 — run record and post-hoc abstention-variant analysis (2026-12-10)
**Run record.** All three models were generated on a rented 24 GB GPU (RunPod, VS Code Remote-SSH, code from GitHub commit `7304e10`), config `phase3_local_v2`, llama.cpp with `--n-gpu-layers 99` (all layers on the GPU; changes speed only, not the greedy outputs' definition). Generations: commit `ae9ce49`. Reproduction checks on the frozen sets: Qwen fp16 QA F1 35.65 vs 33.74 historical, summaries ROUGE-L 17.83 vs 18.07; Llama-8B summaries 21.97 vs 22.48 — all within the bootstrap CIs. The superseded NF4 Qwen scores are kept in `results_v2/phase3_scores_nf4_partial/` (log `results_v2/logs/phase3_score_nf4_partial.txt`).

**Observation (made AFTER seeing test outputs).** Llama-8B zero-shot QA scored F1 38.12 on the frozen set vs 51.23 for the historical Llama-8B (NF4) run. Item inspection: Llama-8B (Q4_K_M) zero-shot often writes the no-answer sentence without its final copula, `متن میں اس سوال کا جواب موجود نہیں۔` — 120/1,000 test outputs (108 on unanswerable items), 76/600 dev, 11/100 frozen. Both the strict (primary) and the pre-registered lenient detector require the full sentence, so these count as wrong answers. Few-shot Llama, Alif and Qwen produce this form at most once.

**Decision.** The pre-registered primary metric (strict) and the lenient secondary metric are **unchanged**, and every reported result, dev selection and the 12-test Holm family keep using strict. Added a third, explicitly **post-hoc sensitivity** detector `abstention="variant"` (`metrics.py`, `NO_ANSWER_VARIANT_URDU`): identical to strict, except that a prediction whose *whole* normalised token sequence equals the sentence without `ہے` also counts as an abstention. One fixed form only, chosen from the observed outputs, no other relaxations (no extra words, no lenient extraction). It is applied to **every** system, including the historical runs and the trivial baselines. `score_phase3.py` reports it as an extra column (`F1 variant†` with CI, `no-answer acc variant†`), repeats the six QA comparisons with it as a separate family (own Holm correction, `comparisons_abstention_variant.json`), and reports which QA setting dev would select under it. 

**Why this is legitimate and how to report it.** The variant is the same sentence with an omitted copula, a recognised abstention for a reader of Urdu; the analysis tests whether a conclusion depends on exact wording, it does not replace the result. Report both numbers side by side; state that the variant was defined after outputs were seen; never quote only the variant number. If a conclusion holds under strict but not under the variant (or the reverse), say so explicitly.

**Tests (written, not executed).** `tests/test_metrics.py` (+6: variant definition, accepted on unanswerable, still rejected by strict/lenient, false abstention on answerable, whole-prediction only, identical to strict otherwise), `tests/test_scoring.py` (+1: only variant items change), `tests/test_phase3_config.py` (+1: `score_task` keeps strict as primary and reports the variant separately).

## Phase 4 — amendment phase4_v1 (2026-12-10, written BEFORE any Phase 4 training or output): QLoRA of Llama-3.1-8B-Instruct
**Evidence used for the choice (Phase 3, test splits; strict primary metric, post-hoc variant in brackets).** QA: Llama-8B few-shot 57.24 is the best system; Llama zero-shot 37.48 (48.15†) with answerable F1 60.8 vs Alif 10.7 (Alif abstains on ~85 % of items and does not beat always-abstain: p = 0.56). Summaries: Llama zero-shot 23.18, best and significantly above Alif (+1.41, p_Holm 0.001) and lead-2 (+5.00). Instructions: Alif 30.90 is best (Llama 25.29); NOTE Alif-1.0-8B was itself fine-tuned on `large-traversaal/urdu-instruct`, the source of our instruction data, so its instruction score is a likely train/test-overlap advantage and is not a fair yardstick. Qwen-1.5B is below the trivial baselines on QA and summaries. The variant analysis does not change the choice: it removes the Llama-vs-Alif zero-shot QA gap (−2.39, p_Holm 0.85) but Llama keeps by far the higher answerable F1 and the best few-shot and summary results. **Decision: base model = `meta-llama/Llama-3.1-8B-Instruct@0e9e39f2…`** (same revision as the baselines). Hardware: one rented 24 GB GPU (RTX 3090 / A5000 / RTX 4090), Ampere or newer for bf16. This replaces the Qwen-1.5B proposal of `phase3_local_v1` (which only existed because of the 4 GB laptop).

**Training (pre-registered, `configs/phase4_qlora.yaml`).**
- Data: the data_v2 training files exactly as frozen in the manifest: `qa_train_main` (6,000; 3,000 answerable / 3,000 unanswerable), `summary_train` (3,000), `instruction_train` (3,000) = 12,000 examples, one shuffled multitask mix (seeded). No test or dev item is used for training.
- Format: the SAME prompts, system messages, Llama chat template (date string "26 Jul 2024") and source truncation budgets as the Phase 3 zero-shot baseline (`prompts.plan_prompt`), so training and evaluation prompts are identical. Target = reference answer (QA: first gold answer, or the exact no-answer sentence for unanswerable items) + `<|eot_id|>`, truncated to the task's output budget (48 / 256 / 512 tokens). **Loss on target tokens only** (prompt tokens masked with −100).
- QLoRA: base in 4-bit NF4 with double quantisation, bf16 compute; LoRA r 16, α 32, dropout 0.05, on all linear projections (q, k, v, o, gate, up, down). AdamW paged 8-bit, LR 2e-4, cosine schedule, 3 % warm-up, weight decay 0, max grad norm 1.0, effective batch 16 (1 × 16 accumulation), **1 epoch** (750 optimiser steps), gradient checkpointing, seed 20261210.
- Checkpoint selection: dev loss (fixed 300-item dev subset: 100 per task, seeded) every 75 steps; the checkpoint with the lowest dev loss is kept (`adapter_best`). No test data is looked at during training or selection.

**Deviations from the original plan (cost-driven, stated as limitations).** (1) Plan 4.4's pilot grid (LR {1e-4, 2e-4} × r {16, 64}) is dropped: it would cost ≈4 extra GPU runs. We use the standard QLoRA settings above (Dettmers et al. 2023 defaults) fixed in advance; no hyperparameter is tuned on dev or test, so the comparison stays unbiased, but our numbers are a lower bound of what tuning could reach. (2) Selection by dev loss instead of a dev generation metric (one cheap forward pass vs a full generation run per checkpoint). (3) Unsloth is not used (PEFT + transformers only: fewer moving parts, easier to understand).

**Evaluation (pre-registered).** Generation with vLLM in bf16, greedy, identical prompts/budgets to Phase 3, zero-shot, splits qa [test, dev, frozen], summarization [test, dev, frozen], instruction [test, dev], for TWO systems run in the same engine: `llama8b_bf16` (base model, no adapter: the matched control) and `llama8b_qlora` (base + LoRA adapter applied on the bf16 weights; the standard QLoRA deployment; the small NF4-train / bf16-inference mismatch is a documented limitation). This removes the quantisation/engine confound of comparing against the Phase 3 Q4_K_M runs. Scored with the unchanged Phase 3 scorer (strict primary metrics; lenient and the post-hoc variant† reported as secondary).
Pre-registered paired tests (TEST splits, permutation p, Holm over these 8):
1–3. `llama8b_qlora` vs `llama8b_bf16`, zero-shot, on qa / summarization / instruction (main question: does fine-tuning help?).
4. qa: `llama8b_qlora` vs Phase 3 `llama8b` few-shot (best Phase 3 QA system).
5. summarization: `llama8b_qlora` vs Phase 3 `llama8b` zero-shot (best Phase 3 summary system).
6. instruction: `llama8b_qlora` vs Phase 3 `alif8b` zero-shot (best Phase 3 instruction system; overlap caveat above).
7. qa: `llama8b_qlora` vs always-abstain. 8. summarization: `llama8b_qlora` vs lead-2.
Tests 4–6 compare across engines/quantisation (bf16 vLLM vs Q4_K_M llama.cpp) and are reported with that caveat. Descriptive (not tested): `llama8b_bf16` vs Phase 3 Q4 `llama8b` zero-shot = size of the quantisation/engine effect.
Expected-outcome risks written down in advance: fine-tuning on 50 % unanswerable QA should raise no-answer accuracy and make abstentions use the exact sentence (so part of any strict-F1 QA gain is format — the variant† column quantifies it); summary references are short (XL-Sum), so a gain in ROUGE-L is expected partly from length matching (report output length).

**Cost plan.** Smoke (20 steps, 64 examples) → full training (estimate 2–4 h on a 24 GB card; the smoke run's s/step gives the real estimate) → vLLM evaluation of both systems (estimate < 1 h) on the same pod. Checkpoints in `/workspace` (pod volume), resumable. Adapter (~170 MB) not committed to git (GitHub 100 MB limit): downloaded via VS Code; generations and training logs are committed.

### Phase 4 code (written 2026-12-10, NOT executed)
`configs/phase4_qlora.yaml`; `src/urdu_assistant/sft.py` (training examples = Phase 3 zero-shot prompt + answer + `<|eot_id|>`, loss mask, seeded mix and dev subset, padding); `scripts/finetune_qlora.py` (PEFT + transformers Trainer, NF4 QLoRA, dev-loss checkpoint selection, resumable, `--smoke`); LoRA support in `generation.py` (vLLM `LoRARequest`, HF/PEFT fallback) and `generate_baselines.py` (`lora:` in a model spec, adapter SHA-256 recorded in run_info); `score_phase3.py` takes `scores_dir`, a config-defined comparison family and read-only `reference_generations` (Phase 3 behaviour unchanged when absent); `requirements-phase4.txt`. Tests (not executed): `tests/test_sft.py` (mask, prompt identical to evaluation, no-answer target, budget cuts, seeded mix/dev subset, padding), `tests/test_phase4_config.py` (prompts/budgets identical to Phase 3, same revision, control differs only by the adapter, pre-registered hyperparameters, 8 comparisons valid, Phase 3 family unchanged).
- 2026-12-11 (before the first training step): the pod's transformers no longer accepts `warmup_ratio`; the script now passes the same 3 % as `warmup_steps` = round(0.03 × 750) = 22 optimiser steps. No change to the pre-registered schedule. Also: `.env` now takes priority over a shell `HF_TOKEN` (the pod had a placeholder set). Pod GPU: NVIDIA RTX PRO 4000 Blackwell, 24 GB.

## Phase 4 — Results review (2026-12-12; statically read from the committed files, nothing re-run)
**Run record.** Training (`results_v2/phase4_training/train_info.json`): full run, 12,000 examples / 9.42 M tokens, 750 steps, 3.5 h (16.7 s/step), peak VRAM 17.1 GB, NVIDIA RTX PRO 4000 Blackwell 24 GB. Dev loss 0.789 (step 75) → **0.692 at step 375 (selected)** → 0.710 at step 750: the second half of the epoch over-fits slightly, so selection worked as intended. Generation (`phase4_generations/*/run_info.json`): vLLM bf16 on a different pod (RTX PRO 4500 Blackwell 32 GB; engine/precision identical to the plan). Adapter SHA-256 in run_info (b0e582d1…) = train_info = the local `phase4_adapters/llama8b_qlora/adapter_best` file → the evaluated adapter is the selected checkpoint. All planned splits present with full item counts.

**Results (TEST, strict primary; all 8 pre-registered tests except #6 significant, p_Holm 0.0008).**
- QA F1 69.69 vs base bf16 53.06 (+16.6) vs Phase 3 best (Llama Q4 few-shot) 57.24 (+12.5) vs always-abstain 50.00 (+19.7). Variant† F1 identical (69.69): the fine-tuned model always writes the exact no-answer sentence.
- Summaries ROUGE-L 31.76 vs base 23.22 (+8.5) vs lead-2 18.18 (+13.6).
- Instructions chrF 31.86 vs base 25.46 (+6.4); vs Alif 30.90: +0.96, p = 0.30 (not significant; Alif overlap caveat).
- Quantisation/engine effect (descriptive): base bf16 vLLM vs Phase 3 Q4_K_M llama.cpp, zero-shot QA 53.06 vs 37.48 (strict) / 48.15 (variant†); summaries 23.22 vs 23.18 (none).
- Frozen QA: 70.00 vs historical Llama NF4 51.23.

**Risks written down in advance — what happened.**
- *QA gain is largely abstention behaviour.* On answerable test items the fine-tuned model abstains on **41.0 %** (base 5.6 %, Phase 3 few-shot 13.2 %), so answerable F1 FALLS (50.6 vs 59.1). When it does answer it is far more precise (F1 85.7 vs 62.6; EM 70.2 vs 35.2; 3.3 vs 6.6 tokens). No-answer accuracy 88.8 % (base 47.0 %). Training data was exactly 50 % unanswerable, so this is over-abstention, not a skewed prior. Must be reported next to the headline F1; it is the motivation for Phase 5 (C1: answer/abstain threshold tuned on dev).
- *Summary gain partly length matching.* Median words: fine-tuned 26, base 49, references 32.
- *Instruction label exact* stays 0 % (answers remain sentences, not bare labels); label match 80.6 % (base 83.6 %).

## Phase 5 — pre-registration phase5_v1 (2026-12-12; after the Phase 4 scores, BEFORE any confidence score exists)
**Why.** Phase 4's fine-tuned Llama abstains on 41.0 % of answerable test questions (base 5.6 %) although its training QA data was exactly 50 % unanswerable; when it answers it is very precise (F1 85.7). Plan task 5.2: decide answer vs abstain from the model's own probabilities with a threshold tuned on dev only, instead of taking the greedy output.

**Method (`configs/phase5_answerability.yaml`, `src/urdu_assistant/answerability.py`).** Systems: `llama8b_qlora` and its control `llama8b_bf16`, same vLLM bf16 engine, adapter, prompts, budgets and chat template as Phase 4 (read from `configs/phase4_qlora.yaml`). QA splits dev (600), test (1000), frozen (100). Per item:
1. `lp_abstain` = log P(exact no-answer sentence | prompt), teacher-forced (end-of-turn token excluded).
2. Top-5 first tokens of the answer (log-probs from the model); each is continued greedily up to the 48-token budget. A candidate counts as an abstention if it is the strict no-answer sentence, the post-hoc variant (without final ہے), or contains the full no-answer sentence. `lp_answer` = highest sequence log-prob (first token + continuation, end-of-turn excluded) among the NON-abstention candidates; if all 5 are abstentions, `lp_answer` = −inf (the item is always abstained on).
3. Primary score: `margin = lp_abstain − lp_answer`. Decision: abstain if margin ≥ τ, else output the best non-abstention answer.
4. τ maximises strict token F1 on DEV over all midpoints of the sorted dev margins (plus ±inf); ties → τ closest to 0. Test and frozen data are never used to choose anything.
Sanity check recorded, not a result: candidate 1 (top first token + greedy) should reproduce the Phase 4 greedy prediction; the agreement rate is reported (floating-point differences between runs can change a few items).

**Reported (TEST; frozen descriptive).** Strict F1, answerable F1, no-answer accuracy, false abstentions for greedy vs threshold. Risk–coverage curve (items answered in order of increasing margin; risk = 1 − mean F1 over answered items, answering an unanswerable item = 0), AURC (lower is better), and the oracle AURC as a reference. Detection of unanswerable items: AUROC of the margin. Calibration of p_unanswerable = sigmoid(margin) = P(abstain)/(P(abstain)+P(answer)): ECE (10 equal-width bins), Brier score, reliability table/plot. Pre-registered paired tests (TEST strict F1, sign-flip permutation, Holm over 3): qlora threshold vs qlora greedy; bf16 threshold vs bf16 greedy; qlora threshold vs bf16 threshold.

**Limitations stated in advance.** Sequence log-probs favour shorter strings; the abstention sentence (~10 tokens) is compared with answers of 1–48 tokens, and no length normalisation is used (one pre-registered score, not a search over variants). Top-5 first tokens is an approximation of "the best answer". sigmoid(margin) treats the two strings as the only options, so calibration is relative, not a true probability. Plan task 5.1 (QA-only SFT with 0/33/50 % unanswerable) and 5.4 are NOT run in phase5_v1 (≈3 extra training runs); they stay optional.

### Phase 5 code (written 2026-12-12, NOT executed)
`configs/phase5_answerability.yaml`; `src/urdu_assistant/answerability.py` (pure functions: abstention check, best answer, margin, threshold search, risk–coverage/AURC, AUROC, ECE, Brier, reliability bins); `scripts/compute_confidence.py` (GPU, vLLM: teacher-forced `prompt_logprobs` for the no-answer sentence, top-k first tokens, greedy continuations; resumable; `--smoke`); `scripts/score_phase5.py` (CPU: τ on dev, scores, curves, tests, plots, `SUMMARY.md`). Tests (not executed): `tests/test_answerability.py`, `tests/test_phase5_config.py`.

## Phase 5 — Results review (2026-12-12; read from the committed confidence files and the team's scorer output, nothing re-run by the assistant)
**Run record.** `results_v2/phase5_confidence/` (commit 0ca95b9): both systems × dev 600 / test 1000 / frozen 100, complete. vLLM 0.35.0 on an RTX PRO 4500 Blackwell (32 GB); adapter SHA-256 b0e582d1… = the Phase 4 adapter. Pod setup note: Debian's PyJWT blocked `pip install vllm` (fixed with `pip install --ignore-installed PyJWT`). Sanity check: the rank-1 candidate reproduces the Phase 4 greedy output for 99.1 % (qlora) / 93.3 % (bf16) of test items (bf16 answers are longer, so floating-point differences between runs change more of them; recorded, not a result). Every item had at least one non-abstention candidate.

**Results (TEST, strict F1; τ from dev: qlora 0.870, bf16 −4.750).**
- Fine-tuned: greedy 69.69 → threshold **71.95** (+2.26, p_Holm 0.014). False abstentions 205 → 129 of 500 (answerable F1 50.6 → 61.3); answers on unanswerable 56 → 87 (no-answer acc 88.8 → 82.6). The threshold trades some correct abstentions for many recovered answers.
- Base: 53.06 → 64.48 (+11.42, p_Holm 0.0003): the base model over-ANSWERS (265/500 unanswerable answered) and the threshold moves it the other way (τ strongly negative).
- Fine-tuned vs base, both thresholded: +7.48 (p_Holm 0.0003): fine-tuning helps beyond a better decision rule.
- Detection/selective QA: AUROC for unanswerable 0.866 vs 0.824; AURC 0.369 vs 0.477 (oracle 0.261 / 0.323). Calibration of sigmoid(margin): ECE 0.166 vs 0.218, Brier 0.187 vs 0.229 — the relative score is informative but not calibrated (expected, stated in advance).
- Frozen (descriptive): fine-tuned 70.00 → 76.66; base 48.74 → 62.34.
**Conclusion.** C1: the model's own log-probabilities separate answerable from unanswerable questions well (AUROC ≈ 0.87), and a dev-tuned threshold fixes part of the over-abstention that fine-tuning introduced; the remaining gap (129 false abstentions) is the main QA error source. Tasks 5.1/5.4 (unanswerable-ratio SFT ablation) not run.

## Phase 7 — reporting and human-evaluation code (written 2026-12-12, NOT executed)
Hardware from now on: the local laptop (RTX 3050 4 GB); these steps need NO GPU.
- 7.2 + 7.5 `scripts/final_report.py` → `results_v2/final_report/` (RESULTS.md, main_results_test.csv, efficiency.csv): copies numbers from the committed Phase 3/4/5 score files and run/train info (no recomputation); every pre-registered test listed with its own Holm family (Phase 3: 12, Phase 4: 8, Phase 5: 3). The rejected NF4 Qwen run (`*_partial`) is excluded; generation timings from resumed runs are flagged as "last session only".
- 7.3 `scripts/make_human_eval_sheets.py` + `src/urdu_assistant/human_eval.py` → `results_v2/human_eval/blank_sheets/` (UTF-8-BOM CSVs, all rating columns empty) and `KEY_do_not_share/` (letter → system). Seed 20261212. QA gold audit 200 (100/100); summaries 60 × {llama8b_qlora, llama8b_bf16 (Phase 4), alif8b Q4 (Phase 3)} blind A/B/C, fluency/faithfulness/coverage 1–5; instructions 60 (10 per category) qlora vs bf16 blind A/B, correctness + Urdu quality 1–5 and preference. Two independent raters per sheet. Refuses to overwrite existing sheets. A scorer for the returned sheets (agreement + paired results) will be written once real ratings exist; no rating is ever filled in by the assistant.
- Tests (not executed): `tests/test_human_eval_and_report.py`.

## Phase 7.7 — README and paper skeleton (2026-12-12)
- `README.md` rewritten (was one line): results summary copied from `results_v2/final_report/RESULTS.md`, data table, setup, per-phase reproduction commands (checked against each script's argparse options), adapter-not-in-git note, limitations. No new numbers.
- `report/final_paper.tex` (new; IEEE conference class, same as `IEEE_FORMAT.tex`): every number copied from RESULTS.md / phase5 SUMMARY.md / train_info; red TODO markers for author names, related-work prose, human evaluation (must stay empty until real ratings exist), Phase 6, conclusion, and a check of all bibliography entries (Alif reference left as TODO). The proposal, midterm report and `IEEE_FORMAT.tex` are untouched.
- `.gitignore`: `results_v2/human_eval/KEY_do_not_share/` (answer key hidden from raters; rebuilt exactly by the seeded sheet script).

## Phase 6 — pre-registration phase6_v1 (2026-12-12; BEFORE any Phase 6 data or output exists)
**Decision (team, 2026-12-12).** No human-written Roman Urdu questions (plan 6.4 dropped): no public Roman Urdu QA set exists (searched: Dakshina, Roman-Urdu-Parl, Roman-Urdu MS MARCO, UQA/UQuAD). Phase 6 uses SYNTHETIC Roman Urdu questions plus a human-romanized transliteration check (Dakshina). Stated as the main limitation of C2.

**Data (`scripts/build_roman_data.py`, `configs/phase6_roman.yaml`).** 300 QA test items (150 answerable / 150 unanswerable, seeded). Contexts stay in Urdu script; only the question changes (the realistic case: a user types a question in Roman Urdu about an Urdu document). Clean Roman question = `Mavkif/m2m100_rup_ur_to_rur` (pinned) on the Urdu question. Noisy versions = rule-based spelling variation (`roman.SPELLING_RULES`: vowel doubling/shortening, ai/e, ee/i, oo/u, w/v, q/k, dropped inner vowels ...), each word changed with probability 0.15 / 0.30 / 0.50 (levels 1–3), seeded per item. Back-transliteration = `Mavkif/m2m100_rup_rur_to_ur` (pinned) + punctuation mapping (? , . → ؟ ، ۔). Dakshina: 500 seeded sentences of the official Urdu romanized TEST split, Roman → Urdu.

**Conditions (9, same items/context/prompt).** urdu (control), roman_direct, roman_pipeline, noisy{1,2,3}_direct, noisy{1,2,3}_pipeline. System: `llama8b_qlora` (Phase 4 adapter). Engine: on the laptop, llama.cpp with Phase 3's Q4_K_M GGUF of the same Llama revision + the adapter converted to GGUF (f16); on a rented GPU, vLLM bf16 exactly as Phase 4. All conditions run in the same engine, so condition differences are not confounded; the Urdu control vs the Phase 4 bf16 result on the same 300 items is reported as the engine effect.

**Metrics.** Strict token F1 (primary), answerable F1, no-answer accuracy per condition with bootstrap CIs. Cross-script consistency vs the urdu condition: same normalised answer, same answer/abstain decision. Error propagation (6.6): F1 of pipeline conditions bucketed by CER of the back-transliterated question vs the original ([0,5), [5,15), [15,30), [30,∞) %). Transliteration quality: Dakshina CER/WER (Roman→Urdu) and round-trip CER on the 300 questions per noise level. Pre-registered paired tests (sign-flip permutation, Holm over 4): roman_direct vs urdu; roman_pipeline vs urdu; roman_pipeline vs roman_direct; noisy3_pipeline vs roman_pipeline.

**Limitations stated in advance.** (1) Synthetic questions come from the same model family that transliterates them back, so the clean round trip is optimistic; the noise levels partly counter this but are rule-based, not human. (2) The transliteration models were fine-tuned on Dakshina and the held-out sentences are undocumented, so Dakshina scores are an upper bound (plan 6.1 overlap check cannot be completed; documented instead). (3) The laptop engine (Q4 + GGUF adapter) differs from Phase 4's bf16. (4) Mixed-script SFT (plan 6.5, last part) is not run.

### Phase 6 code (written 2026-12-12, NOT executed)
`configs/phase6_roman.yaml`; `src/urdu_assistant/roman.py` (pure: script detection/runs, punctuation mapping, spelling-noise rules, condition → question field, CER buckets); `src/urdu_assistant/transliteration.py` (M2M100 wrapper with the prototype's calling convention, mixed-script pipeline step); `scripts/build_roman_data.py` (items, Roman + noise, back-transliteration, Dakshina sample; hash manifest `data/manifests/phase6_roman_v1.json`); `scripts/generate_roman_qa.py` (9 conditions, item-major order for llama.cpp prefix reuse, resumable, `--engine llamacpp|vllm`, `--smoke`); `scripts/score_phase6.py`. `generation.py`: the llama.cpp engine accepts a GGUF LoRA (`lora_path`); Phase 3 behaviour unchanged when no adapter is given. Tests (not executed): `tests/test_roman.py`. Laptop run steps: COLAB_EXECUTION_GUIDE.md, Phase 6.

### Phase 6 results review (2026-12-12)
Run on the laptop (RTX 3050, llama.cpp Q4_K_M + GGUF LoRA f16, 18 GPU layers): 2,700 answers in 172 min, 5 hit the
length limit, 10 inputs truncated. Adapter conversion: llama.cpp `convert_lora_to_gguf.py --base-model-id` (a local
config-only folder fails with recent llama.cpp). Test F1 (strict): urdu 64.01, roman_direct 54.67, roman_pipeline 62.54,
noisy3_pipeline 57.14. Pre-registered tests (Holm over 4): direct−urdu −9.33 (0.0004); pipeline−urdu −1.47 (0.277, n.s.);
pipeline−direct +7.87 (0.0012); noisy3_pipeline−pipeline −5.40 (0.0116). Engine effect on the same 300 items: bf16 65.23
vs Q4 64.01. Round-trip CER 5.32 (clean) → 13.46 (noisy3); Dakshina CER 9.25 (upper bound on quality). CER buckets are not
monotonic for clean/noisy2 (small n in the top buckets): reported, not interpreted as a trend. Added to
final_report.py (section + Phase 6 test family + efficiency row) and to the paper.
