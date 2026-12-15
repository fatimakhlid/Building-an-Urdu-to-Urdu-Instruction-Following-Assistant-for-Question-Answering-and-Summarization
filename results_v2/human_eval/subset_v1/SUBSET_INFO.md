# Human evaluation, reduced subset (subset_v1)

Fixed before any rating started, by `scripts/make_human_eval_subset.py` (rule in its docstring).
The full blank sheets remain in `../blank_sheets/` unchanged.

| Sheet | Rows | Minutes per row | Hours per rater |
|---|---:|---:|---:|
| 1_qa_gold_audit.csv | 60 | 2 | 2.0 |
| 2_summaries_rating.csv | 30 | 4 | 2.0 |
| 3_instructions_pairwise.csv | 30 | 2 | 1.0 |
| 4_qa_answers_pairwise.csv | 30 | 2.5 | 1.2 |

Every row is rated by TWO raters independently. Suggested split for four people:
- Raters 1 and 2: sheets 2 and 4 (about 3.3 h each).
- Raters 3 and 4: sheets 1 and 3 (about 3.0 h each).

Save each filled copy as `<sheet name>_<INITIALS>.csv` (e.g. `2_summaries_rating_FK.csv`) in
`results_v2/human_eval/ratings/`, then run `python scripts/score_human_eval.py`.

Note on sheet 4: in 18 of the 30 sampled items both systems gave the same answer (the sample is random,
not chosen for disagreement). Those rows still measure correctness and grounding; their preference is
expected to be `tie`. Preference percentages must be reported with this in mind.
