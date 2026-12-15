# Guide for raters (native Urdu speakers)

Thank you for helping. Please work ALONE (do not discuss items with the other rater) and rate every row.
Each sheet is rated by TWO raters. Make a copy of each CSV named with your initials, e.g.
`2_summaries_rating_FK.csv`, and fill in only the empty columns. Do not change any other column.
The system names are hidden on purpose (A/B/C are shuffled per row). Do not try to guess them.

## Sheet 1: QA gold audit (`1_qa_gold_audit.csv`)
For each question and its text (متن):
- `gold_is_correct`: is the gold answer correct and supported by the text? `yes` / `no` / `partly`.
  For items labelled unanswerable, write `NA`.
- `really_unanswerable`: can the question NOT be answered from the text? `yes` / `no`.
- `better_answer`: if the gold answer is wrong or incomplete, write the correct short answer copied from the text.
- `notes`: optional (e.g. the question is unclear, bad translation).

## Sheet 2: summaries (`2_summaries_rating.csv`)
Read the article, then rate each summary A, B and C from 1 (very bad) to 5 (very good):
- `fluency`: is it natural, grammatical Urdu?
- `faithfulness`: is everything in the summary supported by the article? (5 = no invented or wrong facts)
- `coverage`: does it state the main event of the article?

## Sheet 3: instructions (`3_instructions_pairwise.csv`)
The reference answer is shown only as a guide; other good answers are possible.
- `correct_A`, `correct_B`: 1–5, is the response correct and does it follow the instruction?
- `urdu_quality_A`, `urdu_quality_B`: 1–5, is it clear, natural Urdu?
- `preference`: which response is better overall? `A`, `B` or `tie`.

Expected time: about 2 minutes per QA item, 4 minutes per summary row, 2 minutes per instruction row.

## Sheet 4: model answers to questions (`4_qa_answers_pairwise.csv`)
Read the text (متن) and the question. Two systems answered (A and B, order shuffled). An answer may be the
sentence "متن میں اس سوال کا جواب موجود نہیں ہے۔" (= the system says the text does not answer the question).
Judge from the TEXT only; no reference answer is shown on purpose.
- `correct_A`, `correct_B`: `yes` / `partly` / `no`. A refusal is `yes` only if the text really does not answer.
- `grounded_A`, `grounded_B`: is the answer taken from / supported by the text? `yes` / `no`; `NA` for a refusal.
- `abstention_ok_A`, `abstention_ok_B`: was the decision to answer or to refuse the right one? `yes` / `no`.
- `preference`: which is better overall? `A`, `B` or `tie`.
Expected time: about 2.5 minutes per row.
