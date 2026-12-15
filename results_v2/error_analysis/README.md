# Qualitative error analysis (30 diagnostic cases)

- `review_cases.html`: the 30 cases selected by the independent audit (`progress-review/check_results.py`): 5 per
  group, eligible test IDs sorted by SHA-256. Full passages and articles are there.
- `error_review_sheet.csv`: one row per case with input, reference, the final system's output, and a
  **proposed** error category written by the assistant. **The team must check each row** (`team_agrees`,
  `team_category_if_different`, `team_notes`) against the passage before anything goes in the paper.

**These cases were selected to be uneven, so they show what kinds of error occur. Counts across them say
nothing about how often each error happens on the test set; quote examples, not percentages.**

## Proposed categories (pending team verification)

| Group (5 cases each) | Proposed pattern |
|---|---|
| Answerable question refused | Over-abstention (2, 3, 5); mixed-script question (4); questionable reference (1) |
| New answer on a question labelled unanswerable | Plausible distractors from adversarial SQuAD 2.0-style questions (6, 7, 8, 10); one possible label error (9) |
| Answer with zero token overlap | Adjacent or incomplete span (11, 13, 15); correct answer penalised by morphology (12); translation ambiguity (14) |
| Roman pipeline lost F1 | Transliteration lost a key word or name (17–20); one flip with an unchanged question = generation inconsistency (16) |
| Summary with ROUGE-L < 15 | Wrong main event (22, 23); different but valid focus (21); faithful paraphrase (24); partial coverage (25) |
| Classification/sentiment label absent | Ambiguous labels/references (26, 30); wrong label (28); off-list label (29); repetition loop (27) |
