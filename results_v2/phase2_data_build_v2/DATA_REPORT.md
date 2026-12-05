# Phase 2 — Data build report (data_v2)

## Files

| file | rows | composition | sha256 (first 12) |
|---|---:|---|---|
| `data/processed/data_v2/qa_test.jsonl` | 1000 | 500 answerable / 500 unanswerable | `43967203529b` |
| `data/processed/data_v2/qa_dev.jsonl` | 600 | 300 answerable / 300 unanswerable | `d848762d0c0d` |
| `data/processed/data_v2/qa_train_pool.jsonl` | 9000 | 6000 answerable / 3000 unanswerable | `d880241b580e` |
| `data/processed/data_v2/qa_train_main.jsonl` | 6000 | 3000 answerable / 3000 unanswerable | `5b4b5d8ac454` |
| `data/processed/data_v2/qa_train_ratio33.jsonl` | 6000 | 4000 answerable / 2000 unanswerable | `30651c2a994c` |
| `data/processed/data_v2/qa_train_ratio00.jsonl` | 6000 | 6000 answerable / 0 unanswerable | `49d03302fbe2` |
| `data/processed/data_v2/summary_test.jsonl` | 500 |  | `e5a522d0e58a` |
| `data/processed/data_v2/summary_dev.jsonl` | 300 |  | `32c83a5683e9` |
| `data/processed/data_v2/summary_train.jsonl` | 3000 |  | `2e97486ce5a8` |
| `data/processed/data_v2/instruction_dev.jsonl` | 100 |  | `86483bf26ea3` |
| `data/processed/data_v2/instruction_test.jsonl` | 200 |  | `1eb6fa682353` |
| `data/processed/data_v2/instruction_train.jsonl` | 3000 |  | `579a56f3241b` |

## Sources

- **uqa**: `uqa/UQA` @ `92455d5936280a83aa750edb12753f4a95488b7c` · card licence `None` · note: HF card: CC BY 4.0; LREC-COLING 2024 paper: CC BY-NC 4.0 -> treat as non-commercial
- **xlsum**: `GEM/xlsum` @ `00487191b2aa0461a3bb4783f5aba00fb432dbd2` · card licence `None` · note: CC BY-NC-SA 4.0
- **urdu_instruct**: `large-traversaal/urdu-instruct` @ `ef3bd1c37d13702335f57801d459f8c3818152c7` · card licence `cc-by-sa-4.0` · note: CC BY-SA 4.0 (dataset card, checked in the 2026-12-03 inspection)

## Filtering and grouping

```json
{
  "qa": {
    "grouping": {
      "test_source": {
        "rows_in": 16824,
        "variant_rows_context": 4437,
        "variant_answer_not_in_canonical_context": 1796,
        "questions_with_multiple_rows": 2993,
        "questions_out": 11466
      },
      "train_source": {
        "rows_in": 124745,
        "questions_out": 124745
      }
    },
    "resolve_context_variants": true,
    "test_source_pool_before_sampling": {
      "answerable": 5811,
      "unanswerable": 5655
    },
    "dev_heldout_titles": {
      "configured": 60,
      "used": 60
    },
    "train_filter": {
      "answer_too_long": 1469,
      "frozen_eval_article": 28000,
      "heldout_dev_article": 16623,
      "context_too_long": 130,
      "eval_context_ngram_overlap": 50,
      "eval_context_exact": 1
    },
    "train_candidates": {
      "answerable": 55581,
      "unanswerable": 22891
    },
    "diagnostics": {
      "validation_titles_also_in_train_titles": 0,
      "context_words_test": {
        "n": 1000,
        "mean": 162.2,
        "median": 143.5,
        "p95": 271,
        "max": 770
      },
      "context_words_train_main": {
        "n": 6000,
        "mean": 150.4,
        "median": 138.0,
        "p95": 272,
        "max": 442
      },
      "answers_per_test_question": {
        "1": 362,
        "2": 119,
        "3": 19
      },
      "answers_per_question_in_test_source_pool": {
        "1": 4192,
        "2": 1398,
        "3": 207,
        "4": 14
      }
    }
  },
  "summary": {
    "files_used": {
      "train": [
        "urdu/xlsum-train.parquet"
      ],
      "validation": [
        "urdu/xlsum-validation.parquet"
      ],
      "test": [
        "urdu/xlsum-test.parquet"
      ]
    },
    "rows_in": {
      "train": 67665,
      "validation": 8458,
      "test": 8458
    },
    "hygiene_test": {
      "frozen_overlap_gem_id": 50
    },
    "hygiene_dev": {},
    "hygiene_train": {
      "summary_length_out_of_range": 447,
      "article_too_short": 20
    },
    "train_filter_until_target": {
      "summary_length_out_of_range": 206,
      "eval_ngram_overlap": 35,
      "article_too_long": 255,
      "low_summary_support_in_article": 122,
      "summary_copied_from_article": 3
    },
    "diagnostics": {
      "test_text_words": {
        "n": 500,
        "mean": 484.4,
        "median": 406.5,
        "p95": 1016,
        "max": 1467
      },
      "test_summary_words": {
        "n": 500,
        "mean": 32.8,
        "median": 32.0,
        "p95": 51,
        "max": 61
      },
      "dev_text_words": {
        "n": 300,
        "mean": 460.9,
        "median": 395.0,
        "p95": 904,
        "max": 1367
      },
      "dev_summary_words": {
        "n": 300,
        "mean": 33.4,
        "median": 32.0,
        "p95": 53,
        "max": 64
      },
      "train_text_words": {
        "n": 3000,
        "mean": 420.0,
        "median": 372.5,
        "p95": 869,
        "max": 1097
      },
      "train_summary_words": {
        "n": 3000,
        "mean": 33.4,
        "median": 32.0,
        "p95": 52,
        "max": 60
      }
    }
  },
  "instruction": {
    "splits_available": {
      "train": 51686,
      "test": 1084
    },
    "columns": [
      "category",
      "instruction",
      "output"
    ],
    "column_mapping": {
      "instruction": "instruction",
      "input": null,
      "output": "output",
      "category": "category"
    },
    "sampling": "balanced",
    "strip_english_labels": true,
    "filter_train": {
      "excluded_category": 10001,
      "instruction_not_urdu_script": 1024,
      "output_not_urdu_script": 1766,
      "translation_or_english_request": 29
    },
    "english_labels_stripped_train": 9587,
    "categories_after_filter_train": {
      "ethics": 9000,
      "qa": 8124,
      "reasoning": 7776,
      "generation": 5905,
      "classification": 4170,
      "sentiment": 3891
    },
    "categories_before_train": {
      "translation": 10001,
      "reasoning": 9590,
      "ethics": 9002,
      "qa": 8177,
      "generation": 5907,
      "classification": 4662,
      "sentiment": 4347
    },
    "filter_test": {
      "excluded_category": 161,
      "output_not_urdu_script": 30,
      "instruction_not_urdu_script": 80
    },
    "english_labels_stripped_test": 166,
    "categories_after_filter_test": {
      "ethics": 156,
      "qa": 148,
      "generation": 144,
      "reasoning": 137,
      "classification": 129,
      "sentiment": 99
    },
    "categories_before_test": {
      "reasoning": 170,
      "translation": 161,
      "ethics": 156,
      "sentiment": 152,
      "classification": 152,
      "qa": 149,
      "generation": 144
    },
    "heldout_source": "official test split",
    "train_filter": {
      "heldout_output_exact": 268,
      "heldout_ngram_overlap": 12,
      "heldout_prompt_exact": 1
    },
    "categories_instruction_dev": {
      "ethics": 17,
      "generation": 17,
      "classification": 17,
      "qa": 17,
      "sentiment": 16,
      "reasoning": 16
    },
    "output_words_by_category_instruction_dev": {
      "classification": {
        "n": 17,
        "mean": 1.1,
        "median": 1,
        "p95": 1,
        "max": 2
      },
      "ethics": {
        "n": 17,
        "mean": 19.8,
        "median": 19,
        "p95": 25,
        "max": 27
      },
      "generation": {
        "n": 17,
        "mean": 43.2,
        "median": 45,
        "p95": 51,
        "max": 60
      },
      "qa": {
        "n": 17,
        "mean": 14.4,
        "median": 12,
        "p95": 28,
        "max": 32
      },
      "reasoning": {
        "n": 16,
        "mean": 15.4,
        "median": 14.5,
        "p95": 28,
        "max": 30
      },
      "sentiment": {
        "n": 16,
        "mean": 1.1,
        "median": 1.0,
        "p95": 1,
        "max": 2
      }
    },
    "categories_instruction_test": {
      "sentiment": 34,
      "reasoning": 34,
      "ethics": 33,
      "qa": 33,
      "classification": 33,
      "generation": 33
    },
    "output_words_by_category_instruction_test": {
      "classification": {
        "n": 33,
        "mean": 1.2,
        "median": 1,
        "p95": 2,
        "max": 3
      },
      "ethics": {
        "n": 33,
        "mean": 20.5,
        "median": 21,
        "p95": 26,
        "max": 26
      },
      "generation": {
        "n": 33,
        "mean": 41.0,
        "median": 41,
        "p95": 54,
        "max": 64
      },
      "qa": {
        "n": 33,
        "mean": 15.7,
        "median": 13,
        "p95": 27,
        "max": 32
      },
      "reasoning": {
        "n": 34,
        "mean": 15.8,
        "median": 16.0,
        "p95": 26,
        "max": 49
      },
      "sentiment": {
        "n": 34,
        "mean": 1.1,
        "median": 1.0,
        "p95": 1,
        "max": 2
      }
    },
    "categories_instruction_train": {
      "classification": 500,
      "reasoning": 500,
      "sentiment": 500,
      "qa": 500,
      "generation": 500,
      "ethics": 500
    },
    "output_words_by_category_instruction_train": {
      "classification": {
        "n": 500,
        "mean": 22.8,
        "median": 23.0,
        "p95": 30,
        "max": 48
      },
      "ethics": {
        "n": 500,
        "mean": 20.8,
        "median": 20.0,
        "p95": 27,
        "max": 34
      },
      "generation": {
        "n": 500,
        "mean": 40.6,
        "median": 40.0,
        "p95": 55,
        "max": 80
      },
      "qa": {
        "n": 500,
        "mean": 12.8,
        "median": 12.0,
        "p95": 24,
        "max": 34
      },
      "reasoning": {
        "n": 500,
        "mean": 15.7,
        "median": 16.0,
        "p95": 30,
        "max": 64
      },
      "sentiment": {
        "n": 500,
        "mean": 22.6,
        "median": 22.0,
        "p95": 33,
        "max": 55
      }
    }
  }
}
```

## Contamination

```json
{
  "qa": {
    "ngram_index_size": 193679,
    "boilerplate_ngrams": 292
  },
  "summary": {
    "ngram_index_size": 410265,
    "boilerplate_ngrams": 0
  },
  "instruction": {
    "ngram_index_size": 16302,
    "boilerplate_ngrams": 0
  },
  "final_checks": {
    "qa_train_vs_eval_ids": 0,
    "qa_train_vs_eval_contexts": 0,
    "qa_train_vs_dev_and_frozen_titles": 0,
    "qa_test_vs_dev_ids": 0,
    "summary_train_vs_eval_gem_id": 0,
    "summary_train_vs_eval_url": 0,
    "summary_train_vs_eval_text": 0,
    "summary_test_vs_frozen_gem_id": 0,
    "instruction_train_vs_eval_prompts": 0,
    "instruction_dev_vs_test_ids": 0,
    "duplicate_ids_in_qa_test": 0,
    "duplicate_ids_in_qa_dev": 0,
    "duplicate_ids_in_qa_train_pool": 0,
    "duplicate_ids_in_qa_train_main": 0,
    "duplicate_ids_in_qa_train_ratio33": 0,
    "duplicate_ids_in_qa_train_ratio00": 0,
    "duplicate_ids_in_summary_test": 0,
    "duplicate_ids_in_summary_dev": 0,
    "duplicate_ids_in_summary_train": 0,
    "duplicate_ids_in_instruction_dev": 0,
    "duplicate_ids_in_instruction_test": 0,
    "duplicate_ids_in_instruction_train": 0
  }
}
```

## Final isolation checks (all must be 0)

- qa_train_vs_eval_ids: 0
- qa_train_vs_eval_contexts: 0
- qa_train_vs_dev_and_frozen_titles: 0
- qa_test_vs_dev_ids: 0
- summary_train_vs_eval_gem_id: 0
- summary_train_vs_eval_url: 0
- summary_train_vs_eval_text: 0
- summary_test_vs_frozen_gem_id: 0
- instruction_train_vs_eval_prompts: 0
- instruction_dev_vs_test_ids: 0
- duplicate_ids_in_qa_test: 0
- duplicate_ids_in_qa_dev: 0
- duplicate_ids_in_qa_train_pool: 0
- duplicate_ids_in_qa_train_main: 0
- duplicate_ids_in_qa_train_ratio33: 0
- duplicate_ids_in_qa_train_ratio00: 0
- duplicate_ids_in_summary_test: 0
- duplicate_ids_in_summary_dev: 0
- duplicate_ids_in_summary_train: 0
- duplicate_ids_in_instruction_dev: 0
- duplicate_ids_in_instruction_test: 0
- duplicate_ids_in_instruction_train: 0

## Human review (to be done by the team — not automated)

`review_samples/` holds the first 15 rows of each split with blank `human_review` fields.
Fill them by hand (fluent Urdu? label/answer correct?) and report the counts. Do not auto-fill.
