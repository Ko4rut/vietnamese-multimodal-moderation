# Scoring all three models on Gold test

## Scoring all three models on test (one time)

`scripts/14_evaluate_all_models.py` scores the two TF-IDF baselines and PhoBERT on the same Gold V2 test split and writes report tables (`test_summary.md/.html/.json`, `test_overall.csv`, `test_per_class_f1.csv`, one confusion matrix CSV and PNG per model).

```bash
python scripts/14_evaluate_all_models.py --data-lake-root <lake> --output-dir <new folder> \
  --artifact-dir <tfidf_logreg_v2_*> --artifact-dir <tfidf_linear_svc_v2_*> --artifact-dir <phobert_v2_*>
```

- All folders must share the same Gold manifest hash (checked before anything is scored).
- A folder that already has `test_metrics.json` is reused, never re-scored; the write-once guard is unchanged.
- Smoke runs (`train_limit` set or name ending `_smoke`) are refused so a throwaway run cannot spend the test split.
- `--report-only` only builds the tables from existing `test_metrics.json` files.
- Kaggle version: `notebooks/v2/kaggle_evaluate_test.ipynb`.
