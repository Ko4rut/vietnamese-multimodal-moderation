# PhoBERT fine-tuning

Fine-tunes `vinai/phobert-base-v2` on the frozen **Gold V2** split so its results can be compared with the two TF-IDF baselines. Training only reads Gold **train** and **validation**; the test split is scored once, in a separate step. Serving PhoBERT from the FastAPI service is not part of this change: the API currently loads only scikit-learn artifacts.

## Pieces

| File | Role |
| --- | --- |
| `src/vietnamese_topic_classification/training/phobert/` | Config, word segmentation, encoding, training loop, write-once artifacts, test evaluation |
| `scripts/12_train_phobert.py` | Train and publish one experiment |
| `scripts/13_evaluate_phobert_test.py` | Score a finished experiment on Gold test (once) |
| `notebooks/v2/kaggle_phobert_runner.ipynb` | Kaggle notebook that calls the two scripts |
| `src/vietnamese_topic_classification/data/kaggle_lake.py` | Rebuilds the `03_gold/v2` layout from a Kaggle input dataset |

Design and task list: [`specs/001-phobert-training/`](../specs/001-phobert-training/spec.md).

## Defaults

| Setting | Value |
| --- | --- |
| Model | `vinai/phobert-base-v2` |
| Segmenter | `pyvi` (also `vncorenlp`, `none`); use the same one when serving |
| Text used | first 1,500 characters, first 256 tokens |
| Batch | 16 per step x 2 accumulation = 32 effective |
| Learning rate, epochs | 3e-5, up to 4 with early stopping (patience 2) |
| Selection | best validation Macro-F1 |
| Precision | mixed precision (fp16) on CUDA |

## Output

```text
experiments/<name>/
  config.json              # hyperparameters; classifier.kind = "phobert"
  metadata.json            # validation summary, Gold lineage, library versions
  validation_metrics.json  # per-class F1 and confusion matrix (same format as TF-IDF)
  train_log.csv            # loss and validation scores per epoch
  model/                   # weights and tokenizer (about 540 MB, never commit)
  test_metrics.json        # only after scripts/13_evaluate_phobert_test.py
```

Experiments are write-once. A run that stops after saving a model leaves `<name>.partial/`; inspect it and remove it before retrying. `experiments/` and `*.safetensors` are already git-ignored.

## Local smoke run (CPU, minutes)

```bash
python -m pip install -e ".[phobert]"
python scripts/12_train_phobert.py \
  --data-lake-root /path/to/lake \
  --manifest-name gold_manifest_v2_YOUR_SNAPSHOT.json \
  --output-root /path/to/lake/experiments/phobert_v2 \
  --name phobert_v2_smoke --epochs 1 --train-limit 200 --validation-limit 100
```

## Kaggle

Follow the instructions at the top of the notebook. Short version: upload the Gold V2 files as a private Kaggle Dataset, turn on GPU and Internet, run once with `SMOKE_TEST = True`, then **Save & Run All (Commit)** with `SMOKE_TEST = False` so the run continues without your browser.

## Not verified yet

The code was exercised with a tiny random RoBERTa, not with the real PhoBERT weights (the Hugging Face Hub is not reachable from the development sandbox). Check the first Kaggle smoke run before the full run, in particular the PhoBERT tokenizer with your `transformers` version and the segmenter choice.
