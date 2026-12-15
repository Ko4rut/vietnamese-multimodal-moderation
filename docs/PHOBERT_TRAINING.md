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

## Using a model you downloaded yourself (recommended on Kaggle)

Download these files from the model's Hugging Face page (Files and versions) into one folder: `config.json`, `pytorch_model.bin`, `vocab.txt`, `bpe.codes` and, as a precaution, `tokenizer.json`. Upload the folder as a private Kaggle Dataset and add it as an input of the notebook. The notebook calls `find_local_model("/kaggle/input")`, which looks for a folder holding `config.json`, `vocab.txt`, `bpe.codes` and a weights file, and uses it instead of the Hub. No Internet access to the Hub and no token are needed. From the command line, `--model-name` also accepts a local folder. The `model_name` stored in `config.json` is then that local path; the saved `model/` folder is what evaluation and serving load. Mind the model licence (`vinai/phobert-base-v2` is AGPL-3.0): keep the Dataset private.

## Gated models and the Hugging Face token

`vinai/phobert-base-v2` can require an authenticated account that accepted the model terms (HTTP 401, "gated repo"). Training checks access first and stops with instructions before creating any output. To fix it: accept the terms on the model page, create a read-only access token, and expose it as the `HF_TOKEN` environment variable. On Kaggle, add a Secret named `HF_TOKEN` and enable it for the notebook; the notebook loads it without printing it. Never commit the token. Alternatively pass `--model-name vinai/phobert-base`.

## Not verified yet

The code was exercised with a tiny random RoBERTa, not with the real PhoBERT weights (the Hugging Face Hub is not reachable from the development sandbox). Check the first Kaggle smoke run before the full run, in particular the PhoBERT tokenizer with your `transformers` version and the segmenter choice.

## Serving PhoBERT in the API and web demo

1. Download the Kaggle output folder of the finished experiment (`config.json`, `metadata.json`, `model/`, ...) and copy it to `models/<experiment_name>/` (the folder is git-ignored). `models/` also holds the TF-IDF experiments.
2. Install the serving dependencies: `python -m pip install -e ".[api,phobert]"`.
3. Start the API as usual. `GET /api/models` now lists the PhoBERT experiment (classifier `phobert`); pick it in the web UI or pass its `model_id`.

The model loads on the first request (CPU, some seconds) and is then kept in memory. Scores are softmax probabilities. Text goes through the same `encode_texts` as training, so the segmenter, `max_chars` and `max_length` come from the experiment's `config.json`. If torch, transformers or pyvi are missing, only that model answers 503; the TF-IDF models keep working.

## Test evaluation (once)

Run this only after the model is in `models/` and you are happy with it. It scores the Gold test split one time and writes `test_metrics.json` into the experiment folder; it refuses to run again.

```bash
python scripts/13_evaluate_phobert_test.py \
  --artifact-dir models/<experiment_name> \
  --data-lake-root /path/to/lake
```

`/path/to/lake` is the data lake folder that holds the same Gold V2 manifest used for training (its checksum is verified first).
