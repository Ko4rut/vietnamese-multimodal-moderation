# Implementation Plan: PhoBERT training experiment

**Branch**: `claude/project-thread-wk5ucf` | **Date**: 2026-12-14 | **Spec**: [spec.md](spec.md)

## Summary
Add a `training/phobert/` package that fine-tunes `vinai/phobert-base-v2` on Gold V2 with a plain PyTorch loop, saves a write-once artifact in the same contract as the TF-IDF experiments, and expose it through two thin scripts and one Kaggle notebook. The API and web are not touched.

## Technical Context
**Language/Version**: Python 3.10+ (CI uses 3.11; Kaggle uses its own Python)
**Primary Dependencies**: torch, transformers, pyvi (optional extra `phobert`); existing scikit-learn metrics code
**Storage**: files under the experiment output root (Kaggle `/kaggle/working`, later Drive)
**Testing**: pytest, offline; heavy tests use `pytest.importorskip("torch")` and a tiny random-weight model with a fake tokenizer
**Target Platform**: Kaggle GPU (T4/P100); CPU for smoke tests
**Project Type**: library + CLI scripts + notebook
**Performance Goals**: full run on 40k train rows within a Kaggle session (estimate 1-2 hours, unmeasured)
**Constraints**: no network in tests; no new required dependency for CI; no weights in Git
**Scale/Scope**: 39,985 train, 5,007 validation, 5,006 test rows, 25 labels

## Constitution Check
| Principle | Status |
| --- | --- |
| I Additive | Pass: only new files, plus one optional dependency group in `pyproject.toml` |
| II Fair comparison | Pass: reuses `load_gold_training_splits` and `load_gold_splits`, `calculate_metrics` |
| III Write-once | Pass: staging directory then atomic rename, fail if destination exists |
| IV Style | Pass: dataclass config, thin scripts, ruff 100 columns |
| V Test-first | Pass: tests precede each module in tasks.md |
| VI No weights | Pass: `model/` lives under ignored `experiments/`; notebook downloads outputs |

## Project Structure

### Documentation
```text
specs/001-phobert-training/
├── spec.md
├── plan.md
└── tasks.md
```

### Source Code
```text
src/vietnamese_topic_classification/training/phobert/
├── __init__.py       # exports config only (no torch import)
├── config.py         # PhobertConfig dataclass and validation
├── segment.py        # segmenter registry: none, pyvi, vncorenlp
├── data.py           # segment + tokenize + dynamic-padding batches
├── trainer.py        # train loop, evaluation, best-epoch selection
└── artifacts.py      # write-once publication and test-metrics writer
scripts/12_train_phobert.py
scripts/13_evaluate_phobert_test.py
notebooks/v2/kaggle_phobert_runner.ipynb
tests/test_phobert_config.py
tests/test_phobert_segment.py
tests/test_phobert_data.py
tests/test_phobert_trainer.py
tests/test_phobert_artifacts.py
tests/test_kaggle_phobert_notebook.py
```

## Design decisions
- Plain PyTorch loop (AdamW, linear warmup/decay, mixed precision on CUDA). Fewer moving parts than `Trainer` and no version-sensitive arguments.
- Text is cut to the first `max_chars` (default 1500) before segmentation: the label survey showed the first 1000 characters carry nearly all the signal, and it makes segmentation fast.
- The best model is saved to a `<name>.partial/` folder each time validation Macro-F1 improves. On success the folder is renamed to `<name>`. A leftover `.partial` folder is reported, never reused.
- Torch, transformers and the segmenter are imported inside functions so importing the package works without them.
- Test evaluation loads `load_gold_splits` and is a separate script.
