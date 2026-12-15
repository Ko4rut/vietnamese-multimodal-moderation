# Tasks: PhoBERT training experiment

**Input**: [spec.md](spec.md), [plan.md](plan.md)
**Tests**: Required by the constitution (test-first). Write each test, see it fail, then implement.

## Phase 1: Setup
- [x] T001 Add optional dependency group `phobert` (torch, transformers, pyvi) to `pyproject.toml`

## Phase 2: Foundational
- [x] T002 [P] Test then implement `PhobertConfig` validation in `tests/test_phobert_config.py` and `src/vietnamese_topic_classification/training/phobert/config.py`
- [x] T003 [P] Test then implement the segmenter registry and `segment_text` in `tests/test_phobert_segment.py` and `.../phobert/segment.py`

## Phase 3: User Story 1 - Train PhoBERT (P1) MVP
- [x] T004 [P] [US1] Test then implement encoding and dynamic-padding batches in `tests/test_phobert_data.py` and `.../phobert/data.py`
- [x] T005 [P] [US1] Test then implement write-once artifact helpers in `tests/test_phobert_artifacts.py` and `.../phobert/artifacts.py`
- [x] T006 [US1] Test then implement the train loop and Gold wrapper in `tests/test_phobert_trainer.py` and `.../phobert/trainer.py`
- [x] T007 [US1] Add the training CLI `scripts/12_train_phobert.py`
- [x] T008 [US1] Add `notebooks/v2/kaggle_phobert_runner.ipynb` with a notebook contract test in `tests/test_kaggle_phobert_notebook.py`

## Phase 4: User Story 2 - Test evaluation (P2)
- [x] T009 [US2] Test then implement `evaluate_artifact_on_test` in `.../phobert/evaluate.py` with tests in `tests/test_phobert_trainer.py` (shares its tiny-model fixture)
- [x] T010 [US2] Add the evaluation CLI `scripts/13_evaluate_phobert_test.py`

## Phase 5: Polish
- [x] T011 Document usage in `docs/PHOBERT_TRAINING.md` and link it from `README.md`
- [x] T012 Run `ruff check src apps/api tests`, the full `pytest -q`, and a 200-row CPU smoke run

## Phase 6: Fixes
- [x] T013 Make `build_gold_v2_lake` safe to re-run (reuse matching files, repair missing ones, refuse conflicting ones) with tests first in `tests/test_kaggle_lake.py`; found when a Kaggle cell was run twice
- [x] T014 Fail early with a clear fix when the Hub model is gated: `training/phobert/hub.py` (tested), called before training; the notebook loads `HF_TOKEN` from Kaggle Secrets without printing it. Found when `vinai/phobert-base-v2` returned 401 on Kaggle
- [x] T015 Prefer a PhoBERT checkpoint attached as a Kaggle input: `find_local_model` in `training/phobert/hub.py` (tested), used by the notebook before any Hub access; documented in `docs/PHOBERT_TRAINING.md`
