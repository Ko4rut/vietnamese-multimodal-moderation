# Tasks: Serve PhoBERT from the API

- [x] T001 Test then implement registry discovery of PhoBERT folders (`tests/test_api_phobert.py`, `apps/api/service/registry.py`)
- [x] T002 Test then implement `PhobertPredictor` with train/serve input parity (`training/phobert/serving.py`)
- [x] T003 Loader and inference branch for `phobert`, schema literal, web type and label
- [x] T004 Document in `docs/PHOBERT_TRAINING.md`, README and `apps/api/README.md`
- [x] T005 Run `ruff check` and the full `pytest -q`
- [ ] T006 (person, once) Evaluate the chosen model on Gold test: `scripts/13_evaluate_phobert_test.py`
