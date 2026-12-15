# Feature Specification: Serve PhoBERT from the API

**Created**: 2026-12-15 | **Status**: Implemented
**Input**: The trained PhoBERT experiment (25 labels, pyvi, max_length 256) must appear in the web demo as a third model next to the two TF-IDF baselines.

## User Story 1 - Pick PhoBERT in the demo (P1)
A team member copies the Kaggle output folder into `models/`, starts the API and chooses the PhoBERT model in the UI.

**Acceptance Scenarios**
1. Given `models/<name>/` with `config.json`, `metadata.json` and `model/`, `GET /api/models` lists it with classifier `phobert` and its validation macro-F1, without importing torch.
2. `POST /api/predict` and `/api/compare` return softmax probabilities (`score_kind = "probability"`) and the same label names as the TF-IDF models.
3. Training and serving use the same `encode_texts` (whitespace cleanup, 1500-char cut, pyvi, tokenizer, truncation).
4. Existing TF-IDF models, routes and responses are unchanged.

## Edge cases
- Missing torch/transformers/pyvi or broken weights: `/predict` answers 503, `/compare` shows a per-model error, other models keep working.
- A folder without `model/config.json` is not listed.
- Very long text is truncated, never rejected.
- CPU only; the model loads once per process (first request is slow).
