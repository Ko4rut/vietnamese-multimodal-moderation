# Plan: Serve PhoBERT from the API

- `training/phobert/serving.py`: `PhobertPredictor` (loads `model/`, builds the segmenter from `config.json`, scores via the shared `encode_texts` + `pad_batch`).
- `apps/api/service/registry.py`: also accept a folder with `model/config.json` instead of `model.joblib`; classifier kind `phobert` is allowed.
- `apps/api/service/loader.py`: `_load_phobert` (cached, lazy torch import). `inference.py`: softmax branch. `types.py`/`schema/model.py`: classifier literal gains `phobert`.
- Web: `Classifier` type and `classifierName` know `phobert` (two lines).
- Install for serving: `pip install -e ".[api,phobert]"`.
- Tests: `tests/test_api_phobert.py` (registry part runs without torch; serving part uses a tiny random RoBERTa).
