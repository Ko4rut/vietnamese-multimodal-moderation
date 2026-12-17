# FastAPI inference service

This API serves trusted trained TF-IDF (Logistic Regression / LinearSVC) and
fine-tuned PhoBERT artifacts, without retraining or downloading weights.

## Local artifact layout

Place completed experiments under the repository root's `models/` directory:

```text
models/
├── tfidf_linear_svc_v2_9ff85ff3a7/
│   ├── model.joblib
│   ├── metadata.json
│   └── config.json
├── tfidf_logreg_v2_9ff85ff3a7/
│   ├── model.joblib
│   ├── metadata.json
│   └── config.json
└── phobert_v2_9ff85ff3a7/
    ├── config.json               # training hyperparameters; classifier.kind=phobert
    ├── metadata.json             # experiment_name, validation scores
    └── model/
        ├── config.json           # Hugging Face sequence-classification config
        ├── model.safetensors     # or pytorch_model.bin / indexed checkpoint
        ├── tokenizer_config.json
        ├── vocab.txt
        └── bpe.codes
```

PhoBERT also needs tokenizer files generated during training. Keep the whole
published `model/` folder, not just the weights. Do not commit artifacts or
load untrusted pickle/joblib models.

At the repository root (Python 3.11 recommended):

```powershell
python -m pip install -e ".[api,phobert]"
fastapi dev
```

Use `python -m pip install -e ".[api]"` when only the sklearn baselines
are needed. PhoBERT requires PyTorch, Transformers 4.x and the segmenter
named in its training config (usually pyvi).

The registry uses `./models/` unless `VTC_MODELS_ROOT` is set in the
server process. It reads experiment metadata without loading weights.
`GET /api/status` loads the chosen model on demand, cached within the
server process. Restart FastAPI after replacing a loaded artifact.

Optionally set `VTC_PHOBERT_DEVICE=cpu` to force CPU, or `cuda` to
require a CUDA-enabled PyTorch installation; default `auto` uses CUDA if
available and CPU otherwise. All model files are loaded locally
(`local_files_only=True`), without Hugging Face requests.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | Process liveness |
| GET | /api/models | Registered experiment metadata |
| GET | /api/status?model_id=... | Model readiness and error message |
| GET | /api/labels | Canonical 25 labels |
| POST | /api/predict | Single-model inference |
| POST | /api/compare | Partial-success comparison of 2–4 model IDs |

For example:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/models"

Invoke-RestMethod "http://127.0.0.1:8000/api/status?model_id=phobert_v2_9ff85ff3a7"

$payload = @{
  text = "Thị trường chứng khoán tăng điểm"
  model_ids = @(
    "phobert_v2_9ff85ff3a7",
    "tfidf_linear_svc_v2_9ff85ff3a7",
    "tfidf_logreg_v2_9ff85ff3a7"
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod "http://127.0.0.1:8000/api/compare" `
  -Method Post -ContentType "application/json; charset=utf-8" -Body $payload
```

PhoBERT and Logistic Regression return `score_kind=probability`.
LinearSVC returns `score_kind=decision_margin`; a margin is not a
probability. PhoBERT uses the same segmentation, text normalization,
`max_chars` and `max_length` as the saved training experiment.

### Troubleshooting

- `/api/models` lists a model, but `/api/status` says not ready:
  registry discovery verifies metadata, not actual weights or dependencies.
- Missing weights/tokenizer: copy the complete `model/` folder from
  your finished Kaggle or Drive experiment.
- Missing `torch`, `transformers` or `pyvi`: run
  `python -m pip install -e ".[api,phobert]"` in the same venv as FastAPI.
- Wrong model location: unset `VTC_MODELS_ROOT` to use `./models/`,
  or point it to the actual containing directory.
- A failed PhoBERT comparison returns an error for PhoBERT but keeps
  successful TF-IDF predictions.

Next.js proxies `/api/*` to `http://127.0.0.1:8000` by default.
For a different backend, set the server-side `API_PROXY_TARGET` before
starting Next.js. API-only Docker images install the lightweight `[api]`
extra by default; install `[api,phobert]` in your deployment image to
serve PhoBERT there too.
