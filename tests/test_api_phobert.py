"""PhoBERT in the FastAPI registry: discovery needs no torch; serving uses a tiny model."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.service.loader import _load_phobert, _load_pipeline

client = TestClient(app)

WORDS = ["bóng", "đá", "thể", "thao", "máy", "tính", "phần", "mềm", "cầu", "thủ"]


@pytest.fixture(autouse=True)
def isolated_models(monkeypatch, tmp_path):
    for name in ("VTC_MODEL_DIR", "VTC_MODELS_ROOT", "VTC_DEFAULT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "apps.api.service.registry._default_models_root", lambda: tmp_path / "models"
    )
    _load_pipeline.cache_clear()
    _load_phobert.cache_clear()
    yield tmp_path / "models"
    _load_pipeline.cache_clear()
    _load_phobert.cache_clear()


def write_phobert_files(directory, name="phobert_v2_test"):
    """The files run_phobert_experiment publishes, minus real weights."""
    (directory / "model").mkdir(parents=True)
    (directory / "model" / "config.json").write_text("{}", encoding="utf-8")
    config = {
        "name": name,
        "gold_manifest_name": "gold.json",
        "segmenter": "none",
        "max_length": 12,
        "max_chars": 1500,
        "classifier": {"kind": "phobert"},
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "experiment_name": name,
                "best_epoch": 4,
                "validation_metrics": {"accuracy": 0.855, "macro_f1": 0.841},
            }
        ),
        encoding="utf-8",
    )


def test_registry_lists_phobert_without_importing_torch(isolated_models):
    write_phobert_files(isolated_models / "phobert_v2_test")

    body = client.get("/api/models").json()

    assert body["default_model_id"] == "phobert_v2_test"
    assert body["models"] == [
        {
            "id": "phobert_v2_test",
            "model_name": "phobert_v2_test",
            "classifier": "phobert",
            "validation_macro_f1": 0.841,
            "sklearn_version": None,
        }
    ]


def test_folder_without_weights_is_not_listed(isolated_models):
    write_phobert_files(isolated_models / "phobert_v2_test")
    (isolated_models / "phobert_v2_test" / "model" / "config.json").unlink()

    assert client.get("/api/models").json()["models"] == []


def test_unloadable_phobert_gives_a_controlled_503(isolated_models):
    write_phobert_files(isolated_models / "phobert_v2_test")  # config only, no weights

    response = client.post("/api/predict", json={"text": "bóng đá thể thao"})

    assert response.status_code == 503
    assert "phobert_v2_test" in response.json()["detail"]


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from vietnamese_topic_classification.config import get_domain_labels  # noqa: E402
from vietnamese_topic_classification.training.phobert.data import (  # noqa: E402
    encode_texts as train_encode_texts,
)
from vietnamese_topic_classification.training.phobert.segment import (  # noqa: E402
    get_segmenter,
)
from vietnamese_topic_classification.training.phobert.serving import (  # noqa: E402
    PhobertPredictor,
)


@pytest.fixture
def tiny_artifact(isolated_models):
    """A real (random) 25-label RoBERTa saved exactly where training saves it."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    directory = isolated_models / "phobert_v2_test"
    write_phobert_files(directory)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({word: index + 4 for index, word in enumerate(WORDS)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(directory / "model")
    torch.manual_seed(0)
    transformers.RobertaForSequenceClassification(
        transformers.RobertaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=40,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
            num_labels=len(get_domain_labels()),
        )
    ).save_pretrained(directory / "model")
    return directory


def test_predictor_matches_the_training_input_path(tiny_artifact):
    predictor = PhobertPredictor.from_artifact(tiny_artifact)
    text = "bóng  đá \n thể thao"
    rows = train_encode_texts(
        [text],
        predictor.tokenizer,
        get_segmenter("none"),
        max_chars=1500,
        max_length=12,
    )

    probabilities = predictor.predict_proba([text])[0]
    with torch.inference_mode():
        logits = predictor.model(input_ids=torch.tensor(rows)).logits[0]

    assert len(probabilities) == 25
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
    assert probabilities == pytest.approx(torch.softmax(logits, -1).tolist(), abs=1e-5)


def test_predict_endpoint_serves_phobert(tiny_artifact):
    response = client.post(
        "/api/predict", json={"text": "máy tính phần mềm", "model_id": "phobert_v2_test"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["score_kind"] == "probability"
    assert body["label"] == get_domain_labels()[body["label_id"]]
    scores = [item["score"] for item in body["top_predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert body["top_predictions"][0]["label_id"] == body["label_id"]
    assert client.get("/api/status", params={"model_id": "phobert_v2_test"}).json()["ready"]


def test_overlong_text_is_truncated_not_rejected(tiny_artifact):
    response = client.post("/api/predict", json={"text": "bóng đá " * 1000})

    assert response.status_code == 200
