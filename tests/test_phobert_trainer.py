"""Train loop on a tiny random RoBERTa; skipped when torch/transformers are absent."""

import csv
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from vietnamese_topic_classification.training.phobert import (  # noqa: E402
    PhobertConfig,
    evaluate,
    trainer,
)

SPORTS = ["bóng đá thể thao", "cầu thủ ghi bàn", "trận đấu bóng đá", "huấn luyện viên đội"]
TECH = ["máy tính phần mềm", "điện thoại thông minh", "lập trình phần mềm", "mạng internet"]


@pytest.fixture
def tiny_model_dir(tmp_path):
    """Tiny random RoBERTa plus a word-level tokenizer, saved like a Hub checkpoint."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = sorted({word for text in SPORTS + TECH for word in text.split()})
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({word: index + 4 for index, word in enumerate(words)})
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
    model_dir = tmp_path / "tiny"
    tokenizer.save_pretrained(model_dir)
    config = transformers.RobertaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=40,
        initializer_range=0.5,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    transformers.RobertaModel(config).save_pretrained(model_dir)
    return model_dir


def make_split(texts_a, texts_b, repeats):
    texts = (texts_a + texts_b) * repeats
    labels = ([0] * len(texts_a) + [1] * len(texts_b)) * repeats
    return {"ids": [f"id{i}" for i in range(len(texts))], "texts": texts, "labels": labels}


def make_config(model_dir, **overrides):
    values = {
        "name": "tiny_run",
        "gold_manifest_name": "gold_manifest_v2_tiny.json",
        "model_name": str(model_dir),
        "segmenter": "none",
        "max_length": 12,
        "batch_size": 4,
        "grad_accum_steps": 2,
        "eval_batch_size": 8,
        "learning_rate": 1e-2,
        "epochs": 8,
        "patience": 8,
    }
    values.update(overrides)
    return PhobertConfig(**values)


def test_fit_learns_a_toy_task_and_saves_the_best_model(tiny_model_dir, tmp_path):
    config = make_config(tiny_model_dir)
    train = make_split(SPORTS, TECH, repeats=6)
    validation = make_split(SPORTS, TECH, repeats=1)

    result = trainer.fit_phobert(config, train, validation, model_dir=tmp_path / "model")

    assert 1 <= result["best_epoch"] <= 8
    assert len(result["log_rows"]) >= 1
    report = result["validation_report"]
    assert len(report["per_class_f1"]) == 25
    assert len(report["confusion_matrix"]) == 25
    assert report["accuracy"] > 0.5
    assert (tmp_path / "model" / "config.json").is_file()
    assert any((tmp_path / "model").glob("*token*"))


def test_fit_stops_early_when_validation_does_not_improve(tiny_model_dir, tmp_path):
    config = make_config(tiny_model_dir, epochs=6, patience=1, learning_rate=1e-9)
    train = make_split(SPORTS, TECH, repeats=2)
    result = trainer.fit_phobert(
        config, train, make_split(SPORTS, TECH, 1), model_dir=tmp_path / "model"
    )
    assert len(result["log_rows"]) < 6


def test_predict_labels_keeps_input_order(tiny_model_dir, tmp_path):
    config = make_config(tiny_model_dir)
    train = make_split(SPORTS, TECH, repeats=6)
    trainer.fit_phobert(config, train, make_split(SPORTS, TECH, 1), model_dir=tmp_path / "m")
    tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path / "m")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "m")
    rows = [
        tokenizer(text, truncation=True, max_length=12)["input_ids"]
        for text in ["bóng đá thể thao", "máy tính phần mềm đang chạy rất nhanh", "trận đấu"]
    ]
    single = [
        trainer.predict_labels(model, [row], batch_size=1, pad_token_id=1, device="cpu")[0]
        for row in rows
    ]
    together = trainer.predict_labels(model, rows, batch_size=8, pad_token_id=1, device="cpu")
    assert together == single


def test_limit_split_is_deterministic_and_keeps_alignment():
    split = {"ids": [str(i) for i in range(10)], "texts": list("abcdefghij"), "labels": list(range(10))}
    first = trainer.limit_split(split, 4, seed=1)
    second = trainer.limit_split(split, 4, seed=1)
    assert first == second
    assert len(first["ids"]) == 4
    for record_id, text, label in zip(first["ids"], first["texts"], first["labels"]):
        assert split["texts"][int(record_id)] == text and int(record_id) == label
    assert trainer.limit_split(split, None, seed=1) is split
    assert trainer.limit_split(split, 99, seed=1) is split


def test_class_weights_favour_rare_labels():
    weights = trainer.class_weight_vector([0, 0, 0, 1], num_labels=3)
    assert weights[1] > weights[0]
    assert weights[2] == 1.0 or weights[2] > 0


def test_run_experiment_publishes_a_complete_artifact(tiny_model_dir, tmp_path, monkeypatch):
    train = make_split(SPORTS, TECH, repeats=6)
    validation = make_split(SPORTS, TECH, repeats=1)
    monkeypatch.setattr(trainer, "load_gold_training_splits", lambda **_: (train, validation))
    monkeypatch.setattr(trainer, "gold_lineage", lambda *_: {"gold_manifest_sha256": "abc"})
    config = make_config(tiny_model_dir)

    result = trainer.run_phobert_experiment(
        config, data_lake_root=tmp_path / "lake", output_root=tmp_path / "out"
    )

    artifact = tmp_path / "out" / "tiny_run"
    assert result["artifact_dir"] == str(artifact)
    for name in ("config.json", "metadata.json", "validation_metrics.json", "train_log.csv"):
        assert (artifact / name).is_file()
    assert (artifact / "model" / "config.json").is_file()
    assert not (tmp_path / "out" / "tiny_run.partial").exists()
    metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["experiment_name"] == "tiny_run"
    assert metadata["test_evaluated"] is False
    assert metadata["lineage"]["gold_manifest_sha256"] == "abc"
    assert set(metadata["validation_metrics"]) == {"accuracy", "macro_f1", "weighted_f1"}
    config_json = json.loads((artifact / "config.json").read_text(encoding="utf-8"))
    assert config_json["classifier"]["kind"] == "phobert"
    with (artifact / "train_log.csv").open(encoding="utf-8") as stream:
        assert "validation_macro_f1" in next(csv.reader(stream))

    with pytest.raises(FileExistsError):
        trainer.run_phobert_experiment(
            config, data_lake_root=tmp_path / "lake", output_root=tmp_path / "out"
        )


def test_failed_run_before_training_leaves_no_partial_folder(tmp_path, monkeypatch):
    split = make_split(SPORTS, TECH, repeats=1)
    monkeypatch.setattr(trainer, "load_gold_training_splits", lambda **_: (split, split))
    monkeypatch.setattr(trainer, "gold_lineage", lambda *_: {})
    config = make_config(tmp_path / "missing-model-dir")
    with pytest.raises(Exception):
        trainer.run_phobert_experiment(
            config, data_lake_root=tmp_path / "lake", output_root=tmp_path / "out"
        )
    assert not (tmp_path / "out" / "tiny_run.partial").exists()


# --- Test-split evaluation (src/.../phobert/evaluate.py) ---------------------------------------


@pytest.fixture
def finished_artifact(tiny_model_dir, tmp_path, monkeypatch):
    train = make_split(SPORTS, TECH, repeats=6)
    validation = make_split(SPORTS, TECH, repeats=1)
    monkeypatch.setattr(trainer, "load_gold_training_splits", lambda **_: (train, validation))
    monkeypatch.setattr(trainer, "gold_lineage", lambda *_: {"gold_manifest_sha256": "abc"})
    result = trainer.run_phobert_experiment(
        make_config(tiny_model_dir), data_lake_root=tmp_path / "lake", output_root=tmp_path / "out"
    )
    return result["artifact_dir"]


def test_evaluate_on_test_writes_metrics_once(finished_artifact, tmp_path, monkeypatch):
    from pathlib import Path

    test_split = make_split(SPORTS, TECH, repeats=1)
    monkeypatch.setattr(
        evaluate,
        "load_gold_splits",
        lambda **_: {"train": test_split, "validation": test_split, "test": test_split},
    )
    monkeypatch.setattr(evaluate, "gold_lineage", lambda *_: {"gold_manifest_sha256": "abc"})

    report = evaluate.evaluate_artifact_on_test(
        Path(finished_artifact), data_lake_root=tmp_path / "lake"
    )

    assert len(report["per_class_f1"]) == 25
    saved = json.loads((Path(finished_artifact) / "test_metrics.json").read_text("utf-8"))
    assert saved["macro_f1"] == report["macro_f1"]
    with pytest.raises(FileExistsError):
        evaluate.evaluate_artifact_on_test(
            Path(finished_artifact), data_lake_root=tmp_path / "lake"
        )


def test_evaluate_rejects_a_different_gold_snapshot(finished_artifact, tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(evaluate, "gold_lineage", lambda *_: {"gold_manifest_sha256": "other"})
    with pytest.raises(ValueError, match="Gold"):
        evaluate.evaluate_artifact_on_test(
            Path(finished_artifact), data_lake_root=tmp_path / "lake"
        )
    assert not (Path(finished_artifact) / "test_metrics.json").exists()


def test_evaluate_refuses_a_partial_folder(tmp_path):
    partial = tmp_path / "exp.partial"
    partial.mkdir()
    with pytest.raises(ValueError, match="partial"):
        evaluate.evaluate_artifact_on_test(partial, data_lake_root=tmp_path)


def test_end_to_end_on_a_real_gold_v2_snapshot(tiny_model_dir, tmp_path):
    from pathlib import Path

    from test_gold_v2 import _published_source

    from vietnamese_topic_classification.data.gold import GoldV2Pipeline
    gold = GoldV2Pipeline(_published_source(tmp_path)).run()
    manifest_name = Path(gold["paths"]["manifest"]).name
    config = make_config(
        tiny_model_dir, gold_manifest_name=manifest_name, epochs=1, train_limit=20,
        validation_limit=3,
    )

    result = trainer.run_phobert_experiment(
        config, data_lake_root=tmp_path, output_root=tmp_path / "experiments"
    )
    artifact = Path(result["artifact_dir"])
    metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["lineage"]["gold_source"]["silver_version"] == "v2"
    assert metadata["train_rows"] == 20 and metadata["validation_rows"] == 3

    report = evaluate.evaluate_artifact_on_test(artifact, data_lake_root=tmp_path)
    assert len(report["per_class_f1"]) == 25
    assert (artifact / "test_metrics.json").is_file()


def test_inaccessible_model_fails_before_anything_is_created(tiny_model_dir, tmp_path, monkeypatch):
    def denied(name):
        raise PermissionError("gated")

    monkeypatch.setattr(trainer, "check_model_access", denied)
    with pytest.raises(PermissionError):
        trainer.run_phobert_experiment(
            make_config(tiny_model_dir), data_lake_root=tmp_path, output_root=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()
