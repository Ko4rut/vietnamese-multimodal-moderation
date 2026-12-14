"""Write-once publication of PhoBERT experiment folders."""

import json

import pytest

from vietnamese_topic_classification.training.phobert.artifacts import (
    begin_partial,
    publish,
    write_json,
    write_test_metrics,
    write_train_log,
)


def test_begin_partial_creates_a_staging_folder(tmp_path):
    partial = begin_partial(tmp_path, "exp1")
    assert partial.is_dir()
    assert partial.name == "exp1.partial"


def test_begin_partial_refuses_an_existing_experiment(tmp_path):
    (tmp_path / "exp1").mkdir()
    with pytest.raises(FileExistsError):
        begin_partial(tmp_path, "exp1")


def test_begin_partial_refuses_a_leftover_partial_folder(tmp_path):
    (tmp_path / "exp1.partial").mkdir()
    with pytest.raises(FileExistsError, match="partial"):
        begin_partial(tmp_path, "exp1")


def test_publish_renames_once(tmp_path):
    partial = begin_partial(tmp_path, "exp1")
    write_json(partial / "config.json", {"a": 1})
    final = publish(partial, tmp_path, "exp1")
    assert final == tmp_path / "exp1"
    assert json.loads((final / "config.json").read_text(encoding="utf-8")) == {"a": 1}
    assert not partial.exists()


def test_write_json_keeps_unicode_and_ends_with_newline(tmp_path):
    path = tmp_path / "meta.json"
    write_json(path, {"nhãn": "Thể thao"})
    text = path.read_text(encoding="utf-8")
    assert "Thể thao" in text and text.endswith("\n")


def test_write_train_log_writes_header_and_rows(tmp_path):
    path = tmp_path / "train_log.csv"
    write_train_log(path, [{"epoch": 1, "loss": 2.5}, {"epoch": 2, "loss": 1.5}])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["epoch,loss", "1,2.5", "2,1.5"]


def test_write_train_log_requires_rows(tmp_path):
    with pytest.raises(ValueError):
        write_train_log(tmp_path / "log.csv", [])


def test_test_metrics_are_write_once(tmp_path):
    report = {
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "per_class_f1": {},
        "confusion_matrix": [],
    }
    path = write_test_metrics(tmp_path, report)
    assert path.name == "test_metrics.json"
    with pytest.raises(FileExistsError):
        write_test_metrics(tmp_path, report)
