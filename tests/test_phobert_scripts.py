"""Argument handling of the PhoBERT command-line scripts (no training is run)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(filename):
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_script_builds_a_config_from_flags(tmp_path):
    script = load_script("12_train_phobert.py")
    args = script.parse_args(
        [
            "--manifest-name", "gold_manifest_v2_x.json",
            "--name", "phobert_v2_trial",
            "--output-root", str(tmp_path),
            "--epochs", "2",
            "--batch-size", "8",
            "--class-weights",
            "--train-limit", "200",
        ]
    )
    config = script.build_config(args)
    assert config.name == "phobert_v2_trial"
    assert config.epochs == 2 and config.batch_size == 8
    assert config.class_weights is True
    assert config.train_limit == 200
    assert config.model_name == "vinai/phobert-base-v2"


def test_train_script_requires_manifest_and_name(tmp_path):
    script = load_script("12_train_phobert.py")
    with pytest.raises(SystemExit):
        script.parse_args(["--output-root", str(tmp_path)])


def test_evaluate_script_requires_an_artifact_dir():
    script = load_script("13_evaluate_phobert_test.py")
    with pytest.raises(SystemExit):
        script.parse_args([])
    args = script.parse_args(["--artifact-dir", "x"])
    assert args.artifact_dir == Path("x")
