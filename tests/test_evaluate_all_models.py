"""Evaluate several experiments on one Gold V2 test split, once, and tabulate them."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from test_gold_v2 import _published_source

from vietnamese_topic_classification.config import get_domain_labels
from vietnamese_topic_classification.data.gold import GoldReader, GoldV2Pipeline
from vietnamese_topic_classification.evaluation.metrics import calculate_metrics
from vietnamese_topic_classification.evaluation.test_comparison import (
    collect,
    describe,
    write_reports,
)
from vietnamese_topic_classification.training import (
    ClassifierConfig,
    ExperimentConfig,
    FeatureConfig,
)
from vietnamese_topic_classification.training.runner import run_experiment


@pytest.fixture
def setup(tmp_path):
    gold = GoldV2Pipeline(_published_source(tmp_path)).run()
    manifest = Path(gold["paths"]["manifest"]).name
    dirs = []
    for kind in ("logistic_regression", "linear_svc"):
        config = ExperimentConfig(
            name=f"tfidf_{kind}_v2", gold_manifest_name=manifest, seed=42,
            features=FeatureConfig(params={"ngram_range": (1, 2), "min_df": 1, "max_features": 2000}),
            classifier=ClassifierConfig(kind=kind, params={"class_weight": None}),
        )
        result = run_experiment(config, data_lake_root=tmp_path, output_root=tmp_path / "exp")
        dirs.append(Path(result["artifact_dir"]))
    fake = tmp_path / "exp" / "phobert_fake"  # same lineage, stand-in for a PhoBERT folder
    fake.mkdir()
    for name in ("config.json", "metadata.json"):
        shutil.copy(dirs[0] / name, fake / name)
    (fake / "model").mkdir()
    return tmp_path, manifest, [*dirs, fake]


def _perfect(entry, root):
    rows = list(GoldReader(root, entry.manifest_name).iter_split("test"))
    labels = [r["label_id"] for r in rows]
    report = calculate_metrics(labels, labels, label_names=get_domain_labels())
    (entry.directory / "test_metrics.json").write_text(json.dumps(report), encoding="utf-8")
    return report


def test_scores_each_model_once_and_writes_the_tables(setup, tmp_path):
    root, _, dirs = setup
    entries = [describe(d) for d in dirs]
    lineage, results = collect(entries, root, evaluators={"phobert": _perfect})
    assert [r["entry"].title for r in results] == [
        "TF-IDF + Logistic Regression", "TF-IDF + LinearSVC", "PhoBERT"]
    assert all((d / "test_metrics.json").is_file() for d in dirs)
    files = write_reports(lineage, results, tmp_path / "report")
    names = {f.name for f in files}
    assert {"test_summary.md", "test_summary.html", "test_overall.csv", "test_per_class_f1.csv",
            "test_summary.json", "confusion_phobert.csv"} <= names
    assert "PhoBERT" in (tmp_path / "report" / "test_summary.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_reports(lineage, results, tmp_path / "report")


def test_second_run_reuses_scores_and_never_rescored(setup):
    root, _, dirs = setup
    entries = [describe(d) for d in dirs]
    collect(entries, root, evaluators={"phobert": _perfect})
    before = [(d / "test_metrics.json").read_bytes() for d in dirs]
    _, results = collect(entries, root, evaluate=False)
    assert {r["source"] for r in results} == {"đã có sẵn (dùng lại)"}
    assert before == [(d / "test_metrics.json").read_bytes() for d in dirs]


def test_report_only_refuses_when_a_model_was_never_scored(setup):
    root, _, dirs = setup
    with pytest.raises(FileNotFoundError):
        collect([describe(d) for d in dirs], root, evaluate=False)
    assert not any((d / "test_metrics.json").exists() for d in dirs)


def test_different_snapshot_stops_before_any_scoring(setup):
    root, _, dirs = setup
    meta = json.loads((dirs[2] / "metadata.json").read_text(encoding="utf-8"))
    meta["lineage"]["gold_manifest_sha256"] = "0" * 64
    (dirs[2] / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="different Gold"):
        collect([describe(d) for d in dirs], root, evaluators={"phobert": _perfect})
    assert not any((d / "test_metrics.json").exists() for d in dirs)


def test_smoke_run_is_refused_so_the_test_split_is_not_spent(setup):
    _, _, dirs = setup
    config = json.loads((dirs[2] / "config.json").read_text(encoding="utf-8"))
    config["train_limit"] = 400
    (dirs[2] / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="smoke"):
        describe(dirs[2])


def test_kaggle_evaluation_notebook_is_valid_and_calls_the_script():
    path = Path(__file__).parents[1] / "notebooks" / "v2" / "kaggle_evaluate_test.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in sources:
        compile(source, "cell", "exec")
    assert any("14_evaluate_all_models.py" in source for source in sources)
