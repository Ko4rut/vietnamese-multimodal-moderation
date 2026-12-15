"""Offline tests for rebuilding a Gold V2 lake layout from a Kaggle input dataset."""

import json

import pytest

from vietnamese_topic_classification.data.kaggle_lake import build_gold_v2_lake

MANIFEST = "gold_manifest_v2_abc_def.json"


def write_dataset(root, *, nested=True, skip=None):
    folder = root / "gold-v2" / "files" if nested else root
    folder.mkdir(parents=True)
    names = {split: f"gold_{split}_v2_abc_def.jsonl" for split in ("train", "validation", "test")}
    manifest = {"files": {split: {"file_name": name} for split, name in names.items()}}
    (folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    for split, name in names.items():
        if name != skip:
            (folder / name).write_text(f"{split}\n", encoding="utf-8")
    return folder


def test_layout_matches_what_gold_reader_expects(tmp_path):
    write_dataset(tmp_path / "input")
    lake, manifest_name = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    assert manifest_name == MANIFEST
    assert (lake / "03_gold" / "v2" / "manifests" / MANIFEST).is_file()
    for split in ("train", "validation", "test"):
        path = lake / "03_gold" / "v2" / f"gold_{split}_v2_abc_def.jsonl"
        assert path.read_text(encoding="utf-8") == f"{split}\n"


def test_flat_dataset_folder_also_works(tmp_path):
    write_dataset(tmp_path / "input", nested=False)
    _, manifest_name = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    assert manifest_name == MANIFEST


def test_missing_split_file_is_reported(tmp_path):
    write_dataset(tmp_path / "input", skip="gold_test_v2_abc_def.jsonl")
    with pytest.raises(FileNotFoundError, match="gold_test_v2_abc_def.jsonl"):
        build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")


def test_no_manifest_is_reported(tmp_path):
    (tmp_path / "input").mkdir()
    with pytest.raises(FileNotFoundError, match="gold_manifest_v2_"):
        build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")


def test_two_manifests_are_ambiguous(tmp_path):
    folder = write_dataset(tmp_path / "input")
    (folder / "gold_manifest_v2_other.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one"):
        build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")


def test_rerun_reuses_an_existing_lake(tmp_path):
    write_dataset(tmp_path / "input")
    first = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    second = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    assert second == first


def test_rerun_repairs_a_partial_lake(tmp_path):
    write_dataset(tmp_path / "input")
    lake, _ = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    missing = lake / "03_gold" / "v2" / "gold_test_v2_abc_def.jsonl"
    missing.unlink()
    build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    assert missing.read_text(encoding="utf-8") == "test\n"


def test_a_conflicting_existing_file_is_never_overwritten(tmp_path):
    write_dataset(tmp_path / "input")
    lake, _ = build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    target = lake / "03_gold" / "v2" / "gold_train_v2_abc_def.jsonl"
    target.unlink()
    target.write_text("something else entirely\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="gold_train_v2_abc_def.jsonl"):
        build_gold_v2_lake(tmp_path / "input", tmp_path / "lake")
    assert target.read_text(encoding="utf-8") == "something else entirely\n"
