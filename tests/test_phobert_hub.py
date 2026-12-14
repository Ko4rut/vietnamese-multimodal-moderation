"""Model-access preflight; huggingface_hub is patched so no network is used."""

import pytest

pytest.importorskip("huggingface_hub")

from huggingface_hub import errors  # noqa: E402

from vietnamese_topic_classification.training.phobert import hub  # noqa: E402


def make_error(cls):
    """Build the exception without its version-specific constructor arguments."""
    return cls.__new__(cls)


def test_local_directory_needs_no_hub_access(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not contact the Hub")

    monkeypatch.setattr(hub, "_download_config", fail)
    hub.check_model_access(str(tmp_path))


def test_accessible_model_passes(monkeypatch):
    seen = []
    monkeypatch.setattr(hub, "_download_config", lambda name: seen.append(name))
    hub.check_model_access("vinai/phobert-base-v2")
    assert seen == ["vinai/phobert-base-v2"]


def test_gated_model_explains_how_to_get_access(monkeypatch):
    def gated(name):
        raise make_error(errors.GatedRepoError)

    monkeypatch.setattr(hub, "_download_config", gated)
    with pytest.raises(PermissionError) as info:
        hub.check_model_access("vinai/phobert-base-v2")
    message = str(info.value)
    assert "vinai/phobert-base-v2" in message
    assert "HF_TOKEN" in message


def test_unknown_model_is_reported(monkeypatch):
    def missing(name):
        raise make_error(errors.RepositoryNotFoundError)

    monkeypatch.setattr(hub, "_download_config", missing)
    with pytest.raises(LookupError, match="vinai/nope"):
        hub.check_model_access("vinai/nope")


def write_model_dir(folder, *, weights="pytorch_model.bin", skip=None):
    folder.mkdir(parents=True)
    for name in ("config.json", "vocab.txt", "bpe.codes", weights):
        if name != skip:
            (folder / name).write_text("x", encoding="utf-8")
    return folder


def test_find_local_model_returns_the_folder_with_all_files(tmp_path):
    expected = write_model_dir(tmp_path / "phobert-base-v2" / "files")
    write_model_dir(tmp_path / "other-data", skip="bpe.codes")
    assert hub.find_local_model(tmp_path) == expected


def test_find_local_model_accepts_safetensors(tmp_path):
    expected = write_model_dir(tmp_path / "m", weights="model.safetensors")
    assert hub.find_local_model(tmp_path) == expected


def test_find_local_model_returns_none_when_absent(tmp_path):
    write_model_dir(tmp_path / "incomplete", skip="vocab.txt")
    assert hub.find_local_model(tmp_path) is None
    assert hub.find_local_model(tmp_path / "missing") is None


def test_find_local_model_rejects_ambiguity(tmp_path):
    write_model_dir(tmp_path / "a")
    write_model_dir(tmp_path / "b")
    with pytest.raises(ValueError, match="more than one"):
        hub.find_local_model(tmp_path)
