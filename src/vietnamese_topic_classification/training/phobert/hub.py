"""Check that a Hugging Face model can be downloaded before any training starts.

huggingface_hub is imported lazily. The access token, if any, is read from the
HF_TOKEN environment variable by huggingface_hub itself and is never printed.
"""

from __future__ import annotations

from pathlib import Path


def _download_config(model_name: str) -> None:
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=model_name, filename="config.json")


def check_model_access(model_name: str) -> None:
    """Fail early, with the fix, when a Hub model is gated or does not exist."""
    if Path(model_name).is_dir():
        return
    from huggingface_hub import errors

    try:
        _download_config(model_name)
    except errors.GatedRepoError as exc:
        raise PermissionError(
            f"Model {model_name!r} is gated. Open https://huggingface.co/{model_name}, accept "
            "the terms while logged in, create a read-only access token and expose it as the "
            "HF_TOKEN environment variable (on Kaggle: a Secret named HF_TOKEN). "
            "Or use another model with --model-name."
        ) from exc
    except errors.RepositoryNotFoundError as exc:
        raise LookupError(f"Model {model_name!r} was not found on the Hugging Face Hub") from exc


REQUIRED_FILES = ("config.json", "vocab.txt", "bpe.codes")
WEIGHT_FILES = ("pytorch_model.bin", "model.safetensors")


def find_local_model(input_root: str | Path) -> Path | None:
    """Return the one folder under input_root that holds a complete PhoBERT checkpoint."""
    root = Path(input_root)
    if not root.is_dir():
        return None
    found = sorted(
        config.parent
        for config in root.rglob("config.json")
        if all((config.parent / name).is_file() for name in REQUIRED_FILES)
        and any((config.parent / name).is_file() for name in WEIGHT_FILES)
    )
    if len(found) > 1:
        raise ValueError(f"Found more than one local PhoBERT model: {[str(p) for p in found]}")
    return found[0] if found else None
