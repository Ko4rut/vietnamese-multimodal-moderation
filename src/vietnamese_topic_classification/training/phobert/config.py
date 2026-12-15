"""Typed settings for one PhoBERT fine-tuning run; no torch import."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .segment import SEGMENTERS

# PhoBERT has 258 position embeddings; two are reserved for <s> and </s> and padding offset.
MAX_POSITION_TOKENS = 256


@dataclass(frozen=True, slots=True)
class PhobertConfig:
    """Identity, Gold snapshot and hyperparameters of a single experiment."""

    name: str
    gold_manifest_name: str
    model_name: str = "vinai/phobert-base-v2"
    segmenter: str = "pyvi"
    max_length: int = 256
    max_chars: int = 1500
    batch_size: int = 16
    grad_accum_steps: int = 2
    eval_batch_size: int = 64
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 4
    patience: int = 2
    seed: int = 42
    class_weights: bool = False
    train_limit: int | None = None
    validation_limit: int | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name):
            raise ValueError("Experiment name must be a safe alphanumeric slug")
        manifest = self.gold_manifest_name
        if (
            not isinstance(manifest, str)
            or not manifest.endswith(".json")
            or Path(manifest).name != manifest
            or "\\" in manifest
        ):
            raise ValueError("gold_manifest_name must be a JSON filename, not a path")
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if self.segmenter not in SEGMENTERS:
            raise ValueError(f"segmenter must be one of {sorted(SEGMENTERS)}")
        if not 1 <= self.max_length <= MAX_POSITION_TOKENS:
            raise ValueError(f"max_length must be between 1 and {MAX_POSITION_TOKENS}")
        for field in (
            "max_chars",
            "batch_size",
            "grad_accum_steps",
            "eval_batch_size",
            "epochs",
            "patience",
        ):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must not be negative")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for field in ("train_limit", "validation_limit"):
            limit = getattr(self, field)
            if limit is not None and limit < 1:
                raise ValueError(f"{field} must be positive when set")

    def as_dict(self) -> dict[str, object]:
        """Plain dictionary for config.json."""
        return asdict(self)
