"""Run configuration, config hash and run id for the News/Law review."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

LAW = "Law_and_Government"
SENSITIVE = "Sensitive_Subjects"
NEWS = "News"
OTHER = "Khac"
UNSURE = "Khong_chac"

#: The five labels the LLM may answer with (order is the order used in prompt and tables).
LLM_LABELS = (LAW, SENSITIVE, NEWS, OTHER, UNSURE)
#: Labels a human may write in ``human_label``.
HUMAN_LABELS = (LAW, SENSITIVE, NEWS, OTHER)
#: Labels a decision may move an article to.
CHANGE_LABELS = (LAW, SENSITIVE)
#: ``thap < trung_binh < cao``.
CONFIDENCE_ORDER = ("thap", "trung_binh", "cao")
BACKENDS = ("transformers", "fake")

RUN_ID_PREFIX = "news_law_review"


@dataclass(frozen=True)
class NewsLawReviewConfig:
    """Every parameter of a run. Notebook variables are the UPPER_CASE field names."""

    seed: int = 42
    # --- inputs
    news_label: str = NEWS
    law_label: str = LAW
    cluster_column: str = "cluster_kmeans"
    spectral_column: str = "cluster_spectral"
    distance_column: str = "distance_to_centroid"
    target_cluster: int = 6
    expected_target_size: int | None = 344  # only a sanity check; None disables it
    control_news_clusters: tuple[int, ...] = (3, 9)
    control_per_label: int = 30
    # --- model
    llm_backend: str = "transformers"
    model_name: str = "Qwen/Qwen2.5-14B-Instruct"
    model_revision: str = "main"
    max_input_chars: int = 1500
    max_new_tokens: int = 160
    batch_size: int = 2
    checkpoint_every: int = 5
    label_guide_path: str | None = None
    # --- review sheet
    review_changed_n: int = 20
    review_kept_n: int = 10
    excerpt_chars: int = 800
    min_confidence_to_change: str = "trung_binh"
    # --- gates and decision
    gate_control_min: float = 0.80
    gate_review_min_correct: int = 17
    reviewer_name: str = ""

    def __post_init__(self) -> None:
        for name in ("seed",):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        positive = (
            "control_per_label", "max_input_chars", "max_new_tokens", "batch_size",
            "checkpoint_every", "review_changed_n", "excerpt_chars", "gate_review_min_correct",
        )
        for name in positive:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.review_kept_n) is not int or self.review_kept_n < 0:
            raise ValueError("review_kept_n must be a nonnegative integer")
        if type(self.target_cluster) is not int:
            raise ValueError("target_cluster must be an integer")
        if self.expected_target_size is not None and (
            type(self.expected_target_size) is not int or self.expected_target_size < 1
        ):
            raise ValueError("expected_target_size must be a positive integer or None")
        if (
            not self.control_news_clusters
            or len(set(self.control_news_clusters)) != len(self.control_news_clusters)
            or any(type(c) is not int for c in self.control_news_clusters)
        ):
            raise ValueError("control_news_clusters must be distinct integers")
        if self.target_cluster in self.control_news_clusters:
            raise ValueError("target_cluster must not be one of control_news_clusters")
        if self.llm_backend not in BACKENDS:
            raise ValueError(f"llm_backend must be one of {BACKENDS}")
        if self.min_confidence_to_change not in CONFIDENCE_ORDER:
            raise ValueError(f"min_confidence_to_change must be one of {CONFIDENCE_ORDER}")
        if not 0 < self.gate_control_min <= 1:
            raise ValueError("gate_control_min must be in (0, 1]")
        if self.gate_review_min_correct > self.review_changed_n:
            raise ValueError("gate_review_min_correct cannot exceed review_changed_n")
        if not self.model_name.strip() or not self.model_revision.strip():
            raise ValueError("model_name and model_revision must not be empty")
        if not isinstance(self.reviewer_name, str):
            raise ValueError("reviewer_name must be a string")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "NewsLawReviewConfig":
        """Build from notebook globals (UPPER_CASE keys; unknown keys are ignored)."""
        names = {f.name for f in fields(cls)}
        picked: dict[str, Any] = {}
        for key, value in values.items():
            lower = key.lower()
            if lower not in names:
                continue
            if isinstance(value, list):
                value = tuple(value)
            picked[lower] = value
        return cls(**picked)

    # Parameters that never change the numbers of Part A: speed knobs, the two gates and the
    # person who signs the decisions (they only matter in Part B, which may run in a new session).
    _NOT_IN_HASH = ("batch_size", "checkpoint_every", "gate_control_min",
                    "gate_review_min_correct", "reviewer_name", "label_guide_path")

    def config_hash(self, extra: Mapping[str, Any] | None = None) -> str:
        data = asdict(self)
        for name in self._NOT_IN_HASH:
            data.pop(name)
        data["extra"] = dict(extra or {})
        blob = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def run_id(self, bronze_sha256: str, label_guide_sha256: str) -> str:
        """``news_law_review_<sha8 Bronze>_seed<SEED>_<hash8 config + model + label guide>``."""
        for value in (bronze_sha256, label_guide_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("sha256 values must be 64-character hex digests")
        digest = self.config_hash(
            {"bronze_sha256": bronze_sha256, "label_guide_sha256": label_guide_sha256}
        )
        return f"{RUN_ID_PREFIX}_{bronze_sha256[:8]}_seed{self.seed}_{digest[:8]}"

    def public_dict(self) -> dict[str, Any]:
        """Config for ``run_config.json`` (``reviewer_name`` is recorded by Part B instead)."""
        data = asdict(self)
        data.pop("reviewer_name")
        return data


def confidence_rank(confidence: str | None) -> int:
    """``thap`` < ``trung_binh`` < ``cao``; anything else ranks below all of them."""
    try:
        return CONFIDENCE_ORDER.index(confidence)  # type: ignore[arg-type]
    except ValueError:
        return -1
