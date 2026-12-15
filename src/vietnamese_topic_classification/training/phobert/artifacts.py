"""Write-once publication helpers for PhoBERT experiment folders."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from vietnamese_topic_classification.evaluation.model import ClassificationMetrics
from vietnamese_topic_classification.evaluation.report import write_evaluation_report

PARTIAL_SUFFIX = ".partial"


def begin_partial(output_root: Path, name: str) -> Path:
    """Create the staging folder; never reuse a finished or half-finished experiment."""
    destination = output_root / name
    partial = output_root / f"{name}{PARTIAL_SUFFIX}"
    if destination.exists():
        raise FileExistsError(f"Experiment artifacts already exist: {destination}")
    if partial.exists():
        raise FileExistsError(
            f"A partial run exists: {partial}. Inspect it and remove it before retrying."
        )
    partial.mkdir(parents=True)
    return partial


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write readable UTF-8 JSON that rejects NaN and infinity."""
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_train_log(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write one CSV row per epoch using the first row's keys as the header."""
    if not rows:
        raise ValueError("train log needs at least one row")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(partial: Path, output_root: Path, name: str) -> Path:
    """Move the finished staging folder to its final name exactly once."""
    destination = output_root / name
    if destination.exists():
        raise FileExistsError(f"Experiment artifacts already exist: {destination}")
    partial.rename(destination)
    return destination


def write_test_metrics(artifact_dir: Path, report: ClassificationMetrics) -> Path:
    """Write test_metrics.json once; a second call fails instead of overwriting."""
    return write_evaluation_report(report, output_path=artifact_dir / "test_metrics.json")
