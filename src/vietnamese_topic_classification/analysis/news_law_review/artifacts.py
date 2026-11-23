"""File names and small atomic writers shared by every module (standard library only)."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

OUTPUT_SUBDIR = "news_law_review"
COMPLETE_MARKER = "_COMPLETE.json"
PART_A_MARKER = "_PART_A_COMPLETE.json"

# Files that may contain article text (all end with INTERNAL, or are the filled sheet).
RUN_CONFIG = "run_config.json"
SELECTION = "selection_INTERNAL.csv"
LLM_RESULTS = "llm_results_INTERNAL.jsonl"
REVIEW_SHEET = "review_sheet_INTERNAL.csv"
REVIEW_SHEET_FILLED = "review_sheet_filled.csv"
DECISIONS = "relabel_decisions_INTERNAL.jsonl"
KEPT_NEWS = "kept_news_INTERNAL.csv"
# Files that must not contain article text.
SUMMARY_A = "summary_A.json"
REPORT_A = "report_A.md"
SUMMARY_B = "summary_B.json"
REPORT_B = "report_B.md"
JUNK = "junk_candidates.csv"
FIGURES_DIR = "figures"

INTERNAL_FILES = (SELECTION, LLM_RESULTS, REVIEW_SHEET, REVIEW_SHEET_FILLED, DECISIONS, KEPT_NEWS)


def run_dir(output_root: str | Path, run_id: str) -> Path:
    return Path(output_root) / OUTPUT_SUBDIR / run_id


def is_complete(directory: str | Path) -> bool:
    return (Path(directory) / COMPLETE_MARKER).is_file()


def is_part_a_complete(directory: str | Path) -> bool:
    return (Path(directory) / PART_A_MARKER).is_file()


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with tmp.open("w", encoding=encoding, newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def atomic_write_json(path: str | Path, data: Any) -> Path:
    return atomic_write_text(
        path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    lines = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return atomic_write_text(path, "".join(lines))


def atomic_write_csv(path: str | Path, columns: Sequence[str], rows: Iterable[dict[str, Any]],
                     *, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with tmp.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def read_csv_rows(path: str | Path, *, encoding: str = "utf-8-sig") -> tuple[list[str], list[dict]]:
    """Return ``(columns, rows)``; ``utf-8-sig`` also reads files without a BOM."""
    with Path(path).open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        return columns, list(reader)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{Path(path).name}: dòng {number} không phải JSON hợp lệ") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{Path(path).name}: dòng {number} phải là một object JSON")
            rows.append(row)
    return rows


def mark_complete(directory: str | Path, marker: str, run_id: str, **extra: Any) -> Path:
    """Write a completion marker last. ``extra`` carries small facts (outcome, gates)."""
    payload = {"run_id": run_id, "completed_utc": datetime.now(timezone.utc).isoformat(), **extra}
    return atomic_write_json(Path(directory) / marker, payload)
