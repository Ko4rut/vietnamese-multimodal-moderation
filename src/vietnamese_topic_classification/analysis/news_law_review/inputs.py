"""Read Bronze (read-only) and the EDA run's ``cluster_assignments.csv``, with strict checks."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .artifacts import COMPLETE_MARKER
from .config import NewsLawReviewConfig

ASSIGNMENTS_FILE = "cluster_assignments.csv"
EDA_RUN_PATTERN = re.compile(r"^bronze_news_([0-9a-f]{8})_seed(\d+)_([0-9a-f]{8})$")


class InputError(ValueError):
    """A required input is missing or inconsistent. The message says how to fix it."""


@dataclass
class BronzePool:
    """Everything Part A needs from Bronze: the News and Law texts and the label counts."""

    manifest_name: str
    sha256: str
    total_records: int
    label_counts: dict[str, int]
    news_texts: dict[str, str] = field(repr=False)
    law_texts: dict[str, str] = field(repr=False)
    duplicate_ids: set[str] = field(repr=False)  # ids seen more than once among News + Law


def load_bronze_pool(lake_root: str | Path, cfg: NewsLawReviewConfig,
                     manifest_name: str | None = None, *,
                     log: Callable[[str], None] = print) -> BronzePool:
    """Verify the Bronze snapshot (size, sha256, record count), then stream it once."""
    from vietnamese_topic_classification.analysis.label_survey.lake_inputs import (
        find_bronze_manifest,
    )
    from vietnamese_topic_classification.data.bronze import BronzeReader

    name = find_bronze_manifest(Path(lake_root), manifest_name)
    log(f"Bronze manifest được dùng: {name}")
    reader = BronzeReader(Path(lake_root), name)
    verified = reader.verify()
    counts: dict[str, int] = {}
    news: dict[str, str] = {}
    law: dict[str, str] = {}
    seen: set[str] = set()
    duplicates: set[str] = set()
    for record in reader.iter_records():
        domain = record.get("domain")
        key = "<null>" if domain is None else str(domain)
        counts[key] = counts.get(key, 0) + 1
        if domain not in (cfg.news_label, cfg.law_label):
            continue
        record_id = record.get("id")
        text = record.get("text")
        if not isinstance(record_id, str) or not record_id.strip():
            continue
        if record_id in seen:
            duplicates.add(record_id)
        seen.add(record_id)
        if isinstance(text, str) and text.strip():
            (news if domain == cfg.news_label else law)[record_id] = text
    return BronzePool(
        manifest_name=name, sha256=verified["sha256"], total_records=int(verified["records"]),
        label_counts=dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        news_texts=news, law_texts=law, duplicate_ids=duplicates,
    )


@dataclass(frozen=True)
class Assignment:
    id: str
    cluster: int
    spectral: int
    distance: float


@dataclass
class EdaAssignments:
    run_name: str
    rows: list[Assignment]
    warnings: list[str]


def _parse_int(value: str, where: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{where}: không phải số: {value!r}") from None
    if number != int(number):
        raise InputError(f"{where}: phải là số nguyên: {value!r}")
    return int(number)


def load_eda_assignments(eda_run_dir: str | Path, cfg: NewsLawReviewConfig, *,
                         bronze_sha256: str, bronze_news_ids: set[str] | None = None,
                         ) -> EdaAssignments:
    """Read ``cluster_assignments.csv`` from a finished EDA run and validate it.

    Raises ``InputError`` when: the run directory or ``_COMPLETE.json`` or the CSV is missing, a
    needed column is missing, a value is malformed, the Bronze sha8 in the run name does not match
    the Bronze snapshot in use, an id is not a Bronze News id, or the size of the target cluster is
    not ``expected_target_size``.
    """
    directory = Path(eda_run_dir).expanduser()
    if not directory.is_dir():
        raise InputError(
            f"Không thấy thư mục kết quả EDA: {directory}. Kiểm tra EDA_RUN_DIR (mặc định là "
            "My Drive/vmm_outputs/bronze_news_eda/<run_id>) và chắc chắn Drive đã mount.")
    if not (directory / COMPLETE_MARKER).is_file():
        raise InputError(
            f"Run EDA chưa hoàn tất (thiếu {COMPLETE_MARKER}): {directory}. Chạy xong notebook "
            "EDA rồi thử lại.")
    match = EDA_RUN_PATTERN.match(directory.name)
    if not match:
        raise InputError(
            f"Tên thư mục EDA không có dạng bronze_news_<sha8>_seed<N>_<hash8>: {directory.name}")
    if match.group(1) != bronze_sha256[:8]:
        raise InputError(
            f"Run EDA dùng Bronze sha8={match.group(1)} nhưng Bronze đang đọc có "
            f"sha8={bronze_sha256[:8]}. Hai bên phải cùng một bản Bronze: kiểm tra "
            "BRONZE_MANIFEST_NAME và EDA_RUN_DIR.")
    path = directory / ASSIGNMENTS_FILE
    if not path.is_file():
        raise InputError(f"Thiếu {ASSIGNMENTS_FILE} trong {directory}")

    needed = ("id", cfg.cluster_column, cfg.spectral_column, cfg.distance_column)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing = [c for c in needed if c not in columns]
        if missing:
            raise InputError(
                f"{ASSIGNMENTS_FILE} thiếu cột {missing}; cột hiện có: {columns}. Tên cột do "
                "notebook EDA đặt là 'cluster_' + tên thuật toán: sửa CLUSTER_COLUMN / "
                "SPECTRAL_COLUMN nếu run EDA của bạn khác.")
        rows: list[Assignment] = []
        for number, raw in enumerate(reader, 2):
            where = f"{ASSIGNMENTS_FILE} dòng {number}"
            record_id = (raw.get("id") or "").strip()
            if not record_id:
                raise InputError(f"{where}: thiếu id")
            try:
                distance = float(raw[cfg.distance_column])
            except (TypeError, ValueError):
                raise InputError(
                    f"{where}: {cfg.distance_column} không phải số: "
                    f"{raw[cfg.distance_column]!r}") from None
            if distance != distance:
                raise InputError(f"{where}: {cfg.distance_column} là NaN")
            rows.append(Assignment(
                id=record_id,
                cluster=_parse_int(raw[cfg.cluster_column], f"{where} cột {cfg.cluster_column}"),
                spectral=_parse_int(raw[cfg.spectral_column],
                                    f"{where} cột {cfg.spectral_column}"),
                distance=distance))
    if not rows:
        raise InputError(f"{ASSIGNMENTS_FILE} không có dòng nào")

    if bronze_news_ids is not None:
        unknown = sorted({r.id for r in rows} - bronze_news_ids)
        if unknown:
            raise InputError(
                f"{len(unknown)} id trong {ASSIGNMENTS_FILE} không có trong Bronze (nhãn "
                f"'{cfg.news_label}', text không rỗng), ví dụ: {unknown[:3]}. Run EDA và Bronze "
                "không khớp nhau.")
    n_target = sum(1 for r in rows if r.cluster == cfg.target_cluster)
    if n_target == 0:
        raise InputError(f"Không có bài nào ở {cfg.cluster_column} == {cfg.target_cluster}")
    if cfg.expected_target_size is not None and n_target != cfg.expected_target_size:
        raise InputError(
            f"Nhóm {cfg.cluster_column} == {cfg.target_cluster} có {n_target} bài, kỳ vọng "
            f"{cfg.expected_target_size}. Nếu đúng là run EDA khác, đặt EXPECTED_TARGET_SIZE "
            "cho khớp (hoặc None để bỏ kiểm tra).")
    for control in cfg.control_news_clusters:
        if not any(r.cluster == control for r in rows):
            raise InputError(f"Không có bài nào ở {cfg.cluster_column} == {control} (đối chứng)")
    return EdaAssignments(run_name=directory.name, rows=rows,
                          warnings=_primary_config_warnings(directory, cfg))


def _primary_config_warnings(directory: Path, cfg: NewsLawReviewConfig) -> list[str]:
    """``distance_to_centroid`` belongs to the EDA's primary config; warn if it is not KMeans."""
    summary = directory / "eda_summary.json"
    if not summary.is_file():
        return []
    try:
        primary = str(json.loads(summary.read_text(encoding="utf-8")).get("primary_config", ""))
    except (OSError, ValueError):
        return []
    algorithm = cfg.cluster_column.removeprefix("cluster_")
    if primary and not primary.startswith(algorithm):
        return [f"Cấu hình phân tích sâu của run EDA là '{primary}', không bắt đầu bằng '{algorithm}': "
                f"{cfg.distance_column} có thể không phải khoảng cách tới tâm của {algorithm}."]
    return []


def public_inputs_summary(pool: BronzePool, eda: EdaAssignments) -> dict[str, Any]:
    """Numbers only (no article text) for the run summary."""
    return {
        "bronze_manifest": pool.manifest_name, "bronze_sha256": pool.sha256,
        "bronze_records": pool.total_records, "bronze_label_counts": pool.label_counts,
        "eda_run": eda.run_name, "eda_rows": len(eda.rows), "eda_warnings": eda.warnings,
    }
