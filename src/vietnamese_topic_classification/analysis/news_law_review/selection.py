"""Pick the target cluster, label core/edge, build the control sets and shuffle everything.

Pure functions over in-memory inputs (no model, no network). Same seed -> same selection.
"""

from __future__ import annotations

import hashlib
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import artifacts
from .config import NewsLawReviewConfig
from .inputs import Assignment, BronzePool, EdaAssignments, InputError
from .prompt import prepare_input

TARGET = "target"
CONTROL_LAW = "control_law"
CONTROL_NEWS = "control_news"
SETS = (TARGET, CONTROL_LAW, CONTROL_NEWS)
CORE, EDGE = "core", "edge"

SELECTION_COLUMNS = ("id", "set", "expected_label", "cluster", "distance", "core_or_edge",
                     "input_truncated", "input_text")


@dataclass(frozen=True)
class Article:
    """One article sent to the model. ``input_text`` is exactly the text the prompt contains."""

    id: str
    set: str
    expected_label: str          # "" for target articles
    cluster: int | None          # None for Law controls (they come from the Law label)
    distance: float | None
    core_or_edge: str            # "" for Law controls
    input_text: str
    input_truncated: bool


@dataclass
class Selection:
    items: list[Article]
    info: dict[str, Any]

    def by_set(self, name: str) -> list[Article]:
        return [a for a in self.items if a.set == name]

    def digest(self) -> str:
        """Order-sensitive fingerprint of which article is in which set."""
        blob = "\n".join(f"{a.id}|{a.set}" for a in self.items)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def label_core_edge(rows: list[Assignment]) -> tuple[dict[str, str], dict[str, Any]]:
    """Core = distance <= median distance of the group AND the Spectral cluster is the group's
    majority Spectral cluster (ties: the smallest cluster number). Everything else is edge."""
    if not rows:
        raise InputError("Nhóm mục tiêu rỗng")
    median = statistics.median(r.distance for r in rows)
    counts = Counter(r.spectral for r in rows)
    top = max(counts.values())
    majority = min(cluster for cluster, n in counts.items() if n == top)
    labels = {
        r.id: CORE if (r.distance <= median and r.spectral == majority) else EDGE for r in rows
    }
    info = {"median_distance": median, "majority_spectral_cluster": majority,
            "spectral_counts": {str(k): v for k, v in sorted(counts.items())}}
    return labels, info


def _split_evenly(total: int, parts: int) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _article(record_id: str, text: str, set_name: str, expected: str, cluster: int | None,
             distance: float | None, core_or_edge: str, max_chars: int) -> Article:
    body, truncated = prepare_input(text, max_chars)
    return Article(record_id, set_name, expected, cluster, distance, core_or_edge, body, truncated)


def build_selection(cfg: NewsLawReviewConfig, pool: BronzePool, eda: EdaAssignments) -> Selection:
    """Target cluster (+ core/edge), 30 Law controls, News controls from the control clusters,
    all shuffled together by ``cfg.seed``."""
    counts = Counter(r.id for r in eda.rows)
    ambiguous = {i for i, n in counts.items() if n > 1} | pool.duplicate_ids

    # --- target
    target_rows = [r for r in eda.rows if r.cluster == cfg.target_cluster]
    bad = sorted(r.id for r in target_rows if r.id in ambiguous)
    if bad:
        raise InputError(
            f"{len(bad)} bài của nhóm mục tiêu có id xuất hiện nhiều lần (trong EDA hoặc Bronze), "
            f"không biết bài nào là bài nào, ví dụ: {bad[:3]}.")
    core_edge, core_info = label_core_edge(target_rows)
    items: list[Article] = []
    distances = {r.id: r.distance for r in eda.rows}
    for r in sorted(target_rows, key=lambda r: r.id):
        items.append(_article(r.id, pool.news_texts[r.id], TARGET, "", r.cluster, r.distance,
                              core_edge[r.id], cfg.max_input_chars))

    # --- control: Law (random from all Law articles of Bronze)
    law_ids = sorted(i for i in pool.law_texts if i not in ambiguous)
    if len(law_ids) < cfg.control_per_label:
        raise InputError(f"Chỉ có {len(law_ids)} bài {cfg.law_label} dùng được, cần "
                         f"{cfg.control_per_label}")
    law_rng = random.Random(f"news_law_review/law/{cfg.seed}")
    for record_id in sorted(law_rng.sample(law_ids, cfg.control_per_label)):
        items.append(_article(record_id, pool.law_texts[record_id], CONTROL_LAW, cfg.law_label,
                              None, None, "", cfg.max_input_chars))

    # --- control: News from clearly-News clusters, core articles first
    news_rng = random.Random(f"news_law_review/news/{cfg.seed}")
    control_info: dict[str, Any] = {}
    quotas = _split_evenly(cfg.control_per_label, len(cfg.control_news_clusters))
    for cluster, quota in zip(cfg.control_news_clusters, quotas):
        rows = [r for r in eda.rows if r.cluster == cluster]
        median = statistics.median(r.distance for r in rows)
        usable = sorted((r for r in rows if r.id not in ambiguous), key=lambda r: r.id)
        core = [r for r in usable if r.distance <= median]
        rest = [r for r in usable if r.distance > median]
        if len(core) + len(rest) < quota:
            raise InputError(f"Cụm đối chứng {cluster} chỉ có {len(usable)} bài, cần {quota}")
        picked = news_rng.sample(core, min(quota, len(core)))
        if len(picked) < quota:
            picked += news_rng.sample(rest, quota - len(picked))
        control_info[str(cluster)] = {
            "size": len(rows), "quota": quota, "median_distance": median,
            "core_available": len(core), "core_picked": sum(r.distance <= median for r in picked)}
        for r in sorted(picked, key=lambda r: r.id):
            items.append(_article(
                r.id, pool.news_texts[r.id], CONTROL_NEWS, cfg.news_label, r.cluster,
                distances[r.id], CORE if r.distance <= median else EDGE, cfg.max_input_chars))

    ids = [a.id for a in items]
    if len(set(ids)) != len(ids):
        clash = sorted(i for i, n in Counter(ids).items() if n > 1)
        raise InputError(f"Các tập (mục tiêu/đối chứng) bị trùng id: {clash[:3]}")
    random.Random(f"news_law_review/shuffle/{cfg.seed}").shuffle(items)

    target = [a for a in items if a.set == TARGET]
    info = {
        "target_cluster": cfg.target_cluster, "target_size": len(target),
        "target_core": sum(a.core_or_edge == CORE for a in target),
        "target_edge": sum(a.core_or_edge == EDGE for a in target),
        "core_definition": "distance_to_centroid <= trung vị của nhóm VÀ cluster Spectral là "
                           "cluster Spectral chiếm đa số trong nhóm; còn lại là rìa",
        **core_info,
        "control_law_size": sum(a.set == CONTROL_LAW for a in items),
        "control_news_size": sum(a.set == CONTROL_NEWS for a in items),
        "control_news_clusters": control_info,
        "total": len(items),
        "truncated_inputs": sum(a.input_truncated for a in items),
        "digest": None,
    }
    selection = Selection(items=items, info=info)
    info["digest"] = selection.digest()
    return selection


def write_selection(path: str | Path, selection: Selection) -> Path:
    """``selection_INTERNAL.csv``: holds article text, internal use only."""
    rows = [{
        "id": a.id, "set": a.set, "expected_label": a.expected_label,
        "cluster": "" if a.cluster is None else a.cluster,
        "distance": "" if a.distance is None else repr(a.distance),
        "core_or_edge": a.core_or_edge, "input_truncated": int(a.input_truncated),
        "input_text": a.input_text,
    } for a in selection.items]
    return artifacts.atomic_write_csv(path, SELECTION_COLUMNS, rows)


def read_selection(path: str | Path) -> list[Article]:
    """Read ``selection_INTERNAL.csv`` back (Part B runs without Bronze)."""
    columns, rows = artifacts.read_csv_rows(path)
    missing = [c for c in SELECTION_COLUMNS if c not in columns]
    if missing:
        raise InputError(f"{Path(path).name} thiếu cột {missing}")
    items = []
    for row in rows:
        if row["set"] not in SETS:
            raise InputError(f"{Path(path).name}: tập lạ {row['set']!r}")
        items.append(Article(
            id=row["id"], set=row["set"], expected_label=row["expected_label"],
            cluster=int(row["cluster"]) if row["cluster"] != "" else None,
            distance=float(row["distance"]) if row["distance"] != "" else None,
            core_or_edge=row["core_or_edge"], input_text=row["input_text"],
            input_truncated=row["input_truncated"] == "1"))
    return items
