"""Export the sheet for the human spot check and read the filled sheet back, with row-level errors."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import artifacts
from .config import HUMAN_LABELS, NewsLawReviewConfig
from .selection import Article

GROUP_CHANGED = "de_xuat_doi"
GROUP_KEPT = "giu_news"
GROUPS = (GROUP_CHANGED, GROUP_KEPT)
VERDICTS = ("dung", "sai")

COLUMNS = ("review_no", "id", "group", "core_or_edge", "excerpt", "llm_label", "llm_confidence",
           "llm_reason", "human_verdict", "human_label", "note")
MAX_ERRORS_SHOWN = 30


class ReviewSheetError(ValueError):
    """The filled sheet is malformed; the message names each bad row."""


def _safe_cell(value: str) -> str:
    """Stop Sheets/Excel from reading a text cell as a formula."""
    return " " + value if value[:1] in ("=", "+", "-", "@") else value


def select_review_rows(targets: list[dict[str, Any]], articles: Iterable[Article],
                       cfg: NewsLawReviewConfig) -> list[dict[str, Any]]:
    """``review_changed_n`` random suggested-change rows + ``review_kept_n`` random keep-News
    rows (fewer when fewer exist), shuffled together, all by ``cfg.seed``."""
    text_by_id = {a.id: a.input_text for a in articles}
    rng = random.Random(f"news_law_review/review/{cfg.seed}")
    changed = [t for t in targets if t["suggested_change"]]
    kept = [t for t in targets if not t["suggested_change"]]
    picked = [(GROUP_CHANGED, t) for t in rng.sample(changed, min(cfg.review_changed_n, len(changed)))]
    picked += [(GROUP_KEPT, t) for t in rng.sample(kept, min(cfg.review_kept_n, len(kept)))]
    rng.shuffle(picked)
    rows = []
    for number, (group, target) in enumerate(picked, 1):
        rows.append({
            "review_no": number, "id": target["id"], "group": group,
            "core_or_edge": target["core_or_edge"],
            "excerpt": _safe_cell(text_by_id[target["id"]][:cfg.excerpt_chars]),
            "llm_label": target["llm_label"], "llm_confidence": target["llm_confidence"],
            "llm_reason": _safe_cell(target["llm_reason"]),
            "human_verdict": "", "human_label": "", "note": "",
        })
    return rows


def write_review_sheet(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """``utf-8-sig`` so Google Sheets and Excel show Vietnamese text correctly."""
    return artifacts.atomic_write_csv(path, COLUMNS, rows, encoding="utf-8-sig")


def read_exported_sheet(path: str | Path) -> list[dict[str, str]]:
    columns, rows = artifacts.read_csv_rows(path)
    if list(columns) != list(COLUMNS):
        raise ReviewSheetError(f"{Path(path).name}: cột không đúng, kỳ vọng {list(COLUMNS)}")
    return rows


def read_filled_sheet(path: str | Path, exported: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Validate the filled sheet against the exported one and return one dict per row.

    Rules: the id set is exactly the exported one; ``human_verdict`` is ``dung`` or ``sai``;
    ``human_label`` is required (one of ``HUMAN_LABELS``) when ``sai`` and empty when ``dung``.
    Every problem is reported with its sheet row number (header = row 1).
    """
    expected = {str(r["id"]): str(r["group"]) for r in exported}
    columns, raw_rows = artifacts.read_csv_rows(path)
    missing_columns = [c for c in COLUMNS if c not in columns]
    if missing_columns:
        raise ReviewSheetError(
            f"{Path(path).name}: thiếu cột {missing_columns}. Giữ nguyên dòng tiêu đề khi tải về.")
    errors: list[str] = []
    rows: list[dict] = []
    seen: dict[str, int] = {}
    for index, raw in enumerate(raw_rows):
        number = index + 2  # the header is sheet row 1
        if not any((value or "").strip() for value in raw.values()):
            continue  # blank rows that spreadsheets append at the end
        record_id = (raw.get("id") or "").strip()
        where = f"dòng {number} (review_no={(raw.get('review_no') or '').strip()}, id={record_id})"
        if record_id not in expected:
            errors.append(f"{where}: id không có trong bảng đã xuất")
            continue
        if record_id in seen:
            errors.append(f"{where}: id lặp, đã xuất hiện ở dòng {seen[record_id]}")
            continue
        seen[record_id] = number
        group = (raw.get("group") or "").strip()
        if group != expected[record_id]:
            errors.append(f"{where}: cột group là {group!r}, bảng đã xuất ghi "
                          f"{expected[record_id]!r} (đừng sửa cột này)")
        verdict = (raw.get("human_verdict") or "").strip().lower()
        label = (raw.get("human_label") or "").strip()
        if verdict not in VERDICTS:
            shown = verdict or "chưa điền"
            errors.append(f"{where}: human_verdict phải là 'dung' hoặc 'sai', đang là: {shown}")
        elif verdict == "sai" and label not in HUMAN_LABELS:
            errors.append(f"{where}: human_verdict='sai' nên human_label phải là một trong "
                          f"{list(HUMAN_LABELS)}, đang là: {label or 'để trống'}")
        elif verdict == "dung" and label:
            errors.append(f"{where}: human_verdict='dung' thì để trống human_label "
                          f"(đang là {label!r}); nếu muốn đổi nhãn hãy chọn 'sai'")
        rows.append({"id": record_id, "group": expected.get(record_id, group), "row": number,
                     "review_no": (raw.get("review_no") or "").strip(),
                     "verdict": verdict, "human_label": label,
                     "note": (raw.get("note") or "").strip()})
    absent = sorted(set(expected) - set(seen))
    if absent:
        errors.append(f"thiếu {len(absent)} dòng so với bảng đã xuất, ví dụ id: {absent[:3]}")
    if errors:
        shown = errors[:MAX_ERRORS_SHOWN]
        more = len(errors) - len(shown)
        text = f"Bảng {Path(path).name} chưa hợp lệ ({len(errors)} lỗi):\n- " + "\n- ".join(shown)
        raise ReviewSheetError(text + (f"\n- … và {more} lỗi nữa" if more > 0 else ""))
    return rows
