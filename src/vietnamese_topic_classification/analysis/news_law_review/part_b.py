"""Part B (CPU): read the files Part A saved, check the filled sheet, apply gate 2, write decisions.

Nothing here needs Bronze, the Data Lake, a GPU or a model. It can run in a different Colab
session from Part A, reading only the run folder on Drive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from . import artifacts, report
from .config import NewsLawReviewConfig
from .decide import (
    GATE_FAILED,
    READY,
    REVIEWER_MISSING,
    DecisionResult,
    decide,
    evaluate_review,
    junk_rows,
)
from .evaluate import classify_targets, evaluate_controls
from .review_sheet import read_exported_sheet, read_filled_sheet
from .runner import ResumeRefused, load_results
from .selection import Article, read_selection

WAITING = "waiting_for_sheet"
ALREADY_COMPLETE = "already_complete"
SHEET_HELP = (
    "Chưa có bảng đã điền: {path}\n"
    "Việc cần làm: mở review_sheet_INTERNAL.csv bằng Google Sheets, điền cột human_verdict "
    "('dung' hoặc 'sai'; nếu 'sai' thì điền human_label), rồi File → Download → CSV, đặt tên "
    "review_sheet_filled.csv vào cùng thư mục run (hoặc đặt REVIEW_SHEET_FILLED_PATH). "
    "Xong thì chạy lại phần B.")


class RunNotFound(FileNotFoundError):
    """No finished Part A run could be located."""


def find_run_dir(output_root: str | Path, run_id: str | None = None) -> Path:
    """The run folder Part B should read: ``run_id`` if given, else the only Part A run not yet
    finished by Part B (or the only finished run, so a re-run reports it instead of failing)."""
    base = Path(output_root) / artifacts.OUTPUT_SUBDIR
    if run_id:
        directory = base / run_id
        if not artifacts.is_part_a_complete(directory):
            raise RunNotFound(
                f"Phần A của run '{run_id}' chưa hoàn tất hoặc không có trong {base}. "
                "Kiểm tra RUN_ID và OUTPUT_ROOT_OVERRIDE.")
        return directory
    finished_a = sorted(p for p in base.glob("*") if p.is_dir() and artifacts.is_part_a_complete(p))
    candidates = [p for p in finished_a if not artifacts.is_complete(p)]
    if not candidates and len(finished_a) == 1:
        return finished_a[0]  # Part B already done: the caller reports it and overwrites nothing
    if not candidates:
        raise RunNotFound(
            f"Không thấy run nào đã xong phần A trong {base}"
            + (f" ({len(finished_a)} run đã hoàn tất, đặt RUN_ID để chọn một)." if finished_a
               else ". Chạy phần A trước, hoặc kiểm tra OUTPUT_ROOT_OVERRIDE."))
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise RunNotFound(f"Có {len(candidates)} run dở dang: {names}. Đặt RUN_ID để chọn một.")
    return candidates[0]


@dataclass
class PartAState:
    directory: Path
    run_id: str
    summary: dict[str, Any]
    cfg: NewsLawReviewConfig
    articles: list[Article]
    results: dict[str, dict[str, Any]]
    exported_sheet: list[dict[str, str]]


def load_part_a(directory: str | Path, b_cfg: NewsLawReviewConfig) -> PartAState:
    """Read Part A's saved files. Part A's own settings win; only the gates and the reviewer name
    come from ``b_cfg`` (they are decisions of Part B)."""
    directory = Path(directory)
    summary = json.loads((directory / artifacts.SUMMARY_A).read_text(encoding="utf-8"))
    if summary.get("part") != "A":
        raise ValueError(f"{artifacts.SUMMARY_A} không phải tóm tắt phần A")
    cfg = replace(
        NewsLawReviewConfig.from_mapping(summary["config"]),
        gate_control_min=b_cfg.gate_control_min,
        gate_review_min_correct=b_cfg.gate_review_min_correct,
        reviewer_name=b_cfg.reviewer_name)
    articles = read_selection(directory / artifacts.SELECTION)
    fingerprint = summary["llm_run"]["fingerprint"]
    try:
        results = load_results(directory / artifacts.LLM_RESULTS, fingerprint,
                               {a.id for a in articles})
    except ResumeRefused as exc:
        raise ValueError(f"Kết quả LLM trong run không khớp với tóm tắt phần A: {exc}") from exc
    unanswered = [a.id for a in articles if a.id not in results]
    if unanswered:
        raise ValueError(f"{len(unanswered)} bài chưa có kết quả LLM; phần A chưa chạy xong.")
    exported = read_exported_sheet(directory / artifacts.REVIEW_SHEET)
    return PartAState(directory, summary["run_id"], summary, cfg, articles, results, exported)


@dataclass
class PartBCheck:
    """Result of step 8 (no file is written): the saved run, gate 1 and, when a sheet exists,
    the validated sheet and gate 2. ``status`` is ``None`` when step 9 can go ahead."""

    status: str | None
    directory: Path
    state: PartAState | None = None
    gate_control: dict[str, Any] | None = None
    targets: list[dict[str, Any]] | None = None
    gate_review: dict[str, Any] | None = None
    sheet_rows: list[dict[str, Any]] | None = None
    sheet_path: Path | None = None


def check_part_b(b_cfg: NewsLawReviewConfig, directory: str | Path,
                 sheet_path: str | Path | None = None, *,
                 log: Callable[[str], None] = print) -> PartBCheck:
    """Step 8: read Part A's files, gate 1 again, then the filled sheet and gate 2.

    Soft stops (``status`` set, nothing raised): the run is already complete, or the filled sheet
    does not exist yet (guidance is printed). A malformed sheet raises ``ReviewSheetError``.
    """
    directory = Path(directory)
    if artifacts.is_complete(directory):
        log(f"{directory.name} đã hoàn tất từ trước: KHÔNG ghi đè.")
        return PartBCheck(ALREADY_COMPLETE, directory)
    state = load_part_a(directory, b_cfg)
    gate_control = evaluate_controls(state.articles, state.results, state.cfg)
    targets = classify_targets(state.articles, state.results, state.cfg)
    check = PartBCheck(None, directory, state, gate_control, targets)
    log(f"Cổng 1 (tính lại từ file đã lưu, ngưỡng {100 * state.cfg.gate_control_min:.0f}%): "
        f"{'ĐẠT' if gate_control['passed'] else 'KHÔNG ĐẠT'}.")
    if not gate_control["passed"]:
        log("Cổng 1 đã trượt: không cần bảng kiểm tra và không xuất quyết định.")
        return check
    path = Path(sheet_path) if sheet_path else directory / artifacts.REVIEW_SHEET_FILLED
    check.sheet_path = path
    if not path.is_file():
        log(SHEET_HELP.format(path=path))
        check.status = WAITING
        return check
    check.sheet_rows = read_filled_sheet(path, state.exported_sheet)
    check.gate_review = evaluate_review(check.sheet_rows, state.cfg)
    gate = check.gate_review
    log(f"Bảng hợp lệ: {len(check.sheet_rows)} dòng. Cổng 2: {gate['changed_correct']}/"
        f"{gate['changed_exported']} bài đề xuất đổi được đánh 'dung' (cần ≥ "
        f"{gate['required_correct']}) → {'ĐẠT' if gate['passed'] else 'KHÔNG ĐẠT'}. "
        f"Bài giữ News bị đánh 'sai' (LLM bỏ sót, chỉ báo cáo): {gate['kept_missed']}.")
    return check


def finish_part_b(check: PartBCheck, *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Step 9: decisions and files. Returns ``{"status": ...}``: ``ready`` (decisions written),
    ``gate_failed`` (report only, run closed), or ``reviewer_missing`` (nothing written)."""
    if check.status is not None or check.state is None:
        raise ValueError(f"Bước 8 chưa xong ({check.status}); chưa thể xuất quyết định")
    state, cfg = check.state, check.state.cfg
    assert check.gate_control is not None and check.targets is not None
    if check.gate_control["passed"]:
        assert check.gate_review is not None and check.sheet_rows is not None
        result = decide(cfg, gate_control=check.gate_control, gate_review=check.gate_review,
                        targets=check.targets, sheet_rows=check.sheet_rows,
                        review_run_id=state.run_id)
    else:
        result = DecisionResult(GATE_FAILED, failed=["cổng 1 (bộ đối chứng)"])

    if result.status == REVIEWER_MISSING:
        log("Cả hai cổng ĐẠT nhưng REVIEWER_NAME đang để trống. Điền tên người duyệt ở cell cấu "
            "hình rồi chạy lại phần B (chưa ghi gì).")
        return {"status": REVIEWER_MISSING}
    summary = report.build_summary_b(
        run_id=state.run_id, cfg=cfg, status=result.status, failed=result.failed,
        gate_control=check.gate_control, gate_review=check.gate_review, counts=result.counts,
        review_run_id=state.run_id)
    files = report.write_part_b(
        check.directory, state.run_id, summary=summary, report_md=report.render_report_b(summary),
        decisions=result.decisions, kept=result.kept, junk=junk_rows(check.targets),
        guard=report.make_guard(state.articles))
    if result.status == READY:
        log(f"Đã xuất {len(result.decisions)} quyết định đổi nhãn: "
            f"{check.directory / artifacts.DECISIONS}")
    else:
        log("KHÔNG xuất file quyết định. Cổng trượt: " + ", ".join(result.failed))
    return {"status": result.status, "files": files, "summary": summary, "result": result}


def run_part_b(b_cfg: NewsLawReviewConfig, directory: str | Path,
               sheet_path: str | Path | None = None, *,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """Steps 8 and 9 in one call. ``status`` is ``ready``, ``gate_failed``, ``reviewer_missing``,
    ``waiting_for_sheet`` or ``already_complete``."""
    check = check_part_b(b_cfg, directory, sheet_path, log=log)
    if check.status is not None:
        return {"status": check.status}
    return finish_part_b(check, log=log)
