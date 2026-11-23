"""Summaries, markdown reports, the small chart, and guarded writing of Part A / Part B files.

``summary_*.json``, ``report_*.md`` and ``junk_candidates.csv`` go through ``TextGuard`` and hold
numbers and ids only. The ``*_INTERNAL`` files may hold article text and are written elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from . import artifacts
from .config import LLM_LABELS, NewsLawReviewConfig
from .evaluate import PARSE_ERROR
from .selection import CORE, EDGE, Article

LIMITATIONS = (
    "Kết quả LLM chỉ là đề xuất. Bài chỉ đổi nhãn khi cổng 1 và cổng 2 đạt và có người duyệt.",
    "Nhãn gốc `domain` do máy gán; bộ đối chứng cũng thừa hưởng nhiễu đó.",
    "Chất lượng model 4-bit trên tiếng Việt, thời gian chạy trên T4 và kích thước lô an toàn phụ "
    "thuộc từng model; xem docs/NEWS_LAW_REVIEW.md mục 7.",
    "`confidence` là mức tự tin LLM tự khai, chưa hiệu chỉnh: không phải xác suất và không cho "
    "biết lý do; bằng chứng về chất lượng là hai cổng, không phải điểm này.",
    "Cổng 2 dựa trên một mẫu nhỏ (mặc định 20 bài): tỉ lệ đúng thật có thể thấp hơn tỉ lệ mẫu.",
    "Định nghĩa lõi/rìa là heuristic (khoảng cách tới tâm KMeans và cụm Spectral đa số).",
)


def make_guard(articles: Iterable[Article]) -> Any:
    """``TextGuard`` over the article texts (imports pandas lazily, as ``output`` needs it)."""
    from vietnamese_topic_classification.analysis.bronze_news.output import TextGuard

    return TextGuard([a.input_text for a in articles])


def _pct(part: int, whole: int) -> str:
    return "n/a" if not whole else f"{100 * part / whole:.0f}%"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def build_summary_a(*, run_id: str, cfg: NewsLawReviewConfig, inputs: Mapping[str, Any],
                    guide: Any, model: Mapping[str, Any], selection_info: Mapping[str, Any],
                    run_stats: Mapping[str, Any], gate_control: Mapping[str, Any],
                    targets_summary: Mapping[str, Any], review_counts: Mapping[str, int],
                    git_ref: str | None = None) -> dict[str, Any]:
    return {
        "part": "A", "run_id": run_id, "git_ref": git_ref, "config": cfg.public_dict(),
        "inputs": dict(inputs),
        "label_guide": {"sha256": guide.sha256, "version": guide.data.get("version")},
        "model": dict(model), "selection": dict(selection_info), "llm_run": dict(run_stats),
        "gate_control": dict(gate_control), "gate_control_passed": bool(gate_control["passed"]),
        "targets": dict(targets_summary), "review_sheet": dict(review_counts),
        "limitations": list(LIMITATIONS),
        "note": "Không chứa văn bản bài viết. Kết quả LLM chỉ là đề xuất, chưa phải quyết định.",
    }


def render_report_a(summary: Mapping[str, Any]) -> str:
    gate = summary["gate_control"]
    targets = summary["targets"]
    sel = summary["selection"]
    lines = [f"# Báo cáo phần A: {summary['run_id']}", ""]
    if summary["gate_control_passed"]:
        lines.append("**Cổng 1 ĐẠT.** Kết quả vẫn chỉ là đề xuất, cần cổng 2 và người duyệt.")
    else:
        lines.append("**Cổng 1 KHÔNG ĐẠT. KHÔNG được dùng kết quả này để đổi nhãn.**")
    lines += ["", "## Bộ bài", f"- Nhóm mục tiêu: {sel['target_size']} bài "
              f"(lõi {sel['target_core']}, rìa {sel['target_edge']}).",
              f"- Đối chứng Law: {sel['control_law_size']} bài; đối chứng News: "
              f"{sel['control_news_size']} bài.",
              f"- Model: {summary['model'].get('model_name')} @ "
              f"{summary['model'].get('model_revision')}; nhãn hướng dẫn sha256 "
              f"{summary['label_guide']['sha256'][:12]}.", "",
              "## Cổng 1: bộ đối chứng", ""]
    lines += _table(["Bộ", "Nhãn kỳ vọng", "Đúng/tổng", "Tỉ lệ", "Lỗi parse"], [
        [name, gate[name]["expected_label"], f"{gate[name]['correct']}/{gate[name]['n']}",
         _pct(gate[name]["correct"], gate[name]["n"]), gate[name]["parse_errors"]]
        for name in ("control_law", "control_news")])
    lines += ["", f"Ngưỡng: {100 * gate['minimum']:.0f}% mỗi bộ.", "",
              "Bảng nhầm lẫn (hàng: bộ đối chứng, cột: nhãn LLM đề xuất):", ""]
    columns = [*LLM_LABELS, PARSE_ERROR]
    lines += _table(["Bộ", *columns], [
        [row, *[cells.get(c, 0) for c in columns]] for row, cells in gate["confusion"].items()])
    lines += ["", "## Nhóm mục tiêu: nhãn LLM đề xuất", ""]
    lines += _table(["Nhãn", "Số bài", "Lõi", "Rìa"], [
        [label, targets["by_label"].get(label, 0),
         targets["label_by_core_edge"][CORE].get(label, 0),
         targets["label_by_core_edge"][EDGE].get(label, 0)] for label in columns])
    lines += ["", f"- Độ tin cậy: {targets['by_confidence']}",
              f"- Bài bị đánh dấu rác (is_junk): {targets['junk']}",
              f"- Lỗi parse: {targets['parse_errors']}; input bị cắt: {targets['truncated_inputs']}",
              f"- Ngưỡng độ tin cậy để đổi: `{targets['min_confidence_to_change']}` trở lên",
              f"- **Đề xuất đổi nhãn: {targets['suggested_change']}** "
              f"({targets['suggested_change_by_label']}); giữ News: {targets['keep_news']}",
              f"- Trong số đề xuất đổi, bài is_junk: {targets['suggested_change_but_junk']}"]
    run = summary["llm_run"]
    if run.get("seconds_per_article") is not None:
        lines.append(f"- Thời gian LLM lần chạy này: {run['seconds']} giây "
                     f"({run['seconds_per_article']} giây/bài, lô {run['batch_size']}).")
    lines += ["", "## Bảng kiểm tra",
              f"- Bài đề xuất đổi đã xuất: {summary['review_sheet']['changed_exported']}; bài giữ "
              f"News đã xuất: {summary['review_sheet']['kept_exported']}.", "",
              "## Giới hạn", *[f"- {item}" for item in summary["limitations"]], ""]
    return "\n".join(lines) + "\n"


def plot_label_by_core_edge(targets_summary: Mapping[str, Any]) -> Any:
    """Bar chart: articles per proposed label, split core / edge. Returns a matplotlib Figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = [*LLM_LABELS, PARSE_ERROR]
    core = [targets_summary["label_by_core_edge"][CORE].get(label, 0) for label in labels]
    edge = [targets_summary["label_by_core_edge"][EDGE].get(label, 0) for label in labels]
    figure = Figure(figsize=(8, 3.8), dpi=110)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    positions = list(range(len(labels)))
    axis.bar([p - 0.2 for p in positions], core, width=0.4, label="Bài lõi", color="#0072B2")
    axis.bar([p + 0.2 for p in positions], edge, width=0.4, label="Bài rìa", color="#E69F00")
    for position, (c, e) in zip(positions, zip(core, edge)):
        axis.text(position - 0.2, c, str(c), ha="center", va="bottom", fontsize=8)
        axis.text(position + 0.2, e, str(e), ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions, labels, rotation=20, ha="right", fontsize=8)
    axis.set_ylabel("Số bài")
    axis.set_title("Nhãn LLM đề xuất cho nhóm mục tiêu, theo lõi/rìa")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure


def write_part_a(directory: str | Path, run_id: str, *, summary: dict[str, Any], report_md: str,
                 review_rows: list[dict[str, Any]], figure: Any, guard: Any) -> list[str]:
    """Write the end-of-Part-A files and ``_PART_A_COMPLETE.json`` last. Never overwrites."""
    from vietnamese_topic_classification.analysis.bronze_news.output import write_json

    directory = Path(directory)
    if artifacts.is_part_a_complete(directory):
        raise FileExistsError(f"Phần A của {directory.name} đã hoàn tất, không ghi đè")
    from .review_sheet import write_review_sheet

    write_review_sheet(directory / artifacts.REVIEW_SHEET, review_rows)
    write_json(directory / artifacts.SUMMARY_A, summary, guard=guard)
    guard.check(report_md.splitlines(), artifacts.REPORT_A)
    artifacts.atomic_write_text(directory / artifacts.REPORT_A, report_md)
    figures = directory / artifacts.FIGURES_DIR
    figures.mkdir(parents=True, exist_ok=True)
    tmp = figures / "proposed_label_core_edge.png.tmp"
    figure.savefig(tmp, format="png")
    tmp.replace(figures / "proposed_label_core_edge.png")
    artifacts.mark_complete(directory, artifacts.PART_A_MARKER, run_id,
                            gate_control_passed=summary["gate_control_passed"])
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())


# --------------------------------------------------------------------------- Part B


def build_summary_b(*, run_id: str, cfg: NewsLawReviewConfig, status: str, failed: list[str],
                    gate_control: Mapping[str, Any], gate_review: Mapping[str, Any] | None,
                    counts: Mapping[str, Any], review_run_id: str) -> dict[str, Any]:
    return {
        "part": "B", "run_id": run_id, "review_run_id": review_run_id, "status": status,
        "failed_gates": list(failed), "reviewer": cfg.reviewer_name.strip(),
        "gates": {
            "control": {"passed": bool(gate_control["passed"]),
                        "minimum": gate_control["minimum"]},
            "review": dict(gate_review) if gate_review is not None else None,
        },
        "decisions": dict(counts),
        "v3_plan_note": ("Kế hoạch V3 của nhóm: giữ nhãn News. Silver V3 chỉ chuyển bài có trong "
                         "file quyết định; code Silver V3 hiện tại vẫn theo kế hoạch cũ."),
        "limitations": list(LIMITATIONS),
        "note": "Không chứa văn bản bài viết.",
    }


def render_report_b(summary: Mapping[str, Any]) -> str:
    gates = summary["gates"]
    review = gates["review"]
    lines = [f"# Báo cáo phần B: {summary['run_id']}", ""]
    if summary["status"] == "ready":
        lines.append("**Cả hai cổng ĐẠT.** Đã xuất file quyết định.")
    else:
        lines.append("**KHÔNG xuất file quyết định.** Cổng trượt: "
                     + ", ".join(summary["failed_gates"]) + ".")
    lines += ["", "## Hai cổng",
              f"- Cổng 1 (đối chứng): {'ĐẠT' if gates['control']['passed'] else 'TRƯỢT'} "
              f"(ngưỡng {100 * gates['control']['minimum']:.0f}%)."]
    if review is None:
        lines.append("- Cổng 2 (kiểm tra tay): chưa đánh giá vì cổng 1 đã trượt.")
    else:
        scaled = " (đã quy đổi theo tỉ lệ vì xuất ít bài hơn cấu hình)" if review["scaled"] else ""
        lines += [
            f"- Cổng 2 (kiểm tra tay): {'ĐẠT' if review['passed'] else 'TRƯỢT'}: "
            f"{review['changed_correct']}/{review['changed_exported']} bài đề xuất đổi được đánh "
            f"'dung', cần ít nhất {review['required_correct']}{scaled}; cấu hình "
            f"{review['configured']}.",
            f"- Bài giữ News bị đánh 'sai' (LLM bỏ sót, chỉ báo cáo): {review['kept_missed']}/"
            f"{review['kept_exported']} {review['kept_missed_by_human_label']}"]
    counts = summary["decisions"]
    if summary["status"] == "ready":
        lines += ["", "## Quyết định",
                  f"- Người duyệt: {summary['reviewer']}",
                  f"- Số bài đổi nhãn: {counts['decisions']} {counts['by_label']}",
                  f"- Lõi/rìa: {counts['by_core_edge']}",
                  f"- Nhãn × lõi/rìa: {counts['label_by_core_edge']}",
                  f"- Nguồn quyết định: {counts['by_decided_by']}",
                  f"- Bài người thêm từ nhóm giữ News: {counts['human_added_from_kept_group']}",
                  f"- Giữ News: {counts['kept_news']} {counts['kept_by_reason']}"]
    lines += ["", "## Lưu ý V3", f"- {summary['v3_plan_note']}", "",
              "## Giới hạn", *[f"- {item}" for item in summary["limitations"]], ""]
    return "\n".join(lines) + "\n"


def write_part_b(directory: str | Path, run_id: str, *, summary: dict[str, Any], report_md: str,
                 decisions: list[dict[str, Any]], kept: list[dict[str, Any]],
                 junk: list[dict[str, Any]], guard: Any) -> list[str]:
    """Write Part B files and ``_COMPLETE.json`` last. Decision files only when status is ready."""
    from vietnamese_topic_classification.analysis.bronze_news.output import write_json
    from vietnamese_topic_classification.config import get_v3_domain_labels

    from .decide import KEPT_COLUMNS, validate_decision_rows

    directory = Path(directory)
    if artifacts.is_complete(directory):
        raise FileExistsError(f"{directory.name} đã hoàn tất, không ghi đè")
    if summary["status"] == "ready":
        validate_decision_rows(decisions, get_v3_domain_labels())
        guard.check(junk, artifacts.JUNK)
        artifacts.atomic_write_jsonl(directory / artifacts.DECISIONS, decisions)
        artifacts.atomic_write_csv(directory / artifacts.KEPT_NEWS, KEPT_COLUMNS, kept)
        artifacts.atomic_write_csv(directory / artifacts.JUNK, ("id", "llm_label"), junk)
    write_json(directory / artifacts.SUMMARY_B, summary, guard=guard)
    guard.check(report_md.splitlines(), artifacts.REPORT_B)
    artifacts.atomic_write_text(directory / artifacts.REPORT_B, report_md)
    artifacts.mark_complete(directory, artifacts.COMPLETE_MARKER, run_id, outcome=summary["status"])
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())
