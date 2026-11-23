"""Gate 2 (human spot check) and the per-article decision file for Silver V3.

A decision file is produced only when gate 1 AND gate 2 pass AND ``REVIEWER_NAME`` is not empty.
The fields mirror what ``SilverV3Pipeline._load_decisions`` checks: ``id``, ``label`` (a V3 label
other than ``News``), ``approved=true``, ``needs_review=false``, ``reviewer``, ``reason``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .config import CHANGE_LABELS, NEWS, OTHER, UNSURE, NewsLawReviewConfig
from .review_sheet import GROUP_CHANGED, GROUP_KEPT

REVIEW_NOTE = "duyệt theo lô, cổng 1 và cổng 2 đạt"
MAX_REASON = 500

READY = "ready"
GATE_FAILED = "gate_failed"
REVIEWER_MISSING = "reviewer_missing"

DECISION_FIELDS = ("id", "label", "approved", "needs_review", "reviewer", "reason",
                   "source_domain", "decided_by", "llm_label", "llm_confidence", "core_or_edge",
                   "review_run_id")
KEPT_COLUMNS = ("id", "reason_code", "reason_text", "llm_label", "llm_confidence", "core_or_edge",
                "is_junk")


def required_correct(cfg: NewsLawReviewConfig, n_exported: int) -> int | None:
    """Correct answers needed in the exported "suggested change" rows.

    ``GATE_REVIEW_MIN_CORRECT`` when the full ``REVIEW_CHANGED_N`` rows were exported, otherwise
    the same ratio rounded up (integer arithmetic, no float surprises).
    """
    if n_exported <= 0:
        return None
    if n_exported == cfg.review_changed_n:
        return cfg.gate_review_min_correct
    return -(-cfg.gate_review_min_correct * n_exported // cfg.review_changed_n)


def evaluate_review(sheet_rows: Iterable[Mapping[str, Any]],
                    cfg: NewsLawReviewConfig) -> dict[str, Any]:
    """Gate 2 from a validated filled sheet (see ``review_sheet.read_filled_sheet``)."""
    rows = list(sheet_rows)
    changed = [r for r in rows if r["group"] == GROUP_CHANGED]
    kept = [r for r in rows if r["group"] == GROUP_KEPT]
    correct = sum(r["verdict"] == "dung" for r in changed)
    needed = required_correct(cfg, len(changed))
    missed = [r for r in kept if r["verdict"] == "sai"]
    return {
        "changed_exported": len(changed), "changed_correct": correct,
        "changed_wrong": len(changed) - correct, "required_correct": needed,
        "configured": f"{cfg.gate_review_min_correct}/{cfg.review_changed_n}",
        "scaled": 0 < len(changed) != cfg.review_changed_n,
        "passed": needed is not None and correct >= needed,
        "kept_exported": len(kept), "kept_missed": len(missed),
        "kept_missed_by_human_label": dict(Counter(r["human_label"] for r in missed)),
        "note": "kept_missed chỉ để báo cáo (LLM bỏ sót), không ảnh hưởng cổng 2",
    }


@dataclass
class DecisionResult:
    status: str
    failed: list[str] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)


def _kept_reason(target: Mapping[str, Any]) -> tuple[str, str]:
    if target["status"] != "candidate":
        return "loi_parse", "LLM không trả lời đúng định dạng nên không có đề xuất"
    label = target["llm_label"]
    if label in CHANGE_LABELS:
        return "do_tin_cay_thap", (
            f"LLM đề xuất {label} nhưng độ tin cậy '{target['llm_confidence']}' dưới ngưỡng")
    codes = {NEWS: "llm_de_xuat_news", OTHER: "llm_de_xuat_khac", UNSURE: "llm_khong_chac"}
    return codes.get(label, "khac"), str(target["llm_reason"])


def _clip(text: str) -> str:
    return " ".join(text.split())[:MAX_REASON]


def decide(cfg: NewsLawReviewConfig, *, gate_control: Mapping[str, Any],
           gate_review: Mapping[str, Any], targets: list[dict[str, Any]],
           sheet_rows: Iterable[Mapping[str, Any]], review_run_id: str) -> DecisionResult:
    """Apply the gates and build the decisions. No decision when a gate fails or no reviewer."""
    failed = []
    if not gate_control["passed"]:
        failed.append("cổng 1 (bộ đối chứng)")
    if not gate_review["passed"]:
        failed.append("cổng 2 (kiểm tra tay)")
    if failed:
        return DecisionResult(GATE_FAILED, failed=failed)
    reviewer = cfg.reviewer_name.strip()
    if not reviewer:
        return DecisionResult(REVIEWER_MISSING, failed=["REVIEWER_NAME để trống"])

    sheet = {r["id"]: r for r in sheet_rows}
    suggested_ids = {t["id"] for t in targets if t["suggested_change"]}
    decisions: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    for target in targets:
        checked = sheet.get(target["id"])
        label, decided_by, reason = None, "", ""
        if checked is not None and checked["verdict"] == "sai":
            human = checked["human_label"]
            if human in CHANGE_LABELS:
                label, decided_by = human, "human"
                note = f" Ghi chú: {checked['note']}" if checked["note"] else ""
                reason = _clip(
                    f"Người duyệt sửa nhãn thành {human}.{note} | LLM đề xuất "
                    f"{target['llm_label'] or 'không có'}: {target['llm_reason']}")
            else:
                code = "nguoi_duyet_giu_news" if human == NEWS else "nguoi_duyet_khac"
                kept.append(_kept_row(target, code, f"Người duyệt chọn nhãn {human}"))
                continue
        elif target["suggested_change"]:
            label, decided_by = target["llm_label"], "llm_batch"
            reason = _clip(f"{target['llm_reason']} | {REVIEW_NOTE}")
        else:
            code, text = _kept_reason(target)
            kept.append(_kept_row(target, code, text))
            continue
        decisions.append({
            "id": target["id"], "label": label, "approved": True, "needs_review": False,
            "reviewer": reviewer, "reason": reason, "source_domain": cfg.news_label,
            "decided_by": decided_by, "llm_label": target["llm_label"],
            "llm_confidence": target["llm_confidence"], "core_or_edge": target["core_or_edge"],
            "review_run_id": review_run_id,
        })
    counts = {
        "decisions": len(decisions), "kept_news": len(kept),
        "by_label": dict(Counter(d["label"] for d in decisions)),
        "by_core_edge": dict(Counter(d["core_or_edge"] for d in decisions)),
        "by_decided_by": dict(Counter(d["decided_by"] for d in decisions)),
        "label_by_core_edge": {
            f"{d_label}/{side}": n for (d_label, side), n in sorted(
                Counter((d["label"], d["core_or_edge"]) for d in decisions).items())},
        "kept_by_reason": dict(Counter(k["reason_code"] for k in kept)),
        "human_added_from_kept_group": sum(
            1 for d in decisions
            if d["decided_by"] == "human" and d["id"] not in suggested_ids),
    }
    return DecisionResult(READY, decisions=decisions, kept=kept, counts=counts)


def _kept_row(target: Mapping[str, Any], code: str, text: str) -> dict[str, Any]:
    return {"id": target["id"], "reason_code": code, "reason_text": _clip(text),
            "llm_label": target["llm_label"], "llm_confidence": target["llm_confidence"],
            "core_or_edge": target["core_or_edge"], "is_junk": target["is_junk"]}


def junk_rows(targets: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ids (and the proposed label) of target articles the model flagged as junk. No text."""
    return [{"id": t["id"], "llm_label": t["llm_label"]} for t in targets if t["is_junk"]]


def validate_decision_rows(rows: Iterable[Mapping[str, Any]], allowed_labels: Iterable[str]) -> None:
    """The same conditions as ``SilverV3Pipeline._load_decisions`` (label in the V3 list and not
    ``News``, ``approved is True``, ``needs_review is False``, non-empty reviewer and reason, no
    duplicate id). Raises ``ValueError``; used as a self-check before the file is written."""
    allowed = set(allowed_labels)
    seen: set[str] = set()
    for number, row in enumerate(rows, 1):
        record_id, label = row.get("id"), row.get("label")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"Decision line {number}: missing id")
        if record_id in seen:
            raise ValueError(f"Duplicate decision id: {record_id}")
        seen.add(record_id)
        if not isinstance(label, str) or label not in allowed or label == NEWS:
            raise ValueError(f"Decision {record_id}: unknown V3 label {label!r}")
        if row.get("approved") is not True:
            raise ValueError(f"Decision {record_id}: not human-approved")
        if row.get("needs_review") is not False:
            raise ValueError(f"Decision {record_id}: still needs review")
        for name in ("reviewer", "reason"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"Decision {record_id}: {name} is required")

