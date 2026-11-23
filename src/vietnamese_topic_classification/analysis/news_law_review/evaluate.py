"""Gate 1 (control sets) and the summary of the target cluster."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from .config import (
    CHANGE_LABELS,
    CONFIDENCE_ORDER,
    LLM_LABELS,
    NewsLawReviewConfig,
    confidence_rank,
)
from .selection import CONTROL_LAW, CONTROL_NEWS, CORE, EDGE, TARGET, Article

PARSE_ERROR = "parse_error"
MISSING = "chua_co_ket_qua"
CONFUSION_COLUMNS = (*LLM_LABELS, PARSE_ERROR)


def predicted_label(result: Mapping[str, Any] | None) -> str:
    """The label the model proposed, or ``parse_error`` / ``chua_co_ket_qua`` (never a guess)."""
    if result is None:
        return MISSING
    if result.get("status") != "candidate":
        return PARSE_ERROR
    return str(result["label"])


def rate_passes(correct: int, total: int, minimum: float) -> bool:
    """``correct / total >= minimum`` without float surprises (exactly 80% passes 0.80)."""
    return total > 0 and correct * 1_000_000 >= round(minimum * 1_000_000) * total


def evaluate_controls(items: Iterable[Article], results: Mapping[str, Mapping[str, Any]],
                      cfg: NewsLawReviewConfig) -> dict[str, Any]:
    """Gate 1: the share of Law controls answered Law and of News controls answered News.

    ``parse_error`` (and a missing answer) counts as wrong.
    """
    items = list(items)
    out: dict[str, Any] = {"minimum": cfg.gate_control_min}
    confusion: dict[str, Counter] = {}
    for set_name in (CONTROL_LAW, CONTROL_NEWS):
        group = [a for a in items if a.set == set_name]
        counts: Counter = Counter()
        correct = 0
        for article in group:
            prediction = predicted_label(results.get(article.id))
            counts[prediction] += 1
            correct += prediction == article.expected_label
        expected = group[0].expected_label if group else ""
        out[set_name] = {
            "expected_label": expected, "n": len(group), "correct": correct,
            "rate": (correct / len(group)) if group else None,
            "passed": rate_passes(correct, len(group), cfg.gate_control_min),
            "parse_errors": counts[PARSE_ERROR] + counts[MISSING],
        }
        confusion[f"{set_name}:{expected}"] = counts
    out["confusion"] = {
        row: {col: int(counts.get(col, 0)) for col in (*CONFUSION_COLUMNS, MISSING)
              if counts.get(col, 0) or col in CONFUSION_COLUMNS}
        for row, counts in confusion.items()
    }
    out["passed"] = bool(out[CONTROL_LAW]["passed"] and out[CONTROL_NEWS]["passed"])
    return out


def is_suggested_change(result: Mapping[str, Any] | None, min_confidence: str) -> bool:
    """Law/Sensitive with at least ``min_confidence``; everything else means "keep News"."""
    if result is None or result.get("status") != "candidate":
        return False
    return (result.get("label") in CHANGE_LABELS
            and confidence_rank(result.get("confidence")) >= confidence_rank(min_confidence))


def classify_targets(items: Iterable[Article], results: Mapping[str, Mapping[str, Any]],
                     cfg: NewsLawReviewConfig) -> list[dict[str, Any]]:
    """One row per target article (no text): the model's proposal and ``suggested_change``."""
    rows = []
    for article in items:
        if article.set != TARGET:
            continue
        result = results.get(article.id)
        ok = result is not None and result.get("status") == "candidate"
        rows.append({
            "id": article.id, "core_or_edge": article.core_or_edge,
            "status": result.get("status") if result else MISSING,
            "llm_label": result["label"] if ok else "",
            "llm_confidence": result["confidence"] if ok else "",
            "llm_reason": result["reason"] if ok else (result or {}).get("error", ""),
            "is_junk": bool(result.get("is_junk")) if ok else False,
            "input_truncated": article.input_truncated,
            "suggested_change": is_suggested_change(result, cfg.min_confidence_to_change),
        })
    return rows


def summarize_targets(targets: list[dict[str, Any]], cfg: NewsLawReviewConfig) -> dict[str, Any]:
    """Counts by proposed label, confidence and core/edge, junk, parse errors, suggested change."""
    by_label = Counter(r["llm_label"] or PARSE_ERROR for r in targets)
    by_confidence = Counter(r["llm_confidence"] or "(không có)" for r in targets)
    label_by_edge = {
        side: dict(Counter(r["llm_label"] or PARSE_ERROR for r in targets
                           if r["core_or_edge"] == side))
        for side in (CORE, EDGE)
    }
    changed = [r for r in targets if r["suggested_change"]]
    return {
        "n": len(targets),
        "by_label": {k: by_label.get(k, 0) for k in (*LLM_LABELS, PARSE_ERROR)},
        "by_confidence": {k: by_confidence.get(k, 0) for k in (*CONFIDENCE_ORDER, "(không có)")},
        "label_by_core_edge": label_by_edge,
        "core": sum(r["core_or_edge"] == CORE for r in targets),
        "edge": sum(r["core_or_edge"] == EDGE for r in targets),
        "junk": sum(r["is_junk"] for r in targets),
        "parse_errors": sum(r["status"] != "candidate" for r in targets),
        "truncated_inputs": sum(r["input_truncated"] for r in targets),
        "min_confidence_to_change": cfg.min_confidence_to_change,
        "suggested_change": len(changed),
        "suggested_change_by_label": {
            label: sum(r["llm_label"] == label for r in changed) for label in CHANGE_LABELS},
        "suggested_change_by_core_edge": {
            side: sum(r["core_or_edge"] == side for r in changed) for side in (CORE, EDGE)},
        "suggested_change_but_junk": sum(r["is_junk"] for r in changed),
        "keep_news": len(targets) - len(changed),
    }


def gate_control_message(gate: Mapping[str, Any]) -> str:
    """Plain-language verdict for the notebook."""
    law, news = gate[CONTROL_LAW], gate[CONTROL_NEWS]

    def pct(group: Mapping[str, Any]) -> str:
        rate = group["rate"]
        return "n/a" if rate is None else f"{100 * rate:.0f}%"

    line = (f"Bộ đối chứng Law: {law['correct']}/{law['n']} ({pct(law)}) | "
            f"bộ đối chứng News: {news['correct']}/{news['n']} ({pct(news)}) | "
            f"ngưỡng: {100 * gate['minimum']:.0f}% mỗi bên.")
    if gate["passed"]:
        return line + "\nCổng 1 ĐẠT: LLM phân biệt được hai nhãn trên bài đã biết rõ."
    return line + ("\nCổng 1 KHÔNG ĐẠT. KHÔNG được dùng kết quả này để đổi nhãn. Notebook vẫn "
                   "chạy tiếp để xuất số liệu; hãy xem lại prompt/model rồi chạy run mới.")
