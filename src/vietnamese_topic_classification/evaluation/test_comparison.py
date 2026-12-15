"""Score several finished experiments on the same Gold test split, once, and tabulate them."""

from __future__ import annotations

import csv
import hashlib
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from vietnamese_topic_classification.config import get_domain_labels
from vietnamese_topic_classification.data.gold import GoldReader

from .metrics import calculate_metrics
from .report import write_evaluation_report

TEST_FILE = "test_metrics.json"
_CLASSIFIER_NAMES = {
    "logistic_regression": "TF-IDF + Logistic Regression",
    "linear_svc": "TF-IDF + LinearSVC",
}


@dataclass(frozen=True)
class Entry:
    """One finished experiment folder."""

    directory: Path
    kind: str  # "tfidf" or "phobert"
    title: str
    slug: str
    manifest_name: str
    manifest_sha256: str


def describe(directory: Path) -> Entry:
    """Read config.json/metadata.json and decide what kind of model this folder holds."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if config.get("train_limit") or config.get("validation_limit") or str(config.get("name", "")).endswith("_smoke"):
        raise ValueError(f"{directory} là bản chạy thử (smoke), không chấm test trên bản này")
    sha = metadata.get("lineage", {}).get("gold_manifest_sha256")
    if not sha:
        raise ValueError(f"{directory}: metadata.json has no gold_manifest_sha256")
    if (directory / "model.joblib").is_file():
        kind = "tfidf"
        title = _CLASSIFIER_NAMES.get(config["classifier"]["kind"], config["classifier"]["kind"])
    elif (directory / "model").is_dir():
        kind, title = "phobert", "PhoBERT"
    else:
        raise ValueError(f"{directory}: neither model.joblib nor model/ found")
    slug = {"TF-IDF + Logistic Regression": "tfidf_logreg", "TF-IDF + LinearSVC": "tfidf_linear_svc"}.get(
        title, kind
    )
    return Entry(directory, kind, title, slug, config["gold_manifest_name"], sha)


def preflight(entries: Sequence[Entry], data_lake_root: Path) -> dict[str, Any]:
    """Refuse to start unless every model was trained on the very same Gold V2 snapshot."""
    if len({e.slug for e in entries}) != len(entries):
        raise ValueError("Two folders hold the same kind of model")
    if len({(e.manifest_name, e.manifest_sha256) for e in entries}) != 1:
        raise ValueError("The models were trained on different Gold snapshots")
    first = entries[0]
    reader = GoldReader(Path(data_lake_root), first.manifest_name)
    reader.verify()
    current = hashlib.sha256(reader.manifest_path.read_bytes()).hexdigest()
    if current != first.manifest_sha256:
        raise ValueError("Gold manifest in the data lake differs from the training snapshot")
    return {
        "gold_manifest_name": first.manifest_name,
        "gold_manifest_sha256": current,
        "test_rows": int(reader.manifest["files"]["test"]["rows"]),
    }


def check_report(report: dict[str, Any], test_rows: int) -> None:
    """A reused/new report must cover all 25 labels and exactly the test rows."""
    matrix = report["confusion_matrix"]
    if len(report["per_class_f1"]) != len(get_domain_labels()) or len(matrix) != len(matrix[0]):
        raise ValueError("test_metrics.json does not have the 25 canonical labels")
    if sum(sum(row) for row in matrix) != test_rows:
        raise ValueError("test_metrics.json was not computed on the full Gold test split")


def evaluate_tfidf(entry: Entry, data_lake_root: Path) -> dict[str, Any]:
    """Same steps as scripts/07_evaluate_model.py: predict test, write test_metrics.json once."""
    import joblib

    report_path = entry.directory / TEST_FILE
    if report_path.exists():
        raise FileExistsError(f"Test evaluation already exists: {report_path}")
    reader = GoldReader(Path(data_lake_root), entry.manifest_name)
    rows = list(reader.iter_split("test"))
    if not rows:
        raise ValueError("Gold test split is empty")
    model = joblib.load(entry.directory / "model.joblib")
    predictions = model.predict([row["text"] for row in rows])
    metrics = calculate_metrics(
        [row["label_id"] for row in rows], predictions, label_names=get_domain_labels()
    )
    write_evaluation_report(metrics, output_path=report_path)
    return metrics


def evaluate_phobert(entry: Entry, data_lake_root: Path) -> dict[str, Any]:
    from vietnamese_topic_classification.training.phobert.evaluate import (
        evaluate_artifact_on_test,
    )

    return dict(evaluate_artifact_on_test(entry.directory, data_lake_root=Path(data_lake_root)))


def collect(
    entries: Sequence[Entry],
    data_lake_root: Path,
    *,
    evaluate: bool = True,
    evaluators: dict[str, Callable[[Entry, Path], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reuse an existing test_metrics.json, otherwise score the model (once). Returns results."""
    lineage = preflight(entries, data_lake_root)
    runners = {"tfidf": evaluate_tfidf, "phobert": evaluate_phobert, **(evaluators or {})}
    results = []
    for entry in entries:
        path = entry.directory / TEST_FILE
        if path.exists():
            report, source = json.loads(path.read_text(encoding="utf-8")), "đã có sẵn (dùng lại)"
        elif evaluate:
            report, source = runners[entry.kind](entry, Path(data_lake_root)), "vừa chấm lần này"
        else:
            raise FileNotFoundError(f"{entry.title}: chưa có {path}, không thể --report-only")
        check_report(report, lineage["test_rows"])
        results.append({"entry": entry, "report": report, "source": source})
    return lineage, results


def _rows(results: Sequence[dict[str, Any]]) -> tuple[list[str], list[list[str]], list[str], list[list[str]]]:
    head = ["Mô hình", "Accuracy", "Macro-F1", "Weighted-F1"]
    overall = [
        [r["entry"].title]
        + [f"{r['report'][k]:.4f}" for k in ("accuracy", "macro_f1", "weighted_f1")]
        for r in results
    ]
    labels = list(results[0]["report"]["per_class_f1"])
    support = [sum(row) for row in results[0]["report"]["confusion_matrix"]]
    head2 = ["Nhãn", "Số mẫu test"] + [r["entry"].title for r in results]
    per_class = [
        [label, str(support[i])] + [f"{r['report']['per_class_f1'][label]:.4f}" for r in results]
        for i, label in enumerate(labels)
    ]
    return head, overall, head2, per_class


def _md(head: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _html(head: list[str], body: list[list[str]]) -> str:
    def cell(tag: str, text: str) -> str:
        return f"<{tag} style='border:1px solid #000;padding:3px 6px'>{html.escape(text)}</{tag}>"

    rows = ["<tr>" + "".join(cell("th", h) for h in head) + "</tr>"]
    rows += ["<tr>" + "".join(cell("td", c) for c in row) + "</tr>" for row in body]
    return "<table style='border-collapse:collapse;font-family:Times New Roman'>" + "".join(rows) + "</table>"


def _csv(path: Path, head: list[str], body: list[list[str]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:  # BOM: Excel reads tiếng Việt đúng
        writer = csv.writer(stream)
        writer.writerow(head)
        writer.writerows(body)


def _write(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def _confusion_png(path: Path, title: str, labels: Sequence[str], matrix: Sequence[Sequence[int]]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    n = len(labels)
    norm = [[(v / sum(row) if sum(row) else 0.0) for v in row] for row in matrix]
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(f"Ma trận nhầm lẫn (chuẩn hóa theo hàng) - {title}")
    for i in range(n):
        for j in range(n):
            if matrix[i][j]:
                ax.text(j, i, str(matrix[i][j]), ha="center", va="center", fontsize=5,
                        color="white" if norm[i][j] > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=200)  # new file only: caller guarantees the folder is fresh
    plt.close(fig)
    return True


def write_reports(lineage: dict[str, Any], results: Sequence[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Create the files for the report in a fresh folder (never overwrites)."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} đã có file; chọn thư mục mới")
    out_dir.mkdir(parents=True, exist_ok=True)
    head, overall, head2, per_class = _rows(results)
    labels = list(results[0]["report"]["per_class_f1"])
    note = (
        f"Tập test Gold V2: {lineage['test_rows']} mẫu, manifest `{lineage['gold_manifest_name']}` "
        f"(sha256 {lineage['gold_manifest_sha256'][:12]}...). Mỗi mô hình chỉ chấm một lần."
    )
    sources = "\n".join(f"- {r['entry'].title}: {r['source']}" for r in results)
    _write(
        out_dir / "test_summary.md",
        f"# Kết quả trên tập test\n\n{note}\n\n{sources}\n\n## Tổng quan\n\n{_md(head, overall)}\n\n"
        f"## F1 từng nhãn\n\n{_md(head2, per_class)}\n",
    )
    _write(
        out_dir / "test_summary.html",
        "<meta charset='utf-8'><h3>Tổng quan</h3>" + _html(head, overall)
        + "<h3>F1 từng nhãn</h3>" + _html(head2, per_class),
    )
    _csv(out_dir / "test_overall.csv", head, overall)
    _csv(out_dir / "test_per_class_f1.csv", head2, per_class)
    for r in results:
        slug, matrix = r["entry"].slug, r["report"]["confusion_matrix"]
        _csv(out_dir / f"confusion_{slug}.csv", ["Thật \\ Dự đoán"] + labels,
             [[label] + [str(v) for v in row] for label, row in zip(labels, matrix)])
        _confusion_png(out_dir / f"confusion_{slug}.png", r["entry"].title, labels, matrix)
    payload = {
        **lineage,
        "models": [
            {"title": r["entry"].title, "artifact_dir": str(r["entry"].directory),
             "source": r["source"], **r["report"]}
            for r in results
        ],
    }
    _write(out_dir / "test_summary.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return sorted(out_dir.iterdir())
