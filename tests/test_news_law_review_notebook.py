"""Validate the News/Law review notebook and run its non-Colab cells on fake inputs."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("yaml")
nbformat = pytest.importorskip("nbformat")
pytest.importorskip("IPython")

import news_law_review_fakes as nf  # noqa: E402

from vietnamese_topic_classification.analysis.news_law_review import artifacts  # noqa: E402
from vietnamese_topic_classification.analysis.news_law_review.config import (  # noqa: E402
    NewsLawReviewConfig,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/17_generate_news_law_review_notebook.py"
NOTEBOOK = ROOT / "notebooks/v3/eda/02_news_law_review_colab.ipynb"


def load_cells() -> list[dict]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_generated_notebook_is_current(tmp_path) -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    outdated = tmp_path / "old.ipynb"
    outdated.write_text("outdated", encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), "--check", "--output", str(outdated)],
                            capture_output=True)
    assert result.returncode != 0
    fresh = tmp_path / "fresh.ipynb"
    subprocess.run([sys.executable, str(SCRIPT), "--output", str(fresh)], check=True)
    assert fresh.read_text(encoding="utf-8") == NOTEBOOK.read_text(encoding="utf-8")


def test_notebook_is_valid_and_clean() -> None:
    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))
    cells = load_cells()
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        ast.parse(cell["source"])
        assert "input(" not in cell["source"] and "getpass" not in cell["source"]
        assert not re.search(r"^\s*[!%]", cell["source"], re.M), "no shell/magic lines"


def test_cell_order_tags_and_parts() -> None:
    cells = load_cells()
    order = [c["id"] for c in cells]
    assert order.index("config") < order.index("gpu") < order.index("clone") < order.index("lake")
    assert order.index("lake") < order.index("section-1") < order.index("section-9")
    tagged = [c["id"] for c in cells if "colab-only" in c["metadata"].get("tags", [])]
    assert tagged == ["clone", "install", "drive"]
    steps = [c["id"] for c in cells if re.fullmatch(r"section-[1-9]", c["id"])]
    assert steps == [f"section-{n}" for n in range(1, 10)]
    by_id = {c["id"]: c for c in cells}
    for n in range(1, 8):
        assert by_id[f"section-{n}"]["source"].startswith("if RUN_PART_A:\n")
    assert by_id["section-a-end"]["source"].startswith("if RUN_PART_A:\n")
    for n in (8, 9):
        assert by_id[f"section-{n}"]["source"].startswith("if RUN_PART_B:\n")
    source = "\n".join(c["source"] for c in cells if c["cell_type"] == "code")
    for token in ("NewsLawReviewConfig", "load_bronze_pool", "load_eda_assignments",
                  "build_selection", "run_llm", "evaluate_controls", "select_review_rows",
                  "check_part_b", "finish_part_b", "choose_output_root", "make_guard"):
        assert token in source, token
    assert "04_reports" not in source and "DATA_LAKE_ROOT /" not in source
    assert "344" not in source.replace("EXPECTED_TARGET_SIZE = 344", "")  # counts are measured
    assert "3006" not in source and "1510" not in source and "1.510" not in source
    assert "import torch" not in source and "import transformers" not in source
    text = "\n".join(c["source"] for c in cells)
    assert "LLM chỉ đề xuất" in text and "chỉ khi cả hai cổng đạt và có người duyệt" in text.replace(
        "Bài chỉ được đổi nhãn khi cả hai cổng đạt và có người duyệt",
        "chỉ khi cả hai cổng đạt và có người duyệt")


def test_config_cell_defaults_match_the_spec() -> None:
    cells = {c["id"]: c for c in load_cells()}
    ns: dict = {}
    exec(cells["config"]["source"], ns)
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", ns["GIT_REF"])
    expected = {
        "GIT_REF": "feat/bronze-news-eda-v3", "SEED": 42, "USE_DRIVE": True,
        "DATA_LAKE_ROOT_OVERRIDE": None, "BRONZE_MANIFEST_NAME": None,
        "OUTPUT_ROOT_OVERRIDE": None, "TARGET_CLUSTER": 6, "CONTROL_NEWS_CLUSTERS": (3, 9),
        "CONTROL_PER_LABEL": 30, "MODEL_NAME": "Qwen/Qwen2.5-14B-Instruct",
        "MODEL_REVISION": "main", "LLM_BACKEND": "transformers", "MAX_INPUT_CHARS": 1500,
        "REVIEW_CHANGED_N": 20, "REVIEW_KEPT_N": 10, "EXCERPT_CHARS": 800,
        "GATE_CONTROL_MIN": 0.80, "GATE_REVIEW_MIN_CORRECT": 17,
        "MIN_CONFIDENCE_TO_CHANGE": "trung_binh", "REVIEWER_NAME": "",
        "RUN_PART_A": True, "RUN_PART_B": True,
    }
    for key, value in expected.items():
        assert ns[key] == value, key
    assert ns["EDA_RUN_DIR"].endswith(
        "MyDrive/vmm_outputs/bronze_news_eda/bronze_news_b1def804_seed42_7ffa6ac2")
    for key in ("MAX_NEW_TOKENS", "BATCH_SIZE", "CHECKPOINT_EVERY"):
        assert type(ns[key]) is int and ns[key] > 0
    assert ns["BATCH_SIZE"] <= 4  # safe default for a 16 GB T4
    cfg = NewsLawReviewConfig.from_mapping(ns)
    assert cfg.seed == 42 and cfg.target_cluster == 6 and cfg.reviewer_name == ""


def test_gpu_cell_fails_early_with_a_clear_message(monkeypatch) -> None:
    import shutil

    cells = {c["id"]: c for c in load_cells()}
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="Change runtime type"):
        exec(cells["gpu"]["source"], {"RUN_PART_A": True, "LLM_BACKEND": "transformers"})
    exec(cells["gpu"]["source"], {"RUN_PART_A": False, "LLM_BACKEND": "transformers"})
    exec(cells["gpu"]["source"], {"RUN_PART_A": True, "LLM_BACKEND": "fake"})


class Session:
    """Runs the notebook's non-Colab cells in one namespace, like one Colab session."""

    def __init__(self, tmp_path: Path, data: dict, llm, **overrides) -> None:
        self.overrides = {
            "DATA_LAKE_ROOT_OVERRIDE": str(data["lake"]), "OUTPUT_ROOT_OVERRIDE": str(tmp_path / "out"),
            "EDA_RUN_DIR": str(data["eda_dir"]), "USE_DRIVE": False,
            "EXPECTED_TARGET_SIZE": nf.TARGET_SIZE, "LLM_BACKEND": "fake", "BATCH_SIZE": 9,
            "CHECKPOINT_EVERY": 2, **overrides}
        self.llm = llm
        self.namespace: dict = {"PROJECT_DIR": None, "FAKE_LLM_FN": llm}

    def run(self) -> dict:
        for cell in load_cells():
            if cell["cell_type"] != "code" or "colab-only" in cell["metadata"].get("tags", []):
                continue
            exec(compile(cell["source"], cell["id"], "exec"), self.namespace)
            if cell["id"] == "config":
                self.namespace.update(self.overrides)
                self.namespace["MOUNTED"] = False  # the Colab-only drive cell is skipped here
        return self.namespace


class ForbiddenLLM:
    def __call__(self, prompt: str) -> str:
        raise AssertionError("the model must not be called")


def fill_sheet(run_dir: Path, wrong: int = 1) -> None:
    path = run_dir / artifacts.REVIEW_SHEET
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = list(reader.fieldnames), list(reader)
    changed = 0
    for row in rows:
        row["human_verdict"] = "dung"
        if row["group"] == "de_xuat_doi":
            if changed < wrong:
                row.update(human_verdict="sai", human_label="News", note="đọc xong thấy là tin chung")
            changed += 1
    with (run_dir / artifacts.REVIEW_SHEET_FILLED).open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_notebook_runs_part_a_then_part_b_in_a_new_session(tmp_path, capsys) -> None:
    data = nf.make_inputs(tmp_path)
    lake_before = tree_hashes(data["lake"])
    eda_before = tree_hashes(data["eda_dir"])
    llm = nf.FakeLLM()

    # ---- Part A (GPU session)
    ns = Session(tmp_path, data, llm).run()
    printed = capsys.readouterr().out
    assert tree_hashes(data["lake"]) == lake_before   # nothing written to the Data Lake
    assert tree_hashes(data["eda_dir"]) == eda_before  # nor to the EDA run
    run_dir = Path(ns["RUN_DIR"])
    assert run_dir == tmp_path / "out" / "news_law_review" / ns["run_id"]
    assert ns["run_id"].startswith(f"news_law_review_{data['sha256'][:8]}_seed42_")
    for name in (artifacts.SUMMARY_A, artifacts.REPORT_A, artifacts.REVIEW_SHEET,
                 artifacts.LLM_RESULTS, artifacts.SELECTION, artifacts.RUN_CONFIG,
                 artifacts.PART_A_MARKER, "figures/proposed_label_core_edge.png"):
        assert (run_dir / name).is_file(), name
    assert not artifacts.is_complete(run_dir)  # Part B has not run
    assert not (run_dir / artifacts.DECISIONS).exists()

    n_news = len({r["id"] for r in data["rows"]
                  if r["domain"] == "News" and (r["text"] or "").strip()})
    assert f"Bài 'News' dùng được: {n_news:,}" in printed  # counted at run time, not hard-coded
    assert "Định nghĩa lõi/rìa" in printed and "Cổng 1 ĐẠT" in printed
    assert "Bài này thuộc nhãn nào?" in printed       # the sample prompt is shown
    assert "Phần B dừng ở đây" in printed             # no filled sheet yet: soft stop, no error
    assert "review_sheet_filled.csv" in printed
    assert llm.calls == 150
    probes = [a for a in llm.articles]
    assert not any(p[:40] in printed for p in probes if len(p) > 40
                   and p[:40] not in ns["SAMPLE_TEXT"])
    summary = json.loads((run_dir / artifacts.SUMMARY_A).read_text(encoding="utf-8"))
    assert summary["selection"]["target_size"] == nf.TARGET_SIZE
    assert summary["gate_control_passed"] is True
    for name in (artifacts.SUMMARY_A, artifacts.REPORT_A):
        content = (run_dir / name).read_text(encoding="utf-8")
        assert not any(p[:40] in content for p in probes)

    # ---- running the notebook again never overwrites and never calls the model
    before = tree_hashes(run_dir)
    again = Session(tmp_path, data, ForbiddenLLM()).run()
    printed = capsys.readouterr().out
    assert again["run_id"] == ns["run_id"] and "KHÔNG ghi đè" in printed
    assert tree_hashes(run_dir) == before

    # ---- the reviewer fills the sheet; Part B runs alone in a CPU session
    fill_sheet(run_dir, wrong=1)
    session_b = Session(tmp_path, data, ForbiddenLLM(), RUN_PART_A=False,
                        REVIEWER_NAME="Người Duyệt", DATA_LAKE_ROOT_OVERRIDE=None,
                        AUTO_DOWNLOAD_ZIP=False)
    b = session_b.run()
    printed = capsys.readouterr().out
    assert "Phần B không cần Data Lake" in printed and b["DATA_LAKE_ROOT"] is None
    assert "run_id" not in b  # Part A cells did nothing in this session
    assert artifacts.is_complete(run_dir)
    for name in (artifacts.DECISIONS, artifacts.KEPT_NEWS, artifacts.JUNK, artifacts.SUMMARY_B,
                 artifacts.REPORT_B, artifacts.COMPLETE_MARKER):
        assert (run_dir / name).is_file(), name
    assert (run_dir.parent / f"{ns['run_id']}.zip").is_file()
    decisions = artifacts.read_jsonl(run_dir / artifacts.DECISIONS)
    assert decisions and all(d["approved"] is True and d["reviewer"] == "Người Duyệt"
                             for d in decisions)
    assert "Kết quả phần B: ready" in printed and "GIỮ nhãn News" in printed
    assert tree_hashes(data["lake"]) == lake_before
    content = (run_dir / artifacts.SUMMARY_B).read_text(encoding="utf-8")
    assert not any(p[:40] in content for p in probes)

    # ---- a finished run is not overwritten by a second Part B
    done = tree_hashes(run_dir)
    Session(tmp_path, data, ForbiddenLLM(), RUN_PART_A=False, REVIEWER_NAME="Khác",
            AUTO_DOWNLOAD_ZIP=False).run()
    printed = capsys.readouterr().out
    assert "KHÔNG ghi đè" in printed
    assert {k: v for k, v in tree_hashes(run_dir).items()} == done


def test_part_b_stops_softly_without_a_sheet_and_does_not_need_the_lake(tmp_path, capsys) -> None:
    data = nf.make_inputs(tmp_path)
    Session(tmp_path, data, nf.FakeLLM(), RUN_PART_B=False).run()
    capsys.readouterr()
    run_dir = next((tmp_path / "out" / "news_law_review").iterdir())
    session = Session(tmp_path, data, ForbiddenLLM(), RUN_PART_A=False, REVIEWER_NAME="An",
                      DATA_LAKE_ROOT_OVERRIDE=str(tmp_path / "no_such_lake"))
    session.run()
    printed = capsys.readouterr().out
    assert "Phần B không cần Data Lake" in printed
    assert "Phần B dừng ở đây" in printed and not artifacts.is_complete(run_dir)


def test_notebook_gate_failure_is_reported_and_blocks_decisions(tmp_path, capsys) -> None:
    data = nf.make_inputs(tmp_path)

    class BrokenControls(nf.FakeLLM):
        def __call__(self, prompt: str) -> str:
            article = nf.extract_article(prompt)
            if article.startswith(("Pháp", "Văn", "Nghị")):  # some Law control articles
                self.calls += 1
                return '{"label": "Khac", "confidence": "cao", "is_junk": false, "reason": "x"}'
            return super().__call__(prompt)

    Session(tmp_path, data, BrokenControls(), RUN_PART_B=False,
            GATE_CONTROL_MIN=0.999).run()
    printed = capsys.readouterr().out
    assert "KHÔNG được dùng kết quả" in printed
    run_dir = next((tmp_path / "out" / "news_law_review").iterdir())
    summary = json.loads((run_dir / artifacts.SUMMARY_A).read_text(encoding="utf-8"))
    assert summary["gate_control_passed"] is False
    assert "KHÔNG ĐẠT" in (run_dir / artifacts.REPORT_A).read_text(encoding="utf-8")
    Session(tmp_path, data, ForbiddenLLM(), RUN_PART_A=False, REVIEWER_NAME="An",
            GATE_CONTROL_MIN=0.999, AUTO_DOWNLOAD_ZIP=False).run()
    assert not (run_dir / artifacts.DECISIONS).exists() and artifacts.is_complete(run_dir)
