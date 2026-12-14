"""Contract tests for the Kaggle PhoBERT notebook (it is never executed here)."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/v2/kaggle_phobert_runner.ipynb"


def load_cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def code_source():
    return "\n".join("".join(c["source"]) for c in load_cells() if c["cell_type"] == "code")


def test_notebook_is_valid_and_has_no_saved_outputs():
    cells = load_cells()
    assert cells[0]["cell_type"] == "markdown"
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_notebook_uses_the_repo_scripts_and_gold_v2_layout_helper():
    source = code_source()
    assert "scripts/12_train_phobert.py" in source
    assert "build_gold_v2_lake" in source
    assert "reader.verify()" in source


def test_notebook_never_evaluates_the_test_split():
    source = code_source()
    assert "13_evaluate_phobert_test" not in source
    assert "load_gold_splits" not in source


def test_notebook_keeps_secrets_and_pushes_out():
    source = code_source().lower()
    for forbidden in ("git push", "password", "api_key", "secret"):
        assert forbidden not in source


def test_smoke_test_flag_is_defined_before_it_is_used():
    source = code_source()
    assert source.index("SMOKE_TEST = ") < source.index("if SMOKE_TEST")
