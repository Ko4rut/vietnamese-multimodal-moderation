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


def test_notebook_keeps_credentials_out_of_the_code():
    import re

    source = code_source()
    lowered = source.lower()
    for forbidden in ("git push", "password", "api_key", "print(os.environ"):
        assert forbidden not in lowered
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", source)


def test_notebook_reads_the_hub_token_from_kaggle_secrets_and_checks_access():
    source = code_source()
    assert 'get_secret("HF_TOKEN")' in source
    assert "check_model_access(MODEL_NAME)" in source
    assert source.index("check_model_access(MODEL_NAME)") < source.index("12_train_phobert.py")


def test_notebook_prefers_a_model_attached_as_kaggle_input():
    source = code_source()
    assert 'find_local_model("/kaggle/input")' in source
    assert source.index("find_local_model(") < source.index("check_model_access(MODEL_NAME)")


def test_smoke_test_flag_is_defined_before_it_is_used():
    source = code_source()
    assert source.index("SMOKE_TEST = ") < source.index("if SMOKE_TEST")
