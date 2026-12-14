"""Segmenter registry; the pyvi test is skipped when pyvi is not installed."""

import pytest

from vietnamese_topic_classification.training.phobert.segment import (
    SEGMENTERS,
    get_segmenter,
    segment_text,
)


def test_known_segmenters_are_listed():
    assert set(SEGMENTERS) == {"none", "pyvi", "vncorenlp"}


def test_none_segmenter_returns_text_unchanged():
    assert get_segmenter("none")("học sinh") == "học sinh"


def test_unknown_segmenter_is_rejected():
    with pytest.raises(ValueError):
        get_segmenter("magic")


def test_segment_text_collapses_whitespace_then_truncates():
    seen = []

    def record(text: str) -> str:
        seen.append(text)
        return text

    assert segment_text("a  b\n\nc dddd", record, max_chars=7) == "a b c d"
    assert seen == ["a b c d"]


def test_segment_text_rejects_nonpositive_limit():
    with pytest.raises(ValueError):
        segment_text("abc", lambda text: text, max_chars=0)


def test_pyvi_joins_compound_words():
    pytest.importorskip("pyvi")
    result = get_segmenter("pyvi")("Học sinh trường trung học")
    assert "Học_sinh" in result


def test_missing_optional_package_gives_a_clear_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("pyvi"):
            raise ImportError("no pyvi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pyvi"):
        get_segmenter("pyvi")
