"""Vietnamese word segmentation for PhoBERT (it expects words joined by "_")."""

from __future__ import annotations

import os
from typing import Callable

Segmenter = Callable[[str], str]

SEGMENTERS = ("none", "pyvi", "vncorenlp")


def _identity(text: str) -> str:
    return text


def _pyvi_segmenter() -> Segmenter:
    try:
        from pyvi import ViTokenizer
    except ImportError as exc:
        raise RuntimeError("Segmenter 'pyvi' needs the package: pip install pyvi") from exc
    return ViTokenizer.tokenize


def _vncorenlp_segmenter() -> Segmenter:
    try:
        import py_vncorenlp
    except ImportError as exc:
        raise RuntimeError(
            "Segmenter 'vncorenlp' needs Java and the package: pip install py_vncorenlp"
        ) from exc
    save_dir = os.environ.get("VNCORENLP_DIR", "/tmp/vncorenlp")
    os.makedirs(save_dir, exist_ok=True)
    if not os.path.isfile(os.path.join(save_dir, "VnCoreNLP-1.2.jar")):
        py_vncorenlp.download_model(save_dir=save_dir)
    annotator = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir)
    return lambda text: " ".join(annotator.word_segment(text))


def get_segmenter(kind: str) -> Segmenter:
    """Return a callable turning plain text into word-segmented text."""
    if kind == "none":
        return _identity
    if kind == "pyvi":
        return _pyvi_segmenter()
    if kind == "vncorenlp":
        return _vncorenlp_segmenter()
    raise ValueError(f"Unknown segmenter {kind!r}; choose from {list(SEGMENTERS)}")


def segment_text(text: str, segmenter: Segmenter, *, max_chars: int) -> str:
    """Collapse whitespace, keep the first max_chars characters, then segment."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    return segmenter(" ".join(text.split())[:max_chars])
