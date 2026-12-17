"""Load trusted sklearn and PhoBERT experiments on demand, with clear readiness."""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from vietnamese_topic_classification.config import get_domain_labels

from .registry import resolve_descriptor
from .types import ClassifierName, LoadedModel, ModelDescriptor, ModelUnavailable


def _check_sklearn_version(descriptor: ModelDescriptor) -> None:
    stored = descriptor.sklearn_version
    if stored is None:
        warnings.warn(
            "Artifact has no sklearn_version; compatibility cannot be verified.",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    if stored.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        raise ModelUnavailable(
            "Phiên bản scikit-learn không tương thích: model được train với "
            f"{stored}, server đang dùng {sklearn.__version__}. "
            "Hãy cài đúng major.minor version trước khi load."
        )


@lru_cache(maxsize=8)
def _load_pipeline(directory: str, classifier_name: ClassifierName) -> tuple[Pipeline, tuple[int, ...]]:
    """Load only once per process; restart the server to replace an artifact."""
    pipeline = joblib.load(Path(directory) / "model.joblib")
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected an sklearn Pipeline")
    if not isinstance(pipeline.named_steps.get("tfidf"), TfidfVectorizer):
        raise ValueError("Model must contain a fitted TF-IDF transformer")
    estimator = pipeline.named_steps.get("classifier")
    expected_type = (
        LogisticRegression if classifier_name == "logistic_regression" else LinearSVC
    )
    if not isinstance(estimator, expected_type):
        raise ValueError("Classifier type does not match config.json")
    if not callable(getattr(pipeline, "predict", None)):
        raise ValueError("Missing predict method")
    raw_classes = getattr(pipeline, "classes_", None)
    if raw_classes is None:
        raise ValueError("Unfitted classifier")
    classes = tuple(int(item) for item in raw_classes)
    labels = get_domain_labels()
    if (
        len(classes) < 2
        or len(classes) != len(set(classes))
        or any(item < 0 or item >= len(labels) for item in classes)
    ):
        raise ValueError("Classes do not match canonical domain IDs")
    return pipeline, classes


@lru_cache(maxsize=2)
def _load_phobert(directory: str) -> tuple[Any, tuple[int, ...]]:
    """Load the fine-tuned PhoBERT once per process (needs torch, transformers, pyvi)."""
    from vietnamese_topic_classification.training.phobert.serving import PhobertPredictor

    predictor = PhobertPredictor.from_artifact(Path(directory))
    if predictor.num_labels != len(get_domain_labels()):
        raise ValueError("PhoBERT label count does not match canonical domain IDs")
    return predictor, tuple(range(predictor.num_labels))


def _validate_phobert_files(directory: Path) -> None:
    """Give actionable readiness errors before importing the large ML stack."""
    model_dir = directory / "model"
    if not (model_dir / "config.json").is_file():
        raise ModelUnavailable("PhoBERT thiếu model/config.json trong artifact.")

    weights = ("model.safetensors", "pytorch_model.bin")
    indexed = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    if not any((model_dir / name).is_file() for name in (*weights, *indexed)):
        raise ModelUnavailable(
            "PhoBERT thiếu trọng số model/model.safetensors hoặc pytorch_model.bin."
        )
    if not (
        (model_dir / "tokenizer.json").is_file()
        or all((model_dir / name).is_file() for name in ("vocab.txt", "bpe.codes"))
    ):
        raise ModelUnavailable(
            "PhoBERT thiếu tokenizer: cần tokenizer.json hoặc vocab.txt và bpe.codes."
        )


def get_loaded_model(model_id: str | None = None) -> LoadedModel:
    descriptor = resolve_descriptor(model_id)
    if descriptor.classifier != "phobert":
        _check_sklearn_version(descriptor)
    if descriptor.classifier == "phobert":
        _validate_phobert_files(descriptor.directory)
    try:
        if descriptor.classifier == "phobert":
            pipeline, classes = _load_phobert(str(descriptor.directory))
        else:
            pipeline, classes = _load_pipeline(
                str(descriptor.directory), descriptor.classifier
            )
        return LoadedModel(descriptor=descriptor, pipeline=pipeline, classes=classes)
    except ModuleNotFoundError as exc:
        if descriptor.classifier == "phobert":
            raise ModelUnavailable(
                f"PhoBERT thiếu dependency '{exc.name}'. "
                'Cài python -m pip install -e ".[api,phobert]" rồi khởi động lại FastAPI.'
            ) from exc
        raise ModelUnavailable(
            f"Model '{descriptor.model_id}' thiếu dependency cần thiết."
        ) from exc
    except RuntimeError as exc:
        if descriptor.classifier == "phobert" and (
            str(exc).startswith("Segmenter ")
            or str(exc).startswith("VTC_PHOBERT_DEVICE=")
        ):
            raise ModelUnavailable(
                f"PhoBERT: {exc}. Kiểm tra segmenter trong config.json."
            ) from exc
        raise ModelUnavailable(
            f"Không thể load model '{descriptor.model_id}'. Kiểm tra artifact và dependencies."
        ) from exc
    except Exception as exc:
        # Never leak internal paths, unpickling errors or tracebacks to clients.
        raise ModelUnavailable(
            f"Không thể load model '{descriptor.model_id}'. "
            "Kiểm tra tính tương thích của artifact, tokenizer và dependencies."
        ) from exc
