"""Score a finished PhoBERT experiment on the Gold test split, once."""

from __future__ import annotations

import json
from pathlib import Path

from vietnamese_topic_classification.config import get_domain_labels
from vietnamese_topic_classification.evaluation.metrics import calculate_metrics
from vietnamese_topic_classification.evaluation.model import ClassificationMetrics
from vietnamese_topic_classification.training.dataset import load_gold_splits

from .artifacts import PARTIAL_SUFFIX, write_test_metrics
from .config import PhobertConfig
from .data import encode_texts
from .segment import get_segmenter
from .trainer import gold_lineage, predict_labels


def evaluate_artifact_on_test(
    artifact_dir: Path, *, data_lake_root: Path
) -> ClassificationMetrics:
    """Predict the Gold test split with the saved model and write test_metrics.json."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if artifact_dir.name.endswith(PARTIAL_SUFFIX):
        raise ValueError(f"{artifact_dir} is a partial run, not a finished experiment")
    if (artifact_dir / "test_metrics.json").exists():
        raise FileExistsError(f"Test metrics already exist in {artifact_dir}")

    raw_config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    config = PhobertConfig(**{k: v for k, v in raw_config.items() if k != "classifier"})

    expected = metadata["lineage"]["gold_manifest_sha256"]
    if gold_lineage(data_lake_root, config.gold_manifest_name)["gold_manifest_sha256"] != expected:
        raise ValueError("Gold snapshot differs from the one used for training")
    test = load_gold_splits(
        data_lake_root=data_lake_root, manifest_name=config.gold_manifest_name
    )["test"]

    tokenizer = AutoTokenizer.from_pretrained(artifact_dir / "model")
    model = AutoModelForSequenceClassification.from_pretrained(artifact_dir / "model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    rows = encode_texts(
        test["texts"],
        tokenizer,
        get_segmenter(config.segmenter),
        max_chars=config.max_chars,
        max_length=config.max_length,
    )
    predictions = predict_labels(
        model,
        rows,
        batch_size=config.eval_batch_size,
        pad_token_id=tokenizer.pad_token_id,
        device=device,
    )
    report = calculate_metrics(test["labels"], predictions, label_names=get_domain_labels())
    write_test_metrics(artifact_dir, report)
    return report
