"""Fine-tune PhoBERT on Gold train and score Gold validation (never test).

torch and transformers are imported inside functions so that importing this
module works in the lightweight CI install.
"""

from __future__ import annotations

import hashlib
import random
import shutil
import time
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any, Sequence, TypedDict

from vietnamese_topic_classification.config import get_domain_labels
from vietnamese_topic_classification.data.gold import GoldReader
from vietnamese_topic_classification.evaluation.metrics import calculate_metrics
from vietnamese_topic_classification.evaluation.model import ClassificationMetrics
from vietnamese_topic_classification.evaluation.report import write_evaluation_report
from vietnamese_topic_classification.training.dataset import load_gold_training_splits
from vietnamese_topic_classification.training.model import ExperimentResult, TextSplit

from .artifacts import begin_partial, publish, write_json, write_train_log
from .config import PhobertConfig
from .data import collate_batch, encode_texts
from .hub import check_model_access
from .segment import get_segmenter


class FitResult(TypedDict):
    best_epoch: int
    validation_report: ClassificationMetrics
    log_rows: list[dict[str, float | int]]
    device: str
    train_seconds: float


def limit_split(split: TextSplit, limit: int | None, *, seed: int) -> TextSplit:
    """Deterministic random subset for smoke runs; None or a large limit keeps all rows."""
    size = len(split["ids"])
    if limit is None or limit >= size:
        return split
    keep = sorted(random.Random(seed).sample(range(size), limit))
    return {
        "ids": [split["ids"][i] for i in keep],
        "texts": [split["texts"][i] for i in keep],
        "labels": [split["labels"][i] for i in keep],
    }


def class_weight_vector(labels: Sequence[int], *, num_labels: int) -> list[float]:
    """Inverse-frequency weights; labels absent from training keep weight 1."""
    counts = [0] * num_labels
    for label in labels:
        counts[label] += 1
    present = sum(1 for count in counts if count)
    return [len(labels) / (present * count) if count else 1.0 for count in counts]


def gold_lineage(data_lake_root: Path, manifest_name: str) -> dict[str, object]:
    """Checksum-verified pointer back to the Gold snapshot used for training."""
    reader = GoldReader(data_lake_root, manifest_name)
    reader.verify()
    return {
        "gold_manifest_name": manifest_name,
        "gold_manifest_sha256": hashlib.sha256(reader.manifest_path.read_bytes()).hexdigest(),
        "gold_source": reader.manifest["source"],
    }


def predict_labels(
    model: Any,
    rows: Sequence[Sequence[int]],
    *,
    batch_size: int,
    pad_token_id: int,
    device: Any,
) -> list[int]:
    """Argmax label per row, batching by length for speed but keeping input order."""
    import torch

    order = sorted(range(len(rows)), key=lambda index: len(rows[index]))
    predictions = [0] * len(rows)
    model.eval()
    use_amp = torch.device(device).type == "cuda"
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = collate_batch([(rows[i], 0) for i in indices], pad_token_id=pad_token_id)
            with torch.autocast(device_type=torch.device(device).type, enabled=use_amp):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
            for index, label in zip(indices, logits.argmax(dim=-1).tolist()):
                predictions[index] = label
    return predictions


def fit_phobert(
    config: PhobertConfig,
    train: TextSplit,
    validation: TextSplit,
    *,
    model_dir: Path,
) -> FitResult:
    """Train, evaluate each epoch on validation and save the best model to model_dir."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    labels = get_domain_labels()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    segmenter = get_segmenter(config.segmenter)
    encode = partial(
        encode_texts,
        tokenizer=tokenizer,
        segmenter=segmenter,
        max_chars=config.max_chars,
        max_length=config.max_length,
    )
    train_rows = encode(train["texts"])
    validation_rows = encode(validation["texts"])

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: index for index, name in enumerate(labels)},
    ).to(device)
    pad_token_id = tokenizer.pad_token_id

    loader = DataLoader(
        list(zip(train_rows, train["labels"])),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=partial(collate_batch, pad_token_id=pad_token_id),
        generator=torch.Generator().manual_seed(config.seed),
    )
    total_steps = ceil(len(loader) / config.grad_accum_steps) * config.epochs
    no_decay = ("bias", "LayerNorm.weight")
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in named if not any(k in n for k in no_decay)],
                "weight_decay": config.weight_decay,
            },
            {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights = (
        torch.tensor(class_weight_vector(train["labels"], num_labels=len(labels))).to(device)
        if config.class_weights
        else None
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    log_rows: list[dict[str, float | int]] = []
    best_f1, best_epoch, best_report = -1.0, 0, None
    stale_epochs = 0
    started = time.monotonic()
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        epoch_loss = torch.zeros((), device=device)
        for step, batch in enumerate(loader, start=1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
            loss = loss_fn(logits.float(), batch["labels"].to(device))
            scaler.scale(loss / config.grad_accum_steps).backward()
            epoch_loss += loss.detach()
            if step % config.grad_accum_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        predictions = predict_labels(
            model,
            validation_rows,
            batch_size=config.eval_batch_size,
            pad_token_id=pad_token_id,
            device=device,
        )
        report = calculate_metrics(validation["labels"], predictions, label_names=labels)
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(float(epoch_loss) / len(loader), 6),
                "validation_macro_f1": report["macro_f1"],
                "validation_accuracy": report["accuracy"],
                "elapsed_seconds": round(time.monotonic() - started, 1),
            }
        )
        print(f"epoch {epoch}: {log_rows[-1]}", flush=True)
        if report["macro_f1"] > best_f1:
            best_f1, best_epoch, best_report, stale_epochs = report["macro_f1"], epoch, report, 0
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    assert best_report is not None
    return {
        "best_epoch": best_epoch,
        "validation_report": best_report,
        "log_rows": log_rows,
        "device": str(device),
        "train_seconds": round(time.monotonic() - started, 1),
    }


def run_phobert_experiment(
    config: PhobertConfig, *, data_lake_root: Path, output_root: Path
) -> ExperimentResult:
    """Read verified Gold, train, and publish a write-once experiment folder."""
    import torch
    import transformers

    check_model_access(config.model_name)
    train, validation = load_gold_training_splits(
        data_lake_root=data_lake_root, manifest_name=config.gold_manifest_name
    )
    train = limit_split(train, config.train_limit, seed=config.seed)
    validation = limit_split(validation, config.validation_limit, seed=config.seed)
    lineage = gold_lineage(data_lake_root, config.gold_manifest_name)

    partial_dir = begin_partial(output_root, config.name)
    try:
        fit = fit_phobert(config, train, validation, model_dir=partial_dir / "model")
    except Exception:
        # A run that never saved a model leaves nothing worth keeping.
        if not (partial_dir / "model").exists():
            shutil.rmtree(partial_dir, ignore_errors=True)
        raise

    report = fit["validation_report"]
    summary = {key: report[key] for key in ("accuracy", "macro_f1", "weighted_f1")}
    write_json(
        partial_dir / "config.json",
        {**config.as_dict(), "classifier": {"kind": "phobert"}},
    )
    write_json(
        partial_dir / "metadata.json",
        {
            "experiment_name": config.name,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "seed": config.seed,
            "selection_metric": "macro_f1",
            "best_epoch": fit["best_epoch"],
            "device": fit["device"],
            "train_seconds": fit["train_seconds"],
            "train_rows": len(train["ids"]),
            "validation_rows": len(validation["ids"]),
            "lineage": lineage,
            "validation_metrics": summary,
            "test_evaluated": False,
        },
    )
    write_evaluation_report(report, output_path=partial_dir / "validation_metrics.json")
    write_train_log(partial_dir / "train_log.csv", fit["log_rows"])
    final = publish(partial_dir, output_root, config.name)
    return {
        "experiment_name": config.name,
        "gold_manifest_name": config.gold_manifest_name,
        "validation_metrics": summary,
        "artifact_dir": str(final),
        "validation_report": report,
    }
