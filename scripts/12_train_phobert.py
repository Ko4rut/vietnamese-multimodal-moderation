"""Fine-tune PhoBERT on a verified Gold snapshot (train and validation only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vietnamese_topic_classification.config.settings import DataLakeConfig
from vietnamese_topic_classification.training.phobert import PhobertConfig
from vietnamese_topic_classification.training.phobert.segment import SEGMENTERS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT; validation only, no test")
    parser.add_argument("--manifest-name", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data-lake-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", default="vinai/phobert-base-v2")
    parser.add_argument("--segmenter", choices=SEGMENTERS, default="pyvi")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--train-limit", type=int, help="Random subset for smoke runs")
    parser.add_argument("--validation-limit", type=int, help="Random subset for smoke runs")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> PhobertConfig:
    return PhobertConfig(
        name=args.name,
        gold_manifest_name=args.manifest_name,
        model_name=args.model_name,
        segmenter=args.segmenter,
        max_length=args.max_length,
        max_chars=args.max_chars,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        class_weights=args.class_weights,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
    )


def main() -> None:
    from vietnamese_topic_classification.training.phobert.trainer import run_phobert_experiment

    args = parse_args()
    result = run_phobert_experiment(
        build_config(args),
        data_lake_root=args.data_lake_root or DataLakeConfig.from_env().root,
        output_root=args.output_root,
    )
    summary = {**result["validation_metrics"], "artifact_dir": result["artifact_dir"]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
