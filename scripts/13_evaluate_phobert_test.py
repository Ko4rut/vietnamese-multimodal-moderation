"""Score a finished PhoBERT experiment on the Gold test split (write-once)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vietnamese_topic_classification.config.settings import DataLakeConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a chosen PhoBERT model on Gold test")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--data-lake-root", type=Path)
    return parser.parse_args(argv)


def main() -> None:
    from vietnamese_topic_classification.training.phobert.evaluate import (
        evaluate_artifact_on_test,
    )

    args = parse_args()
    report = evaluate_artifact_on_test(
        args.artifact_dir,
        data_lake_root=args.data_lake_root or DataLakeConfig.from_env().root,
    )
    summary = {key: report[key] for key in ("accuracy", "macro_f1", "weighted_f1")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
