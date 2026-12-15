"""Score the TF-IDF models and PhoBERT on the same Gold test split (once) and tabulate them."""

from __future__ import annotations

import argparse
from pathlib import Path

from vietnamese_topic_classification.config.settings import DataLakeConfig
from vietnamese_topic_classification.evaluation.test_comparison import (
    collect,
    describe,
    write_reports,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all experiment models on Gold test")
    parser.add_argument("--artifact-dir", type=Path, action="append", required=True,
                        help="Experiment folder (repeat for each model)")
    parser.add_argument("--data-lake-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New folder for the report files")
    parser.add_argument("--report-only", action="store_true",
                        help="Only build tables from existing test_metrics.json; never score")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    root = args.data_lake_root or DataLakeConfig.from_env().root
    entries = [describe(path) for path in args.artifact_dir]
    order = {"tfidf_logreg": 0, "tfidf_linear_svc": 1, "phobert": 2}
    entries.sort(key=lambda e: order.get(e.slug, 3))
    lineage, results = collect(entries, root, evaluate=not args.report_only)
    for path in write_reports(lineage, results, args.output_dir):
        print(path)
    for r in results:
        rep = r["report"]
        print(f"{r['entry'].title}: acc={rep['accuracy']:.4f} macroF1={rep['macro_f1']:.4f} "
              f"weightedF1={rep['weighted_f1']:.4f} [{r['source']}]")


if __name__ == "__main__":
    main()
