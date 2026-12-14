"""Rebuild the Gold V2 lake layout from a Kaggle input dataset.

Kaggle cannot mount Google Drive, so the team uploads the Gold V2 files as a
private Kaggle Dataset. This helper only links those files into the layout that
GoldReader expects; it never modifies the input dataset.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

GOLD_V2_DIR = Path("03_gold") / "v2"


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(source, target)
    except OSError:
        shutil.copy2(source, target)


def build_gold_v2_lake(input_root: str | Path, lake_root: str | Path) -> tuple[Path, str]:
    """Link one Gold V2 snapshot into lake_root and return (lake_root, manifest name)."""
    input_root, lake_root = Path(input_root), Path(lake_root)
    manifests = sorted(input_root.rglob("gold_manifest_v2_*.json"))
    if not manifests:
        raise FileNotFoundError(f"No gold_manifest_v2_*.json found under {input_root}")
    if len(manifests) > 1:
        raise ValueError(f"Found more than one Gold V2 manifest: {[p.name for p in manifests]}")
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    gold_dir = lake_root / GOLD_V2_DIR
    if gold_dir.exists():
        raise FileExistsError(f"Gold V2 lake already exists: {gold_dir}")
    sources = []
    for split, entry in manifest["files"].items():
        name = entry["file_name"]
        matches = sorted(input_root.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Missing {split} file {name} under {input_root}")
        sources.append((matches[0], gold_dir / name))
    for source, target in sources:
        _link(source, target)
    _link(manifest_path, gold_dir / "manifests" / manifest_path.name)
    return lake_root, manifest_path.name
