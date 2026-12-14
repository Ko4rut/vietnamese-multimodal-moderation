# Vietnamese Topic Classification Constitution

## Core Principles

### I. Additive Changes Only
New work is added in new modules. Existing TF-IDF training, Gold readers, API and web behavior must not change. Any edit to an existing file must be small, justified in the plan, and covered by a test.

### II. Fair Comparison on the Frozen Gold Split
Every model is trained on Gold train, selected by validation Macro-F1, and scored on test once at the end. Training code reads only train and validation through the existing loaders. Gold files are never rewritten or re-split.

### III. Write-Once Experiments
An experiment artifact is published once under a unique name and never overwritten. A half-finished run is never mistaken for a complete one.

### IV. Repository Style
Follow the existing code: `from __future__ import annotations`, typed dataclasses, small modules with a docstring, thin CLI scripts under `scripts/` and `argparse`. Ruff (line length 100) and pytest must pass. Tests run offline and must not download models or data.

### V. Test-First
Write the test, see it fail, then implement. Heavy optional dependencies (torch, transformers, a word segmenter) are imported lazily so the CI install stays light.

### VI. No Data or Weights in Git
Datasets, model weights and checkpoints stay out of the repository. Only small metrics and config files may be committed.

## Delivery Rules

Commits are authored by the project owner's account. No Co-Authored-By trailer and no credit line for an AI assistant. Each completed task is a small, reviewable commit.

**Version**: 1.0.0 | **Ratified**: 2026-12-14 | **Last Amended**: 2026-12-14
