# Feature Specification: PhoBERT training experiment

**Feature Branch**: `claude/project-thread-wk5ucf`
**Created**: 2026-12-14
**Status**: Draft
**Input**: Add PhoBERT as a third experiment model, trained on Kaggle from the frozen Gold V2 split, so its results can be compared with the two TF-IDF baselines. Serving it from the API is a later feature.

## User Scenarios & Testing

### User Story 1 - Train PhoBERT from a Kaggle notebook (Priority: P1)

A team member opens one notebook on Kaggle, runs it with "Save & Run All", and gets a complete, checksum-verified PhoBERT experiment artifact without touching code.

**Why this priority**: Without a trained model there is nothing to compare or demo.

**Independent Test**: Run the training CLI on a tiny sample with a small random model on CPU. It publishes an artifact containing config, metadata, validation metrics, a training log and the model folder.

**Acceptance Scenarios**:
1. **Given** a verified Gold V2 manifest, **When** training finishes, **Then** the artifact holds validation Macro-F1, accuracy, weighted F1, per-class F1 and a confusion matrix for all 25 labels.
2. **Given** an experiment name that already exists, **When** training starts, **Then** it fails before training and nothing is overwritten.
3. **Given** a run that stops half way, **When** the session is restarted, **Then** the partial output is reported and never treated as a finished experiment.

### User Story 2 - Compare fairly with the TF-IDF baselines (Priority: P2)

The group can score the chosen PhoBERT on the Gold V2 test split once, in a separate explicit step.

**Independent Test**: The evaluation CLI refuses to run on a missing or partial artifact and writes `test_metrics.json` only once.

**Acceptance Scenarios**:
1. **Given** a finished artifact, **When** the test evaluation runs, **Then** it writes `test_metrics.json` using the same metric report format as the TF-IDF models.
2. **Given** `test_metrics.json` already exists, **When** the step runs again, **Then** it fails instead of overwriting.

### Edge Cases
- Very long articles: only the first characters are segmented and only the first 256 tokens are used.
- Very rare labels: the report still lists all 25 labels, even with zero predictions.
- No GPU: training still runs on CPU for smoke tests, slowly.
- Word segmenter missing: fail with a clear message, never silently skip segmentation.

## Requirements

### Functional Requirements
- **FR-001**: The system MUST read only Gold train and validation for training, via the existing `load_gold_training_splits`.
- **FR-002**: The system MUST word-segment text with one configurable segmenter and record its name in the artifact.
- **FR-003**: The system MUST truncate to a configurable maximum token length (default 256).
- **FR-004**: The system MUST select the best epoch by validation Macro-F1 and keep that model.
- **FR-005**: The system MUST publish the artifact once, using the same file names as TF-IDF artifacts (`config.json`, `metadata.json`, `validation_metrics.json`) plus `train_log.csv` and `model/`.
- **FR-006**: The system MUST offer a thin CLI and a Kaggle notebook that call it.
- **FR-007**: Test evaluation MUST be a separate step that writes `test_metrics.json` once.
- **FR-008**: Existing TF-IDF code, API and web behavior MUST NOT change.

### Key Entities
- **PhobertConfig**: experiment name, Gold manifest, model name, segmenter, max length, batch size, accumulation, learning rate, epochs, seed.
- **Artifact**: the published experiment folder.

## Success Criteria
- **SC-001**: A smoke run on 200 rows completes on CPU in under 5 minutes.
- **SC-002**: All offline tests, ruff and the existing 198 tests pass in CI without torch installed.
- **SC-003**: The full Gold V2 run produces validation metrics in the same format as the TF-IDF experiments.

## Assumptions
- Training happens on Kaggle with GPU and Internet on; the Gold V2 files are uploaded as a private Kaggle Dataset.
- Serving through the API is out of scope here and follows in the next feature.
- Default segmenter is `pyvi` (pure Python); `vncorenlp` is an option.
