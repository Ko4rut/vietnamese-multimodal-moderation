"""Load fine-tuned PhoBERT from local weights using the training preprocessing path.

No files are downloaded from Hugging Face during inference. The segmenter,
normalization, character limit and token truncation are read from the saved
experiment configuration, not duplicated in the API.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import PhobertConfig
from .data import encode_texts, pad_batch
from .segment import Segmenter, get_segmenter


def read_phobert_config(artifact_dir: Path) -> PhobertConfig:
    """Rebuild the training config from the experiment's config.json."""
    raw = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    return PhobertConfig(**{key: value for key, value in raw.items() if key != "classifier"})


def _inference_device(torch: Any) -> str:
    """Use CUDA when available; allow deterministic CPU-only deployment."""
    preference = os.getenv("VTC_PHOBERT_DEVICE", "auto").strip().lower()
    if preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("VTC_PHOBERT_DEVICE must be auto, cpu, or cuda")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("VTC_PHOBERT_DEVICE=cuda nhưng PyTorch không tìm thấy CUDA.")
    return "cuda" if preference != "cpu" and torch.cuda.is_available() else "cpu"


@dataclass(slots=True)
class PhobertPredictor:
    """A fine-tuned model, its tokenizer and segmenter, ready for local inference."""

    model: Any
    tokenizer: Any
    segmenter: Segmenter
    max_chars: int
    max_length: int
    num_labels: int
    device: str = "cpu"

    @classmethod
    def from_artifact(cls, artifact_dir: Path) -> "PhobertPredictor":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        config = read_phobert_config(artifact_dir)
        local_model_dir = artifact_dir / "model"
        device = _inference_device(torch)
        tokenizer = AutoTokenizer.from_pretrained(local_model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_model_dir, local_files_only=True
        )
        model.to(device)
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            segmenter=get_segmenter(config.segmenter),
            max_chars=config.max_chars,
            max_length=config.max_length,
            num_labels=int(model.config.num_labels),
            device=device,
        )

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        """Softmax probabilities with canonical label indices (not SVC margins)."""
        import torch

        rows = encode_texts(
            texts,
            self.tokenizer,
            self.segmenter,
            max_chars=self.max_chars,
            max_length=self.max_length,
        )
        ids, mask = pad_batch(rows, pad_token_id=self.tokenizer.pad_token_id)
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.tensor(ids, dtype=torch.long, device=self.device),
                attention_mask=torch.tensor(mask, dtype=torch.long, device=self.device),
            ).logits
        return torch.softmax(logits.float(), dim=-1).cpu().tolist()
