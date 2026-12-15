"""Load a finished PhoBERT experiment and score single texts (torch imported lazily).

Serving goes through the same ``encode_texts`` (whitespace cleanup, max_chars cut,
word segmentation, tokenizer, truncation) that training and test evaluation use,
so the API sees exactly the inputs the model was trained on.
"""

from __future__ import annotations

import json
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


@dataclass(slots=True)
class PhobertPredictor:
    """A fine-tuned model, its tokenizer and segmenter, ready for CPU inference."""

    model: Any
    tokenizer: Any
    segmenter: Segmenter
    max_chars: int
    max_length: int
    num_labels: int

    @classmethod
    def from_artifact(cls, artifact_dir: Path) -> "PhobertPredictor":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        config = read_phobert_config(artifact_dir)
        model = AutoModelForSequenceClassification.from_pretrained(artifact_dir / "model")
        model.eval()
        return cls(
            model=model,
            tokenizer=AutoTokenizer.from_pretrained(artifact_dir / "model"),
            segmenter=get_segmenter(config.segmenter),
            max_chars=config.max_chars,
            max_length=config.max_length,
            num_labels=int(model.config.num_labels),
        )

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        """Softmax probabilities per text, one row of ``num_labels`` values each."""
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
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(mask, dtype=torch.long),
            ).logits
        return torch.softmax(logits.float(), dim=-1).tolist()
