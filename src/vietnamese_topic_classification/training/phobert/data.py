"""Turn raw Gold text into padded PhoBERT batches (torch is imported lazily)."""

from __future__ import annotations

from typing import Any, Sequence

from .segment import Segmenter, segment_text


def encode_texts(
    texts: Sequence[str],
    tokenizer: Any,
    segmenter: Segmenter,
    *,
    max_chars: int,
    max_length: int,
    chunk_size: int = 512,
) -> list[list[int]]:
    """Segment, tokenize and truncate texts, keeping their order."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    encoded: list[list[int]] = []
    for start in range(0, len(texts), chunk_size):
        chunk = [
            segment_text(text, segmenter, max_chars=max_chars)
            for text in texts[start : start + chunk_size]
        ]
        output = tokenizer(
            chunk, truncation=True, max_length=max_length, return_attention_mask=False
        )
        encoded.extend(list(row) for row in output["input_ids"])
    return encoded


def pad_batch(
    sequences: Sequence[Sequence[int]], *, pad_token_id: int
) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad to the longest sequence and build the attention mask."""
    if not sequences:
        raise ValueError("Cannot pad an empty batch")
    width = max(len(row) for row in sequences)
    ids = [list(row) + [pad_token_id] * (width - len(row)) for row in sequences]
    mask = [[1] * len(row) + [0] * (width - len(row)) for row in sequences]
    return ids, mask


def collate_batch(
    items: Sequence[tuple[Sequence[int], int]], *, pad_token_id: int
) -> dict[str, Any]:
    """Collate (token ids, label) pairs into tensors for the model."""
    import torch

    ids, mask = pad_batch([row for row, _ in items], pad_token_id=pad_token_id)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor([label for _, label in items], dtype=torch.long),
    }
