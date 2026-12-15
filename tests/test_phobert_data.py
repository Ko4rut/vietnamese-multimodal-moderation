"""Encoding and batching; a fake tokenizer keeps the pure-Python tests offline."""

import pytest

from vietnamese_topic_classification.training.phobert.data import (
    collate_batch,
    encode_texts,
    pad_batch,
)


class FakeTokenizer:
    """Maps each whitespace token to its length, adds <s>=0 and </s>=2 like RoBERTa."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, *, truncation, max_length, return_attention_mask):
        assert truncation is True
        assert return_attention_mask is False
        self.calls.append(list(texts))
        ids = []
        for text in texts:
            body = [len(word) + 3 for word in text.split()][: max_length - 2]
            ids.append([0, *body, 2])
        return {"input_ids": ids}


def test_encode_texts_segments_truncates_and_keeps_order():
    tokenizer = FakeTokenizer()
    encoded = encode_texts(
        ["một hai ba bốn", "xin chào"],
        tokenizer,
        lambda text: text.replace(" ", "_", 1),
        max_chars=1000,
        max_length=4,
    )
    assert [len(row) for row in encoded] == [4, 3]
    assert tokenizer.calls == [["một_hai ba bốn", "xin_chào"]]


def test_encode_texts_works_in_chunks():
    tokenizer = FakeTokenizer()
    encoded = encode_texts(
        ["a", "b", "c"], tokenizer, lambda text: text, max_chars=10, max_length=8, chunk_size=2
    )
    assert len(encoded) == 3
    assert [len(call) for call in tokenizer.calls] == [2, 1]


def test_encode_texts_rejects_bad_chunk_size():
    with pytest.raises(ValueError):
        encode_texts(["a"], FakeTokenizer(), str, max_chars=5, max_length=8, chunk_size=0)


def test_pad_batch_pads_right_and_builds_mask():
    ids, mask = pad_batch([[5, 6, 7], [8]], pad_token_id=1)
    assert ids == [[5, 6, 7], [8, 1, 1]]
    assert mask == [[1, 1, 1], [1, 0, 0]]


def test_pad_batch_requires_rows():
    with pytest.raises(ValueError):
        pad_batch([], pad_token_id=1)


def test_collate_batch_returns_tensors():
    torch = pytest.importorskip("torch")
    batch = collate_batch([([5, 6], 3), ([7], 4)], pad_token_id=1)
    assert batch["input_ids"].shape == (2, 2)
    assert batch["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert batch["labels"].tolist() == [3, 4]
    assert batch["labels"].dtype == torch.long
