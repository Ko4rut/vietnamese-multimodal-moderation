"""PhobertConfig validation; no torch required."""

import pytest

from vietnamese_topic_classification.training.phobert import PhobertConfig


def make(**overrides):
    values = {"name": "phobert_v2_trial", "gold_manifest_name": "gold_manifest_v2_x.json"}
    values.update(overrides)
    return PhobertConfig(**values)


def test_defaults_match_the_plan():
    config = make()
    assert config.model_name == "vinai/phobert-base-v2"
    assert config.max_length == 256
    assert config.batch_size * config.grad_accum_steps == 32
    assert config.seed == 42


@pytest.mark.parametrize("name", ["", "bad name", "../escape", "-lead"])
def test_name_must_be_a_safe_slug(name):
    with pytest.raises(ValueError):
        make(name=name)


@pytest.mark.parametrize("manifest", ["gold.txt", "dir/gold.json", "..\\gold.json"])
def test_manifest_must_be_a_json_filename(manifest):
    with pytest.raises(ValueError):
        make(gold_manifest_name=manifest)


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_length", 0),
        ("max_length", 300),
        ("max_chars", 0),
        ("batch_size", 0),
        ("grad_accum_steps", 0),
        ("eval_batch_size", 0),
        ("epochs", 0),
        ("patience", 0),
        ("learning_rate", 0.0),
        ("weight_decay", -0.1),
        ("warmup_ratio", 1.0),
        ("seed", -1),
        ("train_limit", 0),
        ("validation_limit", 0),
        ("segmenter", "unknown"),
    ],
)
def test_numeric_and_choice_fields_are_validated(field, value):
    with pytest.raises(ValueError):
        make(**{field: value})


def test_as_dict_is_json_friendly():
    import json

    json.dumps(make().as_dict())
