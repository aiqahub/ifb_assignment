import pytest
import torch

from lesson01_input import QUESTION, SCHEMA, build_messages, load_tokenizer, prepare_input


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


def test_question_round_trip(tokenizer):
    ids = tokenizer.encode(QUESTION, add_special_tokens=False)
    assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == QUESTION


def test_prompt_contains_question_and_schema(tokenizer):
    prompt, ids = prepare_input(tokenizer, QUESTION)
    assert QUESTION in prompt and SCHEMA in prompt
    assert ids.ndim == 2 and ids.shape[0] == 1
    assert ids.dtype == torch.long
    assert ids.shape[1] > len(tokenizer.encode(QUESTION, add_special_tokens=False))


def test_empty_question_rejected():
    with pytest.raises(ValueError):
        build_messages("  ")
