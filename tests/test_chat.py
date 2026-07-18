"""Tests for chat-template tokenization normalization.

Regression guard for a transformers 5.x change: `apply_chat_template(tokenize=True)`
returns a BatchEncoding, not list[int]. Handing that to vLLM surfaces as
`TypeError: '>' not supported between instances of 'str' and 'int'` deep in vLLM's
input validation, because iterating a BatchEncoding yields its string keys.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.tools.chat import to_token_ids  # noqa: E402


class FakeBatchEncoding(dict):
    """Stand-in for transformers' BatchEncoding: dict-like, iterates as keys."""


def test_plain_list_passes_through():
    assert to_token_ids([1, 2, 3]) == [1, 2, 3]


def test_batch_encoding_is_unwrapped():
    encoding = FakeBatchEncoding(input_ids=[1, 2, 3], attention_mask=[1, 1, 1])
    assert to_token_ids(encoding) == [1, 2, 3]


def test_nested_single_sequence_is_unwrapped():
    assert to_token_ids([[1, 2, 3]]) == [1, 2, 3]


def test_batch_encoding_with_nested_ids():
    encoding = FakeBatchEncoding(input_ids=[[4, 5]], attention_mask=[[1, 1]])
    assert to_token_ids(encoding) == [4, 5]


def test_tensor_like_is_converted():
    class FakeTensor:
        def tolist(self):
            return [7, 8, 9]

    assert to_token_ids(FakeTensor()) == [7, 8, 9]


def test_multiple_sequences_raise():
    with pytest.raises(ValueError, match="single sequence"):
        to_token_ids([[1, 2], [3, 4]])


def test_string_elements_raise_clearly():
    """The exact failure mode: keys leaking through instead of ids."""
    with pytest.raises(TypeError, match="expected int token ids"):
        to_token_ids(["input_ids", "attention_mask"])


def test_unsupported_type_raises():
    with pytest.raises(TypeError, match="cannot coerce"):
        to_token_ids(42)


def test_empty_list_is_allowed():
    assert to_token_ids([]) == []
