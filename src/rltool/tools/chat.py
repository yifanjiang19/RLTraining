"""Chat-template tokenization that returns a flat list of token ids.

transformers 5.x changed `apply_chat_template(..., tokenize=True)` to return a
`BatchEncoding` rather than `list[int]`. Passing that straight to vLLM fails in a
thoroughly unhelpful way -- iterating a BatchEncoding yields its *string* keys, so
vLLM's input validation dies on

    TypeError: '>' not supported between instances of 'str' and 'int'

several frames deep in its input processor, with nothing pointing at the
tokenizer. Normalizing in one place keeps that from recurring, and keeps the
rollout loop, the eval harness and the trainer adapter tokenizing identically --
which PLAN.md risk #3 (train/eval drift) depends on.
"""

from __future__ import annotations

from typing import Any


def to_token_ids(result: Any) -> list[int]:
    """Coerce any apply_chat_template return shape into list[int]."""
    # BatchEncoding / dict from transformers >= 5
    if hasattr(result, "keys") and "input_ids" in result:
        result = result["input_ids"]

    # Tensors (return_tensors was set somewhere upstream)
    if hasattr(result, "tolist"):
        result = result.tolist()

    if not isinstance(result, list):
        raise TypeError(f"cannot coerce {type(result)!r} to token ids")

    # Batched call returns [[ids]]; unwrap the single row.
    if result and isinstance(result[0], list):
        if len(result) != 1:
            raise ValueError(f"expected a single sequence, got {len(result)}")
        result = result[0]

    if result and not isinstance(result[0], int):
        raise TypeError(f"expected int token ids, got {type(result[0])!r}")
    return list(result)


def apply_chat_template_ids(
    tokenizer: Any, messages: list[dict], add_generation_prompt: bool = True
) -> list[int]:
    return to_token_ids(
        tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True
        )
    )
