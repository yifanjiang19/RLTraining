"""Tests for Example (de)serialization.

Regression guard: parquet round-trips missing values as NaN rather than None, and
NaN is truthy. A `if data.get(field):` guard therefore passes it through, which
fed a float to json.loads and broke loading of the combined math+code training
table. Single-domain eval tables never hit it, so it only surfaced at train time.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.data.schema import Example  # noqa: E402


def math_example(**overrides):
    base = dict(
        task_id="m1", task_type="math", source="gsm8k",
        question="What is 2+2?", answer="4",
    )
    base.update(overrides)
    return Example(**base)


def code_example(**overrides):
    base = dict(
        task_id="c1", task_type="code", source="mbpp",
        question="Add two numbers.", test_kind="asserts",
        test_payload=["assert add(1, 2) == 3"], signature="def add(a, b):",
    )
    base.update(overrides)
    return Example(**base)


class TestRoundTrip:
    def test_math_round_trip(self):
        original = math_example()
        restored = Example.from_dict(original.to_dict())
        assert restored == original

    def test_code_round_trip(self):
        original = code_example()
        restored = Example.from_dict(original.to_dict())
        assert restored == original
        assert restored.test_payload == ["assert add(1, 2) == 3"]

    def test_pytest_payload_is_a_string_not_a_list(self):
        original = code_example(test_kind="pytest", test_payload="def test_x(): pass")
        restored = Example.from_dict(original.to_dict())
        assert restored.test_payload == "def test_x(): pass"


class TestNaNHandling:
    def test_nan_test_payload_becomes_none(self):
        """The exact bug: math rows in a mixed table carry NaN, not None."""
        row = math_example().to_dict()
        row["test_payload"] = float("nan")
        restored = Example.from_dict(row)
        assert restored.test_payload is None

    def test_nan_optional_fields_become_none(self):
        row = math_example().to_dict()
        for field in ("test_kind", "entry_point", "signature", "difficulty", "level"):
            row[field] = float("nan")
        restored = Example.from_dict(row)
        assert restored.test_kind is None
        assert restored.entry_point is None
        assert restored.signature is None
        assert restored.difficulty is None
        assert restored.level is None

    def test_nan_is_truthy_sanity_check(self):
        """Documents why a plain truthiness guard was insufficient."""
        assert bool(float("nan")) is True

    def test_float_level_is_coerced_to_int(self):
        """Parquet widens ints to float when the column has any missing value."""
        row = math_example().to_dict()
        row["level"] = 3.0
        assert Example.from_dict(row).level == 3


class TestValidation:
    def test_math_without_answer_raises(self):
        with pytest.raises(ValueError, match="needs an answer"):
            Example(task_id="x", task_type="math", source="s", question="q")

    def test_code_without_test_kind_raises(self):
        with pytest.raises(ValueError, match="needs a test_kind"):
            Example(task_id="x", task_type="code", source="s", question="q")

    def test_bad_task_type_raises(self):
        with pytest.raises(ValueError, match="bad task_type"):
            Example(task_id="x", task_type="poetry", source="s", question="q")


class TestPrompt:
    def test_math_prompt_is_the_question(self):
        assert math_example().prompt() == "What is 2+2?"

    def test_code_prompt_appends_signature(self):
        prompt = code_example().prompt()
        assert "def add(a, b):" in prompt
        assert "Implement exactly this function" in prompt

    def test_code_prompt_never_contains_tests(self):
        """Signature-only prompting: the grading key must not leak."""
        prompt = code_example().prompt()
        assert "assert" not in prompt
        assert "== 3" not in prompt

    def test_humaneval_style_prompt_has_no_extra_signature_block(self):
        example = Example(
            task_id="HumanEval/0", task_type="code", source="humaneval",
            question="def f(x):\n    '''doc'''", test_kind="check",
            test_payload="def check(c): pass", entry_point="f",
        )
        assert "Implement exactly this function" not in example.prompt()
