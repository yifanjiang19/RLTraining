"""Tests for tool-call parsing and answer extraction."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.tools.protocol import (  # noqa: E402
    FencedProtocol,
    JSONProtocol,
    extract_boxed,
    extract_code_block,
    get_protocol,
)


class TestBoxedExtraction:
    def test_simple(self):
        assert extract_boxed(r"the answer is \boxed{42}") == "42"

    def test_nested_braces(self):
        assert extract_boxed(r"\boxed{\frac{2}{3}}") == r"\frac{2}{3}"

    def test_deeply_nested(self):
        assert extract_boxed(r"\boxed{\frac{\sqrt{2}}{2}}") == r"\frac{\sqrt{2}}{2}"

    def test_takes_last(self):
        assert extract_boxed(r"first \boxed{1} then \boxed{2}") == "2"

    def test_missing(self):
        assert extract_boxed("no answer here") is None

    def test_unbalanced_returns_none(self):
        assert extract_boxed(r"\boxed{42") is None


class TestCodeExtraction:
    def test_solution_tags(self):
        text = "<solution>\ndef f(x):\n    return x + 1\n</solution>"
        assert extract_code_block(text) == "def f(x):\n    return x + 1"

    def test_solution_tags_with_fence_inside(self):
        text = "<solution>\n```python\ndef f(x):\n    return x\n```\n</solution>"
        assert extract_code_block(text) == "def f(x):\n    return x"

    def test_bare_fence_fallback(self):
        text = "Here it is:\n```python\ndef g():\n    pass\n```"
        assert extract_code_block(text) == "def g():\n    pass"

    def test_takes_last_fence(self):
        text = "```python\nold()\n```\nbetter:\n```python\nnew()\n```"
        assert extract_code_block(text) == "new()"

    def test_missing(self):
        assert extract_code_block("just prose") is None


class TestFencedProtocol:
    def setup_method(self):
        self.protocol = FencedProtocol()

    def test_parses_call(self):
        text = "Let me compute.\n<python>\nprint(2+2)\n</python>"
        assert self.protocol.parse_tool_call(text) == "print(2+2)"

    def test_parses_unclosed_call(self):
        """Generation stopped at the stop sequence, or the model omitted the tag."""
        text = "<python>\nprint(2+2)"
        assert self.protocol.parse_tool_call(text) == "print(2+2)"

    def test_multiline_code_with_quotes_survives(self):
        """The exact case JSON escaping mangles."""
        code = 'x = "it\'s"\nprint(f"{x}\\n")\nif x:\n    print(\'ok\')'
        text = f"<python>\n{code}\n</python>"
        assert self.protocol.parse_tool_call(text) == code

    def test_no_call(self):
        assert self.protocol.parse_tool_call("The answer is 4.") is None

    def test_empty_call_is_not_a_call(self):
        assert self.protocol.parse_tool_call("<python>\n\n</python>") is None

    def test_render_result_truncates(self):
        rendered = self.protocol.render_result("A" * 5000)
        assert len(rendered) < 2000
        assert "truncated" in rendered

    def test_stop_sequence(self):
        assert self.protocol.stop_sequences() == ["</python>"]


class TestJSONProtocol:
    def setup_method(self):
        self.protocol = JSONProtocol()

    def test_parses_call(self):
        text = '<tool_call>\n{"name": "python", "arguments": {"code": "print(1)"}}\n</tool_call>'
        assert self.protocol.parse_tool_call(text) == "print(1)"

    def test_escaped_newlines_work(self):
        text = '<tool_call>\n{"name":"python","arguments":{"code":"a=1\\nprint(a)"}}\n</tool_call>'
        assert self.protocol.parse_tool_call(text) == "a=1\nprint(a)"

    def test_raw_newline_in_string_fails_to_parse(self):
        """The characteristic small-model failure the preflight is measuring."""
        text = '<tool_call>\n{"name":"python","arguments":{"code":"a=1\nprint(a)"}}\n</tool_call>'
        assert self.protocol.parse_tool_call(text) is None

    def test_malformed_json_returns_none(self):
        assert self.protocol.parse_tool_call("<tool_call>\n{not json}\n</tool_call>") is None

    def test_no_call(self):
        assert self.protocol.parse_tool_call("The answer is 4.") is None


class TestRegistry:
    def test_get_known(self):
        assert isinstance(get_protocol("fenced"), FencedProtocol)
        assert isinstance(get_protocol("json"), JSONProtocol)

    def test_get_unknown_raises(self):
        with pytest.raises(ValueError, match="unknown protocol"):
            get_protocol("nope")

    @pytest.mark.parametrize("name", ["fenced", "json"])
    @pytest.mark.parametrize("task_type", ["math", "code"])
    def test_system_prompts_are_nonempty(self, name, task_type):
        prompt = get_protocol(name).system_prompt(task_type)
        assert len(prompt) > 200
        assert "{max_calls}" not in prompt, "format placeholder left unsubstituted"

    def test_math_prompt_mentions_boxed(self):
        assert r"\boxed" in get_protocol("fenced").system_prompt("math")

    def test_code_prompt_mentions_solution_tags(self):
        assert "<solution>" in get_protocol("fenced").system_prompt("code")

    def test_code_prompt_does_not_leak_tests(self):
        """Signature-only prompting: the grading key must never be described."""
        prompt = get_protocol("fenced").system_prompt("code")
        assert "no access to the grading tests" in prompt
