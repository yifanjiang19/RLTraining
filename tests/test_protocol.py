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

    def test_every_prompt_requests_the_same_wrapper(self):
        r"""Parametrised over EVERY prompt-producing path, not just one.

        The earlier version checked `get_protocol("fenced")` alone and missed that
        no_tool_system_prompt(), answer_reminder() and the reason-first rules still
        requested a different wrapper. The control arm asking for one wrapper while
        the treatment arms ask for another confounds every tool-vs-no-tool
        comparison, and the extractor's multi-wrapper tolerance would hide it
        rather than failing loudly. See LEARNING.md L33.
        """
        from rltool.tools.protocol import answer_reminder, no_tool_system_prompt

        prompts = {}
        for task_type in ("math", "code"):
            prompts[f"no_tool/{task_type}"] = no_tool_system_prompt(task_type)
            prompts[f"reminder/{task_type}"] = answer_reminder(task_type)
            for name in ("fenced", "json"):
                for rf in (False, True):
                    prompts[f"{name}/{task_type}/rf={rf}"] = get_protocol(
                        name, reason_first=rf
                    ).system_prompt(task_type)

        math_prompts = {k: v for k, v in prompts.items() if "code" not in k}
        assert all(r"\boxed" in v for v in math_prompts.values()), (
            "every math prompt must request \\boxed{}: "
            f"{[k for k, v in math_prompts.items() if chr(92) + 'boxed' not in v]}"
        )
        offenders = [k for k, v in prompts.items() if "<answer>" in v]
        assert not offenders, f"these prompts still request <answer>: {offenders}"

    def test_math_demonstrations_use_boxed(self):
        for rf in (False, True):
            demos = get_protocol("fenced", reason_first=rf).few_shot_messages("math")
            joined = " ".join(m["content"] for m in demos)
            assert r"\boxed" in joined
            assert "<answer>" not in joined

    def test_extraction_accepts_every_wrapper_and_falls_back(self):
        r"""Strict accepts \boxed and <answer>; lenient adds prose salvage.

        <answer> is accepted although no prompt requests it: it costs nothing --
        neither wrapper appears by accident -- and keeps rollout dumps recorded
        under the <answer> prompt gradeable without regenerating them.
        """
        from rltool.tools.protocol import extract_final_answer as extract

        assert extract(r"so \boxed{6+9i}") == "6+9i"
        assert extract("so <answer>6+9i</answer>") == "6+9i"

        # prose answers are lenient-only
        for text, expected in [
            ("The answer is $6 + 9i$.", "6 + 9i"),
            ("so the answer is p - q", "p - q"),
            ("She makes $18 every day.", "18"),
            ("The answer is 3 bolts.", "3"),
        ]:
            assert extract(text) is None, f"strict must reject prose: {text!r}"
            assert extract(text, lenient=True) == expected

    def test_lenient_code_falls_back_to_executed_block(self):
        from rltool.tools.protocol import extract_code_block

        text = ("<python>\ndef f(x):\n    return x + 1\nprint(f(1))\n</python>\n"
                "<result>\n2\n</result>\nCorrect on both cases.")
        assert extract_code_block(text) is None
        assert "def f(x):" in extract_code_block(text, lenient=True)

    def test_code_prompt_mentions_solution_tags(self):
        assert "<solution>" in get_protocol("fenced").system_prompt("code")

    def test_code_prompt_does_not_leak_tests(self):
        """Signature-only prompting: the grading key must never be described."""
        prompt = get_protocol("fenced").system_prompt("code")
        assert "no access to the grading tests" in prompt
