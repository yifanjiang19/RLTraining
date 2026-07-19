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

    def test_executed_block_counts_at_both_strictness_levels(self):
        r"""Changed deliberately: strict used to reject a <python>-only rollout.

        A rollout whose <python> block defines a function that passes the tests
        solved the problem; withholding credit for a missing tag measures
        compliance, not capability. Measured on run 20260719_122003Z: 18.1% of
        code rollouts had no <solution>, and 45% of those contained passing code.

        It also aligns eval with the training reward, which credits the same
        fallback at CODE_FALLBACK_CREDIT = 1.0 -- the two disagreeing about what
        counts as an answer is the train/eval drift PLAN.md risk #3 warns about.
        """
        from rltool.tools.protocol import extract_code_block

        text = ("<python>\ndef f(x):\n    return x + 1\nprint(f(1))\n</python>\n"
                "<result>\n2\n</result>\nCorrect on both cases.")
        assert "def f(x):" in extract_code_block(text)
        assert extract_code_block(text) == extract_code_block(text, lenient=True)

    def test_code_prompt_mentions_solution_tags(self):
        assert "<solution>" in get_protocol("fenced").system_prompt("code")

    def test_code_prompt_does_not_leak_tests(self):
        """Signature-only prompting: the grading key must never be described."""
        prompt = get_protocol("fenced").system_prompt("code")
        assert "no access to the grading tests" in prompt


class TestExtractionTakesTheLastAnswer:
    r"""Every branch of every cascade must take the LAST match.

    The <solution> branch used re.search (FIRST match) while the fenced-block
    fallback beside it used blocks[-1]. Harmless until the repair loop introduced
    a second <solution> per rollout -- then the model's revision was discarded and
    the pre-repair version graded, which is precisely what repair exists to
    prevent. Measured on the ck50 repair dumps: 265 MBPP rollouts emitted two
    solutions, 16 of them different.

    Parametrised over every wrapper, not just the one that broke: LEARNING.md L33
    is that a fix applied to one site leaves its siblings wrong.
    """

    def test_solution_tags_take_the_last(self):
        text = "<solution>\nold()\n</solution>\n<solution>\nnew()\n</solution>"
        assert extract_code_block(text) == "new()"

    def test_repair_shaped_rollout_grades_the_revision(self):
        """The exact sequence tools/loop.py produces on a repair turn."""
        text = (
            "<python>\ndef f(): return 1\n</python>\n"
            "<result>\n[no output]\n</result>\n"
            "<solution>\ndef f(): return 1\n</solution>\n"
            "<test_result>\n0/1 public tests passed.\nAssertionError:\n</test_result>\n"
            "<solution>\ndef f(): return 2\n</solution>"
        )
        assert extract_code_block(text) == "def f(): return 2"

    def test_solution_wins_over_a_later_bare_fence(self):
        """Priority is unchanged: a <solution> outranks a fence anywhere."""
        text = "<solution>\nchosen()\n</solution>\n```python\nnot_chosen()\n```"
        assert extract_code_block(text) == "chosen()"

    def test_every_extractor_agrees_on_taking_the_last(self):
        from rltool.tools.protocol import (
            extract_answer_tag,
            extract_boxed,
            extract_final_answer,
        )

        assert extract_boxed(r"\boxed{1} then \boxed{2}") == "2"
        assert extract_answer_tag("<answer>1</answer><answer>2</answer>") == "2"
        assert extract_final_answer(r"\boxed{1} then \boxed{2}") == "2"
        assert extract_code_block("```python\na()\n```\n```python\nb()\n```") == "b()"
        assert (extract_code_block("<solution>\na()\n</solution>"
                                   "<solution>\nb()\n</solution>") == "b()")


class TestRepairFeedbackNamesTheFormat:
    """The feedback message must name <solution>, not only the system prompt.

    This message is what the model reads at the moment it decides what to emit;
    the system prompt's instruction sits hundreds of tokens back. The observed
    failures are format failures: HumanEval/83 emitted an empty
    <solution></solution>, and 230/496 base-model MBPP repairs replied with a
    bare fence-closer.
    """

    def setup_method(self):
        self.protocol = FencedProtocol()

    def test_failure_feedback_names_the_solution_tags(self):
        rendered = self.protocol.render_test_result(0, 1, "AssertionError: boom")
        assert "<solution></solution>" in rendered
        assert "AssertionError: boom" in rendered

    def test_success_feedback_does_not_ask_for_a_rewrite(self):
        """A pass must not solicit a revision -- see loop.py stop-on-success."""
        rendered = self.protocol.render_test_result(1, 1, "")
        assert "1/1 public tests passed." in rendered
        assert "corrected" not in rendered
        assert "Fix the function" not in rendered

    def test_system_prompt_example_matches_what_is_actually_rendered(self):
        """The system prompt QUOTES this text; a divergence teaches the wrong shape.

        LEARNING.md L33: after a string edit, check the siblings. The quoted
        example is a second copy of the same string in a different file region.
        """
        from rltool.tools.protocol import get_protocol

        prompt = get_protocol("fenced", repair=True).system_prompt("code")
        instruction = self.protocol.render_test_result(0, 1, "").strip()
        # the actionable last line of real feedback must appear verbatim in the demo
        last_line = instruction.splitlines()[-2]
        assert last_line in prompt, (
            f"system prompt example diverged from rendered feedback: {last_line!r}"
        )


class TestAdaptiveToolPrompt:
    r"""Math-only gating prompt: use Python when the arithmetic warrants it.

    Motivated by measurement, not taste. Tool calls per GSM8K rollout fell
    monotonically across training -- base 0.99, ck40 0.82, ck50 0.67, ck60 0.51,
    ck70 0.35 -- while accuracy rose. RL found a gating policy on its own; this
    prompt states it up front.
    """

    def setup_method(self):
        from rltool.tools.protocol import get_protocol

        self.adaptive = get_protocol("fenced", adaptive=True)
        self.plain = get_protocol("fenced")

    def test_math_rules_change_but_code_rules_do_not(self):
        """Code always uses the tool: gating it would worsen the known failure
        where the model writes a function and never runs it."""
        assert self.adaptive.system_prompt("math") != self.plain.system_prompt("math")
        assert self.adaptive.system_prompt("code") == self.plain.system_prompt("code")

    def test_math_prompt_states_both_branches(self):
        prompt = self.adaptive.system_prompt("math")
        assert "in your head" in prompt, "no instruction to answer directly"
        assert "Call Python when" in prompt, "no instruction to use the tool"

    def test_demonstrations_show_both_behaviours(self):
        r"""The load-bearing part. LEARNING.md L4: prose rules lose to a strong
        prior; a worked trajectory competes with it. The standard math demos BOTH
        call the tool, which is why they teach unconditional use -- rules alone
        would not survive contact with them.
        """
        demos = self.adaptive.few_shot_messages("math")
        assistant = [m["content"] for m in demos if m["role"] == "assistant"]
        assert len(assistant) == 2
        with_tool = [c for c in assistant if "<python>" in c]
        without = [c for c in assistant if "<python>" not in c]
        assert len(with_tool) == 1, "no demo that calls the tool"
        assert len(without) == 1, "no demo that answers directly"

    def test_direct_demo_comes_first(self):
        """The direct example must overcome the model's habit; putting it second
        would let the tool-calling example set the pattern."""
        demos = self.adaptive.few_shot_messages("math")
        assistant = [m["content"] for m in demos if m["role"] == "assistant"]
        assert "<python>" not in assistant[0]
        assert "<python>" in assistant[1]

    def test_every_adaptive_demo_still_uses_the_boxed_wrapper(self):
        """LEARNING.md L33: a new prompt path is a new place for the wrapper to
        drift out of step with the extractor."""
        from rltool.tools.protocol import extract_final_answer

        for m in self.adaptive.few_shot_messages("math"):
            if m["role"] != "assistant":
                continue
            assert r"\boxed" in m["content"]
            assert extract_final_answer(m["content"]) is not None

    def test_code_demos_are_untouched(self):
        assert (self.adaptive.few_shot_messages("code")
                == self.plain.few_shot_messages("code"))

    def test_reason_first_takes_precedence(self):
        """The two prescribe conflicting first moves; one must win explicitly."""
        from rltool.tools.protocol import get_protocol

        both = get_protocol("fenced", adaptive=True, reason_first=True)
        rf = get_protocol("fenced", reason_first=True)
        assert both.system_prompt("math") == rf.system_prompt("math")


class TestPositionalCodeExtraction:
    """The LAST candidate by position wins, not the preferred tag type.

    A multi-turn rollout can end on either tag: the model commits a <solution>,
    the public test fails, and it returns to <python> to debug. Preferring
    <solution> unconditionally graded a version the model had already moved past.
    Measured on run 20260719_110301Z: 4 of 1315 rollouts had a <python> block
    after their last <solution>.
    """

    def test_later_solution_wins_over_earlier_python(self):
        text = ("<python>\ndef f(): return 1\n</python>\n"
                "<solution>\ndef f(): return 2\n</solution>")
        assert extract_code_block(text, lenient=True) == "def f(): return 2"

    def test_later_python_wins_over_earlier_solution_when_lenient(self):
        text = ("<solution>\ndef f(): return 1\n</solution>\n"
                "<python>\ndef f(): return 2\n</python>")
        assert extract_code_block(text, lenient=True) == "def f(): return 2"

    def test_python_and_solution_compete_by_position_at_both_levels(self):
        r"""<python> is a candidate in strict too, so position decides in both.

        The format contract is no longer enforced by withholding extraction. What
        remains as its guard: eval reports `answer rate`, and a policy that stops
        emitting <solution> shows up there. See CODE_FALLBACK_CREDIT in
        train/grpo.py for the same trade-off on the reward side.
        """
        both = ("<solution>\ndef f(): return 1\n</solution>\n"
                "<python>\ndef f(): return 2\n</python>")
        for lenient in (False, True):
            assert extract_code_block(both, lenient=lenient) == "def f(): return 2"
        assert extract_code_block("<python>\ndef f(): return 1\n</python>") is not None

    def test_python_without_a_def_is_not_a_candidate(self):
        """Tool calls are usually scratch. Grading `print(f(3))` instead of a real
        solution would turn a correct rollout into a failure."""
        text = ("<solution>\ndef f(): return 1\n</solution>\n"
                "<python>\nprint(f(3))\n</python>")
        assert extract_code_block(text, lenient=True) == "def f(): return 1"

    def test_empty_solution_is_skipped_at_either_strictness(self):
        text = "<solution>\ndef f(): return 1\n</solution>\n<solution></solution>"
        for lenient in (False, True):
            assert extract_code_block(text, lenient=lenient) == "def f(): return 1"

    def test_extraction_never_regresses_to_none(self):
        """The change must only ever ADD extractions. Measured over 2864 rollouts:
        20 differed, 12 of them cases where the old extractor found nothing."""
        text = "<python>\ndef f(): return 1\n</python>"
        assert extract_code_block(text, lenient=True) is not None
