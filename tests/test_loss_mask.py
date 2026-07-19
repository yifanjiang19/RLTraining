"""Verify the multi-turn rollout mask.

This guards the failure mode described in PLAN.md section 9 risk #1: if sandbox
output is left unmasked, the policy gradient trains the model to predict tool
results. Nothing crashes, curves look plausible, and the run is quietly wrong.

The assertions decode the two mask partitions and check them by content, rather
than checking lengths or offsets, so they fail loudly if the loop ever appends
tokens to the wrong bucket.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.tools.loop import GenOutput, Rollout, ToolRolloutEngine  # noqa: E402
from rltool.tools.protocol import FencedProtocol  # noqa: E402


class ByteTokenizer:
    """Deterministic byte-level tokenizer: one token per character.

    Keeps mask assertions exact and readable, and removes any dependence on model
    files for the property under test.
    """

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        text = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<|assistant|>"
        return self.encode(text) if tokenize else text


class ScriptedBackend:
    """Replays a fixed list of generations per turn."""

    def __init__(self, turns: list[list[str]]):
        self.turns = turns
        self.calls = 0

    def generate(self, prompt_token_ids, stop, max_tokens, temperature, seed=None):
        texts = self.turns[self.calls]
        self.calls += 1
        assert len(texts) == len(prompt_token_ids), "backend/loop batch size mismatch"
        return [
            GenOutput(token_ids=[ord(c) for c in t], text=t, finish_reason="stop")
            for t in texts
        ]


class FakeSandbox:
    """Returns a distinctive marker so leakage into the loss is unmistakable."""

    def __init__(self, outputs: list[str]):
        self.outputs = outputs
        self.index = 0

    async def execute_many(self, codes, **kwargs):
        results = []
        for _ in codes:
            text = self.outputs[min(self.index, len(self.outputs) - 1)]
            self.index += 1
            results.append(_FakeResult(text))
        return results


class _FakeResult:
    def __init__(self, text):
        self.text = text
        self.ok = True

    def summary(self, limit=1500):
        return self.text


SANDBOX_MARKER = "SANDBOX_OUTPUT_MUST_NOT_BE_TRAINED_ON"


def build_engine(turns, sandbox_outputs, max_tool_calls=3):
    return ToolRolloutEngine(
        backend=ScriptedBackend(turns),
        tokenizer=ByteTokenizer(),
        protocol=FencedProtocol(max_calls=max_tool_calls),
        sandbox=FakeSandbox(sandbox_outputs),
        max_tool_calls=max_tool_calls,
        max_completion_tokens=100000,
        max_tokens_per_turn=1000,
    )


def split_by_mask(rollout: Rollout, tokenizer: ByteTokenizer) -> tuple[str, str]:
    trained = tokenizer.decode(
        [t for t, m in zip(rollout.completion_ids, rollout.completion_mask) if m == 1]
    )
    masked = tokenizer.decode(
        [t for t, m in zip(rollout.completion_ids, rollout.completion_mask) if m == 0]
    )
    return trained, masked


# --------------------------------------------------------------------------


def test_mask_and_ids_have_equal_length():
    engine = build_engine(
        turns=[["<python>\nprint(1)\n</python>"], ["The answer is \\boxed{1}."]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollouts = engine.generate([[1, 2, 3]])
    assert len(rollouts[0].completion_ids) == len(rollouts[0].completion_mask)


def test_rollout_rejects_mismatched_mask():
    with pytest.raises(ValueError, match="mask length"):
        Rollout([1], [1, 2], [1], "", 0, "stop")


def test_sandbox_output_is_never_in_trained_tokens():
    """The core assertion of this file."""
    engine = build_engine(
        turns=[["<python>\nprint(1)\n</python>"], ["So it is \\boxed{1}."]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollouts = engine.generate([[1, 2, 3]])
    trained, masked = split_by_mask(rollouts[0], ByteTokenizer())

    assert SANDBOX_MARKER not in trained, "tool output leaked into the loss"
    assert SANDBOX_MARKER in masked, "tool output was not captured by the mask"


def test_model_text_is_fully_trained_on():
    engine = build_engine(
        turns=[["<python>\nprint(1)\n</python>"], ["So it is \\boxed{1}."]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollouts = engine.generate([[1, 2, 3]])
    trained, _ = split_by_mask(rollouts[0], ByteTokenizer())

    assert "<python>" in trained, "the tool call itself is an action and must be trained on"
    assert "print(1)" in trained
    assert "</python>" in trained, "stop sequence is model-generated"
    assert "\\boxed{1}" in trained


def test_masked_span_is_exactly_the_rendered_results():
    engine = build_engine(
        turns=[["<python>\nprint(1)\n</python>"], ["done \\boxed{1}"]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollouts = engine.generate([[1, 2, 3]])
    _, masked = split_by_mask(rollouts[0], ByteTokenizer())
    expected = FencedProtocol().render_result(SANDBOX_MARKER)
    assert masked == expected


def test_multiple_tool_calls_all_masked():
    engine = build_engine(
        turns=[
            ["<python>\nprint(1)\n</python>"],
            ["<python>\nprint(2)\n</python>"],
            ["<python>\nprint(3)\n</python>"],
            ["final \\boxed{6}"],
        ],
        sandbox_outputs=[f"{SANDBOX_MARKER}_{i}" for i in range(3)],
    )
    rollouts = engine.generate([[1, 2, 3]])
    trained, masked = split_by_mask(rollouts[0], ByteTokenizer())

    assert rollouts[0].num_tool_calls == 3
    for i in range(3):
        assert f"{SANDBOX_MARKER}_{i}" not in trained
        assert f"{SANDBOX_MARKER}_{i}" in masked


def test_max_tool_calls_is_enforced():
    engine = build_engine(
        turns=[["<python>\nprint(1)\n</python>"]] * 3 + [["<python>\nprint(4)\n</python>"]],
        sandbox_outputs=[SANDBOX_MARKER] * 4,
        max_tool_calls=2,
    )
    rollouts = engine.generate([[1, 2, 3]])
    assert rollouts[0].num_tool_calls == 2
    assert rollouts[0].finish_reason == "max_tool_calls"


def test_rollout_without_tool_call_terminates_immediately():
    engine = build_engine(turns=[["Just \\boxed{7}, no tool needed."]], sandbox_outputs=[])
    rollouts = engine.generate([[1, 2, 3]])
    assert rollouts[0].num_tool_calls == 0
    assert all(m == 1 for m in rollouts[0].completion_mask)


def test_batch_rollouts_stay_independent():
    """Sequences that finish at different turns must not corrupt each other."""
    engine = build_engine(
        turns=[
            ["<python>\nprint(1)\n</python>", "no tool \\boxed{2}"],
            ["after tool \\boxed{1}"],
        ],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollouts = engine.generate([[1, 2, 3], [4, 5, 6]])

    assert rollouts[0].num_tool_calls == 1
    assert rollouts[1].num_tool_calls == 0

    trained_a, masked_a = split_by_mask(rollouts[0], ByteTokenizer())
    trained_b, masked_b = split_by_mask(rollouts[1], ByteTokenizer())

    assert SANDBOX_MARKER in masked_a
    assert SANDBOX_MARKER not in trained_a
    assert masked_b == "", "sequence with no tool call should have nothing masked"
    assert "\\boxed{2}" in trained_b


def test_token_budget_is_respected():
    engine = ToolRolloutEngine(
        backend=ScriptedBackend([["x" * 500], ["y" * 500]]),
        tokenizer=ByteTokenizer(),
        protocol=FencedProtocol(),
        sandbox=FakeSandbox([]),
        max_completion_tokens=300,
    )
    rollouts = engine.generate([[1, 2, 3]])
    assert len(rollouts[0].completion_ids) <= 500
    assert rollouts[0].finish_reason == "length"


# --------------------------------------------------------------------------
# Sampling logprobs. These must survive the multi-turn loop: a trainer applying
# an importance-sampling correction between the rollout engine and the training
# backend uses them, and if they are wrong the correction silently scales the
# gradient. The failure is invisible in the loss curve -- it shows up only as an
# importance_sampling_ratio far from 1.0.
# --------------------------------------------------------------------------


class ScriptedBackendWithLogprobs(ScriptedBackend):
    """Emits a distinctive logprob per token so propagation is checkable."""

    def generate(self, prompt_token_ids, stop, max_tokens, temperature, seed=None):
        outputs = super().generate(prompt_token_ids, stop, max_tokens, temperature, seed)
        for out in outputs:
            out.logprobs = [-0.5] * len(out.token_ids)
        return outputs


def build_engine_with_logprobs(turns, sandbox_outputs, max_tool_calls=3):
    engine = build_engine(turns, sandbox_outputs, max_tool_calls)
    engine.backend = ScriptedBackendWithLogprobs(turns)
    return engine


def test_logprobs_are_propagated_from_backend():
    engine = build_engine_with_logprobs(
        turns=[["<python>\nprint(1)\n</python>"], ["done \\boxed{1}"]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollout = engine.generate([[1, 2, 3]])[0]
    assert rollout.completion_logprobs, "logprobs were dropped entirely"
    assert any(v == -0.5 for v in rollout.completion_logprobs), (
        "backend logprobs never reached the Rollout -- all-zero means "
        "'probability 1.0 for every token', which corrupts the correction"
    )


def test_logprobs_align_with_completion_ids():
    engine = build_engine_with_logprobs(
        turns=[["<python>\nprint(1)\n</python>"], ["done \\boxed{1}"]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollout = engine.generate([[1, 2, 3]])[0]
    assert len(rollout.completion_logprobs) == len(rollout.completion_ids)


def test_generated_tokens_carry_real_logprobs_tool_tokens_do_not():
    engine = build_engine_with_logprobs(
        turns=[["<python>\nprint(1)\n</python>"], ["done \\boxed{1}"]],
        sandbox_outputs=[SANDBOX_MARKER],
    )
    rollout = engine.generate([[1, 2, 3]])[0]
    generated = [lp for lp, m in zip(rollout.completion_logprobs, rollout.completion_mask) if m == 1]
    tool = [lp for lp, m in zip(rollout.completion_logprobs, rollout.completion_mask) if m == 0]
    assert all(lp == -0.5 for lp in generated)
    assert all(lp == 0.0 for lp in tool), "tool tokens have no sampling logprob"


def test_rollout_rejects_misaligned_logprobs():
    with pytest.raises(ValueError, match="logprob length"):
        Rollout([1], [1, 2], [1, 1], "", 0, "stop", completion_logprobs=[0.1])


# --------------------------------------------------------------------------
# Repair turns. Public-test feedback is environment output, exactly like tool
# output, and must be masked out of the loss for the same reason: it is an
# observation, not an action the policy took.
# --------------------------------------------------------------------------

TEST_MARKER = "PUBLIC_TEST_FEEDBACK_MUST_NOT_BE_TRAINED_ON"


class FakePublicTests:
    """Stands in for run_public_tests, returning a distinctive failure."""

    def __init__(self, passed=0, total=1):
        self.passed, self.total = passed, total

    async def __call__(self, sandbox, task, code, timeout_s=15.0):
        from rltool.rewards.code_reward import CodeVerdict

        return CodeVerdict(self.passed, self.total, "ok", TEST_MARKER)


def test_repair_feedback_is_masked_out_of_the_loss(monkeypatch):
    from rltool.rewards import code_reward
    from rltool.tools.protocol import FencedProtocol

    monkeypatch.setattr(code_reward, "run_public_tests", FakePublicTests())

    engine = ToolRolloutEngine(
        backend=ScriptedBackend([
            ["<solution>\ndef f(x):\n    return 0\n</solution>"],
            ["<solution>\ndef f(x):\n    return x\n</solution>"],
        ]),
        tokenizer=ByteTokenizer(),
        protocol=FencedProtocol(),
        sandbox=FakeSandbox([]),
        max_tool_calls=3,
        max_completion_tokens=100000,
        max_repair_turns=1,
    )
    task = code_reward.CodeTask("t", "p", "asserts", ["assert f(1)==1", "assert f(2)==2"])
    rollout = engine.generate([[1, 2, 3]], code_tasks=[task])[0]

    trained, masked = split_by_mask(rollout, ByteTokenizer())
    assert rollout.num_repairs == 1, "the repair turn did not fire"
    assert TEST_MARKER not in trained, "public-test feedback leaked into the loss"
    assert TEST_MARKER in masked, "feedback was not captured by the mask"
    assert "def f(x):" in trained, "the model's own revision must be trained on"
    assert len(rollout.completion_ids) == len(rollout.completion_mask)
    assert len(rollout.completion_logprobs) == len(rollout.completion_ids)


def test_repair_does_not_fire_without_budget(monkeypatch):
    from rltool.rewards import code_reward
    from rltool.tools.protocol import FencedProtocol

    monkeypatch.setattr(code_reward, "run_public_tests", FakePublicTests())
    engine = ToolRolloutEngine(
        backend=ScriptedBackend([["<solution>\ndef f(x):\n    return 0\n</solution>"]]),
        tokenizer=ByteTokenizer(),
        protocol=FencedProtocol(),
        sandbox=FakeSandbox([]),
        max_completion_tokens=100000,
        max_repair_turns=0,
    )
    task = code_reward.CodeTask("t", "p", "asserts", ["assert f(1)==1"])
    rollout = engine.generate([[1, 2, 3]], code_tasks=[task])[0]
    assert rollout.num_repairs == 0
    assert TEST_MARKER not in rollout.text


def test_math_rollouts_never_repair():
    """code_tasks=None for math, so the repair branch is unreachable there."""
    engine = build_engine(turns=[["done \\boxed{1}"]], sandbox_outputs=[], max_tool_calls=3)
    engine.max_repair_turns = 1
    rollout = engine.generate([[1, 2, 3]], code_tasks=[None])[0]
    assert rollout.num_repairs == 0
