"""Multi-turn tool-use rollout.

The critical output of this module is `completion_mask`: 1 for tokens the model
generated, 0 for tokens the sandbox produced. Tool output must be excluded from
the policy-gradient loss -- it is an observation, not an action. Training on it
teaches the model to predict sandbox output, which is silent and corrupts the run.
See tests/test_loss_mask.py.

Correctness argument for the mask: we never re-tokenize the accumulated text.
Each turn appends token ids directly -- generated ids with mask 1, tool-result ids
with mask 0 -- and the next turn generates from those ids. The sequence the model
sees is byte-identical to the sequence we train on, so there is no delta-vs-full
tokenization mismatch to reconcile.

Rollouts are stepped as a batch rather than one at a time: all active sequences
generate together, then all their tool calls execute concurrently. With ~256
rollouts and 3 turns this is the difference between a usable step time and an
unusable one.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import threading
from typing import Any, Protocol

from rltool.sandbox.client import SandboxClient
from rltool.tools.protocol import ToolProtocol


@dataclasses.dataclass
class Rollout:
    prompt_ids: list[int]
    completion_ids: list[int]
    completion_mask: list[int]
    text: str
    num_tool_calls: int
    finish_reason: str
    tool_errors: int = 0
    num_repairs: int = 0
    # Sampling logprob per completion token, as reported by the generation
    # backend. Required by trainers that apply an importance-sampling correction
    # between the rollout engine and the training backend: if these are wrong the
    # correction silently scales the gradient by a garbage ratio, which shows up
    # only as an importance_sampling_ratio far from 1.0.
    completion_logprobs: list[float] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.completion_ids) != len(self.completion_mask):
            raise ValueError(
                f"mask length {len(self.completion_mask)} != "
                f"completion length {len(self.completion_ids)}"
            )
        if self.completion_logprobs and len(self.completion_logprobs) != len(
            self.completion_ids
        ):
            raise ValueError(
                f"logprob length {len(self.completion_logprobs)} != "
                f"completion length {len(self.completion_ids)}"
            )


@dataclasses.dataclass
class GenOutput:
    token_ids: list[int]
    text: str
    finish_reason: str
    logprobs: list[float] = dataclasses.field(default_factory=list)


class GenerationBackend(Protocol):
    """Minimal surface the loop needs. vLLM and test doubles both satisfy it."""

    def generate(
        self,
        prompt_token_ids: list[list[int]],
        stop: list[str],
        max_tokens: int,
        temperature: float,
        seed: int | None = ...,
    ) -> list[GenOutput]: ...


class _LoopRunner:
    """Runs coroutines on a dedicated background event loop.

    The trainer calls into this synchronously, but the sandbox client is async and
    we want one persistent connection pool across the whole run rather than tearing
    an event loop down every turn.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()


    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)


_RUNNER: _LoopRunner | None = None


def _runner() -> _LoopRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = _LoopRunner()
    return _RUNNER


def shutdown_runner() -> None:
    """Stop the background loop. Safe to call when it was never started."""
    global _RUNNER
    if _RUNNER is not None:
        _RUNNER.close()
        _RUNNER = None


class ToolRolloutEngine:
    def __init__(
        self,
        backend: GenerationBackend,
        tokenizer: Any,
        protocol: ToolProtocol,
        sandbox: SandboxClient,
        max_tool_calls: int = 3,
        max_completion_tokens: int = 2048,
        max_tokens_per_turn: int = 1024,
        tool_timeout_s: float = 5.0,
        max_repair_turns: int = 0,
    ) -> None:
        # Repair turns are separate from tool calls. After the model emits a
        # <solution>, the PUBLIC test subset runs and its result is appended as
        # <test_result>, giving the model a chance to revise. The graded tests
        # never run here -- assertion text names inputs and expected values, so
        # feeding back the graded set would be handing over the answer key.
        self.max_repair_turns = max_repair_turns
        self.backend = backend
        self.tokenizer = tokenizer
        self.protocol = protocol
        self.sandbox = sandbox
        self.max_tool_calls = max_tool_calls
        self.max_completion_tokens = max_completion_tokens
        self.max_tokens_per_turn = max_tokens_per_turn
        self.tool_timeout_s = tool_timeout_s

    def build_prompt_ids(self, task_type: str, user_content: str) -> list[int]:
        from rltool.tools.chat import apply_chat_template_ids

        return apply_chat_template_ids(
            self.tokenizer,
            [{"role": "system", "content": self.protocol.system_prompt(task_type)}]
            + self.protocol.few_shot_messages(task_type)
            + [{"role": "user", "content": user_content}],
        )

    def generate(
        self,
        prompt_ids_batch: list[list[int]],
        temperature: float = 1.0,
        seed: int | None = None,
        preambles: list[str] | None = None,
        code_tasks: list | None = None,
    ) -> list[Rollout]:
        """`preambles[i]` is prepended to every block rollout i executes.

        Carries the import lines the task supplied but the model dropped when it
        copied a signature into its tool call. Per-rollout rather than global
        because it is derived from each problem's own prompt.
        """
        tasks = code_tasks or [None] * len(prompt_ids_batch)
        pre = preambles or [""] * len(prompt_ids_batch)
        if len(pre) != len(prompt_ids_batch):
            raise ValueError(
                f"preambles length {len(pre)} != batch size {len(prompt_ids_batch)}"
            )
        n = len(prompt_ids_batch)
        # Per-call phase timings, read by the training adapter and logged
        # alongside step_time. TRL reports only step_time, so without this the
        # split between generation, sandbox and backward is invisible -- and every
        # speedup decision is a guess about which one dominates.
        self.timings = {"generate_s": 0.0, "sandbox_s": 0.0,
                        "repair_s": 0.0, "turns": 0}
        _t0_total = time.perf_counter()
        rollouts = [
            Rollout(
                prompt_ids=list(prompt_ids_batch[i]),
                completion_ids=[],
                completion_mask=[],
                text="",
                num_tool_calls=0,
                finish_reason="length",
            )
            for i in range(n)
        ]
        active = list(range(n))

        for _turn in range(self.max_tool_calls + self.max_repair_turns + 1):
            if not active:
                break

            budgets = {
                i: self.max_completion_tokens - len(rollouts[i].completion_ids)
                for i in active
            }
            active = [i for i in active if budgets[i] > 0]
            if not active:
                break

            inputs = [
                rollouts[i].prompt_ids + rollouts[i].completion_ids for i in active
            ]
            max_new = min(self.max_tokens_per_turn, max(budgets[i] for i in active))
            _t0 = time.perf_counter()
            outputs = self.backend.generate(
                prompt_token_ids=inputs,
                stop=self.protocol.stop_sequences(),
                max_tokens=max_new,
                temperature=temperature,
                seed=seed,
            )
            self.timings["generate_s"] += time.perf_counter() - _t0
            self.timings["turns"] += 1

            still_active: list[int] = []
            pending: list[tuple[int, str]] = []
            repairs: list[tuple[int, str]] = []

            for idx, output in zip(active, outputs):
                rollout = rollouts[idx]
                # Model-generated tokens: these are the actions we train on.
                rollout.completion_ids.extend(output.token_ids)
                rollout.completion_mask.extend([1] * len(output.token_ids))
                rollout.completion_logprobs.extend(
                    output.logprobs
                    if len(output.logprobs) == len(output.token_ids)
                    else [0.0] * len(output.token_ids)
                )
                rollout.text += output.text

                if rollout.num_tool_calls >= self.max_tool_calls:
                    rollout.finish_reason = "max_tool_calls"
                    continue

                code = self.protocol.parse_tool_call(output.text)
                if code is not None:
                    pending.append((idx, code))
                    continue

                # No tool call. If this is a coding problem with repair budget
                # left and the model has committed a solution, run the public
                # tests and give it the result to revise against.
                task = tasks[idx]
                if task is not None and rollout.num_repairs < self.max_repair_turns:
                    solution = self.protocol.extract_answer(rollout.text, "code")
                    if solution:
                        repairs.append((idx, solution))
                        continue
                rollout.finish_reason = output.finish_reason or "stop"

            if pending:
                _t0 = time.perf_counter()
                results = _runner().run(
                    self.sandbox.execute_many(
                        [pre[idx] + code for idx, code in pending],
                        timeout_s=self.tool_timeout_s,
                    )
                )
                self.timings["sandbox_s"] += time.perf_counter() - _t0
                for (idx, _code), result in zip(pending, results):
                    rollout = rollouts[idx]
                    rendered = self.protocol.render_result(result.summary())
                    # Tool output: masked to 0 so it never enters the loss.
                    result_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
                    rollout.completion_ids.extend(result_ids)
                    rollout.completion_mask.extend([0] * len(result_ids))
                    # Tool tokens were not sampled by the policy, so they have no
                    # sampling logprob. Masked out of the loss, so the value is
                    # never used -- but the array must stay aligned.
                    rollout.completion_logprobs.extend([0.0] * len(result_ids))
                    rollout.text += rendered
                    rollout.num_tool_calls += 1
                    if not result.ok:
                        rollout.tool_errors += 1
                    still_active.append(idx)

            if repairs:
                from rltool.rewards.code_reward import run_public_tests

                async def _public_all(items):
                    import asyncio

                    return await asyncio.gather(*(
                        run_public_tests(self.sandbox, tasks[i], sol) for i, sol in items
                    ))

                _t0 = time.perf_counter()
                verdicts = _runner().run(_public_all(repairs))
                self.timings["repair_s"] += time.perf_counter() - _t0
                for (idx, _sol), verdict in zip(repairs, verdicts):
                    rollout = rollouts[idx]
                    if verdict.status == "no_public_tests":
                        rollout.finish_reason = "stop"
                        continue
                    # Stop on success. Previously a PASS fell through to the same
                    # render-and-continue path as a failure, so the loop solicited
                    # a revision from solutions that needed none -- and the model
                    # complied by damaging them. Measured on ck50 few-shot repair,
                    # HumanEval: of 7 rollouts that genuinely revised, 5 had
                    # already passed the public test, 4 turned a correct solution
                    # into a wrong one, and 0 improved. One emitted a literally
                    # empty <solution> after being told "1/1 public tests passed".
                    #
                    # Passing the public subset is not proof of correctness -- the
                    # held-out tests still decide the reward -- but asking for a
                    # rewrite has negative measured value, so the model is left
                    # with the answer it already committed to.
                    if verdict.all_passed:
                        rollout.finish_reason = "stop"
                        continue
                    rendered = self.protocol.render_test_result(
                        verdict.passed, verdict.total, verdict.detail
                    )
                    ids = self.tokenizer.encode(rendered, add_special_tokens=False)
                    rollout.completion_ids.extend(ids)
                    # Environment output, exactly like <result>: masked out of the
                    # loss and given a placeholder logprob.
                    rollout.completion_mask.extend([0] * len(ids))
                    rollout.completion_logprobs.extend([0.0] * len(ids))
                    rollout.text += rendered
                    rollout.num_repairs += 1
                    still_active.append(idx)

            active = still_active

        self.timings["rollout_s"] = time.perf_counter() - _t0_total

        for rollout in rollouts:
            if len(rollout.completion_ids) >= self.max_completion_tokens:
                rollout.finish_reason = "length"
        return rollouts


class VLLMBackend:
    """Adapter over vLLM's offline LLM API."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def generate(
        self,
        prompt_token_ids: list[list[int]],
        stop: list[str],
        max_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> list[GenOutput]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            stop=stop,
            # The stop string is model-generated and must be trained on, so it has
            # to stay in the output. Dropping it also breaks tool-call parsing.
            include_stop_str_in_output=True,
            seed=seed,
        )
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in prompt_token_ids],
            params,
            use_tqdm=False,
        )
        results: list[GenOutput] = []
        for output in outputs:
            completion = output.outputs[0]
            results.append(
                GenOutput(
                    token_ids=list(completion.token_ids),
                    text=completion.text,
                    finish_reason=completion.finish_reason or "stop",
                )
            )
        return results
