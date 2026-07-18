"""The single evaluation path, shared by the base and trained models.

There is deliberately one implementation. PLAN.md risk #3 is train/eval format
drift: if the base and trained models are scored through even slightly different
prompt construction or answer extraction, the headline delta measures the harness
rather than the model. Both arms of the 2x2 (tool / no-tool) also route through
here for the same reason.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from rltool.data.schema import Example
from rltool.rewards.code_reward import grade_code_batch
from rltool.rewards.math_reward import grade_math
from rltool.sandbox.client import SandboxClient
from rltool.tools.chat import apply_chat_template_ids
from rltool.tools.loop import Rollout, ToolRolloutEngine, VLLMBackend
from rltool.tools.protocol import (
    ToolProtocol,
    answer_reminder,
    no_tool_system_prompt,
)


@dataclasses.dataclass
class EvalRecord:
    task_id: str
    source: str
    task_type: str
    correct: bool
    extracted: str | None
    num_tool_calls: int
    tool_errors: int
    completion_tokens: int
    finish_reason: str
    detail: str = ""


@dataclasses.dataclass
class EvalSummary:
    name: str
    use_tool: bool
    n: int
    correct: int
    records: list[EvalRecord]

    @property
    def accuracy(self) -> float:
        return self.correct / max(self.n, 1)

    @property
    def mean_tool_calls(self) -> float:
        return sum(r.num_tool_calls for r in self.records) / max(self.n, 1)

    @property
    def mean_completion_tokens(self) -> float:
        return sum(r.completion_tokens for r in self.records) / max(self.n, 1)

    @property
    def answer_rate(self) -> float:
        """Fraction producing *any* parseable answer.

        Separating this from accuracy matters: a drop here means a format or
        parsing regression, while a drop in accuracy alone means a reasoning
        regression. Conflating them hides which one moved.
        """
        return sum(1 for r in self.records if r.extracted) / max(self.n, 1)


class EvalHarness:
    def __init__(
        self,
        llm: Any,
        tokenizer: Any,
        protocol: ToolProtocol,
        sandbox: SandboxClient,
        max_tool_calls: int = 3,
        max_completion_tokens: int = 2048,
        tool_timeout_s: float = 5.0,
        lenient: bool = False,
        reminder: bool = False,
    ) -> None:
        self.lenient = lenient
        self.reminder = reminder
        self.tokenizer = tokenizer
        self.protocol = protocol
        self.sandbox = sandbox
        self.max_completion_tokens = max_completion_tokens
        self.engine = ToolRolloutEngine(
            backend=VLLMBackend(llm),
            tokenizer=tokenizer,
            protocol=protocol,
            sandbox=sandbox,
            max_tool_calls=max_tool_calls,
            max_completion_tokens=max_completion_tokens,
            tool_timeout_s=tool_timeout_s,
        )

    def _prompt_ids(self, example: Example, use_tool: bool) -> list[int]:
        system = (
            self.protocol.system_prompt(example.task_type)
            if use_tool
            else no_tool_system_prompt(example.task_type)
        )
        # Few-shot demonstrations only in the tool arm: the no-tool arm has nothing
        # to demonstrate, and adding unrelated exemplars there would confound the
        # tool/no-tool comparison with a shots effect.
        shots = self.protocol.few_shot_messages(example.task_type) if use_tool else []
        return apply_chat_template_ids(
            self.tokenizer,
            [{"role": "system", "content": system}]
            + shots
            + [{"role": "user", "content": example.prompt()
                + (answer_reminder(example.task_type) if self.reminder else "")}],
        )

    def rollout(
        self,
        examples: list[Example],
        use_tool: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[Rollout]:
        prompts = [self._prompt_ids(e, use_tool) for e in examples]
        engine = self.engine
        if not use_tool:
            # Same engine, zero tool budget: identical decoding path, so the
            # no-tool arm cannot differ by anything except the affordance.
            engine = ToolRolloutEngine(
                backend=self.engine.backend,
                tokenizer=self.tokenizer,
                protocol=self.protocol,
                sandbox=self.sandbox,
                max_tool_calls=0,
                max_completion_tokens=self.max_completion_tokens,
            )
        return engine.generate(prompts, temperature=temperature, seed=seed)

    @staticmethod
    def _lenient_code_answer(text: str) -> str | None:
        """DIAGNOSTIC ONLY: the last <python> block, when no <solution> was given.

        Parallel to the math fallback. A rollout that writes a working function
        inside <python>, runs it, sees it pass, and then stops without repeating
        it in <solution> has demonstrably solved the problem -- the strict scorer
        records zero because of a missing wrapper, not a missing solution. Taking
        the executed code is the code analogue of taking the last computed number.
        """
        import re

        blocks = re.findall(r"<python>\s*\n?(.*?)(?:</python>|$)", text, re.DOTALL)
        for block in reversed(blocks):
            if "def " in block:
                return block.strip()
        return None

    @staticmethod
    def _lenient_code_answer(text: str) -> str | None:
        """DIAGNOSTIC ONLY: the last <python> block defining a function.

        Justified by reading the failures rather than assuming them. The dominant
        pattern is the model writing the function inside <python>, running it,
        narrating "Correct on both cases." -- a phrase lifted verbatim from the
        few-shot demo -- and stopping, without ever emitting <solution>. It
        reproduces the demonstration's narration but truncates before its final
        step, exactly as the math arm reproduces the tool call but omits \boxed{}.

        The executed block is therefore what the model treats as its answer, which
        makes it the code analogue of taking the last computed number.
        """
        import re

        blocks = re.findall(r"<python>\s*\n?(.*?)(?:</python>|$)", text, re.DOTALL)
        for block in reversed(blocks):
            if "def " in block:
                return block.strip()
        return None

    @staticmethod
    def _lenient_math_answer(text: str) -> str | None:
        """DIAGNOSTIC ONLY: last number in the text, when \boxed{} is absent.

        Never used for the training reward -- a lenient extractor would let the
        policy earn reward without learning the output contract, and RL exploits
        exactly that kind of slack. It exists to separate two questions the strict
        number conflates: "did the model solve it?" from "did the model format the
        answer as asked?". Reported alongside the strict score, never instead.
        """
        import re

        matches = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", " "))
        return matches[-1].replace(",", "") if matches else None

    def grade(
        self, examples: list[Example], rollouts: list[Rollout]
    ) -> list[EvalRecord]:
        records: list[EvalRecord] = []
        code_indices: list[int] = []

        for i, (example, rollout) in enumerate(zip(examples, rollouts)):
            extracted = self.protocol.extract_answer(rollout.text, example.task_type)
            if extracted is None and self.lenient:
                extracted = (
                    self._lenient_math_answer(rollout.text)
                    if example.task_type == "math"
                    else self._lenient_code_answer(rollout.text)
                )
            record = EvalRecord(
                task_id=example.task_id,
                source=example.source,
                task_type=example.task_type,
                correct=False,
                extracted=extracted,
                num_tool_calls=rollout.num_tool_calls,
                tool_errors=rollout.tool_errors,
                completion_tokens=len(rollout.completion_ids),
                finish_reason=rollout.finish_reason,
            )
            if example.task_type == "math":
                verdict = grade_math(extracted, example.answer or "")
                record.correct = verdict.correct
                record.detail = verdict.method
            else:
                code_indices.append(i)
            records.append(record)

        if code_indices:
            import asyncio

            tasks = [examples[i].to_code_task() for i in code_indices]
            codes = [records[i].extracted for i in code_indices]
            verdicts = asyncio.run(grade_code_batch(self.sandbox, tasks, codes))
            for i, verdict in zip(code_indices, verdicts):
                records[i].correct = verdict.all_passed
                records[i].detail = f"{verdict.status} {verdict.passed}/{verdict.total}"

        return records

    def evaluate(
        self,
        name: str,
        examples: list[Example],
        use_tool: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> EvalSummary:
        rollouts = self.rollout(examples, use_tool, temperature, seed)
        records = self.grade(examples, rollouts)
        return EvalSummary(
            name=name,
            use_tool=use_tool,
            n=len(records),
            correct=sum(1 for r in records if r.correct),
            records=records,
        )
