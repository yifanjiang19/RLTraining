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
    extract_imports,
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
    # Second grading of the SAME rollouts. Grading twice from one generation pass
    # is not just cheaper -- it removes a confound. When strict and lenient came
    # from separate vLLM processes, 50/164 HumanEval generations differed despite
    # temperature 0, producing "gaps" that were impossible in principle (lenient
    # can only add extractions, never remove one).
    lenient_correct: int | None = None
    lenient_records: list[EvalRecord] | None = None
    # Full rollout text, kept in memory only -- never written to the results JSON,
    # which would balloon it. Dumped to .txt by run_eval --dump-rollouts.
    texts: list[str] | None = None

    @property
    def lenient_accuracy(self) -> float | None:
        if self.lenient_correct is None:
            return None
        return self.lenient_correct / max(self.n, 1)

    @property
    def lenient_answer_rate(self) -> float | None:
        if self.lenient_records is None:
            return None
        return sum(1 for r in self.lenient_records if r.extracted) / max(self.n, 1)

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
        max_repair_turns: int = 0,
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
            max_repair_turns=max_repair_turns,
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
        preambles = [
            extract_imports(e.question) if e.task_type == "code" else ""
            for e in examples
        ]
        # Only code problems carry a task; math gets None, so the repair branch
        # is unreachable there.
        code_tasks = [
            e.to_code_task() if e.task_type == "code" else None for e in examples
        ]
        return engine.generate(
            prompts, temperature=temperature, seed=seed,
            preambles=preambles, code_tasks=code_tasks,
        )

    def grade(
        self, examples: list[Example], rollouts: list[Rollout],
        lenient: bool | None = None,
    ) -> list[EvalRecord]:
        records: list[EvalRecord] = []
        code_indices: list[int] = []

        for i, (example, rollout) in enumerate(zip(examples, rollouts)):
            # One cascade, owned by the protocol, so evaluation and the training
            # reward cannot drift apart in what counts as an answer.
            use_lenient = self.lenient if lenient is None else lenient
            extracted = self.protocol.extract_answer(
                rollout.text, example.task_type, lenient=use_lenient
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
        records = self.grade(examples, rollouts, lenient=False)
        # Lenient differs only where strict extracted nothing; everywhere else the
        # extraction, and therefore the verdict, is identical. Re-grading only the
        # differing subset avoids doubling sandbox load on the code benchmarks.
        gaps = [i for i, r in enumerate(records) if not r.extracted]
        lenient_records = list(records)
        if gaps:
            regraded = self.grade(
                [examples[i] for i in gaps], [rollouts[i] for i in gaps], lenient=True
            )
            for i, rec in zip(gaps, regraded):
                lenient_records[i] = rec
        return EvalSummary(
            name=name,
            use_tool=use_tool,
            n=len(records),
            lenient_correct=sum(1 for r in lenient_records if r.correct),
            lenient_records=lenient_records,
            texts=[r.text for r in rollouts],
            correct=sum(1 for r in records if r.correct),
            records=records,
        )
