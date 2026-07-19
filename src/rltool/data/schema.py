"""Unified record shape for every math and coding source.

Training and evaluation share this schema so that a single rollout/reward path
serves both. That is not tidiness: PLAN.md risk #3 is train/eval format drift, and
the cheapest defence is having no second code path in which to drift.

Code prompts carry a `signature` and never the tests. See PLAN.md section 5 --
visible asserts make hardcoding the optimization target, and MBPP scores against
the same asserts it would show, so a hardcoding policy would score well while
being unable to code.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass
class Example:
    task_id: str
    task_type: str  # "math" | "code"
    source: str
    question: str

    # math
    answer: str | None = None

    # code
    test_kind: str | None = None  # "pytest" | "asserts" | "check"
    test_payload: Any = None
    entry_point: str | None = None
    signature: str | None = None

    # curation metadata
    difficulty: float | None = None
    level: int | None = None

    def __post_init__(self) -> None:
        if self.task_type not in ("math", "code"):
            raise ValueError(f"bad task_type {self.task_type!r}")
        if self.task_type == "math" and not self.answer:
            raise ValueError(f"{self.task_id}: math example needs an answer")
        if self.task_type == "code" and not self.test_kind:
            raise ValueError(f"{self.task_id}: code example needs a test_kind")

    def prompt(self, show_first_test: bool = False) -> str:
        """The user-visible problem statement.

        show_first_test reproduces the EvalPlus prompt format, which is what the
        Qwen2.5 technical report's MBPP number is measured under: the description
        and the FIRST assert wrapped in a docstring. Verified against
        MbppPlus-v0.2.0.jsonl, whose `prompt` field is literally

            \"\"\"
            Write a function to find the shared elements from the given two lists.
            assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))
            \"\"\"

        The assert is doing real work: it pins the argument order, the return
        type, and gives a worked example, none of which the bare description
        supplies. Off by default -- the project's own protocol keeps the grading
        tests hidden, and this leaks one of them into the prompt. Use it only to
        make a number comparable with published ones, and read the held-out grade
        alongside it.
        """
        if self.task_type == "math":
            return self.question
        parts = [self.question.strip()]
        if show_first_test:
            first = self._first_test()
            if first:
                parts = [f'"""\n{self.question.strip()}\n{first}\n"""']
        if self.signature:
            parts.append(
                "\nImplement exactly this function:\n\n"
                f"```python\n{self.signature.rstrip()}\n```"
            )
        return "\n".join(parts)

    def _first_test(self) -> str | None:
        """The one test shown by show_first_test, per test_kind.

        Kept in step with split_tests(n_public=1) in rewards/code_reward.py: what
        the prompt reveals must be the same test the repair loop treats as public,
        or a rollout would see two different tests and the held-out training
        reward would be computed over the wrong remainder.

        asserts (MBPP)   -> the first assert statement, matching EvalPlus
        pytest (KodCode) -> the first `def test_*` function
        check (HumanEval)-> nothing; the body is one check(candidate) whose asserts
                            reference `candidate`, so a fragment does not stand
                            alone as a usable example
        """
        import re

        if self.test_kind == "asserts":
            if isinstance(self.test_payload, list):
                return next((str(s).strip() for s in self.test_payload
                             if str(s).strip().startswith("assert")), None)
            return None
        if self.test_kind == "pytest":
            parts = re.split(r"(?m)^(?=def test_)", str(self.test_payload))
            fns = [p for p in parts if p.startswith("def test_")]
            return fns[0].strip() if fns else None
        return None

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        # Parquet wants a stable column type; payloads are list or str depending
        # on the source, so serialize uniformly.
        import json

        data["test_payload"] = (
            json.dumps(self.test_payload) if self.test_payload is not None else None
        )
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Example":
        import json
        import math

        def _clean(value):
            """Parquet round-trips missing values as NaN, not None.

            NaN is *truthy*, so a plain `if data.get(field):` guard passes it
            straight through -- which fed a float to json.loads and broke loading
            of any mixed math+code table. Eval sets are single-domain so they never
            hit it; only the combined training table did.
            """
            if value is None:
                return None
            if isinstance(value, float) and math.isnan(value):
                return None
            return value

        data = {key: _clean(value) for key, value in data.items()}

        payload = data.get("test_payload")
        if isinstance(payload, str) and payload:
            data["test_payload"] = json.loads(payload)
        elif not isinstance(payload, (list, dict)):
            data["test_payload"] = None

        for field in ("level",):
            if data.get(field) is not None:
                data[field] = int(data[field])

        return cls(**data)

    def to_code_task(self):
        from rltool.rewards.code_reward import CodeTask

        return CodeTask(
            task_id=self.task_id,
            prompt=self.prompt(),
            test_kind=self.test_kind,
            test_payload=self.test_payload,
            entry_point=self.entry_point,
            signature=self.signature,
        )
