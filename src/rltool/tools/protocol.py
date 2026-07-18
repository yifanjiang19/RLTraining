"""Tool-call protocol: how the model signals a call, how we parse it, and how
tool output is fed back into the context.

Two protocols are implemented behind one interface so the hour-4 preflight can
A/B them on the base model and pick empirically rather than by assertion:

  FencedProtocol  <python> ... </python>  ->  <result> ... </result>
  JSONProtocol    Hermes-style {"name": "python", "arguments": {"code": ...}}

The fenced form exists because JSON-escaping multi-line Python is a known failure
mode for sub-2B models -- a newline or quote in the code body breaks the whole
call. The JSON form exists because it is what Qwen2.5's chat template was trained
on, so it may parse better zero-shot despite the escaping hazard. Which effect
dominates is an empirical question; see scripts/03_preflight_format.py.

The choice also determines which TRL API the trainer uses: the fenced protocol
requires a custom rollout_func, while the JSON protocol can use TRL's
environment_factory (which builds tool schemas from docstrings and masks tool
tokens automatically).
"""

from __future__ import annotations

import abc
import json
import re

MAX_RESULT_CHARS = 1500


def extract_boxed(text: str) -> str | None:
    r"""Extract the content of the last \boxed{...}, handling nested braces."""
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start == -1:
        return None
    index = start + len(marker)
    depth = 1
    out: list[str] = []
    while index < len(text) and depth > 0:
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(char)
        index += 1
    return "".join(out).strip() if depth == 0 else None


def extract_code_block(text: str) -> str | None:
    """Extract a final code answer from <solution> tags or a fenced block."""
    match = re.search(r"<solution>(.*?)</solution>", text, re.DOTALL)
    if match:
        body = match.group(1)
        inner = re.search(r"```(?:python)?\s*\n(.*?)```", body, re.DOTALL)
        return (inner.group(1) if inner else body).strip()

    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


class ToolProtocol(abc.ABC):
    """Interface shared by every tool-call format."""

    name: str

    @abc.abstractmethod
    def system_prompt(self, task_type: str) -> str: ...

    @abc.abstractmethod
    def parse_tool_call(self, text: str) -> str | None:
        """Return the code to execute, or None if the text contains no call."""

    @abc.abstractmethod
    def render_result(self, output: str) -> str:
        """Render tool output as the message appended back into the context."""

    @abc.abstractmethod
    def stop_sequences(self) -> list[str]: ...

    def few_shot_messages(self, task_type: str) -> list[dict]:
        """Demonstration turns inserted between the system and user messages.

        Measured necessity, not decoration. With rules-only prompting,
        Qwen2.5-1.5B-Instruct called the tool in 6/100 GSM8K rollouts: it ignored
        the instructions and fell into its trained verbose chain-of-thought,
        frequently exhausting the token budget before emitting \\boxed{}. A worked
        trajectory competes with that prior in a way prose rules do not.

        The demonstration is a *single assistant turn* containing the call, the
        result and the answer, because that is exactly how the rollout loop
        assembles the sequence -- tool output is appended inline to the ongoing
        completion, not delivered as a separate turn. A few-shot in any other
        shape would teach a format the loop never produces.
        """
        return []

    def extract_answer(self, text: str, task_type: str) -> str | None:
        if task_type == "math":
            return extract_boxed(text)
        return extract_code_block(text)


_MATH_RULES = """You solve math problems by writing Python. Do not reason at length in \
prose -- write code, read the result, answer.

- Compute with the tool rather than in your head. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- ALWAYS end your reply with \\boxed{{ANSWER}}, even if you have already stated the
  answer in words. An answer not inside \\boxed{{}} does not count.
- At most {max_calls} tool calls."""

_CODE_RULES = """You solve programming problems by writing and testing Python. Do not \
reason at length in prose -- write code, test it, answer.

- Use EXACTLY the signature given in the problem.
- Test your implementation with the tool before answering. There is no network and
  no access to the grading tests.
- Finish with the complete function inside <solution></solution> tags.
- At most {max_calls} tool calls."""


class FencedProtocol(ToolProtocol):
    """Markdown-ish fenced tags. Avoids JSON escaping entirely."""

    name = "fenced"

    def __init__(self, max_calls: int = 3, few_shot: bool = True) -> None:
        self.max_calls = max_calls
        # few_shot=False reproduces the rules-only ablation: same system prompt,
        # no demonstration turns. Kept as a switch rather than a deleted branch so
        # the ablation can be re-measured on the current sandbox at any time.
        self.few_shot = few_shot

    def system_prompt(self, task_type: str) -> str:
        rules = (_MATH_RULES if task_type == "math" else _CODE_RULES)
        rules = rules.format(max_calls=self.max_calls)
        return (
            rules
            + """

To run Python, emit exactly:

<python>
import sympy
print(sympy.simplify('(x**2 - 1)/(x - 1)'))
</python>

Execution stops at </python>. You will then receive:

<result>
x + 1
</result>

Continue reasoning after the result arrives."""
        )

    def few_shot_messages(self, task_type: str) -> list[dict]:
        if not self.few_shot:
            return []
        if task_type == "math":
            return [
                {
                    "role": "user",
                    "content": "A shop sells pens for $3 each. I buy 17 pens and "
                    "pay with a $60 note. How much change do I get?",
                },
                {
                    "role": "assistant",
                    "content": "<python>\n"
                    "total = 17 * 3\n"
                    "change = 60 - total\n"
                    "print(total, change)\n"
                    "</python>\n"
                    "<result>\n"
                    "51 9\n"
                    "</result>\n"
                    "The pens cost $51, so the change is \\boxed{9}.",
                },
                # Second exemplar, added after measurement: with one shot the model
                # reliably called the tool but then answered in prose -- e.g.
                # "the total is 3.0, which is 3 bolts" with no \boxed{}, scoring
                # zero on a correct solution. This one exists specifically to show
                # a float result being cleaned up and boxed anyway.
                {
                    "role": "user",
                    "content": "A recipe uses 5 cups of flour for 2 loaves. "
                    "How many cups are needed for 6 loaves?",
                },
                {
                    "role": "assistant",
                    "content": "<python>\n"
                    "per_loaf = 5 / 2\n"
                    "print(per_loaf * 6)\n"
                    "</python>\n"
                    "<result>\n"
                    "15.0\n"
                    "</result>\n"
                    "That is 15 cups, so the answer is \\boxed{15}.",
                },
            ]
        return [
            {
                "role": "user",
                "content": "Return the second largest distinct value in a list.\n\n"
                "Implement exactly this function:\n\n"
                "```python\ndef second_largest(nums):\n```",
            },
            {
                "role": "assistant",
                "content": "<python>\n"
                "def second_largest(nums):\n"
                "    u = sorted(set(nums), reverse=True)\n"
                "    return u[1] if len(u) > 1 else None\n"
                "print(second_largest([4, 1, 4, 9, 9]), second_largest([2]))\n"
                "</python>\n"
                "<result>\n"
                "4 None\n"
                "</result>\n"
                "Correct on both cases.\n"
                "<solution>\n"
                "def second_largest(nums):\n"
                "    u = sorted(set(nums), reverse=True)\n"
                "    return u[1] if len(u) > 1 else None\n"
                "</solution>",
            },
        ]

    def parse_tool_call(self, text: str) -> str | None:
        # Tolerate a missing closing tag: generation may have been cut at the stop
        # sequence, or the model may simply have omitted it. Treating an unclosed
        # block as a valid call materially raises the usable-rollout rate.
        match = re.search(r"<python>\s*\n?(.*?)(?:</python>|$)", text, re.DOTALL)
        if not match:
            return None
        code = match.group(1).strip()
        return code or None

    def render_result(self, output: str) -> str:
        if len(output) > MAX_RESULT_CHARS:
            output = output[:MAX_RESULT_CHARS] + "\n... [truncated]"
        return f"\n<result>\n{output}\n</result>\n"

    def stop_sequences(self) -> list[str]:
        return ["</python>"]


class JSONProtocol(ToolProtocol):
    """Hermes-style tool calls, matching Qwen2.5's native chat template."""

    name = "json"

    def __init__(self, max_calls: int = 3) -> None:
        self.max_calls = max_calls

    def system_prompt(self, task_type: str) -> str:
        rules = (_MATH_RULES if task_type == "math" else _CODE_RULES)
        rules = rules.format(max_calls=self.max_calls)
        return (
            rules
            + """

You have access to one tool:

{"name": "python", "description": "Execute Python and return stdout.",
 "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
 "required": ["code"]}}

To call it, emit exactly:

<tool_call>
{"name": "python", "arguments": {"code": "print(2 + 2)"}}
</tool_call>

You will then receive:

<tool_response>
4
</tool_response>"""
        )

    def parse_tool_call(self, text: str) -> str | None:
        match = re.search(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", text, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            # The characteristic small-model failure: unescaped newlines or quotes
            # inside the code string. Counted as a parse failure in the preflight,
            # which is exactly the signal the A/B is trying to surface.
            return None
        arguments = payload.get("arguments") or {}
        code = arguments.get("code")
        return code.strip() if isinstance(code, str) and code.strip() else None

    def render_result(self, output: str) -> str:
        if len(output) > MAX_RESULT_CHARS:
            output = output[:MAX_RESULT_CHARS] + "\n... [truncated]"
        return f"\n<tool_response>\n{output}\n</tool_response>\n"

    def stop_sequences(self) -> list[str]:
        return ["</tool_call>"]


def answer_reminder(task_type: str) -> str:
    """Short format reminder appended to the *user* turn.

    The system prompt already states the requirement emphatically, and the base
    model still complied only 44.5% of the time -- instruction-following decays
    with distance in a 1.5B model, and the tool prompt's "do not reason at length"
    pushes toward terse replies that skip the wrapper. This puts the requirement
    immediately before generation instead, which is the strongest remaining lever
    short of constrained decoding.

    Off by default: enabling it changes the prompt the policy was trained under,
    so it must be measured as an ablation rather than switched on silently.
    """
    if task_type == "math":
        return "\n\nEnd your reply with the final answer inside \\boxed{}."
    return "\n\nEnd your reply with the complete function inside <solution></solution>."


def no_tool_system_prompt(task_type: str) -> str:
    """Prompt for the no-tool arm of the 2x2 evaluation.

    Answer formats are kept byte-identical to the tool prompts so the same
    extractor grades both arms. Only the tool affordance differs -- otherwise the
    comparison measures prompt wording rather than tool access.
    """
    if task_type == "math":
        return (
            "You are solving a math problem. Reason step by step.\n\n"
            "Rules:\n"
            "- Work carefully; you have no calculator and no code execution.\n"
            "- When you have the answer, state it as \\boxed{ANSWER} and stop."
        )
    return (
        "You are solving a programming problem.\n\n"
        "Rules:\n"
        "- Write the function with EXACTLY the signature given in the problem.\n"
        "- You cannot run code, so reason about correctness carefully.\n"
        "- Give the final function inside <solution></solution> tags, including\n"
        "  the complete function definition and any imports it needs."
    )


PROTOCOLS: dict[str, type[ToolProtocol]] = {
    "fenced": FencedProtocol,
    "json": JSONProtocol,
}


def get_protocol(name: str, max_calls: int = 3, few_shot: bool = True) -> ToolProtocol:
    if name not in PROTOCOLS:
        raise ValueError(f"unknown protocol {name!r}; choose from {sorted(PROTOCOLS)}")
    try:
        return PROTOCOLS[name](max_calls=max_calls, few_shot=few_shot)
    except TypeError:
        return PROTOCOLS[name](max_calls=max_calls)
