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

def extract_imports(prompt: str) -> str:
    """Import lines the *task* supplied, restored before executing model code.

    The rule: prepend what the task context provided, never what the model should
    have written itself.

    HumanEval hands the model a partial file -- `from typing import List` sits
    above the signature it is asked to complete. The model copies the signature
    into its tool call and leaves the import behind; the sandbox executes each
    block standalone, so it dies with `NameError: name 'List' is not defined`.
    Measured: on the 23 HumanEval problems whose prompts carry imports, the tool
    arm scored 4.3% against 60.9% without the tool. Restoring those lines returns
    context the task gave rather than excusing an omission.

    MBPP supplies no imports at all (0/500 prompts), so nothing is prepended there
    and a model that calls `math.sqrt` without importing still fails -- correctly,
    since that error is its own.

    A fixed typing-only preamble was tried first and was wrong in both directions:
    it missed the 2 HumanEval problems importing `math`, and injected typing into
    all 500 MBPP problems where the task had provided none.
    """
    seen: set[str] = set()
    out: list[str] = []
    for line in prompt.splitlines():
        if re.match(r"^\s*(?:import\s+\w|from\s+[\w.]+\s+import\s)", line):
            stripped = line.strip()
            if stripped not in seen:
                seen.add(stripped)
                out.append(stripped)
    return ("\n".join(out) + "\n") if out else ""


def extract_answer_tag(text: str) -> str | None:
    """Content of the last <answer>...</answer>, tolerating a missing close tag."""
    matches = re.findall(r"<answer>\s*(.*?)\s*(?:</answer>|$)", text, re.DOTALL)
    for m in reversed(matches):
        if m.strip():
            return m.strip()
    return None


def extract_stated_answer(text: str) -> str | None:
    r"""Salvage the answer from prose when no wrapper was used.

    Ordered by how much evidence each pattern carries that the span really is the
    model's answer:

      1. an explicit statement -- "the answer is X", "X is the result"
      2. the last inline-LaTeX span, which is how symbolic answers arrive
      3. the last number, correct for GSM8K-style integer answers

    Order 3 alone was the original implementation and it is wrong whenever the
    answer is symbolic. A real MATH-500 rollout:

        "The answer is $6 + 9i$."   ->  last-number gives "9", not "6 + 9i"
        "so the answer is p - q"    ->  last-number gives nothing at all

    Never used for the training reward: a lenient extractor lets the policy earn
    reward without learning the output contract, and RL exploits that. It exists
    to separate "did the model solve it?" from "did the model format it as asked?".
    """
    tail = text.strip()[-400:]

    stated = re.search(
        r"(?:answer is|answer:|result is|equals|is equal to)\s*\$?([^.\n]{1,80})",
        tail, re.IGNORECASE)
    if stated:
        value = stated.group(1).strip().strip("$").strip()
        value = re.sub(r"\s*(?:bolts?|cups?|dollars?|units?|items?|times|days?)\s*$",
                       "", value, flags=re.IGNORECASE).strip()
        if value:
            return value

    spans = re.findall(r"\$([^$]{1,80})\$", tail)
    if spans and spans[-1].strip():
        return spans[-1].strip()

    numbers = re.findall(r"-?\d[\d,]*\.?\d*", tail.replace("$", " "))
    return numbers[-1].replace(",", "") if numbers else None


def extract_final_answer(text: str, lenient: bool = False) -> str | None:
    r"""Recover the model's answer, most reliable signal first.

        1. \boxed{...}            what the prompt asks for
        2. <answer>...</answer>   a wrapper an earlier prompt asked for
        3. stated answer / LaTeX / last number   (lenient only)

    Steps 1-2 are the *strict* contract. Accepting both wrappers is free -- neither
    appears by accident, so it cannot credit a wrong answer -- and it keeps rollout
    dumps recorded under the <answer> prompt gradeable without regenerating them.

    Step 3 runs only under `lenient=True`, and is diagnostic. Reported beside the
    strict score, never instead of it.
    """
    wrapped = extract_boxed(text) or extract_answer_tag(text)
    if wrapped is not None:
        return wrapped
    return extract_stated_answer(text) if lenient else None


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


def extract_code_block(text: str, lenient: bool = False) -> str | None:
    r"""Extract a final code answer: the LAST candidate by position in the text.

    Candidates, considered as ONE positional set rather than a priority order:

        <solution>...</solution>              non-empty, always
        <python>...</python>                  containing a `def`, LENIENT ONLY
        a fenced ```python block              fallback when neither appears

    Position, not tag type, decides. The model's last word is its answer, and a
    multi-turn rollout can end on either tag: it commits a <solution>, the public
    test fails, and it goes back to <python> to debug. Preferring <solution>
    unconditionally -- the previous behaviour -- graded a version the model had
    already moved past. Measured on run 20260719_110301Z: 4 of 1315 rollouts
    (0.3%) had a <python> block after their last <solution>.

    Two guards, both learned from real failures:

    Empty <solution></solution> is skipped. HumanEval/83 emitted one after being
    told "1/1 public tests passed"; taking the last match blindly graded the empty
    string and scored zero for a rollout that had already answered correctly.

    A <python> block only counts if it contains `def`. Tool calls are usually
    scratch -- `print(f(3))` to inspect a value -- and grading that instead of a
    real solution would turn a correct rollout into a failure. Requiring a
    definition keeps exploration out of the candidate set.

    The bare-fence fallback stays last-resort: it fires only when the model used
    neither tag, which the prompt explicitly asks it not to do.
    """
    candidates: list[tuple[int, str]] = []

    for match in re.finditer(r"<solution>(.*?)</solution>", text, re.DOTALL):
        body = match.group(1)
        if body.strip():
            candidates.append((match.start(), body))

    # Counted at BOTH strictness levels. A rollout whose <python> block defines a
    # function that passes the tests solved the problem; withholding credit for a
    # missing tag measures compliance, not capability.
    #
    # Measured on run 20260719_122003Z: 18.1% of code rollouts had no <solution>
    # at all, and 45% of those contained code passing the full suite -- 7.5pp of
    # the code signal, previously scored zero.
    #
    # This also makes eval agree with the training reward, which credits the same
    # fallback at CODE_FALLBACK_CREDIT = 1.0 (train/grpo.py). The two disagreeing
    # about what counts as an answer is exactly the train/eval drift PLAN.md risk
    # #3 warns about.
    #
    # CONSEQUENCE: for CODE, strict and lenient are now identical -- the two-pass
    # grading in eval/harness.py will report the same number in both columns.
    # The strict/lenient split remains meaningful only for MATH, where lenient
    # salvages prose answers with no \boxed{}.
    for match in re.finditer(r"<python>\s*\n?(.*?)(?:</python>|$)", text,
                             re.DOTALL):
        body = match.group(1)
        if "def " in body:
            candidates.append((match.start(), body))

    if candidates:
        body = max(candidates, key=lambda c: c[0])[1]
        inner = re.search(r"```(?:python)?\s*\n(.*?)```", body, re.DOTALL)
        return (inner.group(1) if inner else body).strip()

    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()

    return None


class ToolProtocol(abc.ABC):
    """Interface shared by every tool-call format."""

    name: str

    def _answer_rule(self) -> str:
        r"""The wrapper the prompt requests: \boxed{}, chosen by measurement.

        `<answer></answer>` was tried and reverted. It reads as the tidier choice --
        structurally consistent with <python> and <solution>, no brace matching --
        but Qwen was pretrained on enormous amounts of \boxed{}: it is the MATH
        convention, and the model reaches for it unprompted at the end of a
        derivation. Asking for a tag it has no prior for cost the no-tool control
        arm 54 points of *measured* accuracy on GSM8K:

            GSM8K no-tool, strict     \boxed 60.1%   <answer> 6.2%
            GSM8K no-tool, answered   \boxed 82.3%   <answer> 9.9%

        Lenient accuracy was unchanged (60.8% vs 72.0%, the difference being an
        improved extractor), so the model solved just as well and simply would not
        emit the tag. Only the arms carrying demonstrations learned it -- 70.5% and
        82.6% -- so the switch did not remove format bias, it relocated it from
        "settings that reason in prose" to "settings that demonstrate a format".

        Extraction still accepts <answer> (see extract_final_answer): costless, and
        it keeps the older rollout dumps gradeable.
        """
        return ("\\boxed{ANSWER}, even if you have already stated the\n"
                "  answer in words. An answer not inside \\boxed{} does not count.")

    def _wrap(self, value: str) -> str:
        return f"\\boxed{{{value}}}"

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

    def render_test_result(self, passed: int, total: int, detail: str) -> str:
        """Render public-test feedback for the model to repair against.

        Only the PUBLIC subset reaches this; the graded tests are never run here.
        The detail string carries the failing assertion and both operand values,
        e.g. `assert remove_Occ("hello","l") == "heo" (got 'hello', expected
        'heo')`. That is the point -- it is what makes repair possible, and it is
        exactly why the graded tests must stay hidden.

        This only became true when detail_for was added to the sandbox harness.
        Tests are exec'd directly rather than under pytest, so there is no
        assertion rewriting, and a bare assert previously yielded an EMPTY
        message. Every repair measurement taken before that fix -- 1 recovery in
        244 on ck70, 0 in 263 on MBPP -- was made against feedback that named no
        input and no expected value.
        """
        if total and passed == total:
            body = f"{passed}/{total} public tests passed."
        else:
            body = f"{passed}/{total} public tests passed."
            if detail:
                body += f"\n{detail[:600]}"
            # Name the format HERE, not only in the system prompt. This message is
            # what the model reads at the moment it decides what to emit; the
            # system prompt's "emit a corrected <solution></solution>" sits
            # hundreds of tokens back, behind the question, the demos, and any
            # tool call. Previously this line said only "give the corrected
            # version", so the recency-salient instruction was the vague one and
            # the specific one was buried -- and the observed failures are format
            # failures: HumanEval/83 emitted an empty <solution></solution>, and
            # 230/496 base-model MBPP repairs replied with a bare fence-closer.
            #
            # Note this hypothesis has been tested once and failed: adding the
            # system-prompt block raised trivial replies 46% -> 79% and left
            # recovery at 0. This is the cheaper, more local version of it.
            body += ("\nFix the function and give the corrected version inside "
                     "<solution></solution> tags.")
        return f"\n<test_result>\n{body}\n</test_result>\n"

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

    def extract_answer(self, text: str, task_type: str,
                       lenient: bool = False) -> str | None:
        if task_type == "math":
            return extract_final_answer(text, lenient=lenient)
        return extract_code_block(text, lenient=lenient)


_MATH_RULES = """You solve math problems by writing Python. Do not reason at length in \
prose -- write code, read the result, answer.

- Compute with the tool rather than in your head. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- ALWAYS end your reply with {answer_rule}
- At most {max_calls} tool calls."""

_CODE_RULES = """You solve programming problems by writing and testing Python. Do not \
reason at length in prose -- write code, test it, answer.

- Use EXACTLY the signature given in the problem.
- Test your implementation with the tool before answering. There is no network and
  no access to the grading tests.
- Finish with the complete function inside <solution></solution> tags.
- At most {max_calls} tool calls."""


# Alternative to _MATH_RULES / _CODE_RULES, selected with reason_first=True.
#
# The original prompt says "Do not reason at length in prose -- write code, read
# the result, answer." The model complies: 128 tokens against 317 for no-tool.
# But for word problems that prose is where the problem gets translated into a
# formula, and cutting it produced confident wrong code -- e.g. `25 + 1.5` for
# "$25 per session plus $1.50 per student" with 10 students, where the correct
# expression is `25 + 10 * 1.5`. Python then evaluated the wrong formula exactly,
# giving 3180 instead of 480. The tool was never the problem; the prompt had made
# it substitutive rather than additive.
_MATH_RULES_REASON_FIRST = """You solve math problems by working out the relationship \
first, then computing it with Python.

- Before writing code, state in one or two sentences what has to be calculated:
  name the quantities and how they combine. Then translate that into Python.
- Compute with the tool rather than in your head. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- ALWAYS end your reply with {answer_rule}
- At most {max_calls} tool calls."""

# Selected with adaptive=True. MATH ONLY -- code always uses the tool, since
# writing a function and never running it is the dominant code failure mode.
#
# Motivation is measured, not aesthetic. Tool calls per GSM8K rollout fell
# monotonically across training -- base 0.99, ck40 0.82, ck50 0.67, ck60 0.51,
# ck70 0.35 -- while GSM8K accuracy rose 26.8 -> 73.5 and MATH-500 31.8 -> 56.0.
# RL discovered a gating policy on its own: answer directly, reach for Python only
# when the arithmetic is beyond doing in one's head. This prompt states that policy
# up front instead of making 40+ GRPO steps rediscover it.
#
# "Only when complex" alone would be useless -- judging complexity is exactly the
# metacognition a 1.5B model lacks. So the rule gives concrete triggers, and the
# demonstrations carry the real weight: one problem answered directly, one using
# the tool. LEARNING.md L4 -- prose rules lose to a strong prior, a worked
# trajectory competes with it. The existing math demos BOTH call the tool, which
# is why they teach unconditional use.
_MATH_RULES_ADAPTIVE = """You solve math problems, using Python only when the \
arithmetic warrants it.

- Decide first whether you need the tool. If the arithmetic is a step or two you
  can do reliably in your head, just do it and answer.
- Call Python when the work is genuinely error-prone: several chained operations,
  fractions or decimals that do not divide cleanly, powers or roots, numbers large
  enough to slip on, or anything symbolic. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- A wrong answer computed in your head costs exactly as much as a wrong answer from
  the tool. When in doubt, use the tool.
- ALWAYS end your reply with {answer_rule}
- At most {max_calls} tool calls."""

_CODE_RULES_REASON_FIRST = """You solve programming problems by working out the approach \
first, then writing and testing Python.

- Before writing code, state in one or two sentences how the function should work
  and what edge cases matter. Then implement it.
- Test your implementation with the tool before answering. There is no network and
  no access to the grading tests.
- Finish with the complete function inside <solution></solution> tags.
- At most {max_calls} tool calls."""


# Appended to the code system prompt when the repair loop is enabled.
#
# Measured necessity. Without it, <test_result> was injected as raw text mid-turn
# and documented nowhere -- not in the rules, not in the demos -- while <result>
# WAS documented ("Continue reasoning after the result arrives"). The model had no
# continuation pattern for the undocumented tag and fell back to whatever the
# surrounding surface form suggested. On MBPP, whose answers end in an open
# ```python fence, 230 of 496 repair turns (46%) responded with the closing fence
# and EOS -- median 71 characters generated after the feedback. Example: given
# `TypeError: replace expected at most 3 arguments, got 4`, a one-line fix, the
# model emitted ``` and stopped.
#
# HumanEval did not show this (142/142 produced new code, median 372 chars)
# because its prompts are bare function signatures, where "continue" naturally
# means "write code". So the same missing instruction cost nothing on one
# benchmark and nearly everything on the other -- which is why the MBPP repair
# arm read as "the model cannot use feedback" when it had never been told to.
_TEST_RESULT_BLOCK = """

After you give a <solution>, it is run against a sample test and you receive:

<test_result>
0/1 public tests passed.
TypeError: unsupported operand type(s) for +: 'int' and 'str'
Fix the function and give the corrected version inside <solution></solution> tags.
</test_result>

This is not the end of your turn. When a <test_result> reports a failure, read
the error, then emit a corrected <solution></solution>. Do not stop and do not
merely close a code fence -- the corrected solution is what gets graded."""


class FencedProtocol(ToolProtocol):
    """Markdown-ish fenced tags. Avoids JSON escaping entirely."""

    name = "fenced"

    def __init__(self, max_calls: int = 3, few_shot: bool = True,
                 reason_first: bool = False, repair: bool = False,
                 adaptive: bool = False, code_no_tool: bool = False) -> None:
        self.max_calls = max_calls
        # Swaps BOTH the rules text and the demonstrations. Changing only the
        # instruction would be a weak test: demonstrations dominate prose rules
        # for this model (rules alone produced 0.05 tool calls/rollout, demos
        # produced 0.99), so a demo that still jumps straight to code would keep
        # teaching exactly the behaviour the new instruction forbids.
        self.reason_first = reason_first
        # few_shot=False reproduces the rules-only ablation: same system prompt,
        # no demonstration turns. Kept as a switch rather than a deleted branch so
        # the ablation can be re-measured on the current sandbox at any time.
        self.few_shot = few_shot
        # Gates _TEST_RESULT_BLOCK. Off by default so a run without the repair
        # loop never describes feedback it will not receive -- otherwise the
        # repair A/B would differ in two things at once, prompt and mechanism.
        self.repair = repair
        # MATH ONLY. Code always uses the tool -- writing a function and never
        # running it is already the dominant code failure, so gating it would make
        # that worse. reason_first takes precedence if both are set, since the two
        # prescribe conflicting first moves.
        self.adaptive = adaptive
        # Code gets the NO-TOOL system prompt ("You cannot run code") and no
        # demonstrations, while the rollout engine keeps its full budget. The
        # model does not call Python -- measured tools=0.00 -- but its <solution>
        # is still run against the public test and the result fed back.
        #
        # Measured on checkpoint-70, EvalPlus prompt, repair=4:
        #   code prompt          HumanEval  MBPP
        #   few-shot / tool           55.5  46.4   (repair 0, its best)
        #   no-tool                   57.3  49.4
        # and on the BASE model the same swap gives 59.8 / 48.8 -- better than the
        # trained checkpoint on HumanEval. The tool prompt handicaps code: the
        # model spends tokens on calls it uses badly and often never emits
        # <solution>. See progress_23_49.md.
        #
        # Set independently of `adaptive`, which governs math only, so the two
        # domains can carry different prompts in one run.
        self.code_no_tool = code_no_tool

    def system_prompt(self, task_type: str) -> str:
        if self.code_no_tool and task_type == "code":
            return no_tool_system_prompt("code")
        if self.adaptive and task_type == "math" and not self.reason_first:
            rules = _MATH_RULES_ADAPTIVE
        elif self.reason_first:
            rules = (_MATH_RULES_REASON_FIRST if task_type == "math"
                     else _CODE_RULES_REASON_FIRST)
        else:
            rules = (_MATH_RULES if task_type == "math" else _CODE_RULES)
        rules = rules.format(max_calls=self.max_calls,
                             answer_rule=self._answer_rule())
        prompt = rules + self._tool_syntax_block()
        # Code only: math rollouts pass code_tasks=None, so repair is unreachable
        # there and describing it would be a lie.
        if self.repair and task_type == "code":
            prompt += _TEST_RESULT_BLOCK
        return prompt

    def _tool_syntax_block(self) -> str:
        """How the model signals a tool call. Overridden by MarkdownProtocol."""
        return """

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

    def few_shot_messages(self, task_type: str) -> list[dict]:
        if not self.few_shot:
            return []
        if self.code_no_tool and task_type == "code":
            # No demos: there is no tool trajectory to demonstrate, and the
            # measured no-tool-prompt result was taken without them.
            return []
        if task_type == "math" and self.adaptive:
            # Two demos that DISAGREE with each other on purpose: one answers
            # directly, one calls the tool. The standard math demos both call it,
            # which is precisely why they teach unconditional use -- and why the
            # rule text alone would not survive contact with them (LEARNING.md L4:
            # prose rules lose to a strong prior, a worked trajectory competes).
            #
            # The direct demo is deliberately the FIRST one. It is the one that has
            # to overcome the model's habit; putting it second would let the
            # tool-calling example set the pattern.
            return [
                {
                    "role": "user",
                    "content": "Tom has 4 boxes with 6 apples in each. "
                    "How many apples does he have?",
                },
                {
                    "role": "assistant",
                    "content": "4 boxes of 6 is 24 -- simple enough to do directly, "
                    "so no tool needed. The answer is \\boxed{24}.",
                },
                {
                    "role": "user",
                    "content": "A loan of $2400 is repaid in 7 equal monthly "
                    "instalments plus a final payment of $185.50. If each "
                    "instalment is $316.35, how much was overpaid?",
                },
                {
                    "role": "assistant",
                    "content": "Several decimal multiplications -- error-prone to do "
                    "in my head, so I will compute it.\n"
                    "<python>\n"
                    "paid = 7 * 316.35 + 185.50\n"
                    "print(paid, paid - 2400)\n"
                    "</python>\n"
                    "<result>\n2399.95 -0.05000000000018190\n</result>\n"
                    "The total paid is $2399.95, which is $0.05 short rather than "
                    "over. The answer is \\boxed{0}.",
                },
            ]
        if task_type == "math":
            return [
                {
                    "role": "user",
                    "content": "A shop sells pens for $3 each. I buy 17 pens and "
                    "pay with a $60 note. How much change do I get?",
                },
                {
                    "role": "assistant",
                    "content": ("The pens cost 17 x $3. The change is $60 minus "
                                "that total.\n\n" if self.reason_first else "")
                    + "<python>\n"
                    "total = 17 * 3\n"
                    "change = 60 - total\n"
                    "print(total, change)\n"
                    "</python>\n"
                    "<result>\n"
                    "51 9\n"
                    "</result>\n"
                    "The pens cost $51, so the change is " + self._wrap("9") + ".",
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
                    "content": ("Flour per loaf is 5 / 2 cups. For 6 loaves that is "
                                "(5/2) x 6.\n\n" if self.reason_first else "")
                    + "<python>\n"
                    "per_loaf = 5 / 2\n"
                    "print(per_loaf * 6)\n"
                    "</python>\n"
                    "<result>\n"
                    "15.0\n"
                    "</result>\n"
                    "That is 15 cups, so the answer is " + self._wrap("15") + "."
                    # Transition marker between the demonstrations and the real
                    # problem. The demos and the question arrive as consecutive
                    # chat turns with nothing separating them, and a 1.5B model
                    # can carry the demo's framing into its answer -- the
                    # "Correct on both cases." echo in code rollouts is the same
                    # failure. This draws the boundary explicitly.
                    + "\n\nAbove is the instruction, the question you need to "
                      "solve is: ",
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
                "content": ("Sort the distinct values descending and take the "
                            "second, returning None if there is only one.\n\n"
                            if self.reason_first else "")
                + "<python>\n"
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
                "</solution>"
                + "\n\nAbove is the instruction, the question you need to "
                      "solve is: ",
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

    def __init__(self, max_calls: int = 3, few_shot: bool = True,
                 reason_first: bool = False, repair: bool = False,
                 adaptive: bool = False, code_no_tool: bool = False) -> None:
        self.max_calls = max_calls

    def system_prompt(self, task_type: str) -> str:
        rules = (_MATH_RULES if task_type == "math" else _CODE_RULES)
        rules = rules.format(max_calls=self.max_calls,
                             answer_rule=self._answer_rule())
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


def get_protocol(name: str, max_calls: int = 3, few_shot: bool = True,
                 reason_first: bool = False, repair: bool = False,
                 adaptive: bool = False, code_no_tool: bool = False) -> ToolProtocol:
    if name not in PROTOCOLS:
        raise ValueError(f"unknown protocol {name!r}; choose from {sorted(PROTOCOLS)}")
    try:
        return PROTOCOLS[name](max_calls=max_calls, few_shot=few_shot,
                               reason_first=reason_first, repair=repair,
                               adaptive=adaptive, code_no_tool=code_no_tool)
    except TypeError:
        return PROTOCOLS[name](max_calls=max_calls)
