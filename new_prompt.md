# Prompt settings

Current prompts, rendered from the code rather than transcribed. Regenerate with
the snippet at the end.

Answer wrapper is `\\boxed{}`. `<answer></answer>` was tried and reverted — see
*Why `\\boxed{}`* below.

## The three settings

| # | setting | system prompt | demo turns | tool offered |
|---|---|---|---|---|
| 1 | no tool | `no_tool_system_prompt()` | 0 | no |
| 2 | rules only | `FencedProtocol.system_prompt()` | 0 | yes |
| 3 | few-shot | `FencedProtocol.system_prompt()` | 4 math / 2 code | yes |

Assembled identically, differing only in the two middle slots:

```python
messages = (
    [{"role": "system", "content": <system prompt>}]
    + <demonstration turns>          # [] for settings 1 and 2
    + [{"role": "user", "content": example.prompt()}]
)
```

---

## What the tool actually is

**One tool serves both domains** — a Python sandbox reached through
`<python>...</python>`, with output returned as `<result>...</result>`. For math
the model computes the answer; for code it defines the candidate function and may
exercise it. Same executor, same protocol, same `SandboxClient`.

The asymmetry is in *reward*, not tooling: math grades an extracted string against
a gold answer, code runs hidden unit tests against the extracted function. Those
tests also execute in the sandbox, but **after** the rollout ends — their output
never re-enters the model's context, so there is no test-failure-driven repair
loop. Showing tests would make hardcoding the optimization target.

### How the model uses it (base model, few-shot setting)

Measured over every `<python>` block in the dumped rollouts:

| benchmark | rollouts | tool calls | defines a fn | prints something | uses `assert` | defines but never calls it |
|---|---|---|---|---|---|---|
| GSM8K | 1319 | 1314 | 0% | 96% | 0% | 0% |
| MATH-500 | 500 | 339 | 4% | 95% | 0% | 0% |
| HumanEval | 164 | 159 | 98% | 45% | 0% | 55% |
| MBPP | 500 | 503 | 100% | 79% | 0% | 21% |

**Math and code use the tool differently.** On GSM8K essentially every call is a
straight computation — 0% define a function, 96% print. That is a calculator, and
the model uses it as one.

**On code, over half the calls return nothing usable.** HumanEval: 55% define a
function and never invoke it. The harness executes every block — verified, all 88
such blocks ran and came back `[no output]` — but executing a bare `def` produces
no stdout, so the model learns nothing from its own tool call:

```
<python>
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    numbers.sort()
    ...
</python>
<result>
[no output]          <- executed successfully; a def simply prints nothing
</result>
```

The model is using the interpreter as a place to write the answer down rather than
as something to learn from. Note MBPP differs sharply — 79% of its calls print --
which is consistent with its plain-English prompts inviting a worked example,
where HumanEval's signature-completion framing invites just filling in the body.

**No call anywhere uses `assert` — 0 of 2,315.** The model never states an expected
result and checks it. Combined with a separate measurement — 40 rollouts received a
tool error, 1 retried, 0 recovered — the pattern is a model that emits the syntax
of tool use without the semantics.

This is the likeliest reason the tool gives no lift on code (MBPP 37.2 with tool
vs 38.0 without): an interpreter's value is the feedback loop, and the model is not
running one. It also explains rollouts that declare "Correct implementation" after
receiving `[no output]` — there was nothing to be correct about.

---

## Why `\\boxed{}`

`<answer></answer>` reads as the tidier choice: structurally consistent with
`<python>` and `<solution>`, no brace matching. It was implemented, measured, and
reverted.

| GSM8K, no-tool control | `\\boxed{}` | `<answer>` |
|---|---|---|
| strict accuracy | 60.3% | **6.2%** |
| answer rate | 82.5% | **9.9%** |
| lenient accuracy | 71.3% | 60.8% |

Lenient accuracy barely moved, so the model solved just as well and simply would
not emit the tag. Qwen was pretrained on enormous amounts of `\\boxed{}` — it is
the MATH convention — and has no prior for `<answer>`. Only the settings carrying
demonstrations learned it (70.5%, 82.6%), so the switch relocated the format bias
from "settings that reason in prose" to "settings that demonstrate a format"
rather than removing it.

**Extraction still accepts `<answer>`**, which costs nothing and keeps rollouts
dumped under that prompt gradeable.

---

## Setting 1 — no tool

Control arm. No sandbox; the engine is built with `max_tool_calls=0`, so decoding
is identical and only the affordance differs.

**Math**

```
You are solving a math problem. Reason step by step.

Rules:
- Work carefully; you have no calculator and no code execution.
- When you have the answer, state it as \boxed{ANSWER} and stop.
```

**Code**

```
You are solving a programming problem.

Rules:
- Write the function with EXACTLY the signature given in the problem.
- You cannot run code, so reason about correctness carefully.
- Give the final function inside <solution></solution> tags, including
  the complete function definition and any imports it needs.
```

### Code paths

| what | where |
|---|---|
| system prompt | `src/rltool/tools/protocol.py:444` — `no_tool_system_prompt()` |
| answer rule (shared) | `protocol.py:127` — `ToolProtocol._answer_rule()` |
| selected | `src/rltool/eval/harness.py:129` — the `use_tool=False` branch |
| demos suppressed | `harness.py:134` |
| zero tool budget | `harness.py:143` — `rollout()` |
| CLI | `run_eval.py:99` — `--arms no-tool` |

---

## Setting 2 — rules only

Prose description of the tool-call format, no demonstration. Measured
**0.04 calls/rollout on GSM8K, 0.00 on both code benchmarks** — close to a null
condition, though not free: on HumanEval it scored 36.6 against no-tool's 58.5
with zero tool calls.

**Math**

```
You solve math problems by writing Python. Do not reason at length in prose -- write code, read the result, answer.

- Compute with the tool rather than in your head. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- ALWAYS end your reply with \boxed{ANSWER}, even if you have already stated the
  answer in words. An answer not inside \boxed{} does not count.
- At most 3 tool calls.

To run Python, emit exactly:

<python>
import sympy
print(sympy.simplify('(x**2 - 1)/(x - 1)'))
</python>

Execution stops at </python>. You will then receive:

<result>
x + 1
</result>

Continue reasoning after the result arrives.
```

**Code**

```
You solve programming problems by writing and testing Python. Do not reason at length in prose -- write code, test it, answer.

- Use EXACTLY the signature given in the problem.
- Test your implementation with the tool before answering. There is no network and
  no access to the grading tests.
- Finish with the complete function inside <solution></solution> tags.
- At most 3 tool calls.

To run Python, emit exactly:

<python>
import sympy
print(sympy.simplify('(x**2 - 1)/(x - 1)'))
</python>

Execution stops at </python>. You will then receive:

<result>
x + 1
</result>

Continue reasoning after the result arrives.
```

### Code paths

| what | where |
|---|---|
| system prompt | `protocol.py:241` — `FencedProtocol.system_prompt()` |
| rules text | `protocol.py:171` `_MATH_RULES` / `:180` `_CODE_RULES` |
| empty demos | `protocol.py:269` — returns `[]` when `few_shot=False` |
| constructed | `protocol.py:558` — `get_protocol(..., few_shot=False)` |
| CLI / config | `run_eval.py:122` `--no-few-shot` · `configs/*.yaml` `few_shot: false` |

---

## Setting 3 — few-shot

Same system prompts, plus worked examples as **conversation turns**. Raises tool
use from ~0.04 to ~0.99 calls/rollout.

Each assistant turn carries the call, the result **and** the answer in one message,
mirroring how the rollout loop assembles a sequence — tool output is appended
inline to the ongoing completion, not delivered as a separate turn. A demo shaped
otherwise teaches a format the loop never produces.

### Math demonstration (4 turns)

```
--- user ---
A shop sells pens for $3 each. I buy 17 pens and pay with a $60 note. How much change do I get?

--- assistant ---
<python>
total = 17 * 3
change = 60 - total
print(total, change)
</python>
<result>
51 9
</result>
The pens cost $51, so the change is \boxed{9}.

--- user ---
A recipe uses 5 cups of flour for 2 loaves. How many cups are needed for 6 loaves?

--- assistant ---
<python>
per_loaf = 5 / 2
print(per_loaf * 6)
</python>
<result>
15.0
</result>
That is 15 cups, so the answer is \boxed{15}.
```

### Code demonstration (2 turns)

```
--- user ---
Return the second largest distinct value in a list.

Implement exactly this function:

```python
def second_largest(nums):
```

--- assistant ---
<python>
def second_largest(nums):
    u = sorted(set(nums), reverse=True)
    return u[1] if len(u) > 1 else None
print(second_largest([4, 1, 4, 9, 9]), second_largest([2]))
</python>
<result>
4 None
</result>
Correct on both cases.
<solution>
def second_largest(nums):
    u = sorted(set(nums), reverse=True)
    return u[1] if len(u) > 1 else None
</solution>
```

### Code paths

| what | where |
|---|---|
| system prompt | `protocol.py:241` |
| demonstrations | `protocol.py:269` — `few_shot_messages()` |
| wrapper helper | `protocol.py:131` — `ToolProtocol._wrap()` |
| reason-first variant | `protocol.py:200` / `:211`, via `--reason-first` or `reason_first: true` |
| constructed | `protocol.py:558` — defaults |

**Injected at three sites, which must stay in sync or train and eval diverge:**

| file | line | used by |
|---|---|---|
| `src/rltool/eval/harness.py` | 135 | evaluation |
| `src/rltool/train/rollout_adapter.py` | 142 | GRPO training |
| `src/rltool/tools/loop.py` | 147 | standalone rollouts |

---

## Answer extraction

Shared by evaluation and the training reward — `train/grpo.py:62` calls
`protocol.extract_answer`, so there is no second grading path to drift.

```
strict   1. \boxed{...}                    what the prompt requests
         2. <answer>...</answer>            costless; keeps older dumps gradeable
lenient  3. "the answer is X" / last $…$ span / last number
         4. (code) last executed <python> block defining a function
```

| what | where |
|---|---|
| entry point | `protocol.py:165` — `ToolProtocol.extract_answer()` |
| both wrappers | `protocol.py:72` — `extract_final_answer()` |
| prose salvage | `protocol.py:~100` — `extract_stated_answer()` |
| code answers | `protocol.py:110` — `extract_code_block()` |
| both gradings, one pass | `eval/harness.py:283` — `evaluate()` |
| CLI | `run_eval.py:118` — `--lenient` |

Step 3 exists because taking the last *number* is wrong for symbolic answers:
`"The answer is $6 + 9i$."` gave `9`, and `"the answer is p - q"` gave nothing.

---

## Reproducing

```bash
# 1. no tool
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms no-tool --benchmarks math500 --out results/no_tool.json --seed 0

# 2. rules only
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms tool --no-few-shot --benchmarks math500 --out results/rules.json --seed 0

# 3. few-shot (default)
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms tool --benchmarks math500 --out results/few_shot.json --seed 0
```

`--dump-rollouts DIR` writes full trajectories with per-question verdicts;
`--lenient` adds the diagnostic fallbacks; `--reason-first` swaps in the
reason-before-computing variant.

Training reads the same knobs from `configs/grpo_1.5b.yaml`
(`protocol`, `few_shot`, `reason_first`, `max_tool_calls`) and records the
resolved prompt in `run_config.json`.

## Regenerating this file

```python
from rltool.tools.protocol import get_protocol, no_tool_system_prompt
print(no_tool_system_prompt("math"))                                  # setting 1
print(get_protocol("fenced", few_shot=False).system_prompt("math"))   # setting 2
print(get_protocol("fenced").few_shot_messages("math"))               # setting 3
```
