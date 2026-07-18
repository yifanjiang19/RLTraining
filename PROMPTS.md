# Prompt settings

Three prompt configurations were measured on the same base model. This file gives
the exact text of each, how the message list is assembled, and where each piece
lives in the code.

Everything below is **rendered from the code**, not transcribed — regenerate with
the snippet at the end if the prompts change.

## Summary

| # | Setting | System prompt | Demo turns | Tool available | GSM8K strict / lenient | tool calls/rollout |
|---|---|---|---|---|---|---|
| 1 | no tool | `no_tool_system_prompt()` | 0 | no | 59.7% / **72.0%** | 0.00 |
| 2 | rules only | `FencedProtocol.system_prompt()` | 0 | yes | 33.7% / **58.0%** | 0.05 |
| 3 | few-shot | `FencedProtocol.system_prompt()` | 4 (math) / 2 (code) | yes | 25.6% / **56.3%** | 0.99 |

All three share the same decoding path, same seed, same sandbox, same answer
extractor. **Only the messages before the user's question differ.**

---

## How a prompt is assembled

Every setting builds the same three-part message list and tokenizes it with the
model's chat template:

```python
messages = (
    [{"role": "system", "content": <system prompt>}]
    + <demonstration turns>          # [] for settings 1 and 2
    + [{"role": "user", "content": example.prompt()}]
)
prompt_ids = apply_chat_template_ids(tokenizer, messages)
```

The `<system prompt>` and `<demonstration turns>` slots are what the three
settings vary.

**Assembly happens in three places, which must stay in sync or train/eval prompts
diverge:**

| File | Line | Used by |
|---|---|---|
| `src/rltool/eval/harness.py` | 98–107 | evaluation (both arms) |
| `src/rltool/train/rollout_adapter.py` | 141–148 | GRPO training rollouts |
| `src/rltool/tools/loop.py` | 145–151 | standalone rollouts |

`src/rltool/tools/chat.py:21` (`to_token_ids`) normalises the tokenizer's return
value — transformers 5.x returns a `BatchEncoding`, not `list[int]`.

---

## Setting 1 — no tool

The control arm. No sandbox is offered and the rollout engine is constructed with
`max_tool_calls=0`, so the decoding path is identical and only the affordance
differs.

**Code:** `src/rltool/tools/protocol.py:310` — `no_tool_system_prompt(task_type)`
**Selected by:** `run_eval --arms no-tool`; in the harness,
`harness.py:98` picks this branch when `use_tool=False`.

System prompt (math):

```
You are solving a math problem. Reason step by step.

Rules:
- Work carefully; you have no calculator and no code execution.
- When you have the answer, state it as \boxed{ANSWER} and stop.
```

System prompt (code):

```
You are solving a programming problem.

Rules:
- Write the function with EXACTLY the signature given in the problem.
- You cannot run code, so reason about correctness carefully.
- Give the final function inside <solution></solution> tags, including
  the complete function definition and any imports it needs.
```

Note the answer formats (`\boxed{}`, `<solution>`) are **byte-identical** to the
tool settings. That is deliberate: the same extractor grades all arms, so the
comparison measures tool access rather than prompt wording.

**Demonstration turns:** none. `harness.py:103` gates shots on `use_tool`, so the
no-tool arm never receives them — otherwise the tool/no-tool contrast would be
confounded with a few-shot effect.

---

## Setting 2 — rules only

Describes the tool-call format in prose. This is the configuration that produced
**0.05 tool calls per rollout** on GSM8K: the model largely ignored the
instructions and fell into its trained verbose chain-of-thought.

**Code:** `src/rltool/tools/protocol.py:139` — `FencedProtocol.system_prompt()`,
built from `_MATH_RULES` (line 107) / `_CODE_RULES` (line 117) plus the format
block.
**Selected by:** `run_eval --arms tool --no-few-shot`
(`run_eval.py:63`), which constructs the protocol with `few_shot=False`
(`protocol.py:340`, `get_protocol(..., few_shot=False)`).

System prompt (math):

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

System prompt (code):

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

**Demonstration turns:** none — `few_shot_messages()` returns `[]` when
`few_shot=False` (`protocol.py:163`). Verified: `len(...) == 0`.

---

## Setting 3 — few-shot

Identical system prompt to setting 2, plus worked examples inserted **as
conversation turns** between the system message and the real question. This is
what raised tool use from 0.05 to 0.99 calls per rollout.

**Code:** `src/rltool/tools/protocol.py:162` — `FencedProtocol.few_shot_messages()`
**Selected by:** the default (`few_shot=True`); `run_eval --arms tool` with no
extra flag.

### The critical detail

Each demonstration's assistant turn contains the tool call, the result **and** the
final answer in **one message**. That mirrors exactly how the rollout loop
assembles a sequence: tool output is appended inline to the ongoing completion
(`src/rltool/tools/loop.py:218`), not delivered as a separate turn. A demo shaped
any other way would teach a format the loop never produces.

### Math demonstration (4 turns)

```
{"role": "user", "content":
    A shop sells pens for $3 each. I buy 17 pens and pay with a $60 note. How much change do I get?
}
{"role": "assistant", "content":
    <python>
    total = 17 * 3
    change = 60 - total
    print(total, change)
    </python>
    <result>
    51 9
    </result>
    The pens cost $51, so the change is \boxed{9}.
}
{"role": "user", "content":
    A recipe uses 5 cups of flour for 2 loaves. How many cups are needed for 6 loaves?
}
{"role": "assistant", "content":
    <python>
    per_loaf = 5 / 2
    print(per_loaf * 6)
    </python>
    <result>
    15.0
    </result>
    That is 15 cups, so the answer is \boxed{15}.
}
```

The second exemplar exists because of a measurement: with only the first, the
model reliably called the tool but then answered in prose — "the total is 3.0,
which is 3 bolts" — scoring zero on a correct solution. The second shows a float
result being cleaned up and boxed anyway.

### Code demonstration (2 turns)

```
{"role": "user", "content":
    Return the second largest distinct value in a list.
    
    Implement exactly this function:
    
    ```python
    def second_largest(nums):
    ```
}
{"role": "assistant", "content":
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
}
```

---

---

## Measured results — strict vs lenient grading

Base model (`Qwen2.5-1.5B-Instruct`), held-out test sets at full size
(GSM8K 1319, MATH-500 500, HumanEval 164, MBPP 500), temperature 0, seed 0,
fixed sandbox. **Strict** requires `\boxed{}` / `<solution>`; **lenient** falls
back to the last computed number (math) or the last executed `<python>` block
defining a function (code).

| setting | metric | GSM8K | MATH-500 | HumanEval | MBPP |
| --- | --- | --- | --- | --- | --- |
| **no tool** | strict | 59.7 | 49.0 | 56.7 | 38.0 |
|  | lenient | **72.0** | **54.2** | **55.5** | **38.6** |
|  | gap | +12.4 | +5.2 | -1.2 | +0.6 |
| **rules only** | strict | 33.7 | 39.4 | 36.0 | 38.0 |
|  | lenient | **58.0** | **43.6** | **34.8** | **38.0** |
|  | gap | +24.3 | +4.2 | -1.2 | +0.0 |
| **few-shot** | strict | 25.6 | 32.0 | 36.6 | 37.2 |
|  | lenient | **56.3** | **39.2** | **42.1** | **38.6** |
|  | gap | +30.7 | +7.2 | +5.5 | +1.4 |

Strict answer rate — the fraction producing any parseable answer, which is what
the gap above is made of:

| setting | GSM8K | MATH-500 | HumanEval | MBPP |
| --- | --- | --- | --- | --- |
| no tool | 82.1% | 83.8% | 100.0% | 99.2% |
| rules only | 56.0% | 74.0% | 87.8% | 99.2% |
| few-shot | 44.5% | 67.8% | 79.3% | 97.4% |

### Reading this

**Most of the spread between settings is formatting, not capability.** Under
strict grading GSM8K spans 25.6–59.7 across the three settings, a 34-point range.
Under lenient grading it spans 56.3–72.0, a 16-point range. More than half of the
apparent difference between prompt settings was the model failing to wrap an
answer it had already computed.

**The ordering survives.** No-tool still leads on every benchmark under lenient
grading, so the tool does cost this model something real — roughly 16 points on
GSM8K, not the 34 that strict grading implied.

**MBPP barely moves** (+0.0 to +1.4). Its strict answer rate was already 97–99%,
so there was no formatting deficit to recover; its low scores are genuine
capability limits.

**Why the few-shot setting has the largest gap** (+30.7 on GSM8K): reading the
rollouts shows the model reproducing the demonstration's narration and stopping
one step early. On code it emits `<python>`, runs it, writes
"Correct on both cases." — a phrase lifted verbatim from the demo — and stops
without `<solution>`. On math it computes the number and states it in prose
without `\boxed{}`. The demonstration taught the prefix but not the terminator.

### Which to use as the RL baseline

**Lenient.** A baseline should measure what the model can solve, not how well it
guesses an output convention it was never going to follow zero-shot. A strict
baseline understates capability and inflates every downstream training delta:
measured strictly the RL gain on GSM8K is +42.7, measured leniently it is +11.9,
and the difference is the policy learning the output contract.

Both are reported rather than one replacing the other. Strict is a lower bound;
lenient is an upper bound (last-number matching occasionally credits a wrong
answer, and the code fallback grades a block the model never committed to as its
solution). The truth is bracketed between them, and the gap is itself the
format-compliance measurement.

### Caveat: run-to-run variance

The strict and lenient numbers come from separate vLLM processes. Even at
temperature 0 with the same seed, **50 of 164 HumanEval generations differed in
length between runs** — batched kernel reductions are not bitwise deterministic.
This is why two of the HumanEval gaps are slightly negative, which is impossible
under lenient grading alone (it can only add extractions). Treat differences
under about ±2 points on HumanEval as noise; the computed minimum detectable
effect there is ±10.8 points.

---

## Reproducing each setting

```bash
# 1. no tool
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms no-tool --out results/no_tool.json --seed 0

# 2. rules only
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms tool --no-few-shot --out results/base_rulesonly.json --seed 0

# 3. few-shot (default)
python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
    --arms tool --out results/base.json --seed 0
```

Training always uses setting 3 (`rollout_adapter.py:145`).

## Regenerating this file

```python
from rltool.tools.protocol import get_protocol, no_tool_system_prompt
print(no_tool_system_prompt("math"))                       # setting 1
print(get_protocol("fenced", few_shot=False).system_prompt("math"))   # setting 2
print(get_protocol("fenced").few_shot_messages("math"))    # setting 3 demo turns
```
