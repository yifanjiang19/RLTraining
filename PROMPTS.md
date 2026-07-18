# Prompt settings

Three prompt configurations were measured on the same base model. This file gives
the exact text of each, how the message list is assembled, and where each piece
lives in the code.

Everything below is **rendered from the code**, not transcribed — regenerate with
the snippet at the end if the prompts change.

## Summary

| # | Setting | System prompt | Demo turns | Tool available | GSM8K | tool calls/rollout |
|---|---|---|---|---|---|---|
| 1 | no tool | `no_tool_system_prompt()` | 0 | no | 59.7% | 0.00 |
| 2 | rules only | `FencedProtocol.system_prompt()` | 0 | yes | 33.7% | 0.05 |
| 3 | few-shot | `FencedProtocol.system_prompt()` | 4 (math) / 2 (code) | yes | 25.6% | 0.99 |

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
