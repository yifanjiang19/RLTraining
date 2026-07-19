# The `adaptive-tool` prompt

A fifth math prompt setting, alongside `no tool`, `rules only`, `few-shot` and
`reason-first` (documented in [`new_prompt.md`](new_prompt.md) and
[`PROMPTS.md`](PROMPTS.md)). It instructs and demonstrates calling Python **only
when the arithmetic warrants it**, instead of always.

**Math only.** The `adaptive` flag never touches code — see
[Why code is excluded](#why-code-is-excluded). A separate flag, `code_no_tool`,
handles the code half; `configs/grpo_1.5b_bigbatch_perdomain.yaml` sets both, so
one run can carry a different prompt per domain.

---

## Why this exists

Not a design preference. Tool calls per rollout fell monotonically across every
checkpoint of run `20260719_052327Z` while math accuracy rose
([`progress_23_49.md`](progress_23_49.md)):

| benchmark | base | ck40 | ck50 | ck60 | ck70 |
|---|---|---|---|---|---|
| GSM8K | 0.99 | 0.82 | 0.67 | 0.51 | **0.35** |
| MATH-500 | 0.67 | 0.35 | 0.29 | 0.20 | **0.13** |

Over the same span GSM8K went 26.8 → 73.5 and MATH-500 31.8 → 56.0. **GRPO
discovered a gating policy on its own**: answer directly, reach for Python only
when the arithmetic is beyond doing in your head.

This prompt states that policy up front rather than making 40+ GRPO steps
rediscover it. Whether it can be induced by prompting alone is the open question
in [`TODO.md`](TODO.md) §1 — if it works zero-shot on the base model, RL was
spending most of its budget learning something a prompt could have supplied.

---

## The exact prompt

### System prompt (math, `adaptive=True`)

Rendered verbatim from `get_protocol("fenced", adaptive=True).system_prompt("math")`:

```
You solve math problems, using Python only when the arithmetic warrants it.

- Decide first whether you need the tool. If the arithmetic is a step or two you
  can do reliably in your head, just do it and answer.
- Call Python when the work is genuinely error-prone: several chained operations,
  fractions or decimals that do not divide cleanly, powers or roots, numbers large
  enough to slip on, or anything symbolic. `sympy`, `math`, `fractions` are
  available. There is no network.
- `print(...)` anything you want to see.
- A wrong answer computed in your head costs exactly as much as a wrong answer from
  the tool. When in doubt, use the tool.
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

Three deliberate choices in the rule text:

**Concrete triggers, not "when complex".** Judging complexity is exactly the
metacognition a 1.5B model lacks, so the rule names observable properties —
chained operations, awkward decimals, powers or roots, large numbers, symbolic
work — rather than asking for a self-assessment.

**An explicit asymmetry line.** *"A wrong answer computed in your head costs
exactly as much as a wrong answer from the tool. When in doubt, use the tool."*
Without it the gate can collapse to never, which is the failure mode this prompt
would otherwise create — and the rules-only setting already showed this model will
happily drop to 0.04 tool calls per rollout.

**The `\boxed{}` line is unchanged** from every other math prompt. LEARNING.md L33:
a new prompt path is a new place for the wrapper to drift out of step with the
extractor. A test asserts every adaptive demo still round-trips through
`extract_final_answer`.

### Demonstration turns

Two demos that **disagree with each other on purpose**. This is the load-bearing
part: LEARNING.md L4 records that prose rules lose to a strong prior while a worked
trajectory competes with it — and the standard math demos *both* call the tool,
which is precisely why they teach unconditional use. Rules alone would have fought
them and lost.

**Demo 1 — answers directly, no tool:**

```
user:      Tom has 4 boxes with 6 apples in each. How many apples does he have?

assistant: 4 boxes of 6 is 24 -- simple enough to do directly, so no tool needed.
           The answer is \boxed{24}.
```

**Demo 2 — calls the tool:**

```
user:      A loan of $2400 is repaid in 7 equal monthly instalments plus a final
           payment of $185.50. If each instalment is $316.35, how much was
           overpaid?

assistant: Several decimal multiplications -- error-prone to do in my head, so I
           will compute it.
           <python>
           paid = 7 * 316.35 + 185.50
           print(paid, paid - 2400)
           </python>
           <result>
           2399.95 -0.05000000000018190
           </result>
           The total paid is $2399.95, which is $0.05 short rather than over.
           The answer is \boxed{0}.
```

**The direct demo is first, deliberately.** It is the one that has to overcome the
model's habit; putting it second would let the tool-calling example set the
pattern.

Each assistant turn opens by *naming the decision* ("simple enough to do
directly", "error-prone to do in my head") so the gating step is visible in the
trajectory rather than implicit in the outcome.

Both demos are a **single assistant turn** containing the call, the result and the
answer — because that is exactly how `ToolRolloutEngine` assembles the sequence.
Tool output is appended inline to the ongoing completion, not delivered as a
separate turn. A demo in any other shape would teach a format the loop never
produces.

---

## Why code is excluded

`system_prompt("code")` and `few_shot_messages("code")` are unchanged, asserted by
`test_math_rules_change_but_code_rules_do_not` and `test_code_demos_are_untouched`.

Two reasons:

- **The dominant code failure is already under-execution.** 55% of HumanEval tool
  calls define a function and never invoke it
  ([`progress_20_00.md`](progress_20_00.md) §1). A prompt that encourages skipping
  the tool would make that worse.
- **Code tool use never declined.** It sat at ~1.00 across every checkpoint while
  math fell to 0.35. There is no observed behaviour here for the prompt to
  formalise.

That said, code *does* want a different prompt — just not a gated one. Measured
with the EvalPlus prompt, HumanEval / MBPP strict:

| model | code prompt | HumanEval | MBPP |
|---|---|---|---|
| ck70 | few-shot / tool | 55.5 | 46.4 |
| ck70 | **no-tool** | **57.3** | **49.4** |
| base | **no-tool** | **59.8** | 48.8 |

The tool prompt handicaps code outright: tokens go to calls the model uses badly
and it often never emits `<solution>`. Note the base model beats the trained
checkpoint on HumanEval under this prompt. That is handled by the separate
`code_no_tool` flag (`protocol.py`, `FencedProtocol.__init__`), not by `adaptive`.

---

## Code paths

| piece | location |
|---|---|
| rule text | `src/rltool/tools/protocol.py:355` — `_MATH_RULES_ADAPTIVE` |
| rule selection | `src/rltool/tools/protocol.py:444` — in `FencedProtocol.system_prompt` |
| demonstrations | `src/rltool/tools/protocol.py:480` — in `FencedProtocol.few_shot_messages` |
| flag stored | `src/rltool/tools/protocol.py:440` — `self.adaptive = adaptive` |
| constructor | `src/rltool/tools/protocol.py:420` (`FencedProtocol`), `:621` (`JSONProtocol`) |
| factory | `src/rltool/tools/protocol.py:725` — `get_protocol(..., adaptive=False)` |
| eval flag | `src/rltool/eval/run_eval.py:118` — `--adaptive-tool`; passed at `:151`, recorded at `:166` |
| training config | `src/rltool/train/grpo.py:234` — `adaptive_tool:`; recorded in `run_config.json` at `:305` |
| code counterpart | `src/rltool/tools/protocol.py` — `code_no_tool`; `--code-no-tool` in `run_eval.py`, `code_no_tool:` in a config |
| tests | `tests/test_protocol.py` — `TestAdaptiveToolPrompt`, 7 tests |

### Precedence

`reason_first` wins if both are set — the two prescribe conflicting first moves
("state the relationship, then compute" vs "decide whether you need the tool").
Asserted by `test_reason_first_takes_precedence`.

### Usage

```bash
# eval, math only
python -m rltool.eval.run_eval --model <ckpt> --benchmarks gsm8k,math500 \
    --arms tool --adaptive-tool --out results/adaptive.json

# eval, both domains as the per-domain config runs them
python -m rltool.eval.run_eval --model <ckpt> \
    --benchmarks gsm8k,math500,humaneval,mbpp --arms tool \
    --adaptive-tool --code-no-tool --repair-turns 5 --out results/perdomain.json

# training
bash scripts/03_train_grpo.sh --config configs/grpo_1.5b_bigbatch_perdomain.yaml
```

---

## Measured

### Base model, math, adaptive prompt alone

`Qwen2.5-1.5B-Instruct`, tool arm, temperature 0, seed 0.
Source: `results/ck50/base_adaptive.json`.

| prompt | GSM8K strict | MATH-500 strict | GSM8K tools/rollout |
|---|---|---|---|
| no tool | **60.3** | **52.0** | 0.00 |
| rules only | 34.8 | 40.4 | 0.04 |
| few-shot | 26.7 | 31.2 | 0.99 |
| reason-first | 41.2 | 29.2 | 0.95 |
| **adaptive** | **50.6** | 31.6 | **0.56** |

**The gate works.** 0.56 calls per GSM8K rollout, against 0.99 for few-shot and
0.04 for rules-only — the first prompt in this project to produce genuinely
partial tool use rather than all-or-nothing. Answer rate holds at 96.4% against
few-shot's 45.2%, so the gating does not cost the output contract.

**On GSM8K it nearly doubles few-shot**, 26.7 -> 50.6. It remains 9.7 below simply
not offering the tool at all.

**But the gate is not difficulty-aware.** Cross-tabulating tool use against
correctness on the same rollouts:

| benchmark | called tool | its accuracy | did not call | its accuracy |
|---|---|---|---|---|
| GSM8K | 718 | 51.3% | 601 | 49.8% |
| MATH-500 | 216 | 37.5% | 284 | 27.1% |

On GSM8K the two groups are within 1.5 points -- the model is splitting problems
roughly at random with respect to whether the tool helps. That answers
[`TODO.md`](TODO.md) §1 for this prompt: **the gate fires, but not on difficulty.**

MATH-500's 10.4-point spread is more suggestive, but it cannot be separated from
the alternative reading -- that harder problems are also the ones it gives up on
without the tool.

### Base model, all four benchmarks, per-domain config

The settings in `configs/grpo_1.5b_bigbatch_perdomain.yaml`: adaptive prompt for
math, no-tool prompt for code, `--repair-turns 5`, **no** EvalPlus prompt.
Source: `results/ck50/base_perdomain.json`. This is the baseline the run must beat.

| benchmark | strict | lenient | tools/rollout | answer rate |
|---|---|---|---|---|
| GSM8K | 50.5 | 52.0 | 0.56 | 96.4% |
| MATH-500 | 31.2 | 32.6 | 0.56 | 84.0% |
| HumanEval | **59.1** | 59.1 | 0.00 | 100.0% |
| MBPP | 38.4 | 38.4 | 0.00 | 99.4% |

Three things this exposes:

**MBPP is 38.4 here against 48.8 with the EvalPlus prompt.** That ~10-point gap is
the single largest lever on MBPP -- larger than anything training has moved it.
The config does not set `evalplus_prompt`, so the run would train and be judged
under the weaker condition. HumanEval barely notices (59.1 vs 59.8) because its
prompts already carry a signature and docstring.

**Repair at 5 turns costs 8x on MBPP and recovers almost nothing.** 102 seconds
against ~12s at repair=0, mean length 464 tokens, and 278 of 500 rollouts burned
all five turns:

| benchmark | reached 5 turns | failed public test | recovered | truncated (`finish=length`) |
|---|---|---|---|---|
| HumanEval | 39 / 164 | 36 | 2 | 1 |
| MBPP | 278 / 500 | 276 | 2 | 6 |

4 recoveries in 312 failures. The truncated rollouts are a second-order cost: a
rollout that hits the 1024-token cap mid-repair scores zero, so the extra turns
can actively lose points.

**Math tool use holds at 0.56 on both benchmarks**, the adaptive gate behaving as
designed and stable across two very different math distributions.

---

## Still unmeasured

- **The adaptive prompt as a TRAINING prompt.** Every number above is the frozen
  base model. The bet behind the config is that RL sharpens an existing partial
  gate (0.56) more easily than it builds one from 0.99 -- untested, and it is the
  whole reason the prompt exists.
- **Whether a trained checkpoint's gate becomes difficulty-aware.** The base
  model's does not. If training makes tool use track difficulty, that is the
  result worth reporting; if it just pushes the rate lower, it is the same
  abandonment already seen from 0.99 -> 0.35 without any prompt help.

Prompt changes on this model have a poor track record, and the priors are not
encouraging:

- `reason-first` helped GSM8K strict (+14.4) but hurt MATH-500 and HumanEval.
- The EvalPlus prompt helped trained checkpoints (+4.0 MBPP) and *hurt* the base
  model (-4.2 MBPP, answer rate 97.4% -> 82.6%).
- `rules only` produced 0.04 tool calls per GSM8K rollout -- this model will drop
  the tool entirely given the slightest licence, which is the specific risk the
  "when in doubt, use the tool" line exists to counter.
