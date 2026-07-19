# Learning log

Lessons from building this pipeline, one per entry. Each has: what happened, why,
what to do, and where the resulting code lives.

`path:line` references are as of the commit that added the entry and will drift —
search for the named symbol if a number no longer matches.

## Index

| # | Lesson | Area |
|---|---|---|
| L1 | Name which column gates the decision before the numbers arrive | Measurement |
| L2 | Read raw model output before editing a prompt | Measurement |
| L3 | Keep "produced an answer" separate from "produced a correct answer" | Measurement |
| L4 | Prose rules lose to a strong prior; a demonstration competes with it | Prompting |
| L5 | A few-shot demo must match the exact sequence your loop builds | Prompting |
| L6 | JSON tool-call format taxes small models heavily | Prompting |
| L7 | A curated dataset split is a claim, not a guarantee | Data |
| L8 | Check the *shape* of the data, not just its domain | Data |
| L9 | n=1 justifies a hypothesis, not a conclusion | Data |
| L10 | `NaN` is truthy, and parquet turns `None` into `NaN` | Python |
| L11 | Test the heterogeneous case, not one homogeneous case of each | Testing |
| L12 | `except BaseException` swallows your own control flow | Python |
| L13 | `.format()` collides with literal braces in templates | Python |
| L14 | Normalise library return types at one boundary | Python |
| L15 | Validate shape contracts in Python before tensors reach CUDA | Debugging |
| L16 | Async CUDA errors surface at the next sync point, not at the fault | Debugging |
| L17 | Don't trust a monitor tailing a file that gets overwritten | Debugging |
| L18 | `os._exit()` fixes a hang and creates a worse bug | Infrastructure |
| L19 | `pkill -f PATTERN` matches the shell that runs it | Infrastructure |
| L20 | An absolute-path interpreter is not an activated environment | Infrastructure |
| L21 | asyncio primitives bind to the loop that created them | Infrastructure |
| L22 | `RLIMIT_NPROC` is per-uid, not per-process | Infrastructure |
| L23 | systemd hardening hides your own code too | Infrastructure |
| L24 | Test that the sandbox *works*, not only that it fails safely | Testing |
| L25 | A system prompt's claims about its environment are an executable contract | Testing |
| L26 | Write adversarial tests for the reward function | Testing |
| L27 | In RL, the dangerous bugs produce plausible curves | RL |
| L28 | Instrument the quantities that would reveal silent corruption | RL |
| L29 | Every go/no-go gate needs a prepared branch | Method |
| L30 | Decide statistical resolution before running, not after | Method |
| L31 | Don't bundle independent operations into one shell invocation | Method |
| L32 | Derive process liveness from an authoritative source, not a name match | Debugging |
| L33 | After a string-replacement edit, grep for siblings you did not change | Method |

---

## Measurement

### L1 — Name which column gates the decision before the numbers arrive

Three prompt configurations of the same *untrained* model, n=100 each:

| config | GSM8K | HumanEval | tool calls/rollout |
|---|---|---|---|
| no-tool | **57%** | **67%** | 0.00 |
| tool, rules only | 39% | 40% | 0.12 |
| tool, + few-shot | 13% | 41% | 1.06 |

The instinct is to read accuracy and conclude few-shot was a mistake. But at that
stage the **`tool calls` column was the gate**. GRPO learns by sampling G attempts
per prompt and pushing toward the better ones; at 0.12 calls/rollout ~94% of
attempts never invoke the sandbox, so the tool dimension has no within-group
variance and RL cannot learn a behaviour it does not sample.

**Do:** before reading a results table, write down which decision it informs and
which column is load-bearing. "Is the model accurate?" and "can RL learn here?"
are answered by different columns, and the eye-catching one is often not the
gating one.

### L2 — Read raw model output before editing a prompt

This reversed the diagnosis twice.

*Round 1.* Rules-only prompting gave 6/100 tool calls. The aggregate said "it
won't use the tool." The completions said it never engaged with the instructions
at all and fell into its trained verbose chain-of-thought — a different problem
with a different fix.

*Round 2.* After few-shot, tool use hit 1.06 but GSM8K accuracy fell 39% → 13%.
The obvious read — "it calls the tool then stops" — was also wrong:

```
Q1 GOLD=3  →  <result>3.0</result>
              "The total number of bolts needed is 3.0, which is 3 bolts."
```

It solved the problem and scored zero for answering in prose without `\boxed{}`.
The trajectory was complete; the *extractor* failed.

**Do:** an aggregate tells you something moved, never what. Both times, ten
minutes of reading completions beat any amount of inference from numbers.

### L3 — Keep "produced an answer" separate from "produced a correct answer"

A drop in answer rate is a parsing or format regression; a drop in accuracy alone
is a reasoning regression. Conflating them hides which one you have — exactly the
confusion in L2 round 2.

**Where:** `src/rltool/eval/harness.py:71` — `EvalSummary.answer_rate`

---

## Prompting

### L4 — Prose rules lose to a strong prior; a demonstration competes with it

Rules-only prompting produced 0.12 tool calls per rollout on GSM8K and 0.00 on
HumanEval. Adding a worked example took those to 1.06 and 0.96.

The demonstration is **not** system-prompt text — it is injected as separate
conversation turns between the system message and the user message.

**Where:**
- `src/rltool/tools/protocol.py:224` — `FencedProtocol.few_shot_messages()`
- `src/rltool/tools/protocol.py:107`, `:116` — the shortened rule text
- injected at `eval/harness.py:103`, `train/rollout_adapter.py:135`,
  `tools/loop.py:136` — all three must stay in sync or train/eval prompts diverge

**Do:** at this scale, describing a format does not install it. Show a complete
episode — call, result, *and* final answer in the required format.

### L5 — A few-shot demo must match the exact sequence your loop builds

The demo's assistant turn holds the call, the result and the answer in **one
message**, because that is how the rollout loop assembles a sequence: tool output
is appended inline to the ongoing completion, not delivered as a separate turn
(`src/rltool/tools/loop.py:218`). A demo in any other shape teaches a format the
loop never produces.

**Still open:** one exemplar ending in `\boxed{9}` was not enough to hold the
answer format; a second exemplar showing a float result being cleaned and boxed
moved answer rate 24% → 38%, still short of the no-tool arm's 81%.

### L6 — JSON tool-call format taxes small models heavily

Head-to-head, n=100, zero-shot:

| protocol | GSM8K accuracy | answer rate |
|---|---|---|
| fenced `<python>` | 39.0% | 53% |
| JSON `<tool_call>` | 11.0% | **17%** |

One raw newline inside the code string invalidates the call; the model burns its
output on malformed JSON and never reaches an answer. Hypothesised, but far larger
than expected.

**Where:** `tests/test_protocol.py:108` pins the exact failure.

**Do:** measure it. The A/B cost one eval run per arm, and assumption in either
direction would have been wrong-sized.

---

## Data

### L7 — A curated dataset split is a claim, not a guarantee

`nlile/hendrycks-MATH-benchmark` ships 12,000 train / 500 test, the test split
being MATH-500. Decontamination found **105 8-gram overlaps** between train and
MATH-500, plus 3 exact matches elsewhere — 108 dropped.

**Where:** `src/rltool/data/decontaminate.py:67`, counts in `data/stats.json`

**Do:** run the decontamination and report the number. It is writeup material at 0
or at 108.

### L8 — Check the *shape* of the data, not just its domain

~90% of DeepCoder's training mass (measured over 700 sampled rows) is stdin/stdout
competitive programming, while HumanEval and MBPP are function-signature style.
That does not necessarily make the eval worse — it makes training reward climb
while the held-out number stays flat, which is expensive to diagnose late.

**Do:** sample actual rows. A card saying "coding problems with tests" covers both
conventions.

### L9 — n=1 justifies a hypothesis, not a conclusion

The first DeepCoder analysis rested on one sampled row per split and was stated far
too confidently. Re-measuring at n=700 supported the direction but corrected the
framing. A classifier bug in the same pass misread `lcbv5` because the key is
`testtype`, not `type`.

**Do:** when a quick classifier gives a suspiciously clean result, check its
buckets against a raw row.

---

## Python

### L10 — `NaN` is truthy, and parquet turns `None` into `NaN`

`if data.get("test_payload"):` passed a `NaN` float to `json.loads`:

```
TypeError: the JSON object must be str, bytes or bytearray, not float
```

**Where:** `src/rltool/data/schema.py:70` — `_clean()`, plus a type check rather
than a truthiness check

**Do:** never test a possibly-missing value for presence by truthiness when it may
have passed through pandas. `NaN`, `0` and `""` all misbehave, for different
reasons. Check the type you actually want.

### L11 — Test the heterogeneous case, not one homogeneous case of each

L10's bug was invisible to every eval run and all 125 tests at the time, because
the eval tables are single-domain — every row math, or every row code — so no
column is ever partly missing. Only the *combined* training table has math rows
(no payload) beside code rows (a payload), which is what creates the NaN.

**Where:** `tests/test_schema.py`

**Do:** when a schema serves two domains, test the mixed table. Data that is
homogeneous in every fixture but heterogeneous in production is a standing blind
spot.

### L12 — `except BaseException` swallows your own control flow

The code-reward harness signals its verdict with an `emit()` ending in
`sys.exit(0)`. Those calls sat inside a `try` whose `except BaseException` caught
the resulting `SystemExit` and re-emitted `harness_error`, overwriting the correct
verdict. **Every code reward silently returned an error.** The same trap then
recurred in a nested `try`.

**Where:** `src/rltool/rewards/code_reward.py:155` (explicit `except SystemExit:
raise`), `:144` (restructured so `emit()` sits outside the guarded block)

**Do:** prefer keeping exit-like calls outside the `try` — that version doesn't
recur when someone adds a branch.

### L13 — `.format()` collides with literal braces in templates

`"...state it as \\boxed{ANSWER}..."` through `.format(max_calls=3)` raises
`KeyError: 'ANSWER'`.

**Where:** `src/rltool/tools/protocol.py:107`; `tests/test_protocol.py:134`
asserts no placeholder survives rendering.

### L14 — Normalise library return types at one boundary

transformers 5.x changed `apply_chat_template(tokenize=True)` to return a
`BatchEncoding`, not `list[int]`. Passing it to vLLM fails with `TypeError: '>'
not supported between instances of 'str' and 'int'` deep in input validation —
because iterating a `BatchEncoding` yields its *string keys*.

**Where:** `src/rltool/tools/chat.py:21`; `tests/test_chat.py:56`

**Do:** normalise at one point, especially across a major version bump. Three call
sites would otherwise have drifted apart.

---

## Debugging

### L15 — Validate shape contracts in Python before tensors reach CUDA

A cheap `if len(a) != len(b): raise` converts a long async-assert hunt into an
immediate, local error message.

**Where:** `src/rltool/train/rollout_adapter.py:155`

### L16 — Async CUDA errors surface at the next sync point, not at the fault

Returning `G×` too many rows from `rollout_func` — because TRL's train sampler
already repeats each prompt `num_generations` times — did not produce a shape
error. It produced:

```
torch.AcceleratorError: CUDA error: device-side assert triggered
  in trl/trainer/utils.py:839  shuffle_sequence_dict → v[permutation]
```

several layers away, inside library internals.

**Do:** distrust the reported frame. Rerun under `CUDA_LAUNCH_BLOCKING=1`, or find
the invariant by reasoning — but do not assume the stack points at the fault.

### L17 — Don't trust a monitor tailing a file that gets overwritten

After fixing the double-expansion I saw another `device-side assert` notification,
concluded the fix had failed, and launched a diagnostic run. The fix had worked.
The event came from a stale monitor still tailing a log that the new run had
truncated. The diagnostic run was wasted.

**Do:** stop old monitors before relaunching, or write each run to a distinct
file. When a notification contradicts a fix you believe in, check the timestamp
before acting.

---

## Infrastructure

### L18 — `os._exit()` fixes a hang and creates a worse bug

vLLM runs its engine in a child process. A clean exit can hang forever in
multiprocessing's atexit handler joining that child — *after* all work is done,
also stranding buffered stdout. But `os._exit()` avoids the hang and **orphans the
child**, which keeps the whole GPU, so the *next* run dies at startup with "Free
memory on device cuda:0 ... less than desired GPU memory utilization" — pointing
at the config rather than the cause.

**Where:** `src/rltool/proc.py:49` (`reap_children`), `:60` (`hard_exit`)

**Do:** doing one without the other is worse than doing neither, because the
failure moves to a later, apparently unrelated run. Reap, *then* exit.

### L19 — `pkill -f PATTERN` matches the shell that runs it

A cleanup guard using `pkill -9 -f "VLLM::EngineCore"` killed its own job — the
bash process running the guard has that string in its command line.

**Where:** `scripts/_gpu_guard.sh:11`, now sourcing PIDs from
`nvidia-smi --query-compute-apps=pid`

### L20 — An absolute-path interpreter is not an activated environment

Invoking `/path/to/env/bin/python` leaves the env's `bin` off `PATH`. vLLM's
flashinfer backend JIT-compiles a kernel at startup and shells out to `ninja`,
installed in that `bin`. Result: `RuntimeError: Engine core initialization failed`,
with the real cause (`FileNotFoundError: 'ninja'`) visible only in the *child*
process's log.

**Where:** `env/activate.sh:12`

**Do:** when a subprocess-heavy library fails opaquely at init, read the child's
stderr, not the parent's traceback.

### L21 — asyncio primitives bind to the loop that created them

`SandboxClient` built its `asyncio.Semaphore` and httpx pool in `__init__`. The
client is shared between the rollout loop (a dedicated background loop) and the
reward path (`asyncio.run`), so the second caller hit `RuntimeError: Semaphore is
bound to a different event loop` — mid-run, after a benchmark had completed.

**Where:** `src/rltool/sandbox/client.py:79` — `_bind()`, lazy per-loop

**Do:** anything holding asyncio state must be built inside the loop that uses it,
or keyed by loop. Hides until two call paths touch the same object.

### L22 — `RLIMIT_NPROC` is per-uid, not per-process

A sandbox test asserting `result.timed_out` was flaky: sibling executions run as
the same `DynamicUser`, so under load the process count crosses the cap and
`Popen` fails *before* the wall-clock timeout. Both are valid containment.

**Where:** `src/rltool/sandbox/runner.py:71`;
`tests/test_sandbox_security.py:97` now asserts the outcome, not the mechanism

**Do:** also relevant at training scale — 32 concurrent executions sharing one uid
means legitimate multi-process model code can spuriously hit the cap.

### L23 — systemd hardening hides your own code too

`ProtectHome=yes` makes `/home` invisible to the unit, so a service living in the
repo (or using a conda env under `$HOME`) fails to start with a bare "No such file
or directory". The first attempt failed exactly this way.

**Where:** `scripts/install_sandbox.sh:31` stages the service to `/opt/rltool`

---

## Testing

### L24 — Test that the sandbox *works*, not only that it fails safely

17 security tests passed: fork bombs contained, network blocked, `/home` hidden,
filesystem read-only, credentials absent. None checked whether legitimate code
could run. The sandbox venv had neither `sympy` nor `numpy`.

**Where:** `scripts/install_sandbox.sh:34`

**Do:** a security suite proves the sandbox is *safe*, never that it is *useful*.

### L25 — A system prompt's claims about its environment are an executable contract

The math prompt said "`sympy`, `math`, `fractions` are available" and the worked
example began `import sympy`. **Every rollout that followed the prompt's own
instructions died with `ModuleNotFoundError` and was scored as a failure.** This
was live during every preflight measurement, so all reported tool-arm numbers were
depressed by it, and the "tool augmentation is a net negative" finding is partly
an artifact of a broken tool rather than a property of the model.

It was caught only because TRL logs sample completions during training and the
error column was solid `ModuleNotFoundError`.

**Do:** whatever capability the prompt advertises, assert it somewhere.

### L26 — Write adversarial tests for the reward function

The reward is what RL optimises against, so a hole does not surface as a crash —
it surfaces as a great-looking training curve and a worthless model.

**Where:**
- `tests/test_rewards.py:233` — forged verdict via raw `os.write(1, ...)`,
  bypassing the `sys.stdout` redirect
- `tests/test_rewards.py:262` — a documented *limitation*: an always-`True`
  `__eq__` satisfies assert-based grading. Known and visible beats impossible.
- `tests/test_loss_mask.py:129` — decodes both mask partitions and asserts by
  content that no tool output reaches the trained tokens

---

## RL specifics

### L27 — In RL, the dangerous bugs produce plausible curves

`TRLVLLMBackend` set `.logprobs` on `GenOutput`; the adapter read `.logprobs` off
`Rollout`, which had no such field, so `getattr` fell back to `[0.0]*n` —
asserting probability 1.0 for every token. TRL's importance-sampling correction
then ran on ratios of **~1e-4 instead of ~1.0**, scaling the gradient by garbage
for 23 steps.

Nothing crashed. Loss decreased. Reward looked reasonable at 0.23. All 143 tests
passed.

**Where:** `src/rltool/tools/loop.py:46` (`Rollout.completion_logprobs`), `:206`
(propagation), `src/rltool/train/rollout_adapter.py:167`;
`tests/test_loss_mask.py` has four cases pinning it

**Do:** treat a plausible curve as insufficient evidence that a pipeline is
correct.

### L28 — Instrument the quantities that would reveal silent corruption

L27 was visible *only* as one number on a diagnostic panel built for an unrelated
reason, and that panel existed only because I checked what TRL logs rather than
plotting the obvious three metrics. The revealing quantities here:

| metric | reveals |
|---|---|
| `sampling/importance_sampling_ratio` | rollout and training backends disagree |
| `frac_reward_zero_std` | fraction of GRPO groups with no advantage — wasted compute |
| mask partitions decoded by content | tool output leaking into the loss |
| `answer_rate` vs accuracy | parsing regression vs reasoning regression |

**Where:** `src/rltool/eval/plot_curves.py`

**Do:** plot what would expose a silent failure, not just what you hope goes up.

---

## Method

### L29 — Every go/no-go gate needs a prepared branch

The plan defined an hour-6 gate ("nonzero zero-shot accuracy with tools") but no
action for failing it. The gate fired. A threshold without a prepared response
just means discovering the problem with no plan.

**Where:** `PLAN.md` §8; `README.md` "Known issues" now carries a remediation list
ordered by cost.

### L30 — Decide statistical resolution before running, not after

HumanEval is n=164, where +3 points is five problems — inside noise (95% CI
≈ ±7.6pp). Deltas of the size RL plausibly produces here are not resolvable
without paired tests.

**Where:** `src/rltool/eval/stats.py:78` (`mcnemar_exact`), `:147`
(`minimum_detectable_effect`, printed up front by `05_compare.sh`);
`tests/test_stats.py:88` encodes the HumanEval case

**Do:** use paired statistics — both arms see identical problems, so it is more
power for free. Using the full GSM8K test set (1319) over a 500 subsample halves
the interval for a few extra minutes of compute.

### L31 — Don't bundle independent operations into one shell invocation

A single command patched a config, moved a log, and launched a training run. It
was rejected — but the patch and the launch had already executed. I then reported
"the config is unmodified" without checking, which was false: the file on disk and
the running process both disagreed with me.

**Do:** keep state-changing operations separate, so a rejection or failure leaves a
knowable state. And after any interrupted command, *verify* state rather than
inferring it from what you intended.

### L32 — Derive process liveness from an authoritative source, not a name match

Immediately after L31 I checked `pgrep -f "rltool.train.grpo"`, got a hit, and
reported training was running. The hit was my own bash process, whose command line
contained that string — the same self-match as L19, two hours after writing L19.

**Do:** for GPU jobs use `nvidia-smi --query-compute-apps=pid`; record the PID at
launch and check that PID. Any check whose pattern can appear in the checker is
not a check.

**Meta:** writing a lesson down does not install it. L19 was documented, indexed,
and still repeated — because the second occurrence wore different clothes
(cleanup vs. status check). The durable fix is the mechanism (a PID file), not
the note.

### L33 — After a string-replacement edit, grep for siblings you did not change

Switching the answer wrapper from `\boxed{}` to `<answer></answer>`, I replaced
the string inside `_MATH_RULES` and stopped. Three other prompt sites still
requested `\boxed`:

- `_MATH_RULES_REASON_FIRST` — the reason-first ablation
- `answer_reminder()` — the recency ablation
- **`no_tool_system_prompt()` — the control arm**

The third is the damaging one. Every tool-vs-no-tool comparison would have asked
the control for one wrapper and the treatment for another, and the `\boxed`
salvage path in the extractor would have *hidden* the inconsistency rather than
making it fail. A whole sweep was already running before it was spotted; the
partial results were discarded.

This is the third instance of the same shape:

| # | edit | sibling missed |
|---|---|---|
| L13 | escaped braces in one prompt template | the other template |
| L12 | `except SystemExit: raise` in the outer block | the nested block in the `check` branch |
| L33 | wrapper switched in `_MATH_RULES` | three other prompt sites |

**Do:** after any string-replacement edit, `grep -rn` the old string across the
repo before running anything. Cheap, and it catches the class. Better still,
route the varying text through one function — the fix here was making every
prompt call a shared `_answer_rule()`, so the next change has exactly one site.

**Why tests did not catch it:** `test_math_prompt_asks_for_answer_tag` checked
`get_protocol("fenced")` only. Prompt-content assertions need to be
parametrised across *every* prompt-producing function, not the one being edited.
