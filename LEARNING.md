# Learning log

Non-obvious things this project cost time to discover. Each entry: what happened,
why, what to do about it, and where the resulting code lives.

Line numbers are `path:line` as of the commit that added the entry; they drift.
Search for the named symbol if a number no longer matches.

---

## Model behaviour

### Read raw completions before editing a prompt — twice this reversed the diagnosis

**Round 1.** Qwen2.5-1.5B-Instruct, given a system prompt listing tool-use rules,
called the tool in **6 of 100** GSM8K rollouts. The aggregate said "it won't use
the tool." The raw completions said something different: it never engaged with the
instructions at all, falling straight into its trained verbose chain-of-thought
and often exhausting the token budget before emitting `\boxed{}` (answer rate
53%). Different problem, different fix.

**Round 2.** After adding few-shot demonstrations, tool use jumped to 1.06
calls/rollout but GSM8K accuracy *fell* from 39% to 13%, with completions
collapsing from 294 to 138 tokens. The obvious read — "it calls the tool and then
stops" — was also wrong. The rollouts:

```
Q0 GOLD=18  →  <result>18</result>
               "Janet makes \boxed{18} dollars every day."           scored CORRECT

Q1 GOLD=3   →  <result>3.0</result>
               "The total number of bolts needed is 3.0, which is
                3 bolts."                                            scored WRONG
```

Q1 solved the problem and received zero, because it stated the answer in prose
instead of `\boxed{}`. The trajectory was complete; the *extractor* failed. The
accuracy collapse was largely a measurement artifact sitting on top of a real
formatting regression.

**Lesson:** an aggregate metric tells you something moved, never what. Both times
the mechanism inferred from numbers alone was wrong, and both times ten minutes of
reading completions was decisive. Keep `answer_rate` as a metric distinct from
accuracy (`src/rltool/eval/harness.py:71`, `EvalSummary.answer_rate`) — a drop
there is a parsing regression, a drop in accuracy alone is a reasoning regression,
and conflating them hides which one you have.

### Know which metric gates the decision, and which is merely the headline

Three prompt configurations of the same *untrained* model, n=100 each:

| config | GSM8K | HumanEval | tool calls/rollout |
|---|---|---|---|
| no-tool | **57%** | **67%** | 0.00 |
| tool, rules only | 39% | 40% | 0.12 |
| tool, + few-shot | 13% | 41% | 1.06 |

The instinct is to read the accuracy columns and conclude few-shot was a mistake.
But at this stage the **`tool calls` column is the gate**, and accuracy is
downstream of it. GRPO learns by sampling G attempts per prompt and pushing toward
the better ones. At 0.12 calls/rollout, ~94% of attempts never invoke the sandbox,
so within a group the tool dimension has no variance — RL cannot learn a behaviour
it does not sample. 0.12 → 1.06 is what makes the run possible at all.

The accuracy columns could not carry the decision yet for two reasons: row 3's 13%
is contaminated by the `\boxed{}` extraction bug (correct answers scored wrong),
and at n=100 the interval is roughly ±10pp, so 39 vs 41 is noise while 57 vs 13 is
not.

The row that *does* matter immediately is the first one: **no-tool beats every
tool configuration.** Tool augmentation is currently a net negative for this model,
and that is what the RL run would have to overturn to be worth anything.

**Lesson:** before reading a results table, name the decision it is supposed to
inform. "Is the model accurate?" and "can RL learn here?" are answered by different
columns, and the eye-catching one is often not the gating one. Write down which
column is load-bearing *before* the numbers arrive, so a tempting-looking column
cannot retroactively become the criterion.

### Prose rules lose to a strong prior; a demonstration competes with it

Rules-only prompting produced 0.12 tool calls per rollout on GSM8K and 0.00 on
HumanEval. Adding a worked example took those to 1.06 and 0.96.

The demonstration is **not** system-prompt text. It is injected as separate
conversation turns between the system message and the real user message:

- `src/rltool/tools/protocol.py:224` — `FencedProtocol.few_shot_messages()`, the
  actual demo
- `src/rltool/tools/protocol.py:84` — base-class stub and rationale
- `src/rltool/tools/protocol.py:107`, `:116` — the shortened rule text

Injected at three sites, which must stay in sync or train/eval prompts diverge:

- `src/rltool/eval/harness.py:103` (gated on `use_tool`, so the no-tool arm is not
  confounded with a few-shot effect)
- `src/rltool/train/rollout_adapter.py:135`
- `src/rltool/tools/loop.py:136`

The demo's assistant turn holds the call, the result *and* the answer in **one
message**, because that is exactly how the rollout loop assembles a sequence —
tool output is appended inline to the ongoing completion, not delivered as a
separate turn (`src/rltool/tools/loop.py:218`). A demo in any other shape teaches
a format the loop never produces.

**Lesson:** at this scale, describing a format does not install it. Show a
complete episode — call, result, *and* final answer in the required format. And
match the demonstration to the exact token sequence your loop builds.

**Still open:** the demo ends in `\boxed{9}`, yet the model frequently answers in
prose. One exemplar is evidently not enough to hold the answer format. Next: a
second math shot whose tool result needs interpretation before boxing.

### JSON tool-call format is much worse than fenced tags for small models

Measured head-to-head, n=100, zero-shot
(`results/tables/preflight_protocol_ab.md`):

| protocol | GSM8K accuracy | answer rate |
|---|---|---|
| fenced `<python>` | 39.0% | 53% |
| JSON `<tool_call>` | 11.0% | **17%** |

The JSON arm burns its output on malformed tool-call JSON — one raw newline inside
the code string invalidates the call — and never reaches the answer. Hypothesised,
but the effect was far larger than expected.

- `src/rltool/tools/protocol.py:224` — `FencedProtocol`
- `src/rltool/tools/protocol.py` — `JSONProtocol` (same file, below)
- `tests/test_protocol.py:108` — `test_raw_newline_in_string_fails_to_parse`
  pins the exact failure

**Lesson:** JSON-escaping multi-line code is a real tax on sub-2B models, even
though JSON is what the chat template was trained on. The A/B cost one `run_eval`
per arm; assumption in either direction would have been wrong-sized.

---

## Data

### Verify dataset splits; a curated boundary is a claim, not a guarantee

`nlile/hendrycks-MATH-benchmark` ships 12,000 train / 500 test, the test split
being MATH-500. The obvious inference is that train is clean. It is not: 8-gram
decontamination found **105 overlaps** between train and MATH-500, plus 3 exact
matches elsewhere — 108 dropped in total.

- `src/rltool/data/decontaminate.py:67` — `decontaminate()`, exact + 8-gram
  containment
- `src/rltool/data/prepare.py:40` — `metadata_prefilter()`, the free stage-1 filter
- `data/stats.json` — the counts, which belong in the writeup

**Lesson:** run the decontamination and report the number. It is writeup material
whether it is 0 or 108.

### Dataset *shape* can silently mismatch the benchmark

DeepCoder is a natural pick for code RL, but ~90% of its training mass (measured
over 700 sampled rows) is **stdin/stdout** competitive programming, while
HumanEval and MBPP are function-signature + assert style. That does not
necessarily make the eval worse — it makes training reward climb while the
held-out number stays flat, which is expensive to diagnose late.

- `src/rltool/data/sources.py` — loaders normalising every source to one schema
- `PLAN.md` §2 — the measurement and the argument

**Lesson:** check the shape of train and eval data, not just the domain. A dataset
card saying "coding problems with tests" covers both conventions.

### Sample more than one row before generalising

The first DeepCoder analysis rested on a single sampled row per split and was
stated far too confidently. Re-measuring at n=700 supported the direction but
corrected the framing. A classifier bug in that same pass misread `lcbv5` because
the key is `testtype`, not `type`.

**Lesson:** n=1 justifies a hypothesis, not a conclusion. When a quick classifier
gives a suspiciously clean result, check its buckets against a raw row.

---

## Infrastructure

### `os._exit()` fixes a hang and creates a worse bug

vLLM runs its engine in a child process. Two failure modes:

* A clean exit can hang forever in multiprocessing's atexit handler joining that
  child — *after* all work is done, which also strands buffered stdout so results
  never appear.
* `os._exit()` avoids the hang but **orphans the child**, which keeps the whole
  GPU. The next run dies at startup with "Free memory on device cuda:0
  (17.48/139.8 GiB) ... less than desired GPU memory utilization", pointing at the
  config rather than the cause.

Doing one without the other is worse than doing neither: the failure moves to a
later, apparently unrelated run.

- `src/rltool/proc.py:49` — `reap_children()`
- `src/rltool/proc.py:60` — `hard_exit()`: reap, *then* exit
- `src/rltool/eval/run_eval.py` — called on both the success and exception paths

### `pkill -f PATTERN` matches the shell that runs it

A cleanup guard using `pkill -9 -f "VLLM::EngineCore"` killed its own job — the
bash process running the guard has that string in its command line. Symptom: a
background job failing with no output.

- `scripts/_gpu_guard.sh:11` — `clear_stale_gpu()`, now sourcing PIDs from
  `nvidia-smi --query-compute-apps=pid`

**Lesson:** never pattern-match command lines for cleanup from inside a script
containing the pattern. Use an authoritative PID source.

### Absolute-path python is not an activated environment

Invoking `/path/to/env/bin/python` leaves the env's `bin` off `PATH`. vLLM's
flashinfer backend JIT-compiles a sampling kernel at startup and shells out to
`ninja`, installed in that `bin`. Result: `RuntimeError: Engine core
initialization failed`, with the real cause (`FileNotFoundError: 'ninja'`) visible
only in the child process's log.

- `env/activate.sh:12` — sets `PATH`, `PYTHONPATH`, `HF_HOME`

**Lesson:** ship an `activate.sh` and use it. When a subprocess-heavy library
fails opaquely at init, read the *child's* stderr, not the parent's traceback.

### asyncio primitives bind to the event loop that created them

`SandboxClient` built its `asyncio.Semaphore` and httpx pool in `__init__`. The
client is shared between the rollout loop (a dedicated background loop) and the
reward path (`asyncio.run`), so the second caller hit `RuntimeError: Semaphore is
bound to a different event loop` — mid-run, after a benchmark had already
completed.

- `src/rltool/sandbox/client.py:79` — `_bind()`, lazy per-loop construction

**Lesson:** anything holding asyncio state must be built inside the loop that uses
it, or keyed by loop. Hides until two call paths touch the same object.

### `RLIMIT_NPROC` is per-uid, not per-process

A sandbox test asserting `result.timed_out` was flaky. Sibling executions run as
the same `DynamicUser`, so under load the process count crosses the cap and
`subprocess.Popen` fails *before* the wall-clock timeout fires. Both are valid
containment.

- `src/rltool/sandbox/runner.py:71` — the `setrlimit` block
- `tests/test_sandbox_security.py:97` — `test_spawned_children_are_contained`,
  rewritten to assert the outcome rather than the mechanism

**Lesson:** assert what you care about (contained, service still healthy), not how
it was achieved. Also relevant at training scale: 32 concurrent executions sharing
one uid means legitimate multi-process model code can spuriously hit the cap.

### `systemd`'s `ProtectHome=yes` hides the service's own code

The sandbox service is staged to `/opt/rltool` with its own venv. Not tidiness —
`ProtectHome=yes` makes `/home` invisible to the unit, so a service living in the
repo (or using a conda env under `$HOME`) fails to start with a bare "No such file
or directory". The first attempt failed exactly this way.

- `scripts/install_sandbox.sh:31` — staging step
- `scripts/run_sandbox.sh` — the unit properties

**Lesson:** systemd hardening applies to your own binaries too. Stage everything
the unit needs outside the protected paths.

---

## Python

### `.format()` collides with literal braces in prompt templates

`"...state it as \\boxed{ANSWER}..."` through `.format(max_calls=3)` raises
`KeyError: 'ANSWER'`.

- `src/rltool/tools/protocol.py:107` — `_MATH_RULES`, braces escaped as `{{}}`
- `tests/test_protocol.py:134` — asserts no `{max_calls}` placeholder survives

**Lesson:** escape literal braces in any `.format()`ed string, and test that
prompts render rather than assuming they do.

### A bare `except BaseException` swallows your own control flow

The code-reward harness signals its verdict with an `emit()` ending in
`sys.exit(0)`. Those calls sat inside a `try` whose `except BaseException` caught
the resulting `SystemExit` and re-emitted `harness_error`, overwriting the correct
verdict. Every code reward silently returned an error. The same trap then recurred
in a nested `try` in the `check` branch.

- `src/rltool/rewards/code_reward.py:155` — explicit `except SystemExit: raise`
- `src/rltool/rewards/code_reward.py:144` — `check` branch restructured so
  `emit()` sits *outside* the guarded block

**Lesson:** `except BaseException` catches `SystemExit` and `KeyboardInterrupt`.
Re-raise them explicitly, or better, keep exit-like calls outside the `try` — that
version doesn't recur when someone adds a branch.

### `NaN` is truthy, and parquet turns `None` into `NaN`

`Example.from_dict` guarded its JSON decode with `if data.get("test_payload"):`.
Round-tripping through parquet converts missing values to `NaN`, and `bool(nan)`
is `True`, so the guard passed and `json.loads` received a float:

```
TypeError: the JSON object must be str, bytes or bytearray, not float
```

The instructive part is *where* it surfaced. The eval tables are single-domain —
every row is math, or every row is code — so no column is ever partly missing and
none of them hit it. Only the combined training table has math rows (no
`test_payload`) beside code rows (a payload), which is what creates the NaN. The
bug was therefore invisible to every eval run and every unit test, and waited for
the first training step.

- `src/rltool/data/schema.py:70` — `_clean()`, NaN→None for every field, plus a
  type check rather than a truthiness check on the payload
- `tests/test_schema.py` — includes `test_nan_is_truthy_sanity_check` to document
  why the original guard was insufficient

**Lesson:** never test a possibly-missing value for presence with truthiness when
it may have passed through pandas — `NaN`, `0`, and `""` all misbehave there for
different reasons. Check the type you actually want.

**Meta-lesson, the more useful one:** the smoke run existed precisely to catch
this, and it did, in 30 seconds instead of at hour 3 of a 200-step run. Data that
is homogeneous in every test fixture but heterogeneous in production is a standing
blind spot; when a schema serves two domains, test the *mixed* table, not one of
each.

### transformers 5.x changed `apply_chat_template`'s return type

`apply_chat_template(..., tokenize=True)` now returns a `BatchEncoding`, not
`list[int]`. Passing it to vLLM fails with `TypeError: '>' not supported between
instances of 'str' and 'int'` several frames deep in input validation — because
iterating a `BatchEncoding` yields its *string keys*.

- `src/rltool/tools/chat.py:21` — `to_token_ids()`, the single normalisation point
- `tests/test_chat.py:56` — `test_string_elements_raise_clearly` pins the symptom

**Lesson:** normalise library return values at one boundary, not at each call
site, especially across a major version bump. Three call sites would otherwise
have drifted apart.

---

## Method

### Test that the tool *works*, not only that it fails safely

The sandbox had 17 security tests, all passing: fork bombs contained, network
blocked, `/home` hidden, filesystem read-only, credentials absent. What none of
them checked was whether legitimate code could actually run.

The math system prompt says "`sympy`, `math`, `fractions` are available" and the
worked example in the prompt literally begins `import sympy`. The sandbox venv
contained fastapi, uvicorn, pydantic — and neither sympy nor numpy. **Every
rollout that followed the prompt's own instructions died with
`ModuleNotFoundError` and was scored as a failure.**

This was live during every preflight measurement, so all the tool-arm numbers
(GSM8K 39% / 13% / 19%) were depressed by it, and the headline finding "tool
augmentation is a net negative" is partly an artifact of a broken tool rather than
a property of the model. It was caught only because TRL logs sample completions
during training and the error column was solid `ModuleNotFoundError`.

- `scripts/install_sandbox.sh:34` — sympy/numpy installed as part of the tool
  contract, with a comment saying why they are not optional extras

**Lesson:** a security suite proves the sandbox is *safe*, never that it is
*useful*. Whatever capability the prompt advertises is a contract; write a test
that exercises it. And the general form: when a system prompt makes a factual
claim about the environment ("X is available", "you have N attempts"), that claim
is executable and should be asserted somewhere.

### Async CUDA errors surface at the next sync point, not at the fault

Returning `G x` too many rows from `rollout_func` — because TRL's train sampler
already repeats each prompt `num_generations` times before the batch arrives —
did not produce a shape error. It produced:

```
torch.AcceleratorError: CUDA error: device-side assert triggered
  in trl/trainer/utils.py:839  shuffle_sequence_dict → v[permutation]
```

several layers away, inside TRL, with a stack pointing at library internals. The
index went out of bounds on the GPU; the error only became visible at the next
synchronising op.

- `src/rltool/train/rollout_adapter.py:126` — the corrected contract, plus an
  explicit length check that raises a readable Python error so this can never
  again present as a device-side assert

**Lesson:** validate shape contracts in Python *before* tensors reach CUDA. A
cheap `if len(a) != len(b): raise` converts a 20-minute async-assert hunt into an
immediate, local error message. And when reading a device-side assert, distrust
the stack — rerun under `CUDA_LAUNCH_BLOCKING=1` or find the invariant by
reasoning, but do not assume the reported frame is the faulting one.

### Do not trust a monitor tailing a file that gets overwritten

After fixing the double-expansion I saw another `device-side assert` notification
and concluded the fix had failed — so I launched a `CUDA_LAUNCH_BLOCKING`
diagnostic run. The fix had in fact worked. The event came from a *stale monitor*
still tailing `train_smoke.log`, replaying content from before the new run
truncated it. The diagnostic run was wasted.

**Lesson:** `tail -f` on a log that each run overwrites will replay old content as
if it were new. Stop old monitors before relaunching, or write each run to a
distinct file. When a notification contradicts a fix you believe in, check the
timestamp before acting on it.

### Write adversarial tests for the reward function, not just the happy path

The reward is what RL optimises against, so a hole in it does not surface as a
crash — it surfaces as a great-looking training curve and a worthless model.

- `tests/test_rewards.py:233` — forged verdict via raw `os.write(1, ...)`,
  bypassing the `sys.stdout` redirect
- `tests/test_rewards.py:262` — a documented *limitation*: a class with an
  always-`True` `__eq__` satisfies assert-based grading. Known and visible beats
  impossible.
- `tests/test_loss_mask.py:129` — decodes both mask partitions and asserts by
  content that no tool output reaches the trained tokens

### Gates need branches

The plan defined an hour-6 gate ("nonzero zero-shot accuracy with tools") but no
action for failing it. The gate fired. A threshold without a prepared response
just means discovering the problem with no plan.

- `PLAN.md` §8 — the gates
- `README.md` "Known issues" — remediation list, ordered by cost

**Lesson:** every go/no-go checkpoint should carry its own remediation list.

### Decide statistical resolution before running, not after

HumanEval is n=164, where +3 points is five problems — well inside noise (95% CI
≈ ±7.6pp). Deltas of the size RL plausibly produces here are not resolvable
without paired tests.

- `src/rltool/eval/stats.py:78` — `mcnemar_exact()` on discordant pairs
- `src/rltool/eval/stats.py:147` — `minimum_detectable_effect()`, printed up front
  by `05_compare.sh`
- `tests/test_stats.py:88` — `test_small_sample_improvement_is_not_oversold`
  encodes the HumanEval case directly

**Lesson:** compute each benchmark's minimum detectable effect before running. Use
paired statistics — both arms see identical problems, so it is more power for
free. Using the full GSM8K test set (1319) over a 500 subsample halves the
interval for a few extra minutes of compute.
