# TODO

Open work, most actionable first. Findings and their evidence live in
[`progress_23_49.md`](progress_23_49.md), [`progress_22_30.md`](progress_22_30.md),
[`progress_21_30.md`](progress_21_30.md) and [`LEARNING.md`](LEARNING.md); this
file is only what is *not yet done*.

---

## 1. `<test_result>` reveals almost nothing on assertion failures

**Measured from run 20260719_103011Z rollouts.** What the model actually receives:

| failure type | message |
|---|---|
| assertion, MBPP (`asserts`) | `AssertionError: ` — **empty** |
| assertion, KodCode (`pytest`) | `test_increasing_terrain -> AssertionError: ` — name only |
| crash | `NameError: name 'height' is not defined` — informative |
| syntax error | `IndentationError: unexpected indent (solution.py, line 2)` — informative |

No failing input. No expected value. No actual value.

**Cause.** `_HARNESS` in `rewards/code_reward.py` execs test functions directly
(`ns[name]()`), so there is no **pytest assertion rewriting**. Real pytest turns
`assert f(1) == 99` into `AssertionError: assert 1 == 99`; a bare Python assert
with no message raises `AssertionError("")`.

**This contradicts the rationale the public/held-out split was built on.** Both
`code_reward.split_tests` and `progress_20_00.md` state that assertion messages
"contain the test case and its expected value -- that is the point, it is what
makes repair possible, and it is exactly why the graded tests must stay hidden."
True of pytest output. Not true of ours. The comment describes a leak that does
not exist.

**It also reframes every repair measurement.** Recovery was 1 of 244 on ck70 and
0 of 263 on MBPP, and that was read as "the model cannot debug from a failing
test". The narrower and better-supported claim: it cannot debug from *this*
feedback, because there is nearly nothing in it. Consistent with the observation
that the only recoveries came from crash cases, where the message is real.

**Fix options, cheapest first:**

- Catch `AssertionError` per statement in the harness and report the source line
  that failed, e.g. `assert remove_Occ("hello","l") == "heo"`. For `asserts`
  tasks the statement text is already in `test_payload`; for `pytest` it needs a
  traceback walk to find the failing line.
- Evaluate the operands and include them (`expected "heo", got "helo"`). Strictly
  better feedback, more harness code.
- Run tests under pytest to get its rewriting for free. Heaviest, and pytest in
  the sandbox is a new dependency surface.

**Re-measure repair after fixing**, before concluding anything about whether the
loop is worth keeping. The current verdict rests on feedback that was empty by
accident.

Note this does not affect reward correctness -- pass/fail is computed the same
way either way. It only affects what the model is told.

---

## 2. Decide what to do about falling math tool use

**The trend.** Tool calls per rollout, measured across four checkpoints
(`progress_23_49.md` has the full table and sources):

| benchmark | base | ck40 | ck50 | ck60 | ck70 |
|---|---|---|---|---|---|
| GSM8K | 0.99 | 0.82 | 0.67 | 0.51 | **0.35** |
| MATH-500 | 0.67 | 0.35 | 0.29 | 0.20 | **0.13** |
| HumanEval | 0.96 | 0.98 | 0.96 | 0.95 | 0.93 |
| MBPP | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Monotone decline at every checkpoint, on both math benchmarks, while math accuracy
rises: GSM8K 26.8 -> 73.5, MATH-500 31.8 -> 56.0.

**Why it needs a decision.** The brief is a model that solves math and coding by
calling a sandboxed tool. GSM8K's best score comes with ~two thirds of rollouts
never touching the sandbox; MATH-500's best uses it on about one rollout in eight.
RL did not teach this model to use a tool for math -- it taught it to answer math
directly and reserve the tool for what it cannot do in its head.

That may be the *correct* policy: the binary reward pays for right answers, not for
tool calls, and GSM8K arithmetic is largely within a 1.5B model's reach. But it is
not what the project claims to demonstrate, and the gap should be stated or closed,
not left implicit in a table.

**What is not yet known.** Nobody has checked whether the ~35% of GSM8K rollouts
that still call the tool are the *harder* ones. If tool use correlates with problem
difficulty, "learned when to use the tool" is a genuine and interesting result. If
it is uncorrelated, the tool is simply being abandoned. This is answerable from the
existing dumps -- no GPU needed -- by cross-tabulating tool use against correctness
and against problem length or gold-answer magnitude.

Do that before deciding anything else here.

**Options, if the decline is judged a problem:**

- Accept and reframe. Report tool use honestly as a learned gating behaviour, and
  drop the "tool-augmented" framing for math.
- Reward tool use directly. Contaminates the verifiable-outcome reward the whole
  design rests on; would need a strong justification.
- Restrict to problems the model cannot do unaided, so the tool is load-bearing.
  Changes the dataset, not the reward.

Code is the mirror image and needs no action: pinned at ~1.00 throughout -- and it
is also the domain that stopped improving after step 40.

---

## 3. Math tool errors are shown but never acted on

**What happens today.** A failing tool call renders its traceback into `<result>`
via `SandboxClient.summary()` (`sandbox/client.py:52-53`); timeouts render as
`[timed out after 5.0s]`. `FencedProtocol.render_result` (`tools/protocol.py:526`)
wraps it and adds nothing — no directive, and no distinction between a successful
run and a crashed one. Recovery depends entirely on the model choosing to spend
another of its 3 tool calls.

The structured repair loop is code-only by construction: `eval/harness.py` passes
`code_tasks=None` for math, so the repair branch at `tools/loop.py:249` is
unreachable there.

| | math tool error | code repair |
|---|---|---|
| error shown | yes, in `<result>` | yes, in `<test_result>` |
| told to fix it | **no** | yes, names `<solution>` tags |
| extra turn granted | no — consumes tool budget | yes, separate `max_repair_turns` |
| reachable for math | — | never |

**Evidence it matters, and evidence it may not.** Measured on the base model, 40
rollouts received a tool error, **1 retried, 0 recovered**. That is the number
behind "unsolicited errors are ignored; directive feedback is acted on".

But the one time the directive hypothesis was tested directly — adding the
`<test_result>` instruction block — trivial replies rose 46% -> 79% and recovery
stayed at 0. So the same fix has already failed once in the adjacent domain.

**Also unlike code, repair may not be worth it here.** A math rollout that hits a
tool error can still state the answer it reasoned to. Prodding it into another
tool call may cost more than it recovers, especially given the measured finding
that the tool prompt already suppresses the prose reasoning that decides *what* to
compute (see `progress_20_00.md`).

**Proposed experiment.** Append a directive to `render_result` only when
`result.ok` is false — one condition, no new turn budget, no change to the
success path. Then A/B on the base model, GSM8K + MATH-500.

Cheap to run: unlike the code-side changes this needs no retrain, ~2 min/arm.
Report tool calls/rollout and answer rate alongside accuracy, since the failure
mode to watch is the model burning budget on retries instead of answering.

---

## 4. Re-measure the repair loop with today's fixes

Four defects were fixed after the last repair measurements were taken. Every
repair number in `progress_21_30.md` §4 predates all of them:

| fix | file |
|---|---|
| grade the **last** `<solution>`, not the first | `tools/protocol.py` |
| **stop on success** — no repair turn when public tests pass | `tools/loop.py` |
| skip **empty** `<solution></solution>` | `tools/protocol.py` |
| feedback names `<solution>` tags at the point of decision | `tools/protocol.py` |

The last-`<solution>` change was corrected offline (MBPP 40.6 -> 41.2, HumanEval
48.8 -> 46.3). The other three change generation and need a real re-run:
HumanEval + MBPP, ck50 few-shot, `--repair-turns 0` vs `1`.

Expect stop-on-success to matter most: of 7 HumanEval rollouts that genuinely
revised, **5 had already passed** the public test, 4 turned a correct solution
into a wrong one, 0 improved.

Then decide whether `max_repair_turns` should default to 0.

---

## 5. Instrument the training step before tuning it further

**Timers are now in and confirmed working.** `ToolRolloutEngine.generate`
populates `engine.timings`, and `rollout_adapter` publishes `timing/rollout_s`,
`generate_s`, `sandbox_s`, `repair_s` and `turns` into TRL's metric stream.
Backward is derived at read time as `step_time - timing/rollout_s`.

First real measurement, run `20260719_070220Z`, one step:

| phase | seconds | share of rollout |
|---|---|---|
| generate | 5.512 | **77%** |
| sandbox | 1.199 | 17% |
| repair (public tests) | 0.471 | 7% |
| **rollout total** | **7.203** | |

Generation dominates -- confirmed, not inferred. Note sandbox is ~17% of the
rollout phase once repair's public-test runs are counted, not the ~5% estimated
earlier from a standalone throughput probe.

Still to do: collect these across many steps rather than one, and compare
`rollout_s` against `step_time` to size the backward pass.

Untested speedup candidates, in expected-impact order:

- `vllm_gpu_fraction` 0.30 -> 0.45. `ptbs` 8 -> 4 and `max_completion_tokens`
  2048 -> 1024 cut the trainer's peak to roughly a quarter of what OOM'd; that
  memory is idle. **First check the vLLM startup log for its KV cache size and
  "Maximum concurrency" line** — if it already fits 256 sequences, this buys
  nothing.
- `max_tokens_per_turn` 1024 -> 384. A turn ends with its slowest sequence, so one
  straggler holds the batch. Mean length is ~225. Risk: truncating mid-tool-call.
- `ptbs` 4 -> 8, `accum` 64 -> 32. Halves micro-step overhead. This is what OOM'd,
  but at `max_completion_tokens: 1024` the peak sequence is half what it was.
  Only after the above, and only with `expandable_segments` active.

`gradient_checkpointing` stays **true** — decided, not open.

---

## 6. Reproduce the MBPP gap against published numbers

Qwen2.5-1.5B-Instruct is reported at MBPP 63.2; we measure 37-41. Two verified
differences (`progress_21_30.md` §5); the prompt format was tested and does **not**
explain the gap (33.0 base / 45.4 trained).

Remaining untested candidate: **EvalPlus scores 378 sanitized problems, we score
500.** Sanitization drops problems whose description is ambiguous or whose tests
do not match the spec — exactly the ones a 1.5B model fails.

Needs no regeneration: score only the 378 EvalPlus `task_id`s from the existing
`results/ck50/*.json` records.

---

## 7. Documentation that is known stale

- `WRITEUP.md` §3-4 — carries pre-import-fix numbers and the superseded +42.7
  framing, which was an artefact of strict `\boxed{}` extraction.
- `PROMPTS.md` — tables predate the import fix and single-pass grading.
- `results/tables/comparison.txt` — mislabels its own columns: the
  tool-vs-no-tool block prints fields as `base=` / `trained=`.
- `progress_21_30.md` §4 — repair numbers superseded by item 2 above.

---

## 8. Smaller items

- **`scripts/03_train_grpo.sh` hardcodes `--config configs/grpo_1.5b.yaml`.** A
  user config only wins because it lands later in `argv` and argparse takes the
  last. It works, but the effective config is invisible in `ps` output truncated
  under ~120 chars — which already caused one wrong diagnosis this session. Take
  the config from `$1` with the current path as the default.
- **`render_test_result` prints "0/0 public tests passed" when `total == 0`**,
  which reads as "there were no tests" but actually means the code crashed before
  any test ran. Same string for two opposite situations.
- **`EvalRecord` has no `num_repairs` field**, so repair counts are absent from
  eval JSON and have to be recovered by grepping `<test_result>` in the dumps.
- **KodCode `split_tests` coverage is unverified.** The `def test_*` regex split
  may fail on suites using classes or `parametrize`, which would silently produce
  vacuous public feedback during training the way 4 HumanEval tasks do.
