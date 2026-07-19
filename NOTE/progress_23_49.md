# Checkpoints 40, 50, 60, 70 vs the base model

Run `20260719_052327Z` (stopped at step 63/150) and its resume
`20260719_070220Z` (stopped at step 74). Continues from
[`progress_22_30.md`](progress_22_30.md).

Sources: `results/ck50/base_ep_all.json`, `ck40_ep.json`, `ck50_ep.json`,
`ck60_ep.json`, `ck70_ep.json`. Regenerate from those; do not transcribe.

**Conditions, identical for every model below.** Qwen2.5-1.5B-Instruct base against
its own checkpoints. Tool arm, temperature 0, seed 0, `max_tool_calls=3`, repair
**off**, and the **EvalPlus-style prompt** (`--evalplus-prompt`) — the prompt these
checkpoints trained under, since the run set `evalplus_prompt: true`. Held-out
test splits: GSM8K n=1319, MATH-500 n=500, HumanEval n=164, MBPP n=500. Graded on
every test the benchmark defines.

---

## checkpoint-40

Cells are **strict / lenient · tool calls per rollout · answer rate**.

| benchmark | base | checkpoint-40 | delta (strict) |
|---|---|---|---|
| GSM8K | 26.8 / 55.4 · 0.99 · 45.6% | **66.5** / 66.8 · 0.82 · 98.7% | **+39.7** |
| MATH-500 | 31.8 / 39.4 · 0.67 · 67.0% | **51.6** / 52.0 · 0.35 · 88.6% | **+19.8** |
| HumanEval | 44.5 / 51.8 · 0.96 · 78.7% | **51.8** / 51.8 · 0.98 · 99.4% | **+7.3** |
| MBPP | 32.8 / 42.8 · 1.00 · 83.2% | **45.6** / 45.6 · 1.00 · 99.2% | **+12.8** |

## checkpoint-50

| benchmark | base | checkpoint-50 | delta (strict) |
|---|---|---|---|
| GSM8K | 26.8 / 55.4 · 0.99 · 45.6% | **69.4** / 69.7 · 0.67 · 98.7% | **+42.6** |
| MATH-500 | 31.8 / 39.4 · 0.67 · 67.0% | **51.6** / 51.8 · 0.29 · 90.0% | **+19.8** |
| HumanEval | 44.5 / 51.8 · 0.96 · 78.7% | **56.1** / 56.1 · 0.96 · 99.4% | **+11.6** |
| MBPP | 32.8 / 42.8 · 1.00 · 83.2% | **45.8** / 45.8 · 1.00 · 99.4% | **+13.0** |

## checkpoint-60

| benchmark | base | checkpoint-60 | delta (strict) |
|---|---|---|---|
| GSM8K | 26.8 / 55.4 · 0.99 · 45.6% | **72.9** / 72.9 · 0.51 · 99.0% | **+46.0** |
| MATH-500 | 31.8 / 39.4 · 0.67 · 67.0% | **53.0** / 53.2 · 0.20 · 90.4% | **+21.2** |
| HumanEval | 44.5 / 51.8 · 0.96 · 78.7% | **55.5** / 55.5 · 0.95 · 99.4% | **+11.0** |
| MBPP | 32.8 / 42.8 · 1.00 · 83.2% | **46.4** / 46.4 · 1.00 · 99.6% | **+13.6** |

## checkpoint-70

**Different run.** `20260719_070220Z` resumed from `checkpoint-60` and was stopped
at step 74; ck70 is its only save. Same eval conditions as above.

| benchmark | base | checkpoint-70 | delta (strict) |
|---|---|---|---|
| GSM8K | 26.8 / 55.4 · 0.99 · 45.6% | **73.5** / 73.6 · 0.35 · 99.1% | **+46.7** |
| MATH-500 | 31.8 / 39.4 · 0.67 · 67.0% | **56.0** / 56.4 · 0.13 · 90.8% | **+24.2** |
| HumanEval | 44.5 / 51.8 · 0.96 · 78.7% | **55.5** / 55.5 · 0.93 · 100.0% | **+11.0** |
| MBPP | 32.8 / 42.8 · 1.00 · 83.2% | **46.4** / 46.4 · 1.00 · 99.6% | **+13.6** |

**Read this checkpoint with care: it straddles an environment change.** Steps 1-60
trained with always-first test splits, held-out (N-1) grading, and three repair
defects; steps 61-70 with per-step random splits, full-suite grading, and those
defects fixed. Any ck60 -> ck70 difference confounds "10 more steps" with "a
different reward definition". The code reward in particular got *stricter* in
exactly that window -- a rollout must now pass every test rather than N-1 -- which
is a candidate explanation for code not moving.

---

## Reading these

### Best numbers the project has produced

| benchmark | prior best | best now | which checkpoint | prior source |
|---|---|---|---|---|
| GSM8K | 69.0 | **73.5** | ck70 | 200-step ckpt, plain prompt |
| MATH-500 | 52.2 | **56.0** | ck70 | trained no-tool arm |
| HumanEval | 54.9 | **56.1** | ck50 | 200-step ckpt, plain prompt |
| MBPP | 41.4 | **46.4** | ck60 / ck70 | ck50 of the crashed run |

Every benchmark improves on the project's previous best. MATH-500 (+3.8 over the
old best) and MBPP (+5.0, against a 38.0 base-model no-tool baseline) are the
largest.

### A large share of the headline delta is the output contract, not capability

This is the same trap that produced the discredited +42.7 in `WRITEUP.md`, so the
lenient column is here to size it:

| benchmark | base strict -> lenient | ck70 strict | how much of +delta is format |
|---|---|---|---|
| GSM8K | 26.8 -> **55.4** (+28.6) | 73.5 | roughly 28.6 of the 46.7 |
| MATH-500 | 31.8 -> 39.4 (+7.6) | 56.0 | roughly 7.6 of the 24.2 |
| HumanEval | 44.5 -> 51.8 (+7.3) | 55.5 | roughly 7.3 of the 11.0 |
| MBPP | 32.8 -> **42.8** (+10.0) | 46.4 | roughly 10.0 of the 13.6 |

The base model frequently solves the problem and then states the answer in prose,
scoring zero under strict extraction. Answer rate goes 45.6% -> 99.0% on GSM8K.
Against the base model's **lenient** score the honest deltas are far smaller:

| benchmark | base lenient | ck70 strict | delta |
|---|---|---|---|
| GSM8K | 55.4 | 73.5 | **+18.1** |
| MATH-500 | 39.4 | 56.0 | **+16.6** |
| HumanEval | 51.8 | 55.5 | **+3.7** |
| MBPP | 42.8 | 46.4 | **+3.6** |

Both framings are real. "Learned to emit the answer format reliably" is a weaker
claim than "got better at mathematics", and the strict deltas alone do not
separate them. The lenient-baseline column is the conservative read.

### Trajectory across checkpoints 40 -> 50 -> 60 -> 70

| benchmark | base | ck40 | ck50 | ck60 | ck70 | 40 -> 70 | MDE (n) |
|---|---|---|---|---|---|---|---|
| GSM8K | 26.8 | 66.5 | 69.4 | 72.9 | **73.5** | **+7.0** | ~3.8 |
| MATH-500 | 31.8 | 51.6 | 51.6 | 53.0 | **56.0** | **+4.4** | ~6.2 |
| HumanEval | 44.5 | 51.8 | **56.1** | 55.5 | 55.5 | +3.7 | ~10.8 |
| MBPP | 32.8 | 45.6 | 45.8 | 46.4 | 46.4 | +0.8 | ~6.2 |

Four checkpoints separate what a two-point comparison could not.

**Math is still improving at step 70; code stopped around step 40-50.**
GSM8K rises monotonically 66.5 -> 73.5, clearing its ~3.8 MDE over the span.
MATH-500 was flat through ck50 then jumped +3.0 at ck70, its largest single-
checkpoint move. HumanEval and MBPP are **identical at ck60 and ck70 to one
decimal** and have not moved outside noise since step 40.

Fraction of each benchmark's total gain already present at step 40:

| benchmark | gain by ck40 | gain by ck70 | reached at step 40 |
|---|---|---|---|
| GSM8K | +39.7 | +46.7 | 85% |
| MATH-500 | +19.8 | +24.2 | 82% |
| HumanEval | +7.3 | +11.0 | 66% |
| MBPP | +12.8 | +13.6 | 94% |

**Most of what these runs achieved, they achieved in 40 optimizer steps.** The
30 steps after that bought GSM8K +7.0 and MATH-500 +4.4 and nothing measurable on
code -- and the ck60 -> ck70 leg is confounded by the environment change described
above.

It also reframes the training curves. Code reward oscillated 0.20-0.68 across
steps 40-63 and that variance read as "code has not converged"; the benchmark
numbers say the opposite -- code was flat because it had already stopped moving.
**Training-reward variance is not capability change.**

### Math tool use is falling while math accuracy rises

| benchmark | base | ck40 | ck50 | ck60 | ck70 |
|---|---|---|---|---|---|
| GSM8K | 0.99 | 0.82 | 0.67 | 0.51 | **0.35** |
| MATH-500 | 0.67 | 0.35 | 0.29 | 0.20 | **0.13** |
| HumanEval | 0.96 | 0.98 | 0.96 | 0.95 | 0.93 |
| MBPP | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Math tool use falls monotonically at every checkpoint while math accuracy rises.
The base model called the tool on 0.99 of GSM8K rollouts; ck70 calls it on 0.35.

**This is the finding most in tension with the project's framing.** GSM8K's best
score, 73.5, comes with roughly two thirds of rollouts never touching the sandbox,
and MATH-500's best, 56.0, uses the tool on about one rollout in eight. RL did not
teach this model to use a tool for math -- it taught it to answer math directly and
reserve the tool for cases it cannot do in its head, which is a defensible policy
but not a tool-augmented one. Code is the opposite: pinned at ~1.00 throughout, and
also the domain that stopped improving.

---

## What these tables do not support

- **No paired significance tests.** No McNemar, no bootstrap CIs. The base-vs-ck
  deltas are far larger than the MDEs (~3.8 / 6.2 / 10.8 / 6.2) so they are safe;
  the ck50-vs-ck60 differences are not.
- **Not comparable to earlier tables.** These use the EvalPlus prompt; every table
  in `progress_21_30.md` uses the plain prompt. The prompt is not neutral — it
  measurably *hurt* the base model on MBPP under the plain-vs-EvalPlus comparison
  (37.2 -> 33.0) while helping trained checkpoints, so mixing the two inflates any
  base-vs-trained delta. Both models here use the same prompt, which is what makes
  these tables internally sound.
- **Repair was off at eval, on during training** (`max_repair_turns: 1`). A
  train/eval mismatch, chosen because the stop-on-success and last-`<solution>`
  fixes landed after this run started, so an eval with repair would have exercised
  code the checkpoint never trained against.
- **The checkpoints trained with three repair defects** — grading the first
  `<solution>`, repairing already-passing solutions, accepting an empty
  `<solution>`. All fixed after the run began; none are in these weights.
- **`evalplus_prompt` and `code_fraction: 0.5` moved together** in this run, so
  neither is attributable.
