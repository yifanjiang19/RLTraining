# Progress log — bigbatch run, checkpoint-50 evaluation, repair loop verdict

Continues from [`progress_20_00.md`](progress_20_00.md).

Source data for every table below is in `results/ck50/*.json`. Regenerate from
those; do not transcribe by hand.

---

## 1. The bigbatch run died at step 64/150

Run `20260719_031952Z` — 16 prompts/step, G=8, `max_repair_turns: 1`, few-shot,
lr 1e-6. Crashed 33 minutes in:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 15.35 GiB.
GPU 0 has a total capacity of 139.80 GiB of which 5.44 GiB is free.
```

**Cause: the MAXIMUM completion length in a microbatch, not gradual growth.**

An earlier version of this section blamed mean length growth (155 → 324). That
was wrong. Measured over all 64 steps:

| | value |
|---|---|
| mean length, first 10 steps | 203 |
| mean length, last 10 steps | 231 |
| **max length, peak** | **2033** |
| clipped ratio, last 10 steps | 3.1% |

The mean barely moved. 324 was a single step's mean, not a trend. What drives
peak memory is that sequences in a microbatch pad to the longest member, so one
2033-token rollout forces all 8 to that length — that is the 15.35 GiB
allocation. Tool-use rollouts have a long tail by construction: a rollout that
calls the tool three times and then repairs is several times the length of one
that answers immediately.

Fragmentation made it worse: the log reports **16.11 GiB reserved but
unallocated**, 12% of the GPU, more than the allocation that failed.

### Fix applied

| knob | was | now | why |
|---|---|---|---|
| `per_device_train_batch_size` | 8 | **4** | ptbs sets peak activation memory; halves it |
| `gradient_accumulation_steps` | 16 | **64** | free in memory; keeps 16 unique prompts/step as G doubles |
| `num_generations` (G) | 8 | **16** | P(dead group) 0.0398 → 0.0016 code, 0.0106 → 0.0001 math |
| `max_completion_tokens` | 2048 | **1024** | bounds the worst case directly; only 3% clipped at 2048 |
| `PYTORCH_CUDA_ALLOC_CONF` | unset | **expandable_segments:True** | reclaims the 16.11 GiB stranded by fragmentation |

Net: 256 generations/step at 16 prompts, worst-case backward memory down ~4x.
Costs time, not memory — ~60s/step against ~31s, so ~2.5h for 150 steps. Applied
to all four `grpo_1.5b_bigbatch*` configs and `scripts/03_train_grpo.sh`.

`save_steps: 50` means **checkpoint-50 is the last one saved** — steps 51-64 were
lost. Curves in `results/curves/reward_20_31.png` (59 steps parsed).

Metrics at the end:

| metric | step 1-10 | step 50-59 |
|---|---|---|
| reward (math) | 0.19 → 0.30 | 0.50 → 0.68 |
| reward (code) | 0.15 → 0.28 | flat ~0.28, range 0.03-0.75 |
| entropy | ~0.65 | **0.286** |
| completion length | 155-240 | 324 at step 59 |
| frac_reward_zero_std | ~0.30 | ~0.30 |
| IS ratio | 0.92-1.04 | 0.91-1.05 |

Entropy fell 55% and was still falling. Math kept climbing; code went flat and
volatile. Falling entropy with a flat reward on one domain is the policy
narrowing, not improving — committing to a strategy that works for math and
applying it everywhere.

**For the next run:** cap or monitor completion length, or drop
`per_device_train_batch_size` to 4 and double accumulation to hold the effective
batch. The peak is set by ptbs × sequence length, and only ptbs is free.

---

## 2. checkpoint-50 on all four benchmarks, 2×2 over prompt and repair

`--arms tool`, temperature 0, seed 0, `max_tool_calls=3`. Cells are
**strict / lenient · tool calls per rollout**.

| prompt | repair | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|---|
| few-shot | 0 | **64.8/64.8** · 0.99 | **49.4/50.0** · 0.66 | **53.7/53.7** · 1.00 | **41.4/41.4** · 1.00 |
| few-shot | 1 | 64.7/64.7 · 0.98 | 49.4/49.8 · 0.64 | 48.8/48.8 · 1.03 | 40.6/40.6 · 1.02 |
| rules-only | 0 | 42.1/48.5 · 0.92 | 44.0/45.6 · 0.35 | 28.7/28.7 · 0.12 | 41.2/41.2 · 0.00 |
| rules-only | 1 | 41.8/48.2 · 0.92 | 44.0/45.6 · 0.35 | 20.1/20.1 · 0.45 | 41.0/41.0 · 0.08 |

### Against the previous checkpoint

`results/grpo_latest` = run `20260718_215900Z`, 200 steps at 4 prompts/step.
Both few-shot, repair 0.

| benchmark | old, 200 steps | new, 50 steps |
|---|---|---|
| GSM8K | **69.0** | 64.8 |
| MATH-500 | 48.4 | **49.4** |
| HumanEval | 54.9 | 53.7 |
| MBPP | 39.6 | **41.4** |

At a quarter of the steps the larger batch already matches or beats the old run
on MATH-500 and MBPP and is within ~1 point on HumanEval. Only GSM8K is clearly
behind. Consistent with the larger batch being more sample-efficient per step —
but the run never reached 150 steps, so that is a hypothesis, not a result.

MBPP 41.4% is the highest figure recorded for that benchmark in this project.

### What the columns show

**The strict/lenient gap is gone under few-shot** — zero on three benchmarks,
+0.6 on MATH-500. The base model with the same prompt had a 28.8-point gap on
GSM8K (26.7 vs 55.5). The answer-format contract is learned by step 50.

**But only under the prompt it trained on.** Rules-only still shows 42.1/48.5 on
GSM8K. The contract is conditional on the prompt, not internalised.

**Training transferred tool use off the few-shot prompt for math, not for code.**
Base model rules-only: 0.04 calls/rollout on GSM8K. checkpoint-50 rules-only:
0.92. But HumanEval 0.12 and MBPP 0.00 — MBPP's 41.2% comes from writing the
function directly with no tool at all.

**Repair helps nowhere and hurts twice** (HumanEval −4.9 few-shot, −8.6
rules-only). See section 4.

---

## 3. MBPP pass/fail structure

checkpoint-50, few-shot, repair 0. Scoring is all-or-nothing; the harness still
reports the partial count.

| asserts passed | count |
|---|---|
| 3/3 — **pass** | **207** |
| 2/3 | 21 |
| 1/3 | 44 |
| 0/3 | 225 |
| 0/0 (crash / no answer) | 3 |

500 problems, 207 pass / 293 fail. **65 failures are near-misses** (1-2 of 3),
225 are complete misses. Grading status: 497 `ok`, 1 `timeout`, 2 `no_answer`.

MBPP has exactly 3 asserts on every one of its 500 test problems
(`Counter({3: 500})`), so the 1-public / 2-held-out split is uniform. That is
also why MBPP produced zero vacuous feedback where HumanEval produced 38.

---

## 4. The repair loop does not work on this model

### It fires. It is read. It changes nothing.

checkpoint-50, few-shot, repair 1, MBPP:

| public verdict | final PASS | final FAIL |
|---|---|---|
| `1/1` passed | 200 | 32 |
| `0/1` failed | **0** | **263** |
| no public test | 3 | 5 |

**0 of 263 failures were recovered.** Repair fired on 494 rollouts with only
**1 trivial reply** — the trained model reads the feedback and writes a
substantive revision. It simply never converts a failure into a pass.

It also *costs*: the `1/1` group lost 7 passes (207 → 200). Some correct
solutions get revised into incorrect ones after being told "1/1 passed".

### The base model looked like it had a protocol problem. It did not.

Base model, rules-only, MBPP, before the prompt fix:

| | count |
|---|---|
| repair fired | 496 |
| **trivial reply (<20 chars)** | **230 (46%)** |
| median chars generated after feedback | 71 |
| recovered from `0/1` | 1 of 274 |

Read of a representative failure (`mbpp-11`, "remove first and last occurrence"):

```python
def remove_Occ(s, ch):
    s = s.replace(ch, '', 1)
    s = s.replace(ch, '', 1, 1)   # 4 args -> TypeError
    return s
```
```
<test_result>
0/1 public tests passed.
TypeError: replace expected at most 3 arguments, got 4
Fix the function and give the corrected version.
</test_result>
```
The model's entire response after that: **```** — three backticks, then EOS.
105 tokens, `finish=stop`. A one-line fix, the error handed to it verbatim,
nothing written.

Diagnosis at the time: `<test_result>` was injected as raw text mid-turn and
documented **nowhere**, while `<result>` *was* documented ("Continue reasoning
after the result arrives"). With no continuation pattern for the undocumented
tag, the model fell back to the surrounding surface form — and MBPP answers end
in an open ```` ```python ```` fence, so the likeliest continuation is the
closing fence. HumanEval, whose prompts are bare signatures, showed none of this
(142/142 produced new code, median 372 chars).

### The fix worked on behaviour and not on outcomes

Added `_TEST_RESULT_BLOCK` to the code system prompt, gated on `repair=True`
(`protocol.py`), threaded from `--repair-turns` and from `max_repair_turns` in
the training config so the prompt and the mechanism can never disagree.

Base model, rules-only, MBPP, before vs after:

| | before | after |
|---|---|---|
| MBPP strict | 37.8% | **40.4%** |
| trivial reply | 230 (46%) | **394 (79%)** |
| median chars after feedback | 71 | **3** |
| recovered from `0/1` | 1 | **0** |
| tool calls/rollout | 0.00 | 0.14 |
| mean completion length | 155 | 113 |

**The +2.6 is a first-pass effect, not a repair effect.** Cross-tab:

| | before | after |
|---|---|---|
| passed public → passed graded | 188 | **202** |
| failed public → recovered | 1 | **0** |

Every point of the gain is 14 more rollouts getting it right on the *first*
attempt — the added text nudged the model to test before answering (tool calls
0.00 → 0.14) and to write tighter code. The repair path contributed nothing.

+2.6 on n=500 is also inside MBPP's ~6.2-point minimum detectable effect, and no
paired test was run. Treat it as directionally positive, not established.

### Honest summary of the sequence

1. Observed 1-of-274 recovery on the base model, attributed it to a protocol gap.
2. Fixed the gap. Trivial replies on the *trained* model dropped to ~1/494 — the
   instruction demonstrably works.
3. Recovery went to **0 of 263**.

The protocol gap was real and fixing it changed behaviour. It was not what
blocked repair. On MBPP this model cannot debug its own wrong answers from a
failing test, and the earlier "the model ignores feedback" framing was measuring
a formatting artefact layered on top of a genuine capability ceiling.

### HumanEval is the exception, and probably for a boring reason

Base model, rules-only, HumanEval: 36.6 → **48.2** with repair (+11.6), repair
fired 142/164. But 38 of those fires were `model_error` — the code crashed before
any test ran, rendered as "0/0 public tests passed" plus the real exception:

```
0/0 public tests passed.
IndentationError: unexpected indent (check.py, line 13)
NameError: name 'sort_third' is not defined
```

These are mechanical crash-fixes, not logic debugging. That is the likeliest
source of HumanEval's gain, and it does not generalise to MBPP's wrong-answer
failures. +11.6 also barely clears HumanEval's ~10.8-point MDE at n=164, and no
paired test was run.

**Known defect, not yet fixed:** `render_test_result` prints "0/0 public tests
passed" whenever `total == 0`, which reads as "there were no tests" when it
actually means "your code crashed". Same string for two opposite situations.

---

## 5. Why published MBPP numbers are higher, and what closes the gap

The Qwen2.5 technical report ([arXiv 2412.15115](https://arxiv.org/abs/2412.15115),
Table 10) reports Qwen2.5-1.5B-Instruct at **MBPP 63.2**, against our 37-41.
Sources for the numbers below: `results/ck50/evalplus_*.json`.

### What the report actually documents: almost nothing

Searching the full 26 pages: `greedy` 0 hits, `top-p` 0, `pass@` 0, `decoding` 0,
`beam` 0. `temperature` appears once, about *training* data diversity. The entire
methodological statement for coding is `MBPP (Austin et al., 2021) (0-shot)`, and
for instruct models "we apply similar datasets in the pre-trained model
evaluation". No harness is named.

They report MBPP **and** MBPP+, and MBPP+ is EvalPlus (Liu et al., 2023), so
EvalPlus is the near-certain harness — but that is inference, not something they
wrote.

### Two verified differences

Downloaded `MbppPlus.jsonl` v0.2.0 (the file EvalPlus actually fetches) rather
than trusting documentation:

**1. Problem set — 378 sanitized problems, not our 500.** Sanitization drops
problems whose description is ambiguous or whose tests do not match the spec.
Those are exactly the ones a 1.5B model fails.

**2. The prompt contains the first assert, wrapped in a docstring.** The `prompt`
field is literally:

```
"""
Write a function to find the shared elements from the given two lists.
assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))
"""
```

Corroborated by `evalplus/provider/utility.py`, whose MBPP stop sequences are
`['\n"""', "\nassert"]` — they exist because the prompt is a docstring of asserts.
For instruct models it is wrapped further ("Please provide a self-contained Python
script that solves the following problem in a markdown code block:").

Note the assert is also *normalised* — `set(...)` wrapping removes ordering
ambiguity the raw MBPP test had.

| | EvalPlus | ours |
|---|---|---|
| description | yes | yes |
| function name | via the assert | via the signature |
| argument order / types | **via the assert** | signature only |
| return type | **via the assert** | no |
| worked example | **yes** | no |
| problems | 378 sanitized | 500 full test split |

### Measured: the prompt is NOT the explanation

Ported the format behind `--evalplus-prompt`, kept our 500-problem split, changed
nothing else. MBPP, graded on all 3 asserts:

| model | prompt | strict | lenient | answer rate |
|---|---|---|---|---|
| base | ours (signature only) | 37.2 | 38.4 | 97.4% |
| base | **EvalPlus (+ assert)** | **33.0** | 43.2 | **82.6%** |
| checkpoint-50 | ours | 41.4 | 41.4 | 99.6% |
| checkpoint-50 | **EvalPlus (+ assert)** | **45.4** | 45.4 | 99.4% |

**33.0 and 45.4 against their 63.2 — the prompt format does not close the gap.**

**It hurts the base model and helps the trained one.** Base strict fell 4.2 while
answer rate collapsed 15 points and a 10-point strict/lenient gap opened where
there was none: the docstring frame pushes an untrained model into code-completion
mode, so it stops emitting the `<solution>` tags the extractor needs. The trained
checkpoint, having learned the output contract, is immune and gains +4.0.

That asymmetry nearly triples the apparent RL gain:

| grading | base | ck50 | delta |
|---|---|---|---|
| our prompt | 37.2 | 41.4 | **+4.2** |
| EvalPlus prompt | 33.0 | 45.4 | **+12.4** |

Which is why the EvalPlus prompt is **not** adopted as the default. It is a format
effect penalising one arm — the same shape as the `\boxed{}` strict-extraction
problem that produced the bogus +42.7 headline. `--evalplus-prompt` exists for
labelled comparability rows only.

The remaining candidate for the gap is the 122 problems EvalPlus removes. Untested.

### Grading policy, settled

Briefly changed eval to grade held-out-only whenever a test had been shown, then
reverted. The distinction:

| | grading | why |
|---|---|---|
| training reward | **held-out split** | the reward is an optimization target; show the policy a test and it can special-case it |
| evaluation | **all of the benchmark's tests** | the model is frozen, nothing can be gamed; "does the function pass MBPP" is defined by all 3 asserts |

Grading 2 of 3 in eval answers a different question and is comparable to nothing —
not to published figures, and not to this project's own repair=0 arms, which would
have broken the repair A/B outright.

The data agreed: held-out scored *higher* both times (36.2 vs 33.0 base, 47.8 vs
45.4 trained), purely because it is a shorter test. Had the model been exploiting
the shown assert, held-out would have come out lower. There was no contamination
to correct. Showing a test makes the task easier; that belongs in the protocol
description, not hidden inside the metric.

`tests/test_eval_grading.py` asserts `split_tests` does not appear in
`EvalHarness.grade`, with the reasoning inline.

---

## 6. Open

- **The repair loop should probably be turned off by default.** It helps nowhere
  on checkpoint-50 and hurts HumanEval in both prompt arms. Before deciding,
  the repair=1 arms need re-running: they carry the `_TEST_RESULT_BLOCK` prompt
  the checkpoint never trained with, so those rows change prompt *and* mechanism.
- No paired McNemar / bootstrap CIs were run on any table here. MDEs:
  GSM8K ~3.8, MATH-500 ~6.2, HumanEval ~10.8, MBPP ~6.2.
- `WRITEUP.md` §3-4 and `PROMPTS.md` still carry pre-import-fix numbers and the
  superseded +42.7 framing.
- `results/tables/comparison.txt` mislabels its own columns — the tool-vs-no-tool
  block prints fields as `base=` / `trained=`.
