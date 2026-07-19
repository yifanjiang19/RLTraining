# Progress log — tool semantics and the repair loop

Continues from the point where the tool-call analysis was added to
[`new_prompt.md`](new_prompt.md).

---

## 1. A measurement label that was wrong

Reported earlier: *"55% of HumanEval tool calls never run."*

Challenged on the grounds that the harness detects `<python>` and executes it, so
"never run" should be impossible. Correct — the label was wrong, not the harness.

Verified: **all 88 such blocks executed and returned a result.** What they contain
is a function definition with no invocation:

```
<python>
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    numbers.sort()
    ...
</python>
<result>
[no output]          <- executed successfully; a bare def prints nothing
</result>
```

The correct statement is **"defines a function but never calls it"**. The sandbox
did its job; the model asked a question with no answer. Table label corrected in
`new_prompt.md`.

### How the tool is actually used

Measured over every `<python>` block in the dumped rollouts, base model, few-shot:

| benchmark | rollouts | tool calls | defines a fn | prints something | uses `assert` | defines but never calls it |
|---|---|---|---|---|---|---|
| GSM8K | 1319 | 1314 | 0% | 96% | 0% | 0% |
| MATH-500 | 500 | 339 | 4% | 95% | 0% | 0% |
| HumanEval | 164 | 159 | 98% | 45% | 0% | **55%** |
| MBPP | 500 | 503 | 100% | 79% | 0% | 21% |

Three observations:

- **Math uses the tool as a calculator** — 0% define functions, ~96% print. That
  is the intended usage and the model does it.
- **HumanEval and MBPP diverge sharply** (55% vs 21% never calling), despite the
  same model, tool and prompt. HumanEval hands over a signature to complete, which
  invites filling in a body; MBPP gives a plain-English description, which invites
  writing *and demonstrating*. A framing effect from the benchmark itself.
- **Zero calls anywhere use `assert`** — 0 of 2,315. The model never states an
  expected result and checks it.

---

## 2. What the tool is, and what it is not

One tool serves both domains: a Python sandbox behind `<python>`/`<result>`. Math
computes an answer; code defines and sometimes exercises a function. Same executor,
protocol and client.

The asymmetry is in reward. Confirmed by reading `grpo.py:79`, the entire unit-test
verdict collapses to:

```python
rewards[i] = verdict.reward       # 1.0 or 0.0
```

`verdict.passed`, `verdict.total` and `verdict.detail` — which holds the assertion
messages — are all discarded. The sequence is:

```
1. model writes <python>...</python>
2. sandbox runs ONLY that code
3. model sees <result> — output of its own code, never the tests
4. ...repeat, max 3 calls...
5. rollout ENDS
6. hidden tests run  ->  1.0 or 0.0
7. GRPO uses that scalar
```

Steps 6-7 sit outside the rollout, so **there was no path by which a test failure
could reach the model.** That was deliberate — showing tests makes hardcoding the
optimization target, and MBPP grades against the same asserts it would show — but
it also meant the model could not distinguish "9/10 passed" from "syntax error".

---

## 3. Adding a repair loop

Proposal: run the generated code against unit tests, return the result, let the
model produce a corrected version.

### The trap

Assertion messages *contain the tests*:

```
AssertionError: assert remove_Occ("hello","l") == "heo"
```

That names the input and the expected output. Feeding it back **is** showing the
grading key. So the loop requires a public / held-out split.

### Feasibility

| dataset | tests per problem | splittable |
|---|---|---|
| **KodCode** (training) | median 6 test fns | 93% have >= 2 |
| HumanEval | median 7 asserts | 96% have >= 3 |
| MBPP | exactly 3 asserts | 100%, leaving 2 for grading |

### Design as built

```
model writes <solution>
   |
run PUBLIC tests (1 of N)
   |
<test_result> 0/1 passed
              SyntaxError: expected ':'
              Fix the function and give the corrected version.
   |
model revises -> <solution>
   |
reward on HELD-OUT tests (N-1)          <- never shown
```

`n_public = 1`, chosen to maximise held-out tests for reward soundness.

### A known weakness, accepted deliberately

With one public test, the feedback is usually a false reassurance. Demonstrated:

```python
def max_product(n):        # ignores negatives -- WRONG
    n = sorted(n)
    return n[-1] * n[-2]

public   max_product([1,5,3,7,9]) == 63       ->  1/1 PASSED
held-out max_product([-1,-3,-5,2,4]) == 15    ->  reward 0.0
```

The public test is typically the easy case; bugs live in the held-out edge cases.
So repair fires meaningfully only on gross failures — syntax errors, exceptions,
wrong signature — and stays silent on the logic errors it was built to catch.

A half-split (`n_public = n // 2`) would catch more, at the cost of held-out tests;
KodCode's median of 6 makes that comfortable there and tight on MBPP's 3. The flat
1 was chosen. `split_tests(task, n_public=...)` takes the parameter either way.

### Implementation

| piece | where |
|---|---|
| test splitting | `rewards/code_reward.py` — `split_tests()`, handles all three test shapes |
| public-only runner | `code_reward.py` — `run_public_tests()`, a separate entry point from `grade_code` so the two cannot be confused at a call site |
| feedback rendering | `tools/protocol.py` — `render_test_result()` |
| repair turn | `tools/loop.py` — fires when a rollout stops calling tools, has a `<solution>`, and has budget |
| held-out reward | `train/grpo.py` — applies `split_tests` when repair is enabled |
| flags | `--repair-turns N`; `max_repair_turns` in the training config; default 0 |

Splitting keeps any shared preamble (imports, fixtures) in **both** halves so each
runs standalone — verified for pytest-style tests. Tasks with too few tests fall
back to an empty public half: no feedback, reward still sound.

### Safeguards

Three tests were added before running anything:

- **`<test_result>` is masked out of the loss** — environment output, exactly like
  `<result>`. Verified by decoding both mask partitions and asserting by content,
  plus that the logprob array stays aligned. An unmasked-observation bug earlier in
  this project corrupted a whole training run silently, so this was checked first.
- **Repair does not fire without budget.**
- **Math rollouts can never repair** — `code_tasks` is `None` for math.

149 tests pass.

---

## 4. All six settings on all four benchmarks

Regenerated from `results/fin_*.json` (not transcribed): `fin_base_both`,
`fin_base_rules`, `fin_base_reason`, `fin_trained_both`. Base model
`Qwen/Qwen2.5-1.5B-Instruct`; trained checkpoint `results/grpo_latest` =
run `20260718_215900Z`, 200 GRPO steps, 8 prompts/step. Both at temperature 0,
seed 0, `max_tool_calls=3`, through the one harness in `eval/harness.py`.
Held-out test splits: GSM8K n=1319, MATH-500 n=500, HumanEval n=164, MBPP n=500.

Cells are **strict / lenient · tool calls per rollout**.

| setting | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| no tool | 60.3/71.3 · 0.00 | 52.0/54.2 · 0.00 | 58.5/58.5 · 0.00 | 38.0/38.0 · 0.00 |
| rules only | 34.8/55.8 · 0.04 | 40.4/44.6 · 0.05 | 36.6/36.6 · 0.00 | 38.0/38.0 · 0.00 |
| few-shot | 26.7/55.5 · 0.99 | 31.2/39.4 · 0.67 | 44.5/51.8 · 0.96 | 37.2/38.4 · 1.00 |
| reason-first | 41.2/56.3 · 0.95 | 29.2/34.6 · 0.69 | 36.6/39.6 · 0.55 | 38.8/38.8 · 0.98 |
| **trained tool** | **69.0/69.0 · 1.00** | 48.4/48.6 · 0.71 | 54.9/54.9 · 1.00 | 39.6/39.6 · 1.00 |
| trained no-tool | 61.3/71.0 · 0.00 | 52.2/53.4 · 0.00 | 57.9/57.9 · 0.00 | 40.2/40.2 · 0.00 |

Answer rate (fraction producing any parseable answer), same cells:

| setting | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| no tool | 82.5% | 85.2% | 100.0% | 99.2% |
| rules only | 57.2% | 75.4% | 89.0% | 99.4% |
| few-shot | 45.2% | 67.6% | 79.3% | 97.4% |
| reason-first | 69.1% | 67.6% | 87.8% | 99.2% |
| **trained tool** | **99.4%** | 90.2% | 99.4% | 100.0% |
| trained no-tool | 83.2% | 86.0% | 100.0% | 99.0% |

What the three columns together show:

**Training drove tool use to the ceiling and closed the strict/lenient gap.**
The trained tool arm calls the tool on 1.00 of GSM8K, HumanEval and MBPP
rollouts, and its answer rate reaches 99.4-100%. Its strict and lenient scores
are equal on three of four benchmarks — meaning there is no longer a population
of rollouts that solved the problem and then stated the answer in prose. The base
model with the *same* few-shot prompt answers only 45.2% of GSM8K strictly. Much
of the headline gain is the output contract being learned, not mathematics.

**GSM8K is the only benchmark where the tool is a net asset after training**
(69.0 tool vs 61.3 no-tool). On MATH-500, HumanEval and MBPP the trained tool arm
still sits at or below trained no-tool; training removed most of the tool penalty
rather than converting it to a gain.

**MATH-500 is the exception in both directions.** It is the only benchmark where
trained tool use stays off the ceiling (0.71), and the only one where the trained
tool arm loses to its own no-tool arm by more than noise-adjacent margins
(48.4 vs 52.2). Consistent with section 1: the tool prompt suppresses the prose
reasoning that decides *what* to compute, which matters most on the benchmark
with the least routine arithmetic.

**`rules only` is a null condition.** 0.04 / 0.05 / 0.00 / 0.00 calls per
rollout — on both code benchmarks it never called the tool once across 664
problems. Its scores are the no-tool model's minus whatever describing an unused
tool costs, which on HumanEval is 21.9 points.

Regenerate with `results/fin_*.json` as the source; do not transcribe these
numbers by hand.

---

## 5. Open

The base-model A/B (`--repair-turns 0` vs `1`, HumanEval + MBPP) is running. The
first arm completed:

| repair | HumanEval | MBPP |
|---|---|---|
| 0 | 41.5 / 50.0 | 37.4 / 38.6 |
| 1 | *pending* | *pending* |

**Expectation: little movement**, for two measured reasons. With one public test
the feedback is usually "1/1 passed" even when the solution is wrong. And the base
model already ignores execution feedback — 40 rollouts received a tool error, 1
retried, 0 recovered; 55% of its calls do not invoke the function it just wrote.

If the A/B shows no change, the bottleneck is the model's capacity to act on
feedback rather than the feedback's availability, and that is the honest finding to
record — the same shape as the rules-only setting, where 0.04 tool calls per
rollout meant there was no behaviour for RL to reinforce.

### Note on the first attempt

The `repair-turns=1` arm produced an empty log on its first run — the process
exited after model load with no error and no output. Re-running rather than
reporting the gap. Worth watching: a silent early exit is the same shape as the
`NameError` that half-failed an earlier sweep while still printing plausible
numbers for the arm that did complete.
