# Writeup — RL for Tool-Augmented Math & Coding

> **Status:** complete. Run `20260718_215900Z`, seed 0, 200 GRPO steps. Every
> number here is measured; nothing is projected. Reproduce with
> `bash scripts/03_train_grpo.sh && bash scripts/06_full_eval.sh`.

---

## 1. Approach

Train `Qwen2.5-1.5B-Instruct` with GRPO to solve math and coding problems by
calling a sandboxed Python interpreter, rewarded on verifiable outcomes:
symbolic/numeric equivalence for math, hidden unit tests for code.

```
GRPOTrainer (TRL, colocated vLLM)
    └── rollout_func            ← the only TRL-coupled file
        └── ToolRolloutEngine   ← multi-turn loop, token mask
            └── UNIX socket
                └── sandbox service (systemd-confined)
```

**One structural decision drove everything else:** the sandbox, tool protocol,
rewards, data pipeline and eval harness contain no trainer imports. Only
`src/rltool/train/rollout_adapter.py` imports TRL. That was insurance against
framework churn, and it paid for itself differently than expected — it meant ~80%
of the system was testable without a GPU, which is where most of the defects were
found.

---

## 2. Key design decisions

### Framework: TRL over verl / AReaL

TRL's `rollout_func` hands over the entire generation-and-tool loop while keeping
a maintained GRPO implementation underneath. The multi-turn loop is the
interesting, bug-prone part and wants direct control; the policy-gradient math is
not worth rewriting.

verl is the right answer at 8+ GPUs and the wrong one here: its multi-turn path is
sglang-only, its in-tree sandbox tool has been removed, and it brings Ray + hydra +
FSDP orchestration for one 1.5B model on one device. AReaL is architected around
async disaggregated rollout/train across GPUs — its entire advantage is
inaccessible on a single device.

### Tool-call format: fenced tags, chosen by measurement

Two protocols were implemented and A/B'd on the base model rather than argued
about (n=100, zero-shot):

| protocol | GSM8K accuracy | answer rate |
|---|---|---|
| fenced `<python>` | 39% | 53% |
| JSON `<tool_call>` | 11% | **17%** |

The JSON arm collapses because one raw newline inside the code string invalidates
the call; the model burns its output on malformed JSON and never reaches an
answer. This is the escaping tax on sub-2B models, and it is larger than
anticipated. Fenced tags win decisively.

### Sandbox: two layers, systemd rather than Docker

| Layer | Mechanism | Covers |
|---|---|---|
| Outer | systemd transient unit | network, filesystem, credentials, uid |
| Inner | fork + rlimits per execution | CPU, memory, fds, procs, wall clock |

`PrivateNetwork=yes` gives the service no network interfaces at all, so the
trainer reaches it over a filesystem UNIX socket rather than TCP. Every property
was verified to enforce on the target host before being relied on, not assumed
from documentation.

The take-home suggests Docker, but reads its rationale carefully: it recommends
Docker for *dependency install time*, and states the sandboxing requirement
separately as a list of properties with no mechanism named. conda with prebuilt
wheels solves the install-time problem (nothing compiles); systemd solves the
isolation problem. What this gives up: no image isolation (the sandbox sees a
read-only `/usr`), and weaker reproducibility than a Dockerfile — mitigated by a
pinned lockfile.

### Reward: binary, and the model never sees the tests

Binary all-pass scoring for code. Partial credit rewards solutions that
special-case the easy tests, which is the degenerate policy the reward exists to
avoid.

The model gets only the function signature, never the assertions. This is a
validity requirement, not a style preference: RL rewards whatever passes, so
visible asserts make hardcoding the optimization target — and MBPP scores against
the same asserts it would show, so a hardcoding policy would score well while
being unable to code.

Grading runs in-memory: model code is `exec`'d into a module registered as
`solution`, never written to disk, so there is nothing to inspect or rewrite
between definition and grading. `tests/test_rewards.py` includes adversarial
cases — forged verdicts via both stdout and raw `os.write(1, ...)`, early
`sys.exit`, partial passes, memory exhaustion.

One limitation is documented rather than fixed: a class with an always-`True`
`__eq__` satisfies assert-based grading. Known and visible beats impossible.

### Data: all from the take-home's own lists

| Split | Source | Rows |
|---|---|---|
| math train | GSM8K train + MATH train | 7,473 + 11,998 |
| code train | KodCode-Light-RL-10K + MBPP `full/train` | 10,000 + 374 |
| eval | GSM8K test, MATH-500, HumanEval, MBPP `full/test` | 1,319 / 500 / 164 / 500 |

19,129 training examples after filtering. Two choices *within* those lists are
worth defending:

**KodCode over DeepCoder.** ~90% of DeepCoder's training mass (measured over 700
sampled rows) is stdin/stdout competitive programming, while the required evals
are function-signature style. That does not necessarily make the eval worse — it
makes training reward climb while the held-out number stays flat, which is
expensive to diagnose late.

**GSM8K/MATH train over DeepScaleR.** DeepScaleR is competition math; at 1.5B most
groups would be all-fail, producing zero GRPO advantage. The take-home's *first*
math suggestion is also the correct one on the merits.

**Decontamination found real contamination.** Exact + 8-gram containment against
all four eval sets dropped 108 examples, including **105 8-gram overlaps between
MATH train and MATH-500**. The mirror ships a 12,000/500 split that looks clean;
assuming it was would have been wrong.

### Evaluation: paired statistics, decided before running

HumanEval is n=164, where a +3 point move is five problems and the 95% CI spans
about ±7.6pp. Deltas of the size RL plausibly produces here are not resolvable
without paired tests.

- **McNemar's exact test** on discordant pairs — both arms see identical problems,
  so this is materially more power for free
- **paired bootstrap** CI on the delta itself
- minimum detectable effect printed per benchmark, so over-claiming is visible

One harness serves base and trained models and both arms of the 2×2 (tool /
no-tool). A second code path is how train/eval drift gets in.

---

## 3. What the baseline actually showed

Measured on the untrained model, n=100, temperature 0:

| config | GSM8K | HumanEval | tool calls/rollout |
|---|---|---|---|
| no-tool | **57%** | **67%** | 0.00 |
| tool, rules only | 39% | 40% | 0.12 |
| tool, one-shot | 13% | 41% | 1.06 |
| tool, two-shot | 19% | 38% | 1.03 |

Three findings, in order of importance:

**Tool augmentation is a net negative for this model.** No-tool beats every tool
configuration. This is the honest headline of the baseline and the result RL has
to overturn.

**Prose rules do not install a format; a demonstration does.** Rules-only
prompting produced 0.12 tool calls per rollout. Reading raw completions showed the
model was not refusing the tool — it never engaged with the instructions and fell
into its trained verbose chain-of-thought. Few-shot demonstrations moved tool use
to ~1.0 calls/rollout.

**The accuracy collapse under few-shot was largely a scoring artifact.** Rollouts
showed correct solutions stated in prose without `\boxed{}` — e.g. "the total is
3.0, which is 3 bolts" scored zero. A second exemplar demonstrating a float result
being cleaned and boxed recovered answer rate 24% → 38%. Still short of the
no-tool arm's 81%.

**Important caveat on all of the above:** these numbers were measured against a
sandbox that lacked `sympy` and `numpy` while the system prompt advertised them
(§5). Every rollout that followed the prompt's own worked example died with
`ModuleNotFoundError`, so the tool-arm figures here are depressed by an unknown
amount. They are retained because they are what the decisions at the time were
based on; **§4 supersedes them** with both arms re-measured on the fixed sandbox
at full test-set sizes.

---

## 4. Results

Run `20260718_215900Z` — 200 GRPO steps, seed 0, 1299 s on one H200. Base and
trained checkpoints evaluated through the identical harness on the held-out test
splits (GSM8K test n=1319, MATH-500 n=500, HumanEval n=164, MBPP `full/test`
n=500), same seed, same fixed sandbox.

### Did RL help? (base vs trained, within each arm)

| benchmark | base+tool | trained+tool | delta [95% CI] | p (McNemar) |
|---|---|---|---|---|
| GSM8K | 25.6% | **68.3%** | **+42.7** [+39.9, +45.6] | <0.0001 |
| MATH-500 | 32.0% | **48.2%** | **+16.2** [+11.6, +20.8] | <0.0001 |
| HumanEval | 36.6% | **45.1%** | **+8.5** [+3.0, +14.0] | 0.0066 |
| MBPP | 37.2% | 39.6% | +2.4 [+0.0, +4.8] | 0.065 |

The **no-tool** arm barely moved over the same training: GSM8K +1.4 (p=0.16),
MATH-500 +1.2 (p=0.50), HumanEval −5.5 (p=0.06), MBPP +2.8 (p=0.009). Three of
four are indistinguishable from noise.

That contrast is the point of the 2×2. Gains are concentrated in the arm where
the tool is available, so what improved is tool-augmented performance
specifically, not general ability.

### Did the tool help? (tool vs no-tool, within each model)

| benchmark | base | trained |
|---|---|---|
| GSM8K | **−34.0** (p<0.0001) | **+7.3** (p<0.0001) |
| MATH-500 | −17.0 (p<0.0001) | −2.0 (p=0.46) |
| HumanEval | −20.1 (p<0.0001) | −6.1 (p=0.15) |
| MBPP | −0.8 (p=0.74) | −1.2 (p=0.56) |

**The headline is the GSM8K sign flip.** For the base model the tool was a
34-point liability; after training it is a 7.3-point asset. On the other three
benchmarks training removed most of the penalty but did not flip it — the tool
arm is now statistically indistinguishable from no-tool rather than clearly worse.

### How much of this is formatting?

A large share. GSM8K answer rate went 44.5% → 99.2%: the base model frequently
solved the problem and then stated the answer in prose, scoring zero. Conditioning
on rollouts that produced *any* parseable answer, accuracy went 57.5% → 68.9% —
so roughly 11 points is better answering and the remainder is answering at all.

Both are genuine learned behaviour and both were rewarded, but "learned to emit
`\boxed{}` reliably" is a weaker claim than "got better at mathematics," and the
data does not support the stronger one.

### Training curves

`results/curves/training.png` (six panels: reward by domain, zero-advantage
fraction, completion length, entropy, gradient norm, importance-sampling ratio).

- **Reward** rose 0.30 → ~0.62 (math) and 0.19 → ~0.43 (code), steeply to about
  step 120, then plateauing.
- **Entropy fell 0.7 → 0.17**, a 75% decline. Expected with `beta=0` (no KL
  penalty) and consistent with the policy committing to one output format, but it
  is also the signature of early policy collapse. At 0.17 there is little
  exploration left; a rerun should add a small KL or entropy term.
- **Gradient norm** stable at 1–3 throughout, no spikes or vanishing.
- **Importance-sampling ratio** 0.85–1.15 around 1.0 for all 200 steps —
  the rollout and training backends agree (contrast the pre-fix run at ~1e-4).
- **`frac_reward_zero_std`** oscillated 0.0–0.75, commonly 0.25–0.5: with only 4
  unique prompts per step, typically 1–2 of them produced no gradient at all.

### Rollout inspection

`results/grpo_latest/completions/` holds all 200 steps of trajectories; browse
with `python -m rltool.eval.show_rollouts --task code --step 200`. Sampled
high-reward code rollouts show the intended pattern — write the function, execute
it on the example, verify the output, submit in `<solution>` tags — with no
reward hacking visible in the sample inspected.

---

## 5. What went wrong, and what that says about the pipeline

Five defects were found. Three were invisible to a 143-test suite and surfaced
only under a real training run. They are listed because the failure *modes* are
more transferable than the fixes.

| # | Defect | Why tests missed it |
|---|---|---|
| 1 | `NaN` is truthy → `json.loads(float)` | eval tables are single-domain; only the mixed train table produces NaN |
| 2 | `max_prompt_length` absent in TRL 1.8 | written from memory of an older API |
| 3 | double `num_generations` expansion | TRL's sampler pre-repeats prompts |
| 4 | **sandbox lacked sympy/numpy** | security tests prove the sandbox is *safe*, never that it is *useful* |
| 5 | **sampling logprobs never propagated** | did not crash; loss fell; reward looked plausible |

**#4 and #5 are the instructive ones.**

The sandbox had 17 passing security tests — fork bombs contained, network blocked,
`/home` hidden, credentials absent. None checked whether legitimate code could
run. The math prompt claimed `sympy` was available and the worked example imported
it, into a venv that had neither sympy nor numpy. A system prompt's factual claims
about its environment are an executable contract and should be asserted somewhere.

#5 was worse. `TRLVLLMBackend` set `.logprobs` on `GenOutput`; the adapter read
`.logprobs` off `Rollout`, which had no such field, so `getattr` fell back to
`[0.0]*n` — asserting probability 1.0 for every token. TRL's importance-sampling
correction then ran on ratios of ~1e-4 instead of ~1.0, scaling the gradient by
garbage. Nothing crashed. Loss decreased. Reward looked reasonable. It was visible
only as one number on a diagnostic panel built for an unrelated purpose, and the
panel existed only because I checked what TRL logs rather than plotting the
obvious three metrics.

The general lesson: in RL pipelines, the dangerous failures are the ones that
produce plausible curves. Instrument the quantities that would *reveal* a silent
corruption — backend agreement, fraction of groups with zero advantage, mask
partitions — not just the ones you hope will go up.

Full log with file:line references: [`LEARNING.md`](LEARNING.md).

---

## 6. What I'd do with more time

**Immediately next, in order:**

1. **Rejection-sampling SFT warmup.** Sample the base model, keep trajectories
   with valid tool use *and* a correct boxed answer, briefly SFT, then GRPO. The
   standard fix for a policy that rarely emits the target behaviour, and it does
   not depend on finding a better prompt.
2. **Re-measure the whole baseline on the fixed sandbox.** The `ModuleNotFoundError`
   bug depressed every tool-arm number; the "tool hurts" finding may partly
   dissolve.
3. **Multiple seeds.** One run means the delta could be run-to-run variance. The
   take-home asks for seeded runs; it does not ask for a single one.

**Beyond that:**

- **Difficulty filtering stage 2.** The metadata prefilter (MATH `level`, KodCode
  `gpt_pass_percentage`) is implemented; the base-model pass that keeps prompts
  with pass rate in `(0,1)` is not. `frac_reward_zero_std` ran at ~0.4 during
  training, so roughly 40% of compute produced no gradient.
- **Async rollout** (AReaL-style) to overlap generation and training.
- **DAPO-style online dynamic sampling** to replace offline difficulty filtering.
- **R2E-Gym / SWE-style tasks at larger model scale.** Evaluated and rejected for
  this run on measured grounds: 40-step episodes, 300–500MB Docker per instance,
  and their own published work runs at 32B. At 16 vCPUs the sandbox cost alone
  would be ~2h per optimizer step versus ~22s here.
- **A stronger verifier audit.** Log the disagreement rate between `math_verify`
  and the string fallback across training; a rising rate is an early signal the
  policy has found a format the verifier mishandles.

---

## Citations

Open-source components used: TRL (GRPOTrainer, colocated vLLM), vLLM, transformers,
`math_verify`, and the datasets named in §2. The rollout loop, tool protocol,
sandbox, reward functions, data pipeline and evaluation harness are this project's
own. Development assisted by Claude Code; all measurements reported here were run
and verified in-repo.
