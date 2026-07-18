# RL for Tool-Augmented Math & Coding

Train `Qwen2.5-1.5B-Instruct` with GRPO to solve math and coding problems by
calling a sandboxed Python interpreter, rewarded on verifiable outcomes
(symbolic/numeric match for math, hidden unit tests for code).

Design rationale for every choice lives in [`PLAN.md`](PLAN.md); the exact prompt
text for each experimental setting is in [`PROMPTS.md`](PROMPTS.md); results and
analysis in [`WRITEUP.md`](WRITEUP.md); engineering lessons in
[`LEARNING.md`](LEARNING.md).

---

## Quick start

```bash
bash scripts/00_setup.sh          # conda envs, sandbox install, model download
bash scripts/01_prepare_data.sh   # build + decontaminate train/eval parquet
bash scripts/02_eval_base.sh      # baseline (also the "is the tool loop alive?" gate)
bash scripts/03_train_grpo.sh     # THE MAIN RUN
bash scripts/04_eval_trained.sh   # post-training eval, identical harness
bash scripts/05_compare.sh        # paired before/after with significance tests
```

**Main run, exact command:**

```bash
python -m rltool.train.grpo --config configs/grpo_1.5b.yaml
```

Seeded from `configs/grpo_1.5b.yaml` (`seed: 0`).

### Requirements

- 1× H200 (or any ≥48 GB GPU)
- **passwordless sudo** — the sandbox is a systemd transient unit.
  `scripts/run_sandbox.sh` fails with a clear message if `sudo -n` does not work.
- Linux with systemd (verified on systemd 255)

---

## Architecture

```
                 ┌──────────────────────────────────────┐
   train ───────▶│  GRPOTrainer (TRL)                   │
                 │    colocated vLLM, weight sync       │
                 └───────────────┬──────────────────────┘
                                 │ rollout_func   ← only TRL-coupled file
                 ┌───────────────▼──────────────────────┐
                 │  ToolRolloutEngine                   │
                 │    multi-turn loop + token mask      │
                 └───────────────┬──────────────────────┘
                                 │ UNIX domain socket
                 ┌───────────────▼──────────────────────┐
                 │  sandbox service                     │
                 │    systemd: PrivateNetwork,          │
                 │    ProtectHome, ProtectSystem,       │
                 │    DynamicUser + per-exec rlimits    │
                 └──────────────────────────────────────┘
```

Only `src/rltool/train/rollout_adapter.py` imports TRL. The sandbox, tool
protocol, rewards, data pipeline and eval harness are framework-independent and
testable without a GPU.

---

## The tool

### Call format

The model signals a call with a fenced block; generation stops at `</python>`,
the code runs, the result is appended, generation resumes:

```
<python>
import sympy as sp
print(sp.solve('x**2 - 4'))
</python>
```
→
```
<result>
[-2, 2]
</result>
```

Final answers: `\boxed{...}` for math, `<solution>...</solution>` for code.

Both this and Qwen's native JSON `<tool_call>` format are implemented
(`src/rltool/tools/protocol.py`). The fenced form avoids JSON-escaping multi-line
Python, a known failure mode for small models; the JSON form is what the chat
template was trained on. Which wins is measured, not assumed — see
**Known issues** below, where the current measurement is unfavourable to both.

Limits: 3 calls per rollout, 5 s each, results truncated to 1500 chars.

### Token masking

`completion_mask` is 1 for model-generated tokens, 0 for sandbox output. Tool
results are observations, not actions — training on them teaches the model to
predict sandbox output, and it fails silently. TRL consumes this through the
`env_mask` key, which `GRPOTrainer` folds into the loss mask
(`loss_mask = completion_mask * tool_mask`).

Guarded by `tests/test_loss_mask.py`, which decodes both mask partitions and
asserts *by content* that no tool output reaches the trained tokens.

### Sandbox

| Layer | Mechanism | Covers |
|---|---|---|
| Outer | systemd transient unit | network, filesystem, credentials, uid |
| Inner | fork + rlimits per execution | CPU, memory, fds, procs, wall clock |

`PrivateNetwork=yes` gives the service no network interfaces at all, so the
trainer reaches it over a **filesystem UNIX socket** rather than TCP.

`tests/test_sandbox_security.py` (17 tests) runs against the live service: fork
bombs, infinite loops, 64 GB allocations, socket opens, DNS, writes to `/etc` and
`/usr`, `/home` visibility, credential leakage, and cross-execution isolation all
fail closed.

---

## Reward

**Math** — `math_verify` (sympy) with a normalized-string fallback. Both verdicts
are kept so verifier disagreement is trackable during training.

**Code** — hidden unit tests run in the sandbox. The harness is in-memory: model
code is `exec`'d into a module registered as `solution`, never written to disk, so
there is no file to inspect or rewrite between definition and grading. One harness
covers three test shapes:

| Source | Shape |
|---|---|
| KodCode | pytest, `from solution import fn` |
| MBPP | bare `assert` statements |
| HumanEval | `check(candidate)` |

Binary scoring — all tests pass, or zero. Partial credit rewards special-casing
the easy tests.

**The model never sees the tests**; only the function signature. RL rewards
whatever passes, so visible asserts make hardcoding the optimization target — and
MBPP scores against the same asserts it would show, so a hardcoding policy would
score well while being unable to code. `tests/test_rewards.py` covers forged
verdicts (stdout and raw `os.write`), early `sys.exit`, partial passes, and memory
exhaustion.

---

## Data

All sources come from the take-home's own suggestion lists.

| Split | Source | Rows |
|---|---|---|
| math train | GSM8K train + MATH train | 7,473 + 11,998 |
| code train | KodCode-Light-RL-10K + MBPP `full/train` | 10,000 + 374 |
| math eval | GSM8K test + MATH-500 | 1,319 + 500 |
| code eval | HumanEval + MBPP `full/test` | 164 + 500 |

After metadata prefilter and decontamination: **19,129 training examples**
(`data/stats.json`).

Decontamination (exact + 8-gram containment against all four eval sets) dropped
**108 examples**, including 105 8-gram overlaps between MATH train and MATH-500.
The mirror's 12,000/500 split does *not* guarantee cleanliness; assuming it would
have been wrong.

MBPP splits verified exhaustively (all 974 `full` + 427 `sanitized` ids pulled):
`full` is contiguous — prompt 1–10, test 11–510, validation 511–600, train
601–974 — and all splits are disjoint.

---

## Evaluation

One harness serves the base model, the trained model, and both arms of the 2×2
(tool / no-tool). A second code path is how train/eval drift gets in.

Reported as a **paired** comparison, not two independent accuracies:

- **McNemar's exact test** on discordant pairs
- **paired bootstrap** CI on the delta itself
- **Wilson** intervals on each accuracy

HumanEval is n=164, where +3 points is five problems and inside noise.
`05_compare.sh` prints each benchmark's minimum detectable effect so
over-claiming is visible rather than implicit.

---

## Known issues

**The base model does not use the tool.** Measured at n=100, zero-shot,
temperature 0 (`results/tables/preflight_protocol_ab.md`):

| protocol | benchmark | accuracy | answer rate | mean tool calls |
|---|---|---|---|---|
| fenced | GSM8K | 39.0% [30.0, 48.8] | 53% | 0.12 |
| fenced | HumanEval | 40.0% [30.9, 49.8] | 100% | 0.00 |
| json | GSM8K | 11.0% [6.3, 18.6] | 17% | 0.18 |

No-tool control: GSM8K 44%, HumanEval 76%.

Three things follow. **Fenced beats JSON decisively** — the JSON arm's answer rate
collapses to 17% as the model burns output on malformed tool-call JSON, the
escaping failure the fenced format exists to avoid. **Neither bootstraps tool
use** — only 6/100 GSM8K rollouts called the tool at all, and 41/100 produced
neither a call nor an extractable answer. **The tool prompt costs accuracy** —
HumanEval 40% with it vs 76% without; the instructions displace the model's normal
answer format instead of adding a capability.

This is the gate in `PLAN.md` §8 firing as designed: if the base policy never
emits a tool call, GRPO has almost no signal to amplify, because nearly every
rollout in a group looks alike. It must be resolved before the main run.
Candidates, cheapest first:

1. Few-shot demonstrations in the system prompt (currently zero-shot), and a
   shorter rule list — the current prompt is long enough to crowd out the answer.
2. ~~The JSON protocol~~ — measured and rejected, see the table above.
3. Rejection-sampling SFT warmup: sample the base model, keep trajectories with
   valid tool use *and* a correct answer, briefly SFT, then start GRPO.

The A/B between (1) and (2) is a `run_eval` invocation per protocol; option (3) is
described in `PLAN.md` §11 and is not yet implemented.

---

## Layout

```
src/rltool/
  sandbox/     runner.py (rlimits) · service.py (UDS) · client.py
  tools/       protocol.py (call format) · loop.py (multi-turn + mask) · chat.py
  rewards/     math_reward.py · code_reward.py
  data/        sources.py · decontaminate.py · prepare.py · schema.py
  eval/        harness.py · run_eval.py · compare.py · stats.py
  train/       rollout_adapter.py (only TRL import) · grpo.py
scripts/       00_setup … 05_compare, install_sandbox.sh, run_sandbox.sh
tests/         sandbox security · loss mask · protocol · rewards · stats · chat
configs/       grpo_1.5b.yaml
```

## Tests

```bash
bash scripts/run_sandbox.sh          # security tests need the live service
pytest tests/ -q                     # 125 tests
```

---

## Environment

conda, not Docker — `PLAN.md` §4 covers the reasoning and what it gives up. The
PDF recommends Docker for dependency install time rather than isolation; conda
with prebuilt wheels addresses the former (nothing compiles) and systemd the
latter. `env/requirements.lock.txt` pins exact versions.

Verified with torch 2.11.0+cu130 · vllm 0.25.1 · trl 1.8.0 · transformers 5.14.1 ·
math-verify 0.9.0.

Two traps worth knowing:

- **Do not `pip install flash-attn`** — it builds from source and can take hours.
  vLLM bundles its own attention kernels.
- **Always `source env/activate.sh`.** vLLM's flashinfer backend shells out to
  `ninja` at startup, so the env's `bin` must be on `PATH`, not just its `python`.
  Invoking the interpreter by absolute path fails with an opaque
  "Engine core initialization failed" whose real cause appears only in the child
  process's log.
