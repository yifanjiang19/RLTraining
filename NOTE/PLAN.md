# Plan — RL for Tool-Augmented Math & Coding

Implementation plan for the take-home: train a small LLM to solve math and coding
problems by calling a code-execution sandbox, via RL with verifiable rewards.

Target: 1× H200, 24 hours.

---

## 0. Verified environment

Everything in this section was checked on the machine, not assumed.

| Property | Value | Consequence |
|---|---|---|
| GPU | 1× H200, 143 GB, idle | Comfortable for 1.5B + colocated vLLM |
| CPU / RAM | 16 vCPU / 196 GB | **Sandbox throughput ceiling — see §4** |
| Disk | 1.2 TB free | Fine for weights + datasets |
| Python | 3.12.3 system | conda pins its own 3.12 |
| conda | not installed | Install miniforge in setup |
| Docker | 29.5.3, requires `sudo` (not in docker group) | Not used; see §4 |
| Passwordless sudo | works | Required by the sandbox launcher |
| systemd | 255, PID 1 | Sandbox isolation mechanism |
| Unprivileged userns | **blocked** (`unshare -Urn` fails, AppArmor) | Rules out rootless bwrap/nsjail |
| bwrap / nsjail / firejail | not installed | — |
| Network | HF + GitHub reachable | Direct dataset/model download |

---

## 1. Stack

| Component | Choice |
|---|---|
| Base model | `Qwen2.5-1.5B-Instruct` |
| Algorithm | GRPO |
| Trainer | TRL `GRPOTrainer`, `vllm_mode="colocate"`, custom `rollout_func` |
| Rollout engine | vLLM (colocated — server mode needs a second GPU) |
| Math data | GSM8K train + MATH train (the PDF's first suggestion) |
| Code data | `KodCode/KodCode-Light-RL-10K` (the PDF's "KodCode RL split") + MBPP train |
| Eval | GSM8K, MATH-500, HumanEval, MBPP |
| Training env | conda |
| Sandbox | systemd transient unit + UNIX domain socket |

### Why TRL over verl / AReaL

TRL exposes `rollout_func`, which hands over the entire generation-and-tool loop while
keeping a maintained GRPO implementation underneath. That is the right split: the
multi-turn tool loop is the interesting, bug-prone part and wants direct control; the
policy-gradient math is not worth rewriting.

- **verl** is the right answer at 8+ GPUs, not here. Its multi-turn path is sglang-only,
  its in-tree `SandboxFusionTool` has been removed (so a custom tool is required
  regardless), and it brings Ray + hydra + FSDP orchestration for one 1.5B model on one
  device.
- **AReaL** is architected around async disaggregated rollout/train across GPUs. Its
  entire advantage is inaccessible on a single device.
- **R2E-Gym** is repo-level SWE-bench-style work: minute-long episodes, per-repo
  containers, and far beyond a 1.5B model's competence. It would score ~0%, giving zero
  reward variance and therefore zero gradient.

Both AReaL and R2E-Gym belong in "what I'd do next," with this reasoning stated.

### Design invariant

`sandbox/`, `tools/`, `rewards/`, `data/`, and `eval/` contain **no trainer imports**.
The trainer touches them through one thin adapter (`train/rollout_adapter.py`). If TRL
fights us, we swap the adapter, not the repo — and most graded deliverables (tool,
reward, eval) are already done and testable without a GPU.

---

## 2. Data

All sets below come from the PDF's own suggestion lists. There is **no data deviation to
justify** — only choices made *within* its lists, documented here.

### Verified sources

| Purpose | Dataset | Rows | Key fields |
|---|---|---|---|
| Math train | `openai/gsm8k` (config `main`) | 7,473 | `question`, `answer` (`#### N`) |
| Math train | `nlile/hendrycks-MATH-benchmark` train | 12,000 | `problem`, `answer` (pre-extracted), `subject`, `level` |
| Code train | `KodCode/KodCode-Light-RL-10K` | 10,000 | `question`, `solution`, `test`, `test_info`, `gpt_difficulty`, `gpt_pass_percentage` |
| Code train | MBPP `full/train` (`task_id` 601–974) | 374 | `text`, `code`, `test_list` |
| Math eval | GSM8K test (subsample 500) | 1,319 | held out |
| Math eval | MATH-500 (`test` split of the same mirror) | 500 | held out |
| Code eval | HumanEval | 164 | held out |
| Code eval | MBPP `full/test` (`task_id` 11–510) | 500 | held out |

MBPP splits verified exhaustively (all 974 `full` and 427 `sanitized` IDs pulled): `full`
is contiguous — prompt 1–10, test 11–510, validation 511–600, train 601–974 — `sanitized`
uses the same ranges non-contiguously, and **all splits are disjoint in both configs**.
Use `full`: 374 train rows beats sanitized's 120, and `full/test` (500) is the number
papers mean by "MBPP", so it is the comparable one.

The PDF's *first* math suggestion is "for a quick baseline, the GSM8K and MATH train
splits." That is what we use, and it is also the correct choice on the merits — see
"Difficulty" below. `DeepScaleR` (also on the PDF's list) is held in reserve as a harder
tail only if the base model turns out to be near ceiling.

Two conveniences worth noting: the MATH mirror ships `answer` already extracted (no
`\boxed{}` parsing needed on the training side) and carries a `level` field (1–5).

### Code data: KodCode over DeepCoder — both are on the PDF's list

Measured test-format distribution (n=700 sampled rows):

| Split | Size | stdin/stdout | call-based (`fn_name`) |
|---|---|---|---|
| `primeintellect` | ~16k | 300/300 | 0 |
| `taco` | ~7.5k | 258/300 | 42/300 |
| `lcbv5` | ~600 | `testtype: "stdin"` | — |

So ~90%+ of DeepCoder's training mass is stdin/stdout competitive programming, while
HumanEval and MBPP require a bare function.

**The defensible claim:** the output convention being optimized under reward differs from
the one measured at eval. On a short RL run with a 1.5B model, output convention is
exactly the kind of surface behavior a few hundred GRPO steps moves most. The realistic
failure mode is *not* "eval gets worse" — it is "training reward climbs and the held-out
number barely moves," which is expensive to diagnose at hour 18 of 24.

This is **not** a claim that DeepCoder causes negative transfer. DeepCoder-14B was trained
on this data and improves across code benchmarks. DeepCoder is usable if filtered to the
call-based subset (~1k problems) or if the prompt is conditioned on task type.

**The stronger reason to prefer KodCode** is metadata, not format:

| Field | Use |
|---|---|
| `test` | pytest style, `from solution import fn` — matches MBPP/HumanEval shape |
| `test_info.function_declaration` | required signature for the prompt |
| `gpt_difficulty`, `gpt_pass_percentage` | free difficulty labels |

**Caveat on the RL split.** `KodCode-Light-RL-10K` does **not** carry the
`benchmark_similarity` / `benchmark_task_id` / `filter_reason` contamination annotations
that `KodCode-V1` has — verified against its feature list. Join back to `KodCode-V1` on
`question_id` to recover them, or decontaminate from scratch. KodCode was partly
synthesized with HumanEval/MBPP in view, which is *why* those annotations exist upstream;
do not skip this step and do not trust the dataset card.

### Decontamination

Normalized-text exact match plus 8-gram overlap against all four eval sets.
**Report the number of examples dropped** — reviewers look for this.

Specific checks:
- MATH train vs MATH-500: the mirror splits 12,000 train / 500 test, so train *should* be
  clean. Verify rather than assume.
- GSM8K train vs test: separate splits upstream, legitimate to train on.
- KodCode vs HumanEval/MBPP: see the caveat above — this is the highest-risk pair.

### Difficulty

If all G rollouts for a prompt receive identical reward, the advantage is exactly zero and
the prompt contributes nothing but compute. On unfiltered data with a 1.5B model, a large
fraction of prompts are all-fail or all-pass.

**This is the main reason to prefer GSM8K + MATH train over DeepScaleR.** DeepScaleR is
AIME / AMC / Omni-MATH competition math; the required evals are GSM8K (grade school) and
MATH-500. At 1.5B scale most DeepScaleR groups would be all-fail, and filtering to the
`(0,1)` band would discard most of the corpus.

Two-stage filter, cheap first:

1. **Metadata prefilter (free).** MATH `level` 1–3, KodCode `gpt_pass_percentage` in a
   mid band. Costs nothing and removes the obvious tails.
2. **Base-model pass (~1 GPU-hour).** G=4 over what survives; keep pass rate in `(0, 1)`.
   **Fold into the same pass that produces the base-model eval numbers** so it is paid for
   once.

### Budget note — curation beats volume

At ~150–200 steps × 32 prompts, the run consumes only **~5–6k prompt-visits total**. The
sources above supply ~30k. Corpus size is therefore *not* the binding constraint; the only
thing that matters is that the ~5k prompts actually seen sit in the right difficulty band
and the right output format. This is the argument for in-distribution GSM8K / MATH / MBPP
train splits over larger, harder corpora.

---

## 3. Tool protocol

Do **not** use Qwen's native JSON `<tool_call>`. JSON-escaping multi-line Python is a
known failure mode for sub-2B models; malformed escapes get misread as the model failing
at math. Use a fenced format:

```
<python>
import sympy as sp
print(sp.solve(...))
</python>
```
fed back as:
```
<result>
[2, -3]
</result>
```

Final answer in `\boxed{}` (math) or a `<solution>` block (code).

**Verify empirically in a 30-minute preflight:** run both formats zero-shot on 100 GSM8K
problems, compare parse rate and accuracy, pick the winner, put the table in the writeup.
Cheap, and it is exactly the engineering judgment being graded.

Loop rules:
- max 3 tool calls per rollout
- 5s timeout per call
- truncate `<result>` to ~1500 chars (models emit `print` bombs)
- **mask every `<result>` token out of the loss** — those are environment tokens, not
  policy actions

Getting the mask wrong trains the model to predict tool output. It is the single most
common bug in tool-RL implementations and it is silent. Write a unit test that decodes the
masked span and asserts no tool output appears.

---

## 4. Sandbox

### Scope: one service, two callers

| Caller | When | Volume |
|---|---|---|
| **Tool execution** — model emits `<python>`, we run it, feed back `<result>` | every rollout turn, train *and* eval | ~500 calls/step |
| **Reward verification** — run unit tests against final code | once per code rollout | ~100/step |

The tool path is higher-volume and higher-risk (arbitrary model-authored Python, no
constraints). Both go through **one** sandbox service behind the same UDS client.

### Mechanism: systemd, not Docker

The PDF mentions Docker exactly once, under "Env setup", with the rationale that
dependencies "may take hours to install if you build every library from scratch." That is
about install time, not isolation. The sandboxing requirement is stated separately and is
technology-agnostic — it lists *properties* (wall-clock timeout, resource limits, no
network/filesystem access beyond what's needed), never a mechanism.

Verified enforcement on this box:

```
ProtectHome=yes      → home hidden          (verified: home_visible False)
PrivateNetwork=yes   → no network           (verified: OSError on connect)
ProtectSystem=strict → filesystem read-only (verified: OSError on write)
```

And the crux — the host reaches a `PrivateNetwork=yes` unit over a **filesystem UNIX
socket**, verified live:

```
HOST -> SANDBOX over UDS: {'ok': True, 'home_visible': False}
```

### Launcher

`scripts/run_sandbox.sh`:

```bash
sudo systemd-run --unit=rltool-sandbox --collect \
  --property=DynamicUser=yes \
  --property=RuntimeDirectory=rltool --property=RuntimeDirectoryMode=0777 \
  --property=PrivateNetwork=yes \
  --property=ProtectHome=yes \
  --property=ProtectSystem=strict \
  --property=PrivateTmp=yes \
  --property=NoNewPrivileges=yes \
  --property=RestrictAddressFamilies=AF_UNIX \
  --property=SystemCallFilter=@system-service \
  --property=SystemCallFilter=~@privileged:@mount:@debug \
  --property=MemoryMax=8G --property=TasksMax=512 --property=CPUQuota=800% \
  /opt/rltool/envs/sandbox/bin/python /opt/rltool/service.py --uds /run/rltool/exec.sock
```

`DynamicUser=yes` allocates a transient UID and implies `ProtectSystem=strict`,
`ProtectHome=read-only`, `PrivateTmp`, `RemoveIPC`, `NoNewPrivileges`.

**Constraint discovered while testing:** `ProtectHome=yes` hides `/home`, so the service
cannot read its own source if it lives in the repo. It must be staged to `/opt/rltool`
(`scripts/install_sandbox.sh`). The first test attempt failed exactly this way.

### Per-execution isolation

fork → `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_NOFILE` / `RLIMIT_FSIZE` / `RLIMIT_NPROC`
→ fresh tmpdir → wall-clock kill → `SIGKILL` the process group → wipe.

Do **not** rely on AST filtering or import blocklists. Note in the writeup that they are
trivially bypassable and that isolation is the unit's job.

### Throughput

16 vCPUs is the real ceiling: ~500 executions/step on 16 cores. Cap tool timeout at 5s and
size the worker pool to ~32, or the sandbox becomes the bottleneck instead of the GPU.

### What this gives up vs Docker

State honestly in the writeup rather than claiming equivalence:

- **No image isolation.** The sandbox sees the real `/usr` and `/opt` read-only. `/home` is
  hidden, covering credentials and code — the high-value targets — but system files are
  readable.
- **No user namespace.** The dynamic UID is a real host UID. Kernel-level escapes are out
  of scope; the threat model is a 1.5B model emitting `os.system("rm -rf ~")`.
- **Weaker reproducibility.** A conda env is less hermetic than an image. Mitigated by
  `requirements.lock.txt` and exact pins.

### Security tests

`tests/test_sandbox_security.py` — fork bombs, `while True`, 10 GB allocations, socket
opens, and `open('/etc/passwd','w')` must all fail closed. Written against the *client*, so
it is independent of the launcher mechanism.

---

## 5. Rewards

**Math:** `math_verify` for symbolic equivalence, numeric/string normalization as fallback.
Log the disagreement rate between the two.

**Code:** in-memory runner, not files. Exec the model's code into a namespace, inject the
resulting function under the name the test expects, exec the assertions against that
namespace. No `solution.py` on disk means nothing for the model to tamper with, and one
runner covers KodCode pytest style, MBPP `test_list` asserts, and HumanEval
`check(candidate)`.

Two traps to name in the writeup:

- **Never show test asserts — not in training, not at eval. Show the signature only.**

  This is a *validity* rule, not a style preference. RL rewards whatever passes the tests,
  so visible asserts make hardcoding the optimization target — GRPO will learn it because
  it is rewarded. MBPP compounds this: it scores against **the same asserts it shows in
  the prompt** under the standard convention, so a hardcoding policy scores well while
  being unable to code. That manufactures the headline number.

  But asserts cannot simply be deleted: MBPP's `text` is too terse to infer a function
  name, and hiding them entirely makes the base model fail on name mismatch rather than on
  reasoning — inflating the measured delta in the other direction.

  Extract the **signature only**:

  | Source | Signature from |
  |---|---|
  | KodCode | `test_info.function_declaration` |
  | MBPP | first assert → `assert remove_Occ("hello","l") == "heo"` ⇒ `def remove_Occ(s, ch):` |
  | HumanEval | already in the prompt |

  Cost: MBPP absolute numbers are no longer directly comparable to published scores.
  Worth paying — the PDF prioritizes pipeline and judgment over absolute numbers, and the
  before/after delta stays valid. **State the deviation in the writeup.**

  Note on scope: the PDF's "held-out — do not train on these" is about *data selection*
  (satisfied by MBPP `full/train` vs `full/test`, verified disjoint). It does not speak to
  prompt construction. Do not cite it for this decision; argue the validity case above.

- **Diagnostic:** if MBPP improves far more than HumanEval, suspect assert-hardcoding
  leaked in somewhere. HumanEval hides its tests, so a large divergence between the two is
  a signal, not noise.
- Score `1.0` for all-tests-pass, `0.0` otherwise. Partial credit rewards degenerate
  solutions that special-case the easy tests.

**Shaping:** keep format bonus small (≤0.1) and decay to zero after warmup. Log reward
components separately so it is visible which one is being gamed.

---

## 6. Environment

`env/environment.yml` — conda for interpreter and system libs, pip for the ML stack
(torch/vLLM ship manylinux wheels with bundled CUDA, so nothing compiles):

```yaml
name: rltool
channels: [conda-forge]
dependencies:
  - python=3.12
  - pip
  - git
  - pip:
    - torch==2.*            # bundled CUDA; driver 580.159.04 covers cu126/cu128
    - vllm==0.*
    - trl==0.*
    - transformers
    - datasets
    - accelerate
    - math-verify
    - fastapi
    - uvicorn
    - httpx
```

**The one real trap:** do not `pip install flash-attn` — it builds from source and can take
hours on 16 cores, which is precisely the failure the PDF warned about. vLLM bundles its
own attention kernels; for the trainer use `attn_implementation="sdpa"`. If FlashAttention
is wanted, use a prebuilt wheel matching the torch/CUDA/Python ABI.

Pin everything; commit `pip freeze` as `env/requirements.lock.txt`. The lockfile does the
reproducibility work the Dockerfile was doing.

**Two envs:** `rltool` (training, GPU, heavy) and `rltool-sandbox` (executor service,
stdlib + `fastapi`/`uvicorn` only). A minimal sandbox env is the cheap stand-in for the
minimal base image.

---

## 7. Repo layout

```
rl-tool-math-code/
├── README.md                  # reproduce the main run
├── WRITEUP.md                 # approach, results, next steps
├── PLAN.md                    # this file
├── env/
│   ├── environment.yml
│   ├── environment-sandbox.yml
│   └── requirements.lock.txt
├── src/rltool/
│   ├── sandbox/
│   │   ├── service.py         # FastAPI over a UNIX socket
│   │   ├── runner.py          # fork + rlimits + wall clock + tmpdir wipe
│   │   └── client.py          # async client, semaphore, retries
│   ├── tools/
│   │   ├── protocol.py        # parse + render tool calls (documented spec)
│   │   └── loop.py            # multi-turn rollout, returns assistant-token mask
│   ├── rewards/
│   │   ├── math_reward.py     # math_verify + normalization fallback
│   │   ├── code_reward.py     # in-memory test runner
│   │   └── shaping.py         # format bonus (decayed)
│   ├── data/
│   │   ├── prepare_math.py
│   │   ├── prepare_code.py
│   │   ├── decontaminate.py
│   │   └── filter_by_difficulty.py
│   ├── eval/
│   │   ├── harness.py         # ONE loop, shared by train and eval
│   │   └── run_eval.py        # gsm8k · math500 · humaneval · mbpp
│   └── train/
│       ├── rollout_adapter.py # the ONLY trainer-coupled file
│       └── grpo.py
├── configs/
├── scripts/
│   ├── 00_setup.sh
│   ├── 01_download_data.sh
│   ├── 02_prepare_data.sh
│   ├── 03_eval_base.sh
│   ├── 04_train_grpo.sh       # THE main command, seeded
│   ├── 05_eval_trained.sh
│   ├── install_sandbox.sh     # stages service into /opt/rltool (ProtectHome!)
│   └── run_sandbox.sh         # systemd-run launcher
├── tests/
│   ├── test_sandbox_security.py
│   ├── test_protocol.py
│   ├── test_loss_mask.py
│   └── test_rewards.py
└── results/
    ├── curves/  logs/  tables/
```

`scripts/` is numbered so the README is close to a file listing.

---

## 8. Schedule

| Hours | Work | Gate |
|---|---|---|
| 0–2 | conda envs, `hf download` Qwen2.5-1.5B-Instruct + datasets, repo skeleton | model loads, vLLM generates |
| 2–4 | Sandbox service + `/opt` staging + security tests. **No GPU needed** | all escape tests fail closed |
| 4–6 | Tool protocol + rollout loop + preflight format A/B | ✅ **nonzero zero-shot GSM8K with tools** |
| 6–8 | Rewards + eval harness; **base-model eval on all 4 benchmarks** | baseline table exists |
| 8–10 | Data prep, decontamination, difficulty filtering | filtered parquet + drop counts |
| 10–12 | TRL adapter; 20-step smoke run | ✅ **reward moves, no NaN, masking verified** |
| 12–19 | Main run, seeded, ~150–200 steps | curves logged to disk |
| 19–21 | Post-training eval, identical loop | before/after table |
| 21–24 | Plots + WRITEUP.md + README reproduction check | clean clone runs |

The two ✅ gates are hard stops. Near-zero base accuracy with tools at hour 6 means the
format or the loop is broken, and no amount of RL will rescue it. No reward movement in the
hour-12 smoke run means checking the token mask before burning 7 hours.

### Compute budget (estimated, not yet measured)

32 prompts × G=8 = 256 rollouts/step. Generation ~60–90s, sandbox ~15–20s, optimizer
~30–45s → **~2–3 min/step**, so 150 steps ≈ 5–7h. Fits with real slack, which is the right
posture. Memory: ~24 GB trainer (bf16 + AdamW) + ~40 GB vLLM at
`gpu_memory_utilization=0.4` — comfortable on 143 GB.

---

## 9. Risks

1. **Loss masking on `<result>` tokens.** Silent, and it poisons everything. Unit-tested.
2. **vLLM/HF logprob mismatch.** Different kernels give slightly different logprobs; large
   KL spikes at step 1 usually mean this, not a bad LR.
3. **Train/eval format drift.** Base and trained models must go through the *exact same*
   `harness.py`. Any divergence makes the headline number meaningless.
4. **Reward hacking in code.** Log a handful of high-reward completions by hand at steps
   20/60/120. Cheap, and it is writeup material either way.
5. **Sandbox depends on passwordless sudo**, which a reviewer's machine may not have.
   `run_sandbox.sh` must fail with a clear message if `sudo -n` does not work, and the
   README must document the requirement up front.

---

## 10. Writeup notes

**Headline result:** report a 2×2 — {base, trained} × {no-tool, tool}. That separates "RL
taught it to use the tool" from "the tool alone helped," which is the actual question.

**Curves:** reward, response length, KL, entropy — all required by the deliverables.

**Deviations to justify:**

- *Docker → conda + systemd.* The PDF raised Docker for install time, not isolation.
  Conda-with-wheels solves the build-time problem (nothing compiles); systemd solves the
  isolation problem (properties verified, not asserted). Both concerns the recommendation
  was aimed at are addressed. Acknowledge that a Dockerfile is more hermetic than a conda
  env and that the lockfile is what closes the gap.
- *Data: none.* All training sets are from the PDF's own suggestion lists — GSM8K + MATH
  train splits (its first math suggestion), KodCode RL split and MBPP (both on its coding
  list). The only thing to document is the *choice within* those lists: KodCode over
  DeepCoder on measured format distribution (§2), and GSM8K/MATH train over DeepScaleR on
  difficulty band (§2).
- *verl/AReaL/R2E-Gym not used.* Single-GPU economics and model-scale mismatch (§1).

**What I'd do next:** R2E-Gym / SWE-style tasks at larger model scale, async rollout
(AReaL-style) to overlap generation and training, DAPO-style online dynamic sampling to
replace offline difficulty filtering, and multi-tool environments.

---

## Sources

- [verl multi-turn](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)
- [verl sandbox fusion](https://verl.readthedocs.io/en/latest/sglang_multiturn/sandbox_fusion.html)
- [TRL vLLM integration](https://huggingface.co/docs/trl/vllm_integration)
- [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1)
- [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
- [DeepCoder](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset)
- [AReaL](https://github.com/inclusionAI/AReaL)
