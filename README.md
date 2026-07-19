# RL for tool-augmented math and coding

GRPO on `Qwen2.5-1.5B-Instruct` with a sandboxed Python interpreter, rewarded on
verifiable outcomes — symbolic match for math, hidden unit tests for code.
Evaluated on GSM8K, MATH-500, HumanEval and MBPP.

Design rationale, results, prompts and the full experiment log are in
[`NOTE/`](NOTE/). Start with [`NOTE/WRITEUP.md`](NOTE/WRITEUP.md) for results and
[`NOTE/LEARNING.md`](NOTE/LEARNING.md) for the engineering lessons.

---

## 1. Environment setup

One command: installs miniforge if absent, creates the `rltool` conda env,
installs the sandbox service to `/opt/rltool`, and downloads the base model.

```bash
bash scripts/00_setup.sh
```

Then **before every command below**:

```bash
source env/activate.sh
```

Sourcing matters. It puts the env's `bin` on `PATH`, not just its `python` —
vLLM's flashinfer backend shells out to `ninja` at startup, so invoking the
interpreter by absolute path makes engine init die with a bare
`Engine core initialization failed` whose real cause appears only in a child
process's log.

The sandbox runs as a systemd transient unit and needs **passwordless sudo**.
Start it before any training or evaluation:

```bash
bash scripts/run_sandbox.sh
```

Verify:

```bash
pytest tests/ -q
curl -s --unix-socket /run/rltool/exec.sock http://localhost/health
```

## 2. Data

Downloads every source, applies the difficulty prefilters, and decontaminates the
training set against all four evaluation sets. Writes `data/train.parquet` and
`data/eval/*.parquet`; composition and drop counts go to `data/stats.json`.

```bash
bash scripts/01_prepare_data.sh --kodcode-band 0.15 0.95
```

19,129 rows. This is the set behind the project's best GSM8K and MATH-500
checkpoints — build it first unless you specifically want one of the variants
below.

| source | rows | share |
|---|---|---|
| gsm8k | 7,471 | 39.1% |
| math | 5,660 | 29.6% |
| kodcode | 5,661 | 29.6% |
| mbpp | 337 | 1.8% |

No `--source-ratios`: this is whatever the loaders and prefilters produce. The
flag that matters is `--kodcode-band 0.15 0.95`, because the default is now
`0.999 1.0`. Pass-rate 1.0 keeps 3,764 KodCode problems the base model solves 65%
of; the wider band keeps 5,661 it solves 48% of. GRPO's advantage is the spread
within a group, maximised near a 50% pass rate, so the wider band gives a
slightly stronger gradient at the cost of harder problems.

**The parquet is not the effective mix.** The configs that train on it also set
`code_fraction: 0.5`, which downsamples math again at load time, so training sees
~11,996 rows (5,998 code + 5,998 math) and MBPP's effective share is 2.8% rather
than 1.8%. `run_config.json` inside a run directory records what was really used.

### Variant: MBPP at 4x its share

```bash
bash scripts/01_prepare_data.sh \
  --source-ratios "gsm8k=0.3695,math=0.2800,kodcode=0.2800,mbpp=0.0705"
```

4,779 rows, KodCode restricted to a GPT pass rate of 1.0:

| source | rows | share | baseline share |
|---|---|---|---|
| gsm8k | 1,766 | 37.0% | 39.1% |
| math | 1,338 | 28.0% | 29.6% |
| kodcode | 1,338 | 28.0% | 29.6% |
| **mbpp** | **337** | **7.1%** | **1.8%** |

The ratios are derived rather than chosen. MBPP's baseline share is 1.76%; four
times that is 7.05%, and the remaining 92.95% splits among the other three in
their original proportions so their relative weights stay put.

**MBPP's absolute count does not move — 337 either way.** That is the entire
usable MBPP training split (task_id 601-974; 11-510 is the test set we grade on).
Its share rose because everything else shrank: the model sees the same 337
problems, just more often relative to other sources.

That also makes MBPP the binding cap on any mix. `--source-ratios` downsamples
each source to hit the requested proportions exactly, and the total is limited by
the scarcest source relative to its share — at 7.1% MBPP caps the dataset at
4,779 rows, at 20% it would cap it at 1,685. Upsampling is deliberately
unsupported: repeating a prompt inside one run puts it in two different groups.

Every build overwrites `data/train.parquet` in place and `data/` is gitignored,
so **copy the existing file first** if you want to keep it.

## 3. Training

```bash
bash scripts/03_train_grpo.sh --config configs/grpo_1.5b_bigbatch.yaml
```

Resume from a checkpoint — restores optimizer moments, LR schedule and RNG, not
just the weights:

```bash
bash scripts/03_train_grpo.sh \
  --config configs/grpo_1.5b_bigbatch.yaml \
  --resume-from results/grpo_<run_id>/checkpoint-70
```

Checkpoints in this project were often produced by chaining resumes rather than
one continuous run — the strongest one, at step 70, is 60 steps of a first run
plus 10 of a second started from its checkpoint-60. `run_config.json` in each run
directory records `resume_from`, so a checkpoint's full lineage is recoverable by
following that field back.

| config | what it changes |
|---|---|
| `grpo_1.5b.yaml` | 4 prompts/step, the original small-batch run |
| `grpo_1.5b_bigbatch.yaml` | 16 prompts/step, G=16 — the default |
| `grpo_1.5b_bigbatch_evalplus.yaml` | EvalPlus-style code prompt |
| `grpo_1.5b_bigbatch_perdomain.yaml` | adaptive math prompt + no-tool code prompt |
| `grpo_1.5b_bigbatch_rules.yaml` | rules-only ablation, no demonstrations |
| `grpo_1.5b_bigbatch_norepair.yaml` | repair loop disabled |
| `grpo_coder1.5b_bigbatch_perdomain.yaml` | per-domain, on Qwen2.5-Coder-1.5B-Instruct |

Checkpoints go to `results/grpo_<UTC timestamp>/`, logs to
`results/logs/train_<UTC timestamp>.log` with `train_latest.log` symlinked to the
newest.

Plot the curves — reward by domain, zero-advantage fraction, completion length,
entropy, gradient norm, importance-sampling ratio:

```bash
python -m rltool.eval.plot_curves \
  --log results/logs/train_latest.log --out results/curves/training.png
```

## 4. Evaluation

```bash
python -m rltool.eval.run_eval \
  --model results/grpo_<run_id>/checkpoint-80 \
  --benchmarks gsm8k,math500,humaneval,mbpp \
  --arms both \
  --out results/eval.json
```

`--arms both` runs the tool and no-tool arms through one harness, which is what
separates "RL taught it to use the tool" from "the tool alone helped".

| flag | effect |
|---|---|
| `--evalplus-prompt` | code prompt carries the first assert, as published MBPP numbers do |
| `--adaptive-tool` | math only: call Python when the arithmetic warrants it |
| `--code-no-tool` | code only: no-tool system prompt, engine budget intact |
| `--no-few-shot` | rules-only, no demonstration turns |
| `--repair-turns N` | run the public test after a solution and let the model revise |
| `--dump-rollouts DIR` | write every trajectory with its verdict |
| `--benchmarks gsm_hard` | GSM8K with large numbers — the tool is load-bearing there |

Every result carries a **strict and a lenient** score from the same generation
pass. Strict requires the answer in the requested wrapper; lenient salvages an
answer stated in prose. Report both — the gap is the formatting effect, and it
reached 28 points on GSM8K for the base model.

Paired comparison with significance tests:

```bash
bash scripts/05_compare.sh
```

Read the actual trajectories before trusting any aggregate:

```bash
python -m rltool.eval.show_rollouts --task code --step 200
```
