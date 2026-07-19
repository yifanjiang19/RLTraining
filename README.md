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

Downloads every source, applies the difficulty prefilters, and decontaminates
the training set against all four evaluation sets. Writes `data/train.parquet`
and `data/eval/*.parquet`; composition and drop counts go to `data/stats.json`.

```bash
bash scripts/01_prepare_data.sh
```

### Which dataset

`bash scripts/01_prepare_data.sh` with no flags does **not** reproduce the set
behind this project's best checkpoints. The KodCode difficulty band now defaults
to pass-rate 1.0 (3,764 problems); the earlier runs used the 0.15-0.95 band
(5,661). To rebuild that baseline dataset -- 19,129 rows, no DeepScaleR, the one
checkpoint-70 trained on:

```bash
bash scripts/01_prepare_data.sh --kodcode-band 0.15 0.95
```

| rows | gsm8k | math | kodcode | mbpp | used by |
|---|---|---|---|---|---|
| 19,129 | 7,471 | 5,660 | 5,661 | 337 | ck70 — best GSM8K / MATH-500 so far |

Note the config that trained it also sets `code_fraction: 0.5`, which downsamples
math again at load time, so training actually saw ~11,996 rows (5,998 code +
5,998 math) and MBPP's effective share was 2.8%. The parquet is not the effective
mix; check `run_config.json` in a run directory for what was really used.

### The other two datasets

**MBPP at 4x its baseline share** — 4,779 rows, no DeepScaleR, KodCode restricted
to pass-rate 1.0:

```bash
bash scripts/01_prepare_data.sh \
  --source-ratios "gsm8k=0.3695,math=0.2800,kodcode=0.2800,mbpp=0.0705"
```

| source | rows | share | ck70 share |
|---|---|---|---|
| gsm8k | 1,766 | 37.0% | 39.1% |
| math | 1,338 | 28.0% | 29.6% |
| kodcode | 1,338 | 28.0% | 29.6% |
| **mbpp** | **337** | **7.1%** | **1.8%** |

The ratios look arbitrary because they are derived: MBPP's baseline share (1.76%)
multiplied by four gives 7.05%, and the remaining 92.95% is split among the other
three in their original proportions, so their relative weights are unchanged.

**MBPP's absolute count does not move.** 337 is the entire usable MBPP training
split (task_id 601-974; 11-510 is the test set we grade on). Its share rose
because everything else shrank — the model sees the same 337 problems, just more
often relative to other sources. That also makes MBPP the cap: at 7.1% it limits
the dataset to 4,779 rows; at 20% it would limit it to 1,685.

**Filtered DeepScaleR** — 6,740 rows, adds 674 screened competition problems:

```bash
bash scripts/01_prepare_data.sh \
  --source-parquet deepscaler=data/solvable_deepscaler.parquet \
  --source-ratios "deepscaler=0.10,gsm8k=0.25,math=0.35,kodcode=0.25,mbpp=0.05"
```

This needs `data/solvable_deepscaler.parquet` to exist first — build it with the
`filter_solvable` command below. Raw DeepScaleR passed only 5.2% of rollouts,
which at G=8 means a 65% chance every rollout in a group fails and the group
teaches nothing; screening lifted the survivors to 45.0%.

All three write to `data/train.parquet`, so **back up the current one before
regenerating** — `data/` is gitignored and a rebuild overwrites in place.
`data/stats.json` records the ratios and drop counts that produced whatever is
there now.

`--source-ratios` downsamples each source to hit the mix exactly, with the total
capped by the scarcest source relative to its share — MBPP, at 337 usable rows,
is almost always the binding constraint. Upsampling is deliberately unsupported:
repeating a prompt inside one run puts it in two different groups.

To screen a source down to problems the base model can already sometimes solve —
GRPO gets no gradient from a group where every rollout fails:

```bash
python -m rltool.data.filter_solvable \
  --data data/pool_deepscaler.parquet --source deepscaler \
  --samples 4 --target 1000 --out data/solvable_deepscaler.parquet
```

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

| config | what it changes |
|---|---|
| `grpo_1.5b.yaml` | 4 prompts/step, the original small-batch run |
| `grpo_1.5b_bigbatch.yaml` | 16 prompts/step, G=16 — the default |
| `grpo_1.5b_bigbatch_evalplus.yaml` | EvalPlus-style code prompt |
| `grpo_1.5b_bigbatch_evalplus_newdata.yaml` | same, on the filtered-DeepScaleR set |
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
