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

Options that matter:

```bash
# exact source mix; downsamples to hit the ratios, capped by the scarcest source
bash scripts/01_prepare_data.sh \
  --source-ratios "gsm8k=0.25,math=0.35,kodcode=0.25,mbpp=0.05,deepscaler=0.10"

# KodCode band on gpt_pass_percentage (default 0.999 1.0 keeps only pass-rate 1.0)
bash scripts/01_prepare_data.sh --kodcode-band 0.15 0.95

# substitute a pre-screened source for its loader
bash scripts/01_prepare_data.sh \
  --source-parquet deepscaler=data/solvable_deepscaler.parquet
```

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
