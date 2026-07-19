# Training datasets

Every training set built in this project, what it contains, and which run used it.
Continues from [`progress_23_49.md`](progress_23_49.md).

Provenance for each is in the matching `stats.json`; regenerate from the recorded
command rather than transcribing.

---

## The files on disk

| file | rows | built for |
|---|---|---|
| `data/train.parquet` | **4,779** | current — ck70 composition with MBPP 4x |
| `data/train.parquet.new_6740` | 6,740 | filtered DeepScaleR at 25/15/10/40/10 |
| `data/train.parquet.bak_20260719` | 19,129 | the original — what ck70 trained on |
| `data/solvable_deepscaler.parquet` | 1,000 | DeepScaleR screened for base-model solvability |
| `data/pool_deepscaler.parquet` | 40,244 | full decontaminated DeepScaleR pool |

`train.parquet.bak_20260719` is the only copy of the original and is **not**
reproducible from current defaults: `--kodcode-band` changed from `(0.15, 0.95)`
to `(0.999, 1.0)` after it was built, so regenerating gives 3,764 KodCode rows
instead of 5,661.

---

## 1. Original — 19,129 rows

`data/train.parquet.bak_20260719`. Used by every run through ck70, including the
one that produced the project's best numbers (GSM8K 73.5, MATH-500 56.0).

| source | rows | share |
|---|---|---|
| gsm8k | 7,471 | 39.1% |
| math | 5,660 | 29.6% |
| kodcode | 5,661 | 29.6% |
| mbpp | 337 | 1.8% |

No explicit ratios — this is whatever the loaders and filters produced.
Prefilter dropped 6,269 MATH levels 4-5 and 4,339 KodCode outside the 0.15-0.95
pass-rate band. Decontamination: 19,237 -> 19,129 (3 exact, 105 8-gram).

**The effective mix was not this file.** The config set `code_fraction: 0.5`,
which downsamples math at load time in `grpo.py`, so training actually saw
~11,996 rows (5,998 code + 5,998 math) and MBPP's effective share was 2.8%.

---

## 2. Filtered DeepScaleR — 6,740 rows

`data/train.parquet.new_6740`. Built after the per-domain run showed DeepScaleR
was poisoning the code half of every batch.

| source | rows | share |
|---|---|---|
| math | 2,359 | 35.0% |
| gsm8k | 1,685 | 25.0% |
| kodcode | 1,685 | 25.0% |
| deepscaler | 674 | 10.0% |
| mbpp | 337 | 5.0% |

Ratios exact. KodCode here is the **pass-rate-1.0** band (3,764 pool), not the
0.15-0.95 band of the original.

### Why DeepScaleR needed screening

Measured from run `20260719_091350Z` completions, fraction of rollouts earning
reward > 0:

| source | rollouts | reward > 0 | rate |
|---|---|---|---|
| kodcode | 2,576 | 1,391 | 54.0% |
| mbpp | 384 | 170 | 44.3% |
| gsm8k | 848 | 224 | 26.4% |
| math | 712 | 157 | 22.1% |
| **deepscaler** | **1,368** | **71** | **5.2%** |

At p=0.052 with G=8, P(all 8 rollouts fail) = 65%. DeepScaleR was 23% of
rollouts, so **~15% of total compute produced no gradient at all** — generated,
executed, graded, discarded.

### The screen

`rltool.data.filter_solvable`: sample the base model 4x per problem at the
training temperature and prompt, keep a problem if ANY sample is correct.

| | |
|---|---|
| screened | 14,000 of 40,244 |
| rollouts generated | 56,000 |
| solvable, lenient | 1,043 (7.4%) |
| solvable, strict | 853 (6.1%) |
| **kept** | **1,000** |

**The 7.4% keep rate is far below the 19.2% predicted** from the 5.2%
per-rollout rate assuming independent samples. Samples on the same problem are
strongly correlated: a hard problem fails all four times. So DeepScaleR's pass
rate is concentrated in a minority the model can reliably do, not spread thinly.

**Known weakness: 190 of the kept problems (18%) matched only under LENIENT
extraction**, which falls back to the last number in the rollout text. On answers
like `715` or `2` a wrong rollout can match by coincidence. Unverified -- the
`--dump-rollouts` flag exists to check them and has not been run.

Only 674 of the 1,000 were used at a 10% share; 326 remain unused.

---

## 3. Current — 4,779 rows, MBPP 4x

`data/train.parquet`. The ck70 composition with MBPP's share quadrupled and no
DeepScaleR.

| source | ck70 share | now | rows | pool |
|---|---|---|---|---|
| gsm8k | 39.06% | 37.0% | 1,766 | 7,471 |
| math | 29.59% | 28.0% | 1,338 | 5,660 |
| kodcode | 29.59% | 28.0% | 1,338 | **3,764** |
| **mbpp** | **1.76%** | **7.1%** | 337 | 337 |

Built with the default `--kodcode-band 0.999 1.0`, so **KodCode is the
pass-rate-1.0 band** (3,764 pool), not ck70's 0.15-0.95 band (5,661 pool). This
is the one place the composition deliberately departs from ck70.

Why pass-rate 1.0. `gpt_pass_percentage` is GPT's pass rate, not this model's,
and the gap is large. Measured on the base model, 150 sampled problems per band,
no-tool code prompt:

| GPT band | pool | base model solves |
|---|---|---|
| 0.15-0.95 | 5,661 | 48.0% |
| >= 0.9 | 4,448 | 52.0% |
| **== 1.0** | **3,764** | **65.3%** |

Problems GPT always solves are still a real test for a 1.5B model, so the old
0.95 upper bound was discarding 3,764 usable problems on a difficulty proxy
borrowed from a much stronger model. The trade-off, recorded because it cuts the
other way: GRPO's advantage is within-group spread, maximised at p=0.5, and 48.0%
sat almost exactly there. At 65.3% per-rollout variance is 0.227 against 0.250 --
a slightly weaker gradient, not a missing one (P(all 16 alike) stays ~0.1%).

Decontamination: 57,649 -> 57,475 (9 exact, 165 8-gram).

**MBPP's absolute count is unchanged at 337.** Its share rose because everything
else shrank -- 337 is the entire usable MBPP training split (task_id 601-974;
test is 11-510 and held out). The model sees the same problems, just more often
relative to other sources. Validation (511-600) and prompt (1-10) add 100 more
rows and are currently unused.

**MBPP is the binding constraint on every ratio choice.** At 7.1% it caps the
dataset at 4,779; at 20% it would cap it at 1,685.

### Two things to check before using it

- **Remove `code_fraction: 0.5` from the config.** It downsamples math at load
  time to match the code count. The parquet is 35% code / 65% math, so leaving it
  on cuts math from 3,104 to 1,675 -- total 3,350 -- and pushes MBPP's effective
  share to 10.1% rather than the 7.05% intended. The two mechanisms fight.
- **The KodCode difficulty band is stale, whichever band is used.** Both were
  measured before `pytest`, `pandas`, `matplotlib`, `sklearn`, `seaborn` and
  `PIL` were installed in the sandbox. 392 of 5,998 code tasks (6.5%) had tests
  importing a missing module and were unsolvable by construction -- every rollout
  died with `ModuleNotFoundError`, so all G scored 0 and the group produced no
  gradient. Those tasks now execute, which means `gpt_pass_percentage` filtering
  and the 65.3% base-model measurement both predate a working environment. Worth
  recomputing.

At G=8, 150 steps needs 4,800 prompts against 4,779 -- **1.00 epoch**, no prompt
seen twice.

---

## Epoch coverage

150 steps at 256 generations/step:

| dataset | rows | G=8 (32 prompts/step) | G=16 (16 prompts/step) |
|---|---|---|---|
| original 19,129 | 19,129 | 0.25 | 0.13 |
| original + `code_fraction: 0.5` | 11,996 | 0.40 | 0.20 |
| filtered 6,740 | 6,740 | 0.71 | 0.36 |
| **current 4,779** | 4,779 | **1.00** | 0.50 |

Runs to date have stayed well under one epoch. The current set is the first that
reaches exactly one, so a longer run or a larger G would start repeating prompts
across groups.
