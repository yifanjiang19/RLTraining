# Working in this repo

## Git

**Do not commit after every change.** Batch related work and commit once it forms
a coherent unit — a working feature, a fixed bug plus its regression test, a
completed experiment with its results. Mid-work snapshots are noise in the log and
make it harder to see what actually happened.

Ask before committing if it is not obvious that a unit of work is finished.

## Environment

Always `source env/activate.sh` first. Invoking
`~/miniforge3/envs/rltool/bin/python` by absolute path leaves the env's `bin` off
`PATH`; vLLM's flashinfer backend shells out to `ninja` at startup and dies with
`RuntimeError: Engine core initialization failed`, whose real cause appears only
in the child process's log.

The sandbox service must be running for the security and reward tests:

```bash
bash scripts/run_sandbox.sh   # requires passwordless sudo (systemd transient unit)
pytest tests/ -q              # 143 tests
```

## Process handling

**Never identify a process with `pkill -f` or `pgrep -f`** — the pattern matches
the shell running the check, so the guard kills its own job or reports a phantom.
Use `nvidia-smi --query-compute-apps=pid` for GPU jobs, or the PID recorded at
launch in `results/logs/train_<run_id>.pid`.

vLLM's engine child can outlive a crashed parent while holding the whole GPU. Run
`clear_stale_gpu` from `scripts/_gpu_guard.sh` before starting anything on the
GPU, or the next run fails with a misleading "less than desired GPU memory
utilization".

## Runs and artifacts

Training writes to `results/grpo_<UTC timestamp>/` with `results/grpo_latest`
symlinked to the newest, and logs to `results/logs/train_<UTC timestamp>.log` with
`train_latest.log` symlinked. Do not reintroduce fixed filenames: a log that each
run truncates will feed stale content to anything tailing it.

## Before trusting a result

Read the rollouts. `python -m rltool.eval.show_rollouts --task code --step 200`.
Every significant finding in this project that turned out to be wrong looked fine
in the aggregate metrics and was only caught by reading model output — see
[`LEARNING.md`](LEARNING.md) L1, L2, L27.

## Documentation map

| File | Contents |
|---|---|
| [`README.md`](README.md) | reproduction steps, architecture |
| [`PLAN.md`](PLAN.md) | design rationale, decided before implementation |
| [`PROMPTS.md`](PROMPTS.md) | exact prompt text per setting, strict/lenient results |
| [`WRITEUP.md`](WRITEUP.md) | approach, results, what I'd do next |
| [`LEARNING.md`](LEARNING.md) | 32 numbered engineering lessons with file:line refs |
