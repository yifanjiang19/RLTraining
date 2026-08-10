"""Async RL trainer: ONE GPU, full-parameter, fp32 optimizer state in host RAM.

Consumes trajectories from the spool, forms GRPO groups, takes a policy-gradient
step, and publishes new weights for the samplers to pick up.

EVERYTHING STAYS ON GPU -- no CPU offload. Full-parameter 9.41B with bf16 params
+ bf16 grads + fp32 master + fp32 Adam m,v is 16 B/param = 140.2 GiB total. FSDP2
shards all of it across the trainer ranks, so the GPU count is set by that number
plus unsharded activations (~27 GiB at 16k, measured in P0):

    2 GPUs -> 70.1 GiB/GPU state + 27 = 97 GiB   OOM
    3 GPUs -> 46.7 GiB/GPU state + 27 = 74 GiB   fits   <- minimum
    4 GPUs -> 35.1 GiB/GPU state + 27 = 62 GiB   comfortable

Hence 3 trainer GPUs and 5 samplers. An earlier version offloaded the optimizer
to host RAM to run on fewer GPUs; that made the step a CPU-bound elementwise pass
over 9.41B fp32 params (~245 GiB of memory traffic) and left the GPUs idle for
minutes per step.

LOSS. Token-level (DAPO) policy gradient over the group-relative advantage, with
the observation mask applied so container output never receives gradient. The
sampler's logprobs are used for an importance ratio against the trainer's
recomputed logprobs -- and, critically, the ratio is LOGGED, because this project
has already been burned once by a silently wrong ratio (LEARNING L27).

    CUDA_VISIBLE_DEVICES=7 python scripts/_async_trainer.py --steps 50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def token_logp_and_entropy(hidden, lm_head, targets, chunk: int = 1024):
    """Per-token logprob of `targets` AND per-token entropy, without ever
    materialising the full [T, vocab] tensor.

    vocab is 248,320. At T=16k a single fp32 logits tensor is 16k x 248320 x 4 B
    = 15.9 GiB, and log_softmax allocates another one -- 32 GiB on top of the
    35.1 GiB of params+grads already resident. Chunking over positions bounds it
    to `chunk` rows; each chunk's logits are recomputed in the backward pass.
    """
    import torch

    lps, ents = [], []
    for i in range(0, hidden.shape[0], chunk):
        h = hidden[i:i + chunk]
        t = targets[i:i + chunk]
        logits = lm_head(h).float()
        logz = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(-1, t[:, None])[:, 0] - logz
        # H = logZ - E_p[logit]; p = softmax(logits), computed in-place-ish so we
        # never hold a second full-size tensor.
        p = torch.softmax(logits, dim=-1)
        ent = logz - (p * logits).sum(-1)
        lps.append(lp)
        ents.append(ent)
        del logits, p
    return torch.cat(lps), torch.cat(ents)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--spool", default="results/async/spool")
    ap.add_argument("--weights", default="results/async/weights")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--groups-per-step", type=int, default=1)
    ap.add_argument("--prompts-per-update", type=int, default=16,
                    help="distinct tasks whose gradients accumulate before one "
                         "optimizer step; micro-batch stays 1 trajectory")
    ap.add_argument("--min-batch", type=int, default=8,
                    help="gradient-bearing trajectories required before stepping; "
                         "zero-advantage ones are discarded, not padded")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-coef", type=float, default=0.02,
                    help="weight on KL(trainer||sampler); the only thing bounding "
                         "off-policy drift now that the staleness cap is gone")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--publish-every", type=int, default=1)
    ap.add_argument("--out", default="results/async/train_log.jsonl")
    ap.add_argument("--archive", default="results/async/trajectories")
    ap.add_argument("--archive-every", type=int, default=20)
    ap.add_argument("--tb", default="results/async/tb")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    # 224 cores on this host; torch defaults to half. The optimizer step is pure
    # CPU elementwise work over 9.41B fp32 params, so threads translate directly
    # into step time.
    torch.set_num_threads(min(96, (__import__("os").cpu_count() or 8)))
    from transformers import Qwen3_5ForConditionalGeneration

    from rltool.train.async_rl import TrajectorySpool, WeightBus, group_advantages

    import os as _os
    world = int(_os.environ.get("WORLD_SIZE", "1"))
    rank = int(_os.environ.get("RANK", "0"))
    if world > 1:
        import torch.distributed as dist
        import datetime as _dt
        # The CPU-offloaded optimizer step takes seconds and runs between
        # collectives; the 10-minute default watchdog is tight once batches grow.
        dist.init_process_group("nccl", timeout=_dt.timedelta(minutes=60))
        torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank if world > 1 else 0)
    is_main = rank == 0
    if is_main:
        print(f"[trainer] loading {args.model} (world={world})", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True)
    if world > 1:
        # Shard params+grads across the trainer GPUs; the optimizer stays on host
        # regardless. 2 GPUs takes params+grads from 35.1 to 17.5 GiB/GPU, which
        # is what buys the longer trainable context.
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for mod in model.model.modules():
            if type(mod).__name__ == "Qwen3_5DecoderLayer":
                fully_shard(mod, mp_policy=mp, reshard_after_forward=True)
        # Shard the modules we actually CALL -- `model.model` and `model.lm_head` --
        # not the top-level wrapper. FSDP2 installs its unshard hooks on the wrapped
        # module's forward; sharding the root and then invoking a submodule skips
        # them and the first op dies with
        #   aten.embedding.default got mixed torch.Tensor and DTensor
        # because embed_tokens' weight is still a shard. Identical mistake to the
        # one already fixed in scripts/_p0_memprofile.py -- the lesson did not get
        # carried across, so it is written down here too.
        fully_shard(model.model, mp_policy=mp, reshard_after_forward=True)
        fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=False)
    model = model.to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()                      # checkpointing is gated on self.training
    # Plain AdamW ON DEVICE -- no CPU offload anywhere. Under FSDP2 every
    # parameter is a DTensor shard, so torch shards the fp32 master and the Adam
    # moments across the trainer GPUs automatically: 140.2 GiB of state becomes
    # 46.7 GiB/GPU on 3, which is why the trainer needs 3 GPUs and not 2 (2 would
    # be 70.1 GiB/GPU and OOM before a single activation).
    # foreach=False: the fused path batches tensors and is unreliable when any
    # parameter is not a DTensor.
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=0.0, foreach=False)
    if is_main:
        n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad)
        print(f"[trainer] AdamW on GPU, fp32 state sharded over {world} rank(s): "
              f"~{n_tr*16/2**30/max(world,1):.1f} GiB/GPU", flush=True)

    spool = TrajectorySpool(args.spool, archive=args.archive,
                            archive_every=args.archive_every)
    bus = WeightBus(args.weights)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.out, "a")
    tb = None
    if is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(args.tb)
            print(f"[trainer] tensorboard -> {args.tb}", flush=True)
        except Exception as exc:  # noqa: BLE001 -- logging must never kill training
            print(f"[trainer] tensorboard unavailable: {exc}", flush=True)

    need = args.group_size * args.groups_per_step
    step = 0
    pending: list = []
    ready: list = []            # gradient-bearing trajectories awaiting a step
    n_dropped_total = 0
    n_seen_total = 0
    if is_main:
        print(f"[trainer] waiting for trajectories (need {need}/step)", flush=True)

    while step < args.steps:
        # ONLY RANK 0 TOUCHES THE SPOOL. It is a shared filesystem queue, so with
        # every rank draining it each got a DIFFERENT batch and they unlinked each
        # other's files. Different batches means a different number of forward
        # passes per rank, the FSDP all-gathers stop lining up, and the run dies
        # with a NCCL collective timeout (watchdog -> SIGABRT) minutes later,
        # nowhere near the actual cause.
        # NB: name this `has_batch`, not `ready`. `ready` is the accumulator of
        # gradient-bearing trajectories below; reusing the name here overwrote it
        # with [True] and the first usable group died on
        #   TypeError: cannot unpack non-iterable bool object
        if is_main:
            pending += spool.drain(limit=need * 4)
            has_batch = [len(pending) >= need]
        else:
            has_batch = [False]
        if world > 1:
            import torch.distributed as dist
            dist.broadcast_object_list(has_batch, src=0)
        if not has_batch[0]:
            time.sleep(5)
            continue
        if is_main:
            batch, pending = pending[:need], pending[need:]
            payload = [batch]
        else:
            payload = [None]
        if world > 1:
            import torch.distributed as dist
            dist.broadcast_object_list(payload, src=0)
        batch = payload[0]

        adv_map = group_advantages(batch)   # R - mean(R_group), no /std
        counters: dict[str, int] = {}
        advs = []
        for t in batch:
            i = counters.get(t.group_id, 0)
            counters[t.group_id] = i + 1
            advs.append(adv_map[f"{t.group_id}:{i}"])

        # DYNAMIC SAMPLING: drop every zero-advantage trajectory and keep draining
        # until enough gradient-bearing ones have accumulated.
        #
        # A group whose rollouts all score alike gives A = R - mean = 0 for every
        # member, so it contributes exactly nothing to the policy gradient. The
        # first 14 steps of this run were entirely such groups: pg=0.0000 on all
        # of them, and the only thing moving the weights was the KL term pulling
        # the trainer back toward the sampler. Stepping on those batches spends an
        # optimizer update to learn nothing.
        #
        # Safe under FSDP2 because rank 0 broadcasts the batch and every rank
        # recomputes the same advantages, so all ranks drop the same items and
        # issue the same collectives. Dropping per-rank would desynchronise them.
        kept = [(t, a) for t, a in zip(batch, advs) if a != 0.0]
        n_dropped_total += len(batch) - len(kept)
        n_seen_total += len(batch)
        ready.extend(kept)
        # GRADIENT ACCUMULATION OVER PROMPTS. Micro-batch stays 1 trajectory (that
        # is what bounds activation memory at 16k tokens), but the optimizer only
        # steps once `prompts_per_update` DISTINCT tasks have contributed. With one
        # prompt per step the update direction is set by a single repo's quirks and
        # the advantage baseline never averages across tasks; 16 prompts matches the
        # 1.5B runs in this repo (16 prompts x G=16).
        n_prompts_ready = len({t.group_id for t, _ in ready})
        if n_prompts_ready < args.prompts_per_update or len(ready) < args.min_batch:
            if is_main and (len(batch) - len(kept)) == len(batch):
                print(f"[trainer] all {len(batch)} zero-advantage, discarded "
                      f"(accum {n_prompts_ready}/{args.prompts_per_update} prompts, "
                      f"{len(ready)} traj; {n_dropped_total}/{n_seen_total} dropped)",
                      flush=True)
            elif is_main:
                print(f"[trainer] +{len(kept)} traj -> accum "
                      f"{n_prompts_ready}/{args.prompts_per_update} prompts "
                      f"({len(ready)} traj)", flush=True)
            continue
        batch = [t for t, _ in ready]
        advs = [a for _, a in ready]
        ready = []

        t0 = time.time()
        opt.zero_grad()
        tot_tok = sum(int(sum(t.mask)) for t in batch) or 1
        loss_sum = 0.0
        pg_sum = 0.0
        ratios: list[float] = []
        kls: list[float] = []
        ents_b: list[float] = []

        # Every rank walks the SAME list in the SAME order and runs the SAME number
        # of forwards. A zero-advantage trajectory is scaled to zero rather than
        # skipped: `continue` would make the ranks issue different collectives.
        for t, a in zip(batch, advs):
            ids = (t.prompt_ids + t.completion_ids)[: args.max_len]
            n_c = len(ids) - len(t.prompt_ids)
            if n_c <= 1 or not any(t.mask):
                continue                       # identical on every rank: same data
            inp = torch.tensor([ids], device=dev)
            hidden = model.model(input_ids=inp).last_hidden_state[0, :-1]
            tgt = inp[0, 1:]
            logp, ent = token_logp_and_entropy(hidden, model.lm_head, tgt)
            sl = logp[len(t.prompt_ids) - 1:]
            ent_sl = ent[len(t.prompt_ids) - 1:]
            m = torch.tensor(t.mask[:n_c], device=dev, dtype=torch.float32)[: sl.numel()]
            old = torch.tensor(t.logprobs[:n_c], device=dev)[: sl.numel()]
            sl = sl[: m.numel()]
            log_ratio = (sl - old).clamp(-5, 5)          # trainer minus sampler
            ratio = torch.exp(log_ratio)
            ratios.append(((ratio * m).sum() / m.sum().clamp(min=1)).item())

            # DAPO token-level: sum over active tokens, normalised by the batch's
            # total active count (not per-sequence) so long episodes are not
            # down-weighted relative to short ones.
            # a == 0 (degenerate group) contributes no policy gradient, but the
            # forward/backward still runs so the collectives stay in lockstep.
            pg = -(a * ratio.detach() * sl * m).sum() / tot_tok

            # KL(trainer || sampler), k3 estimator: exp(-lr) + lr - 1. Unlike the
            # naive mean(-log_ratio) this is non-negative and low-variance, so it
            # cannot silently reward drift by going negative.
            #
            # In ASYNC RL this term does real work. The behaviour policy that
            # generated the trajectory is already a few versions behind the
            # trainer, and with the staleness cap removed nothing else bounds how
            # far the two drift apart. Penalising KL to the SAMPLER (not to a
            # frozen reference) is what keeps the stored logprobs -- and therefore
            # the importance ratio -- meaningful.
            nlr = -log_ratio
            kl_tok = torch.exp(nlr) + log_ratio - 1.0
            kl = (kl_tok * m).sum() / tot_tok
            kls.append((kl_tok * m).sum().item() / max(m.sum().item(), 1))
            # Entropy over the model's OWN tokens only (mask), in nats. This is
            # the collapse detector: reward can rise while the policy quietly
            # becomes deterministic, which is what happened in this repo's 1.5B
            # runs (entropy 0.7 -> 0.17 with beta=0).
            ents_b.append((ent_sl[: m.numel()] * m).sum().item() / max(m.sum().item(), 1))

            loss = pg + args.kl_coef * kl
            loss.backward()
            loss_sum += loss.item()
            pg_sum += pg.item()

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        step += 1
        dt = time.time() - t0

        n_active = sum(1 for a in advs if a != 0.0)
        rec = {"step": step, "loss": loss_sum, "pg_loss": pg_sum,
               "prompts_in_step": len({t.group_id for t in batch}),
               "traj_in_step": len(batch),
               "kl_sampler_trainer": (sum(kls) / len(kls)) if kls else 0.0,
               "entropy": (sum(ents_b) / len(ents_b)) if ents_b else 0.0,
               "is_ratio": (sum(ratios) / len(ratios)) if ratios else 0.0,
               "grad_norm": gn,
               "reward_mean": sum(t.reward for t in batch) / len(batch),
               "frac_zero_adv": 1 - n_active / len(batch),
               "dropped_frac_cum": n_dropped_total / max(n_seen_total, 1),
               "n_dropped_cum": n_dropped_total,
               "mean_turns": sum(t.turns for t in batch) / len(batch),
               "spool_depth": spool.depth(), "step_s": round(dt, 1)}
        if is_main:
          print(f"[trainer] step {step}: prompts={rec['prompts_in_step']} "
              f"traj={rec['traj_in_step']} loss={loss_sum:.4f} pg={pg_sum:.4f} "
              f"kl={rec['kl_sampler_trainer']:.4f} ent={rec['entropy']:.4f} "
              f"is={rec['is_ratio']:.3f} "
              f"gn={gn:.3f} reward={rec['reward_mean']:.3f} "
              f"zero_adv={rec['frac_zero_adv']:.2f} "
              f"dropped={rec['dropped_frac_cum']:.0%} depth={rec['spool_depth']} "
              f"{dt:.0f}s", flush=True)
        if is_main:
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            if tb is not None:
                for k, v in rec.items():
                    if isinstance(v, (int, float)) and k != "step":
                        tb.add_scalar(f"train/{k}", v, step)
                # reward distribution, not just the mean: with a binary reward the
                # mean hides whether a group was 1/16 or 8/16, which is exactly
                # what decides if there was any gradient at all.
                tb.add_histogram("train/reward_hist",
                                 __import__("numpy").array([t.reward for t in batch]), step)
                tb.flush()

        if step % args.publish_every == 0:
            if world > 1:
                # FSDP2 shards the state dict; gather a FULL one on rank 0 or the
                # samplers would receive 1/N of every tensor.
                from torch.distributed.checkpoint.state_dict import (
                    StateDictOptions, get_model_state_dict)
                # cpu_offload here is NOT training offload -- it lands the
                # gathered FULL state dict in host memory so it can be written to
                # the weight bus. Gathering 17.5 GiB of bf16 weights on-device
                # instead would spike GPU memory right after the backward pass.
                # Training itself (params, grads, optimizer) stays entirely on GPU.
                sd = get_model_state_dict(model, options=StateDictOptions(
                    full_state_dict=True, cpu_offload=True))
            else:
                sd = {k: v.detach().to("cpu", torch.bfloat16)
                      for k, v in model.state_dict().items()}
            if is_main:
                bus.publish({k: v.to(torch.bfloat16) for k, v in sd.items()}, step)
                print(f"[trainer] published policy v{step}", flush=True)

    from rltool.proc import hard_exit
    hard_exit(0)


if __name__ == "__main__":
    main()
