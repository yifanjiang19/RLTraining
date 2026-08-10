"""P0 gate: measure the real FSDP2 + LoRA forward/backward memory ceiling for Qwen3.6-27B.

The question this answers is the one that decides the whole agentic-RL project:
HOW LONG A SEQUENCE CAN WE BACKPROP? Activations are the binding constraint, not
parameters -- FSDP shards parameters, not activations -- and Qwen3.5's hybrid
Gated-DeltaNet blocks have no Ulysses/ring sequence parallelism (verl PR #6212
unmerged) and no varlen/THD packing kernel, so the usual escapes are closed.

Two things here are not optional and both would otherwise silently dominate:

  * CHUNKED LM HEAD. vocab is 248,320. Materialising logits for a 24k sequence is
    24576 x 248320 x 2 B = 11.4 GiB in bf16, plus an fp32 softmax on top. We
    recompute logits per chunk inside a checkpoint so peak stays bounded. Without
    this the profile measures the LM head, not the model.
  * ACTIVATION CHECKPOINTING on every decoder layer, which is what makes the
    0.625 MiB/token estimate the right mental model.

Run (3 free GPUs today; pass --derive-for 4 to also print the 4-GPU projection):

    torchrun --nproc_per_node=3 scripts/_p0_memprofile.py \
        --seqlens 8192,16384,24576,32768 --derive-for 4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

MODEL = os.environ.get("P0_MODEL", "Qwen/Qwen3.5-9B")
WRAP_CLS = "Qwen3_5DecoderLayer"


def log0(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(*a, flush=True)


def chunked_ce(hidden, lm_head, labels, chunk: int) -> torch.Tensor:
    """Cross-entropy without ever materialising the full [T, 248320] logits.

    Each chunk's logits are recomputed in the backward pass, so peak memory is
    set by `chunk`, not by sequence length.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    count = 0

    def one(h, lbl):
        logits = lm_head(h).float()
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)), lbl.reshape(-1), reduction="sum"
        )

    for i in range(0, hidden.size(1), chunk):
        h = hidden[:, i : i + chunk]
        lbl = labels[:, i : i + chunk]
        total = total + torch.utils.checkpoint.checkpoint(one, h, lbl, use_reentrant=False)
        count += lbl.numel()
    return total / max(count, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqlens", default="8192,16384,24576,32768")
    ap.add_argument("--mode", default="lora", choices=["lora", "full", "full-offload"],
                    help="lora: LoRA adapters only. full: full-parameter, optimizer on GPU "
                         "(expected OOM at 27B on 4x80GB: 407.7 GiB of AdamW state = 101.9 "
                         "GiB/GPU). full-offload: full-parameter with FSDP2 CPUOffloadPolicy, "
                         "which puts sharded params/grads/optimizer on CPU.")
    ap.add_argument("--master-dtype", default="bf16", choices=["bf16", "fp32"],
                    help="dtype of the SHARDED (master) parameters, which is also the "
                         "dtype AdamW keeps its state in. bf16 = cheapest but numerically "
                         "unsound (loses ~85%% of updates at lr=1e-5 without stochastic "
                         "rounding). fp32 = textbook mixed precision: fp32 master + fp32 "
                         "m,v, bf16 only for compute via MixedPrecisionPolicy.")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--ce-chunk", type=int, default=2048)
    ap.add_argument("--derive-for", type=int, default=0,
                    help="also project peak for this GPU count (shard-size delta)")
    ap.add_argument("--out", default="results/p0_memprofile.json")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    cfg = AutoConfig.from_pretrained(MODEL)
    log0(f"== loading {MODEL} (bf16, cpu) on {world} ranks ==")
    t0 = time.time()
    # The dtype the module holds IS the master dtype. FSDP2's MixedPrecisionPolicy
    # then all-gathers in bf16 for compute while the sharded master stays fp32, and
    # AdamW -- which allocates exp_avg/exp_avg_sq in the PARAMETER's dtype -- gets
    # fp32 state for free. Loading in bf16 instead silently gives bf16 optimizer
    # state and no master weights.
    load_dtype = torch.float32 if args.master_dtype == "fp32" else torch.bfloat16
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=load_dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    log0(f"   loaded in {time.time()-t0:.0f}s")

    if args.mode == "lora":
        # LoRA BEFORE sharding: peft rewrites Linear modules, which must happen
        # while the parameters are still plain tensors rather than DTensors.
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
        )
        model = get_peft_model(model, lcfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    # Bytes/param actually resident: master + grad + exp_avg + exp_avg_sq, all in
    # the master dtype (AdamW allocates state in the parameter's dtype).
    bpp = 4 if args.master_dtype == "fp32" else 2
    persist = trainable * bpp * 4          # master + grad + m + v
    log0(f"   mode={args.mode} master={args.master_dtype}: {trainable/1e9:.3f}B trainable "
         f"/ {total/1e9:.2f}B ({100*trainable/total:.2f}%)")
    log0(f"   persistent state {bpp*4} B/param = {persist/2**30:.1f} GiB total, "
         f"{persist/2**30/world:.1f} GiB/GPU on {world}, "
         f"{persist/2**30/4:.1f} GiB/GPU on 4")

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # gradient_checkpointing_enable() only takes effect in TRAIN mode: HF gates it
    # on `if self.gradient_checkpointing and self.training`. from_pretrained returns
    # a model in eval mode, so without this the checkpointing is silently skipped
    # and every layer stores full activations -- measured 77 GiB at T=8192.
    model.train()

    # get_base_model() exists only on a PeftModel; in full-parameter mode the
    # model is the bare Qwen3_5ForConditionalGeneration.
    base = model.get_base_model() if args.mode == "lora" else model
    inner = base.model            # Qwen3_5Model (language_model + visual)
    lm_head = base.lm_head

    # Shard the module we actually CALL (`inner`), not the PeftModel root.
    # FSDP2 installs its unshard hooks on the wrapped module's forward; calling a
    # submodule of a wrapped root skips them and the first op fails with
    #   "aten.embedding.default got mixed torch.Tensor and DTensor"
    # because embed_tokens' weight is still a sharded DTensor. lm_head is left
    # replicated (2.4 GiB/GPU) so the chunked CE below sees plain tensors.
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    # CPUOffloadPolicy keeps the sharded params AND grads on CPU, streaming them to
    # GPU per module for compute. The optimizer then naturally lives on CPU too,
    # which is the whole point at 27B: 305.8 GiB of fp32 master+m+v cannot sit on
    # 4x80GB, but it fits easily in this host's 578 GiB of free RAM.
    off = CPUOffloadPolicy(pin_memory=True) if args.mode == "full-offload" else None
    kw = {"mp_policy": mp, "reshard_after_forward": True}
    if off is not None:
        kw["offload_policy"] = off
    n_wrapped = 0
    for mod in inner.modules():
        if type(mod).__name__ == WRAP_CLS:
            fully_shard(mod, **kw)
            n_wrapped += 1
    fully_shard(inner, **kw)
    log0(f"   FSDP2: wrapped {n_wrapped} x {WRAP_CLS} + inner root, "
         f"cpu_offload={off is not None} "
         f"(lm_head sharded: {sum(p.numel() for p in lm_head.parameters())*2/2**30:.2f} GiB/GPU)")
    # lm_head MUST be sharded too, and not only for memory. Left replicated it is
    # (a) a correctness bug -- FSDP never reduces its gradient, so each rank would
    # update its own copy and the ranks silently diverge -- and (b) at fp32 master
    # it costs 1.017e9 x 16 B = 15.2 GiB/GPU of UNSHARDED optimizer state on every
    # rank. It also has to carry the same MixedPrecisionPolicy or its fp32 weight
    # meets the bf16 hidden state coming out of `inner`:
    #   "expected mat1 and mat2 to have the same dtype: c10::BFloat16 != float".
    # reshard_after_forward=False: the chunked CE calls it once per chunk, and
    # resharding between chunks would re-all-gather a 1B-param tensor each time.
    fully_shard(lm_head, mp_policy=mp, reshard_after_forward=False)
    if args.mode != "full-offload":
        model.to(dev)
    else:
        lm_head.to(dev)  # offload policy governs `inner`; the head still runs on GPU
    vocab = cfg.get_text_config().vocab_size

    # foreach=False is REQUIRED: `inner` is FSDP2-sharded (DTensor) while lm_head
    # is deliberately left replicated (plain Tensor), and AdamW's foreach path
    # batches them into one _foreach_mul_ call, raising
    #   "aten._foreach_mul_.Scalar: got mixed torch.Tensor and DTensor".
    # Sharding lm_head too is the alternative; foreach=False is the smaller change
    # and the optimizer step is negligible against rollout time in RL.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-5, foreach=False)

    torch.cuda.synchronize()
    dist.barrier()
    weights_gib = torch.cuda.memory_allocated(dev) / 2**30
    log0(f"   post-shard weights resident: {weights_gib:.2f} GiB/GPU\n")

    rows = []
    for T in [int(x) for x in args.seqlens.split(",")]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        ids = torch.randint(0, vocab, (1, T), device=dev)
        labels = ids.clone()
        ok, err, dt, peak = True, "", 0.0, 0.0
        try:
            torch.cuda.synchronize(); t = time.time()
            hidden = inner(input_ids=ids).last_hidden_state
            loss = chunked_ce(hidden, lm_head, labels, args.ce_chunk)
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); dt = time.time() - t
            peak = torch.cuda.max_memory_allocated(dev) / 2**30
        except torch.OutOfMemoryError:
            ok, err = False, "OOM"
            peak = torch.cuda.max_memory_allocated(dev) / 2**30
        except Exception as e:  # noqa: BLE001
            ok, err = False, f"{type(e).__name__}: {e}"[:200]
        finally:
            del ids, labels
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        peak_t = torch.tensor([peak], device=dev)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        peak = peak_t.item()
        act = max(peak - weights_gib, 0.0)
        row = {"seqlen": T, "ok": ok, "err": err, "peak_gib": round(peak, 2),
               "activations_gib": round(act, 2), "sec": round(dt, 2),
               "tok_per_s": round(T / dt, 1) if ok and dt > 0 else 0,
               "mib_per_token": round(act * 1024 / T, 4) if ok else None}
        if args.derive_for and args.derive_for != world:
            delta = (51.0 / world) - (51.0 / args.derive_for)
            row[f"derived_peak_{args.derive_for}gpu_gib"] = round(peak - delta, 2)
        rows.append(row)
        log0(f"  T={T:6d}  {'OK ' if ok else 'FAIL'}  peak={peak:6.2f} GiB  "
             f"act={act:6.2f}  {row['sec']:6.2f}s  {row['tok_per_s']:8.1f} tok/s  {err}")

    if rank == 0:
        out = {"model": MODEL, "world_size": world, "mode": args.mode, "master_dtype": args.master_dtype,
               "lora_rank": args.lora_rank, "trainable_b": round(trainable/1e9, 3),
               "ce_chunk": args.ce_chunk, "weights_gib_per_gpu": round(weights_gib, 2),
               "gpu": torch.cuda.get_device_name(0), "rows": rows}
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        log0(f"\nwrote {args.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
