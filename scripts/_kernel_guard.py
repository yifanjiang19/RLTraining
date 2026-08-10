"""Preflight: fail loudly if Qwen3.5/3.6 Gated-DeltaNet runs on the slow path.

Qwen3.6-27B is `Qwen3_5ForConditionalGeneration`: 48 Gated-DeltaNet (linear
attention) layers + 16 full-attention layers. The GDN layers dispatch through
`fla` (flash-linear-attention) Triton kernels when available and silently fall
back to a pure-PyTorch reference otherwise. The fallback emits `warning_once`,
NOT an error, and costs multiples on every forward and backward.

That is the exact shape of failure this project keeps getting bitten by: nothing
crashes, the loss curve looks plausible, and the compute path is wrong
(LEARNING.md L27 -- silent logprob corruption; L25 -- the sandbox missing sympy).
So this is a hard gate run before training, not a note in a README.

WHAT THIS ASSERTS, AND WHY IT IS NOT `is_fast_path_available`
------------------------------------------------------------
transformers computes

    is_fast_path_available = all((causal_conv1d_fn, causal_conv1d_update,
                                  chunk_gated_delta_rule, fused_recurrent_gated_delta_rule))

(modeling_qwen3_5.py:219) which is False unless BOTH `fla` and `causal_conv1d`
are installed. But the two fall back independently (:421-423):

  * `chunk_gated_delta_rule`  -- the expensive op, run in all 48 GDN layers over
    the whole sequence. Comes from `fla`. Falling back to
    `torch_chunk_gated_delta_rule` is the expensive mistake. THIS IS FATAL.
  * `causal_conv1d_fn/_update` -- a short depthwise conv whose fallback is a
    plain `F.silu(self.conv1d(x))` (:501). Cheaper to live without, and it needs
    nvcc to build. THIS IS A WARNING.

Gating on the coarse `is_fast_path_available` flag would either block a run that
is actually fine, or -- worse -- teach the reader to ignore it. Gate on the op
that dominates the FLOPs.

    python scripts/_kernel_guard.py           # exit 1 if the fatal op is slow
    python scripts/_kernel_guard.py --strict  # also fail on causal_conv1d
"""

from __future__ import annotations

import argparse
import sys


def check() -> tuple[dict[str, object], list[str], list[str]]:
    """Return (facts, fatal_problems, warnings)."""
    facts: dict[str, object] = {}
    fatal: list[str] = []
    warn: list[str] = []

    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as m
    except ImportError as exc:  # transformers too old to know the architecture
        return ({}, [f"cannot import modeling_qwen3_5 ({exc}); transformers lacks "
                     "Qwen3.5/3.6 support -- need >=5.14"], [])

    import transformers

    facts["transformers"] = transformers.__version__

    # The decisive op: present iff flash-linear-attention imported successfully.
    gdn_fast = m.chunk_gated_delta_rule is not None
    recurrent_fast = m.fused_recurrent_gated_delta_rule is not None
    conv_fast = m.causal_conv1d_fn is not None
    facts["chunk_gated_delta_rule"] = "fla" if gdn_fast else "torch fallback"
    facts["fused_recurrent_gated_delta_rule"] = "fla" if recurrent_fast else "torch fallback"
    facts["causal_conv1d"] = "kernel" if conv_fast else "torch fallback"
    facts["is_fast_path_available"] = m.is_fast_path_available

    if not gdn_fast:
        fatal.append(
            "chunk_gated_delta_rule is the pure-PyTorch reference: all 48 GDN "
            "layers are on the slow path. Fix: pip install flash-linear-attention"
        )
    if not recurrent_fast:
        fatal.append(
            "fused_recurrent_gated_delta_rule missing (fla): single-token decode "
            "in the GDN layers is on the slow path. Fix: pip install flash-linear-attention"
        )
    if not conv_fast:
        warn.append(
            "causal_conv1d absent -> short depthwise conv uses F.silu(conv1d(x)). "
            "Tolerable; needs nvcc to build (conda install -c nvidia cuda-nvcc)."
        )

    try:
        import fla

        facts["fla"] = getattr(fla, "__version__", "?")
    except ImportError:
        facts["fla"] = "MISSING"

    try:
        import torch

        facts["torch"] = torch.__version__
        facts["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            facts["gpus"] = torch.cuda.device_count()
            cap = torch.cuda.get_device_capability(0)
            facts["sm"] = f"{cap[0]}.{cap[1]}"
            # fla's Triton kernels want >= Ampere; H100 is 9.0.
            if cap[0] < 8:
                fatal.append(f"GPU sm_{cap[0]}{cap[1]} < sm_80; fla Triton kernels need Ampere+")
    except ImportError:
        fatal.append("torch not importable")

    try:
        import peft

        facts["peft"] = peft.__version__
    except ImportError:
        fatal.append("peft missing -- LoRA is mandatory at 27B (full FT needs 414 GiB of AdamW state)")

    return facts, fatal, warn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="also fail when causal_conv1d is unavailable")
    args = ap.parse_args()

    facts, fatal, warn = check()

    print("== Qwen3.5/3.6 kernel preflight ==")
    for key, value in facts.items():
        print(f"  {key:34s} {value}")

    for w in warn:
        print(f"  WARN  {w}")
    for f in fatal:
        print(f"  FATAL {f}", file=sys.stderr)

    if fatal or (args.strict and warn):
        print("\nPREFLIGHT FAILED -- refusing to train on the slow path.", file=sys.stderr)
        return 1
    print("\nPreflight OK: the dominant GDN op runs on fla kernels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
