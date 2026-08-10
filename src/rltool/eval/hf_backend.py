"""HuggingFace `generate()` backend, for models vLLM cannot serve.

WHY THIS EXISTS. meta-models/Muse-Glimmer-30B is a real 30B model
(MuseGlimmerForConditionalGeneration, model_type "muse_glimmer", 59.6 GB bf16),
but no released vLLM can load it:

  * vllm 0.25.1 registry  : 356 architectures, MuseGlimmer absent
  * vllm main             : no muse_glimmer entry; support is an OPEN, unmerged
                            PR (vllm-project/vllm#51655)
  * trust_remote_code     : the repo ships no modelling .py and no `auto_map`,
                            so there is nothing to trust-remote-code into
  * vllm 0.25.1           : has no `model_impl="transformers"` fallback either

transformers DOES support it, from 5.15.0 (src/transformers/models/muse_glimmer/).
So the only way to score this model today is the plain HF generate loop.

IT IS MUCH SLOWER THAN vLLM. No paged KV cache, no continuous batching; each
turn re-prefills the whole conversation. Expect roughly an order of magnitude
less throughput. That is a deliberate trade for being able to run the model at
all -- do not switch the Qwen runs to this backend.

The class deliberately mimics the tiny slice of the vLLM `LLM` API that
scripts/eval_agentic.py actually uses -- `.generate([text], sp)[0].outputs[0].text`
-- so episode() is byte-identical across backends and the two models are scored
by exactly the same harness.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class _Out:
    text: str


@dataclasses.dataclass
class _Req:
    outputs: list


class HFRunner:
    """Minimal vLLM-shaped wrapper around transformers .generate()."""

    def __init__(self, model: str, max_ctx: int = 24576, dtype: str = "bfloat16",
                 device_map: str = "auto", max_memory: dict | None = None) -> None:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        self.max_ctx = max_ctx
        cfg = AutoConfig.from_pretrained(model)
        arch = (getattr(cfg, "architectures", None) or ["?"])[0]

        # Multimodal checkpoints expose a *ForConditionalGeneration class that
        # AutoModelForCausalLM will refuse. Try the image-text-to-text auto class
        # first and fall back, so this works for both kinds without a flag.
        from transformers import AutoModelForCausalLM
        try:
            from transformers import AutoModelForImageTextToText as _Auto
        except ImportError:                                    # older transformers
            _Auto = AutoModelForCausalLM

        torch_dtype = getattr(torch, dtype)
        kw = dict(dtype=torch_dtype, device_map=device_map, low_cpu_mem_usage=True)
        if max_memory:
            kw["max_memory"] = max_memory
        try:
            self.model = _Auto.from_pretrained(model, **kw)
        except (ValueError, KeyError, TypeError):
            self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(model)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        print(f"[hf] loaded {model} ({arch}) dtype={dtype} device_map={device_map}",
              flush=True)

    def generate(self, prompts, sp, use_tqdm: bool = False):
        """`prompts` is a list of rendered strings; `sp` is a vLLM SamplingParams
        (or anything exposing temperature/top_p/max_tokens/stop)."""
        import torch

        outs = []
        for text in prompts:
            enc = self.tok(text, return_tensors="pt", truncation=True,
                           max_length=self.max_ctx)
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            n_in = enc["input_ids"].shape[-1]
            temp = float(getattr(sp, "temperature", 0.0) or 0.0)
            gen_kw = dict(
                max_new_tokens=int(getattr(sp, "max_tokens", 1024)),
                do_sample=temp > 0,
                pad_token_id=self.tok.pad_token_id,
            )
            if temp > 0:
                gen_kw["temperature"] = temp
                gen_kw["top_p"] = float(getattr(sp, "top_p", 1.0) or 1.0)
            # vLLM's stop=["</bash>"] with include_stop_str_in_output=True; the
            # transformers equivalent keeps the stop string in the output too,
            # which the <bash> regex depends on.
            stop = list(getattr(sp, "stop", None) or [])
            if stop:
                gen_kw["stop_strings"] = stop
                gen_kw["tokenizer"] = self.tok
            with torch.inference_mode():
                ids = self.model.generate(**enc, **gen_kw)
            new = ids[0][n_in:]
            outs.append(_Req(outputs=[_Out(text=self.tok.decode(
                new, skip_special_tokens=True))]))
        return outs
