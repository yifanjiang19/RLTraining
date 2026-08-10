# Making Muse-Glimmer-30B emit valid actions

**Scope.** This documents getting the model to produce well-formed tool calls
against our harness. It is NOT a benchmark result: at time of writing there is
no completed SWE-bench Pro score for Muse-Glimmer (see "Still open" at the end).
"Correct" here means a parsed, executable action -- nothing about task success.

`meta-models/Muse-Glimmer-30B` needed four fixes before it produced a single
valid action. Every one of them was silent — the harness reported plausible
numbers at each stage, and only reading the raw model output showed they were
wrong. Setup instructions are in [`README.md`](README.md) §5; this file is the
reasoning.

The short version: **the model was never the problem.** Three of the four bugs
were in our adapter, and the fourth was infrastructure.

---

## 0. What the model is

| | |
|---|---|
| arch | `MuseGlimmerForConditionalGeneration`, `model_type: muse_glimmer` |
| size | 59.6 GB bf16, 52 layers, hidden 6656, vocab 202048 |
| modality | `image-text-to-text` (we use text only) |
| serving | **no released vLLM supports it** |

```
vllm 0.25.1 registry : 356 architectures, MuseGlimmer absent
vllm main            : no muse_glimmer entry; support is an unmerged PR (#51655)
trust_remote_code    : repo ships no modelling .py and no auto_map
vllm 0.25.1          : no model_impl="transformers" fallback
transformers 5.15.0  : SUPPORTED
```

So the only path is `transformers.generate()`, which is why
`src/rltool/eval/hf_backend.py` exists. It is roughly 10× slower than vLLM (no
paged KV cache, no continuous batching, full re-prefill each turn). Do not move
the Qwen runs onto it.

---

## 1. Wrong action protocol — the expensive one

**Symptom.** The first run looked healthy. 8 turns, **8/8 replies parsed as
valid `<bash>` blocks, zero format errors.** It scored 0.

**What the rollouts actually showed:**

```
1. find /app -type f -name "*.go" | head -n 200
2. ls -la /app
3. ls /app
4. pwd
5. echo hi          <- turn 5 of 8
6. ls /app
7. find / -maxdepth 2 -type d -name app
8. ls /
```

`echo hi`. Never read a file, never edited, 16-byte diff → `patch_failed`.

The raw first reply gave it away:

```
 to=self<uploaded_files>
/app
</uploaded_files>
I've uploaded a code repository in the directory /app...
assistant to=bash<bash>
find /app -type f -name "*.go" | head -n 200
</bash>
```

It was **echoing our user turn back** and emitting native routing tokens —
`to=self`, `assistant to=bash`. Our scaffold demands `<bash>` tags in prose. This
model has a real tool channel and was improvising a bridge between the two.

**Why it matters.** A 0% here measures our adapter, not the model — the same
mistake as scoring Qwen on Terminus-2 JSON.

**Fix.** Read the model's own `chat_template.jinja`. It accepts a `tools`
argument and then renders an Anthropic-style ATEM protocol:

```
system  : tool schemas via render_tool_defs
        : # Valid recipients: "self", "bash.*", "user".
call    : <|start|>assistant to=bash<|message|>
          <atem:function_calls><atem:invoke name="bash">
          <atem:parameter name="command">...</atem:parameter>
          </atem:invoke></atem:function_calls>
result  : <|start|>tool bash<|message|><tool_output name="bash">...</tool_output>
```

`src/rltool/eval/protocols.py` implements this as `AtemProtocol` alongside the
existing `BashTagProtocol`, behind one interface that `episode()` talks to. Both
models therefore run identical harness logic. `pick()` sniffs the chat template
for `atem:function_calls`, so selection is automatic:

```
Qwen/Qwen3.5-9B              -> bash
meta-models/Muse-Glimmer-30B -> atem
```

**Gotcha.** The template raises if `tool_call.function.arguments` is a JSON
*string* ("a JSON string cannot be parsed in the HF jinja sandbox"). History must
carry arguments as a real dict.

---

## 2. Stopping on `<|eom|>` — truncated every tool call

**Symptom.** With ATEM wired in, episodes ended at turn 0 with no action.

**Raw output:**

```
' to=selfWe need to list files in /app. Use bash tool.'
parsed: ('done', None)
```

**Cause.** The model emits a **`to=self` reasoning turn first**, closes it with
`<|eom|>`, and only *then* emits `to=bash` with the call. I had `<|eom|>` in the
stop list, so generation was cut at the end of reasoning — the tool call never
happened. My parser then read reasoning-only output as a finished answer and
ended the episode.

**Fix.** Two changes in `AtemProtocol`:

```python
stop = ["</atem:function_calls>", "<|eot|>"]     # NOT <|eom|>
```

and in `parse()`, reasoning-only output returns `noop` (nudge) rather than
`done`.

**After:**

```
' to=selfWe need to list files in /app. Use bash tool.
  assistant to=bash<atem:function_calls>
  <atem:invoke name="bash">
  <atem:parameter name="command">ls -la /app</atem:parameter>
  </atem:invoke></atem:function_calls>'
parsed: ('cmd', 'ls -la /app')
```

Reasoning → route → well-formed call → parsed. This is the fix that made the
model *act*; whether it then solves anything is unmeasured.

---

## 3. Silent CPU offload and OOM

**Symptom one.** `Some parameters are on the meta device because they were
offloaded to the cpu`, then `OutOfMemoryError ... 17.44 MiB is free` during
generation.

`device_map="auto"` sizes shards from free memory *at load time*. On a shared
box a neighbour then grows and generation OOMs — and accelerate had already
quietly pushed layers to CPU, which is ~100× slower and would have been reported
as "the model is slow" rather than "the model is misconfigured".

**Fix.** `--gpu-mem-gib N` sets an explicit per-GPU cap and, critically:

```python
mm["cpu"] = "0GiB"      # refuse CPU offload rather than silently degrade
```

**Symptom two.** OOM at load: `Tried to allocate 12.27 GiB ... Process 3210216
has 69.49 GiB in use`.

**Cause.** Not us — a co-tenant expanded to 69.5 GB on the target cards.

**Fix.** Spread wider and ask for less per card: **4 GPUs × 20 GiB = 80 GiB**
covers 59.6 GB of weights plus KV and survives a neighbour taking ~59 GB.
Two cards × 34 GiB does not.

---

## 4. Environment

`muse_glimmer` landed in **transformers 5.15.0**; we were on 5.14.1. vLLM pins
only `transformers>=5.5.3`, so the upgrade is allowed — but a broken vLLM breaks
training too, so it was verified, not assumed:

```
vllm 0.25.1 imports, 356 archs, Qwen3_5ForConditionalGeneration present
Qwen3.5 config loads
238 tests pass
```

Rollback: `pip install transformers==5.14.1`.

---

## What this cost, and the lesson

Four silent failures. In order, the harness reported: a clean 8/8 parse rate; a
0-turn episode; a "slow" model; and a load-time crash. **None of them said
"wrong protocol".**

The generalisable rule is the one already in `CLAUDE.md` — read the rollouts.
Aggregate metrics said the scaffold was working at the exact moment the model was
typing `echo hi`. The raw string ` to=self<uploaded_files>` was the whole
diagnosis, and it took thirty seconds to look at.

Corollary for adding any future model: **check its chat template before running
anything.** If it declares a tool channel, use it. Forcing a model into another
model's prose format produces output that parses perfectly and means nothing.

---

## Still open

No SWE-bench Pro score exists for this model yet. The protocol works, but the
run dies during the episode loop with **no traceback, no OOM message, and the
GPUs fully released** -- the signature of a SIGKILL. The host is the suspect:
2014 GB total with ~45 GB free and ~700 GB of swap in use across tenants, while
our own cgroup sits at ~339 GiB. A minimal generation test with the same model
and the same memory cap succeeds; it is the combination of the 30B model and
concurrent podman containers that gets killed.

So the remaining work is infrastructure, not protocol:
  * run generation and containers with lower simultaneous residency, or
  * wait for host pressure to drop, or
  * accept that this box cannot host a 30B HF-backend agentic run alongside the
    other tenants, and say so rather than reporting a degraded number.
