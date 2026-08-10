"""Action protocols: how a model is asked for a command and how results return.

WHY THIS IS PLUGGABLE. Our scaffold asked every model for `<bash>...</bash>` in
plain prose. That is right for Qwen3.5, which we RL on that format, and wrong for
a model with its own tool channel. Measured on Muse-Glimmer-30B: all 8 replies
parsed as `<bash>`, yet the episode degenerated to `ls`, `pwd`, `echo hi` and a
16-byte diff, because the model was also echoing our user turn back and emitting
its native routing tokens (` to=self`, `assistant to=bash`). Scoring that would
have measured our adapter, not the model.

Muse-Glimmer's chat template (chat_template.jinja) accepts a `tools` argument and
then renders:
  * tool schemas into the system turn, via render_tool_defs
  * '# Valid recipients: "self", "bash.*", "user".'
  * assistant calls as
      <|start|>assistant to=bash<|message|>
      <atem:function_calls><atem:invoke name="bash">
      <atem:parameter name="command">...</atem:parameter>
      </atem:invoke></atem:function_calls>
  * results as role="tool" ->
      <|start|>tool bash<|message|><tool_output name="bash">...</tool_output>

So ATEM is the model's real interface and BashTag is ours. Both protocols expose
the same five methods, and episode() only talks to that interface, so the two
models run through identical harness logic.

NOTE on render_atem: the template raises if tool_call.function.arguments is a
JSON *string* ("a JSON string cannot be parsed in the HF jinja sandbox"), so
history must carry arguments as a real dict.
"""

from __future__ import annotations

import re

DONE_RE = re.compile(r"<done\s*/?>|</done>", re.I)
THINK_RE = re.compile(r"^.*?</think>", re.S)


class BashTagProtocol:
    """`<bash>cmd</bash>` in prose; observations are plain user turns."""

    name = "bash"
    uses_tools_arg = False
    stop = ["</bash>"]
    _BASH = re.compile(r"<bash>(.*?)</bash>", re.S)

    def __init__(self, system: str):
        self.system = system

    def initial_messages(self, task_prompt: str) -> list[dict]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": task_prompt}]

    def render(self, tok, msgs) -> str:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def parse(self, text: str):
        """-> ('cmd', s) | ('done', None) | ('noop', None)"""
        if DONE_RE.search(text):
            return ("done", None)
        m = self._BASH.search(THINK_RE.sub("", text) or text)
        return ("cmd", m.group(1).strip()) if m else ("noop", None)

    def append_action(self, msgs, text, parsed):
        msgs.append({"role": "assistant", "content": text})

    def append_observation(self, msgs, body: str, exit_code):
        msgs.append({"role": "user",
                     "content": f"<output exit_code={exit_code}>\n{body}\n</output>"})

    def append_format_error(self, msgs):
        msgs.append({"role": "user",
                     "content": "No <bash> command found. Emit one command in "
                                "<bash></bash>, or <done/> if finished."})


BASH_TOOL = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run a command in a persistent bash shell inside the repository "
            "container. The working directory and shell variables survive between "
            "calls. Returns the command's combined stdout and stderr. Do not run "
            "interactive programs, pagers or editors."),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run, e.g. "
                                   "grep -rn \"some_function\" --include=*.py .",
                },
            },
            "required": ["command"],
        },
    },
}]


class AtemProtocol:
    """Native tool channel for Muse-Glimmer-style templates."""

    name = "atem"
    uses_tools_arg = True
    # Do NOT stop on <|eom|>. Measured: the model emits a `to=self` REASONING
    # turn first, closes it with <|eom|>, and only then emits `to=bash` with the
    # actual call. Stopping at <|eom|> truncated every episode at the end of
    # reasoning, so no tool call was ever produced and the parser read the
    # reasoning as a finished answer.
    stop = ["</atem:function_calls>", "<|eot|>"]
    _SELF = re.compile(r"^\s*to=self.*?(?:<\|eom\|>|<\|start\|>assistant)", re.S)
    _INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)(?:</atem:invoke>|$)', re.S)
    _PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)(?:</atem:parameter>|$)', re.S)

    def __init__(self, system: str, tools=None):
        self.system = system
        self.tools = tools or BASH_TOOL

    def initial_messages(self, task_prompt: str) -> list[dict]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": task_prompt}]

    def render(self, tok, msgs) -> str:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, tools=self.tools)

    def parse(self, text: str):
        m = self._INVOKE.search(text)
        if not m:
            # Reasoning-only output (`to=self ...`) is NOT a finished answer -- the
            # model just did not get to its tool call. Nudge instead of ending the
            # episode, which is what silently produced 0-turn runs.
            if text.lstrip().startswith("to=self") and "to=bash" not in text:
                return ("noop", None)
            if DONE_RE.search(text) or " to=user" in text:
                return ("done", None)
            return ("noop", None)
        params = dict(self._PARAM.findall(m.group(2)))
        cmd = params.get("command") or params.get("cmd") or ""
        return ("cmd", cmd.strip()) if cmd.strip() else ("noop", None)

    def append_action(self, msgs, text, parsed):
        kind, cmd = parsed
        if kind == "cmd":
            # arguments MUST be a dict: the template raises on a JSON string.
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": "call_%d" % len(msgs), "type": "function",
                                         "function": {"name": "bash",
                                                      "arguments": {"command": cmd}}}]})
        else:
            msgs.append({"role": "assistant", "content": text})

    def append_observation(self, msgs, body: str, exit_code):
        msgs.append({"role": "tool", "name": "bash",
                     "content": f"exit_code={exit_code}\n{body}"})

    def append_format_error(self, msgs):
        msgs.append({"role": "user",
                     "content": "No tool call found. Call the `bash` function with "
                                "a `command` parameter, or reply to the user when done."})


def pick(tok, system: str, forced: str = "auto"):
    """Choose a protocol. `auto` sniffs the tokenizer's chat template."""
    if forced == "bash":
        return BashTagProtocol(system)
    if forced == "atem":
        return AtemProtocol(system)
    tmpl = getattr(tok, "chat_template", None) or ""
    if "atem:function_calls" in tmpl:
        return AtemProtocol(system)
    return BashTagProtocol(system)
