"""Port of SWE-agent's two decisive tools, installed into the episode container.

WHY. Every row of the SWE-bench Pro leaderboard is SWE-agent, and the two things
it gives the model that our bash-only scaffold does not are `str_replace_editor`
(tools/edit_anthropic) and `filemap` (tools/filemap). Measured on our own 139
instance run with the bash-only scaffold:

    commands issued (2000): read-only 94%   edit 3%   test 2%
    episodes that never issue an edit : 68%
    empty final diff (no_patch)       : 95/139 = 68%
    resolved | a patch was produced   : 10/41  = 24.4%
    resolved overall                  : 10/139 =  7.2%

So patch QUALITY is fine and patch PRODUCTION is the failure. `filemap` attacks
the 94% spent reading; `str_replace_editor` attacks the 3% that are edits, by
turning "get shell quoting right inside sed -i" into a checked operation.

WHY SHELL EXECUTABLES RATHER THAN FUNCTION CALLING. SWE-agent exposes these
through native tool calls. Doing that here would replace our single text channel
with a structured one and break the token-level loss mask the GRPO trainer
depends on (model tokens mask=1, observation tokens mask=0). SWE-agent's own
tools are just executables in tools/*/bin, so installing them on PATH gives the
same capability through `<bash>` with no change to parsing or masking.

PYTHON 3.8. Measured interpreter versions in the benchmark images: python 3.9.23
(ansible), 3.11.2 (flipt/go), 3.8.10 (webclients/js), 3.9.2 (tutanota/ts). The
scripts therefore avoid the walrus-in-comprehension, `match`, and PEP 604 unions.
No third-party imports: the upstream filemap needs tree_sitter_languages, which
is not present in these images.

MULTI-LINE EDITS COME IN ON STDIN. The upstream tool receives old_str/new_str as
structured JSON arguments. A text-scaffold agent has to put them on a shell
command line instead, and quoting multi-line code through bash is exactly the
failure this tool exists to remove. So the primary interface is a heredoc with
conflict markers, which needs no escaping at all.
"""

from __future__ import annotations

STR_REPLACE_EDITOR = r'''#!/usr/bin/env python3
"""str_replace_editor - view/create/str_replace/insert/undo_edit with checks."""
from __future__ import print_function
import argparse, json, os, sys

HISTORY = "/tmp/.str_replace_editor_history.json"
MAX_RESPONSE_LEN = 16000
SNIPPET_LINES = 4
CLIPPED = ("<response clipped><NOTE>To save on context only part of this file "
           "has been shown to you. You should retry this tool after you have "
           "searched inside the file with `grep -n` in order to find the line "
           "numbers of what you are looking for.</NOTE>")


def truncate(s):
    if len(s) <= MAX_RESPONSE_LEN:
        return s
    return s[:MAX_RESPONSE_LEN] + "\n" + CLIPPED


def load_hist():
    try:
        with open(HISTORY) as f:
            return json.load(f)
    except Exception:
        return {}


def save_hist(h):
    try:
        with open(HISTORY, "w") as f:
            json.dump(h, f)
    except Exception:
        pass


def push_hist(path, content):
    h = load_hist()
    h.setdefault(path, []).append(content)
    h[path] = h[path][-10:]
    save_hist(h)


def numbered(text, start=1):
    out = []
    for i, line in enumerate(text.split("\n"), start):
        out.append("%6d\t%s" % (i, line))
    return "\n".join(out)


def read_file(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def write_file(path, text):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "w") as f:
        f.write(text)


def cmd_view(path, view_range):
    if os.path.isdir(path):
        hits = []
        for root, dirs, files in os.walk(path):
            depth = root[len(path):].count(os.sep)
            if depth >= 2:
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for n in sorted(files):
                if not n.startswith("."):
                    hits.append(os.path.join(root, n))
        print(truncate("\n".join(sorted(hits)[:500])))
        return 0
    if not os.path.isfile(path):
        print("ERROR: no such file: %s" % path); return 1
    text = read_file(path)
    if view_range:
        lines = text.split("\n")
        s, e = view_range
        if s < 1 or s > len(lines):
            print("ERROR: view_range start %d out of range 1..%d" % (s, len(lines))); return 1
        e = len(lines) if e == -1 else e
        e = min(e, len(lines))
        text = "\n".join(lines[s - 1:e])
        print(truncate(numbered(text, s))); return 0
    print(truncate(numbered(text))); return 0


def cmd_create(path, file_text):
    if os.path.isfile(path):
        print("ERROR: %s already exists; use str_replace or insert" % path); return 1
    write_file(path, file_text)
    push_hist(path, None)
    print("Created %s (%d bytes)" % (path, len(file_text)))
    return 0


def cmd_str_replace(path, old, new):
    if not os.path.isfile(path):
        print("ERROR: no such file: %s" % path); return 1
    text = read_file(path)
    n = text.count(old)
    if n == 0:
        print("ERROR: `old_str` not found in %s. It must match EXACTLY, including "
              "whitespace and indentation. Use `view` or `grep -n` to copy the "
              "exact text." % path)
        return 1
    if n > 1:
        lines = [i + 1 for i, l in enumerate(text.split("\n")) if old.split("\n")[0] in l]
        print("ERROR: `old_str` appears %d times in %s (near lines %s). Include "
              "more surrounding context so it is unique."
              % (n, path, ", ".join(str(x) for x in lines[:10])))
        return 1
    push_hist(path, text)
    new_text = text.replace(old, new, 1)
    write_file(path, new_text)
    idx = new_text.index(new) if new else new_text.index(old[:1]) if old else 0
    start_line = new_text[:idx].count("\n") + 1
    lines = new_text.split("\n")
    a = max(1, start_line - SNIPPET_LINES)
    b = min(len(lines), start_line + new.count("\n") + SNIPPET_LINES)
    print("Edited %s. Snippet:" % path)
    print(numbered("\n".join(lines[a - 1:b]), a))
    return 0


def cmd_insert(path, line_no, new_str):
    if not os.path.isfile(path):
        print("ERROR: no such file: %s" % path); return 1
    text = read_file(path)
    lines = text.split("\n")
    if line_no < 0 or line_no > len(lines):
        print("ERROR: insert_line %d out of range 0..%d" % (line_no, len(lines))); return 1
    push_hist(path, text)
    ins = new_str.split("\n")
    out = lines[:line_no] + ins + lines[line_no:]
    write_file(path, "\n".join(out))
    a = max(1, line_no - SNIPPET_LINES)
    b = min(len(out), line_no + len(ins) + SNIPPET_LINES)
    print("Inserted into %s. Snippet:" % path)
    print(numbered("\n".join(out[a - 1:b]), a))
    return 0


def cmd_undo(path):
    h = load_hist()
    if not h.get(path):
        print("ERROR: no edit history for %s" % path); return 1
    prev = h[path].pop()
    save_hist(h)
    if prev is None:
        try:
            os.remove(path)
        except OSError:
            pass
        print("Undid create: removed %s" % path); return 0
    write_file(path, prev)
    print("Undid last edit to %s" % path)
    return 0


def parse_stdin_block(raw):
    """Conflict-marker heredoc form:
         <<<<<<< OLD
         ...old...
         =======
         ...new...
         >>>>>>> NEW

    LENIENT ON PURPOSE. Measured: the model reached for this form and got the
    markers wrong 3 times in a row, never adapting despite the error naming the
    exact syntax. So accept any run of <<< / === / >>> with an optional OLD/NEW
    label, rather than requiring the literal 7-character markers.
    Returns (old, new), or (None, reason)."""
    import re as _re
    start = _re.search(r"^<{3,}\s*(OLD)?[ \t]*$", raw, _re.M)
    mid = _re.search(r"^={3,}[ \t]*$", raw, _re.M)
    if not start:
        return None, "stdin had no `<<<<<<< OLD` marker"
    if not mid:
        return None, "stdin had `<<<<<<< OLD` but no `=======` separator"
    body = raw[start.end():]
    mid2 = _re.search(r"^={3,}[ \t]*$", body, _re.M)
    if not mid2:
        return None, "stdin had `<<<<<<< OLD` but no `=======` separator"
    old = body[:mid2.start()]
    rest = body[mid2.end():]
    end = _re.search(r"^>{3,}\s*(NEW)?[ \t]*$", rest, _re.M)
    new = rest[:end.start()] if end else rest
    return old.strip("\n"), new.strip("\n")


def main():
    p = argparse.ArgumentParser(prog="str_replace_editor", add_help=True)
    p.add_argument("command", choices=["view", "create", "str_replace", "insert", "undo_edit"])
    p.add_argument("path")
    p.add_argument("--file_text", default=None)
    p.add_argument("--old_str", default=None)
    p.add_argument("--new_str", default=None)
    p.add_argument("--insert_line", type=int, default=None)
    p.add_argument("--view_range", nargs=2, type=int, default=None)
    a = p.parse_args()

    # DO NOT bare-read stdin. Inside the agent's persistent shell, stdin is the
    # long-lived pipe the harness writes commands to; it is not a tty and never
    # reaches EOF, so sys.stdin.read() blocks forever, the command hits its
    # timeout, and SessionManager marks the whole session dead -- losing the
    # episode. Measured: `str_replace_editor view /testbed` hung for 60 s and
    # killed the session, while the same command under `podman exec` was fine
    # because that stdin closed immediately.
    # A heredoc gives bash a temp FILE (always select-ready), so a short select
    # separates "piped input" from "inherited idle pipe" without ever blocking.
    stdin_raw = ""
    needs_stdin = (
        (a.command == "str_replace" and a.old_str is None)
        or (a.command == "create" and a.file_text is None)
        or (a.command == "insert" and a.new_str is None)
    )
    if needs_stdin and not sys.stdin.isatty():
        try:
            import select
            if select.select([sys.stdin], [], [], 0.5)[0]:
                stdin_raw = sys.stdin.read()
        except Exception:
            stdin_raw = ""

    if a.command == "view":
        return cmd_view(a.path, a.view_range)
    if a.command == "create":
        text = a.file_text if a.file_text is not None else stdin_raw
        return cmd_create(a.path, text)
    if a.command == "str_replace":
        old, new = a.old_str, a.new_str
        reason = None
        if old is None:
            old, parsed = parse_stdin_block(stdin_raw)
            if old is None:
                reason = parsed
            else:
                new = parsed
        if old is None:
            got = stdin_raw.strip().split("\n")[:3]
            print("ERROR: %s.\nYou must say BOTH what to replace and what to put "
                  "there. Either:\n"
                  "  str_replace_editor str_replace FILE --old_str 'a' --new_str 'b'\n"
                  "or, for multi-line:\n"
                  "  str_replace_editor str_replace FILE <<'EOF'\n"
                  "  <<<<<<< OLD\n  the exact existing lines\n  =======\n"
                  "  the replacement lines\n  >>>>>>> NEW\n  EOF\n"
                  % (reason or "no old/new given"))
            if got:
                print("(stdin began: %s)" % " / ".join(g[:60] for g in got))
            return 1
        return cmd_str_replace(a.path, old, new if new is not None else "")
    if a.command == "insert":
        if a.insert_line is None:
            print("ERROR: --insert_line required"); return 1
        new = a.new_str if a.new_str is not None else stdin_raw.rstrip("\n")
        return cmd_insert(a.path, a.insert_line, new)
    if a.command == "undo_edit":
        return cmd_undo(a.path)
    return 1


if __name__ == "__main__":
    sys.exit(main())
'''

FILEMAP = r'''#!/usr/bin/env python3
"""filemap - print a file, eliding long function/method bodies.

Upstream (SWE-agent tools/filemap) uses tree_sitter_languages and is Python-only.
tree_sitter is not installed in the SWE-bench Pro images and the benchmark is 4
languages (go 280, python 266, js 165, ts 20 of 731), so this uses `ast` for
Python and a brace/indent heuristic elsewhere. Same contract: same line numbers
as the real file, long bodies replaced by an elision marker.
"""
from __future__ import print_function
import ast, os, sys

MIN_ELIDE = 5


def py_ranges(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if not body:
                continue
            start = body[0].lineno - 1
            end = max(getattr(n, "end_lineno", n.lineno) for n in body) - 1
            if end - start >= MIN_ELIDE:
                out.append((start, end))
    return out


def brace_ranges(lines):
    """Heuristic for go/js/ts: elide the interior of long brace blocks that look
    like function bodies."""
    out = []
    stack = []
    kw = ("func ", "function ", "def ", "=> {", "class ")
    for i, line in enumerate(lines):
        opens = line.count("{") - line.count("}")
        if opens > 0 and any(k in line for k in kw):
            stack.append(i)
            continue
        if opens > 0 and stack:
            stack.append(-1)
        elif opens < 0 and stack:
            s = stack.pop()
            if s >= 0 and i - s >= MIN_ELIDE:
                out.append((s + 1, i - 1))
    return out


def main():
    if len(sys.argv) != 2:
        print("usage: filemap <file_path>"); return 1
    path = sys.argv[1]
    if not os.path.isfile(path):
        print("ERROR: no such file: %s" % path); return 1
    with open(path, "r", errors="replace") as f:
        src = f.read()
    lines = src.split("\n")
    ranges = py_ranges(src) if path.endswith(".py") else None
    if ranges is None:
        ranges = brace_ranges(lines)
    elide = set()
    for s, e in ranges:
        for j in range(s, e + 1):
            elide.add(j)
    msgs = dict((s, "... eliding lines %d-%d ..." % (s + 1, e + 1)) for s, e in ranges)
    for i, line in enumerate(lines):
        if i in msgs:
            print("%6d %s" % (i + 1, msgs[i]))
        elif i not in elide:
            print("%6d %s" % (i + 1, line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

TOOL_BIN = "/usr/local/bin"


async def install(mgr, sid: str) -> bool:
    """Write both tools into the session container and make them executable."""
    import base64

    ok = True
    for name, src in (("str_replace_editor", STR_REPLACE_EDITOR), ("filemap", FILEMAP)):
        b64 = base64.b64encode(src.encode()).decode()
        # base64 through the existing shell channel: the sources contain quotes,
        # heredoc markers and backslashes that would not survive interpolation.
        cmd = (f"printf %s {b64} | base64 -d > {TOOL_BIN}/{name} && "
               f"chmod +x {TOOL_BIN}/{name} && echo __TOOL_OK__")
        r = await mgr.exec(sid, cmd, timeout_s=120)
        if "__TOOL_OK__" not in r.stdout:
            ok = False
    return ok
