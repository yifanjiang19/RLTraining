"""Tests for the ported SWE-agent tools (str_replace_editor, filemap).

These run the scripts as SUBPROCESSES, the way the agent invokes them, rather
than importing functions. The scripts must work under the interpreters actually
present in the benchmark images -- measured python 3.8.10 (webclients/js),
3.9.2 (tutanota/ts), 3.9.23 (ansible/py), 3.11.2 (flipt/go) -- so anything that
only works on the dev env's 3.12 is a bug the tests should catch here.

The two properties worth protecting are the ones that make the tool safer than
`sed -i`: a non-unique `old_str` must REFUSE rather than silently edit the first
match, and `undo_edit` must restore exactly.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rltool.eval.agent_tools import FILEMAP, STR_REPLACE_EDITOR  # noqa: E402


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    d = tmp_path_factory.mktemp("tools")
    paths = {}
    for name, src in (("str_replace_editor", STR_REPLACE_EDITOR), ("filemap", FILEMAP)):
        p = d / name
        p.write_text(src)
        p.chmod(0o755)
        paths[name] = str(p)
    return paths


def run(tool, args, stdin=""):
    p = subprocess.run([sys.executable, tool] + args, input=stdin,
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


@pytest.fixture
def pyfile(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("def a():\n    x = 1\n    return x\n\ndef b():\n"
                 + "\n".join("    s%d = %d" % (i, i) for i in range(8))
                 + "\n    return 0\n")
    return str(f)


def test_view_is_line_numbered(tools, pyfile):
    rc, out = run(tools["str_replace_editor"], ["view", pyfile])
     # numbering must match real file lines, or every later edit targets the wrong line
    assert rc == 0
    assert "1\tdef a():" in out
    assert "2\t    x = 1" in out


def test_view_range(tools, pyfile):
    rc, out = run(tools["str_replace_editor"], ["view", pyfile, "--view_range", "1", "2"])
    assert rc == 0 and "def a():" in out and "return x" not in out


def test_str_replace_unique_edits_and_echoes_snippet(tools, pyfile):
    rc, out = run(tools["str_replace_editor"],
                  ["str_replace", pyfile, "--old_str", "x = 1", "--new_str", "x = 42"])
    assert rc == 0 and "Edited" in out
    assert "x = 42" in open(pyfile).read()


def test_str_replace_refuses_ambiguous(tools, pyfile):
    """The property sed -i does not have: refuse rather than edit the first match."""
    before = open(pyfile).read()
    rc, out = run(tools["str_replace_editor"],
                  ["str_replace", pyfile, "--old_str", "return", "--new_str", "yield"])
    assert rc == 1
    assert "appears 2 times" in out
    assert open(pyfile).read() == before, "file must be untouched on ambiguous match"


def test_str_replace_missing_is_error(tools, pyfile):
    before = open(pyfile).read()
    rc, out = run(tools["str_replace_editor"],
                  ["str_replace", pyfile, "--old_str", "nope", "--new_str", "y"])
    assert rc == 1 and "not found" in out
    assert open(pyfile).read() == before


def test_heredoc_conflict_marker_form(tools, pyfile):
    """Multi-line edits arrive on stdin; this is the path that avoids shell quoting."""
    rc, out = run(tools["str_replace_editor"], ["str_replace", pyfile],
                  stdin="<<<<<<< OLD\n    x = 1\n    return x\n=======\n"
                        "    x = 7\n    return x + 1\n>>>>>>> NEW\n")
    assert rc == 0, out
    body = open(pyfile).read()
    assert "x = 7" in body and "return x + 1" in body


def test_markers_are_lenient(tools, pyfile):
    """Measured: the model got the 7-char markers wrong 3 times running and never
    adapted, so short markers and missing OLD/NEW labels must still work."""
    rc, out = run(tools["str_replace_editor"], ["str_replace", pyfile],
                  stdin="<<<\n    x = 1\n===\n    x = 5\n>>>\n")
    assert rc == 0, out
    assert "x = 5" in open(pyfile).read()


def test_missing_markers_gives_specific_reason(tools, pyfile):
    """A generic usage dump taught the model nothing; the error must name the
    actual defect and must not touch the file."""
    before = open(pyfile).read()
    rc, out = run(tools["str_replace_editor"], ["str_replace", pyfile],
                  stdin="    some replacement text\n")
    assert rc == 1
    assert "no `<<<<<<< OLD` marker" in out
    assert open(pyfile).read() == before
    rc, out = run(tools["str_replace_editor"], ["str_replace", pyfile],
                  stdin="<<<<<<< OLD\n    x = 1\n")
    assert rc == 1 and "no `=======` separator" in out


def test_undo_restores_exactly(tools, pyfile):
    before = open(pyfile).read()
    run(tools["str_replace_editor"],
        ["str_replace", pyfile, "--old_str", "x = 1", "--new_str", "x = 42"])
    rc, _ = run(tools["str_replace_editor"], ["undo_edit", pyfile])
    assert rc == 0
    assert open(pyfile).read() == before


def test_create_then_undo_removes_file(tools, tmp_path):
    g = str(tmp_path / "new.py")
    rc, _ = run(tools["str_replace_editor"], ["create", g, "--file_text", "print(1)\n"])
    assert rc == 0 and os.path.exists(g)
    rc, out = run(tools["str_replace_editor"], ["create", g, "--file_text", "x"])
    assert rc == 1 and "already exists" in out
    run(tools["str_replace_editor"], ["undo_edit", g])
    assert not os.path.exists(g)


def test_insert_after_given_line(tools, pyfile):
    rc, _ = run(tools["str_replace_editor"],
                ["insert", pyfile, "--insert_line", "1", "--new_str", "# hdr"])
    assert rc == 0
    assert open(pyfile).read().split("\n")[1] == "# hdr"


def test_no_block_when_stdin_is_an_idle_open_pipe(tools, pyfile):
    """Regression: the tool must never block reading an inherited stdin pipe.

    Inside the agent's session the shell's stdin is the harness's long-lived
    command pipe. It is not a tty and never reaches EOF, so a bare
    sys.stdin.read() hangs until the command timeout and SessionManager then
    marks the session dead, losing the whole episode. Measured before the fix:
    `str_replace_editor view /testbed` hung 60 s and killed the session.

    Here stdin is a pipe we deliberately hold OPEN and never write to.
    """
    proc = subprocess.Popen(
        [sys.executable, tools["str_replace_editor"], "view", pyfile],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    try:
        out, _ = proc.communicate(timeout=20)   # generous; correct impl is instant
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("str_replace_editor blocked on an idle stdin pipe")
    assert proc.returncode == 0
    assert "def a():" in out


def test_str_replace_without_input_errors_fast(tools, pyfile):
    """Same hazard on the path that genuinely wants stdin: must fail, not hang."""
    proc = subprocess.Popen(
        [sys.executable, tools["str_replace_editor"], "str_replace", pyfile],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    try:
        out, _ = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("str_replace blocked instead of reporting missing input")
    assert proc.returncode == 1 and "ERROR" in out


def test_filemap_elides_long_python_bodies(tools, pyfile):
    rc, out = run(tools["filemap"], [pyfile])
    assert rc == 0
    assert "eliding lines" in out
    assert "def b():" in out          # signature kept
    assert "s5 = 5" not in out        # long body dropped
    assert "def a():" in out and "x = 1" in out   # short body kept


def test_filemap_handles_braces_for_go(tools, tmp_path):
    f = tmp_path / "m.go"
    f.write_text("package main\n\nfunc big() {\n"
                 + "\n".join("\tv%d := %d" % (i, i) for i in range(8))
                 + "\n}\n\nfunc small() {\n\treturn\n}\n")
    rc, out = run(tools["filemap"], [str(f)])
    assert rc == 0
    assert "eliding lines" in out
    assert "func small()" in out and "v5 := 5" not in out


def test_filemap_survives_unparsable_python(tools, tmp_path):
    """A syntactically broken file is exactly when the agent needs to read it."""
    f = tmp_path / "broken.py"
    f.write_text("def a(:\n  ???\n")
    rc, out = run(tools["filemap"], [str(f)])
    assert rc == 0 and "def a(:" in out
