"""`kvdeck chat`: the notes that the model writes for later are kept, and the person reads a plain line in place of raw code."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import cli
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio.working_memory import NotesApart, noted_text

from test_broken_off import CUT, DONE, END, Server, piece, server, terminal  # noqa: F401

NOTE = '<kv_commit>{"upsert": [{"key": "port", "value": "8080"}, "tests live in tests/"], "resolve": []}</kv_commit>'
LINE = "Noted for later in this conversation:\n- port: 8080\n- tests live in tests/"


def shown(text: str, size: int) -> tuple[str, Any]:
    apart = NotesApart()
    return "".join(apart.feed(text[i : i + size]) for i in range(0, len(text), size)) + apart.flush(), apart.last


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_only_a_note_that_can_be_read_is_taken_out(size: int) -> None:
    text, note = shown(f"It is 8080.\n{NOTE} Done.", size)
    assert text == "It is 8080.\n Done." and noted_text(note) == LINE
    fenced = NOTE.replace("{", "```json\n{", 1).replace("}</", "}\n```</")
    assert shown(fenced, size)[0] == "" and shown(NOTE.upper(), size)[0] == ""
    for whole in ("a <kv", "a < b, <b>x</b>", "Write <kv_commit> at the end.", "<kv_commit>{not json}</kv_commit>", '<kv_commit>{"upsert": [', "<kv_commit>", ""):
        assert shown(whole, size) == (whole, None)


def test_a_sentence_about_the_tag_is_not_held_back() -> None:
    apart = NotesApart()
    assert apart.feed("The tag <kv_commit> ends") == "The tag <kv_commit> ends"


def test_nothing_to_say_about_an_empty_note() -> None:
    assert noted_text({"keep_facts": ["a\n b"]}) == "Noted for later in this conversation: a b"
    assert noted_text({"upsert": [], "resolve": ["f1"]}) == noted_text({"upsert": "x"}) == noted_text({}) == ""


@pytest.mark.parametrize("window", [False, True])
def test_the_person_reads_a_line_and_the_model_keeps_the_note(terminal: Any, server: Server, window: bool) -> None:  # noqa: F811
    server.replies, out = [piece(content="It is 8080.\n" + NOTE[:20]) + piece(content=NOTE[20:]) + END + DONE], io.StringIO()
    if window:
        KVDeckTUI(terminal, stdin=io.StringIO(""), stdout=out, ansi=False).run_turn("Which port?")
    else:
        cli.run_one_shot(terminal, "Which port?", stdout=out, stderr=out)
    said = out.getvalue()
    assert "It is 8080." in said and "kv_commit" not in said and "upsert" not in said and said.count(LINE) == 1
    assert "port: 8080" in terminal.compactor.render_w0_markdown()


def test_a_program_that_asks_gets_both(terminal: Any, server: Server) -> None:  # noqa: F811
    server.replies, out = [piece(content="Yes. " + NOTE) + END + DONE], io.StringIO()
    cli.run_one_shot(terminal, "Hi", mode="json", stdout=out, stderr=out)
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert "".join(e["delta"] for e in events if e["type"] == "content") == "Yes. "
    assert [e["text"] for e in events if e["type"] == "w0_commit"] == [LINE]


def test_an_answer_that_breaks_off_says_nothing_about_a_note(terminal: Any, server: Server) -> None:  # noqa: F811
    server.replies, out = [piece(content="Half. " + NOTE) + CUT], io.StringIO()
    cli.run_one_shot(terminal, "Hi", stdout=out, stderr=out)
    assert "Noted" not in out.getvalue() and "Half." in out.getvalue()


def test_started_as_a_module_it_ends_with_the_code_of_the_program(tmp_path: Any) -> None:
    ran = subprocess.run([sys.executable, "-m", "kvlink.os_core", "--backend", "http://127.0.0.1:9", "--offline", "-p", "@gone.py Why?"],
                         cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(Path(__file__).parents[1])}, input="", capture_output=True, text=True, timeout=60)
    assert ran.returncode == 2 and ran.stderr.strip().splitlines()[-1] == "Workspace file not found: gone.py"
