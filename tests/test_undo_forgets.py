"""Forget takes a file's older texts out of the undo list too, under every name that the file had: in memory, and in the bytes of the state folder."""
from __future__ import annotations

import base64
import json
import re
import zlib

import pytest

from kvlink.studio import second_try
from kvlink.studio.kernel import StudioKernel
from test_agent_writes import edit, go, k, line, sh  # noqa: F401

WORD = "candlestick"
OLD = f"She did it, with the {WORD}.\n" * 9


def write(k, name, text):
    p = k.workspace_root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def on_disk(k) -> list[str]:
    """Files of the state folder with the word in them: as it is, packed (the undo list packs each text), or in base64 (the record of a second try)."""
    found = []
    for p in k.state_dir.rglob("*"):
        if not p.is_file():
            continue
        data = p.read_bytes()
        plain = [data, *(base64.b64decode(b + b"=" * (-len(b) % 4)) for b in re.findall(rb"[A-Za-z0-9+/]{40,}={0,2}", data) if len(b.rstrip(b"=")) % 4 != 1)]
        for at in (m.start() for m in re.finditer(rb"\x78[\x01\x5e\x9c\xda]", data)):
            try:
                plain.append(zlib.decompressobj().decompress(data[at:]))
            except zlib.error:
                pass
        if any(WORD.encode() in x for x in plain):
            found.append(p.name)
    return found


def in_memory(k) -> bool:
    return WORD in repr(k.undo_stack) or WORD in repr(k.agent_runs._back)


def forget(k, name):
    said = []
    emit = k.emit
    k.emit = lambda what, data=None, **kw: (said.append(data["text"]) if what == "notice" else None, emit(what, data, **kw))[1]
    k.mount_file(name)
    res = k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == name))
    k.emit = emit
    assert res["ok"], res
    return said


def again(k) -> StudioKernel:
    k.close()
    return StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("how", ["person", "agent", "moved by a command", "moved by the person", "undone"])
def test_the_old_words_are_gone(k, how, restart):
    write(k, "plan.md", OLD)
    name = "plan.md"
    k.list_files(actor="human")
    if how == "person":
        k.write_file("plan.md", "Nobody knows yet who did it, and how it was done in the end.\n", actor="human")
        k.write_file("app.py", "x = 2\n", actor="human")
    else:
        go(k, edit("app.py", "x = 1", "x = 2"), *([sh("mv plan.md story.md")] if how == "moved by a command" else []),
           sh(f"sed -i 's/with the .*/alone/; s/x = 2/x = 3/' {'story.md' if how == 'moved by a command' else 'plan.md'} app.py"))
        name = "story.md" if how == "moved by a command" else name
    if how == "moved by the person":
        (k.workspace_root / "plan.md").rename(k.workspace_root / "end.md")
        k.list_files(actor="human")
        name = "end.md"
    if how == "undone":
        k.agent_runs.undo(line(k)["call"].split("run=")[1])
        k.write_file("plan.md", "Nobody knows.\n", actor="human")
    if restart:
        k = again(k)
    try:
        assert in_memory(k) and on_disk(k)
        said = forget(k, name)
        assert not in_memory(k) and on_disk(k) == [] and "the text is forgotten" in said[0]
        now = (k.workspace_root / name).read_text()
        if n := line(k):
            res = k.agent_runs.undo(n["call"].split("run=")[1]) if "undo" in n["call"] else k.agent_runs.again(n["call"].split("run=")[1])
            assert res["ok"]
        while k.undo_event()["ok"] or k._next_undo(None)[0]:
            pass
        assert (k.workspace_root / name).read_text() == now  # Undo does not bring it back, and does not touch it
        assert how == "undone" or (k.workspace_root / "app.py").read_text() == "x = 1\n"  # the other files of these steps do come back
        assert on_disk(k) == [] and not in_memory(k)
    finally:
        k.close()


def test_the_step_says_why(k):
    write(k, "plan.md", OLD)
    k.write_file("plan.md", "nobody\n", actor="human")
    forget(k, "plan.md")
    while (res := k.undo_event())["ok"]:  # what was loaded and taken out since
        pass
    assert "cannot be taken back: a file in it was forgotten" in res["error"]


def test_what_a_command_made_of_a_forgotten_file_stays(k):
    write(k, "plan.md", OLD)
    go(k, sh("gzip -c plan.md > plan.gz && sed -i s/did/didnt/ plan.md && rm old.py"))
    forget(k, "plan.md")
    go(k)
    res = k.agent_runs.undo(line(k)["call"].split("run=")[1])
    assert res["ok"] and "plan.md" in res["stays"] and (k.workspace_root / "old.py").exists()


def test_the_record_of_a_second_try(k):
    write(k, "plan.md", OLD)
    note = second_try.Note.begin(k)
    note.add({"plan.md": OLD.encode(), "app.py": b"x = 7\n"}, {"plan.md": ["a"], "app.py": ["b"]}, thread=k.active_thread_id)
    note.close(keep=True)
    assert len(on_disk(k)) == 1
    forget(k, "plan.md")
    assert on_disk(k) == []
    assert json.loads(second_try.Note.path(k).read_text())["first"].keys() == {"app.py"}


def test_a_damaged_record_of_a_second_try_stays_and_is_said(k):
    write(k, "plan.md", OLD)
    second_try.Note.path(k).write_bytes(b"half a record of another file")
    k.mount_file("plan.md")
    res = k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "plan.md"))
    assert not res["ok"] and "Delete the record" in res["error"] and second_try.Note.path(k).read_bytes().startswith(b"half")
    assert second_try.notice(k)["button"] == "Delete the record"


def test_a_list_that_cannot_be_cleaned_is_said(k, monkeypatch):
    write(k, "plan.md", OLD)
    k.write_file("plan.md", "nobody\n", actor="human")
    k.mount_file("plan.md")
    monkeypatch.setattr(type(k.undo_kept), "_fit", lambda self: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    res = k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "plan.md"))
    assert not res["ok"] and "the undo list in the state folder" in res["error"]


@pytest.mark.parametrize("restart", [False, True])
def test_hidden_under_a_new_name(k, restart):
    """The rule follows a rename, so the text from before it is hidden too, and leaves the disk."""
    write(k, "plan.md", OLD)
    k.list_files(actor="human")
    go(k, sh("sed -i 's/with the .*/alone/' plan.md"))
    (k.workspace_root / "plan.md").rename(k.workspace_root / "end.md")
    if not restart:
        k.list_files(actor="human")
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["end.md"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    if restart:
        k = again(k)
    k.list_files(actor="human")
    try:
        assert on_disk(k) == []
    finally:
        k.close()
