"""One press of Undo after an agent's run takes back one edit, not the loading of a file that the agent did on its way."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from kvlink.studio import by_hand, undo_marks
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel


def call(name, **a):
    return "<tool_call>" + json.dumps({"name": name, "arguments": a}) + "</tool_call>"


class Says(OpenAIFallbackAdapter):
    def __init__(self, *answers):
        super().__init__(base_url="http://127.0.0.1:9")
        self.answers = list(answers)

    def health(self, *a, **k):
        return {"live": True, "reachable": True, "ok": True, "model_id": "m"}

    def stream_completion(self, *a, **k):
        yield {"type": "content", "delta": self.answers.pop(0) if self.answers else "done"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for n in "abc":
        (ws / "src" / f"{n}.py").write_text(f"{n.upper()} = 1\n")
    k = StudioKernel(ws, adapter=Says(), state_dir=tmp_path / "state")
    yield k
    k.close()


def run(k, *answers):
    k.adapter.answers = [*answers, "done"]
    return list(k.run_coding_agent_turn(message="Change it", auto_approve_writes=True, auto_approve_commands=True))


def text(k, n):
    return (k.workspace_root / "src" / f"{n}.py").read_text()


def test_two_edits_take_two_presses(kernel):
    run(kernel, call("read_file", path="src/a.py"), call("read_file", path="src/b.py"),
        call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"), call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    assert text(kernel, "a") == "A = 2\n" and text(kernel, "b") == "B = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "b") == "B = 1\n" and text(kernel, "a") == "A = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n"


def test_what_the_person_loaded_is_still_a_step_of_its_own(kernel):
    kernel.mount_file("src/c.py")
    run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    kernel.mount_file("src/b.py")
    loaded = lambda: {b.get("file") for b in kernel.active_bricks}  # noqa: E731
    assert "b.py" in kernel.undo_event()["label"] and "src/b.py" not in loaded() and text(kernel, "a") == "A = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n" and "src/c.py" in loaded()
    res = kernel.undo_event()
    assert res["ok"] and "src/c.py" not in loaded()
    assert not kernel.undo_event()["ok"]


def test_a_text_that_came_later_stays_and_is_named(kernel):
    run(kernel, call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    (kernel.workspace_root / "src/a.py").write_text("MINE\n")
    said = [kernel.undo_event() for _ in range(3)]
    assert text(kernel, "a") == "MINE\n"
    assert any(r.get("code") == "CHANGED_SINCE" and "a.py" in r["error"] for r in said)


@pytest.mark.parametrize("whole_run", [False, True])
def test_a_command_does_not_claim_what_undo_wrote_meanwhile(kernel, tmp_path, whole_run):
    """Two conversations: one runs a long command, and in that time the person takes back what the other one changed."""
    run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    first = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote"))
    began, go = tmp_path / "began", tmp_path / "go"
    other = threading.Thread(target=run, args=(kernel, call("run_command", command=f"touch {began}; until [ -e {go} ]; do sleep 0.05; done; echo x > made.txt; echo 'C = 3' > src/c.py")))
    other.start()
    try:
        until = time.monotonic() + 30
        while not began.exists() and time.monotonic() < until:
            time.sleep(0.02)
        assert (kernel.agent_runs.undo(first["run"]) if whole_run else kernel.undo_event(first["id"]))["ok"] and text(kernel, "a") == "A = 1\n"
    finally:
        go.touch()
        other.join(60)
    step = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote") and not e["reverted"])
    assert step["run"] != first["run"] and sorted(f["path"] for f in step["revert"]["files"]) == ["made.txt", "src/c.py"]
    assert kernel.undo_event(step["id"])["ok"] and text(kernel, "a") == "A = 1\n" and text(kernel, "c") == "C = 1\n" and not (kernel.workspace_root / "made.txt").exists()


def meanwhile(kernel, tmp_path, does, then):
    """The agent runs a command. When it has begun the person `does` something, and after that the command goes on with `then`. The step of the command."""
    began, go = tmp_path / "began", tmp_path / "go"
    other = threading.Thread(target=run, args=(kernel, call("run_command", command=f"touch {began}; until [ -e {go} ]; do sleep 0.05; done; {then}")))
    other.start()
    try:
        until = time.monotonic() + 30
        while not began.exists() and time.monotonic() < until:
            time.sleep(0.02)
        does()
    finally:
        go.touch()
        other.join(60)
    return next(e for e in reversed(kernel.undo_stack) if e["revert"].get("command") and not e["reverted"])


@pytest.mark.parametrize("what", ["Undo", "save"])
@pytest.mark.parametrize("then", ["mv src lib", "rm src/a.py", "echo more >> src/a.py", "gzip src/a.py", "tar cf all.tar src && rm -r src", "chmod +x src/a.py"])
def test_what_kvdeck_wrote_meanwhile_comes_back_after_the_command_changed_it(kernel, tmp_path, what, then):
    """The command goes on and moves, changes or deletes the file that the person has just saved or taken back. Undo of the command brings that text back."""
    run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    first = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote"))
    now = "A = 1\n" if what == "Undo" else "MINE\n"
    step = meanwhile(kernel, tmp_path, lambda: kernel.undo_event(first["id"]) if what == "Undo" else kernel.write_file("src/a.py", now), then)
    assert "src/a.py" in kernel.agent_runs._changes(step["run"])[0]  # so the person sees it in the list of changes too
    assert kernel.undo_event(step["id"])["ok"] and [text(kernel, n) for n in "abc"] == [now, "B = 1\n", "C = 1\n"]
    root = kernel.workspace_root
    assert not (root / "src/a.py").stat().st_mode & 0o100 and {p.name for p in root.rglob("*") if p.is_file() and ".kv" not in str(p)} == {"a.py", "b.py", "c.py"}


def test_a_command_does_not_claim_rights_that_undo_has_set_meanwhile(kernel, tmp_path):
    run(kernel, call("run_command", command="chmod +x src/b.py"))
    first = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote"))
    step = meanwhile(kernel, tmp_path, lambda: kernel.undo_event(first["id"]), "echo x > made.txt")
    assert [f["path"] for f in step["revert"]["files"]] == ["made.txt"]


def test_what_the_command_of_another_agent_changed_after_a_save_is_not_claimed(kernel, tmp_path):
    def both():
        kernel.write_file("src/a.py", "MINE\n")
        run_beside(kernel, "echo more >> src/a.py")

    def run_beside(k, command):
        from kvlink.studio.coding_tools import CodingToolbox

        box = CodingToolbox(k, auto_approve_writes=True, auto_approve_commands=True)
        box.run = k.agent_runs.begin("another")
        with k.steps_of_an_agent(box.run):
            box.execute("run_command", {"command": command})
        k.agent_runs.end(box.run)

    step = meanwhile(kernel, tmp_path, both, "echo x > made.txt")
    assert [f["path"] for f in step["revert"]["files"]] == ["made.txt"] and text(kernel, "a") == "MINE\nmore\n"


def test_an_undo_that_fails_half_way_leaves_the_command_its_change(kernel, tmp_path, monkeypatch):
    run(kernel, call("run_command", command="echo 'A = 2' > src/a.py; echo 'B = 2' > src/b.py"))
    first, real, tries = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote")), kernel._put_file, []

    def full(*a, **kw):
        tries.append(a)
        if len(tries) == 2:
            raise OSError(28, "No space left on device")
        return real(*a, **kw)

    def does():
        monkeypatch.setattr(kernel, "_put_file", full)
        assert not kernel.undo_event(first["id"])["ok"]
        monkeypatch.setattr(kernel, "_put_file", real)

    step = meanwhile(kernel, tmp_path, does, "echo 'A = 3' > src/a.py")
    assert kernel.undo_event(step["id"])["ok"] and text(kernel, "a") == "A = 2\n"


@pytest.mark.parametrize("what", ["Undo", "save", "Undo of a new file"])
def test_the_model_does_not_hear_that_its_command_changed_what_the_person_did(kernel, tmp_path, monkeypatch, what):
    """It hears before its next request that somebody else did. Until then it took that for its own work, and could write over it."""
    asked, stream = [], kernel.adapter.stream_completion
    monkeypatch.setattr(kernel.adapter, "stream_completion", lambda *a, **kw: (asked.append(repr((a, kw))), stream(*a, **kw))[1])
    if what == "Undo of a new file":
        run(kernel, call("write_file", path="src/new.py", content="N = 1\n"))
    else:
        run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    first, name = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote")), "src/new.py" if what == "Undo of a new file" else "src/a.py"
    began, go, events = tmp_path / "began", tmp_path / "go", []
    reads = call("read_file", path=name)
    command = call("run_command", command=f"touch {began}; until [ -e {go} ]; do sleep 0.05; done; echo 'C = 3' > src/c.py")
    other = threading.Thread(target=lambda: events.extend(run(kernel, reads, command)))
    other.start()
    try:
        until = time.monotonic() + 30
        while not began.exists() and time.monotonic() < until:
            time.sleep(0.02)
        assert kernel.write_file(name, "MINE\n")["ok"] if what == "save" else kernel.undo_event(first["id"])["ok"]
    finally:
        go.touch()
        other.join(60)
    done = [p for n, p in events if n == "tool_result" and p.get("tool") == "run_command"][-1]
    assert (done.get("result") or done)["mutated_paths"] == ["src/c.py"] and f"[file_changed {name}" not in str(done)
    said = asked[-1][asked[-1].index("run_command") :]
    assert "not by you" in said and name in said[: said.index("not by you") + 1][-200:]


@pytest.mark.parametrize("what", ["file", "folder"])
@pytest.mark.parametrize("then", ["true", "echo more >> $F", "rm $F", "mv $F moved.py", "echo 'A = 9' > src/a.py", "chmod +x $F", "rm -r lib; mkdir lib"])
def test_the_person_renames_by_hand_while_a_command_runs(kernel, tmp_path, what, then):
    """Undo of the command, then Undo of the rename: everything is as before, whatever the command did to the file before or after."""
    root = kernel.workspace_root
    os.symlink("a.py", root / "src/link")
    (root / "src/void").mkdir()
    old, new = ("src/a.py", "lib/x.py") if what == "file" else ("src", "lib")
    now = new if what == "file" else "lib/a.py"
    before = {n: text(kernel, n) for n in "abc"}
    began = len(kernel.undo_stack)
    move = {}
    meanwhile(kernel, tmp_path, lambda: move.update(by_hand.rename(kernel, old, new)), f"{then.replace('$F', now)}; echo x > made.txt")
    steps = [e for e in kernel.undo_stack[began:] if e["revert"].get("command") or e["kind"] == "file_move"]
    assert [e["kind"] for e in steps] == ["file_move", "multi_file_commit"]
    claims = {f["path"] for f in steps[1]["revert"]["files"]}
    assert claims == {"made.txt", *{"true": [], "echo 'A = 9' > src/a.py": ["src/a.py"] if what == "file" else [], "mv $F moved.py": [now, "moved.py"]}.get(
        then, [now] if what == "file" or "-r" not in then else ["lib/a.py", "lib/b.py", "lib/c.py"])}
    assert kernel.undo_event(steps[1]["id"])["ok"]
    res = kernel.undo_event(move["undo"])
    assert res["ok"], res
    assert {n: text(kernel, n) for n in "abc"} == before and not (root / "lib").exists() and not (root / "made.txt").exists() and not (root / "src/a.py").stat().st_mode & 0o100
    if what == "folder" and "-r" in then:  # a link that a command deletes is not brought back, but named
        assert "lib/link" in steps[1]["left"]
    else:
        assert os.readlink(root / "src/link") == "a.py"


def test_what_a_command_did_before_the_person_renamed_the_file_is_its_own(kernel, tmp_path):
    began, go = tmp_path / "began", tmp_path / "go"
    other = threading.Thread(target=run, args=(kernel, call("run_command", command=f"echo 'A = 5' > src/a.py; touch {began}; until [ -e {go} ]; do sleep 0.05; done")))
    other.start()
    try:
        while not began.exists():
            time.sleep(0.02)
        by_hand.rename(kernel, "src/a.py", "src/z.py")
        by_hand.rename(kernel, "src/z.py", "y.py")
    finally:
        go.touch()
        other.join(60)
    step = kernel.undo_stack[-1]
    assert [f["path"] for f in step["revert"]["files"]] == ["y.py"] and [kernel.undo_event()["ok"] for _ in range(3)] == [True] * 3 and text(kernel, "a") == "A = 1\n"


@pytest.mark.parametrize("then", ["true", "echo new > src/a.py"])
def test_the_person_deletes_and_makes_files_while_a_command_runs(kernel, tmp_path, then):
    root = kernel.workspace_root
    done = []
    step = meanwhile(kernel, tmp_path, lambda: done.extend([by_hand.delete(kernel, "src/a.py"), by_hand.make(kernel, "mine.py"), by_hand.make(kernel, "folder", folder=True)]), f"{then}; echo x > made.txt")
    assert {f["path"] for f in step["revert"]["files"]} == {"made.txt", *(["src/a.py"] if then != "true" else [])}
    assert kernel.undo_event(step["id"])["ok"] and not (root / "src/a.py").exists() and (root / "mine.py").exists()
    assert all(kernel.undo_event(d["undo"])["ok"] for d in done) and text(kernel, "a") == "A = 1\n" and not (root / "mine.py").exists() and not (root / "folder").exists()


@pytest.mark.parametrize("folder", [False, True])
def test_the_list_of_changes_knows_the_new_name(kernel, folder):
    """Before and after, keep, Undo of this file, and Undo of the whole run, all under the name that the person gave the file since."""
    run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"), call("write_file", path="src/new.py", content="N = 1\n"))
    by_hand.rename(kernel, *(("src", "lib") if folder else ("src/a.py", "lib/a.py")))
    rows = {r["path"]: r for r in kernel.agent_runs.waiting()["files"]}
    new = "lib/new.py" if folder else "src/new.py"
    assert set(rows) == {"lib/a.py", new} and not any(r["held"] for r in rows.values()) and kernel.agent_runs.before_and_now("lib/a.py") == ("A = 1\n", "A = 2\n")
    assert kernel.agent_runs.undo_files(["lib/a.py"])["ok"] and (kernel.workspace_root / "lib/a.py").read_text() == "A = 1\n"
    assert kernel.agent_runs.undo_files([new])["ok"] and not (kernel.workspace_root / new).exists() and kernel.agent_runs.waiting()["files"] == []
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n" and not (kernel.workspace_root / "lib").exists()


@pytest.mark.parametrize("what", ["rename", "rename a folder", "delete", "rename a hidden file"])
def test_the_model_does_not_hear_that_its_command_did_what_the_person_did_by_hand(kernel, tmp_path, monkeypatch, what):
    asked, stream = [], kernel.adapter.stream_completion
    monkeypatch.setattr(kernel.adapter, "stream_completion", lambda *a, **kw: (asked.append(repr((a, kw))), stream(*a, **kw))[1])
    (kernel.workspace_root / ".env").write_text("KEY=ZANZIBAR-998877\n")
    began, go, events = tmp_path / "began", tmp_path / "go", []
    reads = call("read_file", path="src/a.py")
    command = call("run_command", command=f"touch {began}; until [ -e {go} ]; do sleep 0.05; done; echo 'C = 3' > top.py")
    other = threading.Thread(target=lambda: events.extend(run(kernel, reads, command)))
    other.start()
    try:
        until = time.monotonic() + 30
        while not began.exists() and time.monotonic() < until:
            time.sleep(0.02)
        {"rename": lambda: by_hand.rename(kernel, "src/a.py", "src/z.py"), "rename a folder": lambda: by_hand.rename(kernel, "src", "lib"),
         "delete": lambda: by_hand.delete(kernel, "src/a.py"), "rename a hidden file": lambda: by_hand.rename(kernel, ".env", "settings.txt")}[what]()
    finally:
        go.touch()
        other.join(60)
    done = [p for n, p in events if n == "tool_result" and p.get("tool") == "run_command"][-1]
    said = asked[-1][asked[-1].index("run_command") :]
    assert (done.get("result") or done)["mutated_paths"] == ["top.py"], said
    if what == "rename a hidden file":
        assert "settings.txt" not in said and "ZANZIBAR" not in said
    else:
        assert "src/a.py" in said and ("not by you" in said or "renamed" in said), said


@pytest.mark.parametrize("command", ["for f in d/*; do echo more >> $f; done", "mkdir e && mv d/* e/"])
def test_at_the_end_of_an_answer_each_file_is_looked_at_a_few_times_only(kernel, monkeypatch, command):
    """It was each file for each file: after a command that changed 1,000, all of KVDeck stood still for half a minute."""
    (kernel.workspace_root / "d").mkdir()
    for i in range(30):
        (kernel.workspace_root / f"d/f{i}.txt").write_text(f"{i}\n")
    looks, mark_now = [], undo_marks.mark_now
    monkeypatch.setattr(undo_marks, "mark_now", lambda k, rel, *a, **kw: (looks.append(rel), mark_now(k, rel, *a, **kw))[1])
    run(kernel, call("run_command", command=command))
    assert "28 more" in kernel.agent_runs.what_changed(kernel.undo_stack[-1]["run"])
    assert max(map(looks.count, looks)) < 15
