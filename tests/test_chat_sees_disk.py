"""Another program changes, renames or deletes files that `kvdeck chat` has loaded: the next question is about the files of now.

Every question here goes to a pretended model server, and what is compared is the text that it was told to join.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio import after_edit
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.cuts import list_for_chat
from test_os_brick_fronts import A, B, C, ask, serve, source, ws  # noqa: F401


SEEDS = range(int(os.environ.get("KVDECK_ROWS", "12")))


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: Any) -> None:
    """The lists of cuts are kept there by the name of the project's folder. One that a test here damages would wait for the next folder of that name.
    Talks are found again by the number of the folder, and a file system gives the number of a deleted folder to the next one: with one state
    folder for all tests, a test went on with the talk of another one."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)


@pytest.fixture
def start(ws: Path, serve: Any) -> Iterator[Callable[..., Any]]:  # noqa: F811
    made = []

    def new(*names: str) -> Any:
        engine, url = serve()
        rt: Any = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False)
        rt.engine = engine
        made.append(rt)
        for name in names:
            rt.tools.read(name)
        return rt
    yield new
    for rt in made:
        rt.close()


@pytest.fixture
def rt(start: Any) -> Any:
    rt = start(A, B, C)
    ask(rt)
    return rt


def behind(name: str, files: int) -> str:
    """The person is told that the files stored behind the changed one were not read anew. The server here never says how fast it reads,
    so they do not go along as text."""
    return after_edit.words({"how": "stored", "files": files, "changed": [name], "tokens": 0, "seconds": None})


def loaded(rt: Any) -> dict[str, str]:
    """The files of the last question: name -> text, without title and filler."""
    out = {}
    for _, text in rt.engine.joined:
        if m := re.search(r"^# FILE: (.+)\n", text, re.M):
            out[m[1]] = text[m.end():]
    return out


def asked(rt: Any, text: str = "What is hidden_size in each file?") -> tuple[dict[str, str], str, list[str]]:
    """The files of the next question, the rest of what the model reads, and the lines for the person."""
    before = len(rt.engine.chats)
    events = list(rt.run_turn(text))
    assert len(rt.engine.chats) > before, events  # else what is looked at below is the question before
    lines = [ev["text"] for ev in events if ev["type"] == "card_full"]
    assert not rt.engine.refused
    return loaded(rt), str(rt.engine.chats[-1]["messages"][-1]["content"]), lines


def everything_sent(rt: Any, since: int = 0) -> str:
    return "".join(str(body) for _, body in rt.engine.requests[since:])


# --- changed ---


@pytest.mark.parametrize("remark", [False, True])
def test_a_file_that_was_changed(rt: Any, ws: Path, remark: bool) -> None:  # noqa: F811
    new = source(A) + "# only a remark\n" if remark else source(A, 99)
    (ws / A).write_text(new)
    files, said, lines = asked(rt)
    assert files[A].startswith(new) and list(files) == [A, B, C]
    assert ("[file_changed alpha.py rev 2" in said) != remark  # as for an edit of the model's own
    assert lines == ["alpha.py: changed on disk, read again.", *([] if remark else [behind(A, 2)])]  # a new line alone makes nothing old
    sent = len(rt.engine.extracts)
    files, said, lines = asked(rt)
    assert files[A].startswith(new) and "file_changed" not in said and lines == ([] if remark else [behind(A, 2)]) and len(rt.engine.extracts) == sent


def test_written_again_with_the_same_text(rt: Any, ws: Path) -> None:  # noqa: F811
    sent = len(rt.engine.extracts)
    (ws / A).write_text(source(A))
    (ws / B).write_bytes(source(B, 17).replace("\n", "\r\n").encode())
    assert not asked(rt)[2] and len(rt.engine.extracts) == sent


def test_between_two_rounds_of_the_agent(rt: Any, ws: Path) -> None:  # noqa: F811
    good = rt.tools.read

    def read(*a: Any, **k: Any) -> Any:
        out = good(*a, **k)
        (ws / B).write_text(source(B, 99))  # the person saves while the model works
        return out
    rt.tools.read = read
    rt.engine.script = [[("read", {"path": A})], None]
    lines = [ev["text"] for ev in rt.run_agent_loop("Look at it") if ev["type"] == "card_full"]
    assert "hidden_size = 99" in loaded(rt)[B] and lines == ["beta.py: changed on disk, read again.", behind(B, 1)]


def test_a_text_that_is_no_file_stays(rt: Any) -> None:
    rt.mount_file_text("notes.md", "a text of an extension\n")
    assert "a text of an extension" in asked(rt)[0]["notes.md"]


def test_a_part_of_a_file(start: Any, ws: Path) -> None:  # noqa: F811
    part = "".join(f"def f{n}(x):\n" + "".join(f"    y{i} = x + {n} * {i}\n" for i in range(60)) + "    return x\n\n\n" for n in range(12))
    (ws / "big.py").write_text(part)
    rt = start()
    rt.ast_index.sync()
    cut = rt.ast_index.extract_surgical_slice("big.py", part, "f3")
    assert cut["mode"] == "surgical_slice"
    rt.mount_file_text(cut["brick_id"], cut["text"])
    before = asked(rt)[0][cut["brick_id"]]
    sent = len(rt.engine.extracts)
    (ws / "big.py").write_text(part.replace("return x\n\n\ndef f9(", "return 2 * x\n\n\ndef f9("))  # in f8
    assert asked(rt)[0][cut["brick_id"]] == before and len(rt.engine.extracts) == sent
    (ws / "big.py").write_text(part.replace("x + 3 * 5\n", "x + 3 * 5555\n"))
    files, _, lines = asked(rt)
    assert "x + 3 * 5555\n" in files[cut["brick_id"]] and lines == ["big.py: changed on disk, read again."]


# --- gone, and under another name ---


def test_a_file_that_is_gone_and_comes_back(rt: Any, ws: Path) -> None:  # noqa: F811
    (ws / B).unlink()
    files, said, lines = asked(rt)
    assert list(files) == [A, C] and lines == ["beta.py: not on disk now. It comes back by itself when it is there again."]
    assert "[file_gone beta.py]" in said and "beta.py" not in said.replace("[file_gone beta.py]", "")
    assert "beta.py" not in asked(rt)[1]
    (ws / B).write_text(source(B, 99))
    files, _, lines = asked(rt)
    assert "hidden_size = 99" in files[B] and lines == ["beta.py: on disk again, loaded again.", behind(B, 1)]


def test_a_parked_file_that_is_gone_is_in_no_list(rt: Any, ws: Path) -> None:  # noqa: F811
    rt.yoink_brick(B)
    (ws / B).unlink()
    asked(rt)
    assert "beta.py" not in asked(rt)[1] and B not in rt._handles


@pytest.mark.parametrize("how", ["mv", "git", "mv and a line more"])
def test_another_name(rt: Any, ws: Path, how: str) -> None:  # noqa: F811
    if how == "git":  # it takes the old file away and writes a new one
        shutil.copyfile(ws / B, ws / "delta.py")
        (ws / B).unlink()
    else:
        (ws / B).rename(ws / "delta.py")
    if "more" in how:
        (ws / "delta.py").write_text(source(B, 17) + "more = 1\n")
    files, said, lines = asked(rt)
    assert set(files) == {A, C, "delta.py"} and files["delta.py"].startswith((ws / "delta.py").read_text())
    assert lines == ["beta.py is delta.py now, and stays loaded."] and "[file_renamed beta.py] Its name is delta.py now." in said
    assert not asked(rt)[2]
    (ws / "delta.py").write_text(source(B, 99))
    assert "hidden_size = 99" in asked(rt)[0]["delta.py"]


def test_parked_and_another_name(rt: Any, ws: Path) -> None:  # noqa: F811
    rt.yoink_brick(C)
    rt.yoink_brick(B)
    (ws / B).rename(ws / "delta.py")
    (ws / C).rename(ws / "eps.py")
    asked(rt)
    (ws / "eps.py").unlink()
    said = asked(rt)[1]
    assert "eps.py" not in said and "PUT AWAY (not in front of you; read one and it is there at once): delta.py" in said
    assert rt.handle_slash_command("/reload-brick delta.py")["ok"]
    assert asked(rt)[0]["delta.py"].startswith(source(B, 17))


def test_not_surely_the_same_file(rt: Any, ws: Path) -> None:  # noqa: F811
    shutil.copyfile(ws / B, ws / "one.py")
    shutil.copyfile(ws / B, ws / "two.py")
    (ws / B).unlink()
    assert list(asked(rt)[0]) == [A, C]


def test_a_copy_that_was_there_before_is_another_file(rt: Any, ws: Path) -> None:  # noqa: F811
    shutil.copyfile(ws / B, ws / "copy.py")
    time.sleep(.12)
    ask(rt)
    (ws / B).unlink()
    assert list(asked(rt)[0]) == [A, C]


# --- what the person hides, locks and cuts out ---

SECRET = 'secret_plan = "the bridge at night"\n'


def rules(ws: Path, **rows: Any) -> None:  # noqa: F811
    (ws / ".kvstudio").mkdir(exist_ok=True)
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"default_file_mode": "rw", **rows}))


@pytest.mark.parametrize("how", ["locked", "rule", "tag"])
def test_a_file_that_is_private_now(rt: Any, ws: Path, how: str) -> None:  # noqa: F811
    rules(ws, **{"locked": {"locked_paths": [A]}, "rule": {"rules": [{"pattern": A, "mode": "deny"}]}, "tag": {"deny_tags": ["private"]}}[how])
    (ws / A).write_text(("---\ntags: private\n---\n" if how == "tag" else "") + source(A) + SECRET)
    since = len(rt.engine.requests)
    files, said, lines = asked(rt)
    assert list(files) == [B, C] and "bridge at night" not in everything_sent(rt, since) and "alpha.py" not in said
    assert len(lines) == 2 and lines[0].startswith("An earlier answer is left out") and lines[1].startswith("alpha.py is not loaded: ")


def test_a_new_name_that_a_rule_hides(rt: Any, ws: Path) -> None:  # noqa: F811
    rules(ws, rules=[{"pattern": "private/**", "mode": "deny"}])
    (ws / "private").mkdir()
    since = len(rt.engine.requests)
    (ws / B).rename(ws / "private/plan.py")
    (ws / "private/plan.py").write_text(source(B, 17) + SECRET)
    files, said, lines = asked(rt)
    assert list(files) == [A, C] and "bridge at night" not in everything_sent(rt, since) and "plan.py" not in everything_sent(rt, since)
    assert len(lines) == 2 and "earlier answer" in lines[0] and "private/plan.py" in lines[1] and "not loaded any more" in lines[1]


@pytest.mark.parametrize("how", ["changed", "renamed", "damaged"])
def test_what_was_cut_out_stays_out(rt: Any, ws: Path, how: str) -> None:  # noqa: F811
    whole = source(A) + SECRET + "".join(f"tail_{i} = {i}\n" for i in range(30))
    (ws / A).write_text(whole)
    cuts = list_for_chat(ws, rt.rules.audit_path)
    at = whole.index(SECRET)
    cuts.add(A, whole, at, at + len(SECRET))
    since = len(rt.engine.requests)
    assert "tail_29" in asked(rt)[0][A]
    if how == "changed":
        (ws / A).write_text(whole.replace("tail_3 = 3", "tail_3 = 333"))
        assert "tail_3 = 333" in asked(rt)[0][A]
    elif how == "renamed":
        (ws / A).rename(ws / "delta.py")
        assert "tail_29" in asked(rt)[0]["delta.py"]
    else:
        (ws / A).write_text(source(C, 1) + "bridge at night, and nothing beside it as it was\n")
        rt.tools.cuts._path.write_text("{}")
        assert not asked(rt)[0]
    assert "bridge at night" not in everything_sent(rt, since)


def test_a_locked_file_is_not_followed_to_another_name(rt: Any, ws: Path) -> None:  # noqa: F811
    rules(ws, locked_paths=[B])
    since = len(rt.engine.requests)
    (ws / B).rename(ws / "delta.py")
    assert list(asked(rt)[0]) == [A, C] and "delta.py" not in everything_sent(rt, since)
    assert not rt.tools.may_load("delta.py")


@pytest.mark.parametrize("who", ["the chat", "Pi"])
def test_a_file_that_was_just_made_is_locked_and_renamed(start: Any, ws: Path, monkeypatch: Any, who: str) -> None:  # noqa: F811
    """A model writes a file, which is loaded at once. The person locks it by hand and renames it, both before the next question.
    What is noted of a loaded file lies a tick before the look. Here a tick is so long that every computer loads the file within it."""
    monkeypatch.setattr("kvlink.os_core.disk_look.TICK_NS", 60 * 10**9)
    rt = start(A)
    ask(rt)
    daemon: Any = KVDeckDaemon(rt, port=0, backend_url=rt.adapter.base_url)
    if who == "Pi":  # it writes with its own tool
        (ws / "plan.py").write_text(source("plan.py") + SECRET)
        daemon.handle_tool_after({"tool_name": "write", "input": {"path": "plan.py"}})
    else:
        rt.engine.script = [[("write", {"path": "plan.py", "content": source("plan.py") + SECRET})], None]
        list(rt.run_agent_loop("Write the plan"))
    assert "plan.py" in rt._mounted
    rules(ws, locked_paths=["plan.py"])
    (ws / "plan.py").rename(ws / "notes.py")
    since = len(rt.engine.requests)
    if who == "Pi":
        daemon.handle_prepare_turn({"system_prompt": "x", "messages": [{"role": "user", "content": "And now?"}]})
        got = str(daemon.handle_tool_before({"tool_name": "read", "input": {"path": "notes.py"}}))
    else:
        rt.engine.script = [[("read", {"path": "notes.py"})], None]
        got = str(list(rt.run_agent_loop("What do the notes say?")))
        assert "Workspace file not found: notes.py" in got
    assert "bridge at night" not in everything_sent(rt, since) + got and "notes.py" not in rt._mounted


# --- what comes back ---


@pytest.mark.parametrize("remark", [False, True])
def test_a_parked_file_comes_back_as_it_is_now(rt: Any, ws: Path, remark: bool) -> None:  # noqa: F811
    new = source(A) + "# only a remark\n" if remark else source(A, 99)
    rt.yoink_brick(A)
    (ws / A).write_text(new)
    assert not asked(rt)[2]  # nobody waits for a file that is not loaded
    assert rt.handle_slash_command(f"/reload-brick {A}")["output"] == "Loaded alpha.py as it is on disk now"
    assert asked(rt)[0][A].startswith(new)
    rt.yoink_brick(B)
    (ws / B).unlink()
    assert rt.handle_slash_command(f"/reload-brick {B}")["error"] == "beta.py is not loaded: it is not on disk any more."


def test_a_bookmark_keeps_its_text_and_says_so(rt: Any, ws: Path) -> None:  # noqa: F811
    rt.bookmark_session("before")
    (ws / A).write_text(source(A, 99))
    (ws / B).unlink()
    assert "hidden_size = 99" in asked(rt)[0][A]
    said = rt.handle_slash_command("/switch before")["output"].splitlines()
    assert len(said) == 2 and said[1].startswith("alpha.py, beta.py: the disk has another text now, or no such file.")
    for _ in range(2):
        files, _, lines = asked(rt)
        assert files[A].startswith(source(A, 7)) and files[B].startswith(source(B, 17)) and not lines
    (ws / A).write_text(source(A, 1234))  # changed again: now it is the text of now
    assert "hidden_size = 1234" in asked(rt)[0][A]
    rt.handle_slash_command("/switch before")
    assert asked(rt)[0][A].startswith(source(A, 7))
    rt.handle_slash_command(f"/reload-brick {A}")
    assert "hidden_size = 1234" in asked(rt)[0][A]


def test_a_bookmark_with_the_text_of_the_disk_says_nothing(rt: Any) -> None:
    rt.bookmark_session("before")
    rt.yoink_brick(A)
    assert len(rt.handle_slash_command("/switch before")["output"].splitlines()) == 1


# --- the model writes a whole file ---


def dispatch(rt: Any, name: str, **args: Any) -> dict[str, Any]:
    return rt.agent_loop.dispatch_tool(name, args)


def test_a_whole_file_over_what_somebody_else_wrote(rt: Any, ws: Path) -> None:  # noqa: F811
    theirs = source(A) + "theirs = 1\n"
    (ws / A).write_text(theirs)
    said = dispatch(rt, "write", path=A, content=source(A, 99))
    assert not said["ok"] and "alpha.py has changed since you read it" in said["error"] and "Read it again" in said["error"]
    assert (ws / A).read_text() == theirs
    assert dispatch(rt, "edit", path=A, old_text="hidden_size = 7\n", new_text="hidden_size = 8\n")["ok"]  # as before
    assert "theirs = 1" in (ws / A).read_text()
    assert not dispatch(rt, "write", path=A, content=source(A, 99))["ok"]
    dispatch(rt, "read", path=A)
    assert dispatch(rt, "write", path=A, content=source(A, 99))["ok"]


def test_a_question_shows_the_new_text(rt: Any, ws: Path) -> None:  # noqa: F811
    (ws / A).write_text(source(A) + "theirs = 1\n")
    ask(rt)
    assert dispatch(rt, "write", path=A, content=source(A, 99))["ok"]


def test_own_writes_and_own_commands_are_no_surprise(rt: Any, ws: Path) -> None:  # noqa: F811
    for size in (1, 2):
        assert dispatch(rt, "write", path=A, content=source(A, size))["ok"]
    assert dispatch(rt, "edit", path=A, old_text="hidden_size = 2\n", new_text="hidden_size = 3\n")["ok"]
    assert dispatch(rt, "write", path=A, content=source(A, 4))["ok"]
    assert dispatch(rt, "bash", command=f"sed -i 's/hidden_size = 4/hidden_size = 5/' {A} && rm {B}")["ok"]
    assert dispatch(rt, "write", path=A, content=source(A, 6))["ok"]
    assert dispatch(rt, "write", path=B, content=source(B, 6))["ok"]
    (ws / A).write_text(source(A) + "theirs = 1\n")
    dispatch(rt, "bash", command=f"sed -i 's/hidden_size = 7/hidden_size = 8/' {A}")  # their line is still unseen
    assert not dispatch(rt, "write", path=A, content=source(A, 9))["ok"]


def test_a_whole_file_that_somebody_deleted(rt: Any, ws: Path) -> None:  # noqa: F811
    (ws / A).unlink()
    assert "was deleted or renamed" in dispatch(rt, "write", path=A, content=source(A, 9))["error"] and not (ws / A).exists()
    assert dispatch(rt, "write", path=A, content=source(A, 9))["ok"]


# --- a file that is being saved, and many at once ---


def while_it_waits(monkeypatch: Any, act: Callable[[], Any]) -> None:
    """The look at the disk waits once for a save that is going on. `act` happens in that moment, however slow the machine is."""
    todo = [act]

    def sleep(seconds: float) -> None:
        if todo:
            todo.pop()()
        time.sleep(seconds)
    monkeypatch.setattr("kvlink.os_core.disk_look.time", SimpleNamespace(monotonic=time.monotonic, time_ns=time.time_ns, sleep=sleep))


def test_half_a_file_is_not_taken_for_the_whole(rt: Any, ws: Path, monkeypatch: Any) -> None:  # noqa: F811
    new = source(A, 99)
    with open(ws / A, "w") as f:
        f.write(new[:300])
        f.flush()
        while_it_waits(monkeypatch, lambda: (f.write(new[300:]), f.flush()))
        files, _, lines = asked(rt)
    assert files[A].startswith(new) and lines == ["alpha.py: changed on disk, read again.", behind(A, 2)]


def test_a_slow_save_is_read_again_by_the_next_question(rt: Any, ws: Path) -> None:  # noqa: F811
    (ws / A).write_text(source(A, 99)[:300])
    ask(rt)
    (ws / A).write_text(source(A, 99))
    assert asked(rt)[0][A].startswith(source(A, 99))


def test_an_editor_that_moves_the_old_file_away_first(rt: Any, ws: Path, monkeypatch: Any) -> None:  # noqa: F811
    (ws / A).rename(ws / f"{A}~")
    while_it_waits(monkeypatch, lambda: (ws / A).write_text(source(A, 99)))
    files, _, lines = asked(rt)
    assert "hidden_size = 99" in files[A] and f"{A}~" not in files and lines == ["alpha.py: changed on disk, read again.", behind(A, 2)]


def test_another_git_branch_with_forty_files(start: Any, ws: Path, monkeypatch: Any) -> None:  # noqa: F811
    monkeypatch.setattr("kvlink.os_core.disk_look.SECONDS", .5)
    names = [f"part_{i:02}.py" for i in range(40)]
    for i, name in enumerate(names):
        (ws / name).write_text(source(name, i))
    rt = start(*names)
    ask(rt)
    good, compiled = rt.engine.post, []

    def slow(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract":
            compiled.append(body["brick_id"])
            time.sleep(.05)
        return good(path, body)
    rt.engine.post = slow
    for i, name in enumerate(names):
        (ws / name).write_text(source(name, 1000 + i))
    began = time.monotonic()
    files, said, lines = asked(rt, "What is in part_03.py?")
    assert time.monotonic() - began < 2.5 and 1 <= len(compiled) < 30
    assert "part_03.py" in files and all(files[n].startswith((ws / n).read_text()) for n in files)
    assert len(lines) == 2 and f"{40 - len(files)} more changed on disk and are not loaded now" in lines[0]
    assert "went along as stored" in lines[1]
    waiting = next(n for n in names if n not in files)
    assert waiting in said.split("PUT ASIDE", 1)[1].split("\\n")[0]
    files, _, _ = asked(rt, f"And in {waiting}?")
    assert files[waiting].startswith((ws / waiting).read_text())
    assert rt.handle_slash_command("/back")["ok"]
    files, _, _ = asked(rt)
    assert sorted(files) == names and all(files[n].startswith((ws / n).read_text()) for n in names)


def test_forty_files_leave_and_come_back(start: Any, ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr("kvlink.os_core.disk_look.SECONDS", 600)  # a busy computer would leave some of them to the next question
    (ws / "old").mkdir()
    names = [f"old/part_{i:02}.py" for i in range(40)]
    for i, name in enumerate(names):
        (ws / name).write_text(source(f"{i}.py", i))
    rt = start(*names)
    ask(rt)
    (ws / "old").rename(ws / "new")
    files, _, lines = asked(rt)
    assert sorted(files) == [n.replace("old/", "new/") for n in names] and lines == ["old/part_00.py is new/part_00.py now, and stays loaded, and so do 39 more."]
    (ws / "new").rename(ws.parent / "elsewhere")
    files, _, lines = asked(rt)
    assert not files and len(lines) == 1
    (ws.parent / "elsewhere").rename(ws / "new")
    assert len(asked(rt)[0]) == 40


def test_the_look_costs_next_to_nothing(start: Any, ws: Path) -> None:  # noqa: F811
    names = [f"part_{i:03}.py" for i in range(100)]
    for i, name in enumerate(names):
        (ws / name).write_text(f"value = {i}\n" * 50)
    rt = start(*names)
    time.sleep(.12)
    ask(rt)
    sent, took = len(rt.engine.requests), []
    for _ in range(20):
        began = time.perf_counter()
        rt.disk.look()
        took.append(time.perf_counter() - began)
    assert len(rt.engine.requests) == sent and statistics.median(took) < .005


# --- Pi ---


def test_what_pi_is_told(start: Any, ws: Path) -> None:  # noqa: F811
    rt = start()
    daemon: Any = KVDeckDaemon(rt, port=0, backend_url=rt.adapter.base_url)
    daemon.handle_mount({"paths": [A, B, C]})
    turn = {"system_prompt": "x", "messages": [{"role": "user", "content": "q"}]}
    daemon.handle_prepare_turn(turn)
    (ws / A).write_text(source(A, 99))
    (ws / B).unlink()
    (ws / C).rename(ws / "delta.py")
    told = daemon.handle_prepare_turn({"system_prompt": "x", "messages": [{"role": "user", "content": "what now?"}]})
    notices = "\n".join(told["notices"])
    assert "[file_changed alpha.py" in notices and "[file_gone beta.py]" in notices and "[file_renamed gamma.py] Its name is delta.py now." in notices
    status = daemon.get_status()
    assert B not in str(status) and C not in str(status) and "delta.py" in str(status)


# --- everything mixed ---


@pytest.mark.parametrize("seed", SEEDS)
def test_whatever_happens_the_next_question_is_about_the_disk(rt: Any, ws: Path, seed: int) -> None:  # noqa: F811
    rnd, saved, old = random.Random(seed), [rt.bookmark_session("first").node_id], {}
    names = [A, B, C, "delta.py", "sub/eps.py"]
    (ws / "sub").mkdir()
    size = 100
    for step in range(25):
        for _ in range(rnd.randrange(1, 4)):
            name, size = rnd.choice(names), size + 1
            path, new = ws / name, source(rnd.choice([name, A]), size)
            do = rnd.choice("save save save remark swap mv copy rm write write edit bash park reload reload read mark switch gc".split())
            if do == "save":
                path.write_text(new)
            elif do == "remark" and path.exists():
                path.write_text(path.read_text() + f"# remark {size}\n")
            elif do == "swap":  # an editor that writes beside the file and gives it the name
                (ws / "tmp~").write_text(new)
                os.replace(ws / "tmp~", path)
            elif do in ("mv", "copy") and path.exists() and not (to := ws / rnd.choice(names)).exists():
                shutil.copyfile(path, to)
                path.unlink()
            elif do == "rm":
                path.unlink(missing_ok=True)
            elif do == "write":
                dispatch(rt, "write", path=name, content=new)
            elif do == "edit" and path.exists():
                dispatch(rt, "edit", path=name, old_text="class Config:", new_text=f"class Config{size}:")
            elif do == "bash":
                dispatch(rt, "bash", command=f"test -e {name} && echo 'more_{size} = 1' >> {name}")
            elif do == "park" and name in rt._mounted:
                rt.yoink_brick(name)
            elif do == "reload" and name in rt._handles:
                rt.handle_slash_command(f"/reload-brick {name}")
            elif do == "read":
                dispatch(rt, "read", path=name)
            elif do == "mark":
                ask(rt)
                saved.append(rt.bookmark_session(f"m{step}").node_id)
            elif do == "switch":
                ask(rt)
                rt.switch_session(rnd.choice(saved))
                asked(rt)
                state = {n: (ws / n).read_text() if (ws / n).exists() else None for n in names}
                old = {n: state[n] for n, text in loaded(rt).items() if state[n] is None or not text.startswith(state[n])}  # on purpose
                old |= {n: None for n in rt._ram_warm if state[n] is None}  # the bookmark has its text
            elif do == "gc":
                rt.garbage_collect()
        files, said, _ = asked(rt)
        there = {n: (ws / n).read_text() if (ws / n).exists() else None for n in names}
        old = {n: text for n, text in old.items() if there[n] == text}  # until the disk changes again
        for name, text in files.items():
            assert name in old or there[name] is not None and text.startswith(there[name]), (step, name)
        lists = said.split("### ", 2)[1]
        assert not [n for n in names if there[n] is None and n not in old and n in lists], (step, lists)
