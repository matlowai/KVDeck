"""A run of the coding agent is over when its answer is there. What its commands have changed is stored after that, and a question that comes first gets the new text.

CPU only. The real kernel and the real client against a pretended server that can hold a compile back."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_workspace_api import build_overview_snapshot
from kvlink.studio.kernel import StudioKernel

from test_on_save import ask, limits, make, until


def keep_texts(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """handle -> the limit in the text that was stored under it."""
    k.texts = {}  # type: ignore[attr-defined]
    old = k.adapter._post

    def post(path: str, body: dict, *a: Any, **kw: Any) -> tuple[int, dict]:
        out = old(path, body, *a, **kw)
        if path == "/v1/kv/extract" and "_LIMIT = " in body["body_text"]:
            k.texts[body["brick_id"]] = body["body_text"].partition("_LIMIT = ")[2].partition("\n")[0]  # type: ignore[attr-defined]
        return out

    monkeypatch.setattr(k.adapter, "_post", post)


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.05)
    monkeypatch.setattr(bf, "IDLE_SECONDS", 0.2)
    kernel = make(tmp_path, monkeypatch, on=False)
    keep_texts(kernel, monkeypatch)
    go(kernel)  # the files are stored behind the opening of the agent now
    assert until(lambda: done(kernel))
    kernel.server.bodies.clear()  # type: ignore[attr-defined]
    kernel.server.inside.clear()  # type: ignore[attr-defined]
    yield kernel
    kernel.server.gate.set()  # type: ignore[attr-defined]
    kernel.close()


def go(k: StudioKernel, *steps: tuple[str, dict]) -> list[tuple[str, dict]]:
    k.server.steps = [*steps]  # type: ignore[attr-defined]
    return list(k.run_coding_agent_turn("Merge it.", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"))


def change(k: StudioKernel, n: int = 42, names: str = "*.py") -> tuple[str, dict]:
    return "run_command", {"command": f"sed -i 's/_LIMIT = 10/_LIMIT = {n}/' {names}"}


def in_front(k: StudioKernel, which: int = -1) -> list[str]:
    """What the bricks of a request hold as the limit, one entry for each file."""
    return [v for h in k.server.joined[which] if (v := k.texts.get(h, ""))]


def in_a_thread(what: Any, *a: Any) -> tuple[threading.Thread, list[Any]]:
    out: list[Any] = []
    t = threading.Thread(target=lambda: out.extend(what(*a)), daemon=True)
    t.start()
    return t, out


def done(k: StudioKernel) -> bool:
    return not k._to_store and not k.in_the_way()


def notices(k: StudioKernel) -> list[str]:
    return [e["payload"]["text"] for e in k.event_journal.replay_after(0, principal="human")["events"] if e["payload"].get("quiet")]


def test_the_answer_does_not_wait_for_the_storing(k) -> None:
    k.server.gate.clear()
    t, out = in_a_thread(go, k, change(k))
    t.join(8)
    assert not t.is_alive() and out[-1][0] == "done" and out[-1][1]["ok"] and limits(k) in ([], ["42"])
    assert until(lambda: k.server.inside.is_set()) and "3 changed files are still to be stored" in build_overview_snapshot(k)["workspace"]["idle_work"]
    k.server.gate.set()
    assert until(lambda: done(k)) and limits(k) == ["42"] * 3
    now = {b["file"]: b["helios_brick_id"] for b in k.active_bricks if b.get("file")}
    assert all(k._active_helios_ids[b["id"]] == b["helios_brick_id"] and k.texts[b["helios_brick_id"]] == "42" for b in k.active_bricks if b.get("file")) and len(now) == 3
    assert "stored on the model server" not in build_overview_snapshot(k)["workspace"]["idle_work"]
    go(k)
    assert limits(k) == ["42"] * 3 and in_front(k) == ["42"] * 3  # the question stored nothing
    ask(k)
    assert limits(k) == ["42"] * 6 and in_front(k) == ["42"] * 3  # the chat has copies of its own, and they were not made before it asked


def test_a_question_that_comes_first_gets_the_new_text(k) -> None:
    k.server.gate.clear()
    go(k, change(k))
    asked = len(k.server.joined)
    t, out = in_a_thread(ask, k)
    assert until(lambda: k._asking)
    time.sleep(0.3)
    assert len(k.server.joined) == asked  # it waits for the new texts, and does not take the old ones
    k.server.gate.set()
    t.join(10)
    assert not t.is_alive() and in_front(k) == ["42"] * 3 and out[-1][0] == "done"
    assert until(lambda: done(k)) and limits(k) == ["42"] * 3  # each once


def test_a_question_goes_before_the_rest_of_the_storing(k, monkeypatch) -> None:
    """At most one file is stored between a question and its turn."""
    k.server.gate.clear()
    go(k, change(k))
    assert until(lambda: k.server.inside.is_set())
    k._asking.add("a question")
    n = len(k.server.bodies)
    k.server.gate.set()
    time.sleep(0.5)
    assert len(k.server.bodies) == n and k._to_store
    k._asking.clear()
    assert until(lambda: done(k)) and limits(k) == ["42"] * 3


def test_another_run_at_once(k) -> None:
    k.server.gate.clear()
    go(k, change(k))
    k.server.gate.set()
    out = go(k, change(k, 43, "ash.py; sed -i 's/_LIMIT = 42/_LIMIT = 43/' ash.py"))
    assert out[-1][1]["ok"] and in_front(k) == ["42"] * 3  # as its own run began: the rest is told in the talk
    assert until(lambda: done(k)) and sorted(k.texts[h] for h in k._active_helios_ids.values() if h in k.texts) == ["42", "42", "43"]


def test_without_room_nothing_leaves_the_card(k) -> None:
    deck = [b["id"] for b in k.active_bricks]
    k.server.free_pages = 3_000
    tries = []
    old = k.compile_ahead
    k.compile_ahead = lambda: tries.append(1) or old()
    go(k, change(k))
    assert until(lambda: tries)
    time.sleep(0.6)
    assert limits(k) == [] and len(tries) == 1 and [b["id"] for b in k.active_bricks] == deck  # and it does not try again and again
    k.server.free_pages = 100_000
    ask(k)
    assert in_front(k) == ["42"] * 3


def test_a_server_that_is_busy_with_others(k) -> None:
    k.server.active = 9
    go(k, change(k))
    time.sleep(0.4)
    assert limits(k) == []
    k.server.active = 0
    assert until(lambda: done(k)) and limits(k) == ["42"] * 3


def test_a_server_that_is_gone(k, monkeypatch) -> None:
    go(k, change(k, 41))
    assert until(lambda: done(k))
    old, tries = k.adapter._post, []

    def gone(path: str, body: dict, *a: Any, **kw: Any) -> Any:
        if path == "/v1/kv/extract":
            tries.append(path)
            raise OSError("connection refused")
        return old(path, body, *a, **kw)

    monkeypatch.setattr(k.adapter, "_post", gone)
    out = go(k, ("run_command", {"command": "sed -i 's/_LIMIT = 41/_LIMIT = 42/' *.py"}))
    assert out[-1][0] == "done" and out[-1][1]["ok"] and until(lambda: tries and done(k))
    time.sleep(0.4)
    assert len(tries) <= 3
    monkeypatch.setattr(k.adapter, "_post", old)
    ask(k)
    assert in_front(k) == ["42"] * 3


def test_files_stored_behind_an_old_line_have_their_turn(k, monkeypatch) -> None:
    """They are known only when the changed ones are joined."""
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 0.3)
    go(k, change(k, names="ash.py"))
    assert until(lambda: done(k)) and k._behind_old_lines()
    assert until(lambda: not k._behind_old_lines())
    assert limits(k)[0] == "42" and sorted(limits(k)[1:]) == ["10", "10"]


def test_a_question_right_after_takes_the_files_behind_it_as_text(k) -> None:
    k.adapter._read_speeds.append(20_000.0)
    go(k, change(k, names="ash.py"))
    out = ask(k)
    mount = next(d for e, d in out if e == "mount")
    assert mount["after_edit"]["how"] == "text" and mount["after_edit"]["changed"] == ["ash.py"] and in_front(k) == ["42"]


@pytest.mark.parametrize("speed, told", [(100.0, 1), (1_000_000.0, 0), (None, 0)])
def test_the_person_is_told_when_it_takes_long(k, speed, told: int) -> None:
    k.adapter._read_speeds.clear()
    if speed:
        k.adapter._read_speeds.append(speed)
    k.server.active = 9  # so that it has to begin more than once
    go(k, change(k))
    time.sleep(0.5)
    k.server.active = 0
    assert until(lambda: done(k))
    said = [n for n in notices(k) if "stores 3 changed files now" in n]
    assert len(said) == told


def test_after_stop_it_is_the_same(k) -> None:
    out: list[Any] = []
    k.server.steps = [change(k), change(k, 43)]
    for e, d in k.run_coding_agent_turn("Merge it.", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"):
        out.append((e, d))
        if e == "tool_result":
            k.abort_coding_agent()
    assert out[-1][1]["aborted"] and until(lambda: done(k)) and limits(k) == ["42"] * 3


def test_closed_while_it_stores(k) -> None:
    k.server.gate.clear()
    go(k, change(k))
    assert until(lambda: k.server.inside.is_set())
    k.close()
    n = len(k.server.bodies)
    k.server.gate.set()
    time.sleep(0.4)
    assert len(k.server.bodies) == n


@pytest.mark.parametrize("how", ["on", "all"])
def test_with_saved_files_stored_at_once_nothing_is_stored_twice(tmp_path, monkeypatch, how: str) -> None:
    """Both would do it: the watcher of saved files, and this."""
    (tmp_path / "on").mkdir()
    k = make(tmp_path / "on", monkeypatch, on=True)
    k.update_studio_config({"compile_on_save": how})
    go(k)
    assert until(lambda: done(k))
    k.server.bodies.clear()
    go(k, change(k))
    assert until(lambda: done(k) and not k.on_save.waits)
    time.sleep(0.4)
    go(k)
    assert limits(k) == ["42"] * 3
    k.close()


def one_too_many(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the run ends, one file has to leave."""
    monkeypatch.setattr(KVOSPolicy, "_too_much", lambda self: (0, 0, 0, 1) if not self._dirty_files else (1, 0, 0, 1))


def test_a_file_that_leaves_does_not_take_its_old_text_along(k, monkeypatch) -> None:
    """Its stored piece still has the old text. It must not come back as the new one."""
    one_too_many(k, monkeypatch)
    go(k, change(k))
    assert until(lambda: done(k))
    gone, = [b for b in k.vault_bricks.values() if b.get("aside")]
    assert "_LIMIT = 42" in gone["content"]
    out = list(k.stream_chat(f"What is the limit in {gone['file']}?", enable_tools=False, context_mode="kv_os"))  # it comes back by itself
    assert out[-1][0] == "done" and in_front(k) == ["42"] * 3


def test_a_file_that_leaves_does_not_have_the_others_stored(k, monkeypatch) -> None:
    """Room was made with a join for each file, and the first of them stored everything. The server is not asked to move an old text either."""
    one_too_many(k, monkeypatch)
    moved = []
    monkeypatch.setattr(k.adapter, "park_bricks", lambda *a, **kw: moved.append(a) or {"ok": False, "there": None, "whole": True})
    k.server.gate.clear()
    t, out = in_a_thread(go, k, change(k))
    t.join(8)
    assert not t.is_alive() and out[-1][1]["offloads"] == 1 and len(limits(k)) <= 1 and not moved


def test_the_storing_begins_as_soon_as_the_answer_is_kept(k, monkeypatch) -> None:
    """The quiet second is for a row of changes by hand. A question that came within it found nothing stored and did it all itself."""
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 60.0)
    kept = []
    monkeypatch.setattr(k, "_store_what_changed", lambda real=k._store_what_changed: kept.append(len(next(iter(k.threads.values()))["turns"])) or real())
    before = len(next(iter(k.threads.values()))["turns"])
    go(k, change(k))
    assert until(lambda: done(k)) and limits(k) == ["42"] * 3 and kept[0] == before + 1


def test_a_later_question_asks_the_server_once_how_it_is(k, monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(k.adapter, "health", lambda real=k.adapter.health: asked.append(k.agent_runs.works) or real())
    events = k.run_coding_agent_turn("And now?", context_mode="kv_os")
    k.server.steps = []
    n = len(k.server.joined)
    for _ in events:
        if len(k.server.joined) > n:  # the question has left
            break
    assert len(asked) == 1
    list(events)


def test_a_single_question_stores_nothing_for_a_next_one(tmp_path, monkeypatch) -> None:
    from kvlink.os_core.studio_agent import StudioAgent

    k = make(tmp_path, monkeypatch, on=False)
    k.close()
    agent = StudioAgent(k.workspace_root, k.adapter, keep=False)
    try:
        agent.kernel.store_when_quiet()
        assert agent.kernel._to_store is None and agent.kernel._front_timer is None
        ahead: list[int] = []
        monkeypatch.setattr(agent.kernel.read_ahead, "go", lambda: ahead.append(1))
        agent.kernel._refresh_when_idle()
        assert not ahead  # and nothing is read ahead for it
        window = StudioAgent(k.workspace_root, k.adapter, keep=False, person=True)
        try:
            window.kernel.store_when_quiet()
            assert window.kernel._to_store is not None
        finally:
            window.close()
    finally:
        agent.close()


def test_storing_and_undo_do_not_wait_for_each_other(k) -> None:
    """Undo holds the kernel's lock and has the list of names stored, which the storing after an answer was just about to do. That one held the
    lock of the text and wanted the kernel's to make room. Both waited for ever."""
    inside = threading.Event()

    def makes_room(_: str) -> None:
        inside.set()
        time.sleep(0.2)
        with k._lock:
            pass

    def store() -> list[Any]:
        return [k.adapter.extract_brick("names", "a list of names", "You are.", before=makes_room)]

    def undo() -> list[Any]:
        with k._lock:
            assert inside.wait(5)
            return [k.adapter.extract_brick("names", "a list of names", "You are.", before=lambda _: None)]

    both = [in_a_thread(store), in_a_thread(undo)]
    for t, _ in both:
        t.join(5)
    assert [len(out) for _, out in both] == [1, 1] and len({out[0]["helios_brick_id"] for _, out in both}) == 1


def test_a_note_and_a_renamed_file_do_not_wait_for_each_other(k) -> None:
    """"Resolved" held the lock of the notes and wanted the kernel's for the undo list. Notes that follow a renamed file take both the other way round."""
    (k.workspace_root / "noted.md").write_text("one\n")
    note = k.add_comment("noted.md", "look at this", actor="human")
    note = note.get("comment", note)["id"]
    writing, write = threading.Event(), k._write_sidecar_comments_unlocked

    def slowly(*a: Any) -> None:
        writing.set()
        time.sleep(0.2)
        write(*a)

    k._write_sidecar_comments_unlocked = slowly

    def follow() -> list[Any]:
        assert writing.wait(5)
        with k._lock:
            return [k._move_comments("noted.md", "later.md")]

    both = [in_a_thread(lambda: [k.resolve_comment(note)["ok"]]), in_a_thread(follow)]
    for t, _ in both:
        t.join(5)
    assert [len(out) for _, out in both] == [1, 1]
    assert [(c["path"], c["resolved"]) for c in k.list_comments(actor="human")] == [("later.md", True)]


def free_while(k: StudioKernel, what: Any) -> list[bool]:
    """Whether another thread gets the kernel's lock, as each request of the page needs it, each time that `what` has something stored.
    Not what KVDeck stores beside it in the quiet time after an answer, which on a slow computer falls into the same moment."""
    free, mine = [], threading.current_thread()

    def look() -> list[Any]:
        got = k._lock.acquire(timeout=0.5)
        if got:
            k._lock.release()
        return [got]

    def sync(*_: Any, **__: Any) -> dict[str, Any]:
        if threading.current_thread() is not mine:
            return {"ok": True}
        t, out = in_a_thread(look)
        t.join(5)
        free.extend(out)
        return {"ok": True}

    k.sync_kv = sync
    what()
    return free


def test_the_page_does_not_wait_while_the_server_reads(k) -> None:
    from test_second_try import call, model, turn

    (k.workspace_root / "calm.py").write_text("def calm():\n    return 1\n")
    k.mount_file("calm.py")
    model(k, call("write_file", path="calm.py", content="def calm():\n    return 2\n"), "Done.")
    turn(k)
    run = k.agent_runs._newest()
    assert free_while(k, lambda: k.agent_runs.undo(run)) == []  # it asks nothing of the server at all
    assert (k.workspace_root / "calm.py").read_text() == "def calm():\n    return 1\n"
    model(k, call("write_file", path="calm.py", content="def calm():\n    return 3\n"), "Done.")
    turn(k)
    assert free_while(k, lambda: k.agent_runs.undo_files(["calm.py"])) == []  # "Undo all" and the button of one file
    brick = next(b["id"] for b in k.active_bricks if b.get("file") == "calm.py")
    k.evict_brick(brick)
    assert (shown := free_while(k, lambda: k.mount_entity(brick))) and all(shown)
    assert any(b["id"] == brick for b in k.active_bricks)


def test_what_the_person_unloads_while_an_undo_goes_on_stays_a_step(k) -> None:
    from test_second_try import call, model, turn

    for name in ("mine.py", "calm.py"):
        (k.workspace_root / name).write_text("x = 1\n")
        k.mount_file(name)
    model(k, call("write_file", path="fresh.py", content="y = 1\n"), "Done.")
    turn(k)
    k.mount_file("fresh.py")
    evict = k.evict_brick

    def meanwhile(brick: str) -> Any:
        k.evict_brick = evict
        evict("mine.py")
        return evict(brick)

    k.evict_brick = meanwhile
    assert k.agent_runs.undo(k.agent_runs._newest())["ok"] and not (k.workspace_root / "fresh.py").exists()
    assert [e["label"] for e in k.undo_stack if e["kind"] == "kv_evict"] == ["Evicted mine.py"]
