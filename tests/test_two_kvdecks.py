"""Two KVDecks of one person at one model server: the same text has the same name there, and what one lets go of the other keeps.

CPU only. Real kernels, real chats and the real client run against the pretended server of test_full_card.py.
"""
from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import host_memory
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel

from test_deck_after_restart import hide
from test_full_card import GIB, ask
from test_kept_files import FILES, Counted, compiles, loaded, on_server, start, take_out  # noqa: F401


@pytest.fixture()
def two(start: Any) -> tuple[StudioKernel, StudioKernel]:  # noqa: F811
    """Two windows on one project, with the same six files."""
    a, b = start("a", files=6), start("a", files=6)
    assert set(a._active_helios_ids.values()) == set(b._active_helios_ids.values()) == set(a.server.held)
    return a, b


def handle(k: StudioKernel, name: str) -> str:
    return k._active_helios_ids[k.ids[name]]  # type: ignore[attr-defined]


def test_closing_the_second_window_costs_the_first_nothing(two: Any) -> None:
    a, b = two
    b.close()
    assert compiles(a, lambda: ask(a)) == 0 and loaded(a) == FILES[:6]
    a.close()
    assert not a.server.held and not list((a.state_dir / "on_server").iterdir())  # the last one takes all of it away


def test_what_one_takes_out_stays_for_the_other_and_goes_with_it(two: Any) -> None:
    a, b = two
    b.update_studio_config({"keep_taken_out": "off"})
    take_out(b, FILES[:2])
    assert not {f for f in loaded(b) if f in FILES[:2]} and compiles(a, lambda: ask(a)) == 0
    a.update_studio_config({"keep_taken_out": "off"})
    take_out(a, FILES[:2])
    assert not on_server(a, FILES[0]) and not on_server(a, FILES[1]) and on_server(a, FILES[2])


def test_when_both_let_go_in_the_same_moment_it_goes_with_the_next_look(two: Any) -> None:
    a, b = two
    for k in two:
        k.update_studio_config({"keep_taken_out": "off"})
    tell, b.kept.tell = b.kept.tell, lambda: None  # its note is not written yet
    take_out(b, FILES[:1])
    take_out(a, FILES[:1])
    assert on_server(a, FILES[0])  # each saw it with the other one
    b.kept.tell = tell
    tell()
    ask(a), a.sync_kv()
    assert not on_server(a, FILES[0]) and on_server(a, FILES[1])


def test_two_that_end_in_the_same_moment_leave_nothing(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = two
    evict = a.evict_mounted_bricks

    def late() -> Any:
        said = a.kept.neighbours.leaving
        monkeypatch.setattr(a.kept.neighbours, "leaving", lambda *x: (said(*x), b.close()))  # the other one ends just then
        return evict()

    monkeypatch.setattr(a, "evict_mounted_bricks", late)
    a.close()
    assert not a.server.held


@pytest.mark.parametrize("how", ["forgotten", "hidden", "cut", "changed"])
def test_what_has_to_go_goes_whoever_has_it(two: Any, how: str) -> None:
    a, b = two
    was = handle(b, FILES[2])
    behind = [handle(b, n) for n in FILES[3:6]]
    if how == "forgotten":
        b.forget_brick(b.ids[FILES[2]])
    elif how == "hidden":
        hide(b, FILES[2])
    elif how == "cut":
        text = (b.workspace_root / FILES[2]).read_text()
        b.cut_from_editor(FILES[2], 0, 60, text[:60], unit="characters", actor="human")
    else:
        (b.workspace_root / FILES[2]).write_text("nothing_left = 1  # it grows by the river\n" * 250)
    ask(b), b.sync_kv()
    assert (was in a._active_helios_ids.values()) == (how != "forgotten") and was not in b.server.held  # what is forgotten leaves the other too
    if how != "changed":  # there the old lines may stand in fronts until those are made again
        assert not set(behind) & set(b.server.held)


@pytest.mark.parametrize("how", ["closed", "taken out", "forgotten"])
def test_a_file_stored_behind_one_that_has_left_here_and_is_loaded_there(two: Any, how: str) -> None:
    """The first took a file out before it loaded a new one, the second still has it. Both store the new one behind the same text,
    so it is one piece. Whatever the second does, the first keeps its files; only a forgotten text goes, with all that was read behind it."""
    a, b = two
    a.update_studio_config({"keep_taken_out": "off"})
    take_out(a, FILES[1:2])
    for k in two:
        k.ids[FILES[6]] = k.mount_file(FILES[6])["brick"]["id"]
        ask(k)
    new = handle(a, FILES[6])
    assert new == handle(b, FILES[6]) and a.ids[FILES[1]] in {p["id"] for p in a._fronts.recs[a.ids[FILES[6]]]["files"]}
    if how == "closed":
        b.close()
    elif how == "taken out":
        b.update_studio_config({"keep_taken_out": "off"})
        take_out(b, [FILES[1], FILES[6]])
        ask(b)
        assert not on_server(b, FILES[1])
    else:
        b.forget_brick(b.ids[FILES[1]])
        assert not on_server(b, FILES[1]) and new not in b.server.held and handle(b, FILES[6]) != new
        assert b.ids[FILES[1]] not in {p["id"] for r in b._fronts.recs.values() for p in r["files"]}
    assert compiles(a, lambda: ask(a)) <= (5 if how == "forgotten" else 0)  # or it has done it already, when it heard of the Forget
    assert loaded(a) == [n for n in FILES[:7] if n != FILES[1]]
    behind = {p["id"] for i in a._active_helios_ids if i in a._fronts.recs for p in a._fronts.recs[i]["files"]}
    assert (new in a.server.held, a.ids[FILES[1]] in behind) == ((False, False) if how == "forgotten" else (True, True)), "stored anew without that text"


def test_a_file_that_the_other_one_moved_to_memory_comes_back(two: Any) -> None:
    """Before, every question of the first was refused with 409 until its deck changed."""
    a, b = two
    h = handle(b, FILES[1])
    assert b.adapter.park_bricks([h], strip=False)["whole"] and a.server.held[h]["tier"] == "ram"
    assert compiles(a, lambda: ask(a)) == 0 and h in a.server.joined[-1] and a.server.held[h]["tier"] == "vram"


def test_a_file_that_came_back_without_its_state_is_made_anew(two: Any) -> None:
    a, b = two
    h = handle(b, FILES[1])
    b.adapter.offload_bricks([h], strip_state=True)
    b.adapter.reload_bricks([h])
    assert a.server.held[h]["tier"] == "vram" and a.server.held[h]["state_stripped"]
    assert compiles(a, lambda: ask(a)) == 1 and h in a.server.joined[-1] and not a.server.held[h]["state_stripped"]


def test_on_a_full_card_it_leaves_all_the_same(two: Any) -> None:
    a, b = two
    a.server.free = 14 * GIB  # no memory for it either
    a.server.say()
    brick = next(x for x in b.active_bricks if x["id"] == b.ids[FILES[0]])
    b._put_aside(b.adapter, [brick])
    assert not on_server(b, FILES[0]) and on_server(b, FILES[1])


def test_a_file_that_was_being_read_at_the_end_is_cleared_up(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    a = start("a", files=2)
    post, begun, go_on = a.adapter._post, threading.Event(), threading.Event()

    def slow(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract":
            begun.set()
            go_on.wait(20)
        return post(path, body, timeout)

    monkeypatch.setattr(a.adapter, "_post", slow)
    late = threading.Thread(target=lambda: a.mount_file(FILES[2]), daemon=True)
    late.start()
    assert begun.wait(20)
    a.close()
    go_on.set()
    late.join(20)
    assert on_server(a, FILES[2])  # the server has ended what it had begun
    b = start("b", files=1)
    assert not on_server(b, FILES[2])


def said(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    out, real = [], k.emit
    monkeypatch.setattr(k, "emit", lambda name, data=None, **kw: (out.append(data["text"]) if name == "notice" else None, real(name, data, **kw))[1])
    return out


@contextlib.contextmanager
def busy(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """It has not looked yet at what was forgotten. Idle it lets go within milliseconds, often before the other one has answered."""
    with monkeypatch.context() as m:
        m.setattr(k.elsewhere, "look", lambda sync=True: None)
        yield


def test_forget_says_which_other_window_has_the_file(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = two
    lines_ = said(b, monkeypatch)
    with busy(a, monkeypatch):
        res = b.forget_brick(b.ids[FILES[2]])
    line = res["elsewhere"]
    assert line in lines_ and FILES[2] in line and "(the page or another window of it)" in line and line.endswith("leaves it by itself, at the latest with its next question or when it ends. Until then the text can stay on the model server.") and "\n" not in line
    assert "project" not in json.dumps(b.event_for_agents("notice", {"text": line}))
    ask(a)
    assert not on_server(a, FILES[2]) and a.ids[FILES[2]] not in {i["id"] for i in a.active_bricks}  # as it says


def test_forget_names_another_project_only_if_it_has_this_text(start: Any) -> None:  # noqa: F811
    a, c = start("a", files=3), start("c", files=3)  # files of the same names with other texts
    assert "elsewhere" not in a.forget_brick(a.ids[FILES[1]])
    (c.workspace_root / FILES[2]).write_text((a.workspace_root / FILES[2]).read_text())
    ask(c)
    line = a.forget_brick(a.ids[FILES[2]])["elsewhere"]
    assert "(Studio, project “c”)" in line and line.endswith("Forget it there too.")
    ask(c)
    assert on_server(c, FILES[2])  # as it says: another project


@pytest.mark.parametrize("kept", ["all", "off"])
def test_forget_names_a_window_that_has_files_stored_behind_the_text(two: Any, kept: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other one has taken the file out. A file that it stored behind it before, and that changes, keeps its front: then the text is back."""
    a, b = two
    a.update_studio_config({"keep_taken_out": kept})
    take_out(a, FILES[1:2])
    ask(a)
    with busy(a, monkeypatch):
        line = b.forget_brick(b.ids[FILES[1]])["elsewhere"]
    assert line.count(FILES[1]) == 1 and line.endswith("leaves it by itself, at the latest with its next question or when it ends. Until then the text can stay on the model server.")
    (a.workspace_root / FILES[4]).write_text((a.workspace_root / FILES[4]).read_text() + "one_more = 1\n")
    ask(a)
    assert a.ids[FILES[1]] not in {p["id"] for i in a._active_helios_ids if i in a._fronts.recs for p in a._fronts.recs[i]["files"]}, "as it says"
    ask(a), ask(b)
    assert not [i for k in two for i in k._active_helios_ids if a.ids[FILES[1]] in {p["id"] for p in k._fronts.recs.get(i, {"files": []})["files"]}]


def test_a_window_that_stored_nothing_behind_the_file_is_not_named(two: Any) -> None:
    a, b = two
    a.update_studio_config({"keep_taken_out": "off"})
    take_out(a, FILES[5:6])  # the last one
    ask(a)
    assert "elsewhere" not in b.forget_brick(b.ids[FILES[5]])


def test_a_window_on_another_project_is_named_only_with_this_text_in_front(start: Any) -> None:  # noqa: F811
    a, c = start("a", files=3), start("c", files=3)
    (c.workspace_root / FILES[1]).write_text((a.workspace_root / FILES[1]).read_text())
    for k in (a, c):
        k.update_studio_config({"keep_taken_out": "off"})
    ask(c)
    c.mount_file(FILES[3])
    ask(c)
    take_out(c, FILES[:2])
    ask(c)
    assert "elsewhere" not in a.forget_brick(a.ids[FILES[0]]), "another text of the same name"
    assert "(Studio, project “c”) has taken" in a.forget_brick(a.ids[FILES[1]])["elsewhere"]


def test_a_kvdeck_that_has_ended_is_not_named(two: Any) -> None:
    a, b = two
    a.close()
    assert "elsewhere" not in b.forget_brick(b.ids[FILES[2]])


def test_the_note_of_an_older_kvdeck_is_understood(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = two
    neighbour = a.kept.neighbours
    note = neighbour._folder / f"{neighbour._name}.json"
    old = {k: v for k, v in json.loads(note.read_text()).items() if k not in ("who", "lets_go")}
    note.write_text(json.dumps(old))
    with busy(a, monkeypatch):  # an older one does not look at all
        assert "of an older version" in b.forget_brick(b.ids[FILES[2]])["elsewhere"]


@pytest.fixture()
def chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], Any]]:
    """chat() is one more `kvdeck chat` on the same project."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, all_of_them, ws = Counted(tmp_path / "meminfo"), [], tmp_path / "ws"
    ws.mkdir()
    for n in FILES[:4]:
        (ws / n).write_text("".join(f"{n[:-3]}_leaf_{i:03d} = {i}  # it grows by the river\n" for i in range(150)), encoding="utf-8")

    def one(**more: Any) -> Any:
        ad = HeliosAdapter(base_url="http://127.0.0.1:9")
        for name, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
            monkeypatch.setattr(ad, name, does)
        ad._last_model_id = "m"
        rt: Any = KVOSRuntime(ws, ad, tier="kv_native", enable_time_machine=False, no_context_files=True, **more)
        rt.server = server
        all_of_them.append(rt)
        for n in FILES[:4]:
            assert rt.handle_slash_command(f"/mount {n}")["ok"]
        list(rt.run_turn("hello"))
        server.log.clear()
        return rt

    yield one
    for rt in all_of_them:
        rt.close()


def turns(rt: Any) -> int:
    rt.server.log.clear()
    assert any(ev.get("delta") == "ok" for ev in rt.run_turn("what now?"))
    return sum(what == "compile" for what, _ in rt.server.log)


def test_two_chats_leave_each_other_their_files(chat: Any) -> None:
    a, b = chat(), chat()
    h = b._handles[FILES[1]]
    assert a._handles == b._handles and b.handle_slash_command(f"/yoink {FILES[1]}")["ok"]
    assert a.server.held[h]["tier"] == "vram" and turns(a) == 0
    assert b.handle_slash_command(f"/reload-brick {FILES[1]}")["ok"] and turns(b) == 0
    b.close()
    assert turns(a) == 0
    a.close()
    assert not a.server.held


def test_a_question_beside_the_chat_takes_nothing_from_it(chat: Any) -> None:
    a, b = chat(), chat(no_session=True)
    b.close()
    assert turns(a) == 0


@pytest.mark.parametrize("last", [False, True], ids=["in the middle", "the end"])
def test_lines_that_are_gone_do_not_stay_for_the_other_chat(chat: Any, last: bool) -> None:
    a, b = chat(), chat()
    was, first = b._handles[FILES[1]], b._handles[FILES[0]]
    path = b.workspace_root / FILES[1]
    lines = path.read_text().splitlines(True)
    path.write_text("".join(lines[:-1] if last else lines[:50] + lines[51:]))
    b.close()
    assert was in a._handles.values() and was not in a.server.held and first in a.server.held


def test_forget_names_a_chat_and_what_it_says_of_it_is_true(chat: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A chat has other names for the same files. It lets go of them with its next question, or when it ends."""
    rt = chat()
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", rt.server.post), ("list_engine_bricks", rt.server.bricks), ("stream_completion", rt.server.answer), ("metrics", rt.server.metrics)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
    ad._last_model_id = "m"
    k = StudioKernel(tmp_path / "ws", adapter=ad)
    try:
        brick = k.mount_file(FILES[1])["brick"]["id"]
        ask(k)
        line = k.forget_brick(brick)["elsewhere"]
        assert "(the chat)" in line and FILES[1] in line and line.endswith("leaves it by itself, at the latest with its next question or when it ends. Until then the text can stay on the model server.")
        assert any(FILES[1] in h for h in rt.server.held)
        rt.close()
        assert not any(FILES[1] in h for h in rt.server.held)
    finally:
        k.close()


def test_what_forget_says_of_another_project_or_an_older_kvdeck() -> None:
    from kvlink.studio.kept import still_elsewhere

    assert still_elsewhere([], "f.py") == ""
    line = still_elsewhere([("chat", "ws", False, False)], "f.py")
    assert line.startswith("Another KVDeck of yours (chat, project “ws”) has taken f.py out") and line.endswith("In a chat that is /forget f.py; otherwise it goes when the chat ends.")
    assert "has f.py loaded too" in (line := still_elsewhere([("Studio", "a", True, False)], "f.py")) and line.endswith("Forget it there too.")


@pytest.mark.parametrize("which, parked", [(1, True), (1, False), (3, True)], ids=["parked", "gone", "parked, the last one"])
def test_forget_names_a_chat_that_has_the_file_no_more(chat: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: int, parked: bool) -> None:
    """Parked at the server, or gone from there while other files of the chat stand behind its text."""
    rt = chat()
    rt.yoink_brick(FILES[which], keep_in_ram=parked)
    turns(rt)
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", rt.server.post), ("list_engine_bricks", rt.server.bricks), ("stream_completion", rt.server.answer), ("metrics", rt.server.metrics)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
    ad._last_model_id = "m"
    k = StudioKernel(tmp_path / "ws", adapter=ad)
    try:
        brick = {n: k.mount_file(n)["brick"]["id"] for n in (FILES[0], FILES[which])}
        ask(k)
        line = k.forget_brick(brick[FILES[which]])["elsewhere"]
        assert "(the chat)" in line and line.endswith("leaves it by itself, at the latest with its next question or when it ends. Until then the text can stay on the model server.")
        assert "(the chat)" in k.forget_brick(brick[FILES[0]])["elsewhere"] and rt.adapter.others_need is not None
        note = next(p for p in (tmp_path / "home").rglob("on_server/*.json") if '"chat"' in p.read_text())
        assert "it grows by the river" not in note.read_text() and json.loads(note.read_text())["behind"]
    finally:
        k.close()
