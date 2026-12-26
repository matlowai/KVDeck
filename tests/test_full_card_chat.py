"""`kvdeck chat` on a full card: files leave and come back by themselves, one line says so, and the chat goes on.

CPU only. The real chat and the real client run against the pretended server of test_full_card.py, with a limited number of pages.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink import host_memory
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio import full_card
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kept import Neighbours

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import FILE, GIB, NAMES, Server
from test_os_cuts import cut_in_the_studio

TOLD = "Card full: {} moved to the computer's memory. /back brings them back."
ONE, TWO = "1 file you have not used for a while was", "2 files you have not used for a while were"


@pytest.fixture()
def rt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    ws = tmp_path / "ws"
    ws.mkdir()
    for n in NAMES:
        text = "".join(f"{n[:-3]}_leaf_{i:03d} = {i}  # it grows by the river\n" for i in range(250))
        (ws / n).write_text(text[: FILE * 256], encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, ad = Server(tmp_path / "meminfo"), HeliosAdapter(base_url="http://127.0.0.1:9")
    server.compiled = []

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract":
            server.compiled.append((body.get("primer_text") or "") + body["body_text"])
        return server.post(path, body, timeout)

    for name, does in (("_post", post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
        monkeypatch.setattr(ad, name, does)
    ad._last_model_id = "m"
    chat: Any = KVOSRuntime(ws, ad, state_dir=tmp_path / "state", tier="kv_native", enable_time_machine=False, no_context_files=True)
    chat.server = server
    for n in NAMES:
        assert chat.handle_slash_command(f"/mount {n}")["ok"]
    server.log.clear(), server.compiled.clear()
    yield chat
    chat.close()


def say(rt: Any, *lines: str) -> str:
    """What the person sees after typing these lines."""
    out = io.StringIO()
    KVDeckTUI(rt, stdin=io.StringIO("\n".join([*lines, "/quit"]) + "\n"), stdout=out, ansi=False).run_repl()
    return out.getvalue()


def table(rt: Any) -> str:
    return rt.server.said[-1]["messages"][0]["content"]


def full(rt: Any, free: int = 0) -> None:
    """Others fill the card up to so many pages."""
    rt.server.others += rt.server.pages - rt.server.used() - free


def fits_again(rt: Any) -> None:
    rt.server.others = 0


def short_of(rt: Any, files: int) -> None:
    """A question is refused, and so many files have to leave for it."""
    full(rt)
    room = full_card.Room(rt.server.metrics())
    small = room.for_answer(262_144)
    rows = [{"tokens": 64 * FILE, "helios_brick_id": "h"}] * len(rt._mounted)
    # the joined copies of all files and of slot 0 do not fit, so the server says no; a file that others stand behind frees its state and copy
    rt.server.others -= room.for_bricks(rows) + small - files * 2 * FILE + FILE // 2
    rt.server.pretend_no = 1


@pytest.fixture(autouse=True)
def refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server says no as often as `pretend_no`, besides the times when its pages really do not suffice."""
    from kvlink.studio.adapters import ServerBusyError

    real = Server.answer

    def answer(self: Any, *a: Any, **kw: Any) -> Iterator[dict]:
        if getattr(self, "pretend_no", 0):
            self.pretend_no -= 1
            raise ServerBusyError()
        yield from real(self, *a, **kw)

    monkeypatch.setattr(Server, "answer", answer)


def handle(rt: Any, name: str) -> str:
    return rt._handles[name]


def test_with_room_nothing_is_asked_and_nothing_is_said(rt) -> None:
    rt.server.steps = [("read", {"path": "tree01.py"})]
    seen = say(rt, "what does tree03.py do?", "and tree04.py?")
    assert rt.server.asked == 0 and rt.server.log == [] and "Card full" not in seen and len(rt.server.said) == 3
    assert "PUT ASIDE" not in table(rt) and len(rt._mounted) == 8 and "put_aside" not in rt.kv_manifest()


def test_the_longest_unused_leave_and_the_chat_goes_on(rt) -> None:
    short_of(rt, 2)
    seen = say(rt, "what does tree00.py do?")
    assert TOLD.format(TWO) in seen and "\nok\n" in seen and rt.room.aside() == ["tree01.py", "tree02.py"]
    assert "PUT ASIDE (no room left, you cannot see these files now; read shows one again): tree01.py; tree02.py" in table(rt)
    assert "PUT AWAY" not in table(rt) and "tree01.py," not in table(rt)
    assert len(rt.server.said[-1]["bricks"]) == 1 + 6
    away = [rt.server.held[handle(rt, n)] for n in rt.room.aside()]
    assert all(b["tier"] == "ram" and not b["state_stripped"] for b in away)
    assert "Card full" not in say(rt, "and now?") and rt.room.aside() == ["tree01.py", "tree02.py"]


@pytest.mark.parametrize("how", ["named", "read"])
def test_a_needed_file_comes_back_as_the_same_brick(rt, how) -> None:
    short_of(rt, 2)
    say(rt, "hello")
    assert rt.room.aside() == ["tree00.py", "tree01.py"]
    h = handle(rt, "tree00.py")
    if how == "read":
        rt.server.steps = [("read", {"path": "tree00.py"})]
    say(rt, "what is in tree00.py?" if how == "named" else "who grows?")
    assert ("back", h) in rt.server.log and h in rt.server.joined[-1] and rt.server.compiled == [] and "tree00.py" in rt._mounted
    if how == "named":
        assert len(rt.server.said) == 2  # it was there before the question went out


def test_named_pinned_and_edited_files_stay_and_the_message_is_plain(rt) -> None:
    rt._pinned.add("tree00.py")
    rt.server.steps = [("write", {"path": "tree01.py", "content": "tree01_leaf = 2\n" * 600})]
    say(rt, "change it")
    rt.server.others = rt.server.pages
    seen = say(rt, "compare tree01.py with tree02.py", "/status")
    assert set(rt._mounted) == {"tree00.py", "tree01.py", "tree02.py"}
    for part in ("graphics card is full and nothing more can be moved", "Nothing is lost", "GiB are free", "1 pinned", "/yoink FILE"):
        assert part in seen
    assert "[KV_NATIVE]" in seen  # the chat takes the next line


def test_back_brings_them_back_and_they_stay(rt) -> None:
    short_of(rt, 2)
    say(rt, "hello")
    assert "Back: tree00.py, tree01.py" in say(rt, "/back")
    rt.server.pretend_no = 1
    say(rt, "hello")
    assert {"tree00.py", "tree01.py"} <= set(rt._mounted) and rt.room.aside()[0] == "tree02.py"
    say(rt, "/back", "/back")
    assert "No file is put aside." in say(rt, "/back")


def test_no_room_in_memory_they_are_compiled_again_when_needed(rt) -> None:
    rt.server.free = 14 * GIB
    rt.server.say()
    short_of(rt, 1)
    assert "will be read again when needed" in say(rt, "hello") and not [x for x in rt.server.log if x[0] == "out"]
    h = handle(rt, "tree00.py")
    assert h not in rt.server.held and rt.room.aside() == ["tree00.py"]
    fits_again(rt)
    say(rt, "tree00.py please")
    assert handle(rt, "tree00.py") in rt.server.joined[-1] and len(rt.server.compiled) == 1


def test_a_file_that_the_server_lost_is_compiled(rt) -> None:
    say(rt, "/yoink tree00.py")
    rt.server.held = {h: b for h, b in rt.server.held.items() if b["tier"] == "vram"}
    assert "kvdeck> ok\n" in say(rt, "/reload-brick tree00.py", "hello")
    assert handle(rt, "tree00.py") in rt.server.joined[-1] and len(rt.server.compiled) == 1


def test_loading_and_editing_on_a_full_card_make_room(rt) -> None:
    (rt.workspace_root / "new.py").write_text("new_leaf = 1  # it grows by the river\n" * 270, encoding="utf-8")
    full(rt)
    seen = say(rt, "/mount new.py")
    assert "Mounted new.py" in seen and "Card full: " in seen and rt._mounted[-1] == "new.py"
    full(rt)
    rt.patch_file_text("tree07.py", "tree07_leaf = 2\n" * 600)
    assert "tree07.py" in rt._mounted and "tree07.py" not in rt.room.aside()


def test_what_the_person_took_out_stays_out_and_comes_back_whole(rt) -> None:
    say(rt, "/yoink tree00.py")
    assert not rt.server.held[handle(rt, "tree00.py")]["state_stripped"]
    short_of(rt, 1)
    say(rt, "what is in tree00.py?")
    assert "tree00.py" not in rt._mounted and rt.room.aside() == ["tree01.py"]
    fits_again(rt)
    say(rt, "/reload-brick tree00.py", "hello")
    assert handle(rt, "tree00.py") in rt.server.joined[-1] and rt.server.compiled == [] and not rt._stripped_handles


def test_the_version_of_another_branch_comes_back_whole(rt) -> None:
    node, old = rt.bookmark_session("before").node_id, handle(rt, "tree03.py")
    rt.patch_file_text("tree03.py", "tree03_leaf = 2\n" * 600)
    assert rt.server.held[old]["state_stripped"]  # old versions are kept small
    say(rt, f"/switch {node}", "hello")
    h = handle(rt, "tree03.py")
    assert h in rt.server.joined[-1] and not rt.server.held[h]["state_stripped"] and "tree03_leaf_001 = 1" in rt._compiled[h].content


@pytest.mark.parametrize("rule", ["hidden", "cut"])
def test_hidden_and_cut_text_does_not_come_back(rt, rule) -> None:
    short_of(rt, 1)
    say(rt, "hello")
    h = handle(rt, "tree00.py")
    line = "tree00_leaf_005 = 5  # it grows by the river\n"
    if rule == "hidden":
        rules = rt.workspace_root / ".kvstudio/guardrails.json"
        rules.parent.mkdir(exist_ok=True)
        rules.write_text(json.dumps({"locked_paths": ["tree00.py"]}))
    else:
        cut_in_the_studio(rt.workspace_root, "tree00.py", what=line)
    fits_again(rt)
    for ask in ("what is in tree00.py?", "/back", "hello"):
        say(rt, ask)
        assert h not in rt.server.joined[-1]
    assert not any(line in text for text in rt.server.compiled)
    if rule == "hidden":
        assert "tree00.py" not in rt._mounted and "tree00" not in table(rt).partition("### LIVE MEMORY TABLE")[2].split("### USER REQUEST")[0]
    else:
        assert "tree00.py" in rt._mounted and "tree00_leaf_006 = 6" in rt._compiled[handle(rt, "tree00.py")].content


def test_a_server_that_stays_full_ends_in_a_message(rt) -> None:
    rt.server.pretend_no = 9
    seen = say(rt, "hello", "/status")
    assert "memory is full at the moment" in seen and "Card full" in seen and "[KV_NATIVE]" in seen
    assert rt.server.pretend_no == 5  # asked four times


def test_what_is_aside_survives_gc_and_is_named_after_a_restart(rt, tmp_path) -> None:
    short_of(rt, 1)
    say(rt, "hello", "/gc")
    assert rt.room.aside() == ["tree00.py"]
    node = rt.session_tree.head_id
    assert rt.session_tree.nodes[node].kv_manifest["put_aside"] == ["tree00.py"]
    again: Any = KVOSRuntime(rt.workspace_root, rt.adapter, state_dir=tmp_path / "state", tier="kv_native", enable_time_machine=False, no_context_files=True)
    assert "tree00.py was put aside when the card was full. /mount tree00.py loads it." in again.handle_slash_command(f"/switch {node}")["output"]


def test_all_files_change_on_disk_while_the_card_is_full(rt) -> None:
    short_of(rt, 2)
    say(rt, "hello")
    aside = rt.room.aside()
    for n in NAMES:
        path = rt.workspace_root / n
        path.write_text("changed = 1\n" + path.read_text())
    full(rt, 3)
    seen = say(rt, "what does tree03.py do?")
    fits_again(rt)
    seen += say(rt, f"what does {aside[0]} do?")
    assert "changed on disk" in seen and aside[0] in rt._mounted
    for n in rt._mounted:
        assert rt._compiled[rt._handles[n]].content.startswith("changed = 1\n"), n
    for n in rt.room.aside():
        assert rt.handle_slash_command(f"/reload-brick {n}")["ok"] and rt._compiled[rt._handles[n]].content.startswith("changed = 1\n")


def another(rt: Any, tmp_path: Path, *, alive: bool, loaded: list[str], kept: tuple[str, ...] = ()) -> Neighbours:
    """Another chat of this person that has these at the server. A killed one leaves its note, and nobody holds the lock."""
    one = next(iter(rt.server.held.values()))
    for h in (*loaded, *kept):
        rt.server.held.setdefault(h, {**one, "brick_id": h, "tier": "vram"})
    it = Neighbours(rt.neighbours._folder, "chat", tmp_path / "ws")
    it.write(rt.adapter.base_url, [[h, 64 * FILE] for h in kept], loaded)
    if not alive:
        it.close(False)
    return it


def test_what_a_killed_chat_has_left_goes_before_any_file_of_ours(rt, tmp_path) -> None:
    ours = handle(rt, "tree01.py")  # the killed one had this file too
    another(rt, tmp_path, alive=False, loaded=["left_1", "left_2", "left_3", ours])
    short_of(rt, 2)
    seen = say(rt, "what does tree00.py do?")
    assert "kvdeck> ok\n" in seen and "Card full" not in seen and rt.room.aside() == [] and len(rt._mounted) == 8
    assert not {"left_1", "left_2", "left_3"} & set(rt.server.held) and rt.server.held[ours]["tier"] == "vram"
    assert rt.server.compiled == [], "a file of ours went with those of the killed one, and was read again"


def test_what_another_has_loaded_stays_and_what_it_only_keeps_goes(rt, tmp_path) -> None:
    ours = handle(rt, "tree03.py")  # the other one keeps this file too, and has not loaded it
    it = another(rt, tmp_path, alive=True, loaded=["theirs"], kept=(ours, "spare"))
    short_of(rt, 2)
    seen = say(rt, "what does tree00.py do?")
    assert "\nok\n" in seen and "theirs" in rt.server.held and "spare" not in rt.server.held
    assert rt.room.aside() == ["tree01.py"]  # one file less than without the spare one
    assert rt.server.compiled == [], "a file of ours went with those that the other one keeps, and was read again"
    it.close(True)


def test_with_room_nothing_of_a_killed_chat_is_touched(rt, tmp_path) -> None:
    another(rt, tmp_path, alive=False, loaded=["left_1"])
    say(rt, "hello")
    assert "left_1" in rt.server.held  # its next start uses it again


def test_a_chat_that_was_killed_and_started_again_clears_its_own_leftovers(rt, tmp_path) -> None:
    say(rt, "hello")  # its conversation names all eight files
    left = set(rt.server.held)
    rt.neighbours.close(False)  # killed: the note stays, nobody holds the lock, and nothing leaves the server
    ad = HeliosAdapter(base_url=rt.adapter.base_url)
    for name in ("_post", "list_engine_bricks", "stream_completion", "metrics"):
        setattr(ad, name, getattr(rt.adapter, name))
    ad._last_model_id = "m"
    again: Any = KVOSRuntime(tmp_path / "ws", ad, state_dir=tmp_path / "state", tier="kv_native", enable_time_machine=False, no_context_files=True)
    try:
        assert again.handle_slash_command("/mount tree00.py")["ok"] and again._mounted == ["tree00.py"]
        loaded = set(again._handles.values()) | {again._t0_handle}
        assert loaded < left == set(rt.server.held)
        full(rt)
        assert again.room.make_room(refused=1) and set(rt.server.held) == loaded and again.room.aside() == []
    finally:
        again.close()
