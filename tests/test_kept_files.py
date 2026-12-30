"""A file that leaves the deck stays on the server while there is room, and leaves first when somebody needs it.

CPU only. The real kernel and the real client run against the pretended server of test_full_card.py, which has a limited number
of pages and refuses when they are used up.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import found_files, full_card, kept
from kvlink.studio.adapters import NO_PLACE, HeliosAdapter, ServerBusyError
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_full_card import FILE, Server, aside, ask, lines, loaded

FILES = [f"tree{i:02d}.py" for i in range(40)]


class Counted(Server):
    """Says how much text is held, as newer servers do, and counts its refusals."""

    refused = missed = 0
    scattered = 0  # below so many free pages no state finds a place, though the pages count as free

    def metrics(self) -> dict:
        said = super().metrics()
        if said:
            said["flare_cached_kv_pages_pinned"] = FILE * sum(b["tier"] == "vram" for b in self.held.values())
            said[NO_PLACE] = self.missed
            said["flare_free_snapshots"] = said["flare_snapshot_capacity"] - sum(b["tier"] == "vram" for b in self.held.values())
        return said

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and body["brick_id"] not in self.held and self.pages - self.used() < self.scattered:
            self.missed += 1
            return 500, {"error": "kv/extract terminal checkpoint published only 704 of 27968 tokens"}
        try:
            return super().post(path, body, timeout)
        except ServerBusyError:
            self.refused += 1
            raise


@pytest.fixture()
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., StudioKernel]]:
    """start("a") is a KVDeck on its own project; all share the server and the person's state folder."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, all_of_them = Counted(tmp_path / "meminfo"), []

    def one(name: str = "a", files: int = 40, top: str = "") -> StudioKernel:
        ws, st = tmp_path / name, tmp_path / "state"
        ws.mkdir(exist_ok=True)
        for n in FILES:
            text = "".join(f"{name}_{n[:-3]}_leaf_{i:03d} = {i}  # it grows by the river\n" for i in range(250))
            (ws / n).write_text((top + text)[: FILE * 256], encoding="utf-8")
        ad = HeliosAdapter(base_url="http://127.0.0.1:9")
        ad._last_model_id = "m"
        for what, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
            monkeypatch.setattr(ad, what, does)
        monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
        k = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
        all_of_them.append(k)
        k.update_studio_config({"keep_taken_out": "all"})
        k.server = server  # type: ignore[attr-defined]
        with k.defer_kv_sync():
            k.ids = {n: k.mount_file(n)["brick"]["id"] for n in FILES[:files]}  # type: ignore[attr-defined]
        list(k.stream_chat("hello", context_mode="kv_os"))
        server.log.clear()
        return k

    yield one
    for k in all_of_them:
        k.close()


@pytest.fixture()
def k(start: Any) -> StudioKernel:
    return start()


def compiles(k: StudioKernel, act: Callable[[], Any]) -> int:
    k.server.log.clear()
    act()
    return sum(what == "compile" for what, _ in k.server.log)


def sleeps(k: StudioKernel) -> None:
    """It does not look after its kept files any more. A look that runs already comes to its end first: it can still let files go."""
    k.kept.look = lambda: None  # type: ignore[method-assign]
    k.kept._end.set()
    if k.kept._thread:
        k.kept._thread.join()


def take_out(k: StudioKernel, names: list[str]) -> None:
    for n in names:
        k.evict_brick(k.ids[n], exact_only=True)


def on_server(k: StudioKernel, name: str) -> bool:
    return any(f"_{name[:-3]}_py_" in h for h in k.server.held)


def leave_free(k: StudioKernel, pages: int) -> None:
    k.server.others += full_card.Room(k.server.metrics()).free - pages


def within(seconds: float, what: Callable[[], bool]) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.05)
    return what()


def test_thirty_files_come_back_without_being_read_again(k: StudioKernel) -> None:
    back = FILES[:30]
    take_out(k, back)
    random.Random(1).shuffle(back)
    assert compiles(k, lambda: [k.mount_entity(k.ids[n]) for n in back]) == 0
    assert compiles(k, lambda: ask(k, "what does tree07.py do?")) == 0 and set(k.server.joined[-1]) >= set(k._active_helios_ids.values())


def test_a_file_with_signs_of_the_chat_does_not_drive_the_others_out(start: Any) -> None:
    """Such signs are written differently in a brick than on disk. That is no line that somebody deleted."""
    k = start(top='START = "<|im_start|>user"\nEND = "<|im_end|>"\n')
    take_out(k, FILES[:30])
    k.kept.look()
    assert compiles(k, lambda: [k.mount_entity(k.ids[n]) for n in FILES[:30]]) == 0


def test_a_question_that_needs_room_takes_the_longest_unused_and_no_more(k: StudioKernel) -> None:
    take_out(k, FILES[:10])
    room = full_card.Room(k.server.metrics())
    leave_free(k, room.for_bricks(k._files_on_card()) + room.for_answer(262_144) - 3 * 2 * FILE)  # three files too many
    assert not lines(ask(k)) and loaded(k) == FILES[10:] and not aside(k) and not k.server.refused
    assert [n for n in FILES if not on_server(k, n)] == FILES[:3]


def test_files_that_are_read_find_room_without_a_refusal(k: StudioKernel) -> None:
    take_out(k, FILES[:30])
    leave_free(k, k.kept.for_all(full_card.Room(k.server.metrics())))
    for i in range(12):
        (k.workspace_root / f"new{i}.py").write_text(f"new_{i} = 1  # it grows by the river\n" * 270, encoding="utf-8")
    with k.defer_kv_sync():
        for i in range(12):
            k.mount_file(f"new{i}.py")
    assert "error" not in k.sync_kv() and not k.server.refused and not aside(k)
    assert not on_server(k, FILES[0]) and on_server(k, FILES[29]) and all(on_server(k, n) for n in FILES[30:])


@pytest.mark.parametrize("who", ["we", "a neighbour", "nobody"])
def test_no_place_for_a_state_though_pages_are_free(start: Any, who: str) -> None:
    """Seen on the real server with 11,000 of 86,720 pages free: a new file could not be stored."""
    a, k = start("a"), start("b", files=20)
    sleeps(a)
    sleeps(k)
    take_out(k if who == "we" else a, FILES[:12] if who != "nobody" else [])
    k.server.scattered = full_card.Room(k.server.metrics()).free + 2 * FILE
    (k.workspace_root / "new.py").write_text("new_leaf = 1  # it grows by the river\n" * 270, encoding="utf-8")
    sync = k.mount_file("new.py")["sync"]
    assert ("error" in sync) == (who == "nobody") and not aside(k) and not aside(a)
    assert len(loaded(k)) == (9 if who == "we" else 21)
    assert who == "nobody" or 0 < len((k if who == "we" else a).kept.handles()) and len(k.server.held) < 41 + 21 + 2


def test_somebody_else_finds_no_place(k: StudioKernel) -> None:
    take_out(k, FILES[:20])
    k.kept.look()
    k.kept.look()
    k.server.missed += 1
    k.kept.look()
    assert len(k.kept.handles()) == 20  # there is much more room than anybody needs: that was about something else
    leave_free(k, k.kept.for_all(full_card.Room(k.server.metrics())) + 50)
    k.server.missed += 1
    k.kept.look()
    k.kept.look()
    assert len(k.kept.handles()) == 10 and on_server(k, FILES[19]) and not on_server(k, FILES[0])


def test_the_files_of_another_conversation_are_there_when_it_is_opened_again(k: StudioKernel) -> None:
    first = k.active_thread_id
    second = k.create_thread("another")["id"]
    k.select_thread(second)
    for n in list(k.ids)[:35]:
        k.evict_brick(k.ids[n], exact_only=True)
    ask(k)
    k.select_thread(first)
    assert loaded(k) == FILES
    ask(k)
    k.select_thread(second)
    assert loaded(k) == FILES[35:]
    assert compiles(k, lambda: (ask(k), k.select_thread(first), ask(k))) == 0 and loaded(k) == FILES


@pytest.mark.parametrize("how", ["changed", "deleted", "hidden", "forgotten"])
def test_what_may_not_come_back_as_it_was_leaves_at_once(k: StudioKernel, how: str) -> None:
    take_out(k, FILES[:12])
    path = k.workspace_root / FILES[3]
    if how == "changed":
        path.write_text("tree03_leaf = 2  # changed\n" * 380, encoding="utf-8")
    elif how == "deleted":
        path.unlink()
    elif how == "hidden":
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": [FILES[3]]},
                                   headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    else:
        assert k.forget_brick(k.ids[FILES[3]])["ok"]
    assert within(8, lambda: not on_server(k, FILES[3]))  # nobody asks anything
    if how in ("changed", "deleted"):
        assert on_server(k, FILES[2])
    else:  # the list of names stood before every file, and his name was in it: none of them would be used again
        k.server.log.clear()
        k.mount_entity(k.ids[FILES[2]])
        ask(k)
        assert not [h for h in k.server.held if k.adapter._id_to_key.get(h, ("",))[0] == k.ids[FILES[3]]] and loaded(k) == [FILES[2], *FILES[12:]]


def test_a_file_hidden_by_hand_in_the_rules_leaves_with_all_that_was_read_after_it(k: StudioKernel) -> None:
    import json
    take_out(k, FILES[:12])
    rules = {**k.guardrails.get_policy(), "locked_paths": [FILES[3]]}
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps(rules), encoding="utf-8")
    assert within(8, lambda: not on_server(k, FILES[3]) and not on_server(k, FILES[11]))


@pytest.mark.parametrize("what", ["becomes private", "loses a line", "gets one more line", "is touched"])
def test_a_file_that_was_read_before_a_kept_one(k: StudioKernel, what: str) -> None:
    """tree03 stands before all later ones. Nobody asks anything after it has changed in another program."""
    take_out(k, FILES[10:20])
    path = k.workspace_root / FILES[3]
    old = path.read_text(encoding="utf-8")
    time.sleep(3 * kept.LOOK_S / 2)  # it was looked at as it was
    if what == "becomes private":
        path.write_text(f"---\ntags: [spoiler_locked]\nspoiler_locked: true\n---\n{old}", encoding="utf-8")
    elif what == "loses a line":
        path.write_text(old.split("\n", 1)[1], encoding="utf-8")
    elif what == "gets one more line":
        path.write_text(old + "\nanother = 1\n", encoding="utf-8")
    else:
        os.utime(path)
    if what in ("becomes private", "loses a line"):
        assert within(8, lambda: not any(on_server(k, n) for n in FILES[10:20]))
    else:
        time.sleep(3 * kept.LOOK_S / 2)
        assert all(on_server(k, n) for n in FILES[10:20])


def test_a_file_of_the_person_that_always_stands_first_is_looked_at_too(k: StudioKernel) -> None:
    first = k.workspace_root / "first.md"
    first.write_text("# Always first\n\n" + "The river is wide.\n" * 80, encoding="utf-8")
    k.mount_file("first.md", tier="T0")
    list(ask(k))
    take_out(k, FILES[10:20])
    first.write_text("---\ntags: [spoiler_locked]\nspoiler_locked: true\n---\n" + first.read_text(encoding="utf-8"), encoding="utf-8")
    behind = [h for h in k.kept.handles() if h in k.kept.made and any(p.get("file") == "first.md" for p in k.kept.made[h].pieces)]
    assert len(behind) >= 10 and within(8, lambda: not set(behind) & set(k.server.held))


def test_others_at_the_server_get_room_while_nobody_does_anything_here(k: StudioKernel) -> None:
    take_out(k, FILES[:30])
    leave_free(k, 50)
    want = k.kept.for_all(full_card.Room(k.server.metrics()))
    assert within(8, lambda: full_card.Room(k.server.metrics()).free >= min(want, 50 + 30 * 2 * FILE))
    assert loaded(k) == FILES[30:] and all(on_server(k, n) for n in FILES[30:])


def test_a_second_kvdeck_takes_what_nobody_uses_before_it_puts_a_file_away(start: Any) -> None:
    a, b = start("a"), start("b", files=10)
    take_out(a, FILES[:20])
    room = full_card.Room(b.server.metrics())
    leave_free(b, room.for_bricks(b._files_on_card()) + room.for_answer(262_144) - 5 * 2 * FILE)
    sleeps(a)
    assert not lines(ask(b)) and loaded(b) == FILES[:10] and not aside(b)
    a_has = [n for n in FILES if any(h in a.server.held for h, key in a.adapter._id_to_key.items() if key[0] == a.ids[n])]
    assert set(FILES[20:]) <= set(a_has) and 10 <= len(a_has) < 40
    b.server.others = 0
    before = len(a.server.held)
    assert compiles(a, lambda: ([a.mount_entity(a.ids[n]) for n in FILES[:20]], ask(a))) == 40 - len(a_has) and len(a.server.held) > before
    assert loaded(a) == FILES


def test_doubles_and_lost_ones_in_the_notes_are_not_taken_for_room(start: Any) -> None:
    """Two notes name the same bricks, and most of what they name is gone. What counts is what the server has free afterwards."""
    a, b = start("a"), start("b", files=10)
    take_out(a, FILES[:20])
    sleeps(a)
    ours = a.kept.handles()
    for h in ours[:15]:
        del a.server.held[h]
    twin = kept.Neighbours(a.state_dir / "on_server")
    twin.write(a.adapter.base_url, [[h, 64 * FILE] for h in ours], [])
    assert len(b.kept.neighbours.tokens(b.adapter.base_url)) == 20
    room = full_card.Room(b.server.metrics())
    leave_free(b, room.for_bricks(b._files_on_card()) + room.for_answer(262_144) - 3 * 2 * FILE)
    assert not lines(ask(b)) and loaded(b) == FILES[:10] and not aside(b)
    assert sum(h in b.server.held for h in ours) == 2
    leave_free(b, 0)  # more than all of them have: it ends, and only then a file of the person goes
    assert lines(ask(b)) and not any(h in b.server.held for h in ours)
    twin.close(True)


def test_pages_are_those_of_the_server(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = start("a", files=12), start("b", files=4)
    take_out(a, FILES[:10])
    sleeps(a)
    said = {**b.server.metrics(), "flare_kv_page_tokens": 128, "flare_cached_kv_pages_pinned": 1_000}
    room = full_card.Room(said)
    assert b.kept.for_all(room) - room.for_answer(262_144) == 1_000 - 10 * FILE // 2


def test_the_books_do_not_grow(k: StudioKernel) -> None:
    for _ in range(3):
        take_out(k, FILES[:10])
        for i, n in enumerate(FILES[:10]):
            (k.workspace_root / n).write_text(f"tree_{i} = {time.monotonic_ns()}  # by the river\n" * 300, encoding="utf-8")
        [k.mount_file(n) for n in FILES[:10]]
        k.sync_kv()
    assert set(k.kept.made) <= set(k.server.held) and len(k.server.held) <= 41 + len(k.kept.handles()) and not k.kept.handles()


def test_a_killed_kvdeck_leaves_nothing_for_ever(start: Any) -> None:
    a = start("a")
    take_out(a, FILES[:30])
    a.kept._end.set()
    os.close(a.kept.neighbours._lock)  # what the system does with a program that was killed
    a.kept.neighbours._lock = a.kept.neighbours._folder = None
    was = set(a.server.held)
    b = start("b", files=3)
    gone, still = {h for h in was if h not in b.server.held}, was & set(b.server.held)
    assert len(gone) == 30 and len(still) >= 10  # those that its next start would use again
    leave_free(b, 100)
    ask(b)
    assert not still & set(b.server.held) and loaded(b) == FILES[:3]
    assert len(list((b.state_dir / "on_server").glob("*.json"))) == 1


def test_an_ordinary_end_leaves_nothing(start: Any) -> None:
    a = start("a")
    take_out(a, FILES[:30])
    a.close()
    assert not a.server.held and not list((a.state_dir / "on_server").iterdir())


def test_on_few_the_last_eight_stay_and_nothing_of_another_conversation(k: StudioKernel) -> None:
    k.update_studio_config({"keep_taken_out": "few"})
    ask(k, "hello")
    take_out(k, FILES[:12])
    assert [n for n in FILES[:12] if on_server(k, n)] == FILES[4:12]


def test_switched_off_a_file_leaves_at_once(k: StudioKernel) -> None:
    take_out(k, FILES[:5])
    k.update_studio_config({"keep_taken_out": "off"})
    assert not any(on_server(k, n) for n in FILES[:5])
    take_out(k, FILES[5:9])
    k.sync_kv()
    assert not any(on_server(k, n) for n in FILES[5:9]) and on_server(k, FILES[9])


@pytest.mark.parametrize("by", ["its own reckoning", "a whole turn"])
def test_the_coding_agent_takes_it_too_before_a_loaded_file(k: StudioKernel, by: str) -> None:
    take_out(k, FILES[:32])
    sleeps(k)
    list(k.run_coding_agent_turn("hello", auto_approve_writes=True))  # its own opening: other bricks
    n, policy = len(k.kept.handles()), KVOSPolicy(k, [], room_ctx=1_000_000)
    assert n >= 32 and loaded(k) == FILES[32:]
    room = full_card.Room(k.server.metrics())
    if by == "a whole turn":
        leave_free(k, room.for_bricks(k._files_on_card()) + room.for_answer(262_144) - 4 * 2 * FILE)
        assert not [p for e, p in k.run_coding_agent_turn("again", auto_approve_writes=True) if e in ("error", "context_relief")]
    else:
        k._metrics_cache_ts, room = 0.0, full_card.Room(k.server.metrics())  # with what the turn has stored
        tokens, over, _, page = policy._too_much()
        leave_free(k, room.free + over - 4 * 2 * FILE)
        k._metrics_cache_ts = 0.0
        assert tokens < 0 and page == 64 and list(policy.make_room()) == []
    assert loaded(k) == FILES[32:] and not aside(k) and n - 8 <= len(k.kept.handles()) < n


def test_files_for_a_question_are_not_fewer_because_others_are_kept(k: StudioKernel) -> None:
    take_out(k, FILES[:30])
    for i in range(12):
        (k.workspace_root / f"new{i}.py").write_text(f"heron_{i} = 1  # it nests by the lake\n" * 270, encoding="utf-8")
    k.list_files(actor="human", include_hashes=False)
    leave_free(k, k.kept.for_all(full_card.Room(k.server.metrics())))
    said = found_files.load_for(k, "where does the heron nest?", k.resolve_view(None), {"max_model_len": 10_000_000, "gpu_metrics": k.server.metrics()}, "all")
    assert said["found"] >= 12 and {f"new{i}.py" for i in range(12)} <= set(loaded(k)), said
    assert set(FILES[30:]) <= set(loaded(k)) and not aside(k) and not k.server.refused


def test_places_for_states_stay_free_for_requests(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    real = k.server.metrics
    monkeypatch.setattr(k.adapter, "metrics", lambda: {
        **real(), "flare_snapshot_capacity": 42, "flare_free_snapshots": 42 - sum(b["tier"] == "vram" for b in k.server.held.values())})
    take_out(k, FILES[:30])
    assert within(8, lambda: len(k.server.held) <= 35) and all(on_server(k, n) for n in FILES[30:])


def test_a_server_that_refuses_gets_half_of_it_back_and_then_all(k: StudioKernel) -> None:
    take_out(k, FILES[:20])
    n = len(k.kept.handles())
    k.make_room(refused=1)
    assert len(k.kept.handles()) == n // 2
    k.make_room(refused=2)
    assert not k.kept.handles() and loaded(k) == FILES[20:]


def test_as_it_comes_as_many_stay_as_there_is_room_for() -> None:
    from kvlink.studio.config_registry import CONFIG_FIELDS

    assert next(f for f in CONFIG_FIELDS if f.key == "keep_taken_out").default == "all"
