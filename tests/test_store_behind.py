"""After an edit only the files that are stored again are read, behind the stored pieces of the others (the setting `store_behind`).

CPU only. The real kernel and the real adapter speak over HTTP to a pretended server that keeps Flare's rules for this: what stands in
front is said in one way only, no piece behind itself, unknown pieces, pieces in memory, pieces without their state, no room for copies.
For every stored piece it knows all text that the piece has ever read, also through others.
"""
from __future__ import annotations

import contextlib
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

import test_after_an_edit as base
from kvlink.studio import adapters
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.config_registry import CONFIG_FIELDS
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import ask, events_of, quiet

NAMES = ["ash", "birch", "cedar", "elm", "fir", "hazel", "larch", "maple"]


COMMON = 0  # so many lines stand in every file


def text_of(name: str, rev: int = 0) -> str:
    """Files with nothing in common, or COMMON lines. A new revision takes a line away."""
    return "".join(f"Every file here says sentence {i} in the same words as all others.\n" for i in range(COMMON)) + "".join(f"{name} says sentence {i} of its own{f' anew {rev}' if rev and i == 9 else ''}.\n" for i in range(70))


class Engine(base.Server):
    """`knows`: whether it can store behind pieces. An older one overlooks the field."""

    knows = True

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, set[str]] = {}  # piece -> every line it has read, itself or through a piece in front of it
        self.deep: dict[str, int] = {}  # piece -> so many pieces, each stored behind the next one, stand between it and text
        self.at: dict[str, int] = {}  # piece -> the place it was stored at
        self.ends: set[tuple[str, ...]] = set()  # texts that it can go on behind
        self.front_read = 0  # tokens of text in front that it had to read
        self.behind: list[tuple[str, list[str], str]] = []  # what was stored behind pieces: piece, those in front, mode
        self.modes: dict[int, str] = {}  # so many pieces in a question -> how they were joined
        self.sent: list[tuple[str, dict]] = []
        self.away: dict[str, str] = {}  # piece -> "ram" or "stripped", and nobody was told
        self.room: Any = None  # so many pages are free for copies
        self.refused: list[str] = []

    def no_to(self, code: int, why: str) -> tuple[int, dict]:
        self.refused.append(why)
        return code, {"error": {"message": why}}

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        self.sent.append((path, body))
        if path == "/v1/kv/evict":
            for h in body["brick_ids"]:
                self.seen.pop(h, None)
        if path != "/v1/kv/extract":
            return super().post(path, body, timeout)
        name, front = body["brick_id"], body.get("behind_brick_ids") if self.knows else None
        if front:
            if name in front:
                return self.no_to(400, "a brick cannot be stored behind itself; store it under another name")
            if body.get("primer_text") or body.get("primer_tokens") or body.get("chat_prefix_system"):
                return self.no_to(400, "behind_brick_ids takes the place of primer_text, primer_tokens and chat_prefix_system, and has no audio")
        if "body_text" not in body and "body_tokens" not in body:
            return self.no_to(400, "kv/extract requires body_tokens or body_text")
        if not front:
            if "chat_prefix_system" not in body:  # the field was overlooked: stored as it is, behind nothing
                own = self.ids(body["body_text"])
                self.held[name], self.at[name], self.seen[name] = ("", ""), 0, set(body["body_text"].split("\n"))
                self.bricks[name] = [(tuple(own[i : i + 64]), tuple(own[:i])) for i in range(0, len(own), 64)]
                return 200, {"n_tokens": len(own), "n_pages": len(own) // 64, "orig_pos_offset": 0, "extract_ms": 1.0}
            out = super().post(path, body, timeout)
            pages = self.bricks[name]
            own = tuple(t for page, _ in pages for t in page)
            text = pages[0][1]
            known = max((n for n in range(64, len(text) + 1, 64) if text[:n] in self.ends), default=0)
            self.front_read += len(text) - known
            self.ends |= {text, text + own}
            self.at[name], self.deep[name] = len(text), 0
            self.seen[name] = set("".join((*text, *own)).split("\n"))
            return out
        for h in front:
            if h not in self.bricks:
                return self.no_to(400, f"unknown brick_id {h!r} in BrickRegistry")
            if self.away.get(h) == "ram":
                return self.no_to(409, f"brick {h} is offloaded to ram; call /v1/kv/reload first")
        mode = body["behind_compose_mode"]
        without = [h for h in front if self.away.get(h) == "stripped"]
        if without == list(front) or mode == "naive_last" and front[-1] in without:
            return self.no_to(409, "has stripped STATE_ROWS and cannot be mounted as the tail")
        place = copies = 0
        for h in front:
            copies += len(self.bricks[h]) * (self.at[h] != place)
            place += 64 * len(self.bricks[h])
        if self.room is not None and copies > self.room:
            return self.no_to(503, base_no_room())
        own = self.ids(body["body_text"])
        assert len(own) % 64 == 0
        before = tuple(t for h in front for page, _ in self.bricks[h] for t in page)
        self.held[name] = ("", "")
        self.bricks[name] = [(tuple(own[i : i + 64]), (*before, *own[:i])) for i in range(0, len(own), 64)]
        self.at[name], self.deep[name] = place, 1 + max(self.deep.get(h, 0) for h in front)
        self.seen[name] = set("".join(own).split("\n")).union(*(self.seen[h] for h in front))
        self.read.append((name, len(own)))
        self.behind.append((name, list(front), mode))
        return 200, {"n_tokens": len(own), "n_pages": len(own) // 64, "orig_pos_offset": place, "extract_ms": 1.0}

    def chat(self, body: dict) -> tuple[int, int]:
        ids = body.get("kvlink_brick_ids") or []
        self.sent.append(("chat", body))
        self.modes[len(ids)] = body.get("kvlink_compose_mode")
        return super().chat(body)

    def in_use(self) -> list[str]:
        """The pieces of the last question."""
        return list(next(b for p, b in reversed(self.sent) if p == "chat")["kvlink_brick_ids"])


def base_no_room() -> str:
    from kvlink.studio.chat_stream import NO_ROOM_YET

    return NO_ROOM_YET


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    yield from base.serve(Engine(), monkeypatch)  # type: ignore[misc]


@pytest.fixture(autouse=True)
def engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 600.0)  # nothing by itself: `quiet` does it
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 0.0)


def make(tmp_path: Path, server: Engine, how: str = "on", state: str = "state", names: list[str] = NAMES) -> StudioKernel:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    for n in names:
        if not (ws / f"{n}.md").exists():
            (ws / f"{n}.md").write_text(text_of(n), encoding="utf-8")
    k = StudioKernel(ws, adapter=HeliosAdapter(server.url), guardrails=GuardrailsEngine(ws, audit_path=tmp_path / f"{state}.jsonl"), state_dir=tmp_path / state)
    k.update_studio_config({"store_behind": how})
    return k


def fill(k: StudioKernel, server: Engine, names: list[str] = NAMES) -> None:
    for n in names:
        k.mount_file(f"{n}.md")
    settle(k, server)


def known(k: StudioKernel) -> None:
    """The server has said by now whether it can. In life that takes a few milliseconds and nobody waits for it."""
    if thread := k.adapter._behind_asked:
        thread.join(20)


def settle(k: StudioKernel, server: Engine) -> None:
    ask(k)
    known(k)
    quiet(k)
    ask(k)
    server.read.clear()
    server.behind.clear()
    server.front_read = 0


@pytest.fixture
def k(tmp_path: Path, server: Engine) -> Iterator[StudioKernel]:
    kernel = make(tmp_path, server)
    fill(kernel, server)
    yield kernel
    kernel.close()


def edit(k: StudioKernel, *names: str, rev: int = 1) -> None:
    for n in names:
        (k.workspace_root / f"{n}.md").write_text(text_of(n, rev), encoding="utf-8")


def brick(k: StudioKernel, name: str) -> dict:
    return next(b for b in k.active_bricks if b.get("file") == f"{name}.md")


def name_of(handle: str, k: StudioKernel) -> str:
    return next((str(b["file"])[:-3] for b in k.active_bricks if b.get("file") and f"{b['id']}_" in handle), "names")


def stored(k: StudioKernel, server: Engine) -> list[tuple[str, list[str]]]:
    return [(name_of(h, k), [name_of(x, k) for x in front]) for h, front, _ in server.behind]


def lines_in(server: Engine, name: str) -> set[str]:
    """Lines of that file that a piece of the last question has read, itself or through others."""
    return {line for h in server.in_use() for line in server.seen[h] if line.startswith(f"{name} says")}


def texts_sent(server: Engine) -> list[str]:
    return [n for n in NAMES if f"### FILE: {n}.md" in server.said[-1]]


# --- the rule ---------------------------------------------------------------------------------------


def test_a_first_loading_is_text_as_ever(k: StudioKernel, server: Engine) -> None:
    assert not any("behind_brick_ids" in b and "body_text" in b for _, b in server.sent)
    assert all(not r.get("joined") for r in k._fronts.recs.values())


@pytest.mark.parametrize("dropped", [False, True])
def test_no_text_in_front_is_read_again(k: StudioKernel, server: Engine, dropped: bool) -> None:
    """The edited file keeps its place, because its own front is whole. Those behind it come one after the other."""
    edit(k, "elm")
    ask(k)
    assert not server.behind and not server.front_read and [n for n, _ in server.read] == [brick(k, "elm")["helios_brick_id"]]
    if dropped:
        server.ends.clear()  # the server has let go of all text
    quiet(k)
    first = ["names", "ash", "birch", "cedar", "elm"]
    assert stored(k, server) == [("fir", first), ("hazel", [*first, "fir"]), ("larch", [*first, "fir", "hazel"]), ("maple", [*first, "fir", "hazel", "larch"])]
    assert server.front_read == 0
    ask(k)
    assert not texts_sent(server) and lines_in(server, "elm") == set(text_of("elm", 1).split("\n")) - {""}
    assert [r.get("generation", 0) for r in (k._fronts.recs[brick(k, n)["id"]] for n in NAMES)] == [0, 0, 0, 0, 1, 2, 3, 4]


def test_an_edited_file_that_lost_its_front_waits_and_is_stored_last(k: StudioKernel, server: Engine) -> None:
    k.update_studio_config({"after_edit": "off"})  # else those behind an old line go as text too, as they are few
    edit(k, "birch", "fir")
    ask(k)
    assert [name_of(h, k) for h, _ in server.read] == ["birch"] and brick(k, "fir")["residency"] == "TEXT_ONLY"
    assert texts_sent(server) == ["fir"] and text_of("fir", 1) in server.said[-1]
    quiet(k)
    order = [n for n, _ in stored(k, server)]
    assert order == ["cedar", "elm", "hazel", "larch", "maple", "fir"]
    assert stored(k, server)[-1][1] == ["names", "ash", "birch", "cedar", "elm", "hazel", "larch", "maple"]
    ask(k)
    assert not texts_sent(server) and brick(k, "fir")["residency"] == "VRAM_ACTIVE" and server.front_read == 0
    server.read.clear()
    edit(k, "fir", rev=2)  # nothing is stored behind it any more, so the next edit costs this one file
    ask(k), quiet(k)
    assert [name_of(h, k) for h, _ in server.read] == ["fir"] and server.front_read == 0


def test_a_piece_behind_an_old_line_is_never_in_front(k: StudioKernel, server: Engine) -> None:
    edit(k, "birch")
    ask(k)
    k.mount_file(new_file(k, "oak"))  # comes while the others still remember the old line
    ask(k)
    assert stored(k, server) == [("oak", ["names", "ash", "birch"])]
    quiet(k)
    ask(k)
    assert lines_in(server, "birch") == set(text_of("birch", 1).split("\n")) - {""} and server.front_read == 0


def test_they_are_stored_in_the_order_in_which_they_stand_behind_each_other(k: StudioKernel, server: Engine) -> None:
    """Not in that of the list. A file that comes too early would miss those that have still to be renewed."""
    edit(k, "birch", "elm"), ask(k), quiet(k), ask(k)
    assert [str(b["file"])[:-3] for b in k.active_bricks if b.get("file")] == NAMES
    server.behind.clear()
    edit(k, "ash", rev=2), ask(k), quiet(k)
    order = ["birch", "cedar", "fir", "hazel", "larch", "maple", "elm"]
    assert stored(k, server) == [(n, ["names", "ash", *order[:i]]) for i, n in enumerate(order)] and server.front_read == 0


def test_an_edited_file_does_not_overtake_the_others(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Those behind an old line are renewed after a longer rest than those that wait. Behind pieces nobody is stored before them."""
    edit(k, "birch", "fir"), ask(k)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 100.0)
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 500.0)
    assert len(k._front_waiting) == 1
    k._arm_front_refresh()
    assert k._front_timer is not None and k._front_timer.interval > 400


def test_two_files_behind_the_same_ones_do_not_hide_each_other(tmp_path: Path, server: Engine) -> None:
    """One of them as text and one as pieces: both stand at the same place all the same."""
    k = make(tmp_path, server)
    fill(k, server, NAMES[:3])
    birch = brick(k, "birch")["id"]
    k.evict_brick(birch)
    edit(k, "cedar"), ask(k), quiet(k)
    assert stored(k, server) == [("cedar", ["names", "ash"])]
    k.mount_entity(birch, tier="T1")
    ask(k), quiet(k), ask(k)
    assert "birch says sentence 1 of its own." in {x for h in server.in_use() if name_of(h, k) == "cedar" for x in server.seen[h]} or (
        "cedar says sentence 1 of its own." in {x for h in server.in_use() if name_of(h, k) == "birch" for x in server.seen[h]})
    k.close()


def test_a_join_in_the_quiet_time_changes_nothing(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """The quiet time leaves it out. With it the same files are stored behind the same pieces, and a question sends the same."""
    once, rows, joins = StudioKernel._sync_kv_once, [], []
    for how in ("left out", "as before"):
        for n in NAMES:
            (tmp_path / "ws").mkdir(exist_ok=True), (tmp_path / "ws" / f"{n}.md").write_text(text_of(n), encoding="utf-8")
        server.bricks.clear(), server.ends.clear(), server.calls.clear()
        k = make(tmp_path, server, state=how)
        with monkeypatch.context() as m:
            if how == "as before":
                m.setattr(StudioKernel, "_sync_kv_once", lambda s, *x, **kw: once(s, *x, **({**kw, "skip_mount": False} if getattr(s._doing, "repair", False) else kw)))
            fill(k, server)
            at = len(server.said)
            for step, n in enumerate(("birch", "fir", "ash")):
                edit(k, n, "larch", rev=step + 1), ask(k), quiet(k)
            ask(k)
            sent = [{a: v for a, v in b.items() if a != "kvlink_agent_id"} for p, b in server.sent if p == "chat"][-1]
            rows.append((list(server.read), stored(k, server), dict(server.bricks), server.said[at:], sent))
        joins.append(server.calls.count("/v1/kv/mount"))
        k.close()
    assert rows[0] == rows[1] and len(rows[0][1]) > 8 and rows[0][4]["kvlink_brick_ids"]
    assert joins[1] > joins[0], "the old way was not played"


def test_the_same_files_edited_again_and_again(k: StudioKernel, server: Engine) -> None:
    """There is a limit for files that are stored again because others come and go. An edit is no such case."""
    for rev in range(1, bf.MAX_REPAIRS + 3):
        edit(k, "birch", "fir", rev=rev), ask(k), quiet(k), ask(k)
        assert not texts_sent(server), rev
        right(k, server)
    assert server.front_read == 0


# --- how deep: pieces behind pieces behind pieces -----------------------------------------------------


def depths(k: StudioKernel, server: Engine) -> dict[str, int]:
    """Of the files in the last question, as the server knows it. The record says the same."""
    out = {name_of(h, k): server.deep[h] for h in server.in_use()}
    assert {n: bf.depth(k._fronts.recs.get(brick(k, n)["id"])) for n in out if n != "names"} == {n: d for n, d in out.items() if n != "names"}
    return {n: d for n, d in out.items() if d}


def test_so_many_files_behind_each_other_and_no_more(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bf, "MOST_DEEP", 3)
    edit(k, "fir"), ask(k), quiet(k), ask(k)
    assert depths(k, server) == {"hazel": 1, "larch": 2, "maple": 3}
    server.read.clear(), server.behind.clear()
    edit(k, "elm"), ask(k), quiet(k), ask(k)  # four stand behind it
    assert depths(k, server) == {"hazel": 1, "larch": 2, "maple": 3} and [name_of(h, k) for h, _ in server.read] == ["elm", "fir", "hazel", "larch", "maple"]
    server.read.clear()
    edit(k, "birch"), ask(k), quiet(k), ask(k)  # and now six: three behind text, one after the other, and three behind pieces
    assert depths(k, server) == {"hazel": 1, "larch": 2, "maple": 3} and [name_of(h, k) for h, _ in server.read] == NAMES[1:]
    right(k, server)


@pytest.mark.parametrize("dropped", [False, True])
def test_the_chain_begins_with_text_again(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, dropped: bool) -> None:
    """The deep ones in front are stored behind text first, so the front is read once and not for each of them, and what comes next can get
    as deep as before. A question does not wait for that."""
    monkeypatch.setattr(bf, "MOST_DEEP", 3)
    edit(k, "hazel"), ask(k), quiet(k)
    k.mount_file(new_file(k, "oak")), ask(k)
    assert depths(k, server) == {"larch": 1, "maple": 2, "oak": 3}
    if dropped:
        server.ends.clear()
    server.read.clear(), server.behind.clear()
    k.mount_file(new_file(k, "pine")), ask(k)
    assert depths(k, server)["pine"] == 4 and not server.front_read and [name_of(h, k) for h, _ in server.read] == ["pine"]
    server.read.clear()
    quiet(k), ask(k)
    assert depths(k, server) == {"pine": 1} and [name_of(h, k) for h, _ in server.read] == ["larch", "maple", "oak", "pine"]
    front = sum(64 * len(server.bricks[h]) for h in server.in_use() if name_of(h, k) in ("names", "ash", "birch", "cedar", "elm", "fir", "hazel"))
    assert server.front_read == (front if dropped else 0)
    right(k, server)
    k.mount_file(new_file(k, "rowan")), edit(k, "maple"), ask(k), quiet(k), ask(k)
    assert depths(k, server) and max(depths(k, server).values()) <= 3


def test_no_question_waits_for_a_long_text(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """New files, question after question, and no quiet time. They get deeper meanwhile, and the quiet time puts that right."""
    monkeypatch.setattr(bf, "MOST_DEEP", 2)
    edit(k, "larch"), ask(k), quiet(k)
    server.ends.clear()
    for n, new in enumerate(("oak", "pine", "rowan", "sorrel")):
        k.mount_file(new_file(k, new)), ask(k)
        assert not server.front_read and depths(k, server)[new] == 2 + n
    quiet(k), ask(k)
    assert not k._stale_fronts() and max(depths(k, server).values()) == 2
    right(k, server)


@pytest.mark.parametrize("seed", [3, 5, 6, 7, 10, 38])
def test_the_quiet_time_comes_to_an_end(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """After an agent's work several files that are much alike stand behind the same ones, and each is in the way of the next."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    monkeypatch.setattr(bf, "MOST_DEEP", 3)
    r, names = random.Random(seed), [*NAMES, "oak", "pine", "rowan", "sorrel", "willow", "yew"]
    k = make(tmp_path, server, names=names)
    fill(k, server, names)
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    for rev in range(1, 4):
        edit(k, *r.sample(names, r.choice([1, 2, 5])), rev=rev), ask(k)
    k._active_coding_runners.clear()
    server.read.clear()
    quiet(k), ask(k)
    often = [name_of(h, k) for h, _ in server.read]
    assert max(map(often.count, often)) <= 3 and len(often) <= 2 * len(names), often
    assert max(depths(k, server).values(), default=0) <= 3 and not k._front_waiting and not k._stale_fronts()
    right(k, server)
    k.close()


def new_file(k: StudioKernel, name: str) -> str:
    (k.workspace_root / f"{name}.md").write_text(text_of(name), encoding="utf-8")
    return f"{name}.md"


def test_the_quiet_time_stores_one_file_at_a_time(k: StudioKernel, server: Engine) -> None:
    """A question that comes waits for one at most, also when several edited files are left."""
    edit(k, "birch", "elm", "fir", "hazel"), ask(k)
    seen = []
    while k._front_timer is not None:
        k._front_timer.cancel()
        n = len(server.read)
        k._refresh_when_idle()
        seen.append([name_of(h, k) for h, _ in server.read[n:]])
    assert [x for x in seen if x] == [["cedar"], ["larch"], ["maple"], ["elm"], ["fir"], ["hazel"]]


def test_an_added_line_makes_nobody_wait(k: StudioKernel, server: Engine) -> None:
    for n in ("birch", "fir"):
        with (k.workspace_root / f"{n}.md").open("a", encoding="utf-8") as f:
            f.write(f"{n} says one thing more.\n")
    ask(k)
    assert not texts_sent(server) and stored(k, server) == [("fir", ["names", "ash", "birch", "cedar", "elm"])] and server.front_read == 0


def test_a_new_file_after_one_was_taken_out(k: StudioKernel, server: Engine) -> None:
    k.evict_brick(brick(k, "cedar")["id"])
    server.ends.clear()
    k.mount_file(new_file(k, "oak"))
    ask(k)
    assert stored(k, server) == [("oak", ["names", "ash", "birch", "elm", "fir", "hazel", "larch", "maple"])] and server.front_read == 0


def test_a_file_is_joined_with_the_pieces_as_a_question_joins_them(k: StudioKernel, server: Engine) -> None:
    for names in (["maple"], NAMES[:3]):
        edit(k, "ash", *names, rev=len(names) + 1)
        ask(k), quiet(k), ask(k)
    for n in range(len(NAMES), 1, -1):
        k.evict_brick(brick(k, NAMES[n - 1])["id"])
        ask(k)
    modes = {len(front): mode for _, front, mode in server.behind}
    assert len(set(modes.values())) > 1 and modes == {n: server.modes[n] for n in modes}


def test_the_list_that_the_person_sees_keeps_its_order(k: StudioKernel, server: Engine) -> None:
    edit(k, "birch", "fir")
    ask(k), quiet(k)
    mount = next(d for n, d in events_of(k) if n == "mount")
    meta = [m for m in mount["brick_meta"] if m.get("file")]
    assert [m["file"][:-3] for m in meta] == NAMES
    rows = k.sync_kv()["brick_meta"]
    assert [m["page_start"] for m in rows] == [sum(m["pages"] for m in rows[:n]) for n in range(len(rows))]
    assert all(m["pages"] == len(server.bricks[m["helios_brick_id"]]) for m in rows)


# --- which servers ------------------------------------------------------------------------------------


def a_day(k: StudioKernel, server: Engine) -> list:
    """Edits, files that come and go, questions and quiet times. Returns what was sent, but for names and times."""
    at = len(server.sent)
    edit(k, "birch", "fir"), ask(k), quiet(k)
    k.evict_brick(brick(k, "cedar")["id"]), ask(k)
    k.mount_file(new_file(k, "oak")), edit(k, "ash"), ask(k), quiet(k), ask(k)
    return [(p, {a: v for a, v in b.items() if a != "kvlink_agent_id"}) for p, b in server.sent[at:]]


def test_with_a_server_that_cannot_everything_is_as_today(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    server.knows = False
    days, told = [], []
    for how in ("off", "on"):
        (tmp_path / how).mkdir()
        k, said = make(tmp_path / how, server, how), []
        emit = k.emit
        monkeypatch.setattr(k, "emit", lambda e, d, *a, emit=emit, **kw: (said.append(e) if e in ("notice", "error", "card_full") else None, emit(e, d, *a, **kw))[1])
        fill(k, server)
        days.append(a_day(k, server))
        told.append(said)
        k.close()
    asked = [b for p, b in server.sent if p == "/v1/kv/extract" and "behind_brick_ids" in b]
    assert len(asked) == 1 and "body_text" not in asked[0] and asked[0]["brick_id"] not in server.bricks  # asked once, and nothing was stored
    for a, b in zip(*days):
        assert a == b
    assert len(days[0]) == len(days[1]) and told[0] == told[1]


class Odd:
    """Not a Flare: it says yes to everything, it says no, it takes the question and never answers, or it sends signs of life without end."""

    def __init__(self, how: str) -> None:
        self.came: list[str] = []
        self.over = threading.Event()
        it = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                it.came.append(self.path)
                if how == "hangs":
                    it.over.wait(30)
                    return
                self.send_response({"says yes": 200, "goes on and on": 200, "a proxy": 502}[how])
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(b'{"ok": true}' if how == "says yes" else b":")
                    while how == "goes on and on" and not it.over.wait(0.02):
                        self.wfile.write(b":\n\n")
                        self.wfile.flush()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def __enter__(self) -> "Odd":
        return self

    def __exit__(self, *_: Any) -> None:
        self.over.set()
        self.http.shutdown()
        self.http.server_close()


@pytest.mark.parametrize("how", ["says yes", "hangs", "goes on and on", "a proxy"])
def test_nobody_waits_for_the_answer_and_it_is_not_asked_for_again_and_again(server: Engine, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    monkeypatch.setattr(adapters, "ASK_BEHIND_SECONDS", 0.3)
    with Odd(how) as odd:
        ad = HeliosAdapter(f"http://127.0.0.1:{odd.http.server_port}")
        assert not ad.stores_behind() and ad._behind_asked is None and not odd.came, "before it has shown that it works nobody asks"
        waited = 0.0
        for _ in range(6):
            began = time.monotonic()
            for _ in range(5):  # question after question
                ad._ask_behind(it_works=True)
                assert not ad.stores_behind()
            waited += time.monotonic() - began
            ad._behind_asked.join(10)
            assert not ad._behind_asked.is_alive()
        assert waited < 0.25
        if how == "says yes":
            assert odd.came == ["/v1/kv/extract", "/v1/kv/evict"] and ad._behind is False
        else:
            assert odd.came == ["/v1/kv/extract"] * 3 and ad._behind is None


def test_a_server_that_was_started_again_is_asked_again(k: StudioKernel, server: Engine) -> None:
    k.adapter._behind, k.adapter._behind_tries = None, 3
    server.bricks.clear()  # an older one was there before
    ask(k), known(k)
    assert k.adapter._behind is True


def test_a_server_that_overlooks_the_field_leaves_no_wrong_piece(k: StudioKernel, server: Engine) -> None:
    """The server was changed for an older one under the same address."""
    edit(k, "elm")
    ask(k)
    server.knows = False
    quiet(k), ask(k)
    for n in NAMES[4:]:
        text = "".join(t for t in server.bricks[brick(k, n)["helios_brick_id"]][0][1])
        assert "ash says" in text  # behind text, and not behind nothing
    assert k.adapter._behind is False


@pytest.mark.parametrize("why", ["unknown", "ram", "stripped"])
def test_a_refusal_ends_in_text_and_not_in_an_error(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    edit(k, "elm")
    ask(k)
    ash, real = brick(k, "ash")["helios_brick_id"], server.post

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        """It happens right before the first file is stored behind the others, so that nobody could know."""
        if path == "/v1/kv/extract" and body.get("behind_brick_ids") and "body_text" in body and not server.refused[1:]:
            if why == "unknown":
                server.bricks.pop(ash)
            else:
                server.away = dict.fromkeys(server.bricks, why)
        return real(path, body, timeout)

    monkeypatch.setattr(server, "post", post)
    monkeypatch.setattr(adapters.time, "sleep", lambda s: pytest.fail("nobody waits for this"))
    quiet(k)
    assert len(server.refused) == 2 and not server.behind  # the question whether it can, and one more
    assert ask(k) == "Done." and not texts_sent(server)
    assert lines_in(server, "elm") == set(text_of("elm", 1).split("\n")) - {""}


@pytest.mark.parametrize("early", [False, True])
def test_no_room_to_join_pieces_ends_the_quiet_repair(k: StudioKernel, server: Engine, early: bool) -> None:
    """The old pieces are still good. Behind text the server would read a long text, on a full card, and that is what the setting is there for."""
    if early:  # an agent at work has had one stored before its turn, so there are two kinds of files to renew
        k._active_coding_runners["run"] = object()
        edit(k, "elm"), ask(k), edit(k, "larch"), ask(k)
        k._active_coding_runners.clear()
        assert record(k, "larch").get("early"), "else this shows nothing"
        server.behind.clear()
    else:
        edit(k, "elm"), ask(k)
    server.room = -1
    was, n, read = dict(k._active_helios_ids), len(server.refused), server.front_read
    for turn in (1, 2):
        quiet(k)
        assert len(server.refused) == n + turn, "once, and then not before the next change or answer"
        assert k._active_helios_ids == was and server.front_read == read and not server.behind
        assert k.idle_work.full and k._front_timer is None
        assert not errors(k)
    server.room = None
    quiet(k)
    assert server.behind and server.front_read == read and not k._front_waiting and not k._fronts.due(k._joined_bodies), "the pieces were not switched off by it"
    server.room = -1  # and it is counted from the beginning
    edit(k, "ash", rev=2), ask(k)
    was, behind = dict(k._active_helios_ids), len(server.behind)
    quiet(k)
    assert k._active_helios_ids == was and len(server.behind) == behind and k._no_pieces_until != k.bus_revision


def test_room_to_join_pieces_never_comes(k: StudioKernel, server: Engine) -> None:
    """Then the files are not left behind old lines for ever: they are stored behind text, as without the setting."""
    edit(k, "elm")
    ask(k)
    server.room, n = -1, len(server.refused)
    for _ in range(bf.MOST_REFUSALS + 2):
        quiet(k)
        assert not errors(k)
    assert len(server.refused) == n + bf.MOST_REFUSALS and not server.behind
    assert not k._front_waiting and not k._fronts.due(k._joined_bodies)
    ask(k)
    assert not texts_sent(server)
    server.room = None
    edit(k, "fir", rev=2), ask(k), quiet(k)
    assert server.behind, "with the next change it is tried again"


def test_a_long_answer_runs_and_the_server_waits_for_room(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """It would wait as long as that answer runs. A person waits as long as for the room of a question, and not for minutes."""
    k.evict_brick(brick(k, "maple")["id"]), ask(k), quiet(k), ask(k)
    edit(k, "elm"), ask(k)
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1000.0)
    kept, once, waited = k.kept.handles(), HeliosAdapter._post_once, []

    def post_once(self: HeliosAdapter, path: str, body: dict, timeout: float) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and body.get("behind_brick_ids") and "body_text" in body:
            waited.append(timeout)
            return 503, {"error": "timed out"}
        return once(self, path, body, timeout)

    monkeypatch.setattr(HeliosAdapter, "_post_once", post_once)
    was = dict(k._active_helios_ids)
    quiet(k)
    assert len(waited) == 1 and k._active_helios_ids == was, "in the quiet time it is left for later"
    k._active_coding_runners["run"] = object()  # so that an edited file is stored at once
    edit(k, "hazel", rev=3)
    assert not errors(k) and len(waited) == 2, "once, and then behind text"
    k._active_coding_runners.clear()
    assert all(sum(adapters.BUSY_PAUSES) < t < sum(adapters.BUSY_PAUSES) + 10 for t in waited)
    assert k._no_pieces_until != k.bus_revision and k.kept.handles() == kept


def test_a_refused_renewal_leaves_the_piece_in_use_as_it_is(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its record was dropped with the refused one, and the next question had to store a file again whose piece was good."""
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    edit(k, "birch", rev=2), ask(k)
    real, away = server.post, [True]

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and "body_text" in body and away:
            return (409, {"error": "no"}) if body.get("behind_brick_ids") else (500, {"error": "no"})
        return real(path, body, timeout)

    monkeypatch.setattr(server, "post", post)
    recs = {i: rec["front"] for i, rec in k._fronts.recs.items()}
    quiet(k)
    assert {i: rec["front"] for i, rec in k._fronts.recs.items()} == recs
    away.clear(), server.read.clear()
    assert not errors(k) and not server.read


def test_several_pieces_do_not_come_back(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file in their front has left, so they are stored behind something else. The good pieces of the others are not all stored again for that."""
    names = [*NAMES, "oak", "pine", "rowan", "sorrel", "willow", "yew"]
    k = make(tmp_path, server, names=names)
    fill(k, server, names)
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    k.evict_brick(brick(k, "ash")["id"]), ask(k), quiet(k), ask(k)
    state = elsewhere(server, monkeypatch, comes_back=False)
    for n in ("elm", "hazel", "maple"):
        state[brick(k, n)["helios_brick_id"]] = {"tier": "ram"}
    server.read.clear()
    assert not errors(k)
    stored_now = [name_of(h, k) for h, _ in server.read]
    assert {"elm", "hazel", "maple"} <= {*stored_now} and len(stored_now) < 8, stored_now
    k.close()


@pytest.mark.parametrize("kept", [True, False])
def test_no_room_to_join_pieces_for_a_question(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, kept: bool) -> None:
    """What is only kept on the card leaves first. If that is not enough, the file is stored behind text, and pieces are not switched off by it."""
    if kept:
        k.evict_brick(brick(k, "ash")["id"]), ask(k), quiet(k), ask(k)
    edit(k, "elm"), ask(k)
    left = k.kept.handles()
    assert bool(left) == kept, "else this shows nothing"
    server.room, real = -1, server.post

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/evict" and {*left} & {*body["brick_ids"]}:
            server.room = None
        return real(path, body, timeout)

    monkeypatch.setattr(server, "post", post)
    k._active_coding_runners["run"] = object()  # so that an edited file is stored at once
    edit(k, "hazel", rev=3)
    n, loaded = len(server.refused), {b["id"] for b in k.active_bricks}
    assert not errors(k) and len(server.refused) == n + 1
    assert bool(server.behind) == kept and {b["id"] for b in k._files_on_card()} <= loaded and len(k._files_on_card()) == len(NAMES) - kept
    assert k._no_pieces_until != k.bus_revision and "hazel says sentence 9 of its own anew 3." in server.seen[brick(k, "hazel")["helios_brick_id"]]
    k._active_coding_runners.clear()
    server.room = None
    quiet(k)
    assert server.behind


def test_the_one_piece_in_front_came_back_without_its_state(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two pieces are joined so that the last one gives its state. One that is known to have none is stored again before anything goes behind it."""
    k = make(tmp_path, server, names=NAMES[:2])
    for n in NAMES[:2]:
        k.mount_file(f"{n}.md")
    settle(k, server)
    edit(k, "ash"), ask(k)
    n, ash = len(server.refused), brick(k, "ash")["helios_brick_id"]
    elsewhere(server, monkeypatch)[ash] = {"state_stripped": True}
    server.away[ash] = "stripped"
    real = server.post

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and "body_text" in body:
            server.away.pop(body["brick_id"], None)
        return real(path, body, timeout)

    monkeypatch.setattr(server, "post", post)
    quiet(k), ask(k)
    assert (["ash"], "naive_last") in [([name_of(h, k) for h in front[1:]], mode) for _, front, mode in server.behind], "else this shows nothing"
    assert len(server.refused) == n
    k.close()


@pytest.mark.parametrize("seed", range(5))
def test_files_do_not_rest_after_quick_rounds_of_an_agent(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """The files have lines in common, so some lack others that still wait for their turn. A repair of those changed nothing, or two of them undid
    each other, again and again. That was counted as if files came and went, and then they went as text for ten minutes."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    r, rev, real, turns = random.Random(seed), 0, StudioKernel._repair_front, []

    def repair(self: StudioKernel, waiting: Any, **kw: Any) -> Any:
        state = (self.bus_revision, bool(self._active_coding_runners), frozenset((i, k._fronts.recs[i]["front"]) for i in self._joined_bodies))
        waits, put_off = [*self._front_waiting], dict(self._fronts.put_off)
        done, res = real(self, waiting, **kw)
        if done and not put_off:
            turns.append((done, state, tuple(sorted(waits))))
        return done, res

    monkeypatch.setattr(StudioKernel, "_repair_front", repair)
    for _ in range(6):
        k._active_coding_runners["run"] = object()  # type: ignore[assignment]
        for _ in range(3):
            rev += 1
            edit(k, *r.sample(NAMES, r.choice([1, 2])), rev=rev), ask(k), ask(k)
        k._active_coding_runners.clear()
        quiet(k), ask(k)
        assert not texts_sent(server) and not k._front_waiting and not k._stale_fronts()
        assert not [i for i in k._repairs if k._rest_left(i) > 0]
    assert turns and len(turns) == len({*turns}), "from the same state the same file has its turn once"
    k.close()


@pytest.mark.parametrize("news", [[], ["oak", "pine", "rowan", "sorrel"]])
def test_nor_after_many_rounds(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch, news: list[str]) -> None:
    """Every round has a storing or two for some of them that are of use. They come from edits, so they are not counted either."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    r, rev, spare = random.Random(2), 0, [*news]
    for _ in range(14):
        k._active_coding_runners["run"] = object()  # type: ignore[assignment]
        for step in range(3):
            rev += 1
            here = [str(b["file"])[:-3] for b in k.active_bricks if b.get("file")]
            edit(k, *r.sample(here, r.choice([1, 2])), rev=rev), ask(k)
            if step == 1 and spare:
                k.mount_file(new_file(k, spare.pop()))
            ask(k)
        k._active_coding_runners.clear()
        quiet(k), ask(k)
        assert not texts_sent(server)
    k.close()


def test_a_waiting_file_is_not_stored_with_every_turn_of_another_one(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    r, rev, most = random.Random(4), 0, 0
    for name in ("sorrel", "rowan", "pine"):
        for step in range(3):
            rev += 1
            here = [str(b["file"])[:-3] for b in k.active_bricks if b.get("file")]
            edit(k, *r.sample(here, r.choice([1, 2])), rev=rev), ask(k)
            if step == 1:
                k.mount_file(new_file(k, name))
            ask(k)
        k._active_coding_runners.clear()
        n = len(server.read)
        quiet(k), ask(k)
        done = [name_of(h, k) for h, _ in server.read[n:]]
        most = max(most, *map(done.count, done))
        k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    k._active_coding_runners.clear()
    assert most <= 3, "in one quiet time"
    k.close()


def test_files_that_only_come_and_go_still_rest(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without edits the limit holds as ever, or files that come and go all the time would be stored for ever."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    n = len(server.read)
    rests = 0
    for turn in range(12):
        gone = [brick(k, x)["id"] for x in (("ash", "birch"), ("cedar", "fir"))[turn % 2]]
        for i in gone:
            k.evict_brick(i)
        ask(k)
        with contextlib.suppress(AssertionError):
            quiet(k)
        for i in gone:
            k.mount_entity(i, tier="T1")
        ask(k)
        with contextlib.suppress(AssertionError):
            quiet(k)
        rests += any(k._rest_left(i) > 0 for i in k._front_waiting)
    done = [name_of(h, k) for h, _ in server.read[n:]]
    assert rests and max(map(done.count, done)) <= 2 * bf.MAX_REPAIRS
    k.close()


def test_no_two_pieces_of_a_question_share_a_place_while_an_agent_works(tmp_path: Path, server: Engine) -> None:
    """Also if nobody waits for a turn any more, and the other one is no new file."""
    k = make(tmp_path, server)
    fill(k, server)
    r, rev = random.Random(5), 0
    for _ in range(4):
        k._active_coding_runners["run"] = object()  # type: ignore[assignment]
        for _ in range(3):
            rev += 1
            here = [str(b["file"])[:-3] for b in k.active_bricks if b.get("file")]
            edit(k, *r.sample(here, r.choice([1, 2])), rev=rev)
            for _ in range(2):
                ask(k)
                used = {*server.in_use()}
                places = [tuple(p["id"] for p in k._fronts.recs[b["id"]]["files"]) for b in k.active_bricks if b.get("file") and b.get("helios_brick_id") in used]
                assert len(places) == len({*places})
        k._active_coding_runners.clear()
        quiet(k), ask(k)
    k.close()


def test_a_new_file_of_a_person_gets_its_last_place_at_once(k: StudioKernel, server: Engine) -> None:
    """The one that was stored before its turn goes as text with the question, so nothing is hidden, and the new one is stored only once."""
    edit(k, "birch", "fir"), ask(k), ask(k)
    assert record(k, "fir").get("early"), "else this shows nothing"
    k.mount_file(new_file(k, "oak")), ask(k)
    assert "fir" in texts_sent(server) and not record(k, "oak").get("early")
    quiet(k), ask(k)
    assert not texts_sent(server) and [name_of(h, k) for h, _ in server.read].count("oak") == 1


def test_a_new_file_does_not_share_the_place_of_one_that_was_stored_before_its_turn(k: StudioKernel, server: Engine) -> None:
    """While an agent works, both go as pieces with every question. Behind the same files they would hide each other."""
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    edit(k, "birch", "fir"), ask(k), ask(k)
    assert record(k, "fir").get("early"), "else this shows nothing"
    n = len(server.read)
    k.mount_file(new_file(k, "oak"))
    for _ in range(3):
        ask(k)
        used = [i for i in k._fronts.recs if any(b["id"] == i and b.get("helios_brick_id") in server.in_use() for b in k.active_bricks)]
        places = [tuple(p["id"] for p in k._fronts.recs[i]["files"]) for i in used]
        assert {brick_id_of("fir"), brick_id_of("oak")} <= {*used} and len(places) == len({*places})
        assert "fir says sentence 1 of its own." in server.seen[brick(k, "oak")["helios_brick_id"]]
    assert len(server.read) == n + 1, "stored once"
    k._active_coding_runners.clear()
    quiet(k), ask(k)
    assert not texts_sent(server) and not [i for i, rec in k._fronts.recs.items() if rec.get("early")]


# --- who may be in front --------------------------------------------------------------------------------


def through_a_piece(k: StudioKernel, server: Engine) -> str:
    """oak came after the list of names was made, and pine was stored behind it. oak has left, and rowan is stored behind pieces of
    which only pine has read it. Returns the id of oak."""
    for n in ("oak", "pine", "rowan"):
        k.mount_file(new_file(k, n))
    settle(k, server)
    oak = brick(k, "oak")["id"]
    k.evict_brick(oak)
    edit(k, "rowan")
    ask(k), quiet(k), ask(k)
    rec = k._fronts.recs[brick(k, "rowan")["id"]]
    assert rec["joined"] and "oak.md" not in [p["file"] for p in rec["files"]] and "oak says sentence 1 of its own." in server.seen[brick(k, "rowan")["helios_brick_id"]]
    assert "oak" not in k._fronts.text(rec["slot0"]["sha"])
    return oak


@pytest.mark.parametrize("how", ["hidden", "tagged", "forgotten", "cut"])
def test_what_nobody_may_see_is_in_no_front_not_even_through_a_piece(k: StudioKernel, server: Engine, how: str) -> None:
    oak = through_a_piece(k, server)
    if how == "hidden":
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["oak.md"]},
                                   headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    elif how == "tagged":  # by a line in the file itself. The deck does not change by that, so the last join could be used again as it is
        k.evict_brick(brick(k, "pine")["id"])  # now nothing in the deck has oak itself in front
        k.sync_kv(skip_mount=True)
        base.deny(k, "oak")
        k.sync_kv(skip_mount=True)
        assert not any("oak says sentence 1 of its own." in server.seen[h] for h in k._active_helios_ids.values())
    elif how == "forgotten":
        assert k.forget_brick(oak)["ok"]
    else:
        k.mount_entity(oak, tier="T1")
        assert k.excise_brick_range(oak, 0, 9)["ok"]
    ask(k), quiet(k), ask(k)
    gone = set(text_of("oak").split("\n")[1:8]) if how == "cut" else set(text_of("oak").split("\n")) - {""}
    assert not gone & lines_in(server, "oak")
    assert not [p for r in k._fronts.recs.values() for p in bf.all_read(r) if set((k._fronts.text(p["sha"]) or "").split("\n")) & gone]


def test_a_file_that_comes_back_changed(k: StudioKernel, server: Engine) -> None:
    """rowan has read its old text only through others, and is stored again too."""
    oak = through_a_piece(k, server)
    edit(k, "oak")
    k.mount_entity(oak, tier="T1")
    ask(k), quiet(k), ask(k)
    right(k, server)


def test_the_text_of_what_a_piece_has_read_is_kept_as_long_as_the_piece() -> None:
    store, body = bf.FrontStore(None), "a file"
    old = store._shared({"id": "gone", "sha": store.put("read through another one"), "kind": "file"})
    slot0 = store._shared({"id": "t0", "sha": store.put("top"), "kind": "anchor"})
    rec = {"recipe": bf.RECIPE, "slot0": slot0, "files": [], "read": [old], "joined": [], "mode": "naive_last", "body": bf.sha(body), "pages": False}
    store.recs["b"] = {**rec, "front": bf.joined_name(rec)}
    store.tidy()
    assert store.text(old["sha"]) == "read through another one"
    assert store.has_old_lines(store.recs["b"], {"gone": store.put("something else")}, {}) and store.forget("gone") == ["b"]


def test_a_forgotten_text_stays_in_no_file_of_the_state_folder(k: StudioKernel, server: Engine, tmp_path: Path) -> None:
    oak = through_a_piece(k, server)
    k.forget_brick(oak)
    assert not [f for f in (tmp_path / "state").glob("fronts_*/*") if "oak says" in f.read_text(encoding="utf-8")]


def test_a_kept_piece_that_read_a_hidden_file_does_not_stay(k: StudioKernel, server: Engine) -> None:
    """Taken out, it waits on the server to come back. What it has read through others counts there too."""
    through_a_piece(k, server)
    rowan = brick(k, "rowan")
    k.evict_brick(rowan["id"])
    assert rowan["helios_brick_id"] in server.bricks
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["oak.md"]},
                               headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    ask(k), quiet(k), ask(k)
    assert rowan["helios_brick_id"] not in server.bricks


# --- everyday things -------------------------------------------------------------------------------------


def right(k: StudioKernel, server: Engine) -> None:
    """The question gets every loaded file as it is on disk, and no line of an older one."""
    for b in [b for b in k.active_bricks if b.get("file")]:
        name = str(b["file"])[:-3]
        now = {x for x in (k.workspace_root / b["file"]).read_text(encoding="utf-8").split("\n") if x.startswith(f"{name} says")}
        whole = lines_in(server, name)
        assert now == whole or name in texts_sent(server) and now <= set(server.said[-1].split("\n")), name


MANY = [*NAMES, "oak", "pine", "rowan", "sorrel", "willow", "yew", "alder", "aspen", "beech", "box", "holly", "lime"]


def all_come_back(k: StudioKernel, server: Engine) -> list[str]:
    """Three sets of files, loaded one after the other. When the deck was empty the list of names is made anew, and it names 16 files at most, the
    loaded ones first: in a project of 20 each set stands behind another list. All come back. The first and the last set are much alike, so the
    last one is stored behind the pieces of the others. Returns the files stored since."""
    for n in MANY[8:14]:
        (k.workspace_root / f"{n}.md").write_text("".join(f"{n} says sentence {i} of its own.\n" for i in range(70)), encoding="utf-8")
    for names in (MANY[:8], MANY[8:14], MANY[14:]):
        with k.defer_kv_sync():
            for n in names:
                k.mount_file(f"{n}.md")
        ask(k), known(k), quiet(k)
        for b in [b for b in k.active_bricks if b.get("file")]:
            k.evict_brick(b["id"])
    server.read.clear()
    with k.defer_kv_sync():
        for n in MANY:
            k.mount_file(f"{n}.md")
    ask(k), quiet(k)
    return [n for h, _ in server.read if (n := name_of(h, k)) != "names"]


def test_an_earlier_list_of_names_is_no_old_line(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """No file has changed, so nothing is stored a second time, no file goes as text, and nobody hears that the list "has changed"."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server, names=MANY)
    again = all_come_back(k, server)
    assert {*MANY[14:]} <= {*again} and len(again) == len({*again}), again
    assert any(p["id"] == bf.MAP_ID for rec in k._fronts.recs.values() for p in rec.get("read") or ()), "else this tests nothing"
    assert k._behind_old_lines() == [] and k._front_timer is None
    server.read.clear()
    said = events_of(k)
    assert not texts_sent(server) and server.read == [] and not next(d for n, d in said if n == "done")["turn"]["receipt"].get("after_edit")
    edit(k, "hazel"), ask(k), quiet(k), ask(k)  # a line that is really gone counts as ever
    right(k, server)
    k.close()


def test_the_chat_after_the_agent_finds_its_files_stored(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each of the two has its own copies. Those of the one that does not ask were let go of, because the list of names was "an old line"."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server, names=MANY)
    all_come_back(k, server)
    base.run_of(k, 1), quiet(k)
    server.read.clear()
    for _ in range(2):
        ask(k), quiet(k), base.run_of(k, 1), quiet(k)
    assert server.read == []
    k.close()


def test_undo(k: StudioKernel, server: Engine) -> None:
    k.write_file("birch.md", text_of("birch", 1), actor="human")
    k.write_file("fir.md", text_of("fir", 1), actor="human")
    ask(k)
    assert k.undo_event()["ok"] and (k.workspace_root / "fir.md").read_text(encoding="utf-8") == text_of("fir")
    ask(k), quiet(k), ask(k)
    right(k, server)
    assert k.undo_event()["ok"]
    ask(k), quiet(k), ask(k)
    right(k, server)
    assert (k.workspace_root / "birch.md").read_text(encoding="utf-8") == text_of("birch") and server.front_read == 0


def test_the_disk_is_right_while_a_file_waits(k: StudioKernel, server: Engine) -> None:
    edit(k, "birch", "fir"), ask(k)
    edit(k, "fir", rev=2), ask(k)
    assert text_of("fir", 2) in server.said[-1] and text_of("fir", 1) not in server.said[-1]
    quiet(k), ask(k)
    right(k, server)
    assert [n for n, _ in stored(k, server)].count("fir") == 1


def test_question_after_question_without_a_pause(k: StudioKernel, server: Engine) -> None:
    """The first question gets the edited file as text. The next one finds it stored behind what is good by then, and in the quiet time
    it comes behind all others all the same."""
    k.update_studio_config({"after_edit": "off"})
    edit(k, "birch", "fir")
    sent = []
    for _ in range(4):
        ask(k)
        sent.append(texts_sent(server))
    few = ("fir", ["names", "ash", "birch"])
    assert sent == [["fir"], [], [], []] and stored(k, server) == [few]
    edit(k, "fir", rev=2), ask(k)  # the few in front are as they were
    assert texts_sent(server) == [] and stored(k, server) == [few, few]
    quiet(k), ask(k)
    assert stored(k, server)[-1] == ("fir", ["names", "ash", "birch", "cedar", "elm", "hazel", "larch", "maple"])
    assert not any("fir" in front for _, front in stored(k, server)) and len(stored(k, server)) == 2 + 6
    right(k, server)
    assert server.front_read == 0


def test_stored_before_its_turn_and_then_nobody_else_has_to_be(k: StudioKernel, server: Engine) -> None:
    """birch gets its line back, so that the files behind it are good again. fir gets them in front all the same."""
    edit(k, "birch")
    with (k.workspace_root / "fir.md").open("a", encoding="utf-8") as f:
        f.write("fir says one thing more.\n")
    ask(k), ask(k)
    assert stored(k, server) == [("fir", ["names", "ash", "birch"])]
    with (k.workspace_root / "birch.md").open("a", encoding="utf-8") as f:
        f.write("birch says sentence 9 of its own.\n")
    ask(k), quiet(k), ask(k)
    assert stored(k, server)[1] == ("fir", ["names", "ash", "birch", "cedar", "elm"])
    right(k, server)


def test_an_agent_at_work_finds_every_edited_file_stored(k: StudioKernel, server: Engine) -> None:
    """Its opening message stays, or every step would read the whole talk again. What it has edited gets its place after the run."""
    k.update_studio_config({"after_edit": "off"})
    k._active_coding_runners["run"] = object()
    policy, sent = base.run_of(k, 2)
    for rev in (1, 2):
        edit(k, "birch", "fir", rev=rev)
        k.read_changed_files()
        policy.session_tail += [{"role": "assistant", "content": "more"}, {"role": "user", "content": "yes"}]
        after = policy.compose()
        assert after.messages[1] == sent[0].messages[1] and len(after.brick_ids) == len(sent[0].brick_ids)
        for n in ("birch", "fir"):
            assert set(text_of(n, rev).split("\n")) - {""} == {x for h in after.brick_ids if name_of(h, k) == n for x in server.seen[h] if x.startswith(f"{n} says")}
    k._active_coding_runners.clear()
    quiet(k), ask(k)
    right(k, server)
    assert stored(k, server)[-1] == ("fir", ["names", "ash", "birch", "cedar", "elm", "hazel", "larch", "maple"]) and server.front_read == 0


def test_files_that_are_much_alike_do_not_wait_for_each_other(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Edited by an agent without a pause, two of them stand before their turn and have never read each other. One goes behind the other."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    for rev, names in enumerate((["birch", "fir"], ["hazel", "cedar"], ["fir"]), 1):
        edit(k, *names, rev=rev), ask(k)
    k._active_coding_runners.clear()
    server.read.clear()
    quiet(k)
    done = [name_of(h, k) for h, _ in server.read]
    assert sorted(done) == sorted(set(done)) and not k._front_waiting and not any(k._repairs.values()), done
    ask(k)
    right(k, server)
    assert not texts_sent(server)
    k.close()


def test_a_file_that_is_much_like_one_that_waits_goes_as_text(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """fir cannot read cedar now, which still remembers an old line. Two such files that do not know each other are mixed up."""
    monkeypatch.setitem(globals(), "COMMON", 8)
    k = make(tmp_path, server)
    fill(k, server)
    k.update_studio_config({"after_edit": "off"})
    edit(k, "birch", "fir")
    for _ in range(2):
        ask(k)
        assert texts_sent(server) == ["fir"] and not server.behind
    quiet(k), ask(k)
    assert texts_sent(server) == [] and [n for n, _ in stored(k, server)].count("fir") == 1
    k.close()


def test_after_a_restart_the_pieces_are_used_again(tmp_path: Path, server: Engine) -> None:
    k = make(tmp_path, server)
    fill(k, server)
    edit(k, "birch", "fir"), ask(k), quiet(k), ask(k)
    tid, used = k.active_thread_id, server.in_use()
    k._persist_thread_context(tid)
    kept = {h: b for h, b in server.bricks.items()}
    k.close()
    server.bricks.update(kept)  # as after a kill: nobody took them off
    server.read.clear()
    k = make(tmp_path, server)
    try:
        k.adapter.look_for_old_bricks()
        k.select_thread(tid)
        ask(k)
        assert server.in_use() == used and not server.read
    finally:
        k.close()


def test_when_the_server_has_lost_everything_it_reads_one_text(k: StudioKernel, server: Engine) -> None:
    edit(k, "birch", "fir"), ask(k), quiet(k), ask(k)
    server.bricks.clear(), server.ends.clear(), server.behind.clear()
    ask(k), quiet(k), ask(k)
    right(k, server)
    assert not server.behind and server.front_read <= 64 * 20 and all(not r.get("joined") for r in k._fronts.recs.values())


def test_switched_off_again(k: StudioKernel, server: Engine) -> None:
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    server.read.clear(), server.behind.clear()
    k.update_studio_config({"store_behind": "off"})
    ask(k), quiet(k)
    assert not server.read  # what is stored stays as it is
    server.bricks.pop(brick(k, "maple")["helios_brick_id"])  # but what has to be stored again is stored as ever
    ask(k), quiet(k)
    assert [name_of(h, k) for h, _ in server.read] == ["maple"] and not server.behind
    edit(k, "birch", "larch"), ask(k), quiet(k), ask(k)
    right(k, server)
    assert not server.behind and all(not k._fronts.recs[brick(k, n)["id"]].get("joined") for n in NAMES)


def test_two_kvdecks_on_one_server(tmp_path: Path, server: Engine) -> None:
    """Each may take off its own pieces. Pieces of the same name hold the same."""
    one, two = make(tmp_path, server), make(tmp_path, server, state="other")
    try:
        fill(one, server), fill(two, server)
        for rev, names in enumerate((["birch", "fir"], ["ash"], ["maple", "cedar"]), 1):
            edit(one, *names, rev=rev)
            for k in (one, two, one):
                ask(k), quiet(k), ask(k)
                right(k, server)
        edit(one, "elm", rev=9)
        ask(two), quiet(two), two.close()
        ask(one), quiet(one), ask(one)
        right(one, server)
    finally:
        one.close(), two.close()


def test_two_conversations(k: StudioKernel, server: Engine) -> None:
    first = k.active_thread_id
    k._persist_thread_context(first)
    second = str(k.create_thread(title="another")["id"])
    k.select_thread(second)
    for n in NAMES[2:6]:
        if not any(b.get("file") == f"{n}.md" for b in k.active_bricks):
            k.mount_file(f"{n}.md")
    edit(k, "cedar", "fir"), ask(k), quiet(k), ask(k)
    right(k, server)
    k._persist_thread_context(second)
    k.select_thread(first)
    ask(k), quiet(k), ask(k)
    right(k, server)
    assert sorted(str(b["file"])[:-3] for b in k.active_bricks if b.get("file")) == NAMES


def test_it_is_on_and_off_means_as_before(tmp_path: Path, server: Engine) -> None:
    field = next(f for f in CONFIG_FIELDS if f.key == "store_behind")
    assert field.default == "on" and field.choices == ("on", "off") and "not" not in field.label
    assert "689 of 768" in field.description and "696" in field.description, "the price is said"
    k = make(tmp_path, server, "off")
    fill(k, server)
    a_day(k, server)
    assert not any("behind_brick_ids" in b for _, b in server.sent)
    k.close()


@pytest.mark.parametrize("page", ["studio/config_reflection_ui.js", "studio_v2/modules/settings_modal.js"])
def test_both_pages_show_the_setting(page: str) -> None:
    text = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
    assert '"store_behind"' in text


# --- whatever happens ----------------------------------------------------------------------------------------


def names_are_true(monkeypatch: pytest.MonkeyPatch) -> None:
    """A piece that is to be stored behind others now names these as they are now: with all that they have read."""
    real = bf.FrontStore.plan

    def plan(self: bf.FrontStore, bricks: Any, body: Any, *a: Any, **kw: Any) -> Any:
        made = real(self, bricks, body, *a, **kw)
        for i, (front, rec) in made.items():
            if rec.get("joined") and not kw["held"](i, front):
                assert [made[p["id"]][1]["front"] for p in rec["files"]] == rec["joined"], i
                read = {p["sha"] for p in bf.all_read(rec)}
                assert all(q["sha"] in read for p in rec["files"] for q in bf.all_read(made[p["id"]][1]) if not bf.is_note(q)), i
        return made

    monkeypatch.setattr(bf.FrontStore, "plan", plan)


def test_a_piece_in_front_that_gets_a_new_front_itself(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """pine is stored again in the quiet time, and at the same moment rowan is edited, which stands behind it."""
    through_a_piece(k, server)
    names_are_true(monkeypatch)
    server.behind.clear()
    edit(k, "rowan", rev=2)
    k.read_changed_files()
    monkeypatch.setattr(bf.FrontStore, "stale", lambda self, bodies: [brick(k, "pine")["id"]])
    k._repair_front([brick(k, "pine")["id"]])
    monkeypatch.undo()
    assert [n for n, _ in stored(k, server)] == ["pine", "rowan"]


@pytest.mark.parametrize("seed, common, full", [(n, 0, False) for n in range(12)] + [(n, 8, False) for n in range(20, 32)] + [(n, 8 * (n % 2), True) for n in range(40, 52)])
def test_whatever_happens(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch, seed: int, common: int, full: bool) -> None:
    """Edits, files that come, go and are hidden, a server that lets go of text or loses pieces, questions and quiet times in any order.
    `full`: and now and then it has no room to join pieces."""
    monkeypatch.setitem(globals(), "COMMON", common)
    monkeypatch.setattr(bf, "MOST_DEEP", most := (2, 4, bf.MOST_DEEP)[seed % 3])
    monkeypatch.setattr(bf, "REPAIR_WINDOW", 0.0)  # nobody rests, so a file that is stored again and again is seen
    r, k = random.Random(seed), make(tmp_path, server)
    names_are_true(monkeypatch)
    try:
        fill(k, server)
        hidden: set[str] = set()
        out: dict[str, str] = {}
        for step in range(14):
            here = [str(b["file"])[:-3] for b in k.active_bricks if b.get("file")]
            do = r.choice(["edit", "edit", "edit", "more", "out", "in", "hide", "cache", "lost", "ask", "ask"])
            agents = r.random() < 0.3  # an agent is at work, so nobody waits
            k._active_coding_runners.update({"run": object()} if agents else {})  # type: ignore[dict-item]
            if do == "edit":
                edit(k, *r.sample(here, min(len(here), r.choice([1, 1, 2, 3]))), rev=step + 1)
            elif do == "more":
                with (k.workspace_root / f"{(n := r.choice(here))}.md").open("a", encoding="utf-8") as f:
                    f.write(f"{n} says one thing more in step {step}.\n")
            elif do == "out" and len(here) > 4:
                out[n] = brick(k, n := r.choice(here))["id"]
                k.evict_brick(out[n])
            elif do == "in" and out:
                k.mount_entity(out.pop(r.choice(sorted(out))), tier="T1")
            elif do == "hide" and len(hidden) < 2 and len(here) > 4:
                hidden.add(r.choice(here))
                k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": [f"{n}.md" for n in hidden]},
                                           headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
            elif do == "cache":
                server.ends.clear()
            elif do == "lost" and server.bricks:
                server.bricks.pop(r.choice(sorted(server.bricks)))
            if full:
                server.room = r.choice([None, 3, -1])
            assert not errors(k), (seed, step)
            depths(k, server), k._active_coding_runners.clear()
            if r.random() < 0.6:
                quiet(k), ask(k)
                assert server.room is not None or max(depths(k, server).values(), default=0) <= most
            for n in hidden:
                assert not lines_in(server, n) and f"### FILE: {n}.md" not in server.said[-1], (seed, step, n)
        server.room = None
        ask(k), quiet(k), ask(k)
        assert max(depths(k, server).values(), default=0) <= most
        for b in [b for b in k.active_bricks if b.get("file") and str(b["file"])[:-3] not in hidden]:
            own = f"{str(b['file'])[:-3]} says"
            now = {x for x in (k.workspace_root / b["file"]).read_text(encoding="utf-8").split("\n") if x.startswith(own)}
            assert lines_in(server, str(b["file"])[:-3]) == now, (seed, b["file"])
        assert not texts_sent(server) and not k._front_waiting and not k._stale_fronts()
        if common:  # files that are much alike have read each other, one way or the other
            seen = {name_of(h, k): server.seen[h] for h in server.in_use()}
            here = [str(b["file"])[:-3] for b in k.active_bricks if b.get("file") and str(b["file"])[:-3] in seen]
            assert not [(a, b) for a in here for b in here if a < b and f"{a} says sentence 1 of its own." not in seen[b] and f"{b} says sentence 1 of its own." not in seen[a]]
    finally:
        k.close()


def brick_id_of(name: str) -> str:
    return f"ent_{name}_md"


def record(k: StudioKernel, name: str) -> dict[str, Any]:
    return k._fronts.recs[brick_id_of(name)]


def hide(k: StudioKernel, name: str) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": [f"{name}.md"]},
                               headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def elsewhere(server: Engine, monkeypatch: pytest.MonkeyPatch, comes_back: bool = True) -> dict[str, dict[str, Any]]:
    """The server says of these pieces that they lie in memory, or came back without their state, until they are stored again."""
    state: dict[str, dict[str, Any]] = {}
    get, real = HeliosAdapter._get_json, server.post

    def listed(self: HeliosAdapter, path: str, *a: Any, **kw: Any) -> tuple[int, Any]:
        st, said = get(self, path, *a, **kw)
        if path == "/v1/kv/bricks" and st == 200:
            for row in said["bricks"]:
                row.update(state.get(row["brick_id"], {}))
        return st, said

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/offload":
            state.update({h: {"tier": "ram", "state_stripped": bool(body.get("strip_state"))} for h in body["brick_ids"]})
            return 200, {"offloaded": body["brick_ids"]}
        if path == "/v1/kv/reload":
            if not comes_back:
                return 409, {"error": "no room to bring it back"}
            for h in body["brick_ids"]:
                state.setdefault(h, {})["tier"] = "vram"
            return 200, {"reloaded": body["brick_ids"]}
        if path == "/v1/kv/extract" and "body_text" in body:
            state.pop(body["brick_id"], None)
        return real(path, body, timeout)

    monkeypatch.setattr(HeliosAdapter, "_get_json", listed)
    monkeypatch.setattr(server, "post", post)
    return state


def errors(k: StudioKernel) -> list[Any]:
    return [e[1] for e in k.stream_chat("What?", enable_tools=False, context_mode="kv_os", allow_native_bricks=True) if e[0] == "error"]


@pytest.mark.parametrize("what", ["stripped", "ram"])
def test_a_piece_is_lost_after_a_file_in_its_front_was_taken_out(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    """It cannot be stored behind the same pieces again. Every question failed until KVDeck was started anew."""
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    k.evict_brick(brick(k, "ash")["id"]), ask(k), quiet(k), ask(k)
    rec, hazel = record(k, "hazel"), brick(k, "hazel")["helios_brick_id"]
    assert rec["joined"] and brick_id_of("ash") in [p["id"] for p in rec["files"]], "else this shows nothing"
    elsewhere(server, monkeypatch, comes_back=False)[hazel] = {"state_stripped": True} if what == "stripped" else {"tier": "ram"}
    refused, made = [], adapters.BehindRefused.__init__
    monkeypatch.setattr(adapters.BehindRefused, "__init__", lambda e, *a: (refused.append(a), made(e, *a))[1])
    assert not errors(k)
    assert len(refused) == (what == "ram"), "whether it comes back from memory shows only when it is tried, and once is enough"
    for _ in range(2):
        assert not errors(k)
        quiet(k)
    rec = record(k, "hazel")
    assert brick(k, "hazel")["helios_brick_id"] in server.bricks
    assert not rec.get("joined") or brick_id_of("ash") not in [p["id"] for p in rec["files"]]


def test_into_memory_while_it_is_short_and_back(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same with nothing but what a person does in one window."""
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    elsewhere(server, monkeypatch)
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: False)
    hazel = brick(k, "hazel")["id"]
    assert k.apply_ids("offload", [hazel], target="ram")["ok"] and not errors(k)
    k.evict_brick(brick(k, "ash")["id"])
    assert not errors(k)
    quiet(k), k.mount_entity(hazel, tier="T1")
    assert not errors(k)
    quiet(k)
    assert not errors(k)


@pytest.mark.parametrize("how", ["stripped", "ram", "gone"])
def test_a_lost_piece_is_not_stored_under_its_old_name_behind_other_pieces(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """No file of its front is missing, but one has another front by now and has read a file more. The record would not have named it."""
    k = make(tmp_path, server)
    fill(k, server)
    for n in ("oak", "pine", "rowan"):
        k.mount_file(new_file(k, n))
    settle(k, server)
    oak = brick(k, "oak")["id"]
    k.evict_brick(oak), ask(k)
    for n in ("ash", "birch", "cedar"):
        with (k.workspace_root / f"{n}.md").open("a", encoding="utf-8") as f:
            f.write(f"{n} says one thing more.\n")
        ask(k)
    quiet(k), ask(k)
    k.mount_file(new_file(k, "sorrel")), ask(k), quiet(k), ask(k)
    k.mount_entity(oak, tier="T1"), ask(k), quiet(k), ask(k)
    rec, sorrel = record(k, "sorrel"), brick(k, "sorrel")["helios_brick_id"]
    now = [k._fronts.recs[p["id"]]["front"] for p in rec["files"]]
    assert rec["joined"] and now != rec["joined"] and not any(p.get("file") == "oak.md" for p in bf.all_read(rec)), "else this shows nothing"
    state = elsewhere(server, monkeypatch, comes_back=False)
    if how == "gone":
        real, left = server.post, [sorrel]

        def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
            if path == "/v1/kv/mount" and left:
                server.bricks.pop(left.pop())
                return 400, {"error": f"unknown brick_id {sorrel!r}"}
            return real(path, body, timeout)

        monkeypatch.setattr(server, "post", post)
        k._last_sync_fast_key = None
        k.sync_kv()
        assert not left
    else:
        state[sorrel] = {"state_stripped": True} if how == "stripped" else {"tier": "ram"}
    assert not errors(k)
    for b in k.active_bricks:  # what every piece has read stands in its record
        if (b.get("file") or "oak.md") != "oak.md" and "oak says sentence 1 of its own." in server.seen[b["helios_brick_id"]]:
            assert any(p.get("file") == "oak.md" for p in bf.all_read(k._fronts.recs[b["id"]])), b["file"]
    hide(k, "oak")
    for _ in range(2):
        ask(k)
        assert not {name_of(h, k) for h in server.in_use() if "oak says sentence 1 of its own." in server.seen[h]}
        quiet(k)
    k.close()


@pytest.mark.parametrize("why", ["each time", "no answer"])
def test_whatever_goes_wrong_with_pieces_a_question_is_answered(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    """Also if the deck changes with every refusal, so that KVDeck tries it with pieces again."""
    edit(k, "elm")
    ask(k)
    real, came = server.post, []

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and body.get("behind_brick_ids") and "body_text" in body:
            came.append(body["brick_id"])
            return (503, {"error": "timed out"}) if why == "no answer" else (400, {"error": "no"})
        return real(path, body, timeout)

    monkeypatch.setattr(server, "post", post)
    monkeypatch.setattr(StudioKernel, "_no_pieces_until", property(lambda s: -1, lambda s, v: None), raising=False)
    k._active_coding_runners["run"] = object()  # so that an edited file is stored at once
    edit(k, "hazel", "larch", rev=3)
    assert not errors(k) and came and len(came) <= max(3, len(NAMES) + 1) + 1
    assert not [i for i in map(brick_id_of, ("hazel", "larch")) if k._fronts.recs[i].get("joined")]
    k._active_coding_runners.clear()


def test_it_ends_even_if_a_refused_piece_is_planned_again_and_again(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """As if KVDeck believed the piece to be there, and could not forget its record."""
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    k.evict_brick(brick(k, "ash")["id"]), ask(k), quiet(k), ask(k)
    assert record(k, "hazel")["joined"], "else this shows nothing"
    elsewhere(server, monkeypatch, comes_back=False)[brick(k, "hazel")["helios_brick_id"]] = {"tier": "ram"}
    monkeypatch.setattr(HeliosAdapter, "holds", lambda self, *a, **kw: True)
    monkeypatch.setattr(bf.FrontStore, "drop_version", lambda self, *a: None)
    refused, made = [], adapters.BehindRefused.__init__
    monkeypatch.setattr(adapters.BehindRefused, "__init__", lambda e, *a: (refused.append(a), made(e, *a))[1])
    assert not errors(k) and 3 < len(refused) <= len(NAMES) + 1


def test_nothing_is_stored_behind_a_piece_that_has_read_a_note(tmp_path: Path, server: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """A note names and quotes another file, and is not true any more once that one is renewed. What stood behind the piece would have read it."""
    k, shared = make(tmp_path, server, names=NAMES[:4]), "This one line stands in ash and in the oak.\n"
    (k.workspace_root / "ash.md").write_text(text_of("ash") + shared, encoding="utf-8")
    for n in NAMES[:3]:
        k.mount_file(f"{n}.md")
    settle(k, server)
    (k.workspace_root / "oak.md").write_text(text_of("oak") + shared, encoding="utf-8")
    k.mount_file("oak.md")
    settle(k, server)
    k.update_studio_config({"after_edit": "note"})
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)
    (k.workspace_root / "ash.md").write_text(text_of("ash"), encoding="utf-8")
    ask(k)
    k.mount_file(new_file(k, "pine")), ask(k)
    rec = record(k, "pine")
    assert [p["id"] for p in record(k, "ash")["files"]] == [bf.NOTE + brick_id_of("oak")], "else this shows nothing"
    assert not (rec.get("joined") and brick_id_of("ash") in [p["id"] for p in rec["files"]])
    assert not [p for p in bf.all_read(rec) if bf.is_note(p)]
    hide(k, "oak")
    ask(k)
    assert not [h for h in server.in_use() if any("oak.md" in line for line in server.seen[h])]
    k.close()
