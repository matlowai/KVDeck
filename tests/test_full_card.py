"""When the card is full, KVDeck makes room by itself, says so in one line with Undo, and files that are needed come back.

CPU only. The real kernel and the real client run against a pretended server with a limited number of pages. It refuses when
they are used up, deletes files in the computer's memory when that runs short, and others fill it meanwhile.
"""
from __future__ import annotations

import contextlib
import io
import json
import threading
import urllib.error
from pathlib import Path
from typing import Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import adapters, full_card
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import BUSY, FULL
from test_parked_files import GIB, Server as Memory

NAMES = [f"tree{i:02d}.py" for i in range(8)]
FILE = 40  # pages of a file, and as many for its state


class Server(Memory):
    """Flare's memory, and a card with a limited number of pages."""

    def __init__(self, meminfo: Path) -> None:
        self.pages, self.others, self.asked, self.said, self.stolen, self.tells = 100_000, 0, 0, [], None, True
        super().__init__(meminfo)

    def used(self) -> int:
        return self.others + sum(2 * FILE for b in self.held.values() if b["tier"] == "vram")

    def metrics(self) -> dict:
        self.asked += 1
        if not self.tells:
            return {}
        on = sum(b["tier"] == "vram" for b in self.held.values())
        return {
            "flare_total_kv_pages": self.pages, "flare_free_kv_pages": self.pages - self.used(), "flare_kv_page_tokens": 64,
            "flare_cached_kv_pages_idle": 0, "flare_snapshot_capacity": 494, "flare_free_snapshots": 494 - on,
            "flare_snapshot_backing_pages": FILE * on,
        }

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        new = 0
        if path == "/v1/kv/extract":
            new = body["brick_id"] not in self.held
        elif path == "/v1/kv/reload":
            new = sum(self.held.get(h, {}).get("tier") == "ram" for h in body["brick_ids"])
        if new and self.used() + 2 * FILE * new > self.pages:
            raise ServerBusyError()
        code, said = super().post(path, body, timeout)
        if path == "/v1/kv/extract":
            size = {"n_tokens": 64 * FILE, "n_pages": FILE}
            self.held[body["brick_id"]].update(size)
            said = {**said, **size}
        return code, said

    def answer(self, *a, brick_ids=None, messages=(), **kw) -> Iterator[dict]:
        self.said.append({"bricks": list(brick_ids or []), "messages": [dict(m) for m in messages]})
        if self.stolen:
            step, self.stolen = self.stolen, None
            step()
        for h in brick_ids or []:
            if self.held.get(h, {}).get("tier") != "vram":
                raise urllib.error.HTTPError("u", 409, "in memory", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
        if self.used() + FILE * len(brick_ids or []) > self.pages:
            raise ServerBusyError()
        self.joined.append(list(brick_ids or []))
        if self.steps:
            name, args = self.steps.pop(0)
            yield {"type": "content", "delta": "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"}
        else:
            yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    ws, st = tmp_path / "ws", tmp_path / "state"
    ws.mkdir()
    for n in NAMES:
        text = "".join(f"{n[:-3]}_leaf_{i:03d} = {i}  # it grows by the river\n" for i in range(250))
        (ws / n).write_text(text[: FILE * 256], encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, ad = Server(tmp_path / "meminfo"), HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
    kernel = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
    kernel.server = server  # type: ignore[attr-defined]
    kernel.ids = {n: kernel.mount_file(n)["brick"]["id"] for n in NAMES}  # type: ignore[attr-defined]
    list(kernel.stream_chat("hello", context_mode="kv_os"))  # from here on every brick has the model's name
    yield kernel
    kernel.close()


def loaded(k: StudioKernel) -> list[str]:
    return sorted(b["file"] for b in k.active_bricks if b.get("file"))


def aside(k: StudioKernel) -> list[str]:
    return sorted(b["file"] for b in k.vault_bricks.values() if b.get("aside"))


def ask(k: StudioKernel, text: str = "hello", **more) -> list[tuple[str, dict]]:
    return list(k.stream_chat(text, context_mode="kv_os", **more))


def lines(events: list[tuple[str, dict]]) -> list[str]:
    return [p["text"] for e, p in events if e == "card_full"]


def short_of(k: StudioKernel, files: int) -> None:
    """Others fill the card, until so many files have to go for the next question to fit."""
    k.adapter.let_go(k, [*k._parked.values(), *k._spares])
    k._parked, k._spares = {}, {}
    room = full_card.Room(k.server.metrics())
    want = room.for_bricks(k._files_on_card()) + room.for_answer(262_144)
    k.server.others += room.free - want + files * 2 * FILE - FILE // 2  # a file that others stand behind frees its copy and its state


def everything_sent(k: StudioKernel) -> str:
    return json.dumps(k.server.said[-1]["messages"])


def test_with_room_nothing_changes_and_nothing_more_is_asked(k, monkeypatch) -> None:
    ask(k)
    asked = []
    for real in (True, False, True, False):
        with monkeypatch.context() as m:
            if not real:
                m.setattr(k, "room_for_question", lambda *a, **kw: contextlib.nullcontext())
                m.setattr(k, "_opened", lambda stream, **kw: stream)
            k.server.asked = 0
            events = ask(k, "what does tree03.py do?")
            asked.append((k.server.asked, k.server.said[-1]["bricks"]))
            assert not lines(events) and "PUT ASIDE" not in everything_sent(k)
    assert asked == [asked[0]] * 4 and loaded(k) == NAMES and not k.room_told


def test_the_longest_unused_leave_and_one_line_says_so(k) -> None:
    ask(k, "what does tree00.py do?")
    short_of(k, 2)
    heard = []
    k.emit = lambda e, d, *a, emit=k.emit, **kw: (heard.append((e, d)) if e == "card_full" else None, emit(e, d, *a, **kw))[1]
    events = ask(k)
    assert aside(k) == ["tree01.py", "tree02.py"]  # tree00 was asked for
    assert lines(events) == ["Card full: 2 files you have not used for a while were moved to the computer's memory."]
    assert [e for e, _ in events].count("error") == 0 and [d["undo_event_id"] for _, d in heard] == [k.undo_stack[-1]["id"]]
    assert "tree" not in json.dumps(heard)
    said = everything_sent(k)
    assert full_card.PUT_ASIDE + "tree01.py; tree02.py" in said and "TAKEN_OUT" not in said
    assert {k.server.held[h]["tier"] for h in k._in_memory} == {"ram"} and not any(k.server.held[h]["state_stripped"] for h in k._in_memory)
    assert not lines(ask(k)) and aside(k) == ["tree01.py", "tree02.py"]  # it fits now


def test_what_nobody_misses_leaves_first(k) -> None:
    k.evict_brick(k.ids["tree07.py"])
    assert k._parked
    room = full_card.Room(k.server.metrics())
    k.server.others = room.free - room.for_bricks(k._files_on_card()) - room.for_answer(262_144) + 1  # one page too few
    assert not lines(ask(k)) and not k._parked and loaded(k) == NAMES[:7]


def test_a_named_file_comes_back_as_the_same_brick(k) -> None:
    short_of(k, 2)
    ask(k)
    h = k.vault_bricks[k.ids["tree00.py"]]["helios_brick_id"]
    assert aside(k) == ["tree00.py", "tree01.py"]
    k.server.log.clear()
    ask(k, "And what does tree00.py do?")
    assert "tree00.py" in loaded(k) and h in k.server.joined[-1] and ("back", h) in k.server.log and "tree00.py" not in aside(k)
    assert not [x for x in k.server.log if x == ("compile", h)]


def test_a_file_that_a_tool_reads_comes_back(k) -> None:
    short_of(k, 2)
    ask(k)
    assert "tree00.py" in aside(k)
    k.server.steps = [("mem.search", {"query": "tree00_leaf"})]
    k.dispatch_tool_call = lambda name, args, **kw: {"ok": True, "tool_name": name, "result": {"hits": [{"path": "tree00.py", "score": 1}]}}
    ask(k, "who grows?")
    assert "tree00.py" in loaded(k)


def test_what_is_pinned_edited_or_asked_for_never_leaves(k) -> None:
    k.pin_brick(k.ids["tree00.py"])
    (k.workspace_root / "tree01.py").write_text("tree01_leaf = 2  # changed\n" * 380, encoding="utf-8")
    k.read_changed_files()
    k.server.others = k.server.pages  # no room at all
    events_text = ""
    try:
        events_text = json.dumps(ask(k, "tell me about tree02.py"))
    except ServerBusyError as e:
        events_text = str(e)
    assert {"tree00.py", "tree02.py"} <= set(loaded(k)) and len(loaded(k)) <= 3
    assert "graphics card is full" in events_text and "1 pinned" in events_text and "GiB are free" in events_text and "unpin" in events_text


def test_the_file_edited_last_stays(k) -> None:
    (k.workspace_root / "tree00.py").write_text("tree00_leaf = 2  # changed\n" * 380, encoding="utf-8")
    k.read_changed_files()
    k.sync_kv(skip_mount=True)
    short_of(k, 7)
    ask(k)
    assert loaded(k) == ["tree00.py"]


def test_undo_brings_them_back_and_they_stay(k) -> None:
    short_of(k, 2)
    line = next(p for e, p in ask(k) if e == "card_full")
    assert k.undo_event(line["undo_event_id"])["ok"]
    assert {"tree00.py", "tree01.py"} <= set(loaded(k))
    ask(k)
    assert {"tree00.py", "tree01.py"} <= set(loaded(k)) and set(aside(k)) & set(NAMES[2:])


def test_no_room_in_memory_they_are_read_again_when_needed(k) -> None:
    k.server.free = 14 * GIB
    k.server.say()
    short_of(k, 1)
    events = ask(k)
    assert "will be read again when needed" in lines(events)[0] and not [x for x in k.server.log if x[0] == "out"]
    assert k.vault_bricks[k.ids["tree00.py"]]["residency"] == "TEXT_ONLY" and k.server.used() - k.server.others <= 2 * FILE * 9
    k.server.others = 0
    ask(k, "tree00.py please")
    assert k._active_helios_ids[k.ids["tree00.py"]] in k.server.joined[-1]


def test_a_file_that_the_server_lost_is_compiled(k) -> None:
    short_of(k, 1)
    ask(k)
    k.server.held = {h: b for h, b in k.server.held.items() if b["tier"] == "vram"}
    k.server.others = 0
    ask(k, "tree00.py please")
    assert k._active_helios_ids[k.ids["tree00.py"]] in k.server.joined[-1]


def test_others_fill_the_card_after_the_look(k) -> None:
    def fill() -> None:
        k.server.others = k.server.pages - (k.server.used() - k.server.others) - 9 * FILE + 1
    k.server.stolen = fill
    k.server.said.clear()
    events = ask(k)
    assert lines(events) and [p["delta"] for e, p in events if e == "content"] == ["ok"]
    assert len(k.server.said) == 2 and full_card.PUT_ASIDE in everything_sent(k)


def test_a_brick_that_another_question_moved_away_is_not_asked_for_again(k) -> None:
    k.server.stolen = lambda: k._put_aside(k.adapter, [b for b in k.active_bricks if b.get("file") == "tree05.py"])
    events = ask(k)
    assert [p["delta"] for e, p in events if e == "content"] == ["ok"] and aside(k) == ["tree05.py"]


def test_loading_a_file_onto_a_full_card_makes_room(k) -> None:
    (k.workspace_root / "new.py").write_text("new_leaf = 1  # it grows by the river\n" * 270, encoding="utf-8")
    k.server.others = k.server.pages - (k.server.used() - k.server.others)
    res = k.mount_file("new.py")
    assert "error" not in res["sync"] and "new.py" in loaded(k) and aside(k)


@pytest.mark.parametrize("rule", ["hidden", "forgotten"])
def test_hidden_and_forgotten_files_do_not_come_back(k, rule) -> None:
    short_of(k, 2)
    line = next(p for e, p in ask(k) if e == "card_full")
    if rule == "hidden":
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["tree00.py"]},
                                   headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    else:
        k.forget_brick(k.ids["tree00.py"])
    k.server.others = 0
    ask(k, "what does tree00.py do?")
    sent = k.server.said[-1]
    told = [m["content"] for m in sent["messages"] if full_card.PUT_ASIDE in str(m["content"])]
    assert not any("tree00.py" in t.split(full_card.PUT_ASIDE)[1].split("\n")[0] for t in told)
    assert k._active_helios_ids.get(k.ids["tree00.py"]) not in sent["bricks"]
    k.undo_event(line["undo_event_id"])
    ask(k)
    assert k._active_helios_ids.get(k.ids["tree00.py"], "none") not in k.server.said[-1]["bricks"]


def test_a_cut_stays_cut_when_the_file_comes_back(k) -> None:
    assert k.excise_brick_range(k.ids["tree00.py"], 0, 20)["ok"]
    ask(k)
    k._put_aside(k.adapter, [b for b in k.active_bricks if b.get("file") == "tree00.py"])
    k.server.others = 0
    ask(k, "what does tree00.py do?")
    b = next(b for b in k.active_bricks if b.get("file") == "tree00.py")
    assert "tree00_leaf_000 =" not in b["content"] and "tree00_leaf_001 = 1" in b["content"]


def test_chats_at_once_do_not_take_each_others_files(k) -> None:
    short_of(k, 5)
    ask(k, "tree00.py and tree01.py?")
    got: dict[str, list] = {}

    def chat(name: str) -> None:
        got[name] = [ask(k, f"what does {name} do?", thread_id=f"t_{name}") for _ in range(4)]

    names = ("tree02.py", "tree03.py", "tree00.py")
    threads = [threading.Thread(target=chat, args=(n,)) for n in names]
    [t.start() for t in threads], [t.join(60) for t in threads]
    assert set(got) == set(names)
    for name, runs in got.items():
        assert all(name in [m["file"] for m in p["brick_meta"]] for r in runs for e, p in r if e == "mount"), name
        assert len(runs) == 4 and all([p["delta"] for e, p in r if e == "content"] == ["ok"] for r in runs), name
    assert not k._needed_now


def test_files_do_not_push_each_other_out_within_a_question(k) -> None:
    short_of(k, 6)
    ask(k)
    k.server.log.clear()
    ask(k, "compare tree00.py with tree01.py")
    assert {"tree00.py", "tree01.py"} <= set(loaded(k))
    moves = [h for what, h in k.server.log if what == "out"]
    assert len(moves) == len(set(moves)) and not {h for what, h in k.server.log if what == "back"} & set(moves)


def test_a_server_that_does_not_say_is_left_alone(k) -> None:
    k.server.tells = False
    assert not lines(ask(k)) and loaded(k) == NAMES and not aside(k)


def test_the_agent_says_it_in_its_log_and_tells_the_model(k) -> None:
    list(k.run_coding_agent_turn("hello", auto_approve_writes=True))  # its own opening and packing
    n = len(loaded(k))
    k.server.stolen = lambda: setattr(k.server, "others", k.server.pages - (k.server.used() - k.server.others))
    events = list(k.run_coding_agent_turn("again", auto_approve_writes=True))
    told = [p for e, p in events if e == "context_relief" and p["action"] == "card_full"]
    assert not [p for e, p in events if e == "error"] and len(loaded(k)) < n
    assert [p["text"] for p in told] == [p["text"] for p in k.room_told] != [] and full_card.PUT_ASIDE in everything_sent(k)


def test_names_are_found_whole() -> None:
    files = ["src/a.py", "src/b/a.py", "data.py", "README.md"]
    assert full_card.named_in("see data.py.", files) == ["data.py"]
    assert full_card.named_in("a.py?", files) == ["src/a.py", "src/b/a.py"]
    assert full_card.named_in("what is in SRC/A.PY, readme.md", files) == ["src/a.py", "README.md"]
    assert full_card.named_in("mydata.py data.pyc data.py/x", files) == []


def test_a_small_card_does_not_keep_more_free_than_it_has() -> None:
    room = full_card.Room({"flare_free_kv_pages": 6_000, "flare_kv_page_tokens": 64, "flare_total_kv_pages": 6_000})
    assert room.for_answer(262_144) == 1_000


@pytest.fixture(params=[BUSY, FULL], ids=["older engine", "engine of December 25"])
def says(k, request, monkeypatch) -> None:
    """The refusal goes the whole way, as the server writes it."""
    def once(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        try:
            return k.server.post(path, body, timeout)
        except ServerBusyError:
            return 503, json.loads(request.param)

    monkeypatch.setattr(k.adapter, "_post", HeliosAdapter._post.__get__(k.adapter))
    monkeypatch.setattr(k.adapter, "_post_once", once)
    monkeypatch.setattr(adapters.time, "sleep", lambda s: None)


def test_the_servers_own_words_make_room(k, says) -> None:
    (k.workspace_root / "new.py").write_text("new_leaf = 1  # it grows by the river\n" * 270, encoding="utf-8")
    k.server.tells = False  # no numbers: only the refusal says it
    k.server.others = k.server.pages - (k.server.used() - k.server.others)
    k.mount_file("new.py")
    events = ask(k, "what does new.py do?")
    assert not [p for e, p in events if e == "error"] and [p["delta"] for e, p in events if e == "content"] == ["ok"]
    assert "new.py" in loaded(k) and aside(k)


def test_a_question_that_needs_more_than_fits_goes_on_with_what_fits(k, says) -> None:
    k.server.others = k.server.pages - 9 * FILE  # with its state and its copy a file takes three times its size
    events = ask(k, f"compare {', '.join(NAMES)}")
    assert not [p for e, p in events if e == "error"] and [p["delta"] for e, p in events if e == "content"] == ["ok"]
    assert 0 < len(loaded(k)) <= 3 and "this question needs more files than fit" in " ".join(lines(events))
    assert full_card.PUT_ASIDE in everything_sent(k)  # the model knows it too
    assert not k._too_much and len(k.server.log) < 60


def test_what_the_person_pinned_does_not_leave_for_it_and_the_person_hears_why(k, says) -> None:
    for n in NAMES:
        k.pin_brick(k.ids[n])
    k.server.others = k.server.pages
    said = ""
    try:
        said = json.dumps(ask(k, "compare tree00.py with tree01.py"))
    except ServerBusyError as e:
        said = str(e)
    assert "nothing more can be moved out of the way" in said and "8 pinned" in said and loaded(k) == NAMES


def test_no_file_leaves_a_full_card_only_to_store_another_one_in_a_better_place(k, says) -> None:
    k.evict_brick(k.ids["tree02.py"])  # the files behind it wait for a new front
    ask(k)
    k.server.others = k.server.pages - (k.server.used() - k.server.others)
    here = loaded(k)
    with k._lock:
        waiting = [k.ids[n] for n in here][3:]
        k._front_waiting = list(waiting)
    assert k._repair_front(waiting) == (None, None) and loaded(k) == here and not aside(k)


@pytest.mark.parametrize("server_says", [True, False])
def test_files_that_left_for_room_and_a_new_one_behind_their_text(k, server_says: bool) -> None:
    """A new file goes behind the text that was read last, though files of it had to leave the card. It loads, the answer comes,
    and when they come back nothing has to be stored twice."""
    k.adapter._last_model_id = "m"
    ask(k, "what does tree00.py do?")
    short_of(k, 2)
    ask(k)
    gone = aside(k)
    assert gone == ["tree01.py", "tree02.py"]
    k.server.tells = server_says  # else only a refusal tells that the card is full
    (k.workspace_root / "leaf.py").write_text("".join(f"leaf_{i:03d} = {i}  # it falls into the river\n" for i in range(250))[: FILE * 256], encoding="utf-8")
    k.ids["leaf.py"] = k.mount_file("leaf.py")["brick"]["id"]
    events = ask(k, "what does leaf.py do?")
    assert not [e for e, _ in events if e == "error"] and "leaf.py" in loaded(k)
    assert k._active_helios_ids[k.ids["leaf.py"]] in k.server.joined[-1]
    k.server.tells, k.server.others = True, 0
    k.server.log.clear()
    k.bring_back(aside(k))
    ask(k)
    assert not aside(k) and sorted(loaded(k)) == ["leaf.py", *NAMES] and not [what for what, _ in k.server.log if what == "compile"]


def test_room_is_made_for_a_question_that_ends_or_begins_to_wait_meanwhile(k, monkeypatch) -> None:
    """Its files were all that could leave. Between the look at them and their leaving the question itself is gone from the list."""
    short_of(k, 3)
    k._needed_now["q"] = set(k.ids.values())
    freed = full_card.Room.freed_by

    def meanwhile(self, *a, **kw):
        k._needed_now.pop("q", None)
        return freed(self, *a, **kw)

    monkeypatch.setattr(full_card.Room, "freed_by", meanwhile)
    assert k.make_room(refused=1) and aside(k)
