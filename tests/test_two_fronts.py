"""The chat and the coding agent each have their own stored copy of a file: the agent's list of tools stands in front of its files, the chat's sentence in front of the others.

CPU only. The real kernel and the real client against the pretended server of test_full_card.py, which has a limited number of pages. It remembers the text of
all that it holds, on the card and in the computer's memory.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import host_memory
from kvlink.front_message import FRONT_MESSAGE
from kvlink.studio import kept
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import AGENT_FRONT, STUDIO_SYS_PROMPT, StudioKernel

from test_full_card import FILE, Server, aside, lines, loaded
from test_kept_files import within

NAMES = [f"tree{i:02d}.py" for i in range(8)]
CHAT, AGENT = "chat", "agent"


class Reads(Server):
    """Knows what every brick was made of, and what each question was. One request after the other, as threads of KVDeck and the test itself look into its lists."""

    def __init__(self, meminfo: Path) -> None:
        self.turn = threading.RLock()
        self.made: dict[str, dict] = {}
        self.asked_for: list[dict] = []
        self.composed: list[str] = []
        self.also_on_disk: dict[str, bool] = {}
        self.away = False
        super().__init__(meminfo)

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if self.away and path == "/v1/kv/evict":
            return 503, {"error": "not now"}
        with self.turn:
            out = super().post(path, body, timeout)
            if path == "/v1/kv/evict":
                self.also_on_disk.update(dict.fromkeys(body["brick_ids"], bool(body.get("delete_files"))))
            if path == "/v1/kv/mount":
                self.composed = list(body["brick_ids"])  # its only checkpoint is "c"
            if path == "/v1/kv/extract":
                self.made[body["brick_id"]] = dict(body)
            return out

    def used(self) -> int:
        with self.turn:
            return super().used()

    def metrics(self) -> dict:
        with self.turn:
            return super().metrics()

    def bricks(self) -> dict:
        with self.turn:
            return super().bricks()

    def there(self) -> list[tuple[str, dict]]:
        """What it holds now: where, and what that was made of."""
        with self.turn:
            return [(b["tier"], self.made[h]) for h, b in self.held.items()]

    def answer(self, *a: Any, **kw: Any) -> Iterator[dict]:
        if ids := kw.get("brick_ids") or (self.composed if kw.get("checkpoint_id") else None):  # not the small ones, such as for the title of a conversation
            self.asked_for.append({**kw, "brick_ids": list(ids)})
        yield from super().answer(*a, **kw)

    def held_for(self, who: str) -> list[str]:
        """The files that are on this server for the chat or the agent."""
        front = AGENT_FRONT if who == AGENT else STUDIO_SYS_PROMPT
        rows = [r for _, r in self.there() if r.get("chat_prefix_system") == front]
        return sorted(n for r in rows for n in NAMES if r["body_text"].startswith(f"### FILE: {n}"))

    def texts(self) -> str:
        """Every text that a brick on this server was made from, wherever it is."""
        return "\n".join(f"{r.get('primer_text') or ''}{r['body_text']}" for _, r in self.there())


@pytest.fixture()
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., StudioKernel]]:
    """A KVDeck on the project; each has the server and the state folder of the ones before."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    ws, st, server, all_of_them = tmp_path / "ws", tmp_path / "state", Reads(tmp_path / "meminfo"), []
    ws.mkdir()
    for n in NAMES:
        (ws / n).write_text("".join(f"{n[:-3]}_leaf_{i:03d} = {i}  # it grows by the river\n" for i in range(250))[: FILE * 256], encoding="utf-8")

    def one(files: int = len(NAMES)) -> StudioKernel:
        ad = HeliosAdapter(base_url="http://127.0.0.1:9")
        ad._last_model_id = "m"
        for what, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
            monkeypatch.setattr(ad, what, does)
        monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
        k = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl", floor_path=tmp_path / "none.json"), state_dir=st)
        all_of_them.append(k)
        k.server = server  # type: ignore[attr-defined]
        if files:
            with k.defer_kv_sync():
                k.ids = {n: k.mount_file(n)["brick"]["id"] for n in NAMES[:files]}  # type: ignore[attr-defined]
        return k

    yield one
    for k in all_of_them:
        k.close()


@pytest.fixture()
def k(start: Any) -> StudioKernel:
    return start()


def ask(k: StudioKernel, who: str, text: str = "What does the river do?", steps: Any = (), **more: Any) -> list[tuple[str, dict]]:
    if who == CHAT:
        out = list(k.stream_chat(text, context_mode="kv_os", enable_tools=False, **more))
    else:
        k.server.steps = [*steps]  # type: ignore[attr-defined]
        out = list(k.run_coding_agent_turn(text, auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os", **more))
    assert not [p for e, p in out if e == "error"], out[-3:]
    return out


def stores(k: StudioKernel, act: Callable[[], Any]) -> list[str]:
    """The files that the server had to read for this. "names" is the list of names that stands before them."""
    k.server.log.clear()  # type: ignore[attr-defined]
    act()
    rows = [k.server.made[h] for what, h in k.server.log if what == "compile"]  # type: ignore[attr-defined]
    return sorted(next((n for n in NAMES if r["body_text"].startswith(f"### FILE: {n}")), "names") for r in rows)


def joined_for(k: StudioKernel) -> set[str]:
    """What stood in front of the files of the last question."""
    return {k.server.made[h].get("chat_prefix_system") for h in k.server.asked_for[-1]["brick_ids"]}  # type: ignore[attr-defined]


def both(k: StudioKernel, last: str) -> None:
    for who in ((AGENT, CHAT) if last == CHAT else (CHAT, AGENT)):
        ask(k, who)
    assert k.server.held_for(CHAT) == k.server.held_for(AGENT) == NAMES  # type: ignore[attr-defined]


def rest(k: StudioKernel) -> None:
    """From here on nothing of the quiet time comes in between by itself. It begins a second after an answer, and a slow computer is in the middle of a test then.
    What has begun already ends first."""
    k._refresh_when_idle = lambda: None  # type: ignore[method-assign]
    with k._lock:
        if k._front_timer is not None:
            k._front_timer.cancel()
            k._front_timer = None
    for t in threading.enumerate():
        if isinstance(t, threading.Timer) and getattr(t.function, "__self__", None) is k:
            t.join()


def quiet_time(k: StudioKernel) -> None:
    """It begins now, in this thread."""
    k._to_store = object()
    k._store_what_changed()


# -- each has its own, and nobody pays for the other


def test_each_asks_with_its_own_copies_and_finds_them_again(k: StudioKernel) -> None:
    assert stores(k, lambda: ask(k, CHAT)) == ["names", *NAMES] and joined_for(k) == {STUDIO_SYS_PROMPT}
    assert stores(k, lambda: ask(k, AGENT)) == ["names", *NAMES] and joined_for(k) == {AGENT_FRONT}
    for who, front in ((CHAT, STUDIO_SYS_PROMPT), (AGENT, AGENT_FRONT), (AGENT, AGENT_FRONT), (CHAT, STUDIO_SYS_PROMPT)):
        assert stores(k, lambda: ask(k, who)) == [] and joined_for(k) == {front}
    assert loaded(k) == NAMES and not aside(k)


@pytest.mark.parametrize("who", [CHAT, AGENT])
def test_who_uses_one_of_them_stores_nothing_for_the_other(k: StudioKernel, who: str) -> None:
    ask(k, who)
    (k.workspace_root / NAMES[3]).write_text("tree03_new = 1\n" * 400, encoding="utf-8")
    ask(k, who)
    k.store_when_quiet(tell=False)
    assert within(20, lambda: not k._to_store and not k._syncs)  # the quiet time has stored what it wanted to
    assert k.server.held_for(AGENT if who == CHAT else CHAT) == [] and k.server.held_for(who) == NAMES  # type: ignore[attr-defined]


def test_the_chat_is_told_what_it_was_told_before(k: StudioKernel) -> None:
    ask(k, CHAT)
    alone = k.server.asked_for[-1]  # type: ignore[attr-defined]
    ask(k, AGENT)
    ask(k, CHAT, thread_id=k.create_thread("another")["id"])
    after = k.server.asked_for[-1]  # type: ignore[attr-defined]
    assert STUDIO_SYS_PROMPT == FRONT_MESSAGE and [m["content"] for m in alone["messages"]] == [m["content"] for m in after["messages"]]
    assert "coding agent" not in json.dumps(after["messages"]) and alone["brick_ids"] == after["brick_ids"]


def test_the_agent_hears_of_its_tools_once_and_in_front(k: StudioKernel) -> None:
    ask(k, AGENT, steps=[("list_files", {})])
    first, second = k.server.asked_for[-2:]  # type: ignore[attr-defined]
    said = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in (first, second)]
    assert said[0] == said[1] and said[0].startswith("### CODING AGENT TOOL PROTOCOL") and "<tools>" not in said[0]
    assert AGENT_FRONT.startswith(f"{FRONT_MESSAGE}\n\n# Tools\n") and all(f'"name": "{t["function"]["name"]}"' in AGENT_FRONT for t in first["tools"])


# -- the front stays the same


def test_the_front_of_the_agent_is_the_same_in_a_whole_run_after_settings_and_after_a_restart(start: Any) -> None:
    k = start()
    ask(k, AGENT, steps=[("list_files", {}), ("read_file", {"path": NAMES[1]}), ("run_command", {"command": "true", "timeout": 7}), ("write_file", {"path": NAMES[2], "content": "a = 1\n" * 400})])
    k.update_studio_config({"agent_commands": "ask", "default_max_tokens": 70_000} if "agent_commands" in k.config_store.snapshot()["values"] else {})
    ask(k, AGENT, max_rounds=3, timeout_s=50.0)
    for only in (frozenset({"read_file"}), frozenset()):
        ask(k, AGENT, only_tools=only)
    k.close()
    again = start(0)
    again.deck.wait(10) if again.deck else None
    ask(again, AGENT)
    fronts = {r["chat_prefix_system"] for r in list(k.server.made.values()) if "chat_prefix_system" in r}
    assert fronts == {AGENT_FRONT} and CodingAgentRunner(again, mode="kv_os").policy._own_front == AGENT_FRONT


def test_fewer_tools_are_named_behind_the_files_and_nothing_is_stored_again(k: StudioKernel) -> None:
    ask(k, AGENT)
    for only, line in ((frozenset({"read_file"}), "allows only these tools for this question: read_file."), (frozenset(), "switched off all tools")):
        assert stores(k, lambda: ask(k, AGENT, only_tools=only)) == []
        assert line in k.server.asked_for[-1]["messages"][1]["content"]  # type: ignore[attr-defined]


# -- what is stored before the next question is for the one that asked last


@pytest.mark.parametrize("who", ["a join", "the quiet time"])  # whichever comes first
@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_changed_file_is_renewed_for_the_last_one_and_for_the_other_when_it_asks(k: StudioKernel, last: str, who: str) -> None:
    both(k, last)
    rest(k)
    other = CHAT if last == AGENT else AGENT
    (k.workspace_root / NAMES[7]).write_text("tree07_new = 1\n" * 400, encoding="utf-8")
    k.read_saved_files({NAMES[7]})
    assert stores(k, lambda: k.sync_kv(skip_mount=True) if who == "a join" else quiet_time(k)) == [NAMES[7]]
    assert stores(k, lambda: quiet_time(k) if who == "a join" else k.sync_kv(skip_mount=True)) == []
    assert "tree07_new" in "".join(k.server.made[h]["body_text"] for h in k._active_helios_ids.values())  # type: ignore[attr-defined]
    assert k.server.held_for(last) == NAMES and k.server.held_for(other) == NAMES[:7]  # type: ignore[attr-defined]
    assert stores(k, lambda: ask(k, last)) == []
    assert stores(k, lambda: ask(k, other)) == [NAMES[7]]


def test_every_conversation_keeps_its_own_and_a_new_start_goes_on_with_the_last(start: Any) -> None:
    k = start()
    first = k.active_thread_id
    ask(k, AGENT)
    second = k.create_thread("talk")["id"]
    k.select_thread(second)
    ask(k, CHAT)
    k.select_thread(first)
    assert k._front_now() == AGENT_FRONT
    ask(k, AGENT)
    k.close()
    again = start(0)
    again.deck.wait(10) if again.deck else None
    assert again._front_now() == AGENT_FRONT


# -- a full card


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_where_only_one_copy_fits_the_other_one_leaves_and_no_file_does(k: StudioKernel, last: str) -> None:
    other = CHAT if last == AGENT else AGENT
    ask(k, other)
    room = k.card(k.server.metrics())  # type: ignore[attr-defined]
    need = room.for_bricks(k._files_on_card()) + room.for_answer(262_144)
    k.server.others = k.server.pages - k.server.used() - need - 2 * FILE  # type: ignore[attr-defined]  # what the first one has, room for a question, and one file more
    for who in (last, other, last):
        told = lines(ask(k, who))
        assert told == [] and not aside(k) and loaded(k) == NAMES, who
        assert k.server.held_for(who) == NAMES and joined_for(k) == {AGENT_FRONT if who == AGENT else STUDIO_SYS_PROMPT}  # type: ignore[attr-defined]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_the_copies_in_use_until_now_leave_too_where_a_second_set_has_no_place_at_all(k: StudioKernel, last: str) -> None:
    """A server that does not say how much is free, and refuses. The files were joined for the other one a moment ago."""
    other = CHAT if last == AGENT else AGENT
    ask(k, other)
    k.server.others = k.server.pages - k.server.used() - 13 * FILE  # type: ignore[attr-defined]  # a question lays 9 in line
    k.server.tells = False  # type: ignore[attr-defined]
    for who in (last, other):
        assert lines(ask(k, who)) == [] and not aside(k) and loaded(k) == NAMES, who
        assert k.server.held_for(who) == NAMES  # type: ignore[attr-defined]


def test_tags_of_the_tool_list_are_counted_as_the_server_stores_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its tokenizer reads `<tool_call>` as one token, and its storing as letters. Counted wrongly, no piece of the agent would fill whole pages."""
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    asked: list[str] = []
    monkeypatch.setattr(ad, "_count_tokens", lambda messages=None, prompt=None, **kw: asked.append(prompt or messages[0]["content"]) or [*map(ord, prompt or messages[0]["content"] + "hello")])
    ad._fit_pages("### FILE: a.py\na = 1\n", AGENT_FRONT)
    assert "<tool_call>" in AGENT_FRONT and len(asked) > 2 and not [t for t in asked if "<tool_call>" in t]


def test_what_nobody_asks_for_leaves_before_a_file_that_was_taken_out(k: StudioKernel) -> None:
    both(k, CHAT)
    k.evict_brick(k.ids[NAMES[7]], exact_only=True)  # type: ignore[attr-defined]
    order = [k.server.made[h].get("chat_prefix_system") for h in k.kept.handles()]  # type: ignore[attr-defined]
    assert order.index(STUDIO_SYS_PROMPT) >= order.count(AGENT_FRONT) - 1 >= 7


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_file_put_into_memory_for_one_comes_back_for_the_other(k: StudioKernel, last: str) -> None:
    k.store_when_quiet = lambda: None  # type: ignore[method-assign]
    ask(k, last)
    k.apply_ids("offload", [k.ids[NAMES[3]]], target="ram")  # type: ignore[attr-defined]
    k.mount_entity(k.ids[NAMES[3]])  # type: ignore[attr-defined]
    for who in (AGENT if last == CHAT else CHAT, last):
        ask(k, who)
        assert loaded(k) == NAMES and joined_for(k) == {AGENT_FRONT if who == AGENT else STUDIO_SYS_PROMPT}
        assert {k.server.held[h]["tier"] for h in k.server.asked_for[-1]["brick_ids"]} == {"vram"} and len(k.server.asked_for[-1]["brick_ids"]) == 9  # type: ignore[attr-defined]
    assert not [tier for tier, _ in k.server.there() if tier == "ram"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("who", [CHAT, AGENT])
def test_the_page_counts_the_same_room_with_the_copies_of_the_other(k: StudioKernel, who: str) -> None:
    """What nobody asks for makes room for a new file, so it takes none away from the person."""
    def room() -> Any:
        said = k.card(k.server.metrics())  # type: ignore[attr-defined]
        return said.free + k.kept.gives(said)

    ask(k, who)
    alone = room()
    ask(k, AGENT if who == CHAT else CHAT)
    ask(k, who)
    assert room() == alone


# -- what the person takes away is gone in both, wherever it is


def hide(k: StudioKernel) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": [NAMES[3]]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def by_hand(k: StudioKernel) -> None:
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": [NAMES[3]]}), encoding="utf-8")


def cut(k: StudioKernel) -> None:
    line = "tree03_leaf_007 = 7  # it grows by the river"
    at = (k.workspace_root / NAMES[3]).read_text(encoding="utf-8").index(line)
    assert k.cut_from_editor(NAMES[3], at, at + len(line), line)["ok"]


def forget(k: StudioKernel) -> None:
    said = k.forget_brick(k.ids[NAMES[3]])  # type: ignore[attr-defined]
    assert said["ok"], said


def left(k: StudioKernel) -> list[tuple[str, str, str]]:
    """Where a line of the file still is: whose copy, on which file, and whether it stands in front of that one."""
    rows = k.server.there()  # type: ignore[attr-defined]
    return [(tier, AGENT if r.get("chat_prefix_system") == AGENT_FRONT else CHAT, r["body_text"][:24]) for tier, r in rows if "tree03_leaf_007 = 7 " in (r.get("primer_text") or "") + r["body_text"]]


@pytest.mark.parametrize("where", ["on the card", "one in memory", "half of the other"])
@pytest.mark.parametrize("last", [CHAT, AGENT])
@pytest.mark.parametrize("how", [hide, by_hand, cut, forget])
def test_what_is_taken_away_is_gone_from_both_copies(k: StudioKernel, how: Any, last: str, where: str) -> None:
    """Also out of the text in front of the files that were stored after it. The copies of the one that did not ask last go by themselves; what is loaded, with
    the next question at the latest, whoever asks it."""
    if where == "one in memory":
        k.store_when_quiet = lambda: None  # type: ignore[method-assign]  # it would bring it back at once
    both(k, last)
    if where == "one in memory":
        k.apply_ids("offload", [k.ids[NAMES[3]]], target="ram")  # type: ignore[attr-defined]
        assert any(tier == "ram" for tier, _ in k.server.there())  # type: ignore[attr-defined]
    elif where == "half of the other":
        k.kept.drop(k.kept.handles()[::2])
    assert left(k)
    had = {h for h in list(k.server.held) if "tree03_leaf_007 = 7 " in (k.server.made[h].get("primer_text") or "") + k.server.made[h]["body_text"]}  # type: ignore[attr-defined]
    how(k)
    other = AGENT if last == CHAT else CHAT
    assert within(4 * kept.LOOK_S, lambda: not [row for row in left(k) if row[1] == other]), left(k)
    ask(k, last)
    assert within(4 * kept.LOOK_S, lambda: not left(k)), left(k)
    assert all(k.server.also_on_disk.get(h) for h in had)  # type: ignore[attr-defined]  # the server is told to delete its file of each too


@pytest.mark.parametrize("last", [CHAT, AGENT])
@pytest.mark.parametrize("how", [hide, by_hand])
def test_its_name_leaves_both_lists_of_names(k: StudioKernel, how: Any, last: str) -> None:
    both(k, last)
    assert sum("tree03" in r["body_text"] and "### FILE" not in r["body_text"] for _, r in k.server.there()) == 2  # type: ignore[attr-defined]
    how(k)
    assert within(4 * kept.LOOK_S, lambda: sum("tree03" in r["body_text"] for _, r in k.server.there()) <= 2)  # type: ignore[attr-defined]
    ask(k, last)
    assert within(4 * kept.LOOK_S, lambda: "tree03" not in k.server.texts())  # type: ignore[attr-defined]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_forgotten_file_does_not_come_back_with_the_other_one(k: StudioKernel, last: str) -> None:
    both(k, last)
    forget(k)
    for who in (CHAT, AGENT, CHAT):
        ask(k, who)
        assert "tree03_leaf" not in k.server.texts() + json.dumps(k.server.asked_for[-1]["messages"])  # type: ignore[attr-defined]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_what_a_request_still_uses_goes_when_that_is_over(k: StudioKernel, last: str) -> None:
    """KVDeck says that it is not all gone yet, and then it goes by itself, in both."""
    k.store_when_quiet = lambda: None  # type: ignore[method-assign]
    both(k, last)
    plan = k.adapter.begin_plan()
    plan.handles.update(h for h in list(k.server.held) if "tree03" in h or "tree05" in h)  # type: ignore[attr-defined]
    said = k.forget_brick(k.ids[NAMES[3]])  # type: ignore[attr-defined]
    assert said["ok"] and "when the answer" in said["soon"] and left(k)
    k.adapter.finish_plan(plan, "somebody", None)
    ask(k, last)
    assert within(4 * kept.LOOK_S, lambda: not left(k)), left(k)


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_server_that_did_not_let_go_is_asked_again_for_both(k: StudioKernel, last: str) -> None:
    both(k, last)
    k.server.away = True  # type: ignore[attr-defined]
    said = k.forget_brick(k.ids[NAMES[3]])  # type: ignore[attr-defined]
    assert not said["ok"] and "tried again with every question" in said["error"] and len({who for _, who, _ in left(k)}) == 2
    k.server.away = False  # type: ignore[attr-defined]
    ask(k, last)
    assert within(4 * kept.LOOK_S, lambda: not left(k)), left(k)


def test_an_ordinary_end_leaves_nothing_of_either(k: StudioKernel) -> None:
    both(k, CHAT)
    k.close()
    assert not k.server.held  # type: ignore[attr-defined]


def test_the_undo_of_the_agents_change_is_seen_by_both(k: StudioKernel) -> None:
    both(k, CHAT)
    old = (k.workspace_root / NAMES[5]).read_text(encoding="utf-8")
    ask(k, AGENT, steps=[("write_file", {"path": NAMES[5], "content": "tree05_other = 1\n" * 400})])
    ask(k, CHAT)
    ev = next(e for e in reversed(k.undo_events()) if NAMES[5] in json.dumps(e)) if hasattr(k, "undo_events") else None
    k.undo_event(ev["id"] if ev else None)
    assert (k.workspace_root / NAMES[5]).read_text(encoding="utf-8") == old
    for who in (AGENT, CHAT):
        ask(k, who)
        now = [k.server.made[h]["body_text"] for h in k.server.asked_for[-1]["brick_ids"]]  # type: ignore[attr-defined]
        assert sum("tree05_leaf_007 = 7 " in t for t in now) == 1 and not any("tree05_other" in t for t in now)


# -- two windows, and a second KVDeck


def test_two_conversations_at_once_in_one_kvdeck_ask_with_their_own(k: StudioKernel) -> None:
    """One window has the chat, the other the agent, and both ask in turns: nothing is stored again, and what is stored in between is for the last one."""
    talk, work = k.active_thread_id, k.create_thread("work")["id"]
    ask(k, CHAT, thread_id=talk), ask(k, AGENT, thread_id=work)
    for _ in range(2):
        assert stores(k, lambda: ask(k, CHAT, thread_id=talk)) == [] and joined_for(k) == {STUDIO_SYS_PROMPT}
        assert stores(k, lambda: ask(k, AGENT, thread_id=work)) == [] and joined_for(k) == {AGENT_FRONT}


@pytest.mark.parametrize("how", [hide, cut, forget])
def test_a_second_kvdeck_with_the_other_copies_loses_the_text_too(start: Any, how: Any) -> None:
    a, b = start(), start()
    ask(a, CHAT), ask(b, AGENT)
    assert a.server.held_for(CHAT) == a.server.held_for(AGENT) == NAMES
    how(a)
    ask(a, CHAT), ask(b, AGENT)
    assert within(4 * kept.LOOK_S, lambda: not left(a)), left(a)


def test_what_one_kvdeck_lets_go_of_stays_for_the_other(start: Any) -> None:
    a, b = start(), start()
    both(a, CHAT)
    ask(b, AGENT)
    a.close()
    assert stores(b, lambda: ask(b, AGENT)) == [] and b.server.held_for(CHAT) == [] and b.server.held_for(AGENT) == NAMES
