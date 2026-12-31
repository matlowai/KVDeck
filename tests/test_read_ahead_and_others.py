"""What the server reads ahead comes minutes after the answer sometimes. By then the person can have changed the server or a file, others can wait for the
server, and somebody may not want it at all.

No network, no GPU: the real kernel and the real clients against a pretended server on this computer."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import brick_fronts as bf, read_ahead, thoughts
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.config_registry import FIELD_BY_KEY

from test_hidden_from_models import rule
from test_on_save import until
from test_read_ahead import ROOM
from test_thinking_read_ahead import AGENT, CHAT, ENDS, LONG, READ_TWO, a_piece, ahead, asks, read, rests, start, stored_for, text, works  # noqa: F401

BUSY = {**ROOM, "flare_active_requests": 1}
READ_BOTH = [("read_file", {"path": "two.md"}), ("read_file", {"path": "three.md"})]


def held_back(k: Any, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """The quiet time comes only when this is set."""
    go, old = threading.Event(), k.read_ahead.go
    monkeypatch.setattr(k.read_ahead, "go", lambda: (go.wait(20), old()))
    return go


def late(k: Any) -> list[dict]:
    return [c for c in k.engine.chats if ahead(c)]


def stored_in(k: Any, bodies: list[dict]) -> str:
    """The text of all stored files that these requests name."""
    return "".join(str(k.engine.held.get(i)) for c in bodies for i in c.get("kvlink_brick_ids") or ())


# --- another server


def change_to(k: Any, other: Any) -> None:
    k.reconfigure_adapter(adapter_type="openai", base_url=other.adapter.base_url, default_model="qwen4")


@pytest.mark.parametrize("how", ["setting", "straight"])
def test_a_change_of_server_ends_what_waits(start: Any, monkeypatch: pytest.MonkeyPatch, how: str) -> None:  # noqa: F811
    other = start("vllm", chat=False)
    k = start("vllm", (LONG, READ_TWO), ("Hm.", "It is so."))
    go = held_back(k, monkeypatch)
    works(k, "What is in two.md?")
    assert k.read_ahead.later
    if how == "setting":
        change_to(k, other)
        assert not k.read_ahead.later
    else:
        k.adapter = other.adapter  # whoever changes it, and however
    go.set()
    rests(k)
    assert not late(other) and not late(k)


def test_a_change_of_server_ends_what_is_being_read(start: Any) -> None:  # noqa: F811
    other = start("vllm", chat=False)
    k = start("vllm", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    line = k.read_ahead._line
    change_to(k, other)
    assert line.stopped
    k.engine.gate.set()
    rests(k)
    assert len(late(k)) == 1 and not late(other)


def test_there_and_back_to_a_rented_server(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """It thought the first answer, so it would be given that thinking again."""
    rented = start("vllm", chat=False)
    k = start("vllm")
    url, own, costs, place = rented.adapter.base_url, k.adapter, read_ahead.costs_nothing, thoughts.place
    monkeypatch.setattr(read_ahead, "costs_nothing", lambda a: a.base_url != url and costs(a))
    monkeypatch.setattr(thoughts, "place", lambda a: "rented" if a.base_url == url else place(a))
    change_to(k, rented)
    rented.engine.script = [(LONG, "It is so.")]
    works(k, "How is it?")
    rests(k)
    k.reconfigure_adapter(adapter_type="openai", base_url=own.base_url, default_model="qwen4")
    k.engine.script = [(LONG.replace("Case", "Row"), "Yes.")]
    works(k, "Sure?")
    n = len(rented.engine.chats)
    change_to(k, rented)
    time.sleep(1.5)
    assert len(rented.engine.chats) == n and not late(rented)


# --- the disk has changed since the answer


def move(k: Any) -> None:
    os.rename(k.workspace_root / "two.md", k.workspace_root / "private/two.md")


ON_DISK = {
    "moved": move,
    "deleted": lambda k: (k.workspace_root / "two.md").unlink(),
    "hidden": lambda k: (k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["two.md"]}))),  # by hand, in the rules file
    "changed": lambda k: (k.workspace_root / "two.md").write_text("# Another text\n\n" + "".join(f"Line {i} has nothing of the old one in it.\n" for i in range(40))),
}


@pytest.mark.parametrize("what", ON_DISK)
@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_the_disk_is_looked_at_before_it(start: Any, monkeypatch: pytest.MonkeyPatch, kind: str, what: str) -> None:  # noqa: F811
    k = start(kind, ("Hm.", READ_TWO), (LONG, "It is so."))
    rule(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": "private/**", "mode": "deny"}])
    (k.workspace_root / "private").mkdir()
    go = held_back(k, monkeypatch) if kind == "vllm" else threading.Event()
    k.said = BUSY  # another program's agent works there
    works(k, "What is in two.md?")
    time.sleep(0.6)
    assert not late(k) and k.read_ahead.later
    k.engine.extracts.clear()
    ON_DISK[what](k)
    k.said = dict(ROOM)
    go.set()
    until(lambda: read(k), 3)
    rests(k)
    assert not any("two.md-TEXT" in b.get("body_text", "") for b in k.engine.extracts)
    assert "two.md-TEXT" not in stored_in(k, late(k)) + "".join(map(text, late(k)))
    if what == "hidden":  # nor what the model thought about it
        assert not any("Case 1:" in text(c) for c in late(k))
    if what == "changed" and kind == "vllm":
        assert "nothing of the old one" in text(read(k, "agent")[0])
    if what == "changed":  # the person hears of it with the question, as without all this
        assert any("two.md" in line for line in k.read_changed_files())


@pytest.mark.parametrize("what", [*ON_DISK, "nothing"])
def test_the_disk_is_looked_at_also_without_old_thinking(start: Any, monkeypatch: pytest.MonkeyPatch, what: str) -> None:  # noqa: F811
    monkeypatch.setattr("kvlink.kept_start.WORTH_KEEPING", 1)  # else the rules of this small project are not worth it
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."), how="off")
    rule(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": "private/**", "mode": "deny"}])
    (k.workspace_root / "private").mkdir()
    go = held_back(k, monkeypatch)
    works(k, "What is in two.md?")
    assert until(lambda: not k._not_stored())
    ON_DISK.get(what, lambda _: None)(k)
    go.set()
    time.sleep(0.5)
    rests(k)
    assert ("two.md-TEXT" in stored_in(k, late(k))) == (what == "nothing")


def test_a_file_that_changes_while_others_are_stored_for_the_chat(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k = start("flare", (LONG, READ_BOTH), ("Hm.", "It is so."))
    old, first = k.engine.post, threading.Event()

    def post(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract" and body.get("chat_prefix_system") == CHAT and "three.md-TEXT" in body.get("body_text", "") and not first.is_set():
            (k.workspace_root / "two.md").write_text("# New\n\nA new text for this file, quite another one.\n")
            first.set()
        return old(path, body)

    monkeypatch.setattr(k.engine, "post", post)
    works(k, "What is in them?")
    assert first.wait(8)
    until(lambda: not k.read_ahead.later, 5)
    assert not any("two.md-TEXT" in t for t in stored_for(k, CHAT)) and "two.md-TEXT" not in stored_in(k, read(k, "chat"))


@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_a_file_that_goes_while_the_agents_text_is_read(start: Any, kind: str) -> None:  # noqa: F811
    k = start(kind, (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k, "agent"))
    (k.workspace_root / "two.md").unlink()
    k.engine.gate.set()
    rests(k)
    assert not any("two.md-TEXT" in t for t in stored_for(k, CHAT)) and "two.md-TEXT" not in stored_in(k, read(k, "chat")) + "".join(map(text, read(k, "chat")))


# --- the text is the one of the next question


@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_after_an_answer_that_the_person_stopped(start: Any, kind: str) -> None:  # noqa: F811
    k = start(kind, (LONG, READ_TWO), ("Now I know.", "It is so."), ("Hm.", "Yes."))
    works(k, "What is in two.md?")
    rests(k)
    with k._lock:
        k.threads[k.active_thread_id]["turns"][-1]["receipt"]["stopped"] = {"files": []}
    k.engine.chats.clear()
    k.read_ahead._read.clear()
    works(k, "Sure?")
    rests(k)
    [was] = read(k, "agent")
    [asked] = works(k, "Really?")
    assert "The person stopped this answer" in text(asked) and text(asked).startswith(text(was).removesuffix(ENDS[0]))


# --- others at the same server


def test_somebody_else_asks_while_files_are_stored_for_the_chat(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k = start("flare", (LONG, READ_BOTH), ("Hm.", "It is so."))
    old, n = k.engine.post, len(stored_for(k, CHAT))

    def post(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract" and body.get("chat_prefix_system") == CHAT:
            k.said = {**ROOM, "flare_active_requests": 2, "flare_pending_requests": 1}
        return old(path, body)

    monkeypatch.setattr(k.engine, "post", post)
    works(k, "What is in them?")
    assert until(lambda: len(stored_for(k, CHAT)) > n)
    time.sleep(1)
    assert len(stored_for(k, CHAT)) == n + 1 and not read(k, "chat") and k.read_ahead.later
    monkeypatch.setattr(k.engine, "post", old)
    k.said = dict(ROOM)  # they are done: the rest is stored, and nothing a second time
    rests(k)
    assert len(read(k, "agent")) == len(read(k, "chat")) == 1
    assert [sum(f"### FILE: {name}" in t for t in stored_for(k, CHAT)) for name in ("two.md", "three.md")] == [1, 1]


def test_with_little_thinking_the_rules_are_read_beside_other_answers(start: Any) -> None:  # noqa: F811
    notes = "\n".join(f"- Rule {i}: do it like number {i * 77 % 101}." for i in range(300))
    k = start("flare", ("Hm.", READ_TWO), ("Hm.", "It is so."))
    k.said = BUSY
    list(k.run_coding_agent_turn("What is in two.md?", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os", project_notes=notes))
    assert until(lambda: len(late(k)) == 2) and not k.read_ahead.later


def test_a_question_that_names_a_file_ends_it_before_that_is_loaded(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    line, old, ended = k.read_ahead._line, k.mount_file, []
    monkeypatch.setattr(k, "_apply_inline_composer_commands", lambda *a, _o=k._apply_inline_composer_commands, **kw: (ended.append(line.stopped), _o(*a, **kw))[1])
    asks(k, "@three.md What does it say?")
    assert ended == [True] and old


# --- llama.cpp says at `/slots` what it is doing


class Slots:
    def __init__(self, engine: Any, places: int = 1) -> None:
        self.engine, self.places, self.others = engine, places, 0
        self.anew = False  # it cannot go on where it was
        self.figures = True  # it says how much it has read

    def __call__(self) -> list[dict]:
        tokens, found = self.engine.counted
        figures = {"n_prompt_tokens": tokens, "n_prompt_tokens_cache": 0 if self.anew else found} if self.figures else {}
        return [{"id": i, "is_processing": i < self.others, **figures} for i in range(self.places)]


def llama(start: Any, places: int = 1) -> Any:  # noqa: F811
    k = start("llamacpp", ("I look at every one of these cases. " * 70 + LONG, READ_TWO), ("Hm.", "It is so."))  # long enough for more than one piece
    k.engine.slots = Slots(k.engine, places)
    return k


@pytest.mark.parametrize("places", [1, 4])
def test_it_waits_while_a_place_is_at_work(start: Any, places: int) -> None:  # noqa: F811
    k = llama(start, places)
    k.engine.slots.others = 1
    works(k, "What is in two.md?")
    time.sleep(1)
    assert not late(k) and k.read_ahead.later
    k.engine.slots.others = 0
    rests(k)
    assert read(k, "agent") and read(k, "chat")


def test_one_place_is_given_back_after_each_piece(start: Any) -> None:  # noqa: F811
    k = llama(start)
    works(k, "What is in two.md?")
    rests(k)
    pieces, [whole] = [c for c in late(k) if a_piece(c)], read(k, "agent")
    of_agent = pieces[: next(i for i, c in enumerate(late(k)) if not a_piece(c))]
    assert len(of_agent) > 1 and all(m["role"] == "user" for m in (c["messages"][-1] for c in pieces))
    sizes = [sum(len(str(m["content"])) for m in c["messages"]) for c in of_agent]
    assert all(b - a <= read_ahead.PIECE for a, b in zip([0, *sizes], [*sizes, sum(len(str(m["content"])) for m in whole["messages"]) - len(ENDS[0])]))
    for c in of_agent:  # each is the beginning of the whole, message by message
        assert c["messages"][:-1] == whole["messages"][: len(c["messages"]) - 1]
        assert str(whole["messages"][len(c["messages"]) - 1]["content"]).startswith(c["messages"][-1]["content"])
    k.engine.anew.clear()
    [asked] = works(k, "Sure?")
    assert "Case 149:" in text(asked) and k.engine.anew[0] < 200


def test_with_more_places_it_is_read_at_once(start: Any) -> None:  # noqa: F811
    k = llama(start, 4)
    works(k, "What is in two.md?")
    rests(k)
    assert not any(map(a_piece, late(k))) and len(late(k)) == 2


def test_somebody_else_gets_the_place_between_two_pieces(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(read_ahead, "LETS_GO_S", 0.3)
    k = llama(start)
    old = k.engine.reads

    def reads(body: dict) -> int:
        k.engine.slots.others = int(ahead(body))  # they waited, and have it as soon as this one is closed
        return old(body)

    monkeypatch.setattr(k.engine, "reads", reads)
    works(k, "What is in two.md?")
    assert until(lambda: late(k))
    time.sleep(1)
    assert len(late(k)) == 1 and k.read_ahead.later
    monkeypatch.setattr(k.engine, "reads", old)
    k.engine.slots.others = 0
    rests(k)
    assert read(k, "agent") and read(k, "chat")


def test_a_server_that_begins_anew_each_time_is_left_alone(start: Any) -> None:  # noqa: F811
    k = llama(start)
    k.engine.slots.anew = True
    works(k, "What is in two.md?")
    rests(k)
    assert len(late(k)) <= 4 and all(map(a_piece, late(k)))  # two for the agent and two for the chat: with the second it is seen


def test_a_place_that_is_slow_to_be_free_again_gets_each_piece_once(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """KVDeck comes back later then, and goes on where it was."""
    monkeypatch.setattr(read_ahead, "LETS_GO_S", 0.05)
    k = llama(start)
    old, went, busy = k.engine.reads, k.read_ahead.go, []

    def reads(body: dict) -> int:
        k.engine.slots.others = int(ahead(body))
        return old(body)

    def go() -> None:
        went()
        busy.append(k.engine.slots.others)  # it has given up for now, and the next time the place is free
        k.engine.slots.others = 0

    monkeypatch.setattr(k.engine, "reads", reads)
    monkeypatch.setattr(k.read_ahead, "go", go)
    works(k, "What is in two.md?")
    rests(k)
    asked = [text(c) for c in late(k)]
    assert len(asked) == len(set(asked)) and sum(map(a_piece, late(k))) > 2 and sum(busy) > 2
    assert len(read(k, "agent")) == len(read(k, "chat")) == 1
    monkeypatch.setattr(k.engine, "reads", old)
    k.engine.anew.clear()
    [asked_now] = works(k, "Sure?")
    assert "Case 149:" in text(asked_now) and k.engine.anew[0] < 200


def test_a_server_without_figures_gets_one_piece(start: Any) -> None:  # noqa: F811
    """Nobody can see there whether it begins anew each time."""
    k = llama(start)
    k.engine.slots.figures = False
    works(k, "What is in two.md?")
    rests(k)
    assert [("CODING AGENT" in text(c) or "coding agent" in text(c)[:400]) for c in late(k)] == [True, False] and all(map(a_piece, late(k)))


def test_what_a_server_says_of_its_places(monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.error import HTTPError, URLError

    a = OpenAIFallbackAdapter("http://127.0.0.1:9", default_model="x")
    said: list[Any] = []

    class Reply:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(said[0]).encode()

    def opened(req: Any, timeout: float) -> Any:
        assert req.full_url.endswith("/slots")
        if isinstance(said[0], Exception):
            raise said[0]
        return Reply()

    monkeypatch.setattr(a, "_open", opened)
    said[:] = [[{"id": 0, "is_processing": True}]]
    assert a.places() is None  # it is no llama.cpp: not asked
    a.looks_only_at_the_question = True
    assert [p.at_work for p in a.places()] == [True]
    for nothing in ([], {"error": "off"}, [{"id": 0}], HTTPError("u", 501, "off", {}, None), URLError(ConnectionRefusedError())):  # type: ignore[arg-type]
        said[:] = [nothing]
        assert a.places() is None
    for busy in (TimeoutError(), URLError(TimeoutError())):  # it answers only between two batches
        said[:] = [busy]
        assert [p.at_work for p in a.places()] == [True]


# --- once is enough


def test_files_that_rest_for_minutes_do_not_have_it_read_again_and_again(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Ten times a file that rested is stored again, so that the beginning is another one."""
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    due, reads, n = k.quiet_work_due, k.read_ahead._up_to_the_question, [0]

    def seconds() -> Any:
        n[0] += 1
        return found if (found := due()) is not None or n[0] > 40 else 0.4

    monkeypatch.setattr(k, "quiet_work_due", seconds)
    monkeypatch.setattr(k.read_ahead, "_up_to_the_question", lambda who, a, begins, line: reads(who, a, begins and begins._replace(behind=(*begins.behind, str(n[0]))), line))
    works(k, "What is in two.md?")
    end = time.monotonic() + 15
    while k.read_ahead.later and time.monotonic() < end:
        k._arm_front_refresh()  # as after each of these files
        time.sleep(0.15)
    assert not k.read_ahead.later and n[0] > 40
    assert len(read(k, "agent")) == len(read(k, "chat")) == 2  # at once, and when no file rests any more


# --- who does not use the chat


def test_a_question_from_outside_is_no_use_of_the_chat(start: Any) -> None:  # noqa: F811
    k = start("flare", ("Hm.", "Hello."), (LONG, READ_TWO), ("Hm.", "It is so."), chat=False)
    tid = k.create_thread(title="From outside", select=False)["id"]
    list(k.stream_chat("Hello", tid, enable_tools=False, session_id="pilot:x", as_it_is=True, context_mode="kv_os"))
    n = len(stored_for(k, CHAT))
    works(k, "What is in two.md?")
    rests(k)
    assert read(k, "agent") and not read(k, "chat") and len(stored_for(k, CHAT)) == n


def test_a_comparison_is_no_use_of_the_chat(start: Any) -> None:  # noqa: F811
    k = start("flare", (LONG, "It is so."), (LONG, READ_TWO), ("Hm.", "It is so."), chat=False)
    list(k.stream_chat(message="How is it?", thread_id="thr_arena_kvos", enable_tools=True, view=None, context_mode="kv_os", session_id="arena_kvos", auto_page_turns=True))
    assert not k.read_ahead.later
    rests(k)
    assert not late(k)
    n = len(stored_for(k, CHAT))
    k.create_thread(title="New")
    works(k, "What is in two.md?")
    rests(k)
    assert read(k, "agent") and not read(k, "chat") and len(stored_for(k, CHAT)) == n


def test_the_name_of_a_comparison_is_the_one_that_it_uses() -> None:
    from kvlink.studio import arena

    assert f'"{read_ahead.COMPARISON}' in Path(arena.__file__).read_text()


# --- the person does not want it


@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_switched_off_nothing_is_read_or_stored_ahead(start: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:  # noqa: F811
    monkeypatch.setattr("kvlink.kept_start.WORTH_KEEPING", 1)  # else the rules of this small project are not worth it
    k = start(kind, (LONG, READ_TWO), ("Hm.", "It is so."), (LONG, "Yes."))
    k.update_studio_config({"read_ahead": "off"})
    n = len(stored_for(k, CHAT))
    works(k, "What is in two.md?")
    rests(k)
    assert not late(k) and len(stored_for(k, CHAT)) == n
    if kind == "flare":
        assert any("two.md-TEXT" in t for t in stored_for(k, AGENT)) and not k._not_stored()  # what was read is stored all the same
    asked = asks(k, "Sure?")
    rests(k)
    assert "Case 149:" in text(asked) and not late(k)  # and the thinking goes along with the question
    k.update_studio_config({"read_ahead": "on"})
    works(k, "Go on.")
    rests(k)
    assert late(k)


def test_switched_off_while_it_reads(start: Any) -> None:  # noqa: F811
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    line = k.read_ahead._line
    k.update_studio_config({"compile_on_save": "off"})  # another setting ends nothing
    assert not line.stopped
    k.update_studio_config({"read_ahead": "off"})
    assert line.stopped and not k.read_ahead.later


def test_switched_off_in_another_window_of_the_project(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.studio.config_registry import RuntimeConfigStore

    k = start("vllm", (LONG, READ_TWO), ("Hm.", "It is so."))
    go = held_back(k, monkeypatch)
    works(k, "What is in two.md?")
    RuntimeConfigStore(k.config_store._path).update({"read_ahead": "off"})
    go.set()
    rests(k)
    assert not late(k) and k.config_store.get("read_ahead") == "off"


@pytest.mark.parametrize("kind", ["flare", "llamacpp"])
def test_switched_off_in_another_window_while_it_reads(start: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:  # noqa: F811
    from kvlink.studio.config_registry import RuntimeConfigStore

    monkeypatch.setattr(read_ahead, "LOOKS_S", 0.05)
    k = start(kind, (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: late(k))
    line, n = k.read_ahead._line, len(late(k))
    other = RuntimeConfigStore(k.config_store._path)
    other.update({"compile_on_save": "off"})
    assert not line.over.wait(0.3) and not line.stopped
    other.update({"read_ahead": "off"})
    assert line.over.wait(5) and line.stopped and not k.engine.gate.is_set()
    k.engine.gate.set()
    rests(k)
    assert len(late(k)) == n


def test_both_pages_and_the_terminal_have_the_switch(tmp_path: Path) -> None:
    field, root = FIELD_BY_KEY["read_ahead"], Path(__file__).parents[1]
    assert field.default == "on" and field.choices == ("on", "off") and field.group == FIELD_BY_KEY["keep_thinking"].group  # the older page shows all of a group
    modal = (root / "studio_v2/modules/settings_modal.js").read_text()
    assert modal.index("set-keep-thinking-row") < modal.index("set-read-ahead-row") and 'renderChoiceRow(host.querySelector("#set-read-ahead-row"), "read_ahead")' in modal
    assert "`read_ahead`" in (root / "docs/studio_help_kb.md").read_text() and "`read_ahead`" in (root / "docs/STUDIO.md").read_text()
