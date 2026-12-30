"""The chat and the coding agent at the same moment, and one after the other over a changed file: neither loses its stored copies to the other one, and what is
taken away meanwhile is gone.

CPU only. The order of the threads is forced.
"""
from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import kept
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import AGENT_FRONT, STUDIO_SYS_PROMPT, NotNow, StudioKernel

from test_after_an_edit import Server, as_the_server_can, events_of, quiet, server, text_of  # noqa: F401 (fixture)
from test_full_card import FILE, aside, lines, loaded
from test_kept_files import within
from test_two_fronts import AGENT, CHAT, NAMES, ask, both, by_hand, forget, k, left, rest, start, stores  # noqa: F401 (fixtures)


def other(who: str) -> str:
    return CHAT if who == AGENT else AGENT


def meanwhile(act: Callable[[], Any], seconds: float = 30.0) -> None:
    """In another thread, to its end or as far as it comes."""
    t = threading.Thread(target=act, daemon=True)
    t.start()
    t.join(seconds)


def once(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, at: Any, name: str, act: Callable[[], Any], after: bool) -> list[int]:  # noqa: F811
    """`act` runs in another thread when this one calls `at.name` for the first time."""
    real, me, seen = getattr(at, name), threading.current_thread(), []

    def there(*a: Any, **kw: Any) -> Any:
        first = threading.current_thread() is me and not seen
        if first:
            seen.append(1)
        if first and not after:
            meanwhile(act)
        out = real(*a, **kw)
        if first and after:
            meanwhile(act)
        return out

    monkeypatch.setattr(at, name, there)
    return seen


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_join_of_the_quiet_time_leaves_a_question_that_overtakes_it_its_files(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """The quiet join has its files, and before it says so the other one of the two joins its own and asks. They were let go of, right before the request
    went out with their names: the server refuses it, and the whole project is read once more."""
    both(k, last)
    rest(k)
    k._last_sync_fast_key = None
    seen = once(k, monkeypatch, k, "_sync_kv", lambda: ask(k, other(last)), after=True)
    k.sync_kv(skip_mount=True)
    assert seen and k.server.held_for(CHAT) == k.server.held_for(AGENT) == NAMES  # type: ignore[attr-defined]
    assert [stores(k, lambda: ask(k, who)) for who in (last, other(last), last)] == [[], [], []]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_what_the_other_one_stores_while_a_join_runs_is_not_taken_for_lost(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """A join asks the server at its beginning what is there. What came after that was not in the list."""
    ask(k, last)
    rest(k)
    k._last_sync_fast_key = None
    seen = once(k, monkeypatch, k.adapter, "begin_plan", lambda: (ask(k, other(last)), ask(k, last)), after=True)
    k.sync_kv(skip_mount=True)
    assert seen and k.server.held_for(CHAT) == k.server.held_for(AGENT) == NAMES  # type: ignore[attr-defined]
    assert [stores(k, lambda: ask(k, who)) for who in (last, other(last), last)] == [[], [], []]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_forget_is_whole_while_another_join_changes_what_is_kept(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """KVDeck looks through the second versions when it plans a join. If one left meanwhile ("dictionary changed size during iteration") the join of the Forget
    ended there, and the text stayed until the next question. A question ended with that error."""
    both(k, last)
    rest(k)
    real, me, seen = k.kept.opening, threading.current_thread(), []

    def opening(handle: str) -> str:
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name not in ("_plan_fronts", "handles", "_spare_handles"):
            frame = frame.f_back
        if not seen and threading.current_thread() is me and frame is not None and frame.f_code.co_name == "_plan_fronts":
            seen.append(1)
            meanwhile(lambda: k.kept.drop([next(iter(k._spares))]), 0.3)  # as the look every two seconds does. It may have to wait
        return real(handle)

    monkeypatch.setattr(k.kept, "opening", opening)
    forget(k)
    assert seen and not left(k)


def test_a_file_that_is_hidden_while_a_question_is_put_together_leaves_too(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A question looks at each file once. That answer was kept as the one under the new rules, and both copies stayed until the deck changed."""
    both(k, AGENT)
    rest(k)
    seen = once(k, monkeypatch, k._fronts, "publish", lambda: by_hand(k), after=False)
    ask(k, CHAT)
    assert seen
    ask(k, AGENT)
    assert within(4 * kept.LOOK_S, lambda: not left(k)), left(k)


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_what_the_server_did_not_let_go_of_goes_with_the_next_join(k: StudioKernel, last: str) -> None:  # noqa: F811
    """A file is hidden while the server does not answer. KVDeck asked it once to delete the copies and forgot them, so they stayed there until it ended."""
    both(k, last)
    rest(k)
    k.server.away = True  # type: ignore[attr-defined]
    by_hand(k)
    ask(k, last)
    k.kept.look()
    assert left(k)
    k.server.away = False  # type: ignore[attr-defined]
    ask(k, last)
    assert not left(k)


# -- a full card


@pytest.mark.parametrize("beside, tells", [("the quiet time", False), ("the quiet time", True), ("a question", False)])
@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_the_copies_of_the_other_one_make_room_also_while_somebody_else_is_at_work(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str, beside: str, tells: bool) -> None:  # noqa: F811
    """The card has room for one set. A question changes from one of the two to the other, so the set in use has to leave. Which one that is stood in the kernel, for
    all threads: quiet work that looked at the deck in that moment, or a question in another window, wiped it out, and a file of the person left instead.
    `tells`: whether the server says how much is free."""
    ask(k, other(last))
    rest(k)
    room = k.card({**k.server.metrics(), "flare_total_kv_pages": 1500})  # type: ignore[attr-defined]  # a small card, or the room for the answer would be enough for a second set
    need = room.for_bricks(k._files_on_card()) + room.for_answer(262_144) + 2 * FILE if tells else 13 * FILE
    k.server.pages = 1500  # type: ignore[attr-defined]
    k.server.others = k.server.pages - k.server.used() - need  # type: ignore[attr-defined]
    k.server.tells = tells  # type: ignore[attr-defined]

    def act() -> None:
        if beside == "a question":
            ask(k, other(last))
        else:
            with contextlib.suppress(NotNow):  # the question goes first
                k.compile_ahead()

    seen = once(k, monkeypatch, k.kept, "before_compile", act, after=False)
    assert lines(ask(k, last)) == [] and not aside(k) and loaded(k) == NAMES
    assert seen and k.server.held_for(last) == NAMES  # type: ignore[attr-defined]


# -- a Forget here is not one of another KVDeck


def heard_at_once(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> list[int]:  # noqa: F811
    """The thread that listens for what other KVDecks forget runs as soon as this one has written its Forget down, and before that goes on."""
    real = k.elsewhere.look
    monkeypatch.setattr(k.elsewhere, "look", lambda sync=True: None if threading.current_thread().name == "kvdeck-forgotten" else real(sync))
    return once(k, monkeypatch, k.forgotten_since, "write", lambda: real(False), after=True)


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_forget_is_not_done_a_second_time_by_the_one_that_listens(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """It did, and wrote down that the server still had the two copies. They went a moment later, and KVDeck said "not fully forgotten"."""
    both(k, last)
    rest(k)
    seen = heard_at_once(k, monkeypatch)
    forget(k)
    assert seen and not left(k) and not k._not_forgotten


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_the_same_for_a_part_of_a_file(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    (k.workspace_root / "m.py").write_text("".join(f"def {n}():\n" + "".join(f"    {n}_leaf_{i:03d} = {i}\n" for i in range(200)) for n in "fg"), encoding="utf-8")
    part, _ = (k.mount_subdoc("m.py", slice_key=n)["brick"]["id"] for n in "fg")
    ask(k, other(last)), ask(k, last)
    rest(k)
    seen = heard_at_once(k, monkeypatch)
    assert "f_leaf_007" in k.server.texts()  # type: ignore[attr-defined]
    said = k.forget_brick(part)
    assert said["ok"], said["left"]
    assert seen and "f_leaf_007" not in k.server.texts() and "g_leaf_007" in k.server.texts() and not k._not_forgotten  # type: ignore[attr-defined]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_copy_that_is_stored_again_while_it_is_deleted_stays_known(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """The server has deleted it, and before KVDeck hears of that another join stores it again. It was taken out of the books then, and stayed on the server
    after a Forget that said that all is gone."""
    both(k, last)
    rest(k)
    post, seen = k.adapter._post, []

    def slow(path: str, body: dict[str, Any], timeout: float = 0) -> Any:
        out = post(path, body, timeout)
        if path == "/v1/kv/evict" and not seen:
            seen.append(1)
            meanwhile(lambda: ask(k, other(last)))
        return out

    monkeypatch.setattr(k.adapter, "_post", slow)
    k.kept.drop([h for h in k.kept.handles() if "tree03" in h])
    assert seen and k.server.held.keys() <= k.adapter._id_to_key.keys()  # type: ignore[attr-defined]
    forget(k)
    assert not left(k)


# -- the end


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_one_that_ends_in_the_middle_of_a_join_leaves_the_other_its_copies(start: Callable[..., StudioKernel], monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """Two KVDecks on one project, one asks the chat and the other one the agent. The first ends while its quiet join runs. That join let go of the set it did not
    use, and could not see any more that the other KVDeck has it loaded: there the whole project was read again."""
    a, b = start(), start()
    both(a, last)
    ask(b, other(last))
    rest(a), rest(b)
    a._last_sync_fast_key = None
    seen = once(a, monkeypatch, a, "_sync_kv", a.close, after=True)
    a.sync_kv(skip_mount=True)
    assert seen and b.server.held_for(other(last)) == NAMES and b.server.held_for(last) == []  # type: ignore[attr-defined]
    assert stores(b, lambda: ask(b, other(last))) == []


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_the_same_when_the_join_is_through_a_moment_earlier(start: Callable[..., StudioKernel], monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """The books of the first one are empty already, and it has not taken its copies off the server yet. Then its join tidied up."""
    a, b = start(), start()
    both(a, last)
    ask(b, other(last))
    rest(a), rest(b)
    seen = once(a, monkeypatch, a, "evict_mounted_bricks", a.kept.tidy, after=False)
    a.close()
    assert seen and b.server.held_for(other(last)) == NAMES and b.server.held_for(last) == []  # type: ignore[attr-defined]


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_a_join_stores_nothing_more_after_the_end(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, last: str) -> None:  # noqa: F811
    """What it stored then stayed on the server, and no KVDeck knew of it."""
    ask(k, last)
    rest(k)
    post, stored = k.adapter._post, []

    def on_its_way(path: str, body: dict[str, Any], timeout: float = 0) -> Any:
        if path == "/v1/kv/extract":
            stored.append(1)
            if len(stored) == 3:
                meanwhile(k.close)
        return post(path, body, timeout)

    monkeypatch.setattr(k.adapter, "_post", on_its_way)
    k._goes_in_front(AGENT_FRONT if other(last) == AGENT else STUDIO_SYS_PROMPT)
    with pytest.raises(RuntimeError, match="has ended"):
        k.sync_kv(skip_mount=True)
    assert len(stored) == 3 and not k.server.held  # type: ignore[attr-defined]


# -- one after the other, over a file that has lost a line


@pytest.fixture()
def d(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:  # noqa: F811
    """Eight files at a server that keeps for every page what it was read behind. One of the two servers can store files behind stored pieces."""
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)  # so slow that no file goes along as text
    room = {
        "flare_total_kv_pages": 10**6, "flare_free_kv_pages": 9 * 10**5, "flare_kv_page_tokens": 64, "flare_cached_kv_pages_idle": 0,
        "flare_snapshot_capacity": 494, "flare_free_snapshots": 400, "flare_snapshot_backing_pages": 100,
    }
    monkeypatch.setattr(HeliosAdapter, "metrics", lambda self: room)
    monkeypatch.setattr(HeliosAdapter, "health", lambda self, *a, **kw: {"ok": True, "live": True, "model_id": "qwen4", "max_model_len": 1_000_000, "gpu_metrics": room})
    ws, ad = tmp_path / "ws", HeliosAdapter(server.url)
    ws.mkdir()
    ad._last_model_id = "qwen4"
    for i in range(8):
        (ws / f"f{i}.md").write_text(text_of(f"f{i}", "shared"), encoding="utf-8")
    kernel = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl"), state_dir=tmp_path / "state")
    as_the_server_can(kernel, server)
    monkeypatch.setattr(kernel, "store_when_quiet", lambda *a, **kw: None)  # the test says when it is quiet, and no clock
    real = kernel._refresh_when_idle
    monkeypatch.setattr(kernel, "_refresh_when_idle", lambda: None if isinstance(threading.current_thread(), threading.Timer) else real())
    for i in range(8):
        kernel.mount_file(f"f{i}.md")
    yield kernel
    kernel.close()


@pytest.mark.parametrize("last", [CHAT, AGENT])
def test_what_the_quiet_time_has_renewed_for_one_is_still_there_after_the_other_has_asked(d: StudioKernel, server: Server, last: str) -> None:  # noqa: F811
    """A line is gone from the fourth of eight files. The one in use has the four after it renewed in the quiet time. When the other one asks they are read once
    more, for that one. Then the first one asks again, and finds its own."""
    def question(who: str) -> int:
        server.read.clear()
        events_of(d) if who == CHAT else list(d.run_coding_agent_turn("What is here?", auto_approve_writes=True, context_mode="kv_os"))
        return len(server.read)

    question(other(last)), question(last), quiet(d)
    (d.workspace_root / "f3.md").write_text(text_of("f3", ""), encoding="utf-8")
    assert question(last) == 1
    server.read.clear()
    quiet(d)
    assert len(server.read) == 4
    assert question(other(last)) == 5
    assert [question(last), question(other(last)), question(last)] == [0, 0, 0]
