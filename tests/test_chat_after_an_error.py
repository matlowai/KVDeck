"""The model server answers with an error, in the middle of a chat: what KVDeck then takes for loaded is what the server has.

An error does not say whether the thing was done all the same, so both are tried. Every question here goes to a pretended
server, which refuses what the real one refuses: a file that it does not have, that is parked, or whose state is gone.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter
from test_os_brick_fronts import A, B, C, Engine, ask, serve, source, ws  # noqa: F401

EXTRACT, OFFLOAD, RELOAD, EVICT = "/v1/kv/extract", "/v1/kv/offload", "/v1/kv/reload", "/v1/kv/evict"


class Trouble:
    """`with` it, the server answers these requests with an error."""

    def __init__(self, engine: Engine, *paths: str, done: bool = False) -> None:
        self.engine, self.paths, self.done = engine, paths, done

    def __enter__(self) -> None:
        self.good = good = self.engine.post

        def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
            if self.paths and path not in self.paths:
                return good(path, body)
            if self.done:
                good(path, body)
            return 503, {"error": "timed out"}
        self.engine.post = post  # type: ignore[method-assign]

    def __exit__(self, *_: Any) -> None:
        self.engine.post = self.good  # type: ignore[method-assign]


def restart(engine: Engine) -> None:
    for kept in (engine.held, engine.parked, engine.stripped):
        kept.clear()


@pytest.fixture
def start(ws: Path, serve: Any) -> Iterator[Callable[..., Any]]:  # noqa: F811
    made = []

    def new(**options: Any) -> Any:
        engine, url = serve()
        rt: Any = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False, **options)
        rt.engine = engine
        made.append(rt)
        return rt
    yield new
    for rt in made:
        rt.close()


@pytest.fixture
def rt(start: Any) -> Any:
    rt = start()
    for name in (A, B):
        rt.tools.read(name)
    return rt


def joined(rt: Any) -> str:
    """The files as the last question had them. That nothing was refused is part of it: a refused question raises."""
    ask(rt)
    return "".join(text for _, text in rt.engine.joined)


@pytest.mark.parametrize("done", [False, True])
def test_a_reload_that_failed_is_not_loaded_the_second_time_either(rt: Any, done: bool) -> None:
    rt.yoink_brick(A)
    with Trouble(rt.engine, done=done):
        assert "alpha.py is not loaded: " in rt.handle_slash_command(f"/reload-brick {A}")["error"]
    assert rt._mounted == [B]
    assert rt.handle_slash_command(f"/reload-brick {A}")["ok"]
    assert 'name = "alpha"' in joined(rt) and not rt.engine.refused


@pytest.mark.parametrize("bookmarked", [False, True])
def test_a_reload_does_not_bring_the_text_from_before_a_failed_edit(rt: Any, bookmarked: bool) -> None:
    saved = rt.bookmark_session("before").node_id if bookmarked else ""
    with Trouble(rt.engine, EXTRACT), pytest.raises(RuntimeError, match="alpha.py is not loaded"):
        rt.tools.write(A, source(A, 99))
    assert A not in rt._ram_warm
    try:
        rt.reload_brick(A)
    except KeyError:
        rt.tools.read(A)
    assert "hidden_size = 99" in joined(rt) and "hidden_size = 7\n" not in joined(rt)
    if bookmarked:
        rt.switch_session(saved)
        assert "hidden_size = 7\n" in joined(rt) and not rt.engine.refused


def test_a_file_that_was_parked_and_whose_edit_failed(rt: Any) -> None:
    rt.yoink_brick(A)
    with Trouble(rt.engine, EXTRACT), pytest.raises(RuntimeError):
        rt.tools.write(A, source(A, 99))
    assert A not in rt._handles
    rt.tools.read(A)
    assert "hidden_size = 99" in joined(rt)


def test_an_edit_and_its_undo_with_a_server_that_did_not_answer(rt: Any) -> None:
    with Trouble(rt.engine, EVICT, done=True):
        rt.tools.write(A, source(A, 99))
    assert "hidden_size = 99" in joined(rt)
    rt.tools.write(A, source(A, 7))
    assert "hidden_size = 7\n" in joined(rt) and not rt.engine.refused


@pytest.mark.parametrize("done", [False, True])
def test_nothing_is_answered_from_the_old_text_after_a_failed_edit(rt: Any, done: bool) -> None:
    with Trouble(rt.engine, done=done):
        said = rt.agent_loop.dispatch_tool("write", {"path": A, "content": source(A, 99)})
    assert said["ok"] and said["not_loaded"].startswith("The file is written, but alpha.py is not loaded: ")
    assert "hidden_size = 7\n" not in joined(rt)


@pytest.mark.parametrize("done", [False, True])
def test_a_failed_edit_does_not_stop_the_next_question(rt: Any, done: bool) -> None:
    with Trouble(rt.engine, done=done), pytest.raises(RuntimeError, match="alpha.py is not loaded"):
        rt.tools.write(A, source(A, 99))
    assert 'name = "beta"' in joined(rt) and 'name = "alpha"' not in joined(rt)
    rt.tools.read(A)
    assert "hidden_size = 99" in joined(rt) and not rt.engine.refused


def test_parked_without_its_state_though_the_answer_was_an_error(rt: Any) -> None:
    saved = rt.bookmark_session("before").node_id
    with Trouble(rt.engine, OFFLOAD, done=True):
        rt.tools.write(A, source(A, 99))  # the saved branch needs the old brick, so it is parked
    assert rt.engine.stripped
    rt.switch_session(saved)
    rt.yoink_brick(B)
    assert "hidden_size = 7\n" in joined(rt) and not rt.engine.refused


def test_the_server_was_started_anew(rt: Any) -> None:
    before, bricks = joined(rt), dict(rt.engine.held)
    restart(rt.engine)
    assert joined(rt) == before and len(rt.engine.refused) == 1
    assert {h: rt.engine.held[h] for h in rt._active_engine_ids()} == {h: bricks[h] for h in rt._active_engine_ids()}  # the very same
    ask(rt)
    assert len(rt.engine.refused) == 1


def test_the_server_was_started_anew_and_one_file_does_not_fit(ws: Path, serve: Any) -> None:  # noqa: F811
    engine, url = serve()
    good, chats = engine.post, engine.chats

    def post(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == EXTRACT and len(chats) > 0 and "# FILE: beta.py" in body["body_text"]:
            return 500, {"error": "out of pages"}
        return good(path, body)
    engine.post = post  # type: ignore[method-assign]
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False)
    for name in (A, B, C):
        rt.tools.read(name)
    ask(rt)
    restart(engine)
    said = [ev["text"] for ev in ask(rt) if ev["type"] == "card_full"]
    assert len(said) == 1 and "beta.py is not loaded: " in said[0]
    assert "beta.py is not loaded: " in str(engine.chats[-1]["messages"]) and rt._mounted == [A, C]
    rt.close()


def test_rules_are_compiled_again_too(start: Any) -> None:
    rt = start(watch_mode="enforce")
    rt.tools.read(A)
    rt.watcher.compile_rules(t0_text=rt._t0_text, system_prompt=rt.system_prompt)
    ask(rt)
    restart(rt.engine)
    ask(rt)
    rt.watcher.compile_rules(t0_text=rt._t0_text, system_prompt=rt.system_prompt)
    assert rt.watcher.compiled_rule_handles() and rt.watcher.compiled_rule_handles() <= rt.engine.held.keys()


def test_a_refusal_for_another_reason_stays_one(rt: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(rt.engine, "refusal", lambda body: "something else")
    sent = len(rt.engine.extracts)
    with pytest.raises(Exception, match="409"):
        ask(rt)
    assert len(rt.engine.chats) == 1 and len(rt.engine.extracts) == sent


def test_a_server_that_cannot_list_its_bricks(rt: Any, monkeypatch: Any) -> None:
    """Such an adapter (`llama_adapter`) says only whether a reload went well."""
    for name in ("park_bricks", "bring_back"):
        monkeypatch.delattr(HeliosAdapter, name)
    rt.yoink_brick(A)
    handle = rt._handles[A]
    rt.engine.held.pop(handle)
    rt.reload_brick(A)
    assert 'name = "alpha"' in joined(rt) and not rt.engine.refused


@pytest.mark.parametrize("seed", range(12))
def test_whatever_goes_wrong_the_next_question_is_answered(rt: Any, ws: Path, seed: int) -> None:  # noqa: F811
    rnd, saved = random.Random(seed), [rt.bookmark_session("first").node_id]
    for step in range(25):
        name, do = rnd.choice([A, B, C]), rnd.choice("read write write undo park drop reload reload mark switch switch fork gc".split())
        paths = rnd.choice([[EXTRACT], [OFFLOAD], [RELOAD], [EVICT], []]) if rnd.random() < .3 else ["none"]
        with Trouble(rt.engine, *paths, done=rnd.random() < .5):
            try:
                if do == "read":
                    rt.tools.read(name)
                elif do in ("write", "undo"):
                    rt.tools.write(name, source(name, rnd.randrange(3) if do == "write" else 7))
                elif do in ("park", "drop") and name in rt._mounted:
                    rt.yoink_brick(name, keep_in_ram=do == "park")
                elif do == "reload" and name in rt._handles:
                    rt.reload_brick(name)
                elif do == "mark":
                    saved.append(rt.bookmark_session(f"m{step}").node_id)
                elif do in ("switch", "fork"):
                    (rt.switch_session if do == "switch" else rt.fork_session)(rnd.choice(saved))
                elif do == "gc":
                    rt.garbage_collect()
            except RuntimeError:
                pass
        ask(rt)
        assert not rt.engine.refused, (step, do, name, paths)
        assert len(rt.engine.joined) == 1 + len(rt._mounted)
