"""A stored file keeps something of what stood in front of it when it was made, its name above all. So when a file is hidden, or a
passage is cut out, nothing goes to a model any more that was made behind it before: no brick, no list of names, no line about
an earlier edit, no answer that rests on it. No model and no graphics card.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.old_answers import WITHHELD
from test_cuts import no_graphics_card  # noqa: F401
from test_os_brick_fronts import Engine, serve  # noqa: F401
from test_os_cuts import cut_in_the_studio, home  # noqa: F401

WORD = "zebra_word"
RULES: dict[str, Any] = {"version": 1, "default_file_mode": "rw", "rules": []}


class Text(OpenAIFallbackAdapter):
    """A server that takes text and holds no bricks."""

    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:9")
        self.asked: list[str] = []
        self.says = "All right."

    def health(self) -> dict[str, Any]:
        return {"ok": True, "live": True, "model_id": "m"}

    def stream_completion(self, model_id: str, messages: Any, **more: Any) -> Iterator[dict[str, Any]]:
        self.asked.append(json.dumps(messages))
        yield {"type": "content", "delta": self.says}
        yield {"type": "done"}


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".kvstudio").mkdir(parents=True)
    hide(root)
    (root / "zz_open.py").write_text(f"def {WORD}(): return 1\n\n\ndef plain(): return 3\n")
    (root / "zz_help.py").write_text("def helps(z):\n    return z * 4242\n")
    (root / "zz_third.py").write_text("def third(z):\n    return z * 777\n")
    return root


def hide(ws: Path, *names: str) -> None:
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": list(names)}))


def show(rt: Any, ws: Path) -> None:
    hide(ws)
    rt.rules.take_over_files()  # by hand a rule can only be made stricter while a chat runs


@pytest.fixture
def start(monkeypatch: Any) -> Iterator[Callable[..., Any]]:
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)  # whatever this computer has free
    made = []

    def new(folder: Path, adapter: Any = None, **options: Any) -> Any:
        engine = Engine()
        if adapter is None:
            adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
            monkeypatch.setattr(adapter, "_post", engine.post)
            monkeypatch.setattr(adapter, "list_engine_bricks", lambda: {"status": 200, "data": {"bricks": [
                {"brick_id": h, "tier": "ram" if h in engine.parked else "vram", "vram_bytes": 1, "state_stripped": h in engine.stripped, "n_tokens": 1, "n_pages": 1}
                for h in engine.held]}})
        rt: Any = KVOSRuntime(folder, adapter, offline=True, enable_time_machine=False, **options)
        rt.engine = engine
        made.append(rt)
        return rt

    yield new
    for rt in made:
        rt.close()


def read(rt: Any, *names: str) -> None:
    for name in names:
        assert rt.agent_loop.dispatch_tool("read", {"path": name})["ok"]


def ask(rt: Any) -> None:
    with contextlib.suppress(OSError):
        list(rt.run_turn("Well?"))


def joined(rt: Any) -> str:
    return "".join(str(rt.engine.held.get(i)) for i in rt._active_engine_ids())


# --- bricks of `kvdeck chat` ---


@pytest.mark.parametrize("not_listed", ["more than 200 files", "made after the start"])
@pytest.mark.parametrize("what", ["loaded", "taken out before", "help parked", "switch back"])
def test_no_file_stays_behind_a_hidden_one(ws: Path, start: Any, what: str, not_listed: str) -> None:
    """The list of files before all bricks was made anew when it named the hidden file, and with it all bricks. A file that
    it does not name was missed, and what had been compiled behind that file went on being used."""
    late = (ws / "zz_open.py").read_text()
    if not_listed == "more than 200 files":
        for i in range(205):
            (ws / f"a{i:03}.txt").write_text(f"row {i}\n")
    else:
        (ws / "zz_open.py").unlink()
    rt = start(ws)
    read(rt, "zz_third.py")
    (ws / "zz_open.py").write_text(late)
    read(rt, "zz_open.py", "zz_help.py")
    assert "zz_open" not in rt._t0_text and WORD in joined(rt)
    one = rt.bookmark_session("one").node_id if what == "switch back" else ""
    if what in ("taken out before", "switch back"):
        rt.yoink_brick("zz_open.py")
    if what in ("help parked", "switch back"):
        rt.yoink_brick("zz_help.py")
    hide(ws, "zz_open.py")
    if what == "help parked":
        assert rt.reload_brick("zz_help.py")["ok"]
    elif what == "switch back":
        assert rt.switch_session(one)["ok"] and WORD not in joined(rt)
    ask(rt)
    assert "zz_help.py" in rt._mounted and "4242" in joined(rt) and "zz_third.py" in rt._mounted
    assert WORD not in joined(rt) and "zz_open" not in joined(rt)
    n = len(rt.engine.extracts)
    ask(rt)
    assert len(rt.engine.extracts) == n  # once is enough


def test_a_file_behind_a_shown_one_is_not_compiled_again(ws: Path, start: Any) -> None:
    rt = start(ws)
    read(rt, "zz_open.py", "zz_help.py")
    hide(ws, "zz_third.py")
    ask(rt)
    n = len(rt.engine.extracts)
    hide(ws)
    ask(rt)
    assert len(rt.engine.extracts) == n and WORD in joined(rt)


# --- lines about earlier edits, and earlier answers ---


def said(rt: Any, who: str) -> str:
    if who == "Pi":
        d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
        body = {"messages": [{"role": "user", "content": "Well?", "timestamp": 5}], "user_text": "Well?"}
        return str({k: v for k, v in d.handle_prepare_turn(body).items() if k != "status"})
    if who == "Pi shortens":
        res = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9").handle_compact({})
        return str(res["summary"])
    if who == "oracle":
        assert rt.agent_loop.dispatch_tool("consult_oracle", {"question": "What now?"})["ok"]
        return str(rt.heard[-1])
    ask(rt)
    return str(rt.adapter.asked[-1])


@pytest.mark.parametrize("how", ["hidden", "cut"])
@pytest.mark.parametrize("who", ["chat", "Pi", "Pi, a new start", "Pi shortens", "oracle"])
def test_lines_about_an_earlier_edit(ws: Path, start: Any, who: str, how: str) -> None:
    def begin() -> Any:
        heard: list[Any] = []
        rt = start(ws, Text(), oracle_fn=lambda *a, **k: (heard.append((a, k)), "Yes.")[1])
        rt.heard = heard
        return rt
    rt, who, anew = begin(), who.partition(",")[0], "," in who
    read(rt, "zz_open.py", "zz_help.py")
    for name, old, new in (("zz_open.py", f"{WORD}(): return 1", f"{WORD}(secret_arg=5): return 2"), ("zz_help.py", "helps(z)", "helps(z, helping=1)")):
        assert rt.agent_loop.dispatch_tool("edit", {"path": name, "old_text": old, "new_text": new})["ok"]
    assert "secret_arg" in said(rt, who)
    if how == "hidden":
        hide(ws, "zz_open.py")
    else:
        cut_in_the_studio(ws, "zz_open.py", what=f"def {WORD}(secret_arg=5): return 2")
    if anew:
        rt.close()
        rt = begin()
    now = said(rt, who)
    assert "secret_arg" not in now and WORD not in now and "helping=1" in now
    if how == "hidden":
        assert "zz_open" not in now
        show(rt, ws)
        assert "secret_arg" in said(rt, who)  # nothing was deleted


def test_an_answer_that_rests_on_a_file_that_is_hidden_now(ws: Path, start: Any) -> None:
    rt = start(ws, Text())
    rt.adapter.says = f"It has {WORD}."
    read(rt, "zz_help.py")
    ask(rt)
    read(rt, "zz_open.py")
    ask(rt)
    rt.yoink_brick("zz_open.py", keep_in_ram=False)
    ask(rt)  # without the file, but with the answer that rests on it
    ask(rt)
    assert rt.adapter.asked[-1].count(f"It has {WORD}.") == 3
    hide(ws, "zz_open.py")
    lines = [ev.get("text") or "" for ev in rt.run_turn("Well?")]
    assert rt.adapter.asked[-1].count(f"It has {WORD}.") == 1 and rt.adapter.asked[-1].count(json.dumps(WITHHELD)[1:-1]) == 3
    assert [line for line in lines if line.startswith("3 earlier answers are left out")]
    ask(rt)
    assert rt.adapter.asked[-1].count(f"It has {WORD}.") == 2  # the answers since then are clean
    show(rt, ws)
    ask(rt)
    assert WITHHELD not in rt.adapter.asked[-1]


# --- the studio ---


def test_the_list_of_names_when_all_loaded_files_are_short(tmp_path: Path, serve: Any) -> None:  # noqa: F811
    """Short files go along as text, so no brick had the list in its front, and it was not looked at again."""
    root = tmp_path / "p"
    root.mkdir()
    for name in ("ash", "birch", "cedar"):
        (root / f"{name}.py").write_text(f"def of_{name}(): return 1\n")
    engine, url = serve()
    adapter = HeliosAdapter(base_url=url)
    adapter.health()
    k = StudioKernel(root, adapter=adapter, state_dir=tmp_path / "s", guardrails=GuardrailsEngine(root, audit_path=tmp_path / "s/a.jsonl", floor_path=tmp_path / "none.json"))
    try:
        for name in ("ash", "birch"):
            k.mount_file(f"{name}.py")

        def question() -> str:
            list(k.stream_chat("Well?", enable_tools=False, context_mode="kv_os"))
            return str(engine.joined) + str(engine.chats[-1])

        assert "of_cedar" in question() and "of_cedar" in question()
        policy = {**k.guardrails.get_policy(), "locked_paths": ["cedar.py"]}
        k.update_guardrails_policy(policy, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        now = question()
        assert "of_cedar" not in now and "cedar.py" not in now and "of_ash" in now
        n = len(engine.extracts)
        question()
        assert len(engine.extracts) == n
    finally:
        k.close()


def test_a_note_that_the_model_wrote_with_the_file(tmp_path: Path, serve: Any) -> None:  # noqa: F811
    """The working memory. A note of the model rests on what it had in front of it; one that the person writes rests on nothing."""
    root, state = tmp_path / "p", tmp_path / "s"
    root.mkdir()
    for name in ("ash", "cedar"):
        (root / f"{name}.py").write_text(f"def of_{name}(): return 1\n")
    engine, url = serve()

    def begin() -> StudioKernel:
        adapter = HeliosAdapter(base_url=url)
        adapter.health()
        return StudioKernel(root, adapter=adapter, state_dir=state, guardrails=GuardrailsEngine(root, audit_path=state / "a.jsonl", floor_path=tmp_path / "none.json"))

    def rules(k: StudioKernel, *hidden: str) -> None:
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": list(hidden)}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")

    def note(k: StudioKernel, text: str, **who: str) -> Any:
        return k.update_working_memory([{"op": "add", "text": text}], **who)

    def question(k: StudioKernel) -> str:
        engine.joined = None
        list(k.stream_chat("Well?", enable_tools=False, context_mode="kv_os"))
        return str(engine.joined) + str(engine.chats[-1])

    k = begin()
    try:
        k.mount_file("ash.py")
        note(k, "first_note about ash")
        k.mount_file("cedar.py")
        note(k, "second_note: cedar gives 1")
        note(k, "third_note of the person", actor="human")
        assert all(n in question(k) for n in ("first_note", "second_note", "third_note"))
        rules(k, "cedar.py")
        now = question(k)
        assert "second_note" not in now and "first_note" in now and "third_note" in now and "second_note" not in question(k)
        assert "second_note" in str(k.working_memory.snapshot()["sections"])  # the person sees it
        assert "second_note" not in str(note(k, "fourth_note")["snapshot"])
        k._save_persisted_snapshots()
        k.select_thread(k.active_thread_id)
        assert "second_note" not in question(k)
        rules(k)
        assert "second_note" in question(k)
    finally:
        k.close()


@pytest.mark.parametrize("restart", [False, True])
def test_the_result_of_a_tool_that_comes_back_with_its_conversation(tmp_path: Path, serve: Any, restart: bool) -> None:  # noqa: F811
    """It was mounted from the graph again, which had not noted what files are in it."""
    root, state = tmp_path / "p", tmp_path / "s"
    root.mkdir()
    (root / "ash.py").write_text("def of_ash(): return 1\n")
    (root / "cedar.py").write_text("def of_cedar(): return 1\n")
    engine, url = serve()

    def begin() -> StudioKernel:
        adapter = HeliosAdapter(base_url=url)
        adapter.health()
        return StudioKernel(root, adapter=adapter, state_dir=state, guardrails=GuardrailsEngine(root, audit_path=state / "a.jsonl", floor_path=tmp_path / "none.json"))

    k = begin()
    try:
        engine.script = [[("read_workspace_file", {"path": "cedar.py"})]]
        list(k.stream_chat("Well?", enable_tools=True, context_mode="kv_os"))
        first = k.active_thread_id
        k.fork_thread()
        if restart:
            k.close()
            k = begin()
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["cedar.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        k.select_thread(first)
        at = len(engine.requests)
        list(k.stream_chat("Well?", enable_tools=False, context_mode="kv_os"))
        held = {b["brick_id"]: b["body_text"] for path, b in engine.requests if path == "/v1/kv/extract" and "body_text" in b}
        sent = [json.dumps(b) + "".join(held.get(i, "") for i in b.get("kvlink_brick_ids") or ()) for path, b in engine.requests[at:]]
        assert sent and not [s for s in sent if "of_cedar" in s]
    finally:
        k.close()


def test_a_note_in_the_terminal(ws: Path, start: Any) -> None:
    rt = start(ws, Text())
    read(rt, "zz_help.py")
    assert rt.agent_loop.dispatch_tool("kv.update_memory", {"ops": [{"op": "add", "text": "first_note"}]})["ok"]
    read(rt, "zz_open.py")
    assert rt.agent_loop.dispatch_tool("kv.commit_turn", {"summary": "second_note", "keep_facts": ["third_note"]})["ok"]
    ask(rt)
    assert all(n in rt.adapter.asked[-1] for n in ("first_note", "second_note", "third_note"))
    node = rt.bookmark_session("one").node_id
    hide(ws, "zz_open.py")
    for _ in range(2):
        now = said(rt, "chat")
        assert "first_note" in now and "second_note" not in now and "third_note" not in now
        assert rt.switch_session(node)["ok"]


def test_what_kvdeck_notes_at_a_compaction(ws: Path, start: Any) -> None:
    rt = start(ws, Text())
    read(rt, "zz_open.py", "zz_help.py")
    assert rt.agent_loop.dispatch_tool("edit", {"path": "zz_open.py", "old_text": f"{WORD}():", "new_text": f"{WORD}(secret_arg=5):"})["ok"]
    rt.yoink_brick("zz_open.py", keep_in_ram=False)
    rt.perform_context_wrap(reason="test")
    assert "secret_arg" in said(rt, "chat")
    hide(ws, "zz_open.py")
    now = said(rt, "chat")
    assert "zz_open" not in now and "secret_arg" not in now
