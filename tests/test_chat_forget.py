"""`/forget FILE` in `kvdeck chat`: the text leaves the chat, its bookmarks and the server, also where it stands in front of other files.

CPU only, against the pretended servers of test_chat_behind_held_text.py and test_two_kvdecks.py.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.cli import main
from kvlink.os_core.forget import STAYS
from test_chat_behind_held_text import FIRST, OWN, ask_quietly, fronts, load, rt, sent_with, start  # noqa: F401 (fixtures)
from test_kept_files import FILES
from test_os_brick_fronts import check, repair_all, serve, source  # noqa: F401
from test_two_kvdecks import chat, turns  # noqa: F401

SECRET = OWN.format("birch")


def with_text(rt: Any, words: str = SECRET) -> list[str]:  # noqa: F811
    """Pieces on the server that hold these words or were read behind them."""
    return [h for h, made in rt.engine.held.items() if words in "".join(map(str, made))]


def in_memory(rt: Any, words: str) -> list[str]:  # noqa: F811
    texts = {"sources": rt._file_sources, "made": rt._compiled, "tracker": rt.cow_tracker._source_cache, "fronts": rt.repairs._store._texts, "records": rt.repairs._made}
    return [name for name, books in texts.items() if words in repr(books)]


@pytest.mark.parametrize("was", ["loaded", "parked", "gone"])
def test_the_text_is_gone_everywhere(start: Any, was: str) -> None:  # noqa: F811
    rt = start(*FIRST)
    if was != "loaded":
        rt.yoink_brick("birch.md", keep_in_ram=was == "parked")
    load(rt, "oak")
    assert len(with_text(rt)) >= 6
    n = len(rt.engine.extracts)
    said = rt.handle_slash_command("/forget birch.md")
    assert said["ok"] and with_text(rt) == [] and in_memory(rt, SECRET) == []
    assert said["read_again"] == [f"{f}.md" for f in [*FIRST[2:], "oak"]] and not sent_with(rt, SECRET, n)
    assert said["output"].startswith(f"birch.md is forgotten: it is not loaded or parked any more, and not on the model server. {STAYS}\n7 files that were stored behind it are stored anew.")
    assert [*fronts(rt)] == [f for f in FIRST if f != "birch"] + ["oak"] and (rt.workspace_root / "birch.md").exists()
    ask_quietly(rt)
    load(rt, "pine")
    assert repair_all(rt) == 0 and not sent_with(rt, SECRET, n)
    check(rt)


def test_a_bookmark_does_not_bring_it_back(start: Any) -> None:  # noqa: F811
    rt = start(*FIRST[:4])
    rt.bookmark_session("before")
    rt.yoink_brick("elm.md")
    n = len(rt.engine.extracts)
    assert rt.handle_slash_command("/forget birch.md")["ok"]
    rt.handle_slash_command("/switch before")
    assert [*fronts(rt)] == ["ash", "cedar", "elm"] and not sent_with(rt, SECRET, n) and with_text(rt) == []
    check(rt)


def test_a_parked_file_behind_it_comes_back_without_it(start: Any) -> None:  # noqa: F811
    rt = start(*FIRST[:4])
    rt.yoink_brick("cedar.md")
    assert rt.handle_slash_command("/forget birch.md")["read_again"] == ["elm.md"]
    assert rt.handle_slash_command("/reload-brick cedar.md")["ok"] and with_text(rt) == [] and "cedar" in fronts(rt)
    check(rt)


def test_it_can_be_loaded_again(start: Any) -> None:  # noqa: F811
    rt = start(*FIRST[:4])
    rt.handle_slash_command("/forget ./birch.md")
    assert rt.handle_slash_command("/mount birch.md")["ok"] and "birch" in fronts(rt)


def test_a_part_of_the_file_goes_too(start: Any) -> None:  # noqa: F811
    rt = start("ash")
    rt.mount_file_text("birch.md::one", f"# SURGICAL AST SLICE: one\n{SECRET}\n")
    load(rt, "oak")
    assert rt.handle_slash_command("/forget birch.md")["ok"] and with_text(rt) == [] and [*fronts(rt)] == ["ash", "oak"]


@pytest.mark.parametrize("typed, said", [("/forget", "Usage: /forget <file>"), ("/forget nothing.md", "nothing.md is not known in this chat. Loaded: ash.md.")])
def test_what_cannot_be_forgotten(start: Any, typed: str, said: str) -> None:  # noqa: F811
    res = start("ash").handle_slash_command(typed)
    assert not res["ok"] and res["error"] == said


def test_what_the_chat_began_with_is_named(start: Any) -> None:  # noqa: F811
    rt = start()
    (rt.workspace_root / "AGENTS.md").write_text("Be kind.\n")
    rt.reload_discovery()
    rt._t0_handle, rt._t0_text = None, ""
    load(rt, "AGENTS")
    assert "text that this chat began with" in rt.handle_slash_command("/forget AGENTS.md")["output"]
    load(rt, "oak")
    assert "began with" not in rt.handle_slash_command("/forget oak.md")["output"]


def test_another_chat_that_has_it_is_named_and_can_forget_it_too(chat: Any) -> None:  # noqa: F811
    a, b = chat(), chat()
    said = b.handle_slash_command(f"/forget {FILES[1]}")["output"]
    assert "Another KVDeck of yours (chat, project “ws”) has" in said and said.endswith(f"In a chat that is /forget {FILES[1]}; otherwise it goes when the chat ends.")
    assert not [h for h in a.server.held if FILES[1] in h], "it goes, whoever has it"
    assert turns(a) and [h for h in a.server.held if FILES[1] in h], "as it says"
    assert "Another KVDeck" not in a.handle_slash_command(f"/forget {FILES[1]}")["output"]
    assert turns(a) == turns(b) == 0 and not [h for h in a.server.held if FILES[1] in h]


def test_a_program_cannot_forget(tmp_path: Path, serve: Any) -> None:  # noqa: F811
    """Over `--mode rpc` a program speaks, not the person. And there is no tool of that name."""
    engine, url = serve()
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/a.py").write_text(source("a.py"))
    lines = [{"type": "slash", "command": c} for c in ("/mount a.py", "/forget a.py", "forget a.py", " / forget a.py")]
    out = io.StringIO()
    main(["chat", "--workspace", str(tmp_path / "ws"), "--backend", url, "--sidecar", url, "--no-canary", "--mode", "rpc"],
         stdin=io.StringIO("".join(json.dumps(line) + "\n" for line in lines)), stdout=out)
    said = [row for row in map(json.loads, out.getvalue().splitlines()) if row.get("command") == "slash"]
    assert [row["success"] for row in said] == [True, False, False, False] and "Only the person" in said[1]["error"]
    assert any("a_py" in h or "a.py" in h for h in engine.held) or not engine.held


def test_no_tool_forgets(start: Any) -> None:  # noqa: F811
    assert "forget" not in json.dumps([t["function"]["name"] for t in start("ash").agent_loop.openai_tool_schemas()])
