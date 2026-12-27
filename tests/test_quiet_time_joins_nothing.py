"""In the quiet time KVDeck stores files anew, one after the other. After each of them it had the whole deck joined on the server, though a
question brings the names of its bricks and never uses that copy. The copies filled the card, and the server dropped the text that the next
files were to be stored behind and read it again. CPU only, with the pretended server of test_after_an_edit.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import NAMES, Server, ask, edit, k, quiet, server, told, events_of  # noqa: F401 (fixtures)

JOIN = "/v1/kv/mount"


def joins(server: Server) -> int:  # noqa: F811
    return server.calls.count(JOIN)


def look(k: StudioKernel, server: Server) -> tuple[Any, ...]:  # noqa: F811
    """All that an answer can depend on: which files stand on the server, each with every token it was read behind, and what was said
    before the talk itself, which grows."""
    return dict(server.bricks), list(server.read), server.said[-1].split("User:")[0], server.asked_over[-1], dict(k._active_helios_ids)


def request_of(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> bytes:  # noqa: F811
    """What a question sends, without the talk before it and the name that each question gets anew."""
    sent: list[bytes] = []
    with monkeypatch.context() as m:
        chat = server.chat
        m.setattr(server, "chat", lambda body: (sent.append(json.dumps({x: v for x, v in body.items() if x != "kvlink_agent_id"}).encode()), chat(body))[1])
        events = list(k.stream_chat("Which files hold the old line?", enable_tools=False, context_mode="kv_os", allow_native_bricks=True, ephemeral=True, history=[]))
    assert len(sent) == 1 and not [e for e in events if e[0] == "error"]
    return sent[0]


def test_files_stored_anew_are_not_joined(k: StudioKernel, server: Server) -> None:  # noqa: F811
    edit(k)
    ask(k)
    n, m = joins(server), len(server.read)
    quiet(k)
    assert len(server.read) >= m + 2, "nothing was stored anew: this shows nothing"
    assert joins(server) == n


def test_a_change_of_the_deck_is_joined_as_before(k: StudioKernel, server: Server) -> None:  # noqa: F811
    """It tells at once if the server has lost a file."""
    n = joins(server)
    (k.workspace_root / "oak.md").write_text("The oak stands alone.\n" * 90, encoding="utf-8")
    k.mount_file("oak.md")
    assert joins(server) > n


# behind pieces the second row would not begin where the first one did: `test_store_behind.test_a_join_in_the_quiet_time_changes_nothing`
@pytest.mark.parametrize("server", ["behind text"], indirect=True)
def test_the_same_files_are_stored_behind_the_same_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    def row() -> tuple[Any, ...]:
        for step in range(3):
            edit(k, NAMES[step], f"line {step}")
            ask(k)
            quiet(k)
            told(events_of(k))
        return (*look(k, server), request_of(k, server, monkeypatch))

    first = row()
    for step in range(3):  # back to the start
        edit(k, NAMES[step], "between")
    ask(k)
    quiet(k)
    server.read.clear()
    a = row()
    n = joins(server)
    for step in range(3):
        edit(k, NAMES[step], "between")
    ask(k)
    quiet(k)
    once = StudioKernel._sync_kv_once
    monkeypatch.setattr(StudioKernel, "_sync_kv_once", lambda s, *x, **kw: once(s, *x, **({**kw, "skip_mount": False} if s._doing.repair else kw)))
    server.read.clear()
    b = row()
    assert joins(server) > n, "the old way was not played"
    assert a == b and first[0].keys() == a[0].keys()
    assert len(a[-1]) > 1000 and b"kvlink_brick_ids" in a[-1]


def test_a_server_that_is_told_no_names_still_gets_its_join(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    edit(k)
    ask(k)
    monkeypatch.setattr(HeliosAdapter, "supports_brick_ids", False)
    n, m = joins(server), len(server.read)
    quiet(k)
    assert len(server.read) > m and joins(server) > n
