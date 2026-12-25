"""Files leave a full card for the computer's memory only as far as the model server may grow. CPU only, pretended /proc and server."""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from kvlink import host_memory
from kvlink.studio.adapters import HeliosAdapter

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import aside, ask, k, lines, short_of  # noqa: F401
from test_os_brick_fronts import A, B, serve, typed, ws  # noqa: F401
from test_parked_files import GIB, PAGES, STATE

LIMITS_ARE_TESTED = True
SIZE = PAGES + STATE  # a file of the pretended server


@pytest.fixture()
def limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Program 7 runs in a/b. limits("a", "memory.max", 5) sets one."""
    proc, groups = tmp_path / "proc", tmp_path / "groups"
    (proc / "7").mkdir(parents=True), (groups / "a" / "b").mkdir(parents=True)
    (proc / "7" / "cgroup").write_text("0::/a/b\n", encoding="utf-8")
    monkeypatch.setattr(host_memory, "PROC", proc), monkeypatch.setattr(host_memory, "CGROUPS", groups)
    return lambda place, name, value: (groups / place / name).write_text(f"{value}\n", encoding="utf-8")


def test_the_nearest_limit_counts_the_soft_one_and_those_above_too(limits) -> None:
    assert host_memory.limit_room(7) is None and host_memory.limit_room(8) is None
    limits("a/b", "memory.max", "max"), limits("a/b", "memory.current", 30 * GIB)
    assert host_memory.limit_room(7) is None
    limits("a", "memory.max", 40 * GIB), limits("a", "memory.current", 31 * GIB)
    assert host_memory.limit_room(7) == 9 * GIB
    limits("a/b", "memory.high", 32 * GIB)
    assert host_memory.limit_room(7) == 2 * GIB
    limits("a/b", "memory.stat", f"anon 5\ninactive_file {GIB}")
    assert host_memory.limit_room(7) == 3 * GIB
    limits("a/b", "memory.high", 20 * GIB)
    assert host_memory.limit_room(7) == 0


@pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="Linux only")
def test_the_program_at_a_port_is_found() -> None:
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        assert host_memory.pid_at_port(port) == os.getpid()
    assert host_memory.pid_at_port(port) is None


@pytest.mark.parametrize("how", ["the server says it", "its limit is read"])
def test_at_the_limit_files_are_put_away_and_the_server_does_not_grow(k, limits, monkeypatch, how) -> None:
    """The computer has plenty of memory, the server may take one file more."""
    room = SIZE + SIZE // 2
    if how == "its limit is read":
        limits("a/b", "memory.max", 30 * GIB)
        monkeypatch.setattr(host_memory, "pid_at_port", lambda port: 7)

    def grown() -> int:
        return sum(b["ram_bytes"] for b in k.server.held.values())

    def numbers(real=k.server.metrics) -> dict:
        limits("a/b", "memory.current", 30 * GIB - host_memory.LIMIT_SPARE - room + grown())
        return {**real(), **({"flare_kvlink_ram_room_bytes": max(0, room - grown())} if how == "the server says it" else {})}

    monkeypatch.setattr(k.adapter, "metrics", numbers)
    short_of(k, 3)
    said = lines(ask(k))
    assert said == ["Card full: 3 files you have not used for a while were moved, 1 to the computer's memory. The other 2 will be read again when needed."]
    assert grown() == SIZE and aside(k) == ["tree00.py", "tree01.py", "tree02.py"]
    k.server.others = 0
    assert not [p for e, p in ask(k, "what do tree00.py, tree01.py and tree02.py do?") if e == "error"] and not aside(k)


def test_the_server_is_looked_for_once_and_again_when_it_was_started_anew(limits, monkeypatch) -> None:
    ad, asked = HeliosAdapter(base_url="http://127.0.0.1:9"), []
    monkeypatch.setattr(ad, "metrics", lambda: {})
    monkeypatch.setattr(host_memory, "pid_at_port", lambda port: asked.append(port) or 7)
    limits("a", "memory.max", 5 * GIB), limits("a", "memory.current", GIB)
    assert [ad.server_room() for _ in range(3)] == [4 * GIB - host_memory.LIMIT_SPARE] * 3 and asked == [9]
    (host_memory.PROC / "7").rename(host_memory.PROC / "8")
    monkeypatch.setattr(host_memory, "pid_at_port", lambda port: asked.append(port) or 8)
    assert ad.server_room() == 4 * GIB - host_memory.LIMIT_SPARE and asked == [9, 9]


def test_in_the_terminal_a_file_leaves_the_card_also_at_the_limit(ws, serve, monkeypatch) -> None:  # noqa: F811
    engine, url = serve()
    monkeypatch.setattr(HeliosAdapter, "server_room", lambda self: 0)
    typed(ws, url, f"/mount {A}", f"/mount {B}", f"/yoink {A}", f"/mount {A}")
    assert not engine.parked and not [p for p, _ in engine.requests if p == "/v1/kv/offload"]
    assert engine.chats and not engine.refused and len(engine.chats[-1]["kvlink_brick_ids"]) == len(set(engine.chats[-1]["kvlink_brick_ids"])) >= 3


def test_moving_a_file_by_hand_is_refused_at_the_limit(k, monkeypatch) -> None:
    monkeypatch.setattr(k.adapter, "metrics", lambda: {"flare_kvlink_ram_room_bytes": 1000})
    res = k.apply_ids("offload", [k.ids["tree00.py"]])
    assert not res["ok"] and "no memory left" in json.dumps(res) and not [x for x in k.server.log if x[0] == "out"]
