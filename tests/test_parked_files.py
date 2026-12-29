"""A file that is moved from the card to the computer's memory comes back as the same file, with its recurrent state.

CPU only. The real kernel and the real client run against a pretended server that can run short of memory and then deletes
moved-out bricks without saying so, like Flare.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import adapters
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

GIB, PAGES, STATE = 1 << 30, 10 * 680 * 1024, 62 << 20


class Server:
    """Flare's rules for bricks: one in memory cannot be joined, and a compile puts a whole new brick in its place."""

    def __init__(self, meminfo: Path) -> None:
        self.held: dict[str, dict] = {}
        self.log: list[tuple[str, str]] = []
        self.meminfo, self.free = meminfo, 60 * GIB
        self.floor, self.refuse, self.silent, self.steps, self.joined = 14 * GIB, 0, False, [], []
        self.say()

    def say(self) -> None:
        used = sum(b["ram_bytes"] for b in self.held.values())
        self.meminfo.write_text(f"MemTotal: {128 * GIB // 1024} kB\nMemAvailable: {(self.free - used) // 1024} kB\n")

    def left(self) -> int:
        return self.free - sum(b["ram_bytes"] for b in self.held.values())

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        ids = body.get("brick_ids") or []
        if path == "/v1/kv/extract":
            h = body["brick_id"]
            self.log.append(("compile", h))
            self.held[h] = dict(
                brick_id=h, tier="vram", n_tokens=640, n_pages=10, orig_pos_offset=len(body.get("primer_text") or ""),
                vram_bytes=PAGES + STATE, ram_bytes=0, state_stripped=False, core_parameters_digest="d", created_at_ms=len(self.log),
            )
            return 200, {"n_tokens": 640, "n_pages": 10, "extract_ms": 1.0}
        if path == "/v1/kv/offload":
            if self.refuse:
                self.refuse -= 1
                return 507, {"error": "ram offload rejected"}
            for h in ids:
                size = PAGES + (0 if body.get("strip_state") else STATE)
                for old in [x for x, b in self.held.items() if b["tier"] == "ram" and x != h]:
                    if self.left() - size < self.floor:
                        del self.held[old]  # without a word
                if self.left() - size < self.floor:
                    return 507, {"error": "ram offload rejected"}
                self.held[h].update(tier="ram", ram_bytes=size, vram_bytes=0, state_stripped=bool(body.get("strip_state")))
                self.log.append(("out", h))
            self.say()
            return 200, {"offloaded": ids, "results": []}
        if path == "/v1/kv/reload":
            for h in ids:
                if h not in self.held:
                    return 400, {"error": f"unknown brick_id {h}"}
                b = self.held[h]
                b.update(tier="vram", vram_bytes=PAGES + (0 if b["state_stripped"] else STATE), ram_bytes=0)
                self.log.append(("back", h))
            self.say()
            return 200, {"reloaded": ids}
        if path == "/v1/kv/evict":
            for h in ids:
                self.held.pop(h, None)
            self.say()
        if path == "/tokenize":
            return 404, {}
        return 200, {"ok": True, "total_tokens": 1, "total_pages": 1, "checkpoint_id": "c"}

    def bricks(self) -> dict:
        if self.silent:
            return {"supported": False, "status": 503, "error": "no answer"}
        return {"supported": True, "status": 200, "data": {"bricks": [dict(b) for b in self.held.values()]}}

    def answer(self, *a, brick_ids=None, **kw):
        """A request with a brick that is not on the card, whole, is refused, as Flare does."""
        for h in brick_ids or []:
            assert self.held[h]["tier"] == "vram" and not self.held[h]["state_stripped"], f"409: {h}"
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
    for n in ("ash", "birch", "cedar", "elm"):
        (ws / f"{n}.py").write_text("".join(f"{n}_{i} = {i}  # the {n} grows by the river\n" for i in range(60)), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, ad = Server(tmp_path / "meminfo"), HeliosAdapter(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(ad, "_post", server.post)
    monkeypatch.setattr(ad, "list_engine_bricks", server.bricks)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m"})
    monkeypatch.setattr(ad, "stream_completion", server.answer)
    monkeypatch.setattr(ad, "metrics", lambda: {})
    kernel = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
    kernel.server = server  # type: ignore[attr-defined]
    kernel.ids = {n: kernel.mount_file(f"{n}.py")["brick"]["id"] for n in ("ash", "birch", "cedar")}  # type: ignore[attr-defined]
    kernel.sync_kv(skip_mount=True)
    server.log.clear()
    yield kernel
    kernel.close()


def out(k: StudioKernel, *names: str) -> dict:
    return k.apply_ids("offload", [k.ids[n] for n in names], target="ram")


def handle(k: StudioKernel, name: str) -> str:
    return next(h for h, key in k.adapter._id_to_key.items() if key[0] == k.ids[name] and h in k.server.held)


def did(k: StudioKernel) -> list[str]:
    return [what for what, _ in k.server.log]


def test_the_same_brick_comes_back_with_its_state(k) -> None:
    h, before = handle(k, "birch"), dict(k.server.held[handle(k, "birch")])
    assert out(k, "birch")["ok"]
    parked = k.vault_bricks[k.ids["birch"]]
    assert (parked["residency"], parked["state_kind"], parked["ram_bytes"]) == ("RAM_WARM", "WHOLE", PAGES + STATE)
    k.mount_entity(k.ids["birch"])
    assert did(k) == ["out", "back"] and k.server.held[h] == before
    assert k._active_helios_ids[k.ids["birch"]] == h and not k.adapter._away and not k._in_memory


def test_a_deck_of_two_is_joined_as_if_nothing_had_moved(k, monkeypatch) -> None:
    modes = []
    monkeypatch.setattr(k.adapter, "mount_bus", lambda ids, compose_mode="", **kw: modes.append(compose_mode) or {
        "checkpoint_id": "c", "compose_ms": 1.0, "total_tokens": 1, "total_pages": 1})
    k.evict_brick(k.ids["ash"]), k.evict_brick(k.ids["cedar"])
    k.sync_kv()
    never_moved = modes[-1]
    out(k, "birch")
    k.mount_entity(k.ids["birch"])
    k.sync_kv()
    assert modes[-1] == never_moved == "naive_last" and "back" in did(k)


def test_short_of_memory_it_leaves_without_state_and_is_compiled_before_use(k) -> None:
    k.server.free = host_memory.ram_floor_gib() * GIB + 30 * (1 << 20)  # room for the pages, not for the state
    k.server.floor = 0
    k.server.say()
    out(k, "birch")
    assert k.vault_bricks[k.ids["birch"]]["state_kind"] == "STRIPPED" and k.adapter._away
    k.mount_entity(k.ids["birch"])
    assert did(k)[-1] == "compile" and not k.server.held[handle(k, "birch")]["state_stripped"]
    b = next(b for b in k.active_bricks if b["id"] == k.ids["birch"])
    assert not adapters.came_without_state(b) and not k.adapter._away
    k.server.log.clear()
    k.sync_kv(skip_mount=True)
    assert did(k) == []


def test_the_server_refuses_the_state(k) -> None:
    k.server.refuse = 1
    assert out(k, "ash")["ok"] and k.vault_bricks[k.ids["ash"]]["state_kind"] == "STRIPPED"
    k.server.refuse = 2
    assert not out(k, "birch")["ok"] and k.ids["birch"] in [b["id"] for b in k.active_bricks]


def test_a_file_the_server_deletes_silently_is_noticed_and_compiled(k) -> None:
    lost = []
    emit = k.emit
    k.emit = lambda event, data, *a, **kw: (lost.append(data["lost"]) if event == "kv_offload" else None, emit(event, data, *a, **kw))[1]
    out(k, "ash")
    k.server.floor = k.server.left() - PAGES  # the next one costs the first its place
    out(k, "birch")
    a = k.vault_bricks[k.ids["ash"]]
    assert lost == [[], [k.ids["ash"]]] and a["residency"] == "TEXT_ONLY" and "helios_brick_id" not in a
    k.mount_entity(k.ids["ash"])
    assert did(k) == ["out", "out", "compile"] and k.ids["ash"] in k._active_helios_ids


def test_a_file_that_was_lost_behind_our_back_is_not_left_out(k) -> None:
    out(k, "ash", "birch")
    k.server.held = {h: b for h, b in k.server.held.items() if b["tier"] == "vram"}  # another Studio needed the memory
    k.mount_entity(k.ids["ash"])
    assert did(k)[-1] == "compile" and k.ids["ash"] in k._active_helios_ids
    assert k.vault_bricks[k.ids["birch"]]["residency"] == "TEXT_ONLY"


@pytest.mark.parametrize("wrong", [{"n_tokens": 576}, {"state_stripped": True}])
def test_another_brick_than_the_one_that_left_is_not_used(k, wrong) -> None:
    out(k, "birch")
    k.server.held[handle(k, "birch")].update(wrong)
    k.mount_entity(k.ids["birch"])
    assert did(k) == ["out", "back", "compile"] and not k.adapter._away


def test_without_a_list_after_the_move_nothing_is_taken_on_trust(k) -> None:
    out(k, "birch")
    k.server.silent = True
    assert k.adapter.reload_bricks([handle(k, "birch")])["ok"] and k.adapter._away


def test_the_agent_reads_a_moved_out_file_and_gets_it_back(k) -> None:
    k._refresh_when_idle = lambda: None  # what the question does by itself. In a quiet moment it is stored behind the others anew
    list(k.run_coding_agent_turn("hello", auto_approve_writes=True))  # from here on the bricks have the agent's opening
    h = k._active_helios_ids[k.ids["birch"]]
    k.server.log.clear()
    out(k, "birch")
    k.server.steps = [("read_file", {"path": "birch.py"})]
    events = list(k.run_coding_agent_turn("look at birch.py", auto_approve_writes=True))
    assert not [p for e, p in events if e == "error"]
    k.server.joined.clear()
    list(k.run_coding_agent_turn("and again", auto_approve_writes=True))
    assert ("back", h) in k.server.log and ("compile", h) not in k.server.log
    assert h in k.server.joined[0]


def test_a_changed_file_is_compiled_and_its_old_copy_leaves_the_memory(k) -> None:
    h = handle(k, "birch")
    out(k, "birch")
    (k.workspace_root / "birch.py").write_text("birch = 2\n" * 200, encoding="utf-8")
    k.mount_file("birch.py")
    assert "back" not in did(k) and h not in k.server.held and not k._in_memory


def test_nothing_stays_in_memory_when_studio_ends(k) -> None:
    out(k, "birch")
    k.evict_mounted_bricks()
    assert k.server.held == {}


def test_a_server_on_another_computer_watches_its_own_memory(k) -> None:
    k.server.meminfo.write_text("MemTotal: 1024 kB\nMemAvailable: 1 kB\n")
    k.adapter.base_url = "http://box:8010"
    out(k, "birch")
    assert k.vault_bricks[k.ids["birch"]]["state_kind"] == "WHOLE"
