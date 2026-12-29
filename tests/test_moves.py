"""Where a stored file lies after a move is what the model server has said of it, file by file, also beside an error.

CPU only. The real page, the real terminal and the real client speak HTTP with a pretended server. `Flare` answers as our server does
since December 27, 2026 (order of its checks, status codes, fields beside `error`); with `old=True` as it did before.
"""
from __future__ import annotations

import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest

from kvlink import host_memory
from kvlink.os_core import KVOSRuntime
from kvlink.studio import adapters, moves
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter

from test_memory_brick_truth import write_brick

GIB, PAGES, TEXT, STATE = 1 << 30, 10, 10 * 680 * 1024, 62 << 20
FILE = TEXT + STATE  # what one stored file takes in host memory
NAMES = ["ash", "birch", "cedar", "elm", "fir", "hazel"]
EXTRACT, OFFLOAD, RELOAD, EVICT, CHAT = "/v1/kv/extract", "/v1/kv/offload", "/v1/kv/reload", "/v1/kv/evict", "/v1/chat/completions"


class Refusal(Exception):
    def __init__(self, status: int, code: str, message: str, later: bool = False) -> None:
        self.status, self.later = status, later
        self.error = {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error", "param": None, "code": code}


class Flare:
    """The rules of `handle_kv_offload`, `handle_kv_reload`, `make_ram_room` and `moved_response`."""

    def __init__(self, old: bool = False) -> None:
        self.old = old
        self.held: dict[str, dict[str, Any]] = {}
        self.ram, self.says = 1000 * FILE, None  # bytes for stored files; what /metrics says in place of the room there is
        self.pages, self.ssd, self.daily = 100_000, False, 10**15
        self.unfetched: set[str] = set()  # files that fail on their way from the card, after room was made for them
        self.broken: set[str] = set()  # copies that cannot be read
        self.silent = False  # no list
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.answers: list[tuple[str, int, dict[str, Any]]] = []
        self.joined: list[list[str]] = []
        self.clock = 0
        self.before_answer: Optional[Callable[[], None]] = None
        self.sent: Optional[int] = None  # after so many bytes of the answer to a move the connection ends
        self.lock = threading.RLock()

    def tier(self, h: str) -> Optional[str]:
        return self.held[h]["tier"] if h in self.held else None

    def room(self) -> int:
        return self.ram - sum(b["ram_bytes"] for b in self.held.values())

    def free(self) -> int:
        return self.pages - sum(2 * b["n_pages"] for b in self.held.values() if b["tier"] == "vram")  # its text and its state

    def make_room(self, h: str, size: int, wanted: list[str]) -> list[dict[str, Any]]:
        missing, gone = size - self.room(), []
        others = sorted((b["last_used_ms"], i) for i, b in self.held.items() if b["tier"] == "ram" and i != h and i not in wanted)
        for _, i in others:
            if missing <= 0:
                break
            missing -= self.held[i]["ram_bytes"]
            gone.append(i)
        if missing > 0:
            raise Refusal(507, "insufficient_storage", f"ram offload rejected: no room for {size >> 20} MiB: the computer has 0 MiB of host memory available, and 0 MiB of them stay free (--kvlink-ram-reserve)", True)
        said = []
        for i in gone:
            if copy := self.held[i]["ssd"]:
                self.held[i].update(tier="nvme", ram_bytes=0)
            else:
                del self.held[i]
            said.append({"brick_id": i, "deleted": not copy})
        return said

    def take(self, b: dict[str, Any]) -> None:
        if self.free() < 2 * b["n_pages"]:
            raise Refusal(503, "capacity_exhausted", f"live request resources are exhausted or awaiting GPU retirement: {b['n_pages']} KV pages and {b['n_pages']} for a state needed, {self.free()} can be had", True)

    def offload(self, ids: list[str], target: str, strip: bool) -> tuple[int, dict[str, Any]]:
        offloaded, displaced, results, first = [], [], [], None
        for h in ids:
            b = self.held.get(h)
            if b is None or b["tier"] != "vram":
                tier = b["tier"] if b else "vram"
                why = "unknown brick_id" if b is None else f"already offloaded to {target}" if tier == target else f"brick is currently in {tier}, not vram"
                results.append({"brick_id": h, "status": "skipped" if b else "error", "tier": tier, "reason": why})
                continue
            size = TEXT + (0 if strip or b["state_stripped"] else STATE)
            try:
                if target == "ram":
                    displaced += self.make_room(h, size, [] if self.old else ids)
                elif self.daily < size + 4096:
                    raise Refusal(429, "rate_limit_exceeded", "nvme offload rejected: rolling 24h TBW cap exceeded", True)
                if h in self.unfetched:
                    raise Refusal(500, "server_error", "device copy failed")
            except Refusal as e:
                first = first or e
                results.append({"brick_id": h, "status": "refused" if e.later else "error", "tier": "vram", "reason": e.error["message"]})
                if self.old:
                    return e.status, {"error": e.error}
                continue
            b.update(tier=target, vram_bytes=0, ram_bytes=size if target == "ram" else 0, state_stripped=strip or b["state_stripped"])
            if target == "nvme":
                self.daily -= size
                b.update(ssd=True, disk_bytes=size)
            offloaded.append(h)
            results.append({"brick_id": h, "status": "ok", "tier": target, "reason": None})
        said = {"offloaded": offloaded, "target": target, "reclaimed_vram_bytes": len(offloaded) * FILE, "reclaimed_pages": len(offloaded) * PAGES,
                "elapsed_ms": 1.0, "results": results, "tbw_24h_bytes": 0, "tbw_24h_cap_bytes": 10**12, "displaced": displaced}
        if self.old:
            del said["displaced"]
        if first and not offloaded:
            return first.status, {"error": first.error, **said}
        return 200, said

    def reload(self, ids: list[str]) -> tuple[int, dict[str, Any]]:
        reloaded, results, first = [], [], None
        for h in ids:
            b, status, why = self.held.get(h), "ok", None
            try:
                if b is None:
                    raise Refusal(400, "invalid_request", f"unknown brick_id {json.dumps(h)}")
                if b["tier"] == "vram":
                    status, why = "skipped", "already on the card"
                else:
                    self.take(b)
                    if h in self.broken:
                        raise Refusal(500, "server_error", "offloaded brick is cut off")
                    b.update(tier="vram", ram_bytes=0, vram_bytes=TEXT + (0 if b["state_stripped"] else STATE))
                    reloaded.append(h)
            except Refusal as e:
                if self.old:
                    return e.status, {"error": e.error}
                first = first or e
                status, why = "unknown" if b is None else "refused" if e.later else "error", e.error["message"]
            results.append({"brick_id": h, "status": status, "tier": self.tier(h), "reason": why})
        said = {"reloaded": reloaded, "restored_vram_bytes": len(reloaded) * FILE, "restored_pages": len(reloaded) * PAGES, "elapsed_ms": 1.0, "results": results}
        if self.old:
            del said["results"]
        return (first.status, {"error": first.error, **said}) if first else (200, said)

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            self.clock += 1
            self.log.append((path, body))
            ids = body.get("brick_ids") or []
            if path == EXTRACT and body.get("body_text"):
                h = body["brick_id"]
                new = dict(brick_id=h, tier="vram", n_tokens=64 * PAGES, n_pages=PAGES, orig_pos_offset=0, vram_bytes=FILE, ram_bytes=0, disk_bytes=0,
                           state_stripped=False, core_parameters_digest="d", last_used_ms=self.clock, ssd=False)
                was = self.held.pop(h, None)
                try:
                    self.take(new)
                except Refusal as e:
                    if was:
                        self.held[h] = was
                    return e.status, {"error": e.error}
                self.held[h] = new
                self.broken.discard(h)
                return 200, {"brick_id": h, "n_tokens": 64 * PAGES, "n_pages": PAGES, "orig_pos_offset": 0, "extract_ms": 1.0}
            if path in (OFFLOAD, RELOAD):
                said = self.offload(ids, body["target"], bool(body.get("strip_state"))) if path == OFFLOAD else self.reload(ids)
                self.answers.append((path, *said))
                return said
            if path == "/v1/kv/register_kvb3":
                try:
                    gone = self.make_room(body["brick_id"], TEXT, [])
                except Refusal as e:
                    return e.status, {"error": e.error}
                self.held[body["brick_id"]] = dict(brick_id=body["brick_id"], tier="ram", n_tokens=64, n_pages=1, orig_pos_offset=0, vram_bytes=0, ram_bytes=TEXT,
                                                   disk_bytes=TEXT, state_stripped=True, core_parameters_digest="d", last_used_ms=self.clock, ssd=True)
                return 200, {"ok": True, "brick_id": body["brick_id"], "ram_bytes": TEXT, **({} if self.old else {"displaced": gone})}
            if path == EVICT:
                gone = [self.held.pop(h) for h in ids if h in self.held]
                return 200, {"evicted": len(gone), "remaining": len(self.held)}
            if path == "/v1/kv/mount":
                return 200, {"checkpoint_id": "c", "total_tokens": 1, "total_pages": 1, "compose_ms": 1.0}
            return 404, {"error": "no such route"}

    def question(self, body: dict[str, Any]) -> Optional[tuple[int, dict[str, Any]]]:
        with self.lock:
            self.log.append((CHAT, body))
            ids = body.get("kvlink_brick_ids") or []
            for h in ids:
                if self.tier(h) != "vram":
                    return 409, {"error": {"message": f"brick {h} is offloaded to {self.tier(h)}; call /v1/kv/reload first", "code": "conflict"}}
                assert not self.held[h]["state_stripped"], "it was to be stored again"
            if self.free() < 2 * PAGES:
                return 503, {"error": {"message": "no room for this question. Stored bricks hold it", "code": "capacity_exhausted"}}
            self.joined.append(list(ids))
            return None

    def metrics(self) -> str:
        on = sum(b["tier"] == "vram" for b in self.held.values())
        said = {"total_kv_pages": self.pages, "free_kv_pages": self.free(), "kv_page_tokens": 64, "cached_kv_pages_idle": 0, "snapshot_capacity": 494,
                "free_snapshots": 494 - on, "snapshot_backing_pages": PAGES * on, "kvlink_ram_room_bytes": max(0, self.room()) if self.says is None else self.says}
        return "".join(f"flare_{k} {v}\n" for k, v in said.items())

    def asked(self, *paths: str) -> list[tuple[str, list[str]]]:
        return [(p, b.get("brick_ids") or [b.get("brick_id")]) for p, b in self.log if p in paths and (p != EXTRACT or b.get("body_text"))]


def fetched(who: Any) -> list[tuple[str, list[str]]]:
    """What was stored and brought back, by the names of the files: behind other files the same text gets another name."""
    return [(path, names) for path, ids in who.flare.asked(EXTRACT, RELOAD) if (names := [n for n in NAMES if any(f"_{n}_py_" in h or f"_{n}.py_" in h for h in ids)])]


@pytest.fixture()
def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[Flare, str]]]:
    (tmp_path / "meminfo").write_text(f"MemTotal: {900 * GIB // 1024} kB\nMemAvailable: {800 * GIB // 1024} kB\n")
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.0, 0.0))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    servers = []

    def start(old: bool = False) -> tuple[Flare, str]:
        flare = Flare(old)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def say(self, code: int, raw: bytes, kind: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    return self.say(200, b'{"data": [{"id": "qwen4"}]}')
                if self.path == "/metrics":
                    return self.say(200, flare.metrics().encode(), "text/plain")
                if self.path == "/v1/kv/bricks" and not flare.silent:
                    with flare.lock:
                        rows = [{k: v for k, v in b.items() if k != "ssd"} for _, b in sorted(flare.held.items())]
                    return self.say(200, json.dumps({"bricks": rows, "arena": {}}).encode())
                return self.say(500 if self.path == "/v1/kv/bricks" else 404, b'{"error": "no"}')

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                refused = flare.question(body) if self.path == CHAT else flare.post(self.path, body)
                if self.path in (OFFLOAD, RELOAD) and flare.before_answer:
                    flare.before_answer()
                if self.path in (OFFLOAD, RELOAD) and refused and flare.sent is not None:
                    raw = json.dumps(refused[1]).encode()
                    self.close_connection = True
                    if flare.sent:
                        self.send_response(refused[0])
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw[: flare.sent])
                    return None
                if refused:
                    return self.say(refused[0], json.dumps(refused[1]).encode())
                lines = [{"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": None}]}, {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
                self.say(200, b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in lines) + b"data: [DONE]\n\n", "text/event-stream")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(srv)
        return flare, f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def files_in(root: Path) -> None:
    root.mkdir(exist_ok=True)
    for n in NAMES:
        (root / f"{n}.py").write_text("".join(f"{n}_{i} = {i}  # the {n} grows by the river\n" for i in range(60)), encoding="utf-8")


@pytest.fixture()
def page(tmp_path: Path, serve: Any) -> Iterator[Callable[..., StudioKernel]]:
    kernels = []

    def start(old: bool = False, files: int = 3) -> StudioKernel:
        ws, st = tmp_path / "ws", tmp_path / f"state{len(kernels)}"
        files_in(ws)
        flare, url = serve(old)
        ad = HeliosAdapter(base_url=url)
        ad.health()
        k = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
        k.update_studio_config({"keep_taken_out": "off", "compile_on_save": "off"})
        k.flare = flare  # type: ignore[attr-defined]
        k.ids = {n: k.mount_file(f"{n}.py")["brick"]["id"] for n in NAMES[:files]}  # type: ignore[attr-defined]
        ask(k)
        k.h = {n: k._active_helios_ids[i] for n, i in k.ids.items()}  # type: ignore[attr-defined]
        k.heard = []  # type: ignore[attr-defined]
        emit = k.emit
        k.emit = lambda event, data, *a, **kw: (k.heard.append((event, data)), emit(event, data, *a, **kw))[1]  # type: ignore[attr-defined,method-assign]
        flare.log.clear()
        kernels.append(k)
        return k

    yield start
    for k in kernels:
        k.flare.silent = False
        k.close()
        assert {b["tier"] for b in k.flare.held.values()} <= {"nvme"}, "nothing stays on the card or in memory"


def ask(k: StudioKernel) -> list[str]:
    """A question. The names of the stored files that were joined for it."""
    said = list(k.stream_chat([{"role": "user", "content": "what grows here?"}], context_mode="kv_os"))
    assert not [x for x in said if x[0] == "error"], said
    of = {h: key[0] for h, key in k.adapter._id_to_key.items()}
    return sorted(n for n, i in k.ids.items() for h in k.flare.joined[-1] if of.get(h) == i)


def move(k: StudioKernel, *names: str, target: str = "ram", **kw: Any) -> dict[str, Any]:
    return k.apply_ids("offload", [k.ids[n] for n in names], target=target, **kw)


def back(k: StudioKernel, *names: str) -> dict[str, Any]:
    return k.apply_ids("reload", [k.ids[n] for n in names])


def lies(k: StudioKernel, name: str) -> str:
    """Where the page believes that a file is."""
    if any(b["id"] == k.ids[name] for b in k.active_bricks):
        return "deck"
    return {"RAM_WARM": "ram", "NVME_COLD": "nvme", "VRAM_WARM": "vram", "TEXT_ONLY": "text"}[k.vault_bricks[k.ids[name]]["residency"]]


def notices(k: StudioKernel) -> list[str]:
    return [d["text"] for e, d in k.heard if e == "notice"]


# --- the pretended server against what the real one has answered ---


def test_the_pretended_server_answers_like_the_real_one() -> None:
    """The fields and words are those of our server's own answers of December 27, 2026: 20 files with room for 14, a reload with an
    unknown name, and one with a full card."""
    f = Flare()
    for h in "abc":
        f.post(EXTRACT, {"brick_id": h, "body_text": "x"})
    f.ram = 2 * FILE
    status, said = f.post(OFFLOAD, {"brick_ids": ["a", "b", "c"], "target": "ram"})
    assert (status, said["offloaded"], [(r["status"], r["tier"]) for r in said["results"]], said["displaced"]) == (
        200, ["a", "b"], [("ok", "ram"), ("ok", "ram"), ("refused", "vram")], [])
    status, said = f.post(RELOAD, {"brick_ids": ["a", "nobody", "b"]})
    assert status == 400 and sorted(said) == ["elapsed_ms", "error", "reloaded", "restored_pages", "restored_vram_bytes", "results"]
    assert said["results"][1] == {"brick_id": "nobody", "status": "unknown", "tier": None, "reason": 'unknown brick_id "nobody"'} and said["reloaded"] == ["a", "b"]
    f.post(OFFLOAD, {"brick_ids": ["a"], "target": "ram"})
    f.pages = 40
    status, said = f.post(RELOAD, {"brick_ids": ["a"]})
    assert (status, said["results"][0]["status"], said["results"][0]["tier"]) == (503, "refused", "ram") and adapters.says_no_room(status, str(said))
    status, said = Flare(old=True).post(RELOAD, {"brick_ids": ["nobody"]})
    assert (status, [*said]) == (400, ["error"])


@pytest.mark.parametrize("path, answer", [
    (OFFLOAD, {"offloaded": ["a"], "results": [{"brick_id": "a", "status": "ok", "tier": "ram"}]}),  # our server before December 27
    (RELOAD, {"reloaded": ["a"]}), (RELOAD, {"error": "unknown brick_id"}), (OFFLOAD, {"ok": True, "bricks": []}), (OFFLOAD, []), (RELOAD, None), (RELOAD, "busy"),
])
def test_other_servers_say_nothing(path: str, answer: Any) -> None:
    assert moves.read(path, answer) is None


def test_an_answer_that_is_damaged_is_read_as_far_as_it_goes() -> None:
    rows = [None, {"brick_id": 3}, {"brick_id": "a", "status": "ok", "tier": "moon"}, {"brick_id": "b", "status": "ok", "tier": "ram"}]
    assert moves.read(OFFLOAD, {"displaced": [7, {"deleted": True}, {"brick_id": "c", "deleted": True}], "results": rows}) == ({"b": "ram", "c": None}, set())


# --- the page: files that are moved away ---


def test_what_is_still_worth_a_try_after_a_refusal() -> None:
    there = {h: {"vram_bytes": size} for h, size in (("a", 9), ("b", 5), ("c", 5), ("d", 2))}
    assert moves.still_to_try(["a", "b"], [["c"], ["d"]], there) == [["a"], ["b"], ["c"], ["d"]]
    assert moves.still_to_try(["b"], [["a", "d"], ["c"]], there) == [["d"]]  # as large as the refused one, or larger: no
    assert moves.still_to_try(["b"], [["d"]], {}) == [] == moves.still_to_try(["x"], [["d"]], there) == moves.still_to_try([], [], there)


@pytest.mark.parametrize("who", ["page", "terminal"])
def test_the_batches_behind_a_refused_one_are_asked_for_too(page: Any, who: str) -> None:
    """The first dozen had no room together. The files behind it were never asked for: they left the card as text and had to be read again."""
    from types import SimpleNamespace

    from kvlink.os_core.card_room import CardRoom

    handles, asked = [f"h{i}" for i in range(30)], []
    there = {h: {"tier": "vram", "vram_bytes": 500 if h == "h3" else 100, "ram_bytes": 0} for h in handles}

    def park(part: list[str], strip: bool = True) -> dict[str, Any]:
        asked.append(list(part))
        if ok := part != handles[:12] and part != ["h3"]:
            for h in part:
                there[h] = {"tier": "ram", "vram_bytes": 0, "ram_bytes": 100}
        return {"ok": ok, "there": {h: dict(row) for h, row in there.items()}, "where": {}, "one_by_one": not ok, "whole": True}

    if who == "page":
        k = page()
        was, k._active_helios_ids = k._active_helios_ids, {h: h for h in handles}
        k.active_bricks = [{"id": h, "file": f"{h}.md", "tier": "T1", "content": h, "tokens": 64, "residency": "VRAM_ACTIVE"} for h in handles]
        k._put_aside(SimpleNamespace(park_bricks=park, let_go=lambda *a, **kw: None), list(k.active_bricks))
        k.active_bricks, k._active_helios_ids = [], was
    else:
        gone: list[str] = []
        rt = SimpleNamespace(adapter=SimpleNamespace(park_bricks=park), _handles={h: h for h in handles}, _mounted=list(handles), _vram_handles=set(handles), _ram_handles=set(),
                             _ram_warm=set(), _stripped_handles=set(), _evict_exact_handle_safe=lambda h, for_room=False: gone.append(h), extensions=SimpleNamespace(emit=lambda *a: None))
        room = CardRoom(rt)
        room._put_aside(list(handles))
        assert gone == ["h3"]
    assert asked == [handles[:12], *([h] for h in handles[:12]), handles[12:24], handles[24:]]
    assert [h for h, row in there.items() if row["tier"] == "vram"] == ["h3"]


def test_a_file_that_was_refused_stays_in_the_deck(page: Any) -> None:
    k = page()
    k.flare.ram, k.flare.says = 2 * FILE, 9 * FILE  # the memory was taken by somebody after the server had been asked for its room
    said = move(k, *k.ids)
    assert said["ok"] and [lies(k, n) for n in k.ids] == ["ram", "ram", "deck"] and k.flare.tier(k.h["cedar"]) == "vram"
    assert said["stayed"] == [k.ids["cedar"]]
    assert notices(k) == [said["text"]] == ["1 file was not moved. There is no room for more in the computer's memory. It stays on the card, as before."]
    assert len(k.flare.asked(OFFLOAD)) == 1, "not again without the states"
    assert ask(k) == ["cedar"] and k.flare.tier(k.h["cedar"]) == "vram" and not k.flare.asked(EXTRACT)
    assert next(d["ids"] for e, d in k.heard if e == "kv_offload") == [k.ids["ash"], k.ids["birch"]]


def test_one_that_somebody_else_had_moved_already_counts_as_moved(page: Any) -> None:
    """The other one finds no room, so the server ends the request with 507. Still it says that the first one lies in memory."""
    k = page()
    k.adapter._post_once(OFFLOAD, {"brick_ids": [k.h["ash"]], "target": "ram"}, 5)
    k.flare.ram, k.flare.says = FILE, 9 * FILE
    said = move(k, "ash", "birch")
    assert k.flare.answers[-1][1] == 507 and said["ok"] and said["stayed"] == [k.ids["birch"]]
    assert [lies(k, n) for n in k.ids] == ["ram", "deck", "deck"] == [{"vram": "deck"}.get(t := k.flare.tier(k.h[n]), t) for n in k.ids]
    k.mount_entity(k.ids["ash"])
    assert ask(k) == NAMES[:3] and EXTRACT not in {path for path, _ in fetched(k)}


def test_an_agent_reads_it_in_its_answer_and_the_person_hears_nothing(page: Any) -> None:
    k = page()
    k.flare.ram, k.flare.says = 0, 9 * FILE
    said = move(k, "ash", actor="agent")
    assert not said["ok"] and said["stayed"] == [k.ids["ash"]] and "no room" in said["text"] and not notices(k) and lies(k, "ash") == "deck"


def test_a_file_that_had_to_leave_for_another_one_is_text_at_once(page: Any) -> None:
    k = page()
    move(k, "ash")
    k.flare.ram, k.flare.says = FILE, 9 * FILE
    said = move(k, "birch")
    assert (lies(k, "ash"), lies(k, "birch")) == ("text", "ram") and not notices(k)
    assert k.h["ash"] not in json.dumps(said), "it can be a file of another project"
    assert said["offload"]["result"]["displaced"] == 1
    k.flare.log.clear()
    k.mount_entity(k.ids["ash"])
    assert ask(k) == ["ash", "cedar"]
    assert fetched(k) == [(EXTRACT, ["ash"])], "stored once, and nobody asks for it before"


@pytest.mark.parametrize("silent", [False, True])
def test_it_is_heard_beside_an_error_and_without_a_list(page: Any, silent: bool) -> None:
    """Room is made first. Then the file itself does not leave the card."""
    k = page()
    move(k, "ash")
    k.flare.ram, k.flare.says, k.flare.unfetched = FILE, 9 * FILE, {k.h["birch"]}
    if silent:
        k.adapter.brick_rows, rows = lambda: None, k.adapter.brick_rows
    said = move(k, "birch")
    if silent:
        k.adapter.brick_rows = rows
    assert not said["ok"] and (lies(k, "ash"), lies(k, "birch")) == ("text", "deck") and "could not do it" in notices(k)[0]
    row = k.catalog.execute_plan({"from": "bricks", "where": [{"field": "id", "op": "==", "value": k.ids["ash"]}], "limit": 1})["rows"][0]
    assert row["residency"] == "TEXT_ONLY" and ("state_sync", "kv_moved") in [(e, d.get("reason")) for e, d in k.heard], "the page looks again"
    k.mount_entity(k.ids["ash"])
    assert ask(k) == ["ash", "birch", "cedar"] and fetched(k) == [(EXTRACT, ["ash"])]


def test_a_file_that_is_on_the_ssd_after_it_had_to_leave_comes_back_from_there(page: Any) -> None:
    k = page()
    h = k.h["ash"]
    move(k, "ash", target="nvme")
    assert lies(k, "ash") == "nvme"
    back(k, "ash")
    move(k, "ash")
    assert lies(k, "ash") == "ram"
    k.flare.ram, k.flare.says = FILE, 9 * FILE
    move(k, "birch")
    assert lies(k, "ash") == k.flare.tier(h) == "nvme" and "ram_bytes" not in k.vault_bricks[k.ids["ash"]]
    k.flare.log.clear()
    k.mount_entity(k.ids["ash"])
    assert ask(k) == ["ash", "cedar"] and not k.flare.asked(EXTRACT) and k.flare.tier(h) == "vram"


def test_the_list_is_not_needed_when_the_server_has_said_it(page: Any) -> None:
    """It is asked for once more after a move, and a busy server is slow to answer."""
    k = page()
    k.flare.ram, k.flare.says = 2 * FILE, 9 * FILE
    offload = k.adapter.offload_bricks
    k.adapter.offload_bricks = lambda *a, **kw: (offload(*a, **kw), setattr(k.flare, "silent", True))[0]
    k._put_aside(k.adapter, [b for b in k.active_bricks if b["id"] in k.ids.values()])
    k.flare.silent = False
    assert [lies(k, n) for n in k.ids] == ["ram", "ram", "text"]
    assert [k.flare.tier(k.h[n]) for n in k.ids] == ["ram", "ram", None], "none that lies there well is taken away"


@pytest.mark.parametrize("why, word", [("limit", "as much to the SSD today"), ("disk", "could not do it")])
def test_what_does_not_get_to_the_ssd_stays_in_the_deck(page: Any, why: str, word: str) -> None:
    k = page()
    k.flare.daily = 2 * FILE + 4096 if why == "limit" else 10**15
    k.flare.unfetched = {k.h["birch"]} if why == "disk" else set()
    said = move(k, *k.ids, target="nvme")
    assert said["ok"] and sorted(lies(k, n) for n in k.ids) == ["deck", "nvme", "nvme"] and word in notices(k)[0]
    for n in k.ids:
        assert k.flare.tier(k.h[n]) == ("vram" if lies(k, n) == "deck" else "nvme")
    if why == "limit":
        assert not move(k, "cedar", target="nvme")["ok"] and lies(k, "cedar") == "deck"


def test_a_file_that_the_server_does_not_have_is_text(page: Any) -> None:
    k = page()
    del k.flare.held[k.h["ash"]]
    said = move(k, "ash", "birch", target="nvme")
    assert said["ok"] and "stayed" not in said and (lies(k, "ash"), lies(k, "birch")) == ("text", "nvme")


def test_nobody_asks_for_a_file_that_the_server_does_not_have(page: Any) -> None:
    k = page()
    del k.flare.held[k.h["ash"]]
    k.adapter.park_bricks([k.h["ash"]])
    move_it = k.adapter.offload_bricks
    k.adapter.offload_bricks = lambda ids, **kw: (k.flare.held.pop(ids[0]), move_it(ids, **kw))[1]  # just after the list was read
    k.adapter.park_bricks([k.h["birch"]])
    assert all(k.adapter._away[k.h[n]]["unfit"] for n in ("ash", "birch")), "it is stored again, and not looked for"


def test_one_on_the_card_that_is_not_loaded_can_be_gone_too(page: Any) -> None:
    """It was brought back and not loaded yet."""
    k = page()
    move(k, "ash", "birch")
    back(k, "ash", "birch")
    assert (lies(k, "ash"), lies(k, "birch")) == ("vram", "vram")
    del k.flare.held[k.h["ash"]], k.flare.held[k.h["birch"]]
    k.flare.unfetched = {k.h["cedar"]}
    said = move(k, "ash", "cedar")
    assert said["stayed"] == [k.ids["cedar"]] and (lies(k, "ash"), lies(k, "cedar")) == ("text", "deck")
    assert not back(k, "birch")["ok"] and lies(k, "birch") == "text"


def test_a_broken_copy_on_the_ssd_is_fetched_once_and_stored_once(page: Any) -> None:
    k = page()
    move(k, "ash", target="nvme")
    k.flare.broken = {k.h["ash"]}
    k.flare.log.clear()
    k.mount_entity(k.ids["ash"])
    assert ask(k) == NAMES[:3] and fetched(k) == [(RELOAD, ["ash"]), (EXTRACT, ["ash"])]


def test_a_full_card_sends_one_to_the_ssd_for_others(page: Any) -> None:
    k = page()
    move(k, "ash", target="nvme")
    back(k, "ash")
    move(k, "ash")
    k.flare.ram, k.flare.says = FILE, 9 * FILE
    k._put_aside(k.adapter, [b for b in k.active_bricks if b["id"] == k.ids["birch"]])
    assert (lies(k, "ash"), lies(k, "birch")) == ("nvme", "ram") and k.flare.tier(k.h["ash"]) == "nvme"


def test_a_library_that_takes_the_room_of_a_file(page: Any) -> None:
    k = page()
    move(k, "ash")
    k.flare.ram = FILE
    said = k.adapter.register_kvb3("kvb3:lib", "/lib.kvb3")
    assert said["ok"] and said["where"] == {k.h["ash"]: None} and said["result"]["displaced"] == 1 and k.adapter._away[k.h["ash"]]["unfit"]
    k.adapter._post_once(EVICT, {"brick_ids": ["kvb3:lib"]}, 5)


def test_the_page_hears_of_it_when_a_library_is_loaded(page: Any, tmp_path: Path) -> None:
    k = page()
    move(k, "ash", target="nvme")
    back(k, "ash")
    move(k, "ash")
    said = k.pin_readonly_library(name="lib", paths=["fir.py"], kvb3_path=str(write_brick(tmp_path / "lib.kvb3")), confirm_one_time_write=True)
    k.flare.ram = FILE
    assert k.mount_pinned_library(said["library"]["id"])["mount_mode"] == "kvb3_odirect_stripped"
    assert lies(k, "ash") == k.flare.tier(k.h["ash"]) == "nvme"
    k.adapter._post_once(EVICT, {"brick_ids": [h for h in k.flare.held if h.startswith("kvb3:")]}, 5)


def test_a_comparison_counts_only_what_has_left(page: Any) -> None:
    k = page()
    k.flare.ram, k.flare.says = FILE, 9 * FILE
    for event, data in k.arena.stream_turn("look", offload_ids=[k.ids["ash"], k.ids["birch"]]):
        if event == "kv_offload":
            break
    assert data["ids"] == [k.ids["ash"]] and (lies(k, "ash"), lies(k, "birch")) == ("ram", "deck")


def test_a_short_file_stays_when_the_request_has_failed(page: Any) -> None:
    """It is never stored, so the server does not know it. The answer about it is the same as for one that is gone."""
    k = page()
    (k.workspace_root / "tiny.py").write_text("tiny_word = 1\n", encoding="utf-8")
    k.ids["tiny"] = k.mount_file("tiny.py")["brick"]["id"]
    ask(k)
    k.flare.daily = 0
    said = move(k, "tiny", "ash", target="nvme")
    assert k.flare.answers[-1][1] == 429 and not said["ok"] and (lies(k, "tiny"), lies(k, "ash")) == ("deck", "deck")
    assert said["stayed"] == [k.ids["tiny"], k.ids["ash"]] and notices(k)[0].startswith("1 file was not moved. The model server has written"), "on the card is only the other one"
    k.flare.ram, k.flare.says = 0, 9 * FILE
    assert not move(k, "tiny", "ash")["ok"] and lies(k, "tiny") == "deck"
    k.flare.log.clear()
    assert ask(k) == NAMES[:3] and "tiny_word" in json.dumps(k.flare.log[-1][1])


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("target", ["ram", "nvme"])
def test_a_short_file_that_leaves_is_text(page: Any, target: str, old: bool) -> None:
    k = page(old)
    (k.workspace_root / "tiny.py").write_text("tiny_word = 1\n", encoding="utf-8")
    k.ids["tiny"] = k.mount_file("tiny.py")["brick"]["id"]
    ask(k)
    assert move(k, "tiny", "ash", target=target)["ok"] and (lies(k, "tiny"), lies(k, "ash")) == ("text", target)
    assert [d["ids"] for e, d in k.heard if e == "kv_offload"] == [[k.ids["ash"]]]


@pytest.mark.parametrize("old", [False, True])
def test_a_copy_in_memory_is_taken_off_although_no_list_came(page: Any, old: bool) -> None:
    """The books say that it is there, so it leaves when the page ends. `page` looks at that for every test; here it is said once."""
    k = page(old)
    k.flare.silent = True
    assert move(k, "ash")["ok"] and lies(k, "ash") == "ram"
    k.flare.silent = False
    ask(k)
    assert k.flare.tier(k.h["ash"]) == "ram"
    k.close()
    assert k.flare.tier(k.h["ash"]) is None


def test_nor_does_one_stay_that_an_older_server_has_moved_without_a_list(page: Any) -> None:
    k = page(True)
    offload = k.adapter.offload_bricks
    k.adapter.offload_bricks = lambda *a, **kw: (offload(*a, **kw), setattr(k.flare, "silent", True))[0]
    k._put_aside(k.adapter, [b for b in k.active_bricks if b["id"] == k.ids["ash"]])
    k.flare.silent = False
    assert (lies(k, "ash"), k.flare.tier(k.h["ash"])) == ("text", "ram")
    ask(k)
    assert k.flare.tier(k.h["ash"]) is None


def test_a_file_that_is_named_twice_is_one_file(page: Any) -> None:
    k = page()
    k.flare.ram, k.flare.says = 0, 9 * FILE
    said = move(k, "ash", "ash")
    assert said["stayed"] == [k.ids["ash"]] and said["text"] == "1 file was not moved. There is no room for more in the computer's memory. It stays on the card, as before."
    k.flare.ram, k.flare.says = 9 * FILE, None
    move(k, "ash")
    k.flare.pages = 0
    k.flare.held.pop(k.h["ash"])
    assert "1 file could not be brought back" in back(k, "ash", "ash")["text"] and k.flare.asked(RELOAD)[-1][1] == [k.h["ash"]]


@pytest.mark.parametrize("actor", ["human", "agent"])
def test_what_kvdeck_asks_itself_is_not_in_the_answer(page: Any, actor: str) -> None:
    k = page()
    assert not {"one_by_one", "there", "where", "refused"} & move(k, "ash", actor=actor)["offload"].keys()


@pytest.mark.parametrize("old", [False, True])
def test_the_person_hears_it_too_if_kvdeck_has_seen_itself_that_there_is_no_room(page: Any, old: bool) -> None:
    k = page(old)
    k.flare.ram = 0
    said = move(k, "ash", "birch")
    assert not said["ok"] and not k.flare.asked(OFFLOAD) and said["stayed"] == [k.ids["ash"], k.ids["birch"]]
    assert notices(k) == [said["text"]] == ["2 files were not moved. There is no room for more in the computer's memory. They stay on the card, as before."]
    assert [lies(k, n) for n in k.ids] == ["deck"] * 3


@pytest.mark.parametrize("first, then, words", [
    ("ram", "nvme", "1 file is in the computer's memory and stays there. The model server moves a file to the SSD only from the card."),
    ("nvme", "ram", "1 file is on the SSD and stays there. The model server moves a file to the computer's memory only from the card."),
])
def test_a_file_that_lies_in_the_other_place_is_said_to_lie_there(page: Any, first: str, then: str, words: str) -> None:
    k = page()
    move(k, "ash", target=first)
    k.heard.clear()
    said = move(k, "ash", target=then)
    assert not said["ok"] and notices(k) == [said["text"]] == [words] and lies(k, "ash") == k.flare.tier(k.h["ash"]) == first
    assert not [d for e, d in k.heard if e == "kv_offload"]
    said = move(k, "ash", "birch", target=then)
    assert said["ok"] and [d["ids"] for e, d in k.heard if e == "kv_offload"] == [[k.ids["birch"]]] and lies(k, "birch") == then


# --- a loaded file that has left the card ---


@pytest.mark.parametrize("target", ["ram", "nvme"])
def test_a_loaded_file_that_cannot_be_brought_back_is_stored_again(page: Any, target: str) -> None:
    """Another program moves it, its copy is broken, and somebody asks for it before the next question."""
    k = page()
    k.adapter._post_once(OFFLOAD, {"brick_ids": [k.h["ash"]], "target": target}, 5)
    k.flare.broken = {k.h["ash"]}
    k.flare.log.clear()
    assert not k.apply_ids("reload", [k.ids["ash"]], actor="agent")["ok"]
    for _ in range(3):
        assert ask(k) == NAMES[:3]
    assert fetched(k) == [(RELOAD, ["ash"]), (EXTRACT, ["ash"])] and len(k.flare.joined) == 4, "each question is asked once"


@pytest.mark.parametrize("target", ["ram", "nvme"])
@pytest.mark.parametrize("sent", [0, 40])
@pytest.mark.parametrize("old", [False, True])
def test_questions_after_the_answer_to_a_move_was_lost_or_cut_off(page: Any, target: str, sent: int, old: bool) -> None:
    k = page(old)
    k.flare.sent = sent
    assert not move(k, "ash", "birch", target=target)["ok"] and [k.flare.tier(k.h[n]) for n in k.ids] == [target, target, "vram"]
    k.flare.sent = None
    k.flare.log.clear()
    for _ in range(3):
        assert ask(k) == NAMES[:3]
    assert sorted(fetched(k)) == [(RELOAD, ["ash"]), (RELOAD, ["birch"])] and len(k.flare.asked(CHAT)) == 3


@pytest.mark.parametrize("target", ["ram", "nvme"])
def test_questions_after_an_older_server_has_failed_at_the_second_file(page: Any, target: str) -> None:
    k = page(True)
    k.flare.unfetched = {k.h["birch"]}
    assert not move(k, "ash", "birch", target=target)["ok"] and [k.flare.tier(k.h[n]) for n in k.ids] == [target, "vram", "vram"]
    k.flare.log.clear()
    for _ in range(3):
        assert ask(k) == NAMES[:3]
    assert fetched(k) == [(RELOAD, ["ash"])] and len(k.flare.asked(CHAT)) == 3


def test_questions_after_an_older_deck_was_published_last(page: Any) -> None:
    """Two questions at once: the one that began with another deck ends last. The files of the other one are let go of, and nobody counts
    them any more. The next questions must not go on with that join."""
    k = page()
    k.adapter.finish_plan(k.adapter.begin_plan(), k, [])
    assert not k.flare.held
    k.flare.log.clear()
    for _ in range(3):
        assert ask(k) == NAMES[:3]
    assert len(k.flare.asked(CHAT)) == 3 and sorted(fetched(k)) == [(EXTRACT, [n]) for n in NAMES[:3]]


def test_questions_after_the_first_file_was_loaded_beside_one(page: Any) -> None:
    """A question has just joined the empty deck when a file is loaded. It must not take the join of that one for its own."""
    k = page(files=0)
    k._last_sync_fast_key = None
    refresh = k.refresh_catalog

    def load(*a: Any, **kw: Any) -> Any:
        if sys._getframe(1).f_code.co_name == "_sync_kv":
            k.refresh_catalog = refresh
            other = threading.Thread(target=lambda: k.ids.update(ash=k.mount_file("ash.py")["brick"]["id"]))
            other.start()
            other.join()
        return refresh(*a, **kw)

    k.refresh_catalog = load
    for _ in range(3):
        assert ask(k) == ["ash"]
    assert len(k.flare.asked(CHAT)) == 3 and [names for path, names in fetched(k) if path == EXTRACT] == [["ash"]]


def test_a_question_on_an_empty_deck_that_does_not_come_to_rest_is_answered(page: Any) -> None:
    """Somebody moves files one after the other. The question has nothing to join, so it need not wait for the end of that."""
    k = page(files=0)
    k._last_sync_fast_key = None
    refresh, seen = k.refresh_catalog, []

    def moves_on(*a: Any, **kw: Any) -> Any:
        if sys._getframe(1).f_code.co_name == "_sync_kv":
            seen.append(1)
            k.bus_revision += 1
        return refresh(*a, **kw)

    k.refresh_catalog = moves_on
    assert ask(k) == [] and len(seen) == 4 and len(k.flare.asked(CHAT)) == 1
    with pytest.raises(RuntimeError, match="bus changed"):  # quiet work comes back later
        k._sync_kv_once(None, "", None, True, None, 1)


def test_a_question_after_another_program_has_moved_a_loaded_file(page: Any) -> None:
    k = page()
    k.adapter._post_once(OFFLOAD, {"brick_ids": [k.h["ash"]], "target": "ram"}, 5)
    k.flare.log.clear()
    for _ in range(2):
        assert ask(k) == NAMES[:3]
    assert fetched(k) == [(RELOAD, ["ash"])] and len(k.flare.asked(CHAT)) == 2


# --- files that come back ---


def test_an_agent_that_brings_files_back_reads_it_in_its_answer_and_the_person_hears_nothing(page: Any) -> None:
    k = page()
    move(k, "ash")
    del k.flare.held[k.h["ash"]]
    said = k.apply_ids("reload", [k.ids["ash"]], actor="agent")
    assert not said["ok"] and "could not be brought back" in said["text"] and not notices(k)


def test_a_reload_that_ends_with_an_error_says_where_each_file_is(page: Any) -> None:
    k = page()
    move(k, *k.ids)
    ask(k)  # so that the last question does not count as one that uses them
    del k.flare.held[k.h["ash"]]
    k.flare.broken = {k.h["birch"]}
    said = back(k, *k.ids)
    assert not said["ok"] and [lies(k, n) for n in k.ids] == ["text", "text", "vram"]
    assert notices(k) == [said["text"]] == ["2 files could not be brought back to the card. The model server reads them again when you load them."]
    assert [d["ids"] for e, d in k.heard if e == "state_sync" and d["reason"] == "kv_reload"] == [[k.ids["cedar"]]]
    k.flare.log.clear()
    for n in k.ids:
        k.mount_entity(k.ids[n])
    assert ask(k) == NAMES[:3]
    assert sorted(fetched(k)) == [(EXTRACT, ["ash"]), (EXTRACT, ["birch"])], "each stored once, the third is there"


def test_a_full_card_takes_as_many_as_fit_and_the_rest_waits_in_memory(page: Any) -> None:
    k = page()
    move(k, *k.ids)
    ask(k)
    k.flare.pages = 2 * PAGES * (1 + sum(b["tier"] == "vram" for b in k.flare.held.values()))
    with pytest.raises(ServerBusyError):
        back(k, *k.ids)
    assert [lies(k, n) for n in k.ids] == ["vram", "ram", "ram"] == [k.flare.tier(k.h[n]) for n in k.ids]
    assert k.h["ash"] in k.adapter._reloaded and k.h["ash"] not in k.adapter._away
    k.flare.pages = 100_000
    assert back(k, "birch", "cedar")["ok"] and {lies(k, n) for n in k.ids} == {"vram"}
    for i in k.ids.values():
        k.mount_entity(i)
    assert ask(k) == NAMES[:3] and EXTRACT not in {path for path, _ in fetched(k)}


def test_a_broken_copy_is_fetched_once_and_stored_once(page: Any) -> None:
    k = page()
    move(k, "ash")
    k.flare.broken = {k.h["ash"]}
    k.flare.log.clear()
    k.mount_entity(k.ids["ash"])
    assert ask(k) == NAMES[:3] and fetched(k) == [(RELOAD, ["ash"]), (EXTRACT, ["ash"])]


def test_one_that_was_on_the_card_already_leaves_it_when_nobody_needs_it(page: Any) -> None:
    """Another KVDeck has brought it back. The server says `skipped`, and before nobody counted it."""
    k = page()
    h = k.h["ash"]
    move(k, "ash")
    k.adapter._post_once(RELOAD, {"brick_ids": [h]}, 5)
    k.mount_entity(k.ids["ash"])
    ask(k)
    assert h in k.adapter._managed and not k.flare.asked(EXTRACT)
    k.evict_brick(k.ids["ash"])
    ask(k)
    assert k.flare.tier(h) is None


def test_a_late_answer_does_not_spoil_a_file_that_was_stored_anew(page: Any) -> None:
    """The first file has to leave for the second. Before that answer arrives, a question of another person has stored it again."""
    k = page()
    move(k, "ash")
    k.flare.ram, k.flare.says = FILE, 9 * FILE

    def again() -> None:
        k.flare.before_answer = None
        key = k.adapter._id_to_key[k.h["ash"]]
        k.flare.post(EXTRACT, {"brick_id": k.h["ash"], "body_text": "x"})
        with k.adapter._cache_lock:
            k.adapter._away.pop(k.h["ash"])
        assert key

    k.flare.before_answer = again
    move(k, "birch")
    assert k.h["ash"] not in k.adapter._away and k.flare.tier(k.h["ash"]) == "vram"
    k.adapter.evict_brick(k.ids["ash"])


# --- a full card moves files by itself ---


@pytest.mark.parametrize("old", [False, True])
def test_as_many_as_fit_leave_with_one_request(page: Any, old: bool) -> None:
    k = page(old, files=6)
    k.flare.ram = 4 * FILE + FILE // 2
    k._put_aside(k.adapter, [b for b in k.active_bricks if b["id"] in k.ids.values()])
    assert [lies(k, n) for n in NAMES] == ["ram"] * 4 + ["text"] * 2 and [len(ids) for _, ids in k.flare.asked(OFFLOAD)] == [4]
    assert not notices(k), "only the one line about the full card"
    k.flare.log.clear()
    k.flare.ram = 100 * FILE
    for i in k.ids.values():
        k.mount_entity(i)
    assert ask(k) == NAMES and len(k.flare.asked(EXTRACT)) == 2


def test_what_is_refused_all_the_same_is_not_asked_for_again(page: Any) -> None:
    k = page(files=6)
    k.flare.ram, k.flare.says = 0, 100 * FILE
    k._put_aside(k.adapter, [b for b in k.active_bricks if b["id"] in k.ids.values()])
    assert {lies(k, n) for n in NAMES} == {"text"} and len(k.flare.asked(OFFLOAD)) == 1 and not set(k.h.values()) & set(k.flare.held)


def test_a_question_on_a_full_card_is_answered_with_no_memory_left(page: Any) -> None:
    k = page(files=6)
    k.flare.pages = 2 * PAGES * 6  # one file and the question itself are too much
    k.flare.ram, k.flare.says = FILE, 100 * FILE
    before = len(k.flare.joined)
    assert ask(k) and len(k.flare.joined) == before + 1
    for n in NAMES:
        where = {"deck": "vram", "text": None}.get(lies(k, n), lies(k, n))
        assert k.flare.tier(k.h[n]) == where, n


# --- the terminal ---


@pytest.fixture()
def chat(tmp_path: Path, serve: Any) -> Iterator[Callable[..., KVOSRuntime]]:
    made = []

    def start(old: bool = False) -> KVOSRuntime:
        files_in(tmp_path / "ws")
        flare, url = serve(old)
        rt = KVOSRuntime(tmp_path / "ws", HeliosAdapter(base_url=url), offline=True)
        rt.flare = flare  # type: ignore[attr-defined]
        for n in NAMES[:3]:
            rt.mount_file_text(f"{n}.py", (tmp_path / "ws" / f"{n}.py").read_text(encoding="utf-8"))
        rt.h = {n: rt._handles[f"{n}.py"] for n in NAMES[:3]}  # type: ignore[attr-defined]
        flare.log.clear()
        made.append(rt)
        return rt

    yield start
    for rt in made:
        rt.close()


def in_the_question(rt: KVOSRuntime) -> list[str]:
    list(rt.run_turn("what grows here?"))
    return [n for n in NAMES if any(f"_{n}.py_" in h for h in rt.flare.joined[-1])]


def test_in_the_terminal_a_refused_file_leaves_the_card_and_comes_back(chat: Any) -> None:
    rt = chat()
    h = rt.h["ash"]
    rt.flare.ram, rt.flare.says = 0, 9 * FILE
    json.dumps(rt.yoink_brick("ash.py"))  # a command can be asked for its result as JSON
    assert rt.flare.tier(h) is None and len(rt.flare.asked(OFFLOAD)) == 1, "it would lie there without anybody counting it"
    assert in_the_question(rt) == ["birch", "cedar"]
    rt.reload_brick("ash.py")
    assert in_the_question(rt) == ["ash", "birch", "cedar"] and fetched(rt) == [(EXTRACT, ["ash"])]


def test_in_the_terminal_no_name_of_another_file_is_in_the_answer(chat: Any) -> None:
    """A tool of agents gives this answer on."""
    rt = chat()
    rt.flare.post(EXTRACT, {"brick_id": "sl_secret_py_1", "body_text": "x"})
    rt.flare.post(OFFLOAD, {"brick_ids": ["sl_secret_py_1"], "target": "ram"})
    rt.flare.ram, rt.flare.says = FILE, 9 * FILE
    said = rt.yoink_brick("ash.py")
    assert rt.flare.tier("sl_secret_py_1") is None and rt.flare.tier(rt.h["ash"]) == "ram"
    assert "secret" not in json.dumps(said) and said["tier_res"]["result"]["displaced"] == 1 and said["tier_res"]["ok"]


def test_in_the_terminal_a_file_that_had_to_leave_is_compiled_at_once(chat: Any) -> None:
    rt = chat()
    rt.yoink_brick("ash.py")
    rt.flare.ram, rt.flare.says = FILE, 9 * FILE
    rt.yoink_brick("birch.py")
    assert (rt.flare.tier(rt.h["ash"]), rt.flare.tier(rt.h["birch"])) == (None, "ram")
    rt.flare.log.clear()
    rt.reload_brick("ash.py")
    assert in_the_question(rt) == ["ash", "cedar"] and fetched(rt) == [(EXTRACT, ["ash"])]


def test_in_the_terminal_a_full_card_heeds_it_too(chat: Any) -> None:
    rt = chat()
    rt.yoink_brick("ash.py")
    rt.flare.ram, rt.flare.says = FILE, 9 * FILE
    rt.room._put_aside(["birch.py", "cedar.py"])
    assert [rt.flare.tier(rt.h[n]) for n in rt.h] == [None, "ram", None] and len(rt.flare.asked(OFFLOAD)) == 2
    rt.flare.log.clear()
    rt.flare.ram = 9 * FILE
    for n in rt.h:
        rt.reload_brick(f"{n}.py")
    assert in_the_question(rt) == NAMES[:3]
    assert fetched(rt) == [(EXTRACT, ["ash"]), (RELOAD, ["birch"]), (EXTRACT, ["cedar"])]


def test_in_the_terminal_one_that_lies_in_memory_already_stays_there(chat: Any) -> None:
    """The server ends the request with 507 if it could move nothing more. That does not mean that all of them are on the card."""
    rt = chat()
    a, b = rt.h["ash"], rt.h["birch"]
    rt.adapter._post_once(OFFLOAD, {"brick_ids": [a], "target": "ram"}, 5)  # another KVDeck
    rt.flare.ram, rt.flare.says = FILE, 9 * FILE
    rt.flare.held[b]["last_used_ms"] = 0
    assert rt._park_whole([a, b], strip=True)["status"] == 507
    assert (rt.flare.tier(a), rt.flare.tier(b)) == ("ram", None)


def test_in_the_terminal_what_is_refused_is_not_asked_for_one_by_one(chat: Any) -> None:
    rt = chat()
    rt.flare.ram, rt.flare.says = 0, 9 * FILE
    rt.room._put_aside([f"{n}.py" for n in rt.h])
    assert len(rt.flare.asked(OFFLOAD)) == 1 and not set(rt.h.values()) & set(rt.flare.held)


def test_in_the_terminal_the_old_text_of_a_bookmark_does_not_stay_uncounted(chat: Any) -> None:
    """The text before an edit is kept for the bookmark. With no memory for it, it leaves the card and is compiled again if it is needed."""
    rt = chat()
    old = rt.h["ash"]
    rt.bookmark_session("before")
    rt.flare.ram, rt.flare.says = 0, 9 * FILE
    rt.mount_file_text("ash.py", "ash = 2  # another tree\n" * 60)
    assert rt.flare.tier(old) is None and rt.flare.asked(OFFLOAD) == [(OFFLOAD, [old])]
    rt.switch_session("before")
    assert in_the_question(rt) == NAMES[:3] and any("ash_59 = 59" in b.get("body_text", "") for p, b in rt.flare.log if p == EXTRACT)


# --- all of it, at random ---


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_whatever_happens_the_page_knows_where_its_files_are(page: Any, seed: int, old: bool) -> None:
    """Files are moved, brought back, loaded and taken out, the memory and the card shrink and grow, copies break, and another person moves
    files too. With the new server the page is right after each of its own moves, and with both every question has the whole deck."""
    rng, k = random.Random(seed), page(old, files=6)
    f = k.flare
    for _ in range(40):
        step = rng.choice(["move", "move", "ssd", "back", "back", "load", "load", "ask", "ram", "card", "break", "other"])
        some = rng.sample(NAMES, rng.randint(1, 4))
        with f.lock:
            if step == "ram":
                f.ram, f.says = rng.randint(0, 6) * FILE, rng.choice([None, 100 * FILE])
            elif step == "card":
                f.pages = 2 * PAGES * rng.randint(9, 20)
            elif step == "break":
                f.broken = {b for b in f.held if f.tier(b) != "vram" and rng.random() < 0.3}
                f.unfetched = {b for b in f.held if rng.random() < 0.1}
            elif step == "other":
                f.post(rng.choice([OFFLOAD, RELOAD]), {"brick_ids": [k.h[n] for n in some], "target": "ram"})
        answers = len(f.answers)
        if step in ("move", "ssd", "back"):
            try:
                if step == "back":
                    some = [n for n in some if lies(k, n) in ("ram", "nvme")]
                    back(k, *some) if some else None
                else:
                    move(k, *some, target="nvme" if step == "ssd" else "ram")
            except ServerBusyError:
                pass
            for n in some if not old and len(f.answers) > answers else ():
                if lies(k, n) == "deck":
                    stored = k._active_helios_ids.get(k.ids[n])
                    assert stored is None or f.tier(stored) in ("vram", None), (step, n)
                elif stored := k.vault_bricks[k.ids[n]].get("helios_brick_id"):
                    assert f.tier(stored) == lies(k, n), (step, n)
        elif step == "load":
            for n in some:
                if lies(k, n) != "deck":
                    k.mount_entity(k.ids[n])
        elif step == "ask":
            deck = [n for n in NAMES if lies(k, n) == "deck"]
            before = {i for i, b in k.vault_bricks.items() if b.get("aside")}
            joined, now = ask(k), {i for i, b in k.vault_bricks.items() if b.get("aside")}
            assert set(joined) == {n for n in deck if k.ids[n] not in now - before}, "or it had to leave a full card, and the person was told"
            for n in NAMES if not old else ():
                if lies(k, n) == "ram":
                    assert f.tier(k.vault_bricks[k.ids[n]]["helios_brick_id"]), "it is somewhere"
    f.pages, f.ram, f.says, f.broken, f.unfetched = 100_000, 100 * FILE, None, set(), set()
    for n in NAMES:
        if lies(k, n) != "deck":
            k.mount_entity(k.ids[n])
    assert ask(k) == NAMES


def test_the_coding_agent_puts_no_other_file_away_than_the_one_it_names(page: Any) -> None:
    k = page()
    (k.workspace_root / "ash.pyi").write_text("".join(f"stub_{i}: int  # grows by the river\n" for i in range(60)), encoding="utf-8")
    other = k.mount_file("ash.pyi")["brick"]["id"]
    ask(k)
    k.adapter._post_once(OFFLOAD, {"brick_ids": [k._active_helios_ids[k.ids["ash"]]], "target": "nvme"}, 5)  # another program at the same server
    CodingToolbox(k, mode="kv_os", interactive_approvals=False).kv_offload(path="ash.py")
    deck = [b["id"] for b in k.active_bricks]
    assert other in deck and k.ids["ash"] not in deck


def test_a_file_that_somebody_let_go_of_and_somebody_else_stored_again_is_joined_quickly(page: Any) -> None:
    k, n = page(), "cedar"
    move(k, n)
    k.mount_entity(k.ids[n])
    ask(k)
    held = {h: dict(b) for h, b in k.flare.held.items()}
    k.adapter.finish_plan(k.adapter.begin_plan(), k, [])  # an older question that ends last lets go of all
    k.flare.held.update(held)  # and another KVDeck has stored the same under the same names
    short, sync = [], k._sync_kv

    def seen(*a: Any, **kw: Any) -> Any:
        res = sync(*a, **kw)
        short.append(bool(res.get("fast_path_hit")))
        return res

    k._sync_kv = seen  # type: ignore[method-assign]
    assert ask(k) == ask(k) == ask(k) == NAMES[:3]
    assert short[-1], "the old join is used again and not made anew for each question"
    k.flare.held.clear()  # what the other one has stored is not ours to take off


def test_a_file_that_comes_while_a_question_on_an_empty_deck_runs_is_joined_with_llama_cpp_too(tmp_path: Path, serve: Any) -> None:
    files_in(tmp_path / "ws")
    ad = LlamaCppAdapter(base_url=serve(True)[1])
    ad.extract_brick = lambda brick_id, *a, **k: {"helios_brick_id": "h_" + brick_id, "tokens": 640, "pages": 10, "cached": False, "extract_ms": 1.0, "wall_ms": 1.0}  # type: ignore[method-assign]
    k = StudioKernel(tmp_path / "ws", adapter=ad, guardrails=GuardrailsEngine(tmp_path / "ws", audit_path=tmp_path / "a.jsonl"), state_dir=tmp_path / "state")
    look, me, loaded = k.refresh_catalog, threading.current_thread(), []

    def load_beside(*a: Any, **kw: Any) -> Any:
        if sys._getframe(1).f_code.co_name == "_sync_kv" and threading.current_thread() is me and not loaded:
            loaded.append(True)
            t = threading.Thread(target=k.mount_file, args=("ash.py",))
            t.start()
            t.join()
        return look(*a, **kw)

    k.refresh_catalog = load_beside  # type: ignore[method-assign]
    k.sync_kv(skip_mount=True, for_question=True)
    joined = [b["id"] for b in k.sync_kv(skip_mount=True, for_question=True)["brick_meta"]]
    assert loaded and [b["id"] for b in k.active_bricks if b.get("file") == "ash.py"][0] in joined
