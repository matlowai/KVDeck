"""A loaded file that is saved is compiled before the question comes, once, and nothing is in anybody's way.

CPU only. The real kernel, the real client and real file notifications against a pretended server.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import on_save
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_parked_files import Server as Memory

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="file notifications here are Linux only")
REST = 0.05


class Server(Memory):
    """Counts compiles with their text, can hold one back, and says how busy it is."""

    def __init__(self, meminfo: Path) -> None:
        self.bodies: list[str] = []
        self.gate, self.inside = threading.Event(), threading.Event()
        self.gate.set()
        self.active = self.pending = 0
        self.free_pages = 100_000
        super().__init__(meminfo)

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract":
            self.bodies.append(body["body_text"])
            self.inside.set()
            assert self.gate.wait(10)
        return super().post(path, body, timeout)

    def metrics(self) -> dict:
        return {"flare_total_kv_pages": 100_000, "flare_free_kv_pages": self.free_pages, "flare_kv_page_tokens": 64,
                "flare_active_requests": self.active, "flare_pending_requests": self.pending, "flare_free_request_slots": 8}


def text(name: str, n: int) -> str:
    return f"{name.upper()}_LIMIT = {n}\n" + "".join(f"{name}_{i} = {i}  # the {name} grows by the river\n" for i in range(60))


def until(test: Callable[[], Any], seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.005)
    return False


def threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "kvdeck-on-save"]


def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on: bool = True) -> StudioKernel:
    ws, st = tmp_path / "ws", tmp_path / "state"
    ws.mkdir(exist_ok=True)
    for n in ("ash", "birch", "cedar"):
        (ws / f"{n}.py").write_text(text(n, 10), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    monkeypatch.setattr(on_save.OnSave, "REST_S", REST)
    server, ad = Server(tmp_path / "meminfo"), HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
    ad._last_model_id = "m"  # as the real `health` notes it
    k = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl", floor_path=tmp_path / "none.json"), state_dir=st)
    k.server = server  # type: ignore[attr-defined]
    if on:
        k.update_studio_config({"compile_on_save": "on"})
    for n in ("ash", "birch", "cedar"):
        k.mount_file(f"{n}.py")
    ask(k)
    time.sleep(3 * REST if on else 0)  # the first look at every file is over
    server.bodies.clear()
    server.inside.clear()
    return k


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    kernel = make(tmp_path, monkeypatch)
    yield kernel
    kernel.server.gate.set()  # type: ignore[attr-defined]
    kernel.close()


def ask(k: StudioKernel) -> list[tuple[str, dict]]:
    out = list(k.stream_chat("How high is the limit?", enable_tools=False, context_mode="kv_os"))
    assert not [p for e, p in out if e == "error"]
    return out


def save(k: StudioKernel, name: str, n: int) -> None:
    """As editors do: a new file, renamed over the old one."""
    f = k.workspace_root / f"{name}.py"
    new = f.with_name(f".{name}.tmp")
    new.write_text(text(name, n), encoding="utf-8")
    os.replace(new, f)


def limits(k: StudioKernel) -> list[str]:
    return [b[b.index("_LIMIT") + 9:].split("\n")[0] for b in k.server.bodies if "_LIMIT" in b]  # type: ignore[attr-defined]


def quiet(k: StudioKernel) -> None:
    """Nothing more is compiled."""
    time.sleep(4 * REST)
    n = len(k.server.bodies)  # type: ignore[attr-defined]
    time.sleep(2 * REST)
    assert len(k.server.bodies) == n  # type: ignore[attr-defined]


def told(k: StudioKernel) -> list[str]:
    return [e["payload"]["text"] for e in k.event_journal.replay_after(0, principal="human")["events"] if e["payload"].get("quiet")]


def test_ready_before_the_question(k: StudioKernel) -> None:
    before = dict(k._active_helios_ids)
    save(k, "birch", 42)
    assert until(lambda: k.on_save.counts["compiled"] == 1)
    assert limits(k) == ["42"] and told(k) == []
    assert k._active_helios_ids == before and set(before.values()) <= set(k.server.held)  # nothing is joined yet, the old one stays
    ask(k)
    assert limits(k) == ["42"]  # the question compiled nothing
    assert k.server.joined[-1] == list(k._active_helios_ids.values()) != list(before.values())
    assert k.on_save.counts == {"compiled": 1, "used": 1, "wasted": 0}
    assert told(k) == ["birch.py: changed on disk, read again"]


def test_the_same_bricks_and_fronts_as_without_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    joined = []
    for on in (False, True):
        (tmp_path / str(on)).mkdir()
        k = make(tmp_path / str(on), monkeypatch, on)
        for n in (11, 12, 13):
            save(k, "ash", n)
            assert not on or until(lambda: k.on_save.counts["compiled"] == n - 10)
            ask(k)
        joined.append([h.split("_", 1)[1:] for h in k.server.joined[-1]])
        assert limits(k) == ["11", "12", "13"]
        k.close()
    assert joined[0] == joined[1]


def test_off_is_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    k = make(tmp_path, monkeypatch, on=False)
    assert threads() == []
    save(k, "birch", 42)
    quiet(k)
    assert limits(k) == []
    ask(k)
    assert limits(k) == ["42"]
    k.update_studio_config({"compile_on_save": "on"})
    assert len(threads()) == 1
    k.update_studio_config({"compile_on_save": "off"})
    assert until(lambda: threads() == [])
    k.close()


def test_a_question_waits_for_the_running_compile_and_uses_it(k: StudioKernel) -> None:
    for i, n in enumerate(("ash", "birch", "cedar")):
        save(k, n, 40 + i)
    k.server.gate.clear()
    assert k.server.inside.wait(5)
    t = threading.Thread(target=ask, args=(k,))
    t.start()
    assert until(lambda: k._asking)
    time.sleep(2 * REST)
    k.server.gate.set()
    t.join(10)
    assert not t.is_alive() and sorted(limits(k)) == ["40", "41", "42"]
    assert k.on_save.counts["compiled"] == 1  # the rest was done by the question itself
    quiet(k)
    assert sorted(limits(k)) == ["40", "41", "42"]


def test_many_saves_few_compiles(k: StudioKernel) -> None:
    before = dict(k.on_save.counts)  # on a slow computer the thread has stored the last loaded file itself, before the first question
    stalls, last = 0, time.monotonic()
    for n in range(10):  # faster than the rest, unless the computer itself stood still: then the state of that moment is stored, too, and rightly
        save(k, "birch", 100 + n)
        stalls, last = stalls + (time.monotonic() - last > REST / 2), time.monotonic()
    assert until(lambda: limits(k)[-1:] == ["109"])
    for n in range(10):  # each after a pause that is longer than the first rest
        save(k, "birch", 200 + n)
        time.sleep(2 * REST)
    assert until(lambda: "209" in limits(k), 30)
    quiet(k)  # the outdated one goes after the new one is stored
    assert len(limits(k)) <= 4 + stalls
    held = [h for h in k.server.held if "birch" in h or h in k.on_save._ready.values()]
    ask(k)
    c = {what: n - before[what] for what, n in k.on_save.counts.items()}
    assert c["used"] == 1 and c["wasted"] == c["compiled"] - 1 == len(limits(k)) - 1
    assert set(k.server.held) >= set(k.server.joined[-1]) and len(held) <= 2


def test_the_newest_state_wins(k: StudioKernel) -> None:
    k.server.gate.clear()
    k._asking.add("another question")  # so that all three are taken over in one go
    for n in ("ash", "birch", "cedar"):
        save(k, n, 1)
    time.sleep(3 * REST)
    k._asking.clear()
    k.on_save.ring()
    assert k.server.inside.wait(5)
    save(k, "birch", 2)
    save(k, "cedar", 2)
    k.server.gate.set()
    assert until(lambda: k.on_save.counts["compiled"] == 3)
    quiet(k)
    assert sorted(limits(k)) == ["1", "2", "2"] and k.on_save.counts["wasted"] == 0


@pytest.mark.parametrize("why", ["waiting", "many", "full"])
def test_not_on_a_busy_server_or_a_full_card(k: StudioKernel, why: str) -> None:
    if why == "waiting":
        k.server.pending = 1
    elif why == "many":
        k.server.active = 4
    else:
        k.server.free_pages = 3_000
    deck = [b["id"] for b in k.active_bricks]
    save(k, "birch", 42)
    quiet(k)
    assert limits(k) == [] and [b["id"] for b in k.active_bricks] == deck and not [b for b in k.vault_bricks.values() if b.get("aside")]
    k.server.pending, k.server.active, k.server.free_pages = 0, 3, 100_000
    save(k, "birch", 43)
    assert until(lambda: limits(k) == ["43"])


def test_not_while_an_answer_is_running(k: StudioKernel) -> None:
    stream = k.stream_chat("How high is the limit?", enable_tools=False, context_mode="kv_os")
    assert any(e == "mount" for e, _ in stream)
    revision = k.bus_revision
    save(k, "birch", 42)
    quiet(k)
    assert limits(k) == [] and k.bus_revision == revision
    list(stream)
    assert until(lambda: limits(k) == ["42"])  # it was only put off


def test_a_hidden_file_is_not_read(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({"rules": [{"pattern": "birch.py", "mode": "deny"}]}))
    assert until(lambda: not k.model_may_see("birch.py"))
    read: list[Any] = []
    old = k.guardrails.safe_read_text
    monkeypatch.setattr(k.guardrails, "safe_read_text", lambda *a, **kw: read.append(a[0]) or old(*a, **kw))
    save(k, "birch", 42)
    save(k, "ash", 43)
    assert until(lambda: "43" in limits(k))
    quiet(k)
    assert "birch.py" not in read and "42" not in limits(k)


def test_a_tag_that_hides_the_new_text(k: StudioKernel) -> None:
    (k.workspace_root / "birch.py").write_text("---\ntags: [private]\n---\n" + text("birch", 42))
    quiet(k)
    assert "42" not in limits(k) and not [b for b in k.server.bodies if "BIRCH" in b]


def test_files_that_are_not_loaded_and_files_that_go(k: StudioKernel) -> None:
    (k.workspace_root / "other.py").write_text(text("other", 42))
    (k.workspace_root / "birch.py").unlink()
    quiet(k)
    assert limits(k) == [] and "birch.py" in [b.get("file") for b in k.active_bricks]  # the question sees to it
    ask(k)
    assert "birch.py" not in [b.get("file") for b in k.active_bricks]


def test_a_folder_that_is_loaded_later_and_taken_out(k: StudioKernel) -> None:
    (k.workspace_root / "deep").mkdir()
    f = k.workspace_root / "deep" / "elm.py"
    f.write_text(text("elm", 10))
    b = k.mount_file("deep/elm.py")["brick"]["id"]
    time.sleep(3 * REST)
    k.server.bodies.clear()
    f.write_text(text("elm", 42))
    assert until(lambda: limits(k) == ["42"])
    k.evict_brick(b)
    time.sleep(REST)
    n = len(k.server.bodies)
    f.write_text(text("elm", 43))
    quiet(k)
    assert len(k.server.bodies) == n


def test_no_thread_is_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fds = len(os.listdir("/proc/self/fd"))
    one = make(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, monkeypatch)
    two = make(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, monkeypatch)
    assert len(threads()) == 2
    save(one, "ash", 42)
    assert until(lambda: limits(one) == ["42"]) and limits(two) == []
    one.close()
    assert len(threads()) == 1
    two.server.gate.clear()
    save(two, "ash", 42)
    assert two.server.inside.wait(5)
    threading.Timer(0.1, two.server.gate.set).start()
    two.close()  # in the middle of a compile
    assert threads() == [] and until(lambda: not two.server.held)
    assert len(os.listdir("/proc/self/fd")) <= fds + 4  # databases of the kernels, no pipes or watches for each


def test_without_file_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(on_save.sys, "platform", "darwin")
    k = make(tmp_path, monkeypatch)
    assert threads() == []
    save(k, "birch", 42)
    ask(k)
    assert limits(k) == ["42"] and k.on_save.counts["compiled"] == 0
    k.close()


def test_saved_in_studio_or_saved_unchanged(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    old = k.compile_ahead
    monkeypatch.setattr(k, "compile_ahead", lambda: asked.append(1) or old())
    save(k, "birch", 10)
    k.write_file("ash.py", text("ash", 42), actor="human")
    quiet(k)
    assert limits(k) == ["42"] and asked == [] and k.on_save.counts["compiled"] == 0
