"""Two KVDecks have the same project open, or one of them is closed: what the person makes one forget is gone in the other too.

Real kernels and the real chat, over HTTP against the pretended server of test_os_brick_fronts.py, which stores files."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_os_brick_fronts import serve  # noqa: F401

SECRET = "The code is BIRCH."
LINE = "Forgotten in another KVDeck, so no longer loaded here: s.txt. Load it by name if you want it."


class Two:
    """Opens KVDecks on one project."""

    def __init__(self, tmp: Path, serve: Any) -> None:  # noqa: F811
        self.ws, self.st, self.serve = tmp / "ws", tmp / "state", serve
        self.ws.mkdir()
        for name, text in (("a.txt", "The river is long."), ("s.txt", SECRET), ("z.txt", "The hill is steep.")):
            (self.ws / name).write_text(f"{text}\n" + f"{name} grows by the water.\n" * 60)
        self.engine, self.url = serve()
        self.open: list[Any] = []

    def studio(self, adapter: Any = None, **more: Any) -> StudioKernel:
        k = StudioKernel(self.ws, adapter=adapter or HeliosAdapter(base_url=self.url), guardrails=GuardrailsEngine(self.ws, audit_path=self.st / "a.jsonl"), state_dir=self.st, **more)
        k.told = []  # type: ignore[attr-defined]
        emit = k.emit

        def noted(name: str, data: Any, **kw: Any) -> Any:
            if name == "notice":
                k.told.append(data["text"])  # type: ignore[attr-defined]
            return emit(name, data, **kw)

        k.emit = noted  # type: ignore[method-assign]
        self.open.append(k)
        return k

    def chat(self, adapter: Any = None, **more: Any) -> KVOSRuntime:
        rt = KVOSRuntime(self.ws, adapter=adapter or HeliosAdapter(base_url=self.url), offline=True, enable_time_machine=False, **more)
        self.open.append(rt)
        return rt

    def close(self, k: Any) -> None:
        self.open.remove(k)
        k.close()

    def stored(self, words: str = SECRET) -> list[str]:
        return [h for h, made in self.engine.held.items() if words in repr(made)]

    def asks(self, k: Any) -> str:
        """All that goes to the server with one question: the texts, and what the stored pieces hold that it names."""
        n = len(self.engine.requests)
        if isinstance(k, KVOSRuntime):
            self.events = list(k.run_turn("Where is the river?"))
        else:
            list(k.stream_chat("Where is the river?", enable_tools=False, context_mode="kv_os", allow_native_bricks=True))
        some = self.engine.requests[n:]
        chats = [b for p, b in some if "messages" in b]
        assert chats
        return json.dumps(some) + "".join(repr(self.engine.held.get(h)) for b in chats for h in b.get("kvlink_brick_ids") or [])


@pytest.fixture()
def two(tmp_path: Path, serve: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    made = Two(tmp_path, serve)
    yield made
    for k in reversed(made.open):
        k.close()


def loaded(k: StudioKernel) -> set[str]:
    return {f for b in k.active_bricks for f in (b.get("file"), *(b.get("members") or ())) if f}


def forget(k: Any, name: str = "s.txt") -> Any:
    if isinstance(k, KVOSRuntime):
        return k.handle_slash_command(f"/forget {name}")
    return k.forget_brick(next(str(b["id"]) for b in [*k.active_bricks, *k.vault_bricks.values()] if b.get("file") == name))


# --- loaded in the other ---


@pytest.mark.parametrize("first", ["page", "chat"])
def test_it_leaves_the_other_with_one_line_and_is_not_sent(two: Any, first: str) -> None:
    b = two.studio()
    a = two.studio() if first == "page" else two.chat()
    for name in ("a.txt", "s.txt", "z.txt"):
        b.mount_file(name)
    a.mount_file("s.txt") if first == "page" else a.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    assert SECRET in two.asks(b)
    forget(a)
    assert SECRET not in two.asks(b)
    assert loaded(b) == {"a.txt", "z.txt"} and b.told.count(LINE) == 1
    assert SECRET not in repr((b.active_bricks, b.vault_bricks, b.undo_stack)) and not two.stored()


def test_the_older_chat_lets_it_go_too(two: Any) -> None:
    rt = two.chat()
    for name in ("s.txt", "a.txt"):
        rt.mount_file_text(name, (two.ws / name).read_text())
    a = two.studio()
    a.mount_file("s.txt")
    assert SECRET in two.asks(rt)
    forget(a)
    assert SECRET not in two.asks(rt) and rt._mounted == ["a.txt"] and not two.stored()
    assert LINE in repr(two.events)
    rt.mount_file_text("s.txt", (two.ws / "s.txt").read_text())  # by name it goes as before
    assert SECRET in two.asks(rt) and "s.txt" in rt._mounted


def test_the_older_chat_forgets_loads_and_forgets_again(two: Any) -> None:
    rt = two.chat()
    for _ in range(2):
        rt.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
        assert forget(rt)["ok"]


def test_loaded_by_name_after_the_forgetting_it_stays(two: Any) -> None:
    a, b = two.studio(), two.studio()
    a.mount_file("s.txt")
    b.mount_file("s.txt")
    forget(a)
    b.mount_file("s.txt")
    assert SECRET in two.asks(b) and loaded(b) == {"s.txt"}


def test_loaded_again_in_the_first_the_old_text_leaves_the_other_all_the_same(two: Any) -> None:
    a, b = two.studio(), two.studio()
    a.mount_file("s.txt")
    b.mount_file("s.txt")
    two.asks(b)
    forget(a)
    (two.ws / "s.txt").write_text("Another text.\n" * 9)
    a.mount_file("s.txt")
    sent = two.asks(b)
    assert SECRET not in sent and loaded(b) == set() and b.told == [LINE] and SECRET not in repr(b.undo_stack)


def test_a_time_to_come_in_the_list_bans_nothing(two: Any) -> None:
    """From a folder of somebody else, or a clock that was wrong."""
    a = two.studio()
    a.mount_file("s.txt")
    place = a.forgotten_since.talks()
    place.forget_files(["s.txt"], time.time() + 1e8)
    two.asks(a)
    assert loaded(a) == set()
    time.sleep(0.02)  # the clock of the disk goes in steps
    a.mount_file("s.txt")
    assert SECRET in two.asks(a) and loaded(a) == {"s.txt"}


def test_between_two_requests_of_one_run(two: Any) -> None:
    a, b = two.studio(), two.studio()
    a.mount_file("s.txt")
    b.mount_file("s.txt")
    b.sync_kv(skip_mount=True, for_question=True)  # as the run does before each request
    forget(a)
    assert b.sync_kv(skip_mount=True, for_question=True)["brick_meta"] == [] or not two.stored()
    assert loaded(b) == set() and not two.stored()


def test_only_the_file_leaves_a_group(two: Any) -> None:
    b = two.studio()
    texts = {n: (two.ws / n).read_text() for n in ("a.txt", "s.txt")}
    body = "\n".join(f"### FILE: {n}\n{t}" for n, t in texts.items())
    b.active_bricks.append({
        "id": "crate_x", "entity_id": "crate_x", "title": "crate:. (2 files)", "file": None, "crate_dir": ".", "tier": "T1", "kind": "crate", "members": list(texts),
        "member_contents": texts, "member_hashes": {}, "residency": "TEXT_ONLY", "rev": 1, "pinned": False, "tokens": 900, "content": body, "content_hash": "x",
        "tags": ["crate"], "excised_ranges": [],
    })
    assert SECRET in two.asks(b)
    a = two.studio()
    a.mount_file("s.txt")
    forget(a)
    sent = two.asks(b)
    assert SECRET not in sent and "The river is long." in sent and loaded(b) == {"a.txt"} and LINE in b.told


def test_forgotten_under_its_new_name(two: Any) -> None:
    b = two.studio()
    b.mount_file("s.txt")
    two.asks(b)
    (two.ws / "s.txt").rename(two.ws / "t.txt")
    a = two.studio()
    a.mount_file("t.txt")
    forget(a, "t.txt")
    assert SECRET not in two.asks(b) and not loaded(b)


def test_of_two_parts_the_forgotten_one_leaves(two: Any) -> None:
    (two.ws / "m.py").write_text(f"def f():\n    return '{SECRET}'\n" + "    # by the river\n" * 900 + "\n\ndef g():\n    return 'open'\n" + "    # by the hill\n" * 900)
    a, b = two.studio(), two.studio()
    for k in (a, b):
        part, other = (k.mount_subdoc("m.py", slice_key=name)["brick"]["id"] for name in "fg")
    assert SECRET in two.asks(b)
    a.forget_brick(part)
    sent = two.asks(b)
    assert SECRET not in sent and "return 'open'" in sent and [x["id"] for x in b.active_bricks if x.get("file") == "m.py"] == [other]
    assert any("no longer loaded here: m.py [f" in t for t in b.told)
    assert "m.py" not in a.forgotten_since.known()[0]  # the file itself is not forgotten


@pytest.mark.parametrize("keeps", [True, False])
def test_a_window_that_keeps_nothing(two: Any, keeps: bool) -> None:
    from kvlink.os_core.studio_agent import StudioAgent

    w = StudioAgent(two.ws, HeliosAdapter(base_url=two.url), keep=keeps)
    two.open.append(w)
    w.load(["s.txt"])
    a = two.studio()
    a.mount_file("s.txt")
    forget(a)
    n = len(two.engine.requests)
    said = [e.get("text") for e in w.run_agent_loop("Where is the river?", max_tokens=65536) if e["type"] == "card_full"]
    assert said == [LINE] and SECRET not in json.dumps(two.engine.requests[n:]) and loaded(w.kernel) == set() and not two.stored()


def test_a_part_leaves_the_older_chat(two: Any) -> None:
    (two.ws / "m.py").write_text(f"def f():\n    return '{SECRET}'\n" + "    # by the river\n" * 900 + "\n\ndef g():\n    return 'open'\n" + "    # by the hill\n" * 900)
    rt, a = two.chat(), two.studio()
    text = (two.ws / "m.py").read_text()
    rt.mount_file_text("m.py::f", text[: text.index("def g")])
    rt.mount_file_text("m.py::g", text[text.index("def g"):])
    part, _ = (a.mount_subdoc("m.py", slice_key=name)["brick"]["id"] for name in "fg")
    a.forget_brick(part)
    two.asks(rt)
    assert rt._mounted == ["m.py::g"] and not [h for h in two.engine.held if "::f" in h or "m.py::f" in repr(two.engine.held[h])]


# --- Undo in the other (A5) ---


@pytest.mark.parametrize("first", ["page", "chat"])
def test_undo_in_the_other_does_not_bring_it_back(two: Any, first: str) -> None:
    b = two.studio()
    a = two.studio() if first == "page" else two.chat()
    a.mount_file("s.txt") if first == "page" else a.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    b.mount_file("a.txt")
    b.evict_brick(b.mount_file("s.txt")["brick"]["id"])
    forget(a)
    res = b.undo_event()
    assert res["ok"] and loaded(b) == {"a.txt"} and SECRET not in two.asks(b)
    assert "Forgotten since then, not loaded: s.txt. Load it by name if you want it." in res["label"]
    b.mount_file("s.txt")
    assert loaded(b) == {"a.txt", "s.txt"} and SECRET in two.asks(b)


def test_taken_out_after_the_forgetting_and_before_anybody_looked(two: Any) -> None:
    b = two.studio(OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"))  # stores nothing, so it does not listen between questions
    b.mount_file("a.txt")
    out = b.mount_file("s.txt")["brick"]["id"]
    two.studio().forgotten_since.write(["s.txt"])
    b.evict_brick(out)
    assert "s.txt" not in {x.get("file") for x in b.vault_bricks.values()}
    assert b.undo_event()["ok"] and loaded(b) == {"a.txt"} and SECRET not in repr((b.active_bricks, b.vault_bricks, b.undo_stack))


def test_the_kernel_that_forgot_says_it_with_undo_too(two: Any) -> None:
    a = two.studio()
    a.mount_file("a.txt")
    a.evict_brick(a.mount_file("s.txt")["brick"]["id"])
    forget(a)
    assert "Forgotten since then, not loaded: s.txt." in a.undo_event()["label"] and loaded(a) == {"a.txt"} and not a.told.count(LINE)


# --- a Studio that is closed (A5b) ---


def test_a_closed_studio_had_taken_it_out(two: Any) -> None:
    k = two.studio()
    k.evict_brick(k.mount_file("s.txt")["brick"]["id"])
    two.close(k)
    assert SECRET in k.vault_path.read_text()
    rt = two.chat()
    rt.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    forget(rt)
    k = two.studio()
    assert not k.vault_bricks and SECRET not in k.vault_path.read_text()


def test_a_closed_studio_carries_it_out_at_its_next_start(two: Any) -> None:
    k = two.studio()
    k.write_file("s.txt", "An ordinary text.\n")
    k.write_file("z.txt", "Another hill.\n")
    k.mount_file("s.txt")
    two.close(k)
    rt = two.chat()
    rt.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    said = forget(rt)["output"]
    assert "Undo" in said and "s.txt" in said and "next start" in said
    k = two.studio()
    assert SECRET not in repr(k.undo_stack)
    k.close()
    two.open.remove(k)
    data = b"".join(p.read_bytes() for p in two.st.rglob("undo_*") if p.is_file())
    k = two.studio()
    texts = [bytes(__import__("zlib").decompress(d)) for (d,) in k.undo_kept._db.execute("SELECT data FROM texts")]
    assert data and not any(SECRET.encode() in t for t in texts) and any(b"The hill is steep." in t for t in texts)
    k.write_file("s.txt", f"{SECRET} Again.\n")  # what comes after the forgetting is kept as ever
    k.write_file("s.txt", "Third.\n")
    two.close(k)
    k = two.studio()
    assert f"{SECRET} Again." in repr(k.undo_stack)


def test_an_agent_does_not_see_when_a_file_was_read(two: Any) -> None:
    k = two.studio()
    k.mount_file("s.txt")
    k.sync_kv()
    assert not any("read" in key for b in k.active_bricks for key in b)


# --- the model server (A7) ---


class Away(HeliosAdapter):
    """Its server does not answer when something is to be deleted."""

    refuses = True

    def _post(self, path: str, body: Any, timeout: float = 0, **kw: Any) -> Any:
        if self.refuses and path == "/v1/kv/evict":
            return 0, {"error": "no answer"}
        return super()._post(path, body, timeout, **kw)


def test_another_server_does_not_settle_what_is_owed(two: Any) -> None:
    k = two.studio(Away(base_url=two.url))
    k.mount_file("s.txt")
    two.asks(k)
    assert not forget(k)["ok"] and two.stored()
    two.close(k)
    old, old_url = two.engine, two.url
    engine, url = two.serve()
    engine.held = dict(old.held)  # the very same names, but nobody has forgotten anything there
    k = two.studio(HeliosAdapter(base_url=url))
    k.sync_kv()
    k._finish_forgetting()
    assert engine.held.keys() >= {h for h in old.held if SECRET in repr(old.held[h])}
    assert any("s.txt" in b["text"] and old_url.split("//")[1].split("/")[0] in b["text"] for b in k.notice_buttons())
    two.close(k)
    k = two.studio(OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"))
    k._finish_forgetting()
    assert any("s.txt" in b["text"] for b in k.notice_buttons())
    two.close(k)
    k = two.studio()  # the first one again
    k.sync_kv()
    assert not two.stored() and not k.notice_buttons() and not any("s.txt" in t for t in k.standing_notices())


def test_the_older_chat_does_not_call_it_done_when_the_server_is_away(two: Any) -> None:
    adapter = Away(base_url=two.url)
    rt = two.chat(adapter)
    for name in ("s.txt", "a.txt"):
        rt.mount_file_text(name, (two.ws / name).read_text())
    said = forget(rt)["output"]
    assert two.stored() and "not on the model server" not in said and "did not answer" in said
    assert "and with /forget s.txt. The file itself stays on the disk" in said and "{" not in said
    adapter.refuses = False
    two.asks(rt)
    assert not two.stored()


# --- without a question ---


def test_an_idle_kvdeck_lets_go_as_soon_as_the_list_changes(two: Any) -> None:
    """By a file notification, not with the next question."""
    a, b = two.studio(), two.studio()
    a.mount_file("s.txt")
    b.mount_file("s.txt")
    b.mount_file("a.txt")
    two.asks(b)
    if b.elsewhere._bell is None:
        pytest.skip("no file notifications here")
    happened = threading.Event()
    b.told = Told(happened)
    time.sleep(0.2)  # the folder is watched by then. There is nothing to wait for from outside
    forget(a)
    assert happened.wait(20) and loaded(b) == {"a.txt"}
    end = time.monotonic() + 20  # b stores a.txt anew after it has told, and until then the old text is still needed there
    a.sync_kv()
    while two.stored() and time.monotonic() < end:
        time.sleep(0.05)
        a.sync_kv()
    assert not two.stored()


class Told(list):  # type: ignore[type-arg]
    def __init__(self, happened: threading.Event) -> None:
        super().__init__()
        self.happened = happened

    def append(self, line: str) -> None:
        super().append(line)
        if line == LINE:
            self.happened.set()


def test_out_already_but_another_file_was_stored_behind_it(two: Any) -> None:
    b = two.studio()
    out = b.mount_file("s.txt")["brick"]["id"]
    b.mount_file("a.txt")
    two.asks(b)
    b.evict_brick(out)
    b.vault_bricks.clear()
    assert SECRET in two.asks(b)  # in front of a.txt
    a = two.chat()
    a.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    forget(a)
    assert SECRET not in two.asks(b) and not two.stored()


def test_an_undo_step_from_before_a_restart(two: Any) -> None:
    b = two.studio()
    b.mount_file("a.txt")
    b.evict_brick(b.mount_file("s.txt")["brick"]["id"])
    two.close(b)
    a = two.chat()
    a.mount_file_text("s.txt", (two.ws / "s.txt").read_text())
    forget(a)
    b = two.studio()
    res = b.undo_event()
    assert "Forgotten since then, not loaded: s.txt." in res["label"] and "s.txt" not in loaded(b) and SECRET not in two.asks(b)


def test_two_that_owe_something_do_not_write_over_each_other(two: Any) -> None:
    a, b = two.studio(Away(base_url=two.url)), two.studio(Away(base_url=two.url))
    a.mount_file("s.txt")
    b.mount_file("z.txt")
    two.asks(a), two.asks(b)
    forget(a), forget(b, "z.txt")
    two.close(a), two.close(b)
    two.engine.requests.clear()
    k = two.studio()
    assert {"s.txt", "z.txt"} <= set(k._forgotten_titles.values())
    k.sync_kv()
    assert not two.stored() and not two.stored("The hill is steep.") and not k._not_forgotten and k.time_machine.get_meta("forget_left_by_server") in (None, "{}")
