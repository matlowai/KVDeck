"""After a restart the files that were loaded are loaded again: same order, pins, excerpts and groups. CPU only."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel, _content_hash
from kvlink.studio.server import create_server

from test_brick_fronts import FrontAdapter

NAMES = ("ash", "birch", "cedar", "dogwood")


def text(n: str) -> str:
    return "".join(f"{n} line {i} grows by the river\n" for i in range(30)) + f"WORD_{n}\n"


class Asked(FrontAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def health(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"live": True, "reachable": True, "online": True, "ok": True, "model_id": "m"}

    def stream_completion(self, *a: Any, **k: Any) -> Iterator[dict[str, Any]]:
        self.asked.append(json.dumps(k.get("messages")) + "".join("".join(self.made.get(h, ())) for h in k.get("brick_ids") or self.joined))
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


class Studio:
    def __init__(self, tmp_path: Path) -> None:
        self.ws, self.st = tmp_path / "ws", tmp_path / "state"
        self.ws.mkdir()
        for n in NAMES:
            (self.ws / f"{n}.md").write_text(text(n), encoding="utf-8")
        self.open: list[StudioKernel] = []
        self.k = self.start()

    def start(self) -> StudioKernel:
        k = StudioKernel(self.ws, adapter=Asked(), state_dir=self.st,
                         guardrails=GuardrailsEngine(self.ws, audit_path=self.st / "a.jsonl", floor_path=self.st / "none.json"))
        self.open.append(k)
        return k

    def again(self, killed: bool = True) -> StudioKernel:
        """`killed`: nothing is told to the old one."""
        if not killed:
            self.k.close()
        self.k = self.start()
        if hasattr(self.k, "deck"):
            self.k.deck.start()
            self.k.deck._thread.join(20)
        return self.k


@pytest.fixture()
def s(tmp_path: Path) -> Iterator[Studio]:
    studio = Studio(tmp_path)
    yield studio
    for k in studio.open:
        k.close()


def deck(k: StudioKernel) -> list[tuple[Any, ...]]:
    return [(b["id"], b.get("file"), b["tier"], bool(b.get("pinned")), b["content"]) for b in k.active_bricks if not b.get("auto_generated")]


def ask(k: StudioKernel) -> str:
    n = len(k.adapter.asked)
    list(k.stream_chat("What is in it?", enable_tools=False, context_mode="kv_os"))
    return "\n".join(k.adapter.asked[n:])


def hide(k: StudioKernel, name: str) -> None:
    pol = k.guardrails.get_policy()
    pol["rules"].append({"pattern": name, "mode": "deny", "reason": "x"})
    k.guardrails.update_policy(pol, headers={"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"})


@pytest.mark.parametrize("killed", [True, False])
def test_the_deck_is_as_it_was(s: Studio, killed: bool) -> None:
    ids = [s.k.mount_file(f"{n}.md")["brick"]["id"] for n in NAMES]
    s.k.reorder_bricks([ids[2], ids[0], ids[3], ids[1]])
    s.k.pin_brick(ids[0])
    s.k.evict_brick(ids[3], exact_only=True)
    was = deck(s.k)
    k = s.again(killed)
    assert deck(k) == was and [d[1] for d in was] == ["cedar.md", "ash.md", "birch.md"] and was[1][3]
    said = ask(k)
    assert all(f"WORD_{n}" in said for n in ("ash", "birch", "cedar")) and "WORD_dogwood" not in said
    assert k.standing_notices() == []


def test_the_question_after_it_does_not_empty_the_conversation(s: Studio) -> None:
    for n in NAMES[:2]:
        s.k.mount_file(f"{n}.md")
    ask(s.k)
    ask(s.again())
    k = s.again()
    assert k.threads[k.active_thread_id]["mounted_brick_ids"] == ["ash.md", "birch.md"] and len(deck(k)) == 2


def test_a_file_that_a_save_loaded(s: Studio) -> None:
    s.k.mount_file("ash.md")
    s.k.write_file("birch.md", "new\n", actor="human")
    was = deck(s.k)
    assert len(was) == 2 and deck(s.again()) == was


def test_nothing_loaded_stays_empty(s: Studio) -> None:
    bid = s.k.mount_file("ash.md")["brick"]["id"]
    ask(s.k)
    s.k.evict_brick(bid, exact_only=True)
    assert deck(s.again()) == [] and "WORD_ash" not in ask(s.k)


def test_a_state_folder_from_before_has_only_the_list_of_the_conversation(s: Studio) -> None:
    for n in NAMES[:2]:
        s.k.mount_file(f"{n}.md")
    ask(s.k)
    s.k.time_machine.set_meta("deck", None)
    s.k.deck._still = 1  # it does not know how to write it down
    assert [d[1] for d in deck(s.again())] == ["ash.md", "birch.md"]


def test_changed_gone_and_hidden_files(s: Studio) -> None:
    for n in NAMES:
        s.k.mount_file(f"{n}.md")
    s.k.time_machine._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    (s.ws / "ash.md").write_text("NEW_WORD\n", encoding="utf-8")
    (s.ws / "birch.md").unlink()
    hide(s.k, "cedar.md")
    k = s.again()
    said = ask(k)
    assert "NEW_WORD" in said and "WORD_dogwood" in said and "WORD_cedar" not in said and "WORD_birch" not in said
    assert [d[1] for d in deck(k)] == ["ash.md", "dogwood.md"]


def test_one_line_says_what_did_not_come_and_only_to_the_person(s: Studio) -> None:
    for n in NAMES:
        s.k.mount_file(f"{n}.md")
    (s.ws / "birch.md").unlink()
    hide(s.k, "cedar.md")
    k = s.again()
    lines = k.get_state()["notices"]
    assert len(lines) == 1 and "birch.md (not there any more)" in lines[0] and "cedar.md (hidden from models)" in lines[0]
    assert k.get_state(actor="agent")["notices"] == []
    ask(k)
    assert k.get_state()["notices"] == []


def test_no_text_is_written_down(s: Studio) -> None:
    s.k.mount_file("ash.md")
    s.k.mount_file("birch.md", content_override="birch line 3 grows by the river\n")
    said = s.k.time_machine.get_meta("deck")
    assert "ash.md" in said and "grows by the river" not in said


def test_excerpts_and_parts(s: Studio) -> None:
    whole = text("ash")
    s.k.mount_file("ash.md", content_override=whole[len(whole) // 2 :])
    s.k.mount_subdoc("birch.md", start_char=0, end_char=200)
    was = deck(s.k)
    assert deck(s.again()) == was


def test_a_passage_that_is_not_in_the_file_any_more_does_not_become_the_whole_file(s: Studio) -> None:
    lines = text("ash").splitlines(keepends=True)
    s.k.mount_file("ash.md", content_override="".join(lines[3:6]))
    s.k.mount_file("birch.md")
    was = deck(s.k)
    (s.ws / "ash.md").write_text("a new first line\n" + "".join(lines), encoding="utf-8")
    k = s.again()
    assert deck(k) == was and k.standing_notices() == []  # it is found at its new place
    (s.ws / "ash.md").write_text("".join(lines).replace("line 4", "line four"), encoding="utf-8")
    k = s.again()
    assert [b["file"] for b in k.active_bricks if b.get("file")] == ["birch.md"] and "line four" not in ask(k)
    assert k.deck.line == "Not loaded again after the restart: ash.md (only a passage of it was loaded, and that is not in the file any more)."


def test_several_files_in_one_brick(s: Studio) -> None:
    texts = {f"{n}.md": text(n) for n in NAMES[:3]}
    body = "\n".join(f"### FILE: {m}\n{t.rstrip()}\n" for m, t in texts.items()) + "\n"
    with s.k._lock:
        s.k.active_bricks.append({
            "id": "crate_root_0", "entity_id": "crate_root_0", "title": "crate:root (3 files)", "file": None, "crate_dir": "root", "tier": "T1",
            "kind": "crate", "members": list(texts), "member_contents": texts, "member_hashes": {m: _content_hash(t) for m, t in texts.items()},
            "residency": "TEXT_ONLY", "rev": 1, "pinned": False, "tokens": 900, "content": body, "content_hash": _content_hash(body), "tags": ["crate"],
        })
        s.k.bus_revision += 1
    s.k.emit("state_sync", {"reason": "test"})
    was = deck(s.k)
    assert deck(s.again()) == was
    hide(s.k, "birch.md")
    k = s.again()
    assert k.active_bricks[-1]["members"] == ["ash.md", "cedar.md"] and "WORD_birch" not in ask(k) and "birch.md (hidden" in k.deck.line


@pytest.mark.parametrize("said", [
    "{", "[]", "null", "7", '{"thread": "thr_main", "bricks": 3}', '{"thread": "thr_main", "bricks": [1, null, {"id": 4}, {"id": "x"}]}', "[" * 100_000,
    json.dumps({"thread": "thr_main", "bricks": [{"id": "x", "kind": "file", "file": "../../etc/hostname", "tier": "T1"}]}),
    json.dumps({"thread": "thr_main", "bricks": [{"id": "x", "kind": "crate", "file": None, "tier": "T1", "members": ["/etc/hostname", "../a.jsonl"]}]}),
    json.dumps({"thread": "thr_main", "bricks": [{"id": "x", "kind": "file", "file": "ash.md", "tier": "T1", "range": [0, -4]}]}),
    json.dumps({"thread": "thr_main", "bricks": [{"id": "x", "kind": "subdoc", "file": "ash.md", "tier": "T1", "asked": {"start_char": "1"}}]}),
])
def test_a_damaged_or_foreign_note_does_no_harm(s: Studio, said: str) -> None:
    s.k.time_machine.set_meta("deck", said)
    s.k.deck._still = 1
    k = s.again()
    assert deck(k) == [] and k.deck.ready.is_set()
    k.mount_file("ash.md")
    assert "WORD_ash" in ask(k)


def test_another_conversation_was_opened(s: Studio) -> None:
    first = s.k.active_thread_id
    s.k.mount_file("ash.md")
    second = s.k.create_thread(title="B")["id"]
    s.k.mount_file("birch.md")
    s.k.select_thread(first)
    k = s.again()
    assert [d[1] for d in deck(k)] == ["ash.md"]
    k.select_thread(second)
    assert [d[1] for d in deck(k)] == ["ash.md", "birch.md"] and [d[1] for d in deck(s.again())] == ["ash.md", "birch.md"]


def test_ended_while_the_files_are_read_again(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    for n in NAMES:
        s.k.mount_file(f"{n}.md")
    was, half = deck(s.k), s.start()
    real = half.mount_file

    def slow(rel: str, *a: Any, **k: Any) -> Any:
        if rel == "cedar.md":
            half.close()
        return real(rel, *a, **k)

    monkeypatch.setattr(half, "mount_file", slow)
    half.deck.start()
    half.deck._thread.join(20)
    assert deck(s.again()) == was


def test_a_question_waits_for_the_files_and_the_page_does_not(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    for n in NAMES:
        s.k.mount_file(f"{n}.md")
    k, go = s.start(), threading.Event()
    real = k.text_for_model
    monkeypatch.setattr(k, "text_for_model", lambda *a, **kw: go.wait(20) and real(*a, **kw))
    k.deck.start()
    assert k.get_state()["activeBricks"] is not None
    got: list[str] = []
    t = threading.Thread(target=lambda: got.append(ask(k)))
    t.start()
    t.join(0.3)
    assert t.is_alive() and not k.adapter.asked
    go.set()
    t.join(20)
    assert all(f"WORD_{n}" in got[0] for n in NAMES)


def test_the_server_starts_it(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "ash.md").write_text(text("ash"), encoding="utf-8")
    for _ in range(2):
        srv = create_server(port=0, workspace=tmp_path / "ws", adapter_override=Asked(), state_dir=tmp_path / "state", floor_path=tmp_path / "none.json")
        srv.kernel.deck.wait()
        files = [b.get("file") for b in srv.kernel.active_bricks if b.get("file")]
        srv.kernel.mount_file("ash.md")
        srv.server_close()
    srv.kernel.close()
    assert files == ["ash.md"]


@pytest.mark.skipif(os.name != "posix", reason="the pretended server is Linux only")
def test_bricks_that_the_model_server_still_has_are_not_compiled_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import test_on_save as t

    k = t.make(tmp_path, monkeypatch, on=False)
    for i in range(12):
        (k.workspace_root / f"n{i}.py").write_text(t.text(f"n{i}", i), encoding="utf-8")
        k.mount_file(f"n{i}.py")
    t.ask(k)
    k.server.bodies.clear()
    names, server = {b["helios_brick_id"] for b in k.active_bricks if b.get("file")}, k.server
    assert len(names) == 15
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", server.post), ("stream_completion", server.answer), ("metrics", server.metrics)):
        monkeypatch.setattr(ad, name, does)

    def bricks() -> dict[str, Any]:
        said = server.bricks()
        for row in said.get("data", said)["bricks"]:
            row.setdefault("n_tokens", 128)
        return said

    monkeypatch.setattr(ad, "list_engine_bricks", bricks)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m"})
    ad._last_model_id = "m"
    k._fronts.close()  # what the system does for a killed program
    k2 = StudioKernel(k.workspace_root, adapter=ad, guardrails=GuardrailsEngine(k.workspace_root, audit_path=tmp_path / "state" / "a.jsonl",
                      floor_path=tmp_path / "none.json"), state_dir=tmp_path / "state")
    k2.deck.start()
    k2.deck._thread.join(20)
    t.ask(k2)
    assert {b.get("helios_brick_id") for b in k2.active_bricks if b.get("file")} == names
    assert server.bodies == [], [b[:300] for b in server.bodies]
    k2.close()
    k.close()


def _again_with_its_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: int = 12) -> tuple[StudioKernel, Any]:
    """A Studio with loaded files is killed; a new one starts, and the model server still has the bricks."""
    import test_on_save as t

    k = t.make(tmp_path, monkeypatch, on=False)
    for i in range(files):
        (k.workspace_root / f"n{i}.py").write_text(t.text(f"n{i}", i), encoding="utf-8")
        k.mount_file(f"n{i}.py")
    t.ask(k)
    server = k.server
    server.bodies.clear()

    def bricks() -> dict[str, Any]:
        said = server.bricks()
        for row in said.get("data", said)["bricks"]:
            row.setdefault("n_tokens", 128)
        return said

    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    for name, does in (("_post", server.post), ("stream_completion", server.answer), ("metrics", server.metrics), ("list_engine_bricks", bricks)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m"})
    ad._last_model_id = "m"
    k._fronts.close()  # what the system does for a killed program
    k.undo_kept.close()
    k.kept.neighbours.close(False)
    k.on_save.close()  # else the killed one goes on watching the files and stores them too
    k2 = StudioKernel(k.workspace_root, adapter=ad, guardrails=GuardrailsEngine(k.workspace_root, audit_path=tmp_path / "state" / "a.jsonl",
                      floor_path=tmp_path / "none.json"), state_dir=tmp_path / "state")
    return k2, server


@pytest.mark.skipif(os.name != "posix", reason="the pretended server is Linux only")
def test_a_question_right_after_the_start_uses_them_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The question stops the compiling ahead, and must still find what the server has."""
    import test_on_save as t

    k, server = _again_with_its_server(tmp_path, monkeypatch)
    monkeypatch.setattr(k, "in_the_way", lambda: True)  # it is there before the first file is looked at
    k.deck.start()
    k.deck._thread.join(20)
    t.ask(k)
    assert server.bodies == [], [b[:80] for b in server.bodies]
    k.close()


@pytest.mark.skipif(os.name != "posix", reason="the pretended server is Linux only")
def test_old_bricks_that_nobody_uses_leave_the_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file changed while Studio was off: its old brick goes, the new one and all others stay. After the end nothing is left."""
    import test_on_save as t

    k, server = _again_with_its_server(tmp_path, monkeypatch, 3)

    def there() -> set[str]:
        said = server.bricks()
        return {r["brick_id"] for r in said.get("data", said)["bricks"]}

    before = there()
    (k.workspace_root / "n2.py").write_text(t.text("n2", 99), encoding="utf-8")
    server.post("/v1/kv/extract", {"brick_id": "sl_of_another_program", "body_text": "x" * 900, "chat_prefix_system": ""})
    server.bodies.clear()
    k.deck.start()
    k.deck._thread.join(20)
    t.ask(k)
    now = there()
    assert len(server.bodies) == 1 and "N2_LIMIT = 99" in server.bodies[0]
    assert [h[:9] for h in before - now] == ["sl_ent_n2"] and [h[:9] for h in now - before - {"sl_of_another_program"}] == ["sl_ent_n2"]
    k.close()
    assert there() == {"sl_of_another_program"}


@pytest.mark.skipif(os.name != "posix", reason="the pretended server is Linux only")
def test_after_an_update_with_another_message_in_front_the_old_bricks_leave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The message in front is part of every stored file. A Studio that was killed before the update has left all of them on the card,
    and the new one can use none: they are stored once more, and the old ones do not stay until somebody needs the room."""
    import test_on_save as t

    from kvlink.studio import kernel as kn

    now = kn.STUDIO_SYS_PROMPT
    monkeypatch.setattr(kn, "STUDIO_SYS_PROMPT", "You are what stood here before the update.")
    k, server = _again_with_its_server(tmp_path, monkeypatch, 3)
    monkeypatch.setattr(kn, "STUDIO_SYS_PROMPT", now)

    def there() -> set[str]:
        said = server.bricks()
        return {r["brick_id"] for r in said.get("data", said)["bricks"]}

    before = there()
    k.deck.start()
    k.deck._thread.join(20)
    t.ask(k)
    files = {b["helios_brick_id"] for b in k.active_bricks if b.get("file")}
    assert before and files and files <= there() and not before & there()
    k.close()
    assert there() == set()


@pytest.mark.skipif(os.name != "posix", reason="the pretended server is Linux only")
def test_a_second_studio_takes_nothing_off_that_the_first_uses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import test_on_save as t

    monkeypatch.setattr("kvlink.studio.undo_kept.UndoKept.alone", False)  # what the lock of the first one tells the second
    k, server = _again_with_its_server(tmp_path, monkeypatch, 3)
    said = server.bricks()
    before = {r["brick_id"] for r in said.get("data", said)["bricks"]}
    (k.workspace_root / "n2.py").write_text(t.text("n2", 99), encoding="utf-8")
    k.deck.start()
    k.deck._thread.join(20)
    t.ask(k)
    said = server.bricks()
    assert before <= {r["brick_id"] for r in said.get("data", said)["bricks"]}


def test_bricks_the_server_has_lost_meanwhile_are_not_taken_for_there(monkeypatch: pytest.MonkeyPatch) -> None:
    ad, rows = HeliosAdapter(base_url="http://127.0.0.1:9"), [{"brick_id": "a", "n_tokens": 64}, {"brick_id": "b", "n_tokens": 64}]
    said: dict[str, Any] = {"status": 200, "data": {"bricks": rows}}
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: said)
    ad.look_for_old_bricks()
    said = {"status": 200, "data": {"bricks": rows[:1]}}
    ad.finish_plan(ad.begin_plan(), object, None)
    assert set(ad._found) == {"a"}
    said = {"status": 503, "error": "slow"}
    ad.finish_plan(ad.begin_plan(), object, None)  # no list: they are compiled, and the question goes on
    assert ad._found == {}
