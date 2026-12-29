"""What was forgotten, in Studio or with `/forget` in `kvdeck chat`, is loaded by no older list of either program: snapshots, conversations,
the files of the last time. Real Studio, real chat, one pretended server that stores files."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.cli import main
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.talk_place import TalkPlace

from test_os_brick_fronts import serve  # noqa: F401

SECRET = "The code is BIRCH."
LEFT = "Forgotten in another KVDeck, so no longer loaded here: s.txt. Load it by name if you want it."


@pytest.fixture()
def both(tmp_path: Path, serve: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")  # Studio and the older window: two programs with notes and conversations of their own
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, text in (("a.txt", "The river is long."), ("s.txt", SECRET)):
        (ws / name).write_text(f"{text}\n" + f"{name} grows by the water.\n" * 60)
    engine, url = serve()
    opened: list[StudioKernel] = []

    def studio() -> StudioKernel:
        """A new start of Studio on the same project."""
        while opened:
            opened.pop().close()
        st = tmp_path / "state"
        k = StudioKernel(ws, adapter=HeliosAdapter(base_url=url), guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
        opened.append(k)
        k.deck.start()
        k.deck.wait()
        return k

    def chat(typed: str) -> tuple[str, str]:
        out, n = io.StringIO(), len(engine.requests)
        main(["--workspace", str(ws), "--backend", url, "--no-tui", "--adapter", "helios", "--tier", "kv_native"], stdin=io.StringIO(f"{typed}/quit\n"), stdout=out)
        return out.getvalue(), json.dumps(engine.requests[n:])

    yield ws, studio, chat, engine
    while opened:
        opened.pop().close()


def loaded(k: StudioKernel) -> set[str]:
    return {str(b["file"]) for b in k.active_bricks if b.get("file")}


def brick(k: StudioKernel, name: str) -> str:
    return next(str(b["id"]) for b in k.active_bricks if b.get("file") == name)


def with_both(k: StudioKernel) -> str:
    """Both files are loaded, in the open conversation and in a snapshot, whose id comes back."""
    for name in ("a.txt", "s.txt"):
        k.mount_file(name)
    k._persist_thread_context(k.active_thread_id)
    return str(k.save_snapshot("before")["snapshot"]["id"])


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("where", ["studio", "chat"])
def test_a_snapshot_leaves_out_what_was_forgotten_after_it_was_saved(both: Any, where: str, again: bool) -> None:
    ws, studio, chat, engine = both
    k = studio()
    snap = with_both(k)
    if where == "studio":
        k.forget_brick(brick(k, "s.txt"))
    else:
        chat("/mount s.txt\n/forget s.txt\n")
    if again:
        k = studio()
    n = len(engine.requests)
    res = k.restore_snapshot(snap)
    k.sync_kv()
    assert loaded(k) == {"a.txt"} and SECRET not in json.dumps(engine.requests[n:])
    assert res["forgotten"] == ["s.txt"] and res["forgotten_line"] == "Forgotten since then, not loaded: s.txt. Load it by name if you want it."
    kept = next(s for s in k.snapshots if s["id"] == snap)
    assert [d["file"] for d in kept["bricks"]] == ["a.txt", "s.txt"]  # it stays as it was saved


def test_the_times_of_saving_and_forgetting(both: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forgotten 0.2 ms after a snapshot was saved, and a snapshot that is saved while Forget is at work: neither loads the file."""
    _, studio, _, _ = both
    k = studio()
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1_798_346_878.8326)
        snaps = [with_both(k)]
        m.setattr("time.time", lambda: 1_798_346_878.8328)
        k.forget_brick(brick(k, "s.txt"))
    assert k.restore_snapshot(snaps[0])["forgotten"] == ["s.txt"] and loaded(k) == {"a.txt"}
    k.mount_file("s.txt")
    evict = k.evict_brick

    def and_save(*a: Any, **kw: Any) -> Any:
        snaps.append(str(k.save_snapshot("meanwhile")["snapshot"]["id"]))
        return evict(*a, **kw)

    k.evict_brick = and_save  # type: ignore[method-assign]
    assert k.restore_snapshot(snaps[0]) and loaded(k) == {"a.txt", "s.txt"}  # loaded by its name since
    k.forget_brick(brick(k, "s.txt"))
    for snap in snaps:
        assert k.restore_snapshot(snap)["forgotten"] == ["s.txt"] and loaded(k) == {"a.txt"}


def test_a_file_that_is_loaded_again_by_name_is_loaded_and_comes_with_the_lists_again(both: Any) -> None:
    _, studio, _, _ = both
    k = studio()
    snap = with_both(k)
    k.forget_brick(brick(k, "s.txt"))
    k.mount_file("s.txt")
    assert "s.txt" in loaded(k)
    assert "s.txt" in loaded(studio())
    k = studio()
    assert not k.restore_snapshot(snap)["forgotten"] and "s.txt" in loaded(k)
    k.forget_brick(brick(k, "s.txt"))  # and once more
    assert k.restore_snapshot(snap)["forgotten"] == ["s.txt"]


def test_a_snapshot_that_was_saved_after_the_forgetting_has_it(both: Any) -> None:
    _, studio, _, _ = both
    k = studio()
    with_both(k)
    k.forget_brick(brick(k, "s.txt"))
    time.sleep(0.01)
    k.mount_file("s.txt")
    later = k.save_snapshot("after")["snapshot"]["id"]
    k.evict_brick(brick(k, "s.txt"))
    assert not k.restore_snapshot(later)["forgotten"] and "s.txt" in loaded(k)


def test_what_the_chat_forgot_does_not_come_back_with_a_conversation_of_studio(both: Any) -> None:
    ws, studio, chat, engine = both
    k = studio()
    with_both(k)
    first = k.active_thread_id
    other = k.create_thread("Other")["id"]
    k.select_thread(first)
    assert loaded(k) == {"a.txt", "s.txt"}
    k.select_thread(other)
    chat("/mount s.txt\n/forget s.txt\n")
    told: list[str] = []
    k.emit, said = lambda name, data, **kw: told.append(str(data.get("text"))) if name == "notice" else None, k.emit  # type: ignore[method-assign]
    n = len(engine.requests)
    res = k.select_thread(first)
    k.sync_kv()
    k.emit = said  # type: ignore[method-assign]
    assert loaded(k) == {"a.txt"} and SECRET not in json.dumps(engine.requests[n:])
    assert res["forgotten"] == ["s.txt"] and told in ([res["forgotten_line"]], [LEFT, res["forgotten_line"]])  # it leaves the deck that is open too, by itself or now
    k.select_thread(other)
    assert "forgotten" not in k.select_thread(first)  # said once


def test_nor_with_a_new_start_of_studio(both: Any) -> None:
    ws, studio, chat, engine = both
    k = studio()
    with_both(k)
    k.close()
    chat("/mount s.txt\n/forget s.txt\n")
    n = len(engine.requests)
    k = studio()
    k.sync_kv()
    assert loaded(k) == {"a.txt"} and SECRET not in json.dumps(engine.requests[n:])
    assert any("s.txt (forgotten since then" in line for line in k.deck.lines())


def test_what_studio_forgot_does_not_come_back_in_the_chat(both: Any) -> None:
    ws, studio, chat, _ = both
    chat("/mount a.txt\n/mount s.txt\nWhich river?\n")
    rows = [json.loads(line) for line in (TalkPlace(ws).folder / "session.jsonl").read_text().splitlines()]
    node = next(r["node_id"] for r in rows if r.get("user_text"))
    assert SECRET in chat(f"/switch {node}\nAnd now?\n")[1]  # as long as nobody has forgotten it
    k = studio()
    k.mount_file("s.txt")
    k.forget_brick(brick(k, "s.txt"))
    k.close()
    shown, sent = chat(f"/switch {node}\n/bus\nAnd now?\n")
    assert SECRET not in sent and "s.txt  " not in shown and "a.txt  " in shown


def test_a_file_that_was_renamed_stays_out_under_both_names(both: Any) -> None:
    ws, studio, _, _ = both
    k = studio()
    snap = with_both(k)
    (ws / "s.txt").rename(ws / "t.txt")
    k.read_changed_files()
    k._files_now([(brick(k, "s.txt"), "s.txt")] if "s.txt" in loaded(k) else [])
    k.forget_brick(next(str(b["id"]) for b in k.active_bricks if b.get("file") in ("s.txt", "t.txt")))
    res = k.restore_snapshot(snap)
    assert loaded(k) == {"a.txt"} and res["forgotten"] in (["t.txt"], ["s.txt"])


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("answer", [(503, {"error": "Connection refused"}), (200, {"data": [{"id": "another"}]})])
def test_it_is_forgotten_while_the_model_server_is_away(both: Any, monkeypatch: pytest.MonkeyPatch, renamed: bool, answer: tuple[int, dict]) -> None:
    """Switched off, or another server at its address. A renamed file has a text that the server has never counted."""
    ws, studio, _, engine = both
    k = studio()
    with_both(k)
    with monkeypatch.context() as m:
        m.setattr(k.adapter, "_post", lambda *a, **kw: answer)
        m.setattr(k.adapter, "_get_json", lambda *a, **kw: answer)
        if renamed:
            (ws / "s.txt").rename(ws / "t.txt")
            k.read_changed_files()
        res = k.forget_brick(next(str(b["id"]) for b in k.active_bricks if b.get("file") in ("s.txt", "t.txt")))
        assert loaded(k) == {"a.txt"} and TalkPlace(ws).forgotten().keys() >= ({"t.txt"} if renamed else {"s.txt"})
        assert not res["ok"] and "soon" not in res and "on the model server, which are tried again with every question" in res["error"]
    k.sync_kv()  # it is there again
    assert "BIRCH" not in str(list(engine.held.values()))
    k.sync_kv()  # and with the next one KVDeck knows that
    assert not k._not_forgotten


def test_it_is_said_if_it_cannot_be_written_down_and_is_tried_again(both: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, studio, _, _ = both
    k = studio()
    with_both(k)
    with monkeypatch.context() as m:
        m.setattr(TalkPlace, "forget_files", lambda *a, **kw: "No space left on device")
        res = k.forget_brick(brick(k, "s.txt"))
    assert not res["ok"] and "No space left on device" in json.dumps(res) and "s.txt" not in TalkPlace(ws).forgotten()
    k.forget_left.again()
    assert "s.txt" in TalkPlace(ws).forgotten()


def test_without_the_file_nothing_is_left_out(both: Any) -> None:
    _, studio, _, _ = both
    k = studio()
    snap = with_both(k)
    k.evict_brick(brick(k, "s.txt"))  # taken out is not forgotten
    assert k.restore_snapshot(snap)["forgotten"] == [] and loaded(k) == {"a.txt", "s.txt"}


def test_a_note_that_rests_on_the_file_does_not_count_as_the_file(both: Any) -> None:
    """The piece with the notes was taken for the file: still loaded, so nothing was written down, and every older list loaded it again."""
    ws, studio, chat, _ = both
    chat("/mount a.txt\n/mount s.txt\nWhich river?\n")
    rows = [json.loads(line) for line in (TalkPlace(ws).folder / "session.jsonl").read_text().splitlines()]
    node = next(r["node_id"] for r in rows if r.get("user_text"))
    k = studio()
    snap = with_both(k)
    noted = k.dispatch_tool_call("kv.update_memory", {"ops": [{"op": "add", "section": "verified_facts", "text": "They like short answers"}]})
    assert noted["ok"] and "s.txt" in next(b for b in k.active_bricks if b["id"] == "w0_working_memory")["from_files"]
    k.forget_brick(brick(k, "s.txt"))
    assert "s.txt" in TalkPlace(ws).forgotten()
    assert k.restore_snapshot(snap)["forgotten"] == ["s.txt"] and loaded(k) == {"a.txt"}
    k = studio()
    assert loaded(k) == {"a.txt"} and k.restore_snapshot(snap)["forgotten"] == ["s.txt"]
    shown, sent = chat(f"/switch {node}\n/bus\nAnd now?\n")
    assert SECRET not in sent and "s.txt  " not in shown and "a.txt  " in shown


def test_what_a_tool_said_of_it_does_not_count_as_the_file_either(both: Any) -> None:
    ws, studio, _, _ = both
    k = studio()
    with_both(k)
    k.mount_ephemeral_t3(brick_id="said", title="What a tool said", content="It has 61 lines")
    next(b for b in k.active_bricks if b["id"] == "said")["from_files"] = ["s.txt"]
    k.forget_brick(brick(k, "s.txt"))
    assert "s.txt" in TalkPlace(ws).forgotten()
