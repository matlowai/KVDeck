"""Notes about a forgotten file: no conversation of Studio or `kvdeck chat` tells them again, whichever of the two forgot it. Real Studio,
real chat, one pretended server that stores files and says what the test wants noted."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.forgotten_notes import Forgetting, Note, words
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.working_memory import WorkingMemoryBoard
from kvlink.talk_place import FORGOTTEN, TalkPlace

from test_forgotten_for_both_programs import both, brick, loaded  # noqa: F401
from test_os_brick_fronts import serve  # noqa: F401

FROM_IT = "The code of the door is Birch"  # a word that only s.txt has
NAMED = "Look into s.txt for the rest"
OTHER = "The river grows"  # a.txt has these words too
STAYS = "They like short answers"
OWN = "My s.txt note: birch, ask Ann"
ALL = (FROM_IT, NAMED, OTHER, STAYS)


@pytest.fixture(autouse=True)
def one_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))  # both programs keep theirs in one folder, as they do by themselves


def ops(*texts: str) -> dict[str, Any]:
    return {"ops": [{"op": "add", "section": "verified_facts", "text": t} for t in texts]}


def note_in_studio(k: StudioKernel, *texts: str) -> None:
    assert k.dispatch_tool_call("kv.update_memory", ops(*texts))["ok"]
    k._persist_thread_context(k.active_thread_id)


def notes_in_chat(chat: Any, engine: Any, *texts: str) -> None:
    engine.script = [[("kv.update_memory", ops(*texts))], None]
    chat("/mount a.txt\n/mount s.txt\nWhich river?\n")


def nodes(ws: Path) -> list[str]:
    rows = [json.loads(line) for line in (TalkPlace(ws).folder / "session.jsonl").read_text().splitlines()]
    return [r["node_id"] for r in rows if r.get("user_text")]


def in_studio(k: StudioKernel) -> str:
    return str(k.working_memory.render_markdown())


def test_studio_forgets_its_own_notes_and_those_of_the_chat(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    notes_in_chat(chat, engine, *ALL)
    k = studio()
    for name in ("a.txt", "s.txt"):
        k.mount_file(name)
    note_in_studio(k, *ALL, "The door opens at 17")
    k.update_working_memory([{"op": "add", "text": OWN}], actor="human")
    first = k.active_thread_id
    k._persist_thread_context(first)
    k.sync_kv()
    res = k.forget_brick(brick(k, "s.txt"))
    k.sync_kv()
    assert res["ok"] and res["notes"]["gone"] == 2 and [n["text"] for n in res["notes"]["stay"]] == [OTHER, STAYS, "The door opens at 17"]
    assert "2 notes of the model or KVDeck go with it" in res["notes"]["lines"][0] and "3 other notes were written" in res["notes"]["lines"][1]
    assert "1 note that names it stays" in res["notes"]["lines"][2]
    for again in (k, studio()):
        text = in_studio(again)
        assert FROM_IT not in text and NAMED not in text and OTHER in text and STAYS in text and OWN in text
        assert "Birch" not in json.dumps(again.working_memory.snapshot()["recent_events"]).replace(OWN, "")
    assert not any(FROM_IT in body for _, body in engine.held.values())  # nor on the model server
    shown, sent = chat(f"/switch {nodes(ws)[-1]}\n/notes\nAnd now?\n")
    assert OTHER in shown and FROM_IT not in shown and NAMED not in shown
    assert OTHER in sent and FROM_IT not in sent and NAMED not in sent


def test_the_chat_forgets_its_own_notes_and_those_of_studio(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    k = studio()
    for name in ("a.txt", "s.txt"):
        k.mount_file(name)
    note_in_studio(k, *ALL)
    first, other = k.active_thread_id, k.create_thread("Other")["id"]
    engine.script = [[("kv.update_memory", ops(*ALL))], None, None]
    shown, sent = chat("/mount a.txt\n/mount s.txt\nWhich river?\n/forget s.txt\n/notes s.txt\nAnd now?\n")
    last = sent[sent.rindex("And now?") - 3000:]
    assert OTHER in last and FROM_IT not in last and NAMED not in last
    assert "2 notes of the model or KVDeck go with it" in shown and "2 other notes were written" in shown and "/notes s.txt shows them." in shown
    listed = shown[shown.index("Notes that name s.txt"):]
    assert f"- {OTHER}  (this conversation)" in listed and f"- {STAYS}" in listed and FROM_IT not in listed
    assert f"{OTHER}" in in_studio(k) or k.active_thread_id == other
    k.select_thread(first)  # Studio was open all the time
    assert FROM_IT not in in_studio(k) and NAMED not in in_studio(k) and OTHER in in_studio(k)
    k = studio()
    k.select_thread(first)
    assert FROM_IT not in in_studio(k) and OTHER in in_studio(k)


def test_a_conversation_that_is_open_in_the_other_program_leaves_them_out_with_the_next_question(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    k = studio()
    for name in ("a.txt", "s.txt"):
        k.mount_file(name)
    note_in_studio(k, *ALL)
    chat("/mount s.txt\n/forget s.txt\n")
    k._hold_cuts()  # as every question does
    piece = next(b["content"] for b in k.active_bricks if b["id"] == "w0_working_memory")
    assert OTHER in piece and FROM_IT not in piece and NAMED not in piece
    note_in_studio(k, STAYS + " still")  # what it keeps from now on has a later time, and the old note its own
    k = studio()
    assert FROM_IT not in in_studio(k) and STAYS + " still" in in_studio(k)


def test_what_is_noted_after_the_forgetting_is_not_touched(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    notes_in_chat(chat, engine, *ALL)
    chat("/mount s.txt\n/forget s.txt\n")
    notes_in_chat(chat, engine, *ALL)  # loaded again, and the very same words
    assert FROM_IT in chat(f"/switch {nodes(ws)[-1]}\nAnd now?\n")[1]
    assert FROM_IT not in chat(f"/switch {nodes(ws)[0]}\nAnd now?\n")[1]


def test_an_older_answer_in_studio_does_not_bring_them_back(both: Any) -> None:  # noqa: F811
    """A branch or going back takes the notes from the record of that answer."""
    ws, studio, chat, engine = both
    k = studio()
    for name in ("a.txt", "s.txt"):
        k.mount_file(name)
    list(k.stream_chat("Which river?"))
    note_in_studio(k, *ALL)
    list(k.stream_chat("And what else?"))
    k.update_working_memory([{"op": "remove", "id": it["id"]} for it in k.working_memory.snapshot()["pinned_items"]], actor="human")
    list(k.stream_chat("Thanks"))
    assert FROM_IT not in in_studio(k)
    k.fork_thread(turn_count=2)
    assert FROM_IT in in_studio(k)  # as long as nobody has forgotten the file
    k.update_working_memory([{"op": "remove", "id": it["id"]} for it in k.working_memory.snapshot()["pinned_items"]], actor="human")
    parent = next(t["parent_id"] for t in k.threads.values() if t.get("parent_id"))
    chat("/mount s.txt\n/forget s.txt\n")
    k.fork_thread(parent, turn_count=2)
    assert FROM_IT not in in_studio(k) and NAMED not in in_studio(k) and OTHER in in_studio(k)


def test_without_its_text_only_the_name_counts_and_that_is_said(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    notes_in_chat(chat, engine, *ALL)
    (ws / "s.txt").unlink()
    shown, _ = chat("/forget s.txt\n")
    assert "could not be compared" in shown and "1 note of the model or KVDeck goes with it" in shown and "3 other notes" in shown
    _, sent = chat(f"/switch {nodes(ws)[-1]}\nAnd now?\n")
    assert NAMED not in sent and FROM_IT in sent


def test_boards_that_an_older_version_has_kept(both: Any) -> None:  # noqa: F811
    """They do not say when a note was written or by whom. Without files behind it, it may be the person's."""
    ws, studio, chat, engine = both
    notes_in_chat(chat, engine, *ALL, OWN)
    file = TalkPlace(ws).folder / "session.jsonl"
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    for r in rows:
        if snap := (r.get("kv_manifest") or {}).get("w0_snapshot"):
            snap.pop("written")
            theirs = {it["id"] for items in snap["sections"].values() for it in items if it["text"] == OWN}
            snap["behind"] = {i: f for i, f in snap["behind"].items() if i not in theirs}
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    shown, _ = chat("/mount s.txt\n/forget s.txt\n")
    assert "1 note that names it stays, because it is yours or may be" in shown
    _, sent = chat(f"/switch {nodes(ws)[0]}\nAnd now?\n")
    assert FROM_IT not in sent and NAMED not in sent and OWN in sent and OTHER in sent


def test_the_words_of_the_person_stay_and_what_kvdeck_adds_goes(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    shown, sent = chat(f"/mount a.txt\n/mount s.txt\nWhich river?\n/compact {OWN}\n/wrap All of s.txt is read\nBefore?\n/forget s.txt\nAnd now?\n")
    before, after = sent[:sent.rindex("Before?")], sent[sent.rindex("Before?"):]
    assert "Mounted=" in before and OWN in after and "All of s.txt is read" in after and "Mounted=" not in after
    node = next(r["node_id"] for line in (TalkPlace(ws).folder / "session.jsonl").read_text().splitlines() if (r := json.loads(line)).get("kind") == "compact" and r["label"] == "C2")
    _, sent = chat(f"/switch {node}\nAnd now?\n")
    assert OWN in sent and "All of s.txt is read" in sent and "Mounted=" not in sent


def test_what_kvdeck_tells_of_edits_does_not_name_it_any_more(both: Any, serve: Any) -> None:  # noqa: F811
    ws, _, _, _ = both
    (ws / "s.py").write_text("def door(code='oak'):\n    return code\n")
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=serve()[1]), offline=True, no_context_files=True)
    try:
        rt.handle_slash_command("/mount s.py")
        rt.tools.edit("s.py", "code='oak'", "code='BIRCH'")
        rt.handle_slash_command("/wrap I have read s.py")
        rt.memory_core.history.append_lesson("s.py wants a word with five letters")
        rt.memory_core.history.append_lesson("Keep it short")
        rt.tools.edit("s.py", "return code", "return code.lower()")
        rt.tools.edit("s.py", "def door(code='BIRCH')", "def door(code='BIRCH', more=1)")
        told = lambda: "\n".join([rt.ledger_to_tell(), *rt.notices_to_tell(), *rt.diffs_to_tell()])  # noqa: E731
        assert "BIRCH" in told() and "five letters" in told() and "Mounted=" in told()
        rt.handle_slash_command("/forget s.py")
        assert "BIRCH" not in told() and "five letters" not in told() and "Mounted=" not in told()
        assert "I have read s.py" in told() and "Keep it short" in told()  # the person's own, and one about something else
        time.sleep(0.01)
        rt.handle_slash_command("/mount s.py")
        rt.tools.edit("s.py", "more=1", "more=2")
        assert "five letters" in told() and "more=2" in told()
    finally:
        rt.close()


def test_a_program_may_not_ask_for_the_notes(both: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import io

    from kvlink.os_core.cli import main

    ws, studio, chat, engine = both
    out = io.StringIO()
    main(["--workspace", str(ws), "--backend", "http://127.0.0.1:9", "--mode", "rpc"], stdin=io.StringIO('{"type": "slash", "id": "1", "command": "/notes"}\n'), stdout=out)
    assert "Only the person sees all notes" in out.getvalue()


@pytest.mark.skipif(os.name != "posix" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="rights of files")
def test_a_place_that_cannot_be_read_is_named(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    k = studio()
    k.mount_file("s.txt")
    note_in_studio(k, *ALL)
    db = next(k.state_dir.glob("timemachine_*.db"))
    k.close()
    db.chmod(0)
    try:
        shown, _ = chat("/mount s.txt\n/forget s.txt\n")
    finally:
        db.chmod(0o600)
    assert f"The notes in {db}" in shown and "could not be read" in shown


# --- the comparison and the board by themselves ---


def goes(text: str, mine: str, other: str = "", **how: Any) -> bool:
    note = Note(text, own=how.pop("own", False), behind=frozenset({"s.txt", "a.txt"}), **how)
    return Forgetting(["s.txt"], [mine], lambda f: other).goes(note)


@pytest.mark.parametrize(("text", "mine", "stays"), [
    ("launch code is birch", "launch_code = 'birch_wood'", False),
    ("the launchCode", "launch code", False),
    ("port 81", "port=81", False),
    ("There should be more", "there should be more", True),  # words that every text has
    ("暗号は白樺です", "扉の暗号は白樺", False),
    ("a plan for Monday", "The code is BIRCH", True),
])
def test_words(text: str, mine: str, stays: bool) -> None:
    assert goes(text, mine) is not stays and not goes(text, mine, own=True)
    assert not goes(text, mine, other=mine)  # the other file has the same words


@pytest.mark.parametrize(("text", "ordinary", "stays"), [
    ("Keep the tail of it", {"tail"}, True),  # one word that other files of the project have too
    ("The birch", {"tail"}, False),
    ("The birch has a tail", {"tail", "birch"}, False),  # two that of the files in front only this one has
])
def test_one_word_is_enough_only_if_no_other_file_of_the_project_has_it(text: str, ordinary: set[str], stays: bool) -> None:
    how = Forgetting(["s.txt"], ["tail birch"], lambda f: "", elsewhere=lambda wanted: wanted & ordinary)
    note = Note(text, own=False, behind=frozenset({"s.txt"}))
    assert how.goes(note) is not stays


@pytest.mark.parametrize("where", ["studio", "chat"])
def test_ordinary_is_what_a_model_may_read_elsewhere_in_the_project(both: Any, where: str) -> None:  # noqa: F811
    """A word that only a hidden file has too, or KVDeck's own record in the project, is not ordinary."""
    ws, studio, chat, engine = both
    (ws / "s.txt").write_text("The tail is oak, the head is BIRCH.\n" * 40)
    (ws / "more.md").write_text("a long tail\n")
    (ws / "hidden.md").write_text("birch and oak\n")
    (ws / ".kv_os").mkdir()
    (ws / ".kv_os" / "old.md").write_text("birch and oak\n")
    (ws / ".kvstudio").mkdir()
    (ws / ".kvstudio" / "guardrails.json").write_text('{"version": 1, "default_file_mode": "rw", "locked_paths": ["hidden.md"]}')
    noted = ("The tail comes last", "Mind the birch", "Oak too")
    if where == "chat":
        engine.script = [[("kv.update_memory", ops(*noted))], None]
        shown, _ = chat("/mount a.txt\n/mount s.txt\nWhich river?\n/forget s.txt\n/notes\n")
        left = shown[shown.index("Notes of this"):]
        assert "Looking through the notes" in shown and "a note about something else can be among them" in shown
    else:
        k = studio()
        for name in ("a.txt", "s.txt"):
            k.mount_file(name)
        note_in_studio(k, *noted)
        res = k.forget_brick(brick(k, "s.txt"))
        left = in_studio(k)
        assert res["notes"]["gone"] == 2 and "a note about something else can be among them" in res["notes"]["lines"][0]
    assert noted[0] in left and noted[1] not in left and noted[2] not in left


def test_a_note_that_was_written_with_other_files_stays() -> None:
    assert not Forgetting(["s.txt"], ["birch"], lambda f: "").goes(Note("birch", own=False, behind=frozenset({"a.txt"})))
    assert Forgetting(["s.txt"], ["birch"], lambda f: "").goes(Note("see s.txt", own=False))
    assert words("a I am it 7") == set()


def test_two_notes_never_have_the_same_number() -> None:
    """A model gives every summary the number 1; what is known of the first note was taken for the second one."""
    board = WorkingMemoryBoard()
    board.files_in_front = lambda: {"s.txt"}
    board.commit_turn_capsule(turn_index=1, turn_summary="one", keep_facts=["x"])
    board.files_in_front = lambda: {"a.txt"}
    board.commit_turn_capsule(turn_index=1, turn_summary="two", keep_facts=["y"])
    snap = board.snapshot()
    ids = [it["id"] for it in snap["pinned_items"]]
    assert len(set(ids)) == 4 and snap["behind"]["C1"] == ["s.txt"]
    board.apply_ops([{"op": "add", "text": t} for t in ("p", "q", "r")])
    board.apply_ops([{"op": "remove", "id": "f1"}])
    later = WorkingMemoryBoard()
    later.restore_snapshot(json.loads(json.dumps(board.snapshot())))
    later.apply_ops([{"op": "add", "text": "s"}])
    ids = [it["id"] for it in later.snapshot()["pinned_items"]]
    assert len(set(ids)) == len(ids) == 7


def test_the_line_on_the_disk_has_no_words_and_older_versions_pass_over_it(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    notes_in_chat(chat, engine, *ALL)
    chat("/mount s.txt\n/forget s.txt\n")
    text = (TalkPlace(ws).folder / FORGOTTEN).read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["name"] for r in rows if "name" in r] == ["s.txt"] and len(rows) == 2 and "irch" not in text and rows[1]["notes"]


def test_many_notes_and_many_forgotten_files_take_no_time() -> None:
    from kvlink.forgotten_notes import ForgottenNotes

    class Place:
        def forgotten_stamp(self) -> Any:
            return 1

        def forgotten_rows(self) -> Any:
            return [{"notes": ["x"] * 50, "salt": str(i), "at": 1.0} for i in range(300)] + [{"name": f"f{i}.txt", "at": 1.0} for i in range(300)]

        def forgotten(self, rows: Any) -> Any:
            return {r["name"]: r["at"] for r in rows if "name" in r}

    board = WorkingMemoryBoard()
    board.apply_ops([{"op": "add", "text": f"note {i} " + "word " * 30} for i in range(500)])
    board.forgotten = ForgottenNotes(Place)
    board.left_out()
    begin = time.process_time()
    for _ in range(20):
        board.left_out()
    assert time.process_time() - begin < 2.0
