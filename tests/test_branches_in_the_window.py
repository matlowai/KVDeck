"""Commands of the older window that the one with Studio's agent has too, each with what the page has for it. A pretended model."""
from __future__ import annotations

import json
from pathlib import Path

from test_chat_studio_agent import call, page, ws  # noqa: F401
from test_chat_studio_window import REPAIR, window
from test_terminal_conversation import Texts, texts  # noqa: F401


def sent(texts: Texts) -> str:  # noqa: F811
    return json.dumps(texts.asked[-1]["messages"])


def test_a_branch_leaves_the_conversation_as_it_was(ws: Path, texts: Texts) -> None:  # noqa: F811
    first = page(ws, texts)  # what the page has open stays open there
    try:
        before = first.time_machine.get_meta("active_thread_id")
    finally:
        first.close()
    texts.says = ["ONE-SAID", "TWO-SAID", "THREE-SAID", "FOUR-SAID"]
    said = window(ws, texts, "/fork", "First", "Second", "/fork 1", "Third", "/tree", "/talks 2", "Fourth", "/tree", "/fork 9")
    assert "This conversation has no question yet." in said and "There is no question 9 in this conversation" in said
    assert "ONE-SAID" in json.dumps(texts.asked[2]) and "TWO-SAID" not in json.dumps(texts.asked[2])
    assert "TWO-SAID" in sent(texts) and "THREE-SAID" not in sent(texts)
    assert "Branched off behind question 1 of: First ... Second (/talks 2)" in said and "branched off: Branch from question 1: First ... Third (/talks 2)" in said
    k = page(ws, texts)
    try:
        assert sorted(len(t["turns"]) for t in k.threads.values() if t["turns"]) == [2, 3] and k.time_machine.get_meta("active_thread_id") == before
    finally:
        k.close()


def test_a_whole_copy_keeps_the_files_and_is_open_after_a_new_start(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "First", "/mount calc.py", "/fork", "/files", "Second", "/undo")
    assert "with all of it" in said and "calc.py" in said.partition("with all of it")[2] and "return a - b" in sent(texts)
    window(ws, texts, "Third", more=("-c",))
    assert "Second" in sent(texts)


def test_rewind_takes_questions_out_and_undo_brings_them_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "ONE-SAID", "TWO-SAID", "THREE-SAID", "FOUR-SAID"]
    said = window(ws, texts, "Repair", "Second", "/rewind", "Third", "/rewind 0", "/undo", "/tree", "Fourth", "/rewind 7", "/rewind 3")
    assert "TWO-SAID" not in json.dumps(texts.asked[3]) and "ONE-SAID" in json.dumps(texts.asked[3])
    out = said.partition("The last 2 questions and their answers are taken out")[2]
    assert "stays: calc.py" in out and "Brought back: what /rewind had taken out" in out and "a + b" in (ws / "calc.py").read_text()
    assert "ONE-SAID" in sent(texts) and "THREE-SAID" in sent(texts) and "There is no question 7" in out and "nothing was taken out" in out
    assert "stays: calc.py" not in said.partition("The last question and its answer are taken out")[2].partition("The last 2 questions")[0]


def test_notes_are_those_of_the_agent(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("kv_w0_pin", key="rule", value="calc.py stays small"), call("kv_w0_pin", key="day", value="release on Friday"), "Noted."]
    said = window(ws, texts, "/notes", "Note it", "/notes", "/notes calc.py", "/notes other.py", "/files", "/status")
    assert "This conversation has no notes." in said and said.count("- calc.py stays small") == 2 and said.count("- release on Friday") == 1 and "no notes about other.py" in said
    assert "No file is loaded." in said and "Loaded: 0 files" in said and "This conversation: 1 question\n" in said


def test_a_file_is_put_away_and_comes_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "/mount calc.py", "/yoink calc.py", "/files", "/yoink calc.py", "/back calc.py", "/bus", "/back")
    assert "Put calc.py away." in said and "No file is loaded." in said and "calc.py is not loaded." in said and "No file had to leave the card." in said
    assert "\nkvdeck> calc.py\n" in said


def test_how_files_are_joined_is_the_setting_of_the_page(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "/bus join", "/bus join decay_blend", "/bus join sideways")
    assert "joined with: auto" in said and "joined with: decay_blend" in said and "sideways is no way to join files" in said
    k = page(ws, texts)
    try:
        assert k.compose_setting() == "decay_blend"
    finally:
        k.close()


def test_the_rest_says_what_is_so_here(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "/compact", "/soul", "/core", "/wrap", "/mcp", "/reload", "/check", "/check calc.py", "/canary")
    assert "is not in this window yet" not in said and "Unknown command" not in said and not texts.asked
    assert "nothing to shorten by hand" in said and said.count("no souls") == 3 and "tools of MCP servers" in said and "has no checks" in said and "[CANARY PASS" in said


def test_a_command_of_the_person_with_such_a_name_goes_first(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".kvdeck/prompts").mkdir(parents=True)
    for name in ("tree", "check", "compact", "undo"):
        (ws / f".kvdeck/prompts/{name}.md").write_text(f"MINE-{name} $1")
    said = window(ws, texts, "/tree now", "/check now", "/compact now", "/undo")
    assert [f"MINE-{n} now" in json.dumps(q) for n, q in zip(("tree", "check", "compact"), texts.asked)] == [True] * 3 and len(texts.asked) == 3 and "nothing to take back" in said
