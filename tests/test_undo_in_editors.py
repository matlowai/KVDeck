"""Undo and Redo where a person writes: first the typing, then the last saved step in this file, never over a later text.

Both editors run whole in node against the real server (`test_unsaved_text`). CPU only.
"""
from __future__ import annotations

import re

import pytest

from test_cut_from_editor import web  # noqa: F401
from test_unsaved_text import FILES, runner

SETUP = """
  const id = SKIN === "code_ide" ? "#ide-btn-" : "#scriv-btn-";
  const [undoB, redoB] = ["undo", "redo"].map((n) => box.querySelector(id + n));
  const now = Date.now; let shift = 0; Date.now = () => now() + shift;      // a pause between two words
  const word = (t) => { text.value += t; text.on.input({ inputType: "insertText" }); };
  const pause = () => { shift += 5000; };
  const said = () => at(2).textContent;
  const press = async (b = undoB) => { await b.on.click(); await rest(); };
"""


@pytest.fixture(params=["code_ide", "chronicler"])
def page(request, web):  # noqa: F811
    run = runner(web, request.param)
    return lambda what: run(SETUP + what)


def by_the_model(k, text: str) -> None:
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "rules": [{"pattern": "**", "mode": "rw"}]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    k.write_file("a.md", text, actor="agent", expected_hash=None)


def test_typing_goes_back_word_by_word_and_comes_again(page) -> None:
    out = page("""
      word("o"); word("n"); word("e"); pause(); word(" "); word("two"); out.title = undoB.title; out.redo0 = redoB.hidden;
      await press(); out.one = [text.value === old + "one", redoB.hidden, at(4).textContent.endsWith("•")];
      await press(); out.none = [text.value === old, at(4).textContent.endsWith("•")];
      await press(redoB); await press(redoB); out.again = [text.value === old + "one two", redoB.hidden];
      await press(); word("three"); out.other = [text.value === old + "onethree", redoB.hidden]; out.disk = disk() === old;""")
    assert out == {"title": "Undo typing (Ctrl+Z)", "redo0": True, "one": [True, False, True], "none": [True, False],
                   "again": [True, True], "other": [True, True], "disk": True}


def test_the_keys(page) -> None:
    out = page("""
      const key = (key, more = {}) => { let own = false; text.on.keydown({ key, ctrlKey: true, metaKey: false, altKey: false, shiftKey: false, preventDefault: () => (own = true), ...more }); return own; };
      word("x"); out.own = [key("z")]; out.back = text.value === old; out.own.push(key("Z", { shiftKey: true })); out.again = text.value === old + "x";
      key("z"); out.own.push(key("y")); out.y = text.value === old + "x"; out.own.push(key("c"), key("z", { altKey: true }), key("z", { ctrlKey: false }));""")
    assert out == {"own": [True, True, True, False, False, False], "back": True, "again": True, "y": True}


def test_after_typing_comes_the_last_saved_step_and_redo_brings_the_text_back(page) -> None:
    out = page("""
      type("first"); await save(); await open("b.md"); type(text.value + "b"); await save(); await open("a.md");
      await press(); out.typing = [text.value === old, disk()];                     // the typing before the save goes back first, in the editor
      await press(); out.saved = [text.value === old, disk() === old, said()];
      await press(); out.end = [text.value === old, said()];
      await press(redoB); out.again = [text.value, disk() === old, at(4).textContent.endsWith("•")];
      out.b = disk("b.md");""")
    assert out["typing"] == [True, "first"]
    assert out["saved"][:2] == [True, True] and re.fullmatch(r"Took back: Saved a\.md, \d\d:\d\d", out["saved"][2])
    assert out["end"] == [True, "Nothing more to take back in this file"] and out["again"] == ["first", True, True]
    assert out["b"] == FILES["b.md"] + "b"  # Undo in one file leaves the other alone


def test_two_saves_on_the_way_go_back_together(page) -> None:
    out = page("""
      word("1"); await save(); pause(); word("2"); await save(); pause(); word("3");
      for (let i = 0; i < 3; i++) await press(); out.typing = [text.value === old, disk() === old + "12"];
      await press(); out.saved = [text.value === old, disk() === old, at(4).textContent.endsWith("•"), marked(), line()];""")
    assert out == {"typing": [True, True], "saved": [True, True, False, [], None]}


def test_a_step_of_the_model_is_named_as_such(page, web) -> None:  # noqa: F811
    by_the_model(web.k, "by the model")
    out = page("""
      out.old = old; out.title = undoB.title; await press(); out.back = [text.value, disk(), said()];
      await press(redoB); out.again = [text.value, disk()];""")
    assert out["old"] == "by the model" and out["title"] == "Undo the last saved step in this file (Ctrl+Z)"
    assert out["back"][:2] == [FILES["a.md"]] * 2 and "Saved a.md by the model" in out["back"][2] and "Redo brings the text back" in out["back"][2]
    assert out["again"] == ["by the model", FILES["a.md"]]


def test_never_over_a_text_that_came_later(page, web) -> None:  # noqa: F811
    web.k.write_file("a.md", "one", actor="human", expected_hash=None)
    out = page("""
      fs.writeFileSync(`${WS}/a.md`, "theirs"); await open("a.md"); await press(); out.left = [text.value, disk(), said()];""")
    assert out["left"][:2] == ["theirs", "theirs"] and "a.md was changed after this step, so Undo leaves it as it is" in out["left"][2]


def test_a_step_with_other_files_is_announced_first(page, web) -> None:  # noqa: F811
    web.k.commit_files([{"path": "a.md", "content": "A"}, {"path": "b.md", "content": "B"}], actor="human")
    out = page("""
      await press(); out.first = [text.value, disk("b.md"), said()]; await press(); out.second = [text.value, disk("b.md")];""")
    assert out["first"] == ["A", "B", "The last step here also changed b.md. Press Undo again to take all of it back."]
    assert out["second"] == [FILES["a.md"], FILES["b.md"]]


def test_a_file_that_was_made_in_the_step_does_not_go_away(page, web) -> None:  # noqa: F811
    web.k.write_file("new.md", "new", actor="human", expected_hash=None)
    out = page("""await open("new.md"); await press(); out.stays = [text.value, disk("new.md"), said()];""")
    assert out["stays"] == ["new", "new", "Nothing more to take back in this file"]


def test_typing_is_kept_for_each_file_and_not_mixed_with_a_new_text(page) -> None:
    out = page("""
      type("mine"); await open("b.md"); type("mine b"); await open("a.md"); await press(); out.a = text.value === old;
      await open("b.md"); await press(); out.b = text.value; await open("a.md");
      type("x"); type(old); fs.writeFileSync(`${WS}/a.md`, "theirs"); await open("b.md"); await open("a.md"); await press(); out.theirs = [text.value, disk()];""")
    assert out == {"a": True, "b": FILES["b.md"], "theirs": ["theirs", "theirs"]}


def test_undo_from_the_chat_is_seen_in_the_open_editor(page, web) -> None:  # noqa: F811
    by_the_model(web.k, "one")
    out = page("""
      await sdk.files.takeBack(null); dispatchSseEvent("state_sync", { reason: "undo:file_write" }); await until(() => text.value !== "one"); await rest(); out.text = text.value;""")
    assert out["text"] == FILES["a.md"]


def test_only_the_person_sees_the_steps(web) -> None:  # noqa: F811
    from kvlink.studio.guardrails import AccessDeniedByGuardrail

    with pytest.raises((AccessDeniedByGuardrail, ValueError, PermissionError)):
        web.k.last_step_in("../outside.md")
    assert web.k.last_step_in("a.md") is None
