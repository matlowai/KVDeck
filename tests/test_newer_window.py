"""The window of `kvdeck chat` has Studio's agent as it comes. What a person of the older window would miss. A pretended model."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.tui import KVDeckTUI

from test_chat_studio_agent import ask, call, ws  # noqa: F401
from test_chat_studio_window import Terminal, window
from test_terminal_conversation import Texts, texts  # noqa: F401


def older(monkeypatch: pytest.MonkeyPatch, *more: Any) -> str:
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    try:
        return window(*more)
    finally:
        monkeypatch.delenv("KVDECK_CHAT_AGENT")


def test_the_newer_agent_answers_and_the_older_one_can_be_chosen(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    window(ws, texts, "Go")
    assert "grep_code" in json.dumps(texts.asked[0])
    said = older(monkeypatch, ws, texts, "Go", "/undo")
    assert "grep_code" not in json.dumps(texts.asked[1]) and "/undo is a command of the newer agent. The older one answers in this window: KVDECK_CHAT_AGENT=old is set." in said


def test_who_knows_the_older_window_hears_once_of_the_newer(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    assert "New: this window" not in window(ws, texts, "Go")  # nobody was here before, so nothing is new
    older(monkeypatch, ws, texts, "Go")
    first, second = window(ws, texts), window(ws, texts)
    assert "New: this window" in first and "KVDECK_CHAT_AGENT=old kvdeck chat" in first and "New: this window" not in second


def test_an_older_conversation_goes_on_with_the_agent_that_held_it(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    older(monkeypatch, ws, texts, "THE-OLD-QUESTION")
    said = window(ws, texts, "And now?", "/diff", more=("-c",))
    assert "THE-OLD-QUESTION" in json.dumps(texts.asked[-1]) and "grep_code" not in json.dumps(texts.asked[-1]) and "it has held this conversation" in said


def test_commands_of_the_person_in_kvdecks_own_folder_need_the_older(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".kv_os/prompts").mkdir(parents=True)
    (ws / ".kv_os/prompts/two.md").write_text("Say $1 twice")
    assert "it is needed for: .kv_os/prompts" in window(ws, texts, "/two HELLO", "/undo") and "Say HELLO twice" in json.dumps(texts.asked[0])
    ask(ws, texts, "Go")
    assert "grep_code" in json.dumps(texts.asked[1])  # a single question as before


def test_commands_and_skills_of_the_project_are_there(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".kvdeck/prompts").mkdir(parents=True)
    (ws / ".kvdeck/prompts/review.md").write_text("Review $1 with care")
    (ws / ".agents/skills/ship").mkdir(parents=True)
    (ws / ".agents/skills/ship/SKILL.md").write_text("---\nname: ship\ndescription: how a release is made\n---\nFIRST-THE-TESTS\n")
    said = window(ws, texts, "/review calc.py", "/skill:ship now", "/skill:fly", "/rewiev")
    assert "Review calc.py with care" in json.dumps(texts.asked[0]) and "how a release is made" in json.dumps(texts.asked[0]) and "FIRST-THE-TESTS" not in json.dumps(texts.asked[0])
    assert "FIRST-THE-TESTS\\n\\nnow" in json.dumps(texts.asked[1]) and len(texts.asked) == 2 and "There is no skill fly" in said and "Unknown command: /rewiev" in said


def test_a_command_shows_what_it_prints_while_it_runs(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("run_command", command="echo the-first-line; while [ ! -e go ]; do sleep 0.05; done; echo the-last-line"), "Done."]
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("Run it")
        t.until(lambda: "\nthe-first-line" in t.said)
        assert "\nthe-last-line" not in t.said and "[done]" not in t.said
        (ws / "go").touch()
        t.until(lambda: "Done." in t.said)
        assert len(re.findall(r"(?m)^the-first-line", t.said)) == len(re.findall(r"(?m)^the-last-line", t.said)) == 1
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)


def test_a_long_output_stands_whole_on_the_screen(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("run_command", command="seq -f 'line-%g' 1 90; printf '\\033[31mred'"), "Done."]
    said = window(ws, texts, "Count")
    assert [said.count(f"line-{n}\n") for n in (1, 40, 41, 90)] == [1] * 4 and "\x1b" not in said


def test_a_file_that_is_read_first_is_named_and_the_line_goes_away(capsys: pytest.CaptureFixture[str]) -> None:
    class Screen:
        said = ""

        def write(self, text: str) -> None:
            self.said += text

        def flush(self) -> None: ...

        def isatty(self) -> bool:
            return True

    out = Screen()
    KVDeckTUI(object(), stdin=object(), stdout=out, ansi=True, force_stdlib=True).render_stream_events([{"type": "reads", "file": "a\nb.py"}, {"type": "content", "delta": "Hello"}])  # type: ignore[arg-type]
    assert "the model reads a\\nb.py ..." in out.said and re.search(r"\.\.\.[^H]*\r[^H]*\x1b\[K\rHello", out.said)


def test_who_goes_on_with_an_older_conversation_hears_of_the_newer_window_later(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    older(monkeypatch, ws, texts, "Go")
    assert "New: this window" not in window(ws, texts, more=("-c",)) and "New: this window" in window(ws, texts)


def test_what_the_page_would_say_beside_a_command_stands_here_too(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    def keep(self: Any, _: str) -> str:
        for words in ("TOLD-BESIDE", "Kept.", "TOLD-BESIDE"):
            self.kernel.emit("notice", {"text": words})
        self.kernel.emit("notice", {"text": "QUIET", "quiet": True})
        return "Kept."

    monkeypatch.setattr(StudioWindow, "_do_keep", keep)
    assert "Kept.\nTOLD-BESIDE\nKVDeck" in (said := window(ws, texts, "/keep")) and "QUIET" not in said


def test_a_loaded_file_that_somebody_else_changed_is_named(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    def keep(self: Any, _: str) -> str:
        (ws / "calc.py").write_text("ANOTHER = 77\n")
        return "Kept."

    monkeypatch.setattr(StudioWindow, "_do_keep", keep)
    said = window(ws, texts, "/mount calc.py", "Go", "/keep", "And now?", "Again")
    assert said.count("calc.py: changed on disk, read again") == 1
    assert "ANOTHER = 77" not in json.dumps(texts.asked[0]) and "ANOTHER = 77" in json.dumps(texts.asked[1])


def test_a_command_at_the_question_after_a_stop_is_run_and_not_sent(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    window_ = KVDeckTUI.__new__(KVDeckTUI)
    window_._typed_ahead = ["typed before"]
    window_.runtime = SimpleNamespace(help_lines=lambda: [("/undo", ""), ("/load FILE", "")])
    for typed, goes_on, next_lines in (
        ("/quit", None, ["/quit", "typed before"]), ("/load a.py", None, ["/load a.py", "typed before"]),
        ("/etc/hosts is the file I mean", "/etc/hosts is the file I mean", ["typed before"]), ("call it total", "call it total", ["typed before"]), ("", None, ["typed before"]),
    ):
        window_._typed_ahead = ["typed before"]
        monkeypatch.setattr(window_, "_read_line", lambda _, typed=typed: typed)
        assert (window_._prompt_steer_correction(), window_._typed_ahead) == (goes_on, next_lines), typed
