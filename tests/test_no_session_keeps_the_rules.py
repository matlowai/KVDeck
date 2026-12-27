"""`kvdeck chat -p --no-session` keeps nothing of the conversation. What the person has cut out or hidden in the project holds all the same."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from test_chat_studio_agent import ask, call, page, ws  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401

SECRET = "the price is 4711"
TEXT = "x = 1\n" + "".join(f"line_{i} = {i}\n" for i in range(60)) + f"# {SECRET}\n" + "".join(f"more_{i} = {i}\n" for i in range(20)) + "y = 2\n"


def cut_out(ws: Path, server: Any, name: str = "a.py") -> None:  # noqa: F811
    """As the person does it on the page, which is closed afterwards."""
    (ws / name).write_text(TEXT)
    k = page(ws, server)
    try:
        k.mount_file(name)
        at = TEXT.index(SECRET)
        assert k.cut_from_editor(name, at, at + len(SECRET), SECRET)["ok"]
    finally:
        k.close()


@pytest.mark.parametrize("agent", ["studio", "old"])
@pytest.mark.parametrize("more", [[], ["--no-session"]])
def test_a_cut_passage_is_not_sent(ws: Path, texts: Texts, agent: str, more: list[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    cut_out(ws, texts)
    monkeypatch.setenv("KVDECK_CHAT_AGENT", agent)
    n = len(texts.asked)
    texts.says = [call("read_file" if agent == "studio" else "read", path="a.py"), "Done."]
    assert ask(ws, texts, *more, "@a.py", "What is the price?")[0] == 0
    sent = json.dumps(texts.asked[n:])
    assert len(texts.asked) >= n + 2 and "y = 2" in sent and SECRET not in sent


def test_the_cut_holds_after_an_edit_without_a_session(ws: Path, texts: Texts) -> None:  # noqa: F811
    """The agent changes the file above the passage. The page and the next question still leave it out."""
    cut_out(ws, texts)
    n = len(texts.asked)
    texts.says = [call("read_file", path="a.py"), call("edit_file", path="a.py", old_text="x = 1\n", new_text="x = 1\nw = 0\n"), "Done.", "Seen."]
    assert ask(ws, texts, "--no-session", "Add w")[0] == 0
    assert (ws / "a.py").read_text() == TEXT.replace("x = 1\n", "x = 1\nw = 0\n")
    assert ask(ws, texts, "--no-session", "@a.py", "And now?")[0] == 0
    assert SECRET not in json.dumps(texts.asked[n:])
    k = page(ws, texts)
    try:
        brick = k.mount_file("a.py")["brick"]
        assert "w = 0" in brick["content"] and SECRET not in brick["content"]
    finally:
        k.close()


@pytest.mark.parametrize("more", [[], ["--no-session"]])
def test_a_hidden_file_that_was_renamed_stays_hidden(ws: Path, texts: Texts, more: list[str]) -> None:  # noqa: F811
    (ws / "letter.txt").write_text(f"Dear all,\n{SECRET}\n")
    (ws / ".kvstudio").mkdir()
    (ws / ".kvstudio" / "guardrails.json").write_text(json.dumps({"rules": [{"pattern": "letter.txt", "mode": "deny"}]}))
    k = page(ws, texts)
    try:
        assert not k.model_may_see("letter.txt")
    finally:
        k.close()
    (ws / "letter.txt").rename(ws / "note.txt")
    n = len(texts.asked)
    texts.says = [call("read_file", path="note.txt"), call("run_command", command="echo hello"), "Done."]
    ask(ws, texts, *more, "What stands in note.txt?")
    assert len(texts.asked) > n and SECRET not in json.dumps(texts.asked[n:])
