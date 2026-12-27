"""Another program (an editor, Git) changes a file that the coding agent has, while it works. The disk is right, so the agent hears of it with its next
request, and the person sees that it did. Real kernel and tools, a pretended model."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from test_chat_studio_agent import CODE, REPAIR, ask, call, ws  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401

NOW = "def add(a, b, carry=0):\n    return a - b\n"
LOOK = call("grep_code", pattern="nothing-like-this")


class Says(list):  # type: ignore[type-arg]
    """What the model says. A function is called at that moment, while the model writes, and gives the words."""

    def pop(self, at: Any = 0) -> Any:
        said = super().pop(at)
        return said() if callable(said) else said


def meanwhile(does: Callable[[], Any], then: str) -> Callable[[], str]:
    return lambda: (does(), then)[1]


def told(request: Any) -> str:
    return "\n".join(str(m.get("content") or "") for m in request["messages"])


def test_a_loaded_file_that_is_saved_during_the_run(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = Says([LOOK, meanwhile(lambda: (ws / "calc.py").write_text(NOW), LOOK), LOOK, "Done."])
    assert ask(ws, texts, "@calc.py", "What does add take?")[0] == 0
    heard = [told(q).count("[file_changed calc.py") for q in texts.asked]
    assert heard == [0, 0, 1, 1] and "carry=0" in told(texts.asked[2]) and "not by you" in told(texts.asked[2])
    assert "Changed while the agent works, and not by it. It knows: calc.py." in capsys.readouterr().err


def test_a_file_that_it_has_only_read(ws: Path, texts: Texts) -> None:  # noqa: F811
    read = call("read_file", path="calc.py")
    texts.says = Says([read, meanwhile(lambda: (ws / "calc.py").write_text(NOW), LOOK), "Done."])
    ask(ws, texts, "What does add take?")
    assert [told(q).count("[file_changed calc.py") for q in texts.asked] == [0, 0, 1]


def test_what_the_agent_does_itself_is_no_news(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = Says([REPAIR, call("run_command", command="echo '# more' >> calc.py"), call("write_file", path="calc.py", content=NOW), LOOK, "Done."])
    ask(ws, texts, "@calc.py", "Repair add")
    assert not any("not by you" in told(q) for q in texts.asked) and (ws / "calc.py").read_text() == NOW


def test_only_the_time_is_new(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = Says([meanwhile((ws / "calc.py").touch, LOOK), meanwhile(lambda: (ws / "calc.py").write_text(CODE), LOOK), "Done."])
    ask(ws, texts, "@calc.py", "What does add take?")
    assert len(texts.asked) == 3 and "not by you" not in told(texts.asked[-1])


def test_a_file_that_is_deleted_and_one_that_comes_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = Says([meanwhile((ws / "calc.py").unlink, LOOK), LOOK, meanwhile(lambda: (ws / "calc.py").write_text(NOW), LOOK), LOOK, "Done."])
    ask(ws, texts, "@calc.py", "What does add take?")
    assert [told(q).count("[file_deleted calc.py") for q in texts.asked] == [0, 1, 1, 1, 1]
    assert [told(q).count("[file_changed calc.py") for q in texts.asked] == [0, 0, 0, 1, 1]


def test_the_persons_text_is_not_written_over(ws: Path, texts: Texts) -> None:  # noqa: F811
    """The agent had the file, the person saved it: an edit of a line that still stands goes into the new text, and the whole file is not written."""
    texts.says = Says([call("read_file", path="calc.py"), meanwhile(lambda: (ws / "calc.py").write_text(NOW), call("write_file", path="calc.py", content="x = 1\n")), REPAIR, "Done."])
    ask(ws, texts, "Repair add")
    assert (ws / "calc.py").read_text() == NOW.replace("a - b", "a + b")


def test_a_file_that_is_hidden_in_the_same_moment_is_not_named(ws: Path, texts: Texts) -> None:  # noqa: F811
    def hide() -> None:
        (ws / ".kvstudio").mkdir()
        (ws / ".kvstudio" / "guardrails.json").write_text(json.dumps({"rules": [{"pattern": "calc.py", "mode": "deny"}]}))
        (ws / "calc.py").write_text(NOW)

    texts.says = Says([meanwhile(hide, LOOK), "Done."])
    ask(ws, texts, "@calc.py", "What does add take?")
    assert "carry" not in json.dumps(texts.asked) and "[file_changed" not in told(texts.asked[-1])
