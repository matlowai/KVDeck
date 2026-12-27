"""`kvdeck -p` in a script: standard output gets the answer and nothing else. Pretended servers, no network, no GPU."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import OpenAIFallbackAdapter

from test_terminal_conversation import Texts, texts, ws  # noqa: F401

LOOKS = 'I look it up. <tool_call>{"name": "read", "arguments": {"path": "notes.txt"}}</tool_call>'


def once(ws: Path, url: str, *how: str) -> tuple[int, str]:  # noqa: F811
    out = io.StringIO()
    rc = cli.main([*how, "--workspace", str(ws), "--backend", url, "-p", "Is the river long?"], stdin=io.StringIO(), stdout=out)
    return rc, out.getvalue()


@pytest.mark.parametrize("how", [["--adapter", "openai"], ["chat"], []])
def test_the_answer_alone(ws: Path, texts: Texts, how: list[str], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """`[]`: the kind of server is not named. Before, a server that takes text got a request it does not know: HTTP 404."""
    texts.says = [LOOKS, "\nYes, it is.\n"]
    assert once(ws, texts.url, *how) == (0, "Yes, it is.\n")
    steps = capsys.readouterr().err
    assert steps.index("I look it up.") < steps.index("[tool] read: notes.txt") < steps.index("[done] read notes.txt") and "Yes" not in steps


def test_a_command_prints_to_the_other_side(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ['<tool_call>{"name": "bash", "arguments": {"command": "echo from-the-command"}}</tool_call>', "Done."]
    assert once(ws, texts.url) == (0, "Done.\n") and "from-the-command" in capsys.readouterr().err


class Screen(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_in_front_of_a_person_it_comes_word_by_word(ws: Path) -> None:  # noqa: F811
    out, seen = Screen(), []

    class Slow(OpenAIFallbackAdapter):
        def stream_completion(self, *a: Any, **kw: Any) -> Any:
            for word in ("It ", "is ", "long."):
                yield {"type": "content", "delta": word}
                seen.append(out.getvalue())

    rt = KVOSRuntime(ws, Slow(base_url="http://127.0.0.1:9", default_model="m"), offline=True, enable_time_machine=False, no_session=True)
    try:
        assert cli.run_one_shot(rt, "Is it long?", stdout=out, stderr=io.StringIO()) == 0
    finally:
        rt.close()
    assert seen == ["It ", "It is ", "It is long."] and out.getvalue() == "It is long.\n"


def test_ctrl_c_ends_it_without_a_python_error(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    def stopped(*_: Any, **__: Any) -> Any:
        yield {"type": "round_start", "round": 1}
        raise KeyboardInterrupt

    monkeypatch.setattr(KVOSRuntime, "run_agent_loop", stopped)
    assert once(ws, texts.url) == (130, "") and capsys.readouterr().err.endswith("Stopped.\n")


@pytest.mark.parametrize(("typed", "name"), [("@nope.py what is it", "nope.py"), ("@my notes about.txt", "my notes about.txt")])
def test_a_file_that_is_not_there_is_named_without_the_question(typed: str, name: str) -> None:
    assert cli.parse_positional_prompt_args([typed], lambda _: False)[0] == [name]
