"""What `/forget` took out stays out when a kept conversation is opened in a new `kvdeck chat`. A pretended server that stores files."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.cli import main
from kvlink.talk_place import FORGOTTEN, TalkPlace

from test_os_brick_fronts import serve  # noqa: F401

SECRET = "The code is BIRCH."
BEGIN = "/mount a.txt\n/mount s.txt\nWhich river?\nAnd what else?\n"


@pytest.fixture(autouse=True)
def older(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")  # this is about the older window; the newer one opens the page's conversations


@pytest.fixture()
def talk(tmp_path: Path, serve: Any) -> Any:  # noqa: F811
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("The river is long.\n")
    (ws / "s.txt").write_text(f"{SECRET}\n")
    engine, url = serve()

    def chat(typed: str, *more: str) -> tuple[str, str]:
        """What the window showed, and all that this start of KVDeck sent."""
        out, n = io.StringIO(), len(engine.requests)
        main(["--workspace", str(ws), "--backend", url, "--no-tui", "--adapter", "helios", "--tier", "kv_native", *more], stdin=io.StringIO(f"{typed}/quit\n"), stdout=out)
        return out.getvalue(), json.dumps(engine.requests[n:])

    return ws, chat


def questions(ws: Path) -> list[str]:
    rows = [json.loads(line) for line in (TalkPlace(ws).folder / "session.jsonl").read_text().splitlines()]
    return [r["node_id"] for r in rows if r.get("user_text")]


@pytest.mark.parametrize("more", [[], ["-c"]])
@pytest.mark.parametrize("how", ["/switch", "/fork"])
def test_a_kept_conversation_does_not_bring_it_back(talk: Any, how: str, more: list[str]) -> None:
    ws, chat = talk
    chat(f"{BEGIN}/forget s.txt\n")
    for node in questions(ws):
        shown, sent = chat(f"{how} {node}\n/bus\nAnd now?\n", *more)
        assert SECRET not in sent and "s.txt  " not in shown
        if how == "/switch":
            assert "a.txt  " in shown  # the others come as before


def test_nor_does_one_that_was_not_open(talk: Any) -> None:
    ws, chat = talk
    chat(BEGIN)
    first = questions(ws)[-1]
    chat("/mount s.txt\n/forget s.txt\n")
    assert SECRET not in chat(f"/switch {first}\nAnd now?\n")[1]


def test_forgetting_is_no_ban(talk: Any) -> None:
    """Loaded again by its name it is there, and the conversation that goes on from there keeps it."""
    ws, chat = talk
    chat(f"{BEGIN}/forget s.txt\n/mount s.txt\nIs it there?\n")
    before, after = questions(ws)[0], questions(ws)[-1]
    assert SECRET in chat(f"/switch {after}\nAnd now?\n")[1]
    assert SECRET not in chat(f"/switch {before}\nAnd now?\n")[1]


def test_one_that_is_hidden_meanwhile_stays_out_too(talk: Any) -> None:
    ws, chat = talk
    chat(BEGIN)
    (ws / ".kvstudio").mkdir(exist_ok=True)
    (ws / ".kvstudio" / "guardrails.json").write_text('{"version": 1, "default_file_mode": "rw", "locked_paths": ["s.txt"]}')
    for typed, more in ((f"/switch {questions(ws)[-1]}\n", []), ("", ["-c"])):
        shown, sent = chat(f"{typed}/bus\nAnd now?\n", *more)
        assert SECRET not in sent and "s.txt  " not in shown


def test_a_line_that_broke_off_does_no_harm(talk: Any) -> None:
    ws, chat = talk
    chat(f"{BEGIN}/forget s.txt\n")
    file = TalkPlace(ws).folder / FORGOTTEN
    file.write_bytes(b'{"name": "x\n[1]\n' + file.read_bytes() + b'{"na')
    assert set(TalkPlace(ws).forgotten()) == {"s.txt"} and SECRET not in chat(f"/switch {questions(ws)[-1]}\nAnd now?\n")[1]


def test_it_is_said_if_it_cannot_be_written_down(talk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, chat = talk
    monkeypatch.setattr(TalkPlace, "forget_files", lambda *_: "No space left on device")
    assert "could not be written down (No space left on device)" in chat(f"{BEGIN}/forget s.txt\n")[0]


class Typed(io.StringIO):
    """Between two lines the person renames the file with another program."""

    def __init__(self, text: str, ws: Path) -> None:
        super().__init__(text)
        self._ws = ws

    def readline(self, *a: Any) -> str:
        line = super().readline(*a)
        if line == "RENAME\n":
            (self._ws / "s.txt").rename(self._ws / "t.txt")
            line = super().readline(*a)
        return line

    __next__ = readline


def test_it_was_renamed_before_it_was_forgotten(talk: Any, serve: Any) -> None:  # noqa: F811
    ws, chat = talk
    url = serve()[1]
    main(["--workspace", str(ws), "--backend", url, "--no-tui", "--adapter", "helios", "--tier", "kv_native"],
         stdin=Typed(f"{BEGIN}RENAME\nWhat now?\n/forget t.txt\n/quit\n", ws), stdout=io.StringIO())
    assert set(TalkPlace(ws).forgotten()) == {"s.txt", "t.txt"}
    (ws / "t.txt").rename(ws / "s.txt")  # under its old name, as the older list has it
    assert SECRET not in chat(f"/switch {questions(ws)[0]}\nAnd now?\n")[1]
