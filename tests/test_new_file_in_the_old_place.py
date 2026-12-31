"""`kvdeck chat`: the person moves a file into a hidden folder and writes a new one under the old name. The new one is a file like any other;
what was said about the old one stays out. CPU only, a pretended server."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.studio.old_answers import WITHHELD
from test_os_brick_fronts import chat, serve  # noqa: F401

OLD = "# Two\n\n" + "".join(f"Line {i} says WALNUT.\n" for i in range(12))
NEW = "# New\n\n" + "".join(f"Line {i} says QUINCE.\n" for i in range(9))
READ = [("read", {"path": "two.md"})]
CAT = [("bash", {"command": "cat two.md"})]


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    ws = tmp_path / "ws"
    for d in (".kvstudio", "private"):
        (ws / d).mkdir(parents=True)
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "rules": [{"pattern": "private/**", "mode": "deny"}]}))
    (ws / "two.md").write_text(OLD)
    return ws


@pytest.fixture()
def ask(ws: Path, serve: Any) -> Callable[..., list[str]]:  # noqa: F811
    """One question, each time in a new `kvdeck chat -c`. Back come its requests."""
    engine, url = serve()

    def one(*script: Any, loads: tuple[str, ...] = ()) -> list[str]:
        n = len(engine.chats)
        engine.script = [list(s) for s in script] + [None]
        chat(ws, url, *(["-c"] if n else []), "-p", *loads, "And?")
        return [json.dumps(b["messages"]) for b in engine.chats[n:]]

    return one


def moved(ws: Path, ask: Callable[..., list[str]]) -> None:
    ask(READ)
    time.sleep(0.06)  # the time of birth of a file is only as fine as the clock of the kernel
    os.rename(ws / "two.md", ws / "private/two_old.md")
    said = ask()[-1]
    assert WITHHELD in said and "WALNUT" not in said


@pytest.mark.parametrize("read", [READ, CAT], ids=["read", "cat"])
def test_the_new_file_can_be_read_in_each_question(ws: Path, ask: Callable[..., list[str]], read: list) -> None:
    """Each such question ended with "Nothing was sent: of the files whose text is in this request, 1 was hidden from models meanwhile"."""
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    for _ in range(3):
        said = ask(read)
        assert len(said) == 2 and "QUINCE" in said[-1] and "WALNUT" not in "".join(said)
        assert said[-1].count(WITHHELD) == 1  # the answer on the old text, and none of those on the new one


def test_a_file_that_is_back_brings_its_answers_back(ws: Path, ask: Callable[..., list[str]]) -> None:
    moved(ws, ask)
    os.rename(ws / "private/two_old.md", ws / "two.md")
    assert WITHHELD not in ask()[-1]


def test_the_same_text_written_anew_brings_them_back_too(ws: Path, ask: Callable[..., list[str]]) -> None:
    moved(ws, ask)
    (ws / "two.md").write_text(OLD)
    assert WITHHELD not in ask()[-1]


def test_the_new_one_is_hidden_too(ws: Path, ask: Callable[..., list[str]]) -> None:
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    ask(READ)
    time.sleep(0.06)
    os.rename(ws / "two.md", ws / "private/two_new.md")
    said = ask()[-1]
    assert said.count(WITHHELD) == 2 and "QUINCE" not in said and "WALNUT" not in said


# What stayed out before all this has to stay out: the person takes passwords out of a file, puts the old one away and writes a clean one.


@pytest.mark.parametrize("then", ["deleted there", "moved on in there", "a copy there, and the first deleted"])
def test_the_answer_on_the_hidden_text_stays_out_whatever_becomes_of_the_file(ws: Path, ask: Callable[..., list[str]], then: str) -> None:
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    assert ask()[-1].count(WITHHELD) == 1
    old = ws / "private/two_old.md"
    if then.startswith("a copy"):
        shutil.copy(old, ws / "private/copy.md")
    if then.startswith("moved"):
        os.rename(old, ws / "private/archive.md")
    else:
        old.unlink()
    assert ask()[-1].count(WITHHELD) == 1


def test_a_third_file_there_does_not_open_the_answer_on_the_second(ws: Path, ask: Callable[..., list[str]]) -> None:
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    ask(READ)
    time.sleep(0.06)
    os.rename(ws / "two.md", ws / "private/two_new.md")
    assert ask()[-1].count(WITHHELD) >= 2
    (ws / "two.md").write_text("# Three\n\n" + "Another one altogether.\n" * 9)
    assert ask()[-1].count(WITHHELD) >= 2


def test_hidden_in_two_steps(ws: Path, ask: Callable[..., list[str]]) -> None:
    ask(READ)
    time.sleep(0.06)
    (ws / "lib").mkdir()
    os.rename(ws / "two.md", ws / "lib/seen.md")
    assert WITHHELD not in ask([("read", {"path": "lib/seen.md"})])[-1]
    time.sleep(0.06)
    os.rename(ws / "lib/seen.md", ws / "private/x.md")
    out = ask()[-1].count(WITHHELD)
    assert out >= 2
    (ws / "two.md").write_text(NEW)
    assert ask()[-1].count(WITHHELD) >= out


def test_an_answer_on_both_stays_out(ws: Path, ask: Callable[..., list[str]]) -> None:
    """The old text is back for one question, then the new one again: the answer from between has read the old text too."""
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    ask(READ)
    (ws / "two.md").write_text(OLD)
    time.sleep(0.06)
    assert WITHHELD not in ask(READ)[0]
    (ws / "two.md").write_text(NEW)
    time.sleep(0.06)
    assert ask()[-1].count(WITHHELD) >= 2


def test_the_person_loads_the_new_one(ws: Path, ask: Callable[..., list[str]]) -> None:
    moved(ws, ask)
    (ws / "two.md").write_text(NEW)
    for _ in range(2):
        assert ask(loads=("@two.md",))
    assert ask()[-1].count(WITHHELD) == 1  # the answers with the new one loaded go along
