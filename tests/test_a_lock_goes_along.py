"""A hidden file that gets another name stays hidden in `kvdeck chat` and for Pi, by the notes of the studio (`hidden_marks`), and
the person reads it once. A different file under a name that the hidden one had for a while is not hidden."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.hidden_marks import born
from kvlink.studio.kernel import StudioKernel
from test_cuts import Model, no_graphics_card  # noqa: F401
from test_os_brick_fronts import Engine
from test_os_cuts import home  # noqa: F401

TEXT = "def zebra_word(): return 1\n" + "# a line of the plan\n" * 30


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".kvstudio").mkdir(parents=True)
    (root / "beta.py").write_text(TEXT)
    (root / "open.py").write_text("def open_word(): return 1\n")
    if not born(str(root / "beta.py"), os.stat(root / "beta.py")):
        pytest.skip("this file system does not say when a file was made")
    time.sleep(0.1)  # the clock of a file system goes in steps, so what is quite new counts as unsure
    return root


@pytest.fixture
def start(monkeypatch: Any) -> Iterator[Callable[..., Any]]:
    made = []

    def new(folder: Path) -> Any:
        engine, adapter = Engine(), HeliosAdapter(base_url="http://127.0.0.1:9")
        monkeypatch.setattr(adapter, "_post", engine.post)
        rt: Any = KVOSRuntime(folder, adapter, offline=True, enable_time_machine=False)
        rt.engine = engine
        made.append(rt)
        return rt

    yield new
    for rt in made:
        rt.close()


def lock(ws: Path, *names: str, folder: str = "") -> None:
    rules = {"rules": [{"pattern": f"{folder}/**", "mode": "deny"}]} if folder else {}
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "locked_paths": list(names), **rules}))


def reads(rt: Any, name: str) -> bool:
    return bool(rt.agent_loop.dispatch_tool("read", {"path": name})["ok"])


def told(rt: Any) -> list[str]:
    """What the person reads with the next question."""
    lines = []
    with contextlib.suppress(OSError):
        for ev in rt.run_turn("Well?"):
            lines += [ev["text"]] * (ev.get("type") == "card_full")
    return [line for line in [*lines, *rt.room.told()] if "stays hidden" in line]


@pytest.mark.parametrize("by", ["studio", "hand"])
def test_it_stays_hidden_and_the_person_reads_it_once(ws: Path, start: Any, by: str) -> None:
    rt = start(ws)
    if by == "studio":
        k = StudioKernel(ws, adapter=Model())
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["beta.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        k.close()
    else:
        lock(ws, "beta.py")
        assert reads(rt, "open.py")  # a look at the rules
    (ws / "beta.py").rename(ws / "delta.py")
    assert not reads(rt, "delta.py")
    pi = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    pi.handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}]})  # Pi has no place for the line, so it waits
    [line] = told(rt)
    assert line.startswith("delta.py stays hidden from models. It was beta.py. /mount delta.py loads it in this chat.") and line.endswith(
        "KVDeck Studio, Guardrails: Show it goes by the name: models may then see whatever is called delta.py.")
    assert told(rt) == [] and "delta" not in json.dumps(rt.engine.requests) and "zebra" not in json.dumps(rt.engine.requests)
    assert rt.handle_slash_command("/mount delta.py")["ok"] and "zebra" in json.dumps(rt.engine.requests)


@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("who", ["chat", "Pi"])
def test_a_file_is_locked_and_renamed_before_the_next_question(ws: Path, start: Any, who: str, loaded: bool) -> None:
    """The rule is written by hand, and nobody had noted what file it means."""
    rt = start(ws)
    assert reads(rt, "open.py") and (not loaded or reads(rt, "beta.py"))
    told(rt)
    lock(ws, "beta.py")
    (ws / "beta.py").rename(ws / "delta.py")
    (ws / "beta_2.py").write_text(TEXT + "x = 1\n")
    if who == "chat":
        [line] = told(rt)
        assert line.startswith("delta.py stays hidden from models. It was beta.py.")
    else:
        KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9").handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}]})
    assert not reads(rt, "delta.py") and rt._mounted == ["open.py"]
    assert reads(rt, "beta_2.py")  # only much like it


def test_a_new_file_under_the_name_of_a_deleted_one(ws: Path, start: Any) -> None:
    rt = start(ws)
    assert reads(rt, "beta.py")
    lock(ws, "beta.py")
    (ws / "beta.py").unlink()
    for i in range(20):  # one of them may get its number
        (ws / f"new{i}.py").write_text(f"def another{i}(): return 2\n")
    assert told(rt) == [] and all(reads(rt, f"new{i}.py") for i in range(20))


@pytest.mark.parametrize("how", ["mv", "written anew"])
def test_the_name_that_it_had_meanwhile_is_free_again(ws: Path, start: Any, how: str) -> None:
    """The rename is taken back: by `mv`, or by git or Undo, which write a new file with the old text."""
    lock(ws, "beta.py")
    rt = start(ws)
    assert reads(rt, "open.py")
    (ws / "beta.py").rename(ws / "delta.py")
    assert not reads(rt, "delta.py")
    if how == "mv":
        (ws / "delta.py").rename(ws / "beta.py")
    else:
        (ws / "beta.py").write_text(TEXT)
        assert not reads(rt, "delta.py")  # both are there: this one is still the hidden file
        (ws / "delta.py").unlink()
    time.sleep(0.06)
    assert not reads(rt, "beta.py")
    (ws / "delta.py").write_text("def quite_another(): return 5\n")
    assert reads(rt, "delta.py") and not reads(rt, "beta.py") and told(rt) == []
    rules = json.loads((ws / ".kvstudio/guardrails.json").read_text())
    assert rules["locked_paths"] == ["beta.py"] and not rules.get("followed")
    assert reads(start(ws), "delta.py")
    (ws / "beta.py").rename(ws / "gamma.py")
    assert not reads(rt, "gamma.py")


def test_it_goes_on_to_a_third_name(ws: Path, start: Any) -> None:
    lock(ws, "beta.py")
    rt = start(ws)
    assert reads(rt, "open.py")
    for old, new in (("beta.py", "delta.py"), ("delta.py", "gamma.py")):
        (ws / old).rename(ws / new)
        assert not reads(rt, new)
        time.sleep(0.06)
    (ws / "beta.py").write_text("def new_beta(): return 5\n")
    assert not reads(rt, "beta.py") and not reads(rt, "gamma.py")  # the rule names the first, and the second is the hidden file


def test_the_first_name_is_in_no_rule_any_more(ws: Path, start: Any) -> None:
    """The person has kept only the lock that KVDeck added. Then it is the one that hides the file, and a running chat keeps it."""
    lock(ws, "beta.py")
    rt = start(ws)
    assert reads(rt, "open.py")
    (ws / "beta.py").rename(ws / "delta.py")
    assert not reads(rt, "delta.py")
    rules = json.loads((ws / ".kvstudio/guardrails.json").read_text())
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**rules, "locked_paths": ["delta.py"]}))
    rt = start(ws)
    assert not reads(rt, "delta.py")
    time.sleep(0.06)
    (ws / "delta.py").rename(ws / "beta.py")
    assert not reads(rt, "beta.py")


def test_folders(ws: Path, start: Any) -> None:
    for name in ("one", "two", "three"):
        (ws / "plans").mkdir(exist_ok=True)
        (ws / f"plans/{name}.py").write_text(f"def plan_{name}(): return 1\n" + TEXT)
    lock(ws, folder="plans")
    rt = start(ws)
    assert reads(rt, "open.py") and not reads(rt, "plans/one.py")
    time.sleep(0.06)
    (ws / "plans/one.py").rename(ws / "one.py")
    assert reads(rt, "one.py")  # taken out of the hidden folder, which is still there: on purpose
    (ws / "plans").rename(ws / "ideas")
    assert not reads(rt, "ideas/two.py")
    [line] = told(rt)
    assert line.startswith("ideas stays hidden from models. It was plans.") and "/mount" not in line
    (ws / "ideas").rename(ws / "plans")
    assert not reads(rt, "plans/two.py")
    time.sleep(0.06)
    (ws / "ideas").mkdir()
    (ws / "ideas/new.py").write_text("def quite_new(): return 1\n")
    assert reads(rt, "ideas/new.py")


def test_a_folder_is_locked_and_renamed_before_the_next_question(ws: Path, start: Any) -> None:
    (ws / "plans").mkdir()
    (ws / "plans/two.py").write_text("def plan_two(): return 1\n")
    time.sleep(0.1)
    rt = start(ws)
    told(rt)
    lock(ws, folder="plans")
    (ws / "plans").rename(ws / "ideas")
    assert len(told(rt)) == 1 and not reads(rt, "ideas/two.py")
    assert reads(rt, "open.py") and reads(rt, "beta.py")


def test_a_tag_goes_with_the_text(ws: Path, start: Any) -> None:
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "deny_tags": ["diary"]}))
    (ws / "a.md").write_text("---\ndiary: true\n---\nhush\n")
    rt = start(ws)
    assert not reads(rt, "a.md")
    (ws / "a.md").rename(ws / "b.md")
    assert not reads(rt, "b.md")


def test_a_copy_of_the_state_folder_that_cannot_be_written(ws: Path, start: Any, tmp_path: Path) -> None:
    """The rules file is read-only: the name is free here all the same."""
    lock(ws, "beta.py")
    g = GuardrailsEngine(ws, audit_path=tmp_path / "s/a.jsonl", floor_path=tmp_path / "none.json")
    assert g.hides_from_models("beta.py")
    (ws / "beta.py").rename(ws / "delta.py")
    assert g.hides_from_models("delta.py")
    os.chmod(ws / ".kvstudio", 0o500)
    try:
        (ws / "delta.py").rename(ws / "beta.py")
        time.sleep(0.06)
        shutil.copyfile(ws / "open.py", ws / "delta.py")
        assert not g.hides_from_models("delta.py") and g.hides_from_models("beta.py")
    finally:
        os.chmod(ws / ".kvstudio", 0o700)


def test_a_new_file_under_the_first_name_opens_nothing(ws: Path, start: Any) -> None:
    lock(ws, "beta.py")
    rt = start(ws)
    assert reads(rt, "open.py")
    (ws / "beta.py").rename(ws / "delta.py")
    assert not reads(rt, "delta.py")
    time.sleep(0.06)
    (ws / "beta.py").write_text("def new_beta(): return 5\n")
    (ws / "delta.tmp").write_text("def saved_anew(): return 6\n")
    os.replace(ws / "delta.tmp", ws / "delta.py")  # as many editors save
    assert not reads(rt, "beta.py")
    time.sleep(0.06)
    assert not reads(rt, "delta.py") and not reads(start(ws), "delta.py")
