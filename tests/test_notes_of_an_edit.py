"""What the model is told of a file that was changed: only what is true of the two texts. Real kernel and tools, no model."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.os_core.behavioral_digest import classify_file_change, compute_file_digest
from kvlink.studio import agent_policy as ap
from kvlink.studio.agent_gateway import WorkspaceCoWTracker
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.edit_notes import LISTED, changed_lines, why_not_read
from kvlink.studio.hippocampal_index import HippocampalIndex
from kvlink.studio.kernel import StudioKernel

from test_cuts import cut, k as cuts, no_graphics_card  # noqa: F401

CODE = '''"""Reads things."""
import os


class Reader:
    def __init__(self, path):
        self.path = path

    def read(self):
        return open(self.path).read()


class Writer:
    def __init__(self, path, mode="w"):
        self.path, self.mode = path, mode

    def write(self, text):
        return open(self.path, self.mode).write(text)


for name in ("a", "b"):
    print(name)
'''


class Agent:
    """The toolbox and what the policy hands to the model of each result."""

    def __init__(self, k: StudioKernel) -> None:
        self.k, self.root = k, Path(k.workspace_root)
        self.box = CodingToolbox(k, auto_approve_writes=True, auto_approve_commands=True)
        self.policy = ap.KVOSPolicy(k, [], room_ctx=1_048_576, output_floor=262_144)

    def __call__(self, tool: str, **args: Any) -> str:
        self.last = self.box.execute(tool, args)
        self.policy.record_tool_outcome({"name": tool, "arguments": args}, self.last, tool_call_id="c1")
        return str(self.policy.session_tail[-1]["content"])

    def edit(self, old: str, new: str, path: str = "io_things.py") -> str:
        return self("edit_file", path=path, old_text=old, new_text=new)

    def sed(self, what: str, path: str = "io_things.py") -> str:
        return self("run_command", command=f"sed -i '{what}' {path}")


@pytest.fixture()
def agent(tmp_path: Path) -> Iterator[Agent]:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "io_things.py").write_text(CODE)
    (ws / "notes.md").write_text("# Notes\n\nOne.\n")
    (ws / "conf.json").write_text('{\n  "a": 1\n}\n')
    (ws / "conf.toml").write_text("[a]\nb = 1\n")
    (ws / "page.py").write_text("{% if x %}\nprint(1)\n{% endif %}\n")
    k = StudioKernel(workspace_root=ws, state_dir=tmp_path / "state")
    yield Agent(k)
    k.close()


GUESSES = ("class=", "silent=", "A3_SIG", "BREAKING", "COSMETIC", "BEHAVIORAL")


@pytest.mark.parametrize("old, new, path, count", [
    ("import os\n", "import os\nimport re\n", "io_things.py", "+1 -0"),
    ("One.", "One and two.", "notes.md", "+1 -1"),
    ('    def __init__(self, path, mode="w"):\n', '    def __init__(self, path, mode="a"):\n', "io_things.py", "+1 -1"),
    ("    print(name)", "    print(name, name)", "io_things.py", "+1 -1"),
])
def test_an_edit_is_told_with_its_size_and_without_a_guess(agent: Agent, old: str, new: str, path: str, count: str) -> None:
    assert agent.edit(old, new, path) == f"[EDIT_FILE OK] Edited {path} ({count} lines)."
    assert agent.last["diff"] in agent.last["raw_text"] and f"+{new.splitlines()[-1]}" in agent.last["raw_text"]  # the page has the change itself


def test_a_new_file_and_one_written_anew(agent: Agent) -> None:
    assert agent("write_file", path="new.py", content="A = 1\n") == "[WRITE_FILE OK] Wrote new.py (new, 1 lines)."
    assert agent.last["classification"] == "CREATED"  # the record of a run shows it as new by that
    assert agent("write_file", path="new.py", content="A = 1\nB = 2\n") == "[WRITE_FILE OK] Wrote new.py (2 lines, before that 1)."


def test_a_file_that_no_longer_parses_is_said_at_once_with_the_line(agent: Agent) -> None:
    said = agent.edit('("a", "b"):\n', '("a", "b"\n')
    assert said.startswith("[EDIT_FILE OK] Edited io_things.py (+1 -1 lines). It no longer parses: line 21: '(' was never closed (read with Python 3.")
    assert " It still does not parse: line 22: " in agent.edit("import os\n", "import os\nimport re\n")
    assert agent.edit('("a", "b"\n', '("a", "b"):\n').endswith(" It parses again.")
    assert "parse" not in agent.edit("print(name)", "print(name, 1)")


@pytest.mark.parametrize("path, old, new, why", [
    ("conf.json", "1\n", "1,\n", "line "), ("conf.toml", "b = 1", "b = ", "at line 2"),
])
def test_also_settings(agent: Agent, path: str, old: str, new: str, why: str) -> None:
    said = agent.edit(old, new, path)
    assert "It no longer parses: " in said and why in said


def test_a_file_that_never_parsed_is_left_alone(agent: Agent) -> None:
    assert "parse" not in agent.edit("print(1)", "print(2)", "page.py")
    assert "parse" not in agent("write_file", path="tsconfig.json", content='{\n  // a remark\n  "a": 1\n}\n')
    assert "It does not parse: line 1: " in agent("write_file", path="new.py", content="def f(:\n")


def test_the_same_text_is_no_edit(agent: Agent) -> None:
    before = (agent.root / "io_things.py").stat().st_mtime_ns
    said = agent.edit("import os\n", "import os\n")
    assert said.startswith("Nothing was changed: old_text and new_text are the same") and not agent.last["ok"] and not agent.last["mutated_paths"]
    assert (agent.root / "io_things.py").stat().st_mtime_ns == before


def test_a_command_names_the_lines_that_it_changed(agent: Agent) -> None:
    agent("read_file", path="io_things.py")
    said = agent.sed("s/self.path = path$/self.path = str(path)/; s/print(name)/print(name, 1)/")
    assert said.endswith("rev 2 · run_command]\nChanged lines: 7, 22.\n")
    assert agent.sed("/^import os$/d").endswith("\nChanged lines: after 1 (1 taken out).\n")


def test_a_command_that_changes_how_a_function_is_called(agent: Agent) -> None:
    agent("read_file", path="io_things.py")
    said = agent.sed('s/path, mode="w"/path, mode/')
    assert said.endswith("]\ndef __init__(self, path, mode)\nChanged lines: 14.\n")  # and not the one of Reader


@pytest.mark.parametrize("what, lines", [("s/print(name)/print(name, 1)/", "22"), ("s/things/all things/", "1"), ("$a # done", "23")])
def test_a_script_or_a_remark_changed_by_a_command_is_told_too(agent: Agent, what: str, lines: str) -> None:
    agent("read_file", path="io_things.py")
    assert agent.sed(what).endswith(f"Changed lines: {lines}.\n")


def test_a_command_that_breaks_and_mends(agent: Agent) -> None:
    agent("read_file", path="io_things.py")
    assert "\nChanged lines: 21. It no longer parses: line 21: '(' was never closed" in agent.sed('s/"b"):$/"b"/')
    assert agent.sed('s/"b"$/"b"):/').endswith("\nChanged lines: 21. It parses again.\n")


def test_there_and_back_in_one_command_is_no_news(agent: Agent) -> None:
    agent("read_file", path="io_things.py")
    assert "file_changed" not in agent("run_command", command="cp io_things.py k; echo 'x = 1' > io_things.py; cat k > io_things.py; rm k")


def test_when_the_old_text_is_not_at_hand_no_line_is_named(agent: Agent, monkeypatch: pytest.MonkeyPatch) -> None:
    agent("read_file", path="io_things.py")
    monkeypatch.setattr(agent.box._texts, "get", lambda name: None)
    assert agent.sed("s/print(name)/print(name, 1)/").endswith("]\nWhat you have of it is from before that.\n")


def test_only_the_order_of_definitions_is_no_change() -> None:
    def kind(was: str, now: str) -> str:
        return classify_file_change(compute_file_digest("a.py", was), compute_file_digest("a.py", now))["classification"]

    f, g = "def f():\n    return 1\n", "def g():\n    return 2\n"
    assert kind(f + g, g + f) == kind("import a\nimport b\n", "import b\nimport a\n") == "COSMETIC_SILENT"
    assert kind(f + "f()\n", f + "f(1)\n") == kind("a()\nb()\n", "b()\na()\n") == "BODY_UNKNOWN"


def test_a_changed_script_is_read_again_by_the_other_agents_too() -> None:
    """Theirs keep the loaded text as long as a change is "cosmetic"."""
    seen, now = WorkspaceCoWTracker(HippocampalIndex()), CODE.replace("print(name)", "print(name, 1)")
    got = seen.process_file_edit("a.py", now, brick_id="a.py", old_source=CODE, reason="test")
    assert got.action == "refresh_single_brick" and "def " not in str(got.declarative_notice)
    assert seen.process_file_edit("a.py", now + "# the end\n", brick_id="a.py", old_source=now, reason="test").action == "skip_cosmetic"


def test_changed_lines_against_the_texts_themselves() -> None:
    import random
    rnd = random.Random(7)
    for _ in range(300):
        was = [rnd.choice("abcdef") for _ in range(rnd.randrange(12))]
        now = [x for x in was if rnd.random() > 0.2]
        for _ in range(rnd.randrange(4)):
            now.insert(rnd.randrange(len(now) + 1), rnd.choice("xyzab"))
        said, new, gone = changed_lines("\n".join(was), "\n".join(now)), set(), 0
        for part in filter(None, said.split(", ")):
            if part.startswith("after"):
                gone += 1
            else:
                a, _, b = part.partition("-")
                new |= set(range(int(a), int(b or a) + 1))
        rest, of = [x for i, x in enumerate(now, 1) if i not in new], iter(was)
        assert all(x in of for x in rest), (was, now, said)  # what is not named stood there before, in this order
        assert bool(said) == ("\n".join(was).splitlines() != "\n".join(now).splitlines())


def test_very_many_places_are_not_listed() -> None:
    was = [f"line {i}" for i in range(400)]
    said = changed_lines("\n".join(was), "\n".join(x + "!" if i % 4 == 0 else x for i, x in enumerate(was)))
    assert said == "at least 100 places from 1 to 397" and len(said) < LISTED


def test_a_file_with_a_passage_cut_out(cuts: StudioKernel) -> None:  # noqa: F811
    box = CodingToolbox(cuts, auto_approve_commands=True)
    cut(cuts)
    read = box.execute("read_file", {"path": "a.md"})["raw_text"]
    line = int(re.search(r"(\d+) \| The ash number 3 ", read)[1])  # as the model counts them, with the mark of the cut
    seen = box.execute("run_command", {"command": "sed -i 's/ash number 3 /oak number 3 /' a.md"})
    assert seen["rescan"]["notices"] == [f"[file_changed a.md rev 2 · run_command]\nChanged lines: {line}.\n"] and "hunter" not in str(seen)


def test_a_mark_at_the_beginning_is_no_mistake() -> None:
    assert why_not_read("a.py", "\ufeffx = 1\n") == why_not_read("a.json", '\ufeff{"a": 1}') == why_not_read("a.txt", "def (") == ""


@pytest.mark.parametrize("now", [lambda i, x: [x + "  # n"] if i % 3 == 0 else [x], lambda i, x: [x] if i % 3 else []], ids=["changed", "gone"])
def test_a_large_file_changed_all_over_is_not_paired_line_by_line(now, monkeypatch: pytest.MonkeyPatch) -> None:
    """As after a formatter. To pair 20,000 lines of which every third is another one took 15 seconds, for a list that is too long to be shown."""
    was = [f"value_{i} = call({i})" for i in range(20_000)]

    def never(*_: object) -> None:
        raise AssertionError("pairs them")

    monkeypatch.setattr("kvlink.studio.edit_notes.difflib.SequenceMatcher", never)
    assert changed_lines("\n".join(was), "\n".join(y for i, x in enumerate(was) for y in now(i, x))).startswith("at least 6667 places from 1 to ")


def test_as_many_places_as_fit_are_still_listed() -> None:
    was = [f"value_{i} = {i}" for i in range(400)]
    assert changed_lines("\n".join(was), "\n".join("x" if i in (3, 90, 91, 300) else x for i, x in enumerate(was))) == "4, 91-92, 301"
