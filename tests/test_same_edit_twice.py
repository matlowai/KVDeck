"""An agent that sends the same edit twice: it is made once, and the agent hears that it stands. CPU only."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvlink.edits_made import EditsMade, not_to_make, one_version
from kvlink.os_core.agent_loop import AgentLoop, parse_tool_calls
from kvlink.os_core.cli import format_compact_diff_summary
from kvlink.os_core.extensions import GateDecision
from kvlink.os_core.tools import WorkspaceKVTools
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_tools import CodingToolbox

from test_cuts import SECRET, cut, k, no_graphics_card, on_disk, studio  # noqa: F401

TEXT = "import os\n\n\ndef f(x):\n    return x + 1\n"
ANCHOR = ("import os\n", "import os\nimport re\n")  # the new text holds the old one


class Terminal:
    """`kvdeck chat`, `kvdeckd`."""

    def __init__(self, root: Path) -> None:
        self.file, self.sent, self.veto = root / "code.py", [], False
        self.file.write_text(TEXT)
        gate = lambda *a: GateDecision(allowed=False, reasons=["no"]) if self.veto else None  # noqa: E731
        self.tools = WorkspaceKVTools(root, on_mount_file=lambda *a: {}, on_patch_file=lambda p, t: self.sent.append(t) or {}, on_before_edit=gate)

    def edit(self, old: str, new: str) -> dict:
        try:
            return self.tools.edit("code.py", old, new)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}


class Studio:
    """A coding run in KVDeck Studio."""

    def __init__(self, kernel) -> None:
        self.kernel, self.file = kernel, kernel.workspace_root / "code.py"
        on_disk(kernel, TEXT, "code.py")
        kernel.mount_file("code.py")
        self.box = CodingToolbox(kernel, mode="kv_os", auto_approve_writes=True)

    def edit(self, old: str, new: str) -> dict:
        return self.box.edit_file(path="code.py", old_text=old, new_text=new)


@pytest.fixture(params=["terminal", "studio"])
def agent(request, tmp_path: Path):
    if request.param == "terminal":
        (tmp_path / "ws").mkdir()
        return Terminal(tmp_path / "ws")
    return Studio(request.getfixturevalue("k"))


@pytest.mark.parametrize("old, new", [("x + 1", "x + 2"), ANCHOR, ("def f(x):\n    return x + 1\n", "")])
def test_twice_is_once(agent, old: str, new: str) -> None:
    assert agent.edit(old, new)["ok"]
    after = agent.file.read_text()
    assert after == TEXT.replace(old, new)
    again = agent.edit(old, new)
    assert again["ok"] and agent.file.read_text() == after
    assert "already made" in (again.get("note") or again["summary"])


def test_a_whole_set_twice(agent) -> None:
    edits = [ANCHOR, ("x + 1", "x + 2"), ("def f(x):", "def f(x, y=0):")]
    assert all(agent.edit(*e)["ok"] for e in edits + edits)
    assert agent.file.read_text() == "import os\nimport re\n\n\ndef f(x, y=0):\n    return x + 2\n"


def test_taken_back_by_hand_it_can_be_made_again(agent) -> None:
    agent.edit(*ANCHOR)
    agent.file.write_text(TEXT)
    assert agent.edit(*ANCHOR)["ok"] and agent.file.read_text() == TEXT.replace(*ANCHOR)


def test_an_edit_that_was_never_made_is_still_refused(agent) -> None:
    assert not agent.edit("x + 9", "x + 1")["ok"]  # its new text stands there, but not from the agent
    assert agent.file.read_text() == TEXT


def test_the_same_place_once_more_on_purpose(agent) -> None:
    agent.edit(*ANCHOR)
    assert agent.edit("import os\nimport re\n", "import os\nimport re\nimport re\n")["ok"]  # more lines around it
    assert agent.file.read_text().count("import re") == 2


def test_the_old_line_is_there_at_another_place_too(agent) -> None:
    agent.edit("x + 1", "x + 2")
    agent.file.write_text(agent.file.read_text() + "\n\ndef g(x):\n    return x + 1\n")
    assert agent.edit("x + 1", "x + 2")["ok"]
    assert agent.file.read_text().count("x + 2") == 2  # another place: made, not taken for the first one


def test_a_vetoed_edit_was_not_made(tmp_path: Path) -> None:
    t = Terminal(tmp_path)
    t.veto = True
    assert not t.edit("x + 1", "x + 2").get("ok")
    t.veto = False
    assert t.edit("x + 1", "x + 2")["replaced"] == 1 and t.file.read_text() == TEXT.replace("x + 1", "x + 2")
    n = len(t.sent)
    t.edit("x + 1", "x + 2")
    assert len(t.sent) == n  # nothing is compiled again


def test_beside_a_cut(k) -> None:  # noqa: F811
    s = Studio(k)
    far = "".join(f"def plain_{i}(z):\n    return z - {i}\n\n\n" for i in range(40))
    on_disk(k, f"{SECRET}\n\n\n{far}", "code.py")
    k.mount_file("code.py")
    cut(k, SECRET, "code.py")
    new = "    return z - 30\n    # seen\n"
    for _ in range(2):
        res = s.edit("    return z - 30\n", new)
        assert res["ok"] and SECRET not in str(res)
    assert s.file.read_text().count("# seen") == 1 and SECRET in s.file.read_text()


def test_line_ends_of_windows(tmp_path: Path) -> None:
    t = Terminal(tmp_path)
    t.file.write_bytes(b"one\r\ntwo\r\n")
    assert t.edit("one\r\n", "one\r\nmore\r\n")["ok"] and t.edit("one\n", "one\nmore\n")["ok"]
    assert t.file.read_bytes() == b"one\r\nmore\r\ntwo\r\n"


def made(edits: list[tuple[str, str, str]], files: dict[str, str]) -> dict[str, str]:
    """The files after the edits that `one_version` leaves."""
    out, now = one_version(edits, files.get), dict(files)
    for i, (path, old, new) in enumerate(edits):
        if i not in out:
            assert now[path].count(old) == 1
            now[path] = now[path].replace(old, new, 1)
    return now


A = {"a.py": "one\ntwo\nthree\n", "b.py": "four\n"}
DRAFT_SET = [("a.py", "one", "1"), ("b.py", "four", "4")]
LATER_SET = [("a.py", "one", "uno"), ("b.py", "four", "cuatro"), ("a.py", "two", "dos")]


@pytest.mark.parametrize("edits, want", [
    (DRAFT_SET + DRAFT_SET, {"a.py": "1\ntwo\nthree\n", "b.py": "4\n"}),
    (DRAFT_SET + LATER_SET, {"a.py": "uno\ndos\nthree\n", "b.py": "cuatro\n"}),
    (DRAFT_SET + LATER_SET + LATER_SET, {"a.py": "uno\ndos\nthree\n", "b.py": "cuatro\n"}),
    (LATER_SET + DRAFT_SET, {"a.py": "1\ndos\nthree\n", "b.py": "4\n"}),  # from "two" on every place is there: its one version, and the later one of the others
    ([LATER_SET[2], *LATER_SET[:2], *DRAFT_SET], A),  # "two" stands only in the first set: the second is not complete
    (DRAFT_SET + [("a.py", "one", "uno"), ("b.py", "five", "5")], A),
    (DRAFT_SET, {"a.py": "1\ntwo\nthree\n", "b.py": "4\n"}),
    ([("a.py", "one", "one\nand"), ("a.py", "one", "one\nbut")], {"a.py": "one\nbut\nand\ntwo\nthree\n", "b.py": "four\n"}),  # both fit
])
def test_which_version_counts(edits, want) -> None:
    assert made(edits, A) == want


def test_copies_alone_leave_the_rest_as_it_was() -> None:
    out = one_version([("a.py", "gone", "x"), ("a.py", "one", "1"), ("a.py", "gone", "x")], A.get)
    assert list(out) == [2] and out[2][0]  # the edit that does not fit says so itself, the other one is made


def test_a_command_between_them_parts_the_sets() -> None:
    assert not_to_make([("a.py", "one", "1"), None, ("a.py", "one", "2")], A.get) == {}
    assert list(not_to_make([None, ("a.py", "one", "1"), ("a.py", "one", "2")], A.get)) == [1]


def answer(edits: list[tuple[str, str]], tool: str) -> str:
    return "\n".join("<tool_call>" + json.dumps({"name": tool, "arguments": {"path": "code.py", "old_text": o, "new_text": n}}) + "</tool_call>" for o, n in edits)


REVISED = [ANCHOR, ("x + 1", "x + 2"), ("import os\n", "import re\nimport os\n"), ("x + 1", "x + 3")]
AFTER = "import re\nimport os\n\n\ndef f(x):\n    return x + 3\n"


def test_a_coding_run_takes_the_later_set(k) -> None:  # noqa: F811
    on_disk(k, TEXT, "code.py")
    said = iter([answer(REVISED, "edit_file"), "Finished"])

    def stream(**kwargs):
        yield {"type": "content", "delta": next(said)}
        yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}

    k.adapter.stream_completion = stream
    shown = [d for e, d in CodingAgentRunner(k, auto_approve_writes=True).run("Change it") if e == "tool_result"]
    assert (k.workspace_root / "code.py").read_text() == AFTER
    assert [d["ok"] for d in shown] == [True] * 4 and ["later version" in d["summary"] for d in shown] == [True, True, False, False]


@pytest.mark.parametrize("edits, after, left", [(REVISED, AFTER, 2), ([ANCHOR, ("x + 1", "x + 2"), ("x + 1", "x + 3")], TEXT, 3)])
def test_the_terminal_takes_the_later_set_or_none(tmp_path: Path, edits, after: str, left: int) -> None:
    t = Terminal(tmp_path)
    loop = AgentLoop(SimpleNamespace(tools=t.tools))
    calls = parse_tool_calls(answer(edits, "edit"))
    out = loop._edits_not_to_make(calls)
    for i, c in enumerate(calls):
        if i not in out:
            assert t.edit(c["arguments"]["old_text"], c["arguments"]["new_text"])["ok"]
    assert t.file.read_text() == after and len(out) == left
    line = format_compact_diff_summary("edit", calls[0]["arguments"], out[0])
    assert ("later version was taken" if after == AFTER else "Nothing was changed") in line


def test_hidden_files_stay_unknown(tmp_path: Path) -> None:
    t = Terminal(tmp_path)
    (tmp_path / ".env").write_text("KEY=1\n")
    call = lambda new: ("edit", {"path": ".env", "old_text": "KEY=1", "new_text": new})  # noqa: E731
    assert t.tools.edits_not_to_make([call("a"), call("b")]) == {}


def test_files_are_kept_apart() -> None:
    made = EditsMade()
    made.add("a.py", "x", "y")
    assert made.stands("a.py", "y", "x", "y") and not made.stands("b.py", "y", "x", "y") and not made.stands("a.py", "y", "x", "z")
