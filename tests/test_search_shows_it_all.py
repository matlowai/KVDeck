"""The agent's text search: all matches of a file that is named, lines as they stand there, and a true word about what is left out. Real kernel and tools."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pytest

from kvlink.studio import agent_policy as ap
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_cuts import cut, k as cuts, no_graphics_card  # noqa: F401
from test_hidden_from_models import HIDE, WORD, k as hides  # noqa: F401

BODY = "class Store:\n" + "".join(f"    def get_{i}(self):\n        return self.key_{i}\n" for i in range(70))


@pytest.fixture()
def box(tmp_path: Path) -> Iterator[CodingToolbox]:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "store.py").write_text(BODY)
    for i in range(30):
        (ws / f"use_{i:02}.py").write_text(f"def run():\n\tkey_{i} = 1\n\treturn key_{i}\n")
    k = StudioKernel(workspace_root=ws, state_dir=tmp_path / "state")
    yield CodingToolbox(k)
    k.close()


def find(box: CodingToolbox, pattern: str, **more: object) -> str:
    return str(box.execute("grep_code", {"pattern": pattern, **more})["raw_text"])


@pytest.mark.parametrize("name", ["subdir", "path"])
def test_of_a_named_file_come_all(box: CodingToolbox, name: str) -> None:
    got = find(box, "key_", **{name: "store.py"}).split("\n")
    assert got == [f"store.py:{3 + 2 * i}:        return self.key_{i}" for i in range(70)]


def test_a_named_file_and_a_number(box: CodingToolbox) -> None:
    got = find(box, "key_", subdir="store.py", max_matches=10)
    assert got.count("\n") == 10 and got.endswith("\n[Cut here: 10 of 70 matching lines are shown. All of them: max_matches=70.]")
    assert "Cut here" not in find(box, "key_", subdir="store.py", max_matches=70)


def test_in_many_files_what_is_named_leads_there(box: CodingToolbox) -> None:
    got = find(box, "key_")
    said = got.rpartition("\n")[2]
    assert said.startswith("[Cut here: 40 of 130 matching lines in 31 files are shown") and "store.py 6" in said
    assert "name one file as subdir" in said and "Cut here" not in find(box, "key_", subdir="store.py")
    every = find(box, "key_", max_matches=130)
    assert "Cut here" not in every and every.count("\n") == 129


def test_what_is_shown_can_be_put_into_an_edit(box: CodingToolbox) -> None:
    box.auto_approve_writes = True
    for pattern, name in (("key_3$", "store.py"), ("key_7 =", "use_07.py")):
        line = re.fullmatch(r"[^:]+:\d+:(.*)", find(box, pattern, subdir=name))[1]
        assert line[0] in " \t" and f"\n{line}\n" in (box.workspace_root / name).read_text()
        assert box.execute("edit_file", {"path": name, "old_text": f"{line}\n", "new_text": f"{line}  # seen\n"})["ok"]


def test_a_long_line_with_its_blanks(box: CodingToolbox) -> None:
    (box.workspace_root / "long.py").write_text("    x = '" + "a" * 400 + "needle" + "b" * 100 + "'\n")
    got = find(box, "needle")
    at = int(re.search(r"\[characters (\d+) to", got)[1])
    assert got.split(":", 2)[2].startswith((box.workspace_root / "long.py").read_text()[at - 1:][:60])


def test_a_few_more_are_shown_and_not_only_counted(box: CodingToolbox) -> None:
    got = find(box, "return key_[0-9]$|get_1?[0-9]\\(|get_2[0-9]\\(|get_30", max_matches=40)  # 41 of them
    assert "Cut here" not in got and got.count("\n") == 40


def test_what_is_left_out_stands_in_the_last_line(box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    """There it stays when the room of the server cuts the result once more."""
    monkeypatch.setattr(box.kernel, "said_of_left_out", lambda *a, **k: "[Left out because Git ignores them: 1 file or folder (logs).]")
    said = find(box, "key_").split("\n")
    assert said[-2].startswith("[Left out because Git") and said[-1].startswith("[Cut here: 40 of 130")
    policy = ap.KVOSPolicy(box.kernel, [], room_ctx=1_048_576, output_floor=262_144)
    monkeypatch.setattr(policy, "_output_chars", lambda least: 600)
    policy.record_tool_outcome({"name": "grep_code", "arguments": {"pattern": "key_"}}, box.execute("grep_code", {"pattern": "key_"}), tool_call_id="c1")
    told = policy.session_tail[-1]["content"]
    assert re.search(r"\n\[Cut here: lines \d+ to .* are not shown\. Narrow the pattern to see them\.\]\n\[Cut here: 40 of 130 matching lines", told)


# --- What is hidden is not counted either


@pytest.mark.parametrize("how", sorted(HIDE))
def test_a_hidden_file_is_in_no_number(hides: StudioKernel, how: str) -> None:  # noqa: F811
    for i in range(60):
        (hides.workspace_root / f"p{i:02}.md").write_text("---\nchapter: 1\n---\nThe ash number 1 grows.\n")
    HIDE[how](hides)
    box = CodingToolbox(hides)
    seen = sum(p.read_text().count("The ash number 1 ") for p in hides.workspace_root.rglob("*.md") if p.name != "x.md")
    said = find(box, "The ash number 1 ")
    assert f" of {seen} matching lines in {seen} files" in said and "x.md" not in said
    assert "x.md" not in find(box, "The ash number 1 ", max_matches=seen)


@pytest.mark.parametrize("how", sorted(HIDE))
def test_a_hidden_file_that_is_named_is_as_if_it_were_not_there(hides: StudioKernel, how: str) -> None:  # noqa: F811
    HIDE[how](hides)
    box = CodingToolbox(hides)
    for more in ({}, {"max_matches": 1}):
        there, none = (find(box, "ash number", subdir=f"src/{name}.md", **more) for name in ("x", "y"))
        assert there.replace("src/x.md", "src/y.md") == none and "0 matches" in there and WORD not in there


def test_a_passage_that_is_cut_out_is_in_no_number(cuts: StudioKernel) -> None:  # noqa: F811
    box = CodingToolbox(cuts)
    assert " of 61 matching lines" in find(box, "hunter|river\\.", subdir="a.md", max_matches=1)
    cut(cuts)
    assert " of 60 matching lines" in find(box, "hunter|river\\.", subdir="a.md", max_matches=1)
    assert find(box, "hunter", subdir="a.md") == "(0 matches for 'hunter')"
