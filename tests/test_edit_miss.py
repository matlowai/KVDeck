"""What a model is told when the old_text of an edit does not fit: the true lines, or that the change is there already,
and nothing when in doubt. Nothing is changed, and only what the model may read is quoted.

The misses are of the kinds that models made on real repairs, shortened. CPU only, with a pretended model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.edit_miss import edit_miss
from kvlink.studio.kernel import StudioKernel

from test_cuts import SECRET, cut, k, no_graphics_card, on_disk  # noqa: F401
from test_os_cuts import start, tool, ws  # noqa: F401

HEAD = '"""The pages of a manual."""\nimport re\n\nfrom manual.parse import Reader, ParseError\nfrom manual.util import logging\n\n'
BODY = "".join(f"def page_{i}(reader):\n    return reader.page({i})\n\n\n" for i in range(20))
SEND = ("class Sender:\n    def send(self, items, settings):\n        return self.client.create(\n            items=items,\n"
        "            reasoning=settings.reasoning,\n        )\n\n    @overload\n    def emit(\n        event: Loaded,\n    ) -> None: ...\n")
CODE = HEAD + BODY + SEND


def says(old: str, new: str = "something = 'quite new'\n", text: str = CODE) -> str:
    return edit_miss(text, "m.py", old, new) or ""


def offered(message: str) -> str:
    assert "Did you mean this?" in message, message
    return message.split("<<<<<<<\n")[1].split("\n>>>>>>>")[0]


@pytest.mark.parametrize("old, true, told", [
    ("import re\n\nfrom manual.parse import Reader\nfrom manual.util import logging\n",
     "import re\n\nfrom manual.parse import Reader, ParseError\nfrom manual.util import logging", "file `from manual.parse import Reader, ParseError`"),
    ('"""The pages of a manual."""\n\nimport re\n\nfrom manual.parse import Reader, ParseError\n',
     '"""The pages of a manual."""\nimport re\n\nfrom manual.parse import Reader, ParseError', "- "),
    ("@overload\ndef emit(\n    event: Loaded,\n) -> None: ...\n",
     "    @overload\n    def emit(\n        event: Loaded,\n    ) -> None: ...", "only the blanks differ"),
    ("        return self.client.create(\n            items=items,\n            settings.reasoning,\n        )\n",
     "        return self.client.create(\n            items=items,\n            reasoning=settings.reasoning,\n        )", "yours `            settings.reasoning,`"),
    ("class Sender:\n    def send(self, items, settings):\n            items=items,\n            reasoning=settings.reasoning,\n        )\n",
     None, "which you left out"),
], ids=["a name left out", "a blank line too many", "indent lost", "a word left out", "a line left out"])
def test_one_near_place_is_shown_with_its_true_lines(old: str, true: str | None, told: str) -> None:
    message = says(old)
    lines = offered(message)
    if true is None:
        assert lines.startswith("class Sender:") and "return self.client.create(" in lines
    else:
        assert lines == true
    assert told in message and CODE.count(lines) == 1
    assert message.startswith("edit_file changed nothing: old_text is not in m.py.\nNearest place, lines ")
    assert "call edit_file again with these lines as old_text" in message and "read_file line" in message


def test_the_change_that_is_there_already() -> None:
    old = "def page_3(reader):\n    return reader.page(3)\n"
    new = "def page_3(reader):\n    reader.check()\n    return reader.page(3)\n"
    after = CODE.replace(old, new)
    said = says(old, new, after)
    assert said.startswith("edit_file changed nothing: this text is already in m.py, at lines ") and said.endswith("Do not send it again.")
    # one line, at the one place that old_text speaks of
    line = "from manual.parse import Reader, ParseError"
    assert "already" in says("from manual.parse import Reader, ParsError\n", line + "\n")
    # a short line stands somewhere by chance
    assert "already" not in says("    return reader.page(30)\n", "    return reader.page(3)\n")
    # to take a line away is not done just because the other lines are there
    there = CODE.replace(old, "def page_3(reader):\n    return reader.page(3)\n    reader.close_the_page()\n")
    assert "already" not in says("def page_3(reader):\n    return reader.page(3)\n    reader.close_the_pages()\n", old, there)
    # nor one that changes a line and takes one away, when the line to take away still stands below
    old2 = "def page_3(reader):\n    return reader.pages(3)\n    reader.close_the_page()\n"
    assert "already" not in says(old2, "def page_3(reader):\n    return reader.page(3)\n", there)


def test_several_places_are_named_by_their_lines() -> None:
    text = "a = 1\nvalue = compute()\nb = 2\nvalue = compute()\n"
    assert says("value = compute()\n", text=text) == (
        "old_text matched 2 times in m.py, at lines 2, 4. Nothing changed. Send it again with more lines around the one you mean, so that it stands once.")


@pytest.mark.parametrize("old", [
    "def render_all_the_pages(book):\n    for leaf in book.leaves:\n        leaf.draw()\n",  # quoted from memory
    "def page_x(reader):\n    return reader.page(x)\n",  # twenty places are as near
    "    return reader.pag(7)\n",  # one short line with look-alikes
    "x = 2\n",
    "\n\n",
], ids=["from memory", "many look-alikes", "one line of many", "too short", "blank"])
def test_in_doubt_nothing_is_said(old: str) -> None:
    assert edit_miss(CODE, "m.py", old, "something = 'quite new'\n") is None


def test_two_places_that_are_about_as_near_are_not_chosen_between() -> None:
    text = "".join(f"def {name}():\n    pages = load_the_pages()\n    shown = parse_each(pages)\n    return {last}\n\n" for name, last in (("first", "shown"), ("second", "pages")))
    assert edit_miss(text, "m.py", "    pages = load_the_pages()\n    shown = parse_each(pages)\n    return both\n", "x = 1\n") is None
    assert offered(says("def first():\n    pages = load_the_pages()\n    shown = parse_each(pages)\n    return both\n", text=text)).startswith("def first():")


def test_lines_that_could_not_be_taken_away_are_not_called_done() -> None:
    old = "def page_3(reader):\n    return reader.page(3)\n    reader.close_the_book_now()\n    reader.forget_everything_here()\n"
    assert edit_miss(CODE, "m.py", old, "def page_3(reader):\n    return reader.page(3)\n") is None


def test_long_lines_are_not_quoted_but_named() -> None:
    text = CODE + "".join(f"words_{i} = '{'long ' * 60}{i}'\n" for i in range(12))
    old = "".join(f"words_{i} = '{'long ' * 60}{i}'\n" for i in range(12)).replace("words_5 ", "words_V ")
    said = edit_miss(text, "m.py", old, "x = 1\n")
    assert said and len(said) < 400 and "Nearest place: lines " in said and "long long" not in said


def test_twenty_thousand_lines() -> None:
    text = "".join(f"def part_{i}(value):\n    total = value + {i}\n    return total\n\n" for i in range(5000))
    old = "def part_4321(value):\n    total = value - 4321\n    return total\n"
    at = time.perf_counter()
    said = edit_miss(text, "m.py", old, "x = 1\n")
    assert time.perf_counter() - at < 1.0  # about 20 ms where it was written
    assert said is None or offered(said).startswith("def part_4321(")


# --- In the two tools ----------------------------------------------------------------------------------


@pytest.fixture()
def box(k: StudioKernel) -> CodingToolbox:
    on_disk(k, CODE, "code.py")
    k.mount_file("code.py")
    return CodingToolbox(k, mode="kv_os", auto_approve_writes=True)


def test_the_studio_tool_says_it_and_changes_nothing(box: CodingToolbox) -> None:
    path = box.kernel.workspace_root / "code.py"
    res = box.edit_file(path="code.py", old_text="from manual.parse import Reader\nfrom manual.util import logging\n", new_text="import io\n")
    assert not res["ok"] and res["stale_edit"] and res["mutated_paths"] == [] and path.read_text() == CODE
    assert res["raw_text"] == res["error"] and "ParseError" in offered(res["error"])
    # the lines that were shown do fit, and what comes back then has no word of all this
    fits = box.edit_file(path="code.py", old_text=offered(res["error"]), new_text="import io\n")
    assert fits["ok"] and "error" not in fits
    # where nothing is near, the words are those of before
    res = box.edit_file(path="code.py", old_text="nothing like this stands anywhere\n", new_text="x\n")
    assert res["error"].startswith("old_text not found in code.py (current hash=") and "raw_text" not in res
    res = box.edit_file(path="code.py", old_text="    return reader.page(", new_text="x")
    assert res["error"].startswith("old_text matched 20 times in code.py, at lines ") and "stale_edit" not in res


def test_the_chat_tool_says_it(ws: Path, start: Any) -> None:
    (ws / "code.py").write_text(CODE)
    rt = start(ws)
    res = tool(rt, "edit", path="code.py", old_text="from manual.parse import Reader\nfrom manual.util import logging\n", new_text="import io\n")
    assert not res["ok"] and res["error"].startswith("edit changed nothing") and "call edit again" in res["error"] and "read line" in res["error"]
    assert (ws / "code.py").read_text() == CODE
    assert tool(rt, "edit", path="code.py", old_text=offered(res["error"]), new_text="import io\n")["ok"]
    res = tool(rt, "edit", path="code.py", old_text="nothing like this stands anywhere\n", new_text="x\n")
    assert res["error"] == "Exact target string not found in code.py"


# --- Only what the model may read ----------------------------------------------------------------------

PLAIN = [
    "The orchard behind the mill has old apple trees.", "Every autumn the neighbours come with ladders.", "They press the juice in a shed by the water.",
    "A stone wall runs along the northern side.", "Sheep graze there when the grass grows tall.", "In winter the pond freezes over completely.",
    "Children skate on it until the light fades.", "The miller keeps bees near the elder bushes.",
]
TOLD = "\n".join(["# the story", PLAIN[0], PLAIN[1], SECRET, *PLAIN[2:]]) + "\n"
NEARLY = [  # near misses of the lines that were cut out, and of the lines around them
    f"{PLAIN[1]}\n{SECRET}X\n{PLAIN[2]}\n",
    SECRET.replace("very", "vary") + "\n",
    f"{PLAIN[1]}\nPASSWORD = hunter\n{PLAIN[2]}\n",
    "\n".join([PLAIN[0].replace("old", "some"), *PLAIN[1:7]]) + "\n",
]


@pytest.mark.parametrize("old", NEARLY)
def test_what_was_cut_out_is_never_quoted(k: StudioKernel, old: str) -> None:
    on_disk(k, TOLD, "story.md")
    k.mount_file("story.md")
    box = CodingToolbox(k, mode="kv_os", auto_approve_writes=True)
    assert "hunter2" in json.dumps(box.edit_file(path="story.md", old_text=old, new_text="x\n"))  # before the cut it is, so this can fail
    cut(k, SECRET, "story.md")
    res = box.edit_file(path="story.md", old_text=old, new_text="x\n")
    assert not res["ok"] and "hunter2" not in json.dumps(res) and "EXCISED" not in json.dumps(res)
    # away from the cut the lines are shown as ever
    far = box.edit_file(path="story.md", old_text=f"{PLAIN[5]}\n{PLAIN[6].replace('light', 'day')}\n{PLAIN[7]}\n", new_text="x\n")
    assert offered(far["error"]) == "\n".join(PLAIN[5:8])
    # the lines right after the cut are not offered: an edit of them is refused
    beside = box.edit_file(path="story.md", old_text="\n".join([PLAIN[2].replace("juice", "cider"), *PLAIN[3:8]]) + "\n", new_text="x\n")
    assert beside["error"].startswith("old_text not found in story.md")


def test_nor_by_the_chat_tool(ws: Path, start: Any) -> None:
    rt = start(ws)  # door.py has a line cut out
    for old in ("key = 'hunter2-very-lang'", "    key = 'hunter2-very-long'  \n    return x + 1\n"):
        res = tool(rt, "edit", path="door.py", old_text=old, new_text="x = 1")
        assert not res["ok"] and "hunter2" not in str(res) and "EXCISED" not in str(res), res


def test_a_hidden_file_is_not_quoted(k: StudioKernel) -> None:
    on_disk(k, CODE, ".env")
    box = CodingToolbox(k, auto_approve_writes=True)
    res = box.execute("edit_file", {"path": ".env", "old_text": "from manual.parse import Reader\n", "new_text": "x"})
    assert not res["ok"] and "ParseError" not in json.dumps(res)
