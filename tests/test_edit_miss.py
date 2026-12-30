"""What a model is told when the old_text of an edit does not fit: the true lines, or that the change is there already,
and no place when in doubt. Nothing is changed, and only what the model may read is quoted.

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
def test_in_doubt_no_place_is_named(old: str) -> None:
    assert no_place(says(old))


def no_place(message: str) -> bool:
    return " at line" not in message and "Nearest place" not in message and "<<<<<<<" not in message


def test_two_places_that_are_about_as_near_are_not_chosen_between() -> None:
    text = "".join(f"def {name}():\n    pages = load_the_pages()\n    shown = parse_each(pages)\n    return {last}\n\n" for name, last in (("first", "shown"), ("second", "pages")))
    said = says("    pages = load_the_pages()\n    shown = parse_each(pages)\n    return both\n", text=text)
    assert no_place(said) and "Line 3 of your old_text is the first that is not in the file: `    return both`." in said
    assert offered(says("def first():\n    pages = load_the_pages()\n    shown = parse_each(pages)\n    return both\n", text=text)).startswith("def first():")


def test_lines_that_could_not_be_taken_away_are_not_called_done() -> None:
    old = "def page_3(reader):\n    return reader.page(3)\n    reader.close_the_book_now()\n    reader.forget_everything_here()\n"
    said = says(old, "def page_3(reader):\n    return reader.page(3)\n")
    assert "already" not in said and "Line 3 of your old_text is the first that is not in the file" in said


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


# --- Long old texts, and texts without a sure place -------------------------------------------------------

LONG = HEAD + "class Book:\n" + "".join(f"    def chapter_{i}(self, reader):\n        title = reader.title_of({i})\n        return self.set_in_type(title, page={i})\n\n" for i in range(60))


def part(text: str, first: int, last: int) -> list[str]:
    return text.split("\n")[first - 1 : last]


def test_a_long_old_text_is_shown_only_where_it_differs() -> None:
    true = part(LONG, 48, 115)  # 68 lines
    old = [s.replace("title_of(15)", "heading_of(15)") for s in true]
    assert old != true
    said = says("\n".join(old) + "\n", text=LONG)
    assert "Nearest place, lines 48-115. It differs from your old_text here:" in said
    assert "yours `        title = reader.heading_of(15)` / file `        title = reader.title_of(15)`" in said
    assert "Its other lines stand there as you sent them." in said
    assert len(said.split("<<<<<<<\n")[1].split("\n>>>>>>>")[0].split("\n")) == 3 and len(said) < 900


def test_a_long_old_text_with_lines_left_out_and_put_in() -> None:
    true = part(LONG, 48, 115)
    old = true[:20] + true[24:50] + ["        # a remark that the file does not have"] + true[50:]
    said = says("\n".join(old) + "\n", text=LONG)
    assert "Nearest place, lines 48-115." in said and "which you left out" in said and "a remark that the file does not have` is not there" in said


def test_of_two_copies_neither_is_chosen() -> None:
    body = "".join(f"        value_{i} = self.read_the_next_part()\n" for i in range(50))
    text = "class A:\n    def load(self):\n" + body + "        return 1\n\nclass B:\n    def load(self):\n" + body + "        return 2\n"
    old = "    def load(self):\n" + body.replace("value_7 =", "value_seven =") + "        return 3\n"
    said = says(old, text=text)
    assert no_place(said) and "Line 9 of your old_text is the first that is not in the file" in said
    # short ones about as near: the one with more equal lines of rare words must not be picked over the other
    text = ("def one(arg):\n    from maths.hyperbolic import Hyperbolic\n    if isinstance(arg, Hyperbolic):\n        arg = arg.func(arg.args[0]).rewrite(exp)\n"
            "    low, high = exp(-arg*I), exp(arg*I)\n    return I*(low - high)/(low + high)\n\n"
            "def two(arg):\n    from maths.hyperbolic import Hyperbolic\n    unit = S.ImaginaryUnit\n    if isinstance(arg, Hyperbolic):\n        arg = arg.func(arg.args[0]).rewrite(exp, **kwargs)\n"
            "    low, high = exp(-arg*I), exp(arg*I)\n    return I*(high + low)/(high - low)\n")
    old = ("    from maths.hyperbolic import Hyperbolic\n    unit = S.ImaginaryUnit\n    if isinstance(arg, Hyperbolic):\n        arg = arg.func(arg.args[0]).rewrite(exp)\n"
           "    low, high = exp(-arg*I), exp(arg*I)\n    return I*(low - high)/(low + high)\n")
    said = says(old, text=text)
    assert "Nearest place" not in said, said


def test_the_first_line_that_is_not_there_and_where_the_lines_before_it_stand() -> None:
    old = ("class Sender:\n    def send(self, items, settings):\n        return self.client.create(\n"
           "            stream=True,\n            timeout=settings.timeout,\n            retries=3,\n            tools=[],\n        )\n")
    at = CODE.split("\n").index("class Sender:") + 1
    said = says(old)
    assert no_place(said) is False and "<<<<<<<" not in said
    assert "Line 4 of your old_text is the first that is not in the file: `            stream=True,`." in said
    assert (f"Lines 1-3 of your old_text stand in the file once, at lines {at}-{at + 2}. There line {at + 3} reads `            items=items,`, "
            "where your line 4 is `            stream=True,`.") in said


def test_the_line_that_names_a_function_is_a_place_and_a_common_line_is_none() -> None:
    at = CODE.split("\n").index("    def send(self, items, settings):") + 1
    said = says("    def send(self, items, settings):\n        wholly(other)\n        lines(here)\n        again(and_again)\n")
    assert f"Line 1 of your old_text stands in the file once, at line {at}." in said
    # one line that happens to stand once, among lines that the file does not have
    said = says("            reasoning=settings.reasoning,\n    wholly(other)\n    lines(here)\n")
    assert no_place(said) and "Line 2 of your old_text" in said


def test_that_the_file_has_changed_is_said_only_if_it_has() -> None:
    old = "from manual.parse import Reader\nfrom manual.util import logging\n"
    assert "changed since" not in says(old)
    assert "The file has changed since you read it: read_file it" in (edit_miss(CODE, "m.py", old, "x\n", changed=True) or "")


def test_a_megabyte_and_a_long_old_text() -> None:
    text = "".join(f"def part_{i}(value):\n    total = value + {i}\n    return total\n\n" for i in range(18000))
    true = part(text, 40001, 40300)
    old = "\n".join(true).replace("+ 10030", "- 10030") + "\n"
    at = time.perf_counter()
    said = edit_miss(text, "m.py", old, "x = 1\n")
    assert time.perf_counter() - at < 1.0  # about 50 ms where it was written
    assert said and "Nearest place, lines 40001-40300." in said and len(said) < 900


def test_many_equal_lines_do_not_take_long() -> None:
    text = "    x = 1\n    y = 2\n    return x\n\n" * 40000
    old = "\n".join(part(text, 101, 400)[:150] + ["    z = 3"] + part(text, 101, 400)[150:]) + "\n"
    at = time.perf_counter()
    said = edit_miss(text, "m.py", old, "x = 1\n")
    assert time.perf_counter() - at < 1.0 and (said is None or no_place(said))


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


def test_no_word_of_reading_again_what_the_model_has_just_read(box: CodingToolbox) -> None:
    path = box.kernel.workspace_root / "code.py"
    miss = {"path": "code.py", "old_text": "nothing like this stands anywhere\n", "new_text": "x\n"}
    assert box.read_file(path="code.py")["ok"]
    said = box.edit_file(**miss)["error"]
    assert said.startswith("old_text not found in code.py (current hash=") and "The file has not changed since you read it" in said and "re-read" not in said
    path.write_text(CODE.replace("page_3(", "page_three("))  # somebody else
    assert "re-read the file first" in box.edit_file(**miss)["error"]
    near = box.edit_file(path="code.py", old_text="from manual.parse import Reader\nfrom manual.util import logging\n", new_text="x\n")["error"]
    assert "ParseError" in offered(near) and "The file has changed since you read it" in near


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


@pytest.mark.parametrize("old", [
    f"{PLAIN[0]}\n{PLAIN[1]}\n{SECRET}\nand then\n",  # where its lines stop fitting would say what is gone
    "\n".join([SECRET, *PLAIN[2:], "one more"]) + "\n",
])
def test_beside_a_cut_no_word_on_single_lines(k: StudioKernel, old: str) -> None:
    on_disk(k, TOLD, "story.md")
    k.mount_file("story.md")
    cut(k, SECRET, "story.md")
    res = CodingToolbox(k, mode="kv_os", auto_approve_writes=True).edit_file(path="story.md", old_text=old, new_text="x\n")
    assert res["error"].startswith("old_text not found in story.md") and "hunter2" not in json.dumps(res)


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
