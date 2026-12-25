"""An answer that was made without some of the loaded files says so itself, names them on a press and loads them again.

CPU only, against the pretended servers of test_full_card.py and test_full_card_chat.py.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio import full_card

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import NAMES, aside, ask, k, loaded, short_of  # noqa: F401
from test_full_card_chat import refuses, rt, say  # noqa: F401
from test_full_card_chat import short_of as short_in_chat

PAGE = Path(__file__).resolve().parents[1] / "studio_v2" / "modules" / "without_files.js"


def receipt(events: list) -> dict:
    return next(p for e, p in events if e == "done")["receipt"]


def test_every_answer_says_it_while_files_are_out(k) -> None:
    assert "without" not in receipt(ask(k))
    short_of(k, 2)
    first, second = ask(k), ask(k, "and now?")
    for events in (first, second):
        assert receipt(events)["without"] == {"files": ["tree00.py", "tree01.py"], "of": 8, "text": "Without 2 of 8 loaded files"}
    turns = next(iter(k.threads.values()))["turns"]
    assert [bool(t["receipt"].get("without")) for t in turns[-3:]] == [False, True, True]  # kept with the answer
    assert "Without 2 of 8" in json.dumps(k.get_state(view=k.resolve_view(None, actor="human"))["threads"])
    assert "Without 2 of 8" not in json.dumps(k.get_state(view=k.resolve_view(None, actor="agent"))["threads"])


def test_a_file_that_the_question_names_is_not_missing(k) -> None:
    short_of(k, 2)
    ask(k)
    k.server.others = 0
    assert receipt(ask(k, "what does tree00.py do?"))["without"]["files"] == ["tree01.py"]


def test_a_file_that_a_tool_has_read_is_not_missing() -> None:
    assert full_card.without(["a", "b"], ["c"], ["a"]) == {"files": ["b"], "of": 3, "text": "Without 1 of 3 loaded files"}
    assert full_card.without(["a"], ["c"], ["a"]) == {} == full_card.without([], ["c"]) == full_card.without(["c"], ["c"])


def test_the_button_loads_them_again(k) -> None:
    short_of(k, 2)
    missing = receipt(ask(k))["without"]["files"]
    k.server.others = 0
    assert k.bring_back(missing) == {"ok": True, "back": missing, "text": "Loaded again. The next question has them."}
    assert loaded(k) == NAMES and "without" not in receipt(ask(k)) and k.bring_back(missing)["back"] == missing


def test_pressing_it_again_and_again_does_not_block_the_chat(k) -> None:
    """If all files that ever came back had to stay, nothing could leave in the end and the question would be refused."""
    short_of(k, 2)
    for _ in range(6):
        missing = receipt(ask(k)).get("without", {}).get("files")
        assert missing and not [p for e, p in ask(k) if e == "error"]
        k.bring_back(missing)
        assert set(missing) <= set(loaded(k)) and aside(k)


def test_a_hidden_file_is_not_named(k) -> None:
    short_of(k, 2)
    ask(k)
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "locked_paths": ["tree00.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human",
    )
    assert receipt(ask(k))["without"]["files"] == ["tree01.py"]


def test_the_terminal_says_it_before_every_answer(rt) -> None:
    short_in_chat(rt, 2)
    seen = say(rt, "hello", "and now?")
    line = "Without 2 of 8 loaded files: tree00.py, tree01.py. /back all brings them back."
    assert seen.count(line) == 2 and seen.count("Card full") == 1
    assert "  tree00.py\n  tree01.py" in say(rt, "/back list")
    rt.server.others = 0
    assert "Back: tree00.py, tree01.py" in say(rt, "/back all") and "Without" not in say(rt, "and now?")
    assert "No file is put aside." in say(rt, "/back list") and "Usage" in say(rt, "/back tree00.py")


def test_one_line_is_enough_for_the_same_files(rt) -> None:
    short_in_chat(rt, 2)
    say(rt, "hello")
    room = rt.room
    for told, line in (
        ({"tree00.py", "tree01.py"}, []),
        ({"tree00.py"}, ["Without 2 of 8 loaded files: tree01.py, tree00.py. /back all brings them back."]),
    ):
        room.new_question("and now?")
        room._in_a_line = told
        room.say_without()
        assert room.told() == line


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not here")
def test_the_words_on_the_page() -> None:
    code = f"""
import assert from "node:assert"; import {{ withoutHtml }} from {json.dumps(PAGE.as_uri())};
assert.equal(withoutHtml(undefined, 1), ""); assert.equal(withoutHtml({{ files: [] }}, 1), "");
const two = withoutHtml({{ files: ["a.py", "<b>.py"], text: "Without 2 of 8 loaded files" }}, "t1");
assert(two.includes("<summary>Without 2 of 8 loaded files</summary>") && two.includes("Load all 2 again") && two.includes("&lt;b&gt;.py") && !two.includes("<b>"));
assert(withoutHtml({{ files: ["a.py"], text: "x" }}, 2).includes("Load it again")); console.log("fine");
"""
    done = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30)
    assert done.stdout == "fine\n", done.stderr[-2000:]
