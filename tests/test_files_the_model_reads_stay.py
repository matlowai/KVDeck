"""A file that the model reads is loaded once, as its own piece.

CPU only, the real kernel, with a pretended server that keeps the text and the front of every piece.
"""
from __future__ import annotations

import json

import pytest

from kvlink.studio import fetched, whole_or_part

from test_agent_one_file import body, k, load  # noqa: F401  (k is a fixture)

READ = "read_workspace_file"


def write(k, **sizes) -> None:
    for stem, tokens in sizes.items():
        (k.workspace_root / f"{stem}.py").write_text(body(f"{stem}.py", tokens))


def ask(k, question, *steps, **more):
    k.adapter.steps, k.adapter.sent = list(steps), []
    k.adapter.compiled.clear()
    events = list(k.stream_chat(question, **more))
    assert not [p for e, p in events if e == "error"]
    return next(p for e, p in events if e == "done")["receipt"], events


def files(k) -> dict:
    return {b["file"]: b for b in k.active_bricks if b.get("file")}


def in_front(k) -> str:
    sent = k.adapter.sent[-1]
    return "".join(k.adapter.stored[i]["body_text"] for i in sent["bricks"]) + str(sent["messages"])


def test_the_text_is_there_once_and_the_answer_of_the_tool_is_one_line(k) -> None:
    write(k, a=1_000, b=1_000)
    receipt, _ = ask(k, "What is it?", (READ, {"path": "a.py"}))
    said = receipt["tool_calls"][0]["result"]["result"]
    assert said["loaded"] and said["new"] and "content" not in said
    assert in_front(k).count("# END-a.py") == 1 and files(k)["a.py"]["fetched"] == fetched.MODEL
    assert not [b for b in k.active_bricks if b.get("kind") == "tool_output"]


def test_the_next_question_and_the_next_conversation_read_nothing_again(k) -> None:
    write(k, a=1_000, b=1_000)
    ask(k, "What is in a.py?", (READ, {"path": "a.py"}))
    ask(k, "And in a.py now?")
    assert k.adapter.compiled == [] and "# END-a.py" in in_front(k)
    k.create_thread()
    receipt, _ = ask(k, "What is in a.py?", (READ, {"path": "a.py"}))
    assert k.adapter.compiled == [] and in_front(k).count("# END-a.py") == 1
    assert receipt["tool_calls"][0]["result"]["result"]["new"] is False


def test_only_the_changed_file_is_read_again(k) -> None:
    write(k, a=1_000, b=1_000)
    ask(k, "a.py and b.py?", (READ, {"path": "a.py"}), (READ, {"path": "b.py"}))
    ids = {f: b["id"] for f, b in files(k).items()}
    (k.workspace_root / "b.py").write_text(body("b.py", 1_000) + "# NEW-LINE\n")
    ask(k, "a.py and b.py again?")
    assert ids["b.py"] in k.adapter.compiled and ids["a.py"] not in k.adapter.compiled and "# NEW-LINE" in in_front(k)


def test_a_few_lines_of_a_long_file_and_a_search_are_text_in_the_answer(k) -> None:
    write(k, a=30_000, short=1_000)
    ask(k, "Lines?", (READ, {"path": "a.py", "start_line": 1, "end_line": 2}), ("mem.search", {"query": "river"}))
    assert not files(k) and "<tool_call>" in in_front(k) and "MARK-a.py" in in_front(k)
    assert not [b for b in k.active_bricks if b.get("kind") == "tool_output"]
    ask(k, "Most of it?", (READ, {"path": "a.py", "start_line": 1, "end_line": 10_000}))
    assert "a.py" in files(k)
    receipt, _ = ask(k, "Lines of a short one?", (READ, {"path": "short.py", "start_line": 1, "end_line": 2}))
    assert "short.py" in files(k) and receipt["tool_calls"][0]["result"]["result"]["loaded"]


def test_a_slow_server_gives_lines_where_a_fast_one_loads_the_file(k, monkeypatch) -> None:
    write(k, a=10_000)
    lines = (READ, {"path": "a.py", "start_line": 1, "end_line": 2})
    k.step_ms.extend([4_000.0] * 3)
    clock = [{"n_tokens": 1_000, "elapsed_ms": 2_000.0, "tok_per_sec": 500.0}] * 3
    monkeypatch.setattr(k.perf, "stored_lately", lambda: clock)
    assert whole_or_part.worth_whole(k) == int(whole_or_part.OPENED * .5 * 4_000) < 10_000
    ask(k, "Lines?", lines)
    assert not files(k) and whole_or_part.because(k, 10_000, False) == "only in part, storing all 10,000 tokens takes about 20 s, coming back for more about 10 s"
    clock[0]["elapsed_ms"] = 200.0  # the same dictionary three times: ten times as fast
    ask(k, "Lines?", lines)
    assert "a.py" in files(k) and files(k)["a.py"]["why"] == "whole, storing it takes about 2 s"


def test_for_a_few_lines_nothing_leaves_a_full_server(k, monkeypatch) -> None:
    write(k, a=1_000, b=1_000)
    ask(k, "All of b?", (READ, {"path": "b.py"}))
    monkeypatch.setattr(k, "room_for_one_more", lambda tokens: "b.py" not in files(k))
    ask(k, "Lines of a?", (READ, {"path": "a.py", "start_line": 1, "end_line": 2}))
    assert set(files(k)) == {"b.py"}


def test_an_incognito_question_loads_nothing(k) -> None:
    write(k, a=1_000)
    ask(k, "What is it?", (READ, {"path": "a.py"}), ephemeral=True)
    assert not files(k) and in_front(k).count("# END-a.py") == 1


def test_a_server_that_stores_nothing_is_answered_as_before(k, monkeypatch) -> None:
    monkeypatch.setattr(type(k), "_adapter_holds_kv", lambda self: False)
    write(k, a=1_000)
    receipt, _ = ask(k, "What is it?", (READ, {"path": "a.py"}))
    assert "# END-a.py" in receipt["tool_calls"][0]["result"]["result"]["content"] and not files(k)


def test_what_was_cut_out_is_never_shown(k) -> None:
    load(k, a=1_000)
    text = files(k)["a.py"]["content"]
    k.excise_brick_range(files(k)["a.py"]["id"], 0, text.index("\n") + 1, actor="human")
    left = files(k)["a.py"]["content"]
    k.evict_brick("a.py")
    receipt, _ = ask(k, "What is it?", (READ, {"path": "a.py"}))
    now = files(k).get("a.py")
    assert (now["content"] if now else receipt["tool_calls"][0]["result"]["result"]["content"]).strip() == left.strip()


SECRET = "    key = 'hunter2-very-long'\n"
CODE = f"import os\n\n\ndef opens_the_door(y):\n    note = 'before'\n{SECRET}    return y * 7919\n\n\n" + "".join(f"def plain_{i}(z):\n    return z - {i}\n\n\n" for i in range(400))


@pytest.mark.parametrize("person_keeps_it", [True, False])
@pytest.mark.parametrize("change", ["elsewhere", "before the passage", "another file under this name"])
def test_cut_then_looked_up_by_the_model_then_changed_on_disk(k, change: str, person_keeps_it: bool) -> None:
    path = k.workspace_root / "door.py"
    path.write_text(CODE)
    brick = k.mount_file("door.py")["brick"]
    at = brick["content"].index(SECRET)
    k.excise_brick_range(brick["id"], at, at + len(SECRET))
    if not person_keeps_it:
        k.evict_brick("door.py")
    looks = (READ, {"path": "door.py"}), (READ, {"path": "door.py", "start_line": 1, "end_line": 12}), ("mem.search", {"query": "opens_the_door hunter2"}), ("grep_code", {"pattern": "hunter2"})
    for look in looks:
        ask(k, "How does it open the door?", look)
        assert "hunter2-very" not in in_front(k)
    path.write_text({
        "elsewhere": CODE + "def new_at_the_end():\n    return 1\n", "before the passage": "import sys\n# three\n# new lines\n" + CODE,
        "another file under this name": "import json\n\n\ndef quite(another):\n" + SECRET + "".join(f"\n\ndef row_{i}():\n    return {i}\n" for i in range(50)),
    }[change])
    for look in looks:
        k.create_thread()
        ask(k, "And now?", look)
        assert "hunter2-very" not in in_front(k) and "hunter2-very" not in "".join(str(b.get("content")) for b in k.active_bricks if b.get("fetched"))


def test_a_hidden_file_is_not_loaded(k) -> None:
    write(k, a=1_000)
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["a.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    receipt, _ = ask(k, "What is it?", (READ, {"path": "a.py"}))
    assert not files(k) and not receipt["tool_calls"][0]["result"]["ok"] and "MARK-a" not in in_front(k)


def test_the_model_puts_away_what_it_fetched_and_nothing_of_the_person(k) -> None:
    load(k, mine=1_000)
    write(k, a=1_000)
    receipt, _ = ask(k, "What is in mine.py and a.py?", (READ, {"path": "a.py"}), ("put_away", {"paths": ["a.py", "mine.py"]}))
    assert set(files(k)) == {"mine.py"} and "# END-a.py" not in in_front(k)
    assert "loaded by the person" in str(receipt["tool_calls"][1]["result"])


def test_who_loaded_it_is_known_and_the_person_can_take_it_over(k) -> None:
    from kvlink.studio.pilots import Pilots

    write(k, a=1_000)
    ask(k, "What is in a.py?", (READ, {"path": "a.py"}))
    k.pilots = Pilots(k)
    i = files(k)["a.py"]["id"]
    assert k.pilots.for_the_page()["loaded"] == {i: [fetched.MODEL]}
    k.mount_file("a.py")
    assert "fetched" not in files(k)["a.py"] and k.pilots.for_the_page()["loaded"] == {}


def test_a_note_is_not_repeated_in_the_answer_of_its_tool(k) -> None:
    ask(k, "Note it.", ("kv.commit_turn", {"turn_summary": "SECRET-NOTE", "keep_facts": ["SECRET-FACT"]}))
    assert in_front(k).count("SECRET-FACT") == 2 and "Noted." in in_front(k)  # in the call, and on the board
