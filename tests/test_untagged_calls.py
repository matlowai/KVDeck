"""Calls that a model writes without a mark, and results that it makes up behind a call: in Studio's chat, the coding agent and `kvdeck chat`.

The replies are shortened from real ones of Qwen4-35B-A3B, December 26, 2026. Pretended models here."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.stopping import as_told
from kvlink.untagged_calls import LEFT_OUT, without_made_up
from kvlink.written_calls import BROKEN_OFF, FORM, MADE_UP, OWN_FORM, WrittenCalls, read_reply

from test_limits_terminal import call, notes, run  # noqa: F401
from test_written_calls import Model, ask  # noqa: F401

KNOWN = {"read_workspace_file", "list_workspace_files", "mem.search", "read_file", "edit_file", "run_command", "bash", "edit", "read"}.__contains__
STEPS = (1, 3, 7, 1000)


def read(text: str, step: int, own: str = "ask") -> tuple[list[dict[str, Any]], list[str], str]:
    reader = WrittenCalls(KNOWN, None, own, ends_behind_a_call=True)
    shown = "".join(reader.feed(text[i : i + step]) for i in range(0, len(text), step)) + reader.flush()
    return reader.calls, reader.errors, shown.strip()


LIST = {"name": "list_workspace_files", "arguments": {"prefix": "pelican/"}}
STARRED = 'I check it.\n\n`list_workspace_files`\n\n* {\n  "prefix": "pelican/"\n}\n\n*pelican/__init__.py\n\n`read_workspace_file`\n\n* {\n  "path": "pelican/logs.py"\n}\n\n*# made up'


@pytest.mark.parametrize(("text", "calls"), [
    (STARRED, [LIST]),
    ('I check it.\n**list_workspace_files**:\n{"prefix": "pelican/"}\n1. a.py', [LIST]),
    ('I check it.\n**Tool call:** `list_workspace_files`\n```json\n{"prefix": "pelican/"}\n```\n\n**Tool result:**\n```\na.py\n```', [LIST]),
    ('I check it.\n`list_workspace_files`\n<br>\n\n```\n{"name": "list_workspace_files", "arguments": {"prefix": "pelican/"}}\n```\n**Round 3**\n', [LIST]),
    ('I check it.\nlist_workspace_files {"prefix": "pelican/"}\npelican/a.py', [LIST]),
    ('I check it.\n{"name": "list_workspace_files", "arguments": {"prefix": "pelican/"}}\nResult: a.py', [LIST]),
    ('I check it.\n- `list_workspace_files` \u2014 what is there:\n\n```\n{"prefix": "pelican/"}\n```\n', [LIST]),
])
@pytest.mark.parametrize("step", STEPS)
def test_one_that_only_looks_runs_and_nothing_behind_it_is_shown(text: str, calls: list[Any], step: int) -> None:
    assert read(text, step) == (calls, [], "I check it.")


@pytest.mark.parametrize("text", [
    'I\'ll check it.\n\n`list_workspace_files(prefix="pelican/")`\n\nLet me run that now.',
    'I\'ll check it.\n\n`list_workspace_files({"prefix": "pelican/"})`',
    "I'll check it.\n- list_workspace_files(prefix='pelican/')\n",
    'I\'ll check it.\n`list_workspace_files(prefix="pelican/")`\n`mem.search(query="door code", scope="workspace", top_k=10)`',
    'I\'ll check it.\n`list_workspace_files(prefix="pelican/")`\nResult: a.py\nb.py\n\nSo there are two files, and neither of them has a code in it.',
])
@pytest.mark.parametrize("step", STEPS)
def test_a_call_as_code_at_the_end_runs(text: str, step: int) -> None:
    """Real ones of December 27, 2026: the chat announced its first step in this way and was over."""
    assert read(text, step) == ([LIST], [], "I'll check it.")


@pytest.mark.parametrize(("line", "arguments"), [
    ('mem.search(query="a, b=\\"c\\"", top_k=3)', {"query": 'a, b="c"', "top_k": 3}),
    ("mem.search(query='it\\'s')", {"query": "it's"}),
    ('mem.search(query="\\d+(x)")', {"query": "\\d+(x)"}),
])
def test_what_stands_in_its_brackets(line: str, arguments: dict[str, Any]) -> None:
    assert read(f"I'll search for it.\n`{line}`", 1000)[0] == [{"name": "mem.search", "arguments": arguments}]


@pytest.mark.parametrize("text", [
    'You can list a folder:\n\n`list_workspace_files(prefix="docs/")`\n\nThe answer holds the names of all files in it, also those in folders below, and says how many.',
    'You can list a folder:\n`list_workspace_files(prefix="docs/")`\nor a file:\n`read_workspace_file(path="a.py")`',
    'For example:\n```python\nlist_workspace_files(prefix="docs/")\n```',
    'I use `list_workspace_files(prefix="docs/")` for that.',
    'list_workspace_files(prefix="docs/") lists a folder.',
    'read_workspace_file(start_line=3)',  # a field that it needs is missing
    'read_workspace_file(path=where)',
    'read_workspace_file(path="a.py", colour="red")',
    'edit_file(path="a.py", old_text="x", new_text="y")',
    'bash(command="rm -r x")',
    'print("done")',
])
@pytest.mark.parametrize("step", STEPS)
def test_code_that_is_part_of_a_text_stays_text(text: str, step: int) -> None:
    assert read(text, step) == ([], [], text)


def test_an_earlier_answer_with_such_a_call_stays_as_it_was() -> None:
    said = 'I\'ll check it.\n\n`list_workspace_files(prefix="pelican/")`\n\nLet me run that now.'
    assert without_made_up(said) == said
    assert LEFT_OUT in without_made_up(said.replace("Let me run that now.", "Result: a.py"))


@pytest.mark.parametrize(("text", "why"), [
    ("I look.\n\n`bash`:\n```\ngit log\n```\n\n`bash`:\n```\ngrep x\n```\n\n**Round 10**\n\nThe full suite passes.", MADE_UP),
    ('Let me look.\n\n`edit`:\n```json\n{"path": "a.py", "old_text": "x", "new_text": "y"}\n```\n', OWN_FORM),
    ('I look.\n`edit_file`\n\n* {"path": "a.py", "old_text": "x", "new_text": "y"}\n\n*{"ok": true}\nAll tests pass.', MADE_UP),
    ("I look.\n`run_command`\n```bash\npytest -q\n```\n```\n3 passed\n```\nDone.", MADE_UP),
])
@pytest.mark.parametrize("step", STEPS)
def test_one_that_changes_something_never_runs(text: str, why: str, step: int) -> None:
    calls, errors, shown = read(text, step)
    assert not calls and errors in ([why], [OWN_FORM]) and shown in ("I look.", "Let me look.")
    if why == OWN_FORM:  # asked for before: with nothing behind it, it may be meant as text
        assert read(text, step, "once_more") == ([], [], text.strip())
    else:
        assert read(text, step, "once_more")[0] == [] and "pass" not in read(text, step, "once_more")[2]


@pytest.mark.parametrize("text", [
    'You call it so:\n\n`read_file`\n```json\n{"path": "a.py"}\n```\n\nThen the text of the file comes back.',
    "- `read_file`: reads a file\n- `edit_file`: changes one\n\nBoth need `path`.",
    'In the log:\n```\n`read_file`\n{"path": "a.py"}\n```\nThat is all.',
    '`read_file`\n{"name": "a.py", "size": 3}\nis what the test compares.',
    'package.json holds\n{"name": "read_file", "version": "1.0"}\nand nothing more.',
    "Run the tests with\n\n`bash`:\n```\npytest\n```\n\nin the folder of the project.",
    '`unknown_tool`\n\n* {"path": "a.py"}\n\n*text',
    "The arguments of `read_file` are {\"path\": \"a.py\"}.",
    "Read\nthe file, then edit\nit.",
])
@pytest.mark.parametrize("step", STEPS)
def test_what_only_speaks_of_a_tool_stays_text(text: str, step: int) -> None:
    assert read(text, step) == ([], [], text)


def test_ordinary_words_are_not_held_back() -> None:
    reader = WrittenCalls(KNOWN, None, "ask", ends_behind_a_call=True)
    assert reader.feed("Noted.") == "Noted." and reader.feed("\nLet me") == "\nLet me" and reader.feed("\n`x` is") == "\n`x` is"


# A call that lacks only its last sign

HEAD = '<tool_call>{"name": "bash", "arguments": {"command": "python - <<\'EOF\'\\nprint(\\"a\\")\\nEOF\\npython d.py'


@pytest.mark.parametrize("end", ['", "timeout": 60}</tool_call>', '", "timeout": 60}', '"}\n</tool_call>', "</tool_call>", "\n</tool_call>\n", '", "timeout": 60}}</tool_call>'])
@pytest.mark.parametrize("step", STEPS)
def test_a_brace_or_a_quote_is_missing_at_the_end(end: str, step: int) -> None:
    calls, errors, shown = read("I look.\n\n" + HEAD + end, step)
    assert [c["arguments"]["command"].strip() for c in calls] == ["python - <<'EOF'\nprint(\"a\")\nEOF\npython d.py"] and not errors and shown == "I look."


@pytest.mark.parametrize("text", [
    HEAD, HEAD + "`</tool_call>", HEAD + "}}</tool_call>", HEAD.replace("bash", "deploy") + "</tool_call>",
    '<tool_call>{"name": "edit", "arguments": {"path": "a.py", "new_text": "import os\\n</tool_call>', '<tool_call>{"name": "edit", "arguments": {"path": "a.py", "old_text": "x"',
])
def test_what_is_not_certain_is_not_run(text: str) -> None:
    calls, errors, _ = read_reply(text, KNOWN)
    assert not calls and errors == [BROKEN_OFF]


def test_a_mark_inside_a_text_ends_nothing() -> None:
    text = '<tool_call>{"name": "edit", "arguments": {"path": "a.md", "new_text": "write <tool_call>{}</tool_call> so"}}</tool_call>'
    assert read_reply(text, KNOWN)[0][0]["arguments"]["new_text"] == "write <tool_call>{}</tool_call> so"


def test_an_answer_behind_a_note_stays_and_a_call_behind_one_counts() -> None:
    note = '<tool_call>{"name": "kv.update_memory", "arguments": {"ops": []}}</tool_call>'
    known = lambda name: name == "kv.update_memory" or KNOWN(name)  # noqa: E731
    for step in STEPS:
        for text, names, left in ((note + "\nOK. Noted.", ["kv.update_memory"], "OK. Noted."), (note + "\nI look.\n" + STARRED[12:], ["kv.update_memory", LIST["name"]], "I look."),
                                  ("I look.\n" + STARRED[12:] + "\n" + note, [LIST["name"]], "I look.")):
            reader = WrittenCalls(known, None, "ask", ends_behind_a_call=True)
            shown = "".join(reader.feed(text[i : i + step]) for i in range(0, len(text), step)) + reader.flush()
            assert ([c["name"] for c in reader.calls], shown.strip()) == (names, left), (text, step)


# In the three programs

FILE = '`read_workspace_file`\n\n* {\n  "path": "typer/main.py"\n}\n\n*RELEASE_LABEL = "invented-1"\n\nIt is invented-1, I checked it.'


@pytest.mark.parametrize("answer", [FILE, 'I look. <tool_call>{"name": "read_workspace_file", "arguments": {"path": "typer/main.py"}}</tool_call>\n<tool_response>\ninvented-1\n</tool_response>\nIt is invented-1.'])
@pytest.mark.parametrize("pieces", [False, True])
def test_the_chat_of_studio(ask: Any, answer: str, pieces: bool) -> None:  # noqa: F811
    model = Model([answer[i : i + 5] for i in range(0, len(answer), 5)] if pieces else answer, "It is basalt-nectar-428.")
    shown, events, turn = ask(model)
    assert shown.endswith("It is basalt-nectar-428.") and "invented-1" not in shown + turn["assistant"] + model.asked[1]
    assert [p["name"] for n, p in events if n == "tool_call"] == ["read_workspace_file"] and "basalt-nectar-428" in str([p for n, p in events if n == "tool_result"])


def test_the_chat_asks_for_a_call_that_changes_something(ask: Any) -> None:  # noqa: F811
    note = '`kv.update_memory`\n\n* {"ops": [{"op": "add", "text": "x"}]}\n\n*{"ok": true}\n\nNoted.'
    shown, events, turn = ask(model := Model(note, "It is not noted."))
    assert shown == "It is not noted." and FORM in model.asked[1] and "Noted" not in model.asked[1] and not [n for n, _ in events if n == "tool_call"]
    assert turn["receipt"]["unreadable_calls"] == 1


@pytest.mark.parametrize("changes", [False, True])
def test_the_coding_agent(tmp_path: Path, changes: bool) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.py").write_text("LABEL = 'real-7'\n")
    bad = (
        '`edit_file`\n\n* {"path": "a.py", "old_text": "real-7", "new_text": "x"}\n\n*{"ok": true}\n\nChanged, all tests pass.' if changes
        else '`read_file`\n\n* {"path": "a.py"}\n\n*LABEL = "invented-1"\n\nIt is invented-1, all tests pass.'
    )
    model = Model([bad[i : i + 6] for i in range(0, len(bad), 6)], "The end.")
    kernel = StudioKernel(workspace_root=tmp_path / "ws", adapter=model, state_dir=tmp_path / "state")
    try:
        events = list(CodingAgentRunner(kernel, auto_approve_writes=True, auto_approve_commands=True).run("What is LABEL?"))
    finally:
        kernel.close()
    shown = "".join(p["delta"] for n, p in events if n == "token")
    done = next(p for n, p in events if n == "done")
    assert "tests pass" not in shown + done["final_text"] + "".join(model.asked) and shown.endswith("The end.") and done["ok"]
    assert [p.get("tool") or p.get("name") for n, p in events if n == "tool_call"] == ([] if changes else ["read_file"]) and "real-7" in (tmp_path / "ws" / "a.py").read_text()


def test_the_terminal(notes: Path) -> None:  # noqa: F811
    model, events = run(notes, ['I look.\n`read`\n\n* {"path": "note00.txt"}\n\n*invented-1\nDone, checked.', "`bash`:\n```\necho a > made.txt\n```\n**Round 3**\nThe suite passes.", "The end."])
    shown = "".join(str(e.get("delta") or "") for e in events if e["type"] == "content")
    assert "invented-1" not in shown + "".join(model.asked) and "CODE00X" in model.asked[1] and "suite passes" not in shown + "".join(model.asked)
    assert '<tool_call>{"name": "read", "arguments": {"path": "note00.txt"}}</tool_call>' in model.asked[1]
    assert not (notes / "made.txt").exists() and shown.endswith("The end.")


# An old conversation


def test_an_earlier_answer_goes_to_the_model_without_what_it_had_made_up() -> None:
    assert without_made_up(STARRED) == f"I check it.\n\n{LEFT_OUT}" and without_made_up("`mem.search`\n\n* {\"query\": \"x\"}\n\n*Nothing.") == LEFT_OUT
    assert without_made_up("Good.\n<tool_response>\nmade up\n</tool_response>\nSo it is.") == f"Good.\n\n{LEFT_OUT}"
    for whole in ("It is 428.", "```\n<tool_response>\nx\n</tool_response>\n```\nis how it looks.", 'So:\n`read_file`\n```json\n{"path": "a.py"}\n```\nThen you wait.'):
        assert without_made_up(whole) == whole


def test_the_next_question_in_studio(ask: Any) -> None:  # noqa: F811
    ask(Model("First."))
    old = [{"id": "a", "user": "Is it there?", "assistant": STARRED, "ts": 1.0}]
    told = as_told(old)
    assert "made up'" not in str(told) and LEFT_OUT in told[0]["assistant"] and old[0]["assistant"] == STARRED


def test_the_next_question_in_the_terminal(notes: Path) -> None:  # noqa: F811
    model = Model("The end.")
    rt = KVOSRuntime(notes, model, offline=True, enable_time_machine=False, state_dir=notes.parent / "state")
    try:
        rt.session_tree.append_node(kind="turn", user_text="Is it there?", assistant_text=STARRED)
        list(rt.run_agent_loop("And now?"))
        sent = str(rt.conversation.turns)
    finally:
        rt.close()
    assert LEFT_OUT in sent and "pelican/__init__.py" not in sent and "Is it there?" in sent
