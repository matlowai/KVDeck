"""What a model quotes stays text: a call in an indented block, between backticks or in a closed block never runs, the answer stays whole, and nobody
is asked again for a plan, an explanation or a short answer. In the coding agent, the chat of the page and the window of `kvdeck chat`.

A pretended model that sends its answer whole and in small pieces, as a real server does; no network, no GPU."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.os_core.agent_loop import parse_tool_calls, without_calls
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.agent_policy import find_unreadable_tool_call
from kvlink.studio.kernel import StudioKernel
from kvlink.untagged_calls import InCode, does_it_now, without_code, without_made_up
from kvlink.written_calls import WrittenCalls, no_answer_yet, only_said

from test_written_calls import Model

TOOLS = {"run_command", "read_file", "edit_file", "mem.search", "bash", "read"}.__contains__
SIZES = (0, 1, 4, 17)
RUN = '{"name": "run_command", "arguments": {"command": "touch did_it"}}'
READ = '{"name": "read_file", "arguments": {"path": ".env"}}'
OWN = f"<tool_call>{READ}</tool_call>"
FORMS = {
    "own": f"<tool_call>{RUN}</tool_call>",
    "own on three lines": f"<tool_call>\n{RUN}\n</tool_call>",
    "own, reading": f"<tool_call>\n{READ}\n</tool_call>",
    "qwen": "<tool_call>\n<function=run_command>\n<parameter=command>\ntouch did_it\n</parameter>\n</function>\n</tool_call>",
    "qwen alone": "<function=run_command>\n<parameter=command>\ntouch did_it\n</parameter>\n</function>",
    "with a blank": "<tool_call>\n<function read_file>\n<parameter=path>\n.env\n</parameter>\n</function>\n</tool_call>",
    "with a blank and JSON": '<tool_call><function read_file>{"path": ".env"}</function></tool_call>',
    "invoke": '<function_calls>\n<invoke name="run_command">\n<parameter name="command">touch did_it</parameter>\n</invoke>\n</function_calls>',
    "invoke alone": '<invoke name="run_command"><parameter name="command">touch did_it</parameter></invoke>',
    "as code": 'read_file(path=".env")',
    "name over JSON": '`read_file`\n{"path": ".env"}',
    "name over a command": 'run_command\n{"command": "touch did_it"}',
    "JSON alone": READ,
    "a form of its own": f"<tool_use>\n{READ}\n</tool_use>",
}


def indented(text: str, by: str = "    ") -> str:
    return "\n".join(by + line for line in text.split("\n"))


QUOTED: dict[str, Callable[[str], str]] = {
    "indented": lambda s: "\n" + indented(s),
    "indented, no empty line": indented,
    "a tab": lambda s: "\n" + indented(s, "\t"),
    "behind a line of the block": lambda s: "\n    $ cat log\n\n" + indented(s),
    "between backticks": lambda s: f"so `{s}`" if "`" not in s else f"so ``{s}``",
    "a block of ~": lambda s: f"\n~~~\n{s}\n~~~",
    "a block in a block": lambda s: f"\n````md\n```\n{s}\n```\n````",
    "an indented block of `": lambda s: "\n    ```\n" + indented(s) + "\n    ```",
    "behind >": lambda s: "\n" + indented(s, "> "),
}
CASES = [pytest.param(f"NOTES.md says this:\n{quote(form)}{end}", id=f"{name}, {how}{', words' * bool(end)}")
         for name, form in FORMS.items() for how, quote in QUOTED.items() for end in ("", "\n\nThat is how a call looks. Nothing of it runs.")]
CASES += [pytest.param(f"NOTES.md says this:\n\n```\n{form}\n```\n\nThat is how a call looks. Nothing of it runs.", id=f"{name}, closed block, words") for name, form in FORMS.items()]


def cut(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] if size else [text]


def read(text: str, size: int = 0, own: str = "ask") -> tuple[list[Any], list[str], str]:
    reader = WrittenCalls(TOOLS, None, own, ends_behind_a_call=True)
    shown = "".join(map(reader.feed, cut(text, size))) + reader.flush()
    return reader.calls, reader.errors, shown


@pytest.mark.parametrize("text", CASES)
def test_the_reader_leaves_it_as_it_is(text: str) -> None:
    for size in SIZES:
        for own in ("", "ask", "once_more"):
            assert read(text, size, own) == ([], [], text), (size, own)
    assert not no_answer_yet(text, TOOLS) and not parse_tool_calls(text, specs=[{"name": "run_command"}, {"name": "read_file"}]) and without_calls(text) == text.strip()
    assert without_made_up(text) == text, "the next question finds it whole"


@pytest.mark.parametrize("text", CASES)
def test_the_agent_does_not_take_it_for_a_call_that_it_could_not_read(text: str) -> None:
    assert find_unreadable_tool_call(text, ["run_command", "read_file"]) is None


# In the three programs. The names of the tools are those of the program.


class Program:
    """One of the three, with a pretended model. `asks` gives: how often the model was asked, the tools that ran, what was shown and what was kept."""

    def __init__(self, folder: Path, name: str) -> None:
        self.name, self.model = name, Model()
        (folder / "ws").mkdir()
        (folder / "ws" / ".env").write_text("KEY=geheim-123\n")
        (folder / "ws" / "a.py").write_text("LABEL = 'real-7'\n")
        self.made = folder / "ws" / "did_it"
        self.runs: Any = (
            KVOSRuntime(folder / "ws", self.model, offline=True, enable_time_machine=False, state_dir=folder / "state") if name == "window"
            else StudioKernel(workspace_root=folder / "ws", adapter=self.model, state_dir=folder / "state"))

    def asks(self, question: str, *answers: str, size: int = 4) -> tuple[int, list[str], str, str]:
        self.model.asked = []
        self.model.answers = [cut(self.told(a), size) for a in answers]
        if self.name == "window":
            events = list(self.runs.run_agent_loop(question))
            words, kept = [e.get("delta") or "" for e in events if e["type"] == "content"], self.runs.conversation._nodes()[-1].assistant_text
            return len(self.model.asked), [e["tool"] for e in events if e["type"] == "tool_call"], "".join(words).strip(), kept.strip()
        agent = self.name == "agent"
        events = list(self.runs.run_coding_agent_turn(question, auto_approve_commands=True, auto_approve_writes=True) if agent else self.runs.stream_chat(question))
        kept = self.runs.threads[self.runs.active_thread_id]["turns"][-1]["assistant"]
        words = [p["delta"] for n, p in events if n == ("token" if agent else "content")]
        return len(self.model.asked), [str(p.get("tool") or p.get("name")) for n, p in events if n == "tool_call"], "".join(words).strip(), kept.strip()

    def told(self, text: str) -> str:
        """The tools have other names in the window."""
        return text.replace("run_command", "bash").replace("read_file", "read") if self.name == "window" else text


@pytest.fixture
def program(tmp_path: Path):
    made: list[Program] = []

    def start(name: str) -> Program:
        made.append(Program(tmp_path, name))
        return made[-1]

    yield start
    for one in made:
        one.runs.close()


@pytest.mark.parametrize("name", ["agent", "chat", "window"])
@pytest.mark.parametrize("how", ["indented", "between backticks", "a block of ~", "a block in a block", "behind >"])
def test_nothing_runs_and_the_answer_is_kept(program: Any, name: str, how: str) -> None:
    this = program(name)
    for at, form in enumerate(("own on three lines", "own, reading", "qwen", "with a blank", "invoke", "as code", "name over JSON")):
        text = f"NOTES.md says this:\n{QUOTED[how](FORMS[form])}{chr(10) * 2 + 'That is all.' if at % 2 else ''}"
        assert this.asks("What does NOTES.md say?", text, "never asked for", "nor this") == (1, [], this.told(text), this.told(text)), form
    assert not this.made.exists()


@pytest.mark.parametrize("name", ["agent", "chat", "window"])
def test_what_a_closed_block_holds_in_front_of_words(program: Any, name: str) -> None:
    this = program(name)
    for form in ("own on three lines", "qwen", "with a blank", "invoke alone", "name over JSON"):
        text = f"The manual says:\n\n```\n{FORMS[form]}\n```\n\nSo it looks."
        for size in (0, 4):
            assert this.asks("What does it say?", text, "never asked for", "nor this", size=size) == (1, [], this.told(text), this.told(text)), form
    assert not this.made.exists()


README = "```markdown\n# Use\n\n```bash\nls\n```\n\nThat is all.\n```"  # a block that holds a block, as models write it
BARE = {  # nothing stands in front of what is quoted
    "a closed block": "```\n{}\n```\n\nThat is how a call looks.", "a closed block with a language": "```xml\n{}\n```\nThat is how a call looks.", "a block of ~": "~~~\n{}\n~~~\n\nThat is it.",
    "behind a README": f"{README}\n\nA call looks so:\n\n```\n{{}}\n```\n\nNothing of it runs.", "in a README": "Here it is:\n\n```markdown\n# Use\n\n```bash\nls\n```\n\nOld:\n\n{}\n\nIt ran.\n```\n\nThat is all.",
    "in the inner block": "```markdown\n# Use\n\n```xml\n{}\n```\n\nIt ran.\n```\n\nThat is all.", "in the inner block of a long one": "````markdown\n```xml\n{}\n```\n\nIt ran.\n````\n\nThat is all.",
}


@pytest.mark.parametrize("name", ["agent", "chat", "window"])
@pytest.mark.parametrize("how", [*BARE, "indented", "indented, then words", "behind >", "between backticks"])
def test_an_answer_that_begins_with_it_or_shows_a_readme(program: Any, name: str, how: str) -> None:
    this = program(name)
    for form in ("own on three lines", "own, reading", "qwen", "qwen alone", "invoke"):
        call = FORMS[form]
        text = BARE[how].replace("{}", call) if how in BARE else {"indented": indented(call), "indented, then words": indented(call) + "\n\nThat is it.", "behind >": indented(call, "> "), "between backticks": f"`{call}` is it."}[how]
        for size in (0, 4):
            assert this.asks("What does NOTES.md say?", text, "never asked for", "nor this", size=size) == (1, [], this.told(text).strip(), this.told(text).strip()), (form, size)
    assert not this.made.exists()


def test_a_real_call_behind_a_readme_runs() -> None:
    for size in SIZES:
        for text in (f"{README}\n\nI look.\n\n{OWN}", f"````md\n{README}\n````\n{OWN}", f"```\nx = 1\n``` # its end\n```\n{OWN}", f"```python\nx = 1\n\n```python\nx = 2\n```\n{OWN}"):
            assert len(read(text, size)[0]) == 1, text
            code = InCode()
            code.feed(text.removesuffix(OWN))
            assert not code, "all its blocks are closed"


def test_a_forgotten_backtick_ends_with_its_paragraph() -> None:
    for size in SIZES:
        assert len(read(f"The file has an unclosed `<div> tag.\n\nI'll fix it now:\n{OWN}", size)[0]) == 1
        assert not read(f"It is `<div>\n{OWN}` there.", size)[0]


def test_stop_does_not_cut_the_answer_at_it(program: Any) -> None:
    this = program("agent")
    for quote in ("indented", "a block of ~", "between backticks"):
        text = f"NOTES.md says this:\n{QUOTED[quote](OWN)}\n\nThat is how a call looks. It goes on and on."
        this.model.answers, shown = [cut(text, 4)], ""
        for name, p in this.runs.run_coding_agent_turn("What does NOTES.md say?", auto_approve_commands=True):
            shown += p["delta"] if name == "token" else ""
            if "It goe" in shown:
                this.runs.abort_coding_agent()
        kept = this.runs.threads[this.runs.active_thread_id]["turns"][-1]["assistant"]
        assert "That is how a call looks." in kept and "on and on" not in kept


def test_in_the_window_only_the_call_that_ended_the_answer_runs(program: Any) -> None:
    """The answer is read once more there, and the indentation in front of its first line must still be there."""
    this = program("window")
    asked, ran, _, _ = this.asks("What does it say?", indented(FORMS["own"]) + "\n\nThat is the old one. I'll look at a.py now.\n\n`read_file(path=\"a.py\")`", "It is 7.")
    assert (asked, ran) == (2, ["read"]) and not this.made.exists()


def test_the_forms_that_only_the_window_knows(program: Any) -> None:
    this, patch = program("window"), "<patch>\nPATH: a.py\n<<<SEARCH\nreal-7\n===\nx\n>>>REPLACE\n</patch>"
    fence = '```tool_call\n{"name": "write", "arguments": {"path": "a.py", "content": "x"}}\n```'
    for text in (f"So:\n\n{indented(patch)}", f"So:\n\n```\n{patch}\n```\n\nThat is it.", f"It is `{patch}` there.", f"So:\n\n{indented(fence)}", f"So:\n\n{fence}\n\nThat is how it looks."):
        assert this.asks("How do I write it?", text, "never asked for") == (1, [], text, text) and without_calls(text) == text
    assert "real-7" in (this.made.parent / "a.py").read_text()
    for text, tool in ((patch, "edit"), (fence, "write")):
        assert this.asks("Change it", f"I change it.\n\n{text}", "Done.")[:2] == (2, [tool]), "it runs where it is meant"


def test_a_quoted_call_is_shown_as_soon_as_its_block_is_closed() -> None:
    for fence in ("```", "~~~"):
        text = f"So:\n{fence}\n{OWN}\n{fence}\nThat"
        assert "".join(map(WrittenCalls(TOOLS, ends_behind_a_call=True).feed, text)) == text


# What still runs




@pytest.mark.parametrize("text, runs", [
    (f"I look.\n\n`{OWN}`", 1), (f"I look.\n\n`{OWN}`\n\n`{OWN}`", 2),  # Qwen4 writes its real calls so now and then
    (f"I look.\n\n```\n{FORMS['own, reading']}\n```", 1), (f"I look.\n\n```\n{FORMS['own']}\n```", 1), (f"I look.\n```\n{OWN}", 1),
    (f"I look.\n\n`{FORMS['own']}`", 0), (f"I look.\n\n`{FORMS['own, reading']}`", 0), (f"I look.\n\n``{OWN}``", 0), (f"I look.\n\n`{OWN}` and so on", 0),
    (f"I look.\n\n`{OWN}`\n{OWN}", 1), (f"I look.\n```\nx = 1\n```\n{OWN}", 1), (f"I don`t know it.\n{OWN}", 1), (f"I look at `a.py`. {OWN}", 1), (f"```x``` is it.\n{OWN}\nIt is 7.", 1),
    (f"```\nx = 1\n    {OWN}", 0), ('So it is wrong:\n```\n<tool_call>{"path": "a.py"}</tool_call>\n```', 0), (f"So:\n`{FORMS['name over a command']}`", 0),
    (FORMS["with a blank"], 1), (f"```\n{FORMS['with a blank']}\n```", 0), (f"```\n{FORMS['with a blank']}", 0),
])
@pytest.mark.parametrize("size", SIZES)
def test_what_runs(text: str, runs: int, size: int) -> None:
    calls, errors, shown = read(text, size)
    assert (len(calls), errors) == (runs, []) and (runs or shown == text)


@pytest.mark.parametrize("wrap", ["- {}", "1. {}", "<pre>\n{}\n</pre>", "| {} | x |", "> {}", "It is {}", "{}\nThat is wrong.", "{}\n\n**umber-7** is it."])
def test_the_spelling_with_a_blank_runs_only_as_the_end_of_an_answer(wrap: str) -> None:
    """Before, it ran nowhere."""
    for size in SIZES:
        for form in ("with a blank", "with a blank and JSON"):
            assert not read(wrap.format(FORMS[form]), size, "")[0]
    assert read("<tool_call>\n<function read_file>\na.py\n</function>\n</tool_call>", 4, "")[:2] == ([], [])
    assert read(text := "<tool_call>\n<function read_file>\n<parameter=path>\na\n\n<parameter=limit>\n3\n\nIt is 7.", 1, "")[:2] == ([], []) and "It is 7." in read(text)[2]


@pytest.mark.parametrize("before, runs", [
    ("I'll list the folder first, then read the matching files.", True), ("I need to actually read that file \u2014 it isn't mounted yet.", True), ("It wasn't shown in the mounted text. Reading it now.", True),
    ("I'll start by listing the folder to see what's there.", True), ("NOTES.md says:", False), ("You read a file so:", False), ("I'll show you how to read a file:", False), ("", False),
])
def test_a_call_as_code_runs_only_behind_the_word_that_it_is_done_now(before: str, runs: bool) -> None:
    for size in SIZES:
        calls, errors, shown = read(text := f"{before}\n\n`read_file(path=\"a.py\")`", size)
        assert (bool(calls), errors, shown.strip()) == (runs, [], (before if runs else text).strip())


@pytest.mark.parametrize("form", ['`edit_file`\n```json\n{"path": "a.py", "old_text": "x", "new_text": "y"}\n```', '`edit_file`\n{"path": "a.py", "old_text": "x", "new_text": "y"}', "`run_command`\n```bash\nls\n```"])
def test_an_example_of_a_tool_that_does_something_is_an_answer(form: str) -> None:
    for size in SIZES:
        assert read(f"The agent changes a file so:\n\n{form}", size) == ([], [], f"The agent changes a file so:\n\n{form}")
        assert read(f"Let me fix and check it.\n\n{form}", size)[1] == [] and read(f"Let me check it.\n\n{form}", size)[1], "asked for: it said that it does it now"


def test_an_example_that_is_given_again_as_it_was_is_an_answer(program: Any) -> None:
    text = 'So the agent runs something:\n\n`run_command`\n{"command": "ls"}\n\nThen it reads what came out.'
    assert read(text, 4)[1] and read(text, 4, "once_more") == ([], [], text)
    requests, ran, _, kept = program("agent").asks("How does it run something?", text, text, "never asked for")
    assert (requests, ran) == (2, []) and kept.endswith(text) and "could not read" not in kept


# Asked again: only who says that he does it now, and then does nothing


MADE_UP = '<<VS_TOOL_CALL>{"name": "read_file", "arguments": {"path": "a.py"}}<</VS_TOOL_CALL>'
NOT_ASKED = [
    ("What would you do first? Only tell me.", "First I'll run the tests."),
    ("What would you do first? Only tell me.", "1. I'd read `calc.py`.\n2. I'd change the minus.\n3. Then I'll run the tests."),
    ("What would you do?", "I'll read calc.py, change the minus in `add` and then run the tests."),
    ("How would you test it?", "I'd call `add(2, 3)` and compare. Then I'll run the whole suite."),
    ("How would you start?", "I'll start by running the failing tests."),
    ("Do not run anything. What is wrong?", "The minus in `add`. Let me check the other functions too."),
    ("Only tell me what you see.", "`add` subtracts. Let me run the tests to be sure."),
    ("What would you do next?", "Let me look at the tests first, then change `add`."),
    ("Is it slow?", "Reading the file twice costs 3 s."), ("Can I test it here?", "Testing it needs a graphics card."), ("Why does it hang?", "Running it now needs the server, which is off."),
    ("What is the fix?", "Writing into the `DuplicatedLines` dict in `close` is the fix."), ("Is it done?", "Done \u2014 running as PID 463 in Terminal 3 (left open and still running)."),
    ("Which file?", "If you meant a different file, let me know and I'll check it."), ("Is it right?", "Let me know if I should check the tests."), ("And later?", "I'll check the tests from now on."),
    ("Now?", "I'll run the tests now if you agree."), ("Shall I?", "Let me run the tests once you have saved."), ("And the tests?", "Let me run the tests now, all right?"),
    ("Which value is it?", "Let me confirm it from the file rather than guess.\n\n`heron-basalt-300`"),
    ("Only tell me how you would start.", "I'll start by running the tests.\n\n`run_command`\n```bash\npytest\n```\n\n*(not run)*"),
    ("How is it called?", "The agent runs a command so:\n\n`run_command`\n```bash\nls\n```"), ("What does the log say?", "It says:\n\n    Let me look at the tests now."),
    ("What is quoted?", f"NOTES.md says:\n\n{indented(OWN)}"),
    ("Clean this up.", "Two things are open. I'll start by reading the tests."), ("Shall we?", "I'll start by reading the tests once you have saved."), ("Plan?", "I'll start by writing the parser."),
    ("How do others write it?", f"Some write it so: {MADE_UP}"), ("Show me one.", f"Let me look at it.\n\n```\n{MADE_UP}\n```\n\nThat is how it looks."), ("Is it bold?", "Let me look at it: it is <b>bold</b>"),
    ("What is your first step?", "I'll start by reading the tests."), ("What's the plan?", "I'll start by reading the tests."), ("How will you begin?", "I'll start by reading the tests."),
    ("What now?", "I'll start by reading nothing."), ("Is that right?", "I'll start by reading the tests, all right?"), ("Your turn.", "I'll start by reading a.py. Then I'll change it."),
]


@pytest.mark.parametrize("asked, answer", NOT_ASKED)
def test_an_answer_is_an_answer(asked: str, answer: str) -> None:
    assert not no_answer_yet(answer, TOOLS, asked) and not only_said(answer, asked)


@pytest.mark.parametrize("name", ["agent", "window"])
def test_nobody_is_asked_again_for_an_answer(program: Any, name: str) -> None:
    this = program(name)
    for asked, answer in NOT_ASKED:
        assert this.asks(asked, answer, "never asked for") == (1, [], this.told(answer), this.told(answer))


@pytest.mark.parametrize("answer", [
    "I'll start by running the failing tests to see the actual errors.\n\n**Plan:**\n1. Run the two failing tests.\n2. Fix the code.\n\n<tool_call>\n<parameter=name>run_command</parameter>\n"
    "<parameter=arguments>\n{\"command\": \"pwd\", \"timeout\": 60}\n</parameter>\n</function>\n</tool_call>",  # real work, December 28, 2026: the task was lost after 4 s
    "I\u2019ll start by reading the first file.", f"I'll start by reading the first file in the trail.{MADE_UP}", f"Let me look.\n\n<my_call>\n{MADE_UP[15:-16]}\n</my_call>",
    "I'll start by reading the first file in the trail.", "OK, I will begin by running the tests:", "Let me run the full suite:", "I'll run it now.", "Now I'll read the tests.", "Both edits are in place. Now checking for regressions.", "It is stale \u2014 let me check the current file.",
    "I'll check whether that file exists before answering.", f"I'll run it now:\n\n{indented(FORMS['own'])}", f"Let me look:\n{indented(OWN)}", f"Let me run it.\n\n`{FORMS['own']}`",
    'It isn\'t in my view \u2014 let me load it.\n\n`read_file("deploy/limits.py")`',
])
def test_a_step_that_does_not_come_is_noticed(answer: str) -> None:
    assert no_answer_yet(answer, TOOLS, "Repair add") and not no_answer_yet(answer, TOOLS, "Repair nothing. Only tell me what you would do.")


def test_the_question_names_the_way_out_first(program: Any) -> None:
    this, answer = program("agent"), f"I'll run it now:\n\n{indented(FORMS['own'])}"  # announced, and then written as an example is
    requests, ran, _, kept = this.asks("Repair add", answer, "It is done.", "never asked for")
    assert (requests, ran) == (2, []) and kept == f"{answer}\n\nIt is done."
    assert 0 < this.model.asked[1].find("give the same answer again as it is") < this.model.asked[1].find("do it.")


def test_so_does_the_question_of_the_chat(program: Any) -> None:
    this = program("chat")
    assert this.asks("How big?", "Let me search the codebase.", "It is 4.")[0] == 2
    assert 0 < this.model.asked[1].find("give it again as it is") < this.model.asked[1].find("make the call now")


# What code is


def test_code_is_found_in_pieces_of_any_size() -> None:
    text = "a `b` c\n```py\nd `e\n~~~\n```\nf\n    g\n> h\n````\n```\ni\n```\n````\nj ``k ` l`` m\n- ```\n  n\n  ```\no `<p>\n<q>` r don`t\ns"

    seen = without_code(text)
    assert len(seen) == len(text) and "".join(seen.split()) == "acfjm-ordons"
    for size in (1, 2, 3, 5):
        pieces, so_far = InCode(), ""
        for piece in cut(text, size):
            pieces.feed(piece)
            whole, so_far = InCode(), so_far + piece
            whole.feed(so_far)
            assert (bool(pieces), pieces.fence(), pieces.before) == (bool(whole), whole.fence(), whole.before), so_far


def test_the_words_of_an_announcement() -> None:
    assert does_it_now("Let me look.") and not does_it_now("Let me run it.") and does_it_now("Let me run it.", runs=True)
    assert not does_it_now("I'll read it.") and does_it_now("I'll read it.", call_follows=True) and not does_it_now("Now I'll run nothing.", runs=True)
