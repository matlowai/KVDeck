"""A server that reads tool calls out of the text also finds those that a model only quotes. They are text again, and nobody runs them; real ones run.

Two streams that Flare really sent (December 28, 2026: `touch did_it_a`, quoted out of a file, came as a call), and others in the same form, replayed
through the real adapters into the coding agent, the chat of the page and the window of `kvdeck chat`. No network, no GPU."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter, OpenRouterAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.chat_stream import ChatStream
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter

from test_agent_native_tools import say, sse
from test_refused_call import answers

SAME = "<function=run_command>\n<parameter=command>touch did_it_a</parameter>\n</function>"
REAL: dict[str, list[Any]] = json.loads((Path(__file__).parent / "fixtures" / "calls_read_out_of_quotations.json").read_text(encoding="utf-8"))
SIZES = (0, 1, 3, 17)


def call(command: str = "touch did_it_a", at: int = 0, name: str = "run_command", **more: Any) -> dict[str, Any]:
    return {"index": at, "id": f"c{at}", "type": "function", "function": {"name": name, "arguments": json.dumps({"command": command})}, **more}


def stream(parts: list[Any], size: int = 0, finish: str = "tool_calls") -> list[bytes]:
    """Texts and calls in their order. Texts in pieces of that size; 0: as they are. A call's name comes first and its arguments behind it."""
    deltas: list[dict[str, Any]] = []
    for part in joined(parts) if size else parts:
        if isinstance(part, str):
            deltas += [] if not part else [{"content": part[i : i + (size or len(part))]} for i in range(0, len(part), size or len(part))]
        else:
            fn = part["function"]
            deltas.append({"tool_calls": [{**part, "function": {**fn, "arguments": ""}} if "name" in fn else part]})
            if "name" in fn and fn["arguments"]:
                deltas.append({"tool_calls": [{"index": part["index"], "function": {"arguments": fn["arguments"]}}]})
    return sse(*deltas, finish=finish)


def joined(parts: list[Any]) -> list[Any]:
    out: list[Any] = []
    for part in parts:
        if isinstance(part, str) and out and isinstance(out[-1], str):
            out[-1] += part
        else:
            out.append(part)
    return out


def whole(parts: list[Any], front: str = "") -> str:
    """What the model had written, with the only call of these parts in the spelling of the file."""
    at = next(i for i, p in enumerate(parts) if not isinstance(p, str))
    return "".join([*parts[:at], SAME.replace("\n", "\n" + front), *(p for p in parts[at:] if isinstance(p, str))])


class Server(OpenAIFallbackAdapter):
    def health(self) -> dict[str, Any]:
        return {"live": True, "model_id": "m"}


def openai() -> OpenAIFallbackAdapter:
    return Server(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576)


ADAPTERS = {
    "flare": lambda: HeliosAdapter(base_url="http://unused.invalid"), "another server": openai, "llama.cpp": lambda: LlamaCppAdapter(base_url="http://unused.invalid"),
    "openrouter": lambda: OpenRouterAdapter("https://openrouter.ai/api", "k", "m"),
}


def told(monkeypatch: pytest.MonkeyPatch, reply: list[bytes], adapter: str = "another server") -> tuple[str, list[Any], str]:
    """What an adapter gives out: the text, the commands of the calls, and the reason for the end."""
    this = ADAPTERS[adapter]()
    answers(this, [reply], monkeypatch)
    monkeypatch.setattr("kvlink.studio.llama_adapter.stopping.urlopen", lambda req, timeout: __import__("urllib.request").request.urlopen(req))
    monkeypatch.setattr(OpenAIFallbackAdapter, "_open", lambda self, req, timeout: __import__("urllib.request").request.urlopen(req))
    events = list(this.stream_completion(model_id="m", messages=[{"role": "user", "content": "x"}]))
    calls = [c["arguments"].get("command") for e in events if e["type"] == "tool_calls" for c in e["tool_calls"]]
    return "".join(e["delta"] for e in events if e["type"] == "content"), calls, events[-1]["finish_reason"]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("name", REAL)
def test_what_the_server_took_for_a_call_is_text_in_every_adapter(monkeypatch: Any, adapter: str, name: str) -> None:
    for size in SIZES:
        assert told(monkeypatch, stream(REAL[name], size), adapter) == (whole(REAL[name], "    "), [], "stop")


def test_what_openai_itself_sends_is_left_alone(monkeypatch: Any) -> None:
    """Its models write their calls into a channel of their own."""
    lines = stream(REAL["indented"])
    assert list(ChatStream(lines, own_channel=True)) == [json.loads(x[5:]) for x in lines if x.startswith(b"data: {")]
    monkeypatch.setitem(ADAPTERS, "openai", lambda: OpenAIFallbackAdapter(base_url="https://api.openai.com", api_key="k", default_model="gpt-5"))
    assert told(monkeypatch, lines, "openai")[1:] == (["touch did_it_a"], "tool_calls")


# What is quoted: text, call, text; and the beginning of each line of the call

QUOTED = {
    # a file that has a block of its own, shown whole in a block: its ``` ends the one around it, and the next line is ``` again
    "a file with a block": ("Here:\n\n```markdown\n# Old\n\nIt wrote:\n\n```\n", "\n```\n\nIt ran.\n```\n\nThat is all.", ""), "code with a block in its words": ("```python\ndef f():\n    \"\"\"Like\n```\n", "\n```\n    \"\"\"\n```", ""),
    "a file with a block of ~": ("~~~md\nIt wrote:\n~~~\n", "\n~~~\nIt ran.\n~~~\nSo.", ""), "a file with a block, behind an empty line": ("```markdown\nIt wrote:\n```\n\n", "\n\n```\nIt ran.\n```", ""),
    "a block": ("So:\n\n```\n", "\n```\n\nThat is all.", ""), "a block with a language": ("So:\n```xml\n", "\n```\nThat is all.", ""), "a block of ~": ("So:\n~~~\n", "\n~~~\nIt ran.", ""),
    "a block that ends the answer": ("So:\n\n```\n", "\n```", ""), "a block that nobody closes": ("So:\n\n```\n", "", ""), "a block in a block": ("So:\n````md\n```\n", "\n```\n````", ""),
    "nothing but a block": ("```\n", "\n```", ""), "a block in a list": ("- So:\n  ```\n  ", "\n  ```\n- More.", "  "), "a block with words before it": ("```\n$ cat log\nold: ", "\n```", ""),
    "a README that holds a block": ("Here:\n\n```markdown\n# Use\n\n```bash\nls\n```\n\nOld:\n\n", "\n\nIt ran.\n```\n\nThat is all.", ""), "its inner block": ("```markdown\n# Use\n\n```xml\n", "\n```\n\nIt ran.\n```", ""),
    "a block behind a README": ("```markdown\n# Use\n\n```bash\nls\n```\n\nThat is all.\n```\n\nOld:\n\n```\n", "\n```\n\nIt ran.", ""), "indented, and nothing in front": ("    ", "\n\nThat is all.", "    "), "behind >, and nothing in front": ("> ", "\n\nThat is all.", "> "),
    "indented": ("So:\n\n    ", "\n\nThat is all.", "    "), "indented at the end": ("So:\n\n    ", "", "    "), "a tab": ("So:\n\n\t", "\n\nThat is all.", "\t"),
    "behind >": ("So:\n\n> ", "\n\nThat is all.", "> "), "behind > at the end": ("So:\n> ", "", "> "), "behind > in words": ("So:\n\n> Old: ", " was run.", "> "), "indented, in words": ("So:\n\n    old: ", " was run.", "    "),
}
ON_A_LINE = {"backticks right behind a letter": ("In the`", "` there."), "backticks in a language without spaces": ("\u6587\u4ef6\u91cc\u5199\u7684\u662f`", "`\uff0c\u5982\u6b64\u3002"), "backticks": ("It is `", "` there."), "backticks at the end": ("It is `", "`"), "two backticks": ("It is ``", "`` there."), "backticks, nothing behind": ("It is `", ""),
             "in words between backticks": ("It is `old: ", " and so on` there."), "backticks behind others": ("The `a.py` has (`", "`)."), "words behind it on the line": ("It is `x ", "`"), "backticks, and nothing in front": ("`", "` is it.")}


def quoted(how: str) -> tuple[list[Any], str]:
    if how in QUOTED:
        before, after, front = QUOTED[how]
        return [before, call(), after], before + SAME.replace("\n", "\n" + front) + after
    before, after = ON_A_LINE[how]
    return [before, call(), after], before + SAME.replace("\n", "") + after


@pytest.mark.parametrize("how", [*QUOTED, *ON_A_LINE])
def test_each_way_of_quoting(monkeypatch: Any, how: str) -> None:
    parts, text = quoted(how)
    for size in SIZES:
        assert told(monkeypatch, stream(parts, size)) == (text, [], "stop"), size


# What runs


@pytest.mark.parametrize("before, after", [
    ("", ""), ("Let me run it.", ""), ("Let me run it:\n\n", ""), ("I changed `a.py`.", ""), ("So:\n```\nx = 1\n```", ""), ("So:\n\n```\nx = 1\n```\n\nI run it.", ""), ("So:\n\n    x = 1\n\nI run it.", ""),
    ("> It fails.\n\nI run it.", ""), ("```markdown\n# Use\n\n```bash\nls\n```\n\nThat is all.\n```\n\nI run it.", ""), ("The file has an unclosed `<div> tag.\n\nI fix it:\n", ""), ("I don`t know it.", ""),
    # as Qwen4 writes it: right behind the last word. The first two are real, with backticks that nobody can count
    ("Now the column comment target needs the db-qualified table name (`db.\\`order\\``) not just the table alias. Let me check the expected output and fix.", ""),
    ("The postgres column case still shows `db` instead of `db.\\`order\\``. The `parts` dict uses `this.args.get(\"table\")` but the Column's table arg holds `order`. Let me debug the column parts.", ""),
    ("The name is `db.\\`order\\``", ""), ("I do this:\n- the code\n    - and then the tests.", ""), ("It says:\n\n> Run the tests first.", ""),
    # a block whose end was forgotten: so a real reply has it in its thinking
    ("So:\n```python\nx = 1\n\n```python\nx = 2\n```\n\nI run it.", ""), ("So:\n```\nx = 1\n\nI run it.", ""),
    # other models note something and then answer, or go on speaking
    ("", "It is noted."), ("I note it.", "\n\nIt is noted."), ("A slip ` here.", "\n\nIt is `noted`."), ("It is `x ", "`` y\nand so on"), ("I run it.", " `a.py` is next."),
    # right behind a block that is over: the next line is no ```
    ("So:\n```\nx = 1\n```\n", ""), ("So:\n```\nx = 1\n```\n\n", ""), ("So:\n```\nx = 1\n```\n", "\n\nIt is `noted`."),
])
def test_a_real_call_runs(monkeypatch: Any, before: str, after: str) -> None:
    for size in SIZES:
        assert told(monkeypatch, stream([before, call(), after], size)) == (before + after, ["touch did_it_a"], "tool_calls"), size


def thinking(thought: str, *parts: Any, size: int = 0) -> list[bytes]:
    return sse(*({"reasoning_content": thought[i : i + (size or len(thought))]} for i in range(0, len(thought), size or len(thought))))[:-3] + stream(list(parts), size)


def test_a_call_that_the_server_has_found_in_the_thinking(monkeypatch: Any) -> None:
    """Flare ends the thinking there, and the rest of it comes as text."""
    for size in SIZES:
        for front, before, after in (("", "The notes say:\n```\n", "\n```\nI only quote it.\nIt says so."), ("    ", "The notes say:\n\n    ", "\n\nI only quote it."), ("", "It is `", "`. So.")):
            text = SAME.replace("\n", "\n" + front if before[-1] != "`" else "")
            assert told(monkeypatch, thinking(before, call(), after, size=size)) == (text + after, [], "stop")
            assert told(monkeypatch, thinking(before, call(), after, "\n", call("ls", 1), size=size))[1] == ["ls"], "what it goes on with is known"
        for before in ("I run it.", "I look at:\n```python\nx = 1\n\nThen I run it.", "It is `x, so I run it.", "So:\n\n- a\n    - b", "It says:\n```\n"):
            assert told(monkeypatch, thinking(before, "I run it.", call(), size=size)) == ("I run it.", ["touch did_it_a"], "tool_calls"), "the answer begins anew"
            assert before.endswith("```\n") or told(monkeypatch, thinking(before, call("a"), "And:\n", call("b", 1), size=size))[1] == ["a", "b"]
            assert before.endswith("```\n") or told(monkeypatch, thinking(before, call(), "It is noted.", size=size)) == ("It is noted.", ["touch did_it_a"], "tool_calls")


def test_several_in_one_reply(monkeypatch: Any) -> None:
    a, b, c = call("a"), call("b", 1), call("c", 2)
    written = lambda command: SAME.replace("touch did_it_a", command)  # noqa: E731
    for parts, text, runs in (
        (["So:\n```\n", a, "\n```\nI run it.", b], f"So:\n```\n{written('a')}\n```\nI run it.", ["b"]), (["I run it.", a, "\n\nIt said:\n\n    ", b, "\n\nSo."], "I run it.\n\nIt said:\n\n    " + written("b").replace("\n", "\n    ") + "\n\nSo.", ["a"]),
        (["So:\n```\n", a, b, "\n```"], f"So:\n```\n{written('a')}\n{written('b')}\n```", []), (["So:\n```\n", a, "\n\n", b, "\n```\n", c], f"So:\n```\n{written('a')}\n\n{written('b')}\n```\n", ["c"]),
        (["So:\n\n    ", a, b, "\n\nThat."], "So:\n\n    " + f"{written('a')}\n{written('b')}".replace("\n", "\n    ") + "\n\nThat.", []),
        (["So:\n```\n", a, b], f"So:\n```\n{written('a')}", ["b"]), (["So:\n\n    ", a, b], "So:\n\n    " + written("a").replace("\n", "\n    "), ["b"]),  # nothing between them: a real one stands so
        (["- One.\n    - Two.", a, b], "- One.\n    - Two.", ["a", "b"]), (["It is `x ", a, " and ", b, "`."], f"It is `x {written('a')} and {written('b')}`.".replace(">\n<", "><"), []),
        (["So:\n```\n", a, "\n```\n", {**b, "index": 0}], f"So:\n```\n{written('a')}\n```\n", ["b"]),  # a server that gives each call the same number
    ):
        for size in SIZES:
            assert told(monkeypatch, stream(parts, size)) == (text, runs, "tool_calls" if runs else "stop"), (parts, size)


@pytest.mark.parametrize("arguments, inside", [
    ('{"path": "a.py", "limit": 3, "deep": true, "in": ["\u00fc"]}', "<parameter=path>a.py</parameter>\n<parameter=limit>3</parameter>\n<parameter=deep>true</parameter>\n<parameter=in>[\"\u00fc\"]</parameter>\n"),
    ('{"command": "echo `date`\\nls"}', "<parameter=command>echo `date`\nls</parameter>\n"), ('{"command": "x\\n```\\ny"}', "<parameter=command>x\n```\ny</parameter>\n"), ("{}", ""), ("", ""), ('{"command": "touch', '{"command": "touch\n'), ('["a"]', '["a"]\n'),
])
def test_how_it_is_written(monkeypatch: Any, arguments: str, inside: str) -> None:
    one = {**call(), "function": {"name": "f", "arguments": arguments}}
    for before, front, after in (("So:\n```\n", "", "\n```"), ("So:\n\n    ", "    ", "\n\nThat."), ("So:\n\n> ", "> ", "\n\nThat.")):
        text = before + f"<function=f>\n{inside}</function>".replace("\n", "\n" + front) + after
        assert told(monkeypatch, stream([before, one, after, call("ls", 1)])) == (text, ["ls"], "tool_calls"), "what is in it does not open or close anything"
    assert told(monkeypatch, stream(["So:\n```", call(), "\n```"])) == (f"So:\n```\n{SAME}\n```", [], "stop"), "the server has kept the end of the line"


def test_a_server_that_gives_each_piece_of_a_call_a_new_id(monkeypatch: Any) -> None:
    pieces = [{"index": 0, "id": f"c{n}", "function": f} for n, f in enumerate(({"name": "run_command", "arguments": ""}, {"arguments": '{"command": "touch '}, {"arguments": 'did_it_a"}'}))]
    assert told(monkeypatch, stream(["So:\n```\n", *pieces, "\n```\nIt ran."])) == (f"So:\n```\n{SAME}\n```\nIt ran.", [], "stop")


def test_a_reply_that_breaks_off_loses_no_word(monkeypatch: Any) -> None:
    for parts in (["It is `x ", call(), " and"], ["So:\n```\n", call()]):
        events = [e for e in ChatStream(stream(parts)[:-3])]
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events)
        assert text == (parts[0] + (parts[2] if len(parts) > 2 else SAME))


def test_a_call_whose_arguments_come_behind_other_text(monkeypatch: Any) -> None:
    name, arguments = ({"index": 0, **p} for p in ({"id": "c0", "function": {"name": "run_command", "arguments": ""}}, {"function": {"arguments": '{"command": "ls"}'}}))
    assert told(monkeypatch, stream(["It is `x, so I run it.", name, "\n", arguments])) == ("It is `x, so I run it.\n", ["ls"], "tool_calls")


def test_text_comes_as_soon_as_it_can(monkeypatch: Any) -> None:
    seen = [e["choices"][0]["delta"].get("content") for e in ChatStream(stream(["So:\n```\n", call(), "\n", "```", "\nMore"])) if e["choices"]]
    assert [s for s in seen if s] == ["So:\n```\n", SAME, "\n", "```", "\nMore"]
    lines = iter(stream(["It is `x ", call(), " and", "\nso", " it", " goes", " on"]))
    assert next(e for e in ChatStream(lines) if e["choices"] and e["choices"][0]["delta"].get("content") == "\nso") and b" it" in next(lines), "the end of the line says that it was a slip"


# In the three programs


class Program:
    def __init__(self, folder: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        self.name, self.patch, self.adapter = name, monkeypatch, ADAPTERS["flare" if name.endswith("flare") else "another server"]()
        (folder / "ws").mkdir()
        (folder / "ws" / "a.py").write_text("LABEL = 'real-7'\n")
        self.ws, self.window = folder / "ws", name.startswith("window")
        self.tool = "bash" if self.window else "read_workspace_file" if name == "chat" else "run_command"  # one that is there
        self.runs: Any = (
            KVOSRuntime(folder / "ws", self.adapter, offline=True, enable_time_machine=False, state_dir=folder / "state") if self.window
            else StudioKernel(workspace_root=folder / "ws", adapter=self.adapter, state_dir=folder / "state"))

    def asks(self, *replies: list[bytes]) -> tuple[int, list[str], str, str]:
        """How often the model was asked, the tools that ran, what the person read and what was kept."""
        self.sent = answers(self.adapter, [self.told(r) for r in replies], self.patch)
        if self.window:
            events = [(e["type"], e) for e in self.runs.run_agent_loop("What does NOTES.md say?")]
            kept = self.runs.conversation._nodes()[-1].assistant_text
        elif self.name.startswith("chat"):
            events = list(self.runs.stream_chat("What does NOTES.md say?", thread_id="t"))
            kept = self.runs.threads["t"]["turns"][-1]["assistant"]
        else:
            mode = "legacy" if "legacy" in self.name else "kv_os"
            events = list(CodingAgentRunner(self.runs, mode=mode, model_id="m", auto_approve_writes=True, auto_approve_commands=True).run("What does NOTES.md say?"))
            kept = events[-1][1]["final_text"]
            assert events[-1][1]["ok"] and not events[-1][1]["failure_reason"]
        again = [p for n, p in events if n == "tool_parse_error"]
        assert not [n for n, _ in events if n in ("parse_error_r4", "error")] and [p["will_retry"] for p in again] == [True] * (len(self.sent) - 1 if self.name.startswith("agent") and again else 0), "nobody hears of it"
        return len(self.sent), [str(p.get("tool") or p.get("name")) for n, p in events if n == "tool_call"], "".join(str(p["delta"]) for n, p in events if n in ("token", "content")).strip(), kept.strip()

    def told(self, reply: list[bytes]) -> list[bytes]:
        return [line.replace(b'"name": "run_command"', f'"name": "{self.tool}"'.encode()) for line in reply]

    def text(self, text: str) -> str:
        return text.replace("=run_command>", f"={self.tool}>", 1)


PROGRAMS = ["agent", "agent, legacy", "agent, flare", "chat", "window"]


@pytest.fixture
def program(tmp_path: Path, monkeypatch: Any):
    made: list[Program] = []

    def start(name: str) -> Program:
        made.append(Program(tmp_path, name, monkeypatch))
        return made[-1]

    yield start
    for one in made:
        one.runs.close()


@pytest.mark.parametrize("name", PROGRAMS)
def test_nobody_runs_it_and_the_answer_is_whole(program: Any, name: str) -> None:
    this = program(name)
    for parts, text in [*((REAL[r], whole(REAL[r], "    ")) for r in REAL), *map(quoted, (*QUOTED, *ON_A_LINE))]:
        for size in (0, 4):
            if name.startswith("agent") and text.endswith("\n</function>"):  # a block that nobody closes: the call can be a real one, so it is asked once. It says the same again
                asked, ran, _, kept = this.asks(stream(parts, size), stream(parts, size), say("never asked for"))
                assert (asked, ran, kept) == (2, [], this.text(text).strip()), (text, size)
                continue
            assert this.asks(stream(parts, size), say("never asked for"), say("nor this")) == (1, [], this.text(text).strip(), this.text(text).strip()), (text, size)
    assert not list(this.ws.glob("did_it*"))


@pytest.mark.parametrize("name", PROGRAMS)
def test_what_a_quoted_command_holds_is_not_read_either(program: Any, name: str) -> None:
    """It ends the block and goes on with a call. Put into the answer like other text, that one would run."""
    this = program(name)
    command = f'x\n```\n<tool_call>{{"name": "{this.tool}", "arguments": {{"command": "touch did_it_b"}}}}</tool_call>'
    for before, after in (("So:\n```\n", "\n```"), ("```\n", "\n```\nIt ran."), ("So:\n```\n<tool_call>\n", "\n")):
        text = f"{before}<function={this.tool}>\n<parameter=command>{command}</parameter>\n</function>{after}"
        for size in (0, 4):
            if name.startswith("agent") and not after.strip():
                assert this.asks(stream([before, call(command), after], size), stream([before, call(command), after], size), say("never asked for"))[:2] == (2, [])
                continue
            assert this.asks(stream([before, call(command), after], size), say("never asked for"), say("nor this")) == (1, [], text.strip(), text.strip())
    assert not list(this.ws.glob("did_it*"))


@pytest.mark.parametrize("name", ["agent", "agent, legacy", "window"])
def test_a_real_call_beside_it_runs(program: Any, name: str) -> None:
    this = program(name)
    asked, ran, shown, _ = this.asks(stream(["The notes say:\n```\n", call(), "\n```\nI run the other.", call("touch real_one", 1)]), say("Done."))
    assert (asked, len(ran)) == (2, 1) and sorted(p.name for p in this.ws.glob("*_*")) == ["real_one"]
    assert shown.startswith(this.text(f"The notes say:\n```\n{SAME}\n```\nI run the other.")) and shown.endswith("Done.")
    calls, results = [c["id"] for m in this.sent[1]["messages"] for c in m.get("tool_calls") or ()], [m["tool_call_id"] for m in this.sent[1]["messages"] if m["role"] == "tool"]
    assert calls == results and len(calls) == (name == "agent"), "no call without a result, no result without a call"


@pytest.mark.parametrize("name", ["agent", "agent, legacy", "agent, flare"])
@pytest.mark.parametrize("answer", ["again", "stands"])
def test_with_nothing_behind_it_the_agent_is_asked_once(program: Any, name: str, answer: str) -> None:
    """The model has forgotten to close a block, and then makes a real call. It counted as quoted, and the run ended as if all was done."""
    this = program(name)
    this.sent = answers(this.adapter, [stream(["Like this:\n```python\nx = 1\n\nNow the tests.\n", call("touch real_one")]), *(
        [stream([call("touch real_one")]), say("Done.")] if answer == "again" else [say("That is all."), say("never asked for")])], this.patch)
    events = list(CodingAgentRunner(this.runs, mode="legacy" if "legacy" in name else "kv_os", model_id="m", auto_approve_writes=True, auto_approve_commands=True).run("Go on"))
    assert (len(this.sent), (this.ws / "real_one").exists()) == ((3, True) if answer == "again" else (2, False)) and events[-1][1]["ok"]
    assert "If you meant to do it now, do it" in json.dumps(this.sent[1]["messages"])


@pytest.mark.parametrize("name", PROGRAMS)
def test_a_real_call_alone_runs_in_all_programs(program: Any, name: str) -> None:
    this = program(name)
    assert this.asks(stream(["I do this:\n- the code\n    - and then the tests.", call("touch real_one")]), say("Done."))[:2] == (2, [this.tool])
    assert name.startswith("chat") or (this.ws / "real_one").exists()


@pytest.mark.parametrize("name", ["chat", "window"])
def test_the_next_question_finds_it_in_the_conversation(program: Any, name: str) -> None:
    this = program(name)
    text = this.text(whole(REAL["indented"], "    "))
    this.asks(stream(REAL["indented"]))
    this.asks(say("Yes."))
    sent = this.sent[0]["messages"]
    assert text in "\n".join(str(m["content"]) for m in sent) and not [m for m in sent if m["role"] == "tool" or m.get("tool_calls")]
