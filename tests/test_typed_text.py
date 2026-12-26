"""What a person types reaches the model character by character. CPU only."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pytest

from kvlink.os_core.cli import parse_positional_prompt_args
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.typed_text import as_typed, fenced

FUNCTION = '''    @app.route("/")
    @pytest.mark.parametrize("n", [1, 2])
    @functools.wraps(f)
    def index(self, n):
\tif n  ==  1:
\t    return   "one"


        return None'''
TRACEBACK = '''Traceback (most recent call last):
  File "/srv/app/main.py", line 12, in <module>
    run(  x )
    ~~~^^^^^^
ValueError: bad   value'''
YAML = "services:\n  web:\n    image: a/b:1.2\n    ports:\n      - 80:80\n\n  db: {}"
TABLE = "| name  | n |\n|:------|--:|\n| a     | 1 |\n\n\n| b   | 2 |"
DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,4 @@ def f():\n     a = 1\n-    b  = 2\n+    b = 2\n@@ -9 +10 @@\n \tc"
TEXTS = {"function": FUNCTION, "traceback": TRACEBACK, "yaml": YAML, "table": TABLE, "diff": DIFF, "windows": "a:\r\n    b\r\n\r\nc"}
WHOLE = [
    "write to ann@example.com and @types/node",
    "@pytest.mark.slow\n@dataclass\n@app.route(\"/a.b\")\n@x.setter\ndef f(): ...",
    "npm i @scope/pkg.name  @types/react-dom",
    "```\n@src/main.py\n  x\n```\n  after",
    "~~~sh\ncat @src/main.py",
    "a|@src/main.py|b and (@src/main.py)",
    "-flag   -py\t\ttab",
]


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    ws, st = tmp_path / "ws", tmp_path / "st"
    (ws / "src").mkdir(parents=True)
    (ws / "src/main.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "notes.md").write_text("Some notes.\n", encoding="utf-8")
    adapter = OpenAIFallbackAdapter()
    sent: list[str] = []

    def answer(model_id, messages, *a, **kw):
        sent.append(messages[-1]["content"])
        yield {"type": "content", "delta": "Yes."}
        yield {"type": "done", "finish_reason": "stop"}

    monkeypatch.setattr(adapter, "stream_completion", answer)
    monkeypatch.setattr(adapter, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m"})
    kernel = StudioKernel(ws, adapter=adapter, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
    kernel.sent = sent  # type: ignore[attr-defined]
    yield kernel
    kernel.close()


def say(k: StudioKernel, text: str, mode: str = "kv_os") -> tuple[str, list[dict]]:
    """What stands under the heading of the request, and what the page is told."""
    k.sent.clear()  # type: ignore[attr-defined]
    told = [d for e, d in k.stream_chat(text, enable_tools=False, context_mode=mode)]
    sent = k.sent[0] if k.sent else ""  # type: ignore[attr-defined]
    actions = [a for d in told if isinstance(d, dict) for a in d.get("actions") or []]
    return sent.rpartition("### USER REQUEST\n")[2], actions


def files(k: StudioKernel) -> set[str]:
    return {b["file"] for b in k.active_bricks if b.get("file")}


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
@pytest.mark.parametrize("what", TEXTS)
def test_code_arrives_as_it_was_typed(k: StudioKernel, what: str, mode: str) -> None:
    text = f"What is wrong here?\n\n{TEXTS[what]}\n\nAnd  why?"
    assert say(k, text, mode) == (text, [])
    assert say(k, TEXTS[what], mode) == (TEXTS[what], [])  # the first line keeps its indentation
    assert TEXTS[what] in k.threads[k.active_thread_id]["turns"][-1]["user"]


def test_the_conversation_so_far_keeps_its_lines_too(k: StudioKernel) -> None:
    say(k, FUNCTION)
    k.sent.clear()  # type: ignore[attr-defined]
    list(k.stream_chat("Go on.", enable_tools=False, context_mode="kv_os"))
    assert FUNCTION in "".join(k.sent)  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", WHOLE)
def test_an_at_sign_in_code_is_only_text(k: StudioKernel, text: str) -> None:
    sent, actions = say(k, text)
    assert sent == text and files(k) == set() and [a for a in actions if "scope/pkg" not in a["target"]] == []


@pytest.mark.parametrize(
    ("text", "left"),
    [
        ("Explain @src/main.py to me", "Explain src/main.py to me"),
        ("Explain @src/main.py", "Explain src/main.py"),
        ("@src/main.py explain", "src/main.py explain"),
        ("Look at @src/main.py, then:\n    a  =  1\n", "Look at src/main.py, then:\n    a  =  1"),
        ("What is in @src/main.py?", "What is in src/main.py?"),
        ("Read\n  @src/main.py  now\n\tx", "Read\n  src/main.py  now\n\tx"),
        ("One\n@src/main.py\nTwo", "One\nsrc/main.py\nTwo"),
        ("@src/main.py\n    a = 1", "src/main.py\n    a = 1"),
    ],
)
def test_a_mounted_file_keeps_its_name_and_loses_only_the_sign(k: StudioKernel, text: str, left: str) -> None:
    sent, actions = say(k, text)
    assert sent == left and files(k) == {"src/main.py"} and [(a["target"], a["ok"]) for a in actions] == [("src/main.py", True)]


def test_a_file_that_is_not_there_is_named_and_stays(k: StudioKernel) -> None:
    sent, actions = say(k, "Compare @src/main.py @src/gone.py  and @notes.md")
    assert sent == "Compare src/main.py @src/gone.py  and notes.md" and files(k) == {"src/main.py", "notes.md"}
    assert [(a["target"], a["ok"]) for a in actions] == [("src/main.py", True), ("src/gone.py", False), ("notes.md", True)]


def test_a_name_with_blanks_goes_in_quotes(k: StudioKernel) -> None:
    (k.workspace_root / "my plan.md").write_text("Plan.\n", encoding="utf-8")
    sent, actions = say(k, 'Explain @"my plan.md", please. And @"no plan.md"')
    assert sent == 'Explain "my plan.md", please. And @"no plan.md"' and files(k) == {"my plan.md"}
    assert [(a["target"], a["ok"]) for a in actions] == [("my plan.md", True), ("no plan.md", False)]
    assert say(k, 'var a = @"C:\\temp\\x y.txt";') == ('var a = @"C:\\temp\\x y.txt";', [])


def test_a_hidden_file_is_not_loaded_and_the_page_says_so(k: StudioKernel) -> None:
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": "src/main.py", "mode": "deny"}]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    sent, actions = say(k, "Explain @src/main.py to me")
    assert sent == "Explain @src/main.py to me" and files(k) == set() and [a["ok"] for a in actions] == [False]


@pytest.mark.parametrize("text", ["@src/main.py", "@src/main.py, @notes.md\n", '@"src/main.py"'])
def test_files_alone_are_loaded_and_nothing_is_asked(k: StudioKernel, text: str) -> None:
    _, actions = say(k, text)
    assert k.sent == [] and "src/main.py" in files(k) and all(a["ok"] for a in actions)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("typed", "refs", "text"),
    [
        (["@a.py", "what is this?"], ["a.py"], "what is this?"),
        (["Explain", "@a.py", "to", "me"], ["a.py"], "Explain a.py to me"),
        (["Compare", "@a.py", "@my plan.md"], ["a.py", "my plan.md"], 'Compare a.py "my plan.md"'),
        (["Explain @a.py to me"], [], "Explain @a.py to me"),
    ],
)
def test_in_the_terminal_a_file_inside_a_sentence_keeps_its_name(typed: list[str], refs: list[str], text: str) -> None:
    assert parse_positional_prompt_args(typed) == (refs, text)


@pytest.mark.parametrize(
    ("typed", "refs", "text"),
    [
        (["@a.py Which port?"], ["a.py"], "Which port?"),
        (["@a.py\nWhich port?\nAnd why?"], ["a.py"], "Which port?\nAnd why?"),
        (["@my plan.md What next?"], ["my plan.md"], "What next?"),
        (["@my plan.md"], ["my plan.md"], ""),
        (["Look at", "@a.py and tell me"], ["a.py"], "Look at a.py and tell me"),
        (["@gone.py Which port?"], ["gone.py Which port?"], ""),
    ],
)
def test_in_the_terminal_a_file_and_a_question_in_one_argument(typed: list[str], refs: list[str], text: str) -> None:
    assert parse_positional_prompt_args(typed, {"a.py", "my plan.md", "my"}.__contains__) == (refs, text)


def test_what_stands_behind_a_command_keeps_its_lines(k: StudioKernel) -> None:
    k.mount_file("src/main.py")
    sent, actions = say(k, f"/unmount src/main.py\n{FUNCTION}")
    assert sent == FUNCTION and actions[0]["ok"] and files(k) == set()
    k.mount_file("src/main.py")
    assert say(k, f"/unmount src/main.py  and then\n{YAML}")[0] == f"and then\n{YAML}"


def test_fences_and_ends() -> None:
    assert as_typed("\n  \n    a\n  b \n\n") == "    a\n  b" and as_typed(None) == "" and as_typed(" \n ") == ""
    text = "a\n```py\nb\n~~~\n```\nc\n````\nd\n```\ne"
    assert [text[a:b] for a, b in fenced(text)] == ["```py\nb\n~~~\n```", "````\nd\n```\ne"]


@pytest.mark.parametrize("page", ["studio/shell.js", "studio_v2/app.js"])
def test_the_pages_send_the_first_line_with_its_indentation(page: str) -> None:
    source = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
    line = next(li for li in source.split("\n") if re.match(r"\s*const msg = String\((explicitMsg|input)", li))
    assert ".trim()" not in line and ".trimEnd()" in line


@pytest.mark.parametrize("page", ["studio/shell.js", "studio_v2/app.js"])
def test_the_pages_say_when_a_file_could_not_be_loaded(page: str) -> None:
    source = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
    part = source[source.index("inline_commands"):][:500]
    assert "a.ok" in part and "a.error" in part and ("failed" in part or "Could not load" in part)
