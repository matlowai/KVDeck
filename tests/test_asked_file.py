"""The loaded files that a question points at go along once more, as text right before the question (`kvlink.studio.asked_file`).

CPU only. The real kernel, the real coding agent and the real `kvdeck chat` speak over HTTP to a pretended server that says for every
question which files stood in front of it, what the message said, and how much of it the server had to read.
"""
from __future__ import annotations

import functools
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import after_edit, asked_file
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.asked_file import Along, File, around, fitting, meant, named, pointed_at, section, words_of
from kvlink.studio.full_card import named_in
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import NAMES, Server, as_pieces, brick, deny, edit, k, quiet, run_of, server, setting, text_of  # noqa: F401 (fixtures)
from test_os_after_edit import rt  # noqa: F401 (fixture)
from test_os_brick_fronts import A, B, C, NAMES as MODULES, runtime, serve, ws  # noqa: F401 (fixtures)

HEAD = "### THE TEXT THAT THE REQUEST IS ABOUT\n"


def ask(k: StudioKernel, question: str, **more: Any) -> dict:
    """The receipt of the answer."""
    events = list(k.stream_chat(question, **{"enable_tools": False, "context_mode": "kv_os", "allow_native_bricks": True, **more}))
    assert not [e for e in events if e[0] == "error"], events
    return next(d for n, d in events if n == "done")["turn"]["receipt"]


def beside(said: str) -> list[str]:
    """The files whose text stands right before the question."""
    block = said.partition(HEAD)[2].partition("### USER REQUEST\n")[0]
    return re.findall(r"^#+ FILE: (\S+)$", block, re.M)


def without(said: str) -> str:
    """The same request without that text."""
    front, _, rest = said.partition(HEAD)
    return front + "### USER REQUEST\n" + rest.partition("### USER REQUEST\n")[2] if rest else said


def off(k: StudioKernel) -> None:
    k.update_studio_config({asked_file.SETTING: "off"})


def refuse(monkeypatch: pytest.MonkeyPatch, no: Callable[[bool], bool], calls: Any = ()) -> list[tuple[bool, int]]:
    """The server has no room for a request if `no(whether it has the text)`. The first ones that it lets in are answered with these `calls` of tools.
    For each request: whether it had the text, and how many stored files."""
    real, sent, left = HeliosAdapter.stream_completion, [], list(calls)

    def stream(self: Any, *a: Any, **kw: Any) -> Iterator[dict]:
        sent.append((HEAD in str(kw["messages"]).replace("\\n", "\n"), len(kw.get("brick_ids") or ())))
        if no(sent[-1][0]):
            raise ServerBusyError()
        if not left:
            yield from real(self, *a, **kw)
            return
        name, args = left.pop(0)
        yield {"type": "content", "delta": "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"}
        yield {"type": "done", "finish_reason": "stop"}

    monkeypatch.setattr(HeliosAdapter, "stream_completion", functools.update_wrapper(stream, real))
    return sent


def times(n: int) -> Callable[[bool], bool]:
    """No to so many requests, whatever is in them. One with the text does not count."""
    left = [n]

    def no(with_text: bool) -> bool:
        left[0] -= not with_text
        return with_text or left[0] >= 0

    return no


# --- which files -----------------------------------------------------------------------------------


@pytest.mark.parametrize("question, words", [
    ("What is the value of `RETRY_LIMIT` in `src/net.py`? Give only the value.", ["RETRY_LIMIT"]),
    ("In which loaded file does it have the value heron-quartz-421?", ["heron-quartz-421"]),
    ('Where does "Invalid value for" come from, in `clip()` or in parseArgs?', ["Invalid value for", "clip", "parseArgs"]),
    ("What does client.retry_limit do?", ["client.retry_limit", "retry_limit"]),
    ("Give me 5 ideas in 2 sentences without functions that should happen.", []),
    ("Which one listens on port 8080?", ["8080"]),
    ("See docs/foo_bar/x_1.md and net.py", []),
    ('Is it safe? Answer "yes" or "no", in at most 150 words.', []),
    ("Write an issue about the error 404, in 1.5 pages, 3-4 points.", []),
    ("What do `yes`, `404` and `run` do?", ["yes", "404", "run"]),
    ('Where are "not found", "maxRetries", "clip()", "404" and "8080"?', ["not found", "maxRetries", "clip", "8080"]),
    ("Was macht „close“ hier, und “retry_all”?", ["retry_all"]),
    ("", []),
])
def test_the_words_of_a_question(question: str, words: list[str]) -> None:
    assert words_of(question, ["src/net.py"]) == words


def files(**texts: str) -> list[File]:
    return [File(n, f"src/{n}.py", t) for n, t in texts.items()]


def picked(question: str, some: list[File], most: int = 99) -> list[str]:
    return [f.id for f in pointed_at(question, some, lambda go: len(go) <= most)]


def test_the_rule() -> None:
    four = files(a="LIMIT_A x_all", b="LIMIT_B x_all x_two", c="LIMIT_C x_all x_two", d="LIMIT_C_MORE x_all")
    assert picked("What is in src/a.py?", four) == picked("What is in b.py and A.py?", four[:1] + four[2:]) == ["a"]
    assert picked("Compare b.py with a.py.", four) == ["a", "b"], "in the order of the deck"
    assert picked("Where is LIMIT_C?", four) == ["c"], "a whole word"
    assert picked("Where is x_two?", four) == ["b", "c"], "half of the files, no more"
    assert picked("Where is x_all?", four) == [], "a word that all have says nothing"
    assert picked("What is x_all in a.py?", four) == ["a"]
    assert picked("And in the other one?", four) == picked("Summarize this.", four) == []
    assert picked("What is LIMIT_A in a.py?", four[:1]) == [], "there is no other one"


def test_all_that_belong_together_or_none() -> None:
    six = files(a="x_a", b="x_b y_two", c="y_two", d="", e="", f="")
    assert picked("Compare a.py with b.py and c.py: x_a", six, most=2) == [], "not the one with the word in place of those that are named"
    assert picked("Where are y_two and x_a?", six, most=2) == ["a"] and picked("Where are y_two and x_a?", six, most=3) == ["a", "b", "c"]


def test_many_words_find_the_same_as_few() -> None:
    some = files(a="LIMIT_A", b="LIMIT_B", c="z")
    assert picked("LIMIT_B " + " ".join(f"no_{i}" for i in range(200)), some) == picked("LIMIT_B", some) == ["b"]


def test_a_word_brings_no_file_if_the_question_names_one_that_cannot_go() -> None:
    some = files(a="LIMIT_A x_two", b="LIMIT_B x_two", c="", d="")
    go = lambda question, *known: [f.id for f in pointed_at(question, some, lambda go: True, lambda: known)]  # noqa: E731
    assert go("What is x_two in e.py?") == ["a", "b"] and go("What is x_two in e.py?", "src/e.py") == []
    assert go("What is x_two in c.py and in e.py?", "src/c.py", "src/e.py") == ["c"], "the named one goes, and none for the word"
    assert go("What is x_two in c.py?", "src/c.py") == ["a", "b", "c"]


def test_which_files_a_question_names() -> None:
    there = ["run", "docs/test", "Makefile", "src/b.py", ".env.example"]
    assert named("How do I run the test?", [], there) == [] and named("How do I run the test?", ["run"], there) == ["run"]
    assert named("What is X_1 in the Makefile, in B.py and .env.example?", [], there) == ["Makefile", "src/b.py", ".env.example"]
    assert named("How do I makefile this?", [], there) == []
    some = ["src/net io.py", "a+b.py", "docs/[id].md", "docs/x.md"]
    assert named("In src/Net IO.py, `a+b.py`, docs/[id].md: and docs/x.md...", [], some) == some


# --- a file that is meant and not named ---------------------------------------------------------------

DEPLOY = [f"deploy/{env}/{part}.py" for env in ("staging", "production", "testing") for part in ("gateway", "worker", "limits")]
TREE = [
    *DEPLOY, "about.md", "app/testing.py", "src/cli/parser.py", "tests/cli/test_parser.py", "src/router/index.ts", "src/auth/index.ts", "src/auth/loggerLink.ts",
    "pkg/render/yaml.go", "pkg/render/yaml_test.go", "cmd/server/main.go", "src/extract/mod.rs", "src/extract/path/de.rs", "src/handler/or.rs", "lib/cache/__init__.py",
    "http/contentType.ts", "http/contentTypeParsers.ts", "play/play-8.md", "play/play-9.md", "docs/größe.md", "docs/Straßen.md",
]


@pytest.mark.parametrize("question, file", [
    ("What is the value of `RETRY_LIMIT` in the staging settings of the worker? Give the value only.", "deploy/staging/worker.py"),
    ("And what are the LIMITS in Testing?", "deploy/testing/limits.py"),
    ("What does the staging worker do that the production worker does not?", ""),
    ("What does the worker do?", ""),
    ("What is the value in staging?", ""),
    ("Write a poem about the sea.", ""),
    ("What does the index of the router export?", "src/router/index.ts"),
    ("What does the index export?", ""),
    ("How does the logger link of auth print an error?", "src/auth/loggerLink.ts"),
    ("What does the main function of the server do?", "cmd/server/main.go"),
    ("What does the init of the cache import?", "lib/cache/__init__.py"),
    ("What does the yaml part of render write?", "pkg/render/yaml.go"),
    ("What does the yaml test of render check?", "pkg/render/yaml_test.go"),
    ("How does the cli parser work?", "src/cli/parser.py"),
    ("What do the tests of the cli parser check?", ""),
    ("What does the http content type parser do?", ""),
    ("What does play 9 say?", ""),
    ("Que fait le path de extract ?", ""),
    ("Is the handler sync or async?", ""),
    ("Was macht der worker in staging?", "deploy/staging/worker.py"),
    ("staging里的worker是做什么的？", "deploy/staging/worker.py"),
    ("Что делает worker в staging?", "deploy/staging/worker.py"),
    ("Was steht in den docs zur Größe?", "docs/größe.md"),
    ("What is in deploy/staging/limits.toml?", ""),
    ("What is in worker.toml of the staging deploy?", ""),
    ("Create limits.test.ts for staging, like the one in testing", ""),
    ("What does the staging worker do? And version 1.2 of it?", "deploy/staging/worker.py"),
    ("What is in about.md about the staging worker?", ""),
    ("What does the staging worker do? " + " ".join(f"word{chr(97 + i)}" for i in range(20)), ""),
    ("", ""),
])
def test_the_file_that_the_words_of_a_path_mean(question: str, file: str) -> None:
    assert meant(question, TREE) == file


def test_no_file_is_meant_if_another_one_fits_as_well() -> None:
    question, here = "What does the staging worker do?", ["deploy/staging/worker.py", "a.py"]
    assert meant(question, here) == here[0]
    assert meant(question, [*here, "old/staging/worker.py"]) == "" == meant(question, here, others=lambda: ["old/staging/worker.py"])
    assert meant(question, [*here, "old/worker.py", "staging/gateway.py"], others=lambda: here) == here[0]
    assert meant(question, here, known=lambda: ["b.py"]) == "", "the question names one that is not here"


def test_the_tests_of_a_file_are_not_the_file_if_only_the_file_is_loaded() -> None:
    here, there = ["src/cli/parser.py", "a.py"], ["src/cli/parser.py", "a.py", "tests/cli/test_parser.py", "tests/cli/test_other.py", "src/cli/parse.py"]
    ask = lambda question, there=there: meant(question, here, others=lambda: around(question, here, there))  # noqa: E731
    assert ask("What do the tests of the cli parser check?") == "" != ask("What do the tests of the cli parser check?", here)
    assert ask("What does the cli parser do?") == here[0], "test_parser.py fits less well"
    assert ask("What do the tests of the cli parser check?", [*here, "tests/cli/test_other.py", "tests/cli/parse.py"]) == here[0], "only a longer name of the same"
    # one that the asker may not see stops nothing by way of a third: `around` may bring too much, and `meant` looks at each beside the one file only
    assert meant("What does the cli parser do?", here, others=lambda: ["src/cli/parser_old.py", "cli/x_y.py"]) == here[0]


def test_the_file_that_is_meant_goes_as_one_that_is_named() -> None:
    some = files(a="LIMIT_A x_two", b="LIMIT_B x_two", c="", d="")
    go = lambda question, most, means: [f.id for f in pointed_at(question, some, lambda go: len(go) <= most, means=means)]  # noqa: E731
    assert go("Tell me more", 9, "src/c.py") == ["c"] and go("Where is x_two?", 9, "src/c.py") == ["a", "b", "c"]
    assert go("Where is LIMIT_A?", 0, "src/c.py") == [], "and none in its place"
    assert go("What is in d.py?", 9, "src/c.py") == ["d"], "a name says more"


def test_what_is_said_of_the_file_that_is_meant_is_true() -> None:
    a, b = files(a="one", b="two")
    assert "does not name this loaded file, but all words of its name and a word of its folders stand in it. You have it" in section([a], meant=a.name)
    assert "All words of the name of src/a.py and a word of its folders stand in the request, and a name or value from it stands in the other" in section([a, b], meant=a.name)
    for plain in (section([a]), section([a], meant=b.name)):
        assert "This loaded file is named in the request, or a name or value from it stands in it. You have it" in plain


def test_the_project_is_looked_through_once_and_only_when_a_loaded_file_fits() -> None:
    asked: list[int] = []
    known = lambda rule: (asked.append(1), rule(TREE, ["old/staging/worker.py"]))[1]  # noqa: E731
    some = [File(n, n, "text") for n in TREE]
    for question, looked in (("What does the worker do?", 0), ("What does the worker do in staging?", 1), ("What does the worker do in testing?", 1)):
        asked.clear()
        along = Along(question)
        for _ in range(3):
            along.choose(some, (), 1e6, 1.0, lambda: 1e6, known=known)
        assert len(asked) == looked and {n for _, n in along.now} == ({"deploy/testing/worker.py"} if "testing" in question else set())


def test_a_path_as_terminals_print_it() -> None:
    some = ["README.md", "src/b.py", "b.py"]
    assert named_in("See ./README.md and ./src/b.py.", some) == ["README.md", "src/b.py"]
    assert named_in("See ./b.py", some) == ["b.py"], "the one in the folder itself"
    assert named_in("See ../README.md, x./README.md and other/README.md", some) == []


@pytest.mark.parametrize("piece", ["100001,", "0a1f", "\u6587\u5b57", "_", "a.", "1.", "`", '"', "\u201c", "\u201ea", "\u201d", "/", "a/", "\\", "()"], ids=ascii)
def test_a_long_line_costs_what_ordinary_words_cost(piece: str) -> None:
    """While a pattern looks, no other thread of Python runs. One that reads on to the end of the line from each letter takes more than a hundred
    times as long at this length, and the line of a real question can be a hundred times as long. In processor time of this thread, against as
    many letters of ordinary words, so it is the same on a slow or busy computer. All lines cost less than 3 times as much; 30 is between."""
    def cost(text: str) -> float:
        def once() -> float:
            began = time.thread_time()
            words_of(text, ["a/b.md"])
            named_in(text, ["a/b.md", "a", "\u6587\u5b57.md", "1.1"])
            named(text, [], ["a/b.md", "a b.md", "1.1"])
            meant(text, ["a/b.md", "some/words.md", "\u6587/\u5b57.md"])
            return time.thread_time() - began

        return min(once() for _ in range(3))

    n = 10_000
    assert cost((piece * n)[:n]) < 30 * cost(("some words " * n)[:n])


# --- the page --------------------------------------------------------------------------------------


def test_the_named_file_stands_right_before_the_question_and_stays_joined(k: StudioKernel, server: Server) -> None:
    receipt = ask(k, "What is part 7 of cedar.md?")
    said = server.said[-1]
    assert beside(said) == ["cedar.md"] and as_pieces(server) == NAMES
    front, _, rest = said.partition(HEAD)
    assert "Then cedar goes on, part 59." in rest and "cedar goes on" not in front
    assert rest.endswith("part 59.\n\n### USER REQUEST\nWhat is part 7 of cedar.md?"), "nothing between the text and the question"
    for n in NAMES:
        assert f"{n}.md" in front.partition("IN FRONT OF YOU: ")[2].partition("\n")[0], "the list is true as it is"
    assert "when this message was written" not in rest and "further below" not in rest, "the page writes its message anew for each step"
    assert "in front of you already" in rest and "The other loaded files are still there" in rest
    assert receipt["asked_file"]["files"] == ["cedar.md"] and receipt["asked_file"]["tokens"] > 0


def test_a_value_that_stands_in_one_file(k: StudioKernel, server: Server) -> None:
    edit(k, "elm", more="CODE = heron-421\n")
    quiet(k)
    ask(k, "In which file is heron-421?")
    assert beside(server.said[-1]) == ["elm.md"] and as_pieces(server) == NAMES


@pytest.mark.parametrize("question", ["And in the other one?", "Summarize this.", 'Which files have "goes on"?'])
def test_a_question_that_points_nowhere_goes_as_before(k: StudioKernel, server: Server, question: str) -> None:
    assert "asked_file" not in ask(k, question, incognito=True)
    off(k)
    ask(k, question, incognito=True)
    assert server.said[-1] == server.said[-2] and HEAD not in server.said[-1]


def test_switched_off_only_that_text_is_missing(k: StudioKernel, server: Server) -> None:
    ask(k, "What is in elm.md?", incognito=True)
    off(k)
    assert "asked_file" not in ask(k, "What is in elm.md?", incognito=True)
    assert server.said[-1] == without(server.said[-2]) != server.said[-2] and server.asked_over[-1] == server.asked_over[-2]


def test_another_file_in_a_long_conversation_reads_only_that_file(k: StudioKernel, server: Server) -> None:
    long = "Tell me a long story. " + "Once upon a time there was a river. " * 600
    ask(k, long)
    ask(k, "What is in elm.md?")
    ask(k, "What is in ash.md?")
    cedar = len(server.ids(text_of("cedar")))
    ask(k, "What is in cedar.md?")
    assert "a river" in server.said[-1] and beside(server.said[-1]) == ["cedar.md"]
    assert server.tail_read[-1] < cedar + 600 < len(server.ids(long)) / 2, (server.tail_read, cedar)
    assert "elm goes on" not in server.said[-1] and "ash goes on" not in server.said[-1], "no text stays in the conversation"


def test_the_server_keeps_its_place_in_front_of_the_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    real, places = k.compose_chat_context, []

    def compose(*a: Any, **kw: Any) -> dict:
        out = real(*a, **kw)
        places.append([out["user_tail"][p:] for p in out["kept_at"]])
        return out

    monkeypatch.setattr(k, "compose_chat_context", compose)
    ask(k, "What is in elm.md?")
    assert any(rest.startswith(HEAD) for rest in places[-1]) and not any(rest.startswith("### USER REQUEST") for rest in places[-1])


def test_eight_questions_at_once_each_with_its_own_file(k: StudioKernel, server: Server) -> None:
    before, went = len(server.said), []
    ts = [threading.Thread(target=lambda n=n, i=i: went.append((n, ask(k, f"What is in {n}.md?", thread_id=f"t{i}")))) for i, n in enumerate(NAMES * 2)]
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert len(went) == 8 and all(r["asked_file"]["files"] == [f"{n}.md"] for n, r in went)
    for said in server.said[before:]:
        assert beside(said) == [re.search(r"What is in (\S+)\?$", said).group(1)]  # type: ignore[union-attr]
    assert len({str(over) for over in server.asked_over[before - len(server.said):]}) == 1, "one set of joined files for all"


@pytest.mark.parametrize("why", ["slow", "unknown speed", "full card"])
def test_it_goes_as_stored_when_there_is_no_time_or_no_room(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    if why == "full card":
        real = k._get_engine_metrics
        monkeypatch.setattr(k, "_get_engine_metrics", lambda: {**real(), "flare_free_kv_pages": 100, "flare_kv_page_tokens": 64})
    else:
        monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 10.0 if why == "slow" else 0.0)
    assert "asked_file" not in ask(k, "What is in elm.md?")
    assert HEAD not in server.said[-1] and as_pieces(server) == NAMES


def test_the_speed_is_measured_for_it_alone_too(k: StudioKernel) -> None:
    setting(k, "off")
    ask(k, "What is in elm.md?")
    assert k.adapter.measures
    off(k)
    ask(k, "What is in elm.md?")
    assert not k.adapter.measures


# --- the server has no room ----------------------------------------------------------------------------


def test_refused_with_the_text_it_goes_without_it_before_any_file_leaves(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = refuse(monkeypatch, lambda with_text: with_text)
    receipt = ask(k, "What is in elm.md?")
    assert sent == [(True, 1 + len(NAMES)), (False, 1 + len(NAMES))] and as_pieces(server) == NAMES and HEAD not in server.said[-1]
    assert "asked_file" not in receipt, "it names no file that did not go along"
    assert not [b for b in k.vault_bricks.values() if b.get("aside")]


@pytest.mark.parametrize("no", [0, 1, 2, 3])
def test_a_refusal_costs_no_try_that_a_question_without_the_text_does_not_have(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, no: int) -> None:
    """The try with the text comes on top. What follows, how often it is asked and what leaves the card, is as with the setting off."""
    def asked(question: str) -> tuple[list, bool]:
        with monkeypatch.context() as m:
            sent = refuse(m, times(no))
            try:
                ask(k, question, incognito=True)
                answered = True
            except ServerBusyError:
                answered = False
        for b in [b for b in k.vault_bricks.values() if b.get("aside")]:
            k.mount_file(b["file"])
        return sent, answered

    on, nothing_named = asked("What is in elm.md?"), asked("What is in it?")
    off(k)
    plain, plain_named = asked("What is in it?"), asked("What is in elm.md?")
    assert on[0][0][0] and (on[0][1:], on[1]) == plain_named and nothing_named == plain
    assert len(plain_named[0]) == min(no + 1, 3) and plain_named[1] == (no < 3) and not any(with_text for with_text, _ in plain_named[0])


def test_what_was_refused_once_stays_out_of_the_whole_answer(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = refuse(monkeypatch, lambda with_text: with_text, [("read_file", {"path": "ash.md"})])
    ask(k, "What is in elm.md?", enable_tools=True)
    assert [with_text for with_text, _ in sent] == [True, False, False]
    ask(k, "What is in elm.md?")
    assert sent[3][0], "the next question tries again"


def second_no() -> Callable[[bool], bool]:
    """A yes to the first request with the text and a no to the second."""
    went = []
    return lambda with_text: with_text and (went.append(1) or len(went) > 1)


def test_refused_in_a_later_step_the_receipt_names_what_the_first_one_had(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = refuse(monkeypatch, second_no(), [("read_file", {"path": "ash.md"})])
    assert ask(k, "What is in elm.md?", enable_tools=True)["asked_file"]["files"] == ["elm.md"]
    assert [with_text for with_text, _ in sent] == [True, True, False]


def test_the_receipt_after_a_refusal_names_what_had_gone_before() -> None:
    along, some = Along("What is in a.py?"), files(a="one", b="")
    for text in ("one", "one more"):
        some = files(a=text, b="")
        along.choose(some, (), 1000.0, 1.0, lambda: 1e9)
        assert along.section(some)
        if text == "one":
            along.went()
            first = along.receipt()
    assert first and along.receipt() != first
    assert along.refused() and along.receipt() == first and not along.refused()
    along.choose(some, (), 1000.0, 1.0, lambda: 1e9)
    assert not along.now and along.section(some) == ""


# --- with the files behind an edit -------------------------------------------------------------------


def more_files(k: StudioKernel, **more: str) -> None:
    for n in ("fir", "gum", "hop", "ivy"):
        (k.workspace_root / f"{n}.md").write_text(text_of(n) + more.get(n, ""), encoding="utf-8")
        k.mount_file(f"{n}.md")
    ask(k, "Hello?", incognito=True)
    quiet(k)


@pytest.mark.parametrize("how", ["some", "text"])
@pytest.mark.parametrize("where", ["behind an edit", "not loaded", "never loaded"])
def test_no_other_file_stands_in_for_the_one_that_is_named(k: StudioKernel, server: Server, where: str, how: str) -> None:
    setting(k, how)
    more_files(k, fir="RETRY_LIMIT = 11\n", hop="RETRY_LIMIT = 99\n")
    if where == "behind an edit":
        edit(k, "gum")
    elif where == "not loaded":
        k.evict_brick(brick(k, "hop"))
        quiet(k)
    else:
        (k.workspace_root / "old").mkdir()
        (k.workspace_root / "old/oak.md").write_text("RETRY_LIMIT = 5\n")
    name = "oak.md" if where == "never loaded" else "hop.md"
    receipt = ask(k, f"What is RETRY_LIMIT in {name}?", incognito=True)
    assert HEAD not in server.said[-1] and "asked_file" not in receipt
    assert ("Then hop goes on" in server.said[-1]) == (where == "behind an edit")
    ask(k, f"What is RETRY_LIMIT in {name} and in ash.md?", incognito=True)
    assert beside(server.said[-1]) == ["ash.md"], "a named one that can go does"
    ask(k, "Which one has RETRY_LIMIT?", incognito=True)
    assert "fir.md" in beside(server.said[-1])


def test_a_hidden_file_that_is_named_is_as_one_that_is_not_there(k: StudioKernel, server: Server) -> None:
    edit(k, "ash", more="RETRY_LIMIT = 11\n")
    deny(k, "cedar")
    quiet(k)
    for name in ("cedar.md", "no_such.md"):
        ask(k, f"What is RETRY_LIMIT in {name}?", incognito=True)
        assert beside(server.said[-1]) == ["ash.md"]


def deploy(k: StudioKernel, *names: str) -> None:
    for n in names:
        (k.workspace_root / n).parent.mkdir(parents=True, exist_ok=True)
        (k.workspace_root / f"{n}.md").write_text(text_of(n), encoding="utf-8")
        k.mount_file(f"{n}.md")
    ask(k, "Hello?", incognito=True)
    quiet(k)


WORKERS = ["deploy/staging/worker", "deploy/production/worker", "deploy/production/limits"]
MEANS = "What does the staging part of the worker say?"


def test_the_file_that_is_meant_goes_along(k: StudioKernel, server: Server) -> None:
    deploy(k, *WORKERS)
    receipt = ask(k, MEANS, incognito=True)
    assert beside(server.said[-1]) == ["deploy/staging/worker.md"] == receipt["asked_file"]["files"] and "a word of its folders stand in it" in server.said[-1]
    off(k)
    assert "asked_file" not in ask(k, MEANS, incognito=True) and server.said[-1] == without(server.said[-2])


@pytest.mark.parametrize("where", ["loaded", "not loaded", "as text after an edit"])
def test_another_one_that_fits_as_well_stops_it_and_a_hidden_one_does_not(k: StudioKernel, server: Server, where: str) -> None:
    setting(k, "text")
    deploy(k, *WORKERS, "old/staging/worker")
    if where == "not loaded":
        k.evict_brick(brick(k, "old/staging/worker"))
        quiet(k)
    elif where == "as text after an edit":
        edit(k, "deploy/production/limits")
    ask(k, MEANS, incognito=True)
    assert HEAD not in server.said[-1] and ("Then old/staging/worker goes on" in server.said[-1]) == (where == "as text after an edit")
    deny(k, "old/staging/worker")
    k.read_changed_files()
    quiet(k)
    ask(k, MEANS, incognito=True)
    assert beside(server.said[-1]) == ["deploy/staging/worker.md"] and "old/staging" not in server.said[-1]


def test_a_hidden_file_that_is_meant_leaves_no_trace(k: StudioKernel, server: Server) -> None:
    deploy(k, *WORKERS)
    deny(k, "deploy/staging/worker")
    k.read_changed_files()
    quiet(k)
    ask(k, MEANS, incognito=True)
    assert HEAD not in server.said[-1] and "staging/worker" not in server.said[-1]


def test_a_file_that_goes_as_text_after_an_edit_does_not_go_twice(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k)
    receipt = ask(k, "What is in cedar.md?")
    assert server.said[-1].count("Then cedar goes on, part 59.") == 1 and HEAD not in server.said[-1]
    assert receipt["after_edit"] and "asked_file" not in receipt


def test_what_goes_after_an_edit_does_not_depend_on_it(k: StudioKernel, server: Server) -> None:
    setting(k, "text")
    edit(k, "birch")
    ask(k, "What is in ash.md?", incognito=True)
    assert beside(server.said[-1]) == ["ash.md"] and "Then elm goes on, part 59." in server.said[-1].partition(HEAD)[0]
    off(k)
    ask(k, "What is in ash.md?", incognito=True)
    assert without(server.said[-2]) == server.said[-1] and server.asked_over[-1] == server.asked_over[-2]


def test_it_gets_what_the_files_behind_an_edit_have_left_of_the_second(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    due = sum(int(b["tokens"]) for b in k.active_bricks if b.get("file") in ["cedar.md", "elm.md"])
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: due / 0.9)
    edit(k, "birch")
    receipt = ask(k, "What is in ash.md?")
    assert receipt["after_edit"]["seconds"] == 0.9 and HEAD not in server.said[-1] and as_pieces(server) == ["ash", "birch"]
    quiet(k)
    ask(k, "What is in ash.md?")
    assert beside(server.said[-1]) == ["ash.md"], "alone it is quick enough"


def test_too_many_files_behind_an_edit_the_one_that_is_asked_about_goes(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "text")
    one = max(int(b["tokens"]) for b in k.active_bricks if b.get("file") == "cedar.md")
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: one * 1.5)
    edit(k)
    ask(k, "What is in cedar.md?")
    assert beside(server.said[-1]) == ["cedar.md"] and as_pieces(server) == NAMES


# --- several steps of one answer -----------------------------------------------------------------------


def step(k: StudioKernel, asker: after_edit.Asker) -> list[str]:
    k.read_changed_files()
    k.sync_kv(for_question=True, skip_mount=True, asker=asker, view=k.model_view())
    return sorted(name for _, name in asker.along.now)


def test_steps_pay_once_and_edits_until_the_second_is_spent(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    setting(k, "off")
    size = asked_file.estimate_tokens("### FILE: ash.md\n" + text_of("ash"))
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: size / 0.3)
    asker = after_edit.Asker(along=Along("What is in ash.md?"))
    assert [step(k, asker) for _ in range(20)] == [["ash.md"]] * 20 and asker.along.spent == pytest.approx(0.3, abs=0.02)
    went = []
    for i in range(6):
        edit(k, line=f"from store.v{i} import read_all")
        went.append(bool(step(k, asker)))
    assert went == [True, True, False, False, False, False]


def test_another_text_of_the_same_file_is_paid_for() -> None:
    along = Along("What is in a.py?")
    for text, spent in (("one " * 100, 0.1), ("one " * 100, 0.1), ("two " * 100, 0.2)):
        along.choose(files(a=text, b=""), ("the same",), 1000.0, 1.0, lambda: 1e9)
        assert along.spent == pytest.approx(spent, abs=0.01)


def test_a_step_after_an_edit_has_the_present_text(k: StudioKernel, server: Server) -> None:
    real, done = k.compose_chat_context, []

    def compose(*a: Any, **kw: Any) -> dict:
        if not done:
            done.append(edit(k, "elm", more="A new last line.\n"))
        return real(*a, **kw)

    k.compose_chat_context = compose  # type: ignore[method-assign]
    ask(k, "What is in elm.md?")
    ask(k, "What is in elm.md?")
    assert "A new last line." in server.said[-1].partition(HEAD)[2]


# --- who may see it, and what stays -----------------------------------------------------------------------


@pytest.mark.parametrize("what", ["hidden", "forgotten", "taken out"])
def test_a_file_that_is_gone_does_not_go_along(k: StudioKernel, server: Server, what: str) -> None:
    ask(k, "What is in cedar.md?")
    {"hidden": lambda: deny(k, "cedar"), "forgotten": lambda: k.forget_brick(brick(k, "cedar")), "taken out": lambda: k.evict_brick(brick(k, "cedar"))}[what]()
    receipt = ask(k, "What is in cedar.md, and where is part_9?")
    assert HEAD not in server.said[-1] and "cedar goes on" not in server.said[-1] and "asked_file" not in receipt
    assert "cedar" not in as_pieces(server)


def test_hidden_after_the_text_was_put_together(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    real, done = k.compose_chat_context, []

    def compose(*a: Any, **kw: Any) -> dict:
        out = real(*a, **kw)
        if not done:
            assert "cedar goes on" in out["user_tail"]
            done.append(deny(k, "cedar"))
        return out

    before = len(server.said)
    monkeypatch.setattr(k, "compose_chat_context", compose)
    assert "asked_file" not in ask(k, "What is in cedar.md?"), "it was put together, and did not leave"
    assert done and not any("cedar goes on" in said for said in server.said[before:])


def test_a_word_of_a_file_that_the_asker_may_not_see_points_nowhere(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller sees fewer files than are joined, as when one was hidden a moment ago: the choice is made of his only."""
    edit(k, "elm", more="CODE = heron-421\n")
    quiet(k)
    joined, real = k.sync_kv(for_question=True, skip_mount=True, view=k.model_view()), k.filter_bricks_for_view
    monkeypatch.setattr(k, "filter_bricks_for_view", lambda bricks, view, include_auto_t0=False: [b for b in real(bricks, view, include_auto_t0) if b.get("file") != "elm.md"])
    k._doing.along = Along("Where is heron-421, in elm.md or in ash.md?")
    k._asked_along(joined, (), k.model_view())
    assert brick(k, "elm") in {m["id"] for m in joined["brick_meta"]} and [name for _, name in k._doing.along.now] == ["ash.md"]


def test_nothing_of_it_is_kept(k: StudioKernel, server: Server, tmp_path: Path) -> None:
    ask(k, "What is in cedar.md?")
    ask(k, "What is in elm.md?", incognito=True)
    assert HEAD in server.said[-1] and HEAD in server.said[-2]
    k.close()
    assert HEAD.strip().encode() not in b"".join(p.read_bytes() for p in (tmp_path / "state").rglob("*") if p.is_file())
    turns = json.dumps([t["turns"] for t in k.threads.values()], default=str)
    assert "THE TEXT THAT THE REQUEST" not in turns and "cedar goes on" not in turns


def test_a_question_of_another_agent(k: StudioKernel, server: Server) -> None:
    ask(k, "What is in cedar.md?", as_it_is=True, view=k.model_view(), session_id="pilot:x")
    assert beside(server.said[-1]) == ["cedar.md"]


# --- the coding agent ---------------------------------------------------------------------------------------


def task(k: StudioKernel, what: str, steps: int = 3) -> tuple[Any, list]:
    """As `run_of`, with a task of its own."""
    start = __import__("kvlink.studio.agent_policy", fromlist=["x"]).KVOSPolicy.start_request
    with pytest.MonkeyPatch.context() as m:
        m.setattr("kvlink.studio.agent_policy.KVOSPolicy.start_request", lambda self, _prompt: start(self, what))
        return run_of(k, steps)


@pytest.mark.parametrize("how", ["some", "off"])
def test_the_files_of_the_task_stand_once_in_front_of_it(k: StudioKernel, how: str) -> None:
    setting(k, how)
    policy, sent = task(k, "Change elm.md")
    opening = sent[0].messages[1]["content"]
    block = opening.partition(HEAD)[2].partition("### ACTIVE USER REQUEST\nChange elm.md")
    assert "as it was when this message was written" in block[0] and "have changed in it since then comes further below" in block[0]
    assert "elm goes on, part 59." in block[0] and block[1] and "elm goes on" not in block[2] and "birch goes on" not in opening
    assert {r.messages[1]["content"] for r in sent} == {opening} and len(sent[0].brick_ids) == 1 + len(NAMES)
    assert opening[sent[0].kept_at[0]:].startswith(HEAD), "the next task begins to differ there"
    assert policy.asked_file["asked_file"]["files"] == ["elm.md"] and policy._asker.along.spent > 0
    off(k)
    _, plain = task(k, "Change elm.md")
    assert plain[0].messages[1]["content"] == opening.partition(HEAD)[0] + "### ACTIVE USER REQUEST\n" + opening.partition("### ACTIVE USER REQUEST\n")[2]


def test_the_file_that_the_task_means_stands_in_front_of_it(k: StudioKernel) -> None:
    deploy(k, *WORKERS)
    policy, sent = task(k, "Change the staging part of the worker")
    block = sent[0].messages[1]["content"].partition(HEAD)[2]
    assert "a word of its folders stand in it" in block and "as it was when this message was written" in block
    assert policy.asked_file["asked_file"]["files"] == ["deploy/staging/worker.md"]


def test_a_new_opening_message_has_the_present_text(k: StudioKernel) -> None:
    policy, _ = task(k, "Change elm.md")
    edit(k, "elm", more="A new last line.\n")
    k.read_changed_files()
    spent = policy._asker.along.spent
    assert "A new last line." not in policy.compose().messages[1]["content"] and policy._asker.along.spent == spent, "the message stands, so nothing is chosen anew"
    policy._opening_user_text = None  # as after folding
    assert "A new last line." in policy.compose().messages[1]["content"].partition(HEAD)[2]


def test_a_file_hidden_during_a_run_leaves_the_opening_message(k: StudioKernel) -> None:
    policy, sent = task(k, "Change elm.md")
    assert "elm goes on" in sent[-1].messages[1]["content"]
    deny(k, "elm")
    k.read_changed_files()
    assert "elm goes on" not in str(policy.compose().messages)


def test_the_agent_goes_on_without_the_text_when_the_server_has_no_room_for_it(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = refuse(monkeypatch, lambda with_text: with_text, [("read_file", {"path": "ash.md"})])
    run = lambda: list(CodingAgentRunner(k, mode="kv_os", model_id="qwen4").run("Look at elm.md"))[-1]  # noqa: E731
    name, receipt = run()
    assert name == "done" and "asked_file" not in receipt
    assert [with_text for with_text, _ in sent] == [True, False, False] and {n for _, n in sent} == {1 + len(NAMES)}, "nothing has left the card"
    monkeypatch.undo()
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    assert run()[1]["asked_file"]["files"] == ["elm.md"] and HEAD in server.said[-1]


def test_an_agent_refused_in_a_later_step_keeps_the_rest_of_its_opening_message(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = [1]

    def no(with_text: bool) -> bool:
        allowed[0] -= with_text
        return with_text and allowed[0] < 0

    sent, seen, real = refuse(monkeypatch, no, [("read_file", {"path": "ash.md"})]), [], HeliosAdapter.stream_completion
    monkeypatch.setattr(HeliosAdapter, "stream_completion", functools.update_wrapper(lambda self, *a, **kw: (seen.append(next(m["content"] for m in kw["messages"] if m["role"] == "user")), real(self, *a, **kw))[1], real))
    runner = CodingAgentRunner(k, mode="kv_os", model_id="qwen4")
    receipt = list(runner.run("Look at elm.md"))[-1][1]
    assert [with_text for with_text, _ in sent] == [True, True, False] and {n for _, n in sent} == {1 + len(NAMES)}
    assert receipt["asked_file"]["files"] == ["elm.md"], "the first step had it"
    assert seen[0] == seen[1] and seen[2] == seen[0].partition(HEAD)[0] + "### ACTIVE USER REQUEST\n" + seen[0].partition("### ACTIVE USER REQUEST\n")[2]
    runner.policy._opening_user_text = None  # as after folding
    assert HEAD not in runner.policy.compose().messages[1]["content"], "it stays out for this answer"
    list(runner.run("Look at elm.md"))
    assert sent[3][0], "and is tried again in the next"


@pytest.mark.parametrize("no", [0, 1, 2, 3])
def test_a_refusal_costs_the_agent_no_other_try(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, no: int) -> None:
    def tried(what: str) -> list:
        with monkeypatch.context() as m:
            sent = refuse(m, times(no))
            try:
                list(CodingAgentRunner(k, mode="kv_os", model_id="qwen4").run(what))
            except ServerBusyError:
                sent.append("no room")
        for b in [b for b in k.vault_bricks.values() if b.get("aside")]:
            k.mount_file(b["file"])
        return sent

    list(CodingAgentRunner(k, mode="kv_os", model_id="qwen4").run("What is here?"))
    k.kept.drop(k.kept.handles())  # the copies of the chat would leave first, in the first of the two only
    on = tried("Look at elm.md")
    off(k)
    plain = tried("Look at elm.md")
    assert on[0][0] is True and on[1:] == plain and all(one == "no room" or not one[0] for one in plain)


def test_an_agent_without_room_for_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    real = run_of
    monkeypatch.setitem(task.__globals__, "run_of", lambda k, steps: real(k, steps, room=500))
    assert HEAD not in task(k, "Change elm.md")[1][0].messages[1]["content"]


def test_a_group_of_small_files_gives_only_the_one_that_is_meant(k: StudioKernel) -> None:
    group = {"id": "crate_x", "kind": "crate", "members": ["a.md", "b.md"], "member_contents": {"a.md": "one", "b.md": "two"}, "content": "one two"}
    some = asked_file.files_of([group, {"id": "w0", "tier": "W0", "file": None, "content": "note"}], lambda b: str(b["content"]))
    along = Along("What is in b.md?")
    along.choose(some, (), 1e6, 1.0, lambda: 1e6)
    said = along.section(some)
    assert "### FILE: b.md\ntwo\n\n" in said and "one" not in said.partition("above says.")[2] and along.info["files"] == ["b.md"]


# --- kvdeck chat ---------------------------------------------------------------------------------------------


def chat(rt: Any, question: str) -> tuple[str, dict]:
    events = list(rt.run_turn(question))
    return "".join(str(m["content"]) for m in rt.engine.chats[-1]["messages"]), next(e for e in events if e["type"] == "done")


def test_chat_the_named_file_stands_right_before_the_question(rt: Any) -> None:
    said, done = chat(rt, f"What is hidden_size in {B}?")
    assert beside(said) == [B] and list(rt.engine.fronts()) == MODULES and done["asked_file"]["files"] == [B]
    assert said.endswith(f"### USER REQUEST\nWhat is hidden_size in {B}?") and f"IN FRONT OF YOU: {', '.join(MODULES)}" in said.partition(HEAD)[0]
    rt._workspace_config.update({"asked_file": "off"})
    rt.conversation.begin_anew()
    plain, done = chat(rt, f"What is hidden_size in {B}?")
    assert HEAD not in plain and "asked_file" not in done


def test_chat_the_file_that_is_meant(rt: Any) -> None:
    question, others = "What is hidden_size in the staging part of beta?", ["staging/beta.py", "old/staging/beta.py"]
    text = (rt.workspace_root / B).read_text()
    for name in others:
        (rt.workspace_root / name).parent.mkdir(parents=True, exist_ok=True)
        (rt.workspace_root / name).write_text(f"# {name}\n{text}")
    rt.mount_file_text(others[0], f"# {others[0]}\n{text}")
    assert HEAD not in chat(rt, question)[0], "one that is not loaded fits as well"
    may = rt.tools.may_refresh
    rt.tools.may_refresh = lambda rel: rel != others[1] and may(rel)
    said, done = chat(rt, question)
    assert beside(said) == [others[0]] == done["asked_file"]["files"] and "a word of its folders stand in it" in said


def test_chat_switched_off_only_that_text_is_missing(rt: Any) -> None:
    def ask_anew() -> str:
        rt.conversation.begin_anew()
        return chat(rt, f"What is hidden_size in {B}?")[0]

    ask_anew()
    on = ask_anew()
    rt._workspace_config.update({"asked_file": "off"})
    assert without(on) == ask_anew() != on


def test_chat_with_tools_the_text_stands_behind_the_list_of_tools(rt: Any) -> None:
    rt.engine.script = [[("read", {"path": A})], None]
    list(rt.agent_loop.run(f"What is hidden_size in {B}?"))
    first, second = ("".join(str(m["content"]) for m in body["messages"]) for body in rt.engine.chats[-2:])
    for said in (first, second):
        assert said.count(HEAD) == 1 and f"\n\n### USER REQUEST\nWhat is hidden_size in {B}?" in said.partition(HEAD)[2]
        assert said.partition(HEAD)[0].count("### USER REQUEST\n") == 1, "the tools stand in front of it"
    assert "TOOL OBSERVATIONS" in second.partition(HEAD)[2] and second.startswith(first)
    assert rt.asker.along.question == f"What is hidden_size in {B}?", "the names in the list of tools point at no file"


def test_chat_a_hidden_file_does_not_go_along(rt: Any) -> None:
    may = rt.tools.may_refresh
    rt.tools.may_refresh = lambda rel: rel != B and may(rel)
    rt.asker = after_edit.Asker(along=Along(f"What is hidden_size in {B}, and in {A}?"))
    assert beside(rt._asked_along({}, rt._active_engine_ids()) + "### USER REQUEST\n") == [A], "it is still loaded, and the last look says no"
    said, _ = chat(rt, f"What is hidden_size in {B}?")
    assert HEAD not in said and "hidden_size = 17" not in said


@pytest.mark.parametrize("why", ["slow", "full card"])
def test_chat_as_stored_without_time_or_room(rt: Any, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    if why == "slow":
        monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)
    else:
        monkeypatch.setattr(rt.adapter, "metrics", lambda: {"flare_free_kv_pages": 100, "flare_kv_page_tokens": 64}, raising=False)
        monkeypatch.setattr(rt.room, "make_room", lambda **_: False)
    assert HEAD not in chat(rt, f"What is hidden_size in {B}?")[0]


def test_chat_refused_with_the_text_it_goes_without_it(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = refuse(monkeypatch, lambda with_text: with_text)
    before = list(rt._mounted)
    said, done = chat(rt, f"What is hidden_size in {B}?")
    assert [with_text for with_text, _ in sent] == [True, False] and len({n for _, n in sent}) == 1 and rt._mounted == before
    assert HEAD not in said and "asked_file" not in done
    sent.clear()
    rt.engine.script = [[("read", {"path": A})], None]
    events = list(rt.agent_loop.run(f"What is hidden_size in {B}?"))
    assert [with_text for with_text, _ in sent] == [True, False, False] and rt._mounted == before and not any("asked_file" in e for e in events)
    monkeypatch.undo()
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    sent = refuse(monkeypatch, second_no())
    rt.engine.script = [[("read", {"path": A})], None]
    done = [e for e in rt.agent_loop.run(f"What is hidden_size in {B}?") if e.get("type") == "done"][-1]
    assert [with_text for with_text, _ in sent] == [True, True, False] and done["asked_file"]["files"] == [B], "the first step had it"


@pytest.mark.parametrize("no", [0, 1, 2, 3, 4])
def test_chat_a_refusal_costs_no_other_try(rt: Any, monkeypatch: pytest.MonkeyPatch, no: int) -> None:
    def tried(what: str) -> list:
        with monkeypatch.context() as m:
            sent = refuse(m, times(no))
            try:
                list(rt.run_turn(what))
            except RuntimeError as exc:
                sent.append(type(exc).__name__)
        for lid in [lid for lid in MODULES if lid not in rt._mounted]:
            rt.reload_brick(lid)
        return sent

    on, plain = tried(f"What is in {B}?"), tried("What is in it?")
    rt._workspace_config.update({"asked_file": "off"})
    assert on[0][0] is True and on[1:] == tried(f"What is in {B}?") and plain == tried("What is in it?")


def test_chat_no_other_file_stands_in_for_the_one_that_is_named(rt: Any) -> None:
    (rt.workspace_root / "old").mkdir()
    (rt.workspace_root / "old/delta.py").write_text("hidden_size = 5\n")
    (rt.workspace_root / A).write_text((rt.workspace_root / A).read_text() + "RETRY_LIMIT = 11\n")
    chat(rt, "Hello?")
    while rt.repairs.step():
        pass
    assert beside(chat(rt, "Which one has RETRY_LIMIT?")[0]) == [A] == beside(chat(rt, "What is RETRY_LIMIT in no_such.py?")[0])
    assert HEAD not in chat(rt, "What is RETRY_LIMIT in delta.py?")[0]
    rt.mount_file_text("eta.py", "RETRY_LIMIT = 99\n" + (rt.workspace_root / C).read_text().replace("gamma", "eta"))
    (rt.workspace_root / "eta.py").write_text(rt._file_sources["eta.py"])
    chat(rt, "Hello?")
    (rt.workspace_root / C).write_text((rt.workspace_root / C).read_text().replace("vocab_size", "words"))
    rt._workspace_config.update({"after_edit": "text"})
    said, done = chat(rt, "What is RETRY_LIMIT in eta.py?")
    assert "RETRY_LIMIT = 99" in said and "eta.py" not in rt.engine.fronts() and A in rt.engine.fronts() and HEAD not in said and "asked_file" not in done


def test_chat_a_file_attached_to_the_question_does_not_go_twice(rt: Any) -> None:
    text = (rt.workspace_root / B).read_text()
    for name, there in ((B, text), (A, "only its first line")):
        prompt = f"# ATTACHED FILE: {name} (3 lines)\n{there}\n\nExplain this file."
        rt.conversation.kept_as[prompt] = f"[Attached file: {name}]\n\nExplain this file."
        said, _ = chat(rt, prompt)
        assert said.count((rt.workspace_root / name).read_text().strip()) == 1
        assert beside(said) == ([] if name == B else [A]), "one that is attached only in part goes along whole"


def test_chat_after_an_edit_it_does_not_go_twice(rt: Any) -> None:
    from test_os_after_edit import edit as change

    rt._workspace_config.update({"after_edit": "text"})
    change(rt, 99)
    said, _ = chat(rt, f"What is hidden_size in {B}?")
    assert said.count(f"# FILE: {B}\n") == 1 and HEAD not in said


# --- the setting -----------------------------------------------------------------------------------------------


def test_the_page_offers_it() -> None:
    root = Path(__file__).resolve().parents[1]
    page = (root / "studio_v2/modules/settings_modal.js").read_text()
    assert '"asked_file");' in page and 'id="set-asked-file-row"' in page
    assert "`asked_file`" in (root / "docs/STUDIO.md").read_text() and "`asked_file`" in (root / "docs/studio_help_kb.md").read_text()
