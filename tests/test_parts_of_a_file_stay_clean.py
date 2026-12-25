"""Only sections of a long file are loaded for a question, and tools and other programs ask for lines or characters of one. What the person
cut out of it or hid stays out of all of them: when it was cut before they were loaded, while they were, and after the file has changed on disk.

Everything that a model could read is kept here: each request, and the whole text of every brick that a request joins."""
from __future__ import annotations

import json
from typing import Any, Callable

import pytest

from kvlink.studio import pieces
from kvlink.studio.coding_tools import CodingToolbox
from test_found_files import found, switch
from test_found_files import project as _project  # noqa: F401
from test_full_card import ask
from test_full_card import k  # noqa: F401

SECRET = "  key: 'hunter2-very-long',\n"
NEAR = "the marmalade press leaks at the lower valve"
QUESTION = "where is the lower valve of the marmalade press?"
ROWS = [f"  row_{i}: 'the ash number {i} grows by the river and the birch on the hill',\n" for i in range(3200)]
LONG = "export const rows = {\n" + "".join([*ROWS[:1700], f"  valve: '{NEAR}',\n", SECRET, "  tap: 'the tap behind it',\n", *ROWS[1700:]]) + "};\n"
NAME = "src/rows.js"


@pytest.fixture()
def p(_project: Any, monkeypatch: Any) -> Any:  # noqa: F811
    """A project with one long file. `p.read()`: all that the last request put in front of the model."""
    texts: dict[str, str] = {}
    real = _project.adapter._post

    def post(path: str, body: dict, *a: Any, **kw: Any) -> Any:
        if path == "/v1/kv/extract":
            texts[body["brick_id"]] = json.dumps(body, ensure_ascii=False)
        return real(path, body, *a, **kw)

    monkeypatch.setattr(_project.adapter, "_post", post)
    (_project.workspace_root / "src").mkdir()
    write(_project, LONG)
    switch(_project, "100k")
    _project.read = lambda: "\n".join([texts.get(b, "") for b in _project.server.said[-1]["bricks"]] + [json.dumps(_project.server.said[-1]["messages"], ensure_ascii=False)])
    _project.talk = _project.new()
    return _project


def write(p: Any, text: str) -> None:
    (p.workspace_root / NAME).write_text(text, encoding="utf-8")


def of_the_file(p: Any) -> list[dict]:
    return [b for b in p.active_bricks if b.get("file") == NAME]


def cut(p: Any) -> None:
    """The person cuts it out of what is loaded; before anything is loaded: out of the whole file, which leaves again."""
    was = bool(of_the_file(p))
    if not was:
        p.mount_file(NAME)
    b = next(b for b in of_the_file(p) if SECRET in b["content"])
    at = b["content"].index(SECRET)
    assert p.excise_brick_range(b["id"], at, at + len(SECRET))["ok"]
    if not was:
        p.evict_brick(b["id"], actor="human")


def rule(p: Any, **more: Any) -> None:
    p.update_guardrails_policy({**p.guardrails.get_policy(), **more}, headers={"X-Studio-Human-Token": p.guardrails.human_token}, actor="human")


def by_chapter(p: Any) -> None:
    """The file is of chapter 5, and the conversation goes on in one that is at chapter 2."""
    write(p, "---\nchapter: 5\n---\n" + LONG)
    p.talk = p.create_thread(title="narrow", horizon_rank=2)["id"]


HIDE: dict[str, Callable[[Any], Any]] = {
    "locked": lambda p: rule(p, locked_paths=[NAME]),
    "a rule": lambda p: rule(p, rules=[*p.guardrails.get_policy()["rules"], {"pattern": NAME, "mode": "deny"}]),
    "a tag": lambda p: write(p, "---\ntags: [private]\n---\n" + LONG),
    "a chapter": by_chapter,
}


# --- sections that KVDeck loads for a question ---


def test_without_a_cut_the_section_is_in_front_of_the_model(p: Any) -> None:
    """So the others can fail."""
    ask(p, QUESTION, thread_id=p.talk)
    assert NEAR in p.read() and "hunter2" in p.read() and of_the_file(p) and all(b["kind"] == "subdoc" for b in of_the_file(p))


@pytest.mark.parametrize("when", ["before", "while loaded", "before, then the file changed", "while loaded, then the file changed"])
def test_what_was_cut_out_is_in_no_section(p: Any, when: str) -> None:
    if when.startswith("while"):
        ask(p, QUESTION, thread_id=p.talk)
    cut(p)
    if when.endswith("changed"):
        write(p, "// one line more\n" * 700 + LONG)
    ask(p, QUESTION, thread_id=p.talk)
    assert "hunter2" not in p.read()
    ask(p, QUESTION, thread_id=p.new())
    assert "hunter2" not in p.read() and "hunter2" not in "".join(b["content"] for b in p.active_bricks)
    if not when.startswith("while loaded, "):  # the section has stayed at its place, and the place has another text now
        assert NEAR in p.read()


def test_a_cut_over_the_border_of_two_sections(p: Any) -> None:
    spans = [(x.start, x.end) for x in pieces.cut(NAME, LONG)]
    a, b = next((spans[i][0], spans[j - 1][1]) for i, j in pieces.sections(spans) if spans[i][0] > 60_000)
    border = LONG[a - 300:a + 300]
    p.load_together([(NAME, a - 3000, a), (NAME, a, b)], p.model_view(), "two sections")
    whole = p.mount_file(NAME)["brick"]
    at = whole["content"].index(border)
    assert p.excise_brick_range(whole["id"], at, at + len(border))["ok"]
    p.evict_brick(whole["id"], actor="human")
    p.load_together([(NAME, a - 3000, a), (NAME, a, b)], p.model_view(), "again")
    ask(p, "Well?", thread_id=p.talk)
    lines = [x for x in border.split("\n")[1:-1] if x]
    assert len(lines) > 3 and len(of_the_file(p)) >= 2 and not [x for x in lines if x in p.read()]


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("loaded", [False, True])
def test_no_section_of_a_hidden_file(p: Any, hide: str, loaded: bool) -> None:
    if loaded:
        ask(p, QUESTION, thread_id=p.talk)
        assert NEAR in p.read()
    HIDE[hide](p)
    ask(p, QUESTION, thread_id=p.talk)
    assert NEAR not in p.read() and "rows.js" not in p.read()
    ask(p, "and now?", thread_id=p.talk)
    assert NEAR not in p.read() and "rows.js" not in p.read()


def test_hidden_between_search_and_loading(p: Any, monkeypatch: Any) -> None:
    real = p.mem_search_query

    def search(*a: Any, **kw: Any) -> Any:
        res = real(*a, **kw)
        HIDE["a rule"](p)
        return res

    monkeypatch.setattr(p, "mem_search_query", search)
    (got,) = found(ask(p, QUESTION, thread_id=p.talk))
    assert "rows.js" not in json.dumps(got) and NEAR not in p.read() and "rows.js" not in p.read()


def test_cut_between_search_and_loading(p: Any, monkeypatch: Any) -> None:
    real = p.load_together
    monkeypatch.setattr(p, "load_together", lambda *a: (cut(p), real(*a))[1])
    ask(p, QUESTION, thread_id=p.talk)
    assert of_the_file(p) and "hunter2" not in p.read()


# --- tools and other programs that ask for a part ---

AT = LONG.index(SECRET)
LINE = LONG[:AT].count("\n") + 1


def agent(p: Any, tool: str, **args: Any) -> str:
    """The answer of a tool of the coding agent, as the model reads it. The same tools answer MCP and the browser."""
    return json.dumps(CodingToolbox(p, thread_id=p.talk).execute(tool, args), ensure_ascii=False, default=str)


def registry(p: Any, tool: str, **args: Any) -> str:
    try:
        return json.dumps(p.tool_registry.dispatch_unified_tool(tool, args, view=p.model_view(p.talk)), ensure_ascii=False, default=str)
    except (OSError, KeyError, ValueError, RuntimeError) as e:
        return str(e)


PARTS: dict[str, Callable[[Any], str]] = {
    "lines": lambda p: agent(p, "read_file", path=NAME, start_line=LINE - 3, end_line=LINE + 3),
    "text search": lambda p: agent(p, "grep_code", pattern="valve|hunter2|tap behind"),
    "list": lambda p: agent(p, "list_files"),
    "search": lambda p: registry(p, "mem.search", query=QUESTION),
    "search for the passage": lambda p: registry(p, "mem.search", query="hunter2 very long"),
    "characters": lambda p: registry(p, "kv.mount_subdoc", path=NAME, start_char=AT - 200, end_char=AT + 400),
    "a word": lambda p: registry(p, "kv.mount_subdoc", path=NAME, query="lower valve"),
    "blind spots": lambda p: registry(p, "kv.scout_blindspots", task=QUESTION),
}


@pytest.mark.parametrize("way", PARTS)
def test_a_part_that_a_program_asks_for(p: Any, way: str) -> None:
    said = PARTS[way](p)
    assert "rows.js" in said or way == "search for the passage" or NEAR in said, said[:300]
    cut(p)
    after = PARTS[way](p)
    assert "hunter2" not in after.replace("hunter2 very long", "").replace("valve|hunter2", "")
    write(p, "// one line more\n" * 5 + LONG)
    after = PARTS[way](p)
    assert "hunter2" not in after.replace("hunter2 very long", "").replace("valve|hunter2", "")
    ask(p, "Well?", thread_id=p.talk)
    assert "hunter2" not in p.read().replace("hunter2 very long", "")


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("way", PARTS)
def test_a_part_of_a_hidden_file_that_a_program_asks_for(p: Any, way: str, hide: str) -> None:
    HIDE[hide](p)
    said = PARTS[way](p)
    assert NEAR not in said and "ash number" not in said and ("rows.js" not in said or "not" in said.lower() or "AccessDenied" in said), said[:300]  # that a file is hidden may be said to one who names it
    ask(p, "Well?", thread_id=p.talk)
    assert NEAR not in p.read() and "ash number" not in p.read()
