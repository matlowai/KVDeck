"""`kvdeck chat`: a question right after an edit gets the files that stand behind an old line as text. Same setting as in the studio."""
from __future__ import annotations

from typing import Any

import pytest

from kvlink.studio.adapters import HeliosAdapter
from test_os_brick_fronts import A, B, C, NAMES, runtime, serve, source, ws  # noqa: F401 (fixtures)


def question(rt: Any) -> tuple[list[str], list[str], str]:
    """(the files joined as pieces, the files whose text stands in the question, what the person is told)"""
    events = list(rt.run_turn("What is hidden_size in each file?"))
    text = "".join(str(m["content"]) for m in rt.engine.chats[-1]["messages"])
    return list(rt.engine.fronts()), [n for n in NAMES if f"FILE: {n}\n" in text], " ".join(e["text"] for e in events if e["type"] == "card_full")


@pytest.fixture
def rt(runtime: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    for n in NAMES:
        runtime.mount_file_text(n, (runtime.workspace_root / n).read_text())
    question(runtime)
    return runtime


def edit(rt: Any, size: int) -> None:
    (rt.workspace_root / A).write_text(source(A, size))


def test_text_when_nobody_has_chosen(rt: Any) -> None:
    edit(rt, 99)
    joined, text, said = question(rt)
    assert (joined, text) == ([A], [B, C]) and "went along as plain text" in said


def test_switched_off_everything_goes_as_stored(rt: Any) -> None:
    rt._workspace_config.update({"after_edit": "off"})
    edit(rt, 99)
    joined, text, said = question(rt)
    assert (joined, text) == (NAMES, []) and "stored before that" not in said


def test_the_due_files_go_as_text_until_they_are_compiled_again(rt: Any) -> None:
    rt._workspace_config.update({"after_edit": "text"})
    assert question(rt) == (NAMES, [], "")
    edit(rt, 99)
    joined, text, said = question(rt)
    assert joined == [A] and text == [B, C] and "alpha.py has changed, and 2 loaded files were stored before that. So they went along as plain text" in said
    assert "hidden_size = 17" in str(rt.engine.chats[-1]["messages"])
    while rt.repairs.step():
        pass
    assert question(rt) == (NAMES, [], "")


def test_a_hidden_file_does_not_go_along(rt: Any) -> None:
    rt._workspace_config.update({"after_edit": "text"})
    edit(rt, 99)
    (rt.workspace_root / ".kvdeckignore").write_text(f"{B}\n")
    rt.rules.guardrails.add_pattern("deny", B) if hasattr(rt.rules, "guardrails") else None
    monkey = rt.tools.may_refresh
    rt.tools.may_refresh = lambda rel: rel != B and monkey(rel)
    question(rt)
    assert 'beta 5' not in str(rt.engine.chats[-1]["messages"])


@pytest.mark.parametrize("how", ["text", "note"])
def test_too_slow_goes_as_stored(rt: Any, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)
    rt._workspace_config.update({"after_edit": how})
    edit(rt, 99)
    joined, text, said = question(rt)
    assert joined == NAMES and not text and "went along as stored" in said


def test_many_edits_in_one_answer_pay_the_limit_once(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    rt._workspace_config.update({"after_edit": "text"})
    edit(rt, 50)
    question(rt)
    due, _ = rt.repairs.due()
    from kvlink.join_table import estimate_tokens
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: sum(map(estimate_tokens, due.values())) / 0.4)
    rt.conversation.new_question("work")
    sent = []
    for step in range(20):
        edit(rt, 100 + step)
        rt.disk.look()
        sent.append(bool(rt._due_as_text()))
    assert sent == [True] * 2 + [False] * 18
    rt.conversation.new_question("the next question of the person")
    edit(rt, 200)
    rt.disk.look()
    assert rt._due_as_text(), "every question has its own second"
