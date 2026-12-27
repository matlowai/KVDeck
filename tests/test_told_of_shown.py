"""A file that the person shows again: the answers from before said that it does not exist, and the model believed itself. The model is played."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import old_answers
from kvlink.studio.kernel import StudioKernel

from test_undo_of_a_run import Says, kernel, run  # noqa: F401

NOTE = "Since this answer you may see "


def human(k: StudioKernel) -> dict[str, str]:
    return {"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"}


def hide(k: StudioKernel, *patterns: str) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), "rules": [{"pattern": p, "mode": "deny"} for p in patterns]}, human(k))


def told(k: StudioKernel, view: Any = None) -> list[str]:
    turns = next(t["turns"] for t in k.threads.values() if t["turns"])
    return [t["assistant"] for t in old_answers.without_hidden(k, turns, view or k.model_view())[0]]


def test_the_answer_from_before_says_it_and_a_later_one_does_not(kernel: Any) -> None:  # noqa: F811
    hide(kernel, "src/b.py")
    run(kernel)
    assert not kernel.model_may_see("src/b.py") and NOTE not in str(told(kernel))
    hide(kernel)
    assert told(kernel)[-1].endswith("[Since this answer you may see src/b.py. Before, it was hidden from you, so what was said until here about what there is can be wrong.]")
    tid = next(i for i, t in kernel.threads.items() if t["turns"])
    list(kernel.run_coding_agent_turn(message="And now?", thread_id=tid))
    assert [NOTE in a for a in told(kernel)] == [True, False]


def test_the_next_question_carries_it(kernel: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    hide(kernel, "src/b.py")
    run(kernel)
    hide(kernel)
    asked: list[str] = []
    monkeypatch.setattr(kernel.adapter, "stream_completion", lambda *a, **kw: (asked.append(json.dumps([a, kw], default=str)), iter([{"type": "content", "delta": "ok"}, {"type": "done", "finish_reason": "stop"}]))[1])
    list(kernel.run_coding_agent_turn(message="And now?", thread_id=next(i for i, t in kernel.threads.items() if t["turns"])))
    assert NOTE + "src/b.py" in asked[0]


def test_hidden_again_it_is_not_named(kernel: Any) -> None:  # noqa: F811
    hide(kernel, "src/b.py")
    run(kernel)
    hide(kernel)
    hide(kernel, "src/b.py")
    assert "src/b.py" not in str(told(kernel))
    hide(kernel, "src/*.py")
    assert "src/b.py" not in str(told(kernel))


def test_what_was_never_hidden_or_is_not_there_is_no_news(kernel: Any) -> None:  # noqa: F811
    run(kernel)
    hide(kernel, "src/gone.py", "src/*.txt")
    hide(kernel)
    assert NOTE not in str(told(kernel))


def test_an_answer_that_is_left_out_stays_as_it_is(kernel: Any) -> None:  # noqa: F811
    run(kernel)
    kernel.threads[next(i for i, t in kernel.threads.items() if t["turns"])]["turns"][0]["receipt"]["behind"] = ["src/a.py"]
    hide(kernel, "src/a.py", "src/b.py")
    hide(kernel, "src/a.py")
    assert told(kernel) == [old_answers.WITHHELD]


def test_after_a_restart(kernel: Any) -> None:  # noqa: F811
    hide(kernel, "src/b.py")
    run(kernel)
    hide(kernel)
    state, ws = kernel.state_dir, kernel.workspace_root
    kernel.close()
    k = StudioKernel(ws, adapter=Says(), state_dir=state)
    try:
        assert NOTE + "src/b.py" in told(k)[-1]
    finally:
        k.close()


def test_show_it_of_the_page(kernel: Any) -> None:  # noqa: F811
    """The line about a hidden file that was renamed has this button. The name is the new one."""
    hide(kernel, "src/b.py")
    run(kernel)
    Path(kernel.workspace_root / "src/b.py").rename(kernel.workspace_root / "src/d.py")
    kernel.guardrails.found_names()
    assert not kernel.model_may_see("src/d.py")
    kernel.guardrails.show_it(["src/d.py"])
    old_answers.person_showed(kernel, ["src/d.py"])
    assert NOTE + "src/d.py" in told(kernel)[-1]
