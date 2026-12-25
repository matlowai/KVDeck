"""A file that the person hides while a question is being prepared is not sent. Real files, several moments, eight at once.

The moments are the steps of a question, in the order in which they happen. The person hides the file right after the step
that is named (right before it, for `send_to_model`).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.studio import adapters
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import WORD, Bricks, by_tag, page, rule, text_of

HID = "src/x.md"
HIDE: dict[str, Callable[[StudioKernel], Any]] = {
    "tag written into the file": by_tag,
    "lock": lambda k: rule(k, locked_paths=[HID]),
    "rule": lambda k: rule(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": HID, "mode": "deny"}]),
    "rules file written by hand": lambda k: _by_hand(k),
}


def _by_hand(k: StudioKernel) -> None:
    path = k.guardrails.policy_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"locked_paths": ["src/x.md"]}', encoding="utf-8")


# step -> (name of the method, hide before it instead of after it)
MOMENTS = {
    "the first look at the loaded files": ("loaded_files", False),
    "the choice of what may go along": ("filter_bricks_for_view", False),
    "the plan of the fronts": ("_plan_fronts", False),
    "the picture of the card": ("get_vram_map_snapshot", False),
    "the join": ("sync_kv", False),
    "the composing of the question": ("compose_chat_context", False),
    "the last step before it leaves": ("send_to_model", True),
}


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for name in ("one", "two", "src/plain"):
        (ws / f"{name}.md").write_text(page(name.upper()))
    (ws / HID).write_text(page(WORD, "twist"))
    guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json")
    made = StudioKernel(ws, adapter=Bricks(), state_dir=tmp_path / "state", guardrails=guard)
    for name in ("one.md", HID, "two.md", "src/plain.md"):
        made.mount_file(name)
    yield made
    made.close()


def ask(k: StudioKernel, n: int, failed: list[str]) -> None:
    try:
        list(k.stream_chat("What is in it?", thread_id=f"t{n}", enable_tools=False, ephemeral=True, as_it_is=True))
    except Exception as e:  # "nothing was sent" is a good answer too; anything else is shown
        if "Nothing was sent" not in str(e):
            failed.append(repr(e))


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("moment", MOMENTS)
def test_hidden_at_this_moment_eight_at_once(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, moment: str, hide: str) -> None:
    name, before = MOMENTS[moment]
    ask(k, 100, failed := [])
    assert not failed and WORD in text_of(k)  # it goes along while nobody has hidden it
    k.adapter.asked.clear()

    real, done, gate, here = getattr(k, name), [], threading.Lock(), threading.local()

    def hide_once() -> None:
        with gate:
            if not done:
                HIDE[hide](k)
                done.append(True)

    def step(*a: Any, **kw: Any) -> Any:
        if getattr(here, "inside", False):  # hiding in Studio asks about files itself
            return real(*a, **kw)
        here.inside = True
        try:
            if before:
                hide_once()
                return real(*a, **kw)
            out = real(*a, **kw)
            hide_once()
            return out
        finally:
            here.inside = False

    monkeypatch.setattr(k, name, step)
    sent_after: list[str] = []
    stream = k.adapter.stream_completion

    def note(*a: Any, **kw: Any):
        hidden = bool(done)  # before the text is taken
        yield from stream(*a, **kw)
        if hidden:
            sent_after.append(k.adapter.asked[-1])

    k.adapter.stream_completion = note
    threads = [threading.Thread(target=ask, args=(k, n, failed)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert done, "this step is not part of a question"
    assert not failed and not any(t.is_alive() for t in threads)
    # What left after the person hid it: with `before`, also the first request of all.
    assert not any(WORD in text for text in (k.adapter.asked if before else sent_after))


@pytest.mark.parametrize("hide", HIDE)
def test_hidden_before_the_question_is_neither_compiled_nor_sent(k: StudioKernel, hide: str) -> None:
    k.adapter.texts.clear()
    HIDE[hide](k)
    failed: list[str] = []
    threads = [threading.Thread(target=ask, args=(k, n, failed)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not failed and k.adapter.asked and WORD not in text_of(k)
    assert not any(WORD in text for text in k.adapter.texts.values())


@pytest.mark.parametrize("hide", HIDE)
def test_hidden_while_a_changed_file_is_compiled_eight_at_once(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, hide: str) -> None:
    ask(k, 100, failed := [])
    k.adapter.asked.clear()
    (k.workspace_root / "two.md").write_text(page("CHANGED"))  # so the next question compiles
    real, done, gate, sent_after = k.adapter.extract_brick, [], threading.Lock(), []

    def compile_then_hide(*a: Any, **kw: Any) -> Any:
        out = real(*a, **kw)
        with gate:
            if not done and not out.get("cached"):
                HIDE[hide](k)
                done.append(True)
        return out

    monkeypatch.setattr(k.adapter, "extract_brick", compile_then_hide)
    stream = k.adapter.stream_completion

    def note(*a: Any, **kw: Any):
        hidden = bool(done)
        yield from stream(*a, **kw)
        if hidden:
            sent_after.append(k.adapter.asked[-1])

    k.adapter.stream_completion = note
    threads = [threading.Thread(target=ask, args=(k, n, failed)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert done and not failed and not any(t.is_alive() for t in threads)
    assert sent_after and not any(WORD in text for text in sent_after)
