"""Sets of loaded files that the person saves under a name, while the project is open in two KVDecks."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from kvlink.studio import named_sets
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

TEXT = "one\ntwo\nthe secret line\nthree\n"


@pytest.fixture
def two(tmp_path: Path):  # type: ignore[no-untyped-def]
    ws = tmp_path / "project"
    ws.mkdir()
    for name in ("a.md", "b.md"):
        (ws / name).write_text(TEXT)
    made = []

    def window(**more: object) -> StudioKernel:
        made.append(StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), guardrails=GuardrailsEngine(ws), state_dir=tmp_path / "state", **more))
        return made[-1]
    yield window
    for k in made:
        k.close()


def names(k: StudioKernel) -> list[str]:
    return [s["name"] for s in k.list_snapshots()]


def cut(k: StudioKernel, name: str) -> None:
    k.mount_file(name)
    at = TEXT.index("the secret line")
    assert k.cut_from_editor(name, at, at + 15, "the secret line")["ok"]


def test_the_first_cut_in_one_window_leaves_the_sets_of_the_other(two) -> None:  # type: ignore[no-untyped-def]
    a, b = two(), two()
    a.mount_file("b.md")
    a.save_snapshot("mine")
    cut(b, "a.md")
    assert names(a) == names(b) == names(two()) == ["mine"]
    assert json.loads(a.snapshots_path.read_text())["cuts_made"] is True
    a.save_snapshot("second")  # the window that has not heard of the cut keeps the mark for it
    assert json.loads(a.snapshots_path.read_text())["cuts_made"] is True and names(b) == ["mine", "second"]


def test_saved_and_deleted_in_turns(two) -> None:  # type: ignore[no-untyped-def]
    a, b = two(), two()
    one = a.save_snapshot("one")["snapshot"]["id"]
    b.save_snapshot("two")
    a.save_snapshot("three")
    b.delete_snapshot(one)
    assert names(a) == names(b) == names(two()) == ["two", "three"]
    with pytest.raises(KeyError):
        a.restore_snapshot(one)
    assert b.restore_snapshot(a.list_snapshots()[0]["id"])["ok"]


def test_many_at_the_same_time_are_all_there(two) -> None:  # type: ignore[no-untyped-def]
    a, b = two(), two()
    ts = [threading.Thread(target=k.save_snapshot, args=(f"{n}{i}",)) for i in range(8) for n, k in (("a", a), ("b", b))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(names(two())) == sorted(f"{n}{i}" for i in range(8) for n in "ab")


def test_what_the_disk_does_not_take_is_said_and_stays_here(two, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    a, b = two(), two()
    a.save_snapshot("before")
    told: list[str] = []
    monkeypatch.setattr(a, "emit", lambda kind, data, **_: told.append(str(data.get("text"))) if kind == "notice" else None)

    def full(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(named_sets.os, "replace", full)
        assert a.save_snapshot("not kept")["ok"]
    assert "could not be written" in told[0] and names(a) == ["before", "not kept"] and names(b) == ["before"]
    b.save_snapshot("later")
    assert names(a) == ["before", "later", "not kept"] and not [p for p in os.listdir(a.snapshots_path.parent) if p.endswith(".tmp")]


def test_a_kernel_that_keeps_nothing_writes_nothing(two) -> None:  # type: ignore[no-untyped-def]
    a, guest = two(), two(auto_persist=False)
    a.save_snapshot("mine")
    guest.save_snapshot("for now")
    assert names(guest) == ["mine", "for now"] and names(a) == ["mine"]
