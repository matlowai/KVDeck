"""Two changes in one tick of the clock: the time of the file stays the same, and the second one still counts."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvlink.studio import file_tags, guardrails
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import k, rule  # noqa: F401


class Clock:
    """All files and folders in the project show one time, as when everything happens in one tick."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1_900_000_000_000_000_000
        self.stat, self.path_stat = os.stat, Path.stat
        monkeypatch.setattr(file_tags.time, "time_ns", lambda: self.now)
        monkeypatch.setattr(os, "stat", lambda *a, **kw: self.shown(self.stat(*a, **kw)))
        monkeypatch.setattr(Path, "stat", lambda p, **kw: self.shown(self.path_stat(p, **kw)))
        self.changed = self.now

    def shown(self, st: os.stat_result) -> os.stat_result:
        row = list(st)
        row[1] = 7  # and one inode number
        extra = {n: getattr(st, n) for n in dir(st) if n.startswith("st_") and n not in ("st_ino",)}
        extra.update(st_mtime_ns=self.changed, st_ctime_ns=self.changed, st_mtime=self.changed / 1e9, st_ctime=self.changed / 1e9)
        return os.stat_result(row, extra)


def test_a_time_close_to_the_look_is_not_trusted() -> None:
    assert not file_tags.settled(1_000_000_000, 1_000_000_000) and not file_tags.settled(1_000_000_000, 1_049_000_000)
    assert not file_tags.settled(2_000_000_000, 1_000_000_000)  # a drive whose clock is ahead: slower, but right
    assert file_tags.settled(1_000_000_000, 1_051_000_000)
    assert guardrails.settled is file_tags.settled


def test_a_link_a_tag_and_a_rule_in_the_same_tick(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = k.workspace_root
    rule(k, locked_paths=["way/one.md"])
    (ws / "new.md").write_text("---\ntags: [aaaaaaa]\n---\nx")
    (ws / "way").symlink_to("src")
    Clock(monkeypatch)
    assert k.model_may_see("one.md") and k.model_may_see("new.md") and k.model_may_see("two.md")
    (ws / "way").unlink()
    (ws / "way").symlink_to(".")
    assert not k.model_may_see("one.md")
    (ws / "new.md").write_text("---\ntags: [private]\n---\nx")
    assert not k.model_may_see("new.md")
    raw = json.loads(k.guardrails.policy_path.read_text())
    k.guardrails.policy_path.write_text(json.dumps({**raw, "locked_paths": ["way/two.md"]}, indent=2) + "\n")
    assert not k.model_may_see("two.md")
