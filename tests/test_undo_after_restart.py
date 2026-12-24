"""Undo after a restart: the same steps, the same checks, no text of a hidden file on the disk. CPU only."""
from __future__ import annotations

import collections
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import undo_kept

from test_deck_after_restart import NAMES, Studio, deck, hide, text


@pytest.fixture()
def s(tmp_path: Path) -> Iterator[Studio]:
    studio = Studio(tmp_path)
    yield studio
    for k in studio.open:
        k.close()


def again(s: Studio, killed: bool = True) -> Any:
    if killed:  # the system lets go of what a killed process held
        import os

        kept = s.k.undo_kept
        if kept._owner is not None:
            os.close(kept._owner)
        kept._owner = kept._db = None
    return s.again(killed)


def save(s: Studio, name: str, words: str) -> None:
    s.k.write_file(f"{name}.md", words, actor="human")


def on_disk(s: Studio) -> bytes:
    return b"".join(p.read_bytes() for p in s.st.glob("undo_*"))


def stored(s: Studio) -> bytes:
    import zlib

    db = sqlite3.connect(next(s.st.glob("undo_*.db")))
    try:
        return b"".join(zlib.decompress(d) for (d,) in db.execute("SELECT data FROM texts"))
    finally:
        db.close()


@pytest.mark.parametrize("killed", [True, False])
def test_saves_are_taken_back_one_after_the_other(s: Studio, killed: bool) -> None:
    save(s, "ash", "one\n")
    save(s, "ash", "two\n")
    k = again(s, killed)
    assert k.undo_event()["ok"] and (s.ws / "ash.md").read_text() == "one\n"
    k = again(s, killed)
    assert k.undo_event()["ok"] and (s.ws / "ash.md").read_text() == text("ash")
    assert not k.undo_event()["ok"] and not again(s, killed).undo_event()["ok"]


def test_a_new_file_goes_again_and_bytes_stay_exact(s: Studio) -> None:
    (s.ws / "odd.md").write_bytes(b"a\r\nb\xff\r\n")
    s.k.exchange_files({"new.md": b"new\n", "odd.md": b"x\n"}, {"new.md": None, "odd.md": b"a\r\nb\xff\r\n"}, label="Two files")
    k = again(s)
    assert k.undo_event()["ok"] and not (s.ws / "new.md").exists() and (s.ws / "odd.md").read_bytes() == b"a\r\nb\xff\r\n"


def test_never_over_a_text_that_came_later(s: Studio) -> None:
    save(s, "ash", "one\n")
    k = again(s)
    (s.ws / "ash.md").write_text("another editor\n", encoding="utf-8")
    res = k.undo_event()
    assert res["code"] == "CHANGED_SINCE" and (s.ws / "ash.md").read_text() == "another editor\n"


def test_the_deck_goes_back_too(s: Studio) -> None:
    ids = [s.k.mount_file(f"{n}.md")["brick"]["id"] for n in NAMES[:3]]
    was = [d[1] for d in deck(s.k)]
    s.k.evict_brick(ids[1], exact_only=True)
    k = again(s)
    assert k.undo_event()["ok"] and [d[1] for d in deck(k)] == was
    assert k.undo_event()["ok"] and [d[1] for d in deck(k)] == was[:2]
    assert [d[1] for d in deck(again(s))] == was[:2]


def test_a_file_that_is_gone_is_named(s: Studio) -> None:
    ids = [s.k.mount_file(f"{n}.md")["brick"]["id"] for n in NAMES[:2]]
    s.k.evict_brick(ids[0], exact_only=True)
    with s.k._lock:
        s.k.vault_bricks.clear()
    s.k._save_persisted_vault()
    (s.ws / "ash.md").unlink()
    k = again(s)
    res = k.undo_event()
    assert res["ok"] and "Not loaded: ash.md" in res["label"] and [d[1] for d in deck(k)] == ["birch.md"]


def test_no_text_of_a_hidden_file_stays(s: Studio) -> None:
    (s.ws / "ash.md").write_text("SECRET_ONE " * 5, encoding="utf-8")
    save(s, "ash", "one\n")
    save(s, "birch", "two\n")
    assert b"SECRET_ONE" in stored(s)
    pol = s.k.guardrails.get_policy()
    pol["rules"].append({"pattern": "ash.md", "mode": "deny", "reason": "x"})
    s.k.update_guardrails_policy(pol, headers={"X-Studio-Human-Token": s.k.guardrails.human_token, "Host": "127.0.0.1"})
    assert b"SECRET_ONE" not in stored(s)
    k = again(s)
    assert k.undo_event()["ok"] and (s.ws / "birch.md").read_text() == text("birch")
    res = k.undo_event()
    assert res["code"] == "NOT_KEPT" and "Saved ash.md" in res["error"] and "hidden" in res["error"]
    assert (s.ws / "ash.md").read_text() == "one\n"


def test_a_rule_that_came_while_nothing_ran(s: Studio) -> None:
    (s.ws / "ash.md").write_text("SECRET_ONE " * 5, encoding="utf-8")
    save(s, "ash", "one\n")
    hide(s.k, "ash.md")  # past Studio's own door, as an editor would do it
    k = again(s)
    assert b"SECRET_ONE" not in stored(s) and k.undo_event()["code"] == "NOT_KEPT"


def test_the_oldest_leave_when_the_disk_is_small(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    use = collections.namedtuple("use", "total used free")
    monkeypatch.setattr(undo_kept.shutil, "disk_usage", lambda p: use(1, 1, 2_500_000))  # a share of 25 kB
    for i in range(5):
        (s.ws / f"b{i}.md").write_bytes(os.urandom(5000).hex().encode())
        save(s, f"b{i}", "small\n")
    k = again(s)
    kept = [e["label"] for e in k.undo_stack]
    assert kept and kept[-1] == "Saved b4.md" and "Saved b0.md" not in kept and len(stored(s)) < 60_000


@pytest.mark.parametrize("harm", ["rubbish", "empty", "rows", "text"])
def test_a_damaged_file_does_no_harm(s: Studio, harm: str) -> None:
    save(s, "ash", "one\n")
    path = next(s.st.glob("undo_*.db"))
    again(s, killed=False).close()
    if harm in ("rubbish", "empty"):
        path.write_bytes(b"no database at all " * 400 if harm == "rubbish" else b"")
    else:
        db = sqlite3.connect(path)
        if harm == "text":
            db.execute("UPDATE texts SET data=x'00'")
        else:
            db.execute("UPDATE steps SET said='{\"id\": 1, \"kind\": \"file_write\", \"label\": \"x\", \"ts\": 1, \"revert\": {\"path\": \"../../x\"}}'")
            db.execute("INSERT INTO steps VALUES('y', 9, '[', '[]')")
        db.commit()
        db.close()
    k = s.again()
    assert not k.undo_event()["ok"] and (s.ws / "ash.md").read_text() == "one\n"
    save(s, "ash", "two\n")
    assert again(s).undo_event()["ok"] and (s.ws / "ash.md").read_text() == "one\n"


def test_a_second_studio_does_not_throw_out_the_steps_of_the_first(s: Studio) -> None:
    save(s, "ash", "one\n")
    second = s.start()
    second.write_file("birch.md", "two\n", actor="human")
    assert second.undo_event()["ok"]
    assert [e["label"] for e in again(s).undo_stack] == ["Saved ash.md"]


def test_only_the_owner_may_read_it(s: Studio) -> None:
    save(s, "ash", "one\n")
    assert all(p.stat().st_mode & 0o077 == 0 for p in s.st.glob("undo_*"))
    assert shutil.disk_usage(s.st).free > 0
