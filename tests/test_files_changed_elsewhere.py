"""A question is about the files as they are on disk, whoever has changed them."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import RevisionConflictError, StudioKernel
from test_hidden_from_models import TextOnly


@pytest.fixture
def k(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "a.md").write_text("The birch grows.\n")
    (ws / "b.md").write_text("The ash grows.\n")
    for i in range(3):
        (ws / f"src/m{i}.py").write_text(f"LIMIT_{i} = 10\n")
    (ws / "data.json").write_text(json.dumps({"tree": "birch", "bird": "wren"}))
    kernel = StudioKernel(ws, adapter=TextOnly(), state_dir=tmp_path / "state", guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
    yield kernel
    kernel.close()


def asked(k: StudioKernel) -> str:
    return json.dumps(k.compose_chat_context("What grows?")["messages"], ensure_ascii=False)


def lines(k: StudioKernel) -> list[str]:
    return [e["payload"]["text"] for e in k.event_journal.replay_after(0, principal="human")["events"] if e["payload"].get("quiet")]


def test_a_new_text_and_one_line_about_it(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.mount_file("b.md")
    order = [b["id"] for b in k.active_bricks]
    assert "The birch" in asked(k) and lines(k) == []
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    text = asked(k)
    assert "The rowan" in text and "The birch" not in text and "The ash" in text
    assert [b["id"] for b in k.active_bricks] == order
    asked(k)
    assert lines(k) == ["a.md: changed on disk, read again"]


def test_a_streamed_question_too(k: StudioKernel) -> None:
    k.mount_file("a.md")
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    list(k.stream_chat("What grows?", enable_tools=False))
    assert "The rowan" in next(b for b in k.active_bricks if b.get("file") == "a.md")["content"]


def test_same_size_and_time(k: StudioKernel) -> None:
    f = k.workspace_root / "a.md"
    k.mount_file("a.md")
    asked(k)
    st = f.stat()
    time.sleep(0.02)
    f.write_text("The larch grows.\n")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert f.stat().st_size == st.st_size and "The larch" in asked(k)


def test_a_file_that_is_gone_is_not_in_the_question(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.mount_file("b.md")
    (k.workspace_root / "a.md").unlink()
    text = asked(k)
    assert "The birch" not in text and "The ash" in text and [b["file"] for b in k.active_bricks if b.get("file")] == ["b.md"]
    assert lines(k) == ["a.md: not on disk now. It comes back by itself when it is there again"]


def test_nothing_is_read_while_nothing_changes(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    k.mount_file("a.md")
    os.utime(k.workspace_root / "a.md", (1, 1))
    time.sleep(0.06)
    k.read_changed_files()
    read = []
    old = k.guardrails.safe_read_text
    monkeypatch.setattr(k.guardrails, "safe_read_text", lambda *a, **kw: read.append(a) or old(*a, **kw))
    assert k.read_changed_files() == [] and read == []
    os.utime(k.workspace_root / "a.md", (2, 2))
    revision = k.bus_revision
    assert k.read_changed_files() == [] and len(read) == 1 and k.bus_revision == revision


def test_a_file_in_a_packed_group_stays_there(k: StudioKernel) -> None:
    from kvlink.studio.kernel import _content_hash
    names = [f"src/m{i}.py" for i in range(3)]
    for n in names:
        k.mount_file(n)
    texts = {n: (k.workspace_root / n).read_text() for n in names}
    body = "\n".join(f"### FILE: {n}\n{t.rstrip()}\n" for n, t in texts.items()) + "\n"
    k.active_bricks = [{**k.active_bricks[0], "id": "crate_src", "entity_id": "crate_src", "kind": "crate", "file": None, "title": "crate:src", "crate_dir": "src",
                        "members": names, "member_contents": texts, "member_hashes": {n: _content_hash(t) for n, t in texts.items()},
                        "content": body, "content_hash": _content_hash(body)}]
    assert k.read_changed_files() == []
    (k.workspace_root / "src/m1.py").write_text("LIMIT_1 = 99\n")
    k.read_changed_files()
    assert [b["id"] for b in k.active_bricks] == ["crate_src"] and k.active_bricks[0]["members"] == names
    assert "LIMIT_1 = 99" in k.active_bricks[0]["content"] and "LIMIT_1 = 10" not in k.active_bricks[0]["content"]
    (k.workspace_root / "src/m1.py").unlink()
    k.read_changed_files()
    assert k.active_bricks[0]["members"] == ["src/m0.py", "src/m2.py"] and "LIMIT_1" not in k.active_bricks[0]["content"]


def test_a_loaded_part_of_a_file(k: StudioKernel) -> None:
    k.mount_subdoc("data.json", slice_key="tree")
    assert k.read_changed_files() == []
    (k.workspace_root / "data.json").write_text(json.dumps({"tree": "birch", "bird": "robin"}))
    assert k.read_changed_files() == []  # not in that part
    (k.workspace_root / "data.json").write_text(json.dumps({"tree": "rowan", "bird": "robin"}))
    text = asked(k)
    assert "rowan" in text and "birch" not in text and len(k.active_bricks) == 1


def test_a_brick_that_was_taken_out(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "a.md"))
    assert [b["file"] for b in k.vault_bricks.values()] == ["a.md"]
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    k.read_changed_files()
    assert [b["content"] for b in k.vault_bricks.values()] == ["The rowan grows.\n"] and not [b for b in k.active_bricks if b.get("file")]


def test_what_was_cut_out_does_not_come_back(k: StudioKernel) -> None:
    f = k.workspace_root / "a.md"
    f.write_text("The birch grows.\nThe code is 4711.\n")
    k.mount_file("a.md")
    b = next(b for b in k.active_bricks if b.get("file") == "a.md")
    k.excise_brick_range(b["id"], 17, 34)
    assert "4711" not in asked(k) and lines(k) == []
    f.write_text("The rowan grows.\nThe code is 4711.\n")
    text = asked(k)
    assert "4711" not in text and "The rowan" in text and "4711" not in asked(k)
    assert lines(k) == ["a.md: changed on disk, read again"]


def test_a_new_hiding_tag_counts_for_this_question(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.mount_file("b.md")
    (k.workspace_root / "a.md").write_text("---\ntags: [private]\n---\nThe rowan grows.\n")
    text = asked(k)
    assert "rowan" not in text and "birch" not in text and "The ash" in text


def test_an_editor_with_the_old_text_cannot_save_over_it(k: StudioKernel) -> None:
    k.mount_file("a.md")
    revision = k._file_revisions.get("a.md", 1)
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    k.read_changed_files()
    with pytest.raises(RevisionConflictError):
        k.write_file("a.md", "The birch grows tall.\n", expected_revision=revision)


def test_a_note_that_names_a_file_keeps_its_own_text(k: StudioKernel) -> None:
    k.graph.upsert_entity({"id": "note_a", "kind": "note", "title": "About a", "content": "My own words.", "uri": "", "tags": []})
    k.mount_entity("note_a")
    next(b for b in k.active_bricks if b["id"] == "note_a")["file"] = "a.md"
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    k.read_changed_files()
    assert "My own words." in next(b for b in k.active_bricks if b["id"] == "note_a")["content"]


def test_a_part_that_was_put_back_by_its_number(k: StudioKernel) -> None:
    part = k.mount_subdoc("data.json", slice_key="tree")["brick"]["id"]
    k.evict_brick(part)
    k.mount_entity(part)
    (k.workspace_root / "data.json").write_text(json.dumps({"tree": "rowan", "bird": "robin"}))
    text = asked(k)
    assert part in [b["id"] for b in k.active_bricks] and "rowan" in text and "birch" not in text
