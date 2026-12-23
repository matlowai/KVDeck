"""Whatever writes a file of the person back leaves the bytes of every line alone that was not changed.

Line ends of Windows, mixed ones, a byte order mark, bytes that are no text. CPU only.
"""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from kvlink.studio import adapters
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import RevisionConflictError, StudioKernel
from kvlink.studio.line_ends import BOM, as_before, plain, text_of
from kvlink.studio.reflection_engine import SessionReflectionEngine

from test_brick_fronts import FrontAdapter

BODY = "# one\nsecond line\n\nthe third is here\nfourth\nfifth, the last of all\n"


def mixed(text: str) -> bytes:
    ends = [b"\r\n", b"\n", b"\n", b"\r\n", b"\r"]
    return b"".join(line.encode() + ends[i % 5] for i, line in enumerate(text.split("\n")[:-1]))


KINDS = {
    "windows": BODY.replace("\n", "\r\n").encode(),
    "mixed": mixed(BODY),
    "mark": BOM + BODY.encode(),
    "mark and windows": BOM + BODY.replace("\n", "\r\n").encode(),
    "no text": BODY.replace("fourth", "fourth %").encode().replace(b"%", b"\xe9\xff"),
    "no line end at the end": BODY.replace("\n", "\r\n").encode()[:-2],
    "plain": BODY.encode(),
}


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    (tmp_path / "ws").mkdir()
    kernel = StudioKernel(tmp_path / "ws", adapter=FrontAdapter(), state_dir=tmp_path / "state")
    yield kernel
    kernel.close()


@pytest.fixture(params=KINDS)
def old(request, k) -> bytes:
    (k.workspace_root / "a.md").write_bytes(KINDS[request.param])
    return KINDS[request.param]


def now(k, name: str = "a.md") -> bytes:
    return (k.workspace_root / name).read_bytes()


def in_editor(data: bytes) -> str:
    """What an editor in the page, or a model, has and sends back."""
    return plain(text_of(data))


def changed(data: bytes) -> tuple[str, bytes]:
    """One word changed: as it is sent, and what has to be in the file."""
    return in_editor(data).replace("third", "THIRD"), data.replace(b"third", b"THIRD")


def test_save(k, old: bytes) -> None:
    text, want = changed(old)
    version = k.read_file("a.md")["content_hash"]
    saved = k.write_file("a.md", text, actor="human", expected_hash=version)
    assert now(k) == want
    again = k.write_file("a.md", in_editor(old), actor="human", expected_hash=saved["content_hash"])  # with the version from the answer
    assert now(k) == old and again["ok"]
    with pytest.raises(RevisionConflictError):
        k.write_file("a.md", text, actor="human", expected_hash=saved["content_hash"])


def test_undo_of_save(k, old: bytes) -> None:
    k.write_file("a.md", "something else\nentirely\n", actor="human")
    assert now(k) != old
    k.undo_event()
    assert now(k) == old


def test_commit(k, old: bytes) -> None:
    text, want = changed(old)
    (k.workspace_root / "b.md").write_bytes(old)
    version = k.read_file("a.md")["content_hash"]
    res = k.commit_files([{"path": "a.md", "content": text, "expected_hash": version}, {"path": "b.md", "content": in_editor(old)}], actor="human")
    assert now(k) == want and now(k, "b.md") == old and [c["path"] for c in res["committed"]] == ["a.md"]


def test_undo_of_commit(k, old: bytes) -> None:
    k.commit_files([{"path": "a.md", "content": "other\n"}, {"path": "new.md", "content": "new\n"}], actor="human")
    k.undo_event()
    assert now(k) == old and not (k.workspace_root / "new.md").exists()


def test_split(k, old: bytes) -> None:
    at = in_editor(old).index("the third")
    k.split_file("a.md", at, new_path="tail.md")
    cut = old.index(b"the third")
    end = old[old.index(b"fifth") + len("fifth, the last of all") :] or b"\r\n"
    assert now(k) == old[:cut] and now(k, "tail.md") == old[cut : old.index(b"fifth") + len("fifth, the last of all")] + end


def test_undo_of_split(k, old: bytes) -> None:
    k.split_file("a.md", 20, new_path="tail.md", new_title="The tail")
    k.undo_event()
    assert now(k) == old and not (k.workspace_root / "tail.md").exists()


def toolbox(k) -> CodingToolbox:
    return CodingToolbox(k, mode="kv_os", auto_approve_writes=True)


def test_edit_of_a_coding_run(k, old: bytes) -> None:
    box = toolbox(k)
    box.read_file(path="a.md")
    res = box.edit_file(path="a.md", old_text="the third is here\nfourth", new_text="the THIRD is here\nfourth")
    assert res["ok"] and now(k) == old.replace(b"third", b"THIRD")


def test_a_coding_run_writes_the_whole_file(k, old: bytes) -> None:
    text, want = changed(old)
    assert toolbox(k).write_file(path="a.md", content=text)["ok"] and now(k) == want


def test_what_is_loaded_is_what_is_in_the_file(k, old: bytes) -> None:
    k.mount_file("a.md")
    k.write_file("a.md", changed(old)[0], actor="human")
    assert next(b["content"] for b in k.active_bricks if b.get("file") == "a.md") == text_of(now(k))


def test_line_ends_that_are_meant_and_new_files(k) -> None:
    p = k.workspace_root / "a.md"
    p.write_bytes(b"one\ntwo\n")
    k.write_file("a.md", "one\r\ntwo\r\n", actor="human")
    assert p.read_bytes() == b"one\r\ntwo\r\n"
    assert as_before(b"a\r\nb\r\n", "a\nnew\nb\n") == b"a\r\nnew\r\nb\r\n"
    assert as_before(b"", "a\n") == b"a\n" and as_before(b"a\r\n", "") == b""


def test_lessons_are_added_at_the_end(tmp_path: Path) -> None:
    p = tmp_path / "lessons.md"
    p.write_bytes(BOM + b"# Mine\r\nmixed\nfile\r\n")
    engine = SessionReflectionEngine(lessons_path=p)
    engine.run_session_reflection({"session_id": "s1", "lessons": ["Read the file again after an edit."]}, persist_lessons=True)
    data = p.read_bytes()
    assert data.startswith(BOM + b"# Mine\r\nmixed\nfile\r\n\r\n## Session `s1`") and b"after an edit.\r\n" in data


def test_random_files_and_edits() -> None:
    """Nothing changed: the same bytes. Something changed: the text is the new one."""
    rnd = random.Random(1)
    for _ in range(8000):
        old = b"".join(rnd.choice([b"a", b"b", b"c", b"\xe9x", b"", b"\xc3\xa9"]) + rnd.choice([b"\n", b"\r\n", b"\r"]) for _ in range(rnd.randint(0, 8)))
        old = rnd.choice([b"", b"", BOM]) + old + rnd.choice([b"", b"end"])
        text = in_editor(old)
        assert as_before(old, text) == as_before(old, text_of(old)) == old
        i = rnd.randint(0, len(text))
        new = text[:i] + rnd.choice(["q", "\n", "zz\nz"]) + text[i + rnd.randint(0, 3) :]
        assert in_editor(as_before(old, new)).lstrip("\ufeff") == new.lstrip("\ufeff")


def test_a_big_file_does_not_take_long() -> None:
    import time

    old = b"".join(b"value %d\r\n" % i for i in range(60_000))
    t = time.perf_counter()
    assert as_before(old, in_editor(old)[::-1][:-1])
    assert time.perf_counter() - t < 5.0
