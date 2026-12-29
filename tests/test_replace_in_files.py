"""Replace in all files: the preview, what is done, what is left out, and Undo. The real server, CPU only."""
from __future__ import annotations

import os
import urllib.parse

import pytest

from test_by_hand import Hand
from test_cut_from_editor import web  # noqa: F401
from test_file_tree import get


@pytest.fixture
def hand(web):  # noqa: F811
    return Hand(web)


def look(hand, q: str, put: str, **how) -> dict:
    code, got = get(hand.web, "/api/studio/files/search?" + urllib.parse.urlencode({"q": q, "put": put, "replace": 1, "in": "*", **{k: 1 for k in how}}))
    assert code == 200, got
    return {f["path"]: f for f in got["files"]}


def replace(hand, q: str, put: str, found: dict, skip: dict = {}, ok: bool = True, **how) -> dict:
    return hand("replace", ok=ok, query=q, put=put, files=[{"path": p, "mark": f["mark"], "hits": len(f["hits"]), "skip": skip.get(p, [])} for p, f in found.items()], **how)


def raw(hand, name: str) -> bytes:
    return (hand.root / name).read_bytes()


def test_what_is_shown_is_done_and_one_undo(hand) -> None:
    files = {"a.py": b"foo(1)\r\nx = foo + foo\r\n", "src/b.py": b"# foo\nfoobar\n# no end foo", "c.md": b"nothing\n"}
    for name, text in files.items():
        hand.put(name, text)
    found = look(hand, "foo", "bar", word=1)
    assert {p: len(f["hits"]) for p, f in found.items()} == {"a.py": 3, "src/b.py": 2} and all(h[5] == "bar" for f in found.values() for h in f["hits"])
    got = replace(hand, "foo", "bar", found, {"a.py": [1]}, word=True)
    assert (got["places"], got["files"], got["left"]) == (4, 2, {}) and got["text"] == "Replaced: 4 places in 2 files."
    assert raw(hand, "a.py") == b"bar(1)\r\nx = foo + bar\r\n" and raw(hand, "src/b.py") == b"# bar\nfoobar\n# no end bar"
    assert hand.undo(got["undo"])["ok"] and {n: raw(hand, n) for n in files} == files


@pytest.mark.parametrize("q,put,how,want", [
    ("a.b", r"$1\n$&", {}, r"$1\n$& aXb"), (r"a(.)b", r"<$1|$&|$0|$$|$12|$7|\t>", {"regex": True}, "<.|a.b|a.b|$|.2|$7|\t> <X|aXb|aXb|$|X2|$7|\t>"),
    (r"a(.)b (y)?", "[$2]", {"regex": True}, "[]aXb"), ("A.B", "", {}, " aXb"), ("A.B", "z", {"case": True}, None),
])
def test_words_and_patterns(hand, q: str, put: str, how: dict, want: str | None) -> None:
    hand.put("a.txt", "a.b aXb\n")
    found = look(hand, q, put, **how)
    if want is None:
        assert not found
        return
    replace(hand, q, put, found, **how)
    shown = "a.b aXb"
    for _, column, length, _, _, new in reversed(found["a.txt"]["hits"]):
        shown = shown[:column - 1] + new + shown[column - 1 + length:]
    assert raw(hand, "a.txt").decode() == f"{want}\n" == f"{shown}\n"


def test_a_new_line_in_a_pattern_gets_the_ends_of_the_file(hand) -> None:
    hand.put("a.txt", b"a;b\r\nc;d\r\n")
    replace(hand, ";", r"\n", look(hand, ";", r"\n", regex=1), regex=True)
    assert raw(hand, "a.txt") == b"a\r\nb\r\nc\r\nd\r\n"


def test_what_cannot_be_replaced_is_left_out_and_named(hand) -> None:
    for name in ("ok.py", "changed.py", "ro.py", "gone.py"):
        hand.put(name, "foo\n")
    hand.put("latin.txt", "foo \xe4\n".encode("latin-1"))
    os.symlink("ok.py", hand.root / "link.py")
    (hand.root / "ro.py").chmod(0o444)
    found = look(hand, "foo", "bar")
    assert {p: f["stays"] for p, f in found.items()} == {
        "changed.py": "", "gone.py": "", "ok.py": "", "ro.py": "is read-only", "latin.txt": "is not UTF-8 text", "link.py": "is a link"}
    hand.put("changed.py", "foo and more\n")
    (hand.root / "gone.py").unlink()
    got = replace(hand, "foo", "bar", found)
    assert (got["places"], got["files"]) == (1, 1) and set(got["left"]) == {*found} - {"ok.py"} and "changed.py (has changed since)" in got["text"]
    assert raw(hand, "changed.py") == b"foo and more\n" and raw(hand, "latin.txt") == b"foo \xe4\n" and (hand.root / "link.py").is_symlink() and raw(hand, "ro.py") == b"foo\n"
    assert raw(hand, "ok.py") == b"bar\n" and not (hand.root / "gone.py").exists()


def test_a_change_in_the_very_moment(hand, monkeypatch) -> None:
    for name in ("a.py", "b.py"):
        hand.put(name, "foo\n")
    found, real = look(hand, "foo", "bar"), hand.k._put_files

    def later(files, *a, **more):
        if "b.py" in files:
            hand.put("b.py", "foo, written meanwhile\n")
        return real(files, *a, **more)
    monkeypatch.setattr(hand.k, "_put_files", later)
    got = replace(hand, "foo", "bar", found)
    assert got["left"] == {"b.py": "has changed since"} and got["places"] == 1 and raw(hand, "b.py") == b"foo, written meanwhile\n" and raw(hand, "a.py") == b"bar\n"


def test_no_more_than_the_page_has_shown(hand, monkeypatch) -> None:
    from kvlink.studio import text_search

    hand.put("a.py", "foo " * 5 + "\n")
    found = text_search.look(str(hand.root), ["a.py"], "foo", False, False, False, put="x", most=3)
    assert found["more"] and len(found["files"][0]["hits"]) == 3
    got = replace(hand, "foo", "x", {"a.py": found["files"][0]})
    assert got["places"] == 3 and raw(hand, "a.py") == b"x x x foo foo \n"


def test_a_pattern_that_cannot_be_used_and_paths_outside(hand, tmp_path) -> None:
    (tmp_path / "theirs.py").write_text("foo\n")
    hand.put("a.py", "foo\n")
    found = look(hand, "foo", "bar")
    assert "cannot be used" in replace(hand, "(", "bar", found, ok=False, regex=True)["error"]
    for bad in ("../theirs.py", ".git/config", ".kvstudio/guardrails.json"):
        assert replace(hand, "foo", "bar", {bad: found["a.py"]}, ok=False)["ok"] is False
    assert (tmp_path / "theirs.py").read_text() == "foo\n" and raw(hand, "a.py") == b"foo\n"


def test_a_loaded_file_and_a_hidden_one(hand) -> None:
    hand.put("a.py", "foo\n")
    hand.put(".env", "foo=1\n")
    hand.k.mount_file("a.py")
    got = replace(hand, "foo", "bar", look(hand, "foo", "bar"))
    assert raw(hand, ".env") == b"bar=1\n" and [b["content"] for b in hand.k.active_bricks if b.get("file") == "a.py"] == ["bar\n"]
    assert not hand.k.model_may_see(".env") and not [b for b in hand.k.active_bricks if b.get("file") == ".env"]
    assert ".env" not in hand.k.undo_stack[-1]["label"] and hand.undo(got["undo"])["ok"] and raw(hand, ".env") == b"foo=1\n"
    assert [b["content"] for b in hand.k.active_bricks if b.get("file") == "a.py"] == ["foo\n"]


def test_undo_of_a_saved_file_with_passwords(hand) -> None:
    hand.put(".env", "a=1\n")
    hand.k.write_file(".env", "a=2\n", own=True)
    assert hand.k.last_step_in(".env") and hand.undo()["ok"] and raw(hand, ".env") == b"a=1\n"
