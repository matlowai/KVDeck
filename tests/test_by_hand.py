"""Files by hand in the tree: new, another name or place, delete, and what Undo does with each of them. The real server, CPU only."""
from __future__ import annotations

import json
import os
import stat
import time
import urllib.error
import urllib.request

import pytest

from kvlink.studio import by_hand, undo_marks
from kvlink.studio.server import create_server

from test_brick_fronts import FrontAdapter
from test_cut_from_editor import web  # noqa: F401
from test_file_tree import get


def post(web, path: str, body: dict, human: bool = True) -> tuple[int, dict]:  # noqa: F811
    req = urllib.request.Request(web.url + path, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", **({"X-Studio-Human-Token": web.token} if human else {})})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class Hand:
    def __init__(self, web) -> None:  # noqa: F811
        self.web, self.k, self.root = web, web.k, web.k.workspace_root

    def __call__(self, what: str, path: str = "", ok: bool = True, **more) -> dict:
        code, got = post(self.web, f"/api/studio/files/by_hand/{what}", {"path": path, **more})
        assert (code == 200) is ok, (what, path, got)
        return got

    def put(self, name: str, text: str | bytes = "one\ntwo\n") -> None:
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(text if isinstance(text, bytes) else text.encode())

    def text(self, name: str) -> str | None:
        return (self.root / name).read_text() if (self.root / name).is_file() else None

    def save(self, name: str, text: str) -> None:
        self.k.write_file(name, text, auto_mount_hot=False)

    def undo(self, step: str | None = None) -> dict:
        return self.k.undo_event(step)

    def rules(self, **rules) -> None:
        self.k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": self.web.token, "Content-Type": "application/json"})

    def seen(self, name: str) -> bool:
        """By a model, by every way: the rules, the list, and reading."""
        listed = name in [f["path"] for f in self.k.list_files(actor="agent")]
        try:
            self.k.read_file(name, actor="agent")
            read = True
        except FileNotFoundError:
            read = False
        assert listed == read == self.k.model_may_see(name), (name, listed, read)
        return listed


@pytest.fixture
def hand(web):  # noqa: F811
    return Hand(web)


# --- new ---

def test_a_new_file_and_undo(hand) -> None:
    got = hand("make", "src/deep/new.py")
    assert hand.text("src/deep/new.py") == "" and got["path"] == "src/deep/new.py"
    assert "new.py" in hand("make", "src/deep/new.py", ok=False)["error"]
    assert hand.undo(got["undo"])["ok"] and not (hand.root / "src").exists()


def test_undo_leaves_a_new_file_with_something_in_it(hand) -> None:
    step = hand("make", "a.py")["undo"]
    hand.put("a.py", "mine\n")
    res = hand.undo(step)
    assert not res["ok"] and "a.py was changed" in res["error"] and hand.text("a.py") == "mine\n"


def test_a_new_folder_is_seen_and_undo_takes_it_only_when_empty(hand) -> None:
    step = hand("make", "one/two", folder=True)["undo"]
    assert get(hand.web, "/api/studio/files?rest=1")[1]["empty"] == ["one/two"]
    hand.put("one/two/x.md")
    res = hand.undo(step)
    assert not res["ok"] and "There is something in one/two now" in res["error"]
    (hand.root / "one/two/x.md").unlink()
    assert hand.undo(step)["ok"] and not (hand.root / "one").exists()


@pytest.mark.parametrize("bad", ["", "..", "../x.py", "a/../../x.py", "/", ".git/config", ".kvstudio/guardrails.json", "a\0b", "f.txt/x.py", "x" * 300])
def test_names_that_cannot_be(hand, bad: str) -> None:
    hand.put("f.txt")
    hand.put("ok.py")
    for what, more in (("make", {"path": bad}), ("rename", {"path": "ok.py", "to": bad})):
        assert hand(what, more.pop("path"), ok=False, **more)["error"]
    assert hand.text("ok.py") and hand.text("f.txt") and not hand.k.undo_stack


# --- another name ---

def test_everything_goes_along(hand) -> None:
    text = "".join(f"line {i} of the plan\n" for i in range(30))
    hand.put("docs/plan.md", text)
    hand.put("docs/other.md", "see [plan](plan.md)\n")
    hand.k.mount_file("docs/plan.md")
    hand.k.add_comment("docs/plan.md", "look here", quote="line 3 of the plan", actor="human")
    hand.k.excise_selection("docs/plan.md", text.index("line 7"), text.index("line 8"), selected_text="line 7 of the plan\n") if hasattr(hand.k, "excise_selection") else None
    eid = next(b["id"] for b in hand.k.active_bricks if b.get("file") == "docs/plan.md")
    got = hand("rename", "docs/plan.md", to="papers/new plan.md")
    assert hand.text("papers/new plan.md") == text and not (hand.root / "docs/plan.md").exists() and got["text"] == "docs/plan.md is papers/new plan.md now."
    assert [b["id"] for b in hand.k.active_bricks if b.get("file") == "papers/new plan.md"] == [eid]
    assert [c["text"] for c in hand.k.list_comments(path="papers/new plan.md", actor="human")] == ["look here"]
    assert hand.undo()["ok"] and hand.text("docs/plan.md") == text and not (hand.root / "papers").exists()
    assert [b["id"] for b in hand.k.active_bricks if b.get("file") == "docs/plan.md"] == [eid] and hand.k.list_comments(path="docs/plan.md", actor="human")


def test_a_cut_goes_along_also_when_the_text_would_not_tell(hand) -> None:
    from test_cut_from_editor import marked

    hand.put("a.md", "SECRET-1234567 x\n")  # one line: too little to know it again by its text
    hand.k.mount_file("a.md")
    status, _ = hand.web(marked("SECRET-1234567 x\n", "SECRET-1234567"))
    assert status == 200 and "SECRET" not in hand.k.read_file("a.md", actor="agent")["content"]
    hand("rename", "a.md", to="b.md")
    assert "SECRET" not in hand.k.read_file("b.md", actor="agent")["content"]
    assert hand.undo()["ok"] and "SECRET" not in hand.k.read_file("a.md", actor="agent")["content"]


def test_a_taken_name_stays_as_it_is(hand, monkeypatch) -> None:
    hand.put("a.py", "a\n")
    hand.put("b.py", "b\n")
    hand.put("dir/x.py")
    assert hand("rename", "a.py", to="b.py", ok=False)["code"] == "EXISTS" and hand("rename", "a.py", to="dir", ok=False)["code"] == "EXISTS"
    monkeypatch.setattr(by_hand.os.path, "lexists", lambda p, real=os.path.lexists: real(p) and not str(p).endswith("b.py"))  # it comes in this very moment
    assert hand("rename", "a.py", to="b.py", ok=False)["code"] == "EXISTS"
    monkeypatch.undo()
    assert hand.text("a.py") == "a\n" and hand.text("b.py") == "b\n" and not hand.k.undo_stack


def test_without_the_flag_of_linux_nothing_is_written_over_either(tmp_path, monkeypatch) -> None:
    import errno

    monkeypatch.setattr(undo_marks, "_rename", lambda *a, **b: errno.ENOSYS)
    (tmp_path / "a").write_text("a")
    (tmp_path / "b").write_text("b")
    with pytest.raises(FileExistsError):
        undo_marks.new_name(tmp_path / "a", tmp_path / "b")
    undo_marks.new_name(tmp_path / "a", tmp_path / "A")
    assert (tmp_path / "A").read_text() == "a" and (tmp_path / "b").read_text() == "b"


def test_two_links_to_one_file_are_two_names(hand) -> None:
    hand.put("a.py", "a\n")
    os.link(hand.root / "a.py", hand.root / "A.py")
    assert hand("rename", "a.py", to="A.py", ok=False)["code"] == "EXISTS"
    assert sorted(p.name for p in hand.root.glob("?.py")) == ["A.py", "a.py"]


def test_capitals_only(hand) -> None:
    hand.put("readme.md", "r\n")
    hand("rename", "readme.md", to="README.md")
    assert hand.text("README.md") == "r\n" and hand.undo()["ok"] and hand.text("readme.md") == "r\n"


def test_a_folder_into_itself(hand) -> None:
    hand.put("a/x.py")
    assert "into itself" in hand("rename", "a", to="a/b", ok=False)["error"] and hand.text("a/x.py")
    assert hand("rename", "a", to="ab")["ok"] and hand.text("ab/x.py")


def test_undo_of_a_rename_keeps_what_was_written_since(hand) -> None:
    hand.put("a.py", "a\n")
    hand("rename", "a.py", to="b.py")
    hand.put("b.py", "by another program\n")
    assert hand.undo()["ok"] and hand.text("a.py") == "by another program\n" and hand.text("b.py") is None


def test_undo_of_a_rename_never_lands_on_a_new_file(hand) -> None:
    hand.put("a.py", "a\n")
    hand("rename", "a.py", to="b.py")
    hand.put("a.py", "new\n")
    res = hand.undo()
    assert not res["ok"] and res["error"].startswith("There is something else called a.py now, so b.py keeps its name.")
    assert hand.text("a.py") == "new\n" and hand.text("b.py") == "a\n"
    (hand.root / "a.py").unlink()
    assert hand.undo()["ok"] and hand.text("a.py") == "a\n"


def test_saves_before_and_after_a_rename_are_taken_back_in_any_order(hand) -> None:
    hand.put("a.py", "0\n")
    hand.save("a.py", "1\n")
    first = hand.k.undo_stack[-1]["id"]
    move = hand("rename", "a.py", to="b.py")["undo"]
    hand.save("b.py", "2\n")
    assert hand.k.last_step_in("b.py") and [hand.undo()["ok"] for _ in range(3)] == [True] * 3 and hand.text("a.py") == "0\n" and hand.text("b.py") is None
    # the rename first, by its button, then the later save, then the first one
    hand.save("a.py", "1\n")
    first = hand.k.undo_stack[-1]["id"]
    move = hand("rename", "a.py", to="b.py")["undo"]
    hand.save("b.py", "2\n")
    assert hand.undo(move)["ok"] and hand.text("a.py") == "2\n" and hand.undo()["ok"] and hand.text("a.py") == "1\n" and hand.undo()["ok"] and hand.text("a.py") == "0\n"
    # an old save, while the file has its new name
    hand.save("a.py", "1\n")
    first = hand.k.undo_stack[-1]["id"]
    hand("rename", "a.py", to="b.py")
    assert hand.undo(first)["ok"] and hand.text("b.py") == "0\n" and hand.undo()["ok"] and hand.text("a.py") == "0\n"


def test_there_and_back_and_a_name_that_a_deleted_file_had(hand) -> None:
    hand.put("a.py", "a0\n")
    hand.put("b.py", "b0\n")
    hand.save("a.py", "a1\n")
    hand.save("b.py", "b1\n")
    hand("delete", "b.py")
    hand("rename", "a.py", to="b.py")
    hand("rename", "b.py", to="c.py")
    hand("rename", "c.py", to="b.py")
    assert hand.text("b.py") == "a1\n"
    assert [hand.undo()["ok"] for _ in range(6)] == [True] * 6 and (hand.text("a.py"), hand.text("b.py")) == ("a0\n", "b0\n")


def test_a_folder_goes_with_all_that_is_in_it(hand) -> None:
    for name in ("src/a.py", "src/deep/b.py", "src/pic.png", "src/node_modules/x/y.js"):
        hand.put(name, b"\0bin" if name.endswith("png") else "x = 1\n")
    (hand.root / "src/void").mkdir()
    os.symlink("a.py", hand.root / "src/link.py")
    hand.k.mount_file("src/deep/b.py")
    hand.save("src/a.py", "x = 2\n")
    hand("rename", "src", to="lib/src2")
    assert not (hand.root / "src").exists() and os.readlink(hand.root / "lib/src2/link.py") == "a.py" and (hand.root / "lib/src2/void").is_dir()
    assert [b["file"] for b in hand.k.active_bricks if b.get("file")] == ["lib/src2/deep/b.py"]
    assert hand.k.last_step_in("lib/src2/a.py") and hand.undo()["ok"] and hand.undo()["ok"] and hand.text("src/a.py") == "x = 1\n" and not (hand.root / "lib").exists()
    assert (hand.root / "src/pic.png").read_bytes() == b"\0bin" and (hand.root / "src/node_modules/x/y.js").is_file()


def test_a_link_is_meant_itself(hand, tmp_path) -> None:
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/theirs.txt").write_text("theirs")
    hand.put("real.py", "real\n")
    os.symlink("real.py", hand.root / "link.py")
    os.symlink(tmp_path / "outside", hand.root / "out")
    hand("rename", "link.py", to="link2.py")
    assert os.readlink(hand.root / "link2.py") == "real.py" and hand.text("real.py") == "real\n"
    hand("delete", "link2.py")
    hand("delete", "out")
    assert hand.text("real.py") == "real\n" and (tmp_path / "outside/theirs.txt").read_text() == "theirs" and not (hand.root / "out").is_symlink()
    assert hand("make", "out2/x.py") and hand.undo()["ok"] and hand.undo()["ok"] and os.readlink(hand.root / "out") == str(tmp_path / "outside")
    assert hand("make", "out/x.py", ok=False)["code"] == "BAD_NAME" and not (tmp_path / "outside/x.py").exists()


# --- delete ---

def test_delete_and_undo(hand) -> None:
    hand.put("a.bin", b"\0\xff\1")
    hand.put("run.sh", "#!/bin/sh\n")
    (hand.root / "run.sh").chmod(0o755)
    hand.put("ro.txt", "ro\n")
    (hand.root / "ro.txt").chmod(0o444)
    for name in ("a.bin", "run.sh", "ro.txt"):
        data, mode = (hand.root / name).read_bytes(), stat.S_IMODE((hand.root / name).stat().st_mode)
        assert hand("delete", name, look=True)["text"] == f"Delete {name}? Undo brings it back." and (hand.root / name).exists()
        assert hand("delete", name)["text"] == f"Deleted: {name}." and not (hand.root / name).exists()
        assert hand.undo()["ok"] and (hand.root / name).read_bytes() == data and stat.S_IMODE((hand.root / name).stat().st_mode) == mode


def test_a_folder_with_everything_in_it(hand) -> None:
    hand.put("old/a.py")
    hand.put("old/deep/b.png", b"\0b")
    (hand.root / "old/void").mkdir(mode=0o700)
    os.symlink("a.py", hand.root / "old/link")
    os.symlink("deep", hand.root / "old/to_folder")
    assert hand("delete", "old", look=True)["text"] == "Delete old and the 4 files in it? Undo brings them back."
    hand("delete", "old")
    assert not (hand.root / "old").exists()
    assert hand.undo()["ok"] and hand.text("old/a.py") and (hand.root / "old/deep/b.png").read_bytes() == b"\0b"
    assert os.readlink(hand.root / "old/link") == "a.py" and os.readlink(hand.root / "old/to_folder") == "deep"
    assert stat.S_IMODE((hand.root / "old/void").stat().st_mode) == 0o700


def test_undo_of_delete_leaves_what_stands_there_again(hand) -> None:
    hand.put("a.py", "old\n")
    hand("delete", "a.py")
    hand.put("a.py", "new\n")
    assert not hand.undo()["ok"] and hand.text("a.py") == "new\n"


def test_what_undo_cannot_hold_goes_only_after_a_second_yes(hand, monkeypatch) -> None:
    from kvlink.studio import agent_runs

    monkeypatch.setattr(agent_runs, "_room", lambda: 3)
    hand.put("big.bin", "1234")
    look = hand("delete", "big.bin", look=True)
    assert look["for_good"] and look["text"].startswith("Delete big.bin for good? Undo cannot bring it back:")
    assert hand("delete", "big.bin", ok=False)["code"] == "NOT_KEPT" and hand.text("big.bin") == "1234"
    assert hand("delete", "big.bin", for_good=True)["undo"] is None and hand.text("big.bin") is None
    os.mkfifo(hand.root / "pipe")
    monkeypatch.undo()
    assert "pipe or a device" in hand("delete", "pipe", look=True)["text"]


def test_a_text_that_would_push_all_others_off_the_disk_stays_in_memory(hand, monkeypatch) -> None:
    hand.put("small.py", "0\n")
    hand.save("small.py", "1\n")
    hand.put("big.txt", os.urandom(4000))
    monkeypatch.setattr(type(hand.k.undo_kept), "room", lambda self: 2000)
    assert hand("delete", "big.txt", look=True)["text"].endswith("Undo brings it back, but only until KVDeck ends.")
    hand("delete", "big.txt")
    kept = hand.k.undo_kept.load()
    assert [bool(e.get("lost")) for e in kept] == [False, True] and kept[1]["left"] == ["big.txt"]
    assert hand.undo()["ok"] and (hand.root / "big.txt").stat().st_size == 4000


def test_a_file_that_changes_in_this_moment_is_not_deleted(hand, monkeypatch) -> None:
    hand.put("a/x.py", "x\n")
    hand.put("a/y.py", "y\n")
    real = hand.k._put_files

    def later(files, expected=None, **more):
        hand.put("a/y.py", "written meanwhile\n")
        return real(files, expected, **more)
    monkeypatch.setattr(hand.k, "_put_files", later)
    assert hand("delete", "a", ok=False)["code"] == "CHANGED" and hand.text("a/x.py") == "x\n" and hand.text("a/y.py") == "written meanwhile\n"


def test_a_loaded_file_comes_back_loaded(hand) -> None:
    hand.put("a.py", "a = 1\n")
    hand.k.mount_file("a.py")
    hand("delete", "a.py")
    assert not [b for b in hand.k.active_bricks if b.get("file") == "a.py"]
    assert hand.undo()["ok"]
    hand.k.read_changed_files()
    assert [b["content"] for b in hand.k.active_bricks if b.get("file") == "a.py"] == ["a = 1\n"]


# --- after a restart ---

def test_after_a_restart(hand, tmp_path) -> None:
    for name in ("a.py", "b.py"):
        hand.put(name, f"{name}\n")
    hand.put("old/x.py", "x\n")
    os.symlink("x.py", hand.root / "old/l")
    hand.save("a.py", "1\n")
    hand("rename", "a.py", to="deep/c.py")
    hand("delete", "old")
    hand("make", "void", folder=True)
    hand("make", "new.py")
    hand.k.close()
    srv = create_server(port=0, workspace=hand.root, state_dir=tmp_path / "state", adapter_override=FrontAdapter(), catalog_path=tmp_path / "c2.db")
    try:
        assert [srv.kernel.undo_event()["ok"] for _ in range(5)] == [True] * 5
        assert hand.text("a.py") == "a.py\n" and not (hand.root / "deep").exists() and os.readlink(hand.root / "old/l") == "x.py" and not (hand.root / "void").exists()
    finally:
        srv.kernel.close()
        srv.server_close()


# --- hidden files, and agents ---

NAMES = {"by its name": "vault/plan.md", "by the folder": "vault/plan.md", "by a pattern": "a/secret_plan.md", "our own list": "a/.env", "a lock": "vault/plan.md"}
RULES = {"by its name": {"rules": [{"pattern": "vault/plan.md", "mode": "confirm_write"}], "locked_paths": ["vault/plan.md"]}, "by the folder": {"locked_paths": ["vault"]},
         "by a pattern": {"locked_paths": ["**/secret_*"]}, "our own list": {}, "a lock": {"locked_paths": ["vault/plan.md"]}}


@pytest.mark.parametrize("how", NAMES)
@pytest.mark.parametrize("whole_folder", [False, True])
def test_a_hidden_file_stays_hidden(hand, how: str, whole_folder: bool) -> None:
    name = NAMES[how]
    hand.put(name, "The word is ZANZIBAR.\n")
    hand.put("open.md", "open\n")
    hand.rules(default_file_mode="rw", **RULES[how])
    assert not hand.seen(name) and hand.seen("open.md")
    old, new = (name.split("/")[0], "papers") if whole_folder else (name, "notes.md")
    seen: list[bool] = []
    real = undo_marks.new_name

    def look(a, b):
        real(a, b)
        seen.append(hand.k.model_may_see(f"papers/{name.split('/')[1]}" if whole_folder else new))  # in the very moment
    undo_marks.new_name = look
    try:
        got = hand("rename", old, to=new)
    finally:
        undo_marks.new_name = real
    now = f"papers/{name.split('/')[1]}" if whole_folder else new
    assert seen == [False] and hand.text(now) and not hand.seen(now)
    time.sleep(.06)
    assert not hand.seen(now) and ("hidden from models" in got["text"] or whole_folder and how in ("by a pattern", "our own list"))
    hand.save(now, "all another text\n") if how != "our own list" or not whole_folder else None
    assert not hand.seen(now)
    while hand.text(name) is None:
        assert hand.undo()["ok"]
    assert not hand.seen(name)
    hand.put(now, "another file\n")
    time.sleep(.06)
    assert hand.seen(now) or whole_folder and how in ("by a pattern", "our own list")  # no rule is left on a name that is free


def test_the_person_can_show_it(hand) -> None:
    hand.put(".env", "KEY=1234567890\n")
    hand("rename", ".env", to="env.txt")
    line = next(n for n in hand.k.guardrails.followed_notices() if "env.txt" in n["text"])
    assert line["button"] == "Show it" and not hand.seen("env.txt")
    hand.k.guardrails.show_it(["env.txt"])
    assert hand.seen("env.txt") and hand.undo()["ok"] and not hand.k.model_may_see(".env")


def test_a_name_that_no_rule_can_say(hand) -> None:
    hand.put(".env", "KEY=1234567890\n")
    assert "cannot keep it hidden" in hand("rename", ".env", to="a*b.txt", ok=False)["error"] and hand.text(".env") and hand.text("a*b.txt") is None
    assert not hand.k.guardrails.get_policy().get("followed")


def test_a_failed_rename_hides_nobody_else(hand) -> None:
    hand.put(".env", "KEY=1234567890\n")
    hand.put("b.txt", "b\n")
    hand("rename", ".env", to="b.txt", ok=False)
    assert hand.seen("b.txt")


def test_a_tag_and_a_hidden_name(hand) -> None:
    hand.put("a.md", "---\ntags: [secret]\n---\nThe word is ZANZIBAR.\n")
    hand.put("b.md", "b\n")
    hand.rules(default_file_mode="rw", deny_tags=["secret"], locked_paths=["vault"])
    hand("rename", "a.md", to="c.md")
    assert not hand.seen("c.md") and "c.md" not in hand.k.guardrails.get_policy()["locked_paths"]
    hand.k.mount_file("b.md")
    got = hand("rename", "b.md", to="vault/b.md")
    assert "Models cannot see it any more" in got["text"] and not hand.seen("vault/b.md") and "vault/b.md" not in {b.get("file") for b in hand.k.active_bricks}
    assert hand.undo()["label"].endswith("Models can see it again") and hand.seen("b.md")


def test_a_deleted_hidden_file_lies_nowhere_on_the_disk(hand, tmp_path) -> None:
    hand.put(".env", "KEY=ZANZIBAR-998877\n")
    assert hand("delete", ".env", look=True)["text"].endswith("but only until KVDeck ends.")
    hand("delete", ".env")
    for p in (tmp_path / "state").rglob("*"):
        assert not p.is_file() or b"ZANZIBAR" not in p.read_bytes(), p
    assert hand.undo()["ok"] and hand.text(".env") == "KEY=ZANZIBAR-998877\n" and not hand.k.model_may_see(".env")


def test_a_rule_that_does_not_go_along_is_said(hand) -> None:
    hand.put("conf/prod.yaml", "a: 1\n")
    hand.rules(default_file_mode="rw", rules=[{"pattern": "conf/*", "mode": "ro"}])
    assert "was for the old name" in hand("rename", "conf/prod.yaml", to="prod.yaml")["text"]


def test_only_the_person(hand) -> None:
    hand.put("a.py", "a\n")
    hand.put(".env", "b\n")
    said = set()
    for what, more in (("make", {"path": "x.py"}), ("rename", {"path": "a.py", "to": "b.py"}), ("delete", {"path": ".env", "look": True}), ("delete", {"path": "a.py"}),
                       ("replace", {"query": "a", "put": "b", "files": []}), ("nothing", {})):
        for human, actor in ((False, {}), (True, {"actor": "agent"})):
            code, got = post(hand.web, f"/api/studio/files/by_hand/{what}", {**more, **actor}, human=human)
            assert code == 403
            said.add(got["error"])
    assert len(said) <= 2 and sorted(p.name for p in hand.root.iterdir() if p.name != ".kvstudio") == [".env", "a.py"]


def test_no_name_of_a_hidden_file_reaches_an_agent(hand) -> None:
    hand.put("vault/zanzibar.md", "text\n")
    hand.rules(default_file_mode="rw", locked_paths=["vault"])
    hand("rename", "vault/zanzibar.md", to="kilimanjaro.md")
    hand("delete", "kilimanjaro.md")
    hand.undo()
    told = [hand.k.event_for_agents(e["legacy_type"], e["payload"]) for e in hand.k.event_journal.replay_after(0, principal="agent")["events"]]  # as the server sends them
    said = json.dumps(told) + json.dumps(hand.k.get_state(actor="agent"), default=str)
    for word in ("zanzibar", "kilimanjaro"):
        assert word not in said, said[max(0, said.index(word) - 300):said.index(word) + 60]


@pytest.mark.parametrize("place", ["mine", "all"])
def test_what_a_rule_keeps_from_everybody_does_not_go_with_its_folder(hand, place) -> None:
    hand.put("all/mine/x.txt", "x\n")
    hand.put("all/b.txt", "b\n")
    hand.rules(default_file_mode="rw", rules=[{"pattern": "all/mine/x.txt", "mode": "deny"}])
    name = {"mine": "all/mine", "all": "all"}[place]
    for what in ({"what": "rename", "to": "new"}, {"what": "delete", "look": True}, {"what": "delete"}, {"what": "delete", "for_good": True}):
        assert "all/mine/x.txt from everybody" in hand(path=name, ok=False, **what)["error"]
    assert hand.text("all/mine/x.txt") == "x\n" and hand("rename", "all/b.txt", to="b.txt")["ok"]


def test_a_folder_with_a_git_of_its_own(hand) -> None:
    """It may have another name, and Undo brings all of it back."""
    hand.put("sub/.git/config", "[core]\n")
    hand.put("sub/a.py", "a = 1\n")
    hand("rename", "sub", to="lib")
    assert hand.text("lib/.git/config") == "[core]\n" and hand.undo()["ok"] and hand.text("sub/.git/config") == "[core]\n"
    assert not hand("delete", "sub", look=True)["for_good"]
    hand("delete", "sub")
    assert not (hand.root / "sub").exists() and hand.undo()["ok"] and hand.text("sub/.git/config") == "[core]\n" and hand.text("sub/a.py") == "a = 1\n"
