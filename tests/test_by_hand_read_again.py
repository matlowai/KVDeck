"""What a second reader found in the files by hand (Dec 29, 2026), one test for each. The real server, CPU only."""
from __future__ import annotations

import os
import stat
import threading
import time

import pytest

from kvlink.studio import by_hand, text_search

from test_by_hand import hand, web  # noqa: F401
from test_pilot_rights import choose, quick, waiting  # noqa: F401
from test_pilots import world  # noqa: F401
from test_undo_of_a_run import kernel, meanwhile  # noqa: F401


def replace(k, query: str, put: str) -> dict:
    found = text_search.search(k, k.resolve_view(None, actor="human"), query=query, put=put)["files"]
    return by_hand.replace(k, {"query": query, "put": put, "files": [{"path": f["path"], "mark": f["mark"], "hits": len(f["hits"])} for f in found]})


def test_a_folder_that_gets_the_name_of_a_deleted_one(hand) -> None:
    """The step that knew both folders kept a wrong name after Undo of the rename, and could never be taken back."""
    hand.put("docs/x.txt", "Anna\n")
    hand.put("docs_new/y.txt", "Anna\n")
    replace(hand.k, "Anna", "Berta")
    hand("delete", "docs")
    hand("rename", "docs_new", to="docs")
    assert [hand.undo()["ok"] for _ in range(3)] == [True] * 3
    assert hand.text("docs/x.txt") == hand.text("docs_new/y.txt") == "Anna\n"


def test_undo_of_a_delete_after_the_folder_above_was_renamed(hand) -> None:
    hand.put("a/sub/x.txt")
    hand.put("a/keep.txt")
    (hand.root / "a/sub/void").mkdir()
    os.symlink("x.txt", hand.root / "a/sub/l")
    step = hand("delete", "a/sub")["undo"]
    hand("rename", "a", to="c")
    assert hand.undo(step)["ok"]
    assert (hand.root / "c/sub/void").is_dir() and os.readlink(hand.root / "c/sub/l") == "x.txt" and not (hand.root / "a").exists()
    assert hand.undo()["ok"] and hand.text("a/sub/x.txt")


def test_an_empty_folder_is_not_in_the_way(hand) -> None:
    hand.put("a/x.txt", "x\n")
    hand("rename", "a", to="b")
    hand.save("a/x.txt", "a late save\n")  # makes the folder again, and Undo of a save leaves it
    assert hand.undo()["ok"] and hand.undo()["ok"] and hand.text("a/x.txt") == "x\n"


def test_a_refused_delete_leaves_the_rights(hand) -> None:
    for name, mode in (("a/key.txt", 0o600), ("a/run.sh", 0o755), ("a/locked/f.txt", 0o644)):
        hand.put(name)
        (hand.root / name).chmod(mode)
    (hand.root / "a/locked").chmod(0o555)
    try:
        hand("delete", "a", ok=False)
        assert [stat.S_IMODE((hand.root / n).stat().st_mode) for n in ("a/key.txt", "a/run.sh")] == [0o600, 0o755]
    finally:
        (hand.root / "a/locked").chmod(0o755)


@pytest.mark.parametrize("name", [".env", "id_rsa", ".netrc", ".ssh/config", ".aws/credentials"])
def test_a_file_of_our_own_list_stays_hidden_after_the_next_change_of_a_rule(hand, name: str) -> None:
    hand.put(name, "KEY=abcdef\n")
    assert "stays hidden" in hand("rename", name, to="plain.txt")["text"] and not hand.seen("plain.txt")
    hand.rules(**{**hand.k.guardrails.get_policy(), "default_file_mode": "rw"})
    assert not hand.seen("plain.txt")


def test_for_good_does_not_reach_what_a_rule_keeps_from_everybody(hand) -> None:
    hand.put("z/aaa/s.txt")
    hand.put("z/locked/q.txt")
    hand.rules(rules=[{"pattern": "z/aaa/s.txt", "mode": "deny"}])
    (hand.root / "z/locked").chmod(0)
    try:
        assert "from everybody" in hand("delete", "z", ok=False, for_good=True)["error"] and hand.text("z/aaa/s.txt")
    finally:
        (hand.root / "z/locked").chmod(0o755)


def test_no_rename_from_which_nobody_comes_back(hand) -> None:
    hand.put("docs/a.txt")
    hand.rules(rules=[{"pattern": "private/a.txt", "mode": "deny"}])
    assert "from everybody" in hand("rename", "docs", ok=False, to="private")["error"] and hand.text("docs/a.txt")


def test_after_an_agent_took_a_rename_back(hand) -> None:
    """The person takes that Undo back: the file is as hidden as before, and the steps know its name."""
    hand.put(".env", "KEY=abcdef\n")
    hand.put("a.txt", "one\n")
    one = hand("rename", ".env", to="settings.txt")["undo"]
    two = hand("rename", "a.txt", to="b.txt")["undo"]
    hand.save("b.txt", "two\n")
    for step in (one, two):
        with hand.k.steps_of_an_agent(by="Helper", who="h", aside=False):
            assert hand.undo(step)["ok"]
    assert hand.undo()["ok"] and hand.undo()["ok"] and hand.text("b.txt") == "two\n"
    assert hand.text("settings.txt") and not hand.seen("settings.txt")
    assert hand.undo()["ok"] and hand.text("b.txt") == "one\n"


def test_an_agent_asks_before_it_takes_back_a_rename_from_a_locked_name(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    k, c = srv.kernel, world.client()
    choose(srv, "session")
    k.update_guardrails_policy({"rules": [{"pattern": "a.md", "mode": "ro"}]}, headers={"X-Studio-Human-Token": k.guardrails.human_token, "Content-Type": "application/json"})
    by_hand.rename(k, "a.md", "n2.md")
    c.tool("undo", wait=False)
    assert waiting(srv) and not (world.project / "a.md").exists()


def test_an_agent_does_not_bring_out_what_a_rename_hid(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    k, c = srv.kernel, world.client()
    choose(srv, "session")
    k.update_guardrails_policy({"locked_paths": ["papers/b.md"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token, "Content-Type": "application/json"})
    by_hand.rename(k, "docs", "papers")
    c.tool("undo", wait=False)
    assert (world.project / "papers/b.md").exists() and not k.model_may_see("papers/b.md")


@pytest.mark.parametrize("name", [".env", "id_rsa"])
def test_the_switch_for_files_with_passwords_goes_off_and_on(hand, name: str) -> None:
    hand.put(name, "KEY=abcdef\n")
    hand("rename", name, to="plain.txt")
    for on in (False, True):
        hand.k.guardrails.switches.set("hide_secret_files", on)
        hand.rules(**hand.k.guardrails.get_policy())
    assert not hand.seen("plain.txt")


def test_nobody_waits_for_the_model_server_when_a_loaded_file_gets_a_hidden_name(hand, monkeypatch) -> None:
    k = hand.k
    hand.put("a.txt", "SECRET\n")
    hand.rules(default_file_mode="rw", locked_paths=["vault"])
    k.mount_file("a.txt")
    asked, go = threading.Event(), threading.Event()
    monkeypatch.setattr(k.adapter, "evict_brick", lambda *a, **kw: (asked.set(), go.wait(20), {"ok": True})[2])
    renames = threading.Thread(target=by_hand.rename, args=(k, "a.txt", "vault/a.txt"))
    renames.start()
    try:
        assert asked.wait(20)
        got = []

        def looks() -> None:
            free = k._lock.acquire(timeout=5)
            got.append((free, "SECRET" in repr(k.active_bricks) + repr(k.vault_bricks)))
            if free:
                k._lock.release()

        other = threading.Thread(target=looks)
        other.start()
        other.join(10)
        assert got == [(True, False)]
    finally:
        go.set()
        renames.join(20)
    assert not hand.seen("vault/a.txt") and hand.undo()["ok"] and hand.seen("a.txt")


@pytest.mark.parametrize("does", ["delete", "replace", "save", "rename and save"])
def test_a_command_had_changed_the_file_before_the_person_did(kernel, tmp_path, does: str) -> None:  # noqa: F811
    """No step has the text from before the command. The person finds it in "Kept by Undo", and the file is named."""
    (kernel.workspace_root / "src/a.py").write_text("ORIGINAL Anna\n")
    began = tmp_path / "half"

    def person() -> None:
        while not began.exists():
            time.sleep(0.01)
        {"delete": lambda: by_hand.delete(kernel, "src/a.py"), "replace": lambda: replace(kernel, "Anna", "Berta"), "save": lambda: kernel.write_file("src/a.py", "mine\n"),
         "rename and save": lambda: (by_hand.rename(kernel, "src/a.py", "z.py"), kernel.write_file("z.py", "mine\n"))}[does]()

    from kvlink.studio import coding_tools
    real = coding_tools.CodingToolbox.look_before

    def look_before(self, *a, **kw):  # the command changes it after this look and before the person
        out = real(self, *a, **kw)
        (kernel.workspace_root / "src/a.py").write_text("half Anna\n")
        began.touch()
        return out

    with pytest.MonkeyPatch.context() as m:
        m.setattr(coding_tools.CodingToolbox, "look_before", look_before)
        step = meanwhile(kernel, tmp_path, person, "echo x > made.txt")
    assert (b"ORIGINAL Anna\n") in [kernel.shelf.text(r["sha"]) for r in kernel.shelf.all()] and "src/a.py" in step["left"]


def test_replace_says_how_long_its_undo_lasts(hand, monkeypatch) -> None:
    hand.put(".env", "Anna\n")
    hand.put("a.txt", "Anna\n")
    found = text_search.search(hand.k, hand.k.resolve_view(None, actor="human"), query="Anna", put="Berta")["files"]
    ask = lambda names: hand("replace", query="Anna", put="Berta", look=True, files=[{"path": f["path"], "mark": f["mark"], "hits": 1} for f in found if f["path"] in names])["text"]  # noqa: E731
    assert ask(["a.txt"]) == "" and ask([".env", "a.txt"]) == "For .env Undo works only until KVDeck ends." and hand.text("a.txt") == "Anna\n"
    monkeypatch.setattr(type(hand.k.undo_kept), "room", lambda self: 3)
    assert ask(["a.txt"]) == "Undo brings the old text back, but only until KVDeck ends."


def test_undo_of_an_older_rename_does_not_take_another_file(hand) -> None:
    hand.put("a.txt", "one\n")
    one = hand("rename", "a.txt", to="b.txt")["undo"]
    two = hand("rename", "b.txt", to="c.txt")["undo"]
    hand.put("b.txt", "another\n")
    assert "b.txt was renamed to c.txt after this step" in hand.undo(one)["error"] and hand.text("b.txt") == "another\n"
    (hand.root / "b.txt").unlink()
    assert hand.undo(two)["ok"]
    three = hand("delete", "b.txt")["undo"]
    hand.put("b.txt", "another\n")
    assert "b.txt was deleted after this step" in hand.undo(one)["error"] and hand.text("b.txt") == "another\n"
    (hand.root / "b.txt").unlink()
    assert hand.undo(three)["ok"] and hand.undo(one)["ok"] and hand.text("a.txt") == "one\n"


def test_a_part_that_cannot_be_deleted(hand) -> None:
    hand.put("z/a.txt")
    hand.put("z/locked/b.txt")
    hand.k.mount_file("z/a.txt")
    (hand.root / "z/locked").chmod(0)
    one = hand.k.command_begins()
    try:
        got = hand("delete", "z", for_good=True)
        assert got["text"] == "Only a part of z was deleted. z/locked stays (it cannot be read)." and got["stays"] and got["undo"] is None
        assert one.files["z/a.txt"] == (None, ()) and "z/locked/b.txt" not in one.files and "z/a.txt" not in {b.get("file") for b in hand.k.active_bricks}
        assert "Nothing was deleted: z/locked stays" in hand("delete", "z", ok=False, for_good=True)["error"]
    finally:
        hand.k.command_ends(one)
        (hand.root / "z/locked").chmod(0o755)
    assert hand.text("z/locked/b.txt")


def test_a_refused_delete_touches_nothing(hand) -> None:
    hand.put("a/one.txt")
    hand.put("a/locked/two.txt")
    (hand.root / "a/locked").chmod(0o555)
    was = (hand.root / "a/one.txt").stat()
    try:
        assert "nothing in a/locked may be changed" in hand("delete", "a", ok=False)["error"]
    finally:
        (hand.root / "a/locked").chmod(0o755)
    assert (hand.root / "a/one.txt").stat() == was and not hand.k.undo_stack


@pytest.mark.parametrize("to", ["b.txt", "vault/a.txt"])
def test_a_save_and_a_rename_in_the_same_moment(hand, monkeypatch, to: str) -> None:
    """The step of the save knows the new name, and nothing is loaded under the old one."""
    k = hand.k
    hand.put("a.txt", "one\n")
    hand.rules(default_file_mode="rw", locked_paths=["vault"])
    k.mount_file("a.txt")
    real, once = k.index_file, []

    def index_file(rel, content):  # behind the write
        if not once and rel == "a.txt":
            once.append(1)
        return real(rel, content)

    told = k._tell_step
    monkeypatch.setattr(k, "_tell_step", lambda e: (told(e), e["kind"] == "file_write" and not once and (once.append(1), late.start())))
    late = threading.Thread(target=by_hand.rename, args=(k, "a.txt", to))
    k.write_file("a.txt", "two SECRET\n")
    late.join(20)
    assert "SECRET" not in repr([b for b in k.active_bricks if b.get("file") == "a.txt"])
    assert hand.text(to) == "two SECRET\n" and hand.undo()["ok"] and hand.undo()["ok"] and hand.text("a.txt") == "one\n"
