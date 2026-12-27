"""What one KVDeck was made to forget leaves the others of the project, and nothing else does: no other file, no draft in Undo.

Real kernels, the real chat and the real daemon, over HTTP against the pretended server of test_os_brick_fronts.py, as in test_forget_everywhere.py."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.kvdeckd import KVDeckDaemon
from kvlink.os_core.studio_agent import StudioAgent
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.server import StudioHTTPServer

from test_forget_everywhere import LINE, SECRET, Away, forget, loaded, two  # noqa: F401
from test_os_brick_fronts import serve  # noqa: F401

NEW = "Quite another thing, the new one."
PARTS = f"def load():\n    return 'one'\n{'    # by the river' * 900}\n\n\ndef load_all():\n    return '{SECRET}'\n{'    # by the hill' * 900}\n"


def idle() -> OpenAIFallbackAdapter:
    """Its server keeps no files, so the kernel looks only when the test says so."""
    return OpenAIFallbackAdapter(base_url="http://127.0.0.1:9")


def text(two: Any, name: str) -> str:  # noqa: F811
    return str((two.ws / name).read_text())


def git(two: Any, *words: str) -> None:  # noqa: F811
    subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", *words], cwd=two.ws, check=True, capture_output=True)


def renamed(two: Any, *kernels: Any) -> None:  # noqa: F811
    """`s.txt` is `s_old.txt` now, everybody has seen that, and then there is a new `s.txt`."""
    for k in kernels:
        k.mount_file("s.txt")
        two.asks(k)
    (two.ws / "s.txt").rename(two.ws / "s_old.txt")
    for k in kernels:
        two.asks(k)
    (two.ws / "s.txt").write_text(f"{NEW}\n" * 40)


# --- a renamed file and a new one under its old name ---


@pytest.mark.parametrize("both", [False, True], ids=["one loaded where it is forgotten", "both"])
def test_the_new_file_under_the_old_name_stays(two: Any, both: bool) -> None:  # noqa: F811
    a, b, c = two.studio(), two.studio(), two.chat()
    renamed(two, a, b)
    b.mount_file("s.txt")
    for name in ("s_old.txt", "s.txt"):
        c.mount_file_text(name, text(two, name))
    if both:
        a.mount_file("s.txt")
    for k in (a, b, c):
        two.asks(k)
    forget(a, "s_old.txt")
    for k in (a, b, c):
        assert SECRET not in two.asks(k)
    assert (loaded(a), loaded(b), c._mounted) == ({"s.txt"} if both else set(), {"s.txt"}, ["s.txt"])


def test_the_chat_forgets_the_renamed_one_only(two: Any) -> None:  # noqa: F811
    b, c = two.studio(), two.chat()
    renamed(two, b)
    b.mount_file("s.txt")
    c.mount_file_text("s_old.txt", text(two, "s_old.txt"))
    c.renamed["s.txt"] = "s_old.txt"  # as its look at the disk notes it
    c.mount_file_text("s.txt", text(two, "s.txt"))
    two.asks(b)
    forget(c, "s_old.txt")
    assert SECRET not in two.asks(b) and loaded(b) == {"s.txt"} and "s.txt" in c._mounted


@pytest.mark.parametrize("where", ["here", "elsewhere"])
@pytest.mark.parametrize("old_one", ["there", "deleted"])
def test_the_drafts_of_the_new_file_stay_in_undo(two: Any, where: str, old_one: str) -> None:  # noqa: F811
    b = two.studio()
    renamed(two, b)
    b.write_file("s.txt", "NEW FILE, my first draft.\n")
    b.write_file("s.txt", "NEW FILE, second draft.\n")
    two.asks(b)
    a = b if where == "here" else two.studio()
    if a is not b:
        a.mount_file("s_old.txt")
    if old_one == "deleted":
        (two.ws / "s_old.txt").unlink()
    forget(a, "s_old.txt")
    assert SECRET not in two.asks(b)
    assert "my first draft" in repr(b.undo_stack) and "s_old.txt" not in loaded(b) and "s.txt" in loaded(b)
    if where == "here":
        assert any("Undo keeps texts under the name s.txt" in t and "s_old.txt had that name before" in t for t in b.told)


def test_what_undo_keeps_under_the_old_name_is_named(two: Any) -> None:  # noqa: F811
    k = two.studio()
    k.write_file("s.txt", f"{SECRET} Changed.\n")
    renamed(two, k)
    forget(k, "s_old.txt")
    assert SECRET in repr(k.undo_stack) and any("Undo keeps texts under the name s.txt" in t and "s_old.txt had that name before" in t for t in k.told)


def older_rows(two: Any, k: Any, *names: str) -> None:  # noqa: F811
    """As versions until December 27, 2026 wrote them: every name that the file ever had, with one time and nothing to tell them apart."""
    file = k.forgotten_since.talks().folder / "forgotten.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    at = time.time()
    with open(file, "a") as f:
        f.writelines(json.dumps({"name": n, "at": at}) + "\n" for n in names)


@pytest.mark.parametrize("old_one", ["there", "deleted"])
@pytest.mark.parametrize("new_one", ["there", "on another branch"])
@pytest.mark.parametrize("knows", [True, False], ids=["saw the rename", "did not see it"])
def test_a_line_of_an_older_version_takes_no_drafts_from_undo(two: Any, old_one: str, new_one: str, knows: bool) -> None:  # noqa: F811
    k = two.studio(idle())
    if knows:
        k.mount_file("s.txt"), k.read_changed_files()
    (two.ws / "s.txt").rename(two.ws / "s_old.txt")
    if knows:
        k.read_changed_files()
        assert ("s.txt", "s_old.txt") in k._renames()
    k.write_file("s.txt", "NEW FILE, my first draft.\n")
    k.write_file("s.txt", "NEW FILE, second draft.\n")
    k.evict_brick(k.mount_file("s.txt")["brick"]["id"])  # a step that has the new file loaded
    two.close(k)
    time.sleep(0.01)  # the steps have their times in milliseconds
    for _ in range(2):  # forgotten twice
        older_rows(two, k, "s.txt", "s_old.txt")
        time.sleep(0.01)
    if old_one == "deleted":
        (two.ws / "s_old.txt").unlink()
    if new_one != "there":
        (two.ws / "s.txt").unlink()
    for _ in range(2):  # and not at the second start either
        k = two.studio(idle())
        assert "my first draft" in repr(k.undo_stack) and not any("s.txt" in (e.get("forgotten") or ()) for e in k.undo_stack)
        line = next(t for t in k.standing_notices() if "older version of KVDeck" in t)
        assert "may still be in Undo" in line and "s.txt" in line and k.get_state(actor="agent")["notices"] == []
        two.close(k)
    if new_one == "there":  # the way out that the line names
        k = two.studio(idle())
        k.mount_file("s.txt")
        forget(k, "s.txt")
        assert "my first draft" not in repr(k.undo_stack) and not any("older version of KVDeck" in t for t in k.standing_notices())


def test_a_line_of_an_older_version_with_one_name_or_the_name_of_now_counts(two: Any) -> None:  # noqa: F811
    k = two.studio(idle())
    k.write_file("z.txt", "Another hill.\n")
    k.mount_file("s.txt"), k.read_changed_files()
    (two.ws / "s.txt").rename(two.ws / "s_old.txt")
    k.read_changed_files()
    k.write_file("s_old.txt", "An ordinary text.\n")
    two.close(k)
    time.sleep(0.01)
    older_rows(two, k, "z.txt")
    older_rows(two, k, "s.txt", "s_old.txt")
    k = two.studio(idle())
    assert "The hill is steep." not in repr(k.undo_stack) and SECRET not in repr(k.undo_stack)
    assert not any("older version of KVDeck" in t for t in k.standing_notices())  # Undo has nothing of it


# --- a list that came with the project ---


@pytest.mark.parametrize("opened", ["open", "closed"])
@pytest.mark.parametrize("keeps", ["home", "project"])
def test_a_list_from_git_takes_nothing_away(two: Any, monkeypatch: pytest.MonkeyPatch, opened: str, keeps: str) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_TALKS", keeps)
    git(two, "init", "-q"), git(two, "add", "-A"), git(two, "commit", "-qm", "1")
    k = two.studio(idle())
    k.write_file("a.txt", "My own first version, one evening of work.\n")
    k.write_file("a.txt", "second\n")
    k.mount_file("a.txt")
    if opened == "closed":
        two.close(k)
    folder = two.ws / ".kv_os"
    folder.mkdir(exist_ok=True)
    (folder / "forgotten.jsonl").write_text(json.dumps({"name": "a.txt", "at": time.time()}) + "\n")
    git(two, "add", "-A", "-f"), git(two, "commit", "-qm", "2")
    if opened == "closed":
        k = two.studio(idle())
    else:
        k.elsewhere.look(sync=False)
        assert loaded(k) == {"a.txt"} and not k.told
        c = two.chat()
        c.mount_file_text("a.txt", text(two, "a.txt"))
        (folder / "forgotten.jsonl").write_text(json.dumps({"name": "a.txt", "at": time.time() + 0.5}) + "\n")
        time.sleep(0.6)
        two.asks(c)
        assert c._mounted == ["a.txt"]
    assert "one evening" in repr(k.undo_stack)


def test_while_git_is_at_work_a_list_that_appears_is_not_believed(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """It writes the files first, and only then into its index that they are its own."""
    monkeypatch.setenv("KVDECK_TALKS", "project")
    git(two, "init", "-q"), git(two, "add", "-A"), git(two, "commit", "-qm", "1")
    k = two.studio(idle())
    k.mount_file("a.txt")
    (two.ws / ".kv_os").mkdir(exist_ok=True)
    (two.ws / ".git" / "index.lock").touch()
    (two.ws / ".kv_os" / "forgotten.jsonl").write_text(json.dumps({"name": "a.txt", "at": time.time()}) + "\n")
    k.elsewhere.look(sync=False)
    assert loaded(k) == {"a.txt"}
    (two.ws / ".git" / "index.lock").unlink()
    k.elsewhere.look(sync=False)  # it was only a commit: the list is this person's
    assert loaded(k) == set()


def test_a_list_kept_in_git_is_said_with_the_forget(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_TALKS", "project")
    git(two, "init", "-q")
    a, b, c = two.studio(), two.studio(), two.chat()
    for k in (a, b):
        k.mount_file("s.txt"), k.mount_file("a.txt"), two.asks(k)
    assert not any("in Git" in t for t in forget(a, "a.txt").get("left", []) + a.told)
    git(two, "add", "-A", "-f"), git(two, "commit", "-qm", "1")
    res = forget(a)
    two.asks(b)
    assert "s.txt" in loaded(b) and any("it is in Git" in t and "Forget s.txt there too" in t for t in a.told)
    assert "leaves it by itself" not in str(res.get("elsewhere"))
    c.mount_file_text("z.txt", text(two, "z.txt"))
    said = forget(c, "z.txt")["output"]
    assert "it is in Git" in said and "leaves it by itself" not in said


# --- parts ---


def test_a_part_whose_name_only_begins_the_same_stays(two: Any) -> None:  # noqa: F811
    (two.ws / "m.py").write_text(PARTS)
    rt, a = two.chat(), two.studio()
    cut = PARTS.index("def load_all")
    rt.mount_file_text("m.py::load", PARTS[:cut])
    rt.mount_file_text("m.py::load_all", PARTS[cut:])
    part, _ = (a.mount_subdoc("m.py", slice_key=name)["brick"]["id"] for name in ("load_all", "load"))
    a.forget_brick(part)
    two.asks(rt)
    assert rt._mounted == ["m.py::load"] and not [h for h in two.engine.held if "load_all" in h]


def test_with_a_long_path_only_the_forgotten_part_leaves(two: Any) -> None:  # noqa: F811
    folder = two.ws / "src" / "components" / "billing" / "invoices"
    folder.mkdir(parents=True)
    (folder / "invoice_table.py").write_text(PARTS)
    rel = "src/components/billing/invoices/invoice_table.py"
    a, b, rt = two.studio(), two.studio(), two.chat()
    cut = PARTS.index("def load_all")
    rt.mount_file_text(f"{rel}::load", PARTS[:cut])
    rt.mount_file_text(f"{rel}::load_all", PARTS[cut:])
    b.mount_subdoc(rel, slice_key="load")
    a.forget_brick(a.mount_subdoc(rel, slice_key="load_all")["brick"]["id"])
    two.asks(b), two.asks(rt)
    assert [x["slice_key"] for x in b.active_bricks if x.get("file") == rel] == ["load"] and rt._mounted == [f"{rel}::load"]


def test_the_last_loaded_part_takes_only_that_part_from_the_others(two: Any) -> None:  # noqa: F811
    (two.ws / "m.py").write_text("An early draft of m.py.\n")
    b = two.studio()
    b.write_file("m.py", PARTS)
    for i in [str(x["id"]) for x in b.active_bricks if x.get("file") == "m.py"]:
        b.evict_brick(i)
    b.vault_bricks.clear()
    a, rt = two.studio(), two.chat()
    part = a.mount_subdoc("m.py", slice_key="load_all")["brick"]["id"]
    for name in ("load", "load_all"):
        b.mount_subdoc("m.py", slice_key=name)
    rt.mount_file_text("m.py::load", PARTS[: PARTS.index("def load_all")])
    two.asks(b), two.asks(rt)
    snap = b.save_snapshot("before")["snapshot"]["id"]
    left = a.forget_brick(part)["left"]
    assert any("It keeps whole files, and you forgot a part" in line for line in left)
    two.asks(b), two.asks(rt)
    assert parts(b) == ["load"] and rt._mounted == ["m.py::load"]
    assert any("no longer loaded here: m.py [load_all" in t for t in b.told) and "An early draft" in repr(b.undo_stack)
    assert b.restore_snapshot(snap)["forgotten"] and parts(b) == ["load"]  # an older list does not bring the forgotten one


def parts(k: Any) -> list[Any]:
    return [b.get("slice_key") for b in k.active_bricks if b.get("file") == "m.py"]


def test_after_a_restart_only_the_forgotten_part_stays_out(two: Any) -> None:  # noqa: F811
    (two.ws / "m.py").write_text(PARTS)
    k = two.studio(idle())
    for name in ("load", "load_all"):
        k.mount_subdoc("m.py", slice_key=name)
    place = k.forgotten_since.talks()
    two.close(k)
    place.forget_files(["m.py"], part=["load_all"], last=True)
    k = two.studio(idle())
    k.deck.start(), k.deck.wait()
    assert parts(k) == ["load"] and "m.py" in k.deck.line


@pytest.mark.parametrize("which", ["part", "whole"])
def test_a_bookmark_of_the_chat_leaves_out_the_same(two: Any, which: str) -> None:  # noqa: F811
    from kvlink.os_core.session_tree import SessionTree

    rt = two.chat()
    for name in ("m.py", "m.py::load", "m.py::load_all"):
        rt.mount_file_text(name, f"{name} grows by the river.\n" * 40)
    two.asks(rt)
    path = rt.session_tree.path
    two.close(rt)
    rt.talk_place.forget_files(["m.py"], part=["load_all"] if which == "part" else (), last=True)
    listed = {lid for n in SessionTree(path, place=rt.talk_place).nodes.values() for lid in n.kv_manifest["mounted_bricks"]}
    assert listed == ({"m.py::load"} if which == "part" else set())


def test_a_part_loaded_after_the_forgetting_stays_in_the_taken_out_list(two: Any) -> None:  # noqa: F811
    (two.ws / "m.py").write_text(PARTS)
    k = two.studio()
    k.mount_file("m.py")
    forget(k, "m.py")
    time.sleep(0.02)
    k.evict_brick(k.mount_subdoc("m.py", slice_key="load")["brick"]["id"])
    two.close(k)
    k = two.studio()
    assert [b["file"] for b in k.vault_bricks.values()] == ["m.py"]


# --- Pi ---


def test_the_daemon_of_pi_lets_it_go_too(two: Any) -> None:  # noqa: F811
    rt, a = two.chat(), two.studio()
    for name in ("a.txt", "s.txt"):
        rt.mount_file_text(name, text(two, name))
    a.mount_file("s.txt")
    d = KVDeckDaemon(rt, port=0, backend_url=two.url)
    forget(a)
    res = d.handle_prepare_turn({"messages": [{"role": "user", "content": "Where is the river?"}]})
    assert rt._mounted == ["a.txt"] and SECRET not in json.dumps(res) and "s.txt" not in json.dumps(res.get("flare_extra_body")) and not two.stored()


# --- nothing is written only to listen ---


def everything(two: Any) -> set[str]:  # noqa: F811
    return {str(p.relative_to(two.ws.parent)) for top in (two.ws, two.st, Path.home()) if top.exists() for p in top.rglob("*") if p.is_relative_to(two.ws.parent)}


def test_a_window_without_a_session_writes_nothing(two: Any) -> None:  # noqa: F811
    list((quiet := StudioAgent(two.ws, idle(), keep=False)).load(["a.txt"]))  # what KVDeck writes for itself in any case: its lists of names
    quiet.close()
    was = everything(two)
    w = StudioAgent(two.ws, HeliosAdapter(base_url=two.url), keep=False)
    w.load(["s.txt"])
    list(w.run_agent_loop("Where is the river?", max_tokens=65536))
    listening = w.kernel.elsewhere._thread
    time.sleep(0.3)  # what the thread that listens would write
    w.close()
    assert everything(two) == was and (listening is None or not listening.is_alive())


def test_no_folder_is_made_in_the_project_to_listen_and_the_first_forget_is_heard(two: Any) -> None:  # noqa: F811
    b = two.studio()
    for name in ("s.txt", "a.txt"):
        b.mount_file(name)
    two.asks(b)
    time.sleep(0.3)
    assert not (two.ws / ".kvdeck").exists() and not (two.st / "chat").exists()
    if b.elsewhere._bell is None:
        pytest.skip("no file notifications here")
    a = two.studio()
    a.mount_file("s.txt")
    forget(a)
    end = time.time() + 20
    while "s.txt" in loaded(b) and time.time() < end:  # nobody asks
        time.sleep(0.02)
    assert loaded(b) == {"a.txt"}


# --- a server that takes the connection and never answers ---


def test_a_command_does_not_wait_for_the_server(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    ad = Away(base_url=two.url)
    rt = two.chat(ad)
    for name in ("s.txt", "a.txt"):
        rt.mount_file_text(name, text(two, name))
    forget(rt)
    assert rt.owed and two.stored()
    asked: list[str] = []
    for name in ("_post", "_get_json"):
        real = getattr(ad, name)
        monkeypatch.setattr(ad, name, lambda path, *a, real=real, **kw: (asked.append(path), real(path, *a, **kw))[1])
    rt.handle_slash_command("/help")
    assert not [p for p in asked if "evict" in p or "bricks" in p]
    ad.refuses = False
    two.asks(rt)
    assert not two.stored()


def test_a_server_that_does_not_answer_is_waited_for_once(two: Any) -> None:  # noqa: F811
    """Forgotten elsewhere, with several files stored behind it: not once per piece."""
    ad = Away(base_url=two.url)
    ad.refuses = False
    rt, a = two.chat(ad), two.studio()
    for name in ("s.txt", "a.txt", "z.txt"):
        rt.mount_file_text(name, text(two, name))
    two.asks(rt)
    a.mount_file("s.txt")
    forget(a)
    asked: list[str] = []
    real, rows = ad._post, ad.brick_rows

    def silent(path: str, body: Any, *args: Any, **kw: Any) -> Any:
        if path == "/v1/kv/evict":
            asked.append(path)
            return 0, {"error": "timed out"}
        return real(path, body, *args, **kw)

    ad._post, ad.brick_rows = silent, lambda: None  # type: ignore[method-assign]
    rt.handle_slash_command("/help")
    assert len(asked) == 1 and "s.txt" not in rt._mounted
    ad._post, ad.brick_rows = real, rows  # type: ignore[method-assign]
    assert SECRET not in two.asks(rt) and not [h for h in two.engine.held if "s.txt" in h]


# --- Undo says it once ---


@pytest.mark.parametrize("again", [False, True], ids=["in one go", "after a restart"])
def test_undo_says_once_that_a_file_stays_out(two: Any, again: bool) -> None:  # noqa: F811
    k = two.studio()
    for name in ("s.txt", "a.txt", "z.txt"):
        k.mount_file(name)
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "a.txt"))
    k.mount_file("a.txt")
    forget(k)
    if again:
        two.close(k)
        k = two.studio()
    said = [str(k.undo_event().get("label")) for _ in range(4)]
    assert ["Forgotten since then, not loaded: s.txt" in s for s in said] == [True, False, False, False], said


# --- another Git branch ---


@pytest.mark.parametrize("which", ["page", "chat"])
def test_forgotten_while_it_was_not_on_the_disk(two: Any, which: str) -> None:  # noqa: F811
    a = two.studio()
    a.mount_file("s.txt")
    b = two.studio() if which == "page" else two.chat()
    for name in ("a.txt", "s.txt"):
        b.mount_file(name) if which == "page" else b.mount_file_text(name, text(two, name))
    two.asks(b)
    was = text(two, "s.txt")
    (two.ws / "s.txt").unlink()
    two.asks(b)
    forget(a)
    two.asks(b)
    (two.ws / "s.txt").write_text(was)
    assert SECRET not in two.asks(b) and (loaded(b) if which == "page" else set(b._mounted)) == {"a.txt"}
    if which == "page":
        assert not b.away_files() and b.told.count(LINE) == 1


# --- a clock that was ahead ---


def test_a_later_forget_of_another_file_does_not_renew_a_time_to_come(two: Any) -> None:  # noqa: F811
    k = two.studio(idle())
    place = k.forgotten_since.talks()
    place.forget_files(["s.txt"], time.time() + 1e8)
    k.elsewhere.look(sync=False)
    time.sleep(0.05)
    k.write_file("s.txt", "Written after it, first.\n")
    k.write_file("s.txt", "Second.\n")
    k.mount_file("s.txt")
    time.sleep(0.05)
    place.forget_files(["z.txt"])
    k.elsewhere.look(sync=False)
    assert loaded(k) == {"s.txt"} and not k.told and "Written after it, first." in repr(k.undo_stack)
    two.close(k)
    k = two.studio(idle())
    assert "Written after it, first." in repr(k.undo_stack)


def test_a_clock_that_was_an_hour_ahead_does_not_ban_the_file_for_that_hour(two: Any) -> None:  # noqa: F811
    k = two.studio(idle())
    place, at = k.forgotten_since.talks(), time.time() + 3600
    place.forget_files(["s.txt"], at)
    os.utime(place.folder / "forgotten.jsonl", (at, at))
    k.elsewhere.look(sync=False)
    time.sleep(0.05)
    k.mount_file("s.txt")
    k.elsewhere.look(sync=False)
    assert loaded(k) == {"s.txt"} and not k.told


# --- a long list ---


def test_a_long_list_costs_one_pass(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Most names in it are of files that Undo never had. Each cost a whole pass with a write to the disk (17 ms)."""
    from kvlink.studio.undo_kept import UndoKept

    k = two.studio(idle())
    k.write_file("z.txt", "One.\n"), k.write_file("a.txt", "Two.\n")
    place = k.forgotten_since.talks()
    two.close(k)
    for i in range(50):
        place.forget_files([f"f{i}.txt"])
    place.forget_files(["z.txt"])
    asked: list[Any] = []
    real = UndoKept.forget
    monkeypatch.setattr(UndoKept, "forget", lambda self, names, before=None: (asked.append(set(names)), real(self, names, before))[1])
    k = two.studio(idle())
    assert asked == [{"z.txt"}] and "The hill is steep." not in repr(k.undo_stack) and "The river is long." in repr(k.undo_stack)


def test_the_record_of_commands_is_cleaned_for_names_that_undo_does_not_have(two: Any) -> None:  # noqa: F811
    k = two.studio(idle())
    k.guardrails.record_audit("command", "agent", "x", "allow", "a command", meta={"command": f"echo '{SECRET}' > s.txt"})
    k.guardrails.record_audit("command", "agent", "x", "allow", "a command", meta={"command": "cat a.txt"})
    path = Path(k.guardrails.audit_path)
    assert "BIRCH" in path.read_text()
    time.sleep(0.01)  # the record has its times in milliseconds, rounded
    k.forgotten_since.talks().forget_files(["q.txt", "s.txt"])
    k.elsewhere.look(sync=False)
    assert "BIRCH" not in path.read_text() and "cat a.txt" in path.read_text()


# --- what another model server still has ---


def test_the_person_can_give_up_a_server_that_does_not_come_back(two: Any) -> None:  # noqa: F811
    k = two.studio(Away(base_url=two.url))
    k.mount_file("s.txt")
    two.asks(k)
    forget(k)
    two.close(k)
    _, url = two.serve()
    k = two.studio(HeliosAdapter(base_url=url))
    k.sync_kv()
    line = next(b for b in k.get_state()["notice_buttons"] if "may still be on the model server at" in b["text"])
    assert "s.txt" in line["text"] and line["button"] in line["text"] and not any("may still be on" in t for t in k.standing_notices())
    assert k.get_state(actor="agent")["notice_buttons"] == []
    httpd = StudioHTTPServer(("127.0.0.1", 0), k)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        for token, code in (("", 403), (k.guardrails.human_token, 200)):
            ask = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}{line['call']}", json.dumps(line["body"]).encode(),
                                         {"Content-Type": "application/json", **({"X-Studio-Human-Token": token} if token else {})}, method="PUT")
            try:
                with urllib.request.urlopen(ask) as got:
                    assert got.status == code
            except urllib.error.HTTPError as e:
                assert e.code == code and k.forget_left.away
    finally:
        httpd.shutdown(), httpd.server_close()
    assert not any("may still be on" in b["text"] for b in k.notice_buttons())
    two.close(k)
    k = two.studio()  # that server after all: nothing is owed there any more
    k.sync_kv()
    assert not k._not_forgotten and not k.forget_left.away and not k.notice_buttons()


def test_two_lists_of_deletions_at_the_same_moment(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    a, b = two.studio(idle()), two.studio(idle())
    real, began = a.time_machine.get_meta, []

    def slowly(key: str) -> Any:
        said = real(key)
        if key == "forget_left_by_server" and not began:  # the other one writes between the reading and the writing here
            began.append(threading.Thread(target=b.forget_left.write))
            began[0].start()
            began[0].join(0.5)
        return said

    monkeypatch.setattr(a.time_machine, "get_meta", slowly)
    for k, name in ((a, "s"), (b, "z")):
        k.forget_left.away = {"other:1": {f"h_{name}": f"ent_{name}"}}
    a.forget_left.write()
    began[0].join(10)
    assert set(json.loads(real("forget_left_by_server"))) == {"other:1 h_s", "other:1 h_z"}


def test_two_that_forget_at_the_same_moment_do_not_break_the_list_of_taken_out_files(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """What one forgets the other lets go of within milliseconds, and both write that list. The first said that the file was not fully forgotten."""
    a, b = two.studio(idle()), two.studio(idle())
    real, began = os.replace, []

    def slowly(src: Any, dst: Any) -> None:
        if str(dst) == str(a.vault_path) and not began:
            began.append(threading.Thread(target=b._save_persisted_vault))
            began[0].start()
            began[0].join(0.5)
        real(src, dst)

    monkeypatch.setattr(os, "replace", slowly)
    assert a._save_persisted_vault()
    began[0].join(10)


def test_a_clock_that_is_put_right_while_kvdeck_runs(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    k = two.studio(idle())
    k.mount_file("s.txt")
    now = time.time
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: now() + 3600)
        place = k.forgotten_since.talks()
        place.forget_files(["s.txt"])
        os.utime(place.folder / "forgotten.jsonl", (now() + 3600, now() + 3600))
        k.elsewhere.look(sync=False)
        assert not loaded(k)
    k.elsewhere.look(sync=False)
    time.sleep(0.02)
    k.mount_file("s.txt")
    k.elsewhere.look(sync=False)
    assert loaded(k) == {"s.txt"}


def test_the_window_does_not_say_that_the_other_keeps_a_forgotten_file() -> None:
    from kvlink.os_core import studio_window

    source = Path(studio_window.__file__).read_text()
    assert not re.search(r"stays loaded in the other", source)

