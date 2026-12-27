"""Undo destroys nothing. Real files, real commands and git, the agent's own tools. No model takes part.

What stood in the project when Undo was pressed can be got afterwards: from the project, or from what Undo keeps. Also if the program
is stopped between any two steps, after a restart, and in random orders of what the person, the agent and Undo do.
More of both: UNDO_KILLS=1 (every line instead of every 9th) and UNDO_MIXED=500 pytest tests/test_undo_loses_nothing.py
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import http.server
import os
import random
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kvlink.studio import undo_marks, undo_shelf
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from test_cuts import Model
from test_second_try import studio

OLD = 1_700_000_000
ONLY = "The only copy of the butler"


class Project:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.k = tmp, studio(tmp, {"app.py": "x = 1\n"})
        self.root, self.out = self.k.workspace_root, tmp / "out"
        self.out.mkdir(exist_ok=True)
        for f in [f for f in self.files() if not f.endswith("/app.py")]:  # that others use
            (tmp / f).unlink()

    def put(self, name: str, text: str, old: bool = True) -> Path:
        p = self.out / name[4:] if name.startswith("OUT/") else self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        if old:
            os.utime(p, (OLD, OLD))
        return p

    def sh(self, command: str, cwd=None) -> str:
        return subprocess.run(command, shell=True, cwd=cwd or self.root, check=True, capture_output=True, text=True).stdout

    def git(self) -> None:
        self.sh("git init -q . && git config user.name a && git config user.email a@b && git add -A && git commit -qm one")

    def run(self, *steps, during=None) -> str:
        run = self.k.agent_runs.begin("t")
        box = CodingToolbox(self.k, auto_approve_writes=True, auto_approve_commands=True)
        box.run = run
        with self.k.steps_of_an_agent(run):
            for s in steps:
                if during:
                    threading.Timer(0.3, during).start()
                box.execute("run_command", {"command": s, "timeout": 30}) if isinstance(s, str) else box.execute(*s)
        self.k.agent_runs.end(run)
        return run.id

    def restart(self) -> None:
        self.k.close()
        self.k = StudioKernel(self.root, adapter=self.k.adapter, state_dir=self.k.state_dir, guardrails=self.k.guardrails)

    def undo(self, run: str) -> dict:
        return self.k.agent_runs.undo(run)

    def line(self) -> dict:
        return next((n for n in self.k.agent_runs.notices()), {})

    def kept(self) -> list[tuple[str, bytes]]:
        return [(r["path"], self.k.shelf.text(r["sha"])) for r in self.k.shelf.all()]

    def files(self) -> dict[str, bytes]:
        return {p.relative_to(self.tmp).as_posix(): p.read_bytes() for d in (self.root, self.out) for p in d.rglob("*")
                if p.is_file() and not p.is_symlink() and not {".git", ".kvstudio"} & set(p.parts)}

    def can_get(self, text: str) -> bool:
        """In a file, or from what Undo keeps, and then it really comes back into its file."""
        if any(text.encode() in d for d in self.files().values()):
            return True
        for r in self.k.shelf.all():
            if text.encode() in self.k.shelf.text(r["sha"]):
                return self.k.agent_runs.one_back(r["id"])["ok"] and text.encode() in (self.root / r["path"]).read_bytes()
        return False


@pytest.fixture
def p(tmp_path):
    p = Project(tmp_path)
    yield p
    p.k.close()


# --- the ways of the independent reader, each with Undo of the run, of single steps, and after a restart


def outside(p):
    p.put("OUT/notes.txt", ONLY)
    p.sh("mkdir -p d && cp notes.txt d/ && tar czf x.tgz -C d notes.txt && rm -r d", p.out)
    os.utime(p.out / "x.tgz", (OLD, OLD))


WAYS = {
    "copied from outside and deleted there": (lambda p: p.put("OUT/notes.txt", ONLY), "cp ../out/notes.txt notes.txt && rm ../out/notes.txt"),
    "moved from outside": (lambda p: p.put("OUT/notes.txt", ONLY), "mv ../out/notes.txt notes.txt"),
    "moved from outside, a new file": (lambda p: p.put("OUT/notes.txt", ONLY, old=False), "mv ../out/notes.txt notes.txt"),
    "unpacked, the archive deleted": (lambda p: (outside(p), (p.out / "notes.txt").unlink()), "tar xmf ../out/x.tgz && rm ../out/x.tgz"),
    "out of a folder that is not looked at": (lambda p: p.put("build/notes.txt", ONLY), "cat build/notes.txt > notes.txt && rm build/notes.txt"),
    "out of the packages": (lambda p: p.put("node_modules/a/index.js", ONLY), "mkdir -p vendor && cp node_modules/a/index.js vendor/ && rm -r node_modules"),
    "the person's stash": (lambda p: (p.git(), p.put("app.py", "x = 1\n# " + ONLY), p.sh("git stash -q")), "git stash pop -q"),
    "a new file in the person's stash": (lambda p: (p.git(), p.put("story.md", ONLY), p.sh("git stash -qu")), "git stash pop -q"),
    "deleted by the command": (lambda p: p.put("a.txt", ONLY), "rm a.txt"),
}


@pytest.mark.parametrize("how", ["run", "steps", "restart"])
@pytest.mark.parametrize("way", WAYS)
def test_ways_of_a_command(p, way, how):
    prepare, command = WAYS[way]
    prepare(p)
    run = p.run(command)
    if how == "restart":
        p.restart()
    p.k.undo_event() if how == "steps" else p.undo(run)
    if how == "restart":
        p.restart()
    assert p.can_get(ONLY)


@pytest.mark.parametrize("how", ["run", "steps", "restart"])
@pytest.mark.parametrize("name", ["chapter.md", "new_chapter.md"])
def test_the_person_saves_while_a_command_runs(p, name, how):
    p.put("chapter.md", "one\n")
    run = p.run("sleep .7", during=lambda: p.put(name, "one\n" + ONLY, old=False))
    assert ONLY in (p.root / name).read_text()
    if how == "restart":
        p.restart()
    p.k.undo_event() if how == "steps" else p.undo(run)
    if how == "restart":
        p.restart()
    assert ONLY not in "".join(d.decode() for d in p.files().values())
    line = p.line()
    assert name in line["text"] and "is kept" in line["text"] and line["button"] == "Bring it back" and line["list"]
    undo = line["call"].split("run=")[1]
    assert p.k.agent_runs.again(undo)["ok"] and ONLY in (p.root / name).read_text() and p.line().get("button") != "Bring it back"
    assert p.k.undo_event()["ok"]  # and that can be taken back once more
    assert ONLY not in (p.root / name).read_text() if name == "chapter.md" else not (p.root / name).exists()
    assert p.can_get(ONLY)


@pytest.mark.parametrize("what", ["original deleted later", "worked in later", "renamed later"])
def test_the_person_goes_on_after_the_run(p, what):
    p.put("notes.txt", ONLY)
    if what == "original deleted later":
        run = p.run("cp notes.txt notes_new.txt")
        (p.root / "notes.txt").unlink()
    elif what == "worked in later":
        (p.root / "notes.txt").unlink()
        run = p.run("echo a > made.txt")
        p.put("made.txt", "a\n" + ONLY, old=False)
    else:
        run = p.run("echo more >> notes.txt")
        (p.root / "notes.txt").rename(p.root / "b.txt")
    p.undo(run)
    assert p.can_get(ONLY)


def test_a_database_that_the_person_used_later(p):
    write = "import sqlite3; c = sqlite3.connect('d.db'); c.execute({!r}); c.commit()"
    run = p.run(f'python3 -c "{write.format("create table t(x)")}"')
    subprocess.run([sys.executable, "-c", write.format(f"insert into t values('{ONLY}')")], cwd=p.root, check=True)
    p.undo(run)
    assert p.can_get(ONLY)


def test_a_download_is_kept_too(p):
    p.put("OUT/w/page.txt", ONLY)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: http.server.SimpleHTTPRequestHandler(*a, directory=str(p.out / "w")))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    run = p.run(f"curl -s http://127.0.0.1:{s.server_port}/page.txt -o page.txt")
    s.shutdown()
    s.server_close()
    (p.out / "w/page.txt").unlink()
    p.undo(run)
    assert not (p.root / "page.txt").exists() and p.can_get(ONLY)


# --- what it says and what it does not do


def test_an_edit_in_the_editor_has_no_line(p):
    p.k.write_file("story.md", "one\n", actor="human")
    p.k.write_file("story.md", "two\n", actor="human")
    assert p.k.undo_event()["ok"] and p.line() == {} and ("story.md", b"two\n") in p.kept()  # Redo is at hand there
    assert p.k.undo_event()["ok"] and not (p.root / "story.md").exists()
    assert "story.md" in p.line()["text"] and ("story.md", b"one\n") in p.kept()


def test_the_next_run_takes_the_line_away_and_the_text_stays(p):
    p.undo(p.run("echo made > n.txt"))
    run = p.run("echo other > o.txt")
    assert p.line()["button"] == "Undo all of it" and ("n.txt", b"made\n") in p.kept()
    p.undo(run)
    p.k.agent_runs.seen(run)
    p.restart()
    assert p.line() == {} and len(p.kept()) == 2


def test_rights_and_date(p):
    run = p.run("printf '#!/bin/sh\\n' > go.sh; chmod 750 go.sh; chmod +x app.py")
    before = p.files()
    p.undo(run)
    row = next(r for r in p.k.shelf.all() if r["path"] == "go.sh")
    assert row["mode"] == 0o750 and abs(row["ts"] - time.time()) < 60 and abs(row["saved"] - time.time()) < 60 and "Undo of a run" in row["why"]
    assert not os.stat(p.root / "app.py").st_mode & 0o100
    p.restart()
    assert p.k.agent_runs.again(run)["ok"] and p.files() == before
    assert stat.S_IMODE(os.stat(p.root / "go.sh").st_mode) == 0o750 and os.stat(p.root / "app.py").st_mode & 0o100


def test_one_file_alone_and_what_stands_there_now(p):
    p.undo(p.run("echo mine > a.txt; echo mine too > b.txt"))
    p.put("a.txt", "written later\n", old=False)
    p.restart()
    ids = {r["path"]: r["id"] for r in p.k.shelf.all()}
    assert p.k.agent_runs.one_back(ids["a.txt"])["ok"]
    assert (p.root / "a.txt").read_text() == "mine\n" and not (p.root / "b.txt").exists() and ("a.txt", b"written later\n") in p.kept()
    assert p.k.undo_event()["ok"] and (p.root / "a.txt").read_text() == "written later\n"
    (p.root / "b.txt").mkdir()
    (p.root / "b.txt/x").write_text("x")
    assert "Download" in p.k.agent_runs.one_back(ids["b.txt"])["error"] and (p.root / "b.txt/x").exists()


def test_a_run_that_changed_nothing_in_the_end(p):
    before = p.files()
    run = p.run("echo made > n.txt", "rm n.txt")
    assert p.undo(run)["ok"] and p.files() == before and p.line() == {} and ("n.txt", b"made\n") in p.kept()
    assert p.k.agent_runs.again(run)["ok"] and p.files() == before


def test_bring_it_back_leaves_what_changed_and_names_it(p):
    run = p.run("echo mine > a.txt; echo mine too > b.txt")
    p.undo(run)
    p.put("a.txt", "written later\n", old=False)
    res = p.k.agent_runs.again(run)
    assert res["ok"] and "a.txt changed since" in res["text"]
    assert (p.root / "a.txt").read_text() == "written later\n" and (p.root / "b.txt").read_text() == "mine too\n" and ("a.txt", b"mine\n") in p.kept()


# --- no room, no rights, a damaged disk


def test_no_room_so_undo_leaves_the_file_and_says_so(p):
    p.put("chapter.md", "one\n")
    make = "''.join(random.Random(1).choices('abcdefghijklmnop', k=400000))"
    big = eval(make)
    run = p.run(f"echo small > small.txt; echo two > chapter.md; python3 -c \"import random; print({make}, end='')\" > large.txt")
    p.k.shelf._ready().execute("PRAGMA max_page_count=30")  # the data base is full, as with a full disk: 120 kB
    res = p.undo(run)
    assert res["ok"] and "large.txt could not be kept first, because the disk is full, so it stays" in res["text"], res
    assert (p.root / "large.txt").read_text() == big and not (p.root / "small.txt").exists() and (p.root / "chapter.md").read_text() == "one\n"
    p.k.shelf._ready().execute("PRAGMA max_page_count=1000000")
    assert p.undo(run)["ok"] and not (p.root / "large.txt").exists() and ("large.txt", big.encode()) in p.kept()
    assert p.k.agent_runs.again(run)["ok"] and (p.root / "large.txt").read_text() == big and (p.root / "small.txt").exists()


@pytest.mark.parametrize("single", [False, True])
def test_no_rights_in_the_own_folder(p, single):
    run = p.run("echo made > n.txt")
    p.k.shelf.close()
    p.k.shelf._path = p.tmp / "nowhere" / "secrets" / "kept.db"
    res = p.k.undo_event() if single else p.undo(run)
    assert not res["ok"] and "n.txt could not be kept first" in res["error"] and (p.root / "n.txt").read_text() == "made\n"
    p.k.shelf._path.parent.parent.mkdir()  # it works again without a restart
    assert (p.k.undo_event() if single else p.undo(run))["ok"] and ("n.txt", b"made\n") in p.kept()


@pytest.mark.parametrize("where", ["own folder", "project"])
def test_no_new_file_can_be_made(p, monkeypatch, where):
    """Room is left, but the disk has no place for another file (all inodes taken). SQLite needs one for its journal, Undo one beside the real file."""
    p.put("chapter.md", "one\n")
    run = p.run("echo two > chapter.md; echo made > n.txt")
    before = p.files()
    if where == "own folder":
        folder = p.k.shelf._path.parent
        os.chmod(folder, 0o500)  # an existing file can be written, a new one cannot be made
        try:
            res = p.undo(run)
        finally:
            os.chmod(folder, 0o700)
        assert not res["ok"] and "could not be kept first" in res["error"], res
    else:
        real = Path.write_bytes

        def full(self, data):
            if self.name.endswith(".tmp"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(self, data)

        monkeypatch.setattr(Path, "write_bytes", full)
        res = p.undo(run)
        monkeypatch.undo()
        assert not res["ok"] and "No space left on device" in res["error"], res
    assert p.files() == before and p.undo(run)["ok"] and not (p.root / "n.txt").exists() and (p.root / "chapter.md").read_text() == "one\n"
    assert {("n.txt", b"made\n"), ("chapter.md", b"two\n")} <= set(p.kept())


def test_what_cannot_be_put_back_is_said(p, monkeypatch):
    """Undo has deleted n.txt, then the exchange of chapter.md fails, and there is no room to put n.txt back."""
    p.put("chapter.md", "one\n")
    run = p.run("echo two > chapter.md; echo made > n.txt")
    real, write = undo_marks.change_places, Path.write_bytes

    def fails(new, place, was, data):
        if place.name == "chapter.md":
            monkeypatch.setattr(Path, "write_bytes", lambda self, data: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
            raise OSError(errno.EIO, "Input/output error")
        return real(new, place, was, data)

    monkeypatch.setattr(undo_marks, "change_places", fails)
    res = p.undo(run)
    monkeypatch.setattr(Path, "write_bytes", write)
    monkeypatch.setattr(undo_marks, "change_places", real)
    assert not res["ok"] and "Changed all the same: n.txt" in res["error"] and ("n.txt", b"made\n") in p.kept() and not list(p.root.glob("*.tmp"))
    assert p.undo(run)["ok"] and (p.root / "chapter.md").read_text() == "one\n"  # pressed again, it goes on


def test_the_disk_gives_back_something_else(p, monkeypatch):
    run = p.run("echo made > n.txt")
    monkeypatch.setattr(undo_shelf, "_text", lambda db, sha: None)
    assert not p.undo(run)["ok"] and (p.root / "n.txt").read_text() == "made\n"


def test_a_damaged_data_base_stays_and_a_new_one_is_begun(p):
    p.undo(p.run("echo made > n.txt"))
    path = p.k.shelf._path
    p.k.close()
    path.write_bytes(b"no data base at all" * 500)
    p.restart()
    assert p.undo(p.run("echo more > m.txt"))["ok"] and ("m.txt", b"more\n") in p.kept()
    assert [f.read_bytes()[:19] for f in p.k.shelf._damaged()] == [b"no data base at all"] and p.k.agent_runs.kept()["size"] > 9000


@pytest.mark.parametrize("link", ["$PWD/story.md", "../out/other.md", "/nowhere/x"])
def test_a_link_in_the_place_of_a_file_does_not_take_the_step_before_it(p, link):
    """The link leads to itself, out of the project, or nowhere. No model may follow it, but the text from before is not hidden."""
    p.put("story.md", ONLY)
    p.put("OUT/other.md", "other\n")
    p.run(("write_file", {"path": "story.md", "content": "by the tool\n"}))
    p.run(f'rm -f story.md && ln -s "{link}" story.md')
    p.restart()
    p.restart()
    assert ONLY.encode() in [d for e in p.k.undo_stack if not e["reverted"] for d in StudioKernel._files_before(e).values()]


def test_a_kept_text_that_is_damaged_is_written_anew(p):
    run = p.run("echo made > n.txt")
    p.undo(run)
    p.k.shelf._ready().execute("UPDATE texts SET data=x'00'")
    assert not p.k.agent_runs.again(run)["ok"] and not (p.root / "n.txt").exists()
    p.undo(p.run("echo made > n.txt"))
    assert ("n.txt", b"made\n") in p.kept() and p.k.agent_runs.again(run)["ok"] and (p.root / "n.txt").read_text() == "made\n"


@pytest.mark.parametrize("at_once", [True, False])  # with and without the way to exchange two files at once
@pytest.mark.parametrize("command", ["echo two > app.py", "echo made > n.txt"])
def test_a_save_in_the_very_moment_of_undo(p, monkeypatch, command, at_once):
    """Another program writes after the last look, before the file is changed."""
    run = p.run(command)
    _, text, _, name = command.split()
    real = undo_marks.change_places

    def meanwhile(new, place, was, data):
        place.write_text(ONLY)
        return real(new, place, was, data)

    monkeypatch.setattr(undo_marks, "change_places", meanwhile)
    if not at_once:
        monkeypatch.setattr(undo_marks, "_exchange", lambda a, b: False)
    assert not p.undo(run)["ok"] and (p.root / name).read_text() == ONLY and not list(p.root.glob("*.tmp"))
    monkeypatch.setattr(undo_marks, "change_places", real)
    (p.root / name).write_text(text + "\n")
    assert p.undo(run)["ok"] and not list(p.root.glob("*.tmp"))
    assert (p.root / name).read_text() == "x = 1\n" if name == "app.py" else not (p.root / name).exists()


# --- the program is stopped between any two steps

FILES = [undo_shelf.__file__, undo_marks.__file__, *(sys.modules[m].__file__ for m in ("kvlink.studio.agent_runs", "kvlink.studio.undo_kept", "kvlink.studio.kernel"))]
PLACES = {"keep", "_write", "_writing", "_check", "_put_files", "_put_file", "change_places", "_put_where_nothing_is", "on_the_disk", "_exchange", "_undo", "_put_back", "again", "say", "done", "_set_rights",
          "_offer", "_undo_event", "_undo_step", "step_taken_back", "_as_a_step", "_push_undo"}


def stopped_at(root: Path, state: Path, line: int, act) -> bool:
    """In a process of its own: do it, and be killed at this line. False: it was over before."""
    pid = os.fork()
    if pid == 0:
        with contextlib.suppress(BaseException):
            k, count = StudioKernel(root, adapter=Model(), state_dir=state), [0]

            def inside(frame, event, arg):
                if event == "line":
                    count[0] += 1
                    if count[0] == line:
                        os.kill(os.getpid(), signal.SIGKILL)
                return inside

            sys.settrace(lambda frame, event, arg: inside if frame.f_code.co_name in PLACES and frame.f_code.co_filename in FILES else None)
            act(k)
            sys.settrace(None)
            os._exit(0)
        os._exit(1)
    how = os.waitpid(pid, 0)[1]
    assert not os.WIFEXITED(how) or os.WEXITSTATUS(how) == 0
    return os.WIFSIGNALED(how)


def _key(root: Path) -> str:
    return hashlib.sha256(str(root).encode()).hexdigest()[:12]


@pytest.mark.parametrize("act", ["undo", "steps", "again"])
def test_stopped_at_each_step(tmp_path, act):
    first = tmp_path / "first"
    first.mkdir()
    p = Project(first)
    texts = {"a.txt": "text of a\n", "b.txt": "text of b\n", "c.txt": "text of c\n"}
    for name, text in texts.items():
        p.put(name, text)
    run = p.run("mv a.txt a2.txt; echo changed > b.txt; rm c.txt; echo made > d.txt; chmod +x d.txt")
    after = p.files()
    if act == "again":
        p.undo(run)
    p.k.close()
    do = {"undo": lambda k: k.agent_runs.undo(run), "steps": lambda k: k.undo_event(), "again": lambda k: k.agent_runs.again(run)}[act]
    every, line, killed = int(os.environ.get("UNDO_KILLS", 9)), 1, 0
    while True:
        here = tmp_path / str(line)
        shutil.copytree(first, here, symlinks=True)
        q = Project.__new__(Project)
        q.tmp, q.root, q.out = here, here / p.root.name, here / "out"
        state = here / p.k.state_dir.relative_to(first)
        for f in list(state.rglob(f"*{_key(p.root)}*")):  # their names come from where the project lies
            f.rename(f.with_name(f.name.replace(_key(p.root), _key(q.root))))
        shutil.rmtree(state / "projects")  # it says that they belong to the first one
        stopped = stopped_at(q.root, state, line, do)
        q.k = StudioKernel(q.root, adapter=Model(), state_dir=state)

        def files():
            return {n: d for n, d in q.files().items() if not n.endswith(".tmp")}

        try:
            everything = {*q.files().values(), *(t for _, t in q.kept()), *(d for e in q.k.undo_stack for d in StudioKernel._files_before(e).values() if d)}
            wanted = {*after.values(), *(t.encode() for t in texts.values())}
            assert wanted <= everything, (line, wanted - everything)
            if act == "undo":  # pressed again, it is finished, and all of it comes back
                q.undo(run)
                assert {n.split("/")[-1]: d.decode() for n, d in files().items()} == {**texts, "app.py": "x = 1\n"}, line
            if act != "steps":
                q.k.agent_runs.again(run)
                assert files() == after, line
        finally:
            q.k.close()
            shutil.rmtree(here)
        if not stopped:
            break
        killed, line = killed + 1, line + every
    assert killed > 100 / every


# --- random orders

SEEN = ["one.txt", "a/two.md", "a/three.py", "c/four.txt"]
NEW = ["n1", "n2.txt", "a/n3.txt", "new/n4"]
COMMANDS = """echo TEXT > SEEN|echo TEXT > NEW|echo TEXT >> SEEN|echo TEXT >> NEW|rm -f SEEN|rm -f SEEN NEW|rm -rf FOLDER|mv SEEN NEW|mv SEEN SEEN|mv NEW SEEN|mv FOLDER FOLDER
cp SEEN NEW|cp -p SEEN NEW|cat SEEN SEEN > NEW|cp SEEN NEW && rm -f SEEN|gzip -f SEEN|chmod +x SEEN|touch SEEN|ln SEEN NEW|rm -f SEEN && ln -s "$PWD/SEEN" SEEN|: > SEEN
mv SEEN x && mv SEEN y && mv x SEEN|rm -f SEEN && mkdir SEEN && echo TEXT > SEEN/in.txt|tar cf NEW FOLDER""".replace("\n", "|").split("|")


class Mixed(Project):
    def __init__(self, tmp: Path, seed: int) -> None:
        super().__init__(tmp)
        self.rnd, self.said, self.forgotten, self.under, self.born = random.Random(seed), [], set(), {}, set()
        for n in SEEN:
            self.put(n, f"text of {n}\n")
        self.look()

    def look(self) -> None:
        for n, d in self.files().items():
            if n.startswith(self.root.name + "/"):
                self.born.add(d)
                self.under.setdefault(n.split("/", 1)[1], set()).add(d)

    def there(self) -> set[bytes]:
        return {*self.files().values(), *(t for _, t in self.kept()), *(d for e in self.k.undo_stack if not e["reverted"] for d in StudioKernel._files_before(e).values() if d is not None)}

    def words(self, command: str) -> str:
        for word, names in (("SEEN", SEEN), ("NEW", NEW), ("FOLDER", ["a", "c", "new"])):
            while word in command:
                command = command.replace(word, self.rnd.choice(names), 1)
        return command.replace("TEXT", f"made {self.rnd.random()}")

    def act(self) -> None:
        what = self.rnd.choices(["run", "undo", "step", "back", "one", "editor", "outside", "restart", "forget", "close"], [6, 6, 5, 5, 3, 3, 2, 2, 1, 1])[0]
        rows, text, name = self.k.shelf.all(), f"by the person {self.rnd.random()}\n", self.rnd.choice(SEEN + NEW)
        if what == "run":
            steps = [self.words(self.rnd.choice(COMMANDS)) if self.rnd.random() < 0.7 else ("write_file", {"path": self.rnd.choice(SEEN + NEW), "content": f"by the tool {self.rnd.random()}\n"})
                     for _ in range(self.rnd.randint(1, 3))]
            self.said.append(steps)
            run = self.k.agent_runs.begin("t")
            box = CodingToolbox(self.k, auto_approve_writes=True, auto_approve_commands=True)
            box.run = run
            with self.k.steps_of_an_agent(run):
                for s in steps:
                    box.execute("run_command", {"command": s, "timeout": 20}) if isinstance(s, str) else box.execute(*s)
                    self.look()
            self.k.agent_runs.end(run)
            return
        self.said.append(what)
        if what in ("undo", "back", "close"):
            for n in self.k.agent_runs.notices()[:1]:
                run = n["call"].split("run=")[1]
                res = self.k.agent_runs.seen(run) if what == "close" else self.k.agent_runs.again(run) if "again" in n["call"] else self.k.agent_runs.undo(run) if "undo" in n["call"] else {}
                self.said.append((n["button"], res.get("text") or res.get("error")))
        elif what == "step":
            res = self.k.undo_event()
            self.said.append(res.get("label") or res.get("error"))
        elif what == "one" and rows:
            row = self.rnd.choice(rows)
            self.said.append((row["path"], self.k.agent_runs.one_back(row["id"])))
        elif what == "editor":
            with contextlib.suppress(OSError, ValueError, PermissionError):
                self.said.append((name, bool(self.k.write_file(name, text, actor="human"))))
        elif what == "outside" and (self.root / name).is_file():  # written over in another program: that text is the person's to lose
            real = (self.root / name).resolve()
            was, before = real.read_bytes(), self.there()
            real.write_text(text)
            if was in before - self.there():
                self.born.discard(was)
            self.said.append(name)
        elif what == "restart":
            self.restart()
        elif what == "forget" and (self.root / name).is_file() and not (self.root / name).is_symlink():
            names = undo_marks.names_of([name], self.k._renames())
            names |= {r["path"] for r in rows if r["came"] in names}
            with contextlib.suppress(Exception):
                self.k.mount_file(name)
            brick = next((b["id"] for b in self.k.active_bricks if b.get("file") == name), None)
            if brick:
                res = self.k.forget_brick(brick)
                self.said.append((name, res["ok"], res.get("left")))
                for n in names:
                    self.forgotten |= self.under.get(n, set())
                assert not [r for r, _ in self.kept() if r in names], (names, self.said)
        self.look()


@pytest.mark.parametrize("part", range(4))
def test_random_orders_of_all(tmp_path, part):
    first = part * 100_000 + int(os.environ.get("UNDO_FROM", 0))
    for seed in range(first, first + max(1, int(os.environ.get("UNDO_MIXED", 12)) // 4)):
        tmp = tmp_path / str(seed)
        tmp.mkdir()
        m = Mixed(tmp, seed)
        try:
            for _ in range(m.rnd.randint(4, 14)):
                m.act()
                lost = m.born - m.forgotten - m.there()
                assert not lost, (seed, lost, m.said)
            m.restart()
            lost = m.born - m.forgotten - m.there()
            assert not lost, (seed, "after the last restart", lost, m.said)
        except BaseException:
            print(*m.said, sep="\n")
            raise
        finally:
            m.k.close()
            shutil.rmtree(tmp, ignore_errors=True)
