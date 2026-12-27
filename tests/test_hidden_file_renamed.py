"""A file that the person hid by name stays hidden when another program renames it (`hidden_marks`)."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvlink import known_folder
from kvlink.os_core.tools import FileHidden, WorkspaceKVTools
from kvlink.studio import guardrails, hidden_marks
from kvlink.studio.guardrails import GuardrailsEngine, goes_by_name
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer
from test_hidden_from_models import TextOnly

BODY = "# The plan\n\n" + "".join(f"Line {i} of the plan is about the harbour.\n" for i in range(20)) + "The word is ZANZIBAR.\n"
OTHER = "Something quite different is written here\nand a second line of it\n"
PLAN, BOAT = "vault/plan.md", "notes/boat.md"


class Project:
    def __init__(self, base: Path, files: dict[str, str], hide: list[str], deny: bool = True) -> None:
        self.root, self.state = base / "w", base / "s"
        self.state.mkdir(parents=True)
        (self.root / "notes").mkdir(parents=True)
        for name, text in files.items():
            self.write(name, text)
        time.sleep(0.03)
        rules = {"rules": [{"pattern": p, "mode": "deny"} for p in hide]} if deny else {"locked_paths": hide}
        self.rules_file = self.root / ".kvstudio/guardrails.json"
        self.rules_file.parent.mkdir()
        self.rules_file.write_text(json.dumps({"default_file_mode": "rw", **rules}))
        self.g = self.start()
        time.sleep(0.03)

    def write(self, name: str, text: str) -> None:
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(text.encode())

    def saved_anew(self, name: str, text: str) -> None:
        self.write(name + ".new", text)
        os.replace(self.root / (name + ".new"), self.root / name)

    def move(self, old: str, new: str) -> None:
        (self.root / new).parent.mkdir(parents=True, exist_ok=True)
        os.rename(self.root / old, self.root / new)

    def by_git(self, old: str, new: str, text: str = "") -> None:
        """As a switch to a branch with another name: a new file, and the old one is gone."""
        self.write(new, text or (self.root / old).read_bytes().decode())
        (self.root / old).unlink()

    def start(self) -> GuardrailsEngine:
        self.g = GuardrailsEngine(self.root, audit_path=self.state / "a.jsonl", floor_path=self.state / "none.json")
        return self.g

    def hidden(self, name: str) -> bool:
        time.sleep(0.06)  # longer than the pause between two looks
        studio, chat = not self.g.is_path_visible_to_agent(name), self.g.hides_from_models(name)
        assert studio == chat, (name, studio, chat)
        return studio

    def listed(self) -> dict[str, str]:
        """As the kernel does it for a list of all files."""
        time.sleep(0.06)
        there = {p.relative_to(self.root).as_posix(): p.stat() for p in self.root.rglob("*") if p.is_file() and ".kvstudio" not in p.parts}
        rows = [{"path": name} for name in sorted(there)]
        self.g.sign_hidden(rows, there, all_files=True)
        return {r["path"]: r["hidden"] for r in rows if "hidden" in r}

    def lines(self) -> list[str]:
        self.listed()
        return [n["text"] for n in self.g.followed_notices()]

    def rules(self) -> dict[str, Any]:
        return json.loads(self.rules_file.read_text())

    def marks(self) -> Path:
        return next((self.state / "hidden").glob("hidden_*.json"))


@pytest.fixture
def make(tmp_path: Path) -> Any:
    count = iter(range(99))
    return lambda files={PLAN: BODY}, hide=(PLAN,), deny=True: Project(tmp_path / str(next(count)), files, list(hide), deny)


# --- it stays hidden ---

@pytest.mark.parametrize("deny", [True, False])
@pytest.mark.parametrize("running", [True, False])
@pytest.mark.parametrize("how", ["mv", "mv, all rewritten", "git", "copy, then delete", "folder renamed", "twice", "one line", "Windows line ends"])
def test_a_renamed_file_stays_hidden(make: Any, deny: bool, running: bool, how: str) -> None:
    p, new = make({PLAN: "hunter2pw\n" if how == "one line" else BODY}, deny=deny), BOAT
    if how in ("git", "one line"):
        p.by_git(PLAN, BOAT)
    elif how == "Windows line ends":
        p.by_git(PLAN, BOAT, BODY.replace("\n", "\r\n"))
    elif how == "copy, then delete":
        shutil.copyfile(p.root / PLAN, p.root / BOAT)
        (p.root / PLAN).unlink()
    elif how == "folder renamed":
        p.move("vault", "papers")
        new = "papers/plan.md"
    else:
        p.move(PLAN, BOAT)
    if how == "mv, all rewritten":
        p.write(BOAT, OTHER)
    if how == "twice":
        assert p.hidden(BOAT)
        p.move(BOAT, new := "third.md")
    if not running:
        p.start()
    assert p.hidden(new)
    p.saved_anew(new, OTHER)  # found once, it stays hidden however it is edited
    assert p.hidden(new) and p.start() and p.hidden(new)


def test_the_name_travels_with_the_project(make: Any, tmp_path: Path) -> None:
    p = make()
    before = json.loads(p.rules_file.read_text())
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    now = json.loads(p.rules_file.read_text())
    assert now == {**before, "locked_paths": [BOAT], "followed": {BOAT: PLAN}}  # nothing else in it is touched
    shutil.copytree(p.root, tmp_path / "there")
    there = GuardrailsEngine(tmp_path / "there", audit_path=tmp_path / "other/a.jsonl", floor_path=tmp_path / "none")
    assert not there.is_path_visible_to_agent(BOAT) and there.hides_from_models(BOAT)


def test_the_old_file_put_aside_and_a_new_one_begun(make: Any) -> None:
    p = make()
    p.move(PLAN, "vault/plan_old.md")
    p.write(PLAN, OTHER)
    assert p.hidden(PLAN)
    p.write("vault/plan_old.md", BODY + "put aside in December\n")
    assert p.hidden("vault/plan_old.md")


@pytest.mark.parametrize("name", [
    "plan.md~", "plan.md.~2~", "plan.md.bak", "plan.md.orig", ".plan.md.swp", "#plan.md#", "plan.sync-conflict-20261224-101112-ABCDEFG.md",
    "plan (conflicted copy 2026-12-24).md", "plan_BASE_1234.md",
])
def test_what_programs_lay_beside_it(make: Any, name: str) -> None:
    p = make()
    p.write(f"vault/{name}", BODY + "changed\n")
    assert p.hidden(f"vault/{name}")
    p.write(f"notes/{name}", OTHER)
    assert not p.hidden(f"notes/{name}")
    assert not p.hidden("vault/backup_plan.md") and not p.hidden("vault/plan.bakery.md")


def test_brackets_that_are_only_brackets(make: Any) -> None:
    p = make({"app/[id]/page.tsx": BODY}, ["app/[id]/page.tsx"])
    p.move("app/[id]/page.tsx", "app/view.tsx")
    assert p.hidden("app/view.tsx")


def test_a_hidden_folder_that_git_renames(make: Any) -> None:
    p = make({"vault/a.md": BODY, "vault/sub/b.md": OTHER * 3}, ["vault/**"])
    for name in ("a.md", "sub/b.md"):
        p.by_git(f"vault/{name}", f"papers/{name}")
    shutil.rmtree(p.root / "vault")
    p.write("papers/new.md", "A new secret in the same folder\n")
    assert p.hidden("papers/new.md") and p.g.hides_folder("papers") and p.hidden("papers/sub/b.md")
    assert json.loads(p.rules_file.read_text())["followed"] == {"papers": "vault"}


def test_a_file_that_git_takes_out_of_a_folder_that_vanishes(make: Any) -> None:
    p = make({PLAN: BODY, "notes/open.md": OTHER}, ["vault"])
    p.by_git(PLAN, BOAT)
    (p.root / "vault").rmdir()
    assert p.hidden(BOAT) and not p.hidden("notes/open.md")
    assert p.g.why_hidden(BOAT) == "Hidden from models. It was vault/plan.md."


# --- it does not become hidden ---

def test_what_stays_open(make: Any) -> None:
    p = make({PLAN: BODY, "notes/twin.md": BODY, "vault/empty.md": ""}, [PLAN, "vault/empty.md"])
    p.write("notes/clean.md", BODY.replace("ZANZIBAR", "not told here"))
    p.write("notes/empty.md", "")
    assert not p.hidden("notes/clean.md") and not p.hidden("notes/empty.md")
    assert not p.hidden("notes/twin.md")  # it stood there when the rule was made
    (p.root / PLAN).unlink()
    assert not p.hidden("notes/clean.md")  # also when the real one is gone
    assert "followed" not in json.loads(p.rules_file.read_text())


def test_a_file_moved_out_of_a_hidden_folder_is_open(make: Any) -> None:
    p = make({PLAN: BODY, "vault/two.md": OTHER}, ["vault"])
    p.move(PLAN, BOAT)
    shutil.copyfile(p.root / "vault/two.md", p.root / "notes/two.md")
    assert not p.hidden(BOAT) and not p.hidden("notes/two.md")
    time.sleep(2.1)
    assert not p.hidden(BOAT)
    shutil.rmtree(p.root / "vault")  # what was open does not close because of this
    assert not p.hidden(BOAT) and not p.hidden("notes/two.md")


def test_a_folder_that_was_there_does_not_close_because_of_one_file(make: Any) -> None:
    p = make({PLAN: BODY, "notes/a.md": OTHER, "notes/b.md": OTHER}, ["vault"])
    p.by_git(PLAN, "notes/plan.md")
    (p.root / "vault").rmdir()
    assert p.hidden("notes/plan.md") and not p.hidden("notes/a.md") and not p.hidden("notes/c.md")


def test_the_same_text_long_after_the_folder_went(make: Any, monkeypatch: Any) -> None:
    p = make({"private/LICENSE": BODY, "private/x.md": OTHER}, ["private"])
    shutil.rmtree(p.root / "private")
    assert p.hidden("private") and p.g._marks.find("notes") is None
    row = p.g._marks._data["rows"]["private"]
    assert row["gone"]
    row["gone"] -= 120 * 10**9  # two minutes ago
    row["last"] = row["gone"]
    p.write("LICENSE", BODY)
    assert p.g._marks.find("LICENSE") is None


def test_the_number_of_a_deleted_file_is_not_the_file(make: Any) -> None:
    p = make()
    number = (p.root / PLAN).stat().st_ino
    (p.root / PLAN).unlink()
    for i in range(50):
        p.write(f"notes/n{i}.md", OTHER)
        if (p.root / f"notes/n{i}.md").stat().st_ino == number:
            break
    assert not any(p.hidden(f"notes/n{j}.md") for j in range(i + 1))


def test_an_exact_copy_opens_when_it_is_changed(make: Any) -> None:
    p = make()
    shutil.copyfile(p.root / PLAN, p.root / BOAT)
    assert p.hidden(BOAT)
    assert "opens when you change it" in p.g.why_hidden(BOAT) and BOAT not in p.rules_file.read_text()
    p.write(PLAN, BODY + "one more line\n")
    assert p.hidden(BOAT)  # one of the states before is a state of it too
    p.write(BOAT, BODY.replace("ZANZIBAR", "not told"))
    assert not p.hidden(BOAT) and p.g.why_hidden(BOAT) == "" and p.g.followed_notices() == []


# --- what the person sees and decides ---

def test_show_it_opens_this_one_file_for_good(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    shutil.copyfile(p.root / BOAT, p.root / "notes/second.md")
    assert p.hidden(BOAT) and p.hidden("notes/second.md")
    p.g.show_it([BOAT])
    assert not p.hidden(BOAT) and p.hidden("notes/second.md")
    p.start()
    p.saved_anew(BOAT, BODY)
    assert not p.hidden(BOAT)
    saved = json.loads(p.rules_file.read_text())
    assert BOAT in saved["shown_paths"] and BOAT not in saved["locked_paths"] and [r["pattern"] for r in saved["rules"]] == [PLAN]


def test_shown_and_renamed_again(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.g.show_it([BOAT])
    p.move(BOAT, "third.md")  # what is open is a name, so this one is asked about anew
    assert p.lines() == ["third.md stays hidden from models. It was vault/plan.md. Show it goes by the name: models may then see whatever is called third.md."]
    p.g.show_it(["third.md"])
    assert not p.hidden("third.md") and p.lines() == [] and p.start() and not p.hidden("third.md") and p.lines() == []


def test_the_line_comes_once(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.g.followed_notices() == [] and p.hidden(BOAT)
    (line,) = p.g.followed_notices()
    assert line["text"] == f"notes/boat.md stays hidden from models. It was vault/plan.md. {goes_by_name([BOAT])}" and line["button"] == "Show it"
    p.g.seen_followed(line["body"]["paths"])
    assert p.lines() == [] and p.start() and p.lines() == []
    shutil.copyfile(p.root / BOAT, p.root / "notes/copy.md")
    assert "same text as vault/plan.md" in p.listed()["notes/copy.md"] or "It was vault/plan.md" in p.listed()["notes/copy.md"]
    assert "It was vault/plan.md" in p.listed()[BOAT]  # the sign in the file list stays


def test_a_copy_has_a_sign_and_no_line(make: Any) -> None:
    p = make()
    shutil.copyfile(p.root / PLAN, p.root / BOAT)
    assert p.listed() == {PLAN: "Hidden from models.", BOAT: "Hidden from models: it has the same text as vault/plan.md. It opens when you change it."}
    assert p.lines() == [] and p.g.found_names() == {"followed": [], "no_file": []}


def test_many_at_once_are_shown_with_one_click(make: Any) -> None:
    p = make({f"old/{i}.md": f"Text number {i} of them\n" for i in range(20)}, ["old"])
    for i in range(20):
        p.by_git(f"old/{i}.md", f"notes/new{i}.md")
    (p.root / "old").rmdir()
    assert len(p.listed()) == 20
    (line,) = p.g.followed_notices()
    assert line["text"].startswith("20 files stay hidden") and "goes by the names" in line["text"] and (line["button"], line["close_button"]) == ("Show them", "All right")
    p.write("notes/later.md", "One that comes after the line was made\n")
    p.g.show_it(line["body"]["paths"])
    assert p.listed() == {} and p.lines() == [] and p.start() and p.listed() == {}
    assert "locked_paths" not in p.rules() or not p.rules()["locked_paths"]


def test_a_hidden_file_that_is_lost_is_said_once(make: Any) -> None:
    p = make()
    p.saved_anew(PLAN, OTHER)
    p.move(PLAN, BOAT)  # nobody asked between the two, so nothing tells that it is the same file
    assert not p.hidden(BOAT) and p.g.followed_notices() == []  # not before all files were asked about
    (line,) = p.lines()
    assert line.startswith("vault/plan.md is gone, and KVDeck found it under no other name.")
    assert "button" not in p.g.followed_notices()[0]
    p.g.seen_followed([PLAN])
    assert p.lines() == [] and p.start() and p.lines() == []
    q = make()
    q.move(PLAN, BOAT)
    q.listed()
    q.g.show_it([BOAT])
    assert q.lines() == [] and q.start() and q.lines() == []  # the person knows where it is


# --- the rules file goes back, names are taken by other files ---

@pytest.mark.parametrize("how", ["git checkout", "an editor with the old rules open"])
def test_an_older_rules_file_does_not_open_it(make: Any, how: str) -> None:
    p = make()
    before = p.rules()
    p.by_git(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.saved_anew(BOAT, OTHER)
    assert p.hidden(BOAT)
    p.rules_file.write_text(json.dumps(before if how == "git checkout" else {**before, "deny_tags": ["x"]}))
    assert p.hidden(BOAT) and p.start() and p.hidden(BOAT)
    assert p.rules()["followed"] == {BOAT: PLAN}  # and it stands there again
    p.g.update_policy({**p.g.get_policy(), "rules": []}, headers={"X-Studio-Human-Token": p.g.human_token})
    assert not p.hidden(BOAT) and p.start() and not p.hidden(BOAT)


def test_a_rule_that_names_a_shown_file_counts(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.g.show_it([BOAT])
    p.rules_file.write_text(json.dumps({**p.rules(), "locked_paths": [BOAT]}))
    p.start()
    assert p.hidden(BOAT)
    p.move(BOAT, "third.md")
    assert p.hidden("third.md")


@pytest.mark.parametrize("folder", [False, True])
def test_another_hidden_file_takes_a_shown_name(make: Any, folder: bool) -> None:
    p = make({PLAN: BODY, "two.md": OTHER}, ["vault" if folder else PLAN, "two.md"])
    p.move("vault" if folder else PLAN, shown := "papers" if folder else BOAT)
    name = "papers/plan.md" if folder else BOAT
    assert p.hidden(name)
    p.g.show_it([shown])
    assert not p.hidden(name)
    p.move("two.md", name)
    assert p.hidden(name) and "It was two.md" in p.g.why_hidden(name)
    p.saved_anew(name, "wholly new text in it\n")
    assert p.hidden(name) and p.start() and p.hidden(name)
    p.g.show_it([name])
    assert not p.hidden(name) and p.start() and not p.hidden(name)


def test_a_file_system_that_tells_no_birth(make: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(known_folder, "_statx", None)
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.g.show_it([BOAT])
    (p.root / BOAT).unlink()
    p.write(PLAN, OTHER)  # it can get the number of the shown one
    assert p.hidden(PLAN)
    p.move(PLAN, "c.md")
    assert p.hidden("c.md")


def test_an_open_twin_stays_open_when_the_hidden_file_moves(make: Any) -> None:
    for by in ("move", "by_git"):
        p = make({PLAN: BODY, "examples/plan.md": BODY})
        getattr(p, by)(PLAN, BOAT)
        assert p.hidden(BOAT) and not p.hidden("examples/plan.md")


def test_a_copy_made_before_the_renamed_file_was_found(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    shutil.copyfile(p.root / BOAT, p.root / "notes/second.md")
    time.sleep(0.1)  # the notes on boat.md begin later than the copy
    assert p.hidden(BOAT) and p.hidden("notes/second.md") and p.start() and p.hidden("notes/second.md")
    p.g.show_it([BOAT])
    shutil.copyfile(p.root / BOAT, p.root / "third.md")
    assert p.hidden("third.md") and not p.hidden(BOAT)


def test_an_open_twin_that_git_makes_anew(make: Any) -> None:
    p = make({PLAN: BODY, "examples/plan.md": BODY})
    assert not p.hidden("examples/plan.md")
    (p.root / "examples/plan.md").unlink()
    p.write("examples/plan.md", BODY)  # as a switch to another branch and back
    assert not p.hidden("examples/plan.md")
    p.saved_anew(PLAN, OTHER)
    assert p.hidden(PLAN)
    (p.root / "examples/plan.md").unlink()
    p.by_git(PLAN, "examples/plan.md")  # now the hidden file has that name
    assert p.hidden("examples/plan.md") and p.start() and p.hidden("examples/plan.md")


def test_an_earlier_copy_of_the_project_is_deleted_while_nothing_runs(make: Any) -> None:
    text = {i: f"def function_{i}(a):\n    return a * {i}\n" for i in range(10)}
    p = make({f"{d}/m{i}.py": t for d in ("src", "old") for i, t in text.items()}, ["old"])
    for i in range(0, 10, 2):
        p.saved_anew(f"src/m{i}.py", text[i])  # after the rule, so not twins from before
    time.sleep(2.3)
    assert p.listed() == {f"old/m{i}.py": "Hidden from models." for i in range(10)}
    shutil.rmtree(p.root / "old")
    p.start()  # knows from the notes when the folder was there last
    assert p.listed() == {}


def test_names_that_are_written_oddly(make: Any) -> None:
    for name in ("notes/cafe\u0301.md", "notes/What now?.md", "notes/a*b.md"):
        p = make({PLAN: BODY, "notes/axb.md": OTHER})
        p.move(PLAN, name)
        assert name in p.listed() and "notes/axb.md" not in p.listed()
        assert p.lines() == ([] if "*" in name else [f"{(now := unicodedata.normalize('NFC', name))} stays hidden from models. It was {PLAN}. {goes_by_name([now])}"])
        p.saved_anew(name, OTHER * 2)
        assert p.hidden(name) and p.start() and p.hidden(name)
        p.g.show_it([name])
        assert not p.hidden(name) and p.start() and not p.hidden(name)


def test_a_backup_of_a_shown_file(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.g.show_it([BOAT])
    p.move(BOAT, BOAT + "~")  # as many editors save
    p.write(BOAT, BODY + "one more line\n")
    assert not p.hidden(BOAT) and not p.hidden(BOAT + "~")


def test_renamed_at_once_after_the_rule_was_saved(make: Any) -> None:
    p = make({PLAN: BODY}, [])
    p.g.update_policy({**p.g.get_policy(), "locked_paths": [PLAN]}, headers={"X-Studio-Human-Token": p.g.human_token})
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)


def test_a_page_that_is_older_than_show_it(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    page, human = p.g.get_policy(), {"X-Studio-Human-Token": p.g.human_token}
    p.g.show_it([BOAT])
    p.g.update_policy({**page, "deny_tags": ["x"]}, headers=human)
    assert not p.hidden(BOAT)
    page = p.g.get_policy()
    (p.root / BOAT).unlink()
    p.write(PLAN, OTHER)
    assert p.hidden(PLAN)
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    p.g.update_policy(page, headers=human)
    assert p.hidden(BOAT)


def test_the_rule_is_taken_away(make: Any) -> None:
    p = make()
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    human = {"X-Studio-Human-Token": p.g.human_token}
    policy = p.g.get_policy()
    p.g.update_policy({**policy, "deny_tags": ["x"]}, headers=human)
    assert p.hidden(BOAT)
    old_page = {k: v for k, v in policy.items() if k not in ("followed", "locked_paths")}
    p.g.update_policy(old_page, headers=human)
    assert p.hidden(BOAT)  # a page that was read before the file was found takes nothing away
    p.g.update_policy({**policy, "rules": []}, headers=human)
    assert not p.hidden(BOAT) and "followed" not in json.loads(p.rules_file.read_text())


def test_a_rule_that_fits_no_file_is_said(make: Any) -> None:
    p = make({PLAN: BODY}, [PLAN, "gone/x.md", "**/*.secret"])
    assert p.g.found_names() == {"followed": [], "no_file": [{"rule": "gone/x.md", "now": []}]}
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)
    assert {"rule": PLAN, "now": [BOAT]} in p.g.found_names()["no_file"]


def test_studio_tells_the_person_and_no_model(make: Any) -> None:
    p = make()
    k = StudioKernel(p.root, adapter=TextOnly(), state_dir=p.state, guardrails=p.g)
    events = k.subscribe_events()
    p.move(PLAN, BOAT)
    rows = {r["path"]: r.get("hidden") for r in k.list_files(actor="human")}
    assert rows == {BOAT: "Hidden from models. It was vault/plan.md."}
    assert k.list_files(actor="agent") == []
    told = [n["text"] for n in k.get_state(actor="human")["notice_buttons"]]
    assert told == [f"notes/boat.md stays hidden from models. It was vault/plan.md. {goes_by_name([BOAT])}"]
    assert "boat" not in json.dumps(k.get_state(actor="agent"), default=str)
    while not events.empty():
        kind, data = events.get()
        assert "boat" not in json.dumps(k.event_for_agents(kind, data), default=str)
    p.move(BOAT, "notes/plan.bin")  # nothing that is listed
    k.list_files(actor="human", prefix="x")
    assert k.notice_buttons() == []
    k.list_files(actor="human")
    assert k.notice_buttons()[0]["text"].startswith("vault/plan.md is gone")
    p.move("notes/plan.bin", BOAT)
    k.list_files(actor="human")
    p.g.show_it([BOAT])
    assert [r["path"] for r in k.list_files(actor="agent")] == [BOAT] and k.notice_buttons() == []
    k.close()


def test_the_buttons_need_the_person(make: Any) -> None:
    p = make()
    k = StudioKernel(p.root, adapter=TextOnly(), state_dir=p.state, guardrails=p.g)
    p.move(PLAN, BOAT)
    k.list_files(actor="human")
    httpd = StudioHTTPServer(("127.0.0.1", 0), k)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def press(url: str, body: Any, token: str = p.g.human_token) -> int:
        ask = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}{url}", json.dumps(body).encode(), {"Content-Type": "application/json", "X-Studio-Human-Token": token}, method="PUT")
        try:
            with urllib.request.urlopen(ask) as got:
                return got.status
        except urllib.error.HTTPError as why:
            return why.code
    try:
        (line,) = k.notice_buttons()
        assert press(line["call"], line["body"], "somebody") == 403 and press(line["call"], {"paths": "x"}) == 409 and p.hidden(BOAT)
        assert press(line["close"], line["body"]) == 200 and k.notice_buttons() == [] and p.hidden(BOAT)
        assert press(line["call"], line["body"]) == 200 and not p.hidden(BOAT)
    finally:
        httpd.shutdown()
        httpd.server_close()
        k.close()


def test_a_lost_file_is_looked_for_among_those_that_git_ignores(make: Any) -> None:
    """The page asks for a list without them."""
    p = make({PLAN: BODY, "two.md": OTHER, ".gitignore": "own/\n"}, [PLAN, "two.md"])
    subprocess.run(["git", "init", "-q", str(p.root)], check=True)
    k = StudioKernel(p.root, adapter=TextOnly(), state_dir=p.state, guardrails=p.g)
    p.write("own/x.md", "ignored text of mine\n")
    p.move(PLAN, "own/plan_2.md")
    p.saved_anew("two.md", BODY[::-1])
    p.move("two.md", "own/three.md")
    assert [r["path"] for r in k.list_files(actor="human", include_ignored=False)] == []
    assert [n["text"].split(" Show it")[0].split(",")[0] for n in k.notice_buttons()] == ["own/plan_2.md stays hidden from models. It was vault/plan.md.", "two.md is gone"]
    k.close()


def test_chat_names_it_and_asks_again_after_reading(make: Any, monkeypatch: Any) -> None:
    p = make({PLAN: BODY, "notes/open.md": OTHER})
    chat = WorkspaceKVTools(p.root, on_mount_file=lambda n, t: {}, on_patch_file=lambda n, t: {}, rules=p.g)
    p.move(PLAN, BOAT)
    time.sleep(0.06)
    with pytest.raises(FileHidden) as told:
        chat.read(BOAT)
    assert "plan" not in str(told.value)
    assert "ZANZIBAR" in json.dumps(chat.read(BOAT, person=True))
    q = make({PLAN: BODY, "notes/open.md": OTHER})
    chat = WorkspaceKVTools(q.root, on_mount_file=lambda n, t: {}, on_patch_file=lambda n, t: {}, rules=q.g)
    read = Path.read_bytes

    def swapped(path: Path) -> bytes:
        if path.name == "open.md":
            os.replace(q.root / PLAN, path)
            time.sleep(0.06)
        return read(path)
    monkeypatch.setattr(Path, "read_bytes", swapped)
    with pytest.raises(FileHidden):
        chat.read("notes/open.md")


# --- the notes ---

WRITER = """
import sys, time
from pathlib import Path
from kvlink.studio.guardrails import GuardrailsEngine
root, state, me = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
g = GuardrailsEngine(root, audit_path=state / "a.jsonl", floor_path=state / "none.json")
print("ready", flush=True); sys.stdin.readline()
for i in range(me, 40, 2):
    (root / f"vault/{i}.md").rename(root / f"notes/new{i}.md"); time.sleep(0.003)
    assert g.hides_from_models(f"notes/new{i}.md"), i
    (root / f"vault/plan.md").write_text(f"State {i} of the plan, as program {me} wrote it\\n"); g.is_locked_path("x.md")
assert not g.not_followed(), g.not_followed()
"""


def test_two_programs_write_at_the_same_time(make: Any) -> None:
    files = {PLAN: BODY, **{f"vault/{i}.md": f"This is text number {i} of them\n" for i in range(40)}}
    p = make(files, list(files))
    env = {**os.environ, "PYTHONPATH": str(Path(guardrails.__file__).parents[2])}
    both = [subprocess.Popen([sys.executable, "-c", WRITER, str(p.root), str(p.state), str(i)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) for i in (0, 1)]
    for one in both:
        assert one.stdout.readline() == "ready\n"
    for one in both:
        one.stdin.write("\n")
        one.stdin.flush()
    for one in both:
        assert one.wait(60) == 0, one.stderr.read()
    rules = json.loads(p.rules_file.read_text())
    assert rules["followed"] == {f"notes/new{i}.md": f"vault/{i}.md" for i in range(40)} and len(rules["locked_paths"]) == 40
    p.start()
    assert all(p.g.hides_from_models(f"notes/new{i}.md") for i in range(40)) and p.g.not_followed() == ""


@pytest.mark.parametrize("what", ["cut short", "another key", "key gone", "changed by hand"])
def test_damaged_notes(make: Any, what: str) -> None:
    p = make()
    file, key = p.marks(), p.marks().with_suffix(".key")
    assert file.stat().st_mode & 0o077 == key.stat().st_mode & 0o077 == 0
    if what == "cut short":
        file.write_bytes(file.read_bytes()[:50])
    elif what == "another key":
        key.write_bytes(b"x" * 32)
    elif what == "key gone":
        key.unlink()
    else:
        file.write_text(file.read_text().replace('"folder": false', '"folder": true'))
    p.start()
    assert "damaged and begin anew" in p.g.not_followed() and p.hidden(PLAN)
    assert p.g.not_followed() not in str(p.g.damage())
    p.move(PLAN, BOAT)
    assert p.hidden(BOAT)  # from now on it is followed again
    assert p.start().not_followed() == ""  # one line, once


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs rights that hold")
def test_notes_that_cannot_be_written(make: Any) -> None:
    p = make()
    shutil.rmtree(p.state / "hidden")
    os.chmod(p.state, 0o500)
    try:
        p.start()
        assert p.hidden(PLAN) and "cannot keep its notes" in p.g.not_followed()
    finally:
        os.chmod(p.state, 0o700)


def test_nothing_is_kept_without_a_name_in_the_rules(make: Any) -> None:
    p = make({PLAN: BODY}, ["**/plan*"])
    p.move(PLAN, BOAT)
    assert not p.hidden(BOAT) and not (p.state / "hidden").exists()  # a pattern speaks about names


def test_time_and_reads_for_many_files(make: Any, monkeypatch: Any) -> None:
    p = make({**{f"vault/{i}.md": BODY + str(i) * 7 for i in range(5)}, **{f"d{i % 50}/f{i}.md": f"{i}\n" * (i % 90 + 3) for i in range(10_000)}}, [f"vault/{i}.md" for i in range(5)])
    names = [f"d{i % 50}/f{i}.md" for i in range(10_000)]
    read: list[Any] = []
    real = type(p.g._marks)._text
    monkeypatch.setattr(type(p.g._marks), "_text", lambda self, path, *a: (read.append(path), real(self, path, *a))[1])
    began = time.perf_counter()
    with p.g.one_look():
        assert not any(map(p.g.hides_from_models, names))
    first = time.perf_counter() - began
    assert not read  # no size fits, so no file is opened
    began = time.perf_counter()
    for name in names[:1000]:
        p.g.is_locked_path(name)
    assert first < 6 and time.perf_counter() - began < 1.5


def test_many_files_of_one_size(make: Any, monkeypatch: Any) -> None:
    p = make({**{f"old/{i}.json": '{"label": "old %06d"}\n' % i for i in range(400)}, **{f"src/{i}.json": '{"label": "new %06d"}\n' % i for i in range(1500)}}, ["old"])
    shutil.rmtree(p.root / "old")
    began = time.perf_counter()
    assert p.listed() == {}
    assert time.perf_counter() - began < 2  # each file is read once and looked up, not compared with each of the 400


def test_one_pattern_for_all_says_what_each_one_says() -> None:
    bits = ["a", ".env", "secrets", ".git", "id_rsa", "x.pem", "\u00e9", "e\u0301", "\n", "[id]", ".ENV.txt", "credentials"]
    ours = (guardrails.AGENT_HIDDEN, guardrails.HIDDEN_BUT_ENV, guardrails.MANDATORY_IMMUTABLE_PATHS)
    bits += sorted({part for patterns in ours for one in patterns for part in one.replace("*", "q").split("/") if part})
    chance = random.Random(3)
    for _ in range(4000):
        name = "/".join(chance.choice(bits) for _ in range(chance.randint(1, 4)))
        for patterns in (*map(tuple, ours), ("a/**", "", "b[", "**/x?")):
            assert guardrails.fits_any(name, patterns) == any(guardrails.glob_match(name, p) for p in patterns), (name, patterns)


ASKS = """
import sys
from pathlib import Path
from kvlink.studio.guardrails import GuardrailsEngine
root, state = Path(sys.argv[1]), Path(sys.argv[2])
g = GuardrailsEngine(root, audit_path=state / "a.jsonl", floor_path=state / "none.json")
print("ready", flush=True)
while not (root / "end").exists():
    for p in list(root.glob("notes/*.md")): g.hides_from_models(f"notes/{p.name}")
"""


def test_shown_while_another_program_asks(make: Any) -> None:
    p = make(files := {f"vault/{i}.md": f"This is text number {i} of them\n" for i in range(45)}, list(files))
    env = {**os.environ, "PYTHONPATH": str(Path(guardrails.__file__).parents[2])}
    with subprocess.Popen([sys.executable, "-c", ASKS, str(p.root), str(p.state)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as other:
        try:
            assert other.stdout.readline() == "ready\n"
            for i in range(45):
                p.move(f"vault/{i}.md", f"notes/{i}.md")
                if not i % 3:
                    time.sleep(0.02 * (i % 4))
                    p.g.is_locked_path(f"notes/{i}.md")
                    p.g.show_it([f"notes/{i}.md"])
            time.sleep(0.3)
        finally:
            (p.root / "end").touch()
        assert other.wait(30) == 0, other.stderr.read()
    p.start()
    assert [i for i in range(45) if not p.g.is_locked_path(f"notes/{i}.md")] == list(range(0, 45, 3))


def test_what_a_killed_program_left_behind(make: Any) -> None:
    p = make()
    left = [p.rules_file.with_name("guardrails.json.77.0a0a0a0a.tmp"), p.marks().with_name(p.marks().name + ".77.0a0a0a0a.tmp")]
    mine = p.rules_file.with_name("guardrails.mine.tmp")
    for file in (*left, mine):
        file.write_text("{")
    p.start()
    assert not any(f.exists() for f in left) and mine.exists() and p.hidden(PLAN)


def test_a_link_that_goes_is_no_rename(make: Any) -> None:
    p = make({"src/x.md": BODY}, ["later/x.md"])
    (p.root / "later").symlink_to("src")
    assert p.hidden("src/x.md")
    (p.root / "later").unlink()
    assert not p.hidden("src/x.md") and p.g.followed_notices() == []
