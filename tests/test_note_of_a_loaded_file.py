"""A command changes a file that is loaded and that the agent never opened, or the change is made in a terminal: the model is told, once.

CPU only, with a pretended model. The loaded text stands in front of every request and stays the old one until the run is over."""
from __future__ import annotations

import subprocess
import time
from typing import Any

import pytest

from kvlink.studio import terminals
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox

from test_cuts import no_graphics_card  # noqa: F401
from test_mailbox import LIST, READ, begins_with, go, k  # noqa: F401
from test_note_of_a_changed_file import NOTE, notes, sed
from test_second_try import call, model

in_a_terminal = pytest.mark.skipif(not terminals.possible(), reason="no pty on this system")
LOADED = "is the old one"


def shell(line: str, **how: Any) -> dict[str, Any]:
    return call("run_command", command=line, **how)


def terminal(line: str = "", wait: int = 600, **how: Any) -> dict[str, Any]:
    return call("terminal", **({"type": line} if line else {}), wait=wait, **how)


def git(k: Any, *words: str) -> None:
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.com", *words], cwd=k.workspace_root, check=True, capture_output=True)


def of(name: str) -> str:
    return f"[file_changed {name} rev "


def test_a_loaded_file_that_was_never_opened(k) -> None:
    k.mount_file("calc.py")
    sent = model(k, sed("s/a, b/a, b, c/"), LIST, LIST, "Done.")
    go(k)
    (at, times), = notes(sent[1])
    assert at == len(sent[1]) - 1 and times == 1 and sent[1][at]["name"] == "run_command"
    assert "def add(a, b, c)" in sent[1][at]["content"] and LOADED in sent[1][at]["content"]
    assert all(notes(r) == [(at, 1)] for r in sent[1:]) and all(begins_with(b, a) for a, b in zip(sent, sent[1:]))


def test_a_file_that_is_neither_loaded_nor_opened_is_not_named(k) -> None:
    k.mount_file("other.py")
    sent = model(k, sed("s/a, b/a, b, c/"), LIST, "Done.")
    go(k)
    assert not notes(sent[-1])


def test_a_merge(k) -> None:
    k.mount_file("calc.py")
    k.mount_file("other.py")
    git(k, "init", "-q", "-b", "main")
    git(k, "add", "-A")
    git(k, "commit", "-qm", "one")
    git(k, "checkout", "-qb", "later")
    (k.workspace_root / "calc.py").write_text((k.workspace_root / "calc.py").read_text().replace("2 * x", "x * 2"))
    git(k, "commit", "-qam", "two")
    git(k, "checkout", "-q", "main")
    sent = model(k, shell("git merge -q later"), LIST, "Done.")
    go(k)
    (at, times), = notes(sent[-1])
    assert times == 1 and not notes(sent[-1], of("other.py"))
    assert "Changed lines: 6. " in sent[-1][at]["content"] and "def " not in sent[-1][at]["content"]  # both functions are called as before


def test_a_formatter_that_changes_only_blanks(k) -> None:
    """Whoever edits or quotes needs the blanks too."""
    k.mount_file("calc.py")
    sent = model(k, sed("s/a - b/a  -  b/"), sed("s/2 [*] x/2  *  x/"), LIST, "Done.")
    go(k)
    assert [n for _, n in notes(sent[-1])] == [1, 1]


def test_the_same_text_is_no_change(k) -> None:
    k.mount_file("calc.py")
    k.mount_file("other.py")
    sent = model(k, shell("touch *.py; cp calc.py x; cat x > calc.py; rm x"), sed("s/B = 1/B = 2/", file="other.py"), shell("touch *.py"), LIST, "Done.")
    go(k)
    assert not notes(sent[-1]) and [n for _, n in notes(sent[-1], of("other.py"))] == [1]


def test_changed_back_to_what_is_loaded(k) -> None:
    k.mount_file("calc.py")
    sent = model(k, sed("s/a, b/a, b, c/"), sed("s/a, b, c/a, b/"), LIST, "Done.")
    go(k)
    assert [n for _, n in notes(sent[-1])] == [1]  # that the loaded text is the old one would not be true any more


def test_a_change_in_a_passage_that_was_cut_out_is_not_told(k) -> None:
    b = k.mount_file("calc.py")["brick"]
    at = b["content"].index("def twice")
    k.excise_brick_range(b["id"], at, len(b["content"]))
    sent = model(k, sed("s/twice/twyce/"), LIST, "Done.")
    go(k)
    assert not notes(sent[-1]) and "def twyce" not in str(sent[-1][2:])


def test_loaded_in_the_middle_of_the_run(k) -> None:
    def loaded() -> Any:
        k.mount_file("calc.py")
        return LIST
    sent = model(k, loaded, LIST, sed("s/a, b/a, b, c/"), LIST, "Done.")
    go(k)
    assert [n for _, n in notes(sent[-1])] == [1]


@pytest.mark.parametrize("word, told", [("birch", 1), ("ash", 0)])  # in the part, or somewhere else in the file
def test_only_a_part_of_the_file_is_loaded(k, word: str, told: int) -> None:
    text = "# one\n\n" + "The ash grows by the river.\n" * 40 + "\n# two\n\n" + "The birch grows on the hill.\n" * 40
    (k.workspace_root / "trees.md").write_text(text)
    k.mount_subdoc("trees.md", start_char=text.index("# two"), end_char=len(text))
    assert [b["kind"] for b in k.active_bricks if b.get("file") == "trees.md"] == ["subdoc"]
    sent = model(k, sed(f"s/{word}/elm/", file="trees.md"), LIST, "Done.")
    go(k)
    assert [n for _, n in notes(sent[-1], of("trees.md"))] == [1] * told


def test_files_in_a_group(k) -> None:
    for n in range(3):
        (k.workspace_root / f"m{n}.py").write_text("def f(a):\n    return a\n")
        k.mount_file(f"m{n}.py")
    bricks = [b for b in k.active_bricks if str(b.get("file") or "").startswith("m")]
    texts = {b["file"]: b["content"] for b in bricks}
    with k._lock:
        k.active_bricks = [b for b in k.active_bricks if b not in bricks] + [{
            **bricks[0], "id": "crate_root_0", "entity_id": "crate_root_0", "file": None, "kind": "crate", "members": sorted(texts), "member_contents": texts,
            "content": "\n".join(f"### FILE: {n}\n{t}" for n, t in sorted(texts.items())), "title": "crate:root (3 files)"}]
    sent = model(k, sed("s/f(a)/f(a, b)/", file="m1.py"), LIST, "Done.")
    go(k)
    assert [n for _, n in notes(sent[-1], of("m1.py"))] == [1] and not notes(sent[-1], of("m0.py"))


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("by", ["run_command", pytest.param("terminal", marks=in_a_terminal)])
def test_a_hidden_file_is_never_named(k, when: str, by: str) -> None:
    k.mount_file("calc.py")
    k.mount_file("other.py")

    def hide() -> Any:
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["calc.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        return LIST
    if when == "before":
        hide()
    line = "sed -i 's/a, b/a, b, c/' *.py; sed -i 's/B = 1/B = 2/' other.py"
    sent = model(k, *([hide] if when == "during" else []), shell(line) if by == "run_command" else terminal(line), LIST, "Done.")
    go(k)
    after = sent[2 if when == "during" else 1:]
    assert not any(notes(r, "file_changed calc.py") for r in after) and [n for _, n in notes(sent[-1], of("other.py"))] == [1]


def test_an_opened_file_comes_first_among_many(k) -> None:
    """Three notices stand whole. Those of files that the agent works with are not pushed out by loaded ones."""
    names = [f"m{i}.py" for i in range(6)]
    for n in names:
        (k.workspace_root / n).write_text("def f(a):\n    return a\n")
        k.mount_file(n)
    sent = model(k, call("read_file", path="m5.py"), shell("sed -i 's/f(a)/f(a, b)/' m?.py; seq 4000"), LIST, "Done.")
    go(k)
    said = sent[-1][notes(sent[-1], of("m5.py"))[0][0]]["content"]
    assert all(said.count(of(n)) == 1 for n in names), said[-2_000:]
    assert said.index(of("m5.py")) < said.index(of("m0.py")) and LOADED in said.rpartition(of("m4.py"))[2]


def test_reading_it_again_gives_the_new_text(k) -> None:
    k.mount_file("calc.py")
    sent = model(k, sed("s/a, b/a, b, c/"), READ, "Done.")
    go(k)
    assert "def add(a, b, c)" in sent[2][-1]["content"]  # and not "it is loaded, unchanged"


# --- the terminal ---

@in_a_terminal
@pytest.mark.parametrize("opened", [True, False])
def test_a_change_made_in_the_terminal(k, opened: bool) -> None:
    k.mount_file("calc.py")
    sent = model(k, *([READ] if opened else []), terminal("sed -i 's/a, b/a, b, c/' calc.py"), LIST, LIST, "Done.")
    go(k)
    (at, times), = notes(sent[-1])
    assert times == 1 and sent[-1][at]["name"] == "terminal" and "def add(a, b, c)" in sent[-1][at]["content"]
    assert notes(sent[-3]) == [(at, 1)] and all(begins_with(b, a) for a, b in zip(sent, sent[1:]))


@in_a_terminal
@pytest.mark.parametrize("then", ["look", "line", "command", "loop"])
def test_a_change_that_comes_after_the_call_has_come_back(k, then: str) -> None:
    """A program that takes longer than the agent waits. The next look at the project finds what it has changed."""
    k.mount_file("calc.py")
    program = "until [ -e go ]; do :; done; sed -i 's/a, b/a, b, c/' calc.py"
    if then != "loop":  # else the shell itself waits, and no program is in front
        program = f'bash -c "{program}"'

    def later() -> Any:
        (k.workspace_root / "go").touch()
        while "a, b, c" not in (k.workspace_root / "calc.py").read_text():
            time.sleep(0.01)
        return {"look": terminal(wait=0), "loop": terminal(wait=0), "line": terminal("echo hi"), "command": shell("true")}[then]
    sent = model(k, terminal(f"{program}; sleep 600", wait=1), later, terminal(wait=0), shell("true"), "Done.")
    go(k)
    (at, times), = notes(sent[-1])
    assert not notes(sent[1]) and times == 1 and notes(sent[2]) == [(at, 1)]


@in_a_terminal
def test_while_a_program_runs_the_agents_own_edit_is_no_news(k) -> None:
    from test_second_try import edit
    k.mount_file("calc.py")
    rev = lambda: k._file_revisions.get("calc.py")  # noqa: E731
    seen = []

    def look() -> Any:
        seen.append(rev())
        return terminal(wait=0)
    sent = model(k, terminal("sleep 600", wait=1), READ, edit("return a - b", "return a + b"), look, lambda: seen.append(rev()) or LIST, "Done.")
    go(k)
    assert not notes(sent[-1]) and seen[0] == seen[1]


@in_a_terminal
def test_a_fold_takes_the_text_that_a_terminal_has_changed(k, monkeypatch) -> None:
    """The new opening message must not show the old text again."""
    k.mount_file("calc.py")
    fold = KVOSPolicy.checkpoint_due
    monkeypatch.setattr(KVOSPolicy, "checkpoint_due", lambda self, *a, **kw: len(self.session_tail) >= 4 or fold(self, *a, **kw))
    sent = model(k, terminal("sed -i 's/a, b/a, b, c/' calc.py"), LIST, LIST, "Done.")
    go(k)
    text, = [b["content"] for b in k.active_bricks if b.get("file") == "calc.py"]
    assert "a, b, c" in text and "a, b, c" in str(next(m["content"] for m in sent[-1] if m["role"] == "user"))


@in_a_terminal
def test_what_a_build_in_a_terminal_writes_is_not_loaded(k) -> None:
    k.mount_file("calc.py")
    model(k, terminal("sed -i 's/a, b/a, b, c/' calc.py; echo 'x = 1' > built.py"), "Done.")
    _, done = go(k)
    assert {b.get("file") for b in k.active_bricks} >= {"calc.py"} and "built.py" not in {b.get("file") for b in k.active_bricks}
    assert "built.py" in str(done["tool_events"][0]["mutated_paths"])


def test_an_agent_that_has_no_loaded_files_in_front_is_not_told_of_them(k) -> None:
    """An agent from outside: it has its own copy of what it read, and the deck is not in its talk."""
    k.mount_file("calc.py")
    box = CodingToolbox(k, mode="legacy", auto_approve_commands=True)
    box.knows_what_is_loaded()
    box.stands_again({"calc.py": (k.workspace_root / "calc.py").read_bytes()})
    assert box.run_command(command="sed -i 's/a, b/a, b, c/' calc.py")["rescan"]["notices"] == []


def test_many_files_inside_another(k) -> None:
    """The graph is written once, by the first."""
    wrote, old = [], k.graph._write_graph
    k.graph._write_graph = lambda: wrote.append(1) or old()
    with k.graph.many_files():
        with k.graph.many_files():
            k.graph.ensure_file_entity("one.py", content="import two\n")
        k.graph.ensure_file_entity("two.py", content="x = 1\n")
        assert not wrote
    assert len(wrote) == 1 and k.graph._links_later is None
    assert any(e.rel == "imports" for e in k.graph.edges)
