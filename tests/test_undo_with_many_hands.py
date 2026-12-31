"""The agent, its programs that run on and the person write in the same files (`ran_on`): what each step and each press of Undo takes, leaves, says and
keeps. Real programs, real files; each program waits for a file outside of the project. The last test lets many hands work in a random order. CPU only."""
from __future__ import annotations

import contextlib
import os
import random
import threading
import time
import urllib.parse
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from kvlink.studio.file_tags import settled
from kvlink.studio.kernel import StudioKernel

from test_agent_in_the_terminal import use
from test_a_change_is_told_once import page_node
from test_page_second_round import needs_node
from test_terminals import until
from test_undo_of_a_run import Says, kernel  # noqa: F401
from test_undo_of_what_ran_on import Doors, answering, doors, line, over, press, program, pytestmark, saves, there  # noqa: F401


def behind(k: StudioKernel, name: str, *lines: str) -> str:
    return program(k, name, *lines) + " > /dev/null 2>&1 &"


def runs(box: Any, command: str) -> None:
    assert box.execute("run_command", {"command": command})["ok"]


def puts(k: StudioKernel, name: str, text: str) -> None:
    """The person with another editor, or a program that runs on: KVDeck cannot tell."""
    place = k.workspace_root / name
    place.parent.mkdir(exist_ok=True)
    place.write_text(text)


def shelf(k: StudioKernel, name: str) -> list[bytes]:
    return [k.shelf.text(r["sha"]) for r in k.shelf.all() if r["path"] == name]


def held(k: StudioKernel, name: str) -> list[int]:
    """How long the texts of this file are that the steps hold."""
    return [len(k._files_before(e)[name] or b"") for e in k.undo_stack if name in k._files_before(e)]


@pytest.mark.parametrize("answers", [1, 2])
def test_a_log_is_not_copied_for_each_step(kernel: Any, doors: Doors, answers: int) -> None:  # noqa: F811
    """Neither into the steps nor into "Kept by Undo", which has no limit: what stood in it stands there still. `answers`: the server is from the one before."""
    serve = behind(kernel, "serve.sh", "for n in 1 2 3 4 5 6 7 8 9; do", doors.wait("$n"), 'echo "request $n" >> server.log; done')
    with contextlib.ExitStack() as stack:
        box = stack.enter_context(answering(kernel))
        runs(box, serve)
        if answers == 2:
            stack.pop_all().close()
            box = stack.enter_context(answering(kernel))
        for n in range(1, 9):
            doors.open(str(n))
            until(lambda n=n: (there(kernel, "server.log") or "").endswith(f"request {n}\n"), "it was not written")
            puts(kernel, "notes.txt", f"{n}\n")  # so there is something to note beside the log each time
            runs(box, "echo x >> server.log" if n < 3 else "true")
    assert len(held(kernel, "server.log")) <= 2 and not kernel.shelf.all()
    doors.open("all")
    over(kernel)
    assert len(held(kernel, "server.log")) <= 2 and not kernel.shelf.all() and there(kernel, "server.log").count("request") == 9


@pytest.mark.parametrize("moves", ["mv notes.md docs.md", "cp notes.md docs.md; rm notes.md", "cat notes.md >> docs.md; rm notes.md", "cp notes.md docs.md; echo new > notes.md"])
def test_a_text_of_the_person_that_the_agent_moved_stays(kernel: Any, doors: Doors, moves: str) -> None:  # noqa: F811
    """`notes.md` has a late change, so Undo leaves it. That is no reason to delete the only file in which the text stands now."""
    theirs = "one\nhours of work\n"
    with answering(kernel) as box:
        runs(box, behind(kernel, "serve.sh", doors.wait("end")))
        runs(box, "echo one > notes.md; echo 1 > other.txt")
        puts(kernel, "notes.md", theirs)
        runs(box, moves)
    said = line(kernel)
    assert "deleted, by that program or by you" not in said["text"]  # the agent's own `mv` did that
    if said["button"] == "Undo all of it":
        press(kernel)
    else:
        assert "may be the only copy of a text that is gone, so it stays" in said["text"]
    assert there(kernel, "docs.md") == theirs


def test_the_line_over_a_log_says_what_the_agent_did(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The answer has only started a server that writes a log. There is nothing to take while it writes. Without its first sentence the line answered a
    press that nobody had made: "server.log changed since, so it stays as it is." """
    def asks(n: int) -> None:
        doors.open(str(n))
        until(lambda: (there(kernel, "server.log") or "").endswith(f"request {n}\n"), "it was not written")

    with answering(kernel) as box:
        runs(box, behind(kernel, "serve.sh", "echo ready >> server.log; for n in 1 2; do", doors.wait("$n"), 'echo "request $n" >> server.log; done', doors.wait("end")) + " sleep 0.3")
        asks(1)
        runs(box, "true")
    asks(2)
    said = line(kernel)
    assert said["button"] == "OK" and said["text"].startswith("The agent made server.log.") and "server.log changed since, so it stays" in said["text"]


def test_a_file_that_a_program_writes_anew_is_no_log(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """Its old text is gone, so a step has it. The undo list has a limit on the disk, "Kept by Undo" has none."""
    with answering(kernel) as box:
        runs(box, behind(kernel, "state.sh", doors.wait("end")))
        for n in range(4):
            puts(kernel, "state.json", f"{n}\n" * 100)
            runs(box, f"echo own {n} > state.json")
    assert not kernel.shelf.all() and len(held(kernel, "state.json")) == 8


@pytest.mark.parametrize("name", ["src/a.py", "notes.md"])
@pytest.mark.parametrize("over_first", [False, True])
@pytest.mark.parametrize("added", [False, True])
def test_the_text_of_the_person_between_two_commands_comes_back(kernel: Any, doors: Doors, added: bool, over_first: bool, name: str) -> None:  # noqa: F811
    """`name`: a file that was there, and one that the agent makes. `added`: they have only added to what the first command wrote, as a log grows. `over_first`: the program ends before the second command."""
    theirs = "A = 2\n" * added + "written by hand\n"
    with answering(kernel) as box:
        runs(box, behind(kernel, "server.sh", doors.wait("end")))
        runs(box, f"echo 'A = 2' > {name}")
        puts(kernel, name, theirs)
        if over_first:
            doors.open("end")
            over(kernel)
        runs(box, f"echo 'A = 3' > {name}")
    assert kernel.undo_event()["ok"] and there(kernel, name) == theirs


def test_what_was_added_between_two_commands_that_add_as_well(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The agent changed a line of the one file, and made the other: that could be a log, so its steps are one. Then Undo of the last step leaves it and says why."""
    with answering(kernel) as box:
        runs(box, behind(kernel, "server.sh", doors.wait("end")))
        for name in ("src/a.py", "notes.md"):
            runs(box, f"echo one > {name}")
            puts(kernel, name, "one\nby hand\n")
        runs(box, "echo two >> notes.md")
        runs(box, "echo two >> src/a.py")
    assert kernel.undo_event()["ok"] and there(kernel, "src/a.py") == "one\nby hand\n"
    said = kernel.undo_event()["error"]
    assert "notes.md also changed while a program ran on after this step, by that program or by you, so Undo leaves" in said
    assert there(kernel, "notes.md") == "one\nby hand\ntwo\n"


@pytest.mark.parametrize("answers", [1, 2])
@pytest.mark.parametrize("how", ["write_file", "edit_file", "run_command"])
def test_what_a_program_made_and_the_agent_changed_goes_with_two_presses(kernel: Any, doors: Doors, how: str, answers: int) -> None:  # noqa: F811
    """`answers`: the program is of the answer before. The trial's fault: "Taken back: config.txt", and the text of the program stood there without a word."""
    with contextlib.ExitStack() as stack:
        box = stack.enter_context(answering(kernel))
        runs(box, behind(kernel, "generate.sh", doors.wait("go"), "echo generated > config.txt; touch config.done", doors.wait("end")))
        if answers == 2:
            stack.pop_all().close()
            box = stack.enter_context(answering(kernel))
        doors.open("go")
        until(lambda: there(kernel, "config.done") is not None, "it was not written")
        box.execute("read_file", {"path": "config.txt"})
        assert box.execute(how, {"run_command": {"command": "echo more >> config.txt"}, "write_file": {"path": "config.txt", "content": "mine\n"},
                                 "edit_file": {"path": "config.txt", "old_text": "generated", "new_text": "edited"}}[how])["ok"]
    res = press(kernel)
    assert "In config.txt an earlier change stays, because it may be yours." in res["text"] and there(kernel, "config.txt") == "generated\n"
    row = next(r for r in kernel.agent_runs.waiting()["files"] if r["path"] == "config.txt")
    assert "by that program or by you" in row["late"]
    if answers == 1:
        assert "config.done and config.txt were made" in line(kernel)["text"] and press(kernel)["ok"]
    else:  # the line of an earlier answer is closed by now, the row is there
        assert kernel.agent_runs.undo_files(["config.txt"], {"config.txt": row["mark"]})["ok"]
    assert there(kernel, "config.txt") is None
    doors.open("end")
    over(kernel)
    assert not any(e.get("late_left") for e in kernel.undo_stack)  # nothing of it is out of reach: a step had each text


def test_what_two_programs_can_have_made_is_said_of_the_last_answer(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """A server from the answer before runs too. The line of that one is closed, so the one that is in sight has to say it."""
    with answering(kernel) as box:
        runs(box, "echo 1 > first.txt; " + behind(kernel, "server.sh", doors.wait("end")))
    with answering(kernel) as box:
        runs(box, "echo 2 > second.txt; " + behind(kernel, "build.sh", doors.wait("go"), "echo 1 > built.txt", doors.wait("end")))
        doors.open("go")
        until(lambda: there(kernel, "built.txt"), "it was not written")
        runs(box, "true")
    assert "The agent made second.txt. While \u201csh build.sh\u201d ran on after its step, built.txt was made" in line(kernel)["text"]


def test_a_tool_of_kvdeck_does_not_look_at_the_folder_for_nothing(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        runs(box, behind(kernel, "server.sh", doors.wait("end")))
        looks, real = [], box._snapshot_stat
        box._snapshot_stat = lambda *a, **kw: (looks.append(1), real(*a, **kw))[1]
        for n in range(3):
            box.execute("write_file", {"path": "own.txt", "content": f"{n}\n"})
        assert there(kernel, "own.txt") == "2\n" and not looks


def test_a_file_that_is_forgotten_while_a_look_is_at_work(kernel: Any, doors: Doors) -> None:  # noqa: F811
    puts(kernel, "src/b.py", "SECRET = 1\n")
    with answering(kernel) as box:
        runs(box, behind(kernel, "late.sh", doors.wait("go"), "echo 'B = 9' > src/b.py; echo 1 > late.txt"))
    (one,) = kernel.agent_runs.ran_on._of.values()
    real, looks, go = one.box._snapshot_stat, threading.Event(), threading.Event()

    def slow(*a: Any, **kw: Any) -> Any:
        picture = real(*a, **kw)
        looks.set()
        go.wait(20)
        return picture

    one.box._snapshot_stat = slow
    doors.open("go")
    assert looks.wait(20)
    kernel.undo_kept.forget(["src/b.py"])
    go.set()
    over(kernel)
    assert "late.txt was made" in line(kernel)["text"]
    assert not any(b"SECRET" in (d or b"") for e in kernel.undo_stack for d in kernel._files_before(e).values()) and not kernel.shelf._read("")


def test_the_line_names_each_file_that_its_button_takes(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The agent leaves a server running, and the person writes in another editor for hours."""
    with answering(kernel) as box:
        runs(box, "echo 1 > own.txt; " + behind(kernel, "server.sh", doors.wait("end")))
    for n in range(12):
        puts(kernel, f"work/chapter{n}.md", "hours of work\n")
    doors.open("end")
    over(kernel)
    assert " and 10 more were made" in line(kernel)["text"] and "whole" not in line(kernel)  # its button leaves them
    assert press(kernel)["ok"]
    said = line(kernel)
    assert said["button"] == "Take that back too" and said["whole"] and all(f"work/chapter{n}.md" in said["text"] for n in range(12))
    assert press(kernel)["ok"] and there(kernel, "work/chapter7.md") is None
    assert kernel.agent_runs.again(kernel.agent_runs._back["run"])["ok"] and there(kernel, "work/chapter7.md") == "hours of work\n"


def test_the_person_goes_on_with_a_file_of_the_agent(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """Then "Undo all of it" can take nothing. It stood there for ever, and "Take that back too" never came."""
    with answering(kernel) as box:
        runs(box, behind(kernel, "late.sh", doors.wait("go"), "echo 1 > late.txt"))
        runs(box, "echo 'A = 2' > src/a.py")
        doors.open("go")
        over(kernel)
    puts(kernel, "src/a.py", "A = 'by hand'\n")
    said = line(kernel)
    assert said["button"] == "Take that back too" and "src/a.py changed since, so it stays" in said["text"] and "late.txt was made" in said["text"]
    assert press(kernel)["ok"] and there(kernel, "late.txt") is None and there(kernel, "src/a.py") == "A = 'by hand'\n"


def test_a_press_that_could_do_nothing_is_not_offered(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        runs(box, behind(kernel, "server.sh", doors.wait("end")))
        runs(box, "echo 1 > own.txt")
        saves(kernel, "own.txt", "saved by hand\n")
        puts(kernel, "own.txt", "and written once more\n")
    said = line(kernel)
    assert said["button"] == "OK" and "own.txt also changed while a program ran on" in said["text"]


def test_two_answers_in_one_terminal_do_not_claim_the_same(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The program ends, and both look at the same moment: each is held at the place where it asks what others have noted."""
    with answering(kernel) as box:
        use(box, type=program(kernel, "server.sh", doors.wait("go"), "echo 1 > late.txt", doors.wait("end")) + " &", wait=2)
    with answering(kernel) as box:
        use(box, type="echo hi > hi.txt")
    assert len(kernel.agent_runs.ran_on._of) == 2
    real, both = kernel.saved_since, threading.Barrier(2)

    def together(last: Any) -> set[str]:
        found = real(last)
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait(1)  # with one after the other nobody else comes
        return found

    kernel.saved_since = together
    doors.open("all")
    over(kernel)
    assert sum("late.txt" in kernel._files_before(e) for e in kernel.undo_stack) == 1


def test_nothing_is_said_of_a_program_that_ended_long_before_kvdeck(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        runs(box, "echo 1 > own.txt; " + behind(kernel, "server.sh", doors.wait("end")))
    assert press(kernel)["ok"]
    doors.open("end")
    over(kernel)
    assert kernel.agent_runs.again(kernel.agent_runs._back["run"])["ok"]
    kernel.close()
    k = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=kernel.state_dir)
    try:
        assert line(k)["text"] == "The agent made own.txt."
    finally:
        k.close()


def test_the_texts_of_the_project_lie_in_the_memory_once(kernel: Any, doors: Doors) -> None:  # noqa: F811
    puts(kernel, "large.csv", "1,2,3\n" * 1000)
    written = os.stat(kernel.workspace_root / "large.csv").st_ctime_ns
    until(lambda: settled(written, time.time_ns()), "its time does not get old enough to say that it has not changed since")
    for n in range(3):
        with answering(kernel) as box:
            runs(box, behind(kernel, f"server{n}.sh", doors.wait("end")))
    texts = [t.get("large.csv")[0] for t in kernel.agent_runs.ran_on.texts()]
    assert len(texts) == 6 and all(t is texts[0] for t in texts)


# --- in `kvdeck chat` ---


@pytest.fixture
def window(kernel: Any) -> Any:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    w = StudioWindow.__new__(StudioWindow)
    w.__dict__.update(kernel=kernel, keep=False, _refused=set(), _told_late={}, _brought=set(), _can_come_back="", _went="", tid="", _agent_took_back=lambda: "", _asked=lambda run: "",
                      ui=SimpleNamespace(), at=SimpleNamespace(), note=lambda *a: None)
    return w


@pytest.fixture
def essay(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        runs(box, "echo 'A = 2' > src/a.py; " + behind(kernel, "server.sh", doors.wait("end")))
    puts(kernel, "essay.md", "by hand\n")
    doors.open("end")
    over(kernel)


def test_undo_after_redo_begins_with_what_the_agent_did(kernel: Any, window: Any, essay: None) -> None:  # noqa: F811
    assert "essay.md was made" in window._do_undo("") and there(kernel, "src/a.py") == "A = 1\n"
    window._do_redo("")
    assert there(kernel, "src/a.py") == "A = 2\n"
    said = window._do_undo("")
    assert "Taken back: src/a.py." in said and "essay.md was made" in said and "/undo again takes that back too" in said
    assert (there(kernel, "src/a.py"), there(kernel, "essay.md")) == ("A = 1\n", "by hand\n")
    assert "Taken back: essay.md." in window._do_undo("") and there(kernel, "essay.md") is None
    window._do_redo("")  # they want it back, so it does not go again without a word before
    assert "Nothing was taken back now." in window._do_undo("") and there(kernel, "essay.md") == "by hand\n"


def test_what_the_agent_did_goes_first_whoever_brought_it_back(kernel: Any, window: Any, essay: None) -> None:  # noqa: F811
    window._do_undo("")
    assert kernel.agent_runs.again(window._can_come_back)["ok"] and there(kernel, "src/a.py") == "A = 2\n"  # "Bring it back" on the page
    assert "Taken back: src/a.py." in window._do_undo("") and there(kernel, "essay.md") == "by hand\n"


def test_a_question_in_between_and_the_file_is_told_of_anew(kernel: Any, window: Any, essay: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core import studio_window

    window._do_undo("")
    monkeypatch.setattr(studio_window.StudioWindow.__mro__[1], "run_agent_loop", lambda self, question, **kw: iter(()), raising=False)
    list(window.run_agent_loop("And now?", max_tokens=1))
    assert "Nothing was taken back now." in window._do_undo("") and there(kernel, "essay.md") == "by hand\n"
    assert "Taken back: essay.md." in window._do_undo("")


def test_undo_while_a_build_of_the_last_answer_still_runs(kernel: Any, window: Any, doors: Doors) -> None:  # noqa: F811
    for text in ("echo 'A = 2' > src/a.py", "echo 'B = 2' > src/b.py", behind(kernel, "build.sh", doors.wait("go"), "echo 1 > built.txt", doors.wait("end"))):
        with answering(kernel) as box:
            runs(box, text)
    said = window._do_undo("")  # it has written nothing yet
    assert "Taken back: src/b.py." in said and "\u201csh build.sh\u201d, which a later answer started, still runs and can write." in said
    doors.open("go")
    until(lambda: there(kernel, "built.txt"), "it was not written")
    said = window._do_undo("")
    assert "Nothing was taken back now." in said and "built.txt was made" in said and there(kernel, "src/a.py") == "A = 2\n"
    assert "Taken back: built.txt." in window._do_undo("") and "Taken back: src/a.py." in window._do_undo("")


# --- on the page ---


@needs_node
def test_the_page_does_not_cut_the_names_short() -> None:
    got = page_node(r"""
      const nodes = [], el = () => { const e = { style: {}, children: [], setAttribute() {}, contains: () => false, remove() {}, append(...c) { e.children.push(...c); }, prepend(...c) { e.children.push(...c); },
        replaceChildren(...c) { e.children = c; } }; nodes.push(e); return e; };
      const doc = { createElement: el, getElementById: () => null, body: el(), documentElement: { style: {} } };
      const { createNotices } = await import(process.argv[1]);
      createNotices(doc).setStanding([], [{ text: "a", button: "Undo all of it", quiet: true, call: "/api/studio/agent/changes/undo?run=1" },
        { text: "b", button: "Take that back too", quiet: true, whole: true, call: "/api/studio/agent/changes/undo_late?run=1" }]);
      console.log(JSON.stringify(nodes.map((n) => n.className).filter(Boolean)));""", "notices.js")
    assert got == ["notice-quiet notice-run", "notice-quiet notice-whole notice-run"]


# --- many hands, in any order ---

SHARED, OWN = ("src/a.py", "src/b.py", "new.txt", "sub/new.txt"), ("mine.md", "deep/mine.md")


def hands(k: StudioKernel, box: Any, doors: Doors, r: random.Random) -> Iterator[tuple[str, str, Any, str]]:  # noqa: F811
    """What each does: how, in which file, what stood there, and what was written."""
    for n in range(r.randint(5, 11)):
        how, name = r.choice(["command", "command", "append", "write_file", "edit_file", "program", "program", "person", "person", "saves", "own"]), r.choice(SHARED)
        name = r.choice(OWN) if how == "own" else name
        was, said = there(k, name), f"{how} {n} {r.random()}\n"
        if how in ("command", "append"):
            runs(box, f"mkdir -p sub; echo '{said.strip()}' {'>' if how == 'command' else '>>'} {name}")
        elif how == "saves":
            saves(k, name, said)
        elif how in ("program", "person", "own"):
            puts(k, name, (was or "") * r.randint(0, 1) + said)
        elif was or how == "write_file":
            box.execute("read_file", {"path": name})
            assert box.execute(how, {"path": name, "content": said} if how == "write_file" else {"path": name, "old_text": was, "new_text": was + said})["ok"]
        yield how, name, was, said


@pytest.mark.parametrize("seed,answers", [*((n, 1) for n in range(6)), (6, 3), (7, 3)])
def test_many_hands_in_the_same_files(kernel: Any, doors: Doors, seed: int, answers: int) -> None:  # noqa: F811
    """No text of the person is gone, no press takes a file without its name, and nothing of the agent or its programs stays without a word."""
    k, r = kernel, random.Random(seed)
    last: dict[str, tuple[str, str]] = {}  # who wrote each file last, and what
    theirs: dict[str, str] = {}
    agents: dict[str, set[str]] = {f: set() for f in SHARED}

    def kept(text: str) -> bool:
        return any(text.encode() in (d or b"") for d in [*(d for e in k.undo_stack for d in k._files_before(e).values()), *(k.shelf.text(row["sha"]) for row in k.shelf._read("") if row["sha"])])

    for number in range(answers):
        with answering(k) as box:
            runs(box, behind(k, f"server{number}.sh", doors.wait("end")))
            for how, name, was, said in hands(k, box, doors, r):
                if (now := there(k, name)) == was:
                    continue
                before, last[name] = last.get(name, ("", "")), (how, said)
                if how in ("person", "saves"):
                    theirs[name] = said
                elif how == "program":
                    theirs.pop(name, None)  # nobody has looked in between, so that one is gone for everybody
                if how not in ("person", "saves", "own"):
                    agents[name].add(said)
                if how in ("command", "append", "write_file", "edit_file"):
                    assert all(t in (there(k, f) or "") or kept(t) for f, t in theirs.items()), (how, name)
                    if before[0] in ("person", "program", "saves") and r.random() < 0.4:  # one step back: the text from just before it
                        res = k.undo_event()
                        assert there(k, name) == was if res["ok"] and how in ("command", "write_file") else there(k, name) in (was, now), (how, name, was, now, res)
                        last[name] = ("undo", "")
    doors.open("end")
    over(k)
    for _ in range(4 * answers):
        if (said := line(k))["button"] not in ("Undo all of it", "Take that back too"):
            break
        before = {f: there(k, f) for f in (*SHARED, *OWN)}
        res = press(k)
        went = {f for f, text in before.items() if there(k, f) != text}
        if not res["ok"]:  # without a program in it, as ever: the person saved over what the agent had done, and the press says so
            assert not went and "changed since, so" in res["error"], (said, res)
            break
        assert went <= ({f for f in before if f in said["text"]} if said["button"] == "Take that back too" else {*SHARED}), (said, went)
        assert all(before[f] is None or kept(before[f]) for f in went)
    assert all(t in (there(k, f) or "") or kept(t) for f, t in theirs.items())
    words = " ".join([n["text"] for n in k.agent_runs.notices()] + [row["path"] for row in k.agent_runs.waiting()["files"]])
    assert not [f for f, texts in agents.items() if f not in words and any(t in (there(k, f) or "") for t in texts)], words
