"""What a program of the agent writes after its step (`ran_on`): Undo says it, leaves it, and takes it with one press more. What the person does in that
time never goes by itself. Real programs in real terminals and shells; each waits for a file outside of the project, so no test is about time. CPU only."""
from __future__ import annotations

import contextlib
import json
import os
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import undo_marks
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_agent_in_the_terminal import use
from test_chat_studio_agent import ws  # noqa: F401
from test_page_second_round import needs_node
from test_pilots import http_call, world  # noqa: F401
from test_take_back import BACK, in_git, tell
from test_terminals import until
from test_undo_of_a_run import Says, call, kernel, run  # noqa: F401
from test_a_change_is_told_once import page_node

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self") or not hasattr(os, "pidfd_open"), reason="only Linux says when a program has ended")


class Doors:
    """A program waits at each until the test opens it. All are open at the end, and when the folder is gone, so that nothing stays."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir()

    def wait(self, name: str) -> str:
        return f"until [ -e {self.folder}/{name} ] || [ -e {self.folder}/all ] || [ ! -d {self.folder} ]; do sleep .02; done"

    def open(self, name: str) -> None:
        (self.folder / name).touch()


@pytest.fixture
def doors(tmp_path: Path) -> Iterator[Doors]:
    d = Doors(tmp_path / "doors")
    yield d
    d.open("all")


@contextlib.contextmanager
def answering(k: StudioKernel, by: str = "") -> Iterator[CodingToolbox]:
    """One answer of the agent, which works with its tools as long as this goes on."""
    box = CodingToolbox(k, mode="kv_os", auto_approve_commands=True, auto_approve_writes=True)
    box.run = k.agent_runs.begin("t")
    try:
        with k.steps_of_an_agent(box.run, by=by, who=by):
            yield box
    finally:
        k.agent_runs.end(box.run)


def program(k: StudioKernel, name: str, *lines: str) -> str:
    """A script beside the project, and the line that starts it."""
    place = k.workspace_root.parent / name
    place.write_text("\n".join(lines) + "\n")
    return f"sh {place}"


def over(k: StudioKernel) -> None:
    until(lambda: not k.agent_runs.ran_on._of, "nobody has heard that the program ended")


def there(k: StudioKernel, name: str) -> Any:
    place = k.workspace_root / name
    return place.read_text() if place.exists() else None


def line(k: StudioKernel) -> dict[str, Any]:
    found = [n for n in k.agent_runs.notices() if n["button"] != "Bring it back"]
    return found[0] if found else {"text": "", "button": ""}


def press(k: StudioKernel) -> dict[str, Any]:
    """The button of that line."""
    address = urllib.parse.urlsplit(line(k)["call"])
    asked = dict(urllib.parse.parse_qsl(address.query))
    return getattr(k.agent_runs, address.path.rpartition("/")[2])(asked.pop("run"), **asked)


def shown(k: StudioKernel, *names: str) -> dict[str, str]:
    """These files, as the list of changes showed them with the word that perhaps the person did it."""
    return {r["path"]: r["mark"] for r in k.agent_runs.waiting()["files"] if r["path"] in names and "late" in r}


def saves(k: StudioKernel, name: str, text: str) -> None:
    """The person, in KVDeck's own editor."""
    page = threading.Thread(target=k.write_file, args=(name, text))
    page.start()
    page.join()


BY = "by that program or by you: KVDeck cannot tell."


def test_a_file_that_was_made_after_the_wait_and_that_later_programs_go_on_with(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The trial of December 30: three programs, each adds a line to a new file, the first one just after its wait."""
    count = program(kernel, "count.sh", doors.wait("$1"), 'echo "line $1" >> rounds.txt')
    with answering(kernel) as box:
        use(box, type=f"{count} 1", wait=0)
        doors.open("1")
        until(lambda: use(box, wait=0)["state"] == "prompt", "it does not end")
        for n in "23":
            doors.open(n)
            assert use(box, type=f"{count} {n}")["mutated_paths"] == ["rounds.txt"]
    assert there(kernel, "rounds.txt") == "line 1\nline 2\nline 3\n"
    said = line(kernel)
    assert said["button"] == "Undo all of it" and "ran on after its step, rounds.txt was made, " + BY in said["text"] and "leaves that as it is" in said["text"]
    assert press(kernel)["ok"] and there(kernel, "rounds.txt") == "line 1\n"
    said = line(kernel)
    assert said["button"] == "Take that back too" and said["text"].startswith("While \u201csh ") and "count.sh 1\u201d ran on" in said["text"]
    assert press(kernel)["ok"] and there(kernel, "rounds.txt") is None and not line(kernel)["text"]
    assert kernel.agent_runs.again(kernel.agent_runs._back["run"])["ok"] and there(kernel, "rounds.txt") == "line 1\n"


@pytest.mark.parametrize("tool", ["terminal", "run_command"])
def test_made_changed_deleted_and_renamed_after_the_step(kernel: Any, doors: Doors, tool: str) -> None:  # noqa: F811
    its = program(kernel, "work.sh", doors.wait("go"), "echo new > made.txt; echo 'A = 9' > src/a.py; rm src/b.py; mv src/c.py src/d.py")
    with answering(kernel) as box:
        assert use(box, type=its, wait=0)["ok"] if tool == "terminal" else box.execute("run_command", {"command": f"{its} > /dev/null 2>&1 &"})["ok"]
        box.execute("write_file", {"path": "own.txt", "content": "mine\n"})
    doors.open("go")  # the answer is over before the program
    over(kernel)
    text = line(kernel)["text"]
    assert "The agent made own.txt." in text and "src/a.py was changed, made.txt, src/d.py were made and src/b.py, src/c.py were deleted, by that program" in text
    assert press(kernel)["ok"] and there(kernel, "own.txt") is None
    assert [there(kernel, n) for n in ("made.txt", "src/a.py", "src/b.py", "src/c.py", "src/d.py")] == ["new\n", "A = 9\n", None, None, "C = 1\n"]
    assert press(kernel)["ok"]
    assert [there(kernel, n) for n in ("made.txt", "src/a.py", "src/b.py", "src/c.py", "src/d.py")] == [None, "A = 1\n", "B = 1\n", "C = 1\n", None]


def test_what_the_person_does_meanwhile_never_goes_by_itself(kernel: Any, doors: Doors) -> None:  # noqa: F811
    root = kernel.workspace_root
    with answering(kernel) as box:
        use(box, type=program(kernel, "server.sh", doors.wait("go"), "echo 'B = 9' > src/b.py", doors.wait("end")), wait=0)
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        (root / "draft.md").write_text("with another editor\n")
        saves(kernel, "src/c.py", "C = 7\n")
        saves(kernel, "src/b.py", "B = 7\n")
        doors.open("go")  # and the program writes over that one
        until(lambda: there(kernel, "src/b.py") == "B = 9\n", "it was not written")
        assert use(box, wait=0)["state"] == "busy"
    said = line(kernel)["text"]
    assert "draft.md" in said and "src/b.py" in said and "src/c.py" not in said
    res = press(kernel)
    assert res["ok"] and there(kernel, "src/a.py") == "A = 1\n" and "server.sh\u201d still runs and can write again" in res["text"]
    assert (there(kernel, "draft.md"), there(kernel, "src/c.py"), there(kernel, "src/b.py")) == ("with another editor\n", "C = 7\n", "B = 9\n")
    res = kernel.agent_runs.undo_files(["src/b.py"], shown(kernel, "src/b.py"))  # the person knows that this was not theirs
    assert res["ok"] and there(kernel, "src/b.py") == "B = 7\n" and there(kernel, "draft.md") == "with another editor\n"


def test_after_the_end_of_the_program_nothing_counts_any_more(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        use(box, type=program(kernel, "build.sh", doors.wait("go"), "echo 1 > built.txt"), wait=0)
        doors.open("go")
        over(kernel)  # an event: the agent has not looked again
        (kernel.workspace_root / "mine.txt").write_text("mine\n")
        assert use(box, wait=0)["state"] == "prompt"
    assert "built.txt was made" in line(kernel)["text"] and "mine.txt" not in line(kernel)["text"]
    assert press(kernel)["ok"] and there(kernel, "built.txt") is None and there(kernel, "mine.txt") == "mine\n"


def test_in_the_terminal_of_the_person_only_what_the_agent_started_counts(kernel: Any, doors: Doors) -> None:  # noqa: F811
    mine = kernel.terminals.open()
    kernel.terminals.typed(mine.id, f"({doors.wait('mine')}; echo 1 > by_me.txt; {doors.wait('end')}) &\r")
    until(lambda: mine.behind(), "it does not run")
    with answering(kernel) as box:
        use(box, type=f"({doors.wait('its')}; echo 1 > by_it.txt) &", terminal=mine.name)
        assert kernel.agent_runs.ran_on._of
        doors.open("its")
        over(kernel)  # although the program of the person goes on
        assert mine.goes_on()
        doors.open("mine")
        until(lambda: there(kernel, "by_me.txt"), "it was not written")
    assert "by_it.txt was made" in line(kernel)["text"] and "by_me.txt" not in line(kernel)["text"]


def test_the_person_answers_a_program_of_the_agent_in_their_terminal(kernel: Any, doors: Doors) -> None:  # noqa: F811
    mine = kernel.terminals.open()
    with answering(kernel) as box:
        use(box, type=program(kernel, "asks.sh", "echo Really?; read x", doors.wait("go"), "echo $x > said.txt"), terminal=mine.name, wait=1)
        until(lambda: mine.runs().endswith("asks.sh"), "it does not run")
        kernel.terminals.typed(mine.id, "yes\r")
        use(box, terminal=mine.name, wait=0)
        doors.open("go")
        over(kernel)
    assert there(kernel, "said.txt") == "yes\n" and "said.txt was made" in line(kernel)["text"]


def test_a_step_that_leaves_nothing_of_the_agents_there(kernel: Any, doors: Doors) -> None:  # noqa: F811
    mine = kernel.terminals.open()
    kernel.terminals.typed(mine.id, f"({doors.wait('end')}) &\r")
    until(lambda: mine.behind(), "it does not run")
    with answering(kernel) as box:
        use(box, type="echo hello", terminal=mine.name)
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        assert not kernel.agent_runs.ran_on._of


def test_a_new_child_of_the_persons_program_is_not_the_agents(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """Their dev server starts a worker while the line of the agent runs in the same terminal."""
    mine = kernel.terminals.open()
    kernel.terminals.typed(mine.id, f"({doors.wait('one')}; (touch {doors.folder}/started; {doors.wait('end')}) & {doors.wait('end')}) &\r")
    until(lambda: mine.behind(), "it does not run")
    with answering(kernel) as box:
        use(box, type=f"touch {doors.folder}/one; {doors.wait('started')}", terminal=mine.name)
        assert (doors.folder / "started").exists() and not kernel.agent_runs.ran_on._of


def test_what_a_step_changed_and_a_program_after_it_stays_whole(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        box.execute("run_command", {"command": f"echo 'A = 2' > src/a.py; echo 'B = 2' > src/b.py; {program(kernel, 'late.sh', doors.wait('go'), 'echo more >> src/a.py')} > /dev/null 2>&1 &"})
        doors.open("go")
        over(kernel)
    res = press(kernel)
    assert res["ok"] and there(kernel, "src/b.py") == "B = 1\n" and there(kernel, "src/a.py") == "A = 2\nmore\n"
    assert "src/a.py also changed while a program ran on after its step, by that program or by you, so it stays." in res["text"]
    assert press(kernel)["ok"] and there(kernel, "src/a.py") == "A = 1\n"


def test_the_log_of_a_server_does_not_fill_undo(kernel: Any, doors: Doors) -> None:  # noqa: F811
    root = kernel.workspace_root
    serve = program(kernel, "serve.sh", "for n in 1 2 3 4 5 6 7 8 9; do", doors.wait("$n"), 'echo "request $n" >> server.log; done')
    with answering(kernel) as box:
        use(box, type=serve, wait=0)
        for n in range(1, 9):
            doors.open(str(n))
            until(lambda n=n: (there(kernel, "server.log") or "").endswith(f"request {n}\n"), "it was not written")
            box.execute("run_command", {"command": f"echo {n} >> own.txt" if n % 2 else "true"})
    holds = [e for e in kernel.undo_stack if "server.log" in kernel._files_before(e)]
    assert len(holds) <= 2 and sum(len(kernel._files_before(e)["server.log"] or b"") for e in holds) <= len("request 1\n") * 2
    press(kernel)
    assert there(kernel, "own.txt") is None and there(kernel, "server.log") == "".join(f"request {n}\n" for n in range(1, 9))
    assert press(kernel)["ok"] and there(kernel, "server.log") is None and root.exists()


def test_after_undo_the_line_offers_only_what_is_left(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """A file that the program made, a command changed, and the program changed again. It stood there as "Undo all of it" once more, and that press could do nothing."""
    with answering(kernel) as box:
        use(box, type=program(kernel, "server.sh", doors.wait("1"), "echo 1 >> server.log", doors.wait("2"), "echo 3 >> server.log"), wait=0)
        doors.open("1")
        until(lambda: there(kernel, "server.log") == "1\n", "it was not written")
        box.execute("run_command", {"command": "echo 2 >> server.log; echo 1 > own.txt"})
        doors.open("2")
        over(kernel)
    assert line(kernel)["button"] == "Undo all of it" and press(kernel)["ok"]
    assert there(kernel, "own.txt") is None and there(kernel, "server.log") == "1\n2\n3\n"
    assert line(kernel)["button"] == "Take that back too" and "The agent changed" not in line(kernel)["text"]
    assert press(kernel)["ok"] and there(kernel, "server.log") is None


def test_a_log_that_never_rests(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """It grows also while KVDeck looks. With a pause between two lines: without one the test held up the disk of the whole computer."""
    with answering(kernel) as box:
        use(box, type=program(kernel, "busy.sh", doors.wait("go"), f"until [ -e {doors.folder}/end ] || [ -e {doors.folder}/all ] || [ ! -d {doors.folder} ]; do echo line >> server.log; sleep .01; done"), wait=0)
        doors.open("go")  # after the step: what it writes while the step still runs belongs to the step, and one press takes back both
        until(lambda: there(kernel, "server.log"), "it does not run")
        for n in range(6):
            assert box.execute("run_command", {"command": f"echo {n} > own.txt"})["ok"]
    holds = [(e["label"], len(kernel._files_before(e)["server.log"] or b""), e["revert"].get("late"), e["revert"].get("late_too")) for e in kernel.undo_stack if "server.log" in kernel._files_before(e)]
    assert len(holds) <= 2, holds
    doors.open("end")
    over(kernel)
    res = press(kernel)
    assert res["ok"] and there(kernel, "own.txt") is None and there(kernel, "server.log"), res
    res = press(kernel)
    assert res["ok"] and there(kernel, "server.log") is None, res


def test_after_undo_the_program_writes_again(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        use(box, type=program(kernel, "again.sh", doors.wait("1"), "echo 1 > state.txt", doors.wait("2"), "echo 2 > state.txt"), wait=0)
    doors.open("1")
    until(lambda: there(kernel, "state.txt"), "it was not written")
    assert not line(kernel)["text"] and not kernel.agent_runs.undo(box.run.id)["ok"]  # it still runs, and nobody has looked until this press
    assert press(kernel)["ok"] and there(kernel, "state.txt") is None
    doors.open("2")
    over(kernel)
    assert "state.txt was made" in line(kernel)["text"] and press(kernel)["ok"] and there(kernel, "state.txt") is None


def test_a_press_holds_only_for_what_the_person_was_told(kernel: Any, doors: Doors) -> None:  # noqa: F811
    """The person writes between the line and the press, in a file that nobody has told of yet, in one that was told, and in one that the agent changed."""
    root = kernel.workspace_root
    with answering(kernel) as box:
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        use(box, type=program(kernel, "server.sh", doors.wait("go"), "echo 1 > one.txt; echo 1 > two.txt", doors.wait("end")), wait=0)
    doors.open("go")
    until(lambda: there(kernel, "two.txt"), "it was not written")
    kernel.agent_runs.ran_on.look([box.run.id])
    told, rows = kernel.agent_runs.late_state(box.run.id), shown(kernel, "one.txt", "two.txt")
    assert set(rows) == {"one.txt", "two.txt"}
    for name in ("new.txt", "two.txt", "src/a.py"):
        (root / name).write_text("mine\n")
    assert kernel.agent_runs.undo_late(box.run.id, told)["code"] == "CHANGED_SINCE"
    kernel.agent_runs.undo_files(["one.txt", "two.txt", "src/a.py", "new.txt"], rows)
    assert [there(kernel, n) for n in ("one.txt", "two.txt", "src/a.py", "new.txt")] == [None, "mine\n", "mine\n", "mine\n"]
    assert not kernel.agent_runs.undo(box.run.id)["ok"] and there(kernel, "src/a.py") == "mine\n"


def test_the_buttons_of_the_page(world: Any, doors: Doors) -> None:  # noqa: F811
    srv = world.studio()
    k = srv.kernel
    person = {"X_Studio_Human_Token": k.guardrails.human_token, "Origin": f"http://127.0.0.1:{srv.server_address[1]}"}
    with answering(k) as box:
        box.execute("run_command", {"command": "echo 1 > own.txt"})
        use(box, type=program(k, "late.sh", doors.wait("go"), "echo 1 > one.txt; echo 1 > two.txt"), wait=0)
        doors.open("go")
        over(k)
    assert http_call(srv, "PUT", line(k)["call"], {}, **person)[0] == 200 and there(k, "own.txt") is None and there(k, "one.txt") == "1\n"
    old = line(k)["call"]
    code, said = http_call(srv, "PUT", "/api/studio/agent/changes/undo", {"files": ["one.txt"], "late": shown(k, "one.txt")}, **person)
    assert code == 200 and there(k, "one.txt") is None, said
    assert http_call(srv, "PUT", old, {}, **person)[0] == 409 and there(k, "two.txt") == "1\n"  # the line has other words by now
    assert http_call(srv, "PUT", line(k)["call"], {}, **person)[0] == 200 and there(k, "two.txt") is None


def test_two_agents_do_not_claim_the_same(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel, "One") as one:
        use(one, type=program(kernel, "one.sh", doors.wait("go"), "echo 1 > by_one.txt", doors.wait("end")), wait=0)
        with answering(kernel, "Two") as two:
            two.execute("run_command", {"command": "echo 2 > by_two.txt"})
            two.execute("write_file", {"path": "src/a.py", "content": "A = 5\n"})
        doors.open("go")
        until(lambda: there(kernel, "by_one.txt"), "it was not written")
    texts = [n["text"] for n in kernel.agent_runs.notices()]
    assert len(texts) == 2 and sum("by_two.txt" in t for t in texts) == sum("by_one.txt" in t for t in texts) == sum("src/a.py" in t for t in texts) == 1
    kernel.agent_runs.undo_late(one.run.id, kernel.agent_runs.late_state(one.run.id))
    assert there(kernel, "by_one.txt") is None and there(kernel, "by_two.txt") == "2\n" and there(kernel, "src/a.py") == "A = 5\n"


@pytest.mark.parametrize("goes_on", [False, True])
def test_kvdeck_is_closed_and_opened_again(kernel: Any, doors: Doors, goes_on: bool) -> None:  # noqa: F811
    its = program(kernel, "long.sh", doors.wait("go"), "echo 1 > late.txt", doors.wait("then"), "echo 1 > unseen.txt")
    with answering(kernel) as box:
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        box.execute("run_command", {"command": f"nohup {its} > /dev/null 2>&1 &"}) if goes_on else use(box, type=its, wait=0)
    doors.open("go")
    until(lambda: there(kernel, "late.txt"), "it was not written")
    kernel.close()
    doors.open("then")
    if goes_on:
        until(lambda: there(kernel, "unseen.txt"), "it does not go on")
    k = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=kernel.state_dir)
    try:
        said = line(k)["text"]
        assert "The agent changed src/a.py." in said and "late.txt was made, " + BY in said
        assert ("Undo cannot take back what may have been written after KVDeck ended by sh " in said) is goes_on
        assert press(k)["ok"] and there(k, "src/a.py") == "A = 1\n" and there(k, "late.txt")
        assert press(k)["ok"] and there(k, "late.txt") is None
    finally:
        k.close()


def test_what_git_put_there_is_not_the_programs(kernel: Any, doors: Doors) -> None:  # noqa: F811
    git = in_git(kernel)
    git("checkout", "-qb", "other")
    (kernel.workspace_root / "src/a.py").write_text("A = 'other'\n")
    (kernel.workspace_root / "src/b.py").unlink()
    git("add", "-A")
    git("commit", "-qm", "two")
    git("checkout", "-q", "-")
    with answering(kernel) as box:
        use(box, type=program(kernel, "server.sh", doors.wait("go"), "echo 1 > its.txt", doors.wait("end")), wait=0)
    git("checkout", "-q", "other")  # by the person, while it runs
    doors.open("go")
    until(lambda: there(kernel, "its.txt"), "it was not written")
    kernel.agent_runs.ran_on.look([box.run.id])
    assert list(kernel.agent_runs.late_files(box.run.id)) == ["its.txt"]


def test_a_hidden_file_is_only_named_and_its_text_not_kept(kernel: Any, doors: Doors) -> None:  # noqa: F811
    (kernel.workspace_root / ".env").write_text("KEY=one\n")
    with answering(kernel) as box:
        use(box, type=program(kernel, "keys.sh", doors.wait("go"), "echo KEY=two > .env; echo 1 > seen.txt"), wait=0)
        doors.open("go")
        over(kernel)
    assert ".env changed then too, and Undo does not reach that." in line(kernel)["text"]
    assert press(kernel)["ok"] and there(kernel, ".env") == "KEY=two\n" and there(kernel, "seen.txt") is None
    assert not any(b"KEY=" in (d or b"") for e in kernel.undo_stack for d in kernel._files_before(e).values())


def test_a_file_that_is_forgotten_meanwhile_is_kept_nowhere(kernel: Any, doors: Doors) -> None:  # noqa: F811
    (kernel.workspace_root / "src/b.py").write_text("SECRET = 1\n")
    with answering(kernel) as box:
        use(box, type=program(kernel, "late.sh", doors.wait("go"), "echo 'B = 9' > src/b.py; echo 1 > late.txt"), wait=0)
    kernel.undo_kept.forget(["src/b.py"])
    doors.open("go")
    over(kernel)
    assert "late.txt was made" in line(kernel)["text"] and "src/b.py" not in line(kernel)["text"]
    assert not any(b"SECRET" in (d or b"") for e in kernel.undo_stack for d in kernel._files_before(e).values())
    assert not [r for r in kernel.shelf._read("") if r["path"] == "src/b.py"]


def test_undo_step_by_step_goes_past_it(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        use(box, type=program(kernel, "late.sh", doors.wait("go"), "echo 1 > late.txt"), wait=0)
        doors.open("go")
        over(kernel)
    step = kernel.undo_stack[-1]
    assert step["label"].endswith(", after its step: by it or by you") and kernel.last_step_in("late.txt") is None
    assert kernel.undo_event()["ok"] and there(kernel, "src/a.py") == "A = 1\n" and there(kernel, "late.txt") == "1\n"
    assert not kernel.undo_event()["ok"] and there(kernel, "late.txt") == "1\n"
    assert kernel.undo_event(step["id"])["ok"] and there(kernel, "late.txt") is None  # the person has pointed at it


def test_what_the_person_kept_or_changed_since_stays(kernel: Any, doors: Doors) -> None:  # noqa: F811
    with answering(kernel) as box:
        use(box, type=program(kernel, "late.sh", doors.wait("go"), "echo 1 > kept.txt; echo 1 > changed.txt; echo 1 > gone.txt"), wait=0)
        doors.open("go")
        over(kernel)
    kernel.agent_runs.keep_files(["kept.txt"])
    (kernel.workspace_root / "changed.txt").write_text("mine\n")
    rows = {r["path"]: r for r in kernel.agent_runs.waiting()["files"]}
    assert set(rows) == {"changed.txt", "gone.txt"} and "by that program or by you" in rows["gone.txt"]["late"] and rows["changed.txt"]["held"] and "late" not in rows["changed.txt"]
    press(kernel)
    assert [there(kernel, n) for n in ("kept.txt", "changed.txt", "gone.txt")] == ["1\n", "mine\n", None]


def test_the_agent_does_not_take_it_back_by_itself(kernel: Any, doors: Doors) -> None:  # noqa: F811
    its = program(kernel, "late.sh", doors.wait("go"), "echo 1 > late.txt")
    tell(kernel, "One", call("run_command", command=f"echo 'A = 2' > src/a.py; {its} > /dev/null 2>&1 &"), call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    doors.open("go")
    over(kernel)
    (res,) = tell(kernel, "Take it back", BACK)
    assert there(kernel, "src/b.py") == "B = 1\n" and there(kernel, "src/a.py") == "A = 1\n" and there(kernel, "late.txt") == "1\n"
    assert "late.txt: changed while a program ran on after its step, by that program or by the person" in res["raw_text"]


def test_in_kvdeck_chat_the_second_undo_takes_it(kernel: Any, doors: Doors) -> None:  # noqa: F811
    from types import SimpleNamespace

    from kvlink.os_core.studio_window import StudioWindow

    with answering(kernel) as box:
        box.execute("run_command", {"command": "echo 'A = 2' > src/a.py"})
        use(box, type=program(kernel, "late.sh", doors.wait("go"), "echo 1 > late.txt"), wait=0)
        doors.open("go")
        over(kernel)
    window = StudioWindow.__new__(StudioWindow)
    window.__dict__.update(kernel=kernel, keep=False, _refused=set(), _told_late={}, _brought=set(), _can_come_back="", _went="", tid="", _agent_took_back=lambda: "", _asked=lambda run: "")
    window.__dict__.update(ui=SimpleNamespace())
    said = window._do_undo("")
    assert "Taken back: src/a.py." in said and "late.txt was made" in said and "/undo again takes that back too" in said and there(kernel, "late.txt") == "1\n"
    assert "Taken back: late.txt." in window._do_undo("") and there(kernel, "late.txt") is None


def test_many_steps_beside_a_server_leave_no_threads(kernel: Any, doors: Doors) -> None:  # noqa: F811
    def watchers() -> int:
        return sum(t.name == "what a step left running" for t in threading.enumerate())

    with answering(kernel) as box:
        use(box, type=program(kernel, "server.sh", doors.wait("end")), wait=0)
        for n in range(5):
            box.execute("run_command", {"command": f"echo {n} > n.txt"})
            assert watchers() == 1 and len(kernel._commands) == 1
    doors.open("end")
    over(kernel)
    until(lambda: not watchers(), "a thread stays")
    assert len(kernel._commands) == 0 and undo_marks.mark_now(kernel, "n.txt")


@needs_node
def test_undo_all_in_the_list_leaves_what_perhaps_the_person_did() -> None:
    got = page_node(r"""
      const { changesHtml, wireChanges } = await import(process.argv[1]);
      const { createChanges } = await import(process.argv[1]), sent = [];
      const row = (path, late) => ({ path, was: "", new: true, gone: false, held: "", added: 1, removed: 0, command: true, ...(late ? { late, mark: "abc" } : {}) });
      const files = [row("a.txt"), row("late.txt", "It changed while x ran on.")], undone = []; let press;
      const list = { files: () => files, works: () => false, count: () => 2, read: () => [], undo: (p) => undone.push(p) };
      wireChanges({ addEventListener: (_, fn) => { press = fn; } }, list, {});
      for (const dataset of [{ undoAll: "" }, { undo: "late.txt" }]) press({ target: { closest: () => ({ dataset }) } });
      const real = createChanges({ say() {}, call: async (url, how) => { if (how) sent.push(how.body); return { files, read: [], works: false, text: "" }; } });
      await real.load(); await real.undo(["a.txt"]); await real.undo(["late.txt"]);
      const html = changesHtml(list); console.log(JSON.stringify([undone, sent, html.includes("new, or by you"), html.includes("It changed while x ran on.")]));""", "changes.js")
    assert got == [[["a.txt"], ["late.txt"]], [{"files": ["a.txt"]}, {"files": ["late.txt"], "late": {"late.txt": "abc"}}], True, True], json.dumps(got)
