"""The coding agent takes its own last answer back with KVDeck's Undo (`take_back`). Real kernel, tools, files and window, a pretended model."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink import written_calls
from kvlink.studio import stopping, take_back
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_chat_studio_agent import CODE, REPAIR, ws  # noqa: F401
from test_chat_studio_window import window
from test_pilot_rights import choose, quick  # noqa: F401
from test_pilots import until, world  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401
from test_renamed_files import lock
from test_undo_of_a_run import Says, call, kernel, text  # noqa: F401

BACK = call(take_back.TOOL)
TWO = [call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"), call("write_file", path="src/new.py", content="N = 1\n")]


def tell(k: StudioKernel, message: str, *answers: str, thread: str = "", **how: Any) -> list[dict[str, Any]]:
    """One question. Gives back the results of `undo_last_answer` in it, as the receipt has them."""
    k.adapter.answers = [*answers, "done"]
    how = {"auto_approve_writes": True, "auto_approve_commands": True, **how}
    list(k.run_coding_agent_turn(message=message, **({"thread_id": thread} if thread else {}), **how))
    return [e for e in last(k, thread)["receipt"]["tool_events"] if e["tool"] == take_back.TOOL]


def last(k: StudioKernel, thread: str = "") -> dict[str, Any]:
    return k.threads[thread or k.active_thread_id]["turns"][-1]


def runs(k: StudioKernel) -> list[str]:
    return [t["receipt"]["run"] for t in k.threads[k.active_thread_id]["turns"]]


def told(k: StudioKernel) -> str:
    return "\n".join(str(t["assistant"]) for t in stopping.as_told(k.threads[k.active_thread_id]["turns"]))


def all_files(k: StudioKernel) -> dict[str, bytes]:
    root = k.workspace_root
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file() and not {".git", ".kvstudio"} & {*p.relative_to(root).parts}}


def rules(k: StudioKernel, *some: tuple[str, str]) -> None:
    place = k.workspace_root / ".kvstudio/guardrails.json"
    place.parent.mkdir(exist_ok=True)
    place.write_text(json.dumps({"default_file_mode": "rw", "rules": [{"pattern": p, "mode": m} for p, m in some]}))


def asks(k: StudioKernel, say: Callable[[str], bool], asked: list[tuple[str, str, str]]) -> dict[str, Any]:
    """A person who is asked. For `tell`."""
    def ask(tool: str, arguments: Any, **_: Any) -> bool:
        asked.append((tool, arguments["path"], arguments["text"]))
        return say(arguments["path"])

    k.request_tool_approval_blocking = ask  # type: ignore[method-assign]
    return {"auto_approve_writes": False, "interactive_approvals": True}


# ---------------------------------------------------------------- what it is for


def test_all_of_the_last_answer_byte_for_byte(kernel: Any) -> None:  # noqa: F811
    """With a line of the person that no commit has, blanks at the end of lines, Windows line ends and no last line end."""
    (kernel.workspace_root / "src/a.py").write_bytes(b"# mine, not saved anywhere  \r\nA = 1\r\n\r\n\r\nx = 0")
    before = all_files(kernel)
    tell(kernel, "Change it", *TWO)
    assert all_files(kernel) != before
    (res,) = tell(kernel, "Take it back", BACK)
    assert all_files(kernel) == before and res["ok"]
    assert "“Change it”" in res["raw_text"] and "there: src/a.py." in res["raw_text"] and "made it: src/new.py." in res["raw_text"] and "Nothing of it is left" in res["raw_text"]
    assert sorted(res["mutated_paths"]) == ["src/a.py", "src/new.py"]


def test_moved_deleted_and_made_by_commands(kernel: Any) -> None:  # noqa: F811
    before = all_files(kernel)
    tell(kernel, "Tidy up", call("run_command", command="mv src/a.py src/z.py && rm src/b.py && mkdir more && echo 1 > more/n.txt && echo 'C = 5' > src/c.py"))
    assert (kernel.workspace_root / "more/n.txt").exists() and not (kernel.workspace_root / "src/a.py").exists()
    (res,) = tell(kernel, "Undo that", BACK)
    assert all_files(kernel) == before and res["ok"] and "src/a.py, src/b.py, src/c.py" in res["raw_text"]


def test_an_answer_without_changes_in_between_is_passed_over(kernel: Any) -> None:  # noqa: F811
    before = all_files(kernel)
    tell(kernel, "Change it", *TWO)
    tell(kernel, "What does it do?", call("read_file", path="src/a.py"))
    assert tell(kernel, "Take it back", BACK)[0]["ok"] and all_files(kernel) == before


def test_what_a_test_run_leaves_and_git_ignores_is_not_the_change(kernel: Any) -> None:  # noqa: F811
    root = kernel.workspace_root
    in_git(kernel, "report.txt")
    before = all_files(kernel)
    tell(kernel, "Change it", *TWO)
    tell(kernel, "Run the tests", call("run_command", command="echo fine > report.txt"))
    (res,) = tell(kernel, "Take your change back", BACK)
    assert "“Change it”" in res["raw_text"] and {f: d for f, d in all_files(kernel).items() if f != "report.txt"} == before and (root / "report.txt").exists()


def test_what_only_a_command_made_is_meant_if_there_is_nothing_else(kernel: Any) -> None:  # noqa: F811
    report = call("run_command", command="echo 3 passed > report.xml")
    tell(kernel, "Write me a report", report)
    assert tell(kernel, "Take it back", BACK)[0]["ok"] and not (kernel.workspace_root / "report.xml").exists()
    tell(kernel, "Change it", *TWO)
    tell(kernel, "Run the tests with a report", report)
    (res,) = tell(kernel, "Take your change back", BACK)
    assert not res["ok"] and "made report.xml with a command" in res["raw_text"] and "“Change it”" in res["raw_text"] and text(kernel, "a") == "A = 2\n" and (kernel.workspace_root / "report.xml").exists()


# ---------------------------------------------------------------- which answer


def test_twice_in_one_answer_is_once(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    first, second = tell(kernel, "Take it back", BACK, BACK)
    assert first["ok"] and first["mutated_paths"] == ["src/b.py"] and not second["mutated_paths"] and "only once" in second["raw_text"]
    assert "Still there is what your answer to “One” changed (src/a.py, src/new.py). If the person has asked for that to go too, take it back by hand" in second["raw_text"]
    assert text(kernel, "b") == "B = 1\n" and text(kernel, "a") == "A = 2\n"
    (third,) = tell(kernel, "And the one before too", BACK)
    assert "“One”" in third["raw_text"] and text(kernel, "a") == "A = 1\n"
    (none,) = tell(kernel, "Once more", BACK)
    assert not none["ok"] and none["raw_text"].startswith("Nothing was taken back. KVDeck knows of no change")


def test_never_another_conversation_and_never_a_step_of_the_person(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    here = kernel.active_thread_id
    there = kernel.create_thread(title="Another", select=False)["id"]
    kernel.write_file("src/c.py", "C = 7\n")  # the person, on the page
    (res,) = tell(kernel, "Take it back", BACK, thread=there)
    assert not res["ok"] and text(kernel, "a") == "A = 2\n" and text(kernel, "c") == "C = 7\n"
    (res,) = tell(kernel, "Take it back", BACK, thread=here)
    assert res["ok"] and text(kernel, "a") == "A = 1\n" and text(kernel, "c") == "C = 7\n"


def test_not_after_the_running_answer_has_changed_something_itself(kernel: Any) -> None:  # noqa: F811
    """"Take that back", typed while an answer works, means what it did just now. The tool would take back the answer before."""
    tell(kernel, "One", *TWO)
    for path, old, new in (("src/a.py", "A = 2", "A = 3"), ("src/b.py", "B = 1", "B = 2")):
        before = all_files(kernel)
        (res,) = tell(kernel, "Go on", call("read_file", path=path), call("edit_file", path=path, old_text=old, new_text=new), BACK)
        assert not res["ok"] and f"already changed {path}" in res["raw_text"]
        assert {f for f, d in all_files(kernel).items() if d != before[f]} == {path}
        assert kernel.agent_runs.undo(runs(kernel)[-1])["ok"]


def test_what_its_own_commands_made_is_no_hindrance(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    (res,) = tell(kernel, "Run the tests, then take it back", call("run_command", command="echo log > made_by_tests.log"), BACK)
    assert res["ok"] and text(kernel, "a") == "A = 1\n" and (kernel.workspace_root / "made_by_tests.log").exists()


def in_git(k: StudioKernel, *ignored: str) -> Callable[..., str]:
    root = str(k.workspace_root)
    (k.workspace_root / ".gitignore").write_text("".join(f"{n}\n" for n in (".kvstudio/", *ignored)))

    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", root, *a], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("config", "user.name", "R")
    git("config", "user.email", "r@example.org")
    git("add", "-A")
    git("commit", "-qm", "one")
    return git


COMMIT = call("run_command", command="git add -A && git commit -qm two")


@pytest.mark.parametrize("restart", [False, True])
def test_after_a_commit_nobody_knows_what_undo_that_means(kernel: Any, restart: bool) -> None:  # noqa: F811
    git = in_git(kernel)
    tell(kernel, "Change it", *TWO)
    tell(kernel, "Commit it", COMMIT)
    k, state, thread = kernel, kernel.state_dir, kernel.active_thread_id
    if restart:
        kernel.close()
        k = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=state)
    try:
        (res,) = tell(k, "No, undo that", BACK, thread=thread)
        assert not res["ok"] and text(k, "a") == "A = 2\n" and not git("status", "--porcelain")
        assert "your answer to “Commit it” changed something in Git itself" in res["raw_text"] and "The change before that is what your answer to “Change it” changed (src/a.py, src/new.py)." in res["raw_text"]
    finally:
        if restart:
            k.close()


def test_what_only_looks_at_git_is_no_hindrance(kernel: Any) -> None:  # noqa: F811
    in_git(kernel)
    before = all_files(kernel)
    tell(kernel, "Change it", *TWO)
    tell(kernel, "What is new?", call("run_command", command="git status --short; git diff; git log --oneline | head -3"))
    assert tell(kernel, "Take it back", BACK)[0]["ok"] and all_files(kernel) == before


def test_after_the_persons_own_undo_an_older_answer_is_not_touched(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    assert kernel.agent_runs.undo(runs(kernel)[-1])["ok"]
    (res,) = tell(kernel, "Undo that", BACK)
    assert not res["ok"] and "the person has already taken back what your answer to “Two” changed" in res["raw_text"] and "“One”" in res["raw_text"] and text(kernel, "a") == "A = 2\n"


def test_nor_when_somebody_else_has_set_the_files_back(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    (kernel.workspace_root / "src/b.py").write_text("B = 1\n")
    (res,) = tell(kernel, "Undo that", BACK)
    assert not res["ok"] and "“Two” changed is as it was before already" in res["raw_text"] and text(kernel, "a") == "A = 2\n"
    tell(kernel, "Three", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"), call("edit_file", path="src/c.py", old_text="C = 2", new_text="C = 1"))
    assert "“Three”" not in tell(kernel, "Undo that", BACK)[0]["raw_text"]  # it did nothing in the end


def test_after_rewind_an_older_answer_is_not_touched(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    kernel.rewind_thread(kernel.active_thread_id, 1)
    (res,) = tell(kernel, "Undo that", BACK)
    assert not res["ok"] and "not in this conversation any more changed src/b.py" in res["raw_text"] and text(kernel, "a") == "A = 2\n" and text(kernel, "b") == "B = 2\n"


def test_what_stayed_does_not_stand_in_the_way_for_ever(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    (kernel.workspace_root / "src/a.py").write_text("A = 2\nmine = 1\n")
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and "src/a.py stays" in res["raw_text"] and "Not touched: what your answer to “One” changed (src/c.py)." in res["raw_text"]
    (res,) = tell(kernel, "And the one before that too", BACK)
    assert res["ok"] and "“One”" in res["raw_text"] and text(kernel, "c") == "C = 1\n" and text(kernel, "a") == "A = 2\nmine = 1\n"


def test_what_the_agent_finished_by_hand_is_not_brought_back_by_it(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    (kernel.workspace_root / "src/a.py").write_text("A = 2\nmine = 1\n")
    tell(kernel, "Take it back", BACK, call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 2", new_text="A = 1"))
    assert text(kernel, "a") == "A = 1\nmine = 1\n"
    (res,) = tell(kernel, "And the one before that too", BACK)
    assert not res["ok"] and "took something back and changed files by hand too" in res["raw_text"] and "“One”" in res["raw_text"] and text(kernel, "a") == "A = 1\nmine = 1\n"


def test_an_answer_that_called_it_too_late_is_an_answer_like_any_other(kernel: Any) -> None:  # noqa: F811
    """The model has called it for a change of the same answer that it did not like. That took nothing back, and the person can still ask for it."""
    before = all_files(kernel)
    (no,) = tell(kernel, "Change it", *TWO, BACK, call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    assert not no["ok"] and all_files(kernel) != before
    assert tell(kernel, "Take it back", BACK)[0]["ok"] and all_files(kernel) == before


def test_an_answer_that_cannot_be_taken_back_is_not_passed_over(kernel: Any) -> None:  # noqa: F811
    """Nobody meant the one before it."""
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    its = runs(kernel)[-1]
    kernel.undo_stack = [e for e in kernel.undo_stack if e.get("run") != its]  # as when another KVDeck has its steps
    (res,) = tell(kernel, "Take it back", BACK)
    assert not res["ok"] and "“Two”" in res["raw_text"] and "does not have what was there before" in res["raw_text"] and text(kernel, "a") == "A = 2\n"


# ---------------------------------------------------------------- what stays


def test_what_somebody_changed_since_stays_and_is_named(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    (kernel.workspace_root / "src/a.py").write_text("A = 2\nmine = 1\n")
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and text(kernel, "a") == "A = 2\nmine = 1\n" and not (kernel.workspace_root / "src/new.py").exists()
    assert "take out by hand. Leave every other line" in res["raw_text"]
    assert "but not all of it" in res["raw_text"] and "- src/a.py stays as it is: it changed since" in res["raw_text"] and "Nothing of it is left" not in res["raw_text"]
    tell(kernel, "Change it again", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    (kernel.workspace_root / "src/b.py").write_text("mine\n")
    (res,) = tell(kernel, "Take it back", BACK)
    assert not res["ok"] and "src/b.py stays as it is: it changed since" in res["raw_text"] and text(kernel, "b") == "mine\n" and not last(kernel)["receipt"].get("took_back")


def test_what_the_person_kept_stays(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    kernel.agent_runs.keep_files(["src/a.py"])
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and text(kernel, "a") == "A = 2\n" and not (kernel.workspace_root / "src/new.py").exists() and "- src/a.py: the person has looked at this and keeps it" in res["raw_text"]


def test_when_all_is_kept_it_does_not_go_on_to_an_older_answer(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    kernel.agent_runs.keep_files(["src/a.py", "src/new.py"])
    (res,) = tell(kernel, "Take it back", BACK)
    assert not res["ok"] and "“Two”" in res["raw_text"] and "keeps it" in res["raw_text"] and text(kernel, "c") == "C = 2\n" and text(kernel, "a") == "A = 2\n"


def test_a_commit_of_that_answer_is_named(kernel: Any) -> None:  # noqa: F811
    in_git(kernel)
    tell(kernel, "Change it and commit", *TWO, COMMIT)
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and text(kernel, "a") == "A = 1\n" and "such as a commit or a branch, stays" in res["raw_text"]


# ---------------------------------------------------------------- what holds for write_file holds here


@pytest.mark.parametrize("mode", ["deny", "locked"])
def test_a_hidden_file_stays_and_its_name_is_not_said(kernel: Any, mode: str) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    if mode == "deny":
        rules(kernel, ("src/a.py", "deny"))
    else:
        lock(kernel, locked_paths=["src/a.py"])
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and text(kernel, "a") == "A = 2\n" and not (kernel.workspace_root / "src/new.py").exists()
    assert "a.py" not in json.dumps(res, ensure_ascii=False).replace("“Change it”", "") and "1 more file of that answer is hidden from you" in res["raw_text"]


def test_a_file_that_needs_a_yes_is_asked_about(kernel: Any) -> None:  # noqa: F811
    asked: list[tuple[str, str, str]] = []
    tell(kernel, "Change it", *TWO, call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    rules(kernel, ("src/a.py", "confirm_write"), ("src/b.py", "ro"))
    (res,) = tell(kernel, "Take it back", BACK, **asks(kernel, lambda path: path == "src/a.py", asked))
    assert [(tool, path) for tool, path, _ in asked] == [(take_back.TOOL, "src/a.py"), (take_back.TOOL, "src/b.py")]
    assert "“Change it”" in asked[0][2] and "1 lines go and 1 come back" in asked[0][2] and "A = " not in asked[0][2]  # no text of the file
    assert text(kernel, "a") == "A = 1\n" and text(kernel, "b") == "B = 2\n" and not (kernel.workspace_root / "src/new.py").exists()
    assert re.search(r"src/b\.py stays as it is: The person said no", res["raw_text"])


def test_without_anybody_to_ask_such_a_file_stays(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    rules(kernel, ("src/a.py", "confirm_write"))
    (res,) = tell(kernel, "Take it back", BACK, auto_approve_writes=False, interactive_approvals=False)
    assert res["ok"] and text(kernel, "a") == "A = 2\n" and "src/a.py stays" in res["raw_text"]


def test_a_rule_that_comes_while_a_question_stands(kernel: Any) -> None:  # noqa: F811
    """All is looked at once more after the last question, also what needed none."""
    tell(kernel, "Change it", *TWO)
    rules(kernel, ("src/new.py", "confirm_write"))

    def yes(_: str) -> bool:
        rules(kernel, ("src/new.py", "confirm_write"), ("src/a.py", "deny"))
        return True

    (res,) = tell(kernel, "Take it back", BACK, **asks(kernel, yes, []))
    assert text(kernel, "a") == "A = 2\n" and not (kernel.workspace_root / "src/new.py").exists() and "src/a.py" not in res["raw_text"]


def test_of_a_moved_file_both_names_stay(kernel: Any) -> None:  # noqa: F811
    """One change under two names. With a yes to only one of them the text would be there twice, or nowhere."""
    tell(kernel, "Move it", call("run_command", command="mv src/a.py src/z.py"), call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    rules(kernel, ("src/a.py", "ro"))
    (res,) = tell(kernel, "Take it back", BACK, **asks(kernel, lambda path: False, []))
    assert not (kernel.workspace_root / "src/a.py").exists() and text(kernel, "z") == "A = 1\n" and text(kernel, "c") == "C = 1\n"
    assert "src/a.py stays as it is: The person said no" in res["raw_text"] and "src/z.py stays as it is: it was moved" in res["raw_text"]


def test_a_file_with_a_cut_stays(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    kernel.has_cut = lambda rel: rel == "src/a.py"
    (res,) = tell(kernel, "Take it back", BACK)
    assert text(kernel, "a") == "A = 2\n" and "src/a.py stays as it is: the person has cut" in res["raw_text"]


def test_nothing_is_written_after_stop(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    before = all_files(kernel)
    rules(kernel, ("src/new.py", "confirm_write"))

    def stop(_: str) -> bool:
        next(iter(kernel._active_coding_runners.values())).abort()
        return True

    tell(kernel, "Take it back", BACK, **asks(kernel, stop, []))
    assert all_files(kernel) == before


def test_a_helper_asks_the_agent_above_for_each_file(world: Any, quick: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The real gate: the agent above is asked as for a write, with the name of the file and without its text, and its yes is for what stood there then."""
    srv, c = world.studio(), world.client()
    k, root, out = srv.kernel, world.project, []
    c.tool("list")
    choose(srv, "session")  # so that its own yes is enough
    for n in ("one", "two", "three"):
        (root / f"{n}.py").write_text(f"{n} = 1\n")

    def turn(task: str, thread_id: str = "", gate: Any = None, **_: Any) -> Any:
        for g, calls in ((None, [("write_file", {"path": f"{n}.py", "content": f"{n} = 2\n"}) for n in ("one", "two", "three")]), (gate, [(take_back.TOOL, {})])):
            box = CodingToolbox(k, mode="legacy", interactive_approvals=True, auto_approve_writes=g is None, thread_id=thread_id)
            run = box.run = k.agent_runs.begin(thread_id)
            run.gate = g
            k._active_coding_runners[thread_id] = type("R", (), {"toolbox": box, "abort": box.stop})()
            try:
                with k.steps_of_an_agent(run):
                    out.extend(box.execute(name, a) for name, a in calls)
            finally:
                k.agent_runs.end(run)
            k.threads[thread_id]["turns"].append({"id": run.id, "user": "Change them", "assistant": "Done.", "receipt": {"run": run.id}})
        yield "done", {"final_text": "ready"}

    monkeypatch.setattr(k, "run_coding_agent_turn", turn)
    h, seen = srv.pilots._questions[c.tool("start_helper", task="do it")[2]["id"]], []
    for say in ("yes", "no", "yes"):
        until(lambda: h.waiting() or h.over.is_set())
        assert h.waiting(), out
        wish = h.waiting()
        seen.append((wish.target, wish.title, wish.body))
        if len(seen) == 3:
            (root / "three.py").write_text("three = 2\n")  # the same text again: the yes still fits
        c.tool("answer_helper", id=wish.id, say=say)
    assert h.over.wait(20)
    assert [t for t, _, _ in seen] == ["one.py", "three.py", "two.py"] and "write over one.py" in seen[0][1]
    assert all("Take back what the answer to “Change them” did: 1 lines go and 1 come back" in body and " = " not in body for _, _, body in seen)
    assert {n: (root / f"{n}.py").read_text()[-2] for n in ("one", "two", "three")} == {"one": "1", "three": "2", "two": "1"}
    assert "three.py stays as it is: The agent that you work for did not allow this" in out[-1]["raw_text"]


def test_a_comparison_run_does_not_have_it(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    for shell in (False, True):
        box = CodingAgentRunner(kernel, trial_id="t", trial_shell=shell, auto_approve_writes=True).toolbox
        assert take_back.TOOL not in {s["name"] for s in box.tool_specs()} and box.execute(take_back.TOOL, {})["denied"]
    assert text(kernel, "a") == "A = 2\n"


def test_not_in_a_second_try_and_no_second_try_after_it(kernel: Any) -> None:  # noqa: F811
    from kvlink.studio.second_try import RunLog

    box = CodingAgentRunner(kernel).toolbox
    box.log = RunLog(box)
    assert "only be used while an answer" in box.execute(take_back.TOOL, {})["error"] and box.log.hindrance == "the agent took back an earlier change, and a second try could not begin from there"
    box.log.second = True
    assert box.execute(take_back.TOOL, {})["error"] == "This tool cannot be used in a second try."


def test_without_a_running_answer_it_does_nothing(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    assert not CodingToolbox(kernel, auto_approve_writes=True, thread_id=kernel.active_thread_id).execute(take_back.TOOL, {})["ok"] and text(kernel, "a") == "A = 2\n"


def test_a_name_in_an_answer_is_no_call(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    for said in ("I could use `undo_last_answer`.", "undo_last_answer", "undo_last_answer()", "```\nundo_last_answer\n```", "- undo_last_answer: takes it back"):
        assert not tell(kernel, "How would you take it back?", said) and text(kernel, "a") == "A = 2\n"


# ---------------------------------------------------------------- everybody hears the truth, and the person can bring it back


def test_the_model_hears_that_it_was_itself(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    tell(kernel, "Take it back", BACK)
    assert "[You have taken back what this answer changed in: src/a.py, src/new.py." in told(kernel) and "The person has taken back" not in told(kernel)
    first, second = kernel.threads[kernel.active_thread_id]["turns"]
    assert first["receipt"]["taken_back_by_agent"] == ["src/a.py", "src/new.py"] and second["receipt"]["took_back"] == first["receipt"]["run"]


def test_of_two_files_one_by_the_person_and_one_by_the_agent(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"]
    tell(kernel, "Take the rest back", BACK)
    assert "[The person has taken back what this answer changed in: src/a.py." in told(kernel) and "[You have taken back what this answer changed in: src/new.py." in told(kernel)


def test_the_page_says_who_it_was_and_brings_it_back(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    after = all_files(kernel)
    tell(kernel, "Take it back", BACK)
    (line,) = kernel.agent_runs.notices()
    assert line["text"].startswith("The agent has taken its own change back: ") and line["button"] == "Bring it back"
    assert {r["why"] for r in kernel.agent_runs.kept()["files"]} >= {"The agent took its own change back"} and not kernel.agent_runs.waiting()["files"]
    assert kernel.agent_runs.again(line["call"].partition("run=")[2])["ok"] and all_files(kernel) == after
    assert "taken back" not in told(kernel) and {r["path"] for r in kernel.agent_runs.waiting()["files"]} == {"src/a.py", "src/new.py"}
    assert kernel.agent_runs.undo(runs(kernel)[0])["ok"] and "The person has taken back" in told(kernel) and "You have" not in told(kernel)


def test_it_can_be_brought_back_after_more_was_changed_in_the_same_answer_and_after_a_restart(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    tell(kernel, "Take it back, and set B to 5", BACK, call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 5"))
    assert [n["button"] for n in kernel.agent_runs.notices()] == ["Bring it back", "Undo all of it"]
    its, state = runs(kernel)[0], kernel.state_dir
    kernel.close()
    k = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=state)
    try:
        assert k.agent_runs.again(its)["ok"] and text(k, "a") == "A = 2\n" and text(k, "b") == "B = 5\n" and "taken back" not in told(k)
    finally:
        k.close()


def test_the_agent_reads_the_file_again_and_is_not_told_that_somebody_changed_it(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    kernel.adapter.answers = [call("read_file", path="src/a.py"), BACK, call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 9"), "done"]
    events = list(kernel.run_coding_agent_turn(message="Take it back, then set A to 9", auto_approve_writes=True, auto_approve_commands=True))
    assert not [p for n, p in events if n == "context_relief" and p.get("action") == "changed_elsewhere"]
    reads = [e for e in last(kernel)["receipt"]["tool_events"] if e["tool"] == "read_file"]
    assert "A = 2" in reads[0]["raw_text"] and "A = 1" in reads[1]["raw_text"] and text(kernel, "a") == "A = 9\n"


def test_the_small_places_that_know_the_tools(kernel: Any) -> None:  # noqa: F811
    """Each has a list of the tools that write, or reads the result. Without its line there the tool counts as one that only looks."""
    from kvlink.os_core.cli import format_compact_diff_summary
    from kvlink.studio import agent_policy, kept_texts
    from kvlink.studio.adapters import _tool_failed

    tell(kernel, "Change it", *TWO)
    (res,) = tell(kernel, "Take it back", BACK)
    (no,) = tell(kernel, "Take it back", BACK)
    assert format_compact_diff_summary(take_back.TOOL, {}, res) == "[done] undo_last_answer: Took back the change of an earlier answer: src/a.py, src/new.py"
    assert [_tool_failed(take_back.TOOL, r["raw_text"]) for r in (res, no)] == [False, True]
    assert [kept_texts.kind_of(take_back.TOOL, r) for r in (res, no)] == ["edited", "failed"]
    assert {e["name"].split(".")[-1]: e["policy"] for e in kernel.tool_registry.all_tool_entries()}[take_back.TOOL] == "confirm"
    assert take_back.TOOL in agent_policy.OWN_WRITES
    policy = CodingAgentRunner(kernel).policy
    policy._read_counts = {("src/a.py", "x"): 3, ("src/b.py", "x"): 3}
    policy.record_tool_outcome({"name": take_back.TOOL, "arguments": {}}, res, tool_call_id="c")
    assert policy._read_counts == {("src/b.py", "x"): 3}  # it may read what stands there now


def test_a_no_says_which_git_commands_would_take_more(kernel: Any) -> None:  # noqa: F811
    """The model once went on with `git checkout` after such a no, and a line of the person was gone."""
    (none,) = tell(kernel, "Take it back", BACK)
    tell(kernel, "One", *TWO)
    (own,) = tell(kernel, "Take the first back", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"), BACK)
    assert all("Not with `git checkout`" in r["raw_text"] and "{" not in r["raw_text"] for r in (none, own))


def test_in_the_window(ws: Path, texts: Texts) -> None:  # noqa: F811
    """/undo right after it takes back what that answer did. Else it would take back an older one, which nobody asked for."""
    (ws / "b.py").write_text("x = 1\n")
    texts.says = [REPAIR, "Repaired.", call("read_file", path="b.py"), call("edit_file", path="b.py", old_text="x = 1", new_text="x = 2"), "Done.", BACK, "It is as before."]
    said = window(ws, texts, "Repair add", "Set x to 2", "Take your change back")
    assert (ws / "b.py").read_text() == "x = 1\n" and "What was really done: 1 file changed (b.py); the change of an earlier answer was taken back; no command was run." in said
    assert "[done] undo_last_answer: Took back the change of an earlier answer: b.py" in said
    said = window(ws, texts, "/undo", more=("-c",))
    assert "That change stands again." in said and (ws / "b.py").read_text() == "x = 2\n" and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")
    window(ws, texts, "/undo", more=("-c",))
    assert (ws / "b.py").read_text() == "x = 1\n" and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")
    window(ws, texts, "/undo", more=("-c",))  # not back and forth
    assert (ws / "b.py").read_text() == "x = 1\n" and (ws / "calc.py").read_text() == CODE


def test_redo_in_the_window(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Repaired.", BACK, "It is as before."]
    said = window(ws, texts, "Repair add", "Take it back", "/redo", "/diff")
    assert (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b") and "Brought back" in said


def test_the_question_in_the_window(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".kvstudio").mkdir(exist_ok=True)
    texts.says = [call("write_file", path="conftest.py", content="x = 1\n"), "Made.", BACK, "Gone."]
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"default_file_mode": "rw", "rules": [{"pattern": "conftest.py", "mode": "confirm_write"}]}))
    said = window(ws, texts, "Make it", "y", "Take it back", "y")
    assert "May conftest.py be written? Take back what the answer to “Make it” did: this file goes. That answer made it." in said and not (ws / "conftest.py").exists()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not here")
def test_the_question_and_the_line_about_tests_on_the_page() -> None:
    root = Path(__file__).resolve().parents[1] / "studio_v2/modules"
    page = """
      const [a, b] = await Promise.all(process.argv.slice(1).map((f) => import(f)));
      const run = (n) => ({ tool: "run_command", ok: true, arguments: { command: "pytest" }, raw_text: `$ pytest\\nexit=0 elapsed=1\\n${n} passed in 1s` });
      console.log(JSON.stringify([a.questionText({ tool_name: "undo_last_answer", arguments: { path: "a.py", text: "Take back" } }),
        b.testedLine({ coding_agent: true, tool_events: [run(3), { tool: "undo_last_answer", ok: true, arguments: {}, mutated_paths: ["a.py"] }] })]));"""
    ran = subprocess.run(["node", "--input-type=module", "-e", page, *((root / f).as_uri() for f in ("approvals.js", "what_was_tested.js"))], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    question, line = json.loads(ran.stdout)
    assert question == {"title": "The agent wants to take back its change of a file", "body": "a.py\n\nTake back"} and "no tests run after the last change" in line


# ---------------------------------------------------------------- after the reader of December 29


def test_half_of_it_is_never_called_nothing(kernel: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The disk is full, and the way back does not work either. Also when another file stays for a reason of its own."""
    for kept in ([], ["src/c.py"]):
        tell(kernel, "Change it", *TWO, call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
        kernel.agent_runs.keep_files(kept)
        real, n = kernel._put_file, []

        def put(*a: Any, **how: Any) -> Any:
            n.append(1)
            if len(n) > 1:
                raise OSError(28, "No space left on device")
            return real(*a, **how)

        with monkeypatch.context() as m:
            m.setattr(kernel, "_put_file", put)
            (res,) = tell(kernel, "Take it back", BACK)
        assert not (kernel.workspace_root / "src/new.py").exists() and text(kernel, "a") == "A = 2\n"
        assert not res["ok"] and "Nothing was taken back" not in res["raw_text"] and "Changed all the same: src/new.py" in res["raw_text"] and res["mutated_paths"] == ["src/new.py"]
        for n_, letter in (("a", "A"), ("c", "C")):
            (kernel.workspace_root / f"src/{n_}.py").write_text(f"{letter} = 1\n")


def test_what_stayed_for_want_of_a_yes_is_no_word_about_an_older_answer(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    rules(kernel, ("src/a.py", "confirm_write"))
    assert tell(kernel, "Take it back", BACK, **asks(kernel, lambda _: False, []))[0]["ok"]
    (res,) = tell(kernel, "I did not see the question. The rest of it too", BACK, **asks(kernel, lambda _: True, []))
    assert not res["ok"] and "“Two”, which you have taken back, src/a.py stayed" in res["raw_text"] and text(kernel, "c") == "C = 2\n" and text(kernel, "a") == "A = 2\n"


def test_not_after_a_commit_in_the_same_answer(kernel: Any) -> None:  # noqa: F811
    in_git(kernel)
    tell(kernel, "One", *TWO)
    (res,) = tell(kernel, "Commit it", COMMIT, BACK)
    assert not res["ok"] and "changed what Git has" in res["raw_text"] and text(kernel, "a") == "A = 2\n"
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    (res,) = tell(kernel, "Take it back", call("run_command", command="git stash -q; git stash pop -q"), BACK)  # nothing of it is left
    assert res["ok"] and text(kernel, "b") == "B = 1\n"


def test_in_a_branch_it_is_known_who_took_it_back(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", *TWO)
    branch = kernel.fork_thread(kernel.active_thread_id)["id"]
    assert tell(kernel, "Take it back", BACK, thread=branch)[0]["ok"]
    (res,) = tell(kernel, "And the one before", BACK, thread=branch)
    assert res["ok"] and text(kernel, "c") == "C = 1\n"


def test_rights_are_asked_about_and_line_ends_are_counted(kernel: Any) -> None:  # noqa: F811
    asked: list[tuple[str, str, str]] = []
    (kernel.workspace_root / "src/b.py").write_bytes(b"B = 1\r\nb = 1\r\n")
    tell(kernel, "Change it", call("run_command", command="chmod 755 src/a.py; sed -i 's/\\r$//' src/b.py"))
    rules(kernel, ("src/*.py", "ro"))
    tell(kernel, "Take it back", BACK, **asks(kernel, lambda _: False, asked))
    assert "only its rights" in asked[0][2] and "2 lines go and 2 come back" in asked[1][2] and (kernel.workspace_root / "src/a.py").stat().st_mode & 0o111


@pytest.mark.parametrize("rule", ["ro", "confirm_write"])
def test_a_file_that_becomes_read_only_while_a_question_stands(kernel: Any, rule: str) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    rules(kernel, ("src/new.py", "confirm_write"))

    def yes(_: str) -> bool:
        rules(kernel, ("src/new.py", "confirm_write"), ("src/a.py", rule))
        return True

    (res,) = tell(kernel, "Take it back", BACK, **asks(kernel, yes, []))
    assert text(kernel, "a") == "A = 2\n" and "src/a.py stays as it is" in res["raw_text"] and not (kernel.workspace_root / "src/new.py").exists()


def test_what_the_person_keeps_while_a_question_stands(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    rules(kernel, ("src/new.py", "confirm_write"))
    (res,) = tell(kernel, "Take it back", BACK, **asks(kernel, lambda _: bool(kernel.agent_runs.keep_files(["src/a.py"])), []))
    assert text(kernel, "a") == "A = 2\n" and "src/a.py: the person has looked at this and keeps it" in res["raw_text"] and "Nothing of it is left" not in res["raw_text"]


def test_undo_is_not_promised_where_a_rule_forbids_it_to_the_person_too(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    rules(kernel, ("src/a.py", "deny"))
    (res,) = tell(kernel, "Take it back", BACK)
    assert "1 more file of that answer is hidden from you and stays." in res["raw_text"] and "with Undo" not in res["raw_text"] and not kernel.agent_runs.undo(runs(kernel)[0])["ok"]


def test_killed_after_it_has_written(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """/undo then brings that back, and the same request again does not go to an older answer."""
    import signal
    import sys
    import threading

    monkeypatch.setenv("KVLINK_STATE_DIR", str(ws.parent / "state"))
    (ws / "b.py").write_text("x = 1\n")
    hold, asked = threading.Event(), threading.Event()

    class Waits(list):  # type: ignore[type-arg]
        def pop(self, *a: Any) -> Any:
            if (x := super().pop(*a)) == "WAIT":
                asked.set()
                hold.wait(60)
            return x

    texts.says = Waits([REPAIR, "Repaired.", call("read_file", path="b.py"), call("edit_file", path="b.py", old_text="x = 1", new_text="x = 2"), "Done.", BACK, "WAIT"])
    window(ws, texts, "Repair add", "Set x to 2")
    p = subprocess.Popen([sys.executable, "-c", "import sys; from kvlink.os_core.cli import main; sys.exit(main())", "chat", "--workspace", str(ws), "--backend", texts.url, "--no-tui", "-c"],
                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        p.stdin.write(b"Take your change back\n")  # type: ignore[union-attr]
        p.stdin.flush()  # type: ignore[union-attr]
        assert asked.wait(60) and (ws / "b.py").read_text() == "x = 1\n"
    finally:
        p.send_signal(signal.SIGKILL)
        p.wait(30)
        hold.set()
    texts.says = Waits([BACK, "Noted."])
    said = window(ws, texts, "Take your change back", more=("-c",))
    assert "/undo brings that change back" in " ".join(said.split()) and "KVDeck was ended in the middle of your answer" in said and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")


def test_undo_in_the_window_does_not_stand_still(ws: Path, texts: Texts) -> None:  # noqa: F811
    """The person changed the file since, so that change cannot come back. The next /undo goes to the step before."""
    (ws / "b.py").write_text("x = 1\n")
    texts.says = [REPAIR, "Repaired.", call("read_file", path="b.py"), call("edit_file", path="b.py", old_text="x = 1", new_text="x = 2"), "Done.", BACK, "It is as before."]
    window(ws, texts, "Repair add", "Set x to 2", "Take your change back")
    (ws / "b.py").write_text("mine\n")
    said = window(ws, texts, "/undo", "/undo", more=("-c",))
    assert "/undo again goes to the step before" in said and (ws / "calc.py").read_text() == CODE and (ws / "b.py").read_text() == "mine\n"


def test_who_switches_off_writing_by_its_name_switches_this_off_too(ws: Path, texts: Texts) -> None:  # noqa: F811
    from test_chat_studio_agent import ask

    texts.says = [REPAIR, "Repaired."]
    ask(ws, texts, "Repair add")
    texts.says = [BACK, "Done."]
    ask(ws, texts, "-c", "--exclude-tools", "write_file,edit_file,run_command,terminal", "Only look")
    assert (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")


def test_a_step_that_undo_has_no_text_of(kernel: Any) -> None:  # noqa: F811
    """Of the whole answer: then nobody goes on to the one before. Of one file: it is named."""
    tell(kernel, "One", call("edit_file", path="src/c.py", old_text="C = 1", new_text="C = 2"))
    tell(kernel, "Two", call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    kernel.undo_kept.forget(["src/b.py"])
    (res,) = tell(kernel, "Take it back", BACK)
    assert not res["ok"] and "does not have what was there before" in res["raw_text"] and text(kernel, "c") == "C = 2\n"
    tell(kernel, "Three", *TWO, call("run_command", command="ln -s a.py src/link.py"))
    (res,) = tell(kernel, "Take it back", BACK)
    assert res["ok"] and "- src/link.py: KVDeck cannot take this back." in res["raw_text"] and "but not all of it" in res["raw_text"]


def test_what_undo_does_not_reach_lies_between(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "One", *TWO)
    tell(kernel, "Two", call("run_command", command="ln -s a.py src/link.py"))
    (res,) = tell(kernel, "Take it back", BACK)
    assert not res["ok"] and "“Two” changed files, and KVDeck does not have" in res["raw_text"] and text(kernel, "a") == "A = 2\n"


SAID = "I'll take back the change from my last answer.\n\nThe undo is complete, and both files are restored byte for byte."


@pytest.mark.parametrize("begins", [SAID, "I\u2019ll take back all the changes from the rename so the files are back to how they were."])
def test_who_only_says_that_it_takes_back_is_asked_once(kernel: Any, begins: str) -> None:  # noqa: F811
    """Seen in the run that decided about this tool: nothing had been called, and the person read that all was restored."""
    before = all_files(kernel)
    tell(kernel, "Change it", *TWO)
    (res,) = tell(kernel, "Take it back", begins, BACK)
    assert res["ok"] and all_files(kernel) == before


def test_it_is_asked_once_and_only_where_nothing_was_called(kernel: Any) -> None:  # noqa: F811
    tell(kernel, "Change it", *TWO)
    changed, asks_ = all_files(kernel), []
    for request, answers in (("Take it back", [SAID, SAID]), ("Do not change anything. How is it taken back?", [SAID]), ("Take it back", [BACK, SAID])):
        kernel.adapter.answers = [*answers, "done"]
        events = list(kernel.run_coding_agent_turn(message=request, auto_approve_writes=True, auto_approve_commands=True))
        asks_.append(sum(n == "tool_parse_error" for n, _ in events))
        assert (all_files(kernel) == changed) is (answers[0] is SAID)
    assert asks_ == [1, 0, 0]


@pytest.mark.parametrize("text, holds", [
    (SAID, True), ("Let me undo that.", True), ("I'll put everything back the way it was.", True),
    ("The change is taken back.", False), ("I took it back already.", False), ("I'll add the test.", False), ("To take it back, run git checkout.", False)])
def test_what_counts_as_saying_so(text: str, holds: bool) -> None:  # noqa: F811
    assert written_calls.says_it_takes_back(text, "Undo that") is holds
