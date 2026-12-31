"""The coding agent does not end half way: not at KVDeck's own note while its tests fail, not with its repair in `git stash`, and not with a command that
it has only written down. And it hears in plain words that loaded files are in front of it. Seen on real commits on December 28, 2026.

A pretended model; real git in throwaway folders; no network, no GPU.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from kvlink import written_calls
from kvlink.studio import round_notes, stashes
from kvlink.studio.agent_policy import LOADED_WHOLE, BrokeOff, CodingAgentRunner, _more_than

from test_agent_one_file import ask, k as with_stored_files, load  # noqa: F401
from test_cuts import no_graphics_card, studio  # noqa: F401
from test_second_try import CODE, MINUS, RIGHT, TESTS, WRONG, call, edit, model, run, turn

TOOLS = {"run_command", "read_file", "edit_file", "mem_search"}.__contains__


def git(folder: Path, *words: str) -> str:
    who = ["-c", "user.name=a", "-c", "user.email=a@example.com", "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(folder), *who, *words], check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(name, "a")
    kernel = studio(tmp_path, {"calc.py": CODE, "test_calc.py": TESTS})
    root = kernel.workspace_root
    git(root, "init", "-q")
    git(root, "config", "user.name", "a")
    git(root, "config", "user.email", "a@example.com")
    git(root, "add", "calc.py", "test_calc.py")
    git(root, "commit", "-qm", "first")
    yield kernel
    kernel.close()


def told(sent: list[list[dict]], at: int = -1) -> str:
    return "\n".join(str(m.get("content") or "") for m in sent[at])


def notes(sent: list[list[dict]]) -> list[str]:
    return [m["content"] for m in sent[-1] if m["role"] == "user" and "rounds in a row only ran commands" in str(m["content"])]


# --- the note after rounds with only commands ---


def test_the_note_does_not_speak_of_ending_while_tests_of_the_task_fail(k) -> None:
    sent = model(k, edit(MINUS, WRONG), run(), *[run(f"echo {i}") for i in range(3)], "I stop here.")
    turn(k)
    (note,) = notes(sent)
    assert "did not all pass" in note and "has to pass, also if it failed before: while one fails, go on" in note and "everything passes" not in note
    assert "failed before your change too" not in note, "the tests that the person wants to pass always did: a run took its work back at that"
    assert "there is no limit on rounds or time" in note and "they fail without your change too" in note and "give your answer" in note, "30 of 34 runs ended rightly at a red output"


def test_the_note_denies_no_limit_that_somebody_has_set(k) -> None:
    sent = model(k, edit(MINUS, WRONG), run(), *[run(f"echo {i}") for i in range(3)], "I stop here.")
    turn(k, max_rounds=30)
    (note,) = notes(sent)
    assert "did not all pass" in note and "no limit" not in note


def test_the_note_ends_a_run_whose_tests_pass(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run(), *[run(f"echo {i}") for i in range(3)], "Done.")
    turn(k)
    (note,) = notes(sent)
    assert "everything passes, change nothing more and give your answer" in note and "did not all pass" not in note


def test_what_passed_before_an_edit_says_nothing_after_it(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run(), edit("2 * x", "x + x"), *[run(f"echo {i}") for i in range(4)], "Done.")
    turn(k)
    assert "passes" not in notes(sent)[-1] and "did not all pass" not in notes(sent)[-1]


def test_a_change_through_sed_is_an_edit(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run(), run("sed -i 's/2 \\* x/x + x/' calc.py"), *[run(f"echo {i}") for i in range(4)], "Done.")
    turn(k)
    assert "x + x" in (k.workspace_root / "calc.py").read_text()
    (note,) = notes(sent)
    assert "everything passes" not in note, "what passed was the code before it"


def test_tests_of_the_old_code_do_not_count(k) -> None:
    baseline = "git stash -q; " + run.__defaults__[0] + "; git stash pop -q"
    sent = model(k, edit(MINUS, RIGHT), run(), run(baseline), run("echo 1"), run("echo 2"), "Done.")
    turn(k)
    assert "1 failed, 2 passed" in told(sent) and "everything passes" in notes(sent)[-1]


def test_nor_when_the_stash_was_made_one_step_before(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run(), run("git stash -q"), run(), run("git stash pop -q"), "Done.")
    turn(k)
    assert "1 failed, 2 passed" in told(sent) and "everything passes" in notes(sent)[-1]


def test_before_the_first_edit_the_note_comes_later_and_then_it_comes(k) -> None:
    sent = model(k, *[run(f"echo {i}") for i in range(25)], "I found nothing.")
    turn(k)
    at = [i for i, messages in enumerate(sent) if len([m for m in messages if "only ran commands" in str(m["content"])]) > (len([m for m in sent[i - 1] if "only ran commands" in str(m["content"])]) if i else 0)]
    assert at == [8, 24] and "8 rounds" in notes(sent)[0] and "16 rounds" in notes(sent)[1], "the second time after twice as many"


def test_the_same_note_does_not_come_again_and_again(k) -> None:
    steps = []
    for i in range(6):  # each time an edit and four rounds of commands behind it: on December 29, 2026, a run got the same words 23 times so
        steps += [edit(MINUS if not i else f"{WRONG}  # {i - 1}", f"{WRONG}  # {i}"), run(), *[run(f"echo {i} {n}") for n in range(3)]]
    sent = model(k, *steps, edit(f"{WRONG}  # 5", RIGHT), run(), *[run(f"echo {n}") for n in range(3)], "Done.")
    turn(k)
    red, green = notes(sent)
    assert "did not all pass" in red and "passes" in green, "once while the tests are red, and once more when they pass: that is news"


@pytest.mark.parametrize("output, code, passed", [
    ("1 failed, 2 passed in 0.12s", 1, False), ("==== 3 passed in 0.12s ====", 0, True), ("..... [100%]\n", 0, True), (".F... [100%]\n", 0, False),
    ("FAILED tests/test_a.py::test_x - assert 1\n", 0, False), ("ERROR: file or directory not found: x\n\nno tests ran in 0.00s", 0, None), ("", 124, None),
    ("..... [ 50%]\n", 124, None), ("E   AssertionError: x\n", 0, False),
])
def test_what_an_output_says_of_the_tests(output: str, code: int, passed) -> None:
    assert round_notes.tests_passed("python -m pytest -q 2>&1 | tail -5", output, code) is passed
    assert round_notes.tests_passed("tail pytest.log", output, code) is None


# --- git stash ---


def test_a_stash_that_a_command_leaves_is_told_and_asked_for(k) -> None:
    ended = {"command": "git stash -q; kill -9 $$; git stash pop -q"}  # as when its time is over
    sent = model(k, edit(MINUS, RIGHT), call("run_command", **ended), "All done: add adds now.", run("git stash pop -q"), "The change is back in calc.py.")
    events, done = turn(k)
    assert "This command has left changes in git's stash: stash@{0}. They may not be in the files now: look with `git status`." in told(sent, 2)
    assert "Changes that a command of yours put into git's stash are still there: stash@{0}" in told(sent, 3)
    assert RIGHT in (k.workspace_root / "calc.py").read_text() and git(k.workspace_root, "stash", "list") == ""
    assert done["ok"] and done["final_text"] == "All done: add adds now.\n\nThe change is back in calc.py." and "in_stash" not in done


def test_if_it_stays_the_person_hears_of_it_and_kvdeck_leaves_it_alone(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run("git stash -q"), "Done.", "It is in the stash.")
    events, done = turn(k, max_rounds=8)
    assert len(sent) == 4, "asked once, not again and again"
    line = "(What the agent put into git's stash is still there: stash@{0}. If changes are missing in the files, you get them back in the project's folder with `git stash pop stash@{0}`.)"
    assert done["final_text"].endswith(line) and done["in_stash"] == "stash@{0}" and line in "".join(d["delta"] for e, d in events if e == "token")
    assert k.threads[done["thread_id"]]["turns"][-1]["assistant"].endswith(line)
    assert len(git(k.workspace_root, "stash", "list").splitlines()) == 1 and MINUS in (k.workspace_root / "calc.py").read_text()


def test_also_after_stop_and_after_an_error(k) -> None:
    def stop() -> str:
        k.abort_coding_agent()
        return "never read"

    model(k, edit(MINUS, RIGHT), run("git stash -q"), stop)
    assert "git's stash" in turn(k)[1]["final_text"]
    runner = CodingAgentRunner(k, auto_approve_commands=True)
    (k.workspace_root / "calc.py").write_text("x = 1\n")
    runner.toolbox.run_command(command="git stash -q")
    assert "git's stash" in runner.broken_receipt(ValueError("broken"))["final_text"]


def test_a_stash_of_the_person_is_not_spoken_of(k) -> None:
    (k.workspace_root / "calc.py").write_text(CODE + "# the person's\n")
    git(k.workspace_root, "stash")
    sent = model(k, edit(MINUS, RIGHT), run("git stash -q; true; git stash pop -q"), run("git stash list"), "Done.")
    done = turn(k)[1]
    assert len(sent) == 4 and "left changes" not in told(sent) and done["final_text"] == "Done." and "in_stash" not in done
    assert len(git(k.workspace_root, "stash", "list").splitlines()) == 1


def test_one_that_somebody_else_makes_meanwhile_is_not_the_agents(k) -> None:
    def person() -> str:
        (k.workspace_root / "test_calc.py").write_text(TESTS + "# mine\n")
        git(k.workspace_root, "stash")
        return run("echo 1")

    sent = model(k, run("echo 0"), person, "Done.")
    done = turn(k)[1]
    assert len(sent) == 3 and "stash@{" not in told(sent) and done["final_text"] == "Done."


def test_a_script_that_makes_one_is_told_without_a_claim(k) -> None:
    (k.workspace_root / "check.sh").write_text("git stash -q\n")
    sent = model(k, edit(MINUS, RIGHT), run("bash check.sh"), "Done.")
    turn(k)
    assert "something was put into git's stash: stash@{0}. If this command did it" in told(sent) and len(sent) == 3


def test_one_that_comes_later_from_what_still_runs(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run("(until [ -e go ]; do sleep 0.1; done; git stash -q) > /dev/null 2>&1 &"), run("touch go; until ls .git/refs | grep -q 'st[a]sh'; do sleep 0.1; done"), run("echo 1"), "Done.", "Still there.")
    done = turn(k)[1]
    assert "still there: stash@{0}" in told(sent) and done["in_stash"] == "stash@{0}"


def test_the_words_hold_when_the_change_is_in_both(k) -> None:
    sent = model(k, edit(MINUS, RIGHT), run("git stash -q; git stash apply -q"), "Done.", "It is in the files too.")
    turn(k, max_rounds=8)
    assert RIGHT in (k.workspace_root / "calc.py").read_text() and "They may not be in the files now: look with `git status`" in told(sent) and "NOT in the files" not in told(sent)


def test_a_file_name_with_the_word_makes_no_stash_the_agents(k) -> None:
    (k.workspace_root / "test_stash.py").write_text("")
    git(k.workspace_root, "add", "test_stash.py")

    def person() -> str:  # while this runs, the person puts something away
        return run("ls test_stash.py; (cd . && bash -c 'echo \"# mine\" >> test_calc.py'); G=git; $G stash -q")

    sent = model(k, person, "Done.")
    done = turn(k)[1]
    assert "If this command did it, take it out" in told(sent) and len(sent) == 2 and done["final_text"] == "Done.", "told, but not to pop it at the end"


@pytest.mark.parametrize("command, makes", [
    ("git stash", True), ("cd app && git stash push -m x", True), ("git -C 'a b' stash -u", True), ("bash -c 'git stash'", True), ("if a; then git stash; fi", True), ("git stash apply; git stash", True),
    ("timeout 5 git stash", True), ("timeout -k 5 -s KILL 1m git stash -q", True), ("{ git stash; }", True), ("! git stash", True), ("timeout 5 echo git stash", False),
    ("ls test_stash.py; sleep 3", False), ("git stash list", False), ("git stash pop", False), ("git log --grep stash", False), ("echo git stash", False), ("grep -rn 'git stash' docs", False),
])
def test_which_command_makes_one(command: str, makes: bool) -> None:
    assert (stashes._MAKES_ONE.search(command) is not None) is makes


@pytest.mark.parametrize("request_, asks", [
    ("Please stash my changes", True), ("put my work into the stash.", True), ("Leg das in den Stash", True), ("Run git stash first", True),
    ("fix the stash command", False), ("test_stash fails", False), ("The bug is in the stash handling", False), ("a stash that is empty crashes it", False),
])
def test_who_asks_for_a_stash_gets_one_without_a_question_more(k, request_: str, asks: bool) -> None:
    sent = model(k, edit(MINUS, RIGHT), run("git stash -q"), "It is in the stash.", "Asked again.")
    done = list(k.run_coding_agent_turn(request_, auto_approve_writes=True, auto_approve_commands=True, max_rounds=8))[-1][1]
    assert (len(sent) == 3) is asks and "left changes" in told(sent) and "git's stash is still there: stash@{0}" in done["final_text"]


@pytest.mark.parametrize("request_", ["Repair add. Do not use git stash.", "Repair add. Never stash my changes.", "Why did you stash my changes?"])
def test_words_about_a_stash_never_hide_one_from_the_person(k, request_: str) -> None:
    model(k, edit(MINUS, RIGHT), run("git stash -q"), "All done: add adds now.", "It is in the stash.")
    done = list(k.run_coding_agent_turn(request_, auto_approve_writes=True, auto_approve_commands=True, max_rounds=8))[-1][1]
    assert done["in_stash"] == "stash@{0}" and "`git stash pop stash@{0}`" in done["final_text"]


def test_a_wish_for_one_in_a_later_message_counts_too(k) -> None:
    def wish() -> str:
        assert k.amend_coding_agent(next(iter(k._active_coding_runners)), "Stash my changes at the end")["ok"]
        return run("git stash -q")

    sent = model(k, edit(MINUS, RIGHT), wish, "It is in the stash.", "never asked for")
    done = turn(k, max_rounds=8)[1]
    assert "Stash my changes at the end" in told(sent) and len(sent) == 3 and done["in_stash"] == "stash@{0}"


def test_with_several_each_is_named_with_its_command_and_the_commands_hold(k) -> None:
    """One of the person's lies between them, so the numbers count."""
    def person() -> str:
        (k.workspace_root / "test_calc.py").write_text(TESTS + "# the person's\n")
        git(k.workspace_root, "stash")
        return run("echo '# second' >> test_calc.py; git stash -q")

    model(k, edit(MINUS, RIGHT), run("git stash -q"), person, "Done.", "They are in the stash.")
    done = turn(k, max_rounds=8)[1]
    first, second = "git stash pop stash@{2}", "git stash pop stash@{0}"
    assert done["in_stash"] == "stash@{0}, stash@{2}" and f"with `{first}`, then `{second}`.)" in done["final_text"]
    for command in (first, second):
        git(k.workspace_root, *command.split()[1:])
    assert RIGHT in (k.workspace_root / "calc.py").read_text() and (k.workspace_root / "test_calc.py").read_text() == TESTS + "# second\n"
    assert len(git(k.workspace_root, "stash", "list").splitlines()) == 1


ANSWER = "All done: add adds now, and the three tests of the project pass."


@pytest.mark.parametrize("then, more", [
    ([ANSWER], ""), ([ANSWER.replace("the three", "all three")], ""), ([f"{ANSWER} It is in the stash."], "\n\nIt is in the stash."), ([run("git stash pop -q"), ANSWER], ""),
    ([f"{ANSWER}\n\n{run('git stash pop -q')}", "It is back."], "\n\nIt is back."), (["I look. " + run("git stash pop -q"), "It is back."], "\n\nIt is back."),
])
def test_after_the_question_about_the_stash_no_answer_stands_twice(k, then: list[str], more: str) -> None:
    model(k, edit(MINUS, RIGHT), run("git stash -q"), ANSWER, *then)
    events, done = turn(k, max_rounds=8)
    page = "".join(d["delta"] for e, d in events if e == "token")
    assert done["ok"] and done["final_text"].startswith(f"{ANSWER}{more}") and done["final_text"].count("All done") == page.count("All done") == 1
    assert page.count("It is") == done["final_text"].count("It is") == len(more) // 11 and ("I look." in page) is then[0].startswith("I look.")


def test_what_a_tool_has_changed_since_the_question_is_not_swallowed(k) -> None:
    """One word is new, and it is the one that counts. Before a tool has run, the same words with a change here and there are a repetition."""
    new = ANSWER.replace("the three tests of the project pass", "one of the three tests of the project fails")
    model(k, edit(MINUS, RIGHT), run("git stash -q"), ANSWER, run("git stash pop -q"), new)
    events, done = turn(k, max_rounds=8)
    assert done["final_text"] == f"{ANSWER}\n\n{new}" and new in "".join(d["delta"] for e, d in events if e == "token")
    assert _more_than(ANSWER, new) == "" and _more_than(ANSWER, new, ran=True) == new and _more_than(ANSWER, new[:-9], half=True, ran=True) and _more_than(ANSWER, ANSWER, ran=True) == ""


def test_what_ran_before_the_question_makes_no_repeated_answer_new(k) -> None:
    one = "The change is in place, and add adds now. Let me run the full suite now."
    model(k, edit(MINUS, RIGHT), one, one.replace("is in place", "is made"))
    events, done = turn(k, max_rounds=8)
    assert done["final_text"] == one and "".join(d["delta"] for e, d in events if e == "token").count("Let me run") == 1


def test_an_error_does_not_swallow_it_either(k) -> None:
    runner, new = CodingAgentRunner(k), ANSWER.replace("the three tests of the project pass", "one of the three tests of the project fails")
    for ran, kept in ((True, True), (False, False)):
        runner.so_far = {"there": ANSWER, "answered": [ANSWER], "content": [f"{new} So"], "ran": ran}
        assert (new in runner.broken_receipt(ValueError("x"))["final_text"]) is kept


@pytest.mark.parametrize("command", ["cd app && git stash -q", "git -C app stash -q", "(cd app; git stash -q)", "{ cd app; git stash -q; }"])
def test_a_repository_in_a_folder_below(k, command: str) -> None:
    app = k.workspace_root / "app"
    app.mkdir()
    (app / "x.py").write_text("x = 1\n")
    git(app, "init", "-q")
    git(app, "add", "x.py")
    git(app, "commit", "-qm", "first")
    (app / "x.py").write_text("x = 2\n")
    git(app, "stash")  # the person's, from before
    (app / "x.py").write_text("x = 3\n")
    sent = model(k, run(command), "All done.", run("git -C app stash pop stash@{0}"), "It is back.")
    done = turn(k)[1]
    assert "stash@{0} in app" in told(sent, 1) and "`git -C app stash pop stash@{0}`" in told(sent, 2) and done["final_text"] == "All done.\n\nIt is back."
    assert (app / "x.py").read_text() == "x = 3\n" and len(git(app, "stash", "list").splitlines()) == 1 and "in_stash" not in done


def test_in_a_terminal_the_word_comes_too(k) -> None:
    from kvlink.studio import agent_shell

    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    (k.workspace_root / "calc.py").write_text("x = 1\n")
    said = agent_shell.use(box, type="git stash -q", wait=30)
    assert "[This command has left changes in git's stash: stash@{0}." in said["raw_text"] and box.stashes.left() == "stash@{0}"


def test_in_a_terminal_that_stands_in_a_folder_below(k) -> None:
    from kvlink.studio import agent_shell

    app = k.workspace_root / "app"
    app.mkdir()
    (app / "x.py").write_text("x = 1\n")
    git(app, "init", "-q")
    git(app, "add", "x.py")
    git(app, "commit", "-qm", "first")
    box = CodingAgentRunner(k, auto_approve_commands=True).toolbox
    agent_shell.use(box, type="cd app; echo 'x = 2' > x.py", wait=30)
    assert "stash@{0} in app" in agent_shell.use(box, type="git stash -q", wait=30)["raw_text"]


def test_when_no_command_can_run_nobody_is_asked_to_take_it_out(k) -> None:
    runner = CodingAgentRunner(k, auto_approve_commands=True)
    box = runner.toolbox
    assert box.can_run_more()
    box.turn_deadline, box.turn_s = time.perf_counter() - 1, 60.0
    assert not box.can_run_more()
    box.turn_deadline, box.log = None, type("Log", (), {"second": True})()
    assert not box.can_run_more(), "a second try runs only the commands of the first"


@pytest.mark.parametrize("name", [".git", "commondir"])
def test_a_file_of_git_full_of_zeros(tmp_path: Path, name: str) -> None:
    if name == ".git":
        (tmp_path / ".git").write_bytes(b"\0" * 64)
    else:
        (tmp_path / "real").mkdir()
        (tmp_path / ".git").write_text(f"gitdir: {tmp_path / 'real'}\n")
        (tmp_path / "real" / "commondir").write_bytes(b"\0" * 64)
    assert stashes.there(tmp_path) == []


def test_with_another_agent_at_work_it_is_to_look_first(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    several = [False]
    box = stashes.Stashes(tmp_path, lambda: several[0])
    log = tmp_path / ".git" / "logs" / "refs" / "stash"
    log.parent.mkdir(parents=True)
    log.write_text("")
    box.before()
    log.write_text(f"{'0' * 40} {'a' * 40} a <a> 1 +0000\tWIP\n")
    several[0] = True
    said = box.after("git stash")
    assert "Another agent works in this project too" in said and box.left() == "stash@{0}"
    box.before()
    log.write_text(log.read_text() + f"{'a' * 40} {'b' * 40} a <a> 1 +0000\tWIP\n")
    box.before()  # it came between two commands: with several at work nobody knows whose it is
    assert box.left() == "stash@{1}"


def test_a_stash_that_was_left_running_is_nobodys_while_another_agent_works(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    several = [True]
    log = tmp_path / ".git" / "logs" / "refs" / "stash"
    log.parent.mkdir(parents=True)
    line = "{} {} a <a> 1 +0000\tWIP\n"
    for own in (False, True):
        log.write_text("")
        several[0] = not own
        box = stashes.Stashes(tmp_path, lambda: several[0])
        box.before()
        box.after("(sleep 9; git stash) &")
        log.write_text(line.format("0" * 40, "a" * 40))
        box.before()  # it came between two commands
        assert box.left() == ("stash@{0}" if own else "")
        log.write_text(log.read_text() + line.format("a" * 40, "b" * 40))
        box.after("echo 1")  # and during another one
        assert box.left() == ("stash@{0}, stash@{1}" if own else "")


def test_where_the_list_lies(k, tmp_path: Path) -> None:
    root = k.workspace_root
    (root / "sub").mkdir()
    (root / "calc.py").write_text("x = 1\n")
    git(root, "stash")
    mark = git(root, "rev-parse", "stash@{0}").strip()
    assert stashes.there(root) == stashes.there(root / "sub") == [mark]
    own = tmp_path / "beside"  # as a second folder of the same project looks
    (own / "x").mkdir(parents=True)
    (root / ".git" / "worktrees" / "beside").mkdir(parents=True)
    (root / ".git" / "worktrees" / "beside" / "commondir").write_text("../..\n")
    (own / ".git").write_text(f"gitdir: {root / '.git' / 'worktrees' / 'beside'}\n")
    assert stashes.there(own / "x") == [mark]
    (tmp_path / "no_git").mkdir()
    assert stashes.there(tmp_path / "no_git") == []


def test_a_command_in_a_folder_without_git(tmp_path: Path) -> None:
    kernel = studio(tmp_path, {"a.txt": "a\n"})
    try:
        sent = model(kernel, run("git stash; echo 1"), "Done.")
        assert turn(kernel)[1]["final_text"] == "Done." and len(sent) == 2
    finally:
        kernel.close()


# --- a command written as text ---

SEEN = "I'll start by running the failing tests to see the actual errors.\n\n`run_command`\n\n```\necho real-$((40+2))\n```\n\n*(tool use terminated by user)*"


@pytest.mark.parametrize("said", [
    SEEN, "I'll run the failing tests now.", "One left. Let me run the full suite:", "Let me look at the tests.", "Let me run it once more.\n\n```bash\npytest -q\n```", "Let me check why there is no output.",
])
def test_a_step_that_is_only_written_down_is_asked_for_once(k, said: str) -> None:
    once_more = [said] if said == SEEN else []  # a call as text: first the same request goes out again, and only then it is asked
    sent = model(k, said, *once_more, run("echo real-$((40+2))"), "It says real-42.")
    events, done = turn(k)
    assert not once_more or sent.pop(1) == sent[0]
    assert "real-42" in told(sent) and done["final_text"] == "It says real-42." and done["ok"]
    assert "If the person only wanted a plan or an explanation" in told(sent, 1) and "give the same answer again as it is" in told(sent, 1)
    sent = model(k, said, *once_more, said, "never asked for")
    done = turn(k, max_rounds=8)[1]
    assert len(sent) == 2 + len(once_more) and done["final_text"] == said and done["ok"]


PLAN = "I would begin with the tests, then change the minus in `add`. Let me look at the tests first."


@pytest.mark.parametrize("second, whole", [
    (PLAN, PLAN), (PLAN.replace("I would", "I'd"), PLAN), ("Nothing has to be changed.", f"{PLAN}\n\nNothing has to be changed."), ("", PLAN),
])
def test_the_first_answer_stays(k, second: str, whole: str) -> None:
    model(k, PLAN, second)
    events, done = turn(k, max_rounds=2)
    assert done["final_text"] == whole and k.threads[done["thread_id"]]["turns"][-1]["assistant"] == whole
    if second:
        assert "".join(d["delta"] for e, d in events if e == "token").strip() == whole and done["ok"], "the page shows it once"


def test_only_what_kvdeck_asked_for_is_a_repetition(k) -> None:
    """Behind a call, or when the person has written something, the same words are an answer again."""
    model(k, PLAN, run("echo 1"), PLAN)
    done = turn(k, max_rounds=8)[1]
    assert done["ok"] and done["final_text"] == PLAN

    def says_it_again() -> str:
        assert k.amend_coding_agent(next(iter(k._active_coding_runners)), "Say your answer once more")["ok"]
        return run("git stash pop -q")

    model(k, edit(MINUS, RIGHT), run("git stash -q"), ANSWER, says_it_again, ANSWER)
    events, done = turn(k, max_rounds=8)
    assert done["final_text"].count(ANSWER) == "".join(d["delta"] for e, d in events if e == "token").count(ANSWER) == 2


def test_asked_twice_and_cut_by_its_length_it_still_stands_once(k) -> None:
    half = {"type": "content", "delta": PLAN[:50]}
    model(k, edit(MINUS, RIGHT), run("git stash -q"), PLAN, PLAN, PLAN)
    real, n = k.adapter.stream_completion, [0]

    def stream(**kwargs):
        n[0] += 1
        if n[0] == 5:
            yield half
            yield {"type": "done", "completion_tokens": 8, "finish_reason": "length"}
        else:
            yield from real(**kwargs)

    k.adapter.stream_completion = stream
    events, done = turn(k, max_rounds=9)
    page = "".join(d["delta"] for e, d in events if e == "token")
    assert n[0] == 6 and done["ok"] and done["final_text"].count("I would begin") == page.count("I would begin") == 1


@pytest.mark.parametrize("asks", ["whether it meant it", "about the stash"])
@pytest.mark.parametrize("how", ["stop", "broke off", "error"])
@pytest.mark.parametrize("second, stays", [(PLAN[:50], False), (PLAN.replace("I would", "I'd")[:45], False), ("The bug is in the minus sign of `add`, and noth", True)])
def test_an_end_in_the_middle_of_a_repeated_answer(k, asks: str, how: str, second: str, stays: bool) -> None:
    """Half an answer for the second time is not shown and not kept. Half of a new one is, but for an error of KVDeck itself: then it is kept."""
    before = [] if asks.startswith("whether") else [edit(MINUS, RIGHT), run("git stash -q")]
    first = PLAN if not before else PLAN.replace("Let me look at the tests first.", "That is all there is to say about it.")
    model(k, *before, first)
    real = k.adapter.stream_completion
    n = [0]

    def stream(**kwargs):
        n[0] += 1
        if n[0] <= len(before) + 1:
            yield from real(**kwargs)
            return
        for i in range(0, len(second), 4):
            yield {"type": "content", "delta": second[i:i + 4]}
        if how == "stop":
            k.abort_coding_agent()
            yield {"type": "content", "delta": "never read"}
        raise BrokeOff("The server ended the answer.") if how == "broke off" else ValueError("broken")

    k.adapter.stream_completion = stream
    events, end = [], None
    try:
        for event in k.run_coding_agent_turn("Repair add", auto_approve_writes=True, auto_approve_commands=True, max_rounds=8):
            events.append(event)
    except ValueError as exc:
        end = exc
    assert (end is not None) is (how == "error") and n[0] == len(before) + 2
    page, kept = "".join(d["delta"] for e, d in events if e == "token"), next(iter(k.threads.values()))["turns"][-1]["assistant"]
    assert kept.startswith(first) and page.startswith(first) and kept.count("begin with the") == page.count("begin with the") == 1
    assert ("The bug is in" in kept) is stays and ("The bug is in" in page) is (stays and how != "error")
    assert how != "broke off" or "\n\nThe server ended the answer." in kept and "\n\nThe server ended the answer." in page


def test_nor_when_it_is_stopped_behind_a_repeated_answer_with_a_call(k) -> None:
    def stop() -> str:
        k.abort_coding_agent()
        return "never read"

    model(k, edit(MINUS, RIGHT), run("git stash -q"), ANSWER, f"{ANSWER}\n\n{run('echo 1')}", stop)
    assert turn(k, max_rounds=8)[1]["final_text"].count(ANSWER) == 1


def test_what_a_reply_says_more_than_the_first() -> None:
    long = " ".join(f"w{i}" for i in range(1_200))
    assert _more_than("", " new ") == "new" and _more_than("Done.", "Done. It is back.") == "It is back." and _more_than("I fix it", "I fix items") == "I fix items"
    assert _more_than(long, long) == _more_than(long, long[:5_500], half=True) == "" and _more_than(long, long[5:]) and _more_than("Done.", "D", half=True) == ""


def test_it_stays_when_the_run_is_stopped_at_the_question(k) -> None:
    def stop() -> str:
        k.abort_coding_agent()
        return "never read"

    model(k, PLAN, stop)
    assert turn(k)[1]["final_text"].startswith(PLAN)


def test_who_has_no_tools_is_not_asked_whether_it_meant_it(k) -> None:
    sent = model(k, PLAN, "never asked for")
    assert turn(k, only_tools=[], max_rounds=8)[1]["final_text"] == PLAN and len(sent) == 1


def test_a_command_at_the_end_of_an_explanation_stays_too(k) -> None:
    text = "This is how the agent runs something:\n\n`run_command`\n```bash\nls\n```"
    sent = model(k, text, "never asked for")
    done = turn(k, max_rounds=8)[1]
    assert len(sent) == 1 and done["final_text"] == text


@pytest.mark.parametrize("answer", [
    "Run the tests like this:\n\n```\npython -m pytest -q\n```", "Fixed. `add` adds now, and `python -m pytest -q` passes.", "It is a `terminal` name:\n\n```python\nx = 1\n```",
    "```python\ndef f(\n    a,\n):\n```", "def f(a, b):", "It is 4 MiB. Let me know if you want me to fix it.", "I'll leave it to you to run them.",
    "There is no draft in it. Say the word and I'll write the scene now.", "If you want that, I'll fix it.",
    "The agent calls\n\nrun_command\n```\nls\n```\n\n" + "and what it does then is explained here at some length for the person who asked about it. " * 4,
    "First I'll run the tests. Then I'll change the minus in `add` to a plus.", "I'll make no changes.", "I will write nothing until you say yes.", "I'll run nothing until you say so.",
    "I'll run the tests once you agree.", "I will not read any file.", "I need to change two files, `a.py` and `b.py`, and that breaks the public API", "Understood. I'll use tabs from now on.",
    "It is called services:", "for item in the list:", "Here are the three commands you asked for:", "Paste this in your\n\nterminal\n\n```\nnpm install\n```",
    "edit_file\n\n```python\ndef edit_file(): ...\n```", "run_command\n```bash\necho 1\n```\nThat shows it.",
])
def test_an_answer_stays_an_answer(k, answer: str) -> None:
    assert not written_calls.no_answer_yet(answer, TOOLS)
    sent = model(k, answer, "never asked for")
    assert turn(k)[1]["final_text"] == answer and len(sent) == 1


@pytest.mark.parametrize("answer", ["I'll write to you tomorrow.", "Thanks for the note. I'll update the date today.", "Understood. I'll use British spelling from now on.", "I'll run the tests now."])
def test_the_chat_asks_as_before(answer: str) -> None:
    """A letter, a line of a dialogue: only the coding agent has the wider rule."""
    assert not written_calls.only_said(answer)


# --- what is quoted never becomes a command ---

INSIDE = "<parameter=command>touch did_it</parameter>"


@pytest.mark.parametrize("text", [
    f"NOTES.md says:\n\n    <function run_command>\n    {INSIDE}\n    </function>\n\nThat is all.", f"NOTES.md says:\n\n    <function=run_command>\n    {INSIDE}\n    </function>\n\nThat is all.",
    f"NOTES.md says:\n\n    <tool_call>\n    <function=run_command>\n    {INSIDE}\n    </function>\n    </tool_call>\n\nThat is all.",
    'It says:\n\n\t<tool_call>{"name": "run_command", "arguments": {"command": "touch did_it"}}</tool_call>\n\nNo more.',
])
def test_an_indented_block_is_an_example(k, text: str) -> None:
    sent = model(k, text, "never asked for")
    done = turn(k)[1]
    assert not (k.workspace_root / "did_it").exists() and len(sent) == 1 and done["final_text"] == text


@pytest.mark.parametrize("text", [
    f"<function run_command>\n{INSIDE}\n</function>", f"- <function run_command>\n{INSIDE}\n</function>", 'Write <function run_command>{"command": "touch did_it"}</function> then.',
    f"<tool_call>\n<function run_command>\n{INSIDE}\n</function>\n</tool_call>",
])
def test_with_a_blank_nothing_runs_that_does_something(k, text: str) -> None:
    model(k, text, "I leave it.")
    turn(k, max_rounds=4)
    assert not (k.workspace_root / "did_it").exists()


def test_a_blank_in_place_of_the_equals_sign_is_read_for_a_tool_that_looks() -> None:
    text = "<tool_call>\n<function mem.search>\n<parameter=query>\nstatic_view\n</parameter>\n<parameter=top_k>\n5\n</parameter>\n</function>\n</tool_call>"
    reader = written_calls.WrittenCalls({"mem.search"}.__contains__)
    shown = "".join(map(reader.feed, text)) + reader.flush()
    assert reader.calls == [{"name": "mem.search", "arguments": {"query": "static_view", "top_k": 5}}] and not shown.strip()
    assert not written_calls.read_reply(text.removeprefix("<tool_call>\n").removesuffix("\n</tool_call>"), {"mem.search"}.__contains__)[0]
    for text in ("It is <function f at 0x7f> there.", "Write <function name> { statements } and then its body.", "<function keyword> is a tag"):
        assert written_calls.read_reply(text, {"mem.search", "name"}.__contains__) == ([], [], text)


@pytest.mark.parametrize("text", [
    'The log:\n\nread_file\n```json\n{"path": ".env"}\n```\n(tool call cancelled by user)\n', "run_command\n```\nls\n```\nTool use can be stopped with Esc.\nAnd more.",
])
def test_a_quoted_log_stays_text(text: str) -> None:
    reader = written_calls.WrittenCalls(TOOLS, ends_behind_a_call=True)
    assert "".join(map(reader.feed, text)) + reader.flush() == text and not reader.calls and not reader.errors


# --- the words about loaded files ---


def table(sent: list[dict]) -> list[str]:
    return [line for line in sent[0]["messages"][-1]["content"].split("\n") if line.startswith("VRAM_ACTIVE")]


def test_the_agent_hears_that_loaded_files_are_whole(with_stored_files) -> None:  # noqa: F811
    load(with_stored_files, a=1_000, b=1_000)
    (line,) = table(ask(with_stored_files))
    assert line.startswith(f"VRAM_ACTIVE ({LOADED_WHOLE}): ") and "a.py" in line and "b.py" in line
    assert "need not read one again" in line and "a later message says so" in line


def test_the_orders_say_the_same(k) -> None:
    sent = model(k, "Hello.")
    turn(k)
    orders = told(sent)
    assert "in front of you whole, as the memory table says, you can edit right away" in orders and "whenever you need exact numbered lines" not in orders


def test_a_part_is_not_called_whole(with_stored_files) -> None:  # noqa: F811
    load(with_stored_files, a=1_000)
    (with_stored_files.workspace_root / "b.py").write_text("".join(f"line_{i} = {i}  # the river and the sea\n" for i in range(400)))
    with_stored_files.mount_subdoc("b.py", start_char=0, end_char=6_000)
    with_stored_files.adapter.sent = []
    list(with_stored_files.run_coding_agent_turn("look"))
    whole, part = table(with_stored_files.adapter.sent)
    assert "a.py" in whole and "b.py" not in whole and part.startswith("VRAM_ACTIVE (loaded, but NOT the whole file") and "b.py" in part and "a.py" not in part


def test_nor_one_with_something_cut_out(with_stored_files) -> None:  # noqa: F811
    load(with_stored_files, a=1_000)
    b = next(b for b in with_stored_files.active_bricks if b.get("file") == "a.py")
    b["content"] = b["content"][:300] + "\n[... EXCISED 40 chars from KV ...]\n" + b["content"][340:]
    from kvlink.studio.agent_policy import _is_whole

    assert not _is_whole(b) and not _is_whole({"sliced": True, "content": "x"}) and not _is_whole({"kind": "crate", "member_contents": {"c": b["content"]}})
    assert _is_whole({"content": "x"}) and _is_whole({"kind": "crate", "member_contents": {"c": "x"}})
