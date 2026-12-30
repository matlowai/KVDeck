"""The tests that a request names: which ones, how they were last seen, and that the note to an agent that only runs commands goes by them.
A pretended model, no GPU."""
from __future__ import annotations

import pytest

from kvlink.studio import asked_tests, round_notes
from kvlink.studio.asked_tests import Seen, asked

from test_agent_does_not_stop_half_way import k, notes  # noqa: F401
from test_cuts import no_graphics_card, studio  # noqa: F401
from test_second_try import MINUS, RIGHT, TEST, WRONG, edit, model, run

LINE = "python -m pytest -q -o addopts= tests/test_a.py"
WISH = f"add is wrong\n\nThese tests fail now and have to pass:\n- test_add\n\nRun them with: {TEST}\nRepair the code of the project, not the tests."


def turn(k, request: str = WISH, **how) -> tuple[list[tuple[str, dict]], dict]:
    events = list(k.run_coding_agent_turn(request, **{"auto_approve_writes": True, "auto_approve_commands": True, **how}))
    return events, events[-1][1]


# --- what a request asks for ---


@pytest.mark.parametrize("request_, names", [
    ("These tests fail now and have to pass:\n- test_a[x; y == 'z'-True]\n- test_b\n- and 9 more\n\nRun them with: " + LINE, ("test_a[x; y == 'z'-True]", "test_b")),
    (r"These tests fail now and have to pass:" + "\n" + r"- test_p[/-.*[\\/]mig[\\/].*\\.py-a/x.py-True]", (r"test_p[/-.*[\\/]mig[\\/].*\\.py-a/x.py-True]",)),
    ("Make tests/test_a.py::TestB::test_c pass.", ("tests/test_a.py::TestB::test_c",)), ("test_foo fails since yesterday. Please fix it.", ("test_foo",)),
    ("Can you get `test_foo` green again?", ("test_foo",)), ("Fix the failing test test_foo, then stop", ("test_foo",)), ("testCamelCase must pass", ("testCamelCase",)),
    ("Repair the parser so that TestParser.test_nested passes", ("TestParser.test_nested",)),
])
def test_what_is_asked_for(request_: str, names: tuple[str, ...]) -> None:
    assert asked(request_).names == names


@pytest.mark.parametrize("request_", [
    "Why does test_foo fail?", "What would you do to make test_foo pass? Do not run or change anything yet.", "test_foo has to pass. Only tell me why it does not.", "Don't run any tests. test_foo must pass later.",
    "Explain what test_foo does", "Repair add", "Make the tests pass", "Write a test, for example test_foo, that has to pass", "Rename test_foo to test_bar", "The tests in tests/test_foo.py must still pass",
    "Fix the header. test_front is red on every machine: leave it.", "Fix the header. Known failure: test_front fails, not yours.", "Run `pytest tests/test_a.py::test_b` and tell me what it says",
    "Is it true that test_foo must pass on every system?", "How do I get test_foo to pass?", "", "Fix the docs. test_foo passes today and has to go on",
])
def test_where_it_is_not_clear_nothing_is_asked_for(request_: str) -> None:
    assert asked(request_) is None


def test_the_line_and_the_count_of_the_request() -> None:
    w = asked(f"These tests fail now and have to pass:\n- test_a\n- and 9 more\n\nRun them with: {LINE}\nRepair the code of the project, not the tests. The other tests must go on passing.")
    assert w.lines == (LINE,) and w.more == 9


# --- how they were last seen ---


def seen(*names: str, more: int = 0, line: str = LINE) -> Seen:
    s = Seen(asked_tests.Asked(names, (line,) if line else (), more))
    s.changed()
    return s


def out(*failed: str, passed: int = 5) -> str:
    return "\n".join(f"FAILED tests/test_a.py::{f} - assert 1 == 2" for f in failed) + f"\n{len(failed)} failed, {passed} passed in 0.10s\n" if failed else f"{passed} passed in 0.10s\n"


def test_other_tests_that_pass_say_nothing_of_them() -> None:
    s = seen("test_x", "test_y")
    s.ran(LINE, out("TestB::test_x"), False)
    assert s.red() == ["test_x"] and not s.not_run()
    s.ran("python -m pytest -q tests/test_b.py", out(passed=673), True)  # what a run of December 30 had done just before it gave up
    s.ran("python -m pytest -q tests/test_a.py -k test_y", out(passed=1), True)
    assert s.red() == ["test_x"] and s.passed() is False
    s.changed()
    s.ran(f"cd /tmp 2>/dev/null; {LINE} 2>&1 | tail -3", out(), True)
    assert s.passed() is True


@pytest.mark.parametrize("command, output, ended, passed", [
    ("python -m pytest -q", out(), True, True), ("python -m pytest -q tests", out(), True, True), ("pytest tests/test_a.py::TestB::test_x", out(passed=1), True, True),
    ("pytest tests/test_b.py; pytest tests/test_a.py", out() + out(), True, True), ("pytest tests --ignore=tests/test_b.py", out(), True, True), ("pytest tests --ignore=tests/test_a.py", out(), True, None),
    ("pytest tests/test_a.py -k 'not test_x'", out(), True, None), ("pytest tests/test_a.py -k test_y", out(), True, None), ("pytest tests/test_b.py", out(), True, None), ("pytest --lf", out(), True, None),
    ("pytest tests/test_a.py | tail -1", "3 failed, 4 passed in 0.1s", False, None), (LINE, out("test_other"), False, True), ("pytest -v tests/test_a.py", "tests/test_a.py::TestB::test_x PASSED [ 50%]\n", None, None),
    ("pytest -v tests/test_a.py", "tests/test_a.py::TestB::test_x PASSED [ 50%]\ntests/test_a.py::test_y FAILED [100%]\n1 failed, 1 passed in 0.1s", False, True),
    ("pytest -x tests/test_a.py", out("test_other"), False, None), (LINE, "________ TestB.test_x ________\nE   assert 1\n1 failed, 3 passed in 0.1s", False, False), ("pytest", "tests/test_a.py::test_x_more FAILED [100%]\n1 failed, 1 passed in 0.1s", False, True),
    ("python -m unittest", "FAIL: test_x (tests.test_a.TestB.test_x)\nRan 3 tests in 0.1s\n\nFAILED (failures=1)", False, False),
])
def test_what_a_command_says_of_a_name(command: str, output: str, ended, passed) -> None:
    s = seen("test_x")
    s.ran(command, output, ended)
    assert s.passed() is passed


def test_a_change_makes_what_passed_old_and_a_text_does_not() -> None:
    s = seen("test_x")
    s.ran(LINE, out(), True)
    s.changed("docs/changes.md")
    s.changed("CHANGELOG.rst")
    assert s.passed() is True
    s.changed("a.py")
    assert s.passed() is None and s.not_run() == ["test_x"]


def test_what_failed_before_the_first_change_is_no_result_of_the_work() -> None:
    s = Seen(asked_tests.Asked(("test_x",), (LINE,)))
    s.ran(LINE, out("test_x"), False)
    s.changed("a.py")
    assert s.red() == [] and s.passed() is None


def test_one_case_of_a_test_is_not_another() -> None:
    s = seen("test_x[a b; c == 'd'-1]", "test_x[a-1]", "tests/test_a.py::test_z")
    s.ran(LINE, "FAILED tests/test_a.py::test_x[a b; c == 'd'-1] - ValueError: a - b\nFAILED tests/test_b.py::test_z\n2 failed, 9 passed in 1.0s", False)
    assert s.red() == ["test_x[a b; c == 'd'-1]"]


def test_those_without_a_name_are_reckoned_from_the_first_run() -> None:
    s = Seen(asked_tests.Asked(("test_a", "test_b"), (LINE,), 3))
    s.ran(LINE, out("test_a", "test_b", "test_c", "test_d", "test_e", "test_old"), False)  # one more than the request counts: it may stay
    s.changed()
    s.ran(LINE, out("test_old", "test_e"), False)
    assert s.red() == [] and s.red_of_the_others() == 1 and s.passed() is False
    s.ran(LINE, out("test_old"), False)
    assert s.passed() is True


def test_a_count_is_enough_where_tail_has_left_nothing_else() -> None:
    s = Seen(asked_tests.Asked(("test_a", "test_b"), (LINE,)))
    s.ran(f"{LINE} | tail -1", "3 failed, 5 passed in 0.1s", False)  # one of them the request does not speak of
    s.changed()
    s.ran(f"{LINE} | tail -1", "2 failed, 6 passed in 0.1s", False)
    assert s.red() == [] and s.which() == "at least 1 more of them" and s.passed() is False
    s.ran(f"{LINE} | tail -1", "1 failed, 7 passed in 0.1s", False)
    assert s.passed() is None


# --- the note after rounds with only commands ---


OTHER = "def test_other():\n    assert True\n"


def test_other_tests_that_pass_do_not_make_the_note_speak_of_ending(k) -> None:
    (k.workspace_root / "test_other.py").write_text(OTHER)
    sent = model(k, edit(MINUS, WRONG), run(), run(f"{TEST} test_other.py"), run("echo 1"), run("echo 2"), "I stop here.")
    turn(k)
    (note,) = notes(sent)
    assert "these failed when they last ran: test_add. They have to pass" in note and "everything passes" not in note and "no limit on rounds or time" in note


def test_nor_does_a_list_of_tests(k) -> None:
    sent = model(k, edit(MINUS, WRONG), run(), run(f"{TEST} --co"), run("echo 1"), run("echo 2"), "I stop here.")
    turn(k, "Repair add")
    (note,) = notes(sent)
    assert "did not all pass" in note and "everything passes" not in note
    assert round_notes.tests_passed("python -m pytest -q --collect-only", "3 tests collected in 0.01s", 0, True) is None


def test_the_note_says_that_they_have_not_run(k) -> None:
    (k.workspace_root / "test_other.py").write_text(OTHER)
    sent = model(k, edit(MINUS, RIGHT), run(f"{TEST} test_other.py"), *[run(f"echo {i}") for i in range(3)], "Done.")
    turn(k)
    (note,) = notes(sent)
    assert "has not seen them pass since your last change: test_add. Run them." in note and "everything passes" not in note


@pytest.mark.parametrize("right, last, words", [(RIGHT, TEST, "or everything passes, change nothing more"), (WRONG, TEST, "The last tests that ran did not all pass")])
def test_where_it_was_right_it_is_as_it_was(k, right: str, last: str, words: str) -> None:
    sent = model(k, edit(MINUS, right), run(last), *[run(f"echo {i}") for i in range(3)], "I stop here.")
    turn(k)
    (note,) = notes(sent)
    assert words in note
