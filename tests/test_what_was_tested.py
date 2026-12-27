"""The line under an answer of the coding agent that says which tests ran after its last change. Counted from the commands. CPU only."""
from __future__ import annotations

import json

import pytest

from test_page_first_round import needs_node, node


def edit(path: str = "src/a.py") -> dict:
    return {"tool": "edit_file", "arguments": {"path": path}, "ok": True, "mutated_paths": [path], "raw_text": "ok"}


def ran(command: str, printed: str = "", code: int = 0) -> dict:
    return {"tool": "run_command", "arguments": {"command": command}, "ok": code == 0, "mutated_paths": [], "raw_text": f"$ {command}\nexit={code} elapsed=12.5ms\nSTDOUT:\n{printed}"}


def line(*events: dict, agent: bool = True) -> str:
    receipt = json.dumps({"coding_agent": agent, "tool_events": list(events)})
    return node(f'import {{ testedLine }} from "./studio_v2/modules/what_was_tested.js"; console.log(JSON.stringify(testedLine({receipt})));')


@needs_node
@pytest.mark.parametrize("events, said", [
    ([edit(), ran("python -m pytest -q", "305 passed, 31 skipped, 20 subtests passed in 1.80s")], "Tests after the last change: pytest -q, 305 passed."),
    ([edit(), ran("cd app && .venv/bin/python -m pytest tests/test_a.py -q 2>&1 | tail -3", "12 passed in 0.1s")], "Tests after the last change: pytest tests/test_a.py -q, 12 passed. KVDeck saw no run of all tests."),
    ([edit(), ran("pytest tests/ -k name", "2 passed in 0.10s")], "Tests after the last change: pytest tests/ -k name, 2 passed. KVDeck saw no run of all tests."),
    ([edit(), ran("pytest tests", "1 failed, 304 passed in 2.00s", 1), ran("pytest tests/test_b.py", "3 passed in 0.10s")], "Not all tests passed after the last change, 1 failed: pytest tests"),
    ([edit(), ran("pytest tests", "304 passed in 2.00s"), ran("pytest tests/test_b.py", "3 passed in 0.10s")], "Tests after the last change: pytest tests, 304 passed."),
    ([ran("pytest", "304 passed in 2.00s"), edit(), ran("ls")], "KVDeck saw no tests run after the last change of a file."),
    ([edit("tests/test_a.py")], "KVDeck saw no tests run after the last change of a file."),
    ([edit(), ran("npm run -s test:unit", "ℹ tests 5\nℹ pass 4\nℹ fail 1", 1)], "Not all tests passed after the last change, 1 failed: npm run -s test:unit"),
    ([edit(), ran("cargo test", "", 101)], "The tests after the last change ended with an error (exit code 101): cargo test"),
    ([edit(), ran("pytest -q", "....", -15)], "The tests after the last change were stopped before their end: pytest -q"),
    ([edit(), {**ran("pytest -q", "...."), "raw_text": "$ pytest -q\nexit=124 elapsed=9ms [TIMEOUT KILLED PROCESS GROUP]\nSTDOUT:\n...."}], "The tests after the last change were stopped before their end: pytest -q"),
    ([edit(), ran("pytest tests/test_a.py", "3 passed in 0.10s"), ran("pytest -q", "....", -15)], "Tests after the last change: pytest tests/test_a.py, 3 passed. KVDeck saw no run of all tests."),
    ([edit(), ran("node --test a.test.js", "ℹ pass 5"), ran("node --test b.test.js", "ℹ pass 7"), ran("node --test a.test.js", "ℹ pass 5")],
     "Tests after the last change: node --test a.test.js, 5 passed; node --test b.test.js, 7 passed. KVDeck saw no run of all tests."),
    ([edit(), ran("node --test test/*.js | grep '# '; npx eslint src | tail -2", "# pass 5\n# fail 0\n✖ 9 problems (9 errors, 0 warnings)")],
     "Tests after the last change: node --test test/*.js, 5 passed. KVDeck saw no run of all tests."),  # the errors of a linter are no tests
    ([edit(), ran("pytest", "3 passed in 0.10s"), {**ran("npx eslint --fix src"), "mutated_paths": ["src/a.py"]}], "KVDeck saw no tests run after the last change of a file."),
    ([edit(), {**ran("npm run build && npm test", "# pass 5\n# fail 0"), "mutated_paths": ["lib/a.js"]}], "Tests after the last change: npm test, 5 passed."),
    ([edit(), ran("pytest", "1 failed, 4 passed in 1.00s", 1), {**ran("make pages"), "mutated_paths": ["out/a.html"]}, ran("pytest", "5 passed in 1.00s")], "Tests after the last change: pytest, 5 passed."),
    ([edit(), ran("cargo test", "test result: ok. 7 passed; 0 failed; 0 ignored")], "Tests after the last change: cargo test, 7 passed."),
    ([edit(), ran("npx jest", "Tests:       1 failed, 4 passed, 5 total", 1)], "Not all tests passed after the last change, 1 failed: jest"),
    ([edit(), ran("python -m unittest", "Ran 5 tests in 0.1s\n\nFAILED (failures=2, errors=1)", 1)], "Not all tests passed after the last change, 3 failed: unittest"),
    ([edit(), ran("make test | tail -1", "done")], "Tests ran after the last change, and KVDeck cannot see how they ended: make test"),
])
def test_what_ran_after_the_last_change(events: list, said: str) -> None:
    assert line(*events) == said


@needs_node
@pytest.mark.parametrize("events", [
    [ran("pytest", "3 passed in 0.10s")],  # nothing was changed
    [edit("chapters/01.md")], [edit(), ran("ls")],  # nothing says that there are tests
    [edit(), ran("which pytest", "/usr/bin/pytest")], [edit(), ran("cat > a.sh <<'EOF'\npytest x\nEOF")], [edit(), ran("pytest --version", "pytest 8")],
])
def test_nothing_is_said_where_nothing_is_known(events: list) -> None:
    assert line(*events) == ""


@needs_node
def test_a_run_that_was_stopped_while_the_tests_ran() -> None:
    """Whatever the code at the end was: the last command of a stopped run did not come to its end."""
    receipt = json.dumps({"coding_agent": True, "aborted": True, "tool_events": [edit(), ran("npm test", "", 130)]})
    got = node(f'import {{ testedLine }} from "./studio_v2/modules/what_was_tested.js"; console.log(JSON.stringify(testedLine({receipt})));')
    assert got == "The tests after the last change were stopped before their end: npm test"


@needs_node
def test_the_chat_has_no_such_line() -> None:
    assert line(edit(), ran("pytest", "3 passed in 0.10s"), agent=False) == ""
