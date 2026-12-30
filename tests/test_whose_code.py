"""The exit code that the agent, KVDeck and the person get is that of the program that matters, and not of the `tail` behind it. Nothing about the
command changes for that. Real bash, no model, no network."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from kvlink import whose_code
from kvlink.os_core.agent_loop import _bash_for_model
from kvlink.os_core.tools import WorkspaceKVTools
from kvlink.os_core.tui import format_ansi_diff_preview
from kvlink.os_core.what_happened import WhatHappened
from kvlink.studio import round_notes
from kvlink.studio.adapters import _tool_failed
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.second_try import RunLog

from test_cuts import no_graphics_card, studio  # noqa: F401
from test_what_was_tested import edit, line, needs_node

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture()
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`pytest 1` prints a line and ends with 1."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/pytest").write_text("#!/bin/sh\necho ran $1; exit ${1:-0}\n")
    (tmp_path / "bin/pytest").chmod(0o755)
    (tmp_path / "f").write_text("a\nb\n")
    (tmp_path / "tmp").mkdir()
    (tmp_path / ".bash_profile").write_text(f'PATH="{tmp_path}/bin:$PATH"\n')
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    return tmp_path


def go(folder: Path, line_: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", line_], cwd=folder, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def codes(folder: Path, command: str) -> whose_code.Codes:
    watch = whose_code.Watch(command)
    done = go(folder, watch.line)
    return watch.over(done.returncode, done.stdout)


@pytest.mark.parametrize("command, shown, tests", [
    ("pytest 1 2>&1 | tail -2", "exit=1 (pytest)", False),
    ("pytest 0 | tail -2", "exit=0", True),
    ("cd . && pytest 1 |& tail -1 && echo after", "exit=1 (pytest)", False),
    ("A=1 timeout 60 pytest 3 | tee log | tail -5; exit 0", "exit=3 (pytest)", False),
    ("pytest 0 | tail; pytest 4 | tail -1; git --version", "exit=4 (pytest 4)", False),
    ("pytest 1 | tail; pytest 0 | tail", "exit=1 (pytest 1)", False),
    ("pytest 1; echo hi", "exit=1 (pytest)", False),
    ("pytest 1 || true", "exit=1 (pytest)", False),
    ("for i in 0 1 0; do pytest $i | tail -1; done", "exit=1 (pytest $i, in one of its runs)", False),
    ("pytest 1 | while read x; do echo $x; done", "exit=1 (pytest)", False),
    ("set -o pipefail; pytest 1 | tail -1", "exit=1 (pytest)", False),
    # found nothing, or a difference: no failure
    ("pytest 0 | grep nothing", "exit=1 (grep: no match)", True),
    ("pytest 1 | grep nothing", "exit=1 (pytest)", False),
    ("grep nothing f", "exit=1 (grep: no match)", None),
    ("grep nothing f | head", "exit=0", None),
    ("diff f /dev/null | head", "exit=0", None),
    # who is cut off by `head` has not failed, and tests that may have been are neither good nor bad
    ("yes | head -1", "exit=0", None),
    ("pytest 1 | head -1", "exit=0 (pytest gave 1, perhaps only because head stopped reading)", None),
    ("pytest 1 | head -5", "exit=1 (pytest)", False),
    ("(echo FAILED a; cat f) | cat; pytest 1 | head -1", "exit=1 (pytest)", False),
    ("ls nothing_here 2>/dev/null | head -2; echo x", "exit=0", None),
    ("nosuch_program 2>/dev/null | head -2; echo x", "exit=127 (nosuch_program)", None),
    # nobody outside can see into these: nothing is claimed
    ("(cd .; pytest 1 | tail -1)", "exit=0", None),
    ("sh -c 'pytest 1 | tail -1'", "exit=0", None),
    ("(cd .; pytest 1) | tail -1", "exit=1 (a part of the pipe before the last)", None),
    ("(cd .; pytest 1 | tail -1); pytest 0 | tail -1", "exit=0", None),
    # only a word
    ("cat <<'EOF' | tail -1\npytest 1 | tail\nEOF", "exit=0", None),
    ("echo 'pytest 1 | tail'; true", "exit=0", None),
    ("nosuch 2>/dev/null | cat; echo e", "exit=127 (nosuch)", None),
    ("timeout 1 sleep 5 | cat", "exit=124 (sleep: ended by the `timeout` in the command after 1 s)", None),
    ("sh -c 'kill -SEGV $$' | cat", "exit=139 (sh: crashed, Segmentation fault)", None),
    # whoever stops reading can stand further behind
    ("python3 -c \"for i in range(99999): print('foo', i)\" | grep foo | head -5", "exit=0", None),
    ("python3 -c \"for i in range(99999): print('foo', i)\" | tee log | head -5", "exit=0", None),
    ("python3 -c \"import sys; print('foo'); sys.exit(3)\" | grep foo | head -5", "exit=3 (python3 -c)", None),
    # in the background nobody knows how it ends, and the code there is that of the command before
    ("cd /nosuch 2>/dev/null; pytest 0 > log 2>&1 &\necho started", "exit=0", None),
    ("pytest 1 > log 2>&1 & pytest 0 > log2 2>&1 & wait", "exit=0", None),
    # while a pipe is begun, the shell still has the code of what was before it
    (f"grep nothing f; pytest 0 {'tests/test_long_name.py ' * 20} | tail -1", "exit=0", True),
    ("grep nothing f; pytest 0 | tail -1; pytest 0 -q", "exit=0", True),
    ("grep nothing f; pytest 0 -q | tail -1; echo pytest 0 -q", "exit=0", True),
    # the last question of a loop, or of `xargs`
    ("for x in f g; do [ -f $x ] && echo $x; done | cat", "exit=0", None),
    ("(cd . && grep nothing f) | head", "exit=0", None),
    ("ls f | xargs grep nothing | head", "exit=0", None),
    ("command -v nosuch | cat", "exit=0", None),
    ("set -o pipefail; grep nothing f | cat", "exit=1 (grep: no match)", None),
    ("pytest 0 2>&1 | tail -3; echo on", "exit=0", True),
])
def test_the_code_of_the_program_that_matters(folder: Path, command: str, shown: str, tests: object) -> None:
    got = codes(folder, command)
    assert (got.shown, got.tests) == (shown, tests)


@pytest.mark.parametrize("command", [
    "pytest 1 | tail -1 && echo goes on", "set -e; pytest 1 | tail -1; echo on; false; echo never", 'pytest 1 | cat; echo "${PIPESTATUS[@]} $?"',
    "mkdir -p x/y; echo $_ | cat", "echo a b; echo $_; true | cat", "set -u; true | cat; echo ok", "set -a; X=1; set +a; env | grep -c _kvdeck | cat",
    "IFS=; true | cat; echo hi", "echo a | | cat", 'echo hi | cat; [[ abc =~ b(c) ]]; echo "${BASH_REMATCH[1]}"', "ps -ww -o args= $$ | cat", "nosuch | cat; echo $LINENO",
    "trap 'echo bye' EXIT; echo a | cat", "set -x; echo a | cat", "shopt -s extdebug; echo a | cat; echo b", "set -u; echo $NOPE | cat; echo x", "echo ${NOPE?gone} | cat; echo x", "echo a | cat; exec nosuch", "exec 3>&1; echo z | cat >&3", "echo q | cat; exec pytest 3",
    "sleep 0.1 | cat & wait $!; echo $?", "pytest 1 | tail -1; exit 7", 'bash -c "false | true; echo \\${PIPESTATUS[0]}" | cat',
])
def test_the_command_does_what_it_did(folder: Path, command: str) -> None:
    was, watch = go(folder, command), whose_code.Watch(command)
    now = go(folder, watch.line)
    watch.over(now.returncode)
    lines = lambda text: sorted(text.splitlines())  # noqa: E731  # two programs of a pipe write in any order: `set -x; echo a | cat`
    assert (watch.clean(now.stdout), lines(watch.clean(now.stderr)), now.returncode) == (was.stdout, lines(was.stderr), was.returncode)
    assert not list((folder / "tmp").iterdir()), "nothing stays behind"


def test_a_line_that_looks_for_a_test_program_does_not_find_itself(folder: Path) -> None:
    line_ = whose_code.Watch("ps -ww -o args= -p $$ | grep -cE '[j]est|[m]ocha|[t]ox|[r]spec|[p]hpunit'").line
    assert go(folder, line_).stdout == "0\n", "`pkill -f '[j]est'` ended its own shell"


@pytest.mark.parametrize("width", [23, 40, 80, 500, 1000, 5000])
def test_a_list_of_programs_that_is_cut_off_shows_nothing_of_kvdeck(folder: Path, width: int) -> None:
    watch = whose_code.Watch(f"COLUMNS={width} ps -o args= $$ | cat")
    shown = watch.clean(go(folder, watch.line).stdout)
    assert "_kvdeck" not in shown and shown.startswith("bash -lc ") and watch.command.startswith(shown.strip()[9:].rstrip("…"))


def test_the_source_of_this_module_is_shown_as_it_is() -> None:
    text = Path(whose_code.__file__).read_text(encoding="utf-8")
    assert whose_code.as_given(text) == text


def test_a_folder_with_a_space(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (folder / "a b").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder / "a b"))
    done = go(folder, (watch := whose_code.Watch("pytest 1 | tail -1")).line)
    assert done.stderr == "" and watch.over(done.returncode, done.stdout).shown == "exit=1 (pytest)"


def test_what_the_person_runs_at_the_end_still_runs(folder: Path) -> None:
    with (folder / ".bash_profile").open("a") as f:
        f.write("trap 'echo agent ended' EXIT\n")  # `ssh-agent -k`
    assert go(folder, whose_code.Watch("echo a | cat").line).stdout == "a\nagent ended\n"


def test_a_line_that_is_too_long_with_the_rest_runs_without_it(folder: Path) -> None:
    assert go(folder, whose_code.Watch("echo a | cat # ".ljust(131_000, "x")).line).stdout == "a\n"


def test_nobody_is_shown_what_kvdeck_puts_in_front() -> None:
    command = "(sleep 9; echo x) & ls | cat"
    watch = whose_code.Watch(command)
    assert watch.line != command and whose_code.as_given(f"bash -lc {watch.line}") == f"bash -lc {command}"
    watch.forget()


def test_without_room_for_the_note_it_is_as_before(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(folder / "gone"))
    watch = whose_code.Watch("pytest 1 | tail -1")
    assert watch.line == "pytest 1 | tail -1" and watch.over(0).shown == "exit=0" and watch.over(0).tests is None
    watch = whose_code.Watch("ls | tail -1")
    assert whose_code.read("pytest 1 | tail", 0, "").tests is None


def test_ended_for_memory(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = "sh -c 'kill -9 $$' | tail -1"
    assert codes(folder, command).shown == "exit=137 (sh: killed, signal 9)"
    counts = iter([4, 5])
    monkeypatch.setattr(whose_code, "out_of_memory", lambda: next(counts))
    assert codes(folder, command).shown == "exit=137 (sh: ended by the system, the memory was full)"


@pytest.mark.parametrize("command, seconds", [
    ("timeout 580 pytest | tail", 580), ("cd a && A=1 timeout -k 5 2m pytest; timeout 30 ls", 120), ("grep -r 'timeout 900 x' .", 0), ("echo timeout 9 ", 0), ("pytest --timeout 60 x", 0),
    ("timeout -s KILL 300 python -m pytest", 300),
])
def test_a_limit_in_the_command(command: str, seconds: int) -> None:
    assert whose_code.longest_limit(command) == seconds


# --- all that judges a command by it ---


@pytest.fixture()
def box(folder: Path):
    kernel = studio(folder / "ws", {"a.py": "x = 1\n"})
    yield CodingToolbox(kernel, auto_approve_commands=True)
    kernel.close()


def ran(box: CodingToolbox, command: str, **more: object) -> dict:
    return box.execute("run_command", {"command": command, **more})


def test_changed_and_not_tested(box: CodingToolbox) -> None:
    def marked(command: str) -> bool:
        box.mutated_paths_since_last_test = {"a.py"}
        ran(box, command)
        return bool(box.mutated_paths_since_last_test)

    assert marked("pytest 1 | tail -1") and marked("pytest 1; echo done") and marked("pytest 1 | head -1") and marked("(pytest 1 | tail -1)") and marked("pytest 0 | tail -1; pytest 1 | tail -1")
    assert not marked("pytest 0 | tail -1") and not marked("pytest 0") and not marked("pytest 0 | grep nothing")


def test_what_the_model_and_the_person_get(box: CodingToolbox) -> None:
    res = ran(box, "pytest 1 | tail -1")
    assert re.search(r"^exit=1 \(pytest\) elapsed=", res["for_model"], re.M) and "exit=1 (pytest)" in res["summary"] and not res["ok"]
    assert res["shell_exit_code"] == 0 and _tool_failed("run_command", res["raw_text"])
    note = box.kernel.terminals._outputs[-1]
    assert note["exit"] == 1 and note["exit_of"] == "pytest" and note["failed"]
    none = ran(box, "grep -r nothing a.py | cat; grep nothing a.py | grep nothing")
    assert none["ok"] and none["exit_code"] == 1 and not _tool_failed("run_command", none["raw_text"]) and not box.kernel.terminals._outputs[-1]["failed"]
    assert _tool_failed("run_command", "$ x\nexit=124 elapsed=1ms [TIMEOUT KILLED PROCESS GROUP]") and _tool_failed("run_command", ran(box, "grep a nosuchfile")["raw_text"])


def test_the_limit_is_told(box: CodingToolbox) -> None:
    spec = next(s for s in box.tool_specs() if s["name"] == "run_command")
    assert spec["parameters"]["properties"]["timeout"]["description"] == "Seconds until it is ended. 60 if left out."
    res = ran(box, "echo begun; sleep 30 | cat", timeout=1)
    assert "exit=124 elapsed=" in res["raw_text"] and "[Ended by KVDeck after 1 s, the time that you gave. If it needs longer, give a larger timeout, in seconds]" in res["raw_text"]


def test_a_limit_in_the_command_counts_if_no_other_was_given(box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr(box, "auto_approve_commands", False)
    monkeypatch.setattr(box.kernel.guardrails, "get_webmcp_tier", lambda name: "confirm")
    box.interactive_approvals = True
    monkeypatch.setattr(box, "_request_approval", lambda name, args, *a, **k: asked.append(args["timeout"]) or False)
    for more in ({}, {"timeout": 90}):
        ran(box, "timeout 580 pytest 0 | tail", **more)
    ran(box, "pytest 0")
    assert asked == [590, 90, 60]


def test_the_note_to_the_agent_and_the_second_try(box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = round_notes.OnlyCommands()
    for command, passed in [("pytest 1 | grep nothing", False), ("pytest 0 | grep nothing", True), ("pytest 1 | head -1", True), ("pytest 1 | tail -1", False)]:
        seen.ran(command, ran(box, command))
        assert seen._passed is passed, command
    box.log = RunLog(box)
    ran(box, "sh -c 'echo 3 passed in 0.1s; exit 1' | cat; echo pytest")
    monkeypatch.setattr("kvlink.studio.second_try.is_test", lambda command: True)
    for command, well in [("sh -c 'echo 3 passed in 0.1s; exit 1' | cat", False), ("sh -c 'echo 3 passed in 0.1s' | cat; grep nothing a.py | cat", True)]:
        ran(box, command)
        assert box.log.tests[-1].ended_well is well


@needs_node
@pytest.mark.parametrize("command, printed, code, tests, said", [
    ("pytest -q -q | tail -1", "....", 0, True, "Tests after the last change: pytest -q -q, without an error."),
    ("pytest -q -q | tail -1", "....", 1, False, "The tests after the last change ended with an error (exit code 1): pytest -q -q"),
    ("pytest -q | grep zzz", "", 1, True, "Tests after the last change: pytest -q, without an error."),
    ("pytest -q | head -3", "....", 0, None, "Tests ran after the last change, and KVDeck cannot see how they ended: pytest -q"),
])
def test_the_line_under_an_answer(command: str, printed: str, code: int, tests: object, said: str) -> None:
    event = {"tool": "run_command", "arguments": {"command": command}, "ok": not code, "mutated_paths": [], "raw_text": f"$ {command}\nexit={code} (pytest) elapsed=12.5ms\nSTDOUT:\n{printed}"}
    assert line(edit(), {**event, **({} if tests is None else {"tests_passed": tests})}) == said


def test_the_older_agent(folder: Path) -> None:
    (folder / "ws").mkdir(exist_ok=True)
    heard: list[str] = []
    kit = WorkspaceKVTools(folder / "ws", on_mount_file=lambda n, t: {}, on_patch_file=lambda n, t: {})
    res = kit.bash("pytest 1 | tail -1; echo on", on_output=heard.append)
    assert (res["exit_code"], res["exit_of"], res["ok"], res["stdout"], "".join(heard)) == (1, "pytest", False, "ran 1\non\n", "ran 1\non\n")
    assert json.loads(_bash_for_model(res))["exit_of"] == "pytest" and "tests_passed" not in _bash_for_model(res)
    assert "exit_of" not in _bash_for_model(kit.bash("echo 1")) and format_ansi_diff_preview("bash", {}, res, color=False) == "[error] bash: exit=1 (pytest)"
    done = WhatHappened()
    for command in ("pytest 1 | tail -1", "grep nothing /dev/null | cat; pytest 0 | tail -1", "pytest 0 | grep nothing"):
        done.takes({"type": "tool_result", "tool": "bash", "result": kit.bash(command)})
    assert done.line().endswith("3 commands run, 1 of them with an error; the last: `pytest 0 | grep nothing` ended with exit code 1 (grep: no match).")
    with pytest.raises(subprocess.TimeoutExpired):
        kit.bash("sleep 20 | cat", timeout=1)
    assert not [f for f in os.listdir(folder / "tmp") if f.startswith("kvdeck_ends")]
