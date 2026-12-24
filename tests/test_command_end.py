"""The terminal agent sees the end of what a command printed: there a test run has its errors."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from kvlink.os_core.agent_loop import AgentLoop, _bash_for_model, _clip_head_tail
from kvlink.os_core.runtime import KVOSRuntime

from test_os_core import _MockKVAdapter

FAILING = "seq -f '    assert %g == 0  # \"quoted\"' 3000; echo 'FAILED test_it.py::test_last'; echo '29 failed, 1 passed'; "


def seen(tmp_path: Path, command: str) -> dict:
    """What the model is sent after it ran `command`, by the real loop."""
    call = "<tool_call>" + json.dumps({"name": "bash", "arguments": {"command": command}}) + "</tool_call>"
    server = _MockKVAdapter(canned_replies=[call, "done"])
    (tmp_path / "ws").mkdir()
    runtime = KVOSRuntime(tmp_path / "ws", server)
    try:
        list(AgentLoop(runtime).run("go"))
    finally:
        runtime.close()
    text = server.stream_calls[-1]["messages"][-1]["content"].split("[TOOL_RESULT tool=bash]\n")[1]
    result, end = json.JSONDecoder().raw_decode(text)
    assert end <= 4800
    return result


@pytest.mark.parametrize("more", [
    "", "seq -f 'warning %g' 3000 >&2; echo LAST-ERROR >&2; ", "for i in $(seq 200); do echo x > a_rather_long_file_name_$i.txt; done; ",
])
def test_the_end_of_a_long_test_run_is_there(tmp_path: Path, more: str) -> None:
    got = seen(tmp_path, FAILING + more + "exit 1")
    assert got["exit_code"] == 1 and got["stdout"].endswith("FAILED test_it.py::test_last\n29 failed, 1 passed\n")
    assert got["stdout"].startswith("    assert 1 == 0")
    assert "LAST-ERROR" not in more or got["stderr"].endswith("LAST-ERROR\n")
    if "file_name" in more:
        assert got["created_files"][-1] == "and 192 more"


def test_a_short_result_is_as_it_was() -> None:
    result = {"ok": True, "command": "ls", "stdout": "a\n" * 900, "stderr": "", "created_files": ["f"] * 60}
    assert _bash_for_model(result) == json.dumps(result) == _clip_head_tail(json.dumps(result))


def test_any_mixture_keeps_both_ends_and_the_size() -> None:
    dice = random.Random(1)
    for _ in range(300):
        signs = dice.choice(["a\n", "\n", '"\\', "\u00e9\n x", "\x01b"])
        text = lambda end: "".join(dice.choice(signs) for _ in range(dice.choice([0, 5, 3000, 9000]))) + end
        result = {"ok": False, "command": text("c"), "exit_code": 1, "stdout": text("END-OUT"), "stderr": text("END-ERR"),
                  "refreshed_files": ["x" * 60] * dice.choice([0, 4, 300]), "created_files": ["y" * 30] * dice.choice([0, 300])}
        got = _bash_for_model(result)
        assert len(got) <= 4800 and json.loads(got)["stdout"].endswith("END-OUT") and json.loads(got)["stderr"].endswith("END-ERR")
