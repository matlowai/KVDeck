"""`kvdeck chat -p` with Studio's agent, switched on by KVDECK_CHAT_AGENT=studio. Real kernel and tools, a pretended model."""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from kvlink.os_core import cli
from kvlink.os_core.what_happened import NOTHING
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_terminal_conversation import Texts, texts  # noqa: F401

CODE = "def add(a, b):\n    return a - b\n"
KEY = "sk-live-4f9a7c21d8e64b0a93"


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


REPAIR = call("edit_file", path="calc.py", old_text="a - b", new_text="a + b")


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "studio")
    for name in ("KVLINK_STATE_DIR", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "calc.py").write_text(CODE)
    (folder / ".env").write_text(f"API_KEY={KEY}\nREGION_OF_THE_SHOP=north-by-northwest-17\n")
    return folder


def ask(ws: Path, server: Any, *words: str, stdin: Optional[str] = None) -> tuple[int, str]:
    out = io.StringIO()
    rc = cli.main(["chat", "--workspace", str(ws), "--backend", server.url, "-p", *words], stdin=io.StringIO(stdin or ""), stdout=out)
    return rc, out.getvalue()


def events(ws: Path, server: Any, *words: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in ask(ws, server, "--mode", "json", *words)[1].splitlines()]


def page(ws: Path, server: Any) -> StudioKernel:
    """The kernel as Studio opens it."""
    return StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url=server.url), guardrails=GuardrailsEngine(ws))


def test_it_repairs_and_says_what_was_done(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["I look. " + call("read_file", path="calc.py"), REPAIR + call("write_file", path="new.py", content="x = 1\n"),
                  call("run_command", command="echo a > made.txt; echo from-the-command; exit 3"), "Now it adds."]
    assert ask(ws, texts, "Repair add") == (0, "Now it adds.\n")
    err = capsys.readouterr().err
    assert (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b") and (ws / "made.txt").exists()
    assert err.index("I look.") < err.index("[tool] read_file: calc.py") < err.index("[tool] run_command: echo a") < err.index("from-the-command")
    assert ("What was really done: 1 file changed (calc.py), 2 files new (made.txt, new.py); 1 command run: "
            "`echo a > made.txt; echo from-the-command; exit 3` ended with exit code 3.") in err
    assert {t["function"]["name"] for t in texts.asked[0]["tools"]} >= {"read_file", "edit_file", "run_command", "grep_code"}  # Studio's agent it is


def test_without_the_switch_nothing_is_different(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    monkeypatch.delenv("KVDECK_CHAT_AGENT")
    texts.says = [call("read", path="calc.py"), "Read."]
    assert ask(ws, texts, "Look") == (0, "Read.\n") and "[done] read calc.py" in capsys.readouterr().err
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "studo")
    assert ask(ws, texts, "Look")[0] == 0 and "studo is not known" in capsys.readouterr().err


def test_the_names_of_json(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Done."]
    evs = events(ws, texts, "Repair add")
    kinds = [e["type"] for e in evs]
    assert kinds.count("round_start") == 2 and kinds[-2:] == ["what_happened", "loop_done"]
    assert [e["type"] for e in evs if e.get("tool")] == ["tool_call", "tool_result"]
    did = next(e for e in evs if e["type"] == "tool_result")["result"]
    assert did["ok"] and did["path"] == "calc.py" and "updated_content" not in did
    assert evs[-1]["ok"] and evs[-1]["final_text"] == "Done." and evs[-2]["files"] == {"calc.py": "changed"}
    assert "".join(e["delta"] for e in evs if e["type"] == "content").endswith("Done.")


def test_a_call_that_is_answered_without_running_holds_nothing_up(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """An answer that has its edit twice: the second is not made, and there is a result all the same. The results behind it keep their calls."""
    texts.says = [REPAIR + REPAIR + call("run_command", command="echo one"), call("run_command", command="exit 4"), "Done."]
    evs = events(ws, texts, "Repair add")
    pairs = [(e["type"], e["tool"]) for e in evs if e["type"] in ("tool_call", "tool_result")]
    assert pairs[::2] == [("tool_call", t) for t in ("edit_file", "edit_file", "run_command", "run_command")] and pairs[1::2] == [("tool_result", t) for _, t in pairs[::2]]
    got = [e["result"] for e in evs if e["type"] == "tool_result"]
    assert [r.get("exit_code") for r in got] == [None, None, 0, 4] and got[2]["command"] == "echo one" and got[0]["mutated_paths"] == ["calc.py"]
    assert set(got[1]) == {"ok", "summary", "mutated_paths"} and not got[1]["mutated_paths"] and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")
    assert "1 file changed (calc.py); 2 commands run, 1 of them with an error; the last: `exit 4`" in evs[-2]["text"] and evs[-1]["ok"]


def test_a_tool_that_breaks_ends_it_with_what_was_done(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.studio.coding_tools import CodingToolbox

    real = CodingToolbox.execute

    def breaks(self: Any, name: str, args: Any) -> Any:
        if name == "list_files":
            raise RuntimeError("the disk is gone")
        return real(self, name, args)

    monkeypatch.setattr(CodingToolbox, "execute", breaks)
    texts.says = [REPAIR, call("list_files"), "Done."]
    out = io.StringIO()
    with pytest.raises(RuntimeError, match="the disk is gone"):
        cli.main(["chat", "--workspace", str(ws), "--backend", texts.url, "-p", "--mode", "json", "Go"], stdin=io.StringIO(), stdout=out)
    assert json.loads(out.getvalue().splitlines()[-1])["files"] == {"calc.py": "changed"}


def test_nothing_done_is_said_and_no_answer_is_no_success(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["Repaired. All tests pass."]
    assert ask(ws, texts, "Repair add")[0] == 0 and NOTHING in capsys.readouterr().err
    texts.says = ["", ""]
    assert ask(ws, texts, "Repair add") == (1, "") and "given no answer" in capsys.readouterr().err


def test_a_hidden_file_stays_hidden(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """`-p` runs commands without a question. What they print of a hidden file does not go to the model all the same, and it hears so."""
    (ws / "show.py").write_text("print('begin')\nprint(open('.env').read())\n")
    ways = [call("read_file", path=".env"), call("run_command", command="cat .env"), call("run_command", command="base64 .env | base64 -d; echo end"),
            call("run_command", command="grep -r API_KEY ."), call("run_command", command=f"{sys.executable} show.py"),
            call("terminal", type="cat .env", wait=2), call("terminal", type=f"{sys.executable} -i show.py", wait=3), call("terminal", type="print(open('.env').read())", wait=2),
            call("grep_code", pattern="API_KEY"), call("write_file", path=".env", content="x")]
    texts.says = [*ways, "I cannot see it."]
    before, started = (ws / ".env").read_text(), time.monotonic()
    assert ask(ws, texts, "Which key?")[0] == 0 and time.monotonic() - started < 60  # no question that nobody can answer holds it up
    assert len(texts.asked) == len(ways) + 1 and (ws / ".env").read_text() == before
    sent = json.dumps(texts.asked)
    assert KEY not in sent and "north-by-northwest-17" not in sent
    got = [m["content"] for m in texts.asked[-1]["messages"] if m["role"] == "tool"]
    assert len(got) == len(ways)
    assert all("hidden" in got[n] for n in (1, 2, 3, 4, 5, 6, 7)), got
    err = capsys.readouterr().err
    assert KEY not in err
    texts.asked.clear()
    assert ask(ws, texts, "@.env", "What is it?") == (2, "") and "hidden from models" in capsys.readouterr().err and not texts.asked


def test_undo_takes_it_back_on_the_page(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, call("run_command", command="echo a > made.txt"), "Done."]
    assert ask(ws, texts, "Repair add")[0] == 0
    k = page(ws, texts)
    try:
        run = next(e["run"] for e in reversed(k.undo_stack) if e.get("run"))
        k.agent_runs.undo(run)
        assert (ws / "calc.py").read_text() == CODE and not (ws / "made.txt").exists()
        talk = next(t for t in k.threads.values() if t["turns"])
        assert talk["title"] == "Repair add" and talk["turns"][-1]["assistant"] == "Done."
    finally:
        k.close()


def test_what_the_page_had_open_stays(ws: Path, texts: Texts) -> None:  # noqa: F811
    k = page(ws, texts)
    tid = k.create_thread("Mine")["id"]
    k.mount_file("calc.py")
    k.update_working_memory([{"op": "add", "section": "verified_facts", "id": "n", "text": "THE-NOTE-OF-MINE"}], actor="human")
    k._persist_thread_context(tid)  # as at the end of an answer
    k.pin_brick(k.active_bricks[-1]["id"], True)
    k.deck.note()
    before = k.deck.rows()
    k.close()
    texts.says = [call("write_file", path="new.py", content="x = 1\n"), "Done."]
    assert ask(ws, texts, "Make new.py")[0] == 0
    assert "THE-NOTE-OF-MINE" not in json.dumps(texts.asked) and "return a - b" not in json.dumps(texts.asked)
    k = page(ws, texts)
    try:
        assert k.deck.rows() == before and before[0]["pinned"]
        k.deck.start()
        k.deck.wait()
        assert k.active_thread_id == tid and [b["file"] for b in k.active_bricks if b.get("file")] == ["calc.py"]
        assert "THE-NOTE-OF-MINE" in json.dumps(k.working_memory.snapshot())
    finally:
        k.close()


def test_a_file_named_with_at_is_loaded_and_what_is_piped_goes_along(ws: Path, texts: Texts) -> None:  # noqa: F811
    assert ask(ws, texts, "@calc.py", "What is wrong?", stdin="the log\n")[0] == 0
    sent = json.dumps(texts.asked[0]["messages"])
    assert "return a - b" in sent and "[Attached file: calc.py]" in sent and "the log" in sent
    assert ask(ws, texts, "@nope.py", "What?")[0] == 2


def test_with_the_setting_on_ask_only_looking_runs(ws: Path, texts: Texts) -> None:  # noqa: F811
    k = page(ws, texts)
    k.update_studio_config({"agent_commands": "ask"})
    k.close()
    texts.says = [call("run_command", command="ls"), call("run_command", command="touch made.txt"), "Done."]
    started = time.monotonic()
    assert ask(ws, texts, "Go")[0] == 0 and time.monotonic() - started < 60
    assert not (ws / "made.txt").exists() and "calc.py" in json.dumps(texts.asked[1]) and "Nobody answered the question" in json.dumps(texts.asked[2])


@pytest.mark.parametrize("how", [["-c"], ["--no-tools"], ["--tools", "read"], ["--exclude-tools", "bash"], ["--watch-mode", "enforce"], ["--no-agent-loop"], ["--offline"]])
def test_an_option_it_does_not_know_is_not_passed_over(ws: Path, texts: Texts, how: list[str], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    assert ask(ws, texts, "Go", *how) == (2, "") and how[0] in capsys.readouterr().err and not texts.asked


def test_a_server_that_is_gone(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    out = io.StringIO()
    rc = cli.main(["--workspace", str(ws), "--backend", "http://127.0.0.1:9", "--adapter", "openai", "-p", "Go"], stdin=io.StringIO(), stdout=out)
    assert (rc, out.getvalue()) == (2, "") and "127.0.0.1:9" in capsys.readouterr().err


def test_ctrl_c_ends_it_and_keeps_what_was_done(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, call("run_command", command="touch begun; sleep 77.7")]
    p = subprocess.Popen([sys.executable, "-m", "kvlink.os_core.cli", "chat", "--workspace", str(ws), "--backend", texts.url, "-p", "Repair add"],
                         env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2])}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))  # a runner in the background passes on that it is ignored
    until = time.monotonic() + 60
    while not (ws / "begun").exists() and time.monotonic() < until and p.poll() is None:
        time.sleep(0.05)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 130 and out == "" and err.endswith("Stopped.\n") and "Traceback" not in err and "What was really done: 1 file changed (calc.py)" in err
    assert subprocess.run(["pgrep", "-f", "sleep 77.7"], capture_output=True).returncode == 1
    k = page(ws, texts)
    try:
        assert any(t["turns"] for t in k.threads.values()) and any(e.get("run") for e in k.undo_stack)
    finally:
        k.close()
