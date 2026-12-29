"""One question to `kvdeck chat` (`-p`), answered by Studio's agent. Real kernel and tools, a pretended model."""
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
from kvlink.os_core.studio_agent import OWN, needs_the_older
from kvlink.os_core.what_happened import NOTHING
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.talk_place import TalkPlace

from test_terminal_conversation import Texts, texts  # noqa: F401

CODE = "def add(a, b):\n    return a - b\n"
KEY = "sk-live-4f9a7c21d8e64b0a93"


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


REPAIR = call("edit_file", path="calc.py", old_text="a - b", new_text="a + b")


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("KVDECK_CHAT_AGENT", "KVDECK_TALKS", "KVDECK_SIDECAR_URL", "KVLINK_STATE_DIR", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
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
    assert err.index("I look.") < err.index("[tool] read: calc.py") < err.index("[tool] bash: echo a") < err.index("from-the-command")
    assert ("What was really done: 1 file changed (calc.py), 2 files new (made.txt, new.py); 1 command run: "
            "`echo a > made.txt; echo from-the-command; exit 3` ended with exit code 3.") in err
    assert {t["function"]["name"] for t in texts.asked[0]["tools"]} >= {"read_file", "edit_file", "run_command", "grep_code"}  # Studio's agent it is


def test_the_older_agent_can_be_had(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    texts.says = [call("read", path="calc.py"), "Read."]
    assert ask(ws, texts, "Look") == (0, "Read.\n") and "[done] read calc.py" in capsys.readouterr().err
    assert {t["function"]["name"] for t in texts.asked[0].get("tools") or ()} & {"read", "bash"} and "read_file" not in json.dumps(texts.asked)
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "studo")
    assert ask(ws, texts, "Look")[0] == 0 and "studo is not known" in capsys.readouterr().err and "read_file" in json.dumps(texts.asked[-1])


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
    assert pairs[::2] == [("tool_call", t) for t in ("edit", "edit", "bash", "bash")] and pairs[1::2] == [("tool_result", t) for _, t in pairs[::2]]
    got = [e["result"] for e in evs if e["type"] == "tool_result"]
    assert [r.get("exit_code") for r in got] == [None, None, 0, 4] and got[2]["command"] == "echo one" and got[0]["mutated_paths"] == ["calc.py"]
    assert set(got[1]) == {"ok", "summary", "mutated_paths", "tool"} and not got[1]["mutated_paths"] and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")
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
    assert ask(ws, texts, "@.env", "What is it?") == (2, "") and "is not loaded: KVDeck's own rule" in capsys.readouterr().err and not texts.asked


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


# --- options that limit or steer it ---

EVERYTHING = [call("write_file", path="new.py", content="x"), REPAIR, call("run_command", command="touch made.txt"), call("terminal", type="touch typed.txt", wait=1),
              call("edit_file", path="other.py", old_text="", new_text="x"), call("write", path="old_name.py", content="x"), call("bash", command="touch old_name.txt"),
              call("mcp_call", server="a", tool="b"), call("kv.update_memory", ops=[{"op": "add", "section": "verified_facts", "text": "NOTED-BY-IT"}]), call("read_file", path="calc.py")]


def _files(ws: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in ws.iterdir() if p.is_file()}


@pytest.mark.parametrize("how, may", [
    (["--no-tools"], set()), (["--no-tools", "--tools", "bash"], set()), (["--tools", ""], set()), (["--tools", "read"], {"read_file", "list_files", "grep_code", "mem_search"}),
    (["--tools", "read_file"], {"read_file"}), (["--exclude-tools", "bash,write,edit"], OWN - {"run_command", "terminal", "write_file", "undo_last_answer", "edit_file"}),
    (["--tools", "read,bash", "--exclude-tools", "bash"], {"read_file", "list_files", "grep_code", "mem_search"}),
])
def test_what_is_switched_off_does_not_run(ws: Path, texts: Texts, how: list[str], may: set[str]) -> None:  # noqa: F811
    """Whatever the model calls: it holds where the tool would run, not only in the list that the model gets."""
    before = _files(ws)
    texts.says = [*EVERYTHING, "Nothing can be done."]
    ask(ws, texts, "Repair add", *how)
    assert _files(ws) == before and "NOTED-BY-IT" not in json.dumps([r["messages"][0] for r in texts.asked[1:]])
    assert all({t["function"]["name"] for t in r.get("tools") or ()} == may for r in texts.asked)
    system = json.dumps(texts.asked[0]["messages"])
    assert "spawn_subagent" not in system and ("return a - b" in json.dumps(texts.asked[1:])) == ("read_file" in may)
    assert ("allows only these tools" in system) == bool(may)
    if not may:
        assert "switched off all tools" in system and "tool_call" not in system


@pytest.mark.parametrize("how, tool", [(["--tools", "bash"], call("run_command", command="touch made.txt")), (["--exclude-tools", "bash"], call("write_file", path="made.txt", content=""))])
def test_what_is_allowed_still_runs(ws: Path, texts: Texts, how: list[str], tool: str) -> None:  # noqa: F811
    texts.says = [tool, REPAIR, "Done."]
    assert ask(ws, texts, "Go", *how) == (0, "Done.\n") and (ws / "made.txt").exists() and ("a + b" in (ws / "calc.py").read_text()) == (how[0] == "--exclude-tools")


def test_a_kernel_run_with_only_some_tools_refuses_the_others(ws: Path, texts: Texts) -> None:  # noqa: F811
    from kvlink.studio.coding_tools import CodingToolbox

    k = page(ws, texts)
    try:
        assert OWN >= {s["name"] for s in CodingToolbox(k).tool_specs(include_kv_tools=True)} >= OWN - {"terminal"}
        texts.says = [call("write_file", path="new.py", content="x"), "Done."]
        evs = list(k.run_coding_agent_turn("Go", only_tools=(), auto_approve_writes=True, auto_approve_commands=True))
        assert not (ws / "new.py").exists() and evs[-1][0] == "done"
    finally:
        k.close()


def test_a_name_that_no_tool_has_is_said(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """Whoever types `bsh` believes that no command can run."""
    assert ask(ws, texts, "Go", "--exclude-tools", "bsh") == (2, "") and "no tool bsh" in capsys.readouterr().err and not texts.asked
    assert ask(ws, texts, "Go", "--exclude-tools", "bsh", "--watch-mode", "enforce") == (2, "") and "no tool bsh" in capsys.readouterr().err and not texts.asked, "also where the older agent answers"


@pytest.mark.parametrize("how", [
    ["--watch-mode", "enforce"], ["--no-agent-loop"], ["--soul", "minimal_control"], ["--vram-budget", "9000"], ["--expose-kv-tools"], ["--tools", "read,mcp_call"], ["--sidecar", "http://127.0.0.1:9"],
])
def test_what_only_the_older_agent_can_do_it_does(ws: Path, texts: Texts, how: list[str]) -> None:  # noqa: F811
    texts.says = ["Done."]
    assert ask(ws, texts, "Go", *how)[0] == 0 and texts.asked and "read_file" not in json.dumps(texts.asked)


def test_tools_of_the_person_stay_with_the_older_agent(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "mcp.json").write_text('{"mcpServers": {"a": {"command": "a"}}}')
    assert needs_the_older(cli.build_arg_parser().parse_args(["-p", "Go"]), None, TalkPlace(ws)) == ["mcp.json"]
    assert needs_the_older(cli.build_arg_parser().parse_args(["-p", "Go", "--no-tools"]), None, TalkPlace(ws)) == []


def test_the_older_window_says_that_the_last_talk_is_studios(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    assert ask(ws, texts, "Go")[0] == 0
    capsys.readouterr()
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    cli.main(["--workspace", str(ws), "--backend", texts.url, "-c"], stdin=io.StringIO("/quit\n"), stdout=io.StringIO())
    assert "held with Studio's coding agent" in (said := capsys.readouterr().err) and "goes on without: KVDECK_CHAT_AGENT=old" in said


def test_a_cloud_service_stays_with_the_older_agent(ws: Path) -> None:
    from kvlink.studio.adapters import AnthropicAdapter

    args = cli.build_arg_parser().parse_args(["-p", "Go"])
    assert needs_the_older(args, AnthropicAdapter(api_key="k"), TalkPlace(ws)) == ["a cloud service"]
    assert needs_the_older(args, OpenAIFallbackAdapter(base_url="https://api.openai.com"), TalkPlace(ws)) == ["a cloud service"]


def test_a_locked_file_that_the_person_names_goes_along(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """As before. Studio's agent leaves its text out, so the older one answers, with what was piped."""
    (ws / "diary.md").write_text("---\nprivate: true\n---\nDEAR-DIARY\n")
    texts.says = ["Read.", "First."]
    assert ask(ws, texts, "@diary.md", "What?", stdin="PIPED\n") == (0, "Read.\n") and "DEAR-DIARY" in json.dumps(texts.asked[0]) and "PIPED" in json.dumps(texts.asked[0])
    assert ask(ws, texts, "Go")[0] == 0 and ask(ws, texts, "-c", "@diary.md", "What?") == (2, "") and "Without -c it goes along" in capsys.readouterr().err
    assert "DEAR-DIARY" not in json.dumps(texts.asked[1:])


def test_offline_asks_nobody_outside(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: pytest.fail("asked"))
    for agent in ("", "old"):
        monkeypatch.setenv("KVDECK_CHAT_AGENT", agent)
        out = io.StringIO()
        assert cli.main(["--workspace", str(ws), "--model", "anthropic/claude-x", "--offline", "-p", "Go"], stdin=io.StringIO(), stdout=out) == 2
        assert "outside of this computer" in capsys.readouterr().err and not out.getvalue()
    monkeypatch.undo()


def test_what_the_project_says_to_agents_goes_along(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "AGENTS.md").write_text("Always write TABS-NOT-BLANKS.\n")
    (ws / "CLAUDE.md").write_text("SAID-IN-CLAUDE\n")
    (ws / ".kvdeckignore").write_text("CLAUDE.md\n")
    texts.says = ["Done.", "Done."]
    assert ask(ws, texts, "Go")[0] == 0 and "TABS-NOT-BLANKS" in json.dumps(texts.asked[0]["messages"])
    assert ask(ws, texts, "Go", "--no-context-files")[0] == 0 and "TABS-NOT-BLANKS" not in json.dumps(texts.asked[1]["messages"])


def test_a_cut_in_what_the_project_says_counts_from_the_next_step_on(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.studio.coding_tools import CodingToolbox

    (ws / "AGENTS.md").write_text("# House rules\nAlways write TABS-NOT-BLANKS.\nThe garden door is number 4711.\nBe kind.\n")
    real = CodingToolbox.execute

    def and_cut(self: Any, name: str, args: Any) -> Any:
        if not self.kernel._cuts.ids():
            whole = (ws / "AGENTS.md").read_text()
            at = whole.index("The garden")
            assert self.kernel.cut_from_editor("AGENTS.md", at, at + 32, whole[at:at + 32])["ok"]
        return real(self, name, args)

    monkeypatch.setattr(CodingToolbox, "execute", and_cut)
    texts.says = [call("list_files"), "Done."]
    assert ask(ws, texts, "Go")[0] == 0
    first, second = (json.dumps(a["messages"]) for a in texts.asked)
    assert "4711" in first and "4711" not in second and "TABS-NOT-BLANKS" in second and "Be kind." in second


def test_a_small_model_gets_a_question_that_fits(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """As in docs/ENGINES.md. What is said about the size does not go where a script reads the answer."""
    monkeypatch.setattr(texts, "room", 8192)
    texts.says = ["MARIGOLD"]
    assert ask(ws, texts, "@calc.py", "What is it?", "--no-tools") == (0, "MARIGOLD\n") and "return a - b" in json.dumps(texts.asked[0])
    assert texts.asked[0]["max_tokens"] < 8192 and "8,192" in capsys.readouterr().err


# --- -c ---


def test_it_goes_on_with_its_files_and_answers(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = ["It takes away.", "THE-SECOND-ANSWER", "Third."]
    assert ask(ws, texts, "@calc.py", "What does add do?")[0] == 0 and ask(ws, texts, "-c", "And now?") == (0, "THE-SECOND-ANSWER\n")
    sent = json.dumps(texts.asked[1]["messages"])
    assert "It takes away." in sent and "What does add do?" in sent and "return a - b" in sent
    assert ask(ws, texts, "A new one")[0] == 0 and "THE-SECOND-ANSWER" not in json.dumps(texts.asked[2])
    k = page(ws, texts)
    try:
        assert sorted(len(t["turns"]) for t in k.threads.values() if t["turns"]) == [1, 2]
    finally:
        k.close()


def test_c_takes_the_newest_talk_with_the_agent_that_held_it(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["FROM-THE-OLDER", "Second.", "FROM-STUDIO", "Fourth.", "Fifth.", "Sixth."]
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    assert ask(ws, texts, "One")[0] == 0
    monkeypatch.delenv("KVDECK_CHAT_AGENT")
    assert ask(ws, texts, "-c", "Two")[0] == 0
    assert "FROM-THE-OLDER" in json.dumps(texts.asked[1]) and "read_file" not in json.dumps(texts.asked[1])
    assert ask(ws, texts, "Three")[0] == 0 and ask(ws, texts, "-c", "Four")[0] == 0
    assert "FROM-STUDIO" in json.dumps(texts.asked[3]) and "FROM-THE-OLDER" not in json.dumps(texts.asked[3])
    capsys.readouterr()
    assert ask(ws, texts, "-c", "--no-agent-loop", "Five")[0] == 0  # the older agent cannot open that one, and says so
    assert "goes on without: --no-agent-loop" in capsys.readouterr().err and "FROM-THE-OLDER" in json.dumps(texts.asked[4])
    assert ask(ws, texts, "-c", "Six")[0] == 0 and "read_file" not in json.dumps(texts.asked[5]) and "kept with Studio's" not in capsys.readouterr().err


def test_c_without_an_earlier_talk_begins_one_and_says_so(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["Done."]
    assert ask(ws, texts, "-c", "Go") == (0, "Done.\n") and "There is no earlier conversation" in capsys.readouterr().err and "read_file" in json.dumps(texts.asked)


def test_without_a_session_nothing_is_kept_and_c_is_said_to_be_left_out(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["FIRST", REPAIR, "Second.", "Third."]
    assert ask(ws, texts, "One")[0] == 0 and ask(ws, texts, "--no-session", "Two")[0] == 0 and ask(ws, texts, "-c", "--no-session", "Three")[0] == 0
    assert "-c is left out" in capsys.readouterr().err and "FIRST" not in json.dumps(texts.asked[-1])
    k = page(ws, texts)
    try:
        assert [t["user"] for thr in k.threads.values() for t in thr["turns"]] == ["One"]
    finally:
        k.close()


@pytest.mark.parametrize("agent", ["old", ""])
def test_max_tokens(ws: Path, texts: Texts, agent: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", agent)
    for n in ("500", "70000", "262144"):
        assert ask(ws, texts, "Go", "--max-tokens", n)[0] == 0
    assert [r["max_tokens"] for r in texts.asked] == [65536, 70000, 262144]


def test_after_a_rename_the_talk_is_found(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """And a new folder of the old name does not get it, nor what came later."""
    texts.says = ["FROM-BEFORE", "Second.", "Third."]
    assert ask(ws, texts, "One")[0] == 0
    there = ws.rename(ws.parent / "renamed")
    assert ask(there, texts, "-c", "Two")[0] == 0 and "FROM-BEFORE" in json.dumps(texts.asked[1]) and "does not find it" not in capsys.readouterr().err
    ws.mkdir()
    (ws / "main.py").write_text("x = 1\n")
    assert ask(ws, texts, "-c", "Three")[0] == 0 and "FROM-BEFORE" not in json.dumps(texts.asked[2])


def test_beside_an_open_page_nothing_of_either_is_lost(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = ["First.", "From the terminal.", "From the page.", "Again from the terminal."]
    assert ask(ws, texts, "One")[0] == 0
    k = page(ws, texts)
    try:
        tid = next(t["id"] for t in k.threads.values() if t["turns"])
        mine = k.create_thread("Mine")["id"]
        assert ask(ws, texts, "-c", "Two")[0] == 0
        for _ in k.run_coding_agent_turn("Three, on the page", thread_id=tid):
            pass
        assert ask(ws, texts, "-c", "Four")[0] == 0
    finally:
        k.close()
    k = page(ws, texts)
    try:
        assert sorted(t["user"] for t in k.threads[tid]["turns"]) == ["Four", "One", "Three, on the page", "Two"] and mine in k.threads
    finally:
        k.close()


def test_programs_find_the_names_that_they_know(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """`--mode json` of both agents for the same work: what the older one had is there, under its name."""
    got = {}
    for agent in ("old", ""):
        monkeypatch.setenv("KVDECK_CHAT_AGENT", agent)
        (ws / "calc.py").write_text(CODE)
        (ws / "new.py").unlink(missing_ok=True)
        steps = [("read", dict(path="calc.py")), ("edit", dict(path="calc.py", old_text="a - b", new_text="a + b")), ("write", dict(path="new.py", content="x")), ("bash", dict(command="echo one"))]
        names = {"read": "read_file", "edit": "edit_file", "write": "write_file", "bash": "run_command"} if not agent else {}
        texts.says = [*(call(names.get(name, name), **a) for name, a in steps), "Done."]
        got[agent] = events(ws, texts, "Repair add")
    old, new = ([(e["type"], e.get("tool")) for e in got[a] if e["type"] not in ("ttft", "session_node", "context_relief")] for a in ("old", ""))
    assert old == new
    for a, b in zip(*([e for e in got[x] if e["type"] == "tool_result"] for x in ("old", ""))):
        lost = {key for key in a["result"] if key not in ("kv", "kv_patched", "mounted_to_kv", "edit_format", "snippet") and a["result"][key] != b["result"].get(key)}
        assert not lost, (a["tool"], [(a["result"][key], b["result"].get(key)) for key in lost])
        assert "return a - b" in b["result"].get("snippet", "return a - b")
    ends = [[e for e in got[x] if e["type"] == "done"] for x in ("old", "")]
    assert [e["completion_tokens"] for e in ends[0]] == [e["completion_tokens"] for e in ends[1]] and {"ttft_ms", "prompt_tokens", "finish_reason", "cutoff"} <= set(ends[1][0])
    first, last = got["old"][-1], got[""][-1]
    assert set(first) - set(last) == {"node_id"} and set(first["telemetry"]) >= set(last["telemetry"]) and {"mean_gen", "max_gen"} <= set(last["telemetry"])
    assert [(e["round"], e["tool"], e["arguments"], e["result"]["ok"]) for e in first["tool_events"]] == [(e["round"], e["tool"], e["arguments"], e["result"]["ok"]) for e in last["tool_events"]]


def test_a_server_that_is_gone(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    out = io.StringIO()
    rc = cli.main(["--workspace", str(ws), "--backend", "http://127.0.0.1:9", "--adapter", "openai", "-p", "Go"], stdin=io.StringIO(), stdout=out)
    assert (rc, out.getvalue()) == (2, "") and "127.0.0.1:9" in capsys.readouterr().err


def test_ctrl_c_ends_it_and_keeps_what_was_done(ws: Path, texts: Texts) -> None:  # noqa: F811
    waits = f"sleep 77.{os.getpid()}"  # its own, for `pgrep` sees those of the same test beside it
    texts.says = [REPAIR, call("run_command", command=f"touch begun; {waits}")]
    p = subprocess.Popen([sys.executable, "-m", "kvlink.os_core.cli", "chat", "--workspace", str(ws), "--backend", texts.url, "-p", "Repair add"],
                         env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2])}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))  # a runner in the background passes on that it is ignored
    until = time.monotonic() + 60
    while not (ws / "begun").exists() and time.monotonic() < until and p.poll() is None:
        time.sleep(0.05)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 130 and out == "" and err.endswith("Stopped.\n") and "Traceback" not in err and "What was really done: 1 file changed (calc.py)" in err
    assert subprocess.run(["pgrep", "-f", waits], capture_output=True).returncode == 1
    k = page(ws, texts)
    try:
        assert any(t["turns"] for t in k.threads.values()) and any(e.get("run") for e in k.undo_stack)
    finally:
        k.close()
