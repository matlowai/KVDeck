"""More limits that nobody had a reason for, or that cut without a word. Pretended models, no network, no GPU."""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.chimera.chimerad import _format_direct_audio_system_prompt
from kvlink.os_core.mcp_experts import MCPToolExpertRegistry
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_workspace_api import get_git_file_diff, get_git_summary
from kvlink.studio.graph import ContextLens
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.tool_registry import _parse_skill_frontmatter


class Model(OpenAIFallbackAdapter):
    def __init__(self, replies: list[str]) -> None:
        super().__init__(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576)
        self.replies, self.asked = list(replies), []

    def health(self) -> dict[str, Any]:
        return {"live": True, "ok": True, "model_id": "m"}

    def stream_completion(self, model_id: str = "", messages: Any = (), checkpoint_id: Any = None, tail_only: bool = False, **_: Any) -> Iterator[dict[str, Any]]:
        sent = self.build_completion_payload(model_id, list(messages), checkpoint_id=checkpoint_id, tail_only=tail_only)["messages"]
        self.asked.append("\n".join(str(m.get("content")) for m in sent))
        yield {"type": "content", "delta": self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture()
def studio(tmp_path: Path):
    ws, made = tmp_path / "ws", []
    ws.mkdir()

    def make(*replies: str) -> StudioKernel:
        made.append(StudioKernel(workspace_root=ws, adapter=Model(list(replies) or ["x"]), state_dir=tmp_path / f"state{len(made)}"))
        return made[-1]

    yield ws, make
    for k in made:
        k.time_machine.close()


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


@pytest.mark.parametrize("tool", ["read_file", "run_command"])
def test_a_question_is_not_turned_into_an_order_to_edit(studio, tool: str) -> None:
    ws, make = studio
    for i in range(9):
        (ws / f"m{i}.py").write_text(f"PART = {i}\n")
    k = make(*[call(tool, **({"path": f"m{i}.py"} if tool == "read_file" else {"command": f"echo {i}"})) for i in range(9)], "It has nine parts.")
    list(CodingAgentRunner(k, auto_approve_commands=True).run("Explain how this project works. Change nothing."))
    last = k.adapter.asked[-1]
    assert "in a row only" in last and "change nothing" in last
    for order in ("immediately apply", "Apply a concrete fix", "stop re-reading"):
        assert order not in last


def test_what_waits_in_memory_is_named_and_every_pinned_fact_is_there(studio) -> None:
    ws, make = studio
    k = make("Done.")
    for i in range(30):
        (ws / f"w{i:02}.md").write_text(f"text {i}\n" * 300)
        k.evict_brick(k.mount_file(f"w{i:02}.md")["brick"]["id"])
    for b in k.vault_bricks.values():
        b["residency"] = "RAM_WARM"
    k.update_working_memory([{"op": "add", "section": "verified_facts", "text": f"FACT{i:02}X"} for i in range(30)], actor="human")
    list(CodingAgentRunner(k).run("Say which files wait"))
    asked = k.adapter.asked[0]
    line = next(l for l in asked.splitlines() if l.startswith("RAM_WARM"))
    assert [i for i in range(30) if f"w{i:02}.md" not in line] == []
    assert [i for i in range(30) if f"FACT{i:02}X" not in asked] == []


HOW = "Sends a message. " + "Give the channel by its number, not by its name. " * 8 + "Never use it for private channels."


def test_the_description_of_a_connected_tool_arrives_whole(studio, monkeypatch: pytest.MonkeyPatch) -> None:
    _, make = studio
    k = make("Hello.")
    monkeypatch.setattr(k.tool_registry.mcp_client, "list_all_tools", lambda: [
        {"qualified_name": f"mcp.talk.send{i:02}", "raw_name": f"send{i:02}", "server_id": "talk", "description": HOW, "input_schema": {}} for i in range(40)])
    list(k.stream_chat("Hi"))
    assert HOW in k.adapter.asked[-1]
    assert HOW in json.dumps(k.tool_registry.describe_tools(["mcp.talk.send00"], mount_t3=False))
    found = k.tool_registry.search_tools("private channels")
    assert found["total"] == 40 and "28 more tools match" in found["raw_text"]
    assert len(k.tool_registry.search_tools("private channels", limit=40)["hits"]) == 40


def test_the_description_of_a_skill_arrives_whole(studio) -> None:
    ws, make = studio
    when = "Makes the monthly bill. " + "It knows the rates of each customer. " * 7 + "Use it when somebody says invoice."
    (ws / "skills" / "bill").mkdir(parents=True)
    (ws / "skills" / "bill" / "SKILL.md").write_text(f"---\nname: bill\ndescription: {when}\n---\nText\n")
    assert "Use it when somebody says invoice." in make().tool_registry.build_compact_directory()["directory_text"]


@pytest.mark.parametrize("head", ["description: >\n  Makes the bill.\n  Use it for invoices.\nlicense: MIT", "description: |-\n  Makes the bill.\n  Use it for invoices.",
                                  "description: Makes the bill.\n  Use it for invoices.\nlicense: MIT"])
def test_a_skill_description_over_several_lines(head: str) -> None:
    assert _parse_skill_frontmatter(f"---\nname: bill\n{head}\n---\nText\n", "x") == ("bill", "Makes the bill. Use it for invoices.")
    assert _parse_skill_frontmatter("---\ndescription: 'One line'\nname: a\n---\n", "x") == ("a", "One line")


def test_a_question_to_the_person_stays_open_and_no_answer_is_not_a_no(studio) -> None:
    ws, make = studio
    (ws / "a.md").write_text("text\n")
    k = make()
    got: list[Any] = []
    t = threading.Thread(target=lambda: got.append(k.dispatch_tool_call("kv.apply_ids", {"action": "pin", "ids": ["a.md"]}, approval_timeout_s=0.2)))
    k.guardrails.get_webmcp_tier = lambda _name: "confirm"  # type: ignore[method-assign]
    t.start()
    t.join(10)
    assert got[0]["status"] == "timed_out" and "not a no" in got[0]["error"]
    asked = list(k.pending_approvals.values())[-1]
    late = k.resolve_approval(asked["id"], True, {"Authorization": f"Bearer {k.guardrails.human_token}", "X-KVLink-Human-Token": k.guardrails.human_token},
                              call_id=asked["call_id"], args_sha256=asked["args_sha256"]) if hasattr(k.guardrails, "human_token") else {"ok": False}
    assert not late["ok"]
    for ask in (StudioKernel.dispatch_tool_call, StudioKernel.request_tool_approval_blocking):
        waits = [v for n, v in (ask.__kwdefaults__ or {}).items() if n == "timeout_s"] or [ask.__defaults__[2]]
        assert waits == [900.0]


def test_a_part_of_a_file_says_that_the_file_goes_on(studio) -> None:
    ws, make = studio
    (ws / "long.txt").write_text("word " * 20_000)
    k = make()
    assert "start_char=32000" in k._execute_core_tool("kv.mount_subdoc", {"path": "long.txt", "start_char": 0})["result"]["more"]
    assert "more" not in k.mount_subdoc("long.txt", start_char=0, end_char=100)
    assert "more" not in k.mount_subdoc("long.txt", start_char=90_000)


def test_a_project_names_the_neighbours_it_did_not_load(studio) -> None:
    ws, make = studio
    k = make()
    (ws / "a.py").write_text("import big\n")
    (ws / "big.py").write_text("x = 1\n" * 40_000)
    a, big = (k.graph.ensure_file_entity(n)["id"] for n in ("a.py", "big.py"))
    k.graph.add_edge(a, big, "imports")
    k.graph.save_lens(ContextLens(id="p", name="P", mounted_ids=[a]))
    assert [f["title"] for f in k.activate_lens("p")["neighbors_left_out"]] == ["big.py"]


def test_a_helper_names_the_files_it_did_not_get(studio) -> None:
    ws, make = studio
    for i in range(9):
        (ws / f"h{i}.md").write_text(f"text {i}\n")
    k = make("Read.")
    assert "missing.md" in k.run_transient_subagent(task="Compare", paths=["h0.md", "missing.md"])["raw_text"]
    assert "missing.md" in k.run_blindspot_scout(task="Compare", scout_paths=["h0.md", "missing.md"])["raw_text"]
    for i in range(9):
        k.mount_file(f"h{i}.md")
    res = k.run_transient_subagent(task="Compare the loaded files")
    assert len(res["files"]) == 6 and [f for f in res["not_given"] if f not in res["raw_text"]] == [] and len(res["not_given"]) == 3


def test_a_new_file_is_shown_and_counted_whole(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "new.py").write_text("".join(f"line_{i} = {i}\n" for i in range(900)))
    (tmp_path / "long.txt").write_text("a line of this text\n" * 20_000)
    (tmp_path / "x.bin").write_bytes(b"\n\x00\n")
    got = get_git_file_diff(tmp_path, "new.py")
    assert "+line_899 = 899" in got["diff"] and got["added"] == 900 and not got["truncated"]
    assert get_git_file_diff(tmp_path, "long.txt")["truncated"]
    assert {f["path"]: f["added"] for f in get_git_summary(tmp_path)["files"]} == {"new.py": 900, "long.txt": 20_000, "x.bin": 0}


def test_the_terminal_says_how_many_tools_match(tmp_path: Path) -> None:
    reg = MCPToolExpertRegistry(tmp_path, auto_load_configs=False)
    reg.register_mock_server("notes", [{"name": f"note_{i}", "description": "Reads a note", "inputSchema": {"type": "object"}} for i in range(30)])
    got = reg.discover("note", top_k=4)
    assert (len(got["cards"]), got["matched"], got["more"]) == (4, 30, 26) and "26 more tools match" in got["t2_card_block"]
    assert len(reg.discover("note", top_k=30)["cards"]) == 30


def test_the_terminal_names_what_the_budget_left_out(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(4):
        (ws / f"river{i}.md").write_text(f"The river {i}. " + "Water flows here. " * 200)
    rt = KVOSRuntime(ws, Model(["x"]), offline=True, enable_time_machine=False, state_dir=tmp_path / "state")
    try:
        res = rt.ast_linker.sync_working_set("river", budget_tokens=1_000)
        assert len(res["mounted"]) == 1 and len(res["left_out"]) == 3
        assert "Not loaded, over the budget: river" in rt.handle_slash_command("/ast-mount river --budget 1000")["output"]
    finally:
        rt.close()


def test_the_voice_keeps_the_persons_facts_when_kvdeck_has_many_of_its_own() -> None:
    own = [{"key": f"rule{i}", "value": "x", "source": "standing_order"} for i in range(12)]
    assert "dog=Bruno" in _format_direct_audio_system_prompt(b10_facts=[*own, {"key": "dog", "value": "Bruno"}])


def test_a_pattern_with_too_many_files_is_asked_about(studio) -> None:
    """The files behind the last one that was looked at could be hidden ones."""
    ws, make = studio
    (ws / "few").mkdir()
    (ws / "many").mkdir()
    for i in range(5_001):
        (ws / "many" / f"n{i}.md").touch()
    for i in range(600):
        (ws / "few" / f"n{i}.md").touch()
    k = make()
    assert k.agent_runs.asks_anyway("cat few/*") == ""
    assert "too many files" in k.agent_runs.asks_anyway("cat many/*")
