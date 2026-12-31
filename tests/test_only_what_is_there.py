"""What KVDeck tells a model, for each one who asks: every tool that the text names runs there, nothing is said twice, and nothing that the project has not.

CPU only. The real kernel and client against the pretended server of test_on_save.py.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.studio_agent import StudioAgent
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import CodingAgentRunner, format_openai_tools
from kvlink.studio.cockpit_contract import COCKPIT_TOOL_NAMES
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import _CORE_CHAT_TOOLS, AGENT_FRONT, StudioKernel
from kvlink.studio.server import StudioHTTPServer
from kvlink.studio.tool_registry import CORE_DISCOVERY_AND_KVOS_SPECS

import test_on_save as t
from test_thinking_read_ahead import rule, start, works  # noqa: F401

AGENTS = [s["name"] for s in CodingToolbox.every_tool(include_kv_tools=True)]
# Every name that KVDeck has for a tool anywhere. One plain word can be meant otherwise and counts only as `name(`.
KNOWN = {*AGENTS, *_CORE_CHAT_TOOLS, *COCKPIT_TOOL_NAMES, *(s["name"] for s in CORE_DISCOVERY_AND_KVOS_SPECS),
         "read", "write", "edit", "bash", "consult_oracle", "mcp_discover", "mcp_call", "ast.mount", "kv.yoink", "kv.reload", "greet"}
BUILT_IN = ["cockpit.focus_view"]
CHAT = ["catalog.query", "kv.commit_turn", "kv.update_memory", "kv_excise_range", "list_workspace_files", "mem.search", "put_away", "read_workspace_file"]
SKILL = "---\nname: bill\ndescription: Makes the bill. Use it for invoices.\n---\nAlways round up to the next ten.\n"


def named(text: str) -> list[str]:
    return sorted(n for n in KNOWN if re.search(rf"(?<![\w./-]){re.escape(n)}" + (r"(?![\w-]|\.\w)" if re.search(r"[._]", n) else r"\("), text))


def twice(text: str) -> list[str]:
    """Sentences that stand in it more than once."""
    said = [s.strip(" -`") for line in text.split("\n") for s in re.split(r"(?<=[.;:!?])\s", line)]
    return sorted({s for s in said if len(s) >= 25 and said.count(s) > 1})


@pytest.fixture()
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., StudioKernel]]:
    made: list[Any] = []

    def kernel(*, skill: bool = False, rules: bool = False, extension: bool = False, work_list: bool = False) -> StudioKernel:
        ws = tmp_path / "ws"
        for there, name, text in ((True, "not_loaded.py", "x = 1\n"), (skill, ".agents/skills/bill/SKILL.md", SKILL), (skill, "skills/tax/SKILL.md", SKILL.replace("bill", "tax")), (rules, "AGENTS.md", "# House\nTabs, never spaces.\n"),
                                  (extension, ".kv_os/extensions/a.py", "def register(api):\n    api.register_tool('greet', 'Say hello', lambda name='you': f'hello {name}')\n"),
                                  (work_list, ".lab_ops/mission_control_v1.json", "{}")):
            if there:
                (ws / name).parent.mkdir(parents=True, exist_ok=True)
                (ws / name).write_text(text)
        k = t.make(tmp_path, monkeypatch, on=False)
        made.append(k)
        web = StudioHTTPServer(("127.0.0.1", 0), k)  # it brings the tools of the page and the work list
        made.append(web)
        sent: list[dict] = []
        answer = k.server.answer  # type: ignore[attr-defined]

        def hears(*a: Any, messages: Any = None, **kw: Any) -> Any:
            sent.append({"messages": messages if messages is not None else a[1], **kw})
            return answer(*a, messages=messages, **kw)

        monkeypatch.setattr(k.adapter, "stream_completion", hears)
        k.sent = sent  # type: ignore[attr-defined]
        return k

    yield kernel
    for m in reversed(made):
        (m.server_close if hasattr(m, "server_close") else m.close)()


def heard(k: StudioKernel, ask: Callable[[], Any]) -> tuple[str, list[str]]:
    """What the model reads of one question, without the files, and the tools that are declared to it."""
    k.sent.clear()  # type: ignore[attr-defined]
    list(ask())
    first = k.sent[0]  # type: ignore[attr-defined]
    return "\n".join(str(m["content"]) for m in first["messages"]), [x["function"]["name"] for x in first.get("tools") or ()]


def runs_for_the_agent(k: StudioKernel, name: str) -> bool:
    return "Unknown tool" not in str(CodingToolbox(k, mode="kv_os").execute(name, {}).get("error"))


def agent(k: StudioKernel, **how: Any) -> Any:
    return k.run_coding_agent_turn("Look at ash.py.", auto_approve_writes=True, context_mode="kv_os", **how)


@pytest.mark.parametrize("has, names", [
    ({}, ["edit_file", "mem_search", "read_file"]),
    ({"skill": True, "rules": True}, ["edit_file", "mem_search", "read_file"]),
    ({"extension": True}, ["edit_file", "mem_search", "read_file", "tools.describe", "tools.search"]),
], ids=["nothing", "skills and rules", "an extension"])
def test_the_agent_on_the_page(make: Callable[..., StudioKernel], has: dict, names: list[str]) -> None:
    k = make(**has)
    text, declared = heard(k, lambda: agent(k))
    assert named(text) == names and declared == AGENTS
    assert all(n in declared or runs_for_the_agent(k, n) for n in names)
    assert twice(text) == [] and text.count("autonomous coding agent") == 1
    assert not re.search(r"webgl|canvas|frustum|drawcalls|memory_mode|cockpit|mission", text, re.I)
    for there, word in ((has.get("skill"), "SKILL.md"), (has.get("rules"), "AGENTS.md"), (has.get("extension"), "greet"), (bool(has), "### ALSO IN THIS PROJECT")):
        assert (word in text) is bool(there), word


def test_a_skill_is_named_with_the_file_that_the_agent_can_read(make: Callable[..., StudioKernel]) -> None:
    """`skills.load`, which was named before, says that it has loaded the skill, and the text comes with the next question only."""
    k = make(skill=True)
    text, _ = heard(k, lambda: agent(k))
    files = re.findall(r"\(`([^`]+SKILL\.md)`\)", text)
    assert files == [".agents/skills/bill/SKILL.md", "skills/tax/SKILL.md"] and "Makes the bill. Use it for invoices." in text
    assert all("Always round up" in CodingToolbox(k, mode="kv_os").execute("read_file", {"path": f})["raw_text"] for f in files)


def in_the_terminal(k: StudioKernel, window: StudioAgent) -> str:
    k.sent.clear()  # type: ignore[attr-defined]
    list(window.run_agent_loop("Look at ash.py.", max_tokens=65_536))
    return "\n".join(str(m["content"]) for m in k.sent[0]["messages"])  # type: ignore[attr-defined]


def write_skill(k: StudioKernel, name: str, description: str, more: str = "") -> Path:
    p = Path(k.workspace_root) / f".agents/skills/{name}/SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nname: {name}\ndescription: {description}\n{more}---\nThe steps.\n")
    return p


def test_a_long_description_goes_along_whole(make: Callable[..., StudioKernel]) -> None:
    """When a skill is to be used often stands at its end."""
    k = make()
    write_skill(k, "long", "Fills in the form. " * 20 + "Use it for customs papers.")
    window = StudioAgent(k.workspace_root, k.adapter, keep=False)
    try:
        for text in (heard(k, lambda: agent(k))[0], in_the_terminal(k, window)):
            assert text.count("Use it for customs papers.") == 1
    finally:
        window.close()


def test_the_skills_are_named_as_they_are_when_one_asks(make: Callable[..., StudioKernel]) -> None:
    k = make()
    write_skill(k, "gone", "Leaves soon.")
    write_skill(k, "lock", "To be hidden.")
    window = StudioAgent(k.workspace_root, k.adapter, keep=False)
    try:
        for text in (heard(k, lambda: agent(k))[0], in_the_terminal(k, window)):
            assert "gone/SKILL.md" in text and "lock/SKILL.md" in text
        for kernel in (k, window.kernel):
            rule(kernel, deny_paths=[".agents/skills/lock/**"])
        (Path(k.workspace_root) / ".agents/skills/gone/SKILL.md").unlink()
        write_skill(k, "late", "Came later.")
        for text in (heard(k, lambda: agent(k))[0], in_the_terminal(k, window)):
            assert "late/SKILL.md" in text and not re.search(r"gone/SKILL|Leaves soon|lock/SKILL|To be hidden", text)
    finally:
        window.close()


def test_a_passage_cut_out_of_a_description_is_not_said(make: Callable[..., StudioKernel]) -> None:
    k = make()
    p = write_skill(k, "bill", "Makes the bill for Miller and Sons.")
    assert "Miller" in heard(k, lambda: agent(k))[0]
    name = ".agents/skills/bill/SKILL.md"
    k.mount_file(name)
    at = p.read_text().index("Miller")
    assert k.cut_from_editor(name, at, at + 6, "Miller")["ok"]
    text = "\n".join(line for line in heard(k, lambda: agent(k))[0].split("\n") if "- Skills." in line)
    assert "Makes the bill for" in text and "Miller" not in text


def test_a_skill_that_only_the_person_starts(make: Callable[..., StudioKernel]) -> None:
    """The page lists it, the agent hears nothing of it."""
    k = make(skill=True)
    write_skill(k, "send", "Sends the letters.", "disable-model-invocation: true\n")
    window = StudioAgent(k.workspace_root, k.adapter, keep=False)
    try:
        for text in (heard(k, lambda: agent(k))[0], in_the_terminal(k, window)):
            assert "bill/SKILL.md" in text and "send/SKILL.md" not in text and "Sends the letters" not in text
    finally:
        window.close()
    assert {"bill", "send"} <= {s["name"] for s in k.tool_registry.list_skills_and_rules()["skills"]}


def test_the_agent_with_fewer_tools(make: Callable[..., StudioKernel]) -> None:
    k = make(skill=True, rules=True, extension=True)
    allowed = {"read_file", "grep_code"}
    text, declared = heard(k, lambda: agent(k, only_tools=allowed))
    assert set(declared) == allowed and "tools.search" not in text and "allows only these tools" in text and twice(text) == []


def test_the_agent_in_the_terminal(make: Callable[..., StudioKernel], monkeypatch: pytest.MonkeyPatch) -> None:
    """The project's rules go along whole there and its skills with a list of their own: neither is named once more."""
    k = make(skill=True, rules=True)
    window = StudioAgent(k.workspace_root, k.adapter, keep=False)
    try:
        k.sent.clear()  # type: ignore[attr-defined]
        list(window.run_agent_loop("Look at ash.py.", max_tokens=65_536))
        text = "\n".join(str(m["content"]) for m in k.sent[0]["messages"])  # type: ignore[attr-defined]
        assert set(named(text)) <= {"edit_file", "mem_search", "read_file"} and twice(text) == []
        assert text.count("Tabs, never spaces.") == text.count("(`.agents/skills/bill/SKILL.md`)") == text.count("(`skills/tax/SKILL.md`)") == 1
        assert "Rules for agents in this project" not in text  # their text stands there
    finally:
        window.close()


def test_the_older_agent_in_the_terminal(tmp_path: Path) -> None:
    rt: Any = KVOSRuntime(tmp_path, HeliosAdapter(base_url="http://127.0.0.1:9"), offline=True, enable_time_machine=False)
    try:
        text = rt.agent_loop.format_tool_schema_prompt()
        assert set(named(text)) == {x["name"] for x in rt.agent_loop.list_tools()} and twice(text) == []
    finally:
        rt.close()


def chat(k: StudioKernel, **how: Any) -> tuple[str, list[str]]:
    return heard(k, lambda: k.stream_chat("How high is the limit?", context_mode="kv_os", **how))


@pytest.mark.parametrize("has, names", [({}, [*BUILT_IN, *CHAT]), ({"work_list": True}, [*COCKPIT_TOOL_NAMES, *CHAT]), ({"extension": True}, [*BUILT_IN, "ext.greet", *CHAT])],
                         ids=["nothing", "a work list", "an extension"])
def test_the_chat(make: Callable[..., StudioKernel], has: dict, names: list[str]) -> None:
    k = make(**has)
    text, _ = chat(k)
    block = k._build_tools_prompt_block()
    assert sorted(re.findall(r"(?m)^- `([\w.]+)\(", block)) == sorted(names) and block.strip() in text
    assert {n for n in named(text) if n != "greet"} <= {*names} and all(k._is_chat_tool(n) for n in names) and twice(text) == []
    line = next(ln for ln in block.split("\n") if "cockpit.focus_view" in ln)
    assert ("provider_id" in line) is bool(has.get("work_list")) and "door?: " in line


def test_the_private_chat_is_told_of_nothing_that_may_not_run_there(make: Callable[..., StudioKernel]) -> None:
    """The line about the notes named `kv.update_memory` and `kv.commit_turn` there too."""
    k = make(work_list=True)
    text, _ = chat(k, incognito=True)
    names = named(text)
    assert "read_workspace_file" in names and "kv.update_memory" not in names and "kv.commit_turn" not in names
    with k._chat_scope(k.active_thread_id, True):
        assert all(k._runs_in_incognito(n, {}) for n in names)


def test_a_provider_that_somebody_added_counts_as_a_work_list(make: Callable[..., StudioKernel]) -> None:
    k = make()
    registry = k.cockpit_actions.registry
    assert not registry.has_a_list()

    class Theirs:
        provider_id, display_name = "theirs", "Theirs"

        def snapshot(self) -> dict: return {}
        def resolve_inbox(self, *a: Any, **kw: Any) -> dict: return {}
        def export_l0_brick_payload(self) -> dict: return {}

    registry.register(Theirs())
    assert registry.has_a_list() and "cockpit.list_queue(" in k._build_tools_prompt_block()


# --- the same bytes -------------------------------------------------------------------------------


def test_what_stands_in_front_of_the_stored_files_is_what_it_was() -> None:
    """Another text there stores all files of everybody anew. If that is wanted, change the number and say so in docs/CHANGES.md."""
    assert hashlib.sha256(AGENT_FRONT.encode()).hexdigest()[:16] == "6815ff18e5676dab"


def test_steps_and_questions_begin_with_the_same_bytes(make: Callable[..., StudioKernel]) -> None:
    has = {"skill": True, "rules": True, "extension": True}
    k = make(**has)

    def begins(steps: list, k: StudioKernel = k) -> list[str]:
        k.server.steps = steps  # type: ignore[attr-defined]
        k.sent.clear()  # type: ignore[attr-defined]
        list(agent(k))
        return [str(r["messages"][0]["content"]).split("### LIVE KV-OS MEMORY TABLE")[0] for r in k.sent]  # type: ignore[attr-defined]

    first, second = begins([("grep_code", {"pattern": "LIMIT"}), ("list_files", {})]), begins([("list_files", {})])
    assert len(first) == 3 and len(second) == 2 and len({*first, *second}) == 1 and "ALSO IN THIS PROJECT" in first[0]
    assert k._build_tools_prompt_block() == k._build_tools_prompt_block()
    k.close()
    again = make(**has)  # a new start of KVDeck
    assert begins([], again) == first[:1] and again._build_tools_prompt_block() == k._build_tools_prompt_block()


def test_behind_stored_files_the_orders_go_along_once(make: Callable[..., StudioKernel]) -> None:
    """The system's message held them too. One server leaves it out there, for others it stood in front of the files."""
    k = make()
    text, _ = heard(k, lambda: agent(k))
    request = k.sent[0]  # type: ignore[attr-defined]
    assert request["tail_only"] and [m["role"] for m in request["messages"]] == ["user"]
    assert text.startswith("### CODING AGENT TOOL PROTOCOL\nYou are") and text.count("autonomous coding agent") == 1
    policy = CodingAgentRunner(k, mode="kv_os").policy
    policy.start_request("Look at ash.py.")
    k.adapter.supports_brick_ids = False  # type: ignore[attr-defined]
    k.adapter.extract_brick = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no"))  # type: ignore[method-assign]
    plain = policy.compose()
    assert not plain.tail_only and [m["role"] for m in plain.to_send] == ["system", "user"]
    assert json.dumps(plain.to_send).count("autonomous coding agent") == 1 and format_openai_tools(policy.tool_specs)


@pytest.mark.parametrize("kind", ["flare", "vllm", "llamacpp"])
def test_every_server_gets_the_orders_once(start: Any, kind: str) -> None:  # noqa: F811
    """With loaded files vLLM, llama.cpp and the others that get them as text had them in the system's message and once more behind the files."""
    k = start(kind)
    [asked] = works(k, "What is in two.md?")
    text = "\n".join(str(m["content"]) for m in asked["messages"])
    assert text.count("autonomous coding agent") == 1 and text.count("a helpful assistant for questions") == (kind != "flare")
