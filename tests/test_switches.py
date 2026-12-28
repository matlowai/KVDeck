"""What KVDeck hides or leaves out by itself is a switch of the person: each one on and off, on every way to a model. CPU only, the real kernel and tools."""
from __future__ import annotations

import io
import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.os_core import KVOSRuntime
from kvlink.studio import harness_bridge
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.agent_runs import OUTPUT
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine
from kvlink.studio.key_texts import KeyTexts, hides_keys
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.mcp_bridge import StudioMCPBridge
from kvlink.studio.server import create_server
from kvlink.switches import BY_KEY, EVERYWHERE, FOLDER, PROJECT, Switches, by_command

from test_os_brick_fronts import serve  # noqa: F401
from test_studio_desk import World, _say

KEY = "sk-proj-Zx81LmQ0vT7bNc52RkWe"
FILES = {
    ".gitignore": "logs/\n.env\n", ".env": f"API_KEY={KEY}\n", "certs/site.pem": "PEMLINE\n", "a.py": "needle = 1\n", "pom.xml": "<needle/>\n",
    "data/x.csv": "needle,2\n", "logs/run.md": "needle in the log\n", "infra.tfstate": "needle\n",
}
OTHERS = {"pom.xml", "data/x.csv"}


@pytest.fixture
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudioKernel:
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    ws = tmp_path / "ws"
    for name, text in FILES.items():
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text(text)
    (ws / "tool.bin").write_bytes(b"needle\0\1")
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    rules = GuardrailsEngine(ws, floor_path=tmp_path / "floor.json", audit_path=tmp_path / "state" / "audit.jsonl")
    return StudioKernel(ws, adapter=OpenAIFallbackAdapter("http://127.0.0.1:9"), guardrails=rules, state_dir=tmp_path / "state")


def turn(k: StudioKernel, key: str, on: "bool | None", where: str = PROJECT) -> None:
    k.guardrails.switches.set(key, on, where)


def agent(k: StudioKernel, tool: str, **args: object) -> dict:
    return CodingToolbox(k).execute(tool, args)


def lists(k: StudioKernel) -> dict[str, dict]:
    """Every list of files that a model can get: names, and what is said beside them."""
    bridge = StudioMCPBridge(k).call_tool("kvlink_workspace_list_files", {}, allow_workspace=True)[1]["structuredContent"]
    chat = k.dispatch_tool_call("list_workspace_files", {}, actor="agent")["result"]
    box = agent(k, "list_files")
    return {
        "coding agent": {"files": set(box["files"]), "said": box["raw_text"]},
        "chat, Pi and WebMCP": {"files": set(chat["files"]), "said": chat.get("left_out", "")},
        "MCP": {"files": {f["path"] for f in bridge["files"]}, "said": bridge.get("left_out", "")},
    }


def found(k: StudioKernel, words: str = "needle") -> set[str]:
    return {h["path"] for h in k.mem_search_query(words, view=k.model_view())["hits"]}


def test_as_it_comes_every_switch_leaves_things_as_they_were(k) -> None:
    assert {s.key: s.default for s in BY_KEY.values()} == {"hide_secret_files": True, "hide_keys": True, "hide_git_ignored": False, "list_all_text": False, "leave_out_repeats": True}
    for way, got in lists(k).items():
        assert "logs/run.md" in got["files"] and "Git ignores" not in got["said"], way
    assert {"a.py", "logs/run.md"} <= found(k) and not OTHERS & found(k)
    assert agent(k, "read_file", path=".env")["error"].endswith("Path is locked from agent access by Layer 1 Guardrails")
    assert k.dispatch_tool_call("read_workspace_file", {"path": ".env"}, actor="agent")["error"] == "File not found"


# --- Git-ignored files


def test_what_git_ignores_is_in_no_list_and_no_search_and_that_is_said(k) -> None:
    turn(k, "hide_git_ignored", True)
    for way, got in lists(k).items():
        assert "logs/run.md" not in got["files"] and "a.py" in got["files"], way
        assert "1 file or folder (logs)" in got["said"] and "hide_git_ignored" in got["said"] and ".env" not in got["said"], way
    grep = agent(k, "grep_code", pattern="needle")
    assert "logs/run.md" not in grep["files"] and "hide_git_ignored" in grep["raw_text"]
    assert "logs/run.md" not in found(k) and "a.py" in found(k)
    turn(k, "hide_git_ignored", False)
    assert "logs/run.md" in found(k) and "logs/run.md" in agent(k, "grep_code", pattern="needle")["files"]


def test_what_is_named_is_read_and_searched_all_the_same(k) -> None:
    turn(k, "hide_git_ignored", True)
    assert "needle in the log" in agent(k, "read_file", path="logs/run.md")["raw_text"]
    assert "needle in the log" in k.dispatch_tool_call("read_workspace_file", {"path": "logs/run.md"}, actor="agent")["result"]["content"]
    assert agent(k, "grep_code", pattern="needle", subdir="logs")["files"] == ["logs/run.md"]
    assert agent(k, "list_files", subdir="logs")["files"] == ["logs/run.md"]


def test_the_persons_own_lists_do_not_follow_it(k) -> None:
    before = {f["path"] for f in k.list_files(actor="human")}
    turn(k, "hide_git_ignored", True)
    assert {f["path"] for f in k.list_files(actor="human")} == before and "logs/run.md" in before


# --- Files that look secret


def test_the_person_opens_and_saves_their_own_secret_file_and_no_model_gets_it(k) -> None:
    row = k.read_file(".env", own=True)
    assert KEY in row["content"] and row["hidden"] == "Hidden from models." and "hidden" not in k.read_file("a.py", own=True)
    k.write_file(".env", "API_KEY=new\n", own=True)
    assert (k.workspace_root / ".env").read_text() == "API_KEY=new\n"
    with pytest.raises((FileNotFoundError, AccessDeniedByGuardrail)):
        k.read_file(".env", actor="agent", own=True)
    with pytest.raises((FileNotFoundError, AccessDeniedByGuardrail)):
        k.mount_file(".env", actor="human")
    assert not [b for b in k.active_bricks if b.get("file") == ".env"] and "API_KEY=new" not in json.dumps(k.compose_chat_context("the key?"), default=str)
    for inner in (".git/config", ".kvstudio/guardrails.json"):
        with pytest.raises((AccessDeniedByGuardrail, FileNotFoundError)):
            k.write_file(inner, "x", own=True)


def test_a_deny_rule_of_the_person_counts_for_their_own_opening_as_before(k) -> None:
    k.guardrails._policy["rules"] = [*k.guardrails._policy["rules"], {"pattern": "certs/**", "mode": "deny", "reason": "mine"}]
    with pytest.raises(AccessDeniedByGuardrail):
        k.read_file("certs/site.pem", own=True)


def test_switched_off_models_work_with_them_but_not_with_kvdecks_own_folders(k) -> None:
    turn(k, "hide_secret_files", False)
    assert KEY in agent(k, "read_file", path=".env")["raw_text"]
    assert KEY in k.dispatch_tool_call("read_workspace_file", {"path": ".env"}, actor="agent")["result"]["content"]
    assert "certs/site.pem" in agent(k, "list_files")["files"] and "certs/site.pem" in agent(k, "grep_code", pattern="PEMLINE")["files"]
    assert agent(k, "edit_file", path=".env", old_text=KEY, new_text="another")["ok"]
    for inner in (".kvstudio/guardrails.json", ".git/config"):
        assert not agent(k, "read_file", path=inner)["ok"] and not agent(k, "write_file", path=inner, content="x")["ok"]


def test_a_rule_and_a_lock_of_the_person_go_on_when_the_switch_is_off(k) -> None:
    turn(k, "hide_secret_files", False)
    k.guardrails._policy["rules"] = [*k.guardrails._policy["rules"], {"pattern": "certs/**", "mode": "deny", "reason": "mine"}]
    k.guardrails._policy["locked_paths"] = [".env"]
    for name in ("certs/site.pem", ".env"):
        assert not agent(k, "read_file", path=name)["ok"] and not k.model_may_see(name), name


def test_switched_on_again_a_loaded_one_leaves_the_talk(k) -> None:
    turn(k, "hide_secret_files", False)
    k.mount_file(".env", tier="T1", actor="human")
    assert KEY in json.dumps(k.compose_chat_context("the key?"), default=str)
    turn(k, "hide_secret_files", True)
    assert KEY not in json.dumps(k.compose_chat_context("the key?"), default=str)


def test_a_command_of_the_agent_is_asked_about_only_while_the_file_is_hidden(k, monkeypatch: pytest.MonkeyPatch) -> None:
    assert k.agent_runs.hidden_named("cat .env") == [".env"]
    asked: list[str] = []
    box = CodingToolbox(k, interactive_approvals=True)
    box.run = k.agent_runs.begin(k.active_thread_id)
    monkeypatch.setattr(k.agent_runs, "covers", lambda *a: True)  # yes for the whole run
    monkeypatch.setattr(box, "_request_approval", lambda tool, args: asked.append(tool))
    turn(k, "hide_keys", False)
    assert KEY not in box.execute("run_command", {"command": "cat .e*"})["raw_text"] and asked == [OUTPUT]
    turn(k, "hide_secret_files", False)
    assert KEY in box.execute("run_command", {"command": "cat .e*"})["raw_text"] and asked == [OUTPUT]
    assert k.agent_runs.hidden_named("cat .env") == []


# --- Keys in texts


def test_keys_in_what_goes_to_outside_agents_and_in_the_terminal_beside_the_person(k) -> None:
    keys = KeyTexts(k.workspace_root, lambda: hides_keys(k))  # as `pilots` and `agent_shell` hold it
    printed = f"API_KEY={KEY}\nready\n"
    assert KEY not in keys.hide_from_output(printed) and KEY not in str(keys.hide_in({"text": printed}))
    turn(k, "hide_keys", False)
    assert KEY in keys.hide_from_output(printed) and KEY in str(keys.hide_in({"text": printed}))
    turn(k, "hide_keys", None)
    assert KEY not in keys.hide_from_output(printed)


def test_keys_in_the_sessions_of_other_agents_follow_the_choice_for_all_projects(k) -> None:
    text = f"export API_KEY={KEY}"
    assert KEY not in harness_bridge.clean(text)
    turn(k, "hide_keys", False)
    assert KEY not in harness_bridge.clean(text)
    turn(k, "hide_keys", False, EVERYWHERE)
    assert KEY in harness_bridge.clean(text)


def test_a_session_that_was_read_already_is_read_again_after_the_switch(k, tmp_path: Path) -> None:
    world = World(tmp_path / "home")
    world.session(1, [_say(f"API_KEY={KEY}", 60)], live="idle")
    b = world.bridge(agent_log=tmp_path / "none")
    first = json.dumps(b.snapshot(), default=str)
    turn(k, "hide_keys", False, EVERYWHERE)
    second = json.dumps(b.snapshot(), default=str)
    assert "[masked]" in first and KEY not in first and KEY in second


# --- Kinds of files


def test_every_text_file_or_only_the_usual_kinds(k) -> None:
    for way, got in lists(k).items():
        if way != "coding agent":  # it lists all files, and always did
            assert not OTHERS & got["files"], way
    turn(k, "list_all_text", True)
    for way, got in lists(k).items():
        assert OTHERS <= got["files"], way
        if way != "coding agent":
            assert not {"tool.bin", "infra.tfstate", ".env"} & got["files"], way
    assert OTHERS <= found(k)
    turn(k, "hide_secret_files", False)
    assert {"infra.tfstate", "certs/site.pem"} <= {f["path"] for f in k.list_files(actor="agent")}
    turn(k, "list_all_text", False)
    assert not OTHERS & found(k)


def test_a_giant_file_of_another_kind_is_listed_and_not_read_for_the_index(k) -> None:
    turn(k, "list_all_text", True)
    (k.workspace_root / "giant.csv").write_text("zebra,1\n" * 600_000)
    row = next(f for f in k.list_files(actor="agent") if f["path"] == "giant.csv")
    assert row["content_hash"] is None
    assert "giant.csv" not in found(k, "zebra")
    assert "giant.csv" in agent(k, "grep_code", pattern="zebra", max_matches=1)["files"]


# --- Who decides


def test_the_nearest_choice_counts_and_a_folder_can_only_be_stricter(tmp_path: Path) -> None:
    folder: dict = {}
    s = Switches(tmp_path / "p", tmp_path / "state", lambda: folder)
    other = Switches(tmp_path / "q", tmp_path / "state")
    assert s.look("hide_git_ignored") == (False, "default")
    folder["hide_git_ignored"] = True
    assert s.look("hide_git_ignored") == (True, FOLDER) and not other.on("hide_git_ignored")
    s.set("hide_git_ignored", False)
    assert s.look("hide_git_ignored") == (False, PROJECT)
    s.set("hide_git_ignored", None)
    s.set("hide_git_ignored", True, EVERYWHERE)
    assert s.look("hide_git_ignored") == other.look("hide_git_ignored") == (True, EVERYWHERE)
    folder.update(hide_secret_files=False, hide_keys=False, list_all_text=True)
    assert s.on("hide_secret_files") and s.on("hide_keys") and not s.on("list_all_text")  # from the folder nothing is opened


def test_the_folders_wish_is_read_from_its_rules_and_kept_when_they_are_saved(k) -> None:
    file = k.workspace_root / ".kvstudio" / "guardrails.json"
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps({"switches": {"hide_git_ignored": True, "hide_secret_files": False}}))
    s = GuardrailsEngine(k.workspace_root, audit_path=k.state_dir / "audit.jsonl")
    assert s.switches.look("hide_git_ignored") == (True, FOLDER) and s.switches.on("hide_secret_files") and not s.odd_words()
    s.update_policy(s.get_policy(), {"X-Studio-Human-Token": s.human_token})
    assert json.loads(file.read_text())["switches"] == {"hide_git_ignored": True, "hide_secret_files": False}


@pytest.mark.parametrize("text", ["{no", "[]", '{"projects": []}', '{"everywhere": {"hide_keys": "off"}}'])
def test_a_damaged_file_opens_nothing_and_is_not_written_over(tmp_path: Path, text: str) -> None:
    s = Switches(tmp_path / "p", tmp_path)
    s.set("hide_keys", False)
    good = s.path.read_text()
    s.path.write_text(text)
    assert not s.on("hide_keys") and "those from before go on" in s.damage  # this program has read the good one
    new = Switches(tmp_path / "p", tmp_path)
    assert {k: new.look(k) for k in BY_KEY} == {k: (v.stricter, "damaged") for k, v in BY_KEY.items()} and new.damage
    with pytest.raises(ValueError, match="cannot be read"):
        new.set("hide_git_ignored", False)
    assert s.path.read_text() == text
    s.path.write_text(good)
    assert not new.on("hide_keys") and not new.damage
    s.path.write_text(text)
    assert "as KVDeck comes" in by_command(new, "anew") and new.on("hide_keys") and [f.read_text() for f in tmp_path.glob("switches.json.damaged-*")] == [text]
    new.set("hide_keys", False)
    assert not s.on("hide_keys") and s.path.stat().st_mode & 0o777 == 0o600


def test_two_programs_change_two_things(tmp_path: Path) -> None:
    a, b = Switches(tmp_path / "p", tmp_path), Switches(tmp_path / "p", tmp_path)
    assert a.on("hide_keys") and b.on("hide_keys")
    a.set("hide_keys", False)
    b.set("hide_git_ignored", True)
    assert not a.on("hide_keys") and a.on("hide_git_ignored")


def test_the_terminal_shows_and_turns_them_and_says_what_was_overruled(tmp_path: Path) -> None:
    s = Switches(tmp_path / "p", tmp_path, lambda: {"hide_keys": True})
    assert all(key in by_command(s, "") for key in BY_KEY)
    assert "is on here (yours for this project)" in by_command(s, "hide-git-ignored on") and s.on("hide_git_ignored")
    assert "is on here" in by_command(s, "list_all_text on everywhere") and Switches(tmp_path / "q", tmp_path).on("list_all_text")
    assert "is off here (as KVDeck comes)" in by_command(s, "hide_git_ignored default")
    s.set("hide_keys", True, EVERYWHERE)
    s.set("hide_keys", False)
    assert "yours for this project; it goes before the folder's wish; it goes before yours for all projects" in by_command(s, "")
    for wrong in ("nothing off", "hide_keys maybe", "hide_keys off here"):
        with pytest.raises(ValueError):
            by_command(s, wrong)


def test_no_agent_turns_a_switch(k) -> None:
    for tool in ("studio.set_switch", "studio.edit_guardrails"):
        assert not k.dispatch_tool_call(tool, {"key": "hide_keys", "on": False}, actor="agent").get("ok")
    assert k.agent_runs._names_our_own(f"echo x > {k.guardrails.switches.path}", ["."])  # so the person is asked before such a command
    assert k.guardrails.switches.on("hide_keys")


def test_a_program_that_steers_the_terminal_reads_them_and_does_not_turn_them(k, monkeypatch: pytest.MonkeyPatch, serve) -> None:  # noqa: F811
    from kvlink.os_core import cli

    rt = KVOSRuntime(k.workspace_root, HeliosAdapter(base_url=serve()[1]), offline=True, enable_time_machine=False)
    said = io.StringIO()
    asked = [{"type": "slash", "command": c} for c in ("/settings", "/settings hide_keys off", "settings hide_keys off everywhere", "/settings anew")]
    try:
        cli.run_rpc_loop(rt, io.StringIO("".join(json.dumps(a) + "\n" for a in asked)), said)
    finally:
        rt.close()
    oks = [r["success"] for r in map(json.loads, said.getvalue().splitlines()) if r.get("command") == "slash"]
    assert oks == [True, False, False, False] and k.guardrails.switches.on("hide_keys")


def test_the_page_opens_and_turns_them_an_agent_only_reads(k, tmp_path: Path) -> None:
    server = create_server(workspace=k.workspace_root, port=0, state_dir=tmp_path / "state", floor_path=tmp_path / "floor.json", audit_path=tmp_path / "state" / "audit.jsonl",
                           adapter_override=OpenAIFallbackAdapter("http://127.0.0.1:9"))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path: str, body: "dict | None" = None, person: bool = True, method: str = "") -> tuple[int, dict]:
        head = {"Content-Type": "application/json", **({"X-Studio-Human-Token": server.kernel.guardrails.human_token} if person else {})}
        asked = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", json.dumps(body).encode() if body is not None else None, head, method=method or None)
        try:
            with urllib.request.urlopen(asked, timeout=30) as got:
                return got.status, json.load(got)
        except urllib.error.HTTPError as no:
            return no.code, json.load(no)

    try:
        assert KEY in ask("/api/studio/file?path=.env&own=1")[1]["content"]
        for no in (ask("/api/studio/file?path=.env"), ask("/api/studio/file?path=.env&own=1", person=False), ask("/api/studio/file?path=.env&own=1&actor=agent")):
            assert no[0] in (403, 404) and KEY not in str(no[1])
        assert ask("/api/studio/file", {"path": ".env", "content": "API_KEY=x\n"}, method="PUT")[0] == 403
        assert ask("/api/studio/file", {"path": ".env", "content": "API_KEY=x\n", "own": True}, person=False, method="PUT")[0] == 403
        assert ask("/api/studio/file", {"path": ".env", "content": "API_KEY=x\n", "own": True}, method="PUT")[0] == 200
        turned = {"key": "hide_git_ignored", "on": True}
        assert ask("/api/studio/switches", turned, person=False)[0] == 403 and ask("/api/studio/switches", {**turned, "actor": "agent"})[0] == 403
        assert not next(s for s in ask("/api/studio/switches", person=False)[1]["switches"] if s["key"] == "hide_git_ignored")["on"]
        code, theirs = ask("/api/studio/files", person=False)
        assert "logs/run.md" in {f["path"] for f in theirs["files"]}
        code, now = ask("/api/studio/switches", turned)
        assert code == 200 and next(s for s in now["switches"] if s["key"] == "hide_git_ignored")["from"] == PROJECT
        assert "logs/run.md" not in {f["path"] for f in ask("/api/studio/files", person=False)[1]["files"]}
        assert "logs/run.md" in {f["path"] for f in ask("/api/studio/files")[1]["files"]}
        assert ask("/api/studio/switches", {"key": "nothing", "on": True})[0] == 400
    finally:
        server.shutdown()
        server.server_close()


def test_the_chat_in_the_terminal(k, serve) -> None:  # noqa: F811
    def begin() -> KVOSRuntime:
        return KVOSRuntime(k.workspace_root, HeliosAdapter(base_url=serve()[1]), offline=True, enable_time_machine=False)

    rt = begin()
    try:
        rt.ensure_t0_anchor()
        assert "- logs/run.md" in rt._t0_text and "Git ignores" not in rt._t0_text and "logs/run.md" in rt.ast_index._discover_files()
        with pytest.raises(Exception, match="Workspace file not found: .env"):
            rt.tools.read(".env")
        assert "/settings hide_secret_files" in str(rt.handle_slash_command("/mount .env"))  # the person hears what opens it
        assert rt.handle_slash_command("/settings hide_git_ignored on")["ok"] and not rt.handle_slash_command("/settings nothing off")["ok"]
        assert "logs/run.md" not in rt.ast_index._discover_files() and "needle in the log" in str(rt.tools.read("logs/run.md"))
        assert k.guardrails.switches.on("hide_git_ignored")  # Studio is open beside it
        rt.handle_slash_command("/settings hide_secret_files off")
        assert KEY in str(rt.tools.read(".env"))
    finally:
        rt.close()
    rt = begin()
    try:
        rt.ensure_t0_anchor()
        assert "- logs/run.md" not in rt._t0_text and "Files that Git ignores are not listed" in rt._t0_text and "- certs/site.pem" in rt._t0_text
    finally:
        rt.close()
