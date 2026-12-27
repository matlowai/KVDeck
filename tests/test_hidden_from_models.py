"""What the person hides stays hidden from every model that works for a conversation, whoever pressed the button.

Hidden means: a rule, a lock, a tag, the tag of a lens, or a place beyond the horizon of the conversation. CPU only, the real
kernel and tools, with a pretended model that keeps what it is sent.
"""
from __future__ import annotations

import ast
import json
import re
import types
from pathlib import Path

import pytest

import kvlink
from kvlink.paths import without_dot_slash
from kvlink.studio import adapters
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter

WORD = "HIDDENWORD"
PAD = "".join(f"The ash number {i} grows by the river.\n" for i in range(40))


def page(name: str, tag: str = "", chapter: int = 1) -> str:
    return f"---\nchapter: {chapter}\n{f'tags: [{tag}]' if tag else 'title: x'}\n---\n# {name} heading\n\n{name}-TEXT\n{PAD}"


class Talk:
    def prepare(self) -> None:
        self.asked: list[str] = []
        self.answers: list[str] = []
        self.texts: dict[str, str] = {}
        self.on_the_bus: dict[str, list[str]] = {}

    def health(self, *a, **k):
        return {"live": True, "reachable": True, "online": True, "ok": True, "model_id": "m"}

    def extract_brick(self, brick_id, body_text, system_prompt, primer_text=None, model_id=""):
        out = super().extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)
        self.texts[out["helios_brick_id"]] = (primer_text or "") + body_text
        return out

    def mount_bus(self, brick_ids, *a, **k):
        out = super().mount_bus(brick_ids, *a, **k)
        self.on_the_bus[out["checkpoint_id"]] = list(brick_ids)
        return out

    def stream_completion(self, *a, **k):
        bricks = k.get("brick_ids") or self.on_the_bus.get(k.get("checkpoint_id"), [])
        self.asked.append(json.dumps(k.get("messages")) + "".join(self.texts.get(b, "") for b in bricks))
        yield {"type": "content", "delta": self.answers.pop(0) if self.answers else "ok"}
        yield {"type": "done", "finish_reason": "stop"}


class Bricks(Talk, FrontAdapter):
    def __init__(self) -> None:
        FrontAdapter.__init__(self)
        self.prepare()


class TextOnly(Talk, OpenAIFallbackAdapter):
    def __init__(self) -> None:
        OpenAIFallbackAdapter.__init__(self, base_url="http://127.0.0.1:9")
        self.prepare()


@pytest.fixture(params=[Bricks, TextOnly])
def k(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for name in ("one", "two", "src/plain"):
        (ws / f"{name}.md").write_text(page(name.upper()))
    (ws / "src/x.md").write_text(page(WORD, "twist", chapter=5))
    guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json")
    made = StudioKernel(ws, adapter=request.param(), state_dir=tmp_path / "state", guardrails=guard)
    yield made
    made.close()


def rule(k: StudioKernel, **changes) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), **changes}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def by_tag(k: StudioKernel) -> None:
    (k.workspace_root / "src/x.md").write_text(page(WORD, "private", chapter=5))


def by_lens(k: StudioKernel) -> None:
    k.graph.save_lens({"id": "blind", "name": "blind", "extra_deny_tags": ["twist"], "mounted_ids": [b["id"] for b in k.active_bricks if b.get("file")]})
    k.active_lens_id = "blind"


HIDE = {
    "tag": by_tag,
    "lock": lambda k: rule(k, locked_paths=["src/x.md"]),
    "rule": lambda k: rule(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": "src/x.md", "mode": "deny"}]),
    "lens": by_lens,
    "horizon": lambda k: k.create_thread(title="narrow", horizon_rank=2),
}


def text_of(k: StudioKernel) -> str:
    return "\n".join(k.adapter.asked)


def says(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


# --- Names that begin with a dot --------------------------------------------------------------------


def test_only_dot_and_slash_go() -> None:
    assert [without_dot_slash(p) for p in ("./a.py", ".env", "././.env", ".//.x/y", "../a", "a/./b", "")] == ["a.py", ".env", ".env", ".x/y", "../a", "a/./b", ""]


def test_nobody_strips_the_dot_again() -> None:
    old = re.compile(r"""strip\(\s*["'](\./|/\.)["']\s*\)""")
    found = [str(p) for p in Path(kvlink.__file__).parent.rglob("*.py") if old.search(p.read_text(encoding="utf-8")) and p.name != "paths.py"]
    assert not found, "takes the dot off .env: use kvlink.paths.without_dot_slash"


DENIED = [".env", ".env.local", ".envrc", ".npmrc", "server.pem", "server.key", "secrets/a.txt"]  # for the person too, as before
AGENT_ONLY = [
    ".envs/.production/.postgres", ".env.d/db", "other.key/x.txt", "old.pem/x", ".netrc", "_netrc", ".pypirc", ".git-credentials", ".pgpass", ".htpasswd",
    ".docker/config.json", ".kube/config", ".aws/credentials", ".ssh/config", "id_rsa", "id_ed25519", "store.p12", "store.jks",
    "test/a.keystore", ".yarnrc.yml", ".aws/config", ".aws/credentials.bak", ".aws/login/cache/x.json", ".azure/service_principal_entries.json",
]
ORDINARY = [
    ".azure/pipelines/ci.yml", ".aws/buildspec.yml", ".github/workflows/ci.yml", ".gitignore", ".gitattributes", "src/environment.py",
    "src/key.py", "id_rsa.md", ".cargo/config.toml", ".vscode/settings.json", "kvstudio.md", "keys/readme.md",
]


@pytest.mark.parametrize("folder", ["", "app/", "app/deep/"])
def test_files_with_passwords_and_keys(k: StudioKernel, folder: str) -> None:
    text = f"key = {WORD}2\n"
    for name in (*DENIED, *AGENT_ONLY, *ORDINARY):
        p = k.workspace_root / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    box = CodingToolbox(k, auto_approve_writes=True)
    hidden = {folder + n for n in (*DENIED, *AGENT_ONLY)}
    found = set(box.grep_code(pattern=WORD + "2", max_matches=200)["files"])
    assert found == {folder + n for n in ORDINARY} and not hidden & set(box.list_files()["files"])
    for name in hidden:
        for args in (("read_file", {"path": name}), ("read_file", {"path": "./" + name}), ("write_file", {"path": name, "content": "x"})):
            assert not box.execute(*args)["ok"], args
        assert (k.workspace_root / name).read_text() == text
        k.run_blindspot_scout(task="t", scout_paths=[name], actor="human")
    assert WORD not in text_of(k)
    for name in (*AGENT_ONLY, *ORDINARY):
        assert k.read_file(folder + name, actor="human")["content"] == text
        assert k.guardrails.check_file_access(folder + name, op="write", actor="human")
    for name in DENIED:
        with pytest.raises(AccessDeniedByGuardrail):
            k.read_file(folder + name, actor="human")
    assert box.execute("read_file", {"path": "./one.md"})["ok"]


# --- Coding runs ------------------------------------------------------------------------------------

READING = [
    ("read_file", {"path": "src/x.md"}), ("read_file", {"path": "./src/x.md"}), ("grep_code", {"pattern": "-TEXT"}), ("list_files", {}),
    ("mem.search", {"query": "heading"}), ("kv.mount_subdoc", {"path": "src/x.md", "start_char": 0, "end_char": 300}),
    ("kv.scout_blindspots", {"task": WORD, "scout_paths": ["src/x.md"]}), ("kv.scout_blindspots", {"task": "heading"}),
    ("spawn_subagent", {"task": "t", "paths": ["src/x.md"]}), ("spawn_subagent", {"task": "t"}), ("kv.apply_ids", {"action": "mount", "ids": ["src/x.md"]}),
]


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("loaded", [True, False])
def test_a_coding_run_never_gets_it(k: StudioKernel, hide: str, loaded: bool) -> None:
    for name in ("one.md", "src/x.md", "two.md") if loaded else ("one.md",):
        k.mount_file(name)
    HIDE[hide](k)
    for tool, args in READING:
        k.adapter.answers = [says(tool, **args), "done"]
        list(k.run_coding_agent_turn("look around", max_rounds=3, thread_id=k.active_thread_id))
        assert WORD + "-TEXT" not in text_of(k) and WORD + " heading" not in text_of(k), tool
    assert "ONE-TEXT" in text_of(k)
    k.adapter.asked.clear()
    list(k.run_coding_agent_turn("again", max_rounds=1, thread_id=k.active_thread_id))
    assert "one.md" in k.adapter.asked[0] and "src/x.md" not in k.adapter.asked[0].split("### ACTIVE USER REQUEST")[0]  # nor its name


def test_without_hiding_the_run_gets_it(k: StudioKernel) -> None:
    """So the test above can fail."""
    k.adapter.answers = [says("read_file", path="src/x.md"), "done"]
    list(k.run_coding_agent_turn("look around", max_rounds=3))
    assert WORD + "-TEXT" in text_of(k)


@pytest.mark.parametrize("hide", HIDE)
def test_nor_can_it_overwrite_it(k: StudioKernel, hide: str) -> None:
    HIDE[hide](k)
    before = (k.workspace_root / "src/x.md").read_text()
    for auto in (True, False):
        box = CodingToolbox(k, auto_approve_writes=auto)
        assert not box.execute("write_file", {"path": "src/x.md", "content": "no tag any more"})["ok"]
        res = box.execute("edit_file", {"path": "src/x.md", "old_text": f"{WORD}-TEXT", "new_text": "x"})
        assert not res["ok"] and "-TEXT" not in json.dumps(res)
    with pytest.raises(AccessDeniedByGuardrail):
        k.write_file("src/x.md", "x", actor="agent", approval_granted=True)
    assert (k.workspace_root / "src/x.md").read_text() == before
    assert CodingToolbox(k, auto_approve_writes=True).execute("write_file", {"path": "src/new.md", "content": "x"})["ok"]
    if hide != "rule":  # a deny rule stops the person too
        assert k.write_file("src/x.md", "by the person", actor="human")


def test_a_file_that_is_hidden_during_the_run(k: StudioKernel) -> None:
    """The first message of a run is kept from round to round. It is written again without the file."""
    for name in ("one.md", "src/x.md", "two.md"):
        k.mount_file(name)
    k.adapter.answers = [says("list_files", subdir="none"), says("list_files", subdir="none"), "done"]
    n = 0
    for name, _ in k.run_coding_agent_turn("look", max_rounds=4):
        if len(k.adapter.asked) == 1 and not n:
            by_tag(k)
            n = 1
    assert WORD in k.adapter.asked[0] and len(k.adapter.asked) == 3 and WORD not in "".join(k.adapter.asked[1:]) and "one.md" in k.adapter.asked[2]


def test_another_conversation_is_open_than_the_run_works_for(k: StudioKernel) -> None:
    narrow = k.create_thread(title="narrow", horizon_rank=2)["id"]
    k.create_thread(title="wide")
    k.mount_file("src/x.md")
    k.adapter.answers = [says("grep_code", pattern="-TEXT"), "done"]
    list(k.run_coding_agent_turn("look", max_rounds=2, thread_id=narrow))
    assert WORD not in text_of(k) and "ONE-TEXT" in text_of(k)


def test_a_conversation_opened_for_another_mode_keeps_the_horizon(k: StudioKernel) -> None:
    k.create_thread(title="narrow", horizon_rank=2)
    list(k.stream_chat("hello"))
    other = "legacy" if k.threads[k.active_thread_id].get("mode") != "legacy" else "kv_os"
    k.adapter.answers = [says("read_file", path="src/x.md"), "done"]
    done = [p for name, p in k.run_coding_agent_turn("look", max_rounds=2, context_mode=other, thread_id=k.active_thread_id)][-1]
    assert k.threads[done["thread_id"]]["horizon_rank"] == 2 and WORD not in text_of(k)
    assert k.set_context_mode("kv_os" if other == "legacy" else "legacy", thread_id=done["thread_id"])["ok"] and k.threads[k.active_thread_id]["horizon_rank"] == 2


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
@pytest.mark.parametrize("named", [True, False])
def test_the_conversation_is_deleted_during_its_run(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, mode: str, named: bool) -> None:
    """What it could not see is not known any more, so nothing more is sent."""
    k.mount_file("one.md")
    k.mount_file("src/x.md")
    tid = k.create_thread(title="narrow", horizon_rank=2)["id"]
    k.adapter.answers = [says("grep_code", pattern="-TEXT"), says("read_file", path="src/x.md"), "done"]
    with pytest.raises(RuntimeError, match="does not exist any more"):
        for name, _ in k.run_coding_agent_turn("look", max_rounds=4, context_mode=mode, thread_id=tid if named else None):
            if len(k.adapter.asked) == 1 and tid in k.threads:
                k.delete_thread(tid)
    assert len(k.adapter.asked) == 1 and WORD not in text_of(k)


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
def test_a_new_file_does_not_end_a_run_with_a_horizon(k: StudioKernel, mode: str) -> None:
    """It has no place before the horizon, so the agent cannot read it back. The run goes on."""
    k.create_thread(title="narrow", horizon_rank=2)
    k.adapter.answers = [says("write_file", path="src/new.py", content="x = 1"), says("read_file", path="one.md"), "done"]
    out = list(k.run_coding_agent_turn("write", max_rounds=5, context_mode=mode))
    assert out[-1][0] == "done" and len(k.adapter.asked) == 3 and (k.workspace_root / "src/new.py").read_text() == "x = 1"


def test_an_unknown_conversation_sees_nothing(k: StudioKernel) -> None:
    k.mount_file("one.md")
    gone = k.create_thread(title="narrow", horizon_rank=2)["id"]
    k.delete_thread(gone)
    n = len(k.threads)
    for act in (
        lambda: list(k.stream_chat("hello", thread_id=gone)), lambda: list(k.stream_chat("hello", thread_id=gone, incognito=True)),
        lambda: list(k.run_coding_agent_turn("look", thread_id=gone)), lambda: k.run_blindspot_scout(task="t", thread_id=gone),
        lambda: k.run_transient_subagent(task="t", thread_id=gone), lambda: k.model_view(gone),
    ):
        with pytest.raises(RuntimeError, match="does not exist any more"):
            act()
    assert not k.adapter.asked and len(k.threads) == n
    view = k._effective_chat_view(gone)
    (k.workspace_root / "low.md").write_text(page("LOW", chapter=-999))
    assert not k.loaded_files(view) and not k.is_path_visible_in_view("low.md", view)


def test_a_swarm_sees_no_more_than_the_open_conversation(k: StudioKernel) -> None:
    for name in ("one.md", "src/x.md", "two.md"):
        k.mount_file(name)
    k.create_thread(title="narrow", horizon_rank=2)
    k.run_swarm_fanout("q", [{"id": "a", "brick_ids": [b["id"] for b in k.active_bricks if b.get("file")]}])
    assert "ONE" in text_of(k) and WORD not in text_of(k)


READ_IT = [("read_file", {"path": "src/x.md"}), ("grep_code", {"pattern": "-TEXT"}), ("kv.mount_subdoc", {"path": "src/x.md", "start_char": 0, "end_char": 300})]


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
@pytest.mark.parametrize("tool, args", READ_IT)
def test_hidden_after_a_tool_has_read_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, mode: str, tool: str, args: dict) -> None:
    """The answer of a tool is sent again with every later request, so it is left out there, and the run goes on."""
    k.adapter.answers = [says(tool, **args), says("list_files"), "done"]
    real = CodingToolbox._execute

    def execute(self, name, a):
        out = real(self, name, a)
        by_tag(k)
        return out

    monkeypatch.setattr(CodingToolbox, "_execute", execute)
    out = list(k.run_coding_agent_turn("look", max_rounds=5, context_mode=mode))
    assert out[-1][0] == "done" and out[-1][1]["ok"] and len(k.adapter.asked) == 3 and WORD not in text_of(k)
    assert "a file behind it is hidden from models now" in k.adapter.asked[1] and "a file behind it is hidden from models now" in k.adapter.asked[2]
    assert [p["honest_label"] for e, p in out if e == "context_relief" and p.get("action") == "left_out"] == [
        "src/x.md is hidden from models now. The model goes on without what it had read there."]


OUTSIDE = [
    {"path": "/"}, {"path": "/srv/data/a.txt"}, {"path": "../other/x.md"}, {"owner": "o", "repo": "r", "path": ".env.example"}, {"path": "docs/x.md"},
    {"file": "C:\\x\\y.txt"}, {"path": "~/notes.md"}, {"path": "https://example.org/a"},
]


@pytest.mark.parametrize("args", OUTSIDE)
@pytest.mark.parametrize("tool", ["mcp.files.read", "probe_tool"])
def test_a_tool_from_outside_with_a_path_of_its_own(k: StudioKernel, tool: str, args: dict) -> None:
    """MCP and extensions: `path` can be a file of another computer. Nothing was hidden, so the run goes on."""
    class Client:
        def effective_tool_policy(self, *a): return "allow"
        def call_tool(self, sid, name, a): return {"ok": True, "tool": tool, "raw_text": "fine", "summary": "fine", "mutated_paths": []}
        def __getattr__(self, name): return lambda *a, **kw: []

    k.tool_registry.mcp_client = Client()
    k.tool_registry._ext_mgr.tools["probe_tool"] = types.SimpleNamespace(
        name="probe_tool", description="d", schema={}, parameters={}, input_schema={}, source="", handler=lambda **a: "fine",
    )
    k.adapter.answers = [says(tool, **args), "done"]
    out = list(k.run_coding_agent_turn("look", max_rounds=4, auto_approve_writes=True))
    assert [p["ok"] for e, p in out if e == "tool_result"] == [True] and out[-1][0] == "done" and len(k.adapter.asked) == 2


OWN = {
    "delete": [("run_command", {"command": "rm one.md"})],
    "move": [("run_command", {"command": "mv one.md src/moved.md"})],
    "renumber": [("edit_file", {"path": "one.md", "old_text": "chapter: 1", "new_text": "chapter: 9"})],
    "renumber by a command": [("run_command", {"command": "sed -i 's/^chapter.*/chapter: 9/' one.md"})],
}


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("path", ["one.md", "./src/../one.md"])
@pytest.mark.parametrize("what", OWN)
def test_the_agent_itself_moves_what_it_has_read(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, what: str, path: str, locked: bool) -> None:
    """With a horizon the file is then out of sight. Nobody hid it, so its text stays. With a lock that comes later it is left out."""
    k.create_thread(title="narrow", horizon_rank=2)
    k.adapter.answers = [says("read_file", path=path), *(says(n, **a) for n, a in OWN[what]), says("list_files"), "done"]
    real = CodingToolbox.list_files
    if locked:
        monkeypatch.setattr(CodingToolbox, "list_files", lambda self, **a: (rule(k, locked_paths=["one.md"]), real(self, **a))[1])
    out = list(k.run_coding_agent_turn("move it", max_rounds=6, auto_approve_commands=True, auto_approve_writes=True))
    assert out[-1][0] == "done" and all(p["ok"] for e, p in out if e == "tool_result")
    assert len(k.adapter.asked) == 4 and not k.model_may_see("one.md")
    assert "ONE-TEXT" in k.adapter.asked[2] and ("ONE-TEXT" in k.adapter.asked[3]) != locked


def test_somebody_else_renumbers_what_the_agent_has_read(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    k.create_thread(title="narrow", horizon_rank=2)
    k.adapter.answers = [says("read_file", path="one.md"), says("list_files"), "done"]
    real = CodingToolbox.list_files
    monkeypatch.setattr(CodingToolbox, "list_files", lambda self, **a: ((k.workspace_root / "one.md").write_text(page("ONE", chapter=9)), real(self, **a))[1])
    out = list(k.run_coding_agent_turn("look", max_rounds=5))
    assert out[-1][0] == "done" and "ONE-TEXT" in k.adapter.asked[1] and "ONE-TEXT" not in k.adapter.asked[2]


@pytest.mark.parametrize("answers, asked", [(["fine"], "was deleted while the model was answering"), ([says("list_workspace_files"), "fine"], "does not exist any more")])
def test_the_conversation_is_deleted_during_a_chat(k: StudioKernel, answers: list[str], asked: str) -> None:
    k.mount_file("one.md")
    tid = k.create_thread(title="narrow", horizon_rank=2)["id"]
    k.adapter.answers = list(answers)
    with pytest.raises(RuntimeError, match=asked):
        for _ in k.stream_chat("hello", thread_id=tid):
            if k.adapter.asked and tid in k.threads:
                k.delete_thread(tid)
    assert len(k.adapter.asked) == 1 and tid not in k.threads and not k._pinned_generations


@pytest.mark.parametrize("incognito", [True, False])
@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
def test_hidden_after_a_chat_tool_has_read_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, incognito: bool, mode: str) -> None:
    real, on = k.dispatch_tool_call, []

    def dispatch(*a, **kw):
        out = real(*a, **kw)
        if on:
            by_tag(k)
        return out

    monkeypatch.setattr(k, "dispatch_tool_call", dispatch)
    ask = lambda q: list(k.stream_chat(q, incognito=incognito, context_mode=mode))
    k.adapter.answers = [says("read_workspace_file", path="src/x.md"), "fine"]
    ask("look")
    assert WORD + "-TEXT" in k.adapter.asked[1]  # it can be read, and is in the next request
    k.adapter.asked.clear()
    on.append(1)
    k.adapter.answers = [says("read_workspace_file", path="src/x.md"), "fine"]
    try:
        ask("look again")
    except RuntimeError as e:
        assert "Nothing was sent" in str(e)
    by_tag(k)
    n = len(k.adapter.asked)
    ask("and now")  # also the answer of the first time is gone
    assert WORD + "-TEXT" not in "".join(k.adapter.asked[1:]) and len(k.adapter.asked) > n


# --- Buttons ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("loaded", [True, False])
def test_scout_and_helper_buttons(k: StudioKernel, hide: str, loaded: bool) -> None:
    if loaded:
        k.mount_file("src/x.md")
    HIDE[hide](k)
    k.run_blindspot_scout(task=f"{WORD} heading", actor="human")
    k.run_blindspot_scout(task="t", scout_paths=["src/x.md", "one.md"], actor="human")
    k.run_transient_subagent(task="t", paths=["src/x.md", "one.md"], actor="human")
    k.run_transient_subagent(task="t", actor="human")
    sent = text_of(k).replace(f"{WORD} heading", "", 1)  # the task of the first scout
    assert "ONE-TEXT" in sent and WORD + "-TEXT" not in sent and "src/x.md" not in sent


@pytest.mark.parametrize("act", ["scout", "helper"])
def test_a_refused_scout_says_nothing_about_the_file(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, act: str) -> None:
    (k.workspace_root / "hid.py").write_text(f"def secretfun(code='{WORD}'):\n    return 1\n" * 40)
    real = k.send_to_model

    def send(*a, **kw):
        rule(k, locked_paths=["hid.py"])
        return real(*a, **kw)

    monkeypatch.setattr(k, "send_to_model", send)
    res = k.run_blindspot_scout(task="t", scout_paths=["hid.py"]) if act == "scout" else k.run_transient_subagent(task="t", paths=["hid.py"])
    assert not k.adapter.asked and WORD not in json.dumps(res) and "hid.py" not in json.dumps(res)


# --- Right before sending ---------------------------------------------------------------------------


@pytest.mark.parametrize("hide", ["tag", "lock", "rule", "lens"])
@pytest.mark.parametrize("way", ["chat", "coding run"])
def test_hidden_while_the_question_is_put_together(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, hide: str, way: str) -> None:
    for name in ("one.md", "src/x.md", "two.md"):
        k.mount_file(name)
    real, done = k.sync_kv, []

    def sync(*a, **kw):
        out = real(*a, **kw)
        if not done:
            done.append(HIDE[hide](k))
        return out

    monkeypatch.setattr(k, "sync_kv", sync)
    list(k.stream_chat("What is in it?", enable_tools=False) if way == "chat" else k.run_coding_agent_turn("look", max_rounds=1))
    assert done and k.adapter.asked and WORD not in text_of(k) and "ONE-TEXT" in text_of(k)


def test_hidden_again_and_again(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    k.mount_file("src/x.md")
    monkeypatch.setattr(k, "hidden_since", lambda *a: ["src/x.md"])
    with pytest.raises(RuntimeError, match="Nothing was sent"):
        list(k.stream_chat("What is in it?"))
    with pytest.raises(RuntimeError, match="Nothing was sent"):
        list(k.run_coding_agent_turn("look", max_rounds=1))
    assert not k.adapter.asked


def test_send_to_model_looks_once_more(k: StudioKernel) -> None:
    view = k.model_view()
    assert list(k.send_to_model(k.adapter, view, ["src/x.md"], since=k.texts_so_far(), messages=[]))
    by_tag(k)
    with pytest.raises(RuntimeError, match="Nothing was sent"):
        list(k.send_to_model(k.adapter, view, ["src/x.md"], since=k.texts_so_far(), messages=[]))
    assert len(k.adapter.asked) == 1


def test_every_request_leaves_through_the_one_function() -> None:
    known = {
        "kernel.py:send_to_model", "agent_gateway.py", "tutorial_runtime.py",  # texts of their own
        "first_place.py",  # only what the person has typed, never a file
        "arena.py",  # the side without bricks sends files that the person named
        "adapters.py", "llama_adapter.py",
    }
    new = set()
    for p in sorted((Path(kvlink.__file__).parent / "studio").rglob("*.py")):
        for f in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(f, ast.FunctionDef) and not {p.name, f"{p.name}:{f.name}"} & known:
                new |= {f"{p.name}:{f.name}" for c in ast.walk(f) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "stream_completion"}
    assert not new, "use kernel.send_to_model"


# --- The copy for a comparison ----------------------------------------------------------------------


@pytest.mark.parametrize("hide", HIDE)
def test_the_copy_for_a_comparison(k: StudioKernel, hide: str) -> None:
    (k.workspace_root / ".env").write_text(WORD)
    (k.workspace_root / "hid/deep").mkdir(parents=True)
    (k.workspace_root / "hid/deep/a.md").write_text(WORD)
    rule(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": "hid/**", "mode": "deny"}])
    HIDE[hide](k)
    copy = Path(k.coding_ab.clone_dir_a_to_b()["dir_b"])
    names = {p.relative_to(copy).as_posix() for p in copy.rglob("*") if ".git" not in p.parts}
    assert {"one.md", "two.md", "src/plain.md", ".kvstudio/guardrails.json"} <= names and not {"src/x.md", ".env", "hid"} & names
    assert json.loads((copy / ".kvstudio/guardrails.json").read_text())["rules"] == k.guardrails.get_policy()["rules"]
    (copy / "hid").mkdir()
    (copy / "hid/new.md").write_text(WORD)  # the rules hold there too
    lane = k.coding_ab._get_kernel_for_dir(copy)
    assert not lane.model_may_see("hid/new.md") and lane.model_may_see("one.md")
    again = k.coding_ab._copy_for_agents(copy, "second")
    assert (again / "one.md").exists() and not (again / "hid").exists()
