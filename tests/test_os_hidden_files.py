"""What `kvdeck chat` and `kvdeckd` load of files that Guardrails hides: every way in, against every kind of file.

What the person has set in the studio counts here too. Of our own list only key and password files are hidden here. A person
who names a file gets it, unless a deny rule of their own forbids it, or it is one of the few that the chat has never loaded,
such as `.env`. From then on the model may work on it.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.os_core import kvdeckd
from kvlink.os_core.ast_mount import files_in_order
from kvlink.os_core.cli import main, prepare_prompt_with_attachments
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from test_os_brick_fronts import Engine, chat, serve, typed  # noqa: F401

RULES = {
    "version": 1, "default_file_mode": "rw", "locked_paths": ["diary.py"], "deny_tags": ["private"],
    "rules": [{"pattern": "plans/**", "mode": "deny"}, {"pattern": "drafts", "mode": "deny"}],
}
FLOOR = {"rules": [{"pattern": "pay/*.py", "mode": "deny"}]}
# file -> (a model sees it, a person who names it gets it)
KINDS = {
    "open.py": (True, True),
    ".env.example": (True, True),
    "plans/raise.py": (False, False),  # deny rule of the project
    "pay/list.py": (False, False),  # deny rule of the user, for all projects
    "link.py": (False, False),  # leads to plans/raise.py
    "plans/link.py": (False, False),  # leads to open.py
    "drafts/one.py": (False, True),  # the rule names the folder: in the studio, too, a person can open what is in it
    "diary.py": (False, True),  # locked
    "tagged.md": (False, True),  # `private: true` at its top
    "id_rsa": (False, True), ".netrc": (False, True), "secrets/a.py": (True, True), ".envrc": (True, True), ".git/note": (True, True),
    ".env": (False, False), "sub/key.pem": (False, False), ".npmrc": (False, False), ".kv_os/note.py": (False, False), "x.key/a.py": (False, False),
}
LINKS = {"link.py": "plans/raise.py", "plans/link.py": "open.py"}


def word(name: str) -> str:
    name = LINKS.get(name, name)
    return f"zebra_{list(KINDS).index(name) if name in KINDS else zlib.crc32(name.encode())}_word"


def text(name: str) -> str:
    head = "---\nprivate: true\n---\n" if name == "tagged.md" else ""
    return f"{head}def {word(name)}(): return 1\n"


def fill(ws: Path, names: Any = KINDS) -> Path:
    for name in names:
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        if name in LINKS:
            (ws / name).symlink_to(ws / LINKS[name])
        else:
            (ws / name).write_text(text(name))
    return ws


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: Any) -> Path:
    folder = tmp_path / "home"
    (folder / ".config/kvlink").mkdir(parents=True)
    (folder / ".config/kvlink/studio_floor.json").write_text(json.dumps(FLOOR))
    monkeypatch.setenv("HOME", str(folder))
    return folder


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".kvstudio").mkdir(parents=True)
    (root / ".kvstudio/guardrails.json").write_text(json.dumps(RULES))
    return fill(root)


@pytest.fixture
def start(monkeypatch: Any) -> Iterator[Callable[..., Any]]:
    made = []

    def new(folder: Path, **options: Any) -> Any:
        engine, adapter = Engine(), HeliosAdapter(base_url="http://127.0.0.1:9")
        monkeypatch.setattr(adapter, "_post", engine.post)
        rt: Any = KVOSRuntime(folder, adapter, offline=True, enable_time_machine=False, **options)
        rt.engine = engine
        made.append(rt)
        return rt

    yield new
    for rt in made:
        rt.close()


def compiled(rt: Any, name: str) -> bool:
    return word(name) in json.dumps(rt.engine.requests)


def write_into(ws: Path, name: str) -> None:
    with open(ws / name, "a") as f:
        f.write("more = 1\n")


# --- the table ---


def test_a_model_sees_what_it_sees_in_the_studio_and_the_files_of_a_usual_project(ws: Path, start: Any) -> None:
    studio, rt = GuardrailsEngine(ws), start(ws)
    only_here = {"secrets/a.py", ".envrc", ".git/note"}
    for name, (model, _) in KINDS.items():
        assert rt.tools.may_load(name) == model
        assert studio.is_path_visible_to_agent(name) == (model and name not in only_here or name == "tagged.md"), name  # tags are asked by the studio's kernel


def test_a_person_gets_at_least_what_the_studio_gives_them(ws: Path, start: Any) -> None:
    rt = start(ws)
    for name in KINDS:
        try:
            GuardrailsEngine(ws).check_file_access(name, op="mount", actor="human", audit=False)
        except PermissionError:
            continue
        assert rt.tools.may_load(name, person=True) or name == "x.key/a.py", name  # the chat has never loaded that


def in_slot_0(rt: Any, ws: Path, name: str) -> str:
    rt.ensure_t0_anchor()
    return "\n".join(line for line in rt._t0_text.splitlines() if line == f"- {name}")


def tool(call: str, **more: Any) -> Callable[..., str]:
    def way(rt: Any, ws: Path, name: str) -> str:
        res = rt.agent_loop.dispatch_tool(call, {"path": name, **more})
        return name if res["ok"] else ""
    return way


def way_edit(rt: Any, ws: Path, name: str) -> str:
    res = rt.agent_loop.dispatch_tool("edit", {"path": name, "old_text": "return 1", "new_text": "return 2"})
    return name if res["ok"] or "return 2" in (ws / name).read_text() else ""


def way_search(rt: Any, ws: Path, name: str) -> str:
    return "".join(str(h) for h in rt.agent_loop.dispatch_tool("mem.search", {"query": word(name)})["hits"] if h["path"] == name)


def way_model_ast_mount(rt: Any, ws: Path, name: str) -> str:
    res = rt.agent_loop.dispatch_tool("ast.mount", {"query": word(name), "open_tabs": [name], "pinned": [name]})
    return name if name in res["mounted"] else ""


def way_ast_mount(rt: Any, ws: Path, name: str) -> str:
    return name if name in rt.handle_slash_command(f"/ast-mount {word(name)}")["mounted"] else ""


def way_command_changes_it(rt: Any, ws: Path, name: str) -> str:
    res = rt.agent_loop.dispatch_tool("bash", {"command": f"echo more >> {name}"})
    return str(res["refreshed_files"])


def way_command_makes_it(rt: Any, ws: Path, name: str) -> str:
    body = (ws / name).read_text()
    target = ws / LINKS.get(name, name)
    target.unlink()
    os.environ["KV_BODY"] = body
    res = rt.agent_loop.dispatch_tool("bash", {"command": f'printf "%s" "$KV_BODY" > {LINKS.get(name, name)}'})
    return str(res["created_files"])


def way_command_deletes_it(rt: Any, ws: Path, name: str) -> str:
    if name == "tagged.md":
        return ""  # the tag went with the file
    return str(rt.agent_loop.dispatch_tool("bash", {"command": f"rm {name}"})["deleted_files"])


def way_no_way_past_the_last_door(rt: Any, ws: Path, name: str) -> str:
    try:
        rt.mount_file_text(rt.tools.locate(name)[0], (ws / name).read_text())
        return name
    except RuntimeError:
        return ""


def way_switch(rt: Any, ws: Path, name: str) -> str:
    real = rt.tools.locate(name)[0]
    node = rt.session_tree.append_node(kind="turn", kv_manifest={"mounted_bricks": [real]})
    rt.session_tree.append_node(kind="turn", kv_manifest={})
    return str(rt.switch_session(node.node_id)["mounted_bricks"])


def by_daemon(call: Callable[[KVDeckDaemon, Path, str], dict], says_nothing: bool = True) -> Callable[..., str]:
    def way(rt: Any, ws: Path, name: str) -> str:
        res = call(KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9"), ws, name)
        status = res.pop("status")
        assert compiled(rt, name) or not says_nothing or name not in str(res) and word(name) not in str(res)
        return str(status["mounted_bricks"]).strip("[]")
    return way


def pi_beams_back(d: KVDeckDaemon, ws: Path, name: str) -> dict:
    d.handle_beam_save({"label": "one", "paths": [name]})
    d.pattern_buffer._patterns[-1].mounted_bricks = [name]
    write_into(ws, name)
    return d.handle_beam_restore({"pattern": "one"})


MODEL_WAYS: dict[str, Callable[..., str]] = {
    "name in slot 0": in_slot_0, "read": tool("read"), "read without loading": tool("read", mount_to_kv=False), "write": tool("write", content="x = 1\n"), "edit": way_edit,
    "search": way_search, "ast.mount": way_model_ast_mount, "/ast-mount": way_ast_mount,
    "a command changes it": way_command_changes_it, "a command makes it": way_command_makes_it, "a command deletes it": way_command_deletes_it,
    "last door": way_no_way_past_the_last_door, "switch": way_switch,
    "daemon mount": by_daemon(lambda d, ws, n: d.handle_mount({"paths": [n]}), says_nothing=False),
    "Pi reads": by_daemon(lambda d, ws, n: d.handle_tool_before({"tool_name": "read", "input": {"path": n}})),
    "Pi edits": by_daemon(lambda d, ws, n: d.handle_tool_after({"tool_name": "edit", "input": {"path": n}})),
    "Pi beams back": by_daemon(pi_beams_back, says_nothing=False),
}


@pytest.mark.parametrize("way", MODEL_WAYS)
def test_models(tmp_path: Path, ws: Path, start: Any, way: str) -> None:
    got = {}
    for i, name in enumerate(KINDS):
        one = tmp_path / f"p{i}"
        (one / ".kvstudio").mkdir(parents=True)
        (one / ".kvstudio/guardrails.json").write_text(json.dumps(RULES))
        rt = start(fill(one))
        before = (one / name).read_bytes()
        seen = MODEL_WAYS[way](rt, one, name)
        got[name] = bool(seen.strip("[]"))
        if not KINDS[name][0]:
            assert not compiled(rt, name) or name == "plans/link.py", name  # the file behind that link is not hidden
            assert way not in ("write", "edit") or (one / name).read_bytes() == before
    skipped = {".kv_os/note.py", ".git/note"} if way.startswith("a command") else set()  # it never looks in there
    if way in ("name in slot 0", "search", "ast.mount", "/ast-mount"):
        skipped |= {".git/note"}  # nor do these
    if way in ("a command changes it", "a command makes it", "a command deletes it", "last door", "switch", "Pi reads", "Pi edits", "Pi beams back"):
        skipped |= {"plans/link.py", "link.py"}  # these ways know a link only by the file it leads to
    want = {n: model for n, (model, _) in KINDS.items() if n not in skipped}
    assert {n: g for n, g in got.items() if n not in skipped} == want


def by_mount(ws: Path, url: str, name: str) -> str:
    return typed(ws, url, f"/mount {name}")


def by_at(ws: Path, url: str, name: str) -> str:
    return "" if main(["chat", "--workspace", str(ws), "--backend", url, "--no-canary", "-p", f"@{name}", "Well?"], stdin=io.StringIO(), stdout=io.StringIO()) == 0 else "refused\n"


@pytest.mark.parametrize("tier", ["kv_native", "text_api"])
@pytest.mark.parametrize("way", [by_mount, by_at])
def test_a_person_who_names_a_file(ws: Path, serve: Any, capsys: Any, way: Any, tier: str) -> None:  # noqa: F811
    for name, (_, person) in KINDS.items():
        engine, url = serve()
        out = way(ws, url, name) if tier == "kv_native" else chat(
            ws, url, "--tier", tier, *(["--no-tui"] if way is by_mount else ["-p", f"@{name}", "Well?"]), typed=f"/mount {name}\nWell?\n/quit\n" if way is by_mount else "",
        ) if person or way is by_mount else by_at(ws, url, name)
        said = out + capsys.readouterr().err
        sent = json.dumps(engine.requests)
        assert (word(name) in sent or f"LOADED (read one to see its text, unless it stands further below): {name}" in sent) == person, name
        lines = [line for line in said.splitlines() if "is not loaded" in line]
        assert len(lines) == (not person), said
        if not person:
            assert lines[0].removeprefix("kvdeck> ").startswith(f"{name} is not loaded: ") and "Traceback" not in said
            assert engine.chats or way is by_at  # the chat goes on


@pytest.mark.parametrize("name, why", [
    ("plans/raise.py", "the deny rule 'plans/**' in your Guardrails forbids it."), ("pay/list.py", "the deny rule 'pay/*.py' in your Guardrails forbids it."),
    (".env", "KVDeck's own rule '.env' forbids it (passwords, keys). `/settings hide_secret_files off` opens it."),
])
def test_a_refusal_names_the_rule(ws: Path, start: Any, name: str, why: str) -> None:
    for line in (f"/mount {name}", f"/check {name}"):
        assert start(ws).handle_slash_command(line) == {"ok": False, "error": f"{name} is not loaded: {why}"}


def test_our_own_rules_saved_by_the_studio_are_not_rules_of_the_person(ws: Path, start: Any) -> None:
    file = ws / ".kvstudio/guardrails.json"
    saved = GuardrailsEngine(ws).get_policy()
    file.unlink()
    file.write_text(json.dumps({**GuardrailsEngine(ws).get_policy(), "locked_paths": saved["locked_paths"]}))
    (ws / "notes/ending_spoilers").mkdir(parents=True)
    (ws / "notes/ending_spoilers/a.md").write_text("The butler.")
    for name in ("secrets/a.py", "notes/ending_spoilers/a.md", "tagged.md"):
        assert start(ws).agent_loop.dispatch_tool("read", {"path": name})["ok"]


def test_the_same_pattern_written_by_the_person_is_theirs(ws: Path, start: Any) -> None:
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"rules": [{"pattern": "**/secrets/**", "mode": "deny"}]}))
    assert "the deny rule '**/secrets/**'" in start(ws).handle_slash_command("/mount secrets/a.py")["error"]


def test_a_project_where_everything_is_denied_but_some_folders(ws: Path, start: Any) -> None:
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"default_file_mode": "deny", "rules": [{"pattern": "src/**", "mode": "rw"}]}))
    fill_one = ws / "src/a.py"
    fill_one.parent.mkdir()
    fill_one.write_text("a = 1\n")
    rt = start(ws)
    assert rt.handle_slash_command("/mount src/a.py")["ok"]
    assert rt.handle_slash_command("/mount open.py")["error"] == "open.py is not loaded: your Guardrails deny every file that no rule allows."


# --- what the yes of the person covers ---


def test_a_hidden_file_that_the_person_loaded_belongs_to_the_talk(ws: Path, start: Any) -> None:
    rt = start(ws)
    rt.handle_slash_command("/mount diary.py")
    res = rt.agent_loop.dispatch_tool("bash", {"command": "echo 'def fresh_word(): pass' | tee -a diary.py id_rsa"})
    assert res["refreshed_files"] == ["diary.py"]
    assert "fresh_word" in rt.engine.extracts[-1]["body_text"] and rt._mounted == ["diary.py"]
    for name, args in (("read", {}), ("edit", {"old_text": "return 1", "new_text": "x"}), ("write", {"content": "y = 1\n"})):
        assert rt.agent_loop.dispatch_tool(name, {"path": "diary.py", **args})["ok"], name
        assert not rt.agent_loop.dispatch_tool(name, {"path": "id_rsa", **args})["ok"]  # the yes is for that file only
    assert (ws / "diary.py").read_text() == "y = 1\n"
    assert not start(ws).agent_loop.dispatch_tool("read", {"path": "diary.py"})["ok"]  # another chat starts without it


def test_a_hidden_file_of_the_command_line_belongs_to_the_talk(ws: Path, start: Any) -> None:
    rt = start(ws)
    prepare_prompt_with_attachments(rt, ["diary.py"], "Change it")
    assert rt.agent_loop.dispatch_tool("edit", {"path": "diary.py", "old_text": "return 1", "new_text": "return 2"})["ok"]


def test_a_deny_rule_ends_the_yes(ws: Path, start: Any) -> None:
    rt = start(ws)
    rt.handle_slash_command("/mount diary.py")
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "rules": [{"pattern": "diary.py", "mode": "deny"}]}))
    assert not rt.agent_loop.dispatch_tool("read", {"path": "diary.py"})["ok"]


def test_a_named_file_in_a_hidden_folder_is_found(ws: Path, start: Any) -> None:
    rt = start(ws)
    assert not way_search(rt, ws, "drafts/one.py")
    rt.handle_slash_command("/mount drafts/one.py")
    assert way_search(rt, ws, "drafts/one.py")


def test_a_lock_holds_for_a_file_that_was_loaded_before_it(ws: Path, start: Any) -> None:
    rt = start(ws)
    rt.handle_slash_command("/mount open.py")
    node = rt.bookmark_session("one").node_id
    rt.yoink_brick("open.py")
    rt.bookmark_session("two")
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["open.py"]}))
    assert rt.agent_loop.dispatch_tool("bash", {"command": "echo 'x = 1' >> open.py"})["refreshed_files"] == []
    assert not rt.agent_loop.dispatch_tool("kv.reload", {"path": "open.py"})["ok"] and rt._mounted == []
    res = rt.switch_session(node)
    assert res["mounted_bricks"] == [] and "/mount open.py loads it" in res["not_loaded"][0]


# --- a project of somebody who has set nothing, and the time it takes ---


@pytest.fixture
def plain(tmp_path: Path, home: Path) -> Path:
    (home / ".config/kvlink/studio_floor.json").unlink()
    (tmp_path / "plain").mkdir()
    return fill(tmp_path / "plain", ["src/secrets/manager.py", ".envrc", ".yarnrc.yml", ".docker/config.json", "tagged.md", "id_rsa", ".env", ".env.example"])


def test_without_rules_only_keys_and_passwords_are_hidden(plain: Path, start: Any) -> None:
    (plain / "note.md").write_text("---\ntags: [secret]\n---\n")
    rt = start(plain)
    seen = {n for n in list(files_in_order(plain, lambda f: f != ".kv_os")) if rt.agent_loop.dispatch_tool("read", {"path": n})["ok"]}
    assert seen == {"src/secrets/manager.py", ".envrc", ".yarnrc.yml", ".docker/config.json", "tagged.md", "note.md", ".env.example"}
    rt.ensure_t0_anchor()
    assert {line[2:] for line in rt._t0_text.splitlines() if line.startswith("- ")} >= seen


@pytest.mark.parametrize("where", ["project", "user"])
@pytest.mark.parametrize("tags, hidden", [(["secret", "private"], False), (["private", "spoiler"], True), (["spoiler"], False), ("private", True)])
def test_which_tag_lists_are_those_of_the_person(plain: Path, home: Path, start: Any, where: str, tags: Any, hidden: bool) -> None:
    file = plain / ".kvstudio/guardrails.json" if where == "project" else home / ".config/kvlink/studio_floor.json"
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps({"deny_tags": tags}))
    assert start(plain).tools.may_load("tagged.md") == (not hidden)


def test_a_path_that_the_person_made_unchangeable(plain: Path, start: Any) -> None:
    rt = start(plain)
    rt.rules.add_hiding({"immutable_paths": ["src/**"]})
    assert not rt.tools.may_load("src/secrets/manager.py")


def test_a_file_that_is_linked_from_outside(plain: Path, start: Any) -> None:
    out = plain.parent / "out"
    out.mkdir()
    (out / "shared.py").write_text("def shared_word(): return 1\n")
    (out / "id_rsa").write_text("def key_word(): return 1\n")
    (plain / "shared.py").symlink_to(out / "shared.py")
    (plain / "harmless.py").symlink_to(out / "id_rsa")
    rt = start(plain)
    rt.ensure_t0_anchor()
    assert "\n- shared.py" in rt._t0_text and "harmless.py" not in rt._t0_text
    assert "shared.py" in rt.handle_slash_command("/ast-mount shared_word")["mounted"]
    assert "harmless.py" not in rt.handle_slash_command("/ast-mount key_word")["mounted"]
    node = rt.bookmark_session("one").node_id
    rt.yoink_brick("shared.py")
    rt.bookmark_session("two")
    assert "shared.py" in rt.switch_session(node)["mounted_bricks"]


def test_a_tag_counts_however_the_path_is_written(ws: Path, start: Any) -> None:
    assert not start(ws).agent_loop.dispatch_tool("read", {"path": "nowhere/../tagged.md"})["ok"]


def test_a_rule_that_leads_through_a_link_follows_the_link(plain: Path, start: Any) -> None:
    (plain / "one.py").write_text("x = 1\n")
    (plain / "alias").symlink_to(plain / "one.py")
    (plain / ".kvstudio").mkdir()
    (plain / ".kvstudio/guardrails.json").write_text(json.dumps({"locked_paths": ["alias"]}))
    rt = start(plain)
    assert not rt.tools.may_load("one.py")
    time.sleep(0.06)
    assert not rt.tools.may_load("one.py")
    (plain / "alias").unlink()
    (plain / "alias").symlink_to(plain / "tagged.md")
    assert not rt.tools.may_load("tagged.md")


def test_the_same_files_in_the_same_order(tmp_path: Path) -> None:
    for name in ("a.py", "a/z.py", "a/b/c.py", "a-b/x.py", "B/y.py", ".hid/x.py", "shut/n.py", "é.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    (tmp_path / "link").symlink_to(tmp_path / "a")
    (tmp_path / "l.py").symlink_to(tmp_path / "a.py")
    (tmp_path / "gone.py").symlink_to(tmp_path / "none")
    old = [p.relative_to(tmp_path).as_posix() for p in sorted(tmp_path.rglob("*")) if p.is_file()]
    assert list(files_in_order(tmp_path, lambda _f: True)) == old
    assert list(files_in_order(tmp_path, lambda f: f != "shut")) == [n for n in old if n != "shut/n.py"]


def test_an_answer_is_kept_until_the_rules_or_the_file_change(ws: Path, start: Any, monkeypatch: Any) -> None:
    past = 1_600_000_000
    rt, asked = start(ws), []
    real = GuardrailsEngine._hides_now
    monkeypatch.setattr(GuardrailsEngine, "_hides_now", lambda self, path, own: (asked.append(path), real(self, path, own))[1])
    time.sleep(0.06)  # a file that was changed just now may change again within the same tick
    for _ in range(3):
        rt.ast_index.sync()
    assert asked and len(asked) == len(set(asked))
    assert not {n for n in asked if n.startswith("drafts/")}  # hidden as a whole: nobody looked into it
    (ws / "open.py").write_text("---\ntags: private\n---\n")
    os.utime(ws / "open.py", (past, past))
    assert not rt.tools.may_load("open.py")
    (ws / "drafts.py").write_text("x = 1\n")
    assert rt.tools.may_load("drafts.py") and "drafts.py" not in rt.rules._own.answers  # it may change again within this tick
    time.sleep(0.06)
    assert rt.tools.may_load("drafts.py") and "drafts.py" in rt.rules._own.answers
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["secrets"]}))
    assert not rt.tools.may_load("secrets/a.py")


def test_the_yes_goes_along_with_a_saved_chat(ws: Path, start: Any) -> None:
    rt = start(ws)
    rt.handle_slash_command("/mount diary.py")
    node = rt.bookmark_session("one").node_id
    assert rt.kv_manifest()["named_by_person"] == ["diary.py"]
    rt.yoink_brick("diary.py", keep_in_ram=False)
    rt.bookmark_session("two")
    rt.close()
    again = start(ws)  # continued in a new process, with a server that knows no bricks
    assert again.switch_session(node)["mounted_bricks"] == ["diary.py"] and compiled(again, "diary.py")


def test_a_rule_made_while_the_chat_runs(ws: Path, start: Any) -> None:
    rt = start(ws)
    rt.agent_loop.dispatch_tool("read", {"path": "open.py"})
    node = rt.bookmark_session("one").node_id
    rt.agent_loop.dispatch_tool("mem.search", {"query": word("open.py")})
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["open.py"]}))
    sent = len(rt.engine.extracts)
    assert not way_search(rt, ws, "open.py")
    assert rt.agent_loop.dispatch_tool("bash", {"command": "echo 'x = 1' >> open.py"})["refreshed_files"] == []
    res = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9").handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})
    assert res["refreshed_paths"] == [] and res["declarative_notice"] is None
    assert not rt.agent_loop.dispatch_tool("read", {"path": "open.py"})["ok"] and len(rt.engine.extracts) == sent
    rt.yoink_brick("open.py", keep_in_ram=False)
    rt._ram_handles.clear()
    out = rt.handle_slash_command(f"/switch {node}")["output"]
    assert "open.py is not loaded: your Guardrails or KVDeck's own list hide it from models. /mount open.py loads it." in out
    assert rt.handle_slash_command("/mount open.py")["ok"]


def test_a_model_hears_the_same_of_a_hidden_and_a_missing_file(ws: Path, start: Any) -> None:
    rt = start(ws)
    for path in ("plans/raise.py", "plans/none.py", "none.py", "./diary.py", "link.py"):
        assert rt.agent_loop.dispatch_tool("read", {"path": path})["error"] == f"Workspace file not found: {path.removeprefix('./')}"
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    for path in ("plans/raise.py", "none.py", "link.py"):
        assert d.handle_mount({"paths": [path]})["error"] == f"File not found: {path}"


# --- files that the program looks up itself ---


def test_instructions_and_skills(ws: Path, start: Any) -> None:
    for name in (".kv_os/skills/good", ".kv_os/skills/shut", ".kv_os/skills/never"):
        (ws / name).mkdir(parents=True)
        (ws / name / "SKILL.md").write_text(f"---\ndescription: about {name[-5:]}\n---\nBODY")
    (ws / ".kv_os/prompts").mkdir()
    (ws / ".kv_os/prompts/never.md").write_text("PROMPT")
    (ws / "AGENTS.md").write_text("AGENTS_WORD")
    (ws.parent / "outside.md").write_text("CLAUDE_WORD")
    (ws / "CLAUDE.md").symlink_to(ws.parent / "outside.md")
    rt = start(ws)
    rt.ensure_t0_anchor()
    assert all(w in rt._t0_text for w in ("AGENTS_WORD", "CLAUDE_WORD", "`good`", "`shut`", "`never`"))
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({
        "default_file_mode": "rw", "locked_paths": ["AGENTS.md", ".kv_os/skills/shut"],
        "rules": [{"pattern": p, "mode": "deny"} for p in (".kv_os/skills/never/**", ".kv_os/prompts/never.md", "CLAUDE.md")],
    }))
    rt = start(ws)
    rt.ensure_t0_anchor()
    sent = json.dumps(rt.engine.requests) + rt.build_two_plane_prompt("Well?").t0_prefix_text
    assert "`good`" in sent and not [w for w in ("AGENTS_WORD", "CLAUDE_WORD", "AGENTS.md", "`shut`", "`never`") if w in sent]
    assert rt.handle_slash_command("/skill:shut")["output"] == "BODY"
    assert "is not loaded: the deny rule" in rt.handle_slash_command("/skill:never")["error"]
    assert "is not loaded: the deny rule" in rt.handle_slash_command("/never")["error"]


def test_the_check(ws: Path, start: Any, monkeypatch: Any) -> None:
    asked: list[str] = []
    real = kvdeckd.run_blind_red_team_check
    monkeypatch.setattr(kvdeckd, "run_blind_red_team_check", lambda spec, artifact, **k: (asked.append(artifact), real(spec, artifact, **k))[1])
    rt = start(ws)
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    assert rt.handle_slash_command("/check secrets/a.py")["ok"]
    assert "verdict" in d.handle_check({"target": "secrets/a.py"}) and word("secrets/a.py") in asked.pop()
    assert "the deny rule 'plans/**'" in d.handle_check({"target": "plans/raise.py"})["error"]
    assert not asked


@pytest.mark.parametrize("folder", [".", "sub"])
@pytest.mark.parametrize("staged", [False, True])
def test_the_check_of_all_changes_leaves_hidden_files_out(tmp_path: Path, start: Any, folder: str, staged: bool) -> None:
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path / "repo", check=True, capture_output=True)  # noqa: E731
    ws = tmp_path / "repo" / folder
    (ws / ".kvstudio").mkdir(parents=True)
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps(RULES))
    names = ["open.py", "plans/raise.py", "diary.py", "id_rsa", "tagged.md"]
    fill(ws, names)
    (tmp_path / "repo/top.py").write_text("top_word = 1\n")
    git("init", "-q")
    git("add", "-Af")
    git("commit", "-qm", "one")
    for name in names:
        write_into(ws, name)
    (tmp_path / "repo/top.py").write_text("top_word = 2\n")
    if staged:
        git("add", "-Af")
    diff, label = KVDeckDaemon(start(ws), port=0, backend_url="http://127.0.0.1:9")._read_workspace_git_diff()
    assert label == ("git_diff_cached" if staged else "git_diff")
    assert word("open.py") in diff and "top_word" in diff
    assert not [n for n in names[1:] if n in diff or word(n) in diff]


def test_the_oracle_hears_nothing_of_hidden_files(ws: Path, start: Any) -> None:
    asked: list[str] = []
    rt = start(ws, oracle_fn=lambda *a, **k: (asked.append(str((a, k))), "Yes.")[1])
    for name in ("open.py", "plans/raise.py", "id_rsa"):
        rt.agent_loop.dispatch_tool("read", {"path": name})
        rt.tools.bash(f"echo 'def another_{word(name)}(): pass' >> {name}")
    assert rt.agent_loop.dispatch_tool("consult_oracle", {"question": "What now?"})["ok"]
    assert "open.py" in asked[0] and not [n for n in ("plans/raise.py", "id_rsa") if n in asked[0] or word(n) in asked[0]]


# --- snapshots of the daemon ---


def test_beam_back_restores_a_hidden_file_and_does_not_name_it(ws: Path, start: Any) -> None:
    rt = start(ws)
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    before = {n: (ws / n).read_bytes() for n in ("open.py", "plans/raise.py", "diary.py")}
    for name in ("open.py", "plans/raise.py"):
        d.handle_tool_before({"tool_name": "read", "input": {"path": name}})
    d.handle_beam_save({"label": "one"})
    for name in before:
        write_into(ws, name)
        d.handle_tool_after({"tool_name": "edit", "input": {"path": name}})
    res = d.handle_beam_restore({"pattern": "one"})
    assert (ws / "open.py").read_bytes() == before["open.py"] and (ws / "plans/raise.py").read_bytes() == before["plans/raise.py"]
    assert (ws / "diary.py").exists()  # no snapshot knows it, and nobody may take the person's file away
    assert res["scar_recorded"] and "open.py" in rt._render_scars_text() and "plans" not in rt._render_scars_text()


def test_the_next_turn_of_pi_names_no_hidden_file(ws: Path, start: Any) -> None:
    d = KVDeckDaemon(start(ws), port=0, backend_url="http://127.0.0.1:9")
    for name in KINDS:
        d.handle_tool_before({"tool_name": "read", "input": {"path": name}})
        write_into(ws, name)
        d.handle_tool_after({"tool_name": "write", "input": {"path": name, "content": "x"}})
    d.handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})
    turn = d.handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}], "user_text": "Well?"})
    turn.pop("status")
    assert "open.py" in str(turn)
    assert not [n for n, (model, _) in KINDS.items() if not model and n != ".env" and n in str(turn)]


# --- a damaged rules file, and a project without rules ---


def test_a_damaged_rules_file(ws: Path, start: Any, serve: Any, capsys: Any) -> None:  # noqa: F811
    (ws / ".kvstudio/guardrails.json").write_text("{ not json")
    engine, url = serve()
    typed(ws, url, "/mount secrets/a.py", "/mount .env")
    err = capsys.readouterr().err
    assert err.count("are damaged, so models see no files") == 1 and len(err.strip().splitlines()) == 1
    assert "(empty workspace)" in str(engine.requests) and word("secrets/a.py") in str(engine.requests)
    assert not start(ws).tools.may_load("open.py")


def test_words_in_the_rules_file_that_nobody_knows_do_not_get_into_the_answer(ws: Path, serve: Any, capsys: Any) -> None:  # noqa: F811
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "colour": "red"}))
    _, url = serve()
    out = chat(ws, url, "--mode", "json", "Well?")
    got = capsys.readouterr()
    assert "colour" in got.err and "colour" not in got.out + out


@pytest.mark.parametrize("tier", ["kv_native", "text_api"])
def test_a_project_without_hidden_files_sends_what_it_sent(tmp_path: Path, serve: Any, monkeypatch: Any, tier: str) -> None:  # noqa: F811
    sent = []
    for asked in (True, False):
        if not asked:
            for name, nothing in (("hides_from_models", False), ("person_hides", False), ("refuses_by_name", ""), ("person_forbids", "")):
                monkeypatch.setattr(GuardrailsEngine, name, lambda self, path, nothing=nothing: nothing)
        ws = tmp_path / str(asked) / "ws"
        ws.mkdir(parents=True)
        for name in ("a.py", "b.py", "docs/c.md", ".gitignore"):
            (ws / name).parent.mkdir(exist_ok=True)
            (ws / name).write_text(f"# {name}\nvalue = 1\n")
        (ws / "AGENTS.md").write_text("Be brief.")
        engine, url = serve()
        engine.script = [[("read", {"path": "a.py"})], [("edit", {"path": "a.py", "old_text": "1", "new_text": "2"})], [("bash", {"command": "echo 1 > n.py"})], None]
        chat(ws, url, "--no-tui", "--tier", tier, typed="/mount b.py\n/ast-mount value\nWell?\n/quit\n")
        text = re.sub(r"kvdeck-[0-9a-f]{12}", "its own name", json.dumps(engine.requests).replace(str(ws), "WS"))  # every answer has one at the server
        text = re.sub(r'(message_boundaries": \[\d+), \d+', r"\1", text)  # the second place lies behind the times of the tools
        sent.append(re.sub(r'ms\\": [\d.]+', "ms", text))
    assert sent[0] == sent[1] and "b.py" in sent[0]


# --- ways that few people use ---


def test_an_agent_in_a_folder_of_its_own_gets_no_hidden_files(ws: Path, start: Any) -> None:
    from kvlink.os_core.pi_agent_orchestrator import PiKVOSv3Orchestrator

    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    rt = start(ws)
    orch = PiKVOSv3Orchestrator(ws, initial_sources={n: text(n) for n in ("open.py", "plans/raise.py", "diary.py")}, mutable_paths={"open.py"})
    orch.attach_runtime(rt)
    lane = Engine()
    adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
    adapter._post = lane.post  # type: ignore[method-assign]
    steps = [[{"type": "tool_calls", "tool_calls": [
        {"id": "1", "name": "bash", "arguments": {"command": "cat */* * 2>/dev/null; echo 'x = 1' >> open.py; mkdir -p plans; echo mine > plans/raise.py"}},
    ]}, {"type": "done"}], [{"type": "content", "delta": "Done."}, {"type": "done"}]]
    adapter.stream_completion = lambda **k: iter(steps.pop(0))  # type: ignore[method-assign]
    res = orch.run_isolated_lane("one", "Well?", adapter=adapter)
    assert res["edited_paths"] == ["open.py"] and res["promoted"]
    assert word("open.py") in json.dumps(lane.requests) and word("plans/raise.py") not in json.dumps(lane.requests)
    assert (ws / "plans/raise.py").read_text() == text("plans/raise.py") and (ws / "diary.py").exists()


def test_files_that_a_test_run_used_are_named_only_if_they_are_not_hidden(ws: Path, start: Any, monkeypatch: Any) -> None:
    rt = start(ws, enable_pytest_memo=True)
    used = {"exit_code": 0, "stdout": "1 passed", "stderr": "", "footprint_files": ["open.py", "plans/raise.py", "id_rsa"], "cache_key": "k"}
    memo = rt.tools.pytest_memoizer
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    for hit in (used, None):
        monkeypatch.setattr(memo, "try_lookup", lambda parsed, hit=hit: hit)
        monkeypatch.setattr(memo, "run_and_record", lambda *a, **k: used)
        call = {"command": "python3 -m pytest open.py"}
        assert rt.agent_loop.dispatch_tool("bash", call)["footprint_files"] == ["open.py"]
        assert d.handle_tool_before({"tool_name": "bash", "input": call, "execute_on_miss": True})["result"]["footprint_files"] == ["open.py"]


def test_pi_is_told_of_a_damaged_rules_file_by_the_launcher(ws: Path, monkeypatch: Any, capsys: Any) -> None:
    from kvlink.os_core import cli

    (ws / ".kvstudio/guardrails.json").write_text("{ not json")
    ran = []
    monkeypatch.setattr(cli, "_probe_loopback_json", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **k: (ran.append(cmd), subprocess.CompletedProcess(cmd, 0))[1])
    monkeypatch.setattr(cli.shutil, "which", lambda *a, **k: "/bin/true")
    assert cli.run_pi_launcher(["--workspace", str(ws), "--backend", "http://127.0.0.1:9", "--no-canary"], stdout=io.StringIO()) == 0
    assert ran and capsys.readouterr().err.count("are damaged, so models see no files") == 1


@pytest.mark.parametrize("how", ["read", "/ast-mount"])
@pytest.mark.parametrize("then", ["chat", "Pi"])
def test_a_file_that_is_hidden_while_it_is_loaded(ws: Path, start: Any, how: str, then: str) -> None:
    """It leaves with the next question, with its name and its lines in the text before the files, and the person hears why."""
    (ws / "help.py").write_text("def helps_a_lot(z):\n    return z * 4242\n")
    rt = start(ws)
    if how == "read":
        for name in ("open.py", "help.py"):
            assert rt.agent_loop.dispatch_tool("read", {"path": name})["ok"]
    else:
        rt.handle_slash_command(f"/ast-mount helps_a_lot {word('open.py')} --budget 60000")
    assert {"open.py", "help.py"} <= {m.partition("::")[0] for m in rt._mounted}
    now = lambda: "".join(str(rt.engine.held.get(i)) for i in rt._active_engine_ids())
    assert word("open.py") in now()
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["open.py"]}))
    if then == "chat":
        with contextlib.suppress(OSError):
            list(rt.run_turn("Well?"))
    else:
        KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9").handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}]})
    assert [m.partition("::")[0] for m in rt._mounted] == ["help.py"] and "4242" in now()
    assert word("open.py") not in now() and "open.py" not in now() + rt._t0_text and "open.py" not in str(rt._pending_notices)
    assert "help.py" in rt._t0_text and ("only some of the files" in rt._t0_text) == (how == "/ast-mount")


def test_the_name_of_a_parked_file_that_is_hidden_since(ws: Path, start: Any) -> None:
    rt = start(ws)
    assert rt.agent_loop.dispatch_tool("read", {"path": "open.py"})["ok"]
    rt.yoink_brick("open.py")
    daemon = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    said = lambda: str(daemon.handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}]})) + str(rt.build_two_plane_prompt("Well?"))
    table = lambda text: [line for line in text.replace("\\n", "\n").split("\n") if line.startswith("PUT AWAY")]  # the daemon's and the chat's
    assert len(table(said())) == 2 and all("open.py" in line for line in table(said()))
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["open.py"]}))
    assert "WHAT IS LOADED NOW" in said() and not table(said())


def test_a_file_with_a_new_name_is_not_added_to_the_text_before_the_files(ws: Path, start: Any) -> None:
    """It could be the hidden one. With /ast-mount too, where that text had lines and becomes a list."""
    (ws / "help.py").write_text("def helps_a_lot(z):\n    return z * 4242\n")
    rt = start(ws)
    rt.handle_slash_command(f"/ast-mount helps_a_lot {word('open.py')} --budget 60000")
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({**RULES, "locked_paths": ["open.py"]}))
    (ws / "open.py").rename(ws / "delta.py")
    with contextlib.suppress(OSError):
        list(rt.run_turn("Well?"))
    assert "help.py" in rt._t0_text and "open.py" not in rt._t0_text and "delta.py" not in rt._t0_text
    assert word("open.py") not in "".join(str(rt.engine.held.get(i)) for i in rt._active_engine_ids())
