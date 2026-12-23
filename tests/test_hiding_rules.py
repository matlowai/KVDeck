"""Rules, locks and tags are read generously, and never fail in silence. CPU only, with the pretended models of the test beside it."""
from __future__ import annotations

import json
import os
import random
import shutil
import stat
import unicodedata
from pathlib import Path

import pytest

from kvlink.studio.file_tags import head_of, tags_of, without_effect
from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine, HiddenNames
from kvlink.studio.kernel import CallerView, StudioKernel
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer

from test_hidden_from_models import PAD, WORD, by_tag, k, rule, text_of  # noqa: F401

LONG = "".join(f"note{i}: some long words about this file\n" for i in range(130))
HIDDEN = [
    "tags: [private]", "tags: private", "tags:\n  - private", "tags:\n- draft\n- private", "tags: private, draft", "tags: [Private]", 'tags: ["#private"]', "tags: #private",
    "tags: [private] # not for the model", "tags:\n  - private  # comment", "tags: private draft", "tags: [draft,\n  private]", "tags: [\n  draft,\n  'private'\n]",
    "tag: private", "Tags: private", '"tags": private', "private: true", "private: Yes", "tags: private/diary", "tags:\n\n  # why\n  - private", "tags:\n  draft\n  private",
    LONG + "tags: [private]", "title: a: b\ntags: [draft]\ntag: private",
]
OPEN = ["tags: [draft]", "tags: [draft] # not private", "title: my private notes", "private: false", "tags: []", "tags: [not-private]", "tags: [private school]"]


@pytest.mark.parametrize("head", HIDDEN)
@pytest.mark.parametrize("ends", ["\n", "\r\n"])
def test_ways_to_write_the_tag(head: str, ends: str) -> None:
    for before in ("", "\ufeff", "\n", "\ufeff\n  \n"):
        assert "private" in tags_of((f"{before}---\n{head}\n---\ntext\n").replace("\n", ends))
    assert not tags_of(f"some text\n---\n{head}\n---\n") and not tags_of(f"---\n{head}\n")


@pytest.mark.parametrize("head", OPEN)
def test_what_is_no_tag(head: str) -> None:
    assert "private" not in tags_of(f"---\n{head}\n---\ntext\n")


def test_random_heads_never_break_it() -> None:
    rnd = random.Random(3)
    bits = ["---", "\n", "tags", ":", " ", "[", "]", "-", "private", "#", ",", "'", '"', "\ufeff", "\r\n", "...", "true", "/", "\x00", "é"]
    for _ in range(3000):
        text = "".join(rnd.choice(bits) for _ in range(rnd.randrange(40)))
        tags_of(text), without_effect(text, ["private"]), head_of(text)


@pytest.mark.parametrize("name", ["n.md", "n.txt", "n.py", "n.json", "n.yaml", "n.html", "n.rst", "n.org", "NOTES"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_in_every_kind_of_file(k: StudioKernel, name: str, when: str) -> None:
    p, head = k.workspace_root / name, "---\ntags: private, draft\n---\n"
    p.write_text((head if when == "before" else "") + f"{WORD}-TEXT\n{PAD}")
    k.mount_file("one.md")
    k.mount_file(name)
    p.write_text(head + f"{WORD}-TEXT\n{PAD}")
    list(k.stream_chat("What is in it?"))
    assert "ONE-TEXT" in text_of(k) and WORD not in text_of(k)
    assert not k.model_may_see(name) and name not in [f["path"] for f in k.list_files()]


def test_a_tag_is_seen_at_once_also_with_the_same_length(k: StudioKernel) -> None:
    p = k.workspace_root / "a.py"
    p.write_text("---\ntags: publish\n---\n")
    assert k.model_may_see("a.py")
    at = p.stat()
    p.write_text("---\ntags: private\n---\n")
    os.utime(p, ns=(at.st_atime_ns, at.st_mtime_ns))
    assert not k.model_may_see("a.py")


@pytest.mark.parametrize("text", ["---\ntags: [private]\nno end\n" + PAD, "# tags: [private]\n" + PAD, "text\n---\ntags: private\n---\n", "---\nvisibility: private\n---\n" + PAD])
def test_the_person_is_told_when_it_has_no_effect(k: StudioKernel, text: str) -> None:
    (k.workspace_root / "n.py").write_text(text)
    res = k.mount_file("n.py")
    assert 'says "private"' in res["notice"] and "tags: [private]" in res["notice"] and k.model_may_see("n.py")
    assert "notice" not in k.mount_file("one.md")


# --- Rules ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["src", "src/", "./src", "/src/", "src/**", "src/*"])
def test_a_folder_means_everything_in_it(k: StudioKernel, name: str) -> None:
    (k.workspace_root / "src/a/b").mkdir(parents=True)
    (k.workspace_root / "src/a/b/c.md").write_text("x")
    for how in ({"locked_paths": [name]}, {"locked_paths": name}, {"rules": [{"pattern": name, "mode": "deny"}]}, {"rules": {"pattern": name, "mode": "deny"}}):
        rule(k, locked_paths=[], rules=[])
        assert k.model_may_see("src/a/b/c.md")
        rule(k, **how)
        assert not k.model_may_see("src/a/b/c.md") and not k.model_may_see("src/x.md") and k.model_may_see("one.md")
    hidden = lambda pattern, name: name in HiddenNames(k.workspace_root, [pattern])
    assert not hidden("src", "src2/x") and not hidden("a.md", "b/a.md") and hidden("**/secrets", "x/secrets/y/z")


def test_a_lock_on_a_link_and_on_a_second_name(k: StudioKernel) -> None:
    ws = k.workspace_root
    (ws / "link.md").symlink_to(ws / "one.md")
    (ws / "folder").symlink_to(ws / "src")
    os.link(ws / "two.md", ws / "hard.md")
    rule(k, locked_paths=["link.md", "folder", "two.md"])
    for name in ("link.md", "one.md", "folder/x.md", "src/x.md", "two.md", "hard.md"):
        assert not k.model_may_see(name), name
    (ws / "free.md").write_text("x")
    assert k.model_may_see("free.md")


BROKEN = ['{"locked_paths": ["one.md"]', "", "[]", '{"locked_paths": 5}', '{"rules": [{"pattern": "one.md"}]}', '{"rules": [{"pattern": "one.md", "mode": "hide"}]}', "\x00\x01"]


@pytest.mark.parametrize("text", BROKEN)
@pytest.mark.parametrize("which", ["folder", "floor"])
@pytest.mark.parametrize("when", ["at the start", "later"])
def test_broken_rules_open_nothing(tmp_path: Path, k: StudioKernel, text: str, which: str, when: str) -> None:
    path = k.guardrails.policy_path if which == "folder" else k.guardrails.floor_path
    path.parent.mkdir(exist_ok=True)
    rule(k, locked_paths=["two.md"])
    if when == "at the start":
        path.write_text(text)
        g = GuardrailsEngine(k.workspace_root, audit_path=tmp_path / "b.jsonl", floor_path=k.guardrails.floor_path)
        k.guardrails = g
    else:
        path.write_text(text)
    assert str(path) in k.guardrails.damage() and k.guardrails.get_summary()["damage"]
    assert not k.model_may_see("two.md")
    if when == "at the start":  # nobody knows what they hide
        assert not k.model_may_see("one.md") and not k.list_files(actor="agent")
        with pytest.raises(AccessDeniedByGuardrail, match="damaged"):
            k.read_for_model("one.md")
    else:  # those from before go on
        assert k.model_may_see("one.md")
    assert k.read_file("one.md", actor="human")["content"]  # the person goes on
    list(k.stream_chat("hello"))
    assert len(k.adapter.asked) == 1 and "two.md" not in k.adapter.asked[0]
    if which == "folder" and when == "later":
        rule(k, locked_paths=["two.md"])  # saved in Studio: whole again
    else:
        path.write_text("{}")
    assert not k.guardrails.damage() and k.model_may_see("one.md")


def test_rules_written_by_hand_only_tighten_while_studio_runs(k: StudioKernel) -> None:
    rule(k, locked_paths=["one.md"])
    k.guardrails.policy_path.write_text(json.dumps({"locked_paths": "two.md", "rules": [{"pattern": "**", "mode": "rw"}, {"pattern": "src", "mode": "deny"}], "deny_tags": ["draft"]}))
    assert not any(map(k.model_may_see, ("one.md", "two.md", "src/plain.md"))) and "draft" in k.guardrails.get_policy()["deny_tags"]
    k.guardrails.policy_path.write_text("{}")
    assert not k.model_may_see("one.md")
    k.guardrails.policy_path.unlink()
    assert not k.model_may_see("one.md")
    rule(k, locked_paths=[], rules=[])
    assert k.model_may_see("one.md")


def test_letters_in_two_forms_and_capitals(k: StudioKernel) -> None:
    typed, on_disk = (unicodedata.normalize(f, "café.md") for f in ("NFC", "NFD"))
    (k.workspace_root / on_disk).write_text("x")
    assert k.model_may_see(on_disk)
    rule(k, locked_paths=[typed])
    assert not k.model_may_see(on_disk)
    for name in (".ENV", "Secrets/a.md", "A.PEM", "app/.Env.local", "secrets/a\nb.md", ".env\n", "app/.envs/x\ny", ".claude/.credentials.json", ".codex/auth.json"):
        assert not k.model_may_see(name), name


def test_studios_own_rules_do_not_stop_the_person_in_folders(k: StudioKernel) -> None:
    p = k.workspace_root / "app/.envs/.local/.django"
    p.parent.mkdir(parents=True)
    p.write_text("x")
    assert k.read_file("app/.envs/.local/.django", actor="human")["content"] == "x" and not k.model_may_see("app/.envs/.local/.django")


def test_a_lock_that_comes_after_the_copy(k: StudioKernel) -> None:
    ab = k.coding_ab
    ab._session["right_engine"] = "legacy_builtin"
    copy = Path(ab.clone_dir_a_to_b()["dir_b"])
    old = copy.parent / "old"
    shutil.copytree(k.workspace_root, old, ignore=lambda d, names: {".kvstudio"} & set(names))  # made before copies had rules
    for lane in (copy, old):
        ab._session["dir_b"] = str(lane)
        for hide in (by_tag, lambda k: rule(k, locked_paths=["one.md"])):
            hide(k)
            k.adapter.answers = ['<tool_call>{"name": "grep_code", "arguments": {"pattern": "-TEXT"}}</tool_call>', "done"]
            list(ab.run_ab_turn(prompt="look", target="right", max_rounds=2))
            assert WORD not in text_of(k) and "TWO-TEXT" in text_of(k)
        assert "ONE-TEXT" not in k.adapter.asked[-1]
        rule(k, locked_paths=[])


# --- What stands first, compare, cores, page, files on disk -----------------------------------------


@pytest.mark.parametrize("hide", ["tag", "lock"])
@pytest.mark.parametrize("act", ["swarm", "scout", "helper"])
def test_a_hidden_file_that_is_always_first(k: StudioKernel, hide: str, act: str) -> None:
    if hide == "lock":
        rule(k, locked_paths=["src/x.md"])
    k.mount_file("src/x.md", tier="T0")
    k.mount_file("one.md")
    k.mount_file("two.md")
    if hide == "tag":
        by_tag(k)
    n = len(k.adapter.asked)
    if act == "swarm":
        k.run_swarm_fanout("q", [{"id": "a", "brick_ids": [b["id"] for b in k.active_bricks if b.get("file")]}])
    elif act == "scout":
        k.run_blindspot_scout(task="t", scout_paths=["src/plain.md"], actor="human")
    else:
        k.run_transient_subagent(task="t", paths=["src/plain.md"])
    sent = "".join(k.adapter.asked[n:])
    assert ("ONE-TEXT" in sent or "PLAIN-TEXT" in sent) and WORD not in sent


def test_names_of_a_locked_file_leave_the_map_of_a_swarm(k: StudioKernel) -> None:
    for i in range(3):
        (k.workspace_root / f"m{i}.py").write_text(f"def openfun_{i}():\n    return {i}\n" * 40 if i else f"def fun_{WORD}():\n    return 1\n" * 40)
        k.mount_file(f"m{i}.py")
    k.sync_kv()
    rule(k, locked_paths=["m0.py"])
    k.run_swarm_fanout("q", [{"id": "a", "brick_ids": [b["id"] for b in k.active_bricks if b.get("file")]}])
    assert "openfun_1" in text_of(k) and WORD not in text_of(k)


def test_compare_does_not_send_hidden_files(k: StudioKernel) -> None:
    human = CallerView(principal="human", view_id="human")
    rule(k, locked_paths=["src/x.md"])
    list(k.arena.stream_turn(message="q", mount_files=["src/x.md", "one.md"], view=human))
    turn = {"turn_index": 1, "task_id": "a", "subsystem": "s", "short_title": "t", "prompt": "q", "mount_files": ["src/x.md", "one.md"]}
    list(k.arena.stream_race(turns=[turn], view=human))
    assert "ONE-TEXT" in text_of(k) and WORD not in text_of(k)
    n = len([a for a in k.adapter.asked if "ONE-TEXT" in a])
    rule(k, locked_paths=["src/x.md", "one.md"])  # pasted in an earlier turn, and sent again with every turn
    list(k.arena.stream_turn(message="again", mount_files=[], view=human))
    assert len([a for a in k.adapter.asked if "ONE-TEXT" in a]) == n


def test_agents_save_cores_in_the_state_folder(k: StudioKernel, tmp_path: Path) -> None:
    def call(actor: str, tool: str, **args):
        out = KVDeckMemoryMCPServer(k, actor=actor).handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}})
        return json.dumps(out)

    (k.state_dir / "cores").mkdir(exist_ok=True)
    (k.state_dir / "cores" / "way_out").symlink_to(tmp_path)
    for place in (str(tmp_path / "else"), str(k.workspace_root / ".kvstudio"), "../up", "way_out/x"):
        for tool, args in (("kvdeck_core_save", {}), ("kvdeck_core_fork", {"new_core_id": "x"})):
            assert "only in" in call("agent", tool, save_dir=place, **args)
    assert not any((tmp_path / n).exists() for n in ("else", "x")) and not (k.state_dir / "up").exists()
    assert "core_sha256" in call("agent", "kvdeck_core_save", save_dir="mine") and any((k.state_dir / "cores/mine").iterdir())
    assert "core_sha256" in call("agent", "kvdeck_core_save") and "core_sha256" in call("human", "kvdeck_core_save", save_dir=str(tmp_path / "else"))


def test_only_studio_shows_studio_in_a_frame() -> None:
    from kvlink.studio.server import SHELL_CSP

    assert "frame-ancestors 'self';" in SHELL_CSP


def test_texts_on_disk_are_for_their_owner_only(k: StudioKernel) -> None:
    k.mount_file("src/x.md")
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "src/x.md"))
    list(k.stream_chat("hello"))
    k.save_snapshot("s")
    k.mem_search_query("ash")
    with_text = [p for p in k.state_dir.rglob("*") if p.is_file() and f"{WORD}-TEXT".encode() in p.read_bytes()]
    assert with_text and all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in with_text), [(p.name, oct(p.stat().st_mode)) for p in with_text]


def test_only_a_folder_that_studio_makes_gets_other_rights(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from kvlink.studio.guardrails import GuardrailsEngine
    from kvlink.studio.kernel import StudioKernel

    (tmp_path / "ws").mkdir()
    there = tmp_path / "there"
    there.mkdir()
    for folder, before, after in ((tmp_path / "new", None, 0o700), (there, 0o775, 0o775), (there, 0o700, 0o700)):
        if before:
            folder.chmod(before)
        k = StudioKernel(tmp_path / "ws", guardrails=GuardrailsEngine(tmp_path / "ws", audit_path=tmp_path / "log/a.jsonl"), state_dir=folder)
        assert stat.S_IMODE(folder.stat().st_mode) == after
        assert bool(k.state_dir_notice) == (before == 0o775) == ("chmod 700" in capsys.readouterr().out)
