"""Rules files that are damaged, repaired or misspelt, all ways to write a lock, and disks that keep no rights. CPU only."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import stat
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

from kvlink.studio.file_tags import plain_tag, tags_of
from kvlink.studio.graph import MarkdownProseIndexer
from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import WORD, k, rule, text_of  # noqa: F401

GOOD = {
    "locked_paths": ["one.md"], "horizon_rank": 2, "default_file_mode": "ro", "rules": [{"pattern": "src/**", "mode": "ro"}],
    "deny_tags": ["draftx"], "rank_overrides": {"two.md": 9}, "immutable_paths": ["fixed.md"],
}


def write_rules(k: StudioKernel, text: str) -> None:
    path = k.guardrails.policy_path
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)


def again(k: StudioKernel, tmp_path: Path) -> StudioKernel:
    """A second Studio on the same project, as after a restart."""
    return StudioKernel(k.workspace_root, adapter=type(k.adapter)(), guardrails=GuardrailsEngine(k.workspace_root, audit_path=tmp_path / "again/a.jsonl", floor_path=tmp_path / "none"), state_dir=tmp_path / "again")


# --- Tags -------------------------------------------------------------------------------------------


def test_whatever_hid_a_file_before_hides_it_now() -> None:
    """The reader of the index decided alone once. Every form that it takes for the tag `private` still counts."""
    keys = ["tags", "Tags", '"tags"', " tags", "tags "]
    colons = [":", ": ", ":  ", " : ", ":\t"]
    values = [
        "private", "[private]", "[ private ]", "[a,private]", "[a, private, b]", '["private"]', "['private','b']", '"private"', "'private'", "private # c", "[private] # c",
        "[private", "private]", "\n- private", "\n  - private", "\n  - a\n  - private", "\n-private", '\n  - "private"', "\n\n  - private", "\n# c\n  - private", "a\n  - private",
        "[#private]", "private,", "[,private]", "!!str private", "|\n  private", "{private}", "- private",
    ]
    before = ["", "title: x\n", "title:x\nspoiler_locked: false\n", "a: [b,\n"]
    after = ["", "\nother: y", "\n\n"]
    ends = ["\n---\n", "\n...\n", "\n--- \n", "\r\n---\r\n"]
    seen = 0
    for b, key, colon, value, a, end in itertools.product(before, keys, colons, values, after, ends):
        text = f"---\n{b}{key}{colon}{value}{a}{end}body"
        fields = MarkdownProseIndexer.parse_frontmatter(text)[0]
        tags = fields.get("tags")
        old = {plain_tag(t) for t in (tags if isinstance(tags, list) else [tags] if isinstance(tags, str) else [])} - {""}
        seen += "private" in old
        assert old <= tags_of(text, "a.md"), repr(text)
    assert seen > 5000


@pytest.mark.parametrize("name", ["a.md", "a.py", "a.yaml"])
@pytest.mark.parametrize("head", ["tags:[private]", "tags:private", "Tags:private", "tag:private", '"tags":["private"]', "tags:\n- private"])
def test_a_tag_without_a_space(k: StudioKernel, name: str, head: str) -> None:
    (k.workspace_root / name).write_text(f"---\n{head}\n---\nx")
    assert not k.model_may_see(name) and not k.model_may_see(name, content=f"---\n{head}\n---\nx")


# --- Damaged rules -----------------------------------------------------------------------------------


@pytest.mark.parametrize("floor_too", [False, True])
def test_rules_that_were_damaged_at_the_start_and_are_repaired_by_hand(k: StudioKernel, tmp_path: Path, floor_too: bool) -> None:
    """Then the whole file counts, as after a start with the good file."""
    write_rules(k, json.dumps(GOOD)[:-9])
    j = again(k, tmp_path)
    if floor_too:
        (tmp_path / "none").write_text("{")
        assert "none" in j.guardrails.damage()
        (tmp_path / "none").write_text("{}")
    assert (not floor_too and j.guardrails.damage()) or floor_too
    assert not j.model_may_see("two.md")
    write_rules(k, json.dumps(GOOD))
    assert not j.guardrails.damage()
    good = again(k, tmp_path)
    for s in (j, good):
        pol = s.guardrails.get_policy()
        assert pol["horizon_rank"] == 2 and pol["default_file_mode"] == "ro" and pol["rank_overrides"] == {"two.md": 9} and "draftx" in pol["deny_tags"]
        assert s.guardrails.is_immutable_path("fixed.md") and not s.model_may_see("one.md") and not s.model_may_see("two.md")
        for name in ("src/new.py", "new.py"):
            with pytest.raises(AccessDeniedByGuardrail):
                s.write_file(name, "x", actor="agent", approval_granted=True)
    j.close()
    good.close()


def test_a_break_and_a_repair_cannot_loosen_the_rules(k: StudioKernel) -> None:
    """A program could damage the file and "repair" it without the locks. This Studio has read the good one."""
    rule(k, **GOOD)
    (k.workspace_root / "free.md").write_text("---\nchapter: 1\n---\nx")
    assert k.model_may_see("free.md")
    for text in ("{", json.dumps({"default_file_mode": "rw", "rules": [{"pattern": "src/**", "mode": "rw"}], "horizon_rank": 99, "rank_overrides": {"two.md": 1}})):
        write_rules(k, text)
        k.model_may_see("free.md")
    assert not k.guardrails.damage() and k.model_may_see("free.md")
    assert not k.model_may_see("one.md") and not k.model_may_see("two.md") and k.guardrails.get_policy_horizon_rank() == 2
    with pytest.raises(AccessDeniedByGuardrail):
        k.write_file("src/new.py", "x", actor="agent", approval_granted=True)


def test_every_change_by_hand_that_allows_less_counts_at_once(k: StudioKernel) -> None:
    (k.workspace_root / "free.md").write_text("---\nchapter: 3\n---\nx")
    rule(k, default_file_mode="rw", rules=[])
    k.write_file("src/a.py", "x", actor="agent", approval_granted=True)
    assert k.model_may_see("free.md")
    write_rules(k, json.dumps({"default_file_mode": "rw", "rules": [{"pattern": "src/**", "mode": "ro"}], "horizon_rank": 2, "webmcp_policy": {"deny": ["mem.search"]}}))
    with pytest.raises(AccessDeniedByGuardrail):
        k.write_file("src/a.py", "y", actor="agent", approval_granted=True)
    assert not k.model_may_see("free.md") and k.guardrails.get_webmcp_tier("mem.search") == "deny"
    rule(k, default_file_mode="rw", rules=[], horizon_rank=None)  # the person saves in Studio: only this counts
    k.write_file("src/a.py", "y", actor="agent", approval_granted=True)
    assert k.model_may_see("free.md")


def test_a_damaged_file_that_is_deleted_repairs_nothing(k: StudioKernel, tmp_path: Path) -> None:
    write_rules(k, "{")
    k.guardrails = type(k.guardrails)(k.workspace_root, audit_path=tmp_path / "b.jsonl", floor_path=k.guardrails.floor_path)  # never read
    assert k.guardrails.damage()
    k.guardrails.policy_path.unlink()
    assert "is gone now" in k.guardrails.damage() and not k.model_may_see("one.md")
    rule(k, locked_paths=[])
    assert not k.guardrails.damage() and k.model_may_see("one.md")


def test_saving_over_a_damaged_file_keeps_a_copy(k: StudioKernel) -> None:
    text = json.dumps(GOOD)[:-9]
    write_rules(k, text)
    said: list = []
    k.emit, real = (lambda name, data=None, **kw: (said.append((name, data)), real(name, data, **kw))[1]), k.emit
    res = rule(k, deny_tags=["x"])
    copies = list(k.guardrails.policy_path.parent.glob("guardrails.damaged-*.json"))
    assert len(copies) == 1 and copies[0].read_text() == text and stat.S_IMODE(copies[0].stat().st_mode) == 0o600
    policy = k.guardrails.get_policy()
    res = k.update_guardrails_policy(policy, headers={"X-Studio-Human-Token": k.guardrails.human_token})
    assert "notice" not in res and len(list(k.guardrails.policy_path.parent.glob("guardrails.damaged-*.json"))) == 1
    notices = [d["text"] for n, d in said if n == "notice"]
    assert len(notices) == 1 and str(copies[0]) in notices[0]
    assert not k.model_may_see(copies[0].relative_to(k.workspace_root).as_posix())


BAD = {
    "locks as an object": {"locked_paths": {"one.md": True}}, "locks with objects": {"locked_paths": [{"path": "one.md"}]}, "a number": {"locked_paths": [5]},
    "one letter short": {"locked_path": ["one.md"]}, "capitals": {"Locked_Paths": ["one.md"]}, "a minus": {"locked-paths": ["one.md"]}, "deny_tag": {"deny_tag": ["x"]},
}


@pytest.mark.parametrize("what", BAD)
def test_a_lock_that_is_not_understood_is_named(k: StudioKernel, what: str) -> None:
    rule(k, locked_paths=["two.md"])
    write_rules(k, json.dumps(BAD[what]))
    said = k.guardrails.damage() + k.guardrails.odd_words()
    assert not k.model_may_see("two.md") and any(name in said for name in ("locked_paths", "deny_tags"))
    with pytest.raises(ValueError):
        k.guardrails._normalize_workspace_policy(BAD[what])


def test_other_unknown_keys_are_named_but_stop_nothing(k: StudioKernel, capsys: pytest.CaptureFixture) -> None:
    write_rules(k, json.dumps({"skin": "x", "note": "mine", "locked_paths": ["one.md"]}))
    assert not k.guardrails.damage() and not k.model_may_see("one.md") and k.model_may_see("two.md")
    assert "without effect: note, skin" in capsys.readouterr().out


def test_rules_that_are_nested_without_end(k: StudioKernel, tmp_path: Path) -> None:
    write_rules(k, "[" * 100_000)
    j = again(k, tmp_path)
    assert j.guardrails.damage() and not j.model_may_see("one.md")
    j.close()


# --- Locks -------------------------------------------------------------------------------------------

NAMES = ["app/[id]/page.tsx", "app/[id]/deep/x.ts", "app/i/page.tsx", "docs/a.md", "docs/sub/b.md", "real/x.md", "real/deep/y.md", "a+b (1).md"]
LOCKS = {
    "app/[id]": NAMES[:2], "app/[id]/**": NAMES[:2], "app/[id]/page.tsx": NAMES[:1], "app/[id]/*.tsx": NAMES[:1], "docs//sub": ["docs/sub/b.md"], "docs/.": NAMES[3:5],
    "./docs/": NAMES[3:5], "x/../docs": NAMES[3:5], "file://docs/a.md": ["docs/a.md"], "link/x.md": ["real/x.md"], "link/deep": ["real/deep/y.md"], "link/**": NAMES[5:7], "link": NAMES[5:7],
    "l2/x.md": ["real/x.md"], "link/*.md": ["real/x.md"], "single.md": ["real/x.md"], "a+b (1).md": NAMES[7:], "docs/*": NAMES[3:5], "docs/[z-a]": [],
}


@pytest.mark.parametrize("lock", LOCKS)
def test_all_ways_to_write_a_lock(k: StudioKernel, lock: str) -> None:
    for name in NAMES:
        (k.workspace_root / name).parent.mkdir(parents=True, exist_ok=True)
        (k.workspace_root / name).write_text("x")
    for link, target in (("link", "real"), ("l2", "link"), ("single.md", "real/x.md")):
        (k.workspace_root / link).symlink_to(target)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for how in ({"locked_paths": [lock], "rules": []}, {"locked_paths": [], "rules": [{"pattern": lock, "mode": "deny"}]}):
            rule(k, **how)
            hidden = {n for n in NAMES if not k.model_may_see(n)}
            assert hidden - {"app/i/page.tsx"} == set(LOCKS[lock]), how  # [id] is also a pattern for one letter


def test_a_link_that_is_made_or_turned_after_the_lock(k: StudioKernel) -> None:
    ws = k.workspace_root
    rule(k, locked_paths=["later/x.md", "way/one.md"])
    assert k.model_may_see("src/x.md") and k.model_may_see("one.md")
    (ws / "later").symlink_to("src")
    assert not k.model_may_see("src/x.md")
    (ws / "later").unlink()
    (ws / "way").symlink_to(".")
    assert k.model_may_see("src/x.md") and not k.model_may_see("one.md")


def test_a_deny_rule_means_for_the_person_what_it_says(k: StudioKernel) -> None:
    (k.workspace_root / "docs/sub").mkdir(parents=True)
    for name in ("docs/a.md", "docs/sub/b.md"):
        (k.workspace_root / name).write_text("x")
    rule(k, rules=[{"pattern": "docs/*", "mode": "deny"}])
    assert k.read_file("docs/sub/b.md", actor="human")["content"] == "x"
    with pytest.raises(AccessDeniedByGuardrail):
        k.read_file("docs/a.md", actor="human")
    assert not k.model_may_see("docs/a.md") and not k.model_may_see("docs/sub/b.md")


def test_many_locks_are_not_looked_at_for_every_file(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    rule(k, locked_paths=[f"zz{i}/q{i}.md" for i in range(60)])
    time.sleep(0.06)  # right after a change in the project every look counts anew, see `settled`
    k.model_may_see("one.md")
    looked = []
    real = os.lstat
    monkeypatch.setattr("kvlink.studio.guardrails.os.lstat", lambda p, *a, **kw: (looked.append(p), real(p, *a, **kw))[1])
    for _ in range(50):
        assert k.guardrails.is_locked_path("zz3/q3.md") and not k.guardrails.is_locked_path("one.md")
    assert not looked


# --- Rights and frames --------------------------------------------------------------------------------


def test_a_disk_that_keeps_no_rights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    def no(*a, **kw):
        raise PermissionError(1, "Operation not permitted")

    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/one.md").write_text("x")
    monkeypatch.setattr(os, "chmod", no)
    monkeypatch.setattr(Path, "chmod", no)
    k = StudioKernel(tmp_path / "ws", guardrails=GuardrailsEngine(tmp_path / "ws", audit_path=tmp_path / "log/a.jsonl"), state_dir=tmp_path / "state")
    assert "does not keep who may read" in k.state_dir_notice and k.state_dir_notice in capsys.readouterr().out
    k.mount_file("one.md")
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "one.md"))
    k.save_snapshot("s")
    k.coding_ab._save_session()
    k.mem_search_query("x")
    assert k.snapshots_path.exists() and k.time_machine_path.exists()
    k.close()


def test_the_session_tree_is_for_its_owner_only(k: StudioKernel) -> None:
    list(k.stream_chat("hello"))
    assert k.session_tree_jsonl_path.stat().st_size and stat.S_IMODE(k.session_tree_jsonl_path.stat().st_mode) == 0o600


def test_only_a_page_that_was_named_may_show_studio(k: StudioKernel) -> None:
    from kvlink.studio.server import SHELL_CSP, StudioHTTPServer, frame_origin

    for origins, end in (((), "frame-ancestors 'self';"), (("https://huggingface.co",), "frame-ancestors 'self' https://huggingface.co;")):
        server = StudioHTTPServer(("127.0.0.1", 0), k, frame_origins=origins)
        server.server_close()
        assert server.shell_csp.endswith(end) and server.shell_csp.startswith(SHELL_CSP.split("frame-ancestors")[0])
    for bad in ("*", "https://*.x.org", "https://a.org;", "https://a.org b", "'none'", "a.org", "https://a.org/x", "https://a.org:٣"):
        with pytest.raises(argparse.ArgumentTypeError):
            frame_origin(bad)


def test_the_space_names_the_page_that_shows_it() -> None:
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "hf_space/launch.py"), "--print-cmd"], capture_output=True, text=True, env={**os.environ, "KVLINK_FORCE_CPU": "1"})
    assert "--allow-frame https://huggingface.co" in out.stdout and out.stdout.count("--allow-frame") == 1


# --- Keys and forms --------------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [{"_rules": "why"}, {"_locked_path": "x"}, {"locked_paths_note": "mine"}, {"Locked_Paths": "old"}, {"deny_tag": "x", "deny_tags": []}, {"webmcp_policy": None}, {"rules": None}])
def test_a_note_beside_the_rules_hides_nothing(k: StudioKernel, extra: dict) -> None:
    write_rules(k, json.dumps({"locked_paths": ["one.md"], **extra}))
    assert not k.guardrails.damage() and not k.model_may_see("one.md") and k.model_may_see("two.md")


@pytest.mark.parametrize("key", ["webmcp_policy", "mcp_policy", "lens_policy", "rank_overrides"])
@pytest.mark.parametrize("value", [["mem.search"], "deny", 3])
def test_a_policy_in_a_wrong_form_does_not_stop_the_start(k: StudioKernel, tmp_path: Path, key: str, value: object) -> None:
    write_rules(k, json.dumps({key: value}))
    j = again(k, tmp_path)
    assert key in j.guardrails.damage() and not j.model_may_see("one.md")
    j.close()


def test_one_tool_without_a_list(k: StudioKernel, tmp_path: Path) -> None:
    write_rules(k, json.dumps({"webmcp_policy": {"deny": "mem.search"}}))
    j = again(k, tmp_path)
    assert j.guardrails.get_webmcp_tier("mem.search") == "deny" and not j.guardrails.damage()
    j.close()


@pytest.mark.parametrize("paths", [["one.md", "src"], "one.md"])
def test_the_older_name_deny_paths(k: StudioKernel, tmp_path: Path, paths: object) -> None:
    write_rules(k, json.dumps({"deny_paths": paths}))
    j = again(k, tmp_path)
    for s in (k, j):
        assert not s.model_may_see("one.md") and s.model_may_see("src/x.md") == (paths == "one.md") and s.model_may_see("two.md")
    with pytest.raises(AccessDeniedByGuardrail):
        j.read_file("one.md", actor="human")
    assert "deny_paths" not in j.guardrails.get_policy()
    j.close()
