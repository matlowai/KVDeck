"""What KVDeck writes for itself does not lie in the project: Git does not take it along, and the branch can be changed. With real Git."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_hidden_from_models import TextOnly

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="Git is not installed")
OLD = (".kvstudio/graph.json", ".kvstudio/lenses/code_default.json")


def git(at: Path, *args: str, ok: bool = True) -> str:
    got = subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b.invalid", "-c", "init.defaultBranch=main", *args], cwd=at, capture_output=True, text=True)
    assert got.returncode == 0 or not ok, got.stderr
    return got.stdout + got.stderr


def project(at: Path) -> Path:
    at.mkdir(parents=True)
    (at / "app.py").write_text("import tool\n\ndef run():\n    return tool.one()\n")
    (at / "tool.py").write_text("def one():\n    return 1\n")
    (at / "notes.md").write_text("# Notes\n\nSome words.\n")
    return at


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    at = project(tmp_path / "w")
    git(at, "init", "-q")
    git(at, "add", "-A")
    git(at, "commit", "-qm", "one")
    return at


def start(ws: Path, state: str = "s") -> StudioKernel:
    st = ws.parent / state
    st.mkdir(exist_ok=True)
    k = StudioKernel(ws, adapter=TextOnly(), state_dir=st, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl", floor_path=st / "none"))
    k.deck.wait(10)
    return k


def work(k: StudioKernel, *names: str) -> None:
    """Loads files, so that the graph and the lens are written."""
    for name in names or ("app.py", "tool.py"):
        k.mount_file(name)


def link(k: StudioKernel, a: str = "notes.md", b: str = "app.py") -> tuple[str, str]:
    """A link that no text says, only the person."""
    for name in (a, b):
        k.index_file(name, (k.workspace_root / name).read_text())
    at = {e.uri[7:]: e.id for e in k.graph.entities.values()}
    k.graph.add_edge(at[a], at[b], "about")
    return at[a], at[b]


def has(k: StudioKernel, pair: tuple[str, str]) -> bool:
    return any((e.from_id, e.to_id, e.rel) == (*pair, "about") for e in k.graph.edges)


def as_before(k: StudioKernel) -> tuple[str, str]:
    """Closes it and puts its files where Studio kept them until December 26, 2026. Its state folder is forgotten."""
    pair = link(k)
    work(k)
    k.close()
    old = k.workspace_root / ".kvstudio"
    (old / "lenses").mkdir(parents=True, exist_ok=True)
    shutil.copy(k.graph.graph_path, old / "graph.json")
    shutil.copy(k.graph.lenses_dir / "code_default.json", old / "lenses/code_default.json")
    shutil.rmtree(k.graph.place.folder)
    return pair


def test_the_branch_can_be_changed_as_often_as_one_likes(ws: Path) -> None:
    k = start(ws)
    pair = link(k)
    git(ws, "checkout", "-qb", "work")
    work(k)
    (ws / "tool.py").write_text("def one():\n    return 2\n")
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "two")
    assert git(ws, "show", "--stat", "--format=").count("|") == 1
    for branch in ("main", "work", "main"):
        git(ws, "checkout", "-q", branch)
        k.list_files(actor="human")
        work(k)
    (ws / "notes.md").write_text("# Notes\n\nOther words.\n")
    git(ws, "stash", "-u")
    work(k, "notes.md")
    git(ws, "stash", "pop")
    git(ws, "commit", "-qam", "three")
    git(ws, "merge", "-q", "--no-edit", "work")
    work(k)
    assert git(ws, "status", "--porcelain", "--ignored") == "" and git(ws, "clean", "-ndx") == ""
    k.close()
    k = start(ws)
    assert has(k, pair) and not (ws / ".kvstudio").exists() and k.graph.place.notices() == []
    k.close()


def test_what_an_earlier_version_left_is_taken_over_and_goes(ws: Path) -> None:
    pair = as_before(start(ws))
    (ws / ".kvstudio/class.json").write_text("{}")
    lens = {"id": "mine", "name": "By hand"}
    (ws / ".kvstudio/lenses/mine.json").write_text(json.dumps(lens))
    k = start(ws)
    assert has(k, pair) and k.graph.lenses["mine"].name == "By hand"
    assert sorted(git(ws, "ls-files", "--others").split()) == [".kvstudio/class.json", ".kvstudio/lenses/mine.json"]  # what people write stays
    assert k.graph.place.notices() == []
    k.close()
    (ws / ".kvstudio/lenses/mine.json").write_text(json.dumps({**lens, "name": "Changed by hand"}))
    k = start(ws)
    assert has(k, pair) and k.graph.lenses["mine"].name == "Changed by hand"
    k.graph.save_lens({**k.graph.lenses["mine"].to_dict(), "name": "Changed in Studio"})
    k.close()
    k = start(ws)
    assert k.graph.lenses["mine"].name == "Changed in Studio" and "Changed by hand" in (ws / ".kvstudio/lenses/mine.json").read_text()
    k.close()


def test_files_that_are_committed_stay_as_they_are_and_it_is_said_once(ws: Path) -> None:
    k = start(ws)
    git(ws, "checkout", "-qb", "work")
    pair = as_before(k)
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    before = {n: (ws / n).read_bytes() for n in OLD}, (ws / ".git/index").read_bytes(), git(ws, "rev-parse", "HEAD")
    k = start(ws)
    work(k, "notes.md")
    assert has(k, pair) and before == ({n: (ws / n).read_bytes() for n in OLD}, (ws / ".git/index").read_bytes(), git(ws, "rev-parse", "HEAD"))
    (said,) = [n for n in k.get_state()["notice_buttons"] if "Git" in n["text"]]
    assert f"git rm -f {' '.join(OLD)}" in said["text"] and "refuse" not in said["text"]
    assert k.get_state(actor="agent")["notice_buttons"] == []
    for branch in ("main", "work", "main", "work"):
        git(ws, "checkout", "-q", branch)
        k.list_files(actor="human")
        work(k)
    assert git(ws, "status", "--porcelain") == ""
    k.graph.place.seen()
    assert k.graph.place.notices() == []
    k.close()
    k = start(ws)
    assert k.graph.place.notices() == [] and has(k, pair)
    git(ws, *said["text"].split("commit: git ")[1].split())  # what the line says
    git(ws, "commit", "-qm", "without ours")
    git(ws, "checkout", "-q", "main")
    git(ws, "checkout", "-q", "work")
    work(k)
    assert not (ws / ".kvstudio").exists() and has(k, pair)
    k.close()


def test_the_line_says_that_git_may_refuse(ws: Path) -> None:
    pair = as_before(start(ws))
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    raw = json.loads((ws / OLD[0]).read_text())
    raw["entities"]["later"] = {"id": "later", "kind": "note", "uri": "note://later"}
    (ws / OLD[0]).write_text(json.dumps(raw))
    k = start(ws)
    (said,) = k.graph.place.notices()
    assert "refuse to change the branch" in said["text"] and has(k, pair) and "later" in k.graph.entities
    assert json.loads((ws / OLD[0]).read_text()) == raw
    git(ws, *said["text"].split("commit: git ")[1].split(" (")[0].split())
    k.close()


def test_the_old_file_is_gone_before_the_branch_that_has_it_comes(ws: Path) -> None:
    """The state in which the session of December 26 stood still."""
    pair = as_before(start(ws))
    git(ws, "checkout", "-qb", "work")
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    kept = {n: (ws / n).read_text() for n in OLD}
    git(ws, "checkout", "-q", "main")
    for n, text in kept.items():
        (ws / n).parent.mkdir(parents=True, exist_ok=True)
        (ws / n).write_text(text + "\n")
    assert "would be overwritten" in git(ws, "checkout", "work", ok=False)
    k = start(ws)
    git(ws, "checkout", "-q", "work")
    assert has(k, pair)
    k.close()


def test_a_clone_begins_with_what_is_committed(ws: Path, tmp_path: Path) -> None:
    pair = as_before(start(ws))
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    git(tmp_path, "clone", "-q", str(ws), "other")
    k = start(tmp_path / "other", "another computer")
    assert has(k, pair) and len(k.graph.place.notices()) == 1
    work(k)
    assert git(k.workspace_root, "status", "--porcelain") == ""
    k.close()


@pytest.mark.parametrize("how", ["no git", "ignored", "changed", "not whole", "link"])
def test_what_does_not_go(ws: Path, how: str) -> None:
    k = start(ws)
    pair = as_before(k)
    if how == "no git":
        shutil.rmtree(ws / ".git")
    elif how == "ignored":
        (ws / ".gitignore").write_text(".kvstudio/\n")
    elif how == "link":
        (ws / ".kvstudio").rename(ws.parent / "real")
        (ws / ".kvstudio").symlink_to(ws.parent / "real")
    elif how == "not whole":
        raw = json.loads((ws / OLD[0]).read_text())
        raw["edges"].append("damaged")
        (ws / OLD[0]).write_text(json.dumps(raw))
    elif how == "changed":  # an earlier version was used once more
        text = (ws / OLD[0]).read_text()
        start(ws).close()
        (ws / OLD[0]).parent.mkdir(parents=True, exist_ok=True)
        (ws / OLD[0]).write_text(text.replace('"version": 1', '"version": 1, "more": 1'))
    kept = (ws / OLD[0]).read_bytes()
    for _ in range(2):
        k = start(ws)
        work(k)
        assert has(k, pair) and (ws / OLD[0]).read_bytes() == kept and k.graph.place.notices() == []
        k.close()


@pytest.mark.parametrize("how", ["no git", "ignored", "committed"])
@pytest.mark.parametrize("when", ["while it runs", "before the start"])
def test_an_old_graph_does_not_keep_headings_of_a_hidden_file(ws: Path, how: str, when: str) -> None:
    pair = as_before(start(ws))
    if how == "no git":
        shutil.rmtree(ws / ".git")
    elif how == "ignored":
        (ws / ".gitignore").write_text(".kvstudio/\n")
    else:
        git(ws, "add", "-A")
        git(ws, "commit", "-qm", "with ours")
    if when == "before the start":
        (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"locked_paths": ["notes.md"]}))
    k = start(ws)
    if when == "while it runs":
        assert (ws / OLD[0]).is_file()
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["notes.md"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    assert (ws / OLD[0]).is_file() == (how == "committed") and has(k, pair)  # what is in Git, the person has been told of
    assert "Notes" not in k.graph.graph_path.read_text() and len(k.graph.place.notices()) == (how == "committed")
    k.close()


@pytest.mark.parametrize("where", ["a folder of the repository", "a .git file"])  # the second: as in a submodule or a linked checkout
def test_projects_that_are_not_the_root(tmp_path: Path, where: str) -> None:
    if where == "a .git file":
        ws = project(tmp_path / "w")
        git(ws, "init", "-q", "--separate-git-dir", str(tmp_path / "elsewhere"))
        assert (ws / ".git").is_file()
    else:
        ws = project(tmp_path / "all/part")
        git(tmp_path / "all", "init", "-q")
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "one")
    pair = as_before(start(ws))
    k = start(ws)
    assert has(k, pair) and git(ws, "status", "--porcelain", ".") == ""
    as_before(k)
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    k = start(ws)
    (said,) = k.graph.place.notices()
    git(ws, *said["text"].split("commit: git ")[1].split())
    assert has(k, pair) and not (ws / ".kvstudio").exists()
    k.close()


def test_nothing_goes_that_could_not_be_saved(ws: Path) -> None:
    pair = as_before(start(ws))
    place = ws.parent / "s/graph"
    place.rmdir()
    place.write_text("in the way")
    k = start(ws)
    assert has(k, pair) and all((ws / n).is_file() for n in OLD)
    k.close()
    place.unlink()
    k = start(ws)
    assert has(k, pair) and not (ws / ".kvstudio").exists()
    k.close()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root writes everywhere")
def test_a_project_that_cannot_be_written(ws: Path) -> None:
    pair = as_before(start(ws))
    for at in (ws / ".kvstudio/lenses", ws / ".kvstudio", ws):
        at.chmod(0o500)
    try:
        for _ in range(2):
            k = start(ws)
            assert has(k, pair) and all((ws / n).is_file() for n in OLD)
            k.graph.add_edge(*pair, "again")
            k.close()
    finally:
        for at in (ws, ws / ".kvstudio", ws / ".kvstudio/lenses"):
            at.chmod(0o700)
    k = start(ws)
    assert any(e.rel == "again" for e in k.graph.edges)
    k.close()


def test_a_renamed_project_finds_its_graph(ws: Path) -> None:
    k = start(ws)
    pair = link(k)
    k.close()
    now = ws.rename(ws.parent / "renamed")
    k = start(now)
    assert has(k, pair)
    k.close()
    k = start(project(ws))  # another one under the name of before
    assert not has(k, pair)
    link(k, "notes.md", "tool.py")
    k.close()
    k = start(now)
    assert has(k, pair) and len({f.parent for f in (ws.parent / "s/graph").glob("*/graph.json")}) == 2
    k.close()


def test_votes_lie_outside_and_old_ones_count(ws: Path) -> None:
    vote = {"winner": "a", "lane_a_id": "one", "lane_b_id": "two"}
    k = start(ws)
    k.arena_elo.record_vote(vote)
    assert git(ws, "status", "--porcelain") == ""
    (ws / ".kvdeck_state").mkdir()
    k.arena_elo.path.rename(ws / ".kvdeck_state/arena_elo.json")
    k.arena_elo.record_vote(vote)
    assert k.arena_elo.snapshot()["total_votes"] == 2 and k.arena_elo.path.is_file()
    k.close()


def test_the_terminal_leaves_nothing_in_the_project(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.os_core import KVDeckDaemon, KVOSRuntime
    from kvlink.studio.adapters import OpenAIFallbackAdapter

    monkeypatch.setenv("HOME", str(ws.parent / "home"))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)
    monkeypatch.delenv("KVDECK_TALKS", raising=False)
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9", default_model="m"), offline=True)
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    try:
        d.handle_tool_before({"tool_name": "read", "input": {"path": "notes.md"}})
        d.handle_beam_save({"label": "one"})
        (ws / "notes.md").write_text("# Notes\n\nWritten over.\n")
        d.handle_beam_restore({"pattern": "one"})
        assert rt.time_machine is not None and (ws / "notes.md").read_text() == "# Notes\n\nSome words.\n"
        assert git(ws, "status", "--porcelain", "--ignored") == ""
    finally:
        rt.close()


def test_a_rule_of_the_person_goes_with_the_branch(ws: Path) -> None:
    """The rules file is the person's, stays in the project and is written only when they change a rule. In the running Studio the file stays hidden."""
    k = start(ws)
    git(ws, "checkout", "-qb", "work")
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["notes.md"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with a rule")
    assert git(ws, "show", "--name-only", "--format=").split() == [".kvstudio/guardrails.json"]
    for branch in ("main", "work", "main", "work"):
        git(ws, "checkout", "-q", branch)
        k.list_files(actor="human")
        work(k)
        assert k.guardrails.hides_from_models("notes.md") and git(ws, "status", "--porcelain") == ""
    k.close()


def test_the_line_is_the_persons_to_close(ws: Path) -> None:
    import threading
    import urllib.request

    from kvlink.studio.server import StudioHTTPServer

    as_before(start(ws))
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "with ours")
    k = start(ws)
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel=k)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (said,) = k.graph.place.notices()

        def press(**headers: str) -> int:
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{said['call']}", b"{}", {"Content-Type": "application/json", **headers}, method="PUT")
            try:
                with urllib.request.urlopen(req, timeout=10) as got:
                    return got.status
            except urllib.error.HTTPError as e:
                return e.code

        assert press() == 403 and k.graph.place.notices()
        assert press(**{"X-Studio-Human-Token": k.guardrails.human_token}) == 200 and k.graph.place.notices() == []
    finally:
        srv.shutdown()
        srv.server_close()
        k.close()
