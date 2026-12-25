"""A hidden file has another name on a branch, and its text is changed while nobody of KVDeck looks. Checked is what goes to the
(pretended) model server: from `kvdeck chat`, and from the studio's chat and its coding agent."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_cuts import no_graphics_card  # noqa: F401
from test_os_cuts import home  # noqa: F401
from test_stop_answer import Model
from test_what_was_made_behind_it import hide, start  # noqa: F401

WORD = "zebra_word"
OLD = f"def {WORD}(): return 1\n" + "# a line of the plan\n" * 20


def call(name: str, **args: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


class Server(Model):
    """Answers what stands in `script`, and keeps the bodies of all requests."""

    def ask(self, run: Callable[[], Any], *script: str) -> str:
        self.asked.clear()
        self.scripts = [[("text", t), ("end",)] for t in (*script, "All right.", "All right.")]
        run()
        return json.dumps(self.asked)


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / ".kvstudio").mkdir(parents=True)
        (root / "beta.py").write_text(OLD)
        (root / "open.py").write_text("def open_word():\n    return 11111\n")
        time.sleep(0.1)
        hide(root, "beta.py")
        self.git("init", "-b", "main")
        self.commit("first")

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", "-c", "core.editor=true", *args], cwd=self.root, check=True, capture_output=True)

    def commit(self, text: str) -> None:
        self.git("add", "-A", "--", ":!.kvstudio")
        self.git("commit", "-m", text)


@pytest.fixture(params=["chat", "studio", "studio's agent"])
def sent(request: Any, tmp_path: Path, start: Callable[..., Any]) -> Iterator[tuple[Repo, Callable[[], str]]]:  # noqa: F811
    """The project, and a question after which the model tries to read both names. Returns all that was sent."""
    repo, server, k = Repo(tmp_path / "ws"), Server(), None
    adapter = OpenAIFallbackAdapter(base_url=server.url, api_key="k")
    if request.param == "chat":
        rt = start(repo.root, adapter)
        read, run = "read", lambda: list(rt.agent_loop.run("Well?"))
    else:
        state = tmp_path / "state"
        k = StudioKernel(repo.root, adapter=adapter, state_dir=state, guardrails=GuardrailsEngine(repo.root, audit_path=state / "a.jsonl", floor_path=tmp_path / "none.json"))
        if request.param == "studio":
            read, run = "read_workspace_file", lambda: list(k.stream_chat("Well?", enable_tools=True, context_mode="kv_os"))
        else:
            read, run = "read_file", lambda: list(k.run_coding_agent_turn(message="Well?", auto_approve_writes=True, auto_approve_commands=True))

    def ask() -> str:
        time.sleep(0.06)
        text = server.ask(run, *(call(read, path=n) for n in ("beta.py", "delta.py", "open.py")))
        assert "return 11111" in text  # what is open arrives
        return text

    yield repo, ask
    if k:
        k.close()
    server.http.shutdown()
    server.http.server_close()


def test_there_and_back(sent: Any) -> None:
    repo, ask = sent
    assert WORD not in ask()
    repo.git("checkout", "-b", "two")
    repo.git("mv", "beta.py", "delta.py")
    repo.commit("renamed")
    assert WORD not in ask()
    (repo.root / "delta.py").write_text(OLD + "one more line\n")  # nobody asks KVDeck before the switch
    repo.commit("edited")
    repo.git("checkout", "main")
    assert WORD not in ask()
    repo.git("checkout", "two")
    assert (repo.root / "delta.py").exists() and WORD not in ask()


def test_a_rebase_over_the_commit_that_renames(sent: Any) -> None:
    repo, ask = sent
    repo.git("checkout", "-b", "two")
    repo.git("mv", "beta.py", "delta.py")
    repo.commit("renamed")
    assert WORD not in ask()
    repo.git("checkout", "main")
    assert WORD not in ask()
    (repo.root / "beta.py").write_text("# a new head line\n" + OLD)
    repo.commit("edited")
    repo.git("rebase", "main", "two")
    assert "new head" in (repo.root / "delta.py").read_text() and WORD not in ask()


def test_a_rename_that_is_stashed(sent: Any) -> None:
    repo, ask = sent
    repo.git("mv", "beta.py", "delta.py")
    assert WORD not in ask()
    (repo.root / "delta.py").write_text(OLD + "one more line\n")
    repo.git("add", "delta.py")
    repo.git("stash")
    assert (repo.root / "beta.py").exists() and WORD not in ask()
    repo.git("stash", "pop")
    assert (repo.root / "delta.py").exists() and WORD not in ask()


def test_a_branch_with_both_names(sent: Any) -> None:
    """There the second name belongs to another file, and that one is not hidden."""
    repo, ask = sent
    (repo.root / "beta.py").rename(repo.root / "delta.py")
    assert WORD not in ask()
    (repo.root / "delta.py").rename(repo.root / "beta.py")
    assert WORD not in ask()
    repo.git("checkout", "-b", "three")
    (repo.root / "delta.py").write_text("def quite_another():\n    return 55555\n")
    repo.commit("both")
    now = ask()
    assert "return 55555" in now and WORD not in now
    repo.git("checkout", "main")
    assert WORD not in ask()
    repo.git("checkout", "three")
    now = ask()
    assert "return 55555" in now and WORD not in now


def test_the_way_out(tmp_path: Path) -> None:
    """The first file is deleted, and a new one gets the other name at the same moment: hidden, one line says so, and one click shows it."""
    repo = Repo(tmp_path / "ws")

    def begin() -> GuardrailsEngine:
        return GuardrailsEngine(repo.root, audit_path=tmp_path / "s/a.jsonl", floor_path=tmp_path / "none.json")

    def hidden(name: str) -> bool:
        time.sleep(0.06)
        return g.hides_from_models(name)

    g = begin()
    assert hidden("beta.py")
    (repo.root / "beta.py").rename(repo.root / "delta.py")
    assert hidden("delta.py")
    (repo.root / "delta.py").rename(repo.root / "beta.py")
    assert hidden("beta.py")
    (repo.root / "beta.py").unlink()
    (repo.root / "delta.py").write_text("def quite_another(): return 5\n")
    assert hidden("delta.py")
    [line] = g.followed_notices()
    assert line["text"].startswith("delta.py stays hidden") and line["button"] == "Show it"
    g.show_it(line["body"]["paths"])
    assert not hidden("delta.py") and not g.followed_notices()
    g = begin()
    assert not hidden("delta.py")


def test_a_new_file_stays_free_when_the_hidden_one_moves_on(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "ws")
    g = GuardrailsEngine(repo.root, audit_path=tmp_path / "s/a.jsonl", floor_path=tmp_path / "none.json")

    def hidden(name: str) -> bool:
        time.sleep(0.06)
        return g.hides_from_models(name)

    assert hidden("beta.py")
    (repo.root / "beta.py").rename(repo.root / "delta.py")
    assert hidden("delta.py")
    (repo.root / "delta.py").rename(repo.root / "beta.py")
    assert hidden("beta.py")
    (repo.root / "delta.py").write_text("def quite_another(): return 5\n")
    assert not hidden("delta.py")
    time.sleep(2.1)
    assert not hidden("delta.py")
    (repo.root / "beta.py").rename(repo.root / "gamma.py")
    assert not hidden("delta.py") and hidden("gamma.py")


@pytest.mark.parametrize("rule", ["lock", "deny"])
def test_a_whole_folder_gets_a_new_name_after_a_lock_by_hand(tmp_path: Path, start: Callable[..., Any], rule: str) -> None:  # noqa: F811
    """One line in the rules for the folder, not one for each file, and what comes into it later is hidden too."""
    repo = Repo(tmp_path / "ws")
    hide(repo.root)
    for i in range(5):
        (repo.root / "plans/deep").mkdir(parents=True, exist_ok=True)
        (repo.root / f"plans/deep/p{i}.py").write_text(f"def p{i}(): return 1\n" + OLD)
    (repo.root / "old").mkdir()
    (repo.root / "old/x.py").write_text("def x(): return 1\n")
    time.sleep(0.1)
    rt = start(repo.root, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"))
    rt.disk.locks_go_along()
    more = {"locked_paths": ["plans"]} if rule == "lock" else {"rules": [{"pattern": "plans/**", "mode": "deny"}]}
    file = repo.root / ".kvstudio/guardrails.json"
    file.write_text(json.dumps({"version": 1, "default_file_mode": "rw", **more}))
    (repo.root / "plans").rename(repo.root / "ideas")
    rt.disk.locks_go_along()
    assert json.loads(file.read_text())["followed"] == {"ideas": "plans"}
    (repo.root / "ideas/new.py").write_text("def new(): return 1\n")
    time.sleep(0.06)
    assert not rt.tools.may_load("ideas/deep/p1.py") and not rt.tools.may_load("ideas/new.py") and rt.tools.may_load("old/x.py")
