"""A search looks at the folders of the project anew each time, and asks the rules only about what is another file than before."""
from __future__ import annotations

import json
import mmap
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.studio import found_files, mem_search
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel


@pytest.fixture
def make(tmp_path: Path):
    made: list[StudioKernel] = []

    def new(state: str = "state") -> StudioKernel:
        made.append(StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), state_dir=tmp_path / state))
        return made[-1]

    (tmp_path / "ws" / "docs").mkdir(parents=True)
    for name, text in {"docs/one.md": "ash_tree one", "docs/two.md": "ash_tree two", "app.py": "birch = 1"}.items():
        (tmp_path / "ws" / name).write_text(text + "\n")
    yield new
    for k in made:
        k.close()


def ask(k: StudioKernel, words: str, top_k: int = 30) -> dict[str, Any]:
    return k.mem_search_query(words, view=k.model_view(), top_k=top_k)


def names(k: StudioKernel, words: str) -> list[str]:
    return sorted(h["path"] for h in ask(k, words)["hits"])


def rules(k: StudioKernel, **change: Any) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), **change}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def while_it_searches(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, do: Callable[[int], None]) -> list[int]:
    """`do` runs after the files have been read and before the answer is there."""
    real, rounds = k.mem_search.search, []

    def search(*a: Any, **kw: Any) -> Any:
        rounds.append(1)
        do(len(rounds))
        return real(*a, **kw)

    monkeypatch.setattr(k.mem_search, "search", search)
    return rounds


def test_rules_are_asked_only_about_what_changed(make, monkeypatch: pytest.MonkeyPatch) -> None:
    k = make()
    time.sleep(0.1)  # what was changed just now is read once more
    names(k, "ash_tree")
    asked: list[str] = []
    real = k.guardrails.evaluate_path_mode
    monkeypatch.setattr(k.guardrails, "evaluate_path_mode", lambda p: asked.append(p) or real(p))
    os.utime(k.workspace_root / "app.py", (1, 1))
    k._sync_mem_search_index()
    assert set(asked) == {"app.py"}


@pytest.mark.parametrize("by", ["another name of the file", "memory"])
def test_a_change_that_no_folder_hears_of(make, tmp_path: Path, by: str) -> None:
    k = make()
    one = k.workspace_root / "docs" / "one.md"
    with open(one, "r+b") as f:
        memory = mmap.mmap(f.fileno(), 0)
    assert names(k, "ash_tree") == ["docs/one.md", "docs/two.md"]
    if by == "memory":
        memory[:3] = b"elm"
    else:
        os.link(one, tmp_path / "outside")
        with open(tmp_path / "outside", "r+") as g:
            g.write("elm")
    assert names(k, "ash_tree") == ["docs/two.md"] and names(k, "elm_tree") == ["docs/one.md"]
    memory.close()


def test_a_folder_that_goes_and_comes_back(make, tmp_path: Path) -> None:
    k = make()
    assert names(k, "ash_tree") == ["docs/one.md", "docs/two.md"]
    (k.workspace_root / "docs").rename(tmp_path / "away")
    assert names(k, "ash_tree") == []
    (tmp_path / "away" / "three.md").write_text("ash_tree three\n")
    (tmp_path / "away").rename(k.workspace_root / "back")
    assert names(k, "ash_tree") == ["back/one.md", "back/three.md", "back/two.md"]


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="rights mean nothing here")
def test_a_file_that_is_shut_leaves_the_others_alone(make) -> None:
    k = make()
    one = k.workspace_root / "docs" / "one.md"
    names(k, "ash_tree")
    one.chmod(0)
    for _ in range(2):
        res = ask(k, "ash_tree")
        assert [h["path"] for h in res["hits"]] == ["docs/two.md"] and "note" not in res
    with sqlite3.connect(k.mem_search_path) as db:
        assert db.execute("SELECT COUNT(*) FROM chunks WHERE path = 'docs/one.md'").fetchone() == (0,)
    one.chmod(0o644)
    assert names(k, "ash_tree") == ["docs/one.md", "docs/two.md"]


def test_a_full_disk_loses_no_file(make, monkeypatch: pytest.MonkeyPatch) -> None:
    k = make()
    names(k, "ash_tree")
    (k.workspace_root / "docs" / "one.md").write_text("elm_tree\n")
    (k.workspace_root / "docs" / "late.md").write_text("elm_tree\n")

    def full(**kw: Any) -> int:
        monkeypatch.undo()
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(k.mem_search, "replace_file_brick", full)
    with pytest.raises(sqlite3.OperationalError):
        ask(k, "elm_tree")
    assert names(k, "elm_tree") == ["docs/late.md", "docs/one.md"] and names(k, "ash_tree") == ["docs/two.md"]


def test_a_folder_that_was_hidden_and_is_shown_again(make) -> None:
    k = make()
    rules(k, rules=[{"pattern": "docs/**", "mode": "deny"}])
    assert names(k, "ash_tree") == []
    (k.workspace_root / "docs" / "three.md").write_text("ash_tree three\n")
    assert names(k, "ash_tree") == []
    rules(k, rules=[])
    assert names(k, "ash_tree") == ["docs/one.md", "docs/three.md", "docs/two.md"]


def test_a_link_that_leads_to_a_hidden_file_now(make) -> None:
    k = make()
    ws = k.workspace_root
    (ws / "open").mkdir()
    (ws / "open" / "plan.txt").write_text("rowan_tree\n")
    (ws / "link.md").symlink_to("open/plan.txt")
    rules(k, rules=[{"pattern": "shut/**", "mode": "deny"}])
    assert names(k, "rowan_tree") == ["link.md", "open/plan.txt"]
    (ws / "open").rename(ws / "shut")  # the same file with the same times
    (ws / "open").symlink_to("shut")
    assert names(k, "rowan_tree") == []
    with sqlite3.connect(k.mem_search_path) as db:
        assert db.execute("SELECT COUNT(*) FROM chunks WHERE text LIKE '%rowan_tree%'").fetchone() == (0,)


def test_a_name_that_is_no_text_does_not_end_the_search(make) -> None:
    k = make()
    try:
        with open(os.fsencode(k.workspace_root) + b"/docs/\xff.md", "w") as f:
            f.write("ash_tree\n")
    except OSError:
        pytest.skip("no such names here")
    assert names(k, "ash_tree") == ["docs/one.md", "docs/two.md"]


def test_a_second_change_with_the_same_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The clock of a file system goes in steps: a file that was changed just now can change again and look the same."""
    index, real = mem_search.StudioMemSearchIndex(":memory:"), os.stat
    (tmp_path / "a.md").write_text("ash\n")
    then = real(tmp_path / "a.md")
    monkeypatch.setattr(mem_search.os, "stat", lambda p, **kw: then if str(p).endswith("a.md") else real(p, **kw))
    as_it_is = {"a.md": (then.st_mtime_ns, then.st_ctime_ns, then.st_size, then.st_ino)}
    monkeypatch.setattr(mem_search.time, "time_ns", lambda: then.st_mtime_ns + 1_000_000)

    def found(word: str) -> int:
        index.sync_from_workspace(tmp_path, ["a.md"], read=lambda rel, path: path.read_text(), unchanged=as_it_is)
        return len(index.search(word)["hits"])

    assert found("ash") == 1
    (tmp_path / "a.md").write_text("elm\n")
    assert (found("ash"), found("elm")) == (0, 1)
    index.close()


@pytest.mark.parametrize("what", ["changed", "deleted", "hidden", "private"])
def test_what_happens_while_it_searches_counts(make, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    k = make()
    names(k, "ash_tree")
    one = k.workspace_root / "docs" / "one.md"

    def do(round_: int) -> None:
        if round_ > 1:
            return
        if what == "changed":
            one.write_text("nothing of it any more\n")
        elif what == "deleted":
            one.unlink()
        elif what == "private":
            one.write_text("---\ntags: [private]\n---\nash_tree one\n")
        else:
            k.guardrails.policy_path.parent.mkdir(exist_ok=True)
            k.guardrails.policy_path.write_text(json.dumps({"rules": [{"pattern": "docs/one.md", "mode": "deny"}]}))

    while_it_searches(k, monkeypatch, do)
    res = ask(k, "ash_tree")
    assert [h["path"] for h in res["hits"]] == ["docs/two.md"] and "note" not in res


def test_a_file_that_is_written_all_the_time_is_found(make, monkeypatch: pytest.MonkeyPatch) -> None:
    k = make()
    names(k, "ash_tree")

    def grows(round_: int) -> None:
        with open(k.workspace_root / "docs" / "one.md", "a") as f:
            f.write(f"line {round_}\n")

    rounds = while_it_searches(k, monkeypatch, grows)
    assert names(k, "ash_tree") == ["docs/one.md", "docs/two.md"] and len(rounds) == 3


def test_a_hidden_file_that_is_written_all_the_time_disturbs_nobody(make, monkeypatch: pytest.MonkeyPatch) -> None:
    k = make()
    rules(k, locked_paths=["docs/one.md"])
    names(k, "ash_tree")

    def grows(round_: int) -> None:
        k.guardrails._marks._next = 0.0
        (k.workspace_root / "docs" / "one.md").write_text(f"ash_tree, line {round_} of it\n")

    rounds = while_it_searches(k, monkeypatch, grows)
    assert names(k, "ash_tree") == ["docs/two.md"] and len(rounds) == 1


def test_two_studios_do_not_read_everything_again_for_each_other(make) -> None:
    a, b = make(), make()
    names(a, "ash_tree"), names(b, "ash_tree")
    (a.workspace_root / "docs" / "one.md").write_text("elm_tree\n")
    assert names(a, "elm_tree") == names(b, "elm_tree") == ["docs/one.md"]
    os.utime(a.workspace_root / "docs" / "one.md", (1, 1))
    read = [ask(k, "elm_tree")["sync"]["reindexed"] for k in (a, b, a, b)]
    assert read[2:] == [0, 0] and max(read) <= 1


def test_one_long_file_does_not_hide_another(make) -> None:
    k = make()
    piece = "def part_{}():\n    # lantern lantern lantern lantern\n    return 1\n" + "    # filler\n" * 40
    (k.workspace_root / "long.py").write_text("\n\n".join(piece.format(i) for i in range(700)))
    for i in range(3):
        (k.workspace_root / f"short{i}.py").write_text("x = 1\n" * 30 + "# one lantern among many other words " + "that say nothing at all " * 20 + f"{i}\n")
    for words in ("lantern", "where would I locate a lantern"):
        res, all_hits = ask(k, words, top_k=8), ask(k, words, top_k=200)
        assert {"long.py", "short0.py", "short1.py", "short2.py"} <= {h["path"] for h in res["hits"]}
        assert all(h["rrf_breakdown"].get("fts5") for h in res["hits"] if h["path"].startswith("short"))
        assert [h["path"] for h in res["hits"]] == [h["path"] for h in all_hits["hits"]][:8]
        assert found_files.how_many(ask(k, words, top_k=1))["found"] == res["found"] == all_hits["found"] >= 4


def test_files_after_the_best_pieces_stand_behind_and_are_counted(make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mem_search, "WORD_PIECES", 4)
    monkeypatch.setattr(mem_search, "WORD_FILES", 2)
    k = make()
    for i in range(12):
        (k.workspace_root / f"n{i:02}.md").write_text("lantern " * (12 - i) + "word " * 40)
    res = ask(k, "find some lantern here", top_k=3)
    assert res["found"] == 12 and [h["path"] for h in res["hits"]] == ["n00.md", "n01.md", "n02.md"]
    pages = [h["path"] for skip in (0, 5, 10) for h in k.mem_search_query("find some lantern here", view=k.model_view(), top_k=5, skip=skip)["hits"]]
    assert pages == [f"n{i:02}.md" for i in range(12)]
