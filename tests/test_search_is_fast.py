"""A search asks about every file whether it is hidden. That is cheap now, and no answer is kept for it. CPU only, without a clock."""
from __future__ import annotations

import json
import os
import time
import random
import sqlite3
import threading
from pathlib import Path

import pytest

from kvlink.studio import code_names, guardrails, mem_search
from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine

from test_hidden_from_models import k, rule  # noqa: F401  (k is the fixture)


def names(k, words: str = "ash river", **how) -> list[str]:
    return [h["path"] for h in k.mem_search_query(words, view=k.model_view(), top_k=30, **how)["hits"]]


# --- where a path leads ---


def by_pathlib(g: GuardrailsEngine, raw: str) -> tuple[Path, str, str]:
    """How it was worked out before: slow, and the measure for the quick way."""
    if not raw or "\x00" in raw:
        raise AccessDeniedByGuardrail(raw, "")
    clean = raw.strip().removeprefix("file://")
    given = Path(clean) if Path(clean).is_absolute() else g.workspace_root / clean.lstrip("/")
    try:
        plain = Path(os.path.normpath(str(given))).relative_to(g.workspace_root).as_posix()
        real = given.resolve(strict=False)
        return real, real.relative_to(g.workspace_root).as_posix(), plain
    except ValueError:
        raise AccessDeniedByGuardrail(raw, "") from None


def answer(ask, raw: str) -> object:
    try:
        return ask(raw)
    except (AccessDeniedByGuardrail, RuntimeError):  # links in a circle are refused like any other path that leads nowhere
        return AccessDeniedByGuardrail


@pytest.mark.parametrize("system", ["as it is", "without /proc", "without O_PATH"])
def test_a_path_leads_where_it_led_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str) -> None:
    ws = tmp_path / "ws"
    (ws / "a/b").mkdir(parents=True)
    (ws / "secrets").mkdir()
    (tmp_path / "ws2").mkdir()
    for f in ("a/b/one.md", "a/two (deleted)", "a/b/é ü.md", "secrets/s.md", "../ws2/out.md", "a/ends in space "):
        (ws / f).write_text("x")
    links = {"in.md": "a/b/one.md", "folder": "a/b", "hidden": "secrets", "out.md": "../ws2/out.md", "outside": "../ws2", "dead.md": "nowhere",
             "round.md": "round.md", "ping": "pong", "pong": "ping", "abs.md": str(ws / "a/b/one.md"), "a/up": "../secrets", "twice.md": "folder/one.md"}
    for name, to in links.items():
        (ws / name).symlink_to(to)
    (tmp_path / "door").symlink_to(ws)
    g = GuardrailsEngine(ws, audit_path=tmp_path / "audit", floor_path=tmp_path / "none.json")
    if system == "without /proc":
        monkeypatch.setattr(guardrails.os, "readlink", lambda p, real=os.readlink, **how: real(p if not str(p).startswith("/proc") else "/none", **how))
    elif system == "without O_PATH":
        monkeypatch.delattr(guardrails.os, "O_PATH", raising=False)
    raws = ["", ".", "/", "//", "./", "..", "a", "a/", "a/b/one.md", "/a/b/one.md", "a//b/./one.md", "a/b/../b/one.md", "folder/../two (deleted)", "folder/one.md", "folder/one.md/",
            "hidden/s.md", "a/up/s.md", "a/two", "a/two (deleted)", "a/b/é ü.md", "outside/out.md", "outside/none", "ping/x", "../ws2/out.md", "../ws/a", "not/there", "in.md/x", " a ", "a/ends in space ",
            "a\x00b", "x" * 300, "a\\b", str(ws), str(ws) + "/a", str(ws) + "2/out.md", "/" + str(ws) + "/a", str(tmp_path / "door/a"), "file://a/b/one.md", "file://" + str(ws / "a"), "~", *links]
    for raw in raws:
        assert answer(g.canonicalize_path, raw) == answer(lambda r: by_pathlib(g, r), raw), raw


def test_a_folder_that_becomes_a_link_counts_at_the_next_question(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "notes").mkdir(parents=True)
    (ws / "notes/plan.md").write_text("x")
    g = GuardrailsEngine(ws, audit_path=tmp_path / "audit", floor_path=tmp_path / "none.json")
    for _ in range(3):
        assert g.evaluate_path_mode("notes/plan.md")[0] != "deny"
        (ws / "notes").rename(ws / "secrets")
        (ws / "notes").symlink_to("secrets")
        assert g.evaluate_path_mode("notes/plan.md")[0] == "deny"
        (ws / "notes").unlink()
        (ws / "secrets").rename(ws / "notes")


def test_a_rule_that_is_changed_in_its_place_counts(tmp_path: Path) -> None:
    g = GuardrailsEngine(tmp_path, audit_path=tmp_path / "audit", floor_path=tmp_path / "none.json")
    one = {"pattern": "nothing.md", "mode": "deny"}
    g._policy["rules"] = [one]
    assert g.evaluate_path_mode("a.md")[0] != "deny"
    one["pattern"] = "a.md"
    assert g.evaluate_path_mode("a.md")[0] == "deny"
    one["mode"] = "ro"
    assert g.evaluate_path_mode("a.md")[0] == "ro"


def test_a_folder_is_locked_and_opened_again(k) -> None:
    for _ in range(2):
        assert "src/plain.md" in names(k)
        rule(k, locked_paths=["src"])
        assert "src/plain.md" not in names(k) and "two.md" in names(k)
        rule(k, locked_paths=[])


# --- how often is asked ---


def test_how_often_is_asked_for_each_file(k, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(40):
        (k.workspace_root / f"src/ash{i}.md").write_text(f"The ash {i} grows by the river.\n")
    time.sleep(0.1)  # what was changed just now is read once more
    names(k)
    asked: list[str] = []
    walked: list[str] = []
    real, walk = k.guardrails.evaluate_path_mode, os.path.realpath
    monkeypatch.setattr(k.guardrails, "evaluate_path_mode", lambda p, *own: asked.append(p) or real(p, *own))
    monkeypatch.setattr(guardrails.os.path, "realpath", lambda p, **how: walked.append(str(p)) or walk(p, **how))
    assert len(names(k)) == 30
    # before it is counted in the answer; the hits once more at the end. Nothing is asked again to list it or to keep it in the index
    assert sorted({asked.count(f"src/ash{i}.md") for i in range(40)}) == [1, 2]
    if hasattr(os, "O_PATH") and os.path.isdir("/proc/self/fd"):
        assert not [p for p in walked if "ash" in p]


# --- hidden while the search runs ---


def while_it_runs(k, monkeypatch: pytest.MonkeyPatch, what, times: int = 1) -> list[int]:
    """`what` happens when the hits are found, right before the answer goes out."""
    real, runs = k.mem_search.search, []

    def search(*a, **how):
        out = real(*a, **how)
        runs.append(1)
        if len(runs) <= times:
            what(len(runs))
        return out

    monkeypatch.setattr(k.mem_search, "search", search)
    return runs


HIDE = {
    "lock": lambda k: rule(k, locked_paths=["two.md"]),
    "rule": lambda k: rule(k, rules=[{"pattern": "two.md", "mode": "deny"}]),
    "rules file by hand": lambda k: ((k.workspace_root / ".kvstudio").mkdir(exist_ok=True), k.guardrails.policy_path.write_text(json.dumps({"locked_paths": ["two.md"]}))),
    "tag": lambda k: (k.workspace_root / "two.md").write_text("---\ntags: [private]\n---\nThe ash grows by the river.\n"),
    "link": lambda k: ((k.workspace_root / "secrets").mkdir(), (k.workspace_root / "two.md").rename(k.workspace_root / "secrets/two.md"), (k.workspace_root / "two.md").symlink_to("secrets/two.md")),
}


@pytest.mark.parametrize("how", HIDE)
def test_hidden_while_the_search_runs(k, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    before = k.mem_search_query("ash river", view=k.model_view())
    assert "two.md" in [h["path"] for h in before["hits"]]
    runs = while_it_runs(k, monkeypatch, lambda _: HIDE[how](k))
    after = k.mem_search_query("ash river", view=k.model_view())
    assert "two.md" not in json.dumps(after) and after["hits"]
    assert after["total_candidates"] == before["total_candidates"] - 1 and len(runs) == 2


def test_cut_while_the_search_runs(k, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "The oak hides a treasure chest.\n" + "The birch grows.\n" * 30
    (k.workspace_root / "oak.md").write_text(text)
    assert "treasure" in json.dumps(k.mem_search_query("oak", view=k.model_view())["hits"])
    while_it_runs(k, monkeypatch, lambda _: k.cut_from_editor("oak.md", 12, 30, text[12:30]))
    hits = k.mem_search_query("oak", view=k.model_view())["hits"]
    assert "oak.md" in [h["path"] for h in hits] and "treasure" not in json.dumps(hits)


def test_no_hits_when_files_are_hidden_again_and_again(k, monkeypatch: pytest.MonkeyPatch) -> None:
    files = ["one.md", "two.md", "src/plain.md"]
    runs = while_it_runs(k, monkeypatch, lambda n: rule(k, locked_paths=files[:n]), times=3)
    out = k.mem_search_query("ash river", view=k.model_view())
    assert out["hits"] == [] and out["total_candidates"] == 0 and len(runs) == 3


def test_rules_and_files_change_all_the_time(k) -> None:
    """Whatever was hidden when a search began and stayed so is in no answer."""
    ws, stop, wrong, rounds = k.workspace_root, threading.Event(), [], 0
    for i in range(12):
        (ws / f"f{i}.md").write_text(f"The ash {i} grows by the river.\n")
    names(k)
    hidden: dict[str, int] = {}  # name -> since which change
    clock, door = [0], threading.Lock()
    faults: list[BaseException] = []

    def changes() -> None:
        dice = random.Random(5)
        try:
            while not stop.is_set():
                f = f"f{dice.randrange(12)}.md"
                if f in hidden:
                    with door:
                        del hidden[f]
                    k.guardrails._policy["locked_paths"] = [p for p in k.guardrails._policy["locked_paths"] if p != f]
                else:
                    k.guardrails._policy["locked_paths"] = [*k.guardrails._policy["locked_paths"], f]
                    with door:
                        clock[0] += 1
                        hidden[f] = clock[0]
                stop.wait(0.002)
        except BaseException as e:
            faults.append(e)

    t = threading.Thread(target=changes)
    t.start()
    try:
        while (rounds < 60 or clock[0] < 60) and not faults:
            with door:
                before = dict(hidden)
            out = json.dumps(k.mem_search_query("ash river", view=k.model_view(), top_k=30))
            with door:
                wrong += [f for f, at in before.items() if hidden.get(f) == at and f'"{f}"' in out]
            rounds += 1
    finally:
        stop.set()
        t.join()
    assert not faults and not wrong


# --- the index ---


def test_the_index_of_words_finds_every_file_that_holds_a_name(k, monkeypatch: pytest.MonkeyPatch) -> None:
    (k.workspace_root / "deep.py").write_text("import os\n\nclass Door:\n    def lost_connection(self):\n        return 1\n")
    (k.workspace_root / "user.py").write_text("from deep import Door\n\nDoor().lost_connection()\n")
    (k.workspace_root / "door.ts").write_text("export class Door {\n  lost_connection() {\n    return 1;\n  }\n}\n")
    asks = ["lost_connection", "Door.lost_connection", "`Door`", "deep.py", "src/plain.md user.py", "deep.py and lost_connection", "lost_connection other_name some_name"]

    def answers() -> list[object]:
        return [k.mem_search_query(q, view=k.model_view())["hits"] for q in asks]

    quick = answers()
    monkeypatch.setattr(k.mem_search, "_pieces_with", lambda *_, **__: k.mem_search._pieces("1"))  # all are looked through
    assert answers() == quick and all("named" in hits[0]["rrf_breakdown"] for hits in quick)
    monkeypatch.undo()
    many = " ".join(f"some_name_{i}" for i in range(1500))
    assert names(k, f"{many} lost_connection")[0] in ("deep.py", "door.ts")


DEFINED = {
    "a.ts": "import { cost } from './b';\nexport const cost = (n) => n;\nclass Shop {\n  cost(a, (b)) {\n  }\n  async cost(\n    a: string,\n  ): Promise<void> {\n  }\n  cost = () => 1;\n}\ncost();\nfunction cost() {}\n",
    "a.cpp": "int cost(int a,\n         int cost) {\n  return cost(a);\n}\n#define cost 1\nstruct cost {\n};\nvoid Shop::cost() const {\n}\nif (cost(1)) {\n}\nstatic const int cost = 3;\n",
    "a.rs": "pub fn cost() {}\nimpl Shop {\n    pub(crate) const cost: u8 = 1;\n    fn costs() {}\n}\nlet x = cost();\n",
}


@pytest.mark.parametrize("path", DEFINED)
@pytest.mark.parametrize("among", [(), ("cost", "Shop", "other")])
def test_only_lines_with_the_name_are_tried_and_no_definition_is_missed(path: str, among: tuple[str, ...]) -> None:
    text = DEFINED[path] * 3
    want = [m.start() for m in code_names._pattern(path.rpartition(".")[2], "cost").finditer(text)]
    assert len(want) >= 6 and [at for at, _ in code_names.definitions(path, text, "cost", among)] == want


@pytest.mark.parametrize("text, yes", [("const cost = 1", True), ("static  *cost", True), ("x = const\ncost", False), ("myconst cost", False), ("const costs", False), ("cost const cost", True), ("const", False)])
def test_a_word_that_declares_a_name(text: str, yes: bool) -> None:
    assert mem_search._declares(text, "cost") is yes


def test_a_long_report_reads_few_files_and_finds_the_same(k, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of a report of several lines the three best files by name count: the others are not read for it."""
    for i in range(60):
        (k.workspace_root / f"part{i:02}.py").write_text(f"def shared_name():\n    return {i}\n\n\ndef only_{i}():\n    return shared_name()\n" + "press = 1\n" * (60 - i))
    report = "shared_name breaks\n" + "\n".join(f"File part, in only_{i}: press leaks" for i in range(60))
    hits = k.mem_search_query(report, view=k.model_view(), top_k=99)["hits"]
    read, real = [], k.mem_search._defines
    monkeypatch.setattr(k.mem_search, "_defines", lambda chunks, *a: (read.append(chunks[0]["path"]), real(chunks, *a))[1])
    assert k.mem_search_query(report, view=k.model_view(), top_k=99)["hits"] == hits and len(read) == 3
    monkeypatch.setattr(mem_search, "NAMED_IN_REPORT", 10**6)
    every = {h["path"]: h["rrf_breakdown"]["named"] for h in k.mem_search_query(report, view=k.model_view(), top_k=99)["hits"] if "named" in h["rrf_breakdown"]}
    assert len(every) == 60 and all(every[h["path"]] == h["rrf_breakdown"]["named"] == 2.0 for h in hits[:3])


def test_the_index_is_free_for_others_after_an_error(tmp_path: Path) -> None:
    for i in range(5):
        (tmp_path / f"{i}.md").write_text("x")
    index = mem_search.StudioMemSearchIndex(tmp_path / "i.db")

    def read(rel: str, path: Path) -> str:
        if rel == "3.md":
            raise RuntimeError("stop")
        return path.read_text()

    with pytest.raises(RuntimeError):
        index.sync_from_workspace(tmp_path, [f"{i}.md" for i in range(5)], read=read)
    with sqlite3.connect(tmp_path / "i.db", timeout=0.2) as other:
        assert other.execute("SELECT count(*) FROM bricks").fetchone() == (3,)
        other.execute("DELETE FROM bricks")
    index.close()


def test_links_between_files_are_written_when_they_change_and_only_then(tmp_path: Path) -> None:
    index = mem_search.StudioMemSearchIndex(":memory:")
    for f in "abc":
        index.replace_file_brick(entity_id=f, rel_path=f, text=f)
    kept = lambda: [tuple(r) for r in index._conn.execute("SELECT src, dst, rel, weight FROM graph_edges ORDER BY rowid")]
    said = [("a", "b", "imports", None), ("b", "c", "calls", 0.5), ("a", "b", "imports", 0.3), ("a", "a", "calls", None), ("a", "gone", "calls", None)]
    assert index.replace_edges(said) == 3 and kept() == [("b", "c", "calls", 0.5), ("a", "b", "imports", 0.3)]
    writes = index._conn.total_changes
    assert index.replace_edges(said) == 3 and index._conn.total_changes == writes
    assert index.replace_edges([("a", "b", "imports", 0.4)]) == 1 and kept() == [("a", "b", "imports", 0.4)]
    assert index.replace_edges([]) == 0 and kept() == []
