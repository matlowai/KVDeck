"""What Studio does before every question must not grow with the square of the files, and nothing hidden may get through because
an answer was remembered: a rule, a tag or a file changes between two questions, in Studio or from outside.

Speed is counted in calls, not in seconds.
"""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio import full_card
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.graph import ContextLens
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import CallerView, StudioKernel
from test_brick_fronts import PageServer
from test_os_brick_fronts import source


class Deck:
    """A studio with real files in front of a pretended model server that keeps what it was given."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: int, load: bool = True) -> None:
        self.ws, self.chats = tmp_path / "ws", []
        (self.ws / "src").mkdir(parents=True)
        self.names = [f"src/part{n}.py" for n in range(files)]
        for n, name in enumerate(self.names):
            (self.ws / name).write_text(source(f"part{n}.py", 10 * n + 7))
        self.server, ad = PageServer(), HeliosAdapter(base_url="http://127.0.0.1:9")
        monkeypatch.setattr(ad, "_post", self.server.post)
        monkeypatch.setattr(ad, "health", lambda: {"live": True, "model_id": "m"})
        monkeypatch.setattr(ad, "metrics", lambda: {})
        monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"status": 200, "data": {"bricks": [{"brick_id": h} for h in self.server.held]}})

        def stream_completion(messages: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
            self.chats.append((messages, list(brick_ids or [])))
            yield {"type": "content", "delta": "Yes.", "tokens": 1}
            yield {"type": "done", "stats": {}}

        monkeypatch.setattr(ad, "stream_completion", stream_completion)
        guard = GuardrailsEngine(self.ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "floor.json")
        self.k = StudioKernel(self.ws, adapter=ad, state_dir=tmp_path / "state", guardrails=guard)
        for name in self.names if load else ():
            self.k.mount_file(name)

    def ask(self) -> str:
        """All text that the model has in front of it for this question, bricks and what stands in front of them included."""
        before = len(self.chats)
        for name, payload in self.k.stream_chat("What is hidden_size?", enable_tools=False, context_mode="kv_os"):
            assert name != "error", payload
        assert len(self.chats) == before + 1
        return self.seen(*self.chats[-1])

    def compose(self, policy: Any) -> str:
        req = policy.compose()
        return self.seen(req.messages, req.brick_ids)

    def seen(self, messages: Any, handles: Any) -> str:
        return json.dumps(messages) + "".join(str(part) for h in handles or () for part in self.server.held[h])

    def id_of(self, name: str) -> str:
        return next(b["id"] for b in self.k.active_bricks if b.get("file") == name)

    def policy(self, **changed: Any) -> None:
        guard = self.k.guardrails
        guard.update_policy({**guard.get_policy(), **changed}, {"X-Studio-Human-Token": guard.human_token, "Host": "127.0.0.1"})


@pytest.fixture
def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Deck]]:
    made: list[Deck] = []

    def make(files: int = 4, **how: Any) -> Deck:
        made.append(Deck(tmp_path / str(len(made)), monkeypatch, files, **how))
        return made[-1]

    yield make
    for d in made:
        d.k.close()


def by_hand(d: Deck, **rules: Any) -> None:
    path = d.k.guardrails.policy_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules))


def lens(d: Deck) -> None:
    d.k.graph.entities[d.id_of("src/part1.py")].tags = ["draft"]
    d.k.graph.save_lens(ContextLens(id="strict", name="Strict", extra_deny_tags=["draft"]))
    d.k.active_lens_id = "strict"


def link(d: Deck) -> None:
    outside = d.ws.parent / "outside.py"
    (d.ws / "src/part1.py").rename(outside)
    (d.ws / "src/part1.py").symlink_to(outside)


def moved_and_tagged(d: Deck) -> None:
    """The entity gets another address in place, and only then the tag."""
    d.k.guardrails._policy["deny_tags"] = ["secret"]
    (d.ws / "src/part1.py").rename(d.ws / "src/new1.py")
    assert d.k.graph.move_file("src/part1.py", "src/new1.py")
    ent = next(e for e in d.k.graph.entities.values() if e.uri == "file://src/new1.py")
    ent.tags = ["secret"]
    for b in d.k.active_bricks:
        if b.get("file") == "src/part1.py":
            b["file"] = "src/new1.py"


HIDE = {
    "locked in Studio": lambda d: d.policy(locked_paths=["src/part1.py"]),
    "locked by hand": lambda d: by_hand(d, locked_paths=["src/part1.py"]),
    "rule by hand": lambda d: by_hand(d, rules=[{"pattern": "**/part1.py", "mode": "deny"}]),
    "tag in the file": lambda d: (d.ws / "src/part1.py").write_text("---\ntags: [spoiler_locked]\n---\n" + source("part1.py")),
    "lens": lens,
    "a link that leads out": link,
    "moved and tagged": moved_and_tagged,
}


@pytest.mark.parametrize("how", list(HIDE))
@pytest.mark.parametrize("who", ["chat", "agent", "second reader"])
def test_what_is_hidden_between_two_questions_is_not_in_the_next_one(deck: Callable[..., Deck], how: str, who: str) -> None:
    d = deck()
    if how == "tag in the file":
        d.policy(deny_tags=["spoiler_locked"])
    policy = CodingAgentRunner(d.k).policy
    strict = CallerView(principal="agent", view_id="r2", strip_summaries=True)

    def ask() -> str:
        if who == "agent":
            return d.compose(policy)
        if who == "second reader":
            list(d.k.stream_chat("And you?", enable_tools=False, context_mode="kv_os", view=strict))
            return d.seen(*d.chats[-1])
        return d.ask()

    for _ in range(2):  # the second time nothing has changed, and everything that is kept is in use
        assert '"part1"' in ask().replace("\\", "") and "part2" in ask()
    HIDE[how](d)
    after = ask().replace("\\", "")
    assert ('"part1"' if how == "moved and tagged" else "part1") not in after and '"part2"' in after  # its old name hides nothing


def test_a_rule_counts_from_the_next_pass_over_the_files_on(deck: Callable[..., Deck]) -> None:
    d = deck(2)
    guard, view = d.k.guardrails, d.k.model_view()
    with guard.one_look():
        assert d.k.is_path_visible_in_view("src/part1.py", view)
    by_hand(d, locked_paths=["src/part1.py"])
    assert d.k.loaded_files(view) == {"src/part0.py"}
    with pytest.raises(KeyError), guard.one_look():
        guard.denied_tags()
        raise KeyError
    by_hand(d, locked_paths=["src/part0.py", "src/part1.py"], deny_tags=["late"])
    assert d.k.loaded_files(view) == set() and "late" in guard.denied_tags()


def test_hidden_right_before_the_request_leaves(deck: Callable[..., Deck], monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything was looked at, then a rule changes. The last look is a new one."""
    d = deck()
    d.ask()
    real, done = d.k._compose_chat_context, []

    def compose(*a: Any, **kw: Any) -> Any:
        out = real(*a, **kw)
        if not done:
            done.append(by_hand(d, locked_paths=["src/part1.py"]))
        return out

    monkeypatch.setattr(d.k, "_compose_chat_context", compose)
    assert "part1" not in d.ask() and done


def counted(monkeypatch: pytest.MonkeyPatch, calls: Counter, where: Any, name: str) -> None:
    real = getattr(where, name)

    def count(*a: Any, **kw: Any) -> Any:
        calls[name] += 1
        return real(*a, **kw)

    monkeypatch.setattr(where, name, count)


def test_a_question_looks_at_every_file_a_few_times_and_at_the_rules_a_fixed_number_of_times(
    deck: Callable[..., Deck], monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = []
    for files in (6, 18):
        d, calls = deck(files), Counter()
        d.ask(), d.ask()
        with monkeypatch.context() as m:
            counted(m, calls, d.k.guardrails, "evaluate_path_mode")
            counted(m, calls, d.k.guardrails, "_look_again")
            counted(m, calls, d.k.graph, "get_entity")
            counted(m, calls, d.k, "refresh_catalog")
            counted(m, calls, ast, "parse")
            d.ask()
        assert calls["evaluate_path_mode"] <= 9 * files + 10, calls
        assert not calls["parse"] and not calls["refresh_catalog"] and not calls["get_entity"], calls
        found.append(calls["_look_again"])
    assert found[1] <= found[0] + 6, found


def test_one_more_file_puts_only_its_own_front_together(deck: Callable[..., Deck], monkeypatch: pytest.MonkeyPatch) -> None:
    """Every brick has all files before it in front of it. Joining those texts for every brick with every file that is
    loaded was most of the time that loading a folder took."""
    made = []
    for files in (5, 15):
        d = deck(files)
        (d.ws / "src/more.py").write_text(source("more.py", 5))
        with monkeypatch.context() as m:
            calls: Counter = Counter()
            real = bf.chain
            m.setitem(bf.RECIPES, "chain", lambda *a: (calls.update(chain=1), real(*a))[1])
            counted(m, calls, d.k, "refresh_catalog")
            d.k.mount_file("src/more.py")
        made.append(calls["chain"])
        assert not calls["refresh_catalog"]
        assert '"more"' in d.ask().replace("\\", "")
    assert made[1] == made[0] <= 6, made


def test_the_server_gets_the_same_names_whether_the_text_or_its_hash_is_at_hand(deck: Callable[..., Deck]) -> None:
    d = deck(5)
    d.k.sync_kv()
    held, handles = dict(d.server.held), dict(d.k._active_helios_ids)
    ad = d.k.adapter
    ad._late_sums.clear(), ad._extracted_cache.clear(), ad._id_to_key.clear()
    d.k._fronts._sums.clear()
    d.k._last_sync_fast_key = None
    d.server.held.clear()
    d.k.sync_kv()
    assert d.k._active_helios_ids == handles and {h: d.server.held[h] for h in handles.values()} == {h: held[h] for h in handles.values()}
    late = bf.LateText(lambda: "a front", {}, ("x",))
    assert (str(late), late.sha) == ("a front", bf.sha("a front"))


def test_the_catalogue_names_no_file_that_was_hidden(deck: Callable[..., Deck]) -> None:
    d = deck()
    names = lambda: {r["id"] for r in d.k.catalog.execute_plan({"from": "bricks", "limit": 50})["rows"]}  # noqa: E731
    loaded, taken_out, other = (d.id_of(f"src/part{n}.py") for n in (1, 2, 3))
    d.k.evict_brick(taken_out)
    d.k.query_catalog(kql="bricks | limit 5")
    assert {loaded, taken_out, other} <= names()
    by_hand(d, locked_paths=["src/part1.py"])
    d.ask()
    assert not {loaded} & names() and {taken_out, other} <= names()
    by_hand(d, locked_paths=["src/part1.py", "src/part2.py"])
    d.k.mount_file("src/part0.py")
    assert not {loaded, taken_out} & names() and other in names()


def test_counting_without_a_fresh_look_shows_nothing_of_a_hidden_file_either(deck: Callable[..., Deck]) -> None:
    d = deck()
    result = d.ws / "experiments/results/r1.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"suite": "s", "arm": "a", "pass_rate": 0.5, "passed": 1, "total": 2, "note": "OF-R1"}))
    count = lambda: json.dumps(d.k.query_catalog(kql="facts | stats count() by text_val | limit 80", refresh=False)["rows"])  # noqa: E731
    d.k.query_catalog(kql="bricks | limit 5")
    assert "OF-R1" in count()
    by_hand(d, locked_paths=["experiments/results/r1.json"])
    d.ask()
    (d.ws / "src/part2.py").write_text(source("part2.py", 44))
    d.ask()
    assert "OF-R1" not in count()


def test_the_table_of_names_follows_the_text_and_forgets(deck: Callable[..., Deck]) -> None:
    from kvlink import join_table

    d = deck()
    d.ask()
    assert "class Config" in d.ask()
    (d.ws / "src/part1.py").write_text(source("part1.py").replace("class Config", "class Renamed"))
    table = json.loads(json.dumps(d.chats[-1][0][-1]["content"]))
    assert "class Renamed" not in table
    d.ask()
    assert "- [src/part1.py] symbols: class Renamed" in d.chats[-1][0][-1]["content"]
    d.k.forget_brick(d.id_of("src/part1.py"))
    assert not any("Renamed" in line for line in join_table._names_known.values())


def test_fronts_share_their_pieces_and_the_file_on_disk_stays_the_same(deck: Callable[..., Deck]) -> None:
    d = deck(5)
    d.k._persist_thread_context(d.k.active_thread_id)
    store = d.k._fronts
    assert len({id(p) for r in store.recs.values() for p in r["files"]}) == len({p["id"] for r in store.recs.values() for p in r["files"]})
    text = store._path.read_text(encoding="utf-8")
    assert text == json.dumps({"version": 1, "bricks": store.recs, "threads": store.threads}, ensure_ascii=False)
    d.k.forget_brick(d.id_of("src/part1.py"))
    assert "part1" not in json.dumps(store._pieces) + store._path.read_text(encoding="utf-8")


def test_entities_are_found_by_their_address(deck: Callable[..., Deck]) -> None:
    graph = deck(3).k.graph
    slow = lambda uri: [e.id for e in graph.entities.values() if e.uri == uri]  # noqa: E731
    graph.upsert_entity({"id": "part-of-it", "kind": "note", "uri": "file://src/part1.py"})
    graph.move_file("src/part1.py", "src/other.py")
    graph.upsert_entity({"id": "part-of-it", "kind": "note", "uri": "file://src/part2.py"})
    graph.remove_entity(slow("file://src/part0.py")[0])
    for name in ("part0", "part1", "part2", "other"):
        uri = f"file://src/{name}.py"
        assert [e.id for e in graph.entities.at(uri)] == slow(uri), name


def test_a_file_named_in_a_question_is_found_as_before() -> None:
    files = ["src/a.py", "src/A.py", "docs/a.py.md", "src/long_a.py", "x/b.py"]
    assert full_card.named_in("Look at SRC/a.py, then b.py, not at my_b.py", files) == ["src/a.py", "src/A.py", "x/b.py"]
    assert full_card.named_in("long_a.python and docs/a.py.mdx", files) == []

