"""Where a new file is stored, so that little is read again. CPU only: `FrontStore` with a server that is only counted."""
from __future__ import annotations

import random

import pytest

from kvlink.studio import brick_fronts as bf

SLOT0 = "the names of the project\n" * 8


def words(name: str, n: int = 60) -> str:
    r = random.Random(name)
    return f"### FILE: {name}\n" + "\n".join(" ".join(f"w{r.randrange(10**6)}" for _ in range(9)) for _ in range(n)) + "\n"


class Deck:
    """The loaded files in order, their pieces, and what a server that goes on from every end of a front or a piece has read."""

    def __init__(self) -> None:
        self.store, self.text, self.has, self.ends = bf.FrontStore(None), {}, set(), {SLOT0}
        self.before: list[str] = []

    def ask(self, *names: str, may_see=lambda p, t: True, **more) -> dict[str, list[str]]:
        texts: dict[str, str] = {}
        slot0 = bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, SLOT0, texts)
        bricks = [{"id": n, "file": n, "kind": "file", "tier": "T1"} for n in names]
        body = {n: self.text.setdefault(n, words(n)) for n in names}
        plan = self.store.plan(
            bricks, body, slot0, texts, may_see=may_see, joined_before=self.before,
            stored=lambda i, front: (i, body[i], str(front)) in self.has, **more,
        )
        self.read = 0
        for n in sorted(names, key=lambda n: len(plan[n][1]["files"])):
            front = str(plan[n][0])
            if (n, body[n], front) not in self.has:
                self.read += len(front) - max(len(e) for e in self.ends if front.startswith(e))
                self.has.add((n, body[n], front))
                self.ends |= {front, front + body[n]}
        self.store.publish({n: r for n, (_, r) in plan.items()}, texts, {n: bf.sha(t) for n, t in body.items()}, {})
        self.before = list(names)
        return {n: [p["id"] for p in r["files"]] for n, (_, r) in plan.items()}


@pytest.fixture(params=["today", "read"])
def way(request, monkeypatch) -> str:
    monkeypatch.setattr(bf, "READ_FRONTS", request.param == "read")
    return request.param


OLD = [f"old{i}" for i in range(8)]


def test_new_files_between_old_ones(way) -> None:
    d = Deck()
    d.ask(*OLD)
    assert d.read == 0
    fronts = d.ask("new1", *OLD[:4], "new2", *OLD[4:], "new3")
    size = len(d.text["old0"])
    if way == "today":  # new1 stands first in the next fronts, so all is read again, once for each file
        assert fronts["new3"][0] == "new1" and d.read > 14 * size
    else:
        assert fronts["new3"] == [*OLD, "new1", "new2"] and d.read == 0
    again = d.ask("new1", *OLD[:4], "new2", *OLD[4:], "new3")
    assert again == fronts and d.read == 0


def test_the_next_question_goes_on_where_the_last_one_ended(way) -> None:
    d = Deck()
    d.ask(*OLD)
    d.ask("new1", *OLD)
    fronts = d.ask("new1", "new2", *OLD)
    assert (d.read == 0) == (way == "read")
    if way == "read":
        assert fronts["new2"] == [*OLD, "new1"]


def test_files_have_left(way) -> None:
    d = Deck()
    d.ask(*OLD)
    fronts = d.ask(*OLD[1:], "new1")
    if way == "read":
        assert fronts["new1"] == OLD and d.read == 0
        assert d.store.stale({n: bf.sha(d.text[n]) for n in [*OLD[1:], "new1"]}) == []
        assert "new1" not in d.store.stale({n: bf.sha(d.text[n]) for n in [*OLD[3:], "new1"]}), "old0 had left before it was stored"
        assert "new1" in d.store.stale({n: bf.sha(d.text[n]) for n in [*OLD[4:], "new1"]}), "three have left since"
    else:
        assert fronts["new1"] == OLD[1:] and d.read > 6 * len(d.text["old0"])


def test_the_front_ends_before_a_file_that_left_and_shares_wording(way) -> None:
    d = Deck()
    d.text["new1"] = words("new1") + "\n".join(words("old3").split("\n")[5:10]) + "\n"
    d.ask(*OLD)
    left = [n for n in OLD if n != "old3"]
    waiting: list[str] = []
    fronts = d.ask(*left, "new1", waiting=waiting)
    assert "old3" not in fronts["new1"] and set(fronts["new1"]) == set(left) and not waiting
    d.ask(*left, "new1", waiting=waiting)
    assert not waiting, "it would be stored again at once"


def test_the_front_ends_before_a_file_that_has_changed(way) -> None:
    d = Deck()
    d.ask(*OLD)
    old_text = d.text["old2"]
    d.text["old2"] = old_text.replace("w", "v", 1).replace("old2", "old2", 1) + "one more line\n"
    d.ask(*OLD)
    d.ask(*OLD, "new1")
    front = next(f for n, _, f in d.has if n == "new1")
    assert d.text["old2"] in front and "one more line" in front and front.count("### FILE: old2") == 1


def test_the_front_ends_before_the_old_text_of_a_file_that_has_changed_and_left(way) -> None:
    """The last text the server read has it from before the change. Behind it the new file would have to be stored again at once."""
    d = Deck()
    d.ask(*OLD)
    d.text["old2"] += "one more line\n"
    d.text["old2"] = d.text["old2"].replace("w", "v", 1)
    d.ask(*OLD)
    left = [n for n in OLD if n != "old2"]
    now = bf.sha(d.text["old2"])
    d.store.publish({}, {now: d.text["old2"]}, {n: bf.sha(d.text[n]) for n in left}, {"old2": now})
    fronts = d.ask(*left, "new1")
    assert "old2" not in fronts["new1"] and set(fronts["new1"]) == set(left)


def test_what_may_not_be_seen_stands_in_no_front(way) -> None:
    d = Deck()
    d.ask(*OLD)
    fronts = d.ask(*OLD[1:], "new1", may_see=lambda p, t: p["id"] != "old0")
    assert "old0" not in fronts["new1"] and all("### FILE: old0\n" not in f for n, _, f in d.has if n == "new1")


def test_a_forgotten_file_stands_in_no_front(way) -> None:
    d = Deck()
    d.ask(*OLD)
    d.store.forget("old5", ["old5"])
    fronts = d.ask(*[n for n in OLD if n != "old5"], "new1")
    assert "old5" not in fronts["new1"]


def share_of_left(d: Deck, fronts: dict[str, list[str]], new: str) -> float:
    size = lambda names: sum(len(d.text[n]) for n in names)  # noqa: E731
    loaded = [n for n in fronts[new] if n in fronts]
    return size([n for n in fronts[new] if n not in fronts]) / size(loaded)


def test_text_of_left_files_is_at_most_about_a_third_of_the_loaded_text(way) -> None:
    """Three of twelve files have left: 3 to 9 is within the limit. With four, 4 to 8, the front ends before the third of them."""
    twelve = [f"old{i}" for i in range(12)]
    d = Deck()
    d.ask(*twelve)
    fronts = d.ask(*twelve[3:], "new1")
    if way == "read":
        assert 0.32 < share_of_left(d, fronts, "new1") < bf.MOST_LEFT and d.read == 0
    d = Deck()
    d.ask(*twelve)
    fronts = d.ask(*[n for n in twelve if n not in ("old2", "old4", "old6", "old8")], "new1")
    assert share_of_left(d, fronts, "new1") <= bf.MOST_LEFT < 4 / 8
    if way == "read":
        assert fronts["new1"][:6] == twelve[:6] and set(fronts["new1"][6:]) == {"old7", "old9", "old10", "old11"}
        assert 3.5 * len(d.text["old0"]) < d.read < 4.5 * len(d.text["old0"]), "only what stands behind that place is read"


def test_a_long_session_stays_under_the_limit_and_reads_all_only_now_and_then(way) -> None:
    """Forty rounds: one file leaves, one comes."""
    d, names, reads = Deck(), [f"old{i}" for i in range(20)], []
    d.ask(*names)
    for n in range(40):
        names = [*names[1:], f"new{n}"]
        fronts = d.ask(*names)
        reads.append(d.read / len(d.text["old0"]))
        assert share_of_left(d, fronts, f"new{n}") <= bf.MOST_LEFT if way == "read" else True
    if way == "read":
        assert sum(r > 0.5 for r in reads) <= 12 and sum(reads) < 160, reads
    else:
        assert sum(reads) > 600


def gone_and_back(d: Deck) -> list[str]:
    d.ask(*OLD)
    first = d.ask(*OLD, "x", "new1")["new1"]
    d.ask(*OLD, "new2")
    assert first == [*OLD, "x"]
    return first


def test_a_file_that_comes_back_without_its_piece(way) -> None:
    d = Deck()
    first = gone_and_back(d)
    d.has = {h for h in d.has if h[0] != "new1"}
    d.ends = {e for e in d.ends if "### FILE: x\n" not in e}  # the server has only its last text
    fronts = d.ask(*OLD, "new2", "new1")
    if way == "read":
        assert fronts["new1"] == [*OLD, "new2"] and d.read == 0
        assert d.ask(*OLD, "new2", "new1") == fronts and d.read == 0
    else:
        assert fronts["new1"] == first and d.read > 0


def test_a_file_that_comes_back_with_its_piece_keeps_it(way) -> None:
    d = Deck()
    first = gone_and_back(d)
    assert d.ask(*OLD, "new2", "new1")["new1"] == first and d.read == 0


def test_an_edited_file_keeps_its_front(way) -> None:
    d = Deck()
    d.ask(*OLD)
    d.text["old4"] += "a new line\n"
    assert d.ask(*OLD)["old4"] == OLD[:4]


def test_not_more_files_that_hide_each_other_or_miss_one(monkeypatch) -> None:
    """Files come, go, change and lose their pieces at random. Of two files that share wording never each may stand behind the
    other, and no front may hold wording that has left. The rule of today leaves a few such pairs: here not more."""
    found = {}
    for way in ("today", "read"):
        monkeypatch.setattr(bf, "READ_FRONTS", way == "read")
        pairs = missing = 0
        for seed in range(60):
            r, d = random.Random(seed), Deck()
            every = [f"f{i}" for i in range(14)]
            for n in every[::3]:  # these share wording
                d.text[n] = words(n) + words("shared", 6).split("\n", 1)[1]
            for step in range(10):
                names = r.sample(every, r.randrange(2, 12))
                if r.random() < 0.3:
                    d.text[n := r.choice(names)] = d.text.get(n, words(n)) + f"line {step}\n"
                if r.random() < 0.3:
                    d.has = {h for h in sorted(d.has) if r.random() < 0.6}
                fronts = d.ask(*names)
                now, texts = {n: bf.sha(d.text[n]) for n in names}, {bf.sha(t): t for t in d.text.values()}
                for a in names:
                    assert a not in fronts[a] and len(set(fronts[a])) == len(fronts[a])
                    pairs += sum(b in names and a in fronts[b] and d.store.shares(now[a], now[b], texts) for b in fronts[a])
                    missing += bool(d.store.missing(d.store.recs[a], now[a], now, texts))
        found[way] = pairs, missing
    assert found["read"][0] <= found["today"][0] and found["read"][1] <= found["today"][1], found
    print(found)


def test_a_piece_for_another_prompt_counts_as_stored() -> None:
    """The coding agent asks with a prompt of its own. The files of the chat keep their fronts then."""
    from kvlink.studio.adapters import HeliosAdapter

    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    ad._post = lambda path, body, timeout=0: (200, {"n_tokens": 64, "n_pages": 1})
    ad.extract_brick("ent_a", "the text\n", "prompt of the chat", primer_text="the front\n", model_id="m")
    assert ad.has_piece("ent_a", "the text\n", "the front\n")
    assert not ad.has_piece("ent_a", "the text\n", "another front\n")
    assert not ad.has_piece("ent_a", "another text\n", "the front\n") and not ad.has_piece("ent_b", "the text\n", "the front\n")


def test_a_file_that_left_and_is_hidden_now_stands_in_no_new_front(monkeypatch) -> None:
    """Only the record of a file that is not loaded names it: the pieces of the loaded files never read it."""
    monkeypatch.setattr(bf, "READ_FRONTS", False)
    d = Deck()
    d.text["secret"] = words("secret", 20)
    d.ask("a", "b")
    d.ask("a", "q", "c")
    d.ask("a", "secret", "b", "c", "x")
    d.store.recs = {i: r for i, r in d.store.recs.items() if i != "secret"}  # the front of its own piece would do just as well
    assert [p["id"] for p in d.store.recs["x"]["files"]] == ["a", "secret", "b", "c"]
    monkeypatch.setattr(bf, "READ_FRONTS", True)
    assert "secret" in d.ask("a", "b", "c", "new1")["new1"], "else this test shows nothing"
    assert "secret" not in d.ask("a", "b", "c", "new2", may_see=lambda p, t: p["id"] != "secret")["new2"]
    assert not [1 for n, _, front in d.has if n == "new2" and "### FILE: secret" in front]
