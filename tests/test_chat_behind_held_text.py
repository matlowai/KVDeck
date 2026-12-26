"""`kvdeck chat` stores a new file behind the text that the server read last, as Studio does since December 26.

CPU only. The real runtime and the real client speak to a pretended server that notes the text in front of every file it stores.
The rule itself is tested in test_new_files_cost_little.py, Studio's use of it in test_behind_held_text.py.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVOSRuntime
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from test_after_an_edit import text_of
from test_os_brick_fronts import TITLE, Engine, ask, check, held, repair_all
from test_os_cuts import cut_in_the_studio

FIRST = ["ash", "birch", "cedar", "elm", "fir", "hazel", "larch", "maple"]
OWN = "{} opens with sentence 3 of its own."


def same_beginning(one: str, other: str) -> int:
    low, high = 0, min(len(one), len(other))
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if one[low:mid] == other[low:mid] else (low, mid - 1)
    return low


class Reader(Engine):
    """Counts what it has to read: all of a front that no earlier text began with."""

    def __init__(self) -> None:
        super().__init__()
        self.had: list[str] = []
        self.read, self.counts = 0, True

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract" and self.counts:
            front = body.get("primer_text") or ""
            self.read += len(front) - max((same_beginning(front, had) for had in self.had), default=0)
            self.had.append(front + body["body_text"])
        return super().post(path, body)


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)
    made, root = [], tmp_path / "ws"
    root.mkdir()

    def new(*names: str, counts: bool = True) -> Any:
        engine, adapter = Reader(), HeliosAdapter(base_url="http://127.0.0.1:9")
        engine.counts = counts
        monkeypatch.setattr(adapter, "_post", engine.post)
        for n in [*names, "oak", "pine", "rowan"]:
            (root / f"{n}.md").write_text(text_of(n, "shared"))
        rt: Any = KVOSRuntime(root, adapter, offline=True, enable_time_machine=False)
        rt.engine = engine
        made.append(rt)
        for n in names:
            load(rt, n)
        engine.read = 0
        return rt

    yield new
    for rt in made:
        rt.close()


@pytest.fixture
def rt(start: Callable[..., Any]) -> Any:
    """Eight files, then birch has left and oak has come: oak stands behind the text of birch."""
    rt = start(*FIRST)
    rt.yoink_brick("birch.md", keep_in_ram=False)
    load(rt, "oak")
    assert fronts(rt)["oak"] == FIRST, "else these tests show nothing"
    return rt


def load(rt: Any, *names: str) -> None:
    for n in names:
        rt.mount_file_text(f"{n}.md", (rt.workspace_root / f"{n}.md").read_text())


def fronts(rt: Any) -> dict[str, list[str]]:
    return {name.removesuffix(".md"): [f.removesuffix(".md") for f in files] for name, files in held(rt).items()}


def sent_with(rt: Any, words: str, since: int = 0) -> list[str]:
    return [TITLE.findall(e["body_text"])[0] for e in rt.engine.extracts[since:] if words in (e.get("primer_text") or "") + e["body_text"] and TITLE.findall(e["body_text"])]


def test_only_the_new_file_is_read(rt: Any) -> None:
    assert rt.engine.read == 0
    for _ in range(3):
        load(rt, "pine", "rowan")
        rt.yoink_brick("ash.md")
        load(rt, "ash")
    assert rt.engine.read == 0 and [n for n in fronts(rt) if n != "ash"] == ["cedar", "elm", "fir", "hazel", "larch", "maple", "oak", "pine", "rowan"]
    check(rt)


def test_without_the_rule_all_is_read_again(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bf, "READ_FRONTS", False)
    rt = start(*FIRST)
    rt.yoink_brick("birch.md", keep_in_ram=False)
    load(rt, "oak")
    assert fronts(rt)["oak"] == [n for n in FIRST if n != "birch"] and rt.engine.read > 0


def test_no_more_text_of_files_that_left_than_the_rule_allows(start: Any) -> None:
    rt = start(*FIRST)
    for n in ("birch", "elm", "hazel"):
        rt.yoink_brick(f"{n}.md", keep_in_ram=False)
    load(rt, "oak")
    assert fronts(rt)["oak"] == ["ash", "birch", "cedar", "fir", "larch", "maple"] and rt.engine.read > 0, "one of the three, for five loaded files"


def test_loading_a_row_of_files_asks_for_no_plan(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = start("ash")
    monkeypatch.setattr(rt.repairs, "front_of_new", lambda *a: pytest.fail("each file stands behind the last one anyway"))
    for n in FIRST[1:]:
        (rt.workspace_root / f"{n}.md").write_text(text_of(n, "shared"))
    load(rt, *FIRST[1:])
    assert fronts(rt)["maple"] == FIRST[:-1]


# --- an edit ---------------------------------------------------------------------------------------


def test_a_new_file_that_is_edited_keeps_its_front(rt: Any) -> None:
    rt.tools.write("oak.md", text_of("oak", "changed"))
    assert fronts(rt)["oak"] == FIRST and rt.engine.read == 0
    rt.tools.write("cedar.md", text_of("cedar", "changed"))
    assert "changed" in rt.engine.held[rt._handles["cedar.md"]][1] and "birch" not in fronts(rt)["cedar"], "it had left after cedar was stored"
    check(rt)


def test_text_that_has_changed_since_is_not_sent_again(rt: Any) -> None:
    """Birch had left with a line that the file on the disk has no more."""
    (rt.workspace_root / "birch.md").write_text(text_of("birch", "shared").replace(OWN.format("birch") + "\n", ""))
    n = len(rt.engine.extracts)
    load(rt, "pine")
    rt.tools.write("oak.md", text_of("oak", "changed"))
    assert not sent_with(rt, OWN.format("birch"), n) and "birch" not in fronts(rt)["pine"] + fronts(rt)["oak"]
    check(rt)


@pytest.mark.parametrize("how", ["deleted", "renamed"])
def test_a_file_that_is_gone_from_the_disk_stands_in_no_new_front(rt: Any, how: str) -> None:
    birch = rt.workspace_root / "birch.md"
    birch.unlink() if how == "deleted" else birch.rename(birch.with_name("other.md"))
    n = len(rt.engine.extracts)
    load(rt, "pine")
    assert not sent_with(rt, OWN.format("birch"), n)


# --- hidden, cut -----------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["hidden", "cut"])
def test_no_trace_of_a_file_that_left_and_is_taken_away(rt: Any, how: str) -> None:
    secret, n = OWN.format("birch") + "\n", len(rt.engine.extracts)
    if how == "hidden":
        (rt.workspace_root / ".kvstudio").mkdir(exist_ok=True)
        (rt.workspace_root / ".kvstudio/guardrails.json").write_text(json.dumps({"rules": [{"pattern": "birch.md", "mode": "deny"}]}))
    else:
        cut_in_the_studio(rt.workspace_root, "birch.md", what=secret)
    load(rt, "pine")
    ask_quietly(rt)
    repair_all(rt)
    assert not sent_with(rt, secret, n)
    assert not [h for h in rt._active_engine_ids() if secret in "".join(map(str, rt.engine.held[h]))]
    check(rt)


def ask_quietly(rt: Any) -> None:
    rt.follow_cuts()  # what a question does first


# --- files that come back, and any row of steps ----------------------------------------------------


@pytest.mark.parametrize("parked", [False, True])
def test_a_file_that_comes_back(start: Any, parked: bool) -> None:
    rt = start(*FIRST)
    rt.yoink_brick("birch.md", keep_in_ram=parked)
    load(rt, "oak")
    n = len(rt.engine.extracts)
    rt.reload_brick("birch.md") if parked else load(rt, "birch")
    assert len(rt.engine.extracts) - n <= 1 and rt.engine.read == 0
    load(rt, "pine")
    assert sorted(fronts(rt)["pine"]) == sorted([*FIRST, "oak"]) and rt.engine.read == 0
    assert repair_all(rt) == 0
    check(rt)


def test_a_file_that_others_stand_behind_does_not_go_behind_them(start: Any) -> None:
    rt = start("ash", "birch", "cedar", "elm")
    rt.yoink_brick("ash.md")
    rt.reload_brick("ash.md")  # the last one in the deck now
    rt.yoink_brick("cedar.md", keep_in_ram=False)
    load(rt, "cedar")
    assert sorted(fronts(rt)["cedar"]) == ["ash", "birch"]
    check(rt)


def test_any_row_of_steps_leaves_every_file_with_a_front_of_its_own(start: Any) -> None:
    assert sum(any_row(start, seed) for seed in range(12)) > 100, "else this test shows nothing new"


def any_row(start: Any, seed: int) -> int:
    """How often a loaded file stood behind one that had left before it came."""
    rnd, names = random.Random(seed), [*FIRST, "oak", "pine", "rowan"]
    rt, marks, seen_left = start(*names[:8]), [], 0
    for step in range(80):
        f = f"{rnd.choice(names)}.md"
        do = rnd.choice(["read", "read", "read", "read", "read", "write", "park", "drop", "reload", "mark", "switch", "gc", "repair"])
        if do == "read":
            rt.tools.read(f)
        elif do == "write":
            rt.tools.write(f, text_of(f[:-3], f"line {rnd.randrange(3)} of now"))
        elif do in ("park", "drop") and f in rt._mounted:
            rt.yoink_brick(f, keep_in_ram=do == "park")
        elif do == "reload" and f in rt._handles:
            rt.reload_brick(f)
        elif do == "mark":
            marks.append(rt.bookmark_session(f"m{step}").node_id)
        elif do == "switch" and marks:
            rt.switch_session(rnd.choice(marks))
        elif do == "gc":
            rt.garbage_collect()
        elif do == "repair":
            while rt.repairs.step() == bf.REPAIR_SECONDS:
                pass
        ids = rt._active_engine_ids()
        assert not rt.engine.refusal({"kvlink_brick_ids": ids, "kvlink_compose_mode": rt._sync_bus_view()["compose_mode"]})
        behind = [rt.engine.held[i][0] for i in ids[1:]]
        assert len(set(behind)) == len(behind), (seed, step, do)
        seen_left += sum(bool(rt._compiled[rt._handles[i]].left) for i in rt._mounted)
    return seen_left


# --- a large deck ----------------------------------------------------------------------------------


def test_the_reckoning_is_quick_in_a_large_deck(start: Any) -> None:
    """150 files, two of them gone, ten new ones. Processor time of KVDeck, which a person would wait for."""
    many = [f"file{i:03}" for i in range(150)]
    rt = start(*many, counts=False)
    for n in many[3:5]:
        rt.yoink_brick(f"{n}.md", keep_in_ram=False)
    new = [f"new{i}" for i in range(10)]
    for n in new:
        (rt.workspace_root / f"{n}.md").write_text(text_of(n, "shared"))
    ask_quietly(rt)
    spent = []
    plan = rt.repairs.front_of_new

    def timed(*a: Any) -> Any:
        t = time.thread_time()
        try:
            return plan(*a)
        finally:
            spent.append(time.thread_time() - t)

    rt.repairs.front_of_new = timed
    load(rt, *new)
    assert len(spent) == 10 and all(len(f) > 149 for n, f in fronts(rt).items() if n in new)
    assert sum(spent[1:]) / 9 < 1.0, "seconds a file"
