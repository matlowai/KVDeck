"""Which file the quiet time renews first after an edit. While the files behind old lines are too many to go along as text, a question uses
them as they are stored. So these come first: those that have a lost line themselves, and then the fewest after which the rest can go
as text. Files that lack wording go as text anyway.

One rule for the studio and for `kvdeck chat`: `after_edit.renew_first`. CPU only, with the pretended servers of the neighbouring tests.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import after_edit
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import Server, as_the_server_can, ask, quiet, server, text_of, told, events_of  # noqa: F401 (fixture)
from test_os_brick_fronts import runtime, serve, source, ws  # noqa: F401 (fixtures)

SHARED = "All of us walk down to the river before the sun is up and count the boats that came in at night.\n"
OLD, NEW = "from store import read_all", "from store.fast import read_all"
# deck: ash is edited; "lacks" shares its long sentence and waits for it; "same" has the line that ash loses; the others only stand behind it
DECK = {"ash": SHARED, "tiny": "", "lacks": SHARED, "large": "It grows by the river. \n" * 200, "middle": "It grows by the lake. \n" * 80, "same": ""}


# Behind stored pieces they are renewed from the front of the chain to its end, whatever they hold: one that has read an old line itself
# cannot stand before the others, and the one that lacks wording would have to be stored once more
CHAIN = ["tiny", "lacks", "large", "middle", "same"]


def body(name: str) -> str:
    return text_of(name, OLD if name in ("ash", "same") else "", "".join(f"{name}: {row}\n" for row in DECK[name].splitlines()) if name in ("large", "middle") else DECK[name])


# ---------------------------------------------------------------- the rule


def test_the_fewest_in_the_order_of_the_deck() -> None:
    tokens = {"a": 10, "b": 50, "c": 5, "d": 60, "e": 20}
    due = list(tokens)
    assert after_edit.renew_first(due, tokens, 145) == [], "they all go as text already"
    assert after_edit.renew_first(due, tokens, 144) == ["d"]
    assert after_edit.renew_first(due, tokens, 40) == ["b", "d"], "not the largest first: every front goes on where the last one ended"
    assert after_edit.renew_first(due, tokens, 0) == due == after_edit.renew_first(due, tokens, -5)


def test_those_with_a_lost_line_of_their_own_come_before_the_fewest() -> None:
    tokens = {"a": 10, "b": 50, "c": 5, "d": 60, "e": 20}
    assert after_edit.renew_first(list(tokens), tokens, 40, {"c", "e"}) == ["c", "e", "b", "d"]
    assert after_edit.renew_first(list(tokens), tokens, 90, {"d"}) == ["d"]
    assert after_edit.renew_first(list(tokens), tokens, 145, {"d"}) == [], "as text they do no harm"


def test_without_the_setting_or_a_known_speed_nothing_goes_as_text() -> None:
    assert after_edit.most_text("off", 20_000) == 0 == after_edit.most_text("text", 0.0)
    assert after_edit.most_text("text", 20_000) == after_edit.most_text("note", 20_000) == 20_000 * after_edit.MOST_SECONDS


# ---------------------------------------------------------------- the studio


@pytest.fixture
def k(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:  # noqa: F811
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    folder = tmp_path / "studio_ws"
    folder.mkdir()
    for n in DECK:
        (folder / f"{n}.md").write_text(body(n), encoding="utf-8")
    kernel = StudioKernel(folder, adapter=HeliosAdapter(server.url), guardrails=GuardrailsEngine(folder, audit_path=tmp_path / "a.jsonl"), state_dir=tmp_path / "state")
    as_the_server_can(kernel, server)
    for n in DECK:
        kernel.mount_file(f"{n}.md")
    ask(kernel)
    quiet(kernel)
    yield kernel
    kernel.close()


def sizes(k: StudioKernel) -> dict[str, int]:
    return {str(b["file"]).removesuffix(".md"): int(b["tokens"]) for b in k.active_bricks if b.get("file")}


def speed(monkeypatch: pytest.MonkeyPatch, tokens: float) -> None:
    """The server reads so many tokens in the time that a question may wait for them."""
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: tokens / after_edit.MOST_SECONDS)


def names(k: StudioKernel, ids: Any) -> list[str]:
    return [str(b["file"]).removesuffix(".md") for i in ids for b in k.active_bricks if b["id"] == i]


def edit(k: StudioKernel) -> None:
    k.write_file("ash.md", text_of("ash", NEW), actor="human")
    k._sync_kv_once()
    assert names(k, k._front_waiting) == ["lacks"] and names(k, k._fronts.due(k._joined_bodies)) == ["tiny", "lacks", "large", "middle", "same"]


def tick(k: StudioKernel, quiet_for: float = 60.0) -> str:
    """The timer fires, after so many seconds of quiet. The file that was renewed."""
    k._front_timer.cancel()
    k._quiet_since = time.monotonic() - quiet_for
    before = {i: r["front"] for i, r in k._fronts.recs.items()}
    k._refresh_when_idle()
    done = names(k, [i for i, r in k._fronts.recs.items() if before.get(i) != r["front"]])
    assert len(done) <= 1, "one at a time"
    return done[0] if done else ""


def order(k: StudioKernel) -> list[str]:
    done = []
    while k._front_timer is not None and len(done) < 20:
        done.append(tick(k))
    return done


def test_the_fewest_behind_old_lines_come_before_the_ones_that_go_as_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    speed(monkeypatch, sizes(k)["tiny"])
    edit(k)
    assert order(k) == (CHAIN if server.knows else ["same", "large", "middle", "lacks", "tiny"])


def test_as_soon_as_the_rest_fits_a_question_gets_it_as_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    n = sizes(k)
    speed(monkeypatch, n["middle"] + (n["same"] if server.knows else n["tiny"]))
    k.update_studio_config({"after_edit": "text"})  # with "some" the one with the line goes at once
    edit(k)
    assert told(events_of(k))["steps"][0]["how"] == "stored"
    if server.knows:
        assert [tick(k), tick(k)] == ["tiny", "lacks"] and told(events_of(k))["steps"][0]["how"] == "stored"
        assert tick(k) == "large"
    else:
        assert [tick(k), tick(k)] == ["same", "large"]
    step = told(events_of(k))["steps"][0]
    assert (step["how"], step["files"]) == ("text", 2)
    if server.knows:
        assert order(k) == ["middle", "same"]
    else:
        assert order(k)[0] == "lacks", "what goes as text anyway may wait for the one that lacks wording"


def test_when_they_go_as_text_the_order_is_as_before(k: StudioKernel, server: Server) -> None:  # noqa: F811
    edit(k)
    assert order(k) == (CHAIN if server.knows else ["lacks", "tiny", "large", "middle", "same"])


@pytest.mark.parametrize("why", ["off", "no speed", "full card"])
def test_when_no_text_goes_all_behind_old_lines_come_first(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, why: str) -> None:  # noqa: F811
    if why == "off":
        k.update_studio_config({"after_edit": "off"})
    elif why == "no speed":
        monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 0.0)
    else:
        monkeypatch.setattr(k, "_get_engine_metrics", lambda: {"flare_free_kv_pages": 1, "flare_cached_kv_pages_idle": 0})
    edit(k)
    assert order(k) == (CHAIN if server.knows else ["same", "tiny", "large", "middle", "lacks"])


def test_before_the_quiet_time_is_over_the_others_are_renewed(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Saving again and again must not renew what stands behind the file each time. What lacks wording needs less quiet."""
    speed(monkeypatch, 1)
    edit(k)
    if server.knows:  # the one that lacks wording comes in its place in the chain, so nothing is renewed before the longer quiet time is over
        assert k._front_timer.interval == bf.OLD_LINES_SECONDS
        assert tick(k) == "tiny" and k._front_timer.interval == bf.REPAIR_SECONDS
        return
    assert k._front_timer.interval == bf.REPAIR_SECONDS
    assert tick(k, quiet_for=1.0) == "lacks"
    assert 3.0 < k._front_timer.interval <= bf.OLD_LINES_SECONDS - 1.0, "the rest of the quiet time, not all of it again"
    assert tick(k) == "same" and k._front_timer.interval == bf.REPAIR_SECONDS


def test_a_change_starts_the_quiet_time_again(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    speed(monkeypatch, 1)
    edit(k)
    k._quiet_since = 0.0
    k.write_file("tiny.md", body("tiny").replace("part 3.", "part three."), actor="human")
    k._sync_kv_once()
    assert time.monotonic() - k._quiet_since < 5.0


def test_a_file_that_rests_holds_nobody_up(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """It was renewed too often and rests for minutes. The files behind old lines did not have their turn before that was over."""
    speed(monkeypatch, 1)
    edit(k)
    k._repairs[k._front_waiting[0]] = [time.monotonic()] * bf.MAX_REPAIRS
    k._arm_front_refresh()
    assert k._front_timer.interval == bf.OLD_LINES_SECONDS
    if server.knows:
        assert [tick(k) for _ in range(4)] == [n for n in CHAIN if n != "lacks"]
    else:
        assert tick(k) == "same"


def test_what_a_question_reckoned_holds_for_the_order_too(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next question would use the files as stored, also if the server has been measured faster since."""
    speed(monkeypatch, 1)
    edit(k)
    assert told(events_of(k))["steps"][0]["how"] == "stored"
    speed(monkeypatch, 1e6)
    assert told(events_of(k))["steps"][0]["how"] == "stored"
    assert tick(k) == "tiny" and told(events_of(k))["steps"][0]["how"] == "text"


def test_files_that_cannot_be_renewed_count_too(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    n = sizes(k)
    speed(monkeypatch, n["large"] + n["tiny"])
    edit(k)
    large = next(b["id"] for b in k.active_bricks if b.get("file") == "large.md")
    k._no_use = (k.bus_revision, {large})
    assert names(k, k._too_long_for_text()) == ["same", "middle"], "with the large one still there only the tiny one fits"


def test_a_file_whose_lines_were_let_go_is_looked_at_again(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """After Forget, or in a very large deck. The last file stands in no front, so only the deck has its text."""
    speed(monkeypatch, 1)
    edit(k)
    k._fronts._lines.clear()
    assert order(k) == CHAIN if server.knows else tick(k) == "same"


def test_a_checkpoint_keeps_the_order_as_before(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """There a file that lacks wording does not go as text either, and it is the worse one."""
    edit(k)
    monkeypatch.setattr(HeliosAdapter, "supports_brick_ids", False)
    speed(monkeypatch, 1)
    assert k._too_long_for_text() == []


# ---------------------------------------------------------------- `kvdeck chat`


@pytest.fixture
def rt(runtime: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    for n in DECK:
        (runtime.workspace_root / f"{n}.md").write_text(body(n))
        runtime.mount_file_text(f"{n}.md", body(n))
    list(runtime.run_turn("What is in them?"))
    return runtime


def chat_order(rt: Any, idle: float = 60.0) -> list[str]:
    done, n = [], len(rt.engine.extracts)
    while rt.repairs.step(idle) == bf.REPAIR_SECONDS and len(done) < 20:
        done += [next(name for name in DECK if f"{name} opens with sentence 0" in str(e["body_text"]).split("\n### FILE")[0]) for e in rt.engine.extracts[n:]]
        n = len(rt.engine.extracts)
    return done


def chat_edit(rt: Any) -> None:
    (rt.workspace_root / "ash.md").write_text(text_of("ash", NEW))
    rt.disk.look()


def chat_tokens(rt: Any, *which: str) -> int:
    from kvlink.join_table import estimate_tokens
    return sum(estimate_tokens(rt._compiled[rt._handles[f"{n}.md"]].body) for n in which)


def test_chat_the_fewest_come_first(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    speed(monkeypatch, chat_tokens(rt, "tiny", "middle"))
    chat_edit(rt)
    assert chat_order(rt) == ["lacks", "same", "large", "tiny", "middle"], "there a file that lacks wording has a lost line itself"


def test_chat_when_they_go_as_text_the_order_is_as_before(rt: Any) -> None:
    chat_edit(rt)
    assert chat_order(rt) == ["lacks", "tiny", "large", "middle", "same"]


def test_chat_switched_off_all_behind_old_lines(rt: Any) -> None:
    rt._workspace_config.update({"after_edit": "off"})
    chat_edit(rt)
    assert chat_order(rt) == ["lacks", "same", "tiny", "large", "middle"]


def test_chat_before_the_quiet_time_is_over(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    speed(monkeypatch, 1)
    chat_edit(rt)
    assert chat_order(rt, idle=1.0) == ["lacks"]


def test_chat_a_file_that_lost_one_that_left_stays_in_front(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """In `kvdeck chat` it is used as it is stored, whatever the limit says: only files behind an old line go as text there."""
    speed(monkeypatch, 1)
    (rt.workspace_root / "ash.md").unlink()
    (rt.workspace_root / "large.md").write_text(body("large").replace("part 3.", "part three."))
    rt.disk.look()
    due, _ = rt.repairs.due()
    assert list(due) == ["middle.md", "same.md"]
    assert chat_order(rt)[:3] == ["lacks", "middle", "same"]


def test_a_text_that_changed_just_now_is_not_kept_under_the_old_name() -> None:
    """The deck has a newer text than the one that is joined: no lines of the one may ever count for the other."""
    s, texts = bf.FrontStore(None), {}
    piece = bf.piece_of({"id": "e", "file": "e"}, "old = 1\n", texts)
    rec = bf.make_front(bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, "map", texts), [piece], "old = 1\n", texts)[1]
    now, first = bf.sha("new = 2\n"), bf.sha("old = 1\n # b\n")
    s.hold({"b": rec}, {**texts, now: "new = 2\n"}, {})
    assert s.holding_lost_lines(["b"], {"e": now, "b": first}, lambda i: "all of it is new\n") == set()
    assert s.lines(first) is None, "still unknown"
    assert s.holding_lost_lines(["b"], {"e": now, "b": first}, lambda i: "old = 1\n # b\n") == {"b"}
