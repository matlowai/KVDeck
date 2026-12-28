"""With the setting `store_behind` on, a file is stored behind text all the same where stored pieces in front would save nothing. The server says
in the list of what it holds which text it need not read again; one that does not say so is treated as before.

CPU only. The real kernel and the real adapter speak over HTTP to the pretended server of `test_store_behind`, which has the two new fields here.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import test_after_an_edit as base
import test_store_behind as sb
from kvlink.studio import brick_fronts as bf
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import ask, quiet
from test_store_behind import NAMES, brick, depths, edit, engine, fill, known, make, name_of, new_file, right, stored, text_of, texts_sent  # noqa: F401


class Tells(sb.Engine):
    """`says` False: as a Flare from before. `then`: done once, right after it has answered. `odd`: changes a row of the answer."""

    says = True

    def __init__(self) -> None:
        super().__init__()
        self.then: list[Callable[[], Any]] = []
        self.odd: Callable[[dict], Any] = lambda row: None
        self.lists = 0

    def held_now(self) -> tuple[int, dict]:
        code, out = super().held_now()
        self.lists += 1
        for row in out["bricks"] if self.says else ():
            pages = self.bricks[row["brick_id"]]
            front, own = pages[0][1], tuple(t for page, _ in pages for t in page)
            behind_text = row["brick_id"] not in {name for name, _, _ in self.behind}
            row.update(front_kept=bool(front) and behind_text and front in self.ends, end_kept=behind_text and (*front, *own) in self.ends)
            self.odd(row)
        while self.then:
            self.then.pop()()
        return code, out

    def lets_go(self) -> None:
        """Of all text but that of a piece that has nothing in front: Flare keeps that as long as the piece."""
        self.ends &= {tuple(t for page, _ in pages for t in page) for name, pages in self.bricks.items() if not pages[0][1] and name not in {n for n, _, _ in self.behind}}


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Tells]:
    yield from base.serve(Tells(), monkeypatch)  # type: ignore[misc]


@pytest.fixture
def k(tmp_path: Path, server: Tells) -> Iterator[StudioKernel]:
    kernel = make(tmp_path, server)
    fill(kernel, server)
    server.read.clear(), server.sent.clear()
    yield kernel
    kernel.close()


def read(k: StudioKernel, server: Tells) -> list[str]:
    return [name_of(h, k) for h, _ in server.read]


def on_pieces(k: StudioKernel) -> list[str]:
    return [str(b["file"])[:-3] for b in k.active_bricks if b.get("file") and (k._fronts.recs.get(b["id"]) or {}).get("joined")]


def two_ways(tmp_path: Path, server: Tells, do: Callable[[StudioKernel], None], ways: tuple[tuple[str, bool], ...]) -> list[list]:
    """What was sent to the server in the same session with each of these ways (the setting, whether the server says what it has)."""
    out = []
    for how, says in ways:
        server.says = says
        server.bricks.clear(), server.ends.clear(), server.behind.clear(), server.prompts.clear(), server.held.clear()
        home = tmp_path / f"{how}{says}"
        home.mkdir()
        k = make(home, server, how)
        fill(k, server)
        at = len(server.sent)
        do(k)
        out.append([(p, {a: v for a, v in b.items() if a != "kvlink_agent_id"}) for p, b in server.sent[at:]])
        k.close()
    return out


# --- an edited file ----------------------------------------------------------------------------------


def test_quick_changes_cost_what_they_cost_with_the_setting_off(tmp_path: Path, server: Tells) -> None:
    """The very same requests, while the server has the text: no file as text beside the question, none stored behind few others."""
    def work(k: StudioKernel) -> None:
        for rev, names in enumerate((("birch", "fir"), ("fir",), ("birch", "elm", "maple"), ("ash", "fir")), 1):
            edit(k, *names, rev=rev), ask(k)
            assert not (server.says and on_pieces(k))
    off, on, before = two_ways(tmp_path, server, work, (("off", True), ("on", True), ("on", False)))
    assert on == off and before != off


def test_an_edited_file_is_stored_behind_its_old_text_and_has_its_turn_last(k: StudioKernel, server: Tells) -> None:
    k.update_studio_config({"after_edit": "off"})
    edit(k, "birch", "fir"), ask(k)
    assert read(k, server) == ["birch", "fir"] and not server.behind and not server.front_read and not texts_sent(server)
    server.read.clear()
    quiet(k), ask(k)
    assert read(k, server) == ["cedar", "elm", "hazel", "larch", "maple", "fir"] and not server.front_read
    right(k, server)


def test_if_the_text_has_gone_all_is_as_before(tmp_path: Path, server: Tells) -> None:
    def work(k: StudioKernel) -> None:
        for rev, names in enumerate((("birch", "fir"), ("fir",), ("birch", "elm", "maple")), 1):
            server.lets_go(), edit(k, *names, rev=rev), ask(k)
            server.lets_go(), ask(k)
        server.lets_go(), quiet(k), ask(k)
        right(k, server)
        assert "fir" in on_pieces(k)
    on, before = two_ways(tmp_path, server, work, (("on", True), ("on", False)))
    assert on == before


def test_the_agent_at_work(k: StudioKernel, server: Tells) -> None:
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    for rev in (1, 2, 3):
        edit(k, "birch", "fir", "maple", rev=rev), ask(k)
    assert not server.behind and not server.front_read and read(k, server) == ["birch", "fir", "maple"] * 3
    k._active_coding_runners.clear()
    quiet(k), ask(k)
    right(k, server)


# --- renewals ---------------------------------------------------------------------------------------


def test_renewed_files_go_behind_the_text_while_the_server_has_it(k: StudioKernel, server: Tells) -> None:
    for rev, names in enumerate((("birch",), ("cedar", "larch"), ("ash", "maple")), 1):
        edit(k, *names, rev=rev), ask(k), quiet(k), ask(k)
        right(k, server)
        assert not server.behind and not server.front_read and not depths(k, server) and not on_pieces(k), names


def test_a_renewal_does_not_build_on_text_that_the_server_does_not_keep(k: StudioKernel, server: Tells) -> None:
    """The edited file reads its front, so for a moment the text is there again. At the last question it had gone."""
    server.lets_go()
    edit(k, "birch"), ask(k)
    assert k._fronts.let_go
    server.front_read = 0
    quiet(k)
    assert on_pieces(k) == NAMES[2:] and not server.front_read
    ask(k)
    right(k, server)


def text_of_piece(k: StudioKernel, server: Tells, name: str, to_end: bool) -> tuple[str, ...]:
    pages = server.bricks[brick(k, name)["helios_brick_id"]]
    return (*pages[0][1], *(t for page, _ in pages for t in page)) if to_end else pages[0][1]


def test_a_file_that_kept_its_old_text_is_marked_too(k: StudioKernel, server: Tells) -> None:
    k.update_studio_config({"after_edit": "off"})
    edit(k, "birch", "fir"), ask(k)  # fir keeps its text, with the old birch in it
    server.lets_go()
    server.front_read = 0
    k.write_file("birch.md", text_of("birch"), actor="human")  # as it was: the front of fir is whole again
    edit(k, "fir", rev=2), ask(k), quiet(k), ask(k)
    assert "fir" in on_pieces(k)
    assert server.front_read <= 704  # birch reads ash, as ever
    right(k, server)


def test_a_marked_file_stays_behind_its_text_while_that_is_there(k: StudioKernel, server: Tells) -> None:
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    edit(k, "larch", rev=2), ask(k), quiet(k), ask(k)
    assert not on_pieces(k) and not server.front_read
    right(k, server)


def test_a_marked_file_that_the_server_does_not_hold(k: StudioKernel, server: Tells) -> None:
    """Edited twice, and the first time it only went as text beside the question. The server has nothing of it, and so says nothing of its front."""
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    server.lets_go()
    edit(k, "larch", rev=2), ask(k), edit(k, "larch", rev=3), ask(k)
    server.front_read = 0
    k._active_coding_runners["run"] = object()  # type: ignore[assignment]
    edit(k, "larch", rev=4), ask(k)  # now it is stored at once
    assert on_pieces(k) == ["larch"] and not server.front_read
    right(k, server)
    k._active_coding_runners.clear()


@pytest.mark.parametrize("says", [True, False])
def test_a_file_behind_text_that_goes_later_costs_no_more_than_before(k: StudioKernel, server: Tells, says: bool) -> None:
    """All in its front is as it was. But it stands behind text only because that was there, and by its own edit it has gone, or the server
    does not say any more what it has. Then it goes where it would have been without all this."""
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    assert not on_pieces(k) and k._fronts.recs[brick(k, "larch")["id"]]["exact"]
    server.lets_go()
    server.says, server.front_read = says, 0
    edit(k, "larch", rev=2), ask(k), right(k, server)
    quiet(k), ask(k), right(k, server)
    assert on_pieces(k) == ["larch", "maple"] and not server.front_read


def test_a_file_that_was_behind_text_from_the_start_keeps_its_place(k: StudioKernel, server: Tells) -> None:
    """As before: its front is whole, so it reads it, and stays as exact as it was."""
    server.lets_go()
    edit(k, "larch"), ask(k)
    assert not on_pieces(k) and server.front_read


def test_only_the_text_that_the_file_would_stand_behind_has_gone(k: StudioKernel, server: Tells) -> None:
    """Every front is there, but not the state behind birch, where cedar would go on. Nothing is read for it."""
    edit(k, "birch"), ask(k)
    server.ends.discard(text_of_piece(k, server, "birch", True))
    quiet(k), ask(k)
    assert on_pieces(k) == NAMES[2:] and not server.front_read and not k._fronts.let_go
    right(k, server)


def test_text_of_an_edited_file_that_has_gone_counts_too(k: StudioKernel, server: Tells) -> None:
    """It goes behind pieces then and says nothing any more of its old text, nor does elm in front of it, which has changed too. All other text is there."""
    server.ends.discard(text_of_piece(k, server, "fir", False))
    edit(k, "elm", "fir"), ask(k)
    assert k._fronts.let_go
    server.front_read = 0
    quiet(k), ask(k)
    assert "hazel" in on_pieces(k) and not server.front_read
    right(k, server)


def test_text_with_an_older_file_in_it_is_not_the_text_of_these_files(k: StudioKernel, server: Tells) -> None:
    """birch has got a line more. The text up to elm is there, but with the birch from before, so the server would have to read from birch on."""
    with (k.workspace_root / "birch.md").open("a", encoding="utf-8") as f:
        f.write("birch says one thing more.\n")
    edit(k, "elm"), ask(k), quiet(k), ask(k)
    assert on_pieces(k) == NAMES[4:] and not server.front_read
    right(k, server)


def test_an_edited_file_that_goes_behind_the_text_of_few_has_its_turn_all_the_same(k: StudioKernel, server: Tells) -> None:
    k.update_studio_config({"after_edit": "off"})
    server.lets_go()
    edit(k, "birch"), ask(k), quiet(k), ask(k)
    assert on_pieces(k) == NAMES[2:]
    edit(k, "birch", "fir", rev=2), ask(k), ask(k)  # the second question finds fir stored, behind ash and birch, whose text is there
    rec = k._fronts.recs[brick(k, "fir")["id"]]
    assert "fir" not in on_pieces(k) and rec["early"] and len(rec["files"]) == 2
    quiet(k), ask(k)
    assert len(k._fronts.recs[brick(k, "fir")["id"]]["files"]) == len(NAMES) - 1
    right(k, server)


def test_a_first_file_that_was_read_behind_another_opening(tmp_path: Path, server: Tells) -> None:
    """A file alone in its folder, loaded first. The list of names comes with the second one, so the text in front of that was never read."""
    sent = []
    for says in (True, False):
        server.says = says
        server.bricks.clear(), server.ends.clear(), server.behind.clear(), server.held.clear()
        home = tmp_path / str(says)
        (home / "ws" / "far" / "away").mkdir(parents=True)
        (home / "ws" / "far" / "away" / "first.md").write_text(text_of("first"), encoding="utf-8")
        k = make(home, server)
        at = len(server.sent)
        for n in ("far/away/first", *NAMES[:3]):
            k.mount_file(f"{n}.md"), known(k)
        ask(k)
        sent.append([(p, {a: v for a, v in b.items() if a != "kvlink_agent_id"}) for p, b in server.sent[at:]])
        assert not server.front_read
        k.close()
    assert sent[0] == sent[1]


def test_a_new_file_after_one_has_left_goes_behind_pieces_as_before(k: StudioKernel, server: Tells) -> None:
    k.evict_brick(brick(k, "cedar")["id"])
    k.mount_file(new_file(k, "oak"))
    assert on_pieces(k) == ["oak"]


# --- what the server says ------------------------------------------------------------------------------


@pytest.mark.parametrize("odd", ["nothing", "one field", "words", "null"])
def test_a_server_that_does_not_know_the_question(tmp_path: Path, server: Tells, odd: str) -> None:
    """And one that answers something else: as before, request by request."""
    def work(k: StudioKernel) -> None:
        sb.a_day(k, server)
        edit(k, "ash", "elm", rev=3), ask(k), ask(k), quiet(k), ask(k)
        assert not k.adapter.says_what_it_kept()
    def change(row: dict) -> None:
        if odd == "nothing":
            row.pop("front_kept"), row.pop("end_kept")
        elif odd == "one field":
            row.pop("end_kept")
        else:
            row["front_kept"] = None if odd == "null" else "yes"
    server.odd = change
    on, before = two_ways(tmp_path, server, work, (("on", True), ("on", False)))
    assert on == before


def test_off_stays_as_it_is_whatever_the_server_says(tmp_path: Path, server: Tells) -> None:
    def work(k: StudioKernel) -> None:
        sb.a_day(k, server)
        server.lets_go(), edit(k, "ash", "elm", rev=3), ask(k), quiet(k), ask(k)
        assert not on_pieces(k)
    says, silent = two_ways(tmp_path, server, work, (("off", True), ("off", False)))
    assert says == silent


@pytest.mark.parametrize("renewal", [False, True])
def test_the_text_goes_between_the_answer_and_the_storing(k: StudioKernel, server: Tells, renewal: bool) -> None:
    """The server reads it again then, and the file is as right as ever. The next look finds out."""
    edit(k, "birch", "fir")
    if renewal:
        ask(k)
    server.front_read = 0
    server.then.append(server.lets_go)
    quiet(k) if renewal else ask(k)
    assert server.front_read, "nothing was read again, so the text had not gone"
    ask(k), right(k, server)
    quiet(k), ask(k), right(k, server)
    assert not texts_sent(server)


def test_an_old_answer_is_not_used_again(k: StudioKernel, server: Tells, monkeypatch: pytest.MonkeyPatch) -> None:
    assert k.adapter.says_what_it_kept()
    monkeypatch.setattr(k.adapter, "list_engine_bricks", lambda: {"status": 404, "data": {}})
    k.adapter._id_to_key.clear(), k.adapter._readers.clear(), k.adapter._reloaded.clear(), k.adapter._away.clear()
    k.adapter._found = {"some": {}}
    k.adapter.finish_plan(k.adapter.begin_plan(), k, None)
    assert not k.adapter.says_what_it_kept()


def test_a_server_that_is_gone_or_slow(k: StudioKernel, server: Tells, monkeypatch: pytest.MonkeyPatch) -> None:
    """The list is asked for as ever, and never more often because of this. Without it the question ends as it did, and the next one is right."""
    edit(k, "birch", "fir")
    real, tries = server.held_now, []
    monkeypatch.setattr(server, "held_now", lambda: (tries.append(1), (500, {"error": "broken"}))[1])
    with pytest.raises(RuntimeError, match="Cannot validate"):
        k.sync_kv()
    monkeypatch.setattr(server, "held_now", real)
    ask(k), right(k, server)
    assert not server.behind and not server.front_read
    quiet(k), ask(k), right(k, server)


def test_the_list_is_asked_for_no_more_often(tmp_path: Path, server: Tells) -> None:
    asked = []
    def work(k: StudioKernel) -> None:
        before = server.lists
        for rev in (1, 2, 3):
            edit(k, "birch", "fir", rev=rev), ask(k)
        asked.append(server.lists - before)
    two_ways(tmp_path, server, work, (("on", True), ("on", False)))
    assert asked[0] <= asked[1]


def test_the_end_of_a_text_is_that_of_this_very_text(k: StudioKernel, server: Tells) -> None:
    """Two texts of one file behind the same front: what is said of the one is not said of the other."""
    maple, ad = brick(k, "maple"), k.adapter
    name = maple["helios_brick_id"]
    front, *_ = k._fronts.rebuild(k._fronts.recs[maple["id"]], k._whole_pages(_body(maple)), k._slot0_fitter(_prompt()))
    assert name in ad._kept_ends
    now, other = k._whole_pages(_body(maple)), "another text\n"
    assert ad.text_kept(maple["id"], now, front, _prompt()) is True and ad.text_kept(maple["id"], other, front, _prompt()) is None
    assert ad.text_kept(maple["id"], None, front, _prompt()) is True
    assert ad.text_kept(maple["id"], None, front, "another opening") is None and ad.text_kept("another", None, front, _prompt()) is None


def _prompt() -> str:
    from kvlink.studio.kernel import STUDIO_SYS_PROMPT

    return STUDIO_SYS_PROMPT


def _body(b: dict) -> str:
    from kvlink.studio.kernel import _format_brick_body

    return _format_brick_body(b)


# --- whatever happens ----------------------------------------------------------------------------------


@pytest.mark.parametrize("common", [0, 8])
@pytest.mark.parametrize("seed", range(12))
def test_whatever_happens(tmp_path: Path, server: Tells, monkeypatch: pytest.MonkeyPatch, seed: int, common: int) -> None:
    """Edits, files that come, go and are hidden, text and pieces that leave, short of room: no file is wrong or missing, no hidden line in front."""
    if seed % 3 == 0:  # and the text goes right after the server has said that it is there
        real, r = server.held_now, random.Random(seed)
        monkeypatch.setattr(server, "held_now", lambda: (real(), server.lets_go() if r.random() < 0.2 else None)[0])
    sb.test_whatever_happens(tmp_path, server, monkeypatch, 500 + seed, common, seed % 2 == 0)


@pytest.mark.parametrize("seed", [3, 6, 10, 38])
def test_the_quiet_time_comes_to_an_end(tmp_path: Path, server: Tells, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    sb.test_the_quiet_time_comes_to_an_end(tmp_path, server, monkeypatch, seed)
