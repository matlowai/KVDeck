"""A new file is stored behind the text the server read last, also when files of it have left since: what has to hold together then.

CPU only. The real kernel and the real client speak over HTTP to the pretended server of test_after_an_edit.py, which keeps for
every page the text it was read behind. The rule itself is tested in test_new_files_cost_little.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import Server, as_the_server_can, ask, front_of, quiet, server, setting, text_of  # noqa: F401 (fixture)
from test_brick_fronts import deny

FIRST = ["ash", "birch", "cedar", "elm", "fir", "hazel", "larch", "maple"]
OWN = "{} opens with sentence 3 of its own."


@pytest.fixture
def start(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., StudioKernel]]:  # noqa: F811
    """start() is a KVDeck on the project, with these files loaded and one question asked. A second one is a restart."""
    assert bf.READ_FRONTS and bf.MOST_LEFT < 0.5, "this file tests what is shipped"
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1e6)
    ws, all_of_them = tmp_path / "ws", []
    ws.mkdir()
    for n in [*FIRST, "oak", "pine", "rowan"]:
        (ws / f"{n}.md").write_text(text_of(n, "shared"), encoding="utf-8")

    def one(*names: str, look: list[str] = []) -> StudioKernel:
        ad = HeliosAdapter(server.url)
        ad._last_model_id = "qwen4"
        k = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl"), state_dir=tmp_path / "state")
        all_of_them.append(as_the_server_can(k, server) if names else k)  # a restart finds the setting as it was
        if not names:
            k.deck.start()
            k.deck._thread.join(20)
        for n in names:
            k.mount_file(f"{n}.md")
        ask(k)
        quiet(k)
        look += stored(server)
        return k

    yield one
    for k in all_of_them:
        k.close()


@pytest.fixture
def k(start: Callable[..., StudioKernel], server: Server) -> StudioKernel:  # noqa: F811
    """Eight files, then birch has left and oak has come: oak stands behind the text of birch. Or behind the stored pieces of the others,
    and those have read birch."""
    k = start(*FIRST)
    out(k, "birch")
    k.mount_file("oak.md")
    assert OWN.format("birch") in read_before(k, server, "oak"), "else these tests show nothing"
    assert bool(record(k, "oak").get("joined")) == server.knows
    return k


def record(k: StudioKernel, name: str) -> dict:
    return k._fronts.recs[next(b["id"] for b in k.active_bricks if b.get("file") == f"{name}.md")]


def front_ids(k: StudioKernel, name: str) -> list[str]:
    return [p["id"] for p in record(k, name)["files"]]


def read_before(k: StudioKernel, server: Server, name: str) -> str:  # noqa: F811
    """All that this file was read behind, also what the pieces in front of it had read themselves. The server and the record say the same."""
    if not record(k, name).get("joined"):
        return front_of(k, name)
    handle = next(b["helios_brick_id"] for b in k.active_bricks if b.get("file") == f"{name}.md")
    text = "\n".join(sorted(server.seen[handle]))
    kept = "".join(k._fronts.text(p["sha"]) or "" for p in bf.all_read(record(k, name)))
    assert all(OWN.format(n) in kept for n in FIRST if n != name and OWN.format(n) in text)
    return text


def out(k: StudioKernel, *names: str) -> None:
    for n in names:
        k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == f"{n}.md"), exact_only=True)


def stored(server: Server) -> list[str]:  # noqa: F811
    """What was stored since the last look."""
    names = [h.split("_md_")[0].rsplit("_", 1)[-1] for h, _ in server.read]
    server.read.clear()
    return sorted(names)


def pieces_with(server: Server, words: str) -> list[str]:  # noqa: F811
    """The files whose stored pieces hold these words or were read behind them."""
    found = {h for h, pages in server.bricks.items() if words in "".join("".join(t) for t in (pages[-1][1], pages[-1][0]))}
    if server.knows:
        found |= {h for h in server.bricks if words in server.seen[h]}  # also through a piece in front
    return sorted(h.split("_md_")[0].rsplit("_", 1)[-1] for h in found)


def on_disk(folder: Path, words: str) -> list[str]:
    return [str(p) for p in folder.rglob("*") if p.is_file() and words.encode() in p.read_bytes()]


def change(k: StudioKernel, name: str, line: str) -> None:
    (k.workspace_root / f"{name}.md").write_text(text_of(name, line), encoding="utf-8")


def test_only_the_new_file_is_read(k: StudioKernel, server: Server) -> None:  # noqa: F811
    assert stored(server) == ["oak"]
    if server.knows:
        assert server.behind and not server.front_read
        return
    fronts = {h: "".join(p[0][1]) for h, p in server.bricks.items()}
    ends = {fronts[h] + "".join("".join(own) for own, _ in p) for h, p in server.bricks.items()}
    oak = next(f for h, f in fronts.items() if "oak" in h)
    assert oak in ends or oak in set(fronts.values()) - {oak}, "the server has read this very text already"


# --- a file changes --------------------------------------------------------------------------------


def test_a_loaded_file_in_front_changes(k: StudioKernel, server: Server) -> None:  # noqa: F811
    change(k, "cedar", "changed")
    ask(k)
    assert "### FILE: oak.md" in server.said[-1] and OWN.format("oak") in server.said[-1], "it still remembers the old line, so it goes as text"
    quiet(k)
    stored(server)
    ask(k)
    assert "### FILE: oak.md" not in server.said[-1] and stored(server) == []
    assert "shared" in text_of("oak", "shared")
    # Behind pieces the edited one comes last, if a file in its own front has left. One of the two has read the other
    assert "Then cedar goes on" in read_before(k, server, "oak") or server.knows and "Then oak goes on" in read_before(k, server, "cedar")
    assert not k._fronts.due(k._joined_bodies) and not k._fronts.stale(k._joined_bodies)


def test_a_file_that_left_changes_and_comes_back(k: StudioKernel, server: Server) -> None:  # noqa: F811
    change(k, "birch", "changed")
    k.mount_file("birch.md")
    ask(k)
    assert OWN.format("oak") in server.said[-1], "it still remembers the old line of birch, so it goes as text"
    quiet(k)
    stored(server)
    ask(k)
    assert OWN.format("oak") not in server.said[-1] and stored(server) == []
    assert not k._fronts.due(k._joined_bodies) and "birch" in pieces_with(server, OWN.format("birch"))


def test_a_new_file_never_stands_behind_the_old_text_of_a_file_that_was_changed_and_left(start: Any, server: Server) -> None:  # noqa: F811
    """The last text the server read still has the old birch. A file stored behind it would have to be stored again at once."""
    k = start(*FIRST)
    change(k, "birch", "changed")
    ask(k)
    out(k, "birch")
    k.mount_file("oak.md")
    bodies = k._joined_bodies
    oak = next(b["id"] for b in k.active_bricks if b.get("file") == "oak.md")
    assert oak not in k._fronts.due(bodies)
    stored(server)
    quiet(k)
    assert "oak" not in stored(server)


# --- files come back -------------------------------------------------------------------------------


@pytest.mark.parametrize("kept", ["all", "off"])
def test_files_that_come_back(k: StudioKernel, server: Server, kept: str) -> None:  # noqa: F811
    """Birch, which left before oak was stored, and oak itself. A piece that is still on the server is used as it is; without it
    the file is stored behind the text that was read last."""
    k.update_studio_config({"keep_taken_out": kept})
    there = {"birch": kept == "all", "oak": kept == "all"}
    if kept == "off":
        out(k, "ash")  # makes it let go of birch
        k.mount_file("ash.md")
    quiet(k)
    stored(server)
    k.mount_file("birch.md")
    out(k, "oak")
    k.mount_file("oak.md")
    ask(k)
    assert stored(server) == sorted(n for n in there if not there[n])
    quiet(k)
    assert stored(server) == [], "nothing to repair"
    out(k, "oak")
    k.mount_file("pine.md")  # takes the place that oak had
    k.mount_file("oak.md")
    ask(k)
    if server.knows and kept == "all":  # oak has the place that it had, and pine another one: birch is there again, and in front of it
        assert stored(server) == ["pine"] and front_ids(k, "oak") != front_ids(k, "pine")
    else:
        assert stored(server) == ["oak", "pine"] and OWN.format("pine") in read_before(k, server, "oak"), "as ever: never two with one front"
    quiet(k)
    assert stored(server) == []


# --- hidden, forgotten -----------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["hidden", "forgotten", "cut"])
def test_no_trace_of_a_file_that_left_and_is_taken_away(k: StudioKernel, server: Server, tmp_path: Path, how: str) -> None:  # noqa: F811
    """Its text stands in the front of a file that was stored after it had left. That one is stored anew at once, in the next question."""
    secret = OWN.format("birch")
    assert {"oak", "cedar"} <= set(pieces_with(server, secret))
    if how == "hidden":
        deny(k, "birch")
    elif how == "forgotten":
        birch = next(i for i, b in k.vault_bricks.items() if b.get("file") == "birch.md")
        assert "oak.md" in k.forget_brick(birch)["read_again"]
    else:
        text = text_of("birch", "shared")
        at = text.index(secret)
        k.cut_from_editor("birch.md", at, at + len(secret), secret, unit="characters", actor="human")
    ask(k)
    assert pieces_with(server, secret) == [] and secret not in server.said[-1]
    assert secret not in "".join("".join(own) + "".join(before) for own, before in server.asked_over[-1][1])
    k.mount_file("pine.md")
    ask(k)
    quiet(k)
    assert pieces_with(server, secret) == [] and not any(secret in str(text) for text in k._fronts._texts.values())
    if how == "forgotten":  # Undo and the record of questions are told of by "forget" itself
        assert not [p for p in on_disk(tmp_path / "state", secret) if "front" in p]


# --- a restart -------------------------------------------------------------------------------------


@pytest.mark.parametrize("ended", ["closed", "killed"])
def test_a_restart(start: Any, k: StudioKernel, server: Server, ended: str) -> None:  # noqa: F811
    was = record(k, "oak")["front"], read_before(k, server, "oak")
    if ended == "closed":
        k.close()
        assert not server.bricks
    else:
        k._fronts.close()  # the lock goes with the program; nothing is told to the server
    server.read.clear()
    again = start(look=(first := []))
    assert again.loaded_files(again.resolve_view(None, actor="human")) >= {"ash.md", "oak.md"}
    if ended == "killed":  # its pieces are still there
        assert (record(again, "oak")["front"], read_before(again, server, "oak")) == was and first == []
    else:  # all is read anew, and then nothing of a file that has left is read along
        assert "oak" in first and OWN.format("birch") not in read_before(again, server, "oak")
    ask(again)
    quiet(again)
    assert stored(server) == [] and not again._fronts.stale(again._joined_bodies)
    again.mount_file("pine.md")
    ask(again)
    assert stored(server) == ["pine"]


# --- the quiet repair ------------------------------------------------------------------------------


def test_the_quiet_repair_leaves_a_file_alone_that_was_stored_after_the_others_had_left(k: StudioKernel, server: Server) -> None:  # noqa: F811
    """What had left before does not count. Three that leave later do, and then it is stored behind loaded files only, once."""
    stored(server)
    quiet(k)
    assert stored(server) == []
    out(k, "cedar", "elm")
    ask(k)
    quiet(k)
    assert "oak" not in stored(server), "two have left since"
    out(k, "fir")
    ask(k)
    quiet(k)
    assert "oak" in stored(server)
    assert not [n for n in ("birch", "cedar", "elm", "fir") if OWN.format(n) in front_of(k, "oak")]
    ask(k)
    quiet(k)
    assert stored(server) == []
