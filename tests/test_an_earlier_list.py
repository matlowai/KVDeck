"""The list of names in front of the files is made anew when the deck was empty. What the person cuts, hides or forgets leaves the pieces that
have read an EARLIER list, too: those that stand behind it, and those that have read it through another piece.

CPU only. The real kernel and the real adapter speak to the pretended server of test_store_behind.py, which knows all text that a piece has ever read.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import ask, quiet, run_of
from test_store_behind import Engine, engine, known, make, server  # noqa: F401

FIRST = ["birch", "cedar", "yew", "willow", "zelkova", "ash"]
SECOND = ["alder", "aspen", "beech", "box"]
REST = [f"bush{i:02d}" for i in range(14)]  # the list has room for 16 files, the loaded ones first and then by name: never for all


def code(name: str) -> str:
    alike = "".join(f"shared_{i} = 'every file here has these words, number {i}'\n" for i in range(12)) if name in ("ash", "box") else ""
    return f"{alike}def {name}_grows():\n    return '{name} grows by the river'\n\n\ndef {name}_sleeps():\n    return 2\n\n\n" + "".join(f"{name}_{i} = {i}\n" for i in range(130))  # long enough to be stored: short files go as text


def load(k: StudioKernel, names: list[str]) -> None:
    with k.defer_kv_sync():
        for n in names:
            k.mount_file(f"{n}.py")


def out(k: StudioKernel) -> None:
    for b in [b for b in k.active_bricks if b.get("file")]:
        k.evict_brick(b["id"])


@pytest.fixture
def k(tmp_path: Path, server: Engine) -> Iterator[StudioKernel]:  # noqa: F811
    """The first list names yew and what is in it, the list of now does not. Yew itself is out."""
    (tmp_path / "ws").mkdir()
    for n in (*FIRST, *SECOND, *REST):
        (tmp_path / "ws" / f"{n}.py").write_text(code(n), encoding="utf-8")
    k = make(tmp_path, server, names=[])
    load(k, FIRST), ask(k), known(k), quiet(k), run_of(k, 1), quiet(k), ask(k)
    out(k)
    load(k, SECOND), ask(k), quiet(k)
    yield k
    k.close()


def list_of_now(k: StudioKernel) -> str:
    return "".join(str(b["content"]) for b in k.active_bricks if b["id"] == bf.MAP_ID)


def with_word(server: Engine, word: str) -> list[str]:  # noqa: F811
    """The pieces on the server that have read this word, themselves or through others."""
    return [h for h, lines in server.seen.items() if any(word in line for line in lines)]


def loaded_behind_text(k: StudioKernel) -> None:
    load(k, ["cedar"]), ask(k), quiet(k)
    assert "yew_grows" in str(k._fronts.text(k._fronts.recs[brick(k, "cedar")]["slot0"]["sha"]))


def read_through_a_piece(k: StudioKernel) -> None:
    """Ash and box are much alike and never met: one is stored behind the pieces of the others, cedar among them."""
    load(k, ["cedar", "ash"]), ask(k), quiet(k), ask(k)
    assert any(p["id"] == bf.MAP_ID for rec in k._fronts.recs.values() for p in rec.get("read") or ()), "else this tests nothing"


def taken_out(k: StudioKernel) -> None:
    assert "yew_grows" not in list_of_now(k)  # the files of the first set are only kept


def nothing_loaded(k: StudioKernel) -> None:
    out(k)


def for_the_agent(k: StudioKernel) -> None:
    load(k, ["cedar"]), ask(k), run_of(k, 1), quiet(k), ask(k), quiet(k)


def in_another_conversation(k: StudioKernel) -> None:
    load(k, ["cedar"]), ask(k), quiet(k)
    k.create_thread("another one")
    ask(k), quiet(k)


PLACES = [loaded_behind_text, read_through_a_piece, taken_out, nothing_loaded, for_the_agent, in_another_conversation]


def brick(k: StudioKernel, name: str) -> str:
    return next(i for i, b in [*((b["id"], b) for b in k.active_bricks), *k.vault_bricks.items()] if b.get("file") == f"{name}.py")


def cut(k: StudioKernel, name: str) -> None:
    text = (k.workspace_root / f"{name}.py").read_text(encoding="utf-8")
    part = text[text.index(f"def {name}_grows") : text.index(f"def {name}_sleeps")]
    assert k.cut_from_editor(f"{name}.py", text.index(part), text.index(part) + len(part), part)["ok"]


def hide(k: StudioKernel, name: str) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": [f"{name}.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def hide_by_hand(k: StudioKernel, name: str) -> None:
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": [f"{name}.py"]}), encoding="utf-8")


def kept_texts(k: StudioKernel) -> str:
    """What the state folder holds of the texts in front of files."""
    return "".join(f.read_text(encoding="utf-8") for f in k.state_dir.rglob("*.txt"))


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("how,word", [(cut, "yew_grows"), (hide, "yew"), (hide_by_hand, "yew")])
def test_a_name_leaves_with_the_earlier_list(k: StudioKernel, server: Engine, how: Callable[..., None], word: str, place: Callable[..., None]) -> None:  # noqa: F811
    place(k)
    assert with_word(server, word) and word not in list_of_now(k)
    how(k, "yew")
    ask(k), quiet(k), ask(k)
    assert with_word(server, word) == [] and word not in "".join(server.said[-1:])
    if how is cut:
        assert word not in kept_texts(k) and not k._not_forgotten


@pytest.mark.parametrize("place", PLACES)
def test_a_list_whose_text_is_lost_counts_as_one_with_the_name(k: StudioKernel, server: Engine, monkeypatch: pytest.MonkeyPatch, place: Callable[..., None]) -> None:  # noqa: F811
    place(k)
    earlier = {str(p["sha"]) for h, m in k.kept.made.items() for p in m.pieces if p["id"] == bf.MAP_ID and "yew_grows" in str(k._fronts.text(p["sha"]))}
    real = k._fronts.text
    monkeypatch.setattr(k._fronts, "text", lambda key: None if key in earlier else real(key))
    cut(k, "yew")
    f = k._fronts
    rows = [*f.recs.values(), *(r for of in f.older.values() for r in of), *(r for of in f.threads.values() for r in of.values())]
    assert not [p for r in rows for p in bf.all_read(r) if p["sha"] in earlier]
    monkeypatch.setattr(k._fronts, "text", real)
    ask(k), quiet(k), ask(k)
    assert earlier and with_word(server, "yew_grows") == []


@pytest.mark.parametrize("place", PLACES)
def test_a_name_that_is_in_no_list_drops_nothing(k: StudioKernel, server: Engine, place: Callable[..., None]) -> None:  # noqa: F811
    """The list has no room for bush13. Cut something out of it, and only what has read that file itself is stored again: here nothing."""
    place(k)
    assert with_word(server, "bush13_grows") == []
    was, versions = set(server.seen), {i: [r["front"] for r in k._fronts.versions(i)] for i in k._fronts.recs}
    server.read.clear()
    cut(k, "bush13")
    ask(k), quiet(k), ask(k)
    assert server.read == [] and set(server.seen) == was and versions == {i: [r["front"] for r in k._fronts.versions(i)] for i in k._fronts.recs}


@pytest.mark.parametrize("place", PLACES)
def test_only_what_has_read_that_list_is_stored_again(k: StudioKernel, server: Engine, place: Callable[..., None]) -> None:  # noqa: F811
    """Of the files. The other one's copy of the list itself may go too, which costs 700 tokens once."""
    place(k)
    clean = set(server.seen) - set(with_word(server, "yew_grows")) - {h for h in server.seen if "_yew_" in h or bf.MAP_ID in h}
    cut(k, "yew")
    ask(k), quiet(k), ask(k)
    assert clean and clean <= set(server.seen)


@pytest.mark.parametrize("place", PLACES)
def test_forget_takes_the_text_and_leaves_the_name_as_the_list_of_now_does(k: StudioKernel, server: Engine, place: Callable[..., None]) -> None:  # noqa: F811
    """The list names files of the project, loaded or not, and a forgotten file is still there. So its text goes and its name stays, in every list alike."""
    place(k)
    assert with_word(server, "yew grows by the river")
    assert k.forget_brick(brick(k, "yew"))["ok"]
    if any(b.get("file") == "box.py" for b in k.active_bricks):
        assert k.forget_brick(brick(k, "box"))["ok"] and "box_grows" in list_of_now(k)
    ask(k), quiet(k), ask(k)
    assert with_word(server, "yew grows by the river") == [] and "yew grows by the river" not in kept_texts(k)
