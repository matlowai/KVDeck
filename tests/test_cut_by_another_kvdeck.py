"""Another KVDeck on the same folder cuts a function out of a file, or it was cut while this one was closed. The text goes here too, and so does the
name of the function: out of the list of names in front of the files, and with an earlier list. The pretended server is that of test_store_behind.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import pytest

from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import ask, quiet
from test_an_earlier_list import PLACES, cut, k, list_of_now, loaded_behind_text, with_word  # noqa: F401
from test_cuts import Model
from test_store_behind import Engine, engine, make, server  # noqa: F401


@pytest.fixture
def other(k: StudioKernel, tmp_path: Path) -> Iterator[StudioKernel]:  # noqa: F811
    o = second(k, tmp_path)
    yield o
    o.close()


def second(k: StudioKernel, tmp_path: Path) -> StudioKernel:  # noqa: F811
    return StudioKernel(k.workspace_root, adapter=Model(), state_dir=tmp_path / "state")


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("name", ["yew", "box"])  # in an earlier list only; in the list of now
def test_the_name_goes_here_too(k: StudioKernel, other: StudioKernel, server: Engine, name: str, place: Callable[..., None]) -> None:  # noqa: F811
    place(k)
    assert with_word(server, f"{name}_grows")
    cut(other, name)
    ask(k), quiet(k), ask(k)
    assert with_word(server, f"{name}_grows") == [] and f"{name}_grows" not in list_of_now(k)
    assert "alder_grows" in list_of_now(k) or not [b for b in k.active_bricks if b.get("file")], "the others keep theirs"


def fronts(k: StudioKernel) -> dict[str, list[str]]:  # noqa: F811
    return {i: [r["front"] for r in k._fronts.versions(i)] for i in k._fronts.recs}


def test_a_name_that_is_in_no_list_drops_nothing(k: StudioKernel, other: StudioKernel, server: Engine) -> None:  # noqa: F811
    loaded_behind_text(k)
    was, there = fronts(k), set(server.seen)
    server.read.clear()
    cut(other, "bush13")
    ask(k), quiet(k), ask(k)
    assert server.read == [] and fronts(k) == was and set(server.seen) == there


@pytest.mark.parametrize("name", ["yew", "box", "bush13"])
def test_what_was_cut_while_this_one_was_closed(k: StudioKernel, server: Engine, tmp_path: Path, name: str) -> None:  # noqa: F811
    loaded_behind_text(k)
    k.close()
    was = {f: f.read_bytes() for g in ("fronts_*.json", "**/*.txt") for f in (tmp_path / "state").glob(g)}
    o = second(k, tmp_path)
    cut(o, name)
    o.close()
    for f, b in was.items():  # as after a cut by a program that knows nothing of fronts, such as `kvdeck chat --no-session`
        f.write_bytes(b)
    again = make(tmp_path, server, names=[])
    try:
        had = fronts(again)
        assert had, "else this tests nothing"
        for n in ("alder", "cedar"):
            again.mount_file(f"{n}.py")
        ask(again), quiet(again), ask(again)
        sent = "".join(str(r) for r in server.sent[-3:])
        assert f"{name}_grows" not in list_of_now(again) + sent and with_word(server, f"{name}_grows") == []
        assert (fronts(again).keys() >= had.keys()) == (name == "bush13")
    finally:
        again.close()


def test_a_start_with_an_old_cut_reads_nothing_again(k: StudioKernel, server: Engine, tmp_path: Path) -> None:  # noqa: F811
    """What was cut before the lists were made is in none of them, so the files are found as they were at each start."""
    cut(k, "yew"), cut(k, "box")
    ask(k), quiet(k), ask(k)
    k.close()
    again = make(tmp_path, server, names=[])
    try:
        was = fronts(again)
        again.mount_file("alder.py")
        ask(again)
        assert was and was.items() <= fronts(again).items()
    finally:
        again.close()


def test_a_file_with_more_functions_than_the_list_has_room_for(tmp_path: Path, server: Engine) -> None:  # noqa: F811
    """The list has the first 24 names of a file. After a cut those that follow move up, and one of them can be cut as well."""
    k = make(tmp_path, server, names=[])  # noqa: F811
    try:
        text = "".join(f"def grows_{i:02d}():\n    return '{i:02d} by the river'\n\n\n" for i in range(34))
        (k.workspace_root / "long.py").write_text(text, encoding="utf-8")
        (k.workspace_root / "elm.py").write_text("def elm():\n    return 1\n\n\n" + "".join(f"elm_{i} = {i}\n" for i in range(130)), encoding="utf-8")
        for first, last in ((0, 10), (28, 29)):
            part = text[text.index(f"def grows_{first:02d}") : text.index(f"def grows_{last:02d}")]
            if first:
                k.mount_file("long.py"), k.mount_file("elm.py"), ask(k), quiet(k)
                assert "grows_28" in list_of_now(k)
            assert k.cut_from_editor("long.py", text.index(part), text.index(part) + len(part), part)["ok"]
        ask(k), quiet(k), ask(k)
        assert "grows_28" not in list_of_now(k) and "grows_29" in list_of_now(k) and with_word(server, "grows_28") == []
    finally:
        k.close()
