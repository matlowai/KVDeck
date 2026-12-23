"""A file that is forgotten or cut while another brick is being compiled behind it leaves no text behind.

CPU only. The real kernel runs against adapters that keep the books of a server with bricks.
"""
from __future__ import annotations

import threading

import pytest

from test_brick_fronts import add, k  # noqa: F401
from test_forgotten_text import k as helios, places  # noqa: F401


def everywhere(k) -> str:
    """Every text a model could still get, and everything in the folder of fronts."""
    now = {*k._active_helios_ids.values(), *k._parked.values(), *k._spares}
    made = [t for h, pair in k.adapter.made.items() if h in now for t in pair]
    disk = [f.read_text(encoding="utf-8") for f in k.state_dir.rglob("*.txt")]
    return "\n".join([*made, *k._fronts._texts.values(), *disk])


def cut_mark(k, brick_id: str) -> dict:
    text = next(b["content"] for b in k.active_bricks if b["id"] == brick_id)
    at = text.index("MARK-ash")
    return k.excise_brick_range(brick_id, at, at + 8)


ACTS = {"forget": lambda k, a: k.forget_brick(a), "cut": cut_mark}


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("how", ["loading a file", "asking a question"])
def test_nothing_is_published_that_was_planned_before(k, act: str, how: str) -> None:  # noqa: F811
    a, = add(k, "ash")
    real, during = k.adapter.extract_brick, []

    def slow(brick_id, body_text, *args, **kw):
        out = real(brick_id, body_text, *args, **kw)
        if "MARK-birch" in body_text and not during:
            t = threading.Thread(target=lambda: during.append(ACTS[act](k, a)))
            during.append(t)
            t.start()
            t.join(3)
        return out

    k.adapter.extract_brick = slow
    if how == "loading a file":
        add(k, "birch")
    else:
        with k.defer_kv_sync():
            add(k, "birch")
        k.sync_kv(for_question=True)
    during[0].join(20)
    assert during[1]["ok"]
    add(k, "cedar")
    k.sync_kv(for_question=True)
    assert "MARK-ash" not in everywhere(k)
    assert "MARK-birch" in everywhere(k) and "MARK-cedar" in everywhere(k)  # the others were read in the end


def while_compiling(k, word: str, act) -> list:
    """Run `act` in a second thread while the brick with this word is being compiled."""
    real, during = k.adapter.extract_brick, []

    def slow(brick_id, body_text, *args, **kw):
        out = real(brick_id, body_text, *args, **kw)
        if word in body_text and not during:
            during.append(threading.Thread(target=act))
            during[0].start()
            during[0].join(3)
        return out

    k.adapter.extract_brick = slow
    return during


def test_bricks_handed_in_do_not_bring_the_forgotten_file_back(k) -> None:  # noqa: F811
    a, _ = add(k, "ash", "birch")
    handed = [{**b, "content": b["content"] + "one more line\n"} for b in k.active_bricks]
    during = while_compiling(k, "MARK-birch", lambda: k.forget_brick(a))
    k.sync_kv(override_bricks=handed)
    during[0].join(20)
    assert "MARK-ash" not in everywhere(k) and a not in {b["id"] for b in k.active_bricks}


def test_somebody_who_forgets_all_the_time_stops_the_sync_and_nothing_is_published(k) -> None:  # noqa: F811
    add(k, "ash")
    real = k.adapter.extract_brick

    def always(brick_id, *args, **kw):
        out = real(brick_id, *args, **kw)
        k._fronts.forget("nobody")
        return out

    k.adapter.extract_brick = always
    with k.defer_kv_sync():
        b, = add(k, "birch")
    with pytest.raises(RuntimeError, match="forgotten"):
        k.sync_kv()
    assert b not in k._fronts.recs and b not in k._active_helios_ids
    k.adapter.extract_brick = real
    assert k.sync_kv()["compiled_count"] >= 1 and b in k._active_helios_ids


def test_the_same_with_the_client_of_a_flare_server(helios) -> None:  # noqa: F811
    k = helios
    (k.workspace_root / "elm.md").write_text("The elm grows by the river.\n" * 200, encoding="utf-8")
    during = while_compiling(k, "The elm", lambda: k.forget_brick(k.ids["ash"]))
    k.mount_file("elm.md")
    during[0].join(20)
    k.sync_kv(for_question=True)
    k.sync_kv(skip_mount=True)
    left = places(k)
    assert left and all("timemachine" in p for p in left), left


def test_a_result_from_before_is_not_kept_for_the_next_question(k) -> None:  # noqa: F811
    """After the join a sync still draws the memory map. The result, which holds the start of every page, is remembered
    after that."""
    a, _, c = add(k, "ash", "birch", "cedar")
    real, during = k.get_vram_map_snapshot, []

    def late(*args, **kw):
        if not during:
            during.append(1)
            with k.defer_kv_sync():  # as a second thread that has not come to its own sync yet
                k.forget_brick(a)
        return real(*args, **kw)

    k.get_vram_map_snapshot = late
    with k.defer_kv_sync():
        k.evict_brick(c)
    k.sync_kv(skip_mount=True)
    assert during and "MARK-ash" not in repr(k._last_sync_fast_res)
    assert a not in {m["id"] for m in k.sync_kv(skip_mount=True)["brick_meta"]}
    assert "MARK-ash" not in everywhere(k)
