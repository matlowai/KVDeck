"""A join that begins again tells all it has stored, and why it began again. CPU only: the real kernel and client, a pretended card."""
from __future__ import annotations

import threading

import pytest

from kvlink.studio.adapters import ServerBusyError
from kvlink.studio.kernel import _Stored

from test_full_card import NAMES, k  # noqa: F401  (the fixture)

SECONDS = 1000.0  # the pretended server says that every file took so many milliseconds


def slow(k, refuse_at: int = 0, change_at: int = 0):
    """The server takes a second for a file. At one of them it has no room once, or a file of the deck changes under it."""
    post, n = k.adapter._post, [0]

    def ask(path, body, timeout=0):
        if path != "/v1/kv/extract":
            return post(path, body, timeout)
        n[0] += 1
        if n[0] == refuse_at:
            raise ServerBusyError()
        code, said = post(path, body, timeout)
        if n[0] == change_at:
            with k._lock:
                k.bus_revision += 1
        return code, {**said, "extract_ms": SECONDS}

    k.adapter._post = ask
    return n


def all_anew(k) -> None:
    for name in NAMES:
        k.evict_brick(k.ids[name])
    for h in list(k.server.held):
        k.server.held.pop(h)
    k.adapter.invalidate_cache_ids(list(k.adapter._id_to_key))
    k._parked.clear()
    with k.defer_kv_sync():
        for name in NAMES:
            k.mount_file(name)


def mount_of(k) -> dict:
    return next(e for kind, e in k.stream_chat("hello", context_mode="kv_os") if kind == "mount")


def test_without_a_new_beginning_it_tells_what_it_told_before(k) -> None:
    all_anew(k)
    asked = slow(k)
    m = mount_of(k)
    assert m["began_again"] == [] and m["extract_total_ms"] == asked[0] * SECONDS
    assert sum(not b["cached"] for b in m["brick_meta"]) == asked[0] >= len(NAMES)
    m = mount_of(k)
    assert m["extract_total_ms"] == 0 and all(b["cached"] for b in m["brick_meta"]) and m["began_again"] == []


@pytest.mark.parametrize("how, why", [("refuse_at", "the server had no room"), ("change_at", "the deck changed")])
def test_a_join_that_begins_again_tells_all_it_stored(k, how, why) -> None:
    all_anew(k)
    asked = slow(k, **{how: 5})
    m = mount_of(k)
    assert m["began_again"] == [why]
    assert asked[0] > len(m["brick_meta"]), "nothing was stored twice, so this test shows nothing"
    assert m["extract_total_ms"] == (asked[0] - (how == "refuse_at")) * SECONDS, "seconds of the first pass are missing"
    assert not any(b["cached"] for b in m["brick_meta"])


def test_a_piece_of_an_earlier_pass_is_not_called_there_already() -> None:
    stored = _Stored()
    stored.ms = {"h1": 7.0, "h2": 5.0}
    stored.again = ["the deck changed"]
    last = {"extract_total_ms": 5.0, "compiled_count": 1, "brick_meta": [
        {"helios_brick_id": "h1", "cached": True, "extract_ms": 0.0}, {"helios_brick_id": "h2", "cached": False, "extract_ms": 5.0},
        {"helios_brick_id": "h0", "cached": True, "extract_ms": 0.0},
    ]}
    res = stored.told(last)
    assert (res["extract_total_ms"], res["compiled_count"]) == (12.0, 2)
    assert [(b["cached"], b["extract_ms"]) for b in res["brick_meta"]] == [(False, 7.0), (False, 5.0), (True, 0.0)]
    assert last["brick_meta"][0]["cached"], "what the kernel keeps for the next join was changed"


def in_a_quiet_moment(k, monkeypatch, search) -> list:
    """The quiet moment after the last answer comes while the search for a question is loading files."""
    repairs: list = []
    monkeypatch.setattr(k, "_room_when_idle", lambda: True)
    monkeypatch.setattr(k, "repair_next_front", lambda: repairs.append(1))

    def searched(*_):
        t = threading.Thread(target=k._refresh_when_idle)
        t.start()
        t.join(20)
        return search()

    monkeypatch.setattr(k, "_search_for", searched)
    return repairs


def test_no_repair_begins_while_a_question_loads_its_files(k, monkeypatch) -> None:
    repairs = in_a_quiet_moment(k, monkeypatch, lambda: None)
    assert mount_of(k) and not repairs, "the repair stores the files of the question beside the question"
    list(k.stream_chat("hello", context_mode="kv_os"))
    assert not k._asking
    k._refresh_when_idle()
    assert repairs, "and never again"


def test_the_look_was_before_the_question_came(k) -> None:
    joins: list = []
    k._sync_kv_once = lambda *a, **kw: joins.append(1) or {}
    k._doing.idle = True
    k._asking.add("a question")
    assert k._repair_front([k.ids[NAMES[0]]]) == (None, None) and not joins
    k._asking.clear()
    k._repair_front([k.ids[NAMES[0]]])
    assert joins


def test_a_search_that_fails_or_is_left_leaves_no_question_behind(k, monkeypatch) -> None:
    def fails():
        raise OSError("the disk")

    in_a_quiet_moment(k, monkeypatch, fails)
    with pytest.raises(OSError):
        list(k.stream_chat("hello", context_mode="kv_os"))
    assert not k._asking
    in_a_quiet_moment(k, monkeypatch, lambda: {"files": []})
    stream = k.stream_chat("hello", context_mode="kv_os")
    assert next(e for e in stream if e[0] == "files_found")
    stream.close()  # the person has closed the page
    assert not k._asking, "KVDeck would never repair anything again"
