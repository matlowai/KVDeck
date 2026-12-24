"""A file that other files stand behind frees little: the server keeps its text. CPU only, no server."""
from __future__ import annotations

from kvlink.studio.full_card import Room


def test_room_counts_the_text_of_a_file_only_when_nobody_stands_behind_it() -> None:
    room = Room({"flare_free_kv_pages": 0, "flare_kv_page_tokens": 64, "flare_snapshot_capacity": 0})
    a, b, c = ({"id": n, "tokens": 640} for n in "abc")
    lines = {"a": set(), "b": {"a"}, "c": {"a", "b"}}
    assert room.freed_by([c], lines) == 20 + 92
    assert room.freed_by([a], lines) == 10 + 92  # b and c stand behind it, its text stays on the card
    assert room.freed_by([a, b], lines) == 2 * (10 + 92)
    assert room.freed_by([a, b, c], lines) == 3 * (20 + 92)
