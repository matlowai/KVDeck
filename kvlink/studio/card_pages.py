"""How much room the model server has: on the graphics card, and in the computer's memory if it was started with `--kv-cache-extend`.

Flare then gives out pages of two kinds under one count. The state that belongs to every stored file goes to the computer's memory
first, text and answers to the card first. Text that no longer fits the card goes to the computer's memory without a word, and an
answer that reads there is slower. So free pages of both kinds together say nothing about whether a file fits: text is counted
against the card, and all together against both.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional

STATE_PAGES = 92  # what a stored file takes beside its text on Qwen4-35B, where the server does not say
ROOM = "kvdeck_room"  # the server's own count of what can be had at this moment, if it is new enough to count all of it
ON_ITS_WAY = 'flare_kv_pages{holder="retiring"}'  # given back, but the card is not done with them yet. An older server leaves them out of what can be had
STORED_TEXT, STORED_STATES = "kvdeck_stored_text", "kvdeck_stored_states"  # from the server's list of stored files, by whomever: pages, and how many
# The files on the card whose states lie in the computer's memory, by handle. Only from a server that sends states there by itself:
# it keeps those of the first piece and of the last four, and fetches another one when a question needs it.
STATES_ELSEWHERE = "kvdeck_states_elsewhere"
STATES_LEAVE = "kvdeck_states_may_leave"  # for so many more there is room
STATES_KEPT = 5


class Pages(int):
    """A number of pages, and how many of them have to lie on the card. A plain number counts as text: all of it has to."""

    card: int

    def __new__(cls, every: int = 0, card: Optional[int] = None) -> Pages:
        self = super().__new__(cls, every)
        self.card = getattr(every, "card", int(every)) if card is None else int(card)
        return self

    def __add__(self, other: int) -> Pages:  # type: ignore[override]
        return Pages(int(self) + int(other), self.card + Pages(other).card)

    __radd__ = __add__

    def __sub__(self, other: int) -> Pages:  # type: ignore[override]
        return Pages(int(self) - int(other), self.card - Pages(other).card)


def most(*some: int) -> Pages:
    """The larger one of each count."""
    return Pages(max(map(int, some)), max(Pages(n).card for n in some))


class Free(NamedTuple):
    every: int  # card and computer's memory together
    card: int  # for text and answers
    on_card: int  # pages of the card, used or not
    in_memory: int  # pages in the computer's memory, used or not


def state_pages(said: Mapping[str, Any]) -> int:
    """Pages of the state that belongs to every stored file."""
    states = _n(said, "flare_snapshot_capacity") - _n(said, "flare_free_snapshots")
    return (-(-_n(said, "flare_snapshot_backing_pages") // states) if states > 0 else 0) or STATE_PAGES


def _n(said: Mapping[str, Any], name: str) -> int:
    return int(said.get(name) or 0)


def _copies(said: Mapping[str, Any]) -> int:
    """Pages of joined copies that nobody reads, as an older server counts them. While somebody is answered, was set aside or waits, one may be needed."""
    if any(_n(said, n) for n in ("flare_active_requests", "flare_swapped_requests", "flare_pending_requests")):
        return 0
    return max(0, _n(said, "flare_cached_kv_pages_pinned") - _n(said, STORED_TEXT) - _n(said, "flare_kvlink_held_front_pages"))


def shared_pages(said: Mapping[str, Any]) -> int:
    """So many pages of these copies are none of their own. A copy of files that are joined in the order in which they were stored
    lies on the pages of the files (1,073 pages counted, 80 there). The next question with the same files needs no other copy, but
    with other files it does, and then the old one gives nothing back."""
    there = _n(said, "flare_total_kv_pages") - sum(_n(said, n) for n in (
        "flare_free_kv_pages", "flare_snapshot_backing_pages", STORED_TEXT, "flare_kvlink_held_front_pages", ON_ITS_WAY,
    ))
    return max(0, _copies(said) - max(0, there))


def free_pages(said: Mapping[str, Any]) -> Optional[Free]:
    """What can be had: free now, or freed by the server itself when it needs it. None: it does not say."""
    if said.get("flare_free_kv_pages") is None:
        return None
    now, memory, total = _n(said, "flare_free_kv_pages"), _n(said, "flare_host_kv_pages"), _n(said, "flare_total_kv_pages")
    on_card = _n(said, "flare_device_kv_pages") or total - memory
    if ROOM in said and not memory:  # it knows what running answers hold, and what is on its way back
        return Free(_n(said, ROOM), _n(said, ROOM), total, 0)
    if total and STORED_TEXT in said:
        # Only stored files and running requests hold pages for good. All else is what the server likes to keep, old questions with
        # their states and the joined copies of decks, and it gives that up by itself, one after the other, when something needs room.
        # None of its counters says so: the idle one has a page once for every text that uses it, up to more than all pages there
        # are, and both that and the one of what can be had leave out the joined copies.
        text = _n(said, STORED_TEXT) + _n(said, "flare_kvlink_held_front_pages") + _n(said, "flare_request_kv_pages") + _n(said, "flare_reserved_kv_pages")
        every = max(now, total - text - (_n(said, STORED_STATES) + _n(said, "flare_active_requests")) * state_pages(said))
        if "flare_obtainable_kv_pages" in said and not memory:
            # That is too much: the places for states overlap, so with many of them in use a state seems smaller than what it keeps when the
            # others have gone (122 and 147 pages, 1,230 for 45 files). A question that was sent with that found 7 pages left for its own
            # text and never began. The server's own number leaves out only the joined copies, which it would give up if nobody reads them.
            every = min(every, max(now, _n(said, "flare_obtainable_kv_pages") + _copies(said)))
    else:
        text = _n(said, "flare_cached_kv_pages_pinned") + _n(said, "flare_request_kv_pages") + _n(said, "flare_reserved_kv_pages")
        every = now + _n(said, "flare_cached_kv_pages_idle")
        every = min(every, total) if total else every
    if not memory:
        return Free(every, every, total, 0)
    return Free(every, max(_n(said, "flare_free_device_kv_pages"), min(every, on_card - text)), on_card, memory)


def where_text(said: Mapping[str, Any], page_bytes: int) -> str:
    """For the person: what lies where. Empty if the server does not say, or has all of it on the card."""
    free = free_pages(said)
    if free is None or not free.in_memory:
        return ""
    card, memory = _n(said, "flare_free_device_kv_pages"), _n(said, "flare_free_host_kv_pages")

    def gib(pages: int) -> str:
        return f"{max(0, pages) * page_bytes / 2**30:.1f} GiB"

    # Certain, not all: states may lie on the card, and then more text lies in the memory.
    text = free.in_memory - memory - _n(said, "flare_snapshot_backing_pages")
    slow = f" At least {gib(text)} of it is text that no longer fitted the card; storing files and answers are slower with that." if text > state_pages(said) else ""
    return (
        f"On the card: {gib(free.on_card - card)} used, {gib(free.card)} can be had for the text of files and for answers. "
        f"In the computer's memory: {gib(free.in_memory - memory)} of {gib(free.in_memory)} used, first of all for the model states of the files.{slow}"
    )
