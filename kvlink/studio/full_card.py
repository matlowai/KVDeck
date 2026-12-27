"""When the graphics card is full: how much is missing, which files a question names, and what the person is told.

The moving itself is in the kernel (`StudioKernel.make_room`). Every number comes from the server at the moment it is
needed. A server that does not say how much room it has is left alone.
"""
from __future__ import annotations

import re
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio.adapters import NO_PLACE, ServerBusyError

STATE_PAGES = 92  # what a brick takes beside its text on Qwen4-35B, asked from the server where it can say
SPARE_PAGES = 5_000  # stay free for compiling and for others at the same server
SPARE_SHARE = 6  # a small card keeps this part of its pages free for the answer and others, not more
MOST_NAMES = 200
PUT_ASIDE = "PUT ASIDE (no room left, you cannot see these files now; read_file shows one again): "


class CardFullError(ServerBusyError):
    """The card is full and nothing more can leave. The words are for the person."""

    def __init__(self, text: str) -> None:
        RuntimeError.__init__(self, text)


def put_aside_line(names: list[str], reader: str = "read_file") -> str:
    return PUT_ASIDE.replace("read_file", reader) + "; ".join(map(shown_name, names[-MOST_NAMES:])) + (f"; and {len(names) - MOST_NAMES} more" if len(names) > MOST_NAMES else "")


def left_out_text(names: Sequence[str]) -> str:
    """For the person, when the coding agent does not have all loaded files in front of it."""
    few = ", ".join(map(shown_name, names[:3])) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    one = len(names) == 1
    return f"{few} {'is' if one else 'are'} not, or not whole, in front of the agent. It knows {'its name' if one else 'their names'} and can read {'it' if one else 'them'}."


def without(aside: Iterable[str], loaded: Collection[str], read: Collection[str] = ()) -> dict[str, Any]:
    """What an answer is made without, for the person: empty if nothing is missing. `read`: files whose text a tool has given."""
    aside = [f for f in dict.fromkeys(aside) if f not in loaded]
    files = sorted(f for f in aside if f not in read)
    of = len(set(loaded)) + len(aside)
    return {"files": files, "of": of, "text": f"Without {len(files)} of {of} loaded files"} if files else {}


def back_text(back: int, asked: int) -> str:
    """After the person has asked for files that were put aside."""
    if back == asked:
        return "Loaded again. The next question has " + ("it." if asked == 1 else "them.")
    return f"{back} of {asked} files are loaded now. The others were taken out or cannot be loaded."


def pages_of(brick: Mapping[str, Any], page: int) -> int:
    return -(-int(brick.get("tokens") or 0) // page)


class Turn:
    """A question whose files another one has just taken off the card asks again, and from then on it is its turn: until the
    server has begun to answer, no other question of this KVDeck moves files. Else the same can happen to it again and again.

    `lock`: under which files are moved. The same thread has to give it back, so nothing is yielded meanwhile.
    """

    def __init__(self, lock: Any) -> None:
        self._lock, self.held = lock, False

    def take(self) -> None:
        if not self.held:
            self._lock.acquire()
            self.held = True

    def give_back(self) -> None:
        if self.held:
            self.held = False
            self._lock.release()


class Room:
    """What the server says of its pages. `known` is False if it does not say."""

    def __init__(self, said: Mapping[str, Any]) -> None:
        free, self.page = said.get("flare_free_kv_pages"), int(said.get("flare_kv_page_tokens") or 0)
        self.known = free is not None and self.page > 0
        # what others have loaded or are being answered is taken off already; idle pages the server frees by itself
        self.free = int(free or 0) + int(said.get("flare_cached_kv_pages_idle") or 0)
        states = int(said.get("flare_snapshot_capacity") or 0) - int(said.get("flare_free_snapshots") or 0)
        self.state = (-(-int(said.get("flare_snapshot_backing_pages") or 0) // states) if states > 0 else 0) or STATE_PAGES
        self.total = int(said.get("flare_total_kv_pages") or 0)
        self.held = None if (held := said.get("flare_cached_kv_pages_pinned")) is None else int(held)  # text of bricks, by whomever
        self.no_place = int(said.get(NO_PLACE) or 0)
        self.slots = int(said.get("flare_snapshot_capacity") or 0)  # places for states
        self.free_slots = None if (slots := said.get("flare_free_snapshots")) is None or not self.slots else int(slots)

    def for_answer(self, tokens: int) -> int:
        spare = -(-tokens // self.page) + SPARE_PAGES
        return min(spare, self.total // SPARE_SHARE) if self.total else spare

    def for_bricks(self, bricks: Iterable[Mapping[str, Any]]) -> int:
        need = 0
        for b in bricks:
            need += pages_of(b, self.page)  # the server may lay a copy of every file in line for the request
            if not b.get("helios_brick_id") or b.get("residency") == "TEXT_ONLY":
                need += pages_of(b, self.page) + self.state  # still to be compiled or brought back
        return need

    def freed_by(self, leave: Iterable[Mapping[str, Any]], lines: Mapping[str, Collection[str]]) -> int:
        """Pages that are free once all of these have left. `lines`: for every loaded brick, the files in front of it.

        The server keeps the text of a brick while another brick stands behind it: then only its state and its copy go.
        """
        leave = list(leave)
        gone = {str(b["id"]) for b in leave}
        held = {i for b, front in lines.items() if b not in gone for i in front}
        return sum((1 if str(b["id"]) in held else 2) * pages_of(b, self.page) + self.state for b in leave)


def named_in(text: str, files: Collection[str]) -> list[str]:
    """Those of the files that a text names by path or by file name, in the order of the text."""
    low, found = text.lower(), {}
    for f in files:
        for name in (f, f.rsplit("/", 1)[-1]):
            if (name := name.lower()) not in low:
                continue  # without a pattern: Python keeps 512 of them, so those of a big deck were made anew for every question
            hit = re.search(rf"(?<![\w./-]){re.escape(name)}(?![\w/-]|\.\w)", low)
            if hit:
                found[f] = hit.start()
                break
    return sorted(found, key=found.__getitem__)


def moved_text(in_memory: int, off_card: int) -> str:
    n = in_memory + off_card
    files = "1 file you have not used for a while was" if n == 1 else f"{n} files you have not used for a while were"
    if not off_card:
        return f"Card full: {files} moved to the computer's memory."
    if not in_memory:
        return f"Card full: {files} taken off the card and will be read again when needed (there is no memory left for them)."
    return f"Card full: {files} moved, {in_memory} to the computer's memory. The other {off_card} will be read again when needed."


GOES_ON = " The answer had stopped for want of room and goes on now."
WAITS = "Card full: this answer waits until another one on this server has ended. Nothing can be moved out of its way."


def let_go_text() -> str:
    return "Card full: files that were still on the card but not loaded any more were let go." + GOES_ON


def ended_text(pinned: int, kept: int) -> str:
    """The answer stood still, nothing can leave and nobody else is answered who could give room back."""
    held = " and ".join(filter(None, [f"{pinned} pinned" if pinned else "", f"{kept} that you brought back" if kept else ""]))
    return (
        "The answer ended here: the graphics card is full, and nothing could be moved out of its way. What it had written until then is not the whole answer."
        + (f" Among the loaded files are {held}." if held else "")
        + f" Take files out of the deck{' or unpin some' if pinned else ''}, then ask again."
    )


def too_much_text(files: int) -> str:
    left = "1 file" if files == 1 else f"{files} files"
    return f"Card full: this question needs more files than fit beside each other. It goes on without {left} of them; ask about {'it' if files == 1 else 'them'} in a question of its own."


def full_text(room: Room, need: int, files: int, pinned: int, kept: int, page_bytes: int) -> str:
    def gib(pages: int) -> str:
        return f"{max(0, pages) * page_bytes / 2**30:.1f} GiB"

    held = [w for w in (f"{pinned} pinned" if pinned else "", f"{kept} that you brought back with Undo" if kept else "") if w]
    numbers = f" The {'file that has to stay needs' if files == 1 else f'{files} files that have to stay need'} about {gib(need)}, and {gib(room.free)} are free." if room.known else ""
    return (
        f"The graphics card is full and nothing more can be moved out of the way. Nothing is lost.{numbers}"
        + (f" Among them are {' and '.join(held)}." if held else "")
        + " You can take files out of the deck" + (", unpin some" if pinned else "")
        + ", or ask again when other answers on this server have ended."
    )
