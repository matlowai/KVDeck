"""When the graphics card is full: how much is missing, which files a question names, and what the person is told.

The moving itself is in the kernel (`StudioKernel.make_room`). Every number comes from the server at the moment it is
needed. A server that does not say how much room it has is left alone.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import stopping
from kvlink.studio.card_pages import ON_ITS_WAY, ROOM, STATES_ELSEWHERE, STATES_KEPT, STATES_LEAVE, STORED_TEXT, Pages, free_pages, shared_pages, state_pages
from kvlink.studio.adapters import NO_PLACE, ServerBusyError

SPARE_PAGES = 5_000  # stay free for compiling and for others at the same server
COMES_BACK = (0.25, 0.5)  # seconds for pages that are on their way: of 25 recorded cases 18 had them after the first and 24 after both
SPARE_SHARE = 6  # a small card keeps this part of its pages free for the answer and others, not more
MOST_NAMES = 200
PUT_ASIDE = "PUT ASIDE (no room left, you cannot see these files now; read_file shows one again): "


class CardFullError(ServerBusyError):
    """The card is full and nothing more can leave. The words are for the person."""

    def __init__(self, text: str) -> None:
        RuntimeError.__init__(self, text)


def put_aside_line(names: list[str], reader: str = "read_file") -> str:
    """`reader` empty: the model has no tools for this answer, so none is named."""
    return (PUT_ASIDE.replace("read_file", reader) if reader else PUT_ASIDE.replace("; read_file shows one again", "")) + "; ".join(map(shown_name, names[-MOST_NAMES:])) + (f"; and {len(names) - MOST_NAMES} more" if len(names) > MOST_NAMES else "")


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


def settled(look: Callable[[], Mapping[str, Any]], short: Callable[[Room], int], way: str = "") -> Room:
    """The server's numbers once files have left or a question was refused. If an older one is still short and pages are on their way
    back, or it still holds a question that was taken back, they are waited for a moment: else more files would leave for room that
    comes by itself. Nothing leaves after Stop. `way`: see `Room`."""
    stopping.check()
    room = Room(look(), way)
    for pause in COMES_BACK:
        if not room.guessed or not room.comes_back or short(room) <= 0:
            break
        stopping.sleep(pause)
        stopping.check()
        room = room.again(look())
    return room


def until_it_speaks(stream: Iterator[dict[str, Any]], runs: Callable[[], None] = lambda: None) -> list[dict[str, Any]]:
    """The first events of an answer, up to the first that is not only `told` (room was made for it). A question can be taken back
    after that too, and is then asked again like one that was refused at once. `runs`: called when the server has let it in."""
    begun: list[dict[str, Any]] = []
    for event in stream:
        runs()
        begun.append(event)
        if event.get("type") != "told":
            break
    return begun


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
    """What the server says of its pages. `known` is False if it does not say.

    `way`: how the loaded files are joined for a question. The ortho way reads the states of all files, so none can be left in the
    computer's memory for it. The server can send them there all the same, and then they come back for the question."""

    def __init__(self, said: Mapping[str, Any], way: str = "") -> None:
        self.way, self.reads_all = way, way.startswith("jepa_gdn_ortho")
        free, self.page = free_pages(said), int(said.get("flare_kv_page_tokens") or 0)
        self.known = free is not None and self.page > 0
        # what others have loaded or are being answered is taken off already; what nobody holds the server frees by itself
        self.free = Pages(free.every, free.card) if free else Pages()
        self.on_card, self.in_memory = (free.on_card, free.in_memory) if free else (0, 0)
        # So much less the server itself says that it can give at this moment. It leaves out joined copies that it would give up; but
        # answers that run hold more states than one each, and that only the server knows. Beside them its own number counts.
        now = said.get("flare_obtainable_kv_pages")
        self.held_now = 0 if now is None or self.in_memory or ROOM in said else max(0, int(self.free) - int(now))
        # An older server: what a file gives back when it leaves is only guessed, and its number tells afterwards. Besides, a question
        # that is joined there and finds no room for its own text waits without end, where a newer one says no.
        self.guessed = now is not None and STORED_TEXT in said and ROOM not in said and not self.in_memory
        self.shared = shared_pages(said) if self.guessed else 0  # to be added to what other files than those of the last question need
        self.others = int(said.get("flare_active_requests") or 0)  # answers that run, whoever asked. They give room back when they end
        # pages that are on their way, or a question that waits although nobody is answered: the server may not have let go of it yet
        self.comes_back = bool(said.get(ON_ITS_WAY) or said.get("flare_pending_requests") and not self.others)
        self.state = state_pages(said)
        self.elsewhere = frozenset(said.get(STATES_ELSEWHERE) or ())  # files on the card whose states are not there
        # So many states more can leave the card for good: the server sends them away while the computer's memory has room for them.
        self.may_leave = 0 if self.reads_all else int(said.get(STATES_LEAVE) or 0)
        self.held = None if (held := said.get("flare_cached_kv_pages_pinned")) is None else int(held)  # text of bricks, by whomever
        self.no_place = int(said.get(NO_PLACE) or 0)
        self.slots = int(said.get("flare_snapshot_capacity") or 0)  # places for states
        self.free_slots = None if (slots := said.get("flare_free_snapshots")) is None or not self.slots else int(slots)

    def again(self, said: Mapping[str, Any]) -> Room:
        """The server's numbers of afterwards, for the same way of joining."""
        return Room(said, self.way)

    def for_answer(self, tokens: int) -> int:
        spare = -(-tokens // self.page) + SPARE_PAGES
        return min(spare, self.on_card // SPARE_SHARE) if self.on_card else spare

    def short(self, want: int, gain: int = 0) -> int:
        """So many pages are missing for `want`, after `gain` has come free; 0 or less: it fits. The text has to fit the card, all
        together the card and the computer's memory."""
        left = self.free + gain - want
        return -min(int(left), left.card)

    def with_state(self, text: int) -> Pages:
        """Text and one state. The state may lie in the computer's memory, if the server uses it."""
        return Pages(text + self.state, text if self.in_memory else None)

    def given_back(self, brick: Mapping[str, Any], text: int) -> Pages:
        """Pages that are free when this file has left: its text, and its state if that is on the card."""
        return Pages(text) if brick.get("helios_brick_id") in self.elsewhere else self.with_state(text)

    def for_bricks(self, bricks: Iterable[Mapping[str, Any]]) -> Pages:
        need, new = Pages(), 0
        for b in bricks:
            need += pages_of(b, self.page)  # the server may lay a copy of every file in line for the request
            if not b.get("helios_brick_id") or b.get("residency") == "TEXT_ONLY":
                new += 1
                need += self.with_state(pages_of(b, self.page))  # still to be compiled or brought back
            elif self.reads_all and b["helios_brick_id"] in self.elsewhere:
                need += self.with_state(0)
        # They are stored one after the other, and meanwhile the states of those before leave for the computer's memory.
        gone = min(self.may_leave, max(0, new - STATES_KEPT)) * self.state
        return need - Pages(gone, 0 if self.in_memory else None) if gone else need

    def to_begin(self, joined: int, own: int) -> Pages:
        """Pages that a question needs to get its first word from an older server: `joined` for its files, and beside them its own
        text of `own` tokens and a state."""
        return joined + self.with_state(-(-own // self.page))

    def freed_by(self, leave: Iterable[Mapping[str, Any]], lines: Mapping[str, Collection[str]]) -> Pages:
        """Pages that are free once all of these have left. `lines`: for every loaded brick, the files in front of it.

        The server keeps the text of a brick while another brick stands behind it: then only its state and its copy go.
        Where all states are read, one that is elsewhere counts too: it does not have to come back then.
        """
        leave = list(leave)
        gone = {str(b["id"]) for b in leave}
        held = {i for b, front in lines.items() if b not in gone for i in front}
        texts = ((b, (1 if str(b["id"]) in held else 2) * pages_of(b, self.page)) for b in leave)
        return sum((self.with_state(text) if self.reads_all else self.given_back(b, text) for b, text in texts), Pages())


def room_for_text(said: Mapping[str, Any]) -> float:
    """So many tokens of text the card can still take beside the files. No file leaves a full card so that others can go as text."""
    free, page = free_pages(said), int(said.get("flare_kv_page_tokens") or 64)
    return math.inf if free is None else (free.card - SPARE_PAGES // SPARE_SHARE + 1) * page - 1


def named_in(text: str, files: Collection[str]) -> list[str]:
    """Those of the files that a text names by path or by file name, in the order of the text. A path may begin with "./", as terminals print it."""
    low, found = text.lower(), {}
    for f in files:
        for name, here in ((f, r"(?:\./)?"), (f.rsplit("/", 1)[-1], "")):  # "./a.py" is not the a.py of another folder
            if (name := name.lower()) not in low:
                continue  # without a pattern: Python keeps 512 of them, so those of a big deck were made anew for every question
            hit = re.search(rf"(?<![\w./-]){here}{re.escape(name)}(?![\w/-]|\.\w)", low)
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
    who = "file that has to stay needs" if files == 1 else f"{files} files that have to stay need"
    text, has = Pages(need).card, room.free.card
    if not room.known:
        numbers = ""
    elif not room.in_memory:
        numbers = f" The {who} about {gib(need)}, and {gib(room.free)} are free."
    elif text > has:
        numbers = f" The {who} about {gib(text)} on the card, and {gib(has)} are free there."
    else:
        numbers = f" With their model states the {who} about {gib(need)}, and card and computer's memory have {gib(room.free)} free together."
    return (
        f"The graphics card is full and nothing more can be moved out of the way. Nothing is lost.{numbers}"
        + (f" Among them are {' and '.join(held)}." if held else "")
        + " You can take files out of the deck" + (", unpin some" if pinned else "")
        + ", or ask again when other answers on this server have ended."
    )
