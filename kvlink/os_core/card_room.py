"""Room on a full graphics card for `kvdeck chat`: files leave and come back by themselves.

The arithmetic and the words are the studio's (kvlink/studio/full_card.py). Nothing is asked and nothing moves before the
server has refused something. From then on, while a file is put aside, the server's numbers are read before each question.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Collection, Optional, TypeVar

from kvlink.shown_name import shown_name
from kvlink.studio import full_card, moves
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, KV_BYTES_PER_PAGE, ServerBusyError
from kvlink.studio.asked import OWN_TOKENS
from kvlink.studio.cloud_models import BrokeOff

from .tools import FileNotLoaded

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

T = TypeVar("T")
TRIES = 4  # a refused request is sent so often at most, each time after more files have left
MOST_NAMES = 3
BATCH = 12  # bricks moved with one request, as in the studio


class CardRoom:
    def __init__(self, runtime: "KVOSRuntime") -> None:
        self._rt = runtime
        self.for_a_better_place = False  # while a stored file is stored again only for that: no other leaves a full card for it
        self._aside: set[str] = set()  # moved away because the card was full; not those the person or a budget moved
        self._needed: set[str] = set()  # named in the question that is being answered, or edited for it
        self._stay: set[str] = set()  # brought back by the person with /back
        self._moves: list[list[str]] = []  # for /back, the last one at the end
        self._untold: list[str] = []
        self._said_without: list[str] = []  # the files that the person knows are missing in this answer
        self._in_a_line: set[str] = set()  # those that another line for this question is about
        self.answer = DEFAULT_THINKING_MAX_TOKENS
        self.joined: frozenset[str] = frozenset()  # the stored files of the last question that was let in

    # What is aside

    def aside(self) -> list[str]:
        rt = self._rt
        return sorted(lid for lid in self._aside if lid in rt._handles and lid not in rt._mounted)

    def lines_for_model(self) -> list[str]:
        names = [lid for lid in self.aside() if self._rt.tools.may_refresh(lid.partition("::")[0])]
        return [full_card.put_aside_line(names).replace("read_file", "read")] if names else []  # the tool's name here

    def forget(self, lid: str) -> None:
        """The person or a budget has moved this file: it does not come back by itself."""
        self._aside.discard(lid)
        self._stay.discard(lid)

    def tell(self, line: str) -> None:
        """For the person, with what comes next on the screen."""
        if line and line not in self._untold:
            self._untold.append(line)

    def told(self) -> list[str]:
        """The lines for the person that were not shown yet."""
        lines, self._untold = self._untold, []
        return lines

    def say_without(self) -> None:
        """For the person, before the answer: which loaded files it is made without. Once for a question, again if it is others.

        Not if another line has just said it of all of them. If it did of some, the number is that of all and the others come first."""
        aside = self.aside()
        if set(aside) - self._in_a_line and aside != self._said_without:
            names = ", ".join(map(shown_name, sorted(aside, key=self._in_a_line.__contains__)[:MOST_NAMES]))
            more = len(aside) - MOST_NAMES
            said = full_card.without(aside, self._rt._mounted)["text"]
            self.tell(f"{said}: {names}" + (f" and {more} more. /back list shows them, /back all brings them back." if more > 0 else ". /back all brings them back."))
        self._said_without = aside

    # Before a question

    def new_question(self, text: str, *, more: bool = False) -> None:
        """`more`: the person adds this to the question that is being answered."""
        if not more:
            self._needed, self._said_without, self._in_a_line = set(), [], set()
        rt = self._rt
        lids = [*rt._mounted, *self.aside()]
        named = set(full_card.named_in(text, {lid.partition("::")[0] for lid in lids}))
        for lid in lids:
            if lid.partition("::")[0] in named:
                self.need(lid)

    def need(self, lid: str) -> None:
        self._needed.add(lid)
        self._rt.compactor.touch(lid)

    def before_question(self) -> None:
        """Files that the question names come back, and the rest makes room for them."""
        aside = self.aside()
        if not aside:
            return
        for lid in aside:
            if lid in self._needed:
                self._call_back(lid)
        self.make_room()

    def _call_back(self, lid: str) -> None:
        try:
            self._rt.reload_brick(lid)
        except FileNotLoaded as exc:
            if isinstance(exc.__cause__, full_card.CardFullError):
                raise exc.__cause__
            if self._rt.tools.may_refresh(lid.partition("::")[0]):  # a hidden name is not told to the model
                self._rt._pending_notices.append(str(exc))

    def bring_back(self, which: str = "") -> dict[str, Any]:
        """`/back`: the files of the last line come back and stay. Others leave if there is no room for all.

        `/back all`: every file that is put aside. `/back list` only shows them."""
        if which not in ("", "all", "list"):
            return {"ok": False, "error": "Usage: /back, /back all or /back list. One file: /reload-brick FILE, or name it in a question."}
        lids = self.aside() if which else []
        if which == "list" and lids:
            return {"ok": True, "output": "\n".join(["Loaded, but not on the card now:", *(f"  {shown_name(lid)}" for lid in lids)])}
        while self._moves and not lids:
            lids = [lid for lid in self._moves.pop() if lid in self.aside()]
        if not lids:
            return {"ok": True, "output": "No file is put aside."}
        if which:
            self._moves, self._stay = [], set()  # only these: if all had to stay, the next question would find no room
        self._stay.update(lids)
        back, failed = [], []
        for lid in lids:
            try:
                self._rt.reload_brick(lid)
                back.append(lid)
            except (FileNotLoaded, ServerBusyError) as exc:
                self._stay.discard(lid)
                failed.append(str(exc))
        return {"ok": not failed, "back": back, "output": "\n".join([*([f"Back: {', '.join(back)}"] if back else []), *dict.fromkeys(failed)])}

    # Making room

    def fit(self, do: Callable[[], T], *, lid: str = "", tokens: int = 0) -> T:
        """Do it, and when the server has no room, make some and do it again. `lid`, `tokens`: the file that is to be loaded."""
        for refused in range(1, TRIES):
            try:
                return do()
            except ServerBusyError:
                if self.for_a_better_place:
                    raise
                self.make_room(refused=refused, lid=lid, tokens=tokens)
        return do()

    def answer_stands(self, times: int, waits: bool) -> bool:
        """As `StudioKernel.answer_stands`: the server has set a running answer aside because it found no page to go on."""
        lines = len(self._untold)
        try:
            if self.make_room(still=times) and len(self._untold) == lines:
                self.tell(full_card.let_go_text())
        except full_card.CardFullError:
            if waits and times == 2:
                self.tell(full_card.WAITS)
            elif not waits and times >= 2:
                loaded = set(self._rt._mounted)
                raise BrokeOff(full_card.ended_text(len(loaded & self._rt._pinned), len(loaded & self._stay))) from None
        return len(self._untold) > lines

    def make_room(self, *, refused: int = 0, lid: str = "", tokens: int = 0, still: int = 0, again: int = 0) -> bool:
        """Put the longest unused files aside until the question fits. `refused`: so often the server has just said no; then
        something has to leave, whatever the numbers say. Called while it handles that error, which goes on if nothing is loaded.
        `still`: so often in a row a running answer stood still; it has its files, so only the rest of its text needs room.
        `again`: so many rounds of files have just left, as in `StudioKernel.make_room`.
        Whether anything left the card."""
        rt = self._rt
        if not callable(getattr(rt.adapter, "park_bricks", None)):
            if refused:
                raise
            return False
        refused = still - 1 if still else refused
        loaded = [{"id": i, "tokens": rt._handle_tokens.get(h, 0), "helios_brick_id": h} for i in rt._mounted if (h := rt._handles.get(i))]
        files = [b for b in loaded if b["id"] != lid] + ([{"tokens": tokens}] if lid else [])

        def needs(room: full_card.Room, others: bool = True) -> tuple[int, int]:
            """Pages that have to be there, and those that are wanted. `others`: the files are not those of the last question."""
            must = room.for_bricks(files) if room.known and not still else 0
            must += room.shared * others
            want = must + room.for_answer(self.answer) if room.known else 0
            if room.guessed and not still:
                must = room.to_begin(must, OWN_TOKENS)
                want = must if again and room.others else want
            return must, want

        way = rt.compose_mode_for([""] * (len(files) + 1))  # the opening text is one piece more
        room = full_card.settled(rt.adapter.metrics, lambda room: room.short(needs(room)[1]), way) if again or refused else full_card.Room(rt.adapter.metrics(), way)
        if not room.known and not refused:
            return False
        must, want = needs(room, others := bool(refused or still or again or lid) or self.joined != frozenset(b["helios_brick_id"] for b in loaded))
        if not others and room.short(want) > 0:
            must, want = needs(room)  # some will leave
        if room.short(want) <= 0 and not refused:
            return False
        if (dropped := self._drop_old_versions()) and room.known:
            room = room.again(rt.adapter.metrics())
            if room.known and room.short(want) <= 0:
                return True
        before, room = room, rt.neighbours.take(rt.adapter, want, room, at_least=int(refused > 0), mine=rt.on_server())
        if room is not before and (room.short(want) <= 0 or not room.known):
            return True
        dropped = dropped or room is not before
        used = rt.compactor.last_used
        newest = max(rt._mounted, key=used, default=None)
        never = {newest, lid} | rt._pinned | self._needed | self._stay
        may_go = sorted((b for b in loaded if b["id"] not in never), key=lambda b: used(b["id"]))
        lines = {b["id"]: {i for i, _ in made.front} for b in loaded if (made := rt._compiled.get(b["helios_brick_id"]))}
        gain = room.freed_by(may_go, lines) if room.known else 0
        goal = want if still or room.short(want, gain) <= 0 else must  # the answer's room only if it can be had
        leave: list[str] = []
        freed = 0
        for b in may_go:
            if room.short(goal, freed) <= 0 and (again and not leave or len(leave) >= 2 ** (max(refused, again) - 1) * bool(refused or again)):
                break
            leave.append(b["id"])
            freed = room.freed_by([b for b in may_go if b["id"] in leave], lines) if room.known else 0
        if leave:
            self._put_aside(leave, full_card.GOES_ON if still else "")
            if room.guessed:
                self.make_room(lid=lid, tokens=tokens, still=min(still, 1), again=again + 1)
        elif again:
            pass  # enough has left, or nothing more may
        elif still and not dropped:
            raise full_card.CardFullError("")
        elif refused and not still and not dropped:  # else it is worth another try
            if not loaded:
                raise  # it is not our files that fill the card
            on_card = {b["id"] for b in loaded}
            text = full_card.full_text(
                room, room.for_bricks(files) if room.known else 0, len(on_card | {lid} - {""}), len(on_card & rt._pinned), len(on_card & self._stay), KV_BYTES_PER_PAGE,
            )
            raise full_card.CardFullError(f"{text.replace('Undo', '/back')} /bus shows what is loaded, /yoink FILE takes a file out.")
        return bool(leave) or dropped

    def _drop_old_versions(self) -> bool:
        """Bricks of files that have a newer one and that no saved branch needs."""
        rt = self._rt
        keep = {*rt._handles.values(), *rt._ram_handles, *rt.session_tree.referenced_handles()}
        old = [h for h in rt._handle_to_logical if h not in keep]
        for h in old:
            rt._evict_exact_handle_safe(h)
            rt._vram_handles.discard(h)
            rt._handle_to_logical.pop(h, None)
            rt._handle_tokens.pop(h, None)
        return bool(old)

    def _put_aside(self, lids: list[str], more: str = "") -> None:
        """To the computer's memory with their states, or off the card as text where memory has no room."""
        rt = self._rt
        handles = [rt._handles[lid] for lid in lids]
        parts = [handles[at : at + BATCH] for at in range(0, len(handles), BATCH)]
        there: dict[str, Any] = {}
        while parts:
            part = parts.pop(0)
            res = rt.adapter.park_bricks(part, strip=False)
            there = res["there"] or there
            if res.get("one_by_one"):  # no room for all of these: perhaps for some
                parts = moves.still_to_try(part, parts, there)
        whole = {h for h in handles if (r := there.get(h)) and r.get("tier") == "ram" and not r.get("state_stripped")}
        for lid, h in zip(lids, handles):
            if h not in whole:
                rt._evict_exact_handle_safe(h, for_room=True)
                rt._stripped_handles.add(h)  # compiled again before its next use
            rt._mounted.remove(lid)
            rt._vram_handles.discard(h)
            rt._ram_handles.add(h)
            rt._ram_warm.add(lid)
            rt.extensions.emit("on_brick_evict", {"path": lid, "mode": "card_full"})
        rt._last_join_table = ""
        self._aside.update(lids)
        self._moves.append(list(lids))
        self._untold.append(full_card.moved_text(len(whole), len(lids) - len(whole)) + more + " /back brings them back.")
