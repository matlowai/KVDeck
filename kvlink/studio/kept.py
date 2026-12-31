"""Files that left the deck stay on the model server as long as nobody needs the room.

Taking a file out, opening another conversation, undoing a step: the brick stays, joined to nothing, and is there at once when
the file comes back. How many stay is no number of ours, the server's free pages say it. Whoever needs room gets theirs first,
the one unused for longest first, before anything that is loaded: a question, an answer, a file that is read, and others at the
same server. What a file held before it was changed, hidden or deleted is let go as soon as that is seen.

The same text behind the same texts has the same name on the server, whichever KVDeck stored it. So what one lets go of stays there
while another KVDeck of this person has it loaded (`others_need`), and the last one takes it away.

Others are thought of in two ways. Room for a long answer and for one copy of all text that is loaded there, by whomever, always
stays free; that is what a question of theirs asks for. And KVDecks of one person on one computer tell each other in a folder what
nobody uses (`Neighbours`), so that one takes that before it puts away a file of its own person. The same folder says what a killed
KVDeck has left on the server.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Iterable, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import brick_fronts as bf, cuts, full_card
from kvlink.studio.card_pages import Pages, most
from kvlink.studio.on_save import NoRoom
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, HeliosAdapter, _sanitize_brick_body_text, make_delimited_brick_prefix

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

# A timer, because the server tells nobody when others need room. A request that finds the card full is sent again for nearly
# eight seconds (`adapters.BUSY_PAUSES`), so with a look every two seconds it gets through. Runs only while something is kept.
LOOK_S = 2.0


_HEAD = re.compile(r"^### (?:FILE|BRICK): .*$", re.M)  # written by KVDeck before every file


class Made:
    """What a brick on the server was made of."""

    __slots__ = ("brick", "front", "body", "opening", "pieces", "seen", "good", "same")

    def __init__(self, brick: Mapping[str, Any], rec: Mapping[str, Any], opening: str = "") -> None:
        self.opening = opening  # hash of the message in front of all files: the chat's or the coding agent's. "": another one, which nobody asks for again
        self.brick, self.front, self.body, self.pieces = dict(brick), str(rec["front"]), str(rec["body"]), [*bf.all_read(rec)]
        self.seen: Any = None  # the rules and files at the last look, and what was found
        self.good, self.same = True, None


class Kept:
    """The books are `kernel._parked` (brick -> handle) and `kernel._spares` (handles of second versions)."""

    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self.made: dict[str, Made] = {}  # for every joined and every kept handle
        self._since: dict[str, float] = {}  # handle -> when it was joined last
        self._deck: dict[str, str] = {}  # brick -> handle, as joined last
        self._looked: dict[tuple[str, str], Any] = {}  # piece of a front -> what the last look at its file found
        self._missed: Optional[int] = None  # the server's count at the last look, see `adapters.NO_PLACE`
        self._thread: Optional[threading.Thread] = None
        self._end = threading.Event()
        self.neighbours = Neighbours(kernel.state_dir / "on_server" if kernel.auto_persist else None, "Studio", kernel.workspace_root)
        self.meet(kernel.adapter)

    def meet(self, adapter: Any) -> None:
        """This adapter asks before it takes something off its server, and has room made when an answer stands still there."""
        if not isinstance(adapter, HeliosAdapter) or adapter.others_need is not None:  # it serves another kernel too, which was first
            return
        me = weakref.ref(self)

        def others_need(handles: Collection[str]) -> set[str]:
            kept = me()
            return kept.others_need(adapter, handles) if kept else set()

        adapter.others_need = others_need

        def when_it_stands(times: int, waits: bool) -> bool:
            kept = me()
            return kept._k.answer_stands(times, waits) if kept else False

        adapter.when_it_stands = when_it_stands

    def others_need(self, adapter: HeliosAdapter, handles: Collection[str]) -> set[str]:
        """Those that another KVDeck of this person has loaded. Not a text that was forgotten, hidden, cut or changed here: that one
        goes, whoever has it, and the other KVDeck reads the file again if it may."""
        used = self.neighbours.loaded(adapter.base_url).intersection(handles)
        if not used:
            return used
        k, stay = self._k, set()
        try:
            opening = self._deck.get(bf.MAP_ID)  # names loaded files, and is made anew when one of them has to go
            if opening in used and all(self.may_stay(h for i, h in self._deck.items() if i != bf.MAP_ID).values()):
                stay.add(opening)
            for h, good in self.may_stay(used).items():
                m = self.made[h]
                rec = k._fronts.recs.get(str(m.brick["id"])) if good else None
                if rec is not None and (rec["front"], rec["body"]) == (m.front, m.body) or good and m.brick["id"] == bf.MAP_ID and m.body == k._map_body:
                    stay.add(h)
        except Exception:  # the rules cannot be read just now
            return set()
        return stay

    # -- which

    def on(self) -> bool:
        return self._k.config_store.get("keep_taken_out") != "off"

    def few(self) -> bool:
        """Only the last ones of this conversation, `bf.KEEP_TAKEN_OUT` and `bf.KEEP_SPARES`, however much room there is."""
        return self._k.config_store.get("keep_taken_out") == "few"

    def handles(self) -> list[str]:
        """The one unused for longest first, before all others the copies for the chat or the agent, whichever has not asked last. The list of names in
        slot 0 goes last: all others stand behind it."""
        k = self._k
        with k._lock:
            leaving, now = self.leaving(), k.front_hash()
            top, joined = k._parked.get(bf.MAP_ID), set(k._active_helios_ids.values()) - leaving.keys()
            coming = {str(b["id"]) for b in k.active_bricks}  # on its way back into the deck
            of = {**{h: i for i, h in k._parked.items()}, **{h: v[0] for h, v in k._spares.items()}, **leaving}
            return sorted((h for h in of if h not in joined), key=lambda h: (h == top, self.opening(h) in ("", now), of[h] == bf.MAP_ID, of[h] in coming, self._since.get(h, 0.0)))

    def follow(self, joined: Iterable[Mapping[str, Any]], resident: Optional[Collection[str]]) -> None:
        """The deck is joined. What was joined before and is not now stays on the server, however it left the deck."""
        k, now, on, few = self._k, time.monotonic(), self.on(), self.few()
        with k._lock:
            here = {str(m["id"]): str(m["helios_brick_id"]) for m in joined}
            away = getattr(k.adapter, "_away", ())
            for i, h in self._deck.items():
                m = self.made.get(h)
                if h in here.values() or h in k._spares or m is None or bf.is_private(m.brick) or not on or few:
                    continue
                self._since[h] = now
                if k._parked.get(i) == h or resident is not None and h not in resident or h in away:
                    continue
                if other := here.get(i) or k._parked.get(i):
                    if self.second(other, m.front, m.opening):
                        k._spares[h] = (i, m.front, m.body)
                elif i != bf.MAP_ID:  # `kernel._park_map` does that
                    k._parked[i] = h
            self._deck = here

    def second(self, handle: Optional[str], front: str, opening: str = "") -> bool:
        """Whether a version with this front is another one than that brick, which is loaded or kept. One for the chat and one for the agent are two."""
        return handle is None or (m := self.made.get(handle)) is None or m.front != front or bool(opening) and m.opening != opening

    def opening(self, handle: str) -> str:
        return m.opening if (m := self.made.get(handle)) else ""

    def leaving(self) -> dict[str, str]:
        """Loaded copies of the chat while the files are stored for the agent, or the other way round. Where both do not fit they make room, one after the other."""
        k = self._k
        now = getattr(k._doing, "storing_for", "")
        return {h: i for i, h in k._active_helios_ids.items() if now and self.opening(h) not in ("", now)}

    def note(self, handle: str, brick: Mapping[str, Any], rec: Mapping[str, Any], opening: str = "") -> None:
        if handle not in self.made:
            self.made[handle] = Made(brick, rec, opening)

    def tidy(self) -> None:
        k = self._k
        with k._lock:
            if k._closed:  # the last look at what others need asks what each was made of
                return
            alive = {*k._active_helios_ids.values(), *k._parked.values(), *k._spares, *getattr(k.adapter, "_left_there", ())}
            self.made = {h: m for h, m in self.made.items() if h in alive}
            self._since = {h: t for h, t in self._since.items() if h in alive}

    def left(self, handle: str) -> None:
        self._since[handle] = time.monotonic()

    # -- may it stay

    def remembered(self, brick_id: str, front: str) -> bool:
        """Whether this version would be found again: by the deck, as a second version, or by another conversation."""
        store = self._k._fronts
        rows = (store.recs.get(brick_id), *store.older.get(brick_id, ()), *(t.get(brick_id) for t in list(store.threads.values())))
        return any(r is not None and r["front"] == front for r in rows)

    def may_stay(self, handles: Iterable[str]) -> dict[str, bool]:
        """Whether models may see the files and all that was read before them, the files are on disk as they were read, and no
        line is gone that stood before them."""
        k = self._k
        rules = (*(k.guardrails._stamp(p) for p in (k.guardrails.floor_path, k.guardrails.policy_path)), k._cuts.look(), k.active_lens_id, k.bus_revision)
        view, out = k.resolve_view(None, actor="agent"), {}
        stamps: dict[str, Any] = {}
        fits: dict[int, bool] = {}  # pieces are shared: nearly every file stands before all later ones
        looked: dict[tuple[str, str], Any] = {}

        def stamp(names: Iterable[str]) -> tuple[Any, ...]:
            for name in names:
                if name not in stamps:
                    try:
                        st = os.stat(k.workspace_root / name)
                        stamps[name] = st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino
                    except OSError:
                        stamps[name] = None
            return tuple(stamps[n] for n in names)

        def fit(p: Mapping[str, Any]) -> bool:
            if (found := fits.get(id(p))) is None:
                names, key = _names(p), (str(p["id"]), str(p["sha"]))
                now, was = (rules, stamp(names)), looked.get(key) or self._looked.get(key)
                if was is None or was[0] != now:
                    text = k._fronts.text(key[1])
                    lines = was[2] if was and was[0][1] == now[1] and was[0][0][2] == rules[2] else text is not None and self._lines_there(text, names)
                    was = now, lines and k._piece_visible(p, str(text), view), lines
                looked[key] = was
                found = fits[id(p)] = was[1]
            return found

        # Not with what the question that joins just now has found at its beginning (`kernel._looking`): that would be kept here under the rules of this moment
        with k._looking(None), k.guardrails.one_look():
            for h in handles:
                m = self.made.get(h)
                if m is None:
                    continue
                mine = _names(m.brick)
                files = stamp(mine)
                if m.seen != (rules, files):
                    good = all(k.is_path_visible_in_view(f, view, content=str(m.brick.get("content") or "")) for f in mine)
                    if good and mine and (m.same is None or m.seen is None or m.seen[1] != files or m.seen[0][2] != rules[2]):
                        try:
                            same = k._made_anew(m.brick)["content"] == m.brick.get("content")
                        except Exception:  # not there, or a cut that does not fit
                            same = False
                        # some excerpts cannot be made again from the file: they stay until it changes
                        good = same or m.same is None and m.brick["id"] in k.vault_bricks and None not in files
                        m.same = same
                    m.seen, m.good = (rules, files), good
                out[h] = m.good and all(map(fit, m.pieces))
        self._looked = looked
        return out

    def _lines_there(self, text: str, names: Sequence[str]) -> bool:
        """Whether these files still have every line of a text that was made of them. One that is not on disk has lost none."""
        k, now = self._k, []
        for name in names:
            try:
                now.append(k.as_model_reads(name, k._whole_text(name)))
            except OSError:
                return True
            except Exception:  # a cut that does not fit
                return False
        return not names or bf.all_lines(_HEAD.sub("", text)) <= bf.all_lines(_sanitize_brick_body_text("\n".join(now)))

    # -- room

    def give(self, want: int, room: full_card.Room, at_least: int = 0) -> full_card.Room:
        """Let go until so many pages are free, but not more than that takes. Returns the server's numbers of afterwards."""
        k = self._k
        while order := self.handles():
            short, states, gain = room.short(want) if room.known else 0, self._states_short(room), Pages()
            if short <= 0 and states <= 0 and at_least <= 0:
                break
            gone: list[str] = []
            for h in order:
                if short <= 0 and len(gone) >= max(states, at_least):
                    break
                gone.append(h)
                m = self.made.get(h)
                gain += room.given_back({"helios_brick_id": h}, full_card.pages_of(m.brick, room.page) if m and room.page else 0)
                short = room.short(want, gain) if room.known else 0
            self.drop(gone)
            at_least -= len(gone)
            room = room.again(k.adapter.metrics())
        return room

    def gives(self, room: full_card.Room) -> Pages:
        """Pages that come free if all of it leaves, for one who asks how much can still be loaded."""
        return sum((room.given_back({"helios_brick_id": h}, full_card.pages_of(m.brick, room.page) if (m := self.made.get(h)) else 0) for h in self.handles()), Pages())

    def _states_short(self, room: full_card.Room) -> int:
        """Every brick takes one of the server's places for states too, and a request needs some."""
        spare = room.slots // full_card.SPARE_SHARE
        if room.free_slots is None or room.free_slots >= spare:
            return 0  # the rest may be idle ones, which the server takes back by itself; the list tells
        rows = self._k.adapter.brick_rows() or {}
        return sum(r.get("tier", "vram") == "vram" and r.get("state_tier", "vram") == "vram" and not r.get("state_stripped") for r in rows.values()) - (room.slots - spare)

    def for_all(self, room: full_card.Room) -> int:
        """Pages that stay free for the next question of anybody: its answer, and a copy of the text that is loaded. Of the text
        of all, because two people may ask at the same moment."""
        k = self._k
        own = room.for_bricks([b for b in k._files_on_card() if b.get("helios_brick_id")])
        kept = sum(full_card.pages_of(m.brick, room.page) for h in self.handles() if (m := self.made.get(h)))
        spare = self.neighbours.tokens(getattr(k.adapter, "base_url", ""), but=self.handles())
        everybody = 0 if room.held is None else room.held - kept - sum(-(-n // room.page) for n in spare)
        return room.for_answer(getattr(k, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)) + most(own, everybody)

    def before_compile(self, brick_id: str) -> None:
        """A file is about to be read by the server. To be refused costs eight seconds, so room is made first."""
        k = self._k
        if k._closed:  # a join that still ran when KVDeck ended: nobody would take it off the server any more
            raise RuntimeError("KVDeck has ended")
        if not self.handles() and not getattr(k._doing, "takes_no_room", False):
            return
        ahead, said = getattr(k._doing, "takes_no_room", False), k.adapter.metrics()  # `ahead`: nobody has asked for it yet (`read_ahead`)
        if ahead:
            k.read_ahead.may_store(brick_id, said)
        room = k.card(said)
        if room.known:
            with k._lock:
                new = [{"tokens": b.get("tokens")} for b in k.active_bricks if b["id"] == brick_id]
            want = self.for_all(room) + room.for_bricks(new)
            if ahead and room.short(want) > 0:
                raise NoRoom
            self.give(want, room)

    def make_a_place(self) -> bool:
        """The server had no place for the state of a new brick. Half of what is kept leaves, or what neighbours keep. False: there
        is nothing; a file of the person does not leave for this, because the error can have another reason."""
        k = self._k
        if some := len(self.handles()):
            self.give(0, full_card.Room(k.adapter.metrics()), at_least=-(-some // 2))
            return True
        room = full_card.Room(k.adapter.metrics())
        return self.neighbours.take(k.adapter, 0, room, at_least=1) is not room

    def drop(self, handles: Collection[str]) -> None:
        """These leave the server, unless another KVDeck on the same project has them loaded."""
        k, gone = self._k, set(handles)
        if not gone:
            return
        used = self.neighbours.loaded(k.adapter.base_url) if isinstance(k.adapter, HeliosAdapter) else set()
        with k._lock:
            for i in [i for i, h in k._parked.items() if h in gone]:
                del k._parked[i]
            for i in [i for i, h in k._active_helios_ids.items() if h in gone]:  # `leaving`
                del k._active_helios_ids[i]
                k._active_brick_keys.pop(i, None)
                for b in k.active_bricks:
                    if b["id"] == i and b.pop("helios_brick_id", None):
                        b["residency"] = "TEXT_ONLY"  # until it is stored again, in a moment
            for h in gone:
                k._spares.pop(h, None)
                if h not in used:
                    self.made.pop(h, None)
                self._since.pop(h, None)
        if isinstance(k.adapter, HeliosAdapter):
            k.adapter.drop_now(k, gone, but=used)

    def clear(self) -> None:
        """Another server: what this one held is not there."""
        with self._k._lock:
            for books in (self._k._parked, self._k._spares, self.made, self._since, self._deck):
                books.clear()

    # -- the look

    def look(self) -> None:
        k = self._k
        if not isinstance(k.adapter, HeliosAdapter):
            return
        k.elsewhere.look(sync=False)  # forgotten in another KVDeck: what is kept of it goes too
        handles = self.handles()
        self.drop(handles if not self.on() else [h for h, good in self.may_stay(handles).items() if not good])
        if self.handles() and not k._syncs and k._room_lock.acquire(blocking=False):  # else somebody is making room just now
            try:
                room = k.card(k.adapter.metrics())
                if room.known:
                    want = self.for_all(room)
                    # Somebody at the server found no place for a state since the last look: half of it goes. With much more free
                    # than needed the count rises too, for states that a server only likes to have.
                    missed = self._missed is not None and room.no_place > self._missed and room.free < 2 * want
                    self._missed = room.no_place
                    self.give(want, room, at_least=-(-len(self.handles()) // 2) if missed else 0)
            finally:
                k._room_lock.release()
        self.tell()

    def tell(self) -> None:
        """For the other KVDecks here, and what is left if this one is killed."""
        k = self._k
        if not isinstance(k.adapter, HeliosAdapter):
            return
        kept = self.handles()
        with k.adapter._reader_lock:
            held = k.adapter._managed | k._in_memory
        rows = [[h, int(m.brick.get("tokens") or 0) if (m := self.made.get(h)) else 0] for h in kept]
        pieces = {id(p): p for h in (*held, *kept) if (m := self.made.get(h)) for p in m.pieces}  # shared: each front names all files before its own
        behind = [make_delimited_brick_prefix(str(p["id"]), ns=k.adapter.brick_ns) + str(p["sha"])[:12] for p in pieces.values()]
        self.neighbours.write(k.adapter.base_url, rows, sorted(held - set(kept)), behind)

    def wake(self) -> None:
        """After every join. Costs nothing while nothing is kept."""
        self.tell()
        with self._k._lock:
            if self._thread is None and not self._end.is_set() and self.handles():
                self._thread = threading.Thread(target=self._run, name="kvdeck-kept", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while not self._end.wait(LOOK_S):
            with contextlib.suppress(Exception):  # the server is away for a moment: with the next look
                self.look()
            with self._k._lock:
                if not self.handles():
                    self._thread = None
                    return

    def close(self) -> None:
        self._end.set()
        thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join(3.0)


def _names(brick: Mapping[str, Any]) -> list[str]:
    named = (brick.get("file") or brick.get("source_file"), *(brick.get("members") or ()))
    return [str(f) for f in named if f]


def still_elsewhere(found: Collection[tuple[str, str, bool, bool]], title: str, they_hear: bool = True) -> str:
    """For the person who has forgotten a file: which other KVDecks of theirs still have its text (`Neighbours.who_has`), and what helps. Or nothing.
    `they_hear`: the others of this project believe the list of forgotten files (`TalkPlace.theirs`)."""
    lines, found = [], [(kind, name, there, goes and they_hear) for kind, name, there, goes in found]
    if own := " and ".join(dict.fromkeys("the chat" if kind == "chat" else "the page or another window of it" for kind, _, _, goes in found if goes)):
        lines.append(f"This project is open in another KVDeck too ({own}). {title} leaves it by itself, at the latest with its next question or when it ends. Until then the text can stay on the model server.")
    for loaded in (True, False):
        some = [(kind, name) for kind, name, there, goes in found if there == loaded and not goes]
        if not some:
            continue
        who = " and ".join(dict.fromkeys(f"{kind}, project “{shown_name(name)}”" if name else "of an older version" for kind, name in some))
        chat, other = any(kind == "chat" for kind, _ in some), any(kind != "chat" for kind, _ in some)
        lines.append(
            f"Another KVDeck of yours ({who}) " + (
                f"has {title} loaded too. Its text stays on the model server, or is there again with that one's next question." if loaded else
                f"has taken {title} out, but other files there were stored behind it. Its text stays on the model server, or can be there again with that one's next question."
            ) + f"{' Forget it there too.' if other else ''}{f' In a chat that is /forget {title}; otherwise it goes when the chat ends.' if chat else ''}"
        )
    return " ".join(lines)


def text_part(handle: str) -> str:
    """The name of a brick up to the hash of its text, without what it was stored behind (`extract_brick` makes it)."""
    return handle.rsplit("_", 3)[0]


class Neighbours:
    """KVDecks of this person on this computer: what each has on which server, one note for each.

    A note belongs to a living KVDeck as long as its lock is held; the system lets go of it when the program ends, however it
    ends. In the notes are names of bricks and of the project, never texts. Without file locks (Windows) there are no notes.
    `behind` names what is not loaded there but stands in front of what is: the beginning of a brick's name, up to the hash of its text.
    """

    def __init__(self, folder: Optional[Path], kind: str = "", project: Optional[Path] = None) -> None:
        self._who = [kind, project.name, cuts.project_name(project, folder.parent if folder else None)] if project is not None else ["", "", ""]
        self._folder, self._name, self._lock, self._said = folder, f"{os.getpid()}_{secrets.token_hex(4)}", None, ""
        self._mutex, self._ended = threading.Lock(), False

    def _claim(self, path: Path) -> Optional[int]:
        fd = None
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            bf.fcntl.flock(fd, bf.fcntl.LOCK_EX | bf.fcntl.LOCK_NB)
            return fd
        except OSError:
            if fd is not None:
                os.close(fd)
            return None

    def write(self, server: str, kept: list[list[Any]], loaded: list[str], behind: Collection[str] = ()) -> None:
        here = {text_part(h) for h in (*loaded, *(h for h, _ in kept))}
        said = json.dumps({"server": server, "who": self._who, "lets_go": True, "kept": kept, "loaded": loaded, "behind": sorted(set(behind) - here)})
        with self._mutex:
            if self._ended or self._folder is None or bf.fcntl is None or said == self._said or not (self._lock or kept or loaded):
                return
            with contextlib.suppress(OSError):  # a full disk is no reason to refuse a question
                if self._lock is None:
                    self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                    self._lock = self._claim(self._folder / f"{self._name}.lock")
                if self._lock is not None:
                    bf.FrontStore._write(self._folder / f"{self._name}.json", said.encode("utf-8"))
                    self._said = said

    def _others(self, server: str) -> list[tuple[Path, dict[str, Any]]]:
        found = []
        if self._folder is None or bf.fcntl is None:
            return []
        try:
            paths = [p for p in self._folder.iterdir() if p.suffix == ".json" and p.stem != self._name]
        except OSError:
            return []
        for path in paths:
            try:
                said = json.loads(path.read_text(encoding="utf-8"))
                kept, loaded = [(str(h), int(n)) for h, n in said["kept"]], [str(h) for h in said["loaded"]]
                kind, name, project = map(str, said.get("who") or ["", "", ""])  # not in a note of an older KVDeck
                behind = [str(h) for h in said.get("behind") or []]  # nor this
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                continue
            if said.get("server") == server:
                found.append((path, {"kept": kept, "loaded": loaded, "behind": behind, "who": (kind, name, project), "lets_go": said.get("lets_go") is True}))
        return found

    def users(self, address: str) -> dict[str, bool]:
        """The living at this server, by what they are and their project, and whether they have files loaded there."""
        from kvlink.studio.servers import place

        out: dict[str, bool] = {}
        if self._folder is None or bf.fcntl is None or not self._folder.is_dir():
            return out
        servers = set()
        for path in self._folder.glob("*.json"):  # each writes the address as it was given to it
            with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                if place(at := str(json.loads(path.read_text(encoding="utf-8")).get("server"))) == place(address):
                    servers.add(at)
        for path, said in (x for at in servers for x in self._others(at)):
            if (fd := self._claim(path.with_suffix(".lock"))) is None:
                kind, name, _ = said["who"]
                who = f"{'the chat' if kind == 'chat' else kind or 'a KVDeck'} in project {name or '(not known)'}"
                out[who] = out.get(who, False) or any("_t0_" not in h for h in said["loaded"])
            else:
                os.close(fd)
        return out

    def loaded(self, server: str) -> set[str]:
        """What the living have loaded."""
        out: set[str] = set()
        for path, said in self._others(server):
            if (fd := self._claim(path.with_suffix(".lock"))) is None:
                out.update(said["loaded"])
            else:
                os.close(fd)
        return out

    def who_has(self, server: str, names: Collection[str], body: str = "", alike: Collection[str] = ()) -> list[tuple[str, str, bool, bool]]:
        """(kind, name of the project, whether it is loaded or kept there, whether that one lets go of it by itself, see `forget_elsewhere`) of the living that have a file on this server, or other files
        that were stored behind its text: any that has this very text of it (`body`, its hash in the names of bricks), and those on this
        project with whatever text. `names`: its names there, a chat has another one. `alike`: names that other files can have too, so
        they count only with this very text."""
        versions = re.compile(rf"(?:{'|'.join(map(re.escape, names))})([0-9a-f]{{12}})")
        these = {f"{name}{body}" for name in alike if body}
        found = []
        for path, said in self._others(server):
            kind, name, project = said["who"]
            this = lambda some: any(  # noqa: E731
                h in these or (m := versions.fullmatch(h)) and (m[1] == body or project and project == self._who[2]) for h in some)
            there = this(map(text_part, (*said["loaded"], *(h for h, _ in said["kept"]))))
            if there or this(said["behind"]):
                if (fd := self._claim(path.with_suffix(".lock"))) is None:
                    found.append((kind, name, there, said["lets_go"] and bool(project) and project == self._who[2]))
                else:
                    os.close(fd)
        return sorted(found)

    def tokens(self, server: str, but: Collection[str] = ()) -> list[int]:
        """The size of every brick that others keep and nobody has loaded. Two KVDecks on one project may keep the same one."""
        loaded = {h for _, said in self._others(server) for h in said["loaded"]}
        return list({h: n for _, said in self._others(server) for h, n in said["kept"] if h not in loaded and h not in but}.values())

    def after_the_dead(self, adapter: HeliosAdapter, all_of_it: bool = False, mine: Collection[str] = ()) -> bool:
        """What a killed KVDeck kept leaves the server, nobody will ask for it. What it had loaded its next start uses again, so
        that goes only when room is needed. `mine`: what the one who asks has there, which may have the same name (Studio's adapter
        knows its own). Whether anything went."""
        some = False
        living = self.loaded(adapter.base_url).union(mine)
        for path, said in self._others(adapter.base_url):
            lock = path.with_suffix(".lock")
            if (fd := self._claim(lock)) is None:
                continue
            try:
                there = adapter.brick_rows()
                if there is None:
                    continue
                gone = [h for h in (*(h for h, _ in said["kept"]), *(said["loaded"] if all_of_it else ())) if h in there and h not in living]
                if gone:
                    adapter.drop_now(None, gone)
                    some = True
                if all_of_it or not any(h in there and h not in living for h in said["loaded"]):
                    path.unlink(missing_ok=True)
                    lock.unlink(missing_ok=True)
                else:
                    bf.FrontStore._write(path, json.dumps({"server": adapter.base_url, "kept": [], "loaded": said["loaded"]}).encode("utf-8"))
            except OSError:
                pass
            finally:
                os.close(fd)
        return some

    def take(self, adapter: HeliosAdapter, want: int, room: full_card.Room, at_least: int = 0, mine: Collection[str] = ()) -> full_card.Room:
        """Room for our person: first what the dead have left, then what the living keep and nobody has loaded, the one unused for
        longest first. A living one sees with its next join that it is gone, and reads the file again when it comes back."""
        if (room.short(want) > 0 or at_least) and self.after_the_dead(adapter, all_of_it=True, mine=mine):
            room = room.again(adapter.metrics())
            at_least = 0
        tried: set[str] = set()  # the server's numbers say what was gained, not what a note promised
        while room.known and room.short(want) > 0 or at_least:
            loaded, there = self.loaded(adapter.base_url).union(mine), adapter.brick_rows() or {}
            kept = {h: n for _, said in self._others(adapter.base_url) for h, n in said["kept"] if h in there and h not in loaded and h not in tried}
            gone, short, gain = [], room.short(want) if room.known else 0, Pages()
            for h, n in kept.items():
                if short <= 0 and gone:
                    break
                gone.append(h)
                gain += room.with_state(-(-n // room.page) if room.page else 0)
                short = room.short(want, gain) if room.known else 0
            if not gone:
                break
            tried.update(gone)
            adapter.drop_now(None, gone)
            room, at_least = room.again(adapter.metrics()), 0
        return room

    def leaving(self, server: str, handles: Collection[str]) -> None:
        """Before ours are taken off: nobody uses them from now on. Said first, so that of two KVDecks that end in the same moment
        at least one takes away what both had."""
        self.write(server, [[h, 0] for h in sorted(handles)], [])

    def close(self, clean: bool) -> None:
        """`clean`: nothing of ours is on the server any more. Else our note stays, and the next KVDeck clears up. The notes of the others can still be
        read: a join that ran at that moment lets go of what it had a little later, and not of what they have loaded."""
        with self._mutex:
            if self._lock is not None:
                if clean:
                    with contextlib.suppress(OSError):
                        (self._folder / f"{self._name}.json").unlink(missing_ok=True)
                        (self._folder / f"{self._name}.lock").unlink(missing_ok=True)
                os.close(self._lock)
                self._lock = None
            self._ended = True
