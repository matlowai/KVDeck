"""Notes about a file that was forgotten, in Studio or with `/forget` in `kvdeck chat`: no conversation of either program tells them again.

The model and KVDeck write notes while files are loaded. When a file is forgotten, a note goes if it names the file, or by its words: those
count that, of all files that were in front when it was written, stand only in that one. One is enough if no other file of the project has it,
else it takes two. (With one ordinary word half of the notes about other files went too: 35 of 68, with this rule 8, and all 16 of 16 about
the file; one trial with a real model, December 26.) What the person wrote stays, and so does every other note; Forget says how many of those
were written while the file was in front.

A kept conversation is not written anew, since the other program may have it open. `forgotten.jsonl`, which both programs read (`talk_place`),
gets a line with a hash of each note that goes, never its words. A board leaves such notes out whenever it is read or told, also in a
program that was open all the time. A note that was written after the forgetting has a later time and is not touched.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Optional

from kvlink.shown_name import shown_name

if TYPE_CHECKING:
    from kvlink.talk_place import TalkPlace

MOST_BYTES = 64 << 20  # a longer file is not read from the disk only to compare words
_RUN = re.compile(r"\w+")
_PART = re.compile(r"[^\W\d_]+|\d+")
_CAMEL = re.compile(r"(?<=[^\W\d_A-Z])(?=[A-Z])")
_NO_SPACES = re.compile("[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]{2,}")  # Thai, Japanese, Chinese: no gaps between words


class Note(NamedTuple):
    text: str
    about: str = ""  # the file or place that the note gives as its source
    at: float = 0.0  # when it was written, or the latest time that it can have been
    own: Optional[bool] = None  # the person wrote it. None: an older version of KVDeck did not write down who did
    behind: frozenset[str] = frozenset()  # the files that were in front, or behind the notes that were


class Found(NamedTuple):
    """A note in a kept conversation."""

    note: Note
    where: str  # for the person: which conversation
    listed: bool = True  # it stands on a board. Else it is a copy of one, in the list of events or of summaries


# --- the notes of a board ---


def notes_of(snap: Mapping[str, Any]) -> Iterator[tuple[Note, bool]]:
    """All notes of a kept board, and whether it stands on it or is only quoted in its events."""
    behind, written, last = snap.get("behind") or {}, snap.get("written") or {}, float(snap.get("updated_at") or 0.0)
    rows = [(it, True) for items in (snap.get("sections") or {}).values() if isinstance(items, list) for it in items]
    for it, listed in (*rows, *((ev, False) for ev in snap.get("recent_events") or ())):
        if isinstance(it, Mapping) and it.get("text"):
            yield note_of(it, behind, written, last), listed


def note_of(item: Mapping[str, Any], behind: Mapping[str, Any], written: Mapping[str, Any], last: float) -> Note:
    at, own = written.get(item.get("id")) or (last, None)
    return Note(str(item["text"]), str(item.get("source_file") or ""), float(at), own, frozenset(behind.get(item.get("id")) or ()))


def of_capsule(cap: Mapping[str, Any]) -> Note:
    """A summary of `kvdeck chat`, which it keeps beside the board too."""
    return Note("\n".join(map(str, (cap.get("summary") or "", *(cap.get("keep_facts") or ())))), "", float(cap.get("ts") or 0.0), cap.get("own"), frozenset(cap.get("behind") or ()))


def boards_in(obj: Any) -> Iterator[Mapping[str, Any]]:
    """Every board in what a program has kept, however deep, also in texts that are JSON themselves."""
    if isinstance(obj, str):
        if '"sections"' in obj and obj[:1] in "{[":
            with contextlib.suppress(ValueError):
                yield from boards_in(json.loads(obj))
    elif isinstance(obj, Mapping):
        if isinstance(obj.get("sections"), Mapping) and "revision" in obj:
            yield obj
        else:
            for value in obj.values():
                yield from boards_in(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from boards_in(value)


# --- which notes go ---


def words(text: str) -> set[str]:
    """What a text could give away: words with their parts (`launch_code`, `launchCode`), numbers from two digits on, and for scripts without
    gaps every two signs that follow each other. Without the words that every text has."""
    from kvlink.studio.mem_search import SMALL_WORDS  # late: it loads a lot

    out: set[str] = set()
    for run in _RUN.findall(text):
        parts = [run, *_PART.findall(run), *(p for bit in _PART.findall(run) for p in _CAMEL.split(bit))]
        out.update(p.casefold() for p in parts if len(p) > 2 or len(p) == 2 and any(c.isdigit() for c in p))
    for run in _NO_SPACES.findall(text):
        out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out - SMALL_WORDS


class Forgetting:
    """Which notes go with a file that is being forgotten now.

    `names`: the file, also under its older names. `texts`: all its texts that are at hand. `text_of`: the text of another file, if there is one.
    `elsewhere`: which of these words another file of the project has."""

    def __init__(self, names: Iterable[str], texts: Iterable[str], text_of: Callable[[str], Optional[str]], at: Optional[float] = None,
                 elsewhere: Callable[[set[str]], set[str]] = lambda wanted: set()) -> None:
        self.names, self.at = frozenset(names), at or time.time()
        texts = [t for t in texts if t]
        self.compared = bool(texts)
        self._mine: set[str] = set().union(*map(words, texts))
        self._text_of = text_of
        self._others: dict[str, set[str]] = {}
        self._elsewhere, self._ordinary = elsewhere, {}  # type: Callable[[set[str]], set[str]], dict[str, bool]

    def rests(self, note: Note) -> bool:
        """It was written while the file, or a note about it, was in front. (A note of the person rests on nothing.)"""
        return not note.own and not self.names.isdisjoint(note.behind)

    def goes(self, note: Note) -> bool:
        if note.own or note.own is None and not note.behind:  # theirs, or perhaps theirs
            return False
        if names_one(note, self.names):
            return True
        only = self._only(note)
        if len(only) == 1:
            self.look_up(only)
        return len(only) > 1 or any(not self._ordinary[w] for w in only)

    def look_up(self, single: set[str]) -> None:
        if new := single - self._ordinary.keys():
            found = self._elsewhere(new)
            self._ordinary.update({w: w in found for w in new})

    def look_up_for(self, notes: Iterable[Note]) -> None:
        """Reads the files of the project once for all these notes, and not once for each."""
        single: set[str] = set()
        for note in notes:
            if not note.own and len(only := self._only(note)) == 1:
                single |= only
        self.look_up(single)

    def _only(self, note: Note) -> set[str]:
        only = words(note.text) & self._mine if self.rests(note) else set()
        for f in note.behind - self.names if only else ():
            if f not in self._others:
                self._others[f] = words(self._text_of(f) or "")
            only -= self._others[f]
        return only


def in_other_files(wanted: set[str], root: Path, files: Iterable[str], counts: Callable[[str], bool]) -> set[str]:
    """Which of these words stand in these files. `counts`: False for a file that a model may not read, whose words are not ordinary for that."""
    left = set(wanted)
    for name in files:
        if not left:
            break
        if name.startswith(".kv"):  # kept conversations of KVDeck itself have the notes
            continue
        text = text_on_disk(root / name)
        low = text.casefold()
        if any(w in low for w in left) and (hit := left & words(text)) and counts(name):
            left -= hit
    return wanted - left


def names_one(note: Note, files: Iterable[str]) -> list[str]:
    from kvlink.studio.full_card import named_in

    return named_in(f"{note.text}\n{note.about}", list(files))


def digest(salt: str, text: str) -> str:
    return hashlib.sha256(f"{salt}\n{text}".encode("utf-8", errors="replace")).hexdigest()[:20]


def row_of(names: Iterable[str], texts: Iterable[str], at: float) -> Optional[dict[str, Any]]:
    """The line for `forgotten.jsonl`. It has no "name": an older version passes over it."""
    salt = secrets.token_hex(8)
    return {"notes": sorted({digest(salt, t) for t in texts}), "salt": salt, "of": sorted(names), "at": at} if (texts := list(texts)) else None


class ForgottenNotes:
    """What both programs have written down, asked for each note that a model would read."""

    def __init__(self, place: Callable[[], "TalkPlace"]) -> None:
        self._place = place
        self._seen: Any = None
        self.names: dict[str, float] = {}  # file -> when it was forgotten last
        self._rows: list[tuple[float, str, frozenset[str]]] = []
        self._known: dict[Note, bool] = {}

    def look(self) -> None:
        with contextlib.suppress(Exception):  # a folder that cannot be read: nothing is known then
            place = self._place()
            if (seen := place.forgotten_stamp()) != self._seen:
                rows = place.forgotten_rows()
                self.names = place.forgotten(rows)
                self._rows = [(float(r["at"]), str(r["salt"]), frozenset(r["notes"])) for r in rows if isinstance(r.get("notes"), list) and r.get("salt")]
                self._seen, self._known = seen, {}

    def __call__(self, note: Note) -> bool:
        self.look()
        if not self.names and not self._rows:
            return False
        if (known := self._known.get(note)) is None:
            known = self._known[note] = self._gone(note)
        return known

    def _gone(self, note: Note) -> bool:
        if note.own:
            return False
        if any(note.at <= at and digest(salt, note.text) in notes for at, salt, notes in self._rows):
            return True
        return (note.own is not None or bool(note.behind)) and any(note.at <= self.names[f] for f in names_one(note, self.names))


# --- the kept conversations of both programs ---


def name_of_talk(title: str, first: str) -> str:
    """As the page calls a conversation (`talkName` in layout_modes.js): one without a name of its own by its first question."""
    title, first = title.strip(), " ".join(first.split())
    if title not in ("", "New Chat", "Main Workbench"):
        return title
    return (f"{first[:47].rstrip()}…" if len(first) > 48 else first) or "New chat"


class KeptNotes:
    """The notes in all kept conversations of a project. They are only read."""

    def __init__(self, place: "TalkPlace", state: Optional[Path], project: str) -> None:
        self.place, self.state, self.project = place, state, project
        self.not_read: list[str] = []  # for the person

    def __iter__(self) -> Iterator[Found]:
        yield from self._of_the_chat()
        yield from self._of_studio()

    def _of_the_chat(self) -> Iterator[Found]:
        for path in self.place.talk_files():
            try:
                f = open(path, "rb")
            except FileNotFoundError:
                continue
            except OSError as exc:
                self.not_read.append(f"{path} ({exc.strerror})")
                continue
            with f:
                for line in f:
                    if b'"w0_' not in line:
                        continue
                    with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError):  # a line that broke off
                        node = json.loads(line)
                        kept, where = node["kv_manifest"], f"kvdeck chat, /switch {node['node_id']}" + ("" if path.name == "session.jsonl" else f" of {path}")
                        for note, listed in notes_of({"updated_at": node.get("timestamp"), **(kept.get("w0_snapshot") or {})}):
                            yield Found(note, where, listed)
                        for cap in kept.get("w0_capsules") or ():
                            if "summary" in cap:  # else it is one of the board, with an id of its own
                                yield Found(of_capsule(cap), where, False)

    def _of_studio(self) -> Iterator[Found]:
        first = "coalesce((SELECT user_text FROM turn_frames q WHERE q.thread_id = {} ORDER BY q.turn_index LIMIT 1), '')"
        for name, asks in (
            (f"timemachine_{self.project}.db", (
                f"SELECT title, {first.format('threads.id')}, w0_snapshot_json, '' FROM threads",
                f"SELECT coalesce(t.title, ''), {first.format('f.thread_id')}, json_extract(f.world_inputs_json, '$.w0_before'), json_extract(f.world_inputs_json, '$.w0_after') "
                "FROM turn_frames f LEFT JOIN threads t ON t.id = f.thread_id")),
            (f"undo_{self.project}.db", ("SELECT NULL, '', said, '' FROM steps WHERE instr(said, 'w0_snapshot')",)),
        ):
            path = self.state / name if self.state else None
            if path is None or not path.is_file():
                continue
            try:
                db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
                with contextlib.closing(db):
                    for ask in asks:
                        for title, question, *kept in db.execute(ask):
                            where = "Studio, a step of Undo" if title is None else f"Studio: {name_of_talk(title, question)}"
                            for board in boards_in(kept):
                                for note, listed in notes_of(board):
                                    yield Found(note, where, listed)
            except (sqlite3.Error, OSError) as exc:
                self.not_read.append(f"{path} ({exc})")


class Gone(NamedTuple):
    """What became of the notes when a file was forgotten."""

    texts: list[str]  # all that go, with the copies in events and summaries
    count: int  # notes that go
    stay: dict[str, str]  # note that was written while the file was in front -> a conversation that has it
    own: int  # notes that name the file and stay, because the person wrote them or may have
    compared: bool
    not_read: list[str]
    by_words: bool  # some of them do not name the file

    def lines(self, name: str, see: str) -> list[str]:
        """For the person. `see`: how to look at those that stay."""
        shown, one, out = shown_name(name), self.count == 1, []
        if self.count:
            out.append(f"{self.count} {'note' if one else 'notes'} of the model or KVDeck {'goes' if one else 'go'} with it: no model gets {'it' if one else 'them'} any more, in Studio or in kvdeck chat, in this or a kept conversation.{' They were found by the name of the file or by its words, so a note about something else can be among them.' if self.by_words else ''}")
        if not self.compared:
            out.append(f"The text of {shown} is not at hand, so the notes could not be compared with it: only those that name the file go.")
        if n := len(self.stay):
            out.append(f"{n} other {'note was' if n == 1 else 'notes were'} written while it, or a note about it, was in front of the model, and {'stays' if n == 1 else 'stay'}. {see}")
        if self.own:
            out.append(f"{self.own} {'note that names' if self.own == 1 else 'notes that name'} it {'stays, because it is' if self.own == 1 else 'stay, because they are'} yours or may be.")
        if self.not_read:
            out.append(f"The notes in {', '.join(self.not_read)} could not be read. Those that name the file are left out there too, the others not.")
        return out


def sort_out(how: Forgetting, live: Iterable[Found], kept: KeptNotes) -> Gone:
    """`live`: the notes of the open conversation, which may not be kept yet."""
    going: dict[str, None] = {}
    count: set[str] = set()
    stay: dict[str, str] = {}
    own: set[str] = set()
    by_words = False
    found: dict[tuple[Note, bool], str] = {}  # the same note is in every later answer of its conversation
    for note, where, listed in (*live, *kept):
        found.setdefault((note._replace(at=0.0), listed), where)
    how.look_up_for(note for note, _ in found)
    known: dict[Note, bool] = {}
    for (note, listed), where in found.items():
        if note not in known:
            known[note] = how.goes(note)
            by_words |= known[note] and not names_one(note, how.names)
        if known[note]:
            going[note.text] = None
            if listed:
                count.add(note.text)
        elif listed and how.rests(note):
            stay.setdefault(note.text, where)
        elif listed and names_one(note, how.names):
            own.add(note.text)
    return Gone(list(going), len(count), {t: w for t, w in stay.items() if t not in count}, len(own - count), how.compared, kept.not_read, by_words)


def text_on_disk(path: Path) -> str:
    """Nothing if it is not there, cannot be read or is no text."""
    with contextlib.suppress(OSError):
        if path.is_file() and path.stat().st_size <= MOST_BYTES and b"\0" not in (raw := path.read_bytes()):
            return raw.decode("utf-8", errors="replace")
    return ""
