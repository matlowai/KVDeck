"""Answers and notes that a model has written before the person cut something out of a file, and that repeat it.

What a tool has read of a file is left out as a whole after a cut (`kept_texts`): it is a copy. An answer is not: whoever cuts a page to make room
does not want to lose every answer about that file. So only the sentences go that repeat the passage (`cut_words`), and the others go along.

Whether a sentence goes is found out once, at the cut, for all answers and notes that the project has kept. For a cut is mostly followed by an edit
of that very place, and then nobody has the passage any more. What is kept of it is a keyed hash of each such sentence (`CutList.repeated`), and
never a word of the passage: with hashes of its words a list and its key would give back a passage that nobody has ever quoted. As long as KVDeck runs
it knows the passage, also for an answer that was being written at the cut.

Nothing that is kept is changed. When the cut is taken back, the answers go along whole again. The person can switch this off
(`leave_out_repeats` in `kvlink.switches`).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from kvlink.forgotten_notes import KeptNotes, Note, boards_in, notes_of, text_on_disk
from kvlink.shown_name import shown_name
from kvlink.studio import cut_words
from kvlink.studio.cut_words import NOTHING, Units
from kvlink.studio.link_tables import PROSE

if TYPE_CHECKING:
    from kvlink.studio.cuts import CutList
    from kvlink.talk_place import TalkPlace

SWITCH = "leave_out_repeats"
GONE = "[This answer is left out here: it repeats what the person has cut out of a file since.]"
Span = tuple[int, int]


class Left(NamedTuple):
    """What is left of a text. `text` None: hardly anything. `cuts`: those because of which."""

    text: Optional[str]
    sentences: int
    cuts: frozenset[str]


class State(NamedTuple):
    """One look at the cuts, for all texts of one request."""

    there: dict[str, list[str]]  # when a cut was made -> its files
    units: dict[str, Units]  # what of it could give its passage away, if that is at hand
    stored: dict[str, frozenset[str]]  # what is kept of sentences that repeat it
    every: frozenset[str]  # all of these


class CutAnswers:
    def __init__(
        self, cuts: "CutList", *, files: Callable[[], Iterable[str]], read: Callable[[str], str], whole: Callable[[str], str],
        may_read: Callable[[str], bool], kept: Callable[[], Iterable[tuple[str, str]]], on: Callable[[], bool] = lambda: True,
        rules: Callable[[], Any] = lambda: None,
        names: Callable[[Collection[str]], Mapping[str, Collection[str]]] = lambda files: {f: (f,) for f in files}, lock: Any = None,
    ) -> None:
        """`files`: all text files of the project; `read` gives one without what was cut out of it, `whole` with it. `may_read`: whether models may.
        `kept`: the answers and notes of the project, each with what the person has typed in that conversation. `rules`: another value when other files
        are hidden. `names`: for each file those under which its cuts can be kept, also one that it got later. `lock`: that of the program, if the
        others ask it for something: with two locks each could wait for the other."""
        self.cuts, self._files, self._read, self._whole, self._may_read, self._kept, self._on, self._rules, self._names = cuts, files, read, whole, may_read, kept, on, rules, names
        self._lock = lock or threading.RLock()
        self._units: dict[str, Units] = {}  # when a cut was made -> its passage, as long as this program knows it
        self._in_force: tuple[int, dict[str, list[str]]] = (-1, {})
        self._tried: dict[str, Any] = {}  # file -> its state when it had no passage to give
        self._known: dict[bytes, tuple[set[str], dict[str, list[Span]]]] = {}  # text (`_mark`) -> the cuts it was compared with, and what of it repeats which
        self._hashed: dict[bytes, list[tuple[Span, str]]] = {}
        self._ruled: Any = None  # the rules with which `_known` was found out
        self._ordinary: tuple[Any, Units] = (None, NOTHING)  # what stands in a text that models may read

    @staticmethod
    def _mark(text: str) -> bytes:
        """All answers of a project are compared after a cut. They are not kept in memory for that."""
        return hashlib.blake2b(text.encode("utf-8", errors="surrogatepass"), digest_size=16).digest()

    def off(self) -> bool:
        """Asked first and each time: nearly every project has no cut."""
        return self.cuts.empty() or not self._on()

    # --- what was cut out ---

    def _there(self) -> dict[str, list[str]]:
        """`CutList.in_force`, made once for each state of the list."""
        if self._in_force[0] != self.cuts.version:
            version = self.cuts.version
            self._in_force = version, self.cuts.in_force()
        return self._in_force[1]

    def _passages(self) -> tuple[dict[str, list[str]], dict[str, Units]]:
        """The cuts that count, and of those whose passage is at hand what could give it away."""
        there = self._there()
        if self._ruled != (rules := self._rules()):  # what stood in a file that is hidden now may stand only in a passage since
            self._ruled = rules
            self._known.clear()
        for name in {n for at, names in there.items() if at not in self._units for n in names}:
            state: Any = self.cuts.version
            with contextlib.suppress(OSError, ValueError, TypeError):
                st = self.cuts._files(name).stat()  # type: ignore[misc]
                state = (state, st.st_mtime_ns, st.st_size, st.st_ino)
            if self._tried.get(name) == state:
                continue
            self._tried[name] = state
            with contextlib.suppress(Exception):  # it is gone, or cannot be read
                self._take(name, self._whole(name))
        return there, {at: u for at, u in self._units.items() if at in there}

    def _take(self, name: str, whole: str) -> None:
        suffix = Path(name).suffix.lower()
        prose = suffix in PROSE or not suffix or name.startswith("note:")
        for at, passage in self.cuts.passages(name, whole, self._units).items():
            self._units[at] = cut_words.units(passage, prose)

    def noted(self, name: str, whole: str) -> None:
        """The person has just cut something out of this file, or this KVDeck hears of it. `whole`: its text with the passage."""
        with self._lock:
            self._take(name, whole)
            if not self.off():
                self._compare_all(*self._passages())

    def _compare_all(self, there: Mapping[str, Any], units: Mapping[str, Units]) -> None:
        """Compares cuts that the list says nothing about with everything that is kept. If something of that cannot be read, no cut and no question
        fails for it: the answers of this question are compared all the same, and the others at the next one."""
        stored = self.cuts.repeated()
        if new := {at: () for at in units if at not in stored}:
            with contextlib.suppress(Exception):
                self._look_at(units, list(self._kept()), new)

    def unknown(self) -> dict[str, list[str]]:
        """Cuts whose passage nobody has any more, and which were never compared: from an older KVDeck, or the file beside the list is gone."""
        with self._lock:
            there, units = self._passages()
            stored = self.cuts.repeated()
            return {at: names for at, names in there.items() if at not in units and at not in stored}

    def cuts_of(self, files: Iterable[str]) -> dict[str, list[str]]:
        """{file: when something was cut out of it}, for those of these files with a cut."""
        by_name: dict[str, list[str]] = {}
        for at, names in self._there().items():
            for n in names:
                by_name.setdefault(n, []).append(at)
        return {f: ats for f, names in self._names(set(files)).items() if (ats := [at for n in names for at in by_name.get(n, ())])} if by_name else {}

    # --- comparing ---

    def _look_at(self, units: Mapping[str, Units], texts: Iterable[tuple[str, str]], note: Mapping[str, Iterable[str]] = {}) -> None:
        """Compare these texts, each with what was typed beside it, with all passages that they were not compared with yet."""
        todo = []
        for text, typed in texts:
            mark = self._mark(text)
            if new := units.keys() - self._known.setdefault(mark, (set(), {}))[0]:
                todo.append((text, typed, new, mark))
        found: dict[str, set[str]] = {at: set(some) for at, some in note.items()}
        if todo:
            every = cut_words.union(units[at] for at in set().union(*(new for _, _, new, _ in todo)))
            here, typed_here = cut_words.those_in(every, "\n".join(text for text, *_ in todo)), {}  # type: ignore[var-annotated]
            hits = []
            for text, typed, new, mark in todo:
                if hit := cut_words.those_in(here, text):
                    if typed not in typed_here:
                        typed_here[typed] = cut_words.those_in(here, typed)
                    hit = hit.without(typed_here[typed])
                    if any(units[at].within(hit).enough() for at in new):  # else nobody has to know what stands elsewhere, and no file is read for it
                        hits.append((text, hit, new, mark))
            lonely = self._only_there(cut_words.union(hit for _, hit, *_ in hits))
            for text, hit, new, mark in hits:
                for at in new:
                    if spans := cut_words.repeats(text, units[at].within(hit).within(lonely)):
                        self._known[mark][1][at] = spans
                        found.setdefault(at, set()).update(self.cuts.sentence(text[a:b]) for a, b in spans)
            for _, _, new, mark in todo:
                self._known[mark][0].update(new)
        stored = self.cuts.repeated()
        if any(at not in stored or some - stored[at] for at, some in found.items()):
            self.cuts.note_repeated(found)

    def _only_there(self, wanted: Units) -> Units:
        """Without what stands in any text that models may read."""
        now = self.cuts.version, self._rules()
        if self._ordinary[0] != now:
            self._ordinary = now, NOTHING
        left = wanted.without(self._ordinary[1])
        for name in self._files() if left else ():
            if name.startswith(".kv"):  # kept conversations of KVDeck itself
                continue
            if (hit := cut_words.those_in(left, self._read(name))) and self._may_read(name):
                left = left.without(hit)
                self._ordinary = now, cut_words.union([self._ordinary[1], hit])
                if not left:
                    break
        return left

    # --- for a text that is about to go to a model ---

    def look(self) -> Optional[State]:
        """None: nothing is cut out, or the person has switched this off."""
        if self.off():
            return None
        with self._lock:
            there, units = self._passages()
            self._compare_all(there, units)
            stored = {at: some for at, some in self.cuts.repeated().items() if some and at in there}
            return State(there, units, stored, frozenset().union(*stored.values()))

    def repeated(self, text: str, typed: str = "", but: Collection[str] = (), state: Optional[State] = None) -> dict[str, list[Span]]:
        """{when a cut was made: the sentences of this text that repeat it}. `but`: cuts that were known when it was written."""
        if not text or (state := state or self.look()) is None or state.there.keys() <= set(but):
            return {}
        with self._lock:
            self._look_at(state.units, [(text, typed)])
            mark = self._mark(text)
            found = {at: set(spans) for at, spans in self._known[mark][1].items() if at in state.there and at not in but} if mark in self._known else {}
            if state.every:
                if mark not in self._hashed:
                    self._hashed[mark] = [((a, b), self.cuts.sentence(text[a:b])) for a, b in cut_words.pieces(text)]
                for span, kept in self._hashed[mark]:
                    for at in (at for at, some in state.stored.items() if kept in some and at not in but) if kept in state.every else ():
                        found.setdefault(at, set()).add(span)
            return {at: sorted(spans) for at, spans in found.items()}

    def left_of(
        self, text: str, typed: str = "", but: Collection[str] = (), name: Callable[[str], str] = shown_name, state: Optional[State] = None,
    ) -> Optional[Left]:
        """This text without the sentences that repeat something that was cut out. None: it goes along as it is. `name`: how a file may be called."""
        if not (found := self.repeated(text, typed, but, state)):
            return None
        gone = sorted(set().union(*found.values()))
        return Left(cut_words.without(text, gone, f"Left out: the person cut this out of {self.names(found, name)}."), len(gone), frozenset(found))

    def goes(self, note: Note) -> bool:
        """Whether a note repeats something that was cut out. It is one thought, so it goes whole. What the person has written goes along."""
        return not (note.own or note.own is None and not note.behind) and bool(self.repeated(note.text))

    def piece_goes(self, kind: str, text: str, but: Optional[Collection[str]] = None) -> bool:
        """Whether an answer that was put away, or the result of a tool that is kept, repeats it. It goes whole then. `but`: the cuts known when it was made."""
        if kind not in ("episode", "tool_output") or self.off():
            return False
        asked, mark, answer = text.partition("\n\nAssistant: ") if kind == "episode" else ("", "", text)
        return bool(self.repeated(answer if mark else text, asked, but or ()))

    def names(self, cuts: Iterable[str], name: Callable[[str], str] = shown_name) -> str:
        there = self._there()
        return ", ".join(sorted({"a note" if (f := there[at][0]).startswith("note:") else name(f) for at in cuts if there.get(at)})) or "a file"

    def compare(self, texts: Iterable[tuple[str, str]], state: Optional[State] = None) -> None:
        """All at once, so that the files of the project are gone through once. For an answer that is kept now, too: it may have been begun before a
        cut, and at the next question the passage may be gone."""
        if state := state or self.look():
            with self._lock:
                self._look_at(state.units, texts)


def texts_in(kept: Any) -> Iterator[tuple[str, str]]:
    """(answer, question) of all turns in something that was kept as JSON: a step of Undo, a comparison, a conversation of `kvdeck chat`."""
    if isinstance(kept, str):
        if kept[:1] in ("{", "["):
            with contextlib.suppress(ValueError):
                yield from texts_in(json.loads(kept))
    elif isinstance(kept, Mapping):
        asked = str(kept.get("user") or kept.get("user_text") or kept.get("prompt") or "")
        yield from ((t, asked) for t in (kept.get(k) for k in ("assistant", "assistant_text", "final_text")) if isinstance(t, str) and t)
        yield from (pair for v in kept.values() if isinstance(v, (Mapping, list)) for pair in texts_in(v))
    elif isinstance(kept, list):
        yield from (pair for v in kept for pair in texts_in(v))


def _said_in(files: Iterable[Path]) -> Iterator[tuple[str, str]]:
    """Of files with one JSON text in each line, or one for the whole file."""
    for file in files:
        with contextlib.suppress(OSError):
            raw = file.read_text(encoding="utf-8", errors="replace")
            said = [pair for part in (raw.split("\n") if file.suffix == ".jsonl" else [raw]) for pair in texts_in(part)]
            typed = "\n".join(dict.fromkeys(asked for _, asked in said))
            yield from ((text, typed) for text, _ in said)


def _kept(said: Sequence[tuple[str, str, str]], comparisons: Path, place: "TalkPlace", notes: Iterable[Note]) -> Iterator[tuple[str, str]]:
    """All answers and notes of a project, each with what was typed in the same conversation as far as that can be told. `said`: (conversation,
    question, answer) of the page."""
    asked: dict[str, list[str]] = {}
    for tid, question, _ in said:
        asked.setdefault(tid, []).append(question)
    typed = {tid: "\n".join(some) for tid, some in asked.items()}
    yield from ((answer, typed[tid]) for tid, _, answer in said)
    yield from _said_in(sorted(comparisons.glob("*.json")))
    yield from _said_in(place.talk_files())
    yield from ((n.text, "") for n in notes if not n.own)


def of_chat(rt: Any) -> CutAnswers:
    """The same for the older agent of `kvdeck chat`. The list of cuts and what stands beside it are those of the page."""
    from kvlink.folder_walk import PICTURE_LIMIT, walk_names
    from kvlink.os_core.tools import _BASH_SCAN_SKIP_DIRS
    from kvlink.studio.cuts import MARKS, project_name, state_folder
    from kvlink.studio.time_machine import said_in

    def read(name: str) -> str:
        text = text_on_disk(rt.workspace_root / name)
        try:
            return MARKS.sub(" ", rt.tools.without_cuts(name, text)) if text else text
        except Exception:  # as in `of_studio`
            return ""

    def kept() -> Iterator[tuple[str, str]]:
        state = state_folder(rt.rules.audit_path)
        project, said = project_name(rt.workspace_root, state), []
        with contextlib.suppress(sqlite3.Error, OSError):  # the page was never opened here
            with contextlib.closing(sqlite3.connect(f"{(state / f'timemachine_{project}.db').resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
                said = said_in(db)
        yield from _kept(said, state / "coding_ab_sessions", rt.talk_place, (f.note for f in KeptNotes(rt.talk_place, state, project)))

    return CutAnswers(
        rt.tools.cuts, files=lambda: walk_names(str(rt.workspace_root), _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT)[0], read=read,
        whole=lambda name: text_on_disk(rt.workspace_root / name), may_read=rt.tools.may_load, kept=kept, on=lambda: rt.rules.switches.on(SWITCH),
        names=lambda files: {f: {rt.tools._cut_name(f), rt.tools._cut_name(rt.renamed.get(f, f))} for f in files})


def of_studio(kernel: Any) -> CutAnswers:
    """For the files, answers and notes of this project."""
    from kvlink.studio.cuts import MARKS, one_name

    cut: set[str] = set()  # files with a cut, as of the last list

    def files() -> list[str]:
        cut.clear()
        cut.update(kernel._cuts.paths())
        there, first = kernel._files_on_disk(), [*sorted(cut), *sorted(kernel.loaded_files(kernel.model_view()))]
        return [f for f in dict.fromkeys([*first, *there]) if f in there]

    def read(name: str) -> str:
        text = text_on_disk(kernel.workspace_root / name)
        try:
            return MARKS.sub(" ", kernel._cuts.apply(one_name(name), text).text) if text and one_name(name) in cut else text
        except Exception:  # a cut in it does not fit any more: then no model gets this file
            return ""

    def later(some: Collection[str]) -> dict[str, set[str]]:
        now = kernel.graph.names_now(some)
        return {f: {one_name(n) for n in (f, *now.get(f, ()))} for f in some}

    def kept() -> Iterator[tuple[str, str]]:
        place, state = kernel.forgotten_since.talks(anew=True), kernel.state_dir if kernel.auto_persist else None
        steps = [e.get("revert") for e in kernel.undo_stack if e.get("kind") in ("thread_rewind", "thread_delete")]
        boards = [*(t.get("w0_snapshot") or {} for t in kernel.threads.values()), *boards_in(steps)]
        notes = [*kernel.working_memory.notes().values(), *(n for b in boards for n, _ in notes_of(b)), *(f.note for f in KeptNotes(place, state, kernel.state_name))]
        yield from texts_in(steps)
        yield from _kept(kernel.time_machine.said(), Path(kernel.state_dir) / "coding_ab_sessions", place, notes)

    return CutAnswers(
        kernel._cuts, files=files, read=read, whole=kernel._whole_text, may_read=kernel.model_may_see, kept=kept,
        on=lambda: kernel.guardrails.switches.on(SWITCH), rules=kernel.guardrails.rules_now,
        names=later, lock=kernel._lock)


# --- the earlier answers of a conversation ---


def _how_many(n: int, one: str) -> str:
    return f"1 {one}" if n == 1 else f"{n} {one}s"


def typed_in(turns: Iterable[Mapping[str, Any]]) -> str:
    """What the person has written in a conversation. It goes to the model anyway."""
    return "\n".join(str(t.get("user") or "") for t in turns)


def refuses(kernel: Any, text: str, typed: str, files: Collection[str], at: float) -> str:
    """Why a model may not get this answer to work on it. A text with holes in it cannot be judged. Or nothing. `at`: when it was written."""
    left = leave_out(kernel, [{"user": typed, "assistant": text, "timestamp": at}], [files], bool)[0][0]
    return "This answer repeats something that you have cut out of a file since, or KVDeck cannot tell whether it does. So no model gets it to read again" if left.get("left_out") else ""


def leave_out(program: Any, turns: Sequence[Mapping[str, Any]], rests_on: Sequence[Collection[str]], sees: Callable[[str], bool]) -> tuple[list[Mapping[str, Any]], str]:
    """The turns without what repeats something that was cut out, and one line about it for the person. `sees`: whether the model may hear of a file.
    An answer goes whole if it rests on a file with a cut that nobody can compare any more, and is older. A turn that is another one now is marked
    (`left_out`), and so is one that rests on a file with a cut (`has_cut`): what its tools had read may have the passage."""
    from kvlink.studio.old_answers import WITHHELD

    told: CutAnswers = program.cut_answers
    if told.off() or not any(t.get("assistant") for t in turns):
        return list(turns), ""
    typed = typed_in(turns)
    name = lambda f: shown_name(f) if sees(f) else "a file"  # noqa: E731
    state = told.look()
    told.compare([(str(t["assistant"]), typed) for t in turns if t.get("assistant") and t["assistant"] != WITHHELD], state)
    unknown, damaged, cut = told.unknown(), told.cuts.damage is not None, told.cuts_of(set().union(*rests_on))
    out, sentences, whole, old, because, of_old = [], 0, 0, 0, set(), set()  # type: ignore[var-annotated]
    for t, files in zip(turns, rests_on):
        said = str(t.get("assistant") or "")
        if said and said != WITHHELD:
            at = float(t.get("timestamp") or t.get("ts") or 0.0)
            if not cut.keys().isdisjoint(files):
                t = {**t, "has_cut": True}
            if before := set(files) if damaged else {f for f in files if any(i in unknown and at <= float(i) for i in cut.get(f, ()))}:
                old, of_old = old + 1, of_old | before
                why = f"it was given with a text of {', '.join(sorted(map(name, before)))} out of which the person may have cut something since"
                t = {**t, "assistant": f"[This answer is left out here: {why}.]", "left_out": True}
            elif left := told.left_of(said, typed, name=name, state=state):
                because |= left.cuts
                sentences, whole = sentences + (left.text is not None) * left.sentences, whole + (left.text is None)
                t = {**t, "assistant": left.text or f"[This answer is left out here: it repeats what the person cut out of {told.names(left.cuts, name)}.]", "left_out": True}
        out.append(t)
    lines = []
    if because:
        parts = [_how_many(sentences, "sentence") + " of earlier answers"] * bool(sentences) + [_how_many(whole, "earlier answer")] * bool(whole)
        n = sentences + whole
        lines.append(f"{' and '.join(parts)} {'was' if n == 1 else 'were'} left out for the model: {'it repeats' if n == 1 else 'they repeat'} something that you cut out of {told.names(because)}.")
    if old and damaged:
        lines.append(f"{_how_many(old, 'earlier answer')} {'is' if old == 1 else 'are'} left out for the model, because the list of what you cut out of files cannot be read.")
    elif old:
        lines.append(f"{_how_many(old, 'earlier answer')} {'is' if old == 1 else 'are'} left out for the model: {'it was' if old == 1 else 'they were'} given before you cut something out of "
                     f"{', '.join(sorted(map(shown_name, of_old)))}, and KVDeck cannot tell any more whether {'it repeats' if old == 1 else 'they repeat'} that.")
    return out, " ".join(lines)
