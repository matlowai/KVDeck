"""Which file a command has printed is often not to be seen: `python3 show.py`, `make show`, `find -exec`. When the person hides that file later, the
answer and the thinking that rest on it must not go to a model any more.

To look for the lines in the whole project after each command is too dear: with 20,000 files it takes a second and more. So only short marks of the
lines are kept with the answer, and looked at when the rules for hiding are others than they were then: once after each change, the files that are
hidden now are held against them. Until then it costs nothing.

An output with its marks has a name (`PREFIX`...) that goes along among the names of the files behind a text. `StudioKernel.hidden_since` asks here for it.
When the answer ends, one name stands for all its outputs (`for_answer`).

An output counts as one of a hidden file (`_quotes`) if it has three lines of it, or one that is particular: a sentence, a key, a moment or a long number.
Lines that programs print by themselves (`_NOTHING`) never count, and what stands in a file that models may see is no secret.
What was found stays in the store (`FOUND`): the file can be deleted or cleaned after it was hidden.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import threading
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional

from kvlink.folder_walk import walk_names
from kvlink.studio.guardrails import glob_match
from kvlink.studio.hidden_output import _EVERYWHERE, _IN_FRONT, HIDDEN_ROOM, OpenFiles
from kvlink.studio.key_texts import holds_a_key, says_nothing

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

PREFIX = ".kvdeck-printed/"
IN_RECEIPT = "printed"
FOUND = "printed_from"  # in the store: name of an output -> the hidden files that it was found to be from
_MARK = 8  # letters of one mark: 32 bits. Among 20,000 printed and 100,000 hidden lines one in two is the same by chance; then what rests on it stays out, or it stands in an open file
_WHOLE = 8 * 2**20  # of a larger hidden file only the first and the last so many bytes / 2 are read: that is what commands show of such files
_MOST_FILES = 200_000
_SEVERAL = 3  # lines that say little by themselves. One or two of them two texts have in common by chance

# What programs print by themselves, whatever they work on: rules of signs and headings in them, the heads and the dots of a test run, a stack trace, one word,
# what git says of a folder, and the heads of a few tables.
_NOTHING = re.compile(r"""[\W_]*|([=_~*\#-])\1{3,}.*|[.\w]+\s*\[\s*\d+%\]|[\W_]*[^\W\d_]{1,19}[\W_]*|Traceback\ \(most\ recent\ call\ last\):|File\ "<\w+>",\ line\ \d+.*
    |platform\ \w+\ --\ Python\ .*|(?:rootdir|configfile|plugins|cachedir):\ .*|collected\ \d+\ items?.*|Ran\ \d+\ tests?\ in\ .*|\d+\ (?:passed|failed)\b.*
    |On\ branch\ .*|Your\ branch\ is\ .*|(?:nothing|no\ changes)\ added\ to\ commit.*|nothing\ to\ commit.*|Changes\ (?:not\ staged\ for\ commit|to\ be\ committed):|\(use\ "git\ .*
    |commit\ [0-9a-f]{7,40}\b.*|fatal:\ not\ a\ git\ repository.*|Filesystem\s+Size\s.*|PID\s+TTY\s.*|Package\s+Version""", re.X)
_WORD = re.compile(r"[^\W_]{2,}")
_ONCE = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d|(?:\d\.?){7}")  # a moment, or a number so long that no second text has it by chance: a measured time, not a port or 262144
_LOG = re.compile(r"(?:^|.*/)logs?/.*|.*\.(?:log|out|err)", re.I | re.S)


def _forms(line: str) -> set[str]:
    """A line as it stands there, and without what a search or `cat -n` puts in front of it."""
    return {short for short in (line.strip(), _IN_FRONT.sub("", line).strip()) if len(short) >= 12 and not _EVERYWHERE.fullmatch(short)}


def _lines(text: str) -> set[str]:
    return {short for line in text.splitlines() for short in _forms(line)}


def _says(line: str) -> bool:
    return not (_NOTHING.fullmatch(line) or says_nothing(line) and not re.search(r"\d{3}", line))


def _quotes(file: str, lines: Collection[str], all_of_it: bool) -> bool:
    """Whether an output that has these lines of a file is from there. A log repeats what a program always says, so a sentence of it alone tells nothing.
    `all_of_it`: there is no other line in the file that says anything."""
    if len(lines) >= _SEVERAL or any(holds_a_key(line) or _ONCE.search(line) for line in lines):
        return True
    return bool(lines) and not _LOG.fullmatch(file) and (all_of_it or any(len(_WORD.findall(line)) >= 4 for line in lines))


def _name(*of: str) -> str:
    return f"{PREFIX}{hashlib.blake2b(chr(0).join(of).encode('utf-8', 'surrogatepass'), digest_size=8).hexdigest()}"


def _mark(line: str) -> str:
    return f"{zlib.crc32(line.encode('utf-8', 'surrogatepass')):08x}"


def _text_of(path: str) -> str:
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size <= _WHOLE:
            return f.read().decode("utf-8", "replace")
        first = f.read(_WHOLE // 2)
        f.seek(-_WHOLE // 2, os.SEEK_END)
        return (first + b"\n" + f.read()).decode("utf-8", "replace")


def stands_in(path: Path, printed: str) -> bool:
    """Whether anything of this file is in an output of a command that has named it, also a short line or the value of a setting."""
    try:
        text = _text_of(str(path))
    except OSError:
        return True  # gone, and nobody can say it
    return any(len(part) >= 3 and part in printed for line in text.splitlines() for part in (line.strip(), line.partition("=")[2].strip().strip("'\"")))


class _Output(NamedTuple):
    rules: str  # those from before the command
    marks: frozenset[str]
    let: frozenset[str] = frozenset()  # hidden files that a yes of the person has let into it


class PrintedLines:
    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self._lock = threading.Lock()
        self._known: dict[str, _Output] = {}
        self._parts: dict[str, frozenset[str]] = {}  # name for an answer -> those of its outputs
        self._whole: dict[str, str] = {}  # and the other way round
        self._hidden: tuple[str, list[str], dict[str, int]] = "", [], {}  # for these rules: the hidden files, and the others with their size
        self._found: dict[tuple[str, str], frozenset[str]] = {}  # (rules, name) -> the hidden files whose lines are in it
        self._beside: Optional[threading.Thread] = None  # the last `look_at_once`

    def rules(self) -> str:
        return hashlib.blake2b(self._k.guardrails.rules_now().encode("utf-8", "surrogatepass"), digest_size=6).hexdigest()

    def note(self, printed: str, rules: str = "", let: Collection[str] = ()) -> Optional[str]:
        """The name for this output of a command. None: there is no line in it that says anything.
        `rules`: those from before the command, since a file can be hidden while it runs, or while the person thinks about a yes to its output."""
        marks = sorted(set(map(_mark, _lines(printed))))
        if not marks:
            return None
        out = _Output(rules or self.rules(), frozenset(marks), frozenset(let))
        name = _name(out.rules, *marks, *sorted(out.let))
        self._known[name] = out
        return name

    # --- with the answer

    def for_answer(self, behind: Iterable[str], own: Collection[str]) -> set[str]:
        """The names behind an answer, with one for all the outputs of its commands (`own`). All later answers carry it on."""
        behind = set(behind)
        if mine := behind.intersection(own):
            self._put_together(_name(*sorted(mine)), mine)
        return {self._whole.get(n, n) for n in behind}

    def _put_together(self, whole: str, parts: Iterable[str]) -> None:
        self._parts[whole] = frozenset(parts)
        self._whole.update(dict.fromkeys(self._parts[whole], whole))

    def for_receipt(self, names: Iterable[str], behind: Collection[str]) -> dict[str, Any]:
        """`names`: the outputs of an answer. `behind`: as `for_answer` has given it."""
        outputs = {n: [out.rules, "".join(sorted(out.marks)), sorted(out.let)] for n in names if (out := self._known.get(n))}
        return {"outputs": outputs, "together": {n: sorted(self._parts[n]) for n in behind if n in self._parts and not self._parts[n].isdisjoint(outputs)}} if outputs else {}

    def from_receipt(self, receipt: Mapping[str, Any]) -> None:
        kept = receipt.get(IN_RECEIPT) or {}
        for name, (rules, marks, let) in (kept.get("outputs") or {}).items():
            self._known.setdefault(str(name), _Output(str(rules), frozenset(marks[i : i + _MARK] for i in range(0, len(marks), _MARK)), frozenset(let)))
        for whole, parts in (kept.get("together") or {}).items():
            self._put_together(str(whole), map(str, parts))

    # --- when a request is put together

    def hidden(self, names: Collection[str]) -> dict[str, frozenset[str]]:
        """{name of an output, or of those of an answer: the files in it that are hidden from models now}, for those that hold any.
        Reads files after a change of the rules, so nobody calls it while he holds the kernel's lock."""
        parts = {n: self._parts.get(n, frozenset((n,))) for n in names}
        found = self._hidden_in({p for some in parts.values() for p in some})
        return {n: files for n, some in parts.items() if (files := frozenset().union(*(found.get(p, ()) for p in some)))}

    def _hidden_in(self, names: Collection[str]) -> dict[str, frozenset[str]]:
        if not (names := [n for n in names if n in self._known]):
            return {}
        rules = self.rules()
        asked = [n for n in names if self._known[n].rules != rules]
        with self._lock:
            if new := [n for n in asked if (rules, n) not in self._found]:
                if self._hidden[0] != rules:
                    self._hidden = rules, *self._look()
                    self._found = {}
                    new = asked
                root, others = self._k.workspace_root, self._hidden[2]
                now = self._compare(new, self._hidden[1], lambda: OpenFiles(root, others))
                was = self._keep(now)
                self._found.update({(rules, n): files | self._still_hidden(was.get(n, ())) for n, files in now.items()})
            return {n: files for n in asked if (files := self._found.get((rules, n)))}

    def _keep(self, found: Mapping[str, frozenset[str]]) -> dict[str, list[str]]:
        """In the store, beside what was found before. Gives all of it."""
        was = dict(json.loads(self._k.time_machine.get_meta(FOUND) or "{}"))
        if more := {n: sorted(files.union(was.get(n, ()))) for n, files in found.items() if not files <= set(was.get(n, ()))}:
            was.update(more)
            self._k.time_machine.set_meta(FOUND, json.dumps(was))
        return was

    def _still_hidden(self, files: Collection[str]) -> frozenset[str]:
        later = self._k.graph.names_now(files) if files else {}
        return frozenset(f for f in files if not all(map(self._k.model_may_see, (f, *later.get(f, ())))))

    def look_at_once(self, hidden: Collection[str]) -> None:
        """The person has just hidden these names and patterns, and may delete the files next: what was printed of them is looked up now, beside everything
        else. Only in these files, so that the next request, which looks at all, does not wait for it."""
        with self._k._lock:
            receipts = [t["receipt"] for thr in self._k.threads.values() for t in thr.get("turns") or () if (t.get("receipt") or {}).get(IN_RECEIPT)]
        if hidden and (receipts or self._known):
            self._beside = threading.Thread(target=self._look_at, args=(receipts, hidden), name="kvdeck-printed-lines", daemon=True)
            self._beside.start()

    def _look_at(self, receipts: Iterable[Mapping[str, Any]], hidden: Collection[str]) -> None:
        from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

        for receipt in receipts:
            self.from_receipt(receipt)
        root, may_see = self._k.workspace_root, self._k.model_may_see

        def open_files() -> OpenFiles:
            sizes = {}
            for name in names:
                with contextlib.suppress(OSError):
                    sizes[name] = os.stat(root / name).st_size
            return OpenFiles(root, sizes, lambda name: None if may_see(name) else "")  # which of so many are hidden is asked only for those that it opens

        with contextlib.suppress(OSError, sqlite3.Error):  # a folder that is gone, a KVDeck that ends. The next request looks again, and there a fault is seen
            names = walk_names(str(root), _SCAN_SKIP_DIRS, _MOST_FILES)[0]
            new = [n for n in names if any(n.startswith(f"{p.rstrip('/')}/") or glob_match(n, p) for p in hidden) and not may_see(n)]
            with self._lock:  # a request that comes now waits for this: two that read the same files at once take three times as long
                if found := {n: files for n, files in self._compare(list(self._known), new, open_files).items() if files}:
                    self._keep(found)
                    self._found.update({key: self._found[key] | files for n, files in found.items() if (key := (self._hidden[0], n)) in self._found})

    def _look(self) -> tuple[list[str], dict[str, int]]:
        from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

        root, hidden, others = str(self._k.workspace_root), [], {}
        with self._k.guardrails.one_look():
            for name in walk_names(root, _SCAN_SKIP_DIRS, _MOST_FILES)[0]:
                if not self._k.model_may_see(name):
                    hidden.append(name)
                    continue
                with contextlib.suppress(OSError):
                    others[name] = os.stat(os.path.join(root, name)).st_size
        return hidden, others

    def _compare(self, names: Collection[str], files: Iterable[str], open_files: Callable[[], OpenFiles]) -> dict[str, frozenset[str]]:
        """`open_files`: those that models may see, asked for only if there is a hit. What stands in one of them too is no secret."""
        outputs = {n: self._known[n] for n in names}
        every: frozenset[str] = frozenset().union(*(out.marks for out in outputs.values()))
        root, hits = str(self._k.workspace_root), {}  # file -> {line: its marks}
        room, sizes = HIDDEN_ROOM, []
        for file in files:
            with contextlib.suppress(OSError):
                sizes.append((os.stat(os.path.join(root, file)).st_size, file))
        for size, file in sorted(sizes):
            room -= min(size, _WHOLE)
            if room < 0:  # as much as is held against an output when it is printed (`HiddenOutput.note`)
                break
            with contextlib.suppress(OSError):
                if its := {line: marks for line in _text_of(os.path.join(root, file)).splitlines() if (marks := every.intersection(map(_mark, _forms(line)))) and _says(line.strip())}:
                    hits[file] = its
        if hits:
            shortest = {line: min(_forms(line), key=len) for its in hits.values() for line in its}
            found_open = open_files()(set(shortest.values()))
            hits = {file: {line: marks for line, marks in its.items() if shortest[line] not in found_open} for file, its in hits.items()}
        return {n: frozenset(file for file, its in hits.items() if file not in out.let and self._is_from(file, its, out.marks)) for n, out in outputs.items()}

    def _is_from(self, file: str, its: Mapping[str, Collection[str]], marks: frozenset[str]) -> bool:
        lines = {line.strip() for line, of_line in its.items() if not marks.isdisjoint(of_line)}
        if not lines or _quotes(file, lines, False):
            return bool(lines)
        with contextlib.suppress(OSError):
            return _quotes(file, lines, not any(line.strip() not in lines and _says(line.strip()) for line in _text_of(os.path.join(self._k.workspace_root, file)).splitlines() if _forms(line)))
        return False
