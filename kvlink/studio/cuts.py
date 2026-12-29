"""Text that the person cut out of a file stays out of every brick that is made from this file.

One list per workspace and its key, in a folder of their own. The list holds keyed hashes, never the text. `CutList.apply`
is the only place that decides what is left of a file. It always gets the whole file as it is on disk, and it cuts by itself
only when nothing is in doubt:
- the passage is there letter for letter,
- as many times as when it was cut,
- each time the 40 characters before and after it are as they were (near the start or the end of the file that edge is
  part of the surroundings),
- and those 40 characters themselves stand in the file as many times as they did. So a copy of the old block with a new
  value beside it does not pass for the old place.
Otherwise the file was edited, and the cut follows (`follow`). For that the list keeps one keyed hash per line of the file as it
was at the cut. The lines that stand now where the cut lines stood stay out as a whole, and the rest of the file is loaded.
If nothing stands there any more, nothing is cut, and the cut waits in case the text returns. Only if the place itself
cannot be told, CutUnclear is raised. Then the file is not loaded, and the person decides.

So a cut hides the passage and the changed lines in its place, not the same thing said elsewhere in other words.

A file that nobody cut anything out of may be one with a cut under another name (`meet`). Then the cut goes along.

Whoever can read the list and its key can test guesses of a line. Both are readable by their owner only.
"""
from __future__ import annotations

import bisect
import collections
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from kvlink import known_folder
from kvlink.shown_name import shown_name
from kvlink.studio import line_ends

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

SIDE = 40  # so many characters before and after a cut have to be as they were
SHORT = 8  # a shorter passage is cut only where it was marked, or every "7" in the file would go
HEAD = 64  # of a longer passage the beginning is compared first
MOST_CANDIDATES = 400_000
MOST_PLACES = 200
TELLING = 8  # letters and digits in a line that can be looked for on its own
SURE = 2  # an unchanged stretch shows a place only with so many telling lines
MANY_LINES = 50  # so many lines more than were cut are worth a word
MARK = 13  # characters that are kept for one line: "+" for a telling one, "." for one without letters and digits, else "-", and the hash
EASY = 50_000  # so many pairs of equal lines are compared one by one,
FEW = 2_000  # in so many lines
RENAMED = 3 / 4  # a new file with so many of the lines of a file that is gone is that file
ALIKE = 1 / 5  # with so many of its lines a new file comes from this one


# What agents may change in a file with a cut: passages away from it. They see the file with a gap. Writing that back
# would delete the person's text on disk.
WAITS = "This file cannot be read now. The person has to decide about a cut in it."
NEAR = "The person cut something out near this place, so an agent cannot change it. Change a passage further away, or ask the person."
WHOLE = "The person cut something out of this file. An agent can only replace passages in it ({}), not write it as a whole."
MARKS = re.compile(r"\n\[\.\.\. EXCISED (\d+) chars from KV \.\.\.\]\n")  # what stands in a brick where something was cut out


class CutUnclear(Exception):
    """A cut in this file does not fit any more, so the file is not loaded. `found` says what was found, never the text."""

    def __init__(self, path: str, reason: str, found: Iterable[dict[str, Any]] = ()) -> None:
        super().__init__(f"{shown_name(path)} is not loaded: {reason}")
        self.path, self.reason, self.found = path, reason, list(found)


class CutRefused(ValueError):
    """This passage cannot be cut, because Studio could not find it again with certainty."""


class CutPartRefused(CutUnclear):
    """A part that is put together from the file's data cannot be loaded, because something was cut out of the file."""


@dataclass(frozen=True)
class AfterCuts:
    """What is left of a file, and which parts of the file are missing in it."""

    text: str
    gaps: tuple[tuple[int, int], ...] = ()
    followed: tuple[dict[str, Any], ...] = ()  # cuts in edited lines: number, first line, how many lines, how many of them are other ones

    def spans(self) -> list[dict[str, int]]:
        """The missing stretches as a brick keeps them."""
        return [{"start": a, "end": b, "chars": b - a} for a, b in self.gaps]

    def in_file(self, start: int, end: int) -> tuple[int, int]:
        """A stretch of the text after cuts as a stretch of the file. What touches a mark takes the whole gap along."""
        marks, shift = [], 0  # shift: how far the file is ahead of the text
        for x, y in self.gaps:
            size = len(marker(y - x))
            marks.append((x - shift, x - shift + size, x, y))
            shift += (y - x) - size

        def place(char: int) -> tuple[int, int]:
            """Where one character of the text stands in the file."""
            ahead = 0
            for m0, m1, x, y in marks:
                if char < m0:
                    break
                if char < m1:
                    return x, y
                ahead = y - m1
            return char + ahead, char + ahead + 1

        return place(start)[0], place(end - 1)[1]

    def of_file(self, start: int, end: int) -> str:
        """What is left of this stretch of the file, with whole marks."""
        ahead, a, b = 0, None, None
        for x, y in self.gaps:
            size, at = len(marker(y - x)), x - ahead
            if a is None and start < y:
                a = min(start - ahead, at)
            if b is None and end <= y:
                b = end - ahead if end <= x else at + size
            ahead += (y - x) - size
        return self.text[start - ahead if a is None else a : end - ahead if b is None else b]


def on_disk(path: Path) -> str:
    """The text of a file with its line ends as they are, or a cut in it would not be found again."""
    return line_ends.text_of(path.read_bytes())


def marker(length: int) -> str:
    return f"\n[... EXCISED {length} chars from KV ...]\n"


# --- where the list of a project is. `kvdeck chat` finds it here as well, so there is one place for this. ---


def project_name(workspace_root: Path, state: Optional[Path] = None) -> str:
    """What the files with the state of a project have in their names. `state`: the folder that they are in; there a renamed project has its
    former name. Without it the name is made of the path alone."""
    return known_folder.of_the_path(workspace_root) if state is None else known_folder.name_of(workspace_root, state)


def state_folder(audit_path: Path) -> Path:
    """Where the state of all projects is kept, unless a caller names a folder: beside the audit log of the rules."""
    if os.environ.get("KVLINK_STATE_DIR"):
        return Path(os.environ["KVLINK_STATE_DIR"]).resolve(strict=False)
    usual = Path.home() / ".local" / "state" / "kvlink"
    return usual if audit_path.parent == usual else audit_path.parent.resolve(strict=False)


def list_of(workspace_root: Path, state: Optional[Path], expected: Callable[[], bool], go_on: bool = False) -> "CutList":
    return CutList(state / "cuts" if state else None, f"cuts_{project_name(workspace_root, state)}", expected, files=lambda name: workspace_root / name, go_on=go_on)


def list_for_chat(workspace_root: Path, audit_path: Path, state: Optional[Path] = None) -> "CutList":
    """The list of the studio, for a program without a studio kernel, and for a kernel that keeps nothing. `state`: a folder that a caller names."""
    state = state or state_folder(audit_path)

    def expected() -> bool:  # the studio notes with its saved sets that there have been cuts
        try:
            return b'"cuts_made": true' in (state / f"snapshots_{project_name(workspace_root, state)}.json").read_bytes()
        except OSError:
            return False
    return list_of(workspace_root, state, expected, go_on=True)


def one_name(path: str) -> str:
    """The one name under which cuts of a file are kept, where capitals make no difference."""
    return path.lower() if os.path.normcase("A") == "a" or sys.platform == "darwin" else path


# --- edits of an agent beside a cut ---


def _free_lines(after: AfterCuts, seen: str) -> str:
    """Which lines, counted as an agent is shown them, it may change in a file with a cut."""
    free, at = [], 0
    for n, line in enumerate(seen.split("\n"), 1):
        a, b = after.in_file(line_ends.place_of(after.text, at), line_ends.place_of(after.text, at + len(line)))
        at += len(line) + 1
        if line.strip() and not MARKS.search(line) and not any(a < y + SIDE and b > x - SIDE for x, y in after.gaps):
            if free and free[-1][1] >= n - 1:
                free[-1][1] = n
            else:
                free.append([n, n])
        elif free and not line.strip() and free[-1][1] == n - 1:
            free[-1][1] = n  # a blank line between two free ones does not end the stretch
    if not free:
        return " No whole line of this file is far enough away."
    said = ", ".join(f"{a}" if a == b else f"{a} to {b}" for a, b in free[:12])
    return f" Lines you can change: {said}{' and more' if len(free) > 12 else ''}. Leave the mark of the cut out of old_text and new_text."


def edit_beside(after: AfterCuts, whole: str, old_text: str, new_text: str, apply: Callable[[str], AfterCuts]) -> dict[str, Any]:
    """Replace a passage of a file with a cut for an agent, who sees the file with a gap. Nothing is written here.

    `old_text` has to stand once in what the agent sees. Refused near a cut, that is at the mark or within the characters
    by which the cut is found again. Else `updated` is the whole new file. `apply`: cuts another text of this file.
    """
    seen, old, new = line_ends.plain(after.text), line_ends.plain(old_text), line_ends.plain(new_text)
    count = seen.count(old)
    if count != 1:
        return {"count": count, "seen": seen}
    i = seen.index(old)
    a, b = after.in_file(line_ends.place_of(after.text, i), line_ends.place_of(after.text, i + len(old)))
    if MARKS.search(new) or any(a < y + SIDE and b > x - SIDE for x, y in after.gaps):
        return {"error": NEAR + _free_lines(after, seen)}
    updated = line_ends.plain(whole[:a]) + new + line_ends.plain(whole[b:])
    # The words beside the cut are counted when it is looked for. All of these the agent can see.
    for x, y in after.gaps:
        for p, q in ((max(0, x - SIDE), x), (y, min(len(whole), y + SIDE))):
            beside = line_ends.plain(whole[p:q])
            if beside and not any(p < y2 and q > x2 for x2, y2 in after.gaps) and line_ends.plain(whole).count(beside) != updated.count(beside):
                return {"error": NEAR}
    new_whole = line_ends.text_of(line_ends.as_before(whole.encode("utf-8", errors="surrogatepass"), updated))
    try:
        then = apply(new_whole)
    except CutUnclear:
        return {"error": NEAR}
    if [new_whole[x:y] for x, y in then.gaps] != [whole[x:y] for x, y in after.gaps]:
        return {"error": NEAR}
    return {"count": 1, "seen": seen, "updated": updated}


def merged(spans: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return tuple(out)


def _all(text: str, piece: str) -> list[int]:
    """Every place where the piece begins, also where two of them overlap."""
    places, i = [], text.find(piece)
    while i >= 0:
        places.append(i)
        i = text.find(piece, i + 1)
    return places


def _windows(lines: Sequence[str], a: int, b: int, size: int) -> dict[int, int]:
    """Stretches of `size` lines that stand once between a and b, by their hash, and where they begin."""
    once: dict[int, int] = {}
    for i in range(a, b - size + 1):
        h = hash(tuple(lines[i : i + size]))
        once[h] = -1 if h in once else i
    return {h: i for h, i in once.items() if i >= 0}


def matching(old: Sequence[str], new: Sequence[str]) -> list[tuple[int, int, int]]:
    """Unchanged stretches as (where in old, where in new, how many lines), in order.

    A big file is taken apart first at lines, or stretches of lines, that stand once in both. Only what is left between
    them is compared line by line, because that takes minutes when thousands of lines are equal.
    """
    found, todo = [], [(0, len(old), 0, len(new))]
    while todo:
        a0, a1, b0, b1 = todo.pop()
        n = 0
        while a0 + n < a1 and b0 + n < b1 and old[a0 + n] == new[b0 + n]:
            n += 1
        if n:
            found.append((a0, b0, n))
            a0, b0 = a0 + n, b0 + n
        n = 0
        while a1 - n > a0 and b1 - n > b0 and old[a1 - 1 - n] == new[b1 - 1 - n]:
            n += 1
        if n:
            a1, b1 = a1 - n, b1 - n
            found.append((a1, b1, n))
        if a0 == a1 or b0 == b1:
            continue
        there = collections.Counter(new[b0:b1])
        pairs_left = sum(there[v] for v in old[a0:a1])
        if not pairs_left:
            continue
        if pairs_left <= EASY and a1 - a0 + b1 - b0 <= FEW:
            found += [(a0 + i, b0 + j, n) for i, j, n in SequenceMatcher(None, old[a0:a1], new[b0:b1], autojunk=False).get_matching_blocks() if n]
            continue
        for size in (1, 2, 4, 8, 16, 32):
            mine, theirs = _windows(old, a0, a1, size), _windows(new, b0, b1, size)
            pairs = sorted((i, theirs[h]) for h, i in mine.items() if h in theirs)
            if not pairs:
                continue
            ends: list[int] = []  # the longest row of pairs that stand in the same order in both
            last: list[int] = []
            back = []
            for n, (_, j) in enumerate(pairs):
                k = bisect.bisect_left(ends, j)
                back.append(last[k - 1] if k else -1)
                ends[k : k + 1], last[k : k + 1] = [j], [n]
            chain, n = [], last[-1]
            while n >= 0:
                chain.append(pairs[n])
                n = back[n]
            a, b = a0, b0
            for i, j in reversed(chain):
                if i >= a and j >= b:
                    todo.append((a, i, b, j))
                    found.append((i, j, size))
                    a, b = i + size, j + size
            todo.append((a, a1, b, b1))
            break
    whole: list[tuple[int, int, int]] = []
    for i, j, n in sorted(found):
        if whole and whole[-1][0] + whole[-1][2] == i and whole[-1][1] + whole[-1][2] == j:
            whole[-1] = (*whole[-1][:2], whole[-1][2] + n)
        else:
            whole.append((i, j, n))
    return whole


def follow(
    old: Sequence[str], places: Sequence[tuple[int, int]], new: Sequence[str], out: Collection[int] = (), others: Mapping[str, int] = {},
) -> Optional[tuple[list[tuple[int, int]], list[int]]]:
    """Which lines of `new` stand where the lines `places` (first, behind the last) stood in `old`. None: it cannot be told.

    A line is what `CutList._lines` makes of it. The first list has one stretch for every place, an empty one if nothing
    stands there any more. The second has the lines of the cut that turned up somewhere else: those that stood nowhere else
    before. Lines that were cut out as well (`out`: their numbers, `others`: how many more of each) do not count as such.
    """
    same = matching(old, new)
    to = {i + k: j + k for i, j, n in same for k in range(n)}
    sure = sorted(i + k for i, j, n in same if sum(v[0] == "+" for v in old[i : i + n]) >= SURE for k in range(n))
    stretches = []
    for a, b in places:
        if a in to and all(to.get(a + k) == to[a] + k for k in range(b - a)) and any(v[0] == "+" for v in old[a:b]):
            stretches.append((to[a], to[a] + b - a))
            continue
        i, j = bisect.bisect_left(sure, a), bisect.bisect_left(sure, b)
        before, after = sure[i - 1] if i else None, sure[j] if j < len(sure) else None
        if before is None and after is None:
            return None
        x = to[before] + 1 if before is not None else 0
        y = to[after] if after is not None else len(new)
        while before is not None and before + 1 < a and to.get(before + 1) == x:  # unchanged lines beside the cut stay in
            before, x = before + 1, x + 1
        while after is not None and after - 1 >= b and to.get(after - 1) == y - 1:
            after, y = after - 1, y - 1
        stretches.append((x, x) if y <= x or all(v[0] == "." for v in new[x:y]) else (x, y))
    inside = {i for a, b in places for i in range(a, b)}
    elsewhere = collections.Counter(v for i, v in enumerate(old) if i not in inside and i not in out)
    mine = {v for i in inside if (v := old[i])[0] != "." and elsewhere[v] <= others.get(v, 0)}
    taken = {k for x, y in stretches for k in range(x, y)}
    return stretches, [k for k, v in enumerate(new) if v in mine and k not in taken]


def _bytes(text: str) -> bytes:
    return text.encode("utf-8", errors="surrogatepass")


class CutList:
    """The cuts of one workspace. `folder` None: nothing is kept on disk. `expected` tells whether there have been cuts."""

    def __init__(
        self, folder: Optional[Path], name: str = "cuts", expected: Callable[[], bool] = lambda: False,
        files: Optional[Callable[[str], Path]] = None, go_on: bool = False,
    ) -> None:
        """`files`: where a file of the workspace is on disk. `go_on`: a list that cannot be opened stops nothing as long as
        there is no sign that there have been cuts. Else a project without any cut could not be used."""
        self._lock = threading.RLock()
        self._folder = folder
        self._path = folder / f"{name}.json" if folder else None
        self._key_path = folder / f"{name}.key" if folder else None
        self._said_path = folder / f"{name}.said" if folder else None
        self._said: tuple[Any, dict[str, frozenset[str]]] = (None, {})  # what `repeated` has read, and of which state of the file
        self._expected = expected
        self._key = b""
        self._rows: list[dict[str, Any]] = []
        self._stamp: Any = "never read"
        self._settled = False  # the list was old enough when it was read, so its time alone tells whether there is a new one
        self._let_in: set[str] = set()  # while the list is damaged: hashes of (path, text) that the person let in
        self._taken: set[str] = set()  # numbers of cuts taken over from the folder of which this one is a copy
        self.version = 0  # grows with every change, also with one by another Studio
        self.damage: Optional[str] = None
        self.closed: Optional[str] = None  # why the list cannot be opened, if `go_on` then lets the files in all the same
        self._go_on, self._had_cuts = go_on, False
        self._files = files
        self._met: dict[str, Any] = {}  # files that do not come from one with a cut, as they were when that was looked at
        self.look()

    # --- on disk ---

    @staticmethod
    def _stat(p: Path) -> Any:
        try:
            st = p.stat()
            return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino
        except FileNotFoundError:
            return None

    def look(self, again: bool = False) -> int:
        """Take over what is on disk if it is not what was read last. Returns the version. Anything odd counts as damage."""
        with self._lock:
            if not self._path or not self._key_path:
                return self.version
            try:
                now: Any = self._stat(self._path), self._stat(self._key_path)
                if now == self._stamp and not again and (self._settled or self._same_seal()):
                    return self.version
                rows, key = self._read(now)
                damage = self.closed = None
                self._had_cuts = self._had_cuts or bool(rows)
            except ValueError as e:
                rows, key, damage = [], b"", str(e)
                self._had_cuts = True
            except OSError as e:  # may pass: nothing loads now, and the next look reads again
                rows, key, damage, now = [], b"", f"the list of cuts cannot be read ({type(e).__name__})", "read again"
                if self._go_on and not self._had_cuts and not self._expected():
                    damage, self.closed = None, f"{damage[:-1]}: {self._folder})"
            if (rows, key, damage) != (self._rows, self._key, self.damage):
                self._rows, self._key, self.damage = rows, key, damage
                self.version += 1
            self._stamp, self._settled = now, self._is_old(now)
            return self.version

    @staticmethod
    def _is_old(stamp: Any) -> bool:
        """Whether a file written after this look would surely have another time. Clocks of file systems go in steps."""
        if not isinstance(stamp, tuple):
            return False
        return all(t is None or time.time_ns() - max(t[0], t[1]) > 2_000_000_000 for t in stamp)

    def _same_seal(self) -> bool:
        """Two lists can be written in the same moment, with the same size. Then only what is in them tells."""
        try:
            same = self._stat(self._path) is None or json.loads(self._path.read_bytes())["seal"] == self._seal(self._rows, self._key)  # type: ignore[union-attr,arg-type]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        self._settled = same and self._is_old(self._stamp)
        return same

    def _read(self, there: tuple[Any, Any]) -> tuple[list[dict[str, Any]], bytes]:
        if there == (None, None):
            if self._expected():
                raise ValueError("there have been cuts, but the list of cuts is gone")
            return [], b""
        if None in there:
            raise ValueError("the list of cuts or its key is missing")
        key, raw = self._key_path.read_bytes(), self._path.read_bytes()  # type: ignore[union-attr]
        try:
            data = json.loads(raw)
            rows = data["cuts"]
            fits = len(key) == 32 and hmac.compare_digest(str(data["seal"]), self._seal(rows, key))
        except (ValueError, KeyError, TypeError):
            fits = False
        if not fits:
            raise ValueError("the list of cuts is damaged or does not fit its key")
        return rows, key

    @staticmethod
    def _seal(rows: Any, key: bytes) -> str:
        return hmac.new(key, json.dumps(rows, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def _write(target: Path, data: bytes) -> None:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise

    def _change(self, change: Callable[[list[dict[str, Any]], bytes], Any]) -> Any:
        """Read, change and write as one step, also between two Studios. `change` works on the rows it gets."""
        with self._lock:
            fd = None
            try:
                if self._folder:
                    self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.chmod(self._folder, 0o700)
                    if fcntl is not None:
                        fd = os.open(self._folder / "lock", os.O_RDWR | os.O_CREAT, 0o600)
                        fcntl.flock(fd, fcntl.LOCK_EX)
                self.look()
                if self.damage:
                    raise RuntimeError(self.damage)
                first, key = not self._key, self._key or secrets.token_bytes(32)
                rows = [dict(r) for r in self._rows]
                out = change(rows, key)
                if self._path and self._key_path:
                    try:
                        if first:
                            self._write(self._key_path, key)
                        payload = {"version": 1, "cuts": rows, "seal": self._seal(rows, key)}
                        self._write(self._path, json.dumps(payload, ensure_ascii=False).encode())
                    except OSError:
                        if first and not self._path.exists():  # as if nothing had been tried, or the key alone would count as damage
                            self._key_path.unlink(missing_ok=True)
                        raise
                    self._stamp, self._settled = (self._stat(self._path), self._stat(self._key_path)), False
                self._rows, self._key, self.version = rows, key, self.version + 1
                return out
            finally:
                if fd is not None:
                    os.close(fd)

    def start_afresh(self) -> list[str]:
        """All cuts end. The old files are put aside under another name. Callers make sure that it is the person who asks."""
        with self._lock:
            aside = []
            for p in (self._path, self._key_path):
                if p and p.exists():
                    old = p.with_name(f"{p.name}.old-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}")
                    os.replace(p, old)
                    aside.append(old.name)
            self._rows, self._key, self.damage, self._stamp, self._let_in = [], b"", None, "never read", set()
            self.version += 1
            self.look()
            return aside

    # --- keyed hashes. Without the key none of them tells whether a guess is right. ---

    @staticmethod
    def _hash(key: bytes, kind: str, text: str) -> str:
        return hmac.new(key, kind.encode() + b"\0" + _bytes(text), hashlib.sha256).hexdigest()

    @staticmethod
    def _probe(key: bytes, two: str) -> int:
        """One byte, to sort out the places that need not be hashed."""
        return hashlib.blake2s(_bytes(two), key=key, person=b"probe", digest_size=1).digest()[0]

    @staticmethod
    def _lines(key: bytes, text: str) -> list[str]:
        """What is kept of each line. Blanks at its ends do not count, so a block may be indented."""
        known: dict[str, str] = {}
        for line in {x.strip() for x in text.split("\n")}:
            h = hashlib.blake2s(_bytes(line), key=key, person=b"line", digest_size=6).hexdigest()
            n = sum(map(str.isalnum, line))
            known[line] = ("+" if n >= TELLING else "-" if n else ".") + h
        return [known[x.strip()] for x in text.split("\n")]

    def _needle(self, key: bytes, piece: str, often: "collections.Counter[str]") -> dict[str, Any]:
        """What is kept of a piece of text to find it again: length, keyed hashes, and where its rarest pair of characters is."""
        if len(piece) < 2:
            return {"length": len(piece), "hash": self._hash(key, "all", piece)}
        at = min(range(min(len(piece), HEAD) - 1), key=lambda i: often[piece[i : i + 2]])
        return {
            "length": len(piece), "hash": self._hash(key, "all", piece), "head": self._hash(key, "head", piece[:HEAD]),
            "pair_at": at, "probe": self._probe(key, piece[at : at + 2]),
        }

    def _find(self, key: bytes, needle: dict[str, Any], text: str, pairs: dict[str, int]) -> list[int]:
        """Every place where the piece begins, letter for letter. `pairs`: the pairs of characters in the text and their byte."""
        size, last = needle["length"], len(text) - needle["length"]
        if last < 0 or size == 0:
            return []
        if size == 1:
            chars = [c for c in set(text) if self._hash(key, "all", c) == needle["hash"]]
            return [i for i, c in enumerate(text) if c in chars]
        if not pairs:
            pairs.update((p, self._probe(key, p)) for p in set(map(str.__add__, text, text[1:])))
        found, tried, at = [], 0, needle["pair_at"]
        for pair in [p for p, byte in pairs.items() if byte == needle["probe"]]:
            i = text.find(pair, at) - at
            while 0 <= i <= last:
                tried += 1
                if tried > MOST_CANDIDATES:
                    raise ValueError("there are too many places to look at")
                if size <= HEAD or self._hash(key, "head", text[i : i + HEAD]) == needle["head"]:
                    if self._hash(key, "all", text[i : i + size]) == needle["hash"]:
                        found.append(i)
                i = text.find(pair, i + at + 1) - at
        return sorted(found)

    def _row(self, key: bytes, path: str, text: str, places: list[int], size: int, by: str, at: float) -> dict[str, Any]:
        """The row of a cut of `size` characters that stands at these places of this text."""
        if len(places) > MOST_PLACES:
            raise CutRefused(f"The passage stands there {len(places)} times. That is too often to keep it out. Take it out of the file itself")
        often = collections.Counter(map(str.__add__, text, text[1:]))
        known: dict[str, dict[str, Any]] = {}

        def side(piece: str) -> dict[str, Any]:
            if piece not in known:
                known[piece] = {"length": len(piece), "hash": self._hash(key, "all", piece), "count": len(_all(text, piece)) if piece else 0}
            return known[piece]

        rows = [[side(text[max(0, i - SIDE) : i]), side(text[i + size : i + size + SIDE])] for i in places]
        return {
            "id": f"cut_{secrets.token_hex(6)}", "path": path, "by": by, "at": at,
            **self._needle(key, text[places[0] : places[0] + size], often),
            "places": sorted(rows, key=json.dumps),
            "lines": "".join(self._lines(key, text)),
            "letters": min(TELLING, sum(map(str.isalnum, text[places[0] : places[0] + size]))), "file": self._file_id(path),
            "at_lines": sorted({(text.count("\n", 0, i), text.count("\n", 0, i + size - 1) + 1) for i in places}),
        }

    def _follow(self, key: bytes, row: dict[str, Any], text: str, at: list[int], lines: list[str]) -> Optional[tuple[list[tuple[int, int]], dict[str, Any]]]:
        """Where a cut stands in an edited file, and what to tell of it. None: that cannot be said."""
        kept = row.get("lines") or ""
        old = [kept[i : i + MARK] for i in range(0, len(kept), MARK)]
        if not lines:
            lines += self._lines(key, text)
        begins = [0]
        for x in text.split("\n"):
            begins.append(begins[-1] + len(x) + 1)
        begins[-1] = len(text) + 1
        size, places, told = row["length"], [tuple(p) for p in row.get("at_lines") or ()], set()
        with self._lock:
            rest = [r for r in self._rows if r["path"] == row["path"] and r["id"] != row["id"]]
        out = {i for r in rest if r.get("lines") == kept for x, y in r["at_lines"] for i in range(x, y)}
        others = collections.Counter(  # of cuts that were made when the file was another one
            r["lines"][i * MARK : (i + 1) * MARK] for r in rest if r.get("lines") != kept for x, y in r.get("at_lines") or () for i in range(x, y))
        found = follow(old, places, lines, out, others)
        if found is None:
            return None
        spans = [(i, i + size) for i in at if size >= SHORT]
        for (first, last), (x, y) in zip(places, found[0]):
            if x == y:
                continue
            a, b = begins[x], begins[y] - 1
            exact = [i for i in at if a <= i and i + size <= b]
            if len(exact) == 1 and lines[x:y] == old[first:last]:
                spans.append((exact[0], exact[0] + size))
            else:
                spans.append((a, b))
                told |= set(range(x, y))
        spans += [(begins[k], begins[k + 1] - 1) for k in found[1]]
        told |= set(found[1])
        was = {v for first, last in row.get("at_lines") or () for v in old[first:last]}
        count = sum(last - first for first, last in row.get("at_lines") or ())
        return spans, {
            "id": row["id"], "first": min(told) + 1 if told else 0, "lines": len(told), "changed": sum(lines[k] not in was for k in told),
            "extra": max(0, len(told) - count), "gone": not spans,
        }

    def _line_came_again(self, key: bytes, row: dict[str, Any], text: str, lines: list[str]) -> bool:
        kept = row.get("lines") or ""
        cut = {kept[i * MARK : (i + 1) * MARK] for x, y in row.get("at_lines") or () for i in range(x, y)}
        if not lines:
            lines += self._lines(key, text)
        return any(v[0] != "." and lines.count(v) > sum(kept[i : i + MARK] == v for i in range(0, len(kept), MARK)) for v in cut)

    # --- a file with a cut that has another name now ---

    def _file_id(self, path: str) -> list[int]:
        try:
            st = self._files(path).stat()  # type: ignore[misc]
            return [st.st_dev, st.st_ino]
        except (OSError, TypeError, ValueError):
            return []

    def meet(self, path: str, text: Optional[str] = None) -> bool:
        """A file that nobody cut anything out of: does it come from one with a cut, renamed, moved or copied outside Studio?
        Then its cuts go along. `text` None: it is read here. A file that has not changed since the cut is not looked at."""
        with self._lock:
            rows, key = self._rows, self._key
            if self._files is None or not rows or path.startswith("note:"):
                return False
            mine = {r["hash"] for r in rows if r["path"] == path}
            rows = [r for r in rows if r["hash"] not in mine and path not in r.get("not_in", ()) and r.get("lines")]
        if not rows:
            return False
        try:
            st = self._files(path).stat()
        except (OSError, ValueError):
            return False
        gone = {p for p in {r["path"] for r in rows} if not p.startswith("note:") and not self._files(p).exists()}
        seen = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, self.version, tuple(sorted(gone)))
        if self._met.get(path) == seen:
            return False
        rows = [r for r in rows if st.st_ctime > r["at"] - .05 or r.get("file") == [st.st_dev, st.st_ino]]
        new: list[dict[str, Any]] = []
        if rows:
            text = on_disk(self._files(path)) if text is None else text
            here: Optional[set[str]] = None
            pairs: dict[str, int] = {}
            for r in rows:
                places = self._find(key, r, text, pairs) if r["letters"] >= TELLING else []
                if not places and r["path"] not in gone:
                    continue
                if here is None:
                    here = {v for v in self._lines(key, text) if v[0] == "+"}
                old = {v for i in range(0, len(r["lines"]), MARK) if (v := r["lines"][i : i + MARK])[0] == "+"}
                share = len(old & here) / max(1, len(old))
                go = {"id": f"cut_{secrets.token_hex(6)}", "path": path, "from": r["path"], "file": [st.st_dev, st.st_ino]}
                if r["path"] in gone and share >= RENAMED and len(old & here) >= SURE:
                    new.append({**r, **go})  # with what is known of the old file, so it also follows an edit
                elif places:
                    beside = {(s["length"], s["hash"]) for place in r["places"] for s in place if s["length"] == SIDE}
                    n = r["length"]
                    near = any((len(p), self._hash(key, "all", p)) in beside for i in places for p in (text[max(0, i - SIDE) : i], text[i + n : i + n + SIDE]))
                    if near or share >= ALIKE:  # the passage alone is no sign: it may be a line that many files have
                        new.append({**self._row(key, path, text, places, n, r["by"], r["at"]), **go, "not_in": list(r.get("not_in", ()))})
        if new:
            def change(rows: list[dict[str, Any]], _: bytes) -> None:
                have = {(r["path"], r["hash"]) for r in rows}
                for r in new:
                    if (path, r["hash"]) not in have:
                        have.add((path, r["hash"]))
                        rows.append(r)
            self._change(change)
        else:
            self._met[path] = seen
        return bool(new)

    def _fits(self, key: bytes, row: dict[str, Any], text: str, pairs: dict[str, int]) -> tuple[list[int], str, list[int]]:
        """Where to cut, or why not, and where the passage stands."""
        size = row["length"]
        at = self._find(key, row, text, pairs)
        if not at:
            return [], "the place of a passage that was cut out cannot be found any more", at
        if size >= SHORT and len(at) != len(row["places"]):
            return [], f"a passage that was cut out stands there {len(at)} times, at the cut it was {len(row['places'])}", at
        hashes: dict[str, str] = {}

        def sides(i: int) -> tuple[Any, ...]:
            two = text[max(0, i - SIDE) : i], text[i + size : i + size + SIDE]
            return tuple((len(p), hashes.setdefault(p, self._hash(key, "all", p))) for p in two)

        want = collections.Counter(tuple((s["length"], s["hash"]) for s in place) for place in row["places"])
        here = [i for i in at if sides(i) in want]
        if (len(here) != 1) if size < SHORT else (collections.Counter(map(sides, at)) != want):
            return [], "a passage that was cut out is there, but the text beside it has changed", at
        beside = {p for i in here for p in (text[max(0, i - SIDE) : i], text[i + size : i + size + SIDE]) if p}
        count = {s["hash"]: s["count"] for place in row["places"] for s in place}
        for p in beside:  # these are the characters of then, so they can be counted as they are
            if len(_all(text, p)) != count[hashes[p]]:
                return [], "a passage that was cut out is there, but the text beside it stands in the file more or less often than before", at
        return here, "", at

    # --- the list ---

    def paths(self) -> set[str]:
        self.look()
        with self._lock:
            return {r["path"] for r in self._rows}

    def renamed(self, old: str, new: str) -> None:
        """It is known that this is the same file (else see `meet`), so its cuts go along whatever its text is."""
        def change(rows: list[dict[str, Any]], _: bytes) -> None:
            for r in rows:
                if r["path"] == old:
                    r["path"] = new
        if old != new and old in self.paths():
            self._change(change)

    def of(self, path: str) -> list[dict[str, Any]]:
        """The cuts of a file as the page may show them."""
        self.look()
        with self._lock:
            return [{k: r[k] for k in ("id", "path", "length", "by", "at")} for r in self._rows if r["path"] == path]

    def add(
        self, path: str, text: str, start: int, end: int, by: str = "human", instead_of: Optional[str] = None,
    ) -> dict[str, Any]:
        """Note that text[start:end] of this file was cut out. `text` is the whole file. Exact copies go too, unless short.

        Raises CutRefused, and notes nothing, when the cut would not be found again in this very text.
        """
        passage = text[start:end]
        if not passage.strip():
            raise CutRefused("There is nothing but blanks in that passage")
        places = _all(text, passage)
        here = [start] if len(passage) < SHORT else places

        def change(rows: list[dict[str, Any]], key: bytes) -> dict[str, Any]:
            if instead_of is not None and instead_of not in {r["id"] for r in rows}:
                raise KeyError(instead_of)
            row = self._row(key, path, text, here, end - start, by, round(time.time(), 3))
            try:
                fits = self._fits(key, row, text, {})[0]
            except ValueError as e:
                raise CutRefused(f"Studio could not find this passage again: {e}. Mark more of the text around it") from e
            if fits != here:
                raise CutRefused("The same text with the same text around it stands there more than once. Mark more of it")
            same = [r for r in rows if r["path"] == path and (r["hash"], r["places"]) == (row["hash"], row["places"])]
            if not same:
                rows.append(row)
            rows[:] = [r for r in rows if r["id"] != instead_of or r in same]
            return {"id": (same[0] if same else row)["id"], "new": not same, "copies_cut": len(here) - 1, "copies_left": len(places) - len(here)}
        return self._change(change)

    def rehome(
        self, homes: dict[str, str],
        pieces: Iterable[tuple[str, str, dict[str, tuple[int, int, int]], dict[str, list[tuple[int, int]]]]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Files were split or put together. Every cut goes along, in one write. Returns the rows as they were, by file.

        `homes`: every file concerned, with its new text (a file that is gone: ""). `pieces`: old file, its text, which
        stretch of it stands where in which new file: {new file: (from, to, place there)}, and which stretches were taken
        over into a new file in other words: {new file: [(from, to)]}. Where a cut cannot be followed, the new file asks.
        """
        pieces = list(pieces)

        def change(rows: list[dict[str, Any]], key: bytes) -> dict[str, list[dict[str, Any]]]:
            before = {p: [dict(r) for r in rows if r["path"] == p] for p in homes}
            now: dict[tuple[str, str], dict[str, Any]] = {}

            def put(new: str, row: dict[str, Any]) -> None:
                now.setdefault((new, row["hash"] + json.dumps(row["places"])), row)

            def note(r: dict[str, Any], new: str, x: int, passage: str) -> bool:
                """The passage stands at x in the new file, and wherever else a cut made there now would find it."""
                text, size = homes[new], len(passage)
                if text[x : x + size] != passage or not passage.strip():
                    return not passage.strip()
                try:
                    put(new, self._row(key, new, text, [x] if size < SHORT else _all(text, passage), size, r["by"], r["at"]))
                except CutRefused:
                    return False
                return True

            for path, text, stretches, copied in pieces:
                for r in before.get(path, []):
                    size = r["length"]
                    try:
                        at = self._fits(key, r, text, {})[0]
                    except ValueError:
                        at = []
                    asks = set() if at else set(stretches)
                    followed = False
                    for new, (a, b, to) in stretches.items():
                        for i in at:
                            x, y = max(i, a), min(i + size, b)
                            if x < y:
                                followed = True
                                if not note(r, new, x - a + to, text[x:y]):
                                    asks.add(new)
                            if any(i < d and i + size > c for c, d in copied.get(new, [])):
                                x = homes[new].find(text[i : i + size])
                                if size < SHORT or x < 0 or not note(r, new, x, text[i : i + size]):
                                    asks.add(new)
                    if at and not followed:  # it stood in what is in none of the new files as it was
                        for new in stretches:
                            x = homes[new].find(text[at[0] : at[0] + size])
                            if size < SHORT or x < 0 or not note(r, new, x, text[at[0] : at[0] + size]):
                                asks.add(new)
                    for new in asks:
                        put(new, {**r, "path": new, "id": f"cut_{secrets.token_hex(6)}"})
            rows[:] = [r for r in rows if r["path"] not in {path for path, *_ in pieces}] + list(now.values())
            return before
        return self._change(change)

    def put_rows(self, rows_by_path: dict[str, list[dict[str, Any]]]) -> None:
        """These and no others are the cuts of these files."""
        def change(rows: list[dict[str, Any]], key: bytes) -> None:
            rows[:] = [r for r in rows if r["path"] not in rows_by_path] + [r for rs in rows_by_path.values() for r in rs]
        self._change(change)

    def adopt(self, other: "CutList") -> None:
        """Take over the cuts of another folder of which this one is a copy, also those that came since the last time.

        If the other list is damaged now, what was taken over before still counts. Without that this one counts as damaged.
        """
        other.look()
        with other._lock:
            rows, key, damage = [dict(r) for r in other._rows], other._key, other.damage
        with self._lock:
            if damage:
                if not self._key:
                    self._expected = lambda: True
                    self.look(again=True)
                return
            new = [r for r in rows if r["id"] not in self._taken]
            if new and self._key != key:  # the first time, or all cuts were ended there and new ones made
                self.start_afresh()
                if self._folder and self._path and self._key_path:
                    self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                    self._write(self._key_path, key)
                    self._write(self._path, json.dumps({"version": 1, "cuts": [], "seal": self._seal([], key)}).encode())
                self._key = key
            if new:
                self._change(lambda mine, _: mine.extend(new))
                self._taken |= {r["id"] for r in new}
            here, mine = {repr(r["at"]) for r in self._rows}, self.repeated()
            if any(at in here and (at not in mine or some - mine[at]) for at, some in other.repeated().items()):
                self.note_repeated(other.repeated())

    def drop(self, ids: Iterable[str]) -> list[str]:
        """Take cuts back. Returns their files. Callers make sure that it is the person who asks."""
        gone = set(ids)

        def change(rows: list[dict[str, Any]], key: bytes) -> list[str]:
            files = sorted({r["path"] for r in rows if r["id"] in gone})
            back = {(r["path"], r["hash"]) for r in rows if r["id"] in gone}
            for r in rows:  # the person wants it to be read there, so the same cut of another file does not come along again
                if more := {p for p, h in back if h == r["hash"] and p != r["path"]} - set(r.get("not_in", ())):
                    r["not_in"] = [*r.get("not_in", ()), *sorted(more)]
            rows[:] = [r for r in rows if r["id"] not in gone]
            return files
        files = self._change(change) if gone else []
        if self.repeated().keys() - {repr(r["at"]) for r in self._rows}:
            self.note_repeated({})  # what is kept of answers goes with the cut
        return files

    def empty(self) -> bool:
        """Nothing is cut out of any file. This is asked first: nearly every project is like that."""
        self.look()
        return not self._rows and self.damage is None

    def touches(self, path: str) -> bool:
        """Whether this file cannot simply be read: it has cuts, or nobody knows."""
        if path in self.paths() or self.damage is not None:
            return True
        try:
            return self.meet(path)
        except (OSError, RuntimeError, ValueError):  # it cannot be read or noted: then `apply` says so
            return True

    def ids(self) -> dict[str, str]:
        self.look()
        with self._lock:
            return {r["id"]: r["path"] for r in self._rows}

    def made(self) -> list[tuple[str, str]]:
        """(when it was made, file) of each cut. A cut that goes along to another name or a copy of the file keeps its moment, not its number."""
        self.look()
        with self._lock:
            return [(repr(r["at"]), r["path"]) for r in self._rows]

    def passages(self, path: str, text: Optional[str] = None, but: Collection[str] = ()) -> dict[str, str]:
        """{when it was made: the text that was cut out} of the cuts that still fit this file letter for letter. To compare with, not to show.
        `text`: that of the file, if it is at hand. `but`: cuts that the caller has already."""
        found: dict[str, str] = {}
        with self._lock:
            rows, key = [r for r in self._rows if r["path"] == path and repr(r["at"]) not in but], self._key
        with contextlib.suppress(OSError, TypeError, ValueError):
            text, pairs = on_disk(self._files(path)) if text is None else text, {}  # type: ignore[misc]
            for r in rows:
                if at := self._fits(key, r, text, pairs)[0]:
                    found[repr(r["at"])] = text[at[0] : at[0] + r["length"]]
        return found

    # --- sentences of kept answers that repeat what was cut out (`cut_answers`) ---

    def in_force(self) -> dict[str, list[str]]:
        """{when it was made: its files} of the cuts that the person has not let in again for the file as it was then."""
        self.look()
        found: dict[str, list[str]] = {}
        with self._lock:
            for r in self._rows:
                if "allowed" not in r:
                    found.setdefault(repr(r["at"]), []).append(r["path"])
        return found

    def sentence(self, text: str) -> str:
        """What is kept of a sentence. Blanks and capitals make no other one of it."""
        return self._hash(self._key, "said", " ".join(text.casefold().split()))[:16]

    def repeated(self) -> dict[str, frozenset[str]]:
        """{when a cut was made: the sentences of kept answers that repeat it}, as `sentence` gives them. A cut that is not named here was never
        compared with the answers. The file stands beside the list, which is read and sealed as a whole. If it is damaged, nothing was compared."""
        with self._lock:
            now = self._stat(self._said_path) if self._said_path else self._said[0]
            if now != self._said[0]:
                found: dict[str, frozenset[str]] = {}
                with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                    found = {str(at): frozenset(map(str, some)) for at, some in json.loads(self._said_path.read_bytes()).items()} if now else {}  # type: ignore[union-attr]
                self._said = now, found
            return self._said[1]

    def note_repeated(self, new: Mapping[str, Iterable[str]]) -> None:
        """Add these. Those of cuts that are gone leave. That it cannot be written stops nothing: then it is known here until KVDeck ends."""
        fd = None
        with self._lock:
            try:
                if self._folder and fcntl is not None:
                    fd = os.open(self._folder / "lock", os.O_RDWR | os.O_CREAT, 0o600)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                was, there = self.repeated(), {repr(r["at"]) for r in self._rows}
                now = {at: was.get(at, frozenset()).union(new.get(at, ())) for at in (*was, *new) if at in there}
                self._said = self._said[0], now
                if self._said_path:
                    self._write(self._said_path, json.dumps({at: sorted(some) for at, some in now.items()}).encode())
                    self._said = self._stat(self._said_path), now
            except OSError:
                pass
            finally:
                if fd is not None:
                    os.close(fd)

    def let_in(self, path: str, text: str, cut: str = "") -> None:
        """The person saw this text of the file and wants it loaded although this cut does not fit. Only this text, and only
        this cut: others are asked about on their own. Nothing is looked for here. While the list is damaged: any cut."""
        self.look()
        if self.damage:
            with self._lock:
                self._let_in.add(hashlib.sha256(_bytes(f"{path}\0{text}")).hexdigest())
                self.version += 1
            return

        def change(rows: list[dict[str, Any]], key: bytes) -> None:
            mine = [r for r in rows if r["path"] == path and r["id"] == cut]
            if not mine:
                raise KeyError(cut)
            mine[0]["allowed"] = self._hash(key, "file", text)
        self._change(change)

    # --- what is left of a file ---

    def apply(self, path: str, text: str) -> AfterCuts:
        """The whole file as it is on disk without what was cut out of it. Raises CutUnclear when that is not certain."""
        self.look()
        if self.damage:
            if hashlib.sha256(_bytes(f"{path}\0{text}")).hexdigest() in self._let_in:
                return AfterCuts(text)
            raise CutUnclear(path, f"{self.damage}, so nobody knows what was cut out of which file")
        try:
            self.meet(path, text)
            spans, unclear, followed = self._places(path, text)
        except Exception as e:
            raise CutUnclear(path, f"looking for what was cut out of it failed ({e or type(e).__name__})") from e
        if unclear:
            raise CutUnclear(path, "; ".join(f["what"] for f in unclear), unclear)
        gaps = merged(spans)
        out, at = [], 0
        for a, b in gaps:
            out += [text[at:a], marker(b - a)]
            at = b
        return AfterCuts("".join([*out, text[at:]]), gaps, tuple(followed))

    def _places(self, path: str, text: str) -> tuple[list[tuple[int, int]], list[dict[str, Any]], list[dict[str, Any]]]:
        """The stretches to cut, what is known of the cuts that do not fit, and which ones followed an edit. Works outside the lock."""
        with self._lock:
            rows, key = [r for r in self._rows if r["path"] == path], self._key
        spans, unclear, followed, lines, pairs = [], [], [], [], {}  # type: ignore[var-annotated]
        whole = self._hash(key, "file", text) if any("allowed" in r for r in rows) else None
        for r in rows:
            if whole is not None and r.get("allowed") == whole:
                continue
            try:
                here, what, at = self._fits(key, r, text, pairs)
            except Exception as e:
                here, what, at = [], f"looking for a passage that was cut out failed ({e or type(e).__name__})", []
            if here and r["length"] < SHORT and self._line_came_again(key, r, text, lines):
                here = []
            moved = None if here else self._follow(key, r, text, at, lines)
            if here:
                spans += [(i, i + r["length"]) for i in here]
            elif moved:
                spans += [(a, b) for a, b in moved[0] if b > a]
                followed.append(moved[1])
            else:
                stands = [text.count("\n", 0, i) + 1 for i in at[:20]]
                unclear.append({"id": r["id"], "what": what, "lines": stands, "by": r["by"], "at": r["at"]})
        return spans, unclear, followed
