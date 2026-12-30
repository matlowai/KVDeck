"""What stands before a brick when it is compiled, and the memory of it.

The stored values of a brick depend on the text in front of it (its "front"). Two bricks compiled behind the same
front claim the same place and hide each other, so by default a new brick is compiled behind the files that are already
mounted, and behind some that have left if the server read their text last (`READ_FRONTS`). A brick keeps its front when
it is moved, taken out or put back: it is still the same brick.

`RECIPES` is the only place that decides which text a front holds.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

EDIT_KEEPS_FRONT = True  # an edited or swapped-in brick uses the front of the brick it replaces, which was read before
# Two bricks that never read each other, but stand behind different fronts, are left as they are, unless they are alike
# (SHARED_WORDS). For real settings that cost nothing: 20 of 700 answers took another file's value, plain text 20. With one line
# of the same name in every file it was 48 of 1,392 against 5, and 11 of 1,709 against 4 with the text of the asked file along.
# To store them all again did not help on 41 new decks: 27 mix-ups against 31, of 2,409 (December 30, 2026).
MOST_TEXTS = 1024
REPAIR_SAME_FRONT = True  # a brick put back beside one with the very same front is compiled again, or they hide each other
MAX_FRONT_CHANGES = 3  # so many edits or removals of files in a front, then the brick is compiled again when idle
IDLE_SECONDS = 20.0
# From this share of their lines on, two files are alike, and one edited line that both had sends the later one back to the
# compiler. Asked in decks of real files: the old line was quoted between files with a fifth to a third of their lines in common.
ALIKE = 1 / 5
REPAIR_STRANGERS = True  # two files that are much alike and never read each other: the later one is compiled again
STRANGERS_ALIKE = 1 / 20  # much alike: with so many equal lines, and up from 7 in 100, answers mixed the two up or missed one
REPAIR_SHARED = True  # a brick is compiled again when a file that shares wording with it has left; False: it stays as it is
SHARED_WORDS = 16  # so many equal words in a row count as shared wording; harm was measured from 24 on
KEEP_VERSIONS = 2  # versions of one brick, each behind another front; the first one is found again when a file comes back
KEEP_SPARES, KEEP_TAKEN_OUT = 64, 8  # with the setting `keep_taken_out` on "few": so many second versions and taken-out bricks stay, the last ones
OLD_LINES_SECONDS = 5.0  # after the last change or answer, so that saving again and again compiles nothing
REPAIR_SECONDS = 1.0  # after the last change, so that a row of changes is repaired once
# A question takes files that wait for a repair along as plain text, and they are repaired in the quiet time after the answer: the first
# word came 3 seconds sooner that way, with as many right answers. If this many questions in a row left no quiet time, the next one
# repairs first, for so many seconds. Otherwise the text grows with every edit, and is read again and again.
QUESTIONS_IN_A_ROW, WAIT_SECONDS = 5, 2.0
MAX_REPAIRS, REPAIR_WINDOW = 4, 600.0  # so many repairs of a brick in so many seconds, then plain text until it rests
# An edited file can be compiled behind a few lines more: which other loaded files still hold the line that it has lost (`_noted`)
NOTE = "note:"  # begins the id of such a piece, "note:" and the id of the quoted brick

# Where a new file is stored has a price: everything in its front that the server has not just read is read again, 20 to 25 seconds in
# a deck of 450,000 tokens. This does not change where a file stands in the deck or in the answer's text.
# A new file goes behind the text the server read last, even if some files of it have left since. That text counts up to the first
# file that has changed, or has left and shares wording with the new one; what is loaded and missing in it is put behind it. In decks of
# 14 projects exact facts were read as well as behind the loaded files in the order of the deck: 96.9 and 97.0 of 100 right.
READ_FRONTS = True
# So much text of files that have left may stand in such a front, for every character of loaded files. Above about a third next to
# nothing was tested, and the one weak place, perhaps chance, lay nearest to it: new files in decks of 150,000 tokens after 20 files
# had left. Beyond the limit the front ends earlier, and the loaded files behind that place are read once more.
MOST_LEFT = 0.35
MOST_CHAINS = 64  # so many earlier texts are looked at, the longest ones

# With `store_behind` on, a file goes behind the stored pieces of the others as soon as a file in its front has changed or left. The
# server joins these pieces as for a question, and reads the new file only. As long as its front is whole, the file goes behind that text.
# - Only pieces that have not read an old line, nor through others: it would come along. So the files behind an old line are stored
#   again from the front of the chain to its end.
# - An edited file that has lost its front is stored last, or it would stand behind a few files only: lists over many files were less
#   often right with such short fronts. The first question gets it as text. If the next one comes before all is done, the file is stored
#   behind what is good by then (`rec["early"]`), so that its text is not sent again and again. For an agent at work, which has no quiet
#   time and whose opening message must stay as it is, that is done at once.
# - A piece that has read files which this reader may not see is never used, however far back it read them (`rec["read"]`).
# - A piece behind pieces, which were stored behind pieces themselves, gets no deeper than MOST_DEEP (`too_deep`).
# Behind text a file is read as in one long prompt, behind pieces nearly so. While the server still has the text, that costs nothing, so
# pieces would save nothing. Only the server knows it, and a newer Flare says it (`text_kept`). Then, although the setting is on,
# - an edited file goes behind the very text it had in front, as with `off`, and has its turn later as above,
# - a renewed one goes behind the text of the files whose pieces it would stand behind; not if some text of this deck had gone when a
#   question was last planned (`let_go`): then this one would soon be gone too, and an edit in it would read it all again.
# Such a file is marked (`rec["exact"]`). If its text has gone by the time it is edited itself, it goes behind pieces, where it would have been.
STORE_BEHIND = "store_behind"  # the setting
# Asked of the model: 384 questions in eight real projects, about files up to a little more than 20 deep. Right answers did not get fewer
# with the depth. So this is how far it was looked at, not where it begins to do harm. A file behind text has the depth 0.
MOST_DEEP = 20

MOST_REFUSALS = 3  # so often in a row the server may have no room to join pieces in the quiet time. Then it is behind text until the deck changes

MAP_ID = "t0_repo_anchor"
PRIMER_ID = "primer"  # a fixed public text, holds nothing of the workspace

try:
    import fcntl
except ImportError:  # no file locks here: fronts are kept in memory only
    fcntl = None  # type: ignore[assignment]

Recipe = Callable[[str, Sequence[str], str], str]


def chain(slot0: str, files_in_front: Sequence[str], this_file: str) -> str:
    """Slot 0 and every file mounted before this one, as in one long prompt."""
    return slot0 + "".join(files_in_front)


def behind_slot0(slot0: str, files_in_front: Sequence[str], this_file: str) -> str:
    """Up to December 22: every file right behind slot 0. For tests only, such bricks hide each other."""
    return slot0


RECIPES: dict[str, Recipe] = {"chain": chain, "behind_slot0": behind_slot0}
RECIPE = "chain"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


class LateText:
    """The text of a front, put together when somebody needs it, and its hash, which is worked out once for the same pieces.

    A front holds all files before its own. Those of 400 files of 4 KB make 340 MB, and nearly always the hash is enough.
    """

    __slots__ = ("_make", "sha")

    def __init__(self, make: Callable[[], str], known: dict[tuple[str, ...], str], pieces: tuple[str, ...]) -> None:
        self._make = make
        found = known.get(pieces)
        if found is None:
            if len(known) >= 8192:
                known.clear()
            found = known[pieces] = sha(make())
        self.sha = found

    def __str__(self) -> str:
        return self._make()


class JoinedFront:
    """Stored pieces that a brick is compiled behind. `sha` names them and everything that they were compiled behind themselves, so
    the same files as text have another one. `handles` are their names on the server, filled in right before the brick is stored."""

    __slots__ = ("sha", "ids", "fronts", "mode", "handles")

    def __init__(self, rec: Mapping[str, Any]) -> None:
        self.sha, self.mode, self.handles = str(rec["front"]), str(rec["mode"]), None  # type: Optional[list[str]]
        self.ids, self.fronts = [str(p["id"]) for p in rec["files"]], [str(f) for f in rec["joined"]]


def joined_name(rec: Mapping[str, Any]) -> str:
    pieces = [[p["id"], p["sha"], front] for p, front in zip(rec["files"], rec["joined"])]
    return sha(json.dumps(["joined", rec["mode"], rec["slot0"]["sha"], pieces]))


Front = str | LateText | JoinedFront

_FILLER = re.compile(r"\n#(?: x)*\n\Z")  # written by HeliosAdapter.whole_pages
_COMMENT = re.compile(r"\s*(?:#|//|/\*|<!--)")
_COMMENT_GOES_ON = re.compile(r"\s*(?:#|//|/?\*|<!--)")
_LICENCE = re.compile(r"licen[cs]e|copyright|spdx", re.I)
_IMPORTS = re.compile(
    r"^[ \t]*import\s*(?:type\s*)?[\w*, \t]*\{[^}]*\}\s*from\s*[\"'][^\"'\n]+[\"'];?"
    r"|^[ \t]*(?:from[ \t]+[\w.]+[ \t]+import[ \t]+(?:\([^)]*\)|[^\n]*)|import[ \t][^\n]*|#include[^\n]*"
    r"|(?:const|let|var)[^\n=]*=[ \t]*require\([^\n]*)",
    re.M,
)


_SAYS_NOTHING = re.compile(
    r"\W*(?:else|try|finally|pass|break|continue|do|then|fi|done|begin|end|default|return(?: (?:None|True|False|null|true|false|self|0|1))?)\W*"
)


def own_words(text: str, licence: bool = False) -> list[str]:
    """The words that count as wording of this file: not its title, the filler or imports, nor a licence at the top
    unless asked for."""
    text = _FILLER.sub("\n", text)
    lines = text.split("\n")
    if lines[0].startswith("### "):
        lines = lines[1:]
    kept, i = [], 0
    while i < len(lines):
        j = i
        while i < 60 and j < len(lines) and (_COMMENT if j == i else _COMMENT_GOES_ON).match(lines[j]):
            j += 1
        if j == i:
            j += 1
        elif not licence and _LICENCE.search("\n".join(lines[i:j])):
            i = j
            continue
        kept += lines[i:j]
        i = j
    return _IMPORTS.sub("", "\n".join(kept)).split()


def word_runs(text: str) -> tuple[frozenset[int], frozenset[int]]:
    """Runs of words of a text: those of its own wording, and those that take in its licence."""
    own, every = (
        frozenset(hash(tuple(words[i : i + SHARED_WORDS])) for i in range(len(words) - SHARED_WORDS + 1))
        for words in (own_words(text), own_words(text, licence=True))
    )
    return own, every - own


def all_lines(text: str) -> frozenset[int]:
    """The lines of a text without spaces at both ends, imports and licence too, but not brackets, "else:" and the like."""
    lines = (line.strip() for line in _FILLER.sub("\n", text).split("\n"))
    return frozenset(hash(line) for line in lines if re.search(r"[^\W_]", line) and not _SAYS_NOTHING.fullmatch(line))


def is_private(brick: Mapping[str, Any]) -> bool:
    """Tool results, conversation turns and working notes belong to one conversation: never in a front others can get."""
    return brick.get("tier") == "W0" or brick.get("kind") in ("tool_output", "episode", "working_memory")


def piece_of(brick: Mapping[str, Any], text: str, texts: dict[str, str]) -> dict[str, Any]:
    """A brick as a piece of a front. Its text goes into `texts`."""
    key = sha(text)
    texts[key] = text
    return {
        "id": str(brick["id"]), "sha": key, "file": brick.get("file") or brick.get("source_file"),
        "kind": str(brick.get("kind") or "file"), "tier": brick.get("tier"), "owner": brick.get("thread_id"),
        "tags": list(brick.get("tags") or []), "members": [str(m) for m in brick.get("members") or brick.get("from_files") or []],
    }


def names_in_map(text: str) -> list[str]:
    return re.findall(r"^## (.+)$", text, re.M)


def front_ids(rec: Mapping[str, Any]) -> set[str]:
    return {str(p["id"]) for p in rec["files"]}


def all_read(rec: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    """What stands in this front, and what the pieces in it had read when they were stored."""
    return (rec["slot0"], *rec["files"], *(rec.get("read") or ()))


def depth(rec: Optional[Mapping[str, Any]]) -> int:
    """How many pieces, each stored behind the next one, stand between this brick and text. Behind text: 0."""
    return int((rec or {}).get("generation") or 0)


def storing_order(recs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """These bricks, each after those in its front. Else the one with fewer files in front comes first, then the first one named."""
    out: list[str] = []
    seen: set[str] = set()
    for first in sorted(recs, key=lambda i: len(recs[i]["files"])):
        todo = [(first, False)]
        while todo:
            i, ready = todo.pop()
            if ready:
                out.append(i)
            elif i not in seen:
                seen.add(i)
                todo.append((i, True))
                todo += [(str(p["id"]), False) for p in reversed(recs[i]["files"]) if p["id"] in recs and p["id"] not in seen]
    return out


def copy_of(rec: Mapping[str, Any]) -> dict[str, Any]:
    """A record of its own. Records are plain dicts and lists; copy.deepcopy took a tenth of every sync here."""
    own = lambda v: {k: own(x) for k, x in v.items()} if isinstance(v, dict) else [own(x) for x in v] if isinstance(v, list) else v
    return own(dict(rec))


def same_pieces(rec: Mapping[str, Any]) -> dict[str, Any]:
    """A record of its own that names the same pieces: they are never changed."""
    return {**rec, "files": list(rec["files"])}


def is_note(piece: Mapping[str, Any]) -> bool:
    return str(piece["id"]).startswith(NOTE)


def has_note(rec: Mapping[str, Any]) -> bool:
    return bool(rec["files"]) and is_note(rec["files"][-1])  # notes stand last


def holds(rec: Mapping[str, Any], brick_id: str, files: Iterable[str] = ()) -> bool:
    """True when the front contains text of that brick, or of any of those files under another brick's name."""
    wanted = set(files)
    return any(
        p["id"] in (brick_id, NOTE + brick_id) or bool(wanted & {p.get("file"), *(p.get("members") or [])})
        for p in all_read(rec)
    )


def make_front(
    slot0: Mapping[str, Any],
    files: Sequence[Mapping[str, Any]],
    body: str,
    texts: Mapping[str, str],
    top: Optional[Callable[[str], str]] = None,
) -> tuple[str, dict[str, Any]]:
    """Front text and its record. A piece is {id, file, kind, owner, tags, members, sha}; `texts` maps sha to text.

    `top` ends slot 0 on a whole page. How much that takes depends on the system prompt, so the record keeps slot 0
    without it and only notes that all pieces of this front end on whole pages.
    """
    rec = {"recipe": RECIPE, "slot0": slot0, "files": list(files), "body": sha(body), "changes": 0}
    first, rest = texts[slot0["sha"]], [texts[p["sha"]] for p in files]
    rec["front"] = sha(RECIPES[RECIPE](first, rest, body))
    rec["pages"] = top is not None
    return RECIPES[RECIPE](top(first) if top else first, rest, body), rec


def rest_left(repairs: dict[str, list[float]], brick_id: str) -> float:
    """Seconds until this brick may be compiled again. Files that come and go all the time must not compile for ever.
    `repairs`: when each brick was compiled again, by the running clock."""
    now = time.monotonic()
    done = repairs[brick_id] = [t for t in repairs.get(brick_id, ()) if now - t < REPAIR_WINDOW]
    return 0.0 if len(done) < MAX_REPAIRS else done[-MAX_REPAIRS] + REPAIR_WINDOW - now


def fronts_for_texts(slot0: str, bodies: Sequence[str]) -> list[str]:
    """Fronts for a throwaway group of texts that all have the same readers, such as a scout's files."""
    return [RECIPES[RECIPE](slot0, bodies[:i], body) for i, body in enumerate(bodies)]


class FrontStore:
    """Fronts by brick id, as references to pieces of text that are each kept once.

    On disk it lives beside the taken-out bricks: one JSON file with the references and one file per piece. A piece whose
    text no longer matches its name counts as missing. A missing record or piece costs one compile, nothing else.

    When two servers share a state folder, the first one owns the files. The second neither reads nor writes them, or it
    could bring back a front that the first one was told to forget.
    """

    def __init__(self, path: Optional[Path]) -> None:
        self._lock = threading.RLock()
        self._path = path
        self._owner = self._claim(path) if path else None
        if self._owner is None:
            path = self._path = None
        self._dir = path.with_suffix("") if path else None
        self._texts: dict[str, str] = {}
        self._unwritten: set[str] = set()  # texts that did not get to the disk yet
        self.recs: dict[str, dict[str, Any]] = {}
        self.threads: dict[str, dict[str, dict[str, Any]]] = {}
        self._bodies: dict[str, str] = {}
        self._sums: dict[tuple[str, ...], str] = {}  # hashes of pieces -> hash of the text they make
        self._pieces: dict[str, dict[str, Any]] = {}  # see `_shared`
        self._others: dict[str, str] = {}  # the same of bricks that were taken out
        self.put_off: dict[str, str] = {}  # edited files that go as text until all others are stored again, with the hash of the text
        self.had: dict[str, str] = {}  # the same, once a question has gone out with this text; see `STORE_BEHIND`
        self.let_go = False  # whether the server had let go of some text of these files when a question or a loading was last planned
        self.forgotten = 0  # how often something was forgotten; fronts planned before the last time may not be published
        # Second versions, in memory only: after a restart a file that comes back costs one compile.
        self.older: dict[str, list[dict[str, Any]]] = {}
        self._runs: dict[str, tuple[frozenset[int], frozenset[int]]] = {}  # of texts, by hash; numbers only, no text
        self._lines: dict[str, frozenset[int]] = {}
        self._most_texts = MOST_TEXTS  # in the two above. `plan` makes room for a larger deck, or they are worked out again and again
        self._shares: dict[tuple[str, str], bool] = {}
        self._alike: dict[tuple[str, str], bool] = {}
        self._lost: dict[tuple[str, str], bool] = {}  # old text, new text (by hash) -> the old one has a line that the new one has not
        if path and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.recs = {str(k): v for k, v in raw["bricks"].items() if self._well_formed(v)}
                self.threads = {
                    str(t): {str(k): v for k, v in rows.items() if self._well_formed(v)} for t, rows in raw["threads"].items()
                }
                for rec in (*self.recs.values(), *(r for rows in self.threads.values() for r in rows.values())):
                    rec["slot0"], rec["files"] = self._shared(rec["slot0"]), [self._shared(p) for p in rec["files"]]
                    if rec.get("read"):
                        rec["read"] = [self._shared(p) for p in rec["read"]]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self.recs, self.threads = {}, {}

    @staticmethod
    def _claim(path: Path) -> Optional[int]:
        """An open, locked file while this server owns the saved fronts; the system frees it when the process ends."""
        if fcntl is None:
            return None
        fd = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if fd is not None:
                os.close(fd)
            return None

    def close(self) -> None:
        with self._lock:
            if self._owner is not None:
                os.close(self._owner)
            self._owner = self._path = self._dir = None

    @staticmethod
    def _write(target: Path, data: bytes) -> None:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(data)
            os.replace(tmp, target)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _well_formed(rec: Any) -> bool:
        try:
            pieces = [*all_read(rec)]
            if rec.get("joined") and not (rec["mode"] and len(rec["joined"]) == len(rec["files"]) and all(isinstance(f, str) for f in rec["joined"])):
                return False
            return all(isinstance(p["sha"], str) and re.fullmatch(r"[0-9a-f]{64}", p["sha"]) and p["id"] for p in pieces) and all(
                isinstance(rec[k], str) for k in ("recipe", "front", "body")
            )
        except (TypeError, KeyError):
            return False

    # --- pieces ---

    def _shared(self, piece: Mapping[str, Any]) -> dict[str, Any]:
        """The one object for this piece. Every front names all files before its own, so 400 files are named 80,000 times:
        with one object each, going through them costs next to nothing. A piece is never changed, only replaced."""
        key = json.dumps(piece, sort_keys=True)
        return self._pieces.setdefault(key, piece if type(piece) is dict else dict(piece))

    def pieces(self, brick_ids: Iterable[str], slot0: bool = False) -> list[dict[str, Any]]:
        """What stands in the fronts in use of these bricks, each piece once."""
        found: dict[int, dict[str, Any]] = {}
        with self._lock:
            for rec in filter(None, map(self.recs.get, brick_ids)):
                if slot0:
                    found[id(rec["slot0"])] = rec["slot0"]
                found.update(zip(map(id, rec["files"]), rec["files"]))
                found.update((id(p), p) for p in rec.get("read") or ())
            return list(found.values())

    # --- text pieces ---

    def put(self, text: str) -> str:
        key = sha(text)
        with self._lock:
            if key not in self._texts:
                self._texts[key] = text
                self._store([key])
        return key

    def _store(self, keys: Iterable[str]) -> None:
        """Write these texts to the disk. What does not get there, a full disk say, is written with the next join."""
        with self._lock:
            for key in [k for k in keys if k in self._texts] if self._dir else ():
                try:
                    self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                    target = self._dir / f"{key}.txt"
                    if not target.exists():
                        self._write(target, self._texts[key].encode("utf-8", errors="surrogatepass"))
                    self._unwritten.discard(key)
                except OSError:
                    self._unwritten.add(key)

    def text(self, key: str) -> Optional[str]:
        with self._lock:
            found = self._texts.get(key)
            if found is None and self._dir:
                try:
                    found = (self._dir / f"{key}.txt").read_bytes().decode("utf-8", errors="surrogatepass")
                except (OSError, UnicodeDecodeError):
                    return None
                if sha(found) != key:
                    return None
                self._texts[key] = found
            return found

    # --- shared wording ---

    def runs(self, key: str, text: Optional[str] = None) -> Optional[tuple[frozenset[int], frozenset[int]]]:
        """Runs of words of a text, by its hash. None when the text is not known."""
        with self._lock:
            found = self._runs.get(key)
            if found is None:
                text = self.text(key) if text is None else text
                if text is None:
                    return None
                if len(self._runs) >= self._most_texts:
                    self._runs.clear()
                if len(self._shares) >= 1 << 19:
                    self._shares.clear()
                found = self._runs[key] = word_runs(text)
            return found

    def lines(self, key: str, text: Optional[str] = None) -> Optional[frozenset[int]]:
        """Lines of a text, by its hash. None when the text is not known."""
        with self._lock:
            found = self._lines.get(key)
            if found is None:
                text = self.text(key) if text is None else text
                if text is None:
                    return None
                if len(self._lines) >= self._most_texts:
                    self._lines.clear()
                found = self._lines[key] = all_lines(text)
            return found

    def missing(self, rec: Mapping[str, Any], body: str, joined: Mapping[str, str], texts: Mapping[str, str]) -> list[str]:
        """Files of this front that shared wording with the brick and are gone, or no longer hold that wording.

        The model stores repeated wording as "the same as before", so without that file it cannot be quoted any more.
        `body` is the hash of the brick's text now, `joined` the hashes of all joined bricks by id.
        A licence counts only when no joined file of the front holds it any more. Nearly every file of a project has it,
        so one brick with the full text is enough for all. For other wording that is not enough: in sheets that differ in
        a few words, bricks left as they were lost some of those words.
        An edited file is the harder case: the reader finds the old line in the other bricks and gives it as the new one. So
        between files that are ALIKE a single line is enough, whoever else still has it, and imports and licences count as
        well. In versions of one file that differ every few lines the shared passages are shorter than SHARED_WORDS, and the
        old line was quoted.
        This is a script test for equal words. It does not see wording that was put in other words. After a removal imports
        do not count.
        """
        def runs(key: Optional[str]) -> Optional[tuple[frozenset[int], frozenset[int]]]:
            return self.runs(key, texts.get(key)) if key else (frozenset(), frozenset())

        gone = [p for p in rec["files"] if joined.get(p["id"]) != p["sha"] and not is_note(p)]
        mine = runs(body) if gone else None
        held: Optional[frozenset[int]] = None
        out = []
        for piece in gone:
            theirs, now = runs(piece["sha"]), runs(joined.get(piece["id"]))
            if mine is None or theirs is None or now is None:
                out.append(piece["id"])  # cannot be checked
            elif not mine[0] & theirs[0] <= now[0] | now[1]:
                out.append(piece["id"])
            elif licence := (mine[1] & (theirs[0] | theirs[1])) - now[0] - now[1]:
                if held is None:
                    held = frozenset().union(
                        *(r for p in rec["files"] if joined.get(p["id"]) == p["sha"] for r in runs(p["sha"]) or ())
                    )
                if licence - held:
                    out.append(piece["id"])
            if piece["id"] in joined and piece["id"] not in out:
                one, old, new = (self.lines(key, texts.get(key)) for key in (body, piece["sha"], joined[piece["id"]]))
                if one is None or old is None or new is None:
                    out.append(piece["id"])
                elif (one & old) - new and len(one & old) >= ALIKE * max(len(one), len(old)):
                    out.append(piece["id"])
        return out

    def alike(self, one: str, other: str, texts: Mapping[str, str]) -> bool:
        """Whether two texts, by hash, have so many lines in common that a reader mixes them up. Unknown texts do not count."""
        pair = (one, other) if one < other else (other, one)
        with self._lock:
            found = self._alike.get(pair)
            if found is None:
                a, b = self.lines(one, texts.get(one)), self.lines(other, texts.get(other))
                if a is None or b is None:
                    return False
                if len(self._alike) >= 65536:
                    self._alike.clear()
                found = self._alike[pair] = bool(a and b) and len(a & b) >= STRANGERS_ALIKE * max(len(a), len(b))
            return found

    def shares(self, one: str, other: str, texts: Mapping[str, str]) -> bool:
        """Whether two texts, by hash, have wording in common. Unknown texts count as sharing."""
        with self._lock:
            found = self._shares.get((one, other))
            if found is None:
                a, b = self.runs(one, texts.get(one)), self.runs(other, texts.get(other))
                if a is None or b is None:
                    return True
                found = self._shares[one, other] = not (a[0] | a[1]).isdisjoint(b[0] | b[1])
            return found

    # --- versions ---

    def versions(self, brick_id: str) -> list[dict[str, Any]]:
        """The front in use, then the ones used before."""
        with self._lock:
            return [r for r in (self.recs.get(brick_id), *self.older.get(brick_id, ())) if r is not None]

    def _set(self, brick_id: str, rec: Mapping[str, Any]) -> None:
        """Use this front from now on and keep the one it replaces."""
        same = lambda r: r.get("joined") == rec.get("joined") and (
            r["files"] == rec["files"] and r["slot0"] == rec["slot0"] or [p["sha"] for p in (r["slot0"], *r["files"])] == [p["sha"] for p in (rec["slot0"], *rec["files"])]
        )
        rest = [r for r in self.versions(brick_id) if not same(r) and not has_note(r)] if REPAIR_SHARED else []
        self.recs[brick_id] = same_pieces(rec)
        self.older[brick_id] = rest[: KEEP_VERSIONS - 1]
        if not self.older[brick_id]:
            del self.older[brick_id]

    def drop_version(self, brick_id: str, front: str) -> None:
        """Forget one front of a brick, because it holds text that may not be seen any more."""
        with self._lock:
            if (self.recs.get(brick_id) or {}).get("front") == front:
                del self.recs[brick_id]
            kept = [r for r in self.older.pop(brick_id, ()) if r["front"] != front]
            if kept:
                self.older[brick_id] = kept

    # --- fronts ---

    def rebuild(
        self, rec: Mapping[str, Any], body: str, top: Optional[Callable[[str], str]] = None
    ) -> Optional[tuple[LateText | JoinedFront, dict[str, Any]]]:
        """The exact front again, for the same or an edited body.

        None when a piece is gone, the recipe is another one, or the pieces were not made to fill whole pages as now.
        """
        if rec["recipe"] != RECIPE or bool(rec.get("pages")) != (top is not None):
            return None
        if rec.get("joined"):
            return (JoinedFront(rec), {**same_pieces(rec), "body": sha(body)}) if joined_name(rec) == rec["front"] else None
        names = (rec["slot0"]["sha"], *[p["sha"] for p in rec["files"]])
        with self._lock:
            texts = [self._texts.get(n) for n in names]
            if None in texts:  # perhaps on disk
                texts = [self.text(n) for n in names]
        if None in texts:
            return None
        first, rest = texts[0], texts[1:]
        of_body = sha(body)
        text = LateText(functools.partial(RECIPES[RECIPE], first, rest, body), self._sums, (RECIPE, of_body, *names))  # type: ignore[arg-type]
        if rec["body"] == of_body and rec["front"] != text.sha:
            return None
        new = {**same_pieces(rec), "front": text.sha, "body": of_body}
        if top and (whole := top(first)) != first:  # type: ignore[arg-type]
            text = LateText(functools.partial(RECIPES[RECIPE], whole, rest, body), self._sums, (RECIPE, of_body, sha(whole), *names[1:]))
        return text, new

    def has_old_lines(self, rec: Mapping[str, Any], now: Mapping[str, str], texts: Mapping[str, str]) -> bool:
        """Whether this front holds a line that its file does not have any more. `now`: the present text of files, by hash."""
        for p in (*rec["files"], *(rec.get("read") or ())):
            new = now.get(str(p["id"]).removeprefix(NOTE))
            if new is not None and new != p["sha"] and self._has_lost(p["sha"], new, texts):
                return True
        return False

    def _has_lost(self, old: str, new: str, texts: Mapping[str, str]) -> bool:
        """Whether the old text, by hash, has a line that the new one has not. Unknown texts have lost none."""
        if (old, new) not in self._lost:
            old_lines, new_lines = self.lines(old, texts.get(old)), self.lines(new, texts.get(new))
            if old_lines is None or new_lines is None:
                return False
            if len(self._lost) >= 65536:
                self._lost.clear()
            self._lost[old, new] = bool(old_lines - new_lines)
        return self._lost[old, new]

    def old_texts(self, brick_id: str, bodies: Mapping[str, str], texts: Mapping[str, str] = {}) -> set[str]:
        """Earlier texts of this brick, by hash, that still stand in the fronts of joined bricks and have a line it has lost."""
        now = bodies[brick_id]
        return {
            p["sha"] for i in bodies if i != brick_id and i in self.recs for p in all_read(self.recs[i])
            if p["id"] == brick_id and p["sha"] != now and self._has_lost(p["sha"], now, texts)
        }

    def has_notes(self) -> bool:
        with self._lock:
            return any(map(has_note, self.recs.values()))

    def note_is_over(self, brick_id: str, bodies: Mapping[str, str]) -> bool:
        """This brick was compiled behind a note, and no joined brick stands behind its old text any more."""
        rec = self.recs.get(brick_id)
        return rec is not None and has_note(rec) and not self.old_texts(brick_id, bodies)

    def note_is_untrue(self, rec: Mapping[str, Any], joined: Mapping[str, str], texts: Mapping[str, str]) -> bool:
        """Whether a note in this front quotes a brick that is not joined any more, or a line that it has lost since."""
        for p in filter(is_note, rec["files"]):
            quoted = joined.get(str(p["id"]).removeprefix(NOTE))
            if quoted is None or self._has_lost(p["sha"], quoted, texts):
                return True
        return False

    def _noted(
        self, b: Mapping[str, Any], rec: Mapping[str, Any], pieces: Mapping[str, Mapping[str, Any]], texts: Mapping[str, str],
        may_stand: Callable[[Mapping[str, Any]], bool], fit: Callable[[str], str],
    ) -> dict[str, Any]:
        """The front of an edited brick, with a note behind its files: which other joined files still hold a line that it has
        lost, their titles and those lines.

        Bricks behind the old text have read that line in this file. Until they are compiled again the reader takes the file for
        one that still has it, unless the file itself was read as the odd one out. That is so when a file in its front holds the
        line, and then there is no note. On December 22 the lists of who holds which line rose from 136 to 163 of 168 with it.
        The files that show the most lines not shown yet come first. A note is never longer than the file itself, so that an
        edit is read in at most twice its time, however many files hold the line.
        """
        bid, joined = str(b["id"]), {i: str(p["sha"]) for i, p in pieces.items()}
        files = [p for p in rec["files"] if not is_note(p)]
        new = {**same_pieces(rec), "files": files}
        mine = self.lines(joined[bid], texts.get(joined[bid]))
        if mine is None:
            return new
        lost = frozenset().union(*(self.lines(old) or () for old in self.old_texts(bid, joined, texts))) - mine
        lost = lost.difference(*(self.lines(p["sha"], texts.get(p["sha"])) or () for p in files)) if lost else lost
        have = {i: held for i in joined if lost and i != bid and (held := lost & (self.lines(joined[i], texts.get(joined[i])) or frozenset()))}
        length, shown = 0, frozenset()
        while have:
            i = max(have, key=lambda i: len(have[i] - shown))  # the first one of equals, in the order of the deck
            held = have.pop(i)
            if not may_stand(pieces[i]):
                continue
            title, *rest = texts[joined[i]].split("\n")
            text = fit("\n".join([title, *dict.fromkeys(line for line in rest if hash(line.strip()) in held)]) + "\n")
            length += len(text)
            if length > len(texts[joined[bid]]):
                break
            shown |= held
            new["files"].append(self._shared({**pieces[i], "id": NOTE + i, "sha": self.put(text)}))
        return new

    def present(self, bodies: Mapping[str, str]) -> dict[str, str]:
        """The text, by hash, that every file has now: joined, in the deck as plain text, or taken out."""
        return {**self._others, **bodies}

    def due(self, bodies: Mapping[str, str]) -> list[str]:
        """Joined bricks behind a line that has been deleted or changed since."""
        with self._lock:
            now = self.present(bodies)
            return [i for i in bodies if i in self.recs and self.has_old_lines(self.recs[i], now, {})]

    def holding_lost_lines(self, due: Iterable[str], bodies: Mapping[str, str], text_of: Callable[[str], str]) -> set[str]:
        """Of these bricks, those whose own text has a line that a file in their front has lost since: a whole line of the version that
        stands in that front, which the file does not have any more. `text_of` is asked only for texts that are not known here."""
        found = set()
        with self._lock:
            now = self.present(bodies)
            for i in due:
                if i not in self.recs:
                    continue  # a file of its front is hidden by now: it gets another one in any case
                changed = [(p["sha"], new) for p in all_read(self.recs[i]) if not is_note(p) and (new := now.get(p["id"], p["sha"])) != p["sha"]]
                lost = frozenset().union(*((self.lines(old) or frozenset()) - (self.lines(new) or frozenset()) for old, new in changed))
                if not lost:
                    continue
                own = self.lines(bodies[i])
                if own is None and sha(text := text_of(i)) == bodies[i]:  # else it has been edited just now, and is another text
                    own = self.lines(bodies[i], text)
                if own and lost & own:
                    found.add(i)
        return found

    def changed_before(self, due: Iterable[str], bodies: Mapping[str, str]) -> list[str]:
        """The files whose old text stands in front of these bricks."""
        with self._lock:
            now = self.present(bodies)
            return sorted({
                str(p.get("file") or p.get("title") or p["id"]) for i in due if i in self.recs for p in all_read(self.recs[i])
                if not is_note(p) and now.get(p["id"], p["sha"]) != p["sha"] and self._has_lost(p["sha"], now[p["id"]], {})
            })

    def behind_old_lines(self, bodies: Mapping[str, str]) -> list[str]:
        """Joined bricks whose turn it is in the quiet time: the due ones, and then those with a note that has done its work."""
        with self._lock:
            old = self.due(bodies)
            return old + [i for i in bodies if i not in old and self.note_is_over(i, bodies)]  # last: until then the note is of use

    def _drop_old_lines(self, bodies: Mapping[str, str], texts: Mapping[str, str]) -> list[str]:
        """Let go of every front with a deleted line that no joined brick uses: second versions, those of saved
        conversations, and those of bricks that are not joined. Returns the ids of the last ones."""
        now = self.present(bodies)
        old = lambda r: self.has_old_lines(r, now, texts)  # noqa: E731
        found = False
        for i, rows in list(self.older.items()):
            kept = [r for r in rows if not old(r)]
            found |= len(kept) < len(rows)
            self.older[i] = kept
            if not kept:
                del self.older[i]
        for rows in self.threads.values():
            for i in [i for i, r in rows.items() if old(r)]:
                del rows[i]
                found = True
        gone = [i for i, r in self.recs.items() if i not in bodies and old(r)]
        for i in gone:
            del self.recs[i]
        for i in bodies:  # remember it now, while the texts are at hand
            if i in self.recs:
                old(self.recs[i])
        if found or gone:
            self.tidy()
        return gone

    def publish(
        self, recs: Mapping[str, Mapping[str, Any]], texts: Mapping[str, str], bodies: Mapping[str, str], others: Mapping[str, str] = {},
        put_off: Mapping[str, str] = {},
    ) -> list[str]:
        """Remember the fronts of the bricks that were just joined, and count edits to files that stand in a front.

        `bodies` are the hashes of all shared bricks joined now, `others` those of bricks that were taken out, `put_off` the
        edited ones that wait to be stored last (`plan` says which). Returns the
        bricks that are not joined and lost their front, because it held a deleted line.
        """
        self._store(self._unwritten)
        for name in {p["sha"] for rec in recs.values() for p in all_read(rec)}:
            if name in texts and name not in self._texts:
                self.put(texts[name])
        with self._lock:
            before = {i: dict(r) for i, r in self.recs.items()}
            edited = {i for i, h in bodies.items() if self._bodies.get(i, h) != h}
            for i, rec in recs.items():
                self._set(i, rec)
            for rec in self.recs.values() if edited else ():
                rec["changes"] = int(rec.get("changes") or 0) + sum(
                    1 for piece in rec["files"] if piece["id"] in edited and piece["sha"] != bodies[piece["id"]]
                )
            self._bodies.update(bodies)
            self._others = dict(others)
            self.put_off = dict(put_off)
            self.had = {i: h for i, h in self.had.items() if i in put_off}
            gone = self._drop_old_lines(bodies, texts)
            dirty = before != self.recs
        if dirty:
            self.save()
        return gone

    def stale(self, bodies: Mapping[str, str]) -> list[str]:
        """Joined bricks whose front has seen too many edits and removals since it was made, or that were stored before their turn, or too deep."""
        out = []
        with self._lock:
            for i in bodies:
                rec = self.recs.get(i)
                if rec is None:
                    continue
                absent = rec.get("left") or ()  # had left before this front was made, so nothing has changed since
                gone = sum(1 for p in rec["files"] if p["id"] not in bodies and p["id"] not in absent and not is_note(p))
                differs = sum(1 for p in rec["files"] if bodies.get(p["id"], p["sha"]) != p["sha"])
                if rec.get("early") or depth(rec) > MOST_DEEP or gone + max(differs, int(rec.get("changes") or 0)) >= MAX_FRONT_CHANGES:
                    out.append(i)
        return out

    def too_deep(self, bodies: Mapping[str, str], todo: Collection[str]) -> list[str]:
        """What has to be stored behind text first, before the bricks `todo` are stored again one behind the other, because the last of them
        would get deeper than MOST_DEEP: the pieces in front that are stored behind pieces, from the front of the chain to its end, and then
        `todo`, until so few are left that they can stand behind pieces. For the first one the server may have to read the text in front.
        Then it has read it, and each of the others goes on there."""
        with self._lock:
            front = {i: self.recs[i] for i in bodies if i in self.recs and i not in todo}
            if not todo or max(map(depth, front.values()), default=0) + len(todo) <= MOST_DEEP:
                return []
            return [*(i for i in storing_order(front) if depth(front[i])), *todo]

    def deep_or_old(self, bodies: Mapping[str, str]) -> list[str]:
        """Those that stand behind pieces, or behind an old line."""
        with self._lock:
            return [i for i in bodies if depth(self.recs.get(i))] + self.behind_old_lines(bodies)

    def traces(self, brick_id: str, file: Optional[str], among: Iterable[str]) -> list[str]:
        """Which of these bricks were compiled behind that one."""
        with self._lock:
            return [i for i in among if i != brick_id and i in self.recs and holds(self.recs[i], brick_id, [file] if file else ())]

    def drop(self, brick_ids: Iterable[str]) -> None:
        with self._lock:
            for i in brick_ids:
                self.recs.pop(i, None)
                self.older.pop(i, None)
        self.save()

    def inherit(self, new_id: str, old_id: str) -> None:
        """A swapped-in brick stands where the old one stood."""
        with self._lock:
            rec = self.recs.get(old_id)
            if EDIT_KEEPS_FRONT and rec is not None and new_id not in front_ids(rec):
                self.recs[new_id] = same_pieces(rec)

    # --- the plan ---

    def hold(self, recs: Mapping[str, Mapping[str, Any]], texts: Mapping[str, str], others: Mapping[str, str]) -> None:
        """For a program that keeps the books itself, as `kvdeck chat` does: these are the bricks, texts and parked files now."""
        with self._lock:
            self.recs, self._texts, self._others = {i: dict(r) for i, r in recs.items()}, dict(texts), dict(others)

    def plan(
        self,
        bricks: Sequence[Mapping[str, Any]],
        body: Mapping[str, str],
        slot0: Mapping[str, Any],
        texts: dict[str, str],
        *,
        may_see: Callable[[Mapping[str, Any], str], bool],
        top: Optional[Callable[[str], str]] = None,
        remember: bool = True,
        own_slot0: bool = False,
        joined_before: Sequence[str] = (),
        again: Optional[str] = None,
        waiting: Optional[list[str]] = None,
        spare: Collection[tuple[str, str]] = (),
        late_text: bool = False,
        stored: Optional[Callable[[str, str | LateText], bool]] = None,
        fit: Optional[Callable[[str], str]] = None,
        note: Optional[Callable[[Collection[str]], bool]] = None,
        join: Optional[Callable[[int], str]] = None,
        held: Optional[Callable[[str, Front], bool]] = None,
        put_off: Optional[dict[str, str]] = None,
        asked: bool = False,
        from_text: bool = False,
        only_text: bool = False,
        text_kept: Optional[Callable[[str, Front, bool], Optional[bool]]] = None,
    ) -> dict[str, tuple[Front, dict[str, Any]]]:
        """Front text and record for every one of these bricks. The rule of the studio and of `kvdeck chat`.

        `bricks` are in the order they are joined, without slot 0, `body` their texts by id. `slot0` is the piece that stands
        first; `texts` holds its text and gets those of all other pieces. `may_see` says whether the reader may see a piece.
        `own_slot0`: slot 0 is a file that the user put "always first". `spare`: (id, front) of second versions on the server.
        With `remember`, a brick keeps the front it was compiled behind as long as the reader may see all of it. Otherwise,
        and for new bricks, the front is made of the bricks that already have one, in order. Every piece is checked.

        A front that holds a file which shares wording with the brick and is not joined now does not fit. Of the versions
        of a brick, the one that fits with the most joined files is used. Without one the brick keeps what it has, so
        that nobody waits, and is added to `waiting`; `again` is the one to compile now. No `waiting`: all are compiled.
        With `late_text`, the text of a front that was there before is a `LateText`.
        `stored`: whether the server holds this brick behind this front. With READ_FRONTS, an unchanged one that has to be stored
        again anyway gets the front that costs least, not the one it had.
        `join`: how the server joins so many pieces, given when it can store a brick behind them and the person wants it (`STORE_BEHIND`).
        `held`: whether the server has this brick behind this front for the very request that is made now. `put_off` gets the edited
        files that are not stored now and go as text, with the hash of it; they are in `waiting` too, at its end, and not in the plan.
        None: nobody waits, they are stored before their turn. `asked`: a question follows, which is not to get such a text a second time.
        `from_text`: `again` is stored behind the text of the pieces it would stand behind (`too_deep`).
        `only_text`: no brick stands behind pieces, not even one that did before. The last way out after refusals of the server.
        `text_kept`: whether the server can go on behind the text in front of this brick without reading any of it, or (True) up to the end
        of this brick. None: it does not say so. Given only if it says so at all, with `join`.
        `note` is asked with the bricks behind a deleted line whether an edited brick shall say so in its front (`_noted`). `fit` ends
        the text of a note on a whole page; without `note` it only takes away notes that are not true any more.
        """
        seen: dict[tuple[str, str], bool] = {}
        stands: dict[int, Mapping[str, Any]] = {}  # pieces that may stand before every shared brick
        top = functools.lru_cache(maxsize=None)(top) if top else None  # slot 0 is the same for nearly all
        with self._lock:
            slot0 = self._shared(slot0)
            self._most_texts = max(MOST_TEXTS, 3 * len(bricks))  # of each file the text now, and older ones
            pieces = {str(b["id"]): self._shared(piece_of(b, body[str(b["id"])], texts)) for b in bricks}

        def visible(p: Mapping[str, Any]) -> bool:
            key = (str(p["id"]), str(p["sha"]))
            if key not in seen:
                text = texts[key[1]] if key[1] in texts else self.text(key[1])
                seen[key] = text is not None and may_see(p, text)
            return seen[key]

        def may_stand_before(p: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
            """Private text only stands before private text of the same conversation."""
            if is_private(p) and not (
                is_private(b) and p.get("tier") != "W0" and p.get("owner") and p["owner"] == b.get("thread_id")
            ):
                return False
            return visible(p)

        def all_may_stand(rec: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
            pieces = [*all_read(rec)]
            if is_private(b):
                return all(may_stand_before(p, b) for p in pieces)
            new = [p for p in pieces if id(p) not in stands]  # every file stands before all later ones: one answer is enough
            if not all(may_stand_before(p, b) for p in new):
                return False
            stands.update((id(p), p) for p in new)
            return True

        shared = [b for b in bricks if not is_private(b)]
        shared_ids = {str(b["id"]) for b in shared}
        plan: dict[str, tuple[Front, dict[str, Any]]] = {}

        joined = {i: str(p["sha"]) for i, p in pieces.items()}
        repair = remember and REPAIR_SHARED
        behind_pieces = join if repair and READ_FRONTS else None
        later_on: set[str] = set()  # edited files that are put off
        shaky: dict[str, tuple[str, bool]] = {}

        def reads_old_lines(i: str) -> bool:
            """Whether this brick of the plan has read a line that is gone, itself or through a piece in its front."""
            front = plan[i][1]["front"]
            if shaky.get(i, ("",))[0] != front:
                shaky[i] = front, self.has_old_lines(plan[i][1], self.present(joined), texts)
            return shaky[i][1]

        def is_whole(rec: Mapping[str, Any]) -> bool:
            """Whether everything in this front is loaded as it was, so that the server need not read it again, or has the same pieces."""
            if rec["slot0"]["sha"] != slot0["sha"] or any(joined.get(p["id"]) != p["sha"] for p in rec["files"] if not is_note(p)):
                return False
            return not rec.get("joined") or all(
                p["id"] in plan and plan[p["id"]][1]["front"] == front and not reads_old_lines(p["id"]) for p, front in zip(rec["files"], rec["joined"])
            )

        def keeps_its_text(bid: str, rec: Mapping[str, Any], front: Front) -> bool:
            """Whether an edited file is stored behind the text that it had in front, although a file in that has changed or left."""
            if text_kept is None or bid not in edited_now or rec.get("joined"):
                return False
            there = text_kept(bid, front, False)
            if there is False:
                gone.append(bid)
            return bool(there)

        def usable(b: Mapping[str, Any], rec: Mapping[str, Any]) -> Optional[tuple[str, dict[str, Any]]]:
            bid = str(b["id"])
            if bid in front_ids(rec) or bid == rec["slot0"]["id"] or only_text and rec.get("joined"):
                return None
            if rec["body"] != sha(body[bid]) and not EDIT_KEEPS_FRONT:
                return None
            if own_slot0 and rec["slot0"]["sha"] != slot0["sha"]:
                return None  # a file the user put "always first" replaces slot 0 itself
            if is_private(b) and not shared_ids <= front_ids(rec):
                return None  # no shared brick is ever compiled behind a private one, so the private one has to follow
            if not all_may_stand(rec, b):
                hidden.append((bid, str(rec["front"])))
                return None
            again = self.rebuild(rec, body[bid], top)
            stays = behind_pieces and is_whole(rec) and not rec.get("exact")
            if again and (behind_pieces or rec.get("joined")) and held and not held(bid, again[0]) and not stays:
                if not keeps_its_text(bid, rec, again[0]):
                    return None  # it has to be stored, and not behind this any more
                again = again[0], {**again[1], "exact": True, **({"early": True} if self.has_old_lines(rec, self.present(joined), texts) else {})}
            return again if again is None or late_text or rec.get("joined") else (str(again[0]), again[1])

        def place(bid: str, version: tuple[Front, dict[str, Any]]) -> None:
            plan[bid] = version
            if REPAIR_SHARED:
                lean[bid] = leans_on(bid, version[1])

        def leans_on(bid: str, rec: Mapping[str, Any]) -> set[str]:
            mine, known = joined[bid], self._shares
            return {
                p["id"] for p in rec["files"]
                if p["id"] in joined and (known.get((mine, p["sha"])) or (mine, p["sha"]) not in known and self.shares(mine, p["sha"], texts))
            }

        def behind(bid: str, without: Collection[str] = ()) -> set[str]:
            """This brick and those in the plan that lean on its wording, directly or through another."""
            found, todo = {bid}, [bid]
            while todo:
                on = todo.pop()
                more = [o for o, needs in lean.items() if on in needs and o not in found and o not in without]
                found.update(more)
                todo += more
            return found

        def loops(bid: str, rec: Mapping[str, Any]) -> bool:
            """Two bricks that each hold "the same as in the other" could not be quoted, though both are joined."""
            return bool((needs := leans_on(bid, rec)) and needs & behind(bid, without=broken))

        lean: dict[str, set[str]] = {}
        hidden: list[tuple[str, str]] = []

        def keep(b: Mapping[str, Any], choose: bool = False) -> None:
            bid = str(b["id"])
            recs = self.versions(bid) if repair else [r for r in [self.recs.get(bid)] if r]
            found = [v for v in (usable(b, rec) for rec in recs) if v is not None]
            if READ_FRONTS and stored and found and all(rec["body"] == joined[bid] for rec in recs) and not any(stored(bid, v[0]) for v in found):
                return  # its piece has left the server
            if not found:
                return
            if not repair:
                place(bid, found[0])
                return
            good = [v for v in found if not self.missing(v[1], joined[bid], joined, texts) and not loops(bid, v[1])]
            if len(good) > 1 and not choose:
                return
            now = (self.recs.get(bid) or {}).get("front")
            if choose or (good and good[0][1]["front"] != now):
                taken = {rec["front"] for _, rec in plan.values()}
                good = [v for v in good if v[1]["front"] not in taken] or [v for v in good if v[1]["front"] == now]
                if not good:
                    return  # the same front as another brick: they would hide each other
                # On the server already first (the one in use may be there for the chat only, or for the agent), then the one with the fewest strangers, then the one that knows most of the
                # joined files, then the one in use.
                good.sort(key=lambda v: (
                    not (held(bid, v[0]) if held else v[1]["front"] == now or (bid, v[1]["front"]) in spare), unread(bid, v[1]),
                    -len(front_ids(v[1]) & set(joined)),
                ))
            if not good:
                broken.append(bid)
            place(bid, (good or found)[0])

        def unread(bid: str, rec: Mapping[str, Any]) -> int:
            """How many joined files much like this one it never read in this version, nor they it."""
            if not REPAIR_STRANGERS or bid not in shared_ids:
                return 0
            return sum(
                o != bid and o not in front_ids(rec) and bid not in front_ids((plan.get(o) or (0, self.recs.get(o)))[1] or {"files": ()})
                and self.alike(joined[o], joined[bid], texts) for o in shared_ids
            )

        def strangers() -> list[str]:
            """Bricks to compile again because they never read a file that is much like theirs, nor that file them.

            That happens when files come back that were loaded at different times. The later one of the two goes behind
            the earlier one, or the other way round where the earlier one leans on it.
            """
            found: list[str] = []
            knows = {str(b["id"]): front_ids(plan[str(b["id"])][1]) for b in shared if str(b["id"]) in plan}
            for n, b in enumerate(shared):
                for a in shared[:n]:
                    one, two = str(a["id"]), str(b["id"])
                    if two in knows and one in knows[two]:
                        continue  # nearly every pair
                    if {one, two} & {*broken, *found} or not {one, two} <= knows.keys() or two in knows[one]:
                        continue
                    if self.alike(joined[one], joined[two], texts):
                        if before_its_turn := [i for i in (two, one) if plan[i][1].get("early")]:
                            found.append(before_its_turn[0])  # it is stored once more anyway, and then behind the other one
                        elif one not in behind(two) and may_stand_before(pieces[one], b):
                            found.append(two)
                        elif two not in behind(one) and may_stand_before(pieces[two], a):
                            found.append(one)
            return found

        def behind_their_text(b: Mapping[str, Any], ids: Sequence[str]) -> tuple[Front, dict[str, Any]]:
            """The text of these files, in the order in which they were stored. It begins with the longest text of theirs that the server has read."""
            known = [
                [*(str(p["id"]) for p in plan[i][1]["files"]), i] for i in ids if plan[i][1]["slot0"]["sha"] == slot0["sha"] and not plan[i][1].get("joined")
                and all(p["id"] in ids and joined[str(p["id"])] == p["sha"] for p in plan[i][1]["files"])
            ]
            first = max(known, key=lambda c: sum(size(pieces[i]) for i in c), default=[])
            return make_front(slot0, [pieces[i] for i in dict.fromkeys([*first, *ids])], body[str(b["id"])], texts, top)

        def text_of_all(ids: Sequence[str]) -> Optional[list[Mapping[str, Any]]]:
            """These files in an order in which the server has read them as one text and can go on behind it. None: there is none, or it does not say so."""
            for i in reversed(ids) if text_kept and not self.let_go else ():
                front, rec = plan[i]
                if (
                    not rec.get("joined") and len(rec["files"]) + 1 == len(ids) and rec["slot0"]["sha"] == slot0["sha"]
                    and all(p["id"] in ids and joined[str(p["id"])] == p["sha"] for p in rec["files"]) and text_kept(i, front, True)
                ):
                    return [*(pieces[str(p["id"])] for p in rec["files"]), pieces[i]]
            return None

        def on_pieces(b: Mapping[str, Any], later: Collection[str]) -> Optional[tuple[Front, dict[str, Any]]]:
            """Behind the stored pieces of the loaded files, in the order in which they were stored, or behind their text if the server has
            it. None: there is no such piece."""
            bid, recs = str(b["id"]), {i: rec for i, (_, rec) in plan.items()}
            early = bid in edited_now and bid != again and others_wait()  # then it may stand behind others of that kind, or they would share one place
            fits = [
                i for i in storing_order(recs) if i not in later and i not in broken and not reads_old_lines(i)
                and not any(p["id"] == bid or is_note(p) for p in all_read(recs[i]))  # a note is not true for long, and quotes another file
                and may_stand_before(pieces[i], b) and all_may_stand(recs[i], b)
            ]
            if not early:
                most = [i for i in fits if not recs[i].get("early")]
                # While an agent works nobody is put off. This one would stand where one stands that was stored before its turn, and they would
                # hide each other. So it is stored behind that one, before its turn as well
                early = put_off is None and bid != again and any(recs[i].get("early") and front_ids(recs[i]) == {*most} for i in fits)
                fits = fits if early else most
            if not fits or behind_pieces is None:
                return None
            if from_text and bid == again:
                return behind_their_text(b, fits)
            if (row := text_of_all(fits)) is not None:
                text, rec = make_front(slot0, row, body[bid], texts, top)
                return text, {**rec, "exact": True, **({"early": True} if early else {})}
            files = [pieces[i] for i in fits]
            deep = 1 + max(depth(recs[i]) for i in fits)
            there = {id(slot0), *map(id, files)}
            read = {id(p): p for i in fits for p in all_read(recs[i]) if id(p) not in there}
            rec = {
                "recipe": RECIPE, "slot0": slot0, "files": files, "body": joined[bid], "changes": 0, "pages": top is not None,
                "joined": [recs[i]["front"] for i in fits], "mode": behind_pieces(len(fits) + 1), "read": list(read.values()),
                **({"early": True} if early else {}),
                "generation": deep,  # may be too deep: a question does not wait while a long text is read. Its turn comes in the quiet time (`stale`)
            }
            rec["front"] = joined_name(rec)
            return JoinedFront(rec), rec

        def fresh(b: Mapping[str, Any]) -> tuple[Front, dict[str, Any]]:
            """Behind all joined bricks that have a front, but never two bricks each behind the wording of the other."""
            bid = str(b["id"])
            later = behind(bid) if REPAIR_SHARED else {bid}
            before = [str(o["id"]) for o in bricks if str(o["id"]) in plan and str(o["id"]) not in later]
            if READ_FRONTS:
                before = [i for i in before if i not in late] + [i for i in late if i in before]
            files = [pieces[i] for i in before if may_stand_before(pieces[i], b)]
            if READ_FRONTS and remember:
                files, unread_text = read_before(b, files, later)
                if behind_pieces and (unread_text or bid in edited_now) and (made := on_pieces(b, later)):
                    return made
            front, rec = make_front(slot0, files, body[bid], texts, top)
            if left := [p["id"] for p in files if p["id"] not in joined]:
                rec["left"] = left
            return front, rec

        chains: dict[int, tuple[list[Mapping[str, Any]], list[int]]] = {}  # end of a text the server has read -> its pieces, and where each ends
        ends: set[int] = set()  # where the server has kept a state, so that it can go on

        def was_read(rec: Mapping[str, Any], own: Mapping[str, Any]) -> None:
            if rec.get("joined"):
                return  # as pieces, so there is no such text
            if rec["slot0"]["sha"] != slot0["sha"] or bool(rec.get("pages")) != (top is not None):
                return
            files, at, marks = [*rec["files"], own], 0, []
            for p in files:
                at = hash((at, p["id"], p["sha"]))
                marks.append(at)
            ends.update(marks[-2:])
            chains[at] = files, marks

        def size(p: Mapping[str, Any]) -> int:
            return len(texts[p["sha"]] if p["sha"] in texts else self.text(p["sha"]) or "")

        def read_before(b: Mapping[str, Any], files: list[Mapping[str, Any]], later: Collection[str]) -> tuple[list[Mapping[str, Any]], bool]:
            """The text the server has read that leaves least to read before this brick, and what is missing in it of `files`. And
            whether something is missing, or has left."""
            bid = str(b["id"])
            if not chains:
                for i, rec in self.recs.items():
                    was_read(rec, {"id": i, "sha": rec["body"]})
            for i in plan:
                was_read(plan[i][1], pieces[i])
            inside = {m for _, marks in chains.values() for m in marks[:-1]}
            for end in inside & chains.keys():  # the beginning of a longer one
                del chains[end]
            fits: dict[tuple[str, str], bool] = {}

            def may(p: Mapping[str, Any]) -> bool:
                """Loaded with this very text, or gone with it and without wording of this brick; and this brick may read it."""
                key = (str(p["id"]), str(p["sha"]))
                if key not in fits:
                    # without "kind" only the hash of it is known, so nobody can say who may read it
                    fits[key] = "kind" in p and not is_note(p) and key[0] != bid and key[0] not in later and (
                        joined[key[0]] == key[1] if key[0] in joined
                        else not self.has_old_lines({"files": [p]}, self._others, texts) and not self.shares(joined[bid], key[1], texts)
                    ) and may_stand_before(p, b)
                return fits[key]

            wanted = {p["id"]: size(p) for p in files}
            every = sum(wanted.values())
            best, least = files, (every, 0)
            for known, marks in sorted(chains.values(), key=lambda c: -len(c[0]))[:MOST_CHAINS]:
                left, rest, k, cost = 0, every, 0, least
                for n, p in enumerate(known):
                    p = pieces.get(str(p["id"]), p) if joined.get(str(p["id"])) == p["sha"] else p
                    if not may(p):
                        break
                    if p["id"] not in joined:
                        left += size(p)
                        if left > MOST_LEFT * every:
                            break
                    rest -= wanted.get(p["id"], 0)
                    if marks[n] in ends and (rest, left) < cost:
                        k, cost = n + 1, (rest, left)
                if k:
                    there = {p["id"] for p in known[:k]}
                    best = [*(pieces[str(p["id"])] if p["id"] in joined else p for p in known[:k]), *(p for p in files if p["id"] not in there)]
                    least = cost
            for p in best:
                if p["sha"] not in texts:  # of a file that has left
                    texts[p["sha"]] = str(self.text(p["sha"]))
            return best, least != (0, 0)

        def repaired(b: Mapping[str, Any]) -> tuple[Front, dict[str, Any]]:
            """Behind the bricks that were compiled without knowing this one, or two of them could hide each other.

            The front goes on where another brick ended, if it can: the server has read that text already. Bricks that
            stand behind this one are left out, so that a repair does not read the whole project again.
            """
            bid = str(b["id"])
            later = behind(bid)
            if behind_pieces and (made := on_pieces(b, later)):
                return made
            may = {i: p for i, p in pieces.items() if i in plan and i not in later and may_stand_before(p, b)}
            chains = [
                [pieces[str(p["id"])] for p in plan[i][1]["files"]] + [may[i]] for i in may
                if plan[i][1]["slot0"]["sha"] == slot0["sha"] and not plan[i][1].get("joined")
                and all(p["id"] in may and joined[str(p["id"])] == p["sha"] for p in plan[i][1]["files"])
            ]
            files = max(chains, key=lambda c: sum(len(texts[p["sha"]]) for p in c), default=[])
            have = {str(p["id"]) for p in files}
            files += [p for i, p in may.items() if i not in have and bid not in front_ids(plan[i][1])]
            return make_front(slot0, files, body[bid], texts, top)

        def settle() -> None:
            """Compile the broken bricks again: only `again` while others may wait, else all of them."""
            for _ in bricks:
                for b in bricks:
                    bid = str(b["id"])
                    if bid in broken and (waiting is None or bid == again):
                        place(bid, repaired(b))
                        broken.remove(bid)
                if repair and REPAIR_STRANGERS:
                    broken.extend(strangers())  # pairs with a brick just placed: before, they had to wait for it
                if waiting is not None or not broken:
                    break  # else all are compiled now, for an agent's lane: once more for the pairs just found

        broken: list[str] = []
        late: list[str] = []
        gone: list[str] = []  # edited files whose text in front the server has let go of
        # also one that still has its turn to come, and has just lost what it was stored behind until then
        edited_now = {i for i in joined if i in self.put_off or i in self.recs and (self.recs[i]["body"] != joined[i] or self.recs[i].get("early"))} if behind_pieces else set()

        def keep_all(some: Sequence[Mapping[str, Any]]) -> None:
            for b in some:
                keep(b)
            for b in some:  # those with a choice of versions, once the others have their places
                if str(b["id"]) not in plan:
                    keep(b, choose=True)

        def others_wait() -> bool:
            return bool(broken) or any(map(reads_old_lines, plan))

        def put_them_off() -> None:
            """Edited files without their front wait while others have to be stored again, so that they come behind all of these. In the quiet
            time one file is stored at a time, so that a question that comes waits for one at most."""
            def twice(i: str) -> bool:
                """A question has had its text, and it can be stored now: no file that is much like it has to be left out of its front."""
                return asked and self.had.get(i) == joined[i] and not any(
                    self.alike(joined[o], joined[i], texts) and (o in broken or plan[o][1].get("early") or reads_old_lines(o)) for o in plan
                )

            some = [i for b in shared if (i := str(b["id"])) in edited_now and i not in plan and i != again and not twice(i)]
            if put_off is not None and waiting is not None and some and (again is not None or others_wait()):
                put_off.update((i, joined[i]) for i in some)
                later_on.update(some)
                shared_ids.difference_update(some)

        if remember:
            if behind_pieces:  # those that others stand behind come first, and private ones follow all others
                nth = {i: n for n, i in enumerate(storing_order({i: self.recs[i] for i in joined if i in self.recs}))}
                keep_all(sorted(shared, key=lambda b: nth.get(str(b["id"]), len(nth))))
                if REPAIR_STRANGERS:
                    broken += strangers()
                if text_kept and again is None:
                    said = [text_kept(i, front, to_end) for i, (front, rec) in plan.items() if not rec.get("joined") for to_end in (False, True)]
                    if gone or any(there is not None for there in said):  # else all stand behind pieces, and nobody knows
                        self.let_go = bool(gone) or False in said
                put_them_off()
                keep_all([b for b in bricks if is_private(b)])
            else:
                keep_all(bricks)
            if repair and REPAIR_STRANGERS:
                broken += strangers()
            if fit:
                due = [i for i in plan if self.has_old_lines(plan[i][1], self.present(joined), texts)]
                wanted = bool(due and note and note(due))
                edited = {
                    p["id"] for i in due for p in plan[i][1]["files"]
                    if joined.get(p["id"], p["sha"]) != p["sha"] and self._has_lost(p["sha"], joined[p["id"]], texts)
                } if wanted else set()
                for b in shared:
                    bid = str(b["id"])
                    if bid not in plan or bid in broken or plan[bid][1].get("joined"):
                        continue
                    again_edited = (self.recs.get(bid) or {}).get("body") != joined[bid]
                    if self.note_is_untrue(plan[bid][1], joined, texts) or bid in edited and (again_edited or not has_note(plan[bid][1])):
                        rec = self._noted(b, plan[bid][1], pieces, texts, lambda p, b=b: wanted and may_stand_before(p, b), fit)
                        if rec["files"] != plan[bid][1]["files"] and (made := self.rebuild({**rec, "body": ""}, body[bid], top)):
                            place(bid, made if late_text else (str(made[0]), made[1]))
            if again in plan and again not in broken and (
                from_text or self.has_old_lines(plan[str(again)][1], self.present(joined), texts) or again in self.stale(joined)
                or self.note_is_over(str(again), joined)
            ):
                broken.append(str(again))  # its turn, see repair_old_lines; until then the front it has is good enough
            settle()
            if REPAIR_SAME_FRONT:
                was, taken = set(joined_before), set()
                others_first = bool(behind_pieces) and waiting is not None and any(map(reads_old_lines, plan))
                # The same files in front are the same place, whether as text or as pieces
                mixed = any(rec.get("joined") for _, rec in plan.values())
                place_of = lambda i: tuple(p["sha"] for p in plan[i][1]["files"]) if mixed else plan[i][1]["front"]  # noqa: E731
                # One that was stored before its turn stands where the first one that is renewed belongs. It goes as text again until its turn
                for bid in [i for i in plan if plan[i][1].get("early") and i != again] if put_off is not None else ():
                    if any(o != bid and o in plan and place_of(o) == place_of(bid) for o in shared_ids):
                        del plan[bid]
                        lean.pop(bid, None)
                        put_off[bid] = joined[bid]
                        later_on.add(bid)
                        shared_ids.discard(bid)
                for b in shared:
                    bid = str(b["id"])
                    # First a brick that is new here, or that took up an older front of its own; of two that are joined already
                    # (a conversation brought the front of one back) the later one.
                    now = (self.recs.get(bid) or {}).get("front")
                    if bid in broken and others_first:
                        continue  # it goes as text until its turn, so it hides nothing. It was moved, and stored, with nearly every turn of another one
                    if bid in plan and (place_of(bid) in taken or (bid not in was or plan[bid][1]["front"] != now) and any(
                        o != bid and o in plan and place_of(o) == place_of(bid) for o in shared_ids
                    )):
                        new = fresh(b)
                        # If it waits for its turn, or the others do and none was stored before its turn, the same files would stand in front of it
                        # again, and storing it once more is no use
                        if not behind_pieces or tuple(p["sha"] for p in new[1]["files"]) != tuple(p["sha"] for p in plan[bid][1]["files"]):
                            place(bid, new)
                            late.append(bid)
                    if bid in plan:
                        taken.add(place_of(bid))
            for bid, front in hidden:
                self.drop_version(bid, front)
        for b in (*shared, *(b for b in bricks if is_private(b))):
            if str(b["id"]) not in plan and str(b["id"]) not in later_on:
                place(str(b["id"]), fresh(b))
                late.append(str(b["id"]))
        if repair and REPAIR_STRANGERS and late:
            settle()  # a brick placed last leaves out those that lean on it, and they may never have read it
        if behind_pieces and held:
            by_id = {str(b["id"]): b for b in bricks}
            for bid in storing_order({i: rec for i, (_, rec) in plan.items()}):
                if plan[bid][1].get("joined") and not held(bid, plan[bid][0]) and any(
                    p["id"] not in plan or plan[p["id"]][1]["front"] != front for p, front in zip(plan[bid][1]["files"], plan[bid][1]["joined"])
                ):
                    place(bid, fresh(by_id[bid]))  # a piece in its front has just got another one itself
        if waiting is not None:
            waiting[:] = dict.fromkeys([*broken, *(put_off or ())])
        return plan

    # --- conversations ---

    def save_thread(self, thread_id: str, brick_ids: Iterable[str]) -> None:
        with self._lock:
            rows = {i: same_pieces(self.recs[i]) for i in brick_ids if i in self.recs and not has_note(self.recs[i])}
            if self.threads.get(thread_id) == rows:
                return
            self.threads[thread_id] = rows
        self.save()

    def open_thread(self, thread_id: str) -> None:
        with self._lock:
            for i, rec in (self.threads.get(thread_id) or {}).items():
                self._set(i, rec)

    def copy_thread(self, parent_id: str, child_id: str) -> None:
        with self._lock:
            self.threads[child_id] = {i: same_pieces(r) for i, r in (self.threads.get(parent_id) or {}).items()}
        self.save()

    def forget_thread(self, thread_id: str) -> None:
        with self._lock:
            if self.threads.pop(thread_id, None) is None:
                return
        self.save()

    # --- forgetting and tidying ---

    def forget(self, brick_id: str, files: Iterable[str] = ()) -> list[str]:
        """Drop every front that holds this brick's text, second versions and saved conversations included.

        Returns the bricks whose front in use held it.
        """
        from kvlink.join_table import _names_known

        files = [f for f in files if f]
        with self._lock:
            self.forgotten += 1
            hit = [i for i, rec in self.recs.items() if holds(rec, brick_id, files)]
            for i in hit:
                del self.recs[i]
            self.recs.pop(brick_id, None)
            self.older.pop(brick_id, None)
            for i, rows in list(self.older.items()):
                kept = [r for r in rows if not holds(r, brick_id, files)]
                self.older[i] = kept
                if not kept:
                    del self.older[i]
            self._runs.clear()
            self._lines.clear()
            self._shares.clear()
            self._alike.clear()
            self._lost.clear()
            self._sums.clear()
            _names_known.clear()
            for rows in self.threads.values():
                for i in [i for i, rec in rows.items() if i == brick_id or holds(rec, brick_id, files)]:
                    del rows[i]
            self._bodies.pop(brick_id, None)
        self.tidy()
        return hit

    def forget_lists(self, shows: Callable[[str], bool]) -> list[str]:
        """Drop every front that has read a list of names of which `shows` says yes, itself or through a piece in front of it: second versions and
        saved conversations too. A list whose text is not known any more counts as one of them. Returns the bricks whose front in use had read one."""
        with self._lock:
            of_a_list = lambda rec: {str(p["sha"]) for p in all_read(rec) if p["id"] == MAP_ID}  # noqa: E731
            every = [*self.recs.values(), *(r for rows in self.older.values() for r in rows), *(r for rows in self.threads.values() for r in rows.values())]
            bad = {key for key in set().union(*map(of_a_list, every)) if (text := self.text(key)) is None or shows(text)}
            if not bad:
                return []
            self.forgotten += 1
            hit = [i for i, rec in self.recs.items() if of_a_list(rec) & bad]
            for i in hit:
                del self.recs[i]
            for i, rows in list(self.older.items()):
                self.older[i] = [r for r in rows if not of_a_list(r) & bad]
                if not self.older[i]:
                    del self.older[i]
            for rows in self.threads.values():
                for i in [i for i, rec in rows.items() if of_a_list(rec) & bad]:
                    del rows[i]
        self.tidy()
        return hit

    def tidy(self, keep: Optional[Iterable[str]] = None) -> bool:
        """Delete the text of pieces no front uses. With `keep`, first drop the fronts of bricks that are gone.

        False: something could not be deleted or written, so old text may still be on disk.
        """
        clean = True
        with self._lock:
            if keep is not None:
                alive = set(keep)
                self.recs = {i: r for i, r in self.recs.items() if i in alive}
                self.older = {i: r for i, r in self.older.items() if i in alive}
            every = [*self.recs.values(), *(r for rows in self.older.values() for r in rows), *(r for rows in self.threads.values() for r in rows.values())]
            used = {p["sha"] for r in every for p in all_read(r)}
            self._texts = {k: v for k, v in self._texts.items() if k in used}
            self._unwritten &= used
            self._pieces = {k: p for k, p in self._pieces.items() if p["sha"] in used}
            if self._dir and self._dir.is_dir():
                for f in self._dir.iterdir():
                    if f.suffix in (".txt", ".tmp") and f.stem not in used:
                        try:
                            f.unlink(missing_ok=True)
                        except OSError:
                            clean = False
        return self.save() and clean

    def save(self) -> bool:
        """False: the file on disk is still the one from before."""
        with self._lock:
            if not self._path:
                return True
            pieces: dict[int, str] = {}

            def as_json(p: Mapping[str, Any]) -> str:
                return pieces.get(id(p)) or pieces.setdefault(id(p), json.dumps(p, ensure_ascii=False))

            def rows_as_json(rows: Mapping[str, Mapping[str, Any]]) -> str:  # as json.dumps writes it, but every piece only once
                return "{" + ", ".join([
                    json.dumps(i, ensure_ascii=False) + ": {" + ", ".join([
                        json.dumps(k) + ": " + (as_json(v) if k == "slot0" else f"[{', '.join(map(as_json, v))}]" if k == "files" else json.dumps(v, ensure_ascii=False))
                        for k, v in rec.items()
                    ]) + "}" for i, rec in rows.items()
                ]) + "}"

            threads = ", ".join([json.dumps(t, ensure_ascii=False) + ": " + rows_as_json(rows) for t, rows in self.threads.items()])
            payload = '{"version": 1, "bricks": ' + rows_as_json(self.recs) + ', "threads": {' + threads + "}}"
            try:
                self._write(self._path, payload.encode("utf-8", errors="surrogatepass"))
                return True
            except OSError:
                return False
