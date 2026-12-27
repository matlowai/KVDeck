"""The search over the files of a project (`mem.search`): by names, by words and by links between files. Only the standard library (SQLite).

- The index is a file outside the project (`<state_dir>/mem_search_<ws_sha>.db`). Files that are hidden never get into it, and for every
  search `view_allow(path, tags)` decides anew which files, pieces and links count.
- A file is cut into pieces by its language (`pieces`): functions, methods, objects, sections of a component.
- Words: a file has the points of its ONE best piece, not the sum of many, so a long file that holds every word somewhere does not win by its
  length. A word counts the more, the fewer files hold it. Words in the path count beside that. Names such as `dimBoostCost` are also found by
  their parts, and words by their stem (galaxy, galaxies).
- Links: a file that a strong file uses, or that uses it, gets a part of its points (`links`), also if it holds none of the words.
- Names: what the question names as in code stands in front (`_named_search`).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from kvlink.paths import owner_only, without_dot_slash
from kvlink.studio import code_names, links, pieces
from kvlink.studio.file_tags import settled
from kvlink.text_files import is_program

VERSION = 2  # of the tables: an index that another version has written is made anew
# Chosen on 289 real repairs of 66 projects in seven groups of languages (Dec 25); half or double of each changes little.
SYMBOL = 3.0  # a word in the name of a function against one in its text
PATH = 3.0  # a word in the path
FIRST_LINE = 1.5  # a word in the first line of a longer question, which is mostly its title
LINK, LINK_FROM = 0.82, 10  # a link of weight 1 to one of the best so many program files is worth this part of its points, divided by the root of its links
BEHIND_NAMES = 0.05  # less than the smallest step between two kinds of names in `_named_search`
NAMED_IN_REPORT = 3  # files that a report of several lines puts in front by its names; all of them cost 4 of 100 reports a needed file
LONG = 24_000  # tokens: a longer file is not loaded whole but in the sections that fit the question
_SMALL_WORDS = """a about above after again all also am an and any are aren as at be because been before being below between both but by can cannot could
couldn did didn do does doesn doing don done down during each either else etc even ever every few for from further get gets getting give go goes going got
had hadn has hasn have haven having he her here hers him his how however i if in instead into is isn it its itself just let like ll make many may maybe me
might more most much must my need neither never no nor not now of off often on once one only or other our out over own per please quite rather re really
same say see seem seems shall she should shouldn since so some something still such than that the their them then there these they thing things this those
though through thus to too under until up upon us use used using ve very want was wasn way we well were weren what when where whether which while who whom
whose why will with within without won would wouldn yes yet you your"""
SMALL_WORDS = frozenset(_SMALL_WORDS.split())
_ADDRESS_RE = re.compile(r"https?://\S+|\b(?=[0-9a-f]*\d)[0-9a-f]{7,64}\b|\bv?\d+(?:\.\d+)+\S*")  # addresses, hashes and versions say nothing about the place in the code

EDGE_WEIGHTS: Dict[str, float] = {
    "tests": 1.0,
    "verifies": 1.0,
    "imports": 0.85,
    "calls": 0.85,
    "co_activated": 0.80,
    "depends_on": 0.75,
    "appears_in": 0.70,
    "mentions": 0.70,
    "contains": 0.55,
}

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,63}")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}")
_NOISE_EXTS: Set[str] = {"py", "rs", "js", "ts", "md", "json", "txt", "yaml", "yml", "toml", "css", "html", "cpp", "hpp", "cu"}

_MORE_EXTS: Set[str] = {"tsx", "jsx", "mjs", "go", "java", "h", "cc", "c", "pyi", "sh", "sql",
                        "cjs", "mts", "cts", "cxx", "hxx", "hh", "kt", "kts", "cs", "rb", "php", "swift", "scala", "lua", "dart", "vue", "svelte", "rst", "mdx"}
_CODE_NAME_RE = re.compile(r"[A-Za-z0-9]_|_[A-Za-z0-9]|[a-z][A-Z]|[A-Z]{2}[a-z]")

_TICKED_NAME_RE = re.compile(r"`([^`\s]*\w[^`\s]*)`")


def _word(name: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")


_DECLARING = "const let var static mut type class interface enum struct union trait fn function define namespace constexpr".split()


def _declares(text: str, name: str) -> bool:
    """Whether a word such as `const` stands before this name somewhere. It looks back from the name: a pattern would try every place of the text."""
    at = -1
    while (at := text.find(name, at + 1)) >= 0:
        end = at
        while end and text[end - 1] in " \t*":
            end -= 1
        after = at + len(name)
        if end < at and (after == len(text) or not (text[after].isalnum() or text[after] == "_")):
            for word in _DECLARING:
                before = end - len(word)
                if text.startswith(word, max(0, before)) and (before == 0 or before > 0 and not (text[before - 1].isalnum() or text[before - 1] == "_")):
                    return True
    return False


def _lone_name(query: str) -> str:
    """The query if it is one name and nothing else, whatever its shape: `dry-run`, `a.b`, `MARKER`."""
    q = query.strip().strip("`'\"").rstrip("?!,;:").removesuffix("()").strip("`'\"")
    return q if re.fullmatch(r"\S*\w\S*", q) else ""


def _any_case(name: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)


def _line_with(chunk: Mapping[str, Any], names: Sequence[str]) -> Optional[Tuple[int, str]]:
    """(line number in the file, the text from that line on) where a piece sets one of these names, or else first has it."""
    text = str(chunk["text"])
    for w in names:
        if w not in text:  # the names of a long report are many, and a pattern for each costs more than this look
            continue
        esc = re.escape(w)
        m = re.search(rf"(?m)^[ \t]*[\"']?(?<!\w){esc}(?!\w)[\"']?[ \t]*[:=]", text) or _word(w).search(text)
        if m:
            start = text.rfind("\n", 0, m.start()) + 1
            end = text.find(w, m.start())
            start = max(start, end - 60)  # a very long line: around the name
            shown = " ".join(text[start:start + 400].split())[:180]
            return int(chunk["line_start"]) + text.count("\n", 0, end), shown
    return None


GuardrailPredicate = Callable[[str, Sequence[str]], bool]


def tokenize_code_and_prose(text: str) -> List[str]:
    """Identifier-aware tokenizer splitting snake_case and camelCase cleanly."""
    out: List[str] = []
    for tok in _TOKEN_RE.findall(str(text or "")):
        low = tok.lower()
        if len(low) >= 2:
            out.append(low)
        for part in tok.split("_"):
            if not part:
                continue
            p_low = part.lower()
            if len(p_low) >= 2 and p_low != low:
                out.append(p_low)
            for sub in _CAMEL_RE.findall(part):
                s_low = sub.lower()
                if len(s_low) >= 2 and s_low != p_low and s_low != low:
                    out.append(s_low)
    return out


_COMPOUND_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][a-z0-9]*[A-Z_][A-Za-z0-9_]*")
_PART_RE = re.compile(r"[A-Z]{2,}(?![a-z])|[A-Z][a-z]+|[a-z]{2,}")


@lru_cache(maxsize=200_000)  # the same names stand in a project many times
def _parts_of(name: str) -> str:
    parts = _PART_RE.findall(name)
    return " ".join(parts) if parts != [name] else ""


def with_parts(text: str) -> str:
    """The text and behind it the parts of its names: `dimBoostCost` is also found as dim, boost and cost."""
    return text + "\n" + " ".join(filter(None, map(_parts_of, _COMPOUND_RE.findall(text))))


def chunk_source_text(rel_path: str, text: str) -> List[Dict[str, Any]]:
    """The pieces of a file (`pieces.cut`) with their texts."""
    return [{**p._asdict(), "text": text[p.start:p.end]} for p in pieces.cut(rel_path, text)]


def _tags(kept: Optional[str]) -> List[str]:
    return json.loads(kept) if kept and kept != "[]" else []  # nearly every piece of a file has none


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


_TOKENS = "\"porter unicode61 tokenchars '_'\""


@dataclass
class _Found:
    """What the words of a question found."""

    points: Dict[str, float]  # file -> its points
    best: Dict[str, List[int]]  # file -> the rows of its three best pieces
    pieces: Dict[int, float]  # row of a piece -> its points
    held: Dict[str, List[Tuple[float, str]]]  # file -> (points, word) in its best piece
    in_path: Dict[str, List[str]]  # file -> words in its path

    def reason(self, eid: str, link: Optional[Tuple[float, str]], named: bool) -> str:
        """Why this file is in the list, in one line for a person."""
        held, path = sorted(self.held.get(eid, ()), reverse=True)[:4], self.in_path.get(eid, [])[:4]
        said = ["the question names it or something in it"] * named
        said += ["in one place: " + ", ".join(word for _, word in held)] * bool(held) + ["in its path: " + ", ".join(path)] * bool(path)
        if link and link[0] >= self.points.get(eid, 0.0):
            said.append("linked with " + link[1].removeprefix("file:"))
        return "; ".join(said)


class StudioMemSearchIndex:
    """The index of one project; may be used from several threads."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        guardrail_allow: Optional[GuardrailPredicate] = None,
    ) -> None:
        self.db_path = str(db_path)
        self._guardrail_allow: GuardrailPredicate = guardrail_allow or (lambda _p, _t: True)
        self._lock = threading.RLock()
        self._file_fingerprints: Dict[str, Tuple[int, int, int, int, str, int]] = {}  # rel_path -> (mtime_ns, ctime_ns, size, inode, scope, cut_state)
        self._names: Dict[str, List[links.Named]] = {}  # file -> what it says that it uses
        self._linked: Any = None  # what the links in the index were made from
        self._piece_of: Optional[Dict[int, str]] = None  # row of a piece -> its file; made at the first search after a change
        self._stems = sqlite3.connect(":memory:", check_same_thread=False)
        self._stems.executescript(f"CREATE VIRTUAL TABLE asked USING fts5(word, tokenize={_TOKENS}); CREATE VIRTUAL TABLE stems USING fts5vocab(asked, 'instance')")
        self._small = {stem for _, stem in self._stems_of(_SMALL_WORDS.split())}
        self._fresh: Set[str] = set()  # read so soon after a change that the next one may have left the same time: read once more
        self._edges = 0
        self.unread: Set[str] = set()  # files the last sync could not take in; a search cannot find anything in them
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            owner_only(self.db_path)  # it holds the texts of files
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._stems.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA secure_delete=ON")  # what is taken out of the index is overwritten, not only marked as free
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
            if cur.execute("PRAGMA user_version").fetchone()[0] != VERSION:
                for table in ("bricks", "chunks", "chunks_fts", "paths_fts", "graph_edges"):
                    cur.execute(f"DROP TABLE IF EXISTS {table}")
                cur.execute(f"PRAGMA user_version={VERSION}")
            cur.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS bricks (
                    entity_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    residency TEXT NOT NULL,
                    est_tokens INTEGER NOT NULL,
                    content_sha TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    fts_rowid INTEGER NOT NULL UNIQUE,
                    brick_entity_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    text TEXT NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_brick ON chunks(brick_entity_id, fts_rowid);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(symbol, text, tokenize={_TOKENS});
                CREATE VIRTUAL TABLE IF NOT EXISTS paths_fts USING fts5(path, tokenize={_TOKENS});
                CREATE TABLE IF NOT EXISTS graph_edges (
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    rel TEXT NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (src, dst, rel)
                );
                CREATE INDEX IF NOT EXISTS idx_edges_src ON graph_edges(src);
                CREATE INDEX IF NOT EXISTS idx_edges_dst ON graph_edges(dst);
                """
            )
            try:
                for table in ("chunks_fts", "paths_fts"):
                    cur.execute(f"INSERT INTO {table}({table}, rank) VALUES('secure-delete', 1)")
            except sqlite3.Error:
                pass  # SQLite before 3.42
            self._conn.commit()

    def set_guardrail_filter(self, guardrail_allow: GuardrailPredicate) -> int:
        with self._lock:
            self._guardrail_allow = guardrail_allow
            return self.purge_denied()

    def purge_denied(self) -> int:
        """Take out at once what may not be found any more."""
        with self._lock:
            gone = [
                r["entity_id"] for r in self._conn.execute("SELECT entity_id, path, tags_json FROM bricks").fetchall()
                if not self._guardrail_allow(r["path"], _tags(r["tags_json"]))
            ]
            for eid in gone:
                self._take_out(eid)
                self._conn.execute("DELETE FROM bricks WHERE entity_id = ?", (eid,))
                self._conn.execute("DELETE FROM graph_edges WHERE src = ? OR dst = ?", (eid, eid))
                self._file_fingerprints.pop(eid.removeprefix("file:"), None)
            self._conn.commit()
            return len(gone)

    def _take_out(self, entity_id: str) -> None:
        """The pieces of a file."""
        for r in self._conn.execute("SELECT fts_rowid FROM chunks WHERE brick_entity_id = ?", (entity_id,)).fetchall():
            self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (r["fts_rowid"],))
            self._conn.execute("DELETE FROM paths_fts WHERE rowid = ?", (r["fts_rowid"],))
        self._conn.execute("DELETE FROM chunks WHERE brick_entity_id = ?", (entity_id,))
        self._piece_of = None

    def replace_file_brick(
        self,
        *,
        entity_id: str,
        rel_path: str,
        text: str,
        scope: str = "workspace",
        residency: str = "TEXT_ONLY",
        tags: Sequence[str] = (),
        commit: bool = True,
    ) -> int:
        """Atomically replace all chunks for a workspace or pinned-library file. Without `commit` the caller does that soon."""
        tag_list = list(tags)
        if not self._guardrail_allow(rel_path, tag_list):
            self.remove_brick(entity_id)
            return 0
        raw_chunks = chunk_source_text(rel_path, text)
        est_tokens = max(1, len(text) // 4)
        sha = _text_sha(text)
        now = time.time()

        with self._lock:
            cur = self._conn.cursor()
            self._take_out(entity_id)
            cur.execute(
                """
                INSERT OR REPLACE INTO bricks(
                    entity_id, path, scope, residency, est_tokens, content_sha, tags_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (entity_id, rel_path, scope, residency, est_tokens, sha, json.dumps(tag_list), now),
            )
            inserted = 0
            for idx, ch in enumerate(raw_chunks):
                cid = f"{entity_id}#c{idx}:{ch['line_start']}"
                sym = str(ch["symbol"])
                cur.execute("INSERT INTO chunks_fts(symbol, text) VALUES (?, ?)", (with_parts(sym), with_parts(ch["text"])))
                fts_rowid = int(cur.lastrowid)
                if not idx:
                    cur.execute("INSERT INTO paths_fts(rowid, path) VALUES (?, ?)", (fts_rowid, with_parts(rel_path.replace("_", " "))))
                cur.execute(
                    """
                    INSERT INTO chunks(
                        chunk_id, fts_rowid, brick_entity_id, path, scope, kind, symbol, text,
                        line_start, line_end, tags_json, char_start, char_end
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        fts_rowid,
                        entity_id,
                        rel_path,
                        scope,
                        ch["kind"],
                        sym,
                        ch["text"],
                        int(ch["line_start"]),
                        int(ch["line_end"]),
                        json.dumps(tag_list),
                        int(ch["start"]),
                        int(ch["end"]),
                    ),
                )
                inserted += 1
            if commit:
                self._conn.commit()
            return inserted

    def remove_brick(self, entity_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            self._take_out(entity_id)
            cur.execute("DELETE FROM bricks WHERE entity_id = ?", (entity_id,))
            cur.execute("DELETE FROM graph_edges WHERE src = ? OR dst = ?", (entity_id, entity_id))
            self._names.pop(entity_id.removeprefix("file:"), None)
            self._conn.commit()

    def forget_text(self, rel: str) -> None:
        """Something was cut out of this file: its old text goes at once, also from the file of the index."""
        with self._lock:
            self.remove_brick(f"file:{rel}")
            self._file_fingerprints.pop(rel, None)
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

    def replace_edges(self, edges: Sequence[Tuple[str, str, str, Optional[float]]]) -> int:
        """Replace graph edges atomically, keeping only edges whose endpoints exist in `bricks`."""
        with self._lock:
            cur = self._conn.cursor()
            present = {r["entity_id"] for r in cur.execute("SELECT entity_id FROM bricks").fetchall()}
            count = 0
            wanted: Dict[Tuple[str, str, str], float] = {}
            for src, dst, rel, weight in edges:
                if src == dst or src not in present or dst not in present:
                    continue
                wanted.pop((src, dst, rel), None)  # named again: the last one counts, and has its place
                wanted[(src, dst, rel)] = float(weight) if weight is not None else float(EDGE_WEIGHTS.get(rel, 0.65))
                count += 1
            rows = [(*key, w) for key, w in wanted.items()]
            if rows != [tuple(r) for r in cur.execute("SELECT src, dst, rel, weight FROM graph_edges ORDER BY rowid")]:
                cur.execute("DELETE FROM graph_edges")
                cur.executemany("INSERT INTO graph_edges(src, dst, rel, weight) VALUES (?, ?, ?, ?)", rows)
                self._conn.commit()
            return count

    def _write_out(self) -> None:
        with self._lock:
            if self._conn.in_transaction:
                self._conn.commit()

    def sync_from_workspace(self, workspace_root: Path, rel_files: Sequence[str], **how: Any) -> Dict[str, int]:
        """See `_sync`. Whatever happens in it, the file of the index is not left locked for others."""
        try:
            return self._sync(workspace_root, rel_files, **how)
        finally:
            self._write_out()

    def _sync(
        self,
        workspace_root: Path,
        rel_files: Sequence[str],
        *,
        pinned_library_files: Optional[Set[str]] = None,
        residency_by_file: Optional[Mapping[str, str]] = None,
        tags_by_file: Optional[Mapping[str, Sequence[str]]] = None,
        extra_edges: Optional[Sequence[Tuple[str, str, str, Optional[float]]]] = None,
        max_file_bytes: Optional[int] = None,
        read: Callable[[str, Path], Optional[str]],
        cut_state: Callable[[str], int] = lambda _rel: 0,
        unchanged: Mapping[str, Tuple[int, ...]] = {},
    ) -> Dict[str, int]:
        """Incrementally sync workspace files, pinned read-only library scopes, and import/graph edges.

        `read` gives the text of a file as a model may read it, None if it is not to be found by a search now. `cut_state`
        changes when something is cut out of a file, or put back, although the file is the same. `unchanged`: how files are now, for
        those where only a change of the file itself can count. If it is as it was read, no more is asked about it.
        """
        lib_set = pinned_library_files or set()
        res_map = residency_by_file or {}
        tags_map = tags_by_file or {}
        seen_eids: Set[str] = set()
        reindexed = 0

        with self._lock:
            held = {r["entity_id"]: tuple(r)[1:] for r in self._conn.execute("SELECT entity_id, residency, scope, content_sha FROM bricks")}

        for rel in rel_files:
            eid = f"file:{rel}"
            scope = "libraries" if rel in lib_set else "workspace"
            known = self._file_fingerprints.get(rel)
            as_read = (
                known is not None and known[:4] == unchanged.get(rel) and known[4] == scope
                and rel not in self._fresh and (eid in held or rel in self.unread)
            )
            tags = list(tags_map.get(rel, ()))
            if not as_read and not self._guardrail_allow(rel, tags):
                self.remove_brick(eid)
                self._file_fingerprints.pop(rel, None)
                self.unread.discard(rel)
                continue
            seen_eids.add(eid)

            res = str(res_map.get(rel) or ("GEN5_READONLY" if scope == "libraries" else "TEXT_ONLY"))
            if as_read:
                if held.get(eid, (res, scope))[:2] != (res, scope):
                    self._now_in(eid, res, scope)
                continue

            def not_searched(note: bool = True) -> None:
                """What was read earlier may no longer be what the file says: it goes, and the next sync reads the file again."""
                if eid in held:
                    self.remove_brick(eid)
                self._file_fingerprints.pop(rel, None)
                (self.unread.add if note else self.unread.discard)(rel)

            fpath = workspace_root / rel
            looked = time.time_ns()
            try:
                st = os.stat(fpath)
            except (OSError, ValueError) as exc:
                not_searched(note=not isinstance(exc, FileNotFoundError))
                continue
            if not stat.S_ISREG(st.st_mode):
                not_searched(note=False)
                continue
            if max_file_bytes is not None and max_file_bytes > 0 and st.st_size > max_file_bytes:
                not_searched()
                continue

            # some edits keep size and time (unpacking, `touch -r`): the time of the last change of the entry and its number tell
            fp = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, scope, cut_state(rel))
            if known != fp or rel in self._fresh or eid not in held and rel not in self.unread:
                try:
                    txt = read(rel, fpath.resolve(strict=False))
                except OSError:
                    not_searched()
                    continue
                if txt is None:
                    self.remove_brick(eid)
                    self._file_fingerprints[rel] = fp
                    self.unread.add(rel)
                    continue
                self.unread.discard(rel)
                (self._fresh.discard if settled(max(fp[:2]), looked) else self._fresh.add)(rel)
                if known == fp and held.get(eid, ())[2:] == (_text_sha(txt),):
                    continue  # read once more, and nothing else was in it
                self.replace_file_brick(
                    entity_id=eid,
                    rel_path=rel,
                    text=txt,
                    scope=scope,
                    residency=res,
                    tags=tags,
                    commit=False,
                )
                self._file_fingerprints[rel] = fp
                reindexed += 1
                if reindexed % 100 == 0:  # one by one took half of the first search; all at once would keep others waiting
                    self._write_out()
                self._names[rel] = links.named(rel, txt)
            elif held.get(eid, (res, scope))[:2] != (res, scope):
                self._now_in(eid, res, scope)

        self.unread.intersection_update(rel_files)
        self._fresh.intersection_update(rel_files)
        seen_eids -= {f"file:{rel}" for rel in list(self.unread)}  # what was read of them earlier may no longer be what they say

        # Reap deleted files
        for stale in held.keys() - seen_eids:
            self.remove_brick(stale)
            self._file_fingerprints.pop(stale.removeprefix("file:"), None)

        made_from = (reindexed and object(), seen_eids, list(extra_edges or ()))
        if made_from != self._linked:
            here = {eid.removeprefix("file:") for eid in seen_eids}
            uses = links.between({rel: names for rel, names in self._names.items() if rel in here}, here)
            self._edges = self.replace_edges([*(extra_edges or ()), *((f"file:{a}", f"file:{b}", "imports", None) for a, b in uses)])
            self._linked = (0, *made_from[1:])
        edge_cnt = self._edges

        return {"indexed_bricks": len(seen_eids), "reindexed": reindexed, "edges": edge_cnt}

    def _now_in(self, eid: str, residency: str, scope: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE bricks SET residency = ?, scope = ? WHERE entity_id = ?", (residency, scope, eid))
            self._conn.commit()

    def has_changed(self, workspace_root: Path, rel: str) -> Optional[bool]:
        """Whether this file is another one than when it was read. None: it is gone."""
        try:
            st = os.stat(workspace_root / rel)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino) != (self._file_fingerprints.get(rel) or ())[:4]

    def _effective_allow(self, view_allow: Optional[GuardrailPredicate]) -> GuardrailPredicate:
        if view_allow is None:
            return self._guardrail_allow
        return lambda path, tags: self._guardrail_allow(path, tags) and view_allow(path, tags)

    def _allowed_bricks(self, scope: str, allow_fn: GuardrailPredicate) -> Dict[str, Dict[str, Any]]:
        where, values = ("", ()) if scope == "all" else (" WHERE scope = ?", (scope,))
        return {r["entity_id"]: dict(r) for r in self._conn.execute(f"SELECT * FROM bricks{where}", values) if allow_fn(r["path"], _tags(r["tags_json"]))}

    def _named_search(
        self, query: str, allowed_ids: Set[str], allow_fn: GuardrailPredicate, first: Optional[Mapping[str, float]] = None
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        """Files that the question means by name: a named path, then `Class.part`, then who defines the name, then who uses it.

        In a sentence only names that look like code or stand in backticks count, so a question in plain words is ranked
        as before. How many files hold a name is counted over the files this caller may see. A query that is one name and
        nothing else is meant literally: every file that holds it comes before the files that do not.
        `first`: the points by words, for a report of several lines. Of that only the best NAMED_IN_REPORT files are wanted, and no more is looked up.
        """
        paths = [without_dot_slash(p.lower()) for p in _PATH_TOKEN_RE.findall(query) if p.rsplit(".", 1)[-1].lower() in _NOISE_EXTS | _MORE_EXTS]
        rest = _PATH_TOKEN_RE.sub(lambda m: " " if without_dot_slash(m.group(0).lower()) in paths else m.group(0), query)
        parts = [tuple(re.split(r"\.|::", x)[-2:]) for x in re.findall(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)+", rest)]
        ticked = {w for x in re.findall(r"`([^`\n]+)`", rest) for w in _TOKEN_RE.findall(x)}
        names = {w for w in re.findall(r"[A-Za-z_]\w+", rest) if len(w) > 2 and (w in ticked or _CODE_NAME_RE.search(w))} | {w for x in parts for w in x}
        lone = _lone_name(query)
        if lone and not paths and not names and not parts:  # a plain word or a name like `dry-run`, and nothing else
            return self._holders(lone, allowed_ids, allow_fn)
        names |= set(_TICKED_NAME_RE.findall(query)) | ({lone} if lone else set())
        if not paths and not names:
            return {}, {}
        order = sorted(names, key=lambda w: (-len(w), w))  # the longest says most; and the same question gets the same answer each time
        many = max(4, len(allowed_ids) // 20)  # a name that more files hold leads nowhere, but to its definition
        points: Dict[str, float] = {}
        best: Dict[str, Dict[str, Any]] = {}

        def give(eid: str, value: float, chunk: Any) -> None:
            if value > points.get(eid, 0.0):
                points[eid], best[eid] = value, dict(chunk)

        def seen(rows: Iterable[Any]) -> Iterator[Any]:
            return (r for r in rows if r["brick_entity_id"] in allowed_ids and allow_fn(r["path"], _tags(r["tags_json"])))

        def enough(value: float) -> bool:
            return first is not None and sum(v >= value for v in points.values()) >= NAMED_IN_REPORT

        for r in self._conn.execute("SELECT entity_id, path FROM bricks").fetchall() if paths else ():
            low = r["path"].lower()
            if any(low == q or low.endswith("/" + q) for q in paths) and (ch := next(seen(self._pieces("brick_entity_id = ?", r["entity_id"])), None)):
                give(r["entity_id"], 4.0, ch)
        # The index says which files can define which of the names, so no other file is read.
        often = {w for w in names if self._more_files_than(many, w, allowed_ids)}
        ends = {b for _, b in parts}
        asked: Dict[str, List[str]] = {}
        for w in order:
            for r in seen(self._pieces_with(w, declared=w in often)):
                if w not in (here := asked.setdefault(r["brick_entity_id"], [])):
                    here.append(w)
        for value in (3.0, 2.0):  # first `Class.part`, which counts more, then the plain names; each time the likeliest file first
            sought = {w for w in order if (w in ends) == (value == 3.0)}
            for eid in sorted((e for e in asked if not sought.isdisjoint(asked[e])), key=lambda e: (-(first or {}).get(e, 0.0), e)):
                if enough(value):
                    break  # no other file can come before these
                chunks, here = list(seen(self._pieces("brick_entity_id = ?", eid))), [w for w in asked[eid] if w in sought]
                if value == 3.0:  # a part is only looked for where its class is spoken of
                    here = [w for w in here if any(b == w and any(a in ch["text"] for ch in chunks) for a, b in parts)]
                if here:
                    self._defines(chunks, here, often, parts, lambda points, ch, eid=eid: give(eid, points, ch), tuple(order))
        for w in () if enough(2.0) else order:
            word, uses, held = _word(w), [], set()
            for r in seen(self._pieces_with(w)):
                if (m := word.search(r["text"])) and (r["kind"] != "symbol" or w != r["symbol"] or word.search(r["text"], m.end())):
                    uses.append(r)
                    held.add(r["brick_entity_id"])
                    if len(held) > many:
                        break
            for r in uses if len(held) <= many else ():
                give(r["brick_entity_id"], 1.0 + 0.5 / len(held), r)
        if lone:
            word, any_case = _word(lone), _any_case(lone)
            rows: Dict[str, List[Any]] = {}
            for r in seen(self._pieces_with(lone, any_case=True)):
                rows.setdefault(r["brick_entity_id"], []).append(r)
            for eid, chunks in rows.items():
                had = points.get(eid, 0.0)
                holds = [ch for ch in chunks if word.search(ch["text"])]
                if holds and had < 3.0:  # a named path and `Class.part` stay in front; a definition stays before a use
                    points[eid] = 2.1 + had / 10
                    if eid not in best or not word.search(best[eid]["text"]):
                        best[eid] = dict(holds[0])
                elif not holds and had < 2.0:  # the name with other capitals: behind every file that has it as it was asked for
                    for ch in chunks:
                        if other := any_case.search(ch["text"]):
                            defines = (ch["kind"] == "symbol" and ch["symbol"] == other[0]) or next(code_names.definitions(ch["path"], ch["text"], other[0]), None) is not None
                            give(eid, 2.0 if defines else 1.9, ch)
                            if points[eid] == (2.0 if defines else 1.9) and "asked" not in best[eid]:
                                best[eid]["asked"] = [other[0]]
        shown = [lone] if lone else order
        for ch in best.values():
            ch.setdefault("asked", shown)
        return points, best

    def _pieces(self, where: str, *values: Any) -> Iterator[Any]:
        """Pieces from top to bottom."""
        return self._conn.execute(f"SELECT brick_entity_id, path, symbol, kind, text, line_start, line_end, tags_json FROM chunks WHERE {where} ORDER BY fts_rowid", values)

    def _pieces_with(self, name: str, declared: bool = False, any_case: bool = False) -> Iterator[Any]:
        """The pieces that hold this name with these capitals (or any: `any_case`); `declared`: only those that begin with it or have a word such as `const` before it."""
        if not name.isascii():  # SQLite and Python do not agree about every letter
            return self._pieces("instr(lower(text), ?)" if any_case else "instr(text, ?)", name.lower() if any_case else name)
        quoted = name.replace('"', '""')
        ask = " OR ".join([f'symbol : "{quoted}"', *(f'"{word} {quoted}"' for word in _DECLARING)]) if declared else f'"{quoted}"'
        return self._conn.execute(
            "SELECT brick_entity_id, path, c.symbol, kind, c.text, line_start, line_end, tags_json FROM chunks_fts CROSS JOIN chunks AS c ON c.fts_rowid = chunks_fts.rowid "
            f"WHERE chunks_fts MATCH ? {'' if any_case else 'AND instr(c.text, ?)'} ORDER BY chunks_fts.rowid", (ask,) if any_case else (ask, name))

    def _more_files_than(self, many: int, name: str, allowed_ids: Set[str]) -> bool:
        """Whether more files hold this name, with any capitals or endings. SQLite looks, so no text is fetched."""
        file_of, held = self._file_of(), set()
        for row in self._conn.execute(*(
            ("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", ('"' + name.replace('"', '""') + '"',)) if name.isascii() else
            ("SELECT fts_rowid FROM chunks WHERE instr(lower(text), ?)", (name.lower(),))
        )):
            if (eid := file_of[row[0]]) in allowed_ids:
                held.add(eid)
                if len(held) > many:
                    return True
        return False

    def _defines(self, chunks: Sequence[Any], names: Sequence[str], often: Set[str], parts: Sequence[Tuple[str, str]], give: Callable[[float, Any], None], among: Tuple[str, ...]) -> None:
        """Which of these names one file defines: `Class.part` 3 points, a name 2."""
        if chunks and code_names.knows(chunks[0]["path"]):
            return self._defined_here(chunks, names, often, parts, give, among)
        ends = {b for _, b in parts}
        over: List[Tuple[int, str]] = []  # the classes around a chunk, by indentation
        for ch in chunks:
            if ch["kind"] != "symbol" or not (sym := str(ch["symbol"] or "")):
                continue
            if parts:
                top = ch["text"][:200]
                depth = len(top) - len(top.lstrip())
                while over and over[-1][0] >= depth:
                    over.pop()
                if any(b == sym and any(a == n for _, n in over) for a, b in parts):
                    give(3.0, ch)
                over.append((depth, sym))
            if sym in names and sym not in ends:
                give(2.0, ch)

    def _holders(self, name: str, allowed_ids: Set[str], allow_fn: GuardrailPredicate) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        """Like `_named_search` for one name that may stand in most files: one pass, and only over the pieces with it."""
        points: Dict[str, float] = {}
        best: Dict[str, Dict[str, Any]] = {}
        word, any_case = _word(name), _any_case(name)
        for r in self._conn.execute(
            "SELECT brick_entity_id, path, symbol, kind, text, line_start, line_end, tags_json FROM chunks "
            "WHERE instr(text, ?) OR instr(lower(text), ?) ORDER BY rowid", (name, name.lower())
        ):
            eid = r["brick_entity_id"]
            if points.get(eid, 0.0) > 2.2 or eid not in allowed_ids or not allow_fn(r["path"], _tags(r["tags_json"])):
                continue
            as_asked = word.search(r["text"])
            if not (at := as_asked or any_case.search(r["text"])):
                continue
            written = at[0]
            defines = (r["kind"] == "symbol" and r["symbol"] == written) or next(code_names.definitions(r["path"], r["text"], written), None) is not None
            value = (2.3 if defines else 2.2) if as_asked else (2.0 if defines else 1.9)  # with other capitals: behind every file that has it as it was asked for
            if value > points.get(eid, 0.0):
                points[eid], best[eid] = value, {**dict(r), "asked": [written]}
        return points, best

    @staticmethod
    def _defined_here(chunks: Sequence[Any], names: Sequence[str], often: Set[str], parts: Sequence[Tuple[str, str]], give: Callable[[float, Any], None], among: Tuple[str, ...] = ()) -> None:
        """Definitions in a language that `code_names` has a pattern for: the whole file is asked, for these names only. `often`: names that many
        files hold, such as `import`; for them a quick look comes first."""
        if not any(w in ch["text"] for ch in chunks for w in names):
            return
        text = "".join(ch["text"] for ch in chunks)
        for w in names:
            if w in often and all(ch["symbol"] != w for ch in chunks) and not _declares(text, w):
                continue
            holders = {a for a, b in parts if b == w}
            for at, held in code_names.definitions(chunks[0]["path"], text, w, among):
                if holders and not holders & held:
                    continue
                for ch in chunks:  # the piece that the place lies in
                    if at < len(ch["text"]):
                        break
                    at -= len(ch["text"])
                give(3.0 if holders else 2.0, ch)

    def _stems_of(self, words: Sequence[str]) -> List[Tuple[str, str]]:
        """(word, stem) for each word, as SQLite makes the stems."""
        self._stems.execute("DELETE FROM asked")
        self._stems.executemany("INSERT INTO asked(rowid, word) VALUES (?, ?)", list(enumerate(words)))
        return [(words[row], stem) for stem, row in self._stems.execute("SELECT term, doc FROM stems ORDER BY doc, offset").fetchall()]

    def _file_of(self) -> Dict[int, str]:
        if self._piece_of is None:
            self._piece_of = {r[0]: r[1] for r in self._conn.execute("SELECT fts_rowid, brick_entity_id FROM chunks")}
        return self._piece_of

    def _asked_words(self, query: str) -> Dict[str, float]:
        """The words of a question that can say something, each stem once, with their weight. If there are only small words, all of them."""
        first, _, rest = query.strip().partition("\n")
        out: Dict[str, float] = {}
        small: Dict[str, float] = {}
        seen: Set[str] = set()
        for text, weight in ((first, FIRST_LINE), (rest, 1.0)):
            for word, stem in self._stems_of(re.findall(r"\w+", with_parts(_ADDRESS_RE.sub(" ", text) if rest else text))):
                if stem not in seen:
                    seen.add(stem)
                    (small if stem in self._small or len(stem) < 2 else out)[word] = weight
        return out or small

    def _word_search(self, query: str, allowed_ids: Set[str]) -> "_Found":
        """Points for the words of the question. A piece has the sum of its words (bm25); a file has its best piece and the words in its path."""
        file_of, words = self._file_of(), self._asked_words(query)
        in_text: Dict[str, Dict[int, float]] = {}
        in_path: Dict[str, Set[str]] = {}
        worth: Dict[str, float] = {}
        held: Dict[str, List[int]] = {}
        of = max(1, len(allowed_ids))
        for word, weight in words.items():
            held[word] = [r[0] for r in self._conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{word}"',))]
            in_path[word] = {file_of[r[0]] for r in self._conn.execute("SELECT rowid FROM paths_fts WHERE paths_fts MATCH ?", (f'"{word}"',))} & allowed_ids
            files = len({file_of[row] for row in held[word]} & allowed_ids | in_path[word])
            worth[word] = weight * math.log(1 + (of - files + 0.5) / (files + 0.5)) if files else 0.0
        some = [w for w in held if worth[w]]
        for word in [w for w in some if worth[w] > words[w] * math.log(2)] or some:  # one that more than half of the files hold leads nowhere
            # SQLite weighs a word by the pieces that hold it. Here files count: a long file has many pieces.
            of_all = len(held[word])
            by_pieces = max(1e-6, math.log((len(file_of) - of_all + 0.5) / (of_all + 0.5)))
            in_text[word] = {row: -points / by_pieces * worth[word] for row, points in self._conn.execute(
                f"SELECT rowid, bm25(chunks_fts, {SYMBOL}, 1.0) FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{word}"',))}
        total: Dict[int, float] = {}
        for rows_of in in_text.values():
            for row, points in rows_of.items():
                total[row] = total.get(row, 0.0) + points
        best: Dict[str, List[Tuple[float, int]]] = {}
        for row, points in total.items():
            if (eid := file_of[row]) in allowed_ids:
                top = best.setdefault(eid, [])
                if len(top) < 3 or points > top[2][0]:
                    top.append((points, row))
                    top.sort(key=lambda x: (-x[0], x[1]))
                    del top[3:]
        found = _Found({eid: top[0][0] for eid, top in best.items()}, {eid: [row for _, row in top] for eid, top in best.items()}, total, {}, {})
        first = {rows[0]: eid for eid, rows in found.best.items()}
        for word, rows_of in in_text.items():
            for row in rows_of.keys() & first.keys():
                found.held.setdefault(first[row], []).append((rows_of[row], word))
        for word, eids in in_path.items():
            for eid in eids:
                found.in_path.setdefault(eid, []).append(word)
                found.points[eid] = found.points.get(eid, 0.0) + PATH * worth[word]
        return found

    def _texts(self, pieces: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for at in range(0, len(pieces), 900):
            some = pieces[at : at + 900]
            for r in self._conn.execute(
                "SELECT fts_rowid, chunk_id, brick_entity_id, path, symbol, text, line_start, line_end, tags_json "
                f"FROM chunks WHERE fts_rowid IN ({','.join('?' * len(some))})", some,
            ):
                out[r["fts_rowid"]] = dict(r)
        return out

    def _by_links(self, points: Mapping[str, float], seeds: Collection[str], allowed_ids: Set[str], hops: int) -> Dict[str, Tuple[float, str]]:
        """file -> (points that it is worth by its best link, the file at the other end). `seeds` count as much as the best file."""
        out: Dict[str, Tuple[float, str]] = {}
        best = max(points.values(), default=0.0) or 1.0
        program = [e for e in points if is_program(e.removeprefix("file:"))] or points  # a project of texts has links too
        start = {eid: points[eid] for eid in sorted(program, key=lambda e: (-points[e], e))[:LINK_FROM]}
        start.update((eid, best) for eid in seeds)
        for _ in range(hops):
            reached: Dict[str, float] = {}
            for eid, worth in start.items():
                near: Dict[str, float] = {}
                for r in self._conn.execute(
                    "SELECT dst AS other, weight FROM graph_edges WHERE src = ? UNION ALL SELECT src, weight FROM graph_edges WHERE dst = ?", (eid, eid)
                ):
                    if r["other"] in allowed_ids and r["other"] != eid:
                        near[r["other"]] = max(near.get(r["other"], 0.0), float(r["weight"]))
                for other, weight in near.items():
                    got = LINK * weight * worth / math.sqrt(len(near))
                    if got > out.get(other, (0.0, ""))[0]:
                        out[other] = got, eid
                        reached[other] = got
            start = reached
        return out

    def _sections(self, eid: str, found: "_Found", named: Optional[Mapping[str, Any]], score: Callable[[float, bool], float]) -> List[Dict[str, Any]]:
        """The sections of a long file that hold words of the question, best first, or its first one. `named`: the piece with a name that was asked for."""
        rows = self._conn.execute("SELECT fts_rowid, char_start, char_end, line_start, line_end FROM chunks WHERE brick_entity_id = ? ORDER BY fts_rowid", (eid,)).fetchall()
        out = []
        for a, b in pieces.sections([(r["char_start"], r["char_end"]) for r in rows]):
            best = max(found.pieces.get(r["fts_rowid"], 0.0) for r in rows[a:b])
            has_name = named is not None and rows[a]["line_start"] <= int(named["line_start"]) <= rows[b - 1]["line_end"]
            if best > 0 or has_name or eid not in found.best and not a:
                start, end = rows[a]["char_start"], rows[b - 1]["char_end"]
                out.append({"start": start, "end": end, "line_start": rows[a]["line_start"], "line_end": rows[b - 1]["line_end"],
                            "est_tokens": max(1, (end - start) // 4), "score": score(best, has_name)})
        return sorted(out, key=lambda p: (-p["score"], p["start"]))

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        hops: int = 1,
        top_k: int = 10,
        skip: int = 0,
        seed_entities: Optional[Sequence[str]] = None,
        exclude_entity_ids: Optional[Sequence[str]] = None,
        view_allow: Optional[GuardrailPredicate] = None,
        view_asks_all: bool = False,
    ) -> Dict[str, Any]:
        """Files by names, words and links, best first (see the head of this module).

        `skip`: leave out the first so many hits, to get the next ones. `hops`: 0 without links, 2 also links of linked files.
        `view_asks_all`: `view_allow` begins with what the filter of the index asks, so that one is not asked before it.
        A hit says why it is there (`because`), and a file longer than LONG has its fitting `sections`.
        """
        t0 = time.perf_counter()
        eff_scope = scope if scope in ("all", "workspace", "libraries") else "all"
        eff_hops = max(0, min(2, int(hops)))
        eff_k, skip = max(1, int(top_k)), max(0, int(skip))
        ask_once: Dict[Tuple[str, Tuple[str, ...]], bool] = {}  # one answer per file for this one search, not longer
        ask = view_allow if view_asks_all and view_allow is not None else self._effective_allow(view_allow)

        def allow_fn(path: str, tags: Sequence[str]) -> bool:
            key = (path, tuple(tags))
            if key not in ask_once:
                ask_once[key] = ask(path, tags)
            return ask_once[key]

        excl = set(exclude_entity_ids or ())

        with self._lock:
            bricks_map = self._allowed_bricks(eff_scope, allow_fn)
            allowed_ids = set(bricks_map.keys())
            if not allowed_ids:
                return {
                    "ok": True,
                    "query": query,
                    "scope": eff_scope,
                    "hops": eff_hops,
                    "total_candidates": 0,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "hits": [],
                }

            found = self._word_search(query, allowed_ids)
            linked = self._by_links(found.points, [s for s in seed_entities or () if s in allowed_ids], allowed_ids, eff_hops)
            long = "\n" in query.strip()
            named, named_chunks = self._named_search(query, allowed_ids, allow_fn, found.points if long else None)
            if long:  # it names many things on the way; the others count by their words
                named = {eid: named[eid] for eid in sorted(named, key=lambda e: (-named[e], -found.points.get(e, 0.0), e))[:NAMED_IN_REPORT]}
                named_chunks = {eid: named_chunks[eid] for eid in named}
            best = max([*found.points.values(), *(points for points, _ in linked.values())], default=0.0) or 1.0
            totals: Dict[str, float] = {}
            parts: Dict[str, Dict[str, float]] = {}
            for eid in (found.points.keys() | linked.keys() | named.keys()) - excl:
                by_words, by_link, by_name = found.points.get(eid, 0.0), linked.get(eid, (0.0, ""))[0], named.get(eid, 0.0)
                parts[eid] = {k: round(v, 5) for k, v in (("fts5", by_words), ("ppr_graph", by_link), ("named", by_name)) if v}
                totals[eid] = by_name + BEHIND_NAMES * max(by_words, by_link) / best  # what is asked for by name stands before what only shares words

            ranked_eids = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[skip:skip + eff_k]
            texts = self._texts([row for eid, _ in ranked_eids for row in found.best.get(eid, ())])
            hits: List[Dict[str, Any]] = []
            for eid, total_score in ranked_eids:
                b = bricks_map[eid]
                matched_syms: List[str] = []
                fitting = [texts[row] for row in found.best.get(eid, ())]
                best_ch = named_chunks.get(eid) or (fitting[0] if fitting else None)
                for ch in fitting:
                    s = str(ch.get("symbol") or "").strip()
                    if s and s not in matched_syms:
                        matched_syms.append(s)
                if best_ch:
                    s = str(best_ch.get("symbol") or "").strip()
                    if s and s not in matched_syms:
                        matched_syms.insert(0, s)
                    snippet = " ".join(str(best_ch.get("text") or "").split())[:180]
                    l0 = int(best_ch.get("line_start") or 1)
                    l1 = int(best_ch.get("line_end") or l0)
                else:
                    snippet = "none of the words, but " + found.reason(eid, linked.get(eid), False) if eid in linked else "its name fits"
                    l0, l1 = 1, 1

                hits.append({
                    "entity_id": eid,
                    "path": b["path"],
                    "scope": b["scope"],
                    "residency": b["residency"],
                    "est_tokens": int(b["est_tokens"]),
                    "score": round(total_score, 5),
                    "rrf_breakdown": parts[eid],
                    "because": found.reason(eid, linked.get(eid), eid in named),
                    "matched_symbols": matched_syms[:4],
                    "snippet": snippet,
                    "line_start": l0,
                    "line_end": l1,
                })
                if int(b["est_tokens"]) > LONG:
                    in_path = found.points.get(eid, 0.0) - (found.pieces[found.best[eid][0]] if eid in found.best else 0.0)

                    def score(points: float, has_name: bool, eid: str = eid, in_path: float = in_path) -> float:  # as for a whole file
                        name = named.get(eid, 0.0) if has_name or named.get(eid) == 4.0 else 0.0  # 4.0: the file itself was named
                        return round(name + BEHIND_NAMES * max(points + in_path, linked.get(eid, (0.0, ""))[0]) / best, 5)

                    hits[-1]["sections"] = self._sections(eid, found, named_chunks.get(eid), score)
                line = _line_with(best_ch, best_ch["asked"]) if best_ch and "asked" in best_ch else None
                if line:  # the line with the name, also when it is far down in a long piece
                    at = "L{}: {}".format(*line)
                    hits[-1]["at"] = at
                    if not any(w in snippet and _word(w).search(snippet) for w in best_ch["asked"]):
                        hits[-1]["snippet"] = at

            return {
                "ok": True,
                "query": query,
                "scope": eff_scope,
                "hops": eff_hops,
                "total_candidates": len(allowed_ids),
                "found": len(totals),
                "skipped": skip,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "hits": hits,
            }
