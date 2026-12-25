"""Hardened Hybrid GraphRAG Search Index (`mem.search`) for KVLink Studio.

Ports the Mythos 5.2–audited `v1.1` retrieval engine from `kv_graphrag_os/hybrid_index.py`
using strictly Python stdlib (`sqlite3` FTS5 + hub-normalized 1-hop PPR + RRF):
  - External SQLite DB strictly outside the workspace (`<state_dir>/mem_search_<ws_sha>.db`).
  - Exact 5-arg FTS5 `bm25(chunks_fts, 0.0, 0.0, 1.0, 3.0, 1.0)` matching all 5 columns
    (`chunk_id UNINDEXED`, `brick_entity_id UNINDEXED`, `path`, `symbol`, `text`).
  - Pool-before-`LIMIT` across chunks + exact-symbol/path priority boost.
  - Hub-normalized `1-hop` Personalized PageRank (`w / sqrt(deg(v))`) over allowed
    `StudioGraph` & import edges (surfaces multi-hop bridge files with zero lexical overlap).
  - Same-DB two-view guardrail noninterference: denied paths never enter SQLite, and
    per-request `view_allow(path, tags)` filters bricks, chunks, AND PPR edges at query time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from kvlink.paths import owner_only, without_dot_slash
from kvlink.studio import code_names
from kvlink.studio.file_tags import settled

DEFAULT_RRF_K: int = 60
WORD_PIECES, WORD_FILES = 500, 30  # so many get points for their words. Points for every file: the right one fell in 11 of 600 plain questions, rose in none (Dec 25)
FEW_NAMES: int = 4  # up to here SQLite finds the files with a name faster than we do with all texts fetched (2,500 files, Dec 23)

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

_PY_SYM_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RS_SYM_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]*)")
_JS_SYM_RE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_TICKED_NAME_RE = re.compile(r"`([^`\s]*\w[^`\s]*)`")


def _word(name: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")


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
        esc = re.escape(w)
        m = re.search(rf"(?m)^[ \t]*[\"']?(?<!\w){esc}(?!\w)[\"']?[ \t]*[:=]", text) or _word(w).search(text)
        if m:
            start = text.rfind("\n", 0, m.start()) + 1
            end = text.find(w, m.start())
            start = max(start, end - 60)  # a very long line: around the name
            shown = " ".join(text[start:start + 400].split())[:180]
            return int(chunk["line_start"]) + text.count("\n", 0, end), shown
    return None


_MD_HDR_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))")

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


def chunk_source_text(
    rel_path: str,
    text: str,
    *,
    max_chunks: Optional[int] = None,
    max_chunk_chars: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Extract fine-grained symbol / heading chunks from code or Markdown files (Wave U5: default truncation OFF)."""
    lines = text.splitlines()
    if not lines:
        return []
    ext = Path(rel_path).suffix.lower()
    anchors: List[Tuple[int, str, str]] = []  # (0-based line_idx, kind, symbol)

    for idx, ln in enumerate(lines):
        if ext in (".py", ".pyi"):
            m = _PY_SYM_RE.match(ln)
            if m:
                anchors.append((idx, "symbol", m.group(1)))
        elif ext in (".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu"):
            m = _RS_SYM_RE.match(ln)
            if m:
                anchors.append((idx, "symbol", m.group(1)))
        elif ext in (".js", ".mjs", ".ts", ".tsx", ".jsx"):
            m = _JS_SYM_RE.match(ln)
            if m:
                anchors.append((idx, "symbol", m.group(1)))
        elif ext in (".md", ".markdown"):
            m = _MD_HDR_RE.match(ln)
            if m:
                anchors.append((idx, "heading", m.group(2).strip()))

    def _maybe_clip(s: str) -> str:
        if max_chunk_chars is not None and max_chunk_chars > 0:
            return s[:max_chunk_chars]
        return s

    if not anchors:
        body = _maybe_clip(text)
        return [{
            "kind": "file",
            "symbol": Path(rel_path).stem,
            "text": body,
            "line_start": 1,
            "line_end": len(lines),
        }]

    chunks: List[Dict[str, Any]] = []
    # Include leading module header / imports if first anchor isn't line 0
    if anchors[0][0] > 0:
        lead = _maybe_clip("\n".join(lines[: anchors[0][0]]))
        if lead.strip():
            chunks.append({
                "kind": "header",
                "symbol": Path(rel_path).stem,
                "text": lead,
                "line_start": 1,
                "line_end": anchors[0][0],
            })

    iter_anchors = anchors[:max_chunks] if (max_chunks is not None and max_chunks > 0) else anchors
    for i, (start_idx, kind, sym) in enumerate(iter_anchors):
        end_idx = anchors[i + 1][0] if (i + 1) < len(anchors) else len(lines)
        body = _maybe_clip("\n".join(lines[start_idx:end_idx]))
        chunks.append({
            "kind": kind,
            "symbol": sym,
            "text": body,
            "line_start": start_idx + 1,
            "line_end": max(start_idx + 1, end_idx),
        })
    return chunks


def _tags(kept: Optional[str]) -> List[str]:
    return json.loads(kept) if kept and kept != "[]" else []  # nearly every piece of a file has none


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


class StudioMemSearchIndex:
    """Thread-safe external SQLite Hybrid GraphRAG index (`Exact + 5-arg FTS5 + 1-hop PPR`)."""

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
        self._py_imports_cache: Dict[str, List[str]] = {}  # entity_id -> list[module]
        self._fresh: Set[str] = set()  # read so soon after a change that the next one may have left the same time: read once more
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

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA secure_delete=ON")  # what is taken out of the index is overwritten, not only marked as free
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
            cur.executescript(
                """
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
                    tags_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_brick ON chunks(brick_entity_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_symbol_low ON chunks(lower(symbol));
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    brick_entity_id UNINDEXED,
                    path,
                    symbol,
                    text,
                    tokenize="unicode61 tokenchars '_'"
                );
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
                cur.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('secure-delete', 1)")
            except sqlite3.Error:
                pass  # SQLite before 3.42
            self._conn.commit()

    def set_guardrail_filter(self, guardrail_allow: GuardrailPredicate) -> int:
        with self._lock:
            self._guardrail_allow = guardrail_allow
            return self.purge_denied()

    def purge_denied(self) -> int:
        """Purge any denied chunks/bricks/edges from SQLite immediately."""
        with self._lock:
            cur = self._conn.cursor()
            purged = 0
            affected: Set[str] = set()
            for r in cur.execute("SELECT chunk_id, fts_rowid, brick_entity_id, path, tags_json FROM chunks").fetchall():
                tags = _tags(r["tags_json"])
                if not self._guardrail_allow(r["path"], tags):
                    cur.execute("DELETE FROM chunks_fts WHERE rowid = ?", (r["fts_rowid"],))
                    cur.execute("DELETE FROM chunks WHERE chunk_id = ?", (r["chunk_id"],))
                    affected.add(r["brick_entity_id"])
                    purged += 1

            denied_bricks: List[str] = []
            for b in cur.execute("SELECT entity_id, path, tags_json FROM bricks").fetchall():
                eid = b["entity_id"]
                btags = _tags(b["tags_json"])
                if not self._guardrail_allow(b["path"], btags):
                    denied_bricks.append(eid)
                elif eid in affected:
                    cnt = cur.execute("SELECT COUNT(*) AS c FROM chunks WHERE brick_entity_id = ?", (eid,)).fetchone()["c"]
                    if cnt == 0:
                        denied_bricks.append(eid)

            for eid in denied_bricks:
                for cr in cur.execute("SELECT fts_rowid FROM chunks WHERE brick_entity_id = ?", (eid,)).fetchall():
                    cur.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cr["fts_rowid"],))
                cur.execute("DELETE FROM chunks WHERE brick_entity_id = ?", (eid,))
                cur.execute("DELETE FROM bricks WHERE entity_id = ?", (eid,))
                cur.execute("DELETE FROM graph_edges WHERE src = ? OR dst = ?", (eid, eid))
                self._file_fingerprints.pop(eid.removeprefix("file:"), None)

            self._conn.commit()
            return max(purged, len(denied_bricks))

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
            for cr in cur.execute("SELECT fts_rowid FROM chunks WHERE brick_entity_id = ?", (entity_id,)).fetchall():
                cur.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cr["fts_rowid"],))
            cur.execute("DELETE FROM chunks WHERE brick_entity_id = ?", (entity_id,))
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
                expanded = " ".join(tokenize_code_and_prose(sym))
                cur.execute(
                    "INSERT INTO chunks_fts(chunk_id, brick_entity_id, path, symbol, text) VALUES (?, ?, ?, ?, ?)",
                    (cid, entity_id, rel_path, f"{sym} {expanded}".strip(), ch["text"]),
                )
                fts_rowid = int(cur.lastrowid)
                cur.execute(
                    """
                    INSERT INTO chunks(
                        chunk_id, fts_rowid, brick_entity_id, path, scope, kind, symbol, text,
                        line_start, line_end, tags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    ),
                )
                inserted += 1
            if commit:
                self._conn.commit()
            return inserted

    def remove_brick(self, entity_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            for cr in cur.execute("SELECT fts_rowid FROM chunks WHERE brick_entity_id = ?", (entity_id,)).fetchall():
                cur.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cr["fts_rowid"],))
            cur.execute("DELETE FROM chunks WHERE brick_entity_id = ?", (entity_id,))
            cur.execute("DELETE FROM bricks WHERE entity_id = ?", (entity_id,))
            cur.execute("DELETE FROM graph_edges WHERE src = ? OR dst = ?", (entity_id, entity_id))
            self._py_imports_cache.pop(entity_id, None)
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
        py_module_to_eid: Dict[str, str] = {}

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

            if rel.endswith(".py"):
                mod = rel[:-3].replace("/", ".")
                py_module_to_eid[mod] = eid
                if mod.endswith(".__init__"):
                    py_module_to_eid[mod[:-9]] = eid
                py_module_to_eid[rel[:-3].rpartition("/")[2]] = eid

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
                if rel.endswith(".py"):
                    imps: List[str] = []
                    for ln in txt.splitlines():
                        m = _PY_IMPORT_RE.match(ln)
                        if m:
                            imps.append((m.group(1) or m.group(2) or "").strip())
                    if imps:
                        self._py_imports_cache[eid] = imps
                    else:
                        self._py_imports_cache.pop(eid, None)
            elif held.get(eid, (res, scope))[:2] != (res, scope):
                self._now_in(eid, res, scope)

        self.unread.intersection_update(rel_files)
        self._fresh.intersection_update(rel_files)
        seen_eids -= {f"file:{rel}" for rel in list(self.unread)}  # what was read of them earlier may no longer be what they say

        # Reap deleted files
        for stale in held.keys() - seen_eids:
            self.remove_brick(stale)
            self._file_fingerprints.pop(stale.removeprefix("file:"), None)

        # Build edges from cached Python imports + caller-supplied StudioGraph edges
        all_edges: List[Tuple[str, str, str, Optional[float]]] = list(extra_edges or ())
        for src_eid, imps in list(self._py_imports_cache.items()):
            if src_eid not in seen_eids:
                continue
            for imp in imps:
                tgt = py_module_to_eid.get(imp) or py_module_to_eid.get(imp.split(".")[-1])
                if tgt and tgt != src_eid:
                    all_edges.append((src_eid, tgt, "imports", EDGE_WEIGHTS["imports"]))
        edge_cnt = self.replace_edges(all_edges)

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
        cur = self._conn.cursor()
        if scope == "all":
            rows = cur.execute("SELECT * FROM bricks").fetchall()
        else:
            rows = cur.execute("SELECT * FROM bricks WHERE scope = ?", (scope,)).fetchall()
        allowed_chunk_bricks: Set[str] = set()
        for cr in cur.execute("SELECT DISTINCT brick_entity_id, path, tags_json FROM chunks").fetchall():
            tags = _tags(cr["tags_json"])
            if allow_fn(cr["path"], tags):
                allowed_chunk_bricks.add(cr["brick_entity_id"])
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            eid = r["entity_id"]
            btags = _tags(r["tags_json"])
            if eid in allowed_chunk_bricks and allow_fn(r["path"], btags):
                out[eid] = dict(r)
        return out

    def _exact_match_search(
        self, query: str, allowed_ids: Set[str], allow_fn: GuardrailPredicate
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        raw_paths = {p.lower() for p in _PATH_TOKEN_RE.findall(query)}
        raw_syms = {m.lower() for m in _TOKEN_RE.findall(query) if len(m) >= 3 and m.lower() not in _NOISE_EXTS}
        if not raw_paths and not raw_syms:
            return {}, {}
        cur = self._conn.cursor()
        scores: Dict[str, float] = {}
        best_chunk: Dict[str, Dict[str, Any]] = {}
        # Only the columns that stand before the text: for those behind it SQLite reads the text too, of the whole project.
        for r in cur.execute("SELECT chunk_id, brick_entity_id, path, symbol FROM chunks").fetchall():
            eid = r["brick_entity_id"]
            if eid not in allowed_ids:
                continue
            s_low = (r["symbol"] or "").lower()
            sc = 0.0
            if raw_paths:
                p_low = r["path"].lower()
                if any(p_low == rp or p_low.endswith("/" + rp) for rp in raw_paths):
                    sc = 2.0
            if s_low and (s_low in raw_syms or ("." in s_low and s_low.split(".")[-1] in raw_syms)):
                sc = max(sc, 1.5 if "." in s_low else 1.2)
            if sc > scores.get(eid, 0.0):
                chunk = cur.execute(
                    "SELECT chunk_id, brick_entity_id, path, symbol, text, line_start, line_end, tags_json FROM chunks WHERE chunk_id = ?", (r["chunk_id"],)
                ).fetchone()
                if allow_fn(chunk["path"], _tags(chunk["tags_json"])):
                    scores[eid] = sc
                    best_chunk[eid] = dict(chunk)
        return scores, best_chunk

    def _named_search(
        self, query: str, allowed_ids: Set[str], allow_fn: GuardrailPredicate
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        """Files that the question means by name: a named path, then `Class.part`, then who defines the name, then who uses it.

        In a sentence only names that look like code or stand in backticks count, so a question in plain words is ranked
        as before. How many files hold a name is counted over the files this caller may see. A query that is one name and
        nothing else is meant literally: every file that holds it comes before the files that do not.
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
        rows: Dict[str, List[Any]] = {}
        pieces = "SELECT brick_entity_id, path, symbol, kind, text, line_start, line_end, tags_json FROM chunks"
        if len(names) <= FEW_NAMES:  # files without any of the names or paths can get no point below
            some = self._files_with(names, paths, lone) & allowed_ids
            found = (r for eid in some for r in self._conn.execute(f"{pieces} WHERE brick_entity_id = ? ORDER BY rowid", (eid,)).fetchall())
        else:
            found = iter(self._conn.execute(f"{pieces} ORDER BY rowid"))
        for r in found:  # the pieces of a file are written in one go, from top to bottom
            if r["brick_entity_id"] in allowed_ids and allow_fn(r["path"], _tags(r["tags_json"])):
                rows.setdefault(r["brick_entity_id"], []).append(r)
        points: Dict[str, float] = {}
        best: Dict[str, Dict[str, Any]] = {}

        def give(eid: str, value: float, chunk: Any) -> None:
            if value > points.get(eid, 0.0):
                points[eid], best[eid] = value, dict(chunk)

        uses = {w: [] for w in names}  # type: Dict[str, List[Tuple[str, Dict[str, Any]]]]
        word = {w: _word(w) for w in names}
        for eid, chunks in rows.items():
            low = chunks[0]["path"].lower()
            if any(low == q or low.endswith("/" + q) for q in paths):
                give(eid, 4.0, chunks[0])
            patterns = code_names.knows(low)
            if patterns:
                self._defined_here(chunks, names, parts, lambda value, ch, eid=eid: give(eid, value, ch))
            over: List[Tuple[int, str]] = []  # the classes around a chunk, by indentation
            for ch in chunks:
                text, sym = ch["text"], str(ch["symbol"] or "") if ch["kind"] == "symbol" else ""
                if sym and not patterns and parts:
                    first = text[:200]
                    depth = len(first) - len(first.lstrip())
                    while over and over[-1][0] >= depth:
                        over.pop()
                    if any(b == sym and any(a == n for _, n in over) for a, b in parts):
                        give(eid, 3.0, ch)
                    over.append((depth, sym))
                if sym in names and not patterns and not any(b == sym for _, b in parts):
                    give(eid, 2.0, ch)
                for w in names:
                    if w in text and len(word[w].findall(text)) > (w == sym):
                        uses[w].append((eid, ch))
        for w, found in uses.items():
            held = {eid for eid, _ in found}
            if len(held) <= max(4, len(allowed_ids) // 20):  # a name that many files hold leads nowhere
                for eid, ch in found:
                    give(eid, 1.0 + 0.5 / len(held), ch)
        if lone:
            any_case = _any_case(lone)
            for eid, chunks in rows.items():
                had = points.get(eid, 0.0)
                holds = [ch for ch in chunks if word[lone].search(ch["text"])]
                if holds and had < 3.0:  # a named path and `Class.part` stay in front; a definition stays before a use
                    points[eid] = 2.1 + had / 10
                    if eid not in best or not word[lone].search(best[eid]["text"]):
                        best[eid] = dict(holds[0])
                elif not holds and had < 2.0:  # the name with other capitals: behind every file that has it as it was asked for
                    for ch in chunks:
                        if other := any_case.search(ch["text"]):
                            defines = (ch["kind"] == "symbol" and ch["symbol"] == other[0]) or next(code_names.definitions(ch["path"], ch["text"], other[0]), None) is not None
                            give(eid, 2.0 if defines else 1.9, ch)
                            if points[eid] == (2.0 if defines else 1.9) and "asked" not in best[eid]:
                                best[eid]["asked"] = [other[0]]
        shown = [lone] if lone else sorted(names, key=lambda w: (-len(w), w))
        for ch in best.values():
            ch.setdefault("asked", shown)
        return points, best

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

    def _files_with(self, names: Set[str], paths: Sequence[str], any_case: str = "") -> Set[str]:
        """The files that hold one of these names (`any_case`: with any capitals), or have one of these paths. SQLite looks, so no text has to be fetched."""
        out: Set[str] = set()
        if paths:
            for r in self._conn.execute("SELECT DISTINCT brick_entity_id, path FROM chunks"):
                low = r["path"].lower()
                if any(low == q or low.endswith("/" + q) for q in paths):
                    out.add(r["brick_entity_id"])
        if names:
            holds = " OR ".join(["instr(text, ?)"] * len(names) + ["instr(lower(text), ?)"] * bool(any_case))
            asked = (*names, *([any_case.lower()] if any_case else ()))
            out.update(r["brick_entity_id"] for r in self._conn.execute(f"SELECT DISTINCT brick_entity_id FROM chunks WHERE {holds}", asked))
        return out

    @staticmethod
    def _defined_here(chunks: Sequence[Any], names: Set[str], parts: Sequence[Tuple[str, str]], give: Callable[[float, Any], None]) -> None:
        """Definitions in a language that `code_names` has a pattern for: the whole file is asked, for these names only."""
        if not any(w in ch["text"] for ch in chunks for w in names):
            return
        text = "\n".join(ch["text"] for ch in chunks)
        for w in names:
            holders = {a for a, b in parts if b == w}
            for at, held in code_names.definitions(chunks[0]["path"], text, w):
                if holders and not holders & held:
                    continue
                for ch in chunks:  # the piece that the place lies in
                    if at <= len(ch["text"]):
                        break
                    at -= len(ch["text"]) + 1
                give(3.0 if holders else 2.0, ch)

    def _fts_search(self, query: str, allowed_ids: Set[str], allow_fn: GuardrailPredicate) -> Tuple[Dict[str, float], Dict[str, List[int]], Set[str]]:
        """(file -> how well its best piece fits, file -> its three best pieces, those that come last) for every file that fits and may be seen.

        The best WORD_PIECES pieces give points, and more of them until WORD_FILES files have some: one long file must not take the
        places of the others. The files after them stand behind all that have points.
        """
        toks = list(dict.fromkeys(tokenize_code_and_prose(query)))
        if not toks or not allowed_ids:
            return {}, {}, set()
        fts_expr = " OR ".join(f'"{t}"' for t in toks)
        scores: Dict[str, float] = {}
        pieces: Dict[str, List[int]] = {}
        last: Set[str] = set()
        counted = 0
        try:
            for r in self._conn.execute(
                """
                SELECT c.fts_rowid, c.brick_entity_id, c.path, c.tags_json, bm25(chunks_fts, 0.0, 0.0, 1.0, 3.0, 1.0) AS rank_score
                FROM chunks_fts
                JOIN chunks c ON c.fts_rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                """,
                (fts_expr,),
            ):
                eid = r["brick_entity_id"]
                if eid not in allowed_ids or not allow_fn(r["path"], _tags(r["tags_json"])):
                    continue
                if eid not in pieces:
                    if counted >= WORD_PIECES and len(pieces) >= WORD_FILES:
                        last.add(eid)
                    pieces[eid], scores[eid] = [], max(0.0, 1e-6 - float(r["rank_score"]))
                if len(pieces[eid]) < 3:
                    pieces[eid].append(r["fts_rowid"])
                counted += 1
        except sqlite3.OperationalError:
            return {}, {}, set()
        return scores, pieces, last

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

    def _ppr_graph_search(
        self,
        seed_weights: Dict[str, float],
        allowed_ids: Set[str],
        *,
        hops: int = 1,
        alpha: float = 0.50,
        iterations: int = 16,
    ) -> Dict[str, float]:
        """Hub-normalized Personalized PageRank over strictly allowed typed edges."""
        if not seed_weights or hops <= 0 or not allowed_ids:
            return {}
        cur = self._conn.cursor()
        edge_rows = cur.execute("SELECT src, dst, rel, weight FROM graph_edges").fetchall()
        pair_w: Dict[Tuple[str, str], float] = {}
        for r in edge_rows:
            s, d, w = r["src"], r["dst"], float(r["weight"])
            if s not in allowed_ids or d not in allowed_ids or s == d:
                continue
            pair_w[(s, d)] = max(pair_w.get((s, d), 0.0), w)
            pair_w[(d, s)] = max(pair_w.get((d, s), 0.0), w * 0.85)

        raw_adj: Dict[str, List[Tuple[str, float]]] = {}
        deg: Dict[str, float] = {}
        for (u, v), w in pair_w.items():
            raw_adj.setdefault(u, []).append((v, w))
            deg[u] = deg.get(u, 0.0) + w

        frontier = {s for s in seed_weights if s in allowed_ids}
        active_nodes = set(frontier)
        for _ in range(hops):
            nxt: Set[str] = set()
            for u in frontier:
                for v, _ in raw_adj.get(u, ()):
                    if v not in active_nodes:
                        nxt.add(v)
            active_nodes |= nxt
            frontier = nxt
        if not any(raw_adj.get(u) for u in active_nodes):
            return {}

        adj: Dict[str, List[Tuple[str, float]]] = {}
        for u in active_nodes:
            nbrs = [
                (v, w / math.sqrt(max(1.0, deg.get(v, 1.0))))
                for v, w in raw_adj.get(u, ())
                if v in active_nodes
            ]
            if nbrs:
                adj[u] = nbrs

        total_seed = sum(max(0.0, w) for u, w in seed_weights.items() if u in active_nodes)
        if total_seed <= 1e-12:
            return {}
        teleport = {u: max(0.0, w) / total_seed for u, w in seed_weights.items() if u in active_nodes}
        rank = dict(teleport)

        for _ in range(iterations):
            nxt_rank: Dict[str, float] = {u: alpha * teleport.get(u, 0.0) for u in active_nodes}
            for u, ru in rank.items():
                if ru <= 1e-12:
                    continue
                nbrs = adj.get(u)
                if not nbrs:
                    for t_node, tw in teleport.items():
                        nxt_rank[t_node] = nxt_rank.get(t_node, 0.0) + (1.0 - alpha) * ru * tw
                    continue
                w_sum = sum(w for _, w in nbrs)
                if w_sum <= 1e-12:
                    continue
                for v, w in nbrs:
                    nxt_rank[v] = nxt_rank.get(v, 0.0) + (1.0 - alpha) * ru * (w / w_sum)
            rank = nxt_rank
        return {u: sc for u, sc in rank.items() if sc > 1e-6}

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
        """Run Hybrid GraphRAG RRF (`Exact + 5-arg FTS5 + Hub-Normalized 1-hop PPR`).

        `skip`: leave out the first so many hits, to get the next ones.
        `view_asks_all`: `view_allow` begins with what the filter of the index asks, so that one is not asked before it.
        """
        t0 = time.perf_counter()
        eff_scope = scope if scope in ("all", "workspace", "libraries") else "all"
        eff_hops = max(0, min(2, int(hops)))
        eff_k, skip = max(1, int(top_k)), max(0, int(skip))
        w = {"exact": 2.2, "fts5": 1.1, "ppr_graph": 1.0}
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

            exact_scores, exact_chunks = self._exact_match_search(query, allowed_ids, allow_fn)
            fts_scores, fts_pieces, last = self._fts_search(query, allowed_ids, allow_fn)

            ppr_seeds: Dict[str, float] = {}
            for sid in seed_entities or ():
                if sid in allowed_ids:
                    ppr_seeds[sid] = ppr_seeds.get(sid, 0.0) + 1.5
            for eid, _ in sorted(exact_scores.items(), key=lambda x: x[1], reverse=True)[:4]:
                ppr_seeds[eid] = ppr_seeds.get(eid, 0.0) + 1.4
            for eid, _ in sorted(fts_scores.items(), key=lambda x: x[1], reverse=True)[:5]:
                ppr_seeds[eid] = ppr_seeds.get(eid, 0.0) + 1.0

            ppr_scores = self._ppr_graph_search(ppr_seeds, allowed_ids, hops=eff_hops)

            channels = {"exact": exact_scores, "fts5": fts_scores, "ppr_graph": ppr_scores}
            named, named_chunks = self._named_search(query, allowed_ids, allow_fn)
            rrf_totals: Dict[str, float] = {}
            rrf_parts: Dict[str, Dict[str, float]] = {}

            for cname, cmap in channels.items():
                if not cmap:
                    continue
                cw = w[cname]
                ranked = sorted(cmap.items(), key=lambda kv: (-kv[1], kv[0]))
                for rank_idx, (eid, _raw) in enumerate(ranked, start=1):
                    if eid in excl:
                        continue
                    contrib = cw / float(DEFAULT_RRF_K + rank_idx) * (1e-6 if cname == "fts5" and eid in last else 1.0)
                    rrf_totals[eid] = rrf_totals.get(eid, 0.0) + contrib
                    rrf_parts.setdefault(eid, {})[cname] = round(contrib, 5)

            for eid, points in named.items():  # what is asked for by name stands before what only shares words
                if eid not in excl:
                    rrf_totals[eid] = rrf_totals.get(eid, 0.0) + points
                    rrf_parts.setdefault(eid, {})["named"] = round(points, 5)

            ranked_eids = sorted(rrf_totals.items(), key=lambda kv: (-kv[1], kv[0]))[skip:skip + eff_k]
            texts = self._texts([row for eid, _ in ranked_eids for row in fts_pieces.get(eid, ())])
            hits: List[Dict[str, Any]] = []
            for eid, total_score in ranked_eids:
                b = bricks_map[eid]
                matched_syms: List[str] = []
                fitting = [texts[row] for row in fts_pieces.get(eid, ())]
                best_ch = named_chunks.get(eid) or exact_chunks.get(eid) or (fitting[0] if fitting else None)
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
                    snippet = f"Graph-connected via {eff_hops}-hop PPR"
                    l0, l1 = 1, 1

                hits.append({
                    "entity_id": eid,
                    "path": b["path"],
                    "scope": b["scope"],
                    "residency": b["residency"],
                    "est_tokens": int(b["est_tokens"]),
                    "score": round(total_score, 5),
                    "rrf_breakdown": rrf_parts.get(eid, {}),
                    "matched_symbols": matched_syms[:4],
                    "snippet": snippet,
                    "line_start": l0,
                    "line_end": l1,
                })
                found = _line_with(best_ch, best_ch["asked"]) if best_ch and "asked" in best_ch else None
                if found:  # the line with the name, also when it is far down in a long piece
                    at = "L{}: {}".format(*found)
                    hits[-1]["at"] = at
                    if not any(_word(w).search(snippet) for w in best_ch["asked"]):
                        hits[-1]["snippet"] = at

            return {
                "ok": True,
                "query": query,
                "scope": eff_scope,
                "hops": eff_hops,
                "total_candidates": len(allowed_ids),
                "found": len(rrf_totals),
                "skipped": skip,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "hits": hits,
            }
