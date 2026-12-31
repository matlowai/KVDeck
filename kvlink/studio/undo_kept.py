"""Undo goes on after a restart: the steps of `StudioKernel.undo_stack` that were not taken back lie in a file of the state folder.

A step on files keeps the bytes that stood there, as in memory; the checks before it is taken back are the same. A step on the
deck keeps names and places only (`deck_again.row_of`), and its files are read again. The text of a file that models may not
see now is not kept: the step stays without this file, or as a line without texts, and Undo names the file and says so.

The texts may take 1 % of what is free on that disk, the oldest steps leave first. 80 ordinary steps are far below it (80 saves
of a file of 100 kB: 8 MB, less when packed), and a disk that runs full loses at most a hundredth of its rest to them.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Optional

from kvlink.paths import owner_only
from kvlink.shown_name import shown_name
from kvlink.studio import part_ids, undo_marks
from kvlink.studio.ran_on import UNSEEN
from kvlink.studio.deck_again import _is_row, row_of
from kvlink.studio.forgotten_since import FORGOTTEN as SINCE, ForgottenSince

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

SHARE = 100
KEYS = ("id", "kind", "label", "ts", "told", "aside", "lost", "left", "forgotten", "run", "run_seen", "run_kept", "who", "head", "files", "goes_on", "late_left")
FILES = ("file_write", "multi_file_commit", "file_split")
FOLDERS = ("made", "folders", "links")  # in a step on files that the person did by hand (`by_hand`): it can be on these alone
DECK = ("kv_mount", "kv_evict", "kv_excise", "kv_reorder", "lens_switch", "snapshot_restore", "headroom_promote")
PLAIN = ("graph_reorder", "pinned_library_add", "pinned_library_delete", "thread_delete", "thread_rename", "thread_open", "kv_pin", "file_move")
ROOM = "the disk had no room for its texts"
FORGOTTEN = "a file in it was forgotten, and its text is gone"
HIDDEN = "a file in it is hidden from models now, and its text is not kept"
SESSION = "it belonged to the session before the restart"


class UndoKept:
    def __init__(self, kernel: StudioKernel, path: Optional[Path]) -> None:
        self.kernel, self._db, self._owner = kernel, None, None
        self._said: dict[str, tuple[Any, ...]] = {}  # step -> what of it is on the disk
        self._path, self._elsewhere = path, False
        if path is None:
            return
        try:
            self._own(path)
            self._db = self._open(path)
        except (OSError, sqlite3.Error):
            self._db = None  # Undo works as long as Studio runs

    def _own(self, path: Path) -> None:
        """Only one Studio at a time: two would throw out each other's steps."""
        with contextlib.suppress(ImportError):
            import fcntl

            fd = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                self._elsewhere = True
                raise
            self._owner = fd

    @property
    def alone(self) -> bool:
        """Whether no other Studio works on this project. False too if the system cannot tell."""
        return self._owner is not None

    @staticmethod
    def _open(path: Path) -> sqlite3.Connection:
        """FULL: a step is on the disk when the file has been changed, also if the computer goes off then. It costs one wait for the disk per step."""
        for again in (False, True):
            owner_only(path)
            db = sqlite3.connect(str(path), check_same_thread=False, timeout=2.0)
            try:
                for line in ("PRAGMA journal_mode=WAL", "PRAGMA synchronous=FULL", "PRAGMA secure_delete=ON",
                             "CREATE TABLE IF NOT EXISTS steps(id TEXT PRIMARY KEY, n INTEGER, said TEXT, texts TEXT)",
                             "CREATE TABLE IF NOT EXISTS texts(sha TEXT PRIMARY KEY, data BLOB)",
                             "SELECT id, n, said, texts FROM steps LIMIT 1", "SELECT sha, data FROM texts LIMIT 1"):
                    db.execute(line).fetchall()
                return db
            except sqlite3.DatabaseError:
                db.close()
                if again:
                    raise
                aside = path.with_suffix(f".damaged{time.time_ns()}")
                os.replace(path, aside)  # kept, and a new one is begun
                for end in ("-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        os.replace(f"{path}{end}", f"{aside}{end}")
        raise AssertionError

    def damaged(self) -> list[Path]:
        """Lists that nobody could read and that were put aside. The second name is that of a journal until December 25, 2026."""
        return [] if self._path is None else [p for name in (self._path.stem, self._path.name) for p in self._path.parent.glob(f"{name}.damaged*")]

    # -- writing

    def _hidden(self, rel: str) -> bool:
        k = self.kernel
        path = os.path.join(str(k.workspace_root), rel)
        if os.path.islink(path) or os.path.realpath(path) != path:  # a link stands there now. The old texts are not from behind it, so only the rules for this name count
            return k.guardrails.hidden_by_name()(rel)
        return not k.is_path_visible_in_view(rel, k.resolve_view(None, actor="agent"))

    def _hidden_now(self) -> Callable[[str], bool]:
        """Whether a file is hidden, also under a name that it got later: a rule follows a rename, and so the text from before it is hidden too."""
        renames = self.kernel._renames()
        return lambda rel: any(self._hidden(n) for n in undo_marks.names_of([rel], renames, later=True))

    def _without(self, steps: Collection[dict[str, Any]], gone: Callable[[str], bool], why: str) -> dict[str, dict[str, Any]]:
        """The steps on files as they may be kept, if the text of a file in them must not be kept: it is hidden from models now, or forgotten.
        `left` names it. Empty: there is no such file.

        A file that a command made may be the only copy of such a text later. It stays then (`undo_marks.only_copies`)."""
        old: dict[str, tuple[Any, str]] = {}
        dropped = False  # a text that is under no other name now
        without: dict[str, list[str]] = {}
        steps = [e for e in steps if e["kind"] in FILES and not e.get("lost") and e["revert"]]
        for e in steps:
            moved = e["revert"].get("moved") or {}
            for rel, data in self.kernel._files_before(e).items():
                if gone(rel):
                    without.setdefault(e["id"], []).append(rel)
                    old[f"{e['id']} {rel}"] = data, (e["revert"].get("wrote") or {}).get(rel) or moved.get(rel, "")
                    dropped = dropped or bool(data) and rel not in moved
        out = {}
        for e in steps if without else ():
            rev, names = e["revert"], without.get(e["id"], [])
            wrote = {rel: mark for rel, mark in (rev.get("wrote") or {}).items() if rel not in names}
            command = rev.get("command") or ()
            made = [f for f, data in self.kernel._files_before(e).items() if dropped and data is None and f in command]
            wrote.update(dict.fromkeys(undo_marks.only_copies(old, wrote, command, made), undo_marks.STAYS))
            if not names:
                out[e["id"]] = {**e, "revert": {**rev, "wrote": wrote}} if "wrote" in rev else e
                continue
            left = list(dict.fromkeys([*(e.get("left") or ()), *names]))
            if e["kind"] == "multi_file_commit" and wrote:
                files = [f for f in rev["files"] if f["path"] not in names]
                out[e["id"]] = {**e, "left": left, "revert": {**rev, "files": files, "wrote": wrote}}
            else:
                out[e["id"]] = {**e, "left": left, "lost": why, "revert": {}}
        return out

    def forget(self, names: Collection[str], before: Optional[float] = None) -> tuple[int, dict[str, str]]:
        """The texts of these files leave the undo list, in memory and on disk. Returns how many steps held one, and what could not be
        cleaned: `shelf` and `undo` can be tried again (see `forget_left`), the rest only by the person. `before`: only steps from until then."""
        k = self.kernel
        with k._lock:
            steps = [e for e in k.undo_stack if before is None or e["ts"] <= before]
            marks = set()  # of every text that these files had, for what lies on the shelf under another name (a copy)
            for e in steps:
                if e["kind"] in FILES and e["revert"]:
                    marks |= {undo_marks.mark(d) for f, d in k._files_before(e).items() if f in names} | {m for f, m in (e["revert"].get("wrote") or {}).items() if f in names}
            marks |= {m for f in names if " " not in (m := undo_marks.mark_now(k, f))}
            now = self._without(steps, names.__contains__, FORGOTTEN)
            held = sum(e["id"] in now and now[e["id"]].get("left") != e.get("left") for e in steps)
            for e in steps:  # the same objects: a command that runs has them in its hands
                if now.get(e["id"], e).get("left") != e.get("left") and e["label"].startswith("Command "):
                    now[e["id"]]["label"] = "A command"  # its words can be words of the file
                    rev = now[e["id"]]["revert"]
                    now[e["id"]]["revert"] = {**rev, **{key: dict.fromkeys(rev[key], "a command") for key in ("late", "late_too") if rev.get(key)}}
                e.update(now.get(e["id"], {}))
            left = {} if k.agent_runs.forget(names, marks, before) else {"shelf": "what Undo keeps, in the state folder"}
            if n := len(k.shelf._damaged()):  # they may hold the only copy of other files, so they do not go with this one
                left["aside"] = f"{n} damaged {'file' if n == 1 else 'files'} of Undo that KVDeck put aside and does not read any more (“Empty it” under “Kept by Undo” in the settings deletes {'it' if n == 1 else 'them'})"
            for name in names:
                k._file_marks.pop(name, None)
            if self._elsewhere:
                left["other"] = "the Undo list of another KVDeck that is open on this project, which takes it out by itself, at the latest at its next start"
            elif self._path is not None and not self.keep_all():
                left["undo"] = "the undo list in the state folder"
        return held, left

    def keep_all(self) -> bool:
        """The file gets what is in memory, and nothing older stays in its journal. False: it did not work."""
        whole = self.keep(look=True)
        with contextlib.suppress(sqlite3.Error, AttributeError):  # the journal can still hold a name of a step
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        return whole

    def _row(self, e: Mapping[str, Any], texts: dict[str, bytes]) -> str:
        kind, rev = e["kind"], e["revert"]
        out = {key: e[key] for key in KEYS if e.get(key) or key == "files" and key in e}
        if e.get("lost"):
            return json.dumps(out)

        def plain(value: Any) -> Any:
            if isinstance(value, bytes):
                sha = hashlib.sha256(value).hexdigest()
                texts[sha] = value
                return {"$bytes": sha}
            if isinstance(value, Mapping):
                return {str(a): plain(b) for a, b in value.items()}
            return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value

        if kind in FILES:
            out["revert"] = plain(rev)
        elif kind in DECK:
            deck = rev["rows"] if "rows" in rev else [row_of(b) for b in rev["active_bricks"] if not b.get("auto_generated") and b.get("ttl_turns") is None]
            out["revert"] = {"rows": deck, "vault_ids": list(rev["vault_ids"] if "rows" in rev else rev["vault_bricks"]),
                             **{key: rev[key] for key in ("active_lens_id", "cut_ids") if key in rev}}
        elif kind in PLAIN:
            out["revert"] = {key: value for key, value in rev.items() if key != "thread"}  # a conversation lies in a file of its own
        else:
            out["lost"] = SESSION
        if self._too_large(texts.values()):  # it would push all others out and then go itself. In memory it stays
            texts.clear()
            out = {**{a: b for a, b in out.items() if a != "revert"}, "lost": ROOM, "left": list(dict.fromkeys([*(e.get("left") or ()), *self.kernel._files_before(e)]))}
        try:
            return json.dumps(out)
        except (TypeError, ValueError):
            return json.dumps({**{a: b for a, b in out.items() if a != "revert"}, "lost": SESSION})

    @staticmethod
    def _sign(e: Mapping[str, Any]) -> tuple[Any, ...]:
        """What of a step can change."""
        rev = e["revert"]
        return (e.get("told"), e.get("lost"), e.get("run_seen"), json.dumps(e.get("run_kept")), json.dumps(rev.get("wrote")), len(rev.get("files") or ()), json.dumps(rev.get("rights")), json.dumps([e.get(key) for key in ("left", "forgotten", "goes_on", "late_left")]), e.get("head"), e["label"],
                json.dumps([rev.get("late"), rev.get("late_too")]),
                json.dumps([rev.get(key) for key in ("begun", "along", "dark", *FOLDERS)]), len(rev.get("active_bricks") or ()), len(rev.get("vault_bricks") or ()))

    def keep(self, look: bool = False) -> bool:
        """Bring the file up to the list in memory. `look`: the rules may have changed, so every step on files is asked again.
        False: it did not work, so a text that has to go may still be there."""
        k = self.kernel
        if self._db is None:
            return False
        with k._lock, k.guardrails.one_look():
            steps = {e["id"]: e for e in k.undo_stack if not e["reverted"]}
            gone = [i for i in self._said if i not in steps]
            some = self._without([e for i, e in steps.items() if look or self._said.get(i, ("",))[1:] != self._sign(e)], self._hidden_now(), HIDDEN)
            if some and not look:
                look, some = True, self._without(steps.values(), self._hidden_now(), HIDDEN)
            try:
                with self._db:
                    for n, (i, e) in enumerate(steps.items()):
                        now = (n, *self._sign(e))
                        if self._said.get(i) == now and not (look and e["kind"] in FILES):
                            continue
                        old = self._said.get(i)
                        if old and old[1:] == now[1:] and not look:
                            self._db.execute("UPDATE steps SET n=? WHERE id=?", (n, i))
                        else:
                            texts: dict[str, bytes] = {}
                            said = self._row(some.get(i, e), texts)
                            for sha, data in texts.items():
                                if not self._db.execute("SELECT 1 FROM texts WHERE sha=?", (sha,)).fetchone():
                                    self._db.execute("INSERT INTO texts VALUES(?,?)", (sha, zlib.compress(data, 1)))
                            self._db.execute("INSERT OR REPLACE INTO steps VALUES(?,?,?,?)", (i, n, said, json.dumps(list(texts))))
                            gone += [""] if old else []
                        self._said[i] = now
                    for i in gone:
                        self._said.pop(i, None)
                        self._db.execute("DELETE FROM steps WHERE id=?", (i,))
                    self._fit()
                    swept = self._sweep() if gone or look else 0
                if swept:
                    return not self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]  # the text is not in the journal either
            except (sqlite3.Error, OSError, RecursionError):
                self._said.clear()  # a full disk is no reason to refuse the save; the next step tries all again
                return False
        return True

    def begun(self, e: dict[str, Any], what: str) -> None:
        """Note in this step what is being done with it, "" when it is over (`by_hand.after_a_stop`). One word, so its texts are not looked at again."""
        rev, same = e["revert"], self._said.get(e["id"], ("",))[1:] == self._sign(e)
        rev.pop("begun", None)
        rev.update({"begun": what} if what else {})
        if not same or self._db is None:
            self.keep()
            return
        with self.kernel._lock, contextlib.suppress(sqlite3.Error):
            with self._db:
                self._db.execute(f"UPDATE steps SET said={'json_set(said, ?, ?)' if what else 'json_remove(said, ?)'} WHERE id=?", ("$.revert.begun", *([what] if what else []), e["id"]))
            self._said[e["id"]] = (self._said[e["id"]][0], *self._sign(e))

    def _size(self) -> int:
        return int(self._db.execute("SELECT COALESCE(SUM(LENGTH(data)),0) FROM texts").fetchone()[0]) if self._db is not None else 0

    def room(self) -> int:
        """So many bytes of texts may lie on the disk, for all steps together. 0: they are only in memory."""
        return (shutil.disk_usage(self.kernel.state_dir).free + self._size()) // SHARE if self._db is not None else 0

    def _too_large(self, texts: Collection[bytes]) -> bool:
        size, room = 0, self.room()
        if sum(map(len, texts)) <= room:
            return False
        for data in texts:  # they lie there packed
            size += len(zlib.compress(data, 1))
            if size > room:
                return True
        return False

    def _fit(self) -> None:
        assert self._db is not None
        size, room = self._size(), self.room()
        while size > room:
            oldest = self._db.execute("SELECT id FROM steps WHERE texts != '[]' ORDER BY n LIMIT 1").fetchone()
            if oldest is None:
                break
            said = json.loads(self._db.execute("SELECT said FROM steps WHERE id=?", oldest).fetchone()[0])  # in memory it stays as long as Studio runs
            if said.get("run"):  # Undo of the whole run has to name its files
                rev = said.pop("revert")
                names = [f["path"] for f in rev["files"]] if "files" in rev else [str(rev[key]) for key in ("path", "part1_path", "part2_path") if key in rev]
                said.update(lost=ROOM, left=list(dict.fromkeys([*said.get("left", ()), *names])))
                self._db.execute("UPDATE steps SET said=?, texts='[]' WHERE id=?", (json.dumps(said), *oldest))
            else:
                self._db.execute("DELETE FROM steps WHERE id=?", oldest)
            self._sweep()
            size = self._size()

    def _sweep(self) -> int:
        assert self._db is not None
        used = {sha for (row,) in self._db.execute("SELECT texts FROM steps") for sha in json.loads(row)}
        old = [(sha,) for (sha,) in self._db.execute("SELECT sha FROM texts").fetchall() if sha not in used]
        self._db.executemany("DELETE FROM texts WHERE sha=?", old)
        return len(old)

    # -- reading

    def load(self) -> list[dict[str, Any]]:
        if self._db is None:
            return []
        steps: list[dict[str, Any]] = []
        try:
            for (said,) in self._db.execute("SELECT said FROM steps ORDER BY n").fetchall():
                with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError, RecursionError, zlib.error):
                    steps.append(self._step(json.loads(said)))
        except sqlite3.Error:
            pass
        some = self._without(steps, self._hidden_now(), HIDDEN)
        return undo_marks.last_steps([some.get(e["id"], e) for e in steps])

    def _step(self, said: dict[str, Any]) -> dict[str, Any]:
        def back(value: Any) -> Any:
            if isinstance(value, dict):
                if set(value) == {"$bytes"}:
                    data = zlib.decompress(self._db.execute("SELECT data FROM texts WHERE sha=?", (value["$bytes"],)).fetchone()[0])
                    if hashlib.sha256(data).hexdigest() != value["$bytes"]:
                        raise ValueError("another text")
                    return data
                return {a: back(b) for a, b in value.items()}
            return [back(v) for v in value] if isinstance(value, list) else value

        e = {"id": str(said["id"]), "kind": str(said["kind"]), "label": str(said["label"]), "ts": float(said["ts"]), "reverted": False, "revert": {}}
        e.update({key: said[key] for key in KEYS if said.get(key) or key == "files" and key in said})
        if runs := e.pop("goes_on", ()):  # KVDeck ended before these programs did
            e["left"] = [*(e.get("left") or ()), *(f"{UNSEEN}{name}" for name in runs)]
        if e.get("lost"):
            return e
        rev = e["revert"] = back(said["revert"])
        if e["kind"] in DECK:
            rev["rows"], rev["vault_ids"] = [r for r in rev["rows"] if _is_row(r)], [str(i) for i in rev["vault_ids"]]
        elif e["kind"] in FILES:
            files = self.kernel._files_before(e)
            if not files and not any(map(rev.get, FOLDERS)) or files and not rev.get("wrote") and e["kind"] != "file_split" or not all(isinstance(d, (bytes, type(None))) for d in files.values()):
                raise ValueError("not a step")
        elif e["kind"] not in PLAIN:
            raise ValueError("not a step")
        return e

    def deck_of(self, rev: Mapping[str, Any], at: float) -> tuple[dict[str, Any], list[str], list[str]]:
        """The deck of a step from before the restart (`at`: its time), with the files as they are now, the names of what did not come, and of what was forgotten."""
        import copy

        k, missed = self.kernel, []
        rows = rev["rows"]
        names = {r["file"]: k.graph.file_then(r["file"], at, part_ids.file_of(k.graph.get_entity(r["id"]) or {}))[0] for r in rows if r.get("file") and r["kind"] == "subdoc"}
        names.update({r["file"]: r["id"] for r in rows if r.get("file") and r["kind"] != "subdoc"})
        names.update({m: "" for r in rows for m in r.get("members") or ()})
        now = dict(zip(names, k._files_now([(i, n) for n, i in names.items()])))
        order: list[tuple[str, dict[str, Any]]] = []
        with k.deck.on_the_way(), k.quietly():
            k.deck._left = {}
            for row in rows:
                here = next((b for b in k.active_bricks if b["id"] == row["id"] and part_ids.is_meant(row, b, now.get(row["file"]) or row["file"])), None)
                try:
                    order.append((row["id"] if here is not None else k.deck._load(row, now), row))
                except ForgottenSince:
                    k.deck._left.setdefault(SINCE, []).append(k.deck._name(row))
                except Exception:
                    missed.append(k.deck._name(row))
            with k._lock:
                pool = {**k.vault_bricks, **{str(b["id"]): b for b in k.active_bricks}}
                active = [dict(copy.deepcopy(pool[i]), tier=row["tier"], pinned=bool(row.get("pinned"))) for i, row in order if i in pool]
                active = [b for b in k.active_bricks if b.get("auto_generated")] + active
                own = {str(b["id"]) for b in active}
                vault = {i: dict(copy.deepcopy(b), tier="T4") for i, b in pool.items() if i not in own and not b.get("auto_generated") and b.get("ttl_turns") is None}
        forgotten = k.deck._left.pop(SINCE, [])
        return {"active_bricks": active, "vault_bricks": vault}, missed + [n for rows_ in k.deck._left.values() for n in rows_], forgotten

    def close(self) -> None:
        self.keep()
        with self.kernel._lock:
            if self._db is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._db.close()
            if self._owner is not None:
                os.close(self._owner)
            self._db = self._owner = None


def not_kept(step: Mapping[str, Any], more: bool) -> dict[str, Any]:
    return {"ok": False, "code": "NOT_KEPT", "error": f"“{shown_name(step['label'])}” cannot be taken back: {step['lost']}."
            + (" Press Undo again for the step before." if more else " There is no other step to undo.")}
