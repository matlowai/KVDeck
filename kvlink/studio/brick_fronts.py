"""What stands before a brick when it is compiled, and the memory of it.

The stored values of a brick depend on the text in front of it (its "front"). Two bricks compiled behind the same
front claim the same place and hide each other, so by default a new brick is compiled behind the files that are already
mounted. A brick keeps its front when it is moved, taken out or put back: it is still the same brick.

`RECIPES` is the only place that decides which text a front holds.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

EDIT_KEEPS_FRONT = True  # an edited or swapped-in brick uses the front of the brick it replaces, which was read before
REPAIR_SAME_FRONT = True  # a brick put back beside one with the very same front is compiled again, or they hide each other
MAX_FRONT_CHANGES = 3  # so many edits or removals of files in a front, then the brick is compiled again when idle
IDLE_SECONDS = 20.0
KEEP_TAKEN_OUT = 8  # so many taken-out bricks stay on the model server, so putting one back compiles nothing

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


def is_private(brick: Mapping[str, Any]) -> bool:
    """Tool results, conversation turns and working notes belong to one conversation: never in a front others can get."""
    return brick.get("tier") == "W0" or brick.get("kind") in ("tool_output", "episode", "working_memory")


def names_in_map(text: str) -> list[str]:
    return re.findall(r"^## (.+)$", text, re.M)


def front_ids(rec: Mapping[str, Any]) -> set[str]:
    return {str(p["id"]) for p in rec["files"]}


def holds(rec: Mapping[str, Any], brick_id: str, files: Iterable[str] = ()) -> bool:
    """True when the front contains text of that brick, or of any of those files under another brick's name."""
    wanted = set(files)
    return any(
        p["id"] == brick_id or bool(wanted & {p.get("file"), *(p.get("members") or [])})
        for p in (rec["slot0"], *rec["files"])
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
    rec = {"recipe": RECIPE, "slot0": dict(slot0), "files": [dict(p) for p in files], "body": sha(body), "changes": 0}
    first, rest = texts[slot0["sha"]], [texts[p["sha"]] for p in files]
    rec["front"] = sha(RECIPES[RECIPE](first, rest, body))
    rec["pages"] = top is not None
    return RECIPES[RECIPE](top(first) if top else first, rest, body), rec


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
        self.recs: dict[str, dict[str, Any]] = {}
        self.threads: dict[str, dict[str, dict[str, Any]]] = {}
        self._bodies: dict[str, str] = {}
        if path and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.recs = {str(k): v for k, v in raw["bricks"].items() if self._well_formed(v)}
                self.threads = {
                    str(t): {str(k): v for k, v in rows.items() if self._well_formed(v)} for t, rows in raw["threads"].items()
                }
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
            pieces = [rec["slot0"], *rec["files"]]
            return all(isinstance(p["sha"], str) and re.fullmatch(r"[0-9a-f]{64}", p["sha"]) and p["id"] for p in pieces) and all(
                isinstance(rec[k], str) for k in ("recipe", "front", "body")
            )
        except (TypeError, KeyError):
            return False

    # --- text pieces ---

    def put(self, text: str) -> str:
        key = sha(text)
        with self._lock:
            if key not in self._texts:
                self._texts[key] = text
                if self._dir:
                    try:
                        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                        target = self._dir / f"{key}.txt"
                        if not target.exists():
                            self._write(target, text.encode("utf-8", errors="surrogatepass"))
                    except OSError:
                        pass
        return key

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

    # --- fronts ---

    def rebuild(
        self, rec: Mapping[str, Any], body: str, top: Optional[Callable[[str], str]] = None
    ) -> Optional[tuple[str, dict[str, Any]]]:
        """The exact front again, for the same or an edited body.

        None when a piece is gone, the recipe is another one, or the pieces were not made to fill whole pages as now.
        """
        if rec["recipe"] != RECIPE or bool(rec.get("pages")) != (top is not None):
            return None
        texts = [self.text(p["sha"]) for p in (rec["slot0"], *rec["files"])]
        if any(t is None for t in texts):
            return None
        text = RECIPES[RECIPE](texts[0], texts[1:], body)  # type: ignore[arg-type]
        if rec["body"] == sha(body) and rec["front"] != sha(text):
            return None
        new = {**copy.deepcopy(dict(rec)), "front": sha(text), "body": sha(body)}
        return (RECIPES[RECIPE](top(texts[0]), texts[1:], body) if top else text), new  # type: ignore[arg-type]

    def publish(self, recs: Mapping[str, Mapping[str, Any]], texts: Mapping[str, str], bodies: Mapping[str, str]) -> None:
        """Remember the fronts of the bricks that were just joined, and count edits to files that stand in a front.

        `bodies` are the hashes of all shared bricks joined now.
        """
        for rec in recs.values():
            for piece in (rec["slot0"], *rec["files"]):
                if piece["sha"] in texts:
                    self.put(texts[piece["sha"]])
        with self._lock:
            before = json.dumps(self.recs, sort_keys=True)
            edited = {i for i, h in bodies.items() if self._bodies.get(i, h) != h}
            for i, rec in recs.items():
                self.recs[i] = copy.deepcopy(dict(rec))
            for rec in self.recs.values():
                rec["changes"] = int(rec.get("changes") or 0) + sum(
                    1 for piece in rec["files"] if piece["id"] in edited and piece["sha"] != bodies[piece["id"]]
                )
            self._bodies.update(bodies)
            dirty = before != json.dumps(self.recs, sort_keys=True)
        if dirty:
            self.save()

    def stale(self, bodies: Mapping[str, str]) -> list[str]:
        """Joined bricks whose front has seen too many edits and removals since it was made."""
        out = []
        with self._lock:
            for i in bodies:
                rec = self.recs.get(i)
                if rec is None:
                    continue
                gone = sum(1 for p in rec["files"] if p["id"] not in bodies)
                differs = sum(1 for p in rec["files"] if bodies.get(p["id"], p["sha"]) != p["sha"])
                if gone + max(differs, int(rec.get("changes") or 0)) >= MAX_FRONT_CHANGES:
                    out.append(i)
        return out

    def traces(self, brick_id: str, file: Optional[str], among: Iterable[str]) -> list[str]:
        """Which of these bricks were compiled behind that one."""
        with self._lock:
            return [i for i in among if i != brick_id and i in self.recs and holds(self.recs[i], brick_id, [file] if file else ())]

    def drop(self, brick_ids: Iterable[str]) -> None:
        with self._lock:
            for i in brick_ids:
                self.recs.pop(i, None)
        self.save()

    def inherit(self, new_id: str, old_id: str) -> None:
        """A swapped-in brick stands where the old one stood."""
        with self._lock:
            rec = self.recs.get(old_id)
            if EDIT_KEEPS_FRONT and rec is not None and new_id not in front_ids(rec):
                self.recs[new_id] = copy.deepcopy(rec)

    # --- conversations ---

    def save_thread(self, thread_id: str, brick_ids: Iterable[str]) -> None:
        with self._lock:
            rows = {i: copy.deepcopy(self.recs[i]) for i in brick_ids if i in self.recs}
            if self.threads.get(thread_id) == rows:
                return
            self.threads[thread_id] = rows
        self.save()

    def open_thread(self, thread_id: str) -> None:
        with self._lock:
            self.recs.update(copy.deepcopy(self.threads.get(thread_id) or {}))

    def copy_thread(self, parent_id: str, child_id: str) -> None:
        with self._lock:
            self.threads[child_id] = copy.deepcopy(self.threads.get(parent_id) or {})
        self.save()

    def forget_thread(self, thread_id: str) -> None:
        with self._lock:
            if self.threads.pop(thread_id, None) is None:
                return
        self.save()

    # --- forgetting and tidying ---

    def forget(self, brick_id: str, files: Iterable[str] = ()) -> list[str]:
        """Drop every front that holds this brick's text, saved conversations included. Returns the bricks concerned."""
        files = [f for f in files if f]
        with self._lock:
            hit = [i for i, rec in self.recs.items() if holds(rec, brick_id, files)]
            for i in hit:
                del self.recs[i]
            for rows in self.threads.values():
                for i in [i for i, rec in rows.items() if i == brick_id or holds(rec, brick_id, files)]:
                    del rows[i]
            self._bodies.pop(brick_id, None)
        self.tidy()
        return hit

    def tidy(self, keep: Optional[Iterable[str]] = None) -> None:
        """Delete the text of pieces no front uses. With `keep`, first drop the fronts of bricks that are gone."""
        with self._lock:
            if keep is not None:
                alive = set(keep)
                self.recs = {i: r for i, r in self.recs.items() if i in alive}
            every = [*self.recs.values(), *(r for rows in self.threads.values() for r in rows.values())]
            used = {p["sha"] for r in every for p in (r["slot0"], *r["files"])}
            self._texts = {k: v for k, v in self._texts.items() if k in used}
            if self._dir and self._dir.is_dir():
                for f in self._dir.iterdir():
                    if f.suffix in (".txt", ".tmp") and f.stem not in used:
                        try:
                            f.unlink()
                        except OSError:
                            pass
        self.save()

    def save(self) -> None:
        with self._lock:
            if not self._path:
                return
            payload = json.dumps({"version": 1, "bricks": self.recs, "threads": self.threads}, ensure_ascii=False)
            try:
                self._write(self._path, payload.encode("utf-8", errors="surrogatepass"))
            except OSError:
                pass
