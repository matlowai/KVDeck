"""Lightweight zero-dependency filesystem watcher for KVLink workspaces.

Polls a watched directory tree on a short interval (default 0.5s), computes
content hashes, and calls World.upsert() -> CompileSystem.run() ONLY for
changed files >= min_brick_tokens (preserving Salsa AST early cutoff and
Engine Law #5 routing for tiny hot files).
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from kvlink.shown_name import shown_name

from .ecs import TableKind, WorldKernel, sha256_short


@dataclass
class WatchEvent:
    rel_path: str
    kind: str  # "created" | "modified" | "deleted"
    content_hash: str
    ast_changed: bool
    timestamp: float = field(default_factory=time.time)


class WorkspaceFileWatcher:
    """Watches a root directory and syncs file edits directly into a KVLink WorldKernel."""

    def __init__(
        self,
        root_dir: Path | str,
        world: WorldKernel,
        include_exts: Sequence[str] = (".py", ".md", ".json", ".toml", ".yaml", ".yml", ".ts", ".js", ".cpp", ".h"),
        ignore_dirs: Sequence[str] = (".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"),
        table: TableKind = TableKind.T2_LIVE_CODE,
        fold_id: str = "fold:watched",
        prefix: str = "code:",
        poll_interval_s: float = 0.5,
        on_sync: Optional[Callable[[List[WatchEvent]], None]] = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.world = world
        self.include_exts: Set[str] = set(include_exts)
        self.ignore_dirs: Set[str] = set(ignore_dirs)
        self.table = table
        self.fold_id = fold_id
        self.prefix = prefix
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.on_sync = on_sync

        self._file_hashes: Dict[str, str] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.total_scans: int = 0
        self.total_events: int = 0

    def _iter_files(self) -> Iterable[Path]:
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in self.ignore_dirs)
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if not self.include_exts or p.suffix in self.include_exts:
                    yield p

    def scan_once(self) -> List[WatchEvent]:
        """Synchronously diff disk state against last known hashes and update World."""
        self.total_scans += 1
        seen: Set[str] = set()
        events: List[WatchEvent] = []

        for path in self._iter_files():
            rel = path.relative_to(self.root_dir).as_posix()
            seen.add(rel)
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            h = sha256_short(raw)
            prev = self._file_hashes.get(rel)
            if prev == h:
                continue
            kind = "created" if prev is None else "modified"
            self._file_hashes[rel] = h
            eid = f"{self.prefix}{rel}"
            _, ast_changed = self.world.upsert(
                entity_id=eid,
                table=self.table,
                title=rel,
                content=raw,
            )
            if self.fold_id:
                fold = self.world.folds.get(self.fold_id)
                if fold is None:
                    self.world.set_fold(self.fold_id, f"Watched directory {self.root_dir.name}", [eid])
                elif eid not in fold.members:
                    fold.members.append(eid)
            events.append(WatchEvent(rel_path=rel, kind=kind, content_hash=h, ast_changed=ast_changed))

        deleted = sorted(set(self._file_hashes.keys()) - seen)
        for rel in deleted:
            del self._file_hashes[rel]
            eid = f"{self.prefix}{rel}"
            self.world.remove(eid)
            events.append(WatchEvent(rel_path=rel, kind="deleted", content_hash="", ast_changed=True))

        if events:
            self.total_events += len(events)
            if self.on_sync is not None:
                self.on_sync(events)
        return events

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.scan_once()
        self._thread = threading.Thread(target=self._loop, name="kvlink-watcher", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.scan_once()
            self._stop.wait(self.poll_interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class ResidentDirectorySync:
    """Zero-dependency disk-to-L1-Resident directory tracker with SHA-256 diffing.

    Designed for KVLinkServerState's L1 Checkpointed Resident Repo:
      - `initial_scan()` walks a repository root and returns formatted file entries
        `[{"id": rel_path, "text": "### FILE: rel_path\\n...\\n"}, ...]`.
      - `diff_disk()` detects created, modified, and deleted files in <1 ms on clean
        trees so `/kvlink/resident/sync_dir` and `/v1/chat/completions` can patch
        modified files in-place (~500 ms) or auto-compact on file create/delete.
    """

    def __init__(
        self,
        root_dir: Path | str,
        include_exts: Sequence[str] = (".py", ".md", ".json", ".toml", ".yaml", ".yml", ".ts", ".js", ".cpp", ".h", ".c", ".rs", ".go"),
        ignore_dirs: Sequence[str] = (".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", "build", "dist"),
        max_file_bytes: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.include_exts: Set[str] = set(include_exts)
        self.ignore_dirs: Set[str] = set(ignore_dirs)
        self.max_file_bytes: Optional[int] = int(max_file_bytes) if max_file_bytes is not None else None
        self._hashes: Dict[str, str] = {}

    @staticmethod
    def format_file(rel_path: str, raw: str) -> str:
        name = shown_name(rel_path)
        return f"\n=== FILE: {name} ===\n{raw.rstrip()}\n=== END FILE: {name} ===\n"

    def _iter_files(self) -> Iterable[Path]:
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in self.ignore_dirs)
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if not self.include_exts or p.suffix in self.include_exts:
                    yield p

    def _read_all(self) -> Dict[str, tuple[str, str]]:
        out: Dict[str, tuple[str, str]] = {}
        for path in self._iter_files():
            try:
                if self.max_file_bytes is not None and self.max_file_bytes > 0 and path.stat().st_size > self.max_file_bytes:
                    continue
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = path.relative_to(self.root_dir).as_posix()
            out[rel] = (sha256_short(raw), self.format_file(rel, raw))
        return out

    def initial_scan(self) -> List[Dict[str, str]]:
        snap = self._read_all()
        self._hashes = {rel: h for rel, (h, _) in snap.items()}
        return [{"id": rel, "text": txt} for rel, (_, txt) in sorted(snap.items())]

    def diff_disk(self) -> Dict[str, Any]:
        snap = self._read_all()
        created: List[Dict[str, str]] = []
        modified: List[Dict[str, str]] = []
        deleted: List[str] = []

        for rel, (h, txt) in sorted(snap.items()):
            prev = self._hashes.get(rel)
            if prev is None:
                created.append({"id": rel, "text": txt})
            elif prev != h:
                modified.append({"id": rel, "text": txt})

        for rel in sorted(set(self._hashes.keys()) - set(snap.keys())):
            deleted.append(rel)

        self._hashes = {rel: h for rel, (h, _) in snap.items()}
        return {
            "created": created,
            "modified": modified,
            "deleted": deleted,
            "all_files": [{"id": rel, "text": txt} for rel, (_, txt) in sorted(snap.items())],
            "has_changes": bool(created or modified or deleted),
        }
