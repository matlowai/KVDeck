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
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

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
