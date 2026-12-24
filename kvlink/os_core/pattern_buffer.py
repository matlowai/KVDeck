"""Transporter Pattern Buffer (`/beam-save` & `/beam-back`) — Atomic Workspace + `.kvb` + `.kvcore` Rollback With Scar Preservation.

Captures a fast atomic snapshot of:
  - Tracked workspace file bytes, SHA-256 hashes, existence flags, and POSIX modes
  - Mounted `.kvb` / engine brick manifest
  - `.kvcore` checkpoint SHA-256 and bundle path

On `beam_back(...)`:
  1. Atomically restores every tracked file to its exact pre-snapshot state. A file that was made after the save is moved
     out of the project. One that was there at the save is never taken away, also if the snapshot does not hold its text.
     Whatever is moved or overwritten is kept in KVDeck's state folder, and `note` says where, in one line.
  2. Returns the exact `.kvb` brick manifest delta (`bricks_to_evict`, `bricks_to_remount`, `bricks_unchanged`).
  3. Invokes `scar_recorder` AFTER restoration so a structured 5-line Obstruction->Pivot
     scar is durably recorded in `.kvcore/` `EpisodicHistory` — erasing 100% of the bad
     attempt's workspace/checkpoint pollution while preserving the lesson!

Only the standard library, and Git if the project uses it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink import git_safe
from kvlink.shown_name import shown_name

# Folders that are not listed at the save. What lies in them counts as having been there.
UNLISTED = frozenset({
    ".git", ".hg", ".svn", ".kv_os", ".kvstudio", ".kvcore", ".kvdeck", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
})
MOST_FILES = 300_000
SPARE_FILE, SPARE_ALL, SPARE_MOST = 256 * 1024, 4 * 1024 * 1024, 2_000  # texts kept in memory because Git does not have them: bytes, bytes, files


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve_within_workspace(workspace_root: Path, rel_path: str) -> tuple[str, Path]:
    ws = workspace_root.resolve()
    raw = str(rel_path or "").strip()
    if not raw:
        raise ValueError("Empty path in pattern buffer")
    cand = (ws / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
    try:
        rel = cand.relative_to(ws)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace root: {rel_path!r}") from exc
    return rel.as_posix(), cand


def _atomic_write_bytes(path: Path, data: bytes, mode: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.beam.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        if mode is not None:
            try:
                os.chmod(tmp_name, mode & 0o777)
            except OSError:
                pass
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _plain_place(ws: Path, rel: str) -> Optional[Path]:
    """Where this file of the project is, not following the file itself if it is a link by now. None: a folder on the way
    has become a link, so this would be another file."""
    full = ws / rel
    return full if full.parent.resolve() == full.parent else None


def _one_spelling(rel: str) -> str:
    """Some file systems take `A.py` and `a.py` for the same file."""
    return unicodedata.normalize("NFC", rel).casefold()


class ProjectBefore:
    """Which files a project had at a save, and where the old text of those can be found that the snapshot does not hold.

    Only in memory, as the snapshots are used only by the daemon that made them.
    """

    def __init__(self, ws: Path, held: Mapping[str, Any]) -> None:
        self.files: dict[str, tuple[int, int]] = {}  # name -> (size, time of the last change)
        self.unlisted: set[str] = set()  # folders that could not be read
        self.complete = True
        self._in_git: dict[str, tuple[str, int]] = {}  # files that were as Git has them -> the number of that text, and the mode
        self._spare: dict[str, tuple[bytes, int]] = {}
        self._list(ws)
        self._spellings = {_one_spelling(rel) for rel in self.files}
        self._ask_git(ws)
        self._keep_small_ones(ws, held)

    def _list(self, ws: Path) -> None:
        def unreadable(exc: OSError) -> None:
            self.unlisted.add(os.path.relpath(exc.filename or ws, ws))

        for folder, folders, names in os.walk(ws, onerror=unreadable):
            folders[:] = [f for f in folders if f not in UNLISTED]
            for name in names:
                if len(self.files) >= MOST_FILES:
                    self.complete = False
                    return
                path = os.path.join(folder, name)
                try:
                    st = os.lstat(path)
                    self.files[os.path.relpath(path, ws).replace(os.sep, "/")] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    self.files[os.path.relpath(path, ws).replace(os.sep, "/")] = (-1, -1)

    def _ask_git(self, ws: Path) -> None:
        """Files that do not differ from Git's index: their text can be had again."""
        try:
            listed = git_safe.run(ws, "ls-files", "-v", "-s", "-z", timeout=5.0)
            changed = git_safe.run(ws, "diff", "--name-only", "--no-renames", "--relative", "-z", timeout=5.0)
        except Exception:  # no Git, or it takes too long
            return
        if listed.returncode or changed.returncode:
            return
        differ = {os.fsdecode(n) for n in changed.stdout.split(b"\0")}
        for line in listed.stdout.split(b"\0"):
            head, _, name = line.partition(b"\t")
            parts = head.split()  # H 100644 NUMBER 0. Another letter than H: Git was told not to look at the file
            if len(parts) == 4 and parts[0] == b"H" and parts[1].startswith(b"100") and parts[3] == b"0" and (rel := os.fsdecode(name)) not in differ:
                self._in_git[rel] = parts[2].decode(), 0o755 if parts[1] == b"100755" else 0o644

    def _keep_small_ones(self, ws: Path, held: Mapping[str, Any]) -> None:
        left = SPARE_ALL
        rest = [r for r, (size, _) in self.files.items() if 0 <= size <= SPARE_FILE and r not in held and r not in self._in_git]
        for rel in sorted(rest, key=lambda r: -self.files[r][1]):  # those that were worked on last come first
            if len(self._spare) >= SPARE_MOST:
                return
            if self.files[rel][0] > left:
                continue
            try:
                if (ws / rel).is_symlink():
                    continue
                data = (ws / rel).read_bytes()
                self._spare[rel] = data, (ws / rel).stat().st_mode & 0o777
            except OSError:
                continue
            left -= len(data)

    def was_there(self, rel: str) -> bool:
        """Whether the file was there at the save. Also if that is not known."""
        parts = rel.split("/")
        return (
            not self.complete or "." in self.unlisted or _one_spelling(rel) in self._spellings or any(p in UNLISTED for p in parts[:-1])
            or any("/".join(parts[:n]) in self.unlisted for n in range(1, len(parts)))
        )

    def is_same(self, ws: Path, rel: str) -> bool:
        try:
            st = os.lstat(ws / rel)
        except OSError:
            return False
        return self.files.get(rel) == (st.st_size, st.st_mtime_ns)

    def old_text(self, ws: Path, rel: str) -> Optional[tuple[bytes, int]]:
        """The bytes of the file at the save, and its mode. None: they are not known for certain."""
        if rel in self._spare:
            return self._spare[rel]
        if rel in self._in_git:
            number, mode = self._in_git[rel]
            try:
                got = git_safe.run(ws, "cat-file", "blob", number, timeout=10.0)
                if (ws / rel).is_file():
                    mode = (ws / rel).stat().st_mode & 0o777
            except Exception:
                return None
            if got.returncode == 0 and len(got.stdout) == self.files.get(rel, (-1, 0))[0]:  # else Git keeps it in another form
                return got.stdout, mode
        return None


class Aside:
    """A folder for files of the person that are taken out of the project or overwritten. It is made when it is needed."""

    def __init__(self, base: Path, pattern_id: str) -> None:
        self._base, self._name = base, f"{time.strftime('%Y%m%d_%H%M%S')}_{pattern_id}"
        self.folder: Optional[Path] = None

    def keep(self, full: Path, rel: str, *, take: bool) -> None:
        """Copy the file there, or with `take` move it. Raises OSError, and then the file is where it was."""
        if self.folder is None:
            self._base.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.folder = Path(tempfile.mkdtemp(prefix=f"{self._name}_", dir=self._base))
        there = self.folder / rel
        there.parent.mkdir(parents=True, exist_ok=True)
        n = 2
        while os.path.lexists(there):  # an earlier version of this file is kept too
            there = self.folder / f"{rel}.{n}"
            n += 1
        if take:
            shutil.move(str(full), str(there))
        else:
            shutil.copy2(full, there, follow_symlinks=False)


def _names(files: Sequence[str]) -> str:
    return ", ".join(map(shown_name, files[:5])) + (f" and {len(files) - 5} more" if len(files) > 5 else "")


def _note(left: Sequence[str], aside: Aside) -> str:
    said = []
    if left:
        said.append(f"Changed after the save and not put back, because the old text is not known or the file cannot be written: {_names(left)}.")
    if aside.folder is not None:
        said.append(f"What beam-back took out or overwrote is in {aside.folder}.")
    return " ".join(said)


@dataclass
class FilePatternEntry:
    """Captured state of a single tracked workspace file."""

    rel_path: str
    existed: bool
    sha256: str = ""
    size_bytes: int = 0
    mode: Optional[int] = None
    content_bytes: bytes = b""

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "existed": self.existed,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "mode": self.mode,
        }

    def to_persisted_dict(self) -> dict[str, Any]:
        return {
            **self.to_meta_dict(),
            "content_b64": base64.b64encode(self.content_bytes).decode("ascii") if self.existed else "",
        }

    @classmethod
    def from_persisted_dict(cls, raw: Mapping[str, Any]) -> "FilePatternEntry":
        existed = bool(raw.get("existed", False))
        b64 = str(raw.get("content_b64") or "")
        data = base64.b64decode(b64.encode("ascii")) if (existed and b64) else b""
        return cls(
            rel_path=str(raw["rel_path"]),
            existed=existed,
            sha256=str(raw.get("sha256") or (_sha256_bytes(data) if existed else "")),
            size_bytes=int(raw.get("size_bytes") or len(data)),
            mode=int(raw["mode"]) if raw.get("mode") is not None else None,
            content_bytes=data,
        )


@dataclass
class PatternSnapshot:
    """Atomic Transporter Pattern Buffer snapshot."""

    pattern_id: str
    label: str
    workspace_root: str
    created_at: float
    elapsed_ms: float
    files: dict[str, FilePatternEntry] = field(default_factory=dict)
    mounted_bricks: list[str] = field(default_factory=list)
    kvcore_checkpoint_sha: str = ""
    kvcore_bundle_path: Optional[str] = None
    before: Optional[ProjectBefore] = field(default=None, repr=False)  # None in older snapshots: then every file counts as old

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "label": self.label,
            "workspace_root": self.workspace_root,
            "created_at": self.created_at,
            "elapsed_ms": self.elapsed_ms,
            "file_count": len(self.files),
            "tracked_paths": sorted(self.files.keys()),
            "mounted_bricks": list(self.mounted_bricks),
            "kvcore_checkpoint_sha": self.kvcore_checkpoint_sha,
            "kvcore_bundle_path": self.kvcore_bundle_path,
        }


@dataclass
class BeamRestoreResult:
    """Result of restoring a PatternSnapshot + brick manifest delta + post-restore scar."""

    ok: bool
    pattern_id: str
    label: str
    reason: str
    restored_files: list[str]
    removed_files: list[str]
    unchanged_files: list[str]
    bricks_to_evict: list[str]
    bricks_to_remount: list[str]
    bricks_unchanged: list[str]
    kvcore_checkpoint_sha: str
    kvcore_bundle_path: Optional[str]
    scar_recorded: bool
    scar: Optional[dict[str, Any]]
    scar_lines: list[str]
    elapsed_ms: float
    left_files: list[str] = field(default_factory=list)  # changed after the save and not put back
    note: str = ""  # one line for the person, or nothing

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pattern_id": self.pattern_id,
            "label": self.label,
            "reason": self.reason,
            "restored_files": list(self.restored_files),
            "removed_files": list(self.removed_files),
            "unchanged_files": list(self.unchanged_files),
            "brick_delta": {
                "evict": list(self.bricks_to_evict),
                "remount": list(self.bricks_to_remount),
                "unchanged": list(self.bricks_unchanged),
            },
            "bricks_to_evict": list(self.bricks_to_evict),
            "bricks_to_remount": list(self.bricks_to_remount),
            "bricks_unchanged": list(self.bricks_unchanged),
            "kvcore_checkpoint_sha": self.kvcore_checkpoint_sha,
            "kvcore_bundle_path": self.kvcore_bundle_path,
            "scar_recorded": self.scar_recorded,
            "scar": dict(self.scar) if isinstance(self.scar, Mapping) else self.scar,
            "scar_lines": list(self.scar_lines),
            "elapsed_ms": self.elapsed_ms,
            "left_files": list(self.left_files),
            "note": self.note,
        }


class TransporterPatternBuffer:
    """Thread-safe in-memory + state-dir atomic snapshot & scar-preserving rollback engine."""

    def __init__(
        self,
        *,
        state_dir: Optional[str | Path] = None,
        max_patterns: int = 32,
        aside_dir: Optional[str | Path] = None,
    ) -> None:
        """`aside_dir`: where beam-back keeps what it takes out. Needed if `state_dir` does not outlive the program."""
        self._lock = threading.RLock()
        self._state_dir: Optional[Path] = Path(state_dir).resolve() if state_dir is not None else None
        self._aside_dir = Path(aside_dir).resolve() if aside_dir is not None else self._state_dir / "beam_back" if self._state_dir else None
        self._max_patterns = max(1, int(max_patterns))
        self._patterns: list[PatternSnapshot] = []
        self._by_id: dict[str, PatternSnapshot] = {}
        self._rollbacks: list[dict[str, Any]] = []
        self._seq: int = 0

    def save_pattern(
        self,
        label: str,
        workspace_root: str | Path,
        tracked_paths: Sequence[str],
        mounted_bricks: Sequence[str],
        kvcore_checkpoint_sha: str = "",
        *,
        kvcore_bundle_path: Optional[str] = None,
    ) -> PatternSnapshot:
        """Capture an atomic snapshot of tracked files, mounted brick manifest, and `.kvcore` SHA."""
        t0 = time.perf_counter()
        ws = Path(workspace_root).resolve()
        clean_label = str(label or "").strip() or f"checkpoint_{self._seq + 1}"

        file_entries: dict[str, FilePatternEntry] = {}
        seen_paths: set[str] = set()
        for raw_p in tracked_paths:
            if not raw_p or "::" in str(raw_p):
                continue
            rel_str, full = _resolve_within_workspace(ws, str(raw_p))
            if rel_str in seen_paths:
                continue
            seen_paths.add(rel_str)
            if full.is_file():
                data = full.read_bytes()
                try:
                    mode = full.stat().st_mode & 0o777
                except OSError:
                    mode = None
                file_entries[rel_str] = FilePatternEntry(
                    rel_path=rel_str,
                    existed=True,
                    sha256=_sha256_bytes(data),
                    size_bytes=len(data),
                    mode=mode,
                    content_bytes=data,
                )
            else:
                file_entries[rel_str] = FilePatternEntry(
                    rel_path=rel_str,
                    existed=False,
                )

        before = ProjectBefore(ws, file_entries)
        with self._lock:
            self._seq += 1
            seed = f"{self._seq}|{clean_label}|{kvcore_checkpoint_sha}|{sorted(file_entries.keys())}"
            pat_id = f"pat_{self._seq:03d}_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:8]}"
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            snap = PatternSnapshot(
                pattern_id=pat_id,
                label=clean_label,
                workspace_root=str(ws),
                created_at=round(time.time(), 3),
                elapsed_ms=elapsed_ms,
                files=file_entries,
                mounted_bricks=list(dict.fromkeys(str(b) for b in mounted_bricks if str(b))),
                kvcore_checkpoint_sha=str(kvcore_checkpoint_sha or ""),
                kvcore_bundle_path=str(kvcore_bundle_path) if kvcore_bundle_path else None,
                before=before,
            )
            self._patterns.append(snap)
            self._by_id[pat_id] = snap
            while len(self._patterns) > self._max_patterns:
                evicted = self._patterns.pop(0)
                self._by_id.pop(evicted.pattern_id, None)
            self._persist_snapshot_locked(snap)
            return snap

    def _persist_snapshot_locked(self, snap: PatternSnapshot) -> None:
        if self._state_dir is None:
            return
        buf_dir = self._state_dir / "pattern_buffer"
        try:
            buf_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                **snap.to_summary_dict(),
                "files": {k: v.to_persisted_dict() for k, v in snap.files.items()},
            }
            raw = (json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            _atomic_write_bytes(buf_dir / f"{snap.pattern_id}.json", raw)
        except OSError:
            pass

    def _resolve_snapshot_locked(self, pattern_id_or_latest: Optional[str]) -> PatternSnapshot:
        if not self._patterns:
            raise KeyError("Pattern buffer is empty; run /beam-save first.")
        key = str(pattern_id_or_latest or "").strip()
        if not key or key.lower() == "latest":
            return self._patterns[-1]
        if key in self._by_id:
            return self._by_id[key]
        for snap in reversed(self._patterns):
            if snap.label == key or snap.pattern_id.startswith(key):
                return snap
        raise KeyError(f"Unknown pattern snapshot {pattern_id_or_latest!r}")

    def beam_back(
        self,
        pattern_id_or_latest: Optional[str] = None,
        *,
        reason: str = "",
        obstruction: str = "",
        pivot: str = "",
        current_mounted_bricks: Optional[Sequence[str]] = None,
        current_extra_paths: Sequence[str] = (),
        scar_recorder: Optional[Callable[..., Any]] = None,
        pre_scar_hook: Optional[Callable[[PatternSnapshot], Any]] = None,
        may_name: Callable[[str], bool] = lambda _rel: True,
    ) -> BeamRestoreResult:
        """Atomically restore workspace files to `pattern_id_or_latest`, compute brick delta, then record scar.

        `may_name`: which files the scar may name. It goes to the model.
        """
        t0 = time.perf_counter()
        with self._lock:
            snap = self._resolve_snapshot_locked(pattern_id_or_latest)

        ws = Path(snap.workspace_root).resolve()
        restored_files: list[str] = []
        removed_files: list[str] = []
        unchanged_files: list[str] = []
        left_files: list[str] = []
        aside = Aside(self._aside_dir or ws / ".kv_os" / "beam_back", snap.pattern_id)

        def put_back(rel: str, content: bytes, mode: Optional[int]) -> None:
            """The file as it was at the save. What stands there now is kept."""
            full = _plain_place(ws, rel)
            if full is None:
                left_files.append(rel)
                return
            try:
                if not full.is_symlink() and full.is_file() and full.read_bytes() == content:
                    unchanged_files.append(rel)
                    return
                if full.is_symlink() or full.exists():
                    aside.keep(full, rel, take=False)
                _atomic_write_bytes(full, content, mode=mode)
                restored_files.append(rel)
            except OSError:  # no room, no right to write, a folder of that name: the file stays as it is
                left_files.append(rel)

        def take_out(rel: str) -> None:
            """A file that was made after the save goes, but not for good."""
            full = _plain_place(ws, rel)
            if full is None or not (full.is_symlink() or full.exists()):
                unchanged_files.append(rel)
                return
            try:
                if full.is_dir() and not full.is_symlink():
                    raise IsADirectoryError(rel)
                aside.keep(full, rel, take=True)
                removed_files.append(rel)
            except OSError:
                left_files.append(rel)

        # 1) Every file whose text the snapshot holds
        for rel_str, entry in sorted(snap.files.items()):
            if entry.existed:
                put_back(rel_str, entry.content_bytes, entry.mode)
            else:
                take_out(rel_str)

        # 2) Files that were changed after the snapshot and whose text it does not hold. One that was there at the save is
        #    never taken away: it gets its old text if that is known for certain, or stays as it is.
        for raw_extra in dict.fromkeys(str(p) for p in current_extra_paths):
            if not raw_extra or "::" in raw_extra:
                continue
            try:
                rel_extra, _ = _resolve_within_workspace(ws, raw_extra)
            except ValueError:
                continue
            if rel_extra in snap.files or rel_extra in (*restored_files, *removed_files, *unchanged_files, *left_files):
                continue
            if snap.before is None or snap.before.was_there(rel_extra):
                if snap.before is not None and snap.before.is_same(ws, rel_extra):
                    unchanged_files.append(rel_extra)
                elif snap.before is not None and (old := snap.before.old_text(ws, rel_extra)) is not None:
                    put_back(rel_extra, *old)
                else:
                    left_files.append(rel_extra)
            else:
                take_out(rel_extra)
        note = _note(left_files, aside)

        # 3) Compute exact .kvb brick manifest delta
        cur_bricks = list(dict.fromkeys(str(b) for b in (current_mounted_bricks or ()) if str(b)))
        cur_set = set(cur_bricks)
        snap_bricks = list(snap.mounted_bricks)
        snap_set = set(snap_bricks)
        restored_set = set(restored_files)

        bricks_to_evict = [b for b in cur_bricks if b not in snap_set]
        bricks_to_remount = [b for b in snap_bricks if (b not in cur_set) or (b in restored_set)]
        bricks_unchanged = [b for b in snap_bricks if (b in cur_set) and (b not in restored_set)]

        # 4) Optional pre-scar hook (e.g. rewind .kvcore checkpoint BEFORE appending durable scar!)
        if callable(pre_scar_hook):
            pre_scar_hook(snap)

        # 5) Construct 5-line Obstruction->Pivot scar & record AFTER restore so pollution is erased while lesson survives
        eff_reason = str(reason or "").strip() or "Transporter pattern-buffer rollback"
        eff_obstruction = str(obstruction or "").strip() or eff_reason
        eff_pivot = str(pivot or "").strip() or f"Restored pattern {snap.pattern_id} ({snap.label}); pivot away from failed path"
        affected_preview = ", ".join([shown_name(f) for f in restored_files + removed_files if may_name(f)][:6]) or "(workspace clean)"
        attempt_str = f"Post-{snap.label} edits ({affected_preview})"
        witness_str = (
            f"beam_back={snap.pattern_id} restored={len(restored_files)} "
            f"removed={len(removed_files)} kvcore={snap.kvcore_checkpoint_sha[:12] or 'none'}"
        )
        scar_lines = [
            f"Pattern: {snap.pattern_id} ({snap.label})",
            f"Attempt: {attempt_str}",
            f"Obstruction: {eff_obstruction}",
            f"Pivot: {eff_pivot}",
            f"Witness: {witness_str}",
        ]
        scar_rec: Optional[dict[str, Any]] = None
        scar_recorded = False
        if callable(scar_recorder):
            scar_rec = scar_recorder(
                attempt=attempt_str,
                obstruction=eff_obstruction,
                pivot=eff_pivot,
                witness=witness_str,
                target=affected_preview,
            )
            scar_recorded = True

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        res = BeamRestoreResult(
            ok=True,
            pattern_id=snap.pattern_id,
            label=snap.label,
            reason=eff_reason,
            restored_files=restored_files,
            removed_files=removed_files,
            unchanged_files=unchanged_files,
            bricks_to_evict=bricks_to_evict,
            bricks_to_remount=bricks_to_remount,
            bricks_unchanged=bricks_unchanged,
            kvcore_checkpoint_sha=snap.kvcore_checkpoint_sha,
            kvcore_bundle_path=snap.kvcore_bundle_path,
            scar_recorded=scar_recorded,
            scar=scar_rec,
            scar_lines=scar_lines,
            elapsed_ms=elapsed_ms,
            left_files=left_files,
            note=note,
        )
        with self._lock:
            self._rollbacks.append({
                "ts": round(time.time(), 3),
                "pattern_id": snap.pattern_id,
                "label": snap.label,
                "reason": eff_reason,
                "obstruction": eff_obstruction,
                "pivot": eff_pivot,
                "restored_count": len(restored_files),
                "removed_count": len(removed_files),
                "scar_recorded": scar_recorded,
            })
        return res

    def list_patterns(self) -> list[dict[str, Any]]:
        with self._lock:
            return [p.to_summary_dict() for p in self._patterns]

    def rollback_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._rollbacks)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "count": len(self._patterns),
                "latest_pattern_id": self._patterns[-1].pattern_id if self._patterns else None,
                "latest_label": self._patterns[-1].label if self._patterns else None,
                "rollback_count": len(self._rollbacks),
            }
