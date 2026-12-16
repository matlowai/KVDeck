"""Pi-inspired minimalist workspace tools (`read`, `write`, `edit`, `bash`) wired to KV Bricks.

Key shift from append-only coding agents:
  - `read(path)` mounts the file as an addressable KV brick in VRAM (returning a compact
    manifest handle + optional line window instead of pasting the full file into chat history).
  - `write(path, content)` and `edit(path, old_text, new_text)` pass through veto-capable
    pre-action gates (`on_before_write`, `on_before_edit` + `ConstitutionalWatcher`) BEFORE
    touching disk, then hot-patch ONLY that single KV brick (0 ms cascade on neighbors!).
  - `bash(command)` passes through `on_before_bash`, hashes tracked workspace files before
    and after execution, runs inside `workspace_root` with BLAS/OpenMP thread caps
    (`OMP_NUM_THREADS=8`), and automatically refreshes any tracked files mutated on disk!
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .extensions import GateDecision

_SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    ".npmrc",
    ".kvstudio",
    ".kvstudio/*",
    ".kv_os",
    ".kv_os/*",
)

_BASH_SCAN_SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    ".kv_os",
    ".kvstudio",
    "target",
    "dist",
    "build",
})


class WorkspaceSecurityError(PermissionError):
    """Raised when a tool attempts to escape `workspace_root` or access secret files."""


def _hash_file_bytes(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


def _extract_veto(gate_res: Any, tool_name: str, target_info: dict[str, Any]) -> Optional[dict[str, Any]]:
    if gate_res is None or gate_res is True:
        return None
    if isinstance(gate_res, GateDecision):
        if gate_res.allowed:
            return None
        return {
            "ok": False,
            "vetoed": True,
            "tool": tool_name,
            **target_info,
            "reasons": list(gate_res.reasons),
            "violations": list(gate_res.findings),
            "gate": gate_res.to_dict(),
        }
    if gate_res is False:
        return {
            "ok": False,
            "vetoed": True,
            "tool": tool_name,
            **target_info,
            "reasons": [f"Pre-action gate vetoed {tool_name}"],
            "violations": [],
        }
    if isinstance(gate_res, Mapping):
        if gate_res.get("allowed") is False or gate_res.get("vetoed") is True or gate_res.get("veto") is True:
            reasons = list(gate_res.get("reasons") or [])
            if not reasons and gate_res.get("reason"):
                reasons = [str(gate_res["reason"])]
            return {
                "ok": False,
                "vetoed": True,
                "tool": tool_name,
                **target_info,
                "reasons": reasons or [f"Pre-action gate vetoed {tool_name}"],
                "violations": list(gate_res.get("violations") or gate_res.get("findings") or []),
                "gate": dict(gate_res),
            }
    return None


class WorkspaceKVTools:
    """Minimalist 4-tool workspace core backed by live KV brick mount/patch callbacks & pre-action gates."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        on_mount_file: Callable[[str, str], dict[str, Any]],
        on_patch_file: Callable[[str, str], dict[str, Any]],
        on_before_write: Optional[Callable[[str, str], Any]] = None,
        on_before_edit: Optional[Callable[[str, str, str, str], Any]] = None,
        on_before_bash: Optional[Callable[[str], Any]] = None,
        on_list_tracked_files: Optional[Callable[[], Sequence[str]]] = None,
        on_file_deleted: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._on_mount_file = on_mount_file
        self._on_patch_file = on_patch_file
        self._on_before_write = on_before_write
        self._on_before_edit = on_before_edit
        self._on_before_bash = on_before_bash
        self._on_list_tracked_files = on_list_tracked_files
        self._on_file_deleted = on_file_deleted
        self._touched_files: set[str] = set()

    def resolve_safe_path(self, rel_path: str) -> tuple[str, Path]:
        raw = str(rel_path or "").strip()
        if not raw:
            raise WorkspaceSecurityError("Path must be non-empty")
        candidate = (self.workspace_root / raw).resolve()
        try:
            rel = candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise WorkspaceSecurityError(f"Path escapes workspace root: {rel_path!r}") from exc
        rel_str = rel.as_posix()
        parts = rel.parts
        for part in parts:
            for pat in _SECRET_PATTERNS:
                if fnmatch.fnmatch(part, pat) or fnmatch.fnmatch(rel_str, pat):
                    raise WorkspaceSecurityError(f"Access denied by secret guardrail: {rel_str!r}")
        return rel_str, candidate

    def read(
        self,
        path: str,
        *,
        mount_to_kv: bool = True,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> dict[str, Any]:
        """Read a workspace file and mount it directly onto the live KV bus."""
        rel_str, full = self.resolve_safe_path(path)
        if not full.exists() or not full.is_file():
            raise FileNotFoundError(f"Workspace file not found: {rel_str}")
        raw_bytes = full.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            raise ValueError(f"Refusing to mount binary file: {rel_str}")
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        self._touched_files.add(rel_str)

        kv_info: Optional[dict[str, Any]] = None
        if mount_to_kv:
            kv_info = self._on_mount_file(rel_str, text)

        snippet: Optional[str] = None
        if start_line is not None or end_line is not None:
            s = max(1, int(start_line or 1))
            e = min(len(lines), int(end_line or len(lines)))
            snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))

        return {
            "ok": True,
            "tool": "read",
            "path": rel_str,
            "total_lines": len(lines),
            "bytes": len(raw_bytes),
            "mounted_to_kv": bool(mount_to_kv),
            "kv": kv_info,
            "snippet": snippet,
        }

    def write(self, path: str, content: str, *, sync_kv: bool = True) -> dict[str, Any]:
        """Write/overwrite a file inside workspace (gated before disk write) and CoW hot-patch its KV brick."""
        rel_str, full = self.resolve_safe_path(path)
        if self._on_before_write is not None:
            veto = _extract_veto(self._on_before_write(rel_str, content), "write", {"path": rel_str})
            if veto is not None:
                return veto

        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        self._touched_files.add(rel_str)
        kv_info = self._on_patch_file(rel_str, content) if sync_kv else None
        return {
            "ok": True,
            "tool": "write",
            "path": rel_str,
            "bytes": len(content.encode("utf-8")),
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def edit(self, path: str, old_text: str, new_text: str, *, sync_kv: bool = True) -> dict[str, Any]:
        """Exact string-replacement patch (gated before disk write) + O(1) CoW KV brick refresh."""
        rel_str, full = self.resolve_safe_path(path)
        if not full.exists():
            raise FileNotFoundError(f"Workspace file not found: {rel_str}")
        before = full.read_text(encoding="utf-8")
        count = before.count(old_text)
        if count == 0:
            raise ValueError(f"Exact target string not found in {rel_str}")
        if count > 1:
            raise ValueError(f"Target string matched {count} times in {rel_str}; provide more surrounding context")
        after = before.replace(old_text, new_text, 1)

        if self._on_before_edit is not None:
            veto = _extract_veto(
                self._on_before_edit(rel_str, old_text, new_text, after),
                "edit",
                {"path": rel_str},
            )
            if veto is not None:
                return veto

        full.write_text(after, encoding="utf-8")
        self._touched_files.add(rel_str)
        kv_info = self._on_patch_file(rel_str, after) if sync_kv else None
        return {
            "ok": True,
            "tool": "edit",
            "path": rel_str,
            "replaced": 1,
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def _collect_tracked_rel_paths(self) -> list[str]:
        candidates = set(self._touched_files)
        if self._on_list_tracked_files is not None:
            try:
                for item in self._on_list_tracked_files():
                    base = str(item or "").split("::", 1)[0].strip()
                    if base:
                        candidates.add(base)
            except Exception:
                pass
        safe_paths: list[str] = []
        for rel in sorted(candidates):
            try:
                clean_rel, _ = self.resolve_safe_path(rel)
                safe_paths.append(clean_rel)
            except WorkspaceSecurityError:
                continue
        return safe_paths

    def _snapshot_workspace_stats(self, max_files: int = 2000) -> dict[str, Optional[tuple[int, int]]]:
        """Fast stat-only (mtime_ns, size) sweep to avoid 2x full-workspace SHA-256 reads on every bash()."""
        tracked = set(self._collect_tracked_rel_paths())
        stats: dict[str, Optional[tuple[int, int]]] = {}
        for rel in tracked:
            p = self.workspace_root / rel
            try:
                st = p.stat()
                stats[rel] = (int(st.st_mtime_ns), int(st.st_size)) if p.is_file() else None
            except OSError:
                stats[rel] = None
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(self.workspace_root):
            dirnames[:] = [d for d in dirnames if d not in _BASH_SCAN_SKIP_DIRS and not d.startswith(".kv")]
            for fname in filenames:
                if scanned >= max_files:
                    return stats
                full = Path(dirpath) / fname
                try:
                    rel_str, safe_path = self.resolve_safe_path(str(full.relative_to(self.workspace_root)))
                except (ValueError, WorkspaceSecurityError):
                    continue
                scanned += 1
                if rel_str not in stats:
                    try:
                        st = safe_path.stat()
                        stats[rel_str] = (int(st.st_mtime_ns), int(st.st_size))
                    except OSError:
                        stats[rel_str] = None
        return stats

    def bash(self, command: str, *, timeout: int = 120) -> dict[str, Any]:
        """Run a synchronous workspace shell command, stat-sweeping before/after to auto-refresh mutated KV bricks."""
        if self._on_before_bash is not None:
            veto = _extract_veto(self._on_before_bash(command), "bash", {"command": command})
            if veto is not None:
                return veto

        before_stats = self._snapshot_workspace_stats()
        tracked_before_hashes = {
            rel: _hash_file_bytes(self.workspace_root / rel)
            for rel in self._collect_tracked_rel_paths()
        }

        env = dict(os.environ)
        for _tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            try:
                cur_t = int(env.get(_tk, "8"))
            except ValueError:
                cur_t = 8
            env[_tk] = str(max(1, min(cur_t, 8)))
        proc = subprocess.run(
            ["bash", "-lc", command],
            cwd=str(self.workspace_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout)),
        )

        after_stats = self._snapshot_workspace_stats()
        all_rels = sorted(set(before_stats.keys()) | set(after_stats.keys()))
        refreshed_files: list[str] = []
        created_files: list[str] = []
        deleted_files: list[str] = []
        for rel in all_rels:
            old_st = before_stats.get(rel)
            new_st = after_stats.get(rel)
            if new_st is None and old_st is None:
                continue
            if new_st is None:
                deleted_files.append(rel)
                if self._on_file_deleted is not None:
                    self._on_file_deleted(rel)
                continue
            if old_st == new_st:
                # For tracked files, still verify content hash in case mtime granularity hid an in-place edit.
                if rel not in tracked_before_hashes:
                    continue
                if _hash_file_bytes(self.workspace_root / rel) == tracked_before_hashes[rel]:
                    continue
            fpath = self.workspace_root / rel
            try:
                raw_bytes = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes[:4096]:
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            self._touched_files.add(rel)
            if old_st is None:
                self._on_mount_file(rel, text)
                created_files.append(rel)
            else:
                self._on_patch_file(rel, text)
                refreshed_files.append(rel)

        return {
            "ok": proc.returncode == 0,
            "tool": "bash",
            "command": command,
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "refreshed_files": refreshed_files,
            "created_files": created_files,
            "deleted_files": deleted_files,
        }
