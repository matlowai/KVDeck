"""Pi-inspired minimalist workspace tools (`read`, `write`, `edit`, `bash`) wired to KV Bricks.

Key shift from append-only coding agents:
  - `read(path)` mounts the file as an addressable KV brick in VRAM (returning a compact
    manifest handle + optional line window instead of pasting the full file into chat history).
  - `write(path, content)` and `edit(path, old_text, new_text)` update disk AND hot-patch
    ONLY that single KV brick (0 ms cascade on neighboring bricks via Engine Law #10!).
  - `bash(command)` runs synchronously inside `workspace_root` with thread caps (`OMP_NUM_THREADS=8`).
"""
from __future__ import annotations

import fnmatch
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

_SECRET_PATTERNS = (".env", ".env.*", "*.pem", "*.key", ".npmrc", ".kvstudio", ".kvstudio/*")


class WorkspaceSecurityError(PermissionError):
    """Raised when a tool attempts to escape `workspace_root` or access secret files."""


class WorkspaceKVTools:
    """Minimalist 4-tool workspace core backed by live KV brick mount/patch callbacks."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        on_mount_file: Callable[[str, str], dict[str, Any]],
        on_patch_file: Callable[[str, str], dict[str, Any]],
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._on_mount_file = on_mount_file
        self._on_patch_file = on_patch_file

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
        """Write/overwrite a file inside workspace and hot-patch its KV brick in place."""
        rel_str, full = self.resolve_safe_path(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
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
        """Exact string-replacement patch (Pi-style) + O(1) hot KV brick refresh."""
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
        full.write_text(after, encoding="utf-8")
        kv_info = self._on_patch_file(rel_str, after) if sync_kv else None
        return {
            "ok": True,
            "tool": "edit",
            "path": rel_str,
            "replaced": 1,
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def bash(self, command: str, *, timeout: int = 30) -> dict[str, Any]:
        """Run a synchronous workspace shell command with safe BLAS/OpenMP thread caps."""
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("OPENBLAS_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        proc = subprocess.run(
            ["bash", "-lc", command],
            cwd=str(self.workspace_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout)),
        )
        return {
            "ok": proc.returncode == 0,
            "tool": "bash",
            "command": command,
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
