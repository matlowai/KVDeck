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

import codecs
import fnmatch
import hashlib
import os
import selectors
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .extensions import GateDecision
from .footprint_memoizer import PytestSubprocessMemoizer, parse_memoizable_pytest_command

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
        enable_pytest_memo: bool = False,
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
        self.enable_pytest_memo: bool = bool(enable_pytest_memo)
        self.pytest_memoizer: Optional[PytestSubprocessMemoizer] = (
            PytestSubprocessMemoizer(self.workspace_root) if self.enable_pytest_memo else None
        )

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

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
        """Terminate an entire subprocess group (`start_new_session=True`) promptly without leaving orphans."""
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + 0.15
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def _run_streaming_bash(
        self,
        command: str,
        *,
        env: Mapping[str, str],
        timeout: int,
        on_output: Optional[Callable[[str], Any]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> tuple[int, str, str, bool]:
        """Run `bash -lc` in a new session, streaming stdout/stderr chunks and honoring `abort_event` via `os.killpg`."""
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(self.workspace_root),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            bufsize=0,
        )
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        out_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        err_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deadline = time.monotonic() + max(1, int(timeout))
        aborted = False

        sel = selectors.DefaultSelector()
        try:
            if proc.stdout is not None:
                os.set_blocking(proc.stdout.fileno(), False)
                sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
            if proc.stderr is not None:
                os.set_blocking(proc.stderr.fileno(), False)
                sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

            while True:
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                    self._terminate_process_group(proc)
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._terminate_process_group(proc)
                    out_tail = out_dec.decode(b"", final=True)
                    err_tail = err_dec.decode(b"", final=True)
                    if out_tail:
                        stdout_parts.append(out_tail)
                    if err_tail:
                        stderr_parts.append(err_tail)
                    raise subprocess.TimeoutExpired(
                        cmd=["bash", "-lc", command],
                        timeout=max(1, int(timeout)),
                        output="".join(stdout_parts),
                        stderr="".join(stderr_parts),
                    )

                keys = sel.get_map()
                if not keys:
                    if proc.poll() is not None:
                        break
                    time.sleep(min(0.02, remaining))
                    continue

                wait_s = min(0.05, remaining)
                events = sel.select(timeout=wait_s)
                if not events:
                    if proc.poll() is not None and not sel.get_map():
                        break
                    continue

                for key, _mask in events:
                    stream_obj = key.fileobj
                    stream_kind = key.data
                    fd = stream_obj.fileno()
                    try:
                        raw = os.read(fd, 4096)
                    except BlockingIOError:
                        continue
                    except OSError:
                        raw = b""
                    if not raw:
                        try:
                            sel.unregister(stream_obj)
                        except Exception:
                            pass
                        try:
                            stream_obj.close()
                        except Exception:
                            pass
                        continue
                    dec = out_dec if stream_kind == "stdout" else err_dec
                    chunk = dec.decode(raw, final=False)
                    if chunk:
                        if stream_kind == "stdout":
                            stdout_parts.append(chunk)
                        else:
                            stderr_parts.append(chunk)
                        if on_output is not None:
                            try:
                                on_output(chunk)
                            except Exception:
                                pass
        finally:
            for key in list(sel.get_map().values()):
                try:
                    sel.unregister(key.fileobj)
                except Exception:
                    pass
                try:
                    key.fileobj.close()
                except Exception:
                    pass
            sel.close()
            if proc.stdout is not None and not proc.stdout.closed:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr is not None and not proc.stderr.closed:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

        out_tail = out_dec.decode(b"", final=True)
        err_tail = err_dec.decode(b"", final=True)
        if out_tail:
            stdout_parts.append(out_tail)
            if on_output is not None:
                try:
                    on_output(out_tail)
                except Exception:
                    pass
        if err_tail:
            stderr_parts.append(err_tail)
            if on_output is not None:
                try:
                    on_output(err_tail)
                except Exception:
                    pass

        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                self._terminate_process_group(proc)
        exit_code = int(proc.returncode) if proc.returncode is not None else (-15 if aborted else 0)
        return exit_code, "".join(stdout_parts), "".join(stderr_parts), aborted

    def bash(
        self,
        command: str,
        *,
        timeout: int = 120,
        on_output: Optional[Callable[[str], Any]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        """Run a workspace shell command with live chunk streaming, cooperative abort (`os.killpg`), and KV auto-refresh."""
        if abort_event is not None and abort_event.is_set():
            return {
                "ok": False,
                "tool": "bash",
                "command": command,
                "exit_code": -15,
                "aborted": True,
                "stdout": "",
                "stderr": "",
                "refreshed_files": [],
                "created_files": [],
                "deleted_files": [],
            }

        if self._on_before_bash is not None:
            veto = _extract_veto(self._on_before_bash(command), "bash", {"command": command})
            if veto is not None:
                return veto

        # Phase 2.4: Opt-in FootprintMemoizedTestRunner fast-path for standard `pytest` commands
        parsed_pytest: Optional[dict[str, Any]] = None
        if self.enable_pytest_memo and self.pytest_memoizer is not None:
            parsed_pytest = parse_memoizable_pytest_command(command, self.workspace_root)
            if parsed_pytest is not None:
                hit = self.pytest_memoizer.try_lookup(parsed_pytest)
                if hit is not None:
                    if on_output is not None:
                        if hit.get("stdout"):
                            try:
                                on_output(str(hit["stdout"]))
                            except Exception:
                                pass
                        if hit.get("stderr"):
                            try:
                                on_output(str(hit["stderr"]))
                            except Exception:
                                pass
                    return {
                        "ok": hit["exit_code"] == 0,
                        "tool": "bash",
                        "command": command,
                        "exit_code": hit["exit_code"],
                        "stdout": hit["stdout"],
                        "stderr": hit["stderr"],
                        "memoized_pytest_hit": True,
                        "footprint_files": hit["footprint_files"],
                        "cache_key": hit["cache_key"],
                        "refreshed_files": [],
                        "created_files": [],
                        "deleted_files": [],
                    }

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

        memo_run: Optional[dict[str, Any]] = None
        aborted = False
        if parsed_pytest is not None and self.pytest_memoizer is not None:
            memo_run = self.pytest_memoizer.run_and_record(
                parsed_pytest,
                env=env,
                timeout=max(1, int(timeout)),
                allow_store=True,
            )

        if memo_run is not None:
            exit_code = int(memo_run["exit_code"])
            stdout_txt = str(memo_run["stdout"])
            stderr_txt = str(memo_run["stderr"])
            if on_output is not None:
                if stdout_txt:
                    try:
                        on_output(stdout_txt)
                    except Exception:
                        pass
                if stderr_txt:
                    try:
                        on_output(stderr_txt)
                    except Exception:
                        pass
        else:
            exit_code, stdout_txt, stderr_txt, aborted = self._run_streaming_bash(
                command,
                env=env,
                timeout=max(1, int(timeout)),
                on_output=on_output,
                abort_event=abort_event,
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

        # Fail-closed soundness: if a memoized pytest command mutated workspace files on disk, evict its cache entry!
        if memo_run is not None and (refreshed_files or created_files or deleted_files):
            if self.pytest_memoizer is not None and parsed_pytest is not None:
                with self.pytest_memoizer._lock:
                    self.pytest_memoizer.runner._last_by_test.pop(parsed_pytest["canonical_key"], None)
                    if memo_run.get("cache_key"):
                        self.pytest_memoizer.runner._by_key.pop(memo_run["cache_key"], None)
                        self.pytest_memoizer._outputs_by_key.pop(memo_run["cache_key"], None)

        res_out: dict[str, Any] = {
            "ok": (not aborted) and (exit_code == 0),
            "tool": "bash",
            "command": command,
            "exit_code": exit_code,
            "aborted": aborted,
            "stdout": stdout_txt,
            "stderr": stderr_txt,
            "refreshed_files": refreshed_files,
            "created_files": created_files,
            "deleted_files": deleted_files,
        }
        if memo_run is not None:
            res_out["memoized_pytest_hit"] = False
            res_out["footprint_files"] = list(memo_run.get("footprint_files") or [])
            res_out["cache_key"] = str(memo_run.get("cache_key") or "")
        return res_out
