#!/usr/bin/env python3
"""
KV-OS v3 — Law #18 (Lens 4 Wild Unlock #1): Memoized Verification via Dynamic Test Footprints.

Captures exact per-test dynamic file/function/data footprints using THREE complementary hooks:
  1. `sys.monitoring` (`PY_START`, Python 3.12+; `sys.settrace` fallback) — executed workspace functions.
  2. Process-wide active-tracer `sys.addaudithook` (`open`, `import`, `os.scandir`, `os.listdir`) —
     catches JSON/YAML/text fixture reads & dynamic imports inside `workspace_root`!
  3. Transitive workspace module-reference inspection (closure cells + globals of executed
     workspace modules) — catches pure module-level constant reads (`mod_const.THRESHOLD`)
     that execute zero functions in the defining module!

Keys every test result & Channel 3 observation by:
    `H(runner_tag, test_id, sorted (rel_path, sha256) pairs over dynamic footprint)`.

Closes Mythos 5.2 `#367` catches:
  - Captures module-level constants & JSON/data fixtures read via `open()`.
  - Removes dead `edited_files` fast-path; when `edited_files` is passed with `trust_edited_set=True`,
    genuinely short-circuits disk hashing in O(|footprint|), otherwise always verifies OIDs cleanly.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink import project_python


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return "<missing>"


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:20]


@dataclass
class TestResultRecord:
    test_id: str
    passed: bool
    error_summary: str
    duration_ms: float
    footprint_files: tuple[str, ...]
    footprint_symbols: tuple[str, ...]
    cache_key: str
    cached: bool = False


# Process-wide audit hook registered once (Python's sys.addaudithook cannot be removed,
# so we dispatch cleanly to the thread-local active DynamicFootprintTracer stack!).
_AUDIT_INSTALLED = False
_AUDIT_LOCK = threading.Lock()
_ACTIVE_TRACERS = threading.local()


def _get_tracer_stack() -> list["DynamicFootprintTracer"]:
    stk = getattr(_ACTIVE_TRACERS, "stack", None)
    if stk is None:
        stk = []
        _ACTIVE_TRACERS.stack = stk
    return stk


def _global_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    stk = getattr(_ACTIVE_TRACERS, "stack", None)
    if not stk:
        return
    if event == "open" and args:
        target = args[0]
        if isinstance(target, (str, bytes, os.PathLike)):
            for tr in stk:
                tr.record_path(target)
    elif event in ("os.scandir", "os.listdir") and args:
        target = args[0]
        if isinstance(target, (str, bytes, os.PathLike)):
            for tr in stk:
                tr.record_path(target)
    elif event == "import" and args:
        mod_name = args[0]
        if isinstance(mod_name, str):
            for tr in stk:
                tr.record_imported_module(mod_name)


def _ensure_audit_hook() -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return
    with _AUDIT_LOCK:
        if not _AUDIT_INSTALLED:
            sys.addaudithook(_global_audit_hook)
            _AUDIT_INSTALLED = True


class DynamicFootprintTracer:
    """Zero-dependency dynamic footprint collector scoped to `workspace_root`.

    Combines `sys.monitoring` (code execution) + `sys.addaudithook` (`open`/`import` data
    & fixture reads) + workspace module-reference inspection (pure constant imports).
    """

    def __init__(self, workspace_root: Path, entry_fn: Callable[[], None] | None = None) -> None:
        self.root = workspace_root.resolve()
        self._root_prefix = str(self.root) + os.sep
        self.entry_fn = entry_fn
        self.files: set[str] = set()
        self.symbols: set[str] = set()
        self._touched_modules: set[str] = set()
        self._tool_id: int | None = None
        self._prev_trace: Any = None

    def record_path(self, raw_path: str | bytes | os.PathLike[Any]) -> None:
        try:
            p_str = os.fsdecode(raw_path)
            if not p_str:
                return
            p = Path(p_str)
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            else:
                p = p.resolve()
            sp = str(p)
            if sp.startswith(self._root_prefix) and p.is_file():
                rel = sp[len(self._root_prefix):]
                if not rel.startswith("__pycache__") and "/__pycache__/" not in rel:
                    self.files.add(rel)
        except Exception:
            pass

    def record_imported_module(self, mod_name: str) -> None:
        self._touched_modules.add(mod_name)
        mod = sys.modules.get(mod_name)
        if mod is not None:
            mfile = getattr(mod, "__file__", None)
            if mfile:
                self.record_path(mfile)

    def _record_code(self, code: Any) -> None:
        fname = getattr(code, "co_filename", "")
        if not fname:
            return
        if fname.startswith(self._root_prefix):
            rel = fname[len(self._root_prefix):]
            self.files.add(rel)
            qname = getattr(code, "co_qualname", None) or getattr(code, "co_name", "<module>")
            if qname != "<module>":
                self.symbols.add(f"{rel}::{qname}")

    def _scan_module_constant_refs(self) -> None:
        """Walk globals & closure cells of the test entry function and touched workspace modules.

        Catches pure constant imports (`import mod_const; mod_const.LIMIT` or
        `from mod_const import LIMIT` when referenced via module object) that never trigger
        `PY_START` inside `mod_const.py`!
        """
        visited_mods: set[int] = set()
        queue: list[types.ModuleType] = []

        def enqueue_obj(obj: Any) -> None:
            if isinstance(obj, types.ModuleType):
                mfile = getattr(obj, "__file__", None)
                if mfile and str(Path(mfile).resolve()).startswith(self._root_prefix):
                    if id(obj) not in visited_mods:
                        visited_mods.add(id(obj))
                        self.record_path(mfile)
                        queue.append(obj)
            elif hasattr(obj, "__module__"):
                mname = getattr(obj, "__module__", None)
                if isinstance(mname, str):
                    m = sys.modules.get(mname)
                    if m is not None and id(m) not in visited_mods:
                        enqueue_obj(m)

        # Seed from entry_fn closure cells & globals
        if self.entry_fn is not None:
            for cell in (getattr(self.entry_fn, "__closure__", None) or ()):
                try:
                    enqueue_obj(cell.cell_contents)
                except ValueError:
                    pass
            fn_globs = getattr(self.entry_fn, "__globals__", None) or {}
            # Only enqueue modules actually referenced by bytecode names of entry_fn!
            code_names = set(getattr(getattr(self.entry_fn, "__code__", None), "co_names", ()))
            for name in code_names:
                if name in fn_globs:
                    enqueue_obj(fn_globs[name])

        # Seed from executed workspace files + dynamically imported modules
        for mname in list(self._touched_modules):
            m = sys.modules.get(mname)
            if m is not None:
                enqueue_obj(m)
        for m in list(sys.modules.values()):
            mfile = getattr(m, "__file__", None)
            if not mfile:
                continue
            try:
                sp = str(Path(mfile).resolve())
            except Exception:
                continue
            if sp.startswith(self._root_prefix):
                rel = sp[len(self._root_prefix):]
                if rel in self.files:
                    enqueue_obj(m)

        # Transitive workspace module dependency closure (bounded by workspace modules!)
        while queue:
            mod = queue.pop()
            for val in list(vars(mod).values()):
                enqueue_obj(val)

    def __enter__(self) -> "DynamicFootprintTracer":
        _ensure_audit_hook()
        _get_tracer_stack().append(self)

        if hasattr(sys, "monitoring"):
            mon = sys.monitoring
            for tid in (2, 3, 4, 5):
                try:
                    if mon.get_tool(tid) is None:
                        mon.use_tool_id(tid, "kvos3_footprint")
                        self._tool_id = tid
                        break
                except Exception:
                    continue
            if self._tool_id is not None:
                tid = self._tool_id
                mon.register_callback(tid, mon.events.PY_START, self._on_py_start)
                mon.set_events(tid, mon.events.PY_START)
                mon.restart_events()
                return self

        self._prev_trace = sys.gettrace()
        sys.settrace(self._trace_fn)
        return self

    def _on_py_start(self, code: Any, instruction_offset: int) -> Any:
        self._record_code(code)
        return sys.monitoring.DISABLE

    def _trace_fn(self, frame: Any, event: str, arg: Any) -> Any:
        if event == "call":
            self._record_code(frame.f_code)
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._tool_id is not None and hasattr(sys, "monitoring"):
                mon = sys.monitoring
                tid = self._tool_id
                try:
                    mon.set_events(tid, 0)
                    mon.register_callback(tid, mon.events.PY_START, None)
                    mon.free_tool_id(tid)
                finally:
                    self._tool_id = None
            else:
                sys.settrace(self._prev_trace)
        finally:
            stk = _get_tracer_stack()
            if stk and stk[-1] is self:
                stk.pop()
            elif self in stk:
                stk.remove(self)
        # Finalize closure/module constant refs after execution completes
        self._scan_module_constant_refs()


class FootprintMemoizedTestRunner:
    """Content-addressed memoized test verifier implementing Law #18."""

    def __init__(self, workspace_root: Path, runner_tag: str = "py_inproc_v2") -> None:
        self.root = workspace_root.resolve()
        self.runner_tag = runner_tag
        self._last_by_test: dict[str, TestResultRecord] = {}
        self._by_key: dict[str, TestResultRecord] = {}
        self.stats: dict[str, int] = {"hits": 0, "misses": 0, "execs": 0, "fast_path_hits": 0}

    def _compute_key(self, test_id: str, footprint_files: tuple[str, ...]) -> str:
        pairs = [f"{rel}:{_sha256_file(self.root / rel)}" for rel in sorted(footprint_files)]
        payload = f"{self.runner_tag}|{test_id}|" + ";".join(pairs)
        return _sha256_str(payload)

    def can_reuse_cached(
        self,
        test_id: str,
        *,
        edited_files: set[str] | None = None,
        trust_edited_set: bool = False,
    ) -> TestResultRecord | None:
        """Return cached TestResultRecord iff every file in `footprint(test)` is unchanged."""
        prev = self._last_by_test.get(test_id)
        if prev is None:
            return None
        # Genuine O(|footprint|) fast path ONLY when caller certifies exact monotonic delta
        if trust_edited_set and edited_files is not None:
            if not (set(prev.footprint_files) & edited_files):
                self.stats["fast_path_hits"] += 1
                return prev
            return None
        # Default content-addressed OID verification (100% sound even across /switch & untracked edits!)
        cur_key = self._compute_key(test_id, prev.footprint_files)
        return self._by_key.get(cur_key)

    def run_test(
        self,
        test_id: str,
        fn: Callable[[], None],
        *,
        extra_deps: tuple[str, ...] = (),
        edited_files: set[str] | None = None,
        trust_edited_set: bool = False,
        force_exec: bool = False,
    ) -> TestResultRecord:
        if not force_exec:
            cached = self.can_reuse_cached(
                test_id,
                edited_files=edited_files,
                trust_edited_set=trust_edited_set,
            )
            if cached is not None:
                self.stats["hits"] += 1
                self._last_by_test[test_id] = cached
                return TestResultRecord(
                    test_id=cached.test_id,
                    passed=cached.passed,
                    error_summary=cached.error_summary,
                    duration_ms=0.0,
                    footprint_files=cached.footprint_files,
                    footprint_symbols=cached.footprint_symbols,
                    cache_key=cached.cache_key,
                    cached=True,
                )

        self.stats["misses"] += 1
        self.stats["execs"] += 1
        t0 = time.perf_counter()
        passed = True
        err_s = ""
        with DynamicFootprintTracer(self.root, entry_fn=fn) as tracer:
            try:
                fn()
            except Exception as exc:
                passed = False
                err_s = f"{type(exc).__name__}: {exc}"
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        fp_files = tuple(sorted(tracer.files | set(extra_deps)))
        fp_syms = tuple(sorted(tracer.symbols))
        key = self._compute_key(test_id, fp_files)
        rec = TestResultRecord(
            test_id=test_id,
            passed=passed,
            error_summary=err_s,
            duration_ms=dur_ms,
            footprint_files=fp_files,
            footprint_symbols=fp_syms,
            cache_key=key,
            cached=False,
        )
        self._last_by_test[test_id] = rec
        self._by_key[key] = rec
        return rec


# ---------------------------------------------------------------------------
# Phase 2.4: Safe Subprocess `pytest` Fast-Path Memoizer (Zero False Hits)
# ---------------------------------------------------------------------------

_SHELL_UNSAFE_TOKENS: tuple[str, ...] = ("&&", "||", ";", "|", ">", "<", "`", "$(", "\n")

_PYTEST_UNSAFE_FLAGS: frozenset[str] = frozenset({
    "--pdb",
    "--pdbcls",
    "--trace",
    "-s",
    "--capture=no",
    "--lf",
    "--last-failed",
    "--ff",
    "--failed-first",
    "--nf",
    "--new-first",
    "--sw",
    "--stepwise",
    "--cov",
    "--forked",
    "--looponfail",
    "-f",
    "-n",
    "--numprocesses",
    "--dist",
    "--durations",
    "--cache-clear",
})

_PYTEST_SAFE_FLAGS_NO_VAL: frozenset[str] = frozenset({
    "-q",
    "--quiet",
    "-v",
    "--verbose",
    "-vv",
    "-vvv",
    "-x",
    "--exitfirst",
    "--no-header",
    "--no-summary",
    "-ra",
    "-rf",
    "-rA",
    "-rs",
    "-rx",
    "-rX",
    "--color=no",
    "--color=yes",
    "--disable-warnings",
    "-Wignore",
    "--strict-markers",
    "--strict-config",
})

_PYTEST_SAFE_FLAGS_WITH_VAL: frozenset[str] = frozenset({
    "-k",
    "-m",
    "--tb",
    "--maxfail",
    "-W",
    "-o",
    "--rootdir",
    "--import-mode",
})

_SUBPROCESS_PYTEST_DRIVER: str = r"""
import json, os, sys
from pathlib import Path
ws = Path(sys.argv[1]).resolve()
fp_out = Path(sys.argv[2])
pytest_args = sys.argv[3:]
repo_parent = os.environ.get("KVLINK_REPO_ROOT")
if repo_parent and repo_parent not in sys.path:
    sys.path.insert(0, repo_parent)
if str(ws) not in sys.path:
    sys.path.insert(0, str(ws))
from kvlink.os_core.footprint_memoizer import DynamicFootprintTracer
import pytest
rc = 1
with DynamicFootprintTracer(ws) as tracer:
    rc = int(pytest.main(pytest_args))
fp_out.write_text(
    json.dumps({"files": sorted(tracer.files), "symbols": sorted(tracer.symbols)}),
    encoding="utf-8",
)
raise SystemExit(rc)
"""


def parse_memoizable_pytest_command(command: str, workspace_root: Path) -> Optional[dict[str, Any]]:
    """Return parsed `{python_bin, pytest_args, target_files, canonical_key}` iff `command` is a safe standard pytest invocation."""
    raw = str(command or "").strip()
    if not raw or any(tok in raw for tok in _SHELL_UNSAFE_TOKENS):
        return None
    try:
        tokens = shlex.split(raw)
    except ValueError:
        return None
    if not tokens:
        return None

    ws = workspace_root.resolve()
    path = project_python.surroundings(ws).get("PATH", "")
    python_bin: Optional[str] = None
    rest: list[str] = []

    head = tokens[0]
    head_name = Path(head).name
    if head_name == "pytest":
        pytest_path = head if Path(head).is_file() else (shutil.which(head, path=path) or "")
        # Read shebang from pytest script to use its exact venv Python (fall back to sys.executable)
        if pytest_path and Path(pytest_path).is_file():
            try:
                first_line = Path(pytest_path).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
                if first_line.startswith("#!"):
                    sb = shlex.split(first_line[2:].strip())
                    if sb:
                        cand_py = sb[-1] if Path(sb[0]).name == "env" and len(sb) >= 2 else sb[0]
                        if Path(cand_py).is_file():
                            python_bin = cand_py
            except Exception:
                pass
        if not python_bin:
            return None
        rest = tokens[1:]
    elif head_name in ("python", "python3") or head_name.startswith("python3."):
        if len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
            python_bin = head if Path(head).is_file() else shutil.which(head, path=path)
            if not python_bin:
                return None
            rest = tokens[3:]
        else:
            return None
    else:
        return None

    target_files: list[str] = []
    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok.startswith("-"):
            base_flag = tok.split("=", 1)[0]
            if base_flag in _PYTEST_UNSAFE_FLAGS or tok in _PYTEST_UNSAFE_FLAGS:
                return None
            if tok in _PYTEST_SAFE_FLAGS_NO_VAL:
                idx += 1
                continue
            if base_flag in _PYTEST_SAFE_FLAGS_WITH_VAL:
                if "=" in tok:
                    idx += 1
                else:
                    if idx + 1 >= len(rest):
                        return None
                    idx += 2
                continue
            # Unknown flag -> fail closed to real bash!
            return None
        # Positional nodeid / path target
        file_part = tok.split("::", 1)[0]
        if file_part:
            cand_p = (ws / file_part).resolve()
            try:
                rel = cand_p.relative_to(ws).as_posix()
            except ValueError:
                return None
            if cand_p.is_file():
                target_files.append(rel)
        idx += 1

    canonical = "pytest " + " ".join(rest)
    return {
        "python_bin": python_bin,
        "pytest_args": list(rest),
        "target_files": sorted(set(target_files)),
        "canonical_key": canonical,
    }


class PytestSubprocessMemoizer:
    """Opt-in content-addressed `pytest` fast-path behind `WorkspaceKVTools.bash(...)` (Phase 2.4)."""

    def __init__(self, workspace_root: Path) -> None:
        self.root = workspace_root.resolve()
        self.runner = FootprintMemoizedTestRunner(self.root, runner_tag="pytest_subproc_v1")
        self._outputs_by_key: dict[str, dict[str, Any]] = {}
        self._last_discovery_sig: dict[str, str] = {}
        self._lock = threading.RLock()

    def _discovery_signature(self) -> str:
        """Hash sorted test file names in workspace so adding/removing tests invalidates discovery runs."""
        found: list[str] = []
        skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".kv_os", ".kvcore", ".kvdeck", "node_modules"}
        for dp, dnames, fnames in os.walk(self.root):
            dnames[:] = [d for d in sorted(dnames) if d not in skip]
            for fn in sorted(fnames):
                if (fn.startswith("test_") or fn.endswith("_test.py")) and fn.endswith(".py"):
                    p = Path(dp) / fn
                    try:
                        found.append(p.relative_to(self.root).as_posix())
                    except ValueError:
                        continue
        return _sha256_str("\n".join(found))

    def try_lookup(self, parsed: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """Return cached subprocess result iff every dynamic footprint file (and discovery set) is unchanged."""
        ckey = str(parsed["canonical_key"])
        has_targets = bool(parsed.get("target_files"))
        with self._lock:
            if not has_targets:
                if self._last_discovery_sig.get(ckey) != self._discovery_signature():
                    return None
            rec = self.runner.can_reuse_cached(ckey)
            if rec is None:
                return None
            payload = self._outputs_by_key.get(rec.cache_key)
            if payload is None:
                return None
            self.runner.stats["hits"] += 1
            return {
                "exit_code": int(payload["exit_code"]),
                "stdout": f"[memoized-pytest hit | footprint={len(rec.footprint_files)} files | key={rec.cache_key[:10]}]\n"
                + str(payload["stdout"]),
                "stderr": str(payload["stderr"]),
                "footprint_files": list(rec.footprint_files),
                "cache_key": rec.cache_key,
                "memoized_pytest_hit": True,
            }

    def run_and_record(
        self,
        parsed: Mapping[str, Any],
        *,
        env: Mapping[str, str],
        timeout: int = 120,
        allow_store: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Run pytest under `DynamicFootprintTracer` in a subprocess; return None to fall back to raw bash on infra errors."""
        python_bin = str(parsed["python_bin"])
        pytest_args = list(parsed["pytest_args"])
        target_files = list(parsed.get("target_files") or [])
        ckey = str(parsed["canonical_key"])

        run_env = dict(env)
        # Prevent CPython same-second/same-size stale .pyc cache hits after rapid edits
        run_env["PYTHONDONTWRITEBYTECODE"] = "1"
        # Ensure subprocess can import `kvlink.os_core.footprint_memoizer`
        kvlink_root = str(Path(__file__).resolve().parents[2])
        run_env["KVLINK_REPO_ROOT"] = kvlink_root
        old_pp = run_env.get("PYTHONPATH", "")
        run_env["PYTHONPATH"] = kvlink_root + (os.pathsep + old_pp if old_pp else "")

        with tempfile.NamedTemporaryFile(prefix="kv_pytest_fp_", suffix=".json", delete=False) as tf:
            fp_path = Path(tf.name)
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [python_bin, "-B", "-c", _SUBPROCESS_PYTEST_DRIVER, str(self.root), str(fp_path), *pytest_args],
                cwd=str(self.root),
                env=run_env,
                capture_output=True,
                text=True,
                timeout=max(1, int(timeout)),
            )
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if not fp_path.is_file() or fp_path.stat().st_size == 0:
                # e.g., pytest not installed in python_bin -> transparent fallback to real bash
                return None
            fp_data = json.loads(fp_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        finally:
            try:
                fp_path.unlink(missing_ok=True)
            except OSError:
                pass

        fp_files = tuple(sorted(set(fp_data.get("files") or []) | set(target_files)))
        fp_syms = tuple(sorted(set(fp_data.get("symbols") or [])))
        cache_key = ""
        if allow_store and fp_files:
            with self._lock:
                self.runner.stats["misses"] += 1
                self.runner.stats["execs"] += 1
                cache_key = self.runner._compute_key(ckey, fp_files)
                rec = TestResultRecord(
                    test_id=ckey,
                    passed=(proc.returncode == 0),
                    error_summary="" if proc.returncode == 0 else proc.stderr[:240],
                    duration_ms=dur_ms,
                    footprint_files=fp_files,
                    footprint_symbols=fp_syms,
                    cache_key=cache_key,
                    cached=False,
                )
                self.runner._last_by_test[ckey] = rec
                self.runner._by_key[cache_key] = rec
                self._outputs_by_key[cache_key] = {
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                }
                if not target_files:
                    self._last_discovery_sig[ckey] = self._discovery_signature()

        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "footprint_files": list(fp_files),
            "cache_key": cache_key,
            "memoized_pytest_hit": False,
        }

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self.runner.stats)
