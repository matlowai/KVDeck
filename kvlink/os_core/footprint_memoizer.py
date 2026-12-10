#!/usr/bin/env python3
"""
KV-OS v3 — Law #18 (Lens 4 Wild Unlock #1): Memoized Verification via Dynamic Test Footprints.

Captures exact per-test dynamic file/function footprints using Python 3.12+ `sys.monitoring`
(falling back cleanly to `sys.settrace` on Python <= 3.11), keys every test result & Channel 3
observation by `H(sorted footprint (rel_path, blob_sha256) pairs, test_id, runner_tag)`, and
makes Separation Logic's Frame Rule computable relative to the test suite!

Directly attacks Lens 2 Flaw #4 (EPYC 8-thread `pytest` CPU queue bottleneck) AND Lens 4
Flaw #3 (unsound static call graphs under Python dynamic dispatch / monkeypatch / fixtures).

CPU Kill-Bar (Lens 4 §4 Unlock #1):
  Empty footprint intersection (`footprint(test) ∩ edited_files == ∅`) must predict an
  unchanged test outcome on >= 99% of mutations!
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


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


class DynamicFootprintTracer:
    """Zero-dependency dynamic footprint collector scoped to a workspace root.

    Uses `sys.monitoring` on Python 3.12+ (near-zero overhead, line/call events) and
    `sys.settrace` on Python 3.10/3.11.
    """

    def __init__(self, workspace_root: Path) -> None:
        self.root = workspace_root.resolve()
        self._root_prefix = str(self.root) + os.sep
        self.files: set[str] = set()
        self.symbols: set[str] = set()
        self._tool_id: int | None = None
        self._prev_trace: Any = None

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

    def __enter__(self) -> "DynamicFootprintTracer":
        if hasattr(sys, "monitoring"):
            mon = sys.monitoring
            # Pick a free monitoring tool slot (prefer OPTIMIZER_ID / DEBUGGER_ID / 2..5)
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

        # Fallback: sys.settrace (Python <= 3.11 or all monitoring slots busy)
        self._prev_trace = sys.gettrace()
        sys.settrace(self._trace_fn)
        return self

    def _on_py_start(self, code: Any, instruction_offset: int) -> Any:
        self._record_code(code)
        # Returning DISABLE skips future PY_START callbacks on this exact code object
        # while STILL keeping it recorded — ultra-fast O(unique functions) overhead!
        return sys.monitoring.DISABLE

    def _trace_fn(self, frame: Any, event: str, arg: Any) -> Any:
        if event == "call":
            self._record_code(frame.f_code)
        return None  # Only trace call entry (zero per-line overhead!)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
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


class FootprintMemoizedTestRunner:
    """Content-addressed memoized test verifier implementing Law #18.

    For each test:
      - Tracks its dynamic execution footprint `F(test) = sorted(rel_path)` (plus
        any explicitly declared data/config dependencies).
      - Computes `key = H(test_id, runner_tag, [(p, sha256(p)) for p in F(test)])`.
      - On subsequent runs (same agent, peer agent, /fork, /switch), if every file in
        `F(test)` has an identical blob OID, returns the memoized verdict in <0.1 ms!
      - If ANY file in `F(test)` changed, re-executes the test and updates `F(test)`.
    """

    def __init__(self, workspace_root: Path, runner_tag: str = "py_inproc_v1") -> None:
        self.root = workspace_root.resolve()
        self.runner_tag = runner_tag
        # test_id -> last known TestResultRecord
        self._last_by_test: dict[str, TestResultRecord] = {}
        # cache_key -> TestResultRecord (survives /switch back to older tree states!)
        self._by_key: dict[str, TestResultRecord] = {}
        self.stats: dict[str, int] = {"hits": 0, "misses": 0, "execs": 0}

    def _compute_key(self, test_id: str, footprint_files: tuple[str, ...]) -> str:
        pairs = [f"{rel}:{_sha256_file(self.root / rel)}" for rel in sorted(footprint_files)]
        payload = f"{self.runner_tag}|{test_id}|" + ";".join(pairs)
        return _sha256_str(payload)

    def can_reuse_cached(self, test_id: str, edited_files: set[str] | None = None) -> TestResultRecord | None:
        """Check whether the previously recorded footprint for `test_id` is completely clean."""
        prev = self._last_by_test.get(test_id)
        if prev is None:
            return None
        # Fast-path set intersection check (when caller knows exact edited file set)
        if edited_files is not None and not (set(prev.footprint_files) & edited_files):
            # Still verify current OID key so content-addressing stays sound even across /switch!
            cur_key = self._compute_key(test_id, prev.footprint_files)
            hit = self._by_key.get(cur_key)
            if hit is not None:
                return hit
        cur_key = self._compute_key(test_id, prev.footprint_files)
        return self._by_key.get(cur_key)

    def run_test(
        self,
        test_id: str,
        fn: Callable[[], None],
        *,
        extra_deps: tuple[str, ...] = (),
        edited_files: set[str] | None = None,
        force_exec: bool = False,
    ) -> TestResultRecord:
        if not force_exec:
            cached = self.can_reuse_cached(test_id, edited_files=edited_files)
            if cached is not None:
                self.stats["hits"] += 1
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
        with DynamicFootprintTracer(self.root) as tracer:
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
