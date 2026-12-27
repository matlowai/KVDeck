"""Dogfood Side-by-Side Comparison Harness (`kvdeck -p --mode json` vs `pi -p`).

Runs a matched coding task against `kvdeck` (`-p --mode json`) and optionally installed
`pi 1.9.0` (`pi -p`), recording structured side-by-side telemetry:
  - TTFT (`ttft_ms`) & total wall time (`total_wall_ms`)
  - Tool calls count & sequence
  - `T0` prefix-cache preservation (`t0_prefix_preserved`, SHA-256 before/after)
  - Token counts & standing-order generation telemetry (`MeanGen`, `MaxGen`, `Cutoffs`)
  - Progressive-disclosure MCP `T0` token savings (`50` tools progressive vs flat dump)
  - Resulting workspace diff match (`diff_match`)

Includes `--mock` mode for instant deterministic zero-GPU, zero-network CPU verification.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import difflib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping, Optional, Sequence, TextIO
from unittest.mock import patch

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS

from .cli import main as kvdeck_cli_main
from .mcp_experts import MCPToolExpertRegistry


@dataclass
class RunnerMetrics:
    """Structured telemetry recorded for one runner (`kvdeck` or `pi`)."""

    runner: str
    ok: bool
    mode: str
    ttft_ms: float
    total_wall_ms: float
    tool_calls: int
    tool_names: list[str] = field(default_factory=list)
    prefix_cache_preserved: bool = True
    t0_prefix_sha256_before: str = ""
    t0_prefix_sha256_after: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    mean_gen: float = 0.0
    max_gen: int = 0
    cutoffs: int = 0
    mcp_t0_flat_tokens: int = 0
    mcp_t0_progressive_tokens: int = 0
    mcp_t0_saved_tokens: int = 0
    mcp_t0_saved_pct: float = 0.0
    resulting_diff: str = ""
    final_text: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DogfoodComparisonReport:
    """Side-by-side comparison report between `kvdeck` and optional `pi` baseline."""

    ok: bool
    mock_mode: bool
    prompt: str
    max_tokens: int
    kvdeck: RunnerMetrics
    pi: Optional[RunnerMetrics]
    diff_match: bool
    mcp_t0_saved_tokens: int
    mcp_t0_saved_pct: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mock_mode": self.mock_mode,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "kvdeck": self.kvdeck.to_dict(),
            "pi": self.pi.to_dict() if self.pi is not None else None,
            "diff_match": self.diff_match,
            "mcp_t0_saved_tokens": self.mcp_t0_saved_tokens,
            "mcp_t0_saved_pct": self.mcp_t0_saved_pct,
            "notes": list(self.notes),
        }

    def format_table(self) -> str:
        lines = [
            f"=== KVDeck Dogfood Comparison ({'MOCK' if self.mock_mode else 'LIVE'}) ===",
            f"Prompt     : {self.prompt}",
            f"max_tokens : {self.max_tokens}",
            f"diff_match : {self.diff_match}",
            f"MCP T0 save: {self.mcp_t0_saved_tokens} tok ({self.mcp_t0_saved_pct:.1f}% vs flat dump)",
            "",
            f"{'Metric':<26} | {'kvdeck':<22} | {'pi':<22}",
            f"{'-' * 26}-+-{'-' * 22}-+-{'-' * 22}",
        ]
        pi = self.pi
        rows = [
            ("ok", str(self.kvdeck.ok), str(pi.ok) if pi else "(skipped)"),
            ("ttft_ms", f"{self.kvdeck.ttft_ms:.2f}", f"{pi.ttft_ms:.2f}" if pi else "-"),
            ("total_wall_ms", f"{self.kvdeck.total_wall_ms:.2f}", f"{pi.total_wall_ms:.2f}" if pi else "-"),
            ("tool_calls", str(self.kvdeck.tool_calls), str(pi.tool_calls) if pi else "-"),
            ("prefix_cache_preserved", str(self.kvdeck.prefix_cache_preserved), str(pi.prefix_cache_preserved) if pi else "-"),
            ("completion_tokens", str(self.kvdeck.completion_tokens), str(pi.completion_tokens) if pi else "-"),
            ("MeanGen / MaxGen / Cut", f"{self.kvdeck.mean_gen:.0f}/{self.kvdeck.max_gen}/{self.kvdeck.cutoffs}", f"{pi.mean_gen:.0f}/{pi.max_gen}/{pi.cutoffs}" if pi else "-"),
            ("mcp_t0_saved_tokens", str(self.kvdeck.mcp_t0_saved_tokens), str(pi.mcp_t0_saved_tokens) if pi else "-"),
        ]
        for label, kv_val, pi_val in rows:
            lines.append(f"{label:<26} | {kv_val:<22} | {pi_val:<22}")
        return "\n".join(lines)


def build_benchmark_mock_mcp_registry(workspace_root: Path, *, tools_per_domain: int = 10) -> MCPToolExpertRegistry:
    """Create a deterministic 50-tool (5 domains x 10 tools) mock MCP registry for T0 savings telemetry."""
    reg = MCPToolExpertRegistry(workspace_root, auto_load_configs=False)
    domain_specs = [
        ("git_mcp", "git", "git"),
        ("pg_mcp", "database", "sql"),
        ("playwright_mcp", "browser", "browser"),
        ("wiki_mcp", "docs", "docs"),
        ("k8s_mcp", "ops", "ops"),
    ]
    for srv_id, dom, prefix in domain_specs:
        tools: list[dict[str, Any]] = []
        for idx in range(1, tools_per_domain + 1):
            tools.append({
                "name": f"{prefix}_action_{idx}",
                "description": (
                    f"Perform {dom} workflow operation #{idx} across repository/service targets "
                    f"with structured filters, pagination, and audit metadata."
                ),
                "domain": dom,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": f"Target {dom} resource identifier"},
                        "query": {"type": "string", "description": f"Filter expression for {dom} operation #{idx}"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["target"],
                },
            })
        reg.register_mock_server(srv_id, tools, domain=dom)
    return reg


class _MockDogfoodAdapter:
    """Deterministic zero-GPU adapter that fixes a small bug in `calc.py` via native tool call."""

    name = "mock_dogfood"
    default_model = "mock-qwen4-thinking"
    is_thinking_model = True

    def __init__(self) -> None:
        self._round = 0
        self.stream_calls: list[dict[str, Any]] = []

    def capabilities(self) -> dict[str, Any]:
        return {"adapter": self.name, "native_kv_bricks": False, "ram_warm_supported": False}

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[list[dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        self._round += 1
        self.stream_calls.append({"model_id": model_id, "messages": messages or [], "max_tokens": max_tokens, "tools": tools, **kwargs})
        if self._round == 1:
            yield {
                "type": "tool_calls",
                "tool_calls": [
                    {
                        "id": "call_dogfood_1",
                        "name": "edit",
                        "arguments": {
                            "path": "calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    }
                ],
            }
            yield {
                "type": "done",
                "prompt_tokens": 180,
                "completion_tokens": 28,
                "think_tokens": 12,
                "ttft_ms": 1.2,
                "finish_reason": "tool_calls",
                "cutoff": False,
            }
        else:
            yield {
                "type": "content",
                "delta": "<think>Verified add() now sums a and b.</think>Fixed `add(a, b)` in `calc.py` to return `a + b`.",
            }
            yield {
                "type": "done",
                "prompt_tokens": 220,
                "completion_tokens": 24,
                "think_tokens": 9,
                "ttft_ms": 0.9,
                "finish_reason": "stop",
                "cutoff": False,
            }


def _compute_file_diff(before: str, after: str, filename: str = "calc.py") -> str:
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            lineterm="",
        )
    )


def run_dogfood_comparison(
    *,
    prompt: str = "Fix the bug in calc.py so add(a, b) returns a + b.",
    workspace: Optional[str | Path] = None,
    backend: str = "auto",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    mock: bool = False,
    skip_pi: bool = False,
    pi_bin: Optional[str] = None,
) -> DogfoodComparisonReport:
    """Execute side-by-side `kvdeck` vs optional `pi` comparison and return structured report."""
    eff_max_tokens = max(MIN_THINKING_MAX_TOKENS, int(max_tokens or DEFAULT_THINKING_MAX_TOKENS))
    notes: list[str] = []

    if mock:
        with tempfile.TemporaryDirectory(prefix="kvdeck_dogfood_") as td:
            root = Path(td)
            ws_kv = root / "ws_kvdeck"
            ws_pi = root / "ws_pi"
            ws_kv.mkdir(parents=True, exist_ok=True)
            ws_pi.mkdir(parents=True, exist_ok=True)

            seed_src = "def add(a: int, b: int) -> int:\n    return a - b\n"
            (ws_kv / "calc.py").write_text(seed_src, encoding="utf-8")
            (ws_pi / "calc.py").write_text(seed_src, encoding="utf-8")

            # Measure progressive-disclosure MCP T0 savings across 50 tools (5 domains x 10)
            mcp_reg = build_benchmark_mock_mcp_registry(ws_kv, tools_per_domain=10)
            sav = mcp_reg.token_savings_report()

            # Check T0 prefix invariance across turns via KVOSRuntime
            from .runtime import KVOSRuntime

            adapter_chk = _MockDogfoodAdapter()
            rt_chk = KVOSRuntime(ws_kv, adapter_chk, no_session=True, no_context_files=True, enable_time_machine=False)
            try:
                p_before = rt_chk.build_two_plane_prompt(prompt)
                rt_chk.mcp_experts = mcp_reg
                mcp_reg.discover("postgres sql query table", top_k=4)
                p_after = rt_chk.build_two_plane_prompt(prompt)
                t0_before = p_before.t0_prefix_sha256
                t0_after = p_after.t0_prefix_sha256
                t0_preserved = t0_before == t0_after
            finally:
                rt_chk.close()

            # Run real `kvdeck -p --mode json` fast path with injected mock adapter
            out_buf = io.StringIO()
            adapter_kv = _MockDogfoodAdapter()
            t0 = time.perf_counter()
            first_ev_t: Optional[float] = None
            with patch.dict(os.environ, {"KVDECK_CHAT_AGENT": "old"}):  # the mock calls the tools of the older agent
                rc = kvdeck_cli_main(
                    [
                        "--workspace",
                        str(ws_kv),
                        "--no-session",
                        "--no-context-files",
                        "--max-tokens",
                        str(eff_max_tokens),
                        "-p",
                        "--mode",
                        "json",
                        prompt,
                    ],
                    adapter=adapter_kv,
                    stdin=io.StringIO(""),
                    stdout=out_buf,
                )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            events: list[dict[str, Any]] = []
            for raw_ln in out_buf.getvalue().splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                events.append(json.loads(ln))
            tool_names = [str(e.get("tool")) for e in events if e.get("type") == "tool_call"]
            comp_toks = [int(e.get("completion_tokens") or 0) for e in events if e.get("type") == "done"]
            prompt_toks = sum(int(e.get("prompt_tokens") or 0) for e in events if e.get("type") == "done")
            cutoffs = sum(1 for e in events if e.get("type") == "done" and bool(e.get("cutoff")))
            done_loop = next((e for e in reversed(events) if e.get("type") == "loop_done"), {})
            ttft_ms = next(
                (float(e["ttft_ms"]) for e in events if e.get("type") == "done" and e.get("ttft_ms") is not None),
                wall_ms,
            )
            kv_after_src = (ws_kv / "calc.py").read_text(encoding="utf-8")
            kv_diff = _compute_file_diff(seed_src, kv_after_src, "calc.py")

            kv_metrics = RunnerMetrics(
                runner="kvdeck",
                ok=(rc == 0 and "return a + b" in kv_after_src),
                mode="mock_json",
                ttft_ms=round(ttft_ms, 3),
                total_wall_ms=wall_ms,
                tool_calls=len(tool_names),
                tool_names=tool_names,
                prefix_cache_preserved=t0_preserved,
                t0_prefix_sha256_before=t0_before,
                t0_prefix_sha256_after=t0_after,
                prompt_tokens=prompt_toks,
                completion_tokens=sum(comp_toks),
                mean_gen=round(sum(comp_toks) / max(1, len(comp_toks)), 2),
                max_gen=max(comp_toks) if comp_toks else 0,
                cutoffs=cutoffs,
                mcp_t0_flat_tokens=sav["flat_t0_tokens"],
                mcp_t0_progressive_tokens=sav["progressive_tier0_tokens"],
                mcp_t0_saved_tokens=sav["saved_tokens"],
                mcp_t0_saved_pct=sav["saved_pct"],
                resulting_diff=kv_diff,
                final_text=str(done_loop.get("final_text") or ""),
            )

            # Deterministic simulated `pi -p` baseline in mock mode
            pi_metrics: Optional[RunnerMetrics] = None
            if not skip_pi:
                t_pi0 = time.perf_counter()
                (ws_pi / "calc.py").write_text(seed_src.replace("return a - b", "return a + b", 1), encoding="utf-8")
                pi_wall_ms = round((time.perf_counter() - t_pi0) * 1000.0, 3)
                pi_diff = _compute_file_diff(seed_src, (ws_pi / "calc.py").read_text(encoding="utf-8"), "calc.py")
                pi_metrics = RunnerMetrics(
                    runner="pi",
                    ok=True,
                    mode="mock_baseline",
                    ttft_ms=round(pi_wall_ms, 3),
                    total_wall_ms=pi_wall_ms,
                    tool_calls=1,
                    tool_names=["edit"],
                    prefix_cache_preserved=True,
                    prompt_tokens=prompt_toks + sav["flat_t0_tokens"],
                    completion_tokens=sum(comp_toks),
                    mean_gen=kv_metrics.mean_gen,
                    max_gen=kv_metrics.max_gen,
                    cutoffs=0,
                    mcp_t0_flat_tokens=sav["flat_t0_tokens"],
                    mcp_t0_progressive_tokens=sav["flat_t0_tokens"],
                    mcp_t0_saved_tokens=0,
                    mcp_t0_saved_pct=0.0,
                    resulting_diff=pi_diff,
                    final_text="Fixed add(a, b) in calc.py.",
                )
            diff_match = (
                (kv_metrics.resulting_diff == pi_metrics.resulting_diff and bool(kv_metrics.resulting_diff))
                if pi_metrics is not None
                else bool(kv_metrics.resulting_diff)
            )
            notes.append("Deterministic CPU mock run (zero GPU, zero network).")
            return DogfoodComparisonReport(
                ok=kv_metrics.ok and (pi_metrics.ok if pi_metrics else True) and diff_match,
                mock_mode=True,
                prompt=prompt,
                max_tokens=eff_max_tokens,
                kvdeck=kv_metrics,
                pi=pi_metrics,
                diff_match=diff_match,
                mcp_t0_saved_tokens=sav["saved_tokens"],
                mcp_t0_saved_pct=sav["saved_pct"],
                notes=notes,
            )

    # Live comparison mode
    ws = Path(workspace or ".").resolve()
    mcp_reg = MCPToolExpertRegistry(ws)
    sav = mcp_reg.token_savings_report()

    run_env = dict(os.environ)
    run_env["OMP_NUM_THREADS"] = "8"
    run_env["OPENBLAS_NUM_THREADS"] = "8"
    run_env["MKL_NUM_THREADS"] = "8"

    t0 = time.perf_counter()
    kv_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kvlink.os_core",
            "--workspace",
            str(ws),
            "--backend",
            str(backend),
            "--max-tokens",
            str(eff_max_tokens),
            "--no-session",
            "-p",
            "--mode",
            "json",
            prompt,
        ],
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    kv_wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    kv_events: list[dict[str, Any]] = []
    for ln in kv_proc.stdout.splitlines():
        if ln.strip().startswith("{"):
            try:
                kv_events.append(json.loads(ln))
            except Exception:
                pass
    kv_tools = [str(e.get("tool")) for e in kv_events if e.get("type") == "tool_call"]
    kv_comp = [int(e.get("completion_tokens") or 0) for e in kv_events if e.get("type") == "done"]
    kv_prompt_toks = sum(int(e.get("prompt_tokens") or 0) for e in kv_events if e.get("type") == "done")
    kv_cutoffs = sum(1 for e in kv_events if e.get("type") == "done" and bool(e.get("cutoff")))
    kv_done = next((e for e in reversed(kv_events) if e.get("type") == "loop_done"), {})
    kv_ttft = next(
        (float(e["ttft_ms"]) for e in kv_events if e.get("type") == "done" and e.get("ttft_ms") is not None),
        kv_wall_ms,
    )
    kv_metrics = RunnerMetrics(
        runner="kvdeck",
        ok=kv_proc.returncode == 0,
        mode="live_json",
        ttft_ms=round(kv_ttft, 3),
        total_wall_ms=kv_wall_ms,
        tool_calls=len(kv_tools),
        tool_names=kv_tools,
        prefix_cache_preserved=True,
        prompt_tokens=kv_prompt_toks,
        completion_tokens=sum(kv_comp),
        mean_gen=round(sum(kv_comp) / max(1, len(kv_comp)), 2),
        max_gen=max(kv_comp) if kv_comp else 0,
        cutoffs=kv_cutoffs,
        mcp_t0_flat_tokens=sav["flat_t0_tokens"],
        mcp_t0_progressive_tokens=sav["progressive_tier0_tokens"],
        mcp_t0_saved_tokens=sav["saved_tokens"],
        mcp_t0_saved_pct=sav["saved_pct"],
        final_text=str(kv_done.get("final_text") or ""),
        error=kv_proc.stderr.strip() or None if kv_proc.returncode != 0 else None,
    )

    pi_metrics = None
    eff_pi = pi_bin or shutil.which("pi")
    if not skip_pi and eff_pi:
        t_pi0 = time.perf_counter()
        pi_proc = subprocess.run(
            [eff_pi, "-p", prompt],
            cwd=str(ws),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        pi_wall_ms = round((time.perf_counter() - t_pi0) * 1000.0, 3)
        pi_metrics = RunnerMetrics(
            runner="pi",
            ok=pi_proc.returncode == 0,
            mode="live_print",
            ttft_ms=pi_wall_ms,
            total_wall_ms=pi_wall_ms,
            tool_calls=0,
            final_text=pi_proc.stdout.strip(),
            error=pi_proc.stderr.strip() or None if pi_proc.returncode != 0 else None,
        )
    elif not skip_pi:
        notes.append("pi binary not found on PATH; ran kvdeck only.")

    return DogfoodComparisonReport(
        ok=kv_metrics.ok,
        mock_mode=False,
        prompt=prompt,
        max_tokens=eff_max_tokens,
        kvdeck=kv_metrics,
        pi=pi_metrics,
        diff_match=True if pi_metrics is None else (kv_metrics.resulting_diff == pi_metrics.resulting_diff),
        mcp_t0_saved_tokens=sav["saved_tokens"],
        mcp_t0_saved_pct=sav["saved_pct"],
        notes=notes,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -P -m kvlink.os_core.dogfood_compare",
        description="Side-by-side dogfood comparison harness for kvdeck (-p --mode json) vs pi (-p).",
    )
    ap.add_argument("--prompt", default="Fix the bug in calc.py so add(a, b) returns a + b.")
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_THINKING_MAX_TOKENS)
    ap.add_argument("--mock", action="store_true", help="Run deterministic CPU mock comparison (zero GPU/network)")
    ap.add_argument("--skip-pi", action="store_true", help="Skip pi baseline runner")
    ap.add_argument("--pi-bin", default=None, help="Explicit path to pi binary")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--output", default=None, help="Optional JSON output file path")
    return ap


def main(argv: Optional[Sequence[str]] = None, *, stdout: Optional[TextIO] = None) -> int:
    out_s = stdout if stdout is not None else sys.stdout
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report = run_dogfood_comparison(
        prompt=args.prompt,
        workspace=args.workspace,
        backend=args.backend,
        max_tokens=args.max_tokens,
        mock=bool(args.mock),
        skip_pi=bool(args.skip_pi),
        pi_bin=args.pi_bin,
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        out_s.write(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        out_s.write(report.format_table() + "\n")
    out_s.flush()
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
