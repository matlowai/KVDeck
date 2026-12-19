"""Opt-in contained MCP Code-Mode runner (``mcp_batch_py``).

Security Boundary Notice:
    This module is a **tool-policy and resource-containment runner** designed to
    keep large intermediate MCP results (e.g., 50k-token search or database
    dumps) out of the LLM context while forcing every nested ``mcp.call(...)``
    through the host ``ExtensionManager`` ``on_before_tool`` veto gate and a
    ``3x`` identical-call ``doom_loop`` detector. For untrusted or adversarial
    code execution, defer to an OS/container boundary such as Docker or
    OpenSandbox.

Containment layers:
    1. **Mandatory Static AST Allowlist Validation** before process spawn:
       rejects any attribute starting with ``_``, blocks ``.format`` /
       ``.format_map`` (preventing format-string attribute traversal), blocks
       unsafe builtins (``eval``, ``exec``, ``open``, ``compile``,
       ``__import__``, ``getattr``, ``setattr``, ``delattr``, ``globals``,
       ``locals``, ``vars``, ``type``, ``breakpoint``, ``input``, etc.), and
       restricts imports strictly to ``SAFE_STDLIB_MODULES``.
    2. **Isolated Subprocess** (``python -I``) with Linux ``RLIMIT_CPU``,
       ``RLIMIT_NOFILE``, and ``RLIMIT_FSIZE`` (avoiding brittle tight
       ``RLIMIT_AS`` that breaks normal Python startup) plus wall-clock timeout.
    3. **Dedicated JSON-RPC File Descriptors** (``os.pipe`` via ``pass_fds``):
       ``sys.stdout`` inside user code is redirected into a separate capture
       buffer so ``print()`` NEVER corrupts the JSON-RPC control stream.
    4. **Zero Permission Bypass**: every nested ``mcp.call(server, tool, args)``
       executes on the host through ``on_before_tool`` veto gating and ``3x``
       ``doom_loop`` detection before invoking the MCP registry/callback.

License: Apache-2.0 (100% clean-room stdlib Python, zero heavy ML imports).
"""

from __future__ import annotations

import ast
import json
import os
import select
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from kvlink.os_core.mcp_experts import clip_head_tail

SAFE_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "json",
        "math",
        "re",
        "collections",
        "statistics",
        "itertools",
        "functools",
    }
)

BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "breakpoint",
        "input",
        "memoryview",
        "help",
        "id",
        "classmethod",
        "staticmethod",
        "property",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__file__",
        "__name__",
        "__package__",
    }
)

BLOCKED_ATTRIBUTES: frozenset[str] = frozenset({"format", "format_map"})

_WORKER_BOOTSTRAP = '\nimport io\nimport json\nimport os\nimport sys\n\ntry:\n    import resource\nexcept ImportError:\n    resource = None\n\nSAFE_MODS = frozenset({"json", "math", "re", "collections", "statistics", "itertools", "functools"})\n\ndef _apply_rlimits():\n    if resource is None:\n        return\n    cpu_lim = int(os.environ.get("KVDECK_RLIMIT_CPU", "5"))\n    nofile_lim = int(os.environ.get("KVDECK_RLIMIT_NOFILE", "64"))\n    fsize_lim = int(os.environ.get("KVDECK_RLIMIT_FSIZE", str(1024 * 1024)))\n    for name, val in (\n        ("RLIMIT_CPU", cpu_lim),\n        ("RLIMIT_NOFILE", nofile_lim),\n        ("RLIMIT_FSIZE", fsize_lim),\n    ):\n        rconst = getattr(resource, name, None)\n        if rconst is None:\n            continue\n        try:\n            soft, hard = resource.getrlimit(rconst)\n            target = val if hard < 0 else min(val, hard)\n            resource.setrlimit(rconst, (target, hard))\n        except (ValueError, OSError):\n            pass\n\ndef _main():\n    req_fd = int(os.environ["KVDECK_RPC_WRITE_FD"])\n    resp_fd = int(os.environ["KVDECK_RPC_READ_FD"])\n    rpc_out = os.fdopen(req_fd, "w", encoding="utf-8", buffering=1)\n    rpc_in = os.fdopen(resp_fd, "r", encoding="utf-8", buffering=1)\n\n    _apply_rlimits()\n\n    init_line = rpc_in.readline()\n    if not init_line:\n        return\n    init_msg = json.loads(init_line)\n    code = init_msg["code"]\n    context_data = init_msg.get("context", {})\n\n    buf = io.StringIO()\n    sys.stdout = buf\n\n    def _safe_print(*args, sep=" ", end="\\n", flush=False):\n        buf.write(sep.join(str(a) for a in args) + end)\n\n    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n        if level != 0:\n            raise ImportError("Relative imports are blocked")\n        root = name.split(".")[0]\n        if root not in SAFE_MODS:\n            raise ImportError(f"Import of {name!r} is blocked by sandbox policy")\n        return __import__(name, globals, locals, fromlist, 0)\n\n    class _MCPProxy:\n        def call(self, server, tool, arguments=None):\n            frame = {\n                "op": "mcp_call",\n                "server": str(server),\n                "tool": str(tool),\n                "arguments": dict(arguments or {}),\n            }\n            rpc_out.write(json.dumps(frame, sort_keys=True) + "\\n")\n            rpc_out.flush()\n            reply_line = rpc_in.readline()\n            if not reply_line:\n                raise RuntimeError("Host RPC channel closed unexpectedly")\n            reply = json.loads(reply_line)\n            if not reply.get("ok"):\n                raise RuntimeError(reply.get("error") or "MCP call blocked or failed")\n            return reply.get("result")\n\n    safe_builtins = {\n        "__import__": _safe_import,\n        "abs": abs,\n        "all": all,\n        "any": any,\n        "bool": bool,\n        "dict": dict,\n        "enumerate": enumerate,\n        "filter": filter,\n        "float": float,\n        "frozenset": frozenset,\n        "int": int,\n        "isinstance": isinstance,\n        "len": len,\n        "list": list,\n        "map": map,\n        "max": max,\n        "min": min,\n        "print": _safe_print,\n        "range": range,\n        "reversed": reversed,\n        "round": round,\n        "set": set,\n        "sorted": sorted,\n        "str": str,\n        "sum": sum,\n        "tuple": tuple,\n        "zip": zip,\n        "Exception": Exception,\n        "ValueError": ValueError,\n        "KeyError": KeyError,\n        "TypeError": TypeError,\n        "IndexError": IndexError,\n        "RuntimeError": RuntimeError,\n        "ZeroDivisionError": ZeroDivisionError,\n    }\n\n    ns = {\n        "__builtins__": safe_builtins,\n        "mcp": _MCPProxy(),\n        "context": context_data,\n        "result": None,\n    }\n\n    try:\n        compiled = compile(code, "<mcp_batch_py>", "exec")\n        exec(compiled, ns, ns)\n        final_val = ns.get("result")\n        try:\n            json.dumps(final_val)\n        except TypeError:\n            final_val = str(final_val)\n        done = {\n            "op": "done",\n            "ok": True,\n            "result": final_val,\n            "stdout": buf.getvalue(),\n        }\n    except Exception as exc:\n        done = {\n            "op": "done",\n            "ok": False,\n            "error": f"{type(exc).__name__}: {exc}",\n            "stdout": buf.getvalue(),\n        }\n\n    rpc_out.write(json.dumps(done, sort_keys=True) + "\\n")\n    rpc_out.flush()\n\n_main()\n'


class SandboxASTViolation(ValueError):
    """Raised when a snippet violates static AST allowlist policy."""


@dataclass(frozen=True)
class CodeModeResult:
    """Structured result returned by ``MCPCodeModeSandbox.run(...)``."""

    ok: bool
    output_text: str
    result: Any = None
    captured_stdout: str = ""
    mcp_calls_made: int = 0
    vetoed_calls: int = 0
    doom_loop_triggered: bool = False
    elapsed_ms: float = 0.0
    error: Optional[str] = None
    call_trace: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output_text": self.output_text,
            "result": self.result,
            "captured_stdout": self.captured_stdout,
            "mcp_calls_made": self.mcp_calls_made,
            "vetoed_calls": self.vetoed_calls,
            "doom_loop_triggered": self.doom_loop_triggered,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "error": self.error,
            "call_trace": list(self.call_trace),
        }


def validate_sandbox_ast(code: str) -> list[str]:
    """Validate Python code against the strict static AST allowlist."""
    violations: list[str] = []
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in SAFE_STDLIB_MODULES:
                    violations.append(f"Disallowed import: {alias.name!r}")
                if alias.asname and alias.asname.startswith("_"):
                    violations.append(f"Disallowed private alias: {alias.asname!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Relative imports are disallowed")
            mod = (node.module or "").split(".")[0]
            if mod not in SAFE_STDLIB_MODULES:
                violations.append(f"Disallowed from-import module: {node.module!r}")
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    violations.append(f"Disallowed imported symbol: {alias.name!r}")
                if alias.asname and alias.asname.startswith("_"):
                    violations.append(f"Disallowed private alias: {alias.asname!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                violations.append(f"Disallowed private/dunder attribute access: '.{node.attr}'")
            elif node.attr in BLOCKED_ATTRIBUTES:
                violations.append(f"Disallowed attribute access: '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_CALL_NAMES or node.id.startswith("__"):
                violations.append(f"Disallowed identifier: {node.id!r}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            violations.append(f"Disallowed scope statement: {type(node).__name__}")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
            violations.append(f"Async syntax disallowed in deterministic sandbox: {type(node).__name__}")

    return violations


class MCPCodeModeSandbox:
    """Opt-in contained ``mcp_batch_py`` execution engine with host-enforced gates."""

    def __init__(
        self,
        *,
        mcp_registry: Optional[Any] = None,
        call_handler: Optional[Callable[[str, str, dict[str, Any]], Any]] = None,
        extension_manager: Optional[Any] = None,
        gate_fn: Optional[Callable[[dict[str, Any]], Any]] = None,
        doom_loop_threshold: int = 3,
        max_calls: int = 24,
        timeout_s: float = 10.0,
        cpu_limit_s: int = 5,
        nofile_limit: int = 64,
        fsize_limit_bytes: int = 1024 * 1024,
        max_output_chars: int = 4800,
    ) -> None:
        self.mcp_registry = mcp_registry
        self.call_handler = call_handler
        self.extension_manager = extension_manager
        self.gate_fn = gate_fn
        self.doom_loop_threshold = max(2, int(doom_loop_threshold))
        self.max_calls = max(1, int(max_calls))
        self.timeout_s = float(timeout_s)
        self.cpu_limit_s = max(1, int(cpu_limit_s))
        self.nofile_limit = max(32, int(nofile_limit))
        self.fsize_limit_bytes = max(65536, int(fsize_limit_bytes))
        self.max_output_chars = max(256, int(max_output_chars))

    def _check_host_gate(self, server: str, tool: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        payload = {
            "tool": "mcp_call",
            "server": server,
            "mcp_server": server,
            "mcp_tool": tool,
            "qualified_name": f"mcp.{server}.{tool}" if server else tool,
            "arguments": dict(arguments),
            "source": "mcp_batch_py",
        }
        if self.extension_manager is not None:
            decision = self.extension_manager.emit_gate("on_before_tool", payload, fail_closed=True)
            if not getattr(decision, "allowed", True):
                reasons = getattr(decision, "reasons", []) or ["blocked by on_before_tool"]
                return False, f"Vetoed by on_before_tool: {'; '.join(str(r) for r in reasons)}"
        if self.gate_fn is not None:
            res = self.gate_fn(payload)
            if res is False:
                return False, "Vetoed by gate_fn"
            if hasattr(res, "allowed") and not res.allowed:
                reasons = getattr(res, "reasons", []) or ["blocked by gate_fn"]
                return False, f"Vetoed by gate_fn: {'; '.join(str(r) for r in reasons)}"
            if isinstance(res, Mapping) and res.get("allowed") is False:
                return False, str(res.get("reason") or "Vetoed by gate_fn")
        return True, ""

    def _dispatch_mcp_call(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any],
        *,
        sig_counts: dict[str, int],
        call_trace: list[dict[str, Any]],
    ) -> tuple[bool, Any, Optional[str], bool, bool]:
        sig = json.dumps(
            {"server": server, "tool": tool, "arguments": arguments},
            sort_keys=True,
            separators=(",", ":"),
        )
        sig_counts[sig] = sig_counts.get(sig, 0) + 1
        if sig_counts[sig] >= self.doom_loop_threshold:
            err = (
                f"doom_loop blocked: identical call {server}.{tool} repeated "
                f"{sig_counts[sig]}x (threshold={self.doom_loop_threshold})"
            )
            call_trace.append({"server": server, "tool": tool, "ok": False, "doom_loop": True})
            return False, None, err, False, True

        allowed, veto_reason = self._check_host_gate(server, tool, arguments)
        if not allowed:
            call_trace.append({"server": server, "tool": tool, "ok": False, "vetoed": True})
            return False, None, veto_reason, True, False

        try:
            if self.mcp_registry is not None:
                resp = self.mcp_registry.call_tool(
                    server,
                    tool,
                    arguments,
                    gate_fn=None,
                    max_output_chars=self.max_output_chars * 4,
                )
                if isinstance(resp, Mapping) and resp.get("ok") is False:
                    err_msg = str(resp.get("error") or "registry call failed")
                    dl = "doom" in err_msg.lower()
                    call_trace.append({"server": server, "tool": tool, "ok": False, "doom_loop": dl})
                    return False, None, err_msg, False, dl
                call_trace.append({"server": server, "tool": tool, "ok": True})
                return True, resp, None, False, False
            if self.call_handler is not None:
                resp = self.call_handler(server, tool, arguments)
                call_trace.append({"server": server, "tool": tool, "ok": True})
                return True, resp, None, False, False
            return False, None, "No mcp_registry or call_handler configured", False, False
        except Exception as exc:
            call_trace.append({"server": server, "tool": tool, "ok": False, "error": str(exc)})
            return False, None, f"{type(exc).__name__}: {exc}", False, False

    def run(
        self,
        code: str,
        *,
        context: Optional[Mapping[str, Any]] = None,
        timeout_s: Optional[float] = None,
        max_output_chars: Optional[int] = None,
    ) -> CodeModeResult:
        """Validate ``code`` via static AST allowlist and run inside isolated subprocess."""
        t0 = time.perf_counter()
        violations = validate_sandbox_ast(code)
        if violations:
            return CodeModeResult(
                ok=False,
                output_text="",
                error="AST policy rejected snippet: " + "; ".join(violations),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        effective_max_chars = self.max_output_chars if max_output_chars is None else int(max_output_chars)

        h2c_r, h2c_w = os.pipe()
        c2h_r, c2h_w = os.pipe()

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "KVDECK_RPC_READ_FD": str(h2c_r),
            "KVDECK_RPC_WRITE_FD": str(c2h_w),
            "KVDECK_RLIMIT_CPU": str(self.cpu_limit_s),
            "KVDECK_RLIMIT_NOFILE": str(self.nofile_limit),
            "KVDECK_RLIMIT_FSIZE": str(self.fsize_limit_bytes),
        }

        proc: Optional[subprocess.Popen[bytes]] = None
        host_w = None
        host_r = None
        sig_counts: dict[str, int] = {}
        call_trace: list[dict[str, Any]] = []
        mcp_calls_made = 0
        vetoed_calls = 0
        doom_loop_triggered = False

        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _WORKER_BOOTSTRAP],
                pass_fds=(h2c_r, c2h_w),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            os.close(h2c_r)
            os.close(c2h_w)
            h2c_r = c2h_w = -1

            host_w = os.fdopen(h2c_w, "w", encoding="utf-8", buffering=1)
            host_r = os.fdopen(c2h_r, "r", encoding="utf-8", buffering=1)
            h2c_w = c2h_r = -1

            init_payload = {"code": code, "context": dict(context or {})}
            host_w.write(json.dumps(init_payload, sort_keys=True) + "\n")
            host_w.flush()

            deadline = time.monotonic() + effective_timeout
            final_msg: Optional[dict[str, Any]] = None

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    proc.kill()
                    proc.wait(timeout=2.0)
                    return CodeModeResult(
                        ok=False,
                        output_text="",
                        mcp_calls_made=mcp_calls_made,
                        vetoed_calls=vetoed_calls,
                        doom_loop_triggered=doom_loop_triggered,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        error=f"Sandbox wall-clock timeout exceeded ({effective_timeout:.2f}s)",
                        call_trace=tuple(call_trace),
                    )

                ready, _, _ = select.select([host_r], [], [], min(0.1, remaining))
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue

                line = host_r.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError as exc:
                    final_msg = {
                        "op": "done",
                        "ok": False,
                        "error": f"Malformed worker RPC frame: {exc}",
                        "stdout": "",
                    }
                    break
                op = msg.get("op")

                if op == "done":
                    final_msg = msg
                    break

                if op == "mcp_call":
                    if mcp_calls_made >= self.max_calls:
                        reply = {"ok": False, "error": f"Exceeded max nested MCP calls ({self.max_calls})"}
                    else:
                        mcp_calls_made += 1
                        ok, res, err, vetoed, dl = self._dispatch_mcp_call(
                            str(msg.get("server", "")),
                            str(msg.get("tool", "")),
                            dict(msg.get("arguments") or {}),
                            sig_counts=sig_counts,
                            call_trace=call_trace,
                        )
                        if vetoed:
                            vetoed_calls += 1
                        if dl:
                            doom_loop_triggered = True
                        reply = {"ok": ok, "result": res, "error": err}
                    host_w.write(json.dumps(reply, sort_keys=True) + "\n")
                    host_w.flush()

            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

            stderr_text = ""
            if proc.stderr is not None:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()

            if final_msg is None:
                err_detail = stderr_text or f"Sandbox worker exited with code {proc.returncode}"
                return CodeModeResult(
                    ok=False,
                    output_text="",
                    mcp_calls_made=mcp_calls_made,
                    vetoed_calls=vetoed_calls,
                    doom_loop_triggered=doom_loop_triggered,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    error=err_detail,
                    call_trace=tuple(call_trace),
                )

            raw_result = final_msg.get("result")
            captured_stdout = str(final_msg.get("stdout", ""))
            ok_flag = bool(final_msg.get("ok"))
            err_msg = final_msg.get("error")
            serialized = json.dumps(raw_result, sort_keys=True, ensure_ascii=False)
            clipped = clip_head_tail(
                serialized,
                max_chars=effective_max_chars,
                head=effective_max_chars // 2,
                tail=effective_max_chars - (effective_max_chars // 2),
            )
            return CodeModeResult(
                ok=ok_flag,
                output_text=clipped,
                result=raw_result,
                captured_stdout=clip_head_tail(
                    captured_stdout,
                    max_chars=min(2048, effective_max_chars),
                    head=1000,
                    tail=1000,
                ),
                mcp_calls_made=mcp_calls_made,
                vetoed_calls=vetoed_calls,
                doom_loop_triggered=doom_loop_triggered,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(err_msg) if err_msg else None,
                call_trace=tuple(call_trace),
            )
        finally:
            for fobj in (host_w, host_r):
                if fobj is not None:
                    try:
                        fobj.close()
                    except OSError:
                        pass
            for fd in (h2c_r, h2c_w, c2h_r, c2h_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            if proc is not None and proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass


__all__ = [
    "SAFE_STDLIB_MODULES",
    "BLOCKED_CALL_NAMES",
    "BLOCKED_ATTRIBUTES",
    "SandboxASTViolation",
    "CodeModeResult",
    "validate_sandbox_ast",
    "MCPCodeModeSandbox",
]
