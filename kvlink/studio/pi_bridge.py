"""Real `pi` Coding Agent RPC Bridge for Side-by-Side Classic Linear KV Chain Comparisons.

Spawns an isolated `pi --mode rpc` subprocess pointed at Project Dir B and wired to
the exact same local LLM endpoint (e.g., Helios Qwen4-35B-A3B `:8010/v1` or `llama.cpp`)
via an ephemeral `PI_CODING_AGENT_DIR/models.json` — never touching the user's `~/.pi/agent/`.

Enforces:
- Hard `>= 65,536` (`64k`) output token floor (`maxTokens >= 65536`, `contextWindow >= 196608`).
- Strict LF-only (`\\n`) JSONL framing per `pi/docs/rpc.md`.
- Thread-capped environment (`OMP_NUM_THREADS=8`, `PYTEST_XDIST_AUTO_NUM_WORKERS=8`, `PI_OFFLINE=1`).
- Clean process-group teardown (`start_new_session=True` + `os.killpg`).
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS


def installed_pi(path: str) -> dict[str, Any]:
    """Resolve a trusted npm pi entry point without running a browser-supplied command."""
    home = Path.home()
    roots = [home / ".local/lib/node_modules", home / ".nvm/versions/node",
             home / ".npm-global/lib/node_modules", Path("/usr/lib/node_modules"),
             Path("/usr/local/lib/node_modules"), Path("/opt/homebrew/lib/node_modules")]
    roots.extend(Path(r) for r in os.getenv("KVLINK_PI_ROOTS", "").split(os.pathsep)
                 if r and Path(r).is_absolute())
    try:
        binary = Path(path).expanduser()
        if not binary.is_absolute():
            raise ValueError("Enter an absolute path to pi on the Studio host.")
        binary = binary.resolve(strict=True)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError("Select an executable pi file, not a directory.")
        own = shutil.which("pi")  # what `pi` starts in the person's terminal; `detect_pi_binary` starts it too
        if not (own and Path(own).resolve() == binary) and not any(binary.is_relative_to(r.resolve()) for r in roots):
            raise ValueError("This is not the pi that your terminal starts, and it is in no usual folder for npm programs. If it is yours, set KVLINK_PI_ROOTS to its folder before you start Studio.")
        for base in list(binary.parents)[:3]:
            manifest = base / "package.json"
            if not manifest.is_file():
                continue
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or meta.get("name") not in (
                "@earendil-works/pi-coding-agent", "@mariozechner/pi-coding-agent"
            ):
                continue
            bins = meta.get("bin")
            if isinstance(bins, dict) and isinstance(bins.get("pi"), str) and (
                base / bins["pi"]
            ).resolve() == binary and meta.get("version"):
                return {"available": True, "path": str(binary), "version": str(meta["version"])}
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        raise ValueError("Cannot read this pi installation. Check the host path and permissions.") from exc
    raise ValueError("Choose the pi executable from an installed pi-coding-agent npm package.")


def detect_pi_binary() -> dict[str, Any]:
    """Locate an installed `pi` CLI binary without hardcoding host user paths."""
    candidates: list[str] = []
    env_bin = str(os.environ.get("PI_BINARY") or "").strip()
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("pi")
    if which_bin:
        candidates.append(which_bin)
    local_bin = Path.home() / ".local" / "bin" / "pi"
    if local_bin.exists():
        candidates.append(str(local_bin))

    found: Optional[str] = None
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(str(p), os.X_OK):
            found = str(p)
            break

    if not found:
        return {"available": False, "path": None, "version": None}

    version: Optional[str] = None
    try:
        out = subprocess.check_output(
            [found, "--version"],
            stderr=subprocess.STDOUT,
            timeout=5,
            text=True,
            env={**os.environ, "PI_OFFLINE": "1", "PI_TELEMETRY": "0"},
        )
        version = out.strip().splitlines()[-1].strip() if out.strip() else None
    except Exception:
        version = None
    return {"available": True, "path": found, "version": version}


def _normalize_openai_base_url(base_url: str) -> str:
    raw = str(base_url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("OpenAI-compatible base_url is required to drive pi CLI.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid base_url for pi provider: {raw!r}")
    if not raw.endswith("/v1"):
        raw = f"{raw}/v1"
    return raw


def write_ephemeral_pi_config(
    agent_dir: Path,
    *,
    base_url: str,
    model_id: str,
    api_key: str = "kvlink-local",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    context_window: int = 196608,
    provider_name: str = "kvlink-local",
) -> Path:
    """Write an isolated `models.json` inside `agent_dir` (never modifies `~/.pi/agent/`)."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    eff_max = max(MIN_THINKING_MAX_TOKENS, int(max_tokens))
    eff_ctx = max(eff_max + 32768, int(context_window))
    norm_url = _normalize_openai_base_url(base_url)
    eff_model = str(model_id or "default").strip() or "default"

    compat: dict[str, Any] = {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "supportsStore": False,
        "maxTokensField": "max_tokens",
    }
    low = eff_model.lower()
    if "qwen" in low or "warmind" in low:
        compat["thinkingFormat"] = "qwen"

    cfg = {
        "providers": {
            provider_name: {
                "baseUrl": norm_url,
                "api": "openai-completions",
                "apiKey": str(api_key or "kvlink-local"),
                "compat": compat,
                "models": [
                    {
                        "id": eff_model,
                        "name": f"{eff_model} (Classic Linear KV Chain)",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": eff_ctx,
                        "maxTokens": eff_max,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        }
    }
    models_path = agent_dir / "models.json"
    tmp_path = agent_dir / f"models.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    tmp_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp_path, models_path)
    return models_path


def _summarize_pi_tool_result(result: Any) -> str:
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(str(block["text"]))
            joined = "\n".join(parts).strip()
            if joined:
                return joined[:220]
        return json.dumps(result, ensure_ascii=False)[:220]
    return str(result or "")[:220]


class PiRpcSession:
    """Persistent `pi --mode rpc` subprocess session bound to a workspace directory."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        state_dir: Path,
        base_url: str,
        model_id: str,
        api_key: str = "kvlink-local",
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        context_window: int = 196608,
        pi_binary: Optional[str] = None,
        tools: str = "read,bash,edit,write,grep,find,ls",
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.base_url = str(base_url)
        self.model_id = str(model_id or "default")
        self.api_key = str(api_key or "kvlink-local")
        self.max_tokens = max(MIN_THINKING_MAX_TOKENS, int(max_tokens))
        self.context_window = max(self.max_tokens + 32768, int(context_window))
        self.tools = str(tools)

        info = installed_pi(pi_binary) if pi_binary else detect_pi_binary()
        self.pi_binary = info.get("path")
        self.pi_version = info.get("version")
        if not self.pi_binary:
            raise RuntimeError("pi CLI binary not found on PATH or ~/.local/bin/pi.")

        self._agent_dir = self.state_dir / "pi_agent_dir"
        self._sessions_dir = self.state_dir / "pi_sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        write_ephemeral_pi_config(
            self._agent_dir,
            base_url=self.base_url,
            model_id=self.model_id,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            context_window=self.context_window,
        )

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._ev_queue: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        self._stderr_tail: list[str] = []
        self._lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._turn_counter = 0

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        with self._lock:
            if self.is_running():
                return
            cmd = [
                str(self.pi_binary),
                "--mode", "rpc",
                "--offline",
                "--no-extensions",
                "--no-skills",
                "--no-prompt-templates",
                "--no-themes",
                "--provider", "kvlink-local",
                "--model", self.model_id,
                "--tools", self.tools,
                "--session-dir", str(self._sessions_dir),
            ]
            env = dict(os.environ)
            env.update({
                "PI_CODING_AGENT_DIR": str(self._agent_dir),
                "PI_OFFLINE": "1",
                "PI_TELEMETRY": "0",
                "OMP_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "PYTEST_XDIST_AUTO_NUM_WORKERS": "8",
            })
            self._ev_queue = queue.Queue()
            self._stderr_tail = []
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.workspace_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=env,
                start_new_session=True,
            )
            self._reader_thread = threading.Thread(
                target=self._read_stdout_loop,
                args=(self._proc,),
                daemon=True,
                name="pi-rpc-stdout",
            )
            self._stderr_thread = threading.Thread(
                target=self._read_stderr_loop,
                args=(self._proc,),
                daemon=True,
                name="pi-rpc-stderr",
            )
            self._reader_thread.start()
            self._stderr_thread.start()

    def _read_stdout_loop(self, proc: subprocess.Popen[bytes]) -> None:
        buf = b""
        stdout = proc.stdout
        if stdout is None:
            self._ev_queue.put(None)
            return
        try:
            fd = stdout.fileno()
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf += chunk
                # Strict LF-only framing per pi/docs/rpc.md
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    if raw_line.endswith(b"\r"):
                        raw_line = raw_line[:-1]
                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        obj = json.loads(text)
                        if isinstance(obj, dict):
                            self._ev_queue.put(obj)
                    except json.JSONDecodeError:
                        self._stderr_tail.append(f"[stdout non-json] {text[:180]}")
                        self._stderr_tail = self._stderr_tail[-20:]
        finally:
            self._ev_queue.put(None)

    def _read_stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        for raw_line in stderr:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                self._stderr_tail.append(line[:240])
                self._stderr_tail = self._stderr_tail[-20:]

    def _send_cmd(self, payload: dict[str, Any]) -> None:
        if not self.is_running() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("pi RPC process is not running.")
        wire = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(wire)
        self._proc.stdin.flush()

    def steer(self, message: str) -> dict[str, Any]:
        text = str(message or "").strip()
        if not text:
            raise ValueError("Steering message cannot be empty.")
        if not self.is_running():
            return {"ok": False, "error": "pi RPC process is not active."}
        req_id = f"steer_{uuid.uuid4().hex[:8]}"
        self._send_cmd({"id": req_id, "type": "steer", "message": text})
        return {"ok": True, "id": req_id, "mode": "pi_rpc_steer"}

    def abort(self) -> dict[str, Any]:
        if not self.is_running():
            return {"ok": True, "aborted": False}
        self._send_cmd({"id": f"abort_{uuid.uuid4().hex[:8]}", "type": "abort"})
        return {"ok": True, "aborted": True}

    def new_session(self) -> dict[str, Any]:
        if not self.is_running():
            return {"ok": True, "reset": True}
        self._send_cmd({"id": f"new_{uuid.uuid4().hex[:8]}", "type": "new_session"})
        return {"ok": True, "reset": True}

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def run_turn(
        self,
        prompt: str,
        *,
        timeout_s: float = 900.0,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Send a prompt to the live `pi` RPC session and yield normalized coding-agent events. Only a comparison does, and names the time of both sides."""
        self.start()
        self._turn_counter += 1
        req_id = f"prompt_{self._turn_counter}_{uuid.uuid4().hex[:6]}"
        t_wall0 = time.perf_counter()
        turn_start_t = t_wall0
        first_token_t: Optional[float] = None

        rounds = 0
        ttft_list_ms: list[float] = []
        round_gen_tokens: list[int] = []
        total_think_tokens = 0
        total_prompt_tokens = 0
        total_cache_read_tokens = 0
        cache_reads: list[Optional[int]] = []
        compactions = 0
        cutoffs = 0
        tool_events: list[dict[str, Any]] = []
        final_text_parts: list[str] = []
        cur_turn_text: list[str] = []
        cur_turn_think = 0
        cur_turn_gen = 0

        self._send_cmd({"id": req_id, "type": "prompt", "message": str(prompt)})

        yield ("mount", {
            "round": 1,
            "context_mode": "legacy",
            "engine": "pi_cli",
            "pi_version": self.pi_version,
            "prompt_tokens": 0,
            "compose_ms": 0.0,
            "mounted_files": [],
        })

        deadline = t_wall0 + float(timeout_s)
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                self.abort()
                yield ("timeout", {"round": rounds, "timeout_s": timeout_s})
                yield ("done", {
                    "ok": False, "engine": "pi_cli", "pi_version": self.pi_version,
                    "timed_out": True, "timeout_s": timeout_s,
                    "rounds": rounds, "wall_s": round(time.perf_counter() - t_wall0, 3),
                    "max_tokens_floor": self.max_tokens, "cutoffs": cutoffs,
                    "mean_gen": round(sum(round_gen_tokens) / max(1, len(round_gen_tokens)), 1),
                    "max_gen": max(round_gen_tokens, default=0), "total_gen": sum(round_gen_tokens),
                    "final_text": "", "tool_events": tool_events,
                })
                return
            try:
                ev = self._ev_queue.get(timeout=min(1.0, rem))
            except queue.Empty:
                if not self.is_running():
                    tail = " | ".join(self._stderr_tail[-4:])
                    yield ("error", {"error": f"pi RPC process exited unexpectedly. {tail}".strip()})
                    return
                continue

            if ev is None:
                tail = " | ".join(self._stderr_tail[-4:])
                yield ("error", {"error": f"pi RPC stream closed before agent_end. {tail}".strip()})
                return

            etype = str(ev.get("type") or "")
            if etype == "response" and ev.get("id") == req_id:
                if not ev.get("success", True):
                    yield ("error", {"error": str(ev.get("error") or "pi rejected prompt")})
                    return
                continue

            if etype == "turn_start":
                rounds += 1
                turn_start_t = time.perf_counter()
                first_token_t = None
                cur_turn_text = []
                cur_turn_think = 0
                cur_turn_gen = 0
                yield ("mount", {
                    "round": rounds,
                    "context_mode": "legacy",
                    "engine": "pi_cli",
                    "pi_version": self.pi_version,
                    "prompt_tokens": total_prompt_tokens,
                    "compose_ms": 0.0,
                    "mounted_files": [],
                })
                continue

            if etype == "message_update":
                ame = ev.get("assistantMessageEvent") or {}
                atype = str(ame.get("type") or "")
                delta = str(ame.get("delta") or "")
                if atype == "thinking_delta" and delta:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                        ttft_list_ms.append(round((first_token_t - turn_start_t) * 1000.0, 2))
                    cur_turn_think += 1
                    total_think_tokens += 1
                    yield ("reasoning", {"delta": delta, "round": max(1, rounds), "tokens": cur_turn_think})
                elif atype == "text_delta" and delta:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                        ttft_list_ms.append(round((first_token_t - turn_start_t) * 1000.0, 2))
                    cur_turn_text.append(delta)
                    cur_turn_gen += 1
                    yield ("token", {"delta": delta, "round": max(1, rounds)})
                continue

            if etype == "tool_execution_start":
                tname = str(ev.get("toolName") or "tool")
                targs = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                yield ("tool_call", {
                    "round": max(1, rounds),
                    "tool": tname,
                    "arguments": targs,
                    "tool_call_id": ev.get("toolCallId"),
                })
                continue

            if etype == "tool_execution_end":
                tname = str(ev.get("toolName") or "tool")
                is_err = bool(ev.get("isError"))
                summary = _summarize_pi_tool_result(ev.get("result"))
                tool_events.append({
                    "round": max(1, rounds),
                    "tool": tname,
                    "ok": not is_err,
                    "summary": summary,
                })
                yield ("tool_result", {
                    "round": max(1, rounds),
                    "tool": tname,
                    "ok": not is_err,
                    "summary": summary,
                })
                continue

            if etype == "compaction_start":
                compactions += 1
                yield ("context_relief", {
                    "round": max(1, rounds),
                    "mode": "legacy",
                    "action": "pi_compaction",
                    "honest_label": "Pi automatic linear compaction triggered",
                })
                continue

            if etype == "message_end":
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant":
                    usage = msg.get("usage") or {}
                    in_tok = int(usage.get("input") or usage.get("prompt_tokens") or 0)
                    out_tok = int(usage.get("output") or usage.get("completion_tokens") or 0)
                    cache_value = usage.get("cacheRead", usage.get("cache_read"))
                    cr_tok = int(cache_value or 0)
                    cache_reads.append(cr_tok if cache_value is not None else None)
                    if in_tok:
                        total_prompt_tokens += in_tok
                    if cr_tok:
                        total_cache_read_tokens += cr_tok
                    round_gen_tokens.append(out_tok or max(cur_turn_gen, len("".join(cur_turn_text)) // 4))
                    stop_reason = str(msg.get("stopReason") or "")
                    if stop_reason == "length":
                        cutoffs += 1
                    elif stop_reason == "error" and msg.get("errorMessage"):
                        yield ("error", {"error": str(msg.get("errorMessage"))})
                        return
                    # Extract authoritative text if streaming text deltas were empty
                    if cur_turn_text:
                        final_text_parts = list(cur_turn_text)
                    else:
                        extracted = []
                        for blk in msg.get("content") or []:
                            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                                extracted.append(str(blk["text"]))
                        if extracted:
                            final_text_parts = extracted
                continue

            if etype == "agent_end":
                wall_s = round(time.perf_counter() - t_wall0, 3)
                mean_gen = round(sum(round_gen_tokens) / max(1, len(round_gen_tokens)), 1)
                max_gen = max(round_gen_tokens) if round_gen_tokens else 0
                receipt = {
                    "ok": True,
                    "context_mode": "legacy",
                    "engine": "pi_cli",
                    "pi_version": self.pi_version,
                    "timed_out": False, "timeout_s": timeout_s,
                    "rounds": max(1, rounds),
                    "max_tokens_floor": self.max_tokens,
                    "mean_gen": mean_gen,
                    "max_gen": max_gen,
                    "total_gen": sum(round_gen_tokens),
                    "think_tokens": total_think_tokens,
                    "cutoffs": cutoffs,
                    "wall_s": wall_s,
                    "total_ttft_ms": round(sum(ttft_list_ms), 2),
                    "ttft_list_ms": ttft_list_ms,
                    "cumulative_prompt_tokens": total_prompt_tokens,
                    "cache_read_tokens": total_cache_read_tokens,
                    "cache_reads_by_call": cache_reads,
                    "pi_rpc_turn": self._turn_counter,
                    "compactions": compactions,
                    "tool_events": tool_events,
                    "final_text": "".join(final_text_parts),
                }
                yield ("done", receipt)
                return
