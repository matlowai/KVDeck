"""Comprehensive unit & integration tests for KV-OS Coding Agent, Mode Toggle, Real `pi` RPC Bridge, and Coding A/B Workbench."""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS
from kvlink.studio.agent_policy import (
    CodingAgentRunner,
    parse_coding_tool_calls,
    validate_context_mode,
)
from kvlink.studio.coding_ab import CodingABCoordinator, validate_project_dir
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.pi_bridge import PiRpcSession, detect_pi_binary, write_ephemeral_pi_config
from kvlink.studio.server import create_server


class _ScriptedCodingAdapter:
    """Deterministic adapter asserting 64k floor, capturing overthinking controls, and exercising tools."""

    name = "scripted_test"
    model_id = "WARMIND-Qwen4-35B-A3B-DUO"
    supports_brick_ids = False

    def __init__(self, script_steps: list[dict[str, Any]]) -> None:
        self.script_steps = list(script_steps)
        self.calls: list[dict[str, Any]] = []
        self._bricks: dict[str, str] = {}

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.model_id, "models": [self.model_id]}

    def extract_brick(self, brick_id: str, system_prompt: str, body_text: str, **kwargs: Any) -> dict[str, Any]:
        self._bricks[brick_id] = body_text
        return {"ok": True, "brick_id": brick_id, "tokens": max(1, len(body_text) // 4), "extract_ms": 0.4}

    def mount_bricks(self, brick_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "checkpoint_id": "ckpt_scripted", "compose_ms": 0.3, "brick_ids": list(brick_ids)}

    def evict_brick(self, brick_id: str, **kwargs: Any) -> dict[str, Any]:
        self._bricks.pop(brick_id, None)
        return {"ok": True, "evicted": 1}

    def stream_completion(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        dpo_scale: float | None = None,
        loop_detector_profile: str | None = None,
        loop_breaker_mode: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        assert max_tokens >= MIN_THINKING_MAX_TOKENS, f"64k floor violated: {max_tokens}"
        idx = len(self.calls)
        self.calls.append({
            "model_id": model_id,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "dpo_scale": dpo_scale,
            "loop_detector_profile": loop_detector_profile,
            "loop_breaker_mode": loop_breaker_mode,
        })
        step = self.script_steps[min(idx, len(self.script_steps) - 1)]
        if step.get("think"):
            yield {"type": "think", "delta": step["think"], "tokens": 5}
        if step.get("loop_telemetry"):
            yield {"type": "loop_telemetry", **step["loop_telemetry"]}
        if step.get("content"):
            yield {"type": "content", "delta": step["content"]}
        if step.get("tool_calls"):
            yield {"type": "tool_calls", "tool_calls": step["tool_calls"]}
        yield {
            "type": "done",
            "ttft_ms": 1.5,
            "completion_tokens": 24,
            "think_tokens": 5 if step.get("think") else 0,
            "finish_reason": "stop",
            "closed_think": True,
        }


class _MockOpenAISSEHandler(http.server.BaseHTTPRequestHandler):
    """Minimal local OpenAI SSE server to verify real `pi --mode rpc` subprocess end-to-end."""

    received_payloads: list[dict[str, Any]] = []
    call_counter: int = 0

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode("utf-8") if n else "{}"
        payload = json.loads(raw)
        type(self).received_payloads.append(payload)
        type(self).call_counter += 1
        turn = type(self).call_counter

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def _send(obj: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        if turn == 1:
            # Emit a real OpenAI tool call asking `pi` to read `hello.txt`
            _send({
                "id": "chatcmpl-pi-1",
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "Let me read hello.txt first.",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_read_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": json.dumps({"path": "hello.txt"})},
                        }],
                    },
                    "finish_reason": None,
                }],
            })
            _send({
                "id": "chatcmpl-pi-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
            })
        else:
            _send({
                "id": "chatcmpl-pi-2",
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Read hello.txt cleanly via real pi RPC."},
                    "finish_reason": None,
                }],
            })
            _send({
                "id": "chatcmpl-pi-2",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 210, "completion_tokens": 12, "total_tokens": 222},
            })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestCodingAgentAndABWorkbench(unittest.TestCase):
    def test_parse_coding_tool_calls_json_qwen_xml_and_self_dogfood_tag(self) -> None:
        # Must survive literal `</tool_call>` inside JSON string AND parse Qwen4 XML <function=...>
        sample = (
            '<tool_call>{"name": "edit_file", "arguments": {"path": "a.py", "new_text": "TAG = \'</tool_call>\'"}}</tool_call>\n'
            '<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=limit>40</parameter>\n</function>\n</tool_call>\n'
            '<tool_call>{bad json here</tool_call>'
        )
        calls, errs = parse_coding_tool_calls(sample)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "edit_file")
        self.assertIn("</tool_call>", calls[0]["arguments"]["new_text"])
        self.assertEqual(calls[1]["name"], "read_file")
        self.assertEqual(calls[1]["arguments"]["path"], "src/app.py")
        self.assertEqual(calls[1]["arguments"]["limit"], 40)
        self.assertEqual(len(errs), 1)

    def test_context_mode_validation_and_sensitive_path_guard(self) -> None:
        self.assertEqual(validate_context_mode("kv_os"), "kv_os")
        self.assertEqual(validate_context_mode("legacy"), "legacy")
        with self.assertRaises(ValueError):
            validate_context_mode("invalid_mode")
        with self.assertRaises(PermissionError):
            validate_project_dir("/root")
        with self.assertRaises(PermissionError):
            validate_project_dir("/etc")

    def test_coding_agent_overthinking_controls_and_bash_rescan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            ws.mkdir()
            (ws / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

            adapter = _ScriptedCodingAdapter([
                {
                    "think": "Checking app.py",
                    "loop_telemetry": {"p_loop": 0.42, "nudge_close_think": True},
                    "content": '<tool_call>{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>',
                },
                {
                    "think": "Running bash mutation",
                    "content": '<tool_call>{"name": "run_command", "arguments": {"command": "python3 -c \\"open(\'app.py\',\'w\').write(\'VALUE = 2\\\\n\')\\""}}</tool_call>',
                },
                {
                    "content": "Updated app.py cleanly.",
                },
            ])
            kernel = StudioKernel(ws, adapter=adapter, state_dir=Path(td) / "st")
            runner = CodingAgentRunner(
                kernel,
                mode="kv_os",
                max_rounds=6,
                max_tokens=MIN_THINKING_MAX_TOKENS,
                auto_approve_writes=True,
                auto_approve_commands=True,
                dpo_scale=0.35,
                loop_detector_profile="python",
                loop_breaker_mode="nudge",
            )
            events = list(runner.run("Update VALUE to 2"))
            done_ev = [p for n, p in events if n == "done"][-1]
            self.assertTrue(done_ev["ok"])
            self.assertEqual(done_ev["dpo_scale"], 0.35)
            self.assertEqual(done_ev["loop_breaker_mode"], "nudge")
            self.assertEqual(done_ev["loop_detector_profile"], "python")
            self.assertGreaterEqual(done_ev["peak_p_loop"], 0.42)
            self.assertEqual(done_ev["loop_triggers"], 1)
            self.assertIn("app.py", done_ev["bash_refreshed_files"])
            self.assertEqual(adapter.calls[0]["dpo_scale"], 0.35)
            self.assertEqual(adapter.calls[0]["loop_breaker_mode"], "nudge")

    def test_coding_ab_http_endpoints_clone_run_notes_export_and_acl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "proj_a"
            ws.mkdir()
            (ws / "demo.py").write_text("X = 10\n", encoding="utf-8")

            adapter = _ScriptedCodingAdapter([
                {"think": "Reading demo.py", "content": '<tool_call>{"name": "read_file", "arguments": {"path": "demo.py"}}</tool_call>'},
                {"content": "Done inspecting demo.py."},
                {"think": "Reading demo.py", "content": '<tool_call>{"name": "read_file", "arguments": {"path": "demo.py"}}</tool_call>'},
                {"content": "Done inspecting demo.py on classic arm."},
            ])
            srv = create_server(
                host="127.0.0.1",
                port=0,
                workspace=ws,
                state_dir=Path(td) / "state",
                adapter_override=adapter,
            )
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            token = srv.kernel.guardrails.human_token
            base = f"http://127.0.0.1:{port}"

            def _req(method: str, path: str, body: dict[str, Any] | None = None, human: bool = True) -> tuple[int, Any]:
                hdrs = {"Content-Type": "application/json"}
                if human:
                    hdrs["X-Studio-Human-Token"] = token
                data = json.dumps(body).encode("utf-8") if body is not None else None
                req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=15) as r:
                        raw = r.read().decode("utf-8")
                        ct = r.headers.get("Content-Type", "")
                        return r.status, (json.loads(raw) if "json" in ct else raw)
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            try:
                # Agent principal MUST be denied 403 on A/B endpoints
                st_ag, _ = _req("GET", "/api/studio/ab/status?actor=agent", human=False)
                self.assertEqual(st_ag, 403)

                # Human status & clone Dir A -> Dir B
                st, info = _req("GET", "/api/studio/ab/status")
                self.assertEqual(st, 200)
                self.assertTrue(info["ok"])

                st_cl, cloned = _req("POST", "/api/studio/ab/clone-dir-b", {"label": "unit_clone"})
                self.assertEqual(st_cl, 200)
                self.assertTrue(Path(cloned["dir_b"]).is_dir())
                self.assertNotEqual(Path(cloned["dir_a"]).resolve(), Path(cloned["dir_b"]).resolve())
                # Verify standalone copy (zero git worktree!)
                self.assertFalse((Path(cloned["dir_b"]) / ".git" / "worktrees").exists())

                # Configure built-in legacy engine for offline deterministic run
                st_cfg, _ = _req("POST", "/api/studio/ab/configure", {
                    "right_engine": "legacy_builtin",
                    "execution_mode": "sequential",
                    "left_controls": {"dpo_scale": 0.35, "loop_breaker_mode": "nudge", "loop_detector_profile": "python"},
                })
                self.assertEqual(st_cfg, 200)

                # Run SSE A/B turn across both panes
                st_run, raw_sse = _req("POST", "/api/studio/ab/run", {"prompt": "Inspect demo.py", "target": "both"})
                self.assertEqual(st_run, 200)
                self.assertIn("event: ab_start", raw_sse)
                self.assertIn("event: lane_done", raw_sse)
                self.assertIn("event: ab_done", raw_sse)

                # Save structured Turn Note & export Markdown
                st_note, note_res = _req("POST", "/api/studio/ab/note", {
                    "turn_idx": 1,
                    "winner": "kv_os",
                    "tags": ["KV Reuse Win", "DPO / Loop Breaker Win"],
                    "why_better": "KVLink-OS reused mounted file brick with lower prompt churn.",
                    "harness_idea": "Add live SIGKV notification on bash-modified files.",
                })
                self.assertEqual(st_note, 200)
                self.assertEqual(note_res["note"]["winner"], "kv_os")

                st_exp, exp_res = _req("GET", "/api/studio/ab/export")
                self.assertEqual(st_exp, 200)
                self.assertIn("KVDeck Coding A/B Lab Journal", exp_res["markdown"])
                self.assertIn("Add live SIGKV notification", exp_res["markdown"])
                self.assertIn("KV Reuse Win", exp_res["markdown"])
            finally:
                srv.kernel.coding_ab.close()
                srv.shutdown()
                srv.server_close()

    def test_real_pi_rpc_end_to_end_with_local_mock_openai_server(self) -> None:
        info = detect_pi_binary()
        if not info.get("available"):
            self.skipTest("pi CLI binary not installed on host")

        _MockOpenAISSEHandler.received_payloads = []
        _MockOpenAISSEHandler.call_counter = 0
        mock_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAISSEHandler)
        mock_port = mock_srv.server_address[1]
        th = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        th.start()

        with tempfile.TemporaryDirectory() as td:
            ws_b = Path(td) / "dir_b"
            ws_b.mkdir()
            (ws_b / "hello.txt").write_text("REAL_PI_RPC_CANARY_991\n", encoding="utf-8")
            sess = PiRpcSession(
                workspace_dir=ws_b,
                state_dir=Path(td) / "pi_state",
                base_url=f"http://127.0.0.1:{mock_port}",
                model_id="WARMIND-Qwen4-35B-A3B-DUO",
                max_tokens=MIN_THINKING_MAX_TOKENS,
                context_window=196608,
            )
            try:
                events = list(sess.run_turn("Read hello.txt and report back.", timeout_s=45.0))
                ev_names = [n for n, _ in events]
                self.assertIn("tool_call", ev_names)
                self.assertIn("tool_result", ev_names)
                self.assertIn("done", ev_names, msg=f"pi events={events}")
                done_rec = [p for n, p in events if n == "done"][-1]
                self.assertTrue(done_rec["ok"])
                self.assertEqual(done_rec["engine"], "pi_cli")
                self.assertIn("Read hello.txt cleanly", done_rec["final_text"])
                # Verify real pi sent max_tokens >= 65536 to our mock OpenAI server
                self.assertTrue(len(_MockOpenAISSEHandler.received_payloads) >= 2)
                first_req = _MockOpenAISSEHandler.received_payloads[0]
                self.assertGreaterEqual(int(first_req.get("max_tokens") or 0), MIN_THINKING_MAX_TOKENS)
            finally:
                sess.close()
                mock_srv.shutdown()
                mock_srv.server_close()

    def test_dogfood_harness_mock_mode_passes_hidden_grader(self) -> None:
        script = Path(__file__).resolve().parent.parent / "experiments" / "dogfood_kvos_vs_legacy.py"
        env = {**os.environ, "OMP_NUM_THREADS": "8", "PYTHONPATH": str(script.parent.parent)}
        proc = subprocess.run(
            [sys.executable, str(script), "--mode", "mock"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data["runs"]), 2)
        for run in data["runs"]:
            self.assertFalse(run["benchmark_valid"])
            self.assertTrue(run["amendment_applied"])
            self.assertTrue(run["grade"]["passed"], msg=str(run["grade"]))
            self.assertGreaterEqual(run["max_tokens_floor"], MIN_THINKING_MAX_TOKENS)


if __name__ == "__main__":
    unittest.main()
