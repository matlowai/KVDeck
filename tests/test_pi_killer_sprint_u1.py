"""Comprehensive Pure-CPU Unit Tests for Pi-Killer Sprint U1.

Covers (zero network, zero GPU):
  1. Live mid-turn `steer()`, `follow_up()`, cooperative `abort()` (killing real `sleep 30`
     bash process group in <1s without corrupting SessionTree/.kvcore), and live streaming `bash(on_output=...)`.
  2. Full `pi`-ergonomic Unix / Headless / RPC CLI surface (`-p`, stdin pipe, `@file`,
     `--mode text|json|rpc`, async mid-turn `steer` and `abort` over JSONL pipes,
     `-c`/`--continue`, `--session`, `--no-session`, `--tools`, `--exclude-tools`,
     `--no-tools`, `--no-context-files`, `--offline`).
  3. Upward `AGENTS.md`/`CLAUDE.md` discovery (root-to-leaf), progressive-disclosure
     `SKILL.md` index (asserting skill bodies NEVER leak into `t0`), and `/template` `$1`/`$@` expansion.
  4. Native `AnthropicAdapter` (`/v1/messages`, `cache_control: ephemeral`, native `input_schema`,
     SSE parser), `GeminiAdapter` (`systemInstruction`, `functionDeclarations`, `maxOutputTokens=262144`,
     response/SSE parser), `create_adapter_from_spec`, and mid-session `/model` hot-swap
     preserving `.kvcore/` + `02_episodic/` + `SessionTree` + `model_switch` WAL span.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from kvlink.os_core import (
    KVOSRuntime,
    discover_context_files,
    discover_prompt_templates,
    discover_skills,
    expand_prompt_template,
)
from kvlink.os_core.cli import (
    build_arg_parser,
    main as cli_main,
    resolve_session_path,
    run_rpc_loop,
)
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    AnthropicAdapter,
    BackendCapability,
    BackendTier,
    GeminiAdapter,
    HeliosAdapter,
    OpenAIFallbackAdapter,
    create_adapter_from_spec,
)
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.talk_place import TalkPlace


class _ScriptedAdapter:
    """Deterministic zero-network mock adapter supporting scripted multi-round responses and hooks."""

    name: str = "mock_kv_helios"

    def __init__(
        self,
        responder: Callable[[int, list[dict[str, Any]], Optional[list[dict[str, Any]]]], Iterator[dict[str, Any]]],
        *,
        native_kv: bool = True,
        default_model: str = "qwen4-35b-mock",
    ) -> None:
        self._responder = responder
        self._native_kv = bool(native_kv)
        self.default_model = default_model
        self.calls: list[dict[str, Any]] = []
        self._bricks: dict[str, str] = {}
        self._counter = 0

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.KV_NATIVE if self._native_kv else BackendTier.TEXT_API,
            adapter_name=self.name,
            native_kv_bricks=self._native_kv,
            supports_kv_offload=self._native_kv,
            supports_inline_brick_ids=self._native_kv,
            supports_prefix_cache_control=True,
            supports_native_tool_calls=True,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": self._native_kv,
            "supports_kv_offload": self._native_kv,
            "is_thinking_model": True,
            "default_max_tokens": DEFAULT_THINKING_MAX_TOKENS,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
        }

    def extract_brick(self, brick_id: str, body_text: str, system_prompt: str = "", primer_text: Any = None, model_id: str = "") -> dict[str, Any]:
        self._counter += 1
        hid = f"mock_{brick_id}_{self._counter}"
        self._bricks[hid] = body_text
        return {"helios_brick_id": hid, "tokens": max(64, len(body_text) // 4), "cached": False}

    def patch_brick(self, brick_id: str, body_text: str, system_prompt: str = "", primer_text: Any = None, model_id: str = "") -> dict[str, Any]:
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text, model_id)

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        return {"checkpoint_id": "mock_ckpt", "brick_ids": list(brick_ids), "compose_mode": compose_mode}

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        return {"ok": True, "offloaded": list(brick_ids)}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        return {"ok": True, "reloaded": list(brick_ids)}

    def evict_brick(self, brick_id: str, *, exact: bool = False) -> dict[str, Any]:
        self._bricks.pop(brick_id, None)
        return {"ok": True}

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        call_idx = len(self.calls) + 1
        self.calls.append({
            "call_idx": call_idx,
            "model_id": model_id,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "tools": list(tools) if tools else [],
        })
        yield from self._responder(call_idx, messages, tools)


def _simple_text_events(text: str) -> Iterator[dict[str, Any]]:
    yield {"type": "content", "delta": text}
    yield {
        "type": "done",
        "completion_tokens": max(1, len(text.split())),
        "prompt_tokens": 32,
        "finish_reason": "stop",
        "cutoff": False,
        "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
    }


class TestSprintU1SteeringAbortAndBash(unittest.TestCase):
    def test_mid_turn_steer_injected_between_tool_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "demo.py").write_text("x = 1\n", encoding="utf-8")

            def responder(call_idx: int, messages: list[dict[str, Any]], tools: Any) -> Iterator[dict[str, Any]]:
                if call_idx == 1:
                    yield {
                        "type": "tool_calls",
                        "tool_calls": [{"id": "tc1", "name": "read", "arguments": {"path": "demo.py"}}],
                    }
                    yield {"type": "done", "completion_tokens": 8, "finish_reason": "tool_calls", "cutoff": False}
                else:
                    user_blob = "\n".join(str(m.get("content", "")) for m in messages)
                    ack = "STEER_SEEN" if "focus on edge cases only" in user_blob else "STEER_MISSED"
                    yield from _simple_text_events(f"Final answer: {ack}")

            adapter = _ScriptedAdapter(responder, native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                # Inject steering right as tool executes in round 1
                rt.extensions._hooks.setdefault("on_before_tool", []).append(
                    ("test_ext", lambda payload: rt.steer("focus on edge cases only") and None)
                )
                events = list(rt.run_agent_loop("Inspect demo.py"))
                steer_evs = [e for e in events if e.get("type") == "steer_applied"]
                self.assertEqual(len(steer_evs), 1)
                self.assertEqual(steer_evs[0]["message"], "focus on edge cases only")

                # Steer must be emitted AFTER tool_result of round 1 and BEFORE round 2 start
                idx_tool_res = next(i for i, e in enumerate(events) if e.get("type") == "tool_result")
                idx_steer = next(i for i, e in enumerate(events) if e.get("type") == "steer_applied")
                idx_round2 = next(i for i, e in enumerate(events) if e.get("type") == "round_start" and e.get("round") == 2)
                self.assertLess(idx_tool_res, idx_steer)
                self.assertLess(idx_steer, idx_round2)

                done = next(e for e in events if e.get("type") == "loop_done")
                self.assertIn("STEER_SEEN", done["final_text"])
            finally:
                rt.close()

    def test_follow_up_drained_after_turn_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)

            def responder(call_idx: int, messages: list[dict[str, Any]], tools: Any) -> Iterator[dict[str, Any]]:
                if call_idx == 1:
                    yield from _simple_text_events("First response done.")
                else:
                    user_blob = "\n".join(str(m.get("content", "")) for m in messages)
                    self.assertIn("Now run verification checklist", user_blob)
                    yield from _simple_text_events("Follow-up response done.")

            adapter = _ScriptedAdapter(responder, native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                rt.follow_up("Now run verification checklist")
                events = list(rt.run_agent_loop("Start task"))
                fu_evs = [e for e in events if e.get("type") == "follow_up_started"]
                self.assertEqual(len(fu_evs), 1)
                self.assertEqual(fu_evs[0]["message"], "Now run verification checklist")

                sess_nodes = [e for e in events if e.get("type") == "session_node"]
                self.assertEqual(len(sess_nodes), 2)
                done = next(e for e in events if e.get("type") == "loop_done")
                self.assertEqual(done["follow_ups_executed"], 1)
                self.assertEqual(done["final_text"], "Follow-up response done.")
            finally:
                rt.close()

    def test_abort_kills_sleep_30_bash_promptly_without_corrupting_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)

            def responder(call_idx: int, messages: list[dict[str, Any]], tools: Any) -> Iterator[dict[str, Any]]:
                if call_idx == 1:
                    yield {
                        "type": "tool_calls",
                        "tool_calls": [{"id": "tc_sleep", "name": "bash", "arguments": {"command": "sleep 30"}}],
                    }
                    yield {"type": "done", "completion_tokens": 5, "finish_reason": "tool_calls", "cutoff": False}
                else:
                    yield from _simple_text_events("Recovered cleanly after reset_abort.")

            adapter = _ScriptedAdapter(responder, native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                rt.sync_kvcore_workspace()
                before_nodes = len(rt.session_tree.nodes)
                before_head = rt.session_tree.head_id
                before_sha = rt.memory_core.compute_core_sha256()

                def _trigger_abort() -> None:
                    time.sleep(0.15)
                    rt.abort()

                t0 = time.monotonic()
                aborter = threading.Thread(target=_trigger_abort, daemon=True)
                aborter.start()
                events = list(rt.run_agent_loop("Run long sleep"))
                elapsed = time.monotonic() - t0
                aborter.join(timeout=2.0)

                self.assertLess(elapsed, 1.0, f"abort() took too long to kill sleep 30: {elapsed:.2f}s")
                aborted_evs = [e for e in events if e.get("type") == "aborted"]
                self.assertTrue(aborted_evs, f"Expected aborted event, got {[e.get('type') for e in events]}")
                self.assertEqual(aborted_evs[0]["round"], 1)

                # The stopped question is kept as one turn, and .kvcore is untouched
                self.assertEqual(len(rt.session_tree.nodes), before_nodes + 1)
                self.assertEqual((rt.session_tree.head.parent_id, rt.session_tree.head.user_text), (before_head, "Run long sleep"))
                self.assertIn("stopped", rt.session_tree.head.assistant_text)
                self.assertEqual(rt.memory_core.compute_core_sha256(), before_sha)

                # Resetting abort allows normal subsequent turns
                rt.reset_abort()
                events2 = list(rt.run_agent_loop("Fresh turn"))
                done2 = next(e for e in events2 if e.get("type") == "loop_done")
                self.assertIn("Recovered cleanly", done2["final_text"])
            finally:
                rt.close()

    def test_streaming_bash_delivers_live_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("ok"), native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                received: list[tuple[float, str]] = []
                cmd = (
                    "python3 -c 'import sys, time; "
                    "sys.stdout.write(\"alpha\\n\"); sys.stdout.flush(); "
                    "time.sleep(0.12); "
                    "sys.stderr.write(\"beta\\n\"); sys.stderr.flush()'"
                )
                res = rt.tools.bash(cmd, on_output=lambda chunk: received.append((time.monotonic(), chunk)))
                self.assertTrue(res["ok"])
                self.assertFalse(res["aborted"])
                self.assertIn("alpha", res["stdout"])
                self.assertIn("beta", res["stderr"])
                joined = "".join(c for _, c in received)
                self.assertIn("alpha", joined)
                self.assertIn("beta", joined)
                t_alpha = next(t for t, c in received if "alpha" in c)
                t_beta = next(t for t, c in received if "beta" in c)
                self.assertGreaterEqual(t_beta - t_alpha, 0.06, "Chunks should arrive incrementally, not buffered until exit")
            finally:
                rt.close()


class TestSprintU1CliAndRpc(unittest.TestCase):
    def test_cli_print_mode_stdin_pipe_and_at_file_attachment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "notes.txt").write_text("KERNEL_INVARIANT=42\n", encoding="utf-8")
            seen_prompts: list[str] = []

            def responder(call_idx: int, messages: list[dict[str, Any]], tools: Any) -> Iterator[dict[str, Any]]:
                seen_prompts.append("\n".join(str(m.get("content", "")) for m in messages))
                yield from _simple_text_events("Summary: invariant is 42.")

            adapter = _ScriptedAdapter(responder, native_kv=False)
            fake_in = io.StringIO("extra piped context\n")
            fake_in.isatty = lambda: False  # type: ignore[method-assign]
            fake_out = io.StringIO()

            rc = cli_main(
                ["--workspace", str(ws), "--no-context-files", "-p", "@notes.txt", "Summarize attached"],
                adapter=adapter,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_prompts), 1)
            self.assertIn("KERNEL_INVARIANT=42", seen_prompts[0])
            self.assertIn("Summarize attached", seen_prompts[0])
            self.assertIn("extra piped context", seen_prompts[0])
            out_txt = fake_out.getvalue()
            self.assertIn("Summary: invariant is 42.", out_txt)
            self.assertNotIn("KVDeck CLI ready", out_txt)

    def test_cli_json_mode_streams_valid_ndjson(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("JSON hello"), native_kv=False)
            fake_in = io.StringIO("")
            fake_in.isatty = lambda: True  # type: ignore[method-assign]
            fake_out = io.StringIO()

            rc = cli_main(
                ["--workspace", str(ws), "--no-context-files", "--no-session", "--mode", "json", "Say hi"],
                adapter=adapter,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc, 0)
            lines = [ln for ln in fake_out.getvalue().splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 4)
            records = [json.loads(ln) for ln in lines]
            types = [r.get("type") for r in records]
            self.assertIn("round_start", types)
            self.assertIn("content", types)
            self.assertIn("session_node", types)
            self.assertIn("loop_done", types)
            # --no-session must not write session.jsonl
            self.assertFalse((ws / ".kv_os" / "session.jsonl").exists())

    def test_cli_rpc_mode_async_steer_and_abort_over_jsonl_pipes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "target.txt").write_text("hello\n", encoding="utf-8")
            round1_entered = threading.Event()
            release_round1 = threading.Event()

            def responder(call_idx: int, messages: list[dict[str, Any]], tools: Any) -> Iterator[dict[str, Any]]:
                user_blob = "\n".join(str(m.get("content", "")) for m in messages)
                if "TRIGGER_LONG_SLEEP" in user_blob:
                    yield {
                        "type": "tool_calls",
                        "tool_calls": [{"id": "tc_slp", "name": "bash", "arguments": {"command": "sleep 30"}}],
                    }
                    yield {"type": "done", "completion_tokens": 4, "finish_reason": "tool_calls", "cutoff": False}
                    return
                if call_idx == 1:
                    round1_entered.set()
                    release_round1.wait(timeout=3.0)
                    yield {
                        "type": "tool_calls",
                        "tool_calls": [{"id": "tc_r", "name": "read", "arguments": {"path": "target.txt"}}],
                    }
                    yield {"type": "done", "completion_tokens": 4, "finish_reason": "tool_calls", "cutoff": False}
                else:
                    seen = "RPC_STEER_OK" if "use minimal diff" in user_blob else "RPC_STEER_MISSING"
                    yield from _simple_text_events(seen)

            adapter = _ScriptedAdapter(responder, native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True, no_session=True)

            in_r_fd, in_w_fd = os.pipe()
            out_r_fd, out_w_fd = os.pipe()
            in_reader = os.fdopen(in_r_fd, "r", encoding="utf-8", buffering=1)
            in_writer = os.fdopen(in_w_fd, "w", encoding="utf-8", buffering=1)
            out_reader = os.fdopen(out_r_fd, "r", encoding="utf-8", buffering=1)
            out_writer = os.fdopen(out_w_fd, "w", encoding="utf-8", buffering=1)

            rpc_thread = threading.Thread(
                target=run_rpc_loop,
                args=(rt, in_reader, out_writer),
                daemon=True,
            )
            rpc_thread.start()

            def send(obj: dict[str, Any]) -> None:
                in_writer.write(json.dumps(obj) + "\n")
                in_writer.flush()

            def read_until(predicate: Callable[[dict[str, Any]], bool], timeout: float = 4.0) -> list[dict[str, Any]]:
                collected: list[dict[str, Any]] = []
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    ln = out_reader.readline()
                    if not ln:
                        break
                    rec = json.loads(ln)
                    collected.append(rec)
                    if predicate(rec):
                        return collected
                return collected

            try:
                # 1) status + swap_soul + slash
                send({"id": "s1", "type": "status"})
                recs = read_until(lambda r: r.get("id") == "s1")
                self.assertTrue(recs[-1]["success"])
                self.assertEqual(recs[-1]["command"], "status")

                send({"id": "soul1", "type": "swap_soul", "soul": "exploratory_architect"})
                recs = read_until(lambda r: r.get("id") == "soul1")
                self.assertTrue(recs[-1]["success"])
                self.assertEqual(recs[-1]["data"]["new_soul_id"], "exploratory_architect")

                send({"id": "sl1", "type": "slash", "command": "/help"})
                recs = read_until(lambda r: r.get("id") == "sl1")
                self.assertTrue(recs[-1]["success"])

                # 2) Async mid-turn steer over JSONL pipe
                send({"id": "p1", "type": "prompt", "message": "Read target.txt"})
                recs_start = read_until(lambda r: r.get("id") == "p1")
                self.assertTrue(recs_start[-1]["success"])
                self.assertEqual(recs_start[-1]["data"]["disposition"], "started")

                self.assertTrue(round1_entered.wait(timeout=2.0))
                send({"id": "st1", "type": "steer", "message": "use minimal diff"})
                # Round 1 may only finish once the steer has been received, or it can slip past round 2
                recs_steer = read_until(lambda r: r.get("id") == "st1")
                # Let round 1 finish and emit tool call -> steer drains before round 2
                release_round1.set()
                recs_turn1 = recs_steer + read_until(lambda r: r.get("type") == "agent_settled")
                self.assertTrue(any(r.get("id") == "st1" and r.get("success") for r in recs_turn1))
                self.assertTrue(any(r.get("type") == "steer_applied" and r.get("message") == "use minimal diff" for r in recs_turn1))
                self.assertTrue(any(r.get("type") == "loop_done" and "RPC_STEER_OK" in r.get("final_text", "") for r in recs_turn1))

                # 3) Async mid-turn abort killing `sleep 30` promptly
                t0 = time.monotonic()
                send({"id": "p2", "type": "prompt", "message": "TRIGGER_LONG_SLEEP"})
                read_until(lambda r: r.get("type") == "tool_call" and r.get("tool") == "bash")
                send({"id": "ab1", "type": "abort"})
                recs_ab = read_until(lambda r: r.get("type") == "agent_settled")
                abort_elapsed = time.monotonic() - t0
                self.assertLess(abort_elapsed, 1.5, f"RPC abort took too long: {abort_elapsed:.2f}s")
                self.assertTrue(any(r.get("type") == "aborted" for r in recs_ab))
                self.assertTrue(recs_ab[-1]["aborted"])

                # 4) new_session & switch_model
                send({"id": "ns1", "type": "new_session"})
                recs_ns = read_until(lambda r: r.get("id") == "ns1")
                self.assertTrue(recs_ns[-1]["success"])

                send({"id": "sw1", "type": "switch_model", "model": "anthropic/claude-sonnet-4-5"})
                recs_sw = read_until(lambda r: r.get("id") == "sw1")
                self.assertTrue(recs_sw[-1]["success"])
                self.assertEqual(recs_sw[-1]["data"]["new_adapter"], "anthropic")
            finally:
                in_writer.close()
                rpc_thread.join(timeout=3.0)
                out_writer.close()
                out_reader.close()
                in_reader.close()
                rt.close()

    def test_cli_continue_and_tool_filter_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            sessions_dir = TalkPlace(ws).folder / "sessions"
            sessions_dir.mkdir(parents=True)
            older = sessions_dir / "session_old.jsonl"
            newer = sessions_dir / "session_new.jsonl"
            newer.write_text('{"node_id": "tu_2", "kind": "turn", "user_text": "Two.", "timestamp": 1700000999}\n', encoding="utf-8")
            older.write_text('{"node_id": "tu_1", "kind": "turn", "user_text": "One.", "timestamp": 1700000000}\n', encoding="utf-8")

            resolved = resolve_session_path(ws, continue_session=True)
            self.assertEqual(resolved, newer)
            self.assertIsNone(resolve_session_path(ws, no_session=True))

            # Verify parser + tool filtering flags
            ap = build_arg_parser()
            args = ap.parse_args([
                "--workspace", str(ws),
                "-c",
                "--tools", "read,edit",
                "--exclude-tools", "edit",
                "--no-context-files",
                "--offline",
                "-p",
                "@a.py",
                "hello",
            ])
            self.assertTrue(args.continue_session)
            self.assertTrue(args.print_mode)
            self.assertTrue(args.no_context_files)
            self.assertTrue(args.offline)
            self.assertEqual(args.prompt_args, ["@a.py", "hello"])

            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("ok"), native_kv=False)
            rt_allow = KVOSRuntime(ws, adapter, allowed_tools=["read", "edit"], no_context_files=True)
            try:
                names = [t["name"] for t in rt_allow.agent_loop.list_tools()]
                self.assertEqual(names, ["read", "edit"])
                denied = rt_allow.agent_loop.dispatch_tool("bash", {"command": "echo nope"})
                self.assertFalse(denied["ok"])
            finally:
                rt_allow.close()

            rt_excl = KVOSRuntime(ws, adapter, excluded_tools=["bash"], no_context_files=True)
            try:
                names = [t["name"] for t in rt_excl.agent_loop.list_tools()]
                self.assertNotIn("bash", names)
                self.assertIn("read", names)
            finally:
                rt_excl.close()

            rt_none = KVOSRuntime(ws, adapter, no_tools=True, no_context_files=True)
            try:
                self.assertEqual(rt_none.agent_loop.list_tools(), [])
            finally:
                rt_none.close()


class TestSprintU1Discovery(unittest.TestCase):
    def test_upward_agents_and_claude_md_root_to_leaf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            sub = repo / "packages" / "core"
            sub.mkdir(parents=True)
            (repo / ".git").mkdir()
            (repo / "AGENTS.md").write_text("ROOT_AGENTS_RULE", encoding="utf-8")
            (repo / "CLAUDE.md").write_text("ROOT_CLAUDE_RULE", encoding="utf-8")
            (sub / "AGENTS.md").write_text("LEAF_SUB_RULE", encoding="utf-8")

            found = discover_context_files(sub)
            contents = [cf.content for cf in found]
            self.assertEqual(contents, ["ROOT_AGENTS_RULE", "ROOT_CLAUDE_RULE", "LEAF_SUB_RULE"])

            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("ok"), native_kv=False)
            rt = KVOSRuntime(sub, adapter)
            try:
                plan = rt.build_two_plane_prompt("Do work")
                t0 = plan.t0_prefix_text
                self.assertIn("ROOT_AGENTS_RULE", t0)
                self.assertIn("ROOT_CLAUDE_RULE", t0)
                self.assertIn("LEAF_SUB_RULE", t0)
                self.assertLess(t0.index("ROOT_AGENTS_RULE"), t0.index("LEAF_SUB_RULE"))
            finally:
                rt.close()

            rt_off = KVOSRuntime(sub, adapter, no_context_files=True)
            try:
                plan_off = rt_off.build_two_plane_prompt("Do work")
                self.assertNotIn("ROOT_AGENTS_RULE", plan_off.t0_prefix_text)
                self.assertNotIn("LEAF_SUB_RULE", plan_off.t0_prefix_text)
            finally:
                rt_off.close()

    def test_progressive_disclosure_skills_never_dump_body_into_t0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            sk1 = ws / ".kvdeck" / "skills" / "pdf-tools"
            sk1.mkdir(parents=True)
            (sk1 / "SKILL.md").write_text(
                "---\n"
                "name: pdf-tools\n"
                "description: Extract text and tables from PDF documents.\n"
                "---\n\n"
                "# Detailed PDF Protocol\n"
                "SECRET_SKILL_BODY_NEVER_IN_T0_PDF_999\n",
                encoding="utf-8",
            )
            sk2 = ws / ".agents" / "skills" / "rust-perf"
            sk2.mkdir(parents=True)
            (sk2 / "SKILL.md").write_text(
                "---\n"
                "name: rust-perf\n"
                "description: Profile and optimize Rust hot loops.\n"
                "---\n\n"
                "SECRET_SKILL_BODY_NEVER_IN_T0_RUST_888\n",
                encoding="utf-8",
            )

            skills = discover_skills(ws)
            self.assertEqual([s.name for s in skills], ["pdf-tools", "rust-perf"])

            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("ok"), native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                plan = rt.build_two_plane_prompt("Help with code")
                t0 = plan.t0_prefix_text
                # Names, descriptions, and paths MUST appear in compact t0 index
                self.assertIn("pdf-tools", t0)
                self.assertIn("Extract text and tables from PDF documents.", t0)
                self.assertIn(".kvdeck/skills/pdf-tools/SKILL.md", t0)
                self.assertIn("rust-perf", t0)
                # Full bodies MUST NEVER leak into t0!
                self.assertNotIn("SECRET_SKILL_BODY_NEVER_IN_T0_PDF_999", t0)
                self.assertNotIn("SECRET_SKILL_BODY_NEVER_IN_T0_RUST_888", t0)

                # Explicit /skill:<name> loads the full body on demand
                sk_res = rt.handle_slash_command("/skill:pdf-tools parse report.pdf")
                self.assertTrue(sk_res["ok"])
                self.assertIn("SECRET_SKILL_BODY_NEVER_IN_T0_PDF_999", sk_res["expanded_prompt"])
                self.assertIn("parse report.pdf", sk_res["expanded_prompt"])
            finally:
                rt.close()

    def test_prompt_templates_discovery_and_substitution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            pdir = ws / ".kvdeck" / "prompts"
            pdir.mkdir(parents=True)
            (pdir / "review.md").write_text(
                "---\n"
                "description: Review a target module\n"
                "argument-hint: \"<module> [focus]\"\n"
                "---\n"
                "Review module `$1` focusing on ${2:-correctness}. All args: $@\n",
                encoding="utf-8",
            )
            pdir2 = ws / ".kv_os" / "prompts"
            pdir2.mkdir(parents=True)
            (pdir2 / "bench.md").write_text("Benchmark $1 against $2 (args=$ARGUMENTS).", encoding="utf-8")

            tmpls = discover_prompt_templates(ws)
            self.assertIn("review", tmpls)
            self.assertIn("bench", tmpls)
            self.assertEqual(
                expand_prompt_template(tmpls["review"], "auth"),
                "Review module `auth` focusing on correctness. All args: auth",
            )

            adapter = _ScriptedAdapter(lambda *_: _simple_text_events("ok"), native_kv=False)
            rt = KVOSRuntime(ws, adapter, no_context_files=True)
            try:
                res = rt.handle_slash_command('/review auth "race condition" extra')
                self.assertTrue(res["ok"])
                self.assertEqual(res["template"], "review")
                self.assertEqual(
                    res["expanded_prompt"],
                    "Review module `auth` focusing on race condition. All args: auth race condition extra",
                )
                res2 = rt.handle_slash_command("/bench helios vllm")
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["expanded_prompt"], "Benchmark helios against vllm (args=helios vllm).")
            finally:
                rt.close()


class TestSprintU1NativeProvidersAndModelHotSwap(unittest.TestCase):
    def test_anthropic_adapter_payload_cache_control_tools_and_sse(self) -> None:
        ant = AnthropicAdapter(api_key="sk-ant-test", default_model="claude-sonnet-4-5")
        cap = ant.capability()
        self.assertEqual(cap.tier, BackendTier.TEXT_API)
        self.assertTrue(cap.supports_prefix_cache_control)
        self.assertEqual(cap.default_max_tokens, 64_000)  # the most that this model allows

        headers = ant.build_headers()
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["x-api-key"], "sk-ant-test")

        msgs = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "T0 immutable anchor", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "L3 append-only ledger", "cache_control": {"type": "ephemeral"}},
                ],
            },
            {"role": "user", "content": "Inspect bug in router.py"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a workspace file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            }
        ]
        payload = ant.build_messages_payload("claude-sonnet-4-5", msgs, tools=tools)
        self.assertEqual(payload["max_tokens"], 64_000)
        self.assertEqual(payload["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(payload["system"][0]["text"], "T0 immutable anchor")
        self.assertEqual(payload["tools"][0]["name"], "read")
        self.assertIn("input_schema", payload["tools"][0])
        self.assertEqual(payload["tools"][0]["input_schema"]["required"], ["path"])

        # Standing order 64k floor enforced when caller requests smaller cap
        clamped = ant.build_messages_payload("claude-sonnet-5-6", [{"role": "system", "content": "Plain sys"}, {"role": "user", "content": "hi"}], max_tokens=1024)
        self.assertEqual(clamped["max_tokens"], MIN_THINKING_MAX_TOKENS)
        # Plain string system prompt still gets automatic cache_control on t0!
        self.assertEqual(clamped["system"][0]["cache_control"], {"type": "ephemeral"})

        # Genuine Anthropic SSE stream parsing (thinking + text + tool_use input_json_delta)
        sse_lines = [
            'event: message_start',
            'data: {"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":96,"cache_creation_input_tokens":24}}}',
            'event: content_block_start',
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Checking router..."}}',
            'data: {"type":"content_block_stop","index":0}',
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading file now."}}',
            'data: {"type":"content_block_stop","index":1}',
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01","name":"read","input":{}}}',
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":"}}',
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\\"router.py\\"}"}}',
            'data: {"type":"content_block_stop","index":2}',
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}',
            'data: {"type":"message_stop"}',
        ]
        events = list(ant.parse_sse_lines(sse_lines, max_tokens=DEFAULT_THINKING_MAX_TOKENS))
        thinks = [e for e in events if e.get("type") == "think"]
        contents = [e for e in events if e.get("type") == "content"]
        tcs = [e for e in events if e.get("type") == "tool_calls"]
        done = next(e for e in events if e.get("type") == "done")

        self.assertEqual(thinks[0]["delta"], "Checking router...")
        self.assertEqual(contents[0]["delta"], "Reading file now.")
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["tool_calls"][0]["name"], "read")
        self.assertEqual(tcs[0]["tool_calls"][0]["arguments"], {"path": "router.py"})
        self.assertEqual(done["prompt_tokens"], 120)
        self.assertEqual(done["completion_tokens"], 42)
        self.assertEqual(done["cache_read_input_tokens"], 96)
        self.assertEqual(done["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

    def test_gemini_adapter_payload_and_response_parser(self) -> None:
        gem = GeminiAdapter(api_key="gem-test-key", default_model="gemini-2.5-pro")
        cap = gem.capability()
        self.assertEqual(cap.tier, BackendTier.TEXT_API)
        self.assertEqual(cap.default_max_tokens, 65_536)  # the most that Gemini allows

        msgs = [
            {"role": "system", "content": "Immutable T0 system instruction"},
            {"role": "user", "content": "Check tests"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                },
            }
        ]
        payload = gem.build_generate_payload("gemini-2.5-pro", msgs, tools=tools)
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "Immutable T0 system instruction")
        self.assertEqual(payload["contents"][0]["role"], "user")
        self.assertEqual(payload["tools"][0]["functionDeclarations"][0]["name"], "bash")
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 65_536)

        # Standing order 64k floor enforced
        clamped = gem.build_generate_payload("gemini-2.5-pro", msgs, max_tokens=2048)
        self.assertEqual(clamped["generationConfig"]["maxOutputTokens"], MIN_THINKING_MAX_TOKENS)

        # Response + functionCall parsing
        raw_resp = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "Plan test run."},
                            {"text": "Running pytest."},
                            {"functionCall": {"name": "bash", "args": {"command": "pytest -q"}}},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 88,
                "candidatesTokenCount": 31,
                "thoughtsTokenCount": 11,
            },
        }
        events = list(gem.parse_generate_response(raw_resp, max_tokens=DEFAULT_THINKING_MAX_TOKENS))
        self.assertEqual(next(e for e in events if e["type"] == "think")["delta"], "Plan test run.")
        self.assertEqual(next(e for e in events if e["type"] == "content")["delta"], "Running pytest.")
        tc_ev = next(e for e in events if e["type"] == "tool_calls")
        self.assertEqual(tc_ev["tool_calls"][0]["name"], "bash")
        self.assertEqual(tc_ev["tool_calls"][0]["arguments"], {"command": "pytest -q"})
        done = next(e for e in events if e["type"] == "done")
        self.assertEqual(done["prompt_tokens"], 88)
        self.assertEqual(done["completion_tokens"], 31)
        self.assertEqual(done["think_tokens"], 11)
        self.assertEqual(done["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

    def test_factory_and_mid_session_model_hotswap_preserves_state_and_wal_span(self) -> None:
        # Factory checks across all 5 providers
        self.assertIsInstance(create_adapter_from_spec("helios/qwen4-35b"), HeliosAdapter)
        self.assertIsInstance(create_adapter_from_spec("openai/gpt-4.1", api_key="k1"), OpenAIFallbackAdapter)
        self.assertIsInstance(create_adapter_from_spec("anthropic/claude-sonnet-4-5", api_key="k2"), AnthropicAdapter)
        self.assertIsInstance(create_adapter_from_spec("gemini/gemini-2.5-pro", api_key="k3"), GeminiAdapter)
        self.assertIsInstance(create_adapter_from_spec("llama_cpp/qwen4"), LlamaCppAdapter)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            kv_adapter = _ScriptedAdapter(lambda *_: _simple_text_events("Initial KV turn"), native_kv=True)
            rt = KVOSRuntime(ws, kv_adapter, no_context_files=True)
            try:
                self.assertEqual(rt.tier, BackendTier.KV_NATIVE)
                # Populate SessionTree + .kvcore + 02_episodic
                list(rt.run_agent_loop("Seed session turn"))
                rt.set_l3_concept_map("# Concept Map\n- router: handles routing")
                rt.record_scar(attempt="naive retry", obstruction="timeout", pivot="exponential backoff")

                before_head = rt.session_tree.head_id
                before_nodes = len(rt.session_tree.nodes)
                before_sha = rt.memory_core.compute_core_sha256()

                # Hot-swap via /model slash command to native Anthropic
                res_ant = rt.handle_slash_command("/model anthropic/claude-sonnet-4-5")
                self.assertTrue(res_ant["ok"])
                self.assertIsInstance(rt.adapter, AnthropicAdapter)
                self.assertEqual(rt.tier, BackendTier.TEXT_API)
                self.assertTrue(res_ant["core_preserved"])
                self.assertTrue(res_ant["history_preserved"])
                self.assertTrue(res_ant["session_preserved"])
                self.assertEqual(rt.session_tree.head_id, before_head)
                self.assertEqual(len(rt.session_tree.nodes), before_nodes)
                self.assertEqual(rt.memory_core.compute_core_sha256(), before_sha)
                self.assertIn("handles routing", rt._l3_concept_map)
                self.assertEqual(len(rt._scars), 1)

                # Hot-swap directly via switch_model to native Gemini
                res_gem = rt.switch_model("gemini/gemini-2.5-pro")
                self.assertTrue(res_gem["ok"])
                self.assertIsInstance(rt.adapter, GeminiAdapter)
                self.assertEqual(rt.tier, BackendTier.TEXT_API)
                self.assertEqual(rt.session_tree.head_id, before_head)
                self.assertEqual(rt.memory_core.compute_core_sha256(), before_sha)

                # Verify TimeMachine WAL recorded model_switch spans!
                assert rt.time_machine is not None
                timeline = rt.time_machine.get_timeline(rt._tm_thread_id)
                spans = timeline.get("spans") or []
                switch_spans = [s for s in spans if s.get("kind") == "model_switch"]
                self.assertGreaterEqual(len(switch_spans), 2)
                self.assertEqual(switch_spans[0]["attributes"]["old_tier"], "kv_native")
                self.assertEqual(switch_spans[0]["attributes"]["new_tier"], "text_api")
                self.assertEqual(switch_spans[0]["attributes"]["new_adapter"], "anthropic")
                self.assertEqual(switch_spans[1]["attributes"]["new_adapter"], "gemini")
            finally:
                rt.close()


if __name__ == "__main__":
    unittest.main()
