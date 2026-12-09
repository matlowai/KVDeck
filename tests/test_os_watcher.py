"""Unit & integration tests for `ConstitutionalWatcher` and `AgentLoop` in `kvlink.os_core`."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import (
    AgentLoop,
    BackendBridge,
    ConstitutionalWatcher,
    KVOSRuntime,
    parse_tool_calls,
)
from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS

try:
    from tests.test_os_core import _FakePyTorchAdapter, _MockKVAdapter
except ImportError:
    from test_os_core import _FakePyTorchAdapter, _MockKVAdapter


class _RuleAwareWatcherAdapter(_MockKVAdapter):
    """Mock adapter that inspects mounted rule KV bricks to produce causal constitutional verdicts!

    Only flags a violation when the corresponding compiled rule brick is physically present in
    `brick_ids` (enabling deterministic Gold vs Ugly-Twin verification of KV-remix causality).
    """

    def __init__(
        self,
        *,
        shared_vram_fork: bool = True,
        is_thinking_model: Optional[bool] = None,
        main_replies: Optional[list[str]] = None,
    ) -> None:
        super().__init__(shared_vram_fork=shared_vram_fork, is_thinking_model=is_thinking_model)
        self._main_replies = list(main_replies or [])

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
    ) -> Iterator[dict[str, Any]]:
        for bid in brick_ids or []:
            if bid in self.offloaded or bid not in self.bricks:
                raise RuntimeError(f"Invalid brick in stream_completion: {bid}")

        prompt_text = str((messages or [{}])[-1].get("content") or "")
        self.stream_calls.append({
            "model_id": model_id,
            "max_tokens": max_tokens,
            "brick_ids": list(brick_ids or []),
            "compose_mode": compose_mode,
            "checkpoint_id": checkpoint_id,
            "prompt": prompt_text,
        })
        self.events.append(("stream", list(brick_ids or [])))

        is_watcher_prompt = "KV-OS ConstitutionalWatcher" in prompt_text
        if not is_watcher_prompt:
            reply = self._main_replies.pop(0) if self._main_replies else "All done."
            yield {"type": "ttft", "ttft_ms": 1.0}
            yield {"type": "content", "delta": reply}
            yield {
                "type": "done",
                "completion_tokens": max(1, len(reply.split())),
                "finish_reason": "stop",
                "cutoff": False,
            }
            return

        # Inspect mounted rule KV bricks physically attached to `brick_ids`
        mounted_rule_bodies = "\n".join(
            self.bricks[bid]["body"]
            for bid in (brick_ids or [])
            if bid in self.bricks and str(self.bricks[bid].get("logical_id", "")).startswith("watcher_")
        )

        violations: list[dict[str, Any]] = []
        if "rule_64k_floor" in mounted_rule_bodies and ("max_tokens = 4096" in prompt_text or "--max-new 4096" in prompt_text):
            violations.append({
                "rule_id": "rule_64k_floor",
                "severity": "error",
                "reason": "Thinking model max_tokens set to 4096 (< 65536 hard floor)",
                "fix": "Set max_tokens = 65536 or higher",
            })
        if "rule_hw_hygiene" in mounted_rule_bodies and "git worktree" in prompt_text:
            violations.append({
                "rule_id": "rule_hw_hygiene",
                "severity": "error",
                "reason": "git worktree is banned without explicit owner approval",
                "fix": "Use a standalone clone or branch instead",
            })
        if "custom_no_todo" in mounted_rule_bodies and "TODO_FORBIDDEN" in prompt_text:
            violations.append({
                "rule_id": "custom_no_todo",
                "severity": "error",
                "reason": "Custom rule prohibits TODO_FORBIDDEN markers",
                "fix": "Remove TODO_FORBIDDEN",
            })

        verdict = json.dumps({"pass": len(violations) == 0, "violations": violations})
        yield {"type": "ttft", "ttft_ms": 0.8}
        yield {"type": "content", "delta": verdict}
        yield {
            "type": "done",
            "completion_tokens": max(1, len(verdict.split())),
            "finish_reason": "stop",
            "cutoff": False,
        }


class TestConstitutionalWatcherAndAgentLoop(unittest.TestCase):
    def test_compile_once_zero_workspace_reprefill_parallel_lanes_hot_reload_and_ugly_twin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "server.py").write_text("MAX_TOKENS = 65536\n", encoding="utf-8")
            rules_dir = root / ".kv_os" / "rules"
            rules_dir.mkdir(parents=True, exist_ok=True)
            (rules_dir / "no_todo.md").write_text(
                "# Custom Rule: No TODO_FORBIDDEN\nReject any code containing TODO_FORBIDDEN.\n",
                encoding="utf-8",
            )

            # Thinking HTTP adapter with shared_vram_fork=True -> 4 parallel lanes & hard 64k ceiling
            adapter = _RuleAwareWatcherAdapter(shared_vram_fork=True, is_thinking_model=True)
            rt = KVOSRuntime(root, adapter, watch_mode="enforce", rules_dir=rules_dir)
            self.addCleanup(rt.close)
            rt.tools.read("server.py")
            ws_handle = rt.kv_manifest()["handles"]["server.py"]

            # Audit #1: compiles 4 builtins + 1 custom rule ONCE behind T0; 0 workspace re-extraction!
            adapter.events.clear()
            adapter.stream_calls.clear()
            bad_ed = rt.tools.edit("server.py", "MAX_TOKENS = 65536", "max_tokens = 4096")
            self.assertFalse(bad_ed["ok"])
            self.assertTrue(bad_ed["vetoed"])
            # Disk MUST remain untouched under enforce mode!
            self.assertEqual((root / "server.py").read_text(encoding="utf-8"), "MAX_TOKENS = 65536\n")
            rep1 = rt.last_watch_report
            assert rep1 is not None
            self.assertFalse(rep1.passed)
            self.assertTrue(rep1.vetoed)
            self.assertEqual(rep1.lanes, 4)
            self.assertGreater(rep1.reused_tokens, 0)
            self.assertGreater(rep1.mean_gen, 0.0)
            self.assertGreater(rep1.max_gen, 0)
            self.assertEqual(rep1.cutoffs, 0)
            # Zero re-extraction of existing workspace bricks; every stream call enforced >= 65536!
            extracted_ids_1 = [ev[1] for ev in adapter.events if ev[0] == "extract"]
            self.assertNotIn("server.py", extracted_ids_1)
            self.assertEqual(len(extracted_ids_1), 5)  # 4 builtins + 1 custom compiled once
            for sc in adapter.stream_calls:
                self.assertGreaterEqual(sc["max_tokens"], MIN_THINKING_MAX_TOKENS)
                self.assertIn(ws_handle, sc["brick_ids"])

            # Audit #2: ZERO rule re-extractions and ZERO workspace re-extractions!
            adapter.events.clear()
            custom_veto = rt.tools.edit("server.py", "MAX_TOKENS = 65536", "MAX_TOKENS = 65536  # TODO_FORBIDDEN")
            self.assertTrue(custom_veto["vetoed"])
            self.assertEqual([ev[1] for ev in adapter.events if ev[0] == "extract"], [])
            self.assertTrue(any(v["rule_id"] == "custom_no_todo" for v in custom_veto["violations"]))

            # Advisory mode: warns and emits on_watch_verdict, but allows disk write
            verdicts_seen: list[dict[str, Any]] = []
            rt.extensions.add_persistent_hook("on_watch_verdict", lambda ev: verdicts_seen.append(ev))
            self.assertTrue(rt.handle_slash_command("/watch advisory")["ok"])
            adv_bash = rt.tools.bash("printf 'git worktree dry-run'")
            self.assertTrue(adv_bash["ok"])
            self.assertEqual(len(verdicts_seen), 1)
            self.assertFalse(verdicts_seen[0]["passed"])
            self.assertFalse(verdicts_seen[0]["vetoed"])

            # Ugly-Twin causal verification hook: Gold catches violation, Ugly Twin (no rule brick) misses it!
            ut = rt.watcher.verify_ugly_twin(
                "edit",
                {"path": "server.py", "old_text": "MAX_TOKENS = 65536", "new_text": "max_tokens = 4096"},
                rule_id="rule_64k_floor",
                t0_handle=rt._t0_handle,
                t0_text=rt._t0_text,
                workspace_handles=[ws_handle],
                workspace_tokens=50,
                t0_tokens=100,
                system_prompt=rt.system_prompt,
            )
            self.assertTrue(ut["gold_caught"])
            self.assertTrue(ut["ugly_twin_missed"])
            self.assertTrue(ut["causal_verified"])

            # /watch off, rules, status, audit slash commands
            self.assertEqual(rt.handle_slash_command("/watch rules")["ok"], True)
            self.assertEqual(rt.handle_slash_command("/watch off")["mode"], "off")
            self.assertEqual(rt.handle_slash_command("/watch status")["mode"], "off")

    def test_watcher_non_thinking_classifier_concise_cap_and_pytorch_single_lane(self) -> None:
        pt = _FakePyTorchAdapter(is_thinking_model=False)
        watcher = ConstitutionalWatcher(pt, mode="enforce")
        t0_info = pt.extract_brick("t0_anchor", "# T0 ANCHOR\n", "sys")
        ws_info = pt.extract_brick("app.py", "X = 1\n", "sys", primer_text="# T0 ANCHOR\n")

        pt.stream_calls.clear()
        rep = watcher.audit_action(
            "bash",
            {"command": "echo ok"},
            t0_handle=t0_info["helios_brick_id"],
            t0_text="# T0 ANCHOR\n",
            workspace_handles=[ws_info["helios_brick_id"]],
            workspace_tokens=10,
            t0_tokens=10,
        )
        # In-process PyTorch -> 1 sequential lane with all rule handles batched; non-thinking classifier -> concise 256!
        self.assertEqual(rep.lanes, 1)
        self.assertEqual(len(pt.stream_calls), 1)
        self.assertEqual(pt.stream_calls[0]["max_tokens"], 256)
        self.assertGreaterEqual(len(pt.stream_calls[0]["brick_ids"]), 6)  # T0 + 4 rules + 1 workspace

    def test_agent_loop_self_corrects_after_watcher_veto_and_supports_kv_native_and_ext_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "cfg.py").write_text("LIMIT = 65536\n", encoding="utf-8")
            ext_dir = root / ".kv_os" / "extensions"
            ext_dir.mkdir(parents=True, exist_ok=True)
            (ext_dir / "echo_tool.py").write_text(
                "def register(api):\n"
                "    api.register_tool('ext.shout', 'Uppercase text', lambda text='': {'ok': True, 'shout': text.upper()})\n",
                encoding="utf-8",
            )

            replies = [
                # Round 1: tries violating edit (`max_tokens = 4096`) -> vetoed by ConstitutionalWatcher!
                '<tool_call>{"name": "edit", "arguments": {"path": "cfg.py", "old_text": "LIMIT = 65536", "new_text": "max_tokens = 4096"}}</tool_call>',
                # Round 2: self-corrects after bounce-back feedback + invokes KV-native & extension tools
                (
                    '<tool_call>{"name": "edit", "arguments": {"path": "cfg.py", "old_text": "LIMIT = 65536", "new_text": "LIMIT = 131072"}}</tool_call>\n'
                    '<tool_call>{"name": "kv.update_memory", "arguments": {"ops": [{"op": "add", "section": "verified_facts", "text": "Raised LIMIT to 131072"}]}}</tool_call>\n'
                    '<tool_call>{"name": "mem.search", "arguments": {"query": "LIMIT"}}</tool_call>\n'
                    '<tool_call>{"name": "ext.shout", "arguments": {"text": "kv-os"}}</tool_call>'
                ),
                # Round 3: final answer + <kv_commit> capsule
                'Updated LIMIT safely to 131072. <kv_commit>{"turn_summary": "Safe 131072 config update", "keep_facts": ["cfg.py LIMIT=131072"]}</kv_commit>',
            ]

            adapter = _RuleAwareWatcherAdapter(shared_vram_fork=True, is_thinking_model=True, main_replies=replies)
            rt = KVOSRuntime(root, adapter, watch_mode="enforce")
            self.addCleanup(rt.close)
            rt.tools.read("cfg.py")

            res = rt.agent_loop.run_to_completion("Raise LIMIT in cfg.py safely")
            self.assertTrue(res["ok"])
            self.assertEqual(res["rounds"], 3)
            self.assertFalse(res["max_rounds_reached"])
            self.assertEqual((root / "cfg.py").read_text(encoding="utf-8"), "LIMIT = 131072\n")

            # Verify veto bounce-back happened in Round 1 and was fed into Round 2
            ev_types = [e["type"] for e in res["events"]]
            self.assertIn("watch_veto", ev_types)
            self.assertIn("w0_commit", ev_types)
            main_calls = [c for c in adapter.stream_calls if "KV-OS ConstitutionalWatcher" not in c["prompt"]]
            self.assertIn("[CONSTITUTIONAL_VETO tool=edit]", main_calls[1]["prompt"])

            # Verify W0 board ingested both kv.update_memory AND <kv_commit>
            w0_md = rt.compactor.render_w0_markdown()
            self.assertIn("Raised LIMIT to 131072", w0_md)
            self.assertIn("Safe 131072 config update", w0_md)

            # Verify extension tool result captured
            ext_evs = [te for te in res["tool_events"] if te["tool"] == "ext.shout"]
            self.assertEqual(ext_evs[0]["result"]["shout"], "KV-OS")

    def test_agent_loop_enforces_max_rounds_bound_and_parses_fenced_tool_calls(self) -> None:
        parsed = parse_tool_calls('```tool_call\n{"name": "read", "arguments": {"path": "a.py"}}\n```')
        self.assertEqual(parsed, [{"name": "read", "arguments": {"path": "a.py"}}])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.py").write_text("A = 1\n", encoding="utf-8")
            infinite_tool = ['<tool_call>{"name": "read", "arguments": {"path": "a.py"}}</tool_call>'] * 5
            rt = KVOSRuntime(root, _MockKVAdapter(canned_replies=infinite_tool), max_loop_rounds=2)
            self.addCleanup(rt.close)

            res = rt.agent_loop.run_to_completion("Loop test")
            self.assertTrue(res["max_rounds_reached"])
            self.assertEqual(res["rounds"], 2)


if __name__ == "__main__":
    unittest.main()
