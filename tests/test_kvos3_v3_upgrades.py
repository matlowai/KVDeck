"""Regression tests for KV-OS v3 upgrades synced onto KVLink dev:

1. Hardened `FootprintMemoizedTestRunner` (`sys.addaudithook` fixture reads, transitive
   module-constant imports, `trust_edited_set=True` fast path, `/switch` rollback).
2. Wave 1-B `flag_only=True` Channel 2 Lock + Wave 1-D Locked 3-Regime Production Matrix
   (`route_hotswap_regime`) + `extract_changed_ast_signature`.
3. Wave 1-A `A3_new_notice_sig` in `CodingToolbox` (edit_file & bash rescan) + Law #15
   `t0_anchor` hygiene + Semantic Channel 3 `run_command` superseding in `KVOSPolicy`.
4. Client-side `#376` Bug #2 `decay_blend` guard (`naive_last` for <=2 bricks, `decay_blend`
   for >=3) across `backend_bridge`, `HeliosAdapter`, `LlamaCppAdapter`, `StudioKernel`,
   and `KVOSPolicy`, plus `#376` Bug #1 `tail_exceeds_bricks` visibility.
5. Smoke tests for `PiKVOSv3Orchestrator`, `ContentAddressedWorkspaceManager`, and
   `shadow_flywheel_logger` (`fit_residual_propagation_policy` + `assert_orithra_fold_guardrails`).
"""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kvlink.os_core import (
    FootprintMemoizedTestRunner,
    KernelChannel2Board,
    PiKVOSv3Orchestrator,
    ShadowTransitionEvent,
    assert_orithra_fold_guardrails,
    choose_policy_action,
    extract_changed_ast_signature,
    fit_residual_propagation_policy,
    route_hotswap_regime,
    select_compose_mode,
    semantic_probe_key,
)
from kvlink.os_core.coherency_kernel import AgentReaderState, KVOSv3CoherencyKernel
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import CodingAgentRunner, KVOSPolicy, TAIL_COMPACT_HIGH_WATER
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter


class _MockBrickAdapter:
    """Lightweight deterministic mock adapter supporting inline brick_ids for unit tests."""

    name = "mock_helios"
    adapter_name = "mock_helios"
    supports_kv_bricks = True
    supports_brick_ids = True

    def __init__(self) -> None:
        self.model_id = "MOCK-QWEN4-35B"
        self.mount_calls: list[dict[str, Any]] = []
        self._counter = 0

    def health(self) -> dict[str, Any]:
        return {"live": True, "ok": True, "adapter": self.adapter_name, "model_id": self.model_id, "models": [self.model_id]}

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: str = "",
        model_id: str = "default",
    ) -> dict[str, Any]:
        self._counter += 1
        tok = max(64, len(body_text) // 4)
        return {
            "ok": True,
            "brick_id": brick_id,
            "helios_brick_id": f"h_{brick_id}_{self._counter}",
            "tokens": tok,
            "n_tokens": tok,
            "pages": max(1, (tok + 63) // 64),
            "extract_ms": 1.2,
        }

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        self.mount_calls.append({"brick_ids": list(brick_ids), "compose_mode": compose_mode, "gamma": gamma})
        return {
            "ok": True,
            "checkpoint_id": f"ckpt_{len(self.mount_calls)}",
            "compose_ms": 0.8,
            "compose_mode": compose_mode,
            "total_tokens": len(brick_ids) * 128,
            "total_pages": len(brick_ids) * 2,
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        return {"ok": True, "brick_id": brick_id}

    def vram_map(self) -> dict[str, Any]:
        return {"bricks": [], "total_pages": 0}

    def stream_completion(self, **kwargs: Any):
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "completion_tokens": 1, "finish_reason": "stop"}


class TestHardenedFootprintMemoizer(unittest.TestCase):
    def test_audit_hook_fixture_and_constant_import_and_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "config.json").write_text(json.dumps({"threshold": 10}), encoding="utf-8")
            (root / "const_mod_kvos3_test.py").write_text("MAGIC_LIMIT = 10\n", encoding="utf-8")
            (root / "worker_mod_kvos3_test.py").write_text(
                "import json\n"
                "from pathlib import Path\n"
                "import const_mod_kvos3_test\n"
                "def compute_score(cfg_path: Path) -> int:\n"
                "    data = json.loads(cfg_path.read_text(encoding='utf-8'))\n"
                "    return int(data['threshold']) + const_mod_kvos3_test.MAGIC_LIMIT\n",
                encoding="utf-8",
            )
            (root / "unrelated.py").write_text("X = 1\n", encoding="utf-8")

            sys.path.insert(0, str(root))
            try:
                import const_mod_kvos3_test  # type: ignore[import-not-found]
                import worker_mod_kvos3_test  # type: ignore[import-not-found]

                runner = FootprintMemoizedTestRunner(root)

                def _test_fn() -> None:
                    val = worker_mod_kvos3_test.compute_score(root / "config.json")
                    assert val == 20, f"got {val}"

                # 1. Cold run traces worker, config.json (audit hook!), and const_mod (constant ref scan!)
                r1 = runner.run_test("test_score", _test_fn)
                self.assertFalse(r1.cached)
                self.assertTrue(r1.passed)
                self.assertIn("config.json", r1.footprint_files)
                self.assertIn("const_mod_kvos3_test.py", r1.footprint_files)
                self.assertIn("worker_mod_kvos3_test.py", r1.footprint_files)

                # 2. Unrelated edit -> O(|footprint|) fast path hit with trust_edited_set=True
                r2 = runner.run_test("test_score", _test_fn, edited_files={"unrelated.py"}, trust_edited_set=True)
                self.assertTrue(r2.cached)
                self.assertEqual(runner.stats["fast_path_hits"], 1)

                # 3. Mutate JSON fixture -> MUST invalidate cache (zero false hits!)
                (root / "config.json").write_text(json.dumps({"threshold": 99}), encoding="utf-8")
                r3 = runner.run_test("test_score", _test_fn)
                self.assertFalse(r3.cached)
                self.assertFalse(r3.passed)

                # 4. /switch rollback to original config.json -> cache HIT restoring passing v1 record!
                (root / "config.json").write_text(json.dumps({"threshold": 10}), encoding="utf-8")
                r4 = runner.run_test("test_score", _test_fn)
                self.assertTrue(r4.cached)
                self.assertTrue(r4.passed)

                # 5. Mutate pure-constant module -> MUST invalidate cache!
                (root / "const_mod_kvos3_test.py").write_text("MAGIC_LIMIT = 42\n", encoding="utf-8")
                pycache = root / "__pycache__"
                if pycache.exists():
                    for pyc in pycache.glob("*.pyc"):
                        pyc.unlink()
                importlib.invalidate_caches()
                importlib.reload(const_mod_kvos3_test)
                importlib.reload(worker_mod_kvos3_test)
                r5 = runner.run_test("test_score", _test_fn)
                self.assertFalse(r5.cached)
                self.assertFalse(r5.passed)
            finally:
                sys.path.remove(str(root))
                for mname in ("const_mod_kvos3_test", "worker_mod_kvos3_test"):
                    sys.modules.pop(mname, None)


class TestWave1BCDCoherencyAndRegimeRouter(unittest.TestCase):
    def test_channel2_flag_only_default_bans_draft_shapes(self) -> None:
        board = KernelChannel2Board()
        board.publish_g2_locked_stub(
            agent_id="agent_fixer",
            symbol="auth.py::verify_token",
            signature="def verify_token(tok: str, *, strict: bool = True) -> dict",
            now_clock=1.0,
        )
        # Wave 1-B default: flag_only=True emits kernel flag only, never leaks draft signature
        rendered_default = board.render_canonical(now_clock=1.0)
        self.assertIn("sig_changed=yes", rendered_default)
        self.assertNotIn("def verify_token(", rendered_default)

        # Explicit flag_only=False surfaces locked contract stub
        rendered_stub = board.render_canonical(now_clock=1.0, flag_only=False)
        self.assertIn("def verify_token(", rendered_stub)

    def test_wave1d_locked_3_regime_matrix(self) -> None:
        # 1. Sterile cockpit fail-closed
        r_defer = route_hotswap_regime(read_flag=True, gen_tokens=500, thinking_open=False)
        self.assertEqual(r_defer["regime"], "DEFER_STERILE_COCKPIT")
        self.assertFalse(r_defer["inject_notice"])

        # 2. Unread or cosmetic -> SILENT_SWAP
        r_unread = route_hotswap_regime(read_flag=False, gen_tokens=4000, thinking_open=True)
        self.assertEqual(r_unread["regime"], "SILENT_SWAP")
        r_cosmetic = route_hotswap_regime(
            read_flag=True, gen_tokens=4000, behavioral_digest_changed=False, thinking_open=True
        )
        self.assertEqual(r_cosmetic["regime"], "SILENT_SWAP")

        # 3. Read + shallow (<1500t, <64k ctx) -> CANCEL_RESTART
        r_cancel = route_hotswap_regime(read_flag=True, gen_tokens=600, context_tokens=32000, thinking_open=True)
        self.assertEqual(r_cancel["regime"], "CANCEL_RESTART")
        self.assertEqual(r_cancel["excise_think_mode"], "rewind_to_prompt")

        # 4. Read + deep (>=1500t OR >=64k ctx) -> A3_new_notice_sig
        r_deep_gen = route_hotswap_regime(read_flag=True, gen_tokens=2400, context_tokens=32000, thinking_open=True)
        self.assertEqual(r_deep_gen["regime"], "A3_new_notice_sig")
        self.assertTrue(r_deep_gen["inject_notice"])

        r_deep_ctx = route_hotswap_regime(read_flag=True, gen_tokens=300, context_tokens=98304, thinking_open=True)
        self.assertEqual(r_deep_ctx["regime"], "A3_new_notice_sig")
        self.assertTrue(r_deep_ctx["inject_notice"])

    def test_extract_changed_ast_signature(self) -> None:
        src = (
            "def helper(x: int) -> int:\n"
            "    return x + 1\n\n"
            "async def verify_session(token: str, *, strict: bool = True) -> dict:\n"
            "    return {'ok': strict}\n"
        )
        sig = extract_changed_ast_signature(src, ["verify_session"])
        self.assertEqual(sig, "async def verify_session(token: str, *, strict: bool=True) -> dict")


class TestWave1AStudioAndPolicyIntegration(unittest.TestCase):
    def test_a3_notice_law15_hygiene_and_semantic_ch3_superseding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            (ws / "auth.py").write_text(
                "def check_auth(token: str) -> bool:\n"
                "    return token == 'v1'\n",
                encoding="utf-8",
            )
            (ws / "static_util.py").write_text(
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n",
                encoding="utf-8",
            )
            kernel = StudioKernel(workspace_root=ws, adapter=_MockBrickAdapter())
            toolbox = CodingToolbox(kernel, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
            policy = KVOSPolicy(kernel, toolbox.tool_specs(include_kv_tools=True))
            policy.start_request("Update check_auth to require tenant_id")

            # Read auth.py first so it enters last_read_hashes & mounts
            read_res = toolbox.execute("read_file", {"path": "auth.py"})
            self.assertTrue(read_res["ok"])
            policy.record_tool_outcome({"name": "read_file", "arguments": {"path": "auth.py"}}, read_res)

            # Mutate auth.py via run_command (bash blindness rescan -> Wave 1-A A3_new_notice_sig!)
            cmd = (
                f"{sys.executable} -c \"from pathlib import Path; "
                "Path('auth.py').write_text('def check_auth(token: str, tenant_id: str) -> bool:\\n    return bool(token and tenant_id)\\n')\""
            )
            cmd_res = toolbox.execute("run_command", {"command": cmd})
            self.assertTrue(cmd_res["ok"])
            notices = (cmd_res.get("rescan") or {}).get("notices") or []
            self.assertTrue(notices, "Expected Wave 1-A A3_new_notice_sig notice on bash mutation")
            self.assertIn("def check_auth(token: str, tenant_id: str) -> bool", notices[0])
            self.assertNotIn("<kv_update>", notices[0])

            policy.record_tool_outcome({"name": "run_command", "arguments": {"command": cmd}}, cmd_res)
            self.assertIn("auth.py", policy.mutable_paths)
            self.assertTrue(policy.mutation_notices)

            # Compose surfaces the declarative A3 notice
            req1 = policy.compose()
            user_prompt = req1.messages[-1]["content"]
            self.assertIn("def check_auth(token: str, tenant_id: str) -> bool", user_prompt)

            # Law #15 Addendum: render_safe_t0_manifest omits volatile symbol outlines for mutable_paths
            manifest = policy.render_safe_t0_manifest(
                ["auth.py", "static_util.py"],
                outlines={"auth.py": "check_auth(token)", "static_util.py": "add(a, b)"},
            )
            self.assertIn("static_util.py: add(a, b)", manifest)
            self.assertNotIn("check_auth(token)", manifest)
            self.assertIn("auth.py (mutable", manifest)

            # Edit via edit_file also returns exact AST new_signature & a3_notice
            edit_res = toolbox.execute(
                "edit_file",
                {
                    "path": "auth.py",
                    "old_text": "def check_auth(token: str, tenant_id: str) -> bool:",
                    "new_text": "def check_auth(token: str, tenant_id: str, *, strict: bool = True) -> bool:",
                },
            )
            self.assertTrue(edit_res["ok"])
            self.assertIn("strict: bool", str(edit_res.get("new_signature") or ""))
            self.assertIn("strict: bool", str(edit_res.get("a3_notice") or ""))

            # Semantic Channel 3: equivalent pytest commands collapse to ONE superseding key!
            self.assertEqual(semantic_probe_key("pytest -q tests/test_auth.py"), ("pytest", "tests/test_auth.py"))
            self.assertEqual(
                semantic_probe_key("cd /repo && python3 -m pytest -vv tests/test_auth.py"),
                ("pytest", "tests/test_auth.py"),
            )
            policy.command_t3_outputs.clear()
            policy.record_tool_outcome(
                {"name": "run_command", "arguments": {"command": "pytest -q tests/test_auth.py"}},
                {"ok": False, "raw_text": "FAIL v1", "summary": "fail"},
            )
            policy.record_tool_outcome(
                {"name": "run_command", "arguments": {"command": "python3 -m pytest -vv tests/test_auth.py"}},
                {"ok": True, "raw_text": "PASS v2", "summary": "pass"},
            )
            self.assertEqual(list(policy.command_t3_outputs.keys()), ["pytest:tests/test_auth.py"])
            self.assertEqual(policy.command_t3_outputs["pytest:tests/test_auth.py"], "PASS v2")

            # Re-reading auth.py clears resolved mutation_notices
            read_res2 = toolbox.execute("read_file", {"path": "auth.py"})
            policy.record_tool_outcome({"name": "read_file", "arguments": {"path": "auth.py"}}, read_res2)
            self.assertEqual(policy.mutation_notices, {})

            # Policy hotswap router delegation matches locked matrix
            h = policy.choose_hotswap_action(read_flag=True, gen_tokens=2000, thinking_open=True)
            self.assertEqual(h["regime"], "A3_new_notice_sig")


class TestCrateRepackingAndHBusStability(unittest.TestCase):
    def test_tail_limit_is_per_session_and_reserves_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = StudioKernel(root, adapter=_MockBrickAdapter(), state_dir=root / "state")
            matched = CodingAgentRunner(kernel)
            self.assertEqual(matched.max_tokens, 262144)
            self.assertEqual(CodingAgentRunner(kernel, max_tokens=65536).max_tokens, 65536)
            self.assertEqual(matched.policy.compact_scope, "prompt")
            self.assertEqual(matched.policy.compact_high_water, 180224)
            self.assertFalse(matched.policy.checkpoint_due(180224, 49000))
            self.assertTrue(matched.policy.checkpoint_due(180225, 49000))
            default = CodingAgentRunner(kernel, compact_scope="tail", compact_high_water=48000)
            large = CodingAgentRunner(kernel, n_ctx=524288, max_tokens=65536, compact_scope="tail", compact_high_water=300000)
            self.assertFalse(large.policy.checkpoint_due(365536, 300000))
            self.assertTrue(large.policy.checkpoint_due(365537, 300001))
            self.assertEqual(default.policy.compact_high_water, 48000)
            self.assertEqual(large.policy.compact_high_water, 300000)
            for bad in (0, -1, True, 1.5, "48000", 131072, 300000):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    CodingAgentRunner(kernel, n_ctx=196608, compact_high_water=bad)
            for runner in (default, large):
                p = runner.policy
                for i in range(6):
                    p.session_tail.extend([
                        {"role": "assistant", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]},
                        {"role": "tool", "content": "x" * (200000 if i == 0 else 800)},
                    ])
                p._compact_older_tail_turns(force=False)
            self.assertEqual(len(default.policy.session_tail), 8)
            self.assertEqual(len(large.policy.session_tail), 12)

    def test_prompt_checkpoint_uses_composed_estimate_and_counts_once(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k = StudioKernel(root, adapter=_MockBrickAdapter(), state_dir=root / "state")
            runner = CodingAgentRunner(k, max_rounds=2)
            p = runner.policy
            original = p.compose
            emitted = []
            def compose():
                req = original()
                if len(emitted) == 1:
                    p.cumulative_prompt_tokens += 180225 - req.prompt_tokens
                    req.prompt_tokens = 180225
                emitted.append(req.prompt_tokens)
                return req

            def stream(**kwargs):
                text = '<tool_call>{"name":"list_files","arguments":{}}</tool_call>' if len(emitted) == 1 else "OK"
                yield {"type": "content", "delta": text}
                yield {"type": "done", "completion_tokens": 10, "finish_reason": "stop"}

            with patch.object(p, "compose", side_effect=compose), patch.object(k.adapter, "stream_completion", stream):
                events = list(runner.run("Check"))
            checkpoints = [d for e, d in events if e == "context_relief" and "trigger_prompt_tokens" in d]
            self.assertEqual([d["trigger_prompt_tokens"] for d in checkpoints], [180225])
            self.assertEqual(len(emitted), 3)
            self.assertEqual(p.cumulative_prompt_tokens, emitted[0] + emitted[2])
            self.assertTrue(events[-1][1]["ok"])

    def test_ab_tail_controls_reach_left_runner(self):
        from kvlink.studio.coding_ab import CodingABCoordinator
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k = StudioKernel(root, adapter=_MockBrickAdapter(), state_dir=root / "state")
            coord = CodingABCoordinator(k)
            self.addCleanup(coord.close)
            with self.assertRaises(ValueError):
                coord.configure({"left_controls": {"n_ctx": 196608, "compact_high_water": 300000}})
            for limit in (300000, 48000, 180224):
                scope = "prompt" if limit == 180224 else "tail"
                coord.configure({"left_controls": {"n_ctx": 524288, "compact_high_water": limit, "compact_scope": scope}})
                events = list(coord._run_left_lane("Check", max_rounds=1, max_tokens=65536))
                receipt = events[-1][1]
                self.assertEqual(receipt["n_ctx"], 524288)
                self.assertEqual(receipt["compact_high_water"], limit)
                self.assertEqual(receipt["compact_scope"], scope)
                self.assertEqual(receipt["max_tokens_floor"], 65536)

    def test_last_round_tool_is_incomplete_but_last_round_answer_is_complete(self):
        for tool in (False, True):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as tmp:
                adapter = _MockBrickAdapter()
                if tool:
                    def stream_completion(**kwargs):
                        yield {"type":"content", "delta":'<tool_call>{"name":"list_files","arguments":{}}</tool_call>'}
                        yield {"type":"done", "completion_tokens":10, "finish_reason":"stop"}
                    adapter.stream_completion = stream_completion
                ws = Path(tmp) / "workspace"
                ws.mkdir()
                kernel = StudioKernel(workspace_root=ws, adapter=adapter, state_dir=Path(tmp)/"state")
                events = list(CodingAgentRunner(kernel, mode="kv_os", max_rounds=1).run("Check"))
                self.assertEqual(events[-1][0], "done")
                receipt = events[-1][1]
                self.assertEqual(receipt["ok"], not tool)
                self.assertEqual(receipt["max_rounds_reached"], tool)
                self.assertEqual(any(e == "tool_call" for e, _ in events), tool)

    def test_displaced_member_survives_repack_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve() / "workspace"
            ws.mkdir()
            first = ["src/c.js", "src/d.js"] + [f"docs/{i}.txt" for i in range(4)]
            second = ["src/a.js"] + [f"docs/{i}.txt" for i in range(4, 7)]
            source = {}
            for rel in first + second:
                text = rel + "\n" + "x" * (8900 if rel.startswith("src/") else 1200)
                (ws / rel).parent.mkdir(exist_ok=True)
                (ws / rel).write_text(text, encoding="utf-8")
                source[rel] = text
            kernel = StudioKernel(
                workspace_root=ws,
                adapter=_MockBrickAdapter(),
                state_dir=Path(tmp) / "state",
            )
            policy = KVOSPolicy(kernel, [])
            policy.start_request("Check active file coverage")
            expected = []
            for batch in (first, second):
                for rel in batch:
                    kernel.mount_file(rel, tier="T1")
                    policy._turn_borrows.add(rel)
                    expected.append(rel)
                # Adding a.js puts a.js + c.js over the target and leaves d.js alone.
                self.assertEqual(policy.pack_immutable_crates()["action"], "pack_crates")
                actual = []
                for brick in kernel.active_bricks:
                    if brick.get("kind") == "crate":
                        for rel in brick["members"]:
                            actual.append((rel, brick["member_contents"][rel]))
                    elif brick.get("file"):
                        actual.append((brick["file"], brick["content"]))
                self.assertCountEqual([rel for rel, _ in actual], expected)
                for rel, content in actual:
                    self.assertEqual(content, source[rel])

    def test_read_file_preserves_h_bus_order_and_append_only_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve() / "workspace"
            ws.mkdir()
            for name in ("src/a.js", "src/b.js", "src/c.js"):
                p = ws / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"export const {p.stem.upper()} = 1;\n" + ("// pad\n" * 160), encoding="utf-8")
            kernel = StudioKernel(workspace_root=ws, adapter=_MockBrickAdapter(), state_dir=Path(tmp) / "state")
            tb = CodingToolbox(kernel, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
            policy = KVOSPolicy(kernel, tb.tool_specs(include_kv_tools=True))
            policy.start_request("Inspect src files without thrashing H_bus")

            kernel.mount_file("src/a.js", tier="T1")
            kernel.mount_file("src/b.js", tier="T1")
            kernel.mount_file("src/c.js", tier="T2")
            order_before = [b.get("file") for b in kernel.active_bricks if b.get("file")]

            # Reading already-mounted T1 files must NOT promote them to T2 or shuffle active_bricks order!
            for rel in ("src/a.js", "src/b.js", "src/a.js"):
                cids = policy.record_assistant_turn("", [{"name": "read_file", "arguments": {"path": rel}}])
                rd = tb.read_file(path=rel)
                policy.record_tool_outcome({"name": "read_file", "arguments": {"path": rel}}, rd, tool_call_id=cids[0])
            order_after = [b.get("file") for b in kernel.active_bricks if b.get("file")]
            self.assertEqual(order_before, order_after)
            self.assertEqual(
                [b["file"] for b in kernel.active_bricks if b.get("tier") == "T2"],
                ["src/c.js"],
            )

            # Hysteresis: below TAIL_COMPACT_HIGH_WATER, session_tail stays append-only (0 folded notes!)
            self.assertLess(policy._estimate_session_tail_tokens(), TAIL_COMPACT_HIGH_WATER)
            self.assertEqual(policy._folded_step_notes, [])
            req1 = policy.compose()
            self.assertNotIn("EARLIER COMPLETED STEPS", req1.messages[1]["content"])

    def test_coherency_notice_names_read_hit_file_and_honest_tests_status(self) -> None:
        ck = KVOSv3CoherencyKernel(
            {
                "palette.py": "def color() -> str:\n    return 'red'\n",
                "sampler.py": "def sampler(x: int) -> int:\n    return x + 1\n",
            }
        )
        reader_ov = ck.spawn_overlay("reader_a")
        reader_ov.record_read("sampler.py", ck.oids["sampler.py"], symbols=["sampler"], gen_tok=40)
        reader = AgentReaderState(
            agent_id="reader_a",
            arch="pure_attn",
            snapshot_epoch=ck.epoch,
            thinking_open=True,
            gen_tokens=1800,
            mounted_paths={"palette.py", "sampler.py"},
            overlay=reader_ov,
        )
        writer_ov = ck.spawn_overlay("writer_b")
        # Writer edits palette.py FIRST and sampler.py SECOND, with NO test_gate_fn!
        writer_ov.write("palette.py", "def color(alpha: float) -> str:\n    return f'blue:{alpha}'\n")
        writer_ov.write("sampler.py", "def sampler(x: int, scale: float) -> float:\n    return x * scale\n")
        receipt = ck.promote_overlay(writer_ov, test_gate_fn=None)
        self.assertTrue(receipt["ok"])
        self.assertFalse(receipt["tests_verified"])

        route = ck.route_reader_refresh(reader, receipt)
        self.assertIn("sampler.py", route["notice"])
        self.assertNotIn("palette.py", route["notice"])
        self.assertIn("def sampler(x: int, scale: float) -> float", route["notice"])
        self.assertNotIn("tests pass", route["notice"])

    def _frozen_package(self, tmp):
        ws = Path(tmp) / "workspace"
        paths = [f"{pkg}/{letter}.js" for pkg in ("src", "util") for letter in "abc"]
        for rel in paths:
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(f"// {rel} OLD\n" + "// padding\n" * 140)
        k = StudioKernel(workspace_root=ws, adapter=_MockBrickAdapter(), state_dir=Path(tmp)/"state")
        tools = CodingToolbox(k, mode="kv_os", auto_approve_writes=True, defer_brick_refresh=True)
        p = KVOSPolicy(k, tools.tool_specs(include_kv_tools=True))
        p._freeze_h_bus_mid_turn = True
        p.start_request("Verify that checkpointed sources stay coherent")
        p._turn_touched_files.extend(paths)
        p.flush_dirty_bricks()
        self.assertTrue(p._find_mounted_file("src/a.js")[1])
        return ws, k, tools, p

    def test_checkpoint_updates_crate_member_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, k, tools, p = self._frozen_package(tmp)
            rel = "src/a.js"
            old_group = p._find_mounted_file(rel)[0]
            result = tools.edit_file(path=rel, old_text="OLD", new_text="NEW")
            self.assertTrue(result["ok"])
            p.record_tool_outcome({"name": "edit_file"}, result, tool_call_id="c1")
            self.assertIn("src/a.js OLD", old_group["content"])
            receipt = p.flush_dirty_bricks()
            active = [b for b in k.active_bricks if b.get("file") == rel or rel in b.get("members", ())]
            self.assertEqual(len(active), 1, receipt)
            self.assertIn("src/a.js NEW", active[0]["content"])
            self.assertNotIn("src/a.js OLD", str(k.active_bricks))
            self.assertIsNotNone(p._find_mounted_file("src/b.js")[0])
            self.assertTrue(k.sync_kv(skip_mount=True).get("fast_path_hit"))

    def test_published_growth_then_revert_restores_crate_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, k, _, policy = self._frozen_package(tmp)
            path = ws / "src/a.js"
            prior = path.read_text()

            def layout():
                return [(b["id"], b["content_hash"]) for b in k.active_bricks]

            initial = layout()
            for content in (prior * 10, prior):
                path.write_text(content)
                policy._dirty_files.add("src/a.js")
                policy.flush_dirty_bricks()
                self.assertEqual(policy._find_mounted_file("src/a.js")[1], content == prior)
            self.assertEqual(layout(), initial)

    def test_checkpoint_empty_and_deleted_members_leave_no_stale_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, k, tools, p = self._frozen_package(tmp)
            (ws / "src/a.js").write_text("")
            (ws / "src/b.js").unlink()
            p.record_tool_outcome({"name":"run_command"}, {
                "ok":True, "mutated_paths":["src/a.js", "src/b.js"],
                "rescan":{"deleted":["src/b.js"]},
            }, tool_call_id="c1")
            p.flush_dirty_bricks()
            self.assertNotIn("src/a.js OLD", str(k.active_bricks))
            self.assertIsNone(p._find_mounted_file("src/b.js")[0])
            self.assertIsNotNone(p._find_mounted_file("src/c.js")[0])

    def test_deferred_shell_edits_keep_bus_stable_then_promote_grown_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws, k, tools, p = self._frozen_package(tmp)
            before = tools._snapshot_stat()
            old_revision = k.bus_revision
            (ws/"src/a.js").write_text("// new version\n" * 1100)
            (ws/"src/b.js").unlink()
            rescan = tools._sync_external_mutations(before, tools._snapshot_stat())
            self.assertEqual(rescan["deleted"], ["src/b.js"])
            self.assertEqual(k.bus_revision, old_revision)
            self.assertTrue(k.sync_kv(skip_mount=True).get("fast_path_hit"))
            p.record_tool_outcome({"name":"run_command"}, {
                "ok":True, "rescan":rescan, "mutated_paths":["src/a.js","src/b.js"],
            }, tool_call_id="c1")
            p.flush_dirty_bricks()
            self.assertGreater(k.bus_revision, old_revision)
            new, packed, _ = p._find_mounted_file("src/a.js")
            self.assertFalse(packed)
            self.assertIn("new version", new["content"])
            self.assertIsNone(p._find_mounted_file("src/b.js")[0])
            self.assertIsNotNone(p._find_mounted_file("src/c.js")[0])

    def test_failed_checkpoint_does_not_acknowledge_pending_work(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            ws, k, tools, p = self._frozen_package(tmp)
            (ws/"src/a.js").write_text("// changed")
            p._dirty_files.add("src/a.js")
            with patch.object(k, "sync_kv", side_effect=RuntimeError("backend down")):
                with self.assertRaisesRegex(RuntimeError, "backend down"):
                    p.flush_dirty_bricks()
            self.assertIn("src/a.js", p._dirty_files)
            p.flush_dirty_bricks()
            self.assertFalse(p._dirty_files)
            self.assertIn("changed", p._find_mounted_file("src/a.js")[0]["content"])


    def test_sync_kv_fast_path_and_frozen_h_bus_checkpoint_flush(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve() / "workspace"
            ws.mkdir()
            for name in ("src/a.js", "src/b.js", "src/c.js"):
                p = ws / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"export const {p.stem.upper()} = 1;\n" + ("// line\n" * 160), encoding="utf-8")

            class _CountingAdapter(_MockBrickAdapter):
                def __init__(self) -> None:
                    super().__init__()
                    self.extract_calls = 0

                def extract_brick(self, brick_id: str, body_text: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
                    self.extract_calls += 1
                    return super().extract_brick(brick_id, body_text, *args, **kwargs)

            adapter = _CountingAdapter()
            kernel = StudioKernel(workspace_root=ws, adapter=adapter, state_dir=Path(tmp) / "state")
            # 0) 0-brick sync_kv(skip_mount=True) fast-path (Snap 1 empty bus -> 0.05ms!)
            r0a = kernel.sync_kv(skip_mount=True)
            r0b = kernel.sync_kv(skip_mount=True)
            self.assertTrue(r0b.get("fast_path_hit"))
            self.assertEqual(r0b.get("compose_ms"), 0.0)
            self.assertEqual(r0a.get("brick_meta"), [])

            kernel.mount_file("src/a.js", tier="T1")
            kernel.mount_file("src/b.js", tier="T1")

            # 1) sync_kv(skip_mount=True) fast-path: 2nd identical call makes 0 adapter extract calls!
            r1 = kernel.sync_kv(skip_mount=True)
            calls_after_first = adapter.extract_calls
            self.assertGreater(calls_after_first, 0)
            r2 = kernel.sync_kv(skip_mount=True)
            self.assertTrue(r2.get("fast_path_hit"))
            self.assertEqual(r2.get("compose_ms"), 0.0)
            self.assertEqual(adapter.extract_calls, calls_after_first)

            # 2) Frozen-H_bus mid-turn: edit_file + write_file + read_file keep H_bus & messages[1] 100% invariant!
            tb = CodingToolbox(
                kernel,
                mode="kv_os",
                auto_approve_writes=True,
                auto_approve_commands=True,
                defer_brick_refresh=True,
            )
            pol = KVOSPolicy(kernel, tb.tool_specs(include_kv_tools=True))
            pol._freeze_h_bus_mid_turn = True
            pol.start_request("Edit src/a.js and add src/d.js without busting H_bus")

            req_r1 = pol.compose()
            bids_r1 = list(req_r1.brick_ids)
            rev_r1 = kernel.bus_revision
            msg1_r1 = req_r1.messages[1]["content"]

            cids1 = pol.record_assistant_turn("", [{"name": "edit_file", "arguments": {"path": "src/a.js"}}])
            ed = tb.edit_file(path="src/a.js", old_text="export const A = 1;", new_text="export const A = 42;")
            self.assertTrue(ed["ok"])
            pol.record_tool_outcome({"name": "edit_file", "arguments": {"path": "src/a.js"}}, ed, tool_call_id=cids1[0])

            cids2 = pol.record_assistant_turn("", [{"name": "write_file", "arguments": {"path": "src/d.js"}}])
            wr = tb.write_file(path="src/d.js", content="export const D = 99;\n" + ("// d\n" * 160))
            self.assertTrue(wr["ok"])
            pol.record_tool_outcome({"name": "write_file", "arguments": {"path": "src/d.js"}}, wr, tool_call_id=cids2[0])

            # Reading dirty src/a.js returns fresh live disk content (A = 42), NOT stale VRAM stub!
            cids3 = pol.record_assistant_turn("", [{"name": "read_file", "arguments": {"path": "src/a.js"}}])
            rd = tb.read_file(path="src/a.js")
            pol.record_tool_outcome({"name": "read_file", "arguments": {"path": "src/a.js"}}, rd, tool_call_id=cids3[0])
            self.assertIn("export const A = 42;", pol.session_tail[-1]["content"])

            req_r2 = pol.compose()
            self.assertEqual(req_r2.brick_ids, bids_r1, "Mid-turn edits/reads must keep H_bus frozen")
            self.assertEqual(kernel.bus_revision, rev_r1, "bus_revision must not bump while H_bus is frozen")
            self.assertEqual(req_r2.messages[1]["content"], msg1_r1, "messages[1] must remain byte-identical")
            self.assertNotIn("### LIVE KV-OS MEMORY TABLE", req_r2.messages[-1]["content"], "No shifting 2.5k table bolted onto tail_msgs[-1]")

            # 3) Checkpoint flush promotes all dirty/new files into fresh KV bricks!
            fl = pol.flush_dirty_bricks(sync=True)
            self.assertIn("src/a.js", fl["flushed_files"])
            self.assertIn("src/d.js", fl["flushed_files"])
            all_mounted_paths = set()
            for b in kernel.active_bricks:
                if b.get("kind") == "crate":
                    all_mounted_paths.update(b.get("members") or [])
                elif b.get("file"):
                    all_mounted_paths.add(b["file"])
            self.assertIn("src/d.js", all_mounted_paths)


class Test376ClientDecayBlendAndTailTelemetry(unittest.TestCase):
    def test_select_compose_mode_guard(self) -> None:
        h = HeliosAdapter("http://127.0.0.1:8010")
        # <= 2 bricks -> ALWAYS naive_last (fixes #376 Bug #2 primer over-damping!)
        self.assertEqual(
            select_compose_mode(
                h,
                bricks_meta=[{"state_stripped": True}, {"state_stripped": True}],
            ),
            "naive_last",
        )
        # >= 3 bricks with stripped state -> decay_blend
        self.assertEqual(
            select_compose_mode(
                h,
                bricks_meta=[{"state_stripped": False}, {"state_stripped": True}, {"state_stripped": True}],
            ),
            "decay_blend",
        )

    def test_helios_and_llama_adapters_payload_compose_mode(self) -> None:
        h = HeliosAdapter("http://127.0.0.1:8010")
        p2 = h.build_completion_payload(
            model_id="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            brick_ids=["b0", "f1"],
        )
        self.assertEqual(p2["kvlink_compose_mode"], "naive_last")

        p3 = h.build_completion_payload(
            model_id="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            brick_ids=["b0", "f1", "f2"],
        )
        self.assertEqual(p3["kvlink_compose_mode"], "decay_blend")

        ll = LlamaCppAdapter("http://127.0.0.1:8012")
        lp2 = ll.build_completion_payload(
            model_id="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            brick_ids=["b0", "f1"],
        )
        self.assertEqual(lp2["kvlink_compose_mode"], "naive_last")

        lp3 = ll.build_completion_payload(
            model_id="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            brick_ids=["b0", "f1", "f2"],
        )
        self.assertEqual(lp3["kvlink_compose_mode"], "decay_blend")

    def test_kernel_and_policy_compose_mode_and_tail_exceeds_bricks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            # >= 900 chars each so StudioKernel mounts them as GPU bricks (not tiny inline files)
            pad = "\n".join(f"# padding line {i:03d} for gpu brick threshold" for i in range(30))
            (ws / "a.py").write_text(f"A = 1\n{pad}\n", encoding="utf-8")
            (ws / "b.py").write_text(f"B = 2\n{pad}\n", encoding="utf-8")
            (ws / "c.py").write_text(f"C = 3\n{pad}\n", encoding="utf-8")
            adapter = _MockBrickAdapter()
            kernel = StudioKernel(workspace_root=ws, adapter=adapter)
            policy = KVOSPolicy(kernel, CodingToolbox(kernel, mode="kv_os").tool_specs(include_kv_tools=True))
            policy.start_request("A request that is longer than one small file and slot 0. " * 40)

            # Mount 1 unstripped file (+ T0 = 2 bricks total) -> must use naive_last (#376 Bug #2)!
            kernel.mount_file("a.py", tier="T1")
            req2 = policy.compose()
            self.assertLessEqual(len(req2.brick_ids), 2)
            self.assertEqual(req2.compose_mode, "naive_last")
            self.assertTrue(adapter.mount_calls)
            self.assertEqual(adapter.mount_calls[-1]["compose_mode"], "naive_last")
            # Tail prompt (system + tool specs + user request) > tiny brick_tokens -> tail_exceeds_bricks=True
            self.assertTrue(req2.tail_exceeds_bricks)

            # Mount 2 more files (>=3 bricks total) -> policy switches cleanly to decay_blend
            kernel.mount_file("b.py", tier="T1")
            kernel.mount_file("c.py", tier="T1")
            req4 = policy.compose()
            self.assertGreaterEqual(len(req4.brick_ids), 3)
            self.assertEqual(req4.compose_mode, "decay_blend")


class TestPiOrchestratorAndShadowFlywheel(unittest.TestCase):
    def test_pi_orchestrator_no_worktrees_and_law15(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

            orch = PiKVOSv3Orchestrator(
                repo,
                initial_sources={
                    "auth.py": "def verify(tok: str) -> bool:\n    return bool(tok)\n",
                    "util.py": "def slug(s: str) -> str:\n    return s.lower()\n",
                },
                mutable_paths={"auth.py"},
            )
            anchor = orch.render_safe_t0_anchor()
            self.assertIn("util.py", anchor)
            self.assertIn("slug", anchor)
            self.assertIn("live-mutable contract", anchor)
            self.assertNotIn("verify", anchor)
            # Hard invariant: zero .git/worktrees created!
            self.assertFalse((repo / ".git" / "worktrees").exists())

            orch.spawn_agent("agent_a")
            orch.spawn_agent("agent_b")
            c1 = orch.submit_backbrief("agent_a", "WRITE: auth.py::verify\nREAD: util.py::slug\n")
            self.assertFalse(c1["conflicts"]["has_write_conflict"])
            c2 = orch.submit_backbrief("agent_b", "WRITE: auth.py::verify\n")
            self.assertTrue(c2["conflicts"]["has_write_conflict"])
            self.assertEqual(c2["conflicts"]["recommended_action"], "DEFER_OR_PAIR_WITH_OWNER")

    def test_shadow_flywheel_residual_policy_and_guardrails(self) -> None:
        events = [
            ShadowTransitionEvent(
                episode_id=f"ep_{i}",
                agent_id="reader",
                model_id="qwen4-35b-a3b",
                slot_id="slot_4",
                read_flag=True,
                behavioral_digest_changed=True,
                trigger_tok=1800,
                action="A3_new_notice_sig",
                propensity_p=0.5,
                max_tokens=65536,
                gen_tokens=5200,
                strict_pass=True,
                exec_pass=True,
                cutoff=False,
                hotswap_ms=2.1,
                free_pages_conserved=True,
            )
            for i in range(6)
        ] + [
            ShadowTransitionEvent(
                episode_id=f"ep_u_{i}",
                agent_id="reader",
                model_id="qwen4-35b-a3b",
                slot_id="slot_4",
                read_flag=False,
                behavioral_digest_changed=True,
                trigger_tok=1800,
                action="SILENT_SWAP",
                propensity_p=0.5,
                max_tokens=65536,
                gen_tokens=4800,
                strict_pass=True,
                exec_pass=True,
                cutoff=False,
                hotswap_ms=1.8,
                free_pages_conserved=True,
            )
            for i in range(6)
        ]
        pol = fit_residual_propagation_policy(events)
        self.assertEqual(
            choose_policy_action(pol, read_flag=True, behavioral_digest_changed=True),
            "A3_new_notice_sig",
        )
        self.assertEqual(
            choose_policy_action(pol, read_flag=False, behavioral_digest_changed=True),
            "SILENT_SWAP",
        )

        # Standing Order guardrail: reject max_tokens < 65536
        bad_ev = ShadowTransitionEvent(
            episode_id="bad",
            agent_id="reader",
            model_id="qwen4",
            slot_id="slot_4",
            read_flag=True,
            behavioral_digest_changed=True,
            trigger_tok=100,
            action="SILENT_SWAP",
            propensity_p=0.5,
            max_tokens=8192,
            gen_tokens=100,
            strict_pass=True,
            exec_pass=True,
            cutoff=False,
            hotswap_ms=1.0,
            free_pages_conserved=True,
        )
        with self.assertRaises(ValueError):
            bad_ev.validate()

        # Orithra typed-fold/v0 guardrails: valid passes, forbidden key rejected
        valid_fold = {
            "schema": "orithra/typed-fold/v0",
            "review": {"status": "unreviewed", "by": None, "at": None},
            "declared_next": None,
            "qualifications": None,
            "runtime_state": None,
            "notes": ["clean"],
        }
        assert_orithra_fold_guardrails(valid_fold)
        with self.assertRaises(AssertionError):
            assert_orithra_fold_guardrails({**valid_fold, "fog": "forbidden"})


if __name__ == "__main__":
    unittest.main()
