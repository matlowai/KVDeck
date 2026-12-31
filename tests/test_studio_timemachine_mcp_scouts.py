"""Regression tests for KVLink Studio Waves 0+A+B+C:
- Wave 0: Scrubbed SIGKV verbatim JSON receipts & GitHub Pages links
- Bug #1-#4 regressions (get_webmcp_tier, AST slice content_override, RAM_WARM offload, empty-thread clear)
- Persistent TurnFrame SQLite DB across restarts, Projects/Pinned, Auto-Context-Switch, Rewind+Undo, Fork-at-Turn & Harness Overrides
- Live Drift Diff (`modified_on_disk` unified diff) & DAW/OTel multi-track timeline
- Unified Tool Registry, KV-Native Progressive Discovery (T0 directory + T3 hydration), SKILL.md/AGENTS.md, Pi Extensions & Real Stdio MCP Client
- Transient KV-Remix Blind-Spot Scout & Subagent spans on DAW timeline
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from kvlink.studio.adapters import KVBackendAdapter
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeKVAdapter(KVBackendAdapter):
    """Minimal mock KV adapter supporting bricks + RAM offload + deterministic thinking/content stream."""

    name = "fake_helios"
    supports_kv_bricks = True

    def __init__(self, *, supports_kv: bool = True) -> None:
        self.supports_kv_bricks = supports_kv
        self.offloaded_calls: list[tuple[list[str], str]] = []
        self.model_id = "fake-think-model"

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.model_id}

    def capabilities(self) -> dict[str, Any]:
        return {"supports_live_dpo_scale": True, "supports_kv_bricks": self.supports_kv_bricks}

    def extract_brick(self, brick_id: str, content: str = "", text: str = "", body_text: str = "", **kwargs: Any) -> dict[str, Any]:
        toks = max(64, len(str(body_text or content or text or "")) // 4)
        return {
            "ok": True,
            "helios_brick_id": f"h_{brick_id}",
            "brick_id": f"h_{brick_id}",
            "tokens": toks,
            "pages": max(1, (toks + 63) // 64),
            "extract_ms": 1.2,
        }

    def mount_bus(self, brick_ids: Sequence[str], **kwargs: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "checkpoint_id": "cp_fake_1",
            "compose_ms": 1.4,
            "total_tokens": max(64, len(list(brick_ids)) * 64),
            "total_pages": max(1, len(list(brick_ids))),
        }

    def sync_bricks(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        bricks = kwargs.get("bricks") or (args[0] if args else [])
        meta = [{"id": b["id"], "tokens": int(b.get("tokens") or 64), "pages": 1} for b in bricks]
        return {
            "ok": True,
            "checkpoint_id": "cp_fake_1",
            "compose_ms": 1.4,
            "extract_total_ms": 2.1,
            "total_tokens": sum(m["tokens"] for m in meta),
            "total_pages": len(meta),
            "brick_meta": meta,
            "vram_map": {},
        }

    def offload_bricks(self, brick_ids: Sequence[str], target: str = "ram", **kwargs: Any) -> dict[str, Any]:
        self.offloaded_calls.append((list(brick_ids), target))
        return {"ok": True, "bytes_written": 65536, "io_mode": "pcie-pinned"}

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        return {"ok": True, "evicted": brick_id}

    def vram_map(self) -> dict[str, Any]:
        return {}

    def list_active_slots(self) -> dict[str, Any]:
        return {
            "ok": True,
            "supported": True,
            "active": [{"agent_id": "agent_billing", "thinking_open": True, "decode_tokens": 128}],
        }

    def hotswap_slot(self, req: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "supported": True,
            "total_ms": 28.4,
            "results": [{"agent_id": a, "ok": True, "regime": "A3_SIG"} for a in (req.get("agent_ids") or ["agent_billing"])],
        }

    def stream_completion(self, *, messages: Sequence[Mapping[str, Any]], max_tokens: int = 65536, **kwargs: Any) -> Iterator[dict[str, Any]]:
        assert int(max_tokens) >= 65536, f"Standing order violation: max_tokens={max_tokens}"
        yield {"type": "ttft", "ttft_ms": 12.5}
        yield {"type": "think", "delta": "Checking mounted bricks carefully... ", "tokens": 6}
        yield {"type": "think", "delta": "Found exact contract.", "tokens": 10}
        yield {"type": "content", "delta": "Verified response from mounted context."}
        yield {
            "type": "done",
            "prompt_tokens": 512,
            "completion_tokens": 16,
            "think_tokens": 10,
            "ttft_ms": 12.5,
            "decode_tps": 120.0,
            "wall_s": 0.25,
            "p_loop": 0.08,
            "h_top20": 0.42,
            "cutoff": False,
        }


class TestWave0SigkvReceipts(unittest.TestCase):
    def test_three_sigkv_receipts_scrubbed_and_linked_in_pages(self) -> None:
        names = [
            "exp_helios_live_hotswap_inkling2_v3_clean_receipt.json",
            "exp_helios_live_hotswap_qwen4_v6_clean_receipt.json",
            "exp_helios_cancel_vs_hotswap_inkling2_v3_clean_receipt.json",
        ]
        pages_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        sigkv_start = pages_html.index('id="panel-hero-sigkv"')
        sigkv_end = pages_html.index('id="panel-hero-agentic"', sigkv_start)
        sigkv_section = pages_html[sigkv_start:sigkv_end]

        for name in names:
            p = REPO_ROOT / "experiments" / "results" / name
            self.assertTrue(p.is_file(), f"Missing SIGKV receipt in experiments/results: {name}")
            raw = p.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"(?:/mnt/|/home/|/Users/|/root/)", raw), f"Host path leak in {name}")
            data = json.loads(raw)
            self.assertIsInstance(data, dict)
            self.assertIn(name, sigkv_section, f"{name} not linked inside #panel-hero-sigkv")

        ink = json.loads((REPO_ROOT / "experiments" / "results" / names[0]).read_text(encoding="utf-8"))
        arm1 = next(a for a in ink["arms"] if a["arm"] == "silent_hotswap_no_tag")
        prev = arm1["agent_billing"]["reasoning_preview"]
        self.assertIn("wait, let me check.", prev)
        self.assertIn("Actually let me re-read:", prev)


class TestFourLiveStudioBugFixes(unittest.TestCase):
    def test_bug1_run_command_uses_get_webmcp_tier_no_attribute_error(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            kernel = StudioKernel(Path(ws), state_dir=Path(st), adapter=_FakeKVAdapter(), auto_persist=True)
            tb = CodingToolbox(kernel, mode="kv_os", auto_approve_commands=False, interactive_approvals=False)
            res = tb.run_command(command="echo hello")
            self.assertFalse(res["ok"])
            self.assertTrue(res.get("approval_required"), f"Expected clean approval_required, got: {res}")
            self.assertNotIn("AttributeError", str(res.get("error", "")))

    def test_bug2_ast_surgical_slice_mounts_content_override(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            big_py = "\n\n".join(
                f"def func_{i}(x: int) -> int:\n    '''Helper {i} documentation padding text.'''\n    return x + {i}\n"
                for i in range(180)
            )
            (ws_p / "big_mod.py").write_text(big_py, encoding="utf-8")
            kernel = StudioKernel(ws_p, state_dir=Path(st), adapter=_FakeKVAdapter(), auto_persist=True)
            pol = KVOSPolicy(kernel, [], slice_threshold_tokens=200)
            pol.start_request("Fix func_42 return calculation")
            pol.record_tool_outcome(
                {"name": "read_file", "arguments": {"path": "big_mod.py"}},
                {"ok": True, "path": "big_mod.py", "content": big_py, "est_tokens": len(big_py) // 4, "outline": "big_mod"},
            )
            b = next((x for x in kernel.active_bricks if x.get("file") == "big_mod.py"), None)
            self.assertIsNotNone(b)
            self.assertTrue(b.get("sliced"), "Expected AST surgical slice content_override to be mounted")
            self.assertLess(len(b["content"]), len(big_py))

    def test_bug3_kv_offload_and_relieve_use_ram_warm_when_supported(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            (ws_p / "a.py").write_text("x = 1\n", encoding="utf-8")
            (ws_p / "b.py").write_text("y = 2\n", encoding="utf-8")
            ad = _FakeKVAdapter(supports_kv=True)
            kernel = StudioKernel(ws_p, state_dir=Path(st), adapter=ad, auto_persist=True)
            kernel.mount_file("a.py", tier="T1")
            tb = CodingToolbox(kernel, mode="kv_os")
            res = tb.kv_offload(path="a.py")
            self.assertTrue(res["ok"])
            self.assertTrue(res["ram_warm"])
            self.assertEqual(res["residency"], "RAM_WARM")
            self.assertTrue(ad.offloaded_calls, "Expected adapter.offload_bricks to be invoked")

            # Also verify KVOSPolicy.relieve()
            kernel.mount_file("b.py", tier="T1")
            pol = KVOSPolicy(kernel, [])
            pol.mounted_files_lru = ["b.py"]
            rel_res = pol.relieve(force=True)  # else the only loaded file stays
            self.assertEqual(rel_res["action"], "offload_ram_warm")
            self.assertTrue(rel_res["ram_warm"])

            # Honest fallback when supports_kv_bricks=False
            ad_fb = _FakeKVAdapter(supports_kv=False)
            kernel2 = StudioKernel(ws_p, state_dir=Path(st) / "s2", adapter=ad_fb, auto_persist=True)
            kernel2.mount_file("a.py", tier="T1")
            tb2 = CodingToolbox(kernel2, mode="kv_os")
            res2 = tb2.kv_offload(path="a.py")
            self.assertFalse(res2["ram_warm"])
            self.assertEqual(res2["residency"], "TEXT_ONLY")

    def test_bug4_shell_clears_stale_messages_on_empty_thread(self) -> None:
        shell_js = (REPO_ROOT / "studio" / "shell.js").read_text(encoding="utf-8")
        self.assertIn("cachedWelcomeCardEl", shell_js)
        self.assertIn('host.querySelector(".msg-turn")', shell_js)


class TestTimeMachineProjectsAndTimeline(unittest.TestCase):
    def test_persistent_turnframe_restart_context_switch_drift_rewind_undo_and_fork(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            st_p = Path(st)
            (ws_p / "alpha.py").write_text("ALPHA_VER = 1\n", encoding="utf-8")
            (ws_p / "beta.py").write_text("BETA_VER = 1\n", encoding="utf-8")

            k1 = StudioKernel(ws_p, state_dir=st_p, adapter=_FakeKVAdapter(), auto_persist=True)
            t1 = k1.create_thread(title="Auth Refactor", project_id="code_default", pinned=True)
            k1.mount_file("alpha.py", tier="T1")
            k1.working_memory.apply_ops([{"op": "add", "section": "verified_facts", "text": "Alpha uses v1"}])
            # Execute a real chat turn so TurnFrame + full <think> + spans persist
            evs = list(k1.stream_chat("Explain alpha.py", thread_id=t1["id"], enable_tools=False))
            done_ev = next(p for name, p in evs if name == "done")
            frame_id = done_ev["turn"]["id"]

            # Create a second thread with beta.py
            t2 = k1.create_thread(title="Beta Work", project_id="code_default", select=True)
            k1.mount_file("beta.py", tier="T1")
            k1._persist_thread_context(t2["id"])

            # Mutate alpha.py on disk AFTER Turn 1 to test Live Drift Diff
            (ws_p / "alpha.py").write_text("ALPHA_VER = 2\n", encoding="utf-8")

            # Restart a brand-new StudioKernel against the SAME state_dir!
            k2 = StudioKernel(ws_p, state_dir=st_p, adapter=_FakeKVAdapter(), auto_persist=True)
            self.assertIn(t1["id"], k2.threads)
            self.assertTrue(k2.threads[t1["id"]]["pinned"])
            self.assertEqual(len(k2.threads[t1["id"]]["turns"]), 1)

            # Switch back to t1 -> auto-mounts alpha.py and restores W0!
            sel = k2.select_thread(t1["id"], restore_context=True)
            self.assertTrue(sel["ok"])
            mounted_files = [b.get("file") for b in k2.active_bricks if b.get("file")]
            self.assertIn("alpha.py", mounted_files)
            self.assertIn("Alpha uses v1", k2.working_memory.render_markdown())

            # Inspect TurnFrame -> full <think> archived + live disk drift diff detected!
            insp = k2.inspect_turn_frame(frame_id)
            self.assertIsNotNone(insp)
            self.assertIn("Checking mounted bricks carefully", insp["thinking_text"])
            self.assertTrue(insp["drift"]["any_brick_drifted"])
            alpha_drift = next(d for d in insp["drift"]["bricks"] if d["file"] == "alpha.py")
            self.assertIn("modified_on_disk", alpha_drift["statuses"])
            self.assertIn("ALPHA_VER = 1", alpha_drift["diff_preview"])
            self.assertIn("ALPHA_VER = 2", alpha_drift["diff_preview"])

            # DAW/OTel Timeline populated
            tl = k2.get_thread_timeline(t1["id"])
            self.assertGreaterEqual(len(tl["spans"]), 4)
            tracks = {s["track"] for s in tl["spans"]}
            self.assertTrue({"user", "kv_bus", "think", "output"}.issubset(tracks))

            # Fork from Turn 1 with Harness Override
            forked = k2.fork_thread(
                t1["id"],
                title="Harness Tweak",
                turn_index=1,
                harness_overrides={"w0_note": "Force strict AST checks"},
            )
            self.assertEqual(forked["parent_id"], t1["id"])
            self.assertEqual(forked["fork_turn_index"], 1)
            self.assertIn("Force strict AST checks", k2.working_memory.render_markdown())

            # Rewind t1 back to Turn 0 + Undo restores Turn 1
            k2.select_thread(t1["id"], restore_context=True)
            rw = k2.rewind_thread(t1["id"], 0)
            self.assertTrue(rw["ok"])
            self.assertEqual(rw["restored_prompt"], "Explain alpha.py")
            self.assertEqual(len(k2.threads[t1["id"]]["turns"]), 0)
            undo = k2.undo_event()
            self.assertTrue(undo["ok"])
            self.assertEqual(len(k2.threads[t1["id"]]["turns"]), 1)


class TestUnifiedRegistryProgressiveDiscoveryMCPAndScouts(unittest.TestCase):
    def test_progressive_discovery_skills_extensions_and_real_stdio_mcp_client(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            st_p = Path(st)
            (ws_p / "AGENTS.md").write_text("# Standing Rules\nAlways test cleanly.\n", encoding="utf-8")
            sk_dir = ws_p / ".agents" / "skills" / "demo-skill"
            sk_dir.mkdir(parents=True)
            (sk_dir / "SKILL.md").write_text(
                "---\nname: demo-skill\ndescription: Demo progressive skill\n---\n# Demo Skill Body\nDo step A then B.\n",
                encoding="utf-8",
            )
            ext_dir = ws_p / ".kv_os" / "extensions"
            ext_dir.mkdir(parents=True)
            (ext_dir / "hello_ext.py").write_text(
                "def register(api):\n"
                "    api.register_tool('greet', 'Say hello', lambda name='world': f'hello {name}')\n",
                encoding="utf-8",
            )

            kernel = StudioKernel(ws_p, state_dir=st_p, adapter=_FakeKVAdapter(), auto_persist=True)
            try:
                # 1. Progressive skills & rules + compact T0 directory
                sk = kernel.tool_registry.list_skills_and_rules()
                self.assertTrue(any(s["name"] == "demo-skill" for s in sk["skills"]))
                self.assertTrue(any(r["name"] == "AGENTS.md" for r in sk["rules"]))
                loaded = kernel.tool_registry.load_skill_brick("demo-skill", tier="T3")
                self.assertTrue(loaded["ok"])
                self.assertTrue(any(b.get("file") == ".agents/skills/demo-skill/SKILL.md" for b in kernel.active_bricks))

                # 2. Pi extension tool works through CodingToolbox unified dispatch
                tb = CodingToolbox(kernel, mode="kv_os")
                ext_out = tb.execute("ext.greet", {"name": "Dylan"})
                self.assertTrue(ext_out["ok"])
                self.assertIn("hello Dylan", ext_out["raw_text"])

                # 3. tools.search + tools.describe hydrates into ephemeral T3 brick
                srch = tb.execute("tools.search", {"query": "scout"})
                self.assertTrue(srch["ok"])
                self.assertTrue(any(h["name"] == "kv.scout_blindspots" for h in srch["hits"]))
                desc = tb.execute("tools.describe", {"names": ["kv.scout_blindspots", "mem.search"]})
                self.assertTrue(desc["ok"])
                self.assertIsNotNone(desc["t3_brick_id"])
                self.assertTrue(any(b["id"] == desc["t3_brick_id"] and b["tier"] == "T3" for b in kernel.active_bricks))

                # 4. Real live Stdio MCP Server round-trip via StudioMCPClientManager!
                echo_srv = (
                    "import json, sys\n"
                    "for line in sys.stdin:\n"
                    "    msg = json.loads(line)\n"
                    "    m = msg.get('method')\n"
                    "    rid = msg.get('id')\n"
                    "    if m == 'initialize':\n"
                    "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2025-03-26', 'serverInfo': {'name': 'tiny-echo', 'version': '0.1'}}}\n"
                    "    elif m == 'tools/list':\n"
                    "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'tools': [{'name': 'list_tables', 'description': 'List SQL tables', 'inputSchema': {'type': 'object', 'properties': {}}}]}}\n"
                    "    elif m == 'tools/call':\n"
                    "        resp = {'jsonrpc': '2.0', 'id': rid, 'result': {'content': [{'type': 'text', 'text': 'tables: users, orders'}]}}\n"
                    "    else:\n"
                    "        continue\n"
                    "    sys.stdout.write(json.dumps(resp) + '\\n'); sys.stdout.flush()\n"
                )
                srv = kernel.mcp_client.add_server(
                    name="Tiny Echo",
                    transport="stdio",
                    command=[sys.executable, "-u", "-c", echo_srv],
                    default_policy="auto",
                )
                srv = kernel.mcp_client.connect_server(srv["id"])
                self.assertTrue(srv["connected"], f"MCP stdio failed: {srv.get('error')}")
                self.assertEqual(srv["tool_count"], 1)

                # Guardrail allowlisted `list_tables` executes cleanly through unified CodingToolbox!
                mcp_res = tb.execute(f"mcp.{srv['id']}.list_tables", {})
                self.assertTrue(mcp_res["ok"], f"MCP call failed: {mcp_res}")
                self.assertIn("tables: users, orders", mcp_res["raw_text"])

                # Progressive directory reports compact budget savings
                pd = kernel.tool_registry.build_compact_directory()
                self.assertGreater(pd["tokens_saved"], 0)
                self.assertEqual(pd["mcp_connected_count"], 1)
            finally:
                kernel.mcp_client.close_all()

    def test_transient_blindspot_scout_and_subagent_on_daw_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            (ws_p / "mounted.py").write_text("def caller(): return helper(1)\n", encoding="utf-8")
            (ws_p / "hidden_contract.py").write_text(
                "def helper(x: int, tenant: str) -> int:\n    '''Requires tenant arg!'''\n    return x\n",
                encoding="utf-8",
            )
            kernel = StudioKernel(ws_p, state_dir=Path(st), adapter=_FakeKVAdapter(), auto_persist=True)
            kernel.mount_file("mounted.py", tier="T1")

            # Blind-Spot Scout explicitly scans unmounted file and ignores mounted.py!
            sc = kernel.run_blindspot_scout(
                task="Fix caller() in mounted.py",
                scout_paths=["mounted.py", "hidden_contract.py"],
            )
            self.assertTrue(sc["ok"])
            self.assertEqual(sc["scout_files"], ["hidden_contract.py"])
            self.assertIn("mounted.py", sc["visible_files"])
            self.assertEqual(sc["span"]["track"], "scouts")

            # Transient Subagent logs onto `subagents` track
            sa = kernel.run_transient_subagent(
                role="Contract Verifier",
                task="Check signature of helper",
                paths=["hidden_contract.py"],
            )
            self.assertTrue(sa["ok"])
            self.assertEqual(sa["span"]["track"], "subagents")

            tl = kernel.get_thread_timeline(kernel.active_thread_id)
            tracks = {s["track"] for s in tl["spans"]}
            self.assertIn("scouts", tracks)
            self.assertIn("subagents", tracks)
            tr_spans = [s for s in tl["spans"] if s["lane_kind"] == "transient"]
            self.assertEqual(len(tr_spans), 2)
            self.assertTrue(all(s["target_agent_id"] == "main" for s in tr_spans))

    def test_multi_agent_10x40_swarm_timeline_curtains_causal_edges_and_fork_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            (ws_p / "core.py").write_text("X = 1\n", encoding="utf-8")
            kernel = StudioKernel(ws_p, state_dir=Path(st), adapter=_FakeKVAdapter(), auto_persist=True)
            tid = kernel.active_thread_id

            tl = kernel.time_machine.seed_swarm_load_preview(tid, n_agents=10, n_transient=40)
            self.assertTrue(tl["has_synthetic_preview"])
            self.assertEqual(len(tl["agents"]), 10)
            self.assertEqual(tl["transient_stats"]["total_count"], 40)
            self.assertGreaterEqual(tl["transient_stats"]["peak_concurrent"], 4)
            self.assertGreaterEqual(tl["transient_stats"]["hit_count"], 6)
            self.assertEqual(len(tl["curtains"]), 2)
            self.assertGreaterEqual(len(tl["causal_edges"]), 6)

            # Verify every persistent agent shows full multi-round phase transitions:
            # kv_bus -> think -> tools -> think -> tools -> think -> output
            for ag in tl["agents"]:
                ag_spans = sorted(
                    [s for s in tl["spans"] if s["lane_kind"] == "agent" and s["agent_id"] == ag["agent_id"]],
                    key=lambda s: s["start_ms"],
                )
                seq = [s["track"] for s in ag_spans]
                self.assertEqual(
                    seq,
                    ["kv_bus", "think", "tools", "think", "tools", "think", "output"],
                    f"Unexpected phase transition chain for {ag['agent_id']}: {seq}",
                )

            # Verify synthesize_turn_spans interleaves multi-round Think -> Tool -> Think -> Output
            # and copy_frames_for_fork preserves agent_id, lane_kind, signal_level, touched_files
            t_fork_src = kernel.create_thread(title="Multi-round Src", select=True)
            kernel.mount_file("core.py", tier="T1")
            evs = list(kernel.stream_chat("Inspect core.py", thread_id=t_fork_src["id"], enable_tools=False))
            done_ev = next(p for name, p in evs if name == "done")
            self.assertTrue(done_ev["turn"]["id"])
            src_tl = kernel.get_thread_timeline(t_fork_src["id"])
            self.assertFalse(src_tl["has_synthetic_preview"])
            self.assertTrue(any(s["agent_id"] == "main" and s["lane_kind"] == "agent" for s in src_tl["spans"]))

            forked = kernel.fork_thread(t_fork_src["id"], title="Forked Child", turn_index=1)
            fork_tl = kernel.get_thread_timeline(forked["id"])
            self.assertGreaterEqual(len(fork_tl["spans"]), 4)
            self.assertTrue(any(s["agent_id"] == "main" and s["lane_kind"] == "agent" for s in fork_tl["spans"]))
            self.assertTrue(any("core.py" in (s.get("touched_files") or []) for s in fork_tl["spans"]))
            # Verify causal & parent span IDs were remapped into the forked thread's own span ID set!
            fork_sids = {s["span_id"] for s in fork_tl["spans"]}
            for sp in fork_tl["spans"]:
                if sp.get("parent_span_id"):
                    self.assertIn(sp["parent_span_id"], fork_sids)
                if sp.get("caused_by_span_id"):
                    self.assertIn(sp["caused_by_span_id"], fork_sids)

            # Verify ephemeral build_swarm_load_preview wrote ZERO synthetic spans into SQLite!
            live_after_sim = kernel.get_thread_timeline(tid)
            self.assertFalse(live_after_sim["has_synthetic_preview"])
            self.assertFalse(any(s["span_id"].startswith("sp_sim_") for s in live_after_sim["spans"]))

    def test_p0_rewind_restores_historical_frame_lossless_undo_fork_isolation_and_live_producers(self) -> None:
        from kvlink.studio.time_machine import ingest_kvfr_v1_jsonl

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as st:
            ws_p = Path(ws)
            st_p = Path(st)
            (ws_p / "alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
            (ws_p / "beta.py").write_text("BETA = 1\n", encoding="utf-8")

            # P0 #1 static check: viz_timeline_daw.js uses sdk.memory.update (never nonexistent sdk.kv.updateMemory)
            daw_js = (REPO_ROOT / "studio" / "viz_timeline_daw.js").read_text(encoding="utf-8")
            self.assertIn("sdk.memory.update", daw_js)
            self.assertNotIn("sdk.kv.updateMemory", daw_js)

            k = StudioKernel(ws_p, state_dir=st_p, adapter=_FakeKVAdapter(), auto_persist=True)
            t1 = k.create_thread(title="Time Travel Rigor", select=True)
            k.mount_file("alpha.py", tier="T1")
            k.working_memory.apply_ops([{"op": "add", "section": "verified_facts", "text": "Fact from Turn 1"}])
            evs1 = list(k.stream_chat("Prompt One", thread_id=t1["id"], enable_tools=False))
            f1_id = next(p for n, p in evs1 if n == "done")["turn"]["id"]

            # Turn 2 changes context: evict alpha, mount beta, add Fact 2
            k.evict_brick("alpha.py")
            k.mount_file("beta.py", tier="T1")
            k.working_memory.apply_ops([{"op": "add", "section": "verified_facts", "text": "Fact from Turn 2"}])
            evs2 = list(k.stream_chat("Prompt Two", thread_id=t1["id"], enable_tools=False))
            f2_id = next(p for n, p in evs2 if n == "done")["turn"]["id"]

            # P0 #4: Fork at Turn 1 (historical!) with isolated per-thread overrides -> hydrates Turn 1's alpha.py & returns Prompt Two!
            orig_dpo = float(k.runtime_params.get("dpo_scale", 0.35))
            forked = k.fork_thread(
                t1["id"],
                title="Fork @T1",
                turn_index=1,
                harness_overrides={"dpo_scale": 0.20, "loop_detector_profile": "python", "w0_note": "Fork-only note"},
            )
            self.assertEqual(forked["replay_prompt"], "Prompt Two")
            fork_files = [b.get("file") for b in k.active_bricks if b.get("file")]
            self.assertIn("alpha.py", fork_files)
            self.assertNotIn("beta.py", fork_files)
            self.assertAlmostEqual(float(k.runtime_params["dpo_scale"]), 0.20, places=2)
            self.assertEqual(k.runtime_params["loop_detector_profile"], "python")

            # Switching back to parent restores parent's baseline dpo_scale & beta.py (zero global clobber!)
            k.select_thread(t1["id"], restore_context=True)
            self.assertAlmostEqual(float(k.runtime_params["dpo_scale"]), orig_dpo, places=2)
            self.assertIn("beta.py", [b.get("file") for b in k.active_bricks if b.get("file")])

            # P0 #2: Rewind to Turn 1 -> reads Turn 2's w0_before & historical bricks BEFORE truncating!
            rw = k.rewind_thread(t1["id"], 1)
            self.assertTrue(rw["ok"])
            self.assertTrue(rw["restored_from_frame"])
            self.assertEqual(rw["restored_prompt"], "Prompt Two")
            self.assertEqual(len(k.threads[t1["id"]]["turns"]), 1)

            # P0 #3: Undo after Rewind restores Turn 2 in BOTH RAM AND SQLite (survives restart!)
            undo = k.undo_event()
            self.assertTrue(undo["ok"])
            self.assertEqual(len(k.threads[t1["id"]]["turns"]), 2)
            self.assertIsNotNone(k.inspect_turn_frame(f2_id), "Undone TurnFrame must be restored in SQLite!")

            k_restarted = StudioKernel(ws_p, state_dir=st_p, adapter=_FakeKVAdapter(), auto_persist=True)
            self.assertEqual(len(k_restarted.threads[t1["id"]]["turns"]), 2)
            self.assertIsNotNone(k_restarted.inspect_turn_frame(f1_id))
            self.assertIsNotNone(k_restarted.inspect_turn_frame(f2_id))

            # P0 #5: get_state() carries lightweight timelineSummary + timelineCounters
            st_pub = k_restarted.get_state()
            self.assertIn("activeTimelineSummary", st_pub)
            self.assertIn("timelineCounters", st_pub)
            self.assertIn("vram_free_pages", st_pub["timelineCounters"])

            # Live Producers: Swarm Fanout + Promote + SIGKV Hotswap emit real timeline spans!
            k_restarted.select_thread(t1["id"], restore_context=True)
            k_restarted.mount_file("alpha.py", tier="T1")
            sw = k_restarted.run_swarm_fanout(
                "Compare auth paths",
                lanes=[
                    {"id": "lane_a", "label": "Billing Lane", "brick_ids": [b["id"] for b in k_restarted.active_bricks if b.get("file")]},
                    {"id": "lane_b", "label": "Audit Lane", "brick_ids": [b["id"] for b in k_restarted.active_bricks if b.get("file")]},
                ],
            )
            self.assertTrue(sw["ok"])
            prom = k_restarted.promote_swarm_lane(sw["run_id"], "lane_a", fork_thread=False)
            self.assertTrue(prom["ok"])

            from kvlink.studio.kernel import CallerView
            active_sig = k_restarted.get_sigkv_active(view=CallerView(principal="human", view_id="human"))
            code, hs = k_restarted.sigkv_hotswap({
                "confirm_token": active_sig["confirm_token"],
                "agent_ids": ["agent_billing"],
                "excise_think_mode": "none",
                "inject_text": "auth_v2 updated",
            })
            self.assertEqual(code, 200, f"SIGKV hotswap failed: {hs}")

            live_tl = k_restarted.get_thread_timeline(t1["id"])
            agent_ids = {a["agent_id"] for a in live_tl["agents"]}
            self.assertIn("billing_lane", agent_ids)
            self.assertIn("audit_lane", agent_ids)
            self.assertTrue(any(c["kind"] == "hotswap" for c in live_tl["curtains"]))
            self.assertTrue(any(f["kind"] == "swarm_promote" for f in live_tl["frames"]))

            # KVFR-v1 JSONL Ingestion into Timeline v2 format
            kvfr_lines = "\n".join([
                json.dumps({"schema": "kvfr-v1", "ts_unix": 1700000000.0, "epoch": 1, "event": "kv_mount", "agent_id": "worker_0", "free_pages": 2400}),
                json.dumps({"schema": "kvfr-v1", "ts_unix": 1700000001.5, "epoch": 2, "event": "sigkv_hotswap", "regime": "A3_SIG", "free_pages": 2380}),
                json.dumps({"schema": "kvfr-v1", "ts_unix": 1700000003.0, "epoch": 2, "event": "scout_probe", "agent_id": "scout_0", "target_agent_id": "worker_0", "hit": True, "free_pages": 2380}),
            ])
            kvfr_tl = ingest_kvfr_v1_jsonl(kvfr_lines)
            self.assertEqual(kvfr_tl["source"], "kvfr_v1")
            self.assertEqual(len(kvfr_tl["spans"]), 3)
            self.assertEqual(len(kvfr_tl["curtains"]), 1)
            self.assertEqual(kvfr_tl["counters"]["ring1_epoch"], 2)
            self.assertEqual(kvfr_tl["counters"]["vram_free_pages"], 2380)

    def test_wave1_visual_calm_privacy_focus_and_kv_truth(self) -> None:
        """Wave 1 (PR #20): $HOME -> ~/ privacy masking, 7-theme phase tokens, Focus Mode & Stale-Think/p_loop."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
            raw_nvme_path = str(Path.home() / ".local" / "state" / "kvlink")
            ad = _FakeKVAdapter(supports_kv=True)
            ad._vram_map_override = {
                "nvme": {"path": raw_nvme_path, "total_gib": 500.0, "free_gib": 300.0, "used_pct": 40.0},
            }
            orig_vm = ad.vram_map
            ad.vram_map = lambda: {**orig_vm(), **ad._vram_map_override}
            k = StudioKernel(ws, ad)

            # 1. Backend API masks $HOME -> ~/ without mutating adapter state
            snap = k.get_vram_map_snapshot()
            self.assertEqual(snap["nvme"]["path"], "~/.local/state/kvlink")
            self.assertEqual(ad._vram_map_override["nvme"]["path"], raw_nvme_path)

            # Also masks arbitrary /home/<user>/... strings cleanly
            ad._vram_map_override = {"nvme": {"path": "/home/alice/.local/state/kvlink"}}
            snap2 = k.get_vram_map_snapshot()
            self.assertEqual(snap2["nvme"]["path"], "~/.local/state/kvlink")

            # 2. Synthetic 10x40 preview carries p_loop_series on <think> spans for read-only 2px sparklines
            sim = k.time_machine.build_swarm_load_preview(thread_id=k.active_thread_id or "t_sim", n_agents=10, n_transient=40)
            think_spans = [s for s in sim["spans"] if s["track"] == "think"]
            self.assertGreaterEqual(len(think_spans), 10)
            self.assertTrue(
                all(isinstance((s.get("attributes") or {}).get("p_loop_series"), list) and len(s["attributes"]["p_loop_series"]) >= 2 for s in think_spans),
                "Every preview <think> span must expose p_loop_series for read-only 2px sparklines",
            )

        # 3. Static asset contracts across 7 themes, Focus Mode, tutorials auto-exit & Stale-Think [derived]
        styles = (REPO_ROOT / "studio" / "styles.css").read_text(encoding="utf-8")
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        tut_js = (REPO_ROOT / "studio" / "tutorials.js").read_text(encoding="utf-8")
        daw_js = (REPO_ROOT / "studio" / "viz_timeline_daw.js").read_text(encoding="utf-8")
        skin_js = (REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")

        self.assertEqual(styles.count("--phase-think:"), 7, "All 7 Studio themes must declare --phase-think")
        self.assertEqual(styles.count("--phase-stale:"), 7, "All 7 Studio themes must declare --phase-stale")
        self.assertEqual(styles.count("--phase-ploop:"), 7, "All 7 Studio themes must declare --phase-ploop")
        self.assertIn("body.timeline-focus-mode", styles)
        self.assertIn("container-type: inline-size;", styles)

        self.assertIn('id="engine-status-pill"', index_html)
        self.assertIn('id="perf-meter-btn"', index_html)
        self.assertIn('id="sigkv-active-pill"', index_html)
        self.assertIn('id="backend-pill"', index_html)
        self.assertIn('id="btn-exit-timeline-focus"', index_html)
        ribbon_slice = index_html.split('id="context-ribbon"', 1)[1].split('id="approval-chrome"', 1)[0]
        self.assertIn('id="btn-sync-kv"', ribbon_slice, "Sync KV must live on Slot Ribbon (#context-ribbon)")

        self.assertIn("timeline-focus-mode", tut_js, "tutorials.js must auto-exit timeline-focus-mode")
        self.assertIn("computeStaleThinkWindows", daw_js)
        self.assertIn("est. stale tok [derived]", daw_js)
        self.assertIn("buildPloopSparklineHtml", daw_js)
        self.assertIn('id="daw-btn-focus"', daw_js)
        self.assertNotIn("⚡ 10×40", daw_js, "Reserve lightning bolt strictly for KV link/swap")
        self.assertIn("maskHomePath", skin_js)

    def test_pr21_live_dogfood_fixes_and_visual_upgrades(self) -> None:
        from kvlink.studio.agent_policy import KVOSPolicy
        from kvlink.studio.time_machine import synthesize_turn_spans

        with tempfile.TemporaryDirectory(prefix="kvlink_pr21_") as td:
            ws = Path(td)
            (ws / "core").mkdir()
            (ws / "services").mkdir()
            (ws / "core" / "auth_engine.py").write_text(
                "def verify_session_token(raw_token: str, tenant_scope: str) -> bool:\n"
                "    return bool(raw_token and tenant_scope)\n",
                encoding="utf-8",
            )
            (ws / "services" / "ledger_store.py").write_text(
                "from core.auth_engine import verify_session_token\n"
                "def commit_ledger_entry(tok: str, tenant_scope: str) -> bool:\n"
                "    return verify_session_token(tok, tenant_scope)\n",
                encoding="utf-8",
            )
            (ws / "notes.md").write_text("# Unused reference notes\nStatic info.\n", encoding="utf-8")

            kernel = StudioKernel(workspace_root=ws, adapter=_FakeKVAdapter())
            try:
                # 1. Fix #1: KVOSPolicy embeds tool protocol inside tail_text when Helios tail_only=True
                kernel.mount_file("core/auth_engine.py", tier="T1")
                kernel.active_bricks[0]["helios_brick_id"] = "sl_auth_001"
                pol = KVOSPolicy(
                    kernel,
                    [{"name": "edit_file", "description": "Edit a workspace file", "parameters": {"properties": {"path": {"type": "string"}}, "required": ["path"]}}],
                )
                pol.start_request("Fix auth bug")
                req = pol.compose()
                self.assertTrue(req.tail_only)
                self.assertEqual(req.messages[0]["role"], "system")
                self.assertIn("### CODING AGENT TOOL PROTOCOL", req.messages[1]["content"])
                self.assertIn("<tool_call>", req.messages[1]["content"])
                self.assertIn("edit_file", req.messages[1]["content"])

                # 2. Fix #2: Blind-Spot Scout discovers unmounted files via mem_search/fallback (no silent actor= TypeError)
                sc_res = kernel.run_blindspot_scout(task="check hidden callers of verify_session_token")
                self.assertTrue(sc_res["ok"])
                self.assertIn("services/ledger_store.py", sc_res["scout_files"])
                self.assertEqual(sc_res["span"]["signal_level"], "hit")

                # Lens Patch recommends promoting scouted unmounted file (`services/ledger_store.py`)
                tl_after_scout = kernel.get_thread_timeline()
                lp = tl_after_scout.get("lens_patch") or {}
                self.assertTrue(lp.get("has_patch"))
                self.assertIn("services/ledger_store.py", [p["file"] for p in lp.get("promote") or []])

                # When ALL workspace files are mounted (0 unmounted candidates), scout is signal_level='none' (0 fake hits!)
                kernel.mount_file("services/ledger_store.py", tier="T1")
                kernel.mount_file("notes.md", tier="T2")
                thr_res = kernel.create_thread("Zero-Unmounted Check")
                tid_empty = str((thr_res.get("thread") or thr_res).get("id"))
                sc_empty = kernel.run_blindspot_scout(task="anything unmounted?", thread_id=tid_empty)
                self.assertEqual(sc_empty["scout_files"], [])
                self.assertEqual(sc_empty["span"]["signal_level"], "none")
                self.assertEqual(sc_empty["span"]["status"], "ok")
                tl_empty = kernel.get_thread_timeline(tid_empty)
                self.assertEqual(tl_empty["transient_stats"]["hit_count"], 0)

                # 3. Fix #3: get_timeline_counters pulls live Helios arena FreePages/TotalPages
                kernel.adapter.metrics = lambda: {  # type: ignore[method-assign]
                    "flare_free_kv_pages": 81920,
                    "flare_total_kv_pages": 109312,
                }
                kernel._metrics_cache_ts = 0.0
                ctrs = kernel.get_timeline_counters()
                self.assertEqual(ctrs["vram_free_pages"], 81920)
                self.assertEqual(ctrs["vram_total_pages"], 109312)
                self.assertEqual(ctrs["vram_source"], "measured")

                # 4. Fix #4: Live in-flight span mirror + exact Reply duration (not clamped 35ms)
                kernel.emit("timeline_span_start", {
                    "thread_id": tid_empty,
                    "span_id": "live_test_stream_1",
                    "agent_id": "main",
                    "lane_kind": "agent",
                    "track": "think",
                    "label": "<think> R1 (streaming…)",
                    "start_ms": 0.0,
                })
                tl_live = kernel.get_thread_timeline(tid_empty)
                self.assertEqual(len(tl_live.get("live_spans") or []), 1)
                self.assertEqual(tl_live["live_spans"][0]["span_id"], "live_test_stream_1")
                kernel.emit("timeline_span_end", {"thread_id": tid_empty, "span_id": "live_test_stream_1"})
                self.assertEqual(len(kernel.get_thread_timeline(tid_empty).get("live_spans") or []), 0)

                spans = synthesize_turn_spans(
                    thread_id=tid_empty,
                    frame_id="fr_reply_split",
                    turn_index=0,
                    kind="chat",
                    user_text="Explain auth",
                    assistant_text="Detailed answer here",
                    thinking_text="Step 1\nStep 2",
                    world_inputs={"bricks": [], "bus_revision": 1},
                    receipt={"completion_tokens": 545, "think_tokens": 410, "wall_s": 3.45, "compose_ms": 15.0},
                    round_timings=[{
                        "round": 1,
                        "compose_ms": 15.0,
                        "think_start_ms": 15.0,
                        "think_end_ms": 2100.0,
                        "reply_start_ms": 2100.0,
                        "reply_end_ms": 3450.0,
                        "think_tokens": 410,
                        "content_tokens": 545,
                    }],
                )
                out_sp = next(s for s in spans if s["track"] == "output")
                self.assertAlmostEqual(out_sp["end_ms"] - out_sp["start_ms"], 1350.0, places=1)
                self.assertTrue(out_sp["attributes"]["measured_timing"])
            finally:
                if getattr(kernel, "time_machine", None) is not None:
                    kernel.time_machine.close()

        # 5. Visual & UX asset contracts (Splice Gutter, Single Bezier Arc, Lens Patch, Focus Right-Dock, Gantt jump)
        daw_js = (REPO_ROOT / "studio" / "viz_timeline_daw.js").read_text(encoding="utf-8")
        gantt_js = (REPO_ROOT / "studio" / "viz_swarm_gantt.js").read_text(encoding="utf-8")
        styles = (REPO_ROOT / "studio" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("renderSpliceGutterHtml", daw_js)
        self.assertIn("SIGKV SPLICE DIVIDER", daw_js)
        self.assertIn("drawSelectedCausalArc", daw_js)
        self.assertIn('id="daw-lens-patch-bar"', daw_js)
        self.assertIn('id="swarm-gantt-open-timeline"', gantt_js)
        self.assertIn("@media (min-width: 1360px)", styles)
        self.assertIn(".daw-splice-gutter", styles)
        self.assertIn(".daw-causal-arc-svg", styles)
        self.assertIn(".daw-lens-patch-bar", styles)

    def test_pr22_p0_kvos_policy_adapter_flags_and_unified_tools(self) -> None:
        from kvlink.studio.adapters import HeliosAdapter
        from kvlink.studio.llama_adapter import LlamaCppAdapter
        from kvlink.studio.agent_policy import KVOSPolicy
        from kvlink.studio.coding_tools import CodingToolbox

        # 1. Real adapters MUST expose supports_kv_bricks / supports_brick_ids truthfully!
        self.assertTrue(HeliosAdapter.supports_kv_bricks)
        self.assertTrue(HeliosAdapter.supports_brick_ids)
        self.assertTrue(LlamaCppAdapter.supports_kv_bricks)

        with tempfile.TemporaryDirectory(prefix="kvlink_pr22_") as td:
            ws = Path(td)
            (ws / "src").mkdir()
            (ws / "src" / "big_mod.py").write_text(
                "def compute_score(x: int) -> int:\n    return x * 2\n" + ("# padding line\n" * 80),
                encoding="utf-8",
            )
            (ws / "src" / "tiny_init.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")
            (ws / "src" / "caller.py").write_text(
                "from src.big_mod import compute_score\ndef run_all() -> int:\n    return compute_score(21)\n" + ("# caller pad\n" * 70),
                encoding="utf-8",
            )

            adapter = _FakeKVAdapter(supports_kv=True)
            adapter.supports_brick_ids = True  # type: ignore[attr-defined]
            kernel = StudioKernel(workspace_root=ws, adapter=adapter)
            try:
                kernel.guardrails._policy["rules"].append({"pattern": "src/**", "mode": "rw"})  # a rule of the person
                kernel.mount_file("src/big_mod.py", tier="T1")
                kernel.mount_file("src/caller.py", tier="T1")
                kernel.mount_file("src/tiny_init.py", tier="T1")

                tb = CodingToolbox(kernel, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
                pol = KVOSPolicy(kernel, tb.tool_specs(include_kv_tools=True))
                pol.start_request("Refactor compute_score and verify callers")
                req = pol.compose()
                tail = req.messages[1]["content"]

                # 2. Zero double-prefill of GPU bricks, while tiny <900B micro-brick is preserved inline!
                self.assertTrue(req.tail_only)
                self.assertNotIn("### ACTIVE WORKSPACE BRICKS", tail)
                self.assertIn("### ACTIVE MICRO-BRICKS (<900B)", tail)
                self.assertIn("src/tiny_init.py", tail)
                self.assertIn("__version__ = '0.1.0'", tail)
                self.assertIn("### LIVE KV-OS MEMORY TABLE", tail)
                self.assertIn("VRAM_ACTIVE", tail)
                self.assertIn("WRITABLE_PATHS (rw)", tail)
                self.assertIn("Workspace files from earlier are loaded for you.", tail)

                # 3. Windowed read_file preserves exact lines; full re-read of unchanged VRAM_ACTIVE short-circuits cleanly
                r_win = tb.read_file(path="src/big_mod.py", start_line=1, end_line=2)
                pol.record_tool_outcome({"name": "read_file", "arguments": {"path": "src/big_mod.py", "start_line": 1, "end_line": 2}}, r_win)
                self.assertTrue(any("[READ_WINDOW src/big_mod.py L1..2]" in ln and "compute_score" in ln for ln in pol.round_trace))

                r_dup = tb.read_file(path="src/big_mod.py")
                pol.record_tool_outcome({"name": "read_file", "arguments": {"path": "src/big_mod.py"}}, r_dup)
                self.assertTrue(any("ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX" in ln for ln in pol.round_trace))

                # 4. kv_w0_pin routes through kernel.update_working_memory (mounts w0_working_memory brick!)
                w0_res = tb.kv_w0_pin(key="inv_score", value="compute_score doubles input", kind="decision")
                self.assertTrue(w0_res["ok"])
                self.assertTrue(any(b.get("id") == "w0_working_memory" for b in kernel.active_bricks))

                # 5. All 4 previously crashing unified KV-OS tools + kv.update_memory & kv.apply_ids pass with 0 errors!
                reg = kernel.tool_registry
                res_mem = reg.dispatch_unified_tool("mem.search", {"query": "compute_score"}, actor="agent")
                self.assertTrue(res_mem and res_mem["ok"])
                res_cat = reg.dispatch_unified_tool("catalog.query", {"table": "bricks", "limit": 5}, actor="agent")
                self.assertTrue(res_cat and res_cat["ok"])
                res_sub = reg.dispatch_unified_tool("kv.mount_subdoc", {"path": "src/big_mod.py", "query": "compute_score"}, actor="agent")
                self.assertTrue(res_sub and res_sub["ok"])
                res_kb = reg.dispatch_unified_tool("docs_kb.search", {"query": "KVLink"}, actor="agent")
                self.assertTrue(res_kb and res_kb["ok"])
                res_w0 = reg.dispatch_unified_tool("kv.update_memory", {"ops": [{"op": "add", "section": "verified_facts", "id": "f_test", "text": "verified"}]}, actor="agent")
                self.assertTrue(res_w0 and res_w0["ok"])
                res_app = reg.dispatch_unified_tool("kv.apply_ids", {"action": "pin", "ids": ["src/big_mod.py"]}, actor="agent")
                self.assertTrue(res_app and res_app["ok"])

                # 6. Own-Eyes Dogfood Catches: no `[tool_call]` in-context poisoning + bracket tag recovery + Lens Patch respects kv_offload!
                from kvlink.studio.agent_policy import parse_coding_tool_calls
                pol.record_assistant_reply('Fixing now.\n<tool_call>{"name":"read_file","arguments":{"path":"src/big_mod.py"}}</tool_call>')
                self.assertFalse(any("[tool_call]" in ln for ln in pol.round_trace))

                rec_calls, rec_errs = parse_coding_tool_calls(
                    'Applying fix.\n[tool_call]\n{"name":"edit_file","arguments":{"path":"src/big_mod.py","old_text":"a","new_text":"b"}}\n</tool_call>'
                )
                self.assertEqual(rec_errs, [])
                self.assertEqual(len(rec_calls), 1)
                self.assertEqual(rec_calls[0]["name"], "edit_file")

                # Offload big_mod.py to RAM_WARM vault and verify Lens Patch does NOT immediately fight kv_offload!
                tb.kv_offload(path="src/big_mod.py")
                lp = kernel.compute_lens_patch_recommendation([
                    {"track": "tools", "label": "kv_offload (src/big_mod.py)", "touched_files": ["src/big_mod.py"]},
                ])
                self.assertFalse(any(p.get("file") == "src/big_mod.py" for p in lp.get("promote") or []))
            finally:
                if getattr(kernel, "time_machine", None) is not None:
                    kernel.time_machine.close()

    def test_pr25_kvos_v31_multiturn_native_tools_and_cutoff_recovery(self) -> None:
        from kvlink.studio.agent_policy import (
            CodingAgentRunner,
            KVOSPolicy,
            format_openai_tools,
            render_qwen_tools_system_prompt,
        )
        from kvlink.studio.coding_tools import CodingToolbox

        class _NativeHeliosMock(_FakeKVAdapter):
            name = "helios"
            supports_kv_bricks = True
            supports_brick_ids = True

            def __init__(self, turns: list[dict[str, Any]]) -> None:
                super().__init__(supports_kv=True)
                self._turns = list(turns)
                self.stream_calls: list[dict[str, Any]] = []
                self.extract_sys_prompts: list[str] = []

            def capabilities(self) -> dict[str, Any]:
                return {**super().capabilities(), "supports_native_tool_calls": True}

            def extract_brick(
                self,
                brick_id: str,
                body_text: str = "",
                system_prompt: str = "",
                primer_text: str | None = None,
                model_id: str = "",
                **kwargs: Any,
            ) -> dict[str, Any]:
                self.extract_sys_prompts.append(system_prompt)
                return super().extract_brick(brick_id, content=body_text, body_text=body_text)

            def stream_completion(self, **kwargs: Any):
                self.stream_calls.append(kwargs)
                turn = self._turns.pop(0) if self._turns else {"content": "done", "finish_reason": "stop"}
                if turn.get("think"):
                    yield {"type": "think", "delta": turn["think"], "tokens": int(turn.get("think_tokens", 10))}
                if turn.get("content"):
                    yield {"type": "content", "delta": turn["content"]}
                if turn.get("tool_calls"):
                    yield {"type": "tool_calls", "tool_calls": turn["tool_calls"]}
                yield {
                    "type": "done",
                    "completion_tokens": int(turn.get("completion_tokens", 20)),
                    "think_tokens": int(turn.get("think_tokens", 10)),
                    "finish_reason": str(turn.get("finish_reason", "stop")),
                    "closed_think": turn.get("closed_think", True),
                    "ttft_ms": 12.0,
                }

        with tempfile.TemporaryDirectory(prefix="kvlink_pr25_") as td:
            ws = Path(td)
            pad = "\n".join(f"// pad line {i:03d} for brick size" for i in range(45))
            (ws / "a.js").write_text(f"export const A = 1;\n{pad}\n", encoding="utf-8")
            (ws / "b.js").write_text(f"export const B = 2;\n{pad}\n", encoding="utf-8")

            big_code = "export const BIG = 1;\n" + ("\n".join(f"export const K{i} = {i};" for i in range(60)))
            adapter = _NativeHeliosMock([
                # Round 1: Native tool calls to read a.js + b.js (forming T0 + 2 bricks!)
                {
                    "think": "Inspecting workspace files.",
                    "tool_calls": [
                        {"id": "c_r1_1", "name": "read_file", "arguments": {"path": "a.js"}},
                        {"id": "c_r1_2", "name": "read_file", "arguments": {"path": "b.js"}},
                    ],
                    "finish_reason": "tool_calls",
                },
                # Round 2: Write big c.js via native tool_call (with T0 + a.js + b.js in KV prefix!)
                {
                    "think": "Writing c.js now.",
                    "tool_calls": [
                        {"id": "c_r2_1", "name": "write_file", "arguments": {"path": "c.js", "content": big_code}},
                    ],
                    "finish_reason": "tool_calls",
                },
                # Round 3: Simulated 64k cutoff with 0 tool calls -> MUST trigger automatic cutoff_recovery!
                {
                    "think": "Spiraling...",
                    "think_tokens": 65536,
                    "completion_tokens": 65536,
                    "finish_reason": "length",
                    "closed_think": False,
                },
                # Round 4: Recovers after cutoff nudge and writes final file + completes!
                {
                    "think": "Recovered cleanly.",
                    "content": "All modules written and verified.",
                    "finish_reason": "stop",
                },
            ])
            kernel = StudioKernel(workspace_root=ws, adapter=adapter)
            try:
                runner = CodingAgentRunner(
                    kernel,
                    mode="kv_os",
                    max_rounds=8,
                    auto_approve_writes=True,
                    auto_approve_commands=True,
                    loop_breaker_mode="nudge",
                )
                events = list(runner.run("Build c.js from a.js and b.js"))
                ev_names = [n for n, _ in events]
                done_ev = [p for n, p in events if n == "done"][-1]

                # 1. Native tools forwarded to adapter AND written out behind the files, not in front of them
                self.assertEqual(len(adapter.stream_calls), 4)
                self.assertTrue(adapter.stream_calls[0].get("tools"))
                for _ in range(500):  # the files are stored after the answer
                    if not kernel._to_store:
                        break
                    time.sleep(0.02)
                self.assertFalse(any("<tools>" in sp for sp in adapter.extract_sys_prompts))
                for call in adapter.stream_calls:  # also when the first files are stored in the middle of the run
                    told = call["messages"][1]["content"]
                    self.assertEqual("<tools>" in told and "write_file" in told, bool(call.get("tail_only")))
                self.assertTrue(adapter.extract_sys_prompts)

                # 2. True multi-turn messages preserved across rounds (user -> assistant(tool_calls) -> tool -> ...)
                r2_msgs = adapter.stream_calls[1]["messages"]
                self.assertGreaterEqual(len(r2_msgs), 5)
                self.assertEqual(r2_msgs[2]["role"], "assistant")
                self.assertTrue(r2_msgs[2].get("tool_calls"))
                self.assertEqual(r2_msgs[3]["role"], "tool")
                self.assertEqual(r2_msgs[3]["tool_call_id"], "c_r1_1")

                # 3. Law #20 guard: recent write_file tool_call args MUST remain verbatim (zero stub poisoning!),
                # and strictly-older (>keep_recent_turns) bulky write_file turns fold to plain prose summaries (no fake tool_calls)!
                r4_msgs = adapter.stream_calls[3]["messages"]
                asst_write_msg = next(m for m in r4_msgs if m.get("role") == "assistant" and any(tc["function"]["name"] == "write_file" for tc in (m.get("tool_calls") or [])))
                self.assertIn("export const BIG = 1;", asst_write_msg["tool_calls"][0]["function"]["arguments"])
                self.assertNotIn("compacted from turn tail", asst_write_msg["tool_calls"][0]["function"]["arguments"])

                # Verify folding when strictly older than keep_recent_turns (user-side folded notes, zero fake assistant prose!)
                runner.policy._compact_older_tail_write_args(keep_recent_turns=0)
                self.assertTrue(any("wrote c.js" in ln for ln in runner.policy._folded_step_notes))
                self.assertFalse(any(m.get("role") == "assistant" and "Completed earlier step:" in str(m.get("content") or "") for m in runner.policy.session_tail))
                self.assertFalse(any("compacted from turn tail" in json.dumps(m) for m in runner.policy.session_tail))

                # 4. Cutoff auto-recovery fired on Round 3 and completed cleanly on Round 4!
                self.assertIn("cutoff_recovery", ev_names)
                self.assertTrue(done_ev["ok"])
                self.assertFalse(done_ev["incomplete_cutoff"])
                self.assertEqual(done_ev["cutoff_recoveries"], 1)
                self.assertEqual(done_ev["cutoffs"], 1)
                self.assertTrue((ws / "c.js").exists())

                # 5. Helper schema check
                tools_fmt = format_openai_tools(CodingToolbox(kernel, mode="kv_os").tool_specs(include_kv_tools=True))
                sys_q = render_qwen_tools_system_prompt("Base sys.", tools_fmt)
                self.assertIn("<tools>", sys_q)
                self.assertIn("<function={function-name}>", sys_q)
            finally:
                if getattr(kernel, "time_machine", None) is not None:
                    kernel.time_machine.close()


if __name__ == "__main__":
    unittest.main()
