"""Focused CPU-only regressions for Pilot Change #1 (Studio & join_table correctness)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from kvlink.join_table import ensure_warm_manifold_floor
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import (
    CodingAgentRunner,
    KVOSPolicy,
    MIN_THINKING_MAX_TOKENS,
)
from kvlink.studio.coding_ab import CodingABCoordinator
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.kernel import StudioKernel


class _OfflineHeliosRegistry(HeliosAdapter):
    """In-memory Helios registry supporting extract, offload, reload, and evict with partial success."""

    def __init__(self, root: Path) -> None:
        super().__init__("offline://registry", weights_dir=root, nvme_root=root)
        self.rows: dict[str, int] = {}
        self.vault: dict[str, int] = {}
        self.extractions = 0
        self.evict_calls: list[list[str]] = []
        self.partial_offload_drop: set[str] = set()
        self.partial_reload_drop: set[str] = set()

    def list_engine_bricks(self) -> dict[str, Any]:
        return {"status": 200, "data": {"bricks": [{"brick_id": k} for k in self.rows]}}

    def metrics(self) -> dict[str, Any]:
        return {}

    def vram_map(self) -> dict[str, Any]:
        return {}

    def health(self) -> dict[str, Any]:
        return {"ok": True, "live": True, "adapter": "helios", "model_id": "model"}

    def _post(self, path: str, payload: dict[str, Any], timeout: int = 180) -> tuple[int, dict[str, Any]]:
        if path == "/v1/kv/extract":
            self.extractions += 1
            bid = payload["brick_id"]
            self.rows[bid] = self.extractions
            return 200, {"n_pages": 2, "n_tokens": 110}
        if path == "/v1/kv/evict":
            bids = list(payload["brick_ids"])
            self.evict_calls.append(bids)
            evicted = 0
            for key in bids:
                if key in self.rows:
                    self.rows.pop(key, None)
                    evicted += 1
            return 200, {"evicted": evicted, "remaining": len(self.rows)}
        if path == "/v1/kv/offload":
            offloaded: list[str] = []
            for key in payload["brick_ids"]:
                if key in self.rows and key not in self.partial_offload_drop:
                    self.vault[key] = self.rows.pop(key)
                    offloaded.append(key)
            return 200, {"offloaded": offloaded, "target": payload.get("target", "ram")}
        if path == "/v1/kv/reload":
            reloaded: list[str] = []
            for key in payload["brick_ids"]:
                if key in self.vault and key not in self.partial_reload_drop:
                    self.rows[key] = self.vault.pop(key)
                    reloaded.append(key)
            return 200, {"reloaded": reloaded}
        if path == "/tokenize":  # a server without a tokenizer
            return 404, {}
        raise AssertionError(f"Unexpected endpoint: {path}")

    def stream_completion(self, **kwargs: Any):
        yield {"type": "content", "delta": "All checks complete."}
        yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}


class TestFlushDirtyBricksGuardrailAndIO(unittest.TestCase):
    def test_post_answer_binary_and_io_errors_preserve_policy_retain_dirty_and_emit_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            clean_file = ws / "good.py"
            clean_file.write_text("VALUE = 1\n", encoding="utf-8")
            bad_bin = ws / "artifact.bin"
            bad_bin.write_text("initial text\n", encoding="utf-8")
            io_file = ws / "flaky.py"
            io_file.write_text("X = 1\n", encoding="utf-8")

            adapter = _OfflineHeliosRegistry(root)
            kernel = StudioKernel(ws, adapter=adapter, state_dir=root / "state")
            runner = CodingAgentRunner(
                kernel,
                mode="kv_os",
                max_rounds=2,
                auto_approve_writes=True,
                auto_approve_commands=True,
            )
            policy = runner.policy
            assert isinstance(policy, KVOSPolicy)

            # Round 1: write_file on good.py & artifact.bin & flaky.py (records them in _dirty_files),
            # then mutate artifact.bin to binary bytes before Round 2 emits the final answer!
            call_idx = 0

            def scripted_stream(**kwargs: Any):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    yield {
                        "type": "content",
                        "delta": (
                            '<tool_call>{"name":"write_file","arguments":{"path":"good.py","content":"VALUE = 2\\n"}}</tool_call>'
                            '<tool_call>{"name":"write_file","arguments":{"path":"artifact.bin","content":"temp\\n"}}</tool_call>'
                            '<tool_call>{"name":"write_file","arguments":{"path":"flaky.py","content":"X = 2\\n"}}</tool_call>'
                        ),
                    }
                    yield {"type": "done", "completion_tokens": 20, "finish_reason": "stop"}
                else:
                    # Simulate external/shell corruption of artifact.bin into binary right before turn exit.
                    bad_bin.write_bytes(b"\x00\x01\x02binary-payload\x00")
                    yield {"type": "content", "delta": "All checks complete."}
                    yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}

            orig_safe_read = kernel.guardrails.safe_read_text

            def flaky_safe_read(rel_path: str, *args: Any, **kwargs: Any):
                if str(rel_path).endswith("flaky.py") and call_idx >= 2:
                    raise OSError("simulated transient read I/O error")
                return orig_safe_read(rel_path, *args, **kwargs)

            with (
                patch.object(adapter, "stream_completion", side_effect=scripted_stream),
                patch.object(kernel.guardrails, "safe_read_text", side_effect=flaky_safe_read),
            ):
                events = list(runner.run("Update files and summarize."))

            # Terminal `done` event MUST be preserved after final answer.
            self.assertEqual(events[-1][0], "done")
            receipt = events[-1][1]
            self.assertTrue(receipt["ok"])
            self.assertIn("All checks complete.", receipt["final_text"])

            # Policy must NOT be suppressed: binary & I/O-failing files must NOT be mounted.
            mounted_paths = {b.get("file") for b in kernel.active_bricks if b.get("file")}
            self.assertIn("good.py", mounted_paths)
            self.assertNotIn("artifact.bin", mounted_paths)
            self.assertNotIn("flaky.py", mounted_paths)

            # Access denial & I/O errors must be explicitly recorded and dirty state retained for retry.
            flush_errors = receipt.get("flush_errors") or []
            err_by_path = {e["path"]: e for e in flush_errors}
            self.assertEqual(set(err_by_path.keys()), {"artifact.bin", "flaky.py"})
            self.assertEqual(err_by_path["artifact.bin"]["kind"], "access_denied")
            self.assertEqual(err_by_path["flaky.py"]["kind"], "io_error")
            self.assertEqual(policy._dirty_files, {"artifact.bin", "flaky.py"})
            self.assertEqual(set(receipt.get("retained_dirty_files") or []), {"artifact.bin", "flaky.py"})

            # Once files become valid text and readable again, a follow-up turn preserves retained
            # _dirty_files across start_request() and flushes them cleanly on exit!
            bad_bin.write_text("TEXT_NOW = True\n", encoding="utf-8")
            events_turn2 = list(runner.run("Confirm workspace clean."))
            self.assertEqual(events_turn2[-1][0], "done")
            receipt2 = events_turn2[-1][1]
            self.assertEqual(receipt2.get("flush_errors"), [])
            self.assertEqual(receipt2.get("retained_dirty_files"), [])
            self.assertEqual(policy._dirty_files, set())
            mounted_after_retry = {b.get("file") for b in kernel.active_bricks if b.get("file")}
            self.assertIn("artifact.bin", mounted_after_retry)
            self.assertIn("flaky.py", mounted_after_retry)

    def test_symlink_escape_rejected_by_guardrail_and_retained_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            outside = root / "secret.txt"
            outside.write_text("TOP_SECRET\n", encoding="utf-8")
            link = ws / "escaped.py"
            link.symlink_to(outside)

            adapter = _OfflineHeliosRegistry(root)
            kernel = StudioKernel(ws, adapter=adapter, state_dir=root / "state")
            policy = KVOSPolicy(kernel, [])
            policy._dirty_files.add("escaped.py")

            # Verify guardrail itself still denies the symlink.
            with self.assertRaises(AccessDeniedByGuardrail):
                kernel.guardrails.safe_read_text("escaped.py", actor="agent", max_bytes=None)

            res = policy.flush_dirty_bricks(sync=False)
            self.assertEqual(len(res["failed_files"]), 1)
            self.assertEqual(res["failed_files"][0]["path"], "escaped.py")
            self.assertEqual(res["failed_files"][0]["kind"], "access_denied")
            self.assertIn("escaped.py", policy._dirty_files)
            self.assertNotIn("escaped.py", {b.get("file") for b in kernel.active_bricks})

    def test_mid_turn_checkpoint_does_not_compact_tail_when_flush_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            bad_bin = ws / "bad.bin"
            bad_bin.write_text("seed\n", encoding="utf-8")

            adapter = _OfflineHeliosRegistry(root)
            kernel = StudioKernel(ws, adapter=adapter, state_dir=root / "state")
            runner = CodingAgentRunner(
                kernel,
                mode="kv_os",
                max_rounds=7,
                auto_approve_writes=True,
                auto_approve_commands=True,
            )
            policy = runner.policy
            assert isinstance(policy, KVOSPolicy)

            call_idx = 0
            original_compose = policy.compose

            def scripted_stream(**kwargs: Any):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    yield {
                        "type": "content",
                        "delta": '<tool_call>{"name":"write_file","arguments":{"path":"bad.bin","content":"v2\\n"}}</tool_call>',
                    }
                    yield {"type": "done", "completion_tokens": 12, "finish_reason": "stop"}
                elif call_idx <= 5:
                    if call_idx == 2:
                        # Corrupt bad.bin into binary so checkpoint flush fails mid-turn.
                        bad_bin.write_bytes(b"\x00\x01\x02binary")
                    yield {
                        "type": "content",
                        "delta": '<tool_call>{"name":"list_files","arguments":{}}</tool_call>',
                    }
                    yield {"type": "done", "completion_tokens": 10, "finish_reason": "stop"}
                else:
                    yield {"type": "content", "delta": "Finished safely."}
                    yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}

            def high_prompt_on_round_6():
                req = original_compose()
                if call_idx == 5:
                    req.prompt_tokens = policy.compact_high_water + 1
                return req

            with (
                patch.object(adapter, "stream_completion", side_effect=scripted_stream),
                patch.object(policy, "compose", side_effect=high_prompt_on_round_6),
            ):
                events = list(runner.run("Run multi-step turn"))

            self.assertEqual(events[-1][0], "done")
            receipt = events[-1][1]
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["compactions"], 0)
            # All 5 tool-call exchanges must remain intact in session_tail (never compacted away on flush failure).
            self.assertGreaterEqual(len(policy.session_tail), 10)
            self.assertIn("bad.bin", policy._dirty_files)
            mid_reliefs = [d for e, d in events if e == "context_relief" and "trigger_prompt_tokens" in d]
            self.assertTrue(mid_reliefs)
            self.assertEqual(mid_reliefs[0]["failed_files"][0]["path"], "bad.bin")


class TestOffloadReloadAndReaderOwnership(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.adapter = _OfflineHeliosRegistry(self.root)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        (self.ws / "a.py").write_text("alpha_value = 1\n" * 160, encoding="utf-8")
        (self.ws / "b.py").write_text("beta_value = 2\n" * 160, encoding="utf-8")

    def _sync(self, kernel: StudioKernel) -> dict[str, Any]:
        return kernel.sync_kv(skip_mount=True, system_prompt="system")

    def test_offload_reload_adopt_and_evict_with_shared_readers(self) -> None:
        ka = StudioKernel(self.ws, adapter=self.adapter, state_dir=self.root / "ka")
        kb = StudioKernel(self.ws, adapter=self.adapter, state_dir=self.root / "kb")

        with ka.defer_kv_sync():
            ka.mount_file("a.py")
        _, h_a = self._sync(ka)["helios_brick_ids"]
        self.assertIn(h_a, self.adapter.rows)

        # Offload to RAM vault; ka drops active mount. Vault owns h_a (NOT evicted).
        off = self.adapter.offload_bricks([h_a], target="ram")
        self.assertTrue(off["ok"])
        self.adapter.release_reader(ka)
        self.assertNotIn(h_a, self.adapter.rows)
        self.assertIn(h_a, self.adapter.vault)

        # Reload back into VRAM_WARM.
        rel = self.adapter.reload_bricks([h_a])
        self.assertTrue(rel["ok"])
        self.assertIn(h_a, self.adapter.rows)

        # Sibling reader kb syncing an unrelated brick before ka adopts h_a MUST NOT evict h_a!
        with kb.defer_kv_sync():
            kb.mount_file("b.py")
        _, h_b = self._sync(kb)["helios_brick_ids"]
        self.assertIn(h_a, self.adapter.rows, "Sibling finish_plan prematurely evicted freshly reloaded brick")
        self.assertIn(h_b, self.adapter.rows)

        # Both ka and kb adopt h_a via finish_plan (fast-reload path).
        plan_a = self.adapter.begin_plan()
        self.adapter.finish_plan(plan_a, ka, [h_a])
        plan_b = self.adapter.begin_plan()
        self.adapter.finish_plan(plan_b, kb, [h_a, h_b])

        # Releasing ka keeps h_a alive for kb.
        self.adapter.release_reader(ka)
        self.assertIn(h_a, self.adapter.rows)

        # Releasing kb retires BOTH h_a (reloaded) and h_b — zero VRAM leak!
        self.adapter.release_reader(kb)
        self.assertNotIn(h_a, self.adapter.rows, "Reloaded brick leaked in VRAM after last reader released")
        self.assertNotIn(h_b, self.adapter.rows)

    def test_partial_offload_and_partial_reload_ownership(self) -> None:
        ka = StudioKernel(self.ws, adapter=self.adapter, state_dir=self.root / "ka")
        with ka.defer_kv_sync():
            ka.mount_file("a.py")
            ka.mount_file("b.py")
        synced_ids = self._sync(ka)["helios_brick_ids"]
        h_a = next(h for h in synced_ids if "_a_py_" in h)
        h_b = next(h for h in synced_ids if "_b_py_" in h)

        # Partial offload: server offloads only h_a, refuses h_b.
        self.adapter.partial_offload_drop.add(h_b)
        off = self.adapter.offload_bricks([h_a, h_b], target="ram")
        self.assertTrue(off["ok"])
        self.assertIn(h_a, self.adapter.vault)
        self.assertIn(h_b, self.adapter.rows)

        # Releasing ka MUST still evict h_b (was NOT offloaded!), while leaving h_a in vault.
        self.adapter.release_reader(ka)
        self.assertNotIn(h_b, self.adapter.rows, "Un-offloaded handle leaked after partial offload")
        self.assertIn(h_a, self.adapter.vault)

        # Partial reload: request reload of [h_a, "missing_h"], server only reloads h_a.
        self.adapter.partial_reload_drop.add("missing_h")
        rel = self.adapter.reload_bricks([h_a, "missing_h"])
        self.assertTrue(rel["ok"])
        self.assertIn(h_a, self.adapter.rows)
        self.assertNotIn("missing_h", self.adapter._reloaded)
        self.assertNotIn("missing_h", self.adapter._managed)

        # If Helios restarts while h_a is reloaded (not yet mounted), begin_plan invalidates it.
        self.adapter.rows.clear()
        plan = self.adapter.begin_plan()
        self.adapter.finish_plan(plan, ka, [])
        self.assertNotIn(h_a, self.adapter._reloaded)

    def test_coding_ab_releases_aux_kernels_on_reset_trial_dir_switch_and_close(self) -> None:
        dir_primary = self.root / "primary"
        dir_a1 = self.root / "dir_a1"
        dir_a2 = self.root / "dir_a2"
        for d, txt in ((dir_primary, "P = 0\n" * 80), (dir_a1, "A1 = 1\n" * 80), (dir_a2, "A2 = 2\n" * 80)):
            d.mkdir()
            (d / "mod.py").write_text(txt, encoding="utf-8")

        primary = StudioKernel(dir_primary, adapter=self.adapter, state_dir=self.root / "state")
        coord = CodingABCoordinator(primary)
        self.addCleanup(coord.close)

        # Mount a brick on primary (must stay alive across aux kernel cleanup).
        with primary.defer_kv_sync():
            primary.mount_file("mod.py")
        t0_primary, h_primary = self._sync(primary)["helios_brick_ids"]

        # Create aux kernel for dir_a1 and mount its brick.
        k1 = coord._get_kernel_for_dir(dir_a1)
        with k1.defer_kv_sync():
            k1.mount_file("mod.py")
        t0_a1, h_a1 = self._sync(k1)["helios_brick_ids"]
        self.assertEqual(set(self.adapter.rows), {t0_primary, h_primary, t0_a1, h_a1})

        # Switching dir_a -> dir_a2 releases dir_a1's aux kernel and evicts h_a1, keeping h_primary.
        coord.configure({"dir_a": str(dir_a2)})
        self.assertNotIn(h_a1, self.adapter.rows)
        self.assertIn(h_primary, self.adapter.rows)

        # Mount brick on dir_a2, then reset session -> releases dir_a2 aux kernel.
        k2 = coord._get_kernel_for_dir(dir_a2)
        with k2.defer_kv_sync():
            k2.mount_file("mod.py")
        t0_a2, h_a2 = self._sync(k2)["helios_brick_ids"]
        self.assertEqual(set(self.adapter.rows), {t0_primary, h_primary, t0_a2, h_a2})
        coord.configure({"reset": True})
        self.assertNotIn(h_a2, self.adapter.rows)
        self.assertIn(h_primary, self.adapter.rows)

        # Mount brick on another aux kernel, start a matched trial -> releases prior aux kernel.
        k3 = coord._get_kernel_for_dir(dir_a1)
        with k3.defer_kv_sync():
            k3.mount_file("mod.py")
        _, h_a3 = self._sync(k3)["helios_brick_ids"]
        self.assertIn(h_a3, self.adapter.rows)
        with (
            patch.object(coord, "_selected_pi", return_value={"available": True, "path": "/usr/bin/pi", "version": "1.9.0"}),
            patch.object(coord, "_adapter_endpoint_info", return_value={"live_http": True, "base_url": "http://127.0.0.1:8010", "model_id": "model", "api_key": ""}),
        ):
            coord.configure({"matched_trial": True, "dir_a": str(dir_a2), "allow_shell": False})
        self.assertNotIn(h_a3, self.adapter.rows)
        self.assertIn(h_primary, self.adapter.rows)

        # Mount brick on the trial's dir_a aux kernel, then close coordinator -> releases aux kernel.
        trial_dir_a = Path(coord._session["dir_a"])
        k4 = coord._get_kernel_for_dir(trial_dir_a)
        with k4.defer_kv_sync():
            k4.mount_file("mod.py")
        _, h_a4 = self._sync(k4)["helios_brick_ids"]
        self.assertIn(h_a4, self.adapter.rows)
        coord.close()
        self.assertNotIn(h_a4, self.adapter.rows)
        self.assertIn(h_primary, self.adapter.rows)


class TestCompactionBoundaries(unittest.TestCase):
    def test_lowered_n_ctx_scales_default_compact_high_water_without_weakening_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _OfflineHeliosRegistry(root)
            kernel = StudioKernel(root, adapter=adapter, state_dir=root / "state")

            # Omitting compact_high_water with legacy n_ctx=196608 MUST succeed cleanly.
            p = KVOSPolicy(kernel, [], n_ctx=196608, output_floor=MIN_THINKING_MAX_TOKENS)
            self.assertGreater(p.compact_high_water, 0)
            self.assertLess(p.compact_high_water, 196608 - MIN_THINKING_MAX_TOKENS)

            r = CodingAgentRunner(kernel, n_ctx=196608)
            self.assertGreater(r.policy.compact_high_water, 0)
            self.assertLess(r.policy.compact_high_water, 196608 - r.max_tokens)

            # Explicit out-of-range compact_high_water MUST still raise ValueError.
            with self.assertRaises(ValueError):
                CodingAgentRunner(kernel, n_ctx=196608, compact_high_water=180224)

            # Coordinator configure with n_ctx=196608 alone succeeds with scaled default.
            coord = CodingABCoordinator(kernel)
            self.addCleanup(coord.close)
            st = coord.configure({"left_controls": {"n_ctx": 196608}})
            lc = st["session"]["left_controls"]
            self.assertEqual(lc["n_ctx"], 196608)
            self.assertLess(lc["compact_high_water"], 196608 - r.max_tokens)

            # Tight explicit compact_high_water valid for 65536 fails cleanly upfront if run_ab_turn asks for larger max_tokens.
            coord.configure({"left_controls": {"n_ctx": 196608, "compact_high_water": 130000}})
            with self.assertRaises(ValueError):
                list(coord.run_ab_turn("Check", target="left", max_rounds=1, max_tokens=69632))


class TestJoinTableEmptyFileIndexing(unittest.TestCase):
    def test_ensure_warm_manifold_floor_ignores_leading_empty_files_in_ast_summary(self) -> None:
        mounted_files = [
            ("empty.py", ""),
            ("a.py", "# alpha module\ndef alpha_only():\n    return 1\n"),
            ("b.py", "# beta module\ndef beta_only():\n    return 2\n"),
        ]
        # Force high min_tokens so the AST summary fallback branch executes for both files.
        warm = ensure_warm_manifold_floor("Short header.", mounted_files, min_tokens=160)
        summary_lines = [ln for ln in warm.splitlines() if "summary:" in ln]
        self.assertTrue(summary_lines, "Expected AST summary fallback lines to be emitted")
        a_summaries = [ln for ln in summary_lines if "[a.py]" in ln]
        b_summaries = [ln for ln in summary_lines if "[b.py]" in ln]
        self.assertTrue(a_summaries and b_summaries)
        for ln in a_summaries:
            self.assertIn("def alpha_only", ln)
            self.assertNotIn("def beta_only", ln)
        for ln in b_summaries:
            self.assertIn("def beta_only", ln)
            self.assertNotIn("def alpha_only", ln)


if __name__ == "__main__":
    unittest.main()
