"""Comprehensive unit & integration tests for Seam 1 (Auto-Router v2, Auto K-Regime
Compose Policy, KVB2OFFL Block-4 NoPE IDX_K parser) and Seam 2 MVP (AST-CoW Watcher,
75%-Fill Context Lifecycle Watchdog, Contrastive Residual Delta-Harvesting,
Subagent-Close Delta Harvester, Zero-Trace Seam 3 Telemetry, HTTP REST + MCP JSON-RPC 2.0).

Pure-stdlib `unittest` compatible (zero torch import; runs under both `python3 -m unittest`
and `pytest` with NumPy).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib import error as urlerror, request as urlrequest

from kvlink.studio import (
    AgentTelemetryLog,
    AutoRouterV2,
    ContextLifecycleManager,
    DEFAULT_GATEWAY_MAX_TOKENS,
    DEFAULT_QWEN4_SIGREG_CHECKPOINT,
    HippocampalIndex,
    SIGRegProjector,
    StudioKernel,
    SUPER_SCOUT_TOKEN_THRESHOLD,
    TELEMETRY_ALLOWED_FIELDS,
    WorkspaceCoWTracker,
    extract_nope_idxk_from_kvb2_bytes,
    parse_kvb2_offload_bytes,
    register_kvb2_offload_brick,
    select_compose_mode,
)
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.config_registry import CONFIG_FIELDS, CONFIG_PRESETS, FIELD_BY_KEY
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer, TOOL_BY_NAME, TOOL_DEFINITIONS
from kvlink.studio.server import StudioHTTPServer


def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u32 >> 16) & 0xFFFF


def _build_synthetic_kvb2_offload_bytes(
    *,
    brick_id: str = "kvb_test_0",
    n_pages: int = 2,
    n_qsa_layers: int = 10,
    nope_base_val: float = 1.5,
    rope_val: float = -3.0,
) -> bytes:
    """Synthesize a valid Flare `KVB2OFFL` v1 container matching Qwen4-35B-A3B layout."""
    # Mix full KV planes (32768 B/page) and 10 selector planes (4096 B/page = 16 rec * 128 BF16)
    plane_unit_bytes: list[int] = []
    plane_blobs: list[bytes] = []
    n_records = 16 * n_pages
    for layer_i in range(n_qsa_layers):
        # Dummy key plane (32768 B/page)
        plane_unit_bytes.append(32768)
        plane_blobs.append(b"\x00" * (32768 * n_pages))
        # Selector plane (4096 B/page -> 16 records/page * 128 BF16 values)
        plane_unit_bytes.append(4096)
        u16_vals: list[int] = []
        r_u16 = _f32_to_bf16_u16(rope_val)
        n_u16 = _f32_to_bf16_u16(nope_base_val + 0.25 * layer_i)
        sink_u16 = _f32_to_bf16_u16(99.0)  # Large sink outlier in first 4 records
        for rec_i in range(n_records):
            val_u16 = sink_u16 if rec_i < 4 else n_u16
            u16_vals.extend([r_u16] * 64)
            u16_vals.extend([val_u16] * 64)
        plane_blobs.append(struct.pack(f"<{len(u16_vals)}H", *u16_vals))

    pages_blob = b"".join(plane_blobs)
    header = {
        "brick_id": brick_id,
        "n_pages": n_pages,
        "plane_unit_bytes": plane_unit_bytes,
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    return (
        b"KVB2OFFL"
        + struct.pack("<II", 1, len(hdr_bytes))
        + hdr_bytes
        + struct.pack("<Q", len(pages_blob))
        + pages_blob
    )


class TestSeam1AutoRouterAndKVB2(unittest.TestCase):
    """Seam 1: Zero-torch import, 5 blind ingest branches, K-regime compose, KVB2OFFL parser."""

    def test_zero_torch_imported(self) -> None:
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys; "
            "import kvlink.studio, kvlink.studio.auto_router, kvlink.studio.agent_gateway, "
            "kvlink.studio.mcp_server, kvlink.studio.server; "
            "assert 'torch' not in sys.modules, 'torch must not be imported at import time'"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")

    def test_auto_k_regime_compose_mode_law(self) -> None:
        for k in (1, 2):
            self.assertEqual(select_compose_mode(k), "naive_last")
        for k in (3, 4, 7):
            self.assertEqual(select_compose_mode(k), "decay_blend")
        for k in (8, 10, 16, 32):
            self.assertEqual(select_compose_mode(k), "jepa_gdn_ortho_sym_norm")
        # Explicit overrides honored
        self.assertEqual(select_compose_mode(8, requested="decay_blend"), "decay_blend")
        self.assertEqual(select_compose_mode(2, requested="naive_last"), "naive_last")
        # Custom threshold honored
        self.assertEqual(select_compose_mode(6, k_threshold=6), "jepa_gdn_ortho_sym_norm")

    def test_branch1_superscout_hive_over_786k(self) -> None:
        router = AutoRouterV2()
        plan = router.classify_document_blind("long archive text", est_tokens=SUPER_SCOUT_TOKEN_THRESHOLD + 1)
        self.assertEqual(plan.strategy, "k8_superscout_hive")
        self.assertEqual(plan.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(plan.k_bricks, 8)
        self.assertEqual(plan.peak_pages_cap, 16384)
        self.assertTrue(plan.l3_uncapped)

    def test_branch2_compact_json_player_agent_k1_unsplit(self) -> None:
        router = AutoRouterV2()
        agent_json = json.dumps({
            "round_records": [{"round": 1, "winner": "p1"}],
            "player_data": [
                {"id": f"p{i}", "actions": ["bid", "pass"], "score": i * 10}
                for i in range(6)
            ],
        })
        plan = router.classify_document_blind(agent_json, est_tokens=28_500)
        self.assertEqual(plan.strategy, "k1_unsplit_agent")
        self.assertEqual(plan.compose_mode, "naive_last")
        self.assertEqual(plan.k_bricks, 1)
        self.assertEqual(plan.turn_boundary_method, "json_player_boundary")

        # Same player JSON > 96,000 tok falls through to k4_turn_overlap
        plan_large = router.classify_document_blind(agent_json, est_tokens=110_000)
        self.assertEqual(plan_large.strategy, "k4_turn_overlap")
        self.assertEqual(plan_large.k_bricks, 4)
        self.assertEqual(plan_large.overlap_tokens, 512)

    def test_branch3_dialogue_session_and_speaker_turn_overlap(self) -> None:
        router = AutoRouterV2()
        session_json = json.dumps({
            "session_date": "2026-12-16",
            "haystack_sessions": [
                [{"role": "user", "content": f"Hi session {i}"}, {"role": "assistant", "content": f"Reply {i}"}]
                for i in range(6)
            ],
        })
        plan = router.classify_document_blind(session_json, est_tokens=120_000)
        self.assertEqual(plan.strategy, "k4_turn_overlap")
        self.assertEqual(plan.compose_mode, "decay_blend")
        self.assertEqual(plan.k_bricks, 4)
        self.assertEqual(plan.overlap_tokens, 512)
        self.assertEqual(plan.turn_boundary_method, "json_session_boundary")

        # Plain-text multi-turn speaker dialogue (>= 8 turns)
        turns = "\n".join(
            f"User: Question turn {i}\nAssistant: Detailed answer turn {i}" for i in range(10)
        )
        plan_txt = router.classify_document_blind(turns, est_tokens=45_000)
        self.assertEqual(plan_txt.strategy, "k4_turn_overlap")
        self.assertEqual(plan_txt.overlap_tokens, 512)
        self.assertEqual(plan_txt.turn_boundary_method, "regex_speaker_turn_boundary")

    def test_branch4_exemplar_density_licl_k4(self) -> None:
        router = AutoRouterV2()
        licl = "\n".join(
            f"Example {i}:\nInput: sentence number {i}\nOptions: (A) x (B) y (C) z (D) w\nOutput: (A)\nAnswer: A\n"
            for i in range(30)
        )
        plan = router.classify_document_blind(licl, est_tokens=60_000)
        self.assertEqual(plan.strategy, "k4_exemplar")
        self.assertEqual(plan.compose_mode, "decay_blend")
        self.assertEqual(plan.k_bricks, 4)
        self.assertGreaterEqual(plan.exemplar_density, 12.0)
        self.assertLess(plan.classify_latency_ms, 50.0)

    def test_branch5_l3_dual_channel_code_vs_prose_guard(self) -> None:
        router = AutoRouterV2()
        code_doc = "\n".join([
            "import math",
            "from pathlib import Path",
            "class HyperOptimizer:",
            "    def compute_ortho_delta(self, matrix_a, matrix_b):",
            "        return matrix_a + matrix_b",
            "def validate_kv_pages(pages):",
            "    return len(pages) > 0",
        ] * 5)
        code_plan = router.classify_document_blind(code_doc, est_tokens=40_000)
        self.assertEqual(code_plan.strategy, "l3_dual_channel")
        self.assertTrue(code_plan.l3_uncapped)
        self.assertFalse(code_plan.prose_guard_active)
        self.assertEqual(code_plan.idf_min_rare_hits, 2)
        self.assertAlmostEqual(code_plan.idf_margin_threshold, 1.25)

        prose_doc = (
            "The maritime archive describes regional shipping routes across coastal provinces "
            "during the nineteenth century, noting seasonal timber trade and port tariffs. "
        ) * 20
        prose_plan = router.classify_document_blind(prose_doc, est_tokens=40_000)
        self.assertEqual(prose_plan.strategy, "l3_dual_channel")
        self.assertTrue(prose_plan.l3_uncapped)
        self.assertTrue(prose_plan.prose_guard_active)
        self.assertEqual(prose_plan.idf_min_rare_hits, 3)
        self.assertAlmostEqual(prose_plan.idf_margin_threshold, 1.50)

        # Verify Prose Guard lets Ch2 SIGReg handle prose cleanly when Ch1 has only 2 rare hits!
        idx = HippocampalIndex()
        e0 = [1.0] + [0.0] * 127
        e1 = [0.0, 1.0] + [0.0] * 126
        e2 = [0.0, 0.0, 1.0] + [0.0] * 125
        e3 = [0.0, 0.0, 0.0, 1.0] + [0.0] * 124
        idx.register_brick("doc_s0", body_text="maritime coastal harbor tariff timber_ledger alpha_anchor", sigreg_embedding=e0)
        idx.register_brick("doc_s1", body_text="alpine glacier summit trail granite ridge weather", sigreg_embedding=e1)
        idx.register_brick("doc_s2", body_text="desert caravan oasis spice merchant dune route", sigreg_embedding=e2)
        idx.register_brick("doc_s3", body_text="tundra permafrost lichen caribou river delta", sigreg_embedding=e3)

        # Query has only 2 rare tokens matching doc_s0, so prose guard (min_rare_hits=3) abstains Ch1 -> Ch2 SIGReg fires!
        res = router.route_document_and_query(
            prose_doc,
            query="Which passage discusses timber_ledger and alpha_anchor?",
            est_tokens=40_000,
            hippocampal_index=idx,
            query_embedding=e1,  # Strong SIGReg vector pointing to doc_s1
        )
        self.assertEqual(res.final_branch, "l3_plus_ch2_sigreg")
        self.assertEqual(res.channel_used, "sigreg")
        self.assertEqual(res.selected_brick_ids, ("doc_s1",))
        self.assertEqual(res.vram_pct, 25.0)

    def test_kvb2offl_block4_nope_idxk_parser_and_autoregister(self) -> None:
        raw = _build_synthetic_kvb2_offload_bytes(
            brick_id="flare_brick_99",
            n_pages=2,
            n_qsa_layers=10,
            nope_base_val=1.5,
            rope_val=-3.0,
        )
        hdr, view = parse_kvb2_offload_bytes(raw)
        self.assertEqual(hdr["brick_id"], "flare_brick_99")
        self.assertGreater(len(view), 0)

        decoded = extract_nope_idxk_from_kvb2_bytes(raw)
        self.assertEqual(decoded["brick_id"], "flare_brick_99")
        self.assertEqual(decoded["n_layers"], 10)
        self.assertEqual(decoded["n_records"], 32)
        self.assertEqual(decoded["nope_dim"], 64)
        self.assertEqual(decoded["sink_drop_records"], 4)
        self.assertEqual(decoded["used_records"], 28)

        flat = decoded["flat_nope_vec"]
        flat_list = flat.tolist() if hasattr(flat, "tolist") else list(flat)
        self.assertEqual(len(flat_list), 640)
        # Layer 0 pooled NoPE should match ~1.5 (NOT sink 99.0 and NOT RoPE -3.0!)
        self.assertAlmostEqual(flat_list[0], 1.5, places=2)
        # Layer 9 pooled NoPE should match 1.5 + 9 * 0.25 = 3.75
        self.assertAlmostEqual(flat_list[-1], 3.75, places=2)

        # Auto-register into HippocampalIndex
        idx = HippocampalIndex()
        reg = register_kvb2_offload_brick(idx, raw, body_text="def compute_kernel(): return 42", file_paths=["src/k.py"])
        self.assertTrue(reg["ok"])
        self.assertEqual(reg["brick_id"], "flare_brick_99")
        rec = idx.get_brick("flare_brick_99")
        self.assertIsNotNone(rec)
        self.assertTrue(rec.has_sigreg_embedding)

        # If NumPy is available, verify 256-byte FP16 projection via a 640->128 SIGRegProjector!
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            np = None
        if np is not None:
            proj = SIGRegProjector(
                in_mu=np.zeros((640,), dtype=np.float32),
                in_sd=np.ones((640,), dtype=np.float32),
                norm_weight=np.ones((640,), dtype=np.float32),
                norm_bias=np.zeros((640,), dtype=np.float32),
                net_0_weight=np.full((64, 640), 0.01, dtype=np.float32),
                net_0_bias=np.zeros((64,), dtype=np.float32),
                net_2_weight=np.eye(64, dtype=np.float32) * 0.05,
                net_2_bias=np.zeros((64,), dtype=np.float32),
                net_4_weight=np.full((128, 64), 0.02, dtype=np.float32),
                net_4_bias=np.zeros((128,), dtype=np.float32),
                skip_weight=np.full((128, 640), 0.01, dtype=np.float32),
            )
            idx2 = HippocampalIndex()
            idx2.attach_sigreg_projector(proj)
            reg2 = register_kvb2_offload_brick(idx2, raw, body_text="prose chapter text")
            self.assertTrue(reg2["projected_with_sigreg"])
            self.assertEqual(reg2["sigreg_dim"], 128)
            self.assertEqual(reg2["sigreg_embedding_bytes"], 256)

    def test_config_registry_seam1_seam2_keys_and_candidate_preset(self) -> None:
        expected_keys = {
            "auto_router_enabled",
            "sigreg_checkpoint_path",
            "compose_mode_k_threshold",
            "context_reset_fill_threshold",
            "ast_cow_skip_cosmetic",
        }
        self.assertTrue(expected_keys.issubset(set(FIELD_BY_KEY.keys())))
        self.assertEqual(FIELD_BY_KEY["auto_router_enabled"].default, True)
        self.assertEqual(FIELD_BY_KEY["sigreg_checkpoint_path"].default, DEFAULT_QWEN4_SIGREG_CHECKPOINT)
        self.assertEqual(FIELD_BY_KEY["compose_mode_k_threshold"].default, 8)
        self.assertAlmostEqual(FIELD_BY_KEY["context_reset_fill_threshold"].default, 0.75)
        self.assertEqual(FIELD_BY_KEY["ast_cow_skip_cosmetic"].default, True)

        # Candidate Flare preset present alongside pinned presets
        self.assertIn("blackforge_flare_c8_fast", CONFIG_PRESETS)
        self.assertIn("flare-h7-jepa-ortho-cuda", CONFIG_PRESETS)
        for pid, pspec in CONFIG_PRESETS.items():
            for k, v in pspec["values"].items():
                self.assertIn(k, FIELD_BY_KEY, f"Preset {pid} has unknown key {k}")
                FIELD_BY_KEY[k].validate(v)

        with tempfile.TemporaryDirectory() as td:
            kernel = StudioKernel(workspace_root=Path(td), auto_persist=False)
            res = kernel.apply_studio_config_preset("flare-h7-jepa-ortho-cuda")
            self.assertTrue(res["ok"])
            self.assertEqual(kernel.auto_router.compose_mode_k_threshold, 8)
            self.assertAlmostEqual(kernel.context_lifecycle.fill_threshold, 0.75)
            # Live config update syncs cleanly
            upd = kernel.update_studio_config({
                "compose_mode_k_threshold": 6,
                "context_reset_fill_threshold": 0.80,
                "ast_cow_skip_cosmetic": False,
            })
            self.assertTrue(upd["ok"])
            self.assertEqual(kernel.auto_router.compose_mode_k_threshold, 6)
            self.assertAlmostEqual(kernel.context_lifecycle.fill_threshold, 0.80)
            self.assertFalse(kernel.cow_tracker.skip_cosmetic)


class TestSeam2AgentGateway(unittest.TestCase):
    """Seam 2 MVP: AST-CoW Tracker, 75% Context Watchdog, Delta Harvesting, Seam 3 Telemetry."""

    def test_workspace_cow_tracker_cosmetic_skip_vs_semantic_single_brick(self) -> None:
        idx = HippocampalIndex()
        src_v1 = (
            "def compute_discount(price, rate):\n"
            "    \"\"\"Compute discounted total.\"\"\"\n"
            "    raw_amt = price * rate\n"
            "    return price - raw_amt\n"
        )
        # Purely cosmetic: updated docstring, added comments, extra blank lines, renamed local variable
        src_cosmetic = (
            "def compute_discount(price, rate):\n"
            "    \"\"\"Updated docstring explaining discount math.\"\"\"\n"
            "    # Added helpful comment\n\n"
            "    deduction_val = price * rate  # inline comment\n"
            "    return price - deduction_val\n"
        )
        # Semantic edit: changes subtraction to addition
        src_semantic = (
            "def compute_discount(price, rate):\n"
            "    raw_amt = price * rate\n"
            "    return price + raw_amt\n"
        )

        idx.register_brick("b_billing", file_paths=["app/billing.py"], body_text=src_v1)
        idx.register_brick("b_auth", file_paths=["app/auth.py"], body_text="def login(): return True")
        idx.register_brick("b_db", file_paths=["app/db.py"], body_text="def connect(): return None")
        idx.register_brick("b_api", file_paths=["app/api.py"], body_text="def serve(): return 200")
        idx.link_claim("claim_billing_1", ["b_billing"], file_paths=["app/billing.py"], summary="subtracts rate")
        idx.link_claim("claim_auth_1", ["b_auth"], file_paths=["app/auth.py"], summary="login ok")

        tracker = WorkspaceCoWTracker(idx, skip_cosmetic=True)
        tracker.seed_source("app/billing.py", src_v1, brick_id="b_billing")

        # 1) Cosmetic edit -> 100% skipped, 0 bricks methylated
        ev_cos = tracker.process_file_edit("app/billing.py", src_cosmetic, brick_id="b_billing")
        self.assertEqual(ev_cos.action, "skip_cosmetic")
        self.assertTrue(ev_cos.cosmetic)
        self.assertIsNone(ev_cos.dirty_brick_id)
        self.assertEqual(ev_cos.invalidated_brick_ids, ())
        self.assertEqual(ev_cos.preserved_bricks_pct, 100.0)
        self.assertFalse(idx.get_brick("b_billing").methylated)
        self.assertFalse(idx.get_claim("claim_billing_1").stale)

        # 2) Semantic edit -> ONLY b_billing methylated, 3/4 (75%) bricks preserved!
        ev_sem = tracker.process_file_edit("app/billing.py", src_semantic, brick_id="b_billing")
        self.assertEqual(ev_sem.action, "refresh_single_brick")
        self.assertFalse(ev_sem.cosmetic)
        self.assertEqual(ev_sem.dirty_brick_id, "b_billing")
        self.assertEqual(ev_sem.invalidated_brick_ids, ("b_billing",))
        self.assertEqual(ev_sem.stale_claim_ids, ("claim_billing_1",))
        self.assertEqual(ev_sem.preserved_bricks_pct, 75.0)
        self.assertTrue(idx.get_brick("b_billing").methylated)
        self.assertFalse(idx.get_brick("b_auth").methylated)
        self.assertFalse(idx.get_brick("b_db").methylated)
        self.assertFalse(idx.get_brick("b_api").methylated)
        self.assertTrue(idx.get_claim("claim_billing_1").stale)
        self.assertFalse(idx.get_claim("claim_auth_1").stale)

        summ = tracker.summary()
        self.assertEqual(summ["total_edits"], 2)
        self.assertEqual(summ["cosmetic_skipped"], 1)
        self.assertEqual(summ["semantic_refreshed"], 1)
        self.assertAlmostEqual(summ["skip_rate"], 0.5)
        self.assertGreaterEqual(summ["mean_ast_ms"], 0.0)

    def test_context_lifecycle_75pct_trigger_and_256k_enforcement(self) -> None:
        mgr = ContextLifecycleManager(fill_threshold=0.75)

        # Below 75% -> no reset
        ok = mgr.check_context_fill(74_999, 100_000)
        self.assertFalse(ok.should_reset)
        self.assertEqual(ok.severity, "ok")
        self.assertEqual(ok.max_tokens, DEFAULT_THINKING_MAX_TOKENS)
        self.assertIsNone(ok.chrono_ledger_prompt)

        # Exact 75% -> triggers Chronological Ledger Wrap + Contrastive Residual Δ_goodies
        trig = mgr.check_context_fill(
            75_000,
            100_000,
            l3_ledger="[Turn 1] Verified baseline tests pass on kvlink.",
            episode_label="seam2_dev",
        )
        self.assertTrue(trig.should_reset)
        self.assertEqual(trig.severity, "recommend_reset")
        self.assertEqual(trig.max_tokens, 262_144)
        self.assertIn("<ledger>", trig.chrono_ledger_prompt)
        self.assertIn("</ledger>", trig.chrono_ledger_prompt)
        self.assertIn("<delta_goodies>", trig.residual_delta_prompt)
        self.assertIn("Verified baseline tests pass on kvlink.", trig.residual_delta_prompt)
        self.assertEqual(trig.chrono_ledger_request["max_tokens"], 262_144)
        self.assertEqual(trig.residual_delta_request["max_tokens"], 262_144)

        # Urgent >= 88%
        urg = mgr.check_context_fill(90_000, 100_000)
        self.assertTrue(urg.should_reset)
        self.assertEqual(urg.severity, "urgent_reset")

        # Hard floor >= 65,536 strictly enforced (rejects 4k/32k/65535)
        with self.assertRaises(ValueError):
            mgr.check_context_fill(80_000, 100_000, max_tokens=32_768)
        with self.assertRaises(ValueError):
            mgr.check_context_fill(80_000, 100_000, max_tokens=MIN_THINKING_MAX_TOKENS - 1)

        # Subagent-Close Delta Harvester enforces 256k default & rejects < 64k
        sub = mgr.build_subagent_harvest_prompt(
            parent_l3_state="Parent knows: branch is kvdeck-cache-coherence.",
            subagent_trace_summary="Worker found: K=8 requires jepa_gdn_ortho_sym_norm in kernel.py:5457.",
            subagent_role="seam1_integrator",
        )
        self.assertEqual(sub.max_tokens, DEFAULT_GATEWAY_MAX_TOKENS)
        self.assertEqual(sub.request_payload["max_tokens"], 262_144)
        self.assertIn("<subagent_delta>", sub.prompt)
        self.assertIn("Parent knows: branch is kvdeck-cache-coherence.", sub.prompt)
        self.assertIn("K=8 requires jepa_gdn_ortho_sym_norm", sub.prompt)
        with self.assertRaises(ValueError):
            mgr.build_subagent_harvest_prompt("a", "b", max_tokens=16_384)

    def test_agent_telemetry_zero_trace_leak_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "telemetry.jsonl"
            tlog = AgentTelemetryLog(path=log_path)
            rec1 = tlog.record(
                event_type="auto_route",
                branch_chosen="l3_plus_ch2_sigreg",
                channel_used="sigreg",
                idf_margin=1.10,
                sigreg_margin=0.082,
                compose_mode="decay_blend",
                prefill_saved_pct=75.0,
                outcome_ok=True,
                latency_ms=0.65,
                # Attempt to inject raw trace/prompt fields -> MUST BE DROPPED!
                thinking="<think>SECRET_THINKING_TRACE</think>",
                prompt="SECRET_USER_PROMPT",
                transcript="SECRET_TRANSCRIPT",
            )
            rec2 = tlog.record(
                event_type="cow_edit",
                branch_chosen="skip_cosmetic",
                ast_cow_skipped=True,
                prefill_saved_pct=100.0,
                reset_triggered=False,
                outcome_ok=True,
                latency_ms=0.12,
            )
            self.assertTrue(set(rec1.keys()).issubset(TELEMETRY_ALLOWED_FIELDS))
            self.assertTrue(set(rec2.keys()).issubset(TELEMETRY_ALLOWED_FIELDS))

            raw_jsonl = log_path.read_text(encoding="utf-8")
            self.assertNotIn("SECRET_THINKING_TRACE", raw_jsonl)
            self.assertNotIn("SECRET_USER_PROMPT", raw_jsonl)
            self.assertNotIn("SECRET_TRANSCRIPT", raw_jsonl)

            # Reload from disk and verify summary stats
            tlog2 = AgentTelemetryLog(path=log_path)
            summ = tlog2.summary()
            self.assertEqual(summ["total_events"], 2)
            self.assertEqual(summ["branch_counts"]["l3_plus_ch2_sigreg"], 1)
            self.assertEqual(summ["channel_counts"]["sigreg"], 1)
            self.assertAlmostEqual(summ["mean_sigreg_margin"], 0.082, places=4)
            self.assertAlmostEqual(summ["ast_cow_skip_rate"], 1.0)
            self.assertTrue(summ["zero_trace_leak_enforced"])


class TestSeam2HTTPAndMCPIntegration(unittest.TestCase):
    """End-to-end HTTP REST routes + MCP JSON-RPC 2.0 stdio server sharing one StudioKernel."""

    def test_http_endpoints_and_mcp_jsonrpc_shared_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            sample_py = ws / "module_alpha.py"
            old_src = "def alpha(x):\n    tmp = x + 1\n    return tmp\n"
            sample_py.write_text(old_src, encoding="utf-8")

            kernel = StudioKernel(workspace_root=ws, auto_persist=False)
            kernel.hippocampal_index.register_brick(
                "b_alpha",
                file_paths=["module_alpha.py"],
                body_text=old_src,
            )
            kernel.hippocampal_index.register_brick(
                "b_beta",
                file_paths=["module_beta.py"],
                body_text="def beta(y):\n    return y * 2\n",
            )

            httpd = StudioHTTPServer(("127.0.0.1", 0), kernel)
            port = httpd.server_address[1]
            token = kernel.guardrails.human_token
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()

            def _http(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "X-Studio-Human-Token": token,
                }
                if data is not None:
                    headers["Content-Type"] = "application/json"
                req = urlrequest.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                try:
                    with urlrequest.urlopen(req, timeout=10) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urlerror.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            try:
                # 1. HTTP POST /api/studio/auto_route
                code, r_route = _http("POST", "/api/studio/auto_route", {
                    "text_or_path": "module_alpha.py",
                    "query": "where is alpha defined",
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_route["ok"])
                self.assertEqual(r_route["source_kind"], "path")
                self.assertEqual(r_route["ingest_plan"]["strategy"], "l3_dual_channel")

                # 2. HTTP POST /api/studio/cow/file_edit (cosmetic)
                cosmetic_src = "def alpha(x):\n    # comment only\n    renamed_loc = x + 1\n    return renamed_loc\n"
                code, r_cow = _http("POST", "/api/studio/cow/file_edit", {
                    "file_path": "module_alpha.py",
                    "brick_id": "b_alpha",
                    "old_source": old_src,
                    "new_source": cosmetic_src,
                    "lang": "python",
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_cow["ok"])
                self.assertEqual(r_cow["event"]["action"], "skip_cosmetic")

                # 3. HTTP POST /api/studio/lifecycle/check_reset (>= 75%)
                code, r_rst = _http("POST", "/api/studio/lifecycle/check_reset", {
                    "current_tokens": 80_000,
                    "window_tokens": 100_000,
                    "l3_ledger": "L3 base state",
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_rst["should_reset"])
                self.assertEqual(r_rst["chrono_ledger_request"]["max_tokens"], 262_144)
                self.assertEqual(r_rst["residual_delta_request"]["max_tokens"], 262_144)

                # 4. HTTP POST /api/studio/lifecycle/subagent_harvest
                code, r_sub = _http("POST", "/api/studio/lifecycle/subagent_harvest", {
                    "parent_l3": "Parent state",
                    "subagent_transcript": "Worker verified K=8 ortho kernel.",
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_sub["ok"])
                self.assertEqual(r_sub["max_tokens"], 262_144)

                # 5. MCP JSON-RPC 2.0 stdio round-trips sharing the EXACT same kernel!
                mcp = KVDeckMemoryMCPServer(kernel, actor="agent")
                self.assertEqual(len(TOOL_DEFINITIONS), 9)
                expected_tools = {
                    "kvdeck_classify_and_route",
                    "kvdeck_check_cow_edit",
                    "kvdeck_check_context_reset",
                    "kvdeck_harvest_subagent_delta",
                    "kvdeck_telemetry_summary",
                    "kvdeck_core_save",
                    "kvdeck_core_load",
                    "kvdeck_core_fork",
                    "kvdeck_core_diff",
                }
                self.assertEqual(set(TOOL_BY_NAME.keys()), expected_tools)

                rpc_requests = [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_classify_and_route",
                            "arguments": {"text_or_path": "archive blob", "query": "summary", "est_tokens": 900_000},
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_check_cow_edit",
                            "arguments": {
                                "brick_id": "b_alpha",
                                "old_source": old_src,
                                "new_source": "def alpha(x):\n    return x + 999\n",
                                "lang": "python",
                            },
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_check_context_reset",
                            "arguments": {
                                "current_tokens": 76_000,
                                "window_tokens": 100_000,
                                "l3_ledger": "Prior state",
                            },
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_harvest_subagent_delta",
                            "arguments": {
                                "parent_l3": "Parent L3",
                                "subagent_transcript": "Subagent discovered bug in parser.",
                            },
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {"name": "kvdeck_telemetry_summary", "arguments": {}},
                    },
                ]
                in_buf = io.StringIO("\n".join(json.dumps(r) for r in rpc_requests) + "\n")
                out_buf = io.StringIO()
                mcp.serve_stdio(in_stream=in_buf, out_stream=out_buf)

                responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
                # 7 requests with ids (notification produces no response)
                self.assertEqual(len(responses), 7)
                by_id = {r["id"]: r for r in responses}

                # initialize
                self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "kvdeck-memory-gateway")
                # tools/list
                listed = {t["name"] for t in by_id[2]["result"]["tools"]}
                self.assertEqual(listed, expected_tools)
                # tools/call #1: classify_and_route (>786k -> k8_superscout_hive)
                c3 = by_id[3]["result"]["structuredContent"]
                self.assertFalse(by_id[3]["result"]["isError"])
                self.assertEqual(c3["ingest_plan"]["strategy"], "k8_superscout_hive")
                self.assertEqual(c3["compose_mode"], "jepa_gdn_ortho_sym_norm")
                # tools/call #2: check_cow_edit (semantic edit -> refresh_single_brick & b_alpha methylated)
                c4 = by_id[4]["result"]["structuredContent"]
                self.assertEqual(c4["event"]["action"], "refresh_single_brick")
                self.assertEqual(c4["event"]["dirty_brick_id"], "b_alpha")
                self.assertTrue(kernel.hippocampal_index.get_brick("b_alpha").methylated)
                self.assertFalse(kernel.hippocampal_index.get_brick("b_beta").methylated)
                # tools/call #3: check_context_reset (76% -> triggered, 256k max_tokens)
                c5 = by_id[5]["result"]["structuredContent"]
                self.assertTrue(c5["should_reset"])
                self.assertEqual(c5["max_tokens"], 262_144)
                # tools/call #4: harvest_subagent_delta (256k max_tokens)
                c6 = by_id[6]["result"]["structuredContent"]
                self.assertEqual(c6["max_tokens"], 262_144)
                self.assertIn("<subagent_delta>", c6["prompt"])
                # tools/call #5: telemetry_summary (includes BOTH HTTP and MCP calls -> 8 total events!)
                c7 = by_id[7]["result"]["structuredContent"]
                self.assertEqual(c7["telemetry"]["total_events"], 8)
                self.assertEqual(c7["cow_tracker"]["total_edits"], 2)
                self.assertEqual(c7["cow_tracker"]["cosmetic_skipped"], 1)
                self.assertEqual(c7["cow_tracker"]["semantic_refreshed"], 1)

                # 6. HTTP GET /api/studio/telemetry/summary sees the EXACT same shared kernel state!
                code, r_tel = _http("GET", "/api/studio/telemetry/summary")
                self.assertEqual(code, 200)
                self.assertEqual(r_tel["telemetry"]["total_events"], 8)
                self.assertEqual(r_tel["cow_tracker"]["total_edits"], 2)
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
