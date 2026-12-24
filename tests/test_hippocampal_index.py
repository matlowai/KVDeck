"""Unit tests for L1 Hippocampal Index, Sensor #2 Confidence Gate, Sensor #5 Brick Health Lint,
and centralized router config schema integrity."""
from __future__ import annotations

from pathlib import Path
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest

from kvlink.studio.adapters import (
    BrickHealthLinter,
    HeliosAdapter,
    build_promoter_header,
    has_promoter_header,
)
from kvlink.studio.config_registry import (
    CONFIG_FIELDS,
    CONFIG_GROUPS,
    FIELD_BY_KEY,
    RuntimeConfigStore,
)
from kvlink.studio.hippocampal_index import (
    CallNumber,
    DEFAULT_SIGREG_DIM,
    DEFAULT_SIGREG_MARGIN_THRESHOLD,
    DualChannelRouteDecision,
    HippocampalIndex,
    RouterConfidenceConfig,
    SIGRegProjector,
    SymbolBloomFilter,
    assign_call_number,
    canonical_ast_hash,
    is_cosmetic_edit,
    pack_sigreg_embedding,
    unpack_sigreg_embedding,
)
from kvlink.studio.kernel import StudioKernel

# Trained SIGReg checkpoint and its pairs are not part of the repo: set KVDECK_SIGREG_DIR,
# or make `.sigreg_lab` in the repo root a link to the folder that holds them.
_SIGREG_DIR = Path(os.environ.get("KVDECK_SIGREG_DIR") or Path(__file__).resolve().parents[1] / ".sigreg_lab")
_SIGREG_CKPT_PATH = _SIGREG_DIR / "sigreg_lam1_full.pt"
_VOE_PAIRS_PATH = _SIGREG_DIR / "voe_cow_pairs_20.json"
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestCallNumbersAndBloom(unittest.TestCase):
    def test_deterministic_call_number_assignment_and_shelf_filter(self) -> None:
        cn1 = assign_call_number(
            "b_router",
            file_paths=["kvlink/studio/hippocampal_index.py"],
            repo="kvlink",
            content_sha="abcdef123456",
        )
        cn2 = assign_call_number(
            "b_router",
            file_paths=["kvlink/studio/hippocampal_index.py"],
            repo="kvlink",
            content_sha="abcdef123456",
        )
        self.assertEqual(cn1, cn2)
        self.assertEqual(cn1.domain, "code")
        self.assertEqual(cn1.repo, "kvlink")
        self.assertEqual(cn1.subsystem, "kvlink.studio")
        self.assertEqual(cn1.role, "index")
        self.assertEqual(cn1.rev, "rabcdef12")
        self.assertEqual(cn1.canonical, "code/kvlink/kvlink.studio/index/rabcdef12")
        self.assertEqual(CallNumber.parse(cn1.canonical), cn1)
        self.assertEqual(cn1.shelf_prefix(3), "code/kvlink/kvlink.studio")

        with self.assertRaises(ValueError):
            CallNumber.parse("too/few/parts")

        idx = HippocampalIndex()
        idx.register_brick(
            "b_code",
            file_paths=["kvlink/studio/kernel.py"],
            repo="kvlink",
            symbols=["StudioKernel"],
            rev="r1",
        )
        idx.register_brick(
            "b_test",
            file_paths=["tests/test_kernel.py"],
            repo="kvlink",
            symbols=["test_studio_kernel"],
            rev="r1",
        )
        code_shelf = idx.bricks_by_shelf("code/kvlink")
        test_shelf = idx.bricks_by_shelf("tests/kvlink")
        self.assertEqual([b.brick_id for b in code_shelf], ["b_code"])
        self.assertEqual([b.brick_id for b in test_shelf], ["b_test"])

    def test_bloom_negative_pruning_has_zero_false_negatives(self) -> None:
        idx = HippocampalIndex()
        for i in range(40):
            idx.register_brick(
                f"shard_{i}",
                file_paths=[f"pkg/mod_{i}.py"],
                symbols=[f"unique_handler_{i}", f"ServiceAlpha_{i}"],
                body_text=f"def unique_handler_{i}(): return {i}",
            )

        # Positive checks must never falsely reject
        for i in range(40):
            self.assertTrue(idx.bloom_might_contain(f"shard_{i}", f"unique_handler_{i}"))

        # Query targeting shard_17 must prune nearly all other shards via Bloom bitmask
        decision = idx.route_with_confidence("Where is unique_handler_17 defined?")
        self.assertEqual(decision.action, "mount_k1")
        self.assertEqual(decision.brick_ids, ["shard_17"])
        self.assertGreaterEqual(decision.pruned_count, 35)
        self.assertLessEqual(decision.evaluated_count, 5)
        self.assertGreaterEqual(decision.rare_symbol_idf_hits, 1)

        # Completely unseen symbol prunes 100% of shards
        miss = idx.route_with_confidence("nonexistent_quantum_flux_capacitor_xyz")
        self.assertEqual(miss.action, "abstain_trust_l3")
        self.assertEqual(miss.brick_ids, [])
        self.assertGreaterEqual(miss.pruned_count, 38)


class TestScoringGraphHebbianAndMethylation(unittest.TestCase):
    def test_idf_weighted_exact_symbol_outranks_common_terms(self) -> None:
        idx = HippocampalIndex()
        for i in range(12):
            idx.register_brick(
                f"common_{i}",
                file_paths=[f"src/util_{i}.py"],
                symbols=["process_request", "validate_payload"],
                body_text="process_request validate_payload shared helper routine",
            )
        idx.register_brick(
            "target_rare",
            file_paths=["src/kv_rope_shift.py"],
            symbols=["compute_exact_rope_phase_offset", "process_request"],
            body_text="def compute_exact_rope_phase_offset(delta_pos): return delta_pos",
        )
        self.assertGreater(
            idx.idf("compute_exact_rope_phase_offset"),
            idx.idf("process_request"),
        )
        res = idx.route_with_confidence("process_request compute_exact_rope_phase_offset")
        self.assertEqual(res.action, "mount_k1")
        self.assertEqual(res.brick_ids, ["target_rare"])
        self.assertGreaterEqual(res.rare_symbol_idf_hits, 1)

    def test_two_hop_ast_import_neighbor_boost(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick(
            "seed_entry",
            file_paths=["src/entry.py"],
            symbols=["dispatch_kv_mount_plan"],
            ast_neighbors=["hop1_bridge"],
        )
        idx.register_brick(
            "hop1_bridge",
            file_paths=["src/bridge.py"],
            symbols=["arena_slot_allocator"],
            ast_neighbors=["hop2_leaf"],
        )
        idx.register_brick(
            "hop2_leaf",
            file_paths=["src/leaf.py"],
            symbols=["fp8_page_table_cursor"],
        )
        idx.register_brick(
            "unrelated_island",
            file_paths=["src/unrelated.py"],
            symbols=["render_markdown_footer"],
        )

        # Query only names symbol in seed_entry; hop1 & hop2 have zero lexical overlap
        res = idx.route_with_confidence("dispatch_kv_mount_plan", max_k=3)
        ranked_map = {r.brick_id: r for r in res.ranked}
        self.assertIn("seed_entry", ranked_map)
        self.assertIn("hop1_bridge", ranked_map)
        self.assertIn("hop2_leaf", ranked_map)
        self.assertNotIn("unrelated_island", ranked_map)

        self.assertEqual(ranked_map["seed_entry"].hop_distance, 0)
        self.assertEqual(ranked_map["hop1_bridge"].hop_distance, 1)
        self.assertEqual(ranked_map["hop2_leaf"].hop_distance, 2)
        self.assertGreater(ranked_map["hop1_bridge"].ast_boost, ranked_map["hop2_leaf"].ast_boost)
        self.assertGreater(ranked_map["hop2_leaf"].ast_boost, 0.0)

    def test_hebbian_strengthening_and_distractor_demotion(self) -> None:
        idx = HippocampalIndex()
        # Add background bricks so symbols have realistic rare IDF
        for i in range(8):
            idx.register_brick(f"bg_{i}", file_paths=[f"bg/m_{i}.py"], symbols=[f"bg_sym_{i}"])

        idx.register_brick(
            "anchor_brick",
            file_paths=["core/anchor.py"],
            symbols=["reconcile_kv_epoch", "shared_epoch_token"],
        )
        idx.register_brick(
            "helper_brick",
            file_paths=["core/helper.py"],
            symbols=["shared_epoch_token", "commit_epoch_ledger"],
        )
        idx.register_brick(
            "distractor_brick",
            file_paths=["core/distractor.py"],
            symbols=["shared_epoch_token", "legacy_epoch_stub"],
        )

        # Positive co-activation strengthens anchor <-> helper and boosts salience
        pos = idx.record_coactivation(["anchor_brick", "helper_brick"], outcome_success=True)
        self.assertTrue(pos["outcome_success"])
        self.assertGreater(idx.get_coactivation_weight("anchor_brick", "helper_brick"), 0.0)
        self.assertGreater(idx.get_brick("helper_brick").salience, 1.0)  # type: ignore[union-attr]

        # Negative outcome demotes distractor edge & decays distractor salience
        idx.record_coactivation(["anchor_brick", "distractor_brick"], outcome_success=False)
        idx.record_coactivation(["anchor_brick", "distractor_brick"], outcome_success=False)
        self.assertLess(idx.get_coactivation_weight("anchor_brick", "distractor_brick"), 0.0)
        self.assertLess(idx.get_brick("distractor_brick").salience, 0.6)  # type: ignore[union-attr]
        self.assertEqual(idx.get_brick("distractor_brick").distractor_hits, 2)  # type: ignore[union-attr]

        # Routing on reconcile_kv_epoch + shared_epoch_token should rank helper far above distractor
        res = idx.route_with_confidence("reconcile_kv_epoch shared_epoch_token", max_k=3)
        ranked_map = {r.brick_id: r for r in res.ranked}
        self.assertGreater(ranked_map["helper_brick"].score, ranked_map["distractor_brick"].score)
        self.assertGreater(ranked_map["helper_brick"].hebbian_boost, 0.0)
        self.assertLess(ranked_map["distractor_brick"].hebbian_boost, 0.0)

        # Direct salience boost & decay API
        sal_before = idx.get_brick("bg_0").salience  # type: ignore[union-attr]
        idx.boost_salience("bg_0", 0.4)
        self.assertGreater(idx.get_brick("bg_0").salience, sal_before)  # type: ignore[union-attr]
        decayed = idx.decay_salience(0.5, brick_ids=["bg_0"])
        self.assertEqual(decayed, 1)
        self.assertAlmostEqual(idx.get_brick("bg_0").salience, (sal_before + 0.4) * 0.5, places=4)  # type: ignore[union-attr]

    def test_cow_mark_stale_selective_methylation_and_claim_invalidation(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick(
            "brick_auth",
            file_paths=["src/auth/jwt_verify.py", "src/auth/keys.py"],
            symbols=["verify_jwt_signature"],
            rev="r1",
        )
        idx.register_brick(
            "brick_billing",
            file_paths=["src/billing/invoice.py"],
            symbols=["compute_invoice_total"],
            rev="r1",
        )
        idx.register_brick(
            "brick_shared",
            file_paths=["src/auth/keys.py", "src/common/crypto.py"],
            symbols=["rotate_ed25519_key"],
            rev="r1",
        )

        idx.link_claim("claim_jwt_01", ["brick_auth"], summary="JWT checks exp claim")
        idx.link_claim("claim_key_02", ["brick_shared"], summary="Keys rotate every 24h")
        idx.link_claim("claim_bill_03", ["brick_billing"], summary="Tax rounds half-up")
        idx.link_claim("claim_file_04", [], file_paths=["src/auth/keys.py"], summary="Direct file citation")

        inv = idx.mark_stale("./src/auth/keys.py", reason="git_edit")
        self.assertEqual(inv.file_path, "src/auth/keys.py")
        self.assertEqual(set(inv.invalidated_brick_ids), {"brick_auth", "brick_shared"})
        self.assertEqual(inv.unaffected_brick_count, 1)
        self.assertEqual(set(inv.stale_claim_ids), {"claim_jwt_01", "claim_key_02", "claim_file_04"})

        # Untouched billing brick & claim remain completely fresh
        self.assertFalse(idx.get_brick("brick_billing").methylated)  # type: ignore[union-attr]
        self.assertFalse(idx.get_claim("claim_bill_03").stale)  # type: ignore[union-attr]
        self.assertTrue(idx.get_brick("brick_auth").stale)  # type: ignore[union-attr]
        self.assertTrue(idx.get_claim("claim_jwt_01").stale)  # type: ignore[union-attr]

        # Methylated bricks are excluded from active routing by default
        res_stale = idx.route_with_confidence("verify_jwt_signature")
        self.assertEqual(res_stale.action, "abstain_trust_l3")
        self.assertEqual(res_stale.brick_ids, [])

        # Unaffected billing brick still routes cleanly
        res_clean = idx.route_with_confidence("compute_invoice_total")
        self.assertEqual(res_clean.action, "mount_k1")
        self.assertEqual(res_clean.brick_ids, ["brick_billing"])

        # CoW refresh via demethylate + claim refresh restores normal state
        self.assertTrue(idx.demethylate("brick_auth", new_rev="r2"))
        self.assertFalse(idx.get_brick("brick_auth").methylated)  # type: ignore[union-attr]
        self.assertEqual(idx.get_brick("brick_auth").call_number.rev, "r2")  # type: ignore[union-attr]
        self.assertTrue(idx.refresh_claim("claim_jwt_01"))
        self.assertFalse(idx.get_claim("claim_jwt_01").stale)  # type: ignore[union-attr]
        res_restored = idx.route_with_confidence("verify_jwt_signature")
        self.assertEqual(res_restored.action, "mount_k1")
        self.assertEqual(res_restored.brick_ids, ["brick_auth"])


class TestSensor2ConfidenceGateAndLatency(unittest.TestCase):
    def test_abstains_on_flat_ambiguous_distractor_scores(self) -> None:
        idx = HippocampalIndex(
            confidence_config=RouterConfidenceConfig(
                min_margin_ratio=1.35,
                min_top1_score=1.5,
                min_rare_hits=1,
            )
        )
        # Background corpus so query symbol is rare
        for i in range(10):
            idx.register_brick(f"other_{i}", file_paths=[f"other/f_{i}.py"], symbols=[f"other_fn_{i}"])

        # Two UNRELATED shards with identical/flat lexical match -> classic Stage-4 distractor flip risk!
        idx.register_brick(
            "shard_s2",
            file_paths=["pkg_a/worker.py"],
            symbols=["dispatch_batch_job", "alpha_worker"],
            body_text="def dispatch_batch_job(): pass",
        )
        idx.register_brick(
            "shard_s4_distractor",
            file_paths=["pkg_b/worker.py"],
            symbols=["dispatch_batch_job", "beta_worker"],
            body_text="def dispatch_batch_job(): pass",
        )

        decision = idx.route_with_confidence("dispatch_batch_job")
        self.assertEqual(decision.action, "abstain_trust_l3")
        self.assertEqual(decision.brick_ids, [])
        self.assertEqual(decision.abstain_reason, "ambiguous_margin")
        self.assertLess(decision.margin_ratio, 1.35)
        self.assertLess(decision.confidence, 0.5)

    def test_abstains_on_low_score_and_insufficient_rare_hits(self) -> None:
        idx = HippocampalIndex(
            confidence_config=RouterConfidenceConfig(
                min_margin_ratio=1.35,
                min_top1_score=1.5,
                min_rare_hits=1,
                rare_symbol_idf_floor=1.0,
            )
        )
        # All bricks contain the same common token -> IDF < 1.0 -> 0 rare hits
        for i in range(6):
            idx.register_brick(
                f"b_{i}",
                file_paths=[f"src/m_{i}.py"],
                symbols=["common_helper"],
                body_text="common_helper " * (i + 1),
            )
        res = idx.route_with_confidence("common_helper")
        self.assertEqual(res.action, "abstain_trust_l3")
        self.assertEqual(res.brick_ids, [])
        self.assertIn(res.abstain_reason, ("low_top1_score", "insufficient_rare_symbol_hits"))

    def test_mounts_sharp_k1_and_coupled_cluster(self) -> None:
        idx = HippocampalIndex()
        for i in range(15):
            idx.register_brick(f"bg_{i}", file_paths=[f"bg/f_{i}.py"], symbols=[f"bg_fn_{i}"])

        idx.register_brick(
            "cluster_a",
            file_paths=["kv/scheduler.py"],
            symbols=["schedule_paged_eviction", "eviction_watermark"],
            ast_neighbors=["cluster_b"],
        )
        idx.register_brick(
            "cluster_b",
            file_paths=["kv/page_pool.py"],
            symbols=["schedule_paged_eviction", "free_kv_page_list"],
            ast_neighbors=["cluster_a"],
        )
        # Cohesive AST+Hebbian cluster cleanly separated from background shards
        idx.record_coactivation(["cluster_a", "cluster_b"], outcome_success=True)

        dec_cluster = idx.route_with_confidence("schedule_paged_eviction eviction_watermark", max_k=3)
        self.assertEqual(dec_cluster.action, "mount_cluster")
        self.assertEqual(dec_cluster.brick_ids, ["cluster_a", "cluster_b"])
        self.assertGreater(dec_cluster.confidence, 0.5)

        # Single-shard sharp query (max_k=1) returns mount_k1
        dec_k1 = idx.route_with_confidence("schedule_paged_eviction eviction_watermark", max_k=1)
        self.assertEqual(dec_k1.action, "mount_k1")
        self.assertEqual(dec_k1.brick_ids, ["cluster_a"])

    def test_latency_budget_under_5ms_on_200_bricks(self) -> None:
        idx = HippocampalIndex()
        for i in range(200):
            nbrs = [f"brick_{i - 1}"] if i > 0 and i % 4 != 0 else []
            idx.register_brick(
                f"brick_{i}",
                file_paths=[f"services/svc_{i // 10}/module_{i}.py"],
                symbols=[f"handle_rpc_{i}", f"ServiceNode{i}", f"shared_group_{i // 20}"],
                file_headers=[f"# Service {i // 10} handler module {i}"],
                body_text=f"class ServiceNode{i}:\n    def handle_rpc_{i}(self, req): return req",
                ast_neighbors=nbrs,
            )

        # Warm LRU hash cache once, then measure 10 queries over 200 bricks
        _ = idx.route_with_confidence("handle_rpc_0")
        latencies: list[float] = []
        for target in (17, 42, 88, 123, 179, 199):
            t0 = time.perf_counter()
            dec = idx.route_with_confidence(f"ServiceNode{target} handle_rpc_{target}")
            wall_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(max(dec.latency_ms, wall_ms))
            self.assertEqual(dec.action, "mount_k1")
            self.assertEqual(dec.brick_ids, [f"brick_{target}"])
            self.assertGreater(dec.pruned_count, 170)
            self.assertLess(dec.latency_ms, 5.0)
            self.assertLess(wall_ms, 5.0)
        self.assertLess(max(latencies), 5.0)


class TestSensor5BrickHealthLintAndConfigRegistry(unittest.TestCase):
    def test_build_promoter_header_format_and_detection(self) -> None:
        hdr = build_promoter_header(
            1,
            8,
            ["./kvlink/studio/kernel.py", "kvlink/studio/adapters.py"],
            call_number="code/kvlink/kvlink.studio/core/r1",
        )
        self.assertTrue(hdr.startswith("<|im_start|>user\n[Shard 1/8 | "))
        self.assertIn("Call: code/kvlink/kvlink.studio/core/r1", hdr)
        self.assertIn("Files: kvlink/studio/kernel.py, kvlink/studio/adapters.py", hdr)
        self.assertTrue(hdr.endswith("]\n"))
        self.assertTrue(has_promoter_header(hdr + "def foo(): pass\n"))
        self.assertFalse(has_promoter_header("def foo(): pass\n"))

        # Compact truncation for many files keeps header well within 64-token budget
        many = build_promoter_header(2, 4, [f"src/deep/module_{i}.py" for i in range(10)])
        self.assertIn("more)", many)
        self.assertLess(len(many), 260)

        with self.assertRaises(ValueError):
            build_promoter_header(0, 4, ["a.py"])
        with self.assertRaises(ValueError):
            build_promoter_header(5, 4, ["a.py"])

    def test_helios_adapter_sensor5_extract_and_evict_health_lint(self) -> None:
        adapter = HeliosAdapter(base_url="http://127.0.0.1:18091")
        post_calls: list[tuple[str, dict]] = []
        metrics_seq: list[dict[str, int]] = []

        def fake_post(path, payload, timeout=180):
            post_calls.append((path, dict(payload)))
            if path == "/v1/kv/extract":
                if "unaligned" in payload["brick_id"]:
                    return 200, {"n_tokens": 100, "n_pages": 2, "extract_ms": 1.1}
                return 200, {"n_tokens": 256, "n_pages": 4, "extract_ms": 1.5}
            if path == "/v1/kv/evict":
                return 200, {"evicted": len(payload["brick_ids"]), "remaining": 0}
            return 200, {}

        def fake_metrics():
            return metrics_seq.pop(0) if metrics_seq else {}

        adapter._post = fake_post  # type: ignore[method-assign]
        adapter.metrics = fake_metrics  # type: ignore[method-assign]

        # Brick 1: promoter header + 64-token page aligned (256 tok / 4 pages) + 2 body special tokens
        promo = build_promoter_header(1, 2, ["src/a.py"], call_number="code/repo/src/core/r1")
        info1 = adapter.extract_brick(
            "aligned_b",
            promo + 'TOKENS = ["<|vision_start|>", "<|im_end|>"]\n',
            "sys",
            model_id="qwen4",
        )
        self.assertEqual(info1["tokens"], 256)
        self.assertEqual(info1["pages"], 4)

        e1 = adapter.brick_health_linter.get_entry(info1["helios_brick_id"])
        self.assertIsNotNone(e1)
        assert e1 is not None
        self.assertTrue(e1["has_promoter_header"])
        self.assertTrue(e1["page_aligned_64"])
        self.assertEqual(e1["token_count"], 256)
        self.assertEqual(e1["page_count"], 4)
        # 1 from promoter <|im_start|> + 2 from code TOKENS = 3 neutralized in body_text
        self.assertEqual(e1["neutralized_special_token_count"], 3)
        self.assertEqual(e1["post_evict_leaked_pages"], 0)

        # Brick 2: missing promoter header + unaligned (100 tokens / 2 pages) + 0 special tokens
        info2 = adapter.extract_brick("unaligned_b", "def plain(): return 42\n", "sys", model_id="qwen4")
        e2 = adapter.brick_health_linter.get_entry(info2["helios_brick_id"])
        self.assertIsNotNone(e2)
        assert e2 is not None
        self.assertFalse(e2["has_promoter_header"])
        self.assertFalse(e2["page_aligned_64"])
        self.assertEqual(e2["token_count"], 100)
        self.assertEqual(e2["page_count"], 2)
        self.assertEqual(e2["neutralized_special_token_count"], 0)

        # Clean eviction of Brick 2 (before=6 cached pages, after=4 -> 2 freed == 2 expected -> 0 leaked)
        metrics_seq.extend([{"flare_cached_kv_pages": 6}, {"flare_cached_kv_pages": 4}])
        ev2 = adapter.evict_brick("unaligned_b")
        self.assertTrue(ev2["ok"])
        self.assertEqual(ev2["post_evict_leaked_pages"], 0)

        # Leaky eviction of Brick 1 (expected 4 pages freed, before=4, after=3 -> only 1 freed -> 3 leaked!)
        metrics_seq.extend([{"flare_cached_kv_pages": 4}, {"flare_cached_kv_pages": 3}])
        ev1 = adapter.evict_brick("aligned_b")
        self.assertTrue(ev1["ok"])
        self.assertEqual(ev1["post_evict_leaked_pages"], 3)

        summary = adapter.brick_health_lint_summary()
        self.assertEqual(summary["total_extracted"], 2)
        self.assertEqual(summary["total_neutralized_special_tokens"], 3)
        self.assertEqual(summary["bricks_with_promoter_header"], 1)
        self.assertEqual(summary["bricks_missing_promoter_header"], 1)
        self.assertEqual(summary["bricks_page_aligned_64"], 1)
        self.assertEqual(summary["bricks_unaligned_64"], 1)
        self.assertEqual(summary["total_evicted"], 2)
        self.assertEqual(summary["total_post_evict_leaked_pages"], 3)
        self.assertEqual(summary["leaked_eviction_events"], 1)

        log = adapter.brick_health_lint_log(limit=10)
        self.assertEqual(len(log), 2)
        self.assertEqual(log[0]["post_evict_leaked_pages"], 3)

    def test_config_registry_schema_integrity_and_kernel_wiring(self) -> None:
        group_ids = {g["id"] for g in CONFIG_GROUPS}
        self.assertIn("router", group_ids)

        seen_keys: set[str] = set()
        for f in CONFIG_FIELDS:
            self.assertNotIn(f.key, seen_keys)
            seen_keys.add(f.key)
            self.assertIn(f.group, group_ids)
            # Every default must pass its own validator cleanly
            self.assertEqual(f.validate(f.default), f.default)
            sd = f.to_schema_dict()
            for req in ("key", "group", "label", "type", "default", "description", "requires_restart"):
                self.assertIn(req, sd)

        for key in (
            "router_confidence_gate_enabled",
            "router_confidence_min_margin",
            "router_confidence_min_score",
            "router_confidence_min_rare_hits",
            "router_confidence_rare_idf_floor",
            "router_confidence_max_cluster_k",
            "router_sigreg_fallback_enabled",
            "router_sigreg_margin_threshold",
            "router_sigreg_chunk_agg",
            "router_dual_idf_margin_threshold",
            "router_dual_idf_min_rare_hits",
        ):
            self.assertIn(key, FIELD_BY_KEY)
            self.assertEqual(FIELD_BY_KEY[key].group, "router")
            self.assertFalse(FIELD_BY_KEY[key].requires_restart)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = RuntimeConfigStore(root / "cfg.json")
            with self.assertRaises(ValueError):
                store.update({"router_confidence_min_margin": 0.5})
            with self.assertRaises(ValueError):
                store.update({"router_confidence_max_cluster_k": 0})

            kernel = StudioKernel(root, state_dir=root / "state")
            self.assertAlmostEqual(kernel.hippocampal_index.confidence_config.min_margin_ratio, 1.35)
            upd = kernel.update_studio_config({"router_confidence_min_margin": 2.1, "router_confidence_min_score": 2.5})
            self.assertTrue(upd["ok"])
            self.assertIn("router_confidence_min_margin", upd["applied_live"])
            self.assertAlmostEqual(kernel.hippocampal_index.confidence_config.min_margin_ratio, 2.1)
            self.assertAlmostEqual(kernel.hippocampal_index.confidence_config.min_top1_score, 2.5)

            # End-to-end StudioKernel route + live threshold effect + stale invalidation + lint summary
            kernel.hippocampal_index.register_brick("k1", file_paths=["src/k.py"], symbols=["kernel_unique_op"])
            for i in range(6):
                kernel.hippocampal_index.register_brick(
                    f"k_other_{i}", file_paths=[f"src/m_{i}.py"], symbols=[f"other_unique_op_{i}"]
                )
            r_ok = kernel.route_bricks_with_confidence("kernel_unique_op")
            self.assertTrue(r_ok["ok"])
            self.assertEqual(r_ok["action"], "mount_k1")
            self.assertEqual(r_ok["brick_ids"], ["k1"])

            # Raising min_score live via config_registry immediately enforces abstention
            kernel.update_studio_config({"router_confidence_min_score": 99.0})
            r_abs = kernel.route_bricks_with_confidence("kernel_unique_op")
            self.assertEqual(r_abs["action"], "abstain_trust_l3")
            self.assertEqual(r_abs["abstain_reason"], "low_top1_score")

            st = kernel.mark_file_stale("src/k.py")
            self.assertTrue(st["ok"])
            self.assertEqual(st["invalidated_brick_ids"], ["k1"])
            lint = kernel.brick_health_lint()
            self.assertTrue(lint["ok"])
            self.assertIn("summary", lint)


class TestSIGRegProjectorAndCompactStorage(unittest.TestCase):
    def test_zero_torch_import_at_module_load(self) -> None:
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys; "
            "import kvlink.studio.hippocampal_index as hi; "
            "assert 'torch' not in sys.modules, 'torch must not load on import'; "
            "assert hi.DEFAULT_SIGREG_DIM == 128; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=15,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_compact_fp16_and_fp32_brick_storage_and_multichunk(self) -> None:
        idx = HippocampalIndex()
        v1 = [1.0 if i == 0 else (0.2 if i == 1 else 0.0) for i in range(DEFAULT_SIGREG_DIM)]
        v2 = [1.0 if i == 2 else 0.0 for i in range(DEFAULT_SIGREG_DIM)]

        rec_fp16 = idx.register_brick(
            "b_fp16",
            file_paths=["docs/overview.md"],
            body_text="quarterly architecture summary",
            sigreg_embedding=v1,
            sigreg_dtype="float16",
        )
        self.assertTrue(rec_fp16.has_sigreg_embedding)
        self.assertEqual(rec_fp16.sigreg_dim, 128)
        self.assertEqual(rec_fp16.sigreg_chunks, 1)
        # Compact FP16: exactly 256 bytes per 128-d brick!
        self.assertEqual(rec_fp16.sigreg_embedding_bytes, 256)

        # Unpacked vector stays unit-normalized within FP16 precision
        unpacked = rec_fp16.get_sigreg_vectors()
        row0 = unpacked[0].tolist() if hasattr(unpacked, "tolist") else unpacked[0]
        norm = math.sqrt(sum(x * x for x in row0))
        self.assertAlmostEqual(norm, 1.0, places=2)

        # FP32 option uses 512 bytes; multi-chunk [4, 128] FP16 uses 1024 bytes
        rec_fp32 = idx.register_brick("b_fp32", file_paths=["docs/fp32.md"], sigreg_embedding=v2, sigreg_dtype="float32")
        self.assertEqual(rec_fp32.sigreg_embedding_bytes, 512)

        chunks = [[1.0 if i == c else 0.0 for i in range(128)] for c in range(4)]
        rec_multi = idx.register_brick("b_multi", file_paths=["docs/multi.md"], sigreg_embedding=chunks)
        self.assertEqual(rec_multi.sigreg_chunks, 4)
        self.assertEqual(rec_multi.sigreg_embedding_bytes, 1024)

        # Backward compatibility: brick without embedding
        rec_plain = idx.register_brick("b_plain", file_paths=["docs/plain.md"], symbols=["plain_only_sym"])
        self.assertFalse(rec_plain.has_sigreg_embedding)
        self.assertEqual(rec_plain.sigreg_embedding_bytes, 0)

        # Updating embedding post-registration works via set_brick_sigreg_embedding
        idx.set_brick_sigreg_embedding("b_plain", v2, dtype="float16")
        self.assertTrue(idx.get_brick("b_plain").has_sigreg_embedding)  # type: ignore[union-attr]
        self.assertEqual(idx.get_brick("b_plain").sigreg_embedding_bytes, 256)  # type: ignore[union-attr]

        st = idx.stats()
        self.assertEqual(st["sigreg_indexed_bricks"], 4)
        self.assertEqual(st["sigreg_total_bytes"], 256 + 512 + 1024 + 256)

        # Direct pack/unpack raw bytes round-trip
        raw, d, c, dt = pack_sigreg_embedding(v1, dtype="float16")
        self.assertEqual((len(raw), d, c, dt), (256, 128, 1, "float16"))
        out = unpack_sigreg_embedding(raw, d, chunks=c, dtype=dt)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 128)

    @unittest.skipUnless(_HAS_NUMPY and _HAS_TORCH and _SIGREG_CKPT_PATH.is_file(), "Requires numpy, torch, and sigreg_lam1_full.pt in KVDECK_SIGREG_DIR")
    def test_real_sigreg_lam1_full_weights_parity_npz_and_latency(self) -> None:
        import numpy as np
        import torch
        import torch.nn as nn

        proj = SIGRegProjector.from_pt(_SIGREG_CKPT_PATH)
        self.assertEqual(proj.in_dim, 768)
        self.assertEqual(proj.hidden_dim, 512)
        self.assertEqual(proj.out_dim, 128)
        self.assertEqual(proj.param_count, 821_888)
        self.assertEqual(proj.layers, (19, 24, 29))

        # Verify pure-NumPy forward pass matches PyTorch reference to <1e-5
        ckpt = torch.load(str(_SIGREG_CKPT_PATH), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        class _RefSIGReg(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(768)
                self.net = nn.Sequential(
                    nn.Linear(768, 512),
                    nn.GELU(),
                    nn.Linear(512, 512),
                    nn.GELU(),
                    nn.Linear(512, 128),
                )
                self.skip = nn.Linear(768, 128, bias=False)
                self.register_buffer("in_mu", torch.zeros(1, 768))
                self.register_buffer("in_sd", torch.ones(1, 768))

        ref = _RefSIGReg()
        ref.load_state_dict(sd)
        ref.eval()

        rng = np.random.default_rng(12345)
        X = rng.standard_normal((8, 768)).astype(np.float32)
        with torch.no_grad():
            xt = (torch.from_numpy(X) - ref.in_mu) / ref.in_sd
            xn = ref.norm(xt)
            z_ref = (ref.net(xn) + ref.skip(xn)).numpy()
            z_ref_n = z_ref / np.maximum(np.linalg.norm(z_ref, axis=-1, keepdims=True), 1e-12)

        z_np_raw = proj.encode(X, normalize=False)
        z_np_norm = proj.encode(X, normalize=True)
        self.assertLess(float(np.max(np.abs(z_ref - z_np_raw))), 1e-5)
        self.assertLess(float(np.max(np.abs(z_ref_n - z_np_norm))), 1e-5)

        # Verify zero-torch .npz sidecar export & reload in an isolated subprocess
        with tempfile.TemporaryDirectory() as td:
            npz_path = proj.save_npz(Path(td) / "sigreg_lam1_full.npz")
            proj_npz = SIGRegProjector.from_npz(npz_path)
            z_npz = proj_npz.encode(X, normalize=True)
            self.assertEqual(float(np.max(np.abs(z_np_norm - z_npz))), 0.0)

            env = dict(os.environ)
            repo_root = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            sub_code = (
                "import sys, numpy as np; "
                "from kvlink.studio.hippocampal_index import SIGRegProjector; "
                f"p = SIGRegProjector.from_checkpoint({str(npz_path)!r}); "
                "assert 'torch' not in sys.modules; "
                "out = p.encode(np.zeros(768, dtype=np.float32)); "
                "assert out.shape == (128,) and abs(float(np.linalg.norm(out)) - 1.0) < 1e-5; "
                "print('NPZ_ZERO_TORCH_OK')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", sub_code],
                capture_output=True,
                text=True,
                env=env,
                check=True,
                timeout=15,
            )
            self.assertEqual(proc.stdout.strip(), "NPZ_ZERO_TORCH_OK")

        # CPU single-query latency check (< 10.0 ms median under multi-threaded BLAS/CI; typical ~0.35 ms)
        q1 = X[0]
        _ = proj.encode(q1)
        t_samples = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = proj.encode(q1)
            t_samples.append((time.perf_counter() - t0) * 1000.0)
        self.assertLess(float(np.median(t_samples)), 10.0)

        # End-to-end HippocampalIndex projection from raw 768-d NoPE K -> 256-B FP16 brick -> Prose routing!
        idx = HippocampalIndex(sigreg_projector=proj)
        for i in range(4):
            idx.register_brick(
                f"prose_shard_{i}",
                file_paths=[f"docs/chapter_{i}.md"],
                body_text="shared discussion about historical events and quarterly plans",
                raw_nope_k=X[i],
            )
            self.assertEqual(idx.get_brick(f"prose_shard_{i}").sigreg_embedding_bytes, 256)  # type: ignore[union-attr]
        # Query vector close to shard 2's raw_nope_k with a natural-language prose query
        q_nope = X[2] + rng.normal(0.0, 0.05, size=(768,)).astype(np.float32)
        dec = idx.route_dual_channel(
            "What did the authors conclude about the timeline?",
            query_nope_k=q_nope,
        )
        self.assertTrue(dec.mount)
        self.assertEqual(dec.channel_used, "sigreg")
        self.assertEqual(dec.top_brick_id, "prose_shard_2")
        self.assertGreaterEqual(dec.sigreg_margin, DEFAULT_SIGREG_MARGIN_THRESHOLD)


class TestDualChannelConfidenceGate(unittest.TestCase):
    @staticmethod
    def _basis_vec(index: int, dim: int = 128) -> list[float]:
        return [1.0 if i == index else 0.0 for i in range(dim)]

    def _build_mixed_index(self) -> HippocampalIndex:
        idx = HippocampalIndex()
        # 6 background bricks for realistic rare-symbol IDF
        for i in range(6):
            idx.register_brick(
                f"bg_{i}",
                file_paths=[f"src/bg_{i}.py"],
                symbols=[f"background_util_{i}", "shared_context_word"],
                body_text="shared_context_word general background documentation text",
                sigreg_embedding=self._basis_vec(10 + i),
            )
        # Code brick with 2+ unique symbols
        idx.register_brick(
            "code_target",
            file_paths=["kvlink/core/rope_shift.py"],
            symbols=["apply_exact_rope_delta", "recompute_phase_table", "shared_context_word"],
            body_text="def apply_exact_rope_delta(k, offset): return recompute_phase_table(k, offset)",
            sigreg_embedding=self._basis_vec(0),
        )
        # Prose bricks with overlapping everyday vocabulary (zero df==1 query symbols!)
        idx.register_brick(
            "prose_finance",
            file_paths=["docs/q3_notes.md"],
            body_text="shared_context_word meeting summary regarding customer retention and budget outlook",
            sigreg_embedding=self._basis_vec(1),
        )
        idx.register_brick(
            "prose_travel",
            file_paths=["docs/trip_notes.md"],
            body_text="shared_context_word meeting summary regarding itinerary flights and hotel bookings",
            sigreg_embedding=self._basis_vec(2),
        )
        return idx

    def test_code_idf_priority_overrides_conflicting_sigreg_embedding(self) -> None:
        idx = self._build_mixed_index()
        # Query contains 2 rare exact code symbols -> Channel 1 (L1 Symbol-IDF) MUST fire first,
        # even if a conflicting SIGReg embedding strongly favors prose_travel!
        dec = idx.route_dual_channel(
            "How does apply_exact_rope_delta interact with recompute_phase_table?",
            query_embedding=self._basis_vec(2),
        )
        self.assertIsInstance(dec, DualChannelRouteDecision)
        self.assertTrue(dec.mount)
        self.assertEqual(dec.channel_used, "idf")
        self.assertEqual(dec.action, "mount_k1")
        self.assertEqual(dec.top_brick_id, "code_target")
        self.assertEqual(dec.brick_ids, ["code_target"])
        self.assertGreaterEqual(dec.idf_rare_hits, 2)
        self.assertGreaterEqual(dec.idf_margin, 1.25)
        self.assertTrue(len(dec.candidates) >= 1)
        d = dec.to_dict()
        self.assertEqual(d["channel_used"], "idf")
        self.assertEqual(d["top_brick_id"], "code_target")

    def test_prose_sigreg_fallback_solves_idf_abstention_blind_spot(self) -> None:
        idx = self._build_mixed_index()
        # Natural-language paraphrased prose query sharing only common meeting/summary words
        # (zero unique df==1 symbols) -> Channel 1 abstains, Channel 2 (L1.5 SIGReg) rescues
        # `prose_finance` cleanly with margin >= 0.047!
        q_emb = [0.0] * 128
        q_emb[1] = 0.85  # prose_finance
        q_emb[2] = 0.35  # prose_travel (smaller)
        prose_q = "What conclusions came out of the meeting summary regarding next quarter?"
        dec = idx.route_dual_channel(
            prose_q,
            query_embedding=q_emb,
        )
        self.assertTrue(dec.mount)
        self.assertEqual(dec.channel_used, "sigreg")
        self.assertEqual(dec.action, "mount_k1")
        self.assertEqual(dec.top_brick_id, "prose_finance")
        self.assertEqual(dec.brick_ids, ["prose_finance"])
        self.assertGreaterEqual(dec.sigreg_margin, DEFAULT_SIGREG_MARGIN_THRESHOLD)
        self.assertGreater(dec.sigreg_top1_score, dec.sigreg_top2_score)
        self.assertEqual(dec.sigreg_evaluated_count, 9)
        self.assertEqual(dec.candidates[0]["brick_id"], "prose_finance")
        self.assertEqual(dec.candidates[0]["channel"], "sigreg")

        # Convenience `query()` alias & extended `route_with_confidence()` behave identically
        dec_alias = idx.query(prose_q, query_embedding=q_emb)
        self.assertEqual(dec_alias.channel_used, "sigreg")
        self.assertEqual(dec_alias.top_brick_id, "prose_finance")

        dec_rwc = idx.route_with_confidence(prose_q, query_embedding=q_emb)
        self.assertTrue(dec_rwc.mount)
        self.assertEqual(dec_rwc.channel_used, "sigreg")
        self.assertEqual(dec_rwc.brick_ids, ["prose_finance"])
        self.assertGreaterEqual(dec_rwc.sigreg_margin, DEFAULT_SIGREG_MARGIN_THRESHOLD)

    def test_distractor_double_abstain_never_forces_wrong_brick(self) -> None:
        idx = HippocampalIndex()
        for i in range(6):
            idx.register_brick(
                f"bg_{i}",
                file_paths=[f"pkg/bg_{i}.py"],
                symbols=[f"bg_fn_{i}"],
                sigreg_embedding=self._basis_vec(20 + i),
            )
        # Two ambiguous distractor bricks with identical lexical symbols AND near-tied SIGReg vectors
        # (margin ~0.008 < 0.047, mirroring Stage-4 lbv2_11 distractor margin 0.0076)
        idx.register_brick(
            "distractor_a",
            file_paths=["pkg/a.py"],
            symbols=["ambiguous_dispatch_task", "shared_runner_hook"],
            sigreg_embedding=self._basis_vec(0),
        )
        idx.register_brick(
            "distractor_b",
            file_paths=["pkg/b.py"],
            symbols=["ambiguous_dispatch_task", "shared_runner_hook"],
            sigreg_embedding=self._basis_vec(1),
        )

        q_flat = [0.0] * 128
        q_flat[0] = 0.710
        q_flat[1] = 0.704  # top1 - top2 ≈ 0.006 << 0.047
        dec = idx.route_dual_channel(
            "ambiguous_dispatch_task shared_runner_hook",
            query_embedding=q_flat,
        )
        self.assertFalse(dec.mount)
        self.assertEqual(dec.channel_used, "abstain")
        self.assertEqual(dec.action, "abstain_trust_l3")
        self.assertIsNone(dec.top_brick_id)
        self.assertEqual(dec.brick_ids, [])
        self.assertLess(dec.sigreg_margin, DEFAULT_SIGREG_MARGIN_THRESHOLD)
        self.assertEqual(dec.sigreg_abstain_reason, "sigreg_low_margin")
        self.assertLess(dec.confidence, 0.5)

    def test_channel2_respects_methylation_and_shelf_filter(self) -> None:
        idx = self._build_mixed_index()
        idx.mark_stale("docs/q3_notes.md", reason="edited")

        # prose_finance is methylated, so Channel 2 skips it and must not mount stale brick
        q_emb = [0.0] * 128
        q_emb[1] = 0.99  # points exclusively to methylated prose_finance
        q_emb[2] = 0.02
        dec_fresh = idx.route_dual_channel("What happened to the budget?", query_embedding=q_emb)
        self.assertNotIn("prose_finance", dec_fresh.brick_ids)
        self.assertFalse(dec_fresh.mount)

        # With include_stale=True, prose_finance is visible again
        dec_stale = idx.route_dual_channel(
            "What happened to the budget?", query_embedding=q_emb, include_stale=True
        )
        self.assertTrue(dec_stale.mount)
        self.assertEqual(dec_stale.top_brick_id, "prose_finance")

        # Shelf filtering restricts Channel 2 candidates cleanly
        q_code = self._basis_vec(0)
        dec_docs_only = idx.route_dual_channel(
            "general prose question", query_embedding=q_code, shelf_prefix="docs/workspace"
        )
        self.assertFalse(dec_docs_only.mount)

    def test_dual_channel_200_brick_latency_against_a_plain_loop(self) -> None:
        idx = HippocampalIndex()
        # Generate 200 distinct deterministic unit vectors in D=128
        vecs: list[list[float]] = []
        for i in range(200):
            vec = [math.sin((i + 1) * (d + 1) * 0.371 + (i % 13) * 0.5) for d in range(128)]
            vecs.append(vec)
            idx.register_brick(
                f"b_{i}",
                file_paths=[f"docs/doc_{i}.md"],
                body_text="shared common prose vocabulary across documents",
                sigreg_embedding=vec,
            )
        q_emb = list(vecs[42])
        # Warm cache once
        _ = idx.route_dual_channel("general prose query", query_embedding=q_emb)
        latencies = []
        yardsticks = []  # the plain loop over the same 200 vectors, on this machine in the same moment
        for _ in range(20):
            t0 = time.perf_counter()
            dec = idx.route_dual_channel("general prose query", query_embedding=q_emb)
            t1 = time.perf_counter()
            _ = [sum(x * y for x, y in zip(q_emb, v)) for v in vecs]
            t2 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            yardsticks.append((t2 - t1) * 1000.0)
            self.assertEqual(dec.channel_used, "sigreg")
            self.assertEqual(dec.top_brick_id, "b_42")
        self.assertLess(max(latencies), 5.0)
        self.assertLess(sorted(latencies)[10], 2.0 * sorted(yardsticks)[10])

    def test_live_config_registry_dual_channel_kernel_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kernel = StudioKernel(root, state_dir=root / "state")
            self.assertAlmostEqual(
                kernel.hippocampal_index.confidence_config.sigreg_margin_threshold,
                DEFAULT_SIGREG_MARGIN_THRESHOLD,
            )
            kernel.hippocampal_index.register_brick(
                "p0", file_paths=["docs/p0.md"], body_text="common prose", sigreg_embedding=self._basis_vec(0)
            )
            kernel.hippocampal_index.register_brick(
                "p1", file_paths=["docs/p1.md"], body_text="common prose", sigreg_embedding=self._basis_vec(1)
            )
            q_emb = [0.0] * 128
            q_emb[0] = 0.78
            q_emb[1] = 0.62  # normalized margin ~0.16 >= 0.047

            r1 = kernel.route_bricks_dual_channel("What is the summary?", query_embedding=q_emb)
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["mount"])
            self.assertEqual(r1["channel_used"], "sigreg")
            self.assertEqual(r1["top_brick_id"], "p0")

            # Live threshold raise via config_registry immediately enforces abstention
            kernel.update_studio_config({"router_sigreg_margin_threshold": 0.50})
            r2 = kernel.route_bricks_dual_channel("What is the summary?", query_embedding=q_emb)
            self.assertFalse(r2["mount"])
            self.assertEqual(r2["channel_used"], "abstain")

            # Disabling SIGReg fallback live prevents Channel 2 firing even at threshold 0.0
            kernel.update_studio_config({"router_sigreg_margin_threshold": 0.0, "router_sigreg_fallback_enabled": False})
            r3 = kernel.route_bricks_dual_channel("What is the summary?", query_embedding=q_emb)
            self.assertFalse(r3["mount"])
            self.assertEqual(r3["sigreg_abstain_reason"], "sigreg_disabled")


class TestCanonicalAstHashCosmeticVsSemantic(unittest.TestCase):
    def test_python_cosmetic_edits_produce_identical_hash(self) -> None:
        base = (
            "def compute_score(items, scale=1.0):\n"
            '    """Compute scaled total."""\n'
            "    # initialize running sum\n"
            "    total = 0.0\n"
            "    for entry in items:\n"
            "        if entry > 0:\n"
            "            total += entry * scale\n"
            "    return total\n"
        )
        # 1) Comment + whitespace + docstring rephrasing
        cos_docs = (
            "def compute_score(items, scale=1.0):\n"
            '    """Reworded docstring describing scaled aggregate."""\n\n'
            "    # different comment wording\n"
            "    total   =   0.0\n"
            "    for entry in items:\n"
            "        if entry > 0:\n"
            "            total += (entry * scale)\n"
            "    return total\n"
        )
        # 2) Pure local variable alpha-renaming (`total -> acc`, `entry -> elem`)
        cos_rename = (
            "def compute_score(items, scale=1.0):\n"
            '    """Compute scaled total."""\n'
            "    acc = 0.0\n"
            "    for elem in items:\n"
            "        if elem > 0:\n"
            "            acc += elem * scale\n"
            "    return acc\n"
        )
        self.assertEqual(canonical_ast_hash(base), canonical_ast_hash(cos_docs))
        self.assertEqual(canonical_ast_hash(base), canonical_ast_hash(cos_rename))
        self.assertTrue(is_cosmetic_edit(base, cos_docs))
        self.assertTrue(is_cosmetic_edit(base, cos_rename))

        # With alpha_rename_locals=False, variable rename changes hash while comments still match
        self.assertEqual(
            canonical_ast_hash(base, alpha_rename_locals=False),
            canonical_ast_hash(cos_docs, alpha_rename_locals=False),
        )
        self.assertNotEqual(
            canonical_ast_hash(base, alpha_rename_locals=False),
            canonical_ast_hash(cos_rename, alpha_rename_locals=False),
        )

    def test_python_semantic_edits_always_change_hash(self) -> None:
        base = (
            "def validate_bounds(x, limit):\n"
            "    offset = x + 1\n"
            "    if offset < limit:\n"
            "        return (x, offset)\n"
            "    raise ValueError('out of range')\n"
        )
        semantic_variants = [
            base.replace("x + 1", "x - 1"),                  # off_by_one
            base.replace("offset < limit", "offset <= limit"),  # flipped_comparison
            base.replace("(x, offset)", "(offset, x)"),       # swapped_args_or_return
            base.replace("raise ValueError('out of range')", "return (0, 0)"),  # removed_exception
            base.replace("def validate_bounds(x, limit):", "def validate_bounds(limit, x):"),  # param reorder
        ]
        h_base = canonical_ast_hash(base)
        for variant in semantic_variants:
            self.assertNotEqual(h_base, canonical_ast_hash(variant))
            self.assertFalse(is_cosmetic_edit(base, variant))

    def test_non_python_and_syntax_error_fallback(self) -> None:
        js_a = "function add(a, b) { /* sum */ return a + b; // ok\n}"
        js_b = "function add(a, b) {\n    // rewritten comment\n    return a + b;\n}"
        js_sem = "function add(a, b) { return a - b; }"
        self.assertEqual(canonical_ast_hash(js_a, lang="js"), canonical_ast_hash(js_b, lang="js"))
        self.assertNotEqual(canonical_ast_hash(js_a, lang="js"), canonical_ast_hash(js_sem, lang="js"))

        # Malformed Python gracefully falls back without raising SyntaxError
        bad_a = "def broken(:\n  # comment a\n  x = 1"
        bad_b = "def broken(:\n  # comment b\n  x = 1"
        self.assertEqual(canonical_ast_hash(bad_a, lang="python"), canonical_ast_hash(bad_b, lang="python"))

    def test_mark_stale_if_semantic_skips_cosmetic_methylation(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick("b_mod", file_paths=["src/math_ops.py"], symbols=["add_one"])
        pre = "def add_one(v):\n    # add one\n    res = v + 1\n    return res\n"
        post_cos = "def add_one(v):\n    # increment value\n    out = v + 1\n    return out\n"
        post_sem = "def add_one(v):\n    res = v + 2\n    return res\n"

        changed_cos, inv_cos = idx.mark_stale_if_semantic("src/math_ops.py", pre, post_cos)
        self.assertFalse(changed_cos)
        self.assertIsNone(inv_cos)
        self.assertFalse(idx.get_brick("b_mod").methylated)  # type: ignore[union-attr]

        changed_sem, inv_sem = idx.mark_stale_if_semantic("src/math_ops.py", pre, post_sem)
        self.assertTrue(changed_sem)
        self.assertIsNotNone(inv_sem)
        self.assertEqual(inv_sem.invalidated_brick_ids, ("b_mod",))  # type: ignore[union-attr]
        self.assertTrue(idx.get_brick("b_mod").methylated)  # type: ignore[union-attr]

    @unittest.skipUnless(_VOE_PAIRS_PATH.is_file(), "Requires voe_cow_pairs_20.json artifact")
    def test_voe_cow_20_real_pairs_perfect_auroc_1_000(self) -> None:
        pairs = json.loads(_VOE_PAIRS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(pairs), 20)
        for p in pairs:
            h_pre = canonical_ast_hash(p["pre"], lang="python")
            h_cos = canonical_ast_hash(p["post_cosmetic"], lang="python")
            h_sem = canonical_ast_hash(p["post_semantic"], lang="python")
            self.assertEqual(h_pre, h_cos, f"Cosmetic edit drifted on {p['pair_id']} ({p['cosmetic_type']})")
            self.assertNotEqual(h_pre, h_sem, f"Semantic edit missed on {p['pair_id']} ({p['semantic_type']})")


if __name__ == "__main__":
    unittest.main()
