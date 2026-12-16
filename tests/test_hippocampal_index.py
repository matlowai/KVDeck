"""Unit tests for L1 Hippocampal Index, Sensor #2 Confidence Gate, Sensor #5 Brick Health Lint,
and centralized router config schema integrity."""
from __future__ import annotations

from pathlib import Path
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
    HippocampalIndex,
    RouterConfidenceConfig,
    SymbolBloomFilter,
    assign_call_number,
)
from kvlink.studio.kernel import StudioKernel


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


if __name__ == "__main__":
    unittest.main()
