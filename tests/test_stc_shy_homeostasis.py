"""Tests for STC-SHY-30R: Synaptic Tagging & Capture + SHY Homeostatic Sleep Downscaling.

Covers:
  1. 30-reset multi-session trace proving unbounded salience saturation without SHY vs.
     bounded mean salience (~1.0), exact rank preservation, protected roots, and bounded
     Hebbian edges with `HippocampalIndex.apply_homeostatic_sleep_downscaling(...)`.
  2. Water-filling clamp renormalization, edge L1 budget cap, weak-edge pruning, and
     strict input validation.
  3. Synaptic Tagging & Capture (`tag_provisional_event`, `capture_tagged_events_on_surprise`,
     `sweep_decayed_tags`) across routine decay, retroactive causal-parent DAG propagation,
     temporal window capture, grounded-surprise firewall, tainted-event exclusion, and
     Silent Invariant Starvation (`do_not_revert` / `verified_edit` roots).
  4. Content-addressed `.kvcore/` SHA-256 round-trip & legacy serialization byte-parity.
  5. Opt-in backward-compatible `75%` wrap hook on `ContextLifecycleManager` & `StudioKernel`.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
import tomllib
import unittest

from kvlink.studio import (
    CausalEvent,
    ContextLifecycleManager,
    DEFAULT_SHY_DECAY_RATE,
    DEFAULT_SHY_TARGET_MEAN_SALIENCE,
    HippocampalIndex,
    StudioKernel,
    VALID_SURPRISE_KINDS,
    capture_tagged_events_on_surprise,
    create_core,
    load_checkpoint,
    save_checkpoint,
    sweep_decayed_tags,
    tag_provisional_event,
)


class TestSHYHomeostaticSleepDownscaling(unittest.TestCase):
    def _build_10_brick_index(self) -> HippocampalIndex:
        idx = HippocampalIndex()
        idx.register_brick("root_soul", body_text="immutable soul invariants", salience=2.65)
        for name in ("hot_brick", "warm_brick", "mild_brick"):
            idx.register_brick(name, body_text=f"subsystem {name}", salience=1.0)
        for i in range(6):
            idx.register_brick(f"bg_{i}", body_text=f"background module {i}", salience=1.0)
        return idx

    def test_30_reset_shy_prevents_salience_and_hebbian_saturation(self) -> None:
        idx_raw = self._build_10_brick_index()
        idx_shy = self._build_10_brick_index()

        # Seed a weak transient noise edge that should be pruned by SHY over wraps
        idx_raw.record_coactivation(["bg_0", "bg_1"], outcome_success=True, weight_delta=0.06)
        idx_shy.record_coactivation(["bg_0", "bg_1"], outcome_success=True, weight_delta=0.06)

        # Seed a protected root edge (both endpoints protected)
        idx_shy.register_brick("root_spec", body_text="immutable spec", salience=2.40)
        idx_raw.register_brick("root_spec", body_text="immutable spec", salience=2.40)
        idx_raw.record_coactivation(["root_soul", "root_spec"], outcome_success=True, weight_delta=0.80)
        idx_shy.record_coactivation(["root_soul", "root_spec"], outcome_success=True, weight_delta=0.80)
        # Re-pin exact protected saliences after coactivation seed
        idx_raw.get_brick("root_soul").salience = 2.65  # type: ignore[union-attr]
        idx_shy.get_brick("root_soul").salience = 2.65  # type: ignore[union-attr]
        idx_raw.get_brick("root_spec").salience = 2.40  # type: ignore[union-attr]
        idx_shy.get_brick("root_spec").salience = 2.40  # type: ignore[union-attr]

        protected = ("root_soul", "root_spec")
        unprotected_names = ["hot_brick", "warm_brick", "mild_brick"] + [f"bg_{i}" for i in range(6)]

        for wrap in range(1, 31):
            for idx in (idx_raw, idx_shy):
                # Hot brick co-activates every wrap
                idx.record_coactivation(["hot_brick", "bg_2"], outcome_success=True, weight_delta=0.25)
                idx.boost_salience("hot_brick", delta=0.15)
                # Warm brick co-activates every 2 wraps
                if wrap % 2 == 0:
                    idx.record_coactivation(["warm_brick", "bg_3"], outcome_success=True, weight_delta=0.20)
                    idx.boost_salience("warm_brick", delta=0.10)
                # Mild brick co-activates every 3 wraps
                if wrap % 3 == 0:
                    idx.boost_salience("mild_brick", delta=0.10)

            summary = idx_shy.apply_homeostatic_sleep_downscaling(
                target_mean_salience=DEFAULT_SHY_TARGET_MEAN_SALIENCE,
                decay_rate=DEFAULT_SHY_DECAY_RATE,
                min_salience=0.1,
                max_salience=3.0,
                protected_ids=protected,
            )
            self.assertAlmostEqual(summary["unprotected_mean_salience_after"], 1.0, places=4)
            self.assertEqual(summary["protected_brick_ids"], ["root_soul", "root_spec"])

        # (a) Without SHY: both hot_brick and warm_brick saturate at ceiling 3.0 -> rank collapsed!
        raw_hot = idx_raw.get_brick("hot_brick").salience  # type: ignore[union-attr]
        raw_warm = idx_raw.get_brick("warm_brick").salience  # type: ignore[union-attr]
        raw_unprot_mean = sum(idx_raw.get_brick(b).salience for b in unprotected_names) / len(unprotected_names)  # type: ignore[union-attr]
        self.assertEqual(raw_hot, 3.0)
        self.assertEqual(raw_warm, 3.0)
        self.assertGreater(raw_unprot_mean, 1.5)
        self.assertGreater(idx_raw.get_coactivation_weight("bg_0", "bg_1"), 0.0)

        # (b) With SHY: mean stays ~1.0, zero ceiling saturation, strict rank order & protected roots intact!
        shy_hot = idx_shy.get_brick("hot_brick").salience  # type: ignore[union-attr]
        shy_warm = idx_shy.get_brick("warm_brick").salience  # type: ignore[union-attr]
        shy_mild = idx_shy.get_brick("mild_brick").salience  # type: ignore[union-attr]
        shy_bg = idx_shy.get_brick("bg_5").salience  # type: ignore[union-attr]
        shy_unprot_mean = sum(idx_shy.get_brick(b).salience for b in unprotected_names) / len(unprotected_names)  # type: ignore[union-attr]

        self.assertAlmostEqual(shy_unprot_mean, 1.0, places=4)
        self.assertLess(shy_hot, 2.95)
        self.assertGreater(shy_hot, shy_warm)
        self.assertGreater(shy_warm, shy_mild)
        self.assertGreater(shy_mild, shy_bg)
        self.assertGreaterEqual(shy_bg, 0.1)

        # Protected roots untouched across all 30 wraps
        self.assertAlmostEqual(idx_shy.get_brick("root_soul").salience, 2.65, places=6)  # type: ignore[union-attr]
        self.assertAlmostEqual(idx_shy.get_brick("root_spec").salience, 2.40, places=6)  # type: ignore[union-attr]
        # Protected-to-protected edge untouched; stale weak bg_0<->bg_1 noise edge pruned
        self.assertAlmostEqual(idx_shy.get_coactivation_weight("root_soul", "root_spec"), 0.80, places=6)
        self.assertEqual(idx_shy.get_coactivation_weight("bg_0", "bg_1"), 0.0)
        self.assertNotIn("bg_1", idx_shy._hebbian_adj.get("bg_0", set()))
        # Active coactivation edge stays bounded below clamp ceiling 2.0
        self.assertLess(idx_shy.get_coactivation_weight("hot_brick", "bg_2"), 1.99)

    def test_shy_water_filling_ratio_preservation_edge_budget_and_validation(self) -> None:
        # 1. Exact ratio preservation when decay_rate=1.0 and unclamped
        idx = HippocampalIndex()
        idx.register_brick("a", salience=3.0)
        idx.register_brick("b", salience=2.0)
        idx.register_brick("c", salience=1.0)
        res = idx.apply_homeostatic_sleep_downscaling(target_mean_salience=1.0, decay_rate=1.0)
        self.assertAlmostEqual(res["mean_salience_after"], 1.0, places=6)
        self.assertAlmostEqual(idx.get_brick("a").salience, 1.5, places=6)  # type: ignore[union-attr]
        self.assertAlmostEqual(idx.get_brick("b").salience, 1.0, places=6)  # type: ignore[union-attr]
        self.assertAlmostEqual(idx.get_brick("c").salience, 0.5, places=6)  # type: ignore[union-attr]

        # 2. Water-filling maintains exact target mean even when a floor clamp triggers
        idx2 = HippocampalIndex()
        idx2.register_brick("hi1", salience=2.9)
        idx2.register_brick("hi2", salience=2.8)
        idx2.register_brick("lo1", salience=0.1)
        idx2.register_brick("lo2", salience=0.1)
        res2 = idx2.apply_homeostatic_sleep_downscaling(
            target_mean_salience=1.0,
            decay_rate=1.0,
            min_salience=0.1,
            max_salience=3.0,
        )
        self.assertAlmostEqual(res2["mean_salience_after"], 1.0, places=5)
        self.assertGreater(idx2.get_brick("hi1").salience, idx2.get_brick("hi2").salience)  # type: ignore[union-attr]
        self.assertAlmostEqual(idx2.get_brick("lo1").salience, 0.1, places=5)  # type: ignore[union-attr]

        # 3. Total L1 Hebbian edge budget enforcement
        idx2.record_coactivation(["hi1", "hi2"], outcome_success=True, weight_delta=1.5)
        idx2.record_coactivation(["hi1", "lo1"], outcome_success=True, weight_delta=1.5)
        idx2.record_coactivation(["hi2", "lo2"], outcome_success=True, weight_delta=1.5)
        res_budget = idx2.apply_homeostatic_sleep_downscaling(
            target_mean_salience=1.0,
            decay_rate=0.95,
            max_total_edge_weight=1.2,
        )
        self.assertLessEqual(res_budget["total_edge_weight_after"], 1.2 + 1e-6)

        # 4. Empty & all-protected indexes do not fail
        empty_idx = HippocampalIndex()
        empty_res = empty_idx.apply_homeostatic_sleep_downscaling()
        self.assertEqual(empty_res["brick_count"], 0)
        self.assertEqual(empty_res["scaled_brick_count"], 0)

        all_prot = idx.apply_homeostatic_sleep_downscaling(protected_ids=("a", "b", "c"))
        self.assertEqual(all_prot["scaled_brick_count"], 0)

        # 5. Strict validation on bad arguments
        with self.assertRaises(ValueError):
            idx.apply_homeostatic_sleep_downscaling(decay_rate=0.0)
        with self.assertRaises(ValueError):
            idx.apply_homeostatic_sleep_downscaling(target_mean_salience=3.5, max_salience=3.0)
        with self.assertRaises(ValueError):
            idx.apply_homeostatic_sleep_downscaling(min_salience=0.0)
        with self.assertRaises(ValueError):
            idx.apply_homeostatic_sleep_downscaling(max_total_edge_weight=-1.0)

    def test_shy_negative_hebbian_distractor_edges_decay_and_prune(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick("anchor", salience=1.5)
        idx.register_brick("distractor_weak", salience=0.8)
        idx.register_brick("distractor_strong", salience=0.8)
        idx.record_coactivation(["anchor", "distractor_weak"], outcome_success=False, weight_delta=-0.055)
        idx.record_coactivation(["anchor", "distractor_strong"], outcome_success=False, weight_delta=-0.60)

        res = idx.apply_homeostatic_sleep_downscaling(decay_rate=0.80, edge_prune_threshold=0.05)
        # -0.055 * 0.80 = -0.044 -> pruned because |-0.044| < 0.05
        self.assertEqual(res["edges_pruned"], 1)
        self.assertEqual(idx.get_coactivation_weight("anchor", "distractor_weak"), 0.0)
        self.assertNotIn("distractor_weak", idx._hebbian_adj.get("anchor", set()))
        # -0.60 * 0.80 = -0.48 -> retained with negative sign preserved
        self.assertAlmostEqual(idx.get_coactivation_weight("anchor", "distractor_strong"), -0.48, places=6)

    def test_shy_hub_ratio_reduction_and_uniform_fixed_point(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick("hub", salience=3.0)
        for i in range(4):
            idx.register_brick(f"leaf_{i}", salience=0.5)
        res = idx.apply_homeostatic_sleep_downscaling(target_mean_salience=1.0, decay_rate=0.85)
        self.assertLess(res["hub_ratio_after"], res["hub_ratio_before"])
        self.assertAlmostEqual(res["mean_salience_after"], 1.0, places=6)

        # Uniform 1.0 index is an exact fixed point
        uni = HippocampalIndex()
        for i in range(5):
            uni.register_brick(f"u_{i}", salience=1.0)
        res_u = uni.apply_homeostatic_sleep_downscaling(target_mean_salience=1.0, decay_rate=0.90)
        self.assertAlmostEqual(res_u["mean_salience_after"], 1.0, places=6)
        self.assertAlmostEqual(res_u["max_salience_after"], 1.0, places=6)
        self.assertAlmostEqual(res_u["scale_factor"], 1.0, places=6)


class TestSynapticTaggingAndCapture(unittest.TestCase):
    def test_stc_routine_decay_and_retroactive_dag_capture(self) -> None:
        core = create_core("stc_dag_demo", soul_preset="strict_systems_engineer")

        # Turn 1: Quiet exploratory file read that later becomes the causal root of a bug fix
        ev1 = tag_provisional_event(
            core,
            turn_id=1,
            event_id="ev_root_read",
            brick_id="brick_auth",
            event_target="auth/session.py",
            change_summary="Read token expiry parser in auth/session.py",
            ttl_wraps=3,
        )
        # Turn 2: Follow-up edit building on Turn 1
        ev2 = tag_provisional_event(
            core,
            turn_id=2,
            event_id="ev_mid_patch",
            parent_event_ids=["ev_root_read"],
            brick_id="brick_auth",
            event_target="auth/session.py",
            change_summary="Adjusted clock skew check in validate_token()",
            ttl_wraps=3,
        )
        # Turn 6: Unrelated routine exploratory turn (far outside causal_window & not in DAG)
        ev_noise = tag_provisional_event(
            core,
            turn_id=6,
            event_id="ev_routine_noise",
            brick_id="brick_readme",
            event_target="README.md",
            change_summary="Skimmed README formatting notes",
            ttl_wraps=2,
        )
        # Turn 16: Nearby provisional turn inside causal_window=5 of Turn 18
        ev_near = tag_provisional_event(
            core,
            turn_id=16,
            event_id="ev_near_helper",
            brick_id="brick_tests",
            event_target="tests/test_session.py",
            change_summary="Inspected clock fixture setup before running pytest",
            ttl_wraps=2,
        )
        # Turn 18: Grounded external surprise burst (pytest_flip) referencing Turn 2 -> Turn 1 DAG
        ev_burst = tag_provisional_event(
            core,
            turn_id=18,
            event_id="ev_pytest_flip",
            parent_event_ids=["ev_mid_patch"],
            brick_id="brick_auth",
            event_target="auth/session.py",
            change_summary="pytest flipped FAIL->PASS after fixing off-by-one UTC skew",
            dead_ends_rejected=["local naive datetime comparison"],
            ttl_wraps=3,
        )

        self.assertEqual(ev1.stc_state, "provisional")
        self.assertEqual(ev2.stc_state, "provisional")
        self.assertEqual(ev_noise.stc_state, "provisional")
        self.assertEqual(ev_near.stc_state, "provisional")
        self.assertEqual(ev_burst.stc_state, "provisional")

        cap = capture_tagged_events_on_surprise(
            core,
            trigger_event_id="ev_pytest_flip",
            surprise_kind="pytest_flip",
            causal_window=5,
        )
        # Retroactive DAG captured ev_root_read (17 turns earlier!) + ev_mid_patch + ev_pytest_flip
        self.assertEqual(cap["dag_captured_ids"], ["ev_root_read", "ev_mid_patch", "ev_pytest_flip"])
        self.assertIn("ev_near_helper", cap["window_captured_ids"])
        self.assertNotIn("ev_routine_noise", cap["captured_event_ids"])
        self.assertGreater(cap["lessons_added"], 0)
        self.assertIn("STC:pytest_flip", core.history.lessons_md)

        for eid in ("ev_root_read", "ev_mid_patch", "ev_pytest_flip", "ev_near_helper"):
            ev = core.history._find_event_by_id(eid)
            self.assertIsNotNone(ev)
            self.assertEqual(ev.stc_state, "captured")  # type: ignore[union-attr]
            self.assertIsNone(ev.stc_ttl_wraps)  # type: ignore[union-attr]

        # Sweep 1 wrap: routine noise survives with ttl=1
        s1 = sweep_decayed_tags(core, wraps_elapsed=1)
        self.assertEqual(s1["pruned_count"], 0)
        self.assertEqual(s1["surviving_provisional_count"], 1)
        self.assertEqual(s1["captured_count"], 4)

        # Sweep 2nd wrap: routine noise expires (ttl 2 -> 0) and is pruned cleanly; captured chain survives!
        s2 = sweep_decayed_tags(core, wraps_elapsed=1)
        self.assertEqual(s2["pruned_count"], 1)
        self.assertEqual(s2["expired_event_ids"], ["ev_routine_noise"])
        self.assertEqual(s2["captured_count"], 4)
        self.assertIsNone(core.history._find_event_by_id("ev_routine_noise"))

        # Even after 30 more wraps, captured events remain permanently in `.kvcore/`
        s30 = sweep_decayed_tags(core, wraps_elapsed=30)
        self.assertEqual(s30["pruned_count"], 0)
        self.assertEqual(s30["captured_count"], 4)

    def test_stc_ungrounded_surprise_rejected_tainted_excluded_and_dnr_guard(self) -> None:
        core = create_core("stc_guards")

        # 1. Silent Invariant Starvation guard: Turn-1 do_not_revert root auto-captures permanently
        parent_ev = core.tag_provisional_event(
            turn_id=1,
            event_id="ev_arch_context",
            target="AGENTS.md",
            change_summary="Reviewed storage boundary contract",
            ttl_wraps=2,
        )
        dnr_ev = core.tag_provisional_event(
            turn_id=2,
            event_id="ev_dnr_vault",
            parent_event_ids=["ev_arch_context"],
            target="storage/policy.py",
            change_summary="Locked vault isolation invariant",
            do_not_revert=["never touch /mnt/vault without owner approval"],
            ttl_wraps=2,
        )
        self.assertEqual(dnr_ev.stc_state, "captured")
        self.assertEqual(dnr_ev.stc_surprise_kind, "do_not_revert")
        # Its causal parent was also retroactively captured!
        self.assertEqual(parent_ev.stc_state, "captured")

        # 2. verified_edit root auto-captures permanently
        ver_ev = core.tag_provisional_event(
            turn_id=3,
            event_id="ev_verified",
            target="kvlink/router.py",
            change_summary="Verified threshold calibration",
            verification_tier="verified_edit",
            ttl_wraps=2,
        )
        self.assertEqual(ver_ev.stc_state, "captured")
        self.assertEqual(ver_ev.stc_surprise_kind, "verified_edit")

        # 3. Ungrounded LLM self-ratings MUST be rejected
        core.tag_provisional_event(
            turn_id=4,
            event_id="ev_claim",
            target="misc.py",
            change_summary="Speculative hypothesis",
            ttl_wraps=2,
        )
        for bad_kind in ("llm_self_rating", "high_confidence", "vibes", ""):
            with self.assertRaises(ValueError):
                core.capture_tagged_events_on_surprise("ev_claim", bad_kind)

        # All valid grounded surprise kinds are accepted
        for i, kind in enumerate(VALID_SURPRISE_KINDS, start=10):
            eid = f"ev_kind_{i}"
            core.tag_provisional_event(
                turn_id=i,
                event_id=eid,
                target=f"mod_{i}.py",
                change_summary=f"Grounded event for {kind}",
                ttl_wraps=2,
            )
            res = core.capture_tagged_events_on_surprise(eid, kind, causal_window=0)
            self.assertEqual(res["surprise_kind"], kind)
            self.assertIn(eid, res["captured_event_ids"])

        # 4. Tainted events (cascading tombstones) must NOT be captured
        core.tag_provisional_event(
            turn_id=30,
            event_id="ev_bad_root",
            target="stale.py",
            change_summary="Superseded assumption",
            ttl_wraps=3,
        )
        core.tag_provisional_event(
            turn_id=31,
            event_id="ev_child_ok",
            parent_event_ids=["ev_bad_root"],
            target="fresh.py",
            change_summary="New observation",
            ttl_wraps=3,
        )
        core.history._find_event_by_id("ev_bad_root").tainted = True  # type: ignore[union-attr]
        cap_taint = core.capture_tagged_events_on_surprise("ev_child_ok", "semantic_ast_break", causal_window=2)
        self.assertIn("ev_child_ok", cap_taint["captured_event_ids"])
        self.assertNotIn("ev_bad_root", cap_taint["captured_event_ids"])

        # Survives 30 wraps
        sweep = core.sweep_decayed_tags(wraps_elapsed=30)
        self.assertIsNotNone(core.history._find_event_by_id("ev_dnr_vault"))
        self.assertIsNotNone(core.history._find_event_by_id("ev_arch_context"))
        self.assertIsNotNone(core.history._find_event_by_id("ev_verified"))
        self.assertGreaterEqual(sweep["captured_count"], 10)

    def test_stc_kvcore_checkpoint_roundtrip_and_legacy_sha_compat(self) -> None:
        # Legacy CausalEvent without STC fields emits zero stc_* keys
        legacy = CausalEvent(
            turn_id=1,
            timestamp=1700000000.0,
            brick_id="b0",
            rev=1,
            target="foo.py",
            change_summary="legacy edit",
        )
        d = legacy.to_dict()
        for k in ("stc_state", "stc_tag_strength", "stc_ttl_wraps", "stc_captured_by", "stc_surprise_kind"):
            self.assertNotIn(k, d)

        # Round-trip save_checkpoint -> load_checkpoint preserves STC state + SHA-256 integrity
        core = create_core("stc_persist", soul_preset="exploratory_architect")
        core.history.append_event(event=legacy)
        core.tag_provisional_event(
            turn_id=2,
            event_id="ev_prov",
            target="bar.py",
            change_summary="provisional read",
            ttl_wraps=3,
            tag_strength=0.85,
        )
        core.tag_provisional_event(
            turn_id=3,
            event_id="ev_scar",
            parent_event_ids=["ev_prov"],
            target="bar.py",
            change_summary="obstruction pivot scar",
            ttl_wraps=3,
        )
        core.capture_tagged_events_on_surprise("ev_scar", "obstruction_pivot_scar", causal_window=2)
        core.tag_provisional_event(
            turn_id=4,
            event_id="ev_still_prov",
            target="tmp.py",
            change_summary="still provisional",
            ttl_wraps=2,
            tag_strength=0.6,
        )

        with tempfile.TemporaryDirectory(prefix="kvcore_stc_") as td:
            bundle = save_checkpoint(core, Path(td), tag="stc_v1")
            loaded = load_checkpoint(bundle)
            self.assertEqual(loaded.compute_core_sha256(), core.compute_core_sha256())
            ev_scar_l = loaded.history._find_event_by_id("ev_scar")
            ev_prov_l = loaded.history._find_event_by_id("ev_prov")
            ev_still_l = loaded.history._find_event_by_id("ev_still_prov")
            self.assertEqual(ev_scar_l.stc_state, "captured")  # type: ignore[union-attr]
            self.assertEqual(ev_scar_l.stc_surprise_kind, "obstruction_pivot_scar")  # type: ignore[union-attr]
            self.assertEqual(ev_prov_l.stc_state, "captured")  # type: ignore[union-attr]
            self.assertEqual(ev_still_l.stc_state, "provisional")  # type: ignore[union-attr]
            self.assertEqual(ev_still_l.stc_ttl_wraps, 2)  # type: ignore[union-attr]
            self.assertAlmostEqual(ev_still_l.stc_tag_strength, 0.6, places=6)  # type: ignore[union-attr]

    def test_stc_tag_existing_event_in_place_and_taint_mode_sweep(self) -> None:
        core = create_core("stc_inplace")
        core.history.append_event(
            turn_id=1,
            event_id="ev_existing",
            target="existing.py",
            change_summary="appended earlier",
        )
        tagged = core.tag_provisional_event(event_id="ev_existing", ttl_wraps=1, tag_strength=0.5)
        self.assertEqual(len(core.history.events), 1)
        self.assertEqual(tagged.stc_state, "provisional")
        self.assertEqual(tagged.stc_ttl_wraps, 1)

        # Sweep with prune_expired=False marks tainted instead of deleting
        res = core.sweep_decayed_tags(wraps_elapsed=1, prune_expired=False)
        self.assertEqual(res["pruned_count"], 0)
        self.assertEqual(res["expired_event_ids"], ["ev_existing"])
        self.assertEqual(len(core.history.events), 1)
        self.assertTrue(core.history.events[0].tainted)
        self.assertEqual(core.history.events[0].taint_reason, "stc_tag_expired")

    def test_stc_cycle_safe_dag_and_exponential_window_decay_cutoff(self) -> None:
        core = create_core("stc_cycle")
        # Construct cyclic parent_event_ids A <-> B to verify cycle-safe BFS
        core.tag_provisional_event(
            turn_id=1,
            event_id="ev_a",
            parent_event_ids=["ev_b"],
            target="a.py",
            change_summary="step A",
        )
        core.tag_provisional_event(
            turn_id=2,
            event_id="ev_b",
            parent_event_ids=["ev_a"],
            target="b.py",
            change_summary="step B",
        )
        # Event at turn 6 (dt=4 -> exp(-4/5)=0.4493 >= 0.40) vs turn 10 (dt=8 -> outside window)
        # and turn 5 with weak tag 0.40 (dt=3 -> 0.40*exp(-3/5)=0.2195 < 0.40 -> NOT captured)
        core.tag_provisional_event(
            turn_id=5,
            event_id="ev_weak_near",
            target="weak.py",
            change_summary="weak provisional tag",
            tag_strength=0.40,
        )
        core.tag_provisional_event(
            turn_id=6,
            event_id="ev_strong_near",
            target="strong.py",
            change_summary="strong provisional tag",
            tag_strength=1.0,
        )
        cap = core.capture_tagged_events_on_surprise(
            "ev_b",
            "pytest_flip",
            causal_window=5,
            tag_tau_turns=5.0,
            capture_threshold=0.40,
        )
        self.assertEqual(cap["dag_captured_ids"], ["ev_a", "ev_b"])
        self.assertIn("ev_strong_near", cap["window_captured_ids"])
        self.assertNotIn("ev_weak_near", cap["captured_event_ids"])

    def test_stc_validation_and_unknown_trigger_errors(self) -> None:
        core = create_core("stc_err")
        with self.assertRaises(TypeError):
            tag_provisional_event("not_a_core")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            core.tag_provisional_event(turn_id=1, target="x.py", change_summary="bad ttl", ttl_wraps=0)
        with self.assertRaises(ValueError):
            core.tag_provisional_event(turn_id=1, target="x.py", change_summary="bad str", tag_strength=0.0)
        with self.assertRaises(KeyError):
            core.capture_tagged_events_on_surprise("missing_id", "pytest_flip")
        with self.assertRaises(ValueError):
            core.sweep_decayed_tags(wraps_elapsed=-1)
        with self.assertRaises(ValueError):
            core.sweep_decayed_tags(decay_factor=0.0)


class TestWrap75OptInHookAnd30ResetBloat(unittest.TestCase):
    def test_75_percent_wrap_hook_opt_in_and_30_reset_bloat_reduction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kvlink_stc_kernel_") as td:
            core = create_core("wrap75_core", soul_preset="strict_systems_engineer", workspace_root=td)
            kernel = StudioKernel(workspace_root=Path(td), auto_persist=False, memory_core=core)

            kernel.hippocampal_index.register_brick("root_pin", body_text="pinned root", salience=2.5)
            for name in ("b_hot", "b_mid", "b_cold_1", "b_cold_2"):
                kernel.hippocampal_index.register_brick(name, body_text=f"brick {name}", salience=1.0)

            # Default behavior (apply_stc_shy=False) must NOT mutate salience or provisional tags
            core.tag_provisional_event(
                turn_id=1,
                event_id="ev_keep_default",
                target="a.py",
                change_summary="routine turn",
                ttl_wraps=1,
            )
            kernel.hippocampal_index.boost_salience("b_hot", delta=1.5)
            dec_default = kernel.check_context_lifecycle_reset(80_000, 100_000)
            self.assertTrue(dec_default["should_reset"])
            self.assertNotIn("homeostatic_sleep_summary", dec_default)
            self.assertNotIn("stc_sweep_summary", dec_default)
            self.assertAlmostEqual(kernel.hippocampal_index.get_brick("b_hot").salience, 2.5, places=6)  # type: ignore[union-attr]
            self.assertIsNotNone(core.history._find_event_by_id("ev_keep_default"))

            # Below 75% fill: even with apply_stc_shy=True, hook must NOT fire
            dec_below = kernel.check_context_lifecycle_reset(
                50_000,
                100_000,
                apply_stc_shy=True,
                shy_protected_ids=("root_pin",),
            )
            self.assertFalse(dec_below["should_reset"])
            self.assertNotIn("homeostatic_sleep_summary", dec_below)
            self.assertIsNotNone(core.history._find_event_by_id("ev_keep_default"))

            # Simulate 30 resets with routine turns + 3 grounded surprise bursts + 1 quiet Turn-1 DNR root
            baseline_event_count = 1  # ev_keep_default already appended
            core.tag_provisional_event(
                turn_id=2,
                event_id="ev_turn1_dnr",
                target="POLICY.md",
                change_summary="Pinned core invariant",
                do_not_revert=["max_tokens >= 65536"],
                ttl_wraps=2,
            )
            baseline_event_count += 1
            captured_chains: list[str] = ["ev_turn1_dnr"]
            turn = 3

            for wrap in range(1, 31):
                # 4 routine exploratory turns per wrap
                for j in range(4):
                    core.tag_provisional_event(
                        turn_id=turn,
                        event_id=f"ev_w{wrap}_r{j}",
                        target=f"scratch_{j}.py",
                        change_summary=f"Routine scan wrap {wrap} step {j}",
                        ttl_wraps=2,
                    )
                    baseline_event_count += 1
                    turn += 1

                # Every 10th wrap, a grounded surprise burst captures its causal parent
                if wrap in (10, 20, 30):
                    p_id = f"ev_w{wrap}_cause"
                    b_id = f"ev_w{wrap}_burst"
                    core.tag_provisional_event(
                        turn_id=turn,
                        event_id=p_id,
                        target="engine/core.py",
                        change_summary=f"Causal root edit at wrap {wrap}",
                        ttl_wraps=2,
                    )
                    turn += 1
                    core.tag_provisional_event(
                        turn_id=turn,
                        event_id=b_id,
                        parent_event_ids=[p_id],
                        target="engine/core.py",
                        change_summary=f"Crosscheck rejected regression at wrap {wrap}",
                        ttl_wraps=2,
                    )
                    turn += 1
                    baseline_event_count += 2
                    core.capture_tagged_events_on_surprise(b_id, "crosscheck_reject", causal_window=0)
                    captured_chains.extend([p_id, b_id])

                # Coactivation load each wrap
                kernel.hippocampal_index.record_coactivation(["b_hot", "b_mid"], outcome_success=True)
                kernel.hippocampal_index.boost_salience("b_hot", delta=0.15)

                # Trigger 75% wrap with opt-in STC + SHY hook
                dec = kernel.check_context_lifecycle_reset(
                    76_000,
                    100_000,
                    apply_stc_shy=True,
                    shy_target_mean_salience=1.0,
                    shy_decay_rate=0.90,
                    shy_protected_ids=("root_pin",),
                )
                self.assertTrue(dec["should_reset"])
                self.assertIn("homeostatic_sleep_summary", dec)
                self.assertIn("stc_sweep_summary", dec)
                self.assertAlmostEqual(
                    dec["homeostatic_sleep_summary"]["unprotected_mean_salience_after"],
                    1.0,
                    places=4,
                )

            # Verify >= 50% event bloat reduction over 30 resets while keeping 100% of captured chains & DNR
            final_events = len(core.history.events)
            reduction = 1.0 - (float(final_events) / float(baseline_event_count))
            self.assertGreaterEqual(reduction, 0.50)
            for eid in captured_chains:
                ev = core.history._find_event_by_id(eid)
                self.assertIsNotNone(ev, f"Expected captured event {eid} to survive 30 wraps")
                self.assertEqual(ev.stc_state, "captured")  # type: ignore[union-attr]

            # Verify protected root & bounded salience & synced reflexes
            self.assertAlmostEqual(kernel.hippocampal_index.get_brick("root_pin").salience, 2.5, places=6)  # type: ignore[union-attr]
            self.assertLess(kernel.hippocampal_index.get_brick("b_hot").salience, 2.95)  # type: ignore[union-attr]
            self.assertIn("b_hot<->b_mid", core.reflexes.hebbian_edges)
            self.assertLess(core.reflexes.hebbian_edges["b_hot<->b_mid"], 1.99)

    def test_context_lifecycle_manager_direct_opt_in_hook(self) -> None:
        mgr = ContextLifecycleManager(fill_threshold=0.75)
        idx = HippocampalIndex()
        idx.register_brick("x", salience=2.8)
        idx.register_brick("y", salience=2.2)
        core = create_core("direct_hook")
        core.tag_provisional_event(turn_id=1, event_id="ep1", target="t.py", change_summary="tmp", ttl_wraps=1)

        dec = mgr.check_context_fill(
            80_000,
            100_000,
            apply_stc_shy=True,
            hippocampal_index=idx,
            memory_core=core,
        )
        self.assertTrue(dec.should_reset)
        self.assertIsNotNone(dec.homeostatic_sleep_summary)
        self.assertIsNotNone(dec.stc_sweep_summary)
        self.assertAlmostEqual(dec.homeostatic_sleep_summary["mean_salience_after"], 1.0, places=4)  # type: ignore[index]
        self.assertEqual(dec.stc_sweep_summary["pruned_count"], 1)  # type: ignore[index]
        self.assertEqual(len(core.history.events), 0)
        # Ensure math.isfinite on all reported metrics
        self.assertTrue(math.isfinite(dec.homeostatic_sleep_summary["scale_factor"]))  # type: ignore[index]


class TestReleaseGate1Polish(unittest.TestCase):
    def test_release_gate1_pyproject_and_fixed_markdown_anchors(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproj["project"]["requires-python"], ">=3.11")
        self.assertNotIn(
            "Programming Language :: Python :: 3.10",
            pyproj["project"].get("classifiers", []),
        )

        def _gfm_slug(heading: str) -> str:
            s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", heading)
            s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
            s = re.sub(r"<[^>]+>", "", s)
            s = s.replace("`", "").replace("*", "").replace("_", "").strip().lower()
            return "".join(ch for ch in s if ch.isalnum() or ch in (" ", "-")).replace(" ", "-")

        def _extract_slugs(md_path: Path) -> set[str]:
            slugs: set[str] = set()
            for line in md_path.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
                if m:
                    slugs.add(_gfm_slug(m.group(1)))
            return slugs

        rfc_slugs = _extract_slugs(repo_root / "docs" / "RFC_SPLIT_PLANE_ENGINE.md")
        self.assertIn(
            "38-exploratory-concept-think-stream-loop-breaker--natural-thought-injection-open-design-thread",
            rfc_slugs,
        )
        primer_slugs = _extract_slugs(repo_root / "docs" / "course" / "APPENDIX_MATH_PRIMER.md")
        self.assertIn("6-exact-mcnemar-test--task-cluster-bootstrap", primer_slugs)
        m00_text = (repo_root / "docs" / "course" / "modules" / "M00_measurement_hygiene.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("../APPENDIX_MATH_PRIMER.md#6-exact-mcnemar-test--task-cluster-bootstrap", m00_text)


if __name__ == "__main__":
    unittest.main()
