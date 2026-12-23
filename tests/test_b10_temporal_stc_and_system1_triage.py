"""Tests for B10 Temporal-Anchor-Protected STC-SHY-30R & Track A `decide_batch()` System-1 Triage.

Covers:
  1. Verbatim temporal-anchor extraction & immutable pinning (`SWC-Temporal`, arXiv:2608.11775):
     ISO dates/timestamps, git SHAs (7-40 hex), file paths/line ranges, version/port/threshold
     constants, zero overlap fragmentation, `.kvcore/` roundtrip parity, and 100% survival
     across 35 simulated 75% sleep-downscaling cycles.
  2. Deduplicate-Never-Summarize guard (`arXiv:2605.08538` Cluster-Merge Decay protection):
     exact canonical deduplication on capture & sleep consolidation with DAG parent remapping
     while preserving 100% of distinct temporal events verbatim.
  3. REALM-style post-retrieval reconsolidation (`reconsolidate_on_recall`):
     strict grounded-surprise firewall, refusal of tainted events & methylated bricks, and
     bounded diminishing-returns salience refresh across 35 SHY wraps (no saturation).
  4. PI Depth 2-50 Proactive-Interference Stress Suite (`SleepGate`, arXiv:2603.14517):
     proving 100.0% current-truth recall and 0.0% stale bleed across PI Depth in
     {2, 5, 10, 15, 25, 50} via hard cascading tombstones + bounded salience Gini.
  5. Track A `System1DecisionHead` / `HippocampalIndex.decide()` / `decide_batch()`:
     exact cosine equivalence, binary yes/no VoE dead-zone invariance, closed-set 2-26 choice,
     ordered ranking, MRL truncation (`128 / 256 / 512 / 768`) before L2 re-normalization,
     FP16 prototype banks, < 2 ms batched CPU latency for 64 queries x 26 options, and
     zero eager `torch` import verification.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from kvlink.studio import (
    CausalEvent,
    DEFAULT_SHY_DECAY_RATE,
    DEFAULT_SHY_TARGET_MEAN_SALIENCE,
    HippocampalIndex,
    System1Decision,
    System1DecisionHead,
    VALID_MATRYOSHKA_DIMS,
    VALID_SURPRISE_KINDS,
    capture_tagged_events_on_surprise,
    compute_salience_gini,
    consolidate_sleep_dedup,
    create_core,
    extract_temporal_anchors,
    load_checkpoint,
    reconsolidate_on_recall,
    save_checkpoint,
    sweep_decayed_tags,
    tag_provisional_event,
)
import kvlink.studio.hippocampal_index as hidx_mod


class TestB10TemporalAnchorPinning(unittest.TestCase):
    def test_a_file_full_of_numbers_takes_no_minute(self) -> None:
        """Every number was compared with every one before it: 87 s for this text."""
        start = time.monotonic()
        self.assertEqual(extract_temporal_anchors("x = 1\ny = 22\n" * 30_000), extract_temporal_anchors("x = 1\ny = 22\n"))
        self.assertLess(time.monotonic() - start, 10.0)

    def test_extract_temporal_anchors_all_categories_and_no_overlap_noise(self) -> None:
        text = (
            "On 2026-12-17T14:50:34Z (also 2026-12-15), commit 90976ee and "
            "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678 updated "
            "kvlink/studio/memory_core.py#L462-L580 and auth/session.py:42-60 "
            "plus /mnt/vault guard (v1.2.3, semver 3.13.17, on :8188, port=8189, "
            "localhost:8753, max_tokens=262144, >= 65536, margin=0.047, 96.95%, 1e-6, 256k). "
            "Ignore English word decaded and fraction 22/32 and yes/no."
        )
        anchors = extract_temporal_anchors(text)
        expected = [
            "2026-12-17T14:50:34Z",
            "2026-12-15",
            "90976ee",
            "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            "kvlink/studio/memory_core.py#L462-L580",
            "auth/session.py:42-60",
            "/mnt/vault",
            "v1.2.3",
            "3.13.17",
            ":8188",
            "port=8189",
            "localhost:8753",
            "max_tokens=262144",
            ">= 65536",
            "margin=0.047",
            "96.95%",
            "1e-6",
            "256k",
        ]
        for tok in expected:
            self.assertIn(tok, anchors, f"Missing expected verbatim anchor {tok!r} in {anchors}")

        # Must NOT emit overlap fragments from ISO timestamps or non-path/non-SHA noise
        for bad in (":50", ":34", "decaded", "22/32", "yes/no"):
            self.assertNotIn(bad, anchors, f"Unexpected spurious anchor {bad!r} in {anchors}")

    def test_causal_event_immutable_pinned_anchors_and_kvcore_roundtrip(self) -> None:
        core = create_core("b10_anchor_core", soul_preset="strict_systems_engineer")
        ev = tag_provisional_event(
            core,
            turn_id=1,
            event_id="ev_pin_1",
            brick_id="brick_mc",
            event_target="kvlink/studio/memory_core.py",
            change_summary="Pinned commit 90976ee on 2026-12-17T14:50:34Z with max_tokens=262144 on :8188",
            why="Enforce >= 65536 hard floor in kvlink/studio/memory_core.py#L50-L118",
            ttl_wraps=3,
        )
        self.assertIsInstance(ev.pinned_anchors, tuple)
        for tok in (
            "kvlink/studio/memory_core.py",
            "90976ee",
            "2026-12-17T14:50:34Z",
            "max_tokens=262144",
            ":8188",
            ">= 65536",
            "kvlink/studio/memory_core.py#L50-L118",
        ):
            self.assertIn(tok, ev.pinned_anchors)

        # Immutable tuple cannot be mutated via append/clear
        self.assertFalse(hasattr(ev.pinned_anchors, "append"))

        cap = capture_tagged_events_on_surprise(core, "ev_pin_1", "verified_edit", causal_window=0)
        self.assertEqual(cap["temporal_anchor_survival_rate"], 1.0)
        # Promoted lessons & rendered ledger keep anchors verbatim
        self.assertIn("2026-12-17T14:50:34Z", core.history.lessons_md)
        self.assertIn("90976ee", core.history.lessons_md)
        self.assertIn("kvlink/studio/memory_core.py#L50-L118", core.history.lessons_md)
        ledger = core.history.render_ledger()
        self.assertIn("Pinned Anchors:", ledger)
        self.assertIn("90976ee", ledger)

        # Save/load roundtrip preserves exact pinned_anchors & SHA-256 parity
        with tempfile.TemporaryDirectory(prefix="kvcore_b10_") as td:
            bundle = save_checkpoint(core, Path(td), tag="b10_v1")
            loaded = load_checkpoint(bundle)
            self.assertEqual(loaded.compute_core_sha256(), core.compute_core_sha256())
            ev_loaded = loaded.history._find_event_by_id("ev_pin_1")
            self.assertIsNotNone(ev_loaded)
            self.assertEqual(ev_loaded.pinned_anchors, ev.pinned_anchors)  # type: ignore[union-attr]


class TestB10DeduplicateNeverSummarize(unittest.TestCase):
    def test_exact_dedup_on_capture_and_sleep_preserves_distinct_temporal_events(self) -> None:
        core = create_core("b10_dedup_core")

        # Two exact canonical duplicate events at turns 1 & 4 (same summary, target, anchors)
        ev1 = core.tag_provisional_event(
            turn_id=1,
            event_id="ev_dup_1",
            brick_id="brick_cfg",
            target="config/service.toml",
            change_summary="Set port :8188 timeout=30.0 on 2026-12-15 commit 3f65c00",
            ttl_wraps=3,
        )
        core.capture_tagged_events_on_surprise("ev_dup_1", "verified_edit", causal_window=0)

        ev_dup = core.tag_provisional_event(
            turn_id=4,
            event_id="ev_dup_2",
            brick_id="brick_cfg",
            target="config/service.toml",
            change_summary="Set port :8188 timeout=30.0 on 2026-12-15 commit 3f65c00",
            ttl_wraps=3,
        )
        # Child event referencing the duplicate's ID — DAG pointer must be remapped cleanly!
        core.tag_provisional_event(
            turn_id=5,
            event_id="ev_child_after_dup",
            parent_event_ids=["ev_dup_2"],
            brick_id="brick_cfg",
            target="config/service.toml",
            change_summary="Verified reload at 2026-12-15T09:00:00Z after commit 3f65c00",
            ttl_wraps=3,
        )
        cap = core.capture_tagged_events_on_surprise("ev_child_after_dup", "pytest_flip", causal_window=0)
        self.assertEqual(cap["deduplicated_count"], 1)
        self.assertEqual(cap["deduplicated_event_ids"], ["ev_dup_2"])
        self.assertEqual(cap["temporal_anchor_survival_rate"], 1.0)

        # Kept representative has incremented evidence_count & intact verbatim text/anchors
        rep = core.history._find_event_by_id("ev_dup_1")
        self.assertIsNotNone(rep)
        self.assertEqual(rep.change_summary, ev1.change_summary)  # type: ignore[union-attr]
        self.assertEqual(rep.pinned_anchors, ev1.pinned_anchors)  # type: ignore[union-attr]
        self.assertEqual(rep.metadata["evidence_count"], 2)  # type: ignore[union-attr]
        self.assertEqual(rep.metadata["last_seen_turn_id"], 4)  # type: ignore[union-attr]
        self.assertIsNone(core.history._find_event_by_id("ev_dup_2"))
        child = core.history._find_event_by_id("ev_child_after_dup")
        self.assertEqual(child.parent_event_ids, ["ev_dup_1"])  # type: ignore[union-attr]

        # Distinct temporal events (differing ONLY in date/SHA/port) MUST NEVER be merged!
        ev_d2 = core.tag_provisional_event(
            turn_id=8,
            event_id="ev_distinct_date",
            brick_id="brick_cfg",
            target="config/service.toml",
            change_summary="Set port :8188 timeout=30.0 on 2026-12-17 commit 90976ee",
            ttl_wraps=3,
        )
        ev_d3 = core.tag_provisional_event(
            turn_id=9,
            event_id="ev_distinct_port",
            brick_id="brick_cfg",
            target="config/service.toml",
            change_summary="Set port :8189 timeout=30.0 on 2026-12-17 commit 90976ee",
            ttl_wraps=3,
        )
        core.capture_tagged_events_on_surprise("ev_distinct_date", "verified_edit", causal_window=0)
        core.capture_tagged_events_on_surprise("ev_distinct_port", "verified_edit", causal_window=0)

        cons = consolidate_sleep_dedup(core)
        self.assertEqual(cons["mode"], "deduplicate_never_summarize")
        self.assertEqual(cons["deduplicated_count"], 0)
        self.assertEqual(cons["temporal_anchor_survival_rate"], 1.0)
        # All 4 distinct events remain intact verbatim
        for eid, expected_summary in (
            ("ev_dup_1", ev1.change_summary),
            ("ev_child_after_dup", "Verified reload at 2026-12-15T09:00:00Z after commit 3f65c00"),
            ("ev_distinct_date", ev_d2.change_summary),
            ("ev_distinct_port", ev_d3.change_summary),
        ):
            found = core.history._find_event_by_id(eid)
            self.assertIsNotNone(found)
            self.assertEqual(found.change_summary, expected_summary)  # type: ignore[union-attr]


class TestB10RealmPostRetrievalReconsolidation(unittest.TestCase):
    def test_reconsolidate_grounded_firewall_stale_refusal_and_35_wrap_survival(self) -> None:
        idx = HippocampalIndex()
        core = create_core("b10_realm_core")

        idx.register_brick(
            "truth_brick",
            file_paths=["kvlink/studio/memory_core.py"],
            body_text="2026-12-17 commit 90976ee max_tokens=262144 >= 65536",
            salience=1.0,
        )
        idx.register_brick("stale_brick", file_paths=["legacy/old.py"], body_text="deprecated :8000", salience=1.0)
        for i in range(8):
            idx.register_brick(f"bg_{i}", body_text=f"background module {i}", salience=1.0)

        # 1. Grounded-surprise firewall rejects ungrounded signals on BOTH index and core
        for bad_kind in ("llm_self_rating", "vibes", "high_confidence", ""):
            with self.assertRaises(ValueError):
                idx.reconsolidate_on_recall("truth_brick", surprise_kind=bad_kind)

        ev_live = core.tag_provisional_event(
            turn_id=1,
            event_id="ev_truth",
            brick_id="truth_brick",
            target="kvlink/studio/memory_core.py",
            change_summary="Grounded invariant 2026-12-17 commit 90976ee >= 65536",
            ttl_wraps=2,
        )
        for bad_kind in ("llm_self_rating", "vibes", ""):
            with self.assertRaises(ValueError):
                reconsolidate_on_recall(core, "ev_truth", surprise_kind=bad_kind, hippocampal_index=idx)

        # 2. Refuses methylated brick & tainted/tombstoned event
        idx.mark_stale("legacy/old.py", reason="superseded")
        stale_res = idx.reconsolidate_on_recall("stale_brick", surprise_kind="pytest_flip")
        self.assertFalse(stale_res["reconsolidated"])
        self.assertEqual(stale_res["reason"], "brick_methylated_stale")

        core.tag_provisional_event(
            turn_id=2,
            event_id="ev_tombstoned",
            target="legacy/old.py",
            change_summary="Old value :8000",
            ttl_wraps=2,
        )
        core.history.invalidate_event_cascade(event_ids=["ev_tombstoned"], reason="superseded")
        taint_res = reconsolidate_on_recall(core, "ev_tombstoned", surprise_kind="verified_edit")
        self.assertFalse(taint_res["reconsolidated"])
        self.assertEqual(taint_res["reason"], "event_tainted_tombstoned")

        # 3. Across 35 SHY downscaling wraps, periodic verified recalls keep truth_brick
        #    above background WITHOUT saturating at max_salience=3.0, and keep provisional
        #    ev_truth alive with 100% pinned_anchors intact!
        expected_anchors = ev_live.pinned_anchors
        brick_anchors = idx.get_brick("truth_brick").pinned_anchors  # type: ignore[union-attr]
        self.assertGreater(len(expected_anchors), 0)
        self.assertGreater(len(brick_anchors), 0)

        for wrap in range(1, 36):
            # Periodic verified recall every 2 wraps
            if wrap % 2 == 0:
                r = reconsolidate_on_recall(
                    core,
                    "ev_truth",
                    surprise_kind="pytest_flip",
                    ttl_refresh=3,
                    hippocampal_index=idx,
                    salience_boost=0.25,
                )
                self.assertTrue(r["reconsolidated"])
                self.assertTrue(r["brick_reconsolidation"]["reconsolidated"])
                # Strictly bounded below max_salience=3.0 (never saturates!)
                self.assertLess(idx.get_brick("truth_brick").salience, 2.75)  # type: ignore[union-attr]

            # Background noise activity on bg_0 so SHY has real competition
            idx.boost_salience("bg_0", delta=0.05)
            shy = idx.apply_homeostatic_sleep_downscaling(
                target_mean_salience=DEFAULT_SHY_TARGET_MEAN_SALIENCE,
                decay_rate=DEFAULT_SHY_DECAY_RATE,
            )
            self.assertAlmostEqual(shy["mean_salience_after"], 1.0, places=4)
            self.assertLess(shy["salience_gini_after"], 0.45)

            sw = sweep_decayed_tags(core, wraps_elapsed=1)
            self.assertEqual(sw["temporal_anchor_survival_rate"], 1.0)

        truth_rec = idx.get_brick("truth_brick")
        bg_avg = sum(idx.get_brick(f"bg_{i}").salience for i in range(1, 8)) / 7.0  # type: ignore[union-attr]
        self.assertIsNotNone(truth_rec)
        self.assertGreater(truth_rec.salience, bg_avg * 1.15)  # type: ignore[union-attr]
        self.assertLess(truth_rec.salience, 2.75)  # type: ignore[union-attr]
        self.assertEqual(truth_rec.pinned_anchors, brick_anchors)  # type: ignore[union-attr]
        surviving_ev = core.history._find_event_by_id("ev_truth")
        self.assertIsNotNone(surviving_ev)
        self.assertEqual(surviving_ev.pinned_anchors, expected_anchors)  # type: ignore[union-attr]


class TestB10ProactiveInterferenceDepth2To50(unittest.TestCase):
    def test_pi_depth_2_to_50_hard_tombstones_zero_stale_bleed_and_35_wrap_anchor_survival(self) -> None:
        """Clears SleepGate's PI Depth-15 cliff across PI Depth in {2, 5, 10, 15, 25, 50}."""
        for depth in (2, 5, 10, 15, 25, 50):
            with self.subTest(pi_depth=depth):
                core = create_core(f"pi_depth_{depth}", soul_preset="strict_systems_engineer")
                idx = HippocampalIndex()

                # Seed 8 background bricks for realistic SHY homeostasis & Gini tracking
                for i in range(8):
                    idx.register_brick(
                        f"bg_brick_{i}",
                        file_paths=[f"bg/mod_{i}.py"],
                        body_text=f"background utility module {i} v1.0.{i}",
                        salience=1.0,
                    )

                entity_key = "service/auth_gateway.py"
                latest_expected_summary = ""
                latest_expected_anchors: tuple[str, ...] = ()
                all_prior_ids: list[str] = []
                all_derived_ids: list[str] = []

                for step in range(1, depth + 1):
                    sha_hex = f"{step:04x}a5c"
                    iso_ts = f"2026-12-17T{step // 60:02d}:{step % 60:02d}:00Z"
                    port = 8100 + step
                    threshold = f"{0.10 + 0.005 * step:.3f}"
                    summary = (
                        f"Update #{step} on {iso_ts} commit {sha_hex}: "
                        f"auth_port=:{port} threshold={threshold} in {entity_key}:{10 + step}"
                    )
                    brick_id = f"auth_rev_{step}"
                    eid = f"ev_fact_{step}"

                    # Supersede entity_key with hard cascading tombstones (and methylate prior brick!)
                    sup = core.supersede_event(
                        target=entity_key,
                        change_summary=summary,
                        turn_id=step * 2 - 1,
                        brick_id=brick_id,
                        event_id=eid,
                        surprise_kind="verified_edit",
                        tombstone_reason=f"superseded_by_step_{step}",
                        hippocampal_index=idx,
                        stale_file_path=entity_key if step > 1 else None,
                    )
                    idx.register_brick(
                        brick_id,
                        file_paths=[entity_key],
                        symbols=[f"auth_rev_{step}", "auth_gateway_token"],
                        body_text=summary,
                        salience=1.25,
                    )

                    if step < depth:
                        all_prior_ids.append(eid)
                        # Attach a transitive derived event depending on this step (must also cascade-tombstone!)
                        derived_eid = f"ev_derived_{step}"
                        core.tag_provisional_event(
                            turn_id=step * 2,
                            event_id=derived_eid,
                            parent_event_ids=[eid],
                            target=f"derived/cache_step_{step}.py",
                            change_summary=f"Derived plan assuming auth_port=:{port} from {sha_hex}",
                            ttl_wraps=5,
                        )
                        core.capture_tagged_events_on_surprise(derived_eid, "pytest_flip", causal_window=0)
                        all_derived_ids.append(derived_eid)
                    else:
                        latest_expected_summary = summary
                        latest_expected_anchors = sup["event"].pinned_anchors

                # (a) Prove 100.0% current-truth recall and 0.0% stale bleed at this PI Depth!
                active_entity_events = core.active_events(target=entity_key)
                self.assertEqual(len(active_entity_events), 1)
                current_ev = active_entity_events[0]
                self.assertEqual(current_ev.event_id, f"ev_fact_{depth}")
                self.assertEqual(current_ev.change_summary, latest_expected_summary)
                self.assertFalse(current_ev.tainted)

                # Zero stale bleed across ALL prior facts AND ALL transitive derived dependents!
                active_all_ids = {ev.event_id for ev in core.active_events()}
                stale_bleed_prior = [pid for pid in all_prior_ids if pid in active_all_ids]
                stale_bleed_derived = [did for did in all_derived_ids if did in active_all_ids]
                self.assertEqual(stale_bleed_prior, [])
                self.assertEqual(stale_bleed_derived, [])
                self.assertEqual(active_all_ids, {f"ev_fact_{depth}"})

                # HippocampalIndex also has ZERO stale bricks active for entity_key
                for step in range(1, depth):
                    old_rec = idx.get_brick(f"auth_rev_{step}")
                    self.assertIsNotNone(old_rec)
                    self.assertTrue(old_rec.methylated)  # type: ignore[union-attr]
                latest_rec = idx.get_brick(f"auth_rev_{depth}")
                self.assertIsNotNone(latest_rec)
                self.assertFalse(latest_rec.methylated)  # type: ignore[union-attr]

                # (b) Run 35 simulated 75% sleep-downscaling cycles -> 100.0% verbatim anchor survival + bounded Gini!
                latest_brick_anchors = latest_rec.pinned_anchors  # type: ignore[union-attr]
                self.assertGreaterEqual(len(latest_expected_anchors), 4)
                self.assertGreaterEqual(len(latest_brick_anchors), 4)

                max_gini_seen = 0.0
                for wrap in range(1, 36):
                    # Inject routine transient noise every wrap
                    core.tag_provisional_event(
                        turn_id=depth * 2 + wrap,
                        event_id=f"ev_noise_{depth}_{wrap}",
                        target=f"tmp/scan_{wrap}.py",
                        change_summary=f"Transient scan wrap {wrap}",
                        ttl_wraps=2,
                    )
                    if wrap % 3 == 0:
                        reconsolidate_on_recall(
                            core,
                            f"ev_fact_{depth}",
                            surprise_kind="pytest_flip",
                            hippocampal_index=idx,
                            salience_boost=0.18,
                        )
                    shy = idx.apply_homeostatic_sleep_downscaling(
                        target_mean_salience=DEFAULT_SHY_TARGET_MEAN_SALIENCE,
                        decay_rate=DEFAULT_SHY_DECAY_RATE,
                    )
                    sw = sweep_decayed_tags(core, wraps_elapsed=1)
                    self.assertEqual(sw["temporal_anchor_survival_rate"], 1.0)
                    max_gini_seen = max(max_gini_seen, float(shy["salience_gini_after"]))
                    self.assertAlmostEqual(shy["mean_salience_after"], 1.0, places=4)
                    self.assertLess(shy["max_salience_after"], 2.95)

                # Verify 100.0% verbatim anchor survival & strictly bounded salience Gini (no saturation!)
                surviving_current = core.history._find_event_by_id(f"ev_fact_{depth}")
                self.assertIsNotNone(surviving_current)
                self.assertEqual(surviving_current.pinned_anchors, latest_expected_anchors)  # type: ignore[union-attr]
                self.assertEqual(idx.get_brick(f"auth_rev_{depth}").pinned_anchors, latest_brick_anchors)  # type: ignore[union-attr]
                self.assertLess(max_gini_seen, 0.45)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestTrackASystem1DecisionHeadAndDecideBatch(unittest.TestCase):
    def test_exact_cosine_equivalence_and_stdlib_fallback_parity(self) -> None:
        rng = np.random.default_rng(20261217)
        q_mat = rng.normal(size=(8, 64)).astype(np.float32) * 3.7
        p_mat = rng.normal(size=(6, 64)).astype(np.float32) * 0.4
        labels = [f"opt_{i}" for i in range(6)]

        # Exact manual reference cosine matrix
        q_ref = q_mat / np.linalg.norm(q_mat, axis=1, keepdims=True)
        p_ref = p_mat / np.linalg.norm(p_mat, axis=1, keepdims=True)
        cos_ref = q_ref @ p_ref.T

        head = System1DecisionHead(margin_floor=0.05)
        np_decs = head.decide_batch(q_mat, p_mat, labels=labels, mode="choice")
        self.assertEqual(len(np_decs), 8)
        for i, dec in enumerate(np_decs):
            self.assertIsInstance(dec, System1Decision)
            for j, lbl in enumerate(labels):
                self.assertAlmostEqual(dec.scores[lbl], float(cos_ref[i, j]), places=5)
            # Ranking is strictly non-increasing
            ordered = dec.ordered_scores
            self.assertEqual(ordered, sorted(ordered, reverse=True))
            self.assertAlmostEqual(dec.margin, ordered[0] - ordered[1], places=5)
            self.assertEqual(dec.abstained, dec.margin < 0.05)
            self.assertEqual(dec.decision, "abstain" if dec.abstained else dec.ordered_labels[0])

        # Pure-Python stdlib fallback produces exact same cosines & decisions
        with mock.patch.object(hidx_mod, "_get_numpy", return_value=None):
            py_decs = head.decide_batch(q_mat.tolist(), p_mat.tolist(), labels=labels, mode="choice")
        self.assertEqual(len(py_decs), len(np_decs))
        for d_np, d_py in zip(np_decs, py_decs):
            self.assertEqual(d_np.decision, d_py.decision)
            self.assertEqual(d_np.abstained, d_py.abstained)
            self.assertEqual(d_np.ordered_labels, d_py.ordered_labels)
            self.assertAlmostEqual(d_np.margin, d_py.margin, places=5)

    def test_binary_routing_and_voe_abstention_dead_zone_invariance(self) -> None:
        head = System1DecisionHead(margin_floor=0.047)
        e0 = np.zeros(128, dtype=np.float32)
        e1 = np.zeros(128, dtype=np.float32)
        e0[0] = 1.0
        e1[1] = 1.0

        # Clear yes, clear no, and dead-zone near-tie (|s_pos - s_neg| < 0.047)
        q_yes = 0.90 * e0 + 0.10 * e1
        q_no = 0.10 * e0 + 0.90 * e1
        q_tie = 0.51 * e0 + 0.49 * e1  # normalized diff ~ 0.028 < 0.047 -> abstain!

        d_yes = head.decide_binary(q_yes, e0, e1)
        d_no = head.decide_binary(q_no, e0, e1)
        d_tie = head.decide_binary(q_tie, e0, e1)

        self.assertEqual(d_yes.decision, "yes")
        self.assertFalse(d_yes.abstained)
        self.assertGreater(d_yes.signed_margin, 0.047)
        self.assertGreaterEqual(d_yes.confidence, 0.51)

        self.assertEqual(d_no.decision, "no")
        self.assertFalse(d_no.abstained)
        self.assertLess(d_no.signed_margin, -0.047)

        self.assertEqual(d_tie.decision, "abstain")
        self.assertTrue(d_tie.abstained)
        self.assertEqual(d_tie.abstain_reason, "margin_below_dead_zone")
        self.assertLess(d_tie.margin, 0.047)
        self.assertLessEqual(d_tie.confidence, 0.49)

        # Positive scale invariance across 5 orders of magnitude
        for scale in (0.01, 0.5, 7.25, 1000.0):
            dt_scaled = head.decide_binary(q_tie * scale, e0 * (scale * 2.0), e1 * (scale * 0.3))
            self.assertEqual(dt_scaled.decision, "abstain")
            self.assertTrue(dt_scaled.abstained)
            self.assertAlmostEqual(dt_scaled.margin, d_tie.margin, places=5)

            dy_scaled = head.decide_binary(q_yes * scale, e0 * scale, e1 * scale)
            self.assertEqual(dy_scaled.decision, "yes")
            self.assertAlmostEqual(dy_scaled.signed_margin, d_yes.signed_margin, places=5)

    def test_closed_set_2_to_26_choice_validation_and_rank_mode(self) -> None:
        rng = np.random.default_rng(42)
        head = System1DecisionHead(margin_floor=0.05)

        # Choice mode accepts 2..26 options and rejects 1 or 27
        for k in (2, 10, 26):
            protos = np.eye(26, 256, dtype=np.float32)[:k]
            lbls = [chr(ord("A") + i) for i in range(k)]
            dec = head.decide(protos[k - 1], protos, labels=lbls, mode="choice")
            self.assertEqual(dec.decision, lbls[-1])
            self.assertFalse(dec.abstained)
            self.assertAlmostEqual(dec.top_score, 1.0, places=5)

        with self.assertRaises(ValueError):
            head.decide(rng.normal(size=256), rng.normal(size=(1, 256)), labels=["A"], mode="choice")
        with self.assertRaises(ValueError):
            head.decide(
                rng.normal(size=256),
                rng.normal(size=(27, 256)),
                labels=[f"opt_{i}" for i in range(27)],
                mode="choice",
            )

        # Rank mode allows 1 or >26 candidates and returns full descending ordered ranking
        p32 = rng.normal(size=(32, 256)).astype(np.float32)
        l32 = [f"brick_{i}" for i in range(32)]
        r_dec = head.decide(p32[17], p32, labels=l32, mode="rank")
        self.assertEqual(len(r_dec.ranking), 32)
        self.assertEqual(r_dec.ordered_labels[0], "brick_17")
        self.assertAlmostEqual(r_dec.ordered_scores[0], 1.0, places=5)

    def test_matryoshka_dim_truncation_correctness_before_l2_renorm(self) -> None:
        self.assertEqual(VALID_MATRYOSHKA_DIMS, (128, 256, 512, 768))
        head = System1DecisionHead(margin_floor=0.05)

        # Construct 768d vectors where [:128] favors opt_A, while [128:768] strongly favors opt_B
        q = np.zeros(768, dtype=np.float32)
        p_a = np.zeros(768, dtype=np.float32)
        p_b = np.zeros(768, dtype=np.float32)

        q[:128] = 1.0
        q[128:] = 2.0

        p_a[:128] = 1.0
        p_a[128:] = -2.0  # matches prefix [:128] perfectly, anti-aligned on tail [128:]

        p_b[:128] = -0.5
        p_b[128:] = 2.0  # anti-aligned on prefix [:128], strongly aligned on tail [128:]

        protos = {"opt_A": p_a, "opt_B": p_b}

        for mrl_dim in (128, 256, 512, 768):
            dec = head.decide(q, protos, mode="choice", matryoshka_dim=mrl_dim)
            self.assertEqual(dec.effective_dim, mrl_dim)
            # Verify exact truncated-then-L2-normalized cosine match
            qt = q[:mrl_dim] / np.linalg.norm(q[:mrl_dim])
            pat = p_a[:mrl_dim] / np.linalg.norm(p_a[:mrl_dim])
            pbt = p_b[:mrl_dim] / np.linalg.norm(p_b[:mrl_dim])
            self.assertAlmostEqual(dec.scores["opt_A"], float(np.dot(qt, pat)), places=5)
            self.assertAlmostEqual(dec.scores["opt_B"], float(np.dot(qt, pbt)), places=5)

        # At 128d prefix truncation -> opt_A wins (+1.0 vs -1.0); at 768d -> opt_B wins!
        d128 = head.decide(q, protos, mode="choice", matryoshka_dim=128)
        d768 = head.decide(q, protos, mode="choice", matryoshka_dim=768)
        self.assertEqual(d128.decision, "opt_A")
        self.assertAlmostEqual(d128.scores["opt_A"], 1.0, places=5)
        self.assertEqual(d768.decision, "opt_B")

        # Invalid MRL dim or dim > raw_dim rejected cleanly
        with self.assertRaises(ValueError):
            head.decide(q, protos, mode="choice", matryoshka_dim=64)
        with self.assertRaises(ValueError):
            head.decide(q[:256], {"a": p_a[:256], "b": p_b[:256]}, mode="choice", matryoshka_dim=512)

    def test_hippocampal_index_decide_batch_active_bricks_and_64x26_under_2ms(self) -> None:
        idx = HippocampalIndex()
        rng = np.random.default_rng(777)

        # 1. Direct HippocampalIndex.decide() over indexed bricks excludes methylated bricks
        v_a = np.zeros(256, dtype=np.float32)
        v_b = np.zeros(256, dtype=np.float32)
        v_stale = np.zeros(256, dtype=np.float32)
        v_a[0] = 1.0
        v_b[1] = 1.0
        v_stale[0] = 1.0  # identical to v_a, but will be methylated!

        idx.register_brick("brick_stale", file_paths=["old.py"], sigreg_embedding=v_stale)
        idx.register_brick("brick_active_a", file_paths=["a.py"], sigreg_embedding=v_a)
        idx.register_brick("brick_active_b", file_paths=["b.py"], sigreg_embedding=v_b)
        idx.mark_stale("old.py", reason="superseded")

        d_idx = idx.decide(v_a, mode="choice")
        self.assertEqual(d_idx.decision, "brick_active_a")
        self.assertNotIn("brick_stale", d_idx.scores)

        # 2. Compact 256d FP16 prototype bank + < 2 ms batched CPU latency for 64 queries x 26 options
        protos_26 = rng.normal(size=(26, 256)).astype(np.float32)
        labels_26 = [f"route_{chr(ord('A') + i)}" for i in range(26)]
        bank_meta = idx.register_decision_prototypes(
            "mrl_256_triage",
            protos_26,
            labels=labels_26,
            matryoshka_dim=256,
            fp16=True,
        )
        self.assertEqual(bank_meta["dim"], 256)
        self.assertTrue(bank_meta["fp16"])
        self.assertEqual(bank_meta["bytes"], 26 * 256 * 2)

        queries_64 = rng.normal(size=(64, 256)).astype(np.float32)
        # Warmup
        warm = idx.decide_batch(queries_64, bank_name="mrl_256_triage", mode="choice", matryoshka_dim=256)
        self.assertEqual(len(warm), 64)

        timings_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            res = idx.decide_batch(queries_64, bank_name="mrl_256_triage", mode="choice", matryoshka_dim=256)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(len(res), 64)
            timings_ms.append(dt_ms)

        timings_ms.sort()
        median_ms = timings_ms[len(timings_ms) // 2]
        p95_ms = timings_ms[int(len(timings_ms) * 0.95) - 1]
        self.assertLess(median_ms, 2.0, f"Expected median < 2.0 ms for 64x26 CPU batch, got {median_ms:.3f} ms")
        self.assertLess(p95_ms, 2.0, f"Expected p95 < 2.0 ms for 64x26 CPU batch, got {p95_ms:.3f} ms")


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestZeroEagerTorchImportB10(unittest.TestCase):
    def test_zero_eager_torch_imports_in_hippocampal_and_memory_core(self) -> None:
        code = (
            "import sys\n"
            "import numpy as np\n"
            "from kvlink.studio import hippocampal_index, memory_core\n"
            "assert 'torch' not in sys.modules, 'torch eagerly imported on module load!'\n"
            "idx = hippocampal_index.HippocampalIndex()\n"
            "q = np.ones((4, 256), dtype=np.float32)\n"
            "p = np.eye(4, 256, dtype=np.float32)\n"
            "decs = idx.decide_batch(q, p, labels=['a', 'b', 'c', 'd'], mode='choice', matryoshka_dim=256)\n"
            "assert len(decs) == 4\n"
            "core = memory_core.create_core('zero_torch_b10')\n"
            "core.supersede_event(target='x.py', change_summary='2026-12-17 commit 90976ee :8188', surprise_kind='verified_edit')\n"
            "core.sweep_decayed_tags(wraps_elapsed=1)\n"
            "assert 'torch' not in sys.modules, 'torch imported during B10/System1 runtime!'\n"
            "print('OK_ZERO_TORCH')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_ZERO_TORCH", proc.stdout)


if __name__ == "__main__":
    unittest.main()
