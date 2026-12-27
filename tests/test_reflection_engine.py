"""Comprehensive unit & HTTP integration tests for the 16-Mode Reflection Engine,
75% Wrap & Reflect Soft-Trigger, Sensor #6 Envelope & Rehearsal Drift Monitor,
`config_registry` `"reflection"` controls, `StudioKernel` wiring, and Studio HTTP routes.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

from kvlink.studio import (
    CANONICAL_MODE_IDS,
    MODE_PACK_4_CORE,
    MODE_PACK_16_FULL,
    REFLECTION_MODES,
    REFLECTION_MODE_BY_ID,
    BrickTrace,
    ContextCheckpointMonitor,
    EnvelopeDriftMonitor,
    HippocampalIndex,
    RoutingTrace,
    SessionReflectionEngine,
    SessionSummary,
    StudioKernel,
    TestOutcome,
    build_decision_challenge_batch,
    contains_writer_thinking,
    get_reflection_mode,
    list_reflection_modes,
    plan_micro_challenge,
    strip_writer_thinking,
)
from kvlink.studio.config_registry import (
    CONFIG_FIELDS,
    CONFIG_GROUPS,
    FIELD_BY_KEY,
    RuntimeConfigStore,
)
from kvlink.studio.server import StudioHTTPServer


class TestCanonicalModesAndScrubber(unittest.TestCase):
    def test_all_16_canonical_modes_present_and_match_spec(self) -> None:
        expected_ids = (
            "inductive",
            "deductive",
            "abductive",
            "reductionist",
            "constructive",
            "analogical",
            "counterfactual",
            "dialectical",
            "adversarial",
            "evolutionary",
            "systems_thinking",
            "information_theoretic",
            "economic",
            "first_principles",
            "inversion",
            "design_fiction",
        )
        self.assertEqual(len(REFLECTION_MODES), 16)
        self.assertEqual(CANONICAL_MODE_IDS, expected_ids)
        self.assertEqual(MODE_PACK_16_FULL, expected_ids)
        self.assertEqual(MODE_PACK_4_CORE, ("abductive", "counterfactual", "adversarial", "inversion"))
        self.assertEqual(len(list_reflection_modes()), 16)

        for mid in expected_ids:
            spec = get_reflection_mode(mid)
            self.assertEqual(spec.mode_id, mid)
            self.assertTrue(spec.label)
            self.assertTrue(spec.core_deliverable)
            self.assertTrue(spec.mistake_check)
            prompt, stripped = spec.build_clean_kv_prompt(
                "Adopt Sensor #2 abstention gate for flat scores",
                evidence="Stage-4 had 2 distractor flips at margin 1.05x",
            )
            self.assertFalse(stripped)
            self.assertIn(spec.core_deliverable, prompt)
            self.assertIn(spec.mistake_check, prompt)
            self.assertIn("CLEAN-KV INDEPENDENT REVIEWER", prompt)

        # Spot-check exact verbatim rows from modes.md
        self.assertEqual(
            REFLECTION_MODE_BY_ID["abductive"].core_deliverable,
            "Two or more plausible causes and divergent predictions",
        )
        self.assertEqual(
            REFLECTION_MODE_BY_ID["inversion"].mistake_check,
            "Record a check that catches selection, leakage or a weakened test.",
        )
        self.assertEqual(
            REFLECTION_MODE_BY_ID["economic"].mistake_check,
            "Include preparation and opportunity cost. Zero wins leaves cost per win undefined.",
        )

        with self.assertRaises(ValueError):
            get_reflection_mode("nonexistent_mode")

    def test_strip_writer_thinking_eliminates_all_think_leakage(self) -> None:
        raw_paired = "<think>SECRET_PRIVATE_CHAIN_OF_THOUGHT</think>\nShip the confidence gate."
        cleaned, stripped = strip_writer_thinking(raw_paired)
        self.assertTrue(stripped)
        self.assertEqual(cleaned, "Ship the confidence gate.")
        self.assertNotIn("SECRET_PRIVATE_CHAIN_OF_THOUGHT", cleaned)
        self.assertFalse(contains_writer_thinking(cleaned))

        # Raw Qwen4 double-</think> rehearsal prefix (no opening <think> tag in completion)
        raw_rehearsal = "FIRST_THOUGHT</think>\nSECOND_REHEARSAL_THOUGHT</think>\nFinal visible verdict."
        cleaned2, stripped2 = strip_writer_thinking(raw_rehearsal)
        self.assertTrue(stripped2)
        self.assertEqual(cleaned2, "Final visible verdict.")
        self.assertNotIn("FIRST_THOUGHT", cleaned2)
        self.assertNotIn("SECOND_REHEARSAL_THOUGHT", cleaned2)
        self.assertFalse(contains_writer_thinking(cleaned2))

        # Unclosed <think> tail (ceiling cutoff)
        raw_cutoff = "Visible preamble.\n<think>UNCLOSED_TRUNCATED_COT"
        cleaned3, stripped3 = strip_writer_thinking(raw_cutoff)
        self.assertTrue(stripped3)
        self.assertEqual(cleaned3, "Visible preamble.")
        self.assertNotIn("UNCLOSED_TRUNCATED_COT", cleaned3)


class TestTrigger1MicroChallenge(unittest.TestCase):
    def test_normal_turn_has_zero_bloat(self) -> None:
        plan = plan_micro_challenge(retry_count=0, retry_threshold=2, subject="Routine edit")
        self.assertFalse(plan.triggered)
        self.assertIsNone(plan.trigger_reason)
        self.assertEqual(plan.modes, ())
        self.assertEqual(plan.prompts, ())

        plan_below = plan_micro_challenge(retry_count=1, retry_threshold=2, subject="Single retry")
        self.assertFalse(plan_below.triggered)
        self.assertEqual(plan_below.prompts, ())

    def test_retry_thrash_emits_abductive_and_reductionist(self) -> None:
        plan = plan_micro_challenge(
            retry_count=2,
            retry_threshold=2,
            subject="<think>HIDDEN_WRITER_COT</think>Fix failing CoW splice test",
            failure_summary="AssertionError in test_splice_offset",
            touched_files=["kvlink/studio/adapters.py"],
        )
        self.assertTrue(plan.triggered)
        self.assertEqual(plan.trigger_reason, "retry_thrash")
        self.assertEqual(plan.modes, ("abductive", "reductionist"))
        self.assertEqual(len(plan.prompts), 2)
        self.assertTrue(plan.clean_kv)
        self.assertTrue(plan.writer_think_stripped)
        for p in plan.prompts:
            self.assertNotIn("HIDDEN_WRITER_COT", p.prompt)
            self.assertFalse(contains_writer_thinking(p.prompt))

    def test_surprising_pass_risky_edit_and_confidence_flip_emit_adversarial_and_inversion(self) -> None:
        for flag_kwargs, expected_reason in (
            ({"surprising_pass": True}, "surprising_pass"),
            ({"risky_edit": True}, "risky_edit"),
            ({"confidence_flip": True}, "confidence_flip"),
        ):
            plan = plan_micro_challenge(
                retry_count=0,
                subject="Unexpected green build after removing lock",
                **flag_kwargs,
            )
            self.assertTrue(plan.triggered)
            self.assertEqual(plan.trigger_reason, expected_reason)
            self.assertEqual(plan.modes, ("adversarial", "inversion"))
            self.assertEqual(len(plan.prompts), 2)
            self.assertTrue(all(p.clean_kv for p in plan.prompts))


class TestTrigger3DecisionChallengeBatch(unittest.TestCase):
    def test_4_core_pack_and_zero_think_leakage(self) -> None:
        batch = build_decision_challenge_batch(
            "<think>SECRET_DECISION_COT</think>Promote Hebbian edge weight to 0.35",
            evidence="Draft rehearsal</think>Win rate +6% across 12 tasks",
            context_summary="<think>LEAKED_CTX</think>KVDeck Stage-4 router",
            mode_pack="4-core",
        )
        self.assertEqual(batch.mode_pack, "4-core")
        self.assertEqual(batch.total_modes, 4)
        self.assertEqual(batch.wave_count, 1)
        self.assertEqual(batch.waves[0].mode_ids, ("abductive", "counterfactual", "adversarial", "inversion"))
        self.assertTrue(batch.clean_kv)
        self.assertTrue(batch.writer_think_stripped)
        self.assertNotIn("SECRET_DECISION_COT", batch.decision_preview)

        for p in batch.prompts:
            self.assertNotIn("SECRET_DECISION_COT", p.prompt)
            self.assertNotIn("Draft rehearsal", p.prompt)
            self.assertNotIn("LEAKED_CTX", p.prompt)
            self.assertFalse(contains_writer_thinking(p.prompt))
            self.assertIn("Promote Hebbian edge weight to 0.35", p.prompt)

        reqs = batch.to_dispatch_requests()
        self.assertEqual(len(reqs), 4)
        self.assertTrue(all(r["clean_kv"] is True for r in reqs))

    def test_16_full_pack_splits_into_two_c8_waves(self) -> None:
        batch = build_decision_challenge_batch(
            "Ship 16-mode SWR consolidation",
            evidence="All unit checks green",
            mode_pack="16-full",
            wave_size=8,
        )
        self.assertEqual(batch.mode_pack, "16-full")
        self.assertEqual(batch.total_modes, 16)
        self.assertEqual(batch.wave_count, 2)
        self.assertEqual(batch.waves[0].slot_count, 8)
        self.assertEqual(batch.waves[1].slot_count, 8)
        self.assertEqual(
            batch.waves[0].mode_ids + batch.waves[1].mode_ids,
            CANONICAL_MODE_IDS,
        )
        # Verify slot indices reset cleanly per C8 wave
        self.assertEqual([p.slot_index for p in batch.waves[0].prompts], list(range(8)))
        self.assertEqual([p.slot_index for p in batch.waves[1].prompts], list(range(8)))
        self.assertTrue(all(p.wave_index == 0 for p in batch.waves[0].prompts))
        self.assertTrue(all(p.wave_index == 1 for p in batch.waves[1].prompts))

        with self.assertRaises(ValueError):
            build_decision_challenge_batch("Bad pack", mode_pack="99-bogus")


class TestTrigger2SessionReflectionEngine(unittest.TestCase):
    def test_swr_updates_hebbian_weights_methylation_deduped_lessons_and_config_advice(self) -> None:
        idx = HippocampalIndex()
        idx.register_brick("b_anchor", file_paths=["kvlink/studio/kernel.py"], symbols=["StudioKernel"])
        idx.register_brick("b_helper", file_paths=["kvlink/studio/reflection_engine.py"], symbols=["SessionReflectionEngine"])
        idx.register_brick("b_distractor", file_paths=["kvlink/legacy_stub.py"], symbols=["legacy_stub"])
        idx.register_brick("b_untouched", file_paths=["kvlink/untouched.py"], symbols=["untouched_fn"])
        idx.link_claim("claim_kernel_1", ["b_anchor"], file_paths=["kvlink/studio/kernel.py"])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            store = RuntimeConfigStore(td_path / "config.json")
            store.update({"loop_breaker_mode": "monitor"})  # else there is nothing to suggest
            lessons_file = td_path / ".kvbrain" / "lessons.md"
            engine = SessionReflectionEngine(
                hippocampal_index=idx,
                config_store=store,
                lessons_path=lessons_file,
            )

            summary = SessionSummary(
                session_id="sess_swr_01",
                goal="Validate SWR consolidation & router feedback",
                modified_files=("kvlink/studio/kernel.py",),
                diffs=("kvlink/studio/kernel.py: +45/-2 wired reflection engine",),
                test_outcomes=(
                    TestOutcome(name="test_router", passed=True, duration_s=0.4),
                    TestOutcome(name="test_edge_case", passed=False, duration_s=1.2, error_summary="margin too loose"),
                ),
                mounted_brick_traces=(
                    BrickTrace(brick_id="b_anchor", outcome_success=True, co_mounted_with=("b_helper",)),
                    BrickTrace(brick_id="b_distractor", outcome_success=False, caused_flip=True, co_mounted_with=("b_anchor",)),
                ),
                routing_decisions=(
                    RoutingTrace(
                        query="StudioKernel mount",
                        action="mount_cluster",
                        brick_ids=("b_anchor", "b_distractor"),
                        outcome_success=False,
                        distractor_flip=True,
                        margin_ratio=1.12,
                    ),
                ),
                holds=("Wait for clean C8 wave confirmation",),
                cutoffs=1,
                slow_commands=({"command": "pytest -k full_integration", "duration_s": 115.0},),
                lessons=(
                    "Always keep clean-KV reviewers isolated from writer thinking.",
                    "Always keep clean-KV reviewers isolated from writer thinking!",  # in-batch duplicate
                ),
                rehearsal_incidents=2,
            )

            res = engine.run_session_reflection(summary, persist_lessons=True)

            # 1. Hebbian updates: useful pair strengthened, distractor demoted
            self.assertGreater(idx.get_coactivation_weight("b_anchor", "b_helper"), 0.0)
            self.assertLess(idx.get_coactivation_weight("b_anchor", "b_distractor"), 0.0)
            self.assertGreater(idx.get_brick("b_helper").salience, 1.0)  # type: ignore[union-attr]
            self.assertLess(idx.get_brick("b_distractor").salience, 1.0)  # type: ignore[union-attr]
            self.assertGreaterEqual(idx.get_brick("b_distractor").distractor_hits, 1)  # type: ignore[union-attr]

            # 2. DNA Methylation: ONLY b_anchor touching kernel.py is methylated; b_untouched stays clean!
            self.assertTrue(idx.get_brick("b_anchor").methylated)  # type: ignore[union-attr]
            self.assertFalse(idx.get_brick("b_untouched").methylated)  # type: ignore[union-attr]
            self.assertTrue(idx.get_claim("claim_kernel_1").stale)  # type: ignore[union-attr]

            # 3. Deduped Markdown lessons persisted to `.kvbrain/lessons.md`
            self.assertTrue(lessons_file.is_file())
            self.assertEqual(res.lessons_persisted_path, str(lessons_file))
            self.assertEqual(len(res.lessons_skipped_duplicates), 1)
            self.assertIn("Session `sess_swr_01`", res.lessons_markdown_delta)
            md_content = lessons_file.read_text(encoding="utf-8")
            self.assertIn("# KVBrain Lessons Learned", md_content)
            self.assertEqual(
                md_content.lower().count("always keep clean-kv reviewers isolated from writer thinking"),
                1,
            )

            # Re-running reflection with same summary skips ALL duplicate lessons cleanly!
            res2 = engine.run_session_reflection(summary, persist_lessons=True, apply_index_updates=False)
            self.assertEqual(res2.lessons_added, ())
            self.assertEqual(res2.lessons_markdown_delta, "")
            self.assertGreaterEqual(len(res2.lessons_skipped_duplicates), len(res.lessons_added))

            # 4. RuntimeConfigStore tuning suggestions are actionable & schema-valid
            sug_by_key = {s.key: s for s in res.config_suggestions}
            self.assertIn("router_confidence_min_margin", sug_by_key)
            self.assertGreater(
                sug_by_key["router_confidence_min_margin"].suggested_value,
                sug_by_key["router_confidence_min_margin"].current_value,
            )
            self.assertIn("default_max_tokens", sug_by_key)
            self.assertIn("bash_timeout_s", sug_by_key)
            self.assertIn("loop_breaker_mode", sug_by_key)
            # Applying all suggested keys to RuntimeConfigStore must succeed without error
            patch = {s.key: s.suggested_value for s in res.config_suggestions}
            applied = store.update(patch)
            self.assertEqual(set(applied["updated"]), set(patch.keys()))

            # 5. Clean-KV 16-mode SWR batch across 2 C8 waves
            self.assertEqual(res.swr_review_batch.total_modes, 16)
            self.assertEqual(res.swr_review_batch.wave_count, 2)
            self.assertTrue(res.swr_review_batch.clean_kv)


class TestContextCheckpointAndDriftMonitors(unittest.TestCase):
    def test_75_percent_wrap_reflect_transitions_and_rehydrate_plan(self) -> None:
        mon = ContextCheckpointMonitor(wrap_reflect_threshold_pct=0.75, urgent_threshold_pct=0.88)

        # Below 75%: ok
        s_ok = mon.evaluate(active_tokens=70_000, n_ctx=100_000, mounted_brick_ids=["b1", "b2"])
        self.assertEqual(s_ok.status, "ok")
        self.assertFalse(s_ok.should_wrap_reflect)
        self.assertIsNone(s_ok.checkpoint_plan)
        self.assertAlmostEqual(s_ok.remaining_pct, 0.30, places=4)

        # At 75%: recommend_wrap_reflect with structured 4-step rehydrate protocol
        s_rec = mon.evaluate(active_tokens=75_000, n_ctx=100_000, mounted_brick_ids=["b1", "b2"], thread_id="thr_dev")
        self.assertEqual(s_rec.status, "recommend_wrap_reflect")
        self.assertTrue(s_rec.should_wrap_reflect)
        self.assertIsNotNone(s_rec.checkpoint_plan)
        assert s_rec.checkpoint_plan is not None
        self.assertEqual(s_rec.checkpoint_plan.urgency, "recommended")
        self.assertEqual(s_rec.checkpoint_plan.preserved_brick_ids, ("b1", "b2"))
        self.assertEqual(
            [st.action_id for st in s_rec.checkpoint_plan.steps],
            [
                "dump_l3_concept_map",
                "append_lessons_learned",
                "run_reflection_challenge",
                "clear_conversation_keep_bricks",
            ],
        )

        # At 90%: urgent_wrap_reflect
        s_urg = mon.evaluate(active_tokens=90_000, n_ctx=100_000, mounted_brick_ids=["b1"], mode_pack="16-full")
        self.assertEqual(s_urg.status, "urgent_wrap_reflect")
        self.assertTrue(s_urg.should_wrap_reflect)
        assert s_urg.checkpoint_plan is not None
        self.assertEqual(s_urg.checkpoint_plan.urgency, "urgent")
        self.assertEqual(s_urg.checkpoint_plan.mode_pack, "16-full")
        self.assertEqual(mon.last_status(), s_urg)

    def test_sensor6_envelope_and_rehearsal_drift_alerts(self) -> None:
        mon = EnvelopeDriftMonitor(
            window_size=32,
            rehearsal_rate_threshold=0.10,
            parse_failure_rate_threshold=0.15,
            think_visible_ratio_threshold=20.0,
        )

        # Healthy runs emit zero alerts
        for i in range(5):
            mon.record_response(
                f"<think>Checking invariant {i}.</think>\n<patch>diff --git a/x.py b/x.py\n</patch>",
                run_id=f"ok_{i}",
                expect_patch_envelope=True,
                think_tokens=200,
                visible_tokens=100,
            )
        healthy = mon.snapshot()
        self.assertEqual(healthy["alert_count"], 0)
        self.assertEqual(healthy["rehearsal_count"], 0)
        self.assertEqual(healthy["parse_failure_count"], 0)
        self.assertEqual(healthy["cutoff_count"], 0)

        # Inject double-</think> rehearsal, bare-path parse failure, extreme think ratio, and ceiling cutoff
        mon.record_response(
            "Rehearsal 1</think>Rehearsal 2</think>\nkvlink/studio/kernel.py: edit line 10",
            run_id="bad_rehearsal_and_bare_path",
            expect_patch_envelope=True,
            think_tokens=50000,
            visible_tokens=50,
        )
        mon.record_response(
            "<think>Never closes before hitting output ceiling...",
            run_id="bad_cutoff",
            think_tokens=65536,
            visible_tokens=0,
        )

        snap = mon.snapshot()
        alert_codes = {a["code"] for a in snap["alerts"]}
        self.assertIn("rehearsal_drift", alert_codes)
        self.assertIn("envelope_parse_drift", alert_codes)
        self.assertIn("think_ratio_drift", alert_codes)
        self.assertIn("ceiling_cutoff_drift", alert_codes)
        self.assertEqual(snap["rehearsal_count"], 1)
        self.assertEqual(snap["parse_failure_count"], 1)
        self.assertEqual(snap["bare_path_fallback_count"], 1)
        self.assertEqual(snap["cutoff_count"], 1)


class TestConfigRegistryKernelAndStudioHTTP(unittest.TestCase):
    def test_reflection_config_group_and_kernel_live_sync(self) -> None:
        group_ids = {g["id"] for g in CONFIG_GROUPS}
        self.assertIn("reflection", group_ids)

        expected_keys = (
            "wrap_reflect_threshold_pct",
            "micro_challenge_retry_threshold",
            "idle_swr_reflection_enabled",
            "reflection_default_mode_pack",
            "drift_alert_rehearsal_rate",
        )
        for key in expected_keys:
            self.assertIn(key, FIELD_BY_KEY)
            self.assertEqual(FIELD_BY_KEY[key].group, "reflection")
            self.assertEqual(FIELD_BY_KEY[key].validate(FIELD_BY_KEY[key].default), FIELD_BY_KEY[key].default)

        # Ensure every CONFIG_FIELD still references a valid group
        for f in CONFIG_FIELDS:
            self.assertIn(f.group, group_ids)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            kernel = StudioKernel(td_path / "ws", state_dir=td_path / "state", auto_persist=False)

            # Defaults synced at boot
            self.assertEqual(kernel.reflection_engine.config.micro_challenge_retry_threshold, 2)
            self.assertAlmostEqual(kernel.checkpoint_monitor.evaluate(7500, 10000).wrap_reflect_threshold_pct, 0.75)

            # Live config update propagates to reflection_engine, checkpoint_monitor, and drift_monitor
            upd = kernel.update_studio_config({
                "wrap_reflect_threshold_pct": 0.80,
                "micro_challenge_retry_threshold": 3,
                "reflection_default_mode_pack": "16-full",
                "drift_alert_rehearsal_rate": 0.25,
                "idle_swr_reflection_enabled": False,
            })
            self.assertTrue(upd["ok"])
            self.assertEqual(kernel.reflection_engine.config.micro_challenge_retry_threshold, 3)
            self.assertEqual(kernel.reflection_engine.config.default_mode_pack, "16-full")
            self.assertFalse(kernel.reflection_engine.config.idle_swr_reflection_enabled)
            # At 0.76 utilization, should now be "ok" because threshold was raised to 0.80
            chk = kernel.evaluate_context_checkpoint(active_tokens=7600, n_ctx=10000)
            self.assertEqual(chk["status"], "ok")
            # At 0.81 utilization, recommends wrap-reflect with 16-full default pack
            chk2 = kernel.evaluate_context_checkpoint(active_tokens=8100, n_ctx=10000)
            self.assertEqual(chk2["status"], "recommend_wrap_reflect")
            self.assertEqual(chk2["checkpoint_plan"]["mode_pack"], "16-full")
            # Drift monitor threshold live-synced
            drift = kernel.get_envelope_drift_summary()
            self.assertAlmostEqual(drift["thresholds"]["rehearsal_rate"], 0.25)

    def test_studio_http_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ws = td_path / "ws"
            ws.mkdir(parents=True, exist_ok=True)
            kernel = StudioKernel(ws, state_dir=td_path / "state", auto_persist=False)

            # Seed hippocampal index with bricks so /api/studio/router/preview works
            for i in range(6):
                kernel.hippocampal_index.register_brick(
                    f"bg_{i}",
                    file_paths=[f"pkg/bg_{i}.py"],
                    symbols=[f"bg_helper_{i}"],
                )
            kernel.hippocampal_index.register_brick(
                "b_target",
                file_paths=["kvlink/studio/reflection_engine.py"],
                symbols=["SessionReflectionEngine", "build_decision_challenge_batch"],
            )

            srv = StudioHTTPServer(("127.0.0.1", 0), kernel)
            port = srv.server_address[1]
            token = kernel.guardrails.human_token
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            def _req(
                method: str,
                path: str,
                body: dict | None = None,
                *,
                as_human: bool = True,
                actor: str | None = None,
            ) -> tuple[int, dict]:
                url = f"http://127.0.0.1:{port}{path}"
                headers = {"Host": f"127.0.0.1:{port}"}
                if as_human:
                    headers["X-Studio-Human-Token"] = token
                    headers["Origin"] = f"http://127.0.0.1:{port}"
                data = None
                if body is not None:
                    payload = dict(body)
                    if actor is not None:
                        payload["actor"] = actor
                    data = json.dumps(payload).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            try:
                # 1. Config GET & PUT with reflection fields
                code, cfg = _req("GET", "/api/studio/config")
                self.assertEqual(code, 200)
                self.assertIn("reflection", {g["id"] for g in cfg["groups"]})
                code, upd = _req("PUT", "/api/studio/config", {"values": {"wrap_reflect_threshold_pct": 0.78}})
                self.assertEqual(code, 200)
                self.assertAlmostEqual(upd["values"]["wrap_reflect_threshold_pct"], 0.78)

                # 2. Hippocampal route preview & stats
                q_enc = urllib.parse.quote("build_decision_challenge_batch")
                code, route = _req("GET", f"/api/studio/router/preview?q={q_enc}")
                self.assertEqual(code, 200)
                self.assertEqual(route["action"], "mount_k1")
                self.assertEqual(route["brick_ids"], ["b_target"])

                code, rstats = _req("GET", "/api/studio/router/stats")
                self.assertEqual(code, 200)
                self.assertEqual(rstats["total_bricks"], 7)

                # 3. Brick health lint summary
                code, lint = _req("GET", "/api/studio/kv/health_lint?limit=10")
                self.assertEqual(code, 200)
                self.assertTrue(lint["ok"])
                self.assertIn("summary", lint)

                # 4. Reflection modes
                code, modes = _req("GET", "/api/studio/reflection/modes")
                self.assertEqual(code, 200)
                self.assertEqual(modes["count"], 16)

                # 5. Wrap & Reflect checkpoint status (reflects live 0.78 threshold!)
                code, chk_ok = _req("GET", "/api/studio/reflection/checkpoint?active_tokens=76000&n_ctx=100000")
                self.assertEqual(code, 200)
                self.assertEqual(chk_ok["status"], "ok")

                code, chk_rec = _req("GET", "/api/studio/reflection/checkpoint?active_tokens=80000&n_ctx=100000")
                self.assertEqual(code, 200)
                self.assertEqual(chk_rec["status"], "recommend_wrap_reflect")
                self.assertEqual(len(chk_rec["checkpoint_plan"]["steps"]), 4)

                # 6. Trigger 1 micro-challenge via POST
                code, mc_noop = _req("POST", "/api/studio/reflection/micro_challenge", {"retry_count": 0})
                self.assertEqual(code, 200)
                self.assertFalse(mc_noop["triggered"])

                code, mc_fire = _req("POST", "/api/studio/reflection/micro_challenge", {
                    "retry_count": 3,
                    "subject": "Failing kv splice",
                })
                self.assertEqual(code, 200)
                self.assertTrue(mc_fire["triggered"])
                self.assertEqual(mc_fire["modes"], ["abductive", "reductionist"])

                # 7. Trigger 3 decision challenge batch (16-full across 2 C8 waves, zero <think> leakage)
                code, chg = _req("POST", "/api/studio/reflection/challenge", {
                    "decision": "<think>PRIVATE_COT</think>Enable SWR reflection on idle GPU",
                    "mode_pack": "16-full",
                })
                self.assertEqual(code, 200)
                self.assertEqual(chg["total_modes"], 16)
                self.assertEqual(chg["wave_count"], 2)
                self.assertTrue(chg["writer_think_stripped"])
                self.assertTrue(all("PRIVATE_COT" not in p["prompt"] for p in chg["prompts"]))

                # 8. Trigger 2 SWR session reflection (agent narrowed view blocked with 403; human succeeds)
                code, denied = _req(
                    "POST",
                    "/api/studio/reflection/session",
                    {"session_id": "s_denied"},
                    as_human=True,
                    actor="agent",
                )
                self.assertEqual(code, 403)
                self.assertEqual(denied["code"], "HUMAN_PRINCIPAL_REQUIRED")

                code, swr = _req("POST", "/api/studio/reflection/session", {
                    "summary": {
                        "session_id": "s_http_01",
                        "modified_files": ["kvlink/studio/reflection_engine.py"],
                        "lessons": ["Keep C8 wave size aligned to 8 slots."],
                    },
                    "persist_lessons": False,
                    "apply_index_updates": True,
                })
                self.assertEqual(code, 200)
                self.assertTrue(swr["ok"])
                self.assertEqual(swr["summary_stats"]["methylated_files_count"], 1)
                self.assertTrue(kernel.hippocampal_index.get_brick("b_target").methylated)  # type: ignore[union-attr]

                # 9. Sensor #6 drift sample POST + GET
                code, samp = _req("POST", "/api/studio/reflection/drift/sample", {
                    "raw_text": "Part 1</think>Part 2</think>\nVisible output",
                    "run_id": "http_run_1",
                    "think_tokens": 500,
                    "visible_tokens": 50,
                })
                self.assertEqual(code, 200)
                self.assertTrue(samp["sample"]["has_rehearsal"])

                code, drift = _req("GET", "/api/studio/reflection/drift")
                self.assertEqual(code, 200)
                self.assertEqual(drift["rehearsal_count"], 1)
                self.assertIn("rehearsal_drift", {a["code"] for a in drift["alerts"]})
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
