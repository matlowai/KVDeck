"""CPU-only verification suite for Adaptive-K Guard, Phase 5.5v2 Upgrades, Cognitive Friction & M08/M10 Backfill.

Zero GPU, zero torch, pure CPU (OMP_NUM_THREADS=8). Covers:
  1. Adaptive-K Cross-Document GDN Entanglement Guard (`recommend_hive_scout_width` + `AutoRouterV2`):
     - High inter-brick coherence -> K=8 + `jepa_gdn_ortho_sym_norm` (`k8_superscout_hive`).
     - Low inter-brick coherence (disjoint Multi-Doc QA, fixing `nchive_15_mdqa`) -> K=4 + `decay_blend` (`k4_doc_aligned_hive`).
     - 3D `[N, C, D]` chunk inputs, insufficient-bricks fallback, and pure-stdlib parity.
  2. Collinearity-Gated Cholesky-DPP (`select_bricks_dpp_gated` + `HippocampalIndex(selection_mode='dpp_gated')`):
     - Well-conditioned top-K (`greedy_lam_min >= 0.12`) -> exact greedy top-K untouched (`triggered_dpp=False`).
     - Collinear top-K (`greedy_lam_min < 0.12`) -> fires Cholesky-DPP (`beta=1.0`, `triggered_dpp=True`),
       strictly improving Gram conditioning (`final_lam_min > greedy_lam_min`) while rescuing orthogonal evidence.
     - Validates pure-stdlib Jacobi eigensolver parity and invalid-argument fail-closed behavior.
  3. Static Cross-Brick Dependency Scanner (`scan_cross_brick_dependencies` + `incremental_patch_l3_section`):
     - Pure-stdlib Python `ast` import/alias/call/attribute resolution across sibling bricks.
     - Compact `<cross_brick_impact>` summary strictly bounded to `<= 350` tokens (`max_summary_tokens`).
     - Automatic wiring into `incremental_patch_l3_section(..., other_bricks=...)` preserving 256k max_tokens.
  4. Cognitive Friction Telemetry (`CognitiveFrictionReport`, `compute_cognitive_friction`, `LCARSWatchdog`):
     - Tracks `mean_gen_tokens`, `tokens_per_correct_or_passed_step`, `friction_ratio_vs_baseline`, and
       `recommended_action` (`"ok"` | `"trigger_dpp_gated"` | `"step_down_k"`).
     - Wired cleanly into `LCARSWatchdog.evaluate()` and `.cognitive_friction_report()`, preserving
       zero invented GPU temperature cutoffs/throttles/alerts.
  5. Course `M08` & `M10` live verified backfill assertions.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from kvlink.os_core import (
    ALERT_GREEN,
    CognitiveFrictionReport,
    LCARSWatchdog,
    compute_cognitive_friction,
)
from kvlink.studio import (
    AutoRouterV2,
    CrossBrickDependencyReport,
    HippocampalIndex,
    HiveScoutWidthRecommendation,
    SUPER_SCOUT_TOKEN_THRESHOLD,
    incremental_patch_l3_section,
    recommend_hive_scout_width,
    scan_cross_brick_dependencies,
    select_bricks_dpp_gated,
)
from kvlink.studio import hippocampal_index as hi_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
M08_DOC = REPO_ROOT / "docs" / "course" / "modules" / "M08_frontier_math_capstones.md"
M10_DOC = REPO_ROOT / "docs" / "course" / "modules" / "M10_kvos_coherency_and_timemachine.md"


def _make_coherent_embeddings(n: int = 8, d: int = 128, seed: int = 7) -> np.ndarray:
    """Create brick embeddings sharing a strong coherent codebase/table backbone (mean cos ~0.75)."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(1, d))
    shared /= np.linalg.norm(shared)
    noise = rng.normal(size=(n, d))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    vecs = 0.85 * shared + 0.52 * noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def _make_disjoint_mdqa_embeddings(n: int = 8, d: int = 128) -> np.ndarray:
    """Create mutually orthogonal disjoint Multi-Doc QA brick embeddings (mean cos ~0.0)."""
    vecs = np.zeros((n, d), dtype=np.float64)
    for i in range(n):
        vecs[i, i] = 1.0
    return vecs


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestAdaptiveKEntanglementGuard(unittest.TestCase):
    def test_high_coherence_recommends_k8_sym_norm(self) -> None:
        emb = _make_coherent_embeddings(n=8, d=128)
        rec = recommend_hive_scout_width(emb, default_k=8, low_coherence_threshold=0.22)
        self.assertIsInstance(rec, HiveScoutWidthRecommendation)
        self.assertEqual(rec.recommended_k, 8)
        self.assertEqual(rec.k, 8)
        self.assertEqual(rec.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertFalse(rec.stepped_down)
        self.assertFalse(rec.doc_aligned)
        self.assertGreaterEqual(rec.mean_coherence, 0.22)
        self.assertEqual(rec.n_bricks, 8)
        self.assertEqual(rec.dim, 128)

    def test_low_coherence_mdqa_steps_down_to_k4_decay_blend(self) -> None:
        emb = _make_disjoint_mdqa_embeddings(n=8, d=128)
        rec = recommend_hive_scout_width(emb, default_k=8, low_coherence_threshold=0.22)
        self.assertEqual(rec.recommended_k, 4)
        self.assertEqual(rec.k, 4)
        self.assertEqual(rec.compose_mode, "decay_blend")
        self.assertTrue(rec.stepped_down)
        self.assertTrue(rec.doc_aligned)
        self.assertLess(rec.mean_coherence, 0.05)
        self.assertEqual(rec.reason, "cross_document_gdn_entanglement_guard")

    def test_3d_chunks_and_pure_stdlib_fallback_parity(self) -> None:
        emb_2d = _make_coherent_embeddings(n=6, d=32, seed=11)
        emb_3d = np.stack([emb_2d, emb_2d], axis=1)  # [6, 2, 32]
        rec_np = recommend_hive_scout_width(emb_3d)
        with mock.patch.object(hi_mod, "_get_numpy", return_value=None):
            rec_py = recommend_hive_scout_width(emb_3d.tolist())
        self.assertEqual(rec_np.recommended_k, rec_py.recommended_k)
        self.assertEqual(rec_np.compose_mode, rec_py.compose_mode)
        self.assertAlmostEqual(rec_np.mean_coherence, rec_py.mean_coherence, places=5)

    def test_insufficient_bricks_defaults_safely(self) -> None:
        rec = recommend_hive_scout_width([[1.0, 0.0, 0.0]], default_k=8)
        self.assertEqual(rec.recommended_k, 8)
        self.assertEqual(rec.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertFalse(rec.stepped_down)

    def test_auto_router_v2_wires_adaptive_k_entanglement_guard(self) -> None:
        router = AutoRouterV2()
        huge_tokens = SUPER_SCOUT_TOKEN_THRESHOLD + 100_000

        # Without embeddings: exact legacy K=8 Super-Scout behavior preserved
        plan_plain = router.classify_document_blind("x" * 1000, est_tokens=huge_tokens)
        self.assertEqual(plan_plain.strategy, "k8_superscout_hive")
        self.assertEqual(plan_plain.k_bricks, 8)
        self.assertEqual(plan_plain.compose_mode, "jepa_gdn_ortho_sym_norm")

        # High coherence embeddings -> stays K=8 sym_norm
        res_coh = router.route_document_and_query(
            "coherent codebase",
            est_tokens=huge_tokens,
            sigreg_vecs=_make_coherent_embeddings(n=8, d=128),
        )
        self.assertEqual(res_coh.final_branch, "k8_superscout_hive")
        self.assertEqual(res_coh.ingest_plan.k_bricks, 8)
        self.assertEqual(res_coh.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(res_coh.channel_used, "superscout_k8")

        # Low coherence disjoint MDQA embeddings -> steps down to K=4 decay_blend (doc-aligned)
        res_mdqa = router.route_document_and_query(
            "disjoint multi doc qa",
            est_tokens=huge_tokens,
            sigreg_vecs=_make_disjoint_mdqa_embeddings(n=8, d=128),
        )
        self.assertEqual(res_mdqa.final_branch, "k4_doc_aligned_hive")
        self.assertEqual(res_mdqa.ingest_plan.k_bricks, 4)
        self.assertEqual(res_mdqa.compose_mode, "decay_blend")
        self.assertEqual(res_mdqa.channel_used, "doc_aligned_k4")
        self.assertIsNotNone(res_mdqa.ingest_plan.hive_scout_recommendation)
        assert res_mdqa.ingest_plan.hive_scout_recommendation is not None
        self.assertTrue(res_mdqa.ingest_plan.hive_scout_recommendation["doc_aligned"])


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestCollinearityGatedDPP(unittest.TestCase):
    def test_well_conditioned_keeps_exact_greedy_untouched(self) -> None:
        # 6 mutually orthogonal bricks -> greedy Gram is I_4 -> lam_min == 1.0 >= 0.12
        d = 16
        vecs = np.zeros((6, d), dtype=np.float64)
        for i in range(6):
            vecs[i, i] = 1.0
        query = np.zeros(d, dtype=np.float64)
        weights = [0.1, 0.9, 0.3, 0.8, 0.7, 0.6]
        for i, w in enumerate(weights):
            query[i] = w

        sel, triggered, greedy_lam, final_lam = select_bricks_dpp_gated(
            vecs, query, K=4, lam_min_threshold=0.12, beta=1.0
        )
        self.assertFalse(triggered)
        self.assertEqual(sel, [1, 3, 4, 5])  # exact greedy top-4 order
        self.assertAlmostEqual(greedy_lam, 1.0, places=5)
        self.assertAlmostEqual(final_lam, 1.0, places=5)

    def test_collinear_top_k_triggers_dpp_and_improves_conditioning(self) -> None:
        # Bricks 0,1,2,3 are nearly identical copies of Topic A; bricks 4,5,6 are orthogonal Topics B,C,D.
        d = 16
        vecs = np.zeros((7, d), dtype=np.float64)
        for i, eps in enumerate([0.0, 0.02, 0.03, 0.04]):
            vecs[i, 0] = 1.0
            vecs[i, i + 1] = eps
        vecs[4, 8] = 1.0
        vecs[5, 9] = 1.0
        vecs[6, 10] = 1.0
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        # Query prefers Topic A slightly over Topics B, C, D so greedy picks {0,1,2,3}
        query = np.zeros(d, dtype=np.float64)
        query[0] = 0.85
        query[8] = 0.75
        query[9] = 0.72
        query[10] = 0.70

        sel, triggered, greedy_lam, final_lam = select_bricks_dpp_gated(
            vecs, query, K=4, lam_min_threshold=0.12, beta=1.0
        )
        self.assertTrue(triggered)
        self.assertEqual(len(sel), 4)
        self.assertLess(greedy_lam, 0.12)
        self.assertGreater(final_lam, greedy_lam)
        self.assertGreater(final_lam, 0.50)
        # Must include orthogonal bricks 4, 5, 6 and only one representative of Topic A
        self.assertEqual(len(set(sel) & {4, 5, 6}), 3)

    def test_pure_stdlib_jacobi_parity_and_validation(self) -> None:
        d = 8
        vecs = np.zeros((5, d), dtype=np.float64)
        vecs[0, 0] = 1.0
        vecs[1, 0] = 0.995
        vecs[1, 1] = 0.1
        vecs[2, 0] = 0.99
        vecs[2, 2] = 0.14
        vecs[3, 4] = 1.0
        vecs[4, 5] = 1.0
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        q = np.array([0.9, 0.0, 0.0, 0.0, 0.65, 0.60, 0.0, 0.0])

        sel_np, trig_np, gl_np, fl_np = select_bricks_dpp_gated(vecs, q, 3)
        with mock.patch.object(hi_mod, "_get_numpy", return_value=None):
            sel_py, trig_py, gl_py, fl_py = select_bricks_dpp_gated(vecs.tolist(), q.tolist(), 3)

        self.assertEqual(trig_np, trig_py)
        self.assertEqual(sel_np, sel_py)
        self.assertAlmostEqual(gl_np, gl_py, places=4)
        self.assertAlmostEqual(fl_np, fl_py, places=4)

        with self.assertRaises(ValueError):
            select_bricks_dpp_gated(vecs, q, 3, beta=0.0)

    def test_hippocampal_index_route_dual_channel_supports_dpp_gated(self) -> None:
        idx = HippocampalIndex()
        d = 16
        # Register 3 nearly-identical Topic A bricks + 2 orthogonal Topic B/C bricks
        v_a0 = np.zeros(d); v_a0[0] = 1.0
        v_a1 = np.zeros(d); v_a1[0] = 0.999; v_a1[1] = 0.04
        v_a2 = np.zeros(d); v_a2[0] = 0.998; v_a2[2] = 0.06
        v_b = np.zeros(d); v_b[6] = 1.0
        v_c = np.zeros(d); v_c[7] = 1.0
        for bid, vec in [("a0", v_a0), ("a1", v_a1), ("a2", v_a2), ("b0", v_b), ("c0", v_c)]:
            idx.register_brick(bid, body_text=f"narrative prose {bid}", sigreg_embedding=vec)

        q_emb = np.zeros(d)
        q_emb[0] = 0.95
        q_emb[6] = 0.70
        q_emb[7] = 0.65
        dec = idx.route_dual_channel(
            "tell me about the full narrative",
            query_embedding=q_emb,
            max_k=3,
            sigreg_margin_threshold=0.0,
            selection_mode="dpp_gated",
        )
        self.assertTrue(dec.mount)
        self.assertEqual(dec.channel_used, "sigreg")
        self.assertEqual(len(dec.brick_ids), 3)
        self.assertIn("b0", dec.brick_ids)
        self.assertIn("c0", dec.brick_ids)


class TestStaticCrossBrickDependencyScanner(unittest.TestCase):
    def test_ast_scanner_finds_imports_aliases_calls_and_caps_tokens(self) -> None:
        old_pricing = (
            "TAX_RATE = 0.07\n"
            "def compute_total(cents: int) -> int:\n"
            "    return int(cents * (1.0 + TAX_RATE))\n"
            "def unchanged_helper() -> int:\n"
            "    return 1\n"
        )
        new_pricing = (
            "TAX_RATE = 0.095\n"
            "def compute_total(cents: int, *, include_fee: bool = False) -> int:\n"
            "    base = int(cents * (1.0 + TAX_RATE))\n"
            "    return base + (50 if include_fee else 0)\n"
            "def unchanged_helper() -> int:\n"
            "    return 1\n"
        )
        other_bricks = {
            "pkg/checkout.py": (
                "from pkg.pricing import compute_total as calc_total, TAX_RATE\n"
                "def bill(items):\n"
                "    return calc_total(sum(items)) + int(TAX_RATE * 10)\n"
            ),
            "pkg/invoice.py": (
                "import pkg.pricing as pr\n"
                "def render(cents):\n"
                "    return pr.compute_total(cents)\n"
            ),
            "pkg/unrelated.py": (
                "def format_banner(name: str) -> str:\n"
                "    return f'Hello {name}'\n"
            ),
        }

        report = scan_cross_brick_dependencies(
            "pkg/pricing.py",
            new_pricing,
            other_bricks,
            old_source=old_pricing,
            max_summary_tokens=350,
        )
        self.assertIsInstance(report, CrossBrickDependencyReport)
        self.assertIn("compute_total", report.mutated_symbols)
        self.assertIn("TAX_RATE", report.mutated_symbols)
        self.assertNotIn("unchanged_helper", report.mutated_symbols)
        self.assertEqual(report.untouched_bricks_scanned, 3)
        impacted_paths = {e.file_path for e in report.impacted_bricks}
        self.assertEqual(impacted_paths, {"pkg/checkout.py", "pkg/invoice.py"})
        self.assertGreaterEqual(report.total_cross_brick_refs, 4)
        self.assertIn("<cross_brick_impact>", report.impact_summary)
        self.assertIn("</cross_brick_impact>", report.impact_summary)
        self.assertLessEqual(report.est_tokens, 350)

    def test_summary_strictly_obeys_tight_token_budget_and_wires_l3_patch(self) -> None:
        new_src = "MAX_RETRIES = 7\ndef dispatch_job(job_id: str) -> bool:\n    return True\n"
        many_callers = {
            f"svc/worker_{i:02d}.py": (
                f"from core.scheduler import dispatch_job, MAX_RETRIES\n"
                f"def run_{i}():\n"
                f"    for _ in range(MAX_RETRIES):\n"
                f"        dispatch_job('job_{i}')\n"
            )
            for i in range(40)
        }
        report = scan_cross_brick_dependencies(
            "core/scheduler.py",
            new_src,
            many_callers,
            max_summary_tokens=180,
        )
        self.assertLessEqual(report.est_tokens, 180)
        self.assertEqual(len(report.impacted_bricks), 40)

        base_map = (
            "# L3 Concept Map\n\n"
            "<!-- l3-brick: core/scheduler.py -->\n"
            "## core/scheduler.py\n"
            "- Constants: `MAX_RETRIES = 3`\n"
            "<!-- /l3-brick: core/scheduler.py -->\n"
        )
        patched = incremental_patch_l3_section(
            base_map,
            "core/scheduler.py",
            new_src,
            other_bricks=many_callers,
            max_impact_tokens=350,
        )
        self.assertTrue(patched["ok"])
        self.assertEqual(patched["max_tokens"], 262_144)
        self.assertIn("cross_brick_impact", patched)
        self.assertLessEqual(patched["cross_brick_impact"]["est_tokens"], 350)
        self.assertIn("<cross_brick_impact>", patched["request_payload"]["messages"][1]["content"])
        self.assertIn("<cross_brick_impact>", patched["updated_concept_map"])
        self.assertIn("MAX_RETRIES = 7", patched["updated_concept_map"])


class TestCognitiveFrictionTelemetry(unittest.TestCase):
    def test_compute_cognitive_friction_transitions(self) -> None:
        # 1. Nominal -> "ok"
        r_ok = compute_cognitive_friction(
            [1200, 1100, 1300],
            step_outcomes=[True, True, True],
            baseline_gen_tokens=1200.0,
        )
        self.assertIsInstance(r_ok, CognitiveFrictionReport)
        self.assertEqual(r_ok.recommended_action, "ok")
        self.assertAlmostEqual(r_ok.mean_gen_tokens, 1200.0, places=2)
        self.assertAlmostEqual(r_ok.tokens_per_correct_or_passed_step or 0.0, 1200.0, places=2)
        self.assertAlmostEqual(r_ok.friction_ratio_vs_baseline, 1.0, places=3)

        # 2. Moderate spike (1.8x baseline) -> "trigger_dpp_gated"
        r_dpp = compute_cognitive_friction(
            [2100, 2200, 2180],
            step_outcomes=[True, True, False],
            baseline_gen_tokens=1200.0,
        )
        self.assertEqual(r_dpp.recommended_action, "trigger_dpp_gated")
        self.assertGreaterEqual(r_dpp.friction_ratio_vs_baseline, 1.5)
        self.assertAlmostEqual(r_dpp.tokens_per_correct_or_passed_step or 0.0, 3240.0, places=1)

        # 3. Severe spiral (>= 2.5x baseline) -> "step_down_k"
        r_step = compute_cognitive_friction(
            [3600, 4200, 4800],
            step_outcomes=[False, False, True],
            baseline_gen_tokens=1200.0,
        )
        self.assertEqual(r_step.recommended_action, "step_down_k")
        self.assertGreaterEqual(r_step.friction_ratio_vs_baseline, 2.5)

        # 4. Low inter-brick coherence at K=8 -> "step_down_k"
        r_coh = compute_cognitive_friction(
            [1500, 1600],
            current_k=8,
            inter_brick_coherence=0.08,
        )
        self.assertEqual(r_coh.recommended_action, "step_down_k")

    def test_lcars_watchdog_wires_cognitive_friction_and_zero_temp_cutoffs(self) -> None:
        wd = LCARSWatchdog(meminfo_reader=lambda: 48.0)
        wd.record_completion(think_tokens=1000, completion_tokens=1000, step_passed=True)
        wd.record_completion(think_tokens=1100, completion_tokens=1100, step_passed=True)
        # Passive GPU temperature telemetry must NEVER trigger alerts or friction actions
        snap = wd.record_completion(
            think_tokens=1050,
            completion_tokens=1050,
            step_passed=True,
            gpu_telemetry={"temp_c": 92.0, "power_w": 250.0},
        )
        self.assertEqual(snap.alert_level, ALERT_GREEN)
        self.assertEqual(snap.metrics["cognitive_friction_action"], "ok")
        self.assertAlmostEqual(snap.metrics["mean_gen_tokens"], 1050.0, places=1)
        self.assertIn("cognitive_friction", snap.metrics)

        # Now inject a large reasoning spiral on a failing turn
        wd.record_completion(think_tokens=16_000, completion_tokens=16_000, step_passed=False)
        report = wd.cognitive_friction_report(baseline_gen_tokens=1050.0)
        self.assertEqual(report.recommended_action, "step_down_k")
        self.assertEqual(report.passed_steps, 3)
        self.assertEqual(report.total_steps, 4)


class TestCourseM08AndM10Backfill(unittest.TestCase):
    def test_m08_contains_verified_phase55_census80_and_w5_results(self) -> None:
        text = M08_DOC.read_text(encoding="utf-8")
        for needle in (
            "5.5c",
            "1.16",
            "1.31",
            "5.5b-v2",
            "select_bricks_dpp_gated",
            "60/80",
            "75.00%",
            "W5",
            "250",
            "1.568",
            "4.2%",
        ):
            self.assertIn(needle, text, f"Missing verified M08 backfill marker: {needle!r}")

    def test_m10_contains_pi_kvdeck_and_lcars_bridge_os(self) -> None:
        text = M10_DOC.read_text(encoding="utf-8")
        for needle in (
            "pi-kvdeck",
            "system.sections",
            "14.85 ms",
            "7,991",
            "LCARSWatchdog",
            "TransporterPatternBuffer",
            "CognitiveFrictionReport",
            "/v1/kvdeck/bridge",
        ):
            self.assertIn(needle, text, f"Missing verified M10 backfill marker: {needle!r}")

    def test_zero_torch_imported_in_clean_subprocess(self) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "8"
        env["OPENBLAS_NUM_THREADS"] = "8"
        env["MKL_NUM_THREADS"] = "8"
        env["PYTHONPATH"] = str(REPO_ROOT)
        code = (
            "import sys\n"
            "from kvlink.studio import (\n"
            "    AutoRouterV2, recommend_hive_scout_width, select_bricks_dpp_gated,\n"
            "    scan_cross_brick_dependencies, incremental_patch_l3_section,\n"
            ")\n"
            "from kvlink.os_core import LCARSWatchdog, compute_cognitive_friction\n"
            "recommend_hive_scout_width([[1.0, 0.0], [0.0, 1.0]])\n"
            "select_bricks_dpp_gated([[1.0, 0.0], [0.0, 1.0]], [1.0, 0.5], 2)\n"
            "scan_cross_brick_dependencies('a.py', 'def f(): return 1', {'b.py': 'from a import f\\nf()'})\n"
            "compute_cognitive_friction([1000, 1200], baseline_gen_tokens=1000.0)\n"
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported!'\n"
            "print('ZERO_TORCH_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("ZERO_TORCH_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
