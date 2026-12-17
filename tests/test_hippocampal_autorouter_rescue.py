"""Unit tests for HippocampalIndex-4M (`AutoRouterV2` + `decide_batch()` Micro-Brick Rescue).

Verifies:
  1. 100% bit-exact backward compatibility when no index / no rescue path is attached.
  2. `l3_plus_hippo_micro_brick` rescue on prose docs that would otherwise abstain to
     `l3_only_abstain` — across attached `HippocampalIndex`, named `256d` FP16 MRL banks
     (coexisting with `128d` SIGReg), and standalone pre-computed `256d`/`768d` vectors.
  3. Top-`m` micro-brick selection (`top_m=1`, `top_m=2`) and compose-mode propagation.
  4. Strict VoE / Sensor #2 dead-zone abstention preservation when `margin < margin_floor`
     (including single-candidate low-cosine guard).
  5. Exact `256d` Matryoshka (MRL) prefix truncation before L2 re-normalization on `768d`
     vectors (both NumPy fast path and pure-stdlib fallback).
  6. B10 methylation/tombstone exclusion and Ch1/Ch2 priority preservation.
  7. ZERO eager `torch` imports in a fresh subprocess.
"""
from __future__ import annotations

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

from kvlink.studio import (
    AutoRouterV2,
    DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE,
    DEFAULT_HIPPO_MARGIN_FLOOR,
    DEFAULT_HIPPO_MARGIN_MODE,
    DEFAULT_HIPPO_MATRYOSHKA_DIM,
    DEFAULT_HIPPO_V3_COMPOSE_MODE,
    DEFAULT_HIPPO_V3_DROP_L3_TAIL,
    DEFAULT_HIPPO_V3_MARGIN_FLOOR,
    DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS,
    DEFAULT_HIPPO_V3_SCATTERED_TOP_M,
    HIPPO_V3_SCATTERED_PRESET,
    HippocampalIndex,
    ScatteredMicroBrickPreset,
    ScatteredMicroBrickRescueResult,
    System1Decision,
    VALID_MARGIN_MODES,
    build_hippo_v3_scattered_preset,
)
import kvlink.studio.hippocampal_index as hidx_mod


PROSE_ARCHIVE_DOC = (
    "The nineteenth-century maritime ledger records coastal shipping schedules, seasonal "
    "timber shipments, lighthouse maintenance reports, and customs tariff revisions across "
    "northern harbor districts. Historians reviewing the correspondence note that regional "
    "merchants frequently adjusted winter storage contracts following storm damage. "
) * 18


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestHippocampalAutoRouterRescue(unittest.TestCase):
    def test_backward_compatible_exact_abstain_without_index_or_rescue(self) -> None:
        router = AutoRouterV2()

        # 1. No HippocampalIndex attached and no pre-computed vectors -> exact l3_dual_channel abstain
        res_no_idx = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="What caused winter storage contract revisions?",
            est_tokens=40_000,
        )
        self.assertEqual(res_no_idx.ingest_plan.strategy, "l3_dual_channel")
        self.assertTrue(res_no_idx.ingest_plan.prose_guard_active)
        self.assertEqual(res_no_idx.final_branch, "l3_dual_channel")
        self.assertEqual(res_no_idx.channel_used, "abstain")
        self.assertEqual(res_no_idx.selected_brick_ids, ())
        self.assertEqual(res_no_idx.vram_pct, 0.0)
        self.assertIsNone(res_no_idx.dual_decision)
        self.assertIsNone(res_no_idx.hippo_decision)

        # 2. Index passed per-call with no rescue enabled and no query embedding -> exact l3_only_abstain
        idx = HippocampalIndex()
        e0 = np.zeros(256, dtype=np.float32)
        e1 = np.zeros(256, dtype=np.float32)
        e0[0] = 1.0
        e1[1] = 1.0
        idx.register_brick("prose_b0", body_text="maritime harbor timber tariff", sigreg_embedding=e0)
        idx.register_brick("prose_b1", body_text="alpine glacier summit trail", sigreg_embedding=e1)

        res_default = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="Which passage discusses storm damage and winter storage?",
            est_tokens=40_000,
            hippocampal_index=idx,
        )
        self.assertEqual(res_default.final_branch, "l3_only_abstain")
        self.assertEqual(res_default.channel_used, "abstain")
        self.assertEqual(res_default.selected_brick_ids, ())
        self.assertEqual(res_default.vram_pct, 0.0)
        self.assertIsNone(res_default.hippo_decision)

        # 3. Index passed with low-margin 4d SIGReg vector (legacy caller) -> exact l3_only_abstain
        idx_4d = HippocampalIndex()
        idx_4d.register_brick("b_a", body_text="general narrative section one", sigreg_embedding=[1.0, 0.0, 0.0, 0.0])
        idx_4d.register_brick("b_b", body_text="general narrative section two", sigreg_embedding=[0.96, 0.28, 0.0, 0.0])
        router_strict = AutoRouterV2(sigreg_margin_threshold=0.055)
        res_4d = router_strict.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="summarize the general narrative",
            est_tokens=25_000,
            hippocampal_index=idx_4d,
            query_embedding=[1.0, 0.0, 0.0, 0.0],
        )
        self.assertEqual(res_4d.final_branch, "l3_only_abstain")
        self.assertEqual(res_4d.selected_brick_ids, ())
        self.assertIsNone(res_4d.hippo_decision)

    def test_l3_plus_hippo_micro_brick_rescue_on_attached_index_and_top_m(self) -> None:
        idx = HippocampalIndex()
        # Bricks carry 128d SIGReg vectors that are near-identical (forcing Ch2 SIGReg abstain!)
        sig_near_a = np.zeros(128, dtype=np.float32)
        sig_near_b = np.zeros(128, dtype=np.float32)
        sig_near_c = np.zeros(128, dtype=np.float32)
        sig_near_a[0] = 1.0
        sig_near_b[0] = 0.999
        sig_near_b[1] = 0.044
        sig_near_c[0] = 0.998
        sig_near_c[2] = 0.063

        idx.register_brick("doc_harbor", body_text="northern harbor winter contracts", sigreg_embedding=sig_near_a)
        idx.register_brick("doc_lighthouse", body_text="coastal lighthouse lamp optics", sigreg_embedding=sig_near_b)
        idx.register_brick("doc_tariffs", body_text="customs tariff schedules ports", sigreg_embedding=sig_near_c)

        # Attach a 256d FP16 MRL bank (e.g. EmbeddingGemma-2) with clear separation for doc_lighthouse & doc_harbor
        mrl_harbor = np.zeros(256, dtype=np.float32)
        mrl_lighthouse = np.zeros(256, dtype=np.float32)
        mrl_tariffs = np.zeros(256, dtype=np.float32)
        mrl_harbor[0] = 1.0
        mrl_lighthouse[1] = 1.0
        mrl_tariffs[2] = 1.0

        bank_info = idx.register_decision_prototypes(
            "hippo_mrl_256",
            {
                "doc_harbor": mrl_harbor,
                "doc_lighthouse": mrl_lighthouse,
                "doc_tariffs": mrl_tariffs,
            },
            matryoshka_dim=256,
            fp16=True,
        )
        self.assertEqual(bank_info["dim"], 256)
        self.assertTrue(bank_info["fp16"])

        q_mrl = 0.92 * mrl_lighthouse + 0.35 * mrl_harbor + 0.05 * mrl_tariffs
        router = AutoRouterV2(
            hippocampal_index=idx,
            hippo_bank_name="hippo_mrl_256",
            hippo_margin_floor=0.08,
            hippo_matryoshka_dim=DEFAULT_HIPPO_MATRYOSHKA_DIM,
            hippo_top_m=2,
        )

        res = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="How were coastal lighthouse lamps maintained during winter?",
            est_tokens=40_000,
            query_embedding=sig_near_a,  # 128d Ch2 SIGReg abstains due to tiny margin (~0.001)
            hippo_query_vector=q_mrl,    # 256d MRL clears margin_floor -> rescues!
        )
        self.assertEqual(res.final_branch, "l3_plus_hippo_micro_brick")
        self.assertEqual(res.channel_used, "hippo_mrl")
        self.assertEqual(res.selected_brick_ids, ("doc_lighthouse", "doc_harbor"))
        self.assertEqual(res.vram_pct, 50.0)
        self.assertEqual(res.compose_mode, "naive_last")  # K=2 -> naive_last
        self.assertIsNotNone(res.dual_decision)
        self.assertFalse(res.dual_decision.mount)  # type: ignore[union-attr]
        self.assertIsInstance(res.hippo_decision, System1Decision)
        self.assertFalse(res.hippo_decision.abstained)  # type: ignore[union-attr]
        self.assertEqual(res.hippo_decision.effective_dim, 256)  # type: ignore[union-attr]
        self.assertGreater(res.hippo_decision.margin, 0.08)  # type: ignore[union-attr]
        self.assertIn("hippo_decision", res.to_dict())
        self.assertEqual(res.to_dict()["final_branch"], "l3_plus_hippo_micro_brick")

    def test_abstain_preserved_when_margin_below_margin_floor(self) -> None:
        idx = HippocampalIndex()
        v0 = np.zeros(256, dtype=np.float32)
        v1 = np.zeros(256, dtype=np.float32)
        v2 = np.zeros(256, dtype=np.float32)
        v0[0] = 1.0
        v1[1] = 1.0
        v2[2] = 1.0

        idx.register_brick("b0", body_text="harbor records", sigreg_embedding=v0)
        idx.register_brick("b1", body_text="timber ledger", sigreg_embedding=v1)
        idx.register_brick("b2", body_text="customs tariff", sigreg_embedding=v2)

        # Near-tie query: normalized cosine difference between b0 and b1 is ~0.028 < 0.08!
        q_ambig = 0.51 * v0 + 0.49 * v1

        router = AutoRouterV2(
            hippocampal_index=idx,
            hippo_margin_floor=0.08,
            hippo_matryoshka_dim=256,
        )
        res = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="Describe the general background of the archive.",
            est_tokens=40_000,
            hippo_query_vector=q_ambig,
        )
        self.assertEqual(res.final_branch, "l3_only_abstain")
        self.assertEqual(res.channel_used, "abstain")
        self.assertEqual(res.selected_brick_ids, ())
        self.assertEqual(res.vram_pct, 0.0)
        self.assertIsNotNone(res.hippo_decision)
        self.assertTrue(res.hippo_decision.abstained)  # type: ignore[union-attr]
        self.assertEqual(res.hippo_decision.abstain_reason, "margin_below_dead_zone")  # type: ignore[union-attr]
        self.assertLess(res.hippo_decision.margin, 0.08)  # type: ignore[union-attr]

        # Single-candidate brick with near-zero cosine must ALSO abstain cleanly!
        q_orth = np.zeros(256, dtype=np.float32)
        q_orth[200] = 1.0
        selected_single, dec_single = router.micro_brick_rescue(
            query_vector=q_orth,
            brick_vectors={"only_brick": v0},
            margin_floor=0.05,
            matryoshka_dim=256,
        )
        self.assertEqual(selected_single, ())
        self.assertIsNotNone(dec_single)
        self.assertTrue(dec_single.abstained)  # type: ignore[union-attr]
        self.assertEqual(dec_single.abstain_reason, "margin_below_dead_zone")  # type: ignore[union-attr]

    def test_256d_mrl_truncation_before_l2_renorm_and_standalone_vectors(self) -> None:
        # 768d vectors (EmbeddingGemma-2 full width):
        #   - Prefix [:256] cleanly selects `brick_target` (+1.0 vs -0.4 / 0.0)
        #   - Noisy tail [256:768] pulls full-768d similarity toward `brick_distractor`!
        q_768 = np.zeros(768, dtype=np.float32)
        b_target = np.zeros(768, dtype=np.float32)
        b_distractor = np.zeros(768, dtype=np.float32)
        b_other = np.zeros(768, dtype=np.float32)

        q_768[:256] = 1.0
        q_768[256:] = 2.0

        b_target[:256] = 1.0
        b_target[256:] = -2.0  # Strong match on MRL[:256], anti-aligned on tail

        b_distractor[:256] = -0.5
        b_distractor[256:] = 2.0  # Anti-aligned on MRL[:256], aligned on tail

        b_other[10] = 1.0

        brick_vecs = {
            "brick_target": b_target,
            "brick_distractor": b_distractor,
            "brick_other": b_other,
        }

        # Standalone route_document_and_query (no HippocampalIndex attached!) with 256d MRL truncation
        router = AutoRouterV2(hippo_margin_floor=DEFAULT_HIPPO_MARGIN_FLOOR)
        res_256 = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="Which section explains the port storm repairs?",
            est_tokens=40_000,
            hippo_query_vector=q_768,
            hippo_brick_vectors=brick_vecs,
            hippo_matryoshka_dim=256,
            hippo_top_m=1,
        )
        self.assertEqual(res_256.final_branch, "l3_plus_hippo_micro_brick")
        self.assertEqual(res_256.channel_used, "hippo_mrl")
        self.assertEqual(res_256.selected_brick_ids, ("brick_target",))
        self.assertEqual(res_256.vram_pct, 25.0)
        self.assertIsNotNone(res_256.hippo_decision)
        self.assertEqual(res_256.hippo_decision.effective_dim, 256)  # type: ignore[union-attr]
        self.assertAlmostEqual(res_256.hippo_decision.scores["brick_target"], 1.0, places=5)  # type: ignore[union-attr]
        self.assertAlmostEqual(res_256.hippo_decision.scores["brick_distractor"], -1.0, places=5)  # type: ignore[union-attr]

        # Contrast with full 768d (no 256d truncation) -> brick_distractor wins because of tail!
        res_768 = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="Which section explains the port storm repairs?",
            est_tokens=40_000,
            hippo_query_vector=q_768,
            hippo_brick_vectors=brick_vecs,
            hippo_matryoshka_dim=768,
            hippo_top_m=1,
        )
        self.assertEqual(res_768.final_branch, "l3_plus_hippo_micro_brick")
        self.assertEqual(res_768.selected_brick_ids, ("brick_distractor",))
        self.assertEqual(res_768.hippo_decision.effective_dim, 768)  # type: ignore[union-attr]

        # Pure-Python stdlib fallback produces exact same 256d MRL rescue decision
        with mock.patch.object(hidx_mod, "_get_numpy", return_value=None):
            res_py = router.route_document_and_query(
                PROSE_ARCHIVE_DOC,
                query="Which section explains the port storm repairs?",
                est_tokens=40_000,
                hippo_query_vector=q_768.tolist(),
                hippo_brick_vectors={k: v.tolist() for k, v in brick_vecs.items()},
                hippo_matryoshka_dim=256,
                hippo_top_m=1,
            )
        self.assertEqual(res_py.final_branch, "l3_plus_hippo_micro_brick")
        self.assertEqual(res_py.selected_brick_ids, ("brick_target",))
        self.assertEqual(res_py.hippo_decision.effective_dim, 256)  # type: ignore[union-attr]

    def test_methylated_bricks_excluded_and_ch1_idf_priority_preserved(self) -> None:
        idx = HippocampalIndex()
        v_stale = np.zeros(256, dtype=np.float32)
        v_fresh = np.zeros(256, dtype=np.float32)
        v_bg = np.zeros(256, dtype=np.float32)
        v_stale[0] = 1.0
        v_fresh[0] = 0.85
        v_fresh[1] = 0.52
        v_bg[2] = 1.0

        idx.register_brick("old_rev", file_paths=["docs/old.md"], body_text="legacy schedule", sigreg_embedding=v_stale)
        idx.register_brick("fresh_rev", file_paths=["docs/new.md"], body_text="updated schedule", sigreg_embedding=v_fresh)
        idx.register_brick("bg_rev", file_paths=["docs/bg.md"], body_text="unrelated notes", sigreg_embedding=v_bg)
        idx.mark_stale("docs/old.md", reason="superseded")

        router = AutoRouterV2(hippocampal_index=idx, hippo_margin_floor=0.05, hippo_matryoshka_dim=256)
        res = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="What is the updated schedule?",
            est_tokens=40_000,
            hippo_query_vector=v_stale,  # Exact match to methylated old_rev -> MUST pick fresh_rev instead!
        )
        self.assertEqual(res.final_branch, "l3_plus_hippo_micro_brick")
        self.assertEqual(res.selected_brick_ids, ("fresh_rev",))
        self.assertNotIn("old_rev", res.hippo_decision.scores)  # type: ignore[union-attr]

        # Ch1 Symbol-IDF priority preserved on code documents (rescue does NOT run when Ch1 fires)
        code_doc = "\n".join([
            "import math",
            "class OrthogonalComposer:",
            "    def polar_reorthogonalize_delta(self, state_a, state_b):",
            "        return state_a + state_b",
            "def validate_kvb_header(raw_bytes):",
            "    return len(raw_bytes) > 0",
        ] * 5)
        idx_code = HippocampalIndex()
        idx_code.register_brick(
            "code_b0",
            file_paths=["src/composer.py"],
            body_text="def polar_reorthogonalize_delta(state_a, state_b): return state_a + state_b",
            sigreg_embedding=v_bg,
        )
        idx_code.register_brick(
            "code_b1",
            file_paths=["src/unrelated.py"],
            body_text="def unrelated_helper(): return 1",
            sigreg_embedding=v_fresh,
        )
        router_code = AutoRouterV2(hippocampal_index=idx_code, hippo_margin_floor=0.05)
        res_code = router_code.route_document_and_query(
            code_doc,
            query="Where is polar_reorthogonalize_delta using state_a and state_b?",
            est_tokens=30_000,
            hippo_query_vector=v_fresh,  # Points to code_b1, but Ch1 IDF should win with code_b0!
        )
        self.assertEqual(res_code.final_branch, "l3_plus_ch1_idf")
        self.assertEqual(res_code.channel_used, "idf")
        self.assertEqual(res_code.selected_brick_ids, ("code_b0",))
        self.assertIsNone(res_code.hippo_decision)

    def test_zero_eager_torch_imports(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys\n"
            "import numpy as np\n"
            "from kvlink.studio import AutoRouterV2, HippocampalIndex\n"
            "assert 'torch' not in sys.modules, 'torch eagerly imported on module load!'\n"
            "idx = HippocampalIndex()\n"
            "v0 = np.zeros(768, dtype=np.float32); v0[0] = 1.0\n"
            "v1 = np.zeros(768, dtype=np.float32); v1[1] = 1.0\n"
            "idx.register_brick('b0', body_text='harbor archives', sigreg_embedding=v0)\n"
            "idx.register_brick('b1', body_text='alpine glaciers', sigreg_embedding=v1)\n"
            "router = AutoRouterV2(hippocampal_index=idx, hippo_margin_floor=0.05, hippo_matryoshka_dim=256)\n"
            "prose = 'The maritime archive records regional harbor shipping schedules. ' * 25\n"
            "res = router.route_document_and_query(prose, query='harbor schedule', est_tokens=32000, hippo_query_vector=v0)\n"
            "assert res.final_branch == 'l3_plus_hippo_micro_brick', res.final_branch\n"
            "assert res.selected_brick_ids == ('b0',), res.selected_brick_ids\n"
            "assert res.hippo_decision.effective_dim == 256\n"
            "assert 'torch' not in sys.modules, 'torch imported during HippocampalIndex-4M rescue!'\n"
            "print('OK_ZERO_TORCH_HIPPO_RESCUE')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK_ZERO_TORCH_HIPPO_RESCUE", proc.stdout)

    def test_table56_top_m_vs_median_rescues_multihop_where_top1_vs_top2_collapses(self) -> None:
        # Multi-hop prose document: 24 micro-bricks where 8 scattered bricks are ALL strongly relevant
        # with near-identical cosines (~0.80..0.81), while 16 background bricks sit near ~0.0.
        # Under legacy `top1_vs_top2`, top1 - top2 ≈ 0.002 -> COLLAPSES & ABSTAINS!
        # Under Table 56 `top_m_vs_median`, mean(top_8) - median ≈ 0.80 >> floor -> RESCUES!
        dim = 256
        q = np.zeros(dim, dtype=np.float32)
        q[0] = 1.0

        relevant_positions = [1, 4, 7, 10, 13, 16, 19, 22]
        vecs = np.zeros((24, dim), dtype=np.float32)
        labels = [f"hb2k_{i:03d}" for i in range(24)]
        for i in range(24):
            if i in relevant_positions:
                rank_idx = relevant_positions.index(i)
                # Tightly clustered top-8 cosines between ~0.79 and ~0.81
                vecs[i, 0] = 0.81 - 0.002 * rank_idx
                vecs[i, 1 + i] = float(np.sqrt(max(1e-6, 1.0 - vecs[i, 0] ** 2)))
            else:
                # Background bricks orthogonal to query
                vecs[i, 32 + i] = 1.0

        idx = HippocampalIndex()
        # 1. Opt-in legacy `top1_vs_top2` collapses on multi-hop tie (margin ~0.002 < 0.05)
        sel_legacy, dec_legacy = idx.triage_micro_bricks(
            q,
            brick_vectors=vecs,
            brick_ids=labels,
            top_m=8,
            margin_floor=0.05,
            margin_mode="top1_vs_top2",
            matryoshka_dim=256,
        )
        self.assertEqual(sel_legacy, ())
        self.assertTrue(dec_legacy.abstained)
        self.assertEqual(dec_legacy.margin_mode, "top1_vs_top2")
        self.assertLess(dec_legacy.margin, 0.05)

        # 2. Default Table 56 `top_m_vs_median` rescues all 8 scattered bricks cleanly!
        sel_v3, dec_v3 = idx.triage_micro_bricks(
            q,
            brick_vectors=vecs,
            brick_ids=labels,
            top_m=8,
            margin_floor=0.05,
            matryoshka_dim=256,
        )
        self.assertEqual(dec_v3.margin_mode, "top_m_vs_median")
        self.assertFalse(dec_v3.abstained)
        self.assertEqual(len(sel_v3), 8)
        self.assertEqual(set(sel_v3), {f"hb2k_{p:03d}" for p in relevant_positions})
        self.assertIsNotNone(dec_v3.median_score)
        self.assertIsNotNone(dec_v3.top_m_mean_score)
        self.assertAlmostEqual(
            dec_v3.margin,
            float(dec_v3.top_m_mean_score) - float(dec_v3.median_score),  # type: ignore[arg-type]
            places=5,
        )
        self.assertGreater(dec_v3.margin, 0.70)

        # 3. Pure-stdlib fallback produces exact same `top_m_vs_median` margin & selection
        with mock.patch.object(hidx_mod, "_get_numpy", return_value=None):
            sel_py, dec_py = idx.triage_micro_bricks(
                q.tolist(),
                brick_vectors=vecs.tolist(),
                brick_ids=labels,
                top_m=8,
                margin_floor=0.05,
                margin_mode="top_m_vs_median",
                matryoshka_dim=256,
            )
        self.assertEqual(sel_py, sel_v3)
        self.assertAlmostEqual(dec_py.margin, dec_v3.margin, places=5)
        self.assertAlmostEqual(float(dec_py.median_score), float(dec_v3.median_score), places=5)  # type: ignore[arg-type]

        # 4. Flat background noise still cleanly abstains under `top_m_vs_median`
        flat_vecs = np.zeros((16, dim), dtype=np.float32)
        for i in range(16):
            flat_vecs[i, 0] = 0.25
            flat_vecs[i, 10 + i] = float(np.sqrt(1.0 - 0.25 ** 2))
        sel_flat, dec_flat = idx.triage_micro_bricks(
            q,
            brick_vectors=flat_vecs,
            brick_ids=[f"flat_{i:02d}" for i in range(16)],
            top_m=8,
            margin_floor=0.010,
            margin_mode="top_m_vs_median",
            matryoshka_dim=256,
        )
        self.assertEqual(sel_flat, ())
        self.assertTrue(dec_flat.abstained)
        self.assertLess(dec_flat.margin, 0.010)

        # 5. Invalid margin_mode rejected cleanly
        with self.assertRaises(ValueError):
            idx.triage_micro_bricks(q, brick_vectors=vecs, brick_ids=labels, margin_mode="bad_mode")

    def test_table56_scattered_preset_drop_l3_tail_and_sym_norm_vs_chrono_decay_blend(self) -> None:
        self.assertEqual(DEFAULT_HIPPO_MARGIN_MODE, "top_m_vs_median")
        self.assertEqual(VALID_MARGIN_MODES, ("top_m_vs_median", "top1_vs_top2"))
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.top_m, 8)
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.micro_brick_tokens, 2048)
        self.assertTrue(HIPPO_V3_SCATTERED_PRESET.drop_l3_tail)
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.chronological_compose_mode, "decay_blend")
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.margin_mode, "top_m_vs_median")
        self.assertEqual(HIPPO_V3_SCATTERED_PRESET.margin_floor, DEFAULT_HIPPO_V3_MARGIN_FLOOR)

        custom_preset = build_hippo_v3_scattered_preset(top_m=8, micro_brick_tokens=2048, drop_l3_tail=True)
        self.assertIsInstance(custom_preset, ScatteredMicroBrickPreset)
        self.assertEqual(custom_preset.to_dict()["compose_mode"], DEFAULT_HIPPO_V3_COMPOSE_MODE)

        # Build 20 scattered 2k micro-bricks with 8 non-contiguous relevant hits (out of score order)
        dim = 256
        q = np.zeros(dim, dtype=np.float32)
        q[0] = 1.0
        # Highest score is at index 17, second at 2, third at 14, etc.
        hit_specs = [
            (17, 0.92),
            (2, 0.90),
            (14, 0.88),
            (5, 0.86),
            (19, 0.84),
            (0, 0.82),
            (11, 0.80),
            (8, 0.78),
        ]
        hit_map = dict(hit_specs)
        brick_ids = [f"mb2k_{i:02d}" for i in range(20)]
        brick_vecs = np.zeros((20, dim), dtype=np.float32)
        for i in range(20):
            if i in hit_map:
                brick_vecs[i, 0] = hit_map[i]
                brick_vecs[i, 1 + i] = float(np.sqrt(max(1e-6, 1.0 - hit_map[i] ** 2)))
            else:
                brick_vecs[i, 40 + i] = 1.0

        router = AutoRouterV2.from_hippo_v3_scattered_preset()

        # 1. Direct `scattered_micro_brick_rescue()` helper
        resc = router.scattered_micro_brick_rescue(
            query_vector=q,
            brick_vectors=brick_vecs,
            brick_ids=brick_ids,
        )
        self.assertIsInstance(resc, ScatteredMicroBrickRescueResult)
        self.assertTrue(resc.rescued)
        self.assertTrue(resc.drop_l3_tail)
        self.assertEqual(resc.micro_brick_tokens, 2048)
        self.assertEqual(resc.top_m, 8)
        self.assertEqual(resc.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(resc.margin_mode, "top_m_vs_median")
        # Score-ranked order matches descending hit_specs
        self.assertEqual(resc.selected_brick_ids, tuple(f"mb2k_{i:02d}" for i, _ in hit_specs))
        # Chronological document order preserves original ascending brick indices!
        self.assertEqual(
            resc.chronological_brick_ids,
            tuple(f"mb2k_{i:02d}" for i in sorted(hit_map.keys())),
        )
        mount = resc.to_mount_decision(use_chronological_order=True)
        self.assertEqual(mount.brick_ids, resc.chronological_brick_ids)
        self.assertEqual(mount.compose_mode, "jepa_gdn_ortho_sym_norm")

        # 2. End-to-end `route_document_and_query()` on scattered prose -> drop_l3_tail=True + sym_norm
        res_scattered = router.route_document_and_query(
            PROSE_ARCHIVE_DOC,
            query="Which regional harbor districts revised winter storage contracts?",
            est_tokens=160_000,
            hippo_query_vector=q,
            hippo_brick_vectors=brick_vecs,
            hippo_brick_ids=brick_ids,
        )
        self.assertEqual(res_scattered.final_branch, "hippo_v3_scattered_micro_brick")
        self.assertEqual(res_scattered.channel_used, "hippo_mrl")
        self.assertEqual(res_scattered.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertTrue(res_scattered.drop_l3_tail)
        self.assertEqual(res_scattered.micro_brick_tokens, 2048)
        self.assertEqual(len(res_scattered.selected_brick_ids), 8)
        self.assertTrue(res_scattered.to_dict()["drop_l3_tail"])
        self.assertEqual(res_scattered.to_dict()["micro_brick_tokens"], 2048)

        # 3. Same preset router on chronological multi-session dialogue -> k4_turn_overlap keeps `decay_blend`!
        sessions = [
            {"session_date": f"2026-01-0{k}", "turns": [{"role": "user", "content": f"Turn {k} update"}]}
            for k in range(1, 7)
        ]
        import json as _json

        chrono_dialogue = _json.dumps({"haystack_sessions": sessions})
        res_dialogue = router.route_document_and_query(
            chrono_dialogue,
            query="What happened in session 4?",
            est_tokens=120_000,
            hippo_query_vector=q,
            hippo_brick_vectors=brick_vecs,
            hippo_brick_ids=brick_ids,
        )
        self.assertEqual(res_dialogue.ingest_plan.strategy, "k4_turn_overlap")
        self.assertEqual(res_dialogue.final_branch, "k4_turn_overlap")
        self.assertEqual(res_dialogue.compose_mode, DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE)
        self.assertEqual(res_dialogue.compose_mode, "decay_blend")
        self.assertFalse(res_dialogue.drop_l3_tail)


class TestHippoV3PureStdlibNoNumpyRequired(unittest.TestCase):
    """Pure-Python tests (run even when NumPy is absent, zero torch)."""

    def test_pure_python_top_m_vs_median_scattered_and_chrono_compose_split(self) -> None:
        dim = 128
        q = [1.0] + [0.0] * (dim - 1)
        # 20 bricks: 8 relevant with tightly clustered scores (top1 - top2 = 0.001), 12 orthogonal background
        vecs: list[list[float]] = []
        ids: list[str] = []
        rel_idxs = [0, 3, 5, 8, 11, 13, 16, 19]
        for i in range(20):
            ids.append(f"py_mb_{i:02d}")
            row = [0.0] * dim
            if i in rel_idxs:
                r = rel_idxs.index(i)
                x0 = 0.85 - 0.001 * r
                row[0] = x0
                row[1 + i] = (1.0 - x0 * x0) ** 0.5
            else:
                row[30 + i] = 1.0
            vecs.append(row)

        router = AutoRouterV2.from_hippo_v3_scattered_preset(
            preset=build_hippo_v3_scattered_preset(
                top_m=DEFAULT_HIPPO_V3_SCATTERED_TOP_M,
                micro_brick_tokens=DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS,
                drop_l3_tail=DEFAULT_HIPPO_V3_DROP_L3_TAIL,
                compose_mode=DEFAULT_HIPPO_V3_COMPOSE_MODE,
                matryoshka_dim=128,
            )
        )
        with mock.patch.object(hidx_mod, "_get_numpy", return_value=None):
            # top_m_vs_median rescues all 8 scattered bricks without L3 tail
            resc = router.scattered_micro_brick_rescue(
                query_vector=q,
                brick_vectors=vecs,
                brick_ids=ids,
                matryoshka_dim=128,
            )
            self.assertTrue(resc.rescued)
            self.assertEqual(len(resc.selected_brick_ids), 8)
            self.assertTrue(resc.drop_l3_tail)
            self.assertEqual(resc.micro_brick_tokens, 2048)
            self.assertEqual(resc.compose_mode, "jepa_gdn_ortho_sym_norm")
            self.assertEqual(resc.margin_mode, "top_m_vs_median")
            self.assertEqual(resc.chronological_brick_ids, tuple(f"py_mb_{i:02d}" for i in rel_idxs))

            # Legacy top1_vs_top2 abstains on the exact same multi-hop vectors
            resc_legacy = router.scattered_micro_brick_rescue(
                query_vector=q,
                brick_vectors=vecs,
                brick_ids=ids,
                margin_mode="top1_vs_top2",
                margin_floor=0.05,
                matryoshka_dim=128,
            )
            self.assertFalse(resc_legacy.rescued)
            self.assertEqual(resc_legacy.selected_brick_ids, ())

            # Chronological dialogue keeps decay_blend
            dlg = "\n".join(
                f"User: Turn {t} question\nAssistant: Turn {t} answer" for t in range(1, 10)
            )
            res_dlg = router.route_document_and_query(
                dlg,
                query="What did turn 5 say?",
                est_tokens=50_000,
                hippo_query_vector=q,
                hippo_brick_vectors=vecs,
                hippo_brick_ids=ids,
            )
            self.assertEqual(res_dlg.final_branch, "k4_turn_overlap")
            self.assertEqual(res_dlg.compose_mode, "decay_blend")
            self.assertFalse(res_dlg.drop_l3_tail)


if __name__ == "__main__":
    unittest.main()
