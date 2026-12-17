"""Comprehensive CPU-only unit tests for Wave 5 A9 Keystone-KVB upgrades.

Covers:
  1. Zero eager ``torch`` import (import + NumPy/Python execution of all A9 primitives).
  2. Exact ``0.0`` bypass at ``psi_target <= 0`` or ``b_eff == 1.0`` (NumPy, PyTorch, stdlib).
  3. Strict pie invariance ``|p'_K + p'_C - S| <= 1e-6`` and untouched Rest ``p'_R == p_R``
     verified against exact O(N^2) dense attention references across all dynamic modes.
  4. Inverted-selectivity protection: when ``p_K = 0.002`` (Carried-Brick query),
     ``compute_relevance_gated_boost`` stays tightly near ``1.0`` (~1.15x) instead of
     naive ``psi / p_K`` exploding to ~400x, while active anchor heads (``p_K = 0.20``)
     receive strong recovery boost.
  5. Extreme ``b=20`` clamping-cliff floor ``p'_C >= min(p_C, eps_carry)`` (zero floor
     violations) and massive softmax KL reduction vs static ``b=20``.
  6. Bayram per-query-head exclusion mask (``head_exempt_mask`` of shape ``[H_q]`` and
     ``[L, H_q]``): bit-exact ``0.0`` diff on exempt query heads with zero GQA KV-head
     collision (8:1 GQA ``H_q=16, H_kv=2``).
  7. ``PRISM-Delta`` V-only anchor steering (``v_scale_k >= 1.0``): exact dense
     equivalence with zero softmax routing perturbation when ``b_eff == 1.0``.
  8. ``assert_bos_in_rest_slice()`` strict BOS token-0 / ``KVD_SYSTEM_PRIMER`` isolation.
  9. Updated ``recommend_keystone_policy()`` & ``KeystoneKVBConfig`` W3c + A9 defaults.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest
from typing import Optional

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from kvlink import (
    DEFAULT_AUTOBOOST_B_CAP,
    DEFAULT_AUTOBOOST_EPS_CARRY,
    DEFAULT_AUTOBOOST_MODE,
    DEFAULT_AUTOBOOST_PSI_TARGET,
    DEFAULT_AUTOBOOST_TAU_GATE,
    DEFAULT_PRISM_V_SCALE_K,
    DEFAULT_W3C_A9_GDN_GAMMA,
    KeystoneKVBConfig,
    assert_bos_in_rest_slice,
    compute_relevance_gated_boost,
    default_full_attention_layers,
    keystone_flash_3way_autoboost,
    keystone_flash_decode_combine_3way,
    recommend_keystone_policy,
)
from kvlink.keystone_kvb import _autoboost_3way_pure_python

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Dense O(N^2) Reference Attention Helpers (GQA-aware)
# ---------------------------------------------------------------------------

def _expand_gqa_np(x: np.ndarray, h_q: int) -> np.ndarray:
    """Expand KV tensor [B, H_kv, N, D] -> [B, H_q, N, D]."""
    h_kv = x.shape[1]
    if h_kv == h_q:
        return x
    assert h_q % h_kv == 0
    gqa = h_q // h_kv
    return np.repeat(x, gqa, axis=1)


def _slice_attention_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    h_q = q.shape[1]
    k_exp = _expand_gqa_np(k, h_q)
    v_exp = _expand_gqa_np(v, h_q)
    logits = np.matmul(q, np.swapaxes(k_exp, -1, -2)) * scale
    m = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - m)
    sum_e = np.sum(exp_l, axis=-1, keepdims=True)
    lse = (m + np.log(sum_e))[..., 0]
    probs = exp_l / sum_e
    out = np.matmul(probs, v_exp)
    return out, lse


def _dense_autoboost_reference_np(
    q: np.ndarray,
    k_k: np.ndarray,
    v_k: np.ndarray,
    k_c: np.ndarray,
    v_c: np.ndarray,
    k_r: np.ndarray,
    v_r: np.ndarray,
    *,
    scale: float,
    mode: str = "gated_autoboost",
    balance: float = 1.0,
    psi_target: float = 0.80,
    eps_carry: float = 0.05,
    tau_gate: float = 0.05,
    b_cap: float = 5.0,
    delta: float = 1e-6,
    head_exempt_mask: Optional[np.ndarray] = None,
    v_scale_k: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact dense O(N^2) reference returning (out, probs_raw, probs_reweighted)."""
    h_q = q.shape[1]
    nk, nc = k_k.shape[-2], k_c.shape[-2]
    k_all = _expand_gqa_np(np.concatenate([k_k, k_c, k_r], axis=-2), h_q)
    v_all = _expand_gqa_np(np.concatenate([v_k, v_c, v_r], axis=-2), h_q)

    logits = np.matmul(q, np.swapaxes(k_all, -1, -2)) * scale
    m = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - m)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    p_k = np.sum(probs[..., :nk], axis=-1)
    p_c = np.sum(probs[..., nk : nk + nc], axis=-1)
    s_pie = p_k + p_c

    if mode == "static":
        b_eff = np.full_like(p_k, balance)
        if head_exempt_mask is not None:
            hm = head_exempt_mask.astype(bool).reshape(1, h_q, 1)
            b_eff = np.where(hm, 1.0, b_eff)
    else:
        b_eff = compute_relevance_gated_boost(
            p_k,
            s_pie,
            psi_target=psi_target,
            eps_carry=eps_carry,
            tau_gate=tau_gate,
            b_cap=b_cap,
            delta=delta,
            mode=mode,
            head_exempt_mask=head_exempt_mask,
        )

    v_k_eff = np.full_like(p_k, v_scale_k)
    if head_exempt_mask is not None:
        hm = head_exempt_mask.astype(bool).reshape(1, h_q, 1)
        v_k_eff = np.where(hm, 1.0, v_k_eff)

    denom = b_eff * p_k + p_c
    active = (denom > 0) & (b_eff != 1.0)
    denom_safe = np.where(active, denom, 1.0)
    alpha_k = np.where(active, (b_eff * s_pie) / denom_safe, 1.0)[..., None]
    alpha_c = np.where(active, s_pie / denom_safe, 1.0)[..., None]

    probs_rw = probs.copy()
    probs_rw[..., :nk] *= alpha_k
    probs_rw[..., nk : nk + nc] *= alpha_c

    probs_for_v = probs_rw.copy()
    probs_for_v[..., :nk] *= v_k_eff[..., None]
    out = np.matmul(probs_for_v, v_all)
    return out, probs, probs_rw


def _attention_kl_fwd(p: np.ndarray, q: np.ndarray) -> float:
    p_s = np.clip(p.astype(np.float64), 1e-12, 1.0)
    q_s = np.clip(q.astype(np.float64), 1e-12, 1.0)
    kl = np.sum(p_s * (np.log(p_s) - np.log(q_s)), axis=-1)
    return float(np.mean(np.maximum(kl, 0.0)))


# ---------------------------------------------------------------------------
# 1. Zero Eager Torch Import & Pure-NumPy/Python Dispatch
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9ImportHygiene(unittest.TestCase):
    def test_zero_eager_torch_import_and_numpy_execution(self) -> None:
        """Importing and running all A9 primitives on NumPy/Python must NEVER import torch."""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys, numpy as np; "
            "import kvlink, kvlink.keystone_kvb as kk; "
            "b = kk.compute_relevance_gated_boost(0.002, 0.802); "
            "assert 1.0 < b < 1.25; "
            "rng = np.random.default_rng(0); "
            "o = rng.standard_normal((1, 8, 2, 16), dtype=np.float32); "
            "lse = rng.standard_normal((1, 8, 2), dtype=np.float32); "
            "mask = np.array([True, False, True, False, False, False, False, True]); "
            "out, st = kk.keystone_flash_3way_autoboost(o, lse, o, lse, o, lse, "
            "    head_exempt_mask=mask, v_scale_k=1.5, return_stats=True); "
            "kk.assert_bos_in_rest_slice([(53, 200)], r_spans=[(0, 53)], primer_len=53); "
            "cfg = kk.recommend_keystone_policy('qwen4', k_bricks=8, task_mode='multi_brick_anchor'); "
            "assert cfg.mode == 'gated_autoboost' and cfg.gdn_damping_gamma == 0.50; "
            "assert 'torch' not in sys.modules, f'torch was eagerly imported!'"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")


# ---------------------------------------------------------------------------
# 2. Relevance-Gated AutoBoost Math, Inverted-Selectivity Cure & Clamping Floor
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9RelevanceGatedAutoBoost(unittest.TestCase):
    def test_inverted_selectivity_protection_at_low_pk(self) -> None:
        """At p_K = 0.002 (Carried-Brick query), gated boost stays near 1.0 unlike naive psi/p_K (~400x)."""
        p_k = 0.002
        p_c = 0.800
        s_pie = p_k + p_c
        psi = 0.80
        delta = 1e-6

        naive_boost = psi / (p_k + delta)
        self.assertGreater(naive_boost, 390.0)

        ratio_clip_boost = compute_relevance_gated_boost(
            p_k, s_pie, psi_target=psi, eps_carry=0.05, delta=delta, mode="ratio_clip"
        )
        self.assertGreater(ratio_clip_boost, 350.0)

        # Relevance-gated A9 default (psi=0.80, eps_carry=0.05, tau_gate=0.05, b_cap=5.0)
        b_gated = compute_relevance_gated_boost(p_k, s_pie)
        # Expected: b_raw = 5.0, gate = 0.002 / 0.052 = 0.0384615 -> b_eff = 1.0 + 4.0 * 0.0384615 = 1.153846
        expected = 1.0 + (5.0 - 1.0) * (p_k / (p_k + 0.05))
        self.assertAlmostEqual(b_gated, expected, places=7)
        self.assertLess(b_gated, 1.20)

        # Even at extreme b_cap = 20.0, relevance gate keeps low-p_K carried queries calm (< 1.8 vs 400x!)
        b_gated_c20 = compute_relevance_gated_boost(p_k, s_pie, psi_target=0.95, b_cap=20.0)
        self.assertLess(b_gated_c20, 1.8)

        # Active anchor-seeking head (p_K = 0.20, p_C = 0.70, S = 0.90) receives strong recovery boost
        b_active = compute_relevance_gated_boost(0.20, 0.90)
        # b_raw = 0.80 / 0.200001 ≈ 4.0, gate = 0.20 / 0.25 = 0.80 -> b_eff ≈ 3.40
        self.assertGreater(b_active, 3.35)
        self.assertLess(b_active, 3.45)

    def test_exact_zero_bypass_and_pie_invariance_numpy(self) -> None:
        rng = np.random.default_rng(101)
        b, h_q, q_len, d = 2, 8, 5, 32
        nk, nc, nr = 16, 48, 20
        scale = 1.0 / math.sqrt(d)

        q = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        k_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        v_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        k_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        v_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        k_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)
        v_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)

        o_k, lse_k = _slice_attention_np(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_np(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_np(q, k_r, v_r, scale)

        o_van = keystone_flash_decode_combine_3way(o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=1.0)

        # 1. Exact 0.0 bypass at psi_target == 0.0 and psi_target < 0.0
        for psi_bypass in (0.0, -0.25):
            with self.subTest(psi_bypass=psi_bypass):
                o_bp, st_bp = keystone_flash_3way_autoboost(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r, psi_target=psi_bypass, return_stats=True
                )
                self.assertEqual(float(np.max(np.abs(o_bp - o_van))), 0.0)
                self.assertTrue(np.all(st_bp["b_eff"] == 1.0))
                self.assertTrue(np.all(st_bp["alpha_k"] == 1.0))
                self.assertTrue(np.all(st_bp["alpha_c"] == 1.0))

        # 2. Exact 0.0 bypass when b_eff evaluates to 1.0 naturally (p_K >= psi_target)
        lse_k_dom = lse_c + 6.0  # p_K >> 0.80 -> b_raw = 1.0 -> b_eff == 1.0
        o_van_dom = keystone_flash_decode_combine_3way(o_k, lse_k_dom, o_c, lse_c, o_r, lse_r, balance=1.0)
        o_auto_dom, st_dom = keystone_flash_3way_autoboost(
            o_k, lse_k_dom, o_c, lse_c, o_r, lse_r, psi_target=0.50, return_stats=True
        )
        self.assertTrue(np.all(st_dom["b_eff"] == 1.0))
        self.assertEqual(float(np.max(np.abs(o_auto_dom - o_van_dom))), 0.0)

        # 3. Dense O(N^2) equivalence & pie invariance <= 1e-6 across dynamic modes
        for mode in ("gated_autoboost", "ratio_clip", "exact_target"):
            with self.subTest(mode=mode):
                o_dense, _, probs_rw = _dense_autoboost_reference_np(
                    q, k_k, v_k, k_c, v_c, k_r, v_r, scale=scale, mode=mode
                )
                o_ab, st = keystone_flash_3way_autoboost(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r, mode=mode, return_stats=True
                )
                self.assertEqual(o_ab.dtype, np.float32)
                self.assertLess(float(np.max(np.abs(o_ab - o_dense))), 1e-6)
                self.assertLessEqual(st["max_pie_err"], 1e-6)
                self.assertEqual(st["max_clamp_floor_violation"], 0.0)
                self.assertEqual(float(np.max(np.abs(st["p_r_prime"] - st["p_r"]))), 0.0)
                dense_pk = np.sum(probs_rw[..., :nk], axis=-1)
                dense_pc = np.sum(probs_rw[..., nk : nk + nc], axis=-1)
                self.assertLess(float(np.max(np.abs(st["p_k_prime"] - dense_pk))), 1e-6)
                self.assertLess(float(np.max(np.abs(st["p_c_prime"] - dense_pc))), 1e-6)

    def test_b20_clamping_floor_and_kl_cure(self) -> None:
        """Soft-clamped gated_autoboost enforces p'_C >= min(p_C, eps_carry) and slashes static b=20 KL."""
        rng = np.random.default_rng(2026)
        b, h_q, q_len, d = 2, 16, 12, 32
        nk, nc, nr = 16, 128, 12
        scale = 1.0 / math.sqrt(d)

        q = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        k_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        v_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        k_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        v_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        k_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)
        v_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)

        o_k, lse_k = _slice_attention_np(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_np(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_np(q, k_r, v_r, scale)

        eps_carry = 0.05

        # Dense static b=20 vs gated_autoboost (psi=0.95, b_cap=20, eps_carry=0.05)
        _, probs_raw, probs_b20 = _dense_autoboost_reference_np(
            q, k_k, v_k, k_c, v_c, k_r, v_r, scale=scale, mode="static", balance=20.0
        )
        _, _, probs_gated = _dense_autoboost_reference_np(
            q,
            k_k,
            v_k,
            k_c,
            v_c,
            k_r,
            v_r,
            scale=scale,
            mode="gated_autoboost",
            psi_target=0.95,
            eps_carry=eps_carry,
            tau_gate=0.05,
            b_cap=20.0,
        )
        kl_b20 = _attention_kl_fwd(probs_raw, probs_b20)
        kl_gated = _attention_kl_fwd(probs_raw, probs_gated)
        self.assertLess(kl_gated, 0.50 * kl_b20, f"expected >=50% KL cut: gated={kl_gated} vs b20={kl_b20}")

        # Verify strict carried-context floor across extreme LSE grid (including p_C > eps and p_C <= eps)
        lse_k_grid = np.array([-6.0, -3.0, -1.0, 0.0, 2.0, 4.0, 5.0], dtype=np.float32)
        lse_c_grid = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.0], dtype=np.float32)
        lse_r_grid = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        o_grid = rng.standard_normal((7, 8), dtype=np.float32)

        for mode in ("gated_autoboost", "ratio_clip", "exact_target"):
            with self.subTest(mode=mode):
                _, st = keystone_flash_3way_autoboost(
                    o_grid,
                    lse_k_grid,
                    o_grid,
                    lse_c_grid,
                    o_grid,
                    lse_r_grid,
                    mode=mode,
                    psi_target=0.95,
                    eps_carry=eps_carry,
                    tau_gate=0.05,
                    b_cap=20.0,
                    return_stats=True,
                )
                self.assertEqual(st["max_clamp_floor_violation"], 0.0)
                floor_req = np.minimum(st["p_c"], eps_carry)
                self.assertTrue(np.all(st["p_c_prime"] >= floor_req - 1e-6))
                self.assertLessEqual(st["max_pie_err"], 1e-6)


# ---------------------------------------------------------------------------
# 3. Bayram Per-Query-Head Exclusion Mask (1D [H_q] & 2D [L, H_q], GQA 8:1)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9BayramHeadExemptMask(unittest.TestCase):
    def test_bayram_exact_zero_diff_gqa_8to1_numpy(self) -> None:
        """GQA 8:1 (H_q=16, H_kv=2): exempt heads have bit-exact 0.0 diff; active siblings in same KV group boost."""
        rng = np.random.default_rng(77)
        b, h_q, h_kv, q_len, d = 2, 16, 2, 4, 32
        nk, nc, nr = 12, 36, 10
        scale = 1.0 / math.sqrt(d)

        q = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        k_k = rng.standard_normal((b, h_kv, nk, d), dtype=np.float32)
        v_k = rng.standard_normal((b, h_kv, nk, d), dtype=np.float32)
        k_c = rng.standard_normal((b, h_kv, nc, d), dtype=np.float32)
        v_c = rng.standard_normal((b, h_kv, nc, d), dtype=np.float32)
        k_r = rng.standard_normal((b, h_kv, nr, d), dtype=np.float32)
        v_r = rng.standard_normal((b, h_kv, nr, d), dtype=np.float32)

        o_k, lse_k = _slice_attention_np(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_np(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_np(q, k_r, v_r, scale)

        # Mix exempt and active heads inside BOTH KV groups [0..7] and [8..15]!
        exempt_1d = np.array(
            [True, False, True, False, False, True, False, False, False, True, False, False, True, False, False, True],
            dtype=bool,
        )
        o_van = keystone_flash_decode_combine_3way(o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=1.0)

        for mode, vk in (("gated_autoboost", 1.0), ("ratio_clip", 1.0), ("static", 1.0), ("gated_autoboost", 2.5)):
            with self.subTest(mode=mode, v_scale_k=vk):
                o_ab, st = keystone_flash_3way_autoboost(
                    o_k,
                    lse_k,
                    o_c,
                    lse_c,
                    o_r,
                    lse_r,
                    mode=mode,
                    balance=2.5,
                    head_exempt_mask=exempt_1d,
                    v_scale_k=vk,
                    return_stats=True,
                )
                o_dense, _, _ = _dense_autoboost_reference_np(
                    q,
                    k_k,
                    v_k,
                    k_c,
                    v_c,
                    k_r,
                    v_r,
                    scale=scale,
                    mode=mode,
                    balance=2.5,
                    head_exempt_mask=exempt_1d,
                    v_scale_k=vk,
                )
                # Bit-exact 0.0 diff vs vanilla on EVERY exempt query head
                self.assertEqual(float(np.max(np.abs(o_ab[:, exempt_1d] - o_van[:, exempt_1d]))), 0.0)
                self.assertTrue(np.all(st["b_eff"][:, exempt_1d] == 1.0))
                self.assertTrue(np.all(st["v_k_eff"][:, exempt_1d] == 1.0))
                # Non-exempt sibling heads in the same KV groups DO change & match dense reference
                self.assertGreater(float(np.max(np.abs(o_ab[:, ~exempt_1d] - o_van[:, ~exempt_1d]))), 1e-4)
                self.assertLess(float(np.max(np.abs(o_ab - o_dense))), 1e-6)
                self.assertLessEqual(st["max_pie_err"], 1e-6)

        # 2D [L, H_q] mask with layer_idx selection
        mask_2d = np.zeros((4, h_q), dtype=bool)
        mask_2d[2] = exempt_1d
        o_l2 = keystone_flash_3way_autoboost(
            o_k, lse_k, o_c, lse_c, o_r, lse_r, head_exempt_mask=mask_2d, layer_idx=2
        )
        o_1d = keystone_flash_3way_autoboost(
            o_k, lse_k, o_c, lse_c, o_r, lse_r, head_exempt_mask=exempt_1d
        )
        self.assertEqual(float(np.max(np.abs(o_l2 - o_1d))), 0.0)

        # 2D [L, H_q] mask broadcast directly across [L, H_q, Q, D] tensors (no layer_idx needed)
        o_k_l = np.stack([o_k[0]] * 4, axis=0)  # [L=4, H_q=16, Q, D]
        lse_k_l = np.stack([lse_k[0]] * 4, axis=0)
        o_c_l = np.stack([o_c[0]] * 4, axis=0)
        lse_c_l = np.stack([lse_c[0]] * 4, axis=0)
        o_r_l = np.stack([o_r[0]] * 4, axis=0)
        lse_r_l = np.stack([lse_r[0]] * 4, axis=0)
        o_van_l = keystone_flash_decode_combine_3way(o_k_l, lse_k_l, o_c_l, lse_c_l, o_r_l, lse_r_l, balance=1.0)
        o_all_l, st_l = keystone_flash_3way_autoboost(
            o_k_l, lse_k_l, o_c_l, lse_c_l, o_r_l, lse_r_l, head_exempt_mask=mask_2d, return_stats=True
        )
        self.assertEqual(float(np.max(np.abs(o_all_l[2, exempt_1d] - o_van_l[2, exempt_1d]))), 0.0)
        self.assertTrue(np.all(st_l["b_eff"][2, exempt_1d] == 1.0))
        self.assertTrue(np.all(st_l["b_eff"][0] > 1.0))  # layer 0 has no exempt heads


# ---------------------------------------------------------------------------
# 4. PRISM-Delta V-Only Anchor Steering (v_scale_k)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9PrismVAnchorSteer(unittest.TestCase):
    def test_prism_v_equivalence_and_zero_routing_perturbation(self) -> None:
        rng = np.random.default_rng(31415)
        b, h_q, q_len, d = 2, 8, 6, 32
        nk, nc, nr = 14, 40, 18
        scale = 1.0 / math.sqrt(d)

        q = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        k_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        v_k = rng.standard_normal((b, h_q, nk, d), dtype=np.float32)
        k_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        v_c = rng.standard_normal((b, h_q, nc, d), dtype=np.float32)
        k_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)
        v_r = rng.standard_normal((b, h_q, nr, d), dtype=np.float32)

        o_k, lse_k = _slice_attention_np(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_np(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_np(q, k_r, v_r, scale)

        # Pure PRISM-V (psi_target=0.0 or mode="static", balance=1.0, v_scale_k=2.5)
        for v_scale in (1.0, 1.8, 2.5):
            with self.subTest(v_scale_k=v_scale):
                # Dense reference with V_k literally scaled by v_scale_k (zero softmax change!)
                o_dense_v, probs_raw, probs_rw = _dense_autoboost_reference_np(
                    q, k_k, v_k, k_c, v_c, k_r, v_r, scale=scale, mode="static", balance=1.0, v_scale_k=v_scale
                )
                # Softmax probabilities must be bit-identical to unperturbed vanilla
                self.assertEqual(float(np.max(np.abs(probs_rw - probs_raw))), 0.0)

                o_pv, st_pv = keystone_flash_3way_autoboost(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r,
                    mode="gated_autoboost", psi_target=0.0, v_scale_k=v_scale, return_stats=True,
                )
                self.assertLess(float(np.max(np.abs(o_pv - o_dense_v))), 1e-6)
                self.assertEqual(float(np.max(np.abs(st_pv["p_k_prime"] - st_pv["p_k"]))), 0.0)
                self.assertEqual(float(np.max(np.abs(st_pv["p_c_prime"] - st_pv["p_c"]))), 0.0)
                self.assertEqual(float(np.max(np.abs(st_pv["p_r_prime"] - st_pv["p_r"]))), 0.0)

                # Also verify backward-compatible keystone_flash_decode_combine_3way(..., v_scale_k=...)
                o_3w = keystone_flash_decode_combine_3way(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=1.0, v_scale_k=v_scale
                )
                self.assertEqual(float(np.max(np.abs(o_3w - o_pv))), 0.0)

        # Invalid v_scale_k (< 1.0) rejected
        with self.assertRaises(ValueError):
            keystone_flash_3way_autoboost(o_k, lse_k, o_c, lse_c, o_r, lse_r, v_scale_k=0.5)

    def test_pure_python_autoboost_and_prism_v_fallback(self) -> None:
        out_van = _autoboost_3way_pure_python(
            [1.0, 0.0], 1.0, [0.0, 1.0], 2.0, [0.5, 0.5], 0.5,
            mode="gated_autoboost", balance=1.0, psi=0.0, eps_c=0.05, tau=0.05, cap=5.0, dlt=1e-6,
            v_scale_k=1.0, head_exempt=False, eps=1e-12, return_stats=False,
        )
        out_exempt, st_ex = _autoboost_3way_pure_python(
            [1.0, 0.0], 1.0, [0.0, 1.0], 2.0, [0.5, 0.5], 0.5,
            mode="gated_autoboost", balance=1.0, psi=0.80, eps_c=0.05, tau=0.05, cap=5.0, dlt=1e-6,
            v_scale_k=2.5, head_exempt=True, eps=1e-12, return_stats=True,
        )
        self.assertEqual(out_exempt, out_van)
        self.assertEqual(st_ex["b_eff"], 1.0)
        self.assertEqual(st_ex["v_k_eff"], 1.0)

        out_active, st_act = _autoboost_3way_pure_python(
            [1.0, 0.0], 1.0, [0.0, 1.0], 2.0, [0.5, 0.5], 0.5,
            mode="gated_autoboost", balance=1.0, psi=0.80, eps_c=0.05, tau=0.05, cap=5.0, dlt=1e-6,
            v_scale_k=1.0, head_exempt=False, eps=1e-12, return_stats=True,
        )
        self.assertGreater(st_act["b_eff"], 1.5)
        self.assertLessEqual(st_act["max_pie_err"], 1e-12)
        self.assertEqual(st_act["max_clamp_floor_violation"], 0.0)
        self.assertGreater(out_active[0], out_van[0])


# ---------------------------------------------------------------------------
# 5. Optional PyTorch Path Parity (FP32 & BF16, CPU-Only)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9TorchPathParity(unittest.TestCase):
    def test_torch_numpy_parity_autoboost_bayram_and_prism_v(self) -> None:
        rng = np.random.default_rng(555)
        b, h_q, q_len, d = 2, 16, 4, 32
        o_k_np = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        o_c_np = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        o_r_np = rng.standard_normal((b, h_q, q_len, d), dtype=np.float32)
        lse_k_np = rng.standard_normal((b, h_q, q_len), dtype=np.float32) - 1.0
        lse_c_np = rng.standard_normal((b, h_q, q_len), dtype=np.float32) + 0.8
        lse_r_np = rng.standard_normal((b, h_q, q_len), dtype=np.float32) - 0.5
        exempt_np = np.array([i % 4 == 0 for i in range(h_q)], dtype=bool)

        o_k_t = torch.from_numpy(o_k_np)
        o_c_t = torch.from_numpy(o_c_np)
        o_r_t = torch.from_numpy(o_r_np)
        lse_k_t = torch.from_numpy(lse_k_np)
        lse_c_t = torch.from_numpy(lse_c_np)
        lse_r_t = torch.from_numpy(lse_r_np)
        exempt_t = torch.from_numpy(exempt_np)

        o_van_t = keystone_flash_decode_combine_3way(o_k_t, lse_k_t, o_c_t, lse_c_t, o_r_t, lse_r_t, balance=1.0)

        # Exact 0.0 bypass at psi_target == 0.0
        o_bp_t = keystone_flash_3way_autoboost(o_k_t, lse_k_t, o_c_t, lse_c_t, o_r_t, lse_r_t, psi_target=0.0)
        self.assertEqual(float((o_bp_t - o_van_t).abs().max().item()), 0.0)

        # Gated AutoBoost + Bayram + PRISM-V parity between Torch and NumPy
        o_np, st_np = keystone_flash_3way_autoboost(
            o_k_np, lse_k_np, o_c_np, lse_c_np, o_r_np, lse_r_np,
            head_exempt_mask=exempt_np, v_scale_k=2.0, return_stats=True,
        )
        o_t, st_t = keystone_flash_3way_autoboost(
            o_k_t, lse_k_t, o_c_t, lse_c_t, o_r_t, lse_r_t,
            head_exempt_mask=exempt_t, v_scale_k=2.0, return_stats=True,
        )
        self.assertEqual(o_t.dtype, torch.float32)
        self.assertLess(float(np.max(np.abs(o_t.numpy() - o_np))), 1e-6)
        self.assertLessEqual(st_t["max_pie_err"], 1e-6)
        self.assertEqual(st_t["max_clamp_floor_violation"], 0.0)
        # Bit-exact 0.0 diff on Bayram-exempt query heads in PyTorch
        self.assertEqual(float((o_t[:, exempt_t] - o_van_t[:, exempt_t]).abs().max().item()), 0.0)

        # BF16 dtype preservation + exact 0.0 on exempt heads
        o_van_bf16 = keystone_flash_decode_combine_3way(
            o_k_t.bfloat16(), lse_k_t, o_c_t.bfloat16(), lse_c_t, o_r_t.bfloat16(), lse_r_t, balance=1.0
        )
        o_bf16 = keystone_flash_3way_autoboost(
            o_k_t.bfloat16(), lse_k_t, o_c_t.bfloat16(), lse_c_t, o_r_t.bfloat16(), lse_r_t,
            head_exempt_mask=exempt_t, v_scale_k=2.5,
        )
        self.assertEqual(o_bf16.dtype, torch.bfloat16)
        self.assertEqual(float((o_bf16[:, exempt_t] - o_van_bf16[:, exempt_t]).abs().max().item()), 0.0)

        # compute_relevance_gated_boost directly on Torch tensors
        pk_t = torch.tensor([0.002, 0.20], dtype=torch.float32)
        s_t = torch.tensor([0.802, 0.90], dtype=torch.float32)
        b_t = compute_relevance_gated_boost(pk_t, s_t)
        self.assertTrue(torch.is_tensor(b_t))
        self.assertLess(float(b_t[0].item()), 1.20)
        self.assertGreater(float(b_t[1].item()), 3.35)


# ---------------------------------------------------------------------------
# 6. BOS Token-0 / KVD_SYSTEM_PRIMER Strict Sink Isolation Guard
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestA9BosInRestSliceGuard(unittest.TestCase):
    def test_valid_qwen4_prefix_layout_passes(self) -> None:
        # Exact A9 Part 3 layout: R_sink=[0, 53), K_lex=[53, 37485), C_code=[37485, 45677)
        assert_bos_in_rest_slice(
            k_spans=[(53, 37485)],
            r_spans=[(0, 53)],
            c_spans=[(37485, 45677)],
            primer_len=53,
        )
        # Split R spans covering [0, 53) contiguously
        assert_bos_in_rest_slice(
            k_spans=[(53, 1000)],
            r_spans=[(0, 1), (1, 53), (45677, 45700)],
            primer_len=53,
        )
        # Default primer_len=1 protects BOS token 0 alone
        assert_bos_in_rest_slice(k_spans=[(1, 512)], r_spans=[(0, 1)])
        # Boolean mask layout
        k_mask = np.array([False, False, True, True, False], dtype=bool)
        r_mask = np.array([True, True, False, False, True], dtype=bool)
        assert_bos_in_rest_slice(k_mask, r_spans=r_mask, primer_len=2)

    def test_bos_or_primer_in_k_or_c_raises(self) -> None:
        # Token 0 in K (list of spans)
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([(0, 1024)])
        # Single span tuple convenience
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice((0, 512))
        # KVD_SYSTEM_PRIMER [0, 53) partially overlapped by K=[10, 500)
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([(10, 500)], primer_len=53)
        # Primer placed in C instead of R
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([(53, 1000)], c_spans=[(0, 53)], primer_len=53)
        # R fails to cover token 0 / full primer
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([(53, 1000)], r_spans=[(1, 53)], primer_len=53)
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([(53, 1000)], r_spans=[(0, 20)], primer_len=53)
        # Boolean mask with BOS in K
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice(np.array([True, False, False], dtype=bool))
        # Token index list containing 0
        with self.assertRaises(ValueError):
            assert_bos_in_rest_slice([0, 5, 10])
        # Forbidden logical slice names
        for bad_name in ("KVD_SYSTEM_PRIMER", "system_primer", "bos", "sink"):
            with self.subTest(k_slice_name=bad_name):
                with self.assertRaises(ValueError):
                    assert_bos_in_rest_slice(k_slice_name=bad_name)


# ---------------------------------------------------------------------------
# 7. Updated recommend_keystone_policy() & KeystoneKVBConfig A9 Defaults
# ---------------------------------------------------------------------------

class TestA9PolicyRecommenderAndConfig(unittest.TestCase):
    def test_recommend_keystone_policy_w3c_and_a9_defaults(self) -> None:
        for tmode in ("multi_brick_anchor", "split_brick", "a9_prod", "gated_autoboost", "verbatim_lexicon"):
            with self.subTest(task_mode=tmode):
                cfg = recommend_keystone_policy("qwen4", k_bricks=8, task_mode=tmode)
                self.assertEqual(cfg.mode, DEFAULT_AUTOBOOST_MODE)
                self.assertEqual(cfg.gdn_damping_gamma, DEFAULT_W3C_A9_GDN_GAMMA)
                self.assertEqual(cfg.psi_target, DEFAULT_AUTOBOOST_PSI_TARGET)
                self.assertEqual(cfg.tau_gate, DEFAULT_AUTOBOOST_TAU_GATE)
                self.assertEqual(cfg.eps_carry, DEFAULT_AUTOBOOST_EPS_CARRY)
                self.assertEqual(cfg.b_cap, DEFAULT_AUTOBOOST_B_CAP)
                self.assertEqual(cfg.v_scale_k, DEFAULT_PRISM_V_SCALE_K)
                self.assertEqual(cfg.target_layers, default_full_attention_layers("qwen4"))
                self.assertFalse(cfg.is_identity)

        # PRISM-V task mode (A9 Table 38 V-only winner)
        cfg_pv = recommend_keystone_policy("qwen4", k_bricks=8, task_mode="prism_v")
        self.assertEqual(cfg_pv.mode, "static")
        self.assertEqual(cfg_pv.balance, 1.0)
        self.assertEqual(cfg_pv.v_scale_k, 2.5)
        self.assertEqual(cfg_pv.gdn_damping_gamma, 0.50)
        self.assertFalse(cfg_pv.is_keystone_bypass)
        self.assertFalse(cfg_pv.is_identity)

        # General K <= 4 remains exact bit-identical bypass
        cfg_small = recommend_keystone_policy("qwen4", k_bricks=4, task_mode="general")
        self.assertEqual(cfg_small.mode, "static")
        self.assertEqual(cfg_small.balance, 1.0)
        self.assertEqual(cfg_small.gdn_damping_gamma, 1.0)
        self.assertTrue(cfg_small.is_identity)

        # General K >= 8 uses gated_autoboost defaults while preserving backward-compatible balance/gamma
        cfg_large = recommend_keystone_policy("qwen4", k_bricks=8, task_mode="general")
        self.assertEqual(cfg_large.mode, "gated_autoboost")
        self.assertEqual(cfg_large.balance, 2.0)
        self.assertEqual(cfg_large.psi_target, 0.80)
        self.assertEqual(cfg_large.tau_gate, 0.05)
        self.assertEqual(cfg_large.eps_carry, 0.05)
        self.assertEqual(cfg_large.b_cap, 5.0)
        self.assertEqual(cfg_large.gdn_damping_gamma, 1.0)

    def test_config_a9_fields_validation_and_roundtrip(self) -> None:
        mask_2d = [[True, False, False, True], [False, True, False, False]]
        cfg = KeystoneKVBConfig(
            balance=2.0,
            mode="gated_boost",  # alias canonicalizes to "gated_autoboost"
            psi_target=0.80,
            eps_carry=0.05,
            tau_gate=0.05,
            b_cap=5.0,
            v_scale_k=1.8,
            gdn_damping_gamma=0.50,
            head_exempt_mask=mask_2d,
            target_layers=(3, 7),
        )
        self.assertEqual(cfg.mode, "gated_autoboost")
        self.assertEqual(cfg.head_exempt_mask, ((True, False, False, True), (False, True, False, False)))
        rebuilt = KeystoneKVBConfig.from_dict(cfg.to_dict())
        self.assertEqual(rebuilt, cfg)

        # Legacy dict without A9 keys roundtrips cleanly with backward-compatible defaults
        legacy = KeystoneKVBConfig.from_dict({"balance": 2.0, "anchor_slice_name": "issue_spec"})
        self.assertEqual(legacy, KeystoneKVBConfig(balance=2.0, anchor_slice_name="issue_spec"))

        # Bypass check for gated_autoboost with psi_target == 0.0
        cfg_bp = KeystoneKVBConfig(mode="gated_autoboost", psi_target=0.0, v_scale_k=1.0, gdn_damping_gamma=1.0)
        self.assertTrue(cfg_bp.is_keystone_bypass)
        self.assertTrue(cfg_bp.is_identity)

        # Validation rejects invalid A9 parameters
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(mode="unknown_mode")
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(psi_target=1.5)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(eps_carry=-0.01)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(tau_gate=-0.1)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(b_cap=0.5)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(v_scale_k=0.9)


if __name__ == "__main__":
    unittest.main()
