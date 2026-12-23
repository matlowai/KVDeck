"""Comprehensive CPU-only unit & integration tests for Keystone-KVB FlashDecoding & GDN Damping.

Covers:
  1. Zero eager ``torch`` import when importing ``kvlink.keystone_kvb``, ``kvlink``,
     ``kvlink.studio``, ``kvlink.studio.auto_router``, and ``kvlink.os_core.kvdeckd``.
  2. Dense O(N^2) reference vs 3-way O(N) FlashDecoding (O, lse) algebraic equivalence
     across ``b in {1.0, 1.5, 2.5, 4.0}`` (``max_abs_diff < 1e-6`` FP32) on both
     PyTorch tensors and NumPy arrays.
  3. Bit-for-bit identity at ``b == 1.0`` (``max_abs_diff == 0.0`` vs vanilla attention).
  4. Exact self-gating when ``p_K -> 0`` (non-anchor retrieval head untouched).
  5. Exact pie-preservation invariant (``sum_{i in mounted} p_i' == S`` and
     ``p_rest' == p_rest``) for 3-way and M-tier (``soul + lexicon + carried``) reductions.
  6. Extreme log-sum-exp numerical stability (``-inf`` empty slices, NaN-in-empty-O
     isolation, large logits ``+/-80``).
  7. ``apply_gdn_damping`` + ``recommend_keystone_policy`` + ``KeystoneKVBConfig``.
  8. Backward-compatible wiring in ``AutoRouterV2`` (``MountDecision`` / ``IngestPlan`` /
     ``AutoRouteResult``) and ``kvdeckd`` (``/v1/kvdeck/mount``, ``/v1/kvdeck/status``,
     ``/v1/kvdeck/bridge``, proxy payload forwarding).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request
from typing import Any, Optional

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from kvlink import (
    KeystoneKVBConfig,
    apply_gdn_damping,
    default_full_attention_layers,
    keystone_flash_decode_combine_3way,
    keystone_flash_decode_combine_multitier,
    recommend_keystone_policy,
)
from kvlink.keystone_kvb import _combine_3way_pure_python
from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio import (
    AutoRouterV2,
    BackendCapability,
    BackendTier,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    MountDecision,
    SUPER_SCOUT_TOKEN_THRESHOLD,
)

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Dense O(N^2) Reference Attention Helpers
# ---------------------------------------------------------------------------

def _slice_attention_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact partial (O_s, lse_s) for one KV slice in NumPy."""
    logits = np.matmul(q, np.swapaxes(k, -1, -2)) * scale  # [..., Q, N_s]
    m = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - m)
    sum_e = np.sum(exp_l, axis=-1, keepdims=True)
    lse = (m + np.log(sum_e))[..., 0]  # [..., Q]
    probs = exp_l / sum_e
    out = np.matmul(probs, v)  # [..., Q, D]
    return out, lse


def _dense_keystone_reference_np(
    q: np.ndarray,
    k_k: np.ndarray,
    v_k: np.ndarray,
    k_c: np.ndarray,
    v_c: np.ndarray,
    k_r: np.ndarray,
    v_r: np.ndarray,
    *,
    balance: float,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N^2) dense softmax + pie-preserving Keystone reweighting in NumPy."""
    nk, nc, nr = k_k.shape[-2], k_c.shape[-2], k_r.shape[-2]
    k_all = np.concatenate([k_k, k_c, k_r], axis=-2)
    v_all = np.concatenate([v_k, v_c, v_r], axis=-2)

    logits = np.matmul(q, np.swapaxes(k_all, -1, -2)) * scale
    m = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - m)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    if balance == 1.0:
        return np.matmul(probs, v_all), probs

    p_k = np.sum(probs[..., :nk], axis=-1, keepdims=True)
    p_c = np.sum(probs[..., nk : nk + nc], axis=-1, keepdims=True)
    s_pie = p_k + p_c
    denom = balance * p_k + p_c
    denom_safe = np.where(denom > 0, denom, 1.0)
    alpha_k = np.where(denom > 0, (balance * s_pie) / denom_safe, 1.0)
    alpha_c = np.where(denom > 0, s_pie / denom_safe, 1.0)

    probs_rw = probs.copy()
    probs_rw[..., :nk] *= alpha_k
    probs_rw[..., nk : nk + nc] *= alpha_c
    # Rest [nk + nc : nk + nc + nr] untouched
    return np.matmul(probs_rw, v_all), probs_rw


def _slice_attention_torch(q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor", scale: float) -> tuple["torch.Tensor", "torch.Tensor"]:
    logits = torch.matmul(q, k.transpose(-1, -2)) * scale
    lse = torch.logsumexp(logits, dim=-1)  # [..., Q]
    probs = torch.softmax(logits, dim=-1)
    out = torch.matmul(probs, v)
    return out, lse


def _dense_keystone_reference_torch(
    q: "torch.Tensor",
    k_k: "torch.Tensor",
    v_k: "torch.Tensor",
    k_c: "torch.Tensor",
    v_c: "torch.Tensor",
    k_r: "torch.Tensor",
    v_r: "torch.Tensor",
    *,
    balance: float,
    scale: float,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    nk, nc = k_k.shape[-2], k_c.shape[-2]
    k_all = torch.cat([k_k, k_c, k_r], dim=-2)
    v_all = torch.cat([v_k, v_c, v_r], dim=-2)
    logits = torch.matmul(q, k_all.transpose(-1, -2)) * scale
    probs = torch.softmax(logits, dim=-1)

    if balance == 1.0:
        return torch.matmul(probs, v_all), probs

    p_k = probs[..., :nk].sum(dim=-1, keepdim=True)
    p_c = probs[..., nk : nk + nc].sum(dim=-1, keepdim=True)
    s_pie = p_k + p_c
    denom = balance * p_k + p_c
    denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))
    alpha_k = torch.where(denom > 0, (balance * s_pie) / denom_safe, torch.ones_like(denom))
    alpha_c = torch.where(denom > 0, s_pie / denom_safe, torch.ones_like(denom))

    probs_rw = probs.clone()
    probs_rw[..., :nk] = probs_rw[..., :nk] * alpha_k
    probs_rw[..., nk : nk + nc] = probs_rw[..., nk : nk + nc] * alpha_c
    return torch.matmul(probs_rw, v_all), probs_rw


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(body) if body.strip().startswith("{") else {"raw": body}


class _InMemoryKVAdapter:
    name = "helios"
    default_model = "qwen4-35b-a3b"

    def __init__(self, base_url: str = "http://127.0.0.1:18091") -> None:
        self.base_url = base_url
        self._counter = 0

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.KV_NATIVE,
            adapter_name=self.name,
            native_kv_bricks=True,
            supports_kv_offload=True,
            supports_cuda_gdn_ortho=True,
            supports_inline_brick_ids=True,
            supports_prefix_cache_control=True,
            supports_native_tool_calls=True,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "supports_kv_offload": True,
            "is_thinking_model": True,
            "default_max_tokens": DEFAULT_THINKING_MAX_TOKENS,
            "min_max_tokens": MIN_THINKING_MAX_TOKENS,
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Any = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        del system_prompt, primer_text, model_id
        self._counter += 1
        return {
            "helios_brick_id": f"mem_{self._counter}_{brick_id}",
            "tokens": max(64, len(body_text) // 4),
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        return {"ok": True, "evicted": [brick_id]}

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        *,
        keystone_balance: float = 1.0,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "brick_ids": list(brick_ids),
            "compose_mode": compose_mode,
            "gamma": gamma,
            "keystone_balance": keystone_balance,
            "keystone_anchor_brick": keystone_anchor_brick,
            "gdn_damping_gamma": gdn_damping_gamma,
            "total_tokens": 128 * len(brick_ids),
        }


# ---------------------------------------------------------------------------
# 1. Import Hygiene & Config Tests
# ---------------------------------------------------------------------------

class TestKeystoneImportAndConfig(unittest.TestCase):
    def test_zero_eager_torch_import(self) -> None:
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys; "
            "import kvlink, kvlink.keystone_kvb, kvlink.studio, kvlink.studio.auto_router, "
            "kvlink.os_core.kvdeckd; "
            "assert 'torch' not in sys.modules, 'torch must not be imported eagerly'"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")

    def test_config_defaults_and_roundtrip(self) -> None:
        cfg = KeystoneKVBConfig()
        self.assertEqual(cfg.balance, 1.0)
        self.assertEqual(cfg.anchor_slice_name, "anchor")
        self.assertIsNone(cfg.tier_weights)
        self.assertEqual(cfg.gdn_damping_gamma, 1.0)
        self.assertIsNone(cfg.target_layers)
        self.assertTrue(cfg.is_identity)

        custom = KeystoneKVBConfig(
            balance=2.5,
            anchor_slice_name="soul",
            tier_weights={"soul": 2.5, "lexicon": 2.0, "carried": 1.0},
            gdn_damping_gamma=0.5,
            target_layers=(3, 7, 11),
        )
        self.assertFalse(custom.is_identity)
        rebuilt = KeystoneKVBConfig.from_dict(custom.to_dict())
        self.assertEqual(rebuilt, custom)

    def test_config_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(balance=0.5)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(balance=float("nan"))
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(gdn_damping_gamma=-0.1)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(gdn_damping_gamma=1.01)
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(tier_weights={"soul": -1.0})
        with self.assertRaises(ValueError):
            KeystoneKVBConfig(target_layers=(-1, 3))


# ---------------------------------------------------------------------------
# 2. Dense O(N^2) vs O(N) 3-Way FlashDecoding Equivalence & Invariants
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestKeystoneFlashDecode3Way(unittest.TestCase):
    def test_dense_vs_flash_decode_equivalence_numpy_fp32(self) -> None:
        rng = np.random.default_rng(42)
        b, h, q_len, d = 2, 4, 5, 32
        nk, nc, nr = 17, 43, 21
        scale = 1.0 / math.sqrt(d)

        q = rng.standard_normal((b, h, q_len, d), dtype=np.float32)
        k_k = rng.standard_normal((b, h, nk, d), dtype=np.float32)
        v_k = rng.standard_normal((b, h, nk, d), dtype=np.float32)
        k_c = rng.standard_normal((b, h, nc, d), dtype=np.float32)
        v_c = rng.standard_normal((b, h, nc, d), dtype=np.float32)
        k_r = rng.standard_normal((b, h, nr, d), dtype=np.float32)
        v_r = rng.standard_normal((b, h, nr, d), dtype=np.float32)

        o_k, lse_k = _slice_attention_np(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_np(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_np(q, k_r, v_r, scale)

        for bal in (1.0, 1.5, 2.5, 4.0):
            with self.subTest(balance=bal):
                o_dense, probs_rw = _dense_keystone_reference_np(
                    q, k_k, v_k, k_c, v_c, k_r, v_r, balance=bal, scale=scale
                )
                o_flash, stats = keystone_flash_decode_combine_3way(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=bal, return_stats=True
                )
                self.assertEqual(o_flash.dtype, np.float32)
                max_diff = float(np.max(np.abs(o_flash - o_dense)))
                self.assertLess(max_diff, 1e-6, f"balance={bal} max_diff={max_diff}")

                # Pie preservation: p_K' + p_C' == S and p_R' == p_R
                self.assertLess(float(np.max(np.abs(stats["pie_S_prime"] - stats["pie_S"]))), 1e-6)
                self.assertEqual(float(np.max(np.abs(stats["p_r_prime"] - stats["p_r"]))), 0.0)
                # Matches dense probabilities
                dense_pk = np.sum(probs_rw[..., :nk], axis=-1)
                dense_pc = np.sum(probs_rw[..., nk : nk + nc], axis=-1)
                dense_pr = np.sum(probs_rw[..., nk + nc :], axis=-1)
                self.assertLess(float(np.max(np.abs(stats["p_k_prime"] - dense_pk))), 1e-6)
                self.assertLess(float(np.max(np.abs(stats["p_c_prime"] - dense_pc))), 1e-6)
                self.assertLess(float(np.max(np.abs(stats["p_r_prime"] - dense_pr))), 1e-6)

                # Also verify [..., 1] LSE trailing-singleton layout matches identically
                o_flash_1 = keystone_flash_decode_combine_3way(
                    o_k, lse_k[..., None], o_c, lse_c[..., None], o_r, lse_r[..., None], balance=bal
                )
                self.assertEqual(float(np.max(np.abs(o_flash_1 - o_flash))), 0.0)

    def test_bit_identical_bypass_at_balance_1_numpy(self) -> None:
        rng = np.random.default_rng(7)
        o_k = rng.standard_normal((2, 4, 3, 16), dtype=np.float32)
        o_c = rng.standard_normal((2, 4, 3, 16), dtype=np.float32)
        o_r = rng.standard_normal((2, 4, 3, 16), dtype=np.float32)
        lse_k = rng.standard_normal((2, 4, 3), dtype=np.float32)
        lse_c = rng.standard_normal((2, 4, 3), dtype=np.float32)
        lse_r = rng.standard_normal((2, 4, 3), dtype=np.float32)

        # Vanilla 3-way FlashDecoding reference
        m = np.maximum(np.maximum(lse_k, lse_c), lse_r)[..., None]
        z_k = np.exp(lse_k[..., None] - m)
        z_c = np.exp(lse_c[..., None] - m)
        z_r = np.exp(lse_r[..., None] - m)
        o_vanilla = (z_k * o_k + z_c * o_c + z_r * o_r) / (z_k + z_c + z_r)

        o_ks, stats = keystone_flash_decode_combine_3way(
            o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=1.0, return_stats=True
        )
        self.assertEqual(float(np.max(np.abs(o_ks - o_vanilla))), 0.0)
        self.assertTrue(np.all(stats["alpha_k"] == 1.0))
        self.assertTrue(np.all(stats["alpha_c"] == 1.0))

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_dense_vs_flash_decode_equivalence_torch_fp32_and_bf16(self) -> None:
        gen = torch.Generator().manual_seed(123)
        b, h, q_len, d = 2, 4, 6, 32
        nk, nc, nr = 19, 37, 15
        scale = 1.0 / math.sqrt(d)

        q = torch.randn((b, h, q_len, d), generator=gen, dtype=torch.float32)
        k_k = torch.randn((b, h, nk, d), generator=gen, dtype=torch.float32)
        v_k = torch.randn((b, h, nk, d), generator=gen, dtype=torch.float32)
        k_c = torch.randn((b, h, nc, d), generator=gen, dtype=torch.float32)
        v_c = torch.randn((b, h, nc, d), generator=gen, dtype=torch.float32)
        k_r = torch.randn((b, h, nr, d), generator=gen, dtype=torch.float32)
        v_r = torch.randn((b, h, nr, d), generator=gen, dtype=torch.float32)

        o_k, lse_k = _slice_attention_torch(q, k_k, v_k, scale)
        o_c, lse_c = _slice_attention_torch(q, k_c, v_c, scale)
        o_r, lse_r = _slice_attention_torch(q, k_r, v_r, scale)

        for bal in (1.0, 1.5, 2.5, 4.0):
            with self.subTest(balance=bal):
                o_dense, _ = _dense_keystone_reference_torch(
                    q, k_k, v_k, k_c, v_c, k_r, v_r, balance=bal, scale=scale
                )
                o_flash, stats = keystone_flash_decode_combine_3way(
                    o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=bal, return_stats=True
                )
                self.assertEqual(o_flash.dtype, torch.float32)
                max_diff = float((o_flash - o_dense).abs().max().item())
                self.assertLess(max_diff, 1e-6, f"torch balance={bal} max_diff={max_diff}")
                self.assertLess(float((stats["pie_S_prime"] - stats["pie_S"]).abs().max().item()), 1e-6)
                self.assertEqual(float((stats["p_r_prime"] - stats["p_r"]).abs().max().item()), 0.0)

        # Bit-for-bit identity vs vanilla 3-way FlashDecoding in PyTorch at b == 1.0
        m = torch.maximum(torch.maximum(lse_k, lse_c), lse_r).unsqueeze(-1)
        zk = torch.exp(lse_k.unsqueeze(-1) - m)
        zc = torch.exp(lse_c.unsqueeze(-1) - m)
        zr = torch.exp(lse_r.unsqueeze(-1) - m)
        o_van = (zk * o_k + zc * o_c + zr * o_r) / (zk + zc + zr)
        o_b1 = keystone_flash_decode_combine_3way(o_k, lse_k, o_c, lse_c, o_r, lse_r, balance=1.0)
        self.assertEqual(float((o_b1 - o_van).abs().max().item()), 0.0)

        # BF16 dtype preservation
        o_bf16 = keystone_flash_decode_combine_3way(
            o_k.bfloat16(), lse_k, o_c.bfloat16(), lse_c, o_r.bfloat16(), lse_r, balance=2.0
        )
        self.assertEqual(o_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(o_bf16).all().item())

    def test_exact_self_gating_when_pk_approaches_zero(self) -> None:
        rng = np.random.default_rng(99)
        o_k = rng.standard_normal((4, 16), dtype=np.float32)
        o_c = rng.standard_normal((4, 16), dtype=np.float32)
        o_r = rng.standard_normal((4, 16), dtype=np.float32)
        lse_c = np.array([2.0, 3.5, 1.0, 4.0], dtype=np.float32)
        lse_r = np.array([1.5, 2.0, 2.5, 0.5], dtype=np.float32)

        # Exact p_K == 0 (lse_k = -inf): non-anchor retrieval head must be bit-identical to vanilla!
        lse_k_zero = np.full((4,), -np.inf, dtype=np.float32)
        o_van = keystone_flash_decode_combine_3way(o_k, lse_k_zero, o_c, lse_c, o_r, lse_r, balance=1.0)
        o_boost, stats = keystone_flash_decode_combine_3way(
            o_k, lse_k_zero, o_c, lse_c, o_r, lse_r, balance=4.0, return_stats=True
        )
        self.assertEqual(float(np.max(np.abs(o_boost - o_van))), 0.0)
        self.assertTrue(np.all(stats["alpha_c"] == 1.0))

        # Tiny p_K (~exp(-30) ~ 1e-13): output change is O(b * p_K) < 1e-10
        lse_k_tiny = lse_c - 30.0
        o_van_tiny = keystone_flash_decode_combine_3way(o_k, lse_k_tiny, o_c, lse_c, o_r, lse_r, balance=1.0)
        o_boost_tiny = keystone_flash_decode_combine_3way(o_k, lse_k_tiny, o_c, lse_c, o_r, lse_r, balance=4.0)
        self.assertLess(float(np.max(np.abs(o_boost_tiny - o_van_tiny))), 1e-6)

    def test_pure_python_stdlib_fallback(self) -> None:
        o_vec, stats = _combine_3way_pure_python(
            [1.0, 0.0], 2.0,
            [0.0, 1.0], 2.0,
            [0.5, 0.5], 2.0,
            balance=3.0,
            return_stats=True,
        )
        # z_k = z_c = z_r = 1 -> S = 2/3, p_r = 1/3
        # alpha_k = 3 * 2 / 4 = 1.5, alpha_c = 2 / 4 = 0.5
        # p_k' = 0.5, p_c' = 1/6, p_r' = 1/3 -> o = [0.5 + 1/6, 1/6 + 1/6] = [2/3, 1/3]
        self.assertAlmostEqual(stats["pie_S_prime"], stats["pie_S"], places=12)
        self.assertAlmostEqual(stats["p_r_prime"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(o_vec[0], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(o_vec[1], 1.0 / 3.0, places=12)


# ---------------------------------------------------------------------------
# 3. Generalized M-Tier Reduction & Extreme Numerical Stability
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestKeystoneMultiTierAndStability(unittest.TestCase):
    def test_multitier_soul_lexicon_carried_pie_preservation_numpy_and_torch(self) -> None:
        rng = np.random.default_rng(2026)
        shape = (2, 4, 3, 16)
        lse_shape = (2, 4, 3)

        o_soul = rng.standard_normal(shape, dtype=np.float32)
        o_lex = rng.standard_normal(shape, dtype=np.float32)
        o_car = rng.standard_normal(shape, dtype=np.float32)
        o_rest = rng.standard_normal(shape, dtype=np.float32)

        lse_soul = rng.standard_normal(lse_shape, dtype=np.float32)
        lse_lex = rng.standard_normal(lse_shape, dtype=np.float32) + 0.5
        lse_car = rng.standard_normal(lse_shape, dtype=np.float32) + 1.0
        lse_rest = rng.standard_normal(lse_shape, dtype=np.float32) + 0.2

        weights = [2.5, 2.0, 1.0]
        o_mt, stats = keystone_flash_decode_combine_multitier(
            [o_soul, o_lex, o_car],
            [lse_soul, lse_lex, lse_car],
            weights,
            rest_o=o_rest,
            rest_lse=lse_rest,
            return_stats=True,
        )
        # Exact pie preservation across all 3 mounted tiers + untouched rest
        self.assertLess(float(np.max(np.abs(stats["pie_S_prime"] - stats["pie_S"]))), 1e-6)
        self.assertEqual(float(np.max(np.abs(stats["p_rest_prime"] - stats["p_rest"]))), 0.0)

        # Check relative odds: (p_soul' / p_car') / (p_soul / p_car) == 2.5 / 1.0
        p0, p1, p2 = stats["p_tiers"]
        q0, q1, q2 = stats["p_tiers_prime"]
        ratio_soul_car = (q0 / q2) / (p0 / p2)
        ratio_lex_car = (q1 / q2) / (p1 / p2)
        self.assertLess(float(np.max(np.abs(ratio_soul_car - 2.5))), 1e-5)
        self.assertLess(float(np.max(np.abs(ratio_lex_car - 2.0))), 1e-5)

        # M=2 multi-tier must match 3-way exactly
        o_3way = keystone_flash_decode_combine_3way(
            o_soul, lse_soul, o_car, lse_car, o_rest, lse_rest, balance=2.5
        )
        o_mt2 = keystone_flash_decode_combine_multitier(
            [o_soul, o_car], [lse_soul, lse_car], [2.5, 1.0], rest_o=o_rest, rest_lse=lse_rest
        )
        self.assertLess(float(np.max(np.abs(o_mt2 - o_3way))), 1e-6)

        # Without rest (rest_o=None, rest_lse=None): mounted pie sums to 1.0
        _, stats_norest = keystone_flash_decode_combine_multitier(
            [o_soul, o_lex, o_car],
            [lse_soul, lse_lex, lse_car],
            weights,
            return_stats=True,
        )
        self.assertIsNone(stats_norest["p_rest"])
        self.assertLess(float(np.max(np.abs(stats_norest["pie_S_prime"] - 1.0))), 1e-6)

        if HAS_TORCH:
            o_mt_t, stats_t = keystone_flash_decode_combine_multitier(
                [torch.from_numpy(o_soul), torch.from_numpy(o_lex), torch.from_numpy(o_car)],
                [torch.from_numpy(lse_soul), torch.from_numpy(lse_lex), torch.from_numpy(lse_car)],
                weights,
                rest_o=torch.from_numpy(o_rest),
                rest_lse=torch.from_numpy(lse_rest),
                return_stats=True,
            )
            self.assertLess(float(np.max(np.abs(o_mt_t.numpy() - o_mt))), 1e-6)
            self.assertLess(float((stats_t["pie_S_prime"] - stats_t["pie_S"]).abs().max().item()), 1e-6)

    def test_extreme_lse_stability_neg_inf_and_large_logits(self) -> None:
        o_k = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        o_c = np.array([[5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
        o_r = np.array([[9.0, 10.0, 11.0, 12.0]], dtype=np.float32)
        o_nan = np.full_like(o_k, np.nan)
        neg_inf = np.array([-np.inf], dtype=np.float32)

        # 1. Empty K & C (denom == 0) with NaN in unused o_k, o_c -> exact o_r, zero NaN!
        out_r, st_r = keystone_flash_decode_combine_3way(
            o_nan, neg_inf, o_nan, neg_inf, o_r, np.array([3.0], dtype=np.float32), balance=2.5, return_stats=True
        )
        self.assertTrue(np.all(np.isfinite(out_r)))
        self.assertEqual(float(np.max(np.abs(out_r - o_r))), 0.0)
        self.assertEqual(float(st_r["alpha_k"][0]), 1.0)
        self.assertEqual(float(st_r["alpha_c"][0]), 1.0)

        # 2. All three slices empty (-inf) -> exact zeros, zero NaN!
        out_empty, st_empty = keystone_flash_decode_combine_3way(
            o_nan, neg_inf, o_nan, neg_inf, o_nan, neg_inf, balance=2.0, return_stats=True
        )
        self.assertTrue(np.all(out_empty == 0.0))
        self.assertTrue(math.isinf(float(st_empty["lse_total"][0])) and float(st_empty["lse_total"][0]) < 0)

        # 3. Extreme logits +/-80 (overflow/underflow stress)
        cases = [
            (80.0, 80.0, 80.0),
            (-80.0, -80.0, -80.0),
            (80.0, -80.0, -80.0),
            (-80.0, -80.0, 80.0),
            (80.0, 79.0, -80.0),
        ]
        for lk, lc, lr in cases:
            with self.subTest(lse=(lk, lc, lr)):
                out, st = keystone_flash_decode_combine_3way(
                    o_k,
                    np.array([lk], dtype=np.float32),
                    o_c,
                    np.array([lc], dtype=np.float32),
                    o_r,
                    np.array([lr], dtype=np.float32),
                    balance=2.5,
                    return_stats=True,
                )
                self.assertTrue(np.all(np.isfinite(out)))
                self.assertAlmostEqual(float(st["pie_S_prime"][0]), float(st["pie_S"][0]), places=5)

        if HAS_TORCH:
            out_t = keystone_flash_decode_combine_3way(
                torch.full((1, 4), float("nan")),
                torch.tensor([float("-inf")]),
                torch.full((1, 4), float("nan")),
                torch.tensor([float("-inf")]),
                torch.from_numpy(o_r),
                torch.tensor([80.0]),
                balance=3.0,
            )
            self.assertTrue(torch.isfinite(out_t).all().item())
            self.assertEqual(float((out_t - torch.from_numpy(o_r)).abs().max().item()), 0.0)


# ---------------------------------------------------------------------------
# 4. GDN Damping & Empirically Calibrated Policy Recommender
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestGdnDampingAndPolicyRecommender(unittest.TestCase):
    def test_apply_gdn_damping_numpy_and_dicts(self) -> None:
        arr = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
        state = {"rec_0": arr, "attn_3": None, "rec_1": arr * 2.0, "meta": "gdn"}

        # gamma == 1.0: exact no-op (same object returned!)
        self.assertIs(apply_gdn_damping(state, 1.0), state)
        self.assertIs(apply_gdn_damping(arr, 1.0), arr)

        # gamma == 0.5: damped lookup mode (out-of-place preserves original)
        damped = apply_gdn_damping(state, 0.5)
        self.assertIsNot(damped, state)
        self.assertIsNone(damped["attn_3"])
        self.assertEqual(damped["meta"], "gdn")
        np.testing.assert_allclose(damped["rec_0"], arr * 0.5)
        np.testing.assert_allclose(damped["rec_1"], arr * 1.0)
        np.testing.assert_allclose(arr, np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32))

        # gamma == 0.0: pure QSA verbatim mode (zeros even if NaN present)
        arr_nan = np.array([1.0, np.nan], dtype=np.float32)
        zeroed = apply_gdn_damping(arr_nan, 0.0)
        self.assertTrue(np.all(zeroed == 0.0))

        # Invalid gamma rejected
        with self.assertRaises(ValueError):
            apply_gdn_damping(arr, -0.01)
        with self.assertRaises(ValueError):
            apply_gdn_damping(arr, 1.25)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_apply_gdn_damping_torch_fp32_and_bf16(self) -> None:
        t32 = torch.tensor([2.0, -4.0, 6.0], dtype=torch.float32)
        tbf = t32.bfloat16()
        self.assertIs(apply_gdn_damping(t32, 1.0), t32)

        d32 = apply_gdn_damping(t32, 0.25)
        self.assertTrue(torch.allclose(d32, torch.tensor([0.5, -1.0, 1.5])))

        dbf = apply_gdn_damping(tbf, 0.5)
        self.assertEqual(dbf.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(dbf.float(), torch.tensor([1.0, -2.0, 3.0])))

        z = apply_gdn_damping(t32, 0.0)
        self.assertTrue(torch.equal(z, torch.zeros_like(t32)))

    def test_recommend_keystone_policy_calibration(self) -> None:
        # K <= 4 general -> exact bypass
        for fam in ("qwen4", "qwen3.5", "imrope", "olmicro", "nope"):
            cfg = recommend_keystone_policy(fam, k_bricks=4, task_mode="general")
            self.assertEqual(cfg.balance, 1.0)
            self.assertEqual(cfg.gdn_damping_gamma, 1.0)
            self.assertTrue(cfg.is_identity)

        # K >= 8 IMRoPE / Qwen4 / Qwen3.5 -> b=2.0, gamma=1.0
        for fam in ("imrope", "qwen4", "qwen3.5", "qwen35"):
            cfg = recommend_keystone_policy(fam, k_bricks=8, task_mode="general")
            self.assertEqual(cfg.balance, 2.0)
            self.assertEqual(cfg.gdn_damping_gamma, 1.0)

        # K >= 8 NoPE / Olmicro -> b=1.5, gamma=1.0
        for fam in ("nope", "olmicro"):
            cfg = recommend_keystone_policy(fam, k_bricks=8, task_mode="general")
            self.assertEqual(cfg.balance, 1.5)
            self.assertEqual(cfg.gdn_damping_gamma, 1.0)

        # verbatim_lexicon -> b=2.0, gamma_gdn=0.5 (Exp X7 damped lookup)
        cfg_lex = recommend_keystone_policy("qwen4", k_bricks=4, task_mode="verbatim_lexicon")
        self.assertEqual(cfg_lex.balance, 2.0)
        self.assertEqual(cfg_lex.gdn_damping_gamma, 0.5)
        self.assertEqual(cfg_lex.target_layers, default_full_attention_layers("qwen4"))
        self.assertEqual(len(cfg_lex.target_layers or ()), 10)  # Qwen4 has 10 QSA layers (never GDN!)

        # verbatim_pure_qsa -> b=2.0, gamma_gdn=0.0
        cfg_pure = recommend_keystone_policy("qwen4", k_bricks=8, task_mode="verbatim_pure_qsa")
        self.assertEqual(cfg_pure.balance, 2.0)
        self.assertEqual(cfg_pure.gdn_damping_gamma, 0.0)


# ---------------------------------------------------------------------------
# 5. AutoRouterV2 & kvdeckd Backward-Compatible Wiring Tests
# ---------------------------------------------------------------------------

class TestAutoRouterAndKvdeckdWiring(unittest.TestCase):
    def test_auto_router_backward_compatible_defaults_and_mount_decision(self) -> None:
        router = AutoRouterV2()
        plan = router.classify_document_blind("def foo():\n    return 42\n", est_tokens=4096)
        self.assertEqual(plan.keystone_balance, 1.0)
        self.assertIsNone(plan.keystone_anchor_brick)
        self.assertEqual(plan.gdn_damping_gamma, 1.0)

        route = router.route_document_and_query("long archive", est_tokens=SUPER_SCOUT_TOKEN_THRESHOLD + 1)
        self.assertEqual(route.keystone_balance, 1.0)
        self.assertIsNone(route.keystone_anchor_brick)
        self.assertEqual(route.gdn_damping_gamma, 1.0)
        md_default = route.to_mount_decision()
        self.assertIsInstance(md_default, MountDecision)
        self.assertEqual(md_default.keystone_balance, 1.0)
        self.assertEqual(md_default.gdn_damping_gamma, 1.0)

        # Opt-in auto_keystone at K=8 on Qwen4 -> b=2.0, gamma=1.0
        md_qwen4 = router.build_mount_decision(
            [f"b{i}" for i in range(8)],
            keystone_anchor_brick="b0",
            model_family="qwen4",
            task_mode="general",
            auto_keystone=True,
        )
        self.assertEqual(md_qwen4.compose_mode, "jepa_gdn_ortho_sym_norm")
        self.assertEqual(md_qwen4.keystone_balance, 2.0)
        self.assertEqual(md_qwen4.keystone_anchor_brick, "b0")
        self.assertEqual(md_qwen4.gdn_damping_gamma, 1.0)
        self.assertEqual(md_qwen4.keystone_config().balance, 2.0)

        # Opt-in verbatim_lexicon -> b=2.0, gamma=0.5
        md_lex = router.build_mount_decision(
            ["soul", "lexicon", "carried_0", "carried_1"],
            keystone_anchor_brick="lexicon",
            model_family="qwen4",
            task_mode="verbatim_lexicon",
            auto_keystone=True,
            tier_weights={"soul": 2.5, "lexicon": 2.0, "carried": 1.0},
        )
        self.assertEqual(md_lex.keystone_balance, 2.0)
        self.assertEqual(md_lex.gdn_damping_gamma, 0.5)
        self.assertEqual(md_lex.to_dict()["tier_weights"], {"soul": 2.5, "lexicon": 2.0, "carried": 1.0})

    def test_kvdeckd_mount_status_bridge_and_proxy_wiring(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kvdeck_ks_test_") as td:
            ws = Path(td)
            (ws / "anchor.py").write_text("def keystone_anchor():\n    return 'ANCHOR_OK'\n", encoding="utf-8")
            (ws / "carried.py").write_text("def carried_helper():\n    return 'CARRIED_OK'\n", encoding="utf-8")

            rt = KVOSRuntime(
                workspace_root=ws,
                adapter=_InMemoryKVAdapter(),
                tier=BackendTier.KV_NATIVE,
                enable_time_machine=False,
                no_session=True,
                state_dir=ws / "_state",
            )
            daemon = KVDeckDaemon(rt, port=0, default_model="qwen4-35b-a3b")
            daemon.start(background=True)
            try:
                # 1. Default status & bridge expose backward-compatible bypass defaults (1.0, None, 1.0)
                st_code, st_body = _http_json(f"{daemon.url}/v1/kvdeck/status")
                self.assertEqual(st_code, 200)
                self.assertEqual(st_body["keystone_balance"], 1.0)
                self.assertIsNone(st_body["keystone_anchor_brick"])
                self.assertEqual(st_body["gdn_damping_gamma"], 1.0)

                br_code, br_body = _http_json(f"{daemon.url}/v1/kvdeck/bridge")
                self.assertEqual(br_code, 200)
                self.assertEqual(br_body["keystone_balance"], 1.0)
                self.assertIsNone(br_body["keystone_anchor_brick"])
                self.assertEqual(br_body["gdn_damping_gamma"], 1.0)

                # Default proxy payload omits Keystone/GDN fields when at bypass defaults
                proxy_default = daemon._prepare_flare_proxy_payload({"messages": [{"role": "user", "content": "hi"}]})
                self.assertNotIn("keystone_balance", proxy_default)
                self.assertNotIn("keystone_anchor_brick", proxy_default)
                self.assertNotIn("gdn_damping_gamma", proxy_default)

                # 2. POST /v1/kvdeck/mount mounts files + sets Keystone & GDN damping
                m_code, m_body = _http_json(
                    f"{daemon.url}/v1/kvdeck/mount",
                    method="POST",
                    payload={
                        "paths": ["anchor.py", "carried.py"],
                        "keystone_balance": 2.0,
                        "keystone_anchor_brick": "anchor.py",
                        "gdn_damping_gamma": 0.5,
                    },
                )
                self.assertEqual(m_code, 200, m_body)
                self.assertTrue(m_body["ok"])
                self.assertEqual(m_body["keystone_balance"], 2.0)
                self.assertEqual(m_body["keystone_anchor_brick"], "anchor.py")
                self.assertEqual(m_body["gdn_damping_gamma"], 0.5)
                self.assertEqual(m_body["mount_decision"]["keystone_balance"], 2.0)
                self.assertIn("anchor.py", m_body["mounted_bricks"])
                self.assertIn("carried.py", m_body["mounted_bricks"])

                # Reflected in /bridge and proxy payload
                br2_code, br2_body = _http_json(f"{daemon.url}/v1/kvdeck/bridge")
                self.assertEqual(br2_code, 200)
                self.assertEqual(br2_body["keystone_balance"], 2.0)
                self.assertEqual(br2_body["keystone_anchor_brick"], "anchor.py")
                self.assertEqual(br2_body["gdn_damping_gamma"], 0.5)

                with mock.patch("kvlink.os_core.kvdeckd.JOIN_STORED_FILES", True):  # Pi's requests do not join them today
                    proxy_active = daemon._prepare_flare_proxy_payload({"messages": [{"role": "user", "content": "hi"}]})
                self.assertEqual(proxy_active["keystone_balance"], 2.0)
                self.assertEqual(proxy_active["keystone_anchor_brick"], "anchor.py")
                self.assertEqual(proxy_active["gdn_damping_gamma"], 0.5)

                # 2b. POST /v1/kvdeck/mount with auto_keystone=True + verbatim_lexicon
                auto_code, auto_body = _http_json(
                    f"{daemon.url}/v1/kvdeck/mount",
                    method="POST",
                    payload={
                        "auto_keystone": True,
                        "model_family": "qwen4",
                        "task_mode": "verbatim_lexicon",
                        "keystone_anchor_brick": "anchor.py",
                    },
                )
                self.assertEqual(auto_code, 200, auto_body)
                self.assertEqual(auto_body["keystone_balance"], 2.0)
                self.assertEqual(auto_body["gdn_damping_gamma"], 0.5)

                # 3. Invalid keystone_balance (<1.0) or gdn_damping_gamma (>1.0) returns HTTP 400
                bad_b_code, bad_b_body = _http_json(
                    f"{daemon.url}/v1/kvdeck/mount",
                    method="POST",
                    payload={"keystone_balance": 0.5},
                )
                self.assertEqual(bad_b_code, 400)
                self.assertFalse(bad_b_body["ok"])

                bad_g_code, bad_g_body = _http_json(
                    f"{daemon.url}/v1/kvdeck/mount",
                    method="POST",
                    payload={"gdn_damping_gamma": 1.5},
                )
                self.assertEqual(bad_g_code, 400)
                self.assertFalse(bad_g_body["ok"])
            finally:
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
