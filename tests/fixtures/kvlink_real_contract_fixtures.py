# SPDX-License-Identifier: Apache-2.0
"""Real-contract zero-GPU CPU fixtures for KVLink PRO-KV, Triton guards & SGLang overlay."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import numpy as np

from kvlink.prokv_e8p import (
    EncodedProKvE8pCache,
    Keyed2RTransform,
    ProKvE8pConfig,
    apply_rope_partial,
    compute_rope_cos_sin_exact,
    encode_prokv_e8p_residual,
    make_inv_freq_f64,
)


@dataclass
class TorchProKvFixture:
    config: ProKvE8pConfig
    tf: Keyed2RTransform
    cache: EncodedProKvE8pCache
    q_post: Any
    mu_k: Any
    positions: Any
    ref_logits_np: np.ndarray


def _ground_truth_logits_np(
    q_post_np: np.ndarray,
    mu_np: np.ndarray,
    cache_np: EncodedProKvE8pCache,
    positions_np: np.ndarray,
    cfg: ProKvE8pConfig,
    tf: Keyed2RTransform,
    *,
    include_nope_const_bias: bool = True,
) -> np.ndarray:
    h_kv, t_len, d = cache_np.q_e8.shape
    r_hat_post = cache_np.decode_residuals(tf=tf)
    if cfg.d_rope > 0:
        inv_f = make_inv_freq_f64(cfg.d_rope, cfg.rope_theta)
        cos_t, sin_t = compute_rope_cos_sin_exact(positions_np, inv_f)
        off_true = apply_rope_partial(
            np.broadcast_to(mu_np[:, None, :], (h_kv, t_len, d)),
            cos_t[None, :, :],
            sin_t[None, :, :],
            cfg.d_rope,
        )
    else:
        off_true = np.broadcast_to(mu_np[:, None, :], (h_kv, t_len, d))
    if not include_nope_const_bias and cfg.d_nope > 0:
        off_true = off_true.copy()
        off_true[..., cfg.d_rope :] = 0.0
    return (
        np.einsum("hgd,htd->hgt", q_post_np, r_hat_post + off_true)
        * np.float32(1.0 / math.sqrt(float(d)))
    ).astype(np.float32)


def _build_torch_prokv_fixture(
    cfg: ProKvE8pConfig,
    *,
    seed: int,
    h_kv: int,
    g_gqa: int,
    positions: Any,
    t_len: int,
    include_nope_const_bias: bool = True,
) -> TorchProKvFixture:
    import torch

    rng = np.random.default_rng(seed)
    d = cfg.head_dim
    mu_true = rng.standard_normal((h_kv, 1, d)).astype(np.float32) * 1.4
    k_pre = mu_true + rng.standard_normal((h_kv, t_len, d)).astype(np.float32) * 0.75
    q_post_np = rng.standard_normal((h_kv, g_gqa, d)).astype(np.float32)
    mu_np = np.mean(k_pre[:, : max(1, t_len // 2), :], axis=1).astype(np.float16).astype(np.float32)

    tf = Keyed2RTransform(d, cfg.key)
    cache_np = encode_prokv_e8p_residual(k_pre, mu_np, positions, cfg, tf=tf)
    pos_np = (
        np.arange(int(positions), int(positions) + t_len, dtype=np.int64)
        if isinstance(positions, int)
        else np.asarray(positions, dtype=np.int64)
    )
    ref_logits = _ground_truth_logits_np(
        q_post_np, mu_np, cache_np, pos_np, cfg, tf, include_nope_const_bias=include_nope_const_bias
    )

    torch_cache = EncodedProKvE8pCache(
        q_e8=torch.from_numpy(np.ascontiguousarray(cache_np.q_e8)).to(torch.float32),
        scales_f16=torch.from_numpy(np.ascontiguousarray(cache_np.scales_f16)).to(torch.float16),
        config=cfg,
        pos_offset=cache_np.pos_offset,
    )
    return TorchProKvFixture(
        config=cfg,
        tf=tf,
        cache=torch_cache,
        q_post=torch.from_numpy(np.ascontiguousarray(q_post_np)).to(torch.float32),
        mu_k=torch.from_numpy(np.ascontiguousarray(mu_np)).to(torch.float32),
        positions=positions,
        ref_logits_np=ref_logits,
    )


def make_igor_nope_torch_fixture(
    *, seed: int = 2411, h_kv: int = 2, g_gqa: int = 8, t_len: int = 32, pos_offset: int = 262112
) -> TorchProKvFixture:
    """Real Igor 30B Global-NoPE (D=128) torch-resident cache covering pos=262,143."""
    return _build_torch_prokv_fixture(
        ProKvE8pConfig.igor_nope(head_dim=128),
        seed=seed,
        h_kv=h_kv,
        g_gqa=g_gqa,
        positions=pos_offset,
        t_len=t_len,
    )


def make_qwen4_partial_rope_torch_fixture(
    *, seed: int = 2412, h_kv: int = 2, g_gqa: int = 8, t_len: int = 32, pos_offset: int = 262112
) -> TorchProKvFixture:
    """Real Qwen4-35B Partial-RoPE (D=256, d_rope=64, d_nope=192) torch-resident cache at pos=262,143."""
    return _build_torch_prokv_fixture(
        ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64),
        seed=seed,
        h_kv=h_kv,
        g_gqa=g_gqa,
        positions=pos_offset,
        t_len=t_len,
    )


def make_qwen4_gapped_paged_kv_fixture(
    *, positions: Sequence[int] = (0, 7, 99, 4096), seed: int = 2413, h_kv: int = 2, g_gqa: int = 4
) -> TorchProKvFixture:
    """Real Qwen4-35B Partial-RoPE torch-resident cache with non-contiguous paged KV positions."""
    pos_list = [int(p) for p in positions]
    return _build_torch_prokv_fixture(
        ProKvE8pConfig.qwen4_partial_rope(head_dim=256, d_rope=64),
        seed=seed,
        h_kv=h_kv,
        g_gqa=g_gqa,
        positions=pos_list,
        t_len=len(pos_list),
    )


class FakeCudaTensor:
    """Minimal CPU-safe CUDA tensor contract double for fail-closed launcher guard tests."""

    def __init__(self, shape: Tuple[int, ...], dtype: Any, device: str = "cuda:0", *, is_cuda: bool = True) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = bool(is_cuda)
        self.ndim = len(self.shape)

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def contiguous(self) -> "FakeCudaTensor":
        return self


def make_oversized_platoear_payloads() -> Tuple[dict, dict]:
    """Real PlatoEar wire payloads exceeding token count and base64 byte ceilings."""
    too_many_tokens = {
        "num_tokens": 250_000,
        "hidden_size": 6656,
        "precomputed_embeddings_b64": "AA==",
    }
    too_many_bytes = {
        "num_tokens": 1,
        "hidden_size": 6656,
        "precomputed_embeddings_b64": "A" * 128,
    }
    return too_many_tokens, too_many_bytes
