# SPDX-License-Identifier: Apache-2.0
"""Table 232 Flare / KVB3 PRO-KV + E8P-18b / Keyed-2R sidecar & query-folding bridge.

Provides the non-destructive Python-side contract between KVLink's KVB2/KVB3 bricks and
Hyperflare's SM120 decode path (ZERO edits to ``/mnt/weights/ai/flare/`` or pinned binaries):
  - ``attach_prokv_mean_header`` / ``extract_prokv_mean_header``: ``KVB_FLAG_PROKV_MEAN``
    sidecar metadata round-trip for per-layer ``mu_k`` (~10 KiB FP16 for Qwen4's 10 QSA layers).
  - ``fold_query_for_keyed2r``: exact ``q' = U_K q`` orthogonal query fold.
  - ``dekker_fma_rope_phase_terms``: 48-bit Pure-FP32 Dekker FMA phase constants & L1 tile tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from kvlink.prokv_e8p import (
    DEFAULT_KEYED2R_KEY,
    E8P_18B_CALIBRATED_ALPHA,
    KVB_FLAG_PROKV_MEAN,
    Keyed2RTransform,
    ProKvE8pConfig,
    ProKvMeanState,
    dekker_fma_cos_sin,
    make_inv_freq_dekker,
    make_inv_freq_f64,
    make_step_tables,
)

PROKV_EXTRA_META_KEY = "prokv_mean_v1"


@dataclass(frozen=True)
class DekkerRopePhaseTerms:
    """48-bit Pure-FP32 Dekker FMA constants & tile tables for SM120 A3_folded decode."""

    pos_base: int
    block_r: int
    d_rope: int
    rope_theta: float
    c_hi: np.ndarray      # [d_rope // 2] float32
    c_lo: np.ndarray      # [d_rope // 2] float32
    cos_base: np.ndarray  # [d_rope // 2] float32
    sin_base: np.ndarray  # [d_rope // 2] float32
    cos_step: np.ndarray  # [block_r, d_rope // 2] float32
    sin_step: np.ndarray  # [block_r, d_rope // 2] float32

    @property
    def step_table_bytes(self) -> int:
        return int(self.cos_step.nbytes + self.sin_step.nbytes)


def attach_prokv_mean_header(
    extra_meta: Optional[Dict[str, Any]],
    mu_k: np.ndarray,
    config: ProKvE8pConfig,
    *,
    layer_ids: Tuple[int, ...] = (),
    existing_flags: int = 0,
) -> Tuple[Dict[str, Any], int]:
    """Attach a ``ProKvMeanState`` sidecar entry to KVB2/KVB3 ``extra_meta`` and set ``KVB_FLAG_PROKV_MEAN``."""
    state = ProKvMeanState(mu_k=np.asarray(mu_k), config=config, layer_ids=layer_ids)
    out_meta = dict(extra_meta) if extra_meta is not None else {}
    out_meta[PROKV_EXTRA_META_KEY] = state.to_dict()
    out_meta["prokv_flag_mask"] = int(KVB_FLAG_PROKV_MEAN)
    out_meta["prokv_alpha"] = float(config.alpha)
    return out_meta, int(existing_flags) | KVB_FLAG_PROKV_MEAN


def extract_prokv_mean_header(
    extra_meta: Optional[Dict[str, Any]],
    *,
    flags: Optional[int] = None,
    key: bytes = DEFAULT_KEYED2R_KEY,
) -> Optional[ProKvMeanState]:
    """Extract and SHA-256 verify ``ProKvMeanState`` from KVB2/KVB3 ``extra_meta``."""
    if flags is not None and (int(flags) & KVB_FLAG_PROKV_MEAN) == 0:
        return None
    if not extra_meta or PROKV_EXTRA_META_KEY not in extra_meta:
        if flags is not None and (int(flags) & KVB_FLAG_PROKV_MEAN) != 0:
            raise ValueError("KVB_FLAG_PROKV_MEAN is set but 'prokv_mean_v1' metadata is missing")
        return None
    return ProKvMeanState.from_dict(extra_meta[PROKV_EXTRA_META_KEY], key=key)


def fold_query_for_keyed2r(
    q: np.ndarray,
    *,
    head_dim: int = 256,
    key: bytes = DEFAULT_KEYED2R_KEY,
) -> np.ndarray:
    """Fold orthogonal Keyed-2R transform onto decode query: ``q' = U_K q`` (``q @ U_T``)."""
    q_arr = np.asarray(q, dtype=np.float32)
    if q_arr.shape[-1] != head_dim:
        raise ValueError(f"Expected query last dim {head_dim}, got {q_arr.shape[-1]}")
    tf = Keyed2RTransform(head_dim, key=key)
    return tf.fold_query(q_arr)


def dekker_fma_rope_phase_terms(
    pos_base: int,
    *,
    block_r: int = 16,
    d_rope: int = 64,
    rope_theta: float = 1_000_000.0,
) -> DekkerRopePhaseTerms:
    """Compute 48-bit Pure-FP32 Dekker FMA base `(cos, sin)` & L1 `(cos_step, sin_step)` tables."""
    if d_rope < 0 or (d_rope % 2) != 0:
        raise ValueError(f"d_rope must be non-negative even int, got {d_rope}")
    if block_r <= 0:
        raise ValueError(f"block_r must be positive, got {block_r}")
    inv_f = make_inv_freq_f64(d_rope, rope_theta)
    c_hi, c_lo = make_inv_freq_dekker(inv_f)
    cos_base, sin_base = dekker_fma_cos_sin(int(pos_base), c_hi, c_lo)
    cos_step, sin_step = make_step_tables(int(block_r), inv_f)
    return DekkerRopePhaseTerms(
        pos_base=int(pos_base),
        block_r=int(block_r),
        d_rope=int(d_rope),
        rope_theta=float(rope_theta),
        c_hi=c_hi,
        c_lo=c_lo,
        cos_base=cos_base,
        sin_base=sin_base,
        cos_step=cos_step,
        sin_step=sin_step,
    )


__all__ = [
    "DEFAULT_KEYED2R_KEY",
    "E8P_18B_CALIBRATED_ALPHA",
    "KVB_FLAG_PROKV_MEAN",
    "PROKV_EXTRA_META_KEY",
    "DekkerRopePhaseTerms",
    "attach_prokv_mean_header",
    "extract_prokv_mean_header",
    "fold_query_for_keyed2r",
    "dekker_fma_rope_phase_terms",
]
