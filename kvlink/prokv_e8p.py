# SPDX-License-Identifier: Apache-2.0
"""Table 232: PRO-KV + E8P-18b / Keyed-2R A3_folded & 48-bit Pure-FP32 Dekker FMA.

CPU-safe reference + optional SM120 Triton dispatch hook supporting all 3 KVDeck modes:
  - ``nope``: Igor 30B (13 Global-NoPE layers, D=128) — zero RoPE trig, softmax shift invariance.
  - ``partial_rope``: Qwen4-35B (10 Global layers, D=256, d_rope=64, d_nope=192) — Dekker FMA on d_rope ONLY.
  - ``full_rope``: general RoPE models (D in {128, 256}) — Dekker FMA across all D dims.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

E8P_18B_CALIBRATED_ALPHA: float = 1.19
DEFAULT_KEYED2R_KEY: bytes = b"kvlink-t188-default-key"
KVB_FLAG_PROKV_MEAN: int = 1 << 4
PROKV_MEAN_MAGIC: bytes = b"PKVM"
PROKV_MEAN_VERSION: int = 1
TWO_PI_F64: float = 2.0 * math.pi
INV_2PI_F64: float = 1.0 / TWO_PI_F64
VALID_PROKV_MODES = frozenset({"nope", "partial_rope", "full_rope"})


def _get_loaded_torch() -> Any:
    import sys
    return sys.modules.get("torch")


def _to_numpy_f32(x: Any) -> np.ndarray:
    t = _get_loaded_torch()
    if t is not None and isinstance(x, t.Tensor):
        return x.detach().to("cpu", dtype=t.float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


_to_numpy_fp32 = _to_numpy_f32


def _positions_to_i64(positions: Any, t_len: int) -> Tuple[np.ndarray, bool]:
    if positions is None:
        return np.arange(0, t_len, dtype=np.int64), True
    if isinstance(positions, (int, np.integer)):
        return np.arange(int(positions), int(positions) + t_len, dtype=np.int64), True
    t = _get_loaded_torch()
    arr = positions.detach().to("cpu").numpy() if (t is not None and isinstance(positions, t.Tensor)) else np.asarray(positions)
    if arr.ndim == 0:
        p0 = int(arr.item())
        return np.arange(p0, p0 + t_len, dtype=np.int64), True
    pos = np.ascontiguousarray(arr.reshape(-1), dtype=np.int64)
    if pos.shape[0] != t_len:
        raise ValueError(f"Expected {t_len} positions, got {pos.shape[0]}")
    return pos, (pos.size <= 1 or bool(np.all(pos[1:] - pos[:-1] == 1)))


def _maybe_to_torch(arr: np.ndarray, like: Any) -> Any:
    t = _get_loaded_torch()
    if t is not None and isinstance(like, t.Tensor):
        return t.from_numpy(np.ascontiguousarray(arr)).to(device=like.device, dtype=t.float32)
    return arr


@dataclass(frozen=True)
class ProKvE8pConfig:
    """Configuration for PRO-KV + E8P-18b / Keyed-2R A3_folded scoring."""

    mode: str = "partial_rope"
    head_dim: int = 256
    d_rope: int = 64
    rope_theta: float = 1_000_000.0
    alpha: float = E8P_18B_CALIBRATED_ALPHA
    block_r: int = 16
    key: bytes = DEFAULT_KEYED2R_KEY

    def __post_init__(self) -> None:
        if self.mode not in VALID_PROKV_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {sorted(VALID_PROKV_MODES)}")
        if self.head_dim not in (128, 256):
            raise ValueError(f"head_dim must be 128 or 256 for Keyed-2R E8P-18b, got {self.head_dim}")
        if self.mode == "nope" and self.d_rope != 0:
            raise ValueError(f"mode='nope' requires d_rope=0, got {self.d_rope}")
        if self.mode == "full_rope" and self.d_rope != self.head_dim:
            raise ValueError(f"mode='full_rope' requires d_rope==head_dim ({self.head_dim}), got {self.d_rope}")
        if self.mode == "partial_rope" and (not (0 < self.d_rope < self.head_dim) or (self.d_rope % 2 != 0)):
            raise ValueError(f"mode='partial_rope' requires even 0 < d_rope < {self.head_dim}, got {self.d_rope}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive finite, got {self.rope_theta}")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError(f"alpha must be positive finite, got {self.alpha}")
        if self.block_r <= 0:
            raise ValueError(f"block_r must be positive, got {self.block_r}")

    @property
    def d_nope(self) -> int:
        return self.head_dim - self.d_rope

    @classmethod
    def igor_nope(cls, head_dim: int = 128, key: bytes = DEFAULT_KEYED2R_KEY) -> "ProKvE8pConfig":
        return cls(mode="nope", head_dim=head_dim, d_rope=0, key=key)

    @classmethod
    def qwen4_partial_rope(
        cls, head_dim: int = 256, d_rope: int = 64, rope_theta: float = 1_000_000.0, key: bytes = DEFAULT_KEYED2R_KEY
    ) -> "ProKvE8pConfig":
        return cls(mode="partial_rope", head_dim=head_dim, d_rope=d_rope, rope_theta=rope_theta, key=key)

    @classmethod
    def full_rope(
        cls, head_dim: int = 128, rope_theta: float = 1_000_000.0, key: bytes = DEFAULT_KEYED2R_KEY
    ) -> "ProKvE8pConfig":
        return cls(mode="full_rope", head_dim=head_dim, d_rope=head_dim, rope_theta=rope_theta, key=key)

    def to_meta_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "head_dim": int(self.head_dim), "d_rope": int(self.d_rope), "d_nope": int(self.d_nope), "rope_theta": float(self.rope_theta), "alpha": float(self.alpha), "block_r": int(self.block_r), "key_sha256": hashlib.sha256(self.key).hexdigest()}


def derive_rademacher(dim: int, seed_bytes: bytes) -> np.ndarray:
    needed = (dim + 7) // 8
    out, ctr = bytearray(), 0
    while len(out) < needed:
        out.extend(hashlib.blake2b(seed_bytes + ctr.to_bytes(4, "little"), digest_size=64).digest())
        ctr += 1
    bits = np.unpackbits(np.frombuffer(bytes(out[:needed]), dtype=np.uint8))[:dim]
    return np.where(bits == 1, np.float32(-1.0), np.float32(1.0))


def derive_permutation(dim: int, seed_bytes: bytes) -> np.ndarray:
    h = hashlib.blake2b(b"perm:" + seed_bytes, digest_size=32).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little")).permutation(dim).astype(np.int64)


def stockham_wht_np(x: np.ndarray, *, normalized: bool = True) -> np.ndarray:
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"WHT dimension must be a power of 2, got {d}")
    orig_shape = x.shape
    y = np.asarray(x, dtype=np.float32).reshape(-1, d)
    n_rows, half_d = y.shape[0], d // 2
    for _ in range(int(round(math.log2(d)))):
        y2 = y.reshape(n_rows, half_d, 2)
        a, b = y2[:, :, 0], y2[:, :, 1]
        y = np.stack((a + b, a - b), axis=1).reshape(n_rows, d)
    if normalized:
        y = y * np.float32(1.0 / math.sqrt(float(d)))
    return y.reshape(orig_shape)


class Keyed2RTransform:
    """Exact BLAKE2b Keyed-2R orthogonal transform: U_K(x) = H_D D_2 Pi H_D D_1 x."""

    def __init__(self, dim: int, key: bytes = DEFAULT_KEYED2R_KEY) -> None:
        if dim not in (128, 256):
            raise ValueError(f"Keyed2RTransform supports dim in (128, 256), got {dim}")
        self.dim, self.key = int(dim), bytes(key)
        self.d1 = derive_rademacher(dim, b"rht-k2-d1:" + self.key)
        self.d2 = derive_rademacher(dim, b"rht-k2-d2:" + self.key)
        self.perm = derive_permutation(dim, b"rht-k2-perm:" + self.key)
        self.inv_perm = np.argsort(self.perm).astype(np.int64)
        self.d2_perm = self.d2[self.inv_perm].copy()
        self.U_T = np.ascontiguousarray(self.forward(np.eye(dim, dtype=np.float32)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        y = stockham_wht_np(np.asarray(x, dtype=np.float32) * self.d1, normalized=True)
        return stockham_wht_np(np.take(y, self.perm, axis=-1) * self.d2, normalized=True)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        u = stockham_wht_np(np.asarray(y, dtype=np.float32), normalized=True)
        return stockham_wht_np(np.take(u, self.inv_perm, axis=-1) * self.d2_perm, normalized=True) * self.d1

    def fold_query(self, q: np.ndarray) -> np.ndarray:
        """Exact U_K(q) via single matmul ``q @ U_T``."""
        return np.ascontiguousarray(np.asarray(q, dtype=np.float32) @ self.U_T)


def make_inv_freq_f64(d_rope: int, rope_theta: float = 1_000_000.0) -> np.ndarray:
    if d_rope == 0:
        return np.empty((0,), dtype=np.float64)
    return 1.0 / (float(rope_theta) ** (np.arange(0, d_rope, 2, dtype=np.float64) / float(d_rope)))


def make_inv_freq_dekker(inv_freq_f64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split ``inv_freq / (2*pi)`` into 48-bit FP32 Dekker ``(c_hi, c_lo)`` (ZERO FP64 ops in kernel)."""
    cyc64 = np.asarray(inv_freq_f64, dtype=np.float64) * INV_2PI_F64
    c_hi = cyc64.astype(np.float32)
    c_lo = (cyc64 - c_hi.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(c_hi), np.ascontiguousarray(c_lo)


def dekker_fma_cos_sin(pos_base: int, c_hi: np.ndarray, c_lo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 48-bit Pure-FP32 Dekker FMA phase reduction matching SM120 ``tl.fma(pos_f, c_hi, -k)``."""
    if c_hi.size == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty
    pos_f = np.float32(pos_base)
    k = np.floor(pos_f * c_hi)
    frac_hi = (np.float64(pos_f) * c_hi.astype(np.float64) - k.astype(np.float64)).astype(np.float32)
    ang = ((frac_hi + (pos_f * c_lo).astype(np.float32)) * np.float32(TWO_PI_F64)).astype(np.float32)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def make_step_tables(block_r: int, inv_freq_f64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """L1-resident ``[block_r, d_rope // 2]`` ``(cos_step, sin_step)`` tile tables."""
    if inv_freq_f64.size == 0:
        empty = np.empty((block_r, 0), dtype=np.float32)
        return empty, empty
    ang = np.arange(block_r, dtype=np.float64)[:, None] * inv_freq_f64[None, :]
    return np.ascontiguousarray(np.cos(ang).astype(np.float32)), np.ascontiguousarray(np.sin(ang).astype(np.float32))


def compute_rope_cos_sin_exact(pos: np.ndarray, inv_freq_f64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if inv_freq_f64.size == 0:
        empty = np.empty((len(pos), 0), dtype=np.float32)
        return empty, empty
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv_freq_f64[None, :]
    ang_red = (ang - np.floor(ang * INV_2PI_F64) * TWO_PI_F64).astype(np.float32)
    return np.cos(ang_red).astype(np.float32), np.sin(ang_red).astype(np.float32)


def apply_rope_partial(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, d_rope: int, *, inverse: bool = False
) -> np.ndarray:
    """Apply half-split RoPE to ``x[..., :d_rope]`` while leaving ``x[..., d_rope:]`` untouched."""
    x32 = np.asarray(x, dtype=np.float32)
    if d_rope == 0:
        return x32.copy()
    d2 = d_rope // 2
    x1, x2 = x32[..., :d2], x32[..., d2:d_rope]
    c, s = cos[..., :d2], (-sin[..., :d2] if inverse else sin[..., :d2])
    rot = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return rot if d_rope == x32.shape[-1] else np.concatenate([rot, x32[..., d_rope:]], axis=-1)


@dataclass
class ProKvMeanState:
    """Per-(layer, kv_head, dim) pre-RoPE mean ``mu_k`` state (~56 KiB FP16 for 28L D=128)."""

    mu_k: np.ndarray
    config: ProKvE8pConfig
    layer_ids: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        arr = np.asarray(self.mu_k)
        if arr.dtype not in (np.float16, np.float32):
            arr = arr.astype(np.float16)
        if arr.ndim not in (2, 3) or arr.shape[-1] != self.config.head_dim:
            raise ValueError(f"Expected mu_k shape [..., {self.config.head_dim}], got {arr.shape}")
        if not np.isfinite(arr.astype(np.float32)).all():
            raise ValueError("mu_k contains NaN/Inf")
        self.mu_k = np.ascontiguousarray(arr)
        if not self.layer_ids and self.mu_k.ndim == 3:
            self.layer_ids = tuple(range(self.mu_k.shape[0]))

    @property
    def byte_size(self) -> int:
        return int(self.mu_k.nbytes)

    def to_dict(self) -> Dict[str, Any]:
        raw = self.mu_k.tobytes()
        return {
            "schema": "kvdeck.prokv.mean.v1", "flag": KVB_FLAG_PROKV_MEAN,
            "dtype": str(self.mu_k.dtype), "shape": list(self.mu_k.shape),
            "layer_ids": list(self.layer_ids), "config": self.config.to_meta_dict(),
            "sha256": hashlib.sha256(raw).hexdigest(), "mu_k_b64": base64.b64encode(raw).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, key: bytes = DEFAULT_KEYED2R_KEY) -> "ProKvMeanState":
        if data.get("schema") != "kvdeck.prokv.mean.v1":
            raise ValueError(f"Unexpected ProKvMeanState schema: {data.get('schema')!r}")
        raw = base64.b64decode(data["mu_k_b64"])
        digest = hashlib.sha256(raw).hexdigest()
        if data.get("sha256") and digest != data["sha256"]:
            raise ValueError(f"ProKvMeanState sha256 mismatch: {digest} != {data['sha256']}")
        arr = np.frombuffer(raw, dtype=np.dtype(data["dtype"])).copy().reshape(tuple(int(x) for x in data["shape"]))
        c = data["config"]
        cfg = ProKvE8pConfig(mode=str(c["mode"]), head_dim=int(c["head_dim"]), d_rope=int(c["d_rope"]), rope_theta=float(c["rope_theta"]), alpha=float(c.get("alpha", E8P_18B_CALIBRATED_ALPHA)), block_r=int(c.get("block_r", 16)), key=key)
        return cls(mu_k=arr, config=cfg, layer_ids=tuple(int(i) for i in data.get("layer_ids", ())))

    def to_bytes(self) -> bytes:
        meta = self.to_dict()
        meta.pop("mu_k_b64")
        meta_b = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        raw = self.mu_k.tobytes()
        body = struct.pack("<4sHII", PROKV_MEAN_MAGIC, PROKV_MEAN_VERSION, len(meta_b), len(raw)) + meta_b + raw
        return body + hashlib.sha256(body).digest()

    @classmethod
    def from_bytes(cls, blob: bytes, *, key: bytes = DEFAULT_KEYED2R_KEY) -> "ProKvMeanState":
        if len(blob) < 46:
            raise ValueError("Truncated ProKvMeanState binary blob")
        body, trailer = blob[:-32], blob[-32:]
        if hashlib.sha256(body).digest() != trailer:
            raise ValueError("ProKvMeanState binary sha256 mismatch")
        magic, ver, meta_len, raw_len = struct.unpack("<4sHII", body[:14])
        if magic != PROKV_MEAN_MAGIC or ver != PROKV_MEAN_VERSION or 14 + meta_len + raw_len != len(body):
            raise ValueError("Invalid or corrupt ProKvMeanState binary header")
        meta = json.loads(body[14 : 14 + meta_len].decode("utf-8"))
        meta["mu_k_b64"] = base64.b64encode(body[14 + meta_len :]).decode("ascii")
        return cls.from_dict(meta, key=key)

    def to_safetensors_metadata(self) -> Dict[str, str]:
        return {"kvdeck.prokv.mean.v1": json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_safetensors_metadata(cls, metadata: Dict[str, str], *, key: bytes = DEFAULT_KEYED2R_KEY) -> "ProKvMeanState":
        raw_json = metadata.get("kvdeck.prokv.mean.v1")
        if not raw_json:
            raise ValueError("Missing 'kvdeck.prokv.mean.v1' in safetensors metadata")
        return cls.from_dict(json.loads(raw_json), key=key)


def _quantize_e8_block_cpu(y_blocks: np.ndarray) -> np.ndarray:
    s0 = np.round(y_blocks - 0.5) + 0.5
    odd0 = (np.sum(np.round(s0 - 0.5).astype(np.int64), axis=-1) & 1) != 0
    if np.any(odd0):
        diff = y_blocks - s0
        idx = np.argmax(np.abs(diff), axis=-1)
        rows = np.nonzero(odd0)
        sel = idx[rows]
        s0[rows + (sel,)] += np.where(diff[rows + (sel,)] >= 0.0, 1.0, -1.0)
    return np.clip(s0, -4.5, 4.5).astype(np.float32)


@dataclass
class EncodedProKvE8pCache:
    """Container for PRO-KV + E8P-18b / Keyed-2R encoded residual keys (CPU or CUDA)."""

    q_e8: Any
    scales_f16: Any
    config: ProKvE8pConfig
    pos_offset: int = 0
    packed_codes: Optional[Any] = None

    def decode_residuals(self, tf: Optional[Keyed2RTransform] = None) -> np.ndarray:
        t = tf or Keyed2RTransform(self.config.head_dim, self.config.key)
        return t.inverse(_to_numpy_f32(self.scales_f16)[..., None] * _to_numpy_f32(self.q_e8))


def encode_prokv_e8p_residual(
    k_pre: Any, mu_k: Any, pos_offset: Any, config: ProKvE8pConfig, *, tf: Optional[Keyed2RTransform] = None
) -> EncodedProKvE8pCache:
    """Subtract ``R_partial(pos) mu_k`` from ``k_post = R_partial(pos) k_pre`` and encode via Keyed-2R + E8P."""
    k_np, mu_np = _to_numpy_fp32(k_pre), _to_numpy_fp32(mu_k)
    if k_np.ndim != 3 or k_np.shape[-1] != config.head_dim:
        raise ValueError(f"Expected k_pre [H_kv, T, {config.head_dim}], got {k_np.shape}")
    h_kv, t_len, dim = k_np.shape
    if mu_np.shape != (h_kv, dim):
        raise ValueError(f"Expected mu_k [{h_kv}, {dim}], got {mu_np.shape}")
    pos_arr, _ = _positions_to_i64(pos_offset, t_len)
    if config.d_rope > 0:
        cos_t, sin_t = compute_rope_cos_sin_exact(pos_arr, make_inv_freq_f64(config.d_rope, config.rope_theta))
        k_post = apply_rope_partial(k_np, cos_t[None, :, :], sin_t[None, :, :], config.d_rope)
        off_t = apply_rope_partial(np.broadcast_to(mu_np[:, None, :], (h_kv, t_len, dim)), cos_t[None, :, :], sin_t[None, :, :], config.d_rope)
        r_post = k_post - off_t
    else:
        r_post = k_np - mu_np[:, None, :]
    t = tf or Keyed2RTransform(dim, config.key)
    y = t.forward(r_post)
    s_init = np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-12) / np.float32(config.alpha)
    q_e8 = _quantize_e8_block_cpu((y / np.maximum(s_init, np.float32(1e-8))).reshape(h_kv, t_len, dim // 8, 8)).reshape(h_kv, t_len, dim)
    xq, qq = np.sum(y * q_e8, axis=-1), np.sum(q_e8 * q_e8, axis=-1)
    scales = np.where(qq > 1e-12, xq / np.maximum(qq, 1e-12), 0.0).astype(np.float16)
    return EncodedProKvE8pCache(q_e8=q_e8, scales_f16=scales, config=config, pos_offset=int(pos_arr[0]) if pos_arr.size else 0)


def precompute_alpha_beta(q_post: np.ndarray, mu_k: np.ndarray, d_rope: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute query-side PRO-KV factorized bias ``(alpha, beta)`` on ``d_rope`` dims ONLY."""
    h_kv, g_gqa, _ = q_post.shape
    if d_rope == 0:
        empty = np.empty((h_kv, g_gqa, 0), dtype=np.float32)
        return empty, empty
    d2 = d_rope // 2
    q1, q2 = q_post[..., :d2], q_post[..., d2:d_rope]
    mu1, mu2 = mu_k[:, None, :d2], mu_k[:, None, d2:d_rope]
    return np.ascontiguousarray(q1 * mu1 + q2 * mu2, dtype=np.float32), np.ascontiguousarray(
        q2 * mu1 - q1 * mu2, dtype=np.float32
    )


def score_a3_folded_reference(
    q_post: Any, cache: EncodedProKvE8pCache, mu_k: Any, pos_offset: Any, config: ProKvE8pConfig,
    *, tf: Optional[Keyed2RTransform] = None, include_nope_const_bias: bool = True,
) -> Any:
    """Bit-exact CPU reference for ``A3_folded`` across ``nope``, ``partial_rope``, and ``full_rope``."""
    q_np, mu_np = _to_numpy_fp32(q_post), _to_numpy_fp32(mu_k)
    q_e8_np, scales_np = _to_numpy_fp32(cache.q_e8), _to_numpy_fp32(cache.scales_f16)
    _, _, dim = q_np.shape
    t_len = int(q_e8_np.shape[1])
    if dim != config.head_dim:
        raise ValueError(f"Query head_dim={dim} != config.head_dim={config.head_dim}")
    t = tf or Keyed2RTransform(dim, config.key)
    logits = np.einsum("hgd,htd->hgt", t.fold_query(q_np), q_e8_np, optimize=True).astype(np.float32)
    logits *= scales_np[:, None, :]
    if config.d_rope > 0:
        pos_arr, is_contig = _positions_to_i64(pos_offset, t_len)
        inv_f = make_inv_freq_f64(config.d_rope, config.rope_theta)
        alpha, beta = precompute_alpha_beta(q_np, mu_np, config.d_rope)
        if is_contig:
            p0, br = (int(pos_arr[0]) if pos_arr.size else 0), config.block_r
            c_hi, c_lo = make_inv_freq_dekker(inv_f)
            cos_step, sin_step = make_step_tables(br, inv_f)
            for t0 in range(0, t_len, br):
                t1 = min(t0 + br, t_len)
                c0, s0 = dekker_fma_cos_sin(p0 + t0, c_hi, c_lo)
                a0, b0 = alpha * c0[None, None, :] + beta * s0[None, None, :], beta * c0[None, None, :] - alpha * s0[None, None, :]
                logits[:, :, t0:t1] += (np.einsum("hgd,kd->hgk", a0, cos_step[: t1 - t0], optimize=True) + np.einsum("hgd,kd->hgk", b0, sin_step[: t1 - t0], optimize=True)).astype(np.float32)
        else:
            cos_t, sin_t = compute_rope_cos_sin_exact(pos_arr, inv_f)
            logits += (np.einsum("hgd,td->hgt", alpha, cos_t, optimize=True) + np.einsum("hgd,td->hgt", beta, sin_t, optimize=True)).astype(np.float32)
    if include_nope_const_bias and config.d_nope > 0:
        logits += np.einsum("hgd,hd->hg", q_np[..., config.d_rope :], mu_np[:, config.d_rope :]).astype(np.float32)[:, :, None]
    logits *= np.float32(1.0 / math.sqrt(float(dim)))
    return _maybe_to_torch(logits, q_post)


def _is_cuda_tensor(x: Any) -> bool:
    t = _get_loaded_torch()
    return bool(t is not None and isinstance(x, t.Tensor) and x.is_cuda)


def triton_sm120_available(*, min_sm: Tuple[int, int] = (12, 0)) -> bool:
    t = _get_loaded_torch()
    if t is None:
        try:
            import torch as t
        except ImportError:
            return False
    if not t.cuda.is_available() or importlib.util.find_spec("triton") is None:
        return False
    try:
        return tuple(int(v) for v in t.cuda.get_device_capability()) >= min_sm
    except Exception:
        return False


def score_a3_folded_triton(
    q_post: Any, cache: EncodedProKvE8pCache, mu_k: Any, pos_offset: Any, config: ProKvE8pConfig,
    *, fallback_to_reference: bool = True, include_nope_const_bias: bool = True,
    tf: Optional[Keyed2RTransform] = None, return_telemetry: bool = False,
) -> Any:
    """SM120 Triton A3_folded dispatcher (lazily imported; zero CPU round-trip on CUDA)."""
    e8_src = cache.packed_codes if cache.packed_codes is not None else cache.q_e8
    all_cuda = all(_is_cuda_tensor(x) for x in (q_post, mu_k, e8_src, cache.scales_f16))
    sm120_ok = triton_sm120_available() if all_cuda else False
    reason = "non_cuda_inputs" if not all_cuda else "triton_sm120_unavailable"
    if all_cuda and sm120_ok:
        import torch
        from .prokv_e8p_triton import get_keyed2r_ut_cuda, launch_a3_folded_triton_scores

        u_t = get_keyed2r_ut_cuda(tf or Keyed2RTransform(config.head_dim, config.key), q_post.device)
        q_folded = torch.matmul(q_post.to(torch.float32), u_t).contiguous()
        try:
            logits = launch_a3_folded_triton_scores(q_folded, q_post, mu_k, e8_src, cache.scales_f16, pos_offset, config, include_nope_const_bias=include_nope_const_bias)
            return (logits, {"backend": "triton_sm120", "mode": config.mode, "packed": bool(e8_src.dtype == torch.uint8)}) if return_telemetry else logits
        except ValueError as exc:
            if "non_contiguous_positions_require_reference_or_gather" not in str(exc) or not fallback_to_reference:
                raise
            reason = "non_contiguous_positions_require_reference_or_gather"
    if not fallback_to_reference:
        raise RuntimeError(f"SM120 Triton A3_folded kernel unavailable ({reason})")
    logits = score_a3_folded_reference(q_post, cache, mu_k, pos_offset, config, tf=tf, include_nope_const_bias=include_nope_const_bias)
    return (logits, {"backend": "reference_cpu", "mode": config.mode, "reason": reason}) if return_telemetry else logits
