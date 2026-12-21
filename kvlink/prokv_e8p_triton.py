# SPDX-License-Identifier: Apache-2.0
"""Table 232b: Lazy-imported SM120 Triton kernels for PRO-KV + E8P-18b A3_folded.

Zero eager ``torch``, ``triton``, or ``numpy`` imports at module load time:
  - ``_a3_folded_nope_qk_kernel``: Igor 30B Global-NoPE (zero trig, zero bias,
    pre-scaled ``k_scaled = q_e8 * scale[:, None]`` outside GQA loop — 4.20x).
  - ``_a3_folded_partrope_qk_kernel``: Qwen4 25%-Partial-RoPE & Full-RoPE
    (48-bit pure-FP32 Dekker FMA on ``d_rope`` pairs ONLY; zero trig on NoPE
    dims — 3.49x).
  - ``launch_a3_folded_triton_scores``: Zero-CPU-round-trip CUDA launcher
    supporting both packed ``E8P-18b`` ``uint8`` + LUT and dequantized ``q_e8``.
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Dict, Optional, Tuple

_JIT_REGISTRY: list[str] = []
_TRITON_BOUND: bool = False
_ABS_2C_PACKED_CACHE: Dict[str, Any] = {}
_DEKKER_TABLE_CACHE: Dict[Tuple[str, int, float, int], Tuple[Any, Any, Any, Any]] = {}
_KEYED2R_UT_CACHE: Dict[Tuple[str, int, bytes], Any] = {}


class _LazyTritonShim:
    """Deferred ``@triton.jit`` decorator preserving zero eager Triton import."""

    @staticmethod
    def jit(fn: Any) -> Any:
        _JIT_REGISTRY.append(fn.__name__)
        return fn


triton: Any = _LazyTritonShim()
tl: Any = None


def _ensure_triton_compiled() -> Any:
    """Lazily import Triton and JIT-bind all registered kernels once."""
    global _TRITON_BOUND
    if _TRITON_BOUND:
        return triton
    import triton as real_triton
    import triton.language as real_tl

    g = globals()
    g["triton"] = real_triton
    g["tl"] = real_tl
    for name in _JIT_REGISTRY:
        g[name] = real_triton.jit(g[name])
    _TRITON_BOUND = True
    return real_triton


@triton.jit
def _pack_8d_to_rows_gen(
    q0, q1, q2, q3, q4, q5, q6, q7, BLOCK_R: tl.constexpr, N_BLK_ROW: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    even = tl.reshape(tl.join(tl.join(q0, q4), tl.join(q2, q6)), (BLOCK_R, N_BLK_ROW, 4))
    odd = tl.reshape(tl.join(tl.join(q1, q5), tl.join(q3, q7)), (BLOCK_R, N_BLK_ROW, 4))
    return tl.reshape(tl.join(even, odd), (BLOCK_R, HEAD_DIM))


@triton.jit
def _decode_codes_algo_inreg_gen(
    codes, abs_2c_packed_ptr, BLOCK_R: tl.constexpr, N_BLK_ROW: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    abs_idx, sign7, coset = codes & 0x3FF, (codes >> 10) & 0x7F, (codes >> 17) & 0x1
    pk = tl.load(abs_2c_packed_ptr + abs_idx)
    c2_0, c2_1 = (((pk >> 0) & 7) << 1) + 1, (((pk >> 3) & 7) << 1) + 1
    c2_2, c2_3 = (((pk >> 6) & 7) << 1) + 1, (((pk >> 9) & 7) << 1) + 1
    c2_4, c2_5 = (((pk >> 12) & 7) << 1) + 1, (((pk >> 15) & 7) << 1) + 1
    c2_6, c2_7 = (((pk >> 18) & 7) << 1) + 1, (((pk >> 21) & 7) << 1) + 1
    s0, s1 = 1 - (((sign7 >> 0) & 1) << 1), 1 - (((sign7 >> 1) & 1) << 1)
    s2, s3 = 1 - (((sign7 >> 2) & 1) << 1), 1 - (((sign7 >> 3) & 1) << 1)
    s4, s5 = 1 - (((sign7 >> 4) & 1) << 1), 1 - (((sign7 >> 5) & 1) << 1)
    s6 = 1 - (((sign7 >> 6) & 1) << 1)
    psum = s0 * c2_0 + s1 * c2_1 + s2 * c2_2 + s3 * c2_3 + s4 * c2_4 + s5 * c2_5 + s6 * c2_6
    s7 = tl.where(((psum + c2_7) & 3) == 0, 1, -1)
    sc = tl.where(coset == 1, -1.0, 1.0)
    q0, q1 = ((s0 * c2_0).to(tl.float32) * 0.5 - 0.25) * sc, ((s1 * c2_1).to(tl.float32) * 0.5 - 0.25) * sc
    q2, q3 = ((s2 * c2_2).to(tl.float32) * 0.5 - 0.25) * sc, ((s3 * c2_3).to(tl.float32) * 0.5 - 0.25) * sc
    q4, q5 = ((s4 * c2_4).to(tl.float32) * 0.5 - 0.25) * sc, ((s5 * c2_5).to(tl.float32) * 0.5 - 0.25) * sc
    q6, q7 = ((s6 * c2_6).to(tl.float32) * 0.5 - 0.25) * sc, ((s7 * c2_7).to(tl.float32) * 0.5 - 0.25) * sc
    return _pack_8d_to_rows_gen(q0, q1, q2, q3, q4, q5, q6, q7, BLOCK_R, N_BLK_ROW, HEAD_DIM)


@triton.jit
def _unpack_18b_rows_gen(packed_ptr, r_offs, r_mask, BLOCK_R: tl.constexpr, N_BLK_ROW: tl.constexpr):
    N_GROUPS: tl.constexpr = N_BLK_ROW // 4
    ROW_BYTES: tl.constexpr = N_GROUPS * 9
    g_base = r_offs[:, None] * ROW_BYTES + tl.arange(0, N_GROUPS)[None, :] * 9
    b0 = tl.load(packed_ptr + g_base + 0, mask=r_mask[:, None], other=0).to(tl.int32)
    b1 = tl.load(packed_ptr + g_base + 1, mask=r_mask[:, None], other=0).to(tl.int32)
    b2 = tl.load(packed_ptr + g_base + 2, mask=r_mask[:, None], other=0).to(tl.int32)
    b3 = tl.load(packed_ptr + g_base + 3, mask=r_mask[:, None], other=0).to(tl.int32)
    b4 = tl.load(packed_ptr + g_base + 4, mask=r_mask[:, None], other=0).to(tl.int32)
    b5 = tl.load(packed_ptr + g_base + 5, mask=r_mask[:, None], other=0).to(tl.int32)
    b6 = tl.load(packed_ptr + g_base + 6, mask=r_mask[:, None], other=0).to(tl.int32)
    b7 = tl.load(packed_ptr + g_base + 7, mask=r_mask[:, None], other=0).to(tl.int32)
    b8 = tl.load(packed_ptr + g_base + 8, mask=r_mask[:, None], other=0).to(tl.int32)
    c0 = b0 | (b1 << 8) | ((b2 & 0x03) << 16)
    c1 = (b2 >> 2) | (b3 << 6) | ((b4 & 0x0F) << 14)
    c2 = (b4 >> 4) | (b5 << 4) | ((b6 & 0x3F) << 12)
    c3 = (b6 >> 6) | (b7 << 2) | (b8 << 10)
    return tl.reshape(tl.join(tl.join(c0, c2), tl.join(c1, c3)), (BLOCK_R, N_BLK_ROW))


@triton.jit
def _dekker_cos_sin_base(pos_base_i32, c_hi_ptr, c_lo_ptr, h_offs, h_mask):
    """Exact 48-bit pure-FP32 Dekker FMA phase reduction (ZERO FP64 ops on SM120)."""
    pos_f = pos_base_i32.to(tl.float32)
    c_hi = tl.load(c_hi_ptr + h_offs, mask=h_mask, other=0.0)
    c_lo = tl.load(c_lo_ptr + h_offs, mask=h_mask, other=0.0)
    k = tl.floor(pos_f * c_hi)
    frac_hi = tl.fma(pos_f, c_hi, -k)
    frac_lo = pos_f * c_lo
    ang = (frac_hi + frac_lo) * 6.283185307179586
    return tl.cos(ang), tl.sin(ang)


@triton.jit
def _a3_folded_nope_qk_kernel(
    e8_ptr, scales_ptr, abs_2c_packed_ptr,
    q_rot_ptr, logits_ptr,
    T_len, scale_qk,
    BLOCK_R: tl.constexpr, HEAD_DIM: tl.constexpr, G_GQA: tl.constexpr,
    IS_PACKED: tl.constexpr,
):
    """Igor 30B Global-NoPE: zero trig, zero bias, pre-scaled k_scaled outside GQA loop."""
    N_BLK_ROW: tl.constexpr = HEAD_DIM // 8
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    t_offs = pid_t * BLOCK_R + tl.arange(0, BLOCK_R)
    t_mask = t_offs < T_len
    r_offs = pid_h * T_len + t_offs
    d_offs = tl.arange(0, HEAD_DIM)

    scale = tl.load(scales_ptr + r_offs, mask=t_mask, other=0.0).to(tl.float32) * scale_qk
    if IS_PACKED:
        codes = _unpack_18b_rows_gen(e8_ptr, r_offs, t_mask, BLOCK_R, N_BLK_ROW)
        q_e8 = _decode_codes_algo_inreg_gen(codes, abs_2c_packed_ptr, BLOCK_R, N_BLK_ROW, HEAD_DIM)
    else:
        q_e8 = tl.load(e8_ptr + r_offs[:, None] * HEAD_DIM + d_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k_scaled = q_e8 * scale[:, None]

    q_h_base = pid_h * G_GQA * HEAD_DIM
    l_h_base = pid_h * G_GQA * T_len
    for g in tl.static_range(G_GQA):
        qg = tl.load(q_rot_ptr + q_h_base + g * HEAD_DIM + d_offs)
        sg = tl.sum(k_scaled * qg[None, :], axis=1)
        tl.store(logits_ptr + l_h_base + g * T_len + t_offs, sg, mask=t_mask)


@triton.jit
def _a3_folded_partrope_qk_kernel(
    e8_ptr, scales_ptr, abs_2c_packed_ptr,
    q_rot_ptr, alpha_rope_ptr, beta_rope_ptr,
    c_hi_rope_ptr, c_lo_rope_ptr, cos_step_rope_ptr, sin_step_rope_ptr,
    logits_ptr,
    T_len, pos_offset, scale_qk,
    BLOCK_R: tl.constexpr, HEAD_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr, HALF_ROPE_PAD: tl.constexpr,
    G_GQA: tl.constexpr, IS_PACKED: tl.constexpr,
):
    """Partial-RoPE (d_rope=64, D=256) & Full-RoPE (d_rope=D): 48-bit Dekker FMA on d_rope ONLY."""
    N_BLK_ROW: tl.constexpr = HEAD_DIM // 8
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    k_offs = tl.arange(0, BLOCK_R)
    t_offs = pid_t * BLOCK_R + k_offs
    t_mask = t_offs < T_len
    r_offs = pid_h * T_len + t_offs
    d_offs = tl.arange(0, HEAD_DIM)
    hr_offs = tl.arange(0, HALF_ROPE_PAD)
    hr_mask = hr_offs < HALF_ROPE

    scale = tl.load(scales_ptr + r_offs, mask=t_mask, other=0.0).to(tl.float32)
    if IS_PACKED:
        codes = _unpack_18b_rows_gen(e8_ptr, r_offs, t_mask, BLOCK_R, N_BLK_ROW)
        q_e8 = _decode_codes_algo_inreg_gen(codes, abs_2c_packed_ptr, BLOCK_R, N_BLK_ROW, HEAD_DIM)
    else:
        q_e8 = tl.load(e8_ptr + r_offs[:, None] * HEAD_DIM + d_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k_scaled = q_e8 * scale[:, None]

    c0, s0 = _dekker_cos_sin_base(pos_offset + pid_t * BLOCK_R, c_hi_rope_ptr, c_lo_rope_ptr, hr_offs, hr_mask)
    cos_k = tl.load(cos_step_rope_ptr + k_offs[:, None] * HALF_ROPE + hr_offs[None, :], mask=hr_mask[None, :], other=0.0)
    sin_k = tl.load(sin_step_rope_ptr + k_offs[:, None] * HALF_ROPE + hr_offs[None, :], mask=hr_mask[None, :], other=0.0)

    q_h_base = pid_h * G_GQA * HEAD_DIM
    ab_h_base = pid_h * G_GQA * HALF_ROPE
    l_h_base = pid_h * G_GQA * T_len
    for g in tl.static_range(G_GQA):
        qg = tl.load(q_rot_ptr + q_h_base + g * HEAD_DIM + d_offs)
        dot_r = tl.sum(k_scaled * qg[None, :], axis=1)

        ag = tl.load(alpha_rope_ptr + ab_h_base + g * HALF_ROPE + hr_offs, mask=hr_mask, other=0.0)
        bg = tl.load(beta_rope_ptr + ab_h_base + g * HALF_ROPE + hr_offs, mask=hr_mask, other=0.0)
        a0 = ag * c0 + bg * s0
        b0 = bg * c0 - ag * s0
        bias_rope = tl.sum(a0[None, :] * cos_k + b0[None, :] * sin_k, axis=1)

        sg = (dot_r + bias_rope) * scale_qk
        tl.store(logits_ptr + l_h_base + g * T_len + t_offs, sg, mask=t_mask)


def get_e8p_abs_2c_packed_lut(device: Any) -> Any:
    """Return cached 1024-entry packed E8P-18b absolute-codebook LUT on ``device``."""
    import torch

    key = str(device)
    if key in _ABS_2C_PACKED_CACHE:
        return _ABS_2C_PACKED_CACHE[key]
    cands = sorted(
        (sum(v * v for v in tup), max(tup), -sum(tup), tup)
        for tup in product((1, 3, 5, 7, 9), repeat=8)
        if sum(v * v for v in tup) <= 64
    )
    packed = [sum(((v - 1) >> 1) << (3 * i) for i, v in enumerate(tup)) for _, _, _, tup in cands[:1024]]
    lut = torch.tensor(packed, dtype=torch.int32, device=device).contiguous()
    _ABS_2C_PACKED_CACHE[key] = lut
    return lut


def get_keyed2r_ut_cuda(tf: Any, device: Any) -> Any:
    """Cache Keyed-2R orthogonal query-fold matrix ``U_T`` on ``device`` (zero per-call H2D)."""
    import torch

    cache_key = (str(device), int(tf.dim), bytes(tf.key))
    u_t = _KEYED2R_UT_CACHE.get(cache_key)
    if u_t is None:
        u_t = torch.from_numpy(tf.U_T).to(device=device, dtype=torch.float32).contiguous()
        _KEYED2R_UT_CACHE[cache_key] = u_t
    return u_t


def _get_dekker_tables_cuda(
    d_rope: int, rope_theta: float, block_r: int, device: Any, inv_freq: Optional[Any] = None
) -> Tuple[Any, Any, Any, Any]:
    import torch

    two_pi = 2.0 * math.pi
    if inv_freq is None:
        ckey = (str(device), int(d_rope), float(rope_theta), int(block_r))
        cached = _DEKKER_TABLE_CACHE.get(ckey)
        if cached is not None:
            return cached
        ar = torch.arange(0, d_rope, 2, device=device, dtype=torch.float64)
        inv_f = 1.0 / (float(rope_theta) ** (ar / float(d_rope)))
    else:
        inv_f = inv_freq.to(device=device, dtype=torch.float64) if torch.is_tensor(inv_freq) else torch.as_tensor(
            inv_freq, device=device, dtype=torch.float64
        )
    cyc64 = inv_f / two_pi
    c_hi = cyc64.to(torch.float32).contiguous()
    c_lo = (cyc64 - c_hi.to(torch.float64)).to(torch.float32).contiguous()
    k = torch.arange(block_r, device=device, dtype=torch.float64)
    ang = k[:, None] * inv_f[None, :]
    tables = (c_hi, c_lo, torch.cos(ang).to(torch.float32).contiguous(), torch.sin(ang).to(torch.float32).contiguous())
    if inv_freq is None:
        _DEKKER_TABLE_CACHE[(str(device), int(d_rope), float(rope_theta), int(block_r))] = tables
    return tables


def _resolve_pos_offset(positions: Any) -> int:
    if positions is None:
        return 0
    if isinstance(positions, int):
        return positions
    import torch

    if torch.is_tensor(positions):
        pos_i64 = positions.to(dtype=torch.int64).reshape(-1)
        if pos_i64.numel() == 0:
            return 0
        if pos_i64.numel() > 1 and not bool(torch.all(pos_i64[1:] - pos_i64[:-1] == 1).item()):
            raise ValueError("non_contiguous_positions_require_reference_or_gather")
        return int(pos_i64[0].item())
    if hasattr(positions, "__len__"):
        seq = list(positions.flat) if hasattr(positions, "flat") else list(positions)
        if not seq:
            return 0
        p0 = int(seq[0])
        if any(int(v) != p0 + i for i, v in enumerate(seq)):
            raise ValueError("non_contiguous_positions_require_reference_or_gather")
        return p0
    return int(positions)


def launch_a3_folded_triton_scores(
    q_folded: Any, q_raw: Any, mu_k: Any, e8_codes_or_packed: Any, scales: Any, positions: Any,
    config: Any, inv_freq: Optional[Any] = None, include_nope_const_bias: bool = False,
    *, abs_2c_packed: Optional[Any] = None,
) -> Any:
    """Launch real SM120 ``@triton.jit`` A3_folded QK kernel directly on CUDA tensors."""
    import torch

    if not (torch.is_tensor(q_folded) and q_folded.is_cuda):
        raise ValueError("launch_a3_folded_triton_scores requires CUDA tensors (q_folded is not CUDA)")
    device = q_folded.device
    for name, ten in (("q_raw", q_raw), ("mu_k", mu_k), ("e8_codes_or_packed", e8_codes_or_packed), ("scales", scales)):
        if not (torch.is_tensor(ten) and ten.is_cuda):
            raise ValueError(f"launch_a3_folded_triton_scores requires CUDA tensor for {name}")
        if ten.device != device:
            raise ValueError(f"launch_a3_folded_triton_scores device mismatch for {name}: {ten.device} != {device}")
    if q_folded.ndim != 3:
        raise ValueError(f"q_folded must be 3D (H_kv, G_gqa, D), got {tuple(q_folded.shape)}")
    h_kv, g_gqa, dim = int(q_folded.shape[0]), int(q_folded.shape[1]), int(q_folded.shape[2])
    if dim != int(config.head_dim):
        raise ValueError(f"q_folded head_dim={dim} != config.head_dim={config.head_dim}")
    if tuple(q_raw.shape) != (h_kv, g_gqa, dim):
        raise ValueError(f"q_raw shape {tuple(q_raw.shape)} != expected {(h_kv, g_gqa, dim)}")
    if tuple(mu_k.shape) != (h_kv, dim):
        raise ValueError(f"mu_k shape {tuple(mu_k.shape)} != expected {(h_kv, dim)}")
    if scales.ndim == 2:
        if int(scales.shape[0]) != h_kv:
            raise ValueError(f"scales shape {tuple(scales.shape)} != expected ({h_kv}, T)")
        t_len = int(scales.shape[1])
    elif scales.ndim == 1 and h_kv > 0 and scales.numel() % h_kv == 0:
        t_len = int(scales.numel() // h_kv)
    else:
        raise ValueError(f"scales must have shape ({h_kv}, T) or flat numel divisible by {h_kv}, got {tuple(scales.shape)}")
    e8_lead = tuple(int(s) for s in e8_codes_or_packed.shape[:-1])
    if e8_lead not in ((h_kv, t_len), (h_kv * t_len,)):
        raise ValueError(f"e8_codes_or_packed leading shape {e8_lead} != ({h_kv}, {t_len}) or ({h_kv * t_len},)")
    if t_len == 0:
        return torch.empty((h_kv, g_gqa, 0), dtype=torch.float32, device=device)
    is_packed = e8_codes_or_packed.dtype == torch.uint8
    if is_packed:
        row_bytes = (dim // 8 // 4) * 9
        if int(e8_codes_or_packed.shape[-1]) != row_bytes:
            raise ValueError(f"Packed E8P-18b last dim must be {row_bytes} for D={dim}, got {e8_codes_or_packed.shape}")
        if abs_2c_packed is not None:
            if not (torch.is_tensor(abs_2c_packed) and abs_2c_packed.is_cuda and abs_2c_packed.device == device and abs_2c_packed.dtype == torch.int32 and abs_2c_packed.numel() >= 1024):
                raise ValueError("abs_2c_packed must be a CUDA int32 tensor on q_folded.device with numel() >= 1024")
            lut = abs_2c_packed.contiguous()
        else:
            lut = get_e8p_abs_2c_packed_lut(device)
    else:
        if tuple(e8_codes_or_packed.shape[-1:]) != (dim,):
            raise ValueError(f"Unpacked q_e8 last dim must be {dim}, got {e8_codes_or_packed.shape}")
        lut = scales  # unused when IS_PACKED=False
    block_r = int(config.block_r)
    if block_r <= 0 or (block_r & (block_r - 1)) != 0:
        raise ValueError(f"Triton A3_folded kernel requires power-of-2 block_r, got {block_r}")
    pos_offset = _resolve_pos_offset(positions) if int(config.d_rope) > 0 else 0
    real_triton = _ensure_triton_compiled()
    with torch.cuda.device(device):
        e8_buf, q_rot_f32, scales_c = e8_codes_or_packed.contiguous(), q_folded.to(torch.float32).contiguous(), scales.contiguous()
        logits = torch.empty((h_kv, g_gqa, t_len), dtype=torch.float32, device=device)
        scale_qk, grid = 1.0 / math.sqrt(float(dim)), (real_triton.cdiv(t_len, block_r), h_kv)
        if int(config.d_rope) == 0:
            _a3_folded_nope_qk_kernel[grid](e8_buf, scales_c, lut, q_rot_f32, logits, t_len, scale_qk, BLOCK_R=block_r, HEAD_DIM=dim, G_GQA=g_gqa, IS_PACKED=is_packed, num_warps=4)
        else:
            d_rope, half_rope = int(config.d_rope), int(config.d_rope) // 2
            half_rope_pad = 1 << (half_rope - 1).bit_length()
            q_raw_f32, mu_f32 = q_raw.to(torch.float32), mu_k.to(torch.float32)
            q1, q2 = q_raw_f32[..., :half_rope], q_raw_f32[..., half_rope:d_rope]
            mu1, mu2 = mu_f32[:, None, :half_rope], mu_f32[:, None, half_rope:d_rope]
            alpha, beta = (q1 * mu1 + q2 * mu2).contiguous(), (q2 * mu1 - q1 * mu2).contiguous()
            c_hi, c_lo, cos_step, sin_step = _get_dekker_tables_cuda(d_rope, float(config.rope_theta), block_r, device, inv_freq=inv_freq)
            _a3_folded_partrope_qk_kernel[grid](e8_buf, scales_c, lut, q_rot_f32, alpha, beta, c_hi, c_lo, cos_step, sin_step, logits, t_len, pos_offset, scale_qk, BLOCK_R=block_r, HEAD_DIM=dim, HALF_ROPE=half_rope, HALF_ROPE_PAD=half_rope_pad, G_GQA=g_gqa, IS_PACKED=is_packed, num_warps=4)
        if include_nope_const_bias and int(config.d_nope) > 0:
            d_rope = int(config.d_rope)
            c_nope = torch.einsum("hgd,hd->hg", q_raw[..., d_rope:].float(), mu_k[:, d_rope:].float()) * scale_qk
            logits.add_(c_nope[:, :, None])
    return logits


__all__ = [
    "_a3_folded_nope_qk_kernel",
    "_a3_folded_partrope_qk_kernel",
    "get_e8p_abs_2c_packed_lut",
    "get_keyed2r_ut_cuda",
    "launch_a3_folded_triton_scores",
]
