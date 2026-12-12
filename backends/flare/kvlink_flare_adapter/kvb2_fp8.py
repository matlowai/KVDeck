"""KVB2-FP8 Split-Precision Binary Codec for KVLink × Flare (Qwen4-35B-A3B SM120).

Exploits Qwen4's 25% Partial RoPE to eliminate double FP8 quantization error on brick mount:
  - QSA `K` rotary dims `0..63` (`rotary_dim=64`) stored in **BF16 pre-RoPE** (2 bytes/elem)
  - QSA `K` NoPE dims `64..255` (`192` dims) stored directly in calibrated **FP8 E4M3FN** (1 byte/elem)
  - QSA `V` (100% NoPE, `256` dims) stored directly in calibrated **FP8 E4M3FN** (1 byte/elem)
  - `compressed_k_cache`: `16` pooled 4-token records per 64-token page in **BF16**
  - Optional `STATE_ROWS`: `gdn.{L}.recurrent` FP32 (`32x128x128`), `gdn.{L}.conv1d` BF16,
    `ple_history` (`2x int64`), `consumed_tokens`, `rope_delta`, plus optional `ple_conv` / `last_hidden`
  - Header captures `orig_pos_offset (u32)`, `page_tokens (u32=64)`, `align_kpool4 (u8)`,
    `model_arch_id`, canonical `core_parameters_json` (for zero cross-scale manifold leak!),
    global + per-layer `k_descale` / `v_descale`
  - Trailer appends `xxh3_64` (when `xxhash` is installed, else `0` with flag cleared) + mandatory `sha256`.

Pure Python stdlib (zero external dependencies required).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .client import normalize_core_parameters

try:
    import xxhash as _xxhash  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure stdlib default path
    _xxhash = None

KVB2_MAGIC: bytes = b"KVB2"
KVB2_VERSION: int = 2

FLAG_HAS_STATE_ROWS: int = 1 << 0
FLAG_HAS_COMPRESSED_K: int = 1 << 1
FLAG_HAS_XXH3_64: int = 1 << 2

# Fixed 64-byte little-endian binary header:
#   4s : magic ("KVB2")
#   H  : version (2)
#   H  : flags
#   I  : orig_pos_offset (u32)
#   I  : n_tokens (u32)
#   I  : page_tokens (u32, default 64)
#   B  : align_kpool4 (u8, 0 or 1)
#   B  : n_qsa_layers (u8, default 10)
#   B  : n_gdn_layers (u8, default 30)
#   B  : n_kv_heads (u8, default 2)
#   H  : head_dim (u16, default 256)
#   H  : rotary_dim (u16, default 64)
#   H  : compressed_records_per_page (u16, default 16)
#   H  : compressed_head_dim (u16, default 128)
#   f  : k_descale (f32 global default)
#   f  : v_descale (f32 global default)
#   H  : model_arch_id_len (u16)
#   H  : reserved0 (u16)
#   I  : core_params_json_len (u32)
#   I  : extra_meta_json_len (u32)
#   Q  : payload_bytes (u64)
#   4s : reserved1 (4 bytes)
# Total = 4+2+2 + 4+4+4 + 1+1+1+1 + 2+2+2+2 + 4+4 + 2+2 + 4+4 + 8 + 4 = 64 bytes!
_HEADER_STRUCT = struct.Struct("<4sHHIIIBBBBHHHHffHHIIQ4s")
assert _HEADER_STRUCT.size == 64

_LAYER_HDR_STRUCT = struct.Struct("<HffQQQQ")  # layer_id, k_descale, v_descale, len_k_rot, len_k_nope, len_v, len_comp_k
_STATE_META_STRUCT = struct.Struct("<qqqqHHIQQ")
# consumed_tokens(i64), rope_delta(i64), ple_hist0(i64), ple_hist1(i64),
# n_gdn_state_layers(u16), reserved(u16), gdn_rec_shape_meta_len(u32), len_ple_conv(u64), len_last_hidden(u64)
_GDN_LAYER_HDR_STRUCT = struct.Struct("<HQQ")  # layer_id(u16), len_recurrent_fp32(u64), len_conv1d_bf16(u64)
_TRAILER_STRUCT = struct.Struct("<Q32s")       # xxh3_64(u64) + sha256(32 bytes) = 40 bytes


class KVB2Error(ValueError):
    """Base exception for KVB2-FP8 codec errors."""


class KVB2FormatError(KVB2Error):
    """Raised when magic, version, geometry, or framing is invalid."""


class KVB2IntegrityError(KVB2Error):
    """Raised when sha256 or xxh3_64 integrity verification fails."""


class KVB2CompatibilityError(KVB2Error):
    """Raised when model architecture or page/kpool layout does not match."""


class KVB2CoreParameterMismatchError(KVB2CompatibilityError):
    """Raised when `core_parameters` (e.g. `steering_scale`) do not match — blocking manifold leaks."""


# ---------------------------------------------------------------------------
# Pure-Python BF16 & FP8 E4M3FN Reference Converters (Zero GPU / Zero NumPy)
# ---------------------------------------------------------------------------

def f32_to_bf16_u16(value: float) -> int:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:  # NaN -> quiet NaN
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(bf16: int) -> float:
    bits = (int(bf16) & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_to_fp8_e4m3fn_u8(value: float) -> int:
    """IEEE/OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, max finite=448.0, no Inf, NaN=0x7F/0xFF)."""
    f = float(value)
    if math.isnan(f):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, f) < 0.0 else 0
    ax = abs(f)
    if ax >= 448.0:
        return sign | 0x7E  # saturating finite max (448.0)
    if ax == 0.0:
        return sign
    # Subnormal range: < 2^-6 = 1/64
    if ax < 2.0 ** -6:
        # Subnormal value = mant * 2^-9
        mant = int(round(ax / (2.0 ** -9)))
        if mant <= 0:
            return sign
        if mant >= 8:
            return sign | (1 << 3)  # promotes to smallest normal 2^-6
        return sign | (mant & 0x7)
    exp_unbiased = int(math.floor(math.log2(ax)))
    exp_field = exp_unbiased + 7
    if exp_field >= 15:
        # exp_field == 15 only allows mantissa 0..6 (7 is NaN), max = 1.75 * 2^8 = 448
        mant = int(round((ax / (2.0 ** 8) - 1.0) * 8.0))
        mant = max(0, min(6, mant))
        return sign | (15 << 3) | mant
    frac = ax / (2.0 ** exp_unbiased) - 1.0
    mant = int(round(frac * 8.0))
    if mant == 8:
        mant = 0
        exp_field += 1
        if exp_field == 15:
            return sign | (15 << 3) | 0
    return sign | ((exp_field & 0xF) << 3) | (mant & 0x7)


def fp8_e4m3fn_u8_to_f32(byte_val: int) -> float:
    b = int(byte_val) & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        return sign * (mant * (2.0 ** -9))
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def pack_bf16_list(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def unpack_bf16_list(raw: bytes) -> List[float]:
    if len(raw) % 2 != 0:
        raise KVB2FormatError(f"BF16 buffer length must be even, got {len(raw)}")
    n = len(raw) // 2
    return [bf16_u16_to_f32(u) for u in struct.unpack(f"<{n}H", raw)]


def pack_fp8_e4m3_list(values: Sequence[float], descale: float = 1.0) -> bytes:
    if descale <= 0.0 or not math.isfinite(descale):
        raise ValueError(f"descale must be positive finite float, got {descale!r}")
    inv = 1.0 / float(descale)
    return bytes(f32_to_fp8_e4m3fn_u8(v * inv) for v in values)


def unpack_fp8_e4m3_list(raw: bytes, descale: float = 1.0) -> List[float]:
    return [fp8_e4m3fn_u8_to_f32(b) * float(descale) for b in raw]


# ---------------------------------------------------------------------------
# Canonical core_parameters Serialization & Bit-Exact Matching
# ---------------------------------------------------------------------------

def serialize_core_parameters_json(core_parameters: Optional[Dict[str, Any]]) -> bytes:
    norm = normalize_core_parameters(core_parameters)
    return json.dumps(norm, sort_keys=True, separators=(",", ":")).encode("utf-8")


def core_parameters_fp32_digest(core_parameters: Optional[Dict[str, Any]]) -> str:
    """BLAKE2b-128 hex digest over sorted key names + exact IEEE-754 FP32 bits (mirrors Helios)."""
    norm = normalize_core_parameters(core_parameters)
    h = hashlib.blake2b(digest_size=16)
    h.update(b"kvb2.core_parameters.v1")
    for k, v in sorted(norm.items()):
        kb = k.encode("utf-8")
        h.update(struct.pack("<I", len(kb)))
        h.update(kb)
        h.update(struct.pack("<f", v))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# KVB2 Data Structures
# ---------------------------------------------------------------------------

@dataclass
class KVB2Header:
    orig_pos_offset: int = 0
    n_tokens: int = 64
    page_tokens: int = 64
    align_kpool4: bool = True
    n_qsa_layers: int = 10
    n_gdn_layers: int = 30
    n_kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    compressed_records_per_page: int = 16
    compressed_head_dim: int = 128
    k_descale: float = 1.0
    v_descale: float = 1.0
    model_arch_id: str = "WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202"
    core_parameters: Dict[str, float] = field(default_factory=lambda: {"steering_scale": 0.0})
    extra_meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.orig_pos_offset < 0 or self.orig_pos_offset > 0xFFFFFFFF:
            raise KVB2FormatError(f"orig_pos_offset out of u32 range: {self.orig_pos_offset}")
        if self.n_tokens <= 0 or self.n_tokens > 0xFFFFFFFF:
            raise KVB2FormatError(f"n_tokens must be positive u32, got {self.n_tokens}")
        if self.page_tokens <= 0 or (self.page_tokens % 4 != 0):
            raise KVB2FormatError(f"page_tokens must be positive multiple of 4, got {self.page_tokens}")
        if self.align_kpool4 and (self.n_tokens % 4 != 0):
            raise KVB2FormatError(
                f"align_kpool4=True requires n_tokens % 4 == 0, got n_tokens={self.n_tokens}"
            )
        if not (0 < self.rotary_dim <= self.head_dim) or (self.rotary_dim % 2 != 0):
            raise KVB2FormatError(
                f"Invalid rotary_dim={self.rotary_dim} / head_dim={self.head_dim}"
            )
        if self.k_descale <= 0.0 or not math.isfinite(self.k_descale):
            raise KVB2FormatError(f"Invalid k_descale={self.k_descale}")
        if self.v_descale <= 0.0 or not math.isfinite(self.v_descale):
            raise KVB2FormatError(f"Invalid v_descale={self.v_descale}")
        if not self.model_arch_id:
            raise KVB2FormatError("model_arch_id must be non-empty")
        self.core_parameters = normalize_core_parameters(self.core_parameters)

    @property
    def n_pages(self) -> int:
        return (self.n_tokens + self.page_tokens - 1) // self.page_tokens

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def core_parameters_json(self) -> str:
        return serialize_core_parameters_json(self.core_parameters).decode("utf-8")


@dataclass
class KVB2QsaLayerData:
    """Split-precision QSA KV tensors for one attention layer."""

    layer_id: int
    k_rotary_bf16: bytes       # pre-RoPE dims 0..rotary_dim-1 in BF16 (2B/elem)
    k_nope_fp8: bytes          # NoPE dims rotary_dim..head_dim-1 in FP8 E4M3FN (1B/elem)
    v_fp8: bytes               # V (all head_dim dims) in FP8 E4M3FN (1B/elem)
    compressed_k_bf16: bytes = b""  # 16 pooled 4-token records/page in BF16
    k_descale: float = 1.0
    v_descale: float = 1.0


@dataclass
class KVB2GdnLayerState:
    """Per-layer GDN recurrent + conv1d state inside optional STATE_ROWS."""

    layer_id: int
    recurrent_fp32: bytes  # e.g. (32, 128, 128) FP32
    conv1d_bf16: bytes     # e.g. (8192, 3+spec) BF16


@dataclass
class KVB2StateRows:
    """Optional contiguous STATE_ROWS continuation snapshot for hybrid Qwen4 GDN+PLE."""

    gdn_layers: List[KVB2GdnLayerState] = field(default_factory=list)
    ple_history: Tuple[int, int] = (0, 0)
    consumed_tokens: int = 0
    rope_delta: int = 0
    ple_conv_bf16: bytes = b""
    last_hidden_bf16: bytes = b""
    gdn_shape_meta: Dict[str, Any] = field(default_factory=lambda: {"recurrent_shape": [32, 128, 128]})


@dataclass
class KVB2Brick:
    header: KVB2Header
    qsa_layers: List[KVB2QsaLayerData]
    state_rows: Optional[KVB2StateRows] = None
    sha256_hex: str = ""
    xxh3_64_hex: str = ""

    def validate_geometry(self) -> None:
        h = self.header
        if len(self.qsa_layers) != h.n_qsa_layers:
            raise KVB2FormatError(
                f"Expected {h.n_qsa_layers} QSA layers, got {len(self.qsa_layers)}"
            )
        expected_k_rot = h.n_tokens * h.n_kv_heads * h.rotary_dim * 2
        expected_k_nope = h.n_tokens * h.n_kv_heads * h.nope_dim * 1
        expected_v = h.n_tokens * h.n_kv_heads * h.head_dim * 1
        expected_comp = h.n_pages * h.compressed_records_per_page * h.compressed_head_dim * 2
        for layer in self.qsa_layers:
            if len(layer.k_rotary_bf16) != expected_k_rot:
                raise KVB2FormatError(
                    f"QSA layer {layer.layer_id}: k_rotary_bf16 is {len(layer.k_rotary_bf16)}B, "
                    f"expected {expected_k_rot}B"
                )
            if len(layer.k_nope_fp8) != expected_k_nope:
                raise KVB2FormatError(
                    f"QSA layer {layer.layer_id}: k_nope_fp8 is {len(layer.k_nope_fp8)}B, "
                    f"expected {expected_k_nope}B"
                )
            if len(layer.v_fp8) != expected_v:
                raise KVB2FormatError(
                    f"QSA layer {layer.layer_id}: v_fp8 is {len(layer.v_fp8)}B, expected {expected_v}B"
                )
            if layer.compressed_k_bf16 and len(layer.compressed_k_bf16) != expected_comp:
                raise KVB2FormatError(
                    f"QSA layer {layer.layer_id}: compressed_k_bf16 is {len(layer.compressed_k_bf16)}B, "
                    f"expected {expected_comp}B"
                )
        if self.state_rows is not None and len(self.state_rows.gdn_layers) != h.n_gdn_layers:
            raise KVB2FormatError(
                f"STATE_ROWS has {len(self.state_rows.gdn_layers)} GDN layers, "
                f"expected header.n_gdn_layers={h.n_gdn_layers}"
            )


def _compute_checksums(data: bytes) -> Tuple[int, bytes, bool]:
    sha_digest = hashlib.sha256(data).digest()
    if _xxhash is not None:
        return int(_xxhash.xxh3_64_intdigest(data)), sha_digest, True
    return 0, sha_digest, False


def dumps_kvb2(brick: KVB2Brick) -> bytes:
    """Serialize a `KVB2Brick` into the binary `KVB2-FP8` wire/disk format with integrity trailer."""
    brick.validate_geometry()
    h = brick.header

    arch_bytes = h.model_arch_id.encode("utf-8")
    if len(arch_bytes) > 0xFFFF:
        raise KVB2FormatError("model_arch_id exceeds 65535 bytes")
    core_bytes = serialize_core_parameters_json(h.core_parameters)
    extra_bytes = json.dumps(h.extra_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")

    # Encode payload
    payload_parts: List[bytes] = []
    has_comp = any(bool(layer.compressed_k_bf16) for layer in brick.qsa_layers)
    for layer in brick.qsa_layers:
        payload_parts.append(
            _LAYER_HDR_STRUCT.pack(
                layer.layer_id,
                float(layer.k_descale),
                float(layer.v_descale),
                len(layer.k_rotary_bf16),
                len(layer.k_nope_fp8),
                len(layer.v_fp8),
                len(layer.compressed_k_bf16),
            )
        )
        payload_parts.append(layer.k_rotary_bf16)
        payload_parts.append(layer.k_nope_fp8)
        payload_parts.append(layer.v_fp8)
        if layer.compressed_k_bf16:
            payload_parts.append(layer.compressed_k_bf16)

    has_state = brick.state_rows is not None
    if has_state:
        sr = brick.state_rows
        assert sr is not None
        shape_meta_bytes = json.dumps(sr.gdn_shape_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload_parts.append(
            _STATE_META_STRUCT.pack(
                int(sr.consumed_tokens),
                int(sr.rope_delta),
                int(sr.ple_history[0]),
                int(sr.ple_history[1]),
                len(sr.gdn_layers),
                0,
                len(shape_meta_bytes),
                len(sr.ple_conv_bf16),
                len(sr.last_hidden_bf16),
            )
        )
        payload_parts.append(shape_meta_bytes)
        payload_parts.append(sr.ple_conv_bf16)
        payload_parts.append(sr.last_hidden_bf16)
        for gl in sr.gdn_layers:
            payload_parts.append(
                _GDN_LAYER_HDR_STRUCT.pack(
                    int(gl.layer_id),
                    len(gl.recurrent_fp32),
                    len(gl.conv1d_bf16),
                )
            )
            payload_parts.append(gl.recurrent_fp32)
            payload_parts.append(gl.conv1d_bf16)

    payload = b"".join(payload_parts)

    flags = 0
    if has_state:
        flags |= FLAG_HAS_STATE_ROWS
    if has_comp:
        flags |= FLAG_HAS_COMPRESSED_K
    if _xxhash is not None:
        flags |= FLAG_HAS_XXH3_64

    fixed_hdr = _HEADER_STRUCT.pack(
        KVB2_MAGIC,
        KVB2_VERSION,
        flags,
        h.orig_pos_offset,
        h.n_tokens,
        h.page_tokens,
        1 if h.align_kpool4 else 0,
        h.n_qsa_layers,
        h.n_gdn_layers,
        h.n_kv_heads,
        h.head_dim,
        h.rotary_dim,
        h.compressed_records_per_page,
        h.compressed_head_dim,
        float(h.k_descale),
        float(h.v_descale),
        len(arch_bytes),
        0,
        len(core_bytes),
        len(extra_bytes),
        len(payload),
        b"\x00\x00\x00\x00",
    )

    body = fixed_hdr + arch_bytes + core_bytes + extra_bytes + payload
    xxh3_val, sha_digest, has_xxh3 = _compute_checksums(body)
    trailer = _TRAILER_STRUCT.pack(xxh3_val if has_xxh3 else 0, sha_digest)
    brick.sha256_hex = sha_digest.hex()
    brick.xxh3_64_hex = f"{xxh3_val:016x}" if has_xxh3 else ""
    return body + trailer


def loads_kvb2(
    raw: bytes,
    *,
    expected_model_arch_id: Optional[str] = None,
    expected_core_parameters: Optional[Dict[str, Any]] = None,
    verify_checksum: bool = True,
) -> KVB2Brick:
    """Deserialize and strictly validate a `KVB2-FP8` binary blob.

    Enforces:
      - `magic == b"KVB2"` and `version == 2`
      - `sha256` (+ `xxh3_64` when present) integrity verification
      - `expected_model_arch_id` compatibility check
      - Bit-exact `expected_core_parameters` check (blocks `steering_scale` manifold cross-contamination!)
    """
    min_size = _HEADER_STRUCT.size + _TRAILER_STRUCT.size
    if len(raw) < min_size:
        raise KVB2FormatError(f"Buffer too small ({len(raw)}B < {min_size}B)")

    body = raw[:-_TRAILER_STRUCT.size]
    trailer = raw[-_TRAILER_STRUCT.size:]
    stored_xxh3, stored_sha = _TRAILER_STRUCT.unpack(trailer)

    (
        magic,
        version,
        flags,
        orig_pos_offset,
        n_tokens,
        page_tokens,
        align_kpool4_u8,
        n_qsa_layers,
        n_gdn_layers,
        n_kv_heads,
        head_dim,
        rotary_dim,
        comp_recs_per_page,
        comp_head_dim,
        k_descale,
        v_descale,
        arch_len,
        _res0,
        core_len,
        extra_len,
        payload_bytes,
        _res1,
    ) = _HEADER_STRUCT.unpack_from(body, 0)

    if magic != KVB2_MAGIC:
        raise KVB2FormatError(f"Invalid KVB2 magic: {magic!r} (expected {KVB2_MAGIC!r})")
    if version != KVB2_VERSION:
        raise KVB2FormatError(f"Unsupported KVB2 version: {version} (expected {KVB2_VERSION})")

    if verify_checksum:
        calc_sha = hashlib.sha256(body).digest()
        if calc_sha != stored_sha:
            raise KVB2IntegrityError(
                f"KVB2 sha256 mismatch: stored={stored_sha.hex()[:16]}.. calc={calc_sha.hex()[:16]}.."
            )
        if (flags & FLAG_HAS_XXH3_64) and _xxhash is not None:
            calc_xxh3 = int(_xxhash.xxh3_64_intdigest(body))
            if calc_xxh3 != stored_xxh3:
                raise KVB2IntegrityError(
                    f"KVB2 xxh3_64 mismatch: stored={stored_xxh3:016x} calc={calc_xxh3:016x}"
                )

    off = _HEADER_STRUCT.size
    expected_body_len = off + arch_len + core_len + extra_len + payload_bytes
    if len(body) != expected_body_len:
        raise KVB2FormatError(f"KVB2 length mismatch: body={len(body)}B expected={expected_body_len}B")

    model_arch_id = body[off : off + arch_len].decode("utf-8")
    off += arch_len
    core_params_raw = json.loads(body[off : off + core_len].decode("utf-8"))
    off += core_len
    extra_meta = json.loads(body[off : off + extra_len].decode("utf-8"))
    off += extra_len

    header = KVB2Header(
        orig_pos_offset=orig_pos_offset,
        n_tokens=n_tokens,
        page_tokens=page_tokens,
        align_kpool4=bool(align_kpool4_u8),
        n_qsa_layers=n_qsa_layers,
        n_gdn_layers=n_gdn_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        compressed_records_per_page=comp_recs_per_page,
        compressed_head_dim=comp_head_dim,
        k_descale=k_descale,
        v_descale=v_descale,
        model_arch_id=model_arch_id,
        core_parameters=core_params_raw,
        extra_meta=extra_meta,
    )

    if expected_model_arch_id is not None and header.model_arch_id != expected_model_arch_id:
        raise KVB2CompatibilityError(
            f"model_arch_id mismatch: brick={header.model_arch_id!r} expected={expected_model_arch_id!r}"
        )

    if expected_core_parameters is not None:
        exp_digest = core_parameters_fp32_digest(expected_core_parameters)
        got_digest = core_parameters_fp32_digest(header.core_parameters)
        if exp_digest != got_digest:
            raise KVB2CoreParameterMismatchError(
                f"core_parameters mismatch (cross-scale manifold leak blocked!): "
                f"brick={header.core_parameters} expected={normalize_core_parameters(expected_core_parameters)}"
            )

    qsa_layers: List[KVB2QsaLayerData] = []
    for _ in range(n_qsa_layers):
        layer_id, lk_desc, lv_desc, len_k_rot, len_k_nope, len_v, len_comp = _LAYER_HDR_STRUCT.unpack_from(body, off)
        off += _LAYER_HDR_STRUCT.size
        k_rot = body[off : off + len_k_rot]
        off += len_k_rot
        k_nope = body[off : off + len_k_nope]
        off += len_k_nope
        v_fp8 = body[off : off + len_v]
        off += len_v
        comp_k = body[off : off + len_comp]
        off += len_comp
        qsa_layers.append(
            KVB2QsaLayerData(
                layer_id=layer_id,
                k_rotary_bf16=k_rot,
                k_nope_fp8=k_nope,
                v_fp8=v_fp8,
                compressed_k_bf16=comp_k,
                k_descale=lk_desc,
                v_descale=lv_desc,
            )
        )

    state_rows: Optional[KVB2StateRows] = None
    if flags & FLAG_HAS_STATE_ROWS:
        (
            consumed_tokens,
            rope_delta,
            ple_h0,
            ple_h1,
            n_gdn_stored,
            _sres,
            shape_meta_len,
            len_ple_conv,
            len_last_hidden,
        ) = _STATE_META_STRUCT.unpack_from(body, off)
        off += _STATE_META_STRUCT.size
        gdn_shape_meta = json.loads(body[off : off + shape_meta_len].decode("utf-8"))
        off += shape_meta_len
        ple_conv = body[off : off + len_ple_conv]
        off += len_ple_conv
        last_hidden = body[off : off + len_last_hidden]
        off += len_last_hidden

        gdn_layers: List[KVB2GdnLayerState] = []
        for _ in range(n_gdn_stored):
            gl_id, len_rec, len_conv = _GDN_LAYER_HDR_STRUCT.unpack_from(body, off)
            off += _GDN_LAYER_HDR_STRUCT.size
            rec = body[off : off + len_rec]
            off += len_rec
            conv = body[off : off + len_conv]
            off += len_conv
            gdn_layers.append(KVB2GdnLayerState(layer_id=gl_id, recurrent_fp32=rec, conv1d_bf16=conv))

        state_rows = KVB2StateRows(
            gdn_layers=gdn_layers,
            ple_history=(ple_h0, ple_h1),
            consumed_tokens=consumed_tokens,
            rope_delta=rope_delta,
            ple_conv_bf16=ple_conv,
            last_hidden_bf16=last_hidden,
            gdn_shape_meta=gdn_shape_meta,
        )

    if off != len(body):
        raise KVB2FormatError(f"Trailing unparsed payload bytes: parsed={off} body={len(body)}")

    brick = KVB2Brick(
        header=header,
        qsa_layers=qsa_layers,
        state_rows=state_rows,
        sha256_hex=stored_sha.hex(),
        xxh3_64_hex=f"{stored_xxh3:016x}" if (flags & FLAG_HAS_XXH3_64) else "",
    )
    brick.validate_geometry()
    return brick


def save_kvb2(path: Union[str, Path], brick: KVB2Brick) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(dumps_kvb2(brick))
    return p


def load_kvb2(
    path: Union[str, Path],
    *,
    expected_model_arch_id: Optional[str] = None,
    expected_core_parameters: Optional[Dict[str, Any]] = None,
    verify_checksum: bool = True,
) -> KVB2Brick:
    raw = Path(path).read_bytes()
    return loads_kvb2(
        raw,
        expected_model_arch_id=expected_model_arch_id,
        expected_core_parameters=expected_core_parameters,
        verify_checksum=verify_checksum,
    )
