"""Pure-Python reference KVB3 container parser/writer, KVB1 reader, and `kvb1_to_kvb3` converter.

Implements the 4 KiB-aligned KVB3 storage specification (`01_STORAGE_TIER_SPEC.md`):
  - 4,096-byte little-endian `kvb3_superblock` with identity hashes (`model_arch_id`,
    `primer_hash`, `params_hash`, `content_hash`, `payload_hash` BLAKE2b-128) and `header_crc32c`.
  - 64-byte fixed `kvb3_section` table (zero-padded to 4 KiB) with per-section 4 KiB-aligned
    offsets, exact unpadded byte counts, and Castagnoli CRC32C checksums.
  - Fail-closed identity, truncation, unknown-major-version, and payload-corruption checks.
  - Magic-dispatching loader supporting both legacy KVB1 (`0x4B564231`) and KVB3 (`KVB3\\0\\0\\0\\0`).
  - Atomic immutable writes (`tmp` -> `fsync` -> `os.replace`).

Stdlib-only (zero GPU or external package requirements).
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

KVB3_ALIGN: int = 4096
KVB3_MAGIC: bytes = b"KVB3\x00\x00\x00\x00"
KVB3_VERSION_MAJOR: int = 3
KVB3_VERSION_MINOR: int = 0
KVB1_MAGIC_LE: bytes = struct.pack("<I", 0x4B564231)  # "1BVK" in LE -> uint32 0x4B564231 ("KVB1")
KVB1_VERSION: int = 1

ENCODING_LLAMA_CPP_GGML: int = 1
ENCODING_FLARE_KVB2_FP8: int = 2

SECTION_FLAG_OPTIONAL: int = 1 << 0
SUPERBLOCK_FLAG_POSITION_BOUND: int = 1 << 0


class KvbSectionKind(IntEnum):
    TOKENS = 1
    ATTN_K = 2
    ATTN_V = 3
    ATTN_KV_GROUP = 4
    IDX_K = 5
    RECR_B = 6
    RECR_A = 7
    RECR_R = 8
    PLE_P = 9
    HOT_GROUPS = 10


KNOWN_SECTION_KINDS = frozenset(int(k) for k in KvbSectionKind)

# Little-endian wire structs matching C++ Kvb3Superblock (136 B payload + 3960 B zero pad = 4096 B)
# and Kvb3Section (64 B).
_SUPERBLOCK_HDR_FMT = "<8sHHIQQIIIIII16s16s16s16s16s"
_SUPERBLOCK_HDR_SIZE = struct.calcsize(_SUPERBLOCK_HDR_FMT)
assert _SUPERBLOCK_HDR_SIZE == 136, f"Expected 136, got {_SUPERBLOCK_HDR_SIZE}"

_SECTION_FMT = "<HHHHIIQQQI20s"
_SECTION_SIZE = struct.calcsize(_SECTION_FMT)
assert _SECTION_SIZE == 64, f"Expected 64, got {_SECTION_SIZE}"


class KvbFormatError(ValueError):
    """Raised when a KVB1/KVB3 file is truncated, corrupt, misaligned, or unsupported."""


class KvbIdentityError(KvbFormatError):
    """Raised when a KVB3 brick fails fail-closed identity matching against live context."""


# Precomputed Castagnoli CRC32C table (polynomial 0x82F63B78, bit-exact with x86 SSE4.2 _mm_crc32_u*)
def _make_crc32c_table() -> Tuple[int, ...]:
    poly = 0x82F63B78
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            if c & 1:
                c = (c >> 1) ^ poly
            else:
                c >>= 1
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Compute Castagnoli CRC32C (matches x86 SSE4.2 `_mm_crc32_u64`/`_mm_crc32_u8` bit-for-bit)."""
    crc = (~seed) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def align_up(n: int, alignment: int = KVB3_ALIGN) -> int:
    return (n + alignment - 1) & ~(alignment - 1)


def blake2b_128(parts: Sequence[bytes | bytearray | memoryview]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p)
    return h.digest()


def hash_identity_tag(text: str | bytes) -> bytes:
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return hashlib.blake2b(raw, digest_size=16).digest()


def compute_token_primer_hash(
    primer_id: str,
    *,
    tokenizer_sha: str,
    primer_token_ids: Sequence[int],
    chat_prefix_token_ids: Sequence[int] = (),
    align_tokens: int = 64,
) -> bytes:
    """Exact token-level 16-byte `primer_hash` covering primer ID, tokenizer, chat prefix, token IDs & alignment.

    Matches `kv_graphrag_os.kvb3_ext.CanonicalPrimer.compute_token_primer_hash` bit-for-bit so
    BPE merge, chat-template, or alignment drift can never silently alias an immutable KVB3 brick.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(primer_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(tokenizer_sha.encode("utf-8"))
    h.update(struct.pack("<III", int(align_tokens), len(chat_prefix_token_ids), len(primer_token_ids)))
    if chat_prefix_token_ids:
        h.update(struct.pack(f"<{len(chat_prefix_token_ids)}I", *[int(t) for t in chat_prefix_token_ids]))
    if primer_token_ids:
        h.update(struct.pack(f"<{len(primer_token_ids)}I", *[int(t) for t in primer_token_ids]))
    return h.digest()


_IDX_K_FIRST_RANK: Dict[int, int] = {
    int(KvbSectionKind.TOKENS): 0,
    int(KvbSectionKind.IDX_K): 1,       # Contiguous IDX_K first -> 1 sequential O_DIRECT read!
    int(KvbSectionKind.HOT_GROUPS): 2,
    int(KvbSectionKind.ATTN_K): 3,
    int(KvbSectionKind.ATTN_V): 4,
    int(KvbSectionKind.ATTN_KV_GROUP): 5,
    int(KvbSectionKind.RECR_B): 6,
    int(KvbSectionKind.RECR_A): 7,
    int(KvbSectionKind.RECR_R): 8,
    int(KvbSectionKind.PLE_P): 9,
}


def order_sections_idx_k_first(sections: Sequence["Kvb3SectionSpec"]) -> List["Kvb3SectionSpec"]:
    """Order KVB3 v3.0 sections so all `IDX_K` layers lie contiguously (`0` duplicate bytes)."""
    return sorted(
        sections,
        key=lambda s: (_IDX_K_FIRST_RANK.get(int(s.kind), 99), int(s.layer), int(s.kind)),
    )


def find_contiguous_idx_k_range(brick: "Kvb3Brick") -> Optional[Tuple[int, int, List[int]]]:
    """Return `(start_offset, aligned_bytes, layer_ids)` if all `IDX_K` sections are contiguous on disk."""
    idx_secs = [s for s in brick.sections if int(s.kind) == int(KvbSectionKind.IDX_K)]
    if not idx_secs:
        return None
    idx_secs.sort(key=lambda s: s.offset)
    start = idx_secs[0].offset
    cursor = start
    layers: List[int] = []
    for s in idx_secs:
        if s.offset != cursor:
            return None
        layers.append(int(s.layer))
        cursor += align_up(len(s.payload)) if len(s.payload) > 0 else 0
    return (start, cursor - start, layers)


@dataclass(frozen=True)
class KvbIdentity:
    """Fail-closed identity tuple verified before mounting any KVB3 brick."""

    model_arch_id: Optional[bytes] = None
    primer_hash: Optional[bytes] = None
    params_hash: Optional[bytes] = None
    encoding_id: Optional[int] = None


@dataclass
class Kvb3SectionSpec:
    kind: int
    layer: int  # 0xFFFF if not per-layer
    dtype: int
    row_bytes: int
    row_tokens: int
    rows: int
    payload: bytes
    flags: int = 0
    offset: int = 0
    crc32c_val: int = 0


@dataclass
class Kvb3Superblock:
    version_major: int = KVB3_VERSION_MAJOR
    version_minor: int = KVB3_VERSION_MINOR
    header_crc32c: int = 0
    file_bytes: int = 0
    table_offset: int = KVB3_ALIGN
    section_count: int = 0
    encoding_id: int = ENCODING_LLAMA_CPP_GGML
    n_tokens: int = 0
    align_tokens: int = 4
    orig_pos_offset: int = 0
    flags: int = 0
    model_arch_id: bytes = b"\x00" * 16
    primer_hash: bytes = b"\x00" * 16
    params_hash: bytes = b"\x00" * 16
    content_hash: bytes = b"\x00" * 16
    payload_hash: bytes = b"\x00" * 16


@dataclass
class Kvb3Brick:
    superblock: Kvb3Superblock
    sections: List[Kvb3SectionSpec] = field(default_factory=list)
    telemetry: Dict[str, Any] = field(default_factory=dict)


def detect_kvb_format(path: str | Path) -> str:
    """Detect on-disk brick container magic (`'kvb3'`, `'kvb1'`, or `'unknown'`)."""
    p = Path(path)
    with p.open("rb") as f:
        head = f.read(8)
    if len(head) >= 8 and head == KVB3_MAGIC:
        return "kvb3"
    if len(head) >= 4 and head[:4] == KVB1_MAGIC_LE:
        return "kvb1"
    return "unknown"


def _pack_superblock(sb: Kvb3Superblock, zero_crc: bool = False) -> bytes:
    for name, val in (
        ("model_arch_id", sb.model_arch_id),
        ("primer_hash", sb.primer_hash),
        ("params_hash", sb.params_hash),
        ("content_hash", sb.content_hash),
        ("payload_hash", sb.payload_hash),
    ):
        if len(val) != 16:
            raise KvbFormatError(f"{name} must be exactly 16 bytes (got {len(val)})")
    hdr = struct.pack(
        _SUPERBLOCK_HDR_FMT,
        KVB3_MAGIC,
        sb.version_major,
        sb.version_minor,
        0 if zero_crc else sb.header_crc32c,
        sb.file_bytes,
        sb.table_offset,
        sb.section_count,
        sb.encoding_id,
        sb.n_tokens,
        sb.align_tokens,
        sb.orig_pos_offset,
        sb.flags,
        sb.model_arch_id,
        sb.primer_hash,
        sb.params_hash,
        sb.content_hash,
        sb.payload_hash,
    )
    return hdr + (b"\x00" * (KVB3_ALIGN - _SUPERBLOCK_HDR_SIZE))


def _unpack_superblock(buf: bytes) -> Kvb3Superblock:
    if len(buf) < KVB3_ALIGN:
        raise KvbFormatError(f"Truncated KVB3 superblock ({len(buf)} < {KVB3_ALIGN} bytes)")
    fields = struct.unpack_from(_SUPERBLOCK_HDR_FMT, buf, 0)
    magic = fields[0]
    if magic != KVB3_MAGIC:
        raise KvbFormatError(f"Invalid KVB3 magic: {magic!r}")
    ver_major = fields[1]
    if ver_major != KVB3_VERSION_MAJOR:
        raise KvbFormatError(f"Unsupported KVB3 major version: {ver_major} (expected {KVB3_VERSION_MAJOR})")
    return Kvb3Superblock(
        version_major=ver_major,
        version_minor=fields[2],
        header_crc32c=fields[3],
        file_bytes=fields[4],
        table_offset=fields[5],
        section_count=fields[6],
        encoding_id=fields[7],
        n_tokens=fields[8],
        align_tokens=fields[9],
        orig_pos_offset=fields[10],
        flags=fields[11],
        model_arch_id=fields[12],
        primer_hash=fields[13],
        params_hash=fields[14],
        content_hash=fields[15],
        payload_hash=fields[16],
    )


def write_kvb3(
    path: str | Path,
    sections: Sequence[Kvb3SectionSpec],
    *,
    n_tokens: int,
    encoding_id: int = ENCODING_LLAMA_CPP_GGML,
    align_tokens: int = 4,
    orig_pos_offset: int = 0,
    flags: int = 0,
    model_arch_id: bytes = b"\x00" * 16,
    primer_hash: bytes = b"\x00" * 16,
    params_hash: bytes = b"\x00" * 16,
    content_hash: bytes = b"\x00" * 16,
) -> Dict[str, Any]:
    """Atomically write a 4 KiB-aligned KVB3 brick (`tmp -> fsync -> rename`)."""
    t0 = time.perf_counter()
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.kvb3tmp.{os.getpid()}")

    n_sec = len(sections)
    table_bytes = align_up(max(1, n_sec) * _SECTION_SIZE)
    data_offset = KVB3_ALIGN + table_bytes

    cursor = data_offset
    packed_secs = bytearray()
    payload_parts: List[bytes] = []
    for sec in sections:
        data = bytes(sec.payload)
        expected_bytes = int(sec.rows) * int(sec.row_bytes)
        if len(data) != expected_bytes:
            raise KvbFormatError(
                f"Section kind={sec.kind} layer={sec.layer}: len(payload)={len(data)} != rows*row_bytes={expected_bytes}"
            )
        sec_crc = crc32c(data)
        sec.offset = cursor
        sec.crc32c_val = sec_crc
        packed_secs.extend(
            struct.pack(
                _SECTION_FMT,
                int(sec.kind),
                int(sec.layer),
                int(sec.dtype),
                int(sec.flags),
                int(sec.row_bytes),
                int(sec.row_tokens),
                int(sec.rows),
                cursor,
                len(data),
                sec_crc,
                b"\x00" * 20,
            )
        )
        payload_parts.append(data)
        cursor += align_up(len(data)) if len(data) > 0 else 0

    if len(packed_secs) < table_bytes:
        packed_secs.extend(b"\x00" * (table_bytes - len(packed_secs)))

    payload_hash = blake2b_128(payload_parts)
    sb = Kvb3Superblock(
        version_major=KVB3_VERSION_MAJOR,
        version_minor=KVB3_VERSION_MINOR,
        header_crc32c=0,
        file_bytes=cursor,
        table_offset=KVB3_ALIGN,
        section_count=n_sec,
        encoding_id=encoding_id,
        n_tokens=n_tokens,
        align_tokens=align_tokens,
        orig_pos_offset=orig_pos_offset,
        flags=flags,
        model_arch_id=model_arch_id,
        primer_hash=primer_hash,
        params_hash=params_hash,
        content_hash=content_hash,
        payload_hash=payload_hash,
    )
    sb_zero = _pack_superblock(sb, zero_crc=True)
    hcrc = crc32c(sb_zero, 0)
    hcrc = crc32c(packed_secs, hcrc)
    sb.header_crc32c = hcrc
    sb_final = _pack_superblock(sb, zero_crc=False)

    try:
        with tmp.open("wb") as f:
            # Write placeholder zero superblock first, then table & aligned payload, fsync,
            # then commit final superblock with payload_hash & header_crc32c and fsync.
            f.write(b"\x00" * KVB3_ALIGN)
            f.write(packed_secs)
            for data in payload_parts:
                if data:
                    f.write(data)
                    pad = align_up(len(data)) - len(data)
                    if pad:
                        f.write(b"\x00" * pad)
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            f.write(sb_final)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise

    save_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "path": str(dst),
        "brick_format": "kvb3",
        "bytes": cursor,
        "section_count": n_sec,
        "n_tokens": n_tokens,
        "header_crc32c": f"0x{hcrc:08x}",
        "payload_hash": payload_hash.hex(),
        "save_ms": round(save_ms, 3),
    }


def read_kvb3(
    path: str | Path,
    *,
    expected_identity: Optional[KvbIdentity] = None,
    verify_sections: bool = True,
    require_identity: bool = False,
) -> Kvb3Brick:
    """Read and fail-closed verify a KVB3 brick file."""
    p = Path(path)
    t_read0 = time.perf_counter()
    raw = p.read_bytes()
    read_ms = (time.perf_counter() - t_read0) * 1000.0

    t_ver0 = time.perf_counter()
    actual_bytes = len(raw)
    if actual_bytes < KVB3_ALIGN or (actual_bytes % KVB3_ALIGN) != 0:
        raise KvbFormatError(
            f"KVB3 file length {actual_bytes} is not a positive multiple of {KVB3_ALIGN} bytes"
        )

    sb = _unpack_superblock(raw[:KVB3_ALIGN])
    if sb.file_bytes != actual_bytes:
        raise KvbFormatError(
            f"KVB3 truncation/size mismatch: superblock file_bytes={sb.file_bytes} != actual={actual_bytes}"
        )
    if sb.table_offset != KVB3_ALIGN:
        raise KvbFormatError(f"Unsupported KVB3 table_offset={sb.table_offset} (expected {KVB3_ALIGN})")

    table_bytes = align_up(max(1, sb.section_count) * _SECTION_SIZE)
    if KVB3_ALIGN + table_bytes > actual_bytes:
        raise KvbFormatError("KVB3 section table exceeds file size")

    # Always verify header_crc32c (superblock with crc field zeroed + padded section table)
    sb_zero = _pack_superblock(sb, zero_crc=True)
    table_slice = memoryview(raw)[KVB3_ALIGN : KVB3_ALIGN + table_bytes]
    calc_hcrc = crc32c(sb_zero, 0)
    calc_hcrc = crc32c(table_slice, calc_hcrc)
    if calc_hcrc != sb.header_crc32c:
        raise KvbFormatError(
            f"KVB3 header_crc32c mismatch: got 0x{calc_hcrc:08x}, expected 0x{sb.header_crc32c:08x}"
        )

    # Fail-closed identity verification
    if require_identity:
        if (
            expected_identity is None
            or expected_identity.model_arch_id is None
            or expected_identity.primer_hash is None
            or expected_identity.params_hash is None
            or expected_identity.encoding_id is None
        ):
            raise KvbIdentityError(
                "require_identity=True requires full KvbIdentity(model_arch_id, primer_hash, params_hash, encoding_id)"
            )
    identity_ok = True
    if expected_identity is not None:
        if expected_identity.encoding_id is not None and sb.encoding_id != expected_identity.encoding_id:
            raise KvbIdentityError(
                f"KVB3 encoding_id mismatch: file={sb.encoding_id}, expected={expected_identity.encoding_id}"
            )
        if expected_identity.model_arch_id is not None and sb.model_arch_id != expected_identity.model_arch_id:
            raise KvbIdentityError(
                f"KVB3 model_arch_id mismatch: file={sb.model_arch_id.hex()}, expected={expected_identity.model_arch_id.hex()}"
            )
        if expected_identity.primer_hash is not None and sb.primer_hash != expected_identity.primer_hash:
            raise KvbIdentityError(
                f"KVB3 primer_hash mismatch: file={sb.primer_hash.hex()}, expected={expected_identity.primer_hash.hex()}"
            )
        if expected_identity.params_hash is not None and sb.params_hash != expected_identity.params_hash:
            raise KvbIdentityError(
                f"KVB3 params_hash mismatch: file={sb.params_hash.hex()}, expected={expected_identity.params_hash.hex()}"
            )

    sections: List[Kvb3SectionSpec] = []
    all_payloads_for_hash: List[memoryview] = []
    skipped_optional = 0
    raw_mv = memoryview(raw)

    for idx in range(sb.section_count):
        off_in_tbl = KVB3_ALIGN + idx * _SECTION_SIZE
        kind, layer, dtype, flags, row_bytes, row_tokens, rows, sec_off, sec_bytes, sec_crc, _res = (
            struct.unpack_from(_SECTION_FMT, raw, off_in_tbl)
        )
        if sec_bytes > 0 and (sec_off % KVB3_ALIGN) != 0:
            raise KvbFormatError(f"Section {idx} offset {sec_off} is not 4 KiB-aligned")
        if sec_off + sec_bytes > actual_bytes:
            raise KvbFormatError(f"Section {idx} extends past EOF ({sec_off + sec_bytes} > {actual_bytes})")
        if sec_bytes != rows * row_bytes:
            raise KvbFormatError(f"Section {idx} bytes={sec_bytes} != rows*row_bytes={rows * row_bytes}")

        payload_view = raw_mv[sec_off : sec_off + sec_bytes]
        all_payloads_for_hash.append(payload_view)

        if kind not in KNOWN_SECTION_KINDS:
            if flags & SECTION_FLAG_OPTIONAL:
                skipped_optional += 1
                continue
            raise KvbFormatError(f"Unknown required KVB3 section kind={kind} at index {idx}")

        if verify_sections:
            calc_scrc = crc32c(payload_view)
            if calc_scrc != sec_crc:
                raise KvbFormatError(
                    f"KVB3 section {idx} (kind={kind}, layer={layer}) CRC32C mismatch: "
                    f"got 0x{calc_scrc:08x}, expected 0x{sec_crc:08x}"
                )

        sections.append(
            Kvb3SectionSpec(
                kind=kind,
                layer=layer,
                dtype=dtype,
                row_bytes=row_bytes,
                row_tokens=row_tokens,
                rows=rows,
                payload=bytes(payload_view),
                flags=flags,
                offset=sec_off,
                crc32c_val=sec_crc,
            )
        )

    if verify_sections:
        calc_phash = blake2b_128(all_payloads_for_hash)
        if calc_phash != sb.payload_hash:
            raise KvbFormatError(
                f"KVB3 payload_hash mismatch: got {calc_phash.hex()}, expected {sb.payload_hash.hex()}"
            )

    verify_ms = (time.perf_counter() - t_ver0) * 1000.0
    return Kvb3Brick(
        superblock=sb,
        sections=sections,
        telemetry={
            "brick_format": "kvb3",
            "io_mode": "buffered",
            "bytes": actual_bytes,
            "read_ms": round(read_ms, 3),
            "verify_ms": round(verify_ms, 3),
            "header_crc_ok": True,
            "identity_ok": identity_ok,
            "sections_verified": verify_sections,
            "skipped_optional_sections": skipped_optional,
        },
    )


def _read_u64_vec(buf: bytes, pos: int, elem_size: int) -> Tuple[bytes, int, int]:
    if pos + 8 > len(buf):
        raise KvbFormatError("Truncated KVB1 vector length")
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    nbytes = n * elem_size
    if pos + nbytes > len(buf):
        raise KvbFormatError(f"Truncated KVB1 vector payload (need {nbytes} bytes at {pos})")
    return buf[pos : pos + nbytes], n, pos + nbytes


def read_kvb1(path: str | Path) -> Dict[str, Any]:
    """Parse a legacy KVB1 file (`llama_kv_brick_save_compact` layout)."""
    p = Path(path)
    t0 = time.perf_counter()
    raw = p.read_bytes()
    read_ms = (time.perf_counter() - t0) * 1000.0
    if len(raw) < 25:
        raise KvbFormatError("Truncated KVB1 header")
    magic, ver, n_tokens, s_dim, h_v, h_k, flags = struct.unpack_from("<IIIIIIB", raw, 0)
    if magic != 0x4B564231 or ver != KVB1_VERSION:
        raise KvbFormatError(f"Invalid KVB1 header magic=0x{magic:08x} ver={ver}")
    pos = 25
    has_affine_a = bool(flags & 1)
    bf16_a = bool(flags & 2)
    skip_recr_b = bool(flags & 4)

    tok_bytes, tok_n, pos = _read_u64_vec(raw, pos, 4)
    attn_ids_b, n_attn, pos = _read_u64_vec(raw, pos, 4)
    attn_kt_b, _, pos = _read_u64_vec(raw, pos, 4)
    attn_vt_b, _, pos = _read_u64_vec(raw, pos, 4)
    attn_kr_b, _, pos = _read_u64_vec(raw, pos, 8)
    attn_vr_b, _, pos = _read_u64_vec(raw, pos, 8)

    attn_layer_ids = list(struct.unpack(f"<{n_attn}I", attn_ids_b)) if n_attn else []
    attn_k_type = list(struct.unpack(f"<{n_attn}i", attn_kt_b)) if n_attn else []
    attn_v_type = list(struct.unpack(f"<{n_attn}i", attn_vt_b)) if n_attn else []
    attn_k_row = list(struct.unpack(f"<{n_attn}Q", attn_kr_b)) if n_attn else []
    attn_v_row = list(struct.unpack(f"<{n_attn}Q", attn_vr_b)) if n_attn else []

    attn_k: List[bytes] = []
    attn_v: List[bytes] = []
    for _ in range(n_attn):
        b, _, pos = _read_u64_vec(raw, pos, 1)
        attn_k.append(b)
    for _ in range(n_attn):
        b, _, pos = _read_u64_vec(raw, pos, 1)
        attn_v.append(b)

    idx_ids_b, n_idx, pos = _read_u64_vec(raw, pos, 4)
    idx_kt_b, _, pos = _read_u64_vec(raw, pos, 4)
    idx_kr_b, _, pos = _read_u64_vec(raw, pos, 8)
    idx_layer_ids = list(struct.unpack(f"<{n_idx}I", idx_ids_b)) if n_idx else []
    idx_k_type = list(struct.unpack(f"<{n_idx}i", idx_kt_b)) if n_idx else []
    idx_k_row = list(struct.unpack(f"<{n_idx}Q", idx_kr_b)) if n_idx else []
    idx_k: List[bytes] = []
    for _ in range(n_idx):
        b, _, pos = _read_u64_vec(raw, pos, 1)
        idx_k.append(b)

    recr_ids_b, n_recr, pos = _read_u64_vec(raw, pos, 4)
    recr_layer_ids = list(struct.unpack(f"<{n_recr}I", recr_ids_b)) if n_recr else []
    recr_b: List[bytes] = []
    if not skip_recr_b:
        for _ in range(n_recr):
            b, _, pos = _read_u64_vec(raw, pos, 4)
            recr_b.append(b)
    recr_r: List[bytes] = []
    for _ in range(n_recr):
        b, _, pos = _read_u64_vec(raw, pos, 1)
        recr_r.append(b)
    recr_a: List[bytes] = []
    if has_affine_a:
        elem_sz = 2 if bf16_a else 4
        for _ in range(n_recr):
            b, _, pos = _read_u64_vec(raw, pos, elem_sz)
            recr_a.append(b)

    ple_ids_b, n_ple, pos = _read_u64_vec(raw, pos, 4)
    ple_layer_ids = list(struct.unpack(f"<{n_ple}I", ple_ids_b)) if n_ple else []
    ple_p: List[bytes] = []
    for _ in range(n_ple):
        b, _, pos = _read_u64_vec(raw, pos, 1)
        ple_p.append(b)

    return {
        "brick_format": "kvb1",
        "bytes": len(raw),
        "read_ms": round(read_ms, 3),
        "n_tokens": n_tokens,
        "s_dim": s_dim,
        "h_v": h_v,
        "h_k": h_k,
        "flags": flags,
        "has_affine_a": has_affine_a,
        "bf16_affine_a": bf16_a,
        "tokens_bytes": tok_bytes,
        "n_token_elems": tok_n,
        "attn_layer_ids": attn_layer_ids,
        "attn_k_type": attn_k_type,
        "attn_v_type": attn_v_type,
        "attn_k_row_bytes": attn_k_row,
        "attn_v_row_bytes": attn_v_row,
        "attn_k": attn_k,
        "attn_v": attn_v,
        "idx_layer_ids": idx_layer_ids,
        "idx_k_type": idx_k_type,
        "idx_k_row_bytes": idx_k_row,
        "idx_k": idx_k,
        "recr_layer_ids": recr_layer_ids,
        "recr_b": recr_b,
        "recr_r": recr_r,
        "recr_a": recr_a,
        "ple_layer_ids": ple_layer_ids,
        "ple_p": ple_p,
    }


def kvb1_to_kvb3(
    src_kvb1: str | Path,
    dst_kvb3: str | Path,
    *,
    model_arch_id: bytes = b"\x00" * 16,
    primer_hash: bytes = b"\x00" * 16,
    params_hash: bytes = b"\x00" * 16,
    content_hash: bytes = b"\x00" * 16,
    orig_pos_offset: int = 0,
    align_tokens: int = 4,
    idx_k_first: bool = True,
) -> Dict[str, Any]:
    """Convert an existing KVB1 brick file into a 4 KiB-aligned KVB3 brick (`IDX_K`-first by default)."""
    k1 = read_kvb1(src_kvb1)
    n_tok = int(k1["n_tokens"])
    sections: List[Kvb3SectionSpec] = [
        Kvb3SectionSpec(
            kind=KvbSectionKind.TOKENS,
            layer=0xFFFF,
            dtype=0,
            row_bytes=4,
            row_tokens=1,
            rows=int(k1["n_token_elems"]),
            payload=k1["tokens_bytes"],
        )
    ]

    # First-use interleaved order per layer: ATTN_K, ATTN_V, IDX_K
    idx_by_layer = {
        il: (k1["idx_k_type"][m], k1["idx_k_row_bytes"][m], k1["idx_k"][m])
        for m, il in enumerate(k1["idx_layer_ids"])
    }
    for m, il in enumerate(k1["attn_layer_ids"]):
        kr = int(k1["attn_k_row_bytes"][m])
        vr = int(k1["attn_v_row_bytes"][m])
        sections.append(
            Kvb3SectionSpec(
                kind=KvbSectionKind.ATTN_K,
                layer=int(il),
                dtype=int(k1["attn_k_type"][m]),
                row_bytes=kr,
                row_tokens=1,
                rows=n_tok,
                payload=k1["attn_k"][m],
            )
        )
        sections.append(
            Kvb3SectionSpec(
                kind=KvbSectionKind.ATTN_V,
                layer=int(il),
                dtype=int(k1["attn_v_type"][m]),
                row_bytes=vr,
                row_tokens=1,
                rows=n_tok,
                payload=k1["attn_v"][m],
            )
        )
        if il in idx_by_layer:
            it, ir, ipay = idx_by_layer[il]
            sections.append(
                Kvb3SectionSpec(
                    kind=KvbSectionKind.IDX_K,
                    layer=int(il),
                    dtype=int(it),
                    row_bytes=int(ir),
                    row_tokens=1,
                    rows=n_tok,
                    payload=ipay,
                )
            )

    for m, il in enumerate(k1["recr_layer_ids"]):
        if m < len(k1["recr_b"]) and k1["recr_b"][m]:
            sections.append(
                Kvb3SectionSpec(
                    kind=KvbSectionKind.RECR_B,
                    layer=int(il),
                    dtype=0,  # F32
                    row_bytes=len(k1["recr_b"][m]),
                    row_tokens=n_tok,
                    rows=1,
                    payload=k1["recr_b"][m],
                )
            )
        if m < len(k1["recr_r"]) and k1["recr_r"][m]:
            sections.append(
                Kvb3SectionSpec(
                    kind=KvbSectionKind.RECR_R,
                    layer=int(il),
                    dtype=0,
                    row_bytes=len(k1["recr_r"][m]),
                    row_tokens=n_tok,
                    rows=1,
                    payload=k1["recr_r"][m],
                )
            )
        if m < len(k1["recr_a"]) and k1["recr_a"][m]:
            sections.append(
                Kvb3SectionSpec(
                    kind=KvbSectionKind.RECR_A,
                    layer=int(il),
                    dtype=30 if k1["bf16_affine_a"] else 0,  # BF16 or F32
                    row_bytes=len(k1["recr_a"][m]),
                    row_tokens=n_tok,
                    rows=1,
                    payload=k1["recr_a"][m],
                )
            )

    for m, il in enumerate(k1["ple_layer_ids"]):
        if m < len(k1["ple_p"]) and k1["ple_p"][m]:
            sections.append(
                Kvb3SectionSpec(
                    kind=KvbSectionKind.PLE_P,
                    layer=int(il),
                    dtype=0,
                    row_bytes=len(k1["ple_p"][m]),
                    row_tokens=n_tok,
                    rows=1,
                    payload=k1["ple_p"][m],
                )
            )

    ordered_sections = order_sections_idx_k_first(sections) if idx_k_first else sections
    return write_kvb3(
        dst_kvb3,
        ordered_sections,
        n_tokens=n_tok,
        encoding_id=ENCODING_LLAMA_CPP_GGML,
        align_tokens=align_tokens,
        orig_pos_offset=orig_pos_offset,
        model_arch_id=model_arch_id,
        primer_hash=primer_hash,
        params_hash=params_hash,
        content_hash=content_hash,
    )
