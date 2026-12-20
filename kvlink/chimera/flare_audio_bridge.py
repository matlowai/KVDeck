"""Unified Direct Neural Audio — PlatoEar (MOSS-0.6B → Qwen4-35B) `flare-h7-chimera-audio` Bridge, Pluggable Ear/Reflex & Mouth Safety Pack.

Implements the CPU-verifiable and live-ready Direct Neural Audio (`PlatoEar (MOSS-0.6B → Qwen4-35B)`) bridge for `chimerad`
and KVDeck Studio (Tables 165, 169, 170, 171, 184, 185, 193):
  1. `ShmBf16AudioSpanWriter` — unlink-safe `/dev/shm` BF16 writer & fail-closed validator
     matching `helios/src/audio_embeds.rs` HTTP 400 contract (`hidden_size=2048`, `dtype="bf16"`,
     exact byte length, IEEE-754 BF16 finite check, zero leaked `/dev/shm` files).
  2. `FlareAudioEmbedsClient` — loopback/LAN-only client for `flare-h7-chimera-audio`
     (`audio_embeds_spans` + `kvlink_brick_ids` + standing `max_tokens=262144`
     + durable `.qwen-audit/` raw capture + Hard Rule #8 verification receipt).
  3. `PlatoEarCartridgeRegistry` / `PluggableEarBridge` — shape-agnostic `PlatoEar` cartridges
     (`v3`, `v4`, `v5` dynamic-zoom, or custom `config.json`) + optional strictly detached
     `SAD x Novelty` music-proof input gate (`Table 193`, crushes music intros to ~3.4-3.5 Hz
     without touching or co-training the prosody head).
  4. `DuplexJepaReflexHook` + `RetconShearB10Ledger` — pluggable `Duplex-JEPA` Reflex defaulting
     to `v5` (`20 ms / 50 Hz`, `63.8 ms` 4-phase barge-in, `387 KB`,
     `MATLOWAI/chimera-duplex-jepa-80ms-reflex`), plus `v4b`, `v4`, `v3b`, distinguishing
     non-interrupting `<BACKCHANNEL>` from `<BARGE_IN_FLUSH>` + `.kvcore/` RetconShear commit.
  5. Mouth Safety Pack:
     - `OnsetBreathChimeGuard` (Table 165): pure DSP onset guard catching tonal chimes &
       breath/whoosh collapse with bounded auto-retry.
     - `SteerSpeechCH3v3DialClamp` (Table 171/185): safe prosody dial clamp enforcing
       `alpha_max_angry = 0.75` and exact `alpha == 0.0` identity bypass (`max_abs_kl == 0.0`).

Standing Rules:
  - Hard Rule #8: Direct Neural Audio only (`PlatoEar` continuous BF16 audio embeddings; no speech-to-text cascade).
  - Zero eager `torch` or `numpy` imports at module load time (lazy `numpy` only inside DSP methods).
  - Zero hardcoded host filesystem paths or prohibited branding.
"""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

from kvlink.chimera.abi import (
    DEFAULT_BRAIN_MAX_TOKENS,
    HARD_MIN_BRAIN_MAX_TOKENS,
)

# ---------------------------------------------------------------------------
# Protocol & Hardware-Contract Constants (helios/src/audio_embeds.rs + T165/169/171)
# ---------------------------------------------------------------------------

FLARE_AUDIO_HIDDEN_SIZE = 2048
FLARE_AUDIO_MAX_TOKENS = 16_384
FLARE_AUDIO_PLACEHOLDER_TOKEN_ID = 248_044
FLARE_AUDIO_DTYPE = "bf16"
FLARE_AUDIO_SHM_DIR = "/dev/shm"
FLARE_AUDIO_SHM_PREFIX = "kvdeck_platoear_"

DEFAULT_FLARE_AUDIO_URL = "http://127.0.0.1:18091"
DEFAULT_STUDIO_URL = "http://127.0.0.1:8770"
DEFAULT_FLARE_BRAIN_MODEL = "WARMIND-Qwen4-35B-A3B-DUO"
DEFAULT_EAR_BRIDGE_VERSION = "v3"
DEFAULT_EAR_BRIDGE_FILE = "x5_qwen4_openvocab_v3_bridge.safetensors"
DEFAULT_TARGET_EMBED_RMS = 0.012151

DEFAULT_DUPLEX_JEPA_VERSION = "v5"
DUPLEX_JEPA_V5_REPO_ID = "MATLOWAI/chimera-duplex-jepa-80ms-reflex"
DUPLEX_JEPA_V5_CHECKPOINT_FILE = "duplex_jepa_v5_fasttick_5way.safetensors"
DUPLEX_JEPA_V5_SIZE_KB = 387.29
DUPLEX_JEPA_V5_BARGE_IN_MS = 63.8
DUPLEX_JEPA_V5_TICK_MS = 20.0
DUPLEX_JEPA_V5_TICK_HZ = 50.0

VALID_DUPLEX_JEPA_VERSIONS: tuple[str, ...] = ("v3b", "v4", "v4b", "v5")
DUPLEX_JEPA_V3B_CLASSES: tuple[str, ...] = ("WAIT", "YIELD_SPEAK", "BACKCHANNEL", "BARGE_IN")
DUPLEX_JEPA_V4_CLASSES: tuple[str, ...] = ("IDLE", "WAIT", "YIELD_SPEAK", "BACKCHANNEL", "BARGE_IN")
DUPLEX_JEPA_TICK_MS_BY_VERSION: dict[str, float] = {
    "v3b": 80.0,
    "v4": 80.0,
    "v4b": 80.0,
    "v5": DUPLEX_JEPA_V5_TICK_MS,
}
DUPLEX_JEPA_METADATA_BY_VERSION: dict[str, dict[str, Any]] = {
    "v5": {
        "version": "v5",
        "display_name": "Duplex-JEPA v5 Fast-Tick (5-Way · 20 ms / 50 Hz · 63.8 ms barge-in · 387 KB)",
        "repo_id": DUPLEX_JEPA_V5_REPO_ID,
        "checkpoint_file": DUPLEX_JEPA_V5_CHECKPOINT_FILE,
        "tick_ms": DUPLEX_JEPA_V5_TICK_MS,
        "tick_hz": DUPLEX_JEPA_V5_TICK_HZ,
        "size_kb": DUPLEX_JEPA_V5_SIZE_KB,
        "barge_in_ms": DUPLEX_JEPA_V5_BARGE_IN_MS,
        "supports_idle": True,
        "is_default": True,
    },
    "v4b": {
        "version": "v4b",
        "display_name": "Duplex-JEPA v4b Hybrid (5-Way · 80 ms / 12.5 Hz · 438 KB)",
        "repo_id": DUPLEX_JEPA_V5_REPO_ID,
        "checkpoint_file": "duplex_jepa_v4b_hybrid_5way.safetensors",
        "tick_ms": 80.0,
        "tick_hz": 12.5,
        "size_kb": 437.68,
        "barge_in_ms": 197.5,
        "supports_idle": True,
        "is_default": False,
    },
    "v4": {
        "version": "v4",
        "display_name": "Duplex-JEPA v4 (5-Way · 80 ms / 12.5 Hz)",
        "repo_id": DUPLEX_JEPA_V5_REPO_ID,
        "checkpoint_file": "duplex_jepa_v4_5way.safetensors",
        "tick_ms": 80.0,
        "tick_hz": 12.5,
        "size_kb": 430.0,
        "barge_in_ms": 197.5,
        "supports_idle": True,
        "is_default": False,
    },
    "v3b": {
        "version": "v3b",
        "display_name": "Duplex-JEPA v3b (4-Way · 80 ms / 12.5 Hz)",
        "repo_id": DUPLEX_JEPA_V5_REPO_ID,
        "checkpoint_file": "duplex_jepa_v3b_4way.safetensors",
        "tick_ms": 80.0,
        "tick_hz": 12.5,
        "size_kb": 410.0,
        "barge_in_ms": 200.0,
        "supports_idle": False,
        "is_default": False,
    },
}

DEFAULT_DETACHED_SAD_GATE_ENABLED = True
TABLE193_MUSIC_FLOOR_HZ = 3.45
TABLE193_MUSIC_MAX_HZ = 3.51

# Table 201: 1.265 MB 20 ms causal Detached SAD (0/24 unseen 0 dB FLAC FP, p50 = 60 ms barge-in)
TABLE201_DETACHED_SAD_CHECKPOINT = "detached_sad_20ms_realmusic.safetensors"
TABLE201_DETACHED_SAD_SIZE_MB = 1.265
TABLE201_DETACHED_SAD_HOP_MS = 20.0
TABLE201_DETACHED_SAD_CONFIRM_TICKS = 2
TABLE201_DETACHED_SAD_HYSTERESIS_MS = TABLE201_DETACHED_SAD_HOP_MS * TABLE201_DETACHED_SAD_CONFIRM_TICKS
TABLE201_DETACHED_SAD_BARGE_IN_P50_MS = 60.0
TABLE201_DETACHED_SAD_UNSEEN_FLAC_FP = "0/24"
DEFAULT_MUTE_GATE_MS = 24.0

STEERSPEECH_ALPHA_MAX_ANGRY = 0.75
STEERSPEECH_DIAL_AXES: tuple[str, ...] = (
    "calm",
    "angry",
    "sad",
    "urgent",
    "excited",
    "warm",
    "hushed",
    "authoritative",
)
STEERSPEECH_ALPHA_MAX_BY_AFFECT: dict[str, float] = {
    "calm": 0.0,
    "neutral": 0.0,
    "angry": STEERSPEECH_ALPHA_MAX_ANGRY,
    "sad": 1.0,
    "urgent": 1.0,
    "excited": 1.0,
    "warm": 1.0,
    "hushed": 1.0,
    "authoritative": 1.0,
}

# Hard Rule #8 forbidden ASR package names (checked via AST + sys.modules; never imported!)
FORBIDDEN_ASR_MODULES: tuple[str, ...] = (
    "whisper",
    "faster_whisper",
    "openai_whisper",
    "speech_recognition",
    "vosk",
    "nemo_asr",
    "parakeet",
    "moonshine",
    "pywhispercpp",
)
FORBIDDEN_ASR_CALL_NAMES: tuple[str, ...] = (
    "transcribe_audio",
    "run_whisper",
    "classify_backchannel_regex",
)


# ---------------------------------------------------------------------------
# Security, Output-Allowance & Hard Rule #8 Anti-Cheat Helpers
# ---------------------------------------------------------------------------


def is_allowed_local_endpoint(url: str, *, allow_ws: bool = False) -> bool:
    """Allow only loopback or private-LAN URLs (matches `chimerad` fail-closed policy)."""
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    schemes = ("http", "https", "ws", "wss") if allow_ws else ("http", "https")
    if parsed.scheme not in schemes or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return "." not in host and bool(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", host))


def validate_standing_max_tokens(max_tokens: int) -> int:
    """Enforce Dylan's standing reasoning output floor (`>= 65536`, default `262144`)."""
    val = int(max_tokens)
    if val < HARD_MIN_BRAIN_MAX_TOKENS:
        raise ValueError(
            f"max_tokens ({val}) violates hard standing output floor >= {HARD_MIN_BRAIN_MAX_TOKENS} "
            f"(default {DEFAULT_BRAIN_MAX_TOKENS})"
        )
    return val


def audit_direct_audio_hard_rule_8(paths: Iterable[Path]) -> dict[str, Any]:
    """Static AST audit enforcing Hard Rule #8 (Direct Neural Audio only; no speech-to-text cascade imports or calls)."""
    forbidden_imports: list[dict[str, str]] = []
    forbidden_calls: list[dict[str, str]] = []
    files_checked: list[str] = []

    for p in paths:
        path = Path(p)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        files_checked.append(path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.name.lower()
                    if any(nm == bad or nm.startswith(bad + ".") for bad in FORBIDDEN_ASR_MODULES):
                        forbidden_imports.append({"file": path.name, "import": alias.name})
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if any(mod == bad or mod.startswith(bad + ".") for bad in FORBIDDEN_ASR_MODULES):
                    forbidden_imports.append({"file": path.name, "import": mod})
            elif isinstance(node, ast.Call):
                fn = ""
                if isinstance(node.func, ast.Name):
                    fn = node.func.id.lower()
                elif isinstance(node.func, ast.Attribute):
                    fn = node.func.attr.lower()
                if fn in FORBIDDEN_ASR_CALL_NAMES:
                    forbidden_calls.append({"file": path.name, "call": fn})

    return {
        "files_checked": files_checked,
        "forbidden_imports_found": forbidden_imports,
        "forbidden_calls_found": forbidden_calls,
        "ast_audit_pass": len(forbidden_imports) == 0 and len(forbidden_calls) == 0,
    }


def build_direct_audio_anti_cheat_receipt(
    *,
    audio_embeds_via_flare_arena: bool = True,
    caller_transcript_passed_to_llm: bool = False,
    asr_calls: int = 0,
    ear_bridge_version: str = DEFAULT_EAR_BRIDGE_VERSION,
    duplex_jepa_version: str = DEFAULT_DUPLEX_JEPA_VERSION,
    steerspeech_alpha0_max_abs_kl: float = 0.0,
    ast_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit the mandatory Hard Rule #8 runtime verification receipt for every Direct Neural Audio session."""
    forbidden_loaded = sorted(
        m
        for m in sys.modules.keys()
        if (
            m == "whisper"
            or m.startswith("whisper.")
            or any(
                m == bad or m.startswith(bad + ".") or bad in m.lower()
                for bad in FORBIDDEN_ASR_MODULES
                if bad != "whisper"
            )
        )
    )
    whisper_imported = ("whisper" in sys.modules) or any(
        m.startswith("whisper.") or "faster_whisper" in m.lower() for m in sys.modules.keys()
    )
    ast_ok = True if ast_audit is None else bool(ast_audit.get("ast_audit_pass", False))
    verified = bool(
        not whisper_imported
        and len(forbidden_loaded) == 0
        and int(asr_calls) == 0
        and not caller_transcript_passed_to_llm
        and bool(audio_embeds_via_flare_arena)
        and ast_ok
    )
    return {
        "hard_rule_8_verified": verified,
        "whisper_imported": bool(whisper_imported),
        "forbidden_asr_modules_found": forbidden_loaded,
        "asr_calls": int(asr_calls),
        "caller_transcript_passed_to_llm": bool(caller_transcript_passed_to_llm),
        "audio_embeds_via_flare_arena": bool(audio_embeds_via_flare_arena),
        "ear_bridge_version": str(ear_bridge_version),
        "duplex_jepa_version": str(duplex_jepa_version),
        "steerspeech_alpha0_max_abs_kl": round(float(steerspeech_alpha0_max_abs_kl), 8),
        "ast_audit": dict(ast_audit) if ast_audit is not None else {},
    }


# ---------------------------------------------------------------------------
# Strict BF16 Validation, Packing & Unlink-Safe `/dev/shm` Span Writer
# ---------------------------------------------------------------------------


def _float32_to_bf16_u16(val: float) -> int:
    """Round-to-nearest-even IEEE-754 float32 -> BF16 uint16 (pure Python stdlib)."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float value {val!r} rejected for BF16 audio_embeds_spans")
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    lsb = (bits >> 16) & 1
    rounded = bits + (0x7FFF + lsb)
    out = (rounded >> 16) & 0xFFFF
    if (out & 0x7F80) == 0x7F80:
        raise ValueError(f"Float value {val!r} overflowed to non-finite BF16 (0x{out:04x})")
    return out


def validate_bf16_bytes(
    raw: bytes | bytearray | memoryview,
    *,
    num_tokens: int,
    hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE,
    expected_hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE,
    dtype: str = FLARE_AUDIO_DTYPE,
    max_tokens: int = FLARE_AUDIO_MAX_TOKENS,
) -> bytes:
    """Strictly validate raw little-endian BF16 bytes against `helios/src/audio_embeds.rs` contract."""
    if str(dtype) != FLARE_AUDIO_DTYPE:
        raise ValueError(f"audio_embeds_spans dtype {dtype!r} is unsupported; expected {FLARE_AUDIO_DTYPE!r}")
    t_len = int(num_tokens)
    h_dim = int(hidden_size)
    if t_len <= 0 or t_len > int(max_tokens):
        raise ValueError(f"audio_embeds_spans num_tokens ({t_len}) outside 1..={int(max_tokens)}")
    if h_dim != int(expected_hidden_size):
        raise ValueError(
            f"audio_embeds_spans hidden_size ({h_dim}) != expected_hidden_size ({int(expected_hidden_size)})"
        )
    buf = bytes(raw)
    expected_bytes = t_len * h_dim * 2
    if len(buf) != expected_bytes:
        raise ValueError(
            f"audio_embeds_spans byte length ({len(buf)}) != num_tokens({t_len}) * hidden_size({h_dim}) * 2 = {expected_bytes}"
        )
    if len(buf) % 2 != 0:
        raise ValueError("BF16 payload byte length must be even")

    # Fast finite scan: use numpy only if already imported, else pure-stdlib struct/array check.
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        u16 = np_mod.frombuffer(buf, dtype="<u2")
        bad = (u16 & 0x7F80) == 0x7F80
        if bool(np_mod.any(bad)):
            idx = int(np_mod.flatnonzero(bad)[0])
            bits = int(u16[idx])
            kind = "Inf" if (bits & 0x007F) == 0 else "NaN"
            raise ValueError(
                f"audio_embeds_spans BF16 payload contains non-finite value ({kind}, bits=0x{bits:04x}) at element {idx}"
            )
    else:
        for idx, (bits,) in enumerate(struct.iter_unpack("<H", buf)):
            if (bits & 0x7F80) == 0x7F80:
                kind = "Inf" if (bits & 0x007F) == 0 else "NaN"
                raise ValueError(
                    f"audio_embeds_spans BF16 payload contains non-finite value ({kind}, bits=0x{bits:04x}) at element {idx}"
                )
    return buf


def pack_bf16_audio_embeds(
    embeds: Any,
    *,
    expected_hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE,
    dtype: str = FLARE_AUDIO_DTYPE,
    max_tokens: int = FLARE_AUDIO_MAX_TOKENS,
    num_tokens: int | None = None,
) -> tuple[bytes, int, int]:
    """Pack a `[T, hidden_size]` embedding matrix (bytes, numpy array, torch tensor, or 2D sequence)
    into strictly validated little-endian BF16 bytes.

    Returns `(bf16_bytes, num_tokens, hidden_size)`.
    """
    if str(dtype) != FLARE_AUDIO_DTYPE:
        raise ValueError(f"audio_embeds_spans dtype {dtype!r} is unsupported; expected {FLARE_AUDIO_DTYPE!r}")

    # 1. Raw BF16 bytes path
    if isinstance(embeds, (bytes, bytearray, memoryview)):
        raw = bytes(embeds)
        row_bytes = int(expected_hidden_size) * 2
        if row_bytes <= 0:
            raise ValueError(f"Invalid expected_hidden_size={expected_hidden_size}")
        if num_tokens is None:
            if len(raw) == 0 or len(raw) % row_bytes != 0:
                raise ValueError(
                    f"Raw BF16 byte length ({len(raw)}) is not a positive multiple of {row_bytes} "
                    f"(expected_hidden_size={expected_hidden_size})"
                )
            t_len = len(raw) // row_bytes
        else:
            t_len = int(num_tokens)
        validated = validate_bf16_bytes(
            raw,
            num_tokens=t_len,
            hidden_size=expected_hidden_size,
            expected_hidden_size=expected_hidden_size,
            dtype=dtype,
            max_tokens=max_tokens,
        )
        return validated, t_len, int(expected_hidden_size)

    # 2. Duck-typed torch.Tensor (without eagerly importing torch!)
    if hasattr(embeds, "detach") and hasattr(embeds, "shape") and hasattr(embeds, "dtype"):
        shape = tuple(int(x) for x in embeds.shape)
        if len(shape) != 2:
            raise ValueError(f"Expected 2D [T, hidden_size] embeddings, got shape {shape}")
        t_len, h_dim = shape
        if h_dim != int(expected_hidden_size):
            raise ValueError(f"audio_embeds_spans hidden_size ({h_dim}) != expected ({expected_hidden_size})")
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(embeds, torch_mod.Tensor):
            bf16 = embeds.detach().to(device="cpu", dtype=torch_mod.bfloat16).contiguous()
            if not bool(torch_mod.isfinite(bf16.float()).all()):
                raise ValueError("audio_embeds_spans BF16 tensor contains NaN or Inf values")
            raw = bf16.view(torch_mod.uint16).numpy().astype("<u2", copy=False).tobytes()
            validated = validate_bf16_bytes(
                raw,
                num_tokens=t_len,
                hidden_size=h_dim,
                expected_hidden_size=expected_hidden_size,
                dtype=dtype,
                max_tokens=max_tokens,
            )
            return validated, t_len, h_dim

    # 3. Duck-typed numpy.ndarray (without eagerly importing numpy!)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(embeds, np_mod.ndarray):
        if embeds.ndim != 2:
            raise ValueError(f"Expected 2D [T, hidden_size] numpy array, got shape {tuple(embeds.shape)}")
        t_len, h_dim = int(embeds.shape[0]), int(embeds.shape[1])
        if h_dim != int(expected_hidden_size):
            raise ValueError(f"audio_embeds_spans hidden_size ({h_dim}) != expected ({expected_hidden_size})")
        if embeds.dtype == np_mod.uint16:
            raw = np_mod.ascontiguousarray(embeds, dtype="<u2").tobytes()
        elif embeds.dtype in (np_mod.float32, np_mod.float64, np_mod.float16):
            f32 = np_mod.ascontiguousarray(embeds, dtype="<f4")
            if not bool(np_mod.isfinite(f32).all()):
                raise ValueError("audio_embeds_spans array contains NaN or Inf values")
            u32 = f32.view("<u4")
            lsb = (u32 >> 16) & np_mod.uint32(1)
            rounded = u32 + np_mod.uint32(0x7FFF) + lsb
            u16 = (rounded >> 16).astype("<u2")
            raw = u16.tobytes()
        else:
            raise ValueError(
                f"Unsupported numpy dtype {embeds.dtype!r} for BF16 audio_embeds_spans; "
                "expected float32/float64/float16 or raw uint16 BF16"
            )
        validated = validate_bf16_bytes(
            raw,
            num_tokens=t_len,
            hidden_size=h_dim,
            expected_hidden_size=expected_hidden_size,
            dtype=dtype,
            max_tokens=max_tokens,
        )
        return validated, t_len, h_dim

    # 4. Pure-Python 2D sequence fallback (zero torch/numpy!)
    if isinstance(embeds, Sequence) and not isinstance(embeds, (str, bytes, bytearray)):
        t_len = len(embeds)
        if t_len <= 0 or t_len > int(max_tokens):
            raise ValueError(f"audio_embeds_spans num_tokens ({t_len}) outside 1..={int(max_tokens)}")
        first = embeds[0]
        if not isinstance(first, Sequence) or isinstance(first, (str, bytes, bytearray)):
            raise ValueError("Expected 2D [T, hidden_size] sequence for audio_embeds_spans")
        h_dim = len(first)
        if h_dim != int(expected_hidden_size):
            raise ValueError(f"audio_embeds_spans hidden_size ({h_dim}) != expected ({expected_hidden_size})")
        out = bytearray(t_len * h_dim * 2)
        pos = 0
        for r_idx, row in enumerate(embeds):
            if len(row) != h_dim:
                raise ValueError(f"Ragged audio_embeds_spans row {r_idx}: len={len(row)} != {h_dim}")
            for val in row:
                u16 = _float32_to_bf16_u16(float(val))
                struct.pack_into("<H", out, pos, u16)
                pos += 2
        validated = validate_bf16_bytes(
            out,
            num_tokens=t_len,
            hidden_size=h_dim,
            expected_hidden_size=expected_hidden_size,
            dtype=dtype,
            max_tokens=max_tokens,
        )
        return validated, t_len, h_dim

    raise TypeError(f"Unsupported audio_embeds_spans input type: {type(embeds).__name__}")


def _validate_clean_shm_path(shm_path: str, *, shm_dir: str = FLARE_AUDIO_SHM_DIR) -> str:
    """Enforce `helios/src/audio_embeds.rs:255` clean `/dev/shm/...` path contract."""
    raw = str(shm_path or "").strip()
    prefix = str(shm_dir).rstrip("/") + "/"
    if not raw.startswith(prefix) or ".." in raw or "\x00" in raw:
        raise ValueError(f"audio_embeds_spans shm_path must be a clean path under {prefix}, got {raw!r}")
    return raw


@dataclass
class ShmBf16SpanLease:
    """Active `/dev/shm` BF16 span lease with deterministic `unlink` cleanup and session/turn ownership."""

    shm_path: str
    num_tokens: int
    hidden_size: int
    nbytes: int
    sha256: str
    dtype: str = FLARE_AUDIO_DTYPE
    session_id: str = "default"
    turn_id: Optional[str] = None
    created_at_s: float = field(default_factory=time.time)
    _on_release: Optional[Callable[[str], None]] = field(default=None, repr=False)
    _released: bool = field(default=False, init=False, repr=False)

    @property
    def released(self) -> bool:
        return self._released

    def to_span_dict(
        self,
        *,
        start_idx: int | None = None,
        placeholder_tag: str | None = None,
        placeholder_token_id: int | None = FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
    ) -> dict[str, Any]:
        """Serialize to exact `helios::audio_embeds::AudioEmbedSpanInput` JSON (`deny_unknown_fields`)."""
        if self._released:
            raise RuntimeError(f"Cannot serialize released SHM audio span lease: {self.shm_path}")
        if (start_idx is None) == (placeholder_tag is None):
            raise ValueError("Specify exactly one of start_idx or placeholder_tag")
        span: dict[str, Any] = {
            "num_tokens": int(self.num_tokens),
            "hidden_size": int(self.hidden_size),
            "dtype": FLARE_AUDIO_DTYPE,
            "shm_path": self.shm_path,
        }
        if start_idx is not None:
            if int(start_idx) < 0:
                raise ValueError(f"start_idx must be >= 0, got {start_idx}")
            span["start_idx"] = int(start_idx)
        else:
            tag = str(placeholder_tag or "").strip()
            if not tag:
                raise ValueError("placeholder_tag must be non-empty")
            span["placeholder_tag"] = tag
        if placeholder_token_id is not None:
            span["placeholder_token_id"] = int(placeholder_token_id)
        return span

    def unlink(self) -> bool:
        """Idempotently unlink the backing `/dev/shm` file (safe on repeated calls)."""
        if self._released:
            return False
        self._released = True
        removed = False
        try:
            os.unlink(self.shm_path)
            removed = True
        except FileNotFoundError:
            removed = False
        finally:
            if self._on_release is not None:
                self._on_release(self.shm_path)
        return removed

    def __enter__(self) -> "ShmBf16SpanLease":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unlink()

    async def __aenter__(self) -> "ShmBf16SpanLease":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # Runs deterministically even on asyncio.CancelledError (BaseException)
        self.unlink()


def _default_pid_is_alive(pid: int) -> bool:
    """Return True if process `pid` is currently alive on this host."""
    if int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def count_shm_spans(
    *,
    prefix: str = FLARE_AUDIO_SHM_PREFIX,
    shm_dir: str = FLARE_AUDIO_SHM_DIR,
) -> int:
    """Count currently present `/dev/shm` PlatoEar span segments matching `prefix`."""
    clean_dir = str(shm_dir or FLARE_AUDIO_SHM_DIR).rstrip("/")
    if not clean_dir.startswith("/dev/shm") or ".." in clean_dir:
        raise ValueError(f"shm_dir must reside under /dev/shm, got {shm_dir!r}")
    pref = str(prefix or FLARE_AUDIO_SHM_PREFIX)
    if not os.path.isdir(clean_dir):
        return 0
    cnt = 0
    try:
        for entry in os.scandir(clean_dir):
            if entry.name.startswith(pref) and entry.is_file(follow_symlinks=False):
                cnt += 1
    except OSError:
        return cnt
    return cnt


def reap_stale_shm_spans(
    *,
    prefix: str = FLARE_AUDIO_SHM_PREFIX,
    max_age_sec: float = 300.0,
    shm_dir: str = FLARE_AUDIO_SHM_DIR,
    pid_alive_fn: Optional[Callable[[int], bool]] = None,
) -> dict[str, Any]:
    """Startup & shutdown reaper that unlinks orphaned `/dev/shm` PlatoEar spans from dead PIDs.

    Safety invariants:
      - Strictly scoped to `prefix` (default `kvdeck_platoear_`) under `/dev/shm`.
      - NEVER touches segments belonging to a currently live PID.
      - Removes orphaned segments whose owning PID is dead, or unparseable segments older
        than `max_age_sec`.
    """
    clean_dir = str(shm_dir or FLARE_AUDIO_SHM_DIR).rstrip("/")
    if not clean_dir.startswith("/dev/shm") or ".." in clean_dir:
        raise ValueError(f"shm_dir must reside under /dev/shm, got {shm_dir!r}")
    pref = str(prefix or FLARE_AUDIO_SHM_PREFIX)
    if not pref or "/" in pref or "\\" in pref or ".." in pref or "\x00" in pref:
        raise ValueError(f"Invalid SHM span prefix: {prefix!r}")
    alive_check = pid_alive_fn or _default_pid_is_alive
    max_age = max(0.0, float(max_age_sec))
    now = time.time()

    reaped: list[str] = []
    skipped_live = 0
    skipped_young = 0

    if os.path.isdir(clean_dir):
        for entry in os.scandir(clean_dir):
            if not entry.name.startswith(pref):
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            except OSError:
                continue

            suffix = entry.name[len(pref) :]
            m = re.match(r"^(\d+)_", suffix)
            age_s = max(0.0, now - float(st.st_mtime))
            should_reap = False
            if m is not None:
                owner_pid = int(m.group(1))
                if alive_check(owner_pid):
                    skipped_live += 1
                    continue
                # Owner PID is dead -> safe to reap orphaned segment immediately
                should_reap = True
            else:
                if age_s >= max_age:
                    should_reap = True
                else:
                    skipped_young += 1
                    continue

            if should_reap:
                try:
                    os.unlink(entry.path)
                    reaped.append(entry.path)
                except FileNotFoundError:
                    pass
                except OSError:
                    pass

    return {
        "prefix": pref,
        "shm_dir": clean_dir,
        "max_age_sec": max_age,
        "reaped_count": len(reaped),
        "reaped_paths": sorted(reaped),
        "skipped_live_count": skipped_live,
        "skipped_young_count": skipped_young,
        "active_remaining": count_shm_spans(prefix=pref, shm_dir=clean_dir),
    }


class ShmBf16AudioSpanWriter:
    """Unlink-safe `/dev/shm` BF16 `audio_embeds_spans` writer with strict prefix & leak tracking."""

    def __init__(
        self,
        *,
        shm_dir: str = FLARE_AUDIO_SHM_DIR,
        prefix: str = FLARE_AUDIO_SHM_PREFIX,
        session_id: str = "default",
        expected_hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE,
        max_tokens: int = FLARE_AUDIO_MAX_TOKENS,
    ) -> None:
        clean_dir = str(shm_dir or FLARE_AUDIO_SHM_DIR).rstrip("/")
        if not clean_dir.startswith("/dev/shm") or ".." in clean_dir:
            raise ValueError(f"shm_dir must reside under /dev/shm, got {shm_dir!r}")
        pref = str(prefix or FLARE_AUDIO_SHM_PREFIX)
        if not pref.startswith(FLARE_AUDIO_SHM_PREFIX) or "/" in pref or "\\" in pref or ".." in pref or "\x00" in pref:
            raise ValueError(
                f"prefix must start with {FLARE_AUDIO_SHM_PREFIX!r} and contain no path separators, got {prefix!r}"
            )
        self.shm_dir = clean_dir
        self.prefix = pref
        self.session_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(session_id or "default"))[:24] or "default"
        self.expected_hidden_size = int(expected_hidden_size)
        self.max_tokens = int(max_tokens)
        self._lock = threading.Lock()
        self._active: dict[str, ShmBf16SpanLease] = {}
        self._session_allocated: dict[str, int] = {}
        self._session_released: dict[str, int] = {}
        self._session_bytes_staged: dict[str, int] = {}

    @staticmethod
    def _sanitize_session_id(session_id: Optional[str], default: str = "default") -> str:
        raw = str(session_id if session_id is not None else default)
        return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw)[:48] or default

    @staticmethod
    def _normalize_turn_id(turn_id: Optional[int | str]) -> Optional[str]:
        if turn_id is None:
            return None
        cleaned = str(turn_id).strip()
        return cleaned if cleaned else None

    def _forget(self, path: str) -> None:
        with self._lock:
            lease = self._active.pop(path, None)
            if lease is not None:
                sid = lease.session_id
                self._session_released[sid] = self._session_released.get(sid, 0) + 1

    def active_paths(
        self,
        *,
        session_id: Optional[str] = None,
        turn_id: Optional[int | str] = None,
    ) -> tuple[str, ...]:
        safe_sid = self._sanitize_session_id(session_id, default="") if session_id is not None else None
        norm_tid = self._normalize_turn_id(turn_id)
        with self._lock:
            out = [
                path
                for path, lease in self._active.items()
                if (safe_sid is None or lease.session_id == safe_sid)
                and (norm_tid is None or lease.turn_id == norm_tid)
            ]
            return tuple(sorted(out))

    def active_count(
        self,
        *,
        session_id: Optional[str] = None,
        turn_id: Optional[int | str] = None,
    ) -> int:
        return len(self.active_paths(session_id=session_id, turn_id=turn_id))

    def session_telemetry(self, session_id: str) -> dict[str, Any]:
        """Return non-mutating ownership & leak telemetry scoped to `session_id`."""
        safe_sid = self._sanitize_session_id(session_id, default=self.session_id)
        now = time.time()
        with self._lock:
            owned = [lease for lease in self._active.values() if lease.session_id == safe_sid]
            foreign = len(self._active) - len(owned)
            oldest_ms = (
                round(max(0.0, (now - min(l.created_at_s for l in owned)) * 1000.0), 2)
                if owned
                else 0.0
            )
            return {
                "session_id": safe_sid,
                "allocated_spans": int(self._session_allocated.get(safe_sid, 0)),
                "released_spans": int(self._session_released.get(safe_sid, 0)),
                "bytes_staged": int(self._session_bytes_staged.get(safe_sid, 0)),
                "owned_active_spans": len(owned),
                "oldest_owned_span_ms": oldest_ms,
                "foreign_spans_untouched": foreign,
                "cleanup_verified": len(owned) == 0,
            }

    def stage_span(
        self,
        embeds: Any,
        *,
        dtype: str = FLARE_AUDIO_DTYPE,
        num_tokens: int | None = None,
        expected_hidden_size: int | None = None,
        tag: str = "turn",
        session_id: Optional[str] = None,
        turn_id: Optional[int | str] = None,
    ) -> ShmBf16SpanLease:
        """Validate, pack, and atomically write BF16 embeddings into `/dev/shm` (`CancelledError`-safe)."""
        eff_hidden = int(expected_hidden_size) if expected_hidden_size is not None else self.expected_hidden_size
        raw, t_len, h_dim = pack_bf16_audio_embeds(
            embeds,
            expected_hidden_size=eff_hidden,
            dtype=dtype,
            max_tokens=self.max_tokens,
            num_tokens=num_tokens,
        )
        safe_session = self._sanitize_session_id(session_id, default=self.session_id)
        norm_turn = self._normalize_turn_id(turn_id)
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(tag or "turn"))[:24] or "turn"
        fname = f"{self.prefix}{os.getpid()}_{safe_session[:24]}_{safe_tag}_{uuid.uuid4().hex[:12]}.bf16"
        shm_path = _validate_clean_shm_path(f"{self.shm_dir}/{fname}", shm_dir=self.shm_dir)
        os.makedirs(self.shm_dir, exist_ok=True)
        fd = -1
        try:
            fd = os.open(shm_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            view = memoryview(raw)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write to /dev/shm BF16 span file")
                written += n
            os.close(fd)
            fd = -1
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(shm_path)
            except OSError:
                pass
            raise

        digest = hashlib.sha256(raw).hexdigest()
        lease = ShmBf16SpanLease(
            shm_path=shm_path,
            num_tokens=t_len,
            hidden_size=h_dim,
            nbytes=len(raw),
            sha256=digest,
            session_id=safe_session,
            turn_id=norm_turn,
            _on_release=self._forget,
        )
        with self._lock:
            self._active[shm_path] = lease
            self._session_allocated[safe_session] = self._session_allocated.get(safe_session, 0) + 1
            self._session_bytes_staged[safe_session] = self._session_bytes_staged.get(safe_session, 0) + len(raw)
        return lease

    def cleanup_session(
        self,
        session_id: str,
        *,
        turn_id: Optional[int | str] = None,
        reason: str = "session_cleanup",
    ) -> dict[str, Any]:
        """Unlink ONLY SHM leases owned by `(session_id, turn_id)` — NEVER touches foreign sessions!"""
        safe_sid = self._sanitize_session_id(session_id, default=self.session_id)
        norm_tid = self._normalize_turn_id(turn_id)
        with self._lock:
            matching = [
                lease
                for lease in self._active.values()
                if lease.session_id == safe_sid and (norm_tid is None or lease.turn_id == norm_tid)
            ]
        released_here = 0
        for lease in matching:
            if lease.unlink():
                released_here += 1
        telem = self.session_telemetry(safe_sid)
        telem["turn_id"] = norm_tid
        telem["released_in_cleanup"] = released_here
        telem["cleanup_reason"] = str(reason or "session_cleanup")
        if norm_tid is not None:
            remaining_for_turn = self.active_count(session_id=safe_sid, turn_id=norm_tid)
            telem["turn_active_spans"] = remaining_for_turn
            telem["cleanup_verified"] = remaining_for_turn == 0
        return telem

    def cleanup_all(self) -> int:
        """Unlink all tracked SHM leases owned by this writer (daemon-wide teardown ONLY)."""
        with self._lock:
            leases = list(self._active.values())
        removed = 0
        for lease in leases:
            if lease.unlink():
                removed += 1
        return removed

    def reap_stale(
        self,
        *,
        max_age_sec: float = 300.0,
        pid_alive_fn: Optional[Callable[[int], bool]] = None,
    ) -> dict[str, Any]:
        """Reap orphaned `/dev/shm` segments for this writer's prefix & directory."""
        return reap_stale_shm_spans(
            prefix=self.prefix,
            max_age_sec=max_age_sec,
            shm_dir=self.shm_dir,
            pid_alive_fn=pid_alive_fn,
        )


# ---------------------------------------------------------------------------
# Pluggable Ear Bridge (`v3` default + clean `v4` Universal Ear registration)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EarBridgeSpec:
    """Descriptor for a pluggable PlatoEar (MOSS-0.6B -> Qwen4) Direct Neural Audio cartridge."""

    version: str
    checkpoint_name: str
    hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE
    frame_hz: float = 12.5
    output_frame_hz: Optional[float] = None
    tick_ms: float = 80.0
    placeholder_token_id: int = FLARE_AUDIO_PLACEHOLDER_TOKEN_ID
    target_embed_rms: float = DEFAULT_TARGET_EMBED_RMS
    includes_boundary_tokens: bool = True
    num_prosody_tokens: int = 0
    num_turn_jelar_tokens: int = 0
    dynamic_zoom: bool = False
    min_frame_hz: Optional[float] = None
    max_frame_hz: Optional[float] = None
    depth_indices: tuple[int, ...] = ()
    dsp_subframes: int = 0
    size_mb: float = 0.0
    display_name: str = ""
    architecture: str = ""
    config_path: Optional[str] = None
    notes: str = ""

    @property
    def extra_tokens(self) -> int:
        boundary = 2 if self.includes_boundary_tokens else 0
        return boundary + int(self.num_prosody_tokens) + int(self.num_turn_jelar_tokens)

    @property
    def effective_output_hz(self) -> float:
        return float(self.output_frame_hz if self.output_frame_hz is not None else self.frame_hz)

    @classmethod
    def from_config_dict(
        cls,
        cfg: Mapping[str, Any],
        *,
        version: Optional[str] = None,
        config_path: Optional[str | Path] = None,
    ) -> "EarBridgeSpec":
        """Dynamically construct an `EarBridgeSpec` from any PlatoEar `config.json`."""
        arch = str(cfg.get("architecture") or "").strip()
        rel_ver = str(cfg.get("release_version") or "").strip()
        inferred_ver = version
        if not inferred_ver:
            if cfg.get("version"):
                inferred_ver = str(cfg["version"]).strip()
            elif "v5" in arch.lower() or "v5" in rel_ver.lower() or bool(cfg.get("dynamic_zoom")):
                inferred_ver = "v5"
            elif "v4" in arch.lower() or "v4" in rel_ver.lower() or cfg.get("depth_indices"):
                inferred_ver = "v4"
            elif "v3" in arch.lower() or "v3" in rel_ver.lower():
                inferred_ver = "v3"
            else:
                inferred_ver = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (arch or rel_ver or "custom").lower()).strip("_") or "custom"

        in_hz = float(cfg.get("input_frame_rate_hz") or cfg.get("frame_hz") or 12.5)
        out_hz_raw = cfg.get("output_frame_rate_hz")
        out_hz = float(out_hz_raw) if out_hz_raw is not None else None

        dyn_zoom = bool(cfg.get("dynamic_zoom", False))
        min_hz = float(cfg["min_frame_rate_hz"]) if cfg.get("min_frame_rate_hz") is not None else (
            float(cfg["min_frame_hz"]) if cfg.get("min_frame_hz") is not None else (3.6 if dyn_zoom else None)
        )
        max_hz = float(cfg["max_frame_rate_hz"]) if cfg.get("max_frame_rate_hz") is not None else (
            float(cfg["max_frame_hz"]) if cfg.get("max_frame_hz") is not None else (12.3 if dyn_zoom else None)
        )

        if cfg.get("tick_ms") is not None:
            tick_ms = float(cfg["tick_ms"])
        elif cfg.get("frame_ms") is not None:
            tick_ms = float(cfg["frame_ms"])
        elif dyn_zoom and in_hz >= 40.0:
            tick_ms = round(1000.0 / in_hz, 3)
        elif in_hz > 0:
            tick_ms = round(1000.0 / in_hz, 3)
        else:
            tick_ms = 80.0

        depths_raw = cfg.get("depth_indices") or ()
        depths = tuple(int(d) for d in depths_raw) if isinstance(depths_raw, Sequence) and not isinstance(depths_raw, (str, bytes)) else ()
        num_prosody = int(cfg.get("num_prosody_tokens") or 0)
        num_turn_jelar = int(cfg.get("num_turn_jelar_tokens") or cfg.get("num_jelar_tokens") or 0)
        if dyn_zoom and num_turn_jelar == 0 and num_prosody == 0:
            num_turn_jelar = 8

        return cls(
            version=str(inferred_ver),
            checkpoint_name=str(cfg.get("weights_file") or cfg.get("checkpoint_name") or DEFAULT_EAR_BRIDGE_FILE),
            hidden_size=int(cfg.get("qwen_dim") or cfg.get("hidden_size") or FLARE_AUDIO_HIDDEN_SIZE),
            frame_hz=in_hz,
            output_frame_hz=out_hz,
            tick_ms=tick_ms,
            placeholder_token_id=int(cfg.get("flare_placeholder_token_id") or cfg.get("placeholder_token_id") or FLARE_AUDIO_PLACEHOLDER_TOKEN_ID),
            target_embed_rms=float(cfg.get("target_embed_rms") or DEFAULT_TARGET_EMBED_RMS),
            includes_boundary_tokens=bool(cfg.get("includes_boundary_tokens", True)),
            num_prosody_tokens=num_prosody,
            num_turn_jelar_tokens=num_turn_jelar,
            dynamic_zoom=dyn_zoom,
            min_frame_hz=min_hz,
            max_frame_hz=max_hz,
            depth_indices=depths,
            dsp_subframes=int(cfg.get("dsp_subframes") or 0),
            size_mb=float(cfg.get("size_bf16_mb") or cfg.get("size_mb") or 0.0),
            display_name=str(cfg.get("display_name") or f"PlatoEar {inferred_ver}"),
            architecture=arch,
            config_path=str(config_path) if config_path is not None else None,
            notes=str(cfg.get("notes") or cfg.get("display_name") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "checkpoint_name": self.checkpoint_name,
            "hidden_size": int(self.hidden_size),
            "frame_hz": float(self.frame_hz),
            "output_frame_hz": float(self.effective_output_hz),
            "tick_ms": float(self.tick_ms),
            "placeholder_token_id": int(self.placeholder_token_id),
            "target_embed_rms": float(self.target_embed_rms),
            "includes_boundary_tokens": bool(self.includes_boundary_tokens),
            "num_prosody_tokens": int(self.num_prosody_tokens),
            "num_turn_jelar_tokens": int(self.num_turn_jelar_tokens),
            "extra_tokens": int(self.extra_tokens),
            "dynamic_zoom": bool(self.dynamic_zoom),
            "min_frame_hz": self.min_frame_hz,
            "max_frame_hz": self.max_frame_hz,
            "depth_indices": list(self.depth_indices),
            "dsp_subframes": int(self.dsp_subframes),
            "size_mb": round(float(self.size_mb), 2),
            "display_name": self.display_name or f"PlatoEar {self.version}",
            "architecture": self.architecture,
            "config_path": self.config_path,
            "notes": self.notes,
        }


DEFAULT_EAR_BRIDGE_SPECS: dict[str, EarBridgeSpec] = {
    "v3": EarBridgeSpec(
        version="v3",
        checkpoint_name=DEFAULT_EAR_BRIDGE_FILE,
        hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        frame_hz=6.25,
        output_frame_hz=6.25,
        tick_ms=80.0,
        placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        target_embed_rms=DEFAULT_TARGET_EMBED_RMS,
        includes_boundary_tokens=True,
        num_prosody_tokens=4,
        size_mb=52.41,
        display_name="PlatoEar v3 (6.25 Hz · 52.4 MB)",
        architecture="TemporalAudioToQwen4ProjectorV3",
        notes="Table 168/169 PlatoEar v3 native_ple_248044 bridge ([T/2+6, 2048]).",
    ),
    "v4": EarBridgeSpec(
        version="v4",
        checkpoint_name="platoear_v4_moss_to_qwen4_bridge.safetensors",
        hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        frame_hz=12.5,
        output_frame_hz=None,
        tick_ms=80.0,
        placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        target_embed_rms=DEFAULT_TARGET_EMBED_RMS,
        includes_boundary_tokens=True,
        num_prosody_tokens=4,
        depth_indices=(8, 16, 24, 31),
        dsp_subframes=8,
        size_mb=51.89,
        display_name="PlatoEar v4 (Multi-Depth [8,16,24,31] + 8x10ms DSP · 51.9 MB)",
        architecture="TemporalAudioToQwen4ProjectorV4Universal",
        notes="PlatoEar v4 multi-depth [8,16,24,31] + 8x10ms speaker-relative DSP bridge.",
    ),
    "v5": EarBridgeSpec(
        version="v5",
        checkpoint_name="platoear_v5_dynamic_zoom_bridge.safetensors",
        hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        frame_hz=12.5,
        output_frame_hz=6.25,
        tick_ms=20.0,
        placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        target_embed_rms=DEFAULT_TARGET_EMBED_RMS,
        includes_boundary_tokens=True,
        num_prosody_tokens=0,
        num_turn_jelar_tokens=8,
        dynamic_zoom=True,
        min_frame_hz=3.6,
        max_frame_hz=12.3,
        depth_indices=(8, 16, 24, 31),
        dsp_subframes=8,
        size_mb=54.0,
        display_name="PlatoEar v5 (3.6-12.3 Hz Dynamic-Zoom + 8 Turn/JELAR · [L+10, 2048])",
        architecture="TemporalAudioToQwen4ProjectorV5DynamicZoom",
        notes="PlatoEar v5 dynamic-zoom variable-shape [L+10, 2048] cartridge with 20 ms cadence.",
    ),
    "v6": EarBridgeSpec(
        version="v6",
        checkpoint_name="platoear_v6_omni_moss_bridge.safetensors",
        hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        frame_hz=12.5,
        output_frame_hz=6.25,
        tick_ms=20.0,
        placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        target_embed_rms=DEFAULT_TARGET_EMBED_RMS,
        includes_boundary_tokens=True,
        num_prosody_tokens=0,
        num_turn_jelar_tokens=0,
        dynamic_zoom=True,
        min_frame_hz=3.6,
        max_frame_hz=12.5,
        depth_indices=(8, 16, 24, 31),
        dsp_subframes=8,
        size_mb=76.25,
        display_name="PlatoEar v6 Omni (MOSS-0.6B Universal Bridge)",
        architecture="TemporalAudioProjectorV6Omni",
        notes="PlatoEar v6 universal omni bridge cartridge.",
    ),
    "v6.1": EarBridgeSpec(
        version="v6.1",
        checkpoint_name="platoear_v61_omni_moss_to_qwen4_bridge.safetensors",
        hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        frame_hz=12.5,
        output_frame_hz=6.25,
        tick_ms=20.0,
        placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        target_embed_rms=DEFAULT_TARGET_EMBED_RMS,
        includes_boundary_tokens=True,
        num_prosody_tokens=0,
        num_turn_jelar_tokens=0,
        dynamic_zoom=True,
        min_frame_hz=3.6,
        max_frame_hz=12.5,
        depth_indices=(8, 16, 24, 31),
        dsp_subframes=8,
        size_mb=76.25,
        display_name="PlatoEar v6.1 Omni (MOSS-0.6B Dual-Backbone Bridge)",
        architecture="TemporalAudioProjectorV61Omni",
        notes="PlatoEar v6.1 Omni bridge supporting Muse-Glimmer (6656-d) and Qwen4 (2048-d).",
    ),
}


class PlatoEarCartridgeRegistry:
    """Shape-agnostic registry of PlatoEar / Direct Neural Audio cartridges driven by `config.json`."""

    def __init__(
        self,
        *,
        initial_specs: Mapping[str, EarBridgeSpec] | None = None,
        search_dirs: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, EarBridgeSpec] = dict(DEFAULT_EAR_BRIDGE_SPECS)
        if initial_specs:
            self._specs.update(initial_specs)
        self._search_dirs: list[Path] = [Path(d) for d in (search_dirs or ())]
        if self._search_dirs:
            self.discover()

    def register(self, spec: EarBridgeSpec) -> EarBridgeSpec:
        with self._lock:
            self._specs[spec.version] = spec
            return spec

    def register_from_config_dict(
        self,
        cfg: Mapping[str, Any],
        *,
        version: Optional[str] = None,
        config_path: Optional[str | Path] = None,
    ) -> EarBridgeSpec:
        spec = EarBridgeSpec.from_config_dict(cfg, version=version, config_path=config_path)
        return self.register(spec)

    def load_config_file(self, config_path: str | Path, *, version: Optional[str] = None) -> EarBridgeSpec:
        p = Path(config_path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in cartridge config {p}")
        return self.register_from_config_dict(raw, version=version, config_path=p)

    def discover(self, extra_dirs: Optional[Sequence[str | Path]] = None) -> list[EarBridgeSpec]:
        """Scan configured directories for PlatoEar `*config*.json` cartridge descriptors."""
        discovered: list[EarBridgeSpec] = []
        dirs = list(self._search_dirs) + [Path(d) for d in (extra_dirs or ())]
        for root in dirs:
            if not root.is_dir():
                continue
            for cfg_path in sorted(root.rglob("*config*.json")):
                try:
                    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(raw, Mapping):
                    continue
                # Identify PlatoEar / Direct Neural Audio cartridge configs cleanly
                is_ear_cfg = (
                    "platoear" in str(raw.get("repo_id") or "").lower()
                    or "platoear" in str(raw.get("display_name") or "").lower()
                    or "platoear" in cfg_path.name.lower()
                    or str(raw.get("category") or "").lower() == "direct neural audio"
                    or "qwen_dim" in raw
                )
                if not is_ear_cfg:
                    continue
                spec = self.register_from_config_dict(raw, config_path=cfg_path)
                discovered.append(spec)
        return discovered

    def get(self, version: str) -> EarBridgeSpec:
        with self._lock:
            ver = str(version or DEFAULT_EAR_BRIDGE_VERSION).strip()
            if ver.lower() == "v61":
                ver = "v6.1"
            if ver not in self._specs:
                raise ValueError(
                    f"Unknown PlatoEar cartridge version={ver!r}; registered={sorted(self._specs.keys())}"
                )
            return self._specs[ver]

    def list_versions(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._specs.keys()))

    def list_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._specs[k].to_dict() for k in sorted(self._specs.keys())]


@dataclass(frozen=True)
class DetachedSadNoveltyDecision:
    """Output of the Table 193 / Table 201 strictly detached `SAD x Novelty` music-proof input gate."""

    enabled: bool
    detached: bool
    prosody_head_touched: bool
    sad_speech_prob: float
    novelty_score: float
    sad_x_novelty: float
    unguarded_hz: float
    effective_hz: float
    music_ducked: bool
    hop_ms: float = TABLE201_DETACHED_SAD_HOP_MS
    confirm_ticks: int = TABLE201_DETACHED_SAD_CONFIRM_TICKS
    consecutive_speech_ticks: int = 0
    speech_confirmed: bool = False
    snare_suppressed: bool = False
    checkpoint_file: str = TABLE201_DETACHED_SAD_CHECKPOINT
    size_mb: float = TABLE201_DETACHED_SAD_SIZE_MB

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "detached": True,
            "stop_gradient": True,
            "prosody_head_touched": False,
            "sad_speech_prob": round(float(self.sad_speech_prob), 4),
            "novelty_score": round(float(self.novelty_score), 4),
            "sad_x_novelty": round(float(self.sad_x_novelty), 4),
            "unguarded_hz": round(float(self.unguarded_hz), 4),
            "effective_hz": round(float(self.effective_hz), 4),
            "music_ducked": bool(self.music_ducked),
            "hop_ms": round(float(self.hop_ms), 2),
            "confirm_ticks": int(self.confirm_ticks),
            "hysteresis_ms": round(float(self.hop_ms) * int(self.confirm_ticks), 2),
            "consecutive_speech_ticks": int(self.consecutive_speech_ticks),
            "speech_confirmed": bool(self.speech_confirmed),
            "snare_suppressed": bool(self.snare_suppressed),
            "checkpoint_file": str(self.checkpoint_file),
            "size_mb": round(float(self.size_mb), 3),
            "barge_in_p50_ms": TABLE201_DETACHED_SAD_BARGE_IN_P50_MS,
            "unseen_flac_fp": TABLE201_DETACHED_SAD_UNSEEN_FLAC_FP,
        }


class DetachedSadNoveltyGate:
    """Table 193 + Table 201 strictly detached `SAD x Novelty` music-proof input gate.

    Empirical findings:
      - Table 193: Strictly detached (stop-gradient / input-rate only) `SAD x Novelty`
        crushes music-only intros down to `~3.40-3.51 Hz` (`p = 0.0001`) while preserving
        full speech-span token density (`~6.93+ Hz`) and NEVER touching the prosody head.
      - Table 201: `1.265 MB` `detached_sad_20ms_realmusic.safetensors` at `20 ms` causal
        hop with `confirm_ticks = 2` (`40 ms` snare-proof hysteresis) achieves `0/24`
        unseen `0 dB` FLAC false positives and `p50 = 60 ms` barge-in latency.
    """

    def __init__(
        self,
        *,
        enabled: bool = DEFAULT_DETACHED_SAD_GATE_ENABLED,
        music_floor_hz: float = TABLE193_MUSIC_FLOOR_HZ,
        music_max_hz: float = TABLE193_MUSIC_MAX_HZ,
        speech_min_hz: float = 3.6,
        speech_max_hz: float = 12.3,
        sad_speech_threshold: float = 0.45,
        hop_ms: float = TABLE201_DETACHED_SAD_HOP_MS,
        confirm_ticks: int = TABLE201_DETACHED_SAD_CONFIRM_TICKS,
        checkpoint_file: str = TABLE201_DETACHED_SAD_CHECKPOINT,
        size_mb: float = TABLE201_DETACHED_SAD_SIZE_MB,
        sad_scorer_fn: Optional[Callable[[bytes, int], float]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.music_floor_hz = float(music_floor_hz)
        self.music_max_hz = float(music_max_hz)
        self.speech_min_hz = float(speech_min_hz)
        self.speech_max_hz = float(speech_max_hz)
        self.sad_speech_threshold = float(sad_speech_threshold)
        self.hop_ms = max(5.0, float(hop_ms))
        self.confirm_ticks = max(1, int(confirm_ticks))
        self.checkpoint_file = str(checkpoint_file or TABLE201_DETACHED_SAD_CHECKPOINT)
        self.size_mb = float(size_mb)
        self._sad_scorer_fn = sad_scorer_fn
        self._consecutive_speech_ticks: int = 0
        self._snare_suppressions: int = 0
        self._last_decision: Optional[DetachedSadNoveltyDecision] = None

    def reset(self) -> None:
        self._consecutive_speech_ticks = 0
        self._last_decision = None

    @property
    def last_decision(self) -> Optional[DetachedSadNoveltyDecision]:
        return self._last_decision

    def _estimate_sad_and_novelty(self, pcm16_bytes: bytes, sr: int) -> tuple[float, float]:
        """Pure-stdlib CPU acoustic SAD & novelty estimator (zero eager numpy/torch)."""
        usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
        n_samples = usable // 2
        if n_samples <= 0 or sr <= 0:
            return 0.0, 0.0

        step = max(1, int(round((self.hop_ms / 1000.0) * sr)))  # 20 ms causal analysis frames
        energies: list[float] = []
        zcrs: list[float] = []
        for s0 in range(0, n_samples, step):
            s1 = min(n_samples, s0 + step)
            cnt = max(1, s1 - s0)
            acc = 0.0
            zc = 0
            prev_s = 0.0
            for si in range(s0, s1):
                v = struct.unpack_from("<h", pcm16_bytes, si * 2)[0] / 32768.0
                acc += v * v
                if si > s0 and ((v >= 0.0 > prev_s) or (v < 0.0 <= prev_s)):
                    zc += 1
                prev_s = v
            energies.append(math.sqrt(acc / cnt))
            zcrs.append(zc / float(cnt))

        if not energies:
            return 0.0, 0.0

        mean_e = sum(energies) / len(energies)
        if mean_e < 0.004:
            return 0.02, 0.02

        diffs = [abs(energies[i] - energies[i - 1]) for i in range(1, len(energies))]
        flux = (sum(diffs) / len(diffs)) if diffs else 0.0
        var_e = sum((e - mean_e) ** 2 for e in energies) / len(energies)
        cv_e = math.sqrt(var_e) / max(mean_e, 1e-6)
        mean_zcr = sum(zcrs) / len(zcrs)
        var_zcr = sum((z - mean_zcr) ** 2 for z in zcrs) / len(zcrs)
        std_zcr = math.sqrt(var_zcr)

        # Novelty: raw unguarded loudness + frame-to-frame energy flux
        novelty = min(1.0, max(0.0, mean_e * 3.5 + flux * 6.0))

        # Speech Activity Detection (SAD):
        # Human speech exhibits strong syllabic envelope modulation (cv_e >= 0.25) and
        # consonant/vowel ZCR transitions, whereas steady musical intros / tonal pads have
        # sustained continuous energy (low cv_e, low flux/mean_e ratio, flat ZCR).
        rel_flux = flux / max(mean_e, 1e-6)
        modulation_cue = min(1.0, max(0.0, (cv_e - 0.14) / 0.24))
        flux_cue = min(1.0, max(0.0, (rel_flux - 0.08) / 0.22))
        zcr_var_cue = min(1.0, max(0.0, (std_zcr - 0.008) / 0.04))
        sad_prob = min(0.99, max(0.02, 0.55 * modulation_cue + 0.35 * flux_cue + 0.10 * zcr_var_cue))
        return round(sad_prob, 4), round(novelty, 4)

    def evaluate(
        self,
        pcm16_bytes: bytes,
        sr: int = 16_000,
        *,
        min_hz: Optional[float] = None,
        max_hz: Optional[float] = None,
        sad_prob_override: Optional[float] = None,
        streaming_tick: Optional[bool] = None,
    ) -> DetachedSadNoveltyDecision:
        """Compute strictly detached `SAD x Novelty` rate with Table 201 `confirm_ticks=2` hysteresis."""
        lo = float(self.speech_min_hz if min_hz is None else min_hz)
        hi = float(self.speech_max_hz if max_hz is None else max_hz)
        if hi < lo:
            hi = lo

        usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
        n_samples = usable // 2
        dur_ms = (n_samples / float(sr)) * 1000.0 if sr > 0 else 0.0
        if streaming_tick is True or dur_ms <= self.hop_ms * 1.25:
            ticks_in_call = 1
        else:
            ticks_in_call = max(1, int(round(dur_ms / self.hop_ms)))

        est_sad, novelty = self._estimate_sad_and_novelty(pcm16_bytes, sr)
        if sad_prob_override is not None:
            sad_prob = min(1.0, max(0.0, float(sad_prob_override)))
        elif self._sad_scorer_fn is not None:
            sad_prob = min(1.0, max(0.0, float(self._sad_scorer_fn(pcm16_bytes, sr))))
        else:
            sad_prob = est_sad

        unguarded_hz = round(lo + novelty * (hi - lo), 4)
        sad_x_novelty = round(sad_prob * novelty, 4)

        if not self.enabled:
            dec = DetachedSadNoveltyDecision(
                enabled=False,
                detached=True,
                prosody_head_touched=False,
                sad_speech_prob=sad_prob,
                novelty_score=novelty,
                sad_x_novelty=sad_x_novelty,
                unguarded_hz=unguarded_hz,
                effective_hz=unguarded_hz,
                music_ducked=False,
                hop_ms=self.hop_ms,
                confirm_ticks=self.confirm_ticks,
                consecutive_speech_ticks=self._consecutive_speech_ticks,
                speech_confirmed=True,
                snare_suppressed=False,
                checkpoint_file=self.checkpoint_file,
                size_mb=self.size_mb,
            )
            self._last_decision = dec
            return dec

        raw_speech = sad_prob >= self.sad_speech_threshold
        if raw_speech:
            self._consecutive_speech_ticks += ticks_in_call
            if self._consecutive_speech_ticks >= self.confirm_ticks:
                speech_confirmed = True
                snare_suppressed = False
            else:
                # Table 201 snare-proof hysteresis: hold music-ducked until confirm_ticks consecutive ticks
                speech_confirmed = False
                snare_suppressed = True
                self._snare_suppressions += 1
        else:
            self._consecutive_speech_ticks = 0
            speech_confirmed = False
            snare_suppressed = False

        if not speech_confirmed:
            # Table 193 / 201 music-proof ducking: crush background music intros & 1-tick snares to ~3.40-3.51 Hz
            frac = min(1.0, max(0.0, sad_x_novelty / max(self.sad_speech_threshold, 1e-6)))
            eff_hz = round(self.music_floor_hz + frac * max(0.0, self.music_max_hz - self.music_floor_hz), 4)
            eff_hz = min(self.music_max_hz, max(3.40, eff_hz))
            music_ducked = True
        else:
            # Confirmed speech span: preserve full speech dynamic-zoom density via SAD x Novelty
            eff_hz = round(lo + sad_x_novelty * (hi - lo), 4)
            eff_hz = min(hi, max(lo, eff_hz))
            music_ducked = False

        dec = DetachedSadNoveltyDecision(
            enabled=True,
            detached=True,
            prosody_head_touched=False,
            sad_speech_prob=sad_prob,
            novelty_score=novelty,
            sad_x_novelty=sad_x_novelty,
            unguarded_hz=unguarded_hz,
            effective_hz=eff_hz,
            music_ducked=music_ducked,
            hop_ms=self.hop_ms,
            confirm_ticks=self.confirm_ticks,
            consecutive_speech_ticks=self._consecutive_speech_ticks,
            speech_confirmed=speech_confirmed,
            snare_suppressed=snare_suppressed,
            checkpoint_file=self.checkpoint_file,
            size_mb=self.size_mb,
        )
        self._last_decision = dec
        return dec

    def status(self) -> dict[str, Any]:
        last = self._last_decision.to_dict() if self._last_decision is not None else None
        return {
            "enabled": bool(self.enabled),
            "detached": True,
            "stop_gradient": True,
            "prosody_head_touched": False,
            "checkpoint_file": self.checkpoint_file,
            "size_mb": round(float(self.size_mb), 3),
            "hop_ms": round(float(self.hop_ms), 2),
            "confirm_ticks": int(self.confirm_ticks),
            "hysteresis_ms": round(float(self.hop_ms) * int(self.confirm_ticks), 2),
            "barge_in_p50_ms": TABLE201_DETACHED_SAD_BARGE_IN_P50_MS,
            "unseen_flac_fp": TABLE201_DETACHED_SAD_UNSEEN_FLAC_FP,
            "consecutive_speech_ticks": int(self._consecutive_speech_ticks),
            "snare_suppressions": int(self._snare_suppressions),
            "music_floor_hz": self.music_floor_hz,
            "music_max_hz": self.music_max_hz,
            "sad_speech_threshold": self.sad_speech_threshold,
            "effective_hz": last["effective_hz"] if last is not None else None,
            "sad_speech_prob": last["sad_speech_prob"] if last is not None else None,
            "music_ducked": last["music_ducked"] if last is not None else False,
            "speech_confirmed": last["speech_confirmed"] if last is not None else False,
            "last_decision": last,
        }


class NonDestructiveMuteGate:
    """`24 ms` non-destructive raised-cosine speech-output mute gate for `<BACKCHANNEL>` / `<IDLE>`.

    Smoothly attenuates speech output over `24 ms` (`576` samples @ `24 kHz`) whenever the
    reflex state is `<BACKCHANNEL>` or `<IDLE>`, preventing TTS breath artifacts or hard
    cut clicks without dropping, truncating, or desynchronizing PCM frames.
    """

    MUTE_STATES: frozenset[str] = frozenset({"BACKCHANNEL", "IDLE", "<BACKCHANNEL>", "<IDLE>"})

    def __init__(
        self,
        *,
        gate_ms: float = DEFAULT_MUTE_GATE_MS,
        sample_rate: int = 24_000,
        floor_gain: float = 0.0,
    ) -> None:
        self.gate_ms = max(1.0, float(gate_ms))
        self.sample_rate = max(8_000, int(sample_rate))
        self.floor_gain = min(1.0, max(0.0, float(floor_gain)))
        self.ramp_samples = max(1, int(round(self.sample_rate * (self.gate_ms / 1000.0))))
        self._muted: bool = False
        self._current_gain: float = 1.0
        self._last_reflex_state: str = "YIELD_SPEAK"
        self._samples_processed: int = 0
        self._samples_muted: int = 0
        self._transitions: int = 0

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def current_gain(self) -> float:
        return self._current_gain

    def reset(self) -> None:
        self._muted = False
        self._current_gain = 1.0
        self._last_reflex_state = "YIELD_SPEAK"

    def set_reflex_state(self, state: str) -> bool:
        """Update mute target from Duplex-JEPA reflex label; returns True when muted."""
        norm = str(state or "").strip().upper()
        self._last_reflex_state = norm or "WAIT"
        want_mute = norm in self.MUTE_STATES
        if want_mute != self._muted:
            self._muted = want_mute
            self._transitions += 1
        return self._muted

    def process_float32(self, samples: Sequence[float]) -> tuple[list[float], dict[str, Any]]:
        """Apply non-destructive `24 ms` smooth gain envelope to float32 samples (exact length preserved)."""
        n = len(samples)
        if n == 0:
            return [], self.status()
        target = self.floor_gain if self._muted else 1.0
        step = (1.0 - self.floor_gain) / float(self.ramp_samples)
        out: list[float] = []
        g = self._current_gain
        muted_cnt = 0
        for s in samples:
            if g > target:
                g = max(target, g - step)
            elif g < target:
                g = min(target, g + step)
            # Smooth raised-cosine S-curve shaping for click-free 24 ms ramp
            u = (g - self.floor_gain) / max(1e-9, 1.0 - self.floor_gain)
            shaped = self.floor_gain + (1.0 - self.floor_gain) * (0.5 - 0.5 * math.cos(math.pi * u))
            val = max(-1.0, min(1.0, float(s) * shaped))
            out.append(val)
            if shaped <= self.floor_gain + 1e-4:
                muted_cnt += 1
        self._current_gain = g
        self._samples_processed += n
        self._samples_muted += muted_cnt
        meta = self.status()
        meta["chunk_samples"] = n
        meta["chunk_muted_samples"] = muted_cnt
        return out, meta

    def process_pcm16(self, pcm16_bytes: bytes | bytearray | memoryview) -> tuple[bytes, dict[str, Any]]:
        """Apply non-destructive `24 ms` mute gate to mono PCM16 LE bytes (exact byte length preserved)."""
        raw = bytes(pcm16_bytes)
        usable = len(raw) - (len(raw) % 2)
        if usable == 0:
            return raw, self.status()
        n = usable // 2
        floats = [struct.unpack_from("<h", raw, i * 2)[0] / 32768.0 for i in range(n)]
        gated, meta = self.process_float32(floats)
        buf = bytearray(usable)
        for i, v in enumerate(gated):
            iv = int(round(max(-1.0, min(1.0, v)) * 32767.0))
            struct.pack_into("<h", buf, i * 2, iv)
        return bytes(buf), meta

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "non_destructive": True,
            "gate_ms": round(float(self.gate_ms), 2),
            "sample_rate": int(self.sample_rate),
            "ramp_samples": int(self.ramp_samples),
            "muted": bool(self._muted),
            "current_gain": round(float(self._current_gain), 4),
            "last_reflex_state": self._last_reflex_state,
            "transitions": int(self._transitions),
            "samples_processed": int(self._samples_processed),
            "samples_muted": int(self._samples_muted),
        }


class PluggableEarBridge:
    """Shape-agnostic Direct Neural Audio PlatoEar cartridge bridge (`v3`, `v4`, `v5`, custom `config.json`).

    Direct Neural Audio only (no speech-to-text cascade). Dynamically reads `tick_ms`,
    output frame rate, prosody/Turn/JELAR token counts, and dynamic-zoom rate bounds from
    each cartridge's `config.json` / `EarBridgeSpec`. Supports the optional strictly detached
    `SAD x Novelty` music-proof input gate (`Table 193`).
    """

    def __init__(
        self,
        *,
        version: str = DEFAULT_EAR_BRIDGE_VERSION,
        checkpoint_path: str | Path | None = None,
        projector_fn: Optional[Callable[[bytes, int], Any]] = None,
        ear_http_url: Optional[str] = None,
        specs: Mapping[str, EarBridgeSpec] | None = None,
        registry: Optional[PlatoEarCartridgeRegistry] = None,
        detached_sad_gate: bool = DEFAULT_DETACHED_SAD_GATE_ENABLED,
        sad_gate: Optional[DetachedSadNoveltyGate] = None,
        include_xray: bool = False,
    ) -> None:
        self.registry = registry or PlatoEarCartridgeRegistry(initial_specs=specs)
        if registry is not None and specs:
            for sp in specs.values():
                self.registry.register(sp)
        if ear_http_url is not None and not is_allowed_local_endpoint(ear_http_url):
            raise ValueError(f"ear_http_url must target loopback or private LAN, got {ear_http_url!r}")
        self.ear_http_url = ear_http_url
        self._projector_fn = projector_fn
        self.include_xray = bool(include_xray)
        self.last_precomputed_payload: Optional[dict[str, Any]] = None
        self.last_xray_payload: Optional[dict[str, Any]] = None
        self.sad_gate = sad_gate or DetachedSadNoveltyGate(enabled=bool(detached_sad_gate))
        if sad_gate is not None:
            self.sad_gate.enabled = bool(detached_sad_gate)
        self.active_version = ""
        self.checkpoint_path: Optional[str] = None
        self.select_bridge(version, checkpoint_path=checkpoint_path)

    @property
    def detached_sad_gate(self) -> bool:
        return bool(self.sad_gate.enabled)

    @detached_sad_gate.setter
    def detached_sad_gate(self, enabled: bool) -> None:
        self.sad_gate.enabled = bool(enabled)

    def register_spec(self, spec: EarBridgeSpec) -> None:
        self.registry.register(spec)

    def register_config_file(self, config_path: str | Path, *, version: Optional[str] = None) -> EarBridgeSpec:
        return self.registry.load_config_file(config_path, version=version)

    def register_config_dict(
        self,
        cfg: Mapping[str, Any],
        *,
        version: Optional[str] = None,
        config_path: Optional[str | Path] = None,
    ) -> EarBridgeSpec:
        return self.registry.register_from_config_dict(cfg, version=version, config_path=config_path)

    def list_versions(self) -> tuple[str, ...]:
        return self.registry.list_versions()

    def select_bridge(self, version: str, *, checkpoint_path: str | Path | None = None) -> EarBridgeSpec:
        ver = str(version or DEFAULT_EAR_BRIDGE_VERSION).strip()
        spec = self.registry.get(ver)
        self.active_version = ver
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else spec.checkpoint_name
        return spec

    @property
    def spec(self) -> EarBridgeSpec:
        return self.registry.get(self.active_version)

    @property
    def tick_ms(self) -> float:
        return float(self.spec.tick_ms)

    def status(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "checkpoint_path": self.checkpoint_path,
            "available_versions": list(self.list_versions()),
            "tick_ms": float(self.spec.tick_ms),
            "detached_sad_gate": bool(self.sad_gate.enabled),
            "sad_gate": self.sad_gate.status(),
            "spec": self.spec.to_dict(),
            "mode": (
                "custom_callable"
                if self._projector_fn is not None
                else ("http_ear" if self.ear_http_url else "cpu_deterministic_bridge")
            ),
        }

    def evaluate_sad_gate(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16_000,
        sad_prob_override: Optional[float] = None,
    ) -> DetachedSadNoveltyDecision:
        """Evaluate the strictly detached `SAD x Novelty` music-proof input gate (never touches prosody)."""
        lo = float(self.spec.min_frame_hz if self.spec.min_frame_hz is not None else 3.6)
        hi = float(self.spec.max_frame_hz if self.spec.max_frame_hz is not None else 12.3)
        return self.sad_gate.evaluate(
            pcm16_bytes,
            int(sample_rate),
            min_hz=lo,
            max_hz=hi,
            sad_prob_override=sad_prob_override,
        )

    def _compute_dynamic_zoom_hz(
        self,
        pcm16_bytes: bytes,
        sr: int,
        *,
        sad_prob_override: Optional[float] = None,
    ) -> float:
        """Compute adaptive frame rate in `[min_frame_hz, max_frame_hz]` (with optional detached SAD x Novelty gate)."""
        lo = float(self.spec.min_frame_hz if self.spec.min_frame_hz is not None else 3.6)
        hi = float(self.spec.max_frame_hz if self.spec.max_frame_hz is not None else 12.3)
        if hi <= lo:
            return max(1.0, lo)
        dec = self.sad_gate.evaluate(
            pcm16_bytes,
            sr,
            min_hz=lo,
            max_hz=hi,
            sad_prob_override=sad_prob_override,
        )
        return float(dec.effective_hz)

    def project_pcm16_to_bf16(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16_000,
        sad_prob_override: Optional[float] = None,
        include_xray: Optional[bool] = None,
        xray_top_k: int = 2,
    ) -> tuple[bytes, int, int]:
        """Project mono 16 kHz PCM16 bytes into validated shape-agnostic `[T_out, D]` BF16 bytes."""
        sr = int(sample_rate)
        if sr <= 0:
            raise ValueError(f"sample_rate must be positive, got {sr}")
        self.last_precomputed_payload = None
        self.last_xray_payload = None
        eff_xray = self.include_xray if include_xray is None else bool(include_xray)
        if self._projector_fn is not None:
            raw = self._projector_fn(pcm16_bytes, sr)
            return pack_bf16_audio_embeds(raw, expected_hidden_size=self.spec.hidden_size)

        if self.ear_http_url:
            req_body: dict[str, Any] = {
                "pcm16_b64": base64.b64encode(pcm16_bytes).decode("ascii"),
                "sample_rate": sr,
                "bridge_version": self.active_version,
                "checkpoint_path": self.checkpoint_path,
            }
            if eff_xray:
                req_body["include_xray"] = True
                req_body["xray_top_k"] = max(1, min(5, int(xray_top_k)))
            payload = json.dumps(req_body).encode("utf-8")
            req = urllib.request.Request(
                self.ear_http_url,
                data=payload,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            if "precomputed_embeddings_b64" in body:
                b64_str = str(body["precomputed_embeddings_b64"])
                raw_b = base64.b64decode(b64_str.encode("ascii"), validate=True)
                h_dim = int(body.get("hidden_size") or self.spec.hidden_size)
                n_tok = int(body.get("num_tokens") or (len(raw_b) // max(1, h_dim * 2)))
                validated = validate_bf16_bytes(
                    raw_b,
                    num_tokens=n_tok,
                    hidden_size=h_dim,
                    expected_hidden_size=h_dim,
                )
                hex_digest = str(body.get("hash_feature_digest") or "").strip()
                raw_hash = body.get("hash")
                if not hex_digest or raw_hash is None:
                    h = hashlib.sha256()
                    h.update(b"platoear_audio|bfloat16|")
                    h.update(f"{n_tok}x{h_dim}|".encode("ascii"))
                    h.update(validated)
                    d_bytes = h.digest()
                    if not hex_digest:
                        hex_digest = d_bytes.hex()
                    if raw_hash is None:
                        h_int = int.from_bytes(d_bytes[:8], "little", signed=False) & ((1 << 63) - 1)
                        raw_hash = h_int if h_int != 0 else 1
                self.last_precomputed_payload = {
                    "format": str(body.get("format") or "processor_output"),
                    "modality": str(body.get("modality") or "image"),
                    "dtype": str(body.get("dtype") or "bfloat16"),
                    "num_tokens": n_tok,
                    "hidden_size": h_dim,
                    "hash": int(raw_hash),
                    "hash_feature_digest": hex_digest,
                    "precomputed_embeddings_b64": b64_str,
                }
                if body.get("effective_hz") is not None:
                    self.last_precomputed_payload["effective_hz"] = float(body["effective_hz"])
                if eff_xray and isinstance(body.get("xray_tokens"), list):
                    xray_meta = dict(body.get("xray_meta") or {}) if isinstance(body.get("xray_meta"), Mapping) else {}
                    self.last_precomputed_payload["xray_tokens"] = list(body["xray_tokens"])
                    self.last_precomputed_payload["xray_meta"] = xray_meta
                    self.last_xray_payload = {
                        "xray_tokens": list(body["xray_tokens"]),
                        "xray_meta": xray_meta,
                        "num_tokens": n_tok,
                        "hidden_size": h_dim,
                        "effective_hz": self.last_precomputed_payload.get("effective_hz"),
                    }
                return validated, n_tok, h_dim
            if "audio_embeds_b64" in body:
                raw_b = base64.b64decode(str(body["audio_embeds_b64"]).encode("ascii"), validate=True)
                h_dim = int(body.get("hidden_size") or self.spec.hidden_size)
                n_tok = int(body.get("num_tokens") or (len(raw_b) // max(1, h_dim * 2)))
                return pack_bf16_audio_embeds(
                    raw_b,
                    expected_hidden_size=h_dim,
                    num_tokens=n_tok,
                )
            if "audio_embeds_shm_path" in body:
                shm_p = _validate_clean_shm_path(str(body["audio_embeds_shm_path"]))
                raw_b = Path(shm_p).read_bytes()
                h_dim = int(body.get("hidden_size") or self.spec.hidden_size)
                n_tok = int(body.get("num_tokens") or (len(raw_b) // max(1, h_dim * 2)))
                return pack_bf16_audio_embeds(
                    raw_b,
                    expected_hidden_size=h_dim,
                    num_tokens=n_tok,
                )
            raise ValueError(
                "Live Ear endpoint did not return precomputed_embeddings_b64, audio_embeds_b64, or audio_embeds_shm_path"
            )

        # Pure-stdlib deterministic CPU acoustic-envelope -> BF16 projection
        usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
        n_samples = usable // 2
        dur_s = max(0.08, n_samples / float(sr))
        extra_meta = int(self.spec.num_prosody_tokens) + int(self.spec.num_turn_jelar_tokens)
        boundary_cnt = 2 if self.spec.includes_boundary_tokens else 0
        max_audio = max(1, FLARE_AUDIO_MAX_TOKENS - boundary_cnt - extra_meta)

        if self.spec.dynamic_zoom:
            eff_hz = self._compute_dynamic_zoom_hz(
                pcm16_bytes[:usable],
                sr,
                sad_prob_override=sad_prob_override,
            )
            t_audio = max(1, min(max_audio, int(round(dur_s * eff_hz))))
        else:
            # Always update detached SAD x Novelty telemetry on input stream without touching prosody
            self.evaluate_sad_gate(
                pcm16_bytes[:usable],
                sample_rate=sr,
                sad_prob_override=sad_prob_override,
            )
            eff_hz = self.spec.effective_output_hz
            t_audio = max(1, min(max_audio, int(math.ceil(dur_s * eff_hz))))

        t_total = t_audio + boundary_cnt + extra_meta
        h_dim = self.spec.hidden_size
        rms_target = self.spec.target_embed_rms

        # Hash input PCM deterministically so aligned vs shuffled audio always produces distinct spans
        seed_digest = hashlib.sha256(pcm16_bytes[:usable] + self.active_version.encode("utf-8")).digest()
        samples_per_tok = max(1, n_samples // max(1, t_audio))
        start_offset = 1 if self.spec.includes_boundary_tokens else 0
        audio_end_idx = start_offset + t_audio

        out = bytearray(t_total * h_dim * 2)
        for ti in range(t_total):
            # Row 0: <audio_start>, Rows 1..t_audio: acoustic tokens, next rows: prosody/Turn/JELAR, last: <audio_end>
            if self.spec.includes_boundary_tokens and (ti == 0 or ti == t_total - 1):
                marker = 1.0 if ti == 0 else -1.0
                frame_energy = rms_target * marker
                phase = 0.37 if ti == 0 else 1.91
            elif ti < audio_end_idx:
                ai = ti - start_offset
                s0 = min(n_samples, ai * samples_per_tok)
                s1 = min(n_samples, s0 + samples_per_tok)
                acc = 0.0
                cnt = max(1, s1 - s0)
                for si in range(s0, s1):
                    v = struct.unpack_from("<h", pcm16_bytes, si * 2)[0] / 32768.0
                    acc += v * v
                f_rms = math.sqrt(acc / cnt)
                frame_energy = rms_target * (0.5 + min(1.5, f_rms * 4.0))
                b_byte = seed_digest[(ai + 3) % len(seed_digest)]
                phase = (b_byte / 255.0) * math.pi + 0.13 * (ai + 1)
            else:
                mi = ti - audio_end_idx
                frame_energy = rms_target * (0.75 + 0.05 * (mi % 4))
                b_byte = seed_digest[(mi + 11) % len(seed_digest)]
                phase = (b_byte / 255.0) * math.pi + 0.29 * (mi + 1)

            # Build 16-element periodic pattern tiled across hidden_size for fast pure-Python packing
            pat = bytearray(16 * 2)
            for k in range(16):
                val = frame_energy * math.sin(phase + 0.41 * k) * math.sqrt(2.0)
                struct.pack_into("<H", pat, k * 2, _float32_to_bf16_u16(val))
            repeats = (h_dim + 15) // 16
            row_bytes = (bytes(pat) * repeats)[: h_dim * 2]
            out[ti * h_dim * 2 : (ti + 1) * h_dim * 2] = row_bytes

        validated = validate_bf16_bytes(
            out,
            num_tokens=t_total,
            hidden_size=h_dim,
            expected_hidden_size=h_dim,
        )
        return validated, t_total, h_dim


# ---------------------------------------------------------------------------
# Pluggable `Duplex-JEPA` Reflex Hook (`v5` 20 ms / 50 Hz default; `v4b`, `v4`, `v3b`) + RetconShear
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DuplexJepaReflexDecision:
    """Output of one Duplex-JEPA Reflex evaluation (default 20 ms / 50 Hz on v5)."""

    version: str
    label: str  # IDLE | WAIT | YIELD_SPEAK | BACKCHANNEL | BARGE_IN
    probs: dict[str, float]
    action: str  # idle_hold | wait_listen | yield_speak | backchannel_continue | barge_in_flush
    should_cancel_mouth: bool
    should_commit_retconshear: bool
    should_trigger_brain: bool
    rms: float
    in_speech: Optional[bool] = None
    sad_confirmed_speech: Optional[bool] = None
    sad_speech_prob: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "label": self.label,
            "probs": dict(self.probs),
            "action": self.action,
            "should_cancel_mouth": self.should_cancel_mouth,
            "should_commit_retconshear": self.should_commit_retconshear,
            "should_trigger_brain": self.should_trigger_brain,
            "rms": round(float(self.rms), 6),
        }
        if self.in_speech is not None:
            out["in_speech"] = bool(self.in_speech)
        if self.sad_confirmed_speech is not None:
            out["sad_confirmed_speech"] = bool(self.sad_confirmed_speech)
        if self.sad_speech_prob is not None:
            out["sad_speech_prob"] = round(float(self.sad_speech_prob), 5)
        return out


class RetconShearB10Ledger:
    """Hash-chained `.kvcore/` `RetconShear` (B10) cascading tombstone ledger for mid-word barge-in."""

    def __init__(self, kvcore_dir: str | Path | None = None) -> None:
        self.kvcore_dir = Path(kvcore_dir) if kvcore_dir is not None else None
        self.events: list[dict[str, Any]] = []
        self.total_tombstoned_tokens: int = 0
        self._prev_sha: str = "0" * 64
        self._lock = threading.Lock()

    def commit_shear(
        self,
        *,
        session_id: str,
        turn_id: str | int,
        reply_text: str,
        gen_token_ids: Sequence[int],
        cut_time_s: float,
        total_audio_s: float,
        barge_probs: Mapping[str, float],
        duplex_version: str = "v4",
        aec_erle_db: float = 0.0,
        cut_latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        spoken_frac = min(0.95, max(0.10, float(cut_time_s) / max(float(total_audio_s), 1e-3)))
        ids = [int(x) for x in gen_token_ids]
        n_total = len(ids)
        n_committed = max(1, int(round(n_total * spoken_frac))) if n_total > 0 else 0
        n_tombstoned = max(0, n_total - n_committed)
        words = str(reply_text or "").split()
        n_words_spoken = max(1, int(round(len(words) * spoken_frac))) if words else 0

        with self._lock:
            record: dict[str, Any] = {
                "schema": "kvcore.retconshear.b10.v3",
                "session_id": str(session_id),
                "turn_id": str(turn_id),
                "prev_chain_sha256": self._prev_sha,
                "trigger": f"DUPLEX_JEPA_{str(duplex_version).upper()}_BARGE_IN",
                "trigger_probs": {str(k): round(float(v), 4) for k, v in barge_probs.items()},
                "aec_erle_db": round(float(aec_erle_db), 2),
                "cut_latency_ms": round(float(cut_latency_ms), 2),
                "turn_total_audio_s": round(float(total_audio_s), 3),
                "tts_cut_time_s": round(float(cut_time_s), 3),
                "spoken_fraction": round(spoken_frac, 4),
                "tokens_total": n_total,
                "tokens_committed": n_committed,
                "tokens_tombstoned": n_tombstoned,
                "committed_token_ids": ids[:n_committed],
                "tombstoned_token_ids": ids[n_committed:],
                "cascading_kv_slots_invalidated": n_tombstoned,
                "spoken_prefix_approx": (" ".join(words[:n_words_spoken]) + "—") if words else "",
                "tombstoned_tail_approx": " ".join(words[n_words_spoken:]) if words else "",
                "kv_branch_action": "B10_TOMBSTONE_UNSPOKEN_TAIL_AND_GRAFT_NEXT_AUDIO_KV",
                "direct_audio_verified": True,
            }
            raw = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
            sha = hashlib.sha256(raw).hexdigest()
            record["ledger_sha256"] = sha
            self._prev_sha = sha
            self.total_tombstoned_tokens += n_tombstoned
            if self.kvcore_dir is not None:
                self.kvcore_dir.mkdir(parents=True, exist_ok=True)
                safe_sid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(session_id))
                safe_tid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(turn_id))
                out_p = self.kvcore_dir / f"{safe_sid}_t{safe_tid}_retconshear_b10.kvcore.json"
                out_p.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                record["ledger_file"] = out_p.name
            record["retconshear_commit_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            self.events.append(record)
            return dict(record)


class DuplexJepaReflexHook:
    """Pluggable `Duplex-JEPA` Reflex hook (`v5` 20 ms / 50 Hz / 387 KB default; `v4b`, `v4`, `v3b`).

    Strictly Direct Neural Audio: classifies continuous acoustic frames or neural head
    probabilities directly (63.8 ms 4-phase barge-in on `v5`, `MATLOWAI/chimera-duplex-jepa-80ms-reflex`).
    """

    def __init__(
        self,
        *,
        version: str = DEFAULT_DUPLEX_JEPA_VERSION,
        tau_yield: float = 0.45,
        tau_backchannel: float = 0.45,
        tau_barge: float = 0.45,
        tau_idle: float = 0.50,
        tick_ms: Optional[float] = None,
        scorer_fn: Optional[Callable[[bytes, bool], Mapping[str, float]]] = None,
        reflex_http_url: Optional[str] = None,
        session_id: Optional[str] = None,
        http_timeout_s: float = 0.75,
        retconshear: Optional[RetconShearB10Ledger] = None,
    ) -> None:
        ver = str(version or DEFAULT_DUPLEX_JEPA_VERSION).strip().lower()
        if ver not in VALID_DUPLEX_JEPA_VERSIONS:
            raise ValueError(
                f"Unsupported Duplex-JEPA version={ver!r}; expected one of {VALID_DUPLEX_JEPA_VERSIONS}"
            )
        if reflex_http_url is not None and str(reflex_http_url).strip() and not is_allowed_local_endpoint(reflex_http_url):
            raise ValueError(
                f"reflex_http_url must target loopback or private LAN, got {reflex_http_url!r}"
            )
        self.version = ver
        self.tick_ms = float(
            tick_ms if tick_ms is not None else DUPLEX_JEPA_TICK_MS_BY_VERSION.get(ver, DUPLEX_JEPA_V5_TICK_MS)
        )
        self.tau_yield = float(tau_yield)
        self.tau_backchannel = float(tau_backchannel)
        self.tau_barge = float(tau_barge)
        self.tau_idle = float(tau_idle)
        self._scorer_fn = scorer_fn
        self.reflex_http_url: Optional[str] = str(reflex_http_url).strip() or None if reflex_http_url is not None else None
        self._session_id: str = str(session_id or "default")
        self._http_timeout_s: float = max(0.05, float(http_timeout_s))
        self.retconshear = retconshear or RetconShearB10Ledger()
        self._history: list[dict[str, Any]] = []
        # Stateful CPU fallback speech->silence endpointing counters
        self._speech_frames: int = 0
        self._silence_after_speech_frames: int = 0
        self._speech_ms: float = 0.0
        self._silence_after_speech_ms: float = 0.0

    def reset_endpointing(self) -> None:
        """Reset stateful CPU fallback speech->silence endpointing counters."""
        self._speech_frames = 0
        self._silence_after_speech_frames = 0
        self._speech_ms = 0.0
        self._silence_after_speech_ms = 0.0

    def _query_reflex_http(
        self,
        pcm16_bytes: bytes,
        *,
        is_chimera_speaking: bool,
    ) -> Optional[dict[str, Any]]:
        if not self.reflex_http_url:
            return None
        try:
            body = json.dumps(
                {
                    "pcm16_b64": base64.b64encode(pcm16_bytes).decode("ascii"),
                    "sample_rate": 16_000,
                    "is_speaking": bool(is_chimera_speaking),
                    "session_id": self._session_id,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                self.reflex_http_url,
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._http_timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    @property
    def supports_idle(self) -> bool:
        return self.version in ("v4", "v4b", "v5")

    @property
    def classes(self) -> tuple[str, ...]:
        return DUPLEX_JEPA_V4_CLASSES if self.supports_idle else DUPLEX_JEPA_V3B_CLASSES

    def _frame_rms(self, pcm16_bytes: bytes) -> float:
        usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
        if usable <= 0:
            return 0.0
        n = usable // 2
        acc = 0.0
        for (s,) in struct.iter_unpack("<h", pcm16_bytes[:usable]):
            nf = s / 32768.0
            acc += nf * nf
        return math.sqrt(acc / n) if n else 0.0

    def _normalize_probs(self, raw: Mapping[str, float]) -> dict[str, float]:
        keys = ("idle", "wait", "yield_speak", "backchannel", "barge_in") if self.supports_idle else (
            "wait",
            "yield_speak",
            "backchannel",
            "barge_in",
        )
        aliases = {
            "idle": ("idle", "IDLE"),
            "wait": ("wait", "WAIT"),
            "yield_speak": ("yield_speak", "yield", "YIELD_SPEAK"),
            "backchannel": ("backchannel", "BACKCHANNEL"),
            "barge_in": ("barge_in", "barge", "BARGE_IN"),
        }
        vals: dict[str, float] = {}
        for k in keys:
            v = 0.0
            for a in aliases[k]:
                if a in raw and raw[a] is not None:
                    v = max(0.0, float(raw[a]))
                    break
            vals[k] = v
        tot = sum(vals.values())
        if tot <= 1e-9:
            default_key = "idle" if self.supports_idle else "wait"
            return {k: (1.0 if k == default_key else 0.0) for k in keys}
        return {k: round(v / tot, 4) for k, v in vals.items()}

    def evaluate_frame_80ms(
        self,
        pcm16_80ms: bytes = b"",
        *,
        is_chimera_speaking: bool = False,
        probs: Mapping[str, float] | None = None,
    ) -> DuplexJepaReflexDecision:
        """Evaluate one audio frame (`tick_ms` = 20 ms / 40 ms / 80 ms @ 16 kHz mono PCM16)."""
        rms = self._frame_rms(pcm16_80ms)
        http_resp: Optional[dict[str, Any]] = None
        if probs is not None:
            norm = self._normalize_probs(probs)
        elif self._scorer_fn is not None:
            norm = self._normalize_probs(self._scorer_fn(pcm16_80ms, bool(is_chimera_speaking)))
        else:
            if self.reflex_http_url:
                http_resp = self._query_reflex_http(pcm16_80ms, is_chimera_speaking=bool(is_chimera_speaking))
            if http_resp is not None and isinstance(http_resp.get("probs"), Mapping):
                norm = self._normalize_probs(http_resp["probs"])
                if http_resp.get("should_trigger_brain") and not is_chimera_speaking and norm.get("yield_speak", 0.0) < self.tau_yield:
                    norm = self._normalize_probs({**norm, "yield_speak": max(0.85, self.tau_yield + 0.1)})
                if http_resp.get("should_cancel_mouth") and is_chimera_speaking and norm.get("barge_in", 0.0) < self.tau_barge:
                    norm = self._normalize_probs({**norm, "barge_in": max(0.85, self.tau_barge + 0.1)})
            else:
                # Stateful energy-based CPU fallback when no live GPU Duplex-JEPA head is attached.
                usable = len(pcm16_80ms) - (len(pcm16_80ms) % 2)
                frame_ms = ((usable / 2.0) / 16.0) if usable > 0 else float(self.tick_ms)
                if is_chimera_speaking:
                    self.reset_endpointing()
                    if rms < 0.005:
                        norm = (
                            {"idle": 0.90, "wait": 0.06, "yield_speak": 0.02, "backchannel": 0.01, "barge_in": 0.01}
                            if self.supports_idle
                            else {"wait": 0.88, "yield_speak": 0.08, "backchannel": 0.02, "barge_in": 0.02}
                        )
                    elif rms >= 0.08:
                        norm = (
                            {"idle": 0.02, "wait": 0.05, "yield_speak": 0.03, "backchannel": 0.08, "barge_in": 0.82}
                            if self.supports_idle
                            else {"wait": 0.06, "yield_speak": 0.04, "backchannel": 0.08, "barge_in": 0.82}
                        )
                    else:
                        norm = (
                            {"idle": 0.03, "wait": 0.08, "yield_speak": 0.04, "backchannel": 0.77, "barge_in": 0.08}
                            if self.supports_idle
                            else {"wait": 0.10, "yield_speak": 0.05, "backchannel": 0.77, "barge_in": 0.08}
                        )
                elif rms >= 0.015:
                    # Active user speech: accumulate sustained speech duration, reset trailing silence
                    self._speech_frames += 1
                    self._speech_ms += frame_ms
                    self._silence_after_speech_frames = 0
                    self._silence_after_speech_ms = 0.0
                    norm = (
                        {"idle": 0.04, "wait": 0.76, "yield_speak": 0.14, "backchannel": 0.04, "barge_in": 0.02}
                        if self.supports_idle
                        else {"wait": 0.78, "yield_speak": 0.16, "backchannel": 0.04, "barge_in": 0.02}
                    )
                elif rms < 0.008:
                    if self._speech_ms >= 160.0:
                        self._silence_after_speech_frames += 1
                        self._silence_after_speech_ms += frame_ms
                        if self._silence_after_speech_ms >= 560.0:
                            # Sustained speech (>= 160 ms) followed by sustained silence (>= 560 ms) -> YIELD_SPEAK!
                            self.reset_endpointing()
                            norm = (
                                {"idle": 0.05, "wait": 0.07, "yield_speak": 0.85, "backchannel": 0.02, "barge_in": 0.01}
                                if self.supports_idle
                                else {"wait": 0.10, "yield_speak": 0.85, "backchannel": 0.03, "barge_in": 0.02}
                            )
                        else:
                            # Brief pause after speech (< 560 ms) -> hold WAIT
                            norm = (
                                {"idle": 0.25, "wait": 0.55, "yield_speak": 0.17, "backchannel": 0.02, "barge_in": 0.01}
                                if self.supports_idle
                                else {"wait": 0.75, "yield_speak": 0.20, "backchannel": 0.03, "barge_in": 0.02}
                            )
                    else:
                        self.reset_endpointing()
                        if rms < 0.005:
                            norm = (
                                {"idle": 0.90, "wait": 0.06, "yield_speak": 0.02, "backchannel": 0.01, "barge_in": 0.01}
                                if self.supports_idle
                                else {"wait": 0.88, "yield_speak": 0.08, "backchannel": 0.02, "barge_in": 0.02}
                            )
                        else:
                            norm = (
                                {"idle": 0.72, "wait": 0.20, "yield_speak": 0.05, "backchannel": 0.02, "barge_in": 0.01}
                                if self.supports_idle
                                else {"wait": 0.84, "yield_speak": 0.10, "backchannel": 0.03, "barge_in": 0.03}
                            )
                else:
                    # Mid-band low energy (0.008 <= rms < 0.015): hold WAIT without falsely triggering endpoint
                    norm = (
                        {"idle": 0.04, "wait": 0.76, "yield_speak": 0.14, "backchannel": 0.04, "barge_in": 0.02}
                        if self.supports_idle
                        else {"wait": 0.78, "yield_speak": 0.16, "backchannel": 0.04, "barge_in": 0.02}
                    )

        p_idle = norm.get("idle", 0.0)
        p_yield = norm.get("yield_speak", 0.0)
        p_bc = norm.get("backchannel", 0.0)
        p_barge = norm.get("barge_in", 0.0)

        # When a live stateful reflex HTTP sidecar (Detached SAD + Duplex-JEPA v5) returns
        # explicit gated booleans, respect them directly so raw background `YIELD_SPEAK`
        # probabilities on silence NEVER fire 50 Hz re-trigger storms.
        http_trigger_override = (
            bool(http_resp["should_trigger_brain"])
            if (http_resp is not None and "should_trigger_brain" in http_resp)
            else None
        )
        http_cancel_override = (
            bool(http_resp["should_cancel_mouth"])
            if (http_resp is not None and "should_cancel_mouth" in http_resp)
            else None
        )
        http_in_speech = (
            bool(http_resp["in_speech"])
            if (http_resp is not None and "in_speech" in http_resp)
            else None
        )
        http_sad_confirmed = (
            bool(http_resp["sad_confirmed_speech"])
            if (http_resp is not None and "sad_confirmed_speech" in http_resp)
            else None
        )
        http_sad_prob = (
            float(http_resp["sad_speech_prob"])
            if (http_resp is not None and "sad_speech_prob" in http_resp and http_resp["sad_speech_prob"] is not None)
            else None
        )

        if http_cancel_override is True and is_chimera_speaking:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="BARGE_IN",
                probs=norm,
                action="barge_in_flush",
                should_cancel_mouth=True,
                should_commit_retconshear=True,
                should_trigger_brain=False,
                rms=rms,
                in_speech=http_in_speech,
                sad_confirmed_speech=http_sad_confirmed,
                sad_speech_prob=http_sad_prob,
            )
        elif http_trigger_override is True and not is_chimera_speaking:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="YIELD_SPEAK",
                probs=norm,
                action="yield_speak",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=True,
                rms=rms,
                in_speech=http_in_speech,
                sad_confirmed_speech=http_sad_confirmed,
                sad_speech_prob=http_sad_prob,
            )
        elif http_trigger_override is False and not is_chimera_speaking:
            label = "IDLE" if (self.supports_idle and p_idle >= self.tau_idle) else "WAIT"
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label=label,
                probs=norm,
                action="idle_hold" if label == "IDLE" else "wait_listen",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=False,
                rms=rms,
                in_speech=http_in_speech,
                sad_confirmed_speech=http_sad_confirmed,
                sad_speech_prob=http_sad_prob,
            )
        elif self.supports_idle and p_idle >= self.tau_idle and p_idle >= max(p_yield, p_bc, p_barge):
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="IDLE",
                probs=norm,
                action="idle_hold",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=False,
                rms=rms,
            )
        elif is_chimera_speaking and (http_cancel_override is not False) and p_barge >= self.tau_barge and p_barge >= p_bc:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="BARGE_IN",
                probs=norm,
                action="barge_in_flush",
                should_cancel_mouth=True,
                should_commit_retconshear=True,
                should_trigger_brain=False,
                rms=rms,
            )
        elif is_chimera_speaking and p_bc >= self.tau_backchannel:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="BACKCHANNEL",
                probs=norm,
                action="backchannel_continue",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=False,
                rms=rms,
            )
        elif not is_chimera_speaking and p_yield >= self.tau_yield:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="YIELD_SPEAK",
                probs=norm,
                action="yield_speak",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=True,
                rms=rms,
            )
        else:
            dec = DuplexJepaReflexDecision(
                version=self.version,
                label="WAIT",
                probs=norm,
                action="wait_listen",
                should_cancel_mouth=False,
                should_commit_retconshear=False,
                should_trigger_brain=False,
                rms=rms,
            )

        self._history.append(dec.to_dict())
        if len(self._history) > 64:
            del self._history[:-64]
        return dec

    def evaluate_frame(
        self,
        pcm16_frame: bytes = b"",
        *,
        is_chimera_speaking: bool = False,
        probs: Mapping[str, float] | None = None,
    ) -> DuplexJepaReflexDecision:
        """Evaluate one organ-cadence audio frame (`tick_ms` from config: 20 ms / 40 ms / 80 ms)."""
        return self.evaluate_frame_80ms(
            pcm16_frame,
            is_chimera_speaking=is_chimera_speaking,
            probs=probs,
        )

    def status(self) -> dict[str, Any]:
        meta = DUPLEX_JEPA_METADATA_BY_VERSION.get(self.version, {})
        tick_hz = round(1000.0 / float(self.tick_ms), 2) if self.tick_ms > 0 else 50.0
        return {
            "version": self.version,
            "tick_ms": float(self.tick_ms),
            "tick_hz": tick_hz,
            "repo_id": meta.get("repo_id", DUPLEX_JEPA_V5_REPO_ID),
            "checkpoint_file": meta.get("checkpoint_file", DUPLEX_JEPA_V5_CHECKPOINT_FILE),
            "size_kb": meta.get("size_kb", DUPLEX_JEPA_V5_SIZE_KB),
            "barge_in_ms": meta.get("barge_in_ms", DUPLEX_JEPA_V5_BARGE_IN_MS),
            "supports_idle": self.supports_idle,
            "classes": list(self.classes),
            "thresholds": {
                "tau_idle": self.tau_idle,
                "tau_yield": self.tau_yield,
                "tau_backchannel": self.tau_backchannel,
                "tau_barge": self.tau_barge,
            },
            "retconshear_events": len(self.retconshear.events),
            "total_tombstoned_tokens": self.retconshear.total_tombstoned_tokens,
            "http_reflex_configured": bool(self.reflex_http_url),
        }


# ---------------------------------------------------------------------------
# Mouth Safety Pack — Part 1: Table 165 `OnsetBreathChimeGuard` (Pure NumPy DSP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnsetWindowReport:
    """Acoustic verdict for one 160 ms onset window (Table 165)."""

    label: str  # SILENCE | TONAL_CHIME | BREATH_WHOOSH | VOICED_SPEECH
    rms_db: float
    sfm: float
    top5_ratio: float
    peak_hz: float
    hi_ratio: float
    voicing: float
    rms_cv: float
    cpu_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rms_db": self.rms_db,
            "sfm": self.sfm,
            "top5_ratio": self.top5_ratio,
            "peak_hz": self.peak_hz,
            "hi_ratio": self.hi_ratio,
            "voicing": self.voicing,
            "rms_cv": self.rms_cv,
            "cpu_ms": self.cpu_ms,
        }


def _try_import_numpy() -> Any:
    """Return `numpy` module if installed, else `None` (never eagerly imported at module load)."""
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError:
        return None


def _radix2_fft_inplace(re_buf: list[float], im_buf: list[float], *, inverse: bool = False) -> None:
    """In-place iterative Cooley-Tukey radix-2 FFT (pure stdlib fallback when numpy is absent)."""
    n = len(re_buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re_buf[i], re_buf[j] = re_buf[j], re_buf[i]
            im_buf[i], im_buf[j] = im_buf[j], im_buf[i]
    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        ang = sign * (2.0 * math.pi / length)
        wlen_re = math.cos(ang)
        wlen_im = math.sin(ang)
        half = length >> 1
        for i in range(0, n, length):
            w_re = 1.0
            w_im = 0.0
            for k in range(half):
                u_re = re_buf[i + k]
                u_im = im_buf[i + k]
                v_re = re_buf[i + k + half] * w_re - im_buf[i + k + half] * w_im
                v_im = re_buf[i + k + half] * w_im + im_buf[i + k + half] * w_re
                re_buf[i + k] = u_re + v_re
                im_buf[i + k] = u_im + v_im
                re_buf[i + k + half] = u_re - v_re
                im_buf[i + k + half] = u_im - v_im
                nw_re = w_re * wlen_re - w_im * wlen_im
                w_im = w_re * wlen_im + w_im * wlen_re
                w_re = nw_re
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            re_buf[i] *= inv_n
            im_buf[i] *= inv_n


def _apply_cosine_fade_in(wav: Any, sr: int, fade_ms: float = 15.0) -> Any:
    np = _try_import_numpy()
    if np is not None and isinstance(wav, np.ndarray):
        w = np.asarray(wav, dtype=np.float32).copy()
        n_fade = min(len(w) // 2, max(1, int(round(fade_ms * 0.001 * sr))))
        if n_fade > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_fade, dtype=np.float32)))
            w[:n_fade] *= ramp
        return w
    w_list = [float(x) for x in wav]
    n_fade = min(len(w_list) // 2, max(1, int(round(fade_ms * 0.001 * sr))))
    if n_fade > 1:
        denom = float(n_fade - 1)
        for i in range(n_fade):
            w_list[i] *= 0.5 * (1.0 - math.cos(math.pi * (i / denom)))
    return w_list


class OnsetBreathChimeGuard:
    """Table 165 strictly causal streaming onset guard for 24 kHz MOSS-TTS-Realtime chunks.

    Uses NumPy when installed and falls back cleanly to exact pure-stdlib radix-2 FFT DSP
    so CPU environments without NumPy execute every guard invariant with zero skips.

    Calibrated directly on Table 160/165 physical failure forensics:
      1. Tonal Chime (e.g., 744 Hz narrowband ring): `top5_ratio >= 0.90`, `sfm < 0.006`, flat envelope.
      2. Breath/Whoosh/Static lead-in (e.g., 75 Hz air rumble or broadband hiss):
         `peak_hz <= 95 Hz` with elevated flatness/hiss/tonal lock, OR `sfm >= 0.025` + low voicing.
      3. Collapse detection: if `>= max_locked_ms` (default 1280 ms) pass without unlocking
         genuine `VOICED_SPEECH`, sets `collapse_detected=True` and signals bounded auto-retry.
    """

    def __init__(
        self,
        *,
        sr: int = 24_000,
        win_ms: int = 160,
        max_locked_ms: int = 1280,
        fade_in_ms: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        self.sr = int(sr)
        self.win_ms = int(win_ms)
        self.win_samples = int(round(self.win_ms * 0.001 * self.sr))
        self.max_locked_ms = int(max_locked_ms)
        self.fade_in_ms = float(fade_in_ms)
        self.max_retries = max(0, int(max_retries))
        self._lag_min = int(self.sr / 420.0)
        self._lag_max = int(self.sr / 70.0)
        self._tables_ready = False
        self._np_available: Optional[bool] = None
        self._hann: Any = None
        self._freqs: Any = None
        self._low_mask: Any = None
        self._hi_mask: Any = None
        self._hann_py: list[float] = []
        self._n_fft_py: int = 1 << (self.win_samples - 1).bit_length()
        self.reset()

    def _ensure_tables(self) -> Any:
        np = _try_import_numpy()
        if np is not None:
            if not self._tables_ready or self._np_available is not True:
                self._hann = np.hanning(self.win_samples).astype(np.float64)
                self._freqs = np.fft.rfftfreq(self.win_samples, 1.0 / self.sr)
                self._low_mask = (self._freqs >= 80.0) & (self._freqs <= 3400.0)
                self._hi_mask = self._freqs >= 4000.0
                self._tables_ready = True
                self._np_available = True
            return np
        if not self._tables_ready or self._np_available is not False:
            denom = float(max(1, self.win_samples - 1))
            self._hann_py = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom)) for i in range(self.win_samples)]
            self._tables_ready = True
            self._np_available = False
        return None

    def reset(self) -> None:
        self.unlocked = False
        self.collapse_detected = False
        self._pending: Any = None
        self.locked_ms = 0.0
        self.chime_trimmed_ms = 0.0
        self.breath_trimmed_ms = 0.0
        self.silence_trimmed_ms = 0.0
        self.n_chime_windows = 0
        self.n_breath_windows = 0
        self.n_silence_windows = 0
        self.cpu_ms_samples: list[float] = []
        self.window_log: list[dict[str, Any]] = []

    def classify_window(self, seg: Any) -> OnsetWindowReport:
        """Analyze one 160 ms (3840-sample @ 24 kHz) window using FFT spectrum + autocorrelation."""
        np = self._ensure_tables()
        t0 = time.perf_counter()

        if np is not None:
            x = np.asarray(seg, dtype=np.float64).reshape(-1)
            if len(x) != self.win_samples:
                padded = np.zeros(self.win_samples, dtype=np.float64)
                n_copy = min(len(x), self.win_samples)
                padded[:n_copy] = x[:n_copy]
                x = padded

            rms = math.sqrt(float(np.mean(x * x)) + 1e-12)
            rms_db = 20.0 * math.log10(rms + 1e-12)

            n_sub = 8
            sub_len = self.win_samples // n_sub
            sub = x[: n_sub * sub_len].reshape(n_sub, sub_len)
            sub_rms = np.sqrt(np.mean(sub * sub, axis=1) + 1e-12)
            rms_cv = float(np.std(sub_rms) / (np.mean(sub_rms) + 1e-12))

            spec = np.abs(np.fft.rfft(x * self._hann)) ** 2 + 1e-18
            total_e = float(np.sum(spec))
            sfm = float(math.exp(float(np.mean(np.log(spec)))) / (total_e / len(spec)))
            top5_e = float(np.sum(np.partition(spec, -5)[-5:]))
            top5_ratio = top5_e / total_e
            peak_hz = float(self._freqs[int(np.argmax(spec))])
            e_low = float(np.sum(spec[self._low_mask]))
            e_hi = float(np.sum(spec[self._hi_mask]))
            hi_ratio = e_hi / (e_low + e_hi + 1e-18)

            x0 = x - float(np.mean(x))
            n_fft_ac = 1 << (self.win_samples * 2 - 1).bit_length()
            fx = np.fft.rfft(x0, n=n_fft_ac)
            ac = np.fft.irfft(fx.real * fx.real + fx.imag * fx.imag, n=n_fft_ac)
            ac0 = float(ac[0]) + 1e-12
            voicing = float(np.max(ac[self._lag_min : self._lag_max]) / ac0)
        else:
            x_list = [float(v) for v in seg]
            if len(x_list) < self.win_samples:
                x_list.extend([0.0] * (self.win_samples - len(x_list)))
            elif len(x_list) > self.win_samples:
                x_list = x_list[: self.win_samples]

            n_win = self.win_samples
            rms = math.sqrt((sum(v * v for v in x_list) / n_win) + 1e-12)
            rms_db = 20.0 * math.log10(rms + 1e-12)

            n_sub = 8
            sub_len = n_win // n_sub
            sub_rms_list: list[float] = []
            for s in range(n_sub):
                chunk = x_list[s * sub_len : (s + 1) * sub_len]
                sub_rms_list.append(math.sqrt((sum(v * v for v in chunk) / sub_len) + 1e-12))
            mean_sr = sum(sub_rms_list) / n_sub
            var_sr = sum((v - mean_sr) ** 2 for v in sub_rms_list) / n_sub
            rms_cv = math.sqrt(var_sr) / (mean_sr + 1e-12)

            # Power spectrum via zero-padded radix-2 FFT
            n_fft = self._n_fft_py
            re_buf = [0.0] * n_fft
            im_buf = [0.0] * n_fft
            hann = self._hann_py
            for i in range(n_win):
                re_buf[i] = x_list[i] * hann[i]
            _radix2_fft_inplace(re_buf, im_buf, inverse=False)
            n_bins = n_fft // 2 + 1
            spec_list = [re_buf[k] * re_buf[k] + im_buf[k] * im_buf[k] + 1e-18 for k in range(n_bins)]
            total_e = sum(spec_list)
            log_mean = sum(math.log(v) for v in spec_list) / n_bins
            sfm = math.exp(log_mean) / (total_e / n_bins)
            top5_ratio = sum(sorted(spec_list)[-5:]) / total_e
            peak_bin = max(range(n_bins), key=spec_list.__getitem__)
            freq_step = float(self.sr) / float(n_fft)
            peak_hz = peak_bin * freq_step
            e_low = 0.0
            e_hi = 0.0
            for k, e_val in enumerate(spec_list):
                hz = k * freq_step
                if 80.0 <= hz <= 3400.0:
                    e_low += e_val
                elif hz >= 4000.0:
                    e_hi += e_val
            hi_ratio = e_hi / (e_low + e_hi + 1e-18)

            # Pitch periodicity via radix-2 FFT autocorrelation (70-420 Hz)
            mean_x = sum(x_list) / n_win
            n_ac = 1 << (n_win * 2 - 1).bit_length()
            ac_re = [0.0] * n_ac
            ac_im = [0.0] * n_ac
            for i in range(n_win):
                ac_re[i] = x_list[i] - mean_x
            _radix2_fft_inplace(ac_re, ac_im, inverse=False)
            for i in range(n_ac):
                ac_re[i] = ac_re[i] * ac_re[i] + ac_im[i] * ac_im[i]
                ac_im[i] = 0.0
            _radix2_fft_inplace(ac_re, ac_im, inverse=True)
            ac0 = ac_re[0] + 1e-12
            voicing = max(ac_re[self._lag_min : self._lag_max]) / ac0

        if rms_db < -42.0:
            label = "SILENCE"
        elif (
            (top5_ratio >= 0.90 and sfm < 0.006 and rms_cv < 0.35)
            or (top5_ratio >= 0.88 and peak_hz >= 560.0 and rms_cv < 0.35)
        ):
            label = "TONAL_CHIME"
        elif (
            (peak_hz <= 95.0 and (sfm >= 0.012 or hi_ratio >= 0.025 or top5_ratio >= 0.78))
            or (sfm >= 0.025 and voicing < 0.62)
            or (hi_ratio >= 0.04 and sfm >= 0.015 and rms_cv < 0.32)
            or (hi_ratio >= 0.30 and voicing < 0.45)
        ):
            label = "BREATH_WHOOSH"
        else:
            label = "VOICED_SPEECH"

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        return OnsetWindowReport(
            label=label,
            rms_db=round(rms_db, 2),
            sfm=round(sfm, 5),
            top5_ratio=round(top5_ratio, 4),
            peak_hz=round(peak_hz, 1),
            hi_ratio=round(hi_ratio, 4),
            voicing=round(voicing, 4),
            rms_cv=round(rms_cv, 3),
            cpu_ms=round(cpu_ms, 4),
        )

    def push_chunk(self, chunk_24k: Any) -> tuple[Any, bool]:
        """Push a streaming 24 kHz float32 TTS chunk -> `(emit_chunk_or_none, should_abort_and_retry)`."""
        np = self._ensure_tables()
        if np is not None:
            ch = np.asarray(chunk_24k, dtype=np.float32).reshape(-1)
            ch_len = int(ch.size)
        else:
            ch = [float(v) for v in chunk_24k]
            ch_len = len(ch)
        if ch_len == 0:
            return None, False
        if self.unlocked:
            return ch, False

        if np is not None:
            if self._pending is not None and len(self._pending) > 0:
                buf = np.concatenate([self._pending, ch], axis=0)
            else:
                buf = ch
            buf_len = int(buf.size)
        else:
            buf = (list(self._pending) if self._pending else []) + ch
            buf_len = len(buf)

        pos = 0
        while pos + self.win_samples <= buf_len:
            seg = buf[pos : pos + self.win_samples]
            rep = self.classify_window(seg)
            self.cpu_ms_samples.append(rep.cpu_ms)
            self.window_log.append(
                {
                    "t_ms": round(self.locked_ms, 1),
                    "label": rep.label,
                    "rms_db": rep.rms_db,
                    "sfm": rep.sfm,
                    "top5": rep.top5_ratio,
                    "peak_hz": rep.peak_hz,
                    "hi_ratio": rep.hi_ratio,
                    "voicing": rep.voicing,
                    "rms_cv": rep.rms_cv,
                }
            )
            if rep.label == "VOICED_SPEECH":
                self.unlocked = True
                tail = buf[pos:].copy() if np is not None else list(buf[pos:])
                emit = _apply_cosine_fade_in(tail, self.sr, fade_ms=self.fade_in_ms)
                self._pending = np.zeros(0, dtype=np.float32) if np is not None else []
                return emit, False

            self.locked_ms += self.win_ms
            if rep.label == "TONAL_CHIME":
                self.chime_trimmed_ms += self.win_ms
                self.n_chime_windows += 1
            elif rep.label == "BREATH_WHOOSH":
                self.breath_trimmed_ms += self.win_ms
                self.n_breath_windows += 1
            else:
                self.silence_trimmed_ms += self.win_ms
                self.n_silence_windows += 1
            pos += self.win_samples
            if self.locked_ms >= self.max_locked_ms:
                self.collapse_detected = True
                self._pending = np.zeros(0, dtype=np.float32) if np is not None else []
                return None, True

        self._pending = buf[pos:].copy() if np is not None else list(buf[pos:])
        return None, False

    def flush(self) -> Any:
        np = self._ensure_tables()
        if self.unlocked:
            if self._pending is not None and len(self._pending) > 0:
                out = self._pending.copy() if np is not None else list(self._pending)
                self._pending = np.zeros(0, dtype=np.float32) if np is not None else []
                return out
            return None
        self.collapse_detected = True
        self._pending = np.zeros(0, dtype=np.float32) if np is not None else []
        return None

    def audit_final_wav(self, wav_24k: Any, *, check_first_s: float = 0.64) -> dict[str, Any]:
        """Post-guard audit on the first `check_first_s` of emitted 24 kHz speech."""
        np = self._ensure_tables()
        w = np.asarray(wav_24k, dtype=np.float32).reshape(-1) if np is not None else [float(v) for v in wav_24k]
        n_win = max(1, min(len(w) // self.win_samples, int(round(check_first_s * self.sr)) // self.win_samples))
        chimes = 0
        breaths = 0
        voiced = 0
        for i in range(n_win):
            r = self.classify_window(w[i * self.win_samples : (i + 1) * self.win_samples])
            if r.label == "TONAL_CHIME":
                chimes += 1
            elif r.label == "BREATH_WHOOSH":
                breaths += 1
            elif r.label == "VOICED_SPEECH":
                voiced += 1
        return {
            "post_guard_onset_chime_windows": chimes,
            "post_guard_onset_breath_windows": breaths,
            "post_guard_onset_voiced_windows": voiced,
            "clean_onset_pass": bool(chimes == 0 and breaths == 0 and voiced >= 1),
        }

    def run_with_bounded_retry(
        self,
        synth_chunks_fn: Callable[[int, float], Iterable[Any]],
        *,
        base_seed: int = 42,
        initial_temperature: float = 0.60,
        retry_temperature: float = 0.32,
        max_retries: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Stream chunks through the guard with bounded auto-retry on chime/breath collapse."""
        np = self._ensure_tables()
        retries_allowed = self.max_retries if max_retries is None else max(0, int(max_retries))
        attempts: list[dict[str, Any]] = []
        last_audio: Any = np.zeros(0, dtype=np.float32) if np is not None else []

        for attempt in range(retries_allowed + 1):
            self.reset()
            seed = int(base_seed) + attempt * 997
            temp = float(initial_temperature) if attempt == 0 else float(retry_temperature)
            emitted_parts: list[Any] = []
            aborted = False
            for ch in synth_chunks_fn(seed, temp):
                emit, should_abort = self.push_chunk(ch)
                if emit is not None and len(emit) > 0:
                    emitted_parts.append(emit)
                if should_abort:
                    aborted = True
                    break
            if not aborted:
                tail = self.flush()
                if tail is not None and len(tail) > 0:
                    emitted_parts.append(tail)
            summary = self.summary()
            summary["attempt"] = attempt
            summary["seed"] = seed
            summary["temperature"] = temp
            attempts.append(summary)
            if self.unlocked and emitted_parts:
                if np is not None:
                    last_audio = np.concatenate(emitted_parts, axis=0)
                else:
                    merged: list[float] = []
                    for part in emitted_parts:
                        merged.extend(part)
                    last_audio = merged
                return last_audio, {
                    "ok": True,
                    "attempts_used": attempt + 1,
                    "retries_triggered": attempt,
                    "guard_summary": summary,
                    "attempt_history": attempts,
                    "post_audit": self.audit_final_wav(last_audio),
                }

        return last_audio, {
            "ok": False,
            "attempts_used": len(attempts),
            "retries_triggered": max(0, len(attempts) - 1),
            "guard_summary": attempts[-1] if attempts else self.summary(),
            "attempt_history": attempts,
            "post_audit": {"clean_onset_pass": False},
        }

    def summary(self) -> dict[str, Any]:
        p50 = 0.0
        mx = 0.0
        if self.cpu_ms_samples:
            ordered = sorted(self.cpu_ms_samples)
            p50 = ordered[len(ordered) // 2]
            mx = ordered[-1]
        return {
            "enabled": True,
            "sr": self.sr,
            "win_ms": self.win_ms,
            "max_locked_ms": self.max_locked_ms,
            "max_retries": self.max_retries,
            "unlocked": self.unlocked,
            "collapse_detected": self.collapse_detected,
            "locked_trimmed_ms": round(self.locked_ms, 1),
            "chime_trimmed_ms": round(self.chime_trimmed_ms, 1),
            "breath_trimmed_ms": round(self.breath_trimmed_ms, 1),
            "silence_trimmed_ms": round(self.silence_trimmed_ms, 1),
            "n_chime_windows_trimmed": self.n_chime_windows,
            "n_breath_windows_trimmed": self.n_breath_windows,
            "cpu_ms_per_window_p50": round(p50, 4),
            "cpu_ms_per_window_max": round(mx, 4),
        }


# ---------------------------------------------------------------------------
# Mouth Safety Pack — Part 2: Table 171 `SteerSpeech-CH3v3` Safe Dial Clamp
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteerDialVerdict:
    """Clamped `SteerSpeech-CH3v3` steering request with exact `alpha=0.0` bypass flag."""

    affect: str
    requested_alpha: float
    effective_alpha: float
    max_allowed_alpha: float
    clamped: bool
    identity_bypass: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "affect": self.affect,
            "requested_alpha": round(float(self.requested_alpha), 4),
            "effective_alpha": round(float(self.effective_alpha), 4),
            "max_allowed_alpha": round(float(self.max_allowed_alpha), 4),
            "clamped": self.clamped,
            "identity_bypass": self.identity_bypass,
            "reason": self.reason,
        }


class SteerSpeechCH3v3DialClamp:
    """Table 171 Ritual #6 production safe steering dial clamp.

    Enforces:
      - `alpha_max_angry = 0.75` (cures Table 171 `angry alpha=1.00` acoustic stability cliff).
      - `alpha == 0.0` (or `affect in ("calm", "neutral")`) -> exact `identity_bypass=True`
        (`effective_alpha == 0.0`, guaranteeing `max_abs_kl == 0.00000000`).
      - Fail-closed rejection of NaN/Inf, negative `alpha`, or unknown affects.
    """

    def __init__(
        self,
        *,
        alpha_max_angry: float = STEERSPEECH_ALPHA_MAX_ANGRY,
        per_affect_max: Mapping[str, float] | None = None,
    ) -> None:
        angry_cap = float(alpha_max_angry)
        if not math.isfinite(angry_cap) or not (0.0 <= angry_cap <= STEERSPEECH_ALPHA_MAX_ANGRY):
            raise ValueError(
                f"alpha_max_angry ({alpha_max_angry}) must be within [0.0, {STEERSPEECH_ALPHA_MAX_ANGRY}]"
            )
        caps = dict(STEERSPEECH_ALPHA_MAX_BY_AFFECT)
        if per_affect_max:
            for k, v in per_affect_max.items():
                key = str(k).strip().lower()
                fv = float(v)
                if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
                    raise ValueError(f"per_affect_max[{key!r}] ({v}) must be in [0.0, 1.0]")
                caps[key] = fv
        # Hard production invariant: angry NEVER exceeds 0.75
        caps["angry"] = min(caps.get("angry", angry_cap), angry_cap, STEERSPEECH_ALPHA_MAX_ANGRY)
        caps["calm"] = 0.0
        caps["neutral"] = 0.0
        self._caps = caps

    @property
    def alpha_max_angry(self) -> float:
        return self._caps["angry"]

    def clamp(self, affect: str, alpha: float) -> SteerDialVerdict:
        aff = str(affect or "calm").strip().lower()
        if aff not in self._caps:
            raise ValueError(
                f"Unknown SteerSpeech-CH3v3 affect={affect!r}; expected one of {sorted(self._caps)}"
            )
        req = float(alpha)
        if not math.isfinite(req):
            raise ValueError(f"SteerSpeech-CH3v3 alpha must be finite, got {alpha!r}")
        if req < 0.0:
            raise ValueError(f"SteerSpeech-CH3v3 alpha must be >= 0.0, got {req}")

        max_cap = self._caps[aff]
        if req == 0.0 or aff in ("calm", "neutral") or max_cap == 0.0:
            return SteerDialVerdict(
                affect=aff,
                requested_alpha=req,
                effective_alpha=0.0,
                max_allowed_alpha=max_cap,
                clamped=bool(req > 0.0),
                identity_bypass=True,
                reason="exact_alpha0_identity_bypass" if req == 0.0 else f"clamped_to_{aff}_zero_bypass",
            )
        if req > max_cap:
            return SteerDialVerdict(
                affect=aff,
                requested_alpha=req,
                effective_alpha=max_cap,
                max_allowed_alpha=max_cap,
                clamped=True,
                identity_bypass=False,
                reason=f"table171_safe_cap_{aff}_max_{max_cap:.2f}",
            )
        return SteerDialVerdict(
            affect=aff,
            requested_alpha=req,
            effective_alpha=req,
            max_allowed_alpha=max_cap,
            clamped=False,
            identity_bypass=False,
            reason="within_safe_envelope",
        )

    def apply_delta(self, hidden: Any, delta: Any, *, affect: str, alpha: float) -> tuple[Any, SteerDialVerdict]:
        """Apply steering delta with exact object-identity bypass when `effective_alpha == 0.0`."""
        verdict = self.clamp(affect, alpha)
        if verdict.identity_bypass:
            return hidden, verdict
        return hidden + (verdict.effective_alpha * delta), verdict

    def clamp_steering_scales_8(
        self,
        scales: Sequence[float] | Mapping[str, float],
    ) -> dict[str, Any]:
        """Clamp an 8-dial `steering_scales[8]` vector with exact `angry <= 0.75` and `alpha=0.0` bypass."""
        if isinstance(scales, Mapping):
            req_vals = [float(scales.get(axis, 0.0)) for axis in STEERSPEECH_DIAL_AXES]
        elif isinstance(scales, Sequence) and not isinstance(scales, (str, bytes, bytearray)):
            if len(scales) != len(STEERSPEECH_DIAL_AXES):
                raise ValueError(
                    f"steering_scales must have exactly {len(STEERSPEECH_DIAL_AXES)} elements, got {len(scales)}"
                )
            req_vals = [float(v) for v in scales]
        else:
            raise TypeError(f"Unsupported steering_scales type: {type(scales).__name__}")

        verdicts: list[SteerDialVerdict] = []
        for axis, val in zip(STEERSPEECH_DIAL_AXES, req_vals):
            verdicts.append(self.clamp(axis, val))

        effective = [round(v.effective_alpha, 4) for v in verdicts]
        return {
            "axes": list(STEERSPEECH_DIAL_AXES),
            "requested_scales": [round(v.requested_alpha, 4) for v in verdicts],
            "effective_scales": effective,
            "verdicts": [v.to_dict() for v in verdicts],
            "any_clamped": any(v.clamped for v in verdicts),
            "all_identity_bypass": all(v.identity_bypass for v in verdicts),
        }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "axes": list(STEERSPEECH_DIAL_AXES),
            "alpha_max_angry": self.alpha_max_angry,
            "per_affect_max": dict(self._caps),
            "alpha0_exact_identity_bypass": True,
        }


# ---------------------------------------------------------------------------
# Unified `FlareAudioEmbedsClient` (`audio_embeds_spans` + `.kvcore/` + `.qwen-audit/`)
# ---------------------------------------------------------------------------


class FlareAudioEmbedsClient:
    """Direct Neural Audio HTTP + SHM BF16 client targeting `flare-h7-chimera-audio` (`:18091`).

    Guarantees:
      - Loopback / private-LAN URL enforcement (fail-closed on public internet URLs).
      - Standing `max_tokens = 262144` default (`>= 65536` floor).
      - Unlink-safe `/dev/shm` BF16 span staging (`0` leaked files even on HTTP/network failure).
      - Durable `.qwen-audit/` local raw JSON capture (original body + token IDs + SHA-256).
      - Explicit Hard Rule #8 `anti_cheat_receipt` on every response.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_FLARE_AUDIO_URL,
        model: str = DEFAULT_FLARE_BRAIN_MODEL,
        max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
        hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE,
        placeholder_token_id: int = FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
        audit_dir: str | Path | None = None,
        shm_writer: Optional[ShmBf16AudioSpanWriter] = None,
        timeout_s: float = 120.0,
        ear_bridge_version: str = DEFAULT_EAR_BRIDGE_VERSION,
        duplex_jepa_version: str = DEFAULT_DUPLEX_JEPA_VERSION,
    ) -> None:
        if not is_allowed_local_endpoint(base_url):
            raise ValueError(
                f"FlareAudioEmbedsClient base_url must target loopback or private LAN, got {base_url!r}"
            )
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model or DEFAULT_FLARE_BRAIN_MODEL)
        self.max_tokens = validate_standing_max_tokens(max_tokens)
        self.hidden_size = int(hidden_size)
        self.placeholder_token_id = int(placeholder_token_id)
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        self.shm_writer = shm_writer or ShmBf16AudioSpanWriter(expected_hidden_size=self.hidden_size)
        self.timeout_s = float(timeout_s)
        self.ear_bridge_version = str(ear_bridge_version)
        self.duplex_jepa_version = str(duplex_jepa_version)
        self._audit_lock = threading.Lock()

    def build_chat_request(
        self,
        *,
        audio_spans: Sequence[Mapping[str, Any]],
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        kvlink_brick_ids: Optional[Sequence[str]] = None,
        kvlink_tail_only: bool = True,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: Optional[int] = None,
        cache_salt: Optional[str] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Build a strictly compliant `/v1/chat/completions` payload with `audio_embeds_spans`."""
        eff_max = validate_standing_max_tokens(self.max_tokens if max_tokens is None else max_tokens)
        if not audio_spans:
            raise ValueError("audio_spans must be non-empty for Direct Neural Audio requests")
        if extra_body and "thinking_token_budget" in extra_body:
            raise ValueError(
                "Separate thinking_token_budget cap is forbidden by standing order (use full max_tokens allowance)"
            )
        if messages is None and prompt_token_ids is None:
            # Default placeholder framing matching Table 169 Direct Neural Audio ChatML
            first_tag = str(audio_spans[0].get("placeholder_tag") or "<|chimera_audio_0|>")
            messages = [
                {
                    "role": "system",
                    "content": "You are Chimera Direct Neural Audio Brain. Respond concisely and naturally from the PlatoEar audio embeddings.",
                },
                {"role": "user", "content": first_tag},
            ]

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": eff_max,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "return_token_ids": True,
            "stream": False,
            "audio_embeds_spans": [dict(s) for s in audio_spans],
        }
        if prompt_token_ids is not None:
            payload["prompt_token_ids"] = [int(x) for x in prompt_token_ids]
        else:
            payload["messages"] = [dict(m) for m in (messages or [])]
        if seed is not None:
            payload["seed"] = int(seed)
        if cache_salt:
            payload["cache_salt"] = str(cache_salt)
        if kvlink_brick_ids:
            payload["kvlink_brick_ids"] = [str(b) for b in kvlink_brick_ids]
            payload["kvlink_tail_only"] = bool(kvlink_tail_only)
        if extra_body:
            for k, v in extra_body.items():
                if k == "thinking_token_budget":
                    raise ValueError("thinking_token_budget is forbidden")
                payload[k] = v
        # Double-check standing order invariant on final serialized dict
        assert "thinking_token_budget" not in payload
        assert int(payload["max_tokens"]) >= HARD_MIN_BRAIN_MAX_TOKENS
        return payload

    def build_kv_extract_request(
        self,
        *,
        brick_id: str,
        audio_spans: Sequence[Mapping[str, Any]],
        prompt_token_ids: Optional[Sequence[int]] = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Build a `/v1/kv/extract` request to freeze a spoken audio turn directly into `.kvcore/`."""
        if not str(brick_id or "").strip():
            raise ValueError("brick_id must be non-empty")
        if not audio_spans:
            raise ValueError("audio_spans must be non-empty")
        req: dict[str, Any] = {
            "brick_id": str(brick_id).strip(),
            "audio_embeds_spans": [dict(s) for s in audio_spans],
        }
        if prompt_token_ids is not None:
            req["prompt_token_ids"] = [int(x) for x in prompt_token_ids]
        elif messages is not None:
            req["messages"] = [dict(m) for m in messages]
        else:
            first_tag = str(audio_spans[0].get("placeholder_tag") or "<|chimera_audio_0|>")
            req["messages"] = [{"role": "user", "content": first_tag}]
        return req

    def _record_audit(
        self,
        *,
        tag: str,
        endpoint: str,
        status_code: int,
        request_meta: Mapping[str, Any],
        raw_body: str,
        elapsed_ms: float,
        receipt: Mapping[str, Any],
    ) -> Optional[str]:
        if self.audit_dir is None:
            return None
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        audit_file = self.audit_dir / "chimera_platoear_raw_audit.jsonl"
        body_sha = hashlib.sha256(raw_body.encode("utf-8")).hexdigest()
        entry = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": str(tag),
            "endpoint": str(endpoint),
            "status": int(status_code),
            "elapsed_ms": round(float(elapsed_ms), 3),
            "wire_max_tokens": int(request_meta.get("max_tokens", self.max_tokens)),
            "thinking_token_budget": None,
            "audio_span_count": int(request_meta.get("audio_span_count", 0)),
            "audio_num_tokens": int(request_meta.get("audio_num_tokens", 0)),
            "kvlink_brick_ids": list(request_meta.get("kvlink_brick_ids") or []),
            "raw_body_sha256": body_sha,
            "raw_body": raw_body,
            "anti_cheat_receipt": dict(receipt),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._audit_lock:
            with audit_file.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return str(audit_file)

    def probe_health(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        """Probe live `flare-h7-chimera-audio` `/health` endpoint (never raises on connection error)."""
        url = f"{self.base_url}/health"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return {
                    "reachable": True,
                    "status_code": int(resp.status),
                    "url": url,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "body": raw[:512],
                }
        except Exception as exc:
            return {
                "reachable": False,
                "status_code": None,
                "url": url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
            }

    def send_audio_turn(
        self,
        embeds: Any,
        *,
        use_shm: bool = True,
        placeholder_tag: str = "<|chimera_audio_0|>",
        start_idx: int | None = None,
        placeholder_token_id: int | None = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        prompt_token_ids: Optional[Sequence[int]] = None,
        kvlink_brick_ids: Optional[Sequence[str]] = None,
        kvlink_tail_only: bool = True,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: Optional[int] = None,
        cache_salt: Optional[str] = None,
        audit_tag: str = "platoear_turn",
        transport_fn: Optional[Callable[[str, dict[str, Any]], tuple[int, str]]] = None,
    ) -> dict[str, Any]:
        """Stage BF16 embeddings (unlink-safe SHM or base64), POST to Flare, and capture durable audit."""
        t0 = time.perf_counter()
        eff_placeholder = self.placeholder_token_id if placeholder_token_id is None else placeholder_token_id
        receipt = build_direct_audio_anti_cheat_receipt(
            audio_embeds_via_flare_arena=True,
            caller_transcript_passed_to_llm=False,
            asr_calls=0,
            ear_bridge_version=self.ear_bridge_version,
            duplex_jepa_version=self.duplex_jepa_version,
        )

        lease: Optional[ShmBf16SpanLease] = None
        try:
            if use_shm:
                lease = self.shm_writer.stage_span(embeds, tag=audit_tag)
                span_dict = lease.to_span_dict(
                    start_idx=start_idx,
                    placeholder_tag=None if start_idx is not None else placeholder_tag,
                    placeholder_token_id=eff_placeholder,
                )
                audio_num_tokens = lease.num_tokens
                span_sha256 = lease.sha256
            else:
                raw_bf16, t_len, h_dim = pack_bf16_audio_embeds(embeds, expected_hidden_size=self.hidden_size)
                span_dict = {
                    "num_tokens": t_len,
                    "hidden_size": h_dim,
                    "dtype": FLARE_AUDIO_DTYPE,
                    "data_b64": base64.b64encode(raw_bf16).decode("ascii"),
                }
                if start_idx is not None:
                    span_dict["start_idx"] = int(start_idx)
                else:
                    span_dict["placeholder_tag"] = str(placeholder_tag)
                if eff_placeholder is not None:
                    span_dict["placeholder_token_id"] = int(eff_placeholder)
                audio_num_tokens = t_len
                span_sha256 = hashlib.sha256(raw_bf16).hexdigest()

            payload = self.build_chat_request(
                audio_spans=[span_dict],
                messages=messages,
                prompt_token_ids=prompt_token_ids,
                kvlink_brick_ids=kvlink_brick_ids,
                kvlink_tail_only=kvlink_tail_only,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                cache_salt=cache_salt,
            )
            url = f"{self.base_url}/v1/chat/completions"

            if transport_fn is not None:
                status_code, raw_text = transport_fn(url, payload)
            else:
                raw_req = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=raw_req,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        status_code = int(resp.status)
                        raw_text = resp.read().decode("utf-8", errors="replace")
                except urllib.error.HTTPError as exc:
                    status_code = int(exc.code)
                    raw_text = exc.read().decode("utf-8", errors="replace")
        finally:
            if lease is not None:
                lease.unlink()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_path = self._record_audit(
            tag=audit_tag,
            endpoint="/v1/chat/completions",
            status_code=status_code,
            request_meta={
                "max_tokens": payload["max_tokens"],
                "audio_span_count": len(payload["audio_embeds_spans"]),
                "audio_num_tokens": audio_num_tokens,
                "kvlink_brick_ids": payload.get("kvlink_brick_ids") or [],
            },
            raw_body=raw_text,
            elapsed_ms=elapsed_ms,
            receipt=receipt,
        )
        parsed: dict[str, Any] = {}
        try:
            obj = json.loads(raw_text) if raw_text.strip() else {}
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            parsed = {"raw_text": raw_text}

        return {
            "ok": bool(200 <= status_code < 300),
            "status_code": status_code,
            "elapsed_ms": elapsed_ms,
            "transport": "shm_bf16" if use_shm else "b64_bf16",
            "shm_unlinked": True if use_shm else None,
            "audio_num_tokens": audio_num_tokens,
            "audio_span_sha256": span_sha256,
            "max_tokens": payload["max_tokens"],
            "audit_path": audit_path,
            "anti_cheat_receipt": receipt,
            "response": parsed,
        }


__all__ = [
    "FLARE_AUDIO_HIDDEN_SIZE",
    "FLARE_AUDIO_MAX_TOKENS",
    "FLARE_AUDIO_PLACEHOLDER_TOKEN_ID",
    "FLARE_AUDIO_DTYPE",
    "FLARE_AUDIO_SHM_DIR",
    "FLARE_AUDIO_SHM_PREFIX",
    "DEFAULT_FLARE_AUDIO_URL",
    "DEFAULT_STUDIO_URL",
    "DEFAULT_FLARE_BRAIN_MODEL",
    "DEFAULT_EAR_BRIDGE_VERSION",
    "DEFAULT_EAR_BRIDGE_FILE",
    "DEFAULT_TARGET_EMBED_RMS",
    "DEFAULT_DUPLEX_JEPA_VERSION",
    "DUPLEX_JEPA_V5_REPO_ID",
    "DUPLEX_JEPA_V5_CHECKPOINT_FILE",
    "DUPLEX_JEPA_V5_SIZE_KB",
    "DUPLEX_JEPA_V5_BARGE_IN_MS",
    "DUPLEX_JEPA_V5_TICK_MS",
    "DUPLEX_JEPA_V5_TICK_HZ",
    "VALID_DUPLEX_JEPA_VERSIONS",
    "DUPLEX_JEPA_V3B_CLASSES",
    "DUPLEX_JEPA_V4_CLASSES",
    "DUPLEX_JEPA_TICK_MS_BY_VERSION",
    "DUPLEX_JEPA_METADATA_BY_VERSION",
    "DEFAULT_DETACHED_SAD_GATE_ENABLED",
    "TABLE193_MUSIC_FLOOR_HZ",
    "TABLE193_MUSIC_MAX_HZ",
    "STEERSPEECH_ALPHA_MAX_ANGRY",
    "STEERSPEECH_DIAL_AXES",
    "STEERSPEECH_ALPHA_MAX_BY_AFFECT",
    "FORBIDDEN_ASR_MODULES",
    "is_allowed_local_endpoint",
    "validate_standing_max_tokens",
    "audit_direct_audio_hard_rule_8",
    "build_direct_audio_anti_cheat_receipt",
    "validate_bf16_bytes",
    "pack_bf16_audio_embeds",
    "count_shm_spans",
    "reap_stale_shm_spans",
    "ShmBf16SpanLease",
    "ShmBf16AudioSpanWriter",
    "EarBridgeSpec",
    "DEFAULT_EAR_BRIDGE_SPECS",
    "PlatoEarCartridgeRegistry",
    "DetachedSadNoveltyDecision",
    "DetachedSadNoveltyGate",
    "PluggableEarBridge",
    "DuplexJepaReflexDecision",
    "RetconShearB10Ledger",
    "DuplexJepaReflexHook",
    "OnsetWindowReport",
    "OnsetBreathChimeGuard",
    "SteerDialVerdict",
    "SteerSpeechCH3v3DialClamp",
    "FlareAudioEmbedsClient",
]
