"""Unified Direct Neural Audio Full-Duplex WebSocket Engine & Chimera-Skydive 4-Channel Bus.

Implements the production Direct Neural Audio (`PlatoEar`) real-time voice transport for
KVDeck Studio and `chimerad`:
  - `20 ms` atomic PCM16 mono `16 kHz` WebSocket binary framing (`320` samples / `640` bytes)
    wrapped by `FrameTickAccumulator`, which reads `tick_ms` dynamically from each loaded
    organ's `config.json` (`Duplex-JEPA v4b`: `80 ms` = 4 frames; `Duplex-JEPA v5`: `20 ms`
    = 1 frame; `25 Hz` future organ: `40 ms` = 2 frames; `PlatoEar v4` `8x10 ms` DSP view).
  - Shape-agnostic `PlatoEarCartridgeRegistry` + `PluggableEarBridge` hot-swapping across
    `PlatoEar v3` (`[T/2+6, 2048]`), `PlatoEar v4` (`[T/2+6, 2048]` multi-depth + 8x10 ms DSP),
    `PlatoEar v5` (dynamic-zoom `3.6-12.3 Hz` + 8 Turn/JELAR tokens, variable `[L+10, 2048]`),
    and future cartridges via `config.json`.
  - Bulletproof `/dev/shm/kvdeck_platoear_*` span lifecycle (`async with` + `try/finally`
    unlink under `asyncio.CancelledError` and abrupt WebSocket disconnects + boot/shutdown
    `reap_stale_shm_spans`).
  - `PreTurnSnapshotHandle` & `RetconRollbackManager` (`RetconShear` B10): captures pre-turn
    CoW KV + 30-layer Gated DeltaNet (GDN) recurrent-state snapshots BEFORE assistant token
    streaming and restores BOTH KV cache and all 30 GDN recurrent states atomically on
    `<BARGE_IN>` without cancelling safe background async tools.
  - `Chimera-Skydive` 4-channel non-blocking async bus (`listen` / `think` / `tool_exec` /
    `speak`) with Dual-Mouth adapter (`moss_realtime` | `h3_32x32`), `OnsetBreathChimeGuard`,
    and `SteerSpeech` 8-dial clamp.
  - Pure-stdlib RFC-6455 WebSocket upgrade handler (`serve_rfc6455_connection`) for direct
    embedding inside `StudioHTTPServer` (`WS /ws/studio/chimera/direct_audio`) plus a
    standalone `asyncio` `DirectAudioWsServer`.

Standing Rules:
  - Hard Rule #8: Direct Neural Audio only (`PlatoEar` continuous BF16 audio embeddings; no speech-to-text cascade).
  - Standing output allowance: `max_tokens = 262,144` (`>= 65,536` floor).
  - Table 191: Invalid/wrong-key `.kvb` bricks fail closed and unmount cleanly (`seq_len = 0`, zero QSA zero-fill).
  - Table 193: Optional strictly detached `SAD x Novelty` music-proof input gate (never touches prosody head).
  - Zero eager `torch` or `numpy` imports at module load time.
"""
from __future__ import annotations

import asyncio
import base64
from array import array
import copy
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import sys
import threading
import time
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
import urllib.error
import urllib.request
import uuid

from kvlink.chimera import voice_takes
from kvlink.chimera.abi import DEFAULT_BRAIN_MAX_TOKENS
from kvlink.chimera.flare_audio_bridge import (
    DEFAULT_DETACHED_SAD_GATE_ENABLED,
    DEFAULT_DUPLEX_JEPA_VERSION,
    DEFAULT_EAR_BRIDGE_VERSION,
    DEFAULT_FLARE_AUDIO_URL,
    DEFAULT_FLARE_BRAIN_MODEL,
    DEFAULT_MUTE_GATE_MS,
    DUPLEX_JEPA_V5_TICK_MS,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_MAX_TOKENS,
    FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
    FLARE_AUDIO_SHM_DIR,
    FLARE_AUDIO_SHM_PREFIX,
    STEERSPEECH_DIAL_AXES,
    DuplexJepaReflexDecision,
    DuplexJepaReflexHook,
    EarBridgeSpec,
    FlareAudioEmbedsClient,
    NonDestructiveMuteGate,
    OnsetBreathChimeGuard,
    PlatoEarCartridgeRegistry,
    PluggableEarBridge,
    RetconShearB10Ledger,
    ShmBf16AudioSpanWriter,
    SteerSpeechCH3v3DialClamp,
    build_direct_audio_anti_cheat_receipt,
    count_shm_spans,
    is_allowed_local_endpoint,
    reap_stale_shm_spans,
    validate_standing_max_tokens,
)
from kvlink.chimera.spoken_normalizer import (
    SentenceStreamChunker,
    normalize_for_speech,
    split_think_and_say,
)
from kvlink.chimera.streaming_tts import (
    MOSS_PREFILL_TOKENS,
    IncrementalSpeechDeltaBuffer,
    StatefulMouthStreamClient,
    StatefulMouthTurnHandle,
)
from kvlink.studio.brick_mount_guard import FailClosedBrickMountGuard

# ---------------------------------------------------------------------------
# 20 ms Atomic WS PCM Framing Constants & Dynamic Tick Accumulator
# ---------------------------------------------------------------------------

ATOMIC_WS_SAMPLE_RATE = 16_000
ATOMIC_WS_FRAME_MS = 20
ATOMIC_WS_FRAME_SAMPLES = (ATOMIC_WS_SAMPLE_RATE * ATOMIC_WS_FRAME_MS) // 1000  # 320 samples
ATOMIC_WS_FRAME_BYTES = ATOMIC_WS_FRAME_SAMPLES * 2  # 640 bytes PCM16 LE mono
REFLEX_BLOCK_BYTES = 2_560  # 80 ms at 16 kHz
# As much as the ear gives the model of one turn (12.5 tokens a second): about 21 minutes. Was 20 seconds, and the beginning of a longer turn was lost.
MAX_UTTERANCE_BYTES = FLARE_AUDIO_MAX_TOKENS * 2 * ATOMIC_WS_SAMPLE_RATE * 2 // 25
MAX_REMEMBERED_TURNS = 12
MAX_REMEMBERED_AUDIO_TOKENS = 1_500  # about two minutes of the user's speech
SPOKEN_WORDS_PER_S = 2.7


QWEN4_GDN_RECURRENT_LAYERS = 30
VALID_DUAL_MOUTH_MODES: tuple[str, ...] = ("moss_realtime", "h3_32x32")
VALID_VOICE_GREETING_MODES: tuple[str, ...] = ("static", "llm_dynamic", "off")
DEFAULT_VOICE_GREETING_MODE: str = "static"
DEFAULT_VOICE_GREETING_TEXT: str = "Yo! Ready when you are."
_MOUTH_MODE_ALIASES: dict[str, str] = {
    "moss_realtime": "moss_realtime",
    "moss_tts_realtime": "moss_realtime",
    "h3_32x32": "h3_32x32",
    "minimax_h3_cinema": "h3_32x32",
    "minimax_h3": "h3_32x32",
}

_RFC6455_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def normalize_voice_greeting_mode(raw: str | None) -> str:
    """Validate and normalize opening voice greeting mode (`static|llm_dynamic|off`)."""
    key = str(raw or DEFAULT_VOICE_GREETING_MODE).strip().lower()
    if key not in VALID_VOICE_GREETING_MODES:
        raise ValueError(
            f"Unsupported greeting_mode={raw!r}; expected one of {VALID_VOICE_GREETING_MODES}"
        )
    return key


def normalize_mouth_mode(raw: str | None) -> str:
    """Normalize Dual-Mouth mode aliases into canonical `moss_realtime` | `h3_32x32`."""
    key = str(raw or "moss_realtime").strip().lower()
    if key not in _MOUTH_MODE_ALIASES:
        raise ValueError(
            f"Unsupported mouth_mode={raw!r}; expected one of {VALID_DUAL_MOUTH_MODES}"
        )
    return _MOUTH_MODE_ALIASES[key]


def extract_tick_ms_from_config(cfg: Mapping[str, Any], *, default_tick_ms: float = DUPLEX_JEPA_V5_TICK_MS) -> float:
    """Dynamically resolve organ cadence `tick_ms` from any organ's `config.json`."""
    if not isinstance(cfg, Mapping):
        return float(default_tick_ms)
    if cfg.get("tick_ms") is not None:
        val = float(cfg["tick_ms"])
        if val > 0:
            return val
    if cfg.get("frame_ms") is not None:
        val = float(cfg["frame_ms"])
        if val > 0:
            return val
    for rate_key in ("tick_hz", "input_frame_rate_hz", "frame_hz"):
        if cfg.get(rate_key) is not None:
            hz = float(cfg[rate_key])
            if hz > 0:
                return round(1000.0 / hz, 3)
    arch = cfg.get("architecture")
    if isinstance(arch, Mapping) and arch.get("tick_ms") is not None:
        val = float(arch["tick_ms"])
        if val > 0:
            return val
    return float(default_tick_ms)


class FrameTickAccumulator:
    """Accumulates `20 ms` atomic PCM16 mono `16 kHz` WS frames into any organ's `tick_ms`.

    Examples:
      - `Duplex-JEPA v5` / `PlatoEar v5`: `tick_ms = 20` -> 1 atomic frame (`640 B`)
      - Future `25 Hz` organ: `tick_ms = 40` -> 2 atomic frames (`1,280 B`)
      - `Duplex-JEPA v4b` / `PlatoEar v4`: `tick_ms = 80` -> 4 atomic frames (`2,560 B`)
    """

    def __init__(
        self,
        *,
        tick_ms: float = DUPLEX_JEPA_V5_TICK_MS,
        atomic_frame_ms: int = ATOMIC_WS_FRAME_MS,
        sample_rate: int = ATOMIC_WS_SAMPLE_RATE,
        strict_atomic_input: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.atomic_frame_ms = int(atomic_frame_ms)
        if self.sample_rate <= 0 or self.atomic_frame_ms <= 0:
            raise ValueError("sample_rate and atomic_frame_ms must be positive")
        self.atomic_frame_samples = int(round(self.sample_rate * self.atomic_frame_ms / 1000.0))
        self.atomic_frame_bytes = self.atomic_frame_samples * 2
        self.strict_atomic_input = bool(strict_atomic_input)
        self._buf = bytearray()
        self.atomic_frames_ingested: int = 0
        self.ticks_emitted: int = 0
        self.tick_ms: float = 0.0
        self.frames_per_tick: int = 1
        self.tick_samples: int = self.atomic_frame_samples
        self.tick_bytes: int = self.atomic_frame_bytes
        self.reconfigure_tick_ms(tick_ms)

    @classmethod
    def from_organ_config(
        cls,
        cfg: Mapping[str, Any],
        *,
        default_tick_ms: float = DUPLEX_JEPA_V5_TICK_MS,
        atomic_frame_ms: int = ATOMIC_WS_FRAME_MS,
        sample_rate: int = ATOMIC_WS_SAMPLE_RATE,
        strict_atomic_input: bool = False,
    ) -> "FrameTickAccumulator":
        tick_ms = extract_tick_ms_from_config(cfg, default_tick_ms=default_tick_ms)
        return cls(
            tick_ms=tick_ms,
            atomic_frame_ms=atomic_frame_ms,
            sample_rate=sample_rate,
            strict_atomic_input=strict_atomic_input,
        )

    def reconfigure_tick_ms(self, tick_ms: float) -> dict[str, Any]:
        val = float(tick_ms)
        if not math.isfinite(val) or val < float(self.atomic_frame_ms):
            raise ValueError(
                f"tick_ms ({tick_ms}) must be finite and >= atomic_frame_ms ({self.atomic_frame_ms})"
            )
        ratio = val / float(self.atomic_frame_ms)
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"tick_ms ({val}) must be an integer multiple of atomic_frame_ms ({self.atomic_frame_ms})"
            )
        self.frames_per_tick = max(1, int(round(ratio)))
        self.tick_ms = float(self.frames_per_tick * self.atomic_frame_ms)
        self.tick_samples = self.frames_per_tick * self.atomic_frame_samples
        self.tick_bytes = self.tick_samples * 2
        return self.status()

    def push_atomic_frame(self, pcm16_bytes: bytes | bytearray | memoryview) -> list[bytes]:
        """Push one `20 ms` atomic PCM16 frame (or multiple atomic frames) and return ready ticks."""
        raw = bytes(pcm16_bytes)
        if not raw:
            return []
        if self.strict_atomic_input and len(raw) != self.atomic_frame_bytes:
            raise ValueError(
                f"Expected atomic {self.atomic_frame_ms} ms PCM16 frame "
                f"({self.atomic_frame_bytes} bytes), got {len(raw)} bytes"
            )
        if len(raw) % 2 != 0:
            raise ValueError(f"PCM16 byte payload length must be even, got {len(raw)}")
        self._buf.extend(raw)
        self.atomic_frames_ingested += max(1, len(raw) // self.atomic_frame_bytes)
        ready: list[bytes] = []
        while len(self._buf) >= self.tick_bytes:
            tick = bytes(self._buf[: self.tick_bytes])
            del self._buf[: self.tick_bytes]
            self.ticks_emitted += 1
            ready.append(tick)
        return ready

    def iter_10ms_dsp_subframes(self, tick_pcm16: bytes) -> list[bytes]:
        """Slice a tick buffer into `10 ms` DSP sub-frames (e.g., `8x10 ms` for PlatoEar v4)."""
        sub_bytes = int(round(self.sample_rate * 0.010)) * 2  # 320 bytes @ 16 kHz
        return [
            tick_pcm16[i : i + sub_bytes]
            for i in range(0, len(tick_pcm16) - (len(tick_pcm16) % sub_bytes), sub_bytes)
        ]

    def reset(self) -> None:
        self._buf.clear()

    def status(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "atomic_frame_ms": self.atomic_frame_ms,
            "atomic_frame_samples": self.atomic_frame_samples,
            "atomic_frame_bytes": self.atomic_frame_bytes,
            "tick_ms": self.tick_ms,
            "frames_per_tick": self.frames_per_tick,
            "tick_samples": self.tick_samples,
            "tick_bytes": self.tick_bytes,
            "buffered_bytes": len(self._buf),
            "atomic_frames_ingested": self.atomic_frames_ingested,
            "ticks_emitted": self.ticks_emitted,
        }


# ---------------------------------------------------------------------------
# 30-Layer GDN Pre-Turn Recurrent-State Snapshot Restore (RetconShear B10)
# ---------------------------------------------------------------------------


@dataclass
class PreTurnSnapshotHandle:
    """Structured Flare CoW KV + 30-layer Gated DeltaNet recurrent-state snapshot handle."""

    snapshot_id: str
    session_id: str
    turn_id: int
    epoch: int
    kv_token_pos: int
    recurrent_layers: int = QWEN4_GDN_RECURRENT_LAYERS
    gdn_state_digest: str = ""
    kv_cow_backend: str = "flare_cow_gdn30"
    capture_mode: str = "metadata_fallback"  # "native_device" | "metadata_fallback"
    device_acknowledged: bool = False
    created_at_s: float = field(default_factory=time.time)
    restored: bool = False
    restored_at_s: Optional[float] = None
    committed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "session_id": self.session_id,
            "turn_id": int(self.turn_id),
            "epoch": int(self.epoch),
            "kv_token_pos": int(self.kv_token_pos),
            "recurrent_layers": int(self.recurrent_layers),
            "gdn_state_digest": self.gdn_state_digest,
            "kv_cow_backend": self.kv_cow_backend,
            "capture_mode": self.capture_mode,
            "device_acknowledged": bool(self.device_acknowledged),
            "created_at_s": round(float(self.created_at_s), 4),
            "restored": bool(self.restored),
            "restored_at_s": round(float(self.restored_at_s), 4) if self.restored_at_s is not None else None,
            "committed": bool(self.committed),
        }


_LOCAL_FALLBACK_BACKENDS: frozenset[str] = frozenset(
    {
        "in_memory_cow_gdn30",
        "local_cow_fallback",
        "metadata_fallback",
        "simulated",
        "stub",
    }
)


class RetconRollbackManager:
    """Manages pre-turn CoW KV + 30-layer GDN recurrent-state snapshots for B10 barge-in rollback.

    Critical architectural invariant for `Qwen4-35B-A3B`:
      30 of 40 layers are Gated DeltaNet (GDN) recurrent layers. A mid-sentence `<BARGE_IN>`
      CANNOT roll back by naive KV length truncation alone; it MUST restore the pre-turn
      CoW snapshot covering BOTH the KV cache AND all 30 GDN recurrent states!

    Codex Astra P0.9 Honesty Boundary:
      - `rollback_mode="native_verified"` (`verified=True`) requires BOTH actual native device
        acknowledgment (`device_acknowledged=True`, `acknowledged_recurrent_layers >= recurrent_layers`)
        AND independent device state validation (`state_validated=True` with matching KV position
        and GDN state digest when returned).
      - `rollback_mode="native_acknowledged"` (`verified=False`) records device ack without
        independent state validation.
      - `rollback_mode="metadata_fallback"` (`verified=False`, `device_acknowledged=False`) is
        always emitted for local/in-memory/offline fallback so no UI can display a verified badge
        without genuine hardware validation.
    """

    def __init__(
        self,
        *,
        flare_base_url: Optional[str] = None,
        recurrent_layers: int = QWEN4_GDN_RECURRENT_LAYERS,
        retconshear_ledger: Optional[RetconShearB10Ledger] = None,
        snapshot_transport_fn: Optional[Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]] = None,
    ) -> None:
        if flare_base_url is not None and not is_allowed_local_endpoint(flare_base_url):
            raise ValueError(f"flare_base_url must target loopback or private LAN, got {flare_base_url!r}")
        if int(recurrent_layers) <= 0:
            raise ValueError(f"recurrent_layers must be positive, got {recurrent_layers}")
        self.flare_base_url = flare_base_url.rstrip("/") if flare_base_url else None
        self.recurrent_layers = int(recurrent_layers)
        self.ledger = retconshear_ledger or RetconShearB10Ledger()
        self._transport_fn = snapshot_transport_fn
        self._lock = threading.RLock()
        self._epoch: int = 0
        self._active_gdn_epoch: int = 0
        self._kv_token_pos: int = 0
        self._gdn_state_digest: str = hashlib.sha256(b"gdn30_initial_state").hexdigest()[:24]
        self._snapshots: dict[str, PreTurnSnapshotHandle] = {}
        self._snapshot_order: list[str] = []
        self._restore_history: list[dict[str, Any]] = []
        self._active_snapshot_id: Optional[str] = None

    @property
    def current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def active_gdn_epoch(self) -> int:
        with self._lock:
            return self._active_gdn_epoch

    @property
    def active_snapshot_id(self) -> Optional[str]:
        with self._lock:
            return self._active_snapshot_id

    @property
    def native_endpoint_configured(self) -> bool:
        return bool(self.flare_base_url or self._transport_fn is not None)

    def _call_flare_snapshot_api(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self._transport_fn is not None:
            return self._transport_fn(path, dict(body))
        if not self.flare_base_url:
            return 200, {
                "ok": True,
                "backend": "in_memory_cow_gdn30",
                "recurrent_layers": self.recurrent_layers,
                "device_acknowledged": False,
                "state_validated": False,
                "fallback_reason": "no_flare_snapshot_url",
            }
        url = f"{self.flare_base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return int(resp.status), parsed if isinstance(parsed, dict) else {"raw": raw}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            return int(exc.code), {"ok": False, "error": raw}
        except Exception as exc:
            # Graceful fallback to local metadata handle when Flare snapshot server is offline
            return 200, {
                "ok": True,
                "backend": "local_cow_fallback",
                "device_acknowledged": False,
                "state_validated": False,
                "fallback_reason": str(exc),
                "note": str(exc),
            }

    @staticmethod
    def _classify_restore_provenance(
        resp: Mapping[str, Any],
        *,
        handle: PreTurnSnapshotHandle,
        native_configured: bool,
    ) -> dict[str, Any]:
        backend = str(resp.get("backend") or ("flare_cow_gdn30" if native_configured else "in_memory_cow_gdn30")).strip()
        is_local = (not native_configured) or (backend.lower() in _LOCAL_FALLBACK_BACKENDS)
        explicit_ack = bool(
            resp.get("device_acknowledged") is True
            or resp.get("native_restored") is True
        )
        raw_acked_layers = resp.get(
            "acknowledged_recurrent_layers",
            resp.get("recurrent_layers") if explicit_ack else 0,
        )
        try:
            acked_layers = int(raw_acked_layers or 0)
        except (TypeError, ValueError):
            acked_layers = 0

        device_ack = bool((not is_local) and explicit_ack and acked_layers >= handle.recurrent_layers)
        raw_validated = bool(
            resp.get("state_validated") is True
            or resp.get("device_state_verified") is True
        )

        # Independently check returned KV position and GDN digest when provided by device
        state_match = True
        mismatch_reason: Optional[str] = None
        if resp.get("restored_kv_token_pos") is not None:
            try:
                if int(resp["restored_kv_token_pos"]) != int(handle.kv_token_pos):
                    state_match = False
                    mismatch_reason = (
                        f"device_kv_pos_mismatch:{resp['restored_kv_token_pos']}!={handle.kv_token_pos}"
                    )
            except (TypeError, ValueError):
                state_match = False
                mismatch_reason = "device_kv_pos_invalid"
        if state_match and resp.get("restored_gdn_state_digest"):
            if str(resp["restored_gdn_state_digest"]) != str(handle.gdn_state_digest):
                state_match = False
                mismatch_reason = "device_gdn_digest_mismatch"

        state_validated = bool(device_ack and raw_validated and state_match)
        if state_validated:
            rollback_mode = "native_verified"
            badge_label = "Native restore verified"
            fallback_reason = None
        elif device_ack:
            rollback_mode = "native_acknowledged"
            badge_label = "Native restore acknowledged"
            fallback_reason = mismatch_reason or "device_state_validation_not_reported"
        else:
            rollback_mode = "metadata_fallback"
            badge_label = "Local simulation"
            acked_layers = 0
            fallback_reason = (
                str(resp.get("fallback_reason") or resp.get("note") or "").strip()
                or mismatch_reason
                or ("no_flare_snapshot_url" if not native_configured else "missing_device_acknowledgment")
            )

        return {
            "rollback_mode": rollback_mode,
            "verified": rollback_mode == "native_verified",
            "device_acknowledged": device_ack,
            "state_validated": state_validated,
            "snapshot_backend": backend,
            "acknowledged_recurrent_layers": int(acked_layers),
            "badge_label": badge_label,
            "fallback_reason": fallback_reason,
        }

    def capture_pre_turn_snapshot(
        self,
        *,
        session_id: str,
        turn_id: int,
        kv_token_pos: Optional[int] = None,
        gdn_state_digest: Optional[str] = None,
    ) -> PreTurnSnapshotHandle:
        """Capture pre-turn CoW KV + 30-layer GDN recurrent-state snapshot BEFORE assistant reply."""
        with self._lock:
            self._epoch += 1
            snap_epoch = self._epoch
            pos = int(self._kv_token_pos if kv_token_pos is None else kv_token_pos)
            digest = str(gdn_state_digest or self._gdn_state_digest)
            snap_id = f"snap_{session_id}_t{turn_id}_e{snap_epoch:04d}_{uuid.uuid4().hex[:8]}"
            req_body = {
                "snapshot_id": snap_id,
                "session_id": str(session_id),
                "turn_id": int(turn_id),
                "epoch": snap_epoch,
                "kv_token_pos": pos,
                "recurrent_layers": self.recurrent_layers,
                "include_gdn_recurrent_state": True,
                "gdn_state_digest": digest,
            }
            status_code, resp = self._call_flare_snapshot_api("/v1/kv/snapshot", req_body)
            if not (200 <= status_code < 300):
                raise RuntimeError(f"POST /v1/kv/snapshot failed (HTTP {status_code}): {resp}")
            eff_id = str(resp.get("snapshot_id") or snap_id)
            backend = str(resp.get("backend") or "flare_cow_gdn30")
            native_cap = (
                self.native_endpoint_configured
                and backend.lower() not in _LOCAL_FALLBACK_BACKENDS
                and bool(resp.get("device_acknowledged", False))
            )
            handle = PreTurnSnapshotHandle(
                snapshot_id=eff_id,
                session_id=str(session_id),
                turn_id=int(turn_id),
                epoch=snap_epoch,
                kv_token_pos=pos,
                recurrent_layers=int(resp.get("recurrent_layers") or self.recurrent_layers),
                gdn_state_digest=digest,
                kv_cow_backend=backend,
                capture_mode="native_device" if native_cap else "metadata_fallback",
                device_acknowledged=native_cap,
            )
            self._snapshots[eff_id] = handle
            self._snapshot_order.append(eff_id)
            self._active_snapshot_id = eff_id
            self._active_gdn_epoch = snap_epoch
            return handle

    def advance_in_flight_generation(self, *, generated_tokens: int) -> None:
        """Record speculative KV + 30-layer GDN state progression while streaming assistant tokens."""
        with self._lock:
            n = max(0, int(generated_tokens))
            if n <= 0:
                return
            self._kv_token_pos += n
            self._gdn_state_digest = hashlib.sha256(
                f"{self._gdn_state_digest}:gen:{n}:{self._kv_token_pos}".encode("utf-8")
            ).hexdigest()[:24]

    def commit_turn_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        """Mark a turn cleanly completed without barge-in rollback."""
        with self._lock:
            handle = self._snapshots.get(snapshot_id)
            if handle is None:
                raise KeyError(f"Unknown pre-turn snapshot_id={snapshot_id!r}")
            handle.committed = True
            if self._active_snapshot_id == snapshot_id:
                self._active_snapshot_id = None
            return {
                "snapshot_id": snapshot_id,
                "epoch": handle.epoch,
                "kv_token_pos": self._kv_token_pos,
                "gdn_state_digest": self._gdn_state_digest,
                "capture_mode": handle.capture_mode,
                "device_acknowledged": handle.device_acknowledged,
                "committed": True,
            }

    def restore_pre_turn_snapshot(
        self,
        snapshot_id: str,
        *,
        reason: str = "duplex_jepa_barge_in",
        reply_text: str = "",
        gen_token_ids: Sequence[int] = (),
        cut_time_s: float = 0.0,
        total_audio_s: float = 0.0,
        barge_probs: Optional[Mapping[str, float]] = None,
        duplex_version: str = DEFAULT_DUPLEX_JEPA_VERSION,
        preserved_background_tool_ids: Sequence[str] = (),
        invalidated_tool_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Restore BOTH KV cache AND all 30 GDN recurrent states to `snapshot_id` on `<BARGE_IN>`."""
        t0 = time.perf_counter()
        with self._lock:
            handle = self._snapshots.get(snapshot_id)
            if handle is None:
                raise KeyError(f"Cannot restore unknown snapshot_id={snapshot_id!r}")
            req_body = {
                "snapshot_id": handle.snapshot_id,
                "session_id": handle.session_id,
                "turn_id": handle.turn_id,
                "target_epoch": handle.epoch,
                "kv_token_pos": handle.kv_token_pos,
                "recurrent_layers": handle.recurrent_layers,
                "restore_gdn_recurrent_state": True,
                "gdn_state_digest": handle.gdn_state_digest,
                "reason": str(reason),
            }
            status_code, resp = self._call_flare_snapshot_api("/v1/kv/snapshot/restore", req_body)
            if not (200 <= status_code < 300):
                raise RuntimeError(f"POST /v1/kv/snapshot/restore failed (HTTP {status_code}): {resp}")

            prov = self._classify_restore_provenance(
                resp,
                handle=handle,
                native_configured=self.native_endpoint_configured,
            )

            # Local bookkeeping state restoration (honestly tagged via `rollback_mode` / `verified`)
            stale_kv_delta = max(0, self._kv_token_pos - handle.kv_token_pos)
            self._kv_token_pos = handle.kv_token_pos
            self._gdn_state_digest = handle.gdn_state_digest
            self._active_gdn_epoch = handle.epoch
            handle.restored = True
            handle.restored_at_s = time.time()
            if self._active_snapshot_id == handle.snapshot_id:
                self._active_snapshot_id = None

            # Record B10 RetconShear ledger entry
            shear_record = self.ledger.commit_shear(
                session_id=handle.session_id,
                turn_id=handle.turn_id,
                reply_text=reply_text,
                gen_token_ids=list(gen_token_ids),
                cut_time_s=cut_time_s,
                total_audio_s=total_audio_s,
                barge_probs=dict(barge_probs or {"barge_in": 1.0}),
                duplex_version=duplex_version,
                cut_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            event = {
                "event": "retconshear_gdn30_rollback",
                "snapshot_id": handle.snapshot_id,
                "session_id": handle.session_id,
                "turn_id": handle.turn_id,
                "restored_to_epoch": handle.epoch,
                "active_gdn_epoch": self._active_gdn_epoch,
                "gdn_epoch_drift": self._active_gdn_epoch - handle.epoch,
                "restore_mode": "cow_kv_and_30layer_gdn_recurrent_state",
                "rollback_mode": prov["rollback_mode"],
                "verified": prov["verified"],
                "device_acknowledged": prov["device_acknowledged"],
                "state_validated": prov["state_validated"],
                "snapshot_backend": prov["snapshot_backend"],
                "acknowledged_recurrent_layers": prov["acknowledged_recurrent_layers"],
                "badge_label": prov["badge_label"],
                "fallback_reason": prov["fallback_reason"],
                "naive_kv_truncate_only": False,
                "gdn_recurrent_layers_restored": handle.recurrent_layers,
                "restored_kv_token_pos": handle.kv_token_pos,
                "restored_gdn_state_digest": handle.gdn_state_digest,
                "stale_kv_tokens_rolled_back": stale_kv_delta,
                "stale_gen_tokens_discarded": len(gen_token_ids),
                "preserved_background_tool_ids": list(preserved_background_tool_ids),
                "invalidated_tool_ids": list(invalidated_tool_ids),
                "reason": str(reason),
                "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "retconshear_ledger_sha256": shear_record["ledger_sha256"],
            }
            self._restore_history.append(event)
            return event

    def status(self) -> dict[str, Any]:
        with self._lock:
            last = dict(self._restore_history[-1]) if self._restore_history else None
            last_mode = (
                str(last.get("rollback_mode"))
                if last is not None
                else ("native_pending" if self.native_endpoint_configured else "metadata_fallback")
            )
            return {
                "recurrent_layers": self.recurrent_layers,
                "current_epoch": self._epoch,
                "active_gdn_epoch": self._active_gdn_epoch,
                "kv_token_pos": self._kv_token_pos,
                "gdn_state_digest": self._gdn_state_digest,
                "active_snapshot_id": self._active_snapshot_id,
                "snapshots_captured": len(self._snapshot_order),
                "rollbacks_executed": len(self._restore_history),
                "native_endpoint_configured": self.native_endpoint_configured,
                "rollback_mode": last_mode,
                "verified": bool(last.get("verified", False)) if last is not None else False,
                "device_acknowledged": bool(last.get("device_acknowledged", False)) if last is not None else False,
                "last_rollback": last,
            }


# ---------------------------------------------------------------------------
# Dual-Mouth Streaming Adapter (`moss_realtime` | `h3_32x32`)
# ---------------------------------------------------------------------------


def _synth_24k_voiced_chunk(n_samples: int, *, f0_hz: float = 185.0, phase_offset: int = 0) -> list[float]:
    """Generate clean voiced synthetic speech-like 24 kHz samples (passes OnsetBreathChimeGuard)."""
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / 24_000.0
    out: list[float] = []
    for i in range(n_samples):
        t = (phase_offset + i) * inv_sr
        env = 0.22 * (0.65 + 0.35 * math.sin(two_pi * 4.5 * t))
        sig = (
            0.45 * math.sin(two_pi * f0_hz * t)
            + 0.30 * math.sin(two_pi * (2.0 * f0_hz) * t)
            + 0.22 * math.sin(two_pi * (3.0 * f0_hz) * t)
            + 0.16 * math.sin(two_pi * (4.0 * f0_hz) * t)
            + 0.10 * math.sin(two_pi * (5.0 * f0_hz) * t)
        )
        out.append(env * sig)
    return out


def _float_samples_to_pcm16_bytes(samples: Sequence[float]) -> bytes:
    buf = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        clamped = max(-1.0, min(1.0, float(s)))
        val = int(round(clamped * 32767.0))
        struct.pack_into("<h", buf, i * 2, val)
    return bytes(buf)


class DualMouthTurnStream:
    """Single-turn continuous stateful streaming mouth session bound to `DualMouthAdapter`."""

    def __init__(
        self,
        adapter: "DualMouthAdapter",
        *,
        chunk_delay_s: float = 0.005,
        style_cue: Optional[str] = None,
    ) -> None:
        self._adapter = adapter
        self._opening = ""  # first words, held until there are enough
        self._prefill = MOSS_PREFILL_TOKENS
        self._chunk_delay_s = float(chunk_delay_s)
        self._style_cue = style_cue
        self._handle: Optional[StatefulMouthTurnHandle] = None
        self._sub_idx: int = 0
        self._aborted: bool = False
        self._finished: bool = False

    @property
    def stream_id(self) -> Optional[str]:
        return self._handle.stream_id if self._handle is not None else None

    @property
    def stream_mode(self) -> str:
        if self._handle is not None:
            return self._handle.mode
        return self._adapter.streaming_protocol

    def _hold_opening(self, text_delta: str, *, last: bool) -> Optional[str]:
        """Keep the first words until the voice has enough text to start well. Returns text to send now.

        MOSS-TTS-Realtime wants 12 text tokens before its first sound. A word is at least one token.
        A shorter reply starts with the words it has.
        """
        if self._handle is not None:
            return text_delta
        self._opening += text_delta
        words = sum(any(c.isalnum() for c in w) for w in self._opening.split())
        if words < MOSS_PREFILL_TOKENS and not last:
            return None
        self._prefill = max(1, min(MOSS_PREFILL_TOKENS, words))
        text, self._opening = self._opening, ""
        return text

    async def _ensure_open(self) -> StatefulMouthTurnHandle:
        if self._handle is not None:
            return self._handle
        client = self._adapter._live_mouth_stream_client
        if client is None:
            raise RuntimeError("DualMouthTurnStream requires a live_mouth_stream_client")
        eff_scales = list(self._adapter.steering_state["effective_scales"])
        scales_map = {
            axis: float(val)
            for axis, val in zip(STEERSPEECH_DIAL_AXES, eff_scales)
        }
        self._handle = await asyncio.to_thread(
            client.open_turn,
            steering_scales=scales_map,
            sample_rate=24_000,
            mouth_mode=self._adapter.mode,
            style_cue=self._style_cue,
            **({} if self._prefill == MOSS_PREFILL_TOKENS else {"prefill_text_len": self._prefill}),
        )
        return self._handle

    async def _yield_sliced_pcm(self, raw_chunks: Sequence[bytes]):
        max_chunk_bytes = 7_680
        handle = self._handle
        mode_tag = handle.mode if handle is not None else "stateful_stream"
        sid = handle.stream_id if handle is not None else None
        pid = (handle.provider_id if handle is not None else None) or self._adapter.provider_id
        for ch in raw_chunks:
            if self._aborted:
                return
            raw_b = bytes(ch)
            if not raw_b:
                continue
            usable = len(raw_b) - (len(raw_b) % 2)
            for off in range(0, usable, max_chunk_bytes):
                if self._aborted:
                    return
                piece = raw_b[off : off + max_chunk_bytes]
                if self._chunk_delay_s > 0:
                    await asyncio.sleep(self._chunk_delay_s)
                gated_pcm, gate_meta = self._adapter.mute_gate.process_pcm16(piece)
                yield gated_pcm, {
                    "mouth_mode": self._adapter.mode,
                    "mouth_execution_mode": "live_neural",
                    "mouth_stream_mode": mode_tag,
                    "stream_id": sid,
                    "synthetic_audio": False,
                    "provider_id": pid,
                    "chunk_idx": self._sub_idx,
                    "sample_rate": handle.sample_rate if handle is not None else 24_000,
                    "mute_gate": gate_meta,
                }
                self._sub_idx += 1

    async def push_delta(self, text_delta: str):
        if self._aborted or self._finished or not str(text_delta or "").strip():
            return
        text_delta = self._hold_opening(str(text_delta), last=False)
        if text_delta is None:
            return
        handle = await self._ensure_open()
        if self._aborted:
            return
        raw_chunks = await asyncio.to_thread(handle.push_delta, str(text_delta))
        async for item in self._yield_sliced_pcm(raw_chunks):
            yield item

    async def finish(self, text_delta: Optional[str] = None):
        if self._aborted or self._finished:
            return
        self._finished = True
        if self._handle is None:
            text_delta = self._hold_opening(str(text_delta or ""), last=True)
            if not text_delta or not str(text_delta).strip():
                return
            await self._ensure_open()
        handle = self._handle
        if handle is None or self._aborted:
            return
        if getattr(handle, "can_step", False):
            if text_delta and str(text_delta).strip():
                async for item in self._yield_sliced_pcm(await asyncio.to_thread(handle.push_delta, str(text_delta))):
                    yield item
                text_delta = None
            for _ in range(200):
                if self._aborted:
                    return
                pieces, ended = await asyncio.to_thread(handle.next_piece)
                async for item in self._yield_sliced_pcm(pieces):
                    yield item
                if ended:
                    break
        raw_chunks = await asyncio.to_thread(handle.finish, text_delta)
        async for item in self._yield_sliced_pcm(raw_chunks):
            yield item

    async def abort(self, reason: str = "barge_in") -> dict[str, Any]:
        self._aborted = True
        self._finished = True
        handle = self._handle
        if handle is None:
            return {"ok": True, "aborted": True, "already_closed": True, "reason": reason}
        return await asyncio.to_thread(handle.abort, reason)

    def abort_sync(self, reason: str = "barge_in") -> dict[str, Any]:
        self._aborted = True
        self._finished = True
        handle = self._handle
        if handle is None:
            return {"ok": True, "aborted": True, "already_closed": True, "reason": reason}
        return handle.abort(reason)


class DualMouthAdapter:
    """Unified Dual-Mouth interface (`moss_realtime` | `h3_32x32`) + OnsetGuard + 24 ms MuteGate + SteerSpeech 8-dial clamp."""

    def __init__(
        self,
        *,
        mode: str = "moss_realtime",
        onset_guard_enabled: bool = True,
        steerspeech_clamp: Optional[SteerSpeechCH3v3DialClamp] = None,
        mute_gate: Optional[NonDestructiveMuteGate] = None,
        h3_cinema_synth_fn: Optional[Callable[[str, dict[str, Any]], Sequence[bytes]]] = None,
        live_mouth_synth_fn: Optional[Callable[[str, dict[str, Any]], Sequence[bytes]]] = None,
        live_mouth_stream_client: Optional[StatefulMouthStreamClient] = None,
        provider_id: Optional[str] = None,
    ) -> None:
        self.mode = normalize_mouth_mode(mode)
        self.onset_guard_enabled = bool(onset_guard_enabled)
        self.onset_guard = OnsetBreathChimeGuard(sr=24_000)
        self.steerspeech_clamp = steerspeech_clamp or SteerSpeechCH3v3DialClamp()
        self.steering_state: dict[str, Any] = self.steerspeech_clamp.clamp_steering_scales_8([0.0] * 8)
        self.mute_gate = mute_gate or NonDestructiveMuteGate(
            gate_ms=DEFAULT_MUTE_GATE_MS,
            sample_rate=24_000,
        )
        self._h3_cinema_synth_fn = h3_cinema_synth_fn
        self._live_mouth_synth_fn = live_mouth_synth_fn
        self._live_mouth_stream_client = live_mouth_stream_client
        has_live = (live_mouth_stream_client is not None) or (live_mouth_synth_fn is not None)
        self.provider_id = str(
            provider_id
            or ("chimera-live-mouth" if has_live else f"simulated-{self.mode}")
        )

    @property
    def execution_mode(self) -> str:
        """Honest mouth execution mode: `'live_neural'` ONLY when backed by a real live neural synthesizer."""
        if self._live_mouth_stream_client is not None or self._live_mouth_synth_fn is not None:
            return "live_neural"
        return "simulated"

    @property
    def supports_stateful_stream(self) -> bool:
        """True when backed by a live `StatefulMouthStreamClient` (with automatic fallback if sidecar is older)."""
        return self._live_mouth_stream_client is not None

    @property
    def streaming_protocol(self) -> str:
        if self._live_mouth_stream_client is not None:
            if self._live_mouth_stream_client.stream_supported is False:
                return "stateless_speak_fallback"
            return "stateful_stream"
        if self._live_mouth_synth_fn is not None:
            return "stateless_speak"
        return "simulated"

    def open_turn_stream(
        self,
        *,
        chunk_delay_s: float = 0.005,
        style_cue: Optional[str] = None,
    ) -> DualMouthTurnStream:
        """Open a single continuous stateful streaming turn handle for `DirectAudioSkydiveSession`."""
        return DualMouthTurnStream(self, chunk_delay_s=chunk_delay_s, style_cue=style_cue)

    @property
    def is_synthetic(self) -> bool:
        return self.execution_mode != "live_neural"

    def select_mode(self, mode: str) -> str:
        self.mode = normalize_mouth_mode(mode)
        return self.mode

    def update_dials(self, scales: Sequence[float] | Mapping[str, float]) -> dict[str, Any]:
        self.steering_state = self.steerspeech_clamp.clamp_steering_scales_8(scales)
        return dict(self.steering_state)

    def set_reflex_state(self, state: str) -> bool:
        """Engage/release the `24 ms` non-destructive mute gate on `<BACKCHANNEL>` / `<IDLE>`."""
        return self.mute_gate.set_reflex_state(state)

    async def stream_speech_chunks(
        self,
        text: str,
        *,
        chunk_delay_s: float = 0.005,
    ):
        """Async generator yielding `(pcm16_24k_bytes, meta)` chunks; cleanly cancellable on barge-in."""
        spoken = normalize_for_speech(text) or "Ready."
        if self._live_mouth_synth_fn is not None:
            eff_scales = list(self.steering_state["effective_scales"])
            scales_map = {
                axis: float(val)
                for axis, val in zip(STEERSPEECH_DIAL_AXES, eff_scales)
            }
            raw_chunks = await asyncio.to_thread(
                self._live_mouth_synth_fn,
                spoken,
                {
                    "mouth_mode": self.mode,
                    "steering_scales": eff_scales,
                    "steering_scales_map": scales_map,
                },
            )
            # Slice multi-second buffers into ~160 ms (7680 B @ 24 kHz mono PCM16) sub-chunks for fast barge-in
            max_chunk_bytes = 7_680
            sub_idx = 0
            for ch in raw_chunks:
                raw_b = bytes(ch)
                if not raw_b:
                    continue
                usable = len(raw_b) - (len(raw_b) % 2)
                for off in range(0, usable, max_chunk_bytes):
                    piece = raw_b[off : off + max_chunk_bytes]
                    if chunk_delay_s > 0:
                        await asyncio.sleep(chunk_delay_s)
                    gated_pcm, gate_meta = self.mute_gate.process_pcm16(piece)
                    yield gated_pcm, {
                        "mouth_mode": self.mode,
                        "mouth_execution_mode": "live_neural",
                        "synthetic_audio": False,
                        "provider_id": self.provider_id,
                        "chunk_idx": sub_idx,
                        "sample_rate": 24_000,
                        "mute_gate": gate_meta,
                    }
                    sub_idx += 1
            return

        if self.mode == "h3_32x32":
            if self._h3_cinema_synth_fn is not None:
                raw_chunks = self._h3_cinema_synth_fn(
                    spoken,
                    {
                        "mouth_mode": "h3_32x32",
                        "steering_scales": list(self.steering_state["effective_scales"]),
                    },
                )
                for idx, ch in enumerate(raw_chunks):
                    await asyncio.sleep(chunk_delay_s)
                    gated_pcm, gate_meta = self.mute_gate.process_pcm16(bytes(ch))
                    yield gated_pcm, {
                        "mouth_mode": "h3_32x32",
                        "mouth_execution_mode": "simulated",
                        "synthetic_audio": True,
                        "provider_id": self.provider_id,
                        "chunk_idx": idx,
                        "sample_rate": 24_000,
                        "mute_gate": gate_meta,
                    }
                return
            # Deterministic H3 32x32 cinema mouth synthetic chunks (480 ms / 3 chunks)
            for idx in range(3):
                await asyncio.sleep(chunk_delay_s)
                floats = _synth_24k_voiced_chunk(3840, f0_hz=172.0, phase_offset=idx * 3840)
                gated_pcm, gate_meta = self.mute_gate.process_pcm16(_float_samples_to_pcm16_bytes(floats))
                yield gated_pcm, {
                    "mouth_mode": "h3_32x32",
                    "mouth_execution_mode": "simulated",
                    "synthetic_audio": True,
                    "provider_id": self.provider_id,
                    "chunk_idx": idx,
                    "sample_rate": 24_000,
                    "cinema_audio_kv": True,
                    "mute_gate": gate_meta,
                }
            return

        # Default: MOSS-TTS-Realtime StatefulCausalStreamDecoder + OnsetBreathChimeGuard + 24 ms MuteGate
        self.onset_guard.reset()
        # 3 chunks x 160 ms (3840 samples @ 24 kHz)
        for idx in range(3):
            await asyncio.sleep(chunk_delay_s)
            floats = _synth_24k_voiced_chunk(3840, f0_hz=190.0, phase_offset=idx * 3840)
            if self.onset_guard_enabled:
                emitted, should_abort = self.onset_guard.push_chunk(floats)
                if should_abort or emitted is None or len(emitted) == 0:
                    continue
                pcm = _float_samples_to_pcm16_bytes(emitted)
            else:
                pcm = _float_samples_to_pcm16_bytes(floats)
            gated_pcm, gate_meta = self.mute_gate.process_pcm16(pcm)
            yield gated_pcm, {
                "mouth_mode": "moss_realtime",
                "mouth_execution_mode": "simulated",
                "synthetic_audio": True,
                "provider_id": self.provider_id,
                "chunk_idx": idx,
                "sample_rate": 24_000,
                "onset_guard_unlocked": self.onset_guard.unlocked,
                "steering_scales": list(self.steering_state["effective_scales"]),
                "mute_gate": gate_meta,
            }

    def status(self) -> dict[str, Any]:
        return {
            "mouth_mode": self.mode,
            "execution_mode": self.execution_mode,
            "streaming_protocol": self.streaming_protocol,
            "stateful_stream_supported": bool(
                self._live_mouth_stream_client is not None
                and self._live_mouth_stream_client.stream_supported is not False
            ),
            "synthetic_audio": self.is_synthetic,
            "provider_id": self.provider_id,
            "onset_guard_enabled": self.onset_guard_enabled,
            "steering": dict(self.steering_state),
            "mute_gate": self.mute_gate.status(),
        }


# ---------------------------------------------------------------------------
# Chimera-Skydive 4-Channel Non-Blocking Async Session (`listen/think/tool_exec/speak`)
# ---------------------------------------------------------------------------


@dataclass
class AsyncToolRequest:
    tool_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    safe_on_barge_in: bool = True
    submitted_at_s: float = field(default_factory=time.time)


# What the brain can be asked about a kept recording. The first is the line the ear was trained and tested with.
RECORDING_PROMPTS = {
    "verbatim": "Repeat the spoken sentence verbatim.",
    "describe": "Describe the sound in this recording.",
    # Without the first part he tends to answer what was said in the recording instead of the question.
    "ask": "Question about the audio clip you just heard (do not answer the clip itself): {question}",
}
RECORDING_MESSAGES = ("examine", "decode", "examine_raw")
KEPT_RECORDINGS = 12


class RecordingShelf:
    """The last few recordings of each voice session, in memory, readable only with that session's key.

    They outlive the socket, because the page closes it when you leave voice mode and reads the chat afterwards.
    """

    def __init__(self, *, turns: int = KEPT_RECORDINGS, sessions: int = 8) -> None:
        self.turns = int(turns)
        self.sessions = int(sessions)
        self._lock = threading.Lock()
        self._held: OrderedDict[str, tuple[str, OrderedDict[int, dict[str, Any]]]] = OrderedDict()

    def add(self, session_id: str, key: str, turn_id: int, record: dict[str, Any]) -> None:
        with self._lock:
            held = self._held.get(session_id)
            if held is None or held[0] != key:
                held = self._held[session_id] = (key, OrderedDict())
            self._held.move_to_end(session_id)
            held[1][int(turn_id)] = record
            while len(held[1]) > self.turns:
                held[1].popitem(last=False)
            while len(self._held) > self.sessions:
                self._held.popitem(last=False)

    def get(self, session_id: Any, key: Any, turn_id: Any) -> Optional[dict[str, Any]]:
        with self._lock:
            held = self._held.get(str(session_id or ""))
            if held is None or not secrets.compare_digest(held[0].encode(), str(key or "").encode()):
                return None
            try:
                return held[1].get(int(turn_id))
            except (TypeError, ValueError):
                return None


def _voiced_span(samples: Sequence[int], rate: int) -> tuple[float, float]:
    """Where the sound is, in seconds. The ear trims quiet ends the same way (about 220 ms kept each side)."""
    total = len(samples) / float(rate)
    win = rate // 50
    levels = [
        math.sqrt(sum(v * v for v in samples[i : i + win]) / win) / 32768.0
        for i in range(0, len(samples) - win + 1, win)
    ]
    if len(samples) <= int(0.45 * rate) or len(levels) < 4:
        return 0.0, total
    floor = max(0.008, 0.12 * max(levels))
    active = [i for i, v in enumerate(levels) if v >= floor]
    if not active:
        return 0.0, total
    return max(0, active[0] - 11) * 0.02, min(len(levels), active[-1] + 12) * 0.02


def describe_recording_slots(record: Mapping[str, Any], seen: Mapping[str, Any], *, rate: int = 16_000) -> dict[str, Any]:
    """Join the ear's per-slot X-ray with what the brain was given and with the sound itself.

    Times are approximate: speech slots are spread evenly over the voiced part. Loudness comes from the sound.
    """
    heard = record["payload"]
    tokens = [t for t in (seen.get("xray_tokens") or []) if isinstance(t, Mapping)]
    width = int(heard.get("hidden_size") or 0) * 2
    heard_n = int(heard.get("num_tokens") or 0)
    # The brain may be given the recording without the 8 prosody slots that follow the start marker.
    stripped = len(tokens) - heard_n == 8
    same = False
    try:
        again = base64.b64decode(str(seen.get("precomputed_embeddings_b64") or ""))
        if stripped:
            again = again[:width] + again[9 * width :]
        same = bool(again) and again == base64.b64decode(str(heard.get("precomputed_embeddings_b64") or ""))
    except ValueError:
        pass

    samples = array("h", record["pcm16"][: len(record["pcm16"]) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    start, end = _voiced_span(samples, rate)
    speech = [i for i, t in enumerate(tokens) if t.get("slot_type") in ("speech", "pause")]
    step = (end - start) / len(speech) if speech else 0.0
    slots = []
    for i, tok in enumerate(tokens):
        slot: dict[str, Any] = {
            "idx": int(tok.get("idx", i)),
            "slot_type": str(tok.get("slot_type") or "speech"),
            "label": str(tok.get("label") or ""),
            "heard": not (stripped and 1 <= i <= 8),
            "time_s": None,
            "loudness_dbfs": None,
            "neighbors": [
                {"token": str(n.get("token", "")), "cosine": n.get("cosine")}
                for n in list(tok.get("top_neighbors") or [])[:5]
            ],
        }
        if i in speech and step > 0:
            at = start + speech.index(i) * step
            piece = samples[int(at * rate) : int((at + step) * rate)]
            level = math.sqrt(sum(v * v for v in piece) / len(piece)) / 32768.0 if piece else 0.0
            slot["time_s"] = round(at, 2)
            slot["loudness_dbfs"] = round(20.0 * math.log10(level + 1e-6), 1)
        slots.append(slot)
    meta = seen.get("xray_meta") if isinstance(seen.get("xray_meta"), Mapping) else {}
    return {
        "slots": slots,
        "vocab_loaded": bool(meta.get("vocab_loaded")),
        "same_as_heard": same,
        "facts": {
            "num_tokens": heard_n,
            "ear_tokens": len(tokens) or heard_n,
            "hidden_size": width // 2,
            "dtype": "bfloat16",
            "bytes": heard_n * width,
            "seconds": round(len(samples) / float(rate), 2),
            "speech_slots_per_s": round(1.0 / step, 2) if step > 0 else None,
            "ear_rate_hz": seen.get("effective_hz"),
            "hash": str(heard.get("hash_feature_digest") or "")[:16],
        },
    }


class DirectAudioSkydiveSession:
    """4-Channel Non-Blocking Async Session (`listen` / `think` / `tool_exec` / `speak`).

    Guarantees:
      1. `20 ms` atomic PCM16 WebSocket frames accumulated dynamically via `FrameTickAccumulator`
         according to the active organ's `config.json` `tick_ms`.
      2. Shape-agnostic `PlatoEar` projection (`v3`/`v4`/`v5`/custom `config.json`).
      3. Strict `async with` + `try/finally` `/dev/shm/kvdeck_platoear_*` cleanup even on
         `asyncio.CancelledError` or abrupt client disconnect (`0` leaked segments!).
      4. `PreTurnSnapshotHandle` captured BEFORE assistant reply streaming; `<BARGE_IN>` cancels
         `think` + `speak` cleanly, restores KV + all 30 GDN recurrent layers via
         `RetconRollbackManager`, preserves safe background tools, and opens a fresh user turn.
      5. Independent `tool_exec` async queue never blocks `listen` / `Duplex-JEPA` ticks and
         delivers completed tool results cleanly on the next turn boundary.
    """

    def __init__(
        self,
        *,
        session_id: Optional[str] = None,
        ear_bridge: Optional[PluggableEarBridge] = None,
        reflex_hook: Optional[DuplexJepaReflexHook] = None,
        flare_client: Optional[FlareAudioEmbedsClient] = None,
        shm_writer: Optional[ShmBf16AudioSpanWriter] = None,
        rollback_manager: Optional[RetconRollbackManager] = None,
        mouth_adapter: Optional[DualMouthAdapter] = None,
        brick_guard: Optional[FailClosedBrickMountGuard] = None,
        detached_sad_gate: bool = DEFAULT_DETACHED_SAD_GATE_ENABLED,
        include_xray: bool = False,
        send_json_fn: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
        send_bytes_fn: Optional[Callable[[bytes], Awaitable[None]]] = None,
        brain_turn_fn: Optional[Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
        greeting_llm_fn: Optional[Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = None,
        default_greeting_mode: str = DEFAULT_VOICE_GREETING_MODE,
        default_greeting_text: str = DEFAULT_VOICE_GREETING_TEXT,
        tool_runner_fn: Optional[Callable[[AsyncToolRequest], Awaitable[dict[str, Any]]]] = None,
        provider_descriptors: Optional[Mapping[str, Any]] = None,
        execution_mode: Optional[str] = None,
        ear_mode: Optional[str] = None,
        reflex_mode: Optional[str] = None,
        brain_mode: Optional[str] = None,
        tool_mode: Optional[str] = None,
        audit_dir: Optional[str | Path] = None,
        max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
        chunk_delay_s: float = 0.005,
        strict_atomic_ws_frames: bool = False,
        recording_fn: Optional[Callable[[dict[str, Any]], Awaitable[str]]] = None,
        recording_shelf: Optional[RecordingShelf] = None,
    ) -> None:
        validate_standing_max_tokens(max_tokens)
        self.session_id = str(session_id or f"skydive_{uuid.uuid4().hex[:10]}")
        self.max_tokens = int(max_tokens)
        self.chunk_delay_s = float(chunk_delay_s)
        self.include_xray = bool(include_xray)

        self.ear_bridge = ear_bridge or PluggableEarBridge(
            version=DEFAULT_EAR_BRIDGE_VERSION,
            detached_sad_gate=bool(detached_sad_gate),
            include_xray=self.include_xray,
        )
        if ear_bridge is not None and detached_sad_gate is not None:
            self.ear_bridge.detached_sad_gate = bool(detached_sad_gate)
        if ear_bridge is not None:
            self.ear_bridge.include_xray = self.include_xray
        self.reflex_hook = reflex_hook or DuplexJepaReflexHook(version=DEFAULT_DUPLEX_JEPA_VERSION)
        self.brick_guard = brick_guard or FailClosedBrickMountGuard()
        self.shm_writer = shm_writer or ShmBf16AudioSpanWriter(
            prefix=FLARE_AUDIO_SHM_PREFIX,
            session_id=self.session_id,
            expected_hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        )
        self.flare_client = flare_client or FlareAudioEmbedsClient(
            base_url=DEFAULT_FLARE_AUDIO_URL,
            model=DEFAULT_FLARE_BRAIN_MODEL,
            max_tokens=self.max_tokens,
            audit_dir=audit_dir,
            shm_writer=self.shm_writer,
            ear_bridge_version=self.ear_bridge.active_version,
            duplex_jepa_version=self.reflex_hook.version,
        )
        self.rollback_manager = rollback_manager or RetconRollbackManager(
            retconshear_ledger=self.reflex_hook.retconshear,
        )
        self.mouth = mouth_adapter or DualMouthAdapter(mode="moss_realtime")
        self.accumulator = FrameTickAccumulator(
            tick_ms=self.reflex_hook.tick_ms,
            atomic_frame_ms=ATOMIC_WS_FRAME_MS,
            sample_rate=ATOMIC_WS_SAMPLE_RATE,
            strict_atomic_input=strict_atomic_ws_frames,
        )

        self._send_json_fn = send_json_fn
        self._send_bytes_fn = send_bytes_fn
        self._brain_turn_fn = brain_turn_fn
        self._greeting_llm_fn = greeting_llm_fn
        self.default_greeting_mode = normalize_voice_greeting_mode(default_greeting_mode)
        self.default_greeting_text = str(default_greeting_text or DEFAULT_VOICE_GREETING_TEXT).strip()[:240] or DEFAULT_VOICE_GREETING_TEXT
        self._tool_runner_fn = tool_runner_fn

        # Codex Astra P0.8: explicit per-organ execution modes & fail-closed live_neural verification
        self.provider_descriptors: dict[str, dict[str, Any]] = {
            str(k): (v.to_dict() if hasattr(v, "to_dict") else dict(v))
            for k, v in (provider_descriptors or {}).items()
            if isinstance(v, Mapping) or hasattr(v, "to_dict")
        }
        eff_ear_mode = (
            str(ear_mode).strip().lower()
            if ear_mode
            else ("live_neural" if bool(getattr(self.ear_bridge, "ear_http_url", None)) else "simulated")
        )
        eff_reflex_mode = str(reflex_mode).strip().lower() if reflex_mode else "simulated"
        if self._brain_turn_fn is None:
            eff_brain_mode = "stub"
        elif brain_mode:
            eff_brain_mode = str(brain_mode).strip().lower()
        else:
            eff_brain_mode = "simulated"
        eff_mouth_mode = self.mouth.execution_mode
        eff_tool_mode = (
            str(tool_mode).strip().lower()
            if tool_mode
            else ("live" if self._tool_runner_fn is not None else "stub")
        )
        self.per_organ_modes: dict[str, str] = {
            "ear": eff_ear_mode,
            "reflex": eff_reflex_mode,
            "brain": eff_brain_mode,
            "memory": "native_verified" if self.rollback_manager.native_endpoint_configured else "simulated",
            "mouth": eff_mouth_mode,
            "tools": eff_tool_mode,
        }
        # NEVER allow an override or stub/synthetic organ to claim `live_neural`!
        all_neural_live = (
            eff_ear_mode == "live_neural"
            and eff_brain_mode == "live_neural"
            and eff_mouth_mode == "live_neural"
        )
        if all_neural_live:
            computed_exec_mode = "live_neural"
        elif eff_brain_mode == "stub":
            computed_exec_mode = "stub"
        else:
            computed_exec_mode = "simulated"
        if execution_mode in ("simulated", "stub") and computed_exec_mode == "live_neural":
            # Caller may narrow down to simulated/stub, NEVER escalate up to live_neural!
            computed_exec_mode = str(execution_mode)
        self.execution_mode: str = computed_exec_mode
        self.live_neural_verified: bool = self.execution_mode == "live_neural"

        # 4-channel state
        self._utterance_pcm = bytearray()
        self._pre_roll_pcm: deque[bytes] = deque(maxlen=15)  # 300 ms @ 20 ms ticks
        self._reflex_block = bytearray()  # sound waiting for the next listening check
        self._playing_until: float = 0.0  # when the sound already sent will have finished playing
        self._first_sound_at: Optional[float] = None
        self._take: Optional[dict[str, Any]] = None  # the reply being recorded, when recording is on
        self._thinking_ahead_pcm: Optional[bytes] = None  # recording of a turn started at a pause
        self._conversation: deque[dict[str, Any]] = deque(maxlen=MAX_REMEMBERED_TURNS)
        self._capturing_speech: bool = False
        self._capture_silence_ticks: int = 0
        self._ptt_active: bool = False
        self._turn_counter: int = 0
        self._epoch: int = 0
        self._is_speaking: bool = False
        self._closed: bool = False
        self._active_turn_task: Optional[asyncio.Task[Any]] = None
        self._active_snapshot: Optional[PreTurnSnapshotHandle] = None
        self._in_flight_reply_text: str = ""
        self._in_flight_gen_tokens: list[int] = []
        self._in_flight_audio_emitted_s: float = 0.0
        self._last_duplex_decision: Optional[DuplexJepaReflexDecision] = None

        # Independent async tool_exec channel
        self._tool_queue: asyncio.Queue[Optional[AsyncToolRequest]] = asyncio.Queue()
        self._tool_worker_task: Optional[asyncio.Task[Any]] = None
        self._in_flight_tools: dict[str, AsyncToolRequest] = {}
        self._completed_tool_results: deque[dict[str, Any]] = deque()
        self._delivered_tool_results: list[dict[str, Any]] = []

        # Kept recordings: asking the brain about them runs beside the turns, never in their way
        self._recording_fn = recording_fn
        self.recording_shelf = recording_shelf or RecordingShelf()
        self._recording_key = secrets.token_urlsafe(24)
        self._recording_tasks: dict[asyncio.Task[Any], threading.Event] = {}

        # Event logs for telemetry & testing
        self.emitted_json_events: list[dict[str, Any]] = []
        self.emitted_audio_chunks: list[bytes] = []
        self.turn_history: list[dict[str, Any]] = []

    def build_provider_receipt(
        self,
        *,
        turn_id: Optional[int] = None,
        audio_num_tokens: Optional[int] = None,
        audio_hidden_size: Optional[int] = None,
        snapshot_id: Optional[str] = None,
        mouth_chunks_emitted: int = 0,
        tools_delivered: int = 0,
        tools_dispatched: int = 0,
        brain_meta: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Build a structured, honest end-to-end provider receipt for this session or turn."""
        bmeta = dict(brain_meta or {})
        scripted_brain = bool(self._brain_turn_fn is None or bmeta.get("scripted_fallback", False))
        brain_mode = "stub" if scripted_brain else str(bmeta.get("brain_mode") or self.per_organ_modes["brain"])
        mouth_mode = self.mouth.execution_mode
        ear_mode = self.per_organ_modes["ear"]
        all_live = (
            ear_mode == "live_neural"
            and brain_mode == "live_neural"
            and mouth_mode == "live_neural"
            and not scripted_brain
            and not self.mouth.is_synthetic
        )
        eff_exec_mode = "live_neural" if all_live else ("stub" if scripted_brain else "simulated")

        def _pid(role: str, fallback: str) -> str:
            desc = self.provider_descriptors.get(role)
            if isinstance(desc, Mapping) and desc.get("provider_id"):
                return str(desc["provider_id"])
            return fallback

        return {
            "schema": "kvdeck.chimera.provider_receipt.v1",
            "session_id": self.session_id,
            "turn_id": turn_id,
            "epoch": self._epoch,
            "execution_mode": eff_exec_mode,
            "live_neural_verified": bool(all_live),
            "per_organ_modes": {
                **self.per_organ_modes,
                "brain": brain_mode,
                "mouth": mouth_mode,
            },
            "providers": {
                "ear": {
                    "provider_id": _pid("ear", f"platoear-{self.ear_bridge.active_version}"),
                    "mode": ear_mode,
                    "ear_version": self.ear_bridge.active_version,
                    "num_tokens": audio_num_tokens,
                    "hidden_size": audio_hidden_size,
                    "descriptor": self.provider_descriptors.get("ear"),
                },
                "reflex": {
                    "provider_id": _pid("reflex", f"duplex-jepa-{self.reflex_hook.version}"),
                    "mode": self.per_organ_modes["reflex"],
                    "duplex_version": self.reflex_hook.version,
                    "tick_ms": self.accumulator.tick_ms,
                    "descriptor": self.provider_descriptors.get("reflex"),
                },
                "brain": {
                    "provider_id": str(bmeta.get("provider_id") or _pid("brain", "chimera-brain-stub")),
                    "mode": brain_mode,
                    "max_tokens": self.max_tokens,
                    "scripted_fallback": scripted_brain,
                    "descriptor": self.provider_descriptors.get("brain"),
                },
                "mouth": {
                    "provider_id": _pid("mouth", self.mouth.provider_id),
                    "mode": mouth_mode,
                    "mouth_mode": self.mouth.mode,
                    "synthetic_audio": self.mouth.is_synthetic,
                    "chunks_emitted": int(mouth_chunks_emitted),
                    "descriptor": self.provider_descriptors.get("mouth"),
                },
                "memory": {
                    "provider_id": _pid("memory", "kvcore-retconshear-b10"),
                    "mode": self.rollback_manager.status()["rollback_mode"],
                    "native_rollback_configured": self.rollback_manager.native_endpoint_configured,
                    "snapshot_id": snapshot_id,
                    "descriptor": self.provider_descriptors.get("memory"),
                },
                "tools": {
                    "provider_id": "studio-kernel-tools" if self._tool_runner_fn is not None else "echo-tool-stub",
                    "mode": self.per_organ_modes["tools"],
                    "tools_delivered": int(tools_delivered),
                    "tools_dispatched": int(tools_dispatched),
                },
            },
            "anti_cheat_receipt": build_direct_audio_anti_cheat_receipt(
                audio_embeds_via_flare_arena=True,
                caller_transcript_passed_to_llm=False,
                asr_calls=0,
                ear_bridge_version=self.ear_bridge.active_version,
                duplex_jepa_version=self.reflex_hook.version,
            ),
        }

    def build_session_ready_payload(self) -> dict[str, Any]:
        """Build the initial `session_ready` control payload including honest execution mode & descriptors."""
        return {
            "type": "session_ready",
            "session_id": self.session_id,
            "epoch": self._epoch,
            "execution_mode": self.execution_mode,
            "live_neural_verified": self.live_neural_verified,
            "direct_audio_brain_ready": bool(
                self.per_organ_modes.get("ear") == "live_neural"
                and self.per_organ_modes.get("brain") == "live_neural"
            ),
            "mouth_ready": bool(self.mouth.execution_mode == "live_neural"),
            "include_xray": bool(self.include_xray),
            "record_takes": voice_takes.recording_on(),
            "accepts_playback_left": True,
            "greeting_mode": self.default_greeting_mode,
            "greeting_text": self.default_greeting_text,
            "per_organ_modes": dict(self.per_organ_modes),
            "provider_descriptors": dict(self.provider_descriptors),
            "provider_receipt": self.build_provider_receipt(),
            "atomic_frame_ms": ATOMIC_WS_FRAME_MS,
            "atomic_frame_bytes": ATOMIC_WS_FRAME_BYTES,
            "tick_ms": self.accumulator.tick_ms,
            "ear": self.ear_bridge.status(),
            "sad_gate": self.ear_bridge.sad_gate.status(),
            "reflex": self.reflex_hook.status(),
            "mouth": self.mouth.status(),
            "rollback_manager": self.rollback_manager.status(),
            "brick_mount_guard": self.brick_guard.status(),
        }

    async def start(self) -> None:
        """Start the independent `tool_exec` async background worker."""
        if self._tool_worker_task is None or self._tool_worker_task.done():
            self._tool_worker_task = asyncio.create_task(self._tool_exec_loop(), name=f"tool_exec_{self.session_id}")

    async def _emit_json(self, event: dict[str, Any]) -> None:
        self.emitted_json_events.append(event)
        if len(self.emitted_json_events) > 256:
            del self.emitted_json_events[:-256]
        if self._send_json_fn is not None and not self._closed:
            await self._send_json_fn(event)

    async def _emit_audio_bytes(self, chunk: bytes) -> None:
        self.emitted_audio_chunks.append(chunk)
        if len(self.emitted_audio_chunks) > 256:
            del self.emitted_audio_chunks[:-256]
        if self._send_bytes_fn is not None and not self._closed:
            await self._send_bytes_fn(chunk)

    # ------------------------------------------------------------------
    # Channel 3: Independent `tool_exec` Queue (Non-blocking!)
    # ------------------------------------------------------------------

    async def enqueue_tool_call(
        self,
        tool_name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        tool_id: Optional[str] = None,
        safe_on_barge_in: bool = True,
    ) -> str:
        await self.start()
        tid = str(tool_id or f"tool_{uuid.uuid4().hex[:8]}")
        req = AsyncToolRequest(
            tool_id=tid,
            tool_name=str(tool_name),
            arguments=dict(arguments or {}),
            safe_on_barge_in=bool(safe_on_barge_in),
        )
        self._in_flight_tools[tid] = req
        await self._tool_queue.put(req)
        await self._emit_json(
            {
                "type": "tool_event",
                "status": "queued",
                "tool_id": tid,
                "tool_name": req.tool_name,
                "safe_on_barge_in": req.safe_on_barge_in,
            }
        )
        return tid

    async def _tool_exec_loop(self) -> None:
        while True:
            req = await self._tool_queue.get()
            if req is None:
                self._tool_queue.task_done()
                break
            t0 = time.perf_counter()
            try:
                if self._tool_runner_fn is not None:
                    result = await self._tool_runner_fn(req)
                else:
                    await asyncio.sleep(0.01)
                    result = {"ok": True, "tool_name": req.tool_name, "echo_args": req.arguments}
                # Propagate inner tool failure honestly — never wrap inner failure as outer success!
                inner_ok = True
                inner_err: Optional[str] = None
                inner_code: Optional[str] = None
                if isinstance(result, Mapping):
                    if result.get("ok") is False:
                        inner_ok = False
                        inner_err = str(
                            result.get("error")
                            or result.get("error_code")
                            or result.get("code")
                            or "Inner tool call failed"
                        )
                        if result.get("error_code") or result.get("code"):
                            inner_code = str(result.get("error_code") or result.get("code"))
                    elif result.get("error") and "ok" not in result:
                        inner_ok = False
                        inner_err = str(result.get("error"))
                completed = {
                    "tool_id": req.tool_id,
                    "tool_name": req.tool_name,
                    "ok": inner_ok,
                    "result": result,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "completed_at_s": round(time.time(), 4),
                }
                if not inner_ok:
                    completed["error"] = inner_err or "Inner tool call failed"
                    if inner_code:
                        completed["error_code"] = inner_code
            except asyncio.CancelledError:
                self._in_flight_tools.pop(req.tool_id, None)
                self._tool_queue.task_done()
                raise
            except Exception as exc:
                completed = {
                    "tool_id": req.tool_id,
                    "tool_name": req.tool_name,
                    "ok": False,
                    "error": str(exc),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "completed_at_s": round(time.time(), 4),
                }
            finally:
                self._in_flight_tools.pop(req.tool_id, None)

            completed["safe_on_barge_in"] = req.safe_on_barge_in
            self._completed_tool_results.append(completed)
            await self._emit_json(
                {
                    "type": "tool_event",
                    "status": "completed",
                    "delivery": "queued_for_next_turn_boundary",
                    **completed,
                }
            )
            self._tool_queue.task_done()

    def drain_completed_tool_results(self) -> list[dict[str, Any]]:
        """Collect completed async tool results at a clean turn boundary."""
        drained: list[dict[str, Any]] = []
        while self._completed_tool_results:
            item = self._completed_tool_results.popleft()
            drained.append(item)
            self._delivered_tool_results.append(item)
        return drained

    # ------------------------------------------------------------------
    # Channel 1: `listen` (20 ms Atomic PCM -> Dynamic Tick -> Duplex-JEPA)
    # ------------------------------------------------------------------

    @property
    def is_audible(self) -> bool:
        """True while the listener can still hear him. Sound is sent faster than it plays."""
        return self._is_speaking or time.monotonic() < self._playing_until

    def _save_take(self, _task: Any = None) -> None:
        take, self._take = self._take, None
        if take is None:
            return
        text = self._in_flight_reply_text

        def write() -> None:
            try:
                voice_takes.save_sent(session_id=self.session_id, rate=24_000, text=text, **take)
            except (OSError, ValueError) as exc:
                print(f"[voice takes] not saved: {exc}", flush=True)

        threading.Thread(target=write, name="voice_take", daemon=True).start()

    def _begin_speaking(self) -> None:
        if not self._is_speaking:
            self._is_speaking = True
            self.mouth.mute_gate.reset()

    def _open_voice_stream(self) -> DualMouthTurnStream:
        """The one way he starts speaking. Replies, the greeting and the speaker test all sound the same."""
        return self.mouth.open_turn_stream(chunk_delay_s=self.chunk_delay_s)

    async def _say_line(self, text: str, stale: Callable[[], bool]):
        """Speak a line he did not have to think about, yielding `(pcm, meta)` until `stale()` says stop."""
        if not self.mouth.supports_stateful_stream:  # a voice service that can only speak whole lines
            async for item in self.mouth.stream_speech_chunks(text, chunk_delay_s=self.chunk_delay_s):
                if stale():
                    return
                yield item
            return
        stream = self._open_voice_stream()
        finished = False
        try:
            buffer = IncrementalSpeechDeltaBuffer()
            for piece in [*buffer.push(text), *buffer.flush()]:
                async for item in stream.push_delta(piece):
                    if stale():
                        return
                    yield item
                if stale():
                    return
            async for item in stream.finish():
                if stale():
                    return
                yield item
            finished = True
        finally:
            if not finished:
                await stream.abort(reason="barge_in")

    def _can_take_turn_back(self) -> bool:
        task = self._active_turn_task
        return bool(
            self._thinking_ahead_pcm and self._first_sound_at is None and task is not None and not task.done()
        )

    def _remember(self, payload: Any, reply: str) -> None:
        if isinstance(payload, Mapping) and payload.get("precomputed_embeddings_b64") and str(reply).strip():
            self._conversation.append({"payload": dict(payload), "reply": str(reply).strip()})

    def _recall(self) -> list[dict[str, Any]]:
        """Earlier turns to send along, oldest first, newest kept when they do not all fit."""
        out: list[dict[str, Any]] = []
        room = MAX_REMEMBERED_AUDIO_TOKENS
        for turn in reversed(self._conversation):
            room -= int(turn["payload"].get("num_tokens") or 0)
            if room < 0:
                break
            out.append(turn)
        return out[::-1]

    async def ingest_pcm_frame(
        self,
        pcm16_bytes: bytes,
        *,
        duplex_probs_override: Optional[Mapping[str, float]] = None,
    ) -> list[dict[str, Any]]:
        """Ingest a `20 ms` atomic PCM16 frame (640 B @ 16 kHz mono) into the `listen` channel."""
        ticks = self.accumulator.push_atomic_frame(pcm16_bytes)
        if not ticks:
            return []

        # The live listener is asked once per 80 ms of sound. Asking every 20 ms fell behind real time.
        if self.reflex_hook.reflex_http_url and duplex_probs_override is None and not self._ptt_active:
            for tick_pcm in ticks:
                self._reflex_block.extend(tick_pcm)
            if len(self._reflex_block) < REFLEX_BLOCK_BYTES:
                return []
            ticks = [bytes(self._reflex_block)]
            self._reflex_block.clear()

        decisions_out: list[dict[str, Any]] = []
        for tick_pcm in ticks:
            # Explicit Push-to-Talk: capture every 20 ms frame cleanly in RAM without
            # burning per-tick HTTP reflex calls or letting auto-VAD cut/clear the hold!
            if self._ptt_active:
                self._capturing_speech = True
                self._capture_silence_ticks = 0
                self._utterance_pcm.extend(tick_pcm)
                if len(self._utterance_pcm) > MAX_UTTERANCE_BYTES:
                    del self._utterance_pcm[: len(self._utterance_pcm) - MAX_UTTERANCE_BYTES]
                continue

            sad_dec = self.ear_bridge.evaluate_sad_gate(
                tick_pcm,
                sample_rate=ATOMIC_WS_SAMPLE_RATE,
            )
            if self.reflex_hook.reflex_http_url and duplex_probs_override is None:
                decision = await asyncio.to_thread(
                    self.reflex_hook.evaluate_frame,
                    tick_pcm,
                    is_chimera_speaking=self.is_audible,
                    probs=None,
                )
            else:
                decision = self.reflex_hook.evaluate_frame(
                    tick_pcm,
                    is_chimera_speaking=self.is_audible,
                    probs=duplex_probs_override,
                )
            self._last_duplex_decision = decision

            # Speech-gated 300 ms pre-roll capture: never dump 5-15 s of dead room hum
            # into PlatoEar ahead of the user's actual utterance!
            # In explicit Push-to-Talk (`self._ptt_active`), capture EVERY frame strictly
            # from press -> release and NEVER let auto-VAD clear or cut off the hold!
            if self._ptt_active:
                self._capturing_speech = True
                self._capture_silence_ticks = 0
                self._utterance_pcm.extend(tick_pcm)
                if len(self._utterance_pcm) > MAX_UTTERANCE_BYTES:
                    del self._utterance_pcm[: len(self._utterance_pcm) - MAX_UTTERANCE_BYTES]
            elif duplex_probs_override is not None:
                self._utterance_pcm.extend(tick_pcm)
            elif not self.is_audible:
                if decision.in_speech is not None:
                    live_active = bool(decision.in_speech or decision.sad_confirmed_speech)
                    if live_active:
                        self._capture_silence_ticks = 0
                        if not self._capturing_speech:
                            self._capturing_speech = True
                            self._utterance_pcm.clear()
                            if self._can_take_turn_back():
                                # It was only a pause. Drop the reply being prepared and keep listening.
                                earlier = self._thinking_ahead_pcm or b""
                                await self.handle_barge_in(reason="still_talking")
                                self._utterance_pcm.extend(earlier)
                            for pre_chunk in self._pre_roll_pcm:
                                self._utterance_pcm.extend(pre_chunk)
                            self._pre_roll_pcm.clear()
                        self._utterance_pcm.extend(tick_pcm)
                        if len(self._utterance_pcm) > MAX_UTTERANCE_BYTES:
                            del self._utterance_pcm[: len(self._utterance_pcm) - MAX_UTTERANCE_BYTES]
                    elif decision.should_trigger_brain:
                        # Final endpointing tick right as the ear server resets `in_speech` -> keep buffer for commit!
                        if self._capturing_speech:
                            self._utterance_pcm.extend(tick_pcm)
                    else:
                        # The ear server says not in speech and did NOT commit -> drop stale short noise!
                        self._capturing_speech = False
                        self._capture_silence_ticks = 0
                        self._utterance_pcm.clear()
                        self._pre_roll_pcm.append(tick_pcm)
                else:
                    active_speech = bool(
                        sad_dec.speech_confirmed
                        or (decision.rms >= 0.012 and decision.label not in ("IDLE",))
                    )
                    if active_speech:
                        self._capture_silence_ticks = 0
                        if not self._capturing_speech:
                            self._capturing_speech = True
                            self._utterance_pcm.clear()
                            for pre_chunk in self._pre_roll_pcm:
                                self._utterance_pcm.extend(pre_chunk)
                            self._pre_roll_pcm.clear()
                        self._utterance_pcm.extend(tick_pcm)
                        if len(self._utterance_pcm) > MAX_UTTERANCE_BYTES:
                            del self._utterance_pcm[: len(self._utterance_pcm) - MAX_UTTERANCE_BYTES]
                    elif self._capturing_speech:
                        self._capture_silence_ticks += 1
                        if self._capture_silence_ticks > 75 and not decision.should_trigger_brain:
                            # > 1.5 s continuous silence without commit -> drop stale noise burst
                            self._capturing_speech = False
                            self._capture_silence_ticks = 0
                            self._utterance_pcm.clear()
                            self._pre_roll_pcm.append(tick_pcm)
                        else:
                            self._utterance_pcm.extend(tick_pcm)
                            if len(self._utterance_pcm) > MAX_UTTERANCE_BYTES:
                                del self._utterance_pcm[: len(self._utterance_pcm) - MAX_UTTERANCE_BYTES]
                    else:
                        self._pre_roll_pcm.append(tick_pcm)
            else:
                # He is talking. Keep the last moments, so the first words of an interruption are not lost.
                self._capturing_speech = False
                self._capture_silence_ticks = 0
                self._pre_roll_pcm.append(tick_pcm)
            # Engage 24 ms non-destructive mute gate on <BACKCHANNEL> / <IDLE>, but never on a reply in progress.
            # Those labels are normal while the user listens, and muting on them blanked most of his voice.
            # A real interruption stops the reply through handle_barge_in instead.
            if not self.is_audible:
                self.mouth.set_reflex_state(decision.label)
            dec_dict = decision.to_dict()
            decisions_out.append(dec_dict)

            await self._emit_json(
                {
                    "type": "duplex_telemetry",
                    "session_id": self.session_id,
                    "tick_ms": self.accumulator.tick_ms,
                    "atomic_frame_ms": self.accumulator.atomic_frame_ms,
                    "duplex_version": self.reflex_hook.version,
                    "state": decision.label,
                    "action": decision.action,
                    "duplex_probs": dict(decision.probs),
                    "sad_gate": sad_dec.to_dict(),
                    "mute_gate": self.mouth.mute_gate.status(),
                    "effective_hz": sad_dec.effective_hz,
                    "sad_speech_prob": sad_dec.sad_speech_prob,
                    "is_speaking": self.is_audible,
                    "epoch": self._epoch,
                    "active_shm_spans": self.shm_writer.active_count(session_id=self.session_id),
                    "snapshot_epoch": self.rollback_manager.active_gdn_epoch,
                    "pending_tool_results": len(self._completed_tool_results),
                    "in_flight_tools": len(self._in_flight_tools),
                }
            )

            if decision.should_cancel_mouth and not self._ptt_active:
                await self.handle_barge_in(
                    reason=f"duplex_jepa_{self.reflex_hook.version}_barge_in",
                    barge_probs=decision.probs,
                )
            elif decision.should_trigger_brain and not self.is_audible and not self._ptt_active:
                turn_in_flight = (
                    self._active_turn_task is not None and not self._active_turn_task.done()
                )
                # Guard against reflex re-trigger storms cancelling an in-flight turn or
                # firing on empty/tiny trailing-silence frames (< 160 ms = 5,120 B @ 16 kHz).
                min_bytes = 5120 if duplex_probs_override is None else 0
                if not turn_in_flight and len(self._utterance_pcm) >= min_bytes:
                    await self.commit_utterance()

        return decisions_out

    # ------------------------------------------------------------------
    # Channel 2 (`think`) + Channel 4 (`speak`) Under Pre-Turn GDN Snapshot
    # ------------------------------------------------------------------

    async def commit_utterance(
        self,
        *,
        pcm16_override: Optional[bytes] = None,
        wait_for_completion: bool = False,
        from_ptt: bool = False,
    ) -> Optional[asyncio.Task[Any]]:
        """Launch a non-blocking `think` -> `speak` turn under PreTurnSnapshotHandle protection."""
        await self.start()
        pcm_data = bytes(pcm16_override) if pcm16_override is not None else bytes(self._utterance_pcm)
        self._utterance_pcm.clear()
        self._pre_roll_pcm.clear()
        self._capturing_speech = False
        self._capture_silence_ticks = 0
        if not pcm_data:
            pcm_data = b"\x00\x02" * self.accumulator.tick_samples

        # If a previous turn is still active, wait or cancel cleanly before opening a new one
        if self._active_turn_task is not None and not self._active_turn_task.done():
            await self.handle_barge_in(reason="superseded_by_new_utterance")

        self._turn_counter += 1
        turn_id = self._turn_counter
        self._first_sound_at = None
        self._thinking_ahead_pcm = None if (from_ptt or pcm16_override is not None) else pcm_data
        task = asyncio.create_task(
            self._run_think_and_speak_turn(turn_id=turn_id, pcm16_data=pcm_data, from_ptt=bool(from_ptt)),
            name=f"turn_{self.session_id}_{turn_id}",
        )
        self._active_turn_task = task
        if voice_takes.recording_on():
            task.add_done_callback(self._save_take)
        if wait_for_completion:
            try:
                await task
            except asyncio.CancelledError:
                pass
        return task

    async def _run_think_and_speak_turn(self, *, turn_id: int, pcm16_data: bytes, from_ptt: bool = False) -> dict[str, Any]:
        """Stage BF16 span in `/dev/shm` (`try/finally` unlink!), capture GDN-30 snapshot, stream think/text & TTS."""
        self._in_flight_reply_text = ""
        self._in_flight_gen_tokens = []
        self._in_flight_audio_emitted_s = 0.0
        self._epoch += 1
        turn_epoch = self._epoch
        self.reflex_hook.reset_endpointing()

        # Fail closed immediately when no Direct Neural Audio brain is attached (Hard Rule #8)
        if getattr(self._brain_turn_fn, "is_direct_audio_offline", False):
            offline_msg = {
                "type": "voice_status",
                "ready": False,
                "code": "DIRECT_AUDIO_BRAIN_OFFLINE",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "epoch": turn_epoch,
                "message": (
                    "Mic & AEC3 active locally — live Direct Neural Audio requires "
                    "GPU PlatoEar attached to a Muse Glimmer or Qwen4 model."
                ),
            }
            await self._emit_json(offline_msg)
            return offline_msg

        await self._emit_json(
            {
                "type": "thinking",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "epoch": turn_epoch,
            }
        )

        # Deliver any completed background tool results at this clean turn boundary
        # Reserve results for this turn. Never rerun a tool after an interrupted
        # turn. Only its already-computed safe receipt may be delivered again.
        boundary_tools = list(self._completed_tool_results)
        self._completed_tool_results.clear()
        boundary_committed = False

        cancel_event = threading.Event()
        use_stateful_mouth = self.mouth.supports_stateful_stream
        delta_buffer = IncrementalSpeechDeltaBuffer() if use_stateful_mouth else None
        sentence_chunker = None if use_stateful_mouth else SentenceStreamChunker(min_chars=1)
        tts_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        tts_task: Optional[asyncio.Task[int]] = None
        active_turn_stream: Optional[DualMouthTurnStream] = None
        tts_error: Optional[str] = None
        full_thinking = ""
        full_text = ""
        did_stream_thinking = False
        did_stream_text = False
        sentences_queued = 0
        snap_handle: Optional[PreTurnSnapshotHandle] = None
        turn_xray_tokens: Optional[list[dict[str, Any]]] = None
        turn_xray_meta: Optional[dict[str, Any]] = None
        turn_ctx: dict[str, Any] = {}

        async def _emit_mouth_pcm(pcm_chunk: bytes, meta: Mapping[str, Any]) -> None:
            seconds = (len(pcm_chunk) / 2.0) / 24_000.0
            self._in_flight_audio_emitted_s += seconds
            now = time.monotonic()
            if self._first_sound_at is None:
                self._first_sound_at = now
            self._playing_until = max(now, self._playing_until) + seconds
            if voice_takes.recording_on():
                if self._take is None:
                    handle = active_turn_stream._handle if active_turn_stream is not None else None
                    self._take = {"epoch": turn_epoch, "turn_id": turn_id, "pieces": [], "seed": getattr(handle, "seed", None)}
                self._take["pieces"].append((now, bytes(pcm_chunk)))
            await self._emit_json(
                {
                    "type": "speak_chunk",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "bytes": len(pcm_chunk),
                    **dict(meta),
                }
            )
            await self._emit_audio_bytes(pcm_chunk)

        async def _tts_consumer() -> int:
            nonlocal tts_error, active_turn_stream
            emitted = 0
            try:
                if use_stateful_mouth:
                    active_turn_stream = self._open_voice_stream()
                    while True:
                        piece = await tts_queue.get()
                        if piece is None:
                            break
                        if turn_epoch != self._epoch or cancel_event.is_set():
                            await active_turn_stream.abort(reason="barge_in")
                            break
                        if not str(piece).strip():
                            continue
                        self._begin_speaking()
                        async for pcm_chunk, meta in active_turn_stream.push_delta(str(piece)):
                            if turn_epoch != self._epoch or cancel_event.is_set():
                                await active_turn_stream.abort(reason="barge_in")
                                break
                            emitted += 1
                            await _emit_mouth_pcm(pcm_chunk, meta)
                    if turn_epoch == self._epoch and not cancel_event.is_set():
                        self._begin_speaking()
                        async for pcm_chunk, meta in active_turn_stream.finish():
                            if turn_epoch != self._epoch or cancel_event.is_set():
                                await active_turn_stream.abort(reason="barge_in")
                                break
                            emitted += 1
                            await _emit_mouth_pcm(pcm_chunk, meta)
                    else:
                        await active_turn_stream.abort(reason="barge_in")
                else:
                    while True:
                        sent = await tts_queue.get()
                        if sent is None:
                            break
                        if turn_epoch != self._epoch or cancel_event.is_set():
                            break
                        clean_sent = str(sent).strip()
                        if not clean_sent:
                            continue
                        self._begin_speaking()
                        async for pcm_chunk, meta in self.mouth.stream_speech_chunks(
                            clean_sent,
                            chunk_delay_s=self.chunk_delay_s,
                        ):
                            if turn_epoch != self._epoch or cancel_event.is_set():
                                break
                            emitted += 1
                            await _emit_mouth_pcm(pcm_chunk, meta)
            except asyncio.CancelledError:
                if active_turn_stream is not None:
                    try:
                        await active_turn_stream.abort(reason="barge_in_cancelled")
                    except Exception:
                        pass
                raise
            except Exception as exc:
                tts_error = str(exc)
                if active_turn_stream is not None:
                    try:
                        await active_turn_stream.abort(reason="tts_error")
                    except Exception:
                        pass
            finally:
                self._is_speaking = False
            return emitted

        def _is_no_reply(txt: str) -> bool:
            s = str(txt or "").strip().strip("`\"'.").strip()
            return s.upper() in ("[NO_REPLY]", "NO_REPLY", "<NO_REPLY>")

        def _enqueue_speech_piece(piece: str) -> None:
            nonlocal tts_task, sentences_queued
            raw_piece = str(piece or "")
            if not raw_piece.strip() or _is_no_reply(raw_piece) or turn_epoch != self._epoch or cancel_event.is_set():
                return
            if tts_task is None:
                tts_task = asyncio.create_task(
                    _tts_consumer(),
                    name=f"tts_{self.session_id}_{turn_id}",
                )
            sentences_queued += 1
            tts_queue.put_nowait(raw_piece if use_stateful_mouth else raw_piece.strip())

        def _push_text_to_mouth(text_delta: str) -> None:
            if delta_buffer is not None:
                for piece in delta_buffer.push(str(text_delta)):
                    _enqueue_speech_piece(piece)
            elif sentence_chunker is not None:
                for sent in sentence_chunker.push(str(text_delta)):
                    _enqueue_speech_piece(sent)

        def _flush_text_to_mouth() -> None:
            if delta_buffer is not None:
                for tail in delta_buffer.flush():
                    _enqueue_speech_piece(tail)
            elif sentence_chunker is not None:
                for tail_sent in sentence_chunker.flush():
                    _enqueue_speech_piece(tail_sent)

        async def _on_thinking_delta(delta: str) -> None:
            nonlocal full_thinking, did_stream_thinking
            if not delta or turn_epoch != self._epoch or cancel_event.is_set():
                return
            did_stream_thinking = True
            full_thinking += str(delta)
            await self._emit_json(
                {
                    "type": "brain_thinking_delta",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "delta": str(delta),
                    "full_thinking": full_thinking,
                }
            )

        async def _on_text_delta(delta: str) -> None:
            nonlocal full_text, did_stream_text
            if not delta or turn_epoch != self._epoch or cancel_event.is_set():
                return
            did_stream_text = True
            full_text += str(delta)
            self._in_flight_reply_text = full_text
            await self._emit_json(
                {
                    "type": "brain_text_delta",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "delta": str(delta),
                    "full_text": full_text,
                }
            )
            _push_text_to_mouth(str(delta))

        async def _cancel_tts(reason: str = "barge_in") -> None:
            nonlocal tts_task
            cancel_event.set()
            if active_turn_stream is not None:
                try:
                    await active_turn_stream.abort(reason=reason)
                except Exception:
                    pass
            if tts_task is not None:
                if not tts_task.done():
                    tts_task.cancel()
                    try:
                        await tts_task
                    except (asyncio.CancelledError, Exception):
                        pass
                tts_task = None
            self._is_speaking = False

        try:
            # 0. Save single rolling owner-only last-utterance WAV for Ritual #6 ears inspection
            if self.live_neural_verified and len(pcm16_data) >= 3200 and os.environ.get("KVLINK_SAVE_LAST_VOICE_WAV", "1") != "0":
                try:
                    import wave as _wave
                    wav_dir = Path(os.path.expanduser("~/.local/state/kvlink"))
                    wav_dir.mkdir(parents=True, exist_ok=True)
                    wav_path = wav_dir / "last_voice_turn_raw.wav"
                    tmp_path = wav_dir / "last_voice_turn_raw.wav.tmp"
                    with _wave.open(str(tmp_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(ATOMIC_WS_SAMPLE_RATE)
                        wf.writeframes(pcm16_data)
                    os.chmod(tmp_path, 0o600)
                    os.replace(tmp_path, wav_path)
                except Exception:
                    pass

            # 1. Project audio via active shape-agnostic PlatoEar cartridge
            bf16_bytes, num_tokens, hidden_size = await asyncio.to_thread(
                self.ear_bridge.project_pcm16_to_bf16,
                pcm16_data,
                sample_rate=ATOMIC_WS_SAMPLE_RATE,
                include_xray=self.include_xray,
            )
            precomputed_payload = (
                dict(self.ear_bridge.last_precomputed_payload)
                if isinstance(self.ear_bridge.last_precomputed_payload, Mapping)
                else None
            )
            if (
                self.include_xray
                and isinstance(precomputed_payload, Mapping)
                and isinstance(precomputed_payload.get("xray_tokens"), list)
            ):
                turn_xray_tokens = list(precomputed_payload["xray_tokens"])
                turn_xray_meta = (
                    dict(precomputed_payload.get("xray_meta") or {})
                    if isinstance(precomputed_payload.get("xray_meta"), Mapping)
                    else {}
                )
                await self._emit_json(
                    {
                        "type": "ear_xray",
                        "session_id": self.session_id,
                        "turn_id": turn_id,
                        "epoch": turn_epoch,
                        "ear_version": self.ear_bridge.active_version,
                        "num_tokens": num_tokens,
                        "hidden_size": hidden_size,
                        "effective_hz": precomputed_payload.get("effective_hz"),
                        "xray_tokens": turn_xray_tokens,
                        "xray_meta": turn_xray_meta,
                    }
                )

            # 2. Capture pre-turn CoW KV + 30-layer GDN recurrent-state snapshot BEFORE assistant reply!
            snap_handle = self.rollback_manager.capture_pre_turn_snapshot(
                session_id=self.session_id,
                turn_id=turn_id,
            )
            self._active_snapshot = snap_handle
            await self._emit_json(
                {
                    "type": "snapshot_status",
                    "event": "pre_turn_snapshot_captured",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "snapshot": snap_handle.to_dict(),
                    "tool_results_delivered": boundary_tools,
                }
            )

            # 3. Stage BF16 audio span under strict `async with` + `try/finally` (CancelledError-safe!)
            brain_reply: dict[str, Any]
            async with self.shm_writer.stage_span(
                bf16_bytes,
                num_tokens=num_tokens,
                expected_hidden_size=hidden_size,
                tag=f"t{turn_id}",
                session_id=self.session_id,
                turn_id=turn_id,
            ) as lease:
                span_dict = lease.to_span_dict(
                    placeholder_tag="<|chimera_audio_0|>",
                    placeholder_token_id=self.ear_bridge.spec.placeholder_token_id,
                )
                turn_ctx = {
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "snapshot": snap_handle.to_dict(),
                    "audio_span": span_dict,
                    "shm_path": lease.shm_path,
                    "num_tokens": num_tokens,
                    "hidden_size": hidden_size,
                    "precomputed_audio_payload": precomputed_payload,
                    "ear_version": self.ear_bridge.active_version,
                    "max_tokens": self.max_tokens,
                    "tool_results": boundary_tools,
                    "on_thinking_delta": _on_thinking_delta,
                    "on_text_delta": _on_text_delta,
                    "cancel_event": cancel_event,
                    "from_ptt": bool(from_ptt),
                    "conversation": self._recall(),
                }
                if self._brain_turn_fn is not None:
                    brain_reply = await self._brain_turn_fn(turn_ctx)
                else:
                    await asyncio.sleep(self.chunk_delay_s)
                    tool_note = f" Integrated {len(boundary_tools)} tool result(s)." if boundary_tools else ""
                    brain_reply = {
                        "ok": True,
                        "scripted_fallback": True,
                        "brain_mode": "stub",
                        "provider_id": "chimera-brain-scripted-stub",
                        "max_tokens": self.max_tokens,
                        "content": (
                            f"<think>Direct Neural Audio turn {turn_id} via PlatoEar {self.ear_bridge.active_version} "
                            f"({num_tokens}x{hidden_size} BF16).</think>"
                            f"<say>Turn {turn_id} received directly through PlatoEar.{tool_note}</say>"
                        ),
                        "token_ids": [151667, 1000 + turn_id, 151668, 2000 + turn_id, 2100 + turn_id, 2200 + turn_id],
                        "tool_calls": [],
                    }
            # Exiting `async with` guarantees `lease.unlink()` has ALREADY executed before final TTS drain!

            if brain_reply.get("direct_audio_offline") or brain_reply.get("code") == "DIRECT_AUDIO_BRAIN_OFFLINE":
                await _cancel_tts()
                self.rollback_manager.commit_turn_snapshot(snap_handle.snapshot_id)
                self._active_snapshot = None
                offline_ev = {
                    "type": "voice_status",
                    "ready": False,
                    "code": "DIRECT_AUDIO_BRAIN_OFFLINE",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "message": str(
                        brain_reply.get("message")
                        or "Mic & AEC3 active locally — live Direct Neural Audio requires GPU PlatoEar attached to a Muse Glimmer or Qwen4 model."
                    ),
                }
                await self._emit_json(offline_ev)
                return offline_ev

            # 4. Dispatch any requested tool calls onto non-blocking `tool_exec` queue
            dispatched_tools = 0
            for tc in brain_reply.get("tool_calls") or ():
                if isinstance(tc, Mapping) and tc.get("name"):
                    dispatched_tools += 1
                    await self.enqueue_tool_call(
                        str(tc["name"]),
                        tc.get("arguments") if isinstance(tc.get("arguments"), Mapping) else {},
                        safe_on_barge_in=bool(tc.get("safe_on_barge_in", True)),
                    )

            # 5. Reconcile `<think>` / `to=self` & `<say>` / `to=user` and handle `[NO_REPLY]` silent KV-drop
            raw_content = str(brain_reply.get("content") or "")
            parsed_think, parsed_say = split_think_and_say(raw_content)
            think_text = full_thinking.strip() or parsed_think
            say_text = full_text.strip() or parsed_say
            gen_tokens = [int(t) for t in (brain_reply.get("token_ids") or ())]
            self._in_flight_reply_text = say_text
            self._in_flight_gen_tokens = list(gen_tokens)

            if _is_no_reply(say_text):
                await _cancel_tts()
                rb_info = self.rollback_manager.restore_pre_turn_snapshot(
                    snap_handle.snapshot_id,
                    reason="no_reply_ambient_noise",
                    reply_text="",
                    gen_token_ids=(),
                    cut_time_s=0.0,
                    total_audio_s=0.0,
                    barge_probs=None,
                    duplex_version=self.reflex_hook.version,
                )
                self._active_snapshot = None
                silent_ev = {
                    "type": "voice_turn_silent",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "silent": True,
                    "reason": "no_reply_ambient_noise",
                    "think": think_text,
                    "say": "",
                    "text": "",
                    "kv_rollback": rb_info,
                }
                await self._emit_json(silent_ev)
                return silent_ev

            self.rollback_manager.advance_in_flight_generation(generated_tokens=max(1, len(gen_tokens)))

            if not did_stream_thinking and think_text:
                await _on_thinking_delta(think_text)
            if not did_stream_text and say_text:
                did_stream_text = True
                full_text = say_text
                await self._emit_json(
                    {
                        "type": "brain_text_delta",
                        "session_id": self.session_id,
                        "turn_id": turn_id,
                        "epoch": turn_epoch,
                        "delta": say_text,
                        "full_text": say_text,
                    }
                )
                _push_text_to_mouth(say_text)

            await self._emit_json(
                {
                    "type": "brain_reply",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "epoch": turn_epoch,
                    "think": think_text,
                    "say": say_text,
                    "text": say_text,
                    "provider_id": brain_reply.get("provider_id"),
                    "brain_mode": brain_reply.get("brain_mode"),
                }
            )

            # Flush any trailing text into streaming TTS
            _flush_text_to_mouth()

            chunks_emitted = 0
            if tts_task is not None:
                tts_queue.put_nowait(None)
                chunks_emitted = await tts_task
                tts_task = None
            elif say_text and turn_epoch == self._epoch:
                # Defensive fallback if buffer produced nothing despite non-empty say_text
                _enqueue_speech_piece(say_text)
                if tts_task is not None:
                    tts_queue.put_nowait(None)
                    chunks_emitted = await tts_task
                    tts_task = None

            if tts_error:
                await self._emit_json(
                    {
                        "type": "error",
                        "session_id": self.session_id,
                        "turn_id": turn_id,
                        "epoch": turn_epoch,
                        "error": f"Voice output error: {tts_error}",
                    }
                )

            # Clean completion without barge-in -> commit snapshot (even if say_text was empty!)
            commit_info = self.rollback_manager.commit_turn_snapshot(snap_handle.snapshot_id)
            self._active_snapshot = None
            provider_receipt = self.build_provider_receipt(
                turn_id=turn_id,
                audio_num_tokens=num_tokens,
                audio_hidden_size=hidden_size,
                snapshot_id=snap_handle.snapshot_id,
                mouth_chunks_emitted=chunks_emitted,
                tools_delivered=len(boundary_tools),
                tools_dispatched=dispatched_tools,
                brain_meta=brain_reply,
            )
            summary = {
                "type": "turn_complete",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "epoch": turn_epoch,
                "execution_mode": provider_receipt["execution_mode"],
                "live_neural_verified": provider_receipt["live_neural_verified"],
                "provider_receipt": provider_receipt,
                "ear_version": self.ear_bridge.active_version,
                "audio_num_tokens": num_tokens,
                "audio_hidden_size": hidden_size,
                "think": think_text,
                "say": say_text,
                "sentences_streamed": sentences_queued,
                "mouth_stream_mode": (
                    active_turn_stream.stream_mode if active_turn_stream is not None else self.mouth.streaming_protocol
                ),
                "max_tokens": self.max_tokens,
                "tool_results_delivered": boundary_tools,
                "snapshot_commit": commit_info,
                "active_shm_spans": self.shm_writer.active_count(session_id=self.session_id),
                "shm_ownership": self.shm_writer.session_telemetry(self.session_id),
            }
            if turn_xray_tokens is not None:
                summary["xray_tokens"] = turn_xray_tokens
                summary["xray_meta"] = turn_xray_meta or {}
            record = None
            if self._recording_fn is not None and turn_ctx.get("heard_payload") and say_text.strip():
                record = {"payload": dict(turn_ctx["heard_payload"]), "pcm16": bytes(pcm16_data), "heard": None}
                self.recording_shelf.add(self.session_id, self._recording_key, turn_id, record)
                summary["recording"] = {"key": self._recording_key, "seconds": round(len(pcm16_data) / 32_000.0, 1)}
            self.turn_history.append(summary)
            if self._first_sound_at is not None:
                self._remember(turn_ctx.get("heard_payload"), say_text)
            self._delivered_tool_results.extend(boundary_tools)
            boundary_committed = True
            await self._emit_json(summary)
            if record is not None:
                # Only now: the reply is written and spoken, so this cannot slow it.
                self._spawn_recording_task(lambda cancel: self._write_down(turn_id, record, cancel))
            return summary
        except asyncio.CancelledError:
            if self._first_sound_at is not None:
                # Interrupted: remember only about as much as was heard.
                heard_s = max(0.0, min(time.monotonic(), self._playing_until) - self._first_sound_at)
                words = (full_text or self._in_flight_reply_text).split()
                kept = words[: int(heard_s * SPOKEN_WORDS_PER_S)]
                self._remember(turn_ctx.get("heard_payload"), " ".join(kept) + ("..." if len(kept) < len(words) else ""))
            await _cancel_tts()
            raise
        except Exception as exc:
            await _cancel_tts()
            if snap_handle is not None and self._active_snapshot is snap_handle:
                try:
                    self.rollback_manager.commit_turn_snapshot(snap_handle.snapshot_id)
                except Exception:
                    pass
                self._active_snapshot = None
            err_ev = {
                "type": "error",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "epoch": turn_epoch,
                "error": str(exc),
            }
            await self._emit_json(err_ev)
            return err_ev
        finally:
            if not boundary_committed:
                self._completed_tool_results.extendleft(
                    item for item in reversed(boundary_tools) if item.get("safe_on_barge_in", False)
                )
            cancel_event.set()
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except (asyncio.CancelledError, Exception):
                    pass
            self._is_speaking = False

    # ------------------------------------------------------------------
    # Barge-In Rollback (Cancels Think+Speak, Restores 30-Layer GDN + KV!)
    # ------------------------------------------------------------------

    async def handle_barge_in(
        self,
        *,
        reason: str = "duplex_jepa_barge_in",
        barge_probs: Optional[Mapping[str, float]] = None,
        invalidate_tool_ids: Sequence[str] = (),
        requested_epoch: Optional[int] = None,
    ) -> dict[str, Any]:
        """Cancel in-flight `think` + `speak` cleanly and restore pre-turn 30-layer GDN + KV snapshot."""
        snap = self._active_snapshot
        reply_text = self._in_flight_reply_text
        gen_tokens = list(self._in_flight_gen_tokens)
        cut_s = self._in_flight_audio_emitted_s
        turn_done = self._active_turn_task is None or self._active_turn_task.done()
        if turn_done and time.monotonic() < self._playing_until and self._conversation and self._first_sound_at is not None:
            # All of it was sent but only part was played: shorten what he remembers saying.
            last = self._conversation[-1]
            words = str(last["reply"]).split()
            kept = words[: int((time.monotonic() - self._first_sound_at) * SPOKEN_WORDS_PER_S)]
            if len(kept) < len(words):
                last["reply"] = " ".join(kept) + "..."

        # Advance monotonic epoch immediately so any trailing audio chunks are dropped cleanly
        self._epoch = max(self._epoch + 1, int(requested_epoch or 0))
        barge_epoch = self._epoch
        self.reflex_hook.reset_endpointing()

        # 1. Cancel in-flight think/speak task and await clean unwinding (unlinks active /dev/shm!)
        task = self._active_turn_task
        self._active_turn_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self._is_speaking = False
        self._playing_until = 0.0
        self._thinking_ahead_pcm = None

        # Codex Astra P0.10: scope SHM cleanup STRICTLY to this session_id (never free foreign sessions!)
        shm_cleanup = self.shm_writer.cleanup_session(
            self.session_id,
            reason=f"barge_in:{reason}",
        )

        # 2. Preserve safe background async tools unless explicitly invalidated
        invalidated = set(str(tid) for tid in invalidate_tool_ids)
        self._completed_tool_results = deque(
            item for item in self._completed_tool_results
            if item.get("safe_on_barge_in", False) and item["tool_id"] not in invalidated
        )
        preserved_tools = [
            tid
            for tid, req in self._in_flight_tools.items()
            if req.safe_on_barge_in and tid not in invalidated
        ]

        # 3. Restore pre-turn CoW KV + 30-layer GDN recurrent-state snapshot
        rollback_event: Optional[dict[str, Any]] = None
        if snap is not None:
            self._active_snapshot = None
            rollback_event = self.rollback_manager.restore_pre_turn_snapshot(
                snap.snapshot_id,
                reason=reason,
                reply_text=reply_text,
                gen_token_ids=gen_tokens,
                cut_time_s=cut_s,
                total_audio_s=max(cut_s + 0.32, 0.48),
                barge_probs=barge_probs,
                duplex_version=self.reflex_hook.version,
                preserved_background_tool_ids=preserved_tools,
                invalidated_tool_ids=sorted(invalidated),
            )

        # Reset stale generation scratch and open fresh user turn cleanly
        self._in_flight_reply_text = ""
        self._in_flight_gen_tokens = []
        self._in_flight_audio_emitted_s = 0.0

        payload = {
            "type": "barge_in_flush",
            "yield_decision": "<BARGE_IN_FLUSH>",
            "session_id": self.session_id,
            "epoch": barge_epoch,
            "reason": str(reason),
            "rollback": rollback_event,
            "preserved_background_tool_ids": preserved_tools,
            "active_shm_spans": self.shm_writer.active_count(session_id=self.session_id),
            "total_writer_shm_spans": self.shm_writer.active_count(),
            "shm_cleanup": shm_cleanup,
            "fresh_turn_ready": True,
        }
        await self._emit_json(payload)
        return payload

    # ------------------------------------------------------------------
    # JSON Control Plane (`config`, `barge_in`, `organ_swap`, `dial_update`, `tool_event`, `snapshot_status`)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Kept recordings: what he heard, and a closer look
    # ------------------------------------------------------------------

    def _spawn_recording_task(self, job: Callable[[threading.Event], Awaitable[None]]) -> None:
        if self._closed:
            return
        cancel = threading.Event()
        task = asyncio.create_task(job(cancel))
        self._recording_tasks[task] = cancel
        task.add_done_callback(lambda done: self._recording_tasks.pop(done, None))

    async def _ask_about(
        self, record: Mapping[str, Any], mode: str, turn_id: int, cancel: threading.Event, question: str = ""
    ) -> str:
        if self._recording_fn is None:
            raise RuntimeError("No Direct Neural Audio brain is attached.")
        text = await self._recording_fn(
            {
                "payload": record["payload"],
                "instruction": RECORDING_PROMPTS[mode].replace("{question}", question),
                "greedy": mode == "verbatim",
                "cancel_event": cancel,
                "session_id": self.session_id,
                "turn_id": turn_id,
            }
        )
        text = re.sub(r"<\|[^|>]*\|>", "", str(text or "")).strip()
        if not text or text.strip("[]<>").upper() == "NO_REPLY":
            raise RuntimeError("The brain gave no words back.")
        return text

    async def _write_down(self, turn_id: int, record: dict[str, Any], cancel: threading.Event) -> None:
        event = {"type": "heard_text", "session_id": self.session_id, "turn_id": turn_id, "ok": False, "text": ""}
        try:
            record["heard"] = await self._ask_about(record, "verbatim", turn_id, cancel)
            event.update(ok=True, text=record["heard"])
        except Exception as exc:
            print(f"[recordings] turn {turn_id} not written down: {exc}", flush=True)
        await self._emit_json(event)

    async def _examine(self, record: dict[str, Any]) -> dict[str, Any]:
        """Run the ear once more over the same sound, this time asking what is in each slot."""
        if record.get("report") is None:
            ear = copy.copy(self.ear_bridge)  # its own result fields and connection: a turn may be using the other
            ear._ear_client = None

            def look() -> dict[str, Any]:
                t0 = time.perf_counter()
                ear.project_pcm16_to_bf16(record["pcm16"], include_xray=True, xray_top_k=5)
                report = describe_recording_slots(record, ear.last_precomputed_payload or {})
                report["xray_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return report

            record["report"] = await asyncio.to_thread(look)
        return record["report"]

    async def _answer_recording_message(self, mtype: str, msg: Mapping[str, Any], cancel: threading.Event) -> None:
        turn_id = msg.get("turn_id")
        reply: dict[str, Any] = {
            "type": {"examine": "examine_report", "decode": "decode_result", "examine_raw": "examine_raw"}[mtype],
            "turn_id": turn_id,
            "request_id": msg.get("request_id"),
            "ok": False,
        }
        record = self.recording_shelf.get(msg.get("session_id"), msg.get("key"), turn_id)
        try:
            if record is None:
                raise LookupError(f"That recording is no longer kept (the last {KEPT_RECORDINGS} turns are).")
            if mtype == "examine_raw":
                payload = record["payload"]
                reply.update(
                    ok=True,
                    data_b64=payload["precomputed_embeddings_b64"],
                    num_tokens=payload.get("num_tokens"),
                    hidden_size=payload.get("hidden_size"),
                )
                if self._send_json_fn is not None and not self._closed:
                    await self._send_json_fn(reply)  # too large for the event log
                return
            if mtype == "decode":
                mode = str(msg.get("mode") or "")
                question = re.sub(r"<\|[^|>]*\|>", "", str(msg.get("question") or "")).strip()[:2000]
                if mode not in RECORDING_PROMPTS or (mode == "ask" and not question):
                    raise ValueError("Ask a question, or pick a known way to decode.")
                reply["mode"] = mode
                t0 = time.perf_counter()
                reply["text"] = await self._ask_about(record, mode, int(turn_id), cancel, question)
                reply["ms"] = round((time.perf_counter() - t0) * 1000.0)
                if mode == "verbatim":
                    record["heard"] = reply["text"]
                reply["ok"] = True
            else:
                reply["heard"] = record.get("heard")
                reply.update(await self._examine(record))
                reply["ok"] = True
        except Exception as exc:
            reply["error"] = str(exc)
        await self._emit_json(reply)

    async def handle_control_message(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        mtype = str(msg.get("type") or "").strip().lower()

        if mtype in RECORDING_MESSAGES:
            self._spawn_recording_task(lambda cancel: self._answer_recording_message(mtype, dict(msg), cancel))
            return {"type": f"{mtype}_ack"}

        if mtype in ("hello", "config"):
            if msg.get("mouth_mode") or msg.get("mouth_engine"):
                self.mouth.select_mode(str(msg.get("mouth_mode") or msg.get("mouth_engine")))
            if "detached_sad_gate" in msg and msg.get("detached_sad_gate") is not None:
                self.ear_bridge.detached_sad_gate = bool(msg["detached_sad_gate"])
            if "include_xray" in msg and msg.get("include_xray") is not None:
                self.include_xray = bool(msg["include_xray"])
                self.ear_bridge.include_xray = self.include_xray
            if isinstance(msg.get("duplex_thresholds"), Mapping):
                dt = msg["duplex_thresholds"]
                if dt.get("tau_yield") is not None:
                    self.reflex_hook.tau_yield = float(dt["tau_yield"])
                if dt.get("tau_backchannel") is not None:
                    self.reflex_hook.tau_backchannel = float(dt["tau_backchannel"])
                if dt.get("tau_barge") is not None:
                    self.reflex_hook.tau_barge = float(dt["tau_barge"])
                if dt.get("tau_idle") is not None:
                    self.reflex_hook.tau_idle = float(dt["tau_idle"])
            if msg.get("tick_ms") is not None:
                self.accumulator.reconfigure_tick_ms(float(msg["tick_ms"]))
            resp = {
                "type": "config_ack",
                "session_id": self.session_id,
                "accumulator": self.accumulator.status(),
                "ear": self.ear_bridge.status(),
                "sad_gate": self.ear_bridge.sad_gate.status(),
                "reflex": self.reflex_hook.status(),
                "mouth": self.mouth.status(),
                "brick_mount_guard": self.brick_guard.status(),
                "include_xray": bool(self.include_xray),
                "max_tokens": self.max_tokens,
            }
            await self._emit_json(resp)
            return resp

        if mtype == "organ_swap":
            if msg.get("ear_config") and isinstance(msg["ear_config"], Mapping):
                sp = self.ear_bridge.register_config_dict(
                    msg["ear_config"],
                    version=msg.get("ear_version"),
                )
                self.ear_bridge.select_bridge(sp.version)
            elif msg.get("ear_version"):
                self.ear_bridge.select_bridge(
                    str(msg["ear_version"]),
                    checkpoint_path=msg.get("ear_checkpoint"),
                )
            if "detached_sad_gate" in msg and msg.get("detached_sad_gate") is not None:
                self.ear_bridge.detached_sad_gate = bool(msg["detached_sad_gate"])
            if msg.get("duplex_version"):
                self.reflex_hook = DuplexJepaReflexHook(
                    version=str(msg["duplex_version"]),
                    tau_yield=self.reflex_hook.tau_yield,
                    tau_backchannel=self.reflex_hook.tau_backchannel,
                    tau_barge=self.reflex_hook.tau_barge,
                    tau_idle=self.reflex_hook.tau_idle,
                    tick_ms=float(msg["tick_ms"]) if msg.get("tick_ms") is not None else None,
                    retconshear=self.reflex_hook.retconshear,
                )
                self.accumulator.reconfigure_tick_ms(self.reflex_hook.tick_ms)
            elif msg.get("tick_ms") is not None:
                self.accumulator.reconfigure_tick_ms(float(msg["tick_ms"]))
            elif msg.get("ear_version") or msg.get("ear_config"):
                self.accumulator.reconfigure_tick_ms(self.ear_bridge.tick_ms)

            if msg.get("mouth_mode") or msg.get("mouth_engine"):
                self.mouth.select_mode(str(msg.get("mouth_mode") or msg.get("mouth_engine")))

            resp = {
                "type": "organ_swap_ack",
                "session_id": self.session_id,
                "ear": self.ear_bridge.status(),
                "sad_gate": self.ear_bridge.sad_gate.status(),
                "reflex": self.reflex_hook.status(),
                "mouth": self.mouth.status(),
                "accumulator": self.accumulator.status(),
            }
            await self._emit_json(resp)
            return resp

        if mtype == "mount_kvb_brick":
            res = self.mount_kvb_brick(
                str(msg.get("brick_id") or ""),
                kvb_path=msg.get("kvb_path"),
                qsa_payload=msg.get("qsa_payload"),
                seq_len=int(msg["seq_len"]) if msg.get("seq_len") is not None else None,
                keyed_2r_expected_mac=msg.get("keyed_2r_expected_mac"),
                keyed_2r_key=msg.get("keyed_2r_key"),
                require_keyed_2r=bool(msg.get("require_keyed_2r", False)),
            )
            ev_type = "brick_mount_ack" if res["ok"] else "brick_unmount_fail_closed"
            resp = {"type": ev_type, "session_id": self.session_id, **res}
            await self._emit_json(resp)
            return resp

        if mtype == "unmount_kvb_brick":
            res = self.unmount_kvb_brick(
                str(msg.get("brick_id") or ""),
                reason=str(msg.get("reason") or "ws_unmount"),
            )
            resp = {"type": "brick_unmount_ack", "session_id": self.session_id, **res}
            await self._emit_json(resp)
            return resp

        if mtype == "dial_update":
            if "steering_scales" in msg:
                verdict = self.mouth.update_dials(msg["steering_scales"])
            else:
                affect = str(msg.get("affect") or "calm").strip().lower()
                alpha = float(msg.get("alpha", 0.0))
                scales = {axis: 0.0 for axis in STEERSPEECH_DIAL_AXES}
                if affect in scales:
                    scales[affect] = alpha
                else:
                    # Validate unknown affect fail-closed via clamp
                    self.mouth.steerspeech_clamp.clamp(affect, alpha)
                verdict = self.mouth.update_dials(scales)
            resp = {
                "type": "dial_update_ack",
                "session_id": self.session_id,
                "steering": verdict,
            }
            await self._emit_json(resp)
            return resp

        if mtype == "barge_in":
            target_sid = str(msg.get("session_id") or "").strip()
            if target_sid and target_sid != self.session_id:
                ignored = {
                    "type": "barge_in_ignored",
                    "session_id": self.session_id,
                    "requested_session_id": target_sid,
                    "reason": "session_id_mismatch",
                }
                await self._emit_json(ignored)
                return ignored
            raw_ep = msg.get("epoch")
            req_ep: Optional[int] = None
            if raw_ep is not None:
                try:
                    req_ep = int(raw_ep)
                except (TypeError, ValueError):
                    req_ep = None
            return await self.handle_barge_in(
                reason=str(msg.get("reason") or "ws_client_barge_in"),
                barge_probs=msg.get("duplex_probs") if isinstance(msg.get("duplex_probs"), Mapping) else None,
                invalidate_tool_ids=msg.get("invalidate_tool_ids") or (),
                requested_epoch=req_ep,
            )

        if mtype == "tool_event":
            if msg.get("tool_name"):
                tid = await self.enqueue_tool_call(
                    str(msg["tool_name"]),
                    msg.get("arguments") if isinstance(msg.get("arguments"), Mapping) else {},
                    tool_id=msg.get("tool_id"),
                    safe_on_barge_in=bool(msg.get("safe_on_barge_in", True)),
                )
                return {"type": "tool_event_ack", "tool_id": tid, "queued": True}
            resp = {
                "type": "tool_event",
                "status": "snapshot",
                "in_flight_tools": sorted(self._in_flight_tools.keys()),
                "pending_results": list(self._completed_tool_results),
                "delivered_count": len(self._delivered_tool_results),
            }
            await self._emit_json(resp)
            return resp

        if mtype == "ptt_start":
            if self.is_audible or (self._active_turn_task is not None and not self._active_turn_task.done()):
                await self.handle_barge_in(reason="ptt_start_barge_in")
            self._ptt_active = True
            self._capturing_speech = True
            self._capture_silence_ticks = 0
            self._utterance_pcm.clear()
            self._pre_roll_pcm.clear()
            ack = {"type": "ptt_ack", "session_id": self.session_id, "active": True, "committed": False}
            await self._emit_json(ack)
            return ack

        if mtype == "ptt_end":
            self._ptt_active = False
            committed = False
            if len(self._utterance_pcm) >= 3200:
                await self.commit_utterance(wait_for_completion=bool(msg.get("wait", False)), from_ptt=True)
                committed = True
            else:
                self._utterance_pcm.clear()
                self._capturing_speech = False
            ack = {
                "type": "ptt_ack",
                "session_id": self.session_id,
                "active": False,
                "committed": committed,
                "turn_id": self._turn_counter if committed else None,
            }
            await self._emit_json(ack)
            return ack

        if mtype == "commit_utterance":
            self._ptt_active = False
            pcm_b64 = msg.get("pcm16_b64")
            pcm_override = base64.b64decode(str(pcm_b64)) if pcm_b64 else None
            await self.commit_utterance(
                pcm16_override=pcm_override,
                wait_for_completion=bool(msg.get("wait", False)),
            )
            return {"type": "commit_ack", "turn_id": self._turn_counter}

        if mtype == "voice_greeting":
            try:
                g_mode = normalize_voice_greeting_mode(
                    msg.get("mode") if msg.get("mode") is not None else self.default_greeting_mode
                )
            except ValueError as exc:
                err_ev = {"type": "error", "session_id": self.session_id, "error": str(exc)}
                await self._emit_json(err_ev)
                return err_ev

            if g_mode == "off":
                ack_off = {
                    "type": "voice_greeting_ack",
                    "ok": True,
                    "mode": "off",
                    "skipped": True,
                    "is_calibration_greeting": True,
                    "session_id": self.session_id,
                    "epoch": self._epoch,
                    "chunks_emitted": 0,
                    "text": "",
                }
                await self._emit_json(ack_off)
                return ack_off

            allow_sim = bool(msg.get("allow_simulated", False))
            if self.mouth.execution_mode != "live_neural" and not allow_sim:
                offline = {
                    "type": "voice_status",
                    "ready": False,
                    "code": "MOUTH_OFFLINE",
                    "session_id": self.session_id,
                    "message": "Live MOSS-TTS-Realtime mouth endpoint is not connected.",
                }
                await self._emit_json(offline)
                return offline

            fallback_text = (
                str(msg.get("text") if msg.get("text") is not None else self.default_greeting_text).strip()[:240]
                or DEFAULT_VOICE_GREETING_TEXT
            )
            self._epoch += 1
            greet_epoch = self._epoch
            spoken = fallback_text
            think_text = ""
            soul_id: Optional[str] = None
            reasoning_strength: Optional[int] = None
            llm_fallback = False
            llm_error: Optional[str] = None

            if g_mode == "llm_dynamic":
                if self._greeting_llm_fn is not None:
                    try:
                        llm_res = await self._greeting_llm_fn(
                            {
                                "session_id": self.session_id,
                                "epoch": greet_epoch,
                                "fallback_text": fallback_text,
                                "max_tokens": self.max_tokens,
                            }
                        )
                        raw_say = str((llm_res or {}).get("text") or (llm_res or {}).get("say") or "").strip()
                        raw_think = str((llm_res or {}).get("think") or "").strip()
                        if raw_say:
                            p_think, p_say = split_think_and_say(raw_say)
                            spoken = (p_say or raw_say).strip()[:240] or fallback_text
                            think_text = raw_think or p_think
                        else:
                            llm_fallback = True
                        soul_id = (llm_res or {}).get("soul_id")
                        reasoning_strength = int((llm_res or {}).get("reasoning_strength") or 8)
                    except Exception as exc:
                        llm_fallback = True
                        llm_error = str(exc)
                        reasoning_strength = 8
                else:
                    llm_fallback = True
                    reasoning_strength = 8

            if think_text:
                await self._emit_json(
                    {
                        "type": "brain_thinking_delta",
                        "session_id": self.session_id,
                        "turn_id": 0,
                        "epoch": greet_epoch,
                        "delta": think_text,
                        "full_thinking": think_text,
                        "is_calibration_greeting": True,
                    }
                )
            await self._emit_json(
                {
                    "type": "brain_text_delta",
                    "session_id": self.session_id,
                    "turn_id": 0,
                    "epoch": greet_epoch,
                    "delta": spoken,
                    "full_text": spoken,
                    "is_calibration_greeting": True,
                }
            )
            chunks_emitted = 0
            self._begin_speaking()
            try:
                async for pcm_chunk, meta in self._say_line(spoken, lambda: greet_epoch != self._epoch):
                    chunks_emitted += 1
                    await self._emit_json(
                        {
                            "type": "speak_chunk",
                            "session_id": self.session_id,
                            "turn_id": 0,
                            "epoch": greet_epoch,
                            "bytes": len(pcm_chunk),
                            "is_calibration_greeting": True,
                            **meta,
                        }
                    )
                    await self._emit_audio_bytes(pcm_chunk)
            except Exception as exc:
                err_ev = {
                    "type": "error",
                    "session_id": self.session_id,
                    "epoch": greet_epoch,
                    "error": f"Voice greeting failed: {exc}",
                }
                await self._emit_json(err_ev)
                return err_ev
            finally:
                self._is_speaking = False

            ack = {
                "type": "voice_greeting_ack",
                "ok": True,
                "mode": g_mode,
                "skipped": False,
                "is_calibration_greeting": True,
                "session_id": self.session_id,
                "epoch": greet_epoch,
                "chunks_emitted": chunks_emitted,
                "mouth_mode": self.mouth.mode,
                "mouth_execution_mode": self.mouth.execution_mode,
                "sample_rate": 24_000,
                "text": spoken,
                "think": think_text,
                "soul_id": soul_id,
                "reasoning_strength": reasoning_strength,
                "llm_fallback": llm_fallback,
                "llm_error": llm_error,
            }
            await self._emit_json(ack)
            return ack

        if mtype == "test_mouth":
            allow_sim = bool(msg.get("allow_simulated", False))
            if self.mouth.execution_mode != "live_neural" and not allow_sim:
                offline = {
                    "type": "voice_status",
                    "ready": False,
                    "code": "MOUTH_OFFLINE",
                    "session_id": self.session_id,
                    "message": "Live MOSS-TTS-Realtime mouth endpoint is not connected.",
                }
                await self._emit_json(offline)
                return offline
            spoken = str(msg.get("text") or "KVDeck voice output and echo cancellation are online.").strip()[:240]
            self._epoch += 1
            test_epoch = self._epoch
            await self._emit_json(
                {
                    "type": "brain_reply",
                    "session_id": self.session_id,
                    "turn_id": 0,
                    "epoch": test_epoch,
                    "say": spoken,
                    "text": spoken,
                    "is_mouth_test": True,
                }
            )
            chunks_emitted = 0
            self._begin_speaking()
            try:
                async for pcm_chunk, meta in self._say_line(spoken, lambda: test_epoch != self._epoch):
                    chunks_emitted += 1
                    await self._emit_json(
                        {
                            "type": "speak_chunk",
                            "session_id": self.session_id,
                            "turn_id": 0,
                            "epoch": test_epoch,
                            "bytes": len(pcm_chunk),
                            **meta,
                        }
                    )
                    await self._emit_audio_bytes(pcm_chunk)
            except Exception as exc:
                err_ev = {
                    "type": "error",
                    "session_id": self.session_id,
                    "epoch": test_epoch,
                    "error": f"Mouth test failed: {exc}",
                }
                await self._emit_json(err_ev)
                return err_ev
            finally:
                self._is_speaking = False
            ack = {
                "type": "test_mouth_ack",
                "ok": True,
                "session_id": self.session_id,
                "epoch": test_epoch,
                "chunks_emitted": chunks_emitted,
                "mouth_mode": self.mouth.mode,
                "mouth_execution_mode": self.mouth.execution_mode,
                "sample_rate": 24_000,
                "text": spoken,
            }
            await self._emit_json(ack)
            return ack

        if mtype == "snapshot_status":
            resp = {
                "type": "snapshot_status",
                "session_id": self.session_id,
                "epoch": self._epoch,
                "rollback_manager": self.rollback_manager.status(),
                "active_shm_spans": self.shm_writer.active_count(session_id=self.session_id),
                "shm_ownership": self.shm_writer.session_telemetry(self.session_id),
                "host_shm_spans": count_shm_spans(prefix=self.shm_writer.prefix, shm_dir=self.shm_writer.shm_dir),
            }
            await self._emit_json(resp)
            return resp

        if mtype == "playback_left":
            # The page may play a reply slower or later than it was sent. Only it knows when he is really done.
            left_s = float(msg.get("ms") or 0.0) / 1000.0
            if math.isfinite(left_s) and int(msg.get("epoch") or 0) >= self._epoch:
                self._playing_until = time.monotonic() + min(120.0, max(0.0, left_s))
            return {"type": "playback_left_ack"}

        if mtype == "ping":
            resp = {"type": "pong", "ts": round(time.time(), 4)}
            await self._emit_json(resp)
            return resp

        resp = {"type": "error", "error": f"Unknown control frame type: {mtype!r}"}
        await self._emit_json(resp)
        return resp

    def mount_kvb_brick(
        self,
        brick_id: str,
        *,
        kvb_path: str | Path | None = None,
        qsa_payload: Any = None,
        seq_len: Optional[int] = None,
        keyed_2r_expected_mac: Optional[str] = None,
        keyed_2r_key: bytes | str | None = None,
        require_keyed_2r: bool = False,
        staged_kv_handle: Any = None,
        staged_gdn_handle: Any = None,
        decode_fn: Optional[Callable[[dict[str, Any]], Any]] = None,
    ) -> dict[str, Any]:
        """Table 191 fail-closed `.kvb` mount: invalid/wrong-key bricks ALWAYS unmount cleanly (`seq_len=0`)."""
        res = self.brick_guard.verify_and_mount(
            brick_id,
            kvb_path=kvb_path,
            qsa_payload=qsa_payload,
            seq_len=seq_len,
            keyed_2r_expected_mac=keyed_2r_expected_mac,
            keyed_2r_key=keyed_2r_key,
            require_keyed_2r=require_keyed_2r,
            staged_kv_handle=staged_kv_handle,
            staged_gdn_handle=staged_gdn_handle,
            decode_fn=decode_fn,
        )
        return res.to_dict()

    def unmount_kvb_brick(self, brick_id: str, *, reason: str = "explicit_unmount") -> dict[str, Any]:
        """Explicitly unmount a `.kvb` brick cleanly (`seq_len=0`) and clear staged KV/GDN handles."""
        return self.brick_guard.unmount(brick_id, reason=reason)

    def get_telemetry(self) -> dict[str, Any]:
        last_dec = self._last_duplex_decision.to_dict() if self._last_duplex_decision else None
        return {
            "session_id": self.session_id,
            "epoch": self._epoch,
            "execution_mode": self.execution_mode,
            "live_neural_verified": self.live_neural_verified,
            "direct_audio_brain_ready": bool(
                self.per_organ_modes.get("ear") == "live_neural"
                and self.per_organ_modes.get("brain") == "live_neural"
            ),
            "mouth_ready": bool(self.mouth.execution_mode == "live_neural"),
            "include_xray": bool(self.include_xray),
            "greeting_mode": self.default_greeting_mode,
            "greeting_text": self.default_greeting_text,
            "per_organ_modes": dict(self.per_organ_modes),
            "provider_descriptors": dict(self.provider_descriptors),
            "provider_receipt": self.build_provider_receipt(),
            "is_speaking": self._is_speaking,
            "turn_counter": self._turn_counter,
            "accumulator": self.accumulator.status(),
            "ear": self.ear_bridge.status(),
            "sad_gate": self.ear_bridge.sad_gate.status(),
            "reflex": self.reflex_hook.status(),
            "last_duplex": last_dec,
            "mouth": self.mouth.status(),
            "rollback_manager": self.rollback_manager.status(),
            "brick_mount_guard": self.brick_guard.status(),
            "active_shm_spans": self.shm_writer.active_count(session_id=self.session_id),
            "shm_ownership": self.shm_writer.session_telemetry(self.session_id),
            "in_flight_tools": sorted(self._in_flight_tools.keys()),
            "pending_tool_results": len(self._completed_tool_results),
            "anti_cheat_receipt": build_direct_audio_anti_cheat_receipt(
                audio_embeds_via_flare_arena=True,
                caller_transcript_passed_to_llm=False,
                asr_calls=0,
                ear_bridge_version=self.ear_bridge.active_version,
                duplex_jepa_version=self.reflex_hook.version,
            ),
        }

    async def close(self) -> None:
        """Abrupt-disconnect & `CancelledError`-safe teardown guaranteeing 0 leaked `/dev/shm` segments for THIS session."""
        self._closed = True
        for task, cancel in list(self._recording_tasks.items()):
            cancel.set()  # stops reading the brain's answer
            task.cancel()
        try:
            if self._active_turn_task is not None and not self._active_turn_task.done():
                self._active_turn_task.cancel()
                try:
                    await self._active_turn_task
                except BaseException:
                    pass
                self._active_turn_task = None

            if self._tool_worker_task is not None and not self._tool_worker_task.done():
                self._tool_worker_task.cancel()
                try:
                    await self._tool_worker_task
                except BaseException:
                    pass
                self._tool_worker_task = None
        finally:
            self._is_speaking = False
            self.shm_writer.cleanup_session(self.session_id, reason="session_close")


# ---------------------------------------------------------------------------
# Pure-Stdlib RFC-6455 WebSocket Codec & StudioHTTPServer Upgrade Handler
# ---------------------------------------------------------------------------


def rfc6455_accept_key(sec_websocket_key: str) -> str:
    """Compute RFC-6455 `Sec-WebSocket-Accept` handshake header value."""
    raw = (str(sec_websocket_key).strip() + _RFC6455_GUID).encode("ascii")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise EOFError("WebSocket peer closed connection")
        out.extend(chunk)
    return bytes(out)


def rfc6455_recv_frame(sock: socket.socket, *, max_payload_bytes: int = 8 * 1024 * 1024) -> tuple[int, bytes]:
    """Read one RFC-6455 WebSocket frame from a blocking socket -> `(opcode, payload)`."""
    hdr = _recv_exact(sock, 2)
    b0, b1 = hdr[0], hdr[1]
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if length > max_payload_bytes:
        raise ValueError(f"WebSocket frame payload ({length} B) exceeds limit ({max_payload_bytes} B)")
    mask_key = _recv_exact(sock, 4) if masked else b""
    payload = bytearray(_recv_exact(sock, length)) if length > 0 else bytearray()
    if masked and length > 0:
        for i in range(length):
            payload[i] ^= mask_key[i & 3]
    return opcode, bytes(payload)


def rfc6455_send_frame(sock: socket.socket, opcode: int, payload: bytes = b"") -> None:
    """Send one unmasked server-to-client RFC-6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    sock.sendall(bytes(header) + payload)


def serve_rfc6455_direct_audio_connection(
    sock: socket.socket,
    sec_websocket_key: str,
    *,
    session_factory: Optional[Callable[[], DirectAudioSkydiveSession]] = None,
    on_session_open: Optional[Callable[[DirectAudioSkydiveSession], None]] = None,
    on_session_close: Optional[Callable[[DirectAudioSkydiveSession], None]] = None,
) -> None:
    """Handle one upgraded RFC-6455 WebSocket connection inside a thread (e.g. StudioHTTPServer)."""
    accept = rfc6455_accept_key(sec_websocket_key)
    handshake = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    ).encode("ascii")
    sock.sendall(handshake)

    send_lock = threading.Lock()

    def _safe_send(opcode: int, data: bytes) -> None:
        with send_lock:
            rfc6455_send_frame(sock, opcode, data)

    async def _send_json(obj: dict[str, Any]) -> None:
        _safe_send(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    async def _send_bytes(raw: bytes) -> None:
        _safe_send(0x2, raw)

    loop = asyncio.new_event_loop()
    session = session_factory() if session_factory is not None else DirectAudioSkydiveSession()
    session._send_json_fn = _send_json
    session._send_bytes_fn = _send_bytes

    if on_session_open is not None:
        on_session_open(session)

    async def _driver() -> None:
        await session.start()
        await _send_json(session.build_session_ready_payload())
        while True:
            opcode, payload = await asyncio.to_thread(rfc6455_recv_frame, sock)
            if opcode == 0x8:  # Close
                try:
                    _safe_send(0x8, payload[:2])
                except OSError:
                    pass
                break
            if opcode == 0x9:  # Ping -> Pong
                _safe_send(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x2:  # Binary 20 ms atomic PCM16 frame
                await session.ingest_pcm_frame(payload)
            elif opcode == 0x1:  # JSON control frame
                try:
                    msg = json.loads(payload.decode("utf-8", errors="replace"))
                except json.JSONDecodeError as exc:
                    await _send_json({"type": "error", "error": f"Invalid JSON: {exc}"})
                    continue
                if isinstance(msg, Mapping):
                    await session.handle_control_message(msg)

    try:
        loop.run_until_complete(_driver())
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            loop.run_until_complete(session.close())
        finally:
            if on_session_close is not None:
                on_session_close(session)
            loop.close()


# ---------------------------------------------------------------------------
# Standalone Asyncio Direct Neural Audio WS Server
# ---------------------------------------------------------------------------


class DirectAudioWsServer:
    """Standalone `asyncio` WebSocket server for Direct Neural Audio (`/ws/studio/chimera/direct_audio`)."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8780,
        ear_registry: Optional[PlatoEarCartridgeRegistry] = None,
        shm_dir: str = FLARE_AUDIO_SHM_DIR,
        shm_prefix: str = FLARE_AUDIO_SHM_PREFIX,
        session_factory: Optional[Callable[[], DirectAudioSkydiveSession]] = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.ear_registry = ear_registry or PlatoEarCartridgeRegistry()
        self.shm_dir = shm_dir
        self.shm_prefix = shm_prefix
        self._session_factory = session_factory
        self._ws_server: Any = None
        self.active_sessions: dict[str, DirectAudioSkydiveSession] = {}
        self.boot_reap_report: Optional[dict[str, Any]] = None
        self.shutdown_reap_report: Optional[dict[str, Any]] = None

    def _make_session(self) -> DirectAudioSkydiveSession:
        if self._session_factory is not None:
            return self._session_factory()
        ear = PluggableEarBridge(registry=self.ear_registry)
        writer = ShmBf16AudioSpanWriter(shm_dir=self.shm_dir, prefix=self.shm_prefix)
        return DirectAudioSkydiveSession(ear_bridge=ear, shm_writer=writer)

    async def _handle_ws(self, websocket: Any) -> None:
        session = self._make_session()

        async def _send_json(obj: dict[str, Any]) -> None:
            await websocket.send(json.dumps(obj, ensure_ascii=False))

        async def _send_bytes(raw: bytes) -> None:
            await websocket.send(raw)

        session._send_json_fn = _send_json
        session._send_bytes_fn = _send_bytes
        self.active_sessions[session.session_id] = session
        try:
            await session.start()
            await _send_json(session.build_session_ready_payload())
            async for message in websocket:
                if isinstance(message, (bytes, bytearray)):
                    await session.ingest_pcm_frame(bytes(message))
                elif isinstance(message, str):
                    try:
                        parsed = json.loads(message)
                    except json.JSONDecodeError as exc:
                        await _send_json({"type": "error", "error": f"Invalid JSON: {exc}"})
                        continue
                    if isinstance(parsed, Mapping):
                        await session.handle_control_message(parsed)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        finally:
            await session.close()
            self.active_sessions.pop(session.session_id, None)

    async def _handle_stdlib_rfc6455(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Pure-stdlib async RFC6455 WebSocket handler fallback when `websockets` is not installed."""
        import socket as _socket

        try:
            req_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return
        headers: dict[str, str] = {}
        for line in req_bytes.decode("iso-8859-1", errors="replace").split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        ws_key = headers.get("sec-websocket-key", "")
        if not ws_key:
            writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        accept = rfc6455_accept_key(ws_key)
        raw_sock = writer.get_extra_info("socket")
        if raw_sock is not None:
            try:
                raw_sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
            except OSError:
                pass
        writer.write(
            (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
        )
        await writer.drain()

        send_lock = asyncio.Lock()

        async def _ws_send_frame(opcode: int, payload: bytes) -> None:
            hdr = bytearray([0x80 | (opcode & 0x0F)])
            n = len(payload)
            if n < 126:
                hdr.append(n)
            elif n < 65536:
                hdr.append(126)
                hdr.extend(struct.pack("!H", n))
            else:
                hdr.append(127)
                hdr.extend(struct.pack("!Q", n))
            async with send_lock:
                writer.write(bytes(hdr) + payload)
                await writer.drain()

        async def _ws_recv_frame() -> tuple[int, bytes]:
            b1, b2 = await reader.readexactly(2)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", await reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await reader.readexactly(8))[0]
            mask = await reader.readexactly(4) if masked else b""
            data = await reader.readexactly(length) if length else b""
            if masked and data:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            return opcode, data

        session = self._make_session()

        async def _send_json(obj: dict[str, Any]) -> None:
            await _ws_send_frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        async def _send_bytes(raw: bytes) -> None:
            await _ws_send_frame(0x2, raw)

        session._send_json_fn = _send_json
        session._send_bytes_fn = _send_bytes
        self.active_sessions[session.session_id] = session
        try:
            await session.start()
            await _send_json(session.build_session_ready_payload())
            while True:
                opcode, payload = await _ws_recv_frame()
                if opcode == 0x8:
                    try:
                        await _ws_send_frame(0x8, payload[:2])
                    except Exception:
                        pass
                    break
                if opcode == 0x9:
                    await _ws_send_frame(0xA, payload)
                elif opcode == 0xA:
                    continue
                elif opcode == 0x2:
                    await session.ingest_pcm_frame(payload)
                elif opcode == 0x1:
                    try:
                        parsed = json.loads(payload.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError as exc:
                        await _send_json({"type": "error", "error": f"Invalid JSON: {exc}"})
                        continue
                    if isinstance(parsed, Mapping):
                        await session.handle_control_message(parsed)
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
            pass
        finally:
            await session.close()
            self.active_sessions.pop(session.session_id, None)
            try:
                writer.close()
            except Exception:
                pass

    async def start(self) -> int:
        """Reap stale `/dev/shm/kvdeck_platoear_*` segments and bind the WebSocket server."""
        self.boot_reap_report = reap_stale_shm_spans(prefix=self.shm_prefix, shm_dir=self.shm_dir)
        try:
            import websockets  # Lazy import (never eager at module load)

            self._ws_server = await websockets.serve(self._handle_ws, self.host, self.port)
        except ImportError:
            self._ws_server = await asyncio.start_server(
                self._handle_stdlib_rfc6455,
                self.host,
                self.port,
            )
        sockets = getattr(self._ws_server, "sockets", None) or ()
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        """Close all active sessions, stop server, and reap any remaining orphaned `/dev/shm` spans."""
        try:
            for sess in list(self.active_sessions.values()):
                await sess.close()
            self.active_sessions.clear()
            if self._ws_server is not None:
                self._ws_server.close()
                await self._ws_server.wait_closed()
                self._ws_server = None
        finally:
            self.shutdown_reap_report = reap_stale_shm_spans(prefix=self.shm_prefix, shm_dir=self.shm_dir)


__all__ = [
    "ATOMIC_WS_SAMPLE_RATE",
    "ATOMIC_WS_FRAME_MS",
    "ATOMIC_WS_FRAME_SAMPLES",
    "ATOMIC_WS_FRAME_BYTES",
    "QWEN4_GDN_RECURRENT_LAYERS",
    "VALID_DUAL_MOUTH_MODES",
    "VALID_VOICE_GREETING_MODES",
    "DEFAULT_VOICE_GREETING_MODE",
    "DEFAULT_VOICE_GREETING_TEXT",
    "normalize_mouth_mode",
    "normalize_voice_greeting_mode",
    "extract_tick_ms_from_config",
    "FrameTickAccumulator",
    "PreTurnSnapshotHandle",
    "RetconRollbackManager",
    "DualMouthAdapter",
    "AsyncToolRequest",
    "DirectAudioSkydiveSession",
    "rfc6455_accept_key",
    "rfc6455_recv_frame",
    "rfc6455_send_frame",
    "serve_rfc6455_direct_audio_connection",
    "DirectAudioWsServer",
]
