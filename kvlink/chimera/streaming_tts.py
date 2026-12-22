"""Sub-70ms Producer-Thread Incremental BPE Streaming (`p6_c1` + `TCP_NODELAY`).

Pure Python stdlib (zero eager ``torch`` or ``numpy``). Upstreams the Wave 29-30
streaming TTS breakthroughs into ``kvlink.chimera``:
  - ``StreamingTTSConfig``: canonical ``p6_c1`` low-latency profile
    (``prefill_text_len=6``, ``first_chunk_frames=1``, ``steady_chunk_frames=4``,
    ``use_incremental_bpe_tokens=True``, ``tcp_nodelay=True``).
  - ``enable_tcp_nodelay``: safely sets ``TCP_NODELAY`` on TCP sockets and
    ``asyncio.StreamWriter`` transports to eliminate Nagle buffering stalls.
  - ``iter_incremental_bpe_frames``: drives any ``MOSS-TTS-Realtime``-compatible
    streaming session via single-token ``push_text_tokens([tok])`` (bypassing the
    32-char ``push_text()`` stall buffer) with adaptive word-scaled ``max_frames``
    and instant mid-syllable cancellation.
  - ``ProducerQueueAudioStreamer``: dedicated producer-thread to
    ``asyncio.Queue`` chunk bridge so blocking TTS generation never starves the
    AsyncIO WebSocket event loop during first-frame flush or live barge-in.
"""
from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
import io
import json
import re
import secrets
import socket
import struct
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
import wave

from kvlink.chimera.local_http import LocalJsonClient

from kvlink.chimera.abi import CancellationToken
from kvlink.chimera.prosody_dsp import (
    DEFAULT_DIAL_AXES,
    DEFAULT_DSP_SAMPLE_RATE,
    DEFAULT_PERSONA_PRESETS,
    compute_adaptive_max_frames,
)


@dataclass(frozen=True)
class StreamingTTSConfig:
    """Production low-latency streaming TTS configuration (`p6_c1` default ON)."""

    prefill_text_len: int = 6
    first_chunk_frames: int = 1
    steady_chunk_frames: int = 4
    use_incremental_bpe_tokens: bool = True
    tcp_nodelay: bool = True
    sample_rate: int = DEFAULT_DSP_SAMPLE_RATE
    abort_fade_ms: float = 20.0
    min_max_frames: int = 200
    frames_per_word: float = 16.0
    pad_frames: int = 60
    max_frames_cap: int = 768
    wsola_expressive_dial: float = 0.0
    wsola_axis: str = "calm_to_urgent"
    persona_preset: str = "hero"

    def __post_init__(self) -> None:
        if int(self.prefill_text_len) < 1:
            raise ValueError(f"prefill_text_len must be >= 1, got {self.prefill_text_len}")
        if int(self.first_chunk_frames) < 1:
            raise ValueError(f"first_chunk_frames must be >= 1, got {self.first_chunk_frames}")
        if int(self.steady_chunk_frames) < 1:
            raise ValueError(f"steady_chunk_frames must be >= 1, got {self.steady_chunk_frames}")
        if int(self.sample_rate) < 8000:
            raise ValueError(f"sample_rate must be >= 8000, got {self.sample_rate}")
        if float(self.abort_fade_ms) < 0.0:
            raise ValueError(f"abort_fade_ms must be >= 0, got {self.abort_fade_ms}")
        if not (0.0 <= float(self.wsola_expressive_dial) <= 1.0):
            raise ValueError(
                f"wsola_expressive_dial must be in [0.0, 1.0], got {self.wsola_expressive_dial}"
            )
        if str(self.wsola_axis) not in DEFAULT_DIAL_AXES:
            raise ValueError(
                f"Unsupported wsola_axis={self.wsola_axis!r}; expected one of {DEFAULT_DIAL_AXES}"
            )
        if not str(self.persona_preset or "").strip():
            raise ValueError("persona_preset must be a non-empty string")

    @property
    def profile_id(self) -> str:
        if self.use_incremental_bpe_tokens and self.prefill_text_len == 6 and self.first_chunk_frames == 1:
            return "p6_c1"
        return f"p{self.prefill_text_len}_c{self.first_chunk_frames}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "prefill_text_len": int(self.prefill_text_len),
            "first_chunk_frames": int(self.first_chunk_frames),
            "steady_chunk_frames": int(self.steady_chunk_frames),
            "use_incremental_bpe_tokens": bool(self.use_incremental_bpe_tokens),
            "tcp_nodelay": bool(self.tcp_nodelay),
            "sample_rate": int(self.sample_rate),
            "abort_fade_ms": float(self.abort_fade_ms),
            "min_max_frames": int(self.min_max_frames),
            "frames_per_word": float(self.frames_per_word),
            "pad_frames": int(self.pad_frames),
            "max_frames_cap": int(self.max_frames_cap),
            "wsola_expressive_dial": round(float(self.wsola_expressive_dial), 3),
            "wsola_axis": str(self.wsola_axis),
            "persona_preset": str(self.persona_preset),
            "available_personas": sorted(DEFAULT_PERSONA_PRESETS.keys()),
        }

    def with_updates(self, updates: Mapping[str, Any]) -> "StreamingTTSConfig":
        """Return a validated copy updated from a JSON/dict payload."""
        if not updates:
            return self
        kwargs: dict[str, Any] = {}
        # Friendly Studio toggle alias: `p6_c1_low_latency`
        if "p6_c1_low_latency" in updates and updates["p6_c1_low_latency"] is not None:
            enabled = bool(updates["p6_c1_low_latency"])
            kwargs["use_incremental_bpe_tokens"] = enabled
            kwargs["first_chunk_frames"] = 1 if enabled else 2
            kwargs["prefill_text_len"] = 6
        if "prefill_text_len" in updates and updates["prefill_text_len"] is not None:
            kwargs["prefill_text_len"] = int(updates["prefill_text_len"])
        if "first_chunk_frames" in updates and updates["first_chunk_frames"] is not None:
            kwargs["first_chunk_frames"] = int(updates["first_chunk_frames"])
        if "steady_chunk_frames" in updates and updates["steady_chunk_frames"] is not None:
            kwargs["steady_chunk_frames"] = int(updates["steady_chunk_frames"])
        if "use_incremental_bpe_tokens" in updates and updates["use_incremental_bpe_tokens"] is not None:
            kwargs["use_incremental_bpe_tokens"] = bool(updates["use_incremental_bpe_tokens"])
        if "tcp_nodelay" in updates and updates["tcp_nodelay"] is not None:
            kwargs["tcp_nodelay"] = bool(updates["tcp_nodelay"])
        if "wsola_expressive_dial" in updates and updates["wsola_expressive_dial"] is not None:
            dial = max(0.0, min(1.0, float(updates["wsola_expressive_dial"])))
            kwargs["wsola_expressive_dial"] = dial
        if "wsola_axis" in updates and updates["wsola_axis"] is not None:
            ax = str(updates["wsola_axis"]).strip().lower()
            if ax:
                kwargs["wsola_axis"] = ax
        if "persona_preset" in updates and updates["persona_preset"] is not None:
            preset = str(updates["persona_preset"]).strip().lower()
            if preset:
                kwargs["persona_preset"] = preset
        return replace(self, **kwargs)


def enable_tcp_nodelay(sock_or_writer: Any) -> bool:
    """Enable ``TCP_NODELAY`` on a raw socket or ``asyncio.StreamWriter`` safely."""
    sock = sock_or_writer
    if sock is None:
        return False
    get_extra = getattr(sock_or_writer, "get_extra_info", None)
    if callable(get_extra):
        sock = get_extra("socket")
    if sock is None:
        return False
    setsockopt = getattr(sock, "setsockopt", None)
    if not callable(setsockopt):
        return False
    try:
        setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return True
    except OSError:
        return False


def _is_aborted(
    abort_event: Optional[threading.Event],
    cancel_token: Optional[CancellationToken],
    abort_flag: Optional[list[bool]],
) -> bool:
    if abort_event is not None and abort_event.is_set():
        return True
    if cancel_token is not None and cancel_token.cancelled:
        return True
    if abort_flag is not None and len(abort_flag) > 0 and bool(abort_flag[0]):
        return True
    return False


@dataclass(frozen=True)
class AudioStreamChunk:
    """Single emitted audio chunk (or final sentinel metadata) from streaming TTS."""

    chunk_idx: int
    pcm16_bytes: bytes
    sample_rate: int = DEFAULT_DSP_SAMPLE_RATE
    is_first: bool = False
    is_abort_tail: bool = False
    is_final: bool = False
    elapsed_ms: float = 0.0
    total_frames: int = 0
    meta: Mapping[str, Any] = field(default_factory=dict)


def _encode_text_tokens(tokenizer: Any, spoken_text: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must provide an encode(text, add_special_tokens=False) method")
    try:
        toks = encode(spoken_text, add_special_tokens=False)
    except TypeError:
        toks = encode(spoken_text)
    return [int(t) for t in toks]


def iter_incremental_bpe_frames(
    session: Any,
    tokenizer: Any,
    spoken_text: str,
    *,
    config: Optional[StreamingTTSConfig] = None,
    max_frames: Optional[int] = None,
    style_hint: str = "calm",
    abort_event: Optional[threading.Event] = None,
    cancel_token: Optional[CancellationToken] = None,
    abort_flag: Optional[list[bool]] = None,
) -> Iterator[dict[str, Any]]:
    """Stream frames from a ``MOSS-TTS-Realtime``-compatible session using ``p6_c1``.

    When ``config.use_incremental_bpe_tokens`` is ``True`` and ``session``
    implements ``push_text_tokens``, feeds one BPE token at a time via
    ``session.push_text_tokens([tok])`` — completely bypassing the 32-character
    ``push_text()`` stall buffer.

    Yields dictionaries containing:
      ``{"frames": list[Any], "chunk_idx": int, "is_first": bool,
         "elapsed_ms": float, "total_frames": int, "aborted": bool,
         "done": bool, "truncated": bool, "max_frames": int}``
    """
    cfg = config or StreamingTTSConfig()
    eff_max_frames = (
        int(max_frames)
        if max_frames is not None
        else compute_adaptive_max_frames(
            spoken_text,
            min_frames=cfg.min_max_frames,
            frames_per_word=cfg.frames_per_word,
            pad_frames=cfg.pad_frames,
            max_frames=cfg.max_frames_cap,
            style_hint=style_hint,
        )
    )

    t0 = time.perf_counter()
    pending_frames: list[Any] = []
    total_frames = 0
    emitted_chunks = 0
    aborted = False
    eos_seen = False

    def _collect_ready() -> Iterator[dict[str, Any]]:
        nonlocal emitted_chunks
        while True:
            need = cfg.first_chunk_frames if emitted_chunks == 0 else cfg.steady_chunk_frames
            if len(pending_frames) < need:
                break
            batch = pending_frames[:need]
            del pending_frames[:need]
            emitted_chunks += 1
            yield {
                "frames": batch,
                "chunk_idx": emitted_chunks,
                "is_first": (emitted_chunks == 1),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "total_frames": total_frames,
                "aborted": False,
                "done": False,
                "truncated": False,
                "max_frames": eff_max_frames,
            }

    def _ingest_returned(returned: Any) -> bool:
        nonlocal total_frames, eos_seen
        if not returned:
            return False
        items = list(returned) if isinstance(returned, (list, tuple)) else [returned]
        for fr in items:
            if fr is None:
                continue
            if getattr(fr, "is_eos", False) or (isinstance(fr, Mapping) and fr.get("eos")):
                eos_seen = True
                break
            pending_frames.append(fr)
            total_frames += 1
            if total_frames >= eff_max_frames:
                break
        return eos_seen or bool(getattr(session, "is_finished", False))

    use_bpe = bool(cfg.use_incremental_bpe_tokens and callable(getattr(session, "push_text_tokens", None)))
    if use_bpe:
        tokens = _encode_text_tokens(tokenizer, spoken_text)
        for tok in tokens:
            if _is_aborted(abort_event, cancel_token, abort_flag):
                aborted = True
                break
            stop_hit = _ingest_returned(session.push_text_tokens([tok]))
            for item in _collect_ready():
                yield item
                if _is_aborted(abort_event, cancel_token, abort_flag):
                    aborted = True
                    break
            if aborted or stop_hit or total_frames >= eff_max_frames:
                break
    else:
        words = str(spoken_text or "").strip().split()
        deltas = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
        for delta in deltas:
            if _is_aborted(abort_event, cancel_token, abort_flag):
                aborted = True
                break
            stop_hit = _ingest_returned(session.push_text(delta))
            for item in _collect_ready():
                yield item
                if _is_aborted(abort_event, cancel_token, abort_flag):
                    aborted = True
                    break
            if aborted or stop_hit or total_frames >= eff_max_frames:
                break

    if not aborted and not eos_seen and not bool(getattr(session, "is_finished", False)) and total_frames < eff_max_frames:
        end_text = getattr(session, "end_text", None)
        if callable(end_text):
            _ingest_returned(end_text())
            for item in _collect_ready():
                yield item
                if _is_aborted(abort_event, cancel_token, abort_flag):
                    aborted = True
                    break

    drain = getattr(session, "drain", None)
    while (
        not aborted
        and not eos_seen
        and not bool(getattr(session, "is_finished", False))
        and total_frames < eff_max_frames
        and callable(drain)
    ):
        rem = eff_max_frames - total_frames
        step_frames = drain(max_steps=min(cfg.steady_chunk_frames, rem))
        if not step_frames:
            break
        stop_hit = _ingest_returned(step_frames)
        for item in _collect_ready():
            yield item
            if _is_aborted(abort_event, cancel_token, abort_flag):
                aborted = True
                break
        if aborted or stop_hit:
            break

    if not aborted and pending_frames:
        emitted_chunks += 1
        tail = list(pending_frames)
        pending_frames.clear()
        yield {
            "frames": tail,
            "chunk_idx": emitted_chunks,
            "is_first": (emitted_chunks == 1),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "total_frames": total_frames,
            "aborted": False,
            "done": False,
            "truncated": False,
            "max_frames": eff_max_frames,
        }

    truncated = (
        not aborted
        and not eos_seen
        and not bool(getattr(session, "is_finished", False))
        and total_frames >= eff_max_frames
    )
    yield {
        "frames": [],
        "chunk_idx": emitted_chunks,
        "is_first": False,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "total_frames": total_frames,
        "aborted": aborted,
        "done": True,
        "truncated": bool(truncated),
        "max_frames": eff_max_frames,
    }


class ProducerQueueAudioStreamer:
    """Thread-safe dedicated producer thread -> ``asyncio.Queue`` audio bridge.

    Runs any blocking synchronous chunk producer (e.g. GPU ``MOSS-TTS-Realtime``
    decode loop) on a background daemon thread and delivers each chunk onto the
    caller's ``asyncio`` event loop via ``loop.call_soon_threadsafe`` without
    ever blocking WebSocket TCP flush or mid-utterance barge-in control reads.
    """

    def __init__(
        self,
        *,
        config: Optional[StreamingTTSConfig] = None,
        cancel_token: Optional[CancellationToken] = None,
        join_timeout_s: float = 5.0,
    ) -> None:
        self.config = config or StreamingTTSConfig()
        self.cancel_token = cancel_token
        self.join_timeout_s = float(join_timeout_s)
        self.abort_event = threading.Event()
        self.ttfa_ms: Optional[float] = None
        self.total_ms: float = 0.0
        self.chunks_emitted: int = 0
        self.aborted: bool = False

    def abort(self, reason: str = "barge_in") -> None:
        """Immediately signal the producer thread to stop mid-utterance."""
        self.aborted = True
        self.abort_event.set()
        if self.cancel_token is not None:
            self.cancel_token.cancel(reason)

    async def stream(
        self,
        producer_fn: Callable[[threading.Event], Iterable[AudioStreamChunk]],
    ) -> AsyncIterator[AudioStreamChunk]:
        """Run ``producer_fn(abort_event)`` in a worker thread and yield chunks asynchronously."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        sentinel = object()
        t_start = time.perf_counter()

        def _put_safe(item: Any) -> None:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    pass

        def _worker() -> None:
            try:
                for chunk in producer_fn(self.abort_event):
                    _put_safe(chunk)
                    if self.abort_event.is_set() and getattr(chunk, "is_abort_tail", False):
                        break
            except Exception as exc:
                _put_safe(exc)
            finally:
                _put_safe(sentinel)

        thread = threading.Thread(target=_worker, name="chimera-tts-producer", daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                elapsed = round((time.perf_counter() - t_start) * 1000.0, 2)
                if self.ttfa_ms is None and getattr(item, "pcm16_bytes", b""):
                    self.ttfa_ms = elapsed
                self.chunks_emitted += 1
                yield item
                if self.abort_event.is_set() and getattr(item, "is_abort_tail", False):
                    break
        finally:
            self.abort_event.set()
            self.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            thread.join(timeout=self.join_timeout_s)


class MouthStreamUnsupportedError(RuntimeError):
    """Raised when a Mouth sidecar does not advertise or implement `/v1/mouth/stream`."""


_DELTA_BOUNDARY_RE = re.compile(r"(?:\s+|[.!?,;:\n]+(?:\s+|$))")


def derive_mouth_stream_url(mouth_url: str) -> str:
    """Derive canonical `/v1/mouth/stream` URL from `/v1/mouth/speak` or sidecar origin."""
    raw = str(mouth_url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("mouth_url must be non-empty")
    if raw.endswith("/v1/mouth/stream"):
        return raw
    if raw.endswith("/v1/mouth/speak"):
        return raw[: -len("/v1/mouth/speak")] + "/v1/mouth/stream"
    if raw.endswith("/mouth/speak"):
        return raw[: -len("/mouth/speak")] + "/mouth/stream"
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme and parsed.netloc and (not parsed.path or parsed.path == "/"):
        return f"{parsed.scheme}://{parsed.netloc}/v1/mouth/stream"
    return f"{raw}/v1/mouth/stream"


class IncrementalSpeechDeltaBuffer:
    """First-principles word/punctuation boundary buffer for stateful streaming TTS.

    Unlike arbitrary character-count gates (e.g. `min_chars=24`), this flushes
    immediately at the first natural word or punctuation boundary (so short
    openings like `"Hey! "` start streaming with zero artificial delay) while
    avoiding mid-word splits across sub-word BPE deltas.
    """

    def __init__(self) -> None:
        self._buf = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += str(delta)
        emitted: list[str] = []
        last_end = 0
        for m in _DELTA_BOUNDARY_RE.finditer(self._buf):
            end = m.end()
            piece = self._buf[last_end:end]
            if piece.strip():
                emitted.append(piece)
                last_end = end
        if last_end > 0:
            self._buf = self._buf[last_end:]
        return emitted

    def flush(self) -> list[str]:
        tail = self._buf
        self._buf = ""
        if tail.strip():
            return [tail]
        return []


_RAW_PCM_FORMATS = frozenset({"pcm", "pcm16", "raw_pcm", "raw_pcm16", "s16le", "linear16"})


def _extract_wav_pcm16(raw_wav: bytes, *, allow_raw_pcm: bool = False) -> bytes:
    """Extract PCM16 payload from a RIFF/WAVE container (handling LIST/INFO/JUNK/fact chunks).

    Falls back to returning raw headerless bytes ONLY when ``allow_raw_pcm=True`` is explicitly set.
    """
    if not raw_wav:
        return b""
    if len(raw_wav) >= 12 and raw_wav[:4] == b"RIFF" and raw_wav[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_wav), "rb") as wf:
                return wf.readframes(wf.getnframes())
        except wave.Error:
            pass
        # Fallback RIFF subchunk parser for non-standard/extensible/streaming RIFF WAV headers
        offset = 12
        total_len = len(raw_wav)
        while offset + 8 <= total_len:
            chunk_id = raw_wav[offset : offset + 4]
            chunk_size = struct.unpack_from("<I", raw_wav, offset + 4)[0]
            data_start = offset + 8
            if chunk_id == b"data":
                if chunk_size == 0xFFFFFFFF or data_start + chunk_size > total_len:
                    return raw_wav[data_start:]
                return raw_wav[data_start : data_start + chunk_size]
            # RIFF chunks are padded to even (2-byte word) boundaries
            step = chunk_size + (chunk_size & 1)
            if data_start + step > total_len:
                break
            offset = data_start + step
        raise ValueError("Invalid WAV payload: missing RIFF 'data' chunk")

    if allow_raw_pcm:
        return raw_wav
    raise ValueError("Invalid WAV payload: missing RIFF/WAVE header (pass pcm16_b64 or explicit raw_pcm signal for headerless PCM)")


def _decode_mouth_response_pcm16(resp: Mapping[str, Any]) -> list[bytes]:
    if not isinstance(resp, Mapping):
        return []
    if resp.get("pcm16_b64"):
        raw = base64.b64decode(str(resp["pcm16_b64"]))
        return [raw] if raw else []
    if resp.get("audio_wav_b64"):
        raw_wav = base64.b64decode(str(resp["audio_wav_b64"]))
        fmt = str(resp.get("audio_format") or resp.get("format") or "").strip().lower()
        allow_raw_pcm = bool(
            resp.get("raw_pcm")
            or resp.get("headerless_pcm")
            or fmt in _RAW_PCM_FORMATS
        )
        pcm = _extract_wav_pcm16(raw_wav, allow_raw_pcm=allow_raw_pcm)
        return [pcm] if pcm else []
    return []


def _default_post_json(url: str, payload: Mapping[str, Any], timeout_s: float) -> tuple[int, dict[str, Any]]:
    if str(url).startswith("http://"):
        # A fresh connection each time, so an interruption never waits behind a running request.
        client = LocalJsonClient(url, timeout_s=timeout_s)
        try:
            status, reply = client.exchange(payload)
        finally:
            client.close()
        return status, reply if isinstance(reply, dict) else {"raw": reply}
    req = urllib.request.Request(
        url,
        data=json.dumps(dict(payload), ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else {"raw": raw}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = {"ok": False, "error": raw}
        return int(exc.code), parsed if isinstance(parsed, dict) else {"ok": False, "error": raw}


MOSS_TEXT_PAD = "<|text_pad|>"
MOSS_PREFILL_TOKENS = 12
STEADY_CHUNK_FRAMES = 4


class StatefulMouthTurnHandle:
    """Single-turn streaming TTS session handle (`open` -> `push` -> `finish` / `abort`).

    Supports two clean transport modes:
      - `stateful_stream`: keeps ONE continuous `MOSS-TTS-Realtime` KV + codec
        streaming session open on `/v1/mouth/stream` across the entire turn.
      - `fallback_speak`: backward-compatible fallback to stateless `/v1/mouth/speak`
        when talking to an older sidecar that does not advertise `/v1/mouth/stream`.
    """

    def __init__(
        self,
        *,
        client: "StatefulMouthStreamClient",
        mode: str,
        stream_id: Optional[str],
        sample_rate: int,
        mouth_mode: str,
        steering_scales: dict[str, float],
        style_cue: Optional[str] = None,
        provider_id: Optional[str] = None,
        temperature: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        self._client = client
        self.mode = mode  # "stateful_stream" | "fallback_speak"
        self.stream_id = stream_id
        self.sample_rate = int(sample_rate)
        self.mouth_mode = str(mouth_mode)
        self.steering_scales = dict(steering_scales)
        self.style_cue = style_cue
        self.temperature = float(temperature) if temperature is not None else None
        self.max_frames = int(max_frames) if max_frames is not None else None
        self.provider_id = str(
            provider_id
            or ("chimera-mouth-stateful-stream" if mode == "stateful_stream" else "chimera-mouth-speak-fallback")
        )
        self.closed: bool = False
        self.aborted: bool = False
        self.pushed_chunks: int = 0
        self.audio_chunks_received: int = 0
        self.seed: Optional[int] = None
        self.ttfa_ms: Optional[float] = None
        self._fallback_buf: str = ""
        self._lock = threading.Lock()

    def push_delta(self, text_delta: str) -> list[bytes]:
        if not text_delta:
            return []
        delta_str = str(text_delta)
        sentences: list[str] = []
        with self._lock:
            if self.closed or self.aborted:
                return []
            mode = self.mode
            if mode == "stateful_stream":
                self.pushed_chunks += 1
                stream_id = self.stream_id
                sample_rate = self.sample_rate
            else:
                # Backward-compatible fallback to `/v1/mouth/speak` on natural sentence boundaries
                self._fallback_buf += delta_str
                while True:
                    m = re.search(r"[.!?\n]+(?:\s+|$)", self._fallback_buf)
                    if not m:
                        break
                    sent = self._fallback_buf[: m.end()].strip()
                    self._fallback_buf = self._fallback_buf[m.end() :]
                    if sent:
                        sentences.append(sent)

        if mode == "stateful_stream":
            status, resp = self._client._post(
                self._client.stream_url,
                {
                    "action": "push",
                    "stream_id": stream_id,
                    "text_delta": delta_str,
                    "sample_rate": sample_rate,
                },
            )
            if status >= 400 or not resp.get("ok", True):
                with self._lock:
                    if self.aborted:
                        return []
                raise RuntimeError(f"POST /v1/mouth/stream push failed (HTTP {status}): {resp}")
            chunks = _decode_mouth_response_pcm16(resp)
            with self._lock:
                if self.aborted:
                    return []
                if resp.get("ttfa_ms") is not None and self.ttfa_ms is None:
                    self.ttfa_ms = float(resp["ttfa_ms"])
                if resp.get("provider_id"):
                    self.provider_id = str(resp["provider_id"])
                self.audio_chunks_received += len(chunks)
            return chunks

        out: list[bytes] = []
        for sent in sentences:
            with self._lock:
                if self.aborted:
                    return []
            out.extend(self._speak_fallback_text(sent))
        with self._lock:
            if self.aborted:
                return []
        return out

    @property
    def can_step(self) -> bool:
        """The rest of the speech can be fetched piece by piece (MOSS-TTS-Realtime streams only)."""
        return self.mode == "stateful_stream" and "moss_tts_realtime" in self.provider_id

    def next_piece(self) -> tuple[list[bytes], bool]:
        """After the last word: make the next 0.32 s of sound. Returns (sound, whether he has finished).

        `finish` makes everything that is left before it answers, which was a silence of 2 to 3 seconds.
        The model's own padding token moves it on in small steps instead, exactly as `finish` does inside.
        """
        with self._lock:
            if self.closed or self.aborted:
                return [], True
        status, resp = self._client._post(
            self._client.stream_url,
            {
                "action": "push",
                "stream_id": self.stream_id,
                "text_delta": MOSS_TEXT_PAD * STEADY_CHUNK_FRAMES,
                "normalize_text": False,
                "sample_rate": self.sample_rate,
            },
        )
        with self._lock:
            if self.aborted:
                return [], True
        if status >= 400 or not resp.get("ok", True):
            raise RuntimeError(f"POST /v1/mouth/stream push failed (HTTP {status}): {resp}")
        chunks = _decode_mouth_response_pcm16(resp)
        self.audio_chunks_received += len(chunks)
        return chunks, bool(resp.get("stopped")) or not resp.get("frames_added")

    def finish(self, text_delta: Optional[str] = None) -> list[bytes]:
        tail = ""
        with self._lock:
            if self.closed or self.aborted:
                return []
            self.closed = True
            mode = self.mode
            if mode == "stateful_stream":
                stream_id = self.stream_id
                sample_rate = self.sample_rate
                if text_delta:
                    self.pushed_chunks += 1
            else:
                if text_delta:
                    self._fallback_buf += str(text_delta)
                tail = self._fallback_buf.strip()
                self._fallback_buf = ""

        if mode == "stateful_stream":
            payload: dict[str, Any] = {
                "action": "finish",
                "stream_id": stream_id,
                "sample_rate": sample_rate,
            }
            if text_delta:
                payload["text_delta"] = str(text_delta)
            status, resp = self._client._post(self._client.stream_url, payload)
            if status >= 400 or not resp.get("ok", True):
                with self._lock:
                    if self.aborted:
                        return []
                raise RuntimeError(f"POST /v1/mouth/stream finish failed (HTTP {status}): {resp}")
            chunks = _decode_mouth_response_pcm16(resp)
            with self._lock:
                if self.aborted:
                    return []
                if resp.get("ttfa_ms") is not None and self.ttfa_ms is None:
                    self.ttfa_ms = float(resp["ttfa_ms"])
                if resp.get("provider_id"):
                    self.provider_id = str(resp["provider_id"])
                self.audio_chunks_received += len(chunks)
            return chunks

        if tail:
            return self._speak_fallback_text(tail)
        return []

    def abort(self, reason: str = "barge_in") -> dict[str, Any]:
        with self._lock:
            already = self.closed or self.aborted
            self.aborted = True
            self.closed = True
            self._fallback_buf = ""
            mode = self.mode
            stream_id = self.stream_id
        if already or mode != "stateful_stream" or not stream_id:
            return {"ok": True, "aborted": True, "mode": mode, "stream_id": stream_id, "reason": reason}
        try:
            status, resp = self._client._post(
                self._client.stream_url,
                {
                    "action": "abort",
                    "stream_id": stream_id,
                    "reason": str(reason),
                },
            )
            if status >= 400:
                return {"ok": False, "aborted": True, "status": status, "error": resp.get("error")}
            return resp
        except Exception as exc:
            return {"ok": False, "aborted": True, "error": str(exc)}

    def _speak_fallback_text(self, text: str) -> list[bytes]:
        with self._lock:
            if self.aborted:
                return []
            self.pushed_chunks += 1
            payload: dict[str, Any] = {
                "text": text,
                "mouth_mode": self.mouth_mode,
                "steering_scales": dict(self.steering_scales),
                "sample_rate": self.sample_rate,
            }
            if self.style_cue:
                payload["style_cue"] = self.style_cue
            if self.temperature is not None:
                payload["temperature"] = self.temperature
            if self.max_frames is not None:
                payload["max_frames"] = self.max_frames
        status, resp = self._client._post(self._client.speak_url, payload)
        if status >= 400 or not resp.get("ok", True):
            with self._lock:
                if self.aborted:
                    return []
            raise RuntimeError(f"POST /v1/mouth/speak fallback failed (HTTP {status}): {resp}")
        chunks = _decode_mouth_response_pcm16(resp)
        with self._lock:
            if self.aborted:
                return []
            if resp.get("ttfa_ms") is not None and self.ttfa_ms is None:
                self.ttfa_ms = float(resp["ttfa_ms"])
            if resp.get("provider_id"):
                self.provider_id = str(resp["provider_id"])
            self.audio_chunks_received += len(chunks)
        return chunks


class StatefulMouthStreamClient:
    """Client for continuous per-turn `/v1/mouth/stream` with automatic `/v1/mouth/speak` fallback."""

    def __init__(
        self,
        *,
        mouth_url: str,
        stream_url: Optional[str] = None,
        timeout_s: float = 30.0,
        post_json_fn: Optional[Callable[[str, Mapping[str, Any], float], tuple[int, dict[str, Any]]]] = None,
        prefer_stream: bool = True,
        retry_cooldown_s: float = 60.0,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.speak_url = str(mouth_url).strip()
        self.stream_url = str(stream_url).strip() if stream_url else derive_mouth_stream_url(self.speak_url)
        self.timeout_s = float(timeout_s)
        self._post_fn = post_json_fn or _default_post_json
        self._prefer_stream = bool(prefer_stream)
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self._clock_fn = clock_fn or time.monotonic
        self._stream_supported: Optional[bool] = None if prefer_stream else False
        self._stream_probe_retry_after: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def stream_supported(self) -> Optional[bool]:
        with self._lock:
            return self._stream_supported

    @property
    def stream_probe_retry_after(self) -> Optional[float]:
        with self._lock:
            return self._stream_probe_retry_after

    def reset_capability_cache(self) -> None:
        with self._lock:
            self._stream_supported = None if self._prefer_stream else False
            self._stream_probe_retry_after = None

    def _post(self, url: str, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._post_fn(url, payload, self.timeout_s)

    def open_turn(
        self,
        *,
        steering_scales: Optional[Mapping[str, float]] = None,
        sample_rate: int = DEFAULT_DSP_SAMPLE_RATE,
        mouth_mode: str = "moss_realtime",
        style_cue: Optional[str] = None,
        # MOSS-TTS-Realtime's own defaults: temperature 0.8, and 12 text tokens before the first sound.
        temperature: float = 0.8,
        prefill_text_len: int = MOSS_PREFILL_TOKENS,
        # 0.32 s pieces. With 8 frames (0.64 s) the second piece came after the first had finished playing.
        first_chunk_frames: int = 4,
        steady_chunk_frames: int = STEADY_CHUNK_FRAMES,
        max_frames: Optional[int] = None,
    ) -> StatefulMouthTurnHandle:
        scales = {str(k): float(v) for k, v in (steering_scales or {}).items()}
        now = float(self._clock_fn())
        with self._lock:
            if not self._prefer_stream:
                try_stream = False
            elif self._stream_supported is False:
                try_stream = (
                    self._stream_probe_retry_after is not None
                    and now >= self._stream_probe_retry_after
                )
            else:
                try_stream = True

        if try_stream:
            open_body: dict[str, Any] = {
                "action": "open",
                "mouth_mode": str(mouth_mode),
                "steering_scales": scales,
                "sample_rate": int(sample_rate),
                "temperature": float(temperature),
                "prefill_text_len": int(prefill_text_len),
                "first_chunk_frames": int(first_chunk_frames),
                "steady_chunk_frames": int(steady_chunk_frames),
                # Chosen here, not on the voice service, so a good take can be made again.
                "seed": secrets.randbelow(2**31 - 1),
            }
            if style_cue:
                open_body["style_cue"] = str(style_cue)
            if max_frames is not None:
                open_body["max_frames"] = int(max_frames)
            try:
                status, resp = self._post(self.stream_url, open_body)
            except MouthStreamUnsupportedError:
                status, resp = 404, {"ok": False, "error": "mouth_stream_unsupported"}

            if status in (404, 405, 501):
                # Sidecar does not currently advertise `/v1/mouth/stream` -> seamless `/v1/mouth/speak`
                # fallback with cooldown re-probe so transient restarts recover automatically.
                with self._lock:
                    self._stream_supported = False
                    self._stream_probe_retry_after = float(self._clock_fn()) + self.retry_cooldown_s
            elif 200 <= status < 300 and resp.get("ok") and resp.get("stream_id"):
                with self._lock:
                    self._stream_supported = True
                    self._stream_probe_retry_after = None
                handle = StatefulMouthTurnHandle(
                    client=self,
                    mode="stateful_stream",
                    stream_id=str(resp["stream_id"]),
                    sample_rate=int(resp.get("sample_rate") or sample_rate),
                    mouth_mode=mouth_mode,
                    steering_scales=scales,
                    style_cue=style_cue,
                    provider_id=resp.get("provider_id"),
                    temperature=float(temperature),
                    max_frames=int(max_frames) if max_frames is not None else None,
                )
                handle.seed = open_body["seed"]
                return handle
            else:
                raise RuntimeError(f"POST /v1/mouth/stream open failed (HTTP {status}): {resp}")

        return StatefulMouthTurnHandle(
            client=self,
            mode="fallback_speak",
            stream_id=None,
            sample_rate=int(sample_rate),
            mouth_mode=mouth_mode,
            steering_scales=scales,
            style_cue=style_cue,
            temperature=float(temperature),
            max_frames=int(max_frames) if max_frames is not None else None,
        )


__all__ = [
    "StreamingTTSConfig",
    "AudioStreamChunk",
    "enable_tcp_nodelay",
    "iter_incremental_bpe_frames",
    "ProducerQueueAudioStreamer",
    "MouthStreamUnsupportedError",
    "derive_mouth_stream_url",
    "IncrementalSpeechDeltaBuffer",
    "StatefulMouthTurnHandle",
    "StatefulMouthStreamClient",
]
