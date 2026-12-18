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
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
import socket
import threading
import time
from typing import Any, Optional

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


__all__ = [
    "StreamingTTSConfig",
    "AudioStreamChunk",
    "enable_tcp_nodelay",
    "iter_incremental_bpe_frames",
    "ProducerQueueAudioStreamer",
]
