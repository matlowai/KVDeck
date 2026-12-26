"""`chimerad` — Lightweight 6-Organ Voice Orchestrator for KVDeck Studio.

Bridges browser mic PCM16 chunks and all six Chimera organ endpoints:
  - EAR    : `MOSS-Audio-8B D10-v2` (optional HTTP endpoint) or loopback PCM analyzer
  - REFLEX : `SpeculativeListeningController` + `UnifiedVoEController` (`alpha=0` on calm)
  - BRAIN  : `flare-h7-lightning-5m` / OpenAI-compatible endpoint (`max_tokens=262144`) or loopback echo
  - MEMORY : `.kvcore/` `B10` cascading tombstone ledger (bridges into `StudioKernel` when attached)
  - MOUTH  : `StatefulCausalStreamDecoder` v2 (`24 kHz` streaming TTS) or deterministic `24 kHz` PCM16 synth
  - WORLD  : Spatial/Screen channel descriptor (unmixed `command`/`achieved`, `no_camera` bypass)

Pure Python stdlib (zero eager `torch` / `numpy`), strictly loopback/private-LAN
checked on outbound organ URLs, and ships with a deterministic CPU `loopback_echo`
mode for instant unit testing and offline Studio dogfooding.
"""
from __future__ import annotations

import argparse
from array import array
import asyncio
import base64
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Mapping, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request
import wave
import zlib

from kvlink import host_memory
from kvlink.model_settings import DIRECT, THINKING, sampling_for
from kvlink.web_server import WebServer
from kvlink.chimera.abi import (
    CancellationRegistry,
    DEFAULT_BRAIN_MAX_TOKENS,
    HARD_MIN_BRAIN_MAX_TOKENS,
    OrganRole,
    ProviderDescriptor,
    SessionClock,
    SpeculativeTurnState,
    default_chimera_organ_descriptors,
)
from kvlink.chimera.prosody_dsp import (
    DEFAULT_PERSONA_PRESETS,
    compute_adaptive_max_frames,
    float32_to_wav_bytes,
    mint_persona_variants,
    wav_bytes_to_float32,
)
from kvlink.chimera.speculative_controller import (
    ListeningChunk,
    SpeculativeListeningController,
    SpeculativeTurnConfig,
    TurnYieldDecision,
    reduce_chimera_events,
)
from kvlink.chimera.spoken_normalizer import (
    StreamingThoughtAnswerParser,
    normalize_for_speech,
    normalize_say_stream_chunks,
    split_think_and_say,
)
from kvlink.chimera.streaming_tts import (
    StatefulMouthStreamClient,
    StreamingTTSConfig,
    derive_mouth_stream_url,
    enable_tcp_nodelay,
)
from kvlink.chimera.direct_audio_ws_server import (
    ATOMIC_WS_FRAME_MS,
    DEFAULT_VOICE_GREETING_MODE,
    DEFAULT_VOICE_GREETING_TEXT,
    DirectAudioSkydiveSession,
    DualMouthAdapter,
    DualMouthTurnStream,
    RecordingShelf,
    RetconRollbackManager,
    VALID_VOICE_GREETING_MODES,
    normalize_mouth_mode,
    normalize_voice_greeting_mode,
)
from kvlink.chimera.flare_audio_bridge import (
    DEFAULT_DETACHED_SAD_GATE_ENABLED,
    DEFAULT_DUPLEX_JEPA_VERSION,
    DEFAULT_EAR_BRIDGE_VERSION,
    DEFAULT_FLARE_AUDIO_URL,
    DUPLEX_JEPA_METADATA_BY_VERSION,
    DUPLEX_JEPA_TICK_MS_BY_VERSION,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
    FLARE_AUDIO_SHM_PREFIX,
    STEERSPEECH_DIAL_AXES,
    VALID_DUPLEX_JEPA_VERSIONS,
    DuplexJepaReflexHook,
    FlareAudioEmbedsClient,
    OnsetBreathChimeGuard,
    PlatoEarCartridgeRegistry,
    PluggableEarBridge,
    RetconShearB10Ledger,
    SteerSpeechCH3v3DialClamp,
    build_direct_audio_anti_cheat_receipt,
    count_shm_spans,
    reap_stale_shm_spans,
)
from kvlink.studio.brick_mount_guard import FailClosedBrickMountGuard

DEFAULT_MOUTH_SAMPLE_RATE = 24_000
_B10_FACT_RE = re.compile(
    r"\b([a-z][a-z0-9_]{1,32})\s*(?:=|is\s+now|updated\s+to|set\s+to|->)\s*([A-Za-z0-9_./:-]{1,48})\b",
    re.IGNORECASE,
)


def _is_allowed_local_endpoint(url: str, *, allow_ws: bool = False) -> bool:
    """Restrict outbound organ HTTP/WS hooks to loopback or private LAN addresses."""
    raw = str(url or "").strip()
    if not raw:
        return True
    parsed = urllib.parse.urlsplit(raw)
    allowed_schemes = ("http", "https", "ws", "wss") if allow_ws else ("http", "https")
    if parsed.scheme not in allowed_schemes or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        # Allow bare single-label LAN hostnames (e.g. `workstation`)
        return "." not in host and bool(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", host))


VALID_MOUTH_ENGINES: tuple[str, ...] = ("moss_tts_realtime", "minimax_h3_cinema")
VALID_TRANSPORT_MODES: tuple[str, ...] = ("direct_audio_ws", "http_loopback")
MUSE_GLIMMER_AUDIO_HIDDEN_SIZE: int = 6656
QWEN4_AUDIO_HIDDEN_SIZE: int = FLARE_AUDIO_HIDDEN_SIZE  # 2048
QWEN4_PLACEHOLDER_TOKEN_ID: int = FLARE_AUDIO_PLACEHOLDER_TOKEN_ID  # 248044 (<|endoftext|>)
QWEN4_IM_START_TOKEN_ID: int = 248_045  # <|im_start|>
QWEN4_IM_END_TOKEN_ID: int = 248_046  # <|im_end|>
QWEN4_THINK_START_TOKEN_ID: int = 248_068  # <think>
QWEN4_THINK_END_TOKEN_ID: int = 248_069  # </think>
QWEN4_NEWLINE_TOKEN_ID: int = 198  # \n
QWEN4_DOUBLE_NEWLINE_TOKEN_ID: int = 271  # \n\n
QWEN4_ROLE_SYSTEM_TOKEN_ID: int = 8678  # system
QWEN4_ROLE_USER_TOKEN_ID: int = 846  # user
QWEN4_ROLE_ASSISTANT_TOKEN_ID: int = 74455  # assistant
QWEN4_THINK_OFF_PREFILL_IDS: tuple[int, ...] = (
    QWEN4_THINK_START_TOKEN_ID,
    QWEN4_DOUBLE_NEWLINE_TOKEN_ID,
    QWEN4_THINK_END_TOKEN_ID,
    QWEN4_NEWLINE_TOKEN_ID,
)  # <think>\n\n</think>\n

VOICE_REASONING_EFFORT_STRENGTH: dict[str, int] = {
    "off": 0,
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}
DEFAULT_VOICE_REASONING_EFFORT: str = "low"

_QWEN4_TOKENIZE_CACHE_LOCK = threading.Lock()
_QWEN4_TOKENIZE_CACHE: dict[tuple[str, str], tuple[int, ...]] = {}
_QWEN4_LOCAL_TOKENIZER_LOCK = threading.Lock()
_QWEN4_LOCAL_TOKENIZER: Any = None
_QWEN4_LOCAL_TOKENIZER_CHECKED: bool = False


def normalize_voice_reasoning_effort(raw: Optional[str]) -> str:
    """Validate and normalize voice reasoning effort (`off|low|medium|high|xhigh`)."""
    val = str(raw or DEFAULT_VOICE_REASONING_EFFORT).strip().lower()
    if val in ("none", "disabled", "false"):
        val = "off"
    if val not in VOICE_REASONING_EFFORT_STRENGTH:
        raise ValueError(
            f"Unsupported voice_reasoning_effort={raw!r}; expected one of {tuple(VOICE_REASONING_EFFORT_STRENGTH)}"
        )
    return val


def _is_muse_glimmer_brain(brain_model: str) -> bool:
    low = str(brain_model or "").strip().lower()
    return any(tok in low for tok in ("muse-glimmer", "muse_glimmer", "glimmer", "igor"))


def _is_flare_qwen4_direct_audio_route(
    *,
    qwen4_audio_url: Optional[str] = None,
    flare_audio_url: Optional[str] = None,
    flare_audio_enabled: bool = False,
    igor_audio_url: Optional[str] = None,
    brain_model: str = "",
    audio_hidden_size: Optional[int] = None,
    direct_audio_protocol: Optional[str] = None,
) -> bool:
    """Determine whether Direct Neural Audio should use compiled `flare-h7-chimera-audio` (Qwen4 2048-d) vs SGLang with a Muse Glimmer model (6656-d).

    Invariant: the ACTIVE Brain's own metadata (`direct_audio_protocol`, `brain_model`, `hidden_size`)
    ALWAYS wins over passive catalog CLI endpoint URLs so passing both `--chimera-muse-audio-url`
    and `--chimera-qwen4-audio-url` NEVER hijacks Muse-Glimmer (6656-d) onto Qwen4 (2048-d)!
    """
    proto = str(direct_audio_protocol or "").strip().lower()
    if proto == "sglang_precomputed_embeddings":
        return False
    if proto == "flare_audio_embeds":
        return True
    if _is_muse_glimmer_brain(brain_model):
        return False
    if audio_hidden_size is not None and int(audio_hidden_size) == 6656:
        return False
    if str(qwen4_audio_url or "").strip():
        return True
    if flare_audio_enabled and str(flare_audio_url or "").strip():
        return True
    raw_igor = str(igor_audio_url or "").strip().lower()
    if raw_igor:
        if raw_igor.endswith("/generate"):
            return False
        if raw_igor.endswith("/v1/chat/completions") or raw_igor.endswith("/chat/completions"):
            return not _is_muse_glimmer_brain(brain_model)
    if audio_hidden_size is not None and int(audio_hidden_size) == QWEN4_AUDIO_HIDDEN_SIZE:
        return not _is_muse_glimmer_brain(brain_model)
    low = str(brain_model or "").strip().lower()
    if any(tok in low for tok in ("qwen4", "qwen-4", "warmind", "35b")) and not _is_muse_glimmer_brain(brain_model):
        return True
    return False


def _normalize_flare_base_url(url: str) -> str:
    """Normalize a Flare endpoint URL to its origin base (`http://host:port`)."""
    raw = str(url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/v1"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)].rstrip("/")
            break
    return raw


def _try_load_local_qwen4_tokenizer() -> Any:
    """Lazily load local Qwen4 `tokenizer.json` via `tokenizers` if installed (pure-stdlib fallback otherwise)."""
    global _QWEN4_LOCAL_TOKENIZER, _QWEN4_LOCAL_TOKENIZER_CHECKED
    with _QWEN4_LOCAL_TOKENIZER_LOCK:
        if _QWEN4_LOCAL_TOKENIZER_CHECKED:
            return _QWEN4_LOCAL_TOKENIZER
        _QWEN4_LOCAL_TOKENIZER_CHECKED = True
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except Exception:
            return None
        candidates: list[Path] = []
        env_tok = str(os.environ.get("KVDECK_QWEN4_TOKENIZER_JSON") or "").strip()
        if env_tok:
            candidates.append(Path(env_tok))
        hf_hub = str(os.environ.get("HF_HUB_CACHE") or "").strip()
        hf_home = str(os.environ.get("HF_HOME") or "").strip()
        hub_dirs: list[Path] = []
        if hf_hub:
            hub_dirs.append(Path(hf_hub))
        if hf_home:
            hub_dirs.append(Path(hf_home) / "hub")
        for hub_dir in hub_dirs:
            snaps_root = hub_dir / "models--nvidia--Qwen4-35B-A3B-NVFP4" / "snapshots"
            if snaps_root.is_dir():
                for snap in sorted(snaps_root.iterdir(), reverse=True):
                    candidates.append(snap / "tokenizer-compat" / "tokenizer.json")
                    candidates.append(snap / "tokenizer.json")
        for cand in candidates:
            if cand.is_file():
                try:
                    _QWEN4_LOCAL_TOKENIZER = Tokenizer.from_file(str(cand))
                    return _QWEN4_LOCAL_TOKENIZER
                except Exception:
                    continue
        return None


def _qwen4_byte_fallback_encode(text: str) -> list[int]:
    """Deterministic pure-stdlib UTF-8 byte token fallback matching Qwen4's single-byte GPT-2 BPE vocab."""
    ids: list[int] = []
    for b in text.encode("utf-8"):
        if 33 <= b <= 126:
            # Printable ASCII '!' (33) -> 0 .. '~' (126) -> 93 in Qwen4 GPT-2 byte vocab
            ids.append(b - 33)
        elif b == 10:
            ids.append(QWEN4_NEWLINE_TOKEN_ID)
        elif b == 32:
            ids.append(220)  # 'Ġ'
        else:
            ids.append(128 + (b % 128))
    return ids


def encode_qwen4_text_tokens(
    text: str,
    *,
    flare_base_url: Optional[str] = None,
    tokenize_fn: Optional[Any] = None,
    timeout_s: float = 5.0,
) -> list[int]:
    """Encode plain text into exact Qwen4 token IDs (caller hook -> Flare `/tokenize` cache -> local tokenizer -> pure-stdlib fallback)."""
    raw_text = str(text or "")
    if not raw_text:
        return []
    if callable(tokenize_fn):
        return [int(t) for t in tokenize_fn(raw_text)]

    base = _normalize_flare_base_url(flare_base_url or "")
    cache_key = (base, raw_text)
    with _QWEN4_TOKENIZE_CACHE_LOCK:
        cached = _QWEN4_TOKENIZE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    # 1. Query compiled Flare's built-in Rust `/tokenize` endpoint when reachable (exact match, <1ms, cached!)
    if base and _is_allowed_local_endpoint(base):
        try:
            resp = _http_post_json(
                f"{base}/tokenize",
                {"prompt": raw_text, "add_special_tokens": False},
                timeout_s=max(0.5, min(float(timeout_s), 5.0)),
            )
            toks = resp.get("tokens")
            if isinstance(toks, list) and toks:
                ids = [int(t) for t in toks]
                with _QWEN4_TOKENIZE_CACHE_LOCK:
                    if len(_QWEN4_TOKENIZE_CACHE) > 256:
                        _QWEN4_TOKENIZE_CACHE.clear()
                    _QWEN4_TOKENIZE_CACHE[cache_key] = tuple(ids)
                return ids
        except Exception:
            pass

    # 2. Local HF `tokenizers` fast BPE if installed
    local_tok = _try_load_local_qwen4_tokenizer()
    if local_tok is not None:
        try:
            ids = [int(t) for t in local_tok.encode(raw_text, add_special_tokens=False).ids]
            if ids:
                with _QWEN4_TOKENIZE_CACHE_LOCK:
                    if len(_QWEN4_TOKENIZE_CACHE) > 256:
                        _QWEN4_TOKENIZE_CACHE.clear()
                    _QWEN4_TOKENIZE_CACHE[cache_key] = tuple(ids)
                return ids
        except Exception:
            pass

    # 3. Deterministic pure-stdlib byte-token fallback (zero external deps!)
    ids = _qwen4_byte_fallback_encode(raw_text)
    with _QWEN4_TOKENIZE_CACHE_LOCK:
        if len(_QWEN4_TOKENIZE_CACHE) > 256:
            _QWEN4_TOKENIZE_CACHE.clear()
        _QWEN4_TOKENIZE_CACHE[cache_key] = tuple(ids)
    return ids


def _format_direct_audio_system_prompt(
    *,
    b10_facts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    recent_tombstones: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    reasoning_clause: str = "",
    allow_no_reply: bool = True,
) -> str:
    """Build the concise Direct Neural Audio system prompt with active `.kvcore/` facts."""
    user_facts = [
        f
        for f in b10_facts
        if f.get("key") and str(f.get("source") or "") not in ("kvcore_starter", "standing_order")
    ][:12]  # counted after KVDeck's own facts are out: they took the places of the person's
    fact_lines = "; ".join(f"{f['key']}={f['value']}" for f in user_facts)
    tomb_clause = ""
    if recent_tombstones:
        tomb_parts = [
            f"{t['key']}: superseded {t.get('superseded_value')} -> active {t.get('replaced_by')}"
            for t in list(recent_tombstones)[-8:]
            if t.get("key")
        ]
        if tomb_parts:
            tomb_clause = (
                " SUPERSEDED/TOMBSTONED facts (NEVER report superseded values as active): "
                + "; ".join(tomb_parts)
                + "."
            )
    fact_clause = f" Active .kvcore/ facts: ({fact_lines})." if fact_lines else ""
    no_reply_clause = (
        " ONLY if there are ZERO recognizable spoken English words (pure room hum, clicks, or beeps), "
        "reply with ONLY [NO_REPLY]; whenever the user speaks any words or questions, ALWAYS answer them."
        if allow_no_reply
        else " The user deliberately held Push-to-Talk to speak to you — ALWAYS answer their spoken words directly and naturally."
    )
    return (
        f"{reasoning_clause}"
        "You are Chimera Brain running on KVDeck via Direct Neural Audio (PlatoEar). "
        "Listen directly to the user's continuous audio embeddings (framing/prosody tokens around the speech are normal and non-lexical; focus on the spoken words). "
        "Use active .kvcore/ facts ONLY when the user asks about them; "
        "otherwise answer naturally and concisely in spoken English."
        f"{no_reply_clause}"
        f"{fact_clause}{tomb_clause}"
    )


def build_flare_qwen4_direct_audio_request(
    precomputed_payload: Mapping[str, Any],
    *,
    flare_audio_url: str,
    brain_model: str = "WARMIND-Qwen4-35B-A3B-DUO",
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
    available_ctx: Optional[int] = None,
    b10_facts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    recent_tombstones: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    voice_reasoning_effort: str = DEFAULT_VOICE_REASONING_EFFORT,
    placeholder_token_id: int = QWEN4_PLACEHOLDER_TOKEN_ID,
    user_suffix: Optional[str] = None,
    allow_no_reply: bool = True,
    kvlink_brick_ids: Optional[Sequence[str]] = None,
    kvlink_tail_only: bool = False,
    stream: bool = True,
    tokenize_fn: Optional[Any] = None,
) -> tuple[str, dict[str, Any]]:
    """Build an exact compiled `flare-h7-chimera-audio` `/v1/chat/completions` Direct Neural Audio request.

    Strict invariants:
      - Exact `audio_embeds_spans` wire contract (`start_idx`, `num_tokens`, `hidden_size=2048`,
        `dtype="bf16"`, `data_b64`, `placeholder_token_id=248044`) — ZERO unit-RMS rescale!
      - Standing output ceiling: `max_tokens = 262,144` (hard floor `>= 65,536`, ZERO `thinking_token_budget`).
      - Official Qwen4 sampler for thinking on or off (`kvlink.model_settings`), `return_token_ids=True`, `stream=True`.
      - When `voice_reasoning_effort == "off"`: prefills `<think>\\n\\n</think>\\n` right after
        `<|im_start|>assistant\\n` so Qwen4 streams immediate spoken words with 0 `<think>` tokens!
      - Outbound URL is restricted to loopback or private LAN.
    """
    raw_url = str(flare_audio_url or "").strip().rstrip("/")
    if not raw_url or not _is_allowed_local_endpoint(raw_url):
        raise ValueError(f"flare_audio_url must target loopback or private LAN, got {flare_audio_url!r}")
    if not isinstance(precomputed_payload, Mapping):
        raise ValueError("precomputed_payload must be a mapping containing BF16 audio embeddings")
    precomp_b64 = str(
        precomputed_payload.get("precomputed_embeddings_b64")
        or precomputed_payload.get("data_b64")
        or ""
    ).strip()
    if not precomp_b64:
        raise ValueError("precomputed_payload must include non-empty 'precomputed_embeddings_b64' or 'data_b64'")
    num_tokens = int(precomputed_payload.get("num_tokens") or 0)
    hidden_size = int(precomputed_payload.get("hidden_size") or 0)
    if num_tokens <= 0:
        raise ValueError(f"precomputed_payload must specify positive num_tokens, got {num_tokens}")
    if hidden_size != QWEN4_AUDIO_HIDDEN_SIZE:
        raise ValueError(
            f"Flare Qwen4 Direct Neural Audio requires hidden_size={QWEN4_AUDIO_HIDDEN_SIZE}, got {hidden_size}"
        )
    # Fail-closed byte-length verification (without altering or rescaling a single BF16 bit!)
    raw_bytes = base64.b64decode(precomp_b64.encode("ascii"), validate=True)
    expected_bytes = num_tokens * hidden_size * 2
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"BF16 audio payload length {len(raw_bytes)} != num_tokens({num_tokens}) * hidden_size({hidden_size}) * 2 ({expected_bytes})"
        )

    effort = normalize_voice_reasoning_effort(voice_reasoning_effort)
    thinking_off = effort == "off"
    qwen4_effort_label = "off" if thinking_off else ("high" if effort == "medium" else effort)
    reasoning_clause = f"Reasoning effort is set to {qwen4_effort_label}.\n"
    sys_prompt = _format_direct_audio_system_prompt(
        b10_facts=b10_facts,
        recent_tombstones=recent_tombstones,
        reasoning_clause=reasoning_clause,
        allow_no_reply=allow_no_reply,
    )

    flare_base = _normalize_flare_base_url(raw_url)
    target_url = (
        raw_url
        if raw_url.endswith("/v1/chat/completions") or raw_url.endswith("/chat/completions")
        else f"{flare_base}/v1/chat/completions"
    )

    sys_ids = encode_qwen4_text_tokens(sys_prompt, flare_base_url=flare_base, tokenize_fn=tokenize_fn)
    prefix_ids: list[int] = [
        QWEN4_IM_START_TOKEN_ID,
        QWEN4_ROLE_SYSTEM_TOKEN_ID,
        QWEN4_NEWLINE_TOKEN_ID,
        *sys_ids,
        QWEN4_IM_END_TOKEN_ID,
        QWEN4_NEWLINE_TOKEN_ID,
        QWEN4_IM_START_TOKEN_ID,
        QWEN4_ROLE_USER_TOKEN_ID,
        QWEN4_NEWLINE_TOKEN_ID,
    ]
    audio_start_idx = len(prefix_ids)

    suffix_ids: list[int] = []
    if user_suffix is None:
        clean_user_suffix = ""
    else:
        clean_user_suffix = str(user_suffix).strip()
    if clean_user_suffix:
        suffix_ids.append(QWEN4_NEWLINE_TOKEN_ID)
        suffix_ids.extend(
            encode_qwen4_text_tokens(clean_user_suffix, flare_base_url=flare_base, tokenize_fn=tokenize_fn)
        )
    suffix_ids.extend(
        [
            QWEN4_IM_END_TOKEN_ID,
            QWEN4_NEWLINE_TOKEN_ID,
            QWEN4_IM_START_TOKEN_ID,
            QWEN4_ROLE_ASSISTANT_TOKEN_ID,
            QWEN4_NEWLINE_TOKEN_ID,
        ]
    )
    if thinking_off:
        # Prefill `<think>\n\n</think>\n` so Qwen4 streams immediate spoken words with 0 `<think>` tokens!
        suffix_ids.extend(QWEN4_THINK_OFF_PREFILL_IDS)

    prompt_token_ids = prefix_ids + [int(placeholder_token_id)] * num_tokens + suffix_ids

    req_max = max(HARD_MIN_BRAIN_MAX_TOKENS, int(max_tokens))
    if available_ctx is not None and int(available_ctx) > 0:
        eff_max = min(req_max, max(HARD_MIN_BRAIN_MAX_TOKENS, int(available_ctx)))
    else:
        eff_max = req_max

    payload: dict[str, Any] = {
        "model": str(brain_model or "WARMIND-Qwen4-35B-A3B-DUO"),
        "prompt_token_ids": prompt_token_ids,
        "max_tokens": eff_max,
        **sampling_for("qwen4", DIRECT if effort == "off" else THINKING),
        "return_token_ids": True,
        "stream": bool(stream),
        "audio_embeds_spans": [
            {
                "start_idx": int(audio_start_idx),
                "num_tokens": int(num_tokens),
                "hidden_size": int(hidden_size),
                "dtype": "bf16",
                "data_b64": precomp_b64,
                "placeholder_token_id": int(placeholder_token_id),
            }
        ],
    }
    if kvlink_brick_ids:
        payload["kvlink_brick_ids"] = [str(b) for b in kvlink_brick_ids]
        payload["kvlink_tail_only"] = bool(kvlink_tail_only)
    return target_url, payload


def _platoear_data_url(payload: Mapping[str, Any]) -> str:
    parts = [f"num_tokens={int(payload['num_tokens'])}", f"hidden_size={int(payload['hidden_size'])}"]
    digest = str(payload.get("hash_feature_digest") or "").strip()
    if digest:
        parts.append(f"sha256={digest}")
    return f"data:application/x-platoear-bf16;{';'.join(parts)};base64,{str(payload['precomputed_embeddings_b64']).strip()}"


def build_igor_direct_audio_request(
    precomputed_payload: Mapping[str, Any],
    *,
    igor_audio_url: str,
    brain_model: str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
    available_ctx: Optional[int] = None,
    b10_facts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    recent_tombstones: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
    voice_reasoning_effort: str = DEFAULT_VOICE_REASONING_EFFORT,
    allow_no_reply: bool = True,
    conversation: Sequence[Mapping[str, Any]] = (),
    stream: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Build a genuine SGLang Direct Neural Audio request (`precomputed_embeddings_b64` + `<|patch|>`).

    Strict invariants:
      - Direct Neural Audio only (zero ASR/transcript text injection).
      - `max_tokens` obeys standing ceiling `min(max(65536, max_tokens), available_ctx)` with zero `thinking_token_budget`.
      - Muse-Glimmer native `Reasoning strength: {8|32|256|512}.` + `<|start|>assistant` suffix so
        `to=self<|message|>...<|eom|>` thinking and `to=user<|message|>...<|eot|>` speech split cleanly.
      - Outbound URL is restricted to loopback or private LAN.

    `conversation` holds earlier turns, oldest first: `{"payload": <what the ear returned>, "reply": <what was
    said back>}`. The model hears those recordings again, so it remembers without a transcript.
    """
    raw_url = str(igor_audio_url or "").strip().rstrip("/")
    if not raw_url or not _is_allowed_local_endpoint(raw_url):
        raise ValueError(f"The audio address of the model server must be on this computer or in the private network, got {igor_audio_url!r}")
    if not isinstance(precomputed_payload, Mapping) or not str(
        precomputed_payload.get("precomputed_embeddings_b64") or ""
    ).strip():
        raise ValueError("precomputed_payload must include non-empty 'precomputed_embeddings_b64'")
    num_tokens = int(precomputed_payload.get("num_tokens") or 0)
    hidden_size = int(precomputed_payload.get("hidden_size") or 0)
    if num_tokens <= 0 or hidden_size <= 0:
        raise ValueError(
            f"precomputed_payload must specify positive num_tokens and hidden_size, got ({num_tokens}, {hidden_size})"
        )

    effort = normalize_voice_reasoning_effort(voice_reasoning_effort)
    thinking_enabled = effort != "off"
    reasoning_strength = VOICE_REASONING_EFFORT_STRENGTH[effort]

    # RFC-2397 data URL accepted natively by SGLang's strict `/generate` image_data schema
    # and decoded directly by `MuseGlimmerDirectAudioOverlayMixin` on SGLang.
    platoear_data_url = _platoear_data_url(precomputed_payload)
    earlier = [t for t in conversation if int((t.get("payload") or {}).get("hidden_size") or 0) == hidden_size]
    audio_urls = [_platoear_data_url(t["payload"]) for t in earlier] + [platoear_data_url]
    # A reply is plain text. Strip anything that looks like one of the model's own markers.
    replies = [re.sub(r"<\|[^|>]*\|>", "", str(t.get("reply") or "")).strip() for t in earlier]

    is_muse = any(tok in str(brain_model or "").lower() for tok in ("muse-glimmer", "muse_glimmer", "glimmer", "igor"))
    req_max = max(HARD_MIN_BRAIN_MAX_TOKENS, int(max_tokens))
    if available_ctx is not None and int(available_ctx) > 0:
        eff_max = min(req_max, int(available_ctx))
    elif is_muse:
        # Clamp cleanly inside a server's 124k live KV pool while preserving >= 65,536 floor
        eff_max = min(req_max, 120_000)
    else:
        eff_max = req_max

    reasoning_clause = (
        f"Reasoning strength: {reasoning_strength}.\n"
        if (is_muse and thinking_enabled)
        else ""
    )
    sys_prompt = _format_direct_audio_system_prompt(
        b10_facts=b10_facts,
        recent_tombstones=recent_tombstones,
        reasoning_clause=reasoning_clause,
        allow_no_reply=allow_no_reply,
    )
    top_k = 64 if is_muse else 20

    if raw_url.endswith("/v1/chat/completions") or raw_url.endswith("/chat/completions"):
        return raw_url, {
            "model": str(brain_model),
            "max_tokens": eff_max,
            "messages": [
                {"role": "system", "content": sys_prompt},
                *(m for r in replies for m in ({"role": "user", "content": "<|patch|>"}, {"role": "assistant", "content": r})),
                {"role": "user", "content": "<|patch|>"},
            ],
            "image_data": audio_urls,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": top_k,
            "stream": bool(stream),
        }

    target_url = raw_url if raw_url.endswith("/generate") else f"{raw_url}/generate"
    # True Thinking: Off on Muse-Glimmer (Table 217A `conv_qa_direct`):
    # prefill `<|start|>assistant to=user<|message|>` directly to skip `to=self` completely!
    assistant_suffix = (
        "<|start|>assistant"
        if (is_muse and thinking_enabled)
        else "<|start|>assistant to=user<|message|>"
    )
    prompt_text = (
        f"<|begin_of_text|><|start|>system<|message|>{sys_prompt}<|eot|>"
        + "".join(
            f"<|start|>user<|message|><|patch|><|eot|><|start|>assistant to=user<|message|>{r}<|eot|>" for r in replies
        )
        + f"<|start|>user<|message|><|patch|><|eot|>"
        f"{assistant_suffix}"
    )
    sampling_params: dict[str, Any] = {
        "max_new_tokens": eff_max,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": top_k,
    }
    if is_muse:
        sampling_params["skip_special_tokens"] = False
    return target_url, {
        "text": prompt_text,
        "image_data": audio_urls,
        "sampling_params": sampling_params,
        "return_logprob": False,
        "stream": bool(stream),
    }


def build_igor_recording_request(
    precomputed_payload: Mapping[str, Any],
    instruction: str,
    *,
    igor_audio_url: str,
    brain_model: str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
    available_ctx: Optional[int] = None,
    greedy: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Ask the brain something about one recording it has already heard, Thinking: Off.

    The layout is the one the ear was trained and tested with: the sound, then the instruction on the next line,
    no system prompt. `greedy` is how the word errors were measured.
    """
    raw_url = str(igor_audio_url or "").strip().rstrip("/")
    if not raw_url or not _is_allowed_local_endpoint(raw_url):
        raise ValueError(f"The audio address of the model server must be on this computer or in the private network, got {igor_audio_url!r}")
    instruction = re.sub(r"<\|[^|>]*\|>", "", str(instruction or "")).strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
    is_muse = _is_muse_glimmer_brain(brain_model)
    req_max = max(HARD_MIN_BRAIN_MAX_TOKENS, int(max_tokens))
    if available_ctx is not None and int(available_ctx) > 0:
        eff_max = min(req_max, max(HARD_MIN_BRAIN_MAX_TOKENS, int(available_ctx)))
    else:
        eff_max = min(req_max, 120_000) if is_muse else req_max
    audio_urls = [_platoear_data_url(precomputed_payload)]
    temperature = 0.0 if greedy else 1.0
    top_k = 64 if is_muse else 20
    if raw_url.endswith("/chat/completions"):
        return raw_url, {
            "model": str(brain_model),
            "max_tokens": eff_max,
            "messages": [{"role": "user", "content": f"<|patch|>\n{instruction}"}],
            "image_data": audio_urls,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": top_k,
            "stream": True,
        }
    sampling_params: dict[str, Any] = {
        "max_new_tokens": eff_max,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": top_k,
    }
    if is_muse:
        sampling_params["skip_special_tokens"] = False
    return raw_url if raw_url.endswith("/generate") else f"{raw_url}/generate", {
        "text": f"<|begin_of_text|><|start|>user<|message|><|patch|>\n{instruction}<|eot|>"
        "<|start|>assistant to=user<|message|>",
        "image_data": audio_urls,
        "sampling_params": sampling_params,
        "return_logprob": False,
        "stream": True,
    }


def _going_round_in_circles(text: str) -> bool:
    """True when the last 4,000 characters are nearly all repetition. Greedy decoding can do that without end."""
    tail = text[-4000:].encode("utf-8")
    return len(text) >= 4000 and len(zlib.compress(tail, 9)) < 0.12 * len(tail)


def build_voice_greeting_llm_request(
    *,
    target_base_url: str,
    brain_model: str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS,
    available_ctx: Optional[int] = None,
    soul_name: str = "KVDeck Assistant",
    soul_description: str = "",
    soul_principles: Sequence[str] = (),
    voice_reasoning_effort: str = DEFAULT_VOICE_REASONING_EFFORT,
    allow_no_reply: bool = True,
    stream: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Build a super-fast 1-sentence opening greeting LLM request (honors Qwen4 Thinking: Off & Muse Glimmer strength 8)."""
    raw_url = str(target_base_url or "").strip().rstrip("/")
    if not raw_url or not _is_allowed_local_endpoint(raw_url):
        raise ValueError(f"target_base_url must target loopback or private LAN, got {target_base_url!r}")
    is_muse = _is_muse_glimmer_brain(brain_model)
    effort = normalize_voice_reasoning_effort(voice_reasoning_effort)
    req_max = max(HARD_MIN_BRAIN_MAX_TOKENS, int(max_tokens))
    if available_ctx is not None and int(available_ctx) > 0:
        eff_max = min(req_max, max(HARD_MIN_BRAIN_MAX_TOKENS, int(available_ctx)))
    elif is_muse:
        eff_max = min(req_max, 120_000)
    else:
        eff_max = req_max

    principles = [str(p).strip() for p in soul_principles if str(p or "").strip()][:3]
    persona_bits = [f"You are {str(soul_name or 'KVDeck Assistant').strip()}."]
    if str(soul_description or "").strip():
        persona_bits.append(str(soul_description).strip())
    if principles:
        persona_bits.append("Core principles: " + "; ".join(principles) + ".")
    persona_str = " ".join(persona_bits)
    thinking_enabled = effort != "off"
    reasoning_clause = (
        f"Reasoning strength: {VOICE_REASONING_EFFORT_STRENGTH['low']}.\n"
        if (is_muse and thinking_enabled)
        else ""
    )
    sys_prompt = (
        f"{reasoning_clause}{persona_str} "
        "Respond with a brief, natural 4-to-8 word spoken voice greeting in character to open the voice session."
    )
    user_prompt = "Greet the person with a brief, natural 4-to-8 word spoken voice greeting in character to open the voice session."
    sampling = sampling_for("muse-glimmer" if is_muse else str(brain_model), THINKING if thinking_enabled else DIRECT)

    if raw_url.endswith("/generate"):
        assistant_suffix = (
            "<|start|>assistant"
            if (is_muse and thinking_enabled)
            else "<|start|>assistant to=user<|message|>"
        )
        prompt_text = (
            f"<|begin_of_text|><|start|>system<|message|>{sys_prompt}<|eot|>"
            f"<|start|>user<|message|>{user_prompt}<|eot|>"
            f"{assistant_suffix}"
        )
        sampling_params: dict[str, Any] = {
            "max_new_tokens": eff_max,
            **sampling,
        }
        if is_muse:
            sampling_params["skip_special_tokens"] = False
        return raw_url, {
            "text": prompt_text,
            "sampling_params": sampling_params,
            "return_logprob": False,
            "stream": bool(stream),
        }

    chat_url = (
        raw_url
        if raw_url.endswith("/v1/chat/completions") or raw_url.endswith("/chat/completions")
        else (f"{raw_url}/chat/completions" if raw_url.endswith("/v1") else f"{raw_url}/v1/chat/completions")
    )
    body: dict[str, Any] = {
        "model": str(brain_model),
        "max_tokens": eff_max,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **sampling,
        "stream": bool(stream),
    }
    if not is_muse and effort == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return chat_url, body


@dataclass(frozen=True)
class OrganEndpointConfig:
    """Optional live HTTP endpoints for the 6 Chimera organs (`None` = loopback/off)."""

    ear_url: Optional[str] = None
    reflex_url: Optional[str] = None
    brain_url: Optional[str] = None
    igor_audio_url: Optional[str] = None
    qwen4_audio_url: Optional[str] = None
    memory_url: Optional[str] = None
    mouth_url: Optional[str] = None
    world_url: Optional[str] = None
    brain_model: str = "Qwen4-35B-A3B"
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS
    request_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if int(self.max_tokens) < HARD_MIN_BRAIN_MAX_TOKENS:
            raise ValueError(
                f"OrganEndpointConfig.max_tokens ({self.max_tokens}) must be >= {HARD_MIN_BRAIN_MAX_TOKENS}"
            )
        for field_name in (
            "ear_url",
            "reflex_url",
            "brain_url",
            "igor_audio_url",
            "qwen4_audio_url",
            "memory_url",
            "mouth_url",
            "world_url",
        ):
            val = getattr(self, field_name)
            if val is not None and not _is_allowed_local_endpoint(val):
                raise ValueError(
                    f"OrganEndpointConfig.{field_name} must target loopback or private LAN, got {val!r}"
                )


def analyze_pcm16_bytes(pcm_bytes: bytes) -> dict[str, Any]:
    """Compute exact RMS, peak, dBFS, and digital-silence verdict on mono PCM16 bytes."""
    if not pcm_bytes:
        return {"samples": 0, "rms": 0.0, "peak": 0.0, "dbfs": -120.0, "digital_silence": True}
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return {"samples": 0, "rms": 0.0, "peak": 0.0, "dbfs": -120.0, "digital_silence": True}
    arr = array("h")
    arr.frombytes(pcm_bytes[:usable])
    n = len(arr)
    sum_sq = 0.0
    peak_abs = 0
    for s in arr:
        a = -s if s < 0 else s
        if a > peak_abs:
            peak_abs = a
        nf = s / 32768.0
        sum_sq += nf * nf
    rms = math.sqrt(sum_sq / n) if n else 0.0
    peak = peak_abs / 32768.0
    dbfs = 20.0 * math.log10(max(rms, 1e-6))
    return {
        "samples": n,
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "dbfs": round(dbfs, 2),
        "digital_silence": bool(peak_abs == 0),
    }


def synthesize_loopback_wav_24khz(
    spoken_text: str,
    *,
    sample_rate: int = DEFAULT_MOUTH_SAMPLE_RATE,
    base_freq_hz: float = 330.0,
) -> tuple[bytes, float]:
    """Generate a crisp, short deterministic `24 kHz` mono PCM16 WAV for CPU loopback mode."""
    words = [w for w in re.split(r"\s+", spoken_text.strip()) if w]
    dur_s = max(0.18, min(0.75, 0.14 + 0.04 * len(words)))
    n_samples = int(sample_rate * dur_s)
    fade = max(1, int(sample_rate * 0.02))
    buf = io.BytesIO()
    samples = bytearray(n_samples * 2)
    two_pi = 2.0 * math.pi
    for i in range(n_samples):
        t = i / sample_rate
        # Gentle two-tone earcon envelope (warm fifth: f0 + 1.5*f0)
        env = 1.0
        if i < fade:
            env = i / fade
        elif i > n_samples - fade:
            env = max(0.0, (n_samples - i) / fade)
        sig = 0.18 * env * (
            0.70 * math.sin(two_pi * base_freq_hz * t)
            + 0.30 * math.sin(two_pi * (base_freq_hz * 1.5) * t)
        )
        val = max(-32767, min(32767, int(sig * 32767.0)))
        struct.pack_into("<h", samples, i * 2, val)

    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return buf.getvalue(), round(dur_s * 1000.0, 2)


def _http_post_json(url: str, payload: Mapping[str, Any], *, timeout_s: float = 15.0) -> dict[str, Any]:
    raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read(4096).decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        raise RuntimeError(f"HTTP Error {exc.code}: {exc.reason} ({err_body[:200]})") from None

    with resp_cm as resp:
        data = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(data) if data.strip() else {}
    return parsed if isinstance(parsed, dict) else {"result": parsed}


def _has_tool_channel(frame: Mapping[str, Any]) -> bool:
    choices = frame.get("choices")
    return bool(frame.get("tool_calls")) or (isinstance(choices, list) and any(
        isinstance(c, Mapping) and any(
            isinstance(c.get(key), Mapping) and bool(c[key].get("tool_calls")) for key in ("message", "delta")
        ) for c in choices
    ))


def _http_post_sse_or_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 120.0,
    on_delta: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None,
    direct_answer_mode: bool = False,
) -> dict[str, Any]:
    """POST to SGLang `/generate` or OpenAI `/v1/chat/completions` with live SSE streaming + JSON fallback.

    Supports:
      - SGLang `/generate` SSE (`data: {"text": ...}` cumulative OR incremental chunks + `data: [DONE]`)
      - OpenAI `/v1/chat/completions` SSE (`choices[0].delta.content` / `reasoning_content`)
      - Non-streaming `application/json` fallback (e.g. mock test endpoints or non-streaming backends)
      - `direct_answer_mode=True` when Thinking: Off prefilled `to=user<|message|>` or `<think>\\n\\n</think>\\n`
    """
    raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        },
        method="POST",
    )
    parser = StreamingThoughtAnswerParser(initial_state="answer" if direct_answer_mode else "init")
    raw_text_acc = ""
    raw_reasoning_acc = ""
    token_ids: list[int] = []
    last_chunk: dict[str, Any] = {}
    chunk_count = 0
    streamed_sse = False
    # Preserve the real tool channel across deltas, including a trailing usage frame.
    wire_records: list[str] = []
    saw_calls = False
    stream_done = False
    stream_invalid = False

    def _emit(t_delta: str, a_delta: str) -> None:
        if on_delta is not None and (t_delta or a_delta):
            on_delta(t_delta, a_delta)

    def _merge_ids(raw_ids: Any) -> None:
        if not isinstance(raw_ids, list):
            return
        ints = [int(t) for t in raw_ids if isinstance(t, int)]
        if not ints:
            return
        if len(ints) >= len(token_ids) and ints[: len(token_ids)] == token_ids:
            token_ids[:] = ints
        else:
            token_ids.extend(ints)

    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read(4096).decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        raise RuntimeError(f"HTTP Error {exc.code}: {exc.reason} ({err_body[:200]})") from None

    with resp_cm as resp:
        ctype = str(resp.headers.get("Content-Type") or "").lower()
        first_line = resp.readline()
        first_decoded = first_line.decode("utf-8", errors="replace") if first_line else ""
        is_sse = ("text/event-stream" in ctype) or first_decoded.lstrip().startswith(("data:", "event:", ":"))

        if not is_sse:
            rest = resp.read().decode("utf-8", errors="replace")
            full_body = first_decoded + rest
            parsed = json.loads(full_body) if full_body.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"result": parsed}
            saw_calls = _has_tool_channel(parsed)
            raw_content = ""
            reasoning_content = ""
            if isinstance(parsed.get("choices"), list) and parsed["choices"]:
                c0 = parsed["choices"][0]
                if isinstance(c0, Mapping):
                    msg = c0.get("message") or {}
                    raw_content = str(msg.get("content") or c0.get("text") or "")
                    reasoning_content = str(
                        msg.get("reasoning_content") or msg.get("reasoning") or ""
                    ).strip()
                    _merge_ids(c0.get("token_ids") or parsed.get("output_ids") or parsed.get("token_ids"))
            else:
                raw_content = str(parsed.get("text") or parsed.get("content") or "")
                meta_info = parsed.get("meta_info") if isinstance(parsed.get("meta_info"), Mapping) else {}
                _merge_ids(
                    parsed.get("output_ids")
                    or meta_info.get("output_ids")
                    or parsed.get("token_ids")
                )
            if reasoning_content:
                _emit(reasoning_content, "")
            t_d, a_d = parser.feed(raw_content)
            _emit(t_d, a_d)
            t_f, a_f = parser.finish()
            _emit(t_f, a_f)
            raw_combined = (
                f"<think>{reasoning_content}</think>\n{raw_content}"
                if reasoning_content and "<think>" not in raw_content.lower()
                else raw_content
            )
            return {
                "raw_content": raw_combined,
                "token_ids": token_ids,
                "raw_response": parsed,
                "streamed": False,
                **({"tool_wire": [full_body]} if saw_calls else {}),
            }

        streamed_sse = True
        pending_line: Optional[str] = first_decoded
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            if pending_line is not None:
                line = pending_line
                pending_line = None
            else:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace")

            stripped = line.strip()
            if not stripped or stripped.startswith(":") or stripped.startswith("event:"):
                continue
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if data_str == "[DONE]":
                stream_done = True
                break
            if not data_str:
                continue
            wire_records.append(data_str)
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                stream_invalid = True
                continue
            if not isinstance(chunk, dict):
                stream_invalid = True
                continue
            saw_calls |= _has_tool_channel(chunk)
            last_chunk = chunk
            chunk_count += 1

            if isinstance(chunk.get("choices"), list) and chunk["choices"]:
                c0 = chunk["choices"][0]
                if isinstance(c0, Mapping):
                    delta_obj = c0.get("delta") if isinstance(c0.get("delta"), Mapping) else (c0.get("message") or {})
                    r_delta = str(delta_obj.get("reasoning_content") or delta_obj.get("reasoning") or "")
                    c_delta = str(delta_obj.get("content") or c0.get("text") or "")
                    _merge_ids(c0.get("token_ids") or chunk.get("output_ids") or chunk.get("token_ids"))
                    if r_delta:
                        raw_reasoning_acc += r_delta
                        _emit(r_delta, "")
                    if c_delta:
                        raw_text_acc += c_delta
                        t_d, a_d = parser.feed(c_delta)
                        _emit(t_d, a_d)
            else:
                cur_text = str(chunk.get("text") if chunk.get("text") is not None else chunk.get("content") or "")
                meta_info = chunk.get("meta_info") if isinstance(chunk.get("meta_info"), Mapping) else {}
                _merge_ids(
                    chunk.get("output_ids")
                    or meta_info.get("output_ids")
                    or chunk.get("token_ids")
                )
                if cur_text:
                    # Handle BOTH cumulative SGLang `/generate` text chunks AND incremental delta chunks
                    if raw_text_acc and cur_text.startswith(raw_text_acc):
                        inc = cur_text[len(raw_text_acc) :]
                        raw_text_acc = cur_text
                    else:
                        inc = cur_text
                        raw_text_acc += cur_text
                    if inc:
                        t_d, a_d = parser.feed(inc)
                        _emit(t_d, a_d)

    t_f, a_f = parser.finish()
    _emit(t_f, a_f)
    raw_combined = (
        f"<think>{raw_reasoning_acc}</think>\n{raw_text_acc}"
        if raw_reasoning_acc and "<think>" not in raw_text_acc.lower()
        else raw_text_acc
    )
    return {
        "raw_content": raw_combined,
        "token_ids": token_ids,
        "raw_response": last_chunk,
        "sse_chunk_count": chunk_count,
        **({"tool_wire": wire_records, "tool_done": stream_done, "tool_invalid": stream_invalid}
           if saw_calls else {}),
        "streamed": streamed_sse,
    }


class ChimeraDaemon:
    """Six-organ Path-B voice orchestrator (`chimerad`) with loopback CPU mode."""

    def __init__(
        self,
        *,
        mode: str = "loopback_echo",
        endpoints: OrganEndpointConfig | None = None,
        kernel: Any | None = None,
        config: SpeculativeTurnConfig | None = None,
        streaming_config: StreamingTTSConfig | None = None,
        session_id: str = "kvdeck-chimera-session",
        flare_audio_url: Optional[str] = DEFAULT_FLARE_AUDIO_URL,
        flare_audio_enabled: bool = False,
        ear_bridge_version: str = DEFAULT_EAR_BRIDGE_VERSION,
        duplex_jepa_version: str = DEFAULT_DUPLEX_JEPA_VERSION,
        detached_sad_gate: bool = DEFAULT_DETACHED_SAD_GATE_ENABLED,
        onset_guard_enabled: bool = True,
        steerspeech_affect: str = "calm",
        steerspeech_alpha: float = 0.0,
        audit_dir: Optional[str] = None,
        kvcore_dir: Optional[str] = None,
    ) -> None:
        if mode not in ("loopback_echo", "live"):
            raise ValueError(f"Unsupported chimerad mode={mode!r}; expected 'loopback_echo' or 'live'")
        eff_flare_url = str(flare_audio_url or DEFAULT_FLARE_AUDIO_URL).strip().rstrip("/")
        if not _is_allowed_local_endpoint(eff_flare_url):
            raise ValueError(
                f"flare_audio_url must target loopback or private LAN, got {flare_audio_url!r}"
            )
        self.mode = mode
        self.endpoints = endpoints or OrganEndpointConfig()
        if self.endpoints.qwen4_audio_url:
            eff_flare_url = str(self.endpoints.qwen4_audio_url).strip().rstrip("/")
            flare_audio_enabled = True
        self.kernel = kernel
        self.clock = SessionClock(session_id)
        self.cancellation = CancellationRegistry()
        self.streaming_config = streaming_config or StreamingTTSConfig()
        self.controller = SpeculativeListeningController(
            config=config or SpeculativeTurnConfig(max_output_tokens=self.endpoints.max_tokens),
            clock=self.clock,
            cancellation=self.cancellation,
        )
        self._lock = threading.RLock()
        self._flare_audio_url = eff_flare_url
        self._flare_audio_enabled = bool(flare_audio_enabled)
        self._flare_audit_dir = audit_dir
        self.organ_registry = PlatoEarCartridgeRegistry()
        self.ear_bridge = PluggableEarBridge(
            version=ear_bridge_version,
            ear_http_url=self.endpoints.ear_url,
            registry=self.organ_registry,
            detached_sad_gate=bool(detached_sad_gate),
        )
        self.brick_guard = (
            kernel.brick_mount_guard
            if (kernel is not None and hasattr(kernel, "brick_mount_guard"))
            else FailClosedBrickMountGuard()
        )
        self.retconshear = RetconShearB10Ledger(kvcore_dir=kvcore_dir)
        self.rollback_manager = RetconRollbackManager(
            retconshear_ledger=self.retconshear,
        )
        self.duplex_reflex = DuplexJepaReflexHook(
            version=duplex_jepa_version,
            tau_yield=float(self.controller.config.duplex_tau_yield),
            tau_backchannel=float(self.controller.config.duplex_tau_backchannel),
            tau_barge=float(self.controller.config.duplex_tau_barge),
            reflex_http_url=self.endpoints.reflex_url,
            session_id=session_id,
            retconshear=self.retconshear,
        )
        self._direct_audio_audit_log: list[dict[str, Any]] = []
        self._recording_shelf = RecordingShelf()  # recent recordings of each voice session, in memory only
        self._onset_guard_enabled = bool(onset_guard_enabled)
        self.onset_guard = OnsetBreathChimeGuard()
        self.steerspeech_clamp = SteerSpeechCH3v3DialClamp()
        self._steerspeech_verdict = self.steerspeech_clamp.clamp(steerspeech_affect, steerspeech_alpha)
        init_scales = {axis: 0.0 for axis in STEERSPEECH_DIAL_AXES}
        if self._steerspeech_verdict.affect in init_scales:
            init_scales[self._steerspeech_verdict.affect] = self._steerspeech_verdict.requested_alpha
        self._steering_scales_8: dict[str, Any] = self.steerspeech_clamp.clamp_steering_scales_8(init_scales)
        self._mouth_mode: str = "moss_realtime"
        self._ear_adapter_id: Optional[str] = None
        self._ear_hidden_size_override: Optional[int] = None
        self._ear_enforce_unit_rms: Optional[bool] = None
        self._catalog_igor_audio_url: Optional[str] = self.endpoints.igor_audio_url
        self._catalog_qwen4_audio_url: Optional[str] = self.endpoints.qwen4_audio_url
        self._active_direct_audio_protocol: Optional[str] = None
        self._audio_in_mode: str = "neural_link"
        self._mouth_enabled: bool = True
        self._reflex_enabled: bool = True
        self._voice_reasoning_effort: str = DEFAULT_VOICE_REASONING_EFFORT
        self._voice_packet_mode: str = "full_packet"  # full_packet (default) | clean_speech (strip 8 unaligned v5 prefix toks)
        self._include_xray: bool = False  # Opt-in Neural Link X-Ray (Developer Mode only, zero overhead when off)
        self._mouth_stream_client: Optional[StatefulMouthStreamClient] = None
        self._greeting_mode: str = DEFAULT_VOICE_GREETING_MODE
        self._greeting_text: str = DEFAULT_VOICE_GREETING_TEXT
        self._active_ws_sessions: dict[str, DirectAudioSkydiveSession] = {}
        self.flare_client = FlareAudioEmbedsClient(
            base_url=self._flare_audio_url,
            model=self.endpoints.brain_model,
            max_tokens=self.endpoints.max_tokens,
            audit_dir=audit_dir,
            ear_bridge_version=self.ear_bridge.active_version,
            duplex_jepa_version=self.duplex_reflex.version,
        )
        self._b10_facts: dict[str, dict[str, Any]] = {}
        self._b10_tombstones: list[dict[str, Any]] = []
        self._transcript_history: list[dict[str, Any]] = []
        self._chunk_counter = 0
        self._last_latency: dict[str, Any] = {
            "ttfa_ms": None,
            "eos_to_pcm16_ms": None,
            "total_ms": None,
            "profile_id": self.streaming_config.profile_id,
        }
        self._voice_pack: dict[str, Any] = {
            "source_name": "default_studio_pack",
            "custom_loaded": False,
            "active_persona": self.streaming_config.persona_preset,
            "minted_personas": sorted(DEFAULT_PERSONA_PRESETS.keys()),
            "duration_s": 0.0,
            "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
        }
        self._direct_audio_config: dict[str, Any] = {
            "transport_mode": "direct_audio_ws",
            "ws_url": "ws://127.0.0.1:8780/ws/chimera",
            "ws_direct_audio_path": "/ws/studio/chimera/direct_audio",
            "ws_atomic_frame_ms": ATOMIC_WS_FRAME_MS,
            "frame_ms": 80,
            "organ_tick_ms": float(self.duplex_reflex.tick_ms),
            "duplex_version": self.duplex_reflex.version,
            "detached_sad_gate": bool(self.ear_bridge.detached_sad_gate),
            "mouth_engine": "moss_tts_realtime",
            "mouth_mode": self._mouth_mode,
            "aec_loopback_enabled": True,
            "aec_erle_db": None,
            "direct_audio_enforced": True,
        }
        self._descriptors = self._build_descriptors()

        # Seed default starter B10 facts so Studio displays live grounding immediately
        self.upsert_b10_fact("policy_file", "ci/pr_812_policy.yaml", source="kvcore_starter")
        self.upsert_b10_fact("active_promo", "FLASH50", source="kvcore_starter")
        self.upsert_b10_fact("brain_max_tokens", str(self.endpoints.max_tokens), source="standing_order")

    @classmethod
    def from_kernel(
        cls,
        kernel: Any,
        *,
        mode: str = "auto",
        ear_url: Optional[str] = None,
        mouth_url: Optional[str] = None,
        reflex_url: Optional[str] = None,
        igor_audio_url: Optional[str] = None,
        qwen4_audio_url: Optional[str] = None,
        config: SpeculativeTurnConfig | None = None,
        session_id: str = "kvdeck-chimera-session",
    ) -> "ChimeraDaemon":
        """Build a `ChimeraDaemon` bound to a `StudioKernel`, auto-wiring a live HTTP Brain when available.

        CLI audio endpoint flags (`igor_audio_url`, `qwen4_audio_url`) are stored in the catalog
        and activated strictly according to the active Brain's own protocol/hidden_size (never hijacking).
        """
        daemon = cls(
            mode="loopback_echo" if mode != "live" else "live",
            endpoints=OrganEndpointConfig(
                ear_url=ear_url,
                reflex_url=reflex_url,
                igor_audio_url=None,
                qwen4_audio_url=None,
                mouth_url=mouth_url,
            ),
            kernel=kernel,
            config=config,
            session_id=session_id,
            flare_audio_url=qwen4_audio_url or DEFAULT_FLARE_AUDIO_URL,
            flare_audio_enabled=False,
        )
        daemon.sync_from_kernel(
            kernel,
            mode=mode,
            ear_url=ear_url,
            mouth_url=mouth_url,
            reflex_url=reflex_url,
            igor_audio_url=igor_audio_url,
            qwen4_audio_url=qwen4_audio_url,
        )
        return daemon

    def sync_from_kernel(
        self,
        kernel: Any,
        *,
        mode: str = "auto",
        ear_url: Optional[str] = None,
        mouth_url: Optional[str] = None,
        reflex_url: Optional[str] = None,
        igor_audio_url: Optional[str] = None,
        qwen4_audio_url: Optional[str] = None,
        direct_audio_protocol: Optional[str] = None,
    ) -> dict[str, Any]:
        """Auto-wire or refresh the live Brain & Direct Neural Audio organs from `StudioKernel.adapter`.

        Active Brain's own metadata (`model_id`, `hidden_size`, `direct_audio_protocol`) ALWAYS wins:
        passing both `igor_audio_url` and `qwen4_audio_url` registers both in the catalog while routing
        live voice strictly to the endpoint matching the active Brain!
        """
        if mode not in ("auto", "loopback_echo", "live"):
            raise ValueError(f"Unsupported chimerad sync mode={mode!r}; expected 'auto', 'loopback_echo', or 'live'")
        self.kernel = kernel
        eff_ear = ear_url if ear_url is not None else self.endpoints.ear_url
        eff_mouth = mouth_url if mouth_url is not None else self.endpoints.mouth_url
        eff_reflex = reflex_url if reflex_url is not None else self.endpoints.reflex_url
        eff_max = max(
            HARD_MIN_BRAIN_MAX_TOKENS,
            int(getattr(kernel, "default_max_tokens", DEFAULT_BRAIN_MAX_TOKENS) or DEFAULT_BRAIN_MAX_TOKENS),
        )

        # Preserve catalog endpoint URLs without letting one backbone hijack another
        raw_igor_in = str(igor_audio_url).strip().rstrip("/") if igor_audio_url is not None else None
        raw_qwen4_in = str(qwen4_audio_url).strip().rstrip("/") if qwen4_audio_url is not None else None
        if raw_igor_in:
            self._catalog_igor_audio_url = raw_igor_in
        if raw_qwen4_in:
            self._catalog_qwen4_audio_url = raw_qwen4_in

        adapter = getattr(kernel, "adapter", None)
        base_url = str(getattr(adapter, "base_url", "") or "").strip().rstrip("/")
        brain_url: Optional[str] = None
        brain_model = str(getattr(adapter, "default_model", "") or self.endpoints.brain_model or "Qwen4-35B-A3B")
        live = False

        if mode != "loopback_echo" and base_url and _is_allowed_local_endpoint(base_url):
            health_fn = getattr(adapter, "health", None)
            if callable(health_fn):
                try:
                    h = health_fn()
                    if isinstance(h, Mapping):
                        live = bool(h.get("live"))
                        mid = str(h.get("model_id") or "").strip()
                        if mid:
                            brain_model = mid
                except Exception:
                    live = False
            if live or mode == "live":
                brain_url = (
                    f"{base_url}/chat/completions"
                    if base_url.endswith("/v1")
                    else f"{base_url}/v1/chat/completions"
                )

        # Resolve ACTIVE Brain's protocol strictly from active Brain metadata
        active_dim_hint = getattr(kernel, "_active_backbone_hidden_size", None)
        is_muse = _is_muse_glimmer_brain(brain_model) or (active_dim_hint is not None and int(active_dim_hint) == 6656)
        explicit_proto = str(direct_audio_protocol or "").strip().lower()
        cand_igor = raw_igor_in if raw_igor_in is not None else (self._catalog_igor_audio_url or self.endpoints.igor_audio_url)
        cand_qwen4 = raw_qwen4_in if raw_qwen4_in is not None else (self._catalog_qwen4_audio_url or self.endpoints.qwen4_audio_url)

        if explicit_proto == "sglang_precomputed_embeddings" or (not explicit_proto and is_muse):
            active_proto = "sglang_precomputed_embeddings"
            eff_igor_audio: Optional[str] = cand_igor or None
            eff_qwen4_audio: Optional[str] = None
        elif explicit_proto == "flare_audio_embeds":
            active_proto = "flare_audio_embeds"
            eff_igor_audio = None
            eff_qwen4_audio = cand_qwen4 or None
        elif cand_qwen4:
            active_proto = "flare_audio_embeds"
            eff_igor_audio = None
            eff_qwen4_audio = cand_qwen4
        elif cand_igor:
            active_proto = "sglang_precomputed_embeddings"
            eff_igor_audio = cand_igor
            eff_qwen4_audio = None
        else:
            active_proto = "sglang_precomputed_embeddings" if is_muse else "flare_audio_embeds"
            eff_igor_audio = None
            eff_qwen4_audio = None

        if mode == "loopback_echo":
            with self._lock:
                self.mode = "loopback_echo"
                self._active_direct_audio_protocol = active_proto
                self.endpoints = OrganEndpointConfig(
                    ear_url=eff_ear,
                    reflex_url=eff_reflex,
                    brain_url=None,
                    igor_audio_url=eff_igor_audio,
                    qwen4_audio_url=eff_qwen4_audio,
                    mouth_url=eff_mouth,
                    brain_model=brain_model,
                    max_tokens=eff_max,
                )
                if eff_qwen4_audio:
                    self._flare_audio_url = str(eff_qwen4_audio).strip().rstrip("/")
                    self._flare_audio_enabled = True
                else:
                    self._flare_audio_enabled = False
                self.ear_bridge.ear_http_url = eff_ear
                self.duplex_reflex.reflex_http_url = eff_reflex
                self._descriptors = self._build_descriptors()
            return {
                "mode": self.mode,
                "brain_url": None,
                "direct_audio_protocol": active_proto,
            }

        has_live_sidecar = bool(eff_ear or eff_mouth or eff_reflex or eff_igor_audio or eff_qwen4_audio)
        target_mode = (
            "live"
            if (mode == "live" or (mode == "auto" and ((live and brain_url) or has_live_sidecar)))
            else "loopback_echo"
        )
        with self._lock:
            self.mode = target_mode
            self._active_direct_audio_protocol = active_proto
            self.endpoints = OrganEndpointConfig(
                ear_url=eff_ear,
                reflex_url=eff_reflex,
                brain_url=brain_url if target_mode == "live" else None,
                igor_audio_url=eff_igor_audio,
                qwen4_audio_url=eff_qwen4_audio,
                mouth_url=eff_mouth,
                brain_model=brain_model,
                max_tokens=eff_max,
                request_timeout_s=self.endpoints.request_timeout_s,
            )
            if eff_qwen4_audio:
                self._flare_audio_url = str(eff_qwen4_audio).strip().rstrip("/")
                self._flare_audio_enabled = True
            else:
                self._flare_audio_enabled = False
            self.ear_bridge.ear_http_url = eff_ear
            self.duplex_reflex.reflex_http_url = eff_reflex
            self._descriptors = self._build_descriptors()
            self.upsert_b10_fact("brain_max_tokens", str(eff_max), source="standing_order")
        return {
            "mode": self.mode,
            "brain_url": self.endpoints.brain_url,
            "igor_audio_url": self.endpoints.igor_audio_url,
            "qwen4_audio_url": self.endpoints.qwen4_audio_url,
            "direct_audio_protocol": active_proto,
            "brain_model": self.endpoints.brain_model,
        }

    def _build_descriptors(self) -> dict[OrganRole, ProviderDescriptor]:
        is_loopback = self.mode == "loopback_echo"
        available_roles = {
            OrganRole.EAR: is_loopback or bool(self.endpoints.ear_url),
            OrganRole.REFLEX: True,
            OrganRole.BRAIN: is_loopback or bool(
                self.endpoints.brain_url
                or self.endpoints.igor_audio_url
                or self.endpoints.qwen4_audio_url
                or (self._flare_audio_enabled and self._flare_audio_url)
            ),
            OrganRole.MEMORY: True,
            OrganRole.MOUTH: is_loopback or bool(self.endpoints.mouth_url),
            OrganRole.WORLD: bool(self.endpoints.world_url),
        }
        return default_chimera_organ_descriptors(
            available_roles=available_roles,
            loopback_mode=is_loopback,
        )

    @property
    def descriptors(self) -> dict[OrganRole, ProviderDescriptor]:
        return dict(self._descriptors)

    def upsert_b10_fact(self, key: str, value: str, *, source: str = "voice_turn") -> dict[str, Any]:
        """Apply a `.kvcore/` `B10` cascading tombstone update (old value tombstoned, 0% bleed)."""
        k = str(key or "").strip().lower()
        v = str(value or "").strip()
        if not k or not v:
            return {"updated": False}
        with self._lock:
            prev = self._b10_facts.get(k)
            rev = int(prev["revision"]) + 1 if prev else 1
            if prev and prev["value"] != v:
                self._b10_tombstones.append(
                    {
                        "key": k,
                        "superseded_value": prev["value"],
                        "replaced_by": v,
                        "superseded_rev": prev["revision"],
                        "ts_ms": self.clock.now_ms(),
                    }
                )
                if len(self._b10_tombstones) > 64:
                    del self._b10_tombstones[:-64]
            rec = {
                "key": k,
                "value": v,
                "revision": rev,
                "source": source,
                "status": "ACTIVE",
                "ts_ms": self.clock.now_ms(),
            }
            self._b10_facts[k] = rec
            return {"updated": True, "fact": rec}

    def tombstone_b10_fact(self, key: str, *, reason: str = "retcon_shear_tombstone") -> dict[str, Any]:
        """RetconShear tombstone an active B10 fact (removes from active truth, logs audit trail)."""
        k = str(key or "").strip().lower()
        if not k:
            raise ValueError("B10 fact key must be non-empty")
        with self._lock:
            prev = self._b10_facts.pop(k, None)
            if prev is None:
                return {"tombstoned": False, "key": k}
            tomb = {
                "key": k,
                "superseded_value": prev["value"],
                "replaced_by": "[TOMBSTONED]",
                "superseded_rev": prev["revision"],
                "reason": str(reason or "retcon_shear_tombstone"),
                "ts_ms": self.clock.now_ms(),
            }
            self._b10_tombstones.append(tomb)
            if len(self._b10_tombstones) > 64:
                del self._b10_tombstones[:-64]
            return {"tombstoned": True, "tombstone": tomb}

    def _collect_b10_facts(self) -> list[dict[str, Any]]:
        with self._lock:
            facts = [dict(v) for v in self._b10_facts.values()]
        # Include active StudioKernel memory core badge if attached
        if self.kernel is not None:
            core_id = getattr(self.kernel, "active_core_id", None)
            if core_id:
                facts.append(
                    {
                        "key": "active_kvcore",
                        "value": str(core_id),
                        "revision": 1,
                        "source": "studio_kernel",
                        "status": "ACTIVE",
                    }
                )
        return facts

    def _run_ear(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        text = str(payload.get("transcript") or payload.get("text") or "").strip()
        pcm_b64 = str(payload.get("pcm16_b64") or "").strip()
        pcm_stats = {"samples": 0, "rms": 0.05, "peak": 0.12, "dbfs": -26.0, "digital_silence": False}
        if pcm_b64:
            try:
                pcm_bytes = base64.b64decode(pcm_b64)
                pcm_stats = analyze_pcm16_bytes(pcm_bytes)
            except Exception:
                pcm_stats = {"samples": 0, "rms": 0.0, "peak": 0.0, "dbfs": -120.0, "digital_silence": True}

        if self.mode == "live" and self.endpoints.ear_url and pcm_b64 and not pcm_stats["digital_silence"]:
            try:
                resp = _http_post_json(
                    self.endpoints.ear_url,
                    {
                        "pcm16_b64": pcm_b64,
                        "sample_rate": int(payload.get("sample_rate", 16000) or 16000),
                        "transcript_hint": text,
                    },
                    timeout_s=self.endpoints.request_timeout_s,
                )
                return {
                    "transcript": str(resp.get("transcript") or text).strip(),
                    "prosody_label": str(resp.get("prosody_label") or "calm"),
                    "prosody_score": float(resp.get("prosody_score") or 0.0),
                    "rms": float(resp.get("rms", pcm_stats["rms"])),
                    "peak": float(resp.get("peak", pcm_stats["peak"])),
                    "digital_silence": bool(pcm_stats["digital_silence"]),
                    "ear_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "provider_id": self._descriptors[OrganRole.EAR].provider_id,
                }
            except Exception as exc:
                return {
                    "transcript": text,
                    "prosody_label": "calm",
                    "prosody_score": 0.0,
                    "rms": pcm_stats["rms"],
                    "peak": pcm_stats["peak"],
                    "digital_silence": pcm_stats["digital_silence"],
                    "ear_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "provider_id": self._descriptors[OrganRole.EAR].provider_id,
                    "degraded_reason": str(exc),
                }

        # Deterministic CPU loopback Ear prosody heuristics (calm by default!)
        prosody_label = str(payload.get("prosody_label") or "").strip().lower()
        prosody_score = float(payload.get("prosody_score") or 0.0)
        if not prosody_label:
            if "!" in text or any(k in text.lower() for k in ("urgent", "emergency", "immediately", "critical")):
                prosody_label = "urgency"
                prosody_score = max(prosody_score, 0.86)
            elif pcm_stats["rms"] > 0.0 and pcm_stats["rms"] < 0.015:
                prosody_label = "whisper"
                prosody_score = max(prosody_score, 0.72)
            else:
                prosody_label = "calm"
                prosody_score = 0.0

        return {
            "transcript": text,
            "prosody_label": prosody_label,
            "prosody_score": prosody_score,
            "rms": float(payload.get("rms", pcm_stats["rms"])),
            "peak": float(payload.get("peak", pcm_stats["peak"])),
            "dbfs": pcm_stats.get("dbfs", -26.0),
            "digital_silence": bool(pcm_stats["digital_silence"] and not text),
            "ear_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "provider_id": self._descriptors[OrganRole.EAR].provider_id,
        }

    def _run_brain(
        self,
        transcript: str,
        *,
        prosody_label: str,
        b10_facts: list[dict[str, Any]],
        premount_topics: tuple[str, ...],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.mode == "live" and self.endpoints.brain_url:
            fact_lines = "; ".join(f"{f['key']}={f['value']}" for f in b10_facts[:12])
            with self._lock:
                recent_tombstones = list(self._b10_tombstones[-8:])
            tomb_clause = ""
            if recent_tombstones:
                tomb_parts = [
                    f"{t['key']}: superseded {t['superseded_value']} -> active {t['replaced_by']}"
                    for t in recent_tombstones
                ]
                tomb_clause = (
                    " SUPERSEDED/TOMBSTONED facts (NEVER report superseded values as active): "
                    + "; ".join(tomb_parts)
                    + "."
                )
            req_payload = {
                "model": self.endpoints.brain_model,
                "max_tokens": max(HARD_MIN_BRAIN_MAX_TOKENS, int(self.endpoints.max_tokens)),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Chimera Brain running on KVDeck. Keep active .kvcore/ B10 facts "
                            f"authoritative ({fact_lines}).{tomb_clause} "
                            "Reply concisely and wrap the spoken answer in <say>...</say>."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                **sampling_for(str(self.endpoints.brain_model)),
                "stream": False,
            }
            try:
                resp = _http_post_json(
                    self.endpoints.brain_url,
                    req_payload,
                    timeout_s=self.endpoints.request_timeout_s,
                )
                choices = resp.get("choices") or []
                raw_content = ""
                reasoning_content = ""
                finish_reason = None
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    finish_reason = c0.get("finish_reason")
                    msg = c0.get("message") or {}
                    raw_content = str(msg.get("content") or c0.get("text") or "")
                    reasoning_content = str(
                        msg.get("reasoning_content")
                        or msg.get("reasoning")
                        or ""
                    ).strip()
                else:
                    raw_content = str(resp.get("text") or resp.get("content") or "")
                parsed_think, say_txt = split_think_and_say(raw_content)
                if reasoning_content and parsed_think:
                    think_txt = f"{reasoning_content}\n{parsed_think}"
                else:
                    think_txt = reasoning_content or parsed_think
                raw_combined = (
                    f"<think>{reasoning_content}</think>\n{raw_content}"
                    if reasoning_content and "<think>" not in raw_content.lower()
                    else raw_content
                )
                usage = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
                return {
                    "raw": raw_combined,
                    "think": think_txt,
                    "say": say_txt or raw_content.strip(),
                    "brain_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "max_tokens": req_payload["max_tokens"],
                    "provider_id": self._descriptors[OrganRole.BRAIN].provider_id,
                    "model": str(resp.get("model") or self.endpoints.brain_model),
                    "finish_reason": finish_reason,
                    "cutoff": bool(finish_reason == "length"),
                    "usage": dict(usage),
                    "raw_response": resp,
                }
            except Exception as exc:
                fallback_say = f"Brain endpoint degraded ({exc}). Loopback echo: {transcript}"
                return {
                    "raw": f"<think>Live brain unavailable: {exc}</think><say>{fallback_say}</say>",
                    "think": f"Live brain unavailable: {exc}",
                    "say": fallback_say,
                    "brain_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "max_tokens": self.endpoints.max_tokens,
                    "provider_id": self._descriptors[OrganRole.BRAIN].provider_id,
                    "degraded_reason": str(exc),
                }

        # Deterministic zero-GPU loopback Brain response
        topic_summary = ", ".join(premount_topics[:4]) if premount_topics else "general_context"
        fact_kv = {f["key"]: f["value"] for f in b10_facts}
        policy_file = fact_kv.get("policy_file", "ci/pr_812_policy.yaml")
        active_promo = fact_kv.get("active_promo", "FLASH50")
        think_txt = (
            f"Prosody={prosody_label}; premounted=[{topic_summary}]; "
            f"B10 active_facts={len(b10_facts)} (policy_file={policy_file}, active_promo={active_promo}); "
            f"max_tokens={self.endpoints.max_tokens}. Preparing concise <say> reply."
        )
        prefix = "Urgent confirmation: " if prosody_label == "urgency" else ""
        say_txt = (
            f"{prefix}Heard `{transcript}`. Active policy is `{policy_file}` with promo `{active_promo}`."
        )
        raw = f"<think>{think_txt}</think>\n<say>{say_txt}</say>"
        return {
            "raw": raw,
            "think": think_txt,
            "say": say_txt,
            "brain_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "max_tokens": self.endpoints.max_tokens,
            "provider_id": self._descriptors[OrganRole.BRAIN].provider_id,
        }

    def cleanup_shm(self) -> int:
        """Unlink any active `/dev/shm` BF16 audio span leases owned by `flare_client`."""
        return self.flare_client.shm_writer.cleanup_all()

    def reap_stale_shm(self, *, max_age_sec: float = 300.0) -> dict[str, Any]:
        """Reap orphaned `/dev/shm/kvdeck_platoear_*` segments from dead PIDs."""
        return reap_stale_shm_spans(
            prefix=self.flare_client.shm_writer.prefix,
            max_age_sec=max_age_sec,
            shm_dir=self.flare_client.shm_writer.shm_dir,
        )

    def _record_direct_audio_audit(self, record: Mapping[str, Any]) -> None:
        """Preserve original model response bodies & token IDs durably locally before spoken filtering."""
        entry = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **dict(record),
        }
        with self._lock:
            self._direct_audio_audit_log.append(entry)
            if len(self._direct_audio_audit_log) > 128:
                del self._direct_audio_audit_log[:-128]
            audit_dir = self._flare_audit_dir
            if not audit_dir and self.kernel is not None:
                k_state = getattr(self.kernel, "state_dir", None)
                if k_state:
                    audit_dir = str(k_state)
        if audit_dir:
            try:
                p = Path(audit_dir)
                p.mkdir(parents=True, exist_ok=True)
                with open(p / "chimera_direct_audio_audit.jsonl", "a", encoding="utf-8",
                          opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600)) as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    if "tool_wire" in entry:
                        fh.flush()
                        os.fsync(fh.fileno())
            except OSError:
                if "tool_wire" in entry:
                    raise
        elif "tool_wire" in entry:
            raise RuntimeError("Structured voice calls require a local audit destination")

    def _estimate_available_ctx(self, *, audio_tokens: int = 0) -> Optional[int]:
        """Compute available output context window from attached kernel adapter when known."""
        adapter = getattr(self.kernel, "adapter", None) if self.kernel is not None else None
        if adapter is None:
            return None
        n_ctx = getattr(adapter, "n_ctx", None)
        if n_ctx is None and callable(getattr(adapter, "health", None)):
            try:
                h = adapter.health()
                if isinstance(h, Mapping):
                    n_ctx = h.get("n_ctx")
            except Exception:
                n_ctx = None
        if n_ctx is None:
            return None
        try:
            n_ctx_int = int(n_ctx)
        except (TypeError, ValueError):
            return None
        if n_ctx_int <= 0:
            return None
        # Reserve modest prompt overhead (system instructions + audio tokens)
        prompt_reserve = max(256, int(audio_tokens) + 256)
        return max(1, n_ctx_int - prompt_reserve)

    def test_mouth(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Synthesize a short live MOSS-TTS-Realtime test phrase over HTTP (fail-closed if offline)."""
        data = dict(payload or {})
        text = str(data.get("text") or "KVDeck voice output and echo cancellation are online.").strip()[:240]
        spoken = normalize_for_speech(text) or "KVDeck voice output and echo cancellation are online."
        t0 = time.perf_counter()
        with self._lock:
            mouth_url = self.endpoints.mouth_url
            is_live = self.mode == "live" and bool(mouth_url)
            timeout_s = float(self.endpoints.request_timeout_s)
            eff_scales = list(self._steering_scales_8["effective_scales"])
            scales_map = {axis: float(val) for axis, val in zip(STEERSPEECH_DIAL_AXES, eff_scales)}
        if not is_live or not mouth_url:
            return {
                "ok": False,
                "live_mouth": False,
                "code": "MOUTH_OFFLINE",
                "error": "Live MOSS-TTS-Realtime mouth endpoint is not configured.",
            }
        try:
            resp = _http_post_json(
                mouth_url,
                {
                    "text": spoken,
                    "steering_scales": scales_map,
                    "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
                },
                timeout_s=timeout_s,
            )
            pcm_b64 = str(resp.get("pcm16_b64") or "")
            wav_b64 = str(resp.get("audio_wav_b64") or "")
            if not pcm_b64 and wav_b64:
                raw_wav = base64.b64decode(wav_b64)
                pcm_raw = raw_wav[44:] if len(raw_wav) > 44 else raw_wav
                pcm_b64 = base64.b64encode(pcm_raw).decode("ascii")
            return {
                "ok": bool(pcm_b64 or wav_b64),
                "live_mouth": True,
                "spoken_text": spoken,
                "sample_rate": int(resp.get("sample_rate", DEFAULT_MOUTH_SAMPLE_RATE)),
                "pcm16_b64": pcm_b64,
                "audio_wav_b64": wav_b64,
                "mouth_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider_id": self._descriptors[OrganRole.MOUTH].provider_id,
            }
        except Exception as exc:
            return {
                "ok": False,
                "live_mouth": False,
                "code": "MOUTH_REQUEST_FAILED",
                "error": f"Live mouth request failed: {exc}",
            }

    def execution_mode_summary(self) -> dict[str, Any]:
        """Compute honest per-organ and overall Direct Neural Audio execution mode (fail-closed)."""
        with self._lock:
            ear_live = bool(
                self.mode == "live"
                and self._audio_in_mode != "off"
                and (self.endpoints.ear_url or getattr(self.ear_bridge, "checkpoint_path", None))
            )
            reflex_live = bool(self.mode == "live" and self._reflex_enabled and self.endpoints.reflex_url)
            qwen4_direct_live = bool(
                self.mode == "live"
                and self._audio_in_mode != "off"
                and (self.endpoints.qwen4_audio_url or (self._flare_audio_enabled and self._flare_audio_url))
            )
            igor_direct_live = bool(
                self.mode == "live"
                and self._audio_in_mode != "off"
                and self.endpoints.igor_audio_url
                and self.endpoints.ear_url
            )
            brain_neural_live = bool(
                (self._flare_audio_enabled and self._flare_audio_url) or qwen4_direct_live or igor_direct_live
            )
            brain_http_live = bool(self.mode == "live" and self.endpoints.brain_url)
            mouth_live = bool(
                self.mode == "live"
                and self._mouth_enabled
                and self._mouth_mode != "off"
                and self.endpoints.mouth_url
            )
            tools_live = self.kernel is not None

            ear_mode = "live_neural" if ear_live else "simulated"
            reflex_mode = "live_neural" if reflex_live else "simulated"
            if brain_neural_live:
                brain_mode = "live_neural"
            elif brain_http_live:
                brain_mode = "live_http"
            else:
                brain_mode = "stub"
            mouth_mode = "live_neural" if mouth_live else "simulated"
            tool_mode = "live" if tools_live else "stub"

            all_live = (ear_mode == "live_neural" and brain_mode == "live_neural" and mouth_mode == "live_neural")
            if all_live:
                exec_mode = "live_neural"
            elif brain_mode == "stub":
                exec_mode = "stub"
            else:
                exec_mode = "simulated"

            return {
                "execution_mode": exec_mode,
                "live_neural_verified": bool(all_live),
                "per_organ_modes": {
                    "ear": ear_mode,
                    "reflex": reflex_mode,
                    "brain": brain_mode,
                    "memory": self.rollback_manager.status()["rollback_mode"],
                    "mouth": mouth_mode,
                    "tools": tool_mode,
                },
                "descriptors": {role.value: desc.to_dict() for role, desc in self._descriptors.items()},
            }

    def create_direct_audio_session(
        self,
        *,
        session_id: Optional[str] = None,
        brain_turn_fn: Optional[Any] = None,
        tool_runner_fn: Optional[Any] = None,
        live_mouth_synth_fn: Optional[Any] = None,
        execution_mode_override: Optional[str] = None,
    ) -> DirectAudioSkydiveSession:
        """Create a `DirectAudioSkydiveSession` wired with real provider descriptors & honest execution modes."""
        with self._lock:
            mode_info = self.execution_mode_summary()
            per_organ = dict(mode_info["per_organ_modes"])
            descriptors = dict(mode_info["descriptors"])
            ear = PluggableEarBridge(
                version=self.ear_bridge.active_version,
                checkpoint_path=self.ear_bridge.checkpoint_path,
                ear_http_url=self.endpoints.ear_url,
                registry=self.organ_registry,
                detached_sad_gate=self.ear_bridge.detached_sad_gate,
            )
            reflex = DuplexJepaReflexHook(
                version=self.duplex_reflex.version,
                tau_yield=self.duplex_reflex.tau_yield,
                tau_backchannel=self.duplex_reflex.tau_backchannel,
                tau_barge=self.duplex_reflex.tau_barge,
                tau_idle=self.duplex_reflex.tau_idle,
                tick_ms=self.duplex_reflex.tick_ms,
                reflex_http_url=self.endpoints.reflex_url,
                session_id=session_id or self.clock.session_id,
                retconshear=self.retconshear,
            )

            eff_mouth_fn = live_mouth_synth_fn
            eff_mouth_stream_client: Optional[StatefulMouthStreamClient] = None
            if eff_mouth_fn is None and self.mode == "live" and self.endpoints.mouth_url:
                mouth_url = str(self.endpoints.mouth_url)
                timeout_s = float(self.endpoints.request_timeout_s)
                if (
                    self._mouth_stream_client is None
                    or self._mouth_stream_client.speak_url != mouth_url
                ):
                    self._mouth_stream_client = StatefulMouthStreamClient(
                        mouth_url=mouth_url,
                        timeout_s=timeout_s,
                    )
                eff_mouth_stream_client = self._mouth_stream_client

                def _live_http_mouth_synth(spoken_text: str, meta: dict[str, Any]) -> list[bytes]:
                    raw_scales = meta.get("steering_scales_map")
                    if not isinstance(raw_scales, Mapping):
                        seq_scales = meta.get("steering_scales")
                        if isinstance(seq_scales, (list, tuple)):
                            raw_scales = {
                                axis: float(val)
                                for axis, val in zip(STEERSPEECH_DIAL_AXES, seq_scales)
                            }
                        else:
                            raw_scales = {axis: 0.0 for axis in STEERSPEECH_DIAL_AXES}
                    resp = _http_post_json(
                        mouth_url,
                        {
                            "text": spoken_text,
                            "mouth_mode": meta.get("mouth_mode"),
                            "steering_scales": dict(raw_scales),
                            "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
                        },
                        timeout_s=timeout_s,
                    )
                    if resp.get("pcm16_b64"):
                        return [base64.b64decode(str(resp["pcm16_b64"]))]
                    if resp.get("audio_wav_b64"):
                        raw_wav = base64.b64decode(str(resp["audio_wav_b64"]))
                        return [raw_wav[44:] if len(raw_wav) > 44 else raw_wav]
                    return []

                eff_mouth_fn = _live_http_mouth_synth

            mouth_pid = self._descriptors[OrganRole.MOUTH].provider_id
            mouth = DualMouthAdapter(
                mode=self._mouth_mode,
                onset_guard_enabled=self._onset_guard_enabled,
                steerspeech_clamp=self.steerspeech_clamp,
                live_mouth_synth_fn=eff_mouth_fn,
                live_mouth_stream_client=eff_mouth_stream_client,
                provider_id=mouth_pid if (eff_mouth_fn is not None or eff_mouth_stream_client is not None) else f"simulated-{self._mouth_mode}",
            )
            mouth.update_dials(self._steering_scales_8["requested_scales"])

            eff_brain_fn = brain_turn_fn
            eff_brain_mode = per_organ["brain"]
            eff_recording_fn = None
            has_flare_qwen4 = bool(
                self.endpoints.qwen4_audio_url
                or (self._flare_audio_enabled and self._flare_audio_url)
            )
            has_live_direct_route = bool(
                has_flare_qwen4
                or (self.mode == "live" and self.endpoints.igor_audio_url and self.endpoints.ear_url)
            )
            if eff_brain_fn is not None:
                # Caller injected a custom brain provider; only trust `live_neural` if explicitly tagged
                eff_brain_mode = (
                    "live_neural"
                    if getattr(eff_brain_fn, "is_live_neural", False)
                    else ("live_http" if getattr(eff_brain_fn, "is_live_http", False) else "simulated")
                )
            elif has_live_direct_route:
                qwen4_url_cfg = str(
                    self.endpoints.qwen4_audio_url
                    or (self._flare_audio_url if self._flare_audio_enabled else "")
                    or ""
                ).strip()
                igor_url_cfg = str(self.endpoints.igor_audio_url or "").strip()
                brain_model_cfg = str(self.endpoints.brain_model or "WARMIND-Qwen4-35B-A3B-DUO")
                req_timeout = float(self.endpoints.request_timeout_s)

                async def _direct_neural_audio_brain_turn(turn_ctx: dict[str, Any]) -> dict[str, Any]:
                    precomp = turn_ctx.get("precomputed_audio_payload")
                    span = turn_ctx.get("audio_span") if isinstance(turn_ctx.get("audio_span"), Mapping) else None
                    # If Ear sidecar ran locally via shm_writer (no precomputed_audio_payload), reconstruct exact raw BF16 b64
                    if (not isinstance(precomp, Mapping) or not precomp.get("precomputed_embeddings_b64")) and span:
                        raw_b64 = str(span.get("data_b64") or "").strip()
                        if not raw_b64 and span.get("shm_path"):
                            try:
                                raw_b64 = base64.b64encode(Path(str(span["shm_path"])).read_bytes()).decode("ascii")
                            except OSError:
                                raw_b64 = ""
                        if raw_b64:
                            precomp = {
                                "precomputed_embeddings_b64": raw_b64,
                                "num_tokens": int(span.get("num_tokens") or turn_ctx.get("num_tokens") or 0),
                                "hidden_size": int(span.get("hidden_size") or turn_ctx.get("hidden_size") or 0),
                                "hash_feature_digest": span.get("hash_feature_digest"),
                            }

                    if not isinstance(precomp, Mapping) or not precomp.get("precomputed_embeddings_b64"):
                        return {
                            "ok": False,
                            "direct_audio_offline": True,
                            "code": "DIRECT_AUDIO_BRAIN_OFFLINE",
                            "scripted_fallback": False,
                            "brain_mode": "offline",
                            "message": (
                                "Ear sidecar did not return precomputed_embeddings_b64 — "
                                "refusing text fallback (Direct Neural Audio only)."
                            ),
                        }

                    audio_dim = int(precomp.get("hidden_size") or turn_ctx.get("hidden_size") or 0)
                    b10 = self._collect_b10_facts()
                    with self._lock:
                        recent_tombs = list(self._b10_tombstones[-8:])
                        eff_reasoning = self._voice_reasoning_effort
                        eff_packet_mode = getattr(self, "_voice_packet_mode", "clean_speech")
                        cur_model = str(self.endpoints.brain_model or brain_model_cfg)
                        cur_proto = self._active_direct_audio_protocol
                        cur_qwen4_url = str(
                            self.endpoints.qwen4_audio_url
                            or (self._flare_audio_url if self._flare_audio_enabled else "")
                        ).strip()
                        cur_igor_url = str(self.endpoints.igor_audio_url or "").strip()
                        if not cur_qwen4_url and not cur_igor_url:
                            cur_qwen4_url = qwen4_url_cfg
                            cur_igor_url = igor_url_cfg

                    # Strip the 8 unaligned v5 prosody/JELAR prefix tokens ([1:9], keeping <start> + content + <end>)
                    # when in `clean_speech` mode (empirically eliminates "mess of symbols" in <think>!).
                    if eff_packet_mode == "clean_speech" and int(precomp.get("num_tokens") or 0) > 10 and audio_dim > 0:
                        try:
                            raw_b64 = str(precomp.get("precomputed_embeddings_b64") or precomp.get("data_b64") or "")
                            raw_emb = base64.b64decode(raw_b64.encode("ascii"), validate=True)
                            stride = audio_dim * 2
                            n_orig = int(precomp.get("num_tokens") or 0)
                            if len(raw_emb) == n_orig * stride and n_orig > 10:
                                sliced = raw_emb[:stride] + raw_emb[9 * stride :]
                                new_b64 = base64.b64encode(sliced).decode("ascii")
                                precomp = dict(precomp)
                                precomp["precomputed_embeddings_b64"] = new_b64
                                precomp["data_b64"] = new_b64
                                precomp["num_tokens"] = n_orig - 8
                                precomp["hash_feature_digest"] = hashlib.sha256(sliced).hexdigest()
                                precomp["prosody_prefix_stripped"] = True
                        except Exception:
                            pass

                    use_flare_qwen4 = _is_flare_qwen4_direct_audio_route(
                        qwen4_audio_url=cur_qwen4_url,
                        flare_audio_url=self._flare_audio_url,
                        flare_audio_enabled=self._flare_audio_enabled,
                        igor_audio_url=cur_igor_url,
                        brain_model=cur_model,
                        audio_hidden_size=audio_dim if audio_dim > 0 else None,
                        direct_audio_protocol=cur_proto,
                    )
                    avail_ctx = self._estimate_available_ctx(audio_tokens=int(precomp.get("num_tokens") or 0))
                    if use_flare_qwen4:
                        flare_target = cur_qwen4_url or self._catalog_qwen4_audio_url or self._flare_audio_url
                        flare_model = (
                            "WARMIND-Qwen4-35B-A3B-DUO"
                            if _is_muse_glimmer_brain(cur_model)
                            else cur_model
                        )
                        target_url, req_body = await asyncio.to_thread(
                            build_flare_qwen4_direct_audio_request,
                            precomp,
                            flare_audio_url=flare_target,
                            brain_model=flare_model,
                            max_tokens=int(turn_ctx["max_tokens"]),
                            available_ctx=avail_ctx,
                            b10_facts=b10,
                            recent_tombstones=recent_tombs,
                            voice_reasoning_effort=eff_reasoning,
                            allow_no_reply=not bool(turn_ctx.get("from_ptt", False)),
                            placeholder_token_id=int(self.ear_bridge.spec.placeholder_token_id or QWEN4_PLACEHOLDER_TOKEN_ID),
                            user_suffix=(
                                "Answer the user's spoken message above directly and conversationally in 1-2 short sentences "
                                "(do NOT transcribe or repeat their words)."
                            ),
                            stream=True,
                        )
                        route_tag = "platoear_v5_to_flare_qwen4_direct_audio"
                        brain_pid = f"flare-qwen4-direct-audio:{flare_model}"
                        logged_model = flare_model
                    else:
                        igor_target = cur_igor_url or self._catalog_igor_audio_url or ""
                        target_url, req_body = build_igor_direct_audio_request(
                            precomp,
                            igor_audio_url=igor_target,
                            brain_model=cur_model,
                            max_tokens=int(turn_ctx["max_tokens"]),
                            available_ctx=avail_ctx,
                            b10_facts=b10,
                            recent_tombstones=recent_tombs,
                            voice_reasoning_effort=eff_reasoning,
                            allow_no_reply=not bool(turn_ctx.get("from_ptt", False)),
                            conversation=turn_ctx.get("conversation") or (),
                            stream=True,
                        )
                        turn_ctx["heard_payload"] = {
                            k: precomp.get(k)
                            for k in ("precomputed_embeddings_b64", "num_tokens", "hidden_size", "hash_feature_digest")
                        }
                        route_tag = "platoear_to_sglang_precomputed"
                        brain_pid = f"sglang-direct-audio:{cur_model}"
                        logged_model = cur_model

                    on_thinking_delta = turn_ctx.get("on_thinking_delta")
                    on_text_delta = turn_ctx.get("on_text_delta")
                    cancel_ev = turn_ctx.get("cancel_event")
                    if not isinstance(cancel_ev, threading.Event):
                        cancel_ev = threading.Event()

                    loop = asyncio.get_running_loop()
                    delta_queue: asyncio.Queue[Optional[tuple[str, str]]] = asyncio.Queue()

                    def _thread_on_delta(t_delta: str, a_delta: str) -> None:
                        if not cancel_ev.is_set():
                            loop.call_soon_threadsafe(delta_queue.put_nowait, (t_delta, a_delta))

                    def _run_http_stream() -> dict[str, Any]:
                        try:
                            return _http_post_sse_or_json(
                                target_url,
                                req_body,
                                timeout_s=req_timeout,
                                on_delta=_thread_on_delta,
                                cancel_event=cancel_ev,
                                direct_answer_mode=(eff_reasoning == "off"),
                            )
                        finally:
                            loop.call_soon_threadsafe(delta_queue.put_nowait, None)

                    http_fut = asyncio.create_task(asyncio.to_thread(_run_http_stream))
                    try:
                        while True:
                            item = await delta_queue.get()
                            if item is None:
                                break
                            t_d, a_d = item
                            if t_d and callable(on_thinking_delta):
                                await on_thinking_delta(t_d)
                            if a_d and callable(on_text_delta):
                                await on_text_delta(a_d)
                        stream_res = await http_fut
                    except asyncio.CancelledError:
                        cancel_ev.set()
                        http_fut.cancel()
                        raise

                    raw_combined = str(stream_res.get("raw_content") or "")
                    token_ids = list(stream_res.get("token_ids") or ())
                    # Preserve full raw model output & token IDs durably locally BEFORE spoken filtering/TTS!
                    self._record_direct_audio_audit(
                        {
                            "session_id": turn_ctx.get("session_id"),
                            "turn_id": turn_ctx.get("turn_id"),
                            "route": route_tag,
                            "target_url": target_url,
                            "model": logged_model,
                            "voice_reasoning_effort": eff_reasoning,
                            "thinking_enabled": bool(eff_reasoning != "off" or not use_flare_qwen4),
                            "streamed": bool(stream_res.get("streamed", False)),
                            "audio_num_tokens": int(precomp.get("num_tokens") or 0),
                            "audio_hidden_size": int(precomp.get("hidden_size") or 0),
                            "audio_hash_feature_digest": precomp.get("hash_feature_digest"),
                            "raw_content": raw_combined,
                            "token_ids": token_ids,
                            "raw_response": stream_res.get("raw_response") or {},
                            **({"tool_wire": stream_res["tool_wire"]} if "tool_wire" in stream_res else {}),
                        }
                    )
                    calls = []
                    if ("tool_wire" in stream_res and not stream_res.get("tool_invalid")
                            and not cancel_ev.is_set()
                            and split_think_and_say(raw_combined)[1].strip().upper()
                            not in ("[NO_REPLY]", "NO_REPLY", "<NO_REPLY>")):
                        from kvlink.studio.cockpit_voice import extract_cockpit_calls
                        calls = extract_cockpit_calls(
                            stream_res["tool_wire"], streamed=bool(stream_res.get("streamed")),
                            done=bool(stream_res.get("tool_done")),
                        )
                    return {
                        "ok": True,
                        "scripted_fallback": False,
                        "brain_mode": "live_neural",
                        "provider_id": brain_pid,
                        "voice_reasoning_effort": eff_reasoning,
                        "streamed": bool(stream_res.get("streamed", False)),
                        "max_tokens": int(
                            req_body.get("max_tokens")
                            or (req_body.get("sampling_params") or {}).get("max_new_tokens")
                            or turn_ctx["max_tokens"]
                        ),
                        "content": raw_combined,
                        "token_ids": token_ids,
                        "tool_calls": calls,
                    }

                eff_brain_fn = _direct_neural_audio_brain_turn
                eff_brain_mode = "live_neural"

                async def _ask_about_recording(ask: dict[str, Any]) -> str:
                    with self._lock:
                        model = str(self.endpoints.brain_model or brain_model_cfg)
                        url = str(self.endpoints.igor_audio_url or "").strip() or igor_url_cfg
                    cancel_ev = ask["cancel_event"]
                    target_url, req_body = build_igor_recording_request(
                        ask["payload"],
                        ask["instruction"],
                        igor_audio_url=url or self._catalog_igor_audio_url or "",
                        brain_model=model,
                        max_tokens=self.endpoints.max_tokens,
                        available_ctx=self._estimate_available_ctx(audio_tokens=int(ask["payload"]["num_tokens"])),
                        greedy=bool(ask.get("greedy")),
                    )

                    def _run() -> str:
                        written: list[str] = []
                        looping = False

                        def _watch(thought: str, said: str) -> None:
                            nonlocal looping
                            written.append(thought + said)
                            if len(written) % 64 == 0 and _going_round_in_circles("".join(written)):
                                looping = True
                                cancel_ev.set()

                        res = _http_post_sse_or_json(
                            target_url, req_body, timeout_s=req_timeout, on_delta=_watch,
                            cancel_event=cancel_ev, direct_answer_mode=True,
                        )
                        # Recorded here, in the worker, so a cancelled request still leaves what it produced.
                        self._record_direct_audio_audit(
                            {
                                "session_id": ask.get("session_id"),
                                "turn_id": ask.get("turn_id"),
                                "route": "recording_question",
                                "target_url": target_url,
                                "model": model,
                                "instruction": ask["instruction"],
                                "cancelled": cancel_ev.is_set(),
                                "stopped_looping": looping,
                                "audio_hash_feature_digest": ask["payload"].get("hash_feature_digest"),
                                "raw_content": str(res.get("raw_content") or ""),
                                "token_ids": list(res.get("token_ids") or ()),
                                "raw_response": res.get("raw_response") or {},
                            }
                        )
                        if looping or _going_round_in_circles(str(res.get("raw_content") or "")):
                            raise RuntimeError("The answer went round in circles, so it was stopped.")
                        return split_think_and_say(str(res.get("raw_content") or ""))[1]

                    return await asyncio.to_thread(_run)

                eff_recording_fn = _ask_about_recording
            elif self.mode == "live":
                # Hard Rule #8: NEVER send fake placeholder text to a text-only HTTP brain!
                async def _direct_audio_offline_brain_turn(_turn_ctx: dict[str, Any]) -> dict[str, Any]:
                    return {
                        "ok": False,
                        "direct_audio_offline": True,
                        "code": "DIRECT_AUDIO_BRAIN_OFFLINE",
                        "scripted_fallback": False,
                        "brain_mode": "offline",
                        "provider_id": self._descriptors[OrganRole.BRAIN].provider_id,
                        "message": (
                            "Mic & AEC3 active locally — live Direct Neural Audio requires "
                            "GPU PlatoEar attached to a Muse Glimmer or Qwen4 model."
                        ),
                        "content": "",
                        "token_ids": [],
                        "tool_calls": [],
                    }

                _direct_audio_offline_brain_turn.is_direct_audio_offline = True  # type: ignore[attr-defined]
                eff_brain_fn = _direct_audio_offline_brain_turn
                eff_brain_mode = "live_http" if self.endpoints.brain_url else "stub"

            eff_tool_fn = tool_runner_fn
            eff_tool_mode = "live" if eff_tool_fn is not None else per_organ["tools"]
            if eff_tool_fn is None and self.kernel is not None:
                kernel_ref = self.kernel

                async def _kernel_tool_runner(req: Any) -> dict[str, Any]:
                    if req.tool_name.startswith("cockpit."):
                        result = await asyncio.to_thread(
                            kernel_ref.dispatch_tool_call, req.tool_name, req.arguments,
                            actor="agent", wait_for_approval=False,
                        )
                        if result.get("ok") and isinstance(result.get("result"), dict):
                            return result["result"]
                        return result
                    reg = getattr(kernel_ref, "tool_registry", None)
                    known = set()
                    if reg is not None and hasattr(reg, "all_tool_entries"):
                        known = {
                            str(e.get("name") or "")
                            for e in (reg.all_tool_entries() or ())
                            if isinstance(e, Mapping)
                        }
                    if req.tool_name in known:
                        return {
                            "ok": True,
                            "tool_name": req.tool_name,
                            "provider": "studio_kernel_registry",
                            "registered": True,
                            "arguments": dict(req.arguments),
                        }
                    return {
                        "ok": False,
                        "tool_name": req.tool_name,
                        "provider": "studio_kernel_registry",
                        "registered": False,
                        "error": f"Tool {req.tool_name!r} is not registered",
                    }

                eff_tool_fn = _kernel_tool_runner
                eff_tool_mode = "live"

            eff_greeting_llm_fn = None
            greeting_target_url = (
                str(self.endpoints.qwen4_audio_url or "").strip()
                or (str(self._flare_audio_url or "").strip() if self._flare_audio_enabled else "")
                or str(self.endpoints.igor_audio_url or "").strip()
                or str(self.endpoints.brain_url or "").strip()
                or (str(getattr(getattr(self.kernel, "adapter", None), "base_url", "") or "").strip() if self.kernel is not None else "")
            )
            if greeting_target_url and _is_allowed_local_endpoint(greeting_target_url):
                g_brain_model = str(self.endpoints.brain_model)
                g_timeout = min(30.0, float(self.endpoints.request_timeout_s))

                async def _llm_dynamic_greeting(ctx: dict[str, Any]) -> dict[str, Any]:
                    soul_id = "default"
                    soul_name = "KVDeck Assistant"
                    soul_desc = ""
                    soul_principles: list[str] = []
                    if self.kernel is not None:
                        core = getattr(self.kernel, "active_memory_core", None)
                        soul = getattr(core, "soul", None) if core is not None else None
                        if soul is not None:
                            soul_id = str(getattr(soul, "soul_id", soul_id) or soul_id)
                            soul_name = str(getattr(soul, "name", soul_name) or soul_name)
                            soul_desc = str(getattr(soul, "description", "") or "")
                            soul_principles = list(getattr(soul, "principles", ()) or ())
                    avail_ctx = self._estimate_available_ctx(audio_tokens=0)
                    with self._lock:
                        g_effort = self._voice_reasoning_effort
                    target_url, req_body = build_voice_greeting_llm_request(
                        target_base_url=greeting_target_url,
                        brain_model=g_brain_model,
                        max_tokens=int(ctx.get("max_tokens") or self.endpoints.max_tokens),
                        available_ctx=avail_ctx,
                        soul_name=soul_name,
                        soul_description=soul_desc,
                        soul_principles=soul_principles,
                        voice_reasoning_effort=g_effort,
                        stream=True,
                    )
                    stream_res = await asyncio.to_thread(
                        _http_post_sse_or_json,
                        target_url,
                        req_body,
                        timeout_s=g_timeout,
                        direct_answer_mode=(g_effort == "off"),
                    )
                    raw_combined = str(stream_res.get("raw_content") or "")
                    token_ids = list(stream_res.get("token_ids") or ())
                    think_txt, say_txt = split_think_and_say(raw_combined)
                    self._record_direct_audio_audit(
                        {
                            "session_id": ctx.get("session_id"),
                            "turn_id": 0,
                            "route": "voice_greeting_llm_dynamic",
                            "target_url": target_url,
                            "model": g_brain_model,
                            "soul_id": soul_id,
                            "reasoning_strength": VOICE_REASONING_EFFORT_STRENGTH["low"],
                            "raw_content": raw_combined,
                            "token_ids": token_ids,
                            "raw_response": stream_res.get("raw_response") or {},
                        }
                    )
                    return {
                        "text": say_txt.strip() or str(ctx.get("fallback_text") or DEFAULT_VOICE_GREETING_TEXT),
                        "think": think_txt.strip(),
                        "soul_id": soul_id,
                        "reasoning_strength": VOICE_REASONING_EFFORT_STRENGTH["low"],
                    }

                eff_greeting_llm_fn = _llm_dynamic_greeting

            return DirectAudioSkydiveSession(
                session_id=session_id,
                ear_bridge=ear,
                reflex_hook=reflex,
                flare_client=self.flare_client,
                shm_writer=self.flare_client.shm_writer,
                rollback_manager=self.rollback_manager,
                mouth_adapter=mouth,
                brick_guard=self.brick_guard,
                detached_sad_gate=self.ear_bridge.detached_sad_gate,
                include_xray=self._include_xray,
                brain_turn_fn=eff_brain_fn,
                greeting_llm_fn=eff_greeting_llm_fn,
                default_greeting_mode=self._greeting_mode,
                default_greeting_text=self._greeting_text,
                tool_runner_fn=eff_tool_fn,
                provider_descriptors=descriptors,
                execution_mode=execution_mode_override,
                ear_mode=per_organ["ear"],
                reflex_mode=per_organ["reflex"],
                brain_mode=eff_brain_mode,
                tool_mode=eff_tool_mode,
                audit_dir=self._flare_audit_dir,
                max_tokens=self.endpoints.max_tokens,
                recording_fn=eff_recording_fn,
                recording_shelf=self._recording_shelf,
            )

    def register_ws_session(self, session: DirectAudioSkydiveSession) -> None:
        with self._lock:
            self._active_ws_sessions[session.session_id] = session

    def unregister_ws_session(self, session: DirectAudioSkydiveSession) -> None:
        with self._lock:
            self._active_ws_sessions.pop(session.session_id, None)

    def list_organs(self, *, search_dirs: Optional[list[str]] = None) -> dict[str, Any]:
        """Auto-discover available PlatoEar, PlatoKey, Duplex-JEPA, Dual-Mouth & SteerSpeech organs."""
        if search_dirs:
            self.organ_registry.discover(search_dirs)
        with self._lock:
            ear_specs = self.organ_registry.list_specs()
            active_ear = self.ear_bridge.status()
            active_reflex = self.duplex_reflex.status()
            steering = dict(self._steering_scales_8)
            mouth_mode = self._mouth_mode
            max_tokens = int(self.endpoints.max_tokens)

        duplex_catalog = [
            {
                **DUPLEX_JEPA_METADATA_BY_VERSION.get(ver, {}),
                "version": ver,
                "tick_ms": float(DUPLEX_JEPA_TICK_MS_BY_VERSION.get(ver, 20.0)),
                "supports_idle": ver in ("v4", "v4b", "v5"),
                "classes": ["IDLE", "WAIT", "YIELD_SPEAK", "BACKCHANNEL", "BARGE_IN"]
                if ver in ("v4", "v4b", "v5")
                else ["WAIT", "YIELD_SPEAK", "BACKCHANNEL", "BARGE_IN"],
            }
            for ver in ("v5", "v4b", "v4", "v3b")
            if ver in VALID_DUPLEX_JEPA_VERSIONS
        ]
        platokey_catalog = [
            {
                "id": "platokey_vl_v4",
                "display_name": "PlatoKey-VL v4 (Qwen4-35B → MiniMax-H3 · Nonlinear Riemannian Pullback · 84.59 MB)",
                "repo_id": "MATLOWAI/platokey-qwen4-35b-to-h3",
                "size_mb": 84.59,
                "out_dim": 5120,
                "pure_text_delta": 0.0,
            },
            {
                "id": "platokey_v2",
                "display_name": "PlatoKey v2 (Qwen4-35B → MiniMax-H3 · 50.3 MB)",
                "repo_id": "MATLOWAI/platokey-qwen4-35b-to-h3",
                "size_mb": 50.28,
                "out_dim": 5120,
                "layers": [10, 19, 27, 34, 38, 39],
            },
            {
                "id": "platokey_vl_v2",
                "display_name": "PlatoKey-VL v2 (Qwen4-35B → MiniMax-H3 · Multimodal Ref2VA · 78.8 MB)",
                "repo_id": "MATLOWAI/platokey-qwen4-35b-to-h3",
                "size_mb": 78.84,
                "out_dim": 5120,
                "pure_text_delta": 0.0,
            },
        ]
        mouth_catalog = [
            {
                "mode": "moss_realtime",
                "legacy_engine": "moss_tts_realtime",
                "display_name": "MOSS-TTS-Realtime (<70 ms StatefulCausalStreamDecoder + OnsetGuard)",
                "sample_rate": 24_000,
            },
            {
                "mode": "h3_32x32",
                "legacy_engine": "minimax_h3_cinema",
                "display_name": "MiniMax-H3 32x32 Cinema Mouth (Audio-KV)",
                "sample_rate": 24_000,
            },
        ]
        return {
            "ok": True,
            "ws_endpoint": "/ws/studio/chimera/direct_audio",
            "ws_atomic_frame_ms": ATOMIC_WS_FRAME_MS,
            "max_tokens": max_tokens,
            "active": {
                "ear_version": active_ear["active_version"],
                "ear_tick_ms": active_ear["tick_ms"],
                "detached_sad_gate": active_ear["detached_sad_gate"],
                "sad_gate": active_ear["sad_gate"],
                "duplex_version": active_reflex["version"],
                "duplex_tick_ms": active_reflex["tick_ms"],
                "duplex_tick_hz": active_reflex.get("tick_hz", 50.0),
                "mouth_mode": mouth_mode,
                "steering": steering,
            },
            "organs": {
                "platoear": ear_specs,
                "platokey": platokey_catalog,
                "duplex_jepa": duplex_catalog,
                "mouth": mouth_catalog,
                "steerspeech": self.steerspeech_clamp.status(),
            },
        }

    def select_organ(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Hot-swap Ear cartridge, Reflex version, Dual-Mouth mode, or SteerSpeech 8-dial scales."""
        data = dict(payload or {})
        with self._lock:
            if isinstance(data.get("ear_config"), Mapping):
                sp = self.ear_bridge.register_config_dict(
                    data["ear_config"],
                    version=data.get("ear_version"),
                )
                self.ear_bridge.select_bridge(sp.version)
            elif data.get("ear_config_path"):
                sp = self.ear_bridge.register_config_file(
                    str(data["ear_config_path"]),
                    version=data.get("ear_version"),
                )
                self.ear_bridge.select_bridge(sp.version)
            elif data.get("ear_version") or data.get("ear_bridge_version"):
                ver = str(data.get("ear_version") or data.get("ear_bridge_version"))
                self.ear_bridge.select_bridge(ver, checkpoint_path=data.get("ear_bridge_checkpoint"))

            if data.get("duplex_version") or data.get("duplex_jepa_version"):
                dver = str(data.get("duplex_version") or data.get("duplex_jepa_version"))
                tick_override = float(data["tick_ms"]) if data.get("tick_ms") is not None else None
                self.duplex_reflex = DuplexJepaReflexHook(
                    version=dver,
                    tau_yield=float(self.controller.config.duplex_tau_yield),
                    tau_backchannel=float(self.controller.config.duplex_tau_backchannel),
                    tau_barge=float(self.controller.config.duplex_tau_barge),
                    tick_ms=tick_override,
                    reflex_http_url=self.endpoints.reflex_url,
                    session_id=self.clock.session_id,
                    retconshear=self.retconshear,
                )
                self._direct_audio_config["organ_tick_ms"] = float(self.duplex_reflex.tick_ms)
            elif data.get("tick_ms") is not None:
                self.duplex_reflex.tick_ms = float(data["tick_ms"])
                self._direct_audio_config["organ_tick_ms"] = float(self.duplex_reflex.tick_ms)

            if data.get("mouth_mode") or data.get("mouth_engine"):
                canonical = normalize_mouth_mode(str(data.get("mouth_mode") or data.get("mouth_engine")))
                self._mouth_mode = canonical
                self._direct_audio_config["mouth_mode"] = canonical
                self._direct_audio_config["mouth_engine"] = (
                    "moss_tts_realtime" if canonical == "moss_realtime" else "minimax_h3_cinema"
                )

            if "steering_scales" in data and data["steering_scales"] is not None:
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(data["steering_scales"])
                # Keep single-affect verdict synced with highest active non-zero dial
                eff = self._steering_scales_8["effective_scales"]
                best_idx = max(range(len(eff)), key=lambda i: eff[i])
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(
                    STEERSPEECH_DIAL_AXES[best_idx],
                    self._steering_scales_8["requested_scales"][best_idx],
                )
            elif "steerspeech_affect" in data or "steerspeech_alpha" in data:
                aff = str(data.get("steerspeech_affect") or self._steerspeech_verdict.affect)
                alp = float(
                    data.get("steerspeech_alpha")
                    if data.get("steerspeech_alpha") is not None
                    else self._steerspeech_verdict.requested_alpha
                )
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(aff, alp)
                scales_map = {axis: 0.0 for axis in STEERSPEECH_DIAL_AXES}
                if self._steerspeech_verdict.affect in scales_map:
                    scales_map[self._steerspeech_verdict.affect] = alp
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(scales_map)

            if "onset_guard_enabled" in data and data["onset_guard_enabled"] is not None:
                self._onset_guard_enabled = bool(data["onset_guard_enabled"])

            if "detached_sad_gate" in data and data["detached_sad_gate"] is not None:
                self.ear_bridge.detached_sad_gate = bool(data["detached_sad_gate"])
                self._direct_audio_config["detached_sad_gate"] = bool(self.ear_bridge.detached_sad_gate)

            if "voice_reasoning_effort" in data and data["voice_reasoning_effort"] is not None:
                self._voice_reasoning_effort = normalize_voice_reasoning_effort(str(data["voice_reasoning_effort"]))
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.ear_bridge.detached_sad_gate = bool(self.ear_bridge.detached_sad_gate)

            if "greeting_mode" in data and data["greeting_mode"] is not None:
                self._greeting_mode = normalize_voice_greeting_mode(str(data["greeting_mode"]))
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.default_greeting_mode = self._greeting_mode

            if "greeting_text" in data and data["greeting_text"] is not None:
                g_txt = str(data["greeting_text"]).strip()[:240]
                self._greeting_text = g_txt or DEFAULT_VOICE_GREETING_TEXT
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.default_greeting_text = self._greeting_text

            if "include_xray" in data and data["include_xray"] is not None:
                self._include_xray = bool(data["include_xray"])
                self.ear_bridge.include_xray = self._include_xray
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.include_xray = self._include_xray
                    ws_sess.ear_bridge.include_xray = self._include_xray

            self._direct_audio_config["duplex_version"] = self.duplex_reflex.version

            self.flare_client = FlareAudioEmbedsClient(
                base_url=self._flare_audio_url,
                model=self.endpoints.brain_model,
                max_tokens=self.endpoints.max_tokens,
                audit_dir=self._flare_audit_dir,
                shm_writer=self.flare_client.shm_writer,
                ear_bridge_version=self.ear_bridge.active_version,
                duplex_jepa_version=self.duplex_reflex.version,
            )

            return {
                "ok": True,
                "ear_bridge": self.ear_bridge.status(),
                "sad_gate": self.ear_bridge.sad_gate.status(),
                "detached_sad_gate": bool(self.ear_bridge.detached_sad_gate),
                "duplex_jepa": self.duplex_reflex.status(),
                "mouth_mode": self._mouth_mode,
                "mouth_engine": self._direct_audio_config["mouth_engine"],
                "steering": dict(self._steering_scales_8),
                "active_dial": self._steerspeech_verdict.to_dict(),
                "onset_guard_enabled": self._onset_guard_enabled,
            }

    def update_pipeline(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Hot-swap Audio IN (Ear), Audio OUT (Mouth), Reflex, and direct audio endpoints live."""
        from kvlink.studio.pipeline_topology import (
            build_available_platoear_adapters,
            forward_ear_sidecar_reload,
            validate_lan_url,
        )

        data = dict(payload or {})
        reload_receipt: Optional[dict[str, Any]] = None
        selected_adapter_meta: Optional[dict[str, Any]] = None

        with self._lock:
            ear_url = self.endpoints.ear_url
            mouth_url = self.endpoints.mouth_url
            reflex_url = self.endpoints.reflex_url
            igor_audio_url = self.endpoints.igor_audio_url
            qwen4_audio_url = self.endpoints.qwen4_audio_url

            if "ear_url" in data:
                raw = str(data.get("ear_url") or "").strip()
                ear_url = validate_lan_url(raw, allow_empty=True, field_name="ear_url") or None
            if "mouth_url" in data:
                raw = str(data.get("mouth_url") or "").strip()
                mouth_url = validate_lan_url(raw, allow_empty=True, field_name="mouth_url") or None
            if "reflex_url" in data:
                raw = str(data.get("reflex_url") or "").strip()
                reflex_url = validate_lan_url(raw, allow_empty=True, field_name="reflex_url") or None
            if "igor_audio_url" in data:
                raw = str(data.get("igor_audio_url") or "").strip()
                igor_audio_url = validate_lan_url(raw, allow_empty=True, field_name="igor_audio_url") or None
                if igor_audio_url:
                    self._catalog_igor_audio_url = igor_audio_url
            if "qwen4_audio_url" in data:
                raw = str(data.get("qwen4_audio_url") or "").strip()
                qwen4_audio_url = validate_lan_url(raw, allow_empty=True, field_name="qwen4_audio_url") or None
                if qwen4_audio_url:
                    self._catalog_qwen4_audio_url = qwen4_audio_url
                    self._flare_audio_url = qwen4_audio_url
                    self._flare_audio_enabled = True
                else:
                    self._flare_audio_enabled = False
            if "flare_audio_url" in data:
                raw = str(data.get("flare_audio_url") or "").strip()
                if raw:
                    self._flare_audio_url = validate_lan_url(raw, field_name="flare_audio_url")
                    self._catalog_qwen4_audio_url = self._flare_audio_url
                    self._flare_audio_enabled = True
                    qwen4_audio_url = self._flare_audio_url
                else:
                    self._flare_audio_enabled = False
                    if "qwen4_audio_url" not in data:
                        qwen4_audio_url = None
            if "direct_audio_protocol" in data and data.get("direct_audio_protocol") is not None:
                proto = str(data["direct_audio_protocol"]).strip().lower()
                if proto in ("sglang_precomputed_embeddings", "flare_audio_embeds"):
                    self._active_direct_audio_protocol = proto

            if "audio_in_mode" in data and data.get("audio_in_mode") is not None:
                aim = str(data["audio_in_mode"]).strip().lower()
                if aim not in ("neural_link", "asr_pipeline", "off"):
                    raise ValueError(f"Unsupported audio_in_mode {aim!r}")
                self._audio_in_mode = aim

            if "adapter_id" in data and data.get("adapter_id") is not None:
                aid = str(data["adapter_id"]).strip()
                self._ear_adapter_id = aid or None
                all_adapters = build_available_platoear_adapters(self.kernel, self)
                matched = next(
                    (
                        a
                        for a in all_adapters
                        if a["adapter_id"] == aid
                        or (a.get("checkpoint") and str(a["checkpoint"]) == aid)
                    ),
                    None,
                )
                if matched:
                    selected_adapter_meta = dict(matched)
                    self._ear_adapter_id = str(matched["adapter_id"])
                    if not data.get("ear_version"):
                        data["ear_version"] = matched["ear_version"]
                    if data.get("hidden_size") is None:
                        self._ear_hidden_size_override = int(matched["target_hidden_size"])
                    if data.get("checkpoint_path") is None and matched.get("checkpoint_path"):
                        data["checkpoint_path"] = matched["checkpoint_path"]
                    if data.get("enforce_unit_rms") is None:
                        self._ear_enforce_unit_rms = bool(matched["enforce_unit_rms"])

            if "hidden_size" in data and data.get("hidden_size") is not None:
                hs = int(data["hidden_size"])
                if hs <= 0:
                    raise ValueError("hidden_size must be positive")
                self._ear_hidden_size_override = hs
            if "enforce_unit_rms" in data and data.get("enforce_unit_rms") is not None:
                self._ear_enforce_unit_rms = bool(data["enforce_unit_rms"])

            if "mouth_enabled" in data and data.get("mouth_enabled") is not None:
                self._mouth_enabled = bool(data["mouth_enabled"])
            elif "enabled" in data and data.get("enabled") is not None:
                slot = str(data.get("slot") or "audio_out").strip().lower()
                if slot == "reflex":
                    self._reflex_enabled = bool(data["enabled"])
                elif slot == "audio_in":
                    self._audio_in_mode = "neural_link" if bool(data["enabled"]) else "off"
                else:
                    self._mouth_enabled = bool(data["enabled"])

            if "reflex_enabled" in data and data.get("reflex_enabled") is not None:
                self._reflex_enabled = bool(data["reflex_enabled"])

            if "voice_reasoning_effort" in data and data.get("voice_reasoning_effort") is not None:
                self._voice_reasoning_effort = normalize_voice_reasoning_effort(str(data["voice_reasoning_effort"]))

            if "voice_packet_mode" in data and data.get("voice_packet_mode") is not None:
                pm = str(data["voice_packet_mode"]).strip().lower()
                if pm not in ("clean_speech", "full_packet"):
                    raise ValueError(f"Unsupported voice_packet_mode={pm!r}; expected 'clean_speech' or 'full_packet'")
                self._voice_packet_mode = pm

            if "include_xray" in data and data.get("include_xray") is not None:
                self._include_xray = bool(data["include_xray"])
                self.ear_bridge.include_xray = self._include_xray
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.include_xray = self._include_xray
                    ws_sess.ear_bridge.include_xray = self._include_xray

            if "greeting_mode" in data and data.get("greeting_mode") is not None:
                self._greeting_mode = normalize_voice_greeting_mode(str(data["greeting_mode"]))
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.default_greeting_mode = self._greeting_mode

            if "greeting_text" in data and data.get("greeting_text") is not None:
                g_txt = str(data["greeting_text"]).strip()[:240]
                self._greeting_text = g_txt or DEFAULT_VOICE_GREETING_TEXT
                for ws_sess in self._active_ws_sessions.values():
                    ws_sess.default_greeting_text = self._greeting_text

            raw_mouth_mode = data.get("mouth_mode")
            if raw_mouth_mode is not None and str(raw_mouth_mode).strip().lower() == "off":
                self._mouth_enabled = False
                data.pop("mouth_mode", None)
            elif raw_mouth_mode is not None and str(raw_mouth_mode).strip():
                if "mouth_enabled" not in data and "enabled" not in data:
                    self._mouth_enabled = True

            # Promote to live mode whenever any real sidecar URL is attached
            has_any_live_ep = bool(
                ear_url or mouth_url or reflex_url or igor_audio_url or qwen4_audio_url or self.endpoints.brain_url
            )
            if has_any_live_ep and self.mode != "live":
                self.mode = "live"

            self.endpoints = OrganEndpointConfig(
                ear_url=ear_url,
                reflex_url=reflex_url,
                brain_url=self.endpoints.brain_url,
                igor_audio_url=igor_audio_url,
                qwen4_audio_url=qwen4_audio_url,
                memory_url=self.endpoints.memory_url,
                mouth_url=mouth_url,
                world_url=self.endpoints.world_url,
                brain_model=self.endpoints.brain_model,
                max_tokens=self.endpoints.max_tokens,
                request_timeout_s=self.endpoints.request_timeout_s,
            )
            self.ear_bridge.ear_http_url = ear_url
            self.duplex_reflex.reflex_http_url = reflex_url

            organ_payload: dict[str, Any] = {}
            for k in (
                "ear_version",
                "ear_bridge_version",
                "ear_bridge_checkpoint",
                "duplex_version",
                "duplex_jepa_version",
                "tick_ms",
                "mouth_mode",
                "mouth_engine",
                "steering_scales",
                "steerspeech_affect",
                "steerspeech_alpha",
                "onset_guard_enabled",
                "detached_sad_gate",
            ):
                if k in data and data[k] is not None:
                    organ_payload[k] = data[k]
            if data.get("checkpoint_path") is not None:
                organ_payload["ear_bridge_checkpoint"] = str(data["checkpoint_path"]).strip() or None
                if "ear_version" not in organ_payload:
                    organ_payload["ear_version"] = self.ear_bridge.active_version

            organ_res = self.select_organ(organ_payload) if organ_payload else {}
            self._descriptors = self._build_descriptors()
            eff_ear_url = self.endpoints.ear_url
            eff_ckpt = self.ear_bridge.checkpoint_path
            eff_ver = self.ear_bridge.active_version
            eff_aid = self._ear_adapter_id
            eff_dim = self._ear_hidden_size_override or (
                int(selected_adapter_meta["target_hidden_size"]) if selected_adapter_meta else None
            )
            eff_fam = (
                str(selected_adapter_meta["target_backbone_family"])
                if selected_adapter_meta
                else ("muse_glimmer" if eff_dim == 6656 else ("qwen4" if eff_dim == 2048 else None))
            )
            eff_proto = (
                str(selected_adapter_meta["direct_audio_protocol"])
                if selected_adapter_meta
                else (
                    "sglang_precomputed_embeddings"
                    if eff_dim == 6656
                    else ("flare_audio_embeds" if eff_dim == 2048 else None)
                )
            )
            eff_rms = (
                self._ear_enforce_unit_rms
                if self._ear_enforce_unit_rms is not None
                else (bool(selected_adapter_meta["enforce_unit_rms"]) if selected_adapter_meta else None)
            )

        if bool(data.get("reload_sidecar")) and eff_ear_url:
            reload_receipt = forward_ear_sidecar_reload(
                eff_ear_url,
                checkpoint_path=eff_ckpt,
                ear_version=eff_ver,
                adapter_id=eff_aid,
                target_hidden_size=eff_dim,
                target_backbone_family=eff_fam,
                direct_audio_protocol=eff_proto,
                enforce_unit_rms=eff_rms,
            )

        return {
            "ok": True,
            "organ_update": organ_res,
            "selected_adapter": selected_adapter_meta,
            "sidecar_reload": reload_receipt,
            "chimera_status": self.get_status(),
        }

    def get_steerspeech_lora(self) -> dict[str, Any]:
        """Return `SteerSpeech` 8-dial safe scaling state (`alpha=0.0` exact identity bypass, `angry <= 0.75`)."""
        with self._lock:
            steering = dict(self._steering_scales_8)
            active_dial = self._steerspeech_verdict.to_dict()
            clamp_status = self.steerspeech_clamp.status()
        return {
            "ok": True,
            "adapter": "steerspeech_8dial",
            "alpha_max_angry": clamp_status["alpha_max_angry"],
            "alpha0_exact_identity_bypass": True,
            "max_abs_kl": 0.0 if steering.get("all_identity_bypass") else None,
            "axes": list(steering["axes"]),
            "requested_scales": list(steering["requested_scales"]),
            "effective_scales": list(steering["effective_scales"]),
            "verdicts": list(steering["verdicts"]),
            "any_clamped": bool(steering["any_clamped"]),
            "all_identity_bypass": bool(steering["all_identity_bypass"]),
            "active_dial": active_dial,
        }

    def update_steerspeech_lora(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Update `SteerSpeech` 8-dial scales with strict `angry <= 0.75` clamp and `alpha=0.0` exact bypass."""
        data = dict(payload or {})
        with self._lock:
            if data.get("reset") is True:
                scales_in: Any = [0.0] * len(STEERSPEECH_DIAL_AXES)
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(scales_in)
                self._steerspeech_verdict = self.steerspeech_clamp.clamp("calm", 0.0)
            elif "steering_scales" in data and data["steering_scales"] is not None:
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(data["steering_scales"])
                eff = self._steering_scales_8["effective_scales"]
                best_idx = max(range(len(eff)), key=lambda i: eff[i])
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(
                    STEERSPEECH_DIAL_AXES[best_idx],
                    self._steering_scales_8["requested_scales"][best_idx],
                )
            elif "scales" in data and data["scales"] is not None:
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(data["scales"])
                eff = self._steering_scales_8["effective_scales"]
                best_idx = max(range(len(eff)), key=lambda i: eff[i])
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(
                    STEERSPEECH_DIAL_AXES[best_idx],
                    self._steering_scales_8["requested_scales"][best_idx],
                )
            elif "affect" in data or "steerspeech_affect" in data or "alpha" in data or "steerspeech_alpha" in data:
                aff = str(
                    data.get("affect")
                    if data.get("affect") is not None
                    else (data.get("steerspeech_affect") or self._steerspeech_verdict.affect)
                )
                raw_alpha = (
                    data.get("alpha")
                    if data.get("alpha") is not None
                    else (
                        data.get("steerspeech_alpha")
                        if data.get("steerspeech_alpha") is not None
                        else self._steerspeech_verdict.requested_alpha
                    )
                )
                alp = float(raw_alpha)
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(aff, alp)
                scales_map = {axis: 0.0 for axis in STEERSPEECH_DIAL_AXES}
                if self._steerspeech_verdict.affect in scales_map:
                    scales_map[self._steerspeech_verdict.affect] = alp
                self._steering_scales_8 = self.steerspeech_clamp.clamp_steering_scales_8(scales_map)
            else:
                raise ValueError(
                    "Provide 'steering_scales' (8-element list or axis map), 'affect'+'alpha', or 'reset': true"
                )

            # Sync active direct-audio WS sessions immediately
            for ws_sess in self._active_ws_sessions.values():
                ws_sess.mouth.update_dials(self._steering_scales_8["effective_scales"])

        return self.get_steerspeech_lora()

    def get_live_telemetry(self, *, watchdog: Any = None) -> dict[str, Any]:
        """Return live 5-state Duplex-JEPA probs, RetconShear GDN-30 epoch, `/dev/shm` count, & LCARS metrics."""
        from kvlink.os_core.lcars_watchdog import read_host_mem_available_gib

        with self._lock:
            snap = self.controller.snapshot()
            raw_probs = dict(snap.get("duplex_probs") or {})
            if self.duplex_reflex._history:
                raw_probs = dict(self.duplex_reflex._history[-1].get("probs") or raw_probs)
            ws_sessions = list(self._active_ws_sessions.values())
            for s in ws_sessions:
                if s._last_duplex_decision is not None:
                    raw_probs = dict(s._last_duplex_decision.probs)
            five_state = {
                "idle": round(float(raw_probs.get("idle", 0.0)), 4),
                "wait": round(float(raw_probs.get("wait", 1.0 if not raw_probs else 0.0)), 4),
                "yield_speak": round(float(raw_probs.get("yield_speak", raw_probs.get("yield", 0.0))), 4),
                "backchannel": round(float(raw_probs.get("backchannel", 0.0)), 4),
                "barge_in": round(float(raw_probs.get("barge_in", 0.0)), 4),
            }
            shm_tracked = self.flare_client.shm_writer.active_count()
            shm_prefix = self.flare_client.shm_writer.prefix
            shm_dir = self.flare_client.shm_writer.shm_dir
            rollback_status = self.rollback_manager.status()
            ear_status = self.ear_bridge.status()
            reflex_status = self.duplex_reflex.status()
            last_latency = dict(self._last_latency)
            mouth_mode = self._mouth_mode
            steering = dict(self._steering_scales_8)
            active_ws_count = len(ws_sessions)

        host_shm_count = count_shm_spans(prefix=shm_prefix, shm_dir=shm_dir)
        mem_avail_gib = read_host_mem_available_gib()
        lcars_snap: dict[str, Any]
        if watchdog is not None and hasattr(watchdog, "snapshot"):
            try:
                lcars_snap = dict(watchdog.snapshot())
            except Exception:
                lcars_snap = {"alert_level": "GREEN", "mem_available_gib": mem_avail_gib}
        else:
            floor_gib = host_memory.ram_floor_gib()
            lcars_snap = {
                "alert_level": "GREEN" if (
                    mem_avail_gib is None or mem_avail_gib >= host_memory.ram_yellow_gib(floor_gib)
                ) else ("YELLOW" if mem_avail_gib >= host_memory.ram_red_gib(floor_gib) else "RED"),
                "ram_floor_gib": floor_gib,
                "mem_available_gib": mem_avail_gib,
                "vram_telemetry": "cpu_only_telemetry",
                "latency_ms": last_latency,
            }

        return {
            "ok": True,
            "ws_endpoint": "/ws/studio/chimera/direct_audio",
            "ws_atomic_frame_ms": ATOMIC_WS_FRAME_MS,
            "active_ws_sessions": active_ws_count,
            "duplex_jepa_5state": {
                "version": reflex_status["version"],
                "tick_ms": reflex_status["tick_ms"],
                "tick_hz": reflex_status.get("tick_hz", 50.0),
                "size_kb": reflex_status.get("size_kb"),
                "barge_in_ms": reflex_status.get("barge_in_ms"),
                "supports_idle": reflex_status["supports_idle"],
                "probs": five_state,
                "thresholds": reflex_status["thresholds"],
            },
            "sad_gate": ear_status["sad_gate"],
            "brick_mount_guard": self.brick_guard.status(),
            "retconshear_gdn30": rollback_status,
            "shm_spans": {
                "prefix": shm_prefix,
                "active_tracked": shm_tracked,
                "active_on_disk": host_shm_count,
            },
            "ear_bridge": ear_status,
            "mouth": {
                "mouth_mode": mouth_mode,
                "steering": steering,
            },
            "lcars_watchdog": lcars_snap,
            "last_latency": last_latency,
        }

    def get_flare_audio_health(self, *, probe_live: bool = False) -> dict[str, Any]:
        """Return live status of `flare-h7-chimera-audio`, Ear Bridge, Duplex-JEPA & Mouth Safety Pack."""
        with self._lock:
            flare_url = self._flare_audio_url
            flare_active = bool(self._flare_audio_enabled)
            ear_status = self.ear_bridge.status()
            duplex_status = self.duplex_reflex.status()
            onset_status = {**self.onset_guard.summary(), "enabled": self._onset_guard_enabled}
            steer_status = {
                **self.steerspeech_clamp.status(),
                "active_dial": self._steerspeech_verdict.to_dict(),
            }
            max_tokens = int(self.endpoints.max_tokens)
            active_shm = list(self.flare_client.shm_writer.active_paths())
            client_ref = self.flare_client

        live_probe = client_ref.probe_health() if probe_live else None
        receipt = build_direct_audio_anti_cheat_receipt(
            audio_embeds_via_flare_arena=True,
            caller_transcript_passed_to_llm=False,
            asr_calls=0,
            ear_bridge_version=ear_status["active_version"],
            duplex_jepa_version=duplex_status["version"],
            steerspeech_alpha0_max_abs_kl=0.0,
        )
        return {
            "ok": True,
            "mode": self.mode,
            "flare_audio_embeds": {
                "active": flare_active,
                "url": flare_url,
                "transport": "shm_bf16",
                "hidden_size": FLARE_AUDIO_HIDDEN_SIZE,
                "placeholder_token_id": FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
                "max_tokens": max_tokens,
                "thinking_token_budget": None,
                "active_shm_leases": len(active_shm),
                "live_probe": live_probe,
            },
            "ear_bridge": ear_status,
            "duplex_jepa": duplex_status,
            "onset_breath_chime_guard": onset_status,
            "steerspeech_ch3v3": steer_status,
            "anti_cheat_receipt": receipt,
        }

    def get_config(self) -> dict[str, Any]:
        """Return active Chimera Direct Neural Audio, streaming, Duplex-JEPA, AEC, Safety Pack & organ endpoint settings."""
        flare_health = self.get_flare_audio_health(probe_live=False)
        with self._lock:
            return {
                "ok": True,
                "mode": self.mode,
                "voice_reasoning_effort": self._voice_reasoning_effort,
                "greeting_mode": self._greeting_mode,
                "greeting_text": self._greeting_text,
                "streaming_config": self.streaming_config.to_dict(),
                "voice_pack": dict(self._voice_pack),
                "direct_audio_config": dict(self._direct_audio_config),
                "duplex_thresholds": {
                    "tau_yield": float(self.controller.config.duplex_tau_yield),
                    "tau_barge": float(self.controller.config.duplex_tau_barge),
                    "tau_backchannel": float(self.controller.config.duplex_tau_backchannel),
                },
                "flare_audio_embeds": flare_health["flare_audio_embeds"],
                "ear_bridge": flare_health["ear_bridge"],
                "duplex_jepa": flare_health["duplex_jepa"],
                "onset_breath_chime_guard": flare_health["onset_breath_chime_guard"],
                "steerspeech_ch3v3": flare_health["steerspeech_ch3v3"],
                "anti_cheat_receipt": flare_health["anti_cheat_receipt"],
                "endpoints": {
                    "ear_url": self.endpoints.ear_url or "",
                    "reflex_url": self.endpoints.reflex_url or "",
                    "brain_url": self.endpoints.brain_url or "",
                    "igor_audio_url": self.endpoints.igor_audio_url or "",
                    "qwen4_audio_url": self.endpoints.qwen4_audio_url or "",
                    "memory_url": self.endpoints.memory_url or "",
                    "mouth_url": self.endpoints.mouth_url or "",
                    "world_url": self.endpoints.world_url or "",
                    "brain_model": self.endpoints.brain_model,
                    "max_tokens": int(self.endpoints.max_tokens),
                },
            }

    def update_streaming_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Update `StreamingTTSConfig`, Direct Neural Audio WS transport, Dual-Mouth, AEC, Duplex-JEPA thresholds & organ routes."""
        data = dict(payload or {})
        with self._lock:
            self.streaming_config = self.streaming_config.with_updates(data)
            self._voice_pack["active_persona"] = self.streaming_config.persona_preset
            self._last_latency["profile_id"] = self.streaming_config.profile_id

            if "transport_mode" in data and data["transport_mode"] is not None:
                tm = str(data["transport_mode"]).strip().lower()
                if tm == "platoear_ws":
                    tm = "direct_audio_ws"
                if tm not in VALID_TRANSPORT_MODES:
                    raise ValueError(
                        f"Unsupported transport_mode={tm!r}; expected one of {VALID_TRANSPORT_MODES}"
                    )
                self._direct_audio_config["transport_mode"] = tm

            if "ws_url" in data and data["ws_url"] is not None:
                ws_url = str(data["ws_url"]).strip()
                if ws_url and not _is_allowed_local_endpoint(ws_url, allow_ws=True):
                    raise ValueError(
                        f"ws_url must target loopback or private LAN (ws/wss/http/https), got {ws_url!r}"
                    )
                self._direct_audio_config["ws_url"] = ws_url

            if "mouth_engine" in data and data["mouth_engine"] is not None:
                me = str(data["mouth_engine"]).strip().lower()
                if me not in VALID_MOUTH_ENGINES:
                    raise ValueError(
                        f"Unsupported mouth_engine={me!r}; expected one of {VALID_MOUTH_ENGINES}"
                    )
                self._direct_audio_config["mouth_engine"] = me

            if "aec_loopback_enabled" in data and data["aec_loopback_enabled"] is not None:
                self._direct_audio_config["aec_loopback_enabled"] = bool(data["aec_loopback_enabled"])

            if "detached_sad_gate" in data and data["detached_sad_gate"] is not None:
                self.ear_bridge.detached_sad_gate = bool(data["detached_sad_gate"])
                self._direct_audio_config["detached_sad_gate"] = bool(self.ear_bridge.detached_sad_gate)

            if "voice_reasoning_effort" in data and data["voice_reasoning_effort"] is not None:
                self._voice_reasoning_effort = normalize_voice_reasoning_effort(str(data["voice_reasoning_effort"]))

            if "greeting_mode" in data and data["greeting_mode"] is not None:
                self._greeting_mode = normalize_voice_greeting_mode(str(data["greeting_mode"]))

            if "greeting_text" in data and data["greeting_text"] is not None:
                g_txt = str(data["greeting_text"]).strip()[:240]
                self._greeting_text = g_txt or DEFAULT_VOICE_GREETING_TEXT

            if "aec_erle_db" in data:
                raw_erle = data["aec_erle_db"]
                if raw_erle is None or raw_erle == "":
                    self._direct_audio_config["aec_erle_db"] = None
                else:
                    erle = float(raw_erle)
                    if not math.isfinite(erle):
                        raise ValueError("aec_erle_db must be finite")
                    self._direct_audio_config["aec_erle_db"] = round(erle, 2)

            # Duplex-JEPA v3b/v4/v4b sensitivity thresholds
            tau_y = data.get("duplex_tau_yield")
            tau_b = data.get("duplex_tau_barge")
            tau_bc = data.get("duplex_tau_backchannel")
            if tau_y is not None or tau_b is not None or tau_bc is not None:
                self.controller.update_duplex_thresholds(
                    tau_yield=float(tau_y) if tau_y is not None else None,
                    tau_barge=float(tau_b) if tau_b is not None else None,
                    tau_backchannel=float(tau_bc) if tau_bc is not None else None,
                )
                self.duplex_reflex.tau_yield = float(self.controller.config.duplex_tau_yield)
                self.duplex_reflex.tau_barge = float(self.controller.config.duplex_tau_barge)
                self.duplex_reflex.tau_backchannel = float(self.controller.config.duplex_tau_backchannel)

            if "flare_audio_enabled" in data and data["flare_audio_enabled"] is not None:
                self._flare_audio_enabled = bool(data["flare_audio_enabled"])

            if "flare_audio_url" in data and data["flare_audio_url"] is not None:
                furl = str(data["flare_audio_url"]).strip().rstrip("/")
                if not _is_allowed_local_endpoint(furl):
                    raise ValueError(
                        f"flare_audio_url must target loopback or private LAN, got {furl!r}"
                    )
                self._flare_audio_url = furl

            if "ear_bridge_version" in data and data["ear_bridge_version"] is not None:
                self.ear_bridge.select_bridge(
                    str(data["ear_bridge_version"]),
                    checkpoint_path=data.get("ear_bridge_checkpoint"),
                )

            if "duplex_jepa_version" in data and data["duplex_jepa_version"] is not None:
                self.duplex_reflex = DuplexJepaReflexHook(
                    version=str(data["duplex_jepa_version"]),
                    tau_yield=float(self.controller.config.duplex_tau_yield),
                    tau_backchannel=float(self.controller.config.duplex_tau_backchannel),
                    tau_barge=float(self.controller.config.duplex_tau_barge),
                    reflex_http_url=self.endpoints.reflex_url,
                    session_id=self.clock.session_id,
                    retconshear=self.retconshear,
                )

            if "onset_guard_enabled" in data and data["onset_guard_enabled"] is not None:
                self._onset_guard_enabled = bool(data["onset_guard_enabled"])

            if "steerspeech_affect" in data or "steerspeech_alpha" in data:
                aff = str(
                    data.get("steerspeech_affect")
                    if data.get("steerspeech_affect") is not None
                    else self._steerspeech_verdict.affect
                )
                alp = float(
                    data.get("steerspeech_alpha")
                    if data.get("steerspeech_alpha") is not None
                    else self._steerspeech_verdict.requested_alpha
                )
                self._steerspeech_verdict = self.steerspeech_clamp.clamp(aff, alp)

            if (
                "flare_audio_url" in data
                or "ear_bridge_version" in data
                or "duplex_jepa_version" in data
            ):
                self.flare_client = FlareAudioEmbedsClient(
                    base_url=self._flare_audio_url,
                    model=self.endpoints.brain_model,
                    max_tokens=self.endpoints.max_tokens,
                    audit_dir=self._flare_audit_dir,
                    shm_writer=self.flare_client.shm_writer,
                    ear_bridge_version=self.ear_bridge.active_version,
                    duplex_jepa_version=self.duplex_reflex.version,
                )

            # Optional organ endpoint routing updates (validated loopback/private-LAN!)
            ep_in = data.get("endpoints") if isinstance(data.get("endpoints"), Mapping) else {}
            merged_ep: dict[str, Any] = {}
            for k in ("ear_url", "reflex_url", "brain_url", "igor_audio_url", "qwen4_audio_url", "memory_url", "mouth_url", "world_url"):
                if k in ep_in:
                    merged_ep[k] = str(ep_in[k]).strip() or None
                elif k in data:
                    merged_ep[k] = str(data[k]).strip() or None
            if merged_ep:
                new_qwen4 = merged_ep.get("qwen4_audio_url", self.endpoints.qwen4_audio_url)
                if "qwen4_audio_url" in merged_ep:
                    if new_qwen4:
                        self._flare_audio_url = str(new_qwen4).strip().rstrip("/")
                        self._flare_audio_enabled = True
                    else:
                        self._flare_audio_enabled = False
                self.endpoints = OrganEndpointConfig(
                    ear_url=merged_ep.get("ear_url", self.endpoints.ear_url),
                    reflex_url=merged_ep.get("reflex_url", self.endpoints.reflex_url),
                    brain_url=merged_ep.get("brain_url", self.endpoints.brain_url),
                    igor_audio_url=merged_ep.get("igor_audio_url", self.endpoints.igor_audio_url),
                    qwen4_audio_url=new_qwen4,
                    memory_url=merged_ep.get("memory_url", self.endpoints.memory_url),
                    mouth_url=merged_ep.get("mouth_url", self.endpoints.mouth_url),
                    world_url=merged_ep.get("world_url", self.endpoints.world_url),
                    brain_model=str(ep_in.get("brain_model") or self.endpoints.brain_model),
                    max_tokens=int(self.endpoints.max_tokens),
                    request_timeout_s=self.endpoints.request_timeout_s,
                )
                self.ear_bridge.ear_http_url = self.endpoints.ear_url
                self.duplex_reflex.reflex_http_url = self.endpoints.reflex_url
                self._descriptors = self._build_descriptors()

            cfg_dict = self.streaming_config.to_dict()
            vp_dict = dict(self._voice_pack)
            da_dict = dict(self._direct_audio_config)
            ep_dict = {
                "ear_url": self.endpoints.ear_url or "",
                "reflex_url": self.endpoints.reflex_url or "",
                "brain_url": self.endpoints.brain_url or "",
                "igor_audio_url": self.endpoints.igor_audio_url or "",
                "qwen4_audio_url": self.endpoints.qwen4_audio_url or "",
                "memory_url": self.endpoints.memory_url or "",
                "mouth_url": self.endpoints.mouth_url or "",
                "world_url": self.endpoints.world_url or "",
            }
            dt_dict = {
                "tau_yield": float(self.controller.config.duplex_tau_yield),
                "tau_barge": float(self.controller.config.duplex_tau_barge),
                "tau_backchannel": float(self.controller.config.duplex_tau_backchannel),
            }
        flare_health = self.get_flare_audio_health(probe_live=False)
        return {
            "ok": True,
            "streaming_config": cfg_dict,
            "voice_pack": vp_dict,
            "direct_audio_config": da_dict,
            "duplex_thresholds": dt_dict,
            "endpoints": ep_dict,
            "flare_audio_embeds": flare_health["flare_audio_embeds"],
            "ear_bridge": flare_health["ear_bridge"],
            "duplex_jepa": flare_health["duplex_jepa"],
            "onset_breath_chime_guard": flare_health["onset_breath_chime_guard"],
            "steerspeech_ch3v3": flare_health["steerspeech_ch3v3"],
            "anti_cheat_receipt": flare_health["anti_cheat_receipt"],
        }

    def mint_voice_persona(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Select a persona preset or mint natural personas from a 10s studio clean-mic WAV."""
        source_name = str(payload.get("source_name") or "studio_clean_mic_10s.wav").strip()
        active_persona = str(
            payload.get("persona_preset") or self.streaming_config.persona_preset or "hero"
        ).strip().lower()
        if active_persona not in DEFAULT_PERSONA_PRESETS:
            raise ValueError(
                f"Unknown persona_preset={active_persona!r}; expected one of {sorted(DEFAULT_PERSONA_PRESETS)}"
            )
        raw_personas = payload.get("personas")
        if isinstance(raw_personas, list) and raw_personas:
            req_personas = [str(p).strip().lower() for p in raw_personas if str(p).strip()]
        else:
            req_personas = ["hero", "grumpy", "sage"]
        if active_persona not in req_personas:
            req_personas.append(active_persona)

        wav_b64 = str(payload.get("wav_b64") or "").strip()
        minted_preview_b64 = ""
        duration_s = 0.0
        sample_rate = DEFAULT_MOUTH_SAMPLE_RATE
        dsp_engine = "preset_only"

        if wav_b64:
            wav_bytes = base64.b64decode(wav_b64)
            try:
                src_wav, sr = wav_bytes_to_float32(wav_bytes)
                sample_rate = int(sr)
                duration_s = round(float(src_wav.size) / max(float(sr), 1.0), 3)
                variants = mint_persona_variants(src_wav, sr=sr, personas=req_personas)
                preview_wav = variants[active_persona]
                minted_preview_b64 = base64.b64encode(float32_to_wav_bytes(preview_wav, sr=sr)).decode("ascii")
                dsp_engine = "td_psola_cepstral_vtl_wsola"
            except ImportError:
                with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                    sample_rate = wf.getframerate()
                    duration_s = round(wf.getnframes() / max(float(sample_rate), 1.0), 3)
                minted_preview_b64 = wav_b64
                dsp_engine = "stdlib_passthrough"

        with self._lock:
            self.streaming_config = self.streaming_config.with_updates({"persona_preset": active_persona})
            self._voice_pack = {
                "source_name": source_name if wav_b64 else "default_studio_pack",
                "custom_loaded": bool(wav_b64),
                "active_persona": active_persona,
                "minted_personas": req_personas,
                "duration_s": duration_s,
                "sample_rate": sample_rate,
                "dsp_engine": dsp_engine,
            }
            vp_dict = dict(self._voice_pack)
            cfg_dict = self.streaming_config.to_dict()

        return {
            "ok": True,
            "voice_pack": vp_dict,
            "streaming_config": cfg_dict,
            "preview_wav_b64": minted_preview_b64,
        }

    def _run_mouth(
        self,
        say_text: str,
        *,
        prosody_label: str,
        streaming_cfg: StreamingTTSConfig | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cfg = streaming_cfg or self.streaming_config
        spoken_text = normalize_for_speech(say_text)
        clauses = normalize_say_stream_chunks(say_text)
        adaptive_mf = compute_adaptive_max_frames(
            spoken_text,
            min_frames=cfg.min_max_frames,
            frames_per_word=cfg.frames_per_word,
            pad_frames=cfg.pad_frames,
            max_frames=cfg.max_frames_cap,
            style_hint=prosody_label,
        )

        if self.mode == "live" and self.endpoints.mouth_url and spoken_text:
            try:
                resp = _http_post_json(
                    self.endpoints.mouth_url,
                    {
                        "text": spoken_text,
                        "clauses": clauses,
                        "sample_rate": cfg.sample_rate,
                        "prosody_label": prosody_label,
                        "max_frames": adaptive_mf,
                        "streaming_config": cfg.to_dict(),
                    },
                    timeout_s=self.endpoints.request_timeout_s,
                )
                wav_b64 = str(resp.get("audio_wav_b64") or "")
                mouth_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ttfa_ms = float(resp.get("ttfa_ms", mouth_ms))
                return {
                    "spoken_text": spoken_text,
                    "clauses": clauses,
                    "audio_wav_b64": wav_b64,
                    "sample_rate": int(resp.get("sample_rate", cfg.sample_rate)),
                    "audio_duration_ms": float(resp.get("audio_duration_ms", 0.0)),
                    "mouth_ms": mouth_ms,
                    "ttfa_ms": round(ttfa_ms, 2),
                    "adaptive_max_frames": adaptive_mf,
                    "streaming_profile": cfg.profile_id,
                    "provider_id": self._descriptors[OrganRole.MOUTH].provider_id,
                }
            except Exception as exc:
                wav_bytes, dur_ms = synthesize_loopback_wav_24khz(spoken_text)
                mouth_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "spoken_text": spoken_text,
                    "clauses": clauses,
                    "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                    "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
                    "audio_duration_ms": dur_ms,
                    "mouth_ms": mouth_ms,
                    "ttfa_ms": mouth_ms,
                    "adaptive_max_frames": adaptive_mf,
                    "streaming_profile": cfg.profile_id,
                    "provider_id": self._descriptors[OrganRole.MOUTH].provider_id,
                    "degraded_reason": str(exc),
                }

        persona_spec = DEFAULT_PERSONA_PRESETS.get(cfg.persona_preset)
        pitch_scale = (2.0 ** (persona_spec.f0_semitones / 12.0)) if persona_spec else 1.0
        base_freq = (440.0 if prosody_label == "urgency" else 330.0) * pitch_scale
        if cfg.wsola_expressive_dial > 0.0:
            base_freq *= 1.0 + 0.06 * cfg.wsola_expressive_dial
        wav_bytes, dur_ms = synthesize_loopback_wav_24khz(spoken_text or "ready", base_freq_hz=base_freq)
        mouth_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "spoken_text": spoken_text,
            "clauses": clauses,
            "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
            "audio_duration_ms": dur_ms,
            "mouth_ms": mouth_ms,
            "ttfa_ms": mouth_ms,
            "adaptive_max_frames": adaptive_mf,
            "streaming_profile": cfg.profile_id,
            "provider_id": self._descriptors[OrganRole.MOUTH].provider_id,
        }

    def get_status(self) -> dict[str, Any]:
        """Return full 6-organ status, controller state, B10 facts, and recent flight events."""
        with self._lock:
            organs = {role.value: desc.to_dict() for role, desc in self._descriptors.items()}
            b10_facts = self._collect_b10_facts()
            tombstones = list(self._b10_tombstones[-12:])
            history = list(self._transcript_history[-20:])
            streaming_cfg = self.streaming_config.to_dict()
            voice_pack = dict(self._voice_pack)
            last_latency = dict(self._last_latency)
            direct_audio_cfg = dict(self._direct_audio_config)
            endpoints_dict = {
                "ear_url": self.endpoints.ear_url or "",
                "reflex_url": self.endpoints.reflex_url or "",
                "brain_url": self.endpoints.brain_url or "",
                "igor_audio_url": self.endpoints.igor_audio_url or "",
                "qwen4_audio_url": self.endpoints.qwen4_audio_url or "",
                "memory_url": self.endpoints.memory_url or "",
                "mouth_url": self.endpoints.mouth_url or "",
                "world_url": self.endpoints.world_url or "",
            }
        snap = self.controller.snapshot()
        reduced = reduce_chimera_events(snap["recent_transitions"])
        flare_health = self.get_flare_audio_health(probe_live=False)
        mode_info = self.execution_mode_summary()
        return {
            "ok": True,
            "mode": self.mode,
            "voice_reasoning_effort": self._voice_reasoning_effort,
            "greeting_mode": self._greeting_mode,
            "greeting_text": self._greeting_text,
            "execution_mode": mode_info["execution_mode"],
            "live_neural_verified": mode_info["live_neural_verified"],
            "per_organ_modes": mode_info["per_organ_modes"],
            "session_id": self.clock.session_id,
            "clock_ms": self.clock.now_ms(),
            "max_tokens": self.endpoints.max_tokens,
            "sample_rate_in": 16000,
            "sample_rate_out": DEFAULT_MOUTH_SAMPLE_RATE,
            "streaming_config": streaming_cfg,
            "direct_audio_config": direct_audio_cfg,
            "flare_audio_embeds": flare_health["flare_audio_embeds"],
            "ear_bridge": flare_health["ear_bridge"],
            "duplex_jepa": flare_health["duplex_jepa"],
            "onset_breath_chime_guard": flare_health["onset_breath_chime_guard"],
            "steerspeech_ch3v3": flare_health["steerspeech_ch3v3"],
            "anti_cheat_receipt": flare_health["anti_cheat_receipt"],
            "endpoints": endpoints_dict,
            "voice_pack": voice_pack,
            "last_latency": last_latency,
            "organs": organs,
            "controller": snap,
            "flight_summary": reduced,
            "b10_facts": b10_facts,
            "b10_tombstones": tombstones,
            "history": history,
        }

    def process_turn(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Handle a browser mic chunk or complete voice/text turn end-to-end."""
        t_start = time.perf_counter()
        ear = self._run_ear(payload)

        # Optional B10 fact extraction from incoming user utterance
        incoming_text = ear["transcript"]
        if incoming_text:
            for m in _B10_FACT_RE.finditer(incoming_text):
                self.upsert_b10_fact(m.group(1), m.group(2), source="voice_turn")
        if isinstance(payload.get("b10_updates"), Mapping):
            for k, v in payload["b10_updates"].items():
                self.upsert_b10_fact(str(k), str(v), source="explicit_b10")

        with self._lock:
            self._chunk_counter += 1
            chunk_id = str(payload.get("chunk_id") or f"chk_{self._chunk_counter:05d}")

        is_final = bool(payload.get("is_final", True))
        vad_speech = bool(payload.get("vad_speech", not is_final))
        default_eou = 0.95 if is_final else 0.25
        eou_prob = float(payload.get("eou_prob", default_eou))
        surprise = float(payload.get("surprise_score", 0.0))
        duration_ms = float(payload.get("duration_ms", 200.0))
        silence_ms = float(payload.get("silence_ms", 0.0))

        raw_dp = payload.get("duplex_probs")
        duplex_probs = dict(raw_dp) if isinstance(raw_dp, Mapping) else None
        is_backchannel = bool(payload.get("is_backchannel", False))

        chunk = ListeningChunk(
            chunk_id=chunk_id,
            duration_ms=duration_ms,
            transcript_delta=incoming_text,
            rms=0.0 if ear["digital_silence"] else float(ear["rms"]),
            peak=0.0 if ear["digital_silence"] else float(ear["peak"]),
            vad_speech=vad_speech,
            eou_prob=eou_prob,
            prosody_label=ear["prosody_label"],
            prosody_score=ear["prosody_score"],
            surprise_score=surprise,
            is_final=is_final and not ear["digital_silence"],
            silence_ms=silence_ms,
            is_backchannel=is_backchannel,
            duplex_probs=duplex_probs,
        )
        transition = self.controller.ingest_chunk(chunk)

        if transition.rejected_silence:
            return {
                "ok": True,
                "code": "NO_SPEECH_DIGITAL_SILENCE",
                "rejected_silence": True,
                "transition": transition.to_dict(),
                "turn_state": transition.next_state.value,
                "controller": self.controller.snapshot(),
                "b10_facts": self._collect_b10_facts(),
                "timings_ms": {"ear": ear["ear_ms"], "total": round((time.perf_counter() - t_start) * 1000.0, 2)},
            }

        b10_facts = self._collect_b10_facts()
        full_transcript = self.controller.transcript or incoming_text
        think_text = ""
        say_text = ""
        spoken_text = ""
        clauses: list[str] = []
        audio_wav_b64 = ""
        audio_duration_ms = 0.0
        brain_ms = 0.0
        mouth_ms = 0.0
        ttfa_ms: Optional[float] = None
        adaptive_mf: Optional[int] = None
        brain_telemetry: dict[str, Any] = {}

        with self._lock:
            turn_streaming_cfg = self.streaming_config
        cfg_override: dict[str, Any] = {}
        if isinstance(payload.get("streaming_config"), Mapping):
            cfg_override.update(payload["streaming_config"])
        for k in ("p6_c1_low_latency", "wsola_expressive_dial", "wsola_axis", "persona_preset"):
            if k in payload and payload[k] is not None:
                cfg_override[k] = payload[k]
        if cfg_override:
            turn_streaming_cfg = turn_streaming_cfg.with_updates(cfg_override)

        if transition.yield_decision is TurnYieldDecision.YIELD_SPEAK and full_transcript:
            brain = self._run_brain(
                full_transcript,
                prosody_label=ear["prosody_label"],
                b10_facts=b10_facts,
                premount_topics=transition.premount_topics,
            )
            think_text = brain["think"]
            say_text = brain["say"]
            brain_ms = brain["brain_ms"]
            brain_telemetry = {
                "provider_id": brain.get("provider_id"),
                "model": brain.get("model"),
                "max_tokens": brain.get("max_tokens", self.endpoints.max_tokens),
                "finish_reason": brain.get("finish_reason"),
                "cutoff": bool(brain.get("cutoff", False)),
                "usage": brain.get("usage") or {},
                "degraded_reason": brain.get("degraded_reason"),
            }

            mouth = self._run_mouth(
                say_text,
                prosody_label=ear["prosody_label"],
                streaming_cfg=turn_streaming_cfg,
            )
            spoken_text = mouth["spoken_text"]
            clauses = mouth["clauses"]
            audio_wav_b64 = mouth["audio_wav_b64"]
            audio_duration_ms = mouth["audio_duration_ms"]
            mouth_ms = mouth["mouth_ms"]
            ttfa_ms = float(mouth.get("ttfa_ms", mouth_ms))
            adaptive_mf = int(mouth.get("adaptive_max_frames", 200))

            turn_record = {
                "seq": transition.seq,
                "turn_id": transition.turn_id,
                "ts_ms": transition.ts_ms,
                "user_transcript": full_transcript,
                "prosody_label": ear["prosody_label"],
                "voe_alpha": transition.voe_alpha,
                "think": think_text,
                "say": say_text,
                "spoken_text": spoken_text,
                "premount_topics": list(transition.premount_topics),
                "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
                "audio_duration_ms": audio_duration_ms,
                "ttfa_ms": ttfa_ms,
                "adaptive_max_frames": adaptive_mf,
                "streaming_profile": turn_streaming_cfg.profile_id,
                "persona_preset": turn_streaming_cfg.persona_preset,
                "wsola_expressive_dial": turn_streaming_cfg.wsola_expressive_dial,
            }
            with self._lock:
                self._transcript_history.append(turn_record)
                if len(self._transcript_history) > 40:
                    del self._transcript_history[:-40]

            if bool(payload.get("auto_complete_speech", False)):
                self.controller.complete_speech_and_listen()

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        eos_to_pcm16_ms = round(ear["ear_ms"] + brain_ms + (ttfa_ms if ttfa_ms is not None else mouth_ms), 2)
        if ttfa_ms is not None:
            with self._lock:
                self._last_latency = {
                    "ttfa_ms": round(ttfa_ms, 2),
                    "eos_to_pcm16_ms": eos_to_pcm16_ms,
                    "total_ms": total_ms,
                    "profile_id": turn_streaming_cfg.profile_id,
                    "adaptive_max_frames": adaptive_mf,
                }
        mode_info = self.execution_mode_summary()
        return {
            "ok": True,
            "mode": self.mode,
            "voice_reasoning_effort": self._voice_reasoning_effort,
            "greeting_mode": self._greeting_mode,
            "greeting_text": self._greeting_text,
            "execution_mode": mode_info["execution_mode"],
            "live_neural_verified": mode_info["live_neural_verified"],
            "provider_receipt": {
                "schema": "kvdeck.chimera.provider_receipt.v1",
                "session_id": self.clock.session_id,
                "turn_id": transition.turn_id,
                "execution_mode": mode_info["execution_mode"],
                "live_neural_verified": mode_info["live_neural_verified"],
                "per_organ_modes": mode_info["per_organ_modes"],
                "providers": {
                    "ear": {"provider_id": ear.get("provider_id"), "mode": mode_info["per_organ_modes"]["ear"]},
                    "brain": {
                        "provider_id": brain_telemetry.get("provider_id", self._descriptors[OrganRole.BRAIN].provider_id),
                        "mode": mode_info["per_organ_modes"]["brain"],
                        "max_tokens": brain_telemetry.get("max_tokens", self.endpoints.max_tokens),
                    },
                    "mouth": {
                        "provider_id": self._descriptors[OrganRole.MOUTH].provider_id,
                        "mode": mode_info["per_organ_modes"]["mouth"],
                        "synthetic_audio": mode_info["per_organ_modes"]["mouth"] != "live_neural",
                    },
                },
            },
            "turn_id": transition.turn_id,
            "turn_state": self.controller.state.value,
            "transition": transition.to_dict(),
            "yield_decision": transition.yield_decision.value,
            "sigkv_regime": transition.sigkv_regime.value,
            "voe_alpha": transition.voe_alpha,
            "prosody_label": ear["prosody_label"],
            "transcript": full_transcript,
            "think": think_text,
            "say": say_text,
            "spoken_text": spoken_text,
            "clauses": clauses,
            "audio_wav_b64": audio_wav_b64,
            "sample_rate": DEFAULT_MOUTH_SAMPLE_RATE,
            "audio_duration_ms": audio_duration_ms,
            "adaptive_max_frames": adaptive_mf,
            "streaming_config": turn_streaming_cfg.to_dict(),
            "b10_facts": b10_facts,
            "b10_tombstones": list(self._b10_tombstones[-12:]),
            "brain_telemetry": brain_telemetry,
            "controller": self.controller.snapshot(),
            "timings_ms": {
                "ear": ear["ear_ms"],
                "brain": brain_ms,
                "mouth": mouth_ms,
                "ttfa": ttfa_ms if ttfa_ms is not None else mouth_ms,
                "eos_to_pcm16": eos_to_pcm16_ms,
                "total": total_ms,
            },
        }

    def barge_in(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Propagate barge-in across CancellationRegistry, flush Mouth output, and track WS session targeting."""
        data = dict(payload or {})
        reason = str(data.get("reason") or "studio_user_barge_in")
        target_sid = str(data.get("session_id") or "").strip() or None
        raw_epoch = data.get("epoch")
        req_epoch = int(raw_epoch) if raw_epoch is not None else None
        raw_excl = data.get("exclude_scopes")
        exclude_scopes = tuple(str(s) for s in raw_excl) if isinstance(raw_excl, list) else ()
        tr = self.controller.trigger_barge_in(reason=reason, exclude_scopes=exclude_scopes)
        with self._lock:
            ws_matched = bool(target_sid and target_sid in self._active_ws_sessions)
            active_ws_ids = sorted(self._active_ws_sessions.keys())
        return {
            "ok": True,
            "session_id": target_sid or self.clock.session_id,
            "epoch": req_epoch,
            "ws_session_matched": ws_matched,
            "active_ws_session_ids": active_ws_ids,
            "turn_id": tr.turn_id,
            "turn_state": tr.next_state.value,
            "transition": tr.to_dict(),
            "cancelled_keys": list(tr.cancelled_keys),
            "mouth_flushed": True,
            "controller": self.controller.snapshot(),
        }


class _ChimeraHTTPServer(WebServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], daemon: ChimeraDaemon) -> None:
        self.chimera = daemon
        super().__init__(addr, _ChimeraRequestHandler)


class _ChimeraRequestHandler(BaseHTTPRequestHandler):
    server: _ChimeraHTTPServer  # type: ignore[assignment]

    def setup(self) -> None:
        if getattr(self.server.chimera.streaming_config, "tcp_nodelay", True):
            enable_tcp_nodelay(self.request)
        super().setup()

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        if path in ("/health", "/api/studio/chimera/status", "/status"):
            self._send_json(200, self.server.chimera.get_status())
            return
        if path in ("/config", "/api/studio/chimera/config"):
            self._send_json(200, self.server.chimera.get_config())
            return
        if path in ("/flare_audio/health", "/api/studio/chimera/flare_audio/health"):
            qs = urllib.parse.parse_qs(parsed.query)
            probe = str((qs.get("probe") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
            self._send_json(200, self.server.chimera.get_flare_audio_health(probe_live=probe))
            return
        self._send_json(404, {"ok": False, "error": f"Unknown GET path: {path}"})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                body = {}
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        if path in ("/turn", "/api/studio/chimera/turn"):
            self._send_json(200, self.server.chimera.process_turn(body))
            return
        if path in ("/barge_in", "/api/studio/chimera/barge_in"):
            self._send_json(200, self.server.chimera.barge_in(body))
            return
        if path in ("/config", "/api/studio/chimera/config"):
            try:
                self._send_json(200, self.server.chimera.update_streaming_config(body))
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return
        if path in ("/voice_pack", "/api/studio/chimera/voice_pack"):
            try:
                self._send_json(200, self.server.chimera.mint_voice_persona(body))
            except (ValueError, TypeError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return
        self._send_json(404, {"ok": False, "error": f"Unknown POST path: {path}"})


def create_chimera_http_server(
    host: str = "127.0.0.1",
    port: int = 8780,
    *,
    daemon: ChimeraDaemon | None = None,
) -> _ChimeraHTTPServer:
    """Create a loopback HTTP server exposing `chimerad` endpoints."""
    return _ChimeraHTTPServer((host, int(port)), daemon or ChimeraDaemon())


def main() -> None:
    ap = argparse.ArgumentParser(description="chimerad — 6-Organ Voice Operating Model Loopback Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--mode", choices=["loopback_echo", "live"], default="loopback_echo")
    ap.add_argument("--ear-url", default=None)
    ap.add_argument("--brain-url", default=None)
    ap.add_argument("--mouth-url", default=None)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_BRAIN_MAX_TOKENS)
    args = ap.parse_args()

    endpoints = OrganEndpointConfig(
        ear_url=args.ear_url,
        brain_url=args.brain_url,
        mouth_url=args.mouth_url,
        max_tokens=args.max_tokens,
    )
    daemon = ChimeraDaemon(mode=args.mode, endpoints=endpoints)
    srv = create_chimera_http_server(args.host, args.port, daemon=daemon)
    print(f"chimerad listening on http://{args.host}:{args.port} (mode={args.mode})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


__all__ = [
    "DEFAULT_MOUTH_SAMPLE_RATE",
    "DEFAULT_VOICE_REASONING_EFFORT",
    "MUSE_GLIMMER_AUDIO_HIDDEN_SIZE",
    "QWEN4_AUDIO_HIDDEN_SIZE",
    "QWEN4_PLACEHOLDER_TOKEN_ID",
    "QWEN4_IM_START_TOKEN_ID",
    "QWEN4_IM_END_TOKEN_ID",
    "QWEN4_THINK_START_TOKEN_ID",
    "QWEN4_THINK_END_TOKEN_ID",
    "QWEN4_THINK_OFF_PREFILL_IDS",
    "VOICE_REASONING_EFFORT_STRENGTH",
    "OrganEndpointConfig",
    "analyze_pcm16_bytes",
    "encode_qwen4_text_tokens",
    "build_flare_qwen4_direct_audio_request",
    "build_igor_direct_audio_request",
    "build_igor_recording_request",
    "normalize_voice_reasoning_effort",
    "VALID_VOICE_GREETING_MODES",
    "DEFAULT_VOICE_GREETING_MODE",
    "DEFAULT_VOICE_GREETING_TEXT",
    "normalize_voice_greeting_mode",
    "build_voice_greeting_llm_request",
    "synthesize_loopback_wav_24khz",
    "ChimeraDaemon",
    "create_chimera_http_server",
]

if __name__ == "__main__":
    main()
