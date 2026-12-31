"""Layer 0: KVBackendAdapter Protocol, HeliosAdapter (Blackwell GPU 0), and OpenAIFallbackAdapter.

Hard Standing Orders & Mythos 5.2 Milestone 2 Hardening:
  - Thinking/reasoning models MUST set `max_tokens >= 65536` (64k floor).
  - Official Qwen4 Thinking sampling: `temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`.
  - Protocol includes `capabilities()`, `patch_brick()`, `list_engine_bricks()`, `offload_bricks()`, `reload_bricks()`.
  - Extracted bricks are keyed on `(brick_id, content_sha, model_id, primer_sha)` and read Helios's real
    `n_tokens` / `n_pages` fields first with honest provenance (`measured` | `derived` | `fallback`).
  - `vram_map()` never double-counts `flare_snapshot_backing_pages` as `active_inflight_pages` and never
    substitutes silent fake hardcoded numbers when `/metrics` or `nvidia-smi` fails (`null` + `unavailable`).
  - Telemetry covers all 3 memory tiers: GPU 0 VRAM & Arena, Host DDR5 RAM + Helios Linux cgroup (`swap=0`),
    and configured NVMe + rolling 24h TBW guardrail (20 GiB/day cap, immutable-only spill policy).
  - Supports Helios M2 routes (`GET /v1/kv/bricks`, `POST /v1/kv/offload`, `POST /v1/kv/reload`) with
    graceful 404 capability detection, live `kvlink_loop` (`5.25 KiB` over-thinking sensor) SSE telemetry,
    and honest `dpo_scale` (`0.00–0.60`) capability detection (`baked core` vs `live`).
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import functools
import http.client
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Optional, Protocol, Sequence, runtime_checkable

from kvlink import host_memory, kept_start, whose_code
from kvlink.model_settings import CODING, DIRECT, OWN_KEYS, THINKING, claude_takes, least_thinking, sampling_for
from kvlink.refused_call import refused_call
from kvlink.studio import at_once, mailbox, moves, stopping, too_long
from kvlink.studio.brick_fronts import JoinedFront, LateText
from kvlink.studio.card_pages import ON_ITS_WAY, ROOM, STATES_ELSEWHERE, STATES_LEAVE, STORED_STATES, STORED_TEXT, state_pages, where_text
from kvlink.studio.chat_stream import HELD, LOST, QUIET, SILENT, ChatStream, says_no_room
from kvlink.studio.cloud_lists import openrouters_limits, takes
from kvlink.studio.cloud_models import (
    ADDRESS_VARIABLES,
    CLAUDE,
    CLAUDE_DEFAULT_MODEL,
    DEFAULT_MODELS,
    GEMINI,
    GEMINI_DEFAULT_MODEL,
    NAMES,
    OFFICIAL_ADDRESSES,
    OPENAI,
    OPENROUTER,
    SAMPLING_NAMES,
    CloudRefusal,
    CloudTrouble,
    OutputLimits,
    body_for_openai,
    broke_off,
    declined,
    is_official,
    maximum_in,
    no_key,
    open_here,
    usual_address,
    who_answers,
)

# Hard Standing Order: 256k default output ceiling (64k absolute floor) for thinking/reasoning models
MIN_THINKING_MAX_TOKENS: int = 65536
DEFAULT_THINKING_MAX_TOKENS: int = 262144
DEFAULT_COMPOSE_MODE_K_THRESHOLD: int = 0  # never: see `select_compose_mode_for_k`


class BackendTier(str, Enum):
    """3-Ring portability tier for KVDeck backends."""

    TEXT_API = "text_api"      # Ring 1: OpenAI / Anthropic / Gemini / vLLM / Ollama (0 KV endpoints)
    HYBRID = "hybrid"          # Ring 2: Local KV-native body + Cloud TEXT_API oracle escalation
    KV_NATIVE = "kv_native"    # Ring 3: Local Flare / Helios / LlamaCpp KV / TransformersKV


@dataclass(frozen=True)
class BackendCapability:
    """Single typed capability contract shared across `kvlink.studio` and `kvlink.os_core`."""

    tier: BackendTier
    adapter_name: str
    native_kv_bricks: bool = False
    supports_kv_offload: bool = False           # VRAM <-> RAM_WARM DMA
    supports_cuda_gdn_ortho: bool = False       # K>=8 jepa_gdn_ortho_sym_norm
    supports_inline_brick_ids: bool = False     # Helios /v1/kv/mount inline IDs
    supports_prefix_cache_control: bool = False # Anthropic cache_control / explicit breakpoints
    supports_native_tool_calls: bool = True     # OpenAI/Anthropic structured JSON tools[]
    supports_oracle_escalation: bool = False    # True iff oracle is wired (HYBRID / escalation)
    is_thinking_model: bool = True              # Fail-closed to True (Standing Order)
    default_max_tokens: int = DEFAULT_THINKING_MAX_TOKENS  # 262,144 (256k) standing default
    min_max_tokens: int = MIN_THINKING_MAX_TOKENS          # 65,536 (64k) hard floor
    kv_page_tokens: int = 64
    max_parallel_lanes: int = 8                 # C8 on Flare; provider-limited on cloud

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "adapter_name": self.adapter_name,
            "native_kv_bricks": self.native_kv_bricks,
            "supports_kv_offload": self.supports_kv_offload,
            "supports_cuda_gdn_ortho": self.supports_cuda_gdn_ortho,
            "supports_inline_brick_ids": self.supports_inline_brick_ids,
            "supports_prefix_cache_control": self.supports_prefix_cache_control,
            "supports_native_tool_calls": self.supports_native_tool_calls,
            "supports_oracle_escalation": self.supports_oracle_escalation,
            "is_thinking_model": self.is_thinking_model,
            "default_max_tokens": self.default_max_tokens,
            "min_max_tokens": self.min_max_tokens,
            "kv_page_tokens": self.kv_page_tokens,
            "max_parallel_lanes": self.max_parallel_lanes,
        }


# The ways to mix the recurrent states of loaded files that a workspace can choose. One more way is one more line here.
COMPOSE_MODES: dict[str, str] = {
    "decay_blend": "the states of the first piece and the last files, the later ones weighing more",
    "jepa_gdn_ortho_sym_norm": "the states of all files, made independent of each other first",
}
AUTO_COMPOSE_MODE = "auto"  # nothing chosen: every place keeps its own rule

# So many files Flare can make independent of each other on the card (KVB2_GDN_ORTHO_MAX_K in its kvlink.rs; slot 0 stands
# apart and does not count). With more it works on the processor, and the first answer over them waited 2 s with 37 files and
# 12 s with 94. decay_blend has no such limit. The server does not tell the number.
ORTHO_FILES_ON_THE_CARD = 32


def came_without_state(brick: Mapping[str, Any]) -> bool:
    """Whether a brick on the card lacks its recurrent state, or came back from a server that does not say."""
    kind = str(brick.get("state_kind") or "").upper()
    return kind == "STRIPPED" or (kind != "WHOLE" and str(brick.get("last_mount_source") or "") in ("ram_reload", "nvme_reload"))


def select_compose_mode_for_k(
    k_bricks: int,
    requested: Optional[str] = None,
    *,
    k_threshold: Optional[int] = DEFAULT_COMPOSE_MODE_K_THRESHOLD,
    is_gdn: bool = True,
    native_kv_bricks: bool = True,
    setting: Optional[str] = None,
    stripped: bool = False,
    fixed: Optional[str] = None,
) -> str:
    """Canonical unified 3-regime KV compose selection law (single source of truth).

    1. Explicit non-empty `requested` override is always honored verbatim (`"auto"` counts as not given).
    2. Non-KV (`TEXT_API`) backends -> `"none"`; non-GDN pure-attention KV -> `"naive_last"`.
    3. GDN / Hybrid-Recurrent (`Helios` / `Qwen4-35B-A3B`):
       - `K <= 2` (primer-conditioned `[T0]`/`[T0, f1]` or single-brick agent log): `"naive_last"`
       - `K >= 3`: `"decay_blend"`
       - only if somebody has set a threshold: from there on `"jepa_gdn_ortho_sym_norm"`, and with more than
         `ORTHO_FILES_ON_THE_CARD` behind slot 0 `"decay_blend"` again. `None` and 0: never

    Until December 28, 2026 the threshold was 8. That way of joining needs the states of all files on the card. From 6 pieces on
    a new server joins with the states of the first piece and of the last four, and answers were as good: 1,230 and 1,232 of 1,268
    right with up to 16 pieces (-0.2 points, 95 % range -1.2 to +0.9).

    `setting` is what the workspace has chosen (`RuntimeConfigStore.compose_setting`). It counts wherever states are mixed:
    from 3 bricks on, or when a brick was parked without its state (`stripped`). Up to 2 bricks the last one has read the
    others, so its state is the exact one and stays.
    `fixed` is the mode of a place that has always sent the same one; it holds while the workspace has chosen nothing.
    """
    if requested is not None:
        req = str(requested).strip()
        if req and req != AUTO_COMPOSE_MODE:
            return req
    if not native_kv_bricks:
        return "none"
    if not is_gdn:
        return "naive_last"
    eff_k = max(1, int(k_bricks))
    if setting in COMPOSE_MODES and (eff_k > 2 or stripped):
        return str(setting)
    if fixed:
        return fixed
    if k_threshold and max(2, int(k_threshold)) <= eff_k <= ORTHO_FILES_ON_THE_CARD + 1:
        return "jepa_gdn_ortho_sym_norm"
    if eff_k <= 2 and not stripped:
        return "naive_last"
    return "decay_blend"


def _normalize_tier(tier: Optional[str | BackendTier]) -> Optional[BackendTier]:
    if tier is None:
        return None
    if isinstance(tier, BackendTier):
        return tier
    raw = str(tier).strip().lower()
    if not raw or raw == "auto":
        return None
    return BackendTier(raw)


def infer_backend_capability(
    adapter: Any,
    *,
    tier_override: Optional[str | BackendTier] = None,
    oracle_adapter: Optional[Any] = None,
    is_thinking_model: Optional[bool] = None,
) -> BackendCapability:
    """Derive a typed `BackendCapability` from any Layer-0 adapter without ad-hoc string checks."""
    explicit_cap_fn = getattr(adapter, "capability", None)
    base_cap: Optional[BackendCapability] = None
    if callable(explicit_cap_fn):
        try:
            cand = explicit_cap_fn()
            if isinstance(cand, BackendCapability):
                base_cap = cand
        except Exception:
            base_cap = None

    caps: dict[str, Any] = {}
    cap_fn = getattr(adapter, "capabilities", None)
    if callable(cap_fn):
        try:
            res = cap_fn()
            if isinstance(res, Mapping):
                caps = dict(res)
        except Exception:
            caps = {}

    name = str(getattr(adapter, "name", "") or caps.get("adapter") or "unknown")
    name_low = name.lower()
    has_oracle = bool(
        oracle_adapter is not None
        or getattr(adapter, "oracle_adapter", None) is not None
        or (base_cap is not None and base_cap.supports_oracle_escalation)
        or caps.get("supports_oracle_escalation") is True
    )

    if base_cap is not None:
        tier = _normalize_tier(tier_override) or (
            BackendTier.HYBRID if (has_oracle and base_cap.native_kv_bricks) else base_cap.tier
        )
        thinking = (
            bool(is_thinking_model)
            if is_thinking_model is not None
            else base_cap.is_thinking_model
        )
        return BackendCapability(
            tier=tier,
            adapter_name=base_cap.adapter_name,
            native_kv_bricks=base_cap.native_kv_bricks if tier != BackendTier.TEXT_API else False,
            supports_kv_offload=base_cap.supports_kv_offload if tier != BackendTier.TEXT_API else False,
            supports_cuda_gdn_ortho=base_cap.supports_cuda_gdn_ortho if tier != BackendTier.TEXT_API else False,
            supports_inline_brick_ids=base_cap.supports_inline_brick_ids if tier != BackendTier.TEXT_API else False,
            supports_prefix_cache_control=base_cap.supports_prefix_cache_control,
            supports_native_tool_calls=base_cap.supports_native_tool_calls,
            supports_oracle_escalation=has_oracle or tier == BackendTier.HYBRID,
            is_thinking_model=thinking,
            default_max_tokens=base_cap.default_max_tokens,
            min_max_tokens=base_cap.min_max_tokens,
            kv_page_tokens=base_cap.kv_page_tokens,
            max_parallel_lanes=base_cap.max_parallel_lanes,
        )

    native_kv = caps.get("native_kv_bricks")
    if native_kv is None:
        native_kv = any(k in name_low for k in ("helios", "flare", "llama_cpp", "transformers", "pytorch"))
    native_kv = bool(native_kv)

    forced_tier = _normalize_tier(tier_override)
    if forced_tier is not None:
        tier = forced_tier
    elif has_oracle and native_kv:
        tier = BackendTier.HYBRID
    elif native_kv:
        tier = BackendTier.KV_NATIVE
    else:
        tier = BackendTier.TEXT_API

    if tier == BackendTier.TEXT_API:
        native_kv = False

    if is_thinking_model is not None:
        thinking = bool(is_thinking_model)
    elif isinstance(getattr(adapter, "is_thinking_model", None), bool):
        thinking = bool(getattr(adapter, "is_thinking_model"))
    elif isinstance(caps.get("is_thinking_model"), bool):
        thinking = bool(caps["is_thinking_model"])
    else:
        thinking = True

    is_helios_like = any(k in name_low for k in ("helios", "flare"))
    provider = str(getattr(adapter, "provider", "") or caps.get("provider") or "").lower()
    prefix_cache = bool(
        caps.get("supports_prefix_cache_control")
        or provider in ("anthropic", "claude", "openai", "gemini")
        or tier == BackendTier.TEXT_API
    )
    lanes = 8 if (is_helios_like or caps.get("shared_vram_fork")) else 1
    if "transformers" in name_low or "pytorch" in name_low:
        lanes = 1

    return BackendCapability(
        tier=tier,
        adapter_name=name,
        native_kv_bricks=native_kv,
        supports_kv_offload=bool(native_kv and (caps.get("supports_kv_offload") or caps.get("ram_warm_supported"))),
        supports_cuda_gdn_ortho=bool(native_kv and is_helios_like),
        supports_inline_brick_ids=bool(native_kv and is_helios_like),
        supports_prefix_cache_control=prefix_cache,
        supports_native_tool_calls=bool(caps.get("supports_native_tool_calls", True)),
        supports_oracle_escalation=bool(has_oracle or tier == BackendTier.HYBRID),
        is_thinking_model=thinking,
        default_max_tokens=int(caps.get("default_max_tokens") or DEFAULT_THINKING_MAX_TOKENS),
        min_max_tokens=int(caps.get("min_thinking_max_tokens") or MIN_THINKING_MAX_TOKENS),
        kv_page_tokens=int(caps.get("kv_page_tokens") or 64),
        max_parallel_lanes=lanes,
    )

QWEN4_THINKING_SAMPLING: dict[str, Any] = sampling_for("qwen4")


def takes_own_sampling(adapter: Any) -> bool:
    """Whether this adapter can be handed the person's own temperature, top_p and top_k."""
    try:
        return "own_sampling" in inspect.signature(adapter.stream_completion).parameters
    except (TypeError, ValueError):
        return False


def takes_kept_at(adapter: Any) -> bool:
    """Whether this adapter can be told where the server should keep its reading (see `kept_start`)."""
    try:
        return "kept_at" in inspect.signature(adapter.stream_completion).parameters
    except (TypeError, ValueError):
        return False


def note_raised_zero(adapter: Any, resp: Any, payload: Mapping[str, Any]) -> None:
    """Some servers answer a temperature of 0 with a higher one and say so in a header (`x-flare-sampling-clamped`)."""
    if payload.get("temperature") == 0 and getattr(resp, "headers", None) is not None and resp.headers.get("x-flare-sampling-clamped"):
        adapter.raised_zero.add(str(payload.get("model")))

# Exact Qwen4-35B-A3B Flare FP8 KV bytes per 64-token page:
# 10 QSA layers * (64 tok * 2 KV heads * 256 dim * 2 [K+V FP8] + 16 compressed * 128 * 2 BF16) = 696,320 B
KV_BYTES_PER_PAGE: int = 10 * (64 * 2 * 256 * 2 + 16 * 128 * 2)

# NVMe rolling 24h TBW write budget cap (20 GiB = 21,474,836,480 bytes)
DEFAULT_TBW_24H_CAP_BYTES: int = 20 * 1024 * 1024 * 1024

# Valid DPO scale range (Gate-1 bit-exact query adapter)
DPO_SCALE_MIN: float = 0.0
DPO_SCALE_MAX: float = 0.60
DEFAULT_DPO_SCALE: float = 0.35

# Valid 5.25 KiB per-language over-thinking detector profiles (hot-swapped in <50 µs, Stage 30 Helios 2d0e93f7)
VALID_LOOP_DETECTOR_PROFILES: tuple[str, ...] = (
    "auto",
    "pooled_multilang",
    "python",
    "js-ts",
    "javascript",
    "rust",
    "v1",
)
DEFAULT_LOOP_DETECTOR_PROFILE: str = "auto"

# What the server does with thinking that repeats itself: `nudge` ends it, `monitor` only sends figures, `off` neither
VALID_LOOP_BREAKER_MODES: tuple[str, ...] = (
    "off",
    "monitor",
    "nudge",
)
DEFAULT_LOOP_BREAKER_MODE: str = "nudge"

_HELIOS_LOOP_PROFILE_MAP: dict[str, str] = {
    "auto": "pooled_multilang",
    "pooled_multilang": "pooled_multilang",
    "python": "python",
    "js-ts": "javascript",
    "javascript": "javascript",
    "rust": "rust",
    "v1": "v1",
}


_HELIOS_LOOP_MODE_MAP: dict[str, str] = {
    "off": "off",
    "monitor": "off",
    "nudge": "nudge_close_think",
}


def helios_loop_breaker_profile(profile: str) -> str:
    """Translate Studio profile (`auto|pooled_multilang|python|js-ts|javascript|rust|v1`) to Helios `loop_breaker_profile`."""
    val = validate_loop_detector_profile(profile)
    return _HELIOS_LOOP_PROFILE_MAP.get(val, "pooled_multilang")


def helios_loop_breaker_mode(mode: str) -> str:
    """Translate Studio loop mode (`off|monitor|nudge`) to Helios wire `loop_breaker_mode` (`off|soft_nudge|nudge_close_think`)."""
    val = validate_loop_breaker_mode(mode)
    return _HELIOS_LOOP_MODE_MAP.get(val, "off")


def repeated_text(tokens: int) -> str:
    """For the person, when the server has ended thinking that repeated itself."""
    return f"The model repeated itself, so its thinking was ended after {tokens:,} tokens; the answer rests on what it had until then."

DEFAULT_WEIGHTS_DIR = Path(
    os.environ.get("KVLINK_WEIGHTS_DIR")
    or str(Path.home() / ".cache" / "kvlink" / "weights")
)
DEFAULT_NVME_ROOT = Path(
    os.environ.get("KVLINK_NVME_ROOT")
    or str(Path.home() / ".local" / "state" / "kvlink")
)


SHARES_BELOW: int = MIN_THINKING_MAX_TOKENS + 1024  # a model that takes fewer tokens has no 65,536 for its answer alone


def shares_its_window(holds: int) -> bool:
    """Whether question, files and answer share all that this model takes. Else 65,536 tokens of it are for the answer alone."""
    return int(holds) < SHARES_BELOW


def small_model_line(holds: Optional[int], margin: int = SHARES_BELOW - MIN_THINKING_MAX_TOKENS) -> str:
    """What the person is told about a model that has no room for the usual answer of 65,536 tokens. Empty if it has."""
    if not holds or int(holds) - margin >= MIN_THINKING_MAX_TOKENS:
        return ""
    return f"This model holds {int(holds):,} tokens in all. Question, files and answer share them."


def enforce_thinking_max_tokens(requested: Optional[int]) -> int:
    """Default to `262144` (256k) when unspecified; clamp explicit values to >= `65536` (64k hard floor)."""
    if requested is None:
        return DEFAULT_THINKING_MAX_TOKENS
    return max(int(requested), MIN_THINKING_MAX_TOKENS)


def extract_cached_tokens(usage: Optional[Mapping[str, Any]]) -> Optional[int]:
    """Extract provider-reported cached prompt tokens without dropping or coercing None to 0.

    Supports OpenAI/vLLM/SGLang (`prompt_tokens_details.cached_tokens`),
    top-level `cached_tokens`, Anthropic (`cache_read_input_tokens`),
    and DeepSeek (`prompt_cache_hit_tokens`), as well as nested `usage` dicts.
    """
    if not isinstance(usage, Mapping):
        return None
    nested = usage.get("usage")
    if isinstance(nested, Mapping):
        nested_val = extract_cached_tokens(nested)
        if nested_val is not None:
            return nested_val
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping):
        v = details.get("cached_tokens")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return max(0, int(v))
    for k in ("cached_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens"):
        v = usage.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return max(0, int(v))
    return None


def validate_dpo_scale(scale: float) -> float:
    """Validate `dpo_scale` strictly within `[0.0, 0.60]`."""
    val = float(scale)
    if not math.isfinite(val) or val < DPO_SCALE_MIN or val > DPO_SCALE_MAX:
        raise ValueError(f"dpo_scale must be between {DPO_SCALE_MIN:.2f} and {DPO_SCALE_MAX:.2f} (got {scale!r})")
    return round(val, 4)


def validate_loop_detector_profile(profile: str) -> str:
    """Validate 5.25 KiB per-language over-thinking detector profile (`auto|python|js-ts|rust`)."""
    val = str(profile or "").strip().lower()
    if val not in VALID_LOOP_DETECTOR_PROFILES:
        raise ValueError(
            f"loop_detector_profile must be one of {list(VALID_LOOP_DETECTOR_PROFILES)} (got {profile!r})"
        )
    return val


def validate_loop_breaker_mode(mode: str) -> str:
    """Validate Helios loop-breaker operating mode (`off|monitor|nudge`)."""
    val = str(mode or "").strip().lower()
    if val not in VALID_LOOP_BREAKER_MODES:
        raise ValueError(
            f"loop_breaker_mode must be one of {list(VALID_LOOP_BREAKER_MODES)} (got {mode!r})"
        )
    return val


SWAPPED = ("ok", "hotswapped", "hotswapped_and_excised", "rewound_and_patched")  # Flare's words for "done"

# Valid Helios SIGKV live mid-decode hot-swap <think> excision modes (`helios/src/kvlink.rs`)
VALID_SIGKV_EXCISE_MODES: tuple[str, ...] = (
    "none",
    "rewind_to_prompt",
    "splice_pages",
)


def validate_sigkv_excise_mode(mode: str) -> str:
    """Validate Helios `SIGKV` `excise_think_mode` (`none | rewind_to_prompt | splice_pages`)."""
    val = str(mode or "").strip()
    if val not in VALID_SIGKV_EXCISE_MODES:
        raise ValueError(
            f"excise_think_mode must be one of {list(VALID_SIGKV_EXCISE_MODES)} (got {mode!r})"
        )
    return val


def _normalize_sigkv_active_slot(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Helios `GET /v1/kv/active` slot entry preserving exact contract fields."""
    out = dict(raw)
    out["agent_id"] = str(raw.get("agent_id") or "")
    out["slot"] = int(raw.get("slot") or 0)
    out["phase"] = str(raw.get("phase") or "unknown")
    out["prompt_tokens"] = int(raw.get("prompt_tokens") or 0)
    out["consumed_tokens"] = int(raw.get("consumed_tokens") or 0)
    out["generated_tokens"] = int(raw.get("generated_tokens") or 0)
    # Fail-closed to Sterile Cockpit (`thinking_open=False`) unless Helios explicitly reports True
    out["thinking_open"] = bool(raw.get("thinking_open", False))
    out["checkpoint_id"] = str(raw["checkpoint_id"]) if raw.get("checkpoint_id") is not None else None
    out["shared_pages_count"] = int(raw.get("shared_pages_count") or 0)
    out["private_pages_count"] = int(raw.get("private_pages_count") or 0)
    out["hotswap_count"] = int(raw.get("hotswap_count") or 0)
    return out


def _normalize_sigkv_hotswap_result(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Helios `POST /v1/kv/hotswap` per-agent result preserving exact contract fields."""
    out = dict(raw)
    out["agent_id"] = str(raw.get("agent_id") or "")
    out["status"] = str(raw.get("status") or "error")
    out["paused_at_consumed_tokens"] = int(raw.get("paused_at_consumed_tokens") or 0)
    out["paused_at_generated_tokens"] = int(raw.get("paused_at_generated_tokens") or 0)
    out["new_checkpoint_id"] = str(raw["new_checkpoint_id"]) if raw.get("new_checkpoint_id") is not None else None
    out["new_consumed_tokens"] = int(raw.get("new_consumed_tokens") or 0)
    out["injected_tokens"] = int(raw.get("injected_tokens") or 0)
    out["excised_pages"] = int(raw.get("excised_pages") or 0)
    out["shared_pages_reused"] = int(raw.get("shared_pages_reused") or 0)
    out["allocated_pages"] = int(raw.get("allocated_pages") or 0)
    out["hotswap_ms"] = round(float(raw.get("hotswap_ms") or 0.0), 3)
    out["error"] = str(raw["error"]) if raw.get("error") is not None else None
    return out
def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


_SPECIAL_TOKEN_RE = re.compile(r"<\|([^\s|<>]{1,128})\|>")
_PROMOTER_HEADER_RE = re.compile(
    r"^(?:<\s*\|im_start\|>user\r?\n)?\[Shard\s+\d+/\d+\s*\|[^\n]*\]\r?\n"
)


def _sanitize_brick_body_text_with_count(text: str) -> tuple[str, int]:
    """Neutralize literal `<|...|>` special tokens in brick `body_text` and return `(cleaned, count)`."""
    if not text or "<|" not in text:
        return text, 0
    return _SPECIAL_TOKEN_RE.subn(r"< |\1|>", text)


def _sanitize_brick_body_text(text: str) -> str:
    """Neutralize literal `<|...|>` special-token delimiters in brick `body_text` only.

    Prevents raw repository source code discussing LLM/multimodal special tokens
    (e.g. `<|vision_start|>`, `<|image_pad|>`, `<|im_end|>`, `<|endoftext|>`) from
    triggering live special-token handling in Helios `/v1/kv/extract` while keeping
    ordinary code readable and leaving `system_prompt` chat templates untouched.
    """
    cleaned, _ = _sanitize_brick_body_text_with_count(text)
    return cleaned


def build_promoter_header(
    shard_index: int,
    total_shards: int,
    file_paths: Sequence[str] | str = (),
    call_number: Optional[str] = None,
) -> str:
    """Format the 64-token-budget DNA Promoter Header (`<|im_start|>user\\n[Shard i/N | ...]\\n`)."""
    idx = int(shard_index)
    tot = int(total_shards)
    if idx < 1 or tot < idx:
        raise ValueError(
            f"Invalid shard bounds: shard_index={idx}, total_shards={tot} (require 1 <= shard_index <= total_shards)"
        )
    raw_paths: Sequence[str] = (file_paths,) if isinstance(file_paths, str) else file_paths
    cleaned_paths: list[str] = []
    for fp in raw_paths:
        norm = str(fp or "").strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if norm:
            cleaned_paths.append(norm)

    segments: list[str] = [f"Shard {idx}/{tot}"]
    if call_number is not None and str(call_number).strip():
        segments.append(f"Call: {str(call_number).strip()}")

    if not cleaned_paths:
        files_part = "none"
    else:
        shown: list[str] = []
        char_budget = 140
        used_chars = 0
        for p in cleaned_paths[:4]:
            add_len = len(p) + (2 if shown else 0)
            if shown and used_chars + add_len > char_budget:
                break
            shown.append(p)
            used_chars += add_len
        remaining = len(cleaned_paths) - len(shown)
        files_part = ", ".join(shown)
        if remaining > 0:
            files_part = f"{files_part} (+{remaining} more)"
    segments.append(f"Files: {files_part}")
    return f"<|im_start|>user\n[{' | '.join(segments)}]\n"


def has_promoter_header(text: str) -> bool:
    """Return True if `text` opens with a structured DNA Promoter Header (`[Shard i/N | ...]`)."""
    if not text:
        return False
    return bool(_PROMOTER_HEADER_RE.match(text))


@dataclass
class BrickHealthLintEntry:
    """Sensor #5 per-brick structural health telemetry record."""

    brick_id: str
    helios_brick_id: str
    neutralized_special_token_count: int
    has_promoter_header: bool
    token_count: int
    page_aligned_64: bool
    page_count: int
    post_evict_leaked_pages: int = 0
    evicted: bool = False
    recorded_at: float = field(default_factory=time.time)
    evicted_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "brick_id": self.brick_id,
            "helios_brick_id": self.helios_brick_id,
            "neutralized_special_token_count": self.neutralized_special_token_count,
            "has_promoter_header": self.has_promoter_header,
            "token_count": self.token_count,
            "page_aligned_64": self.page_aligned_64,
            "page_count": self.page_count,
            "post_evict_leaked_pages": self.post_evict_leaked_pages,
            "evicted": self.evicted,
            "recorded_at": self.recorded_at,
            "evicted_at": self.evicted_at,
        }


class BrickHealthLinter:
    """Sensor #5 lightweight thread-safe structural health linter for extracted/evicted bricks."""

    def __init__(self, *, max_entries: int = 1024) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(16, int(max_entries))
        self._by_handle: dict[str, BrickHealthLintEntry] = {}
        self._log: deque[BrickHealthLintEntry] = deque(maxlen=self._max_entries)
        self.total_extracted: int = 0
        self.total_neutralized_special_tokens: int = 0
        self.bricks_with_promoter_header: int = 0
        self.bricks_missing_promoter_header: int = 0
        self.bricks_page_aligned_64: int = 0
        self.bricks_unaligned_64: int = 0
        self.total_evicted: int = 0
        self.total_post_evict_leaked_pages: int = 0
        self.leaked_eviction_events: int = 0

    def record_extract(
        self,
        *,
        brick_id: str,
        helios_brick_id: str,
        neutralized_special_token_count: int,
        has_promoter_header: bool,
        token_count: int,
        page_count: int,
    ) -> BrickHealthLintEntry:
        toks = max(0, int(token_count))
        pages = max(0, int(page_count))
        aligned = bool(toks > 0 and (toks % 64) == 0)
        neut = max(0, int(neutralized_special_token_count))
        entry = BrickHealthLintEntry(
            brick_id=str(brick_id),
            helios_brick_id=str(helios_brick_id),
            neutralized_special_token_count=neut,
            has_promoter_header=bool(has_promoter_header),
            token_count=toks,
            page_aligned_64=aligned,
            page_count=pages,
            post_evict_leaked_pages=0,
        )
        with self._lock:
            self._by_handle[entry.helios_brick_id] = entry
            self._log.append(entry)
            if len(self._by_handle) > self._max_entries * 2:
                # Prune oldest evicted entries outside active ring
                live_handles = {e.helios_brick_id for e in self._log}
                self._by_handle = {k: v for k, v in self._by_handle.items() if k in live_handles}
            self.total_extracted += 1
            self.total_neutralized_special_tokens += neut
            if entry.has_promoter_header:
                self.bricks_with_promoter_header += 1
            else:
                self.bricks_missing_promoter_header += 1
            if aligned:
                self.bricks_page_aligned_64 += 1
            else:
                self.bricks_unaligned_64 += 1
        return entry

    def record_evict(
        self,
        *,
        helios_brick_ids: Sequence[str],
        leaked_pages: int = 0,
    ) -> dict[str, Any]:
        leaked = max(0, int(leaked_pages))
        now = time.time()
        handles = [str(h) for h in helios_brick_ids if str(h or "").strip()]
        with self._lock:
            self.total_evicted += len(handles)
            self.total_post_evict_leaked_pages += leaked
            if leaked > 0:
                self.leaked_eviction_events += 1
            for idx, hid in enumerate(handles):
                entry = self._by_handle.get(hid)
                if entry is not None:
                    entry.evicted = True
                    entry.evicted_at = now
                    if leaked > 0:
                        # Attribute total batch leak on single handle or split across batch
                        per = leaked if len(handles) == 1 else (leaked // len(handles) + (1 if idx < leaked % len(handles) else 0))
                        entry.post_evict_leaked_pages += per
        return {
            "evicted_handles": handles,
            "post_evict_leaked_pages": leaked,
        }

    def get_entry(self, helios_brick_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._by_handle.get(str(helios_brick_id))
            return entry.to_dict() if entry is not None else None

    def recent_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            items = list(self._log)[-lim:]
            return [e.to_dict() for e in items]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_extracted": self.total_extracted,
                "total_neutralized_special_tokens": self.total_neutralized_special_tokens,
                "bricks_with_promoter_header": self.bricks_with_promoter_header,
                "bricks_missing_promoter_header": self.bricks_missing_promoter_header,
                "bricks_page_aligned_64": self.bricks_page_aligned_64,
                "bricks_unaligned_64": self.bricks_unaligned_64,
                "total_evicted": self.total_evicted,
                "total_post_evict_leaked_pages": self.total_post_evict_leaked_pages,
                "leaked_eviction_events": self.leaked_eviction_events,
                "entries_tracked": len(self._log),
            }


def make_delimited_brick_prefix(brick_id: str, ns: str = "sl") -> str:
    """Build exact delimited eviction prefix `sl_{brick_id}_` so `ch1` never collides with `ch14`."""
    clean = str(brick_id).strip()
    if clean.startswith(f"{ns}_") and clean.endswith("_"):
        return clean
    if clean.startswith(f"{ns}_"):
        return f"{clean}_"
    return f"{ns}_{clean}_"


def compute_h_top20(lp_item: dict[str, Any]) -> float:
    tops = lp_item.get("top_logprobs") or []
    h = 0.0
    for entry in tops[:20]:
        lp = float(entry.get("logprob", -1e9))
        if not math.isfinite(lp):
            continue
        lp_c = min(lp, 0.0)
        p = math.exp(lp_c)
        if p > 0.0:
            h -= p * lp_c
    return h if (math.isfinite(h) and h > 0.0) else 0.0


def _coerce_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, bool):
        return 1 if val else 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return default


def _coerce_optional_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return round(fv, 4) if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _has_loop_telemetry_keys(obj: Mapping[str, Any]) -> bool:
    for k in obj.keys():
        if k in (
            "p_loop",
            "p_loop_last",
            "nudge_close_think",
            "wait_governor_applied",
            "wait_governor_spared_high_conf",
            "phase1_nov8_hits",
            "phase1_nov8_window",
            "h_top20",
            "loop_hits",
        ):
            return True
        if k.startswith(("phase1_nov8_", "phase1_h20_", "wait_governor_")):
            return True
    return False


def extract_loop_telemetry_event(ev: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract normalized `kvlink_loop` (`5.25 KiB` over-thinking sensor + R1-0 WFG) telemetry without dropping fields."""
    if not isinstance(ev, dict):
        return None
    choices = ev.get("choices") or []
    first_ch = choices[0] if (choices and isinstance(choices[0], dict)) else {}
    delta_obj = first_ch.get("delta") if isinstance(first_ch.get("delta"), dict) else {}
    usage_obj = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}

    loop_obj = ev.get("kvlink_loop")
    if not isinstance(loop_obj, dict):
        loop_obj = first_ch.get("kvlink_loop") or delta_obj.get("kvlink_loop")

    # Collect any sibling governor / phase1 fields on ev, choices[0], delta, or usage
    merged: dict[str, Any] = {}
    for src in (usage_obj, first_ch, delta_obj, ev):
        if not isinstance(src, dict):
            continue
        for k, v in src.items():
            if (
                k in (
                    "p_loop",
                    "p_loop_last",
                    "peak_p_loop",
                    "p_loop_max",
                    "consec_hits",
                    "consec_max",
                    "triggered",
                    "fired",
                    "nudge_close_think",
                    "reasoning_tokens",
                    "think_tokens",
                    "mode",
                    "micro_loop_mode",
                    "loop_breaker_mode",
                    "profile",
                    "h_top20",
                    "h20",
                    "loop_hits",
                    "nov8_hits",
                    "nov8_window",
                    "wait_governor_applied",
                    "wait_governor_spared_high_conf",
                    "phase1_nov8_hits",
                    "phase1_nov8_window",
                )
                or k.startswith(("phase1_nov8_", "phase1_h20_", "wait_governor_"))
            ):
                if v is not None:
                    merged[k] = v

    if isinstance(loop_obj, dict):
        merged.update({k: v for k, v in loop_obj.items() if v is not None})
    elif not _has_loop_telemetry_keys(merged):
        return None

    p_loop = merged.get("p_loop")
    if p_loop is None:
        p_loop = merged.get("p_loop_last")
    peak_p_loop = merged.get("peak_p_loop")
    if peak_p_loop is None:
        peak_p_loop = merged.get("p_loop_max")
    consec = merged.get("consec_hits")
    if consec is None:
        consec = merged.get("consec_max", 0)
    triggered = bool(
        merged.get("triggered", False)
        or merged.get("fired", False)
        or merged.get("nudge_close_think", False)
    )
    nudge = bool(merged.get("nudge_close_think", triggered))
    reasoning_toks = merged.get("reasoning_tokens")
    if reasoning_toks is None:
        reasoning_toks = merged.get("think_tokens", 0)
    mode_val = merged.get("mode") or merged.get("micro_loop_mode") or merged.get("loop_breaker_mode") or "monitor"

    p_loop_f = _coerce_optional_float(p_loop)
    peak_p_f = _coerce_optional_float(peak_p_loop)
    if peak_p_f is None:
        peak_p_f = p_loop_f

    consec_i = _coerce_nonneg_int(consec, 0)
    raw_nov8_hits = merged.get("phase1_nov8_hits")
    if raw_nov8_hits is None:
        raw_nov8_hits = merged.get("nov8_hits")
    if raw_nov8_hits is None:
        raw_nov8_hits = merged.get("loop_hits")
    nov8_hits_i = _coerce_nonneg_int(raw_nov8_hits, consec_i)

    raw_nov8_win = merged.get("phase1_nov8_window")
    if raw_nov8_win is None:
        raw_nov8_win = merged.get("nov8_window")
    nov8_win_i = _coerce_nonneg_int(raw_nov8_win, 12) or 12

    raw_loop_hits = merged.get("loop_hits")
    loop_hits_i = _coerce_nonneg_int(raw_loop_hits, nov8_hits_i)

    wfg_applied_i = _coerce_nonneg_int(merged.get("wait_governor_applied"), 0)
    wfg_spared_i = _coerce_nonneg_int(merged.get("wait_governor_spared_high_conf"), 0)

    h_top20_val = None
    for hk in ("h_top20", "phase1_h20_last", "phase1_h20", "phase1_h20_mean", "h20"):
        if hk in merged and merged[hk] is not None:
            h_top20_val = _coerce_optional_float(merged[hk])
            if h_top20_val is not None:
                break

    out: dict[str, Any] = {
        "type": "loop_telemetry",
        "p_loop": p_loop_f,
        "peak_p_loop": peak_p_f,
        "consec_hits": consec_i,
        "loop_hits": loop_hits_i,
        "phase1_nov8_hits": nov8_hits_i,
        "phase1_nov8_window": nov8_win_i,
        "wait_governor_applied": wfg_applied_i,
        "wait_governor_spared_high_conf": wfg_spared_i,
        "h_top20": h_top20_val,
        "triggered": triggered,
        "nudge_close_think": nudge,
        "source": str(merged.get("source") or "kvlink_loop"),
        "mode": str(mode_val),
        "reasoning_tokens": _coerce_nonneg_int(reasoning_toks, 0),
    }
    if merged.get("profile"):
        out["profile"] = str(merged["profile"])

    # Preserve all extra Helios phase1_nov8_*, phase1_h20_*, and wait_governor_* fields verbatim
    for k, v in merged.items():
        if k not in out and k.startswith(("phase1_nov8_", "phase1_h20_", "wait_governor_")):
            out[k] = v

    return out


def _measure_weight_bytes(weights_dir: Path) -> tuple[Optional[int], Optional[int], str]:
    """Measure safetensors file sizes on disk. Returns `(gpu_w_bytes, ram_engram_bytes, provenance)`."""
    if not weights_dir.exists():
        return None, None, "unavailable"
    gpu_w = 0
    ram_engram = 0
    found = 0
    for p in weights_dir.glob("*.safetensors"):
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        found += 1
        if p.name.startswith("engram-"):
            ram_engram += sz
        else:
            gpu_w += sz
    if found == 0:
        return None, None, "unavailable"
    return gpu_w, ram_engram, "derived"


def _resolve_target_gpu_index() -> str:
    """Resolve target GPU index from `KVDECK_GPU_INDEX` or `CUDA_VISIBLE_DEVICES` (defaults to `0`)."""
    raw = str(os.environ.get("KVDECK_GPU_INDEX") or "").strip()
    if not raw:
        cvd = str(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
        if cvd and cvd.lower() not in ("none", "void", "-1"):
            raw = cvd.split(",", 1)[0].strip()
    return raw if raw.isdigit() else "0"


def _nvidia_smi_gpu0() -> dict[str, Any]:
    """Query active GPU stats via `nvidia-smi` (respects `KVDECK_GPU_INDEX`/`CUDA_VISIBLE_DEVICES`). Never fabricates fake numbers on error."""
    gpu_idx = _resolve_target_gpu_index()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                gpu_idx,
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_index": int(gpu_idx),
            "name": parts[0],
            "used_mib": int(parts[1]),
            "total_mib": int(parts[2]),
            "util_pct": int(parts[3]),
            "provenance": "measured",
        }
    except Exception as e:
        return {
            "gpu_index": int(gpu_idx),
            "name": None,
            "used_mib": None,
            "total_mib": None,
            "util_pct": None,
            "provenance": "unavailable",
            "error": str(e),
        }


class GpuReading:
    """The last answer of `nvidia-smi`, for display. The call takes about 0.1 s, and every question used to wait for it.

    Up to `FRESH` seconds old it is used as it is; up to `USABLE` it is used and a new one is fetched in the background;
    older ones are not used. `age_s` says how old it is. Decisions about memory use the model server's own numbers.
    """

    FRESH, USABLE = 2.0, 30.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: Optional[tuple[float, dict[str, Any]]] = None
        self._fetching = False

    def _fetch(self) -> dict[str, Any]:
        try:
            new = _nvidia_smi_gpu0()
            with self._lock:
                self._seen = (time.monotonic(), new)
            return new
        finally:
            self._fetching = False

    def get(self) -> dict[str, Any]:
        with self._lock:
            seen, age = self._seen, time.monotonic() - self._seen[0] if self._seen else 0.0
            usable = seen is not None and age <= self.USABLE and seen[1].get("provenance") == "measured"
            start = usable and age > self.FRESH and not self._fetching
            if start:
                self._fetching = True
        if not usable or seen is None:
            return {**self._fetch(), "age_s": 0.0}
        if start:
            threading.Thread(target=self._fetch, name="gpu-reading", daemon=True).start()
        return {**seen[1], "age_s": round(age, 1)}


def _read_host_meminfo(meminfo_path: Optional[Path] = None) -> dict[str, Any]:
    """Read real Linux `/proc/meminfo` with this computer's RAM safety floor."""
    meminfo_path = Path(meminfo_path or host_memory.MEMINFO_PATH)
    floor_mib = host_memory.ram_floor_gib(str(meminfo_path)) * 1024.0
    try:
        raw = meminfo_path.read_text(encoding="utf-8", errors="replace")
        vals_kb: dict[str, int] = {}
        for ln in raw.splitlines():
            if ":" not in ln:
                continue
            k, rest = ln.split(":", 1)
            toks = rest.strip().split()
            if toks and toks[0].isdigit():
                vals_kb[k.strip()] = int(toks[0])
        if "MemTotal" not in vals_kb or "MemAvailable" not in vals_kb:
            raise ValueError("Missing MemTotal/MemAvailable")
        total_mib = vals_kb["MemTotal"] / 1024.0
        avail_mib = vals_kb["MemAvailable"] / 1024.0
        free_mib = vals_kb.get("MemFree", 0) / 1024.0
        used_mib = max(0.0, total_mib - avail_mib)
        avail_offload_mib = max(0.0, avail_mib - floor_mib)
        return {
            "total_mib": round(total_mib, 1),
            "available_mib": round(avail_mib, 1),
            "free_mib": round(free_mib, 1),
            "used_mib": round(used_mib, 1),
            "safety_floor_mib": round(floor_mib, 1),
            "available_for_offload_mib": round(avail_offload_mib, 1),
            "provenance": "measured",
        }
    except Exception as e:
        return {
            "total_mib": None,
            "available_mib": None,
            "free_mib": None,
            "used_mib": None,
            "safety_floor_mib": round(floor_mib, 1),
            "available_for_offload_mib": None,
            "provenance": "unavailable",
            "error": str(e),
        }


def _parse_cgroup_memory_file(path: Path) -> Optional[int]:
    try:
        txt = path.read_text(encoding="utf-8").strip()
        if txt == "max" or not txt:
            return None
        return int(txt)
    except Exception:
        return None


def _inspect_helios_cgroup(port: int = 8010, proc_root: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")) -> dict[str, Any]:
    """Detect running Helios/Flare process and read its Linux cgroup v2 `memory.current`/`memory.max`/`memory.swap.max`."""
    my_pid = os.getpid()
    port_str = str(port)
    try:
        entries = os.listdir(proc_root)
    except Exception as e:
        return {
            "pid": None,
            "cgroup_path": None,
            "used_mib": None,
            "cap_mib": None,
            "swap_cap_bytes": None,
            "provenance": "unavailable",
            "error": str(e),
        }

    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == my_pid:
            continue
        try:
            with open(f"{proc_root}/{name}/cmdline", "rb", buffering=0) as f:
                cmd = f.read().decode("utf-8", errors="replace").replace("\x00", " ").strip()
        except Exception:
            continue
        if not cmd:
            continue
        low = cmd.lower()
        is_helios = ("helios" in low or "hyperflare" in low or "flare" in low) and (
            port_str in low or "serve" in low or "worker" in low or "kvlink" in low
        )
        # Avoid matching python studio scripts or grep/bash wrappers
        if not is_helios or "kvlink.studio" in low or "python" in low.split()[0]:
            continue
        try:
            cg_raw = (proc_root / name / "cgroup").read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        rel_cg = None
        for ln in cg_raw.splitlines():
            parts = ln.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                rel_cg = parts[2].strip()
                break
        if not rel_cg:
            continue

        cg_dir = cgroup_root / rel_cg.lstrip("/")
        cur_bytes = _parse_cgroup_memory_file(cg_dir / "memory.current")
        cap_bytes = _parse_cgroup_memory_file(cg_dir / "memory.max")
        swap_bytes = _parse_cgroup_memory_file(cg_dir / "memory.swap.max")

        # Walk ancestor cgroups if immediate leaf has `memory.max == max`
        walk_dir = cg_dir.parent
        while cap_bytes is None and walk_dir != cgroup_root.parent and walk_dir.is_relative_to(cgroup_root):
            cap_bytes = _parse_cgroup_memory_file(walk_dir / "memory.max")
            if swap_bytes is None:
                swap_bytes = _parse_cgroup_memory_file(walk_dir / "memory.swap.max")
            if walk_dir == cgroup_root:
                break
            walk_dir = walk_dir.parent

        if cur_bytes is not None:
            return {
                "pid": pid,
                "cgroup_path": rel_cg,
                "used_mib": round(cur_bytes / (1024.0 * 1024.0), 1),
                "cap_mib": round(cap_bytes / (1024.0 * 1024.0), 1) if cap_bytes is not None else None,
                "swap_cap_bytes": swap_bytes,
                "provenance": "measured",
            }

    return {
        "pid": None,
        "cgroup_path": None,
        "used_mib": None,
        "cap_mib": None,
        "swap_cap_bytes": None,
        "provenance": "unavailable",
    }


_THIS_THREAD = threading.local()


@contextlib.contextmanager
def without_process_search() -> Iterator[None]:
    """For the way of a question, where no one reads it: `vram_map` does not look for the server's process among all
    programs of the computer. It says "unavailable" instead. The panel asks outside this block and gets it looked up."""
    before, _THIS_THREAD.no_search = getattr(_THIS_THREAD, "no_search", False), True
    try:
        yield
    finally:
        _THIS_THREAD.no_search = before


# A server that keeps stored files on the SSD too removes its own copy only when it is asked to. Without this the text of a file that was
# forgotten or hidden stays there. Files that the person registered (`register_kvb3`) are not the server's own, and it leaves them.
ALSO_ON_DISK = {"delete_files": True}


def _read_nvme_disk_usage(nvme_root: Path = DEFAULT_NVME_ROOT, fallback_root: Optional[Path] = None) -> dict[str, Any]:
    """Read configured NVMe storage root (or fallback path in tests) disk capacity & free space."""
    target = nvme_root
    prov = "measured"
    if not target.exists():
        if fallback_root is not None and fallback_root.exists():
            target = fallback_root
            prov = "fallback"
        else:
            return {
                "path": str(nvme_root),
                "total_gib": None,
                "used_gib": None,
                "free_gib": None,
                "used_pct": None,
                "provenance": "unavailable",
            }
    try:
        du = shutil.disk_usage(str(target))
        total_gib = du.total / (1024.0 ** 3)
        used_gib = du.used / (1024.0 ** 3)
        free_gib = du.free / (1024.0 ** 3)
        used_pct = (du.used / du.total * 100.0) if du.total > 0 else 0.0
        return {
            "path": str(target),
            "total_gib": round(total_gib, 1),
            "used_gib": round(used_gib, 1),
            "free_gib": round(free_gib, 1),
            "used_pct": round(used_pct, 1),
            "provenance": prov,
        }
    except Exception as e:
        return {
            "path": str(target),
            "total_gib": None,
            "used_gib": None,
            "free_gib": None,
            "used_pct": None,
            "provenance": "unavailable",
            "error": str(e),
        }


class _RollingTBWTracker:
    """Thread-safe 24-hour rolling NVMe write budget tracker (20 GiB/day default cap)."""

    def __init__(self, cap_bytes: int = DEFAULT_TBW_24H_CAP_BYTES) -> None:
        self.cap_bytes = int(cap_bytes)
        self._lock = threading.Lock()
        self._events: list[tuple[float, int]] = []

    def record_write(self, n_bytes: int, now: Optional[float] = None) -> None:
        if n_bytes <= 0:
            return
        ts = now if now is not None else time.time()
        with self._lock:
            self._prune_locked(ts)
            self._events.append((ts, int(n_bytes)))

    def _prune_locked(self, now: float) -> None:
        cutoff = now - 86400.0
        self._events = [(t, b) for (t, b) in self._events if t >= cutoff]

    def total_24h_bytes(self, now: Optional[float] = None) -> int:
        ts = now if now is not None else time.time()
        with self._lock:
            self._prune_locked(ts)
            return sum(b for _, b in self._events)


@runtime_checkable
class KVBackendAdapter(Protocol):
    """Uniform Layer 0 contract across Helios, llama.cpp daemon, and OpenAI fallback."""

    name: str

    def capabilities(self) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    def vram_map(self) -> dict[str, Any]: ...
    def list_engine_bricks(self) -> dict[str, Any]: ...
    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]: ...
    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]: ...
    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]: ...
    def set_dpo_scale(self, scale: float) -> dict[str, Any]: ...
    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]: ...
    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]: ...
    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]: ...
    def evict_brick(self, brick_id: str) -> dict[str, Any]: ...
    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]: ...


def _reconcile_gpu_and_arena(
    nv: dict[str, Any],
    weights_mib: Optional[float],
    weights_prov: str,
    total_pages: Optional[int],
    free_pages: Optional[int],
    cached_pages: Optional[int],
    snapshot_backing_pages: Optional[int],
    kvlink_brick_pages: Optional[int],
    active_bus_pages: int,
    active_bus_tokens: int,
    kv_page_tokens: int,
    arena_prov: str,
) -> dict[str, Any]:
    """Reconcile GPU VRAM and KV Arena segments cleanly with zero double-counting and honest provenance."""
    page_mib = KV_BYTES_PER_PAGE / (1024.0 * 1024.0)

    kv_arena_mib: Optional[float] = round(total_pages * page_mib, 1) if total_pages is not None else None
    cached_kv_mib: Optional[float] = round(cached_pages * page_mib, 1) if cached_pages is not None else None
    snapshot_backing_mib: Optional[float] = round(snapshot_backing_pages * page_mib, 1) if snapshot_backing_pages is not None else None
    free_kv_mib: Optional[float] = round(free_pages * page_mib, 1) if free_pages is not None else None
    active_mounted_bus_mib: float = round(max(0, active_bus_pages) * page_mib, 1)

    active_inflight_pages: Optional[int] = None
    active_inflight_mib: Optional[float] = None
    arena_overlap_pages: int = 0
    if total_pages is not None and free_pages is not None:
        used_pages = max(0, total_pages - free_pages)
        c_p = cached_pages or 0
        s_p = snapshot_backing_pages or 0
        # Never double-count snapshot_backing_pages as active_inflight_pages!
        rem = used_pages - c_p - s_p
        if rem < 0:
            arena_overlap_pages = -rem
            active_inflight_pages = 0
        else:
            active_inflight_pages = rem
        active_inflight_mib = round(active_inflight_pages * page_mib, 1)

    gpu_used_mib = nv.get("used_mib")
    gpu_total_mib = nv.get("total_mib")

    runtime_unaccounted_mib: Optional[float] = None
    if gpu_used_mib is not None and weights_mib is not None and kv_arena_mib is not None:
        runtime_unaccounted_mib = round(max(0.0, float(gpu_used_mib) - weights_mib - kv_arena_mib), 1)
    elif gpu_used_mib is not None and kv_arena_mib is not None:
        runtime_unaccounted_mib = round(max(0.0, float(gpu_used_mib) - kv_arena_mib), 1)

    # Build visually non-overlapping GPU bar segments that sum cleanly to GPU total/used MiB
    denom_mib = float(gpu_total_mib) if (gpu_total_mib and gpu_total_mib > 0) else None
    if denom_mib is None and weights_mib is not None and kv_arena_mib is not None:
        denom_mib = weights_mib + kv_arena_mib + (runtime_unaccounted_mib or 0.0)

    def _pct(val_mib: Optional[float]) -> Optional[float]:
        if val_mib is None or not denom_mib or denom_mib <= 0:
            return None
        return round(min(100.0, max(0.0, (val_mib / denom_mib) * 100.0)), 2)

    # Cap visual arena slices cleanly if engine reports any shared overlap pages
    vis_cached_mib = cached_kv_mib
    vis_snap_mib = snapshot_backing_mib
    vis_inflight_mib = active_inflight_mib
    vis_free_mib = free_kv_mib
    if kv_arena_mib is not None and arena_overlap_pages > 0 and vis_cached_mib is not None and vis_snap_mib is not None:
        non_free_budget = max(0.0, kv_arena_mib - (vis_free_mib or 0.0))
        raw_sum = vis_cached_mib + vis_snap_mib
        if raw_sum > non_free_budget and raw_sum > 0:
            scale = non_free_budget / raw_sum
            vis_cached_mib = round(vis_cached_mib * scale, 1)
            vis_snap_mib = round(non_free_budget - vis_cached_mib, 1)

    gpu_segments = [
        {
            "id": "weights",
            "label": "Weights (Resident)",
            "mib": round(weights_mib, 1) if weights_mib is not None else None,
            "gib": round(weights_mib / 1024.0, 2) if weights_mib is not None else None,
            "pct": _pct(weights_mib),
            "pages": None,
            "tokens": None,
            "provenance": weights_prov,
            "note": "Sum of non-engram .safetensors on disk",
        },
        {
            "id": "snapshot_backing",
            "label": "Snapshot & KVDeck Bricks",
            "mib": vis_snap_mib,
            "gib": round(vis_snap_mib / 1024.0, 2) if vis_snap_mib is not None else None,
            "pct": _pct(vis_snap_mib),
            "pages": snapshot_backing_pages,
            "tokens": (snapshot_backing_pages * kv_page_tokens) if snapshot_backing_pages is not None else None,
            "provenance": arena_prov if snapshot_backing_pages is not None else "unavailable",
            "note": (
                f"Active Studio bus subset: {active_mounted_bus_mib / 1024.0:.2f} GiB "
                f"({active_bus_pages}p / {active_bus_tokens}t)"
                + (f"; kvlink_brick_pages={kvlink_brick_pages}" if kvlink_brick_pages is not None else "")
            ),
        },
        {
            "id": "cached_kv",
            "label": "Warm Cached KV (Prefix)",
            "mib": vis_cached_mib,
            "gib": round(vis_cached_mib / 1024.0, 2) if vis_cached_mib is not None else None,
            "pct": _pct(vis_cached_mib),
            "pages": cached_pages,
            "tokens": (cached_pages * kv_page_tokens) if cached_pages is not None else None,
            "provenance": arena_prov if cached_pages is not None else "unavailable",
            "note": "Evictable prefix cache pages in arena",
        },
        {
            "id": "active_inflight",
            "label": "Active In-Flight KV",
            "mib": vis_inflight_mib,
            "gib": round(vis_inflight_mib / 1024.0, 2) if vis_inflight_mib is not None else None,
            "pct": _pct(vis_inflight_mib),
            "pages": active_inflight_pages,
            "tokens": (active_inflight_pages * kv_page_tokens) if active_inflight_pages is not None else None,
            "provenance": "derived" if active_inflight_pages is not None else "unavailable",
            "note": "Non-snapshot, non-prefix-cached pages actively allocated",
        },
        {
            "id": "free_kv",
            "label": "Free KV Arena",
            "mib": vis_free_mib,
            "gib": round(vis_free_mib / 1024.0, 2) if vis_free_mib is not None else None,
            "pct": _pct(vis_free_mib),
            "pages": free_pages,
            "tokens": (free_pages * kv_page_tokens) if free_pages is not None else None,
            "provenance": arena_prov if free_pages is not None else "unavailable",
            "note": "Immediately free 64-token arena pages",
        },
        {
            "id": "runtime_unaccounted",
            "label": "Runtime / CUDA Unaccounted",
            "mib": runtime_unaccounted_mib,
            "gib": round(runtime_unaccounted_mib / 1024.0, 2) if runtime_unaccounted_mib is not None else None,
            "pct": _pct(runtime_unaccounted_mib),
            "pages": None,
            "tokens": None,
            "provenance": "derived" if runtime_unaccounted_mib is not None else "unavailable",
            "note": "CUDA graphs, allocator overhead & unaccounted GPU VRAM remainder",
        },
    ]

    return {
        "kv_arena_mib": kv_arena_mib,
        "cached_kv_mib": cached_kv_mib,
        "snapshot_backing_mib": snapshot_backing_mib,
        "active_mounted_bus_mib": active_mounted_bus_mib,
        "active_inflight_pages": active_inflight_pages,
        "active_inflight_mib": active_inflight_mib,
        "free_kv_mib": free_kv_mib,
        "runtime_unaccounted_mib": runtime_unaccounted_mib,
        "arena_overlap_pages": arena_overlap_pages,
        "gpu_segments": gpu_segments,
    }


BUSY_PAUSES = (0.25, 0.5, 1.0, 2.0, 4.0)  # seconds; the server frees memory in the meantime but does not say when


READ_SO_FAR = "flare_prefill_tokens_total"  # so much text the server has read since its start, without what it had in its cache
LEAST_READ = 400  # tokens of a compile that say something about the speed; 2,000 characters are about 500
SET_ASIDE = "flare_swapped_requests"  # answers that found no page to go on. They wait, without a word, until something leaves the card
NO_PLACE = 'flare_checkpoint_skips_total{reason="storage"}'  # so often the server had no place for a state that somebody needed


def was_no_place(error: BaseException) -> bool:
    """Whether a brick could not be stored because its state found no place. The server needs a whole piece of free pages for one,
    so on a scattered card that happens while it still says that thousands of pages are free."""
    return "terminal checkpoint" in str(error)


ASK_BEHIND_SECONDS = 5.0  # nobody waits for this answer (`HeliosAdapter._ask_behind`), so it only bounds how long a thread stays


class BehindRefused(RuntimeError):
    """The server did not store a brick behind stored pieces: one of them has left meanwhile, say, or there is no room to join them.
    Then the brick is stored behind text."""

    def __init__(self, brick_id: str, why: str, front: str, no_room: bool = False, waited: bool = False) -> None:
        """`waited`: no answer came in time, so the server probably still waits for room, as long as another answer runs."""
        super().__init__(why)
        self.brick_id, self.front, self.no_room, self.waited = brick_id, front, no_room or waited, waited


class ServerBusyError(RuntimeError):
    """The model server had no free page memory, also after waiting."""

    where: dict[str, Optional[str]] = {}  # if files should have come back to the card: where each of them lies now (`moves`)

    def __init__(self, said: Any = None) -> None:
        self.said = said  # its last answer
        super().__init__("The model server's memory is full at the moment. Nothing is lost. Please try again in a few seconds.")


class NoRoomForCopies(ServerBusyError):
    """Room for the file itself may be there, but not for joining the pieces in front of it."""


# The server's /tokenize reads these tags as one special token each, but compiling a brick reads them as plain text.
# For counting, each is written with a word that takes as many tokens; `whole_pages` checks that it does.
_TAG_WORDS = {
    "think": ("think", "thing"),
    "tool_call": ("_call", "_cell"),
    "tool_response": ("_response", "_request"),
    **{t: ("tts", "ttr") for t in ("tts_pad", "tts_text_bos", "tts_text_eod", "tts_text_bos_single")},
}
_TAG_RE = re.compile(rf"(</?)({'|'.join(_TAG_WORDS)})(>)")


def _untagged(text: str) -> str:
    return _TAG_RE.sub(lambda m: m[1] + m[2].replace(*_TAG_WORDS[m[2]]) + m[3], text)


def _size_of(row: Mapping[str, Any]) -> tuple[int, int]:
    """Tokens and pages of a brick in the server's list. 0: it does not say."""
    def first(*names: str) -> int:
        return next((int(row[n]) for n in names if isinstance(row.get(n), (int, float)) and row[n] > 0), 0)
    return first("n_tokens", "body_tokens", "tokens"), first("n_pages", "pages")


_OWN_HASH = re.compile(r"[0-9a-f]{12}(_[0-9a-f]{6}_(?:[0-9a-f]{12}|root)_[0-9a-f]{12})\Z")  # in the name of a brick, see `HeliosAdapter.extract_brick`


class _ReaderPlan:
    """Pin candidate handles until a Studio kernel publishes or abandons its plan."""

    before: Optional[Callable[[str], None]] = None  # set for a plan that only compiles ahead: asked before every compile, may raise
    made: dict[str, str]  # brick -> handle, what such a plan has compiled
    making: Optional[Callable[[str], None]] = None  # told before every compile of an ordinary plan, so that there is room for it

    def __init__(self, adapter: HeliosAdapter) -> None:
        self.adapter = adapter
        self.handles: set[str] = set()
        self.resident: Optional[set[str]] = None

    def extract(self, **kwargs: Any) -> dict[str, Any]:
        # Track active extractions so retirement never races lookup -> pin, without holding _reader_lock across HTTP I/O.
        with self.adapter._reader_lock:
            self.adapter._active_extractions += 1
        try:
            before = self.before or self.making
            info = self.adapter.extract_brick(**kwargs, **({"before": before} if before else {}))
            handle = info["helios_brick_id"]
            if self.before and (not info["cached"] or info.get("found")):
                self.made[kwargs["brick_id"]] = handle
            with self.adapter._reader_lock:
                self.handles.add(handle)
                self.adapter._managed.add(handle)
            return info
        finally:
            with self.adapter._reader_lock:
                self.adapter._active_extractions = max(0, self.adapter._active_extractions - 1)


class HeliosAdapter:
    """Live Flare/Helios GPU 0 KVDeck Adapter (`http://127.0.0.1:8010`)."""

    name: str = "helios"
    _server_pid: tuple[Optional[int], float] = (None, float("-inf"))  # the server's program here, and when it was looked for
    supports_kv_bricks: bool = True
    supports_brick_ids: bool = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8010",
        weights_dir: Optional[Path | str] = None,
        nvme_root: Optional[Path | str] = None,
        brick_ns: str = "sl",
        dpo_scale: float = DEFAULT_DPO_SCALE,
        loop_breaker_mode: str = DEFAULT_LOOP_BREAKER_MODE,
        monitor_entropy: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        self.nvme_root = Path(nvme_root) if nvme_root else DEFAULT_NVME_ROOT
        self.brick_ns = brick_ns
        self._found: dict[str, dict[str, Any]] = {}  # bricks of an earlier Studio that are still on the server (`look_for_old_bricks`)
        self.raised_zero: set[str] = set()  # see `note_raised_zero`
        self.resident_weight_bytes, self.engram_ram_bytes, self._weights_provenance = _measure_weight_bytes(self.weights_dir)
        self._gpu = GpuReading()
        self._cache_lock = threading.Lock()
        self._just_said = threading.local()  # .bricks: the list of stored files, while this thread asks the server several things at once
        # One adapter can serve several kernels. Keep the previous plan pinned
        # until its replacement has been completely extracted and mounted.
        self._reader_lock = threading.RLock()
        self._active_extractions: int = 0
        self._readers: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
        self._plans: set[_ReaderPlan] = set()
        self._managed: set[str] = set()
        self.fits_pages: Optional[bool] = None  # whether the server has a tokenizer; None: not known yet
        self._read_speeds: deque[float] = deque(maxlen=16)  # tokens a second, see `reading_speed`
        self._unanswered: set[str] = set()  # those of `_answers` whose first word has not come yet
        self._beside_others: set[str] = set()  # those that had to share the server's reading with another one of them
        self.measures = False  # whether compiles are measured for `reading_speed`; only the setting `after_edit` wants to know
        self._measured_at = -math.inf  # when a compile was last measured with the server's own count
        self._measured_length = 0  # and the longest text of the last minute that was
        self._late_sums: dict[str, str] = {}  # hash of the text of a front -> the short one in the names of bricks
        self._page_fits: dict[tuple[str, Optional[str]], str] = {}  # hash of a text -> what is added at its end, never the text
        self._read_as: dict[str, int] = {}  # hash of a piece of a request -> its tokens (`_tokens_before`)
        self._reloaded: set[str] = set()
        self._answers: set[str] = set()  # names of the answers of this Studio that are running
        # What the server said of the text in front of the bricks it holds, by name without the hash of the own text, and up to their end, by name (`text_kept`)
        self._kept_fronts: dict[str, bool] = {}
        self._kept_ends: dict[str, bool] = {}
        self._behind: Optional[bool] = None  # whether the server can store a brick behind pieces; None: not known yet
        self._behind_wanted = self._works = False  # see `_ask_behind`
        self._behind_tries = 0
        self._behind_asked: Optional[threading.Thread] = None
        self._away: dict[str, dict[str, Any]] = {}  # not to be joined as they are: in memory, back without their state, or gone (`still_there`)
        self.others_need: Optional[Callable[[Collection[str]], set[str]]] = None  # which of these stay, because another KVDeck of this person uses them
        self.when_it_stands: Optional[Callable[[int, bool], bool]] = None  # makes room for an answer that stands still (`_stands`)
        self._standing: dict[str, None] = {}  # names of the answers that the server has set aside, the last one at the end
        self._stood_until_now = 0  # so many have gone on or ended: each gave room or took some, so the others count anew
        self._left_there: set[str] = set()  # these stayed for that reason. They go when nobody needs them any more
        self._given_up = -math.inf  # when a question was last taken back because it waited in vain
        self._server_waits = False  # the server can let a question wait until there is room (`kvlink_wait_seconds`)
        self._under_way: set[str] = set()  # the server may still be storing these
        self.registry_revision = 0
        # Cache keyed on (brick_id, content_sha, model_id, primer_sha, sys_tag)
        self._extracted_cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
        self._inflight_extract_locks: dict[tuple[str, str, str, str, str], threading.Lock] = {}
        self._id_to_key: dict[str, tuple[str, str, str, str, str]] = {}
        self.one_reads = at_once.OneReads(self._tokens_before)  # what several questions share is read once
        self._last_model_id: str = "unknown"
        self._last_alloc: dict[str, Any] = {"tokens": 0, "pages": 0, "brick_ids": []}

        # Runtime capabilities detected live against Helios
        self._supports_kv_bricks_list: bool = False
        self._supports_kv_offload: bool = False
        self._supports_sigkv: bool = False
        self._offload_status_reason: str = "Awaiting Helios GET /v1/kv/bricks + brick export/import API"
        self._last_engine_bricks: list[dict[str, Any]] = []
        self._tbw_tracker = _RollingTBWTracker(cap_bytes=DEFAULT_TBW_24H_CAP_BYTES)

        # Honest DPO scale state (default 0.35, validated in [0.0, 0.60])
        self.dpo_scale: float = validate_dpo_scale(dpo_scale)
        self._dpo_scale_configured: bool = False
        self._supports_live_dpo_scale: bool = False
        self._supports_helios_lora_endpoint: bool = False
        self._dpo_scale_mode: str = "baked_core"
        self._dpo_scale_note: str = "baked core · v4 pending"
        self._core_parameters_meta: Optional[dict[str, Any]] = None
        # 5.25 KiB per-language over-thinking detector profile & live loop-breaker mode
        self.loop_detector_profile: str = "python"
        self.loop_breaker_mode: str = validate_loop_breaker_mode(loop_breaker_mode)
        self.monitor_entropy: bool = bool(monitor_entropy)
        # Sensor #5: Brick Structural Health Lint telemetry (zero network overhead)
        self.brick_health_linter = BrickHealthLinter()

    def brick_health_lint_summary(self) -> dict[str, Any]:
        """Return aggregate Sensor #5 brick structural health lint counters."""
        return self.brick_health_linter.summary()

    def brick_health_lint_log(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent per-brick Sensor #5 structural health lint entries."""
        return self.brick_health_linter.recent_entries(limit=limit)

    def _parsed_port(self) -> int:
        try:
            p = urllib.parse.urlparse(self.base_url).port
            return int(p) if p else 8010
        except Exception:
            return 8010

    def set_loop_detector_profile(self, profile: str) -> dict[str, Any]:
        """Set active 5.25 KiB per-language over-thinking detector profile (<50 µs hot-swap)."""
        val = validate_loop_detector_profile(profile)
        eff = "python" if val == "auto" else val
        with self._cache_lock:
            self.loop_detector_profile = eff
        return {"loop_detector_profile": self.loop_detector_profile}

    def set_loop_breaker_mode(self, mode: str) -> dict[str, Any]:
        """Set live Helios loop-breaker operating mode (`off` | `monitor` | `nudge`)."""
        val = validate_loop_breaker_mode(mode)
        with self._cache_lock:
            self.loop_breaker_mode = val
        return {"loop_breaker_mode": self.loop_breaker_mode}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        """Update target `dpo_scale` (`0.00–0.60`). Uses Helios `POST /v1/lora/scale` (`ed702869`) when live."""
        val = validate_dpo_scale(scale)
        lora_resp: Optional[dict[str, Any]] = None
        if self._supports_helios_lora_endpoint:
            st, data = self._post("/v1/lora/scale", {"scale": val}, timeout=30)
            if st == 200 and isinstance(data, dict):
                lora_resp = data
            elif st == 409:
                return {
                    "ok": False,
                    "conflict": True,
                    "status": 409,
                    "error": (data.get("error") if isinstance(data, dict) else None) or "Helios busy (quiescence guard)",
                    "dpo_scale": self.dpo_scale,
                    "supports_live_dpo_scale": self._supports_live_dpo_scale,
                    "mode": self._dpo_scale_mode,
                    "note": self._dpo_scale_note,
                }
        with self._cache_lock:
            self.dpo_scale = val
            self._dpo_scale_configured = True
        out: dict[str, Any] = {
            "ok": True,
            "dpo_scale": self.dpo_scale,
            "supports_live_dpo_scale": self._supports_live_dpo_scale,
            "mode": self._dpo_scale_mode,
            "note": self._dpo_scale_note,
        }
        if lora_resp is not None:
            out["lora_patch"] = lora_resp
        return out

    def takes_thinking(self, model: str) -> bool:
        """Whether the model gets the thinking of its earlier messages here (`thoughts`). Flare takes `reasoning_content` (its docs/api.md)."""
        return True

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.KV_NATIVE,
            adapter_name=self.name,
            native_kv_bricks=True,
            supports_kv_offload=bool(self._supports_kv_offload),
            supports_cuda_gdn_ortho=True,
            supports_inline_brick_ids=True,
            supports_prefix_cache_control=False,
            supports_native_tool_calls=True,
            supports_oracle_escalation=False,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
            kv_page_tokens=64,
            max_parallel_lanes=8,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "tier": BackendTier.KV_NATIVE.value,
            "native_kv_bricks": True,
            "rope_remount": True,
            "shared_vram_fork": True,
            "physical_vram_map": True,
            "kv_page_tokens": 64,
            "default_max_tokens": DEFAULT_THINKING_MAX_TOKENS,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "supports_kv_bricks_list": self._supports_kv_bricks_list,
            "supports_kv_offload": self._supports_kv_offload,
            "supports_cuda_gdn_ortho": True,
            "supports_inline_brick_ids": True,
            "supports_sigkv": self._supports_sigkv,
            "ram_warm_supported": self._supports_kv_offload,
            "nvme_cold_supported": self._supports_kv_offload,
            "supports_loop_telemetry": True,
            "loop_breaker_mode": self.loop_breaker_mode,
            "supports_live_dpo_scale": self._supports_live_dpo_scale,
            "dpo_scale": self.dpo_scale,
            "dpo_scale_mode": self._dpo_scale_mode,
            "dpo_scale_note": self._dpo_scale_note,
        }

    def _get_json(self, path: str, timeout: float = 2.5) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": raw}
        except Exception as e:
            return 503, {"error": str(e)}

    def _count_tokens(self, **what: Any) -> Optional[list[int]]:
        """Token ids from the server's tokenizer; None when it has none. Fails when it worked before and is away now."""
        if self.fits_pages is False:
            return None
        model = {} if self._last_model_id in ("", "unknown") else {"model": self._last_model_id}
        st, res = self._post("/tokenize", {**model, **what}, timeout=30)
        ids = res.get("tokens") if st == 200 and isinstance(res, dict) else None
        if isinstance(ids, list) and ids:
            self.fits_pages = True
            return ids
        if self.fits_pages:
            raise RuntimeError(f"Helios /tokenize failed ({st}): {res}")
        if st in (200, 400, 404, 405, 422, 501):
            self.fits_pages = False  # this server has no such route; do not ask again
        return None

    def whole_pages(self, text: str, system_prompt: Optional[str] = None) -> str:
        """The text, ended by a comment line that makes it fill whole pages of 64 tokens.

        The server fills up what is not whole by itself, in front of a brick and at its end. Its filler can stick to the
        title of the next file, and a filled-up front never matches text that was read before, so it is read again.
        `system_prompt` is given for slot 0, which stands behind the opening of the chat. Unchanged without a tokenizer.
        """
        key = (sha12(text) + str(len(text)), None if system_prompt is None else sha12(system_prompt))
        with self._cache_lock:
            if key in self._page_fits:
                return text + self._page_fits[key]
        fitted = self._fit_pages(text, system_prompt)
        if self.fits_pages is not None:
            with self._cache_lock:
                if len(self._page_fits) >= 4096:
                    self._page_fits.clear()
                self._page_fits[key] = fitted[len(text) :]  # so a forgotten file leaves nothing here
        return fitted

    def _tokens_before(self, text: str, places: Sequence[int]) -> list[int]:
        """How many tokens of `text` stand before each place. Empty if that is not known: then the server only reads more."""
        out, begin, total = [], 0, 0
        try:
            for place in kept_start.usable(text, places):
                piece = _untagged(text[begin:place])
                key = sha12(piece) + str(len(piece))
                with self._cache_lock:
                    count = self._read_as.get(key)
                if count is None:
                    ids = self._count_tokens(prompt=piece)
                    if ids is None:
                        return []
                    count = len(ids)
                    with self._cache_lock:
                        if len(self._read_as) >= 4096:
                            self._read_as.clear()
                        self._read_as[key] = count
                begin, total = place, total + count
                out.append(total)
        except RuntimeError:  # the tokenizer does not answer now: the question goes without
            return []
        return out

    def _fit_pages(self, text: str, system_prompt: Optional[str]) -> str:
        plain = _untagged(text)
        for tag in {m[2] for m in _TAG_RE.finditer(text)}:
            a, b = (self._count_tokens(prompt=w) for w in _TAG_WORDS[tag])
            if a is None or b is None or len(a) != len(b):
                return text
        before = 0
        if system_prompt is not None:
            chat = [{"role": "system", "content": _untagged(system_prompt)}, {"role": "user", "content": "hello"}]
            ids, hello = self._count_tokens(messages=chat, add_generation_prompt=True), self._count_tokens(prompt="hello")
            if ids is None or hello is None or hello[0] not in ids:
                return text
            before = len(ids) - 1 - ids[::-1].index(hello[0])
        ids = self._count_tokens(prompt=plain)
        if ids is None or (len(ids) + before) % 64 == 0:
            return text
        end = "" if text.endswith("\n") else "\n"
        missing = -(len(ids) + before) % 64
        for n in (missing - 2, missing + 62, missing - 1, missing - 3, missing + 61, missing + 63):  # "#", n words, newline
            line = f"{end}#{' x' * n}\n"
            if n >= 0:
                ids = self._count_tokens(prompt=plain + line)
                if ids is not None and (len(ids) + before) % 64 == 0:
                    return text + line
        return text

    def _post(self, path: str, payload: dict[str, Any], timeout: int = 180) -> tuple[int, dict[str, Any]]:
        for pause in (*BUSY_PAUSES, None):
            st, res = self._post_once(path, payload, timeout)
            if not says_no_room(st, str(res)):
                return st, res
            if pause is None or HELD in str(res):
                raise ServerBusyError(res)
            time.sleep(pause)
        raise AssertionError("unreachable")

    def _open_stream(self, req: urllib.request.Request, timeout_s: float) -> Any:
        """Open a chat stream. Nothing has been shown before it opens, so a busy server can be asked again.

        A server that can waits itself for the room that the stored files of a question need, as long as the pauses here are together,
        and goes on as soon as there is some. Then it says no only when waiting helps no more, and files have to leave.
        """
        end = time.monotonic() + timeout_s
        waits = self._server_waits and isinstance(req.data, bytes) and b'"kvlink_brick_ids": [' in req.data and req.data.endswith(b"}")
        if waits:
            # One that has waited for another question has had a part of its time: that one waited for the same room.
            left = max(0.0, min(self.one_reads.asked_at() + sum(BUSY_PAUSES), end) - time.monotonic())
            req = urllib.request.Request(req.full_url, req.data[:-1] + b', "kvlink_wait_seconds": %.3f}' % left, dict(req.headers), method="POST")
        for pause in (*BUSY_PAUSES, None):
            try:
                return stopping.urlopen(req, max(1.0, end - time.monotonic()))
            except urllib.error.HTTPError as e:
                raw = e.read()
                if not says_no_room(e.code, raw.decode("utf-8", errors="replace")):
                    raise urllib.error.HTTPError(req.full_url, e.code, e.reason, e.headers, io.BytesIO(raw)) from None
            if waits:  # those that wait for this question go on when files have made room, else each would move more of them
                self.one_reads.refused()
                raise ServerBusyError()
            self.one_reads.goes_slowly()
            if pause is None or time.monotonic() + pause >= end:
                raise ServerBusyError()
            stopping.sleep(pause)
        raise AssertionError("unreachable")

    def _post_once(self, path: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": raw}
        except Exception as e:
            return 503, {"error": str(e)}

    def list_engine_bricks(self) -> dict[str, Any]:
        """Probe Helios M2 `GET /v1/kv/bricks`. Gracefully detects 404 on pre-M2 Helios."""
        st, data = self._get_json("/v1/kv/bricks", timeout=2.5)
        if st == 200 and isinstance(data, dict) and isinstance(data.get("bricks"), list):
            with self._cache_lock:
                self._supports_kv_bricks_list = True
                self._supports_kv_offload = True
                self._offload_status_reason = "Helios M2 /v1/kv/{bricks,offload,reload} live"
                self._last_engine_bricks = list(data["bricks"])
            return {"supported": True, "status": 200, "data": data}
        if st == 404:
            with self._cache_lock:
                self._supports_kv_bricks_list = False
                self._supports_kv_offload = False
                self._offload_status_reason = "Awaiting Helios GET /v1/kv/bricks + brick export/import API"
                self._last_engine_bricks = []
            return {"supported": False, "status": 404, "reason": self._offload_status_reason}
        return {"supported": False, "status": st, "error": data.get("error", f"HTTP {st}")}

    def _said_of_bricks(self) -> dict[str, Any]:
        said = getattr(self._just_said, "bricks", None) or self.list_engine_bricks()
        return said.get("data", said)

    def brick_rows(self) -> Optional[dict[str, dict[str, Any]]]:
        """The server's list of bricks by handle. None: no list."""
        rows = self._said_of_bricks().get("bricks")
        return {str(r["brick_id"]): r for r in rows} if isinstance(rows, list) else None

    def server_room(self) -> Optional[int]:
        """By how many bytes the server may still grow. None: no limit is known.

        It says so itself, if it is new enough. Else, for a server here, the limit that is set for its program counts. An older
        server elsewhere decides alone.
        """
        said = self.metrics().get("flare_kvlink_ram_room_bytes")
        here = urllib.parse.urlparse(self.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        if said is not None or not here:
            return None if said is None else int(said)
        pid, seen = self._server_pid
        # Looking through all programs takes 30 ms and files are moved one by one. A server that was started anew has another number.
        if not (host_memory.PROC / str(pid)).exists() if pid else time.monotonic() - seen > 60:
            pid = host_memory.pid_at_port(self._parsed_port())
            self._server_pid = (pid, time.monotonic())
        room = None if pid is None else host_memory.limit_room(pid)
        return None if room is None else max(0, room - host_memory.LIMIT_SPARE)

    def park_bricks(self, handles: list[str], immutable: bool = True, strip: bool = True) -> dict[str, Any]:
        """Move bricks to the computer's memory with their recurrent states, so that the same bricks come back.

        They leave without the states when memory would fall under its reserve or the server refuses, and are then compiled
        again before their next use; if the server may not grow by so much either, they stay where they are. With `strip=False` those go
        that have room together, and the rest stays. `there` is the server's list afterwards: short of memory, an older one deletes
        bricks silently. `one_by_one`: nothing went, and nobody has said why. Perhaps single ones would.
        """
        rows = self.brick_rows()
        before = rows or {}
        sizes = [int((before.get(h) or {}).get("vram_bytes") or 0) for h in handles]
        here = urllib.parse.urlparse(self.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        room = self.server_room()

        def fits(size: int) -> bool:
            return (not here or host_memory.room_above_floor(size)) and (room is None or size <= room)

        whole = all(sizes) and fits(sum(sizes))
        if not whole and not strip:
            go: dict[str, int] = {}
            for h, size in zip(handles, sizes):
                if size and fits(sum(go.values()) + size):
                    go[h] = size
            if not go:
                return {"ok": False, "whole": False, "there": before, "one_by_one": rows is None}
            handles, whole = list(go), True
        text = sum(int((before.get(h) or {}).get("n_pages") or 0) for h in handles) * KV_BYTES_PER_PAGE
        if not whole and room is not None and text > room:
            stay = [h for h in handles if h in before and before[h].get("tier", "vram") == "vram"]
            return {"ok": False, "status": 507, "whole": False, "there": before, "refused": stay, "error": "There is no memory left for it, so it was not moved."}
        res = self.offload_bricks(handles, target="ram", immutable=immutable, strip_state=not whole)
        if strip and whole and not res["ok"] and res["status"] != 404 and not res.get("where"):
            # Not if it has said of each file what is the matter. A copy without its state is never used again, and whole ones might be
            # deleted to make room for it.
            res = self.offload_bricks(handles, target="ram", immutable=immutable, strip_state=True)
            whole = False
        there, where = self.brick_rows(), res.get("where") or {}
        if there is None and before and where:  # it was too busy for a list, and has said already what is different now
            there = {h: dict(row) for h, row in before.items() if where.get(h, "") is not moves.ANEW}
            for h in there.keys() & where.keys():
                if (tier := where[h]) != there[h].get("tier", "vram"):
                    size = int(there[h].get("vram_bytes") or there[h].get("ram_bytes") or 0)
                    there[h].update(tier=tier, vram_bytes=0, ram_bytes=size if tier == "ram" else 0)
                    if h in handles:
                        there[h]["state_stripped"] = not whole or bool(there[h].get("state_stripped"))
        for h in handles:
            if where.get(h, "") is moves.ANEW:
                continue
            now = (there or {}).get(h) or {"tier": where.get(h, "ram"), "state_stripped": not whole}
            if now.get("tier") != "vram":
                self._away[h] = {**before.get(h, now), "unfit": bool(now.get("state_stripped"))}
        return {**res, "whole": whole, "there": there, "one_by_one": not res["ok"] and not where}

    def _heed(self, path: str, res: Any, asked: Collection[str]) -> Optional[moves.Moved]:
        """What the server has said of each file (`moves`). What has to be stored again is not joined or fetched any more.

        `asked`: the files that the request was about. Others count only while they are away: one that somebody has stored anew
        since then is a good one. They stay in the books until the server's list is read, so that they can be forgotten by name.
        """
        moved = moves.read(path, res)
        with self._cache_lock:
            for h, tier in moved.where.items() if moved else ():
                if tier is moves.ANEW and (h in self._away or h in asked and h in self._id_to_key):
                    self._away[h] = {**self._away.get(h, {}), "unfit": True}
        return moved

    def _bring_back(self, handle: str) -> bool:
        """False: it is gone, has no state or is not the brick that left. Then it has to be compiled."""
        if self._away[handle].get("unfit"):
            return False
        if self.reload_bricks([handle])["ok"] and handle not in self._away:
            return True
        if away := self._away.get(handle):
            away["stays"] = True  # until it is stored again, so that `holds` does not promise it once more
        return False

    def bring_back(self, handle: str) -> bool:
        """Whether a brick from the computer's memory is on the card again, the same and, if `park_bricks` moved it, with its state."""
        return self._bring_back(handle) if handle in self._away else self.reload_bricks([handle])["ok"]

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        """Call Helios M2 `POST /v1/kv/offload` (`target='ram'|'nvme'`). NVMe enforces `immutable=True`.

        `where`: what the server says of these files and of others that had to leave for them, `refused` the ones that can go later
        (`moves`). Both are empty if it does not say it."""
        tgt = str(target or "ram").strip().lower()
        if tgt not in ("ram", "nvme"):
            raise ValueError(f"Unsupported offload target: {target!r} (expected 'ram' or 'nvme')")
        if tgt == "nvme" and not immutable:
            raise ValueError("NVMe offload strictly requires immutable=True (TBW guardrail policy)")
        eff_immutable = True if tgt == "nvme" else bool(immutable)
        payload: dict[str, Any] = {
            "brick_ids": list(brick_ids),
            "target": tgt,
            "immutable": eff_immutable,
        }
        if strip_state:
            payload["strip_state"] = True
        t0 = time.perf_counter()
        st, res = self._post(
            "/v1/kv/offload",
            payload,
            timeout=60,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if st == 404:
            with self._cache_lock:
                self._supports_kv_offload = False
                self._offload_status_reason = "Awaiting Helios GET /v1/kv/bricks + brick export/import API"
            return {"ok": False, "status": 404, "supported": False, "elapsed_ms": wall_ms, "error": self._offload_status_reason, "where": {}, "refused": []}
        moved = self._heed("/v1/kv/offload", res, brick_ids)
        if moved or st == 200:
            # The vault owns only handles the server actually offloaded (partial success leaves others managed).
            offloaded_ids = [h for h, tier in moved.named(brick_ids).items() if tier in ("ram", "nvme")] if moved else (
                [str(h) for h in res["offloaded"] if h]
                if isinstance(res, dict) and isinstance(res.get("offloaded"), list)
                else list(brick_ids)
            )
            with self._reader_lock:
                self._managed.difference_update(offloaded_ids)
                self._reloaded.difference_update(offloaded_ids)
        if st == 200 and tgt == "nvme":
            written = int(res.get("bytes_written") or res.get("disk_bytes") or 0)
            if written > 0:
                self._tbw_tracker.record_write(written)
        return {
            "ok": st == 200,
            "status": st,
            "supported": True,
            "target": tgt,
            "immutable": eff_immutable,
            "elapsed_ms": wall_ms,
            "result": res,
            "where": moved.where if moved else {},
            "refused": sorted(moved.refused) if moved else [],
        }

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        """Call Helios M2 `POST /v1/kv/reload` to pull offloaded bricks back into GPU VRAM. `where`, `refused`: as in `offload_bricks`."""
        t0 = time.perf_counter()
        try:
            st, res = self._post("/v1/kv/reload", {"brick_ids": list(brick_ids)}, timeout=60)
        except ServerBusyError as exc:  # those that found room are on the card all the same
            if moved := self._heed("/v1/kv/reload", exc.said, brick_ids):
                exc.where = moved.where
                self._on_card_again([h for h, tier in moved.where.items() if tier == "vram"])
            raise
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if st == 404:
            with self._cache_lock:
                self._supports_kv_offload = False
                self._offload_status_reason = "Awaiting Helios GET /v1/kv/bricks + brick export/import API"
            return {"ok": False, "status": 404, "supported": False, "elapsed_ms": wall_ms, "error": self._offload_status_reason, "where": {}, "refused": []}
        moved = self._heed("/v1/kv/reload", res, brick_ids)
        if moved:
            self._on_card_again([h for h, tier in moved.where.items() if tier == "vram"])
        elif st == 200:
            named = isinstance(res, dict) and isinstance(res.get("reloaded"), list)
            self._on_card_again([str(h) for h in res["reloaded"] if h] if named else brick_ids, looked_at=brick_ids)
        return {
            "ok": st == 200, "status": st, "supported": True, "elapsed_ms": wall_ms, "result": res,
            "where": moved.where if moved else {}, "refused": sorted(moved.refused) if moved else [],
        }

    def _on_card_again(self, handles: Collection[str], looked_at: Collection[str] = ()) -> None:
        """Track reloaded handles so they are not prematurely evicted before adoption, yet are cleanly retired once adopting readers
        later drop or release them. Each of them, or of `looked_at`, is only joined again if it is the brick that left."""
        with self._reader_lock:
            pinned = self._pinned()
            for hid in handles:
                if hid in pinned:
                    self._managed.add(hid)
                    self._reloaded.discard(hid)
                else:
                    self._reloaded.add(hid)
        back = self._away.keys() & set(looked_at or handles)
        rows = self.brick_rows() if back else None
        for h in back:  # the handle is made of its text, front, opening and model
            left, now = self._away[h], (rows or {}).get(h) or {"state_stripped": True}
            if now.get("tier") == "vram" and not now.get("state_stripped") and all(
                now.get(key) == left.get(key) for key in ("n_tokens", "n_pages", "orig_pos_offset", "core_parameters_digest")
            ):
                del self._away[h]
            else:
                left["unfit"] = True

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]:
        """Call Helios P0-3 `POST /v1/kv/register_kvb3` for zero-re-prefill Stripped KVB3 library import."""
        t0 = time.perf_counter()
        payload = {
            "brick_id": str(brick_id),
            "path": str(kvb3_path),
            "primer_hash_hex": str(primer_hash_hex or ""),
            "state_stripped": bool(state_stripped),
            "snapshot_slots": 0 if state_stripped else 1,
        }
        st, res = self._post("/v1/kv/register_kvb3", payload, timeout=30)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if st in (404, 405, 501):
            return {
                "ok": False,
                "status": st,
                "supported": False,
                "elapsed_ms": wall_ms,
                "error": "Helios /v1/kv/register_kvb3 awaits P0-3 build",
            }
        moved = self._heed("/v1/kv/register_kvb3", res, ())
        return {
            "ok": st == 200,
            "status": st,
            "supported": True,
            "elapsed_ms": wall_ms,
            "state_stripped": bool(state_stripped),
            "snapshot_slots": 0 if state_stripped else 1,
            "result": res,
            "where": moved.where if moved else {},
        }

    def list_active_slots(self) -> dict[str, Any]:
        """Query Helios `GET /v1/kv/active` (`KvActiveResponse`) for live decoding SIGKV slots."""
        st, data = self._get_json("/v1/kv/active", timeout=2.0)
        if st == 200 and isinstance(data, dict) and isinstance(data.get("active"), list):
            active_slots = [
                _normalize_sigkv_active_slot(item)
                for item in data["active"]
                if isinstance(item, Mapping)
            ]
            with self._cache_lock:
                self._supports_sigkv = True
            return {
                "ok": True,
                "supported": True,
                "status": 200,
                "active": active_slots,
                "error": None,
            }
        if st in (404, 405, 501):
            with self._cache_lock:
                self._supports_sigkv = False
            return {
                "ok": True,
                "supported": False,
                "status": st,
                "active": [],
                "reason": "Helios build does not expose GET /v1/kv/active (SIGKV awaits live-hotswap build)",
                "error": None,
            }
        return {
            "ok": False,
            "supported": False,
            "status": st,
            "active": [],
            "reason": "Helios backend offline or unreachable",
            "error": data.get("error", f"HTTP {st}") if isinstance(data, dict) else f"HTTP {st}",
        }

    @contextlib.contextmanager
    def _running(self, name: str) -> Iterator[None]:
        with self._cache_lock:
            self._answers.add(name)
            self._unanswered.add(name)
            if len(self._unanswered) > 1:
                self._beside_others |= self._unanswered
        try:
            yield
        finally:
            with self._cache_lock:
                self._answers.discard(name)
                self._stands_no_more(name)
                self._unanswered.discard(name)
                self._beside_others.discard(name)

    def _has_first_word(self, name: str) -> bool:
        """The server has read this question. Whether it read for no other question of ours meanwhile."""
        with self._cache_lock:
            self._unanswered.discard(name)
            return name not in self._beside_others

    def _stands_no_more(self, name: str) -> None:
        if name in self._standing:
            del self._standing[name]
            self._stood_until_now += 1

    def _stands(self, name: str, times: int) -> Optional[bool]:
        """Nothing has come for this answer for a while. If the server has set it aside because the card is full, make room for it.

        None: that is not the reason. Else whether the person is told something. The server does not say whose answer it has set
        aside, so ours is one that it does not name among the running ones. `times`: how often in a row it stood still.
        """
        if self.when_it_stands is None or not self.metrics().get(SET_ASIDE):
            return None
        running = self.list_active_slots()
        if not running["supported"] or any(a["agent_id"] == name for a in running["active"]):
            return None
        with self._cache_lock:
            self._standing[name] = None
            first_others = next(reversed(self._standing)) != name  # if one has to end, it is the last; its room may do for the rest
        return self.when_it_stands(times, bool(running["active"]) or first_others)

    def _waits_in_vain(self) -> bool:
        """This question has had no word yet, and none will come: the server lets it wait for room, but answers nobody whose end could
        give some, and nothing is on its way. An older one does that without end when stored files hold the card. Of several
        that wait only one is given up, and no other for a while: its room, or that of the files that leave for it, may do for the rest."""
        if self._server_waits:  # it says no by itself
            return False
        for pause in (BUSY_PAUSES[0], 0.0):  # two looks: between two answers there is a moment in which nobody is answered either
            said = self.metrics()
            if ROOM in said or said.get("flare_active_requests") != 0 or not said.get("flare_pending_requests") or said.get(ON_ITS_WAY):
                return False
            stopping.sleep(pause)
            stopping.check()
        with self._cache_lock:
            if time.monotonic() - self._given_up < sum(BUSY_PAUSES):  # as long as a question that was refused waits for room
                return False
            self._given_up = time.monotonic()
        return True

    def own_answers(self) -> set[str]:
        """Names that this Studio's running answers have at the server, which may be answering others as well."""
        with self._cache_lock:
            return set(self._answers)

    def hotswap_slot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Proxy a validated `KvHotSwapRequest` to Helios `POST /v1/kv/hotswap` (`KvHotSwapResponse`)."""
        raw_mode = payload.get("excise_think_mode")
        mode = validate_sigkv_excise_mode("none" if raw_mode is None else str(raw_mode))
        raw_ids = payload.get("agent_ids")
        agent_ids = [str(a) for a in raw_ids] if isinstance(raw_ids, (list, tuple)) else []
        wire_payload: dict[str, Any] = {
            "agent_ids": agent_ids,
            "all": bool(payload.get("all", False)),
            "page_start": int(payload["page_start"]) if payload.get("page_start") is not None else None,
            "page_end": int(payload["page_end"]) if payload.get("page_end") is not None else None,
            "replacement_brick_id": (
                str(payload["replacement_brick_id"])
                if payload.get("replacement_brick_id") is not None
                else None
            ),
            "inject_text": (
                str(payload["inject_text"])
                if payload.get("inject_text") is not None
                else None
            ),
            "excise_think_mode": mode,
            "excise_page_start": (
                int(payload["excise_page_start"])
                if payload.get("excise_page_start") is not None
                else None
            ),
            "excise_page_end": (
                int(payload["excise_page_end"])
                if payload.get("excise_page_end") is not None
                else None
            ),
        }
        for key in ("page_start", "page_end"):  # plain integers on the server: it refuses null, leaving them out means 0
            if wire_payload[key] is None:
                del wire_payload[key]
        t0 = time.perf_counter()
        st, res = self._post("/v1/kv/hotswap", wire_payload, timeout=30)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if st in (404, 405, 501):
            with self._cache_lock:
                self._supports_sigkv = False
            return {
                "ok": False,
                "supported": False,
                "status": st,
                "results": [],
                "total_ms": wall_ms,
                "wall_ms": wall_ms,
                "error": "Helios build does not expose POST /v1/kv/hotswap (SIGKV awaits live-hotswap build)",
            }
        if st == 200 and isinstance(res, dict):
            with self._cache_lock:
                self._supports_sigkv = True
            raw_results = res.get("results") if isinstance(res.get("results"), list) else []
            results = [
                _normalize_sigkv_hotswap_result(item)
                for item in raw_results
                if isinstance(item, Mapping)
            ]
            all_ok = all(r.get("status") in SWAPPED and not r.get("error") for r in results) if results else True
            first_err = next((r.get("error") for r in results if r.get("error")), None)
            total_ms = round(float(res.get("total_ms", wall_ms)), 3)
            return {
                "ok": all_ok,
                "supported": True,
                "status": 200,
                "results": results,
                "total_ms": total_ms,
                "wall_ms": wall_ms,
                "error": first_err if not all_ok else None,
            }
        return {
            "ok": False,
            "supported": st != 503,
            "status": st,
            "results": (
                [_normalize_sigkv_hotswap_result(item) for item in res.get("results", []) if isinstance(item, Mapping)]
                if isinstance(res, dict) and isinstance(res.get("results"), list)
                else []
            ),
            "total_ms": wall_ms,
            "wall_ms": wall_ms,
            "error": res.get("error", f"HTTP {st}") if isinstance(res, dict) else f"HTTP {st}",
        }

    def metrics(self) -> dict[str, Any]:
        wanted = {
            "flare_total_kv_pages",
            "flare_free_kv_pages",
            "flare_kvlink_held_front_pages",
            "flare_device_kv_pages",
            "flare_host_kv_pages",
            "flare_free_device_kv_pages",
            "flare_free_host_kv_pages",
            "flare_obtainable_kv_pages",
            "flare_request_kv_pages",
            "flare_reserved_kv_pages",
            "flare_cached_kv_pages",
            "flare_cached_kv_pages_idle",
            "flare_cached_kv_pages_pinned",
            "flare_kv_page_tokens",
            "flare_total_kv_tokens",
            "flare_free_kv_tokens",
            "flare_cached_kv_tokens",
            "flare_snapshot_capacity",
            "flare_free_snapshots",
            "flare_snapshot_backing_pages",
            NO_PLACE,
            ON_ITS_WAY,
            READ_SO_FAR,
            "flare_cached_checkpoints",
            "flare_active_requests",
            "flare_free_request_slots",
            "flare_pending_requests",
            SET_ASIDE,
            "flare_host_cache_memory_bytes",
            "flare_kvlink_ram_room_bytes",
        }
        out: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=2.5) as resp:
                for line in resp.read().decode("utf-8", errors="replace").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and (
                        parts[0] in wanted
                        or parts[0].startswith(("flare_wait_governor_", "flare_loop_", "flare_phase1_"))
                    ):
                        try:
                            val = float(parts[1])
                            out[parts[0]] = int(val) if val.is_integer() else val
                        except ValueError:
                            pass
        except Exception:
            pass
        if out.get("flare_total_kv_pages") and isinstance(rows := (said := self._said_of_bricks()).get("bricks"), list):
            rows = {str(r["brick_id"]): r for r in rows}
            room = (said.get("arena") or {}).get("room_pages")
            self._server_waits = room is not None
            if room is not None:
                out[ROOM] = int(room)
            elif (now := (said.get("arena") or {}).get("obtainable_pages")) is not None:
                out["flare_obtainable_kv_pages"] = int(now)  # as of this moment; in the metrics it can be one look old
            there = [r for r in rows.values() if r.get("tier", "vram") == "vram"]
            out[STORED_TEXT] = sum(int(r.get("n_pages") or 0) for r in there)
            out[STORED_STATES] = sum(r["state_tier"] == "vram" if "state_tier" in r else not r.get("state_stripped") for r in there)
            if "states_in_host_memory" in (said.get("arena") or {}):
                out[STATES_ELSEWHERE] = [str(r["brick_id"]) for r in there if r.get("state_tier") == "ram"]
                out[STATES_LEAVE] = int(out.get("flare_kvlink_ram_room_bytes") or 0) // (state_pages(out) * KV_BYTES_PER_PAGE)
        return out

    def has_room_for(self, tokens: int) -> bool:
        """Whether one more request of this size can start now and nobody waits. No, if the server does not say."""
        m = self.metrics()
        if not {"flare_free_request_slots", "flare_pending_requests", "flare_free_kv_pages", "flare_kv_page_tokens"} <= m.keys():
            return False
        # not what the server would have to free first, and with files in the computer's memory only what is free on the card
        free = m.get("flare_free_device_kv_pages", m["flare_free_kv_pages"]) if m.get("flare_host_kv_pages") else m["flare_free_kv_pages"]
        return m["flare_free_request_slots"] > 0 and m["flare_pending_requests"] == 0 and free * m["flare_kv_page_tokens"] >= tokens

    def _inspect_models_dpo_capability(self, models_payload: dict[str, Any]) -> None:
        """Inspect `/v1/models` for `flare.core_parameters` (baked core vs live dpo_scale)."""
        items = models_payload.get("data") or []
        first = items[0] if (items and isinstance(items[0], dict)) else {}
        flare_meta = first.get("flare") if isinstance(first.get("flare"), dict) else None
        core_params = (flare_meta.get("core_parameters") if flare_meta else None) or first.get("core_parameters")
        self._core_parameters_meta = core_params if isinstance(core_params, dict) else {}

        mid_low = str(first.get("id") or self._last_model_id or "").lower()
        is_baked_dpo_v4 = ("dpov4" in mid_low) or ("dpo_v4" in mid_low) or ("dpo-v4" in mid_low)

        if first.get("supports_live_dpo_scale") is True or (
            isinstance(core_params, dict) and core_params.get("live_dpo_scale") is True
        ):
            self._supports_live_dpo_scale = True
            self._dpo_scale_mode = "live"
            self._dpo_scale_note = "live query adapter scaling"
        elif is_baked_dpo_v4:
            self._supports_live_dpo_scale = False
            self._dpo_scale_mode = "baked_dpo_v4"
            self._dpo_scale_note = "baked DPO v4 · s=0.35"
        elif flare_meta is not None or isinstance(core_params, dict):
            # Signed/baked CUDA-graph core on Helios: dpo_scale cannot hot-swap until v4 core export
            self._supports_live_dpo_scale = False
            self._dpo_scale_mode = "baked_core"
            self._dpo_scale_note = "baked core · v4 pending"
        elif str(first.get("owned_by") or "").lower() in ("llamacpp", "llama.cpp", "llama-server"):
            self._supports_live_dpo_scale = True
            self._dpo_scale_mode = "live"
            self._dpo_scale_note = "llama-server live lora_scale"
        else:
            self._supports_live_dpo_scale = False
            self._dpo_scale_mode = "baked_core"
            self._dpo_scale_note = "baked core · v4 pending"

    def health(self) -> dict[str, Any]:
        st, data = self._get_json("/v1/models", timeout=2.5)
        if st == 200 and isinstance(data, dict):
            mid = data["data"][0]["id"] if data.get("data") else "unknown"
            self._last_model_id = mid
            self._inspect_models_dpo_capability(data)
            # Probe Helios ed702869 post-load VRAM LoRA patcher (`GET /v1/lora/status`)
            st_lora, lora_data = self._get_json("/v1/lora/status", timeout=1.5)
            if st_lora == 200 and isinstance(lora_data, dict) and (lora_data.get("loaded") or lora_data.get("enabled")):
                self._supports_live_dpo_scale = True
                self._supports_helios_lora_endpoint = True
                self._dpo_scale_mode = "live"
                lname = str(lora_data.get("lora_name") or lora_data.get("adapter") or "peft_v4")
                self._dpo_scale_note = f"live VRAM LoRA ({lname})"
                if lora_data.get("scale") is not None:
                    try:
                        self.dpo_scale = validate_dpo_scale(float(lora_data["scale"]))
                    except Exception:
                        pass
            # Probe M2 /v1/kv/bricks capability cleanly (non-fatal)
            bricks_probe = self._just_said.bricks = self.list_engine_bricks()  # `metrics` below would ask the same again
            try:
                numbers = self.metrics()
            finally:
                self._just_said.bricks = None
            return {
                "live": True,
                "adapter": self.name,
                "model_id": mid,
                "max_model_len": data["data"][0].get("max_model_len") if data.get("data") else None,
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "gpu_metrics": numbers,
                "kv_bricks_supported": bool(bricks_probe.get("supported")),
            }
        return {
            "live": False,
            "adapter": self.name,
            "model_id": None,
            "endpoint": self.base_url,
            "capabilities": self.capabilities(),
            "error": data.get("error", f"HTTP {st}"),
            "gpu_metrics": {},
            "kv_bricks_supported": False,
        }

    def vram_map(self) -> dict[str, Any]:
        nv = self._gpu.get()
        gm = self.metrics()
        bricks_probe = self.list_engine_bricks()
        bricks_data = bricks_probe.get("data") if bricks_probe.get("supported") else None
        arena_api = bricks_data.get("arena") if isinstance(bricks_data, dict) else None

        # Prefer `[measured]` arena from GET /v1/kv/bricks when live, else `/metrics`. NEVER fake defaults!
        def _pick_int(api_key: str, metric_key: str) -> Optional[int]:
            if isinstance(arena_api, dict) and arena_api.get(api_key) is not None:
                return int(arena_api[api_key])
            if metric_key in gm and gm[metric_key] is not None:
                return int(gm[metric_key])
            return None

        total_pages = _pick_int("total_pages", "flare_total_kv_pages")
        free_pages = _pick_int("free_pages", "flare_free_kv_pages")
        cached_pages = _pick_int("prefix_cached_pages", "flare_cached_kv_pages")
        snapshot_backing_pages = _pick_int("snapshot_backing_pages", "flare_snapshot_backing_pages")
        kvlink_brick_pages = int(arena_api["kvlink_brick_pages"]) if (isinstance(arena_api, dict) and arena_api.get("kvlink_brick_pages") is not None) else None
        kvlink_brick_count = int(arena_api["kvlink_brick_count"]) if (isinstance(arena_api, dict) and arena_api.get("kvlink_brick_count") is not None) else None
        kv_page_tokens = int(gm["flare_kv_page_tokens"]) if "flare_kv_page_tokens" in gm else 64
        arena_prov = "measured" if (total_pages is not None) else "unavailable"
        # The bar of the card shows what is on the card. Pages in the computer's memory stand in the bar below.
        in_memory, in_memory_free = int(gm.get("flare_host_kv_pages") or 0), int(gm.get("flare_free_host_kv_pages") or 0)
        card_total, card_free, card_states = total_pages, free_pages, snapshot_backing_pages
        if in_memory and total_pages is not None:
            card_total, card_free = total_pages - in_memory, int(gm.get("flare_free_device_kv_pages") or 0)
            card_states = None if card_states is None else max(0, card_states - (in_memory - in_memory_free))

        weights_mib: Optional[float] = (
            round(self.resident_weight_bytes / (1024.0 * 1024.0), 1)
            if self.resident_weight_bytes is not None
            else None
        )
        engram_ram_mib: Optional[float] = (
            round(self.engram_ram_bytes / (1024.0 * 1024.0), 1)
            if self.engram_ram_bytes is not None
            else None
        )

        with self._cache_lock:
            alloc = dict(self._last_alloc)

        rec = _reconcile_gpu_and_arena(
            nv=nv,
            weights_mib=weights_mib,
            weights_prov=self._weights_provenance,
            total_pages=card_total,
            free_pages=card_free,
            cached_pages=cached_pages,
            snapshot_backing_pages=card_states,
            kvlink_brick_pages=kvlink_brick_pages,
            active_bus_pages=int(alloc.get("pages", 0) or 0),
            active_bus_tokens=int(alloc.get("tokens", 0) or 0),
            kv_page_tokens=kv_page_tokens,
            arena_prov=arena_prov,
        )

        snap_cap = int(gm["flare_snapshot_capacity"]) if "flare_snapshot_capacity" in gm else None
        free_snaps = int(gm["flare_free_snapshots"]) if "flare_free_snapshots" in gm else None
        snapshot_slots = {
            "free": free_snaps,
            "capacity": snap_cap,
            "used": (max(0, snap_cap - free_snaps) if (snap_cap is not None and free_snaps is not None) else None),
            "provenance": "measured" if (snap_cap is not None and free_snaps is not None) else "unavailable",
        }

        # Bar 2: Host DDR5 RAM + Helios Linux cgroup
        host_ram = _read_host_meminfo()
        helios_cgroup = (
            {"pid": None, "cgroup_path": None, "used_mib": None, "cap_mib": None, "swap_cap_bytes": None, "provenance": "unavailable"}
            if getattr(_THIS_THREAD, "no_search", False) else _inspect_helios_cgroup(port=self._parsed_port())
        )
        host_cache_mib: Optional[float] = (
            round(float(gm["flare_host_cache_memory_bytes"]) / (1024.0 * 1024.0), 1)
            if "flare_host_cache_memory_bytes" in gm
            else None
        )
        host_ram_segments: list[dict[str, Any]] = []
        if host_ram.get("total_mib"):
            h_tot = float(host_ram["total_mib"])
            h_used = float(host_ram["used_mib"] or 0.0)
            h_avail = float(host_ram["available_mib"] or 0.0)
            h_eng = min(h_used, engram_ram_mib or 0.0)
            h_hc = min(max(0.0, h_used - h_eng), host_cache_mib or 0.0)
            h_kv = min(max(0.0, h_used - h_eng - h_hc), in_memory * KV_BYTES_PER_PAGE / 2**20)  # the server took it at its start
            h_os = max(0.0, h_used - h_eng - h_hc - h_kv)
            floor_mib = float(host_ram["safety_floor_mib"])
            floor_text = f"{round(floor_mib / 1024.0, 1):g} GiB"
            h_floor = min(h_avail, floor_mib)
            h_offload = max(0.0, h_avail - h_floor)
            host_ram_segments = [
                {
                    "id": "engram_ple",
                    "label": "Engram PLE Tables",
                    "mib": round(h_eng, 1),
                    "gib": round(h_eng / 1024.0, 2),
                    "pct": round((h_eng / h_tot) * 100.0, 2),
                    "provenance": self._weights_provenance if engram_ram_mib is not None else "unavailable",
                    "note": "On-disk engram-*.safetensors resident in host DRAM",
                },
                {
                    "id": "helios_host_cache",
                    "label": "Helios Host Prefix Cache",
                    "mib": round(h_hc, 1),
                    "gib": round(h_hc / 1024.0, 2),
                    "pct": round((h_hc / h_tot) * 100.0, 2),
                    "provenance": "measured" if host_cache_mib is not None else "unavailable",
                    "note": "flare_host_cache_memory_bytes",
                },
                *([{
                    "id": "states_in_memory",
                    "label": "Model States of Files",
                    "mib": round(h_kv, 1),
                    "gib": round(h_kv / 1024.0, 2),
                    "pct": round((h_kv / h_tot) * 100.0, 2),
                    "provenance": "measured",
                    "note": f"{in_memory - in_memory_free} of {in_memory} pages used (--kv-cache-extend)",
                }] if in_memory else []),
                {
                    "id": "os_other",
                    "label": "OS / Other Processes",
                    "mib": round(h_os, 1),
                    "gib": round(h_os / 1024.0, 2),
                    "pct": round((h_os / h_tot) * 100.0, 2),
                    "provenance": "derived",
                    "note": "MemUsed minus Engram PLE and Helios host cache",
                },
                {
                    "id": "available_offload",
                    "label": "Available Offload Headroom",
                    "mib": round(h_offload, 1),
                    "gib": round(h_offload / 1024.0, 2),
                    "pct": round((h_offload / h_tot) * 100.0, 2),
                    "provenance": "derived",
                    "note": f"max(0, MemAvailable - {floor_text} safety floor)",
                },
                {
                    "id": "safety_floor",
                    "label": f"{floor_text} Safety Floor",
                    "mib": round(h_floor, 1),
                    "gib": round(h_floor / 1024.0, 2),
                    "pct": round((h_floor / h_tot) * 100.0, 2),
                    "provenance": "derived",
                    "note": f"Keep MemAvailable >= {floor_text} at all times",
                },
            ]
        host_ram["engram_ram_mib"] = engram_ram_mib
        host_ram["helios_host_cache_mib"] = host_cache_mib
        host_ram["segments"] = host_ram_segments

        # Bar 3: Configured NVMe Root & Rolling 24h TBW Guardrail (Hard SSD=OFF Optane-Ready support)
        nvme = _read_nvme_disk_usage(self.nvme_root, fallback_root=Path.cwd())
        nvme_enabled = False
        if isinstance(bricks_data, dict):
            nvme_enabled = bool(bricks_data.get("nvme_enabled", True))
            if bricks_data.get("tbw_24h_cap_bytes") == 0:
                nvme_enabled = False
        if isinstance(bricks_data, dict) and bricks_data.get("tbw_24h_bytes") is not None:
            tbw_bytes = int(bricks_data["tbw_24h_bytes"])
            raw_cap = bricks_data.get("tbw_24h_cap_bytes")
            tbw_cap = int(raw_cap) if raw_cap is not None else DEFAULT_TBW_24H_CAP_BYTES
            tbw_prov = "measured"
        else:
            tbw_bytes = self._tbw_tracker.total_24h_bytes()
            tbw_cap = self._tbw_tracker.cap_bytes
            tbw_prov = "derived"
        nvme["tbw_24h_bytes"] = tbw_bytes
        nvme["tbw_24h_gb"] = round(tbw_bytes / (1024.0 ** 3), 3)
        nvme["tbw_24h_cap_bytes"] = tbw_cap
        nvme["tbw_24h_cap_gb"] = round(tbw_cap / (1024.0 ** 3), 1)
        nvme["tbw_provenance"] = tbw_prov
        nvme["immutable_only_policy"] = True
        nvme["nvme_enabled"] = bool(self._supports_kv_offload and nvme_enabled)

        offload_caps = {
            "ram_warm_supported": self._supports_kv_offload,
            "nvme_cold_supported": bool(self._supports_kv_offload and nvme_enabled),
            "nvme_optane_ready": bool(self._supports_kv_offload and not nvme_enabled),
            "supports_kv_bricks_list": self._supports_kv_bricks_list,
            "supports_kv_offload": self._supports_kv_offload,
            "reason": (
                "VRAM <-> Host RAM live · NVMe Offload Disabled (Optane-Ready)"
                if (self._supports_kv_offload and not nvme_enabled)
                else self._offload_status_reason
            ),
        }

        return {
            "adapter": self.name,
            "gpu": nv,
            "weights_resident_mib": weights_mib,
            "engram_ram_mib": engram_ram_mib,
            "runtime_graphs_mib": rec["runtime_unaccounted_mib"],
            "runtime_unaccounted_mib": rec["runtime_unaccounted_mib"],
            "kv_arena_mib": rec["kv_arena_mib"],
            "active_mounted_bus_mib": rec["active_mounted_bus_mib"],
            "cached_kv_mib": rec["cached_kv_mib"],
            "snapshot_backing_mib": rec["snapshot_backing_mib"],
            "active_inflight_mib": rec["active_inflight_mib"],
            "free_kv_mib": rec["free_kv_mib"],
            "kv_bytes_per_page": KV_BYTES_PER_PAGE,
            "kv_page_tokens": kv_page_tokens,
            "total_kv_pages": total_pages,
            "free_kv_pages": free_pages,
            "cached_kv_pages": cached_pages,
            "snapshot_backing_pages": snapshot_backing_pages,
            "kv_pages_on_card": card_total,
            "kv_pages_in_memory": in_memory,
            "free_kv_pages_on_card": card_free,
            "free_kv_pages_in_memory": in_memory_free,
            "where": where_text(gm, KV_BYTES_PER_PAGE),
            "kvlink_brick_pages": kvlink_brick_pages,
            "kvlink_brick_count": kvlink_brick_count,
            "active_inflight_pages": rec["active_inflight_pages"],
            "arena_overlap_pages": rec["arena_overlap_pages"],
            "snapshot_capacity": snap_cap,
            "free_snapshots": free_snaps,
            "snapshot_slots": snapshot_slots,
            "cached_checkpoints": int(gm["flare_cached_checkpoints"]) if "flare_cached_checkpoints" in gm else None,
            "active_requests": int(gm["flare_active_requests"]) if "flare_active_requests" in gm else None,
            "free_request_slots": int(gm["flare_free_request_slots"]) if "flare_free_request_slots" in gm else None,
            "host_cache_mib": host_cache_mib,
            "host_ram": host_ram,
            "helios_cgroup": helios_cgroup,
            "nvme": nvme,
            "offload_capabilities": offload_caps,
            "segments": {
                "gpu_bar": rec["gpu_segments"],
                "host_ram_bar": host_ram_segments,
            },
            "provenance": {
                "gpu": nv.get("provenance", "unavailable"),
                "weights": self._weights_provenance,
                "arena": arena_prov,
                "snapshot_slots": snapshot_slots["provenance"],
                "host_ram": host_ram.get("provenance", "unavailable"),
                "helios_cgroup": helios_cgroup.get("provenance", "unavailable"),
                "nvme": nvme.get("provenance", "unavailable"),
                "tbw": tbw_prov,
            },
            "session_alloc": alloc,
        }

    def _default_core_parameters(self) -> Optional[dict[str, Any]]:
        """Return `{"steering_scale": 0.0}` only when supported by the loaded Helios model core."""
        if self._core_parameters_meta is None:
            if any(tag in (self._last_model_id or "").lower() for tag in ("inkling", "gemma", "olmicro")):
                return None
            return {"steering_scale": 0.0}
        if "steering_scale" in self._core_parameters_meta:
            return {"steering_scale": 0.0}
        return None

    def look_for_old_bricks(self) -> None:
        """After a restart: what the server still holds is used again. The handle of a brick names its text, what stands in
        front of it, the model and the system prompt, so the same handle is the same brick."""
        inventory = self.list_engine_bricks()
        rows = inventory.get("data", inventory).get("bricks")
        found = {
            str(row.get("brick_id")): row for row in rows
            if isinstance(row, dict) and row.get("tier", "vram") == "vram" and _size_of(row)[0] > 0 and not row.get("state_stripped")
        } if isinstance(rows, list) else {}
        with self._cache_lock:
            self._found = found
        if isinstance(rows, list):
            self._ask_behind(it_works=True)

    def begin_plan(self) -> _ReaderPlan:
        """Check the remote registry before reusing any locally cached handles, or those that an earlier Studio left."""
        with self._reader_lock:
            with self._cache_lock:
                known, found = set(self._id_to_key), bool(self._found)
            plan = _ReaderPlan(self)
            known.update(self._pinned())
            known.update(self._reloaded, self._away)
            says: list[dict[str, Any]] = []
            if known or found:
                inventory = self.list_engine_bricks()
                if inventory.get("status") == 503:  # a busy server is slow to answer: asked once more, with time, before the answer is given up
                    code, said = self._get_json("/v1/kv/bricks", timeout=30)
                    inventory = {"status": code, "data": said}
                rows = inventory.get("data", inventory).get("bricks")
                if isinstance(rows, list):
                    plan.resident = {row["brick_id"] for row in rows}
                    says = [row for row in rows if isinstance(row.get("front_kept"), bool) and isinstance(row.get("end_kept"), bool)]
                    self._ask_behind(it_works=True)
                    self._left_there &= plan.resident
                    for row in rows:  # another KVDeck may have moved it, and called it back without its state
                        if row["brick_id"] in known - self._away.keys() and (row.get("tier", "vram") != "vram" or row.get("state_stripped")):
                            self._away[row["brick_id"]] = {**row, "unfit": bool(row.get("state_stripped"))}
                    missing = known - plan.resident
                    if missing:
                        self.invalidate_cache_ids(list(missing))
                        self._behind, self._behind_tries = self._behind or None, 0  # perhaps it was started again, and is a newer one
                    here = {row["brick_id"] for row in rows if row.get("tier", "vram") == "vram"}
                    with self._cache_lock:
                        self._found = {h: row for h, row in self._found.items() if h in here}
                elif not known or inventory.get("status") == 404:
                    with self._cache_lock:
                        self._found = {}  # no list: then they are compiled
                else:
                    raise RuntimeError("Cannot validate the Helios brick registry")
            # Nothing of an earlier answer stays: it was true for that moment only
            self._kept_fronts = {_OWN_HASH.sub(r"\1", row["brick_id"]): row["front_kept"] for row in says}
            self._kept_ends = {row["brick_id"]: row["end_kept"] for row in says}
            self._plans.add(plan)
            return plan

    def _pinned(self) -> set[str]:
        return set().union(*self._readers.values(), *(plan.handles for plan in self._plans))

    def finish_plan(self, plan: _ReaderPlan, reader: Any, handles: Optional[list[str]]) -> None:
        """None aborts publication. An empty list releases this reader's last plan."""
        to_evict: list[str] = []
        with self._reader_lock:
            if handles is not None:
                hset = set(handles)
                self._readers[reader] = hset
                adopted = self._reloaded.intersection(hset)
                if adopted:
                    self._managed.update(adopted)
                    self._reloaded.difference_update(adopted)
            self._plans.remove(plan)
            to_evict = self._claim_unused_for_eviction()
        if to_evict:
            self._evict_handles(to_evict)

    def hold(self, reader: Any, handles: Collection[str], instead_of: Collection[str] = ()) -> None:
        """Keep bricks that this reader has not joined yet. Its next published plan decides about them."""
        with self._reader_lock:
            self._readers[reader] = self._readers.get(reader, set()) - set(instead_of) | set(handles)

    def let_go(self, reader: Any, handles: Collection[str], for_room: bool = False) -> None:
        """This reader does not need these bricks any more. Those that nobody else holds leave the card.
        `for_room`: the card is full, so they leave it also if another KVDeck uses them."""
        with self._reader_lock:
            self._readers[reader] = self._readers.get(reader, set()) - set(handles)
            to_evict = self._claim_unused_for_eviction()
        if to_evict:
            self._evict_handles(to_evict, whoever=set(handles) if for_room else ())

    def drop_now(self, reader: Any, handles: Collection[str], but: Collection[str] = ()) -> None:
        """As `let_go`, also in the middle of a compile that needs the room, and for bricks that another program left (`reader`
        None). A request that has just looked one of them up is refused by the server, and joins again.
        `but`: others use these. They are let go here and stay there."""
        with self._reader_lock:
            if reader is not None:
                self._readers[reader] = self._readers.get(reader, set()) - set(handles)
            gone = sorted(set(handles) - self._pinned())
            self._managed.difference_update(gone)
            self._left_there.update(set(gone) & set(but))
        gone = [h for h in gone if h not in but]
        if gone:
            self._evict_handles(gone)

    def release_reader(self, reader: Any) -> None:
        to_evict: list[str] = []
        with self._reader_lock:
            if self._readers.pop(reader, None):
                self.registry_revision += 1
            to_evict = self._claim_unused_for_eviction()
        if to_evict:
            self._evict_handles(to_evict)

    def _claim_unused_for_eviction(self) -> list[str]:
        if self._active_extractions > 0:
            return []
        unused = (self._managed | self._left_there) - self._pinned()
        if not unused:
            return []
        self._managed.difference_update(unused)
        return sorted(unused)

    def _retire_unused(self) -> None:
        to_evict = self._claim_unused_for_eviction()
        if to_evict:
            self._evict_handles(to_evict)

    def reading_speed(self) -> float:
        """Tokens a second that this server has really read, 0.0 when that is not known yet.

        A short text or a queue makes a measurement slower, so the fastest of the last ones counts, and an answer that had to wait for
        others of ours does not count at all: after two times eight questions at once the last ones all had, and the speed looked three
        to five times too low, also to a question alone. What the server took from its
        cache is not in it. Under load it is the speed of the whole server and not the share of this KVDeck: the server's counter
        has what it reads for everybody. With eight questions at once it said 17,570, nearly as much as alone (20,400), while the
        first word with text came about 2.5 s later and not one (December 26, 1,448 answers).
        """
        return max(self._read_speeds, default=0.0)

    def _behind_seconds(self, text: str) -> float:
        """So long a storing behind pieces may take: as long as a question waits for room, and the time to read this text."""
        speed = self.reading_speed()
        return sum(BUSY_PAUSES) + len(text) / 3.8 / speed if speed else 180.0

    def _note_reading(self, tokens: float, seconds: float) -> None:
        if tokens > 0 and seconds > 0:
            self._read_speeds.append(tokens / seconds)

    @contextlib.contextmanager
    def _measured(self, text: str) -> Iterator[None]:
        """Around one compile. The answer of the server does not say how much of the text it had in its cache, its counter does. Asked
        at most once a minute, or for a longer text than that one: a project of short files has none that takes much longer than
        the rest of a request, and without any speed no text would ever go. Of 48 real decks 26 had no file of 8,000 characters.
        A short text says too little, never too much: 500 tokens about half of the real speed, 2,000 nearly all of it.
        If the server had nearly all of it, as after a project was opened again, that says nothing, and the next compile is asked."""
        now, before = time.monotonic(), None
        late = now - self._measured_at >= 60.0
        if self.measures and len(text) >= 2_000 and (late or len(text) > self._measured_length):
            with contextlib.suppress(Exception):
                before = self.metrics().get(READ_SO_FAR)
        t0 = time.perf_counter()
        yield
        if before is not None:
            seconds = time.perf_counter() - t0
            with contextlib.suppress(Exception):
                read = float(self.metrics()[READ_SO_FAR]) - float(before)
                if read >= LEAST_READ:
                    self._measured_at, self._measured_length = now, len(text)
                    self._note_reading(read, seconds)

    def stores_behind(self) -> bool:
        """Whether this server can store a brick behind stored pieces, as far as it is known by now. Nobody waits for the answer: it is asked
        for in the background, and only once the server has shown that it works."""
        self._behind_wanted = True
        self._ask_behind()
        return bool(self._behind)

    def _ask_behind(self, it_works: bool = False) -> None:
        """`it_works`: the server has just stored something or listed what it holds. A server that hangs, is just starting or sits behind a
        proxy that answers in its place may give no clear answer. Then it is asked again after the next such sign, three times at most."""
        with self._cache_lock:
            self._works = self._works or it_works
            if self._behind is not None or not (self._behind_wanted and self._works) or self._behind_tries >= 3:
                return
            if self._behind_asked is not None and self._behind_asked.is_alive():
                return
            self._works = False
            self._behind_tries += 1
            self._behind_asked = threading.Thread(target=self._ask_behind_now, name="can-you-store-behind", daemon=True)
            self._behind_asked.start()

    def _ask_behind_now(self) -> None:
        """A request that stores nothing on any server: one that can do it says that a brick cannot stand behind itself, and an older one,
        which overlooks the new field, that the text is missing."""
        name = make_delimited_brick_prefix("can_you_store_behind", ns=self.brick_ns)
        body = json.dumps({"brick_id": name, "behind_brick_ids": [name]}).encode()
        end, said, status = time.monotonic() + ASK_BEHIND_SECONDS, b"", 503
        try:
            try:
                answer = urllib.request.urlopen(urllib.request.Request(f"{self.base_url}/v1/kv/extract", body, {"Content-Type": "application/json"}), timeout=ASK_BEHIND_SECONDS)
            except urllib.error.HTTPError as e:
                answer = e
            with answer:
                while piece := answer.read1(65536):
                    said += piece
                    if time.monotonic() > end or len(said) > 65536:  # it sends signs of life without end
                        return
                status = int(answer.status or 503)
        except Exception:
            return
        if 400 <= status < 500:
            self._behind = b"behind itself" in said
        elif status < 400:  # not a server that we know
            self._behind = False
            self._post_once("/v1/kv/evict", {"brick_ids": [name], **ALSO_ON_DISK}, 10)

    def _front_name(self, front: str | LateText | JoinedFront) -> str:
        """The part of a handle that says what a brick was stored behind."""
        if isinstance(front, JoinedFront):
            return sha12(front.sha)
        name = self._late_sums.get(front.sha) if isinstance(front, LateText) else None
        if name is None:
            name = sha12(_sanitize_brick_body_text(str(front)))
            if isinstance(front, LateText):
                if len(self._late_sums) >= 8192:
                    self._late_sums.clear()
                self._late_sums[front.sha] = name
        return name

    def holds(self, brick_id: str, body_text: str, front: str | LateText | JoinedFront, system_prompt: str, model_id: str = "") -> bool:
        """Whether `extract_brick` would find this brick on the server."""
        model = sha12(model_id or self._last_model_id or "default")[:6]
        handle = (
            f"{make_delimited_brick_prefix(brick_id, ns=self.brick_ns)}{sha12(_sanitize_brick_body_text(body_text))}_{model}_"
            f"{self._front_name(front) if not isinstance(front, str) or front else 'root'}_{sha12(system_prompt or '')}"
        )
        with self._cache_lock:
            if (away := self._away.get(handle)) and (away.get("unfit") or away.get("stays")):
                return False  # it cannot be joined, and does not come back: it has to be stored again
            return handle in self._id_to_key or handle in self._found

    def still_there(self, handles: Iterable[str]) -> bool:
        """Whether all of these can be joined as they are. The join of the last question is used again only then: the server refuses every
        question that names another one, until the deck changes. However a file leaves the card, it is in `_away` (another KVDeck, a broken
        copy, a move whose answer was lost). One that is gone is not known any more: of two questions at once, the one with the older deck can
        end last, and it lets go of the files of the other."""
        with self._cache_lock:
            return all(h in self._id_to_key and h not in self._away for h in handles)

    def says_what_it_kept(self) -> bool:
        """Whether the server said, when it was last asked what it holds, which text it need not read again. Not every Flare does."""
        return bool(self._kept_fronts)

    def text_kept(self, brick_id: str, body_text: Optional[str], front: str | LateText | JoinedFront, system_prompt: str, model_id: str = "") -> Optional[bool]:
        """Whether the server can go on behind the text in front of a brick that it holds without reading any of that again, whatever the
        text of the brick was. With `body_text`: behind the text up to the end of this one. None: it says nothing of it.

        It was so when it was asked, before this deck was planned. If the text has gone since, the server reads it again: that takes
        longer, and nothing else is different."""
        model = sha12(model_id or self._last_model_id or "default")[:6]
        prefix, behind = make_delimited_brick_prefix(brick_id, ns=self.brick_ns), f"_{model}_{self._front_name(front)}_{sha12(system_prompt or '')}"
        if body_text is None:
            return self._kept_fronts.get(prefix + behind)
        return self._kept_ends.get(f"{prefix}{sha12(_sanitize_brick_body_text(body_text))}{behind}")

    def has_piece(self, brick_id: str, body_text: str, front: str | LateText | JoinedFront) -> bool:
        """Whether the server holds this text behind this front, for any model and system prompt (`extract_brick` gives the name).
        A coding agent has another prompt than the chat, and both share one record of fronts."""
        p_hash = self._front_name(front)
        start = f"{make_delimited_brick_prefix(brick_id, ns=self.brick_ns)}{sha12(_sanitize_brick_body_text(body_text))}_"
        behind = f"_{p_hash}_"
        with self._cache_lock:
            return any(h.startswith(start) and behind in h[len(start) - 1 :] for h in (*self._id_to_key, *self._found))

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str | LateText | JoinedFront] = None,
        model_id: str = "",
        before: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        behind = primer_text if isinstance(primer_text, JoinedFront) else None
        promoter_present = has_promoter_header(body_text)
        safe_body, neutralized_count = _sanitize_brick_body_text_with_count(body_text)
        late, p_hash = (primer_text, self._late_sums.get(primer_text.sha)) if isinstance(primer_text, LateText) else (None, None)

        def front() -> Optional[str]:
            text = primer_text if late is None else str(late)
            return _sanitize_brick_body_text(text) if text else text  # holds file text too

        if behind is not None:
            p_hash = self._front_name(behind)
        if p_hash is None:
            safe_front = front()
            p_hash = "root" if not safe_front else sha12(safe_front)
            if late is not None:
                if len(self._late_sums) >= 8192:
                    self._late_sums.clear()
                self._late_sums[late.sha] = p_hash
        eff_model = model_id or self._last_model_id or "default"
        m_hash = sha12(eff_model)[:6]
        b_hash = sha12(safe_body)
        s_tag = sha12(system_prompt or "")
        cache_key = (brick_id, b_hash, eff_model, p_hash, s_tag)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        helios_bid = f"{prefix}{b_hash}_{m_hash}_{p_hash}_{s_tag}"

        with self._cache_lock:
            cached = self._extracted_cache.get(cache_key)
            if cached and helios_bid not in self._away:
                return {**cached, "cached": True, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            key_lock = self._inflight_extract_locks.setdefault(cache_key, threading.Lock())

        def there() -> Optional[dict[str, Any]]:
            with self._cache_lock:
                cached = self._extracted_cache.get(cache_key)
            if cached and (helios_bid not in self._away or self._bring_back(helios_bid)):
                return {**cached, "cached": True, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            return None

        if before:
            with key_lock:
                if have := there():
                    return have
            before(brick_id)  # not under `key_lock`: it wants the kernel's lock, and who holds that (Undo) can be waiting here for the same brick
        with key_lock:
            if have := there():
                return have
            with self._cache_lock:
                old = self._found.pop(helios_bid, None)
                if old:
                    toks, pages = _size_of(old)
                    info = {
                        "helios_brick_id": helios_bid, "tokens": toks, "pages": pages or max(1, (toks + 63) // 64),
                        "tokens_provenance": "measured", "pages_provenance": "measured" if pages else "derived",
                        "extract_ms": 0.0, "wall_ms": 0.0, "body_sha": b_hash, "primer_sha": p_hash, "model_id": eff_model, "cached": False,
                    }
                    self._extracted_cache[cache_key] = info
                    self._id_to_key[helios_bid] = cache_key
                    return {**info, "cached": True, "found": True, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            payload: dict[str, Any] = {
                "brick_id": helios_bid,
                "body_text": safe_body,
                "chat_prefix_system": system_prompt,
            }
            cp = self._default_core_parameters()
            if cp is not None:
                payload["core_parameters"] = cp
            if behind is not None:
                if not behind.handles:
                    raise BehindRefused(brick_id, "a stored file in front is not there any more, or not as it was", behind.sha)
                # slot 0 is one of the pieces, and the opening of the chat is in it. Joined as for a question, which names no gamma either
                del payload["chat_prefix_system"]
                payload.update(behind_brick_ids=list(behind.handles), behind_compose_mode=behind.mode)
            elif safe_front := front() if late is None or p_hash != "root" else None:
                payload["primer_text"] = safe_front

            with self._cache_lock:
                self._under_way.add(helios_bid)
            try:
                with self._measured(safe_body):
                    # Joined pieces can need room for copies. The server waits for it as long as something runs that may give some back, which
                    # can be minutes. It ends that when nobody waits for its answer any more. Behind text no copy is needed
                    st, res = self._post("/v1/kv/extract", payload, timeout=180) if behind is None else self._post_once("/v1/kv/extract", payload, self._behind_seconds(safe_body))
            except ServerBusyError:
                self._under_way.discard(helios_bid)
                raise
            if st == 400 and "core_parameters" in payload and "not declared" in str(res):
                self._core_parameters_meta = {}
                payload.pop("core_parameters", None)
                st, res = self._post("/v1/kv/extract", payload, timeout=180) if behind is None else self._post_once("/v1/kv/extract", payload, self._behind_seconds(safe_body))
            if behind is not None:
                if st == 200 and not res.get("orig_pos_offset"):  # it did not look at the field, and stored the text behind nothing
                    self._behind = False
                    self._post_once("/v1/kv/evict", {"brick_ids": [helios_bid], **ALSO_ON_DISK}, 30)
                    st = 400
                if st != 200:  # also if no answer came: whatever goes wrong with pieces, behind text it may work
                    if st != 503 or says_no_room(st, str(res)):
                        self._under_way.discard(helios_bid)
                    raise BehindRefused(brick_id, f"{st}: {res}", behind.sha, says_no_room(st, str(res)), st == 503 and "timed out" in str(res))
            if st == 500 and "was not published in cache" in str(res):  # the server lost a race with other requests
                st, res = self._post("/v1/kv/extract", payload, timeout=180)
            if st == 500 and "published only" in str(res) and self._read_as_front(payload):
                st, res = self._post("/v1/kv/extract", payload, timeout=180)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if st not in (200, 503):  # 503: no answer came. What the server has begun to read it reads to the end; a storing that still waited for room has ended
                self._under_way.discard(helios_bid)
            if st != 200:
                raise RuntimeError(f"Helios /v1/kv/extract failed ({st}): {res}")

            self._ask_behind(it_works=True)
            # Read Helios's actual `n_tokens` and `n_pages` fields FIRST, with honest provenance!
            raw_toks = res.get("n_tokens")
            if raw_toks is None:
                raw_toks = res.get("body_tokens")
            if raw_toks is None:
                raw_toks = res.get("tokens")
            if raw_toks is not None and int(raw_toks) > 0:
                toks = int(raw_toks)
                tokens_prov = "measured"
            else:
                toks = max(64, int(len(safe_body) / 3.8))
                tokens_prov = "fallback"

            raw_pages = res.get("n_pages")
            if raw_pages is None:
                raw_pages = res.get("pages")
            if raw_pages is not None and int(raw_pages) > 0:
                pages = int(raw_pages)
                pages_prov = "measured"
            else:
                pages = max(1, (toks + 63) // 64)
                pages_prov = "derived"

            info = {
                "helios_brick_id": helios_bid,
                "tokens": toks,
                "pages": pages,
                "tokens_provenance": tokens_prov,
                "pages_provenance": pages_prov,
                "extract_ms": float(res.get("extract_ms", 0.0)),
                "wall_ms": wall_ms,
                "body_sha": b_hash,
                "primer_sha": p_hash,
                "model_id": eff_model,
                "cached": False,
            }
            with self._cache_lock:
                self._extracted_cache[cache_key] = info
                self._id_to_key[helios_bid] = cache_key
                self._away.pop(helios_bid, None)
                self._under_way.discard(helios_bid)
            self.brick_health_linter.record_extract(
                brick_id=brick_id,
                helios_brick_id=helios_bid,
                neutralized_special_token_count=neutralized_count,
                has_promoter_header=promoter_present,
                token_count=toks,
                page_count=pages,
            )
            return info

    def _read_as_front(self, payload: dict[str, Any]) -> bool:
        """Make the server read a text again that it has refused with "published only X of Y tokens".

        It then remembers the state one token behind the text, but not the one at its end. It goes on behind the end, finds
        no state there, and refuses at every try. As the front of another brick the text is read up to its end and that state
        is kept. The other brick is given back at once. Emptying the server's cache would help too, but it takes the
        beginnings of all conversations with it, also those of others who use the server.
        """
        helper = f"{payload['brick_id']}_again"
        front = (payload.get("primer_text") or "") + payload["body_text"]
        st, _ = self._post("/v1/kv/extract", {**payload, "brick_id": helper, "primer_text": front, "body_text": "again " * 80}, timeout=180)
        if st == 200:
            self._post("/v1/kv/evict", {"brick_ids": [helper], **ALSO_ON_DISK}, timeout=30)
        return st == 200

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """CoW replace: evict stale revisions for `brick_id` cleanly, then extract fresh revision."""
        t0 = time.perf_counter()
        self.evict_brick(brick_id)
        out = self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)
        return {**out, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3), "kind": "patch"}

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        *,
        keystone_balance: float = 1.0,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: float = 1.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        mount_body: dict[str, Any] = {
            "brick_ids": brick_ids,
            "compose_mode": compose_mode,
            "gamma": gamma,
        }
        if keystone_balance != 1.0:
            mount_body["keystone_balance"] = float(keystone_balance)
        if keystone_anchor_brick is not None:
            mount_body["keystone_anchor_brick"] = str(keystone_anchor_brick)
        if gdn_damping_gamma != 1.0:
            mount_body["gdn_damping_gamma"] = float(gdn_damping_gamma)
        cp = self._default_core_parameters()
        if cp is not None:
            mount_body["core_parameters"] = cp
        st, rm = self._post("/v1/kv/mount", mount_body, timeout=60)
        if st == 400 and "core_parameters" in mount_body and "not declared" in str(rm):
            self._core_parameters_meta = {}
            mount_body.pop("core_parameters", None)
            st, rm = self._post("/v1/kv/mount", mount_body, timeout=60)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if st != 200:
            raise RuntimeError(f"Helios /v1/kv/mount failed ({st}): {rm}")
        total_tokens = int(rm.get("total_tokens", 0))
        total_pages = int(rm["total_pages"]) if rm.get("total_pages") is not None else (
            max(1, (total_tokens + 63) // 64) if total_tokens > 0 else 0
        )
        shared_pages_reused = _coerce_nonneg_int(
            rm.get("shared_pages_reused")
            if rm.get("shared_pages_reused") is not None
            else (rm.get("reused_pages") if rm.get("reused_pages") is not None else rm.get("shared_pages")),
            0,
        )
        allocated_pages = _coerce_nonneg_int(
            rm.get("allocated_pages")
            if rm.get("allocated_pages") is not None
            else rm.get("new_pages"),
            0,
        )
        view_cache_hit = bool(
            rm.get("view_cache_hit")
            if rm.get("view_cache_hit") is not None
            else rm.get("cache_hit", False)
        )
        with self._cache_lock:
            self._last_alloc = {
                "tokens": total_tokens,
                "pages": total_pages,
                "brick_ids": list(brick_ids),
                "shared_pages_reused": shared_pages_reused,
                "allocated_pages": allocated_pages,
                "view_cache_hit": view_cache_hit,
            }
        out: dict[str, Any] = {
            "checkpoint_id": rm["checkpoint_id"],
            "compose_ms": float(rm.get("compose_ms", 0.0)),
            "wall_ms": wall_ms,
            "total_tokens": total_tokens,
            "total_pages": total_pages,
            "shared_pages_reused": shared_pages_reused,
            "allocated_pages": allocated_pages,
            "view_cache_hit": view_cache_hit,
            "io_mode": rm.get("io_mode") or "vram-cow",
        }
        # Forward optional Phase 0/1 KVB3 & waterfall breakdown fields when emitted by engine
        for src_key, dst_key in (
            ("bytes_moved", "bytes_moved"),
            ("bytes_transferred", "bytes_moved"),
            ("bytes", "bytes_moved"),
            ("read_ms", "read_ms"),
            ("verify_ms", "verify_ms"),
            ("upload_ms", "upload_ms"),
            ("kv_upload_ms", "upload_ms"),
            ("rope_shift_ms", "rope_shift_ms"),
            ("deltanet_ms", "deltanet_ms"),
            ("query_tail_ms", "query_tail_ms"),
            ("ttft_ms", "ttft_ms"),
            ("brick_format", "brick_format"),
            ("format", "brick_format"),
            ("crc_verified", "crc_verified"),
            ("crc_ok", "crc_verified"),
            ("identity_verified", "identity_verified"),
            ("identity_ok", "identity_verified"),
        ):
            if dst_key not in out and rm.get(src_key) is not None:
                out[dst_key] = rm.get(src_key)
        return out

    def reset_last_alloc(self) -> None:
        with self._cache_lock:
            self._last_alloc = {"tokens": 0, "pages": 0, "brick_ids": []}

    def invalidate_cache_ids(self, helios_ids: list[str], *, retired: bool = False) -> None:
        with self._reader_lock, self._cache_lock:
            if not retired:
                self.registry_revision += 1
            for hid in helios_ids:
                key = self._id_to_key.pop(hid, None)
                if key is not None:
                    self._extracted_cache.pop(key, None)
                    self._inflight_extract_locks.pop(key, None)
                self._managed.discard(hid)
                self._reloaded.discard(hid)
                self._away.pop(hid, None)

    def _evict_handles(self, handles: list[str], whoever: Collection[str] = ()) -> dict[str, Any]:
        """What another KVDeck of this person uses stays there (`others_need`), except `whoever`."""
        stay = self.others_need(set(handles) - set(whoever)) if self.others_need else set()
        with self._reader_lock:
            self._managed.difference_update(stay)
            self._left_there = self._left_there - set(handles) | stay
        handles = [h for h in handles if h not in stay]
        if stay and not handles:
            return {"ok": True, "status": 200, "evicted": 0}
        # Only exact IDs are safe. Prefixes also match siblings such as api_helpers.
        expected_pages = 0
        was: dict[str, Any] = {}
        with self._cache_lock:
            for hid in handles:
                key = self._id_to_key.get(hid)
                if key is not None:
                    cached = was[hid] = self._extracted_cache.get(key)
                    if cached is not None:
                        expected_pages += _coerce_nonneg_int(cached.get("pages"), 0)
        before = self.metrics()
        with self._cache_lock:  # until the server has said how it went, none of them counts as loaded
            unsure = {hid: self._away.get(hid) for hid in handles if hid in self._id_to_key}
            self._away.update(dict.fromkeys(unsure, {"unfit": True}))
        with self._cache_lock:
            for h in handles:
                self._found.pop(h, None)
        st, res = self._post("/v1/kv/evict", {"brick_ids": handles, **ALSO_ON_DISK}, timeout=30)
        if st == 200:
            with self._cache_lock:  # another join may have stored one of them again meanwhile. That one is there, and has to be known, or nobody ever takes it off
                again = {h for h in handles if (key := self._id_to_key.get(h)) and self._extracted_cache.get(key) is not was.get(h)}
            self.invalidate_cache_ids([h for h in handles if h not in again], retired=True)
        else:  # nobody reads them any more, so the next join asks for it again. Else what was hidden just then would stay there after the end of KVDeck too
            with self._reader_lock:
                self._managed.update(unsure)
        if st != 200 and st < 500:  # it has refused, and they are as they were
            with self._cache_lock:
                for hid, was in unsure.items():
                    self._away.pop(hid, None)
                    if was is not None:
                        self._away[hid] = was
        after = self.metrics()
        leaked_pages = 0
        if isinstance(res, dict) and res.get("leaked_pages") is not None:
            leaked_pages = _coerce_nonneg_int(res.get("leaked_pages"), 0)
        elif (
            "flare_cached_kv_pages" in before
            and "flare_cached_kv_pages" in after
            and expected_pages > 0
        ):
            before_pages = _coerce_nonneg_int(before.get("flare_cached_kv_pages"), 0)
            after_pages = _coerce_nonneg_int(after.get("flare_cached_kv_pages"), 0)
            if before_pages > 0:
                freed_pages = max(0, before_pages - after_pages)
                leaked_pages = max(0, expected_pages - freed_pages)
        self.brick_health_linter.record_evict(
            helios_brick_ids=handles,
            leaked_pages=leaked_pages,
        )
        return {
            "ok": st == 200, "status": st,
            "evicted": int(res.get("evicted", 0)) if isinstance(res, dict) else 0,
            "remaining": int(res.get("remaining", 0)) if isinstance(res, dict) else 0,
            "delta_free_snapshots": after.get("flare_free_snapshots", 0) - before.get("flare_free_snapshots", 0),
            "delta_cached_checkpoints": after.get("flare_cached_checkpoints", 0) - before.get("flare_cached_checkpoints", 0),
            "delta_cached_kv_pages": after.get("flare_cached_kv_pages", 0) - before.get("flare_cached_kv_pages", 0),
            "post_evict_leaked_pages": leaked_pages,
        }

    def evict_brick(self, brick_id: str, *, exact: bool = False, for_room: bool = False) -> dict[str, Any]:
        raw_id = str(brick_id or "").strip()
        with self._reader_lock:
            with self._cache_lock:
                is_handle = exact or raw_id in self._id_to_key or raw_id in self._reloaded
                ids = {raw_id} if is_handle else {
                    hid for hid, key in self._id_to_key.items() if key[0] == raw_id
                }
            eligible = ids - self._pinned()
            deferred = len(ids - eligible)
            if eligible:
                self._managed.difference_update(eligible)
            targets = sorted(eligible)
        result = self._evict_handles(targets, whoever=targets if for_room else ()) if targets else {
            "ok": True, "status": 200, "evicted": 0,
        }
        return {**result, "prefix": raw_id if is_handle else make_delimited_brick_prefix(
            raw_id, ns=self.brick_ns), "exact": is_handle, "deferred": deferred}

    def evict_exact_handle(self, handle: str, for_room: bool = False) -> dict[str, Any]:
        return self.evict_brick(handle, exact=True, for_room=for_room)

    def build_completion_payload(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        monitor_entropy: Optional[bool] = None,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
        quick: bool = False,
    ) -> dict[str, Any]:
        eff_max = enforce_thinking_max_tokens(max_tokens)
        eff_dpo = validate_dpo_scale(dpo_scale) if dpo_scale is not None else self.dpo_scale
        raw_profile = loop_detector_profile if loop_detector_profile is not None else self.loop_detector_profile
        eff_profile = validate_loop_detector_profile(raw_profile)
        if eff_profile == "auto":
            eff_profile = "python"
        wire_profile = helios_loop_breaker_profile(eff_profile)
        raw_mode = loop_breaker_mode if loop_breaker_mode is not None else self.loop_breaker_mode
        eff_mode = validate_loop_breaker_mode(raw_mode)
        wire_mode = helios_loop_breaker_mode(eff_mode)
        eff_entropy = self.monitor_entropy if monitor_entropy is None else bool(monitor_entropy)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "loop_breaker_mode": wire_mode,
            "include_loop_telemetry": eff_mode != "off",
            "loop_breaker_profile": wire_profile,
            "loop_detector_profile": eff_profile,
            "monitor_entropy": eff_entropy,
            "max_tokens": eff_max,
            **sampling_for(model_id, DIRECT if quick else CODING if tools else THINKING, own_sampling),
            "stream": True,
            "stream_options": {"include_usage": True},
            **(least_thinking(model_id) if quick else {}),
        }
        if eff_entropy:
            payload["logprobs"] = True
            payload["top_logprobs"] = 20
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        cp = self._default_core_parameters()
        if cp is not None:
            payload["core_parameters"] = cp
        if self._supports_live_dpo_scale and (self._dpo_scale_configured or dpo_scale is not None):
            payload["dpo_scale"] = eff_dpo
        # Wave U6.3: prefer atomic pinned ephemeral inline view (`kvlink_brick_ids`) over unpinned
        # `/v1/kv/mount` synthetic checkpoints (`kvlink_checkpoint_id`) to eliminate page leaks & races.
        if brick_ids:
            ids_str = [str(bid) for bid in brick_ids]
            eff_compose = select_compose_mode_for_k(len(ids_str), requested=compose_mode, is_gdn=True, native_kv_bricks=True)
            payload["kvlink_brick_ids"] = ids_str
            payload["kvlink_compose_mode"] = eff_compose
            payload["kvlink_tail_only"] = bool(tail_only)
        elif checkpoint_id:
            payload["kvlink_checkpoint_id"] = checkpoint_id
            payload["kvlink_tail_only"] = bool(tail_only)
        return payload

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        timeout_s: float = 600.0,
        line: Any = None,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
        kept_at: Sequence[int] = (),
        quick: bool = False,
        over: Optional[Callable[[], bool]] = None,
    ) -> Iterator[dict[str, Any]]:
        """`line` opens the connection instead (`second_reader.SecondReader`): asked once, and it can be ended from outside.
        `over`: whether the time of the one who asks is over. Flare's empty lines keep a silent connection alive, so `timeout_s` does not end it.
        `kept_at`: places in the message behind stored files where the server should keep its reading (see `kept_start`).
        `quick`: a small question of KVDeck's own, with as little thinking as the model can."""
        payload = self.build_completion_payload(
            model_id=model_id,
            messages=messages,
            checkpoint_id=checkpoint_id,
            tail_only=tail_only,
            max_tokens=max_tokens,
            dpo_scale=dpo_scale,
            loop_detector_profile=loop_detector_profile,
            loop_breaker_mode=loop_breaker_mode,
            brick_ids=brick_ids,
            compose_mode=compose_mode,
            tools=tools,
            own_sampling=own_sampling,
            quick=quick,
        )
        text = kept_start.one_message(messages) if kept_at and brick_ids and tail_only else None
        if text and (places := self._tokens_before(text, kept_at)) and places[-1] >= kept_start.WORTH_KEEPING:
            payload["message_boundaries"], payload["force_boundary_snapshots"] = places, True
        name = payload["kvlink_agent_id"] = f"kvdeck-{uuid.uuid4().hex[:12]}"  # others may be answered there too
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        read_alone = False
        h_buf: list[float] = []
        last_h20: Optional[float] = None
        usage: dict[str, Any] = {}
        think_toks = 0
        content_chunks = 0
        finish_reason: Optional[str] = None
        last_loop_ev: Optional[dict[str, Any]] = None
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        refused: Optional[str] = None  # what was wrong with a tool call of the model
        repeated = False

        with self._running(name), (line.connect if line else self._open_stream)(req, float(timeout_s)) as resp:
            note_raised_zero(self, resp, payload)
            told = ChatStream(resp, None if line else lambda: self._open_stream(req, float(timeout_s)), says_quiet=True)
            stood, not_before, others = 0, 0.0, 0
            for ev in told:
                if ev is QUIET:
                    if over is not None and over():
                        raise TimeoutError(SILENT)
                    if first_t is None and self._waits_in_vain():  # looked at before the others go on: they would be answered, and it would wait again
                        self.one_reads.refused()
                        raise ServerBusyError()  # as if it had been refused: files leave, and it is asked again
                    self.one_reads.goes_slowly()
                    if (now := time.monotonic()) < not_before:
                        continue  # perhaps written while room was being made, so it says nothing about the time after
                    if others != self._stood_until_now:
                        stood, others = 0, self._stood_until_now
                    news = self._stands(name, stood + 1)
                    not_before = 2 * time.monotonic() - now  # as long again as that took
                    stood = 0 if news is None else stood + 1
                    if news:
                        yield {"type": "told"}
                    continue
                if stood:
                    stood = 0
                    with self._cache_lock:
                        self._stands_no_more(name)
                refused = refused or refused_call(ev)
                if ev.get("usage"):
                    usage = ev["usage"]

                loop_ev = extract_loop_telemetry_event(ev)
                if loop_ev is not None:
                    if loop_ev.get("h_top20") is None and last_h20 is not None:
                        loop_ev["h_top20"] = last_h20
                    elif loop_ev.get("h_top20") is not None:
                        last_h20 = float(loop_ev["h_top20"])
                    last_loop_ev = loop_ev
                    yield loop_ev
                    if loop_ev["triggered"] and not repeated and payload["loop_breaker_mode"] != "off":  # the last chunk says it again
                        repeated = True
                        yield {"type": "repeated", "text": repeated_text(loop_ev["reasoning_tokens"])}

                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

                lp_block = ch.get("logprobs")
                if lp_block and lp_block.get("content"):
                    for item in lp_block["content"]:
                        h_buf.append(compute_h_top20(item))
                        if len(h_buf) >= 16:
                            mean_h = round(sum(h_buf) / len(h_buf), 4)
                            h_buf.clear()
                            last_h20 = mean_h
                            yield {"type": "entropy", "h20": mean_h, "h_top20": mean_h}

                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc:
                    if first_t is None:
                        first_t = time.perf_counter()
                        read_alone = self._has_first_word(name)
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    think_toks += 1
                    yield {"type": "think", "delta": rc, "tokens": think_toks}
                if ct:
                    if first_t is None:
                        first_t = time.perf_counter()
                        read_alone = self._has_first_word(name)
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    content_chunks += 1
                    yield {"type": "content", "delta": ct, **({"quoted": delta["quoted"]} if delta.get("quoted") else {})}
                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    if first_t is None:
                        first_t = time.perf_counter()
                        read_alone = self._has_first_word(name)
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    idx = int(tc_delta.get("index") or 0)
                    slot = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments_raw": ""})
                    if tc_delta.get("id"):
                        slot["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments_raw"] += str(fn["arguments"])

        if refused is None:
            if brick_ids and told.refused_for_room():  # files can make room
                raise ServerBusyError()
            told.must_be_whole(who_answers(OPENAI, self.base_url))
        if tool_calls_acc and refused is None:  # nothing of a reply with a broken call runs
            parsed_tcs: list[dict[str, Any]] = []
            for idx in sorted(tool_calls_acc):
                slot = tool_calls_acc[idx]
                raw_args = slot.get("arguments_raw") or "{}"
                try:
                    args_obj = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_obj = {"_raw_arguments": raw_args}
                if slot.get("name"):
                    parsed_tcs.append({
                        "id": slot.get("id") or f"tc_{idx}",
                        "name": slot["name"].strip(),
                        "arguments": args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                    })
            if parsed_tcs:
                yield {"type": "tool_calls", "tool_calls": parsed_tcs}

        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        comp_toks = int(usage.get("completion_tokens") or (think_toks + content_chunks))
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        if first_t and read_alone and (kept := extract_cached_tokens(usage)) is not None:
            self._note_reading(prompt_toks - kept, first_t - t0)
        total_ms = round((t_end - t0) * 1000.0, 2)
        decode_tps = round(comp_toks / gen_s, 1)
        done_ev: dict[str, Any] = {
            "cached_tokens": extract_cached_tokens(usage),
            "type": "done",
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "total_ms": total_ms,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "think_tokens": think_toks,
            "decode_tps": decode_tps,
            "tok_per_s": decode_tps,
            "finish_reason": finish_reason or "stop",
            "cutoff": finish_reason == "length",
            "max_tokens": payload["max_tokens"],
            "dpo_scale": payload.get("dpo_scale", self.dpo_scale),
            "dpo_scale_applied": bool("dpo_scale" in payload),
            "dpo_scale_mode": self._dpo_scale_mode,
            "loop_breaker_mode": payload.get("loop_breaker_mode", self.loop_breaker_mode),
            "h_top20": last_h20,
        }
        if last_loop_ev is not None:
            loop_meta = {k: v for k, v in last_loop_ev.items() if k != "type"}
            done_ev["kvlink_loop"] = loop_meta
            done_ev["p_loop"] = last_loop_ev.get("p_loop")
            done_ev["nudge_close_think"] = last_loop_ev.get("nudge_close_think")
            done_ev["wait_governor_applied"] = int(last_loop_ev.get("wait_governor_applied") or 0)
            done_ev["wait_governor_spared_high_conf"] = int(last_loop_ev.get("wait_governor_spared_high_conf") or 0)
            done_ev["phase1_nov8_hits"] = int(last_loop_ev.get("phase1_nov8_hits") or 0)
            done_ev["phase1_nov8_window"] = int(last_loop_ev.get("phase1_nov8_window") or 12)
            done_ev["loop_hits"] = int(last_loop_ev.get("loop_hits") or 0)
            if last_loop_ev.get("h_top20") is not None:
                done_ev["h_top20"] = last_loop_ev.get("h_top20")
        if refused is not None:
            done_ev["refused_call"] = refused
        yield done_ev


def _named(tokens_in: int, from_cache: int, tokens_out: int) -> dict[str, Any]:
    """What a service itself says that it has counted, all input together; nothing if it names no numbers.

    The names of the fields, read on December 24, 2026: https://platform.claude.com/docs/en/build-with-claude/context-windows (three
    parts of the input), https://aistudio.google.com/api-reference/generate-content (the prompt includes what was cached; thinking
    apart) and https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create."""
    return {"named_usage": {"in": tokens_in, "from_cache": from_cache, "out": tokens_out}} if tokens_in else {}


# Servers, as they call themselves in `/v1/models`, that still have a conversation ready after another question came in between.
# Ollama keeps one text for each place that it answers at, and has one place unless it is told otherwise.
_LLAMA_SERVER = ("llamacpp", "llama.cpp", "llama-server")  # how llama.cpp's server calls itself in its list
_KEEP_OTHER_PROMPTS = ("sglang", "vllm", "llamacpp")
# Servers that hand the thinking of an earlier message to the model's template, and the name of its field there. Read on December 30, 2026 in their
# sources: vLLM entrypoints/openai/chat_completion/protocol.py (it renames `reasoning_content` to `reasoning` by itself), SGLang parser/jinja_template_utils.py,
# llama.cpp common/chat.cpp, Ollama openai/openai.go. Any other server is not sent any: some refuse a field that they do not know.
_TAKE_THINKING = {"vllm": "reasoning_content", "sglang": "reasoning_content", **dict.fromkeys(_LLAMA_SERVER, "reasoning_content"), "library": "reasoning"}  # "library": Ollama


class Place(NamedTuple):
    """One of the places at which llama.cpp's server answers (`/slots`)."""

    at_work: bool
    tokens: Optional[int]  # of the text that it was asked, and how many of them it had ready. None: it does not say
    found: Optional[int]


def _beginning(messages: list[dict[str, Any]], letters: int) -> Optional[list[dict[str, Any]]]:
    """The first so many letters of a request, cut in a message of the person: after one of the model some servers want nothing cut. None: that is all of it."""
    for i, m in enumerate(messages):
        said = str(m.get("content") or "")
        if m.get("role") == "user" and len(said) > letters:
            return [*messages[:i], {**m, "content": said[: max(1, letters)]}]
        letters = max(0, letters - len(said))
    return None


class OpenAIFallbackAdapter:
    """Standard OpenAI-compatible prompt-assembly adapter with delimited `sl_{brick_id}_` keys."""

    name: str = "openai_fallback"
    address_found: bool = False  # KVDeck took this address itself (a default, or a search); no person has named it
    address_by_variable: bool = False  # OPENAI_BASE_URL decided it
    keeps_other_prompts: bool = False  # known once the server has listed its models
    looks_only_at_the_question: bool = False  # it takes a question that leaves no room for the answer, and ends the answer when it is full
    thinking_field: str = ""  # of an earlier message (`_TAKE_THINKING`). Known once the server has listed its models
    _service: str = OPENAI  # whose words and address count when it refuses

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str = "",
        default_model: str = "qwen4-thinking",
        brick_ns: str = "sl",
        dpo_scale: float = DEFAULT_DPO_SCALE,
        loop_breaker_mode: str = DEFAULT_LOOP_BREAKER_MODE,
        provider: str = "openai",
        supports_prefix_cache_control: Optional[bool] = None,
        is_thinking_model: bool = True,
        max_model_len: Optional[int] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.default_model = default_model
        self.brick_ns = brick_ns
        self.provider = str(provider or "openai").strip().lower()
        self._supports_prefix_cache_control = (
            bool(supports_prefix_cache_control)
            if supports_prefix_cache_control is not None
            else (self.provider in ("anthropic", "claude", "openai", "gemini"))
        )
        self.is_thinking_model = bool(is_thinking_model)
        self._max_model_len: Optional[int] = int(max_model_len) if max_model_len and int(max_model_len) > 0 else None
        self._max_model_len_probed: bool = self._max_model_len is not None
        self._sizes: Optional[dict[str, Optional[int]]] = None  # of each model that the server lists, None where it says nothing
        self._refused_at: dict[str, tuple[Optional[int], int]] = {}  # model -> the size in the list, and the one that a refusal named
        self.dpo_scale = validate_dpo_scale(dpo_scale)
        self._refused_sampling: dict[str, tuple[str, ...]] = {}
        self.raised_zero: set[str] = set()  # models for which the server said it did not take a temperature of 0 as it is
        self.loop_detector_profile: str = "python"
        self.loop_breaker_mode: str = validate_loop_breaker_mode(loop_breaker_mode)
        self._lock = threading.Lock()
        self._bricks: dict[str, dict[str, Any]] = {}
        self._checkpoints: dict[str, list[str]] = {}
        self._tbw_tracker = _RollingTBWTracker(cap_bytes=DEFAULT_TBW_24H_CAP_BYTES)
        self._openai_limits = OutputLimits(OPENAI)  # for OpenAI's official address only

    def takes_thinking(self, model: str) -> bool:
        """Whether the model gets the thinking of its earlier messages here (`thoughts`)."""
        if self._sizes is None:
            self.health()
        return bool(self.thinking_field)

    def goes_on_at(self, before: "OpenAIFallbackAdapter") -> None:
        """Another model at the same address: what is known about that address stays."""
        self.provider, self.is_thinking_model = before.provider, before.is_thinking_model
        self._supports_prefix_cache_control = before._supports_prefix_cache_control
        self.address_found, self.address_by_variable = before.address_found, before.address_by_variable

    def _open(self, req: urllib.request.Request, timeout: float) -> Any:
        """A server may send a request on, but the key goes to no other server than the one that was named for it."""
        if not self.api_key:
            return stopping.urlopen(req, timeout)
        try:
            return open_here(req, timeout, same_server=True)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise CloudRefusal(self._service, self.default_model, exc, exc.read(), address=self.base_url, key=self.api_key) from None
            raise

    def set_loop_detector_profile(self, profile: str) -> dict[str, Any]:
        val = validate_loop_detector_profile(profile)
        self.loop_detector_profile = "python" if val == "auto" else val
        return {"loop_detector_profile": self.loop_detector_profile}

    def set_loop_breaker_mode(self, mode: str) -> dict[str, Any]:
        self.loop_breaker_mode = validate_loop_breaker_mode(mode)
        return {"loop_breaker_mode": self.loop_breaker_mode}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        self.dpo_scale = validate_dpo_scale(scale)
        return {
            "dpo_scale": self.dpo_scale,
            "supports_live_dpo_scale": True,
            "mode": "live",
            "note": "OpenAI / llama-server compatible live scale",
        }

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.TEXT_API,
            adapter_name=self.name,
            native_kv_bricks=False,
            supports_kv_offload=False,
            supports_cuda_gdn_ortho=False,
            supports_inline_brick_ids=False,
            supports_prefix_cache_control=self._supports_prefix_cache_control,
            supports_native_tool_calls=True,
            supports_oracle_escalation=False,
            is_thinking_model=self.is_thinking_model,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
            kv_page_tokens=64,
            max_parallel_lanes=1,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "tier": BackendTier.TEXT_API.value,
            "provider": self.provider,
            "native_kv_bricks": False,
            "rope_remount": False,
            "shared_vram_fork": False,
            "physical_vram_map": False,
            "kv_page_tokens": 64,
            "default_max_tokens": DEFAULT_THINKING_MAX_TOKENS,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "supports_prefix_cache_control": self._supports_prefix_cache_control,
            "supports_native_tool_calls": True,
            "is_thinking_model": self.is_thinking_model,
            "supports_kv_bricks_list": False,
            "supports_kv_offload": False,
            "supports_sigkv": False,
            "ram_warm_supported": False,
            "nvme_cold_supported": False,
            "supports_loop_telemetry": False,
            "loop_breaker_mode": self.loop_breaker_mode,
            "supports_live_dpo_scale": True,
            "dpo_scale": self.dpo_scale,
            "dpo_scale_mode": "live",
            "dpo_scale_note": "OpenAI / llama-server compatible",
        }

    def list_engine_bricks(self) -> dict[str, Any]:
        return {
            "supported": False,
            "status": 404,
            "reason": "OpenAI fallback adapter uses prompt assembly (no native KV arena)",
        }

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        tgt = str(target or "ram").strip().lower()
        if tgt == "nvme" and not immutable:
            raise ValueError("NVMe offload strictly requires immutable=True")
        return {
            "ok": False,
            "status": 404,
            "supported": False,
            "error": "Offload requires native Helios M2 KV backend",
        }

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        return {
            "ok": False,
            "status": 404,
            "supported": False,
            "error": "Reload requires native Helios M2 KV backend",
        }

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "status": 501,
            "supported": False,
            "error": "KVB3 binary registration requires Helios P0-3 or kvlink-daemon",
        }

    def list_active_slots(self) -> dict[str, Any]:
        return {
            "ok": True,
            "supported": False,
            "status": 404,
            "active": [],
            "reason": "OpenAI fallback adapter does not support Helios SIGKV live decoding slots",
            "error": None,
        }

    def hotswap_slot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "ok": False,
            "supported": False,
            "status": 404,
            "results": [],
            "total_ms": 0.0,
            "error": "SIGKV mid-decode hot-swap requires live Helios backend",
        }

    def health(self) -> dict[str, Any]:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            req = urllib.request.Request(f"{self.base_url}/v1/models", headers=headers)
            with self._open(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self._note_sizes(data)
                mid = self.default_model if self.default_model in self._sizes else next(iter(self._sizes), "") or self.default_model
                if self._sizes.get(mid):
                    self._max_model_len, self._max_model_len_probed = self._sizes[mid], True
                return {
                    "live": True,
                    "adapter": self.name,
                    "model_id": mid,
                    "endpoint": self.base_url,
                    "max_model_len": self._max_model_len,
                    "capabilities": self.capabilities(),
                    "gpu_metrics": {},
                }
        except Exception as e:
            if isinstance(getattr(e, "reason", None), ConnectionRefusedError):
                self._refused_at.clear()  # it has ended; the next one there may take another length
            return {
                "live": False,
                "adapter": self.name,
                "model_id": self.default_model,
                "endpoint": self.base_url,
                "max_model_len": self._max_model_len,
                "capabilities": self.capabilities(),
                "error": str(e),
                "gpu_metrics": {},
            }

    def vram_map(self) -> dict[str, Any]:
        with self._lock:
            total_toks = sum(b["tokens"] for b in self._bricks.values())
            total_pages = sum(b["pages"] for b in self._bricks.values())
        host_ram = _read_host_meminfo()
        nvme = _read_nvme_disk_usage(DEFAULT_NVME_ROOT, fallback_root=Path.cwd())
        nvme["tbw_24h_bytes"] = self._tbw_tracker.total_24h_bytes()
        nvme["tbw_24h_gb"] = round(nvme["tbw_24h_bytes"] / (1024.0 ** 3), 3)
        nvme["tbw_24h_cap_bytes"] = self._tbw_tracker.cap_bytes
        nvme["tbw_24h_cap_gb"] = round(self._tbw_tracker.cap_bytes / (1024.0 ** 3), 1)
        nvme["tbw_provenance"] = "derived"
        nvme["immutable_only_policy"] = True
        return {
            "adapter": self.name,
            "gpu": {"name": "OpenAI Fallback (Prompt Assembly)", "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable"},
            "weights_resident_mib": None,
            "engram_ram_mib": None,
            "runtime_graphs_mib": None,
            "runtime_unaccounted_mib": None,
            "kv_arena_mib": None,
            "active_mounted_bus_mib": round((total_pages * KV_BYTES_PER_PAGE) / (1024.0 * 1024.0), 1),
            "cached_kv_mib": None,
            "snapshot_backing_mib": None,
            "active_inflight_mib": None,
            "free_kv_mib": None,
            "kv_bytes_per_page": KV_BYTES_PER_PAGE,
            "kv_page_tokens": 64,
            "total_kv_pages": None,
            "free_kv_pages": None,
            "cached_kv_pages": total_pages,
            "snapshot_backing_pages": None,
            "active_inflight_pages": None,
            "snapshot_capacity": None,
            "free_snapshots": None,
            "snapshot_slots": {"free": None, "capacity": None, "used": None, "provenance": "unavailable"},
            "cached_checkpoints": len(self._checkpoints),
            "active_requests": 0,
            "free_request_slots": None,
            "host_cache_mib": None,
            "host_ram": host_ram,
            "helios_cgroup": {"pid": None, "cgroup_path": None, "used_mib": None, "cap_mib": None, "swap_cap_bytes": None, "provenance": "unavailable"},
            "nvme": nvme,
            "offload_capabilities": {
                "ram_warm_supported": False,
                "nvme_cold_supported": False,
                "supports_kv_bricks_list": False,
                "supports_kv_offload": False,
                "reason": "OpenAI fallback adapter does not manage physical KV pages",
            },
            "segments": {"gpu_bar": [], "host_ram_bar": []},
            "provenance": {
                "gpu": "unavailable",
                "weights": "unavailable",
                "arena": "unavailable",
                "snapshot_slots": "unavailable",
                "host_ram": host_ram.get("provenance", "unavailable"),
                "helios_cgroup": "unavailable",
                "nvme": nvme.get("provenance", "unavailable"),
                "tbw": "derived",
            },
            "session_alloc": {"tokens": total_toks, "pages": total_pages},
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        eff_model = model_id or self.default_model
        b_hash = sha12(body_text)
        m_hash = sha12(eff_model)[:6]
        p_hash = "root" if not primer_text else sha12(primer_text)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        hid = f"{prefix}{b_hash}_{m_hash}_{p_hash}"
        toks = max(64, (len(body_text) + 3) // 4)
        pages = max(1, (toks + 63) // 64)
        with self._lock:
            was_cached = hid in self._bricks
            self._bricks[hid] = {
                "helios_brick_id": hid,
                "tokens": toks,
                "pages": pages,
                "tokens_provenance": "fallback",
                "pages_provenance": "derived",
                "extract_ms": 0.1,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "body_sha": b_hash,
                "primer_sha": p_hash,
                "model_id": eff_model,
                "cached": was_cached,
                "body_text": body_text,
                "system_prompt": system_prompt,
            }
            out = {k: v for k, v in self._bricks[hid].items() if k not in ("body_text", "system_prompt")}
        return out

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.evict_brick(brick_id)
        out = self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)
        return {**out, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3), "kind": "patch"}

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ckpt = f"oai_ckpt_{sha12('|'.join(brick_ids))}"
        with self._lock:
            self._checkpoints[ckpt] = list(brick_ids)
            total_toks = sum(self._bricks[bid]["tokens"] for bid in brick_ids if bid in self._bricks)
        total_pages = max(1, (total_toks + 63) // 64) if total_tokens_pos(total_toks) else 0
        return {
            "checkpoint_id": ckpt,
            "compose_ms": 0.05,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "total_tokens": total_tokens_val(total_toks),
            "total_pages": total_pages,
            "shared_pages_reused": 0,
            "allocated_pages": 0,
            "view_cache_hit": False,
            "io_mode": "text-replay",
        }

    def evict_brick(self, brick_id: str, *, exact: bool = False) -> dict[str, Any]:
        raw_id = str(brick_id or "").strip()
        with self._lock:
            is_exact = bool(
                exact
                or raw_id in self._bricks
                or (raw_id.startswith(f"{self.brick_ns}_") and not raw_id.endswith("_") and "_" in raw_id[len(self.brick_ns) + 1 :])
            )
            if is_exact:
                keys = [raw_id] if raw_id in self._bricks else []
                for k in keys:
                    self._bricks.pop(k, None)
                evict_key = raw_id
            else:
                full_prefix = make_delimited_brick_prefix(raw_id, ns=self.brick_ns)
                keys = [k for k in self._bricks if k.startswith(full_prefix)]
                for k in keys:
                    self._bricks.pop(k, None)
                evict_key = full_prefix
            rem = len(self._bricks)
        return {"ok": True, "status": 200, "prefix": evict_key, "exact": is_exact, "evicted": len(keys), "remaining": rem}

    def evict_exact_handle(self, handle: str) -> dict[str, Any]:
        return self.evict_brick(handle, exact=True)

    def build_completion_payload(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
        quick: bool = False,
    ) -> dict[str, Any]:
        eff_max = enforce_thinking_max_tokens(max_tokens)
        assembled_msgs = list(messages)
        if checkpoint_id and checkpoint_id in self._checkpoints:
            with self._lock:
                bids = self._checkpoints.get(checkpoint_id, [])
                sys_p = ""
                chunks: list[str] = []
                for bid in bids:
                    b = self._bricks.get(bid)
                    if b:
                        if not sys_p and b.get("system_prompt"):
                            sys_p = b["system_prompt"]
                        chunks.append(b["body_text"])
            prefix_msgs: list[dict[str, Any]] = []
            if sys_p:
                prefix_msgs.append({"role": "system", "content": sys_p})
            if chunks:
                prefix_msgs.append({"role": "user", "content": "\n".join(chunks)})
                prefix_msgs.append({"role": "assistant", "content": "Workspace context bricks mounted."})
            assembled_msgs = prefix_msgs + assembled_msgs
        # One system message at most, and that one first: some chat templates refuse anything else.
        system = [m for m in assembled_msgs if m.get("role") == "system"]
        if system:
            first = system[0] if len(system) == 1 else {"role": "system", "content": "\n\n".join(str(m.get("content") or "") for m in system)}
            assembled_msgs = [first, *(m for m in assembled_msgs if m.get("role") != "system")]
        if self.thinking_field not in ("", "reasoning_content"):
            assembled_msgs = [{**{k: v for k, v in m.items() if k != "reasoning_content"}, self.thinking_field: m["reasoning_content"]} if "reasoning_content" in m else m for m in assembled_msgs]
        req_model = str(model_id or "").strip()
        eff_model = req_model if (req_model and req_model.lower() != "auto") else self.default_model
        payload: dict[str, Any] = {
            "model": eff_model,
            "messages": assembled_msgs,
            "max_tokens": eff_max,
            **sampling_for(eff_model, DIRECT if quick else CODING if tools else THINKING, own_sampling),
            "stream": True,
            "stream_options": {"include_usage": True},
            **(least_thinking(eff_model) if quick else {}),
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        if dpo_scale is not None:
            payload["dpo_scale"] = validate_dpo_scale(dpo_scale)
        # `loop_breaker_mode` is not sent: its words are Studio's own, and no server behind this adapter is known to take them.
        return payload

    def sampling_taken(self, model: str, values: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """What of `values` reaches the model, and for each that does not one sentence why."""
        why = {k: f"The server refused a request until {k} was left out." for k in self._refused_sampling.get(model, ()) if k in values}
        if is_official(OPENAI, self.base_url):
            taken = body_for_openai({"model": model, **values}, self._openai_limits)
            why.update((k, f"{model} at OpenAI takes no {k}, so it is left out.") for k in values if k not in taken)
        return {k: v for k, v in values.items() if k not in why}, why

    def _context_said(self, item: Mapping[str, Any], props: Callable[[], Optional[int]]) -> Optional[int]:
        """The context that a server names for a model in `/v1/models`. llama-server names there only what the model was trained for; what it was started with stands in `/props`."""
        for key in ("max_model_len", "context_window", "max_context_length", "n_ctx"):
            if isinstance(item.get(key), (int, float)) and int(item[key]) > 0:
                return int(item[key])
        if str(item.get("owned_by") or "").lower() not in _LLAMA_SERVER:
            return None
        return props()

    def _size_in_props(self) -> Optional[int]:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            with self._open(urllib.request.Request(f"{self.base_url}/props", headers=headers), timeout=2.5) as resp:
                return int((json.loads(resp.read().decode("utf-8")).get("default_generation_settings") or {}).get("n_ctx") or 0) or None
        except Exception:
            return None

    def places(self) -> Optional[list[Place]]:
        """What llama.cpp's server is doing just now. None: this one does not say it (another server, or it was started with `--no-slots`)."""
        if not self.looks_only_at_the_question:
            return None
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            with self._open(urllib.request.Request(f"{self.base_url}/slots", headers=headers), timeout=2.5) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except TimeoutError:  # it answers this between two batches, so it is at work
            return [Place(True, None, None)]
        except Exception as exc:
            return [Place(True, None, None)] if isinstance(getattr(exc, "reason", None), TimeoutError) else None
        number = lambda v: v if isinstance(v, int) else None  # noqa: E731
        return [Place(bool(r["is_processing"]), number(r.get("n_prompt_tokens")), number(r.get("n_prompt_tokens_cache")))
                for r in (rows if isinstance(rows, list) else ()) if isinstance(r, dict) and "is_processing" in r] or None

    def _note_sizes(self, listed: Any) -> None:
        """How much each model takes, from the list of a server. One address can serve several."""
        items = [i for i in (listed.get("data") or [] if isinstance(listed, dict) else []) if isinstance(i, dict)]
        self.keeps_other_prompts = any(str(i.get("owned_by") or "").lower() in _KEEP_OTHER_PROMPTS for i in items)
        self.looks_only_at_the_question = any(str(i.get("owned_by") or "").lower() in _LLAMA_SERVER for i in items)
        self.thinking_field = next((f for i in items if (f := _TAKE_THINKING.get(str(i.get("owned_by") or "").lower()))), "")
        sizes: dict[str, Optional[int]] = {}
        props = functools.lru_cache(self._size_in_props)  # one question for a look, however many models there are
        for item in items:
            sizes[str(item.get("id") or "")] = self._context_said(item, props)
        for item in items:  # an adapter (LoRA) is as large as its model
            if item.get("parent"):
                sizes[str(item.get("id") or "")] = sizes[str(item.get("id") or "")] or sizes.get(str(item["parent"]))
        for model, (listed, takes) in list(self._refused_at.items()):
            if sizes.get(model) == listed:
                sizes[model] = takes
            else:
                self._refused_at.pop(model, None)  # started again with another size
        self._sizes = sizes

    def _note_refusal(self, model: str, takes: int) -> None:
        """A server can take less than its list says (SGLang keeps a part for itself). What it said when it refused holds while it runs."""
        listed = self._refused_at[model][0] if model in self._refused_at else (self._sizes or {}).get(model)
        self._refused_at[model] = (listed, takes)
        if self._sizes is not None:
            self._sizes = {**self._sizes, model: takes}
        self._max_model_len, self._max_model_len_probed = takes, True

    def _resolve_max_model_len(self, model: str = "") -> Optional[int]:
        """How much this model takes (none named: the usual one of this address). None: the server does not say."""
        if self._sizes is not None:
            return self._size_of(model)
        if self._max_model_len_probed:
            return self._max_model_len
        self._max_model_len_probed = True
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            req = urllib.request.Request(f"{self.base_url}/v1/models", headers=headers)
            with self._open(req, timeout=1.5) as resp:
                self._note_sizes(json.loads(resp.read().decode("utf-8")))
                self._max_model_len = self._size_of(model)
        except Exception:
            pass
        return self._max_model_len

    def _size_of(self, model: str) -> Optional[int]:
        sizes = self._sizes or {}
        model = model or self.default_model
        if model in sizes:
            return sizes[model]
        known = {n for n in sizes.values() if n}
        return known.pop() if len(known) == 1 else None  # a name that is not listed: only if all are alike

    @staticmethod
    def _estimate_payload_prompt_tokens(messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None) -> int:
        try:
            chars = len(json.dumps(messages, ensure_ascii=False, default=str))
            if tools:
                chars += len(json.dumps(tools, ensure_ascii=False, default=str))
        except Exception:
            chars = sum(len(str(m.get("content") or "")) for m in messages)
        # About 4 letters to a token. If a text has more, the server refuses and names the number, and that one is taken.
        return max(128, chars // 4)

    def _tokens_of(self, payload: Mapping[str, Any]) -> Optional[int]:
        """How long this question is, counted by llama.cpp's server as it will read it. None: it cannot say (an older one)."""
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}

        def ask(path: str, body: Mapping[str, Any]) -> Any:
            req = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with self._open(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            text = ask("/apply-template", {**payload, "stream": False})["prompt"]
            return len(ask("/tokenize", {"model": payload.get("model"), "content": text, "add_special": True, "parse_special": True})["tokens"]) or None
        except Exception:
            return None

    def _room_for_the_answer(self, payload: dict[str, Any], window: int, least: int, tools: Optional[list[dict[str, Any]]]) -> None:
        """For a server that does not look whether the answer has room: seen with llama.cpp, a question of 90,001 tokens in a window of 90,112
        was taken with 65,536 wanted, and the model was cut off after 111, while it was still thinking. So it is counted here before it is asked, and
        what a refusal would say is said by KVDeck: then files stay out, as with any other server, or the person hears why."""
        count = self._estimate_payload_prompt_tokens(payload["messages"], tools=tools)
        if 4 * count + least <= window:  # so many letters it has; a token has at least about one
            return
        asked = self._tokens_of(payload)
        left = window - (asked or count)
        if left < least:
            letters = sum(len(str(m.get("content") or "")) + len(m.get(self.thinking_field or "") or "") for m in payload["messages"]) + (len(json.dumps(tools, default=str)) if tools else 0)
            raise too_long.TooLongError(too_long.Said(window, asked), least, letters, count)
        if asked and left < int(payload["max_tokens"]):
            payload["max_tokens"] = left

    @staticmethod
    def _most_for_an_answer(refusal: str) -> int:
        """When a server refuses only the wish for so long an answer and names the most it gives. 0: it is about something else."""
        said = re.search(r"supports at most (\d+) completion tokens", refusal, re.IGNORECASE)
        return int(said.group(1)) if said else 0

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        timeout_s: float = 600.0,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
        quick: bool = False,
        can_shorten: bool = False,
        upto: Optional[int] = None,
    ) -> Iterator[dict[str, Any]]:
        """`can_shorten`: whoever asks can leave files out and ask again. Then a small model is not left with a few words for its answer.
        `upto`: only so many letters of the request, to have them read (`read_ahead`). If it has no more, nothing is asked, and the one event says so."""
        payload = self.build_completion_payload(
            model_id=model_id,
            messages=messages,
            checkpoint_id=checkpoint_id,
            tail_only=tail_only,
            max_tokens=max_tokens,
            dpo_scale=dpo_scale,
            loop_detector_profile=loop_detector_profile,
            loop_breaker_mode=loop_breaker_mode,
            tools=tools,
            own_sampling=own_sampling,
            quick=quick,
        )
        if upto is not None:
            if (first := _beginning(payload["messages"], upto)) is None:
                yield {"type": "all_of_it"}
                return
            payload["messages"] = first
        # Context-fit max_tokens dynamically against server max_model_len (zero artificial sandbagging;
        # P0.12 standing order: preserves >= 65536 floor across context-fit and HTTP-retry adjustments).
        srv_ctx = self._resolve_max_model_len(payload["model"])
        floor = MIN_THINKING_MAX_TOKENS
        if srv_ctx and srv_ctx > 0:
            est_prompt = self._estimate_payload_prompt_tokens(payload.get("messages") or [], tools=tools)
            avail = srv_ctx - est_prompt - 1024
            if self.is_thinking_model and shares_its_window(srv_ctx):
                floor = 1  # the model holds less than the floor, so it gets all the room it has
                payload["max_tokens"] = min(int(payload["max_tokens"]), max(1024, avail))  # an estimate; the server corrects it
            elif self.is_thinking_model:
                if avail >= MIN_THINKING_MAX_TOKENS and int(payload["max_tokens"]) > avail:
                    payload["max_tokens"] = avail
                elif avail < MIN_THINKING_MAX_TOKENS and int(payload["max_tokens"]) > MIN_THINKING_MAX_TOKENS:
                    # Clamp to 65,536 floor rather than silently dropping a reasoning request below 64k.
                    # If the server genuinely cannot fit prompt + 65,536, HTTP 400 retry below fails closed.
                    payload["max_tokens"] = MIN_THINKING_MAX_TOKENS
            elif avail > 0 and int(payload["max_tokens"]) > avail:
                payload["max_tokens"] = avail

            if self.looks_only_at_the_question:
                self._room_for_the_answer(payload, srv_ctx, floor if self.is_thinking_model and floor > 1 else srv_ctx // 4 if can_shorten else 1, tools)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        official = is_official(OPENAI, self.base_url)
        if official:
            payload.pop("dpo_scale", None)  # not sent, so not reported as applied
        named = 0  # a maximum that OpenAI has named in a refusal
        max_sent = 0

        def _make_req(body_dict: dict[str, Any]) -> urllib.request.Request:
            nonlocal max_sent
            max_sent = body_dict["max_tokens"]
            if official:
                body_dict = body_for_openai(body_dict, self._openai_limits, named)
                max_sent = body_dict["max_completion_tokens"]
            elif self._service == OPENROUTER:
                body_dict = self._as_listed(body_dict)
                max_sent = body_dict.get("max_tokens", 0)
            return urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(body_dict).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        t0 = time.perf_counter()
        first_t: Optional[float] = None
        think_toks = 0
        content_chunks = 0
        usage: dict[str, Any] = {}
        finish_reason: Optional[str] = None
        last_loop_ev: Optional[dict[str, Any]] = None
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        refused: Optional[str] = None  # what was wrong with a tool call of the model

        resp_ctx = None
        retried_most = retried_max = retried_plain = False
        service = official or self._service == OPENROUTER  # what it says about length goes to the person in its own words
        for _attempt in range(5):  # once more for each of the four things that a server may refuse
            if self.is_thinking_model and floor > 1:
                payload["max_tokens"] = enforce_thinking_max_tokens(
                    int(payload.get("max_tokens") or DEFAULT_THINKING_MAX_TOKENS)
                )
            req = _make_req(payload)
            try:
                resp_ctx = self._open(req, timeout=max(1.0, float(timeout_s)))
                break
            except CloudRefusal:
                raise
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                if official:
                    if exc.code == 400 and not named and (maximum := maximum_in(err_body, max_sent)):
                        named = maximum
                        continue
                    if exc.code == 404:  # a model that has ended, above all
                        raise CloudRefusal(OPENAI, payload["model"], exc, err_body.encode(), address=self.base_url, key=self.api_key) from None
                asked_for = int(payload["max_tokens"])
                if exc.code == 400 and (most := self._most_for_an_answer(err_body)):
                    if not srv_ctx and shares_its_window(most):
                        floor = 1  # it names no window, only this: SGLang and vLLM mean the length of the model
                    if not retried_most and 1024 < most < asked_for + 1024 and (most - 1024 >= floor or not self.is_thinking_model):
                        payload["max_tokens"], retried_most = most - 1024, True
                        continue
                    if most - 1024 < floor:
                        raise ValueError(
                            f"The model server gives answers of at most {most:,} tokens. A thinking model needs up to {floor:,} for one, thinking included, "
                            "so nothing was asked. Start the server with a higher limit, or choose another model."
                        ) from None
                elif said := too_long.read(exc.code, err_body, count := self._estimate_payload_prompt_tokens(payload["messages"], tools=tools), asked_for, srv_ctx):
                    window = said.window or srv_ctx
                    if said.sure and said.window and said.window != srv_ctx and not service:
                        self._note_refusal(payload["model"], said.window)
                    if window and shares_its_window(window):
                        floor = 1
                    least = floor if self.is_thinking_model and floor > 1 else window // 4 if window and can_shorten else 1
                    left = window - said.asked if window and said.asked else 0
                    if least <= left < asked_for and not retried_max:
                        payload["max_tokens"], retried_max = max(least, left - 128), True  # the floor itself, if just that fits
                        continue
                    if said.sure and not said.asked and not retried_max and 1 < least < asked_for and not service:
                        payload["max_tokens"], retried_max = least, True  # it names no numbers, and may only have less room for the answer
                        continue
                    if (said.sure or retried_plain) and not service:
                        letters = sum(len(str(m.get("content") or "")) + len(m.get(self.thinking_field or "") or "") for m in payload["messages"]) + (len(json.dumps(tools, default=str)) if tools else 0)
                        too_much = too_long.TooLongError(said._replace(window=window), least, letters, count)
                        too_much.server_said = f"{exc.reason}: {err_body[:400]}"
                        raise too_much from None
                extras = [k for k in ("stream_options", "top_k", "min_p", "repetition_penalty", "dpo_scale", "chat_template_kwargs", "reasoning_effort") if k in payload]
                if exc.code in (400, 422) and extras and not retried_plain:
                    # Not every server takes these: ask once more without them.
                    self._refused_sampling[payload["model"]] = tuple(k for k in extras if k in OWN_KEYS)
                    for k in extras:
                        del payload[k]
                    retried_plain = True
                    continue
                if self._service == OPENROUTER:
                    raise CloudRefusal(OPENROUTER, payload["model"], exc, err_body.encode(), address=self.base_url, key=self.api_key) from None
                detail = f"{exc.reason}: {err_body[:400]}" if err_body else str(exc.reason)
                raise urllib.error.HTTPError(req.full_url, exc.code, detail, exc.headers, None) from None

        if named:
            self._openai_limits.keep(payload["model"], named)
        with resp_ctx as resp:
            note_raised_zero(self, resp, payload)
            told = ChatStream(resp, own_channel=official)
            for ev in told:
                refused = refused or refused_call(ev)
                if ev.get("usage"):
                    usage = ev["usage"]
                loop_ev = extract_loop_telemetry_event(ev)
                if loop_ev is not None:
                    last_loop_ev = loop_ev
                    yield loop_ev
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    think_toks += 1
                    yield {"type": "think", "delta": rc, "tokens": think_toks}
                if ct:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    content_chunks += 1
                    yield {"type": "content", "delta": ct, **({"quoted": delta["quoted"]} if delta.get("quoted") else {})}
                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    idx = int(tc_delta.get("index") or 0)
                    slot = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments_raw": ""})
                    if tc_delta.get("id"):
                        slot["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments_raw"] += str(fn["arguments"])
        if refused is None:
            told.must_be_whole(who_answers(self._service, self.base_url), self.api_key)
        if tool_calls_acc and refused is None:  # nothing of a reply with a broken call runs
            parsed_tcs: list[dict[str, Any]] = []
            for idx in sorted(tool_calls_acc):
                slot = tool_calls_acc[idx]
                raw_args = slot.get("arguments_raw") or "{}"
                try:
                    args_obj = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_obj = {"_raw_arguments": raw_args}
                if slot.get("name"):
                    parsed_tcs.append({
                        "id": slot.get("id") or f"tc_{idx}",
                        "name": slot["name"].strip(),
                        "arguments": args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                    })
            if parsed_tcs:
                yield {"type": "tool_calls", "tool_calls": parsed_tcs}
        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        has_usage_comp = usage.get("completion_tokens") is not None
        comp_toks = int(usage["completion_tokens"]) if has_usage_comp else (think_toks + content_chunks)
        total_ms = round((t_end - t0) * 1000.0, 2)
        decode_tps = round(comp_toks / gen_s, 1)
        done_ev: dict[str, Any] = {
            "type": "done",
            "model": payload["model"],
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "total_ms": total_ms,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": extract_cached_tokens(usage),
            "completion_tokens": comp_toks,
            "think_tokens": think_toks,
            "decode_tps": decode_tps,
            "tok_per_s": decode_tps,
            "finish_reason": finish_reason or "stop",
            "cutoff": finish_reason == "length",
            "max_tokens": max_sent,
            "dpo_scale": payload.get("dpo_scale", self.dpo_scale),
            "dpo_scale_applied": bool("dpo_scale" in payload),
            "dpo_scale_mode": "live",
            **_named(int(usage.get("prompt_tokens") or 0), extract_cached_tokens(usage) or 0, int(usage.get("completion_tokens") or 0)),
        }
        if last_loop_ev is not None:
            done_ev["kvlink_loop"] = {k: v for k, v in last_loop_ev.items() if k != "type"}
            done_ev["p_loop"] = last_loop_ev.get("p_loop")
            done_ev["nudge_close_think"] = last_loop_ev.get("nudge_close_think")
            done_ev["wait_governor_applied"] = int(last_loop_ev.get("wait_governor_applied") or 0)
            done_ev["wait_governor_spared_high_conf"] = int(last_loop_ev.get("wait_governor_spared_high_conf") or 0)
            done_ev["phase1_nov8_hits"] = int(last_loop_ev.get("phase1_nov8_hits") or 0)
            done_ev["phase1_nov8_window"] = int(last_loop_ev.get("phase1_nov8_window") or 12)
            done_ev["loop_hits"] = int(last_loop_ev.get("loop_hits") or 0)
            if last_loop_ev.get("h_top20") is not None:
                done_ev["h_top20"] = last_loop_ev.get("h_top20")
        if refused is not None:
            done_ev["refused_call"] = refused
        yield done_ev


class OpenRouterAdapter(OpenAIFallbackAdapter):
    """OpenRouter in the chat. What a model can do and how much it takes comes from OpenRouter's list; what the list leaves out is not sent."""

    name: str = "openrouter"
    _service = OPENROUTER

    def __init__(self, base_url: str, api_key: str, default_model: str) -> None:
        super().__init__(base_url=base_url, api_key=api_key, default_model=default_model, provider=OPENROUTER, is_thinking_model=False)
        self.listed: Mapping[str, Any] = {}  # this model's entry in the list; empty: not listed, or there is no list

    @property
    def takes_tools(self) -> bool:
        return takes(self.listed, "tools")

    def takes_thinking(self, model: str) -> bool:
        return False  # it wants blocks of its own back (`reasoning_details`), which KVDeck does not keep

    def _resolve_max_model_len(self, model: str = "") -> Optional[int]:
        return openrouters_limits(self.listed)[0] or None

    def sampling_taken(self, model: str, values: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        why = {k: f"OpenRouter's list does not name {k} for this model, so it is left out." for k in values if not takes(self.listed, k)}
        return {k: v for k, v in values.items() if k not in why}, why

    def _as_listed(self, body: Mapping[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in body.items() if k not in SAMPLING_NAMES or takes(self.listed, k)}
        window, most = openrouters_limits(self.listed)
        if most:
            body["max_tokens"] = min(int(body["max_tokens"]), most)
        elif not window:
            del body["max_tokens"]
        return body


# --- the agent's tool calls for APIs that are not OpenAI's ---
#
# KVDeck's agent keeps its calls the way OpenAI does: `tool_calls` on the assistant's turn, then turns with role "tool".
# Claude and Gemini each want their own form, and refuse a request in which a call and its result are not a pair.
# Groundwork: of KVDeck's agents only Studio's writes such messages, and Studio does not use these two adapters yet. The
# terminal's agent, which does, writes calls and results as text into one message.

NO_RESULT = "There is no result for this call: the run ended before the tool answered."


def _plain_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text") if isinstance(b, Mapping) else b)
            for b in content
            if (b.get("text") if isinstance(b, Mapping) else b)
        )
    return str(content or "")


def _call_arguments(raw: Any) -> dict[str, Any]:
    """The arguments as an object, which both APIs insist on, also when the model wrote something else."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, parse_constant=str) if raw.strip() else {}  # NaN is not JSON for anybody else
        except json.JSONDecodeError:
            return {"_raw_arguments": raw}
    if raw is None:
        return {}
    return dict(raw) if isinstance(raw, Mapping) else {"value": raw}


def _tool_failed(name: str, text: str) -> bool:
    """Whether KVDeck's own text of a result says that the tool failed (see `KVOSPolicy.record_tool_outcome`)."""
    if name in ("edit_file", "write_file"):
        return not text.startswith(f"[{name.upper()} OK]")
    if name == "undo_last_answer":  # see `take_back`
        return text.startswith("Nothing was taken back.")
    if name == "run_command":
        ended = re.search(r"^exit=(-?\d+)(?: \((.*)\))? elapsed=.*$", text, re.M)
        return ended is None or ended[1] != "0" and not whose_code.is_no_failure(ended[2] or "")
    return text.lstrip().startswith('{"ok": false')


def _paired_turns(messages: Sequence[Mapping[str, Any]], clean_id: Callable[[str], str]) -> list[dict[str, Any]]:
    """The conversation with every result at its call: `{"role", "text", "calls"}`, a call with `result` and `failed`.

    Between a call and its result there may be a notice of KVDeck; it then comes after the results. A call without a
    result says so in its place. A result whose call was cut from the history becomes text. No id comes twice.
    """
    turns: list[dict[str, Any]] = []
    taken: set[int] = set()
    ids: set[str] = set()
    for i, msg in enumerate(messages):
        if i in taken:
            continue
        role = str(msg.get("role") or "user").strip().lower()
        text = _plain_text(msg.get("content"))
        if role == "tool":
            name = str(msg.get("name") or "").strip() or "a tool"
            turns.append({"role": "user", "text": f"[Result of an earlier call of {name}; the call itself is no longer shown]\n{text}"})
            continue
        calls: list[dict[str, Any]] = []
        for tc in (msg.get("tool_calls") or ()) if role == "assistant" else ():
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            name = str(fn.get("name") or "").strip() if isinstance(fn, Mapping) else ""
            if not name:
                continue
            given = str(tc.get("id") or "")
            wanted = clean_id(given) or "call"
            own, n = wanted, 1
            while own in ids:
                n += 1
                own = f"{wanted}_{n}"
            ids.add(own)
            calls.append({"given_id": given, "id": own, "name": name, "arguments": _call_arguments(fn.get("arguments")),
                          "result": NO_RESULT, "failed": True})
        waiting = list(calls)
        for j in range(i + 1, len(messages) if calls else 0):
            later = str(messages[j].get("role") or "user").strip().lower()
            if later == "assistant":
                break
            call = next((c for c in waiting if c["given_id"] == str(messages[j].get("tool_call_id") or "")), None) if later == "tool" else None
            if call is not None:
                waiting.remove(call)
                taken.add(j)
                call["result"] = _plain_text(messages[j].get("content"))
                call["failed"] = _tool_failed(call["name"], call["result"])
                if call["failed"] and not call["result"].strip():
                    call["result"] = "The tool failed and said nothing."
        turns.append({"role": role, "text": text, "calls": calls, "cache": bool(msg.get("cache"))})
    return turns


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _named_calls(calls: Sequence[Mapping[str, Any]], id_key: str) -> list[tuple[str, str, str]]:
    return [(c[id_key], c["name"], _digest(c["arguments"])) for c in calls]


class _ReplyMemory:
    """What a model wants back together with its tool calls: Claude's thinking blocks, Gemini's thought signatures.

    KVDeck's history has no place for them, so the adapter keeps them itself, by model and id of the first call. Only here
    in memory, never shown, logged or saved, and only the latest. A request must be valid without them too.
    """

    def __init__(self, most: int = 256, most_chars: int = 32_000_000) -> None:
        self._most, self._most_chars, self._chars = most, most_chars, 0
        self._kept: OrderedDict[tuple[str, str], tuple[int, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._kept)

    def keep(self, model: str, calls: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> None:
        named = _named_calls(calls, "id")
        size = len(json.dumps(record, default=str))
        with self._lock:
            self._drop((model, named[0][0]))
            self._kept[(model, named[0][0])] = (size, {**record, "calls": named})
            self._chars += size
            while len(self._kept) > self._most or self._chars > self._most_chars:
                self._drop(next(iter(self._kept)))

    def find(self, model: str, calls: Sequence[Mapping[str, Any]], *, forget: bool = False) -> Optional[dict[str, Any]]:
        """The record of the reply that made these calls, if they are still as the model wrote them."""
        if not calls:
            return None
        key = (model, calls[0]["given_id"])
        with self._lock:
            if forget:
                self._drop(key)
            if key not in self._kept:
                return None
            self._kept.move_to_end(key)
            record = self._kept[key][1]
        made = record["calls"]
        return record if _named_calls(calls[: len(made)], "given_id") == made else None

    def forget(self, call_ids: Collection[str]) -> None:
        """What led to these calls does not go back to the model any more."""
        with self._lock:
            for key in [k for k in self._kept if k[1] in call_ids]:
                self._drop(key)

    def _drop(self, key: tuple[str, str]) -> None:
        if key in self._kept:
            self._chars -= self._kept.pop(key)[0]


def _open_with_memory(
    build: Callable[[bool], dict[str, Any]],
    request: Callable[[dict[str, Any]], urllib.request.Request],
    timeout_s: float,
    limits: OutputLimits,
    model: str,
    allowance: Sequence[str],
    refusal: Callable[[urllib.error.HTTPError, bytes], CloudRefusal],
) -> tuple[Any, dict[str, Any]]:
    """The open answer and the request it belongs to. `build(True)` puts back what the adapter remembers.

    If the server refuses just that, it is forgotten and the request goes out once more without it. If it refuses the
    output allowance (`allowance`: the way to it in a request) and names its maximum, it is asked once more with that,
    and the maximum is kept if it was right."""
    with_memory, named = True, 0
    payload = build(True)
    while True:
        try:
            answer = open_here(request(payload), timeout=max(1.0, float(timeout_s)))
            if named:
                limits.keep(model, named)
            return answer, payload
        except urllib.error.HTTPError as exc:
            said = exc.read() if exc.fp is not None else b""
            *way, last = allowance
            place = payload
            for step in way:
                place = place[step]
            if exc.code == 400 and not named and (maximum := maximum_in(said, place[last])):
                named = maximum
                place[last] = named
                continue
            if exc.code == 400 and with_memory and re.search(rb"thinking|signature", said, re.I):
                with_memory = False
                again = build(False)
                if named:
                    place = again
                    for step in way:
                        place = place[step]
                    place[last] = named
                if again != payload:
                    payload = again
                    continue
            raise refusal(exc, said) from None


_THINKING_BLOCKS = ("thinking", "redacted_thinking")


def _claude_version(model: str) -> Optional[tuple[int, int]]:
    """(4, 6) of `claude-opus-4-6-20260101`. None: not a name this knows, so nothing is taken for granted."""
    if "claude-mythos-preview" in model:
        return (4, 6)  # takes a token budget and has no check of what came before, like 4.6
    found = re.search(r"claude-(?:[a-z]+-)?(\d{1,2})(?!\d)(?:[-.](\d{1,2})(?!\d))?", model)
    return (int(found[1]), int(found[2] or 0)) if found else None


def _claude_prefixes(payload: Mapping[str, Any]) -> list[str]:
    """For each message a digest of all that comes before it, and at the end one of the whole request.

    Like the check of the API: `system`, `tools` and the messages count, thinking blocks and cache marks do not."""
    system = [{k: v for k, v in b.items() if k != "cache_control"} for b in payload.get("system") or ()]
    so_far = hashlib.sha256(_digest([system, payload.get("tools") or []]).encode())
    out = [so_far.hexdigest()]
    for m in payload["messages"]:
        content = m["content"]
        if isinstance(content, list):
            content = [b for b in content if b["type"] not in _THINKING_BLOCKS]
        so_far.update(_digest([m["role"], content]).encode())
        out.append(so_far.hexdigest())
    return out


def _seal(block: Mapping[str, Any]) -> str:
    return str(block.get("signature") or block.get("data") or "")


class CloudAdapter(OpenAIFallbackAdapter):
    """What Claude and Gemini have in common: a limit of the output for each model, an official address, plain words."""

    _limits: OutputLimits
    _MODELS_AT: str  # the path of the service's list of models, which names their limits
    chosen_allowance: int = 0  # for an address of their own: the allowance that a person has typed, above the table's

    @property
    def official(self) -> bool:
        return is_official(self.name, self.base_url)

    def goes_on_at(self, before: "CloudAdapter") -> None:  # type: ignore[override]
        super().goes_on_at(before)
        self._limits, self.chosen_allowance = before._limits, before.chosen_allowance

    def _refusal(self, model: str) -> Callable[[urllib.error.HTTPError, bytes], CloudRefusal]:
        return lambda exc, said: CloudRefusal(self.name, model, exc, said, address=self.base_url, key=self.api_key)

    def _broke_off(self, error: Any, *, has_answer: bool) -> CloudTrouble:
        return broke_off(who_answers(self.name, self.base_url), error, self.api_key, has_answer=has_answer)

    def takes_thinking(self, model: str) -> bool:
        return False  # Claude and Gemini take only their own signed blocks, and get them back within a run (`_ReplyMemory`)

    def _need_key(self) -> None:
        if not self.api_key and self.official:  # elsewhere there may be a server that needs none
            raise no_key(self.name)

    def _events(self, stream: Any, parse: Callable[[Iterator[bytes]], Iterator[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
        """The events of an open answer; a connection that ends in the middle is said in words."""
        has_answer = False
        with stream:
            try:
                for event in parse(stream):
                    has_answer = has_answer or event["type"] == "content"
                    yield event
            except (http.client.HTTPException, OSError) as exc:
                raise self._broke_off(SILENT if isinstance(exc, TimeoutError) else LOST, has_answer=has_answer) from None

    def output_allowance(self, model: str, wanted: Optional[int] = None) -> int:
        """The output tokens to ask for: as many as KVDeck always wants, but never more than the model allows."""
        asked = enforce_thinking_max_tokens(wanted) if self.is_thinking_model or wanted is None else max(1, int(wanted))
        return min(asked, self._limits.of(model, 0 if self.official else self.chosen_allowance))

    def _input_limit_in(self, model: str, said: Mapping[str, Any]) -> int:
        raise NotImplementedError

    def input_limit(self, model: str) -> Optional[int]:
        """The input tokens that one request may have, as the service's list of models says it now. None: it does not say.

        Only the model's name goes there. It is asked once for each model, and again if there was no answer."""
        known = self.__dict__.setdefault("_input_limits", {})
        if model not in known:
            name = urllib.parse.quote(model.removeprefix("models/"), safe="")
            try:
                with open_here(urllib.request.Request(f"{self.base_url}/{self._MODELS_AT}/{name}", headers=self.build_headers()), 5.0) as resp:
                    said = json.loads(resp.read())
                known[model] = max(0, self._input_limit_in(model, said if isinstance(said, dict) else {}))
            except urllib.error.HTTPError as exc:
                if exc.code != 404:  # a server that has no such list; anything else may pass
                    return None
                known[model] = 0
            except (http.client.HTTPException, OSError, TypeError, ValueError):
                return None  # the question itself will tell what is wrong
        return known[model] or None

    def capability(self) -> BackendCapability:
        most = self.output_allowance(self.default_model)
        return replace(super().capability(), default_max_tokens=most, min_max_tokens=min(MIN_THINKING_MAX_TOKENS, most))

    def capabilities(self) -> dict[str, Any]:
        most = self.output_allowance(self.default_model)
        return {**super().capabilities(), "default_max_tokens": most, "min_thinking_max_tokens": min(MIN_THINKING_MAX_TOKENS, most)}


class AnthropicAdapter(CloudAdapter):
    """Native Anthropic Messages API (`/v1/messages`) adapter with real `cache_control` breakpoints and SSE parsing."""

    name: str = "anthropic"
    _MODELS_AT = "v1/models"

    def _input_limit_in(self, model: str, said: Mapping[str, Any]) -> int:
        """https://platform.claude.com/docs/en/api/models/retrieve: `max_input_tokens`, "number or null", is the size of the window.
        The answer counts in it too (.../build-with-claude/context-windows). Both read on December 24, 2026."""
        window, answer = int(said.get("max_input_tokens") or 0), self.output_allowance(model)
        return window - answer if window > answer else window

    def __init__(
        self,
        *,
        base_url: str = "https://api.anthropic.com",
        api_key: str = "",
        default_model: str = CLAUDE_DEFAULT_MODEL,
        api_version: str = "2023-06-01",
        brick_ns: str = "ant",
        is_thinking_model: bool = True,
        thinking_budget_tokens: Optional[int] = None,
    ) -> None:
        eff_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        super().__init__(
            base_url=base_url,
            api_key=eff_key,
            default_model=default_model,
            brick_ns=brick_ns,
            provider="anthropic",
            supports_prefix_cache_control=True,
            is_thinking_model=is_thinking_model,
        )
        # Ensure OpenAIFallbackAdapter's OPENAI_API_KEY fallback never leaks into Anthropic key
        self.api_key = eff_key
        self.api_version = str(api_version or "2023-06-01")
        self.thinking_budget_tokens = (
            int(thinking_budget_tokens) if thinking_budget_tokens is not None else None
        )
        self._memory = _ReplyMemory()
        self.forget_thinking = self._memory.forget  # when something that the model had read is left out now
        self._limits = OutputLimits(CLAUDE)

    def sampling_taken(self, model: str, values: Mapping[str, Any], *, thinking: Optional[bool] = None) -> tuple[dict[str, Any], dict[str, str]]:
        if "claude" not in model.lower():  # another maker's model behind an address of this kind: its server says itself
            return dict(values), {}
        if thinking is None:
            thinking = self.thinking_budget_tokens is not None and self.is_thinking_model
        return claude_takes(_claude_version(model), values, thinking=thinking, api_version=self.api_version)

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.api_version,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    @staticmethod
    def _convert_tools(tools: Optional[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tool in tools or ():
            if not isinstance(tool, Mapping):
                continue
            if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
                fn = tool["function"]
                name = str(fn.get("name") or "").strip()
                desc = str(fn.get("description") or "")
                schema = dict(fn.get("parameters") or {"type": "object", "properties": {}})
            else:
                name = str(tool.get("name") or "").strip()
                desc = str(tool.get("description") or "")
                schema = dict(
                    tool.get("input_schema")
                    or tool.get("parameters")
                    or tool.get("schema")
                    or {"type": "object", "properties": {}}
                )
            if name:
                out.append({
                    "name": name,
                    "description": desc,
                    "input_schema": schema,
                })
        return out

    def build_messages_payload(
        self,
        model_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint_id: Optional[str] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        stream: bool = True,
        with_memory: bool = True,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Build a genuine Anthropic `/v1/messages` payload with `cache_control: ephemeral` on the `t0` system block.

        The agent's calls become `tool_use` blocks, their results `tool_result` blocks at the head of the next user turn,
        and the thinking that led to a call stands in front of it again (`with_memory=False`: forget it)."""
        model = model_id or self.default_model
        ant_tools = self._convert_tools(tools)
        eff_max = self.output_allowance(model, max_tokens)
        system_blocks: list[dict[str, Any]] = []
        chat_messages: list[dict[str, Any]] = []

        if checkpoint_id and checkpoint_id in self._checkpoints:
            with self._lock:
                bids = self._checkpoints.get(checkpoint_id, [])
                sys_p = ""
                chunks: list[str] = []
                for bid in bids:
                    b = self._bricks.get(bid)
                    if b:
                        if not sys_p and b.get("system_prompt"):
                            sys_p = str(b["system_prompt"])
                        chunks.append(str(b["body_text"]))
            if sys_p:
                system_blocks.append({
                    "type": "text",
                    "text": sys_p,
                    "cache_control": {"type": "ephemeral"},
                })
            if chunks:
                chat_messages.append({"role": "user", "content": "\n".join(chunks)})
                chat_messages.append({"role": "assistant", "content": "Workspace context bricks mounted."})

        def add(role: str, content: str | list[dict[str, Any]]) -> None:
            if isinstance(content, str) and not content.strip():
                return  # the API refuses empty text
            if not chat_messages and role == "assistant":
                chat_messages.append({"role": "user", "content": "Continue."})  # a conversation begins with the user
            last = chat_messages[-1] if chat_messages else None
            if last is None or last["role"] != role:
                chat_messages.append({"role": role, "content": content})
            elif isinstance(last["content"], str) and isinstance(content, str):
                last["content"] = f"{last['content']}\n\n{content}".strip()
            else:
                last["content"] = [
                    b for part in (last["content"], content) for b in ([{"type": "text", "text": part}] if isinstance(part, str) else part)
                ]

        for msg in messages:
            content = msg.get("content")
            if str(msg.get("role") or "user").strip().lower() == "system":
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, Mapping):
                            bcopy = dict(blk)
                            bcopy.setdefault("type", "text")
                            system_blocks.append(bcopy)
                        elif str(blk or "").strip():
                            system_blocks.append({"type": "text", "text": str(blk)})
                elif str(content or "").strip():
                    system_blocks.append({"type": "text", "text": str(content)})

        remembered: dict[int, dict[str, Any]] = {}  # by the place of the message
        chat = [m for m in messages if str(m.get("role") or "user").strip().lower() != "system"]
        for turn in _paired_turns(chat, lambda i: re.sub(r"[^a-zA-Z0-9_-]", "_", i)):
            calls = turn.get("calls") or []
            if not calls:
                marked = turn.get("cache") and turn["text"].strip()  # all up to here stays the same in the next question
                add("assistant" if turn["role"] == "assistant" else "user",
                    [{"type": "text", "text": turn["text"], "cache_control": {"type": "ephemeral"}}] if marked else turn["text"])
                continue
            if not ant_tools:  # nothing says that calls are taken when no tool is declared
                called = "\n".join(f"[Called {c['name']} with {json.dumps(c['arguments'], ensure_ascii=False)}]" for c in calls)
                add("assistant", f"{turn['text']}\n\n{called}".strip())
                add("user", "\n\n".join(f"[Result of {c['name']}]\n{c['result']}" for c in calls))
                continue
            record = self._memory.find(model, calls, forget=not with_memory)
            if record and chat_messages and chat_messages[-1]["role"] == "user":
                remembered[len(chat_messages)] = record
            add("assistant", [
                *([{"type": "text", "text": turn["text"]}] if turn["text"].strip() else []),
                *({"type": "tool_use", "id": c["id"], "name": re.sub(r"[^a-zA-Z0-9_-]", "_", c["name"])[:128], "input": c["arguments"]}
                  for c in calls),
            ])
            add("user", [
                {"type": "tool_result", "tool_use_id": c["id"], **({"content": c["result"]} if c["result"].strip() else {}),
                 **({"is_error": True} if c["failed"] else {})}
                for c in calls
            ])

        # Guarantee real `cache_control: {"type": "ephemeral"}` on the immutable t0 plane (first system block)
        if system_blocks and "cache_control" not in system_blocks[0]:
            system_blocks[0]["cache_control"] = {"type": "ephemeral"}

        if not chat_messages:
            chat_messages = [{"role": "user", "content": ""}]

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": eff_max,
            "messages": chat_messages,
            "stream": bool(stream),
        }
        if system_blocks:
            payload["system"] = system_blocks
        if ant_tools:
            payload["tools"] = ant_tools
        if self.thinking_budget_tokens is not None and self.is_thinking_model:
            # From 4.7 on Claude refuses a budget and decides itself how much to think.
            payload["thinking"] = (
                {"type": "adaptive"} if (_claude_version(model) or (0, 0)) > (4, 6)
                else {"type": "enabled", "budget_tokens": self.thinking_budget_tokens}
            )
        if own_sampling:
            payload.update(self.sampling_taken(model, sampling_for(model, own=own_sampling), thinking="thinking" in payload)[0])
        self._put_thinking_back(payload, remembered)
        return payload

    @staticmethod
    def _put_thinking_back(payload: dict[str, Any], remembered: Mapping[int, Mapping[str, Any]]) -> None:
        """Remembered thinking in front of the calls it led to, where the API will take it.

        Models after Claude 5 (5.1, 5.5, ...) refuse a request with thinking in it if anything before that thinking has
        changed since, or if one block between others is missing. KVDeck does shorten old turns, so there it goes back only
        where all is as it was, and from the end up to the first gap. Unknown models are treated like these.
        """
        if not remembered:
            return
        places = sorted(remembered)
        prefixes = _claude_prefixes(payload)
        if (_claude_version(payload["model"]) or (99, 0)) <= (5, 0):
            # No such check there. But an id that is not one of Claude's own may come again in another conversation.
            places = [i for i in places if re.fullmatch(r"toolu_\w{16,}", remembered[i]["calls"][0][0]) or remembered[i]["prefix"] == prefixes[i]]
        else:
            unbroken: list[int] = []
            for at in reversed([i for i in places if remembered[i]["prefix"] == prefixes[i]]):
                if unbroken and remembered[unbroken[-1]]["before"] != _seal(remembered[at]["blocks"][-1]):
                    break
                unbroken.append(at)
            places = unbroken
        for at in places:
            message = payload["messages"][at]
            message["content"] = [*(dict(b) for b in remembered[at]["blocks"]), *message["content"]]

    def _remember_thinking(
        self, sent: Mapping[str, Any], blocks: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]]
    ) -> None:
        sealed_before = [
            _seal(b) for m in sent["messages"] if isinstance(m["content"], list) for b in m["content"] if b["type"] in _THINKING_BLOCKS
        ]
        self._memory.keep(sent["model"], calls, {
            "blocks": [dict(b) for b in blocks],
            "prefix": _claude_prefixes(sent)[-1],
            "before": sealed_before[-1] if sealed_before else None,
        })

    def parse_sse_lines(
        self,
        lines: Sequence[str | bytes] | Iterator[str | bytes],
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        sent: Optional[Mapping[str, Any]] = None,
    ) -> Iterator[dict[str, Any]]:
        """Parse genuine Anthropic SSE frames (`content_block_delta` text/thinking/input_json_delta) into KVDeck events.

        `sent`: the request that this answers; then the thinking in front of tool calls is remembered for the next one."""
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        think_toks = 0
        content_chunks = 0
        prompt_tokens = 0
        completion_tokens = 0
        cache_read_tokens = 0
        cache_create_tokens = 0
        stop_reason: Optional[str] = None
        ended = False
        blocks: dict[int, dict[str, Any]] = {}
        completed_tools: list[dict[str, Any]] = []
        thinking_blocks: dict[int, dict[str, Any]] = {}  # as they came, to go back the same

        for raw_line in lines:
            if isinstance(raw_line, (bytes, bytearray)):
                line = raw_line.decode("utf-8", errors="replace").strip()
            else:
                line = str(raw_line).strip()
            if not line or not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if not chunk or chunk == "[DONE]":
                ended = ended or bool(chunk)
                continue
            try:
                ev = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            ev_type = str(ev.get("type") or "")

            if ev_type == "error":
                raise self._broke_off(ev.get("error"), has_answer=content_chunks > 0)
            if ev_type == "message_start":
                usage = (ev.get("message") or {}).get("usage") or {}
                prompt_tokens = int(usage.get("input_tokens") or prompt_tokens)
                cache_read_tokens = int(usage.get("cache_read_input_tokens") or cache_read_tokens)
                cache_create_tokens = int(usage.get("cache_creation_input_tokens") or cache_create_tokens)
            elif ev_type == "content_block_start":
                idx = int(ev.get("index") or 0)
                cb = ev.get("content_block") or {}
                btype = str(cb.get("type") or "text")
                if btype in _THINKING_BLOCKS:
                    thinking_blocks[idx] = dict(cb)
                blocks[idx] = {
                    "type": btype,
                    "id": str(cb.get("id") or f"toolu_{idx}"),
                    "name": str(cb.get("name") or ""),
                    "input_raw": "",
                    "input_obj": dict(cb.get("input")) if isinstance(cb.get("input"), dict) else None,
                }
            elif ev_type == "content_block_delta":
                idx = int(ev.get("index") or 0)
                delta = ev.get("delta") or {}
                dtype = str(delta.get("type") or "")
                if dtype == "text_delta":
                    txt = str(delta.get("text") or "")
                    if txt:
                        if first_t is None:
                            first_t = time.perf_counter()
                            yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                        content_chunks += 1
                        yield {"type": "content", "delta": txt}
                elif dtype == "signature_delta":
                    if idx in thinking_blocks:
                        thinking_blocks[idx]["signature"] = str(thinking_blocks[idx].get("signature") or "") + str(delta.get("signature") or "")
                elif dtype == "thinking_delta":
                    th = str(delta.get("thinking") or "")
                    if idx in thinking_blocks:
                        thinking_blocks[idx]["thinking"] = str(thinking_blocks[idx].get("thinking") or "") + th
                    if th:
                        if first_t is None:
                            first_t = time.perf_counter()
                            yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                        think_toks += 1
                        yield {"type": "think", "delta": th, "tokens": think_toks}
                elif dtype == "input_json_delta":
                    pj = str(delta.get("partial_json") or "")
                    slot = blocks.setdefault(
                        idx,
                        {"type": "tool_use", "id": f"toolu_{idx}", "name": "", "input_raw": "", "input_obj": None},
                    )
                    slot["input_raw"] += pj
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
            elif ev_type == "content_block_stop":
                idx = int(ev.get("index") or 0)
                slot = blocks.get(idx)
                if slot and slot.get("type") == "tool_use" and slot.get("name"):
                    raw_json = str(slot.get("input_raw") or "").strip()
                    if raw_json:
                        try:
                            args_obj = json.loads(raw_json)
                        except json.JSONDecodeError:
                            args_obj = {"_raw_arguments": raw_json}
                    elif isinstance(slot.get("input_obj"), dict):
                        args_obj = dict(slot["input_obj"])
                    else:
                        args_obj = {}
                    completed_tools.append({
                        "id": slot["id"],
                        "name": slot["name"].strip(),
                        "arguments": args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                    })
                    slot["_emitted"] = True
            elif ev_type == "message_stop":
                ended = True  # servers of another make may not name a reason
            elif ev_type == "message_delta":
                md = ev.get("delta") or {}
                if md.get("stop_reason"):
                    stop_reason = str(md["stop_reason"])
                if stop_reason == "refusal":  # also without the calls that it had begun
                    raise CloudTrouble(declined(who_answers(self.name, self.base_url), str((md.get("stop_details") or {}).get("category") or "")))
                usage = ev.get("usage") or {}
                if usage.get("output_tokens") is not None:
                    completion_tokens = int(usage["output_tokens"])

        if sent is not None and stop_reason is None and not ended:
            raise self._broke_off("the answer has no end", has_answer=content_chunks > 0)

        # Flush any unstopped tool_use blocks defensively
        for idx in sorted(blocks):
            slot = blocks[idx]
            if slot.get("type") == "tool_use" and slot.get("name") and not slot.get("_emitted"):
                raw_json = str(slot.get("input_raw") or "").strip()
                try:
                    args_obj = json.loads(raw_json) if raw_json else (slot.get("input_obj") or {})
                except json.JSONDecodeError:
                    args_obj = {"_raw_arguments": raw_json}
                completed_tools.append({
                    "id": slot["id"],
                    "name": slot["name"].strip(),
                    "arguments": args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                })

        if completed_tools:
            # Thinking stands first in a reply. Where it did not, or is not whole, the next request goes without it.
            in_front = sorted(thinking_blocks) == sorted(blocks)[: len(thinking_blocks)]
            if sent and thinking_blocks and in_front and all(_seal(b) for b in thinking_blocks.values()):
                self._remember_thinking(sent, [thinking_blocks[i] for i in sorted(thinking_blocks)], completed_tools)
            yield {"type": "tool_calls", "tool_calls": completed_tools}

        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        eff_comp = completion_tokens or (think_toks + content_chunks)
        norm_reason = (
            "length"
            if stop_reason == "max_tokens"
            else ("tool_calls" if stop_reason == "tool_use" else (stop_reason or "stop"))
        )
        yield {
            "type": "done",
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": eff_comp,
            "think_tokens": think_toks,
            "decode_tps": round(eff_comp / gen_s, 1),
            "finish_reason": norm_reason,
            "cutoff": norm_reason == "length",
            "max_tokens": int(max_tokens),
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_create_tokens,
            **_named(prompt_tokens + cache_read_tokens + cache_create_tokens, cache_read_tokens, completion_tokens),
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        timeout_s: float = 600.0,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        self._need_key()
        model = model_id or self.default_model

        def build(with_memory: bool) -> dict[str, Any]:
            return self.build_messages_payload(
                model_id=model_id,
                messages=messages,
                checkpoint_id=checkpoint_id,
                max_tokens=max_tokens,
                tools=tools,
                stream=True,
                with_memory=with_memory,
                own_sampling=own_sampling,
            )

        def request(body: dict[str, Any]) -> urllib.request.Request:
            return urllib.request.Request(
                f"{self.base_url}/v1/messages",
                data=json.dumps(body).encode("utf-8"),
                headers=self.build_headers(),
                method="POST",
            )

        resp, payload = _open_with_memory(
            build, request, timeout_s, self._limits, model, ("max_tokens",), self._refusal(model)
        )
        yield from self._events(resp, lambda lines: self.parse_sse_lines(lines, max_tokens=payload["max_tokens"], sent=payload))

    def health(self) -> dict[str, Any]:
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models", headers=self.build_headers())
            with open_here(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data") or []
                mid = models[0]["id"] if models else self.default_model
                return {
                    "live": True,
                    "adapter": self.name,
                    "model_id": mid,
                    "endpoint": self.base_url,
                    "capabilities": self.capabilities(),
                    "gpu_metrics": {},
                }
        except Exception as exc:
            return {
                "live": False,
                "adapter": self.name,
                "model_id": self.default_model,
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "error": str(exc),
                "gpu_metrics": {},
            }


_NO_SIGNATURE = "skip_thought_signature_validator"  # Google's own word for a call that did not come from this model
# Reasons to stop that mean: not this answer (page `api/generate-content`, FinishReason).
_GEMINI_DECLINES = ("SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "ESCALATION")
# How KVDeck's own notices to the model begin. Anything else that a user says is the person's.
_A_NOTICE = re.compile(r"\[(?:TOOL_RESULT |TOOL_PARSE_ERROR|HARNESS CHECKPOINT|OUTPUT CEILING REACHED|USER UPDATE |file_changed |Result of )")
_OWN_CALL_ID = "gem_fc_"  # an id that KVDeck gave because the API gave none


def _gemini_wants_signatures(model: str) -> bool:
    """Gemini 3 and later refuse a call without its thought signature. The names 2.5 Pro and 2.5 Flash lead to such models now."""
    return "gemini-" in model and not re.search(r"gemini-(1|2\.0|2\.5-flash-lite)", model)


class GeminiAdapter(CloudAdapter):
    """Native Google Gemini `generateContent` / `streamGenerateContent` adapter (pure stdlib `urllib.request`)."""

    name: str = "gemini"

    def _input_limit_in(self, model: str, said: Mapping[str, Any]) -> int:
        """https://aistudio.google.com/api-reference/models: "Maximum number of input tokens allowed for this model", read on
        December 24, 2026."""
        return int(said.get("inputTokenLimit") or 0)

    def __init__(
        self,
        *,
        base_url: str = "https://generativelanguage.googleapis.com",
        api_key: str = "",
        default_model: str = GEMINI_DEFAULT_MODEL,
        api_version: str = "v1beta",
        brick_ns: str = "gem",
        is_thinking_model: bool = True,
    ) -> None:
        eff_key = api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        super().__init__(
            base_url=base_url,
            api_key=eff_key,
            default_model=default_model,
            brick_ns=brick_ns,
            provider="gemini",
            supports_prefix_cache_control=True,
            is_thinking_model=is_thinking_model,
        )
        self.api_key = eff_key
        self.api_version = str(api_version or "v1beta").strip("/")
        self._MODELS_AT = f"{self.api_version}/models"
        self._memory = _ReplyMemory()
        self.forget_thinking = self._memory.forget  # when something that the model had read is left out now
        self._limits = OutputLimits(GEMINI)

    def build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        return headers

    @staticmethod
    def _convert_tools(tools: Optional[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
        decls: list[dict[str, Any]] = []
        for tool in tools or ():
            if not isinstance(tool, Mapping):
                continue
            if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
                fn = tool["function"]
                name = str(fn.get("name") or "").strip()
                desc = str(fn.get("description") or "")
                params = dict(fn.get("parameters") or {"type": "object", "properties": {}})
            else:
                name = str(tool.get("name") or "").strip()
                desc = str(tool.get("description") or "")
                params = dict(
                    tool.get("parameters")
                    or tool.get("input_schema")
                    or tool.get("schema")
                    or {"type": "object", "properties": {}}
                )
            if name:
                decls.append({
                    "name": name,
                    "description": desc,
                    "parameters": params,
                })
        return [{"functionDeclarations": decls}] if decls else []

    def build_generate_payload(
        self,
        model_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint_id: Optional[str] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        with_memory: bool = True,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Build a genuine Gemini `generateContent` / `streamGenerateContent` payload.

        The agent's calls become `functionCall` parts, with the thought signature they came with (`with_memory=False`:
        forget it), and their results `functionResponse` parts of the next user turn, in the same order."""
        model = str(model_id or self.default_model).strip()
        gem_tools = self._convert_tools(tools)
        eff_max = self.output_allowance(model, max_tokens)
        sys_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        if checkpoint_id and checkpoint_id in self._checkpoints:
            with self._lock:
                bids = self._checkpoints.get(checkpoint_id, [])
                sys_p = ""
                chunks: list[str] = []
                for bid in bids:
                    b = self._bricks.get(bid)
                    if b:
                        if not sys_p and b.get("system_prompt"):
                            sys_p = str(b["system_prompt"])
                        chunks.append(str(b["body_text"]))
            if sys_p:
                sys_parts.append({"text": sys_p})
            if chunks:
                contents.append({"role": "user", "parts": [{"text": "\n".join(chunks)}]})
                contents.append({"role": "model", "parts": [{"text": "Workspace context bricks mounted."}]})

        def add(role: str, parts: list[dict[str, Any]]) -> None:
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})

        def add_text(role: str, text: str) -> None:
            if not text.strip():
                return
            answered = contents[-1]["parts"][-1].get("functionResponse") if contents and role == "user" else None
            if answered and not _A_NOTICE.match(text.lstrip()):
                # The person says something new after a run that had stopped: a turn of its own, not part of a file's text.
                said = "[I read the new message and go on.]" if mailbox.is_message(text) else "[The run ended here, without an answer.]"
                contents.append({"role": "model", "parts": [{"text": said}]})
                add(role, [{"text": text}])
            elif answered:  # a notice that follows a result belongs at the end of it, says Google, not in a part of its own
                (kind, said), = answered["response"].items()
                answered["response"] = {kind: f"{said}\n\n{text}"}
            else:
                add(role, [{"text": text}])

        chat: list[Mapping[str, Any]] = []
        for msg in messages:
            if str(msg.get("role") or "user").strip().lower() != "system":
                chat.append(msg)
            elif (text_val := _plain_text(msg.get("content"))).strip():
                sys_parts.append({"text": text_val})

        declared = {d["name"] for t in gem_tools for d in t["functionDeclarations"]}
        for turn in _paired_turns(chat, str):
            calls = turn.get("calls") or []
            if calls and gem_tools:
                if not contents:
                    add("user", [{"text": "Continue."}])  # a call must follow a turn of the user
                add_text("model", turn["text"])
                record = self._memory.find(model, calls, forget=not with_memory)
                signatures = list(record["signatures"]) if record else []
                if not (signatures and signatures[0]) and _gemini_wants_signatures(model):
                    signatures[:1] = [_NO_SIGNATURE]
                names = [c["name"] if c["name"] in declared else re.sub(r"[^a-zA-Z0-9_-]", "_", c["name"])[:128] for c in calls]
                own_ids = [{} if c["given_id"].startswith(_OWN_CALL_ID) else {"id": c["id"]} for c in calls]
                add("model", [
                    {"functionCall": {"name": name, "args": c["arguments"], **own_id}, **({"thoughtSignature": signed} if signed else {})}
                    for c, name, own_id, signed in zip(calls, names, own_ids, signatures + [None] * len(calls))
                ])
                add("user", [
                    {"functionResponse": {"name": name, "response": {"error" if c["failed"] else "output": c["result"]}, **own_id}}
                    for c, name, own_id in zip(calls, names, own_ids)
                ])
                continue
            add_text("model" if turn["role"] in ("assistant", "model") else "user", turn["text"])
            if calls:  # nothing says that calls are taken when no tool is declared
                add_text("model", "\n".join(f"[Called {c['name']} with {json.dumps(c['arguments'], ensure_ascii=False)}]" for c in calls))
                add_text("user", "\n\n".join(f"[Result of {c['name']}]\n{c['result']}" for c in calls))

        if not contents:
            contents = [{"role": "user", "parts": [{"text": ""}]}]

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": eff_max,
            },
        }
        if sys_parts:
            payload["systemInstruction"] = {"parts": sys_parts}
        if own_sampling:
            names = {"temperature": "temperature", "top_p": "topP", "top_k": "topK"}
            payload["generationConfig"].update((names[k], v) for k, v in sampling_for(model, own=own_sampling).items() if k in names)
        if gem_tools:
            payload["tools"] = gem_tools
        return payload

    def parse_generate_response(
        self,
        data: Mapping[str, Any],
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        """Parse a single non-streaming Gemini `generateContent` JSON response into KVDeck events."""
        return self.parse_sse_lines([f"data: {json.dumps(dict(data))}"], max_tokens=max_tokens)

    def parse_sse_lines(
        self,
        lines: Sequence[str | bytes] | Iterator[str | bytes],
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        remember_for: Optional[str] = None,
    ) -> Iterator[dict[str, Any]]:
        """Parse Gemini `streamGenerateContent?alt=sse` SSE chunks into KVDeck events.

        `remember_for`: the model that answers; then the thought signatures of its calls are remembered for the next request."""
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        think_toks = 0
        content_chunks = 0
        prompt_tokens = 0
        completion_tokens = 0
        reported_think_tokens = 0
        cached_tokens = 0
        finish_reason: Optional[str] = None
        ended = False
        collected_calls: list[dict[str, Any]] = []
        signatures: list[Optional[str]] = []
        reply_id = uuid.uuid4().hex[:12]

        for raw_line in lines:
            if isinstance(raw_line, (bytes, bytearray)):
                line = raw_line.decode("utf-8", errors="replace").strip()
            else:
                line = str(raw_line).strip()
            if not line:
                continue
            if line.startswith("data:"):
                chunk = line[5:].strip()
            elif line.startswith("{"):
                chunk = line
            else:
                continue
            if not chunk or chunk == "[DONE]":
                ended = ended or bool(chunk)
                continue
            try:
                ev = json.loads(chunk)
            except json.JSONDecodeError:
                continue

            if ev.get("error"):
                raise self._broke_off(ev["error"], has_answer=content_chunks > 0)
            blocked = (ev.get("promptFeedback") or {}).get("blockReason") or ""
            if blocked:
                raise CloudTrouble(declined(who_answers(self.name, self.base_url), str(blocked).lower()))
            usage = ev.get("usageMetadata") or {}
            if usage.get("promptTokenCount") is not None:
                prompt_tokens = int(usage["promptTokenCount"])
            if usage.get("candidatesTokenCount") is not None:
                completion_tokens = int(usage["candidatesTokenCount"])
            if usage.get("thoughtsTokenCount") is not None:
                reported_think_tokens = int(usage["thoughtsTokenCount"])
            cached_tokens = int(usage.get("cachedContentTokenCount") or cached_tokens)

            candidates = ev.get("candidates") or []
            if not candidates:
                continue
            cand = candidates[0]
            if cand.get("finishReason"):
                finish_reason = str(cand["finishReason"])
            parts = ((cand.get("content") or {}).get("parts")) or []
            for part in parts:
                if not isinstance(part, Mapping):
                    continue
                if "functionCall" in part and isinstance(part["functionCall"], Mapping):
                    fc = part["functionCall"]
                    fname = str(fc.get("name") or "").strip()
                    fargs = fc.get("args")
                    if fname:
                        if first_t is None:
                            first_t = time.perf_counter()
                            yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                        collected_calls.append({
                            "id": str(fc.get("id") or f"{_OWN_CALL_ID}{reply_id}_{len(collected_calls)}"),
                            "name": fname,
                            "arguments": dict(fargs) if isinstance(fargs, Mapping) else {},
                        })
                        signatures.append(part.get("thoughtSignature") or None)
                elif part.get("text"):
                    txt = str(part["text"])
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    if part.get("thought") is True:
                        think_toks += 1
                        yield {"type": "think", "delta": txt, "tokens": think_toks}
                    else:
                        content_chunks += 1
                        yield {"type": "content", "delta": txt}

        if finish_reason in _GEMINI_DECLINES:
            raise CloudTrouble(declined(who_answers(self.name, self.base_url), str(finish_reason).lower()))
        if remember_for and finish_reason is None and not ended:
            raise self._broke_off("the answer has no end", has_answer=content_chunks > 0)

        if collected_calls:
            if remember_for and any(signatures):
                self._memory.keep(remember_for, collected_calls, {"signatures": signatures})
            yield {"type": "tool_calls", "tool_calls": collected_calls}

        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        eff_think = reported_think_tokens or think_toks
        eff_comp = completion_tokens or (think_toks + content_chunks)
        norm_reason = (
            "length"
            if str(finish_reason or "").upper() == "MAX_TOKENS"
            else ("tool_calls" if collected_calls and not content_chunks else str(finish_reason or "stop").lower())
        )
        yield {
            "type": "done",
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": eff_comp,
            "think_tokens": eff_think,
            "decode_tps": round(eff_comp / gen_s, 1),
            "finish_reason": norm_reason,
            "cutoff": norm_reason == "length",
            "max_tokens": int(max_tokens),
            **_named(prompt_tokens, cached_tokens, completion_tokens + reported_think_tokens),  # Google counts thinking apart
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        timeout_s: float = 600.0,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        self._need_key()
        eff_model = str(model_id or self.default_model).strip()
        encoded_model = urllib.parse.quote(eff_model, safe="-_.:")
        url = f"{self.base_url}/{self.api_version}/models/{encoded_model}:streamGenerateContent?alt=sse"

        def build(with_memory: bool) -> dict[str, Any]:
            return self.build_generate_payload(
                model_id=eff_model,
                messages=messages,
                checkpoint_id=checkpoint_id,
                max_tokens=max_tokens,
                tools=tools,
                with_memory=with_memory,
                own_sampling=own_sampling,
            )

        def request(body: dict[str, Any]) -> urllib.request.Request:
            return urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=self.build_headers(), method="POST")

        resp, payload = _open_with_memory(
            build, request, timeout_s, self._limits, eff_model, ("generationConfig", "maxOutputTokens"), self._refusal(eff_model)
        )
        most = payload["generationConfig"]["maxOutputTokens"]
        yield from self._events(resp, lambda lines: self.parse_sse_lines(lines, max_tokens=most, remember_for=eff_model))

    def health(self) -> dict[str, Any]:
        try:
            url = f"{self.base_url}/{self.api_version}/models"
            req = urllib.request.Request(url, headers=self.build_headers())
            with open_here(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("models") or []
                mid = str(models[0].get("name") or self.default_model) if models else self.default_model
                return {
                    "live": True,
                    "adapter": self.name,
                    "model_id": mid,
                    "endpoint": self.base_url,
                    "capabilities": self.capabilities(),
                    "gpu_metrics": {},
                }
        except Exception as exc:
            return {
                "live": False,
                "adapter": self.name,
                "model_id": self.default_model,
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "error": str(exc),
                "gpu_metrics": {},
            }


HELIOS, LLAMA_CPP = "helios", "llama_cpp"
SERVICE_WORDS = {
    "helios": HELIOS, "flare": HELIOS, "llama_cpp": LLAMA_CPP, "llama-cpp": LLAMA_CPP, "llamacpp": LLAMA_CPP,
    "openai": OPENAI, "anthropic": CLAUDE, "claude": CLAUDE, "gemini": GEMINI, "google": GEMINI,
}
# Open models whose full names begin like a service: a server of one's own may well have them.
_FULL_NAME = re.compile(r"google/(?!gemini)|openai/gpt-oss", re.I)
HOW_NAMES_ARE_READ = (
    "/model NAME changes only the model and stays with the service, address and key in use (`claude...` and `gemini...` alone mean "
    "Claude and Gemini only while questions go to an official address of OpenAI, Claude or Gemini)"
)
OTHER_SERVICES = (
    "With helios/, llama_cpp/, openai/, anthropic/ or gemini/ in front it goes to that service: at the address that you have named for "
    "it in this talk, or else at its usual one (OPENAI_BASE_URL, ANTHROPIC_BASE_URL or GOOGLE_GEMINI_BASE_URL if set, or the official one). "
    "--base-url ADDRESS leads elsewhere."
)


def body_of(adapter: Any) -> Any:
    """The adapter that answers ordinary questions."""
    return adapter.local_adapter if isinstance(adapter, HybridOracleAdapter) else adapter


def service_of(adapter: Any) -> str:
    """The service whose language an adapter speaks. Empty: a model without a server, or an adapter of another kind."""
    from kvlink.studio.llama_adapter import LlamaCppAdapter

    kinds = ((AnthropicAdapter, CLAUDE), (GeminiAdapter, GEMINI), (OpenAIFallbackAdapter, OPENAI), (HeliosAdapter, HELIOS), (LlamaCppAdapter, LLAMA_CPP))
    return next((service for kind, service in kinds if isinstance(adapter, kind)), "")


def split_model_spec(spec: str, in_use: Any = None) -> tuple[str, str]:
    """`(service, model)` of what a person has typed. The service is empty if nothing says which one is meant.

    `in_use`: the adapter in use during a talk. A name without a service's word stays with it, so that no text goes to
    another service only because of a name. Only an official address cannot have the names of others: there `claude...` and
    `gemini...` alone are a short form."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError(f"Model spec must be non-empty (e.g. 'anthropic/{CLAUDE_DEFAULT_MODEL}', 'gemini/{GEMINI_DEFAULT_MODEL}', 'helios/qwen4')")
    now = service_of(in_use)
    own_server = in_use is not None and not (now in OFFICIAL_ADDRESSES and is_official(now, in_use.base_url))
    word, _, model = raw.partition("/")
    service = SERVICE_WORDS.get(word.strip().lower(), "")
    if service and not (own_server and _FULL_NAME.match(raw)):
        return service, model.strip()
    if not own_server:
        for beginning, service in (("claude", CLAUDE), ("gemini", GEMINI)):
            if raw.lower().startswith(beginning):
                return service, raw
    if in_use is not None and not now:
        raise ValueError(f"A name alone cannot change the model here. Name the service too: {', '.join(ADDRESS_VARIABLES)}, helios or llama_cpp, as in openai/{raw}.")
    return now, raw


def outside_service(spec: str) -> str:
    """OpenAI, Claude or Gemini, if a person has typed its word in front of the model. A name alone says nothing, and `openai/gpt-oss-20b`
    or `google/gemma-...` is the full name of an open model, which a server at home may have."""
    word, slash, _ = str(spec or "").strip().partition("/")
    service = SERVICE_WORDS.get(word.strip().lower(), "")
    return service if slash and service in OFFICIAL_ADDRESSES and not _FULL_NAME.match(spec.strip()) else ""


def create_adapter_from_spec(
    spec: str,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    is_thinking_model: bool = True,
) -> Any:
    """Resolve a provider/model spec (`helios/...`, `openai/...`, `anthropic/...`, `gemini/...`, `llama_cpp/...`) into a live adapter.

    A name without a service's word is asked at `base_url`, in OpenAI's language. Without an address it is refused: only
    a person can say that text may go to an outside service. During a talk `KVOSRuntime.switch_model` knows the one in use."""
    provider, model_id = split_model_spec(spec)
    if not provider and base_url:
        provider = OPENAI

    def named(key: str) -> tuple[str, str]:
        """The model, and which one KVDeck took if the person has named none."""
        from kvlink.studio.cloud_lists import preset

        found, said = (model_id, "") if model_id else preset(provider, base_url or usual_address(provider), key)
        return found or DEFAULT_MODELS[provider], said

    if provider == HELIOS:
        adapter = HeliosAdapter(base_url=base_url or "http://127.0.0.1:8010")
        if model_id:
            adapter._last_model_id = model_id
            adapter.default_model = model_id
        return adapter

    if provider == LLAMA_CPP:
        from kvlink.studio.llama_adapter import LlamaCppAdapter

        adapter = LlamaCppAdapter(base_url=base_url or "http://127.0.0.1:8080")
        if model_id:
            adapter.default_model = model_id
        return adapter

    if provider == CLAUDE:
        eff_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        model, said = named(eff_key)
        adapter = AnthropicAdapter(
            base_url=base_url or usual_address(CLAUDE),
            api_key=eff_key,
            default_model=model,
            is_thinking_model=is_thinking_model,
        )
        adapter.preset_said = said
        return adapter

    if provider == GEMINI:
        eff_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", ""))
        )
        model, said = named(eff_key)
        adapter = GeminiAdapter(
            base_url=base_url or usual_address(GEMINI),
            api_key=eff_key,
            default_model=model,
            is_thinking_model=is_thinking_model,
        )
        adapter.preset_said = said
        return adapter

    if provider == OPENAI:
        eff_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        model, said = named(eff_key or os.environ.get("OPENAI_API_KEY", ""))  # as the adapter does it
        adapter = OpenAIFallbackAdapter(
            base_url=base_url or usual_address(OPENAI),
            api_key=eff_key,
            default_model=model,
            provider="openai",
            is_thinking_model=is_thinking_model,
        )
        adapter.preset_said = said
        adapter.address_by_variable = not base_url and bool(os.environ.get(ADDRESS_VARIABLES[OPENAI]))
        return adapter

    raise ValueError(
        f"Unsupported provider in model spec {spec!r}; put the service in front, one of "
        "['helios', 'openai', 'anthropic', 'gemini', 'llama_cpp'], as in 'openai/NAME', or name an address"
    )


class HybridOracleAdapter:
    """Ring 2 HYBRID adapter pairing a local KV-native body with a cloud TEXT_API oracle."""

    name: str = "hybrid_oracle"

    def takes_thinking(self, model: str) -> bool:
        return False  # a service answers here

    def __init__(
        self,
        local_adapter: Any,
        oracle_adapter: Any,
        *,
        name: Optional[str] = None,
    ) -> None:
        self.local_adapter = local_adapter
        self.oracle_adapter = oracle_adapter
        if name:
            self.name = str(name)
        else:
            local_name = getattr(local_adapter, "name", "local")
            oracle_name = getattr(oracle_adapter, "name", "oracle")
            self.name = f"hybrid:{local_name}+{oracle_name}"

    def capability(self) -> BackendCapability:
        local_cap = infer_backend_capability(self.local_adapter)
        return BackendCapability(
            tier=BackendTier.HYBRID,
            adapter_name=self.name,
            native_kv_bricks=local_cap.native_kv_bricks,
            supports_kv_offload=local_cap.supports_kv_offload,
            supports_cuda_gdn_ortho=local_cap.supports_cuda_gdn_ortho,
            supports_inline_brick_ids=local_cap.supports_inline_brick_ids,
            supports_prefix_cache_control=True,
            supports_native_tool_calls=local_cap.supports_native_tool_calls,
            supports_oracle_escalation=True,
            is_thinking_model=local_cap.is_thinking_model,
            default_max_tokens=local_cap.default_max_tokens,
            min_max_tokens=local_cap.min_max_tokens,
            kv_page_tokens=local_cap.kv_page_tokens,
            max_parallel_lanes=local_cap.max_parallel_lanes,
        )

    def capabilities(self) -> dict[str, Any]:
        base = dict(self.local_adapter.capabilities()) if callable(getattr(self.local_adapter, "capabilities", None)) else {}
        base["adapter"] = self.name
        base["tier"] = BackendTier.HYBRID.value
        base["supports_oracle_escalation"] = True
        base["oracle_adapter"] = getattr(self.oracle_adapter, "name", "oracle")
        return base

    def __getattr__(self, item: str) -> Any:
        return getattr(self.local_adapter, item)


def total_tokens_pos(n: int) -> bool:
    return n > 0


def total_tokens_val(n: int) -> int:
    return int(n)
