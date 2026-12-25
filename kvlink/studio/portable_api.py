"""Codex Astra 6.3 Unified Portable Headless API Contract Primitives.

Pure Python stdlib (ZERO eager `torch` or third-party imports) powering the
portable headless Studio backend contract so fresh multi-concept Web UIs
(Calm Chat, Precision Lab, Live Audio Instrument, TUI, external SDKs) can build
cleanly against one typed, honest, versioned backend:

  1. `compute_studio_capabilities()` (`GET /api/studio/capabilities`):
     Computes operational capability tier (`tier_0_http` | `tier_1_native_kv` |
     `tier_2_direct_neural_audio`) strictly from individually verified live
     capabilities while preserving internal `BackendTier` (`text_api` | `hybrid`
     | `kv_native`) as topology metadata.
  2. Canonical 4-Layer `.kvcore/` Translation (`00_core / 01_soul / 02_episodic
     / 03_indexed`) + Soul-Only Switch using `compose_cores()` OS semantics.
  3. `UnifiedEventJournal` & `normalize_event_kind()`:
     Single typed stream event envelope (`event_id`, `cursor`, `session_id`,
     `turn_id`, `workspace_revision`, `kind`, `ts`, `payload`) with bounded
     ring-buffer replay (`?after_cursor=<n>` / `Last-Event-ID`) and principal
     filtering.
  4. `compute_effective_config()`:
     Request-level vs effective/acknowledged config values with honest override,
     unsupported, and restart-required status metadata.
  5. `build_immutable_workspace_manifest()` & `build_comparison_isolation_receipt()`:
     Immutable workspace revision pinning, explicit cache isolation namespaces,
     and honest sequential single-GPU fairness metadata
     (`execution_order="sequential_no_contention"`).
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Collection, Mapping, Optional, Sequence

from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    infer_backend_capability,
    select_compose_mode_for_k,
)
from kvlink.model_settings import OWN_KEYS, sampling_for
from kvlink.studio.config_registry import FIELD_BY_KEY as CONFIG_FIELDS_BY_KEY
from kvlink.studio.forget_words import about, strings, without
from kvlink.studio.memory_core import (
    HARD_FLOOR_CORE_MAX_TOKENS,
    MemoryCore,
    SoulBasis,
    compose_cores,
    load_checkpoint as load_memory_core_checkpoint,
    resolve_soul_preset,
    save_checkpoint as save_memory_core_checkpoint,
)

CANONICAL_KVCORE_LAYERS: tuple[str, ...] = (
    "00_core",
    "01_soul",
    "02_episodic",
    "03_indexed",
)

LEGACY_TO_CANONICAL_EVENT_KIND: dict[str, str] = {
    "connected": "session.connected",
    "state_sync": "state.patch",
    "file_saved": "state.patch",
    "mount": "brick.bound",
    "kv_mount": "brick.bound",
    "kv_evict": "brick.evicted",
    "ttl_evicted": "brick.evicted",
    "kv_offload": "brick.residency.changed",
    "kv_reload": "brick.residency.changed",
    "sigkv_hotswap": "brick.replaced",
    "memory_diff": "memory.updated",
    "soul_swapped": "soul.swapped",
    "content": "generation.text.delta",
    "token": "generation.text.delta",
    "think": "generation.reasoning.delta",
    "reasoning": "generation.reasoning.delta",
    "ttft": "generation.first_token",
    "done": "turn.completed",
    "cancelled": "turn.cancelled",
    "aborted": "turn.cancelled",
    "timeout": "turn.timed_out",
    "error": "turn.failed",
    "tool_call": "tool.requested",
    "tool_stream": "tool.output",
    "tool_result": "tool.completed",
    "tool_parse_error": "tool.failed",
    "approval_required": "approval.requested",
    "approval_resolved": "approval.resolved",
    "perf_sample": "metrics.sample",
    "entropy": "metrics.sample",
    "loop_telemetry": "guard.triggered",
    "audit_alert": "watchdog.alert",
    "undo_event": "state.patch",
    "swarm_lane_tick": "comparison.step.completed",
    "timeline_span_start": "turn.started",
    "timeline_span_end": "turn.completed",
    "agent_abort_requested": "turn.cancelled",
    "agent_amendment_queued": "turn.updated",
    "agent_followup_queued": "turn.updated",
    "agent_message": "turn.updated",
    "webmcp_dispatch": "tool.requested",
    "webmcp_tools_updated": "tool.discovered",
}

RESTRICTED_NON_HUMAN_LEGACY_EVENTS: frozenset[str] = frozenset(
    {
        "audit_alert",
        "notice",  # can name hidden files
        "approval_required",
        "approval_resolved",
        "undo_event",
        "sigkv_hotswap",
        "swarm_lane_tick",
    }
)

RESTRICTED_NON_HUMAN_CANONICAL_KINDS: frozenset[str] = frozenset(
    {
        "watchdog.alert",
        "approval.requested",
        "approval.resolved",
        "brick.replaced",
    }
)


def _iso_utc(ts: Optional[float] = None) -> str:
    t = time.time() if ts is None else float(ts)
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_event_kind(event_type: str) -> str:
    """Map legacy Studio/Chat/Coding/Arena event names into the unified dotted taxonomy."""
    raw = str(event_type or "").strip()
    if not raw:
        return "state.patch"
    if "." in raw:
        return raw
    return LEGACY_TO_CANONICAL_EVENT_KIND.get(raw, f"studio.{raw}")


def build_unified_event_envelope(
    *,
    cursor: int,
    event_type: str,
    payload: Mapping[str, Any],
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    workspace_revision: int = 0,
    ts: Optional[float] = None,
) -> dict[str, Any]:
    """Construct a single typed Codex Astra v1 stream event envelope."""
    now_ts = round(time.time() if ts is None else float(ts), 4)
    raw_type = str(event_type or "state_sync").strip() or "state_sync"
    kind = normalize_event_kind(raw_type)
    eff_sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else "global"
    eff_tid = str(turn_id).strip() if turn_id is not None and str(turn_id).strip() else None
    clean_payload = dict(payload or {})
    return {
        "schema": "kvdeck.event.v1",
        "event_id": f"evt_{int(cursor)}",
        "cursor": int(cursor),
        "seq": int(cursor),
        "session_id": eff_sid,
        "turn_id": eff_tid,
        "workspace_revision": int(workspace_revision),
        "kind": kind,
        "legacy_type": raw_type,
        "ts": now_ts,
        "timestamp_utc": _iso_utc(now_ts),
        "payload": clean_payload,
    }


class UnifiedEventJournal:
    """Thread-safe bounded ring-buffer event journal with monotonic durable cursors & replay."""

    def __init__(self, *, capacity: int = 2048) -> None:
        self.capacity = max(16, int(capacity))
        self._lock = threading.Lock()
        self._cursor: int = 0
        self._ring: deque[dict[str, Any]] = deque(maxlen=self.capacity)

    @property
    def latest_cursor(self) -> int:
        with self._lock:
            return self._cursor

    @property
    def oldest_cursor(self) -> int:
        with self._lock:
            if not self._ring:
                return 0
            return int(self._ring[0]["cursor"])

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        workspace_revision: int = 0,
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._cursor += 1
            cur = self._cursor
            env = build_unified_event_envelope(
                cursor=cur,
                event_type=event_type,
                payload=payload,
                session_id=session_id,
                turn_id=turn_id,
                workspace_revision=workspace_revision,
                ts=ts,
            )
            self._ring.append(env)
            return dict(env)

    def forget(self, names: Collection[str], texts: Collection[bytes]) -> None:
        """What these files are about leaves the questions and the steps of the undo list, and their text every event."""
        with self._lock:
            said = [s for e in self._ring for s in strings(e.get("payload"))]
            hit, has_text = about(names, texts, said), about((), texts, said)
            for e in self._ring:
                own = e.get("legacy_type") in ("approval_required", "undo_event")
                e["payload"] = without(e.get("payload"), hit if own else has_text)

    @staticmethod
    def is_visible_to_principal(envelope: Mapping[str, Any], principal: str) -> bool:
        if str(principal or "").strip().lower() == "human":
            return True
        legacy = str(envelope.get("legacy_type") or "")
        kind = str(envelope.get("kind") or "")
        if legacy in RESTRICTED_NON_HUMAN_LEGACY_EVENTS:
            return False
        if kind in RESTRICTED_NON_HUMAN_CANONICAL_KINDS:
            return False
        return True

    def replay_after(
        self,
        after_cursor: int,
        *,
        session_id: Optional[str] = None,
        principal: str = "agent",
        limit: int = 512,
    ) -> dict[str, Any]:
        """Return all authorized events strictly after `after_cursor`, flagging ring eviction gaps."""
        req_after = max(0, int(after_cursor))
        eff_sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else None
        max_items = max(1, min(self.capacity, int(limit)))

        with self._lock:
            latest = self._cursor
            oldest = int(self._ring[0]["cursor"]) if self._ring else 0
            snapshot = list(self._ring)

        resync_required = bool(req_after > 0 and oldest > 0 and req_after < (oldest - 1))
        out: list[dict[str, Any]] = []
        for env in snapshot:
            if int(env["cursor"]) <= req_after:
                continue
            if eff_sid is not None and env.get("session_id") not in (eff_sid, "global"):
                continue
            if not self.is_visible_to_principal(env, principal):
                continue
            out.append(dict(env))
            if len(out) >= max_items:
                break

        return {
            "ok": True,
            "schema": "kvdeck.events.replay.v1",
            "after_cursor": req_after,
            "latest_cursor": latest,
            "oldest_cursor": oldest,
            "resync_required": resync_required,
            "count": len(out),
            "events": out,
        }


# ---------------------------------------------------------------------------
# P1.6 + Section 2.1: Honest Operational Capability Discovery
# ---------------------------------------------------------------------------


def _feature_entry(
    state: str,
    evidence: str,
    *,
    verified: bool = False,
    reason: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "state": str(state),
        "evidence": str(evidence),
        "verified": bool(verified),
    }
    if reason:
        entry["reason"] = str(reason)
    if extra:
        entry.update(dict(extra))
    return entry


def compute_studio_capabilities(
    kernel: Any,
    *,
    view: Any = None,
    chimera: Any = None,
    sidecar_orchestrator: Any = None,
) -> dict[str, Any]:
    """Compute operational capability tier strictly from individually verified live capabilities.

    Operational tiers (Codex Astra Section 2.1):
      - `tier_0_http` (0): Ordinary HTTP chat, `.kvcore/` persistence, KQL/memory search.
      - `tier_1_native_kv` (1): Live verified physical `.kvb` mounting / native KV runtime.
      - `tier_2_direct_neural_audio` (2): Live verified Direct Neural Audio embedding spans +
        live duplex floor control + device-verified recurrent rollback.

    Internal `BackendTier` (`text_api` | `hybrid` | `kv_native`) is preserved verbatim as
    topology metadata under `deployment.adapter_tier` / `deployment.backend_tier`.
    """
    adapter = getattr(kernel, "adapter", None)
    bcap = infer_backend_capability(adapter)

    health: dict[str, Any] = {}
    if adapter is not None and callable(getattr(adapter, "health", None)):
        try:
            h = adapter.health()
            if isinstance(h, Mapping):
                health = dict(h)
        except Exception:
            health = {}

    raw_caps: dict[str, Any] = {}
    if adapter is not None and callable(getattr(adapter, "capabilities", None)):
        try:
            c = adapter.capabilities()
            if isinstance(c, Mapping):
                raw_caps = dict(c)
        except Exception:
            raw_caps = {}
    if isinstance(health.get("capabilities"), Mapping):
        raw_caps = {**raw_caps, **dict(health["capabilities"])}

    adapter_live = bool(health.get("live", False))
    model_id = str(health.get("model_id") or getattr(adapter, "default_model", "") or "unknown")
    n_ctx = health.get("n_ctx") or health.get("max_model_len") or raw_caps.get("n_ctx") or getattr(adapter, "n_ctx", None)

    # 1. Tier 0 capabilities (always present locally on CPU, zero GPU / zero native KV needed)
    chat_live = adapter_live
    chat_feature = _feature_entry(
        "enabled" if chat_live else "configured",
        "observed" if chat_live else "claimed",
        verified=chat_live,
        reason=None if chat_live else "adapter_offline_or_unprobed",
    )
    core_feature = _feature_entry("enabled", "verified", verified=True)
    search_feature = _feature_entry("enabled", "verified", verified=True)

    # 2. Tier 1 Native KV capabilities (strictly require live native KV verification!)
    native_kv_declared = bool(bcap.native_kv_bricks and raw_caps.get("native_kv_bricks", bcap.native_kv_bricks))
    native_kv_live = bool(adapter_live and native_kv_declared)
    if native_kv_live:
        kv_mount_feature = _feature_entry("enabled", "verified", verified=True)
    elif native_kv_declared:
        kv_mount_feature = _feature_entry(
            "degraded",
            "claimed",
            verified=False,
            reason="native_kv_backend_not_live",
        )
    else:
        kv_mount_feature = _feature_entry(
            "unsupported",
            "unsupported",
            verified=False,
            reason=f"adapter_tier_{bcap.tier.value}",
        )

    offload_declared = bool(
        bcap.supports_kv_offload
        or raw_caps.get("offload_bricks")
        or raw_caps.get("supports_kv_offload")
    )
    if native_kv_live and offload_declared:
        offload_feature = _feature_entry("enabled", "observed", verified=True)
    elif offload_declared:
        offload_feature = _feature_entry("degraded", "claimed", verified=False, reason="native_kv_backend_not_live")
    else:
        offload_feature = _feature_entry("unsupported", "unsupported", verified=False)

    sigkv_declared = bool(raw_caps.get("sigkv") or raw_caps.get("supports_sigkv"))
    if native_kv_live and sigkv_declared:
        sigkv_feature = _feature_entry("enabled", "observed", verified=True)
    elif sigkv_declared:
        sigkv_feature = _feature_entry("degraded", "claimed", verified=False, reason="native_kv_backend_not_live")
    else:
        sigkv_feature = _feature_entry("unsupported", "unsupported", verified=False)

    cached_tokens_observed = bool(raw_caps.get("cached_tokens_observed", False))
    if not cached_tokens_observed and hasattr(kernel, "threads"):
        for thr in (getattr(kernel, "threads", {}) or {}).values():
            for msg in (thr.get("messages") or []):
                rec = msg.get("receipt") if isinstance(msg, Mapping) else None
                if isinstance(rec, Mapping) and rec.get("cached_tokens") is not None:
                    cached_tokens_observed = True
                    break
            if cached_tokens_observed:
                break
    cached_tokens_mode = (
        "observed"
        if cached_tokens_observed
        else ("engine_dependent" if native_kv_live else "provider_optional")
    )
    cached_tokens_feature = _feature_entry(
        "enabled" if (native_kv_live or cached_tokens_observed) else "provider_optional",
        "observed" if cached_tokens_observed else "unknown",
        verified=cached_tokens_observed,
    )

    # 3. Tier 2 Direct Neural Audio capabilities (strictly require live neural + verified rollback!)
    chimera_exec: dict[str, Any] = {}
    rollback_stat: dict[str, Any] = {}
    if chimera is not None:
        if callable(getattr(chimera, "execution_mode_summary", None)):
            try:
                chimera_exec = dict(chimera.execution_mode_summary())
            except Exception:
                chimera_exec = {}
        rb = getattr(chimera, "rollback_manager", None)
        if rb is not None and callable(getattr(rb, "status", None)):
            try:
                rollback_stat = dict(rb.status())
            except Exception:
                rollback_stat = {}

    per_organ = chimera_exec.get("per_organ_modes") if isinstance(chimera_exec.get("per_organ_modes"), Mapping) else {}
    direct_audio_live = bool(chimera_exec.get("live_neural_verified", False))
    duplex_live = bool(per_organ.get("reflex") == "live_neural")
    rollback_verified = bool(
        rollback_stat.get("verified", False)
        and rollback_stat.get("rollback_mode") == "native_verified"
    )

    if direct_audio_live:
        audio_direct_feature = _feature_entry("enabled", "verified", verified=True, extra={"execution_mode": "live_neural"})
    elif chimera is not None:
        audio_direct_feature = _feature_entry(
            "simulated",
            "claimed",
            verified=False,
            reason="loopback_or_partial_providers",
            extra={"execution_mode": str(chimera_exec.get("execution_mode") or "stub")},
        )
    else:
        audio_direct_feature = _feature_entry("unsupported", "unsupported", verified=False)

    if duplex_live:
        audio_duplex_feature = _feature_entry("enabled", "verified", verified=True)
    elif chimera is not None:
        audio_duplex_feature = _feature_entry("simulated", "claimed", verified=False, reason="cpu_loopback_reflex")
    else:
        audio_duplex_feature = _feature_entry("unsupported", "unsupported", verified=False)

    if rollback_verified:
        audio_rollback_feature = _feature_entry(
            "enabled",
            "verified",
            verified=True,
            extra={"rollback_mode": "native_verified"},
        )
    elif chimera is not None:
        audio_rollback_feature = _feature_entry(
            "simulated",
            "claimed",
            verified=False,
            reason="metadata_fallback_no_verified_device_ack",
            extra={"rollback_mode": str(rollback_stat.get("rollback_mode") or "metadata_fallback")},
        )
    else:
        audio_rollback_feature = _feature_entry("unsupported", "unsupported", verified=False)

    # Compute operational tier strictly from individually verified live capabilities
    if direct_audio_live and duplex_live and rollback_verified:
        op_tier = "tier_2_direct_neural_audio"
        op_tier_level = 2
    elif native_kv_live:
        op_tier = "tier_1_native_kv"
        op_tier_level = 1
    else:
        op_tier = "tier_0_http"
        op_tier_level = 0

    principal = str(getattr(view, "principal", "agent") if view is not None else "agent")
    sidecar_enabled = False
    if sidecar_orchestrator is not None and callable(getattr(sidecar_orchestrator, "get_config", None)):
        try:
            sc_cfg = sidecar_orchestrator.get_config()
            sidecar_enabled = bool(sc_cfg.get("enabled", False) or sc_cfg.get("tasks")) and any(
                t.get("sidecar_url") or sc_cfg.get("default_sidecar_url") for t in sc_cfg.get("tasks") or ())
        except Exception:
            sidecar_enabled = False

    return {
        "ok": True,
        "schema": "kvdeck.capabilities.v1",
        "api_version": "1.0",
        "operational_tier": op_tier,
        "operational_tier_level": op_tier_level,
        "deployment": {
            "adapter": bcap.adapter_name,
            "adapter_tier": bcap.tier.value,
            "backend_tier": bcap.tier.value,
            "topology": {
                "backend_tier": bcap.tier.value,
                "has_oracle": bool(bcap.supports_oracle_escalation),
                "has_sidecars": sidecar_enabled,
                "has_chimera_daemon": chimera is not None,
            },
            "model_id": model_id,
            "live": adapter_live,
            "kv_native_live": native_kv_live,
        },
        "limits": {
            "context_tokens": int(n_ctx) if n_ctx is not None else None,
            "default_max_tokens": int(getattr(kernel, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)),
            "minimum_reasoning_max_tokens": MIN_THINKING_MAX_TOKENS,
            "max_parallel_lanes": int(bcap.max_parallel_lanes),
            "page_tokens": int(bcap.kv_page_tokens),
        },
        "features": {
            "chat.stream": chat_feature,
            "chat.native_tools": _feature_entry(
                "enabled" if bcap.supports_native_tool_calls else "unsupported",
                "claimed" if bcap.supports_native_tool_calls else "unsupported",
                verified=bool(bcap.supports_native_tool_calls and adapter_live),
            ),
            "memory.core": core_feature,
            "memory.search": search_feature,
            "memory.soul_swap": _feature_entry("enabled", "verified", verified=True),
            "kv.logical_mount": _feature_entry("enabled", "verified", verified=True),
            "kv.native_mount": kv_mount_feature,
            "kv.offload.ram": offload_feature,
            "kv.sigkv": sigkv_feature,
            "telemetry.cached_tokens": cached_tokens_feature,
            "audio.direct": audio_direct_feature,
            "audio.duplex": audio_duplex_feature,
            "audio.gdn_restore": audio_rollback_feature,
            "compare.logical": _feature_entry("enabled", "verified", verified=True),
            "compare.native": _feature_entry(
                "enabled" if native_kv_live else "unsupported",
                "verified" if native_kv_live else "unsupported",
                verified=native_kv_live,
            ),
        },
        "telemetry": {
            "cached_tokens": cached_tokens_mode,
            "prefill_tokens": "observed" if adapter_live else "unknown",
            "gpu_memory": "observed" if (adapter_live and health.get("gpu_metrics")) else "unknown",
            "temperature": "observed" if (adapter_live and (health.get("gpu_metrics") or {}).get("temp_c") is not None) else "unknown",
        },
        "permissions": {
            "principal": principal,
            "can_mutate": principal == "human",
        },
        "links": {
            "capabilities": "/api/studio/capabilities",
            "capabilities_v1": "/api/studio/v1/capabilities",
            "effective_config": "/api/studio/config/effective",
            "events": "/api/studio/events",
            "events_replay": "/api/studio/events/replay",
            "workspace_soul": "/api/studio/workspace/soul",
            "canonical_core_layers": "/api/studio/core/layers?format=canonical",
            "compare_run": "/api/studio/compare/run",
        },
    }


# ---------------------------------------------------------------------------
# P1.4 & P1.5: Canonical 4-Layer `.kvcore/` Translation & Soul-Only Swap
# ---------------------------------------------------------------------------


def export_canonical_kvcore_layers(
    core: MemoryCore,
    *,
    legacy_layers_payload: Optional[Mapping[str, Any]] = None,
    core_status: Optional[Mapping[str, Any]] = None,
    chimera_status: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Translate `MemoryCore` into the canonical 4-layer view (`00_core / 01_soul / 02_episodic / 03_indexed`).

    Preserves full backward compatibility with legacy checkpoint files and Studio layer keys.
    """
    manifest = core.build_manifest()
    status = dict(core_status or {})
    ov = dict(core.soul.growth_policy.router_overrides or {})
    legacy_layers = dict((legacy_layers_payload or {}).get("layers") or {})

    # 00_core: identity, compatibility, manifest, growth policy & provenance
    layer_00_core = {
        "core_id": core.core_id,
        "schema_version": manifest.get("schema_version", "1.0"),
        "canonical_schema": "kvdeck.kvcore.4layer.v1",
        "created_at": core.created_at,
        "updated_at": core.updated_at,
        "core_sha256": manifest["core_sha256"],
        "layer_hashes": dict(manifest["layer_hashes"]),
        "growth_policy": {
            "default_max_tokens": int(core.soul.growth_policy.default_max_tokens),
            "hard_floor_max_tokens": HARD_FLOOR_CORE_MAX_TOKENS,
            "max_kv_tokens": getattr(core.soul.growth_policy, "max_kv_tokens", None),
            "lora_anchor": core.soul.growth_policy.lora_anchor,
            "sigreg_checkpoint_path": getattr(core.soul.growth_policy, "sigreg_checkpoint_path", None),
        },
        "manifest": manifest,
    }

    # 01_soul: persona, principles, tone, voice, behavioral policy
    if "01_soul" in legacy_layers:
        layer_01_soul = dict(legacy_layers["01_soul"])
    else:
        layer_01_soul = {
            "soul_id": core.soul.soul_id,
            "name": core.soul.name,
            "description": core.soul.description,
            "principles": list(core.soul.principles),
            "default_max_tokens": int(core.soul.growth_policy.default_max_tokens),
            "voe_tau_deadzone": round(float(ov.get("voe_tau_deadzone", status.get("voe_tau_deadzone", 0.25))), 4),
            "voe_tau_escalate": round(float(ov.get("voe_tau_escalate", 0.70)), 4),
            "voice_pack": str(ov.get("voice_pack") or "hero"),
            "lora_anchor": core.soul.growth_policy.lora_anchor,
        }

    # 02_episodic: active facts, RetconShear tombstones, causal events, lessons
    if "02_episodic" in legacy_layers:
        layer_02_episodic = dict(legacy_layers["02_episodic"])
    else:
        ch_facts = list((chimera_status or {}).get("b10_facts") or [])
        ch_tombs = list((chimera_status or {}).get("b10_tombstones") or [])
        for ev in core.history.events:
            if getattr(ev, "tainted", False):
                ch_tombs.append({
                    "key": ev.target,
                    "superseded_value": ev.change_summary,
                    "replaced_by": "[TAINTED]",
                    "reason": ev.taint_reason or "cascading_tombstone",
                    "event_id": ev.event_id,
                })
        layer_02_episodic = {
            "facts": ch_facts,
            "tombstones": ch_tombs[-32:],
            "active_events": [ev.to_dict() for ev in core.history.events if not getattr(ev, "tainted", False)][-50:],
            "events": [ev.to_dict() for ev in core.history.events[-50:]],
            "lessons_md": core.history.lessons_md,
            "tombstone_count": len(ch_tombs),
            "stale_bleed_pct": status.get("stale_bleed_pct"),
            "stale_bleed_status": status.get("stale_bleed_status", "unmeasured"),
        }

    # 03_indexed: searchable world mounts, learned reflexes, lexicon & procedural entries
    raw_lex = ov.get("lexicon") if isinstance(ov.get("lexicon"), list) else []
    raw_proc = ov.get("procedural_goodies") if isinstance(ov.get("procedural_goodies"), list) else []
    layer_03_indexed = {
        "world_mounts": {
            "workspace_root": str(getattr(core.world, "workspace_root", "") or ""),
            "mounted_bricks": list(core.world.brick_ids),
            "file_hashes": dict(getattr(core.world, "file_hashes", {}) or {}),
        },
        "reflexes": {
            "hebbian_edge_count": len(core.reflexes.hebbian_edges),
            "cow_stats": dict(core.reflexes.cow_stats),
            "step_t": int(core.reflexes.step_t),
        },
        "lexicon": {
            "terms": [dict(x) for x in raw_lex if isinstance(x, Mapping)],
            "count": len(raw_lex),
        },
        "procedural": {
            "items": [dict(x) for x in raw_proc if isinstance(x, Mapping)],
            "count": len(raw_proc),
        },
    }

    return {
        "schema": "kvdeck.kvcore.4layer.v1",
        "core_id": core.core_id,
        "soul_id": core.soul.soul_id,
        "core_sha256": manifest["core_sha256"],
        "layer_hashes": dict(manifest["layer_hashes"]),
        "layer_mapping": {
            "00_core": ["manifest.json", "growth_policy"],
            "01_soul": ["basis.json", "01_soul"],
            "02_episodic": ["l3_events.jsonl", "l3_lessons.md", "02_episodic"],
            "03_indexed": ["world_mounts.json", "reflexes.json", "03_lexicon", "04_procedural"],
        },
        "canonical_layers": {
            "00_core": layer_00_core,
            "01_soul": layer_01_soul,
            "02_episodic": layer_02_episodic,
            "03_indexed": layer_03_indexed,
        },
    }


def export_canonical_kvcore_bundle(core: MemoryCore, dest_root: str | Path, *, tag: Optional[str] = None) -> dict[str, Any]:
    """Save a backward-compatible `.kvcore/` checkpoint PLUS canonical 4-layer translation files."""
    bundle_dir = save_memory_core_checkpoint(core, dest_root, tag=tag)
    canonical = export_canonical_kvcore_layers(core)
    canon_dir = Path(bundle_dir) / "canonical_v1"
    canon_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for layer_name in CANONICAL_KVCORE_LAYERS:
        fp = canon_dir / f"{layer_name}.json"
        fp.write_text(
            json.dumps(canonical["canonical_layers"][layer_name], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written[layer_name] = str(fp)
    return {
        "ok": True,
        "bundle_dir": str(bundle_dir),
        "canonical_dir": str(canon_dir),
        "files": written,
        "core_sha256": canonical["core_sha256"],
        "layer_hashes": canonical["layer_hashes"],
    }


def import_canonical_kvcore_bundle(bundle_dir: str | Path) -> tuple[MemoryCore, dict[str, Any]]:
    """Load any `.kvcore/` bundle (legacy or canonical-augmented) and return `(MemoryCore, canonical_view)`."""
    core = load_memory_core_checkpoint(bundle_dir)
    return core, export_canonical_kvcore_layers(core)


def compose_soul_only_swap(
    current_core: MemoryCore,
    soul_spec: str | SoulBasis | Mapping[str, Any],
) -> tuple[MemoryCore, dict[str, Any]]:
    """Hot-swap ONLY `01_soul` using OS `compose_cores()` semantics without touching `02_episodic`."""
    old_soul_id = current_core.soul.soul_id
    old_sha = current_core.compute_core_sha256()
    old_layers = current_core.layer_hashes()

    if isinstance(soul_spec, SoulBasis):
        new_soul = soul_spec
    elif isinstance(soul_spec, Mapping):
        if soul_spec.get("soul_preset") or soul_spec.get("preset_id") or soul_spec.get("soul_id"):
            base_id = str(
                soul_spec.get("soul_preset")
                or soul_spec.get("preset_id")
                or soul_spec.get("soul_id")
            ).strip()
            try:
                base_soul = resolve_soul_preset(base_id)
            except Exception:
                base_soul = current_core.soul
        else:
            base_soul = current_core.soul

        new_soul_id = str(soul_spec.get("soul_id") or soul_spec.get("name") or base_soul.soul_id).strip()
        if not new_soul_id:
            raise ValueError("soul_id or name must be non-empty for soul-only swap")
        new_name = str(soul_spec.get("name") or base_soul.name or new_soul_id).strip()
        new_desc = str(
            soul_spec["description"] if "description" in soul_spec and soul_spec["description"] is not None else base_soul.description
        ).strip()
        if "principles" in soul_spec and soul_spec["principles"] is not None:
            raw_p = soul_spec["principles"]
            if isinstance(raw_p, str):
                new_principles = [ln.strip() for ln in raw_p.splitlines() if ln.strip()]
            elif isinstance(raw_p, list):
                new_principles = [str(x).strip() for x in raw_p if str(x or "").strip()]
            else:
                raise ValueError("principles must be a list of strings or newline-delimited string")
        else:
            new_principles = list(base_soul.principles)

        # Preserve lexicon/procedural router overrides stored on current soul unless explicitly replaced
        merged_overrides = dict(current_core.soul.growth_policy.router_overrides or {})
        if isinstance(base_soul.growth_policy.router_overrides, Mapping):
            for k, v in base_soul.growth_policy.router_overrides.items():
                if k not in ("lexicon", "procedural_goodies"):
                    merged_overrides[k] = v
        if isinstance(soul_spec.get("router_overrides"), Mapping):
            merged_overrides.update(dict(soul_spec["router_overrides"]))

        max_toks = int(
            soul_spec.get("default_max_tokens")
            if soul_spec.get("default_max_tokens") is not None
            else max(HARD_FLOOR_CORE_MAX_TOKENS, int(current_core.soul.growth_policy.default_max_tokens))
        )
        if max_toks < HARD_FLOOR_CORE_MAX_TOKENS:
            raise ValueError(
                f"default_max_tokens ({max_toks}) violates hard floor (>= {HARD_FLOOR_CORE_MAX_TOKENS})"
            )

        gp_cls = type(current_core.soul.growth_policy)
        new_gp = gp_cls(
            **{
                **current_core.soul.growth_policy.to_dict(),
                "default_max_tokens": max_toks,
                "router_overrides": merged_overrides,
            }
        )
        new_soul = SoulBasis(
            soul_id=new_soul_id,
            name=new_name,
            description=new_desc,
            principles=new_principles,
            growth_policy=new_gp,
        )
    else:
        preset_name = str(soul_spec or "").strip()
        if not preset_name:
            raise ValueError("soul preset or soul specification is required")
        resolved = resolve_soul_preset(preset_name)
        # Preserve indexed lexicon & procedural goodies stored in router_overrides
        merged_overrides = dict(resolved.growth_policy.router_overrides or {})
        for k in ("lexicon", "procedural_goodies"):
            if k in (current_core.soul.growth_policy.router_overrides or {}):
                merged_overrides[k] = current_core.soul.growth_policy.router_overrides[k]
        gp_cls = type(resolved.growth_policy)
        new_gp = gp_cls(
            **{
                **resolved.growth_policy.to_dict(),
                "default_max_tokens": max(
                    HARD_FLOOR_CORE_MAX_TOKENS,
                    int(resolved.growth_policy.default_max_tokens),
                ),
                "router_overrides": merged_overrides,
            }
        )
        new_soul = SoulBasis(
            soul_id=resolved.soul_id,
            name=resolved.name,
            description=resolved.description,
            principles=list(resolved.principles),
            growth_policy=new_gp,
        )

    composed = compose_cores(
        soul_from=new_soul,
        history_from=current_core,
        world_from=current_core,
        reflexes_from=current_core,
        new_core_id=current_core.core_id,
    )
    new_sha = composed.compute_core_sha256()
    new_layers = composed.layer_hashes()
    receipt = {
        "ok": True,
        "operation": "soul_only_swap",
        "generation_triggered": False,
        "core_id": composed.core_id,
        "old_soul_id": old_soul_id,
        "new_soul_id": composed.soul.soul_id,
        "old_core_sha256": old_sha,
        "new_core_sha256": new_sha,
        "old_layer_hashes": old_layers,
        "new_layer_hashes": new_layers,
        "layer_hashes": new_layers,
        "soul_changed": new_layers.get("soul") != old_layers.get("soul"),
        "history_preserved": new_layers.get("history") == old_layers.get("history"),
        "episodic_preserved": new_layers.get("history") == old_layers.get("history"),
        "world_preserved": new_layers.get("world") == old_layers.get("world"),
        "reflexes_preserved": new_layers.get("reflexes") == old_layers.get("reflexes"),
    }
    return composed, receipt


# ---------------------------------------------------------------------------
# P1.13 + Section 4.4: Request-Level vs Effective/Acknowledged Config Contract
# ---------------------------------------------------------------------------


def compute_effective_config(
    kernel: Any,
    *,
    session_id: Optional[str] = None,
    request_overrides: Optional[Mapping[str, Any]] = None,
    prompt_tokens_est: int = 0,
) -> dict[str, Any]:
    """Compute request-level vs effective/acknowledged configuration fields (Codex Astra Section 4.4)."""
    adapter = getattr(kernel, "adapter", None)
    bcap = infer_backend_capability(adapter)
    snap = kernel.config_store.snapshot() if hasattr(kernel, "config_store") else {"values": {}}
    stored_vals = dict(snap.get("values") or {})
    rp = kernel.get_runtime_params() if callable(getattr(kernel, "get_runtime_params", None)) else {}
    req = dict(request_overrides or {})

    scope = None
    if session_id and callable(getattr(kernel, "get_session", None)):
        scope = kernel.get_session(session_id, create=False)

    health: dict[str, Any] = {}
    if adapter is not None and callable(getattr(adapter, "health", None)):
        try:
            h = adapter.health()
            if isinstance(h, Mapping):
                health = dict(h)
        except Exception:
            health = {}
    raw_n_ctx = health.get("n_ctx") or health.get("max_model_len") or getattr(adapter, "n_ctx", None)
    server_n_ctx = int(raw_n_ctx) if raw_n_ctx is not None and int(raw_n_ctx) > 0 else None

    fields_out: dict[str, dict[str, Any]] = {}

    def _rec(
        key: str,
        *,
        requested: Any,
        effective: Any,
        supported: bool,
        acknowledged: bool,
        source: str,
        field_scope: str,
        requires_restart: bool = False,
        override_reason: Optional[str] = None,
    ) -> None:
        if not supported:
            status = "unsupported"
        elif requires_restart and not acknowledged:
            status = "restart_required"
        elif requested != effective:
            status = "overridden"
        elif acknowledged:
            status = "applied"
        else:
            status = "pending"
        meta = CONFIG_FIELDS_BY_KEY.get(key)
        fields_out[key] = {
            "key": key,
            "requested": requested,
            "effective": effective,
            "supported": bool(supported),
            "acknowledged": bool(acknowledged),
            "status": status,
            "application": "restart_required" if requires_restart else "live",
            "source": source,
            "scope": field_scope,
            "requires_restart": bool(requires_restart),
            "override_reason": override_reason,
            "disclosure": int(getattr(meta, "disclosure", 2)) if meta is not None else 2,
        }

    # 1. max_tokens / default_max_tokens (standing order floor >= 65536 + dynamic n_ctx fit)
    req_mt = req.get("max_tokens", req.get("default_max_tokens"))
    if req_mt is not None:
        mt_scope = "request"
        mt_source = "request_override"
        requested_mt = int(req_mt)
    else:
        mt_scope = "global"
        mt_source = "studio_config_store"
        requested_mt = int(getattr(kernel, "default_max_tokens", stored_vals.get("default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)))

    eff_mt = requested_mt
    mt_override_reason: Optional[str] = None
    if bcap.is_thinking_model and eff_mt < MIN_THINKING_MAX_TOKENS:
        eff_mt = MIN_THINKING_MAX_TOKENS
        mt_override_reason = "standing_order_thinking_floor_65536"
    if server_n_ctx is not None and server_n_ctx > 0:
        avail = max(0, server_n_ctx - max(0, int(prompt_tokens_est)))
        if avail >= MIN_THINKING_MAX_TOKENS and eff_mt > avail:
            eff_mt = avail
            mt_override_reason = "context_window_fit_clamp"
    _rec(
        "default_max_tokens",
        requested=requested_mt,
        effective=eff_mt,
        supported=True,
        acknowledged=True,
        source=mt_source if mt_override_reason is None else "standing_order_and_context_fit",
        field_scope=mt_scope,
        override_reason=mt_override_reason,
    )

    # 2. context_mode (request -> session -> global)
    if req.get("context_mode") is not None:
        raw_cm = str(req["context_mode"]).strip().lower()
        cm_scope = "request"
        cm_source = "request_override"
    elif scope is not None and getattr(scope, "context_mode", None):
        raw_cm = str(scope.context_mode).strip().lower()
        cm_scope = "session"
        cm_source = "session_policy"
    else:
        raw_cm = str(rp.get("context_mode") or stored_vals.get("context_mode") or "kv_os").strip().lower()
        cm_scope = "global"
        cm_source = "runtime_params"
    eff_cm = "legacy" if raw_cm in ("legacy", "legacy_linear") else ("kv_os" if raw_cm in ("kv_os", "kvos") else "kv_os")
    _rec(
        "context_mode",
        requested=raw_cm,
        effective=eff_cm,
        supported=True,
        acknowledged=True,
        source=cm_source,
        field_scope=cm_scope,
        override_reason="alias_normalized" if raw_cm != eff_cm else None,
    )

    # 3. Sampling (temperature, top_p, top_k): a value of the request, else the person's for this model, else its maker's
    health = adapter.health() if hasattr(adapter, "health") else {}
    model = str((health or {}).get("model_id") or "")
    own = kernel.own_sampling(model) if hasattr(kernel, "own_sampling") else {}
    in_use = sampling_for(model, own=lambda _: own)
    for skey in OWN_KEYS:
        has_req = skey in req and req[skey] is not None
        value = req[skey] if has_req else in_use.get(skey)
        src = "request_override" if has_req else "set_by_person" if skey in own else "model_maker" if skey in in_use else "server_default"
        _rec(
            skey,
            requested=value,
            effective=value,
            supported=True,
            acknowledged=True,
            source=src,
            field_scope="request" if has_req else "model",
            override_reason=None,
        )

    # 4. dpo_scale (only supported on native KV/Helios backends)
    req_dpo = float(req["dpo_scale"]) if req.get("dpo_scale") is not None else float(rp.get("dpo_scale", stored_vals.get("dpo_scale", 0.0)) or 0.0)
    dpo_supported = bool(bcap.native_kv_bricks)
    eff_dpo = req_dpo if dpo_supported else 0.0
    _rec(
        "dpo_scale",
        requested=req_dpo,
        effective=eff_dpo,
        supported=dpo_supported,
        acknowledged=dpo_supported,
        source="runtime_params" if dpo_supported else f"adapter_tier_{bcap.tier.value}",
        field_scope="request" if req.get("dpo_scale") is not None else "global",
        override_reason=None if dpo_supported else f"unsupported_on_{bcap.tier.value}",
    )

    # 5. compose_mode (unified 3-regime law)
    req_compose = req.get("compose_mode") or stored_vals.get("compose_mode") or "auto"
    compose_supported = bool(bcap.native_kv_bricks)
    k_active = len(getattr(kernel, "active_bricks", ()) or ())
    eff_compose = (
        select_compose_mode_for_k(
            max(1, k_active),
            requested=str(req_compose) if req.get("compose_mode") else None,
            k_threshold=int(stored_vals.get("compose_mode_k_threshold", 8) or 8),
            is_gdn=bool(bcap.supports_cuda_gdn_ortho),
            native_kv_bricks=compose_supported,
            setting=stored_vals.get("compose_mode"),
        )
        if compose_supported
        else "none"
    )
    if req_compose == "auto" and compose_supported:
        req_compose = eff_compose  # nothing was asked for, so nothing was overridden
    _rec(
        "compose_mode",
        requested=req_compose,
        effective=eff_compose,
        supported=compose_supported,
        acknowledged=compose_supported,
        source="compose_selection_law" if compose_supported else f"adapter_tier_{bcap.tier.value}",
        field_scope="request" if req.get("compose_mode") else "global",
        override_reason=None if (compose_supported and eff_compose == req_compose) else (
            f"unsupported_on_{bcap.tier.value}" if not compose_supported else f"k_threshold_regime_k={k_active}"
        ),
    )

    # 6. loop_detector_profile & loop_breaker_mode
    for lkey in ("loop_detector_profile", "loop_breaker_mode"):
        req_l = req.get(lkey) if req.get(lkey) is not None else rp.get(lkey, stored_vals.get(lkey))
        _rec(
            lkey,
            requested=req_l,
            effective=req_l,
            supported=True,
            acknowledged=True,
            source="request_override" if req.get(lkey) is not None else "runtime_params",
            field_scope="request" if req.get(lkey) is not None else "global",
        )

    # 7. Restart-required Flare server knobs (honest `restart_required` if stored differs from defaults/live)
    for rkey in ("max_concurrency", "embedding_table_storage", "mtp_draft_tokens"):
        if rkey in stored_vals:
            fmeta = CONFIG_FIELDS_BY_KEY.get(rkey)
            req_r = req.get(rkey, stored_vals[rkey])
            needs_restart = bool(getattr(fmeta, "requires_restart", True))
            _rec(
                rkey,
                requested=req_r,
                effective=stored_vals[rkey],
                supported=bool(bcap.native_kv_bricks),
                acknowledged=False if needs_restart else True,
                source="studio_config_store",
                field_scope="global",
                requires_restart=needs_restart,
                override_reason=None if bcap.native_kv_bricks else f"unsupported_on_{bcap.tier.value}",
            )

    overrides_applied = [k for k, v in fields_out.items() if v["status"] == "overridden"]
    unsupported_fields = [k for k, v in fields_out.items() if v["status"] == "unsupported"]
    return {
        "ok": True,
        "schema": "kvdeck.config.effective.v1",
        "session_id": session_id or "global",
        "adapter": bcap.adapter_name,
        "adapter_tier": bcap.tier.value,
        "server_n_ctx": server_n_ctx,
        "fields": fields_out,
        "requested": {k: v["requested"] for k, v in fields_out.items()},
        "effective": {k: v["effective"] for k, v in fields_out.items()},
        "overrides_applied": overrides_applied,
        "unsupported_fields": unsupported_fields,
    }


# ---------------------------------------------------------------------------
# P1.16: Matched Comparison Workspace Isolation & Single-GPU Fairness
# ---------------------------------------------------------------------------


def build_immutable_workspace_manifest(
    kernel: Any,
    *,
    view: Any = None,
    files: Sequence[str] = (),
) -> dict[str, Any]:
    """Pin an immutable content-addressed snapshot of workspace files + core revision before comparison."""
    ws_root = Path(getattr(kernel, "workspace_root", ".")).resolve(strict=False)
    rel_files: list[str] = []
    if files:
        rel_files = [str(f).replace("\\", "/").lstrip("/") for f in files if str(f).strip()]
    elif callable(getattr(kernel, "list_files", None)):
        try:
            listed = kernel.list_files(actor=getattr(view, "principal", "human"), view=view)
            for item in listed:
                p = item.get("path") if isinstance(item, Mapping) else str(item)
                if p:
                    rel_files.append(str(p).replace("\\", "/").lstrip("/"))
        except Exception:
            rel_files = []

    file_hashes: dict[str, str] = {}
    for rel in sorted(dict.fromkeys(rel_files)):
        try:
            fp = (ws_root / rel).resolve(strict=False)
            if fp.is_relative_to(ws_root) and fp.is_file():
                file_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        except OSError:
            continue

    manifest_blob = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_blob).hexdigest()
    core = getattr(kernel, "active_memory_core", None)
    core_sha = core.compute_core_sha256() if (core is not None and callable(getattr(core, "compute_core_sha256", None))) else None

    return {
        "schema": "kvdeck.workspace.manifest.v1",
        "workspace_revision": int(getattr(kernel, "bus_revision", 0)),
        "workspace_manifest_sha256": f"sha256:{manifest_sha}",
        "initial_core_sha256": f"sha256:{core_sha}" if core_sha else None,
        "file_count": len(file_hashes),
        "file_hashes": dict(file_hashes),
        "immutable": True,
        "pinned_at_utc": _iso_utc(),
    }


def build_comparison_isolation_receipt(
    *,
    comparison_id: str,
    execution_mode: str,
    lane_order: Sequence[str],
    sprawl_session_id: str,
    kvos_session_id: str,
    sprawl_manifest: Mapping[str, Any],
    kvos_manifest: Mapping[str, Any],
    adapter_supports_cache_isolation: bool = True,
) -> dict[str, Any]:
    """Build honest isolation & single-GPU fairness metadata for paired comparisons (P1.16)."""
    is_seq = str(execution_mode or "sequential").strip().lower() == "sequential"
    exec_order = "sequential_no_contention" if is_seq else "concurrent_shared_resource"
    sprawl_ns = f"cmp:{comparison_id}:lane:legacy_flat:sess:{sprawl_session_id}:rev:{sprawl_manifest.get('workspace_revision', 0)}"
    kvos_ns = f"cmp:{comparison_id}:lane:kv_os:sess:{kvos_session_id}:rev:{kvos_manifest.get('workspace_revision', 0)}"
    return {
        "schema": "kvdeck.compare.isolation.v1",
        "comparison_id": comparison_id,
        "execution_mode": "sequential" if is_seq else "parallel",
        "execution_order": exec_order,
        "lane_order": list(lane_order),
        "single_gpu_fairness": is_seq,
        "contention_warning": None if is_seq else "Concurrent execution may experience shared GPU/host contention.",
        "cache_isolation": {
            "isolated": bool(sprawl_ns != kvos_ns and adapter_supports_cache_isolation),
            "condition": "isolated_per_lane_namespaces" if adapter_supports_cache_isolation else "uncontrolled_cache",
            "namespaces": {
                "sprawl": sprawl_ns,
                "kvos": kvos_ns,
            },
            "legacy_native_bricks_disabled": True,
        },
        "workspaces": {
            "sprawl": {
                "session_id": sprawl_session_id,
                "workspace_revision": sprawl_manifest.get("workspace_revision"),
                "workspace_manifest_sha256": sprawl_manifest.get("workspace_manifest_sha256"),
                "immutable": True,
            },
            "kvos": {
                "session_id": kvos_session_id,
                "workspace_revision": kvos_manifest.get("workspace_revision"),
                "workspace_manifest_sha256": kvos_manifest.get("workspace_manifest_sha256"),
                "immutable": True,
            },
        },
        "manifests_matched": (
            sprawl_manifest.get("workspace_manifest_sha256") == kvos_manifest.get("workspace_manifest_sha256")
        ),
    }


__all__ = [
    "CANONICAL_KVCORE_LAYERS",
    "LEGACY_TO_CANONICAL_EVENT_KIND",
    "RESTRICTED_NON_HUMAN_LEGACY_EVENTS",
    "RESTRICTED_NON_HUMAN_CANONICAL_KINDS",
    "normalize_event_kind",
    "build_unified_event_envelope",
    "UnifiedEventJournal",
    "compute_studio_capabilities",
    "export_canonical_kvcore_layers",
    "export_canonical_kvcore_bundle",
    "import_canonical_kvcore_bundle",
    "compose_soul_only_swap",
    "compute_effective_config",
    "build_immutable_workspace_manifest",
    "build_comparison_isolation_receipt",
]
