"""Honest 4-Slot Pipeline Topology, Live Backbone Probe & Persistent Arena Elo Ledger.

Pure-stdlib, CPU-only module (`0 MiB` GPU VRAM allocated) backing Studio v2's:
  - `GET  /api/studio/pipeline/topology` (`kvdeck.pipeline.topology.v1`)
  - `POST /api/studio/backend/select` & `POST /api/studio/backend/probe`
  - `POST /api/studio/chimera/pipeline/select`
  - `POST /api/studio/compare/vote` & `GET /api/studio/compare/elo` (`kvdeck.arena.elo.v1`)

All outbound URLs are strictly restricted to loopback or private LAN addresses.
"""
from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Mapping, Optional
import urllib.error
import urllib.parse
import urllib.request

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS

SCHEMA_PIPELINE_TOPOLOGY = "kvdeck.pipeline.topology.v1"
SCHEMA_ARENA_ELO = "kvdeck.arena.elo.v1"
DEFAULT_ELO_RATING = 1500.0
DEFAULT_ELO_K = 32.0

_EAR_HEALTH_CACHE_LOCK = threading.Lock()
_EAR_HEALTH_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_EAR_HEALTH_CACHE_TTL_S = 5.0
_EAR_HEALTH_TIMEOUT_S = 0.8


def clear_ear_health_cache() -> None:
    """Clear the cached ear sidecar `/health` probe map."""
    with _EAR_HEALTH_CACHE_LOCK:
        _EAR_HEALTH_CACHE.clear()


def _is_muse_glimmer_model(model_id: str) -> bool:
    low = str(model_id or "").strip().lower()
    return any(tok in low for tok in ("muse-glimmer", "muse_glimmer", "glimmer", "igor"))


def _format_active_backbone_label(model_id: str, backend_url: str, adapter_name: str) -> str:
    if _is_muse_glimmer_model(model_id):
        return "Igor · Muse-Glimmer-1.5-30B-NVFP4"
    return f"{model_id} ({backend_url or adapter_name})"


def _probe_ear_sidecar_health(ear_url: str) -> dict[str, Any]:
    """Fast cached `GET <base>/health` probe on a LAN-validated PlatoEar sidecar (fail-open)."""
    raw = str(ear_url or "").strip()
    if not raw:
        return {}
    try:
        clean = validate_lan_url(raw, field_name="ear_url")
    except ValueError:
        return {}
    parsed = urllib.parse.urlsplit(clean)
    if not parsed.scheme or not parsed.netloc:
        return {}
    health_url = f"{parsed.scheme}://{parsed.netloc}/health"
    now = time.monotonic()
    with _EAR_HEALTH_CACHE_LOCK:
        cached = _EAR_HEALTH_CACHE.get(health_url)
        if cached is not None and (now - cached[0]) < _EAR_HEALTH_CACHE_TTL_S:
            return dict(cached[1])

    result: dict[str, Any] = {}
    req = urllib.request.Request(health_url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=_EAR_HEALTH_TIMEOUT_S) as resp:
            if int(resp.status) < 400:
                body = resp.read(32768).decode("utf-8", errors="replace").strip()
                if body.startswith("{"):
                    parsed_json = json.loads(body)
                    if isinstance(parsed_json, dict):
                        result = parsed_json
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        result = {}
    except Exception:
        result = {}

    with _EAR_HEALTH_CACHE_LOCK:
        _EAR_HEALTH_CACHE[health_url] = (time.monotonic(), dict(result))
    return result


def _extract_ear_health_metadata(health: Mapping[str, Any]) -> dict[str, Any]:
    """Extract live PlatoEar version, hidden_size, and checkpoint name from sidecar `/health`."""
    if not isinstance(health, Mapping) or not health:
        return {}
    ckpt = str(
        health.get("platoear_checkpoint")
        or health.get("ear_checkpoint")
        or health.get("checkpoint")
        or health.get("checkpoint_path")
        or ""
    ).strip()
    stage = str(
        health.get("platoear_checkpoint_stage")
        or health.get("ear_version")
        or health.get("platoear_version")
        or ""
    ).strip()
    combined = f"{ckpt} {stage}".lower()

    ear_ver: Optional[str] = None
    for candidate in (stage, ckpt):
        if not candidate:
            continue
        m = re.search(r"(?:platoear[_-]|^|\b)(v[3-9][a-z0-9]*)(?:[_.-]|\b|$)", candidate, re.IGNORECASE)
        if m:
            ear_ver = m.group(1).lower()
            break

    hidden_size: Optional[int] = None
    for dim_key in ("hidden_size", "out_dim", "llm_hidden_size", "target_hidden_size"):
        if health.get(dim_key) is not None:
            try:
                v = int(health[dim_key])
                if v > 0:
                    hidden_size = v
                    break
            except (TypeError, ValueError):
                pass
    if hidden_size is None and combined.strip():
        if any(tok in combined for tok in ("igor", "muse", "glimmer", "6656")):
            hidden_size = 6656
        elif any(tok in combined for tok in ("qwen4", "qwen-4", "2048")):
            hidden_size = 2048

    ckpt_name = Path(ckpt).name if ckpt else (stage or None)
    return {
        "ear_version": ear_ver,
        "hidden_size": hidden_size,
        "checkpoint": ckpt_name,
    }

DEFAULT_BACKBONE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "igor_muse_glimmer_30b",
        "label": "Igor · Muse-Glimmer-1.5-30B-NVFP4 (box0:18820)",
        "adapter": "openai",
        "backend_url": "http://box0:18820",
        "model_id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "context_window": 262_144,
        "hidden_size": 6656,
        "kv_native_supported": False,
        "direct_audio_protocol": "sglang_precomputed_embeddings",
        "direct_audio_url": "http://box0:18820",
        "builtin": True,
    },
    {
        "id": "qwen4_flare_kvos",
        "label": "WARMIND-Qwen4-35B-A3B-DUO · Flare Native KV-OS (127.0.0.1:18091)",
        "adapter": "helios",
        "backend_url": "http://127.0.0.1:18091",
        "model_id": "WARMIND-Qwen4-35B-A3B-DUO",
        "context_window": 262_144,
        "hidden_size": 2048,
        "kv_native_supported": True,
        "direct_audio_protocol": "flare_audio_embeds",
        "direct_audio_url": "http://127.0.0.1:18091",
        "builtin": True,
    },
)

DEFAULT_PLATOEAR_ADAPTERS: tuple[dict[str, Any], ...] = (
    {
        "adapter_id": "platoear_v5_moss_to_igor",
        "ear_version": "v5",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v5 (MOSS-0.6B → Muse-Glimmer-1.5-30B)",
        "hidden_size": 6656,
        "target_backbone_family": "muse_glimmer",
        "checkpoint": None,
        "tick_ms": 20.0,
    },
    {
        "adapter_id": "platoear_v5_moss_to_qwen4",
        "ear_version": "v5",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)",
        "hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "checkpoint": None,
        "tick_ms": 20.0,
    },
    {
        "adapter_id": "platoear_v4_moss_to_qwen4",
        "ear_version": "v4",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v4 (MOSS-0.6B → Qwen4-35B)",
        "hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "checkpoint": None,
        "tick_ms": 40.0,
    },
    {
        "adapter_id": "platoear_v3_moss_to_qwen4",
        "ear_version": "v3",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v3 (MOSS-0.6B → Qwen4-35B)",
        "hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "checkpoint": None,
        "tick_ms": 80.0,
    },
)

DEFAULT_MOUTH_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "moss_realtime",
        "mouth_mode": "moss_realtime",
        "link_type": "tts_pipeline",
        "model_id": "OpenMOSS-Team/MOSS-TTS-Realtime",
        "label": "MOSS-TTS-Realtime (Text → Speech Pipeline · <70 ms)",
        "adapters": ["SteerSpeech-CH3v5b (8/8 dials)"],
        "sample_rate": 24_000,
    },
    {
        "id": "h3_32x32",
        "mouth_mode": "h3_32x32",
        "link_type": "tts_pipeline",
        "model_id": "MiniMax-H3-32x32",
        "label": "MiniMax-H3 32x32 Cinema Mouth",
        "adapters": ["SteerSpeech-CH3v5b (8/8 dials)"],
        "sample_rate": 24_000,
    },
    {
        "id": "off",
        "mouth_mode": "off",
        "link_type": "off",
        "model_id": "",
        "label": "Off (Text Only / Muted)",
        "adapters": [],
        "sample_rate": 24_000,
    },
)


def validate_lan_url(url: str, *, allow_empty: bool = False, field_name: str = "backend_url") -> str:
    """Strictly restrict outbound URLs to loopback or private LAN hosts."""
    raw = str(url or "").strip().rstrip("/")
    if not raw:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required and must target loopback or private LAN")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{field_name} must be a valid http:// or https:// URL (got {url!r})")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return raw
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private:
            return raw
        raise ValueError(f"{field_name} must target loopback or private LAN, rejected public IP {host!r}")
    except ValueError as exc:
        if "rejected public IP" in str(exc):
            raise
        if "." not in host and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", host):
            return raw
        raise ValueError(
            f"{field_name} must target loopback or private LAN host (got {host!r})"
        ) from None


def infer_hidden_size_for_model(
    model_id: str = "",
    adapter_id: str = "",
    explicit: Optional[int] = None,
) -> int:
    """Infer transformer hidden_size (e.g. 6656 for Muse-Glimmer/Igor, 2048 for Qwen4-35B)."""
    if explicit is not None:
        try:
            v = int(explicit)
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    combined = f"{model_id} {adapter_id}".lower()
    if "muse" in combined or "glimmer" in combined or "igor" in combined:
        return 6656
    if "qwen4" in combined or "qwen-4" in combined or "35b" in combined:
        return 2048
    return 2048


def _normalize_adapter_id_from_state(
    chimera: Any,
    brain_model_id: str,
    brain_hidden_size: int,
) -> tuple[str, str, int, str]:
    """Resolve active PlatoEar adapter_id, pairing_label, hidden_size, and ear_version."""
    ear_ver = str(getattr(getattr(chimera, "ear_bridge", None), "active_version", "v5") or "v5")
    explicit_id = str(getattr(chimera, "_ear_adapter_id", "") or "").strip()
    explicit_dim = getattr(chimera, "_ear_hidden_size_override", None)

    if explicit_id:
        for item in DEFAULT_PLATOEAR_ADAPTERS:
            if item["adapter_id"] == explicit_id:
                dim = int(explicit_dim) if explicit_dim else int(item["hidden_size"])
                return item["adapter_id"], item["pairing_label"], dim, item["ear_version"]
        dim = infer_hidden_size_for_model(brain_model_id, explicit_id, explicit=explicit_dim)
        target_name = "Muse-Glimmer-1.5-30B" if dim == 6656 else "Qwen4-35B"
        return explicit_id, f"PlatoEar {ear_ver} (MOSS-0.6B → {target_name})", dim, ear_ver

    # Default match against active brain unless overridden
    if brain_hidden_size == 6656:
        return (
            f"platoear_{ear_ver}_moss_to_igor",
            f"PlatoEar {ear_ver} (MOSS-0.6B → Muse-Glimmer-1.5-30B)",
            6656,
            ear_ver,
        )
    return (
        f"platoear_{ear_ver}_moss_to_qwen4",
        (
            "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)"
            if ear_ver == "v5"
            else f"PlatoEar {ear_ver} (MOSS-0.6B → Qwen4-35B)"
        ),
        int(explicit_dim or 2048),
        ear_ver,
    )


def build_pipeline_topology(
    kernel: Any,
    chimera: Any,
    *,
    custom_backbones: Optional[list[dict[str, Any]]] = None,
    boot_backbone: Optional[dict[str, Any]] = None,
    active_backbone_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build the honest `kvdeck.pipeline.topology.v1` view of all 4 live pipeline slots."""
    adapter = getattr(kernel, "adapter", None)
    adapter_name = str(getattr(adapter, "name", "openai") or "openai")
    backend_url = str(getattr(adapter, "base_url", "") or "").strip().rstrip("/")
    health: dict[str, Any] = {}
    if adapter is not None and callable(getattr(adapter, "health", None)):
        try:
            h = adapter.health()
            if isinstance(h, Mapping):
                health = dict(h)
        except Exception:
            health = {}

    brain_live = bool(health.get("live"))
    model_id = str(
        health.get("model_id")
        or getattr(adapter, "default_model", None)
        or (getattr(getattr(chimera, "endpoints", None), "brain_model", None) if chimera else None)
        or "Qwen4-35B-A3B"
    )
    context_window = int(
        health.get("n_ctx")
        or getattr(adapter, "n_ctx", 0)
        or getattr(kernel, "n_ctx", 0)
        or 262_144
    )
    caps_dict = health.get("capabilities") if isinstance(health.get("capabilities"), Mapping) else {}
    kv_native_live = bool(
        brain_live
        and (
            caps_dict.get("native_kv_bricks")
            or (
                callable(getattr(adapter, "capability", None))
                and getattr(adapter.capability(), "native_kv_bricks", False)
            )
        )
    )
    eff_max_tokens = max(
        MIN_THINKING_MAX_TOKENS,
        int(getattr(kernel, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS) or DEFAULT_THINKING_MAX_TOKENS),
    )

    # Chimera organ state
    mode_info = (
        chimera.execution_mode_summary()
        if chimera is not None and callable(getattr(chimera, "execution_mode_summary", None))
        else {
            "execution_mode": "stub",
            "live_neural_verified": False,
            "per_organ_modes": {"ear": "simulated", "brain": "stub", "mouth": "simulated", "reflex": "simulated"},
        }
    )
    per_organ = dict(mode_info.get("per_organ_modes") or {})
    endpoints = getattr(chimera, "endpoints", None) if chimera is not None else None
    ear_url = str(getattr(endpoints, "ear_url", "") or "")
    mouth_url = str(getattr(endpoints, "mouth_url", "") or "")
    reflex_url = str(getattr(endpoints, "reflex_url", "") or "")
    igor_audio_url = str(getattr(endpoints, "igor_audio_url", "") or "")
    qwen4_audio_url = str(getattr(endpoints, "qwen4_audio_url", "") or "")
    flare_audio_url = str(getattr(chimera, "_flare_audio_url", "") or "") if chimera is not None else ""
    flare_audio_enabled = bool(getattr(chimera, "_flare_audio_enabled", False)) if chimera is not None else False

    direct_audio_url = qwen4_audio_url or (flare_audio_url if flare_audio_enabled else "") or igor_audio_url
    direct_audio_ready = bool(per_organ.get("brain") == "live_neural" and direct_audio_url)

    # Assemble available backbones list (boot + builtin presets + custom)
    available_backbones: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_urls: set[tuple[str, str]] = set()

    def _add_backbone(entry: Mapping[str, Any]) -> None:
        bid = str(entry.get("id") or "").strip()
        burl = str(entry.get("backend_url") or "").strip().rstrip("/")
        bmodel = str(entry.get("model_id") or "").strip()
        if not bid or bid in seen_ids:
            return
        seen_ids.add(bid)
        if burl:
            seen_urls.add((burl, bmodel))
        available_backbones.append(dict(entry))

    for preset in DEFAULT_BACKBONE_PRESETS:
        _add_backbone(preset)
    for custom in custom_backbones or []:
        if isinstance(custom, Mapping):
            _add_backbone(custom)

    # Ensure boot backend is always present if it doesn't match a builtin URL+model
    if isinstance(boot_backbone, Mapping) and boot_backbone.get("backend_url"):
        boot_entry = dict(boot_backbone)
        boot_url_clean = str(boot_entry.get("backend_url") or "").rstrip("/")
        # If the live health endpoint discovered a real model (e.g. Muse-Glimmer/Igor on :18820)
        # replacing an initial default placeholder (e.g. qwen4-thinking), refresh the boot entry honestly.
        if boot_url_clean == backend_url and model_id and str(boot_entry.get("model_id") or "") != model_id:
            boot_entry["model_id"] = model_id
            boot_entry["hidden_size"] = infer_hidden_size_for_model(model_id)
            boot_entry["label"] = _format_active_backbone_label(model_id, backend_url, adapter_name)
            boot_entry["direct_audio_protocol"] = (
                "sglang_precomputed_embeddings" if boot_entry["hidden_size"] == 6656 else "flare_audio_embeds"
            )
        b_pair = (boot_url_clean, str(boot_entry.get("model_id") or ""))
        if b_pair not in seen_urls:
            available_backbones.insert(0, boot_entry)
            seen_ids.add(str(boot_entry.get("id") or "boot_active"))

    # Match active backbone entry
    matched_preset = None
    matched_exact_model = False
    if active_backbone_id:
        matched_preset = next((b for b in available_backbones if b.get("id") == active_backbone_id), None)
        if matched_preset is not None:
            matched_exact_model = (
                not matched_preset.get("model_id")
                or str(matched_preset.get("model_id")) == model_id
            )
    if matched_preset is None:
        matched_preset = next(
            (
                b
                for b in available_backbones
                if str(b.get("backend_url") or "").rstrip("/") == backend_url
                and (not b.get("model_id") or b.get("model_id") == model_id)
            ),
            None,
        )
        matched_exact_model = matched_preset is not None
    if matched_preset is None and backend_url:
        matched_preset = next(
            (b for b in available_backbones if str(b.get("backend_url") or "").rstrip("/") == backend_url),
            None,
        )

    is_muse_live = _is_muse_glimmer_model(model_id)
    if is_muse_live:
        brain_hidden_size = 6656
    else:
        explicit_brain_dim = (
            int(matched_preset["hidden_size"])
            if matched_preset and matched_exact_model and matched_preset.get("hidden_size")
            else getattr(kernel, "_active_backbone_hidden_size", None)
        )
        brain_hidden_size = infer_hidden_size_for_model(model_id, "", explicit=explicit_brain_dim)

    active_id = str(
        (matched_preset or {}).get("id")
        or active_backbone_id
        or "boot_active"
    )
    if is_muse_live:
        preset_label = str((matched_preset or {}).get("label") or "")
        active_label = (
            preset_label
            if (matched_exact_model and _is_muse_glimmer_model(preset_label))
            else "Igor · Muse-Glimmer-1.5-30B-NVFP4"
        )
    else:
        active_label = str(
            ((matched_preset or {}).get("label") if matched_exact_model else None)
            or _format_active_backbone_label(model_id, backend_url, adapter_name)
        )
    # Guarantee active entry exists in available_backbones
    if active_id not in {b.get("id") for b in available_backbones}:
        available_backbones.insert(
            0,
            {
                "id": active_id,
                "label": active_label,
                "adapter": adapter_name,
                "backend_url": backend_url,
                "model_id": model_id,
                "context_window": context_window,
                "hidden_size": brain_hidden_size,
                "kv_native_supported": kv_native_live,
                "direct_audio_protocol": (
                    "sglang_precomputed_embeddings"
                    if brain_hidden_size == 6656
                    else "flare_audio_embeds"
                ),
                "direct_audio_url": direct_audio_url or backend_url,
                "builtin": False,
            },
        )

    # 1. Audio IN (Ear)
    ear_live = bool(per_organ.get("ear") == "live_neural")
    ear_attached = bool(ear_url)
    audio_in_mode = str(getattr(chimera, "_audio_in_mode", "neural_link") or "neural_link") if chimera else "off"
    ear_adapter_id, ear_pairing, ear_hidden_size, ear_ver = _normalize_adapter_id_from_state(
        chimera,
        model_id,
        brain_hidden_size,
    )
    ear_checkpoint = getattr(getattr(chimera, "ear_bridge", None), "checkpoint_path", None)
    ear_explicit_override = bool(str(getattr(chimera, "_ear_adapter_id", "") or "").strip())
    if ear_attached:
        ear_health_meta = _extract_ear_health_metadata(_probe_ear_sidecar_health(ear_url))
        if ear_health_meta:
            if not ear_explicit_override:
                if ear_health_meta.get("checkpoint"):
                    ear_checkpoint = str(ear_health_meta["checkpoint"])
                if ear_health_meta.get("ear_version"):
                    ear_ver = str(ear_health_meta["ear_version"])
                if ear_health_meta.get("hidden_size"):
                    ear_hidden_size = int(ear_health_meta["hidden_size"])
                if ear_hidden_size == 6656:
                    ear_adapter_id = f"platoear_{ear_ver}_moss_to_igor"
                    ear_pairing = f"PlatoEar {ear_ver} (MOSS-0.6B → Muse-Glimmer-1.5-30B)"
                else:
                    ear_adapter_id = f"platoear_{ear_ver}_moss_to_qwen4"
                    ear_pairing = (
                        "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)"
                        if ear_ver == "v5"
                        else f"PlatoEar {ear_ver} (MOSS-0.6B → Qwen4-35B)"
                    )
            elif ear_health_meta.get("checkpoint") and not ear_checkpoint:
                ear_checkpoint = str(ear_health_meta["checkpoint"])
    if audio_in_mode == "off":
        ear_link_type = "off"
        ear_badge = "Off"
        ear_live_out = False
    elif audio_in_mode == "asr_pipeline":
        ear_link_type = "asr_pipeline"
        ear_badge = "ASR Pipeline"
        ear_live_out = ear_attached
    elif ear_live and direct_audio_ready:
        ear_link_type = "neural_link"
        ear_badge = f"Neural Link · PlatoEar {ear_ver}"
        ear_live_out = True
    elif ear_live and ear_attached:
        ear_link_type = "neural_link"
        ear_badge = f"Neural Link · PlatoEar {ear_ver} (Brain Standby)"
        ear_live_out = True
    else:
        ear_link_type = "off"
        ear_badge = "Local Mic Preview (No Neural Link)"
        ear_live_out = False

    available_adapters: list[dict[str, Any]] = [dict(a) for a in DEFAULT_PLATOEAR_ADAPTERS]
    if chimera is not None and hasattr(chimera, "organ_registry"):
        known_ids = {a["adapter_id"] for a in available_adapters}
        try:
            for spec in chimera.organ_registry.list_specs():
                if not isinstance(spec, Mapping):
                    continue
                ver = str(spec.get("version") or "v5")
                out_dim = int(spec.get("llm_hidden_size") or spec.get("out_dim") or 2048)
                aid = f"platoear_{ver}_{out_dim}d"
                if aid not in known_ids:
                    known_ids.add(aid)
                    available_adapters.append(
                        {
                            "adapter_id": aid,
                            "ear_version": ver,
                            "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
                            "pairing_label": f"PlatoEar {ver} ({out_dim}-d discovered)",
                            "hidden_size": out_dim,
                            "checkpoint": spec.get("checkpoint_path"),
                            "tick_ms": float(spec.get("tick_ms") or 20.0),
                        }
                    )
        except Exception:
            pass

    # 3. Audio OUT (Mouth) — honest distinction between TTS Pipeline, Affect-Linked TTS, future PlatoMouth, and Off!
    mouth_enabled = bool(getattr(chimera, "_mouth_enabled", True)) if chimera is not None else False
    mouth_mode = str(getattr(chimera, "_mouth_mode", "moss_realtime") or "moss_realtime") if chimera is not None else "off"
    mouth_live = bool(mouth_enabled and per_organ.get("mouth") == "live_neural" and mouth_mode != "off")
    steering_info = (
        chimera.get_steerspeech_lora()
        if chimera is not None and callable(getattr(chimera, "get_steerspeech_lora", None))
        else {"axes": [], "effective_scales": [], "all_identity_bypass": True}
    )
    eff_scales = [float(x) for x in (steering_info.get("effective_scales") or [])]
    affect_linked = bool(mouth_live and any(abs(x) > 1e-6 for x in eff_scales))
    mouth_model_id = (
        "OpenMOSS-Team/MOSS-TTS-Realtime"
        if mouth_mode == "moss_realtime"
        else ("MiniMax-H3-32x32" if mouth_mode == "h3_32x32" else "")
    )
    if not mouth_enabled or mouth_mode == "off" or not mouth_live:
        mouth_link_type = "off"
        mouth_badge = "Off" if (not mouth_enabled or mouth_mode == "off") else "Off (Mouth Sidecar Unattached)"
    elif affect_linked:
        mouth_link_type = "affect_linked_tts"
        mouth_badge = (
            "Neural Affect · MOSS-TTS-Realtime + SteerSpeech"
            if mouth_mode == "moss_realtime"
            else "Neural Affect · MiniMax-H3 + SteerSpeech"
        )
    else:
        mouth_link_type = "tts_pipeline"
        mouth_badge = (
            "TTS Pipeline · MOSS-TTS-Realtime (Neural Affect ready)"
            if mouth_mode == "moss_realtime"
            else "TTS Pipeline · MiniMax-H3 (Neural Affect ready)"
        )

    # 4. Reflex
    reflex_enabled = bool(getattr(chimera, "_reflex_enabled", True)) if chimera is not None else False
    reflex_ver = str(getattr(getattr(chimera, "duplex_reflex", None), "version", "v5") or "v5")
    reflex_live = bool(reflex_enabled and per_organ.get("reflex") == "live_neural")
    if not reflex_enabled:
        reflex_link_type = "off"
        reflex_badge = "Off"
    elif reflex_live:
        reflex_link_type = "neural_link"
        reflex_badge = f"Neural Link · Duplex-JEPA {reflex_ver}"
    else:
        reflex_link_type = "cpu_fallback"
        reflex_badge = f"CPU Fallback · Duplex-JEPA {reflex_ver}"

    # 5. Compatibility Warnings (explicit dimension & protocol guards)
    compatibility_warnings: list[dict[str, Any]] = []
    if ear_link_type != "off" or getattr(chimera, "_ear_adapter_id", None):
        if ear_hidden_size > 0 and brain_hidden_size > 0 and ear_hidden_size != brain_hidden_size:
            compatibility_warnings.append(
                {
                    "code": "HIDDEN_SIZE_MISMATCH",
                    "severity": "warning",
                    "slot_a": "audio_in",
                    "slot_b": "brain",
                    "ear_hidden_size": ear_hidden_size,
                    "brain_hidden_size": brain_hidden_size,
                    "message": (
                        f"Hidden-size mismatch: Audio IN adapter '{ear_adapter_id}' projects to "
                        f"{ear_hidden_size}-d, but active LLM backbone '{model_id}' expects "
                        f"{brain_hidden_size}-d. Switch PlatoEar cartridge or LLM backbone to match."
                    ),
                }
            )
    if ear_live_out and not direct_audio_ready:
        compatibility_warnings.append(
            {
                "code": "EAR_WITHOUT_DIRECT_AUDIO_BRAIN",
                "severity": "info",
                "slot_a": "audio_in",
                "slot_b": "brain",
                "message": (
                    "PlatoEar sidecar is connected, but the active LLM backbone has no live Direct Neural Audio "
                    "endpoint configured (set igor_audio_url or flare_audio_url to enable direct audio replies)."
                ),
            }
        )

    voice_reasoning_effort = str(
        getattr(chimera, "_voice_reasoning_effort", "low") or "low"
    ).strip().lower()
    thinking_off_native = bool(not is_muse_live)
    thinking_enabled = bool(voice_reasoning_effort != "off" or not thinking_off_native)
    thinking_badge = (
        "Thinking: Off"
        if (voice_reasoning_effort == "off" and thinking_off_native)
        else (
            "Thinking: On (Igor min=Low 8)"
            if (voice_reasoning_effort == "off" and not thinking_off_native)
            else "Thinking: On"
        )
    )
    direct_audio_protocol = (
        "flare_audio_embeds"
        if (qwen4_audio_url or (flare_audio_enabled and flare_audio_url) or brain_hidden_size == 2048)
        else "sglang_precomputed_embeddings"
    )
    greeting_mode = str(
        getattr(chimera, "_greeting_mode", "static") or "static"
    ).strip().lower()
    greeting_text = str(
        getattr(chimera, "_greeting_text", "Yo! Ready when you are.") or "Yo! Ready when you are."
    ).strip()

    return {
        "ok": True,
        "schema": SCHEMA_PIPELINE_TOPOLOGY,
        "voice_reasoning_effort": voice_reasoning_effort,
        "voice_packet_mode": str(getattr(chimera, "_voice_packet_mode", "full_packet") or "full_packet"),
        "thinking_enabled": thinking_enabled,
        "thinking_badge": thinking_badge,
        "greeting_mode": greeting_mode,
        "greeting_text": greeting_text,
        "audio_in": {
            "link_type": ear_link_type,
            "badge_label": ear_badge,
            "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
            "adapter_id": ear_adapter_id,
            "ear_version": ear_ver,
            "pairing_label": ear_pairing,
            "checkpoint": ear_checkpoint,
            "hidden_size": ear_hidden_size,
            "endpoint_url": ear_url,
            "live": ear_live_out,
            "available_adapters": available_adapters,
        },
        "brain": {
            "active": {
                "id": active_id,
                "label": active_label,
                "adapter": adapter_name,
                "backend_url": backend_url,
                "model_id": model_id,
                "context_window": context_window,
                "max_tokens": eff_max_tokens,
                "hidden_size": brain_hidden_size,
                "kv_native_live": kv_native_live,
                "direct_audio_protocol": direct_audio_protocol,
                "direct_audio_url": direct_audio_url,
                "direct_audio_ready": direct_audio_ready,
                "thinking_off_supported": thinking_off_native,
                "thinking_enabled": thinking_enabled,
                "thinking_badge": thinking_badge,
                "status": "live" if brain_live else "offline",
            },
            "available_backbones": available_backbones,
        },
        "audio_out": {
            "link_type": mouth_link_type,
            "badge_label": mouth_badge,
            "model_id": mouth_model_id or "OpenMOSS-Team/MOSS-TTS-Realtime",
            "mouth_mode": mouth_mode,
            "adapters": ["SteerSpeech-CH3v5b (8/8 dials)"],
            "steering": {
                "axes": list(steering_info.get("axes") or []),
                "effective_scales": eff_scales,
                "all_identity_bypass": bool(steering_info.get("all_identity_bypass", True)),
            },
            "endpoint_url": mouth_url,
            "live": mouth_live,
            "enabled": mouth_enabled,
            "available_mouths": [dict(m) for m in DEFAULT_MOUTH_CATALOG],
        },
        "reflex": {
            "link_type": reflex_link_type,
            "badge_label": reflex_badge,
            "model_id": f"Duplex-JEPA {reflex_ver} + Detached SAD 20ms",
            "version": reflex_ver,
            "endpoint_url": reflex_url,
            "live": reflex_live,
            "enabled": reflex_enabled,
        },
        "compatibility_warnings": compatibility_warnings,
    }


def probe_backend_endpoint(url: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
    """Quick 2-second `/v1/models` (or `/health`) health probe on a loopback/LAN endpoint."""
    clean = validate_lan_url(url, field_name="backend_url")
    t0 = time.perf_counter()
    models: list[str] = []
    status_code: Optional[int] = None
    last_err = ""
    candidates = [
        f"{clean}/models" if clean.endswith("/v1") else f"{clean}/v1/models",
        f"{clean[:-3]}/health" if clean.endswith("/v1") else f"{clean}/health",
    ]
    for probe_url in candidates:
        req = urllib.request.Request(probe_url, method="GET", headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=max(0.2, min(4.0, float(timeout_s)))) as resp:
                status_code = int(resp.status)
                raw = resp.read(65536).decode("utf-8", errors="replace")
                if status_code < 400:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
                            for item in parsed["data"][:16]:
                                if isinstance(item, Mapping) and item.get("id"):
                                    models.append(str(item["id"]))
                        elif isinstance(parsed, dict) and parsed.get("model_id"):
                            models.append(str(parsed["model_id"]))
                    except Exception:
                        pass
                    return {
                        "ok": True,
                        "url": clean,
                        "live": True,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "status_code": status_code,
                        "models": models,
                        "error": None,
                    }
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            last_err = f"HTTP {exc.code}"
        except Exception as exc:
            last_err = str(exc)
    return {
        "ok": True,
        "url": clean,
        "live": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "status_code": status_code,
        "models": models,
        "error": last_err or "unreachable",
    }


def forward_ear_sidecar_reload(
    ear_url: str,
    *,
    checkpoint_path: Optional[str] = None,
    ear_version: Optional[str] = None,
    adapter_id: Optional[str] = None,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Forward optional `POST /v1/ear/reload` to a LAN-validated PlatoEar sidecar."""
    clean = validate_lan_url(ear_url, field_name="ear_url")
    target = f"{clean}/v1/ear/reload"
    payload = json.dumps(
        {
            "checkpoint_path": checkpoint_path,
            "ear_version": ear_version,
            "adapter_id": adapter_id,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        target,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, min(10.0, float(timeout_s)))) as resp:
            raw = resp.read(65536).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except Exception:
                body = {"raw": raw}
            return {"ok": True, "url": target, "status_code": int(resp.status), "response": body}
    except Exception as exc:
        return {"ok": False, "url": target, "error": str(exc)}


class ArenaEloLedger:
    """Persistent local Elo (`K=32`) JSON ledger stored under `.kvdeck_state/arena_elo.json`."""

    def __init__(self, workspace_root: Path, *, k_factor: float = DEFAULT_ELO_K) -> None:
        self.path = Path(workspace_root) / ".kvdeck_state" / "arena_elo.json"
        self.k_factor = float(k_factor)
        self._lock = threading.RLock()

    def _load_unlocked(self) -> dict[str, Any]:
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("schema", SCHEMA_ARENA_ELO)
                    data.setdefault("k_factor", self.k_factor)
                    data.setdefault("ratings", {})
                    data.setdefault("votes", [])
                    return data
            except Exception:
                pass
        return {
            "schema": SCHEMA_ARENA_ELO,
            "k_factor": self.k_factor,
            "ratings": {},
            "votes": [],
        }

    def _save_unlocked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _ensure_entry(self, ratings: dict[str, Any], competitor_id: str, label: str) -> dict[str, Any]:
        entry = ratings.get(competitor_id)
        if not isinstance(entry, dict):
            entry = {
                "id": competitor_id,
                "label": label or competitor_id,
                "rating": DEFAULT_ELO_RATING,
                "matches": 0,
                "wins": 0,
                "losses": 0,
                "ties": 0,
                "both_bad": 0,
            }
            ratings[competitor_id] = entry
        elif label:
            entry["label"] = label
        return entry

    def record_vote(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        winner = str(payload.get("winner") or "").strip().lower()
        if winner not in ("a", "b", "tie", "both_bad"):
            raise ValueError("winner must be one of 'A', 'B', 'tie', or 'both_bad'")
        lane_a_id = str(payload.get("lane_a_id") or payload.get("config_a") or "lane_a").strip()
        lane_b_id = str(payload.get("lane_b_id") or payload.get("config_b") or "lane_b").strip()
        lane_a_label = str(payload.get("lane_a_label") or lane_a_id).strip()
        lane_b_label = str(payload.get("lane_b_label") or lane_b_id).strip()
        if not lane_a_id or not lane_b_id:
            raise ValueError("lane_a_id and lane_b_id must be non-empty")

        with self._lock:
            data = self._load_unlocked()
            ratings = data["ratings"]
            ea = self._ensure_entry(ratings, lane_a_id, lane_a_label)
            eb = self._ensure_entry(ratings, lane_b_id, lane_b_label)

            ra = float(ea["rating"])
            rb = float(eb["rating"])
            expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            expected_b = 1.0 - expected_a

            if winner == "a":
                sa, sb = 1.0, 0.0
                ea["wins"] += 1
                eb["losses"] += 1
            elif winner == "b":
                sa, sb = 0.0, 1.0
                eb["wins"] += 1
                ea["losses"] += 1
            elif winner == "tie":
                sa, sb = 0.5, 0.5
                ea["ties"] += 1
                eb["ties"] += 1
            else:
                # both_bad: slight symmetric negative pressure or 0.5 draw without boosting either
                sa, sb = 0.5, 0.5
                ea["both_bad"] += 1
                eb["both_bad"] += 1

            if winner == "both_bad":
                new_ra = round(ra - (self.k_factor * 0.25), 2)
                new_rb = round(rb - (self.k_factor * 0.25), 2)
            else:
                new_ra = round(ra + self.k_factor * (sa - expected_a), 2)
                new_rb = round(rb + self.k_factor * (sb - expected_b), 2)

            ea["rating"] = new_ra
            eb["rating"] = new_rb
            ea["matches"] += 1
            eb["matches"] += 1

            vote_record = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "round_id": str(payload.get("round_id") or f"rnd_{int(time.time() * 1000)}"),
                "winner": winner.upper() if winner in ("a", "b") else winner,
                "lane_a_id": lane_a_id,
                "lane_b_id": lane_b_id,
                "lane_a_label": lane_a_label,
                "lane_b_label": lane_b_label,
                "blind_mode": bool(payload.get("blind_mode", False)),
                "slot_flip": bool(payload.get("slot_flip", False)),
                "execution_mode": str(payload.get("execution_mode") or "parallel_c2"),
                "delta_a": round(new_ra - ra, 2),
                "delta_b": round(new_rb - rb, 2),
                "rating_a_after": new_ra,
                "rating_b_after": new_rb,
            }
            data["votes"].append(vote_record)
            if len(data["votes"]) > 500:
                data["votes"] = data["votes"][-500:]
            self._save_unlocked(data)
            return {
                "ok": True,
                "schema": SCHEMA_ARENA_ELO,
                "k_factor": self.k_factor,
                "vote": vote_record,
                "ratings": dict(ratings),
                "leaderboard": self._build_leaderboard(ratings),
                "total_votes": len(data["votes"]),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = self._load_unlocked()
            ratings = data.get("ratings") or {}
            votes = data.get("votes") or []
            return {
                "ok": True,
                "schema": SCHEMA_ARENA_ELO,
                "k_factor": self.k_factor,
                "ratings": dict(ratings),
                "leaderboard": self._build_leaderboard(ratings),
                "recent_votes": list(votes[-30:]),
                "total_votes": len(votes),
            }

    @staticmethod
    def _build_leaderboard(ratings: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows = [dict(v) for v in ratings.values() if isinstance(v, Mapping)]
        rows.sort(key=lambda r: (-float(r.get("rating", DEFAULT_ELO_RATING)), -int(r.get("matches", 0)), str(r.get("id", ""))))
        return rows
