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
import struct
import threading
import time
from typing import Any, Mapping, Optional, Sequence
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


def _is_qwen4_model(model_id: str) -> bool:
    low = str(model_id or "").strip().lower()
    return (not _is_muse_glimmer_model(low)) and any(tok in low for tok in ("qwen4", "qwen-4", "warmind"))


def _normalize_ear_version(raw: Optional[str]) -> str:
    txt = str(raw or "").strip().lower()
    if not txt:
        return "v5"
    if txt in ("v61", "v6.1", "61", "6.1", "v6_1"):
        return "v6.1"
    m = re.search(r"v?(\d+)(?:[._](\d+))?([a-z]?)", txt)
    if m:
        major = int(m.group(1))
        minor = m.group(2)
        suffix = m.group(3) or ""
        if major == 61 and minor is None:
            return "v6.1"
        if minor is not None:
            return f"v{major}.{minor}{suffix}"
        return f"v{major}{suffix}"
    return txt if txt.startswith("v") else f"v{txt}"


def _ear_version_rank(ver: Optional[str]) -> tuple[int, int, str]:
    norm = _normalize_ear_version(ver)
    m = re.match(r"^v(\d+)(?:\.(\d+))?([a-z]*)$", norm)
    if not m:
        return (0, 0, norm)
    return (int(m.group(1)), int(m.group(2) or 0), m.group(3) or "")


def _infer_backbone_family(
    model_id: str = "",
    adapter_id: str = "",
    hidden_size: Optional[int] = None,
) -> str:
    if hidden_size is not None:
        try:
            if int(hidden_size) == 6656:
                return "muse_glimmer"
            if int(hidden_size) == 2048:
                return "qwen4"
        except (TypeError, ValueError):
            pass
    combined = f"{model_id} {adapter_id}".lower()
    if _is_muse_glimmer_model(combined):
        return "muse_glimmer"
    return "qwen4"


def _protocol_for_family(family: str, hidden_size: int) -> str:
    if str(family or "").strip().lower() == "muse_glimmer" or int(hidden_size or 0) == 6656:
        return "sglang_precomputed_embeddings"
    return "flare_audio_embeds"


def _coerce_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off"):
        return False
    return default


def _normalize_origin_url(url: str) -> str:
    raw = str(url or "").strip().rstrip("/")
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return raw


def _canonical_host_port(url: str) -> tuple[str, Optional[int]]:
    raw = str(url or "").strip()
    if not raw:
        return ("", None)
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").strip().lower()
    port = parsed.port
    if port is None:
        if parsed.scheme == "http":
            port = 80
        elif parsed.scheme == "https":
            port = 443
    if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        host = "127.0.0.1"
    return (host, port)


def _display_host_port(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").strip()
    if not host:
        return raw
    if host.lower() in ("localhost", "::1"):
        host = "127.0.0.1"
    return f"{host}:{parsed.port}" if parsed.port else host


def _normalize_model_key(model_id: str) -> str:
    raw = str(model_id or "").strip().lower()
    if not raw:
        return ""
    return raw.rsplit("/", 1)[-1]


def _backbones_refer_to_same_target(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return True when two backbone catalog entries describe the same live host/model.

    At one address there may be several models, so there the names decide. Only a server that stores files has one alone, and `stand_in`
    marks a name that KVDeck has put in while the server had not answered."""
    a_url = str(a.get("backend_url") or "").strip().rstrip("/")
    b_url = str(b.get("backend_url") or "").strip().rstrip("/")
    a_hp = _canonical_host_port(a_url)
    b_hp = _canonical_host_port(b_url)
    a_model = _normalize_model_key(str(a.get("model_id") or ""))
    b_model = _normalize_model_key(str(b.get("model_id") or ""))

    if a_hp[0] and a_hp == b_hp:
        loadable = any(x.get("can_load") and x.get("state") == "off" for x in (a, b))  # another model for the same address, not running now
        one = any(x.get("stand_in") or x.get("adapter") in ("helios", "llama_cpp") and not loadable for x in (a, b))
        if not a_model or not b_model or a_model == b_model or one:
            return True
    if a_model and b_model and a_model == b_model:
        a_dir_hp = _canonical_host_port(str(a.get("direct_audio_url") or ""))
        b_dir_hp = _canonical_host_port(str(b.get("direct_audio_url") or ""))
        if (a_hp[0] and a_hp == b_dir_hp) or (b_hp[0] and b_hp == a_dir_hp):
            return True
    return False


def _format_active_backbone_label(
    model_id: str,
    backend_url: str,
    adapter_name: str,
    *,
    hidden_size: Optional[int] = None,
) -> str:
    """The model's name and where it runs."""
    where = _display_host_port(backend_url)
    if (_is_muse_glimmer_model(model_id) or _is_qwen4_model(model_id)) and where:  # those that can hear speech directly need the right size
        where += f" · {infer_hidden_size_for_model(model_id, '', explicit=hidden_size)}-d"
    model = str(model_id or "").strip().rsplit("/", 1)[-1]
    return f"{model} ({where or adapter_name})" if model else where or adapter_name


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
    """Extract live PlatoEar version, hidden_size, enforce_unit_rms, and checkpoint from sidecar `/health`."""
    if not isinstance(health, Mapping) or not health:
        return {}
    ckpt = str(
        health.get("platoear_checkpoint")
        or health.get("ear_checkpoint")
        or health.get("checkpoint_path")
        or health.get("checkpoint")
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
        m = re.search(
            r"(?:platoear[_-]|^|\b)(v\d+(?:\.\d+)?[a-z0-9]*)(?:[_.-]|\b|$)",
            candidate,
            re.IGNORECASE,
        )
        if m:
            ear_ver = _normalize_ear_version(m.group(1))
            break

    hidden_size: Optional[int] = None
    for dim_key in ("target_hidden_size", "hidden_size", "out_dim", "llm_hidden_size"):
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

    family = str(health.get("target_backbone_family") or "").strip().lower()
    if not family and (hidden_size is not None or combined.strip()):
        family = _infer_backbone_family(combined, "", hidden_size)
    protocol = str(health.get("direct_audio_protocol") or "").strip()
    if not protocol and (hidden_size is not None or family):
        protocol = _protocol_for_family(family, hidden_size or 2048)

    enforce_unit_rms: Optional[bool] = None
    if "enforce_unit_rms" in health and health.get("enforce_unit_rms") is not None:
        enforce_unit_rms = _coerce_bool(health.get("enforce_unit_rms"), family == "muse_glimmer")

    ckpt_name = Path(ckpt).name if ckpt else (stage or None)
    return {
        "ear_version": ear_ver,
        "hidden_size": hidden_size,
        "target_hidden_size": hidden_size,
        "target_backbone_family": family or None,
        "direct_audio_protocol": protocol or None,
        "enforce_unit_rms": enforce_unit_rms,
        "checkpoint": ckpt_name,
        "checkpoint_path": ckpt or None,
        "available_adapters": health.get("available_adapters") if isinstance(health.get("available_adapters"), list) else None,
    }


DEFAULT_PLATOEAR_ADAPTERS: tuple[dict[str, Any], ...] = (
    {
        "adapter_id": "platoear_v61_omni_moss_to_igor",
        "ear_version": "v6.1",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v6.1 Omni (MOSS-0.6B → Muse-Glimmer-1.5-30B)",
        "hidden_size": 6656,
        "target_hidden_size": 6656,
        "target_backbone_family": "muse_glimmer",
        "direct_audio_protocol": "sglang_precomputed_embeddings",
        "enforce_unit_rms": True,
        "checkpoint": "platoear_v61_omni_moss_to_igor_bridge.safetensors",
        "checkpoint_path": "platoear_v61_omni_moss_to_igor_bridge.safetensors",
        "tick_ms": 20.0,
        "metadata_source": "builtin",
    },
    {
        "adapter_id": "platoear_v61_omni_moss_to_qwen4",
        "ear_version": "v6.1",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v6.1 Omni (MOSS-0.6B → Qwen4-35B)",
        "hidden_size": 2048,
        "target_hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "direct_audio_protocol": "flare_audio_embeds",
        "enforce_unit_rms": False,
        "checkpoint": "platoear_v61_omni_moss_to_qwen4_bridge.safetensors",
        "checkpoint_path": "platoear_v61_omni_moss_to_qwen4_bridge.safetensors",
        "tick_ms": 20.0,
        "metadata_source": "builtin",
    },
    {
        "adapter_id": "platoear_v5_moss_to_igor",
        "ear_version": "v5",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v5 (MOSS-0.6B → Muse-Glimmer-1.5-30B)",
        "hidden_size": 6656,
        "target_hidden_size": 6656,
        "target_backbone_family": "muse_glimmer",
        "direct_audio_protocol": "sglang_precomputed_embeddings",
        "enforce_unit_rms": True,
        "checkpoint": "platoear_v5_moss_to_igor_bridge.safetensors",
        "checkpoint_path": None,
        "tick_ms": 20.0,
        "metadata_source": "builtin",
    },
    {
        "adapter_id": "platoear_v5_moss_to_qwen4",
        "ear_version": "v5",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)",
        "hidden_size": 2048,
        "target_hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "direct_audio_protocol": "flare_audio_embeds",
        "enforce_unit_rms": False,
        "checkpoint": "platoear_v5_moss_to_qwen4_bridge.safetensors",
        "checkpoint_path": None,
        "tick_ms": 20.0,
        "metadata_source": "builtin",
    },
    {
        "adapter_id": "platoear_v4_moss_to_qwen4",
        "ear_version": "v4",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v4 (MOSS-0.6B → Qwen4-35B)",
        "hidden_size": 2048,
        "target_hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "direct_audio_protocol": "flare_audio_embeds",
        "enforce_unit_rms": False,
        "checkpoint": "platoear_v4_moss_to_qwen4_bridge.safetensors",
        "checkpoint_path": None,
        "tick_ms": 40.0,
        "metadata_source": "builtin",
    },
    {
        "adapter_id": "platoear_v3_moss_to_qwen4",
        "ear_version": "v3",
        "model_id": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "pairing_label": "PlatoEar v3 (MOSS-0.6B → Qwen4-35B)",
        "hidden_size": 2048,
        "target_hidden_size": 2048,
        "target_backbone_family": "qwen4",
        "direct_audio_protocol": "flare_audio_embeds",
        "enforce_unit_rms": False,
        "checkpoint": None,
        "checkpoint_path": None,
        "tick_ms": 80.0,
        "metadata_source": "builtin",
    },
)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read a `.safetensors` JSON header using pure Python stdlib (zero torch import)."""
    max_header_bytes = 16 * 1024 * 1024
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > max_header_bytes:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        raw_hdr = fh.read(header_len)
        if len(raw_hdr) < header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    parsed = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in safetensors header for {path}")
    return parsed


def _infer_dim_from_safetensors_tensors(header: Mapping[str, Any]) -> Optional[int]:
    """Infer output hidden_size from projection tensor shapes in a safetensors header."""
    known_dims = (6656, 2048, 4096, 3584, 5120)
    preferred_hits: list[int] = []
    any_hits: list[int] = []
    for key, spec in header.items():
        if key == "__metadata__" or not isinstance(spec, Mapping):
            continue
        shape = spec.get("shape")
        if not isinstance(shape, list) or not shape:
            continue
        try:
            d0 = int(shape[0])
        except (TypeError, ValueError):
            continue
        if d0 in known_dims:
            klow = key.lower()
            if any(tok in klow for tok in ("out_proj", "proj", "head", "output", "llm", "fc2", "w2")):
                preferred_hits.append(d0)
            else:
                any_hits.append(d0)
    if preferred_hits:
        return preferred_hits[-1]
    if any_hits:
        return any_hits[-1]
    return None


def _normalize_adapter_record(
    raw: Mapping[str, Any],
    *,
    checkpoint_path: Optional[str] = None,
    metadata_source: str = "builtin",
) -> dict[str, Any]:
    """Normalize any PlatoEar adapter dict into the full self-describing metadata schema."""
    ckpt_path = str(
        raw.get("checkpoint_path")
        or checkpoint_path
        or (raw.get("checkpoint") if raw.get("checkpoint") and "/" in str(raw.get("checkpoint")) else "")
        or ""
    ).strip() or None
    ckpt_name = str(raw.get("checkpoint") or (Path(ckpt_path).name if ckpt_path else "") or "").strip() or None
    stem = Path(ckpt_name).stem if ckpt_name else ""

    raw_ver = (
        raw.get("ear_version")
        or raw.get("platoear_version")
        or raw.get("version")
    )
    if not raw_ver and (stem or raw.get("adapter_id")):
        probe_txt = f"{raw.get('adapter_id') or ''} {stem}"
        m = re.search(r"(?:platoear[_-]|^|\b)(v\d+(?:\.\d+)?[a-z0-9]*)(?:[_.-]|\b|$)", probe_txt, re.IGNORECASE)
        if m:
            raw_ver = m.group(1)
    ear_ver = _normalize_ear_version(str(raw_ver or "v5"))

    explicit_dim: Optional[int] = None
    for k in ("target_hidden_size", "hidden_size", "llm_hidden_size", "out_dim", "qwen_dim"):
        if raw.get(k) is not None and str(raw.get(k)).strip() != "":
            try:
                v = int(raw[k])
                if v > 0:
                    explicit_dim = v
                    break
            except (TypeError, ValueError):
                pass
    target_hidden_size = infer_hidden_size_for_model(
        f"{raw.get('target_backbone_family') or ''} {stem}",
        str(raw.get("adapter_id") or ""),
        explicit=explicit_dim,
    )
    family = str(raw.get("target_backbone_family") or "").strip().lower()
    if not family:
        family = _infer_backbone_family(stem, str(raw.get("adapter_id") or ""), target_hidden_size)
    protocol = str(raw.get("direct_audio_protocol") or "").strip()
    if not protocol:
        protocol = _protocol_for_family(family, target_hidden_size)
    enforce_unit_rms = _coerce_bool(
        raw.get("enforce_unit_rms"),
        default=(family == "muse_glimmer" or target_hidden_size == 6656),
    )

    adapter_id = str(raw.get("adapter_id") or "").strip()
    if not adapter_id:
        if stem:
            adapter_id = re.sub(r"_bridge$", "", stem)
        else:
            ver_slug = ear_ver.replace(".", "")
            fam_slug = "igor" if family == "muse_glimmer" else family
            adapter_id = f"platoear_{ver_slug}_moss_to_{fam_slug}"

    target_name = "Muse-Glimmer-1.5-30B" if family == "muse_glimmer" else "Qwen4-35B"
    omni_tag = " Omni" if "omni" in f"{adapter_id} {stem}".lower() else ""
    pairing_label = str(raw.get("pairing_label") or raw.get("display_name") or "").strip()
    if not pairing_label:
        if ear_ver == "v5" and family == "qwen4" and not omni_tag:
            pairing_label = "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)"
        else:
            pairing_label = f"PlatoEar {ear_ver}{omni_tag} (MOSS-0.6B → {target_name})"

    try:
        tick_ms = float(raw.get("tick_ms") or 20.0)
    except (TypeError, ValueError):
        tick_ms = 20.0

    return {
        "adapter_id": adapter_id,
        "ear_version": ear_ver,
        "model_id": str(raw.get("model_id") or "OpenMOSS-Team/MOSS-Audio-Tokenizer"),
        "pairing_label": pairing_label,
        "hidden_size": int(target_hidden_size),
        "target_hidden_size": int(target_hidden_size),
        "target_backbone_family": family,
        "direct_audio_protocol": protocol,
        "enforce_unit_rms": bool(enforce_unit_rms),
        "checkpoint": ckpt_name,
        "checkpoint_path": ckpt_path,
        "tick_ms": tick_ms,
        "metadata_source": str(raw.get("metadata_source") or metadata_source),
    }


def read_platoear_adapter_metadata(path: str | Path) -> dict[str, Any]:
    """Read self-describing PlatoEar metadata from `.safetensors` `__metadata__` and/or companion `.json` sidecar (pure stdlib)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"PlatoEar adapter file not found: {target}")

    merged: dict[str, Any] = {}
    sources: list[str] = []
    ckpt_path: Optional[Path] = None

    if target.suffix.lower() == ".safetensors":
        ckpt_path = target.resolve()
        hdr = _read_safetensors_header(target)
        st_meta = hdr.get("__metadata__")
        if isinstance(st_meta, Mapping) and st_meta:
            merged.update({str(k): v for k, v in st_meta.items()})
            sources.append("safetensors_header")
        if not any(merged.get(k) for k in ("target_hidden_size", "hidden_size", "llm_hidden_size", "out_dim", "qwen_dim")):
            inferred_dim = _infer_dim_from_safetensors_tensors(hdr)
            if inferred_dim is not None:
                merged["target_hidden_size"] = inferred_dim
                if "safetensors_header" not in sources:
                    sources.append("safetensors_header")
        sidecar_candidates = (
            target.with_suffix(".json"),
            target.with_name(f"{target.stem}.meta.json"),
            target.with_name(f"{target.name}.json"),
        )
        for sc in sidecar_candidates:
            if sc.is_file():
                try:
                    sc_data = json.loads(sc.read_text(encoding="utf-8"))
                    if isinstance(sc_data, Mapping):
                        merged.update(sc_data)
                        sources.append("json_sidecar")
                        break
                except Exception:
                    pass
    elif target.suffix.lower() == ".json":
        raw_json = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw_json, Mapping):
            raise ValueError(f"Expected JSON object in PlatoEar metadata manifest {target}")
        merged.update(raw_json)
        sources.append("json_sidecar")
        ref_ckpt = str(merged.get("checkpoint_path") or merged.get("weights_file") or merged.get("checkpoint") or "").strip()
        if ref_ckpt:
            cand = Path(ref_ckpt)
            if not cand.is_absolute():
                cand = (target.parent / cand).resolve()
            if cand.is_file() and cand.suffix.lower() == ".safetensors":
                ckpt_path = cand
                try:
                    hdr = _read_safetensors_header(cand)
                    st_meta = hdr.get("__metadata__")
                    if isinstance(st_meta, Mapping) and st_meta:
                        # Companion JSON takes precedence over embedded header if both specify a key
                        merged = {**{str(k): v for k, v in st_meta.items()}, **merged}
                        sources.insert(0, "safetensors_header")
                except Exception:
                    pass
            else:
                ckpt_path = cand
        else:
            sibling = target.with_suffix(".safetensors")
            if sibling.is_file():
                ckpt_path = sibling.resolve()
    else:
        raise ValueError(f"Unsupported PlatoEar metadata file type: {target.suffix!r}")

    source_label = "+".join(dict.fromkeys(sources)) or "filename_inferred"
    return _normalize_adapter_record(
        merged,
        checkpoint_path=str(ckpt_path) if ckpt_path is not None else None,
        metadata_source=source_label,
    )


def discover_platoear_adapters(
    search_dirs: Optional[Sequence[str | Path]] = None,
) -> list[dict[str, Any]]:
    """Pure-stdlib scan of configured local directories for `.safetensors` + `.json` PlatoEar adapter manifests."""
    dirs: list[Path] = [Path(d) for d in (search_dirs or ()) if str(d or "").strip()]
    env_dirs = str(os.environ.get("KVDECK_PLATOEAR_ADAPTER_DIRS") or "").strip()
    if env_dirs:
        for chunk in re.split(r"[:,]", env_dirs):
            c = chunk.strip()
            if c:
                dirs.append(Path(c))

    discovered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_ckpts: set[str] = set()

    for root in dirs:
        if not root.is_dir():
            continue
        # Scan safetensors first (automatically merges companion .json sidecars)
        for st_path in sorted(root.glob("*.safetensors")):
            if "platoear" not in st_path.name.lower():
                continue
            try:
                rec = read_platoear_adapter_metadata(st_path)
            except Exception:
                continue
            ckpt_key = str(rec.get("checkpoint_path") or rec.get("checkpoint") or "")
            if rec["adapter_id"] in seen_ids or (ckpt_key and ckpt_key in seen_ckpts):
                continue
            seen_ids.add(rec["adapter_id"])
            if ckpt_key:
                seen_ckpts.add(ckpt_key)
            discovered.append(rec)

        # Scan standalone JSON manifests not already paired with a safetensors file
        for js_path in sorted(root.glob("*.json")):
            if "platoear" not in js_path.name.lower():
                continue
            try:
                rec = read_platoear_adapter_metadata(js_path)
            except Exception:
                continue
            ckpt_key = str(rec.get("checkpoint_path") or rec.get("checkpoint") or "")
            if rec["adapter_id"] in seen_ids or (ckpt_key and ckpt_key in seen_ckpts):
                continue
            seen_ids.add(rec["adapter_id"])
            if ckpt_key:
                seen_ckpts.add(ckpt_key)
            discovered.append(rec)
    return discovered


def select_best_platoear_adapter(
    available_adapters: Sequence[Mapping[str, Any]],
    *,
    target_hidden_size: int,
    target_backbone_family: Optional[str] = None,
    adapter_override: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Select best-matching PlatoEar adapter for `target_hidden_size` (preferring v6.1 -> v6 -> v5), honoring `adapter_override`."""
    normalized = [_normalize_adapter_record(a) for a in available_adapters if isinstance(a, Mapping)]
    if not normalized:
        normalized = [dict(a) for a in DEFAULT_PLATOEAR_ADAPTERS]

    if adapter_override:
        ov = str(adapter_override).strip()
        ov_low = ov.lower()
        for item in normalized:
            if (
                item["adapter_id"].lower() == ov_low
                or str(item.get("checkpoint") or "").lower() == ov_low
                or str(item.get("checkpoint_path") or "").lower() == ov_low
            ):
                return item
        # Allow explicit unknown override id cleanly
        return _normalize_adapter_record({"adapter_id": ov})

    want_dim = int(target_hidden_size)
    want_fam = str(target_backbone_family or _infer_backbone_family("", "", want_dim)).strip().lower()
    candidates = [a for a in normalized if int(a.get("target_hidden_size") or a.get("hidden_size") or 0) == want_dim]
    if not candidates:
        return None
    candidates.sort(
        key=lambda a: (
            1 if str(a.get("target_backbone_family") or "").lower() == want_fam else 0,
            _ear_version_rank(a.get("ear_version")),
            1 if a.get("checkpoint_path") else 0,
            1 if "omni" in str(a.get("adapter_id") or "").lower() else 0,
        ),
        reverse=True,
    )
    return dict(candidates[0])


def find_matching_backbone_for_adapter(
    available_backbones: Sequence[Mapping[str, Any]],
    adapter: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Find the best backbone preset matching a PlatoEar adapter's `target_hidden_size` & family."""
    norm_adapter = _normalize_adapter_record(adapter)
    want_dim = int(norm_adapter["target_hidden_size"])
    want_fam = str(norm_adapter["target_backbone_family"])
    want_proto = str(norm_adapter["direct_audio_protocol"])
    matches: list[dict[str, Any]] = []
    for b in available_backbones:
        if not isinstance(b, Mapping):
            continue
        b_dim = infer_hidden_size_for_model(
            str(b.get("model_id") or ""),
            str(b.get("id") or ""),
            explicit=b.get("hidden_size"),
        )
        if b_dim == want_dim:
            matches.append(dict(b))
    if not matches:
        return None
    matches.sort(
        key=lambda b: (
            1 if str(b.get("direct_audio_protocol") or "") == want_proto else 0,
            1 if _infer_backbone_family(str(b.get("model_id") or ""), str(b.get("id") or ""), b.get("hidden_size")) == want_fam else 0,
            1 if bool(b.get("builtin")) else 0,
        ),
        reverse=True,
    )
    return matches[0]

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
    """Infer transformer hidden_size (e.g. 6656 for Muse-Glimmer, 2048 for Qwen4-35B)."""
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


def build_available_platoear_adapters(
    kernel: Any = None,
    chimera: Any = None,
    *,
    ear_health_meta: Optional[Mapping[str, Any]] = None,
    extra_search_dirs: Optional[Sequence[str | Path]] = None,
) -> list[dict[str, Any]]:
    """Build the deduplicated catalog of self-describing PlatoEar adapters (builtin + local manifests + sidecar health)."""
    available_adapters: list[dict[str, Any]] = [_normalize_adapter_record(a) for a in DEFAULT_PLATOEAR_ADAPTERS]
    by_id: dict[str, int] = {a["adapter_id"]: idx for idx, a in enumerate(available_adapters)}
    by_ckpt: dict[str, int] = {
        str(a["checkpoint"]).lower(): idx
        for idx, a in enumerate(available_adapters)
        if a.get("checkpoint")
    }

    def _merge_or_append(rec: Mapping[str, Any]) -> None:
        norm = _normalize_adapter_record(rec)
        aid = norm["adapter_id"]
        ckpt_key = str(norm.get("checkpoint") or "").lower()
        existing_idx = by_id.get(aid)
        if existing_idx is None and ckpt_key:
            existing_idx = by_ckpt.get(ckpt_key)
        if existing_idx is not None:
            cur = available_adapters[existing_idx]
            # Upgrade metadata from real local/sidecar manifest when richer
            if norm.get("checkpoint_path") and not cur.get("checkpoint_path"):
                cur["checkpoint_path"] = norm["checkpoint_path"]
            if norm.get("metadata_source") not in ("builtin", "filename_inferred"):
                cur.update({k: v for k, v in norm.items() if v is not None})
            return
        idx = len(available_adapters)
        available_adapters.append(norm)
        by_id[aid] = idx
        if ckpt_key:
            by_ckpt[ckpt_key] = idx

    # 1. Local manifest/safetensors auto-discovery (pure stdlib)
    search_dirs: list[str | Path] = list(extra_search_dirs or ())
    if kernel is not None:
        for d in getattr(kernel, "adapter_manifest_dirs", ()) or ():
            search_dirs.append(d)
    if chimera is not None and hasattr(chimera, "organ_registry"):
        for d in getattr(chimera.organ_registry, "_search_dirs", ()) or ():
            search_dirs.append(d)
    for rec in discover_platoear_adapters(search_dirs):
        _merge_or_append(rec)

    # 2. Live Ear sidecar `/health` reported adapters or active checkpoint
    if isinstance(ear_health_meta, Mapping):
        reported_list = ear_health_meta.get("available_adapters")
        if isinstance(reported_list, list):
            for item in reported_list:
                if isinstance(item, Mapping):
                    _merge_or_append({**item, "metadata_source": "sidecar_health"})
        if ear_health_meta.get("checkpoint") or ear_health_meta.get("checkpoint_path"):
            _merge_or_append(
                {
                    "ear_version": ear_health_meta.get("ear_version"),
                    "target_hidden_size": ear_health_meta.get("target_hidden_size") or ear_health_meta.get("hidden_size"),
                    "target_backbone_family": ear_health_meta.get("target_backbone_family"),
                    "direct_audio_protocol": ear_health_meta.get("direct_audio_protocol"),
                    "enforce_unit_rms": ear_health_meta.get("enforce_unit_rms"),
                    "checkpoint": ear_health_meta.get("checkpoint"),
                    "checkpoint_path": ear_health_meta.get("checkpoint_path"),
                    "metadata_source": "sidecar_health",
                }
            )

    # 3. Registered cartridge specs on `chimera.organ_registry` (skip built-in versions already covered)
    if chimera is not None and hasattr(chimera, "organ_registry"):
        try:
            for spec in chimera.organ_registry.list_specs():
                if not isinstance(spec, Mapping):
                    continue
                ver = _normalize_ear_version(str(spec.get("version") or "v5"))
                out_dim = int(spec.get("llm_hidden_size") or spec.get("out_dim") or spec.get("hidden_size") or 2048)
                ckpt_p = spec.get("checkpoint_path") or spec.get("checkpoint_name")
                # Only add if this exact (version, hidden_size) pair is not already represented
                already = any(
                    _normalize_ear_version(a.get("ear_version")) == ver
                    and int(a.get("target_hidden_size") or a.get("hidden_size") or 0) == out_dim
                    for a in available_adapters
                )
                if not already:
                    _merge_or_append(
                        {
                            "adapter_id": f"platoear_{ver.replace('.', '')}_{out_dim}d",
                            "ear_version": ver,
                            "target_hidden_size": out_dim,
                            "checkpoint_path": ckpt_p,
                            "tick_ms": float(spec.get("tick_ms") or 20.0),
                            "metadata_source": "organ_registry",
                        }
                    )
        except Exception:
            pass

    return available_adapters


def _resolve_active_adapter_record(
    chimera: Any,
    brain_model_id: str,
    brain_hidden_size: int,
    available_adapters: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Resolve active PlatoEar adapter metadata record from chimera state + catalog."""
    ear_ver = _normalize_ear_version(str(getattr(getattr(chimera, "ear_bridge", None), "active_version", "v5") or "v5"))
    explicit_id = str(getattr(chimera, "_ear_adapter_id", "") or "").strip()
    explicit_dim = getattr(chimera, "_ear_hidden_size_override", None)
    explicit_ckpt = getattr(getattr(chimera, "ear_bridge", None), "checkpoint_path", None)

    if explicit_id:
        for item in available_adapters:
            if str(item.get("adapter_id") or "") == explicit_id:
                rec = _normalize_adapter_record(item)
                if explicit_dim:
                    rec["hidden_size"] = int(explicit_dim)
                    rec["target_hidden_size"] = int(explicit_dim)
                if explicit_ckpt:
                    rec["checkpoint_path"] = str(explicit_ckpt)
                    rec["checkpoint"] = Path(str(explicit_ckpt)).name
                return rec
        return _normalize_adapter_record(
            {
                "adapter_id": explicit_id,
                "ear_version": ear_ver,
                "target_hidden_size": infer_hidden_size_for_model(brain_model_id, explicit_id, explicit=explicit_dim),
                "checkpoint_path": explicit_ckpt,
            }
        )

    # Default match against active brain unless overridden: match current ear_ver + brain_hidden_size
    for item in available_adapters:
        if (
            _normalize_ear_version(item.get("ear_version")) == ear_ver
            and int(item.get("target_hidden_size") or item.get("hidden_size") or 0) == int(brain_hidden_size)
        ):
            rec = _normalize_adapter_record(item)
            if explicit_dim:
                rec["hidden_size"] = int(explicit_dim)
                rec["target_hidden_size"] = int(explicit_dim)
            return rec

    best = select_best_platoear_adapter(available_adapters, target_hidden_size=brain_hidden_size)
    if best is not None:
        return best

    return _normalize_adapter_record(
        {
            "ear_version": ear_ver,
            "target_hidden_size": int(explicit_dim or brain_hidden_size or 2048),
            "checkpoint_path": explicit_ckpt,
        }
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
    context_window = int(  # None: the server does not say, and no number is made up
        health.get("n_ctx")
        or health.get("max_model_len")
        or getattr(adapter, "n_ctx", 0)
        or getattr(kernel, "n_ctx", 0)
        or 0
    ) or None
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
    if context_window:
        eff_max_tokens = min(eff_max_tokens, context_window)  # no answer is longer than the whole window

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

    # Catalog-only CLI endpoint overrides (NEVER hijack the active brain's own protocol!)
    catalog_overrides: dict[str, str] = {}
    if kernel is not None and isinstance(getattr(kernel, "_backbone_audio_url_overrides", None), Mapping):
        for k, v in kernel._backbone_audio_url_overrides.items():
            if str(v or "").strip():
                catalog_overrides[str(k)] = str(v).strip().rstrip("/")
    if chimera is not None:
        cat_igor = str(getattr(chimera, "_catalog_igor_audio_url", "") or "").strip().rstrip("/")
        cat_qwen4 = str(getattr(chimera, "_catalog_qwen4_audio_url", "") or "").strip().rstrip("/")
        if cat_igor and "sglang_precomputed_embeddings" not in catalog_overrides:
            catalog_overrides["sglang_precomputed_embeddings"] = cat_igor
        if cat_qwen4 and "flare_audio_embeds" not in catalog_overrides:
            catalog_overrides["flare_audio_embeds"] = cat_qwen4

    # Assemble available backbones list (servers of the settings file and of this computer with CLI URL overrides + custom + deduplicated boot)
    available_backbones: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _apply_catalog_override(entry: dict[str, Any]) -> dict[str, Any]:
        proto = str(entry.get("direct_audio_protocol") or "").strip()
        ov_url = catalog_overrides.get(proto) or catalog_overrides.get(str(entry.get("target_backbone_family") or ""))
        if ov_url:
            entry["direct_audio_url"] = ov_url
        return entry

    def _add_backbone(entry: Mapping[str, Any]) -> None:
        item = _apply_catalog_override(dict(entry))
        bid = str(item.get("id") or "").strip()
        if not bid or bid in seen_ids:
            return
        for existing in available_backbones:
            if _backbones_refer_to_same_target(existing, item):
                return
        seen_ids.add(bid)
        available_backbones.append(item)

    known = getattr(kernel, "known_servers", None)
    servers, trouble = known() if callable(known) else ([], "")
    for server in servers:
        _add_backbone(server)
    for custom in custom_backbones or []:
        if isinstance(custom, Mapping):
            _add_backbone(custom)

    # Deduplicate `boot_active` against the servers above when they refer to the same host/model
    if isinstance(boot_backbone, Mapping) and boot_backbone.get("backend_url"):
        boot_entry = dict(boot_backbone)
        boot_url_clean = str(boot_entry.get("backend_url") or "").rstrip("/")
        boot_entry["stand_in"] = not (brain_live and boot_url_clean == backend_url)
        # If live health discovered a real model replacing a placeholder, refresh boot_entry honestly
        if boot_url_clean == backend_url and model_id and str(boot_entry.get("model_id") or "") != model_id:
            boot_entry["model_id"] = model_id
            boot_dim = infer_hidden_size_for_model(model_id)
            boot_entry["hidden_size"] = boot_dim
            boot_entry["target_backbone_family"] = _infer_backbone_family(model_id, "", boot_dim)
            boot_entry["label"] = _format_active_backbone_label(
                model_id, backend_url, adapter_name, hidden_size=boot_dim
            )
            boot_entry["direct_audio_protocol"] = _protocol_for_family(
                boot_entry["target_backbone_family"], boot_dim
            )
        matched_builtin = next(
            (b for b in available_backbones if _backbones_refer_to_same_target(b, boot_entry)),
            None,
        )
        if matched_builtin is not None:
            # Merge live boot metadata into the canonical preset entry without creating a duplicate row!
            if boot_url_clean:
                matched_builtin["backend_url"] = boot_url_clean
            if boot_entry.get("context_window"):
                matched_builtin["context_window"] = int(boot_entry["context_window"])
            if boot_entry.get("kv_native_supported"):
                matched_builtin["kv_native_supported"] = True
        else:
            _apply_catalog_override(boot_entry)
            available_backbones.insert(0, boot_entry)
            seen_ids.add(str(boot_entry.get("id") or "boot_active"))

    # Match active backbone entry
    is_muse_live = _is_muse_glimmer_model(model_id)
    live_probe_entry = {
        "backend_url": backend_url,
        "model_id": model_id,
        "hidden_size": 6656 if is_muse_live else infer_hidden_size_for_model(model_id),
        "adapter": adapter_name,
        "stand_in": not brain_live and getattr(kernel, "_model_seen", None) != model_id,
    }
    matched_preset = None
    matched_exact_model = False
    if active_backbone_id:
        matched_preset = next((b for b in available_backbones if b.get("id") == active_backbone_id), None)
        if matched_preset is not None:
            matched_exact_model = (
                not matched_preset.get("model_id")
                or _normalize_model_key(str(matched_preset.get("model_id"))) == _normalize_model_key(model_id)
            )
    if matched_preset is None:
        matched_preset = next(
            (
                b
                for b in available_backbones
                if _backbones_refer_to_same_target(b, live_probe_entry)
            ),
            None,
        )
        if matched_preset is not None:
            matched_exact_model = (
                not matched_preset.get("model_id")
                or _normalize_model_key(str(matched_preset.get("model_id"))) == _normalize_model_key(model_id)
            )
    if matched_preset is None and backend_url:
        matched_preset = next(
            (b for b in available_backbones if _canonical_host_port(str(b.get("backend_url") or "")) == _canonical_host_port(backend_url)),
            None,
        )

    if is_muse_live:
        brain_hidden_size = 6656
    else:
        explicit_brain_dim = (
            int(matched_preset["hidden_size"])
            if matched_preset and matched_exact_model and matched_preset.get("hidden_size")
            else getattr(kernel, "_active_backbone_hidden_size", None)
        )
        brain_hidden_size = infer_hidden_size_for_model(model_id, "", explicit=explicit_brain_dim)

    brain_family = _infer_backbone_family(model_id, str((matched_preset or {}).get("id") or ""), brain_hidden_size)

    # ACTIVE Brain's own metadata ALWAYS wins for `direct_audio_protocol` & `direct_audio_url`!
    # CLI flags (`--chimera-muse-audio-url`, `--chimera-qwen4-audio-url`) NEVER hijack the active brain's protocol.
    if is_muse_live or brain_hidden_size == 6656 or brain_family == "muse_glimmer":
        direct_audio_protocol = "sglang_precomputed_embeddings"
        direct_audio_url = (
            igor_audio_url
            or catalog_overrides.get("sglang_precomputed_embeddings")
            or (
                str(matched_preset.get("direct_audio_url") or "")
                if matched_preset and matched_preset.get("direct_audio_protocol") == "sglang_precomputed_embeddings"
                else ""
            )
        )
        direct_audio_ready = bool(per_organ.get("brain") == "live_neural" and bool(igor_audio_url))
    elif (
        igor_audio_url
        and not qwen4_audio_url
        and not (flare_audio_enabled and flare_audio_url)
        and igor_audio_url.lower().endswith("/generate")
        and not _is_qwen4_model(model_id)
    ):
        # Legacy single-flag test harness targeting a generic mock `/generate` endpoint
        direct_audio_protocol = "sglang_precomputed_embeddings"
        direct_audio_url = igor_audio_url
        direct_audio_ready = bool(per_organ.get("brain") == "live_neural" and bool(direct_audio_url))
    else:
        direct_audio_protocol = "flare_audio_embeds"
        active_flare = qwen4_audio_url or (flare_audio_url if flare_audio_enabled else "")
        direct_audio_url = (
            active_flare
            or catalog_overrides.get("flare_audio_embeds")
            or (
                str(matched_preset.get("direct_audio_url") or "")
                if matched_preset and matched_preset.get("direct_audio_protocol") == "flare_audio_embeds"
                else ""
            )
        )
        direct_audio_ready = bool(per_organ.get("brain") == "live_neural" and bool(active_flare))

    active_id = str(
        (matched_preset or {}).get("id")
        or active_backbone_id
        or "boot_active"
    )
    if is_muse_live:
        preset_label = str((matched_preset or {}).get("label") or "")
        active_label = (
            preset_label
            if matched_exact_model and preset_label
            else _format_active_backbone_label(model_id, backend_url, adapter_name, hidden_size=6656)
        )
    else:
        active_label = str(
            ((matched_preset or {}).get("label") if matched_exact_model else None)
            or _format_active_backbone_label(model_id, backend_url, adapter_name, hidden_size=brain_hidden_size)
        )
    # A server that has not answered yet has only the adapter's stand-in for a name. The page does not show that as a model.
    if brain_live and kernel is not None:
        kernel._model_seen = model_id
    named_by_person = bool(matched_preset and matched_preset.get("id") != "boot_active" and matched_preset.get("model_id"))
    model_known = brain_live or named_by_person or getattr(kernel, "_model_seen", None) == model_id
    # Guarantee active entry exists in available_backbones without duplicating an existing target
    if active_id not in {b.get("id") for b in available_backbones}:
        active_row = {
            "id": active_id,
            "label": active_label,
            "adapter": adapter_name,
            "backend_url": backend_url,
            "model_id": model_id,
            "context_window": context_window,
            "hidden_size": brain_hidden_size,
            "target_backbone_family": brain_family,
            "kv_native_supported": kv_native_live,
            "direct_audio_protocol": direct_audio_protocol,
            "direct_audio_url": direct_audio_url or backend_url,
            "builtin": False,
        }
        dup = next((b for b in available_backbones if _backbones_refer_to_same_target(b, active_row)), None)
        if dup is not None:
            active_id = str(dup["id"])
            active_label = str(dup.get("label") or active_label)
        else:
            available_backbones.insert(0, active_row)

    # What the menu says of each: whether it runs, whether files are stored there, and how much it takes
    known_of = getattr(kernel, "servers", None)
    for i, b in enumerate(available_backbones):
        if b.get("id") == active_id:
            b.update(state="runs" if brain_live else "loads" if b.get("state") == "loads" else "off", stores=kv_native_live if brain_live else b.get("stores"), context_window=context_window)
        elif "state" not in b:
            b = {**b, "state": "not_asked", "stores": None, "context_window": None}
            available_backbones[i] = known_of.filled(b) if known_of is not None else b
    waits = kernel.local_work.wish() if hasattr(kernel, "local_work") else {}
    change = {"id": waits.get("id"), "model_id": waits["model"], "waits_for": kernel.local_work.now()} if waits else None

    # 1. Audio IN (Ear) — self-describing adapter discovery + live sidecar health
    ear_live = bool(per_organ.get("ear") == "live_neural")
    ear_attached = bool(ear_url)
    audio_in_mode = str(getattr(chimera, "_audio_in_mode", "neural_link") or "neural_link") if chimera else "off"
    ear_health_meta: dict[str, Any] = {}
    if ear_attached:
        ear_health_meta = _extract_ear_health_metadata(_probe_ear_sidecar_health(ear_url))

    available_adapters = build_available_platoear_adapters(
        kernel,
        chimera,
        ear_health_meta=ear_health_meta,
    )
    active_adapter_rec = _resolve_active_adapter_record(
        chimera,
        model_id,
        brain_hidden_size,
        available_adapters,
    )
    ear_adapter_id = str(active_adapter_rec["adapter_id"])
    ear_pairing = str(active_adapter_rec["pairing_label"])
    ear_hidden_size = int(active_adapter_rec["target_hidden_size"])
    ear_ver = str(active_adapter_rec["ear_version"])
    ear_family = str(active_adapter_rec["target_backbone_family"])
    ear_protocol = str(active_adapter_rec["direct_audio_protocol"])
    ear_enforce_unit_rms = bool(active_adapter_rec["enforce_unit_rms"])
    ear_checkpoint = active_adapter_rec.get("checkpoint")
    ear_checkpoint_path = active_adapter_rec.get("checkpoint_path")

    ear_explicit_override = bool(str(getattr(chimera, "_ear_adapter_id", "") or "").strip())
    if ear_attached and ear_health_meta:
        if not ear_explicit_override:
            health_ckpt = str(ear_health_meta.get("checkpoint") or "").strip()
            health_ckpt_path = str(ear_health_meta.get("checkpoint_path") or "").strip()
            matched_from_health = None
            if health_ckpt:
                matched_from_health = next(
                    (
                        a
                        for a in available_adapters
                        if str(a.get("checkpoint") or "").lower() == health_ckpt.lower()
                        or (health_ckpt_path and str(a.get("checkpoint_path") or "") == health_ckpt_path)
                    ),
                    None,
                )
            if matched_from_health is not None:
                ear_adapter_id = str(matched_from_health["adapter_id"])
                ear_pairing = str(matched_from_health["pairing_label"])
                ear_hidden_size = int(ear_health_meta.get("hidden_size") or matched_from_health["target_hidden_size"])
                ear_ver = str(ear_health_meta.get("ear_version") or matched_from_health["ear_version"])
                ear_family = str(ear_health_meta.get("target_backbone_family") or matched_from_health["target_backbone_family"])
                ear_protocol = str(ear_health_meta.get("direct_audio_protocol") or matched_from_health["direct_audio_protocol"])
                ear_enforce_unit_rms = (
                    bool(ear_health_meta["enforce_unit_rms"])
                    if ear_health_meta.get("enforce_unit_rms") is not None
                    else bool(matched_from_health["enforce_unit_rms"])
                )
                ear_checkpoint = health_ckpt or matched_from_health.get("checkpoint")
                ear_checkpoint_path = health_ckpt_path or matched_from_health.get("checkpoint_path")
            else:
                if health_ckpt:
                    ear_checkpoint = health_ckpt
                if health_ckpt_path:
                    ear_checkpoint_path = health_ckpt_path
                if ear_health_meta.get("ear_version"):
                    ear_ver = str(ear_health_meta["ear_version"])
                if ear_health_meta.get("hidden_size"):
                    ear_hidden_size = int(ear_health_meta["hidden_size"])
                ear_family = str(ear_health_meta.get("target_backbone_family") or _infer_backbone_family("", "", ear_hidden_size))
                ear_protocol = str(ear_health_meta.get("direct_audio_protocol") or _protocol_for_family(ear_family, ear_hidden_size))
                if ear_health_meta.get("enforce_unit_rms") is not None:
                    ear_enforce_unit_rms = bool(ear_health_meta["enforce_unit_rms"])
                else:
                    ear_enforce_unit_rms = bool(ear_family == "muse_glimmer" or ear_hidden_size == 6656)
                ver_slug = ear_ver.replace(".", "")
                if ear_hidden_size == 6656:
                    ear_adapter_id = f"platoear_{ver_slug}_moss_to_igor"
                    ear_pairing = f"PlatoEar {ear_ver} (MOSS-0.6B → Muse-Glimmer-1.5-30B)"
                else:
                    ear_adapter_id = f"platoear_{ver_slug}_moss_to_qwen4"
                    ear_pairing = (
                        "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)"
                        if ear_ver == "v5"
                        else f"PlatoEar {ear_ver} (MOSS-0.6B → Qwen4-35B)"
                    )
        else:
            if ear_health_meta.get("checkpoint") and not ear_checkpoint:
                ear_checkpoint = str(ear_health_meta["checkpoint"])
            if ear_health_meta.get("checkpoint_path") and not ear_checkpoint_path:
                ear_checkpoint_path = str(ear_health_meta["checkpoint_path"])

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
            rec_bb = find_matching_backbone_for_adapter(
                available_backbones,
                {
                    "adapter_id": ear_adapter_id,
                    "target_hidden_size": ear_hidden_size,
                    "target_backbone_family": ear_family,
                    "direct_audio_protocol": ear_protocol,
                },
            )
            compatibility_warnings.append(
                {
                    "code": "HIDDEN_SIZE_MISMATCH",
                    "severity": "warning",
                    "slot_a": "audio_in",
                    "slot_b": "brain",
                    "ear_hidden_size": ear_hidden_size,
                    "brain_hidden_size": brain_hidden_size,
                    "recommended_backbone_id": rec_bb.get("id") if rec_bb else None,
                    "recommended_backbone_label": rec_bb.get("label") if rec_bb else None,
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
                    "endpoint configured (start Studio with --chimera-muse-audio-url or --chimera-qwen4-audio-url for direct audio replies)."
                ),
            }
        )

    voice_reasoning_effort = str(
        getattr(chimera, "_voice_reasoning_effort", "low") or "low"
    ).strip().lower()
    # Both Muse-Glimmer (native `to=user<|message|>` prefill) and Qwen4 (`<think>\n\n</think>\n` prefill)
    # natively support true Thinking: Off (0 thinking tokens)!
    thinking_off_native = True
    thinking_enabled = bool(voice_reasoning_effort != "off")
    thinking_badge = "Thinking: Off" if not thinking_enabled else "Thinking: On"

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
        "include_xray": bool(getattr(chimera, "_include_xray", False)),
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
            "checkpoint_path": ear_checkpoint_path,
            "hidden_size": ear_hidden_size,
            "target_hidden_size": ear_hidden_size,
            "target_backbone_family": ear_family,
            "direct_audio_protocol": ear_protocol,
            "enforce_unit_rms": ear_enforce_unit_rms,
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
                "target_backbone_family": brain_family,
                "kv_native_live": kv_native_live,
                "direct_audio_protocol": direct_audio_protocol,
                "direct_audio_url": direct_audio_url,
                "direct_audio_ready": direct_audio_ready,
                "thinking_off_supported": thinking_off_native,
                "thinking_enabled": thinking_enabled,
                "thinking_badge": thinking_badge,
                "status": "live" if brain_live else "offline",
                "model_known": model_known,
            },
            "available_backbones": available_backbones,
            "servers_trouble": trouble,
            "change": change,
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
            "stream_endpoint_url": (
                (mouth_url[: -len("/v1/mouth/speak")] + "/v1/mouth/stream")
                if mouth_url.endswith("/v1/mouth/speak")
                else (mouth_url if mouth_url.endswith("/v1/mouth/stream") else "")
            ),
            "streaming_protocol": (
                "stateless_speak_fallback"
                if (
                    getattr(chimera, "_mouth_stream_client", None) is not None
                    and getattr(chimera._mouth_stream_client, "stream_supported", None) is False
                )
                else ("stateful_stream" if mouth_live else "simulated")
            ),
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
    target_hidden_size: Optional[int] = None,
    target_backbone_family: Optional[str] = None,
    direct_audio_protocol: Optional[str] = None,
    enforce_unit_rms: Optional[bool] = None,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Forward `POST /v1/ear/reload` (with full self-describing metadata) to a LAN-validated PlatoEar sidecar."""
    clean = validate_lan_url(ear_url, field_name="ear_url")
    origin = _normalize_origin_url(clean) or clean
    target = f"{origin}/v1/ear/reload"
    # A bare file name means "next to the checkpoint the sidecar has loaded now"
    # (the sidecar itself would look in whatever directory it was started from).
    if checkpoint_path and "/" not in checkpoint_path:
        live = str(_probe_ear_sidecar_health(origin).get("platoear_checkpoint") or "")
        if "/" in live:
            checkpoint_path = f"{live.rsplit('/', 1)[0]}/{checkpoint_path}"
    req_obj: dict[str, Any] = {
        "checkpoint_path": checkpoint_path,
        "ear_version": ear_version,
        "adapter_id": adapter_id,
    }
    if target_hidden_size is not None:
        req_obj["target_hidden_size"] = int(target_hidden_size)
    if target_backbone_family is not None:
        req_obj["target_backbone_family"] = str(target_backbone_family)
    if direct_audio_protocol is not None:
        req_obj["direct_audio_protocol"] = str(direct_audio_protocol)
    if enforce_unit_rms is not None:
        req_obj["enforce_unit_rms"] = bool(enforce_unit_rms)
    payload = json.dumps(req_obj).encode("utf-8")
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
            clear_ear_health_cache()
            return {"ok": True, "url": target, "status_code": int(resp.status), "response": body}
    except Exception as exc:
        clear_ear_health_cache()
        return {"ok": False, "url": target, "error": str(exc)}


class ArenaEloLedger:
    """Persistent local Elo (`K=32`) JSON ledger. Until December 26, 2026 it lay in the project: that one is only read, as long as there is none at `path`."""

    def __init__(self, workspace_root: Path, path: Path, *, k_factor: float = DEFAULT_ELO_K) -> None:
        self.path, self._earlier = path, Path(workspace_root) / ".kvdeck_state" / "arena_elo.json"
        self.k_factor = float(k_factor)
        self._lock = threading.RLock()

    def _load_unlocked(self) -> dict[str, Any]:
        if (path := self.path if self.path.is_file() else self._earlier).is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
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
