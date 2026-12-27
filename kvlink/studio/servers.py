"""The model servers in the menu that nobody has typed there: those in the person's own settings file, and those that run on this computer.

`~/.config/kvdeck/servers.json` is written by the person, never by KVDeck, for example:

    {"servers": [{"name": "Big card", "address": "http://192.168.1.20:8000", "model": "org/a-model"}],
     "sidecar": {"address": "http://192.168.1.20:8001"}}

`model`: without it the server is asked for its first one when it is chosen. `adapter`: `openai` (the usual one), `helios` or `llama_cpp`.
`id`: a name of your own for scripts. `audio_address`: where the model hears speech directly, if it can. `sidecar`: a second model for small jobs beside the conversation.
KVDeck contacts such an address only when the person chooses the server or presses Look again, never by itself.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

ADAPTERS = ("openai", "helios", "llama_cpp")


def settings_file() -> Path:
    return Path.home() / ".config" / "kvdeck" / "servers.json"


def _entry(address: str, model: str, adapter: str, *, name: str = "", audio: str = "", **more: Any) -> dict[str, Any]:
    from kvlink.studio import pipeline_topology as pt

    size = pt.infer_hidden_size_for_model(model)
    family = pt._infer_backbone_family(model, "", size)
    return {
        "id": f"server_{hashlib.sha256(f'{address} {model}'.encode()).hexdigest()[:10]}",
        "label": f"{name} ({pt._display_host_port(address)})" if name else pt._format_active_backbone_label(model, address, adapter),
        "adapter": adapter, "backend_url": address, "model_id": model, "context_window": 262_144, "hidden_size": size,
        "target_backbone_family": family, "kv_native_supported": adapter != "openai", "direct_audio_protocol": pt._protocol_for_family(family, size),
        "direct_audio_url": audio or address, "builtin": False, **{k: v for k, v in more.items() if v},
    }


def named() -> dict[str, Any]:
    """`servers` and `sidecar` ({} if there is none) of the settings file; `trouble`: what in it cannot be used, in plain words."""
    from kvlink.studio.pipeline_topology import validate_lan_url

    out: dict[str, Any] = {"servers": [], "sidecar": {}, "trouble": ""}
    file, trouble = settings_file(), []
    try:
        said = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return out
    except (OSError, ValueError) as exc:
        return {**out, "trouble": f"{file} cannot be read: {exc}"}
    if not isinstance(said, dict):
        return {**out, "trouble": f'{file} must be {{"servers": [...]}}'}
    listed = said.get("servers") or []
    for i, s in enumerate(listed if isinstance(listed, list) else [listed], 1):
        try:
            if not isinstance(s, Mapping):
                raise ValueError("it must have an address")
            if (adapter := str(s.get("adapter") or "openai")) not in ADAPTERS:
                raise ValueError(f"adapter {adapter!r} is not one of {', '.join(ADAPTERS)}")
            address = validate_lan_url(str(s.get("address") or ""), field_name="address")
            audio = validate_lan_url(str(s.get("audio_address") or ""), allow_empty=True, field_name="audio_address")
            out["servers"].append(_entry(address, str(s.get("model") or "").strip(), adapter, name=str(s.get("name") or "").strip(), audio=audio, id=str(s.get("id") or "")))
        except ValueError as exc:
            trouble.append(f"server {i}: {exc}")
    if side := said.get("sidecar"):
        try:
            side = side if isinstance(side, Mapping) else {"address": side}
            out["sidecar"] = {"address": validate_lan_url(str(side.get("address") or ""), field_name="address"), "model": str(side.get("model") or "").strip()}
        except ValueError as exc:
            trouble.append(f"sidecar: {exc}")
    return {**out, "trouble": f"{file}, {'; '.join(trouble)}" if trouble else ""}


def ports_here() -> list[int]:
    """The usual ports of model servers, as the terminal and the set-up page look at them."""
    from kvlink.os_core.backend_discovery import STANDARD_LOCAL_BACKEND_PROBES
    from kvlink.studio.hardware import LOCAL_BACKEND_PROBES

    return list(dict.fromkeys([*(int(p["port"]) for p in LOCAL_BACKEND_PROBES), *(port for port, _, _ in STANDARD_LOCAL_BACKEND_PROBES)]))


def on_this_computer() -> list[dict[str, Any]]:
    """The model servers that answer on 127.0.0.1 now. Only their lists of models are asked for."""
    from kvlink.os_core.backend_discovery import probe_backend

    def look(port: int) -> dict[str, Any] | None:
        found = probe_backend(f"http://127.0.0.1:{port}", timeout_s=1.0, source="auto_probe")
        if not found.reachable or not found.models:  # something else may well stand at such a port
            return None
        llama = found.details.get("llama_cpp_model")
        adapter = "openai" if not found.has_kvb else "llama_cpp" if llama else "helios"
        return _entry(found.url, llama or found.models[0], adapter, context_window=found.max_model_len)

    ports = ports_here()
    with ThreadPoolExecutor(len(ports) or 1) as pool:
        return [s for s in pool.map(look, ports) if s]
