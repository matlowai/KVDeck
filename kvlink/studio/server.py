#!/usr/bin/env python3
"""KVDeck Studio HTTP + SSE Server (`kvlink-studio`).

Hardened Localhost Security Boundary:
  - Validates `Host` header against localhost / 127.0.0.1 / [::1] on EVERY request
    (GET, POST, PUT, SSE) to defeat DNS rebinding.
  - Rejects `Origin: null` and any non-localhost `Origin` on mutating requests.
  - Requires `Content-Type: application/json` on JSON POST/PUT endpoints (blocks form-POST CSRF).
  - Requires per-boot `X-Studio-Human-Token` injected ONLY into host `index.html`.
  - Enforces strict Content-Security-Policy on Studio shell and sandboxed iframe skins.
  - Eliminates existence oracle on untrusted/agent file reads (uniform 404 for missing & denied).
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import math
import mimetypes
import os
import queue
import signal
import socket
import re
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink.chimera import (
    ChimeraDaemon,
    DEFAULT_PERSONA_PRESETS,
    enable_tcp_nodelay,
    serve_rfc6455_direct_audio_connection,
)
from kvlink.chimera import voice_takes
from kvlink.os_core.lcars_watchdog import LCARSWatchdog
from kvlink.web_server import WebServer
from kvlink.studio import by_hand, cloud_chat, definitions, first_place, going_on, loading, old_answers, other_name, second_look, second_try, servers, stopping, talks, terminals, text_search
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.agent_policy import CONTEXT_COMPACT_HIGH_WATER, DEFAULT_CODING_MAX_TOKENS, KVOS_CONTEXT_WINDOW
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.catalog import QueryPlanError
from kvlink.studio.cuts import CutPartRefused, CutUnclear
from kvlink.studio.guardrails import AccessDeniedByGuardrail, CallerView
from kvlink.studio.kernel import RevisionConflictError, StudioKernel
from kvlink.studio.memory_core import (
    CoreIntegrityError,
    HARD_FLOOR_CORE_MAX_TOKENS,
    diff_cores as _diff_memory_core_objects,
    load_checkpoint as _load_memory_core_checkpoint,
)
from kvlink.studio.cockpit_contract import build_cockpit_error, get_cockpit_manifest
from kvlink.studio.cockpit_actions import CockpitActions, voice_session
from kvlink.studio.cockpit_media import CockpitMediaManager, stream_verified_media_to_handler
from kvlink.studio.cockpit_ops import CockpitOperationError
from kvlink.studio.desk import DeskApi
from kvlink.studio.mcp_connector import ADDRESS as FOR_AGENTS, PASS as AGENT_PASS
from kvlink.studio.pilots import Pilots
from kvlink.studio.mission_control_plugin import (
    MissionControlPluginRegistry,
    build_default_mission_control_registry,
)
from kvlink.studio.portable_api import (
    CANONICAL_KVCORE_LAYERS,
    export_canonical_kvcore_layers,
)
from kvlink.studio.sidecar_pipeline import (
    NO_SIDECAR,
    SidecarOrchestrator,
    SidecarTaskSpec,
    VALID_SIDECAR_STAGES,
    named_sidecar,
    normalize_sidecar_url,
)
from kvlink.studio.state_snapshots import (
    SwipeStateSnapshotStore,
    compile_kvcore_starter,
)
from kvlink.studio.tutorial_runtime import (
    STUDIO_UI_TARGETS,
    run_tutorial_helper,
    stage_tutorial_scene,
)
from kvlink.typed_text import as_typed

SHELL_CSP = (
    "default-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "worker-src 'self' blob:; "
    "frame-src 'self' blob:; "
    "frame-ancestors 'self';"  # no other page shows Studio in a frame and catches a click on "Approve", see `frame_origin`
)


def frame_origin(value: str) -> str:
    """A page that may show Studio in a frame (`--allow-frame`): one origin such as https://huggingface.co, no patterns."""
    if not re.fullmatch(r"https?://[A-Za-z0-9.-]+(:[0-9]+)?", value):
        raise argparse.ArgumentTypeError(f"not an origin such as https://huggingface.co: {value!r}")
    return value


IFRAME_SKIN_CSP = (
    "sandbox allow-scripts; "
    "default-src 'self' 'unsafe-inline'; "
    "connect-src 'none'; "
    "img-src 'self' data: blob:; "
    "form-action 'none'; "
    "frame-ancestors 'self'"
)


A_CLICK_WAITS_S = 15.0  # so long "Connect" waits for a server. One that needs longer goes on starting, and the page hears when it is up

VALID_KVCORE_LAYERS: tuple[str, ...] = (
    "01_soul",
    "02_episodic",
    "03_lexicon",
    "04_procedural",
)
ALL_ACCEPTED_KVCORE_LAYERS: tuple[str, ...] = (
    "00_core",
    "01_soul",
    "02_episodic",
    "03_indexed",
    "03_lexicon",
    "04_procedural",
)
_FORBIDDEN_CORE_PATH_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/root",
    "/dev",
    "/" + "mnt/vault",
)


def _validate_core_layer_name(raw_layer: str) -> str:
    layer = str(raw_layer or "").strip()
    if (
        not layer
        or "\x00" in layer
        or "/" in layer
        or "\\" in layer
        or ".." in layer
        or layer not in ALL_ACCEPTED_KVCORE_LAYERS
    ):
        raise ValueError(
            f"Invalid .kvcore/ layer {raw_layer!r}; expected one of {list(ALL_ACCEPTED_KVCORE_LAYERS)}"
        )
    return layer


def _validate_core_fs_path(raw_path: str, *, field_name: str = "path") -> str:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    if "\x00" in cleaned or "\\" in cleaned:
        raise ValueError(f"{field_name} contains forbidden characters")
    parts = Path(cleaned).parts
    if ".." in parts or ".." in cleaned.split("/"):
        raise ValueError(f"Path traversal ('..') is forbidden in {field_name}: {cleaned!r}")
    resolved_str = str(Path(cleaned).resolve(strict=False))
    for prefix in _FORBIDDEN_CORE_PATH_PREFIXES:
        if resolved_str == prefix or resolved_str.startswith(prefix + "/"):
            raise ValueError(f"Access to restricted path is forbidden in {field_name}")
    return cleaned


def _page_build_stamp(page_root: Path, workspace_root: Path) -> str:
    """Changes with the page's code or the workspace, so a page left open knows it has to reload."""
    digest = hashlib.sha256(str(workspace_root).encode("utf-8"))
    for path in sorted(page_root.rglob("*")):
        if path.suffix in (".js", ".css", ".html") and path.is_file():
            digest.update(path.relative_to(page_root).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _reject_subpath_traversal(payload: dict[str, Any]) -> None:
    for key in ("subpath", "file", "filename", "path", "layer_path"):
        val = payload.get(key)
        if val is None or str(val).strip() == "":
            continue
        raw = str(val).strip()
        if "\x00" in raw or ".." in raw or "/" in raw or "\\" in raw or raw.startswith("."):
            raise ValueError(f"Path traversal rejected in '{key}': {raw!r}")


def _resolve_loopback_oauth_origin(host_header: Optional[str], bound_port: int) -> str:
    """Strictly validate HTTP Host header against allowed loopback origins for bound_port.

    Accepts only exact canonical loopback host:port matches (`127.0.0.1:<port>`,
    `localhost:<port>`, `[::1]:<port>`). Any external, spoofed, malformed, or wrong-port
    Host header safely falls back to `http://127.0.0.1:<bound_port>`.
    """
    port = int(bound_port)
    fallback = f"http://127.0.0.1:{port}"
    raw = str(host_header or "").strip()
    if not raw or any(ch in raw for ch in ("/", "\\", "@", "?", "#", " ", "\r", "\n", "\t")):
        return fallback
    low = raw.lower()
    allowed_exact = {
        f"127.0.0.1:{port}": f"http://127.0.0.1:{port}",
        f"localhost:{port}": f"http://localhost:{port}",
        f"[::1]:{port}": f"http://[::1]:{port}",
    }
    if port == 80:
        allowed_exact["127.0.0.1"] = "http://127.0.0.1:80"
        allowed_exact["localhost"] = "http://localhost:80"
        allowed_exact["[::1]"] = "http://[::1]:80"
    return allowed_exact.get(low, fallback)


def _build_cloud_chat_messages(
    kernel: Any,
    body: dict[str, Any],
    *,
    thread_id: str,
    view: Optional[CallerView] = None,
) -> list[dict[str, Any]]:
    """Assemble multi-turn conversation messages for cloud chat mirroring local linear chat history."""
    cur_msg = str(body.get("message") or "")
    sys_override = str(body["system_prompt_override"]).strip() if body.get("system_prompt_override") else None
    soul_preset = str(body["soul_preset"]).strip() if body.get("soul_preset") else None

    raw_history = body.get("history") if isinstance(body.get("history"), list) else None
    if raw_history is None and isinstance(body.get("messages"), list):
        raw_history = body.get("messages")

    if raw_history:
        msgs: list[dict[str, Any]] = []
        if sys_override:
            msgs.append({"role": "system", "content": sys_override})
        for entry in raw_history:
            if not isinstance(entry, dict):
                continue
            if "role" in entry and "content" in entry:
                role = str(entry.get("role") or "").strip().lower()
                content = str(entry.get("content") or "")
                if role in ("system", "user", "assistant") and content:
                    if role == "system" and sys_override and content.strip() == sys_override:
                        continue
                    msgs.append({"role": role, "content": content})
            elif "user" in entry or "assistant" in entry:
                u_txt = str(entry.get("user") or "")
                a_txt = str(entry.get("assistant") or "")
                if u_txt:
                    msgs.append({"role": "user", "content": u_txt})
                if a_txt:
                    msgs.append({"role": "assistant", "content": a_txt})
        if cur_msg:
            if not (msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == cur_msg):
                msgs.append({"role": "user", "content": cur_msg})
        elif not msgs:
            msgs.append({"role": "user", "content": ""})
        return msgs

    composed = kernel.compose_chat_context(
        cur_msg,
        thread_id=thread_id,
        enable_tools=False,
        view=view,
        context_mode="legacy",
        soul_preset=soul_preset,
        system_prompt_override=sys_override,
    )
    msgs = list(composed.get("messages") or [])
    if (
        len(msgs) >= 2
        and msgs[-1].get("role") == "user"
        and msgs[-2].get("role") == "user"
        and msgs[-1].get("content") == msgs[-2].get("content")
    ):
        msgs.pop()
    return msgs


def _studio_v2_dir() -> Path:
    """The v2 page: `studio_v2/` in a checkout, `kvlink/_studio_v2_assets/` in an installed package."""
    here = Path(__file__).resolve()
    checkout = here.parents[2] / "studio_v2"
    return checkout if (checkout / "index.html").is_file() else here.parents[1] / "_studio_v2_assets"


def _spatial_lens_dir() -> Path:
    """The 3D view: `tools/spatial_lens/` in a checkout, `kvlink/_spatial_lens_assets/` in an installed package."""
    here = Path(__file__).resolve()
    checkout = here.parents[2] / "tools" / "spatial_lens"
    return checkout if (checkout / "index.html").is_file() else here.parents[1] / "_spatial_lens_assets"


class StudioHTTPServer(WebServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        kernel: StudioKernel,
        *,
        tutorial_audio_default: bool = True,
        tutorial_audio_explicit: bool = False,
        chimera_mode: str = "auto",
        chimera_ear_url: Optional[str] = None,
        chimera_mouth_url: Optional[str] = None,
        chimera_reflex_url: Optional[str] = None,
        chimera_igor_audio_url: Optional[str] = None,
        chimera_qwen4_audio_url: Optional[str] = None,
        require_auth: Optional[bool] = None,
        cloud_manager: Optional[Any] = None,
        mission_control_registry: Optional[MissionControlPluginRegistry] = None,
        mission_control_source: Optional[str] = None,
        mission_control_etm_seed: Optional[str | Path] = None,
        frame_origins: tuple[str, ...] = (),
    ) -> None:
        self.shell_csp = SHELL_CSP.replace("frame-ancestors 'self'", " ".join(("frame-ancestors 'self'", *map(frame_origin, frame_origins))))
        self.kernel = kernel
        self.chimera_mode = chimera_mode
        self.require_auth = (
            bool(getattr(kernel.guardrails, "human_token", ""))
            if require_auth is None
            else bool(require_auth)
        )
        self.lcars_watchdog = LCARSWatchdog()
        self.sidecar_orchestrator = SidecarOrchestrator(**named_sidecar())
        self.state_snapshots = SwipeStateSnapshotStore()
        if cloud_manager is not None:
            self.cloud_manager = cloud_manager
        else:
            from kvlink.studio.cloud_providers import CloudProviderManager

            self.cloud_manager = CloudProviderManager()
        if mission_control_registry is not None:
            self.mission_control = mission_control_registry
        else:
            eff_mc_source = mission_control_source or os.environ.get("KVDECK_MISSION_CONTROL_SOURCE") or None
            eff_etm_seed: Optional[str | Path] = (
                mission_control_etm_seed
                or os.environ.get("KVDECK_MISSION_CONTROL_ETM_SEED")
                or (Path(kernel.state_dir) / "mission_control" / "etm_hitl_seeds.jsonl")
            )
            self.mission_control = build_default_mission_control_registry(
                kernel.workspace_root,
                source_spec=eff_mc_source,
                etm_seed_path=eff_etm_seed,
            )
        self.lines = going_on.Lines(kernel)  # answers that go on without the page
        self.open_here = talks.Open(kernel, talks.PAGE)
        self.cockpit_media = CockpitMediaManager()
        self.desk = DeskApi()
        self.pilots = kernel.pilots = Pilots(kernel)
        self.pilots.accounts = self.cloud_manager
        self.cockpit_actions = CockpitActions(kernel, self.mission_control)
        kernel.cockpit_actions = self.cockpit_actions
        if hasattr(kernel, "register_backbone_audio_url_overrides"):
            try:
                kernel.register_backbone_audio_url_overrides(
                    igor_audio_url=chimera_igor_audio_url,
                    qwen4_audio_url=chimera_qwen4_audio_url,
                )
            except ValueError:
                pass
        self.chimera = ChimeraDaemon.from_kernel(
            kernel,
            mode=chimera_mode,
            ear_url=chimera_ear_url,
            mouth_url=chimera_mouth_url,
            reflex_url=chimera_reflex_url,
            igor_audio_url=chimera_igor_audio_url,
            qwen4_audio_url=chimera_qwen4_audio_url,
        )
        kernel.loader.host.chimera, kernel.loader.host.chimera_mode = self.chimera, chimera_mode
        self.chimera_boot_reap = self.chimera.reap_stale_shm()
        self.last_saved_core_dir: Optional[str] = None
        self.tutorial_audio_default = bool(tutorial_audio_default)
        self.tutorial_audio_explicit = bool(tutorial_audio_explicit)
        self.voice_sockets: dict[socket.socket, threading.Thread] = {}
        super().__init__(server_address, StudioRequestHandler)

    def shutdown(self) -> None:
        # An open voice socket waits for the browser in a pool thread, and Python waits for that thread before it exits.
        self.pilots.close()
        self.kernel.answers.stop_all(2.0)
        open_now = list(self.voice_sockets.items())
        for sock, _thread in open_now:
            try:
                sock.shutdown(socket.SHUT_RD)
            except OSError:
                pass
        deadline = time.monotonic() + 1.5
        for _sock, thread in open_now:
            thread.join(max(0.0, deadline - time.monotonic()))
        super().shutdown()  # last: what follows serve_forever() saves and closes, after the voice sessions have ended

    def server_close(self) -> None:
        try:
            self.chimera.cleanup_shm()
            self.chimera.reap_stale_shm()
        except Exception:
            pass
        self.open_here.close()
        super().server_close()



_FULL = re.compile(r"\[Errno 28\][^:'\n]*(?::\s*'(?P<path>[^']*)')?|database or disk is full")


def say_full_disk(error: Any, root: Any) -> Any:
    """`No space left on device` as one plain sentence: what could not be written, why, and what still works."""
    found = _FULL.search(error) if isinstance(error, str) else None
    if not found:
        return error
    path = found.groupdict().get("path") or ""
    name = re.sub(r"(\.kvstudio\.[\w.]+|\.tmp[\w.-]*)$", "", Path(path).name)
    if not name or name.startswith((".tmp", "tmp")):
        name = "a file"
    why = "the disk is full"
    place = Path(path).parent if path else Path(str(root))
    try:
        disk = os.statvfs(place if place.is_dir() else str(root))
        if disk.f_bavail > 0 and disk.f_files and disk.f_favail == 0:  # the same error number for both
            why = "the disk has room but no free file slots left (it holds too many files)"
    except (OSError, AttributeError):
        pass
    return f"Could not write {name} because {why}; reading your files still works, but saving will not until you make room."

_ALL_REQUESTS = os.environ.get("KVDECK_LOG_REQUESTS", "").strip().lower() in ("1", "on", "yes", "true")  # else only those that failed


def nobody_answers(health: dict[str, Any], backend: str, loadable: Sequence[str] = ()) -> str:
    """For the terminal, at the start: what a missing model server means and what to do. Empty if one answers. `loadable`: models that KVDeck can load itself."""
    if health.get("live"):
        return ""
    if loadable:
        return f"No model server answers at {backend}. KVDeck can load {' or '.join(loadable)}: choose it in the page, under the name of the model at the box for your question."
    return (
        f"No model server answers at {backend}, so nobody will answer your questions yet. KVDeck asks there again with each question. "
        'How to start one: "Start it" and "Without such a card" at https://github.com/matlowai/KVDeck#start-it'
    )


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    _others: Optional[bool] = None  # whether another user of this computer has made this connection
    server: StudioHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Browser event streams and audio upgrades carry scoped query credentials.
        # Never print URL query parameters in routine access logs.
        import re
        if re.search(r"/api/studio/terminals/(type|stream) .* 200", fmt % args):
            return  # one for each key, and many while a program prints much
        if not _ALL_REQUESTS and re.search(r'" [123]\d\d ', fmt % args):
            return  # the page asks every few seconds, and that would push away what a person can use
        line = re.sub(r'\?[^\s"]+', '?[redacted]', fmt % args)
        print(f"[kvlink-studio] {self.address_string()} {line}", flush=True)

    @property
    def kernel(self) -> StudioKernel:
        return self.server.kernel

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except OSError as e:
            if e.errno != errno.ENOSPC:
                raise
            self.close_connection = True
            self.send_json(507, {"ok": False, "error": str(e)})

    def send_json(self, code: int, obj: Any) -> None:
        if isinstance(obj, dict) and obj.get("error"):
            obj = {**obj, "error": say_full_disk(obj["error"], getattr(self.server.kernel, "workspace_root", "."))}
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}

    def _build_kvcore_layers_payload(self) -> dict[str, Any]:
        """Read all 4 editable `.kvcore/` layers (`01_soul`, `02_episodic`, `03_lexicon`, `04_procedural`)."""
        core = self.kernel.active_memory_core
        if core is None:
            core = self.kernel.sync_active_memory_core()
        status = self.kernel.get_memory_core_status()
        ov = core.soul.growth_policy.router_overrides or {}

        voe_deadzone = float(ov.get("voe_tau_deadzone", status.get("voe_tau_deadzone", 0.25)))
        voe_escalate = float(ov.get("voe_tau_escalate", 0.70))
        voice_pack = str(
            ov.get("voice_pack")
            or getattr(self.server.chimera.streaming_config, "persona_preset", "hero")
            or "hero"
        )

        # 02_episodic: live B10 facts + RetconShear tombstones + CausalEvents + l3_lessons.md
        chimera_status = self.server.chimera.get_status()
        facts = list(chimera_status.get("b10_facts") or [])
        tombstones = list(chimera_status.get("b10_tombstones") or [])
        for ev in core.history.events:
            if getattr(ev, "tainted", False):
                tombstones.append({
                    "key": ev.target,
                    "superseded_value": ev.change_summary,
                    "replaced_by": "[TAINTED]",
                    "reason": ev.taint_reason or "cascading_tombstone",
                    "event_id": ev.event_id,
                    "ts_ms": round(float(ev.timestamp) * 1000.0, 2),
                })

        # 03_lexicon: stored terms (pure read, never mutates core_sha256)
        raw_lex = ov.get("lexicon")
        terms: list[dict[str, str]] = []
        if isinstance(raw_lex, list):
            for entry in raw_lex:
                if isinstance(entry, dict) and str(entry.get("term") or "").strip():
                    terms.append({
                        "term": str(entry.get("term") or "").strip(),
                        "pronunciation": str(entry.get("pronunciation") or "").strip(),
                        "notes": str(entry.get("notes") or "").strip(),
                    })

        # 04_procedural: skills/tools/goodies stored in core + world/reflex telemetry
        raw_proc = ov.get("procedural_goodies")
        proc_items: list[dict[str, Any]] = []
        if isinstance(raw_proc, list):
            for entry in raw_proc:
                if isinstance(entry, dict) and str(entry.get("id") or entry.get("name") or "").strip():
                    proc_items.append({
                        "id": str(entry.get("id") or entry.get("name") or "").strip(),
                        "name": str(entry.get("name") or entry.get("id") or "").strip(),
                        "kind": str(entry.get("kind") or "goodie").strip(),
                        "enabled": bool(entry.get("enabled", True)),
                        "description": str(entry.get("description") or "").strip(),
                    })

        manifest = core.build_manifest()
        base_payload = {
            "ok": True,
            "core_id": core.core_id,
            "soul_id": core.soul.soul_id,
            "core_sha256": manifest["core_sha256"],
            "layer_hashes": manifest["layer_hashes"],
            "sha256_verified": True,
            "last_saved_bundle_dir": self.server.last_saved_core_dir,
            "layers": {
                "01_soul": {
                    "soul_id": core.soul.soul_id,
                    "name": core.soul.name,
                    "description": core.soul.description,
                    "principles": list(core.soul.principles),
                    "default_max_tokens": int(core.soul.growth_policy.default_max_tokens),
                    "voe_tau_deadzone": round(voe_deadzone, 4),
                    "voe_tau_escalate": round(voe_escalate, 4),
                    "voe_alpha": float(status.get("voe_alpha", 0.0)),
                    "voe_state": str(status.get("voe_state", "CALM_ZERO")),
                    "voice_pack": voice_pack,
                    "available_voice_packs": sorted(DEFAULT_PERSONA_PRESETS.keys()),
                    "lora_anchor": core.soul.growth_policy.lora_anchor,
                },
                "02_episodic": {
                    "facts": facts,
                    "tombstones": tombstones[-32:],
                    "events": [ev.to_dict() for ev in core.history.events[-50:]],
                    "lessons_md": core.history.lessons_md,
                    "tombstone_count": len(tombstones),
                    "stale_bleed_pct": status.get("stale_bleed_pct"),
                    "stale_bleed_status": status.get("stale_bleed_status", "unmeasured"),
                },
                "03_lexicon": {
                    "terms": terms,
                    "count": len(terms),
                },
                "04_procedural": {
                    "items": proc_items,
                    "count": len(proc_items),
                    "mounted_bricks": list(core.world.brick_ids),
                    "hebbian_edge_count": len(core.reflexes.hebbian_edges),
                    "cow_stats": dict(core.reflexes.cow_stats),
                    "step_t": int(core.reflexes.step_t),
                },
            },
            "manifest": manifest,
        }
        canonical = export_canonical_kvcore_layers(
            core,
            legacy_layers_payload=base_payload,
            core_status=status,
            chimera_status=chimera_status,
        )
        base_payload["canonical_schema"] = canonical["schema"]
        base_payload["layer_mapping"] = canonical["layer_mapping"]
        base_payload["canonical_layers"] = canonical["canonical_layers"]
        return base_payload

    def _apply_kvcore_layer_edit(self, body: dict[str, Any]) -> dict[str, Any]:
        """Fail-closed edit to one of the 4 `.kvcore/` layers with live SHA-256 recomputation."""
        _reject_subpath_traversal(body)
        layer = _validate_core_layer_name(str(body.get("layer") or ""))
        core = self.kernel.active_memory_core
        if core is None:
            core = self.kernel.sync_active_memory_core()
        action = str(body.get("action") or "update").strip().lower()
        data = body.get("data") if isinstance(body.get("data"), dict) else body

        if layer == "00_core":
            if "default_max_tokens" in data and data["default_max_tokens"] is not None:
                mt = int(data["default_max_tokens"])
                if mt < HARD_FLOOR_CORE_MAX_TOKENS:
                    raise ValueError(
                        f"default_max_tokens ({mt}) violates hard floor (>= {HARD_FLOOR_CORE_MAX_TOKENS})"
                    )
                core.soul.growth_policy.default_max_tokens = mt
            if "lora_anchor" in data and data["lora_anchor"] is not None:
                core.soul.growth_policy.lora_anchor = str(data["lora_anchor"]).strip()

        elif layer == "01_soul":
            if "name" in data and data["name"] is not None:
                nm = str(data["name"]).strip()
                if not nm:
                    raise ValueError("Soul persona name must be non-empty")
                core.soul.name = nm
            if "description" in data and data["description"] is not None:
                core.soul.description = str(data["description"]).strip()
            if "principles" in data and data["principles"] is not None:
                raw_p = data["principles"]
                if isinstance(raw_p, str):
                    rules = [ln.strip() for ln in raw_p.splitlines() if ln.strip()]
                elif isinstance(raw_p, list):
                    rules = [str(ln).strip() for ln in raw_p if str(ln or "").strip()]
                else:
                    raise ValueError("principles must be a list of strings or newline-delimited text")
                core.soul.principles = rules
            if "default_max_tokens" in data and data["default_max_tokens"] is not None:
                mt = int(data["default_max_tokens"])
                if mt < HARD_FLOOR_CORE_MAX_TOKENS:
                    raise ValueError(
                        f"default_max_tokens ({mt}) violates hard floor (>= {HARD_FLOOR_CORE_MAX_TOKENS})"
                    )
                core.soul.growth_policy.default_max_tokens = mt

            ov = core.soul.growth_policy.router_overrides
            if "voe_tau_deadzone" in data and data["voe_tau_deadzone"] is not None:
                dz = float(data["voe_tau_deadzone"])
                if not math.isfinite(dz) or dz < 0.0 or dz > 0.95:
                    raise ValueError("voe_tau_deadzone must be in [0.0, 0.95]")
                ov["voe_tau_deadzone"] = round(dz, 4)
            if "voe_tau_escalate" in data and data["voe_tau_escalate"] is not None:
                esc = float(data["voe_tau_escalate"])
                if not math.isfinite(esc) or esc < 0.05 or esc > 1.0:
                    raise ValueError("voe_tau_escalate must be in [0.05, 1.0]")
                ov["voe_tau_escalate"] = round(esc, 4)
            if "voe_tau_deadzone" in ov and "voe_tau_escalate" in ov:
                if float(ov["voe_tau_escalate"]) < float(ov["voe_tau_deadzone"]):
                    raise ValueError("voe_tau_escalate must be >= voe_tau_deadzone")
            if "voice_pack" in data and data["voice_pack"] is not None:
                vp = str(data["voice_pack"]).strip().lower()
                if vp not in DEFAULT_PERSONA_PRESETS:
                    raise ValueError(
                        f"Unknown voice_pack={vp!r}; expected one of {sorted(DEFAULT_PERSONA_PRESETS)}"
                    )
                ov["voice_pack"] = vp
                self.server.chimera.update_streaming_config({"persona_preset": vp})

        elif layer == "02_episodic":
            if action in ("upsert_fact", "add_fact", "update_fact", "update") and (
                "key" in data and "value" in data
            ):
                k = str(data.get("key") or "").strip().lower()
                v = str(data.get("value") or "").strip()
                why = str(data.get("why") or "Updated via Studio .kvcore/ 02_episodic editor").strip()
                if not k or not v:
                    raise ValueError("Both 'key' and 'value' are required for B10 fact upsert")
                self.server.chimera.upsert_b10_fact(k, v, source="kvcore_editor")
                core.supersede_event(
                    target=f"b10:{k}",
                    change_summary=f"{k}={v}",
                    why=why,
                    source_tag="file_edit",
                    tombstone_reason="retcon_shear_supersede",
                )
            elif action in ("tombstone_fact", "tombstone"):
                k = str(data.get("key") or "").strip().lower()
                reason = str(data.get("reason") or "retcon_shear_tombstone").strip()
                if not k:
                    raise ValueError("'key' is required for RetconShear tombstone")
                self.server.chimera.tombstone_b10_fact(k, reason=reason)
                core.history.invalidate_event_cascade(target=f"b10:{k}", reason=reason)
                if k.startswith("b10:"):
                    core.history.invalidate_event_cascade(target=k, reason=reason)
            elif action in ("update_lessons", "lessons") or "lessons_md" in data:
                core.history.lessons_md = str(data.get("lessons_md") or "")
            else:
                raise ValueError(f"Unsupported 02_episodic action={action!r}")

        elif layer == "03_lexicon":
            ov = core.soul.growth_policy.router_overrides
            existing = [dict(x) for x in (ov.get("lexicon") or []) if isinstance(x, dict)]
            if action in ("upsert_term", "add_term", "update"):
                term = str(data.get("term") or "").strip()
                pron = str(data.get("pronunciation") or "").strip()
                notes = str(data.get("notes") or "").strip()
                if not term or not pron:
                    raise ValueError("Both 'term' and 'pronunciation' are required for 03_lexicon")
                updated = False
                for entry in existing:
                    if str(entry.get("term") or "").strip().lower() == term.lower():
                        entry["term"] = term
                        entry["pronunciation"] = pron
                        entry["notes"] = notes
                        updated = True
                        break
                if not updated:
                    existing.append({"term": term, "pronunciation": pron, "notes": notes})
                existing.sort(key=lambda e: str(e.get("term") or "").lower())
                ov["lexicon"] = existing
            elif action in ("delete_term", "remove_term", "delete"):
                term = str(data.get("term") or "").strip().lower()
                if not term:
                    raise ValueError("'term' is required to delete from 03_lexicon")
                ov["lexicon"] = [
                    e for e in existing if str(e.get("term") or "").strip().lower() != term
                ]
            elif action == "set_terms":
                raw_terms = data.get("terms")
                if not isinstance(raw_terms, list):
                    raise ValueError("'terms' must be a list")
                cleaned_terms: list[dict[str, str]] = []
                for e in raw_terms:
                    if not isinstance(e, dict):
                        continue
                    t = str(e.get("term") or "").strip()
                    p = str(e.get("pronunciation") or "").strip()
                    if t and p:
                        cleaned_terms.append({
                            "term": t,
                            "pronunciation": p,
                            "notes": str(e.get("notes") or "").strip(),
                        })
                cleaned_terms.sort(key=lambda e: e["term"].lower())
                ov["lexicon"] = cleaned_terms
            else:
                raise ValueError(f"Unsupported 03_lexicon action={action!r}")

        elif layer == "04_procedural":
            ov = core.soul.growth_policy.router_overrides
            existing = [dict(x) for x in (ov.get("procedural_goodies") or []) if isinstance(x, dict)]
            valid_kinds = ("skill", "tool", "voice_pack", "goodie")
            if action in ("upsert_item", "add_item", "update"):
                name = str(data.get("name") or "").strip()
                item_id = str(data.get("id") or name).strip().lower().replace(" ", "_")
                kind = str(data.get("kind") or "goodie").strip().lower()
                if not name or not item_id:
                    raise ValueError("'name' is required for 04_procedural item")
                if kind not in valid_kinds:
                    raise ValueError(f"Unsupported item kind={kind!r}; expected one of {list(valid_kinds)}")
                enabled = bool(data.get("enabled", True))
                desc = str(data.get("description") or "").strip()
                updated = False
                for entry in existing:
                    if str(entry.get("id") or "").strip().lower() == item_id:
                        entry["name"] = name
                        entry["kind"] = kind
                        entry["enabled"] = enabled
                        entry["description"] = desc
                        updated = True
                        break
                if not updated:
                    existing.append({
                        "id": item_id,
                        "name": name,
                        "kind": kind,
                        "enabled": enabled,
                        "description": desc,
                    })
                existing.sort(key=lambda e: str(e.get("id") or "").lower())
                ov["procedural_goodies"] = existing
            elif action in ("toggle_item", "toggle"):
                item_id = str(data.get("id") or "").strip().lower()
                if not item_id:
                    raise ValueError("'id' is required for toggle_item")
                found = False
                for entry in existing:
                    if str(entry.get("id") or "").strip().lower() == item_id:
                        if "enabled" in data and data["enabled"] is not None:
                            entry["enabled"] = bool(data["enabled"])
                        else:
                            entry["enabled"] = not bool(entry.get("enabled", True))
                        found = True
                        break
                if not found:
                    raise ValueError(f"Procedural item not found: {item_id!r}")
                ov["procedural_goodies"] = existing
            elif action in ("delete_item", "remove_item", "delete"):
                item_id = str(data.get("id") or "").strip().lower()
                if not item_id:
                    raise ValueError("'id' is required for delete_item")
                ov["procedural_goodies"] = [
                    e for e in existing if str(e.get("id") or "").strip().lower() != item_id
                ]
            elif action == "set_items":
                raw_items = data.get("items")
                if not isinstance(raw_items, list):
                    raise ValueError("'items' must be a list")
                cleaned_items: list[dict[str, Any]] = []
                for e in raw_items:
                    if not isinstance(e, dict):
                        continue
                    nm = str(e.get("name") or "").strip()
                    iid = str(e.get("id") or nm).strip().lower().replace(" ", "_")
                    knd = str(e.get("kind") or "goodie").strip().lower()
                    if nm and iid and knd in valid_kinds:
                        cleaned_items.append({
                            "id": iid,
                            "name": nm,
                            "kind": knd,
                            "enabled": bool(e.get("enabled", True)),
                            "description": str(e.get("description") or "").strip(),
                        })
                cleaned_items.sort(key=lambda e: e["id"].lower())
                ov["procedural_goodies"] = cleaned_items
            else:
                raise ValueError(f"Unsupported 04_procedural action={action!r}")

        elif layer == "03_indexed":
            ov = core.soul.growth_policy.router_overrides
            if "lexicon_terms" in data or "terms" in data or action in ("upsert_term", "delete_term", "set_terms"):
                raw_terms = data.get("lexicon_terms", data.get("terms"))
                if raw_terms is not None:
                    if not isinstance(raw_terms, list):
                        raise ValueError("'terms' must be a list")
                    cleaned_t: list[dict[str, str]] = []
                    for e in raw_terms:
                        if isinstance(e, dict) and str(e.get("term") or "").strip() and str(e.get("pronunciation") or "").strip():
                            cleaned_t.append({
                                "term": str(e["term"]).strip(),
                                "pronunciation": str(e["pronunciation"]).strip(),
                                "notes": str(e.get("notes") or "").strip(),
                            })
                    cleaned_t.sort(key=lambda x: x["term"].lower())
                    ov["lexicon"] = cleaned_t
                elif action == "upsert_term":
                    term = str(data.get("term") or "").strip()
                    pron = str(data.get("pronunciation") or "").strip()
                    if not term or not pron:
                        raise ValueError("Both 'term' and 'pronunciation' are required for 03_indexed lexicon upsert")
                    existing = [dict(x) for x in (ov.get("lexicon") or []) if isinstance(x, dict)]
                    existing = [e for e in existing if str(e.get("term") or "").strip().lower() != term.lower()]
                    existing.append({"term": term, "pronunciation": pron, "notes": str(data.get("notes") or "").strip()})
                    existing.sort(key=lambda x: str(x.get("term") or "").lower())
                    ov["lexicon"] = existing
            if "procedural_items" in data or "items" in data:
                raw_items = data.get("procedural_items", data.get("items"))
                if not isinstance(raw_items, list):
                    raise ValueError("'items' must be a list")
                valid_kinds = ("skill", "tool", "voice_pack", "goodie")
                cleaned_p: list[dict[str, Any]] = []
                for e in raw_items:
                    if not isinstance(e, dict):
                        continue
                    nm = str(e.get("name") or "").strip()
                    iid = str(e.get("id") or nm).strip().lower().replace(" ", "_")
                    knd = str(e.get("kind") or "goodie").strip().lower()
                    if nm and iid and knd in valid_kinds:
                        cleaned_p.append({
                            "id": iid,
                            "name": nm,
                            "kind": knd,
                            "enabled": bool(e.get("enabled", True)),
                            "description": str(e.get("description") or "").strip(),
                        })
                cleaned_p.sort(key=lambda x: x["id"].lower())
                ov["procedural_goodies"] = cleaned_p

        core.updated_at = round(time.time(), 6)
        saved_bundle_dir: Optional[str] = None
        if bool(body.get("persist", False)):
            raw_save_dir = str(body["save_dir"]) if body.get("save_dir") is not None else None
            if raw_save_dir:
                _validate_core_fs_path(raw_save_dir, field_name="save_dir")
            save_res = self.kernel.save_memory_core(
                tag=str(body["tag"]) if body.get("tag") is not None else None,
                save_dir=raw_save_dir,
            )
            saved_bundle_dir = save_res.get("bundle_dir")
            if saved_bundle_dir:
                self.server.last_saved_core_dir = str(saved_bundle_dir)

        payload = self._build_kvcore_layers_payload()
        payload["layer"] = layer
        payload["data"] = (
            payload["layers"][layer]
            if layer in payload["layers"]
            else payload["canonical_layers"][layer]
        )
        if saved_bundle_dir:
            payload["saved_bundle_dir"] = saved_bundle_dir
        self.kernel.emit("state_sync", {"reason": "kvcore_layer_updated", "layer": layer, "core_sha256": payload["core_sha256"]})
        return payload

    def _require_valid_host(self) -> bool:
        expected_port = self.server.server_address[1]
        ok, reason = self.kernel.guardrails.verify_host_header(dict(self.headers.items()), expected_port=expected_port)
        if not ok:
            if self.command == "GET" and "text/html" in (self.headers.get("Accept") or "") and self.headers.get("Host"):  # a person with a browser, not a program
                raw = other_name.page(str(self.headers.get("Host")), expected_port).encode()
                self.send_response(403)
                for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(raw))), ("Cache-Control", "no-store"), ("X-Frame-Options", "DENY")):
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)
                return False
            self.send_json(403, {"error": reason, "code": "INVALID_HOST_HEADER"})
            return False
        return True

    def _at_this_computer(self) -> bool:
        if self._others is None:  # once for each connection
            self._others = terminals.somebody_else(self.connection)
        return not self._others and terminals.local(dict(self.headers.items()), str((self.client_address or ("",))[0]).lower())

    def _not_from_here(self, patch: Any) -> bool:
        """The switch for typing from other computers is not switched on from one of them."""
        if not isinstance(patch, dict) or "terminal_from_other_computers" not in patch or self._at_this_computer():
            return False
        self.send_json(403, {"ok": False, "error": "This setting can only be changed at the computer on which KVDeck runs, with the page opened at its own address there (127.0.0.1), not through a proxy", "code": "THIS_COMPUTER_ONLY"})
        return True

    def _handle_terminals(self, what: str, body: dict[str, Any]) -> None:
        """The person's terminals. The caller has looked at the key, the Origin and the kind of the request."""
        ts = self.kernel.terminals
        types = self._at_this_computer() or ts.from_elsewhere or bool(self.kernel.config_store.get("terminal_from_other_computers"))
        if what == "stream":
            at = body.get("at")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with contextlib.suppress(OSError):
                self.wfile.write(json.dumps({"types": types, "possible": terminals.possible(), "why": "" if terminals.possible() else terminals.NOT_HERE}).encode() + b"\n")
                for line in ts.stream({str(k): int(v) for k, v in at.items()} if isinstance(at, dict) else {}, self.connection):
                    self.wfile.write(line)
                    self.wfile.flush()
            return
        if not types:
            self.send_json(403, {"ok": False, "error": "From another computer, or through a proxy, you can read along here, not type. To type, open KVDeck at the computer on which it runs, at its own address there (127.0.0.1). There the settings can also allow typing from elsewhere.", "code": "THIS_COMPUTER_ONLY"})
            return
        try:
            number = str(body.get("id") or "")
            if what == "open":
                self.send_json(200, {"ok": True, "id": ts.open(cols=int(body.get("cols") or 80), rows=int(body.get("rows") or 24)).id})
                return
            if what == "type":
                ts.typed(number, str(body.get("text") or ""))
            elif what == "size":
                ts.get(number).size(int(body.get("cols") or 80), int(body.get("rows") or 24))
            elif what == "close":
                ts.close(number)
            else:
                self.send_json(404, {"ok": False, "error": "Unknown terminal endpoint"})
                return
            self.send_json(200, {"ok": True})
        except (TypeError, ValueError) as e:
            self.send_json(409, {"ok": False, "error": str(e), "code": "NO_TERMINAL"})

    def _is_loopback_client(self) -> bool:
        try:
            addr = str((self.client_address or ("", 0))[0] or "").strip().lower()
        except Exception:
            return False
        return addr in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost")

    def _require_scoped_auth(
        self,
        qs: dict[str, list[str]],
        *,
        scope: str,
        allow_query_token: bool = False,
    ) -> Optional[CallerView]:
        """Codex Astra P0.6: enforce scoped human authorization consistently across protected GET & WS paths.

        - Preserves frictionless local loopback dev mode ONLY when auth is explicitly disabled
          (`server.require_auth == False` or `guardrails.human_token == ""`) AND client is loopback.
        - Fails closed with HTTP 403 (`HUMAN_PRINCIPAL_REQUIRED`) whenever auth is enabled and
          the caller lacks a valid human token (`X-Studio-Human-Token`, `Authorization: Bearer ...`,
          or `?token=...` when `allow_query_token=True`) or narrowed down to `actor=agent`.
        """
        origin = str(self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                self.send_json(
                    403,
                    {
                        "ok": False,
                        "error": "Origin: null is rejected on protected routes",
                        "code": "HUMAN_AUTH_OR_CSRF_FAILED",
                        "scope": scope,
                    },
                )
                return None
            parsed_o = urllib.parse.urlparse(origin)
            ohost = (parsed_o.hostname or "").lower()
            if not self.kernel.guardrails._is_host_allowed(ohost, ("127.0.0.1", "localhost", "[::1]", "::1")):
                self.send_json(
                    403,
                    {
                        "ok": False,
                        "error": f"Disallowed Origin host: {ohost}",
                        "code": "HUMAN_AUTH_OR_CSRF_FAILED",
                        "scope": scope,
                    },
                )
                return None

        auth_enabled = bool(getattr(self.server, "require_auth", True)) and bool(
            getattr(self.kernel.guardrails, "human_token", "")
        )
        if not auth_enabled:
            if not self._is_loopback_client():
                self.send_json(
                    403,
                    {
                        "ok": False,
                        "error": f"Loopback required when auth token is unconfigured ({scope})",
                        "code": "HUMAN_PRINCIPAL_REQUIRED",
                        "scope": scope,
                    },
                )
                return None
            req_actor = str((qs.get("actor") or [""])[0] or "").strip().lower()
            if req_actor == "agent":
                self.send_json(
                    403,
                    {
                        "ok": False,
                        "error": f"Human principal required for {scope}",
                        "code": "HUMAN_PRINCIPAL_REQUIRED",
                        "scope": scope,
                    },
                )
                return None
            return self.kernel.resolve_view(CallerView(principal="human", view_id="human:loopback_dev"))

        view = self._resolve_caller_view(qs, allow_query_token=allow_query_token)
        if view.principal != "human":
            self.send_json(
                403,
                {
                    "ok": False,
                    "error": f"Human principal required for {scope}",
                    "code": "HUMAN_PRINCIPAL_REQUIRED",
                    "scope": scope,
                },
            )
            return None
        return view

    def _require_human_request(self, require_json: bool = False) -> bool:
        if not self._require_valid_host():
            return False
        auth_enabled = bool(getattr(self.server, "require_auth", True)) and bool(
            getattr(self.kernel.guardrails, "human_token", "")
        )
        if not auth_enabled and self._is_loopback_client():
            if require_json:
                ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ct != "application/json":
                    self.send_json(415, {"error": f"Content-Type must be application/json (got '{ct or 'none'}')", "code": "HUMAN_AUTH_OR_CSRF_FAILED"})
                    return False
            return True
        ok, reason = self.kernel.guardrails.verify_human_request(
            dict(self.headers.items()),
            require_json_content_type=require_json,
        )
        if not ok:
            code = 415 if "Content-Type" in reason else 403
            self.send_json(code, {"error": reason, "code": "HUMAN_AUTH_OR_CSRF_FAILED"})
            return False
        return True

    def _require_human_json_request(self) -> bool:
        return self._require_human_request(require_json=True)

    def _resolve_caller_view(
        self,
        qs: dict[str, list[str]],
        body: Optional[dict[str, Any]] = None,
        allow_query_token: bool = False,
    ) -> CallerView:
        """Derive immutable `CallerView` strictly server-side.

        A request gets `principal="human"` ONLY when `X-Studio-Human-Token` matches
        `self.kernel.guardrails.human_token` (or `?token=<human_token>` on SSE when
        `allow_query_token=True`). `?actor=agent` (or body `actor="agent"`) may ALWAYS
        narrow a human-authenticated request down to `"agent"` for preview/testing,
        and NEVER escalate an unauthenticated request to `"human"`.
        """
        hdr_ok, _ = self.kernel.guardrails.verify_human_request(
            dict(self.headers.items()),
            require_json_content_type=False,
        )
        tok_ok = False
        if not hdr_ok and allow_query_token:
            q_tok = (qs.get("token") or [""])[0]
            tok_ok = self.kernel.guardrails.verify_human_token(q_tok)
        is_human = bool(hdr_ok or tok_ok)

        raw_actor = (qs.get("actor") or [None])[0]
        if raw_actor is None and isinstance(body, dict) and body.get("actor") is not None:
            raw_actor = str(body.get("actor"))
        req_actor = str(raw_actor or "").strip().lower()

        if is_human and req_actor != "agent":
            principal = "human"
        else:
            principal = "agent"

        # Optional narrowing via horizon_rank (never raises above policy horizon for agent!)
        raw_hr = (qs.get("horizon_rank") or [None])[0]
        if raw_hr is None and isinstance(body, dict) and body.get("horizon_rank") is not None:
            raw_hr = body.get("horizon_rank")
        req_hr: Optional[int] = None
        if raw_hr is not None and str(raw_hr).strip() != "":
            try:
                req_hr = int(raw_hr)
            except (TypeError, ValueError):
                req_hr = None

        raw_strip = (qs.get("strip_summaries") or [None])[0]
        if raw_strip is None and isinstance(body, dict) and body.get("strip_summaries") is not None:
            raw_strip = body.get("strip_summaries")
        if raw_strip is not None:
            strip_sum = str(raw_strip).strip().lower() in ("1", "true", "yes")
        else:
            strip_sum = bool(principal == "agent" and req_hr is not None)

        raw_vid = (qs.get("view_id") or [None])[0]
        if raw_vid is None and isinstance(body, dict) and body.get("view_id"):
            raw_vid = str(body.get("view_id"))
        view_id = str(raw_vid or "").strip() or (
            f"{principal}:h{req_hr}" if req_hr is not None else principal
        )

        return self.kernel.resolve_view(
            CallerView(
                principal=principal,
                view_id=view_id,
                horizon_rank=req_hr,
                strip_summaries=strip_sum,
            )
        )

    def _send_sse(self, event_name: str, data: dict[str, Any], *, event_id: Optional[int | str] = None) -> None:
        if data.get("error"):
            data = {**data, "error": say_full_disk(data["error"], getattr(self.server.kernel, "workspace_root", "."))}
        eid = event_id if event_id is not None else data.get("cursor")
        prefix = f"id: {eid}\n" if eid is not None else ""
        msg = f"{prefix}event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    _line: Optional[going_on.Line] = None
    _page_gone = False

    @contextlib.contextmanager
    def _going_on(self, answer: stopping.Answer, body: Mapping[str, Any], kind: str, view: Optional[CallerView] = None) -> Iterator[None]:
        """What is answered inside goes on without the page. Not for incognito, and not for an agent that asks: their answers end with the line."""
        if body.get("ephemeral") or body.get("incognito") or view is not None and view.principal != "human" or body.get("lane_id"):
            yield
            return
        self.connection.settimeout(going_on.PAGE_S)
        with self.server.lines.begin(answer, str(body.get("message") or ""), kind) as self._line:
            yield

    def _say(self, event_name: str, data: dict[str, Any]) -> None:
        """One event of an answer: to the page that asked, and to every other one that reads it."""
        line = self._line
        if line is not None:
            line.say(event_name, data)
        if self._page_gone:
            return
        try:
            self._send_sse(event_name, data)
        except OSError:
            self._page_gone = True  # also what is still said about this error goes nowhere, without a word in the terminal
            if line is None and not stopping.stopped():  # a stopped answer is still written down
                raise
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)  # a page that wakes up sees that this line is over, and reads the answer anew

    # ------------------------------------------------------------------
    # HEAD Routes (RFC 9110 metadata-only probes for protected media)
    # ------------------------------------------------------------------

    def _by_hand(self, what: str, body: Mapping[str, Any], view: CallerView) -> None:
        if view.principal != "human":  # an agent has its own tools, and a question before them
            self.send_json(403, {"ok": False, "error": "Only the person does this by hand", "code": "HUMAN_PRINCIPAL_REQUIRED"})
            return
        k = self.kernel
        try:
            if what == "make":
                done = by_hand.make(k, body.get("path"), folder=body.get("folder") is True)
            elif what == "rename":
                done = by_hand.rename(k, body.get("path"), body.get("to"))
            elif what == "delete":
                done = by_hand.delete(k, body.get("path"), look=body.get("look") is True, for_good=body.get("for_good") is True)
            elif what == "replace":
                done = by_hand.replace(k, body, waits_at=self.connection)
            else:
                self.send_json(404, {"ok": False, "error": "Not found"})
                return
        except by_hand.No as e:
            self.send_json(409, {"ok": False, "error": str(e), "code": e.code})
        except (re.error, KeyError, TypeError, ValueError) as e:
            self.send_json(400, {"ok": False, "error": f"This cannot be used: {e}", "code": "BAD_REQUEST"})
        else:
            if done is not None:
                self.send_json(200, done)

    def _for_agents(self, with_body: bool = False) -> bool:
        """The one address where a pass of an agent counts. Everywhere else it is no pass at all."""
        if self.headers.get(AGENT_PASS) is None or urllib.parse.urlparse(self.path).path != FOR_AGENTS:
            return False
        if self._require_valid_host():
            try:
                body = self.read_json_body() if with_body else None
            except ValueError:
                self.send_json(400, {"ok": False, "error": "This is not JSON"})
                return True
            self.kernel.deck.wait()
            self.server.pilots.serve(self, body)
        return True

    def do_HEAD(self) -> None:
        if not self._require_valid_host():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path == "/api/mission_control/media":
            self._handle_mission_control_media(qs, head_only=True)
            return
        self.send_response(405)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _handle_desk(self, method: str, path: str, qs: dict[str, list[str]], body: Any = None) -> None:
        """Private coding sessions: a person, on this computer, and never an agent."""
        if isinstance(body, dict) and str(body.get("actor") or "").strip().lower() == "agent":
            qs = {**qs, "actor": ["agent"]}
        if self._require_scoped_auth(qs, scope="desk") is None:
            return
        if not self._is_loopback_client():
            self.send_json(403, {"ok": False, "error": "The Desk is only shown on the computer it runs on", "code": "LOOPBACK_REQUIRED"})
            return
        self.send_json(*self.server.desk.handle(method, path, qs, body))

    def _handle_mission_control_media(self, qs: dict[str, list[str]], *, head_only: bool = False) -> None:
        # Never accept reusable human tokens in media URLs!
        if qs.get("token"):
            self.send_json(
                403,
                build_cockpit_error(
                    "MEDIA_QUERY_TOKEN_FORBIDDEN",
                    "Query tokens are forbidden on /api/mission_control/media; use POST /api/mission_control/media/session.",
                    recovery_hint="Mint a short-lived HttpOnly media session cookie first.",
                ),
            )
            return

        cookie_hdr = str(self.headers.get("Cookie") or "")
        session = self.server.cockpit_media.get_session_from_cookie_header(cookie_hdr)
        fallback_allowlist = None
        if session is None:
            view = self._require_scoped_auth(qs, scope="mission_control.media", allow_query_token=False)
            if view is None:
                return
            req_provider = (qs.get("provider") or [None])[0]
            try:
                fallback_allowlist = self.server.mission_control.get_media_allowlist(provider_id=req_provider)
            except (KeyError, ValueError) as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
                return

        aid = (qs.get("artifact_id") or [""])[0]
        ver = (qs.get("version") or [None])[0]
        info = self.server.cockpit_media.open_verified_media(
            artifact_id=aid,
            version=ver,
            session=session,
            fallback_allowlist=fallback_allowlist,
        )
        if not info.get("ok"):
            self.send_json(int(info.get("status_code") or 400), dict(info.get("error_body") or {"ok": False}))
            return
        stream_verified_media_to_handler(self, info, head_only=head_only)

    # ------------------------------------------------------------------
    # GET Routes (Host-validated on EVERY request)
    # ------------------------------------------------------------------

    def _send_cut_question(self, e: CutUnclear, view: CallerView) -> None:
        """Nothing was loaded. The person gets the question, an agent only learns that there is one."""
        if view.principal != "human":
            self.send_json(409, {"ok": False, "error": "This file is not loaded. The person has to decide.", "code": "CUT_UNCLEAR"})
        elif isinstance(e, CutPartRefused):
            self.send_json(409, {"ok": False, "error": str(e), "code": "CUT_PART_REFUSED", "file": e.path})
        else:
            name = self.kernel._cut_path(e.path) if not e.path.startswith("note:") else e.path
            self.send_json(409, {"ok": False, "error": str(e), "code": "CUT_UNCLEAR", "file": e.path, "question": self.kernel.cut_question(name)})

    def do_GET(self) -> None:
        if self._for_agents():
            return
        if not self._require_valid_host():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return

        if path in ("/health", "/api/health"):
            health_payload = self.kernel.adapter.health()
            caps = health_payload.get("capabilities") if isinstance(health_payload.get("capabilities"), dict) else {}
            studio_live = bool(health_payload.get("live"))
            kv_native_live = bool(studio_live and caps.get("native_kv_bricks"))
            self.send_json(
                200,
                {
                    "ok": True,
                    "service": "kvdeck_studio",
                    "live": kv_native_live if path == "/api/health" else studio_live,
                    "studio_live": studio_live,
                    "kv_native_live": kv_native_live,
                    "adapter": health_payload.get("adapter"),
                    "model_id": health_payload.get("model_id"),
                    "gpu_metrics": health_payload.get("gpu_metrics") or {},
                    "zero_gpu_mode": not kv_native_live,
                },
            )
            return

        if path == "/api/gpu_vram_map":
            vmap = self.kernel.get_vram_map_snapshot(view=self._resolve_caller_view(qs), include_zones=False)
            self.send_json(200, vmap)
            return

        if path == "/api/studio/capabilities" or path == "/api/studio/v1/capabilities":
            view = self._resolve_caller_view(qs)
            self.send_json(
                200,
                self.kernel.get_capabilities(
                    view=view,
                    chimera=self.server.chimera,
                    sidecar_orchestrator=self.server.sidecar_orchestrator,
                ),
            )
            return

        if path == "/api/studio/pipeline/topology":
            from kvlink.studio.pipeline_topology import build_pipeline_topology

            topo = build_pipeline_topology(
                self.kernel,
                self.server.chimera,
                custom_backbones=getattr(self.kernel, "_custom_backbones", None),
                boot_backbone=getattr(self.kernel, "_boot_backbone", None),
                active_backbone_id=getattr(self.kernel, "_active_backbone_id", None),
            )
            self.send_json(200, topo)
            return

        if path == "/api/studio/compare/elo":
            self.send_json(200, self.kernel.arena_elo.snapshot())
            return

        if path == "/api/studio/config/effective" or path == "/api/studio/v1/config/effective":
            if self._require_scoped_auth(qs, scope="config.effective") is None:
                return
            sid = (qs.get("session_id") or [None])[0]
            overrides: dict[str, Any] = {}
            raw_mt = (qs.get("max_tokens") or [None])[0]
            if raw_mt is not None and str(raw_mt).strip() != "":
                try:
                    overrides["max_tokens"] = int(raw_mt)
                except ValueError:
                    self.send_json(400, {"ok": False, "error": "max_tokens must be an integer"})
                    return
            raw_cm = (qs.get("context_mode") or [None])[0]
            if raw_cm:
                overrides["context_mode"] = str(raw_cm).strip()
            raw_pt = (qs.get("prompt_tokens") or ["0"])[0]
            try:
                pt_est = max(0, int(raw_pt or 0))
            except ValueError:
                pt_est = 0
            self.send_json(
                200,
                self.kernel.get_effective_config(
                    session_id=sid,
                    request_overrides=overrides or None,
                    prompt_tokens_est=pt_est,
                ),
            )
            return

        if path == "/api/studio/events/replay" or path == "/api/studio/v1/events/replay":
            view = self._resolve_caller_view(qs, allow_query_token=True)
            raw_after = (qs.get("after_cursor") or [None])[0]
            if raw_after is None:
                raw_after = self.headers.get("Last-Event-ID") or "0"
            try:
                after_cur = max(0, int(str(raw_after).strip() or "0"))
            except ValueError:
                self.send_json(400, {"ok": False, "error": "after_cursor must be a non-negative integer"})
                return
            sid = (qs.get("session_id") or [None])[0]
            try:
                lim = max(1, min(2048, int((qs.get("limit") or ["512"])[0] or "512")))
            except ValueError:
                lim = 512
            rep = self.kernel.event_journal.replay_after(after_cur, session_id=sid, principal=view.principal, limit=lim)
            if view.principal != "human":
                for env in rep["events"]:  # copies: the journal keeps its own
                    env["payload"] = self.kernel.event_for_agents(str(env.get("legacy_type") or ""), dict(env.get("payload") or {}))
            self.send_json(200, rep)
            return

        if path == "/api/studio/state":
            self.kernel.deck.wait(0.5)  # most decks are read by then; for a large one the page is not kept waiting and hears of it later
            try:
                self.kernel.read_changed_files()  # a loaded file may have been changed by another program: no old sizes
            except OSError:
                pass  # the state is still shown; the next question looks again
            view = self._resolve_caller_view(qs)
            self.server.lines.look()  # what the window of `kvdeck chat` has done meanwhile
            running = {"running": self.server.lines.running()} if view.principal == "human" else {}
            self.send_json(200, {**self.kernel.get_state(actor=view.principal, view=view), **running})
            return

        if path == "/api/studio/answers/follow":  # a running answer from its beginning, for a page that did not ask it or was loaded again
            if self._resolve_caller_view(qs).principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            line = self.server.lines.follow((qs.get("id") or [""])[0])
            if line is None:
                self.send_json(404, {"ok": False, "error": "This answer is not running any more.", "code": "NOT_RUNNING"})
                return
            self.connection.settimeout(going_on.PAGE_S)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            with contextlib.suppress(OSError):  # this page has gone as well
                for ev_name, payload in line.follow():
                    self._send_sse(ev_name, payload)
            return

        if path == "/api/studio/events" or path == "/api/studio/v1/events":
            view = self._resolve_caller_view(qs, allow_query_token=True)
            raw_after = (qs.get("after_cursor") or [None])[0]
            if raw_after is None:
                raw_after = self.headers.get("Last-Event-ID")
            after_cursor: Optional[int] = None
            if raw_after is not None and str(raw_after).strip() != "":
                try:
                    after_cursor = max(0, int(str(raw_after).strip()))
                except ValueError:
                    after_cursor = None
            sid = (qs.get("session_id") or [None])[0]
            self._handle_sse_events(view=view, after_cursor=after_cursor, session_id=sid)
            return

        if path == "/api/studio/undo":  # what an editor's Undo would take back in this file
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Only the person sees the steps"})
                return
            try:
                self.send_json(200, {"ok": True, "step": self.kernel.last_step_in((qs.get("path") or [""])[0])})
            except (PermissionError, ValueError) as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            return

        if path in ("/api/studio/undo/kept", "/api/studio/undo/kept/text"):  # what Undo took away: for the person only, never for a model
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            if path.endswith("/kept"):
                self.send_json(200, self.kernel.agent_runs.kept())
                return
            number = (qs.get("id") or [""])[0]
            row = self.kernel.shelf.one(int(number)) if number.isdecimal() else None
            data = self.kernel.shelf.text(row["sha"]) if row else None
            if data is None:
                self.send_json(404, {"ok": False, "error": "This text is not kept any more, or it cannot be read."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", "attachment")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/studio/files":
            prefix = (qs.get("prefix") or [""])[0]
            raw_limit = (qs.get("limit") or [""])[0].strip()
            limit: Optional[int] = None
            if raw_limit:
                try:
                    limit = max(1, min(5000, int(raw_limit)))
                except ValueError:
                    limit = None
            raw_hashes = (qs.get("include_hashes") or [""])[0].strip().lower()
            raw_fast = (qs.get("fast") or [""])[0].strip().lower()
            include_hashes = not (raw_hashes in ("0", "false", "no") or raw_fast in ("1", "true", "yes"))
            view = self._resolve_caller_view(qs)
            rest: Optional[list[str]] = [] if (qs.get("rest") or [""])[0] == "1" else None  # for a tree of all that lies in the folder
            empty: Optional[list[str]] = None if rest is None else []
            self.send_json(200, {
                "root": str(self.kernel.workspace_root),
                "files": self.kernel.list_files(
                    prefix=prefix,
                    actor=view.principal,
                    limit=limit,
                    view=view,
                    include_hashes=include_hashes,
                    include_ignored=False if (qs.get("include_ignored") or [""])[0].strip().lower() in ("0", "false", "no") else None,
                    rest=rest,
                    empty=empty,
                ),
                **({"rest": rest, "empty": empty} if rest is not None else {}),
            })
            return

        if path.startswith("/api/studio/agent/changes"):
            if self._resolve_caller_view(qs).principal != "human":  # it names hidden files and shows their text
                self.send_json(403, {"ok": False, "error": "Only the person sees this list", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            if path.endswith("/file"):
                before, now = self.kernel.agent_runs.before_and_now((qs.get("path") or [""])[0])
                self.send_json(200, {"ok": True, "before": before, "now": now})
            else:
                self.send_json(200, self.kernel.agent_runs.waiting())
            return

        if path == "/api/studio/files/search":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":  # hidden files are looked at too. Agents have grep_code
                self.send_json(403, {"ok": False, "error": "This search is the person's", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            on = {k: (qs.get(k) or [""])[0] == "1" for k in ("case", "word", "regex")}
            query = (qs.get("q") or [""])[0]
            try:
                found = text_search.search(self.kernel, view, query=query, where=(qs.get("in") or [""])[0], put=(qs.get("put") or [""])[0] if (qs.get("replace") or [""])[0] == "1" else None, waits_at=self.connection, **on) if query else {"files": [], "more": False, "looked_at": 0}
            except re.error as e:
                self.send_json(400, {"ok": False, "error": f"This pattern cannot be used: {e}", "code": "BAD_PATTERN"})
                return
            if found is not None:
                self.send_json(200, {"ok": True, **found})
            return

        if path == "/api/studio/files/folder":
            if self._resolve_caller_view(qs).principal != "human":
                self.send_json(403, {"ok": False, "error": "Only the person looks into this folder", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.send_json(200, {"ok": True, "names": self.kernel.names_in((qs.get("path") or [""])[0])})
            except (OSError, AccessDeniedByGuardrail) as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/switches":  # agents may read how they stand; only the person turns them (POST)
            self.send_json(200, {"ok": True, "switches": self.kernel.guardrails.switches.all(), "damage": self.kernel.guardrails.switches.damage})
            return

        if path == "/api/studio/file":
            rel = (qs.get("path") or [""])[0]
            view = self._resolve_caller_view(qs)
            try:
                self.send_json(200, self.kernel.read_file(rel, actor=view.principal, view=view, own=(qs.get("own") or [""])[0] == "1"))
            except CutUnclear as e:
                self._send_cut_question(e, view)
            except FileNotFoundError:
                # Uniform 404 for both missing AND denied/out-of-horizon agent reads (zero existence oracle)
                self.send_json(404, {"error": "File not found"})
            except AccessDeniedByGuardrail as e:
                if view.principal == "agent":
                    self.send_json(404, {"error": "File not found"})
                else:
                    self.send_json(403, {"error": str(e), "code": "GUARDRAIL_DENIED"})
            return

        if path == "/api/studio/lenses":
            view = self._resolve_caller_view(qs)
            self.send_json(200, {
                "active_lens_id": self.kernel.active_lens_id,
                "lenses": self.kernel.list_lenses_for_view(view=view),
            })
            return

        if path == "/api/studio/kv/cuts":
            if self._resolve_caller_view(qs).principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, self.kernel.list_cuts())
            return

        if path == "/api/studio/snapshots":
            mid = (qs.get("message_id") or [None])[0]
            raw_swipe = (qs.get("swipe_index") or qs.get("swipe_id") or [None])[0]
            tid = (qs.get("thread_id") or [None])[0]
            scope = str((qs.get("scope") or qs.get("kind") or [""])[0]).strip().lower()
            if (
                mid is not None
                or raw_swipe is not None
                or scope in ("state", "swipe", "swipes")
                or (tid is not None and scope != "session")
            ):
                if self._require_scoped_auth(qs, scope="snapshots.swipe") is None:
                    return
                try:
                    if mid and raw_swipe is not None:
                        snap = self.server.state_snapshots.get_snapshot(mid, int(raw_swipe))
                        if snap is None:
                            self.send_json(404, {"ok": False, "error": f"No snapshot for {mid}#{raw_swipe}"})
                        else:
                            self.send_json(200, {"ok": True, "snapshot": snap})
                    else:
                        snaps = self.server.state_snapshots.list_snapshots(message_id=mid)
                        if tid:
                            snaps = [
                                s
                                for s in snaps
                                if s.get("thread_id") == tid
                                or (isinstance(s.get("state"), dict) and s["state"].get("thread_id") == tid)
                                or str(s.get("message_id") or "").startswith(f"{tid}:")
                            ]
                        self.send_json(200, {"ok": True, "snapshots": snaps})
                except (ValueError, TypeError) as e:
                    self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SNAPSHOT_QUERY"})
                return
            view = self._resolve_caller_view(qs)
            self.send_json(200, {
                "ok": True,
                "snapshots": self.kernel.list_snapshots(actor=view.principal, view=view),
            })
            return

        if path == "/api/studio/snapshots/diff":
            ref_a = (qs.get("a") or [""])[0]
            ref_b = (qs.get("b") or ["current"])[0]
            view = self._resolve_caller_view(qs)
            if not ref_a:
                self.send_json(400, {"ok": False, "error": "Query parameter 'a' is required"})
                return
            try:
                res = self.kernel.diff_snapshots(ref_a, ref_b, actor=view.principal, view=view)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/graph":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.get_visible_graph(actor=view.principal, view=view))
            return

        if path == "/api/studio/comments":
            view = self._resolve_caller_view(qs)
            path_filter = (qs.get("path") or [None])[0]
            inc_res = str((qs.get("include_resolved") or ["1"])[0]).strip().lower() not in ("0", "false", "no")
            self.send_json(200, {
                "ok": True,
                "comments": self.kernel.list_comments(path=path_filter, view=view, include_resolved=inc_res),
            })
            return

        if path == "/api/studio/checks":
            if self._resolve_caller_view(qs).principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            rules = self.kernel.graph.project_class.now()
            self.send_json(200, {"ok": True, "checks": [c.name for c in rules.checks], "damage": rules.damage})
            return

        if path == "/api/studio/catalog/coverage":
            view = self._resolve_caller_view(qs)
            self.kernel.refresh_catalog(include_engine_bricks=False)
            cov = self.kernel.catalog.coverage_report()
            if view.principal == "agent" or view.horizon_rank is not None:
                for key in ("mapped_files", "unmapped_files"):
                    if isinstance(cov.get(key), list):
                        cov[key] = [
                            f for f in cov[key]
                            if str(f.get("source_path") or "").startswith("ext://")
                            or self.kernel.is_path_visible_in_view(str(f.get("source_path") or ""), view)
                        ]
                if isinstance(cov.get("mapped_files"), list):
                    cov["mapped_count"] = len(cov["mapped_files"])
                if isinstance(cov.get("unmapped_files"), list):
                    cov["unmapped_count"] = len(cov["unmapped_files"])
            self.send_json(200, cov)
            return

        if path == "/api/studio/guardrails":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, {
                "summary": self.kernel.guardrails.get_summary(),
                "policy": self.kernel.guardrails.get_policy(),
                "found": self.kernel.guardrails.found_names(),
                "recent_audit": self.kernel.guardrails.recent_audit(limit=50),
            })
            return

        if path == "/api/studio/kv/vram_map":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.get_vram_map_snapshot(view=view, include_zones=True))
            return

        if path == "/api/studio/sigkv/active":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.get_sigkv_active(view=view))
            return

        if path == "/api/studio/kv/brick_text":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            wanted = str((qs.get("brick_id") or [""])[0])
            with self.kernel._lock:
                brick = next((b for b in self.kernel.active_bricks if b["id"] == wanted), None)
                text = None if brick is None else {"ok": True, "brick_id": wanted, "rev": int(brick.get("rev") or 1), "text": str(brick.get("content") or "")}
            self.send_json(200 if text else 404, text or {"ok": False, "error": "That brick is not mounted"})
            return

        if path == "/api/studio/kv/pinned_libraries":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.list_pinned_libraries(view=view))
            return

        if path == "/api/studio/kv/primers":
            self.send_json(200, {"ok": True, "primers": self.kernel.list_canonical_primers()})
            return

        if path == "/api/studio/mem/staged":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.list_headroom_staged(view=view))
            return

        if path == "/api/studio/mem/search":
            view = self._resolve_caller_view(qs)
            q = str((qs.get("q") or qs.get("query") or [""])[0])
            scope = str((qs.get("scope") or ["all"])[0])
            try:
                hops = int((qs.get("hops") or ["1"])[0])
                top_k = int((qs.get("top_k") or ["10"])[0])
            except (TypeError, ValueError):
                self.send_json(400, {"ok": False, "error": "hops and top_k must be integers"})
                return
            raw_seeds = qs.get("seed") or []
            try:
                res = self.kernel.mem_search_query(
                    q,
                    scope=scope,
                    hops=hops,
                    top_k=top_k,
                    seed_entities=raw_seeds or None,
                    view=view,
                )
                self.send_json(200, res)
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/perf":
            view = self._resolve_caller_view(qs)
            self.send_json(200, self.kernel.get_perf_snapshot(view=view))
            return

        if path == "/api/studio/config":
            if self._require_scoped_auth(qs, scope="config.private") is None:
                return
            choice = (qs.get("answer_with", [""])[0] or "").strip()
            answerer = None
            if choice:  # the settings of a connected model are shown without asking anything of its service for an answer
                try:
                    answerer = self.server.cloud_manager.answerer(choice, asks=False)
                except (ValueError, PermissionError) as e:
                    self.send_json(400, {"ok": False, "error": str(e)})
                    return
            snap = self.kernel.get_studio_config(answerer)
            state = self.server.cloud_manager.get_public_state()
            snap["sampling"]["choice"] = choice
            snap["sampling"]["connected"] = [
                {"choice": s["choice"], "name": f"{s['model']} ({s['name']})"} for s in state.get("answerers", ()) if s.get("model")
            ]
            self.send_json(200, snap)
            return

        if path == "/api/studio/record":
            if self._require_scoped_auth(qs, scope="config.private") is None:
                return
            self.send_json(200, self.kernel.record.status())
            return

        if path == "/api/studio/router/preview":
            q = (qs.get("q", [""])[0] or "").strip()
            raw_max_k = (qs.get("max_k", [""])[0] or "").strip()
            shelf_prefix = (qs.get("shelf_prefix", [""])[0] or "").strip() or None
            raw_cluster = (qs.get("allow_cluster", ["1"])[0] or "1").strip().lower()
            allow_cluster = raw_cluster not in ("0", "false", "no")
            try:
                max_k = int(raw_max_k) if raw_max_k else None
                res = self.kernel.route_bricks_with_confidence(
                    q,
                    max_k=max_k,
                    shelf_prefix=shelf_prefix,
                    allow_cluster=allow_cluster,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_ROUTER_QUERY"})
            return

        if path == "/api/studio/router/stats":
            self.send_json(200, {"ok": True, **self.kernel.hippocampal_index.stats()})
            return

        if path == "/api/studio/telemetry/summary":
            raw_inc = (qs.get("include_recent", ["0"])[0] or "0").strip().lower()
            raw_lim = (qs.get("limit", ["20"])[0] or "20").strip()
            try:
                limit = max(1, min(500, int(raw_lim)))
            except ValueError:
                limit = 20
            include_recent = raw_inc in ("1", "true", "yes")
            self.send_json(200, self.kernel.get_agent_telemetry_summary(include_recent=include_recent, limit=limit))
            return

        if path == "/api/studio/core/list_presets":
            self.send_json(200, self.kernel.list_memory_core_presets())
            return

        if path == "/api/studio/core/layers" or path == "/api/studio/v1/core/layers":
            if self._require_scoped_auth(qs, scope="core.layers") is None:
                return
            raw_layer = (qs.get("layer", [""])[0] or "").strip()
            raw_sub = (qs.get("subpath", [""])[0] or "").strip()
            raw_fmt = (qs.get("format", [""])[0] or "").strip().lower()
            try:
                if raw_sub:
                    _reject_subpath_traversal({"subpath": raw_sub})
                selected_layer = _validate_core_layer_name(raw_layer) if raw_layer else None
                payload = self._build_kvcore_layers_payload()
                if raw_fmt == "canonical" or path == "/api/studio/v1/core/layers":
                    payload["format"] = "canonical"
                    payload["layers"] = payload["canonical_layers"]
                if selected_layer is not None:
                    payload["layer"] = selected_layer
                    payload["data"] = (
                        payload["layers"][selected_layer]
                        if selected_layer in payload["layers"]
                        else payload["canonical_layers"][selected_layer]
                    )
                self.send_json(200, payload)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_LAYER"})
            return

        if path == "/api/studio/core/diff":
            if self._require_scoped_auth(qs, scope="core.diff") is None:
                return
            dir_a = (qs.get("bundle_dir_a", [""])[0] or "").strip()
            dir_b = (qs.get("bundle_dir_b", [""])[0] or "").strip()
            if not dir_a or not dir_b:
                self.send_json(
                    400,
                    {"ok": False, "error": "'bundle_dir_a' and 'bundle_dir_b' are required", "code": "MISSING_CORE_DIRS"},
                )
                return
            try:
                _validate_core_fs_path(dir_a, field_name="bundle_dir_a")
                _validate_core_fs_path(dir_b, field_name="bundle_dir_b")
                self.send_json(200, self.kernel.diff_memory_cores(dir_a, dir_b))
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "CORE_NOT_FOUND"})
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_DIFF"})
            return

        if path == "/api/studio/lifecycle/check_reset":
            raw_cur = (qs.get("current_tokens", ["0"])[0] or "0").strip()
            raw_win = (qs.get("window_tokens", ["0"])[0] or "0").strip()
            raw_thresh = (qs.get("fill_threshold", [""])[0] or "").strip()
            try:
                res = self.kernel.check_context_lifecycle_reset(
                    int(raw_cur),
                    int(raw_win),
                    l3_ledger=str(qs.get("l3_ledger", [""])[0] or ""),
                    fill_threshold=float(raw_thresh) if raw_thresh else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_LIFECYCLE_CHECK"})
            return

        if path == "/api/studio/kv/health_lint":
            raw_limit = (qs.get("limit", ["50"])[0] or "50").strip()
            try:
                limit = max(1, min(500, int(raw_limit)))
            except ValueError:
                limit = 50
            self.send_json(200, self.kernel.brick_health_lint(limit=limit))
            return

        if path == "/api/studio/reflection/modes":
            self.send_json(200, self.kernel.list_reflection_modes())
            return

        if path == "/api/studio/reflection/checkpoint":
            raw_active = (qs.get("active_tokens", [""])[0] or "").strip()
            raw_ctx = (qs.get("n_ctx", [""])[0] or "").strip()
            thread_id = (qs.get("thread_id", [""])[0] or "").strip() or None
            mode_pack = (qs.get("mode_pack", [""])[0] or "").strip() or None
            try:
                active_tokens = int(raw_active) if raw_active else None
                n_ctx = int(raw_ctx) if raw_ctx else None
                res = self.kernel.evaluate_context_checkpoint(
                    active_tokens=active_tokens,
                    n_ctx=n_ctx,
                    thread_id=thread_id,
                    mode_pack=mode_pack,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHECKPOINT_QUERY"})
            return

        if path == "/api/studio/reflection/drift":
            raw_limit = (qs.get("limit", ["20"])[0] or "20").strip()
            raw_inc = (qs.get("include_samples", ["1"])[0] or "1").strip().lower()
            try:
                limit = max(1, min(200, int(raw_limit)))
            except ValueError:
                limit = 20
            include_samples = raw_inc not in ("0", "false", "no")
            self.send_json(200, self.kernel.get_envelope_drift_summary(include_samples=include_samples, limit=limit))
            return

        if path == "/api/studio/hardware/probe":
            probe_ports = (qs.get("ports", ["1"])[0] or "1").lower() not in ("0", "false", "no")
            try:
                self.send_json(200, self.kernel.probe_hardware(probe_ports=probe_ports))
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path in ("/llms.txt", "/llms-full.txt"):
            txt = self.kernel.docs_kb.get_llms_txt(full=(path == "/llms-full.txt")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(txt)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(txt)
            return

        if path == "/api/studio/kb/search":
            q = (qs.get("q", [""])[0] or "").strip()
            top_k = int((qs.get("top_k", ["6"])[0] or "6"))
            self.send_json(200, self.kernel.docs_kb.search(q, top_k=top_k))
            return

        if path == "/api/studio/kb/doc":
            slug = (qs.get("slug", [""])[0] or "").strip()
            if slug:
                sec = self.kernel.docs_kb.get_section(slug)
                if not sec:
                    self.send_json(404, {"ok": False, "error": f"Section not found: {slug}"})
                else:
                    self.send_json(200, {"ok": True, "section": sec})
            else:
                self.send_json(200, self.kernel.docs_kb.get_full_markdown())
            return

        if path == "/api/studio/kb/webmcp_guide":
            self.send_json(200, self.kernel.docs_kb.get_webmcp_guide())
            return

        if path == "/api/studio/kb/instruction_stack":
            view = self._resolve_caller_view(qs)
            self.send_json(
                200,
                self.kernel.docs_kb.build_7layer_instruction_stack(self.kernel.get_state(view=view)),
            )
            return

        if path == "/api/studio/tutorials/targets":
            self.send_json(200, {"ok": True, "targets": STUDIO_UI_TARGETS})
            return

        if path == "/api/studio/skins":
            self.send_json(200, {"active": self.kernel.active_skin_id, "skins": self.kernel.discover_skins()})
            return

        if path == "/api/studio/arena/state":
            self.send_json(200, self.kernel.arena.get_state())
            return

        if path == "/api/studio/arena/traces":
            self.send_json(200, {"ok": True, "traces": self.kernel.arena.list_traces()})
            return

        if path in ("/ws/studio/chimera/direct_audio", "/ws/chimera"):
            if self._require_scoped_auth(qs, scope="chimera.direct_audio_ws", allow_query_token=True) is None:
                return
            upgrade = str(self.headers.get("Upgrade") or "").strip().lower()
            ws_key = str(self.headers.get("Sec-WebSocket-Key") or "").strip()
            if upgrade != "websocket" or not ws_key:
                self.send_json(
                    426,
                    {
                        "ok": False,
                        "error": "WebSocket Upgrade required for Direct Neural Audio stream",
                        "ws_endpoint": "/ws/studio/chimera/direct_audio",
                    },
                )
                return
            enable_tcp_nodelay(self.connection)
            self.close_connection = True
            self.server.voice_sockets[self.connection] = threading.current_thread()
            try:
                serve_rfc6455_direct_audio_connection(
                    self.connection,
                    ws_key,
                    session_factory=lambda: voice_session(
                        self.server.chimera, self.kernel, (qs.get("cockpit_client") or [None])[0]
                    ),
                    on_session_open=self.server.chimera.register_ws_session,
                    on_session_close=self.server.chimera.unregister_ws_session,
                )
            finally:
                self.server.voice_sockets.pop(self.connection, None)
            return

        if path == "/api/studio/chimera/status":
            if self._require_scoped_auth(qs, scope="chimera.status") is None:
                return
            self.send_json(200, self.server.chimera.get_status())
            return

        if path == "/api/studio/chimera/config":
            if self._require_scoped_auth(qs, scope="chimera.config") is None:
                return
            self.send_json(200, self.server.chimera.get_config())
            return

        if path == "/api/studio/chimera/organs":
            if self._require_scoped_auth(qs, scope="chimera.organs") is None:
                return
            raw_dirs = qs.get("dir") or []
            clean_dirs: list[str] = []
            try:
                for d in raw_dirs:
                    clean_dirs.append(_validate_core_fs_path(d, field_name="dir"))
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_ORGAN_DIR"})
                return
            self.send_json(200, self.server.chimera.list_organs(search_dirs=clean_dirs or None))
            return

        if path == "/api/studio/chimera/telemetry":
            if self._require_scoped_auth(qs, scope="chimera.telemetry") is None:
                return
            self.send_json(200, self.server.chimera.get_live_telemetry(watchdog=self.server.lcars_watchdog))
            return

        if path == "/api/studio/chimera/flare_audio/health":
            if self._require_scoped_auth(qs, scope="chimera.health") is None:
                return
            probe_live = str((qs.get("probe") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
            self.send_json(200, self.server.chimera.get_flare_audio_health(probe_live=probe_live))
            return

        if path == "/api/studio/chimera/lora":
            if self._require_scoped_auth(qs, scope="chimera.lora") is None:
                return
            self.send_json(200, self.server.chimera.get_steerspeech_lora())
            return

        if path == "/api/studio/watchdog/status":
            summary = self.server.lcars_watchdog.summary()
            self.send_json(
                200,
                {
                    "ok": True,
                    "defcon": summary.get("alert_level", "GREEN"),
                    **summary,
                },
            )
            return

        if path == "/api/studio/sidecars/config":
            if self._require_scoped_auth(qs, scope="sidecars.config") is None:
                return
            self.send_json(200, self.server.sidecar_orchestrator.get_config())
            return

        if path == "/api/studio/timeline":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            tid = (qs.get("thread_id") or [None])[0]
            self.send_json(200, {"ok": True, **self.kernel.get_thread_timeline(tid)})
            return

        if path == "/api/studio/turn_frame":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            fid = (qs.get("frame_id") or [""])[0]
            frame = self.kernel.inspect_turn_frame(fid, actor="human")
            if frame is None:
                self.send_json(404, {"ok": False, "error": f"Unknown turn frame: {fid}"})
            else:
                self.send_json(200, {"ok": True, "frame": frame})
            return

        if path == "/api/studio/tools/registry":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, {
                "ok": True,
                "directory": self.kernel.tool_registry.build_compact_directory(),
                "tools": self.kernel.tool_registry.all_tool_entries(),
                "extensions": self.kernel.tool_registry.list_extensions(),
            })
            return

        if path == "/api/studio/skills":
            self.kernel.tool_registry.refresh_skills_and_rules()
            self.send_json(200, {"ok": True, **self.kernel.tool_registry.list_skills_and_rules()})
            return

        if path == "/api/studio/git/summary":
            view = self._require_scoped_auth(qs, scope="studio.git")
            if view is None:
                return
            from kvlink.studio.coding_workspace_api import get_git_summary

            self.send_json(200, get_git_summary(self.kernel.workspace_root))
            return

        if path == "/api/studio/git/before":
            if self._resolve_caller_view(qs).principal != "human":  # the text of a hidden file, too
                self.send_json(403, {"ok": False, "error": "Only the person compares files here", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            from kvlink.studio.coding_workspace_api import get_git_before

            try:
                self.kernel.guardrails.check_file_access((qs.get("path") or [""])[0], op="read", actor="human")
                self.send_json(200, get_git_before(self.kernel.workspace_root, (qs.get("path") or [""])[0]))
            except (ValueError, PermissionError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_GIT_DIFF_PATH"})
            return

        if path == "/api/studio/git/diff":
            view = self._require_scoped_auth(qs, scope="studio.git")
            if view is None:
                return
            from kvlink.studio.coding_workspace_api import get_git_file_diff

            rel = (qs.get("path") or [""])[0]
            try:
                self.send_json(200, get_git_file_diff(self.kernel.workspace_root, rel))
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_GIT_DIFF_PATH"})
            return

        if path == "/api/studio/overview":
            view = self._require_scoped_auth(qs, scope="studio.overview")
            if view is None:
                return
            from kvlink.studio.coding_workspace_api import build_overview_snapshot

            self.send_json(
                200,
                build_overview_snapshot(self.kernel, server=self.server, view=view),
            )
            return

        if path == "/api/studio/projects/customizations":
            view = self._require_scoped_auth(qs, scope="studio.projects")
            if view is None:
                return
            from kvlink.studio.coding_workspace_api import scan_project_customizations

            ctx_win = int(getattr(self.kernel, "context_window", 262144) or 262144)
            self.send_json(
                200,
                scan_project_customizations(
                    self.kernel.workspace_root,
                    tool_registry=getattr(self.kernel, "tool_registry", None),
                    context_window=ctx_win,
                    active_bricks=getattr(self.kernel, "active_bricks", None),
                ),
            )
            return

        if path == "/api/studio/cloud/providers":
            view = self._require_scoped_auth(qs, scope="studio.cloud")
            if view is None:
                return
            self.send_json(200, self.server.cloud_manager.get_public_state())
            return

        if path == "/api/studio/cloud/models":  # the same, after each connected service was asked for its models, if its list is old
            if self._require_scoped_auth(qs, scope="studio.cloud") is not None:
                self.send_json(200, self.server.cloud_manager.ask_for_models())
            return

        if path == "/api/studio/cloud/openrouter/models":
            view = self._require_scoped_auth(qs, scope="studio.cloud")
            if view is None:
                return
            free_only = str((qs.get("free_only") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
            sort = str((qs.get("sort") or ["newest"])[0]).strip().lower()
            query = str((qs.get("q") or [""])[0])
            refresh = str((qs.get("refresh") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
            try:
                res = self.server.cloud_manager.get_openrouter_models(
                    free_only=free_only,
                    sort=sort,
                    query=query,
                    refresh=refresh,
                )
                self.send_json(200, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "CLOUD_MODELS_DISABLED"})
            except RuntimeError as e:
                self.send_json(502, {"ok": False, "error": str(e), "code": "OPENROUTER_CATALOG_ERROR"})
            return

        if path == "/api/studio/auth/openrouter/callback":
            import html as _html

            code_val = str((qs.get("code") or [""])[0]).strip()
            state_val = str((qs.get("state") or [""])[0]).strip()
            try:
                res = self.server.cloud_manager.complete_openrouter_pkce(code=code_val, state=state_val)
                payload_js = json.dumps(
                    {
                        "type": "kvdeck_openrouter_connected",
                        "ok": True,
                        "masked_key": res.get("masked_key", ""),
                        "storage_backend": res.get("storage_backend", ""),
                    }
                )
                page = (
                    "<!doctype html><html><head><meta charset='utf-8'><title>OpenRouter Connected</title></head>"
                    "<body style='font-family:system-ui,sans-serif;background:#0f0f11;color:#ececf1;padding:28px;'>"
                    "<h2>OpenRouter Connected</h2>"
                    f"<p>Stored securely ({_html.escape(str(res.get('storage_backend', '')))}): "
                    f"<code>{_html.escape(str(res.get('masked_key', '')))}</code></p>"
                    "<script>"
                    f"const msg = {payload_js};"
                    "try { if (window.opener && !window.opener.closed) { window.opener.postMessage(msg, window.location.origin); window.close(); } "
                    "else { window.location.replace('/v2/?openrouter_connected=1'); } } "
                    "catch (e) { window.location.replace('/v2/?openrouter_connected=1'); }"
                    "</script></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)
            except (PermissionError, ValueError, RuntimeError) as e:
                from kvlink.studio.cloud_providers import redact_secrets

                err_txt = _html.escape(redact_secrets(str(e)))
                status_code = 403 if isinstance(e, PermissionError) else 400
                page = (
                    "<!doctype html><html><head><meta charset='utf-8'><title>OpenRouter Auth Failed</title></head>"
                    "<body style='font-family:system-ui,sans-serif;background:#0f0f11;color:#ececf1;padding:28px;'>"
                    f"<h2>OpenRouter Connection Failed</h2><p>{err_txt}</p>"
                    "<p><a href='/v2/' style='color:#34d399;'>Return to KVDeck Studio</a></p></body></html>"
                ).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)
            return

        if path == "/api/studio/mcp/servers":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, {"ok": True, "servers": self.kernel.mcp_client.list_servers()})
            return

        if path == "/api/studio/ab/status":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, self.kernel.coding_ab.get_status())
            return

        if path == "/api/studio/ab/diff":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, self.kernel.coding_ab.get_diffs())
            return

        if path == "/api/studio/ab/export":
            view = self._resolve_caller_view(qs)
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            md = self.kernel.coding_ab.export_markdown()
            sid = self.kernel.coding_ab.get_status().get("session", {}).get("session_id", "ab_session")
            if (qs.get("format") or [""])[0] == "md":
                raw = md.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{sid}_lab_notes.md"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_json(200, {"ok": True, "filename": f"{sid}_lab_notes.md", "markdown": md})
            return

        if path.startswith("/api/desk/"):
            self._handle_desk("GET", path, qs)
            return

        if path == "/api/mission_control/snapshot":
            view = self._require_scoped_auth(qs, scope="mission_control.snapshot")
            if view is None:
                return
            req_provider = (qs.get("provider") or [None])[0]
            try:
                snap = self.server.mission_control.snapshot(provider_id=req_provider)
                self.send_json(200, snap)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "UNKNOWN_MISSION_CONTROL_PROVIDER"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_MISSION_CONTROL_REQUEST"})
            return

        if path == "/api/mission_control/l0_brick":
            view = self._require_scoped_auth(qs, scope="mission_control.l0_brick")
            if view is None:
                return
            req_provider = (qs.get("provider") or [None])[0]
            try:
                brick = self.server.mission_control.export_l0_brick_payload(provider_id=req_provider)
                self.send_json(200, brick)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "UNKNOWN_MISSION_CONTROL_PROVIDER"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_MISSION_CONTROL_REQUEST"})
            return

        if path == "/api/mission_control/cockpit/manifest":
            view = self._require_scoped_auth(qs, scope="mission_control.cockpit.manifest")
            if view is None:
                return
            self.send_json(
                200,
                get_cockpit_manifest(
                    capabilities={
                        "media_session_cookie": True,
                        "range_streaming": True,
                        "optimistic_revisions": True,
                        "idempotency_keys": True,
                        "action_specific_risk": True,
                        "bound_approvals": True,
                    }
                ),
            )
            return

        if path == "/api/mission_control/media":
            self._handle_mission_control_media(qs, head_only=False)
            return

        if path == "/api/mission_control/retro":
            view = self._require_scoped_auth(qs, scope="mission_control.retro")
            if view is None:
                return
            req_provider = (qs.get("provider") or [None])[0]
            task_id = (qs.get("task_id") or [None])[0]
            cursor = (qs.get("cursor") or [None])[0]
            raw_last = (qs.get("last") or ["25"])[0]
            try:
                last_n = max(1, min(100, int(raw_last)))
            except ValueError:
                self.send_json(400, build_cockpit_error("INVALID_LAST_PARAM", "Parameter 'last' must be an integer 1..100."))
                return
            try:
                res = self.server.mission_control.get_retro(
                    task_id=task_id,
                    last=last_n,
                    cursor=cursor,
                    provider_id=req_provider,
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_RETRO_REQUEST", str(e)))
            return

        if path.startswith("/api/studio/arena/traces/"):
            rid = urllib.parse.unquote(path[len("/api/studio/arena/traces/") :]).strip("/")
            if not rid:
                self.send_json(400, {"ok": False, "error": "Trace run_id is required"})
                return
            try:
                tr = self.kernel.arena.load_trace(rid)
                self.send_json(200, {"ok": True, "trace": tr})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        self._serve_static(path)

    def _handle_sse_events(
        self,
        view: Optional[CallerView] = None,
        *,
        after_cursor: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> None:
        eff_view = view or CallerView(principal="agent", view_id="agent")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        # Subscribe BEFORE replay so zero live events are dropped across the replay boundary!
        q = self.kernel.subscribe_events(session_id=session_id)
        last_sent_cursor = int(after_cursor) if after_cursor is not None else 0
        if eff_view.principal == "human" and self._is_loopback_client():
            self.server.desk.listen(q)
        try:
            self._send_sse("connected", {
                "skinId": self.kernel.active_skin_id,
                "activeLensId": self.kernel.active_lens_id,
                "principal": eff_view.principal,
                "latest_cursor": self.kernel.event_journal.latest_cursor,
                "after_cursor": after_cursor,
                "session_id": session_id or "global",
            })
            if after_cursor is not None:
                rep = self.kernel.event_journal.replay_after(
                    after_cursor,
                    session_id=session_id,
                    principal=eff_view.principal,
                )
                if rep.get("resync_required"):
                    self._send_sse("state.resync_required", {
                        "schema": "kvdeck.event.v1",
                        "kind": "state.resync_required",
                        "after_cursor": after_cursor,
                        "oldest_cursor": rep["oldest_cursor"],
                        "latest_cursor": rep["latest_cursor"],
                    })
                for env in rep.get("events") or ():
                    cur = int(env["cursor"])
                    if cur <= last_sent_cursor:
                        continue
                    out_data = {
                        **dict(env.get("payload") or {}),
                        "schema": env["schema"],
                        "event_id": env["event_id"],
                        "cursor": cur,
                        "seq": cur,
                        "session_id": env["session_id"],
                        "turn_id": env["turn_id"],
                        "workspace_revision": env["workspace_revision"],
                        "kind": env["kind"],
                        "replayed": True,
                    }
                    name = str(env.get("legacy_type") or env["kind"])
                    if eff_view.principal != "human":
                        out_data = self.kernel.event_for_agents(name, out_data)
                    self._send_sse(name, out_data, event_id=cur)
                    last_sent_cursor = cur

            while True:
                try:
                    ev_name, payload = q.get(timeout=15.0)
                    if eff_view.principal != "human" and ev_name in ("notice", "audit_alert", "approval_required", "approval_resolved", "undo_event", "sigkv_hotswap", "swarm_lane_tick"):
                        continue
                    cur = payload.get("cursor")
                    if cur is not None and int(cur) <= last_sent_cursor:
                        continue
                    if eff_view.principal != "human":
                        payload = self.kernel.event_for_agents(ev_name, payload)
                    self._send_sse(ev_name, payload, event_id=cur)
                    if cur is not None:
                        last_sent_cursor = max(last_sent_cursor, int(cur))
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.desk.leave(q)
            self.kernel.unsubscribe_events(q, session_id=session_id)

    def _is_iframe_skin_rel_path(self, rel: str, target: Path) -> bool:
        """Return True if a `/skins/<skin_id>/...` path is an HTML entry or belongs to an `iframe` trust-mode skin."""
        if not rel.startswith("skins/"):
            return False
        parts = rel.split("/")
        if len(parts) < 3:
            return False
        skin_dir_name = parts[1]
        if target.suffix.lower() in (".html", ".htm"):
            return True
        expected_base = f"/skins/{skin_dir_name}"
        for sk in self.kernel.discover_skins():
            if sk.get("base_url") == expected_base or sk.get("id") == skin_dir_name:
                return sk.get("trust_mode") == "iframe"
        return False

    def _serve_static(self, path: str) -> None:
        # Serve KVDeck Studio v2 multi-door Web UI cleanly from `studio_v2/`
        if path == "/v2" or path == "/v2/" or path.startswith("/v2/"):
            v2_root = _studio_v2_dir()
            raw_rel = "" if path in ("/v2", "/v2/") else path[len("/v2/") :]
            decoded_rel = urllib.parse.unquote(raw_rel).lstrip("/")
            rel_v2 = "index.html" if decoded_rel == "" else decoded_rel
            if (
                "\x00" in raw_rel
                or "\x00" in rel_v2
                or "\\" in raw_rel
                or "\\" in rel_v2
                or ".." in raw_rel.split("/")
                or ".." in rel_v2.split("/")
            ):
                self.send_error(403)
                return
            target = (v2_root / rel_v2).resolve()
            if not target.is_relative_to(v2_root):
                self.send_error(403)
                return
            if not target.exists() or not target.is_file():
                self.send_error(404)
                return
            if rel_v2 == "index.html":
                html = target.read_text(encoding="utf-8")
                token_script = (
                    f'<meta name="kvdeck-build" content="{_page_build_stamp(v2_root, self.kernel.workspace_root)}">'
                    f"<script>"
                    f"window.__STUDIO_HUMAN_TOKEN__ = {json.dumps(self.kernel.guardrails.human_token)};"
                    f"</script>"
                )
                if "<!--__STUDIO_TOKEN__-->" in html:
                    html = html.replace("<!--__STUDIO_TOKEN__-->", token_script, 1)
                else:
                    html = html.replace("</head>", f"  {token_script}\n</head>", 1)
                data = html.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            else:
                data = target.read_bytes()
                ctype = self._guess_mime(target)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if rel_v2 == "index.html":
                self.send_header("Content-Security-Policy", self.server.shell_csp)
            self.end_headers()
            self.wfile.write(data)
            return

        # Serve already-vendored 3D Bus (`tools/spatial_lens/`) lazily on demand (0% idle GPU)
        if path == "/tools/spatial_lens" or path.startswith("/tools/spatial_lens/"):
            lens_root = _spatial_lens_dir().resolve()
            rel_lens = (
                "index.html"
                if path in ("/tools/spatial_lens", "/tools/spatial_lens/")
                else path[len("/tools/spatial_lens/") :].lstrip("/")
            )
            if "\x00" in rel_lens or ".." in rel_lens.split("/"):
                self.send_error(403)
                return
            target = (lens_root / rel_lens).resolve()
            if not target.is_relative_to(lens_root):
                self.send_error(403)
                return
            if not target.exists() or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            ctype = self._guess_mime(target)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)
            return

        # External workspace skins served strictly under sandboxed CSP (never receive human token!)
        if path.startswith("/ext_skins/"):
            ext_root = (self.kernel.workspace_root / ".kvstudio" / "skins").resolve()
            rel_ext = path[len("/ext_skins/") :].lstrip("/")
            target = (ext_root / rel_ext).resolve()
            if not target.is_relative_to(ext_root) or not target.exists() or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            ctype = self._guess_mime(target)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", IFRAME_SKIN_CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)
            return

        ui_dir = self.kernel.studio_ui_dir.resolve()
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (ui_dir / rel).resolve()
        if not target.is_relative_to(ui_dir):
            self.send_error(403)
            return
        if not target.exists() or not target.is_file():
            self.send_error(404)
            return

        is_iframe_asset = self._is_iframe_skin_rel_path(rel, target)
        is_audio_asset = target.suffix.lower() in (".mp3", ".wav", ".ogg")
        if rel == "index.html":
            html = target.read_text(encoding="utf-8")
            audio_def = bool(getattr(self.server, "tutorial_audio_default", True))
            audio_exp = bool(getattr(self.server, "tutorial_audio_explicit", False))
            token_script = (
                f'<meta name="kvdeck-build" content="{_page_build_stamp(_studio_v2_dir(), self.kernel.workspace_root)}">'
                f"<script>"
                f"window.__STUDIO_HUMAN_TOKEN__ = {json.dumps(self.kernel.guardrails.human_token)};"
                f"window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__ = {json.dumps(audio_def)};"
                f"window.__STUDIO_TUTORIAL_AUDIO_EXPLICIT__ = {json.dumps(audio_exp)};"
                f"</script>"
            )
            if "<!--__STUDIO_TOKEN__-->" in html:
                html = html.replace("<!--__STUDIO_TOKEN__-->", token_script, 1)
            else:
                html = html.replace("</head>", f"  {token_script}\n</head>", 1)
            data = html.encode("utf-8")
            ctype = "text/html; charset=utf-8"
        else:
            data = target.read_bytes()
            ctype = self._guess_mime(target)

        total_len = len(data)
        range_hdr = (self.headers.get("Range") or "").strip() if rel != "index.html" else ""
        if range_hdr.startswith("bytes=") and total_len > 0:
            spec = range_hdr[len("bytes=") :].split(",", 1)[0].strip()
            start_s, _, end_s = spec.partition("-")
            try:
                if start_s == "" and end_s != "":
                    suffix = int(end_s)
                    if suffix <= 0:
                        raise ValueError("empty suffix")
                    start = max(0, total_len - suffix)
                    end = total_len - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s != "" else total_len - 1
                if start < 0 or start >= total_len or end < start:
                    raise ValueError("out of bounds")
                end = min(end, total_len - 1)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total_len}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "private, max-age=3600" if is_audio_asset else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if is_iframe_asset:
                self.send_header("Content-Security-Policy", IFRAME_SKIN_CSP)
                self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        if rel != "index.html":
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total_len))
        self.send_header("Cache-Control", "private, max-age=3600" if is_audio_asset else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if rel == "index.html":
            self.send_header("Content-Security-Policy", self.server.shell_csp)
        elif is_iframe_asset:
            self.send_header("Content-Security-Policy", IFRAME_SKIN_CSP)
            self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _guess_mime(target: Path) -> str:
        if target.suffix in (".js", ".mjs"):
            return "application/javascript; charset=utf-8"
        if target.suffix == ".css":
            return "text/css; charset=utf-8"
        if target.suffix == ".html":
            return "text/html; charset=utf-8"
        if target.suffix == ".json":
            return "application/json; charset=utf-8"
        if target.suffix == ".ts":
            return "text/plain; charset=utf-8"
        if target.suffix == ".mp3":
            return "audio/mpeg"
        if target.suffix == ".ogg":
            return "audio/ogg"
        if target.suffix == ".wav":
            return "audio/wav"
        ctype, _ = mimetypes.guess_type(str(target))
        return ctype or "application/octet-stream"

    # ------------------------------------------------------------------
    # PUT Routes
    # ------------------------------------------------------------------

    def do_PUT(self) -> None:
        if not self._require_human_json_request():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self.read_json_body()
        except Exception as e:
            self.send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        self.kernel.deck.wait()
        if path == "/api/studio/file":
            rel = str(body.get("path") or "")
            content = str(body.get("content") or "")
            auto_hot = bool(body.get("auto_mount_hot", True))
            exp_rev = body.get("expected_revision")
            exp_hash = body.get("expected_hash")
            raw_preserve = body.get("preserve_slot")
            preserve_slot = None if raw_preserve is None else bool(raw_preserve)
            try:
                res = self.kernel.write_file(
                    rel,
                    content,
                    actor="human",
                    auto_mount_hot=auto_hot,
                    expected_revision=int(exp_rev) if exp_rev is not None else None,
                    expected_hash=str(exp_hash) if exp_hash is not None else None,
                    preserve_slot=preserve_slot,
                    own=body.get("own") is True,
                    store_later=body.get("store_later") is True,
                )
                self.send_json(200, res)
            except RevisionConflictError as e:
                self.send_json(409, {
                    "ok": False,
                    "error": str(e),
                    "path": e.path,
                    "expected": e.expected,
                    "actual": e.actual,
                    "expected_hash": e.expected_hash,
                    "current_hash": e.current_hash,
                    "conflicts": e.conflicts,
                    "code": "REVISION_CONFLICT",
                })
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"error": str(e), "code": "GUARDRAIL_DENIED"})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/studio/threads/horizon":
            try:
                thr = self.kernel.update_thread_horizon(
                    str(body.get("thread_id") or ""),
                    body.get("horizon_rank"),
                )
                self.send_json(200, {"ok": True, "thread": thr})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "IMMUTABLE_HORIZON"})
            return

        if path == "/api/studio/guardrails/use_file":
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.kernel.guardrails.take_over_files()
            except ValueError as e:
                self.send_json(409, {"ok": False, "error": str(e), "code": "BAD_RULES"})
                return
            self.kernel.emit("state_sync", {"reason": "guardrails_updated"})
            self.send_json(200, {"ok": True})
            return

        if path == "/api/studio/graph/seen":  # the line about files of KVDeck that are in Git
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.kernel.graph.place.seen()
            except OSError as e:
                self.send_json(409, {"ok": False, "error": str(e), "code": "NOT_POSSIBLE"})
                return
            self.send_json(200, {"ok": True})
            return

        if path == "/api/studio/guardrails/show_it" or path == "/api/studio/guardrails/seen":  # of a hidden file that was renamed
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                paths = body.get("paths")
                if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                    raise ValueError("paths has to be a list of names")
                (self.kernel.guardrails.seen_followed if path.endswith("/seen") else self.kernel.guardrails.show_it)(paths)
                if path.endswith("/show_it"):
                    old_answers.person_showed(self.kernel, paths)
            except (OSError, ValueError) as e:
                self.send_json(409, {"ok": False, "error": str(e), "code": "BAD_RULES"})
                return
            self.kernel.emit("state_sync", {"reason": "guardrails_updated"})
            self.send_json(200, {"ok": True})
            return

        if path in ("/api/studio/agent/changes/undo", "/api/studio/agent/changes/undo_late", "/api/studio/agent/changes/again", "/api/studio/agent/changes/seen", "/api/studio/agent/changes/keep"):
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            asked = urllib.parse.parse_qs(parsed.query)
            run, told = (asked.get("run") or [""])[0], (asked.get("told") or [""])[0]
            names, late = body.get("files"), body.get("late")
            if names is not None and not (isinstance(names, list) and all(isinstance(f, str) for f in names)):
                self.send_json(400, {"ok": False, "error": "files has to be a list of names"})
                return
            try:
                runs, what = self.kernel.agent_runs, path.rsplit("/", 1)[1]
                if names is not None and what == "undo":
                    res = runs.undo_files(names, late if isinstance(late, dict) else {})
                elif what in ("keep", "undo_late"):
                    res = runs.keep_files(names or ()) if what == "keep" else runs.undo_late(run, told)
                else:
                    res = getattr(runs, what)(run)
            except (OSError, AccessDeniedByGuardrail) as e:
                res = {"ok": False, "error": str(e), "code": "NOT_POSSIBLE"}
            self.send_json(200 if res["ok"] else 409, res)
            return

        if path == "/api/studio/terminals/close":  # the button of a notice
            if self._require_human_json_request():
                self._handle_terminals("close", body)
            return

        if path in ("/api/studio/undo/kept/back", "/api/studio/undo/kept/delete", "/api/studio/undo/kept/empty"):
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            number, what = body.get("id"), path.rsplit("/", 1)[1]
            if what != "empty" and type(number) is not int:
                self.send_json(400, {"ok": False, "error": "id has to be a number"})
                return
            try:
                if what == "back":
                    res = self.kernel.agent_runs.one_back(number)
                else:
                    ok = self.kernel.shelf.empty() if what == "empty" else self.kernel.shelf.drop(number)
                    res = {"ok": True} if ok else {"ok": False, "error": "It could not be deleted from the disk. Try again."}
            except (OSError, AccessDeniedByGuardrail) as e:
                res = {"ok": False, "error": str(e), "code": "NOT_POSSIBLE"}
            self.kernel.emit("state_sync", {"reason": "kept_by_undo"})
            self.send_json(200 if res["ok"] else 409, res)
            return

        if path == "/api/studio/record/empty":
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            done = self.kernel.record.empty()
            self.send_json(200 if done else 500, {"ok": done, **self.kernel.record.status()})
            return

        if path == "/api/studio/kv/forget/give_up":
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, {"ok": self.kernel.forget_left.give_up(str(body.get("server") or ""))})
            return

        if path in ("/api/studio/second_try/back", "/api/studio/second_try/forget"):
            ok, reason = self.kernel.guardrails.verify_human_request(dict(self.headers.items()))
            if not ok:
                self.send_json(403, {"ok": False, "error": reason, "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = (second_try.bring_back if path.endswith("/back") else second_try.forget)(self.kernel)
            self.kernel.emit("state_sync", {"reason": "second_try"})
            self.send_json(200 if res["ok"] else 409, res)
            return

        if path == "/api/studio/guardrails":
            policy = body.get("policy") if isinstance(body.get("policy"), dict) else body
            try:
                res = self.kernel.update_guardrails_policy(policy, headers=dict(self.headers.items()), actor="human")
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"error": str(e), "code": "GUARDRAIL_DENIED"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": f"Not saved: {e}", "code": "BAD_RULES"})
            return

        if path == "/api/studio/core/layers":
            try:
                res = self._apply_kvcore_layer_edit(body)
                self.send_json(200, res)
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_LAYER_EDIT"})
            return

        if path == "/api/studio/runtime_params":
            try:
                raw_dpo = body.get("dpo_scale")
                raw_prof = body.get("loop_detector_profile")
                raw_mode = body.get("loop_breaker_mode")
                raw_ctx = body.get("context_mode")
                res = self.kernel.set_runtime_params(
                    dpo_scale=float(raw_dpo) if raw_dpo is not None else None,
                    loop_detector_profile=str(raw_prof) if raw_prof is not None else None,
                    loop_breaker_mode=str(raw_mode) if raw_mode is not None else None,
                    context_mode=str(raw_ctx) if raw_ctx is not None else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"error": str(e), "code": "INVALID_RUNTIME_PARAM"})
            return

        if path == "/api/studio/config":
            try:
                patch = body.get("values") if isinstance(body.get("values"), dict) else body
                if self._not_from_here(patch):
                    return
                res = self.kernel.update_studio_config(patch)
                self.send_json(200 if res.get("ok", True) else int(res.get("status") or 409), res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_STUDIO_CONFIG"})
            return

        self.send_json(404, {"error": f"Unknown PUT endpoint: {path}"})

    # ------------------------------------------------------------------
    # POST Routes
    # ------------------------------------------------------------------

    def do_POST(self) -> None:
        if self._for_agents(with_body=True):
            return
        if not self._require_human_json_request():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            body = self.read_json_body()
        except Exception as e:
            self.send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        if path.startswith("/api/studio/terminals/"):  # each key passes here, so before all that takes time
            self._handle_terminals(path.rsplit("/", 1)[1], body)
            return

        self.kernel.deck.wait()
        view = self._resolve_caller_view(qs, body)

        if path.startswith("/api/studio/files/by_hand/"):  # the tree and the search of the code view
            self._by_hand(path.rsplit("/", 1)[1], body, view)
            return

        if path == "/api/studio/files/defined":
            if view.principal != "human":  # hidden files are looked at too
                self.send_json(403, {"ok": False, "error": "This search is the person's", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, definitions.answer(self.kernel, view, body))
            return

        if path == "/api/studio/files/commit":
            edits = body.get("edits")
            if not isinstance(edits, list):
                self.send_json(400, {"ok": False, "error": "'edits' list is required"})
                return
            try:
                res = self.kernel.commit_files(
                    edits,
                    actor=view.principal,
                    view=view,
                    auto_mount_hot=bool(body.get("auto_mount_hot", False)),
                )
                self.send_json(200, res)
            except RevisionConflictError as e:
                self.send_json(409, {
                    "ok": False,
                    "error": "commit_conflict",
                    "conflicts": e.conflicts,
                })
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "GUARDRAIL_DENIED"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/files/split":
            rel = str(body.get("path") or "").strip()
            raw_offset = body.get("split_offset")
            if not rel or raw_offset is None:
                self.send_json(400, {"ok": False, "error": "'path' and 'split_offset' are required"})
                return
            try:
                split_off = int(raw_offset)
            except (TypeError, ValueError):
                self.send_json(400, {"ok": False, "error": "'split_offset' must be an integer"})
                return
            try:
                res = self.kernel.split_file(
                    rel_path=rel,
                    split_offset=split_off,
                    new_path=body.get("new_path"),
                    new_title=body.get("new_title"),
                    expected_hash=str(body["expected_hash"]) if body.get("expected_hash") is not None else None,
                    actor=view.principal,
                    view=view,
                )
                self.send_json(200, res)
            except RevisionConflictError as e:
                self.send_json(409, {
                    "ok": False,
                    "error": str(e),
                    "path": e.path,
                    "expected_hash": e.expected_hash,
                    "current_hash": e.current_hash,
                    "conflicts": e.conflicts,
                    "code": "REVISION_CONFLICT",
                })
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "GUARDRAIL_DENIED"})
            except FileNotFoundError:
                self.send_json(404, {"ok": False, "error": "File not found"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/comments":
            try:
                cmt = self.kernel.add_comment(
                    path=str(body.get("path") or ""),
                    text=str(body.get("text") or ""),
                    start_line=body.get("start_line"),
                    end_line=body.get("end_line"),
                    quote=str(body.get("quote") or ""),
                    category=str(body.get("category") or ("author" if view.principal == "human" else "continuity")),
                    author=body.get("author"),
                    view=view,
                )
                self.send_json(200, {"ok": True, "comment": cmt})
            except FileNotFoundError:
                self.send_json(404, {"ok": False, "error": "File not found"})
            except AccessDeniedByGuardrail as e:
                if view.principal == "agent":
                    self.send_json(404, {"ok": False, "error": "File not found"})
                else:
                    self.send_json(403, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/checks/run" or path == "/api/studio/checks/answer":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                if path.endswith("/run"):
                    self.send_json(200, {"ok": True, **self.kernel.check_project()})
                else:
                    note = self.kernel.answer_finding(str(body.get("mark") or ""), str(body.get("answer") or ""), str(body.get("text") or ""))
                    self.send_json(200, {"ok": True, "comment": note})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e.args[0])})
            except (ValueError, OSError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/comments/resolve":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.resolve_comment(
                    comment_id=str(body.get("comment_id") or body.get("id") or ""),
                    resolved=bool(body.get("resolved", True)),
                    delete=bool(body.get("delete", False)),
                    path=body.get("path"),
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads":
            try:
                thr = self.kernel.create_thread(
                    title=body.get("title"),
                    horizon_rank=body.get("horizon_rank"),
                    strip_summaries=body.get("strip_summaries"),
                    select=bool(body.get("select", True)),
                    project_id=body.get("project_id") if "project_id" in body else body.get("lens_id"),
                    pinned=bool(body.get("pinned", False)),
                )
                self.send_json(200, {"ok": True, "thread": thr})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/horizon":
            try:
                thr = self.kernel.update_thread_horizon(
                    str(body.get("thread_id") or ""),
                    body.get("horizon_rank"),
                )
                self.send_json(200, {"ok": True, "thread": thr})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "IMMUTABLE_HORIZON"})
            return

        if path == "/api/studio/lenses":
            action = str(body.get("action") or "save")
            try:
                if action == "activate":
                    res = self.kernel.activate_lens(str(body.get("lens_id") or body.get("id") or ""), actor="human")
                    self.send_json(200, res)
                else:
                    saved = self.kernel.graph.save_lens(body.get("lens") or body)
                    self.kernel.emit("state_sync", {"reason": "lens_saved", "lens_id": saved["id"]})
                    self.send_json(200, {"ok": True, "lens": saved})
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"error": str(e)})
            except KeyError as e:
                self.send_json(404, {"error": str(e)})
            except Exception as e:
                self.send_json(400, {"error": str(e)})
            return

        if path == "/api/studio/graph":
            action = str(body.get("action") or "upsert_entity")
            try:
                if action == "upsert_entity":
                    ent = self.kernel.graph.upsert_entity(body.get("entity") or body)
                    self.kernel.emit("state_sync", {"reason": "graph_entity", "entity_id": ent["id"]})
                    self.send_json(200, {"ok": True, "entity": ent})
                elif action == "add_edge":
                    edge = self.kernel.graph.add_edge(
                        str(body["from"]),
                        str(body["to"]),
                        str(body.get("rel") or "links"),
                        order=body.get("order"),
                    )
                    self.kernel.emit("state_sync", {"reason": "graph_edge"})
                    self.send_json(200, {"ok": True, "edge": edge})
                elif action == "remove_edge":
                    n = self.kernel.graph.remove_edge(str(body["from"]), str(body["to"]), body.get("rel"))
                    self.send_json(200, {"ok": True, "removed": n})
                elif action == "reorder_contains":
                    pid = str(body.get("parent_id") or "")
                    cids = body.get("ordered_child_ids")
                    if not pid or not isinstance(cids, list):
                        self.send_json(400, {"error": "parent_id and ordered_child_ids list are required"})
                        return
                    res = self.kernel.reorder_graph_contains(
                        pid, cids, rel=str(body.get("rel") or "contains"), actor=view.principal, view=view
                    )
                    self.send_json(200, res)
                else:
                    self.send_json(400, {"error": f"Unknown graph action: {action}"})
            except FileNotFoundError:
                self.send_json(404, {"ok": False, "error": "File not found"})
            except Exception as e:
                self.send_json(400, {"error": str(e)})
            return

        if path == "/api/studio/graph/reorder":
            try:
                parent_id = str(body.get("parent_id") or "")
                ordered_child_ids = body.get("ordered_child_ids")
                rel = str(body.get("rel") or "contains")
                if not parent_id or not isinstance(ordered_child_ids, list):
                    self.send_json(400, {"error": "parent_id (str) and ordered_child_ids (list) are required"})
                    return
                res = self.kernel.reorder_graph_contains(
                    parent_id, ordered_child_ids, rel=rel, actor=view.principal, view=view
                )
                self.send_json(200, res)
            except FileNotFoundError:
                self.send_json(404, {"ok": False, "error": "File not found"})
            except ValueError as e:
                self.send_json(400, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/studio/kv/sync":
            try:
                res = self.kernel.sync_kv(override_bricks=body.get("active_bricks"), view=view)
                self.send_json(200, res)
            except Exception as e:
                self.send_json(503, {"error": str(e)})
            return

        if path == "/api/studio/kv/mount":
            try:
                if body.get("path"):
                    res = self.kernel.mount_file(
                        str(body["path"]),
                        tier=str(body.get("tier") or "T1"),
                        actor=view.principal,
                        insert_index=body.get("insert_index"),
                        view=view,
                    )
                else:
                    res = self.kernel.mount_entity(
                        str(body.get("entity_id") or body.get("brick_id") or ""),
                        tier=body.get("tier"),
                        actor=view.principal,
                        view=view,
                    )
                self.send_json(200, res)
            except CutUnclear as e:
                self._send_cut_question(e, view)
            except AccessDeniedByGuardrail as e:
                if view.principal == "agent":
                    self.send_json(404, {"ok": False, "error": "File not found"})
                else:
                    self.send_json(403, {"error": str(e)})
            except (FileNotFoundError, KeyError) as e:
                if view.principal == "agent":
                    self.send_json(404, {"ok": False, "error": "File not found"})
                else:
                    self.send_json(404, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/studio/kv/evict":
            try:
                target = str(
                    body.get("brick_id")
                    or body.get("id")
                    or body.get("path")
                    or body.get("name")
                    or ""
                )
                res = self.kernel.evict_brick(target, actor="human")
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/studio/kv/reorder":
            ids = body.get("brick_ids")
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
            elif not isinstance(ids, list):
                self.send_json(400, {"ok": False, "error": "brick_ids (list) is required"})
            else:
                try:
                    self.send_json(200, self.kernel.reorder_bricks(ids))
                except ValueError as e:
                    self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/kv/swap":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.send_json(200, self.kernel.swap_brick(
                    str(body.get("brick_id") or ""), path=str(body.get("path") or ""), entity_id=str(body.get("entity_id") or "")
                ))
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except (FileNotFoundError, KeyError) as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/kv/forget":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.forget_brick(str(body.get("brick_id") or ""))
            self.send_json(200 if res["ok"] else 502 if "left" in res else 404, res)
            return

        if path.startswith("/api/studio/kv/cuts/"):
            act = path.rsplit("/", 1)[1]
            try:
                if act == "put_back":
                    res = self.kernel.put_cut_back([str(i) for i in body.get("cut_ids") or []], actor=view.principal)
                elif act == "decide":
                    res = self.kernel.decide_cut(
                        str(body.get("path") or ""), str(body.get("seen_hash") or ""), str(body.get("choice") or ""),
                        body.get("start"), body.get("end"), actor=view.principal, cut=str(body.get("cut") or ""),
                    )
                elif act == "start_afresh":
                    res = self.kernel.start_cuts_afresh(body.get("confirm") is True, actor=view.principal)
                else:
                    res = {"ok": False, "error": "Not found", "code": "NO_SUCH_CUT"}
            except CutUnclear as e:
                self._send_cut_question(e, view)
                return
            except (AccessDeniedByGuardrail, FileNotFoundError, KeyError) as e:
                res = {"ok": False, "error": str(e), "code": "NO_SUCH_CUT"}
            except (OSError, RuntimeError, TypeError, ValueError) as e:
                res = {"ok": False, "error": str(e), "code": "NOT_POSSIBLE"}
            code = {"HUMAN_PRINCIPAL_REQUIRED": 403, "NO_SUCH_CUT": 404, "NOTHING_MARKED": 400}.get(str(res.get("code")), 409)
            self.send_json(200 if res["ok"] else code, res)
            return

        if path == "/api/studio/kv/excise":
            try:
                exp_rev, text, seen = body.get("expected_revision"), body.get("text"), body.get("seen_hash")
                start, end = int(body.get("start_char", 0)), int(body.get("end_char", 0))
                if body.get("path"):  # marked in an editor: the places count in the file
                    res = self.kernel.cut_from_editor(
                        str(body["path"]), start, end, str(text or ""), unit=str(body.get("unit") or "characters"), actor=view.principal,
                    )
                    self.send_json(200 if res["ok"] else 409, res)
                    return
                if text is not None:
                    seen = hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()[:16]
                if seen is None and (needs := self.kernel.cut_needs_text(str(body.get("brick_id") or ""), start, end, view.principal, exp_rev)):
                    self.send_json(409, needs)
                    return
                res = self.kernel.excise_brick_range(
                    str(body.get("brick_id") or ""),
                    int(body.get("start_char", 0)),
                    int(body.get("end_char", 0)),
                    actor=view.principal,
                    expected_revision=int(exp_rev) if exp_rev is not None else None,
                    seen_hash=str(seen) if seen is not None else None,
                )
                self.send_json(409 if res.get("code") == "TEXT_CHANGED" else 200, res)
            except (AccessDeniedByGuardrail, FileNotFoundError) as e:
                if view.principal == "agent" or isinstance(e, FileNotFoundError):
                    self.send_json(404, {"ok": False, "error": "File not found"})
                else:
                    self.send_json(403, {"ok": False, "error": str(e), "code": "GUARDRAIL_DENIED"})
            except (TypeError, ValueError) as e:
                self.send_json(400, {"ok": False, "error": f"Not a place in a text: {e}"})
            except RevisionConflictError as e:
                self.send_json(409, {"error": str(e), "expected": e.expected, "actual": e.actual, "code": "REVISION_CONFLICT"})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/studio/kv/pin":
            res = self.kernel.pin_brick(str(body.get("brick_id") or ""), pinned=bool(body.get("pinned", True)))
            self.send_json(200, res)
            return

        if path == "/api/studio/sigkv/hotswap":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            code, res = self.kernel.sigkv_hotswap(body)
            self.send_json(code, res)
            return

        if path == "/api/studio/catalog/query":
            try:
                res = self.kernel.query_catalog(
                    plan=body.get("plan"),
                    kql=body.get("kql"),
                    refresh=bool(body.get("refresh", True)),
                    view=view,
                )
                self.send_json(200, res)
            except QueryPlanError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_QUERY_PLAN"})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mem/search":
            try:
                res = self.kernel.mem_search_query(
                    query=str(body.get("query") or body.get("q") or ""),
                    scope=str(body.get("scope") or "all"),
                    hops=int(body.get("hops") if body.get("hops") is not None else 1),
                    top_k=int(body.get("top_k") if body.get("top_k") is not None else 10),
                    seed_entities=body.get("seed_entities"),
                    view=view,
                )
                self.send_json(200, res)
            except (TypeError, ValueError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mem/stage":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.stage_to_headroom(
                    str(body.get("path") or ""),
                    reason=str(body.get("reason") or ""),
                    score=body.get("score"),
                    symbols=body.get("symbols") or body.get("matched_symbols"),
                    scope=str(body.get("scope") or "workspace"),
                    actor="human",
                )
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "GUARDRAIL_DENIED"})
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except RuntimeError as e:
                self.send_json(507, {"ok": False, "error": str(e), "code": "HOST_RAM_FLOOR"})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mem/promote":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.promote_headroom_staged(
                    str(body.get("path") or ""),
                    tier=str(body.get("tier") or "T1"),
                )
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "GUARDRAIL_DENIED"})
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/kv/apply_ids":
            try:
                res = self.kernel.apply_ids(
                    action=str(body.get("action") or ""),
                    ids=list(body.get("ids") or []),
                    tier=str(body.get("tier") or "T1"),
                    slice_key=body.get("slice_key"),
                    target=body.get("target"),
                    immutable=bool(body.get("immutable", True)),
                    actor="human",
                )
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/kv/mount_subdoc":
            try:
                res = self.kernel.mount_subdoc(
                    rel_path=str(body.get("path") or ""),
                    slice_key=body.get("slice_key"),
                    start_char=body.get("start_char"),
                    end_char=body.get("end_char"),
                    tier=str(body.get("tier") or "T1"),
                    actor="human",
                )
                self.send_json(200, res)
            except CutUnclear as e:
                self._send_cut_question(e, view)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except (FileNotFoundError, KeyError) as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/webmcp/tools":
            skin_id = str(body.get("skin_id") or self.kernel.active_skin_id)
            tools = list(body.get("tools") or [])
            strict = bool(body.get("strict", False))
            try:
                res = self.kernel.register_webmcp_tools(skin_id, tools, strict=strict)
                if tools and not res.get("registered") and res.get("blocked"):
                    first = res["blocked"][0]
                    self.send_json(
                        403,
                        {
                            "ok": False,
                            "error": first["reason"],
                            "code": "WEBMCP_NAMESPACE_DENIED",
                            "registered": res["registered"],
                            "blocked": res["blocked"],
                        },
                    )
                    return
                self.send_json(200, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "WEBMCP_NAMESPACE_DENIED"})
            return

        if path == "/api/studio/webmcp/result":
            req_owner = body.get("owner_id") or self.headers.get("X-Studio-Client-Id") or None
            res = self.kernel.submit_webmcp_result(
                call_id=str(body.get("call_id") or ""),
                result=body.get("result"),
                ok=bool(body.get("ok", True)),
                error=body.get("error"),
                owner_id=str(req_owner) if req_owner else None,
            )
            st_code = 200
            if not res.get("ok"):
                if res.get("code") == "RESULT_OWNER_MISMATCH":
                    st_code = 403
                elif res.get("code") == "RESULT_ALREADY_RESOLVED":
                    st_code = 409
            self.send_json(st_code, res)
            return

        if path.startswith("/api/desk/"):
            self._handle_desk("POST", path, qs, body)
            return

        if path == "/api/mission_control/cockpit/prepare":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human session required."))
                return
            try:
                preview = self.server.cockpit_actions.prepare(str(body.get("name") or ""), body.get("arguments"))
                self.send_json(200, preview)
            except CockpitOperationError as e:
                self.send_json(e.status_code, build_cockpit_error(
                    e.error_code, str(e), candidates=e.candidates, recovery_hint=e.recovery_hint))
            except (KeyError, ValueError, OSError):
                self.send_json(400, build_cockpit_error("INVALID_TARGET", "Refresh the current provider."))
            return

        if path == "/api/studio/approval":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human approval required."))
                return
            raw_approved = body.get("approved")
            if not isinstance(raw_approved, bool):
                self.send_json(
                    400,
                    build_cockpit_error(
                        "INVALID_APPROVAL_BOOLEAN",
                        "Field 'approved' must be a strict JSON boolean (true or false).",
                        recovery_hint="Send approved: true or approved: false as a boolean, not a string or number.",
                    ),
                )
                return
            try:
                res = self.kernel.resolve_approval(
                    approval_id=str(body.get("approval_id") or ""),
                    approved=raw_approved,
                    headers=dict(self.headers.items()),
                    call_id=body.get("call_id"),
                    args_sha256=body.get("args_sha256"),
                    for_run=body.get("for_run") is True,
                    keep=str(body.get("keep") or ""),
                )
                if res.get("ok") and raw_approved:
                    aid = res["approval_id"]
                    if self.kernel.pending_approvals.get(aid, {}).get("cockpit"):
                        res["receipt"] = self.server.cockpit_actions.finish(aid)
                self.send_json(200 if res.get("ok") else 400, res)
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"error": str(e)})
            except CockpitOperationError as e:
                self.send_json(e.status_code, build_cockpit_error(
                    e.error_code, str(e), candidates=e.candidates, recovery_hint=e.recovery_hint))
            except (OSError, KeyError, ValueError, PermissionError, RuntimeError):
                self.send_json(409, build_cockpit_error("CONFIRMATION_FAILED", "Check current state before retrying."))
            return

        if path == "/api/studio/undo":
            res = self.kernel.undo_event(event_id=body.get("event_id"), actor=view.principal)
            self.send_json(200, res)
            return

        if path == "/api/studio/kv/bring_back":
            files = body.get("files")
            if view.principal != "human" or not isinstance(files, list) or not files:
                self.send_json(400, {"ok": False, "error": "'files' is needed, a list of names, from the person"})
                return
            self.send_json(200, self.kernel.bring_back([str(f) for f in files]))
            return

        if path == "/api/studio/kv/mount_files":  # many at once: they are stored together, not one after the other
            files = body.get("files")
            if view.principal != "human" or not isinstance(files, list) or not files:
                self.send_json(400, {"ok": False, "error": "'files' is needed, a list of names, from the person"})
                return
            there, not_there = [], {}
            with self.kernel.defer_kv_sync():
                for name in dict.fromkeys(map(str, files)):
                    try:
                        self.kernel.mount_file(name, tier="T1", actor="human", view=view)
                        there.append(name)
                    except (OSError, KeyError, ValueError, CutUnclear, AccessDeniedByGuardrail) as e:
                        not_there[name] = str(e)
            first = next(iter(not_there), "")
            said = f"Loaded: {len(there)} of {len(there) + len(not_there)}." + (f" {first}: {not_there[first]}" if first else "")
            self.send_json(200, {"ok": bool(there), "loaded": there, "not_loaded": not_there, "text": said, "error": "" if there else said})
            return

        if path == "/api/studio/loop-breaker":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            raw_mode = body.get("mode") if body.get("mode") is not None else body.get("loop_breaker_mode")
            if raw_mode is None or not str(raw_mode).strip():
                self.send_json(400, {
                    "ok": False,
                    "error": "'mode' is required (allowed: off, monitor, nudge)",
                    "code": "INVALID_LOOP_BREAKER_MODE",
                })
                return
            try:
                res = self.kernel.set_loop_breaker_mode(str(raw_mode))
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_LOOP_BREAKER_MODE"})
            return

        if path == "/api/studio/perf/clear":
            self.send_json(200, self.kernel.clear_perf())
            return

        if path == "/api/studio/config":
            try:
                raw_patch = body.get("values") if isinstance(body.get("values"), dict) else body
                patch = {k: v for k, v in raw_patch.items() if k != "actor"} if isinstance(raw_patch, dict) else raw_patch
                if self._not_from_here(patch):
                    return
                res = self.kernel.update_studio_config(patch)
                self.send_json(200 if res.get("ok", True) else int(res.get("status") or 409), res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_STUDIO_CONFIG"})
            return

        if path == "/api/studio/switches":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Only the person turns these settings", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.send_json(200, self.kernel.turn_switch(str(body.get("key") or ""), body.get("on"), str(body.get("where") or "project"), anew=body.get("anew") is True))
            except (ValueError, OSError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SWITCH"})
            return

        if path == "/api/studio/config/preset":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.apply_studio_config_preset(str(body.get("preset") or body.get("preset_id") or ""))
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CONFIG_PRESET"})
            return

        if path == "/api/studio/reflection/micro_challenge":
            try:
                raw_thresh = body.get("retry_threshold")
                res = self.kernel.plan_micro_challenge(
                    retry_count=int(body.get("retry_count", 0) or 0),
                    retry_threshold=int(raw_thresh) if raw_thresh is not None else None,
                    surprising_pass=bool(body.get("surprising_pass", False)),
                    risky_edit=bool(body.get("risky_edit", False)),
                    confidence_flip=bool(body.get("confidence_flip", False)),
                    subject=str(body.get("subject") or ""),
                    evidence=str(body.get("evidence") or ""),
                    failure_summary=str(body.get("failure_summary") or ""),
                    touched_files=body.get("touched_files") if isinstance(body.get("touched_files"), list) else (),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_MICRO_CHALLENGE"})
            return

        if path == "/api/studio/reflection/challenge":
            try:
                decision = str(body.get("decision") or body.get("subject") or "").strip()
                if not decision:
                    self.send_json(400, {"ok": False, "error": "'decision' is required", "code": "MISSING_DECISION"})
                    return
                raw_custom = body.get("custom_modes")
                custom_modes = raw_custom if isinstance(raw_custom, list) else None
                res = self.kernel.build_decision_challenge_batch(
                    decision,
                    evidence=str(body.get("evidence") or ""),
                    context_summary=str(body.get("context_summary") or ""),
                    mode_pack=str(body["mode_pack"]) if body.get("mode_pack") is not None else None,
                    custom_modes=custom_modes,
                    wave_size=int(body.get("wave_size", 8) or 8),
                    metadata=body.get("metadata") if isinstance(body.get("metadata"), dict) else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_DECISION_CHALLENGE"})
            return

        if path == "/api/studio/reflection/session":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                summary_payload = body.get("summary") if isinstance(body.get("summary"), dict) else body
                res = self.kernel.run_session_reflection(
                    summary_payload,
                    persist_lessons=bool(body.get("persist_lessons", False)),
                    apply_index_updates=bool(body.get("apply_index_updates", True)),
                    existing_lessons_md=str(body["existing_lessons_md"]) if body.get("existing_lessons_md") is not None else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SESSION_REFLECTION"})
            return

        if path == "/api/studio/reflection/drift/sample":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.record_envelope_sample(
                    raw_text=str(body["raw_text"]) if body.get("raw_text") is not None else None,
                    run_id=str(body["run_id"]) if body.get("run_id") is not None else None,
                    think_close_count=int(body.get("think_close_count", 1)),
                    patch_parse_attempted=bool(body.get("patch_parse_attempted", False)),
                    patch_parse_failed=bool(body.get("patch_parse_failed", False)),
                    bare_path_fallback=bool(body.get("bare_path_fallback", False)),
                    think_tokens=int(body["think_tokens"]) if body.get("think_tokens") is not None else None,
                    visible_tokens=int(body["visible_tokens"]) if body.get("visible_tokens") is not None else None,
                    ceiling_cutoff=bool(body["ceiling_cutoff"]) if body.get("ceiling_cutoff") is not None else None,
                    expect_patch_envelope=bool(body.get("expect_patch_envelope", False)),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_DRIFT_SAMPLE"})
            return

        if path == "/api/studio/auto_route":
            try:
                text_or_path = body.get("text_or_path")
                if text_or_path is None:
                    text_or_path = body.get("text") if body.get("text") is not None else body.get("path", "")
                raw_est = body.get("est_tokens")
                res = self.kernel.auto_route_document(
                    str(text_or_path or ""),
                    query=str(body["query"]) if body.get("query") is not None else None,
                    est_tokens=int(raw_est) if raw_est is not None else None,
                    query_embedding=body.get("query_embedding"),
                    query_nope_k=body.get("query_nope_k"),
                    requested_compose_mode=(
                        str(body["compose_mode"]) if body.get("compose_mode") is not None else None
                    ),
                    max_k=int(body.get("max_k", 1) or 1),
                    shelf_prefix=str(body["shelf_prefix"]) if body.get("shelf_prefix") is not None else None,
                    allow_cluster=bool(body.get("allow_cluster", False)),
                    actor=view.principal,
                )
                self.send_json(200, res)
            except CutUnclear as e:
                self._send_cut_question(e, view)
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "FILE_NOT_FOUND"})
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_AUTO_ROUTE"})
            return

        if path == "/api/studio/cow/file_edit":
            try:
                raw_skip = body.get("skip_cosmetic")
                res = self.kernel.check_cow_file_edit(
                    file_path=str(body.get("file_path") or body.get("path") or ""),
                    new_source=str(body.get("new_source") if body.get("new_source") is not None else body.get("content", "")),
                    brick_id=str(body["brick_id"]) if body.get("brick_id") is not None else None,
                    old_source=str(body["old_source"]) if body.get("old_source") is not None else None,
                    lang=str(body["lang"]) if body.get("lang") is not None else None,
                    skip_cosmetic=bool(raw_skip) if raw_skip is not None else None,
                    reason=str(body.get("reason") or "workspace_file_edit"),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_COW_EDIT"})
            return

        if path == "/api/studio/lifecycle/check_reset":
            try:
                if body.get("current_tokens") is None or body.get("window_tokens") is None:
                    self.send_json(
                        400,
                        {"ok": False, "error": "'current_tokens' and 'window_tokens' are required", "code": "MISSING_TOKENS"},
                    )
                    return
                res = self.kernel.check_context_lifecycle_reset(
                    int(body["current_tokens"]),
                    int(body["window_tokens"]),
                    l3_ledger=str(body.get("l3_ledger") or ""),
                    episode_label=str(body.get("episode_label") or "active_session"),
                    fill_threshold=float(body["fill_threshold"]) if body.get("fill_threshold") is not None else None,
                    max_tokens=int(body["max_tokens"]) if body.get("max_tokens") is not None else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_LIFECYCLE_CHECK"})
            return

        if path == "/api/studio/lifecycle/subagent_harvest":
            try:
                parent_l3 = str(body.get("parent_l3") if body.get("parent_l3") is not None else body.get("parent_l3_state", ""))
                sub_txt = str(
                    body.get("subagent_transcript")
                    if body.get("subagent_transcript") is not None
                    else body.get("subagent_trace_summary", "")
                )
                res = self.kernel.harvest_subagent_delta(
                    parent_l3,
                    sub_txt,
                    subagent_role=str(body.get("subagent_role") or "worker"),
                    max_tokens=int(body["max_tokens"]) if body.get("max_tokens") is not None else None,
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SUBAGENT_HARVEST"})
            return

        if path == "/api/studio/workspace/soul" or path == "/api/studio/v1/workspace/soul":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            soul_spec: Any = body.get("soul") if isinstance(body.get("soul"), dict) else None
            if soul_spec is None:
                if body.get("soul_preset") or body.get("preset_id") or body.get("soul_id") or body.get("name"):
                    if (
                        (body.get("soul_preset") or body.get("preset_id"))
                        and not any(k in body for k in ("name", "description", "principles", "default_max_tokens"))
                    ):
                        soul_spec = str(body.get("soul_preset") or body.get("preset_id")).strip()
                    else:
                        soul_spec = dict(body)
                else:
                    self.send_json(
                        400,
                        {"ok": False, "error": "Provide 'soul_preset', 'soul_id', 'name', or 'soul' object", "code": "MISSING_SOUL_SPEC"},
                    )
                    return
            try:
                res = self.kernel.swap_workspace_soul(
                    soul_spec,
                    session_id=str(body["session_id"]).strip() if body.get("session_id") else None,
                    save_checkpoint=bool(body.get("save_checkpoint", False)),
                    tag=str(body["tag"]) if body.get("tag") else None,
                )
                self.send_json(200, res)
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SOUL_SWAP"})
            return

        if path == "/api/studio/compare/run" or path == "/api/studio/v1/comparisons":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            msg = as_typed(body.get("message") or body.get("prompt"))
            if not msg:
                self.send_json(400, {"ok": False, "error": "'message' or 'prompt' is required", "code": "MISSING_COMPARE_PROMPT"})
                return
            try:
                res = self.kernel.arena.run_matched_comparison(
                    msg,
                    mount_files=body.get("mount_files"),
                    max_tokens=int(body.get("max_tokens") or 262144),
                    view=view,
                    session_id=str(body["session_id"]).strip() if body.get("session_id") else None,
                    execution_mode=str(body.get("execution_mode") or "sequential"),
                    counterbalance=bool(body.get("counterbalance", False)),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_COMPARE_REQUEST"})
            return

        if path == "/api/studio/compare/vote":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.arena_elo.record_vote(body)
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_ARENA_VOTE"})
            return

        if path == "/api/studio/backend/select" or path == "/api/studio/pipeline/swap_backbone":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                from kvlink.studio.pipeline_topology import build_pipeline_topology

                if body.get("waiting") == "stop":  # the change waits, and the person does not want to
                    self.kernel.local_work.stop()
                    res = {"ok": True}
                elif body.get("waiting") == "keep":
                    self.kernel.give_up_change()
                    res = {"ok": True}
                else:
                    res = self.kernel.select_backend(
                        body,
                        chimera=self.server.chimera,
                        chimera_mode=self.server.chimera_mode,
                        actor=view.principal,
                    )
                topo = build_pipeline_topology(
                    self.kernel,
                    self.server.chimera,
                    custom_backbones=getattr(self.kernel, "_custom_backbones", None),
                    boot_backbone=getattr(self.kernel, "_boot_backbone", None),
                    active_backbone_id=getattr(self.kernel, "_active_backbone_id", None),
                )
                caps = self.kernel.get_capabilities(
                    view=view,
                    chimera=self.server.chimera,
                    sidecar_orchestrator=self.server.sidecar_orchestrator,
                )
                self.send_json(200, {**res, "topology": topo, "capabilities": caps})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_BACKEND_SELECT"})
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "HUMAN_PRINCIPAL_REQUIRED"})
            return

        if path == "/api/studio/pipeline/swap_ear":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            enable_tcp_nodelay(self.request)
            try:
                from kvlink.studio.pipeline_topology import build_pipeline_topology

                res = self.kernel.swap_ear(
                    body,
                    chimera=self.server.chimera,
                    chimera_mode=self.server.chimera_mode,
                    actor=view.principal,
                    default_auto_sync_brain=True,
                    default_reload_sidecar=True,
                )
                topo = build_pipeline_topology(
                    self.kernel,
                    self.server.chimera,
                    custom_backbones=getattr(self.kernel, "_custom_backbones", None),
                    boot_backbone=getattr(self.kernel, "_boot_backbone", None),
                    active_backbone_id=getattr(self.kernel, "_active_backbone_id", None),
                )
                caps = self.kernel.get_capabilities(
                    view=view,
                    chimera=self.server.chimera,
                    sidecar_orchestrator=self.server.sidecar_orchestrator,
                )
                self.send_json(200, {**res, "topology": topo, "capabilities": caps})
            except (ValueError, TypeError, KeyError, FileNotFoundError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_PIPELINE_SWAP_EAR"})
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "HUMAN_PRINCIPAL_REQUIRED"})
            return

        if path == "/api/studio/local_model":  # unload one, load another (`loading.py`). A command never comes with the request: it names a row of the list, or the open question
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            loader, here = self.kernel.loader, self._at_this_computer()
            question: dict[str, Any] = {}
            try:
                if row := str(body.get("ask") or ""):
                    question = loader.question(row, at_this_computer=here, unload=body.get("unload") is True)
                elif token := str(body.get("yes") or ""):
                    question = loader.yes(token, at_this_computer=here, beside=body.get("beside") is True)
                elif phase := str(body.get("cancel") or ""):
                    loader.cancel(phase)
                elif body.get("end_now") is True:
                    loader.end_now()
                elif body.get("seen") is True:
                    loader.seen()
                elif row := str(body.get("forget") or ""):
                    self.kernel.servers.forget(row)
                elif typed := str(body.get("add") or ""):
                    self.send_json(200, {"ok": True, "added": self.kernel.servers.add(typed), "state": loader.state()})
                    return
                self.send_json(200, {"ok": True, "question": question, "state": loader.state()})
            except ValueError as e:
                self.send_json(409, {"ok": False, "error": str(e), "code": "NOT_NOW"})
            return

        if path == "/api/studio/backend/probe":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                from kvlink.studio.pipeline_topology import build_pipeline_topology, probe_backend_endpoint

                timeout_s, topo = float(body.get("timeout_s") or 2.0), None
                if body.get("backend_url") or body.get("url"):
                    raw_u = str(body.get("backend_url") or body.get("url"))
                    single = probe_backend_endpoint(raw_u, timeout_s=timeout_s)
                    self.send_json(200, single)
                    return
                urls = body.get("urls")
                if not isinstance(urls, list) or not urls:
                    self.kernel.look_for_servers(others=not body.get("here"))
                    topo = build_pipeline_topology(
                        self.kernel,
                        self.server.chimera,
                        custom_backbones=getattr(self.kernel, "_custom_backbones", None),
                        boot_backbone=getattr(self.kernel, "_boot_backbone", None),
                        active_backbone_id=getattr(self.kernel, "_active_backbone_id", None),
                    )
                    if body.get("here"):  # the menu was opened: only this computer is looked at
                        self.send_json(200, {"ok": True, "probes": {b["backend_url"]: {"live": True} for b in topo["brain"]["available_backbones"] if b["state"] == "runs"}, "topology": topo})
                        return
                    urls = [
                        b.get("backend_url")
                        for b in topo["brain"]["available_backbones"]
                        if b.get("backend_url")
                    ]
                named = list(dict.fromkeys(str(u or "").strip().rstrip("/") for u in urls if str(u or "").strip()))
                with ThreadPoolExecutor(len(named) or 1) as pool:  # a server that is off does not hold up the others
                    results = dict(zip(named, pool.map(lambda u: probe_backend_endpoint(u, timeout_s=timeout_s), named)))
                self.send_json(200, {"ok": True, "probes": results, **({"topology": topo} if topo else {})})
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_BACKEND_PROBE"})
            return

        if path == "/api/studio/chimera/pipeline/select":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            enable_tcp_nodelay(self.request)
            try:
                from kvlink.studio.pipeline_topology import build_pipeline_topology

                res = self.kernel.swap_ear(
                    body,
                    chimera=self.server.chimera,
                    chimera_mode=self.server.chimera_mode,
                    actor=view.principal,
                    default_auto_sync_brain=False,
                    default_reload_sidecar=False,
                )
                topo = build_pipeline_topology(
                    self.kernel,
                    self.server.chimera,
                    custom_backbones=getattr(self.kernel, "_custom_backbones", None),
                    boot_backbone=getattr(self.kernel, "_boot_backbone", None),
                    active_backbone_id=getattr(self.kernel, "_active_backbone_id", None),
                )
                caps = self.kernel.get_capabilities(
                    view=view,
                    chimera=self.server.chimera,
                    sidecar_orchestrator=self.server.sidecar_orchestrator,
                )
                self.send_json(200, {**res, "topology": topo, "capabilities": caps})
            except (ValueError, TypeError, KeyError, FileNotFoundError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_PIPELINE_SELECT"})
            return

        if path == "/api/studio/core/switch":
            preset_id = str(body.get("preset_id") or body.get("preset") or "").strip()
            if not preset_id:
                self.send_json(400, {"ok": False, "error": "'preset_id' is required", "code": "MISSING_CORE_PRESET"})
                return
            try:
                res = self.kernel.switch_memory_core_preset(
                    preset_id,
                    apply_overrides=bool(body.get("apply_overrides", True)),
                )
                if res.get("bundle_dir"):
                    self.server.last_saved_core_dir = str(res["bundle_dir"])
                self.send_json(200, res)
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_SWITCH"})
            return

        if path == "/api/studio/core/layers":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self._apply_kvcore_layer_edit(body)
                self.send_json(200, res)
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_LAYER_EDIT"})
            return

        if path == "/api/studio/core/save":
            try:
                raw_save_dir = str(body["save_dir"]) if body.get("save_dir") is not None else None
                if raw_save_dir:
                    _validate_core_fs_path(raw_save_dir, field_name="save_dir")
                res = self.kernel.save_memory_core(
                    core_id=str(body["core_id"]) if body.get("core_id") is not None else None,
                    tag=str(body["tag"]) if body.get("tag") is not None else None,
                    soul_preset=str(body["soul_preset"]) if body.get("soul_preset") is not None else None,
                    save_dir=raw_save_dir,
                )
                if res.get("bundle_dir"):
                    self.server.last_saved_core_dir = str(res["bundle_dir"])
                self.send_json(200, res)
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_SAVE"})
            return

        if path == "/api/studio/core/load":
            bundle_dir = str(body.get("bundle_dir") or "").strip()
            if not bundle_dir:
                self.send_json(400, {"ok": False, "error": "'bundle_dir' is required", "code": "MISSING_BUNDLE_DIR"})
                return
            try:
                _validate_core_fs_path(bundle_dir, field_name="bundle_dir")
                res = self.kernel.load_memory_core(
                    bundle_dir,
                    apply_overrides=bool(body.get("apply_overrides", True)),
                )
                if res.get("bundle_dir"):
                    self.server.last_saved_core_dir = str(res["bundle_dir"])
                self.send_json(200, res)
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "CORE_NOT_FOUND"})
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_LOAD"})
            return

        if path == "/api/studio/core/fork":
            new_core_id = str(body.get("new_core_id") or "").strip()
            if not new_core_id:
                self.send_json(400, {"ok": False, "error": "'new_core_id' is required", "code": "MISSING_NEW_CORE_ID"})
                return
            try:
                raw_src = str(body["src_bundle_dir"]) if body.get("src_bundle_dir") is not None else None
                raw_save = str(body["save_dir"]) if body.get("save_dir") is not None else None
                if raw_src:
                    _validate_core_fs_path(raw_src, field_name="src_bundle_dir")
                if raw_save:
                    _validate_core_fs_path(raw_save, field_name="save_dir")
                res = self.kernel.fork_memory_core(
                    src_bundle_dir=raw_src,
                    new_core_id=new_core_id,
                    soul_preset_override=(
                        str(body["soul_preset_override"])
                        if body.get("soul_preset_override") is not None
                        else None
                    ),
                    save_dir=raw_save,
                    tag=str(body["tag"]) if body.get("tag") is not None else None,
                    attach=bool(body.get("attach", False)),
                )
                if res.get("bundle_dir") and bool(body.get("attach", False)):
                    self.server.last_saved_core_dir = str(res["bundle_dir"])
                self.send_json(200, res)
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "CORE_NOT_FOUND"})
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_FORK"})
            return

        if path == "/api/studio/core/diff":
            compare_active = bool(body.get("compare_active", False))
            dir_a = str(body.get("bundle_dir_a") or "").strip()
            dir_b = str(body.get("bundle_dir_b") or "").strip()
            if compare_active or dir_b == "__active__":
                if not dir_a:
                    dir_a = str(self.server.last_saved_core_dir or "").strip()
                if not dir_a:
                    # Fall back to matching starter bundle on disk if available
                    starters = self.kernel._discover_starter_core_bundles()
                    active_preset = str(self.kernel.config_store.get("kvcore_active_preset") or "")
                    for st in starters:
                        if st.get("bundle_available") and st.get("bundle_dir"):
                            if st["preset_id"] == active_preset or not dir_a:
                                dir_a = str(st["bundle_dir"])
                if not dir_a:
                    self.send_json(
                        400,
                        {"ok": False, "error": "No saved .kvcore/ bundle available to diff against; click Save Core first.", "code": "MISSING_CORE_DIRS"},
                    )
                    return
                try:
                    _validate_core_fs_path(dir_a, field_name="bundle_dir_a")
                    saved_core = _load_memory_core_checkpoint(dir_a)
                    active_core = self.kernel.sync_active_memory_core()
                    diff = _diff_memory_core_objects(saved_core, active_core)
                    self.send_json(200, {
                        "ok": True,
                        "compare_active": True,
                        "bundle_dir_a": str(Path(dir_a).resolve(strict=False)),
                        "bundle_dir_b": "__active__",
                        **diff.to_dict(),
                    })
                except FileNotFoundError as e:
                    self.send_json(404, {"ok": False, "error": str(e), "code": "CORE_NOT_FOUND"})
                except (CoreIntegrityError, ValueError, TypeError) as e:
                    self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_DIFF"})
                return

            if not dir_a or not dir_b:
                self.send_json(
                    400,
                    {"ok": False, "error": "'bundle_dir_a' and 'bundle_dir_b' are required", "code": "MISSING_CORE_DIRS"},
                )
                return
            try:
                _validate_core_fs_path(dir_a, field_name="bundle_dir_a")
                _validate_core_fs_path(dir_b, field_name="bundle_dir_b")
                res = self.kernel.diff_memory_cores(dir_a, dir_b)
                self.send_json(200, res)
            except FileNotFoundError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "CORE_NOT_FOUND"})
            except (CoreIntegrityError, ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CORE_DIFF"})
            return

        if path == "/api/studio/chimera/turn":
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.process_turn(body)
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_TURN"})
            return

        if path == "/api/studio/chimera/barge_in":
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.barge_in(body)
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_BARGE_IN"})
            return

        if path == "/api/studio/chimera/voice_take":
            if not voice_takes.recording_on():
                self.send_json(404, {"ok": False, "error": "voice recording is off", "code": "VOICE_RECORDING_OFF"})
                return
            try:
                self.send_json(200, voice_takes.save_played(body))
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_VOICE_TAKE"})
            return

        if path == "/api/studio/chimera/config":
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.update_streaming_config(body)
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_CONFIG"})
            return

        if path == "/api/studio/chimera/organs/select":
            enable_tcp_nodelay(self.request)
            try:
                if body.get("ear_config_path"):
                    _validate_core_fs_path(str(body["ear_config_path"]), field_name="ear_config_path")
                res = self.server.chimera.select_organ(body)
                self.send_json(200, res)
            except (ValueError, TypeError, FileNotFoundError, KeyError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_ORGAN_SELECT"})
            return

        if path == "/api/studio/chimera/voice_pack":
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.mint_voice_persona(body)
                self.send_json(200, res)
            except (ValueError, TypeError, KeyError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_VOICE_PACK"})
            return

        if path == "/api/studio/chimera/lora":
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.update_steerspeech_lora(body)
                self.send_json(200, res)
            except (ValueError, TypeError, KeyError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CHIMERA_LORA"})
            return

        if path == "/api/studio/chimera/test_mouth":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            enable_tcp_nodelay(self.request)
            try:
                res = self.server.chimera.test_mouth(body)
                self.send_json(200 if res.get("ok") else 503, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_TEST_MOUTH"})
            return

        if path == "/api/studio/sidecars/config":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.server.sidecar_orchestrator.update_config(body)
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SIDECAR_CONFIG"})
            return

        if path == "/api/studio/sidecars/run":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                turns = body.get("turns") if isinstance(body.get("turns"), list) else []
                state_snap = body.get("state_snapshot") if isinstance(body.get("state_snapshot"), dict) else None
                soul_sum = body.get("soul_summary") if isinstance(body.get("soul_summary"), dict) else None
                lookback_ov = body.get("lookback_turns")
                timeout_s = body.get("timeout_s")
                if body.get("stage"):
                    res = self.server.sidecar_orchestrator.run_stage(
                        str(body["stage"]),
                        turns,
                        state_snapshot=state_snap,
                        soul_summary=soul_sum,
                        task_ids=body.get("task_ids") if isinstance(body.get("task_ids"), list) else None,
                        lookback_override=int(lookback_ov) if lookback_ov is not None else None,
                        timeout_s=float(timeout_s) if timeout_s is not None else None,
                    )
                else:
                    stages = body.get("stages") if isinstance(body.get("stages"), list) else list(VALID_SIDECAR_STAGES)
                    res = self.server.sidecar_orchestrator.run_all_stages(
                        turns,
                        stages=stages,
                        state_snapshot=state_snap,
                        soul_summary=soul_sum,
                        lookback_override=int(lookback_ov) if lookback_ov is not None else None,
                        timeout_s=float(timeout_s) if timeout_s is not None else None,
                    )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SIDECAR_RUN"})
            return

        if path == "/api/studio/snapshots/commit":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                core = self.kernel.active_memory_core or self.kernel.sync_active_memory_core()
                prefix_sha = str(body.get("prefix_sha256") or core.compute_core_sha256())
                res = self.server.state_snapshots.commit(
                    str(body.get("message_id") or ""),
                    int(body.get("swipe_index") or 0),
                    state=body.get("state") if isinstance(body.get("state"), dict) else None,
                    field_locks=body.get("field_locks") if isinstance(body.get("field_locks"), dict) else None,
                    manual_overrides=body.get("manual_overrides") if isinstance(body.get("manual_overrides"), dict) else None,
                    prefix_sha256=prefix_sha,
                    source=str(body.get("source") or "human_commit"),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SNAPSHOT_COMMIT"})
            return

        if path == "/api/studio/snapshots/rollback":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                raw_swipe = body.get("swipe_index")
                raw_ver = body.get("target_version")
                res = self.server.state_snapshots.rollback(
                    str(body.get("message_id") or ""),
                    int(raw_swipe) if raw_swipe is not None else None,
                    target_version=int(raw_ver) if raw_ver is not None else None,
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "SNAPSHOT_NOT_FOUND"})
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SNAPSHOT_ROLLBACK"})
            return

        if path == "/api/studio/snapshots/lock":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                core = self.kernel.active_memory_core or self.kernel.sync_active_memory_core()
                res = self.server.state_snapshots.lock_fields(
                    str(body.get("message_id") or ""),
                    int(body.get("swipe_index") or 0),
                    field_locks=body.get("field_locks") if isinstance(body.get("field_locks"), dict) else None,
                    field_name=str(body["field_name"]) if body.get("field_name") is not None else None,
                    locked=bool(body.get("locked", True)),
                    manual_overrides=body.get("manual_overrides") if isinstance(body.get("manual_overrides"), dict) else None,
                    clear_overrides=body.get("clear_overrides") if isinstance(body.get("clear_overrides"), list) else None,
                    prefix_sha256=core.compute_core_sha256(),
                )
                self.send_json(200, res)
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SNAPSHOT_LOCK"})
            return

        if path == "/api/studio/wizard/compile_kvcore":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                _reject_subpath_traversal(body)
                answers = body.get("answers") if isinstance(body.get("answers"), dict) else body
                want_save = bool(body.get("save", False))
                save_root: Optional[Path] = None
                if want_save:
                    raw_sdir = body.get("save_dir")
                    if raw_sdir:
                        _validate_core_fs_path(str(raw_sdir), field_name="save_dir")
                        save_root = Path(str(raw_sdir))
                    else:
                        save_root = self.kernel.state_dir / "kvcores"
                compiled = compile_kvcore_starter(
                    answers,
                    save_root=save_root,
                    tag=str(body.get("tag") or "wizard_starter"),
                )
                compiled_core = compiled.pop("memory_core")
                if bool(body.get("apply_to_active", True)):
                    self.kernel.attach_memory_core(compiled_core, apply_overrides=False)
                    vp = compiled["layers"]["01_soul"].get("voice_pack")
                    if vp:
                        try:
                            self.server.chimera.update_streaming_config({"persona_preset": vp})
                        except Exception:
                            pass
                    if compiled.get("bundle_dir"):
                        self.server.last_saved_core_dir = str(compiled["bundle_dir"])
                    self.kernel.emit(
                        "state_sync",
                        {"reason": "wizard_compile_kvcore", "core_sha256": compiled["core_sha256"]},
                    )
                self.send_json(200, compiled)
            except (ValueError, TypeError, CoreIntegrityError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_WIZARD_KVCORE"})
            return

        if path == "/api/studio/adapter/reconfigure":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.reconfigure_adapter(
                    adapter_type=str(body.get("adapter_type") or body.get("adapter") or ""),
                    base_url=str(body.get("base_url") or ""),
                    default_model=body.get("default_model"),
                    max_tokens=body.get("max_tokens"),
                    api_key=body.get("api_key"),
                    actor=view.principal,
                )
                try:
                    self.server.chimera.sync_from_kernel(self.kernel, mode=self.server.chimera_mode)
                except Exception:
                    pass
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_ADAPTER_CONFIG"})
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "HUMAN_PRINCIPAL_REQUIRED"})
            return

        if path == "/api/studio/hardware/install_proposal":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.build_install_proposal(
                    tier_id=body.get("tier_id"),
                    repo_id=body.get("repo_id"),
                    filename=body.get("filename"),
                    expected_sha256=body.get("expected_sha256"),
                )
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_INSTALL_PROPOSAL"})
            return

        if path == "/api/studio/kb/pin_brick":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.send_json(200, self.kernel.pin_companion_kb_brick(actor=view.principal))
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/agent_pass":  # for the tools of the page: an agent that calls them is not the person
            tab = re.sub(r"[^\w-]", "", str(body.get("tab") or ""))[:60]
            self.send_json(200, {"ok": True, "pass": self.server.pilots.page_pass(tab)})
            return

        if path == "/api/studio/agents":  # what the person presses beside an agent: what it may do, and the files it has left
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                self.server.pilots.person_says(body)
                self.send_json(200, {"ok": True, **self.server.pilots.for_the_page()})
            except (KeyError, StopIteration, ValueError):
                self.send_json(409, {"ok": False, "error": "This is not there any more."})
            return

        if path == "/api/studio/mcp":
            want_mode = (
                self.headers.get("X-KVLink-MCP-Mode")
                or (qs.get("mode", ["kb"])[0] if qs.get("mode") else "kb")
                or "kb"
            ).strip().lower()
            allow_ws = want_mode == "workspace" and view.principal == "human"
            idem_key = self.headers.get("Idempotency-Key") or body.get("idempotency_key")
            http_code, rpc_resp = self.kernel.mcp_bridge.handle_jsonrpc(
                body,
                allow_workspace=allow_ws,
                idempotency_key=str(idem_key) if idem_key else None,
            )
            self.send_json(http_code, rpc_resp)
            return

        if path == "/api/studio/skin":
            skin_id = str(body.get("skin_id") or "code_ide")
            self.kernel.active_skin_id = skin_id
            self.kernel.emit("state_sync", {"reason": "skin_switch", "skinId": skin_id})
            self.send_json(200, {"ok": True, "skinId": skin_id})
            return

        if path == "/api/studio/threads/fork":
            try:
                raw_turn_index = body.get("turn_index")
                raw_turn_count = body.get("turn_count")
                child = self.kernel.fork_thread(
                    body.get("thread_id"),
                    title=body.get("title"),
                    turn_index=int(raw_turn_index) if raw_turn_index is not None else None,
                    turn_count=int(raw_turn_count) if raw_turn_count is not None else None,
                    harness_overrides=body.get("harness_overrides") if isinstance(body.get("harness_overrides"), dict) else None,
                )
                self.send_json(200, {"ok": True, "thread": child})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/pin":
            try:
                res = self.kernel.pin_thread(str(body.get("thread_id") or ""), pinned=bool(body.get("pinned", True)))
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/move":
            try:
                pid = body.get("project_id") if "project_id" in body else body.get("lens_id")
                res = self.kernel.move_thread_to_project(str(body.get("thread_id") or ""), pid)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/delete":
            try:
                res = self.kernel.delete_thread(str(body.get("thread_id") or ""))
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/rewind":
            try:
                res = self.kernel.rewind_thread(
                    body.get("thread_id"),
                    int(body.get("turn_index") or 0),
                    restore_context=bool(body.get("restore_context", True)),
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/answer_with":  # which model answers in a conversation; `told`: the person has read what leaves
            choice = str(body.get("choice") or "").strip()
            try:
                if view.principal != "human":
                    raise PermissionError("Only the person chooses which model answers")
                if body.get("told"):
                    self.kernel.time_machine.set_meta("cloud_told", "1")
                    self.send_json(200, {"ok": True})
                    return
                if choice:
                    self.server.cloud_manager.answerer(choice, asks=False)
                self.send_json(200, self.kernel.answer_with(str(body.get("thread_id") or self.kernel.active_thread_id), choice))
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except (KeyError, ValueError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/rename":
            if "horizon_rank" in body:
                self.send_json(400, {"ok": False, "error": "horizon_rank is immutable and cannot be modified", "code": "IMMUTABLE_HORIZON"})
                return
            try:
                res = self.kernel.rename_thread(
                    str(body.get("thread_id") or ""),
                    str(body.get("title") or ""),
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/kv/pinned_libraries":
            try:
                raw_paths = body.get("paths")
                if isinstance(raw_paths, str):
                    paths = [p.strip() for p in raw_paths.split(",") if p.strip()]
                elif isinstance(raw_paths, list):
                    paths = [str(p).strip() for p in raw_paths if str(p).strip()]
                else:
                    paths = []
                res = self.kernel.pin_readonly_library(
                    name=str(body.get("name") or ""),
                    paths=paths,
                    note=str(body.get("note") or ""),
                    kv_type=str(body.get("kv_type") or "q8_0"),
                    primer_id=body.get("primer_id"),
                    kvb3_path=body.get("kvb3_path"),
                    keyed_2r_key=body.get("keyed_2r_key"),
                    keyed_2r_mac=body.get("keyed_2r_mac"),
                    confirm_one_time_write=bool(body.get("confirm_one_time_write", False)),
                )
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path.startswith("/api/studio/kv/pinned_libraries/") and path.endswith("/mount"):
            pid = urllib.parse.unquote(
                path[len("/api/studio/kv/pinned_libraries/") : -len("/mount")]
            ).strip("/")
            if not pid:
                self.send_json(400, {"ok": False, "error": "Pinned library pack ID is required"})
                return
            try:
                res = self.kernel.mount_pinned_library(
                    pid,
                    keyed_2r_key=body.get("keyed_2r_key") if isinstance(body, dict) else None,
                )
                status_code = 200 if res.get("ok") else 409
                self.send_json(status_code, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/snapshots":
            try:
                res = self.kernel.save_snapshot(
                    name=str(body.get("name") or ""),
                    note=str(body.get("note") or ""),
                )
                self.send_json(200, res)
            except Exception as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/snapshots/restore":
            try:
                sid = str(body.get("snapshot_id") or body.get("id") or "")
                res = self.kernel.restore_snapshot(sid, actor="human")
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except AccessDeniedByGuardrail as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/threads/select":
            tid = str(body.get("thread_id") or "")
            try:
                res = self.kernel.select_thread(
                    tid,
                    restore_context=bool(body.get("restore_context", True)),
                )
                self.send_json(200, {"ok": True, "activeThreadId": tid, **res})
            except KeyError:
                self.send_json(404, {"error": f"Unknown thread: {tid}"})
            return

        if path == "/api/studio/threads/page_out":
            turn_id = str(body.get("turn_id") or "").strip()
            if not turn_id:
                self.send_json(400, {"ok": False, "error": "turn_id is required"})
                return
            res = self.kernel.page_out_turn(
                thread_id=str(body.get("thread_id") or self.kernel.active_thread_id),
                turn_id=turn_id,
                save_episode=bool(body.get("save_episode", False)),
            )
            self.send_json(200 if res.get("ok") else 404, res)
            return

        if path == "/api/studio/swarm/plan":
            try:
                res = self.kernel.plan_swarm_views(
                    preset=str(body.get("preset") or "full_plus_trim"),
                    custom_lanes=body.get("custom_lanes"),
                )
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SWARM_PLAN"})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/swarm/fanout":
            try:
                res = self.kernel.run_swarm_fanout(
                    prompt=str(body.get("prompt") or ""),
                    lanes=list(body.get("lanes") or []),
                    max_tokens=int(body.get("max_tokens") or 262144),
                    preset=str(body.get("preset") or "custom"),
                )
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SWARM_FANOUT"})
            except RuntimeError as e:
                self.send_json(503, {"ok": False, "error": str(e), "code": "BACKEND_OFFLINE"})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/swarm/promote":
            try:
                res = self.kernel.promote_swarm_lane(
                    run_id=str(body.get("run_id") or ""),
                    lane_id=str(body.get("lane_id") or ""),
                    fork_thread=bool(body.get("fork_thread", False)),
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e), "code": "SWARM_NOT_FOUND"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SWARM_PROMOTE"})
            except Exception as e:
                self.send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/memory/update":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            ops = body.get("ops") if isinstance(body.get("ops"), list) else []
            res = self.kernel.update_working_memory(ops, actor="human")
            self.send_json(200, res)
            return

        if path == "/api/studio/memory/sleep_consolidate":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                decay_factor = float(body.get("decay_factor", 0.90))
                raw_ids = body.get("brick_ids")
                brick_ids = [str(b) for b in raw_ids] if isinstance(raw_ids, list) else None
                hippo = self.kernel.hippocampal_index

                with hippo._lock:
                    before_vals = [float(rec.salience) for rec in hippo._bricks.values()]
                mean_before = round(sum(before_vals) / len(before_vals), 6) if before_vals else 0.0

                decayed_count = hippo.decay_salience(factor=decay_factor, brick_ids=brick_ids)

                homeostatic_report: Optional[dict[str, Any]] = None
                if bool(body.get("apply_homeostatic_renormalization", False)) and len(before_vals) > 0:
                    homeostatic_report = hippo.apply_homeostatic_sleep_downscaling(
                        decay_rate=decay_factor,
                        protected_ids=list(body.get("protected_ids") or ()),
                    )

                with hippo._lock:
                    after_vals = [float(rec.salience) for rec in hippo._bricks.values()]
                mean_after = round(sum(after_vals) / len(after_vals), 6) if after_vals else 0.0

                core = self.kernel.sync_active_memory_core()
                distillation: dict[str, Any] = {"attempted": False, "applied": False}
                if bool(body.get("distill_to_soul", False)):
                    distillation["attempted"] = True
                    try:
                        if not (body.get("sidecar_url") or self.server.sidecar_orchestrator.default_sidecar_url):
                            raise ValueError(NO_SIDECAR)
                        sidecar_url = normalize_sidecar_url(
                            str(body.get("sidecar_url") or self.server.sidecar_orchestrator.default_sidecar_url)
                        )
                        model = str(body.get("model") or self.server.sidecar_orchestrator.default_model)
                        recent_events = [ev.to_dict() for ev in core.history.events[-12:]]
                        distill_task = SidecarTaskSpec(
                            task_id="episodic_soul_distill",
                            name="SHY Sleep Episodic-to-Soul Distiller",
                            stage="post_turn",
                            sidecar_url=sidecar_url,
                            model=model,
                            instructions=(
                                "Distill recurring episodic lessons into at most 2 concise durable "
                                "soul notes without inventing facts."
                            ),
                            output_schema={
                                "type": "object",
                                "properties": {
                                    "distilled_lessons": {"type": "array", "items": {"type": "string"}},
                                    "summary": {"type": "string"},
                                },
                                "required": ["distilled_lessons", "summary"],
                                "additionalProperties": False,
                            },
                        )
                        temp_orch = SidecarOrchestrator(
                            tasks=[distill_task],
                            default_sidecar_url=sidecar_url,
                            default_model=model,
                            request_timeout_s=float(body.get("timeout_s", 5.0)),
                            transport_fn=self.server.sidecar_orchestrator._transport_fn,
                            models_probe_fn=self.server.sidecar_orchestrator._models_probe_fn,
                        )
                        temp_orch._model_limit_cache = self.server.sidecar_orchestrator._model_limit_cache
                        turns_in = [
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "soul_name": core.soul.name,
                                        "recent_events": recent_events,
                                        "lessons_md": core.history.lessons_md[:2000],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ]
                        run_res = temp_orch.run_stage("post_turn", turns_in, timeout_s=float(body.get("timeout_s", 5.0)))
                        out_d = (run_res.get("results") or {}).get("episodic_soul_distill")
                        if isinstance(out_d, dict) and out_d.get("distilled_lessons"):
                            extra = "\n".join(
                                f"- [SHY Sleep] {str(ln).strip()}"
                                for ln in out_d["distilled_lessons"]
                                if str(ln or "").strip()
                            )
                            if extra:
                                core.history.lessons_md = (core.history.lessons_md.rstrip() + "\n" + extra + "\n").lstrip("\n")
                                distillation["applied"] = True
                                distillation["lessons_added"] = len(out_d["distilled_lessons"])
                                distillation["summary"] = str(out_d.get("summary") or "")
                        else:
                            distillation["note"] = str(run_res.get("errors") or "no_lessons_emitted")
                    except Exception as distill_exc:
                        distillation["note"] = f"idle_sidecar_unavailable: {distill_exc}"

                core.reflexes.step_t += 1
                core_sha = core.compute_core_sha256()
                self.kernel.emit(
                    "state_sync",
                    {"reason": "shy_sleep_consolidate", "decayed_bricks": decayed_count, "core_sha256": core_sha},
                )
                self.send_json(
                    200,
                    {
                        "ok": True,
                        "decayed_bricks": int(decayed_count),
                        "decay_factor": round(decay_factor, 4),
                        "mean_salience_before": mean_before,
                        "mean_salience_after": mean_after,
                        "homeostatic_renormalization": homeostatic_report,
                        "distillation": distillation,
                        "core_sha256": core_sha,
                    },
                )
            except (ValueError, TypeError) as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_SLEEP_CONSOLIDATE"})
            return

        if path == "/api/studio/arena/reset":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.arena.reset(
                scenario=body.get("scenario"),
                autonomous_kv_os=body.get("autonomous_kv_os"),
            )
            self.send_json(200, res)
            return

        if path == "/api/studio/arena/index_snapshot":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            evs = self.kernel.arena.capture_index_snapshot(
                max_files=int(body.get("max_files") or 36),
                paths=body.get("paths"),
            )
            self.send_json(200, {
                "ok": True,
                "run_id": self.kernel.arena.run_id,
                "events": evs,
                "state": self.kernel.arena.get_state(),
            })
            return

        if path == "/api/studio/arena/grade":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.arena.grade(
                cmd=body.get("cmd"),
                cwd=body.get("cwd"),
                timeout_s=float(body.get("timeout_s") or 45.0),
            )
            self.send_json(200, res)
            return

        if path == "/api/studio/arena/turn":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self._handle_streaming_arena_turn(body, view=view)
            return

        if path == "/api/studio/arena/race":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self._handle_streaming_arena_race(body, view=view)
            return

        if path == "/api/studio/context-mode":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            raw_cm = body.get("mode") if body.get("mode") is not None else body.get("context_mode")
            if raw_cm is None or not str(raw_cm).strip():
                self.send_json(400, {"ok": False, "error": "'mode' is required (allowed: kv_os, legacy)", "code": "INVALID_CONTEXT_MODE"})
                return
            try:
                res = self.kernel.set_context_mode(
                    str(raw_cm),
                    thread_id=body.get("thread_id"),
                    session_id=body.get("session_id"),
                )
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e), "code": "INVALID_CONTEXT_MODE"})
            return

        if path == "/api/studio/agent/amend":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.amend_coding_agent(
                thread_id=body.get("thread_id"),
                new_request=str(body.get("new_request") or ""),
                note=str(body.get("note") or ""),
                when=str(body.get("when") or "next_step"),
            )
            self.send_json(200 if res.get("ok") else (400 if res.get("code") in ("EMPTY_AMENDMENT", "UNKNOWN_KIND") else 409), res)
            return

        if path == "/api/studio/agent/followup":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.queue_followup_coding_agent(
                thread_id=body.get("thread_id"),
                message=str(body.get("message") or ""),
            )
            self.send_json(200 if res.get("ok") else 409, res)
            return

        if path == "/api/studio/chat/stop":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            answer = str(body.get("answer_id") or "")
            for tid in [t for t, runner in list(self.kernel._active_coding_runners.items()) if runner._answer.id == answer]:
                self.kernel.abort_coding_agent(tid)
            self.send_json(200, self.kernel.answers.stop(answer))
            return

        if path == "/api/studio/agent/ask_again":  # the end of "Yes for this run"
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self.send_json(200, self.kernel.agent_runs.ask_again(str(body.get("run_id") or ""), body.get("reading") is True))
            return

        if path == "/api/studio/agent/abort":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.abort_coding_agent(thread_id=body.get("thread_id"))
            self.send_json(200 if res.get("ok") else 409, res)
            return

        if path == "/api/studio/scout/run":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            raw_sp = body.get("scout_paths")
            if isinstance(raw_sp, str):
                scout_paths = [x.strip() for x in raw_sp.split(",") if x.strip()]
            elif isinstance(raw_sp, list):
                scout_paths = [str(x).strip() for x in raw_sp if str(x).strip()]
            else:
                scout_paths = []
            try:
                res = self.kernel.run_blindspot_scout(
                    task=str(body.get("task") or ""),
                    scout_paths=scout_paths,
                    query=str(body.get("query") or ""),
                    thread_id=body.get("thread_id"),
                    actor="human",
                )
            except RuntimeError as e:
                self.send_json(409, {"ok": False, "error": str(e)})
                return
            self.send_json(200, res)
            return

        if path == "/api/studio/timeline/simulate_load":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            tid = str(body.get("thread_id") or self.kernel.active_thread_id)
            tl = self.kernel.time_machine.build_swarm_load_preview(
                tid,
                n_agents=int(body.get("n_agents") or 10),
                n_transient=int(body.get("n_transient") or 40),
            )
            self.send_json(200, {"ok": True, "synthetic_preview": True, **tl})
            return

        if path == "/api/studio/timeline/import_kvfr":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            from .time_machine import ingest_kvfr_v1_jsonl
            raw_jsonl = str(body.get("jsonl") or "").strip()
            rel_path = str(body.get("path") or "").strip()
            if not raw_jsonl and rel_path:
                try:
                    raw_jsonl, _, _, _ = self.kernel.guardrails.safe_read_text(rel_path, actor="human")
                except Exception as exc:
                    self.send_json(400, {"ok": False, "error": f"Failed to read KVFR-v1 file: {exc}"})
                    return
            if not raw_jsonl:
                self.send_json(400, {"ok": False, "error": "Provide 'jsonl' text or workspace-relative 'path'"})
                return
            try:
                tl = ingest_kvfr_v1_jsonl(raw_jsonl, thread_id=rel_path or "kvfr_v1_import")
            except Exception as exc:
                self.send_json(400, {"ok": False, "error": f"Invalid KVFR-v1 JSONL: {exc}"})
                return
            self.send_json(200, {"ok": True, **tl})
            return

        if path == "/api/studio/subagent/run":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.run_transient_subagent(
                    role=str(body.get("role") or "Codebase Scout"),
                    task=str(body.get("task") or ""),
                    paths=list(body.get("paths") or []),
                    read_only=bool(body.get("read_only", True)),
                    thread_id=body.get("thread_id"),
                    actor="human",
                )
            except RuntimeError as e:
                self.send_json(409, {"ok": False, "error": str(e)})
                return
            self.send_json(200 if res.get("ok") else 400, res)
            return

        if path == "/api/studio/tools/search":
            res = self.kernel.tool_registry.search_tools(str(body.get("query") or ""), limit=int(body.get("limit") or 12))
            self.send_json(200, res)
            return

        if path == "/api/studio/tools/describe":
            raw_names = body.get("names")
            if isinstance(raw_names, str):
                raw_names = [x.strip() for x in raw_names.split(",") if x.strip()]
            res = self.kernel.tool_registry.describe_tools(list(raw_names or []), mount_t3=bool(body.get("mount_t3", True)))
            self.send_json(200 if res.get("ok") else 400, res)
            return

        if path == "/api/studio/skills/load":
            res = self.kernel.tool_registry.load_skill_brick(str(body.get("name") or ""), tier=str(body.get("tier") or "T3"))
            self.send_json(200 if res.get("ok") else 404, res)
            return

        if path == "/api/studio/extensions/reload":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.tool_registry.reload_extensions()
            self.kernel.emit("state_sync", {"reason": "extensions_reloaded"})
            self.send_json(200, res)
            return

        if path == "/api/studio/mcp/servers":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                raw_cmd = body.get("command")
                if isinstance(raw_cmd, str):
                    import shlex
                    cmd_list = shlex.split(raw_cmd)
                elif isinstance(raw_cmd, list):
                    cmd_list = [str(x) for x in raw_cmd]
                else:
                    cmd_list = []
                srv = self.kernel.mcp_client.add_server(
                    name=str(body.get("name") or ""),
                    transport=str(body.get("transport") or "stdio"),
                    command=cmd_list,
                    url=str(body.get("url") or ""),
                    headers=body.get("headers") if isinstance(body.get("headers"), dict) else None,
                    env=body.get("env") if isinstance(body.get("env"), dict) else None,
                    default_policy=str(body.get("default_policy") or ""),
                    server_id=body.get("server_id"),
                    project_id=body.get("project_id"),
                )
                if body.get("auto_connect", True):
                    srv = self.kernel.mcp_client.connect_server(srv["id"], wait_s=A_CLICK_WAITS_S)
                self.kernel.emit("state_sync", {"reason": "mcp_server_added", "server_id": srv["id"]})
                self.send_json(200, {"ok": True, "server": srv})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mcp/servers/connect":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                srv = self.kernel.mcp_client.connect_server(str(body.get("server_id") or ""), wait_s=A_CLICK_WAITS_S)
                self.kernel.emit("state_sync", {"reason": "mcp_server_connected", "server_id": srv["id"]})
                self.send_json(200, {"ok": True, "server": srv})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mcp/servers/disconnect":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            res = self.kernel.mcp_client.disconnect_server(str(body.get("server_id") or ""), by_person=True)
            self.kernel.emit("state_sync", {"reason": "mcp_server_disconnected", "server_id": res["server_id"]})
            self.send_json(200, res)
            return

        if path == "/api/studio/mcp/servers/remove":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.mcp_client.remove_server(str(body.get("server_id") or ""))
                self.kernel.emit("state_sync", {"reason": "mcp_server_removed", "server_id": res["removed"]})
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mcp/servers/policy":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                srv = self.kernel.mcp_client.set_tool_policy(
                    str(body.get("server_id") or ""),
                    str(body.get("tool_name") or ""),
                    str(body.get("policy") or ""),
                )
                self.kernel.emit("state_sync", {"reason": "mcp_policy_updated", "server_id": srv["id"]})
                self.send_json(200, {"ok": True, "server": srv})
            except (KeyError, ValueError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/mcp/servers/at_start":
            if view.principal != "human" or not isinstance(body.get("on"), bool):
                self.send_json(400, {"ok": False, "error": "'on' is needed, true or false, from the person"})
                return
            try:
                srv = self.kernel.mcp_client.set_at_start(str(body.get("server_id") or ""), body["on"])
                self.kernel.emit("state_sync", {"reason": "mcp_at_start", "server_id": srv["id"]})
                self.send_json(200, {"ok": True, "server": srv})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/agent/run":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            with self.kernel.answers.begin(str(body.get("thread_id") or self.kernel.active_thread_id or "")) as answer, self._going_on(answer, body, "coding_agent"):
                self._handle_streaming_coding_agent(body)
            return

        if path == "/api/studio/ab/configure":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.coding_ab.configure(body)
                self.send_json(200, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except (ValueError, FileNotFoundError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/ab/clone-dir-b":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.coding_ab.clone_dir_a_to_b(label=str(body.get("label") or "pi_sandbox"))
                self.send_json(200, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except (ValueError, FileNotFoundError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/ab/steer":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.coding_ab.steer_lane(
                    lane=str(body.get("lane") or ""),
                    message=str(body.get("message") or ""),
                )
                self.send_json(200 if res.get("ok") else 409, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/ab/note":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = self.kernel.coding_ab.save_turn_note(
                    turn_idx=int(body.get("turn_idx") or 0),
                    winner=str(body.get("winner") or ""),
                    tags=body.get("tags") if isinstance(body.get("tags"), list) else [],
                    why_better=str(body.get("why_better") or ""),
                    harness_idea=str(body.get("harness_idea") or ""),
                )
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/ab/run":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            self._handle_streaming_ab_run(body)
            return

        if path == "/api/studio/tutorials/stage":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = stage_tutorial_scene(self.kernel, str(body.get("scene") or ""), actor=view.principal)
                self.send_json(200, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/tutorials/helper":
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            try:
                res = run_tutorial_helper(
                    self.kernel,
                    str(body.get("question") or ""),
                    tutorial_context=body.get("tutorial_context") if isinstance(body.get("tutorial_context"), dict) else None,
                    use_llm=bool(body.get("use_llm", True)),
                    actor=view.principal,
                )
                self.send_json(200 if res.get("ok") else 400, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/cloud/providers":
            try:
                res = self.server.cloud_manager.update_config(body)
                self.send_json(200, res)
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/studio/auth/openrouter/start":
            bound_port = int(self.server.server_address[1])
            origin = _resolve_loopback_oauth_origin(self.headers.get("Host"), bound_port)
            try:
                res = self.server.cloud_manager.start_openrouter_pkce(origin)
                self.send_json(200, res)
            except PermissionError as e:
                self.send_json(403, {"ok": False, "error": str(e), "code": "CLOUD_MODELS_DISABLED"})
            except ValueError as e:
                self.send_json(400, {"ok": False, "error": str(e)})
            return

        if path.startswith("/api/mission_control/") and "dry_run" in body and body["dry_run"] is not False:
            self.send_json(400, build_cockpit_error("USE_PREVIEW", "Use cockpit/prepare for a preview."))
            return

        if path == "/api/mission_control/media/session":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human principal required for media session."))
                return
            raw_provider = body.get("provider_id") or body.get("provider") or None
            raw_ttl = body.get("ttl_s")
            try:
                pid, _ = self.server.mission_control.get_provider(
                    str(raw_provider) if raw_provider is not None and str(raw_provider).strip() else None
                )
                allowlist = self.server.mission_control.get_media_allowlist(provider_id=pid)
                sess = self.server.cockpit_media.create_session(
                    provider_id=pid,
                    allowlisted_artifacts=allowlist,
                    ttl_s=int(raw_ttl) if isinstance(raw_ttl, int) and not isinstance(raw_ttl, bool) else None,
                )
                payload = {k: v for k, v in sess.items() if k != "set_cookie"}
                raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Set-Cookie", sess["set_cookie"])
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw_bytes)))
                self.end_headers()
                self.wfile.write(raw_bytes)
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_MEDIA_SESSION_REQUEST", str(e)))
            return

        if path == "/api/mission_control/media/rate":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human principal required for media rating."))
                return
            try:
                res = self.server.mission_control.rate_media(
                    artifact_id=str(body.get("artifact_id") or ""),
                    evidence_sha256=str(body.get("evidence_sha256") or ""),
                    verdict=str(body.get("verdict") or ""),
                    tags=body.get("tags") if isinstance(body.get("tags"), list) else None,
                    note=str(body.get("note") or ""),
                    comparison_id=body.get("comparison_id"),
                    companion_sha256=body.get("companion_sha256"),
                    idempotency_key=body.get("idempotency_key"),
                    provider_id=body.get("provider_id") or body.get("provider"),
                    actor=view.principal,
                )
                self.kernel.guardrails.record_audit(
                    event="mission_control_media_rate",
                    actor=view.principal,
                    target=str(res.get("artifact_id") or ""),
                    decision=str(res.get("verdict") or ""),
                    reason=str(res.get("note") or ""),
                    meta={"evidence_sha256": res.get("evidence_sha256"), "authorizes_gate": False},
                )
                self.send_json(200, res)
            except CockpitOperationError as e:
                self.send_json(
                    e.status_code,
                    build_cockpit_error(e.error_code, str(e), recovery_hint=e.recovery_hint, candidates=e.candidates, revision=e.revision),
                )
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_MEDIA_RATE", str(e)))
            return

        if path == "/api/mission_control/queue/action":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human principal required for queue actions."))
                return
            try:
                res = self.server.mission_control.queue_action(
                    body,
                    provider_id=body.get("provider_id") or body.get("provider"),
                    actor=view.principal,
                )
                self.kernel.guardrails.record_audit(
                    event="mission_control_queue_action",
                    actor=view.principal,
                    target=str(body.get("item_id") or body.get("lane") or body.get("title") or ""),
                    decision=str(res.get("action") or ""),
                    reason=str(body.get("notes") or ""),
                    meta={"event_id": res.get("event_id"), "applied_local": res.get("applied_local")},
                )
                self.send_json(200, res)
            except CockpitOperationError as e:
                self.send_json(
                    e.status_code,
                    build_cockpit_error(e.error_code, str(e), recovery_hint=e.recovery_hint, candidates=e.candidates, revision=e.revision),
                )
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_QUEUE_ACTION", str(e)))
            return

        if path == "/api/mission_control/bridge/action":
            if view.principal != "human":
                self.send_json(403, build_cockpit_error("HUMAN_PRINCIPAL_REQUIRED", "Human principal required for bridge actions."))
                return
            try:
                res = self.server.mission_control.bridge_action(
                    body,
                    provider_id=body.get("provider_id") or body.get("provider"),
                    actor=view.principal,
                )
                self.kernel.guardrails.record_audit(
                    event="mission_control_bridge_action",
                    actor=view.principal,
                    target=str(body.get("msg_id") or body.get("target") or ""),
                    decision=str(res.get("action") or ""),
                    reason=str(body.get("note") or ""),
                    meta={"event_id": res.get("event_id")},
                )
                self.send_json(200, res)
            except CockpitOperationError as e:
                self.send_json(
                    e.status_code,
                    build_cockpit_error(e.error_code, str(e), recovery_hint=e.recovery_hint, candidates=e.candidates, revision=e.revision),
                )
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_BRIDGE_ACTION", str(e)))
            return

        if path == "/api/mission_control/inbox/resolve":
            if view.principal != "human":
                self.send_json(
                    403,
                    build_cockpit_error(
                        "HUMAN_PRINCIPAL_REQUIRED",
                        "Human principal required for mission_control.inbox.resolve",
                    ),
                )
                return
            raw_did = (
                body.get("decision_id_or_node_id")
                or body.get("decision_id")
                or body.get("ref")
                or body.get("node_id")
                or body.get("id")
                or ""
            )
            raw_choice = body.get("choice") or ""
            raw_rationale = body.get("rationale") or ""
            raw_provider = body.get("provider_id") or body.get("provider") or None
            try:
                res = self.server.mission_control.resolve_inbox(
                    str(raw_did),
                    str(raw_choice),
                    str(raw_rationale),
                    provider_id=str(raw_provider) if raw_provider is not None and str(raw_provider).strip() else None,
                    actor=view.principal,
                    if_revision=body.get("if_revision"),
                    item_version=body.get("item_version"),
                    evidence_sha256=body.get("evidence_sha256"),
                    idempotency_key=body.get("idempotency_key"),
                    list_id=body.get("list_id"),
                    list_revision=body.get("list_revision"),
                    deferred_until=body.get("deferred_until"),
                )
                self.kernel.guardrails.record_audit(
                    event="mission_control_inbox_resolve",
                    actor=view.principal,
                    target=str(res.get("decision_id") or raw_did),
                    decision=str(res.get("choice") or raw_choice),
                    reason=str(res.get("rationale") or ""),
                    meta={
                        "provider_id": res.get("provider_id"),
                        "event_id": res.get("event_id"),
                        "cutoff_t0": res.get("cutoff_t0"),
                        "etm_seed_written": bool((res.get("etm_seed") or {}).get("written")),
                    },
                )
                self.send_json(200, res)
            except CockpitOperationError as e:
                self.send_json(
                    e.status_code,
                    build_cockpit_error(e.error_code, str(e), recovery_hint=e.recovery_hint, candidates=e.candidates, revision=e.revision),
                )
            except KeyError as e:
                self.send_json(404, build_cockpit_error("UNKNOWN_MISSION_CONTROL_PROVIDER", str(e)))
            except PermissionError as e:
                self.send_json(403, build_cockpit_error("MISSION_CONTROL_READ_ONLY", str(e)))
            except ValueError as e:
                self.send_json(400, build_cockpit_error("INVALID_MISSION_CONTROL_RESOLVE", str(e)))
            return

        if path == "/api/studio/chat/place":  # where a request belongs, before it is sent. `answer_id`: a name by which Stop ends the question
            if view.principal != "human":
                self.send_json(403, {"ok": False, "error": "Human principal required", "code": "HUMAN_PRINCIPAL_REQUIRED"})
                return
            tid = "" if body.get("incognito") else str(body.get("thread_id") or self.kernel.active_thread_id or "")
            with self.kernel.answers.begin(tid, str(body.get("answer_id") or "")) as answer:
                res = first_place.decide(self.kernel, str(body.get("message") or ""), thread_id=tid, now=str(body.get("now") or ""), line=answer)
            self.send_json(200, {"ok": True, **res})
            return

        if path == "/api/studio/chat/look_again":
            with self.kernel.answers.begin(str(body.get("thread_id") or self.kernel.active_thread_id or "")):
                self._handle_look_again(body, view=view)
            return

        if path == "/api/studio/chat/look_again/choose":
            try:
                turn = second_look.choose(self.kernel, str(body.get("thread_id") or ""), str(body.get("turn_id") or ""), int(body.get("shown") or 0))
                self.send_json(200, {"ok": True, "turn": turn})
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e.args[0])})
            return

        if path == "/api/studio/chat":
            with self.kernel.answers.begin(str(body.get("thread_id") or self.kernel.active_thread_id or "")) as answer, self._going_on(answer, body, "chat", view=view):
                self._handle_streaming_chat(body, view=view)
            return

        self.send_json(404, {"error": f"Unknown POST endpoint: {path}"})

    # ------------------------------------------------------------------
    # DELETE Routes (Host + Human Token guarded)
    # ------------------------------------------------------------------

    def do_DELETE(self) -> None:
        if not self._require_human_request(require_json=False):
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/studio/kv/pinned_libraries/"):
            pid = urllib.parse.unquote(path[len("/api/studio/kv/pinned_libraries/") :]).strip("/")
            if not pid:
                self.send_json(400, {"ok": False, "error": "Pinned library pack ID is required"})
                return
            try:
                res = self.kernel.delete_pinned_library(pid)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path.startswith("/api/studio/mem/staged/"):
            rel = urllib.parse.unquote(path[len("/api/studio/mem/staged/") :]).lstrip("/")
            if not rel:
                self.send_json(400, {"ok": False, "error": "Staged path is required"})
                return
            try:
                res = self.kernel.dismiss_headroom_staged(rel)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path.startswith("/api/studio/snapshots/"):
            sid = urllib.parse.unquote(path[len("/api/studio/snapshots/") :]).strip("/")
            if not sid:
                self.send_json(400, {"ok": False, "error": "Snapshot ID is required"})
                return
            try:
                res = self.kernel.delete_snapshot(sid)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        if path.startswith("/api/studio/cloud/providers/"):
            pid = urllib.parse.unquote(path[len("/api/studio/cloud/providers/") :]).strip("/")
            if not pid:
                self.send_json(400, {"ok": False, "error": "Cloud provider ID is required"})
                return
            try:
                res = self.server.cloud_manager.disconnect_provider(pid)
                self.send_json(200, res)
            except KeyError as e:
                self.send_json(404, {"ok": False, "error": str(e)})
            return

        self.send_json(404, {"error": f"Unknown DELETE endpoint: {path}"})

    def _handle_streaming_arena_turn(self, body: dict[str, Any], view: Optional[CallerView] = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            for ev_name, payload in self.kernel.arena.stream_turn(
                message=str(body.get("message") or ""),
                mount_files=body.get("mount_files"),
                offload_ids=body.get("offload_ids"),
                reload_ids=body.get("reload_ids"),
                evict_ids=body.get("evict_ids"),
                autonomous_kv_os=body.get("autonomous_kv_os"),
                max_tokens=int(body.get("max_tokens") or 262144),
                view=view,
                session_id=str(body["session_id"]).strip() if body.get("session_id") else None,
                execution_mode=str(body.get("execution_mode") or "sequential"),
                counterbalance=bool(body.get("counterbalance", False)),
            ):
                self._send_sse(ev_name, payload)
        except Exception as e:
            self._send_sse("error", {"error": str(e)})
            self._send_sse("done", {"ok": False})

    def _handle_streaming_arena_race(self, body: dict[str, Any], view: Optional[CallerView] = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            for ev_name, payload in self.kernel.arena.stream_race(
                turns=body.get("turns"),
                scenario=body.get("scenario"),
                autonomous_kv_os=body.get("autonomous_kv_os"),
                max_tokens=int(body.get("max_tokens") or 262144),
                reset_before=bool(body.get("reset_before", True)),
                view=view,
            ):
                self._send_sse(ev_name, payload)
        except Exception as e:
            self._send_sse("error", {"error": str(e)})
            self._send_sse("done", {"ok": False})

    def _handle_streaming_coding_agent(self, body: dict[str, Any]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._name_the_answer()
        self.end_headers()

        try:
            for ev_name, payload in self.kernel.run_coding_agent_turn(
                message=str(body.get("message") or ""),
                thread_id=body.get("thread_id"),
                context_mode=body.get("context_mode"),
                max_rounds=body.get("max_rounds"),
                timeout_s=body.get("timeout_s"),
                max_tokens=int(body.get("max_tokens") or getattr(self.kernel, "default_max_tokens", DEFAULT_CODING_MAX_TOKENS)),
                n_ctx=int(body.get("n_ctx") or KVOS_CONTEXT_WINDOW),
                compact_high_water=body.get("compact_high_water", CONTEXT_COMPACT_HIGH_WATER),
                compact_scope=body.get("compact_scope", "prompt"),
                auto_approve_writes=bool(body.get("auto_approve_writes", False)),
                auto_approve_commands=bool(body.get("auto_approve_commands", False)),
                interactive_approvals=bool(body.get("interactive_approvals", False)),
            ):
                self._say(ev_name, payload)
        except Exception as e:
            self._say("error", {"error": str(e)})
            self._say("done", {"ok": False})

    def _handle_streaming_ab_run(self, body: dict[str, Any]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            for ev_name, payload in self.kernel.coding_ab.run_ab_turn(
                prompt=str(body.get("prompt") or body.get("message") or ""),
                target=str(body.get("target") or "both"),
                execution_mode=body.get("execution_mode"),
                max_rounds=body.get("max_rounds"),
                timeout_s=body.get("timeout_s"),
                max_tokens=int(body.get("max_tokens") or 262144),
            ):
                self._send_sse(ev_name, payload)
        except Exception as e:
            self._send_sse("error", {"error": str(e)})
            self._send_sse("ab_done", {"ok": False, "error": str(e)})

    def _name_the_answer(self) -> None:
        if (answer := stopping.current()) is not None:
            self.send_header(stopping.HEADER, answer.id)

    def _answerer(self, choice: str, view: Optional[CallerView]) -> tuple[Any, str]:
        """The page sends the choice that it shows. If that model cannot answer, no other one does in its place: (None, why)."""
        try:
            if view is not None and view.principal != "human":
                raise PermissionError("Only the person can send a question to a cloud model. Nothing was sent.")
            return self.server.cloud_manager.answerer(choice), ""
        except (PermissionError, ValueError) as exc:
            return None, f"{exc} No other model has answered in its place."

    def _handle_look_again(self, body: dict[str, Any], view: Optional[CallerView] = None) -> None:
        choice = str(body.get("answer_with") or "").strip()
        answerer, not_there = self._answerer(choice, view) if choice else (None, "")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._name_the_answer()
        self.end_headers()
        try:
            if not_there:
                raise PermissionError(not_there)
            for ev_name, payload in second_look.look_again(
                self.kernel, thread_id=str(body.get("thread_id") or self.kernel.active_thread_id), turn_id=str(body.get("turn_id") or ""),
                task=str(body.get("task") or ""), draft=str(body.get("draft") or ""), answerer=answerer, view=view,
                behind=[str(f) for f in body.get("behind") or ()],
                context_mode=body.get("context_mode"), max_tokens=int(body.get("max_tokens") or 262144),
            ):
                self._send_sse(ev_name, payload)
        except Exception as e:
            said = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
            self._send_sse("error", {"error": said if answerer is None else cloud_chat.in_words(answerer, e)})
            self._send_sse("done", {"ok": False})

    def _handle_streaming_chat(self, body: dict[str, Any], view: Optional[CallerView] = None) -> None:
        choice = str(body.get("answer_with") or "").strip()
        answerer, not_there = self._answerer(choice, view) if choice else (None, "")
        raw_cloud_provider = str(body.get("cloud_provider") or "").strip().lower()
        raw_model_arg = str(body.get("model_override") or body.get("model") or "").strip()
        if not raw_cloud_provider and ":" in raw_model_arg:
            prefix, rest = raw_model_arg.split(":", 1)
            if prefix.lower() in ("openrouter", "openai_compat", "anthropic"):
                raw_cloud_provider = prefix.lower()
                raw_model_arg = rest.strip()

        if raw_cloud_provider and not choice:
            if not self.server.cloud_manager.enable_cloud_models:
                self.send_json(
                    403,
                    {
                        "ok": False,
                        "error": "Cloud models are disabled (enable_cloud_models=False)",
                        "code": "CLOUD_MODELS_DISABLED",
                    },
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._name_the_answer()
            self.end_headers()
            try:
                session_id = str(body["session_id"]).strip() if body.get("session_id") else None
                scope = self.kernel.get_session(session_id, create=True) if session_id is not None else None
                tid = (
                    str(body.get("thread_id") or "").strip()
                    or (scope.active_thread_id if scope and scope.active_thread_id else self.kernel.active_thread_id)
                )
                ephemeral = bool(body.get("ephemeral", False) or body.get("incognito", False))
                if not ephemeral:
                    with self.kernel._lock:
                        if tid not in self.kernel.threads:
                            self.kernel.threads[tid] = {
                                "id": tid,
                                "title": "Session",
                                "parent_id": None,
                                "fork_turn_index": None,
                                "base_checkpoint_id": None,
                                "horizon_rank": None,
                                "horizon_immutable": False,
                                "strip_summaries": False,
                                "mode": "legacy",
                                "turns": [],
                                "created_at": round(time.time(), 3),
                            }
                    if session_id is None:
                        self.kernel.active_thread_id = tid
                    elif scope is not None:
                        scope.active_thread_id = tid

                msgs = _build_cloud_chat_messages(
                    self.kernel,
                    body,
                    thread_id=tid,
                    view=view,
                )
                turns = [] if body.get("history") or body.get("messages") else (self.kernel.threads.get(tid) or {}).get("turns") or []
                _, behind, _ = old_answers.without_hidden(self.kernel, turns, self.kernel._effective_chat_view(tid, view=view), tell=False)
                try:
                    res = self.server.cloud_manager.execute_cloud_chat(
                        own_sampling=self.kernel.own_sampling,
                        provider=raw_cloud_provider,
                        model=raw_model_arg or None,
                        messages=msgs,
                        max_tokens=int(body.get("max_tokens") or 262144),
                        provider_max_tokens=int(body["provider_max_tokens"]) if body.get("provider_max_tokens") else None,
                    )
                except Exception:
                    if not stopping.stopped():
                        raise
                    res = {"receipt": {"context_mode": f"cloud:{raw_cloud_provider}", "provider": raw_cloud_provider, "stopped": stopping.mark([])}}
                kept = not ephemeral and not res.get("withdrawn")
                reply_content = str(res.get("content") or "")
                reply_think = str(res.get("think") or "")
                receipt = dict(res.get("receipt") or {})
                receipt["ephemeral"] = ephemeral
                receipt["persisted"] = kept
                receipt["behind"] = sorted(behind)
                turn_id = stopping.turn_id(self.kernel, tid) if kept else f"turn_{uuid.uuid4().hex[:8]}"
                turn_payload: dict[str, Any] = {
                    "id": turn_id,
                    "thread_id": tid,
                    "user": str(body.get("message") or ""),
                    "assistant": reply_content,
                    "content": reply_content,
                    "think": reply_think,
                    "has_thinking": bool(reply_think),
                    "paged_out": False,
                    "kind": "chat",
                    "context_mode": f"cloud:{raw_cloud_provider}",
                    "ephemeral": ephemeral,
                    "persisted": kept,
                    "receipt": receipt,
                    "ts": round(time.time(), 3),
                }
                if kept:
                    with self.kernel._lock:
                        thr = self.kernel.threads[tid]
                        turn_payload["turn_index"] = len(thr.get("turns") or [])
                        thr["turns"].append(dict(turn_payload))
                        thr["updated_at"] = turn_payload["ts"]
                    self.kernel._persist_thread_context(tid)

                if reply_think:
                    self._say("think", {"delta": reply_think})
                if reply_content:
                    self._say("content", {"delta": reply_content})
                if res.get("notice"):  # the page shows this event's text as a line under the answer
                    self._say("card_full", {"text": res["notice"]})
                self._say(
                    "done",
                    {
                        "ok": not res.get("broke_off") and "stopped" not in receipt,
                        "ephemeral": ephemeral,
                        "persisted": kept,
                        "turn": turn_payload,
                        "receipt": receipt,
                    },
                )
            except Exception as e:
                from kvlink.studio.cloud_providers import redact_secrets

                self._say("error", {"error": redact_secrets(str(e))})
                self._say("done", {"ok": False})
            return

        raw_backend_override = body.get("backend_url_override")
        if raw_backend_override is not None and str(raw_backend_override).strip():
            from kvlink.studio.pipeline_topology import validate_lan_url

            try:
                validate_lan_url(str(raw_backend_override), field_name="backend_url_override")
            except ValueError as exc:
                self.send_json(400, {"ok": False, "error": str(exc), "code": "INVALID_BACKEND_OVERRIDE"})
                return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._name_the_answer()
        self.end_headers()

        try:
            if not_there:
                raise PermissionError(not_there)
            is_ephemeral = bool(body.get("ephemeral", False) or body.get("incognito", False))
            for ev_name, payload in self.kernel.stream_chat(
                message=str(body.get("message") or ""),
                thread_id=body.get("thread_id"),
                enable_tools=bool(body.get("enable_tools", True)),
                max_tokens=int(body["max_tokens"]) if body.get("max_tokens") else None,  # None: as Studio was started
                view=view,
                model=body.get("model_override") or body.get("model"),
                context_mode=body.get("context_mode"),
                session_id=body.get("session_id"),
                allow_native_bricks=bool(body.get("allow_native_bricks", False)),
                soul_preset=str(body["soul_preset"]).strip() if body.get("soul_preset") else None,
                system_prompt_override=str(body["system_prompt_override"]) if body.get("system_prompt_override") else None,
                backend_url_override=str(raw_backend_override).strip() if raw_backend_override else None,
                lane_id=str(body["lane_id"]).strip() if body.get("lane_id") else None,
                ephemeral=is_ephemeral,
                **({"answerer": answerer} if answerer is not None else {}),
            ):
                self._say(ev_name, payload)
        except Exception as e:
            self._say("error", {"error": str(e) if answerer is None else cloud_chat.in_words(answerer, e)})
            self._say("done", {"ok": False})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8770,
    workspace: str | Path = ".",
    backend: str = "http://127.0.0.1:8010",
    adapter_type: str = "helios",
    weights_dir: Optional[str | Path] = None,
    studio_ui_dir: Optional[str | Path] = None,
    audit_path: Optional[str | Path] = None,
    floor_path: Optional[str | Path] = None,
    state_dir: Optional[str | Path] = None,
    catalog_path: Optional[str | Path] = None,
    vault_path: Optional[str | Path] = None,
    extra_receipts_dirs: Optional[list[str | Path]] = None,
    arena_traces_dir: Optional[str | Path] = None,
    default_max_tokens: int = 262144,
    local_model: str = "",
    hf_model: Optional[str] = None,
    hf_arch: Optional[str] = None,
    hf_device: str = "auto",
    hf_dtype: str = "auto",
    hf_trust_remote_code: bool = False,
    adapter_override: Any = None,
    extra_allowed_hosts: tuple[str, ...] = (),
    frame_origins: tuple[str, ...] = (),
    tutorial_audio_default: bool = True,
    tutorial_audio_explicit: bool = False,
    chimera_mode: str = "auto",
    chimera_ear_url: Optional[str] = None,
    chimera_mouth_url: Optional[str] = None,
    chimera_reflex_url: Optional[str] = None,
    chimera_igor_audio_url: Optional[str] = None,
    chimera_qwen4_audio_url: Optional[str] = None,
    mission_control_source: Optional[str] = None,
    mission_control_etm_seed: Optional[str | Path] = None,
) -> StudioHTTPServer:
    from kvlink.studio.adapters import enforce_thinking_max_tokens
    from kvlink.studio.guardrails import GuardrailsEngine

    if adapter_override is not None:
        adapter = adapter_override
    elif adapter_type == "openai":
        adapter = OpenAIFallbackAdapter(base_url=backend, **({"default_model": local_model} if local_model else {}))
    elif adapter_type == "llama_cpp":
        adapter = LlamaCppAdapter(base_url=backend, weights_dir=weights_dir)
    elif adapter_type in ("transformers", "pytorch"):
        from kvlink.backends.hf_transformers import create_transformers_adapter

        model_ref = hf_model or backend
        if not hf_model and str(model_ref).startswith(("http://", "https://")):
            raise ValueError(
                "--adapter transformers/pytorch requires --model <hf_model_id_or_local_path> "
                f"(got HTTP backend URL {model_ref!r})"
            )
        adapter = create_transformers_adapter(
            model_ref,
            arch_id=hf_arch,
            device=hf_device,
            dtype=hf_dtype,
            trust_remote_code=hf_trust_remote_code,
        )
    elif adapter_type == "helios":
        adapter = HeliosAdapter(base_url=backend, weights_dir=weights_dir)
    else:
        raise ValueError(
            f"Unsupported adapter_type={adapter_type!r}: expected 'helios', 'llama_cpp', 'openai', or 'transformers'"
        )
    guardrails = GuardrailsEngine(
        workspace,
        floor_path=floor_path,
        audit_path=audit_path,
        extra_allowed_hosts=extra_allowed_hosts,
    )
    kernel = StudioKernel(
        workspace_root=workspace,
        adapter=adapter,
        guardrails=guardrails,
        studio_ui_dir=studio_ui_dir,
        state_dir=state_dir,
        catalog_path=catalog_path,
        vault_path=vault_path,
        extra_receipts_dirs=extra_receipts_dirs,
        arena_traces_dir=arena_traces_dir,
    )
    kernel.default_max_tokens = enforce_thinking_max_tokens(default_max_tokens)
    kernel.deck.start()
    srv = StudioHTTPServer(
        (host, port),
        kernel,
        tutorial_audio_default=tutorial_audio_default,
        tutorial_audio_explicit=tutorial_audio_explicit,
        chimera_mode=chimera_mode,
        chimera_ear_url=chimera_ear_url or os.environ.get("KVDECK_CHIMERA_EAR_URL") or None,
        chimera_mouth_url=chimera_mouth_url or os.environ.get("KVDECK_CHIMERA_MOUTH_URL") or None,
        chimera_reflex_url=chimera_reflex_url or os.environ.get("KVDECK_CHIMERA_REFLEX_URL") or None,
        chimera_igor_audio_url=chimera_igor_audio_url or os.environ.get("KVDECK_CHIMERA_MUSE_AUDIO_URL") or os.environ.get("KVDECK_CHIMERA_IGOR_AUDIO_URL") or None,
        chimera_qwen4_audio_url=chimera_qwen4_audio_url or os.environ.get("KVDECK_CHIMERA_QWEN4_AUDIO_URL") or None,
        mission_control_source=mission_control_source or os.environ.get("KVDECK_MISSION_CONTROL_SOURCE") or None,
        mission_control_etm_seed=mission_control_etm_seed or os.environ.get("KVDECK_MISSION_CONTROL_ETM_SEED") or None,
        frame_origins=frame_origins,
    )
    kernel.mcp_client.connect_at_start()
    return srv


def adapter_for(backend: str, wait_s: float = 2.5) -> str:
    """`openai` only if the server at `backend` lists its models and clearly says that it knows no memory bricks.

    Everything else counts as `helios`, as before this question was asked: no answer, a slow one, a refusal. Taking a
    server with bricks for a plain one would send all files as text without a word.
    """
    from kvlink.os_core.backend_discovery import _http_get_probe, discover_backend

    plain: list[bool] = []

    def ask() -> None:
        found = discover_backend(backend, timeout_s=1.2)
        if found.reachable and not found.has_kvb and found.details.get("models_status") == 200:
            plain.append(_http_get_probe(found.url, "/v1/kv/status", timeout_s=1.2)[0] in (404, 405, 501))

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(wait_s)  # a server that sends letter by letter does not hold up the start
    if not any(plain):
        return "helios"
    print(f"[kvlink-studio] {backend} knows no memory bricks, so files go along as text. If it has them, start with --adapter helios.", flush=True)
    return "openai"


def address(host: str, port: int) -> str:
    """As a browser needs it: an IPv6 number has colons itself, so it stands in brackets."""
    return f"http://{f'[{host}]' if ':' in host else host}:{port}"


def started_text(at: str, project: Any, backend: Any, health: Mapping[str, Any], adapter: Optional[str] = None, voice: str = "off", allowed: Sequence[str] = ()) -> str:
    """What the person reads in the terminal when Studio is up. `allowed`: the names of --allow-host."""
    server = f"{backend}, {health.get('model_id') or 'its model has no name'}" if health.get("live") else f"{backend} does not answer yet"
    lines = [f"KVDeck Studio running at {at}/", f"  Open in your browser: {at}/v2/", f"  Project: {project}", f"  Model server: {server}"]
    if adapter and adapter != "helios":  # the usual one
        lines.append(f"  Kind of server (--adapter): {adapter}")
    if voice not in ("off", "loopback_echo"):  # nothing that speaks is connected
        lines.append(f"  Voice: {voice}")
    if not servers.here(at) and not allowed:
        lines.append("  From a phone or another computer: start it with --allow-host too, and the name or address that you type there")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="KVDeck Studio — Virtual-Memory AI Workspace Platform")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--backend", default=None, help="Default: the server that was chosen last in this project, if it runs on this computer and answers; else http://127.0.0.1:8010")
    ap.add_argument("--adapter", choices=["helios", "llama_cpp", "openai", "transformers", "pytorch"], default=None, help="Default: asked of the server at --backend")
    ap.add_argument("--model", default=None, help="HF model repo/path when --adapter transformers")
    ap.add_argument("--arch", default="auto", help="KVArchAdapter ID (auto|olmicro_nope_gdn|inkling2_local_relpos|rope_standard|qwen4_gdn_mrope|qwen35_gdn_imrope|gemma4_hybrid_prop_rope)")
    ap.add_argument("--device", default="auto", help="PyTorch device when --adapter transformers (auto|cuda|cpu)")
    ap.add_argument("--dtype", default="auto", help="PyTorch dtype when --adapter transformers (auto|bfloat16|float16|float32)")
    ap.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to Hugging Face loaders")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--max-tokens", type=int, default=262144, help="Default output token ceiling (default 262144, enforced >= 65536)")
    ap.add_argument("--extra-receipts-dir", action="append", default=None, help="Optional extra read-only benchmark JSON dir")
    ap.add_argument("--allow-frame", action="append", type=frame_origin, default=None, metavar="ORIGIN", help="A page that may show Studio in a frame, e.g. https://huggingface.co. Without it no other page can.")
    ap.add_argument("--allow-host", action="append", default=None, help="Optional extra allowed Host/Origin hostname or .suffix (e.g. .hf.space for Hugging Face Spaces)")
    ap.add_argument("--terminal-from-other-computers", action="store_true", help="Let the terminal of the page be used from other computers too, not only read. For a computer without a screen")
    ap.add_argument(
        "--tutorial-audio",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Start tutorials with MiniMax-H3 voice narration ON (--tutorial-audio) or muted (--no-tutorial-audio)",
    )
    ap.add_argument(
        "--mute-tutorial-audio",
        action="store_true",
        help="Alias for --no-tutorial-audio (launch Studio with tutorial voice narration muted by default)",
    )
    ap.add_argument(
        "--chimera-mode",
        choices=["auto", "loopback_echo", "live"],
        default="auto",
        help="Chimera voice orchestrator mode (auto promotes to live Brain when Studio backend is live)",
    )
    ap.add_argument(
        "--chimera-ear-url",
        default=os.environ.get("KVDECK_CHIMERA_EAR_URL"),
        help="Optional live Chimera Ear HTTP endpoint (env: KVDECK_CHIMERA_EAR_URL)",
    )
    ap.add_argument(
        "--chimera-mouth-url",
        default=os.environ.get("KVDECK_CHIMERA_MOUTH_URL"),
        help="Optional live Chimera Mouth TTS HTTP endpoint (env: KVDECK_CHIMERA_MOUTH_URL)",
    )
    ap.add_argument(
        "--chimera-reflex-url",
        default=os.environ.get("KVDECK_CHIMERA_REFLEX_URL"),
        help="Optional live Chimera Duplex-JEPA Reflex HTTP endpoint (env: KVDECK_CHIMERA_REFLEX_URL)",
    )
    ap.add_argument(
        "--chimera-muse-audio-url",
        dest="chimera_igor_audio_url",
        default=os.environ.get("KVDECK_CHIMERA_MUSE_AUDIO_URL") or os.environ.get("KVDECK_CHIMERA_IGOR_AUDIO_URL"),
        help="Optional live SGLang Direct Neural Audio endpoint of a Muse Glimmer model (env: KVDECK_CHIMERA_MUSE_AUDIO_URL)",
    )
    ap.add_argument("--chimera-igor-audio-url", dest="chimera_igor_audio_url", default=argparse.SUPPRESS, help=argparse.SUPPRESS)  # its former name
    ap.add_argument(
        "--chimera-qwen4-audio-url",
        default=os.environ.get("KVDECK_CHIMERA_QWEN4_AUDIO_URL"),
        help="Optional live compiled flare-h7-chimera-audio Qwen4 Direct Neural Audio endpoint (env: KVDECK_CHIMERA_QWEN4_AUDIO_URL)",
    )
    ap.add_argument(
        "--mission-control-source",
        default=os.environ.get("KVDECK_MISSION_CONTROL_SOURCE"),
        help="Optional Mission Control plugin source (`lab_ops`, `lab_ops:/path`, `json:/path`, or plugin ID; env: KVDECK_MISSION_CONTROL_SOURCE)",
    )
    ap.add_argument(
        "--mission-control-etm-seed",
        default=os.environ.get("KVDECK_MISSION_CONTROL_ETM_SEED"),
        help="Optional 0600 JSONL path for epistemic-time-machine HITL preference seeds (env: KVDECK_MISSION_CONTROL_ETM_SEED)",
    )
    args = ap.parse_args()
    chosen: dict[str, str] = {}
    if args.backend is None and args.adapter is None:  # what is typed wins
        chosen, said = servers.remembered(Path(args.workspace))
        if said:
            print(f"[kvlink-studio] {said}", flush=True)
        if chosen:
            args.backend, args.adapter = chosen["address"], chosen["adapter"]
    args.backend = args.backend or "http://127.0.0.1:8010"
    if args.adapter is None:
        args.adapter = adapter_for(args.backend)

    if args.mute_tutorial_audio:
        tutorial_audio_default = False
        tutorial_audio_explicit = True
    elif args.tutorial_audio is not None:
        tutorial_audio_default = bool(args.tutorial_audio)
        tutorial_audio_explicit = True
    else:
        tutorial_audio_default = True
        tutorial_audio_explicit = False

    srv = create_server(
        host=args.host,
        port=args.port,
        workspace=args.workspace,
        backend=args.backend,
        adapter_type=args.adapter,
        weights_dir=args.weights_dir,
        extra_receipts_dirs=args.extra_receipts_dir,
        default_max_tokens=args.max_tokens,
        local_model=chosen.get("model", ""),
        hf_model=args.model,
        hf_arch=args.arch,
        hf_device=args.device,
        hf_dtype=args.dtype,
        hf_trust_remote_code=args.trust_remote_code,
        extra_allowed_hosts=tuple(args.allow_host or ()),
        frame_origins=tuple(args.allow_frame or ()),
        tutorial_audio_default=tutorial_audio_default,
        tutorial_audio_explicit=tutorial_audio_explicit,
        chimera_mode=args.chimera_mode,
        chimera_ear_url=args.chimera_ear_url,
        chimera_mouth_url=args.chimera_mouth_url,
        chimera_reflex_url=args.chimera_reflex_url,
        chimera_igor_audio_url=args.chimera_igor_audio_url,
        chimera_qwen4_audio_url=args.chimera_qwen4_audio_url,
        mission_control_source=args.mission_control_source,
        mission_control_etm_seed=args.mission_control_etm_seed,
    )
    srv.kernel.terminals.from_elsewhere = args.terminal_from_other_computers
    srv.pilots.leave_note(args.host, args.port or srv.server_address[1])
    h = srv.kernel.adapter.health()
    print(started_text(address(args.host, args.port or srv.server_address[1]), srv.kernel.workspace_root, args.backend, h, args.adapter, srv.chimera.mode, args.allow_host or ()), flush=True)
    if h.get("live") and servers.here(args.backend):  # so KVDeck knows how it was started, also if the list is never opened
        srv.kernel.servers.ask(args.backend)
    if line := nobody_answers(h, args.backend, srv.kernel.servers.can_be_loaded()):
        print(line, flush=True)
    if line := loading.left_half():
        print(f"[kvlink-studio] {line}", flush=True)
        srv.kernel.emit("notice", {"text": line})
    _stop_once = threading.Event()

    def _handle_shutdown_signal(_signum: int, _frame: Any) -> None:
        if not _stop_once.is_set():
            _stop_once.set()
            threading.Thread(target=srv.shutdown, name="studio-shutdown", daemon=True).start()
        else:
            os._exit(128 + _signum)  # asked twice: go now

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_shutdown_signal)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            srv.kernel.close()
        finally:
            srv.server_close()
            if _stop_once.is_set():  # all is saved; a call to a model server that is still waiting must not hold the process
                last = threading.Timer(1.0, os._exit, (0,))
                last.daemon = True
                last.start()


if __name__ == "__main__":
    main()
