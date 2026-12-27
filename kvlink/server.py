#!/usr/bin/env python3
"""KVDeck Stateful HTTP & OpenAI-Compatible Workspace Server (stdlib-only).

Exposes ALL THREE planes of the KVDeck Split-Plane Engine over HTTP JSON + SSE:

1. Helios-Compatible Modular KVBrick Control Surface (`/v1/kv/*` + `/metrics`):
  GET  /v1/kv/bricks                  Live RAM/NVMe brick inventory + arena/TBW/GDSF stats
  GET  /metrics                       Prometheus gauges (Studio VRAM map & Spatial Lens parity)
  POST /v1/kv/extract                 Compile brick in O(brick) after in-domain warm primer
  POST /v1/kv/mount                   Register synthetic view handle (`kvlink-cp-*`)
  POST /v1/kv/patch                   Patch resident slot OR `overwrite_span` by brick ID
  POST /v1/kv/evict                   Evict bricks by `brick_ids`, `prefix`, or `all`
  POST /v1/kv/offload                 Strip state in RAM or write KVB3 to NVMe (`SSD=OFF` default -> 403)
  POST /v1/kv/reload                  Reload NVMe-tiered KVB3/KVB1 bricks into Host RAM
  POST /v1/kv/register_kvb3           Fail-closed KVB3 v3.0 import (400 corrupt / 409 identity)

2. L1 Checkpointed Resident Repo (with automatic Engine Law #6 Slot-0 Repo-Map):
  POST /kvlink/resident/open          {system_text?, files: [{id, text}], slack_tokens?=256}
  POST /kvlink/resident/open_dir      {root_dir, system_text?, slack_tokens?=256}
  POST /kvlink/resident/sync_dir      {}
  POST /kvlink/resident/patch         {patches: [{id, text}]}
  POST /kvlink/resident/evict         {ids: [...]}
  POST /kvlink/resident/step          {prompt, binder_text?, lora_path?, lora_scale?, max_new>=65536, ...}

3. Modular Split-Plane ECS & OpenAI-Compatible Drop-In Endpoint (JSON + Real SSE):
  GET  /health · GET /v1/models · GET /kvlink/workspace/state
  POST /kvlink/workspace/{upsert,link,fold,ledger,preload_lora}
  POST /kvlink/session/step
  POST /v1/chat/completions           Supports `stream: true` SSE, `kvlink_brick_ids`, `kvlink_checkpoint_id`,
                                      `lora_path`, `lora_scale`/`dpo_scale`, `micro_loop_mode`, `wait_governor`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys

from kvlink import __version__
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvlink import (
    HARD_MIN_MAX_NEW,
    EngineConfig,
    KVLinkDaemonClient,
    KVLinkEngine,
    ResidentDirectorySync,
    TableKind,
    build_rich_join_table,
)
from kvlink.client import KVLinkDaemonError
from kvlink.join_table import ensure_warm_manifold_floor
from kvlink.shown_name import shown_name
from kvlink.systems import IN_DOMAIN_WARM_FLOOR_PROTOCOL
from kvlink.web_server import WebServer

STARTED = uuid.uuid4().hex  # this run of the server

DEFAULT_SYSTEM_PROMPT = (
    "You are an engineering assistant running on the KVDeck Split-Plane Workspace Engine. "
    "Mounted [T1_REFERENCE], [T2_LIVE_CODE], [T3_WORKING_MEM], and [T4_TRAJECTORY] tables "
    "hold the live authoritative state; check LIVE LINKAGE BINDER for [STALE] conflict flags "
    "and [RULED_OUT_DEAD_ENDS]."
)

DEFAULT_RESIDENT_SYSTEM = (
    "<|im_start|>system\n"
    "You are an expert software engineering assistant inspecting a live multi-file repository "
    "mounted directly in KVDeck L1 Checkpointed Resident Memory.\n"
    "All repository files are already provided verbatim inline below. "
    "Answer directly from the mounted files in plain text or JSON as requested, "
    "rely strictly on current live values, and never report deleted symbols or stale pre-edit values.\n"
)

RESIDENT_TAIL_ANCHOR = (
    "\n[END OF LIVE REPOSITORY — ALL MOUNTED FILES ABOVE ARE CURRENT & AUTHORITATIVE. "
    "ANSWER DIRECTLY IN THE REQUESTED FORMAT.]\n"
)


def _build_resident_repo_map(files_by_id: Dict[str, str], order: List[str]) -> str:
    """Engine Law #6: Auto-generated patchable Slot-0 symbol index."""
    lines = ["\n[REPOSITORY FILE MAP]"]
    for fid in order:
        body = files_by_id.get(fid, "")
        defs = re.findall(r"^(?:class|def)\s+([A-Za-z0-9_]+)", body, re.M)[:6]
        consts = re.findall(r"^([A-Z][A-Z0-9_]{4,})\s*=", body, re.M)[:6]
        lines.append(f"  - {shown_name(fid)} | consts={','.join(consts)} | defs={','.join(defs)}")
    return "\n".join(lines) + "\n"


def _extract_think_and_final(raw_text: str, final_ans: str) -> tuple[str, str]:
    idx = raw_text.rfind("</think>")
    if idx != -1:
        return raw_text[:idx].strip(), final_ans
    return "", final_ans or raw_text


class _ThinkDeltaSplitter:
    """Splits a live token delta stream cleanly into `reasoning_content` vs `content`."""

    def __init__(self) -> None:
        self.in_think = True
        self._buf = ""

    def feed(self, piece: str) -> tuple[str, str]:
        if not piece:
            return "", ""
        if not self.in_think:
            return "", piece.replace("<|im_end|>", "")
        self._buf += piece
        end_tag = "</think>"
        idx = self._buf.find(end_tag)
        if idx != -1:
            r_part = self._buf[:idx]
            c_part = self._buf[idx + len(end_tag):].replace("<|im_end|>", "")
            self._buf = ""
            self.in_think = False
            return r_part, c_part
        # Keep up to len(end_tag)-1 trailing chars buffered in case </think> spans chunks
        keep = len(end_tag) - 1
        if len(self._buf) > keep:
            emit = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return (rem, "") if self.in_think else ("", rem.replace("<|im_end|>", ""))


class KVLinkServerState:
    def __init__(
        self,
        client: KVLinkDaemonClient,
        cfg: EngineConfig,
        system_prompt: str,
        *,
        default_lora_path: str = "",
        loop_profile_weights: Optional[Dict[str, str]] = None,
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.system_prompt = system_prompt
        self.default_lora_path = default_lora_path
        self.default_lora_scale: float = 0.35 if default_lora_path else 1.0
        self.loop_profile_weights: Dict[str, str] = dict(loop_profile_weights or {})
        self.engine = KVLinkEngine(client, system_prompt)
        self.lock = threading.Lock()

        # L1 Checkpointed Resident state (Engine Law #6: Slot 0 = auto-updated __repo_map__)
        self.resident_open_flag: bool = False
        self.resident_order: List[str] = []
        self.resident_files: Dict[str, str] = {}
        self.resident_inline_order: List[str] = []
        self.resident_inline_files: Dict[str, str] = {}
        self.resident_min_slot_chars: int = 1024  # Engine Law #5 (~256 tokens)
        self.resident_system_text: str = DEFAULT_RESIDENT_SYSTEM
        self.resident_slack_tokens: int = 256
        self.resident_repo_tokens: int = 0
        self.resident_hash: str = ""
        self.resident_compactions: int = 0
        self.resident_dir_sync: Optional[ResidentDirectorySync] = None

        # Tier-2 Modular `/v1/kv/*` state (Helios parity + Engine Law #10)
        self.primer_initialized: bool = False
        self.primer_system_text: str = ""
        self.primer_text_sha: str = ""
        self.mounted_views: Dict[str, Dict[str, Any]] = {}  # checkpoint_id -> {brick_ids, compose_mode, decay_gamma, ...}
        self.brick_tokens_cache: Dict[str, int] = {}

    def ensure_kv_primer(self, chat_prefix_system: str = "", primer_text: Optional[str] = None) -> None:
        sys_txt = (chat_prefix_system or self.system_prompt).strip()
        eff_primer = str(primer_text) if primer_text is not None else ""
        p_sha = hashlib.sha256(eff_primer.encode("utf-8", errors="ignore")).hexdigest()[:16] if eff_primer else ""
        if self.primer_initialized:
            sys_same = (not chat_prefix_system or sys_txt == self.primer_system_text)
            # Only skip re-priming when BOTH system prompt and Law #10 primer_text match
            if sys_same and (primer_text is None or p_sha == self.primer_text_sha):
                return
        if eff_primer:
            primer_body = (
                f"<|im_start|>system\n{sys_txt}\n<|im_end|>\n<|im_start|>user\n"
                + eff_primer
            )
            primer_body = ensure_warm_manifold_floor(
                primer_body,
                [("t0_anchor.md", eff_primer)],
                min_tokens=512,
            )
        else:
            primer_body = (
                f"<|im_start|>system\n{sys_txt}\n<|im_end|>\n<|im_start|>user\n"
                + IN_DOMAIN_WARM_FLOOR_PROTOCOL
            )
            primer_body = ensure_warm_manifold_floor(
                primer_body,
                [("workspace_protocol.md", IN_DOMAIN_WARM_FLOOR_PROTOCOL)],
                min_tokens=600,
            )
        self.client.set_primer(primer_body + "\n", keep_b0=True)
        self.primer_initialized = True
        self.primer_system_text = sys_txt
        self.primer_text_sha = p_sha

    def resolve_loop_weights(self, profile: str = "", explicit_weights: str = "") -> str:
        if explicit_weights:
            return explicit_weights
        if profile and profile in self.loop_profile_weights:
            return self.loop_profile_weights[profile]
        return self.loop_profile_weights.get("default", "")

    def _all_resident_files(self) -> tuple[Dict[str, str], List[str]]:
        combined = dict(self.resident_files)
        combined.update(self.resident_inline_files)
        order = list(self.resident_order) + [fid for fid in self.resident_inline_order if fid not in self.resident_files]
        return combined, order

    def render_resident_inline_tail(self) -> str:
        parts: List[str] = []
        if self.resident_inline_order:
            parts.append("\n[LIVE SMALL FILES — CURRENT & AUTHORITATIVE]")
            for fid in self.resident_inline_order:
                txt = self.resident_inline_files.get(fid, "")
                if txt:
                    parts.append(txt)
        if getattr(self.cfg, "use_rich_join_table", True):
            all_map, all_order = self._all_resident_files()
            if all_order:
                parts.append(build_rich_join_table([(fid, all_map[fid]) for fid in all_order]))
        return ("\n".join(parts) + "\n") if parts else ""

    def open_resident(
        self,
        files: List[Dict[str, str]],
        system_text: str = "",
        slack_tokens: int = 256,
        use_law5_inline_small: bool = False,
    ) -> Dict[str, Any]:
        sys_txt = system_text or DEFAULT_RESIDENT_SYSTEM
        self.resident_system_text = sys_txt
        self.resident_slack_tokens = int(slack_tokens)
        self.resident_order = []
        self.resident_files = {}
        self.resident_inline_order = []
        self.resident_inline_files = {}

        for f in files:
            fid = str(f["id"])
            txt = str(f["text"])
            if use_law5_inline_small and len(txt) < self.resident_min_slot_chars:
                self.resident_inline_order.append(fid)
                self.resident_inline_files[fid] = txt
            else:
                self.resident_order.append(fid)
                self.resident_files[fid] = txt

        if not self.resident_order and self.resident_inline_order:
            fid = self.resident_inline_order.pop(0)
            self.resident_order.append(fid)
            self.resident_files[fid] = self.resident_inline_files.pop(fid)

        all_map, all_order = self._all_resident_files()
        if len(all_order) >= 2:
            repo_map = _build_resident_repo_map(all_map, all_order)
            slots = [{"id": "__repo_map__", "text": repo_map}] + [
                {"id": fid, "text": self.resident_files[fid]} for fid in self.resident_order
            ]
        else:
            slots = [{"id": fid, "text": self.resident_files[fid]} for fid in self.resident_order]
        res = self.client.resident_open(system_text=sys_txt, files=slots, slack_tokens=self.resident_slack_tokens)
        self.resident_open_flag = True
        self.resident_repo_tokens = int(res["repo_tokens"])
        self.resident_hash = str(res["resident_hash"])
        res["inline_small_files"] = list(self.resident_inline_order)
        return res

    def open_resident_dir(
        self,
        root_dir: str,
        system_text: str = "",
        slack_tokens: int = 256,
        include_exts: Optional[List[str]] = None,
        ignore_dirs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if include_exts is not None:
            kwargs["include_exts"] = tuple(include_exts)
        if ignore_dirs is not None:
            kwargs["ignore_dirs"] = tuple(ignore_dirs)
        syncer = ResidentDirectorySync(root_dir=root_dir, **kwargs)
        files = syncer.initial_scan()
        if not files:
            raise ValueError(f"no matching files found under {syncer.root_dir}")
        res = self.open_resident(
            files=files,
            system_text=system_text,
            slack_tokens=slack_tokens,
            use_law5_inline_small=True,
        )
        self.resident_dir_sync = syncer
        res["root_dir"] = str(syncer.root_dir)
        res["mounted_files"] = [f["id"] for f in files]
        return res

    def sync_resident_dir(self) -> Dict[str, Any]:
        if self.resident_dir_sync is None:
            return {"ok": True, "synced": False, "has_changes": False, "reason": "no_directory_mounted"}
        t0 = time.monotonic()
        diff = self.resident_dir_sync.diff_disk()
        if not diff["has_changes"]:
            return {
                "ok": True,
                "synced": True,
                "has_changes": False,
                "action": "noop",
                "check_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "resident_hash": self.resident_hash,
            }

        slot_topology_changed = any(
            len(f["text"]) >= self.resident_min_slot_chars for f in diff["created"]
        ) or any(
            fid in self.resident_files for fid in diff["deleted"]
        ) or any(
            (f["id"] in self.resident_inline_files and len(f["text"]) >= self.resident_min_slot_chars)
            for f in diff["modified"]
        )

        if slot_topology_changed:
            res = self.open_resident(
                files=diff["all_files"],
                system_text=self.resident_system_text,
                slack_tokens=self.resident_slack_tokens,
                use_law5_inline_small=True,
            )
            self.resident_compactions += 1
            return {
                "ok": True,
                "synced": True,
                "has_changes": True,
                "action": "compacted_topology",
                "created": [f["id"] for f in diff["created"]],
                "modified": [f["id"] for f in diff["modified"]],
                "deleted": diff["deleted"],
                "compaction_count": self.resident_compactions,
                "patch_ms": res["open_ms"],
                "repo_tokens": res["repo_tokens"],
                "resident_hash": res["resident_hash"],
            }

        inline_touched: List[str] = []
        slot_patches: List[Dict[str, str]] = []
        for f in diff["created"]:
            fid = f["id"]
            self.resident_inline_order.append(fid)
            self.resident_inline_files[fid] = f["text"]
            inline_touched.append(fid)
        for fid in diff["deleted"]:
            if fid in self.resident_inline_files:
                del self.resident_inline_files[fid]
                self.resident_inline_order = [x for x in self.resident_inline_order if x != fid]
                inline_touched.append(fid)
        for f in diff["modified"]:
            fid = f["id"]
            if fid in self.resident_inline_files:
                self.resident_inline_files[fid] = f["text"]
                inline_touched.append(fid)
            else:
                slot_patches.append(f)

        if slot_patches:
            pres = self.patch_resident(slot_patches)
            return {
                "ok": True,
                "synced": True,
                "has_changes": True,
                "action": "compacted_overflow" if pres.get("auto_compacted") else "in_place_patch",
                "created": [f["id"] for f in diff["created"]],
                "modified": [f["id"] for f in diff["modified"]],
                "deleted": diff["deleted"],
                "inline_zero_ms": inline_touched,
                "auto_compacted": bool(pres.get("auto_compacted", False)),
                "patch_ms": pres.get("patch_ms", 0.0),
                "resident_hash": self.resident_hash,
            }

        return {
            "ok": True,
            "synced": True,
            "has_changes": True,
            "action": "inline_tail_zero_ms",
            "created": [f["id"] for f in diff["created"]],
            "modified": [f["id"] for f in diff["modified"]],
            "deleted": diff["deleted"],
            "inline_zero_ms": inline_touched,
            "patch_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "resident_hash": self.resident_hash,
        }

    def patch_resident(self, patches: List[Dict[str, str]]) -> Dict[str, Any]:
        if not self.resident_open_flag:
            raise RuntimeError("resident_open must be called before resident_patch")
        for p in patches:
            fid = str(p["id"])
            if fid not in self.resident_files:
                raise KeyError(f"unknown resident file id: {fid}")
            self.resident_files[fid] = str(p["text"])
        all_map, all_order = self._all_resident_files()
        if len(all_order) >= 2:
            repo_map = _build_resident_repo_map(all_map, all_order)
            full_patches = [{"id": "__repo_map__", "text": repo_map}] + [
                {"id": str(p["id"]), "text": str(p["text"])} for p in patches
            ]
        else:
            repo_map = ""
            full_patches = [{"id": str(p["id"]), "text": str(p["text"])} for p in patches]
        try:
            res = self.client.resident_patch(full_patches)
            res["auto_compacted"] = False
            self.resident_hash = str(res["resident_hash"])
            return res
        except RuntimeError as e:
            if "slot_overflow" not in str(e):
                raise
            slots = ([{"id": "__repo_map__", "text": repo_map}] if repo_map else []) + [
                {"id": fid, "text": self.resident_files[fid]} for fid in self.resident_order
            ]
            open_res = self.client.resident_open(
                system_text=self.resident_system_text,
                files=slots,
                slack_tokens=self.resident_slack_tokens,
            )
            self.resident_compactions += 1
            self.resident_repo_tokens = int(open_res["repo_tokens"])
            self.resident_hash = str(open_res["resident_hash"])
            return {
                "ok": True,
                "op": "resident_patch",
                "auto_compacted": True,
                "compaction_count": self.resident_compactions,
                "patch_ms": open_res["open_ms"],
                "repo_tokens": open_res["repo_tokens"],
                "resident_hash": open_res["resident_hash"],
                "patches": [{"id": str(p["id"]), "compacted": True} for p in patches],
            }

    def render_prometheus_metrics(self) -> str:
        arena: Dict[str, Any] = {}
        if hasattr(self.client, "list_bricks"):
            try:
                arena = self.client.list_bricks().get("arena", {})
            except Exception:
                arena = {}
        reader_ctx = int(arena.get("reader_n_ctx", self.client.ready_info.get("reader_n_ctx", 131072)))
        res_toks = int(arena.get("resident_tokens", self.resident_repo_tokens))
        ram_bytes = int(arena.get("total_ram_bytes", 0))
        disk_bytes = int(arena.get("total_disk_bytes", 0))
        tbw_bytes = int(arena.get("tbw_24h_bytes", 0))
        mem_avail = int(arena.get("mem_available_bytes", 0))
        ram_bricks = int(arena.get("ram_bricks", 0))
        nvme_bricks = int(arena.get("nvme_bricks", 0))
        used_pages = (res_toks + 3) // 4
        total_pages = max(1, reader_ctx // 4)
        lines = [
            "# HELP kvlink_ram_bricks Number of KVBricks resident in Host RAM",
            "# TYPE kvlink_ram_bricks gauge",
            f"kvlink_ram_bricks {ram_bricks}",
            "# HELP kvlink_nvme_bricks Number of KVBricks tiered to NVMe",
            "# TYPE kvlink_nvme_bricks gauge",
            f"kvlink_nvme_bricks {nvme_bricks}",
            "# HELP kvlink_ram_bytes Total bytes of Host RAM held by KVBricks",
            "# TYPE kvlink_ram_bytes gauge",
            f"kvlink_ram_bytes {ram_bytes}",
            "# HELP kvlink_disk_bytes Total bytes of NVMe storage held by KVBricks",
            "# TYPE kvlink_disk_bytes gauge",
            f"kvlink_disk_bytes {disk_bytes}",
            "# HELP kvlink_tbw_24h_bytes Rolling 24h bytes written to NVMe by KVDeck",
            "# TYPE kvlink_tbw_24h_bytes gauge",
            f"kvlink_tbw_24h_bytes {tbw_bytes}",
            "# HELP kvlink_mem_available_bytes Host MemAvailable in bytes",
            "# TYPE kvlink_mem_available_bytes gauge",
            f"kvlink_mem_available_bytes {mem_avail}",
            "# HELP kvlink_resident_tokens Live L1 resident context tokens",
            "# TYPE kvlink_resident_tokens gauge",
            f"kvlink_resident_tokens {res_toks}",
            # Helios-compatible gauge aliases for Studio VRAM map & Spatial Lens
            f"flare_used_kv_pages {used_pages}",
            f"flare_total_kv_pages {total_pages}",
            f"flare_host_cache_memory_bytes {ram_bytes}",
        ]
        return "\n".join(lines) + "\n"


def _daemon_call_kwargs_supported(client: Any) -> bool:
    return isinstance(client, KVLinkDaemonClient) or hasattr(client, "list_bricks")


def make_handler(state: KVLinkServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[kvlink-http] {self.address_string()} - {fmt % args}\n")

        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, code: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse_headers(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _write_sse(self, data: str | Dict[str, Any]) -> None:
            payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                # Read lightweight status snapshot without blocking behind long 64k SSE streams on state.lock.
                w = state.engine.world
                whash = state.client.writer_hash()
                self._send(200, {
                    "ok": True,
                    "service": "kvlink-server",
                    "backend": "llama_cpp",
                    "version": __version__,
                    "model": state.client.ready_info["model"],
                    "started": STARTED,  # KVDeck sees by it that the stored files of the run before are gone
                    "hard_min_max_new": HARD_MIN_MAX_NEW,
                    "rev": w.rev,
                    "entities": len(w.entities),
                    "edges": len(w.edges),
                    "folds": list(w.folds.keys()),
                    "early_cutoffs": w.early_cutoffs,
                    "schema_rebuilds": w.schema_rebuilds,
                    "writer_hash": whash,
                    "resident_open": state.resident_open_flag,
                    "resident_files": len(state.resident_order),
                    "resident_repo_tokens": state.resident_repo_tokens,
                    "resident_hash": state.resident_hash,
                    "resident_watch_dir": str(state.resident_dir_sync.root_dir) if state.resident_dir_sync else "",
                    "mounted_views": len(state.mounted_views),
                    "config": state.cfg.to_dict(),
                })
                return
            if self.path == "/v1/models":
                now = int(time.time())
                self._send(200, {
                    "object": "list",
                    "data": [
                        {
                            "id": "kvlink-resident",
                            "object": "model",
                            "created": now,
                            "owned_by": "kvlink",
                            "kvlink": {"backend": "llama_cpp", "supports_live_lora_scale": True},
                        },
                        {
                            "id": "kvlink-ecs",
                            "object": "model",
                            "created": now,
                            "owned_by": "kvlink",
                            "kvlink": {"backend": "llama_cpp", "supports_live_lora_scale": True},
                        },
                    ],
                })
                return
            if self.path == "/v1/lora/status":
                loaded = bool(state.default_lora_path)
                lora_name = Path(state.default_lora_path).stem if loaded else ""
                self._send(200, {
                    "ok": True,
                    "loaded": loaded,
                    "enabled": loaded,
                    "adapter": lora_name or "gguf_lora",
                    "lora_name": lora_name,
                    "lora_path": state.default_lora_path,
                    "scale": state.default_lora_scale,
                    "backend": "llama_cpp",
                })
                return
            if self.path == "/v1/kv/bricks":
                with state.lock:
                    if not hasattr(state.client, "list_bricks"):
                        self._send(501, {"ok": False, "error": "daemon client does not support list_bricks"})
                        return
                    try:
                        r = state.client.list_bricks()
                        self._send(200, r)
                    except KVLinkDaemonError as de:
                        self._send(de.http_status, de.response)
                return
            if self.path == "/metrics":
                with state.lock:
                    self._send_text(200, state.render_prometheus_metrics(), "text/plain; version=0.0.4; charset=utf-8")
                return
            if self.path == "/kvlink/workspace/state":
                with state.lock:
                    w = state.engine.world
                    self._send(200, {
                        "ok": True,
                        "rev": w.rev,
                        "resident_open": state.resident_open_flag,
                        "resident_files": state.resident_order,
                        "resident_hash": state.resident_hash,
                        "mounted_views": list(state.mounted_views.keys()),
                        "entities": [
                            {
                                "id": e.id,
                                "table": e.table.value,
                                "title": e.title,
                                "rev": e.rev,
                                "compiled_brick_id": e.compiled_brick_id,
                                "compiled_tokens": e.compiled_tokens,
                                "stale_since_rev": e.stale_since_rev,
                                "stale_reason": e.stale_reason,
                                "pinned": e.pinned,
                                "heat": e.heat,
                            }
                            for e in w.entities.values()
                        ],
                        "edges": [
                            {"src": ed.src, "rel": ed.rel, "dst": ed.dst, "note": ed.note, "stale_since_rev": ed.stale_since_rev}
                            for ed in w.edges
                        ],
                        "done_items": w.done_items,
                        "ruled_out": w.ruled_out,
                        "future_plans": w.future_plans,
                    })
                return
            self._send(404, {"ok": False, "error": f"unknown GET path: {self.path}"})

        def _stream_chat_response(
            self,
            *,
            req_model: str,
            events: Iterator[Dict[str, Any]],
            backend_name: str,
            dir_sync_info: Any = None,
        ) -> None:
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            self._send_sse_headers()
            splitter = _ThinkDeltaSplitter()
            final_res: Dict[str, Any] = {}

            for ev in events:
                if ev.get("type") == "token":
                    r_delta, c_delta = splitter.feed(str(ev.get("delta", "")))
                    delta_obj: Dict[str, str] = {}
                    if r_delta:
                        delta_obj["reasoning_content"] = r_delta
                    if c_delta:
                        delta_obj["content"] = c_delta
                    if delta_obj:
                        self._write_sse({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        })
                else:
                    final_res = ev

            r_rem, c_rem = splitter.flush()
            if r_rem or c_rem:
                delta_obj = {}
                if r_rem:
                    delta_obj["reasoning_content"] = r_rem
                if c_rem:
                    delta_obj["content"] = c_rem
                self._write_sse({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                })

            prompt_toks = int(final_res.get("repo_tokens", final_res.get("linked_tokens", 0))) + int(final_res.get("tail_tokens", 0))
            comp_toks = int(final_res.get("gen_tokens", 0))
            cutoff = bool(final_res.get("cutoff", False))
            telemetry = {
                "backend": backend_name,
                "ttft_ms": final_res.get("ttft_ms", 0.0),
                "asm_ms": final_res.get("asm_ms", 0.0),
                "gen_tokens": comp_toks,
                "gen_ms": final_res.get("gen_ms", 0.0),
                "gen_tps": final_res.get("gen_tps", 0.0),
                "closed_think": bool(final_res.get("closed_think", False)),
                "cutoff": cutoff,
                "loop_breaker_triggers": int(final_res.get("loop_breaker_triggers", 0)),
                "resident_hash": final_res.get("resident_hash", ""),
                "writer_hash": final_res.get("writer_hash", ""),
                "idx_hits": final_res.get("idx_hits"),
                "dir_sync": dir_sync_info,
            }
            self._write_sse({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length" if cutoff else "stop"}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "kvlink_loop": final_res.get("kvlink_loop", {}),
                "kvlink_telemetry": telemetry,
            })
            self._write_sse("[DONE]")

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as e:
                self._send(400, {"ok": False, "error": f"invalid JSON: {e}"})
                return

            try:
                with state.lock:
                    w = state.engine.world

                    # ---- Helios-Compatible `/v1/kv/*` Modular Control Surface ----
                    if self.path == "/v1/kv/extract":
                        brick_id = str(body.get("brick_id") or body.get("id") or f"brick-{uuid.uuid4().hex[:8]}")
                        text = str(body.get("text") or body.get("body_text") or body.get("content") or "")
                        if not text:
                            self._send(400, {"ok": False, "error": "extract requires non-empty text"})
                            return
                        raw_primer = body.get("primer_text")
                        state.ensure_kv_primer(
                            str(body.get("chat_prefix_system", "")),
                            primer_text=str(raw_primer) if raw_primer is not None else None,
                        )
                        if _daemon_call_kwargs_supported(state.client):
                            r = state.client.compile_brick(
                                brick_id,
                                text,
                                align_kpool4=bool(body.get("align_kpool4", True)),
                                pad_mode=str(body.get("pad_mode", "bpe_valid")),
                                immutable=bool(body.get("immutable", True)),
                            )
                        else:
                            r = state.client.compile_brick(brick_id, text)
                        n_tok = int(r.get("tokens", 0))
                        state.brick_tokens_cache[brick_id] = n_tok
                        self._send(200, {
                            "ok": True,
                            "brick_id": brick_id,
                            "checkpoint_id": f"cp-{brick_id}",
                            "n_tokens": n_tok,
                            "n_pages": (n_tok + 3) // 4,
                            "ram_bytes": int(r.get("ram_bytes", 0)),
                            "compile_ms": float(r.get("compile_ms", 0.0)),
                            "extract_ms": float(r.get("compile_ms", 0.0)),
                            "compile_tok_s": float(r.get("compile_tok_s", 0.0)),
                            "writer_hash": r.get("writer_hash", ""),
                        })
                        return

                    if self.path == "/v1/kv/mount":
                        brick_ids = [str(x) for x in body.get("brick_ids", [])]
                        if not brick_ids:
                            self._send(400, {"ok": False, "error": "mount requires non-empty brick_ids"})
                            return
                        view_id = str(body.get("view_id") or body.get("checkpoint_id") or f"kvlink-cp-{uuid.uuid4().hex[:10]}")
                        compose_mode = str(body.get("compose_mode") or body.get("gdn_compose_mode") or "decay_blend")
                        decay_gamma = float(body.get("decay_gamma", body.get("gdn_decay_gamma", 0.65)))
                        include_b0 = bool(body.get("include_b0", True))
                        try:
                            from .keystone_kvb import (
                                DEFAULT_GDN_DAMPING_GAMMA,
                                DEFAULT_KEYSTONE_BALANCE,
                                validate_gdn_damping_gamma,
                                validate_keystone_balance,
                            )

                            keystone_balance = validate_keystone_balance(
                                body.get("keystone_balance", DEFAULT_KEYSTONE_BALANCE)
                            )
                            raw_anchor = body.get("keystone_anchor_brick")
                            keystone_anchor_brick = (
                                str(raw_anchor).strip() or None if raw_anchor is not None else None
                            )
                            gdn_damping_gamma = validate_gdn_damping_gamma(
                                body.get("gdn_damping_gamma", DEFAULT_GDN_DAMPING_GAMMA)
                            )
                        except (TypeError, ValueError) as exc:
                            self._send(400, {"ok": False, "error": str(exc)})
                            return

                        # Validate brick presence and tier if daemon exposes list_bricks
                        total_tokens = 0
                        if hasattr(state.client, "list_bricks"):
                            inv = {
                                str(b.get("brick_id") or b.get("id") or ""): b
                                for b in state.client.list_bricks().get("bricks", [])
                            }
                            for bid in brick_ids:
                                if bid not in inv:
                                    self._send(404, {"ok": False, "error": f"unknown brick_id: {bid}"})
                                    return
                                if inv[bid].get("tier") != "ram":
                                    self._send(409, {"ok": False, "error": f"brick is offloaded to NVMe; reload first: {bid}"})
                                    return
                                total_tokens += int(inv[bid].get("n_tokens", inv[bid].get("tokens", 0)) or 0)
                        else:
                            total_tokens = sum(state.brick_tokens_cache.get(bid, 0) for bid in brick_ids)

                        n_pages = (total_tokens + 3) // 4
                        state.mounted_views[view_id] = {
                            "brick_ids": brick_ids,
                            "compose_mode": compose_mode,
                            "decay_gamma": decay_gamma,
                            "include_b0": include_b0,
                            "keystone_balance": keystone_balance,
                            "keystone_anchor_brick": keystone_anchor_brick,
                            "gdn_damping_gamma": gdn_damping_gamma,
                            "total_tokens": total_tokens,
                            "n_pages": n_pages,
                        }
                        self._send(200, {
                            "ok": True,
                            "checkpoint_id": view_id,
                            "brick_ids": brick_ids,
                            "compose_mode": compose_mode,
                            "decay_gamma": decay_gamma,
                            "keystone_balance": keystone_balance,
                            "keystone_anchor_brick": keystone_anchor_brick,
                            "gdn_damping_gamma": gdn_damping_gamma,
                            "total_tokens": total_tokens,
                            "n_pages": n_pages,
                            "total_pages": n_pages,
                            "compose_ms": 0.0,
                            "io_mode": "pcie-ram-cached",
                        })
                        return

                    if self.path == "/v1/kv/patch":
                        # Supports BOTH (a) resident slot in-place patch (`id` + `text` or `patches[]`)
                        # and (b) modular fixed-span brick overwrite (`start_cell` + `replacement_brick_id`).
                        if "replacement_brick_id" in body:
                            start_cell = int(body.get("start_cell", body.get("page_start", 0) * 4))
                            r = state.client.overwrite_span(start_cell, str(body["replacement_brick_id"]))
                            self._send(200, r)
                            return
                        patches = body.get("patches")
                        if not isinstance(patches, list) and "id" in body and "text" in body:
                            patches = [{"id": body["id"], "text": body["text"]}]
                        if isinstance(patches, list) and patches:
                            r = state.patch_resident(patches)
                            self._send(200, {"ok": True, "result": r})
                            return
                        self._send(400, {"ok": False, "error": "patch requires replacement_brick_id or resident patches"})
                        return

                    if self.path == "/v1/kv/evict":
                        brick_ids = [str(x) for x in body.get("brick_ids", [])]
                        prefix = str(body.get("prefix", ""))
                        evict_all = bool(body.get("all", False))
                        del_files = bool(body.get("delete_files", False))
                        if hasattr(state.client, "evict_bricks"):
                            r = state.client.evict_bricks(
                                brick_ids=brick_ids, prefix=prefix, all_bricks=evict_all, delete_files=del_files
                            )
                        else:
                            for bid in brick_ids:
                                state.client.free_brick(bid)
                            r = {"ok": True, "op": "evict_bricks", "evicted": brick_ids, "freed_ram_bytes": 0}
                        evicted_set = set(r.get("evicted", []))
                        for vid in list(state.mounted_views.keys()):
                            if evict_all or any(b in evicted_set for b in state.mounted_views[vid]["brick_ids"]):
                                state.mounted_views.pop(vid, None)
                        self._send(200, r)
                        return

                    if self.path == "/v1/kv/offload":
                        brick_ids = [str(x) for x in body.get("brick_ids", [])]
                        target = str(body.get("target", "ram")).lower()
                        immutable = bool(body.get("immutable", True))
                        strip_state = bool(body.get("strip_state", True))
                        drop_ram = body.get("drop_ram")
                        if not brick_ids:
                            self._send(400, {"ok": False, "error": "offload requires non-empty brick_ids"})
                            return
                        r = state.client.offload_bricks(
                            brick_ids=brick_ids,
                            target=target,
                            immutable=immutable,
                            strip_state=strip_state,
                            drop_ram=drop_ram,
                        )
                        self._send(200, r)
                        return

                    if self.path == "/v1/kv/reload":
                        brick_ids = [str(x) for x in body.get("brick_ids", [])]
                        if not brick_ids:
                            self._send(400, {"ok": False, "error": "reload requires non-empty brick_ids"})
                            return
                        r = state.client.reload_bricks(brick_ids)
                        self._send(200, r)
                        return

                    if self.path == "/v1/lora/scale":
                        if "scale" not in body:
                            self._send(400, {"ok": False, "error": "scale is required"})
                            return
                        try:
                            sc = float(body["scale"])
                        except (TypeError, ValueError):
                            self._send(400, {"ok": False, "error": "scale must be a finite float"})
                            return
                        if not math.isfinite(sc) or sc < 0.0 or sc > 2.0:
                            self._send(400, {"ok": False, "error": f"scale={sc} out of supported range [0.0, 2.0]"})
                            return
                        if body.get("lora_path"):
                            state.default_lora_path = str(body["lora_path"])
                        state.default_lora_scale = sc
                        self._send(200, {
                            "ok": True,
                            "scale": state.default_lora_scale,
                            "lora_path": state.default_lora_path,
                            "loaded": bool(state.default_lora_path),
                            "backend": "llama_cpp",
                        })
                        return

                    if self.path == "/v1/kv/register_kvb3":
                        brick_id = str(body.get("brick_id") or body.get("id") or "")
                        kvb3_path = str(body.get("kvb3_path") or body.get("path") or "")
                        if not brick_id or not kvb3_path:
                            self._send(400, {"ok": False, "error": "register_kvb3 requires brick_id and kvb3_path"})
                            return
                        r = state.client.register_kvb3(
                            brick_id=brick_id,
                            kvb3_path=kvb3_path,
                            allow_o_direct=bool(body.get("allow_o_direct", True)),
                            require_identity=bool(body.get("require_identity", False)),
                            expected_encoding_id=int(body.get("expected_encoding_id", 1)),
                            model_arch_id=str(body.get("model_arch_id") or body.get("expected_model_arch_id_hex") or ""),
                            primer_hash=str(body.get("primer_hash") or body.get("primer_hash_hex") or ""),
                            params_hash=str(body.get("params_hash") or body.get("expected_params_hash_hex") or ""),
                            state_stripped=bool(body.get("state_stripped", False)),
                        )
                        state.brick_tokens_cache[brick_id] = int(r.get("tokens", 0))
                        self._send(200, r)
                        return

                    # ---- L1 Checkpointed Resident Repo Endpoints (Engine Law #6) ----
                    if self.path == "/kvlink/resident/open":
                        res = state.open_resident(
                            files=list(body.get("files", [])),
                            system_text=str(body.get("system_text", "")),
                            slack_tokens=int(body.get("slack_tokens", 256)),
                        )
                        state.resident_dir_sync = None
                        self._send(200, {"ok": True, "result": res})
                        return

                    if self.path == "/kvlink/resident/open_dir":
                        res = state.open_resident_dir(
                            root_dir=str(body["root_dir"]),
                            system_text=str(body.get("system_text", "")),
                            slack_tokens=int(body.get("slack_tokens", 256)),
                            include_exts=body.get("include_exts"),
                            ignore_dirs=body.get("ignore_dirs"),
                        )
                        self._send(200, {"ok": True, "result": res})
                        return

                    if self.path == "/kvlink/resident/sync_dir":
                        res = state.sync_resident_dir()
                        self._send(200, {"ok": True, "result": res})
                        return

                    if self.path == "/kvlink/resident/patch":
                        patches = body.get("patches")
                        if not isinstance(patches, list):
                            patches = [{"id": body["id"], "text": body["text"]}]
                        res = state.patch_resident(patches)
                        self._send(200, {"ok": True, "result": res})
                        return

                    if self.path == "/kvlink/resident/evict":
                        ids = body.get("ids") or ([body["id"]] if "id" in body else [])
                        if not ids:
                            self._send(400, {"ok": False, "error": "resident/evict requires ids"})
                            return
                        res = state.client.resident_evict([str(x) for x in ids])
                        self._send(200, {"ok": True, "result": res})
                        return

                    if self.path == "/kvlink/resident/step":
                        max_new = int(body.get("max_new", state.cfg.max_new))
                        if max_new < HARD_MIN_MAX_NEW:
                            self._send(400, {"ok": False, "error": f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order"})
                            return
                        prompt = str(body["prompt"])
                        prompt_formatted = (
                            f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
                            if "<|im_start|>assistant" not in prompt
                            else prompt
                        )
                        step_kwargs: Dict[str, Any] = dict(
                            binder_text=state.render_resident_inline_tail() + str(body.get("binder_text", "")),
                            prompt_text=prompt_formatted,
                            lora_path=str(body.get("lora_path", state.default_lora_path)),
                            lora_scale=float(body.get("lora_scale", body.get("dpo_scale", state.default_lora_scale))),
                            max_new=max_new,
                            temp=float(body.get("temp", state.cfg.temp)),
                            top_p=float(body.get("top_p", state.cfg.top_p)),
                            top_k=int(body.get("top_k", state.cfg.top_k)),
                            presence_penalty=float(body.get("presence_penalty", state.cfg.presence_penalty)),
                            seed=int(body.get("seed", state.cfg.seed)),
                            capture_raw_output=bool(body.get("capture_raw_output", state.cfg.capture_raw_output)),
                            loop_breaker_mode=str(body.get("loop_breaker_mode", "off")),
                        )
                        if _daemon_call_kwargs_supported(state.client):
                            step_kwargs.update(
                                micro_loop_mode=str(body.get("micro_loop_mode", "off")),
                                micro_loop_weights=state.resolve_loop_weights(
                                    str(body.get("loop_detector_profile", "")),
                                    str(body.get("micro_loop_weights", "")),
                                ),
                                wait_governor=body.get("wait_governor"),
                                include_loop_telemetry=bool(body.get("include_loop_telemetry", False)),
                            )
                        res = state.client.resident_step(**step_kwargs)
                        state.resident_hash = str(res.get("resident_hash", state.resident_hash))
                        self._send(200, {"ok": True, "result": res})
                        return

                    # ---- OpenAI-Compatible /v1/chat/completions Shim (JSON + Real SSE) ----
                    if self.path == "/v1/chat/completions":
                        max_tokens = int(body.get("max_tokens", HARD_MIN_MAX_NEW))
                        if max_tokens < HARD_MIN_MAX_NEW:
                            self._send(400, {
                                "error": {
                                    "message": f"max_tokens={max_tokens} violates hard 64k ({HARD_MIN_MAX_NEW}) minimum standing order",
                                    "type": "invalid_request_error",
                                }
                            })
                            return
                        messages = body.get("messages", [])
                        if not messages:
                            self._send(400, {"error": {"message": "messages[] must be non-empty", "type": "invalid_request_error"}})
                            return

                        req_model = str(body.get("model", "kvlink-resident" if state.resident_open_flag else "kvlink-ecs"))
                        want_stream = bool(body.get("stream", False))
                        lora_path = str(body.get("lora_path", state.default_lora_path))
                        lora_scale = float(body.get("lora_scale", body.get("dpo_scale", state.default_lora_scale)))
                        temp = float(body.get("temperature", state.cfg.temp))
                        top_p = float(body.get("top_p", state.cfg.top_p))
                        top_k = int(body.get("top_k", state.cfg.top_k))
                        pres_pen = float(body.get("presence_penalty", state.cfg.presence_penalty))
                        seed = int(body.get("seed", state.cfg.seed))
                        lb_mode = str(body.get("loop_breaker_mode", "off"))
                        lb_profile = str(body.get("loop_breaker_profile") or body.get("loop_detector_profile") or "")
                        ml_mode = str(body.get("micro_loop_mode", "off"))
                        ml_weights = state.resolve_loop_weights(
                            lb_profile,
                            str(body.get("micro_loop_weights", "")),
                        )
                        wait_gov = body.get("wait_governor")
                        inc_loop_tel = bool(body.get("include_loop_telemetry", False))

                        # Inline modular bricks (`kvlink_brick_ids`) OR registered view (`kvlink_checkpoint_id`)
                        inline_bricks = body.get("kvlink_brick_ids")
                        ckpt_id = body.get("kvlink_checkpoint_id")
                        if inline_bricks and ckpt_id:
                            self._send(400, {"error": {"message": "kvlink_brick_ids and kvlink_checkpoint_id are mutually exclusive"}})
                            return

                        msg_list = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]
                        conv_parts: List[str] = []
                        for m in msg_list:
                            if m["role"] == "system":
                                conv_parts.append(f"[SESSION_NOTE]\n{m['content']}\n")
                            elif m["role"] == "assistant":
                                conv_parts.append(f"<|im_end|>\n<|im_start|>assistant\n{m['content']}")
                            else:
                                conv_parts.append(f"<|im_end|>\n<|im_start|>user\n{m['content']}")
                        tail_prompt = "\n".join(conv_parts) + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n"

                        # Mode A: Helios-compatible modular brick view (`kvlink_brick_ids` or `kvlink_checkpoint_id`)
                        if inline_bricks or ckpt_id:
                            if ckpt_id:
                                if str(ckpt_id) not in state.mounted_views:
                                    self._send(404, {"error": {"message": f"unknown kvlink_checkpoint_id: {ckpt_id}"}})
                                    return
                                v = state.mounted_views[str(ckpt_id)]
                                view_bricks = v["brick_ids"]
                                compose_mode = str(body.get("kvlink_compose_mode", v["compose_mode"]))
                                decay_gamma = float(body.get("kvlink_decay_gamma", v["decay_gamma"]))
                                include_b0 = bool(v.get("include_b0", True))
                            else:
                                view_bricks = [str(x) for x in inline_bricks]
                                compose_mode = str(body.get("kvlink_compose_mode", "decay_blend"))
                                decay_gamma = float(body.get("kvlink_decay_gamma", 0.65))
                                include_b0 = bool(body.get("include_b0", True))

                            link_kwargs: Dict[str, Any] = dict(
                                brick_ids=view_bricks,
                                binder_text=str(body.get("binder_text", "")),
                                prompt_text=tail_prompt,
                                include_b0=include_b0,
                                use_seq_cp_pool=state.cfg.use_seq_cp_pool,
                                gdn_compose_mode=compose_mode,
                                lora_path=lora_path,
                                max_new=max_tokens,
                                temp=temp,
                                top_p=top_p,
                                top_k=top_k,
                                presence_penalty=pres_pen,
                                seed=seed,
                                capture_raw_output=True,
                                loop_breaker_mode=lb_mode,
                            )
                            if _daemon_call_kwargs_supported(state.client):
                                link_kwargs.update(
                                    lora_scale=lora_scale,
                                    gdn_decay_gamma=decay_gamma,
                                    prompt_messages=msg_list,
                                    loop_breaker_profile=lb_profile,
                                    micro_loop_mode=ml_mode,
                                    micro_loop_weights=ml_weights,
                                    wait_governor=wait_gov,
                                    include_loop_telemetry=inc_loop_tel,
                                )

                            if want_stream and hasattr(state.client, "iter_link_and_step"):
                                self._stream_chat_response(
                                    req_model=req_model,
                                    events=state.client.iter_link_and_step(**link_kwargs),
                                    backend_name="kvlink-modular",
                                )
                                return

                            res = state.client.link_and_step(**link_kwargs)
                            prompt_toks = int(res["linked_tokens"]) + int(res["tail_tokens"])
                            comp_toks = int(res["gen_tokens"])
                            reasoning, final_ans = _extract_think_and_final(res.get("raw_text", ""), res.get("final_ans", ""))
                            telemetry = {
                                "backend": "kvlink-modular",
                                "checkpoint_id": ckpt_id or "",
                                "brick_ids": view_bricks,
                                "linked_tokens": res["linked_tokens"],
                                "tail_tokens": res["tail_tokens"],
                                "asm_ms": res["asm_ms"],
                                "seq_cp_hit": res.get("seq_cp_hit", False),
                                "ttft_ms": res["ttft_ms"],
                                "gen_tokens": comp_toks,
                                "gen_ms": res["gen_ms"],
                                "gen_tps": res["gen_tps"],
                                "closed_think": res["closed_think"],
                                "cutoff": res["cutoff"],
                                "loop_breaker_triggers": int(res.get("loop_breaker_triggers", 0)),
                                "writer_hash": res.get("writer_hash", ""),
                                "idx_hits": res.get("idx_hits"),
                            }
                            self._send(200, {
                                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": req_model,
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": final_ans, "reasoning_content": reasoning},
                                    "finish_reason": "length" if telemetry["cutoff"] else "stop",
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_toks,
                                    "completion_tokens": comp_toks,
                                    "total_tokens": prompt_toks + comp_toks,
                                },
                                "kvlink_loop": res.get("kvlink_loop", {}),
                                "kvlink_telemetry": telemetry,
                            })
                            return

                        # Mode B: L1 Resident OR Mode C: ECS WorldKernel
                        use_resident = (req_model == "kvlink-resident") or (state.resident_open_flag and req_model != "kvlink-ecs")
                        if use_resident and state.resident_open_flag:
                            dir_sync_info = None
                            if state.resident_dir_sync is not None and bool(body.get("auto_sync_dir", True)):
                                dir_sync_info = state.sync_resident_dir()
                            res_kwargs: Dict[str, Any] = dict(
                                binder_text=state.render_resident_inline_tail() + RESIDENT_TAIL_ANCHOR,
                                prompt_text=tail_prompt,
                                lora_path=lora_path,
                                max_new=max_tokens,
                                temp=temp,
                                top_p=top_p,
                                top_k=top_k,
                                presence_penalty=pres_pen,
                                seed=seed,
                                capture_raw_output=True,
                                loop_breaker_mode=lb_mode,
                            )
                            if _daemon_call_kwargs_supported(state.client):
                                res_kwargs.update(
                                    lora_scale=lora_scale,
                                    prompt_messages=msg_list,
                                    loop_breaker_profile=lb_profile,
                                    micro_loop_mode=ml_mode,
                                    micro_loop_weights=ml_weights,
                                    wait_governor=wait_gov,
                                    include_loop_telemetry=inc_loop_tel,
                                )

                            if want_stream and hasattr(state.client, "iter_resident_step"):
                                self._stream_chat_response(
                                    req_model=req_model,
                                    events=state.client.iter_resident_step(**res_kwargs),
                                    backend_name="kvlink-resident",
                                    dir_sync_info=dir_sync_info,
                                )
                                return

                            res = state.client.resident_step(**res_kwargs)
                            state.resident_hash = str(res.get("resident_hash", state.resident_hash))
                            prompt_toks = int(res["repo_tokens"]) + int(res["tail_tokens"])
                            comp_toks = int(res["gen_tokens"])
                            reasoning, final_ans = _extract_think_and_final(res.get("raw_text", ""), res.get("final_ans", ""))
                            telemetry = {
                                "backend": "kvlink-resident",
                                "repo_tokens": res["repo_tokens"],
                                "tail_tokens": res["tail_tokens"],
                                "ttft_ms": res["ttft_ms"],
                                "gen_tokens": comp_toks,
                                "gen_ms": res["gen_ms"],
                                "gen_tps": res["gen_tps"],
                                "closed_think": res["closed_think"],
                                "cutoff": res["cutoff"],
                                "loop_breaker_triggers": int(res.get("loop_breaker_triggers", 0)),
                                "resident_hash": res["resident_hash"],
                                "idx_hits": res.get("idx_hits"),
                                "dir_sync": dir_sync_info,
                            }
                        else:
                            last_user = "\n".join(f"[{m['role']}]: {m['content']}" for m in msg_list)
                            tick_res = state.engine.tick(
                                question=last_user,
                                active_fold_id=body.get("fold_id"),
                                use_back_binder=state.cfg.use_back_binder,
                                use_stale_flags=state.cfg.use_stale_flags,
                                use_ledger_ruled_out=state.cfg.use_ledger_ruled_out,
                                use_seq_cp_pool=state.cfg.use_seq_cp_pool,
                                gdn_compose_mode=str(body.get("kvlink_compose_mode", "decay_blend")),
                                gdn_decay_gamma=float(body.get("kvlink_decay_gamma", 0.65)),
                                use_nvme_kvb_cache=state.cfg.use_nvme_kvb_cache,
                                use_token_pager=state.cfg.use_token_pager,
                                token_budget=state.cfg.token_budget,
                                min_brick_tokens=state.cfg.min_brick_tokens,
                                lora_path=lora_path,
                                lora_scale=lora_scale,
                                max_new=max_tokens,
                                temp=temp,
                                top_p=top_p,
                                top_k=top_k,
                                presence_penalty=pres_pen,
                                seed=seed,
                                capture_raw_output=True,
                                loop_breaker_mode=lb_mode,
                                micro_loop_mode=ml_mode,
                                micro_loop_weights=ml_weights,
                                wait_governor=wait_gov,
                                include_loop_telemetry=inc_loop_tel,
                            )
                            # FIX: KVLinkEngine.tick() returns key "step" (was KeyError "think"!)
                            res = tick_res["step"]
                            prompt_toks = int(res["linked_tokens"]) + int(res["tail_tokens"])
                            comp_toks = int(res["gen_tokens"])
                            reasoning, final_ans = _extract_think_and_final(res.get("raw_text", ""), res.get("final_ans", ""))
                            telemetry = {
                                "backend": "kvlink-ecs",
                                "linked_tokens": res["linked_tokens"],
                                "tail_tokens": res["tail_tokens"],
                                "asm_ms": res["asm_ms"],
                                "seq_cp_hit": res["seq_cp_hit"],
                                "ttft_ms": res["ttft_ms"],
                                "gen_tokens": comp_toks,
                                "gen_ms": res["gen_ms"],
                                "gen_tps": res["gen_tps"],
                                "closed_think": res["closed_think"],
                                "cutoff": res["cutoff"],
                                "loop_breaker_triggers": int(res.get("loop_breaker_triggers", 0)),
                                "writer_hash": res["writer_hash"],
                            }
                            if want_stream:
                                # Synthesize OpenAI SSE framing for ECS mode if caller requested stream=true
                                def _single_chunk_iter() -> Iterator[Dict[str, Any]]:
                                    raw = res.get("raw_text", "")
                                    if raw:
                                        yield {"type": "token", "delta": raw}
                                    yield res
                                self._stream_chat_response(
                                    req_model=req_model,
                                    events=_single_chunk_iter(),
                                    backend_name="kvlink-ecs",
                                )
                                return

                        self._send(200, {
                            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": final_ans,
                                        "reasoning_content": reasoning,
                                    },
                                    "finish_reason": "length" if telemetry["cutoff"] else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_toks,
                                "completion_tokens": comp_toks,
                                "total_tokens": prompt_toks + comp_toks,
                            },
                            "kvlink_loop": res.get("kvlink_loop", {}),
                            "kvlink_telemetry": telemetry,
                        })
                        return

                    # ---- Modular Split-Plane ECS Endpoints ----
                    if self.path == "/kvlink/workspace/upsert":
                        table = TableKind(body["table"])
                        ent, schema_inv = w.upsert(
                            entity_id=str(body["id"]),
                            table=table,
                            title=str(body.get("title", body["id"])),
                            content=str(body["content"]),
                            pinned=bool(body.get("pinned", False)),
                            heat=float(body.get("heat", 1.0)),
                            use_salsa_early_cutoff=state.cfg.use_salsa_early_cutoff,
                            use_stale_flags=state.cfg.use_stale_flags,
                        )
                        if body.get("clear_stale"):
                            w.clear_stale(ent.id)
                        self._send(200, {
                            "ok": True,
                            "id": ent.id,
                            "rev": ent.rev,
                            "schema_invalidated": schema_inv,
                            "early_cutoffs": w.early_cutoffs,
                        })
                        return

                    if self.path == "/kvlink/workspace/link":
                        ed = w.link(
                            src=str(body["src"]),
                            rel=str(body["rel"]),
                            dst=str(body["dst"]),
                            note=str(body.get("note", "")),
                        )
                        self._send(200, {"ok": True, "edge": {"src": ed.src, "rel": ed.rel, "dst": ed.dst}})
                        return

                    if self.path == "/kvlink/workspace/fold":
                        f = w.set_fold(
                            fold_id=str(body["id"]),
                            goal=str(body["goal"]),
                            members=[str(m) for m in body.get("members", [])],
                        )
                        self._send(200, {"ok": True, "fold": {"id": f.id, "goal": f.goal, "members": f.members}})
                        return

                    if self.path == "/kvlink/workspace/ledger":
                        if "done" in body:
                            w.done_items.append(str(body["done"]))
                        if "ruled_out" in body:
                            w.ruled_out.append(str(body["ruled_out"]))
                        if "future_plans" in body:
                            w.future_plans = [str(x) for x in body["future_plans"]]
                        self._send(200, {"ok": True, "done": len(w.done_items), "ruled_out": len(w.ruled_out), "plans": len(w.future_plans)})
                        return

                    if self.path == "/kvlink/workspace/preload_lora":
                        r = state.client.preload_lora(str(body["lora_path"]))
                        self._send(200, r)
                        return

                    if self.path == "/kvlink/session/step":
                        max_new = int(body.get("max_new", state.cfg.max_new))
                        if max_new < HARD_MIN_MAX_NEW:
                            self._send(400, {"ok": False, "error": f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order"})
                            return
                        res = state.engine.tick(
                            question=str(body["question"]),
                            active_fold_id=body.get("fold_id"),
                            use_back_binder=bool(body.get("use_back_binder", state.cfg.use_back_binder)),
                            use_stale_flags=bool(body.get("use_stale_flags", state.cfg.use_stale_flags)),
                            use_ledger_ruled_out=bool(body.get("use_ledger_ruled_out", state.cfg.use_ledger_ruled_out)),
                            use_seq_cp_pool=bool(body.get("use_seq_cp_pool", state.cfg.use_seq_cp_pool)),
                            gdn_compose_mode=str(body.get("gdn_compose_mode", "decay_blend")),
                            gdn_decay_gamma=float(body.get("gdn_decay_gamma", 0.65)),
                            use_nvme_kvb_cache=bool(body.get("use_nvme_kvb_cache", state.cfg.use_nvme_kvb_cache)),
                            use_token_pager=bool(body.get("use_token_pager", state.cfg.use_token_pager)),
                            token_budget=int(body.get("token_budget", state.cfg.token_budget)),
                            min_brick_tokens=int(body.get("min_brick_tokens", state.cfg.min_brick_tokens)),
                            lora_path=str(body.get("lora_path", state.default_lora_path)),
                            lora_scale=float(body.get("lora_scale", body.get("dpo_scale", state.default_lora_scale))),
                            max_new=max_new,
                            temp=float(body.get("temp", state.cfg.temp)),
                            top_p=float(body.get("top_p", state.cfg.top_p)),
                            top_k=int(body.get("top_k", state.cfg.top_k)),
                            presence_penalty=float(body.get("presence_penalty", state.cfg.presence_penalty)),
                            seed=int(body.get("seed", state.cfg.seed)),
                            capture_raw_output=bool(body.get("capture_raw_output", state.cfg.capture_raw_output)),
                            loop_breaker_mode=str(body.get("loop_breaker_mode", "off")),
                            micro_loop_mode=str(body.get("micro_loop_mode", "off")),
                            micro_loop_weights=state.resolve_loop_weights(
                                str(body.get("loop_detector_profile", "")),
                                str(body.get("micro_loop_weights", "")),
                            ),
                            wait_governor=body.get("wait_governor"),
                            include_loop_telemetry=bool(body.get("include_loop_telemetry", False)),
                        )
                        self._send(200, {"ok": True, "result": res})
                        return

                self._send(404, {"ok": False, "error": f"unknown POST path: {self.path}"})
            except KVLinkDaemonError as de:
                self._send(de.http_status, de.response)
            except KeyError as ke:
                self._send(400, {"ok": False, "error": f"missing or unknown key: {ke}"})
            except Exception as e:
                self._send(500, {"ok": False, "error": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=f"KVDeck v{__version__} Stateful HTTP & OpenAI-Compatible Workspace Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--daemon-bin", default=None, help="Path to kvlink-daemon binary (overrides KVLINK_DAEMON_BIN)")
    ap.add_argument("--model", default=None, help="Path to GGUF model (overrides KVLINK_MODEL_PATH)")
    ap.add_argument("--n-ctx", type=int, default=131072)
    ap.add_argument("--writer-ctx", type=int, default=65536)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--kv-type", choices=["q8_0", "f16", "bf16"], default="q8_0")
    ap.add_argument("--nvme-offload-dir", default="", help="Opt-in NVMe offload directory (empty = SSD=OFF default)")
    ap.add_argument("--max-write-gb-per-day", type=float, default=20.0)
    ap.add_argument(
        "--ram-floor-gib", type=float, default=None,
        help="Host RAM to keep free, in GiB (not given: 16 %% of this computer's memory, at most 14)",
    )
    ap.add_argument("--default-lora", default="")
    ap.add_argument("--micro-loop-weights", default="")
    ap.add_argument("--micro-loop-pack-dir", default="", help="Directory of Stage 30 per-language 5.25 KiB detector JSONs")
    args = ap.parse_args()

    # SSD=OFF by default (matches Helios Phase 3B / G5 storage endurance guardrail!)
    use_nvme = bool(args.nvme_offload_dir)
    cfg = EngineConfig(
        name="kvlink_http_v05",
        mode="kvlink_ecs",
        use_back_binder=True,
        use_stale_flags=True,
        use_ledger_ruled_out=True,
        use_salsa_early_cutoff=True,
        use_seq_cp_pool=True,
        use_nvme_kvb_cache=use_nvme,
        use_token_pager=False,
        token_budget=args.token_budget,
        min_brick_tokens=256,
        max_new=HARD_MIN_MAX_NEW,
    )
    try:
        client = KVLinkDaemonClient(
            daemon_bin=args.daemon_bin,
            model_path=args.model,
            gpu_id=args.gpu,
            n_ctx=args.n_ctx,
            writer_ctx=args.writer_ctx,
            kv_type=args.kv_type,
            nvme_offload_dir=args.nvme_offload_dir,
            max_write_gb_per_day=args.max_write_gb_per_day,
            ram_floor_gib=args.ram_floor_gib,
            micro_loop_weights=args.micro_loop_weights,
            micro_loop_pack_dir=args.micro_loop_pack_dir,
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"kvlink-server: {exc}")
    state = KVLinkServerState(
        client,
        cfg,
        DEFAULT_SYSTEM_PROMPT,
        default_lora_path=args.default_lora,
        loop_profile_weights={"default": args.micro_loop_weights} if args.micro_loop_weights else None,
    )
    srv = WebServer((args.host, args.port), make_handler(state))
    print(
        f"[kvlink-server v{__version__}] Listening on http://{args.host}:{args.port} "
        f"(GPU {args.gpu}, kv={args.kv_type}, ssd={'ON' if use_nvme else 'OFF'}, hard_min_max_new={HARD_MIN_MAX_NEW})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
