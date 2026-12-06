#!/usr/bin/env python3
"""KVLink v0.3 Stateful HTTP & OpenAI-Compatible Workspace Server (stdlib-only).

Exposes BOTH tiers of the KVLink Split-Plane Engine over HTTP JSON:

1. L1 Checkpointed Resident Repo (with automatic Engine Law #6 Slot-0 Repo-Map):
  POST /kvlink/resident/open          {system_text?, files: [{id, text}], slack_tokens?=256}
  POST /kvlink/resident/patch         {patches: [{id, text}]}
  POST /kvlink/resident/step          {prompt, binder_text?, lora_path?, max_new>=65536, ...}

2. Modular Split-Plane ECS & Warm-Canonical .kvb Pool:
  GET  /health
  GET  /kvlink/workspace/state
  POST /kvlink/workspace/upsert       {id, table, title, content, pinned?, heat?}
  POST /kvlink/workspace/link         {src, rel, dst, note?}
  POST /kvlink/workspace/fold         {id, goal, members[]}
  POST /kvlink/workspace/ledger       {done?, ruled_out?, future_plans?}
  POST /kvlink/workspace/preload_lora {lora_path}
  POST /kvlink/session/step           {question, fold_id?, lora_path?, max_new>=65536, ...}

3. OpenAI-Compatible Drop-In Endpoint (for Orithra & coding agents):
  GET  /v1/models
  POST /v1/chat/completions           {model?, messages[], max_tokens>=65536, lora_path?, ...}

Thread-safe single-writer serialization over the underlying Dual-Context kvlink-daemon
(writer_ctx base-only + reader_ctx seq_cp/resident + query-side LoRA hot-swap).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient, KVLinkEngine, ResidentDirectorySync, TableKind, build_rich_join_table

DEFAULT_SYSTEM_PROMPT = (
    "You are an engineering assistant running on the KVLink Split-Plane Workspace Engine. "
    "Mounted [T1_REFERENCE], [T2_LIVE_CODE], [T3_WORKING_MEM], and [T4_TRAJECTORY] tables "
    "hold the live authoritative state; check LIVE LINKAGE BINDER for [STALE] conflict flags "
    "and [RULED_OUT_DEAD_ENDS]."
)

DEFAULT_RESIDENT_SYSTEM = (
    "<|im_start|>system\n"
    "You are an expert software engineering assistant inspecting a live multi-file repository "
    "mounted directly in KVLink L1 Checkpointed Resident Memory.\n"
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
        lines.append(f"  - {fid} | consts={','.join(consts)} | defs={','.join(defs)}")
    return "\n".join(lines) + "\n"


def _extract_think_and_final(raw_text: str, final_ans: str) -> tuple[str, str]:
    idx = raw_text.rfind("</think>")
    if idx != -1:
        return raw_text[:idx].strip(), final_ans
    return "", final_ans or raw_text


class KVLinkServerState:
    def __init__(self, client: KVLinkDaemonClient, cfg: EngineConfig, system_prompt: str) -> None:
        self.client = client
        self.cfg = cfg
        self.engine = KVLinkEngine(client, system_prompt)
        self.lock = threading.Lock()
        # L1 Checkpointed Resident state (Engine Law #6: Slot 0 = auto-updated __repo_map__)
        self.resident_open_flag: bool = False
        self.resident_order: List[str] = []
        self.resident_files: Dict[str, str] = {}
        self.resident_inline_order: List[str] = []
        self.resident_inline_files: Dict[str, str] = {}
        self.resident_min_slot_chars: int = 1024  # Engine Law #5 (~256 tokens): avoid newline-void micro-slots
        self.resident_system_text: str = DEFAULT_RESIDENT_SYSTEM
        self.resident_slack_tokens: int = 256
        self.resident_repo_tokens: int = 0
        self.resident_hash: str = ""
        self.resident_compactions: int = 0
        self.resident_dir_sync: Optional[ResidentDirectorySync] = None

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

        # Ensure at least 1 resident slot exists even on tiny test repos
        if not self.resident_order and self.resident_inline_order:
            fid = self.resident_inline_order.pop(0)
            self.resident_order.append(fid)
            self.resident_files[fid] = self.resident_inline_files.pop(fid)

        all_map, all_order = self._all_resident_files()
        # Engine Law #7 (Single-File Guard): skip redundant Slot-0 __repo_map__ when <= 1 file is mounted!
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

        # Fast-path: check if every created/deleted/modified file is strictly inline-small (< min_slot_chars)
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

        # Apply inline-small updates in 0 ms (Law #5)!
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

        # Inline-small only changes -> refresh Slot-0 __repo_map__ or zero-ms inline update!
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
            # Automatic transparent L1 compaction: re-open all live files with fresh slack!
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

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                with state.lock:
                    w = state.engine.world
                    whash = state.client.writer_hash()
                    self._send(200, {
                        "ok": True,
                        "service": "kvlink-server",
                        "version": "0.3",
                        "model": state.client.ready_info["model"],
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
                        "config": state.cfg.to_dict(),
                    })
                return
            if self.path == "/v1/models":
                now = int(time.time())
                self._send(200, {
                    "object": "list",
                    "data": [
                        {"id": "kvlink-resident", "object": "model", "created": now, "owned_by": "kvlink"},
                        {"id": "kvlink-ecs", "object": "model", "created": now, "owned_by": "kvlink"},
                    ],
                })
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

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as e:
                self._send(400, {"ok": False, "error": f"invalid JSON: {e}"})
                return

            try:
                with state.lock:
                    w = state.engine.world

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
                        res = state.client.resident_step(
                            binder_text=state.render_resident_inline_tail() + str(body.get("binder_text", "")),
                            prompt_text=prompt_formatted,
                            lora_path=str(body.get("lora_path", "")),
                            lora_scale=float(body.get("lora_scale", 1.0)),
                            max_new=max_new,
                            temp=float(body.get("temp", state.cfg.temp)),
                            top_p=float(body.get("top_p", state.cfg.top_p)),
                            top_k=int(body.get("top_k", state.cfg.top_k)),
                            presence_penalty=float(body.get("presence_penalty", state.cfg.presence_penalty)),
                            seed=int(body.get("seed", state.cfg.seed)),
                            capture_raw_output=bool(body.get("capture_raw_output", state.cfg.capture_raw_output)),
                            loop_breaker_mode=str(body.get("loop_breaker_mode", "off")),
                        )
                        state.resident_hash = str(res.get("resident_hash", state.resident_hash))
                        self._send(200, {"ok": True, "result": res})
                        return

                    # ---- OpenAI-Compatible /v1/chat/completions Shim ----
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
                        lora_path = str(body.get("lora_path", ""))
                        temp = float(body.get("temperature", state.cfg.temp))
                        top_p = float(body.get("top_p", state.cfg.top_p))
                        top_k = int(body.get("top_k", state.cfg.top_k))
                        pres_pen = float(body.get("presence_penalty", state.cfg.presence_penalty))
                        seed = int(body.get("seed", state.cfg.seed))
                        lb_mode = str(body.get("loop_breaker_mode", "off"))

                        # Format S2 short conversation turns cleanly
                        conv_parts: List[str] = []
                        for m in messages:
                            role = str(m.get("role", "user"))
                            content = str(m.get("content", ""))
                            if role == "system":
                                conv_parts.append(f"[SESSION_NOTE]\n{content}\n")
                            elif role == "assistant":
                                conv_parts.append(f"<|im_end|>\n<|im_start|>assistant\n{content}")
                            else:
                                conv_parts.append(f"<|im_end|>\n<|im_start|>user\n{content}")

                        use_resident = (req_model == "kvlink-resident") or (state.resident_open_flag and req_model != "kvlink-ecs")
                        if use_resident and state.resident_open_flag:
                            dir_sync_info = None
                            if state.resident_dir_sync is not None and bool(body.get("auto_sync_dir", True)):
                                dir_sync_info = state.sync_resident_dir()
                            tail_prompt = "\n".join(conv_parts) + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
                            res = state.client.resident_step(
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
                                "resident_hash": res["resident_hash"],
                                "idx_hits": res.get("idx_hits"),
                                "dir_sync": dir_sync_info,
                            }
                        else:
                            last_user = "\n".join(
                                f"[{m.get('role', 'user')}]: {m.get('content', '')}" for m in messages
                            )
                            tick_res = state.engine.tick(
                                question=last_user,
                                active_fold_id=body.get("fold_id"),
                                use_back_binder=state.cfg.use_back_binder,
                                use_stale_flags=state.cfg.use_stale_flags,
                                use_ledger_ruled_out=state.cfg.use_ledger_ruled_out,
                                use_seq_cp_pool=state.cfg.use_seq_cp_pool,
                                use_nvme_kvb_cache=state.cfg.use_nvme_kvb_cache,
                                use_token_pager=state.cfg.use_token_pager,
                                token_budget=state.cfg.token_budget,
                                min_brick_tokens=state.cfg.min_brick_tokens,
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
                            res = tick_res["think"]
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
                                "writer_hash": res["writer_hash"],
                            }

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
                            use_nvme_kvb_cache=bool(body.get("use_nvme_kvb_cache", state.cfg.use_nvme_kvb_cache)),
                            use_token_pager=bool(body.get("use_token_pager", state.cfg.use_token_pager)),
                            token_budget=int(body.get("token_budget", state.cfg.token_budget)),
                            min_brick_tokens=int(body.get("min_brick_tokens", state.cfg.min_brick_tokens)),
                            lora_path=str(body.get("lora_path", "")),
                            max_new=max_new,
                            temp=float(body.get("temp", state.cfg.temp)),
                            top_p=float(body.get("top_p", state.cfg.top_p)),
                            top_k=int(body.get("top_k", state.cfg.top_k)),
                            presence_penalty=float(body.get("presence_penalty", state.cfg.presence_penalty)),
                            seed=int(body.get("seed", state.cfg.seed)),
                            capture_raw_output=bool(body.get("capture_raw_output", state.cfg.capture_raw_output)),
                            loop_breaker_mode=str(body.get("loop_breaker_mode", "off")),
                        )
                        self._send(200, {"ok": True, "result": res})
                        return

                self._send(404, {"ok": False, "error": f"unknown POST path: {self.path}"})
            except Exception as e:
                self._send(500, {"ok": False, "error": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="KVLink v0.3 Stateful HTTP & OpenAI-Compatible Workspace Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--n-ctx", type=int, default=131072)
    ap.add_argument("--writer-ctx", type=int, default=32768)
    ap.add_argument("--token-budget", type=int, default=32768)
    args = ap.parse_args()

    cfg = EngineConfig(
        name="kvlink_http_v03",
        mode="kvlink_ecs",
        use_back_binder=True,
        use_stale_flags=True,
        use_ledger_ruled_out=True,
        use_salsa_early_cutoff=True,
        use_seq_cp_pool=True,
        use_nvme_kvb_cache=True,
        use_token_pager=False,
        token_budget=args.token_budget,
        min_brick_tokens=256,
        max_new=HARD_MIN_MAX_NEW,
    )
    client = KVLinkDaemonClient(gpu_id=args.gpu, n_ctx=args.n_ctx, writer_ctx=args.writer_ctx)
    state = KVLinkServerState(client, cfg, DEFAULT_SYSTEM_PROMPT)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[kvlink-server v0.3] Listening on http://{args.host}:{args.port} (GPU {args.gpu}, hard_min_max_new={HARD_MIN_MAX_NEW})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
