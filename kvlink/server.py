#!/usr/bin/env python3
"""KVLink v0.2 Stateful HTTP Workspace Server (stdlib-only, zero external dependencies).

Exposes the Split-Plane Relational Attention Database & ECS World Kernel over HTTP JSON:
  GET  /health
  GET  /kvlink/workspace/state
  POST /kvlink/workspace/upsert       {id, table, title, content, pinned?, heat?}
  POST /kvlink/workspace/link         {src, rel, dst, note?}
  POST /kvlink/workspace/fold         {id, goal, members[]}
  POST /kvlink/workspace/ledger       {done?, ruled_out?, future_plans?}
  POST /kvlink/workspace/preload_lora {lora_path}
  POST /kvlink/session/step           {question, fold_id?, lora_path?, max_new>=65536, ...}

Thread-safe single-writer serialization over the underlying Dual-Context kvlink-daemon
(writer_ctx base-only + reader_ctx seq_cp warm pool + query-side LoRA hot-swap).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient, KVLinkEngine, TableKind

DEFAULT_SYSTEM_PROMPT = (
    "You are an engineering assistant running on the KVLink Split-Plane Workspace Engine. "
    "Mounted [T1_REFERENCE], [T2_LIVE_CODE], [T3_WORKING_MEM], and [T4_TRAJECTORY] tables "
    "hold the live authoritative state; check LIVE LINKAGE BINDER for [STALE] conflict flags "
    "and [RULED_OUT_DEAD_ENDS]."
)


class KVLinkServerState:
    def __init__(self, client: KVLinkDaemonClient, cfg: EngineConfig, system_prompt: str) -> None:
        self.client = client
        self.cfg = cfg
        self.engine = KVLinkEngine(client, system_prompt)
        self.lock = threading.Lock()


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
                        "version": "0.2",
                        "model": state.client.ready_info["model"],
                        "hard_min_max_new": HARD_MIN_MAX_NEW,
                        "rev": w.rev,
                        "entities": len(w.entities),
                        "edges": len(w.edges),
                        "folds": list(w.folds.keys()),
                        "early_cutoffs": w.early_cutoffs,
                        "schema_rebuilds": w.schema_rebuilds,
                        "writer_hash": whash,
                        "config": state.cfg.to_dict(),
                    })
                return
            if self.path == "/kvlink/workspace/state":
                with state.lock:
                    w = state.engine.world
                    self._send(200, {
                        "ok": True,
                        "rev": w.rev,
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
                        )
                        self._send(200, {"ok": True, "result": res})
                        return

                self._send(404, {"ok": False, "error": f"unknown POST path: {self.path}"})
            except Exception as e:
                self._send(500, {"ok": False, "error": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="KVLink v0.2 Stateful HTTP Workspace Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--n-ctx", type=int, default=131072)
    ap.add_argument("--writer-ctx", type=int, default=32768)
    ap.add_argument("--token-budget", type=int, default=32768)
    args = ap.parse_args()

    cfg = EngineConfig(
        name="kvlink_http_v02",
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
    print(f"[kvlink-server] Listening on http://{args.host}:{args.port} (GPU {args.gpu}, hard_min_max_new={HARD_MIN_MAX_NEW})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
