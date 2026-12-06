#!/usr/bin/env python3
"""End-to-end live GPU 1 smoke test for KVLink v0.2 Stateful HTTP Workspace Server."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = 18095
BASE = f"http://127.0.0.1:{PORT}"
LORA_DPO_NOMOE = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
OUT_JSON = Path("/mnt/work/AI/KVLink/experiments/results/stage5a_http_server_smoke.json")


def http_get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "/mnt/work/AI/KVLink/kvlink/server.py", "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for /health
        health = None
        for _ in range(60):
            try:
                health = http_get("/health")
                if health.get("ok"):
                    break
            except Exception:
                time.sleep(0.5)
        assert health and health.get("ok"), "kvlink-server failed to come up"
        print("Server healthy:", health["service"], health["version"], "hard_min=", health["hard_min_max_new"], flush=True)

        # 1. Preload query-side skeptic LoRA
        pl = http_post("/kvlink/workspace/preload_lora", {"lora_path": LORA_DPO_NOMOE})
        print("Preloaded LoRA:", pl, flush=True)

        # 2. Upsert 2 real HQ reference modules (>=256t -> .kvb) + hot live spec/code (<256t -> S2 inline tail!)
        for eid, title, p in [
            ("ref:slot_broker", "hq/slot_broker.py", Path("/mnt/work/AI/hq/scripts/slot_broker.py")),
            ("ref:watchdog", "hq/overnight_watchdog.py", Path("/mnt/work/AI/hq/scripts/overnight_watchdog.py")),
        ]:
            http_post("/kvlink/workspace/upsert", {"id": eid, "table": "T1_REFERENCE", "title": title, "content": p.read_text(), "pinned": True})

        http_post("/kvlink/workspace/upsert", {
            "id": "spec:http_test", "table": "T1_REFERENCE", "title": "docs/spec.md", "pinned": True,
            "content": "# Spec\n- R1: WORKER_POOL_LIMIT = 48\n- R2: TOKEN_FLOOR = 65536\n",
        })
        http_post("/kvlink/workspace/upsert", {
            "id": "code:worker.py", "table": "T2_LIVE_CODE", "title": "app/worker.py", "pinned": True,
            "content": "WORKER_POOL_LIMIT = 32\nTOKEN_FLOOR = 65536\n",
        })
        http_post("/kvlink/workspace/link", {"src": "code:worker.py", "rel": "must_match", "dst": "spec:http_test", "note": "R1/R2"})
        http_post("/kvlink/workspace/fold", {"id": "fold:http", "goal": "Verify R1/R2 compliance", "members": ["spec:http_test", "code:worker.py"]})

        # 3. Step 1 (Base model — cold seq0 compose)
        q = 'Return ONLY JSON after </think>: {"conflict": "YES"|"NO", "spec_limit": <int>, "code_limit": <int>, "token_floor": <int>}'
        s1 = http_post("/kvlink/session/step", {"question": q, "fold_id": "fold:http", "max_new": 65536})
        st1 = s1["result"]["step"]
        print(f"Step 1 (base): seq_cp_hit={st1['seq_cp_hit']} asm={st1['asm_ms']:.1f}ms ttft={st1['ttft_ms']:.1f}ms gen={st1['gen_tokens']} ans={st1['final_ans']!r}", flush=True)

        # 4. Mutate code:worker.py to 48 (fix conflict! <256t -> S2 inline tail -> 100% seq_cp CACHE HIT on seq 0!!)
        http_post("/kvlink/workspace/upsert", {
            "id": "code:worker.py", "table": "T2_LIVE_CODE", "title": "app/worker.py", "pinned": True,
            "content": "WORKER_POOL_LIMIT = 48\nTOKEN_FLOOR = 65536\n",
        })

        # 5. Step 2 (Skeptic LoRA hot-swap over EXACT SAME seq 0 warm pool -> seq_cp_hit MUST be True & writer_hash bit-exact!)
        s2 = http_post("/kvlink/session/step", {"question": q, "fold_id": "fold:http", "lora_path": LORA_DPO_NOMOE, "max_new": 65536})
        st2 = s2["result"]["step"]
        print(f"Step 2 (LoRA): seq_cp_hit={st2['seq_cp_hit']} compose={st2['compose_ms']:.1f}ms seq_cp={st2['seq_cp_ms']:.1f}ms ttft={st2['ttft_ms']:.1f}ms gen={st2['gen_tokens']} ans={st2['final_ans']!r}", flush=True)

        gate1_ok = (st1["writer_hash"] == st2["writer_hash"])
        seq_cp_ok = bool(st2["seq_cp_hit"]) and float(st2["compose_ms"]) == 0.0
        receipt = {
            "ok": True,
            "gate1_writer_hash_bit_exact": gate1_ok,
            "writer_hash_step1": st1["writer_hash"],
            "writer_hash_step2": st2["writer_hash"],
            "step2_seq_cp_cache_hit": seq_cp_ok,
            "step1": {k: st1[k] for k in ["asm_ms", "compose_ms", "seq_cp_ms", "seq_cp_hit", "ttft_ms", "gen_tokens", "closed_think", "final_ans"]},
            "step2": {k: st2[k] for k in ["asm_ms", "compose_ms", "seq_cp_ms", "seq_cp_hit", "ttft_ms", "gen_tokens", "closed_think", "final_ans"]},
            "preload_lora_ms": pl["load_ms"],
        }
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        print("\n=== HTTP SERVER SMOKE RECEIPT ===", json.dumps(receipt, indent=2), flush=True)
        assert gate1_ok and seq_cp_ok, "Gate1 or seq_cp cache hit check failed!"
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()
