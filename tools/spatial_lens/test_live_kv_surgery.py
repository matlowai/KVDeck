#!/usr/bin/env python3
"""
Live GPU 0 End-to-End KV Surgery Verification Suite (Spatial Lens -> Helios :8010 WARMIND-Qwen4):
Tests ALL 4 real-world behaviors Dylan asked us to prove:
  1. Baseline GPU mount + real Helios Prometheus KV Page & STATE_ROWS Snapshot telemetry + nvidia-smi MiB.
  2. Real Mid-Bus Injection: inject `scripts/slot_broker.py` + `custom/mid_bus_canary.py`
     (`ORBITAL_SECRET_CODE = "BLACKFORGE-9941-COBALT"`) right between Slot 1 (`expressions.py`) and
     downstream bricks (`aggregates.py`, `query.py`), then verify real WARMIND reads BEFORE, MIDDLE, and AFTER!
  3. Real GPU Eviction (`/api/kv/evict` -> Helios `POST /v1/kv/evict`) + External-Evict Auto-Recovery:
     - Evict the mid-bus canary brick, measure exact GPU page/snapshot/nvidia-smi deltas,
     - Externally evict `sl_b0_map_*` (reproducing Turn 5's exact bug!) and verify transparent auto-recovery,
     - Ask WARMIND for `ORBITAL_SECRET_CODE` AFTER eviction -> verify ZERO stale ghost leakage!
  4. Lossless Vault Recall (`Turn 3: PG-WINDOW-003 / DYLAN-SPEC-7742`):
     - Recall `turn_03` onto the live Bus and verify verbatim recall on GPU 0!
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8765"
HELIOS = "http://127.0.0.1:8010"


def get_json(url: str, timeout: int = 15) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gpu0_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def live_chat(msg: str, bricks: list[dict], timeout: int = 240) -> dict:
    req = urllib.request.Request(
        f"{BASE}/api/chat",
        data=json.dumps({
            "message": msg,
            "active_bricks": bricks,
            "active_history": [],
            "enable_tools": False,
            "sandbox_mode": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    mount_ev = {}
    done_ev = {}
    ans_parts = []
    think_parts = []
    errors = []
    ent_vals = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ev = "message"
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("event:"):
                ev = s[6:].strip()
            elif s.startswith("data:"):
                d = json.loads(s[5:].strip())
                if ev == "mount":
                    mount_ev = d
                elif ev == "content":
                    ans_parts.append(d["delta"])
                elif ev == "think":
                    think_parts.append(d["delta"])
                elif ev == "entropy":
                    ent_vals.append(d["h20"])
                elif ev == "error":
                    errors.append(d["error"])
                elif ev == "done":
                    done_ev = d
    return {
        "mount": mount_ev,
        "done": done_ev,
        "answer": "".join(ans_parts).strip(),
        "think_chars": len("".join(think_parts)),
        "mean_h20": round(sum(ent_vals) / len(ent_vals), 3) if ent_vals else 0.0,
        "errors": errors,
    }


def main() -> None:
    print("=== LIVE GPU 0 KV SURGERY & VRAM VERIFICATION ===", flush=True)
    h = get_json(f"{BASE}/api/health")
    assert h["live"], f"Helios offline: {h}"
    gm0 = h["gpu_metrics"]
    vram0 = gpu0_vram_mib()
    print(
        f"[0] Helios LIVE: {h['model_id']} | nvidia-smi GPU0={vram0} MiB | "
        f"active_slots={gm0.get('flare_active_requests')}/{gm0.get('flare_active_requests',0)+gm0.get('flare_free_request_slots',0)} | "
        f"cached_kv_pages={gm0.get('flare_cached_kv_pages')}/{gm0.get('flare_total_kv_pages')} | "
        f"free_snapshots={gm0.get('flare_free_snapshots')}/{gm0.get('flare_snapshot_capacity')}",
        flush=True,
    )

    b0_text = "### MOUNTED REPOSITORY INDEX (django/django · KVLink Warm Anchor >= 512t)\n" + (
        "# Structural symbol index anchor line keeping downstream bricks on the steady-state manifold.\n" * 45
    )
    b0 = {"id": "b0_map", "name": "Brick 0", "file": "django/db/models/__repo_map__", "table": "T0", "state": "mounted", "rev": 1, "tokens": 640, "content": b0_text}
    b_expr = {
        "id": "expressions", "name": "expressions.py", "file": "django/db/models/expressions.py",
        "table": "T1", "state": "mounted", "rev": 1, "tokens": 384,
        "content": (
            "EXPR_ANCHOR_TAG = 'WINDOW_BASE_V1'\n\n"
            "class BaseExpression:\n"
            "    is_summary = False\n"
            "    filterable = True\n"
            "    window_compatible = False\n\n"
            "    @property\n"
            "    def contains_aggregate(self):\n"
            "        return any(expr and expr.contains_aggregate for expr in self.get_source_expressions())\n\n"
            "    @property\n"
            "    def contains_over_clause(self):\n"
            "        return any(expr and expr.contains_over_clause for expr in self.get_source_expressions())\n\n"
            "    def resolve_expression(self, query=None, allow_joins=True, reuse=None, summarize=False, for_save=False):\n"
            "        c = self.copy()\n"
            "        c.is_summary = summarize\n"
            "        c.set_source_expressions([e.resolve_expression(query, allow_joins, reuse, summarize, for_save) if e else None for e in c.get_source_expressions()])\n"
            "        return c\n\n"
            "class Window(BaseExpression):\n"
            "    contains_over_clause = True\n"
            "    window_compatible = False\n\n"
            "    def __init__(self, expression, partition_by=None, order_by=None, frame=None, output_field=None):\n"
            "        self.source_expression = expression\n"
            "        self.partition_by = partition_by\n"
            "        self.order_by = order_by\n"
            "        self.frame = frame\n"
            "        super().__init__(output_field=output_field)\n"
        ),
    }
    b_agg = {"id": "aggregates", "name": "aggregates.py", "file": "django/db/models/aggregates.py", "table": "T1", "state": "mounted", "rev": 1, "tokens": 256, "content": "class Aggregate:\n    contains_aggregate = True\n    window_compatible = True\n"}
    b_query = {
        "id": "query", "name": "query.py", "file": "django/db/models/sql/query.py",
        "table": "T2", "state": "hot", "rev": 3, "tokens": 384,
        "content": (
            "QUERY_ENGINE_CODENAME = 'BLACKFORGE_ORM_V3'\n"
            "MAX_SUBQUERY_DEPTH = 16\n\n"
            "class Query:\n"
            "    def get_aggregation(self, using, aggregate_exprs):\n"
            "        existing_annotations = [\n"
            "            annotation for alias, annotation in self.annotations.items() if alias not in aggregate_exprs\n"
            "        ]\n"
            "        has_existing_aggregation = any(\n"
            "            getattr(annotation, 'contains_aggregate', True) or getattr(annotation, 'contains_over_clause', False)\n"
            "            for annotation in existing_annotations\n"
            "        )\n"
            "        if has_existing_aggregation or self.distinct or self.combinator or self.is_sliced:\n"
            "            return self._materialize_inner_subquery(using, aggregate_exprs)\n"
            "        return self._run_flat_aggregation(using, aggregate_exprs)\n\n"
            "    def _materialize_inner_subquery(self, using, aggregate_exprs):\n"
            "        inner_query = self.clone()\n"
            "        inner_query.subquery = True\n"
            "        outer_query = AggregateQuery(self.model, inner_query)\n"
            "        return outer_query.get_compiler(using).execute_sql(SINGLE)\n"
        ),
    }

    # Read REAL workspace file `scripts/slot_broker.py` via our bridge API!
    sb_file = get_json(f"{BASE}/api/file?path=scripts/slot_broker.py")
    b_slotbroker = {
        "id": "inj_slotbroker",
        "name": "slot_broker.py",
        "file": sb_file["path"],
        "table": "T1",
        "state": "mounted",
        "rev": 1,
        "tokens": sb_file["est_tokens"],
        "content": sb_file["content"],
    }
    b_canary = {
        "id": "inj_mid_canary",
        "name": "mid_bus_canary.py",
        "file": "custom/mid_bus_canary.py",
        "table": "T1",
        "state": "mounted",
        "rev": 1,
        "tokens": 128,
        "content": (
            "# MID-BUS INJECTION CANARY\n"
            "ORBITAL_SECRET_CODE = 'BLACKFORGE-9941-COBALT'\n"
            "LAUNCH_WINDOW_PROTOCOL = 'SPLIT-PLANE-ALPHA'\n"
        ),
    }
    b_turn3 = {
        "id": "turn_03",
        "name": "Turn 3: SQL Spec",
        "file": "vault/episodes/turn_03_sql_constraint.kvb",
        "table": "T4",
        "state": "mounted",
        "rev": 1,
        "tokens": 192,
        "content": "Constraint ID: PG-WINDOW-003\nApproval Signature: DYLAN-SPEC-7742\nRule: Force inner subquery when contains_over_clause is True.\n",
    }

    # --- TEST 1: Baseline sync + measure real GPU pages ---
    print("\n--- TEST 1: Baseline 4-Brick Sync (No Canary, No slot_broker) ---", flush=True)
    sync1 = post_json(f"{BASE}/api/kv/sync", {"active_bricks": [b0, b_expr, b_agg, b_query]})
    gm1 = sync1["gpu_metrics"]
    print(
        f"  Mount={sync1['compose_ms']:.2f}ms | extract={sync1['extract_total_ms']:.1f}ms | "
        f"mounted_tokens={sync1['total_tokens']} ({sync1['total_tokens']//64} pages) | "
        f"free_snapshots={gm1.get('flare_free_snapshots')} | cached_checkpoints={gm1.get('flare_cached_checkpoints')} | "
        f"nvidia-smi={gpu0_vram_mib()} MiB",
        flush=True,
    )

    # --- TEST 2: MID-BUS INJECTION (Real `slot_broker.py` + `mid_bus_canary.py` wedged between Slot 1 & Slot 4!) ---
    print("\n--- TEST 2: Mid-Bus Injection (Insert mid_bus_canary.py + REAL scripts/slot_broker.py into Slots #2 & #3!) ---", flush=True)
    mid_bus = [b0, b_expr, b_canary, b_slotbroker, b_agg, b_query]
    res2 = live_chat(
        "Answer concisely in 4 short bullet points from the exact mounted bricks:\n"
        "1. What is EXPR_ANCHOR_TAG in expressions.py (Slot 1, BEFORE injection)?\n"
        "2. What is ORBITAL_SECRET_CODE in custom/mid_bus_canary.py (Slot 2, INJECTED MIDDLE)?\n"
        "3. What is RAM_FLOOR_GB in scripts/slot_broker.py (Slot 3, REAL FILE INJECTED MIDDLE)?\n"
        "4. What is QUERY_ENGINE_CODENAME in query.py (Slot 5, AFTER injection — relocated by GPU RoPE)?",
        mid_bus,
    )
    print(f"  Errors: {res2['errors']}", flush=True)
    print(f"  Mount={res2['mount'].get('compose_ms',0):.2f}ms | total_tokens={res2['mount'].get('total_tokens')} | TTFT={res2['done'].get('ttft_ms')}ms | decode={res2['done'].get('decode_tps')} tok/s | H20={res2['mean_h20']}", flush=True)
    print(f"  WARMIND ANSWER:\n{res2['answer']}\n", flush=True)
    ok_before = "WINDOW_BASE_V1" in res2["answer"]
    ok_mid1 = "BLACKFORGE-9941-COBALT" in res2["answer"]
    ok_mid2 = "14" in res2["answer"]
    ok_after = "BLACKFORGE_ORM_V3" in res2["answer"]
    print(f"  VERDICT Test 2: BEFORE={ok_before} | MID_CANARY={ok_mid1} | MID_REAL_FILE={ok_mid2} | AFTER_ROPE_SHIFT={ok_after}", flush=True)

    # --- TEST 3: REAL GPU EVICTION + EXTERNAL-EVICT AUTO-RECOVERY + ZERO GHOST CHECK ---
    print("\n--- TEST 3: Real GPU /v1/kv/evict + Turn-5 Bug Auto-Recovery + Zero-Ghost Verification ---", flush=True)
    ev_canary = post_json(f"{BASE}/api/kv/evict", {"brick_id": "inj_mid_canary"})
    ev_sb = post_json(f"{BASE}/api/kv/evict", {"brick_id": "inj_slotbroker"})
    print(
        f"  Evicted canary: evicted={ev_canary['evicted']} remaining={ev_canary['remaining']} "
        f"Δfree_snapshots={ev_canary['delta_free_snapshots']:+d} Δcached_checkpoints={ev_canary['delta_cached_checkpoints']:+d} "
        f"Δcached_kv_pages={ev_canary['delta_cached_kv_pages']:+d}",
        flush=True,
    )
    print(
        f"  Evicted slot_broker: evicted={ev_sb['evicted']} remaining={ev_sb['remaining']} "
        f"Δfree_snapshots={ev_sb['delta_free_snapshots']:+d} Δcached_checkpoints={ev_sb['delta_cached_checkpoints']:+d} "
        f"Δcached_kv_pages={ev_sb['delta_cached_kv_pages']:+d} | nvidia-smi={gpu0_vram_mib()} MiB",
        flush=True,
    )

    # Deliberately simulate Turn 5's exact external eviction of b0_map directly on Helios!
    ext_ev = post_json(f"{HELIOS}/v1/kv/evict", {"prefix": "sl_b0_map_"})
    print(f"  Simulated external Helios evict of b0_map (reproducing Turn 5 bug): {ext_ev}", flush=True)

    # Now talk with [b0, b_expr, b_agg, b_query] (canary EVICTED, b0 externally evicted!)
    res3 = live_chat(
        "Check your currently mounted KV bricks ONLY: is ORBITAL_SECRET_CODE present anywhere in your mounted context? "
        "And is DYLAN-SPEC-7742 present? Reply YES or NO for each with one short sentence.",
        [b0, b_expr, b_agg, b_query],
    )
    print(f"  Auto-recovery Errors (must be empty!): {res3['errors']}", flush=True)
    print(f"  Mount={res3['mount'].get('compose_ms',0):.2f}ms | total_tokens={res3['mount'].get('total_tokens')} | TTFT={res3['done'].get('ttft_ms')}ms", flush=True)
    print(f"  WARMIND ANSWER:\n{res3['answer']}\n", flush=True)
    no_ghost_canary = ("BLACKFORGE-9941-COBALT" not in res3["answer"]) and (len(res3["errors"]) == 0)
    print(f"  VERDICT Test 3: AUTO_RECOVERY_OK={len(res3['errors'])==0} | ZERO_GHOST_AFTER_EVICT={no_ghost_canary}", flush=True)

    # --- TEST 4: LOSSLESS VAULT RECALL (`Turn 3: PG-WINDOW-003 / DYLAN-SPEC-7742`) ---
    print("\n--- TEST 4: Lossless Vault Recall (Mount Turn 3 brick into middle Slot #2 & ask for Approval Signature) ---", flush=True)
    res4 = live_chat(
        "What is the Constraint ID and Approval Signature in the newly recalled Turn 3 brick?",
        [b0, b_expr, b_turn3, b_agg, b_query],
    )
    print(f"  Errors: {res4['errors']}", flush=True)
    print(f"  Mount={res4['mount'].get('compose_ms',0):.2f}ms | total_tokens={res4['mount'].get('total_tokens')} | TTFT={res4['done'].get('ttft_ms')}ms", flush=True)
    print(f"  WARMIND ANSWER:\n{res4['answer']}\n", flush=True)
    ok_recall = ("PG-WINDOW-003" in res4["answer"]) and ("DYLAN-SPEC-7742" in res4["answer"])
    print(f"  VERDICT Test 4: LOSSLESS_RECALL_OK={ok_recall}", flush=True)

    all_ok = ok_before and ok_mid1 and ok_mid2 and ok_after and no_ghost_canary and ok_recall
    print(f"\n=== OVERALL LIVE GPU 0 KV SURGERY SUITE: {'ALL 4/4 PASSED!' if all_ok else 'CHECK DETAILS ABOVE'} ===", flush=True)
    assert all_ok, "One or more live GPU KV surgery assertions failed!"


if __name__ == "__main__":
    main()
