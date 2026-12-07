#!/usr/bin/env python3
"""
100% Real Blackwell GPU 0 End-to-End Verification for KVLink Spatial Lens:
  1. GET  /api/gpu_vram_map  — real nvidia-smi + resident weights + 109,888 FP8 KV pages
  2. POST /api/kv/sync       — real multi-page Squirrels brick + surgical paragraph excision
  3. POST /api/compare_live  — real GPU 0 Old Append-Only vs New KVLink Eviction proof
  4. POST /api/fanout        — real concurrent shared-prefix fan-out SSE on live Helios :8010
"""

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8765"

SQUIRREL_TEXT = """### CHAT TOPIC BRICK: BACKYARD SQUIRRELS TANGENT (REAL MULTI-PAGE GPU KV BRICK)
# Section 1 — Pole Baffle Engineering (Eastern Gray Squirrel Raid Analysis)
User: Before we jump back to Django, an eastern gray squirrel just defeated our cedar bird feeder again by leaping 8 feet off the maple branch. What pole baffle actually stops them?
Assistant: Use a smooth galvanized steel torpedo baffle with an exact pole baffle diameter of 18 inches (BAFFLE_DIAMETER_INCHES = 18), mounted at least 5 feet off the ground and 10 feet away from any jump-off branch. Smaller 12-inch plastic domes fail because adult gray squirrels hook their hind claws over the rim and pivot upside down.

# Section 2 — Cayenne Pepper Birdseed Additive Formula
User: Does hot pepper really deter squirrels without bothering cardinals or chickadees?
Assistant: Yes — birds lack mammalian TRPV1 capsaicin receptors, so hot pepper tastes completely neutral to finches and cardinals while stopping squirrels cold. Mix exactly 2 tablespoons of pure cayenne pepper powder (BIRDSEED_ADDITIVE = "cayenne pepper") into every 5-pound batch of black oil sunflower seed, coated lightly with 1 teaspoon of safflower oil so the spice binds to the shells instead of blowing away.

# Section 3 — East Rain Gutter Walnut Hoard Audit
User: We also heard rattling above the porch downspout during Tuesday's rainstorm.
Assistant: Eastern gray squirrels cache autumn mast in warm sheltered troughs. In your inspection log you pulled exactly 47 black walnuts (GUTTER_WALNUT_COUNT = 47) out of the east rain gutter elbow, along with two pinecone cores and a brass garden hose washer. Installing 1/4-inch stainless hardware-cloth gutter guards blocks future caching.

# Section 4 — Motion-Activated Sprinkler Deterrent Schedule
User: What schedule should we set on the patio sprinkler valve so it only chases squirrels and not us?
Assistant: Program the infrared motion-activated sprinkler for active window 06:30 to 19:00 local time with a 12-second burst duration and a 45-second cooldown reset (SPRINKLER_WINDOW = "06:30-19:00"). Remember to disable the solenoid before overnight frost drops below 34 degrees Fahrenheit.
"""

B0_MAP = """### MOUNTED REPOSITORY INDEX (django/django · KVLink Warm-Manifold Anchor >= 512 tokens)
Every file listed below is mounted verbatim in modular GPU KV bricks that follow this anchor.
This pinned T0 Brick 0 establishes the shared structural namespace and warm attention manifold
(clearing Qwen4's L35-L39 cold-start attention-sink cliff so all downstream KVB2-FP8 bricks
relocate cleanly via 4-launch SM120 RoPE shifts at ~1.2 ms).
## django/db/models/expressions.py: class BaseExpression, Window, Coalesce
## django/db/models/aggregates.py: class Aggregate, Sum, Count
## django/db/models/sql/query.py: QUERY_ENGINE_CODENAME = "BLACKFORGE_ORM_V3", MAX_SUBQUERY_DEPTH = 16
## django/db/models/sql/compiler.py: SQL_COMPILER_TAG = "POSTGRES_WINDOW_SAFE_V2"
""" + ("# Structural anchor padding line for warm-manifold threshold >= 512 tokens.\n" * 18)

QUERY_BRICK = {
    "id": "query",
    "name": "query.py",
    "file": "django/db/models/sql/query.py",
    "table": "T2",
    "state": "hot",
    "rev": 3,
    "force_gpu": True,
    "content": 'QUERY_ENGINE_CODENAME = "BLACKFORGE_ORM_V3"\nMAX_SUBQUERY_DEPTH = 16\nclass Query:\n    def get_aggregation(self, using, aggregate_exprs):\n        return self._materialize_inner_subquery(using, aggregate_exprs)\n',
}

COMPILER_BRICK = {
    "id": "compiler",
    "name": "compiler.py",
    "file": "django/db/models/sql/compiler.py",
    "table": "T1",
    "state": "mounted",
    "rev": 1,
    "force_gpu": True,
    "content": 'SQL_COMPILER_TAG = "POSTGRES_WINDOW_SAFE_V2"\nclass SQLCompiler:\n    def as_sql(self):\n        return "SELECT * FROM (SELECT ... OVER (...)) subquery"\n',
}

SQUIRREL_BRICK = {
    "id": "squirrels",
    "name": "Squirrels Tangent",
    "file": "chat/topics/squirrels_tangent.kvb",
    "table": "T4",
    "state": "mounted",
    "rev": 1,
    "force_gpu": True,
    "content": SQUIRREL_TEXT,
}

BASE_BRICKS = [
    {"id": "b0_map", "name": "Brick 0", "file": "django/db/models/__repo_map__", "table": "T0", "state": "mounted", "rev": 4, "content": B0_MAP},
    QUERY_BRICK,
]


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    print("=== TEST 1: GET /api/gpu_vram_map (Live Blackwell GPU 0 Hardware Map) ===")
    vmap = get_json("/api/gpu_vram_map")
    print(f"GPU: {vmap['gpu']} | weights={vmap['weights_resident_mib']} MiB | engram_ram={vmap['engram_ram_mib']} MiB | kv_arena={vmap['kv_arena_mib']} MiB ({vmap['total_kv_pages']} pages, {vmap['free_kv_pages']} free) | snapshots={vmap['free_snapshots']}/{vmap['snapshot_capacity']}")
    assert vmap["total_kv_pages"] == 109888, f"Expected 109888 KV pages, got {vmap['total_kv_pages']}"
    assert vmap["weights_resident_mib"] > 18000, f"Unexpected resident weights: {vmap['weights_resident_mib']}"
    print("PASS TEST 1\n")

    print("=== TEST 2: Multi-Page Squirrels Mount + Surgical Paragraph Excision on GPU 0 ===")
    sync_full = post_json("/api/kv/sync", {"active_bricks": BASE_BRICKS + [SQUIRREL_BRICK]})
    sq_meta_full = next(m for m in sync_full["brick_meta"] if m["id"] == "squirrels")
    print(f"Full squirrels mounted: {sq_meta_full['tokens']}t -> GPU Pages P{sq_meta_full['page_start']}..P{sq_meta_full['page_end']-1} ({sq_meta_full['pages']} x 64t pages), compose={sync_full['compose_ms']:.2f} ms")
    assert sq_meta_full["pages"] >= 5, f"Expected multi-page squirrels brick (>=5 pages), got {sq_meta_full['pages']}"

    # Surgically excise Section 1 & Section 2 (baffle + cayenne), keeping Section 3 (47 walnuts) & Section 4
    cut_start = SQUIRREL_TEXT.index("# Section 1")
    cut_end = SQUIRREL_TEXT.index("# Section 3")
    excised_text = SQUIRREL_TEXT[:cut_start] + SQUIRREL_TEXT[cut_end:]
    sq_excised = {**SQUIRREL_BRICK, "rev": 2, "content": excised_text}
    sync_cut = post_json("/api/kv/sync", {"active_bricks": BASE_BRICKS + [sq_excised]})
    sq_meta_cut = next(m for m in sync_cut["brick_meta"] if m["id"] == "squirrels")
    print(f"After surgical excision: {sq_meta_cut['tokens']}t -> GPU Pages P{sq_meta_cut['page_start']}..P{sq_meta_cut['page_end']-1} ({sq_meta_cut['pages']} x 64t pages), compose={sync_cut['compose_ms']:.2f} ms")
    assert sq_meta_cut["pages"] < sq_meta_full["pages"], "Excision did not reduce GPU KV page count!"
    print("PASS TEST 2\n")

    print("=== TEST 3: POST /api/compare_live (100% Real GPU 0 Old Append-Only vs New KVLink) ===")
    cmp_res = post_json("/api/compare_live", {
        "active_bricks": BASE_BRICKS,
        "squirrel_brick": SQUIRREL_BRICK,
        "question": "Check ONLY what is in your context right now: (1) What pole baffle diameter and birdseed additive were discussed for the squirrels? (2) What is QUERY_ENGINE_CODENAME in query.py? Reply in 2 short bullets; if a fact is not in context, say NOT IN CONTEXT.",
    }, timeout=360)
    o = cmp_res["old_way"]
    n = cmp_res["new_way"]
    print(f"OLD WAY: prompt={o['prompt_tokens']}t ({o['kv_pages']} pg, {o['squirrel_pages_stuck']} squirrel pg stuck), ttft={o['ttft_ms']}ms, {o['decode_tps']} t/s, wall={o['wall_s']}s")
    print(f"  OLD ANSWER: {o['answer'][:260]!r}")
    print(f"NEW WAY: {n['tokens_before_evict']}t -> {n['tokens_after_evict']}t (-{n['pages_dropped']} pg, evicted={n['evicted_gpu_bricks']}), mount={n['compose_ms']}ms, ttft={n['ttft_ms']}ms, {n['decode_tps']} t/s, wall={n['wall_s']}s")
    print(f"  NEW ANSWER: {n['answer'][:260]!r}")
    assert n["evicted_gpu_bricks"] >= 1, f"Expected evicted_gpu_bricks >= 1, got {n['evicted_gpu_bricks']}"
    assert n["pages_dropped"] >= 5, f"Expected >= 5 pages dropped, got {n['pages_dropped']}"
    assert n["zero_squirrel_ghosts"], f"New Way leaked squirrel ghost! Answer: {n['answer']}"
    assert "BLACKFORGE_ORM_V3" in n["answer"], f"New Way missed QUERY_ENGINE_CODENAME! Answer: {n['answer']}"
    # Check VRAM map now tracks both new_way_pages and old_way_pages
    vmap2 = cmp_res["gpu_vram_map"]
    sa = vmap2["session_alloc"]
    print(f"VRAM Map session_alloc: new_way={sa['new_way_pages']} pg ({sa['new_way_tokens']}t) | old_way={sa['old_way_pages']} pg ({sa['old_way_squirrel_pages']} stuck)")
    assert sa["old_way_pages"] > sa["new_way_pages"] and sa["old_way_squirrel_pages"] >= 5
    print("PASS TEST 3\n")

    print("=== TEST 4: POST /api/fanout (Real Concurrent Shared-Prefix SSE on GPU 0) ===")
    req = urllib.request.Request(
        f"{BASE}/api/fanout",
        data=json.dumps({
            "base_bricks": [BASE_BRICKS[0]],
            "specialist_bricks": [QUERY_BRICK, COMPILER_BRICK],
            "question": "In 1 short sentence, name the main uppercase constant defined in your hot specialist brick.",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    lane_dones = []
    done_ev = None
    with urllib.request.urlopen(req, timeout=360) as resp:
        cur_ev = None
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur_ev = line[6:].strip()
            elif line.startswith("data:"):
                d = json.loads(line[5:].strip())
                if cur_ev == "lane_mount":
                    print(f"  [lane_mount] lane={d['lane']} brick={d['brick']} mount={d['compose_ms']}ms tok={d['total_tokens']}")
                elif cur_ev == "lane_done":
                    lane_dones.append(d)
                    print(f"  [lane_done]  lane={d['lane']} brick={d['brick']} {d['decode_tps']} t/s ttft={d['ttft_ms']}ms ans={d['answer'][:120]!r}")
                elif cur_ev == "done":
                    done_ev = d
    assert len(lane_dones) == 2 and done_ev and done_ev.get("ok"), f"Fanout incomplete: {lane_dones}, {done_ev}"
    print(f"PASS TEST 4 (wall={done_ev['wall_s']}s)\n")

    print("=== TEST 5: Mice -> Squirrels -> Raccoons MID-BUS SWAP to Mice -> Rabbits -> Raccoons on GPU 0 ===")
    mice_b = {
        "id": "mice", "name": "Mice Chat", "file": "chat/topics/mice_garage_chat.kvb",
        "table": "T4", "state": "mounted", "rev": 1, "force_gpu": True,
        "content": 'Adult mice squeeze through GARAGE_GAP_MM = 6 millimeters. Seal with MOUSE_SEAL_MATERIAL = "copper wool + steel mesh" and bait traps with TRAP_BAIT = "peanut butter".\n' * 3,
    }
    racc_b = {
        "id": "raccoons", "name": "Raccoons Chat", "file": "chat/topics/raccoons_compost_chat.kvb",
        "table": "T4", "state": "mounted", "rev": 1, "force_gpu": True,
        "content": 'Trail cam shows raccoons arrive at RACCOON_VISIT_HOUR = "02:15 AM". Lock compost with COMPOST_LATCH_TYPE = "dual bungee carabiners" and weight lid with TRASH_LID_WEIGHT_LB = 25 lb.\n' * 3,
    }
    rab_b = {
        "id": "rabbits", "name": "Rabbits Garden", "file": "chat/topics/rabbits_garden_chat.kvb",
        "table": "T4", "state": "mounted", "rev": 1, "force_gpu": True,
        "content": 'Cottontails eat FAVORITE_CROP = "butterhead lettuce". Build poultry mesh FENCE_HEIGHT_INCHES = 24 inches tall with BURIED_APRON_INCHES = 6 inches underground.\n' * 3,
    }
    swap_res = post_json("/api/compare_live", {
        "active_bricks": [BASE_BRICKS[0], mice_b, SQUIRREL_BRICK, racc_b, QUERY_BRICK],
        "squirrel_brick": SQUIRREL_BRICK,
        "replacement_brick": rab_b,
        "question": "Check ONLY what is in your context right now and reply in 4 short bullets: (1) Mice (GARAGE_GAP_MM / MOUSE_SEAL_MATERIAL)? (2) Squirrels (BAFFLE_DIAMETER_INCHES / BIRDSEED_ADDITIVE)? (3) Rabbits (FENCE_HEIGHT_INCHES / FAVORITE_CROP)? (4) Raccoons (COMPOST_LATCH_TYPE / RACCOON_VISIT_HOUR)? If an animal is not in context, say NOT IN CONTEXT.",
    }, timeout=360)
    sn = swap_res["new_way"]
    so = swap_res["old_way"]
    print(f"OLD WAY ({so['prompt_tokens']}t, {so['kv_pages']} pg, {so['squirrel_pages_stuck']} squirrel pg stuck): {so['answer'][:240]!r}")
    print(f"NEW SWAP ({sn['tokens_before_evict']}t -> {sn['tokens_after_evict']}t, mount={sn['compose_ms']}ms, {sn['decode_tps']} t/s): {sn['answer'][:320]!r}")
    ans_low = sn["answer"].lower()
    assert "6" in sn["answer"] and "copper wool" in ans_low, f"Missing Mice (BEFORE)! {sn['answer']}"
    assert sn["zero_squirrel_ghosts"], f"Squirrel ghost leaked after mid-bus swap! {sn['answer']}"
    assert "24" in sn["answer"] and "butterhead lettuce" in ans_low, f"Missing Rabbits (SPLICED MIDDLE)! {sn['answer']}"
    assert "bungee" in ans_low and "02:15" in sn["answer"], f"Missing Raccoons (AFTER RoPE shift)! {sn['answer']}"
    print("PASS TEST 5 (BEFORE Mice=OK | EXCISED Squirrels=0 ghosts | MIDDLE Rabbits=OK | AFTER Raccoons=OK)!\n")

    print("ALL 5 REAL GPU 0 END-TO-END TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
