# KVLink Overnight Autonomous Engineering Log (`2026-12-06`)

## Cycle 0 (`01:30–01:43 EST`)
- **Hardware Check (`01:31`):** `GPU 0` `87°C` (`451W`, RepoQA/SWE-bench), `GPU 1` `92–93°C` (`269W`, finishing Stage 0 `task-417`), RAM `64.7 GiB` free, `/mnt/work` `59.3 GB`, `/mnt/weights` `290.9 GB`.
- **Stage 0 Completed (`01:38`):** All 4 arms finished cleanly with `0` `64k` cutoffs under official `Qwen4-35B-A3B` Thinking Mode sampling (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`). GPU 1 immediately idled and cooled **`93°C → 77°C`** (`65 W`).
- **Trace Autopsy Discovery (**Engine Law #4**):** Reading `/mnt/weights/ai/kvlink/logs/*_traces.jsonl` revealed that `A1`, `A2`, and `A3` ALL wrote the exact right Python bug fixes on Step 1, failing ONLY on JSON schema key names (`"file"`/`"search"`/`"replace"` vs `"path"`/`"old"`/`"new"`) because the JSON schema lived at `pos=0` inside `T0` instead of the `S3` query tail.
- **Zero-GPU Engineering Shipped While Cooling:**
  1. Applied **Engine Law #4** (symmetric `EDIT_SCHEMA_HINT` in query tail) in `kvlink/bench_harness.py`.
  2. Implemented & compiled **Stage 2** daemon ops in `backends/llama_cpp/daemon/kvlink_daemon.cpp` (`336 KB`): `save_brick` / `load_brick` (NVMe `.kvb` cache), `preload_lora`, and `use_seq_cp_pool` (`n_seq_max=2`, `seq 0` warm pool → `seq 1` ephemeral `S3`).
  3. Implemented **Stage 3** token-budgeted graph-hop `PagerSystem` (`use_token_pager`, `token_budget`) in `kvlink/systems.py` + added `--preset stage1_law4` and `--preset stage2_speed` in `experiments/python/run_ab_bench.py`.
- **Next Wakeup (`02:00 EST`):** Check `overnight_status.py`; if GPU 0 has eased off / temps `< 78°C`, fire `--preset stage1_law4` and `--preset stage2_speed` on GPU 1.

## Cycle 1 (`01:44–01:56 EST` — Reactive Back-to-Back Progression, Zero Idle Gap!)
- **Owner Steering:** Dylan confirmed GPU 1 Max-Q thermal throttling is fine (`sudo nvidia-smi -i 1 -pl 250`) and directed continuous back-to-back GPU 1 progression on reactive task completions (30-min cron = failsafe only).
- **Stage 1 (`stage1_law4`) Completed `100%` GREEN (`01:51`, commit `069c941`):**
  - **Engine Law #4 (`Schema-in-Tail`)** lifted KVLink from `1/3 → 3/3` arms passing (`0` stale leaks, `0` cutoffs).
  - `S1_ecs_no_binder` tied `S1_turn_tape`'s `3`-tick perfection at **`26.1×` faster total prefill (`397 ms` vs `10,352 ms`)** and **`7.1×` less context growth (`+329t` vs `+2,348t`)**.
  - `[STALE]` flags cut `MeanGen` **`2.36×` (`1,861` vs `4,383`)** and wall time **`1.93×` (`95.4 s` vs `183.7 s`)**.
- **Stage 2 (`stage2_speed`) Completed `100%` GREEN (`01:55`):**
  - NVMe `.kvb` cache (`34` `.kvb` files on `/mnt/weights/ai/kvlink/kvb_cache/`) cut startup compile **`6.7×` (`5,198 ms → 777 ms`)**.
  - `S2_ecs_token_pager_16k` paged `28k → 13.4k`, one-shotted Phase A & Phase B (`3` ticks total, `608 ms` link time, `52.9 s` wall, `0` stale leaks).
  - `S2_ecs_seqcp_nvme_lora` passed Audit with `dpo_v4_nomoe` in **`406` output tokens** (`2.7×` shorter than base ECS).
- **Stage 3 (`exp7_monorepo_100k_paging.py`) Fired Immediately (`01:55`, `task-509`):** `M0_turn_tape_100k` vs. `M1_kvlink_full_100k` vs. `M2_kvlink_paged_24k` over `~101k` real HQ × KVLink tokens (`n_ctx=196608`, hard `64k` floor).

## Cycle 2 (`02:02 EST` — `124k` Monorepo `33.8×` Breakthrough!)
- **Stage 3 (`stage3_monorepo_100k`) Completed `100%` GREEN (`02:02`):**
  - **`M1_kvlink_full_100k` (`124,169` real tokens):** `PhA=YES` (1 step!), `PhB=YES` (1 step!), `Audit=YES`, `0` stale leaks, `0` cutoffs — **`1,579.5 ms` total link/PF vs `M0_turn_tape_100k`'s `53,424.3 ms` (`33.8×` speedup at `124k` tokens!)**.
  - **`M2_kvlink_paged_24k`:** `PhA=YES`, `PhB=YES`, `Audit=YES`, `0` stale leaks, `PeakCtx = 26,367` (`4.7×` smaller VRAM context, `+25` tok growth, `267 ms/step` = `67×`/step vs `100k` native!).
- **Stage 4A (`exp8_6wave_marathon.py`) Fired Immediately (`02:03`):** 6 consecutive spec waves (`W1..W6`, 5 deleted ghost canaries) comparing `M6_turn_tape` vs. `M6_kvlink_ecs_paged16k`.

## Cycle 3 (`02:14–02:20 EST` — Engine Law #5 `min_brick_tokens=256` Discovery & 7.0× Wall-Time Rescue!)
- **Stage 4A Initial Run (`02:13`) Caught Real Micro-Brick Bug:** `M6_kvlink_ecs_paged16k` scored `4/6` (`552.4 s`, `MeanGen = 7,312`) because raw `<think>` trace autopsy revealed tiny `45`-tok `config.py` compiled as a standalone `.kvb` micro-brick suffered a Lightning Indexer blind spot (header visible, 3-line body dropped).
- **Engine Law #5 Implemented (`min_brick_tokens = 256`):** Entities `< 256` tokens now route to the causally-fresh `S2` Inline Tail while large files (`>= 256` tok) stay as `.kvb` bricks on `seq 0` (also fixed ledger canary echo in `done_items`).
- **Stage 4A Rerun With Engine Law #5 (`02:19`) — COMPLETE SLAM-DUNK:** **`6/6` waves 1-shotted (`100%`)**, **`Final Audit = PASS`**, **`0` stale leaks across all 5 deleted waves**, **`12.9×` less context growth (`+433t` vs `+5,572t`)**, **`15.6×` faster prefill (`1,800 ms` vs `28,009 ms`)**, **`4.8×` lower `MeanGen` (`7,312 → 1,526`)**, and **`7.0×` faster wall time (`552.4 s → 78.4 s`)**!
- **Stage 3 v2 (`124k` Monorepo + Engine Law #5) Fired Immediately (`02:20`, `task-573`):** Testing whether `M1`/`M2` with Engine Law #5 now beat `124k` Turn Tape on **total end-to-end wall time** as well as `34×` prefill speed!

## Cycle 4 (`02:23 EST` — HISTORIC `2.65×` END-TO-END WALL-TIME VICTORY AT `124k` TOKENS!)
- **Stage 3 v2 (`stage3_monorepo_100k` + Engine Law #5) Completed `100%` 1-SHOT GREEN (`02:23`):**
  - `M0_turn_tape_100k`: `3` ticks, `55.2 s` prefill, **`90.5 s` total wall**, `MaxGen = 1,828`.
  - **`M1_kvlink_full_100k` (`124,432t`):** `3` ticks (1-shot every phase!), **`1.79 s` link (`30.8×` faster prefill)**, **`51.4 s` total wall (`1.76×` faster end-to-end!)**, `MaxGen = 1,555`, `0` leaks, `0` cutoffs.
  - **`M2_kvlink_paged_24k` (`26,850t`, `4.6×` smaller VRAM!):** `3` ticks (1-shot every phase!), **`1.10 s` link (`50.3×` faster prefill!)**, **`34.1 s` total wall (`2.65×` FASTER END-TO-END WALL TIME!!)**, `MaxGen = 1,670`, `0` leaks, `0` cutoffs.
- **Stage 5A (`kvlink/server.py` Stateful HTTP Workspace Server) Completed `100%` GREEN (`02:24`):**
  - `GET /kvlink/health` verified `hard_min_max_new = 65536`.
  - `POST /kvlink/workspace/preload_lora` loaded `dpo_v4_nomoe` (`36.9 MiB`) in **`65.1 ms`**.
  - Step 1 (`base`): `asm = 39.7 ms`, `ttft = 91.7 ms`, `gen = 367`, exact JSON `conflict: YES`.
  - Step 2 (mutated hot entity routed to `S2` Inline Tail per Engine Law #5 + `dpo_v4_nomoe` LoRA): **`seq_cp_hit = true` (`compose = 0.0 ms`, `asm = 1.64 ms`!)**, `gen = 285`, exact JSON `conflict: NO`.
  - **Gate 1 Bit-Exact:** `writer_hash_step1 == writer_hash_step2 == 0xb6b1a1f479d4075f`.
- **Stage 4B Starting Next (`02:26`):** Expose L1 Checkpointed Resident Patch (`resident_open`, `resident_patch`, `resident_step`) in `kvlink_daemon.cpp` and run a direct Hybrid A/B Showdown (`resident_patch` vs. `modular_kvb` Law #5 vs. `turn_tape`) on GPU 1!
