# Experiment 6 — Live Split-Plane KVLink ECS Engine Prototype & Gate-1 Dual-Context Verification (GPU 1)

**Date:** `2026-12-06`  
**Hardware:** `blackforge` GPU 1 (`RTX PRO 6000 Blackwell Max-Q 96 GiB`, `slot_broker.py wrap --gpu 1 --ram-gb 24`, `OMP_NUM_THREADS=8`, zero interference with GPU 0 RepoQA run)  
**Model & Config:** `Qwen4-35B-A3B UD-Q6_K_XL` (`Q8_0` KV = `14.10 KB/tok`), `writer_ctx = 32,768` (base-only), `reader_ctx = 131,072`, hard `max_new = 65,536` (`64k` standing order), `temp = 0.0`  
**Engine & Kernel:** [kvlink_daemon.cpp](../../backends/llama_cpp/daemon/kvlink_daemon.cpp) · [kvlink/ecs.py](../../kvlink/ecs.py) · [kvlink/systems.py](../../kvlink/systems.py) · [kvlink/client.py](../../kvlink/client.py)  
**Driver & Receipt:** [exp6_split_plane_ecs_showdown.py](../../experiments/python/exp6_split_plane_ecs_showdown.py) · [exp6_split_plane_ecs_gpu1.json](../../experiments/results/exp6_split_plane_ecs_gpu1.json)

---

## 1. Executive Summary

Built and ran the first live **KVLink v0.1 Split-Plane ECS Engine** (`kvlink-daemon` + Python 4-System World Kernel: `CompileSystem`, `PagerSystem`, `BinderSystem`, `ThinkSystem`) over a `~28k`-token multi-table workspace (`4` real Blackforge HQ background modules + active `T1` Reference Spec + `T2` Live Code + `T3` Working Memory / `pytest` + `T4` Trajectory Ledger):

| Tick / Arm | Context Mode | Exact Accuracy | Stale Leaks | Cutoffs (`64k`) | Gen Tok | Asm + TTFT (`e2e`) | E2E Equiv tok/s | Speedup vs Tape |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tick 1** *(Initial multi-table)* | KVLink ECS + Back Binder | **100%\*** (`R3, R4` caught both!) | `0` | `0` | `1,573` | `75.5 + 109.5 = 185.0 ms` | `149,540` | `18.2×` |
| **Tick 2** *(Live code edit + overwritten test + ruled-out)* | KVLink ECS + Back Binder | **`PASS` (5/5 fields)** | **`0`** | `0` | **`477`** | `75.7 + 123.9 = 199.6 ms` | `140,180` | `16.9×` |
| **Tick 3** *(Spec R4→19.5 conflict + pytest PASS + `[STALE]`)* | KVLink ECS + Back Binder | **`PASS` (6/6 fields)** | **`0`** | `0` | `787` | `76.2 + 137.8 = 214.1 ms` | `130,722` | **`15.7×`** |
| **Tick 4** *(Ablation: NO Back Binder)* | KVLink ECS (no back binder) | **`PASS` (6/6 fields)** | **`0`** | `0` | `815` | `73.1 + 52.7 = 125.8 ms` | `219,050` | **`26.8×`** |
| **Tick 5** *(Role-Swap `36.9 MiB` `dpo_v4_nomoe` LoRA + Gate 1)* | Dual-Ctx LoRA on `reader_ctx` | **`PASS` (6/6 fields)** | **`0`** | `0` | **`705`** | `73.1 + 333.0* = 406.1 ms` | `68,912` *(first-load)* | `8.3×` |
| **Tick 6** *(Traditional Append-Only Turn Tape)* | Native full prefill (`27,518t`) | **`PASS` (6/6 fields)** | `0` | `0` | `521` | `3,369.6 ms` prefill | `8,167` | `1.0×` |

*\*Notes:*
- *Tick 1 grader checked `== "R4"` while Qwen4 accurately answered `"R3, R4"` (both budget `1800 != 1200` and `SAFETY_RESERVE_GB 10.0 < 14.0` were violated at Rev 1) — factually superior to the regex.*
- *Tick 5's `333 ms` TTFT included one-time cold disk loading of the `36.9 MiB` LoRA GGUF; subsequent steps reuse the cached adapter in VRAM.*

---

## 2. Four Key Engineering Proofs Landed

1. **Phase 5 Gate 1 CLOSED With Bit-Exact Proof (`Dual-Context Isolation`):**
   - Stage 4.5H caught a `KL = 0.00783` leak when toggling LoRAs on a single `llama_context`.
   - Separating `writer_ctx` (base-only, never attaches LoRAs) from `reader_ctx` (query-only, freely hot-swaps LoRAs) inside [kvlink_daemon.cpp](../../backends/llama_cpp/daemon/kvlink_daemon.cpp) yielded **`writer_hash` = `0x8740872777754fbe` BEFORE and `0x8740872777754fbe` AFTER** attaching `dpo_v4_nomoe` (`0` bits mutated, `0 ms` KV recompile, `PASS` in `705` tokens — `10%` shorter than base!).
2. **Non-Turn-Based State Mutations Work Cleanly With `0` Stale Leaks:**
   - Across Ticks 1 → 2 → 3 (dropping ephemeral `S3` after every step), mutating `code:allocator.py`, deleting `LEGACY_TOKEN_ALPHA_918`, overwriting `test:latest` (`ERR_CANARY_OLD_4041` → `ERR_LIVE_REV2_7721` → `ALL 14 TESTS PASSED`), logging `quorum_div=4` under `[RULED_OUT_DEAD_ENDS]`, and raising `spec:allocator` R4 (`14.0 → 19.5`) achieved **`0` stale-canary leaks** and **`100%` cross-table conflict detection**.
3. **Salsa-Style AST Early Cutoff Behaved Exactly Right:**
   - Tick 2 deleted top-level constant `LEGACY_TOKEN_ALPHA_918`, which genuinely changed `code:allocator.py`'s public AST signature — triggering a real `T0` Schema rebuild (`primer_rebuilt = True`).
   - Subsequent body-only edits & working-memory/trajectory overwrites hit **5 Salsa early cutoffs** (`0` unnecessary `T0` rebuilds), recompiling *only* the mutated bricks in **`161 ms` total**.
4. **Live Per-Table Lightning Indexer X-Ray (`8.5×–10×` Target Enrichment):**
   - Even buried inside `~28k` tokens of real Blackforge HQ Python files, the active `~180`-token `code:allocator.py` (`0.6%` of context) captured **`5.1%` of all Lightning Indexer hits (`8.5×` enrichment)** and the `~120`-token `spec:allocator` (`0.4%` of context) captured **`4.0%` (`10×` enrichment)** under the Back Join-Table Binder (vs `4.8%` / `3.7%` without it), while `T0:primer_b0` captured **`11.6%`**.
