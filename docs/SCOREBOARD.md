# KVLink Permanent A/B Benchmark Scoreboard

All runs enforce the hard **`>= 64k` (`65536`)** output ceiling, official `Qwen4-35B-A3B` Thinking Mode sampling (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`), and default-ON full raw `<think>` trace capture (`/mnt/weights/ai/kvlink/logs/`).

---

## Stage 0 — Executable Closed-Loop `pytest` + Mid-Flight Spec Shift (`GPU 1`, `~28k` tok)
**Receipt:** [stage0_ab_scoreboard.json](../experiments/results/stage0_ab_scoreboard.json) (`2026-12-06 01:38 EST`)

| Arm | PhA (`pytest`) | PhB (`SPEC v2`) | Audit | Stale Leaks | Ticks | Context Growth | Total Link/PF ms | Wall s | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0_turn_tape`** *(append-only baseline)* | **YES** | **YES** | **YES** | `0` | `3` | `+2,352` | `10,331.5` | `33.4` | `1,051` | `1,332` | `0` |
| **`A1_kvlink_ecs_full`** *(ECS + Back Binder + `[STALE]` + `[RULED_OUT]`)* | **YES** | **YES** | **YES** | `0` | `6` | **`+603`** | **`1,328.0`** (`7.8×` total / `15×` per step) | `128.5` | `2,603` | `3,552` | `0` |
| **`A2_kvlink_no_binder`** *(Binder & `[RULED_OUT]` OFF)* | NO | YES | NO | `0` | `9` | `+351` | `1,043.8` | `209.6` | `2,857` | `6,702` | `0` |
| **`A3_kvlink_skeptic_audit`** *(ECS + LoRA audit)* | NO | NO | NO | `2`* | `9` | `+656` | `2,405.3` | `334.8` | `4,504` | `16,510` | `0` |

### Critical Stage 0 Trace Autopsy Finding (**Engine Law #4**)
Inspecting the saved raw `<think>` traces in `/mnt/weights/ai/kvlink/logs/` immediately solved why `A1`/`A2`/`A3` got `errs=1..3` on `phaseA_step1` while `A0_turn_tape` succeeded on Step 1:
- **Every single KVLink arm (`A1`, `A2`, `A3`) solved the Python bugs verbatim on Step 1** (quoting `def compute_usable_capacity...` character-for-character from `T2_LIVE_CODE`!).
- **They ONLY failed `apply_edits()` because they improvised generic JSON keys (`"file"`, `"search"`, `"replace"`, `"file_path"`) instead of `"path"`/`"old"`/`"new"`** — because `SYSTEM_PROMPT` sat `28,700` tokens back at `pos = 0..110` inside `T0` behind independently compiled bricks (diluted out of QSA's top-2,048 sparse attention window + zeroed DeltaNet `S`).
- **Fix (**Engine Law #4**):** Always place active tool/output JSON schemas (`~45` tokens) in the **Query Tail (`S3`) / Back Binder**, never buried at `pos = 0`! Wired symmetrically for BOTH `turn_tape` and `kvlink_ecs` for **Stage 1 (`--preset stage1_law4`)**.
- *(Note on `A3` `stale_leaks=2`: `A3` never applied any edits due to schema-key mismatch, so `MODE_ALPHA_771` was still genuinely on disk — `dpo_v4_nomoe` accurately reported ground truth!)*
- *(Note on `A2_kvlink_no_binder`: even after passing Phase B `pytest`, `A2` still falsely answered `"all_tests_passing": "NO"` without the Back Join-Table Binder, confirming the Binder is load-bearing for cross-table state awareness.)*

---

## Stage 1 (`stage1_law4`) & Stage 2 (`stage2_speed`) — Queued for Next Cool GPU 1 Window
- **Implemented & Compiled:** `kvlink-daemon` (`336 KB`) now supports `save_brick` / `load_brick` (NVMe `.kvb`), `preload_lora`, `use_seq_cp_pool` (warm `seq 0` → `seq 1` fork), and `use_token_pager` (`PagerSystem` token budget).
- **Holding GPU 1 idle for thermal safety** until chassis temps drop `< 78°C` (GPU 0 currently running RepoQA/SWE-bench at `87°C` / `452 W`).
