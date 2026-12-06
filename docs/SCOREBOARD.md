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

## Stage 1 — Engine Law #4 (`Schema-in-Tail`) + Flag Ablations (`GPU 1`, `~28k` tok)
**Receipt:** [stage1_law4_scoreboard.json](../experiments/results/stage1_law4_scoreboard.json) (`2026-12-06 01:51 EST`)

| Arm | PhA (`pytest`) | PhB (`SPEC v2`) | Audit | Stale Leaks | Ticks | Context Growth | Total Link/PF ms | Wall s | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_turn_tape`** *(append-only baseline)* | **YES** | **YES** | **YES** | `0` | `3` | `+2,348` | `10,351.6` | `32.1` | `1,006` | `1,732` | `0` |
| **`S1_ecs_no_binder`** *(Law #4, no back binder)* | **YES** | **YES** | **YES** | `0` | **`3`** | **`+329`** (`7.1×` less bloat) | **`397.1`** (**`26.1×` faster!**) | `53.0` | `2,059` | `3,046` | `0` |
| **`S1_ecs_full_law4`** *(Law #4 + Binder + `[STALE]`)* | **YES** | **YES** | **YES** | `0` | `6` | `+599` | **`1,489.3`** (`7.0×` total / `15×` step) | `95.4` | **`1,861`** | **`2,886`** | `0` |
| **`S1_ecs_no_stale_flags`** *(Binder ON, `[STALE]` OFF)* | **YES** | **YES** | **YES** | `0` | `5` | `+438` | `1,170.0` | `183.7` | `4,383` | `9,887` | `0` |

**Key Stage 1 Proofs:**
- **Engine Law #4 (`Schema-in-Tail`) lifted KVLink from `1/3` arms passing (Stage 0) to `3/3` arms (`100%`, `0` stale leaks, `0` cutoffs)!**
- **`S1_ecs_no_binder`** matched `S1_turn_tape`'s `3`-tick perfection at **`26.1×` faster total prefill (`397 ms` vs `10,352 ms`)** and **`7.1×` less context growth (`+329t` vs `+2,348t`)**.
- **Salsa `[STALE]` flags cut `MeanGen` by `2.36×` (`1,861` vs `4,383` tokens) and wall time by `1.93×` (`95.4 s` vs `183.7 s`)** compared to `S1_ecs_no_stale_flags` (which edited the wrong file first on `phaseB#1` without `[STALE]` conflict flags).

---

## Stage 2 (`stage2_speed`) — Running Live on GPU 1 Now
Testing `use_seq_cp_pool=True` + `use_nvme_kvb_cache=True` + `preload_lora=True` + `use_token_pager=True` (`16k` budget).
