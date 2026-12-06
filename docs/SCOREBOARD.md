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

## Stage 2 — `seq_cp` Warm Pool + NVMe `.kvb` Cache + `preload_lora` + Token-Budgeted Pager (`GPU 1`, `~28k` repo)
**Receipt:** [stage2_speed_scoreboard.json](../experiments/results/stage2_speed_scoreboard.json) (`2026-12-06 01:55 EST`, `34` compact `.kvb` files cached under `/mnt/weights/ai/kvlink/kvb_cache/`)

| Arm | PhA (`pytest`) | PhB (`SPEC v2`) | Audit | Stale Leaks | Ticks | Peak Ctx | Compile ms | Total Link/PF ms | Wall s | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S2_ecs_seqcp_nvme_lora`** *(cold NVMe cache + `dpo_v4_nomoe` audit)* | **YES** | **YES** | **YES** (`406` tok!) | `0` | `5` | `29,358` | `5,198.2` *(cold build)* | `1,610.0` | `110.9` | `2,569` | `7,379` | `0` |
| **`S2_ecs_token_pager_16k`** *(warm NVMe cache + `16k` graph pager!)* | **YES** *(1 step!)* | **YES** *(1 step!)* | **YES** | `0` | **`3`** | **`13,443`** | **`777.4`** (**`6.7×` NVMe hit!**) | **`608.0`** (**`17.0×` vs tape!**) | **`52.9`** | `2,384` | `4,315` | `0` |

**Key Stage 2 Proofs:**
- **NVMe `.kvb` Cache (`14.1 KB/tok`):** Cut startup compile time **`6.7×` (`5,198 ms → 777 ms`)** on warm cache hit with `0%` accuracy drop.
- **Token-Budgeted Graph Pager (`16k` budget over `28k` repo):** Automatically evicted `~16k` irrelevant HQ files while keeping all active `fold:kestrel` entities mounted — **one-shotted Phase A (`1` step), one-shotted Phase B (`1` step), passed Audit (`0` stale leaks) in `3` ticks (`52.9 s` total, `608 ms` link time)**!
- **Role-Swapped `dpo_v4_nomoe` Skeptic LoRA (`preload_lora`):** Passed Phase C Audit in just **`406` output tokens** (`2.7×` shorter than base ECS's `1,106` tok!).

---

## Stage 3 — `124k` Real Monorepo Showdown (`Turn Tape` vs `Full 124k KVLink` vs `Paged 24k KVLink`, `GPU 1`)
**Receipt:** [stage3_monorepo_100k_scoreboard.json](../experiments/results/stage3_monorepo_100k_scoreboard.json) (`2026-12-06 02:02 EST`, `12` real HQ × KVLink source files + `kestrel_grid/`, `n_ctx=196608`, `writer_ctx=49152`, hard `64k` floor)

| Arm | PhA (`pytest`) | PhB (`SPEC v2`) | Audit | Stale Leaks | Ticks | Peak Ctx | Growth | Total Link/PF ms | Wall s | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_turn_tape_100k`** *(append-only baseline)* | **YES** *(1 step)* | **YES** *(1 step)* | **YES** | `0` | `3` | `123,306` | `+2,385` | `53,424.3` (`17.8 s/step`) | `88.4` | `955` | `1,241` | `0` |
| **`M1_kvlink_full_100k`** *(124k `.kvb` + `seq_cp` + NVMe + Binder)* | **YES** *(1 step!)* | **YES** *(1 step!)* | **YES** | `0` | **`3`** | `124,169` | **`+520`** | **`1,579.5`** (**`33.8×` faster!! `527 ms/step`**) | `116.4` | `2,553` | `4,473` | `0` |
| **`M2_kvlink_paged_24k`** *(24k token-budgeted virtual-memory pager)* | **YES** *(2 steps)* | **YES** *(3 steps)* | **YES** | `0` | `6` | **`26,367`** (`4.7×` smaller!) | **`+25`** | **`1,601.7`** (`267 ms/step` = **`67×`/step!**) | `229.7` | `4,722` | `10,813` | `0` |

**Key Stage 3 Proofs:**
- **`M1_kvlink_full_100k` matched `M0_turn_tape_100k`'s 3-tick, 100% executable `pytest` perfection across `124,169` real monorepo tokens at `33.8×` faster total prefill (`1.58 s` vs `53.42 s`, `517–533 ms/step`, `0` stale leaks, `0` cutoffs)!**
- **`M2_kvlink_paged_24k`** kept peak VRAM context `4.7×` smaller (`26.4k` vs `124k`, `+25` token growth!) and swept all 3 phases `100%` GREEN (`0` stale leaks, `240–295 ms/step`), while surfacing a clean optimization target (`MeanGen = 4,722` vs `M1`'s `2,553`).

---

## Stage 4A — 6-Wave Stale-Ghost & Context-Bloat Marathon (`Engine Law #5` Before vs. After, `GPU 1`)
**Receipts:** [stage4a_6wave_before_law5_receipt.json](../experiments/results/stage4a_6wave_before_law5_receipt.json) · [stage4a_6wave_marathon_scoreboard.json](../experiments/results/stage4a_6wave_marathon_scoreboard.json) (`2026-12-06 02:19 EST`)

| Arm | Waves Passed (`6`) | Final Audit | Stale Ghost Leaks (`5` canaries) | Context Growth | Total PF/Link ms | Total Wall s | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M6_turn_tape`** *(append-only baseline)* | `6/6` | **YES** | `0` | `+5,572t` (`26.5k → 32.1k`) | `28,009 ms` | `69.7 s` | `738` | `917` | `0` |
| **`M6_kvlink_before_law5`** *(micro-bricks `<256t`)* | `4/6` | NO | `1`* | `+459t` | `1,540 ms` | `552.4 s` | `7,312` | `21,987` | `0` |
| **`M6_kvlink_law5_seqcp`** *(**Engine Law #5 `min_brick_tokens=256` + `seq_cp`!**)* | **`6/6` (1-shot every wave!)** | **YES** | **`0`** | **`+433t`** (**`12.9×` less bloat!**) | **`1,800 ms`** (**`15.6×` faster!**) | **`78.4 s`** (**`7.0×` faster vs before!**) | **`1,526`** (**`4.8×` shorter!**) | **`3,069`** | `0` |

**Key Stage 4A Proof (**Engine Law #5**):**
- Routing tiny/hot mutable entities (`< 256` tokens: `config.py`, `audit.py`, `test:latest`, `traj:ledger`) straight into the causally-fresh `S2` Inline Tail while keeping large repo files (`>= 256` tokens) as `.kvb` bricks on `seq 0` lifted 6-wave pass rate **`4/6 → 6/6` (100% 1-shot across all 6 waves)**, cut `MeanGen` **`4.8×` (`7,312 → 1,526`)**, cut wall time **`7.0×` (`552.4 s → 78.4 s`)**, eliminated all `5` deleted-wave ghost leaks (`0` leaks), and kept context growth **`12.9×` smaller** than Append-Only Tape (`+433t` vs `+5,572t`).

---

## Stage 3 v2 — `124k` Real Monorepo Victory With Engine Law #5 (`GPU 1`, `min_brick_tokens=256`!)
**Receipt:** [stage3_monorepo_100k_scoreboard.json](../experiments/results/stage3_monorepo_100k_scoreboard.json) (`2026-12-06 02:23 EST`, `12` real HQ × KVLink source files + `kestrel_grid/`, `n_ctx=196608`, `writer_ctx=49152`, hard `64k` floor)

| Arm | PhA (`pytest`) | PhB (`SPEC v2`) | Audit | Stale Leaks | Ticks | Peak Ctx | Growth | Total Link/PF ms | **Total Wall s** | MeanGen | MaxGen | Cutoffs (`64k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_turn_tape_100k`** *(append-only baseline)* | YES *(1-shot)* | YES *(1-shot)* | YES | `0` | `3` | `123,665` | `+2,467` | `55,248.1` (`18.4 s/step`) | **`90.5 s`** (`1.0×`) | `955` | `1,828` | `0` |
| **`M1_kvlink_full_100k`** *(Full 124k KVLink + Law #5)* | **YES** *(1-shot!)* | **YES** *(1-shot!)* | **YES** | **`0`** | **`3`** | `124,432` | **`+513`** | **`1,793.6`** (**`30.8×` faster!**) | **`51.4 s` (`1.76×` faster total wall!)** | **`1,292`** | **`1,555`** | **`0`** |
| **`M2_kvlink_paged_24k`** *(24k Virtual-Memory Pager + Law #5)* | **YES** *(1-shot!)* | **YES** *(1-shot!)* | **YES** | **`0`** | **`3`** | **`26,850`** (`4.6×` smaller!) | **`+515`** | **`1,099.2`** (**`50.3×` faster prefill!**) | **`34.1 s` (`2.65×` FASTER TOTAL WALL!!)** | **`1,359`** | **`1,670`** | **`0`** |

**Historic Milestone:** With **Engine Law #4 (`Schema-in-Tail`) + Engine Law #5 (`min_brick_tokens = 256`)**, BOTH `M1_kvlink_full_100k` (`51.4 s`) and **`M2_kvlink_paged_24k` (`34.1 s` — `2.65×` faster total end-to-end wall time including all `<think>` generation, `pytest` execution, and `.kvb` linking!)** beat Traditional Append-Only Turn Tape (`90.5 s`) on a real `124k`-token monorepo with **100% 1-shot accuracy, `0` stale leaks, `0` cutoffs, and lower `MaxGen` than Native (`1,555`/`1,670` vs `1,828`)**!

---

## Stage 5A — Stateful HTTP Workspace Server (`kvlink/server.py`, Live GPU 1 Smoke)
**Receipt:** [stage5a_http_server_smoke.json](../experiments/results/stage5a_http_server_smoke.json) (`2026-12-06 02:24 EST`, `POST /kvlink/workspace/{upsert,link,fold,preload_lora}` + `/kvlink/session/step` on `127.0.0.1:18095`)

| Check | Result | Telemetry |
| :--- | :---: | :--- |
| **`/kvlink/health` + `preload_lora`** | **PASS** | `hard_min_max_new = 65536`, `dpo_v4_nomoe` (`36.9 MiB`) preloaded in **`65.1 ms`** |
| **Step 1 (`base` model, initial conflict)** | **PASS** | `asm = 39.7 ms` (`compose = 38.4 ms`, `seq_cp = 1.35 ms`), `ttft = 91.7 ms`, `gen = 367`, `closed_think = true`, exact JSON `conflict: YES (48 vs 32)` |
| **Step 2 (mutated hot entity + `dpo_v4_nomoe` LoRA)** | **PASS** | **`seq_cp_hit = true` (`compose = 0.0 ms`, `asm = 1.64 ms`!)**, `ttft = 414.3 ms`, `gen = 285`, `closed_think = true`, exact JSON `conflict: NO (48 vs 48)` |
| **Phase 5 Gate 1 (`writer_ctx` bit-exact hash)** | **CLOSED (BIT-EXACT)** | `writer_hash_step1 == writer_hash_step2 == 0xb6b1a1f479d4075f` across LoRA swap |

---

## Next Up — Stage 4B (L1 Checkpointed Resident Patch vs. Modular `.kvb` Hybrid Showdown on GPU 1)
