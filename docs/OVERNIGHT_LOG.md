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
- **Stage 4B (`resident_open` / `resident_patch` / `resident_step` in `kvlink_daemon.cpp` + `exp9_resident_vs_modular_showdown.py`) Completed `100%` SLAM-DUNK (`02:49`):**
  - Compiled L1 Checkpointed Resident Patch directly into `/mnt/weights/ai/kvlink/build/kvlink-daemon` (`402 KB`) + `kvlink/client.py`.
  - First 3-way showdown (`45k` 10-file overlapping HQ×KVLink repo + GROW `+67t` + SHRINK `-81t` deleted canary + `dpo_v4_nomoe` LoRA): cleanly separated **L1 Resident Patch** (`8/10`, `51.0 s`, `MeanGen = 421.4`) from **Modular `.kvb`** (`4/10`, `q02` hit `65,536`-tok doubt spiral after answering right in first 80 tokens — textbook Phase 8 `M1` trace!).
  - Raw `<think>` trace autopsy caught **Engine Law #6 (`Never Freeze Mutable Symbol Maps in T0`)**: moving `__repo_map__` into patchable **Slot 0** (`95 ms` patch) immediately jumped `R2_kvlink_resident_patch_law6` to **`10/10` (`100%`)**, **`7/7` file provenance**, **`83.0×` faster query prefill (`740.6 ms` vs `61,464.7 ms`, `36.5–50.1 ms` TTFT)**, **`MeanGen = 290.9` vs Native `437.3` (`1.50×` shorter than Native — ZERO thought tax!)**, **`Total Wall = 39.6 s` vs Native `99.7 s` (`2.52×` faster end-to-end!)**, `0` stale leaks, `0` cutoffs, Gate-1 bit-exact `0xd0391323e049f8b4`!
- **GPU 0 Sync (Read-Only):** Synced completed `40/40Q` RepoQA receipt (`codebench_repoqa_40q_results.json`, `0/160` cutoffs, `arm4` `92.5%` func / `75%` strict at `35.8×`) into `docs/reports/CODEBENCH_PRELIMINARY_ANALYSIS.md`.
- **CRITICAL ROOT-CAUSE CATCH OF THE NIGHT (`03:00–03:08`, `llama_synchronize(writer_ctx)` CUDA Stream Race!):**
  - During Stage 5B (`exp10`), `branchA` (`HYPERION_A_701`) unexpectedly leaked `"WATCHED_SAVED_505"` from the previously compiled brick `code:policy_engine.py`.
  - Byte-diffing `/tmp/kvlink_diag_a1.kvb` vs `/tmp/kvlink_diag_ac.kvb` (`12.03 MB`) proved `L3..L27` (`m = 0..6`) had **`0/351,424` diff bytes**, while **`L31, L35, L39` (`m = 7..9`) had `345k/351k` diff bytes** — `llama_kv_brick_snapshot_live_range` was racing the async Blackwell CUDA stream before layers `31..39` finished!
  - Adding `llama_synchronize(writer_ctx)` (plus `llama_synchronize(reader_ctx)` in `resident_open`/`resident_patch`) made sequential `.kvb` files **100% bit-exact SHA-256 across all 12.03 MB** (`e19f9c3d157166f9 == e19f9c3d157166f9`, `534f3f2a46aad892 == 534f3f2a46aad892`), purged stale pre-fix NVMe `.kvb` files, and:
    - **Stage 5B (`exp10`)** jumped `0/6 → 5/6` (`0` cross-branch leaks, `watcher_ok=True`, `62.0 ms` branch switch, `26.3 s` wall, Gate-1 bit-exact `0x9f8daf82b3011d1d`).
    - **Stage 4B `R1_kvlink_modular_kvb_syncfix`** skyrocketed from **`4/10 (811.4 s, MeanGen=8,053, 1 cutoff) → 9/10 (56.0 s, 7/7 strict file provenance, MeanGen=572.9, 0 cutoffs, 1.78× FASTER END-TO-END WALL TIME THAN NATIVE!)`**!
  - **RED-ALERT NOTE FOR GPU 0 (Do Not Touch While Running):** `kv-bricks-codebench.cpp` line 336 on GPU 0 also lacks `llama_synchronize(ctx)` before `llama_kv_brick_snapshot_live_range` — adding it in `llama-kv-bricks.cpp` after GPU 0's current SWE-bench sweep completes should dramatically boost RepoQA/SWE-bench Modular `.kvb` accuracy & cut `MeanGen`!
- **Stage 5C (`kvlink/server.py v0.3` OpenAI `/v1/chat/completions` + L1 Resident Patch + 15-Turn Live Coding-Agent Marathon) Completed (`03:17`):**
  - Verified HTTP `400` enforcement of the hard `>= 65536` (`64k`) output floor at the OpenAI API boundary!
  - Mounted `40,740` real HQ×KVLink + `kestrel_grid` tokens via `POST /kvlink/resident/open` (`6.14 s`) with automatic Engine Law #6 patchable Slot-0 `__repo_map__`.
  - **All `3/3` evolving spec waves 1-shotted live executable `pytest`** (`ORBIT_ALPHA_101` → `SOLAR_BETA_202` → `ZENITH_GAMMA_303`), **`13/15` turns PASS (`T09..T15` = `7/7` straight incl. both `dpo_v4_nomoe` Skeptic LoRA audits!)**, **`49.2 ms` mean base TTFT over HTTP (`1.06 s` total TTFT across 15 turns)**, **`1.21 s` across 5 live multi-file patches**, **`59.7 s` total 15-turn wall time**, **`MeanGen = 346.3`**, **`MaxGen = 1,353`**, **`0` stale leaks**, **`0` cutoffs**, and **Gate-1 bit-exact `resident_hash = 0x634cb28dbaf6703a`**!
- **Phase 8 Stage M1 Prep (`mine_phase8_m1_traces.py`):** Mined `19` raw `<think>` JSONL logs (`115` full Qwen4-35B-A3B episodes) into `experiments/results/phase8_m1_trace_corpus_manifest.json` (`80` concise wins, `32` doubt/spin traces, `3` self-check pivots, paired contrast sets).
- **Stage 6 (`exp12_124k_fourway_crown_showdown.py`) Completed `100%` CROWN-JEWEL VICTORY (`03:24`):**
  - Over `128,388` real Python+C++ monorepo tokens (`n_ctx=196608`, live GROW + SHRINK deleted canary + cross-language Python/C++ synthesis + `dpo_v4_nomoe` LoRA audit):
    - **`C3_resident_patch_124k_law6`:** **`6/6` (`100%`)**, **`56.6–77.7 ms` base TTFT (`842.8 ms` vs Native `113,904.5 ms` = `135.2×` faster query prefill!!)**, **`MeanGen = 303.0` vs Native `293.7` (`1.03×` — ZERO thought tax at `128k`!)**, **`53.2 s` total wall incl. `17.9 s` cold open + `1.42 s` live patch vs Native `135.7 s` (`2.55×` faster end-to-end wall!)**, `0` leaks, `0` cutoffs, Gate-1 bit-exact `0xf4e50c60e583c61b`!
    - `C1_modular_kvb_124k_syncfix` (full `124k` unpaged): `3/6`, `MeanGen = 2,128`, `180.1 s` — cleanly proving that unpaged independent `.kvb` loses cross-file DeltaNet `S` at `128k` (use Paged `24k` `.kvb` for virtual-memory overflow / multi-branch, and L1 Resident Patch Law #6 for active `<= 128k` repos!).
- **Stage 7A (`exp13_resident_10edit_compaction_stress.py`) Completed `10/10` (`100%`) PERFECT SWEEP (`03:27`):**
  - `10/10` waves PASSED over live HTTP `/v1/chat/completions` (`48,932` tok repo), **`0` stale leaks** across all `9` superseded wave tags, **`0` cutoffs**, **`MeanGen = 350.5`**, **`MaxGen = 914`**, **`58.5 ms` mean base TTFT**, **`66.4 s` total wall**.
  - Waves 4 & 5 deliberately overflowed `+256t` slack → `KVLinkServerState.patch_resident()` transparently auto-compacted (`2` compactions, `0` client errors!) → Waves 6–9 immediately returned to `680–691 ms` fast in-place patches (`637.8 ms` mean fast patch!).
  - Wave 10 `dpo_v4_nomoe` Skeptic LoRA audit PASSED (`368` tok) with **Gate-1 bit-exact `resident_hash = 0x97d85e04b53577d5`**!
- **Stage 7B (`exp14_multiturn_s2_conversation_proof.py`) Completed `8/8` (`100%`) VICTORY (`03:33`):**
  - Apples-to-apples 8-turn accumulating OpenAI `messages[]` conversation + Turn 4 live mid-chat repo patch (`554.5 ms`) + Turn 8 `dpo_v4_nomoe` Skeptic LoRA synthesis (`169` tok):
    - **`KVLink v0.3 (L1 Resident 40k + S2 Ring)`:** **`8/8` (`100%`)**, **`1,298.8 ms` total TTFT vs Native `41,418.2 ms` (`31.9×` faster prefill!)**, **`45.7 s` total wall incl. open & patch vs Native `94.5 s` (`2.07×` faster end-to-end!)**, **`MeanGen = 524.8` vs Native `813.1` (`1.55×` shorter!)**, `0` cutoffs, Gate-1 bit-exact!
    - `Native Append-Only`: `4/8` (missed `M4` mid-chat mutation; `M4` error reply poisoned subsequent `messages[]` turns).
- **Stage 8 (`exp15_loop_breaker_intervention.py` — Dylan's `<think>` Loop-Breaker 36-Trial Controlled A/B) Completed WITH MASSIVE VALIDATION (`03:57`):**
  - `I0_no_nudge` (control): **`2/9` (`22%`)** recovery, **`2` real `65,536`-token cutoffs**, `MeanGen = 14,975`, burned **`1,284.4 s` (`21.4 min`)**!
  - `I1_soft_nudge_natural` (`"Wait a minute — I'm stuck in a loop..."` inside `<think>`): **`5/9` (`2.5×`)**, **`9/9` escape**, `0` cutoffs, **`MeanGen = 235.8` (`63.5×` shorter)**, **`21.9 s` (`58.6×` faster)**!
  - `I2_nudge_plus_close_think` (nudge + `</think>`): **`8/9` (`89%`, `4.0×` control!!)**, **`9/9` escape**, `0` cutoffs, **`MeanGen = 32.4` (`462×` shorter!!)**, **`7.0 s` (`183.5×` faster!!)**!
  - `I3_soft_nudge_plus_skeptic_lora`: `5/9` + all `4/4` remaining turns emitted `read_file`/`exec_command` tool calls instead of guessing `null`!
- **Stage 8B (`kvlink_daemon.cpp` Live Online C++ `<think>` Loop-Breaker + `exp16_live_daemon_loop_breaker_e2e.py`) Completed `100%` SLAM-DUNK (`04:00`):**
  - Part 1 (Zero False Positives): **`4/4` normal multi-file queries PASS with `0` false-positive triggers** while `loop_breaker_mode = "nudge_close_think"` was armed.
  - Part 2 (Live Online Catch & Rescue on exact `s=901, 902` `65,536`-tok cutoff seeds): **`4/4` (`100%`) RESCUED, `0` cutoffs** — C++ 10-gram×4 detector fired automatically at **`token 48`**:
    - `"nudge_close_think"`: exact JSON (`88.0, 20.0`) in **`124` tokens (`677–698 ms` — `~930×` faster than `65,536` tok / `10.5 min`!!)**
    - `"soft_nudge"` (without forcing `</think>`): exact JSON in **`463–765` tokens (`3.2–5.5 s`)**!
- **Stage 9 (`exp17_external_repoqa_40q_showdown.py` — Full `40/40Q` External GitHub RepoQA up to `117.5k` tok) Completed — CHAMPAGNE GATE #1 SHATTERED (`04:35`):**
  - **`E2_resident_patch_law6` (L1 Checkpointed Resident Repo, `+256` live-editable slack + Slot-0 map):** **`39/40` (`97.5%`!!) exact function AND `39/40` (`97.5%`!!) strict full path+func** (`marshmallow` `10/10`, `Ciphey` `10/10`, `reactpy` `9/10`, **`psf/black` `117.5k` `10/10` at `860,795 tok/s` = `118×` faster than Native!!**), **`0/40` cutoffs**, **`MeanGen = 536.9` vs Native `750` (`1.40×` SHORTER than Native!)**, **`MaxGen = 2,329` vs Native `6,152`**, **`476,281 tok/s` avg `e2e` (`65.4×` faster than Native!)**, **`294.2 s` total wall for all 40Q including opening all 4 repos!**
  - `E1_modular_kvb_syncfix` (`pres_pen=0.0`, no micro-brick Law #5 merging on `44`-file `Ciphey`): `30/40` func / `26/40` strict, `0` cutoffs, `MeanGen = 3,784`, `1,623.4 s` — proving why L1 Resident Patch is the indisputable king for active whole-repo coding & retrieval!
- **Stage 10 (`exp18_external_swebench_resident_patch.py`) Fired Immediately (`04:35`, `task-1086`):** Running all `12/12` real external GitHub SWE-bench Verified (`sympy` + `django`) bugs on **L1 Checkpointed Resident Patch** with verbatim `SEARCH/REPLACE` applicability grading + `MeanGen`/`e2e_tps` comparison against GPU 0 Native (`MeanGen=10,288`, `7.7k tok/s`) & Modular `.kvb` (`MeanGen=18,885`, `209k tok/s`).
- **GPU 0 Sync (Read-Only):** GPU 0 completed `12/12` SWE-bench Verified (`codebench_swebench_12task_results.json` copied read-only into `experiments/results/`).
- **Stage 10 Complete (CHAMPAGNE GATE #1B CLEARED! — `05:05 EST`):** External SWE-bench Verified `12/12` (`sympy` + `django`) on **KVLink L1 Resident Patch + Law #6** ([stage10_swebench12_resident_receipt.json](../experiments/results/stage10_swebench12_resident_receipt.json)) finished with **`0/12` cutoffs**, **`125.4 ms` mean TTFT**, **`285,306 tok/s` avg `e2e` (`37.2×` Native `7,679 tok/s`)**, **`11/12` strict `### FILE:` (`12/12` = `100%` valid `SEARCH/REPLACE` + exact gold `touched_files` including `sympy-24066`'s fenced `python:sympy/physics/units/unitsystem.py` header!)**, and **`10/12` strict / `11/12` (`91.7%`) verbatim `SEARCH`-block match (`clean_apply_ok`)**!
- **Stage 12 Server Upgrade & Unit Tests (`05:03 EST`, zero-GPU while Stage 10 ran):** Implemented `ResidentDirectorySync` (`kvlink/watcher.py`) + `POST /kvlink/resident/open_dir`, `POST /kvlink/resident/sync_dir`, and automatic per-turn `auto_sync_dir` inside `/v1/chat/completions` (`kvlink/server.py` v0.3) — verified **`6/6` PASS** in `tests/test_kvlink_unit.py` and staged `exp20_live_disk_autosync_http.py` for GPU 1.
- **Stage 11 Launched (`05:05 EST` / active on GPU 1 at `08:08 EST`):** Running `exp19_external_lbv2_resident_patch.py` — full `12/12` external LongBench v2 Code head-to-head (`L0_native_prefill` vs `L2_resident_patch_law6`, `n_ctx=229376`, `max_new=65536`, official Qwen4 sampling) to complete the **External CodeBench Trifecta**.
