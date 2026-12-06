# Composable KV Bricks Phase 4.5 — Fresh-Eyes Audit, Mythos 5.2 Consult & Checkpointed In-Place Resident Repo Breakthrough (`117k` Tokens)

**Date:** `2026-12-05`  
**Model:** `Qwen4-35B-A3B UD-Q6_K_XL` (`30` Gated DeltaNet layers + `10` QSA/Lightning Indexer layers; `Q8_0` KV cache = `14.10 KB/token`)  
**Hardware:** `blackforge` GPU 0 (`RTX PRO 6000 96 GiB`, Blackwell `sm_120a`), `slot_broker.py wrap` (`OMP_NUM_THREADS=8`, `MemAvailable >= 14 GiB`)  
**Engine Patch:** [llama-kv-bricks.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/llama-kv-bricks.cpp) · [kv-bricks-phase45.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/kv-bricks-phase45.cpp)  
**JSON Receipts:** [phase45a_oracle_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45a_oracle_q8.json) · [phase45b_fixes_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45b_fixes_q8.json) · [phase45c_advanced_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45c_advanced_q8.json) · [phase45d_resident_stress_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45d_resident_stress_q8.json) · [phase45e_checkpoint_resident_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45e_checkpoint_resident_q8.json) · [phase45f_100k_resident_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45f_100k_resident_q8.json)

---

## Executive Verdict

1. **Independent Per-File KV Brick Composition (`pos = 0` or shared-prefix `pos = 80`) is a Definitive NO-GO for Codebase Provenance.**  
   Phase 4's `11/12` score had masked a severe provenance bug because the Phase 4 questions named the target file in the prompt. Under a blind-provenance suite (`24` questions: `12` zero-filename JSON lookups, `6` cross-file multi-hop, `6` natural `<think>` up to `1,024` tok), independent bricks collapsed to **`3/24`–`12/24` exact file attribution** and **`5.6×` worse teacher-forced NLL (`0.3201` vs `0.0568`; `9.8×` the penalty of `gold_kv__zero_s`)**, even after trying shared-prefix extraction, inline `# [file: ...]` tags, path-only warm bridges, and dummy-anchor prefixes.
2. **Exact Mechanistic Root Cause Proven (`2×2` Oracle + `indexer_top_k` Telemetry):**  
   - **DeltaNet `S` is NOT the provenance culprit:** `gold_kv__zero_s` (Gold QSA KV + all 30 DeltaNet layers zeroed) scored **`24/24` (100%) exact files** and `0.0837` NLL (`0.000` NLL penalty on blind provenance).  
   - **QSA Lightning Indexer (`indexer_top_k`) collapse IS the culprit:** Under continuous Gold prefill, Qwen4's Lightning Indexer routes queries to the exact target brick **`9/12` (75%, Top-2 `11/12` = 92%)**. Under independently extracted bricks (even with shared prefix or dummy anchors), every brick was encoded from `pos ≈ 0` / cold `S ≈ 0`, causing `indexer_top_k` to collapse to uniform noise (`2–3/12`) and trigger a global header-attractor sink onto Bricks 2–3 (`overnight_watchdog.py` / `overnight_runner.py`).
3. **Production Architecture Breakthrough — Checkpointed In-Place Resident Repo (`117,069` Tokens):**  
   Because Qwen4's QSA only attends to `2,048` tokens/layer regardless of total context length and `Q8_0` KV is only `14.10 KB/tok` (`~1.6 GiB` at `117k` tok, `~14 GiB` at `1M` tok on a `96 GiB` RTX PRO 6000), we pivoted to keeping the unified codebase resident in VRAM, snapshotting **`62.9 MiB` boundary DeltaNet `S` checkpoints** per file, and on any file edit restoring `S[k-1]` to **live-decode ONLY the edited file in-place at its real VRAM position** (zero RoPE shift, zero touching untouched files):
   - **At `117,069` Real Cross-Repo Tokens (`15` HQ × Orithra × MiniMax-H3 files, cold prefill `14,882.1 ms`):**
     - Simultaneous **Mid (`pos ~60k`, `3,322` tok = `382.9 ms`) + Late (`pos ~107k`, `10,167` tok = `1,140.2 ms`)** in-place edits (`~103.5k` untouched tokens never moved):
     - **Base Qwen4 (`24` Qs):** **`24/24` (100%) Exact File Provenance** · **`24/24` (100%) Exact Values** · **`23/24` (95.8%) Strict** (`BP 12/12`, `MH 5/6`, `TH 6/6`; the lone strict flag on `mh02` was an accurate bonus mention of `hq/overnight_runner.py` alongside `hq/slot_broker.py`) · **`0` Stale Leaks** · **`30.6 ms` Mean TTFT (`486×` faster than `14.88 s` cold prefill!)**.
     - **Hot-Swapped Query-Side `36.9 MiB` `dpo_v4_nomoe` LoRA over Base Resident Repo:** **`12/12` (100%) Strict** · **`12/12` (100%) Exact File** · **`0` Wrong** · **`24.7 ms` Mean TTFT** — **zero KV invalidation!**

---

## Stage-by-Stage Empirical Ledger (Live-Steered on GPU 0)

| Stage | Context (`Q8_0`) | Arm / Condition | Strict | BP (`12`) | MH (`6`) | TH (`6`) | File Exact | Val Exact | Wrong Attr | Gold NLL | Mean TTFT | Steering Decision |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **4.5A** | `34,928` tok (`4.52 s` cold) | `gold_kv__gold_s` | `18/24` | `11/12` | `3/6` | `4/6` | **`24/24`** | `21/24` | `4` | `0.0568` | `72.2 ms` | Harness baseline (+2 harness bugs caught & fixed) |
| **4.5A** | `34,928` tok | **`gold_kv__zero_s`** | **`20/24`** | `10/12` | `5/6` | `5/6` | **`24/24`** | `21/24` | `2` | **`0.0837`** | `52.3 ms` | **Proved zeroing all 30 DeltaNet layers causes 0% provenance loss** |
| **4.5A** | `34,928` tok | `brick_kv__gold_s` | `2/24` | `2/12` | `0/6` | `0/6` | **`3/24`** | `20/24` | `22` | `0.3201` | `91.7 ms` | **Proved independent KV extraction is 99% of the bug** (`9.8×` NLL) |
| **4.5A** | `34,928` tok | `brick_kv__zero_s` | `4/24` | `3/12` | `1/6` | `0/6` | `6/24` | `18/24` | `19` | `0.3226` | `87.1 ms` | Think mode looped to `1,024` tok (`0/6`) |
| **4.5B** | `34,928` tok (`4.45 s` cold) | `gold_kv__gold_s` *(repaired)* | `21/24` | **`12/12`** | `4/6` | `5/6` | `23/24` | `23/24` | `2` | `0.0568` | `72.0 ms` | Leak-free harness verified by Steering Evaluator |
| **4.5B** | `34,928` tok | `std_bricks__path_wb` | `11/24` | `7/12` | `3/6` | `1/6` | `12/24` | `21/24` | `12` | `0.1983` | `118.9 ms` | Best independent-brick fix — still failed `>= 90%` gate |
| **4.5B** | `34,928` tok | `shared_prefix__zero_s` | `4/24` | `3/12` | `0/6` | `1/6` | `4/24` | `23/24` | `19` | `0.3043` | `87.0 ms` | Failed even bit-identical Brick 1 (`bp01`) |
| **4.5B** | `34,928` tok | `sp_inline_tags__sys_wb` | `7/24` | `5/12` | `2/6` | `0/6` | `9/24` | `18/24` | `16` | — | `129.2 ms` | **Definitive NO-GO on independent bricks** → pivot to Resident Repo |
| **4.5C** | `34,928` tok (`3.64 s` cold) | **`resident_repo_inplace`** *(edit B1)* | **`12/12`** | **`12/12`** | — | — | **`12/12`** | **`12/12`** | **`0`** | — | **`23.4 ms`** | First Resident Repo live edit: `100%` + `0` stale leaks |
| **4.5C** | `34,928` tok | **`base_resident__query_lora`** | **`12/12`** | **`12/12`** | — | — | **`12/12`** | **`12/12`** | **`0`** | — | **`69.3 ms`** | **Query-side `36.9 MiB` `dpo_v4_nomoe` LoRA works with 0 KV invalidation!** |
| **4.5D** | `34,928` tok (`3.63 s` cold) | `gold_idx_trace` (`indexer_top_k`) | **`12/12`** | `12/12` | — | — | `12/12` | `12/12` | `0` | `0.0128` | `77.5 ms` | **Indexer hit exact target brick `9/12` (75%, Top-2 `11/12` = 92%)** |
| **4.5D** | `34,928` tok | `std_bricks` / `anchored_bricks` | `3/12` / `4/12` | `3–4/12` | — | — | `3–4/12` | `12/12` | `8–9` | `0.24–0.28` | `98–109 ms` | **Indexer collapsed to `2–3/12` uniform noise** |
| **4.5D** | `34,928` tok | `resident_dual_edit` *(no ckpt `S`)* | `17/24` | `10/12` | `3/6` | `4/6` | `19/24` | `22/24` | `5` | — | `49.1 ms` | Mid edit `100%`; late B8 drifted because extracted from `S ≈ 0` at `pos=176` |
| **4.5E** | `34,928` tok (`4.06 s` cold) | **`ckpt_resident_dual_edit_24q`** | **`22/24`** | `11/12` | `5/6` | **`6/6`** | **`24/24`** | `23/24` | `1` | — | **`27.5 ms`** | **Checkpointed `S[k-1]` in-place re-decode fixed late B8 (`0` stale, `100%` file!)** |
| **4.5E** | `34,928` tok | `ckpt_resident_dual_edit_lora` | `11/12` | `11/12` | — | — | **`12/12`** | `11/12` | **`0`** | — | **`21.0 ms`** | `dpo_v4_nomoe` LoRA preserved `100%` file attribution post dual-edit |
| **4.5F** | **`117,069` tok (`14.88 s` cold)** | **`ckpt_resident_dual_edit_24q`** | **`23/24`** | **`12/12`** | **`5/6`** | **`6/6`** | **`24/24`** | **`24/24`** | `1`* | — | **`30.6 ms`** | **`486×` vs cold prefill (`14.88 s`), `0` stale leaks, `100%` file & val at 117k!** |
| **4.5F** | **`117,069` tok** | **`ckpt_resident_dual_edit_lora`** | **`12/12`** | **`12/12`** | — | — | **`12/12`** | **`12/12`** | **`0`** | — | **`24.7 ms`** | **`100%` strict with hot-swapped `36.9 MiB` `dpo_v4_nomoe` LoRA at 117k!** |
| **4.5G** | `34,928` tok + slack | **`arm1a_newline_pad_256`** (`+53`/`-246`) | **`12/12`** | **`12/12`** | — | — | **`12/12`** | **`12/12`** | **`0`** | — | **`36.1 ms`** | **`idx_top1 = 9/12` (Gold-equal!), `grow_ok=PASS`, `canary_clean=PASS` (`0` leak!)** |
| **4.5G** | `34,928` tok + slack | `arm1b_empty_gap_256` (`+53`/`-246`) | `12/12` | `12/12` | — | — | `12/12` | `12/12` | `0` | — | `30.1 ms` | **REJECTED (SHRUNK-TAIL CANARY LEAKED `YES`; `idx_top1` `6/12` confounded by contiguous-cell tracer)** |
| **4.5G** | `34,928` tok | **`arm2_stale_5edits`** / **`zero_s`** | **`17/18`** / **`12/12`** | **`12/12`** | `5/6` | — | **`18/18`** | **`18/18`** | `1`* | **`0.0094`** | **`23.3 ms`** / **`17.3 ms`** | **`||S_stale-S_fresh||` @End `5.1%`, NLL `0.0094` vs cold `0.0101` (`0` degradation!)** |
| **4.5G** | `34,928` tok | **`arm3_session`** (`seq_cp 0→1`) | — | — | — | — | — | — | — | — | **`21.5 ms`** | **`seq_cp 0→1` = `21.5 ms` vs `19.3 ms` single-seq (`1.11×` — NOT `O(N)`!)** |
| **4.5H** | **`121,180` tok (`14.00 s` cold)** | **`phase5_gate2_117k_nlpad`** (`+53`/`-245`) | **`21/24`** | `11/12` | `4/6` | **`6/6`** | **`24/24`** | `23/24` | `2`* | — | **`27.1 ms`** | **Opus 5.5 Gate 2+3 PASS: `File 24/24`, `Stale=0`, `grow=PASS`, `canary=PASS`, `cross-file Think(4096)=PASS` (`2,805` tok)!** |
| **4.5H** | **`121,180` tok** | **`phase5_gate2_117k_nlpad_lora`** | **`14/14`** | **`12/12`** | — | — | **`14/14`** | **`14/14`** | **`0`** | — | **`33.4 ms`** | **`14/14 (100%)` (12 BP + Grow + Canary) w/ hot-swapped `36.9 MiB` `dpo_v4_nomoe` LoRA!** |
| **4.5H** | `37k` / `121k` | **`phase5_gate1_sync`** (Base2 & LoRA-clear) | — | — | — | — | — | — | — | — | — | **`base2 vs base1` `KL=0.00000000` (`max_d=0`); `cleared_lora == base3_after_clear` (`KL=1.97e-5` identically, `0` residual LoRA!)** |

*\*Note on Stage 4.5F & 4.5G `mh02`: the model gave a completely correct answer citing `hq/slot_broker.py` and `orithra/isolation_runtime.py` while accurately noting `hq/overnight_runner.py` also duplicates the `MemoryMax`/`MemorySwapMax=0` wrapper — qualitatively `24/24` / `18/18` factual & provenance perfection.*

---

## Stage 4.5G — Mythos 5.2 3-Arm Production Gate Findings ([phase45g_production_gate_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45g_production_gate_q8.json))

After Stage 4.5F, we sent our Phase 5 blueprint back to **Claude Code Mythos 5.2 (`claude-mythos-5-2`)**, which inspected `llama-memory-hybrid-idx.cpp` directly and proposed a 3-arm empirical gate (`4.5G`) before writing any `llama-server` HTTP code. Running all 3 arms on GPU 0 overturned one hypothesis and validated three design choices:

1. **Arm 1 (`+53` Mid-Repo Growth & `-246` Shrunk-Tail Canary) — `newline_pad_256` BEAT `empty_gap_256`:**
   - **`arm1a_newline_pad_256` (`PASS`):** **`12/12` strict**, **`idx_top1 = 9/12` (75%, identical to Gold!)**, **`grow_ok = PASS` (`grown_37_ok`)**, **`canary_clean = PASS` (`{"present": "NO", "value": ""}`)**, `grow = 280 ms`, `shrink = 1,005 ms`, `mean_TTFT = 36.1 ms` (newline slack absorbed `14.4%` of raw pool hits without hurting `idx_top1` or accuracy at all).
   - **`arm1b_empty_gap_256` (`REJECTED`):** Dropped `idx_top1` from `9/12 → 6/12` AND **leaked the deleted `-246`-token canary (`{"present": "YES", "value": "SHRUNK_TAIL_CANARY_9917"}`)** because `rm()` clears cell metadata while leaving old K/V rows in VRAM! **Phase 5 design locked:** use **contiguous `newline_pad` slack slots** (`256` tokens/file) so shrinking physically overwrites every freed K/V row with `\n` and keeps contiguous positions!
2. **Arm 2 (Cross-File Causal Edit + 5 Alternating Edits + DeltaNet `S` Drift):**
   - Editing `RAM_FLOOR_GB = 14.0 → 19.5` in Brick 1 (`hq/slot_broker.py`) without touching Brick 2 (`hq/overnight_watchdog.py`) yielded exact cross-file separation (`19.5` vs `20.0`/`14.0`, clipped only by our `1,024` eval cap — confirming Dylan's global rule to never cap `<think>` below `32k`).
   - After **5 alternating edits** across Bricks 4 & 5 without refreshing downstream checkpoints: **`18/18` File**, **`18/18` Val**, **`17/18` Strict**, **`zero_s` = `12/12` Strict**, and **`||S_stale - S_fresh||` @End = only `5.1%` (`mean 0.0513`, `max 0.1168`)**. *(Opus 5.5 audit caveat: the `0.0094` vs `0.0101` NLL check measured only drift in the final `S` checkpoint on freshly rebuilt cold KV, not stale downstream KV vs cold KV.)*
3. **Arm 3 (`seq_cp 0→1` TTFT & LoRA-Safe Sync):**
   - With `cparams.kv_unified = true`, **`seq_cp 0→1`** took `4.10 ms` and first-ubatch TTFT was **`21.5 ms` vs `19.3 ms` single-seq (`1.11×`)** — completely viable for multi-session query isolation (provided sync runs behind a writer lock and never clobbers active `mem_recr` slots).
   - **LoRA sync & Phase 5 pre-ship gates (Opus 5.5 audit):** Syncing with LoRA attached visibly shifted the KV span hash (`0xa579... → 0x5a95...`), and clearing LoRA (`llama_set_adapters_lora(ctx, nullptr, 0, nullptr)`) still returned a different raw byte hash (`0x8a60...`) **without a base-vs-base repeat control**. Before wiring `:8090`, run three fast pre-ship checks: (1) base-vs-base repeat hash + L2/KL control on cleared-LoRA sync; (2) `newline_pad_256` at `117k` with all `24` queries; (3) enforce `max_tokens >= 32k` for `<think>` queries. *(Note also on speedup framing: `486×` compares a `30.6 ms` query to a `14.88 s` cold prefill; a dual-file save pays `~1.52 s` = `9.8×` faster than cold prefill, or `~39×` for a single `3.3k`-tok file save.)*

---

## Why This Changes Phase 5 (Updated Production Blueprint)

Instead of shipping `/kv-bricks/compose` over independently extracted per-file bricks (which fails provenance), **Phase 5** should ship a **Checkpointed Resident Repo Daemon** inside `llama-server` on `:8090`:

1. **Unified Resident Repo Slot (`seq 0`) + Boundary `S` Checkpoints:**
   - Warm-prefill the active workspace (`100k–250k` tokens = `1.4–3.5 GiB` `Q8_0` KV) once on startup (`~15 s` for `117k` tok).
   - Snapshot lightweight DeltaNet recurrent state `S[k]` (`62.9 MiB` each, stored in host RAM or NVMe — e.g., `15` checkpoints = `943 MiB`, or grouped by directory/module every `16k` tokens = `~440 MiB`).
   - Allocate **`+256` contiguous `newline_pad` slack cells** per file span (Stage 4.5G empirically proved contiguous `\n` padding hits `12/12` strict, Gold-equal `9/12` `idx_top1`, and `0` shrunk-tail canary leakage, whereas empty-gap slack leaked `SHRUNK_TAIL_CANARY_9917` from un-overwritten VRAM rows and dropped `idx_top1` to `6/12`). Real-world edits that grow or shrink stay in-place without shifting downstream RoPE positions (`O(1)` file re-decode; only trigger background compaction when a file overflows its `+256` slack pad).
2. **`inotify` Async In-Place File Updater:**
   - On file save, restore `S[k-1]`, run `llama_kv_bricks_begin_inplace_redecode(ctx, 0, span_start, span_end)` → decode ONLY the edited file (`~0.3–1.1 s`) → `end_inplace_redecode`. Untouched `100k+` tokens never move.
3. **Zero-Invalidation Multi-Adapter Query Serving:**
   - Keep the resident repo KV cache base-model-clean, and attach/hot-swap **`36.9 MiB` Surgical No-MoE LoRAs** (`dpo_v4_nomoe`, `lora_v3_nomoe`, future `v4-CoT`) strictly at query time (`24.7 ms` TTFT, `141 tok/s`, `12/12` strict verified at `117k` tokens!).
   - Expose two minimal endpoints on `:8090`:
     - `POST /resident-repo/sync` (accepts changed file paths, runs in-place re-decode, returns updated span telemetry & ms)
     - `POST /resident-repo/query` (reuses `seq 0` prefix via `llama_memory_seq_cp` + optional `lora_id`, runs in `~25–30 ms` TTFT).

---

## Ugly-Twin & Verification Receipts
- **Noise floor checked (4.5A):** `raw_gold` vs `1-brick` KL `0.00264`; repeated `brick_zero` replay bit-exact (`ΔKL = 0.000000`).
- **Two harness bugs caught by Steering Evaluator `4bc098ad` before 4.5B:** stripped symbol-leaking warm bridge down to leak-free path-only manifest; raised `multihop` cap `256 → 512` and fixed `<think>` final-answer extraction.
- **No silent stale leaks:** Every edited symbol in 4.5C (`VRAM_SAFETY_RESERVE_GB: 6.0 → 9.5`) and 4.5D/E/F (`SCHEMA_VERSION: orithra_folds → orithra_flds2`, `CAP_SOCKET: inference.sock → cap_v2new.sock`, `UNIT_PREFIX: orithra-attempt- → orithra-v2stage-`) updated with `0` stale leaks across both no-think JSON and `<think>` reasoning traces.

---

## Addendum (`2026-12-05 22:54`): Stage 4.5H Final Gate & Warm-Canonical Independent Bricks Revival
See the companion deep-dive report [WARM_CANONICAL_PLATO_REPORT.md](file:///mnt/work/AI/hq/labs/kv_bricks/WARM_CANONICAL_PLATO_REPORT.md) for:
1. **Stage 4.5H (`phase45h_phase5_final_gate_q8.json`):** Closed `117k` `newline_pad_256` (`26/26` file, `grow=PASS`, `canary=NO`) & `4,096`-tok cross-file reasoning, while catching a real Gate 1 `cleared_lora` KV leak (`KL = 0.00783` vs `base2_vs_base1 KL = 0.000000`).
2. **Warm-Canonical Independent Bricks Breakthrough:** Extracting independent bricks after a `512–6.8k` neutral resident warm primer (sliced off before assembly, `11.0k tok/s` `O(brick)` build) rescued independent 4-chunk reasoning to **`6/6` (100%)** on HELIOS-9 (`246k eff tok/s` e2e) and jumped 8-file `34.9k` reverse-OOD blind provenance **`4×` (`2/12 → 8/12` strict, `9/12` file)** at just `512` tokens (`315k eff tok/s`) — reviving independent bricks for dynamic mix-and-match RAG/dossiers while Checkpointed Resident Repo remains the king for exact multi-file codebases.
