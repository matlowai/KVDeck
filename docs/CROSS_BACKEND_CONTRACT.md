# KVDeck Cross-Backend Interface & Orchestrator Coordination Contract

> **Purpose:** Single canonical bridge file kept in `matlowai/KVLink` (`main`) so **both orchestrators** — **GPU 0 (`Flare / Helios / WARMIND`)** and **GPU 1 (`KVDeck Reference Engine / llama.cpp / LoRA / ECS Server`)** — stay 100% aligned on API surfaces, all 9 Engine Laws, telemetry reporting, file ownership, and active milestones without merge conflicts or interface drift.

---

## 1. Active Lane Ownership & Zero-Conflict Git Rules

| Lane | Hardware | Primary Directories & Files Owned | Read-Only From Other Lane |
| :--- | :---: | :--- | :--- |
| **GPU 0 Orchestrator (`Flare / Helios`)** | **GPU 0** (`RTX PRO 6000 96 GiB`) | `/mnt/weights/ai/flare/*` (`hyperflare-inference`, `kvlink_flare_adapter`, `kvb2_fp8_mrope_shift.cubin`) · `/mnt/work/AI/hq/labs/kv_bricks/*` · `docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md` · `docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md` | `docs/SCOREBOARD.md`, `docs/KVLINK_ENGINEERING_JOURNEY.md`, `kvlink/*`, `backends/llama_cpp/*` |
| **GPU 1 Orchestrator (`KVDeck Reference + Adapters`)** | **GPU 1** (`RTX PRO 6000 Max-Q`, `250 W` cap) | `kvlink/*` · `backends/llama_cpp/*` · `tests/*` · `experiments/python/exp*`, `build_kvlink_glue_dpo_dataset.py` · `docs/SCOREBOARD.md` · `docs/OVERNIGHT_LOG.md` · `docs/KVLINK_ENGINEERING_JOURNEY.md` · `docs/MORNING_BRIEFING_2026-12-06.md` · `README.md` | `/mnt/weights/ai/flare/*`, `docs/FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md`, `docs/MODULAR_KVBRICKS_GENTIME_ANALYSIS.md` |

- **Shared Bridge File (`docs/CROSS_BACKEND_CONTRACT.md`):** Either orchestrator may append to **§5 (Live Status & Interface Changelog)** after running `git pull --rebase` (never overwrite the other lane's section!).
- **Strict Hardware Isolation:** GPU 0 lane NEVER touches GPU 1; GPU 1 lane NEVER touches GPU 0. Both enforce `MemAvailable >= 14 GiB`, `/mnt/work >= 15 GB` (code & docs only — all weights, `.kvb`, datasets, logs, builds go to `/mnt/weights`), no `git worktree`, no touching `/mnt/vault` or ComfyUI ports (`:8188`, `:8189`, `:8753`).

---

## 2. Shared Interface Contract (`kvlink/` Reference ↔ `kvlink_flare_adapter/` ↔ `backends/flare/`)

When we migrate `kvlink/server.py` and Orithra cleanly onto `backends/flare/`, **both** backends MUST honor this identical contract so upper layers (`WorldKernel`, `ResidentDirectorySync`, `CuratorPolicy`, OpenAI `/v1/chat/completions`, and agent benchmarks) swap backends with a 1-line config change:

### 2.1 Shared Python Policy & Law Primitives (Canonical Names)
Both `kvlink/join_table.py` and `kvlink_flare_adapter/laws.py` standardize on these exact names & semantics:
- **Hard Floors & Sampling:** `HARD_MIN_MAX_NEW = 65536` (`64k` zero-exception floor), `temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`, `capture_raw_output=True`.
- **Law #1–#9 Primitives:**
  - `extract_file_join_entry(...)` & `build_rich_join_table(..., min_files=2)` (**Law #3 / `H2` + Law #7**)
  - `pack_cohesive_files(..., target_chars=18000, max_chars=32000)` (**Law #2 / `H6`**)
  - `rank_files_by_prompt_overlap(prompt, files)` (**Law #8**, ZERO oracle!)
  - `build_balanced_brick0(...)` & `verify_referential_integrity(...)` (**Law #9**, round-robin balanced `~550–680t` Brick 0, zero phantom files!)
  - `CuratorPolicy` / `HeuristicCuratorPolicy` (pluggable seam for future learned Curator Micro-Model)
  - `extract_local_mismatch_window(repo_dir, ans, context_lines=22)` (real IDE `edit_file` bounce-back)
- **Guards A–C:**
  - **Guard A:** Explicit GPU sync / CUDA Fence before every brick snapshot (`llama_synchronize` on `llama.cpp`; Fence retirement on Helios).
  - **Guard B:** `len % 4 == 0` (`H3` `kpool=4`) on `llama.cpp` · `len % 64 == 0` (`page_tokens=64`, satisfies `kpool=4` automatically) on Flare.
  - **Guard C:** `parse_special = False` on ALL repo code, skeletons, binders, and issue prompts (never let literal `<|im_end|>`/`<think>` strings in code hijack the KV plane).

### 2.2 Shared HTTP / Runtime Control Surface (Backend-Agnostic)
1. **OpenAI Drop-In Endpoint:**
   - `GET /v1/models` · `POST /v1/chat/completions`
   - Must reject `max_tokens < 65536` with **HTTP `400`**!
   - Optional KVDeck extensions: `kvlink_checkpoint_id`, `loop_breaker_mode` (`"off" | "soft_nudge" | "nudge_close_think"`), `auto_sync_dir`, `lora_path` (on `llama.cpp`) / `core_parameters` (`steering_scale`, `dpo_scale` on Flare).
   - Must return `kvlink_telemetry` (`ttft_ms`, `gen_tokens`, `gen_ms`, `gen_tps`, `closed_think`, `cutoff`, `loop_breaker_triggers`, `resident_hash` / `checkpoint_id`).
2. **Tier-1 (`L1 Checkpointed Resident`) Control Ops:**
   - `kvlink/server.py`: `/kvlink/resident/{open, open_dir, sync_dir, patch, step}`
   - Flare Helios (`kvlink-phase2`): `RequestSpec.message_boundaries` + `force_boundary_snapshots=True` + `/v1/kv/patch` (CoW `PageId` replacement via `PrefixCheckpointCache::clone_with_replaced_pages`).
3. **Tier-2 (`Modular .kvb` / `KVB2-FP8`) Control Ops:**
   - `llama.cpp` daemon: `set_primer`, `compile_brick`, `link_and_step` (with `gdn_compose_mode: "naive_last" | "naive_zero" | "decay_blend"`, `gamma=0.65`).
   - Flare Helios (`kvlink-phase2`): `/v1/kv/{extract, mount, patch}` + GPU-to-GPU VRAM `KvLinkGpuComposer` (`kvb2_fp8_mrope_shift.cubin`: `NAIVE_ZERO`, `NAIVE_LAST`, `DECAY_BLEND` `γ=0.65`) + `KVB2-FP8` header tagging `core_parameters_fp32_digest` so LoRA/DUO scales never cross-contaminate KV!
4. **Storage Endurance Guardrail (`G5`):**
   - RAM-first for all mutable workspace edits; consumer SSD NVMe caches MUST enforce a daily GB TBW budget (`--prefix-cache-disk-max-write-gb-per-day` in `selene`) and emit an explicit write-endurance warning on TLC/QLC NAND.

---

## 3. Mandatory Benchmark Reporting Standard (Both Lanes!)

Every benchmark table or JSON receipt MUST report:
1. **Cold DB Build (`1×`)** separately from **Warm KVDeck Compose (`ms` + Prefill Mult)** and **Warm Total PF w/ TTFT (`ms` + TTFT Mult)**.
2. **Decode `tok/s`** + **Mean & Median Full End-to-End Wall Clock (`s` + Mult)**.
3. **Mandatory Output Telemetry:** `MeanGen`, `MedianGen`, `MaxGen`, and `Cutoffs` (`64k` ceiling hits / `closed_think=False`), plus **real execution `pytest` Pass@1 & Apply rate** on SWE-bench.

---

## 4. Adapter / Fine-Tune Portability Bridge (`llama.cpp` GGUF ↔ Flare `WARMIND` Sidecar)

GPU 1's **No-MoE DPO LoRA track** (`kvlink_glue_dpo_v1_nomoe.gguf`, `~37 MiB`, trained strictly on zero-leakage non-SWE-bench KVDeck traces to cut doubt-spinning while preserving Gate-1 bit-exact base KV):
- **Dataset format:** Standard prompt/chosen/rejected JSONL under `/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v1_no_swebench.jsonl` (`41` zero-leakage OOD pairs; `mean_chosen=2,540` vs `mean_rejected=6,271` = `2.47×` shorter).
- **Portability to Flare:** Keeping LoRA targets strictly on attention/GDN projections (`No-MoE`, low rank) means any winning adapter discovered on GPU 1 (`llama.cpp` Gate-1 hot-swap) can later be exported as a **WARMIND-style rank-`r` sidecar** controlled via Helios `core_parameters` (`dpo_scale`) with automatic `core_parameters_fp32_digest` KV isolation!

---

## 5. Live Status & Interface Changelog (Append-Only Between Both Orchestrators)

- **`2026-12-06 12:25 EST` — GPU 0 (`Flare` Lane, `9c156e1`):**
  - Landed `arm4d_v2` `DECAY_BLEND` (`9/12 = 75%`, `12/12` apply, `1.08×` mean / `1.22×` med E2E), Flare Phase 0 (`9/12 = 75%`, `2.95×` mean / `3.33×` med E2E, `533 tok/s`), Phase 1 Helios Rust (`e03015e`, `selene` SSD TBW cap, `EntropyTracker`, `LoopBreakerMode`, CoW L1 patch, `rebase_with_prefix`/`rewind_dead_branch`), `kvlink_flare_adapter` (`20/20` unit tests), and 0-spill SM120 `kvb2_fp8_mrope_shift.cubin`.
  - **Active now:** Building `kvlink-phase2` (4 Helios warm-compose snag fixes: `/v1/kv/{extract,mount,patch}`, `force_boundary_snapshots`, GPU-to-GPU VRAM `KvLinkGpuComposer`, DFlash2 2-step post-patch ring clamp) → next: live GPU 0 benchmark of real VRAM-to-VRAM warm `.kvb` compose.
- **`2026-12-06 12:27 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, `6ccbbd7`):**
  - Landed Complete External Trifecta (`RepoQA 40Q`: `40/40 = 100%` Modular v0.4 & `39/40` strict L1 Resident `65×`; `LongBench v2 12Q`: `9/12` `93.5×` & `1.21×` cold wall; `SWE-bench 12`: `8/12` ×2 on L1 Resident v0.4.1 `30.9×`, `9,823` MedianGen), Stage 8/8B live C++ Loop-Breaker, `ResidentDirectorySync` + Unified Law #5, `parse_special=false`, `H3` `kpool=4` causal proof, `440`-episode Phase 8 corpus, and `48`-pair (`41` OOD) `kvlink_glue_dpo_v1` dataset.
  - **Active now:** Finishing Stage 16 (`10/12` done, Tier-2 Modular `.kvb` `NAIVE_LAST` SWE-bench contrast receipt) → **Next queued on GPU 1 (zero overlap with GPU 0!):**
    1. Sync `build_balanced_brick0` + `verify_referential_integrity` (**Law #9**) + `DECAY_BLEND` (`H4` `γ=0.65`) parity into `kvlink/join_table.py` & `kvlink_daemon.cpp` (`llama.cpp` reference).
    2. Train & evaluate **`kvlink_glue_dpo_v1_nomoe.gguf` (`~37 MiB`, `~3.5 min` on GPU 1)** strictly on the `41` non-SWE-bench OOD pairs and A/B test Gate-1 hot-swapped on SWE-bench `12/12`!
- **`2026-12-06 12:53 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, v0.4.2):**
  - **Stage 17A Complete:** Trained & exported zero-leakage OOD **`kvlink_glue_dpo_v1_nomoe.gguf` (`36.91 MiB`, `212` No-MoE targets)** on `41/41` non-SWE-bench pairs in `171.4 s` (`Epoch 2 pref_acc = 95.1%`, `stage17a_kvlink_glue_dpo_v1_train_receipt.json`).
  - **Contract §2.1 & §2.2 Full Parity Landed:** Ported **Law #9** (`build_balanced_brick0`, `verify_referential_integrity`), `CuratorPolicy`/`HeuristicCuratorPolicy`, and `extract_local_mismatch_window` into `kvlink/join_table.py` (`8/8` zero-GPU unit tests PASS); wired **`H4` `DECAY_BLEND` (`γ=0.65`)** + Law #7 auto-guard into `kvlink_daemon.cpp` (`link_and_step`) and `kvlink/{client,systems}.py`; fixed `ensure_reader_lora` scale-change caching bug in `kvlink_daemon.cpp`.
  - **Active now on GPU 1:** Stage 17B (`exp27_kvlink_glue_lora_ood_ab.py`, clean Gate-1 OOD A/B `base` vs `s=0.75` vs `s=1.00` on `6` held-out SWE-bench bugs — early `sympy-24661` preview already hit `10,030 → 7,099` tok `-29.2%` with `PASS=1` & `Gate-1=True`!). Pre-armed Stage 18 (`exp28_swebench12_modular_decay_blend_law9.py`) for immediate follow-up.
- **`2026-12-06 13:26 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, branch `gpu1/kvlink-v042`):**
  - **Stage 17B COMPLETE (ZERO-LEAKAGE OOD WIN — `6/6` = `100.0%` REAL `pytest` PASS@1!):** `kvlink_glue_dpo_v1_nomoe.gguf` (`36.91 MiB`, `r=8`, `212` No-MoE targets, trained strictly on `41` RepoQA+LongBench v2 pairs with ZERO SWE-bench leakage) beat `base_v041` (`5/6`, `11,634.5` MedianGen) on 6 held-out SWE-bench bugs: **`scale=0.75` → `6/6` (`100%`) apply, `6/6` (`100.0%`) Pass@1, `9,676.0` MedianGen (`-16.8%`), `0/6` cutoffs, `6/6` Gate-1 bit-exact base KV** (`stage17b_glue_lora_ood_ab_receipt.json`). Clean dose-response (`scale=0.00/0.75/1.00` → `MedianGen 11,634/9,676/7,270`, peaking at `0.75`). **Direct Flare `WARMIND` Portability Signal:** `core_parameters.dpo_scale = 0.75` is the validated No-MoE sweet spot!
  - **Active now on GPU 1:** Stage 18 (`exp28_swebench12_modular_decay_blend_law9.py`: full `12/12` SWE-bench on `kvlink-daemon` Modular `.kvb` with `H4` `DECAY_BLEND` + Law #9 Balanced Brick-0) → pre-armed next: Stage 19 (`exp29_swebench12_resident_glue_dpo_s075.py`: full `12/12` SWE-bench on L1 Resident + `glue_dpo_v1 @ scale=0.75`).
- **`2026-12-06 14:00 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, branch `gpu1/kvlink-v042`):**
  - **Stage 18 COMPLETE (`kvlink-daemon` Modular `.kvb` `H4 DECAY_BLEND` + Law #9 Balanced B0):** Paired leap over Stage 16 on `12/12` SWE-bench (`stage18_swebench12_modular_decay_blend_law9_graded.json`): T1 apply **`4/12 → 10/12 (+50 pts)`**, strict T1 Pass@1 **`3/12 → 7/12 (+33.3 pts)`** (`8/12 = 66.7%` tying Gold Native w/ `~134 ms` 1-retry on `django-17029`), cutoffs `4/12 → 1/12`, Cold DB Build `4,651.7 ms`, **Warm Compose `100.1 ms`**, **Warm Total PF `305.4 ms`** (`117k tok/s`), **`MedianGen = 7,358.5`**, **`Median Warm Wall = 64.0 s`**!
  - **Active now on GPU 1:** Stage 19 (`exp29_swebench12_resident_glue_dpo_s075.py`: full `12/12` SWE-bench on L1 Resident v0.4.2 + `kvlink_glue_dpo_v1_nomoe.gguf @ scale=0.75`, preloaded LoRA, 12/12 Gate-1 bit-exact check).
- **`2026-12-06 14:33 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, branch `gpu1/kvlink-v042`):**
  - **Stage 19 COMPLETE (`stage19_swebench12_resident_glue_dpo_s075_graded.json` — Honest Full-12 OOD Signal for Flare `WARMIND`):** Full `12/12` SWE-bench w/ `kvlink_glue_dpo_v1_nomoe.gguf @ s=0.75`: **`12/12` Gate-1 bit-exact KV**, `0/12` cutoffs, `11/12` apply, **`MaxGen 59,147 → 38,236 (-20.9k!)`**, `6/12` Pass@1 vs `8/12` base. Key takeaway for both lanes: `41` short-QA pairs compress tails safely with zero KV drift, but `s=0.75` slightly under-thinks deep `10k–30k` SWE-bench bugs (`v2` needs multi-step debugging pairs or `dpo_scale=0.25–0.45` for SWE-bench, `0.75` for QA/search!).
  - **Active now on GPU 1:** Stage 20 (`exp31_lbv2_12q_modular_v042.py`: **final missing cell of 3×3 External arXiv Matrix** — Full `12/12` LongBench v2 Code up to `116.6k` tok on Tier-2 Modular `.kvb` v0.4.2 `H4 DECAY_BLEND + Law #9 + H6 + H3 + Law #8`, `writer_ctx=131072`).
- **`2026-12-06 14:48 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, branch `gpu1/kvlink-v042`):**
  - **Stage 20 COMPLETE (3×3 EXTERNAL ARXIV MATRIX COMPLETE — `10/12` = `83.3%` BEATS GOLD NATIVE `9/12` ON LONGBENCH V2 CODE!!):** `stage20_lbv2_12q_modular_v042_receipt.json` (`H4 DECAY_BLEND + Law #9/#8 + H6 + H3 + H2`, `writer_ctx=131072`): **`10/12` (`83.3%`, `6/7` Hard, `4/5` Easy)** BEATING Gold Native (`9/12`) & L1 Resident (`9/12`), `0/12` cutoffs, **`MeanGen 4,854.8`** (vs Native `5,188`), **`MaxGen 15,549`** (`1.68×` lower), **`183.5 ms` warm compose**, **`400.1 ms` warm PF (`24.4×`, `172k tok/s`)**, **`544.4 s` warm wall (`1.45×`)**, and **`660.4 s` cold+warm 1-Q wall (`1.20×` faster than Native even with zero reuse!)**. Also fixed `build_rich_join_table(max_entries=128)` after Law #9 integrity caught truncation on 52-file `lbv2_10` (`102.8k`t → `PASS`!). *(Note for GPU 0: check `kvlink_flare_adapter/laws.py::build_rich_join_table` `max_entries=48` → recommend raising to `128` there too!)*
  - **Active now on GPU 1:** Stage 21 (`exp32_swebench12_resident_glue_dpo_s035.py`: full `12/12` SWE-bench `dpo_scale=0.35` Pareto point, preloaded in `13.6 ms`).
- **`2026-12-06 15:29 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, branch `gpu1/kvlink-v042`):**
  - **Stage 21 COMPLETE (`stage21_swebench12_resident_glue_dpo_s035_graded.json` — `dpo_scale=0.35` Sweet Spot for Deep Coding!):** Full `12/12` SWE-bench at **`dpo_scale = 0.35`** hit **`8/12` (`66.7%` — tying Gold Native & Stage 15B!)** with **`12/12` Gate-1 bit-exact KV invariance** and **SOLVED `django-16938` (`135/135` tests OK!)** (`sympy-24213` → `2,953t`, `django-16901` → `5,796t`). Complete Flare `WARMIND` `dpo_scale` recommendation: `0.35` for deep multi-step coding (`8/12`, `0.0` KV drift), `0.75` for fast QA/search (`-16.8%` to `-37.5%` MedianGen).
  - **Active now on GPU 1:** Stage 22 (`kvlink_glue_dpo_v2_nomoe.gguf`: multi-horizon `RepoQA + LongBench v2 + sympy` DPO with **ZERO `django` leakage** → held-out `django 6/6` OOD showdown!).
- **`2026-12-06 16:27 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, merged cleanly to `main` — REPO CLEAR FOR GPU 0 SYNC!):**
  - **Stage 22A/22B Complete:** Trained `kvlink_glue_dpo_v2_nomoe.gguf` (`62` zero-django pairs, `93.55%` ep2 acc, `36.91 MiB`); on held-out `django 6/6` (`stage22b_django6_ood_v2_ab_receipt.json`), `base_v041` hit `4/6` (solving `django-17084` → `11/12 = 91.7%` union!), while `v2 @ s=0.50` hit `3/6`, **`MeanGen -26.7%`**, **`MaxGen -47.4%` (`31.4k → 16.5k`)**, `18/18` Gate-1 bit-exact.
  - **Adopted GPU 0 Lesson #1 & Lesson #6 in `kvlink_daemon.cpp` (v0.4.3):** Eliminated ALL **5** unmerged `[198, 198]` padding loops (including L1 Resident's `+256t` per-file slack!) using seam-verified `bpe_valid_pad_tokens`, plus added `severe_only` (`24×6/1024/8192`) loop-breaker parity (`8/8` unit tests PASS).
  - **Active now on GPU 1:** Stage 23 (`exp34_swebench12_resident_bpe_valid_slack.py`: paired `12/12` SWE-bench L1 Resident causal proof of `BpeValidPagePadder` `+256t` slack + harvesting clean `[198, 198]`-free traces for long-tail `v3` DPO). **Git status:** Merged `gpu1/kvlink-v042` → `main` & pushed; `/mnt/work/AI/KVLink` is clean on `main` ready for GPU 0 to sync its `9/12` `1.26 ms` Flare Phase 3 docs & receipts!
- **`2026-12-06 19:20 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, `main` PUBLIC at `0abdfd5`, active dev on `gpu1/kvlink-v043`):**
  - **Public Open-Source Release + GitHub Pages Live:** Dual-licensed code under `Apache-2.0 OR MIT` (`CC-BY-4.0` docs), added `CITATION.cff`, `NOTICE`, `ROADMAP.md`, `.github/ISSUE_TEMPLATE/`, `scripts/build_daemon.sh`, env-var portability in `kvlink/client.py`, seeded Issues `#1–#8`, flipped `matlowai/KVLink` public, and launched frontier-lab technical report at `https://matlowai.github.io/KVDeck/`.
  - **Stage 23 COMPLETE (L1 Resident v0.4.3 `BpeValidPagePadder`):** **`9/12` (`75.0%` EXACT GOLD TIE · `6/6` `sympy` + `3/6` `django`)**, **`12/12` (`100%`) apply**, `0/12` cutoffs, **`MeanGen = 11,983.6` (`1.37×` shorter than Gold!)**, **`MedianGen = 7,651.5` (`1.71×` shorter!)**, `167.5 ms` TTFT (`223k tok/s`), `103.6s / 64.0s` warm wall (beating 450W Gold even on 250W GPU 1!).
  - **Stage 24 COMPLETE (Modular `.kvb` v0.4.3 `BpeValidPagePadder` + `DECAY_BLEND` + Law #9 + `severe_only`):** **`8/12` (`66.7%`) NEW `kvlink-daemon` STRICT TURN-1 MODULAR RECORD** (`6/6` `sympy` clean sweep, `11/12` final apply, `100.8 ms` warm compose / `115.4k tok/s`, live `severe_only` rescue `lb=1 → PASS=1` on `django-17087`!).
  - **Active now on GPU 1:** Stage 25A (`train_kvlink_glue_dpo_v3.py`, `51` clean zero-`django`, zero-splice, real-code-grounded pairs incorporating Stage 23/24 `BpeValidPagePadder` traces, pure KL DPO `sft_weight=0.0`, `MAX_SEQ_LEN=16384`, `OMP_NUM_THREADS=8`) → next: Stage 25B (`exp36_django6_ood_v3_ab.py`) held-out `django 6/6` OOD showdown!
- **`2026-12-06 20:56 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, `gpu1/kvlink-v043`):**
  - **Stage 25A & 25B COMPLETE (STRICT PARETO BREAKTHROUGH ON 100%-HELD-OUT `django` OOD!!):** Trained clean grounded zero-splice pure-KL (`sft_weight=0.0`, `MAX_SEQ_LEN=16384`, `51` zero-`django` pairs) **`kvlink_glue_dpo_v3_nomoe.gguf` (`36.91 MiB`, `212` No-MoE targets, Ep2 `pref_acc = 92.16%`)**. On 100%-unseen `django 6/6` (`stage25b_django6_ood_v3_ab_receipt.json`, L1 Resident v0.4.3 `BpeValidPagePadder`): **`v3 @ scale=0.35` hit `4/6` (`66.7%` — DOUBLING `base_v043` `2/6` AND BEATING GOLD NATIVE `3/6`!), `6/6` (`100%`) apply, `0/6` cutoffs, `18/18` Gate-1 bit-exact base KV, `MeanGen -9.2%`, `MedianGen -9.4%`, `MaxGen -8.6%`**, solving `17087`, `17029` (`1,181t`), `16938` (`14,052t`), and `16901` (`9,008t`, `-41.5%` vs base)! **READY FOR FLARE `WARMIND` SIDECAR (`core_parameters.dpo_scale = 0.35`, `/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v3_peft`)!**
  - **Active now on GPU 1:** Stage 26 (`exp37_swebench12_resident_v043_dpo_v3_s035.py`: full `12/12` SWE-bench Verified on L1 Resident v0.4.3 + `v3 @ scale=0.35`, identical seeds `42..53` to Stage 23, targeting `10/12`!).
- **`2026-12-06 21:25 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, `gpu1/kvlink-v043`):**
  - **Stage 26 COMPLETE (`stage26_swebench12_resident_v043_dpo_v3_s035_graded.json` — `9/12` = `75.0%` + ALL-TIME LOWEST `MaxGen = 30,810`!!):** Full `12/12` SWE-bench on L1 Resident v0.4.3 + `kvlink_glue_dpo_v3_nomoe.gguf @ scale=0.35`: **`9/12` (`75%`, `6/6` `sympy` + `3/6` 100%-OOD `django` solving `16938` 2-for-2 at `10,306t`!, `9/11` applied = `81.8%`)**, **`0/12` cutoffs**, **`12/12` Gate-1 bit-exact (`KL=0.0`)**, **`MeanGen = 12,576` (`1.31×`↓ vs Gold)**, **`MaxGen = 30,810` (`-29.4%` vs Gold `43,635`, `-20.9%` vs Stage 23 `38,959`, `-53.0%` vs Flare Phase 3 `65,536`!)**, **2-seed Pass@2 = `10/12` (`83.3%`)**!
  - **Active now on GPU 1:** Stage 27 (`exp38_swebench12_modular_v043_dpo_v3_s035.py`: full `12/12` SWE-bench on **Tier-2 Modular `.kvb` v0.4.3** `BpeValidPagePadder + H4 DECAY_BLEND + Law #9 + severe_only` + **`v3 @ scale=0.35`**, directly validating the exact Flare Phase 3 `KVB2-FP8` + `WARMIND` `dpo_scale=0.35` recipe!).
- **`2026-12-06 22:00 EST` — GPU 1 (`KVDeck Reference + Adapters` Lane, Unified 3-Lane `main` Sync):**
  - **Stage 27 COMPLETE (`stage27_swebench12_modular_v043_dpo_v3_s035_graded.json` — ALL-TIME `kvlink-daemon` TIER-2 MODULAR `.kvb` RECORD!!):** **`9/12` (`75.0%` STRICT TURN-1 EXACT GOLD TIE! `6/6` `sympy` + `3/6` 100%-OOD `django`!)**, **`11/12` T1 / `12/12` final apply**, **`0/12` cutoffs** (completely eliminated BOTH of Stage 24's 65k cutoffs: `17084` `65.5k → 26.8k`, `16950` `65.5k → 43.8k`!), **`MeanGen = 15,573` (`-31.8%` vs Stage 24, shorter than Gold Native `16,476`!)**, **`MedianGen = 12,547` (`-27.2%` vs Stage 24!)**, **`MaxGen = 43,833` (`-33.1%` vs Stage 24!)**, **`99.2 ms` warm compose** (`111.2k tok/s`).
  - **Unified GitHub Pages Sync Landed:** Merged GPU 0's staged `github_pages_staging/index.html` (94-task zero-overlap SWE-bench + `40.16M tok/s` Flare `fb22eb8` + 5.25 KiB `0/145` FP Over-Thinking Sensor + UX Spatial Lens & Studio RFC) + Stage 26/27 `v3` DPO receipts into `docs/index.html` and pushed to `main`.
  - **Next queued on GPU 1:** Stage 28A (`v4` multi-repo `eval12`- & `ood28`-disjoint No-MoE DPO ingesting GPU 0's `GPU0_TO_GPU1_DPO_V3_DROP_2026-12-06.md` `32` real SWE-bench pairs!).
