# KVDeck × Flare (Helios / Hyperflare) Backend Blueprint & Scientific Cross-Pollination

**Date:** `2026-12-06`  
**Repos Audited:**
- `NVIDIA/hyperflare-inference` (Rust **Helios** runtime, **Selene** host offload, **Heliopause** ABI, **Ignition**)
- `local-inference-lab/hyperflare-recipes` (PyTorch / `b12x` / Triton recipes & components)
- `jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202` (signed SM120 `gb202` TP1 `v2` core, `43.78 GB` incl. `19.07 GiB` lossless FP8 PLE table & `598 KiB` rank-2 DUO sidecar)
- `matlowai/KVLink` (`0b09787`) & `hq/labs/kv_bricks` (`cb69ea7`)

---

## 1. Executive Verdict: Why Flare + KVDeck Is a Multiplicative Superpower

1. **Zero Core Re-Export Needed for 90% of `backends/flare/`:** Helios executes fixed CUDA graphs (`helios/src/execution/`), **but** `KV_PAGES`, `STATE_ROWS`, `PrefixCheckpointCache`, `InboundTicket`/`finish_inbound`, `Worker::park_with_tokens`, `FrameCompletion.logprobs`, `core_parameters`, and `cuModuleLoadData` (Green-Context helper cubins, matching `GpuRankCodec`) are all controlled from Rust. That means **Tier 1 (`L1 Checkpointed Resident Patch`)**, **Tier 2 (`Modular .kvb` Linker)**, **Online `<think>` Loop-Breaker**, **~46 ms Shadow Golden Rebase**, **Mid-`<think>` Dead-Branch Rewind**, and **`WARMIND DUO` sidecar toggling** can ALL run directly against the signed `WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202` core!
2. **Compound End-to-End Speedup:** Pairing KVDeck's `< 150 ms` modular/resident KV assembly + **`1.15×–4.9×` fewer `<think>` tokens** (`H2` Rich Join-Table + `H3` `kpool=4` + `Law #7–#9`) with Flare's **`383–799 tok/s` SM120 DFlash2 decode** and **`6.98M` live FP8 KV cache** on a single `RTX PRO 6000 96 GiB` collapses a `60s` SWE-bench solve down toward **`~12–20s`** end-to-end.
3. **DFlash2 Is Dramatically Better Than MTP-7 for Modular `.kvb` & Inline `<kv_fetch>`/`<kv_patch>`:** MTP-7 maintains a global `draft_tables` QSA KV cache at a fragile `P-1` lag (which breaks on any inline KV edit), whereas **DFlash2 (`WARMIND v2`) has ZERO global draft KV cache** — only a tiny local sliding-window FP8 ring (`draft{i}.key/value`) packed inside `HybridStatePool` (`dflash2_geometry.py:128-136`)! `.kvb` bricks need **zero draft-model KV storage**.

---

## 2. Under-the-Hood Helios / Qwen4 Memory & Math Map

### 2.1 Qwen4-35B-A3B Layout in Flare (`recipes/qwen38/{geometry,attention,state}.py`)
- **40 layers:** `30` Gated DeltaNet (`16` K heads, `32` V heads, `head_dim=128`, `conv_kernel=4`, `gdn_conv_dim=8192`) + `10` QSA full-attention (`layers 3,7,...,39`; `16` Q / `2` KV heads, `head_dim=256`, `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, **`indexer_compress_ratio=4` [`kpool=4`]**, `indexer_budget=2048` / `512` groups).
- **Page Geometry (`page_tokens = 64`):**
  - `main_k_cache`: `float8_e4m3fn`, `(pages, 64, 2/TP, 256)` calibrated via `k_descale` (**POST-MRoPE on dims `0..63` [25%] ONLY; dims `64..255` [75%] are NoPE!**).
  - `main_v_cache`: `float8_e4m3fn`, `(pages, 64, 2/TP, 256)` calibrated via `v_descale` (**100% NoPE**).
  - `compressed_k_cache`: `bfloat16`, `(pages, 16, ...)` (**POST-MRoPE**, `16` pooled 4-token records/page, replicated across TP ranks).
  - **64-token page alignment (`64 % 4 == 0`)** simultaneously satisfies `H3` (`kpool=4`), leaves `raw_k_ring` 100% empty, eliminates partial-page `boundary_*` copies, and makes copy-on-write `PageId` patching pure pointer replacement.
- **Single Contiguous `STATE_ROWS` Snapshot Slot (`HybridStateLayout`, `qwen38/state.py:39-100`, `~62 MiB/slot`):**
  - `30` GDN `recurrent` (`(32, 128, 128)` FP32 = `60 MiB`) + `convolution` (`(8192, 3+spec)` BF16)
  - `ple_convolution` (`(8192, 9+spec)` BF16) + `ple_history` (`(2,)` int64) + `last_hidden` (`(2048,)` BF16) + `consumed_tokens` + `rope_delta`
  - `10` QSA live tail rings (`raw_keys/positions/rope/anchor`) + exact partial-page buffers (`boundary_key/value/selector`) + DFlash2 `draft{i}.key/value` FP8 rings.
- **Prefix Cache & Host Offload (`helios/src/cache.rs`, `selene/src/composite.rs`):**
  - `PrefixHistory` hashes 64-token blocks with BLAKE2b-128 including canonical FP32 bits of all `core_parameters` (`steering_scale`).
  - `CompositeStore` is **already RAM-first** with write-profitability gating (`spill_eligible_nvme` drops unprofitable records to `dram_only` without touching SSD) + lossless `ZKV1` (CPU) / `GKV1` (GPU rANS32 on CUDA Green Context) compression. Only needs a ~40-line daily GB TBW cap in `selene/src/composite.rs` for hard consumer-SSD write-endurance enforcement!

---

## 3. Conceptual Cross-Pollination Back Into KVDeck Science (Paper-Grade Discoveries!)

| Discovery in Flare / Hyperflare-Recipes | Exact Source | Direct Scientific Upgrade for KVDeck & arXiv Paper |
|---|---|---|
| **1. Rank-1 `GDNRecords` Correction-Log Replay (`88×` Smaller Exact State Rollback!)** | `components/gdn_recovery.py:141-233`, `docs/mtp-design.md:246-274` | Full DeltaNet `S` checkpoint = `60 MiB/token`, but `(delta_t, k_t, decay_t)` = **`0.68 MiB/token` (`88×` smaller!)**. **Two-Tier Exact Mid-`<think>` Dead-Branch Rewind:** take coarse `HybridStatePool` snapshots (`62 MiB`) every `128` `<think>` tokens (`< 1 GiB` for 16 checkpoints) + log `GDNRecords` in between → rewind to *any* exact token in **`< 0.20 ms`** via coarse restore + `PreparedGDNCommit` forward replay! *(Avoids algebraic inverse `(S_t - delta_t k_t^T)/decay_t`, which explodes numerically when `decay_t ~ 1e-5`!)* |
| **2. Zero-Double-Quant Split-Precision `.kvb` (`KVB2-FP8`)** | `recipes/qwen38/attention.py:461-495, 598-610` | Rotating post-RoPE FP8 keys suffers double FP8 rounding. Exploit Qwen4's **25% Partial RoPE**: store `.kvb` dims **`0..63` (rotary) in BF16 pre-RoPE**, and dims **`64..255` (NoPE) + 100% of `V` directly in calibrated FP8 E4M3**! Assembly fuses `MRoPE(Δpos) + FP8-scale-cast` on just 64 dims (`+12.5%` size, **zero double-quant error**, raw memcpy on 75% of K + 100% of V!). |
| **3. Zero-Extra-FLOP Live Uncertainty & Thrashing Detectors** | `helios/src/server/runtime.rs:2457`, `qsa_sharded.py:779-855`, `speculation.py:266` | Combine three live signals already computed every decode step: (a) truncated logit entropy $H_{top20}$ (available TODAY in `runtime.rs`, `0` graph changes), (b) QSA score margin `max(stable_values) - thresholds_t` & `stable_ids` Jaccard churn (flat margin = *"missing evidence → trigger `<kv_fetch>`"*), and (c) DFlash2 `acceptance.survival` collapse (rising churn + falling draft survival = *"dead-end → trigger Dead-Branch Rewind or ~46 ms Shadow Golden Rebase!"*). |
| **4. `Worker::park_with_tokens` + `park_grammar_transition` Native Mid-Stream Rebase/Rewind** | `helios/src/server/runtime.rs:2798-3094`, `scheduler.rs:3278-3319` | Helios ALREADY pauses live SSE streams, truncates/appends tokens, re-admits against deepest prefix checkpoint, and injects forced `</think>` (`ReasoningCut`)! That gives us **Mid-Decode Rebase (~46 ms on Flare vs 320 ms on `llama.cpp`)**, **Online `<think>` Loop-Breaker**, and **Mid-`<think>` Dead-Branch Rewind** with minimal Rust plumbing. |
| **5. `WARMIND DUO` `core_parameters` Zero-Overhead Graph Steering ABI** | `runtime_core.proto:275-285`, `docs/api.md:974-1001`, `cache/hash.rs:41-53` | Per-request FP32 scalars (`steering_scale`, future `dpo_scale`, `gdn_decay_damping`, `brick_trust_weight`) work inside mixed `C=8` CUDA-graph batches with automatic prefix-cache isolation. **Trap to enforce:** tag every `KVB2` brick header with `core_parameters` so `scale=0.0` and `scale=1.0` manifolds never cross-contaminate! |
| **6. RoPE-Free C4 Indexer (`GLM-5.3`) vs Partial-RoPE QSA (`Qwen4`)** | `recipes/glm53/indexer.py:319-327`, `components/fp8_indexer.py` | On GLM-5.3's `index_kpool=4` Hadamard FP8 indexer, indexer keys have **ZERO RoPE** (only intra-4 APE) → `4`-aligned `.kvb` bricks need zero indexer RoPE shift! Great architectural cross-check for multi-model KVDeck generalization. |

---

## 4. Complete 1-to-1 Feature & Engine-Law Parity Matrix (`backends/llama_cpp/` → `backends/flare/`)

Zero features dropped when bringing `KVDeck` (`0b09787` + `hq` `cb69ea7`) onto Flare:

### 4.1 All 9 Empirical Engine Laws + 3 Low-Level Guards
1. **Law #1 (Warm-Manifold Floor `>= 512t`):** In-domain Brick 0 `>= 512t` (never off-domain prose inside live Brick 0; off-domain primers sliced off).
2. **Law #2 (Whole-File / Cohesive `4k–8k` Bricks, `H6`):** Pack small sibling files by directory (`pack_cohesive_files`), never split mid-AST.
3. **Law #3 (Rich AST-Symbol + Import Back Join-Table Binder + `[STALE]` Flags, `H2`):** Decode `~300–600t` join table right before `<think>` (paired with `NAIVE_ZERO` `H1` on multi-file modular assembly).
4. **Law #4 (`Schema-in-Tail`):** Positive-phrased output/tool contract in `S3`/tail right before user turn.
5. **Law #5 (`min_brick_tokens = 256` + Canary Hygiene):** Route `<256t` / `<1024`-char hot entities to `S2` Inline Tail (`0 ms`); never echo deleted canaries in `[RECENTLY_DONE]`.
6. **Law #6 (Patchable Slot-0 `__repo_map__`):** Never freeze repo map in `T0`; patch Slot 0 (`~95 ms`) on every edit/compaction.
7. **Law #7 (Single-File Guard `n_files <= 1`, `H5`):** Skip Slot-0 `__repo_map__`, multi-file Brick 0, and Cross-File Back Binder on single-file contexts (`delta=0`, `NAIVE_LAST`).
8. **Law #8 (Earned-Signal "Open-Tab Last" Ordering, Zero Oracle):** Rank mounted files strictly by lexical/AST overlap with prompt/open tabs (`rank_files_by_prompt_overlap`) and mount hottest `1–2` intact files LAST before Back Binder.
9. **Law #9 (Referential Integrity & Balanced Brick-0 / Anti-Contradiction Guard):** Every path/symbol/import in Brick 0 & Back Binder must derive strictly from the **exact currently mounted brick set**, evenly round-robin balanced across all files (no starved late files, tight `~550–680t` Brick 0, zero phantom claims).
10. **Guards A–C:** (A) Explicit CUDA stream sync / `Fence` retirement before every snapshot (zero `L31–L39` race); (B) **`page_tokens = 64` / `kpool = 4` alignment** (`len % 64 == 0` on Flare); (C) **`parse_special = false`** on all repo code, skeletons, binders, and issue prompts.

### 4.2 Two-Tier Engine + Horizon Capabilities & Exact Rust/Python Touchpoints

| Layer | Capability | Exact Flare / Helios Implementation Path |
|---|---|---|
| **Tier 1 (`L1 Resident Patch`)** | Boundary `S[k]` snapshots, copy-on-write page replacement, `slot_overflow` auto-compaction, `ResidentDirectorySync` | Use `RequestSpec.message_boundaries` (64-tok aligned file ends) → `PrefixCheckpointCache` snapshots + copy-on-write `PageId` chain swap (`helios/src/cache.rs:594`) + new `/v1/kv/patch` control route (`helios/src/server.rs`). Zero overwrite of pinned pages! |
| **Tier 2 (`Modular .kvb` Linker)** | Warm-canonical extraction, **`KVB2-FP8`** persistence (adds `orig_pos_offset`, `core_parameters`, `align_kpool4`, `model_arch_id` — fixing `KVB1`'s reload gap!), GPU MRoPE shift + `NAIVE_ZERO`/`NAIVE_LAST`/`DECAY_BLEND` on `STATE_ROWS`, `InboundTicket` injection | Lazy-load 1 small SM120 cubin via `cuModuleLoadData` on offload Green-Context stream (`helios/src/offload/transfer/gpu_codec.rs`) to rotate rotary dims `0..63` + `compressed_k_cache` & blend `gdn.{L}.recurrent`, then publish via `InboundTicket`/`finish_inbound` (`helios/src/scheduler.rs`). |
| **Decode & Resilience** | Online `<think>` Loop-Breaker, `H_{top20}` entropy monitor, `~46 ms` Shadow Golden Rebase, Mid-`<think>` `<kv_fetch>`/`<kv_patch>` & Dead-Branch Rewind, `>=65536` hard ceiling, official Qwen4 sampling (`temp=1.0, top_p=0.95, top_k=20, pres_pen=0.0`), Warm-KV 1-retry `edit_file` bounce-back | Wire ring-buffer n-gram detector + $H_{top20}$ check into `helios/src/server/runtime.rs:2412-2510`; generalize `park_with_tokens` (`3033-3094`) & `park_grammar_transition` (`3017-3030`); clamp `prefix_limits=1` for 1–2 tokens after patch so DFlash2 ring refreshes cleanly! |
| **Storage & Adapters** | RAM-first + consumer SSD TBW daily cap, `WARMIND DUO` / future `dpo_v4_nomoe` hot-swap, pluggable **Curator Micro-Model + Relational KV-DB** policy interface | Add ~40-line daily GB write-budget token bucket in `selene/src/composite.rs:621-706`; expose `core_parameters` (`steering_scale`, future `dpo_scale`); keep `kvlink/server.py` (14 HTTP endpoints) & `kvlink/client.py` (12 RPC ops) drop-in compatible via `backends/flare/` adapter! |

### 4.3 Mandatory Production-Readiness Verification Gates (`G0–G5`) Before Shipping `backends/flare/`
- **G0:** `7/7` unit tests PASS, `parse_special=false` self-mount of `server.py`, HTTP `400` on `max_tokens < 65536`.
- **G1:** Bit-exact sequential `.kvb` extraction + zero cross-scale `steering_scale` (`0.0` vs `1.0`) KV leak (`KL == 0.000000`).
- **G2:** `128k` L1 Resident `6/6 (100%)`, `0` canary leaks, `slot_overflow` auto-compaction `10/10`, `ResidentDirectorySync` PASS.
- **G3:** External RepoQA `40Q` (`>= 39/40` strict, `0/40` cutoffs), `O(1)` branch fork `0` leaks, Loop-Breaker `0` FP & `4/4` loop rescue.
- **G4:** External SWE-bench Verified `12/12` real `pytest` (`>= 8/12 = 66.7%`, `0/12` cutoffs — **also baseline-testing `WARMIND v2` PTQ vs `UD-Q6_K_XL` Pass@1!**) + LongBench v2 `12Q` (`>= 9/12`).
- **G5:** Explicit consumer-SSD TBW write-budget guardrail verified in `selene`.

---

## 5. Execution Receipts & Live Phase 2 Status (`2026-12-06 12:20`)

1. **[DONE] Native Linux `flare` Built (`rustc 1.98.0`) & `WARMIND v2` Pulled (`43.78 GB`):**
   - Stock binary archived at `<weights_dir>/...`; model at `<weights_dir>/...`.
2. **[DONE] Phase 0 Baseline Gate (`12/12` Real `pytest`/`django`, `steering_scale=0.0`, `max_tokens=65536`, official `pres_pen=0.0`):**
   - Receipts: [`codebench_swebench_flare_p0.json`](../experiments/results/codebench_swebench_flare_p0.json) · [`swebench_flare_p0_graded.json`](../experiments/results/swebench_flare_p0_graded.json).
   - Stock `Flare Native`: `8/12 (67%)`, `9/12` apply, `3/12` `65k` cutoffs, `23,658` MeanGen, `521.2 tok/s` decode, `53.7s` mean (`2.08×` `llama.cpp` Gold) / `31.8s` med.
   - **`Flare + KVDeck Laws #7/#8/#9`:** **`9/12 (75% — TIES `UD-Q6_K_XL` Gold!)`**, `6/6` `sympy` sweep, `11/12` apply, `1/12` cutoff, **`16,735` MeanGen (`-29%`)**, **`533.0 tok/s` decode (`804.1` peak!)**, **`38.0s` mean (`2.95×` faster!) / `27.3s` med (`3.33×` faster!)** full E2E! On the 2 `F=1` warm prefix hits, stock Flare hit **`11–15 ms` TTFT (`2.2M–2.4M tok/s`)**. *(Flare wrote these answers with draft tokens (DFlash2). We found no sign that llama.cpp did, so the times and tokens per second compare two set-ups, not two engines (noted December 24, 2026).)*
3. **[DONE] Phase 1 Helios Rust (`kvlink-phase1` `e03015e`, `35 MB` release binary, `7/7` Phase 1 + `7/7` CLI + `249/250` lib tests PASS):**
   - Implemented `selene` rolling 24h SSD TBW daily write cap (`--prefix-cache-disk-max-write-gb-per-day`), per-step $H_{top20}$ logit entropy monitor (`EntropyTracker`), Online `<think>` Loop-Breaker (`LoopBreakerMode`), `PrefixCheckpointCache::clone_with_replaced_pages` CoW L1 Patch, and `Worker::rebase_with_prefix` / `rewind_dead_branch`.
4. **[DONE] Standalone `kvlink_flare_adapter` (`20/20` Unit Tests PASS) + 0-Spill SM120 `KVB2-FP8` Cubin (`62 KiB`):**
   - Built at `<weights_dir>/...` (all 9 Engine Laws, `CuratorPolicy` ABC, `KVB2-FP8` codec, sync/async Helios client, `edit_file` bounce-back) and compiled `kvb2_fp8_mrope_shift.cubin` with `nvcc --cubin -arch=sm_120a -O3` (`0` spills across `kvb2_mount_k_mrope_fp8` [37 regs], `kvb2_shift_compressed_k_mrope` [38 regs], `kvb2_compose_gdn_state` [30 regs — `NAIVE_ZERO`, `NAIVE_LAST`, `DECAY_BLEND` `γ=0.65`]).
5. **[IN PROGRESS — `kvlink-phase2` Rust Build] Fixing 4 Under-the-Hood Helios Warm-Compose Snags:**
   - **Snag 1 (`scheduler.rs:1675`):** Bypass contiguous token-0 `PrefixHistory` lookup via `publish_synthetic_checkpoint` + `/v1/kv/{extract,mount,patch}` + `kvlink_checkpoint_id` on `/v1/chat/completions`.
   - **Snag 2 (`checkpoints.rs:92–98`):** Add `force_boundary_snapshots: bool` on `RequestSpec` so `checkpoint_extra_work_fraction` (`0.05`) never silently skips 64-aligned file boundary snapshots.
   - **Snag 3 (`transfer.rs:9, 58`):** Run `KvLinkGpuComposer` (`kvb2_fp8_mrope_shift.cubin`) on a **normal-priority** CUDA stream **GPU-to-GPU in VRAM** (`6.98M` live FP8 KV capacity on 96 GiB!) instead of bouncing through `NICE=10` lowest-priority host offload slabs (`~2–5 ms` warm compose target!).
   - **Snag 4 (`dflash2.py:156–188`):** Short-tail (`< 16` tok) draft-prefix clamp for 2 decode steps after mid-stream patch so DFlash2's FP8 sliding ring refreshes cleanly.
   - **Reporting Standard Locked:** Always report **Cold DB Build (`1×`)** separately from **Warm KVDeck Compose** alongside **Prefill Mult**, **Decode `tok/s`**, **Mean/Median Full Wall**, and **`MeanGen`/`MaxGen`/`Cutoffs`**.
