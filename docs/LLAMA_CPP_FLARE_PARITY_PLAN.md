# `llama.cpp` ↔ `Flare / Helios` KVLink Feature-Parity Plan & Implementation Guide

> **Branch / Isolated Workspace:** `/mnt/weights/ai/kvlink/work_llama_parity` (`feat/llama-cpp-flare-parity`, cloned cleanly from `matlowai/KVLink` `origin/main @ 955e288`)
> **Execution Mode:** 100% CPU-only / zero-GPU build & test (GPUs 0 & 1 are busy with live `@gpu0` Harbor/Helios and `@gpu1` Stage 30/31B/32 runs).
> **Portability Guarantee:** Every Blackwell (`sm_120a`) / CUDA optimization is strictly compile-time & runtime guarded with seamless fallback to standard `llama.cpp` CPU/Metal/Vulkan/ROCm/older-CUDA paths — zero regressions for non-Blackwell users.

---

## 1. Live Multi-Agent Environment — Things to Watch & Do-Not-Touch Boundaries

Checked live at `2026-12-07 23:51 EST` via `scan_blackforge.py` and `/tmp/kvlink_tri_sync/bus.jsonl`:

| Active Lane / Resource | Live State | Hard Boundary (DO NOT TOUCH) |
| :--- | :--- | :--- |
| **`@ux` (`KVLink` main repo)** | Holds write lease (`seq 148`) on `/mnt/work/AI/KVLink` (`8` dirty files: `kvlink/studio/{guardrails,kernel}.py`, `studio/shell.js`, `studio/skins/{chronicler,code_ide}/*`, `studio/studio-sdk.js`, `tests/test_studio_unit.py`). | **Never write** inside `/mnt/work/AI/KVLink`, never alter `/tmp/kvlink_tri_sync/repo_lease.json`, and **avoid editing files `@ux` is modifying** (isolate our new Studio adapter in a brand-new `kvlink/studio/llama_adapter.py` + brand-new `tests/test_llama_parity_unit.py`). |
| **`@gpu1` (`llama_exp` + GPU 1)** | Running Stage 30 (`aider-polyglot`, `81+/96`) on GPU 1 (`37.1 GiB` VRAM, `237 W`); about to rebuild `/mnt/weights/ai/kv_bricks/llama_exp/build/bin/libllama.so` + `/mnt/weights/ai/kvlink/build/kvlink-daemon-microloop` for Stage 31B (`Qwen3.8-27B`) → Stage 32 (`ood28` Seed 2). | **Never touch GPU 1**, never write inside `/mnt/weights/ai/kv_bricks/llama_exp` or `/mnt/weights/ai/kvlink/build/`. Only read headers from `llama_exp` if needed; put all our builds in `/mnt/weights/ai/kvlink/work_llama_parity/build/`. |
| **`@gpu0` (Helios + GPU 0)** | GPU 0 allocated (`94.9/95.6 GiB` VRAM) running Helios `6bab03c` + Harbor / `R1-0` / `Exp F3`. | **Never touch GPU 0** or `/mnt/weights/ai/flare/*`. |
| **`@comms`** | Syncing public docs (`README.md`, `ROADMAP.md`, `docs/index.html`, `docs/CROSS_BACKEND_CONTRACT.md`). | Avoid editing top-level public marketing docs on this branch; keep our new docs self-contained in `docs/LLAMA_CPP_FLARE_PARITY_PLAN.md`. |
| **Disks, RAM & EPYC 9554** | `/mnt/work`: `59 GB` free (`97%` WARN) · `/mnt/weights`: `227 GB` free · RAM: `49.7 GiB` free · `git worktree` is blocked by global pre-tool hook (`2026-10-09`). | Put our isolated clone + builds on **`/mnt/weights`** (`34 MB` clone, zero `/mnt/work` pressure). Cap all CPU compile/test jobs at **`OMP_NUM_THREADS=8`**, `MAX_JOBS=4`, and verify `MemAvailable >= 14 GiB`. |

---

## 2. Workstream Breakdown & Implementation Instructions

### WS1 — C++ Engine Safety, Complete Upstream Patch & Full KVB3 v3.0 Parity
**Files:**
- `backends/llama_cpp/patches/llama_cpp_hooks.patch`
- `backends/llama_cpp/engine/kvlink_kvb3_io.h` *(new portable header-only KVB3 + CRC32C + BLAKE2b-128 + `O_DIRECT` + GDSF/TBW library, shared by engine, daemon, and zero-GPU C++ tests!)*
- `backends/llama_cpp/engine/llama-kv-bricks.cpp`

**Key Deliverables:**
1. **Complete `llama_cpp_hooks.patch`:** Include all 7 modified upstream `llama.cpp` files (`src/CMakeLists.txt`, `src/llama-context.h`, `src/llama-kv-cache.h`, `src/llama-kv-cells.h`, `src/llama-kv-cache.cpp`, `src/llama-memory-hybrid-idx.h`, `include/llama.h`) so a clean `llama.cpp` checkout patches and compiles out of the box.
2. **Fix EPYC 9554 32-Thread Hazard:** Replace `default_brick_threads()` (`min(hw, 32)`) with `kvlink_brick_threads()` reading `KVLINK_THREADS` / `OMP_NUM_THREADS`, defaulting to **`8`** (never silently launching 32 CPU threads).
3. **Configurable `DECAY_BLEND` `gamma` + Stripped-Brick Safety:**
   - Add `llama_kv_bricks_compose_ex(..., float decay_gamma, ...)` (existing `compose_with_state` delegates with `0.65f` for 100% ABI compatibility).
   - Track `bool state_stripped` + `uint32_t orig_pos_offset` + `Kvb3Identity` on `llama_kv_brick`; reject stripped tail under `NAIVE_LAST` or all-stripped under `DECAY_BLEND` (matching Helios HTTP `409` semantics).
   - Add `llama_kv_brick_strip_state(...)` and `llama_kv_brick_get_meta(...)` C API helpers.
4. **Full C++ KVB3 v3.0 Read + Write + Fail-Closed Identity + Portable `O_DIRECT`:**
   - Implement portable RFC 7693 **BLAKE2b-128** (zero external libs) + runtime-dispatched **Castagnoli CRC32C** (SSE4.2 on x86_64 via `__builtin_cpu_supports("sse4.2")` / ARM64 CRC32 / portable lookup table fallback).
   - Implement `llama_kv_brick_save_kvb3(...)`: atomic `.tmp → fsync → rename`, 4 KiB alignment, `IDX_K`-first section order (`TOKENS → IDX_K → HOT_GROUPS → ATTN_K → ATTN_V → RECR_B → RECR_A → RECR_R → PLE_P`), header + per-section CRC32C, BLAKE2b-128 `payload_hash`, `orig_pos_offset`, and 4-tuple identity (`encoding_id=1`, `model_arch_id`, `primer_hash`, `params_hash`).
   - Fix `parse_kvb3_buffer` + add `llama_kv_brick_load_kvb3_ex(...)`:
     - **Fix bug:** Populate `s_dim`, `h_v`, `h_k` from KVB3 section dims/payloads so KVB3 bricks work as brick 0 in `compose_with_state`.
     - Verify BLAKE2b-128 `payload_hash` and fail-closed 4-tuple `KvbIdentity` (returning distinct status codes: `KVB3_ERR_CORRUPT` → `400`, `KVB3_ERR_IDENTITY_MISMATCH` → `409`).
     - Portable Linux `O_DIRECT` parallel `pread` (≤4 threads, 4 KiB-aligned staging slab) with automatic fallback to buffered `pread` on macOS/Windows/tmpfs. Return real `read_ms`, `verify_ms`, `idx_k_contiguous`, `idx_k_offset`, `idx_k_bytes`.
   - Fix `llama_kv_brick_extract` Guard A gap (`llama_synchronize(ctx)` before GPU→host copy).

---

### WS2 — Portable Blackwell (`sm_120a`) / CUDA Fast-Path Layer (Zero Breakage for Non-Blackwell)
**Files:**
- `backends/llama_cpp/cuda/kvlink_cuda_fastpath.h` *(portable C ABI header; no-op fallback when `KVLINK_ENABLE_CUDA` is unset)*
- `backends/llama_cpp/cuda/kvlink_cuda_fastpath.cu` *(compiles cleanly across Ampere `sm_80`, Ada `sm_89`, Hopper `sm_90`, and Blackwell `sm_120a`)*
- `scripts/build_daemon.sh` *(optional `--with-cuda` / `KVLINK_CUDA_ARCHS="80;89;90;120"` support; default stays portable CPU-link against `libllama.so`)*

**Portability Guardrails (MUST FOLLOW):**
- **Zero hard lock-in to `sm_120a`:** Guard FP8 hardware intrinsics (`__nv_cvt_float_to_fp8` / `__nv_fp8_e4m3`) behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890` with clean software fallback below SM 89.
- **Runtime dispatch + kill switch:** `kvlink_cuda_caps()` queries `cudaGetDeviceProperties`; if no CUDA device, unsupported dtype, or `KVLINK_DISABLE_CUDA_FASTPATH=1`, every entrypoint returns `false` and the engine transparently uses `llama.cpp`'s generic `memory_update(false)` / CPU path (works identically on Metal, Vulkan, ROCm, CPU, and older NVIDIA GPUs).
- **Kernels ported from Flare's design:**
  1. `kvlink_cuda_compose_gdn_f32`: Vectorized `float4` weighted linear combination for `DECAY_BLEND` directly in GPU VRAM (`sm_70+` through `sm_120a`), eliminating the CPU `parallel_for` bottleneck.
  2. `kvlink_cuda_shift_k_span_f16` / `bf16` / `fp8_e4m3`: Span-scoped, rotary-dim-only (`[0..rotary_dim)`) MRoPE `(11, 11, 10)` + NeoX RoPE shift operating **only** on `[start_cell, start_cell + n_tokens)` instead of dequantizing/shifting the entire 131k K cache.

---

### WS3 — `kvlink_daemon.cpp` Feature Parity (Reasoning Loop Control, Wait-Fork Governor, Tiering & Streaming)
**Files:**
- `backends/llama_cpp/engine/kvlink_reasoning_guards.h` *(new portable header containing `MicroLoopMLP`, `MicroLoopMonitor`, `Phase1EarlyWarning`, `WaitForkGovernor`, and `GdsfRamAndTbwPolicy` — directly unit-testable in C++ with zero GPU!)*
- `backends/llama_cpp/daemon/kvlink_daemon.cpp`

**Key Deliverables:**
1. **Merge `kvlink_daemon_microloop.cpp` Cleanly:**
   - Per-step `H_top20` / `top1_p` / `top1_gap` (`compute_logits_top20_stats`), `5.25 KiB` `MicroLoopMLP` (`24→32→16→1`, hot-swappable per-language JSON weights `python|js-ts|rust`), unified `VERBATIM_MIN_TOKENS = 24576` safety net across BOTH heuristic and micro-loop paths, and optional `trace_bin_path`.
   - **Phase-1 `2k`/`4k` Early-Warning Telemetry:** Emit `phase1_nov8_2k/4k` and `phase1_h20_2k/4k` inside `kvlink_loop` JSON.
   - **Opt-In R1-0 Conditional `\n\n → Wait` Fork Governor:** Dynamic tokenizer resolution of newline (`\n`, `\n\n`) and Wait/Hold (`Wait`, ` Wait`, `Hold`, ` Hold`) tokens; when `t >= 2048`, previous token was newline, and `p_raw(Wait/Hold) < 0.80`, apply `logit_bias = -2.0` directly on live logits before sampling (sparing high-conviction `p >= 0.80` error catches!).
   - Replace benchmark-hardcoded nudge text with neutral configurable `nudge_text`.
2. **Full Lifecycle & Tier-3 Governance Ops in Daemon:**
   - `list_bricks`: Returns per-brick metadata + RAM/disk/VRAM arena stats (`GET /v1/kv/bricks` parity).
   - `evict_bricks`: `brick_ids` / `prefix` / `all` / `delete_files`.
   - `offload_bricks` & `reload_bricks`: Host RAM ↔ NVMe KVB3 with `strip_state`, **`SSD=OFF` default** (`--nvme-offload-dir` required, else `ssd_disabled` → HTTP `403`), **rolling 24h TBW cap** (`--max-write-gb-per-day`, default `20 GiB`, else `tbw_cap_exceeded` → HTTP `429`), **`14 GiB` `MemAvailable` floor**, and **true stamped-`H` GDSF RAM eviction**.
   - `register_kvb3`: Read-only KVB3 import into Host RAM (`state_stripped`, fail-closed 4-tuple identity check, real `read_ms`/`verify_ms`/`idx_k_contiguous`).
   - `overwrite_span` & `resident_evict`: Expose `llama_kv_bricks_overwrite_span` + slot invalidation.
   - `save_brick`: Default `format="kvb3"`, `include_recr_b = !strip_state` (fixing the KVB1 `include_recr_b=false` bug!).
3. **Live NDJSON Token Streaming (`stream_tokens: true`):** Emit `{"type":"token","delta":...}` per generated token before the final `{"type":"done",...}` record so `kvlink/server.py` streams genuine OpenAI SSE chunks!
4. **Guard C & Context-Floor Fixes:**
   - Split chat-template framing (`parse_special=true`) from raw user/assistant text (`parse_special=false`) so user prompts containing `<|im_end|>`/`</think>` cannot hijack KV tokenization.
   - Reject `prompt_tokens + max_new > reader_n_ctx` explicitly instead of silently clamping below `65,536`.
   - Forward `gdn_decay_gamma` and `loop_breaker_mode` consistently across `link_and_step`, `resident_step`, and `native_step`.

---

### WS4 — Python Runtime, `/v1/kv/*` HTTP Parity, Real SSE & Engine Laws (`kvlink/`)
**Files:**
- `kvlink/client.py`
- `kvlink/server.py`
- `kvlink/systems.py`

**Key Deliverables:**
1. **Fix Live Bugs:**
   - Fix `KeyError: 'think'` at `server.py:611` (`tick_res["step"]`).
   - Flip `use_nvme_kvb_cache` default to **`False` (`SSD=OFF`)** + add `--nvme-offload-dir` and 24h TBW budget.
   - Remove banned off-domain `NEUTRAL_WARM_FLOOR_PAD` from `systems.py` (use Law #1 in-domain `build_balanced_brick0`).
   - Wire Laws #2 (`pack_cohesive_files`), #7 (`n_files <= 1` guard in `systems.py`), #8 (`rank_files_by_prompt_overlap`), #9 (`build_balanced_brick0` + `verify_referential_integrity`), and `CuratorPolicy` into `systems.py`/`server.py`.
   - Fix `sync_resident_dir` inline-only `__repo_map__` refresh and `WorldKernel.remove()` orphan brick cleanup.
   - Forward `lora_scale`, `gdn_decay_gamma`, `micro_loop_mode`, `wait_governor`, `loop_breaker_triggers`, and `kvlink_loop` on `/v1/chat/completions` & `/kvlink/session/step`.
2. **Full Helios-Compatible HTTP Surface + Real SSE + Prometheus `/metrics`:**
   - `GET /v1/kv/bricks` · `GET /metrics`
   - `POST /v1/kv/extract` · `POST /v1/kv/mount` · `POST /v1/kv/patch` · `POST /v1/kv/evict`
   - `POST /v1/kv/offload` (`403` when SSD=OFF, `429` on TBW cap) · `POST /v1/kv/reload` · `POST /v1/kv/register_kvb3` (`400`/`409`)
   - Inline `kvlink_brick_ids`, `kvlink_checkpoint_id`, `kvlink_tail_only`, `kvlink_compose_mode`, `kvlink_decay_gamma` on `POST /v1/chat/completions`
   - **True OpenAI SSE (`stream: true`)** streaming `chat.completion.chunk` deltas + final `kvlink_loop` & `kvlink_telemetry`!

---

### WS5 — Native KVLink Studio `LlamaCppAdapter` (Merge-Conflict-Free)
**Files:**
- `kvlink/studio/llama_adapter.py` *(new standalone file — zero overlap with `@ux` Wave U2.5!)*
- `kvlink/studio/server.py` *(minimal 4-line `--adapter llama_cpp` wiring)*

**Key Deliverables:**
- Full `KVBackendAdapter` implementation talking to `kvlink/server.py` (`/v1/kv/*`, `/metrics`, `/v1/chat/completions` SSE, `lora_scale` live DPO scaling, per-language `loop_detector_profile`, `register_kvb3`, and host/VRAM arena telemetry).

---

### WS6 — Zero-GPU Verification & Post-GPU Handoff Checklist
**Zero-GPU Verification (Executed Now on CPU):**
1. Standalone C++ test suite (`tests/cpp/test_kvlink_llama_cpp.cpp`) verifying CRC32C, BLAKE2b-128, KVB3 C++↔Python wire parity, `s_dim`/`h_v`/`h_k` preservation, `400`/`409` fail-closed checks, `O_DIRECT` + fallback, `kvlink_brick_threads() <= 8`, `MicroLoopMLP`, `VERBATIM_MIN_TOKENS = 24576`, Phase-1 2k/4k telemetry, `WaitForkGovernor`, and GDSF/RAM-floor/TBW/SSD=OFF policy.
2. Multi-arch CUDA compile check (`nvcc -c -arch=sm_80` AND `nvcc -c -arch=sm_120a --ptxas-options=-v` on `kvlink_cuda_fastpath.cu`, zero GPU execution) + CPU-only no-CUDA compile check (`-DKVLINK_ENABLE_CUDA=0`).
3. Object-compile check of `llama-kv-bricks.cpp` and `kvlink_daemon.cpp` against read-only `llama_exp` headers + our updated `llama.h` (confirming zero syntax/ABI errors!).
4. Full Python unit & integration tests: `tests/test_kvlink_unit.py` + `tests/test_studio_unit.py` + new `tests/test_llama_parity_unit.py` (testing all 8 `/v1/kv/*` routes, real SSE streaming, `LlamaCppAdapter`, `kvlink-ecs` `KeyError` fix, Laws #1–#9, and KVB3 C++↔Python interoperability).

**Post-GPU Validation Reminders (When GPU 1 Is Free After Stage 30/31B/32):**
1. Rebase `feat/llama-cpp-flare-parity` cleanly onto latest `origin/main` (after `@ux` releases lease and merges Wave U2.5).
2. Apply updated `backends/llama_cpp/patches/llama_cpp_hooks.patch` to a fresh or synced `llama_exp`, copy `backends/llama_cpp/engine/{kvlink_kvb3_io.h,kvlink_reasoning_guards.h,llama-kv-bricks.cpp}` + optional `cuda/`, and rebuild `libllama.so` + `kvlink-daemon` (`./scripts/build_daemon.sh`).
3. Run Gate 1–3 (`KL = 0.0` base KV isolation + `BpeValidPagePadder` + `KVB3` save→reload→compose on GPU 1) and verify CUDA fast-path vs `KVLINK_DISABLE_CUDA_FASTPATH=1` bit/KL parity on both `Qwen4-35B-A3B` (hybrid GDN+QSA) and `Qwen3.8-27B` (pure attention).
4. Run live Studio `--adapter llama_cpp` smoke against `kvlink.server` on GPU 1 (`SSE`, `VRAM map`, `register_kvb3`, `offload`/`reload`, `loop_detector_profile`, live `lora_scale`).
5. **Audit reminder on Flare side (separate PR on `hyperflare-inference`):** Fix the 3 verified Flare bugs found during comparison — (a) `finalize_kv_extract` registering `cp-{id}` in `synthetic_handles`, (b) GDSF-evicted `.kvb3` reload path in `/v1/kv/reload`, and (c) `kvlink_flare_adapter` enum/patch/hash alignment.
