# KVLink Roadmap & Open Research Agenda

> **Mission:** Turn LLM KV caches from disposable append-only turn tapes into a **dynamic, composable, split-plane memory system** — linkable in milliseconds, patchable in place, portable across inference engines, and mathematically grounded in empirical laws.

This roadmap organizes everything we have **shipped**, what is **actively running**, **contributor-ready engineering tracks** (mirrored in [GitHub Issues](https://github.com/matlowai/KVLink/issues)), and our **open research / moonshot directions** (for [GitHub Discussions](https://github.com/matlowai/KVLink/discussions) and academic collaboration). Nothing from our RFCs or lab notes is hidden — every wild idea links directly to its full technical writeup.

---

## 1. Shipped & Verified (`v0.4.3`)

- **Three-Tier Split-Plane Memory Architecture:**
  - **Tier-1 L1 Checkpointed Resident Patch:** In-place per-file KV rewrite with `+256t` live edit slack, patchable Slot-0 `__repo_map__` (Law #6), and transparent auto-compaction (`9/12` SWE-bench Verified = **exact Gold tie**, `12/12` verbatim apply, `1.37×` shorter `MeanGen`, `1.71×` shorter `MedianGen`, up to `135×` query prefill).
  - **Tier-2 Warm-Canonical Modular `.kvb` / `KVB2-FP8`:** Independent, relocatable file bricks composed via `H4 DECAY_BLEND (γ=0.65)` + `H2` Rich AST/Import Back Join-Table + `H6` Cohesive Package Packing + `H3` 4-token/64-token alignment (`40/40` RepoQA, **`10/12` LongBench v2 Code beating Gold Native**, `9/12` SWE-bench Verified on both `llama.cpp` `arm4d_v2` and `Flare/Helios` at **`1.26 ms` / `24M–31M tok/s` warm GPU-to-GPU compose**).
- **All 9 Empirical KVLink Engine Laws + 4 Low-Level Guards (A–D):**
  - Including the **`[198, 198]` BPE-Valid Page/Slack Padding** discovery (`47×` KL reduction & `16.7×` thinking-bloat elimination via seam-verified `BpeValidPagePadder`), explicit CUDA snapshot fencing (`llama_synchronize`), `kpool=4` / `64`-token page alignment, and `parse_special=false`.
- **Dual-Backend Cross-Pollination Parity (`docs/CROSS_BACKEND_CONTRACT.md`):**
  - Reference `llama.cpp` stateful dual-context daemon (`backends/llama_cpp/daemon/kvlink_daemon.cpp`) + OpenAI-compatible HTTP server (`kvlink/server.py`) + live `inotify` workspace watcher (`kvlink/watcher.py`) + Gate-1 bit-exact query-side LoRA isolation (`KL = 0.000000`).
  - Independent Rust/SM120 `Flare / Helios` implementation proving the exact same 9 Laws and `BpeValidPagePadder` transfer cleanly to a `1.26 ms` GPU-to-GPU FP8 engine.
- **Pluggable Policy Seams & Zero-GPU CI:**
  - `CuratorPolicy` (`kvlink/join_table.py`), `ReasoningLoopPolicy` (`severe_only` live rescue), and `8/8` zero-GPU unit tests (`tests/test_kvlink_unit.py`).

---

## 2. Active Experiments (In Progress Now)

- **Stage 24 — Tier-2 Modular `.kvb` v0.4.3 (`BpeValidPagePadder` + `H4 DECAY_BLEND` + Law #9 + `severe_only`):** Full `12/12` SWE-bench Verified parity check on `llama.cpp` reference daemon.
- **Stage 25 — Clean Model-Native Grounded `v3` No-MoE DPO Glue-Calibration:**
  - Fixing earlier `v1`/`v2` data artifacts (zero synthetic `clip_raw` mid-thought splicing, real target source code grounded in every prompt, `[198, 198]`-free `BpeValidPagePadder` chosen traces, pure KL-regularized DPO with `sft_weight=0.0` at `MAX_SEQ_LEN=16384`).
  - Portable `~37 MiB` No-MoE adapter usable across both `llama.cpp` GGUF (`--lora-scaled`) and Flare `WARMIND` sidecar (`core_parameters.dpo_scale`) with zero base KV invalidation.

---

## 3. Contributor-Ready Tracks ("Help Wanted" — Tracked in GitHub Issues)

These are concrete, self-contained engineering & research deliverables ready for PRs:

| Track | Difficulty | Summary & Spec Link |
| :--- | :---: | :--- |
| **Packaging & Portable Build** | `good first issue` | Add `pyproject.toml` (`pip install kvlink`) and CMake / CI integration alongside [`scripts/build_daemon.sh`](scripts/build_daemon.sh). |
| **Cross-Tokenizer Seam Padding Audit** | `good first issue` · `research` | Audit `BpeValidPagePadder` across **Llama-3 BPE, DeepSeek BPE, Gemma/SentencePiece, and `tiktoken`** — verify which tokenizers suffer unmerged `[nl, nl]` / whitespace OOD shock and publish a universal seam-verified padder table. |
| **Architecture #2 Validation** | `research` · `help wanted` | Validate the 9 Engine Laws on a non-Qwen architecture — highest priority: **DeepSeek MLA + DSA** (compressed latent KV, zero recurrent SSM state `S`!) and pure-attention **Llama / Gemma / Qwen3** models. See [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#4-target-backends--cross-model-generalization). |
| **Additional Backend Adapters** | `backend` · `help wanted` | Implement the `KVB2-FP8` / `/v1/kv/{extract,mount,patch}` contract ([`docs/CROSS_BACKEND_CONTRACT.md`](docs/CROSS_BACKEND_CONTRACT.md)) for **`vLLM`**, **`SGLang`**, **`MLX` (Apple Silicon)**, or upstream **`llama.cpp`**. |
| **Tier-3 QSA Demand Paging (DDR5 / Optane / NVMe)** | `cuda/systems` · `research` | Keep only **`64 B/tok` QSA pooled indexer keys in VRAM** (`64 MB` for `1M` tokens!) and demand-page `H3`-aligned `.kvb` blocks from pinned DDR5, Intel Optane, or read-mostly commit-tagged Gen5 NVMe — **with mandatory SSD TBW write-endurance guardrails**. See [`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md#5-next-frontiers-on-the-paper--systems-roadmap). |
| **Mid-Turn Self-Editing KV Cache** | `research` · `cuda/systems` | Build on live `<think>` stream control to implement **(a) Inline `<kv_fetch>` / `<kv_patch>`** (hot-mount a brick mid-thought in `~15–50 ms` without ending the turn) and **(b) Dead-Branch `<think>` Rewind** (physically roll back `cur_pos` + DeltaNet `S` to a checkpoint and inject a compact `[RULED_OUT: <reason>]` breadcrumb). See [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#38-exploratory-concept-think-stream-loop-breaker--natural-thought-injection-open-design-thread) & [`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md#5-next-frontiers-on-the-paper--systems-roadmap). |
| **Learned `CuratorPolicy` & `ReasoningLoopPolicy` Micro-Models** | `research` | Replace heuristics in `kvlink/join_table.py` with lightweight hidden-state probes or tiny micro-models that decide (1) which files stay pinned in L1 vs. modular `.kvb`, (2) when to escalate a loop into a pager fetch (`Option C`) vs. gentle nudge (`Option A/B`). |
| **Decode-Side Speculative Multiplier (MTP / DFlash 2)** | `cuda/systems` | Pair KVLink's `25×–135×` prefill & `1.3×–4.9×` thinking compression with native `nextn_predict_layers` MTP / DFlash 2 speculative decoding (`~1.5–1.6×` decode speedup, including fast 2-step post-patch ring refresh). |

---

## 4. Open Research & Moonshots (Spitballing & Long-Term Vision)

Wild ideas we have already sketched in our RFCs and want to explore with the community in **GitHub Discussions**:

1. **Precompiled `.kvb` Package Registries ("`PyPI` / `npm` for KV Caches"):**
   - Publish immutable, content-addressed, commit-pinned `.kvb` / `KVB2-FP8` bundles for popular libraries (`pytorch`, `django`, `sympy`, `react`, `linux` headers) keyed by `(model_sha, tokenizer_sha, commit_sha)` — mount an entire framework's source + API docs into GPU VRAM in `< 5 ms` with zero prefill.
2. **Speculative Shadow Golden Prefill + `~320 ms` Mid-Decode Rebase:**
   - Start decoding from KVLink in `~100 ms` (`70–80%` of queries finish fast and cancel any shadow work). If an early-warning signal trips mid-`<think>` (rising $H_{top20}$ logit entropy, diffuse QSA `idx_hits` scatter across 10+ bricks, or doubt-loop markers), swap in a parallel background Golden Prefill (or a `~1.0 s` Targeted 2-Brick Local Gold Stitch on the top-2 `idx_hits` files) via a `~320 ms` mid-decode rebase — snapping all 40 layers to 100% golden state without throwing away `<think>` progress!
3. **KV-Native Subagent IPC (`KVDelivery` Bundles):**
   - Instead of multi-agent systems passing lossy natural-language summaries between subagents and a coordinator, subagents hand curated `.kvb` blocks + graph edges directly into the coordinator's VRAM in `< 80 ms` (Phase 7 of [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#5-forward-implementation-roadmap)).
4. **Analytic & Learned SSM / GDN State Composition Theory:**
   - Move beyond fixed exponential `DECAY_BLEND (γ=0.65)` for recurrent layers (Gated DeltaNet, Mamba-2, RWKV, GLA): derive or learn per-layer / per-head state-merging operators that preserve orthogonal file subspaces across stitched bricks.
5. **IDE / LSP-Driven Speculative Brick Prefetching & Multi-Agent Shared L1 Memory:**
   - Connect `kvlink/watcher.py` to Language Server Protocol (LSP) cursor/import graphs so the next likely files are pre-compiled on idle GPU cycles and shared read-only across concurrent coding agents (zero duplicate KV VRAM!).
6. **CoW Fork-Join Tree Search Over Shared Repo KV State:**
   - Use `O(1)` (`< 1 ms`–`62 ms`) Copy-on-Write KV forks to run parallel hypothesis branches (e.g., testing 4 candidate bug fixes or tool trajectories simultaneously) sharing 99% of the repo's VRAM footprint.
7. **Mechanistic Weight Surgery (`KVLink × DeTangle × Plato's Key`):**
   - Localize the internal circuits responsible for check-before-assuming, cross-brick edge-following, and doubt-loop escape, apply orthogonal steering without coding/JSON bleed, and test cross-model representation transfer (`Plato's Key`) to port glue adapters across model families (Phase 8 of [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#5-forward-implementation-roadmap) & [`docs/reports/WARM_CANONICAL_PLATO_REPORT.md`](docs/reports/WARM_CANONICAL_PLATO_REPORT.md)).

---

*Have a wild idea, a benchmark on a new model family, or a backend port in progress? Open a Discussion or Issue — and if you build on any of these concepts, please cite [CITATION.cff](CITATION.cff)!*
