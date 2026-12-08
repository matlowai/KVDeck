# KVLink Roadmap & Open Research Agenda

> **Mission:** Turn LLM KV caches from disposable append-only turn tapes into a **dynamic, composable, split-plane memory system** — linkable in milliseconds, patchable in place, portable across inference engines, and mathematically grounded in empirical laws.

This roadmap organizes everything that has **shipped**, what is **actively running**, **contributor-ready engineering tracks** (mirrored in [GitHub Issues](https://github.com/matlowai/KVLink/issues)), and **open research / moonshot directions** (for [GitHub Discussions](https://github.com/matlowai/KVLink/discussions) and academic collaboration). Nothing from the RFCs or lab notes is hidden — every wild idea links directly to its full technical writeup.

---

## 1. Shipped & Verified (`v0.4.3` — Early Experimental Research Prototype)

- **Three-Tier Split-Plane Memory Architecture:**
  - **Tier-1 L1 Checkpointed Resident Patch:** In-place per-file KV rewrite with `+256t` live edit slack, patchable Slot-0 `__repo_map__` (Law #6), and transparent auto-compaction (`9/12` SWE-bench Verified `eval12` parity, `12/12` verbatim apply, `MeanGen = 11,408` with `v4 @ 0.35` [`1.44×`↓ vs. Gold, Pass Mean `7,966`], `12/12` Gate-1 base-KV plumbing invariance).
  - **Tier-2 Warm-Canonical Modular `.kvb` / `KVB2-FP8`:** Independent, relocatable file bricks composed via `H4 DECAY_BLEND (γ=0.65)` + `H2` Rich AST/Import Back Join-Table + `H6` Cohesive Package Packing + `H3` 4-token/64-token alignment (`40/40` RepoQA, `10/12` LongBench v2 Code, `9/12` SWE-bench Verified strict T1 on `kvlink-daemon` Stage 27 w/ `v3 @ 0.35` and `9/12` w/ retry on Stage 28D w/ `v4 @ 0.22`, `0/12` cutoffs; `1.17–1.26 ms` GPU-to-GPU compose on `Flare/Helios`).
- **All 9 Empirical KVLink Engine Laws + 4 Low-Level Guards (A–D):**
  - Including the **`[198, 198]` BPE-Valid Page/Slack Padding** discovery (`47×` KL reduction & `16.7×` thinking-bloat elimination via seam-verified `BpeValidPagePadder`), explicit CUDA snapshot fencing (`llama_synchronize`), `kpool=4` / `64`-token page alignment, and `parse_special=false`.
- **Published Experimental Hugging Face Collection ([`MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency`](https://huggingface.co/collections/MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency-6b163ec18c84f06f5cbd05c1)):**
  - **Layer 1 (`36.91 MiB` No-MoE Glue DPO LoRA):** [`MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b`](https://huggingface.co/MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b) (`v3` 51 pairs & `v4` 75 pairs, 100% model-native grounded trajectories, `sft_weight = 0.0`, `Base-KV KL = 0.0` by construction; full per-task receipts in [`docs/SCOREBOARD.md`](docs/SCOREBOARD.md)).
  - **Layer 2 (`5.25 KiB` External Micro-Detector):** [`MATLOWAI/kvlink-think-loop-detector-v1`](https://huggingface.co/MATLOWAI/kvlink-think-loop-detector-v1) (`4.15 µs/tok`, `0` GPU FLOPs, `0` false alarms across `145` passing traces [`145/145` spared], cuts `65k` cutoffs `4/28 → 0/28` on `ood28`).
- **Dual-Backend Parity & KVLink Studio (`docs/CROSS_BACKEND_CONTRACT.md`):**
  - Reference `llama.cpp` stateful dual-context daemon (`backends/llama_cpp/daemon/kvlink_daemon.cpp`) + OpenAI-compatible HTTP server (`kvlink/server.py`) + live `inotify` watcher (`kvlink/watcher.py`) + interactive **KVLink Studio** (`kvlink/studio/`).
  - Independent Rust/SM120 `Flare / Helios` implementation with live VRAM↔RAM DMA brick offload/reload (`KL = 0.0`, hard `SSD = OFF` default) and Phase A `4×4` Agentic View Permutation Swarm (`128/128`, `0/128` cutoffs, `v3_trim_top4` winning `5/8` Oracle@4 & `7/8` View Union in `< 3 ms`).

---

## 2. Active Experiments & Next-Wave Blueprint (In Progress Now)

See **[`docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md`](docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md)** for full trace forensics, typed-plane specs, and 2026 arXiv references:

- **Stage 29 & 32 (GPU 1 — Pre-Registered Locked-Scale `ood28` Multi-Seed A/B):** Paired `Base (s=0.00)` vs. locked `v4 @ 0.35 + 5.25 KiB MicroLoop` across `28` unseen `ood28` tasks × `2` independent seeds (`56` paired runs/arm) with task-clustered bootstrap 95% CIs, Wilcoxon signed-rank, and exact McNemar stats.
- **Stage 30 (GPU 1 — Multi-Language `5.25 KiB` Swappable Detector Pack):** `96` offline execution-graded `aider-polyglot` trajectories (`Rust`, `JavaScript`, `Python`) testing zero-shot `v1` drift vs. `< 50 µs` hot-swappable per-language `5.25 KiB` specialist heads.
- **Stage 31 (GPU 1 — Arch #2 & Cross-Model Validation on `Qwen3.8-27B-Q8_0` Pure Dense):** 9 Engine Laws audit + `24` execution-graded traces testing zero-shot & `< 10s` LOTO-recalibrated detector transfer off `Qwen4-35B-A3B`.
- **KVLink v2 Typed-Plane Memory OS (`B_env`, `B_last_test`, `B_notes`, Auto-Bash Sync, 3-Micro-Model Stack) + Clean `.git`-Scrubbed FeatureBench / Terminal-Bench 2.1 (`stock` vs. `text_3plane` vs. `kvlink_v2`):** Directly resolves Goldfish Turn-3 Amnesia, stale bash-edited bricks, silent `64k` truncation, and the FeatureBench container `.git HEAD` leak caught in trace forensics.
- **Next-Wave Systems & Research Priorities (from 2026 arXiv Synthesis):**
  1. **`ReplaySSM` / `DeltaLog` Input-Buffered GDN Checkpoints** (`arXiv:2610.13778`, `2608.15533`) in Helios — foundational primitive unlocking zero-copy `Power-SMC` (`2602.10273v3`), Idle-Window `Second Thought` over diverse `< 1 ms` brick views (`2608.13667`), and attention-layer parallel KV branch synthesis (`2606.14672` + Glue LoRA `v5`).
  2. **Shared-Expert `W_down` Fast-Weights (`In-Place TTT` `2604.06169` + `TTT-E2E` `2512.23675` + `Doc-to-LoRA` `2602.15902`):** Cold parametric whole-repo gist on Qwen4's always-active shared expert (last 10–20 layers) paired with hot verbatim KVLink bricks for active editing.

---

## 3. Contributor-Ready Tracks ("Help Wanted" — Tracked in GitHub Issues)

These are concrete, self-contained engineering & research deliverables ready for PRs:

| Track | Difficulty | Summary & Spec Link |
| :--- | :---: | :--- |
| **Packaging & Portable Build** | `good first issue` | Add `pyproject.toml` (`pip install kvlink`) and CMake / CI integration alongside [`scripts/build_daemon.sh`](scripts/build_daemon.sh). |
| **Cross-Tokenizer Seam Padding Audit** | `good first issue` · `research` | Audit `BpeValidPagePadder` across **Llama-3 BPE, DeepSeek BPE, Gemma/SentencePiece, and `tiktoken`** — verify which tokenizers suffer unmerged `[nl, nl]` / whitespace OOD shock and publish a universal seam-verified padder table. |
| **Architecture #2 Validation** | `research` · `help wanted` | Validate the 9 Engine Laws on a non-Qwen architecture — highest priority: **DeepSeek MLA + DSA** (compressed latent KV, zero recurrent SSM state `S`!) and pure-attention **Llama / Gemma / Qwen3** models. See [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#4-target-backends--cross-model-generalization). |
| **Additional Backend Adapters** | `backend` · `help wanted` | Implement the `KVB2-FP8` / `/v1/kv/{extract,mount,patch}` contract ([`docs/CROSS_BACKEND_CONTRACT.md`](docs/CROSS_BACKEND_CONTRACT.md)) for **`vLLM`**, **`SGLang`**, **`MLX` (Apple Silicon)**, or upstream **`llama.cpp`**. |
| **KVB3 Identity/Integrity & Loader Profiling (Phase 0)** | `cuda/systems` | Profile `llama_kv_brick_load`'s `v.resize()` zero-fill bottleneck (`~1.8 GB/s` warm page-cache load), persist `load_ms` & `kv_upload_ms` split in stage receipts, and add embedded identity hashes (`model_arch_id`/`primer_hash`/`params_hash`) + CRC32C headers (gating full `io_uring` / `cuFile` behind cold-load benchmarks). |
| **Tier-3 QSA Demand Paging (DDR5 / Optane / NVMe — Gated)** | `cuda/systems` · `research` | Keep **`64 B/tok/layer` (`640 B/tok` across 10 QSA layers = `640 MB` for `1M` tokens)** pooled QSA indexer keys in VRAM and demand-page `H3`-aligned `.kvb` blocks from pinned DDR5, Intel Optane, or read-mostly commit-tagged Gen5 NVMe — gated behind real QSA selection trace replay (`<= 10%` decode step stall) and mandatory SSD TBW write-endurance guardrails. See [`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md#5-next-frontiers-on-the-paper--systems-roadmap). |
| **Mid-Turn Self-Editing KV Cache** | `research` · `cuda/systems` | Build on live `<think>` stream control to implement **(a) Inline `<kv_fetch>` / `<kv_patch>`** (hot-mount a brick mid-thought in `~15–50 ms` without ending the turn) and **(b) Dead-Branch `<think>` Rewind** (physically roll back `cur_pos` + DeltaNet `S` to a checkpoint and inject a compact `[RULED_OUT: <reason>]` breadcrumb). See [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#38-exploratory-concept-think-stream-loop-breaker--natural-thought-injection-open-design-thread) & [`docs/KVLINK_ENGINEERING_JOURNEY.md`](docs/KVLINK_ENGINEERING_JOURNEY.md#5-next-frontiers-on-the-paper--systems-roadmap). |
| **Learned `CuratorPolicy` & `ReasoningLoopPolicy` Micro-Models** | `research` | Replace heuristics in `kvlink/join_table.py` with lightweight hidden-state probes or tiny micro-models that decide (1) which files stay pinned in L1 vs. modular `.kvb`, (2) when to escalate a loop into a pager fetch (`Option C`) vs. gentle nudge (`Option A/B`). |
| **Decode-Side Speculative Multiplier (MTP / DFlash 2)** | `cuda/systems` | Pair KVLink's `25×–135×` prefill & `1.3×–4.9×` thinking compression with native `nextn_predict_layers` MTP / DFlash 2 speculative decoding (`~1.5–1.6×` decode speedup, including fast 2-step post-patch ring refresh). |

---

## 4. Open Research & Moonshots (Spitballing & Long-Term Vision)

Wild ideas already sketched in the RFCs that I want to explore with the community in **GitHub Discussions**:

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
