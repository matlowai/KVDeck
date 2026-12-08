# KVLink Roadmap & Open Research Agenda

> **Mission:** Turn LLM KV caches from disposable append-only turn tapes into a **dynamic, composable, split-plane memory system** — linkable in milliseconds, patchable in place, portable across inference engines, and mathematically grounded in empirical laws.

This roadmap organizes everything that has **shipped**, what is **actively running**, **contributor-ready engineering tracks** (mirrored in [GitHub Issues](https://github.com/matlowai/KVLink/issues)), and **open research / moonshot directions** (for [GitHub Discussions](https://github.com/matlowai/KVLink/discussions) and academic collaboration). Nothing from the RFCs or lab notes is hidden — every wild idea links directly to its full technical writeup.

---

## 1. Shipped & Verified (`v0.4.3` — Early Experimental Research Prototype)

- **Three-Tier Split-Plane Memory Architecture & `22.75 GB/s` Cold `KVB3` Storage:**
  - **Tier-1 L1 Checkpointed Resident Patch:** In-place per-file KV rewrite with `+256t` live edit slack, patchable Slot-0 `__repo_map__` (Law #6), and transparent auto-compaction (`9/12` SWE-bench Verified `eval12` parity, `167.5 ms` TTFT [`22.9×` vs. `3,838 ms` native], `12/12` verbatim apply, `MeanGen = 11,408` with `v4 @ 0.35` [`1.44×`↓ vs. Gold, Pass Mean `7,966`], `12/12` Gate-1 base-KV plumbing invariance).
  - **Tier-2 Warm-Canonical Modular `.kvb` / `KVB3` / `KVB2-FP8`:** Independent, relocatable file bricks composed via `H4 DECAY_BLEND (γ=0.65)` + `H2` Rich AST/Import Back Join-Table + `H6` Cohesive Package Packing + `H3` 4-token/64-token alignment (`40/40` RepoQA, `10/12` LongBench v2 Code, `9/12` SWE-bench Verified `eval12` at `87 ms` link / `168.5 ms` TTFT [`22.8×`], `0/12` cutoffs; `0.93–1.22 ms` GPU-to-GPU link [`~938 GB/s` HBM] on `Flare/Helios`).
  - **Portable `KVB3` Cold Loader & Pure-Attention Portability (`4346e15`):** Eliminated KVB1's `1.64 GB/s` minor page-faulting bottleneck via 4 KiB-aligned `O_DIRECT` parallel `pread` + pre-faulted staging slabs (**`22.75 GB/s` cold [`13.9×`] / `15.80 GB/s` with full SSE4.2 CRC32C verification [`9.7×`]** on Gen5 RAID0, zero `liburing`/`nvidia-fs` needed; `experiments/results/phase0_kvb_io_bench_receipt.json`) and generalized `llama-kv-bricks.cpp` across hybrid and pure-attention dense models (`Qwen3.8-27B`, Llama, Gemma).
- **All 9 Empirical KVLink Engine Laws + 4 Low-Level Guards (A–D):**
  - Including the **`[198, 198]` BPE-Valid Page/Slack Padding** discovery (`47×` KL reduction & `16.7×` thinking-bloat elimination via seam-verified `BpeValidPagePadder`), explicit CUDA snapshot fencing (`llama_synchronize`), `kpool=4` / `64`-token page alignment, and `parse_special=false`.
- **Published Experimental Hugging Face Collection ([`MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency`](https://huggingface.co/collections/MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency-6b163ec18c84f06f5cbd05c1)):**
  - **Layer 1 (`36.91 MiB` No-MoE Glue DPO LoRA):** [`MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b`](https://huggingface.co/MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b) (`v3` 51 pairs & `v4` 75 pairs, 100% model-native grounded trajectories, `sft_weight = 0.0`, `Base-KV KL = 0.0` by construction; unseen `ood28` Stage 29: exact `13/28` parity with **`-21.3%` MeanGen (`p = 0.0235`) / `-37.6%` MedGen**; full receipts in [`docs/SCOREBOARD.md`](docs/SCOREBOARD.md)).
  - **Layer 2 (`5.25 KiB` External Micro-Detector, `v1.0.1`):** [`MATLOWAI/kvlink-think-loop-detector-v1`](https://huggingface.co/MATLOWAI/kvlink-think-loop-detector-v1) (`4.15 µs/tok`, `0` GPU FLOPs, `VERBATIM_MIN_TOKENS = 24,576`, **`185/185 (100%)` passing traces spared (`0` false triggers)** zero-shot across Flare FP8 + `llama.cpp` `UD-Q6_K_XL` + dense `Qwen3.8-27B-Q8_0`, cutting live unseen `ood28` `65k` cutoffs `4/28 → 0/28`).
- **Dual Public Backends & KVLink Studio (`docs/CROSS_BACKEND_CONTRACT.md`):**
  - Reference `llama.cpp` stateful dual-context daemon (`backends/llama_cpp/daemon/kvlink_daemon.cpp`) + OpenAI-compatible HTTP server (`kvlink/server.py`) + Phase 1 `python3 -m kvlink library|kvb` CLI & contiguous `IDX_K`-first KVB3 v3.0 (`1ad21e5`) + live `inotify` watcher (`kvlink/watcher.py`) + interactive **KVLink Studio** (`kvlink/studio/`, including 4-tab Compile→Upload→RoPE→TTFT Bandwidth Waterfall and Manual Pinned Read-Only Library manifest manager with `source_sha256` drift checks, `Auto Active Spill = OFF`, and T1 source mount up to 24 files; direct Helios binary `.kvb3` pack registration `P0-3` is next).
  - Public Rust/SM120 **Flare / Helios** fork ([`matlowai/hyperflare-inference` (`kvlink-phase3@8534d21`)](https://github.com/matlowai/hyperflare-inference/tree/kvlink-phase3), `49/49` Rust tests): CoW `/v1/kv/patch`, atomic inline `kvlink_brick_ids` + RAII auto-cull (`0` leaked pages across multi-brick and overlapping single-brick views), true stamped-`H` GDSF aging + `0`-snapshot-slot `BrickState::Stripped` reload saving `~62–70 MiB/brick` (`SSD = OFF` HTTP `403` default), native multi-turn ChatML tail (`render_kvlink_chat_tail` + Guard C, cutting `regex-log` thinking `2.15×` / wall `2.07×`), Phase A `4×4` Agentic View Permutation Swarm (`128/128`, `0/128` cutoffs, `v3_trim_top4` winning `5/8` & `< 3 ms` 4-view union `7/8`), plus experimental opt-in `R1-0` `\n\n → Wait` Fork Governor + `2k`/`4k` telemetry (implemented & unit-tested; live paired `ood28` A/B pending in §2).

---

## 2. Active Experiments & Next-Wave Blueprint (In Progress Now)

See **[`docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md`](docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md)** for full trace forensics, typed-plane specs, and 2026 arXiv references:

- **Stage 29 (DONE) & Stage 32 (GPU 1 — Pre-Registered Locked-Scale `ood28` Multi-Seed A/B):** Stage 29 Seed 1 verified exact `13/28` parity, **`-21.3%` MeanGen (`p = 0.0235`)**, and `26/26` zero-shot passing traces spared (`experiments/results/stage29_ood28_paired_ab_receipt.json`); Seed 2 (`Stage 32`) queued next for pooled 2-seed replication.
- **Stage 30 (GPU 1 — Multi-Language `5.25 KiB` Swappable Detector Pack):** `96` offline execution-graded `aider-polyglot` trajectories (`Rust`, `JavaScript`, `Python`) — early Rust spirals already confirmed cross-language threshold drift (`v1_p = 0.835–0.863` below Python's `0.90`), validating `< 50 µs` hot-swappable per-language `5.25 KiB` heads for `v1.1`.
- **Stage 31 (DONE — Dense `Qwen3.8-27B-Q8_0` Arch #2 & Trace Forensics):** Zero-shot `v1` detector spared **`14/14` passing traces** (`14/24` passed, `5,209` MeanGen; `experiments/results/stage31_qwen38_27b_arch2_receipt.json`), and raw `.npz` forensics revealed the **`\n\n → Wait` Paragraph-Boundary Reflex** (`4×` Wait rate in Qwen4 vs 27B, `75%` post-newline low-conviction `p < 0.80` forks spiking entropy `+37%`) + **Phase-Inversion Early-Warning Law** (`AUC = 0.830` at `t = 2k`, `AUC = 0.880` at `t = 4k`).
- **Zero-Leak Multi-Turn Agentic Benchmarks (`Harbor v4.3` on Flare `fc2964d`):** Running `Terminal-Bench 2.1 Code-Debug` (`32` tasks; `v4.3` auto-mount partial slices + 10-turn MT-Tail + multi-tool warning; unreceipted 1-task smoke observation on `cancel-async-tasks`: `7` vs `30` turns — full 32-task graded receipt in progress) → Zero-Leak `FeatureBench-Lite 30/30` (physical `.git` scrub) + `text_3plane` ablation.
- **Post-Harbor High-Leverage GPU 0 Queue:** (1) **`R1-0` Conditional `\n\n → Wait` Fork Governor** live paired `ood28` A/B (`1467c81`, already implemented & unit-tested in Helios!), (2) 15-min **`WARMIND` LongBench v2 `81k–103k` Native Prefill Control**, and (3) **Native SM120 Flare Core Bake** combining `peft_v4_nomoe` (`DPO Glue v4`) + `< 1 ms` KVBricks + `5.25 KiB` Loop + `R1-0` Governor + MT-Tail on one engine.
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
| **KVB3 Cold Storage & Pinned Libraries (Phase 0 SHIPPED → Phase 1)** | `cuda/systems` | **Phase 0 (`4346e15`) + Phase 1 CLI & `IDX_K`-first KVB3 v3.0 (`1ad21e5`) + Studio manifest/P0-3 hook UI (`22fb49c`) shipped:** `22.75 GB/s` cold `O_DIRECT` parallel `pread` / `15.80 GB/s` w/ SSE4.2 CRC32C (`13.9×` over KVB1) + `python3 -m kvlink library|kvb`. Next: direct binary `.kvb3` engine registration in Helios (`POST /v1/kv/register_kvb3`, `P0-3`) and `kvlink-daemon`, while `liburing` & `cuFile` P2PDMA stay gated (`gdscheck` compat/IOMMU). |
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
7. **Mechanistic Weight Surgery & "Plato's Key" Cross-Architecture Probe Atlas (`Qwen4-35B-A3B` vs. Dense `Qwen3.8-27B` vs. `DeepSeek-V4.1-Flash`):**
   - Localize the internal circuits behind check-before-assuming, cross-brick edge-following, and the `\n\n → Wait` paragraph-boundary reflex; compare zero-model conditional Wait-fork governors (`R1-0`), contrastive latent steering, and event-driven sub-1B tactical coaches / `<kv_trim>` curators (`R1`); and test **"Plato's Key"** (Platonic Representation Hypothesis for attention keys & sparse QSA/DSA block selection overlap + spiral manifolds) across Hybrid GDN+QSA (`Qwen4-35B-A3B`), Dense (`Qwen3.8-27B`), and zero-recurrent-state MLA+DSA (**`DeepSeek-V4.1-Flash`**). See [`docs/RFC_SPLIT_PLANE_ENGINE.md`](docs/RFC_SPLIT_PLANE_ENGINE.md#5-forward-implementation-roadmap) & [`docs/reports/WARM_CANONICAL_PLATO_REPORT.md`](docs/reports/WARM_CANONICAL_PLATO_REPORT.md).

---

*Have a wild idea, a benchmark on a new model family, or a backend port in progress? Open a Discussion or Issue — and if you build on any of these concepts, please cite [CITATION.cff](CITATION.cff)!*
