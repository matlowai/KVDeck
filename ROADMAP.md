# KVLink Roadmap & Open Research Agenda

> **Mission:** Turn LLM KV caches from disposable append-only turn tapes into a **dynamic, composable, split-plane memory system** — linkable in milliseconds, patchable in place, portable across inference engines, and mathematically grounded in empirical laws.

This roadmap organizes everything that has **shipped**, what is **actively running**, **contributor-ready engineering tracks** (mirrored in [GitHub Issues](https://github.com/matlowai/KVLink/issues)), and **open research / moonshot directions** (for [GitHub Discussions](https://github.com/matlowai/KVLink/discussions) and academic collaboration). Nothing from the RFCs or lab notes is hidden — every wild idea links directly to its full technical writeup.

---

## 1. Shipped & Verified (`v0.4.3` — Early Experimental Research Prototype)

- **Three-Tier Split-Plane Memory Architecture & `22.75 GB/s` Cold `KVB3` Storage:**
  - **Tier-1 L1 Checkpointed Resident Patch:** In-place per-file KV rewrite with `+256t` live edit slack, patchable Slot-0 `__repo_map__` (Law #6), and transparent auto-compaction (`9/12` SWE-bench Verified `eval12` parity, `167.5 ms` TTFT [`22.9×` vs. `3,838 ms` native], `12/12` verbatim apply, `MeanGen = 11,408` with `v4 @ 0.35` [`1.44×`↓ vs. Gold, Pass Mean `7,966`], `12/12` Gate-1 base-KV plumbing invariance).
  - **Tier-2 Warm-Canonical Modular `.kvb` / `KVB3` / `KVB2-FP8`:** Independent, relocatable file bricks composed via `H4 DECAY_BLEND (γ=0.65)` + `H2` Rich AST/Import Back Join-Table + `H6` Cohesive Package Packing + `H3` 4-token/64-token alignment (`40/40` RepoQA, `10/12` LongBench v2 Code, `9/12` SWE-bench Verified `eval12` at `87 ms` link / `168.5 ms` TTFT [`22.8×`], `0/12` cutoffs; `0.93–1.22 ms` GPU-to-GPU link [`~938 GB/s` HBM] on `Flare/Helios`).
  - **Portable `KVB3` Cold Loader & `0.947 ms` `sm_120a` CUDA K-Shift (`cf1581a`):** 4 KiB-aligned `O_DIRECT` parallel `pread` + pre-faulted staging slabs (**`22.75 GB/s` cold [`13.9×`] / `15.80 GB/s` with SSE4.2 CRC32C [`9.7×`]**) + optional multi-arch CUDA K-shift (`KVLINK_ENABLE_CUDA=1 ./scripts/build_daemon.sh`, **`0.947 ms` vs. `5.763 ms` [`6.09×`]** on Blackwell `sm_120a`, `15/15` live GPU parity gates across `Qwen4-35B` FP16/`q8_0` and dense `Qwen3.8-27B`, portable fallback everywhere else; [`docs/LLAMA_CPP_FLARE_PARITY_PLAN.md`](docs/LLAMA_CPP_FLARE_PARITY_PLAN.md)).
- **All 10 Empirical KVLink Engine Laws + Seam & Low-Level Guards (A–D):**
  - Including **Law #10 (`Immutable T0 Anchor == Extraction Primer`)**, **`[198, 198]` BPE-Valid Page/Slack Padding** (`47×` KL reduction & `16.7×` thinking-bloat elimination via `BpeValidPagePadder` + right-seam `pad_with_next_token`), explicit CUDA snapshot fencing (`llama_synchronize`), `kpool=4` / `64`-token page alignment, and `parse_special=false`.
- **Pluggable Multi-Architecture Adapters (`kvlink/arch/`), Pure PyTorch Backend & 6 Live Colab Notebooks:**
  - **6 Multi-Model Colab Notebooks (`examples/`):** Free-Colab-T4 ungated defaults (`Qwen2.5-3B` & `Olmicro 2.7B`) plus embedded Blackwell receipts across `Llama-3-8B`, `Olmicro 2.7B` (`0.000000 nats` NoPE shift invariance, `decay_blend` `0.0053` vs `3.601 nats` `naive_zero`), `Inkling 2 Mini` (`23/23 = 100%`, `1.25–1.83 ms`, `0` RoPE / `0` GDN on Helios [`feat/arch3-inkling2-arch-profile @ 72381527`](https://github.com/matlowai/hyperflare-inference/tree/feat/arch3-inkling2-arch-profile)), `Qwen4-35B-A3B-FP8` pure PyTorch (`2.53e-7` split parity, `3/3` Rule-Remix, live `KV-OS v2`), and `Gemma 4` (`D/2`-stride Prop-RoPE adapter verified as Tier-3 scientific control, `112.6–450.6 KiB/tok`).
  - **Dense `Qwen3.8-27B` (Arch #2, `82e426d`):** Clean py310 `6/12` SWE-bench (`3/3` Django parity) + `5/5` parity gates + `14/14` zero-shot MicroLoop pass sparing.
  - **Pi-Inspired `KV-OS v2` (`kvlink/os_core/`) & Packaging (`pyproject.toml`):** CoW refcounted `SessionTree` (`/fork`, `/switch`), `ASTQuickLinker`, two-layer `RAM_WARM` + `W0` compactor, `/reload` `ExtensionManager`, and `ConstitutionalWatcher` (`enforce` pre-write veto verified live with `disk_intact=True`), installable via `pip install git+https://github.com/matlowai/KVLink.git` (zero base deps + `[transformers]` extra).
- **Published Experimental Hugging Face Collection ([`MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency`](https://huggingface.co/collections/MATLOWAI/kvlink-modular-kv-memory-and-reasoning-efficiency-6b163ec18c84f06f5cbd05c1)):**
  - **Layer 1 (`36.91 MiB` No-MoE Glue DPO LoRA):** [`MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b`](https://huggingface.co/MATLOWAI/kvlink-glue-dpo-qwen4-35b-a3b) (`v3` 51 pairs & `v4` 75 pairs, `Base-KV KL = 0.0` by construction; unseen `ood28` Stage 29/32 pooled 2-seed verified; now unified directly on Flare/Helios via post-load in-place VRAM PEFT LoRA patching in `ed702869` / `695086f8`, hitting `16/28` with `0` ML FP in Optimal Trio `ood28`!).
  - **Layer 2 (`5.25 KiB` External Micro-Detector, `v1.0.1` + Stage 30 Multi-Language Pack):** [`MATLOWAI/kvlink-think-loop-detector-v1`](https://huggingface.co/MATLOWAI/kvlink-think-loop-detector-v1) (`4.15 µs/tok`, `0` GPU FLOPs, `VERBATIM_MIN_TOKENS = 24,576`, `185/185` passing traces spared across Flare FP8 + `llama.cpp` `UD-Q6_K_XL` + dense `Qwen3.8-27B`; Stage 30 `pooled_multilang` head integrated in Helios `2d0e93f7` & `llama.cpp` `cf1581a`).
- **Three Public Backends & KVLink Studio (`docs/CROSS_BACKEND_CONTRACT.md`):**
  - Open `llama.cpp` dual-context daemon (`backends/llama_cpp/`) + OpenAI SSE server (`kvlink/server.py`) + `kvlink/backends/hf_transformers.py` (pure PyTorch) + **KVLink Studio** (`--adapter helios|llama_cpp|openai|transformers`, 4-tab Bandwidth Waterfall, Pinned Read-Only KVB3 Libraries, Live Agentic Arena `80.5s` vs `101.2s` `6/6` real `pytest`, and Whole-File `Mini-Tetris ↔ Mini-Snake` `86.2 ms` swap).
  - Public Rust/SM120 **Flare / Helios** fork ([`matlowai/hyperflare-inference@kvlink-phase3-v071`](https://github.com/matlowai/hyperflare-inference/tree/kvlink-phase3-v071) `695086f8` + Arch #3 [`feat/arch3-inkling2-arch-profile`](https://github.com/matlowai/hyperflare-inference/tree/feat/arch3-inkling2-arch-profile) `72381527`): CoW `/v1/kv/patch`, inline `kvlink_brick_ids` + RAII auto-cull, stamped-`H` GDSF + `Stripped` reload (`SSD = OFF` default), post-load VRAM PEFT LoRA patcher, Stage 30 MicroLoop, `R1-0` `\n\n → Wait` Fork Governor, and `Inkling 2 Mini` SM120 local-ring stitch kernel.

---

## 2. Active Experiments & Next-Wave Blueprint (In Progress Now)

See **[`docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md`](docs/AGENTIC_MEMORY_OS_AND_2026_ARXIV_ROADMAP.md)** for full trace forensics, typed-plane specs, and 2026 arXiv references:

- **Zero-Leak Multi-Turn Agentic Benchmarks (`Harbor v0.4.5` Optimal Trio on Helios `695086f8`):**
  - **`Terminal-Bench 2.1 Code-Debug` (`32` tasks):** Raw first pass complete (**3-Plane KVLink Optimal Trio `13/32 [40.6%]` vs. Stock Flare `11/32 [34.4%]`, `+6.2 pp`, `3.27×` smaller `MeanPeakTail`**, `29` live swaps); fair symmetric `3600s` timeout retry for all `7` `1500s`-SIGKILLed arms (Stock `2` + KVLink `5`) is running now for the final 0-SIGKILL `32/32` receipt.
  - **`FeatureBench-Lite 30/30` (Zero-Leak physical `.git` scrub):** Queued immediately after `tb32` 0-SIGKILL retries (`3600s` timeout) + `text_3plane` ablation.
- **Flagship arXiv Paper Series:** Updating the flagship systems manuscript (`paper_kvlink_flagship`) and companion `5.25 KiB` detector paper with final `tb32`/`fb30` & 4-architecture receipts.
- **Next-Wave Systems & Research Priorities (from 2026 arXiv Synthesis):**
  1. **`ReplaySSM` / `DeltaLog` Input-Buffered GDN Checkpoints** (`arXiv:2610.13778`, `2608.15533`) in Helios — foundational primitive unlocking zero-copy `Power-SMC` (`2602.10273v3`), Idle-Window `Second Thought` over diverse `< 1 ms` brick views (`2608.13667`), and attention-layer parallel KV branch synthesis (`2606.14672` + Glue LoRA `v5`).
  2. **`10 KiB` Inter-Turn Amnesia Sensor + `30 KiB` Learned Brick Relevance Router:** Completing the `< 50 KiB` 3-micro-model autonomous memory OS alongside the shipped `5.25 KiB` intra-turn loop sensor.
  3. **Shared-Expert `W_down` Fast-Weights (`In-Place TTT` `2604.06169` + `TTT-E2E` `2512.23675` + `Doc-to-LoRA` `2602.15902`):** Cold parametric whole-repo gist on Qwen4's always-active shared expert (last 10–20 layers) paired with hot verbatim KVLink bricks for active editing.

---

## 3. Contributor-Ready Tracks ("Help Wanted" — Tracked in GitHub Issues)

These are concrete, self-contained engineering & research deliverables ready for PRs:

| Track | Difficulty | Summary & Spec Link |
| :--- | :---: | :--- |
| **Packaging & Portable Build (`pyproject.toml` SHIPPED → CMake/CI)** | `good first issue` | `pyproject.toml` (`pip install` + CLI entrypoints + `[transformers]` extra) is now shipped; CMake / GitHub Actions matrix CI alongside [`scripts/build_daemon.sh`](scripts/build_daemon.sh) remains open ([Issue #1](https://github.com/matlowai/KVLink/issues/1)). |
| **Cross-Tokenizer Seam Padding Audit** | `good first issue` · `research` | Audit `BpeValidPagePadder` across **Llama-3 BPE, DeepSeek BPE, Gemma/SentencePiece, and `tiktoken`** — verify which tokenizers suffer unmerged `[nl, nl]` / whitespace OOD shock and publish a universal seam-verified padder table ([Issue #2](https://github.com/matlowai/KVLink/issues/2)). |
| **Additional Architecture Validation (DeepSeek MLA + DSA, SWE-bench scale)** | `research` · `help wanted` | `Qwen3.8-27B` (`6/12`), `Inkling 2 Mini` (`23/23`), `Olmicro 2.7B` (`0.0000 nats` NoPE), and `Llama-3-8B` notebooks are live; highest-priority open family is **DeepSeek MLA + DSA** (compressed latent KV, zero recurrent state) and full SWE-bench-scale validation across non-Qwen models ([Issue #3](https://github.com/matlowai/KVLink/issues/3)). |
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
