# KVLink

**KVLink** is a dynamic linker and resident memory runtime for LLM KV caches. Instead of re-prefilling static or slowly changing contexts from scratch, KVLink compiles documents into pre-warmed **KVBricks (`.kvb`)** and links or hot-patches them directly into an inference backend's GPU KV memory in milliseconds.

- **KVLink** — the engine / linker (mounts, relocates, and in-place hot-patches KV memory across inference backends).
- **KVBricks (`.kvb`)** — the compact, warm-canonical `Q8_0` KV object modules (`14.10 KB/tok` on `Qwen4-35B-A3B`) compiled once and linked on demand.
- **Backends** — backend-agnostic architecture; `llama.cpp` ([backends/llama_cpp/](backends/llama_cpp/)) is the first reference backend.

---

## Two-Architecture Split (Proven on `Qwen4-35B-A3B`)

All benchmarks below were measured on `blackforge` (`RTX PRO 6000 96 GiB` Blackwell `sm_120a`, `Qwen4-35B-A3B UD-Q6_K_XL`, `Q8_0` KV = `14.10 KB/tok`). Full mechanistic reports and JSON receipts live in [docs/reports/](docs/reports/) and [experiments/results/](experiments/results/).

| Mode | Best Use Case | Verified Accuracy | True Gold NLL (↓) | Wall Time (sync/link + TTFT) | Equiv. Prefill (e2e) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Native Prefill** *(baseline)* | Anything | `18.4k`: `4/6` (+2 greedy loops)<br>`34.9k`: `12/12` BP (`23/24` file) | `0.1416` (`18.4k`)<br>`0.0146` (`35k` BP) | `1.77–1.84 s` (`18.4k`)<br>`3.31 s` (`34.9k`)<br>`14.0–14.9 s` (`117k`) | `7.8k–10.5k tok/s` | Baseline |
| **1. KVLink Resident Patch**<br>*(Checkpointed In-Place Resident Repo, `newline_pad_256`)* | Live active codebases & workspaces (frequent in-place file edits) | **HELIOS-9 (`18.4k`, 45% rewritten):** **`6/6` (100%)**, `0` leaks<br>**HQ×Orithra (`117k`, 15 files):** **`24/24` file · `24/24` val · `23/24` strict**, `0` leaks<br>**+ `36.9 MiB` query-side LoRA:** **`14/14` (100%)** | **`0.1672`** (`1.18×` native on HELIOS-9) | `117k` 1-file edit: `383 + 31 ms`<br>`117k` 2-file edit: `1,523 + 31 ms`<br>`117k` warm query: `0 + 31 ms` | **`283k tok/s`** (1-file edit)<br>**`75k tok/s`** (2-file edit)<br>**`3.83M tok/s`** (warm query) | **GO (base model)**<br>*(Gate 1 LoRA-clear context isolation open)* |
| **2. KVLink Modular Link**<br>*(Warm-Canonical Independent KVBricks, `512–6.8k` Resident Primer)* | Dynamic mix-and-match RAG, pre-cached dossiers & arbitrary document sets | **HELIOS-9 (`18.4k`, 0 cross-chunk prefill):** **`6/6` (100%)**, `0` leaks<br>**HQ×Orithra (`34.9k`, 8 overlapping Python files, reverse-OOD sci-fi primer):** `512` tok primer = **`8/12` strict (`9/12` file)**; `6.8k` + Path Binder = **`16/24` file, `22/24` val (92%)** | **`0.2181`** (`18.4k` vs `0.3268` cold)<br>**`0.0575`** (`35k` BP vs `0.2831` cold — **`5×` drop**) | `18.4k`: `41.4 + 33.4 ms`<br>`34.9k`: `71.7 + 42.1 ms`<br>*(Brick build: `11,017 tok/s`, `0 ms` primer re-decode)* | **`246k tok/s`** (`18.4k`, `24×`)<br>**`307k–348k tok/s`** (`34.9k`, `29–33×`) | **Viable for distinct docs / RAG** *(overlapping-code filename binding `16/24` trails Resident `24/24`)* |
| **Cold Independent KVBricks** *(primer = 0)* | *(retired)* | `18.4k`: `3/6` · `34.9k`: `2/12` BP | `0.3268` (`18.4k`)<br>`0.2831` (`35k`) | `37–71 ms` + TTFT | `250k–335k tok/s` | **NO-GO (retired)** |

---

## Core Discoveries

1. **The L35–L39 QSA Cold-Start Cliff:** On hybrid attention/SSM models like `Qwen4-35B-A3B` (`30` Gated DeltaNet layers + `10` QSA/Lightning Indexer layers with `75%` NoPE keys), extracting independent KVBricks from `pos ≈ 0` / cold `S ≈ 0` permanently stamps the NoPE dimensions with a cold-start attention-sink transient. `L39` indexer keys collapse to `cos = 0.496` (`CKA = 0.281`), breaking Lightning Indexer routing (`2–3/12` vs Gold `9/12`).
2. **Warm-Canonical KVBrick Extraction (`O(brick)`):** Keeping a single neutral `512–6.8k`-token resident primer parked once in VRAM (`~95 MiB`), decoding each brick after it, and slicing off the primer lifts `L39` `idx_raw` cosine by `+0.173` (`0.496 → 0.669`) with zero training, cuts reverse-OOD `35k` NLL `5×` (`0.2831 → 0.0575`), and reaches `6/6` (100%) on HELIOS-9 at `246k eff tok/s`.
3. **Checkpointed In-Place Resident Patch (`117k+` Tokens):** For live repos where exact file attribution across heavily overlapping code is mandatory, keeping the workspace resident in VRAM with `62.9 MiB` boundary DeltaNet `S[k]` checkpoints and `+256`-token contiguous `\n` slack slots allows in-place file re-decoding without shifting downstream RoPE positions (`24/24` file/val at `117k`, `0` shrunk-tail canary leaks, zero KV invalidation when hot-swapping query-side LoRAs).

---

## Repository Layout

- [docs/SCOREBOARD.md](docs/SCOREBOARD.md) — **Permanent Feature-Flagged A/B Scoreboard (`GPU 1`):** Stage 0–5C verified receipts, including:
  - **Stage 4B (`45.4k` overlapping 10-file Python repo + live GROW/SHRINK + LoRA):** **L1 Resident Patch + Law #6 = `10/10` (`100%`), `83.0×` query prefill (`36–50 ms` TTFT), `MeanGen = 290.9` vs Native `437.3` (`1.50×` shorter — zero thought tax!), `39.6 s` vs Native `99.7 s` (`2.52×` faster total wall!)**; **Sync-Fixed Modular `.kvb` = `9/10`, `7/7` strict file provenance, `56.0 s` (`1.78×` faster wall than Native, up from `4/10` / `811 s` after fixing the 1-line `llama_synchronize` GPU race!)**.
  - **Stage 3 v2 (`124k` real monorepo):** `M2_kvlink_paged_24k` = **`34.1 s` vs Turn Tape `90.5 s` (`2.65×` faster total end-to-end wall time, `50.3×` faster prefill, `100%` 1-shot `pytest`, `0` leaks, `0` cutoffs)**.
  - **Stage 5C (`kvlink/server.py v0.3` OpenAI `/v1/chat/completions` + L1 Resident HTTP Marathon):** **`15` live turns (`3/3` `pytest` waves 1-shotted) in `59.7 s` total (`49.2 ms` mean HTTP TTFT, `MeanGen = 346.3`, `0` cutoffs, HTTP 400 `64k` floor guard, Gate-1 bit-exact `resident_hash`)**.
- [kvlink/](kvlink/) — **v0.3 Split-Plane ECS World Kernel, Live Watcher & OpenAI-Compatible HTTP Server (Python):** `ecs.py`, `systems.py`, `client.py`, `watcher.py` (`WorkspaceFileWatcher`), `server.py` (`POST /v1/chat/completions`, `/kvlink/resident/{open,patch,step}`, `/kvlink/workspace/*`, `/kvlink/session/step`).
- [backends/llama_cpp/daemon/kvlink_daemon.cpp](backends/llama_cpp/daemon/kvlink_daemon.cpp) — **v0.3 Dual-Context Stateful Daemon:** L1 Checkpointed Resident Patch (`resident_open`/`resident_patch`/`resident_step` with `+256` `\n` slack) + Warm-Canonical `.kvb` `seq_cp` pool + `llama_synchronize` bit-exact extraction + Gate-1 bit-exact base/LoRA isolation + hard `>= 65536` (`64k`) output floor.
- [docs/reports/EXP6_SPLIT_PLANE_ECS_REPORT.md](docs/reports/EXP6_SPLIT_PLANE_ECS_REPORT.md) — **Live GPU 1 Showdown Receipt:** 6-tick Non-Turn-Based KVLink ECS vs. Append-Only Tape (`0` stale leaks, `15.7×–26.8×` faster prefill, `8.5×–10×` Lightning Indexer enrichment on mutated `T1`/`T2` bricks, **Phase 5 Gate 1 CLOSED bit-exact** `0x8740872777754fbe`).
- [docs/RFC_SPLIT_PLANE_ENGINE.md](docs/RFC_SPLIT_PLANE_ENGINE.md) — **Forward Trajectory RFC:** Split-Plane Workspace Engine, Relational Attention Database (`T0..T4`), ECS/Salsa Kernel, Zero-Invalidation Surgical No-MoE LoRA strategy, and Phase 7 KV-Native Subagent IPC / `kvlink-curator` LoRA.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — KVLink modes (Resident Patch + Modular Link), `.kvb` KVBrick contract, and backend adapter interface.
- [docs/reports/CODEBENCH_PRELIMINARY_ANALYSIS.md](docs/reports/CODEBENCH_PRELIMINARY_ANALYSIS.md) — **LongBench v2 Code (`12/12` up to `101.8k` tok + `4/4` `64k` Rerun):** `arm2_warm512_neutral` hits **`10/12` (83%, exact Native parity, `4/4` on `64k` rerun)** at **`408k tok/s` (`55×` faster)**; `arm4_repomap_file_binder` holds lowest KL (`0.0076`) & brick NLL (`0.3756` on `64k`) at **`41×` faster**; `arm6_repomap_ast` jumped to `9/12` once freed from the `8k` cap (`MaxGen = 10,730`).
- [docs/reports/PHASE45_RESIDENT_REPO_REPORT.md](docs/reports/PHASE45_RESIDENT_REPO_REPORT.md) — Phase 4.5A–4.5H fresh-eyes audit, Mythos 5.2 production gates, and `117k` Checkpointed Resident Repo breakthrough.
- [docs/reports/WARM_CANONICAL_PLATO_REPORT.md](docs/reports/WARM_CANONICAL_PLATO_REPORT.md) — HELIOS-9 4-chunk radical rewrite showdown, 10-layer OOD QSA geometry X-Ray, Plato's Key test, and Warm-Canonical KVBricks revival.
- [backends/llama_cpp/](backends/llama_cpp/) — Reference `llama.cpp` backend patch, engine implementation, benchmark drivers, and Phase 3/4 legacy snapshots.
- [experiments/python/](experiments/python/) — Phase 1–2 prototypes (Pre-RoPE, DeltaNet Monoid SegTree, Hot-Suffix), HELIOS-9 dossier generator, and Plato's Key OOD fitter.
- [experiments/results/](experiments/results/) — Raw JSON telemetry and verification receipts across every campaign stage (including `codebench_lbv2_5task_preview.json`).

---

## Forward Engine Trajectory (See [RFC_SPLIT_PLANE_ENGINE.md](docs/RFC_SPLIT_PLANE_ENGINE.md))

1. **Finish CodeBench Acid Tests (In Progress):** Complete 12/12 LongBench v2 Code (`25k–99k`), RepoQA (`40Q`), and SWE-bench Verified (`12` self-verified `sympy`/`django` repos).
2. **Enforce Empirical Brick-0 & Granularity Laws:** Keep **whole-file KVBricks** (AST powers Brick 0 structural maps & invalidation, not sub-file chopping), enforce a **`>= 512`-token warm floor** on Brick 0, and enforce the hard **`>= 64k` (`65536`)** `<think>` output ceiling with `MeanGen` / `MaxGen` / `Cutoffs` tracking.
3. **Close Gate 1 (`cleared_lora` dual-context isolation) & Build Stateful `kvlink-server`:** Move beyond stateless `messages[]` to a **Split-Plane Workspace Engine** (`workspace/open`, `workspace/patch`, `workspace/mount`, `session/step`) where edits mutate Segment 1 in-place (`~380 ms`), `read_file` mounts `.kvb` bricks instead of bloating chat, and tiny `2k–4k`-token Segment 2 conversation history resyncs causally in `~200 ms`.
4. **Cross-Architecture Validation:** Port KVLink's backend adapter to **DeepSeek V4.1** (`MLA + DSA` sparse indexer, zero recurrent SSM state) and wire directly into **Orithra**.
