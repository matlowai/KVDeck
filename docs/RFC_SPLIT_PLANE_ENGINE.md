# RFC: KVLink Split-Plane Workspace Engine (Forward Architecture Trajectory)

**Status:** Active Design Trajectory (`2026-12-05`)  
**Applies To:** `KVLink` runtime, `backends/llama_cpp` (`kvlink-llama`), future `kvlink-basalt` / `kvlink-vllm` / DeepSeek V4.1 (`MLA + DSA`) backends, and Orithra agent integration.

---

## 1. The Problem With Today's Agent Engines ("Append-Only Tape")

Every mainstream coding-agent runtime (Claude Code, Cursor, Codex, OpenHands, OpenAI `/v1/chat/completions`) models LLM memory as a **stateless, append-only text transcript (`messages[]`)**:

1. Turn 2 calls `read_file(foo.py)` → 4,000 tokens of `foo.py` are appended to the conversation KV cache.
2. Turn 6 calls `edit_file(foo.py)` → a diff is appended to the conversation KV cache.
3. Turn 14 calls `read_file(foo.py)` → a *second* copy of `foo.py` is appended.
4. By Turn 30–50, `70–85%` of the context window is **stale ghosts of old file versions and duplicate tool dumps** competing for attention with live code, until context fills up and destructive `/compact` wipes working memory.

Even modern prefix caches (SGLang RadixAttention, vLLM APC) only deduplicate identical append-only prefixes — they cannot mutate state in-place without invalidating everything after the edit.

---

## 2. The KVLink Paradigm: Split Address Space (State Plane vs. Trajectory Plane)

With **KVLink Resident Patch** (`24/24` at `117k`, `0` stale leaks, `383 ms` mid-repo edit) and **KVLink Modular Link** (Warm-Canonical `.kvb` KVBricks + Shared AST Repo-Map Brick 0, `5/5` on LongBench v2 Code up to `56k` at `224k–333k eff tok/s`), we can stop treating code state as chat history and instead organize the GPU KV cache like **OS virtual memory**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Segment 0: Pinned Control & Structural Map (Brick 0)                    │  ~1–4k tok (fixed + slack)
│   • System prompt + tool schema                                         │
│   • Shared AST Repo-Map (dir tree, classes, signatures, imports)        │
│   • Enforced >= 512-token warm-manifold floor (even on 1–3 file repos)  │
├─────────────────────────────────────────────────────────────────────────┤
│ Segment 1: Live Code State Plane (Mutable Workspace Memory)             │  100k–500k tok (~1.5–7 GiB Q8_0)
│   • L1 Resident Patch Pool: active files w/ +256 contiguous '\n' slack  │  ◄── mutated IN-PLACE on file save
│     + 62.9 MiB boundary recurrent checkpoints S[k] (DeltaNet/SSM only)  │      (old KV rows scrubbed, 0 leaks)
│   • L2 Paged KVBricks (.kvb): cold files mounted/evicted on demand      │  ◄── Warm-Canonical link (~5–40 ms)
│     (whole-file granularity; AST used for Brick 0 indexing, not splits) │
├─────────────────────────────────────────────────────────────────────────┤
│ Segment 2: Compact Trajectory Ledger (Episodic Agent Memory)            │  ~2k–6k tok (NO raw file dumps!)
│   • User goals, design decisions, compact edit summaries, test results  │  ◄── cheap ~200 ms causal resync
│   • File views logged as 1-line mount receipts (mounted src/foo.py)     │      after major Segment 1 patches!
├─────────────────────────────────────────────────────────────────────────┤
│ Segment 3: Active Turn Tail (Ephemeral Reasoning & Tool Call)           │  seq_cp isolated per query
│   • Optional Path Binder + active prompt + <think> (max_new >= 65536)   │  ◄── hot-swappable query-side LoRAs
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Engine Changes & Design Laws

### 3.1 Whole-File KVBricks + AST Structural Bindings (Not Sub-File Chunks)
Interim LongBench v2 Code benchmarks (`26.5k–56.0k` tokens, see [CODEBENCH_PRELIMINARY_ANALYSIS.md](reports/CODEBENCH_PRELIMINARY_ANALYSIS.md)) already established two key structural laws:
1. **Keep 1 file = 1 KVBrick (do not split normal files across sub-file AST breakpoints):** Splitting files mid-module severs intra-file DeltaNet/attention continuity (`arm5`/`arm6` dropped to `3/5` with `+0.09–0.14` NLL penalty vs whole-file `arm4` at `5/5`, `0.4149` NLL, `0.0123` KL).
2. **Use AST for Brick 0 & Invalidation Tracking:** AST parsing powers:
   - **Brick 0 (Shared AST Repo-Map):** Compact repo-wide map of paths, classes, function signatures, and imports — simultaneously serving as the warm-manifold primer and cross-file symbol map.
   - **Structural Dirty-Tracking:** Most real code edits stay inside a function body and leave Brick 0 untouched. Only signature/file-tree mutations patch Brick 0's slack slot.
   - **Minimum Warm Floor (`>= 512` tokens):** On small-file-count repos (`lbv2_04`: 3 giant files yielded only a `77`-token Repo-Map), Brick 0 must be padded (richer AST docstrings/call-graph or a neutral warm prefix) to at least `512` tokens so every downstream KVBrick clears the `L35–L39` cold-start cliff.

### 3.2 Eliminating Stale-Code Ghosts via In-Place Mutation
- Editing a file in L1 triggers `workspace.patch(path)`: restore `S[k-1]`, re-decode *only* that file inside its `[span_start, span_end + 256]` slot, and physically overwrite any shrunk tail with `\n` tokens (proven `0` deleted-canary leaks in Stage 4.5G/4.5H; empty-gap `rm()` is forbidden).
- Because the old K/V rows are physically overwritten, the model **cannot attend to deleted or outdated versions of a file**.

### 3.3 Cheap Causal Resync of Segment 2 (Conversation History)
When Segment 1 changes underneath Segment 2, Segment 2's KV was previously computed attending to the older code state.
- In an append-only engine, fixing that requires re-prefilling `150k` tokens (`~15 s`).
- In KVLink's Split-Plane engine, because `read_file` mounts bricks into Segment 1 instead of pasting raw code into chat, Segment 2 stays tiny (`2k–4k` tokens of pure decisions/diffs/test outputs).
- **Result:** After patching a file in Segment 1 (`~380 ms`), the engine can **re-decode just Segment 2 (`~200 ms`)** on top of the updated Segment 1 — delivering a **100% causally consistent `150k`-token workspace + conversation in ~0.6 seconds** with zero stale code anywhere in VRAM.

### 3.4 Replacing Stateless `messages[]` With a Stateful Workspace Daemon API
The OpenAI `/v1/chat/completions` contract cannot express mutable workspace planes or paged KVBricks. Forward `kvlink-server` exposes a stateful **Workspace Session API** (alongside an optional compatibility shim):

| Endpoint / Operation | Plane | Action | Expected Latency (`120k` repo) |
| :--- | :--- | :--- | :---: |
| `POST /kvlink/workspace/open` | Seg 0 + 1 | Build Brick 0 (`>= 512t` AST Repo-Map) + warm-prefill L1 resident set + `S[k]` checkpoints | `~14 s` (once per session) |
| `POST /kvlink/workspace/patch` | Seg 1 (+2) | In-place `S[k-1]` re-decode of edited file(s) inside `+256 \n` slack + optional Seg 2 resync | `~380–600 ms` |
| `POST /kvlink/brick/build` | L2 NVMe | Warm-Canonical `O(brick)` extraction (`~11k tok/s`) from parked resident primer → `.kvb` | `~0.1–0.5 s` / file |
| `POST /kvlink/workspace/mount` | Seg 1 (L2) | Link pre-compiled `.kvb` into open Segment 1 slot (RoPE relocate on GPU) | `~5–45 ms` |
| `POST /kvlink/workspace/unmount` | Seg 1 (L2) | Scrub slot with `\n` pad & release to free list | `< 5 ms` |
| `POST /kvlink/session/step` | Seg 2 + 3 | `seq_cp` base workspace, attach optional query-side LoRA, append compact turn & generate | `~25–45 ms` TTFT |

### 3.5 Strict Context Isolation for Multi-LoRA Serving (Gate 1 Fix)
Stage 4.5H caught a real `llama.cpp` adapter-clear leak (`KL = 0.00783` after `llama_set_adapters_lora(ctx, nullptr, 0, nullptr)`). Therefore, the engine enforces **dual-context separation**:
- **Writer Context (Base-Model Only, Never Attaches LoRAs):** Owns all Segment 0 / Segment 1 prefills, in-place patches, and `.kvb` brick builds (`KL = 0.000000` guaranteed).
- **Reader/Query Context(s):** Shares/copies base KV via `seq_cp` and freely hot-swaps lightweight query-side LoRAs (`36.9 MiB` Surgical No-MoE adapters) with zero KV invalidation.

---

## 4. Target Backends & Cross-Model Generalization

1. **`Qwen4-35B-A3B` (`backends/llama_cpp` — Proven Today):**
   - `30` Gated DeltaNet + `10` QSA Lightning Indexer (`Q8_0` KV = `14.10 KB/tok` → `~1.7 GiB` @ `120k`, `~14 GiB` @ `1M`).
   - Requires `S[k]` boundary checkpoints for Resident Patch and `>= 512t` Brick 0 warm floor for Modular Link.
2. **DeepSeek V4.1 / MLA + DSA Sparse-Attention Family (High-Priority Next Backend):**
   - Uses **Multi-Head Latent Attention (MLA)** + **DeepSeek Sparse Attention (DSA)** Lightning Indexer with partial-RoPE/NoPE keys — the exact same sparse-indexer + NoPE geometry that makes KVLink shine, *and* **zero recurrent SSM state `S` to checkpoint**.
   - In-place patching and Warm-Canonical `.kvb` linking should be both smaller per token (compressed latent KV) and structurally even simpler than hybrid DeltaNet models.
3. **Orithra Control-Plane Integration:**
   - Orithra already separates *live workspace state* from *episodic fold trajectories* at the orchestration layer (`orithra/typed-fold/v0`). KVLink brings that identical Split-Plane architecture directly into GPU KV memory, letting Orithra agents keep live multi-repo state resident across turns while keeping conversation logs tiny and drift-free.

---

## 5. Forward Implementation Roadmap

| Phase | Milestone | Exit Gate |
| :--- | :--- | :--- |
| **Phase 4.6 (In Progress)** | Complete 12/12 LongBench v2 Code (`25k–99k`) + RepoQA (`40Q`) + SWE-bench Verified (`12` self-verified `sympy`/`django` repos) | Verify `arm4` / Resident Patch parity vs Native Prefill on real `FAIL_TO_PASS` unit tests; validate `>= 512t` Brick-0 warm floor & hard `max_new >= 65536` (`64k`) standing order. |
| **Phase 5A** | Dual-context Gate 1 fix + `kvlink-server` HTTP daemon (`workspace/open`, `workspace/patch`, `session/step`) inside `backends/llama_cpp` | `KL = 0.000000` across LoRA query + base sync cycles; `inotify` live edit latency `< 500 ms` on `120k` repo. |
| **Phase 5B** | Split-Plane Agent Harness Prototype (`Segment 0..3` + `mount`/`unmount` tools + automatic Segment 2 resync) | Multi-turn (`20+` turn) edit-and-test coding loop with `0` stale-file hallucinations and `< 6k` Segment 2 growth. |
| **Phase 6** | Second architecture validation (**DeepSeek V4.1** MLA+DSA or second hybrid/sparse backend) | Confirm Warm-Canonical + Resident Patch laws generalize beyond `Qwen4-35B-A3B`. |
