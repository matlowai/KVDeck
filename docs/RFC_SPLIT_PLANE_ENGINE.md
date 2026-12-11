# RFC: KVDeck Split-Plane Workspace Engine (Forward Architecture Trajectory)

**Status:** Active Design Trajectory (`2026-12-05`)  
**Applies To:** `KVDeck` runtime, `backends/llama_cpp` (`kvlink-llama`), future `kvlink-basalt` / `kvlink-vllm` / DeepSeek V4.1 (`MLA + DSA`) backends, and Orithra agent integration.

---

## 1. The Problem With Today's Agent Engines ("Append-Only Tape")

Every mainstream coding-agent runtime (Claude Code, Cursor, Codex, OpenHands, OpenAI `/v1/chat/completions`) models LLM memory as a **stateless, append-only text transcript (`messages[]`)**:

1. Turn 2 calls `read_file(foo.py)` → 4,000 tokens of `foo.py` are appended to the conversation KV cache.
2. Turn 6 calls `edit_file(foo.py)` → a diff is appended to the conversation KV cache.
3. Turn 14 calls `read_file(foo.py)` → a *second* copy of `foo.py` is appended.
4. By Turn 30–50, `70–85%` of the context window is **stale ghosts of old file versions and duplicate tool dumps** competing for attention with live code, until context fills up and destructive `/compact` wipes working memory.

Even modern prefix caches (SGLang RadixAttention, vLLM APC) only deduplicate identical append-only prefixes — they cannot mutate state in-place without invalidating everything after the edit.

---

## 2. The KVDeck Paradigm: Split Address Space (State Plane vs. Trajectory Plane)

With **KVDeck Resident Patch** (`24/24` at `117k`, `0` stale leaks, `383 ms` mid-repo edit) and **KVDeck Modular Link** (Warm-Canonical `.kvb` KVBricks + Shared AST Repo-Map Brick 0, `5/5` on LongBench v2 Code up to `56k` at `224k–333k eff tok/s`), we can stop treating code state as chat history and instead organize the GPU KV cache like **OS virtual memory**:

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

## 2.5 The Relational Attention Database & Cross-Table KV Binding

Generalizing beyond source code alone, a non-turn-based KVDeck engine stops looking like a chat log and becomes a **Relational Attention Database** — a set of typed KV tables with distinct mutation cadences whose foreign-key joins are compiled directly into GPU attention space:

| KV Table | Contents | Mutation Cadence | Backing Mode |
| :--- | :--- | :--- | :--- |
| **`T0` Schema & Entity Registry** *(Brick 0)* | Global catalog of mounted IDs (AST repo map + table/entity primary keys, enforced `>= 512t` warm floor) | Structural / plan shifts (`~40 ms`) | Pinned root brick |
| **`T1` Reference** | Specs, docs, APIs, external libs, unchanged modules | Rarely — compile once to `.kvb` | Modular Warm-Canonical `.kvb` |
| **`T2` Current Code** | Active files currently being edited/debugged | On every save (`~150–380 ms`) | Hot `.kvb` or L1 Resident Patch |
| **`T3` Working Memory** | Current failing stack trace, active hypotheses, live constraints | Overwritten every step (dead traces scrubbed!) | Small mutable brick (`0.5k–2k` tok) |
| **`T4` Trajectory Tables** | Split cleanly into **Recently Done** (verified receipts), **Recent General Trajectory** (macro arc / ruled-out dead ends), and **Future Plans** (ordered next steps) | Compact delta per milestone (`~50–100t`) | Causally resynced tail (`1k–3k` tok) |

### The Front-Registry + Back-Join-Table Linkage Trick
Because `T1` (Reference), `T2` (Current Code), `T3` (Working Memory), and `T4` (Trajectory) are compiled into independent bricks, their internal KV rows never directly attended to each other during prefill. To maintain sharp cross-table attention as live linkages mutate, KVDeck generalizes the **AST Repo-Map + Binder** discovery into a two-sided sandwich:

1. **Front Anchor (`T0` Brick 0, `>= 512t`):** Assigns stable primary keys (`[SPEC:R4]`, `[CODE:slot_broker.py]`, `[PLAN:P2]`) *before* bricks are compiled so every table's headers land on the same warm manifold.
2. **Back Join-Table (`Live Linkage Binder`, `~200–400` tokens, decoded fresh at the tail in `~30 ms`):**
   ```text
   ### LIVE LINKAGE GRAPH (rev 14)
   - [GOAL] Fix R4 memory floor -> [CODE:slot_broker.py::RAM_FLOOR_GB] (edited rev 14)
   - [SPEC:spec.md#R4] <-> [CODE:slot_broker.py] (verify docstring sync)
   - [DONE#3] Bumped 14.0->19.5 -> [TEST:latest] PASS (12/12)
   - [RULED_OUT] Empty-gap rm() leaks deleted canaries
   - [NEXT#1] Patch docstring + run integration suite
   ```
   Because this tiny Join-Table Binder sits **after** `T1 + T2 + T3 + T4`, decoding it in `~30 ms` attends backward across every mounted table simultaneously — fusing the current live cross-table linkages directly into both **DeltaNet's final recurrent state `S`** and **QSA's Lightning Indexer keys** right before `<think>` begins, without recompiling `100k+` tokens of bricks.

   **Empirical motivation (`12/12` LongBench v2 Code):** Front Brick 0 *without* a Back Binder (`arm3_repomap_file`) scored `6/12` (`50%`, `KL = 0.0173`), whereas Front Brick 0 *plus* Back Binder (`arm4_repomap_file_binder`) jumped to `9/12` (`75%`, matching Native's `8k` run, `0/12` cutoffs) and cut KL **`2.3×` (`0.0173 → 0.0076`)**.

### 2.6 Data Model Selection: Relational Planes × Typed Graph × Incremental ECS Kernel
Comparing data models against GPU KV memory & sparse-attention mechanics:

| Data Model | Strength | Weakness Alone | Role in KVDeck |
| :--- | :--- | :--- | :--- |
| **Pure Relational (Tables)** | Hard memory lifecycles & hygiene (immutable vs. in-place patched vs. ephemeral overwrite) | Clunky multi-hop dependency walks | **Storage & eviction planes (`T0..T4`)** |
| **Pure Knowledge Graph** | Natural code/reasoning topology; 1–2 hop working-set paging & binder projection | Mushy lifecycles; stale nodes accumulate | **Typed edges & hyperedges (Orithra folds)** |
| **Incremental Build Graph (`Salsa` / `Adapton`)** | Memoized dirty-tracking + **early cutoff** (body edits don't invalidate Brick 0; dependent tests/hypotheses auto-flip to `[STALE_SINCE_REV_N]`) | Doesn't define memory eviction policy | **Reactive invalidation & freshness engine** |

**Recommended Core Kernel — ECS-Style World Kernel:** Model every tracked object (`file`, `spec`, `bug`, `test`, `plan_item`) as an **Entity** with composable components (`KVPayload`, `TableKind`, `ASTDigest`, `Edges/Fold`, `Heat/Residency`, `DirtyRev`), driven by a deterministic **4-System Tick**:
1. **`CompileSystem`** — async-compiles dirty `.kvb` bricks off the parked `>= 512t` primer (with Salsa-style early cutoff when public AST signatures don't change).
2. **`PagerSystem`** — walks active graph edges & entity heat to mount hot `.kvb` bricks into `S1` and `\n`-scrub cold ones back to L2 NVMe.
3. **`BinderSystem`** — serializes the active 1–2 hop subgraph + `[STALE]` flags into the `~300t` Back Join-Table Binder.
4. **`ThinkSystem`** — `seq_cp` fork → `<think>` (`>= 64k`) → apply entity mutations → discard ephemeral `S3`.

---

## 3. Core Engine Changes & Design Laws

### 3.1 Whole-File KVBricks + AST Structural Bindings (Not Sub-File Chunks)
Interim LongBench v2 Code benchmarks (`26.5k–56.0k` tokens, see [CODEBENCH_PRELIMINARY_ANALYSIS.md](reports/CODEBENCH_PRELIMINARY_ANALYSIS.md)) already established two key structural laws:
1. **Keep 1 file = 1 KVBrick (do not split normal files across sub-file AST breakpoints):** Splitting files mid-module severs intra-file DeltaNet/attention continuity (`arm5`/`arm6` dropped to `3/5` with `+0.09–0.14` NLL penalty vs whole-file `arm4` at `5/5`, `0.4149` NLL, `0.0123` KL).
2. **Use AST for Brick 0 & Invalidation Tracking:** AST parsing powers:
   - **Brick 0 (Shared AST Repo-Map):** Compact repo-wide map of paths, classes, function signatures, and imports — simultaneously serving as the warm-manifold primer and cross-file symbol map.
   - **Structural Dirty-Tracking:** Most real code edits stay inside a function body and leave Brick 0 untouched. Only signature/file-tree mutations patch Brick 0's slack slot.
   - **Minimum Warm Floor (`>= 512` tokens):** On small-file-count repos (`lbv2_04`: 3 giant files yielded only a `77`-token Repo-Map), Brick 0 must be padded (richer AST docstrings/call-graph or a neutral warm prefix) to at least `512` tokens so every downstream KVBrick clears the `L35–L39` cold-start cliff.
3. **Engine Law #4 — Active Tool / Output Schemas Must Live in `S3` / Back Binder, NOT Buried at `pos = 0`:** Stage 0 raw `<think>` trace autopsy (`2026-12-06`) proved that behind `28k+` independently compiled bricks (`NAIVE_ZERO` DeltaNet state + `2,048` top-k sparse QSA), exact JSON schema keys placed only at `pos = 0` inside `T0` get diluted — causing the model to solve code verbatim while improvising generic key names (`"file"`, `"search"`, `"replace"`). Keeping the ~45-token active action schema in the `S3` query tail / Back Binder costs `< 5 ms` and eliminates schema amnesia completely.
4. **Engine Law #5 — Minimum `.kvb` Brick Granularity (`min_brick_tokens = 256`):** Stage 4A 6-wave marathon autopsy (`2026-12-06`) caught a real micro-brick blind spot: compiling tiny mutable entities (`45`-token `config.py`, `60`-token `audit.py`, `70`-token `test:latest`, `40`-token `traj:ledger`) into separate micro-`.kvb` bricks fragmented QSA's 4-token block-pooled Lightning Indexer (causing the model to see only headers and miss 3-line bodies → `4/6` waves, `MeanGen = 7,312`). Routing entities `< 256` tokens straight into the **causally-fresh `S2` Inline Tail** while keeping large files (`>= 256` tokens) as Warm-Canonical `.kvb` bricks on `seq 0` simultaneously eliminates micro-brick blind spots, removes wasted `4 MB` micro-brick writes, AND unlocks `100%` `seq_cp` cache hits (`compose_ms = 0.0 ms`) across rapid edit waves! Also enforce **Ledger Canary Hygiene**: `[RECENTLY_DONE]` summaries must never echo deleted canary tokens back into the Back Linkage Binder.

### 3.2 Eliminating Stale-Code Ghosts via In-Place Mutation
- Editing a file in L1 triggers `workspace.patch(path)`: restore `S[k-1]`, re-decode *only* that file inside its `[span_start, span_end + 256]` slot, and physically overwrite any shrunk tail with `\n` tokens (proven `0` deleted-canary leaks in Stage 4.5G/4.5H; empty-gap `rm()` is forbidden).
- Because the old K/V rows are physically overwritten, the model **cannot attend to deleted or outdated versions of a file**.

### 3.3 Cheap Causal Resync of Segment 2 (Conversation History)
When Segment 1 changes underneath Segment 2, Segment 2's KV was previously computed attending to the older code state.
- In an append-only engine, fixing that requires re-prefilling `150k` tokens (`~15 s`).
- In KVDeck's Split-Plane engine, because `read_file` mounts bricks into Segment 1 instead of pasting raw code into chat, Segment 2 stays tiny (`2k–4k` tokens of pure decisions/diffs/test outputs).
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

### 3.6 Base-Model Viability vs. Zero-Invalidation Surgical No-MoE Adapters
Can a non-turn-based Split-Plane engine work zero-shot on base models, or will it require an adapter — and can an adapter *improve* output quality without degrading general coding/reasoning?

1. **Zero-Shot Base-Model Odds:**
   - **Single-step / light multi-turn (`T0..T2` + Back Binder): High (`~75–85%`).** Already evidenced by base `Qwen4-35B-A3B` matching Native on `101.8k` LongBench v2 (`10/12` @ `55×`) and `6/6` on HELIOS-9 radical rewrites with zero training.
   - **Deep autonomous 20–100+ tick ECS loops (`S3` dropped every tick): Moderate (`~40–60%` base-only → `~90%+` with a lightweight query-side adapter).** Base models were RL'd on append-only transcripts, so over long non-turn loops they can redundantly try to re-read already-mounted `S1` files, emit verbose/incomplete `T4` ledger deltas, or under-exploit `[STALE]` / `[LINK]` edges in the Back Binder.
2. **How to Train/Attach an Adapter With *Zero* Coding Degradation & *Zero* KV Invalidation:**
   - **Freeze the 256 MoE Experts (`36.9 MiB` Surgical No-MoE LoRA):** Proven on `Qwen4-35B-A3B` (`141 tok/s`, `14/14` strict at `121k` tokens with zero KV invalidation when hot-swapped at query time). Targeting only Attention + GDN + QSA Indexer projections sharpens cross-brick routing without perturbing the model's core coding weights.
   - **Preserve `<think>` CoT Traces in Training Data:** Never train on no-think-only SFT (which dampened epistemic recall in Nudge Flywheel §12); train with full `<think>` traces + KL/DPO regularization against base reasoning.
   - **Role-Swapped Multi-Adapter Serving (Strict `0.00%` Codegen Degradation Option):** Because `S0+S1+S2` KV stays base-model-clean and query-side LoRAs hot-swap in `< 1 ms`:
     - **`kvlink-navigator` LoRA (`36.9 MiB`):** Handles `PagerSystem` decisions (`mount`/`unmount`), emits crisp `T4` ledger deltas, and navigates `[STALE]`/`[LINK]` graph edges.
     - **Base Model (`0` LoRA):** Runs pure code synthesis / deep `<think>` reasoning steps (mathematically guaranteed `0%` degradation on base coding capability!).
     - **`skeptic / verifier` LoRA (`dpo_v4_nomoe`):** Audits generated patches against `T1` Reference Specs & `T3` Test Outputs.
3. **Why KVDeck Can *Beat* Native Append-Only Quality:** On sparse-attention models (`Qwen4` `2,048`-tok QSA window, `DeepSeek V4.1` DSA), append-only transcripts waste a large fraction of the top-`k` attention budget on obsolete file versions and old tool dumps. Scrubbing dead state + injecting an explicit Back Join-Table Binder concentrates the Lightning Indexer's `2,048` slots strictly onto live code and active causal links — making KVDeck a potential **quality upgrade**, not just a `40–55×` speedup.

### 3.7 Horizon Concept (Phase 7): KV-Native Subagent IPC & Self-Curating Block Manager
Once Modular Warm-Canonical `.kvb` linking + the ECS/Graph Workspace Kernel are proven, two higher-order unlocks fall straight out of the architecture:

1. **Zero-Loss Subagent Handoffs ("KV-Native Swarm IPC"):**
   - Today, parallel research subagents read `30k–50k` tokens each and compress their findings into lossy English prose summaries (dropping subtle signatures, line numbers, and edge cases), forcing the coordinator to re-read and re-prefill files anyway.
   - Under KVDeck, subagents explore a `2M`-token codebase, discard dead ends, and deliver a **`KVDelivery` bundle**: the exact minimal set of **pre-warmed `.kvb` bricks** (already aligned to the shared `>= 512t` Brick-0 manifold) + a tiny `50–150`-token **Linkage Delta** (graph edges + `[FINDING]` / `[CONFLICT]` / `[RULED_OUT]` nodes).
   - The coordinator mounts all subagents' curated `.kvb` blocks directly into GPU VRAM in **`~40–80 ms`** — inheriting verbatim sensory memory with **zero re-prefill cost and zero lossy-summary amnesia**.
2. **RL-Trained Self-Curating Block Manager (`36.9 MiB` `kvlink-curator` LoRA):**
   - A tiny, fast (`141 tok/s`, `< 1 ms` hot-swap) Surgical No-MoE LoRA trained strictly for **memory curation** (`keep` / `evict` bricks, `link` cross-table edges, `promote` crisp `T4` ledger deltas, `package_handoff` for subagent deliveries).
   - **Clean, objective RL/DPO training loop:** Freeze the Base Model completely (guaranteeing **`0.00%` degradation** on base coding/reasoning) and reward the `kvlink-curator` LoRA directly by whether the **frozen Base Model** passes downstream SWE-bench / RepoQA / multi-hop coding tests using the Curator's chosen `.kvb` subset + Back Linkage Binder, penalized by mounted token count and latency.

### 3.8 Exploratory Concept: `<think>` Stream Loop-Breaker & Natural Thought-Injection *(Open Design Thread)*
> **Status:** Early brainstorm — **needs deeper design thought before committing to an approach.** Always log full raw `<think>` traces (`capture_raw_output=True` default ON) first so we can inspect actual loop failure signatures before building interventions, and keep any future loop-breaker strictly behind an explicit `EngineConfig.use_loop_breaker` toggle with `loop_nudges` telemetry so raw un-nudged baselines stay unmasked.

Motivation: On `64k`-budget thinking runs (`Qwen4-35B-A3B` on RepoQA `arm2_warm512_neutral`), a model can get trapped in a local minimum inside `<think>` and burn `65,536` tokens (~8 minutes) even when NLL is low (`0.13`). Rather than distorting code/JSON tokens with blunt global `repeat_penalty`/`presence_penalty`, a stream-watcher can leave healthy reasoning 100% untouched and intervene *only* when looping is detected by force-decoding ~20 tokens of natural first-person meta-cognition straight into the live KV stream (`"Wait — I'm going in circles here. Let me stop re-verifying, commit to the strongest direct evidence, and move on."`), escalating to clean `</think>\n` closure if it still loops.

Candidate detector options to evaluate later:
- **Option A — Tier 0 Zero-Model Stream Detector (`< 0.1 ms` in C++ `generate_toks`):** Rolling token n-gram / paragraph SimHash similarity over the last ~`1k` `<think>` tokens to catch verbatim and near-verbatim loops at zero GPU cost.
- **Option B — Tier 1 Semantic Indecision Classifier (Hidden-State Probe / Nudge Flywheel):** Lightweight linear probe over Qwen4's own sentence-end hidden states (or a tiny `Nudge Flywheel`-trained classifier) to catch paraphrased oscillation loops (*"maybe A... wait maybe B... wait A..."*).
- **Option C — KVDeck Pager Escalation Hook:** When a loop keeps referencing an unmounted symbol, instead of only nudging the model to guess, trigger `PagerSystem` to hot-mount the missing `.kvb` brick or retry `S3` with a `[RULED_OUT]` breadcrumb.

---

## 4. Target Backends & Cross-Model Generalization

1. **`Qwen4-35B-A3B` (`backends/llama_cpp` — Proven Today):**
   - `30` Gated DeltaNet + `10` QSA Lightning Indexer (`Q8_0` KV = `14.10 KB/tok` → `~1.7 GiB` @ `120k`, `~14 GiB` @ `1M`).
   - Requires `S[k]` boundary checkpoints for Resident Patch and `>= 512t` Brick 0 warm floor for Modular Link.
2. **DeepSeek V4.1 / MLA + DSA Sparse-Attention Family (High-Priority Next Backend):**
   - Uses **Multi-Head Latent Attention (MLA)** + **DeepSeek Sparse Attention (DSA)** Lightning Indexer with partial-RoPE/NoPE keys — the exact same sparse-indexer + NoPE geometry that makes KVDeck shine, *and* **zero recurrent SSM state `S` to checkpoint**.
   - In-place patching and Warm-Canonical `.kvb` linking should be both smaller per token (compressed latent KV) and structurally even simpler than hybrid DeltaNet models.
3. **Orithra Control-Plane Integration:**
   - Orithra already separates *live workspace state* from *episodic fold trajectories* at the orchestration layer (`orithra/typed-fold/v0`). KVDeck brings that identical Split-Plane architecture directly into GPU KV memory, letting Orithra agents keep live multi-repo state resident across turns while keeping conversation logs tiny and drift-free.

---

## 5. Forward Implementation Roadmap

| Phase | Milestone | Exit Gate |
| :--- | :--- | :--- |
| **Phase 4.6A (In Progress)** | Fast 4-arm `64k`-compliant sweep (`arm0`, `arm2`, `arm4`, `arm6` @ `--max-new 65536`, `n_ctx=196608`, `b0 >= 512t`) across LongBench v2 clipped tasks (`4/4` done!), RepoQA (`40Q`), and SWE-bench Verified (`12` `sympy`/`django` repos) | Verify `arm2`/`arm4`/Resident Patch parity vs Native on real `FAIL_TO_PASS` unit tests with `0` cutoffs and full `MeanGen`/`MaxGen` telemetry. |
| **Phase 4.6B (Diagnostic Ablation)** | **Failure-Mode & Negative-Control Sweep (`64k`):** Re-run the weaker/failing arms (`arm1_cold_file`, `arm3_repomap_file` no-binder, `arm5_repomap_ast_binder`) on the exact same `64k` RepoQA + SWE-bench + LongBench suites | Causally isolate *why* each failure happens: `arm1` vs `arm2` (Warm Manifold), `arm3` vs `arm4` (Back Join-Table Binder), `arm4` vs `arm5`/`arm6` (Whole-File vs Sub-File AST continuity). |
| **Phase 5A** | Dual-context Gate 1 fix + `kvlink-server` HTTP daemon (`workspace/open`, `workspace/patch`, `session/step`) inside `backends/llama_cpp` | `KL = 0.000000` across LoRA query + base sync cycles; `inotify` live edit latency `< 500 ms` on `120k` repo. |
| **Phase 5B** | Split-Plane Agent Harness Prototype (`Segment 0..3` + `mount`/`unmount` tools + automatic Segment 2 resync) | Multi-turn (`20+` turn) edit-and-test coding loop with `0` stale-file hallucinations and `< 6k` Segment 2 growth. |
| **Phase 6** | Second architecture validation (**DeepSeek V4.1** MLA+DSA or second hybrid/sparse backend) | Confirm Warm-Canonical + Resident Patch laws generalize beyond `Qwen4-35B-A3B`. |
| **Phase 7 (Horizon)** | **KV-Native Subagent IPC (`KVDelivery` bundles) & RL-Trained `36.9 MiB` `kvlink-curator` LoRA** | Subagents deliver curated `.kvb` blocks + graph edges into coordinator VRAM in `< 80 ms`; Curator LoRA trained against frozen-base-model pass rate beats manual/heuristic paging with `0%` base coding degradation. |
| **Phase 8 (Cross-Lab Research)** | **`KVDeck × DeTangle × Plato's Key` Mechanistic Weight Surgery** (`M1` activation X-ray of Check-Before-Assuming / Loop-Escape / Edge-Following circuits → `M2` DeTangle orthogonal online steering → `M3` gradient-free `~10–36 MiB` Surgical No-MoE GGUF LoRA baking → `M4` Plato's Key cross-model transfer to DeepSeek V4.1) | `M1` localizes clean control layers (`L27–L39`); `M2` flips knee-jerk assumptions to real tool calls with `0` coding/JSON bleed; `M3` bakes into zero-KV-invalidation query-side GGUF LoRA. |

---

## §5. Empirical Validation Addendum (`2026-12-06` Overnight Campaign — Laws #4–#6 & `llama_synchronize` Fix)

Overnight GPU 1 execution (Stages 0–7B, hard `>= 65,536` floor, official `Qwen4-35B-A3B` Thinking Mode sampling, full raw `<think>` trace capture) empirically locked in three additional Engine Laws and one critical CUDA-level invariant:

1. **Engine Law #4 (`Schema-in-Tail`):** Active tool/output JSON schemas (`~45` tokens) MUST live in the `S3` query tail / Back Binder, never buried at `pos = 0` inside `T0` behind independently compiled bricks (`1/3 → 3/3` arms passing Stage 1, `26.1×` faster prefill).
2. **Engine Law #5 (`min_brick_tokens = 256`):** Tiny hot mutable entities (`< 256` tokens: config files, test outputs, trajectory ledgers) suffer QSA 4-token block-pooling blind spots when compiled as standalone micro-bricks. Routing `< 256t` entities into the causally-fresh `S2` Inline Tail while keeping `>= 256t` files as `.kvb` bricks on `seq 0` lifted 6-wave marathon pass rate `4/6 → 6/6` (1-shot, `7.0×` faster wall, `12.9×` less context growth) and delivered our **`124k` `2.65×` end-to-end wall-time victory (`34.1 s` vs `90.5 s`, `50.3×` prefill, `4.6×` less VRAM)**.
3. **Engine Law #6 (`Never Freeze Mutable Symbol Maps in T0`):** In L1 Checkpointed Resident Memory, freezing a mutable Repo-Map inside immutable `system_text` creates stale-symbol contradictions the moment a file grows or shrinks. Mounting `__repo_map__` as **patchable Slot 0** (auto-maintained by `kvlink/server.py v0.3` alongside every `resident_patch`, with transparent `slot_overflow` auto-compaction) lifted L1 Resident Patch to **`10/10` (`100%`) at `45.4k` (`83.0×` query PF, `MeanGen = 290.9` vs Native `437.3`, `2.52×` wall)**, **`6/6` (`100%`) at `128.4k` (`135.2×` query PF, `MeanGen = 303.0` vs Native `293.7`, `2.55×` wall)**, **`10/10` across 10 waves with 2 transparent auto-compactions**, and **`8/8` (`100%`, `2.07×` wall) on an 8-turn stateful OpenAI `S2` conversation ring**.
4. **Critical Backend Invariant (`llama_synchronize(ctx)` Before Snapshotting):** `llama_decode` returns before the asynchronous Blackwell CUDA stream finishes layers `L31, L35, L39`. Without `llama_synchronize(ctx)` before `llama_kv_brick_snapshot_live_range`, sequential `.kvb` compiles silently copied the *previous* brick's `L31..L39` tensors (`345k/351k` diff bytes while `L3..L27` were `0/351k` diff). Adding `llama_synchronize(writer_ctx)` made sequential `.kvb` builds **100% bit-exact SHA-256 across 12.03 MB** and skyrocketed Stage 4B Modular `.kvb` from **`4/10 (811.4 s, MeanGen = 8,053, 1 cutoff) → 9/10 (56.0 s, 7/7 strict file provenance, MeanGen = 572.9, 0 cutoffs, 1.78× faster wall than Native)`**!
5. **Proven Production Two-Tier Routing Rule:**
   - **Active Live Repo (`<= 128k` tokens):** **L1 Checkpointed Resident Patch + Law #6** (`100%` accuracy, `1.0×` Native `MeanGen`, `83×–135×` query prefill, `2.0×–2.6×` end-to-end wall speedup, transparent auto-compaction, Gate-1 bit-exact LoRA).
   - **Virtual-Memory Overflow (`> 128k`), Cross-Repo RAG, & `O(1)` Multi-Branch Forking:** **Sync-Fixed Warm-Canonical Modular `.kvb` + Token-Budgeted Graph Pager (`<= 24k–32k` active window) + Laws #1–#5** (`100%` 1-shot `pytest`, `50×` prefill, `4.6×` less VRAM, `62 ms` `O(1)` branch switching).
