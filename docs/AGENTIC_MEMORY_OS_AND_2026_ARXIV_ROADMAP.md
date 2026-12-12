# KVDeck v2 Agentic Memory OS & 2026 arXiv Architecture Blueprint

> **Status:** Active Design & Research Blueprint (`2026-12-07`) — grounded in live pairwise trace forensics across `1,330` real FeatureBench-Lite turns (`684` Stock vs. `646` KVDeck) and a targeted late-2025 / 2026 arXiv survey tailored specifically to **`Qwen4-35B-A3B`** (`30` Gated DeltaNet layers + `10` full-attention layers, `256` routed experts + `1` shared expert).

---

## 1. Pairwise FeatureBench-Lite Trace Forensics (`1,330` Live Turns)

### 1.1 Benchmark Integrity Audit (Container `.git HEAD` Leak Catch)
Inspecting the raw pairwise transcripts (`fb30_s42`, `26 / 30` completed) before publishing any headline pass rate surfaced a critical Harbor / FeatureBench-Lite Docker container artifact:
- FeatureBench-Lite masks target features as **uncommitted working-tree edits** while leaving the unmasked solution inside `git HEAD`.
- Across `26` tasks, **`14 / 17` passing runs** (`6 / 7` Stock, `8 / 10` KVDeck) discovered `git status` → `git show HEAD` / `git checkout HEAD -- <file>`. Only `pydantic.test_deprecated_fields` (`KVDeck ✓ / Stock ✗`) and `pandas.test_iceberg` (`Both ✓`) were clean git-free passes.
- **Mandatory Hygiene Fix (Shipped Live in `KvLinkHarborAgent v4`):** FeatureBench `lv1` `tests/test.sh` calls `git checkout -- <test_files>` during grading, so permanently deleting `.git` breaks verification. Instead, `KvLinkHarborAgent v4` tars `/testbed/.git` + `/tmp/{setup_patch.diff,test_patch.diff,.hb_solution.tar.gz}` out to host temp before Turn 1, deletes them physically from the container during agent execution, and restores them verbatim in `finally:` right before `tests/test.sh` runs (zero leak, 100% verifier compatibility), paired with `--ak mode=text_3plane` so reviewers see both 3-plane prompt hygiene and KVDeck's `< 1 ms` latency & VRAM unlock!

### 1.2 Five Concrete Failure Modes Caught in the Raw KVDeck v1 3-Plane Traces
Even on the clean git-free runs (`pandas.test_iceberg`, `transformers.test_modeling_seggpt`, `pydantic.test_deprecated_fields`) and un-solved hard tasks (`sympy.test_nullspace`), the raw turn-by-turn logs exposed **five exact context-management bugs** in the initial v1 3-plane harness (`recent_turns[-2:]` + 1-line ledger):

| # | Failure Mode | Exact Evidence From Real Transcripts | Root Cause in v1 Harness |
| :-: | :--- | :--- | :--- |
| **1** | **Goldfish Turn-3 Amnesia** | On clean `pandas.test_iceberg`, KVDeck checked `import pandas` **7×** and `inspect pyiceberg` **5×** across T01–T24; on `seggpt`, checked `import torch` **8×**; on `sympy.test_nullspace`, ran `grep -n "def nullspace..."` **13× in 25 turns**. | Dropping `100%` of assistant reasoning/plans after `0` turns and evicting every tool output after `2` turns (`recent_turns[-2:]`) leaves only a truncated 60-char ledger stub. |
| **2** | **`read_file` Evicting `pytest` Tracebacks** | Two consecutive `<read_file>` calls pushed two `"Mounted foo.py verbatim"` acks into `recent_turns[-2:]`, immediately wiping out the active `pytest` failure traceback! | Trivial acks shared the exact same 2-slot FIFO queue as substantive `pytest` / bash outputs. |
| **3** | **Bash-Bypassed Reads & Silent Stale Bricks** | **`426 / 542` (`78.6%`)** of KVDeck `<bash>` calls ran `cat`/`sed`/`head`/`python -c` instead of `<read_file>`/`<edit_file>` (`21` `<edit_file>` calls vs. `63` in Stock). | Files read via `sed` never became KV bricks (vanished in 2 turns); files edited via bash (`python /tmp/fix.py` or `sed -i`) never triggered brick hot-swap, leaving a **stale KV brick mounted above** (`pandas.test_list_accessor` T07–T30). |
| **4** | **Silent `64k`-Char File Truncation** | `sympy/polys/matrices/domainmatrix.py` exceeds `max_file_chars = 64,000`, silently chopping off lines `1900–2500` (`nullspace`). The model re-called `<read_file domainmatrix.py>` **6×** in confusion. | Whole-file truncation without an AST symbol map or line-range slice bricks. |
| **5** | **`0` `<unmount_file>` & `0` `<finish>` Calls** | `<unmount_file>` was called **`0 / 646` turns**; `<finish>` was called **`0 / 1,330` turns** across both arms — even after passing locally at T19 (`astropy.test_table`), the agent wandered T20–T30 until `max_turns = 30`. | LLMs do not reliably self-manage KV eviction or exit without explicit harness cues. |

---

## 2. KVDeck v2: Typed Pinned Planes + Autonomous Micro-Model Memory OS

Because KVDeck composes and hot-swaps independent bricks in `< 1 ms`, the right balance is neither Stock's `48k–181k` append-only bloat nor v1's blind `last_2_turns` FIFO. Instead, upgrade the harness to **Typed Pinned KV Planes** coordinated by **three tiny `< 50 KiB` pure-CPU/Rust micro-models** (`< 10 µs`, zero GPU FLOPs):

**December 12 · serving history and evidence dependencies.** [The latest research note](lab_notes/REVISION_RESEARCH_2026-12-12.md) connects three independent histories to source, computation and decision graphs. The [recall experiment](../experiments/relink/RECALL.md) separates the earlier calculation from the draw that selects the later marker.

**December 12 · revision memory.** [The lab synthesis](lab_notes/RELINKING_2026-12-12.md) separates a chronological writer, a clean source view for the next reader and an evidence record for prior conclusions. [H9](../experiments/relink/CONTINUITY.md) isolated a first-choice sampling effect. The [direct-edit track](../experiments/memory_research/direct_edits/PLAN.md) now prioritizes canonical reconstruction, then evaluating the cost of compiling accepted edits in the background.

**December 12 research extension.** [Studio feedback and specialist model comparisons](STUDIO_FEEDBACK_RESEARCH.md) defines how to test the CPU budget and learned policies below against deterministic rules, tuned 1–4B alternatives and a cascade. Start in shadow mode. Treat proposed size, latency and savings targets as hypotheses until verified on held-out work. Feedback stays local. Any collective contribution requires a separate plugin in another Git repository.

### 2.1 Six Concrete Context-Plane Upgrades
1. **Typed Pinned Evidence Bricks (Replace Single `[-2:]` FIFO):**
   - **`B_env` (`~300` tok, compiled once at Turn 0):** Harness auto-probes Python executable path, key package versions (`torch`, `pandas`, `pytest`, etc.), repo layout, and test command once before Turn 1 — eliminating all `7–8×` environment rediscovery loops.
   - **`B_last_test` (pinned verbatim slot):** Holds the full latest `pytest` / verifier failure output and is replaced **only** when a newer test command runs — `<read_file>` and `<edit_file>` calls can never evict an active traceback.
   - **`recent_turns[-4:]` (substantive turns only):** Excludes trivial `"Mounted ..."` acks and keeps `4` real tool turns.
2. **Mutable `500`-Token Working Scratchpad Brick (`B_notes`):**
   - Optional structured `<notes>` block (`Verified Facts`, `Tried & Failed`, `Next Step`) compiled as a tiny `~0.4 ms` hot-swappable brick — preserving multi-turn planning continuity without carrying `40k` tokens of stale reasoning prose.
3. **Automatic Post-Bash Disk Sync + Salient Erratum Marker (`arXiv:2606.17107`):**
   - After every `<bash>` call, run a `~10 ms` `sha256` sweep over mounted `active_files` paths. Any file mutated on disk by bash is automatically hot-swapped in VRAM with an explicit 1-line salient `[ERRATUM: ...]` marker appended to the active turn so downstream CoT reconciles cleanly (per *Models Take Notes at Prefill*, `arXiv:2606.17107`).
4. **AST Symbol Index Brick + Line-Range Slice Bricks for `> 64k` Files:**
   - Never silently truncate large files. Emit a compact AST Symbol Index brick (`def nullspace @ L2115`, `def rref @ L1840`) and support `<read_file path="..." lines="2050-2350" />` mounted as named slice bricks (`domainmatrix.py:2050-2350`).
5. **Harness-Assisted `<finish>` Cue:**
   - Whenever `git diff` is non-empty and a local `pytest` call exits `0` (`>= 1 passed, 0 failed`), inject `[LOCAL TESTS PASSED — verify git diff once and emit <finish> if complete]`, reclaiming `~30–40%` post-solve wasted wall time.
6. **Three-Micro-Model Autonomous Memory OS (`< 50 KiB` Total, Zero GPU FLOPs):**
   - **`5.25 KiB` Intra-Turn Loop Sensor** *(shipped at [`MATLOWAI/kvlink-think-loop-detector-v1`](https://huggingface.co/MATLOWAI/kvlink-think-loop-detector-v1))*: Watches rolling lexical diversity + `H_top20` inside `<think>` to stop runaway `64k` spirals (`0` false alarms across `145` passing traces; per-language `Python`/`JS`/`Rust` specialist pack under evaluation).
   - **`~10 KiB` Inter-Turn Amnesia / Orbit Detector** *(planned)*: Watches `(command 3-gram Jaccard vs. prior turns, duplicate read count, zero-diff turn streak, repeated test-error hash)` across turns — catches Turn 4–30 exploration ruts by Turn 3 and triggers either a concise redirect or a `< 1 ms` **Phase A view-trim perturbation** to break the rut.
   - **`~30 KiB` Learned Brick Relevance & Eviction Router** *(planned)*: Replaces manual `<unmount_file>` (`0 / 646` used) by scoring every mounted/candidate file brick against AST call-graph distance from `B_last_test` tracebacks, symbol overlap with live `<think>`, edit-dirty status, and recency — auto-selecting the `6–8` brick working set, placing the hottest file in **Law #8 Open-Tab Last**, and evicting cold bricks to 1-line tombstones in `< 1 ms`.

---

## 3. 2026 arXiv Synergies & `Qwen4-35B-A3B` Hybrid GDN + MoE Blueprint

Targeted literature synthesis (`late 2025 – Dec 2026`) mapping what **zero-recompute composable KV** uniquely unlocks on **`Qwen4-35B-A3B`** (`30` GDN layers + `10` full-attention layers, `256` routed experts + `1` shared expert).

### 3.1 Foundational Engine Primitive: `ReplaySSM` / `DeltaLog` Input-Buffered GDN Branching
- **Hard Architectural Wall:** Unlike softmax KV rollback (a pointer move), Gated DeltaNet overwrites its recurrent matrix $S_t = (I - \beta_t k_t k_t^\top) D_t S_{t-1} + \beta_t k_t v_t^\top$ in place. Naive branch snapshotting costs `~120 MiB/seq` at `k = 3`, and because Householder erasure $(I - \beta_t k_t k_t^\top)$ is **non-commutative**, two diverged branch states $S_t^{(1)}, S_t^{(2)}$ **cannot be linearly averaged**.
- **2026 Solution (`ReplaySSM` `arXiv:2610.13778`, `TreeWY` `arXiv:2608.20961`, `DeltaLog` `arXiv:2608.15533`, `LumoTree` `arXiv:2609.23900`):** Stop materializing full $S_t$ snapshots per branch; maintain periodic base checkpoints $S_{\text{ckpt}}$ plus compact per-branch SSM input logs / rank-1 update factors. Branch rollback becomes a buffer-pointer decrement (`2–3×` lower peak state memory, up to `7.83×` less state write traffic), committing only the single winning path in one GPU graph.
- **What `ReplaySSM` Simultaneously Unlocks on Helios + KVDeck:**
  1. **Idle-Window *Second Thought* Over Diverse `< 1 ms` Brick Views (`arXiv:2608.13667`):** During Docker `pytest` / bash wait windows (when GPU 0 currently sits at `0%`), fork `2–4` branches (`Check`, `Recall`, `Alternative`) mounting *different* `< 1 ms` brick views (e.g., `Alternative` mounts a 44%-trimmed `v3_trim_top4` view while `Recall` keeps full files) for `+10–12` Pass@1 with **~0 added wall-clock latency**.
  2. **Batch-Parallel *Power-SMC* Over Shared KVDeck Arena (`arXiv:2602.10273v3`, `arXiv:2610.08563`):** Training-free sequence-level sharpening $\pi_\alpha(y \mid x) \propto p_\theta(y \mid x)^\alpha$ via Sequential Monte Carlo particle resampling (`+10.3` to `+22.0` pts over GRPO on HumanEval at `0.8×–3.3×` latency). Cloning a winning particle becomes a zero-copy page-table ref bump + tiny GDN input-log clone.
  3. **Hybrid Direct Latent-Space Parallel Branch Synthesis (`arXiv:2606.14672` + Glue LoRA `v5`):** Anchor `2–4` parallel worker KV tails at position $n$ across the **10 full-attention layers** while holding the **30 GDN layers** on the shared prefix checkpoint (replaying only the compact accepted/synthesized summary through GDN) — cutting multi-branch synthesis TTFT `2.5×–11×` for native "Local Pro Mode" inside KVDeck Studio's Split Swarm.

### 3.2 High-Novelty Open Research Gap: Shared-Expert `W_down` Fast-Weights (Two-Tier Repo Memory)
- **Open Territory in 2026 Literature:** Neither **In-Place TTT** (`arXiv:2604.06169`, ICLR 2026 Oral, dense `Qwen3-4B`) nor **`RW-TTT`** (`arXiv:2605.28053`, 8-stream fast-weight serving at `274.6 tok/s`) has published a sparse-MoE **shared-expert-only** study.
- **Exact Structural Fit With `TTT-E2E` (`arXiv:2512.23675`) & `Doc-to-LoRA` (`arXiv:2602.15902`):**
  - `TTT-E2E` established two empirical rules: (a) updating only the **last 1/4 of blocks** captures long-context compression at half prefill latency, and (b) keeping a **static second MLP path** prevents catastrophic forgetting.
  - On `Qwen4-35B-A3B`, the **256 frozen routed experts** naturally act as that static knowledge store while the **single always-active shared expert `W_down` (last 10–20 layers)** forms a tiny, router-invariant fast-weight slot (`Doc-to-LoRA`-style query-independent rank-8 `W_down` updates for multi-query persistence!).
- **Two-Tier Repo Memory Architecture:**
  1. **Cold Background Repo Gist (Parametric):** Cached reusable shared-expert `ΔW_down` fast-weight artifact encoding 500+ background repository files.
  2. **Hot Active Working Set (Episodic Verbatim KVDeck Bricks):** Exact verbatim `KVB2-FP8` / `.kvb` bricks for the `4–8` files actively being edited, swapped in `< 1 ms`.

### 3.3 Coding Pruning & Self-Speculative Reality Checks (Avoided Dead Ends)
- **Do NOT Use Raw Early Entropy to Kill Coding Branches (`FailFast-RestartSmart` `arXiv:2608.03222`, `Taste-Bench` `arXiv:2609.25804`, `STOP` `arXiv:2604.16029`):** Unlike math (`PreG` / `DeepConf`), **`54.9%` of failing SWE trajectories look structurally healthy early**, and naive mid-trajectory interventions degrade strong models. Use **Two-Stage Coding Pruning**:
  1. *Token-level (`5.25 KiB` sensor):* Strictly kill confirmed loops/oscillations (`0%` false alarms on healthy exploration).
  2. *Execution/structural level:* Fork `2–4` `< 1 ms` KVDeck views through localization/first-diff and prune on lint/test/diff-overlap or Swiss-system pairwise comparison (`V1-Infer` `arXiv:2603.04304`, preventing RSA diversity collapse).
- **Defer Standalone Trimmed-KV Self-Speculative Decoding on `Qwen4-35B-A3B` (`Vegas/SpecAttn` `arXiv:2602.07223`, `Component-Aware` `arXiv:2605.01106`, `DeltaS` `arXiv:2609.27470`):** Because only `25%` (`10 / 40`) of Qwen4 layers are full attention, drafting on trimmed KV alone hits an Amdahl's Law wall while paying `100%` of MoE + `30`-layer GDN state costs. Only pursue it on pure-attention architectures (`Qwen3.8-27B`) or paired with `Component-Aware` dynamic attention-block skipping (`2605.01106`) + `ReplaySSM` rollback.

---

## 4. Next-Wave Execution Priority Matrix

| Priority | Track | Owner / Backend | Why Now |
| :-: | :--- | :--- | :--- |
| **P0** | **Clean `.git`-Scrubbed FeatureBench v2 (`stock` vs. `text_3plane` vs. `kvlink_v2` Typed Planes)** | GPU 0 (`Helios`) + Harness | Fixes `.git HEAD` leak, isolates 3-plane hygiene vs. KVDeck systems unlock, and kills Goldfish Turn-3 Amnesia (`B_env` + `B_last_test` + `B_notes` + post-bash sync). |
| **P1** | **`ReplaySSM` / `DeltaLog` Input-Buffered GDN Checkpoints** | GPU 0 (`Helios`) | Single highest-leverage engine primitive — simultaneously unlocks `Second Thought` idle-window views, `Power-SMC`, and hybrid parallel KV synthesis without `120 MiB/seq` blowup. |
| **P2** | **Two-Stage Coding Pruning + Inter-Turn `10 KiB` Amnesia Sensor + `30 KiB` Brick Router** | GPU 0 + GPU 1 | Completes the `< 50 KiB` 3-micro-model autonomous memory OS around frozen Qwen4 weights. |
| **P3** | **Shared-Expert `W_down` Fast-Weights (Last 10 Layers) × Verbatim KVDeck Bricks** | GPU 1 (`Unsloth` / PyTorch) | Highest-novelty publishable research gap in the 2026 MoE + TTT literature. |
| **P4** | **Direct Attention-Layer KV Branch Synthesizer (Glue LoRA `v5`)** | GPU 1 + KVDeck Studio | Native `2.5×–11×` faster "Local Pro Mode" over Split Swarm parallel views once `ReplaySSM` lands. |

---

## 5. 2025–2026 Position-Independent Caching (PIC) Citation Wave & Unclaimed Hybrid GDN Moat

Added `2026-12-11` following our comprehensive audit of the 2025–2026 PIC literature and naming disambiguation (`KVLink` → `KVDeck`):

| Paper | arXiv / Date | Core Mechanism | Direct Integration Into `KVDeck` |
| :--- | :--- | :--- | :--- |
| **KVLink (UCSB)** | `arXiv:2502.16002` (NeurIPS 2025) | Pre-RoPE isolated encoding + slot-indexed `<link>` tokens + full-backbone SFT (1B–8B Llama, 4k max). | Naming disambiguation (why we renamed in place to `KVDeck`); steal physical tail append + logical interleaved RoPE and **uniform document-position shuffling** (Appendix A.5) for Glue DPO v5. |
| **SemPIC** | `arXiv:2607.28069v2` (Jul/Aug 2026) | Rank-8 Writer-only LoRA via behavioral KL distillation + KV Gradient Checkpointing; frozen stock Reader. | Offline `.kvb3` compilation (`watcher.py` / `ast_mount.py`) fixing interior attention error; pairs cleanly with our Reader Glue DPO LoRA. |
| **ATTUNER** | `arXiv:2609.36722` (Sep/Oct 2026) | Recomputation-free Reader/query-side adaptation on fixed caches for agentic workflows. | Academic sibling to our `36.91 MiB` Query-Side Glue DPO LoRA (`s=0.22–0.35`). |
| **CacheWeave** | `arXiv:2611.01735v1` (Nov 2026) | Gradient × KV-deviation oracle + compact 32-token writer keys per content-hashed chunk for CoW-safe contiguous block faulting (`B=64`). | Store 32-token writer-key headers inside `.kvb3` for learned, GPU-resident, CoW-safe Page-Fault Notches. |
| **KVEraser** | `arXiv:2606.17034v3` (Jun/Sep 2026) | Rank-16 LoRA applied strictly over erased span $e = x_{m:n}$ to overwrite in-place in $O(|e|)$ without shifting suffix positions. | Layer-split hybrid moat: `Attention-KVEraser` (25% QSA layers) + `GDN-Monoid-Skip` (75% GDN layers) = $O(|e| + \log N)$ mid-bus surgery + W0 Scar Counterfactual Steering Blocks. |
| **Tachibana et al.** | `arXiv:2609.09768` (Sep 2026) | Concatenation-aware tuning + light selective recompute at `124k` SSD-loaded context (`80%` TTFT cut). | Validates our `124k` SSD-loaded `KVB3` (`22.75 GB/s` `O_DIRECT`) regime. |
| **ReCache** | `arXiv:2608.19662` (Aug 2026) | Resource-wise KV caching and head/layer pruning for reusable agent tool & skill schemas. | Directly informs `kvlink/studio/tool_registry.py` progressive discovery & `mcp_bridge.py`. |
| **Request Order Matters** | `arXiv:2610.05833` (Oct 2026) | Scattered top-$k$ token recomputation causes `69.0%` answer divergence under shuffled order; contiguous block recompute holds `89.4–92.8%` fidelity. | Hard Fleet invariant: immutable page-aligned `SharedPool` bricks + private `PerAgentView` overlays. |
| **Fast to Start, Slow to Finish** | `arXiv:2611.41720` (Nov 2026) | Naive PIC cuts TTFT on reasoning models but inflates `<think>` tokens, slowing end-to-end completion. | Academic validation of our `5.25 KiB` `kvlink-think-loop-detector-v1`, Stale-Think Shading, and Glue DPO v5 conciseness pairs. |
