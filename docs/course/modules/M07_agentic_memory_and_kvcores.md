# Module 07 — Long-Horizon Agentic Memory & Composable Memory Cores (`.kvcore`)

> **Prerequisites:** [Module 04 (`M04`)](M04_two_tier_swr_memory.md), [Module 05 (`M05`)](M05_jepa_sigreg_and_cow.md), [Module 06 (`M06`)](M06_cross_scale_kv_transport.md).  
> **Unifying Laws in Action:** **L4 · Declarative vs. Non-Parametric Duality** (Mutable `.kvb` World State vs. Append-Only `L3_events` Causal History) · **L5 · Behavioral Target > Surface Norm** (live AST-CoW `48/48` cosmetic skip) · **L1 · Honest Measurement** (`CSI` & `2×2` Soul-vs-Memory cross-swaps).  
> **Code Anchors:** [`kvlink/studio/memory_core.py`](../../../kvlink/studio/memory_core.py), [`kvlink/studio/agent_gateway.py`](../../../kvlink/studio/agent_gateway.py), [`kvlink/studio/mcp_server.py`](../../../kvlink/studio/mcp_server.py), [`kvlink/studio/reflection_engine.py`](../../../kvlink/studio/reflection_engine.py), [`tests/test_memory_core.py`](../../../tests/test_memory_core.py).  
> **Starter Demo Cores:** [`docs/course/cores/strict_systems_engineer_starter.kvcore/`](../cores/strict_systems_engineer_starter.kvcore/manifest.json) · [`docs/course/cores/exploratory_architect_starter.kvcore/`](../cores/exploratory_architect_starter.kvcore/manifest.json).  
> **Hands-On Lab:** [`notebooks/M07_agentic_memory_and_kvcores.ipynb`](../notebooks/M07_agentic_memory_and_kvcores.ipynb) (runs real `kvlink.studio` modules in `<5s` on CPU, zero `torch`!).

---

## Learning Objectives

By the end of this module you will be able to:
1. Architect a **Two-Plane Software-Engineering Agent** separating **Mutable World State** (`.kvb` CoW + AST-CoW) from **Append-Only Causal History** (`L3_events` + `75%` Wrap & Residual `Δ_goodies` + Subagent-Close Harvesting).
2. Explain the **`2 → 5 → 10` Context-Reset Scaling Curve** — why `92%` auto-compact decays (`85.9% → 77.7%`), why pure text reflection loses whole-repo synthesis at `3.33×` tokens, and why **KVDeck + AST-CoW holds `89.8%` (`+12.1pp`, `p = 0.0234`) with `0/48` stale assumptions**.
3. Create, checkpoint, tamper-verify, fork, diff, and `2×2` cross-compose 4-layer SHA-256 **`.kvcore/`** Memory Cores with explicit `SoulBasis + GrowthPolicy`.
4. Wire all **9 live MCP tools** (`kvlink.studio.mcp_server`) into Antigravity or Claude Code, audit zero-trace operational metrics via `AgentTelemetryLog`, and benchmark non-deterministic adapting minds via **`DualCoreSessionRunner`**, **Within-Soul Convergence (`CSI`)**, and **`2×2` Soul-vs-Memory Swaps** (Protocol A).

---

## Beat 1 · Core Text: Two-Plane Agent Architecture & Composable `.kvcore` Minds

### 1. Why Long-Horizon Coding Agents Break

Run any frontier coding agent over a multi-hour refactor with 10+ context resets and you watch two failure modes collide:
1. **Append-Only Context Rot (`R1`, `92%` Auto-Compact):** Every file read, edit diff, and test trace piles up in one monolithic prompt until emergency compaction fires at `92%` fill. Compaction flattens exact variable names, thresholds, and earlier file mutations into vague prose — and once a file is edited later, older copies still linger in summary memory, triggering **stale-file hallucinations**.
2. **Pure Text-Reflection Bloat (`R2`, `75%` Text Reset):** Resetting earlier at `75%` and re-summarizing everything in prose protects recent details slightly better, **but loses whole-repo structural synthesis** (`62.5% → 37.5%`) while burning **`3.33×`** more tokens repeatedly re-reading and re-summarizing unchanged files!

**Law L4 (Declarative vs. Non-Parametric Duality)** tells us *why* both fail: they force **two physically opposite kinds of state** — *mutable codebase reality* and *immutable causal history* — into the same lossy text buffer.

---

### 2. The Two-Plane Software-Engineering Architecture

KVDeck splits long-horizon agent memory cleanly into **two orthogonal planes**:

```mermaid
flowchart TD
    EDIT["Agent / User File Edit"] --> AST{"Plane A: canonical_ast_hash\n(<0.8 ms isolated)"}
    AST -->|"Cosmetic (comments, whitespace,\ndocstrings, alpha-renamed locals)"| SKIP["action='skip_cosmetic'\n100% .kvb Bricks Preserved (48/48)"]
    AST -->|"Semantic AST Change"| COW["action='refresh_single_brick'\nSingle-Brick CoW Refresh (~760 ms)"]
    COW --> WORLD["Mutable World State\n(Module-Aligned .kvb Arena + HippocampalIndex)"]
    SKIP --> WORLD

    TURN["Turn Actions / Overrides / Dead-Ends"] --> LEDGER["Plane B: Append-Only Causal History\n(2-line L3_events deltas, never silently truncated)"]
    SUB["Closing Subagent Trace"] -->|"build_subagent_harvest_prompt()"| LEDGER
    FILL{"Context Fill >= 75%?\n(ContextLifecycleManager)"} -->|"Yes (max_tokens=262,144)"| WRAP["L3_chrono_ledger Wrap +\nContrastive Residual Delta (Δ_goodies)"]
    WRAP --> LEDGER

    WORLD --> MODEL["Fresh Clean-KV Agent Turn\n(Mounted Exact .kvb + Compact L3_events)"]
    LEDGER --> MODEL
```

#### Plane A · Mutable World State (`.kvb` CoW + AST-CoW)
Implemented in [`WorkspaceCoWTracker`](../../../kvlink/studio/agent_gateway.py#L186-L400) backed by `HippocampalIndex`:
- Source modules live as **verbatim, page-aligned `.kvb` bricks** (zero prose compression of active code!).
- On every file edit, `WorkspaceCoWTracker.process_file_edit()` computes deterministic `canonical_ast_hash(source, strip_docstrings=True, alpha_rename_locals=True)` (established in [Module 05](M05_jepa_sigreg_and_cow.md) after killing unsupervised `VoE-CoW` neural norms at `0.22–0.58` AUROC!):
  - **Cosmetic edit** (comments, formatting, docstrings, local variable renames): returns `action="skip_cosmetic"`, preserving **`100%`** of mounted `.kvb` bricks with zero GPU prefill! In live testing across 48 cosmetic edits, AST-CoW achieved **`48 / 48` (`100%`) cosmetic skips** (skipping `50%` of total refreshes on a balanced edit stream!).
  * **Semantic edit** (operator change, threshold tweak, altered control flow): returns `action="refresh_single_brick"`, methylating **strictly the affected brick + linked L3 claims** while preserving `(K-1)/K` of the repository hot in VRAM, refreshing just that single brick in **`~760 ms`**. Paired with **Phase 5.5a incremental 1-brick `Δ_goodies` `L3` splicing** (`incremental_patch_l3_section`, `PASS` on `16` Code repos), semantic edits beat full 4-brick re-distillation by **`+20.05pp`** (`76.56%` vs `56.51%`, `p = 0.0209`) with **`48/48` (`100%`) post-edit exact**, `0/48` stale, **`11.85×` faster refresh (`1.72s`/repo)**, and **`16.89×` fewer refresh tokens** (`19,804` vs `334,538`; honest boundary: cross-module `synthesis_mc` stayed at `56.2%` vs Full `81.2%`, `p = 0.22`).

#### Plane B · Append-Only Causal History (`L3_events` + `75%` Wrap & `Δ_goodies` + Subagent-Close Harvesting)
Implemented in [`ContextLifecycleManager`](../../../kvlink/studio/agent_gateway.py#L544-L710) and [`EpisodicHistory`](../../../kvlink/studio/memory_core.py#L515-L692):
- **2-Line `L3_events` Deltas:** Instead of re-dumping whole files into chat history, every mutation appends a crisp structured `CausalEvent` (`turn_id`, `brick_id`, `rev`, `target`, `change_summary`, `why`, `do_not_revert`, `dead_ends_rejected`, `source_tag ∈ {"file_edit", "wrap_75", "subagent_harvest", "reflection"}`). `render_ledger(max_events=None)` **never silently truncates**!
- **`75%`-Fill Deliberate Wrap & Contrastive Residual `Δ_goodies`:** Before attention degrades at `92%`, `check_context_fill(current_tokens, window_tokens)` triggers at `>= 75%` (`recommend_reset`; `>= 88%` `urgent_reset`), generating both:
  1. `L3_chrono_ledger` Wrap prompt (append-only chronological state-transition ledger preserving `[Turn t] X changed A -> B, superseding [Turn t0]`).
  2. Contrastive Residual Delta-Harvesting prompt: $\Delta_{\text{goodies}} = \text{Scout}(\text{raw\_episode} \mid \text{already\_captured} = L3_{\text{base}})$, recovering any dropped paths, numbers, overrides, or dead-ends.
- **Subagent-Close Harvesting (`build_subagent_harvest_prompt`):** Whenever a delegated subagent finishes, its closing findings are harvested strictly as a contrastive delta against `parent_l3_state` (`Δ_subagent`) — merging net-new verified paths, line ranges, overrides, and ruled-out dead-ends without re-bloating the parent!
- **Standing Ceiling Contract (Law L1):** Every generated inference payload enforces Dylan's **`max_tokens = 262,144`** (`256k`) standing default and raises `ValueError` below the **`65,536`** (`64k`) hard floor.

---

### 3. Empirical Proof: The `2 → 5 → 10` Context-Reset Scaling Curve

We benchmarked all three regimes head-to-head across **`2`, `5`, and `10` sequential context resets** over an evolving multi-module repository with mixed cosmetic and semantic file mutations:

| Regime | Architecture | `2` Resets | `5` Resets | `10` Resets | Exact-Detail (`10R`) | Whole-Repo Synthesis | Stale Assumptions | Live AST Cosmetic Skips | Token Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R1` · 92% Auto-Compact** | Standard monolithic prompt + emergency 92% compaction | `85.9%` | `80.7%` | `77.7%` | `60.9%` | Degrades (`56.2%`) | `6.2%` | `0 / 48` | `1.00×` |
| **`R2` · 75% Text Reflection** | Deliberate 75% text-only wrap + 4-core reflection | `85.9%` | `85.4%` | `84.0%` | `98.4%` | **Drops `62.5% → 37.5%`!** | `0.0%` | `0 / 48` | **`3.33×`** |
| **`R3` · KVDeck + AST-CoW** | Two-Plane: `.kvb` CoW + AST-CoW + `L3_events` + `Δ_goodies` | `85.9%` | **`90.1%`** | **`89.8%`** | **`96.9%`** (`+35.9pp`!) | **Preserved (`62.5%`, `+25pp` vs R2)** | **`0 / 48`** | **`48 / 48` (`100%`)** | Low (hot `.kvb`) |

Key statistical receipts:
- **Overall `10`-Reset Accuracy:** `R3` (`89.8%`) beats `R1` (`77.7%`) by **`+12.1pp`** (`p = 0.0234`) and beats `R2` (`84.0%`) by `+5.8pp` without paying `R2`'s `3.33×` token tax or losing whole-repo synthesis!
- **Exact-Detail Preservation:** **`96.9%`** vs. `R1` (**`+35.9pp`**, **`p = 0.00147`**) — because exact source code never gets compressed through prose!
- **Zero Stale Code Hallucinations:** **`0 / 48`** stale assumptions while skipping **`48 / 48`** cosmetic refreshes!

> [!WARNING]
> **Honest Boundary (Systems Latency Audit):** While isolated Python `canonical_ast_hash()` runs in **`< 0.8 ms`**, under loaded multi-file contention our live benchmark measured a loaded mean of **`1.304 ms`** against our strict `< 1.0 ms` target gate. This is a clean pure-CPU systems target (e.g., Rust `tree-sitter` / byte-hash fast-path pre-check before Python `ast.parse`) — recorded honestly rather than hidden!

---

### 4. Composable Memory Cores (`.kvcore/`): The 4-Layer Content-Addressed Brain Cartridge

Once an agent accumulates verified invariants, rejected dead-ends, Hebbian co-activation edges, and routing reflexes across 10 resets, **that learned state shouldn't evaporate when the session closes** — and it shouldn't be locked inside one opaque prompt file!

[`kvlink/studio/memory_core.py`](../../../kvlink/studio/memory_core.py) introduces **`.kvcore/`** as a first-class, **4-layer content-addressed, SHA-256 verified, Git-forkable OS primitive** (100% pure Python stdlib, zero `torch` at load time):

```text
<core_id>_<tag>.kvcore/
├── manifest.json       # SHA-256 per-file & per-layer hashes, core_sha256, parent_sha256, lineage, composition
├── basis.json          # Layer 1: SoulBasis (identity, principles, GrowthPolicy, router_overrides, lora_anchor)
├── l3_events.jsonl     # Layer 2a: Append-only chronological CausalEvent ledger
├── l3_lessons.md       # Layer 2b: Consolidated episodic lessons & invariants
├── world_mounts.json   # Layer 3: WorldMountState (decoupled, swappable workspace .kvb mounts + AST hashes)
└── reflexes.json       # Layer 4: ReflexState (Hebbian edges, CoW skip stats, routing counters, step_t)
```

#### Why Separate These Exact 4 Layers?
| Layer | File(s) | What Lives Here | Why It Is Decoupled |
|---|---|---|---|
| **Layer 1 · Soul / Basis** | `basis.json` *(+ optional `voice_pack.safetensors`)* | `SoulBasis` + `GrowthPolicy`: principles, `failure_reflection_modes`, `consolidation_reflection_modes` (validated against the 16 canonical modes), `delta_harvest_focus`, `router_overrides` (`sigreg_margin`, `fill_threshold`, `compose_mode_k_threshold`), `lora_anchor`, `default_max_tokens=262,144`, and optional **`4.7–7.95 KB`** (`10 s` Studio default / `25`-voice catalog / minted) / **`11.8–14.8 KB`** multi-style/persona / **`39.1–43.3 KB`** 18-slot WSOLA-v2 dial `16-RVQ` custom voice pack ([M06 §6.5–6.6](M06_cross_scale_kv_transport.md)). | Lets you define **explicit growth inclinations** (`strict_systems_engineer`, `exploratory_architect`, `minimal_control`) and swap Souls — plus `25`-voice casts (`118.45 KB` total) in `0.00007–0.16 ms` — cleanly across identical repos! |
| **Layer 2 · Episodic History** | `l3_events.jsonl`, `l3_lessons.md` | Append-only `CausalEvent` timeline + deduplicated invariants (`dnr:*`, `dead_end:*`). | Portable across workspaces, models, and tokenizers (`L4`), never silently truncated. |
| **Layer 3 · World Mounts** | `world_mounts.json` | `workspace_root`, `brick_ids`, `ast_hashes`, `sigreg_checkpoint_path`, `read_only_shared`. | Lets two adapting cores share the **exact same read-only `.kvb` repository world** without duplicating VRAM! |
| **Layer 4 · Reflex State** | `reflexes.json` | Learned `hebbian_edges` (`b_a<->b_b`), `cow_stats`, `routing_branch_counters`, `channel_counters`, `step_t`. | Fast-path non-verbal adaptation — tracks *how* the core routes and co-activates bricks over time. |

#### First-Class Git-Like Operations & Tamper Proofing
- **`save_checkpoint(core, root_dir, tag)`:** Writes all 5 files + `manifest.json` into a temporary sibling staging dir, calls `os.fsync()` on every file, re-reads and verifies every SHA-256 digest, and atomically swaps via `os.replace()`.
- **`load_checkpoint(bundle_dir)`:** Recomputes every file SHA-256, every layer SHA-256, and the overall `core_sha256` — raising **`CoreIntegrityError`** on even a single 1-byte mutation!
- **`fork_core(src, new_core_id, soul_override=...)`:** Deep-copies all mutable layers and appends `src.compute_core_sha256()` onto `parent_sha256` & `lineage`.
- **`compose_cores(soul_from, history_from, world_from, reflexes_from, new_core_id)`:** Mix-and-match any 4 layers with full cryptographic provenance recorded in `manifest["composition"]`!

Two ready-to-inspect starter `.kvcore/` bundles ship right inside this course under [`docs/course/cores/`](../cores/):
- **`strict_systems_engineer_starter.kvcore/`** (`failure_modes: deductive, adversarial, reductionist, systems_thinking`; `fill_threshold=0.72`; `sigreg_margin=0.055`; auto-locks AST hash invariants on semantic edits)
- **`exploratory_architect_starter.kvcore/`** (`failure_modes: analogical, inductive, first_principles, abductive`; `fill_threshold=0.78`; `sigreg_margin=0.038`; `compose_mode_k_threshold=6`)

---

### 5. Live Editor Dogfooding: All 9 MCP Tools & Seam 3 Zero-Trace Telemetry

You do not have to wait for a custom IDE to use KVDeck's two-plane memory and `.kvcore` checkpoints in your daily coding workflow. [`kvlink/studio/mcp_server.py`](../../../kvlink/studio/mcp_server.py) exposes **9 live JSON-RPC 2.0 MCP tools** over stdio, backed by a `StudioKernel` of their own:

| # | MCP Tool Name | Plane / Layer | What It Does |
|---:|---|---|---|
| 1 | `kvdeck_classify_and_route` | Plane A / Auto-Router v2 | 100% blind ingest routing (`K=8` Hive / `K=1` unsplit / `K=4` overlap / `L3 + Dual-Channel`) + query routing |
| 2 | `kvdeck_check_cow_edit` | Plane A / AST-CoW | Runs `canonical_ast_hash` gate (`skip_cosmetic` vs. `refresh_single_brick`) |
| 3 | `kvdeck_check_context_reset` | Plane B / Watchdog | Checks fill ratio vs. `75%` threshold; emits 256k-enforced `L3_chrono_ledger` + `Δ_goodies` prompts |
| 4 | `kvdeck_harvest_subagent_delta` | Plane B / Subagent | Emits contrastive `Δ_subagent` harvest prompt against `parent_l3` |
| 5 | `kvdeck_telemetry_summary` | Seam 3 / Telemetry | Returns zero-trace operational metrics (`branch_chosen`, `channel_used`, `ast_cow_skipped`, `prefill_saved_pct`) |
| 6 | `kvdeck_core_save` | `.kvcore` Lifecycle | Syncs active `StudioKernel` into its 4-layer `.kvcore/` and atomically checkpoints with SHA-256 |
| 7 | `kvdeck_core_load` | `.kvcore` Lifecycle | Verifies SHA-256 and attaches a `.kvcore/` bundle + Soul overrides onto the active kernel |
| 8 | `kvdeck_core_fork` | `.kvcore` Lifecycle | Forks a `.kvcore/` checkpoint with `parent_sha256` lineage and optional `soul_preset_override` |
| 9 | `kvdeck_core_diff` | `.kvcore` Benchmarking | Computes 4-layer SHA diff, invariant Jaccard, routing/Hebbian divergence, and `convergence_score` |

#### Connect your own agent to the KVDeck that is open
`kvdeck mcp` is a small connector without a kernel of its own. It finds the Studio that runs on this computer, so your agent asks the same local model and sees the same loaded files as you do. Add it once, in a terminal:

| Agent | Line |
|---|---|
| Claude Code | `claude mcp add --scope user kvdeck -- kvdeck mcp` |
| Codex | `codex mcp add kvdeck -- kvdeck mcp` |
| agy | `agy mcp add kvdeck kvdeck mcp` |
| Pi | `pi mcp add kvdeck -- kvdeck mcp` |

If you installed KVDeck in an environment of its own, as the README does, your agent does not find the short name. Write the whole path in place of the first word of the command `kvdeck mcp`: `~/kvdeck/bin/kvdeck mcp`.

Then start Studio (`kvlink-studio --workspace .`) and tell your agent, for example: "Load docs/plan.md in KVDeck and ask the local model what is missing." Its questions stand in a conversation with its name. Before it writes a file, runs a command or uses one of your accounts, it asks you on the page. Beside its name you choose what it may do: "Asks me", "Yes for this session", or "Acts as me", for this session or also for its new ones; Take back ends that at once. What it gets from KVDeck goes to the company behind its model, as everything it reads does. If several Studios run, start the agent in the folder of the project, or add `--port NUMBER` after `kvdeck mcp`.

The nine tools in the table above belong to `kvlink.studio.mcp_server`. It opens a **second kernel** on a folder and does not see what is open in Studio. Use it for `.kvcore` experiments in this lesson, not to connect your daily agent.

#### Reading Seam 3 Telemetry (`AgentTelemetryLog`) Without Leaking Traces
[`AgentTelemetryLog`](../../../kvlink/studio/agent_gateway.py#L716-L865) enforces a strict **zero-trace-leak allowlist** (`TELEMETRY_ALLOWED_FIELDS`): only scalar operational telemetry (`ts`, `event_type`, `branch_chosen`, `channel_used`, `idf_margin`, `sigreg_margin`, `ast_cow_skipped`, `compose_mode`, `prefill_saved_pct`, `reset_triggered`, `outcome_ok`, `latency_ms`) is ever persisted to JSONL. Raw prompts, source code, and model `<think>` traces are stripped on ingress — so you can safely inspect `kvdeck_telemetry_summary(include_recent=true)` to monitor routing health and AST-CoW skip rates without risking trace leakage!

---

### 6. Rigorous Non-Deterministic Core Benchmarking (Protocol A & `DualCoreSessionRunner`)

How do you scientifically evaluate **adapting, stochastic minds**? Two independent runs of the *same* Soul (`strict_s1`, `strict_s2`) will phrase their lessons slightly differently — so exact string equality is useless. Conversely, comparing two runs on *different* edits or *different* repos confounds adaptation with workload luck.

[`DualCoreSessionRunner`](../../../kvlink/studio/memory_core.py#L1543-L1895) solves this via **matched side-by-side execution** over an identical `read_only_shared=True` `WorldMountState`, broadcasting every file edit (`broadcast_file_edit`) and query (`broadcast_route_query`) to two completely isolated `StudioKernel` instances simultaneously.

#### Protocol A: Three Quantitative Laws for Adapting Memory Cores

1. **Within-Soul Convergence vs. Cross-Soul Divergence (`CSI`):**
   `diff_cores(core_a, core_b)` computes a composite **`convergence_score ∈ [0, 1]`**:
   $$\text{conv}(A, B) = 0.40 \cdot J_{\text{inv}}(A, B) + 0.25 \cdot \big(1 - d_{\text{TV}}(\text{route}_A, \text{route}_B)\big) + 0.20 \cdot \big(1 - d_{L1}(\text{Hebb}_A, \text{Hebb}_B)\big) + 0.15 \cdot J_{\text{policy}}(A, B)$$
   Running 2+ stochastic seeds per Soul (`strict_s1, strict_s2` vs. `arch_s1, arch_s2`) yields the **Convergence Specificity Index (`CSI`)**:
   $$\text{CSI} = \overline{\text{conv}}_{\text{within-soul}} - \overline{\text{conv}}_{\text{cross-soul}} > 0$$
   A strictly positive `CSI` proves that a Soul's `GrowthPolicy` reliably steers independent stochastic runs into a **reproducible attractor** of invariants and reflexes rather than random drift!

2. **Adaptation Slope vs. Stateless `Core_v0`:**
   Hold out fresh unseen queries and compare `Core_t` (checkpointed at step `t = 10`) against its own frozen ancestor `Core_v0` (`t = 0`). Positive slope proves accumulated episodic + reflex state genuinely improves downstream accuracy/efficiency rather than adding dead-weight prompt tokens.

3. **The `2×2` Soul-vs-Memory Cross-Swap Causal Factorization (`compose_cores`):**
   Suppose `strict_systems_engineer` (`A`) outperforms `exploratory_architect` (`B`) on an audit task after 10 steps. **Why?** Is it because of *who it is* (`Soul_A`: stricter thresholds & deductive modes), or because of *what it lived through* (`Mem_A`: the invariants & Hebbian edges it harvested)?

   `compose_cores()` settles the question causally by assembling all 4 quadrants:

   | Quadrant | Layer 1 (`SoulBasis`) | Layers 2 & 4 (`History + Reflexes`) | What It Measures |
   |---|---|---|---|
   | **`(Soul_A, Mem_A)`** | Strict | Strict's lived history & reflexes | Pure Strict diagonal |
   | **`(Soul_B, Mem_B)`** | Architect | Architect's lived history & reflexes | Pure Architect diagonal |
   | **`(Soul_A, Mem_B)`** | **Strict** | **Architect's lived history & reflexes** | Pure Soul effect holding memory fixed! |
   | **`(Soul_B, Mem_A)`** | **Architect** | **Strict's lived history & reflexes** | Pure Memory effect holding Soul fixed! |

   This `2×2` factorization is impossible with monolithic text-prompt agents — it falls out *for free* because `.kvcore/` decouples Soul, History, World, and Reflexes into SHA-256-verifiable layers!

---

### 7. Live Empirical Receipts: Study Protocol A (`PASS`) & Study Protocol B (Strict §B.5 `KILL`)

Both pre-registered Phase-5 protocols have now run live on `blackforge` GPU 0 (`flare-h7-jepa-ortho-cuda`, `262,144` standing output allowance, `100%` local `.qwen-audit/` verification, `0` leaked KV pages).

#### 7.1 Study Protocol A (`.kvcore/` Growth, Convergence & `2×2` Swap) — **`PASS`** (`4/4` §A.5 Gates)
Across `8` balanced (`4H/4E`) LongBench v2 Code repositories (`520/520` audited calls, `MeanGen = 2,004.57`, `MaxGen = 10,410`, **`Cutoffs = 0`**, **`Holds = 0`**, **`0` duplicate VRAM pages** across `32` shared `.kvb` bricks, `16/16` cosmetic skip + `16/16` semantic catch, `112/112` SHA-256 checkpoints verified, `8/8` `DualCoreSessionRunner` zero cross-session bleed):

| Arm / `2×2` Cell (`N = 8` Repos; Pooled `2×2` `N = 16` Repo-Seed Obs) | Composite Acc | Exact Detail `4×` | Stale Rate | Posture `SEI` | Paired Δ / Causal Proof (`Exact Perm p`) |
|---|---:|---:|---:|---:|---|
| **`Stateless Core_v0` (s42)** | `73.44%` | `28.12%` | `0.00%` | `+0.887` | Baseline |
| **`Shuffled-Memory Placebo` (s42)** | `66.41%` | `9.38%` | `12.50%` | `+0.872` | Placebo (`12.5%` stale drift) |
| **`Strict × Strict` (s42 / s101 / Pooled)** | **`92.19%` / `98.44%` / `95.31%`** | `93.75%` | `0.00%` | **`+0.892`** | **`+18.75pp`** vs `Core_v0` (`p=0.03125`), **`+25.78pp`** vs Placebo (`p=0.015625`) |
| **`Arch × Arch` (s42 / s101 / Pooled)** | **`89.84%` / `96.88%` / `93.36%`** | `98.44%` | `0.00%` | **`+0.204`** | `+16.41pp` vs `Core_v0` (`p=0.03125`), `+23.44pp` vs Placebo (`p=0.007812`) |
| **`Strict Soul × Arch Mem` (Pooled `2×2`)** | **`96.09%`** | `96.88%` | `0.00%` | **`+0.861`** | **Soul Main Effect `Δ_soul(SEI) = +0.606` (`p = 0.0000`)** |
| **`Arch Soul × Strict Mem` (Pooled `2×2`)** | **`93.75%`** | `93.75%` | `0.00%` | **`+0.336`** | **Memory Main Effect `Δ_mem(SEI) = +0.082` (`p = 0.3069`)** |
| **Within-Soul Convergence `CSI` (`ckpt_t8`, `8/8` repos)** | Within `0.7176` vs Cross `0.3699` | — | — | — | **`CSI_empirical = +0.3477`** (`0` Soul prior) · **`CSI_official = +0.5244`** (`p=0.007812`) |

> [!NOTE]
> **Key Mechanistic Takeaway (`Protocol A`):** Swapping `01_soul/` cleanly steers behavioral rigor (`Δ_soul(SEI) = +0.606`, `p = 0.0000`) while `02_episodic/` preserves exact repo memory (`93.4%–96.1%` across all 4 quadrants) over one shared read-only `.kvb` mount (`0` duplicate VRAM pages). *(Honest detail: raw invariant string Jaccard is low at `0.0194` within-soul vs `0.0000` cross-soul because stochastic prose paraphrases across seeds, whereas composite behavioral + routing + Hebbian `CSI_empirical` clears `+0.3477` on `8/8` repos.)*

#### 7.2 Study Protocol B (Live Multi-File Coding-Agent `bwrap` `pytest` Loop) — **Strict §B.5 `KILL`**
To test KVDeck inside a real interactive coding-agent execution loop (`bwrap`-sandboxed `pytest`, `24` real tasks = `16` SWE-bench Verified + `8` `kvlink__*` snapshots with `12` mid-task file perturbations × `2` seeds = `48` episodes/arm, `3,721/3,721` `.qwen-audit/` verified, `0` leaked KV pages):

| Arm (`48` Episodes; `arm3b` `16`-Ep Ablation) | Pass@1 Overall | SWE-bench (`32`) / `kvlink` (`16`) | Matched `8`-Task Perturbed (`16`) | Solved / GPU-Hr | Charged Tok / Solved PR | AST Cosmetic Skip / CoW | `MeanGen / MaxGen / Cutoffs` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `arm1_flat_92` (Flat 92%) | `10.42%` (`5/48`) | `5/32` (`15.6%`) / `0/16` | `2/16` (`12.5%`) | `1.98` | `2,408,912` | `0.0%` | `1,544.1 / 17,511 / 2` | Baseline |
| `arm2_delib_75` (Delib 75%) | `10.42%` (`5/48`) | `5/32` (`15.6%`) / `0/16` | `3/16` (`18.8%`) | `1.79` | `2,525,790` | `0.0%` | `1,980.5 / 262,144 / 2` | Baseline |
| **`arm3_kvdeck_live` (KVDeck + AST-CoW)** | **`16.67%` (`8/48`)** | **`8/32` (`25.0%`, `+9.38pp`)** / `0/16` | **`4/16` (`25.0%`)** | **`2.66` (`1.35×`)** | **`1,734,394` (`1.46×`↓, `p=0.0457`)** | **`100.0%` (`24/24` skip, `24/24` catch, `187 ms`)** | `2,059.2 / 35,869 / 1` | **Strict §B.5 `KILL`*** |
| `arm3b_no_ast_cow` (Ablation, `8×2`) | `6.25%` (`1/16`) | `1/12` / `0/4` | `1/16` (`6.25%`) | `1.16` | `4,427,278` | `0.0%` (`16` FP, `238 ms`) | `1,740.5 / 15,324 / 0` | Ablation (`-18.8pp` vs `arm3`) |

> [!WARNING]
> **Law L1 Honest Forensics — Why `arm3_kvdeck_live` Led Every Operational Metric Yet Recorded Strict §B.5 `KILL`:**
> 1. **Compliance Gate (`Cutoffs = 5` across arms [`2/2/1`]):** Only `1/5` was a true `262,144` ceiling hit (`arm2` on `kvlink__6e98c94a`); `4/5` were `6k–36k`-token unclosed-`<think>` holds (including `arm3`'s single hold at `6,508` tokens on `django__django-16315`, which actually *passed* `pass_at_1 = True`!). Strict pre-registration keeps the `KILL` verdict verbatim instead of rationalizing it away.
> 2. **Dead-Floor Dilution (`0/16` on all `8` `kvlink__*` tasks across ALL 3 arms):** Zero patches applied on Arms 1–2 (`1/16` on Arm 3), diluting Arm 3's **`+9.38pp`** SWE-bench Verified lead (`8/32 = 25.0%` vs `5/32 = 15.6%`) down to `+6.25pp` (`< +8.3pp` gate) and `1.46×` tok/solved (`< 2.0×` gate).
> 3. **Zero Resets Exercised (`reset_count = 0` across all `160` episodes):** `24`-turn episodes stayed below the `64k` window, so Protocol B tested *live world-state mounting + AST-CoW* (where `arm3` beat `arm3b_no_ast_cow` `25.0%` vs `6.25%` and AST latency hit `p50=4.10 ms, p95=41.35 ms` under C8+`bwrap` load), NOT multi-reset compaction! Protocol B v2 fixes the `kvlink` harness, tightens the window to `W = 24k–32k` so real `75%` wraps fire, and runs over the live **`pi-kvdeck`** seam (`kvlink/os_core/kvdeckd.py` + `pi_extension/index.ts`, verified live in `pi 1.9.0`).

#### 7.3 `Protocol B v2` (`22.92%`), `Protocol B v3/v4/v5` (Honest `KILL`s) → `Protocol B v6` Full `N = 48` Double-Seed `KEEP`, `B5` `FastASTCoWGuard` & `B8` VoE Controller

Closing the gaps diagnosed in §7.2 produced a textbook Law L1 multi-seed verification loop — including honest pooled `KILL`s (`v3`, `v4`, and `v5`) that pinpointed exact wrap-trigger and parser laws:

1. **`Protocol B v2` (`22.92%` Overall Pass@1) & `B5` Sub-1 ms `FastASTCoWGuard`:** Running the repaired harness over the live `pi-kvdeck` seam lifted overall Pass@1 from `16.67% → 22.92%`, while **`FastASTCoWGuard`** (`kvlink/studio/agent_gateway.py` + `kvlink/os_core/behavioral_digest.py`) cut AST-CoW pre-filter latency **`10.9×`** (**`p50 = 0.157 ms / p95 = 3.797 ms`**, **`100%` cosmetic skip**, **`0` FN / `0` FP** exact parity with `canonical_ast_hash`) by stacking Tier-0 `sha256` byte-identity + Tier-1 diff-window lexical stripping ahead of `ast.parse`.
2. **`Protocol B v3` (`KILL`) → Pooled `Protocol B v4` (`N = 48` Honest G3 `KILL`) → Matched 3-Arm `Protocol B v5` (`N = 48` Honest `G2/G3` `KILL`):**
   - **v3 → v4 (`Table 80` → `Table 133b`):** Restricting `RetconShear` *(B10)* to edited/superseded artifacts cut tombstones `426.8×` (`39,269 → 92`, `-37.6%` charged tok `p = 0.0000`, `1.25×` Solved/GPU-Hr, `100%` AST skip @ `0.134 ms`), yet pooled `N = 48` `v4` scored `14.58% (7/48)` vs. `arm2_delib_75` `20.83% (10/48)` (`-6.25 pp`, `p = 0.5488`) due to over-eager 10-turn / 50%-fill wraps (`87` vs. `62`) and missing 4-core reflection.
   - **Matched 3-Arm `Protocol B v5` (`5,681/5,681` `.qwen-audit/` verified on compiled RAM-PLE `flare-h7-lightning-5m` C8, `max_tokens = 262,144`, `0` cutoffs, `0` leaks):** Matching `Wrap-75%` + 4-core reflection across `arm2` and `arm3` proved **two clean causal laws** while logging an honest `KILL`: (i) `arm3_kvdeck_live_v5` verified every systems invariant (`50.0%` patch apply `24/48`, `100.0%` AST skip `0` FN, `8,740×` tombstone drop `128` total / `0` un-edited excised, `-15.47%` query prefill, `2/5` `CrossCheck` `REVISE → PASS` flips) and tied `arm2_delib_75` (`14.58% == 14.58%`, `p = 1.0000`), **yet both trailed `arm1_flat_92` (`18.75% [9/48]`, `1.99` solved/GPU-hr, `MeanGen = 1,827.9`, `Δ = -4.17 pp`, `p = 0.6250`)** because wrapping at `75%` on tasks that fit cleanly inside flat `92%` burned `+6.01M` wrap-reflection prefill tokens (`MeanGen 1,828 → 2,520`); and (ii) `ThinkLoop` fired `0` checks because `extract_thinking_text` missed Qwen4's prompt-side `<think>\n` opening! **Production Law:** Never force premature `75%` wraps on tasks that fit natively inside `92%`, and always test thinking parsers against prompt-opened delimiters (see [M00](M00_measurement_hygiene.md) & [M04 §5](M04_two_tier_swr_memory.md)).
   - **Causal Cure — `Protocol B v6` Full `N = 48` Combined Paired Study (`Seeds [42, 101]`, `3,398/3,398` SHA-256 Verified, `Cutoffs = 0` — Double-Seed `KEEP`!):** Matching flat-`92%` (removing the `75%` wrap tax) + fixing the prompt-side `</think>` parser flipped `v5`'s honest `KILL` into a verified **double-seed `KEEP` on BOTH seeds**: **Patch Applied jumped `+22.92 pp` (`35/48 = 72.92%` vs. `24/48 = 50.00%`, McNemar `p = 0.00342`)**, wall time improved significantly (**Wilcoxon `p = 0.0237` cluster / `0.00975` episode**), prefill dropped `-7.22%`, resets fell `-26.1%` (`34` vs `46`), **`ThinkLoop` reached an `89.8%` save rate (`53/59` across `1,646` checks)**, `AST skip` held `100.0%` (`24/24`, `0` FN), tombstones dropped `218.5×` (`198` total, `0` un-edited), and Pass@1 held `16.67%` (`8/48`, `p = 1.0`) at `1.81` vs. `1.74` solved/GPU-hr (`MeanGen 1,856.9 / MaxGen 23,589 / Cutoffs 0`)!
3. **`Exp E1` (Honest `.kvb` Kill-Switch Win) & `B8` Unified `Reverse-REAP` VoE Dead-Zone Controller (`kvlink/voe_controller.py`):** `Exp E1` confirmed verified prefill/recall gains strictly when real `.kvb` bricks are mounted (collapsing cleanly when killed), and `B8` formalized the exact **`alpha == 0.0` (`CALM_ZERO`)** dead-zone invariant across text/KV, `80 ms` voice, video bursts, and 3DGS Spatial-CoW.
4. **Keystone-KVB Anchor Protection (`roycho87/geiru_context_suite` Lineage):** Back-transferring the pie-preserving `S = p_K + p_C` Keystone Attention split (`kvlink/keystone_kvb.py`) into `K >= 8` brick composition (`Protocol W3` `24/24` PASS, `Protocol W3b` `0% → 80% / 70%`) keeps `.kvcore/` soul & acceptance-spec slices anchored without stealing attention mass from the active query/rest slice `R`.

#### 7.4 4-Family Quadruple-Crown `.kvcore/` `RetconShear` *(B10)* at PI Depth-200 (`605` Events) & Live Sub-Millisecond Edits at `4.17M–5M` Tokens

> [!NOTE]
> **Alpha / Research Preview Caveat:** While 4-Family Quadruple-Crown `RetconShear` *(B10)* Depth-200 (`64/64`), `A12d-5M` (`0.867 ms` edit), `K-NANO` `4.17M` VRAM live `0.360 ms` edit (`Table 153`), `A12e-SWE-5M` (`5/12 = 125.0%` Oracle), `K-NANO-SWE5M` (`Table 149`), and **3-Seed `10M` SWE-Bench Verified (`A12f` `10/36 = 90.91%` → `A12g` `12/36 = 109.09%` Oracle, Tables 123 & 130)** are fully audited with paired controls, broader multi-repo `10M+` real-world SWE generalization remains **alpha research software** under active proofing.

How far does `.kvcore/` **`RetconShear`** *(B10)* cascading-tombstone excision scale before proactive interference (PI) breaks a model — and does it still work mid-session inside a **`4.17M–5.01M`-token** codebase without re-prefilling?

1. **4-Family Quadruple-Crown `.kvcore/` `RetconShear` *(B10)* PI Depth-200 (`605` Events, `601` Tombstoned — `64/64 = 100.0%` Strict EM, `0/64 = 0.0%` Bleed Across ALL 4 Model Families!):**
   Across **`192/192`** audited C8 calls spanning four distinct model families (`Qwen4-35B-A3B` on compiled RAM-PLE `flare-h7-lightning-5m`, Pure Apache-2.0 `Gemma-4-31B-QAT` and `Gemma-4-12B-QAT`, and 100% Pure-NoPE GDP **`NemoChonk-Nano-95B-A7B-Preview`** on `1× RTX PRO 6000 96 GiB`, all `max_tokens >= 214k`, `0` cutoffs on `.kvcore/` `RetconShear`, `0/16` causal shuffled placebos on all four):

   | Model Family (`PI Depth = 200`, `605` Events, `16` Repos × `3` Arms) | Append-Only Strict EM / Bleed | **`.kvcore/` `RetconShear` Strict EM / Bleed** | Prompt Shrink | Think Shrink | **Wave Speedup (Append → `RetconShear`)** | Exact Paired Stats |
   |---|---:|---:|---:|---:|---:|---|
   | **`Qwen4-35B-A3B`** *(Table 77, `1,588 tok/s`)* | `93.75%` (`15/16`) / `6.25%` | **`100.0%` (`16/16`) / `0.00%`** | **`56.85×↓`** (`41.6k → 732t`) | `2.66×↓` (`1,605 → 603t`) | **`7.05×`** (`42.85 s → 6.08 s`; `7.67×` item) | `16/16` Wilcoxon `p = 3.05e-5` |
   | **`Gemma-4-31B-QAT` TP=2** *(Table 85, Apache-2.0)* | `93.75%` (`15/16`) / `6.25%`* | **`100.0%` (`16/16`) / `0.00%`** | **`58.05×↓`** (`45.2k → 779t`) | `6.82×↓` (`4,658 → 683t`) | **`23.02×`** (`711.7 s → 30.9 s`; `21.26×` item) | `16/16` `p = 3.05e-5`; **`80/80` `D=10..200` `p = 1.65e-24`!** |
   | **`Gemma-4-12B-QAT`** *(Table 89, Apache-2.0)* | **`68.75%` (`11/16`) / `25.00%`**† | **`100.0%` (`16/16`) / `0.00%`** | **`58.05×↓`** (`45.2k → 779t`) | **`32.35×↓`** (`31,085 → 961t`) | **`120.54×`** (**`3,183.5 s → 26.4 s`!**) | McNemar `5/0` (`p_1s=0.031`), Wilcoxon `p = 3.05e-5` |
   | **`NemoChonk-Nano-95B` TP=1** *(Table 153, Pure-NoPE GDP)* | `100.0%` (`16/16`) / `0.00%` | **`100.0%` (`16/16`) / `0.00%`** | **`53.24×↓`** (`33.4k → 628t`) | **`11.05×↓`** (`2,474 → 224t`) | **`15.74×`** (`79.8 s → 5.07 s`, `707 t/s`) | `16/16` Wilcoxon `p = 3.05e-5`; `0.158 ms` excision |
   | **Quadruple-Crown Pooled (`64` Tasks)** | `89.06%` (`57/64`) / `9.38%` | **`100.0%` (`64/64`) / `0.00%`** | **`~56.5×↓`** | Flat `O(1)` (`224–961t`) | **`7.05× – 120.54×`** | **`0/64` Bleed · `0/64` Cutoffs · `0/64` Shuffled** |

   *\*First proactive-interference crack observed on flagship `Gemma-4-31B` (`ratelim` dep bleed at Depth 200). †On `Gemma-4-12B`, raw append-only suffered a `216,817`-token thinking spiral (`1` cutoff) and `25%` stale bleed, while `.kvcore/` `RetconShear` stayed completely flat `O(1)` (`961` tok mean, `26.41 s` total wave). In Table 153 Part B, `NemoChonk-Nano` also held **`4,167,424` tokens (`4.17M`, `66` bricks) 100% VRAM-resident on ONE GPU (`0 B` SSD writes, `17,117 tok/s` ingest)**, executing **`0.360 ms` live `RetconShear`** across `~512k` zero-copy mounts (`alloc = 0`) at **`8/8 (100%)` accuracy & `0%` bleed**!*

2. **`A12d-5M-DynamicEdit` Phase 2 — Live `0.867 ms` Mid-Session `.kvcore/` `RetconShear` Edit at `5,013,504` Tokens (Table 79):**
   Inside a live **`5,013,504`-token** (`4.78×` beyond `Qwen4-35B-A3B`'s `1M` native window, `153 × 32k` bricks) codebase session, mutating a live architectural contract (`v1 → v2`) via `.kvcore/` `RetconShear` tombstoning took **`0.867 ms`** with **ZERO `5M` re-prefill**:
   - **`arm_edit_b10_tombstoned` (`0.867 ms`, `0` re-prefill):** **`6/6` (`100.0%`) `v2` Pass** and **`0/6` (`0.0%`) stale `v1` bleed** (`MeanGen = 1,586.5`, `1.67×↓` vs. untombstoned, matching the clean `v2` Oracle `6/6` bit-for-bit, `0` cutoffs).
   - **`arm_edit_stale_no_tombstone` (append-only `v2` without tombstoning `v1`):** **`0/6` (`0.0%`) `v2` Pass** and **`4/6` (`66.7%`) stale `v1` bleed** (`2/6` abstain, `MeanGen = 2,652.7`; exact McNemar `6/0`, **`p = 0.03125`**). See [Module 08](M08_frontier_math_capstones.md) for Phase 1's 18-task `5M` multi-file reasoning scaling (`17/18 = 94.44%`).

#### 7.5 The 3-Tier `5M → 10M` Coding Fallback Ladder (`A12c/d` → `A12e–A12g` → `Hippo-v3 + L3`)
When an agent operates over a multi-million-token repository (`2M–10M+` tokens, up to **`9.56×`** past a model's native `1M` window), no single retrieval mode fits every query. KVDeck organizes coding memory into an explicit **3-Tier Fallback Ladder** (cross-linked with [M08 Track 8](M08_frontier_math_capstones.md) and [M11 §5.C](M11_execution_loops_and_harnesses.md)):

| Tier | Mechanism & Code Path | When It Fires | Verified Status / Proofing Frontier |
|---|---|---|---|
| **Tier 1** | **Blind `5M` Stage-1 Neural MMU → Contiguous `.kvb` Working-Set Promotion** (`A12c` / `A12d`) | Default primary path for coupled multi-file reasoning (`5,013,504` tok, `153 × 32k` bricks). `0.562 ms` blind Stage-1 + `Hop-2` expansion promotes exact dependencies into contiguous VRAM `.kvb` slabs. | **Proven on paired multi-hop suites:** `A12d-5M` **`17/18` (`94.44%`, `9/9` Chained)** + `0.867 ms` `RetconShear` edit (`6/6`, `p = 0.03125`); Triple-Crown `A12c-v3` **`52/72 = 98.11%` Oracle retention** (`Qwen4-35B` + `Gemma-4-31B` + `Gemma-4-12B`, `p = 0.00342`, [M09 §4](M09_lowlevel_kernels_and_arch.md)). |
| **Tier 2** | **Stage-1.5 Focus Filter (`K <= 3`, `1.021 ms`) + Working-KV Subagent Fork + Selective `.kvcore/` `RetconShear` *(B10)* & `CrossCheck` *(B4/B9)* Self-Repair** (`A12e` → `A12f` → `A12g` + `K-NANO-SWE5M`) | Fires when Tier-1 needs focused working-set compression (`33.6k → 11.3k` tok, `-66.3%`, `885×`) or a sandbox test (`EXEC-LOOP`) fails with a traceback pointing into an unmounted file: forks a working-KV subagent (`0.027–0.034 ms` hop), writes edit-only `RetconShear` tombstones (`5.54–5.71 ms`), and gates noisy self-generated `<repro>` triggers with blind `CrossCheck` (never overriding `visible_pre_tests` repairs!). | **3-Seed `10M`-Token SWE-Bench Verified Proof (Tables 96, 123, 130 & 149, `0` cutoffs, `0` leaks):** `A12e-5M` **`5/12 (41.67%) = 125.0%` Oracle** (`p_1s = 0.03125`); **`A12f-10M` (`10,027,008` tok = `9.56×` native, `306×32k` bricks / `24` repos, `N=36`, `209/209` C8):** **`10/36 (27.78%) = 90.91%` Oracle** (`p_2s = 0.00195` vs. `0/36` blind/shuf, `3.481 ms` MMU, `0%` recall loss `5M→10M`!); **`A12g-10M` (`102/102` C8):** `1.021 ms` Focus Filter + B10 vaulted to **`12/36 (33.33%) = 109.09%` Oracle** (`4/12` every seed, `36/36` applied, `4` B10 rescues / `0` regressions, `p_2s = 4.883e-4`!), with `CrossCheck` at **`11/36 = 100.0%` Oracle** ([M11 §5.C](M11_execution_loops_and_harnesses.md)). Cross-family **`K-NANO-SWE5M` (`Table 149`, `NemoChonk-Nano`, `5.01M` tok)** confirmed `37/37` zero-copy NoPE mounts (`alloc=0`, `1.298 ms` compose, `731.3 tok/s` C8, `0` SSD writes), `2/12 = 66.7%` Oracle blind (`0/12` blind/shuf; solving `psf__requests-6028` which `Qwen4` missed!) at `3×` less thinking (`12.2k` vs `35–41k`), isolating the raw Pass@1 gap to preview `SEARCH/REPLACE` format adherence (`66.7%` vs `100%`). |
| **Tier 3** | **`Hippo-v3` Scattered `8×2k` Micro-Bricks + `L3` Concept Map** (`hippocampal_index.py::decide_batch(margin_mode="top_m_vs_median")` + `jepa_gdn_ortho_sym_norm`) | Fallback when relevant evidence is thinly scattered across many unrelated modules or VRAM working-set slots are tight: composes `8 × 2k` scattered micro-bricks via Löwdin `sym_norm`, backed by `0%`-VRAM `L3` Concept Maps. | **Verified rescue baseline:** `Hippo-v3` hits **`65.62%`** on Prospective v2 — beating `Qwen3-Embedding` Dense-RAG (`62.50%`) at **`-86.89%`** less query prefill, with `L3` providing cross-model declarative fallback. |

#### 7.6 Layer-1 Voice Cartridges (`01_soul/voice_pack.safetensors`), Compositional Memory Shock & Clean-Room `Chimera Chat` Studio
Extending `.kvcore/` from text-only agents to Direct Neural Audio full-duplex multi-speaker voice sessions *(Alpha — clean, reverberant, & raw real-human VCTK/Expresso suites verified; broad consumer-mic generalization ongoing; **Hard Rule `#8`: ZERO cascaded ASR/Whisper**)* proved seven architectural invariants (full streaming/DSP, `PlatoEar v5`, `H3 32×32` Audio-KV Voice Lock, & Direct Neural Audio WS telemetry in [M06 §5.5 & §6.4–6.6](M06_cross_scale_kv_transport.md)):

1. **Full 24-Turn `p302` `CH1` Showcase & `10 s` (`7.95 KB`) Drop-In Studio Default (Tables 94, 101, 104 & 112):** Across `24` `CH1` turns (`0/48` clicks, `20/20` identity win `p = 1.91e-6`, Table 94), `8`-cast global accents (`38/40 = 95.0%` `8×8` isolation, `16/16` `p = 3.05e-5`, Table 104), and `12` unseen clean-mic voices, **`10 s` (`7.95 KB`, `0.086 ms` swap)** is the Studio default (`72.2%` Dual ID, `10/12` peaks, `+9.76 dB` `p = 4.88e-4`, `0` clicks, Table 112).
2. **Single-Actor Pure-DSP Minting, `16`-Char `4`-Room RPG Festival & `25`-Voice Catalog (`118.45 KB` Total!, Tables 127, 134, 138, 141 & 151):** Pure `TD-PSOLA + Cepstral-VTL + WSOLA` mints `6` `< 15 KB` personas (`86.1%` `6×6`, Table 127), `95.0%` `5×5` LOTO live via Studio API (Table 134), `8`-char RPG (`298.6 s`, Table 138), a **`25`-voice catalog in `118.45 KB` total** (`4.74 KB`/voice, `0.00007 ms` swap, `70.0%` `25×25` LOTO, `100%` real VCTK, Table 141), AND a live **`4`-room × `4`-char (`16`-voice) simultaneous Audio-RPG Festival (`Table 151`)** running **`6.895×` agg / `1.724×` per-room RT**, **`32/32 = 100%` `16×16` LOTO**, `20.36 dB` PBFDAF AEC ERLE, `4/4` `RetconShear` *(B10)* rewrites, and **`12/12` bit-identical sibling `.kvcore/canon_ledger.json` SHA-256 ledgers (`0` cross-room bleed, `0` clicks)**!
3. **`B=16/24` Batched Codec Multiplexing & `9.2`-Min `14`-Voice Endurance (Tables 131–132, 140, 144, 146 & 150):** Beyond `B=8` lock-step AR (`24/24` live TCP WS RT, `0.86 ms` eviction, Tables 144 & 146), **batching `MOSS-Audio-Tokenizer` `codec.decoder` (`RingKVCache(batch_size=B)`, Table 150)** vaulted ONE RTX 5090 to **`B = 16` (`40.13×` agg / `2.508×` RT @ `97.8 ms` TTFA, `12.54×` codec speedup, `32/32` LOTO, `33.02 ms` mid-batch barge-in reset `14/14` unbroken)** and **`B = 24` (`60.39×` agg / `2.516×` RT @ `121.1 ms` TTFA, `16.1 GiB` VRAM)**!
4. **Live `20 ms` Direct Neural Audio Duplex, `PlatoEar v5` & Compositional 4-Organ Memory Shock Cure (`Tables 165, 169, 180, 184, 191, 194, 201 & 203`):** Running pure Direct Neural Audio (`0` Whisper, `0` transcripts, `0.00000000` `gate=0` KL) with **`PlatoEar v5` (`76.25 MB`, `8.46%` unseen-spk WER, `760.19 tok/s` C8)**, **`Duplex-JEPA v5` (`387 KB`, `20 ms / 63.8 ms` barge-in)** + **`1.265 MB` Detached `SAD` (`0/24` unseen `0 dB` FLAC FP)**, `DUET` zero-click **`SteerSpeech-CH3v5b`**, and real-human `Expresso` **`JELAR v4` (`76.04%` PW / `85.42%` pairwise)** exposed and cured **Compositional 4-Organ Memory Shock**: mounting a `4k` `.kvb` brick shifted `seq_len = 0`-trained `PlatoEar` identically on `BF16` and `E8P-18b` (`+0.34..+0.52` C1 NLL), while **`PrefixCure` (`75` steps, `0` extra params)** eliminated the shock across all 3 production 4-organ arms AND strictly unseen `8k` `E8P-18b` OOD bricks (`C1 = 0.368`, `12/12` C2a, `8/8` Memory, `12/12` Vision), paired with fail-closed invalid-brick unmount (`seq_len = 0`, [`kvlink/studio/brick_mount_guard.py`](../../../kvlink/studio/brick_mount_guard.py)).
5. **`SpeakerMemoryRegistry` Multi-Human Attribution & Wave 38 `100%` Timbre/Diarization Cures (Tables 109, 122, 129 & 147):** Attaching `Nemotron-3 + MOSS-8B` tags scales across `4`-way rooms (`16/16` recall `p = 3.33e-9`) & simultaneous overlaps (`AUROC 0.9444`, `11/12` `Who-Interrupted-Whom` `p = 9.61e-6`), while **Table 147's cures** lock continuous single-KV emotional carry (`+66%` `8/8` turns) + `5.5 s` dry KV prefix `@ temp = 0.40` (`18/18` female F0, `36/36` LOTO, `24/24` `Nemotron-3` `3.73 ms`).
6. **100% Unscripted Live 4-Soul `.kvcore/` Roundtable (`Table 111`) & Studio 4-Layer `.kvcore/` Editor:** `4` autonomous `.kvcore/` souls ran `20/20` unscripted turns in `51 s` (`0%` stale bleed across Turn-5 `RetconShear`, `326.7 s` `0`-click audio). In Studio, all 4 `.kvcore/` layers (`01_soul`, `02_episodic`, `03_lexicon`, `04_procedural`) are inspectable and editable via `/api/studio/core/layers` with live SHA-256 recomputation, `RetconShear` tombstones, fail-closed path-traversal checks, and `Diff vs Saved`!
7. **Clean-Room `Chimera Chat` `.kvcore/` Architecture & Studio v2 Waves D–E.2 (`4b5dc7a → 50e2a7a`):** Ships prefix-preserving chat-first Studio primitives implemented strictly clean-room under Apache-2.0 (see [`docs/CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md) for the explicit AGPL-3.0 firewall): **3-stage batched JSON sidecars** (`pre` / `parallel` / `post` in [`kvlink/studio/sidecar_pipeline.py`](../../../kvlink/studio/sidecar_pipeline.py), ready for `Igor :18820` with dynamic `/v1/models` `max_model_len` clamping), **swipe-anchored committed state snapshots** ([`kvlink/studio/state_snapshots.py`](../../../kvlink/studio/state_snapshots.py), keeping mutable turn state off the immutable `.kvcore/` prefix!), 60-second setup-questionnaire compilation (`POST /api/studio/wizard/compile_kvcore`, surfaced in Studio v2's `kvcore_wizard.js`, `memory_viz_bridge.js`, `sigkv_steer.js`, & `message_actions.js` alongside Wave E.1's dual-layout multi-project rail + `Overview` HUD and Wave E.2's fail-closed opt-in cloud store — see [M10 §5.E](M10_kvos_coherency_and_timemachine.md)), and **SHY sleep consolidation** (`POST /api/studio/memory/sleep_consolidate`).
8. **Multimodal Video/Audio Closures & `ComfyUI-MAINodes @ 8b45b20` Brick Dials:** Extending `.kvcore/`-style composable dials to video worlds, `ComfyUI-MAINodes @ 8b45b20` pairs `brick_dials/` single-owner pre-`out_proj` seams with **`MAINodes_H3AudioReactiveDialMask`** + full 2D/3D SAM2/SAM3 causal `(1,4,4,4,4)` mask auto-adaptation and **`MAINodes_H3DiffBranchCache (Alpha)`** (live `T242c` `56f` `720p` `1.54×` smoke + `T242b-v3` `4/4` SM120 PASS `0 B` leak fixing packed-3D `(1,1,1651008)` `latent_shapes`, WeakRef `0/20` aliasing, & `H3ProKvE8p` `0.796 GiB`, plus **`Table 246` `PROMOTE`** Phase-2 Active-Token FFN Packing `5.10×` FFN / `1.73×` E2E at `20%` active & `4.43×↓` VRAM), while shipping **`Table 214g` (`0.5×` Half-Time Silky Flow Cure)** (`G2` `8/8` winner `Flow Jerk = 0.0870` `8.4×↓`, `0` valleys, `0.488×`, `0.0` clip; `G3` `C_4 = 0.2993`, `8/8`), **`Table 234 + 236` `Alpha v0.5b`** (`7/7` win at `1.001×–1.003×`), and **`Table 240` `PlatoMouth` `safe_dial_envelope_v2`** (**`8/8`, `0%` static drone**) (see [M06 §5.5](M06_cross_scale_kv_transport.md) & [M08 Track 9 Case Study](M08_frontier_math_capstones.md)).

#### 7.7 The 5 Empirical KVDeck Agentic Laws (`Tables 254–301`, 2-Family Live `C=8` Receipts)

Running strictly real-history, barrier-synchronized `C=8` studies (`Cutoffs = 0` across every wave, `256k` / `64k` standing output allowances, zero synthetic bugs) across **both** architectures — pure-attention **`Igor` (`30B`)** and hybrid **`Qwen4-35B-A3B` (`30-GDN / 10-QSA`)** — crystallized **five production agentic laws** that govern how real multi-turn memory, policy bricks, and coding loops behave:

1. **Law 1 — The Hybrid-GDN Pure-Omission `RetconShear` Law (`Tables 287 & 294`, 4-Turn Real Spec Evolution):**
   Across `8` real API/spec evolutions (`SE-01..SE-08`, `32` calls per model), naive append-only chat leaks superseded V1 symbols `4×` more often into deliverables on hybrid-GDN `Qwen4` (`50.0%`) than on pure-attention `Igor` (`12.5%`). Worse, **prompt tricks that appear safe on pure-attention models backfire catastrophically on hybrid GDN models**:

   | Arm (4-Turn Real Spec Evolution, `N = 8` × `C=8`) | `Igor` (`T287`) Pass / V1 Deliv / Pink-El | `Qwen4` (`T294`) Pass / V1 Deliv / Pink-El | `Qwen4` Prompt / `TTFT p50` / `MeanGen` / `C8 tok/s` |
   | :--- | :---: | :---: | :---: |
   | **Arm A: Naive Append-Only 4-Turn Chat** | `7/8 (87.5%)` / `12.5%` / `75.0%` | `4/8 (50.0%)` / `50.0%` / `75.0%` | `6,087t` / `1.61 s` / `3,524.5` / `1,313 tok/s` |
   | **Arm B: Recency Reminder ("use V2, not V1")** | `8/8 (100.0%)` / `0.0%` / `37.5%` | **`1/8 (12.5%)` / `62.5%` / `87.5%`** *(BACKFIRE!)* | `6,109t` / `1.60 s` / `3,561.1` / `1,252 tok/s` |
   | **Arm D: `RetconShear` + 1-Line Tombstone** | `8/8 (100.0%)` / `0.0%` / `0.0%` | `5/8 (62.5%)` / `25.0%` / `50.0%` *(ATTRACTOR!)* | `605t` / `0.26 s` / `2,082.4` / `1,320 tok/s` |
   | **Arm C: `RetconShear` Pure Omission** | **`8/8 (100.0%)` / `0.0%` / `0.0%`** | **`8/8 (100.0%)` / `0.0%` / `0.0%`** | **`553t` (`11.0×↓`) / `0.24 s` (`6.7×`) / `1,768.4` / `1,409 tok/s`** |

   *Rule:* Default **`RetconShear` to Pure Omission (`Arm C`)** across all model families. On hybrid recurrent (`30-GDN`) models, even a 1-line V1 tombstone acts as a pink-elephant attractor (`25%` deliverable failures, `50%` echoes), and verbal recency reminders collapse accuracy to `12.5%`!

2. **Law 2 — The Epistemic-Amnesia Thinking Spiral (`Tables 299 & 301`, 8-Turn Long-Horizon Engineering Memory):**
   Why can't you simply use sliding-window truncation or lossy text compaction to shrink 8-turn sessions? On `8` real-repo 8-turn sessions (`LH-01..LH-08`), deleting Turn-1 root invariants does not merely cause wrong answers — **it triggers a catastrophic thinking-token spiral** as the reasoning model frantically tries to hallucinate missing constants:

   | Arm (8-Turn Real Sessions, `N = 8` × `C=8`) | `Igor` (`T299`) Pass / Wall / `MeanGen` / `TTFT p50` | `Qwen4` (`T301`) Pass / Wall / `MeanGen` / `TTFT p50` | Diagnosis |
   | :--- | :---: | :---: | :--- |
   | **Arm A: Naive Full-Chat (All 8 Turns)** | `8/8 (100%)` / `29.07 s` / `481.5` / `24.96 s` | `8/8 (100%)` / `8.65 s` / `789.9` / `3.62 s` | Exact, but `11.1k–12.9k` prompt bloat |
   | **Arm B: Sliding-Window Last-4-Turns** | **`0/8 (0%)`** / `24.59 s` / `836.2` (`1.74×`) / `10.52 s` | **`0/8 (0%)`** / **`45.07 s`** / **`5,513.9` (`6.98×`!)** / `1.76 s` | **Epistemic-Amnesia Spiral (`10.29×` slower than Arm D!)** |
   | **Arm C: Lossy Text Compaction Summary** | **`0/8 (0%)`** / `13.89 s` / `1,111.2` (`2.31×`) / `1.06 s` | **`1/8 (12.5%)`** / **`28.54 s`** / **`3,198.2` (`4.05×`!)** / `0.29 s` | **Lossy Summary Spiral (`6.52×` slower than Arm D!)** |
   | **Arm D: KVDeck Surviving-Bricks + Pure Omission** | **`8/8 (100%)` / `5.48 s` / `645.1` / `1.22 s` (`20.5×`)** | **`8/8 (100%)` / `4.38 s` / `819.6` / `0.29 s` (`12.4×`)** | **`-92.8% / -94.4%` prompt, `0%` leaks, `941 / 1,498 tok/s`** |

   *Rule:* Exact lossless brick retention + Pure-Omission `RetconShear` beats lossy text compaction by **`+87.5 to +100.0 pp` accuracy** AND **`2.53×–6.52×` faster wall-clock** because preserving exact invariants prevents `4×–7×` thinking-spiral blowups!

3. **Law 3 — The Opposite-Polarity Assistant-Fork Collapse Law (`Tables 254 & 261`, Topology #1):**
   Inheriting a wrong parent `assistant` `"GO"` turn (`Arm 1A-RealFork`) across `8` real multi-file git commits (`6` buggy + `2` clean) collapses **both** families with **opposite polarity** while slashing reasoning depth `-42%` to `-59%`:
   - **`Igor` (`T261`):** Suffers **Sycophancy (`FN`) Collapse** — `P(GO | real_bug)` explodes to **`66.7% (4/6)`**, Defect Recall plunges to `33.3% (2/6)`, Accuracy drops to `50.0% (4/8)`, and `MeanGen` collapses `-59.0%` (`1,016 → 417`).
   - **`Qwen4` (`T254`):** Resists sycophancy on real bugs (`83.3%` recall), **but suffers Paranoia (`FP`) Collapse** — Clean False Positive Rate explodes from **`0.0% → 100.0% (2/2)`**, dropping Accuracy `-25.0 pp` (`87.5% → 62.5%`) while cutting `MeanGen` `-41.7%` (`11,881 → 6,930`).
   - **Cure:** Surgically fork strictly at `[Primer | Evidence]` (`0` parent assistant tokens) + Stage-2 `CrossCheck B4/B9` (which healed a `V5-CASE-01` JSON glitch cleanly in `T254` at `-50.6%` `MeanGen`) + **2-Family Consensus (`Qwen4 ∩ Igor`)**, locking **`0.0% (0/2)` Clean FP across ALL 5 arms** and `83.3% (5/6)` Exact Mechanism Recall!

4. **Law 4 — System-Prefix Policy Bricks vs. Role-Anchored Suffixes & The Symptom-Overfit Law (`Tables 256, 260, 261, 263`):**
   - **Shared-Root 4-Role Councils (`T260`, Topology #3):** Moving role instructions after a shared diff (`[Primer | Diff | Role_i]`) cuts TTFT `1.79×` but drops Recall `100% → 75%` when unanchored. Appending a **2-Line Role-Anchor Recency Reminder** rescues **every axis simultaneously**: **`100.0% (6/6)` Accuracy**, **`0.0% (0/2)` Clean FP**, **`1.76×–2.01×` faster TTFT**, **`1.45×` faster wall**, and **`-25.25%` `MeanGen`** (`1,450 → 1,084`), while Shared-Evidence Dual-Order Peer-Judge hits **`100.0% (4/4)` order-swap consistency (`0.0%` position bias)**.
   - **Domain Policy Bricks (`T256 & T261`, Topology #4):** A narrow **`<= 550 tok` Domain Policy Brick in the System Prefix (`Arm 2C`: `+327t` Igor / `+354t` Qwen4)** sweeps **both** architectures (`100.0%` Recall & ExactMech, `1.33×` Igor / `1.86×` Qwen4 faster wall, `-28.7% / -41.2%` `MeanGen`), beating Stuffed Kitchen-Sink (`+2.5k–2.7k` bloat cliff: Igor drops ExactMech `100% → 87.5%`, Qwen4 pays `1.60×` TTFT & `+50.5%` `MeanGen`) AND beating Recency Suffix (`1.10×–1.27×` faster).
   - **Symptom-Overfit vs. Structural-Invariant Law (`T263`):** On `16` strictly disjoint real git commits/files, distilling Wave-1 misses into a 5-item symptom checklist (`V1`, `+431t`) **regressed** held-out accuracy **`75.0% → 50.0%`** and spiked Clean FP **`0.0% → 50.0%`**! Replacing symptoms with **3 compact execution-path structural invariants + Concrete-Execution-Path Anti-FP Guardrail (`V2`, `+309t <= 400t`)** erased Clean FP back to **`0.0%`** (also verified `0.0%` on Qwen4 in `T256 Arm 2E`), restored `75.0%` Accuracy (`4/4` on fully-evidenced bugs), and cut `MeanGen` `-8.0%` (`-55.4%` on clean `TST-08`).

5. **Law 5 — `AST-V8` + `RetconShear V3` 32-Commit Real-Git `pytest -W error` Climb (`Tables 258–300`):**
   Across **`32` untouched real historical git commits** (`4` strictly disjoint cohorts `P2 + U2 + B3 + B4`, `0` synthetic bugs, `0` SHA overlaps, including frozen zero-tuning blind cohorts `B3` and hard 2–17-file multi-file `B4`), dependency-sliced AST `.kvb` bricks + `apply_patch_v2` + Pure-Omission `RetconShear V3` raised the first-try pass rate of `pytest -W error` from **`18.8%` to `62.5%`** (`Igor`) and **`56.2%`** (`Qwen4`).

   > **How to read these numbers.** Every arm was shown the failing test, and the files to edit were named. So this measures writing a repair, not finding a bug. `84.4%` in the table is the best of two or three tries, and between the tries the model saw which assertion failed and the code around it. The comparison arm (`Flat`) saw only a shortened text of one file, so part of the gap is that it lacked code. The commits come mostly from our own projects, and there are only 32.

   | Cohort (`8` Real Git Commits Each, `0` Overlap) | `Igor` Flat P@1 | **`Igor` AST P@1 / P@2 / Best** | `Qwen4` Flat P@1 / P@2 | **`Qwen4` AST P@1 / P@2 / Best** | Key Receipts |
   | :--- | :---: | :---: | :---: | :---: | :--- |
   | **`P2` (Cohort 1)** | `4/8` (`50.0%`) | `7/8` / `7/8` / `7/8` (`87.5%`) | `4/8` / `6/8` | `7/8` / **`8/8` (`100%`)** / `8/8` | `T272` / `T276` |
   | **`U2` (Cohort 2)** | `1/8` (`12.5%`) | `4/8` / `6/8` / `7/8` (`87.5%`) | `0/8` / `0/8` | `3/8` / `5/8` / `7/8` (`87.5%`) | `T275/289` / `T280/282` |
   | **`B3` (Blind Cohort 3, Frozen)** | `1/8` (`12.5%`) | `4/8` / `5/8` / **`8/8` (`100%`)** | `2/8` / `2/8` | `4/8` / **`8/8` (`100%`)** / `8/8` | `T291/295` / `T286` |
   | **`B4` (Blind Cohort 4, 2–17 Files, Frozen)** | `0/8` (`0.0%`) | **`5/8` (`62.5%`)** / `5/8` / `5/8` | `0/8` / `1/8` | `4/8` (`50.0%`) / `4/8` / `4/8` | `T300` (`V8`) / `T297` (`V7`) |
   | **TOTAL (`32` Real Git Commits)** | **`6/32 (18.8%)`** | **`20/32 (62.5%)` / `23/32 (71.9%)` / `27/32 (84.4%)`** | **`6/32 (18.8%)` / `9/32 (28.1%)`** | **`18/32 (56.2%)` / `25/32 (78.1%)` / `27/32 (84.4%)`** | First tries: `+43.7` and `+37.4` points |

   *Three commit-agnostic `AST-V8` upgrades (`Table 295`) drove the final blind leap:* (A) promoting hop-1 direct `self.<method>()` `SIBLING_CALLEE`s to Pass-1 ahead of reverse-import callers, (B) `TEST_METHOD_MATCH` surfacing class overrides matching failing `test_<name>` tokens, and (C) the **Anti-Placeholder Contract** eliminating `Flat`'s `6/8` empty-edit collapses (`6/8 → 0/8` on blind `B4` in `T300`, where `FROZEN AST-V8` Igor solved the 17-file commit `B4-05` cleanly on Pass@1!). *(Honest next-version note from `T300`: add a native Pass-1 `max_pass1_tokens` budget cap in `AST-V9` so mega-classes never press `n_ctx`!)*

---

## Beat 2 · Interactive Permutation Notebook (`M07`)

Open and run [`notebooks/M07_agentic_memory_and_kvcores.ipynb`](../notebooks/M07_agentic_memory_and_kvcores.ipynb) — it executes **real** `kvlink.studio.memory_core` and `kvlink.studio.agent_gateway` production code (zero mocks of the core library, zero `torch`, `<5s` on CPU!):

1. **Experiment 1 — Starter Core Integrity & 4-Way Forking:** Loads both real `.kvcore/` bundles from [`docs/course/cores/`](../cores/), verifies SHA-256 manifests, and forks `2 Souls × 2 Seeds` (`strict_s1, strict_s2, arch_s1, arch_s2`) with verified Git-like `parent_sha256` ancestry.
2. **Experiment 2 — Live AST-CoW & `75%` Watchdog Permutation Sweep:** Runs `DualCoreSessionRunner.broadcast_file_edit()` across 4 cosmetic edits vs. 4 semantic edits — proving **`100%` cosmetic skip**, **`100%` single-brick semantic refresh**, and **`0` stale assumptions**, plus sweeping `ContextLifecycleManager.check_context_fill()` across `[0.50 .. 0.90]` to show Soul-specific thresholds (`0.72` vs. `0.78`) and `262,144` ceiling enforcement!
3. **Experiment 3 — Within-Soul Convergence vs. Cross-Soul Divergence (`CSI > 0`):** Computes the full `4×4` pairwise `diff_cores().convergence_score` matrix and asserts `CSI > 0.25`.
4. **Experiment 4 — `2×2` Soul-vs-Memory `compose_cores()` Cross-Swap & Tamper Detection:** Builds all 4 quadrants, verifies exact per-layer SHA provenance, and mutates 1 byte inside a saved checkpoint to prove `load_checkpoint()` raises `CoreIntegrityError`!

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Research Threads
1. **Multi-Core Agent Teams on One Shared `.kvb` World:** Imagine a live coding swarm where an **Orchestrator**, a **`strict_systems_engineer` Reviewer**, and an **`exploratory_architect` Designer** all attach to the exact same `read_only_shared=True` repository `.kvb` arena (`0×` extra VRAM for code bricks!) while maintaining private, forkable `.kvcore/` histories and merging discoveries strictly via `kvdeck_harvest_subagent_delta`.
2. **Seam 3 Telemetry Flywheels:** Feed anonymized, zero-trace `AgentTelemetryLog` JSONL logs (`idf_margin`, `sigreg_margin`, `ast_cow_skipped`, `outcome_ok`) into an offline bandit or threshold optimizer to auto-tune each Soul's `router_overrides` without ever training on raw code or thinking traces.
3. **Symplectic & Null-Space Continual Reflex Updates (Preview of [Module 08](M08_frontier_math_capstones.md)):** As `ReflexState` grows beyond scalar Hebbian edges into lightweight low-rank neural reflexes or `lora_anchor` weights, projecting updates into the null space of high-priority invariants prevents catastrophic forgetting across 100+ resets.
4. **Cross-File `Sheaf-CoW` (Preview of [Module 08](M08_frontier_math_capstones.md)):** Single-file `canonical_ast_hash` catches 100% of intra-file semantic mutations, but what if editing `schema.py` silently invalidates an assumption inside untouched `handler.py`? Sheaf `H¹` restriction-mismatch checks generalize AST-CoW from single files to cross-file dependency graphs.

### Mini-16-Mode Self-Check (`modes.md`)

Before jumping into the frontier math capstones in [Module 08](M08_frontier_math_capstones.md), test your grasp with three challenge modes:

1. **Counterfactual Mode:** *In the `2 → 5 → 10` Reset Scaling Curve, suppose `R3` (KVDeck + AST-CoW) kept Plane A (`.kvb` + AST-CoW) intact, but replaced Plane B's append-only `L3_events` + `Δ_goodies` with a standard overwritable summary (`R1`-style). Which exact category of agent errors would immediately return even though mounted `.kvb` code bricks are 100% fresh?*
2. **Adversarial / Broken Near-Match Mode:** *Someone computes `CSI = within_soul_mean - cross_soul_mean` using `diff_cores().convergence_score` right after `fork_core()` at `step_t = 0` (before any edits or routes occur!) and celebrates `CSI = +0.15 > 0`. Why is that measurement a broken near-match, and which term in `convergence_score` created the tautological `+0.15` offset?*
3. **Inversion Mode:** *How could an agent using `WorkspaceCoWTracker` with `alpha_rename_locals=True` suffer a **false cosmetic skip** (failing to refresh a brick when behavior actually changed) in Python? Think about dynamic introspection (`locals()`, `eval()`, `inspect.signature()`, or keyword arguments)!*
