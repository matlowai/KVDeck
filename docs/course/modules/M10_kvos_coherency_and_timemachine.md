# Module 10 (`M10`) — KV-OS v3 Coherency Kernel, Content-Addressed Workspaces & Studio Time-Machine Observability

> **Navigation:** [← M09: Low-Level Brick Engineering](M09_lowlevel_kernels_and_arch.md) · [Course Index](../README.md) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [Interactive Notebook (`M10`)](../notebooks/M10_kvos_coherency_and_timemachine.ipynb) · [M11: Execution Loops & Harnesses →](M11_execution_loops_and_harnesses.md)  
> **Prerequisites:** `M05` (AST-CoW & Latent Routing), `M07` (Agentic Memory & `.kvcore`).  
> **Unifying Laws in Action:** **L5 · Behavioral Target > Surface Norm**, **L3 · Boundaries & Local-to-Global Gluing**, and **L1 · Honest Measurement**.

---

## Learning Objectives

By the end of this module you will be able to:
1. Build a **content-addressed workspace algebra `WS = (base_tree, δ)`** using isolated git-plumbing (`GIT_INDEX_FILE`, zero `git worktree`) with bounded brick garbage collection (`kvlink/os_core/workspace_algebra.py`).
2. Upgrade single-hash AST-CoW (`M05`) to the **3-Hash Behavioral Digest (`D_sig`, `D_contract`, `D_body`)** and accelerate verification via **dynamic footprint test memoization** (`sys.monitoring` + `sys.addaudithook` + module constants) in `kvlink/os_core/behavioral_digest.py` and `kvlink/os_core/footprint_memoizer.py`.
3. Route mid-turn KV mutations safely using **KV-OS v3's Wave 1-D Locked 3-Regime Hotswap Matrix**, evaporating **Channel 2 pheromones** (`flag_only=True`, `p_loop` half-life collapse), Law #15 declarative notices, and Law #18 **A/A noise-floor calibration** (`kvlink/os_core/coherency_kernel.py`, `shadow_flywheel_logger.py`).
4. Inspect, diff, fork, and rewind real agent sessions using **KVLink Studio's Persistent Time-Machine (`TurnFrame` SQLite WAL)**, live disk drift diffs, and **7-track OTel/DAW timelines** (`kvlink/studio/time_machine.py`).
5. Operate the **live `pi-kvdeck` seam** (`pi 1.9.0` `system.sections` Two-Plane T0 prefix lock at `14.85 ms` TTFT) and **LCARS Bridge OS** (`LCARSWatchdog`, Cognitive Friction Telemetry, `TransporterPatternBuffer` `/beam-save` & `/beam-back`, and Tactical Bridge HUD / Captain's Log handoff).

---

## Beat 1 · Core Text: Operating-System Coherency for Live Multi-Agent KV Memory

Modules `M01`–`M07` showed how to extract, compose, route, and persist `.kvb` bricks. Now ask the **hard systems question**: *what happens when Agent A edits `auth.py` while Agent B is mid-thought at token `2,400` of a `98k`-token reasoning trace, and you later `/fork` or `/switch` back to Turn 1?*

Without an operating-system coherency kernel, four real production bugs immediately strike (`tests/test_kvos3_v3_upgrades.py`):
- **Disk-vs-KV Split-Brain (`BUG-22 / BUG-23`):** Mutable brick names (`"auth.py"`) point at stale VRAM handles after `/fork` or `/switch`, or stamp historical SHAs onto current disk bytes.
- **Unbounded `RAM_WARM` Brick Leaks (`BUG-24`):** Every snapshot pins bricks forever until host RAM or the VRAM arena OOMs.
- **Draft-Shape Poisoning & Interrupt Panic:** Broadcasting unverified LLM draft signatures or injecting imperative `"MEMORY STALE!"` alerts mid-`<think>` derails concurrent reasoning lanes.
- **Silent Fixture Blindness in Test Caches:** Static import-graph test caches miss JSON/YAML fixtures opened at runtime and pure module-level constants (`mod.THRESHOLD`), returning false `PASS`es!

`kvlink/os_core/` solves all four via **KV-OS v3 Laws #11–#18**.

---

### 1. Law #11 & #16: Content-Addressed Workspace Algebra `WS = (base, δ)` (Zero `git worktree`)

On Blackforge, **`git worktree` is strictly forbidden** (shared `.git` lock races and disk bloat). Instead, [`kvlink/os_core/workspace_algebra.py`](../../../kvlink/os_core/workspace_algebra.py) represents every agent workspace and session node purely via **git plumbing on an isolated temporary `GIT_INDEX_FILE`**:

$$\text{Blob} = \text{git hash-object}(\text{bytes}), \qquad \text{Tree} = \text{git write-tree}(\text{temp index}), \qquad \text{WS} = (\text{base\_tree},\; \delta)$$

$$\text{Node} = H\big(\text{parents},\; \text{tree\_oid},\; \text{sorted mounts}[(\text{path}, \text{selector})],\; \text{w0\_digest},\; \text{t0\_hash}\big)$$

And every physical KV brick carries an **ABA-proof content-addressed key** (`ContentAddressedBrickKey` in [`kvlink/os_core/coherency_kernel.py`](../../../kvlink/os_core/coherency_kernel.py)):

$$\text{brick\_id} = \text{kvb}\_H(\text{model\_id} \mid \text{codec\_id} \mid \text{t0\_hash} \mid \text{prefix\_hash} \mid \text{path} \mid \text{selector} \mid \text{blob\_oid}).$$

Three structural guarantees follow automatically:
1. **Zero Split-Brain by Construction:** Manifests store *content keys*, never pinned VRAM handles. KV is strictly a derived cache of `(tree_oid, mounts)` — toggling back and forth across `/fork` or `/switch` always reconciles exact disk bytes and exact brick OIDs atomically!
2. **Jujutsu-Style Non-Destructive `/fork` & CRDT `/switch`:** `/fork <old_node>` snapshots the dirty working copy *first* before switching so zero user work is ever lost, while `/switch` computes exact `diff(tree_cur, tree_target)`, writes only changed files, and joins Channel 3 observations (`[tried]`/`[refuted]`) instead of discarding them (`BUG-26`).
3. **Bounded Garbage Collection (Law #16):** `collect_unreachable_bricks()` shrinks GC roots strictly to `{live_agent_nodes, named_bookmarks, last K turns}`, bounding `RAM_WARM` and VRAM growth indefinitely (`BUG-24`).

---

### 2. Law #18: 3-Hash Behavioral Digest & Dynamic Footprint Test Memoization

#### A. Upgrading Single-Hash AST-CoW to 3-Tier Behavioral Digests

In `M05` we proved `canonical_ast_hash` beats neural `VoE-CoW` (`1.000` vs. `0.22–0.58` AUROC). In production multi-agent editing, however, knowing *that* a file changed isn't enough — you must know **how severely** it changed! [`kvlink/os_core/behavioral_digest.py`](../../../kvlink/os_core/behavioral_digest.py) computes three order-independent hashes per symbol in a single `ast.parse` pass:

| Hash | What It Captures | Diff Classification | Coherency Kernel Action |
|---|---|---|---|
| **`D_sig`** | Function/method names, args, defaults, annotations, return types, `sync ↔ async`, decorators, class bases, dataclass fields, `__all__` | **`SIGNATURE_BREAKING`** | Breaking Channel 2 alert + `A3_new_notice_sig` / `CANCEL_RESTART` |
| **`D_contract`** | Return dict keys, tuple arity, `None` vs. `raise`, exception types, `self.*`/global writes, comparison polarity (`<= → <`), unit constants | **`CONTRACT_BEHAVIORAL`** | Behavioral alert; treat mounted brick as read/stale |
| **`D_body`** | Full normalized structural AST body (comments & docstrings stripped, top-level reorder invariant) | **`BODY_UNKNOWN`** | Not assumed equivalent — defer to **test-footprint cutoff** |
| *(All 3 equal)* | Comments, docstrings, whitespace, or top-level def reordering only | **`COSMETIC_SILENT`** | **`SILENT_SWAP`** — zero interrupt, zero wasted refresh |

> **Fail-Closed Rule for Non-Python Files (`.rs`, `.ts`, `.js`, `.yaml`):** An earlier helper (`kvlink/ecs.py`, `BUG-21`) only hashed `#` comments on non-Python files! `behavioral_digest.py` fails closed to a full normalized content hash on every non-Python file so no Rust/TS/config edit is ever misclassified as cosmetic.

#### B. Zero-Dependency Dynamic Footprint Test Memoization (`kvlink/os_core/footprint_memoizer.py`)

When an edit lands in `BODY_UNKNOWN`, running the full repository test suite on every turn is slow — yet skipping tests via naive static import graphs misses runtime `open("config.json")` fixtures and pure module-level constants (`const_mod.MAGIC_LIMIT`)!

`FootprintMemoizedTestRunner` captures the **exact dynamic footprint** of every test using three complementary Python stdlib mechanisms:
1. **`sys.monitoring` (`PY_START`, Python 3.12+; `sys.settrace` fallback):** Records every executed workspace file and symbol.
2. **Process-wide `sys.addaudithook` (`open`, `import`, `os.scandir`, `os.listdir`):** Dispatched via a thread-local tracer stack, catching every JSON/YAML/data fixture read inside `workspace_root`!
3. **Transitive module-constant reference scan:** Walks globals and closure cells of executed workspace modules so editing `MAGIC_LIMIT = 10 → 42` in a zero-function constant module **always** invalidates the cache.

Every test record is keyed strictly by:

$$\text{cache\_key} = H\big(\text{runner\_tag},\; \text{test\_id},\; \text{sorted } [(\text{rel\_path}, \text{sha256}) \text{ over dynamic footprint}]\big).$$

On an unrelated edit (`trust_edited_set=True`), verification short-circuits in $O(|\text{footprint}|)$ with zero disk hashing; on a `/switch` rollback to an earlier `config.json`, the exact passing historical record is restored as an instant cache hit — with **zero false hits**!

---

### 3. Laws #12–#16 & #18: Hotswap Regimes, Evaporating Pheromones & Noise-Floor Calibration

#### A. Wave 1-D Locked 3-Regime Hotswap Router (`coherency_kernel.py::route_hotswap_regime`)

When a file mounted by a live decoding agent changes on disk, what should the kernel do? Blindly rewinding wastes thousands of thinking tokens; silently ignoring a breaking signature edit produces broken patches! KV-OS v3 locks a **4-way fail-closed decision matrix** (verified in `tests/test_kvos3_v3_upgrades.py`):

```mermaid
flowchart TD
    E["Mounted File Mutated on Disk"] --> C0{"thinking_open == True?"}
    C0 -- "No (final answer started)" --> R0["DEFER_STERILE_COCKPIT<br/>(fail-closed, zero mid-answer injection)"]
    C0 -- "Yes" --> C1{"read_flag AND<br/>behavioral_digest_changed?"}
    C1 -- "No (unread or COSMETIC_SILENT)" --> R1["SILENT_SWAP<br/>(swap KV pages quietly, 0 notice)"]
    C1 -- "Yes (read + semantic change)" --> C2{"gen_tokens < 1500 AND<br/>context_tokens < 65,536?"}
    C2 -- "Yes (shallow thought)" --> R2["CANCEL_RESTART<br/>(rewind_to_prompt, cheap clean restart)"]
    C2 -- "No (deep thought or >=64k ctx)" --> R3["A3_new_notice_sig<br/>(declarative AST new-sig notice, preserve reasoning!)"]
```

Notice **Law #15 Hygiene** on `A3_new_notice_sig`:
- **Zero imperative panic triggers** (`"MEMORY"`, `"STALE"`, `<kv_update>` XML tags banned) — declarative tool-register updates show only the exact extracted AST signature (`extract_changed_ast_signature`) and preserve prior valid reasoning.
- **Safe `t0` Manifest (`render_safe_t0_manifest`):** Once a file enters `policy.mutable_paths`, its volatile symbol outline is omitted from the static `t0` directory summary so stale prompt outlines never fight freshly mounted KV bricks!

#### B. Law #13 Evaporating Channel 2 Pheromones (`KernelChannel2Board`)

How do multiple concurrent coding agents avoid stomping on the same symbol without stale advisory locks? Instead of letting LLMs write free-form `"I am editing auth.py"` claims (which go stale when an agent stalls or loops), the **kernel** maintains an evaporating pheromone intensity $\tau[i, s]$ driven *exclusively* by grounded events:

$$\tau[i, s] \leftarrow \min\!\left(\tau_{\max},\; \tau[i, s] \cdot 2^{-\Delta t / h_i} + d(\text{event})\right), \qquad h_i = h_0 \cdot (1 - p_{\text{loop}, i})^2$$

where $d(\text{ast\_clean\_edit}) = 1.0$, $d(\text{green\_scoped\_test}) = 3.0$, and **$d(\text{thinking\_only}) = 0.0$**! If Agent $i$ enters a reasoning loop ($p_{\text{loop}} \to 0.9$), its half-life collapses **`100×`** ($0.1^2 = 0.01$), automatically evaporating its claim so healthy agents can take over. Even more importantly, **Wave 1-B locks `flag_only=True` by default**: `render_canonical()` emits `sig_changed=yes` in sorted canonical order (so identical views share 1 physical VRAM brick!) and **never** leaks unverified LLM draft signatures into peer contexts!

#### C. Law #18 Whole-World Shadow Flywheel & A/A Noise-Floor Calibration (`shadow_flywheel_logger.py`)

Before letting any adaptive router override the safe base policy $\pi_0$, `ShadowTransitionEvent` logs every transition with strict **64k-floor validation** (`max_tokens >= 65536`) and IPS propensity $p \in (0, 1]$, and **`calibrate_noise_floor()`** measures empirical BF16/replicate decode jitter on A/A no-op pairs. `fit_residual_propagation_policy()` only emits a `< 20 KiB` SHA-256-locked policy override when a state bucket's cost reduction clears the calibrated noise floor!

---

### 4. Studio Time-Machine, Live Drift Diff & 7-Track OTel/DAW Observability

All of these kernel invariants become visible and debuggable inside **KVLink Studio** via [`kvlink/studio/time_machine.py`](../../../kvlink/studio/time_machine.py) (tested end-to-end in `tests/test_studio_timemachine_mcp_scouts.py`):

- **Persistent SQLite WAL `TurnFrame` Store:** Every turn atomically archives the full raw `<think>` trace (honoring the local-capture rule), mounted brick snapshot, `W0` Working Memory board diff (`diff_w0_snapshots` → `+added / -removed / ~updated`), and isolated git-plumbing `tree_oid`.
- **Live Disk Drift Diff (`inspect_turn_frame`):** Reloading a pinned thread after restarting Studio automatically re-mounts its bricks, restores `W0`, compares archived file text against current disk bytes, and highlights `modified_on_disk` with an exact unified diff preview!
- **Time-Travel Forking & Undo:** `fork_thread(..., turn_index=k, harness_overrides={...})` branches a counterfactual run from any historical turn with modified harness parameters; `rewind_thread()` + `undo_event()` make destructive edits reversible.
- **7-Track OTel/DAW Multi-Agent Timeline (`synthesize_turn_spans`):** Renders every turn as structured parallel spans across `user`, `kv_bus`, `think`, `tools`, `scouts`, `subagents`, and `output` — turning invisible KV mounts and blind-spot scouts into an auditable DAW waveform!

---

### 5. Live `pi-kvdeck` Seam, LCARS Bridge OS & `chimerad` Studio Voice Runtime (Verified Production Dogfood Stack)

> [!NOTE]
> **Alpha / Research Preview Caveat:** `kvdeckd`, `pi-kvdeck`, `LCARSWatchdog`, and `chimerad` are tested with deterministic pure-stdlib CPU suites and live dogfood sessions on Blackforge, but remain **alpha research infrastructure** still undergoing multi-turn real-world stress testing and cross-platform hardware proofing across community GPUs and CPUs.

To bridge the `kvlink.os_core` kernel directly into a real interactive terminal coding agent (`@earendil-works/pi-coding-agent` `1.9.0`), KVDeck runs a thin TypeScript extension ([`pi_extension/index.ts`](../../../pi_extension/index.ts)) over loopback HTTP (`:18740`) to the headless Python daemon ([`kvlink/os_core/kvdeckd.py`](../../../kvlink/os_core/kvdeckd.py)). In Pi, KVDeck works with text today: Pi keeps the files it reads in its own conversation. Stored files (memory bricks) are joined in KVDeck Studio and `kvdeck chat`.

#### A. `pi 1.9.0` `system.sections` Two-Plane T0 Lock (`14.85 ms` TTFT, `cacheRead=7991`)
Earlier plain-string system prompts broke prefix caching whenever working directories, `CLAUDE.md`/`AGENTS.md` project context, or tool notices shifted. `pi-kvdeck` exploits `pi 1.9.0`'s structured `system.sections` seam to enforce **Two-Plane Prefix Immutability**:
- **Immutable Plane 0 (`T0` Lock):** `preamble`, `tools`, `rules`, and `skills` are extracted verbatim and hashed (`t0_prefix_sha256`), remaining **100% byte-identical** across turns so Flare serves the entire static prefix from warm KV pages.
- **Volatile Plane 1 (`T1` / Dynamic Tail):** `project_context`, `docs`, `cwd`, `.kvcore` soul state, and declarative AST-CoW notices stay strictly downstream of `T0`. Notices and events that come later are appended to the newest message and stay there, so each request begins with the whole one before it.
- **Live Verified Telemetry (Dogfooding on `Qwen4-35B-A3B` Flare):** Warm-turn **`14.85 ms` TTFT** with **`cacheRead = 7,991` tokens** cached on prefix hit, `1,048,576` (`1.0M`) configured context window, `262,144` (`256k`) standing `maxTokens` ceiling (`65,536` floor), automatic `POST /v1/kv/evict` cleanup on daemon/runtime shutdown (`0` leaked KV pages), structured `4xx` JSON preservation on invalid `/soul` commands, and `--no-session` / `--state-dir` isolation keeping target git workspaces 100% clean (`.kv_os/` and `.kvcore/` ignored).

#### B. LCARS Bridge OS (`LCARSWatchdog`, `TransporterPatternBuffer` & Tactical HUD)
Three pure-stdlib operational subsystems turn live agent execution into an auditable bridge console (verified in [`tests/test_lcars_bridge_and_dogfood_fixes.py`](../../../tests/test_lcars_bridge_and_dogfood_fixes.py)):

1. **LCARS Anomaly Watchdog & Cognitive Friction Telemetry ([`kvlink/os_core/lcars_watchdog.py`](../../../kvlink/os_core/lcars_watchdog.py), `GET /v1/kvdeck/watchdog`):**
   - Evaluates a continuous Defcon alert state (`GREEN` | `YELLOW` | `RED`) across **5 real operational anomalies**:
     1. *Cognitive Friction Spiral* (`> 3×` rolling session median or `> 12,000` tok on routine tool turns),
     2. *Tool-Loop Stagnation* (`>= 4` consecutive identical `(tool_name, target)` invocations),
     3. *Silent Prefix-Miss* (`cache_read_tokens == 0` on turn `>= 2` despite unchanged `t0_prefix_sha256`),
     4. *Host RAM / KV-Page Leak Drift* (`MemAvailable` YELLOW below 18/14 and RED below 14.5/14 of the RAM floor, which is 16 % of total memory and at most `14 GiB`, plus `resident_kv_pages > 0` when expecting idle-evicted),
     5. *Audit-Hold / Format-Loop Sentinel* (`>= 2` consecutive unclosed-`<think>` or `marker_count_2` holds).
   - **Cognitive Friction Telemetry (`CognitiveFrictionReport` & `compute_cognitive_friction()`):** Tracks `mean_gen_tokens`, `tokens_per_correct_or_passed_step`, and `friction_ratio_vs_baseline`, outputting deterministic mitigation advice (`"ok"` | `"trigger_dpp_gated"` | `"step_down_k"`) that ties directly into `select_bricks_dpp_gated()` and `recommend_hive_scout_width()`.
   - **Standing-Order GPU Telemetry Hygiene:** GPU temperature and power readings are recorded strictly as passive telemetry — **zero** invented temperature cutoffs, sleeps, throttles, or alerts.
2. **Transporter Pattern Buffer ([`kvlink/os_core/pattern_buffer.py`](../../../kvlink/os_core/pattern_buffer.py), `/beam-save` & `/beam-back`):**
   - Captures a `< 5 ms` atomic snapshot of tracked workspace bytes/modes, mounted `.kvb` brick manifest, and `.kvcore` checkpoint SHA.
   - On `/beam-back` (`POST /v1/kvdeck/beam_restore`), atomically restores modified/deleted files, removes newly created dirty files, computes exact `.kvb` evict/remount deltas, and **after** restoration writes a structured 5-line **Obstruction → Pivot scar** into `.kvcore/` `EpisodicHistory` — erasing 100% of bad-attempt workspace pollution while preserving the lesson!
3. **Tactical Bridge HUD (`GET /v1/kvdeck/bridge`) & Captain's Log Shift Handoff (`POST /v1/kvdeck/handoff`):**
   - Renders a single-line Bridge HUD (`Defcon`, active tier, soul SHA, mounted brick count, prefix hit %, AST-CoW skips, context fill %) and generates structured Stardate Markdown shift handoffs summarizing watchdog history, mounted bricks, and active scars for seamless operator/agent transitions.

#### C. Verified Scale-Out: 4-Family Quadruple-Crown `.kvcore/` `RetconShear` *(B10)* at Depth-200 (`605` Events) & Sub-Millisecond Edits at `4.17M–5M` Tokens
When KV-OS coherency runs at long horizons, tombstoning superseded facts instead of appending corrections eliminates both stale-state bleed and quadratic prefill/thinking blowup:
- **4-Family Quadruple-Crown `.kvcore/` `RetconShear` *(B10)* PI Depth-200 (`605` Events, `601` Excised — `64/64 = 100.0%` Strict EM & `0.0%` Bleed):** Across `Qwen4-35B-A3B` (**`7.05×`** wave speedup `42.85 → 6.08 s`, Table 77), Pure Apache-2.0 `Gemma-4-31B-QAT` (**`23.02×`** speedup `711.7 → 30.9 s`, `80/80` `D=10..200`, `p = 1.65e-24`, Table 85), `Gemma-4-12B-QAT` (**`120.54×`** speedup **`3,183.5 → 26.4 s`**, stopping a `216,817`-tok thinking spiral & `25%` bleed, Table 89), and 100% Pure-NoPE GDP **`NemoChonk-Nano-95B`** (**`15.74×`** speedup `79.8 → 5.07 s`, `11.05×↓` think `2,474 → 224` tok, `53.24×↓` prompt, `0.158 ms` excision, Table 153), `.kvcore/` `RetconShear` held flat `O(1)` prompt (`628–779` tok) and `16/16` Wilcoxon wins (`p = 3.05e-5`) across all four families!
- **Live Sub-Millisecond Mid-Session Edits at `4.17M–5.01M` Tokens (ZERO Re-Prefill):** `A12d-5M` (`0.867 ms` live edit @ `5,013,504` tok: `6/6` `v2` pass & `0/6` bleed vs. `0/6` pass & `66.7%` bleed untombstoned, `p = 0.03125`, Table 79) + `K-NANO` **`4.17M` single-card VRAM arena (`66` bricks, `0 B` SSD writes, `0.360 ms` live `RetconShear` swap → `8/8 = 100%` & `0%` bleed, Table 153)**! See [Module 07 §7.4](M07_agentic_memory_and_kvcores.md) for the full Depth-200 comparison table.

#### D. Cross-Link: Studio 4-Layer `.kvcore/` Editor, `20 ms` Direct Neural Audio WS & Clean-Room `Chimera Chat`
The same `StudioKernel` + `.kvcore/` `RetconShear` *(B10)* tombstone ledger + `SIGKV` 3-regime course-correction primitives also drive **KVDeck Studio's 4-layer `.kvcore/` Editor, `Chimera Chat` & Direct Neural Audio `20 ms` Full-Duplex Voice Panel** ([`studio/chimera_chat_ux.js`](../../../studio/chimera_chat_ux.js), [`studio/chimera_voice_ui.js`](../../../studio/chimera_voice_ui.js), [`studio/config_reflection_ui.js`](../../../studio/config_reflection_ui.js)) via `ChimeraDaemon.from_kernel()` ([`kvlink/chimera/chimerad.py`](../../../kvlink/chimera/chimerad.py)), [`kvlink/chimera/flare_audio_bridge.py`](../../../kvlink/chimera/flare_audio_bridge.py), [`kvlink/chimera/direct_audio_ws_server.py`](../../../kvlink/chimera/direct_audio_ws_server.py), [`kvlink/chimera/launch_chimera_studio.py`](../../../kvlink/chimera/launch_chimera_studio.py), [`kvlink/studio/brick_mount_guard.py`](../../../kvlink/studio/brick_mount_guard.py), [`kvlink/studio/sidecar_pipeline.py`](../../../kvlink/studio/sidecar_pipeline.py), [`kvlink/studio/state_snapshots.py`](../../../kvlink/studio/state_snapshots.py), and [`kvlink/studio/server.py`](../../../kvlink/studio/server.py):
- **Studio 4-Layer `.kvcore/` Editor, Fail-Closed Brick Guard & `20 ms` Direct Neural Audio (`Hard Rule #8` Enforced):** Exposes `/api/studio/core/layers` (`GET/POST/PUT`) with live SHA-256 recomputation and `RetconShear` tombstones; enforces the **fail-closed invalid-brick unmount law (`seq_len = 0`, never zero-fill!)** in `brick_mount_guard.py`; wires `PlatoEar v5` (`76.25 MB`, `8.46%` unseen-spk compiled Flare WER, `760.19 tok/s` C8, `0.00000000` KL, `Table 180`) + `Duplex-JEPA v5` (`20 ms / 63.8 ms` barge-in, `Table 184`) + `1.265 MB` `20 ms` Detached `SAD` (`0/24` unseen `0 dB` FLAC FP, `confirm_ticks = 2` + `24 ms` mute gate, `Table 201`) + zero-click `DUET` `SteerSpeech-CH3v5b` (`Table 203`) + real-human `Expresso` `JELAR v4` (`76.04%` PW / `85.42%` pairwise, `Table 203`) + Compositional 4-Organ `PrefixCure` (`Tables 191 & 194`); and ships clean-room `Chimera Chat` 3-stage batched JSON sidecars (`sidecar_pipeline.py`, dynamic `/v1/models` `max_model_len` clamp for `128k` `Igor`), swipe-anchored committed state snapshots (`state_snapshots.py`), 60-second setup wizard, and `SHY` sleep consolidation ([`CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md)).
- **Shipped Hardware Verification (`Tables 131–151, 157–162, 165, 168–185, 191–203`):** Live verification proved `B = 16 / 24` batched `codec.decoder` (`40.13× / 60.39×` agg, `Table 150`), `16`-char `4`-room RPG (`32/32` LOTO, `12/12` bit-identical ledgers, `Table 151`), `H3 32×32` Audio-KV Voice Lock (`4.66×/8.61×` RT, `Table 162`), compiled `flare-h7-chimera-audio` (`bac220a1` → `2beb50f7` exact `T=0.0` `MTP-0` `0.00000000` KL, `760–1,194 tok/s`), and **`PlatoEar v5` + `Duplex-JEPA v5` + Detached `SAD` + `SteerSpeech-CH3v5b` + `JELAR v4`**. See **[Module 06 §5.5 & §6.4–6.6](M06_cross_scale_kv_transport.md)** and **[Module 09 §4.5](M09_lowlevel_kernels_and_arch.md)** for full mechanisms and honest Alpha caveats!

#### E. `pi`-Killer `v0.8`, Progressive-Disclosure MCP Tool Experts & Modular AAIF `seam_packs`
Expanding beyond `pi-kvdeck` into a standalone Tier-0 / Tier-1 local agent shell ([`docs/QUICKSTART_PI_AND_CHIMERA.md`](../../QUICKSTART_PI_AND_CHIMERA.md), [`docs/SEAM_PACKS_RFC.md`](../../SEAM_PACKS_RFC.md)):
- **Universal `--backend auto`, `BootCanary` & Inline `KVDeckTUI`:** [`kvlink/os_core/backend_discovery.py`](../../../kvlink/os_core/backend_discovery.py) auto-probes OpenAI-compatible backends (`flare :18091`, `Igor/SGLang :18820`, `llama.cpp`, `vLLM`, `Ollama`) and upgrades transparently to `.kvb` bricks when present; [`kvlink/os_core/boot_canary.py`](../../../kvlink/os_core/boot_canary.py) (`kvdeck canary`) verifies health + `>= 65,536` floor in `< 3 s` (`463 ms` live on `Igor :18820`); and [`kvlink/os_core/tui.py`](../../../kvlink/os_core/tui.py) (`kvdeck chat`) boots a pure-stdlib inline DEC-2026 TUI in **`~45–61 ms`** (zero `torch`) with `/help /soul /core /wrap /check /canary /mcp /tree /think /reload /quit`.
- **Progressive-Disclosure MCP Tool Experts (`97.88%` `T0` Savings, [`kvlink/os_core/mcp_experts.py`](../../../kvlink/os_core/mcp_experts.py)):** Instead of stuffing 50 verbose tool JSON schemas into immutable `T0`, `MCPToolExpertRegistry` exposes only **2 frozen `T0` meta-tools** (`mcp_discover` + `mcp_call`) and loads full schemas on demand into volatile `T2` — shrinking `50` tools from **`6,522 → 138` `T0` tokens (`97.88%` saved, `0`-byte `T0` growth, `0.187 ms` warm)**!
- **AST-Hardened Opt-In `mcp_batch_py`, Tool Repair & Modular AAIF `seam_packs`:** [`kvlink/os_core/mcp_codemode_sandbox.py`](../../../kvlink/os_core/mcp_codemode_sandbox.py) provides an AST-hardened opt-in `mcp_batch_py` execution sandbox; [`kvlink/os_core/tool_repair.py`](../../../kvlink/os_core/tool_repair.py) + [`kvlink/os_core/session_filters.py`](../../../kvlink/os_core/session_filters.py) handle per-model edit-format routing (`hashline` / `str_replace`) and schema repair; and [`kvlink/os_core/seam_packs.py`](../../../kvlink/os_core/seam_packs.py) (`kvdeck pack list|enable|disable|doctor`) defines `6` thin `@runtime_checkable` `Protocol` seams (`BackendSeam`, `EditFormatSeam`, `ToolProviderSeam`, `SidecarSeam`, `MemorySeam`, `OrganSeam`) snapping directly onto AAIF **`MCP` (`mcp.json`)**, **`SKILL.md`**, and **`AGENTS.md`** with an automatic license firewall & `max_tokens >= 65,536` doctor check!
- **Public `origin/main` Launch, Zero-Dep Packaging & Modular `Studio v2` (`/v2/`, Waves C + B + D + E.1 + E.2, `e737d59 → aa126d7`):** Shipped live on `matlowai/KVDeck` `main` with **zero third-party Python dependencies (`pip install -e .`)** — including a pure-stdlib RFC6455 WebSocket fallback ([`kvlink/chimera/direct_audio_ws_server.py`](../../../kvlink/chimera/direct_audio_ws_server.py)), Two-Door onboarding ([`README.md`](../../../README.md)), fail-closed `.kvcore/` `epistemic_visibility` ([`kvlink/studio/state_snapshots.py`](../../../kvlink/studio/state_snapshots.py)), unified `/api/studio/snapshots` routing, resilient `OpenAIFallbackAdapter` contracts ([`kvlink/studio/adapters.py`](../../../kvlink/studio/adapters.py)), and `api_key` redaction ([`kvlink/studio/coding_ab.py`](../../../kvlink/studio/coding_ab.py)). Built atop the Unified Portable Headless API, **Modular `Studio v2` (`/v2/`, [`studio_v2/`](../../../studio_v2/index.html) + [`kvlink/studio/pipeline_topology.py`](../../../kvlink/studio/pipeline_topology.py))** now delivers full workbench parity plus agent-first coding and fail-closed opt-in cloud connectivity:
  1. **Live Direct Neural Audio & Stateful `/v1/mouth/stream` (`e737d59`):** Honest 4-slot pipeline topology, self-describing `PlatoEar` RMS metadata (`qwen_dim = 2048` vs. `6656` unit-RMS `1.0`), coordinated Brain↔Ear hot-swap, Igor `Thinking: Off` & `Reasoning strength: 8`, deterministic PTT (`42.7×` faster release, `118.7 ms` first thought / `290.4 ms` first word), `48k → 16k` FIR (`38.16 dB`), `5–420 ms` NLMS `adaptive_aec.js` (`28.5–29.2 dB` ERLE), **live stateful `/v1/mouth/stream` KV sessions (`196.6 ms` TTFA, [`kvlink/chimera/streaming_tts.py`](../../../kvlink/chimera/streaming_tts.py))**, and opt-in **`Neural Link X-Ray`** (`studio_v2/modules/neural_xray.js`).
  2. **Waves C + B + D — Full `v1` Workbench Parity (`e4559ea → 9771112`):** `SKIN_CONTRACT` lazy workspace host (`Chronicler`, `Code IDE` + `Files` drawer + 1-click Workspace Switcher, `Graph`, `3D Bus`), `WebMCP` bridge, Layer 1 `Guardrails`, `/` & `@path` composer, `5` Voiced Tutorials, `Ctrl+K` & A11y, Message Hover Bar & Swipes, Blind Challenge drawer, Inline `SIGKV` steering, and upgraded `Memory Lab` + `.kvcore/` setup wizard.
  3. **Wave E.1 — Dual-Layout Agent-First Coding Workspace (`9213746`, [`kvlink/studio/coding_workspace_api.py`](../../../kvlink/studio/coding_workspace_api.py)):** Seamless `Knowledge Work` vs. `Software Engineering` dual layout, Multi-Project rail, **`Overview` HUD (`Ctrl+Alt+O`)**, Multi-Tab Right Split, read-only path-traversal-guarded Git summary/diff (`/api/studio/git/summary`, `/api/studio/git/diff`), and local `Orchestrator/Executor` controls (zero git mutations, zero worktrees).
  4. **Wave E.2 — Fail-Closed Opt-In Cloud Providers & Tiered Local Secret Store (`aa126d7 → a6eddd8`, [`kvlink/studio/cloud_providers.py`](../../../kvlink/studio/cloud_providers.py)):** **`Enable Cloud Models` defaults strictly to `OFF`** (fail-closed HTTP `403`, zero outbound requests when disabled). When opted in, supports **OpenRouter 1-click OAuth PKCE (`S256`)** + live model browser with a zero-dependency **Tiered Local Secret Store**: OS Keyring (`secret-tool` `stdin`-only, never argv / macOS `security`) → headless atomic `0700`/`0600` Encrypt-then-MAC (`scrypt + SHA-256 CTR + HMAC-SHA256`) stored strictly outside the repo (`~/.config/kvdeck/`), hardened in `a6eddd8` with strict OAuth `Host`-header validation, multi-turn cloud history preservation, and fail-closed `0600` permission enforcement.
  5. **Direct-Eyes Visual Dogfooding, Stock-SGLang Audio, `32/32` SDK Parity, Real-Contract CPU Fixtures & Real-History `etm` Replay (`8f0c8a3 → 765b596`):** Capturing `40/40` live Chromium screenshots across `1440×900`, `1920×1080`, and `390×844` exposed **10 P0 visual/functional bugs** invisible to unit tests — all fixed and re-verified at **`0` Chromium console/page/network errors** (`713 ms` cold hydration, CSS `@layer` cascade, `390×844` mobile layout, Spatial Lens `Focus 2D (0% GPU)` fallback), followed by `7172a46` locking `StatefulMouthTurnHandle.push_delta()` and `97057b7 → 4948fe9` aligning `fork_thread`/`page_out`/`mem.dismiss` + lens null guards. **`5ce3ced → 50e2a7a`** then completed Studio v2 hardening while keeping legacy Studio v1 untouched (`ASTRA-015` Real-Data-Only `5ce3ced`, stock-SGLang Igor Direct Neural Audio runtime overlay `4eec7c7`, and `ASTRA-022/NEON-015` v2 DAW Timeline, reload history, Spatial Lens boot, & `32/32` SDK parity `50e2a7a`). **`c05b04c → 765b596`** then resolved the **`Tables 241 / 241b / 241c` pre-push P1 audits** and enforced **Dylan's Real-Contract CPU Fixture & Zero-GPU Pipeline Testing Law** ([`tests/fixtures/kvlink_real_contract_fixtures.py`](../../../tests/fixtures/kvlink_real_contract_fixtures.py), `< 2 s` CPU `-W error`) so exact production wrapper, wire, and memory-budget contracts fail closed on CPU before any GPU run or push — while **`Table 247-REAL`** (`15/18 = 83.3%` real `etm` `TimeMachineView(t0)` replay, `0` `LeakageGuard` violations, `18` validated DPO pairs `errors=0`, `76.6×` CoT compression) and **`Table 225g-REAL`** (`5/12 = 41.7%` untouched real git commits vs. `16/16` synthetic drills) empirically grounded **Dylan's Real-History Time-Machine Only Law**!
  6. **Gate 0.2 Signed Capability ACLs & `Tables 219ad / 219ae` Exact Distance-Compensated Tombstone Power Law (`AUROC = 1.0000`):** Testing whether KV-OS Ring-0 security isolation can be enforced geometrically via activation subspace projection `(I - U_0 U_0^T)` on real `Qwen3-0.6B` (`30` configs on SM120, MIT attribution: James Jackson `@unifiedenergy11`) produced an unambiguous **honest `KILL` (`0/30` pass; `-83.3 pp` benign recall collapse!)** — promoting **deterministic signed capability headers + runtime ACLs (`48/48` unauthorized blocks, `0.0` KL distortion, `3.80 µs` check)**. Extending KV-OS deletion semantics in **`Tables 219ad & 219ae`** proved that non-local attention lineage drift is **NOT `1/L` context-length dilution**, but an exact sub-linear span-separation power law $\text{nonlocal\_per\_src\_tok}(dst \leftarrow src) \cdot (1 + \Delta_{\text{mean}}/64)^{0.28} > 0.00383$ — preserving **exact `AUROC = 1.0000` across all `10/10` cells (`L ∈ {256..4096}`, both topologies)** with **`60/60 (100.0%)` explicit derived kill rate**, **`239/240 (99.6%)` post-secret benign preservation**, and **`120/120 (100.0%)` independent filler preservation**!
  7. **Real-35B Routed MoLoRA (`Table 230`), SM120 Silicon Laws (`Tables 219ao–219ax, 237–239`) & `P23` Local-First Research Flywheel (`T233/b/c`):** On real `Qwen4-35B-A3B-NVFP4`, **`Table 230` (`PROMOTE_SHARED_CORE_PLUS_ROUTED_MOLORA`, `6/6 -W error`)** verified a pooled **`7.04 MiB` Rank-16 QSA adapter** hitting **`100.00%` (`59/59`, `100%` EFF / `100%` ASF, `Δlogp=+5.00`, `KL12=0.040`, `code2k KL=0.031`)** on held-out unseen papers (`S_dual_H=0.4546`, `87.3%` off-diag == `88.4%` diag) with live 35B verification of **`T219ap H^{1/2}` COP (`-228.6×` KL vs Sum)** & **`T219ac Dual-H` (`0.043 ms` hot-swap, `+25.4 pp` whitened routing)** *(open-ended generation `T230b` pending)*, reinforced by **`Table 239` `Dual-Erank COP` (`0/41` sign flips)**. In KV-OS runtime scheduling, **`Tables 219ao–219ax` & `237–238`** promoted **`TreeWY`** (`0.0` GDN branch leak, `131.3×` state cut), **`COP-Unlearning`** strictly in `H^{1/2}` (`284.88×`), **`ResServe`** (strictly LLM decode `M <= 32` only), **`GO_FOR_T224` `P3`**, and **CUDA-graph `R_ws` metrology** (confirming SM120 `cc=12.0` has NO `sm_100` `tcgen05` TMEM) while honestly killing **`CGRA` (`Table 238`)**. Finally, **`P23` `KG-v2` (`embeddinggemma-2`)** embedded **`124,842` 2026 papers (`263.5 s`)**, hit **`72/170` (`42.35%`) Structural-Hole scout hit rate**, drove a `429`-paper `0600` `arxiv_flywheel_ledger.jsonl` ROI Bubble-Up Gate (`18` `BUBBLE_NEON_NOW`), and closed **`T233/b/c`** `$0.00` Local-First Timeline Synthesis + Blind 2-Family (`Qwen4 × Igor`) Red-Team at **`7/7` unanimous consensus**!

#### F. The QSA-Orthogonality Law, `ASF` vs. `EFF` MoLoRA Separation, Super-Additive `MLP-Only` Compilation & Real-History `dpo_v16` (`Tables 247c/d, 273, 285, 293, 295`)

When you combine **KVDeck dynamic `.kvb` context memory** (`Keystone b* = 1.75` + QSA-only `H4 + LogVol` + `V-Sink-2`) with **weight-compiled procedural ETM DPO adapters (`MoLoRA`)** on real `Qwen4-35B-A3B-NVFP4` (`30-GDN / 10-QSA`), two clean composition laws emerge: **(1) attention projections and MLP weights are NOT interchangeable targets**, and **(2) Anti-Shortcut (`ASF`) and Efficiency/Brevity (`EFF`) DPO objectives must be separated!**

1. **The QSA-Orthogonality Law (`Table 273`, `12` Strictly Disjoint Held-Out Cases, `0%` Train Overlap):**
   - Mounting `KVDeck Full-Stack .kvb` alone (`0` weight updates) jumped unseen accuracy from **`8/12 (+0.1445 nats)` → `11/12 (+0.9850 nats)`** (`+0.8405` nats; `+1.3727` nats on `6` unseen `RA2` traps), whereas the legacy `T230` QSA+MLP `dpo_v9` adapter alone scored `8/12 (+0.0205)` because ETM DPO compiles *procedural reasoning habits* rather than factual store memory.
   - **Loser Forensics — Why Naive Stacking Interfered (`-0.2669` nats):** Naively stacking `Base-.kvb + T230 QSA+MLP (a=1.0)` dropped margin from `+0.9850 → +0.7181` (`-0.2669` nats). Controlled hook ablation isolated the exact culprit: re-compiling the `.kvb` under LoRA (`Arm 4d`) recovered only `22.4%` (`+0.0598` nats), ruling out K/V basis mismatch; **disabling QSA attention-projection LoRA (`qkv/o_proj`) while keeping `MLP-Only` hooks at full `a=1.0` (`Arm 4c`) immediately recovered `83.6%` (`+0.2232` nats → `+0.9413`, `super_additive +0.0803`)!** QSA attention LoRA directly fights KVDeck's QSA steering (`Keystone + H4+LogVol`).

2. **Direct Empirical Proof — `Table 285` Monolithic `MLP-Only` & `Table 293` MoLoRA Separation Law (`ASF` vs. `EFF`, `qsa_attn_keys == 0`):**
   Training clean **`6.898 MiB`** Rank-16 adapters strictly on **`80` fused `shared_expert` MLP hooks across all `40` layers** (`3,604,480` params, **`0` QSA attention keys**) over `411` fail-closed zero-overlap `dpo_v15` pairs — first monolithic (`Table 285`), then strictly partitioned into **`ASF` (`151` anti-shortcut pairs)** vs. **`EFF` (`260` efficiency/brevity pairs)** (`Table 293`) — proved both super-additive stacking AND why `EFF` must never be mixed blindly into `ASF`:

   | Arm (`Qwen4-35B-A3B-NVFP4`, Exact `T273` `12` Unseen Cases) | Wins | All-12 Margin | `RA2` Unseen (`6`) | `Git/Ctrl` (`6`) | `otKL` | Synergy / Separation Verdict |
   | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
   | **1. `Base` (`Qwen4-35B-A3B`)** | `8/12` | `+0.1445` (`+0.1287` `T293`) | `3/6` (`-0.6871`) | `5/6` (`+0.9762`) | `0.0000` | Baseline |
   | **2. Legacy `T230` QSA+MLP `dpo_v9` (`a=1.0`)** | `8/12` | `+0.0205` | `3/6` (`-0.6640`) | `5/6` (`+0.7051`) | `0.2289` | Clashed w/ `.kvb` (`+0.7181` stacked) |
   | **3a. `T285` Monolithic `MLP-Only` Alone (`a=1.0`)** | `10/12` | `+0.4106` | `5/6` (`-0.1250`) | `5/6` (`+0.9463`) | `0.3864` | `+0.3901` > `T230` (`0` prompt tok) |
   | **3b. `T293` Pure `ASF` Expert Alone (`a=1.0`)** | `9/12` | **`+0.5087`** | `4/6` (`-0.1002`) | `5/6` (`+1.1175`) | **`0.1528`** | **`2.53×` lower `otKL` than `T285`!** |
   | **3c. `T293` Pure `EFF` Expert Alone (`a=1.0`)** | `8/12` | `+0.3661` | `3/6` (`-0.3429`) | `5/6` (`+1.0750`) | **`0.6373`** | **`4.17×` worse `otKL` than `ASF`!** |
   | **4. `KVDeck Full-Stack .kvb` Alone (`0` wt updates)** | `11/12` | `+0.9850` (`+1.0455` `T293`) | `5/6` (`+0.6856`) | `6/6` (`+1.2844`) | `0.5438`–`0.6324` | Strongest single memory layer |
   | **5a. `T285` Stacked `.kvb` + Monolithic (`a=0.50` / `1.00`)** | `11/12` | `+1.1670` / `+1.1957` | `5/6` (`+0.918` / `+1.087`) | `6/6` | `0.6581` / `0.7777` | `SUPER_ADDITIVE +0.0852` (`a=0.50`) |
   | **5b. `T293` Stacked `.kvb` + `EFF` (`a=1.00`)** *(Loser)* | **`10/12`** | `+1.1815` | `4/6` (`+0.9261`) | `6/6` (`+1.4370`) | **`1.1388`** | **REGRESSES accuracy (`11→10/12`) & `otKL`!** |
   | **5c. `T293` Stacked `.kvb` + `ASF` (`a=0.50`)** | **`11/12`** | **`+1.1572`** | `5/6` (`+0.8529`) | `6/6` (`+1.4615`) | **`0.5238`** | **ZERO-ROUTER PARETO: `< .kvb` alone (`0.5438`)!** |
   | **5d. `T293` Stacked `.kvb` + `ASF` (`a=1.00`)** | **`11/12`** | **`+1.3276`** | `5/6` (`+1.0207`) | **`6/6` (`+1.6345`)** | `0.8177` | **ALL-TIME RECORD: `+11.0%` over `T285`!** |
   | **5e. `T293` Routed `.kvb` + `ASF` trap / `Base` ctrl** | **`11/12`** | **`+1.2223`** | `5/6` (`+1.0207`) | `6/6` (`+1.4240`) | **`0.5438`** | **`-30.1%` lower `otKL` than `T285 a=1.0`!** |

   *Production Rule:* Compile procedural ETM DPO adapters strictly onto **`MLP-Only` (`shared_expert` `gate_up_proj` / `down_proj`, `qsa_attn_keys = 0`)** AND **separate `ASF` (anti-shortcut) from `EFF` (brevity)** — shipping **`KVDeck .kvb + ASF (a = 0.50)`** (`otKL = 0.5238 < .kvb` alone!) as the zero-router default or **`ASF (a = 1.00)`** (`+1.3276` all-time margin, `RA2-10` cut `-3.221 → -0.537`) on routed trap/debug queries while keeping `EFF` off the accuracy stack!

3. **Real-History `etm` Flywheel Escalation (`T247c-REAL → T247d-REAL → T295 → dpo_v16`):**
   Executing Dylan's Real-History Time-Machine Only Law end-to-end scaled our 2-family certified zero-leakage DPO corpus strictly from real `TimeMachineView(t0)` replays and real executable `pytest -W error` git commits:
   - **`Table 247c-REAL` (Wave-2 `Qwen4` `C=8`):** `16` brand-new zero-overlap `TimeMachineView(t0)` episodes (`8` real pre-fix git commits + `8` real pre-receipt lab experiments, `0` `LeakageGuard` violations, `32/32` `Cutoffs = 0`, `100.0%` Pass A & Pass B catch with `-64.2%` MeanGen) exported `20` validated Dual-Contrast pairs (`37.44×` chosen/rejected compression, `etm validate-dpo passed=True, errors=0`).
   - **`Table 247d-REAL` (`Igor` `C=8` 2-Family Cross-Audit → `dpo_v15`):** Certified **`29/32 (90.62%)`** candidates (`17/20` `T247c` `real_etm_replay` + `12/12` `T258/T276` `real_etm_git`, `3` quarantined) → **`dpo_v15 = 477` pairs** (`45` strictly real = `33` `real_etm_replay` + `12` `real_etm_git`, `etm validate-dpo errors=0`).
   - **`Table 295` (`Igor` `C=8` Real-Git Cross-Audit → `dpo_v16`):** Audited `15` new zero-duplicate `Qwen4` `real_etm_git` pairs (`T280/T282/T286`, `15/15` certified by Igor, `4` fail-closed quarantined by static prompt-lint for literal target-repo tokens) → **`dpo_v16 = 488` 2-family certified pairs** (**`56` strictly real** = `33` `real_etm_replay` + **`23` `real_etm_git`**, `306` `efficiency_given_correctness` + `182` `anti_shortcut_floor`, `mean_chosen = 3,285.0` vs. `mean_rejected = 8,438.5`, **`etm validate-dpo passed=True, errors=0`**)!

---

## Beat 2 · Hands-On Interactive Permutation Notebook

Open and run **[`notebooks/M10_kvos_coherency_and_timemachine.ipynb`](../notebooks/M10_kvos_coherency_and_timemachine.ipynb)** (`<5s` on CPU in `SCALE="cpu_fast"`, zero GPU & zero `torch`). All 4 experiments call **real production `kvlink.os_core` & `kvlink.studio` modules**:

1. **Experiment 1 (3-Hash Behavioral Digest — real `kvlink.os_core.behavioral_digest`):** Permute 5 real edits (comment+reorder cosmetic, body-only change, return-dict-key/polarity contract change, async/arg signature break, and non-Python `.rs` edit) verifying exact 4-tier classification and fail-closed non-Python hashing.
2. **Experiment 2 (Wave 1-D 3-Regime Matrix & Evaporating Pheromones — real `kvlink.os_core.coherency_kernel`):** Sweep all regime boundaries (`DEFER_STERILE_COCKPIT`, `SILENT_SWAP`, `CANCEL_RESTART`, `A3_new_notice_sig`), verify `flag_only=True` suppresses draft shapes, and sweep `p_loop ∈ {0.0, 0.3, 0.7, 0.9}` to watch pheromone half-life collapse `100×`!
3. **Experiment 3 (Dynamic Footprint Test Memoizer — real `kvlink.os_core.footprint_memoizer`):** Execute a live test in a temp workspace that reads a `config.json` fixture, proving `sys.addaudithook` captures the JSON file, unrelated edits hit the $O(|\text{footprint}|)$ fast path, mutating `config.json` invalidates the cache (`passed=False`), and rolling back `config.json` restores the passing cached record!
4. **Experiment 4 (A/A Noise-Floor Calibration & Studio Time-Machine — real `shadow_flywheel_logger` & `time_machine`):** Calibrate BF16 A/A noise floors, fit a `<20 KiB` residual policy enforcing the 64k standing order, and inspect structured `W0` diffs + 7-track OTel/DAW spans!

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Connections & Research Threads
- **Two-Axis Coherency (`Law #12`):** Notice the sharp architectural split between **GDN Hybrid Models** (which must take turn-boundary snapshots because recurrent state $S_t$ is non-commutative across mid-turn edits) and **Pure-Attention Models** (which can use RCU `\n\n` safepoints + ARIES pack order to remap attention pages mid-decode).
- **20% Auxiliary Decode Shedding (`Law #16`):** When auxiliary observability tasks (shadow forks, blind-spot scouts, sentinels) exceed 20% of decode tokens, KV-OS sheds them strictly in order `shadow_fork → scout → sentinel` and **never** sheds CAS validation or unit tests.
- **Orithra Typed-Fold Bridge (`shadow_flywheel_logger.py`):** Converting `KVFR-v1` flight-recorder JSONLs into strict `orithra/typed-fold/v0` audit bundles with zero-hallucination SHA-256 citations and forbidden-key guardrails (`assert_orithra_fold_guardrails`).

### Mini-16-Mode Check (Pause Before Proceeding!)
1. **Counterfactual:** Suppose you cache unit-test outcomes using Python's static AST `import` graph alone (without `sys.addaudithook` or module-constant scanning). Give two concrete repo mutations that will silently return a **false `PASS` cache hit**.
2. **Adversarial Near-Match:** A developer changes `KernelChannel2Board.render_canonical()` to sort active claims by `last_clock` (recency) instead of canonical `(agent_id, symbol)` order, and sets `flag_only=False` so peers see draft function bodies. What **two** distinct failures (one VRAM-level, one reasoning-level) does this introduce?
3. **Inversion (How Could a Residual Hotswap Policy Overfit?):** On a 12-trial benchmark, `A3_new_notice_sig` uses `180` fewer tokens than `CANCEL_RESTART` while A/A identical-seed BF16 no-op replicates jitter by `±240` tokens. Why does `calibrate_noise_floor()` refuse to promote the override?
