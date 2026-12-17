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
