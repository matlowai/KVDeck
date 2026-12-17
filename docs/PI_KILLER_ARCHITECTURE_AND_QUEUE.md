# KVDeck CLI ("Pi-Killer") — Runtime Unification Architecture & Execution Queue

> **Status:** **Phases `1 + 2.3 + 2.4 + 2.5 + 2.6 + 3a` + Sprint U1 + `pi-kvdeck` Seam (`kvdeckd` + `pi_extension/`) LANDED & VERIFIED (`2026-12-17`)** — All 7 `os_core/` ↔ `studio/` gaps closed, Sprint U1 (`steer`/`follow_up`/`abort`, streaming bash, `-p`/`--mode json|rpc`, `AGENTS.md`/`SKILL.md`/templates, native Anthropic/Gemini adapters + `/model` hot-swap) landed, and the `pi 1.9.0` thin-skin seam (`kvlink/os_core/kvdeckd.py` + `pi_extension/`) verified against the real installed `pi 1.9.0` CLI (`kvdeck-flare/qwen4-35b-a3b`, `262.1K` context & output). Only Phase `3.2` (live `KVDeck CLI` vs `pi` A/B) and Phase `3.3` (Study Protocol B completion) remain.  
> **Scope:** Fusing `kvlink/os_core/` (KV-OS v2/v3 runtime, session DAG, extensions, 3-hash AST digests, footprint test memoizer, coherency kernel) with `kvlink/studio/` (Seam 1 `AutoRouterV2`, Seam 2 `WorkspaceCoWTracker` + `ContextLifecycleManager`, `.kvcore/` `MemoryCore`, `StudioTimeMachineDB`, `mcp_server.py`) into a single minimalist, daily-driver coding agent CLI that runs seamlessly on **Cloud APIs (Ring 1)**, **Hybrid Local-KV Body + Cloud Oracle (Ring 2)**, and **Native Flare/Helios Local KV (Ring 3)**.

---

## 1. Design Philosophy: Preserving `pi`'s Core Virtues While Adding Two-Plane Memory

`pi` succeeds as a daily-driver coding agent because it rejects framework bloat:
1. **Tiny, Crisp System Prompt (`< 1,000` tokens):** No 20-page tool manuals or brittle multi-persona essays that consume attention and poison prefix caches.
2. **Minimalist 4-Tool Surface (`read`, `write`, `edit`, `bash`) + Optional `consult_oracle`:**
   - The model should focus on *engineering*, not hand-managing KV pages.
   - Memory routing (`AutoRouterV2`), AST-CoW invalidation (`behavioral_digest` + `WorkspaceCoWTracker`), `75%`-fill deliberate wrap (`L3_chrono_ledger` + `Δ_goodies`), and `VRAM ↔ RAM_WARM` LRU offload happen **automatically inside the runtime** behind `read` / `write` / `edit` / `bash`!
   - Optional `consult_oracle(question, include_paths, budget_tokens)` appears **only** when running in `HYBRID` mode (Ring 2), letting a fast local KV body escalate hard architectural/debugging questions with a `41.3×`-compressed `L3 + Δ_goodies` dossier to a frontier cloud model (Claude / GPT / Gemini).
   - Advanced KV inspection/control (`/mount`, `/yoink`, `/tree`, `/fork`, `/switch`, `/core`, `/rewind`, `/challenge`) stays in **operator slash commands** and **opt-in extensions**, never cluttering the default model tool schema.
3. **First-Class Copy-on-Write Session Tree (`session_tree.py` + `workspace_algebra.py`):** Non-destructive `/fork`, `/switch`, `/bookmark`, `/diff-branch`, `/gc` with **zero `git worktree`** (isolated temp `GIT_INDEX_FILE` git-plumbing `WS = (base, δ)`).
4. **Hot-Reloadable, Hackable Extensions (`extensions.py` `/reload`):** Users drop Python hooks (`on_before_tool`, `on_before_write`, `on_before_edit`, `on_before_bash`, custom slash commands, custom tools) in `.kv_os/extensions/` and reload instantaneously.
5. **Snappy Terminal TUI/CLI (`cli.py`):** Instant startup (`0` `torch` import), streaming diff/output rendering, compact status footer (Ring tier, active `.kvcore` Soul & SHA, context fill %, AST-CoW skip rate, `MeanGen / MaxGen / Cutoffs`), and zero-leakage execution grounding (`M11`: explicit `<patch>` / native JSON tool calls + `R4` fallback monotonicity, head+tail pytest output clipping, pre-patch repo test suites over self-authored witnesses, `max_tokens = 262,144` standing default / `65,536` floor on thinking models).

---

## 2. The 3-Ring Portability Architecture (Cloud, Hybrid, Local-KV)

KVDeck's empirical wins do **not** require a local Blackwell GPU to be valuable. Splitting the stack into three concentric rings proves that every user—from a laptop calling Anthropic/OpenAI/Gemini to a dual-RTX-PRO-6000 workstation running Flare H7—gets the maximum possible capability from their backend:

```mermaid
flowchart LR
    subgraph R1["Ring 1 · Backend-Agnostic Core (TEXT_API — OpenAI / Anthropic / Gemini / Any LLM)"]
        direction TB
        C1["4 Core Tools: read / write / edit / bash"]
        C2[".kvcore/ 4-Layer SHA-256 Soul + L3_events"]
        C3["75%-Fill Wrap + Contrastive Δ_goodies + Subagent Harvest"]
        C4["3-Hash AST behavioral_digest + FootprintMemoizedTestRunner"]
        C5["Git-Plumbing WS=(base,δ) + SessionTree + /reload Extensions"]
        C6["Prefix-Cache-Aligned Two-Plane Prompt Compiler"]
    end

    subgraph R2["Ring 2 · Hybrid Local-KV Body + Cloud Oracle (HYBRID)"]
        direction TB
        H1["Local Flare/Qwen4 Body: 0-prefill .kvb Mounts & AST-CoW"]
        H2["Active-KV SWR Distiller: 41.3× Compressed L3 + Δ_goodies Dossier"]
        H3["consult_oracle() -> Cloud Claude / GPT / Gemini"]
    end

    subgraph R3["Ring 3 · Native Local-KV Superpowers (KV_NATIVE — Flare/Helios / Transformers)"]
        direction TB
        K1["KVB3 / KVB2OFFL Bricks + BpeValidPagePadder"]
        K2["SM120 CUDA compose_gdn_ortho (0.62–1.38 ms) + K=8 Super-Scouts"]
        K3["AutoRouterV2 + L1.5 SIGReg IDX_K + RAM_WARM DMA Reload"]
        K4["Zero-Prefill DualCoreSessionRunner + CacheBridge E2E-Bridge"]
    end

    R1 --> R2 --> R3
```

### 3-Ring Capability & Portability Matrix

| Subsystem | Ring 1 (`TEXT_API`: OpenAI / Anthropic / Gemini) | Ring 2 (`HYBRID`: Local-KV Body + Cloud Oracle) | Ring 3 (`KV_NATIVE`: Flare / Helios / Local PyTorch) | Empirical Receipt |
|---|---|---|---|---|
| **4 Core Tools (`read/write/edit/bash`)** | Full support; `read` pins immutable file block into prefix cache | Local body mounts `.kvb` via `read`; oracle receives dossier | Full support; `read` mounts `.kvb` in VRAM (`-92.9%` to `-99.5%` prefill) | `H4`, `lbv2_stage1` |
| **Composable `.kvcore/` (Soul + `L3_events`)** | **100% Native** (pure stdlib JSON/JSONL/SHA-256) | **100% Native** (shared across local body & oracle calls) | **100% Native** + shared read-only `.kvb` world plane | **Protocol A `PASS`** (`+18.75pp` vs `Core_v0`, `+25.78pp` vs Placebo, `Δ_soul +0.606`) |
| **`75%` Wrap + `Δ_goodies` + Subagent Harvest** | **100% Native** (prevents 92% auto-compact rot) | Local body runs `75%` wrap/harvest at `$0` API cost | Full active-KV SWR distillation + incremental `L3` patch | `3-Regime 2→5→10R` (`89.8%` vs `77.7%`, `p=0.0234`) |
| **3-Hash AST-CoW (`behavioral_digest`)** | **100% Native** — skips prefix-cache busting on cosmetic edits! | Local body skips GPU re-extract (`100%` cosmetic skip) | Single-brick CoW refresh (`457–760 ms`), `(K-1)/K` hot | Protocol A `16/16` skip + `16/16` catch; `10R` `48/48` |
| **Dynamic Test Memoizer (`footprint_memoizer`)** | **100% Native** (`sys.monitoring` + `sys.addaudithook`) | **100% Native** | **100% Native** (`0` false test hits, JSON fixture aware) | `M10`, `test_kvos3_v3_upgrades.py` |
| **Session Tree + Git-Plumbing `WS=(base,δ)`** | **100% Native** (zero `git worktree`, CRDT `/switch`) | **100% Native** | **100% Native** + `RAM_WARM` CoW handle preservation | `M10`, `workspace_algebra.py` |
| **Cross-Model `L3` Escalation (`consult_oracle`)** | Disabled (already on cloud model) or optional secondary tier | **Headline Ring 2 Unlock:** `41.3×` compressed dossier → Cloud Oracle | Optional escalation to cloud or larger local model | **P3 `N=43`** (`41.3×` compression, `Gemma-12B +30.2pp`, `31B +16.3pp`) |
| **Multi-Brick `.kvb` Compose & `>786k` Hives** | Text-level chunking + `L3_chrono_ledger` | Local body runs `K=8` Super-Scout Hive (`4.5M` tok) → Oracle | Native `0.62–1.38 ms` SM120 CUDA `sym_norm`, `16,384`-page cap | `40/40` `>786k` `31/40 (77.5%)`, `-48.2%` scouts |

### Why Ring 1 Simultaneously Maximizes OpenAI, Anthropic, and Gemini Prefix Caching

Cloud inference providers charge `50%–90%` less and slash TTFT when requests share an **exact byte-identical token prefix** (Anthropic explicit `cache_control: {"type": "ephemeral"}` breakpoints; OpenAI & Gemini automatic longest-prefix caching). Standard coding agents continuously invalidate that prefix by mutating earlier system context or interleaving edited file reads into old messages.

KVDeck's Two-Plane layout fixes cloud prefix caching **by construction**:
1. **Breakpoint 1 (Immutable Static Prefix):** Tiny Pi-style system prompt + `SoulBasis` principles (`basis.json`) + Law #15 Safe `T0` Repo Map (*strictly excluding* volatile symbol signatures of mutable files!). Never changes across an entire session → **`~100%` provider cache hit**.
2. **Breakpoint 2 (Append-Only `L3_events` + Stable Read-Only Files):** Completed `CausalEvent` ledger lines + pinned read-only reference files sorted canonically. Only grows at the tail on checkpoints, and **3-hash `behavioral_digest` suppresses cosmetic-only edits** (`COSMETIC_SILENT`) so formatting/comment tweaks never bust Breakpoint 2!
3. **Volatile Tail (Uncached Working Suffix):** Only the active turn's `edit`/`bash` outputs (clipped head+tail), dirty modified file diffs, and `A3_new_notice_sig` declarative signature notices (Law #15).

---

## 3. The `BackendCapability` Seam (`TEXT_API` vs `KV_NATIVE` vs `HYBRID`)

To eliminate ad-hoc `if "helios" in adapter.name` branches scattered across `os_core/` and `studio/`, introduce a single typed **`BackendCapability`** contract shared by `kvlink/studio/adapters.py` and `kvlink/os_core/backend_bridge.py`:

```python
from dataclasses import dataclass
from enum import Enum
from typing import Optional

class BackendTier(str, Enum):
    TEXT_API = "text_api"      # Ring 1: OpenAI / Anthropic / Gemini / generic OpenAI-compat
    HYBRID = "hybrid"          # Ring 2: Local KV-native body + Cloud TEXT_API oracle
    KV_NATIVE = "kv_native"    # Ring 3: Helios/Flare, LlamaCpp KV, in-process TransformersKV

@dataclass(frozen=True)
class BackendCapability:
    tier: BackendTier
    adapter_name: str
    native_kv_bricks: bool = False
    supports_kv_offload: bool = False          # VRAM <-> RAM_WARM DMA
    supports_cuda_gdn_ortho: bool = False      # K>=8 jepa_gdn_ortho_sym_norm
    supports_inline_brick_ids: bool = False    # Helios /v1/kv/mount inline IDs
    supports_prefix_cache_control: bool = False # Anthropic cache_control / explicit breakpoints
    supports_native_tool_calls: bool = True    # OpenAI/Anthropic structured JSON tools[]
    supports_oracle_escalation: bool = False   # True iff tier == HYBRID
    is_thinking_model: bool = True             # Fail-closed to True (Standing Order)
    default_max_tokens: int = 262_144          # 256k standing default
    min_max_tokens: int = 65_536               # 64k hard floor for thinking models
    kv_page_tokens: int = 64
    max_parallel_lanes: int = 8                # C8 on Flare; provider-limited on cloud
```

### Unified 3-Regime `select_compose_mode` Policy (Fixing the `os_core` ↔ `studio` Split)

Unify `os_core/backend_bridge.py:select_compose_mode` and `studio/auto_router.py:select_compose_mode` into **one canonical function** used everywhere:
1. **Explicit override:** If `requested` is non-empty, honor it verbatim.
2. **Non-KV / Pure-Attention backend (`not cap.native_kv_bricks` or non-GDN):** Return `"none"` (`TEXT_API`) or `"naive_last"` (pure-attention KV concat).
3. **GDN / Hybrid-Recurrent (`Helios` / `Qwen4-35B-A3B`):**
   - **`K <= 2` primer-conditioned bricks (`[T0]` or `[T0, f1]`):** Return **`"naive_last"`** (preserves `#376` Bug #2 fix so `decay_blend(0.65)` never overwrites 65% of `f1` with bare `T0`).
   - **`3 <= K < 8` bricks:** Return **`"decay_blend"`** (verified `74.1%` across `27×2`).
   - **`K >= 8` bricks:** Return **`"jepa_gdn_ortho_sym_norm"`** (verified `0.62–1.38 ms` SM120 CUDA, `+12.5pp`, `-51.6%` `MeanGen`, `-48.2%` Mega-Hive scouts).

### Tool Semantics Across the 3 Tiers

| Tool | `TEXT_API` (Ring 1) | `HYBRID` (Ring 2) | `KV_NATIVE` (Ring 3) |
|---|---|---|---|
| `read(path, start_line?, end_line?)` | Reads file, registers SHA + `FileDigest` in prefix-cache Breakpoint 2, returns line window / compact handle | Local body mounts `.kvb` + registers `FileDigest`; returns compact handle + requested snippet | Extracts/mounts `.kvb` brick in VRAM (or DMA-reloads `RAM_WARM`) + registers `FileDigest` |
| `write(path, content)` / `edit(path, old_text, new_text)` | Pre-action gates (`extensions` + `watcher`) → writes disk → runs `behavioral_digest`: skips prefix invalidation on `COSMETIC_SILENT`, appends `A3_new_notice_sig` + `L3_events` on semantic change | Pre-action gates → writes disk → `behavioral_digest` → skips local GPU re-extract on cosmetic, single-brick CoW on semantic, flags stale oracle dossiers | Pre-action gates → writes disk → `behavioral_digest` → skips GPU re-extract on cosmetic (`100%` skip), single-brick CoW (`~457 ms`) on semantic + `L3_events` append |
| `bash(command, timeout?)` | Thread-capped (`OMP_NUM_THREADS=8`), pre/post stat+hash diff, head+tail clipping, optional `FootprintMemoizedTestRunner` cache for `pytest` | Same + auto-CoW refresh on local KV body for any mutated workspace files | Same + auto-CoW refresh on any mutated `.kvb` bricks |
| `consult_oracle(question, scope?)` | *(Hidden from tool schema)* | Local body builds `L3_chrono_ledger` + targeted `Δ_goodies` + diff snippet (`<= 16k` tok) → calls Cloud Oracle with `cache_control` → harvests `Δ_oracle` back into local `L3_events` | *(Hidden unless configured with secondary escalation endpoint)* |

---

## 4. Exact File-by-File Unification Map (`kvlink/os_core/` ↔ `kvlink/studio/`)

Every file below was audited directly on disk under `/mnt/work/AI/KVLink/kvlink/`:

| Subsystem | Current `os_core/` File(s) | Current `studio/` File(s) | Target Unified Ownership & Action |
|---|---|---|---|
| **Backend & Capabilities** | `os_core/backend_bridge.py` (`BackendBridge`, `GenerationTelemetry`) | `studio/adapters.py` (`KVBackendAdapter`, `HeliosAdapter`, `OpenAIFallbackAdapter`), `studio/llama_adapter.py`, `studio/config_registry.py` | Add `BackendCapability` + `BackendTier` in `studio/adapters.py`; have `BackendBridge` expose `capability()` and delegate `select_compose_mode` to one shared 3-regime policy; add Anthropic/Gemini prefix-cache support + `HybridOracleAdapter`. |
| **Minimalist Core Tools** | `os_core/tools.py` (`WorkspaceKVTools`: `read/write/edit/bash`) | `studio/coding_tools.py` (`CodingTools`: `read_file/write_file/edit_file`) | Keep `WorkspaceKVTools` as the single 4-tool kernel (with `coding_tools.py`'s head+tail formatter & path allowlists merged in); expose `consult_oracle` only when `tier == HYBRID`. |
| **Agent Turn Loop** | `os_core/agent_loop.py` (`AgentLoop`, `<tool_call>` parser, 10 built-in tools) | `studio/agent_policy.py`, `studio/pi_bridge.py` (external `pi` RPC comparator) | Trim default `AgentLoop.list_tools()` from 10 → **4 core tools (+ optional `consult_oracle`)**; support native JSON `tool_calls` first with `<tool_call>` / `<patch>` fallback (`M11`); move `kv.yoink`/`kv.reload`/`mem.search` to automatic runtime or opt-in extension; default `max_rounds=16` consistently across `runtime.py` & `agent_loop.py`. |
| **AST-CoW & Semantic Diffing** | `os_core/behavioral_digest.py` (`D_sig`/`D_contract`/`D_body` 3-hash, fail-closed non-Python) | `studio/agent_gateway.py` (`WorkspaceCoWTracker`), `studio/hippocampal_index.py` (`canonical_ast_hash`) | Wire `behavioral_digest.classify_file_change()` as the authoritative classifier inside `WorkspaceCoWTracker` (retaining `<0.5 ms` fast-path pre-filter) AND call `WorkspaceCoWTracker.process_file_edit()` inside `KVOSRuntime.patch_file_text()` so cosmetic edits skip GPU re-extract! |
| **Auto-Routing & Hippocampal Index** | `os_core/ast_mount.py` (`ASTSymbolIndex`, `ASTQuickLinker`) | `studio/auto_router.py` (`AutoRouterV2`, `KVB2OFFL` decoder), `studio/hippocampal_index.py` (`SIGReg` L1.5 + L1 Symbol-IDF) | Bind `AutoRouterV2` + `HippocampalIndex` into `KVOSRuntime` so `read`/query routing automatically combines AST 1-hop callees with `L1 Symbol-IDF + L1.5 SIGReg` Dual-Channel routing (`KV_NATIVE`/`HYBRID`) or prefix-slot selection (`TEXT_API`). |
| **Context Lifecycle & `.kvcore/` Memory** | `os_core/compactor.py` (`KVCompactor`, `W0` board, VRAM LRU) | `studio/memory_core.py` (`.kvcore/` 4-layer SHA-256 `MemoryCore`, `SoulBasis`, `EpisodicHistory`, `DualCoreSessionRunner`), `studio/agent_gateway.py` (`ContextLifecycleManager` 75% wrap/`Δ_goodies`), `studio/reflection_engine.py` (16-mode reflection) | Make `.kvcore/` the persistent brain of `KVOSRuntime` (unifying `W0` facts into `EpisodicHistory` `l3_events.jsonl` + `l3_lessons.md`); wire `ContextLifecycleManager.check_context_fill()` into `AgentLoop` at `>= 75%` fill; keep `KVCompactor` strictly for Ring 3 `VRAM ↔ RAM_WARM` LRU eviction. |
| **Session DAG & Workspace CoW** | `os_core/session_tree.py` (`SessionTree` JSONL), `os_core/workspace_algebra.py` (`ContentAddressedWorkspaceManager`, `WS=(base,δ)`) | `studio/time_machine.py` (`StudioTimeMachineDB` SQLite WAL `TurnFrame`, 7-track OTel/DAW, `ingest_kvfr_v1_jsonl`) | Keep `ContentAddressedWorkspaceManager` as the zero-`git-worktree` workspace snapshot engine, back `SessionTree` with `tree_oid` + `core_sha256` per node, and emit `KVFR-v1` events straight into `StudioTimeMachineDB` so CLI sessions are inspectable/rewindable in Studio UI! |
| **Verification Memoization** | `os_core/footprint_memoizer.py` (`FootprintMemoizedTestRunner`, `sys.monitoring` + `sys.addaudithook`) | `studio/coding_ab.py` (A/B harness) | Wire `FootprintMemoizedTestRunner` as an optional fast-path behind `bash("pytest ...")` and inside Study Protocol B's pre-patch repo test oracle (`M11` `EXEC-LOOP-16`). |
| **Multi-Agent Coherency Kernel** | `os_core/coherency_kernel.py` (`KVOSv3CoherencyKernel`, Wave 1-D Hotswap Matrix), `os_core/pi_agent_orchestrator.py` (`PiKVOSv3Orchestrator`), `os_core/rituals_and_semantic_ch3.py` | `studio/memory_core.py` (`DualCoreSessionRunner`), `studio/mcp_server.py` (9 JSON-RPC MCP tools) | Connect `PiKVOSv3Orchestrator` to `KVOSRuntime` for C8 multi-agent lanes (subagent overlays + `A3_new_notice_sig` + subagent-close `Δ_goodies` harvest) and share one `StudioKernel`/`.kvcore/` workspace state with `mcp_server.py`. |
| **Extensions & CLI / TUI** | `os_core/extensions.py` (`ExtensionManager` `/reload`), `os_core/watcher.py` (`ConstitutionalWatcher`), `os_core/cli.py` (bare `input()` REPL) | `studio/server.py` (HTTP/UI), `studio/guardrails.py` | Upgrade `os_core/cli.py` into `kvdeck` Pi-class TUI with `--agent-loop` ON by default, `--tier auto|text_api|hybrid|kv_native`, `--core <path.kvcore>`, `--soul <preset>`, and `/core`, `/tree`, `/fork`, `/switch`, `/rewind`, `/oracle`, `/challenge` commands. |

### Seven Verified Interface Gaps Found on Disk — **ALL 7 CLOSED (`2026-12-16 22:25 EST`)**

1. **Split `select_compose_mode` laws — `CLOSED`:** Unified 3-regime `select_compose_mode` (`K <= 2` primer → `naive_last`, `3 <= K < 8` → `decay_blend`, `K >= 8` → `jepa_gdn_ortho_sym_norm`) across `studio/auto_router.py`, `os_core/backend_bridge.py`, and `studio/adapters.py`.
2. **AST-CoW bypassed in `os_core/runtime.py` — `CLOSED`:** `KVOSRuntime.patch_file_text()` now routes through 3-hash `behavioral_digest` + `WorkspaceCoWTracker` (`COSMETIC_SILENT` skips GPU re-extraction at `0 ms`, `SIGNATURE_BREAKING` emits Law #15 declarative AST-signature notice + cascading tombstones on `L3_events`).
3. **Binary vs. 3-tier AST classification disconnect — `CLOSED`:** `WorkspaceCoWTracker` and `KVOSRuntime` consume 4-tier `behavioral_digest` severity (`COSMETIC_SILENT`, `BODY_UNKNOWN`, `CONTRACT_BEHAVIORAL`, `SIGNATURE_BREAKING`).
4. **Unwired KV-OS v3 orchestrator — `CLOSED`:** `PiKVOSv3Orchestrator.attach_runtime()` + `run_isolated_lane()` bind KV-OS v3 coherency & overlays directly onto `KVOSRuntime` (`test_pi_killer_phase23.py`).
5. **No `.kvcore/` or `ContextLifecycleManager` in `KVOSRuntime` — `CLOSED`:** `.kvcore/` (`01_soul/`, `02_episodic/`, `03_world_mounts/`, `04_reflex/`), `/soul` hot-swap, Obstruction→Pivot scars, `75%` `ContextLifecycleManager` watchdog (`Δ_goodies`), and `StudioTimeMachineDB` WAL span emission wired directly into `KVOSRuntime`.
6. **10-tool prompt surface & XML-only parsing — `CLOSED`:** Default `AgentLoop` foreground trimmed to 4 core Pi tools (`read`, `write`, `edit`, `bash`) + optional `consult_oracle` (`HYBRID`), with native JSON `tool_calls`, `<patch>` fallback (`parse_patch_blocks`), and `R4` repair.
7. **Missing `BackendCapability` / Cloud prefix-cache & `256k` default alignment — `CLOSED`:** Typed `BackendCapability` / `BackendTier` (`TEXT_API` | `HYBRID` | `KV_NATIVE`), Two-Plane prefix-cache builder (`TwoPlanePromptBuilder` + Anthropic `cache_control`), `262,144` default / `65,536` hard floor, and `--agent-loop` ON by default in `cli.py` (`--tier`, `--soul`, `--core`, `--oracle-model`).

---

## 5. Phased Implementation Checklist (`Updated 2026-12-16 22:25 EST`)

### Phase 1 — Core Runtime Unification & Ring 1/3 Parity — **`DONE (VERIFIED)`**
- [x] **1.1 `BackendCapability` & Unified Compose Law (`DONE`):** Landed `BackendTier` (`TEXT_API`, `HYBRID`, `KV_NATIVE`) and `BackendCapability` in `kvlink/studio/adapters.py` + `kvlink/os_core/backend_bridge.py`; unified 3-regime `select_compose_mode` across `K=1..16`; standardized `262,144` standing default (`65,536` hard floor).
- [x] **1.2 Wire 3-Hash AST-CoW into `KVOSRuntime` & `WorkspaceCoWTracker` (`DONE`):** Wired `behavioral_digest` into `KVOSRuntime.patch_file_text()` (`COSMETIC_SILENT` 0-GPU skip, `SIGNATURE_BREAKING` Law #15 declarative AST notice + cascading tombstones on `L3_events`).
- [x] **1.3 Minimalist 4-Tool `AgentLoop` + Native JSON & `<patch>` Fallback (`DONE`):** Trimmed default foreground to `read`, `write`, `edit`, `bash` (+ `consult_oracle` iff `tier == HYBRID`); added native JSON `tool_calls`, `parse_patch_blocks` fallback & `R4` repair, and head+tail output clipping.
- [x] **1.4 Bind `.kvcore/`, `75%` Wrap & `StudioTimeMachineDB` (`DONE`):** Wired `MemoryCore` checkpoint/rewind, `/soul` hot-swap preserving `02_episodic/` & `03_world_mounts/`, `75%` `ContextLifecycleManager` watchdog (`Δ_goodies`), and WAL span emission. *(Standing KVDeck Wrap Invariant: the `75%` deliberate `Δ_goodies` / 16-mode pre-reset reflection MUST execute **inside the exact thread that lived the trajectory** — both the primary session thread AND any long-running deep subagent / `PiKVOSv3Orchestrator` worker lane before it wraps or hands back — never delegated to a blank agent lacking turn-by-turn pivot/failure history; fresh helpers may only handle mechanical disk-table verification and archiving.)*
- [x] **1.5 Ring 1 Prefix-Cache Compiler (`DONE`):** Landed `TwoPlanePromptBuilder` with immutable `t0` prefix SHA stability across workspace mutations and Anthropic `cache_control` breakpoints.
- [x] **1.6 CPU Verification Gate (`DONE`):** [`tests/test_pi_killer_unification.py`](../tests/test_pi_killer_unification.py) (`9` comprehensive tests covering all 7 gaps) green with zero regressions.

### Phase 2 — Ring 2 Hybrid Oracle, Shared State, Memoizer & Phase 5.5 / `openai/math` Gems — **`DONE (VERIFIED)`**
- [x] **2.1 `HybridOracleAdapter` (`consult_oracle`) (`DONE`):** Landed `HybridOracleAdapter`, `build_oracle_dossier`, `consult_oracle` (~10k-tok surgical dossier), plus named `openai/math` reflection templates (`prove_or_refute`, `hypothesis_drop`, `adversarial_cheater` in `ORACLE_PROMPT_TEMPLATES`).
- [x] **2.2 CLI Defaults & Slash Commands (`DONE`):** Updated `kvlink/os_core/cli.py` with `--agent-loop` ON by default, `--tier`, `--soul`, `--core`, `--oracle-model`, and `/core` / `/soul` / `/rewind` / `/oracle` commands.
- [x] **2.3 Shared MCP + CLI State & `StudioTimeMachineDB` WAL (`DONE`):** Shared `.kvcore/` directory & SQLite WAL `StudioTimeMachineDB` between `KVOSRuntime` and `KVDeckMemoryMCPServer` (`tests/test_pi_killer_phase23.py`).
- [x] **2.4 Dynamic Test Memoization Hook (`DONE`):** Landed fail-closed `PytestSubprocessMemoizer` + `parse_memoizable_pytest_command` behind `bash("pytest ...")` (`kvlink/os_core/footprint_memoizer.py`, `tools.py`).
- [x] **2.5 Phase 5.5 Empirical Winners & `openai/math` Gems (`DONE`):** Landed 5.5a (`incremental_patch_l3_section` + `splice_l3_concept_map_section`), 5.5b (`select_bricks_dpp`), 5.5d (`estimate_tensor_compressibility`), cascading tombstones, and Obstruction→Pivot scars in `kvlink/studio/` & `kvlink/os_core/`.
- [x] **2.6 Full Regression Suite (`DONE`):** [`tests/test_pi_killer_unification.py`](../tests/test_pi_killer_unification.py) (`9` tests) + [`tests/test_pi_killer_phase23.py`](../tests/test_pi_killer_phase23.py) (`7` tests) green; **`388/388` full repo + `140/140` pure-stdlib Py3.12 tests passing** (pending Dylan approval before commit/push).

### Phase 3 — Multi-Agent KV-OS v3 Promotion, Sprint U1, `pi-kvdeck` Seam & Live Benchmarks — **`3a + U1 + pi-kvdeck DONE · 3.2 & 3.3 PENDING`**
- [x] **3a (`3.1`) Live Multi-Agent C8 Binding (`DONE`):** Landed `PiKVOSv3Orchestrator.attach_runtime()` + `run_isolated_lane()` (`kvlink/os_core/pi_agent_orchestrator.py`, verified in `tests/test_pi_killer_phase23.py`).
- [x] **Sprint U1 — `pi`-Ergonomic Runtime, Discovery & Native Providers (`DONE`):** Landed mid-turn `steer()`/`follow_up()`/`abort()` (`os.killpg`) + live streaming `bash`, Unix/Headless/RPC CLI (`-p`, stdin, `@file`, `--mode text|json|rpc`, `-c`/`--continue`, `--session`, `--no-session`, `--tools`/`--exclude-tools`/`--no-tools`), upward `AGENTS.md`/`CLAUDE.md` + progressive-disclosure `SKILL.md` + `/template` discovery (`kvlink/os_core/discovery.py`), and native `AnthropicAdapter` / `GeminiAdapter` + mid-session `/model` hot-swap (`tests/test_pi_killer_sprint_u1.py`, `14/14` passing).
- [x] **`pi-kvdeck` Thin-Skin Seam (`kvdeckd` + `pi 1.9.0` Extension) (`DONE`):**
  - **Local Python Brain Daemon (`kvlink/os_core/kvdeckd.py`):** Pure-stdlib `ThreadingHTTPServer` bound strictly to loopback (`127.0.0.1:18740`, `--port 0` supported) wrapping `KVOSRuntime`, `AutoRouterV2`, `TwoPlanePromptBuilder`, `.kvcore/`, `WorkspaceCoWTracker`, `incremental_patch_l3`, `ContextLifecycleManager`, `PytestSubprocessMemoizer`, `StudioTimeMachineDB`, `consult_oracle`, and `BackendBridge`. Exposes `/health`, `/v1/kvdeck/status`, `/v1/kvdeck/prepare_turn`, `/v1/kvdeck/tool_before`, `/v1/kvdeck/tool_after`, `/v1/kvdeck/compact`, `/v1/kvdeck/tree_sync`, `/v1/kvdeck/soul`, `/v1/kvdeck/oracle`, and a transparent SSE/JSON OpenAI-compatible Flare proxy (`/v1/kvdeck/flare/v1/chat/completions` & `/models`) enforcing `max_tokens >= 262,144` (hard floor `65,536`) and injecting `kvlink_view_id` / `brick_ids` / `compose_mode`.
  - **Thin TypeScript `pi 1.9.0` Extension (`pi_extension/index.ts`, `package.json`, `README.md`):** Zero-dependency ~417-line skin registering provider `kvdeck-flare` (`qwen4-35b-a3b`, `262,144` context & `maxTokens`, `reasoning: true`), wiring `session_start`, `context_with_system`, `before_provider_request`, `tool_call` (memoized `pytest` hit + `read` KV tracking), `tool_result` (AST-CoW + Law #15 notice append), `session_before_compact` (75% `Δ_goodies` wrap), `session_tree`/`session_before_switch`/`session_before_fork`, slash commands `/soul`, `/core`, `/wrap`, `/ask`, and tool `consult_oracle`, with graceful `[KVDeck offline]` degradation.
  - **Verification (`tests/test_pi_kvdeck_seam.py`):** All localhost HTTP endpoints + mock Flare SSE/JSON proxy + real installed `/home/dylan/.local/bin/pi 1.9.0 --offline --no-extensions -e /mnt/work/AI/KVLink/pi_extension --list-models` verified online and offline (`exit 0`, `kvdeck-flare qwen4-35b-a3b 262.1K 262.1K yes no`).
- [ ] **3.2 Side-by-Side `KVDeck CLI` vs. `pi` Live A/B Harness (`PENDING`):** Run live dual-directory A/B benchmarks via `kvlink/studio/coding_ab.py` + `kvlink/studio/pi_bridge.py` verifying zero-leakage execution, `0` cutoffs, and real wall-clock + token savings.
- [ ] **3.3 Complete Study Protocol B (`blackforge` GPU 0 — `ARMS 1–2 CHECKPOINTED, ARM 3 RESUME NEEDED`):** Arm 1 (`arm1_flat_92`, `48/48`) and Arm 2 (`arm2_delib_75`, `48/48`) are saved in `day_gpu0_protocol_b_live_agent/checkpoints_protocol_b.jsonl`; `lease_e27879bf09` exited at `22:24:42 EST` on `arm3_kvdeck_live` `extract_brick()` (`HTTP 400 Bad Request`). Fix `extract_brick` payload and complete Arm 3 + Arm 3b against Section B.5 acceptance gates below.

---

## 6. Study Protocol B Acceptance Gates & Queued Night-Shift Pipeline

### Pre-Registered Study Protocol B Gates (Section B.5 of `STUDY_PROTOCOL_COMPOSABLE_CORES_AND_LIVE_AGENT.md`)

Evaluated on `24` real multi-file engineering bugs (`16` SWE-bench Verified + `8` isolated KVLink snapshot tasks) × `2` seeds (`48` runs/arm), graded strictly offline in clean Docker containers (`FAIL_TO_PASS == 100%` AND `PASS_TO_PASS == 100%`), comparing **Arm 1 (Flat 92% Auto-Compact)** vs. **Arm 2 (Deliberate 75% Text Reflection)** vs. **Arm 3 (KVDeck Live Agent)** (+ `Arm 3b` No-AST-CoW negative control on `N=8`):

| Verdict | Exact Pre-Registered Criteria |
|---|---|
| **`PASS`** | (1) **Arm 3 (KVDeck Live)** beats **Arm 1 (Flat 92%)** by **`>= +8.3pp`** (`>= +4/48` net wins) on Docker `pytest` Pass@1 AND matches or beats **Arm 2 (Deliberate 75%)** (`>= 0.0pp`); (2) **Efficiency:** Arm 3 cuts charged tokens per solved PR by **`>= 2.0×`** vs. Arm 2 AND improves solved tasks/GPU-hour by **`>= 1.25×`** vs. Arm 1; (3) **Coherence & CoW:** **`0.0%`** stale-edit regressions on semantic perturbations, **`>= 98%`** cosmetic-edit AST skip rate, **`0`** AST false negatives; (4) **`Cutoffs = 0`**, **`0`** leaked KV pages, **`100%`** `.qwen-audit/` verified. |
| **`PARTIAL`** | Arm 3 matches Arm 1 & Arm 2 within `±4.2pp` on Pass@1 while delivering `>= 2.0×` lower charged tokens/solved-PR vs. Arm 2, `>= 1.25×` higher throughput vs. Arm 1, and `0.0%` stale-edit regressions. |
| **`KILL`** | Arm 3 trails Arm 1 (Flat 92%) by `> 4.2pp` on Docker `pytest` Pass@1, OR fails to reduce tokens/solved-PR vs. Arm 2, OR suffers `> 0` AST-CoW false negatives causing stale-code regressions in Docker `pytest`. |

### Checkpoint 7a Live Night-Shift Pipeline Status (`2026-12-16 22:25 EST`)

- **`blackforge` GPU 0 (`:18091`):** Phase `5.5a` (`PASS`) & Phase `5.5b` (`PARTIAL`) **DONE**; **Study Protocol B** (`day_gpu0_protocol_b_live_agent/`) completed Arms 1–2 (`96/96` checkpointed) and exited at `22:24:42 EST` on Arm 3 `extract_brick()` (`HTTP 400 Bad Request`) — ready for fast fix & Arm 3 resume.
- **`blackforge` GPU 1 (`:18093`):** Wave 7 (`WIN`), Phase `5.5c` (GD `KILL` + raw Löwdin `K=16` bonus), & Phase `5.5d` (`PASS`) **DONE**; **Live `K=16` Super-Super-Scouts** (`day_gpu1_k16_live_qwen4/`, `lease_dcde1b7f9b`, PID `3586895`) **IN-FLIGHT** (`SW10/31`, `524,288`-tok `K=16` views in `23–26 ms` cold / `1.2–1.5 ms` warm).
- **`box0` (`2× RTX 5090`):** Study Protocol C (`Exp X5` Audio KV Grafting — `95.83%` C1 / `75.0%` C2 SA, strict §C.5 `PARTIAL`) **DONE**; **`Exp X6` (Phase 5.5e)** 5-Second Fisher-Weighted Closed-Form `CacheBridge` (`kvdeck-x6-fisher-eval`, `day_box0_x6_fisher_ridge/`) **IN-FLIGHT**.
- **Local CPU (`/mnt/work/AI/KVLink`):** **Pi-Killer Unification Phases `1 + 2.3 + 2.4 + 2.5 + 2.6 + 3a` + Sprint U1 + `pi-kvdeck` Seam (`kvdeckd` + `pi_extension/`) DONE** (`tests/test_pi_kvdeck_seam.py` `4/4` including real `pi 1.9.0` online+offline smoke, `147/147` core+JEPA+Sprint U1+seam pytest green, `127/127` pure-stdlib Py3.12 green; pending Dylan approval before commit/push).
