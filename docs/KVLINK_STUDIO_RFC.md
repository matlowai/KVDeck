# RFC: KVDeck Studio — Virtual-Memory AI Workspace Platform

- **Status:** Draft v0.3 (Memory Hierarchy, Context Query Engine & Helios M2 Contract — incorporates Mythos 5.2 Live Helios & Security Audit + GPU 0/1 Tri-Lane Contract)
- **Author:** Dylan Matlow
- **Repository:** [`matlowai/KVLink`](https://github.com/matlowai/KVDeck)
- **Target Packages:** `kvlink/studio/` (headless kernel), `studio/` (workbench shell + pluggable skins)
- **Related Docs:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/CROSS_BACKEND_CONTRACT.md`](CROSS_BACKEND_CONTRACT.md), [`docs/RFC_SPLIT_PLANE_ENGINE.md`](RFC_SPLIT_PLANE_ENGINE.md)

---

## 1. Motivation & Design Thesis

Modern AI IDEs and chat workspaces (Cursor, Antigravity, Claude Code, Windsurf) share a single architectural bottleneck: they treat **conversation history as model context** (`Thread == KV Cache`). That forces every long-running coding session, novel manuscript, or multi-document analysis into the same failure modes:

1. **Append-only pollution:** Off-topic tangents, superseded file edits, and multi-thousand-token tool outputs remain pinned in active attention until lossy compaction blurs the rest of the session.
2. **Domain lock-in:** Coding IDEs hardcode file trees and diffs; writing tools hardcode binders and corkboards; neither exposes a shared, programmable virtual-memory layer.
3. **Uncontrolled agent agency:** Giving an agent UI control or broad file access without kernel-enforced capability boundaries relies on brittle prompt prohibitions that fail under prompt injection or untrusted repos.

**KVDeck Studio** turns KVDeck's virtual-memory runtime (`T0–T4` brick roles, millisecond RoPE mounting/eviction, in-place hot-dock patching, and the 9 Empirical Engine Laws) into a **headless workspace OS with pluggable UI skins, WebMCP reactive UI piloting, and a kernel reference monitor enforcing hard guardrails**.

### Non-Negotiable Principles

1. **Decouple History, Working Set, and Presentation:** Human conversation logs (`threads`), active GPU KV state (`lenses` + `bricks`), and domain UI (`skins`) are independent, composable primitives.
2. **Reference-Monitor Guardrails (Never Prompt Theater):** Access control (`deny` / `ro` / `rw`) and UI-piloting permissions (`auto` / `confirm` / `deny`) are enforced by a single **Reference Monitor** across every kernel-mediated I/O boundary (files, graph, KV, MCP, WebMCP). Workspace config can **only tighten** a user-level floor stored outside the repo.
3. **Agent-Authorable Skins With Host-Controlled Trust:** Any coding agent can build a new domain skin (`studio/skins/<name>/`) against a typed SDK (`studio-sdk.js` + `sdk.d.ts` + `SKIN_CONTRACT.md` + `validate_skin.py`). The **host** (never the skin manifest) decides trust: built-in installed skins run as direct ES modules; workspace/third-party/agent-generated skins run inside sandboxed `<iframe>` microfrontends with strict CSP.
4. **WebMCP Reactive UI Piloting:** Skins register typed UI actions (`sdk.webmcp.registerTool(...)`) scoped strictly to their declared namespace. Calls execute sequentially per model turn as one Undo group, with `confirm`-tier calls bound cryptographically to `(call_id, args_sha256)` in shell chrome no skin can script.
5. **Domain-Agnostic Indexing + Plaintext Project State:** Authored entities, linkages, and lenses live as Git-friendly plaintext under `<workspace>/.kvstudio/` (with Markdown YAML frontmatter as single source of truth for file-backed authored metadata). Derived graphs and binary `.kvb` / `KVB2-FP8` GPU tensors stay in local cache outside Git. A pluggable `DomainIndexer` seam indexes code (`ast`) and prose (`#` Markdown headings, POV, characters) cleanly without dropping headings.
6. **Backend Portability & Honest Terminology:** Layer 0 speaks a uniform `KVBackendAdapter` (`HeliosAdapter`, `LlamaCppDaemonAdapter`, `OpenAIFallbackAdapter`), enforcing `max_tokens >= 65536` for thinking models (refusing models below the floor rather than clamping silently) and honest *editable / verbatim paging* terminology.

---

## 2. Threat Model & Principal Model

KVDeck Studio explicitly models **six distinct principals**:

| Principal | Trust Level | Capabilities & Boundary |
| :--- | :---: | :--- |
| **Human Operator** | Trusted | Authenticates via localhost bootstrap cookie (`HttpOnly`, `SameSite=Strict`) + explicit trusted click (`event.isTrusted`) for `confirm`-tier approvals. Sole principal allowed to modify the user-level guardrail floor (`~/.config/kvlink/studio_floor.json`). |
| **LLM Agent** | Untrusted (subject to prompt injection) | Can only invoke tools allowed by the Reference Monitor (`deny` invisible, `confirm` human-gated). Cannot inspect audit logs, relax guardrails, or read denied paths. |
| **Built-In Skin (`module`)** | Trusted (hash-pinned from install dir) | Loaded exclusively from KVDeck's install directory (`studio/skins/`). Shares shell realm for fast keyboard/editor ergonomics; still subject to kernel ACLs. |
| **Workspace / Agent-Generated Skin (`iframe`)** | Untrusted | Served under `<iframe sandbox="allow-scripts">` + `Content-Security-Policy: sandbox allow-scripts; connect-src 'none'` on a distinct origin/opaque sandbox. Communicates only via capability-scoped `MessageChannel` JSON-RPC; cannot access session cookies, approval chrome, or loopback ports directly. |
| **Cloned Workspace Repo (`.kvstudio/`)** | Untrusted by default | Repo-local `.kvstudio/guardrails.json` can **only tighten** the user-level floor (`rw → ro → deny`; `auto → confirm → deny`), never loosen it. Contains zero executable `eval` strings. |
| **Other Browser Tabs / Remote Web Origins** | Hostile | Blocked by strict `Host` header allowlist (`127.0.0.1:<port>` / `localhost:<port>`), `Origin` allowlist (explicitly rejecting `Origin: null`), mandatory `Content-Type: application/json` on JSON mutations, and `SameSite=Strict` cookies. |

### Scope of the VRAM Guarantee (Honest Boundary)

- **Kernel-mediated reads (files, graph, KV sync, MCP resources, WebMCP):** The Reference Monitor guarantees denied paths/tags never enter kernel memory or GPU VRAM.
- **Unsandboxed subprocesses (e.g., terminal commands or privileged local `stdio` MCP servers):** Subprocesses running with host user privileges can read host files unless OS-sandboxed. Therefore, **Milestone 1 excludes arbitrary shell execution and arbitrary stdio MCP spawning**; Milestone 3 enables them behind OS sandboxing (denied paths masked, `.kvstudio` read-only, no unauthenticated loopback access to `:8010`).

---

## 3. Four-Layer Architecture (With Cross-Cutting Reference Monitor)

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: PLUGGABLE SKINS & MICROFRONTENDS (`studio/skins/<name>/`)            │
│   • Built-in (`module`): `code_ide`, `chronicler` (thin slice in M1 -> full M2)│
│   • Custom / Agent-authored (`iframe` sandbox + CSP `connect-src 'none'`)     │
│   • Shared View Primitives: `sdk.ui.{tree, editor, cards, preview, kv_lens}`  │
├───────────────────────────────────────────────────────────────────────────────┤
│ LAYER 2: KNOWLEDGE GRAPH & DOMAIN INDEXER (`kvlink/studio/graph.py`)          │
│   • Entities (stable IDs, kind registry, frontmatter SoT) + Typed Edges       │
│   • `DomainIndexer` seam (`CodeDomainIndexer` + `MarkdownProseIndexer`)       │
│   • Context Lenses (tier assignment lives on Lens, decoupled from Skin!)      │
├───────────────────────────────────────────────┬───────────────────────────────┤
│ LAYER 0: KV VIRTUAL-MEMORY KERNEL             │ CROSS-CUTTING REFERENCE       │
│   • Brick Roles: T0 · T1 · T2 · T3 · T4       │ MONITOR (`guardrails.py`)     │
│   • Exact Resident vs Modular `.kvb` regimes  │  ← Polices ALL I/O:           │
│   • Generation-pinned `bus_revision`          │    Files (fd/O_NOFOLLOW),     │
│   • `KVBackendAdapter`: Helios / llama.cpp /  │    Graph, KV extract/mount,   │
│     OpenAI-fallback (w/ egress policy!)       │    WebMCP, MCP, HTTP Host/CSP │
│   • Audit log OUTSIDE workspace (~/.local/...)│    + Tighten-Only Repo Policy │
└───────────────────────────────────────────────┴───────────────────────────────┘
```

---

## 4. Layer 0: KV Kernel, Regimes & Backend Adapters

### 4.1 Explicit KV Execution Regimes (No Naming Collision With Contract Tiers)

To align with [`docs/CROSS_BACKEND_CONTRACT.md`](CROSS_BACKEND_CONTRACT.md) §2.2, every mounted brick explicitly carries its physical **regime**:
- **`resident_exact`** (Contract Tier-1): Checkpointed L1 resident slot with in-place `patch_brick()` and `+256t` BPE-valid slack (`kvlink-daemon`).
- **`modular_kvb`** (Contract Tier-2): Independently compiled `.kvb` / `KVB2-FP8` brick relocated via SM120 RoPE (`Helios :8010`, `0.3–1.3 ms`) or `DECAY_BLEND` (`kvlink-daemon`, `~100 ms`).
- **`prompt_assembled`**: Standard prompt concatenation fallback (`OpenAIFallbackAdapter`) — explicitly declares `capabilities().supports_kv_extract = False` and requires explicit `egress_allowed` policy for non-localhost endpoints.

### 4.2 Brick Roles (Logical Placement Within a Lens)

| Role | Purpose | Placement | Mutation & Eviction Semantics |
| :--- | :--- | :--- | :--- |
| **`T0` Anchor** | In-domain structural index or story bible (`>= 512t`, Law #1) | Pinned at `pos = 0` | Patched in-place on `resident_exact` or re-extracted on `modular_kvb`; never auto-evicted. |
| **`T1` Reference** | Mounted source files, prior chapters, character sheets, live MCP resources | Slots `1..N-1` | Evicted via exact `sl_{brick_id}_` prefix (never ambiguous prefix match!); swapped mid-bus via RoPE. |
| **`T2` Hot Dock** | Active editor entity (Law #8 Open-Tab Last) | Mounted **last** before Join-Table | Rebuilt/patched on save against an incremented `bus_revision`; active streams stay pinned to their starting `bus_revision`. |
| **`T3` Ephemeral** | Separate tool-output bricks (never inlined mid-tape if evictable) | Dedicated trailing brick slot | Evicted by **(a) user-turn TTL (`default = 2`)**, **(b) same-tool supersession** (keyed on `(tool_name, normalized_args)`), or **(c) token pressure**, leaving a 1-line tombstone with Vault recall ID. |
| **`T4` Vault** | Archived verbatim episodes, unmounted files, evicted `T3` outputs | Unmounted (`0` active GPU tokens) | Verbatim text + cached brick handle; recalls onto GPU bus in `~0.3–1.3 ms`. Note: eviction drops from active GPU context, not cryptographic erasure from transcript/Vault. |

### 4.3 Brick Identity & `KVBackendAdapter` Protocol

Every extracted brick is keyed by a deterministic digest:
`brick_key = sha256(brick_id, content_sha256, model_id, tokenizer_sha, primer_sha, core_parameters_json)`.

```python
class KVBackendAdapter(Protocol):
    name: str
    def capabilities(self) -> dict:
        """Returns {supports_kv_extract, supports_resident_patch, supports_evict,
        supports_vram_map, supports_shared_prefix_fork, max_output_tokens, is_local_only}."""
    def health(self) -> dict: ...
    def tokenize_count(self, text: str) -> int: ...
    def vram_map(self) -> dict: ...
    def extract_brick(self, brick_key: str, body_text: str, system_prompt: str, primer_text: str | None) -> dict: ...
    def patch_brick(self, brick_id: str, new_body_text: str) -> dict: ...
    def mount_bus(self, brick_keys: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict: ...
    def evict_brick(self, exact_brick_id: str) -> dict: ...
    def cancel_generation(self, request_id: str) -> bool: ...
    def stream_completion(
        self,
        model_id: str,
        messages: list[dict],
        checkpoint_id: str | None,
        tail_only: bool,
        max_tokens: int,  # kernel refuses if model cannot honor >= 65536 for thinking models
        core_parameters: dict | None = None,
    ) -> Iterator[dict]: ...
```

- **Split Compare + LoRA Invariance:** Varying LoRA scale across parallel Split Compare lanes is **only** permitted under the verified Gate-1 regime (*base KV prefix compiled at `lora_scale = 0.0` + reader-side No-MoE adapter applied exclusively during decode*, `KL = 0.000000` on base KV). Adapters must never write LoRA-contaminated states into shared base bricks. On `llama-server`, `dpo_scale` (`0.00–0.60`, default `0.35`) is hot-adjustable per request; on Flare/Helios pre-compiled CUDA-graph cores, `GET /v1/models` advertises `flare.core_parameters` and Studio exposes the honest capability (`supports_live_dpo_scale`) without faking runtime hot-swap.

### 4.4 Physical Residency, 3-Tier Memory Telemetry & Helios M2 Offload Contract

Studio strictly separates **Semantic Role** (`T0`–`T4` — how the model uses a brick) from **Physical Residency** (where tensors live):

| Residency | Location | How Studio Tracks It |
| :--- | :--- | :--- |
| **`VRAM_ACTIVE`** | Mounted on GPU 0 attention bus | Active bus list + `GET /v1/kv/bricks` (`tier: "vram"`). |
| **`VRAM_WARM`** | Extracted in GPU KV arena, off active bus | `GET /v1/kv/bricks` (`tier: "vram"`, unmounted) + persisted external Vault (`~/.local/state/kvlink/vault_<ws_sha>.json`). |
| **`RAM_WARM`** | Host DDR5 offload cache (DMA VRAM ↔ RAM) | Enabled when backend exposes `POST /v1/kv/offload` (`target: "ram"`) & `POST /v1/kv/reload`; strictly respects the `14 GiB` host `MemAvailable` floor **and** the Helios Linux cgroup `memory.max` (`swap=0`). |
| **`NVME_COLD`** | Immutable `.kvb2` on `$KVLINK_WEIGHTS_DIR` | Enabled only with `immutable: true` + human confirm gate + rolling 24h SSD TBW cap (`tbw_24h_bytes / tbw_24h_cap_bytes`); **never** spills rapid mutable `T2` editor edits to consumer NVMe. |
| **`TEXT_ONLY`** | Uncompiled source/receipt on disk | Compiles on demand; supports `subdoc` slicing for large (>80 KB) JSON receipts/traces. |

- **Helios Studio M2 HTTP Contract (Capability-Probed):**
  - `GET /v1/kv/bricks` → `{ bricks: [{ brick_id, tier, n_tokens, n_pages, orig_pos_offset, vram_bytes, ram_bytes, disk_bytes, state_slot_id, checkpoint_id, aligned_64, core_parameters_digest }], arena: { total_pages, free_pages, prefix_cached_pages, snapshot_backing_pages, kvlink_brick_pages, kvlink_brick_count }, tbw_24h_bytes, tbw_24h_cap_bytes }`.
  - `POST /v1/kv/offload` (`{ brick_ids, target: "ram"|"nvme", immutable: true }`) and `POST /v1/kv/reload` (`{ brick_ids }`).
  - **Live Over-Thinking Sensor (`5.25 KiB`):** Requests pass `include_loop_telemetry: true` on `/v1/chat/completions` and stream `kvlink_loop: { p_loop, peak_p_loop, consec_hits, triggered, source, mode, reasoning_tokens }` into the chat telemetry footer alongside `H20`.
- **Telemetry Honesty & Provenance:** Every memory bar segment in the 3-tier KV Inspector (GPU 0 VRAM Arena, Host DDR5 + Helios Cgroup, NVMe storage + 24h TBW) carries an explicit provenance tag (`measured` | `derived` | `fallback` | `unavailable`), reads exact Helios `n_tokens` / `n_pages` (never silent `len/3.8` estimates), separates `snapshot_backing_pages` from active in-flight pages (zero double-counting), and never fabricates hardcoded capacities when `/metrics` or `nvidia-smi` fails.
- **Stable `T0` Primer vs. Patchable Slot-0 Map:** Brick extraction cache keys use a **stable** domain primer hash so mounting or evicting one file does not cascade-invalidate every other brick's key or leave orphan revisions in Helios; mutable file/symbol maps live in the patchable Slot-0 `repo_map` (Law #6).

---

## 4.5 External Derived Catalog & Context Query Engine (`kvlink/studio/catalog.py`)

To answer questions across active/warm bricks, graph edges, and heterogeneous benchmark receipts (e.g. `experiments/results/stage*.json` and 94-task SWE-bench sweeps) without exposing raw SQL or leaking denied artifacts:

1. **External Derived SQLite Store:** Lives **outside** the workspace (`~/.local/state/kvlink/catalog_<ws_sha>.db`), while `.kvstudio/**` is denied to agents in Layer 1 Guardrails. Denied files and tags are **never ingested**; tightening guardrails immediately purges newly denied rows.
2. **One Unified Typed JSON Query Plan (Zero Raw Agent SQL):**
   - Schema: `{ from: "bricks"|"benchmarks"|"residency"|"edges"|"facts", where: [...], hops: {...}|null, group_by: [...], agg: [...], sort: [...], limit: int<=200 }`, executed with parameterized SQLite queries + `set_progress_handler` deadline (`0.5s`).
   - **Agent Front Door (Kernel Core Tools — NOT WebMCP):**
     - `catalog.query(plan)` — read-only, always returning `n` and `seed` beside benchmark metrics and landing compact results in an ephemeral `T3` brick (`ttl=2`).
     - `kv.apply_ids(action, ids, tier, target)` — **separate** mutating tool taking explicit resolved IDs (capped per call, single-use `(call_id, args_sha256)` approval-gated; `NVME_COLD` writes always confirm). Action pipes are prohibited inside `catalog.query`.
   - **Human Front Door (Splunk/KQL Pipe DSL):** Compiles human pipe queries (`from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 10`, `from:benchmarks | stats avg(mean_gen) by arm`, `residency:vram_active,vram_warm | sort -tokens`, `from:bricks | where path ~ ecs | hops(1, imports)`) directly to the exact same typed JSON plan (zero `eval()`), replacing hazardous `-brick` substring chat sniffing with `/kql` and `/unmount <exact_id_or_path>`.
3. **Heterogeneous Receipt Flattening (`json_tree`) + Canonical Alias Map:**
   - Flattens every allowed JSON receipt generically into `facts(source_id, json_path, val_type, num_val, text_val)` indexing **typed scalars and clipped strings (`<= 240` chars) ONLY** — never ingesting raw multi-100 KB model outputs (eliminates prompt injection & catalog bloat).
   - Maps heterogeneous benchmark keys (`pass_rate`, `mean_gen`, `max_gen`, `cutoffs`, `n`, `seed`, `gold`, `ttft_ms`, `compose_ms`, coercing `"9/12 (75.0%)"` fractions) through one human-owned canonical alias map + exposes a live `/api/studio/catalog/coverage` report of mapped vs. unmapped files.

---

## 5. Layer 1: Reference Monitor & Network Security

### 5.1 Two-Tier Tighten-Only Policy

1. **User Security Floor (Outside Workspace):** `~/.config/kvlink/studio_floor.json` (human-owned; built-in safe defaults if absent):
   - Always denies `.env*`, `**/*.pem`, `**/*.key`, `**/.npmrc`, `**/secrets/**`, `.git/**`, `.kvstudio/**`.
   - Default file mode: `ro` for workspace text files, `deny` for hidden dotfiles unless explicitly allowed.
   - Egress policy: `allow_remote_egress: false` by default (blocks cloud API fallback unless human enables).
2. **Workspace Policy (`.kvstudio/guardrails.json`, Tighten-Only):**
   - Merged via strict lattice **`deny > confirm_write > ro > rw`** and **`deny > confirm > auto`**.
   - **Deny-wins precedence:** If *any* rule matches `deny`, the resource is denied regardless of rule order.
   - A workspace policy can tighten `src/migrations/**` from `rw → confirm_write` or deny `notes/ending_spoilers/**`, but can **never** weaken a user-floor `deny` or promote a `confirm`/`deny` WebMCP tool to `auto`.

### 5.2 Hardened Kernel & HTTP Invariants

1. **Symlink-Safe Path Resolution & Containment:** Resolve canonical paths against `workspace_root`; open files using `O_NOFOLLOW` along path components (and `openat2` / `RESOLVE_BENEATH` where available on Linux) to prevent TOCTOU symlink swaps.
2. **Zero Existence Oracle:** Denied and non-existent paths return the exact same `404 {"error": "Not found"}` to agents and untrusted skins; denied paths are omitted from listings and graph queries.
3. **External Append-Only Audit Log:** Guardrail denials, policy merges, approvals, and WebMCP dispatches log to `~/.local/state/kvlink/studio_audit.jsonl` (outside the workspace so default `ro` cannot read it).
4. **Localhost Anti-Rebinding & Anti-CSRF:**
   - Validate `Host` against `{"127.0.0.1:<port>", "localhost:<port>"}` on **every** HTTP request (including `GET` and SSE).
   - Reject `Origin: null` and any non-localhost `Origin` on mutating requests.
   - Require `Content-Type: application/json` on all JSON `POST`/`PUT` endpoints (defeats cross-site form-POST CSRF).
   - Serve the Studio shell with strict CSP (`default-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:`) and preview iframes with `sandbox="allow-scripts"` + `connect-src 'none'` to block remote Markdown/HTML exfiltration beacons.
5. **Principal-Bound Approvals:** Every `confirm`-tier action creates a server-side pending record keyed by `(call_id, args_sha256, session_id)` (single-use, short TTL). Approval UI renders strictly in host shell chrome outside any skin DOM and posts `X-Studio-Human-Token` + `call_id` + `args_sha256`.
6. **Security Tags Never Read From Agent-Writable Frontmatter:** Authoring tags (`pov`, `characters`, `status`) live in Markdown frontmatter; security restrictions (`rules` with the mode `deny`, `locked_paths`, `deny_tags`, and `locked_lenses` in `lens_policy`; the older name `deny_paths` is read as deny rules) live **only** in human-controlled Guardrails — an agent with `rw` on `chapters/**` cannot strip its own spoiler shield.

---

## 6. Layer 2: Domain-Agnostic Knowledge Graph & `DomainIndexer`

### 6.1 Clean Separation: Entities vs. Lenses vs. Skins

- **Entities** (`.kvstudio/entities/*.json` or parsed from Markdown YAML frontmatter) hold stable `id` (UUID/hash-based, never colliding on basename like `query.py`), `kind`, `title`, `uri`, `tags`, `meta`, and optional `body_sha256` (so editing frontmatter metadata doesn't invalidate the compiled KV brick!). **No `tier_hint` on entities** — tier assignment belongs strictly to the active Lens.
- **Kind & Relation Registries:** Each skin/domain declares `kinds` (with `meta` JSON Schema) and `relations` (`{rel, from_kinds, to_kinds, inverse}` — e.g. `character —appears_in→ scene` with inverse `has_character`, `chapter —contains(order)→ scene` for drag-reorderable outlines).
- **Lenses** (`.kvstudio/lenses/<id>.json`) define `anchor_ids`, `mounted_ids`, `hot_id`, `auto_mount_neighbors`, and declarative JSON `curator_rules` (no `eval`!). **No hardcoded `skin` coupling** — any compatible skin can display any Lens.
- **Derived vs. Authored Split:** Auto-extracted import graphs live in local cache (`.kvstudio_cache/derived_graph.json`); only human-authored entities/edges/lenses live in Git.
- **Revision-Checked Mutations:** `files.write(path, content, base_rev)` and `kv.exciseRange(entity_id, start, end, base_rev)` reject stale edits cleanly if the document changed since read.

### 6.2 Pluggable `DomainIndexer` Seam

Instead of forcing prose through Python's `ast` parser (which drops `#` Markdown headings!), Layer 2 dispatches per-entity indexing through a `DomainIndexer` registry (`kvlink/studio/indexers.py`):
- **`CodeDomainIndexer`:** Uses `kvlink/join_table.py` AST/regex symbol & import extraction for `.py`, `.js`, `.ts`, `.rs`, `.c`, `.cpp`, `.cu`.
- **`MarkdownProseIndexer`:** Parses YAML frontmatter (`id`, `title`, `pov`, `characters`, `location`, `status`), preserves `#`/`##`/`###` Markdown headings as structural anchors in Brick 0 & the Back Join-Table, and extracts word count + leading synopsis lines!

---

## 7. Layer 3: Pluggable Skins, Microfrontends & WebMCP

### 7.1 Single Entry Point + Shared View Primitives (`studio-sdk.js` v1)

Every skin exports **one** standard entry point (`export function mount(sdk) { ... return { unmount() {} }; }`) and ships with `studio/sdk.d.ts`, `studio/SKIN_CONTRACT.md`, `studio/skins/_template/`, and `python3 -P -m kvlink.studio.validate_skin <skin_dir>`.

To make one-shot agent skin authoring effortless, `sdk.ui` provides reusable built-in primitives (with KV gutter & selection bindings built in):
- `sdk.ui.tree(container, { query, onSelect })` — hierarchical binder/file tree with live `T0/T1/T2/T4` indicators and guardrail lock icons.
- `sdk.ui.editor(container, { entityId, onSave })` — code/prose editor with line numbers, live KV status gutter, `Ctrl+S` → Hot `T2` sync, and selection → KV page highlighting.
- `sdk.ui.cards(container, { query, onReorder })` — corkboard / Kanban card grid backed by `contains(order)` edges.
- `sdk.ui.preview(container, { mode: 'html' | 'markdown' | 'typeset', content })` — sandboxed CSP-locked live HTML/Markdown/Book preview.
- `sdk.ui.kvInspector(container)` — our `64`-tok **Block Explorer** + **96 GiB GPU VRAM Map** docked cleanly as an on-demand workbench tab.

### 7.2 WebMCP Concurrency, Namespace Enforcement & Generic Core Tools

- **Generic Core UI Tools** (registered by the Studio shell so skins don't reinvent them): `ui.focus_entity(entity_id)`, `ui.highlight_lines(entity_id, start_line, end_line)`, `ui.set_preview(mode, content_or_entity_id)`, `kv.highlight_pages(brick_id, page_start, page_end)`.
- **Skin-Specific Namespaced Tools:** A skin with `webmcp_namespace: "book"` may **only** register `book.*` tools; attempts to register `ui.*`, `kv.*`, or `studio.*` are rejected by the kernel.
- **Sequential Turn Execution & Undo Groups:** Multiple tool calls emitted in one model turn execute sequentially in emitted order under one Undo group, coalescing KV mutations into one GPU recompose at the end. Any `confirm`-tier call gates itself and subsequent calls until approved; first failure stops the sequence cleanly.

---

## 8. Milestones & Adversarial Verification Gates

| Milestone | Scope | Verification Gate |
| :--- | :--- | :--- |
| **M1 — Hardened Kernel + Guardrails + `code_ide` Skin + `chronicler` Thin Proof + Validator** | `kvlink/studio/` (Reference Monitor `guardrails.py`, `graph.py`, `indexers.py` [Code + MarkdownProse], `adapters.py` [Helios + OpenAI fallback], `kernel.py`, `server.py`) + `studio/` (3-pane shell, `studio-sdk.js`, `sdk.d.ts`, `SKIN_CONTRACT.md`, `validate_skin.py`, `skins/code_ide/`, `skins/_template/`) + `tests/test_studio_unit.py`. | **G1 (Adversarial + Live GPU 0):** Zero-GPU unit suite passes including: deny-wins, tighten-only repo floor, symlink escape, identical 404 oracle, Host rebinding, `Origin: null`, non-JSON form-POST CSRF, WebMCP namespace hijack, forged/replayed approval, `ch1` vs `ch14` evict non-collision, `T3` TTL + supersession, and `MarkdownProseIndexer` preserving `#` headings; live GPU 0 test verifies editor save → Hot `T2` sync + WebMCP `ui.focus_entity` + live HTML preview. |
| **M2A — Memory Telemetry, Context Query Engine & Mythos 5.2 Hardening** | External derived SQLite catalog (`catalog.py`), `json_tree` receipt flattener + canonical alias map, typed JSON Query Plan (`catalog.query` + human KQL pipe DSL + separate `kv.apply_ids`), 3-bar KV Inspector w/ hover tooltips & provenance tags (GPU VRAM + Helios `28 GiB` cgroup / Host RAM `14 GiB` floor + NVMe TBW), Helios M2 contract probe (`GET /v1/kv/bricks`, `POST /v1/kv/{offload,reload}`, `kvlink_loop`), live `dpo_scale` capability control, stable `T0` primer, persisted external Vault, `subdoc` trace bricks, `.kvstudio/**` deny, `kv.*` namespace reservation, and filtered graph edges. | **G2A (3 Mandatory Mythos 5.2 Gates + Live GPU 0):** (1) **Noninterference:** agent-visible `catalog.query`, coverage, graph, and state outputs byte-identical with/without denied twin artifacts; (2) **Stale Canary:** file edit or policy tightening immediately updates/purges query results; (3) **Telemetry Reconciliation:** 3-bar segment totals reconcile cleanly with zero `snapshot_backing_pages` double-counting and zero silent fake fallbacks. |
| **M2B — Full `chronicler` Book Skin + Sandboxed Iframe Microfrontend Host** | `studio/skins/chronicler/` (Binder, Corkboard w/ `contains(order)`, Character/Location edges, Spoiler Shield lens, Typeset Preview, `book.*` WebMCP tools) + `<iframe sandbox="allow-scripts">` host with `MessageChannel` SDK proxy & separate-origin CSP. | **G2B:** Fresh coding agent builds/extends a skin from `SKIN_CONTRACT.md` with zero kernel edits; Spoiler-Shield lens blocks denied twist files from GPU VRAM (`0` ghosts on live WARMIND); sandboxed iframe cannot read session token or host DOM. |
| **M3 — OS-Sandboxed MCP Client (`stdio` + Streamable HTTP) + Shared-VRAM Split Compare** | Sandboxed MCP tool/resource client (ephemeral `T3` tools + live `T1` resource bricks) + Gate-1 Shared-VRAM Split Compare (`2–4` concurrent lanes sharing base KV prefix). | **G3:** Live MCP resource updates patch `T1` in-place; sandboxed MCP/terminal cannot read denied paths or unauthenticated `:8010`; Shared-VRAM Split completes 2+ concurrent lanes on GPU 0. |

---

## 9. Decisions Locked From Mythos 5.2 Architectural Review

1. **WebMCP Concurrency:** Sequential execution in emitted order grouped into one per-turn Undo entry (never advertised as an atomic rollback transaction); KV mutations coalesce into one mount at turn end; `confirm` gates itself + remaining calls.
2. **`T3` Ephemeral Eviction:** User-turn TTL (`default = 2`) **plus** same-tool supersession keyed on `(tool_name, normalized_args)` **plus** token-pressure eviction, leaving a 1-line tombstone with Vault recall ID.
3. **Frontmatter Single Source of Truth:** Markdown YAML frontmatter is the sole source of truth for file-backed authored metadata (`id`, `title`, `pov`, `characters`), hashed separately from body text so metadata edits don't rebuild GPU KV bricks. Security deny rules never come from agent-writable frontmatter.
4. **Iframe vs. Module Trust:** Host decides trust — only installed built-in skins run as `module`; workspace/agent-authored skins run in sandboxed iframes with `connect-src 'none'` until explicitly promoted by the human.
5. **Localhost Boundary:** `Host` allowlist + `Origin` check (rejecting `null`) + `Content-Type: application/json` + `SameSite=Strict` session auth on every mutating endpoint, with separate per-action `(call_id, args_sha256)` approval binding in shell chrome.
