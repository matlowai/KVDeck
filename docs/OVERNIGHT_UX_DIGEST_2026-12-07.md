# KVLink Studio — Overnight UX Digest (`2026-12-07`)

- **Branch:** `ux/overnight-studio-m2b-2026-12-07` (pushed to `origin`; `main` left untouched at `ca6b732` for clean morning review & merge)
- **Live Local Workbench:** `http://127.0.0.1:8770/` (already restarted with all 5 overnight milestones loaded in `Sage Light` default!)
- **GPU Footprint:** **100% Zero-GPU** all night (zero added load/heat while GPU 0 ran Phase A + Harbor FeatureBench/TB2.1 and GPU 1 ran Stages 29–32)
- **Final Verification:** **`52/52` unit & security tests PASS** (`44/44` `tests/test_studio_unit.py` + `8/8` `tests/test_kvlink_unit.py`), **`4/4` `validate_skin.py` PASS**, **`0` console errors & `0` failed HTTP requests** across `50/50` browser checks.

---

## Shipped Overnight Milestones (`UX-1` → `UX-5`)

### `UX-1` — Full `chronicler` Book / Novel / Worldbuilding Skin (`87034e8`)
- **Files:** `studio/skins/chronicler/{manifest.json,skin.js,styles.css}`, `kvlink/studio/{graph.py,guardrails.py,kernel.py,server.py}`
- **What's new:**
  - 4-tab manuscript workbench: **Manuscript (`binder`)** with collapsible folder/frontmatter outline & distraction-free serif/sans editor + YAML Frontmatter Inspector, **Corkboard (`corkboard`)** with `←`/`→` + HTML5 drag-and-drop reordering backed by `contains(order)` edges (`POST /api/studio/graph/reorder`, human-token guarded + undoable), **Typeset Preview (`typeset`)** adapting across all 4 Studio themes, and **Lore & Spoiler Shield (`lore`)** displaying character/location links + Layer 1 Spoiler-Shield locks.
  - Strict `book.*` WebMCP namespace (`book.open_scene`, `book.highlight_passage`, `book.toggle_corkboard`, confirm-gated `book.reorder_scenes`) + `_is_file_tag_denied_for_agent()` enforcing uniform `404` noninterference for `spoiler_locked` scenes.
  - Zero hardcoded colors — 100% Studio CSS variable parity across `Sage Light`, `Evergreen Dark`, `Midnight`, and `Manila Paper`.

![KVLink Studio Chronicler Manuscript Skin in Sage Light](assets/studio_sage_chronicler.png)

---

### `UX-2` — Hardened Sandboxed Iframe Microfrontend Host + `graph_explorer` Skin (`de6b549`)
- **Files:** `studio/skins/graph_explorer/{manifest.json,index.html}`, `studio/{studio-sdk.js,shell.js,SKIN_CONTRACT.md,sdk.d.ts,validate_skin.py}`, `kvlink/studio/{server.py,kernel.py,guardrails.py}`
- **What's new:**
  - Strict server-side CSP on iframe skins: `sandbox allow-scripts; default-src 'self' 'unsafe-inline'; connect-src 'none'; img-src 'self' data: blob:; form-action 'none'; frame-ancestors 'self'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and zero `X-Studio-Human-Token` injection.
  - Capability-scoped `MessageChannel` JSON-RPC bridge (`kvlink:studio:init` + `sanitizeStateForIframe()` stripping audit/guardrail/token secrets) + live `state_changed`, `theme_changed`, `tab_changed`, and `webmcp_invoke` pushes.
  - Interactive **`Knowledge Graph [Sandbox]`** microfrontend skin rendering a deterministic clustered SVG Knowledge Graph of workspace entities/edges with pan/zoom/fit, KV-tier node coloring, 1-hop neighbor highlighting, and `graph.*` WebMCP tools (`graph.focus_node`, `graph.filter_kind`) — verified cross-origin opaque sandbox isolation in live browser check!

![KVLink Studio Sandboxed Iframe Knowledge Graph Skin in Sage Light](assets/studio_sage_graph_sandbox.png)

---

### `UX-3` — `⑂ Split Swarm` Multi-View Compare + Per-Language `5.25 KiB` Detector Profile + Phase A / Harbor KQL (`977141c`)
- **Files:** `kvlink/studio/{adapters.py,catalog.py,kernel.py,server.py}`, `studio/skins/code_ide/{manifest.json,skin.js,styles.css}`, `studio/{index.html,shell.js,styles.css,studio-sdk.js,sdk.d.ts}`
- **What's new:**
  - **`⑂ Split Swarm` 5th Workbench Tab in `code_ide`:** `POST /api/studio/swarm/{plan,fanout,promote}` supporting GPU 0's empirically validated **`Full + Trim (Phase A Winner)`** preset (`v0_rank1_last`, `v1_rank2_last`, `v3_trim_top4` with exact `-XX% trimmed` math), **`4-Way Reorder`**, **`DPO Scale A/B`**, and `custom` (`<= 4` lanes, hard `max_tokens >= 65536` floor, strict guardrail filtering across every lane, 1-click **`★ Promote Winner`** / **`⑂ Fork Winner`** with full Undo).
  - **Per-Language `5.25 KiB` Over-Thinking Detector Profile (`#loop-profile-select`):** `auto` (infers `python` / `js-ts` / `rust` from mounted bricks) or manual override right beside the `p_loop` pill, passed cleanly in `HeliosAdapter` chat telemetry.
  - **Phase A Factorial + Harbor FeatureBench / Terminal-Bench 2.1 + `ood28` KQL Support:** Added **`Phase A / Swarms`** quick preset chip in KV Inspector (`16` real rows in **`0.62 ms`**, including `8` rows from GPU 0's new `swebench_phaseA_factorial8_graded.json` and `4` `featurebench` rows!).

![KVLink Studio Split Swarm Multi-View Compare Tab in Sage Light](assets/studio_sage_split_swarm.png)

---

### `UX-4` — Visual Fork-Tree, Named Context Snapshots + Diff & `Ctrl+K` Command Palette (`b9afbe4`)
- **Files:** `kvlink/studio/{kernel.py,server.py}`, `studio/{index.html,shell.js,styles.css,studio-sdk.js,sdk.d.ts}`
- **What's new:**
  - **Visual Fork-Tree (`Threads` Rail):** Nested parent → child hierarchy with tree connectors, fork-point badges (`↳ @T<n>`), inline rename (`✎`), and 1-click `⑂ Fork` on any branch.
  - **Named Context Snapshots & Inline Diff (`KV / Lenses` Rail):** Externally persisted snapshots (`snapshots_<ws_sha>.json` outside workspace), 1-click **`📸 Snapshot`**, **`Restore`** (undoable!), **`Diff`** (showing `+ added`, `- removed`, `⇅ reordered`, `Δ tokens` with full Layer 1 Guardrail noninterference), and `✕` delete.
  - **Instant `Ctrl+K` / `Cmd+K` Command Palette (+ Topbar `⌘K`):** Fuzzy search across Quick Actions, Skins, Themes, Lenses & Snapshots, KQL Presets, and Workspace Files (`Enter` opens, `Shift+Enter` mounts `T1`).

![KVLink Studio Ctrl+K Command Palette over Fork-Tree and Snapshots in Sage Light](assets/studio_sage_cmd_palette.png)

---

### `UX-5` — Honest WIP Framing, 4-Theme Visual Audit & Morning Packaging
- Updated `docs/index.html` (Section 05 Loop Sensor & Section 07 Query-Side Calibration) with upfront, disarmingly honest **Early Experimental Research Prototype (WIP)** notes mirroring the HF Model Card updates (`n=6`–`12` small-sample caveat, `KL = 0.000000` plumbing invariance by construction, active per-language `Python`/`JS-TS`/`Rust` `5.25 KiB` heads & larger-N OOD validation).
- Audited all 4 themes (`Sage Light`, `Evergreen Dark`, `Midnight`, `Manila Paper`) in a real `1540×960` browser with **0 console errors** and **0 failed HTTP requests** across `50` requests.

---

## Suggested Morning Next Steps
1. **Kick the tires live at `http://127.0.0.1:8770/`:** Try `Ctrl+K`, switch skins (`Code IDE` ↔ `Chronicler Manuscript` ↔ `Knowledge Graph [Sandbox]`), test `Phase A / Swarms` in KV Inspector KQL, and run a real 3-lane **`Full + Trim`** fanout in **`⑂ Split Swarm`** once GPU 0 has a free slot.
2. **Review & Merge PR:** Open or merge `ux/overnight-studio-m2b-2026-12-07` → `main` when ready.
3. **Next High-Leverage UX Wave (`UX-6` — "Local Pro Mode" on `⑂ Split Swarm`):** Wire GPU 0/1's 2026 arXiv synthesis directly into `Split Swarm` — live **PreG early branch pruning** + **V1-Infer Swiss pairwise picker** + **Idle-Window Second Thought** during test runs!
