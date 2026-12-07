# KVLink Studio Skin Authoring Contract

Any coding agent or developer can build a complete domain workspace skin (e.g., Scrivener novel studio, scientific notebook, financial modeler) in **one folder** with **zero build step** (plain ES modules + CSS).

## 1. Directory Layout

- Built-in skins live in `studio/skins/<skin_id>/`
- Workspace/third-party skins live in `<workspace>/.kvstudio/skins/<skin_id>/` *(host automatically forces `isolation: "iframe"` for workspace/external skins)*

```text
studio/skins/<skin_id>/
├── manifest.json     # Identity, tabs, declared WebMCP namespace(s), isolation mode
├── skin.js           # Module entry: exports `mount(sdk, container, ctx) -> { unmount() }`
├── styles.css        # Scoped CSS using Studio CSS custom properties
└── preview.html      # Required when isolation == "iframe"
```

## 2. `manifest.json` Schema

See `studio/sdk.d.ts` for full TypeScript definitions:
- `id`: lowercase slug (`^[a-z0-9][a-z0-9_-]{1,39}$`)
- `isolation`: `"module"` (built-ins only) or `"iframe"` (sandboxed microfrontend)
- `webmcp_namespace` (string) or `webmcp_namespaces` (array of strings): **Required** to register WebMCP tools. The kernel rejects any tool whose `<ns>.*` prefix is outside your declared namespace, and reserves `studio.*`, `fs.*`, `kernel.*`, and `guardrails.*`.
- `slots.workbench_tabs`: non-empty array of `{ id, label, icon }`.

## 3. Lifecycle (`skin.js`)

```javascript
export async function mount(sdk, container, { manifest, activeTabId }) {
  // 1. Render workbench panels into `container`
  // 2. Register WebMCP tools in your declared namespace via `sdk.webmcp.registerTool(...)`
  // 3. Subscribe to reactive state (`sdk.subscribe`) and tab switches (`sdk.ui.onLocal("tab_changed", ...)`)
  return {
    unmount() {
      // Clean up subscriptions & DOM listeners
    },
  };
}
```

## 4. Security Rules (Enforced by Kernel)

1. **Never access `X-Studio-Human-Token`** — skins have zero access to the human token; privileged guardrail mutations and approval cards live strictly in host shell chrome.
2. **Namespace isolation** — registering a tool outside `manifest.webmcp_namespace` (e.g., trying to hijack `ui.open_file` from a `book` skin) is deterministically rejected and audit-logged.
3. **Preview sandboxing** — any user HTML/Markdown preview must render in `<iframe sandbox="allow-scripts">` with a strict CSP blocking external beacons.

## 5. Validation Gate

Always validate a new skin before shipping:

```bash
python3 studio/validate_skin.py studio/skins/<skin_id>
```
