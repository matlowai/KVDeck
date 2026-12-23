# KVDeck Studio Skin Authoring Contract

Any coding agent or developer can build a complete domain workspace skin (e.g., Chronicler novel studio, Knowledge Graph explorer, scientific notebook, financial modeler) in **one folder** with **zero build step** (plain ES modules + CSS, or a self-contained sandboxed iframe HTML microfrontend).

## 1. Directory Layout

- Built-in skins live in `studio/skins/<skin_id>/`
- Workspace/third-party skins live in `<workspace>/.kvstudio/skins/<skin_id>/` *(host ALWAYS forces `trust_mode = "iframe"` regardless of what the manifest declares)*

```text
studio/skins/<skin_id>/
├── manifest.json     # Identity, tabs, declared WebMCP namespace(s), runtime/isolation mode
├── skin.js           # Module entry (built-in module skins): exports `mount(sdk, container, ctx) -> { unmount() }`
├── styles.css        # Scoped CSS using Studio CSS custom properties (module skins)
└── index.html        # Self-contained entry required when runtime/isolation == "iframe"
```

## 2. `manifest.json` Schema

See `studio/sdk.d.ts` for full TypeScript definitions:
- `id`: lowercase slug (`^[a-z0-9][a-z0-9_-]{1,39}$`)
- `runtime` / `isolation`: `"module"` (trusted built-ins only) or `"iframe"` (sandboxed microfrontend)
- `iframe_entry`: **Required** for `"iframe"` skins (e.g. `"index.html"`).
- `webmcp_namespace` (string) or `webmcp_namespaces` (array of strings): **Required** to register WebMCP tools. The kernel rejects any tool whose `<ns>.*` prefix is outside your declared namespace. Reserved kernel namespaces (`studio`, `fs`, `kernel`, `guardrails`, `catalog`, plus `ui` and `kv` for iframe skins) are strictly blocked.
- `slots.workbench_tabs` (or `tabs`): non-empty array of `{ id, label, icon }`.

## 3. Module Skin Lifecycle (`skin.js`)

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

## 4. Authoring Sandboxed Iframe Microfrontends (`runtime: "iframe"`)

Sandboxed iframe skins run inside `<iframe sandbox="allow-scripts" referrerpolicy="no-referrer">` served with a strict CSP:

```text
Content-Security-Policy: sandbox allow-scripts; default-src 'self' 'unsafe-inline'; connect-src 'none'; img-src 'self' data: blob:; form-action 'none'; frame-ancestors 'self'
```

Because `connect-src 'none'` and the opaque sandbox origin block direct network fetches and DOM/storage access, iframe skins MUST be self-contained (inline CSS + JS, zero `http://`/`https://` CDN links) and communicate exclusively over the host-transferred **`MessageChannel` JSON-RPC bridge**.

### 4.1 Handshake (`kvlink:studio:init`)

```javascript
let hostPort = null;

window.addEventListener("message", (ev) => {
  const msg = ev.data || {};
  if (msg.type !== "kvlink:studio:init" || !ev.ports?.[0]) return;
  hostPort = ev.ports[0];
  document.documentElement.dataset.theme = msg.theme || "sage-light";
  // msg.manifest, msg.activeTabId, msg.state (sanitized read-only snapshot)
  hostPort.onmessage = handleHostMessage;
  hostPort.start();
});
```

### 4.2 Allowed JSON-RPC Methods (Iframe → Host)

Send `{ type: "rpc_request", id, method, params }` on `port2`; receive `{ type: "rpc_response", id, ok, result, error }`:

| Method | Params | Notes |
| --- | --- | --- |
| `files.list` | `{ prefix? }` | Guardrail-filtered (`actor="agent"`) |
| `files.read` | `{ path }` | Guardrail-filtered (`actor="agent"`, zero existence oracle) |
| `graph.get` | `{}` | Guardrail-filtered entities & edges (`actor="agent"`) |
| `catalog.query` | `{ plan?, kql?, refresh? }` | Read-only derived SQLite catalog query (outside skins: `actor="agent"`) |
| `kv.mountFile` | `{ path, tier? }` | Mount workspace file (`T1` or `T2`) from human UI click |
| `kv.evict` | `{ brickId }` | Evict mounted brick to `T4` Vault |
| `ui.openFile` | `{ path, switchToIde? }` | Emit local `open_file` (optionally switch to `code_ide`) |
| `ui.toast` | `{ message }` | Display host shell breadcrumb toast |
| `webmcp.registerTool` | `{ tool: { name, description, inputSchema, risk? } }` | Must start with `<manifest.webmcp_namespace>.` and NEVER use `ui\|kv\|studio\|fs\|kernel\|guardrails\|catalog` |

### 4.3 Host Push Events (Host → Iframe)

- `{ type: "state_changed", state }` — sanitized read-only state (`activeBricks`, `vaultBricks`, `lenses`, `activeLens`, `busRevision`, `skinId`, `perfSummary`, `adapter: { live, adapter, model_id }`). Never includes `recentAudit`, guardrail internals, or tokens.
- `{ type: "theme_changed", theme }` — sync `document.documentElement.dataset.theme` across all 4 themes (`sage-light`, `evergreen-dark`, `midnight`, `manila`).
- `{ type: "tab_changed", tabId }` — sync active workbench tab.
- `{ type: "webmcp_invoke", reqId, name, arguments }` — invoke a registered `<namespace>.*` tool; reply on `port2` with `{ type: "webmcp_result", reqId, ok, result, error }`.

## 5. Security Rules (Enforced by Kernel)

1. **Never access `X-Studio-Human-Token`** — skins have zero access to the human token; privileged guardrail mutations and approval cards live strictly in host shell chrome.
2. **Namespace isolation** — registering a tool outside `manifest.webmcp_namespace` (or claiming any reserved namespace such as `ui.*` or `kv.*` from an iframe skin) is deterministically rejected (`403` / `AccessDeniedByGuardrail`) and audit-logged.
3. **Host-decided trust** — external workspace skins under `.kvstudio/skins/` are ALWAYS forced to `trust_mode = "iframe"`.
4. **Outside skins see what an agent sees** — a skin from `.kvstudio/skins/` came with the folder. Its state, lenses, loaded files, catalog answers and mounts are those of `actor="agent"`, so names of hidden files do not reach it. It gets no `open_file` message and no `activeFilePath`. It can evict only bricks that it can see.

## 6. Validation Gate

Always validate a new skin before shipping:

```bash
python3 studio/validate_skin.py studio/skins/<skin_id>
```
