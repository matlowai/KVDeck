/**
 * KVDeck Studio v2 — Wave E.2 Models & Opt-In Cloud Providers UI (OpenRouter OAuth PKCE)
 *
 * Security invariants:
 *   - `enable_cloud_models` is OFF by default. Zero outbound requests when off.
 *   - Zero API keys stored in `localStorage` — keys live strictly server-side
 *     (OS Keyring or encrypted 0600 envelope).
 *   - Displays honest `Stored in: OS Keyring | Encrypted 0600 File | Env Var` badge.
 */
import { api } from "./api_client.js";
import { renderOpenRouterCatalogHtml } from "./openrouter_catalog_ui.js";
import { escapeHtml, showToast } from "./utils.js";

/** Pure helper: human-readable storage backend badge text. */
export function formatStorageBackendBadge(backend) {
  const b = String(backend || "").toLowerCase();
  if (b === "os_keyring") return "Stored in: OS Keyring";
  if (b === "encrypted_file") return "Stored in: Encrypted 0600 File";
  if (b === "env") return "Stored in: Env Var";
  return "Not connected";
}

/** Pure helper: build Orchestrator / Executor role model options (local-first defaults). */
export function buildRoleModelOptions({ topology = null, cloudState = null } = {}) {
  const opts = [];
  const activeBrain = topology?.brain?.active || {};
  const activeLabel = activeBrain.model_id || "Qwen4 / Active Backbone";
  opts.push({ value: "local:default", label: `Local · ${activeLabel}` });

  for (const b of topology?.brain?.candidates || []) {
    const id = b.id || b.model_id;
    if (!id) continue;
    opts.push({ value: `local:${id}`, label: `Local · ${b.label || b.model_id || id}` });
  }

  if (cloudState?.enable_cloud_models) {
    const provs = cloudState.providers || {};
    if (provs.openrouter?.default_model) {
      opts.push({
        value: `openrouter:${provs.openrouter.default_model}`,
        label: `OpenRouter · ${provs.openrouter.default_model}`,
      });
    }
    opts.push({
      value: "openrouter:prime-intellect/intellect-4:free",
      label: "OpenRouter · prime-intellect/intellect-4:free",
    });
    if (provs.anthropic?.default_model) {
      opts.push({
        value: `anthropic:${provs.anthropic.default_model}`,
        label: `Anthropic · ${provs.anthropic.default_model}`,
      });
    }
    if (provs.openai_compat?.default_model) {
      opts.push({
        value: `openai_compat:${provs.openai_compat.default_model}`,
        label: `OpenAI-Compat · ${provs.openai_compat.default_model}`,
      });
    }
  }

  const seen = new Set();
  return opts.filter((o) => {
    if (seen.has(o.value)) return false;
    seen.add(o.value);
    return true;
  });
}

export function createCloudProvidersUiController({
  state,
  onCloudStateChanged = () => {},
} = {}) {
  let cloudState = null;
  let catalogState = {
    models: [],
    totalCount: 0,
    query: "",
    freeOnly: false,
    sort: "newest",
    loading: false,
    error: "",
  };
  let lastHost = null;

  async function refreshCloudState() {
    try {
      cloudState = await api.getCloudProviders();
      state.cloudProviders = cloudState;
      onCloudStateChanged(cloudState);
    } catch {
      // keep existing
    }
    return cloudState;
  }

  async function refreshCatalog({ forceRefresh = false } = {}) {
    if (!cloudState?.enable_cloud_models) return;
    catalogState.loading = true;
    catalogState.error = "";
    if (lastHost) renderInto(lastHost);
    try {
      const res = await api.getOpenRouterModels({
        freeOnly: catalogState.freeOnly,
        sort: catalogState.sort,
        query: catalogState.query,
        refresh: forceRefresh,
      });
      catalogState.models = res.models || [];
      catalogState.totalCount = Number(res.total_count || catalogState.models.length);
    } catch (err) {
      catalogState.error = err.message || "Catalog fetch failed";
    } finally {
      catalogState.loading = false;
      if (lastHost) renderInto(lastHost);
    }
  }

  function renderInto(host) {
    if (!host) return;
    lastHost = host;
    const cs = cloudState || {
      enable_cloud_models: false,
      orchestrator_model: "local:default",
      executor_model: "local:default",
      providers: {
        openrouter: { connected: false, storage_backend: "none", masked_key: "", default_model: "prime-intellect/intellect-4:free", session_request_cap: 0 },
        openai_compat: { connected: false, storage_backend: "none", masked_key: "", base_url: "https://api.openai.com/v1/chat/completions", default_model: "" },
        anthropic: { connected: false, storage_backend: "none", masked_key: "", base_url: "https://api.anthropic.com/v1/messages", default_model: "" },
      },
    };
    const enabled = Boolean(cs.enable_cloud_models);
    const roleOpts = buildRoleModelOptions({ topology: state.topology, cloudState: cs });
    const ensureSelectedOpt = (val) => {
      if (val && !roleOpts.some((o) => o.value === val)) {
        return [...roleOpts, { value: val, label: val }];
      }
      return roleOpts;
    };
    const orchOpts = ensureSelectedOpt(cs.orchestrator_model);
    const execOpts = ensureSelectedOpt(cs.executor_model);
    const orp = cs.providers?.openrouter || {};
    const oai = cs.providers?.openai_compat || {};
    const ant = cs.providers?.anthropic || {};
    const gem = cs.providers?.gemini || {};

    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Orchestrator &amp; Executor Routing (Local-First)</span>
          <span class="pill pill-emerald">Qwen4 / Igor Default</span>
        </div>
        <div class="slot-grid">
          <label class="form-stack">
            <span class="muted-xs">Orchestrator Model (Planning &amp; Review)</span>
            <select id="cloud-orchestrator-model" class="select select-sm" aria-label="Orchestrator Model">
              ${orchOpts.map((o) => `<option value="${escapeHtml(o.value)}"${o.value === cs.orchestrator_model ? " selected" : ""}>${escapeHtml(o.label)}</option>`).join("")}
            </select>
          </label>
          <label class="form-stack">
            <span class="muted-xs">Executor Model (Fast Edits &amp; Sidecars)</span>
            <select id="cloud-executor-model" class="select select-sm" aria-label="Executor Model">
              ${execOpts.map((o) => `<option value="${escapeHtml(o.value)}"${o.value === cs.executor_model ? " selected" : ""}>${escapeHtml(o.label)}</option>`).join("")}
            </select>
          </label>
        </div>
      </div>

      <div class="setting-row">
        <div>
          <div class="setting-row-title">Enable Cloud Models (Opt-In)</div>
          <div class="setting-row-desc">OFF by default. When OFF, KVDeck makes zero outbound cloud requests. Credentials stay strictly server-side.</div>
        </div>
        <input id="cloud-enable-toggle" type="checkbox"${enabled ? " checked" : ""} aria-label="Enable Cloud Models" />
      </div>

      ${
        enabled
          ? `
        <div class="subcard" id="cloud-openrouter-card">
          <div class="subcard-title">
            <span>OpenRouter (OAuth PKCE S256)</span>
            <div class="popover-row">
              <span class="pill ${orp.connected ? "pill-emerald" : "pill-mono"}">${orp.connected ? `Connected · ${escapeHtml(orp.masked_key)}` : "Not Connected"}</span>
              ${orp.connected ? `<span class="pill pill-mono">${escapeHtml(formatStorageBackendBadge(orp.storage_backend))}</span>` : ""}
            </div>
          </div>
          <div class="popover-row" style="flex-wrap:wrap;">
            <button type="button" id="btn-openrouter-pkce" class="btn btn-primary btn-sm">Connect with OpenRouter (OAuth PKCE)</button>
            ${orp.connected ? `<button type="button" id="btn-openrouter-disconnect" class="btn btn-danger-ghost btn-sm">Disconnect</button>` : ""}
            <button type="button" class="chip-btn" style="flex:0 0 auto;" data-or-quick="prime-intellect/intellect-4:free">prime-intellect/intellect-4:free</button>
            <button type="button" class="chip-btn" style="flex:0 0 auto;" data-or-quick="openrouter/auto">openrouter/auto</button>
          </div>
          <form id="cloud-or-config-form" class="form-row" style="margin-top:8px;flex-wrap:wrap;gap:6px;align-items:center;">
            <input id="cloud-or-model" class="input input-sm mono" style="flex:1 1 200px;" value="${escapeHtml(orp.default_model || "prime-intellect/intellect-4:free")}" placeholder="Model ID" />
            <label style="display:inline-flex;align-items:center;gap:6px;white-space:nowrap;" title="External OpenRouter request cap per session (0 = unlimited; never applies to local models)">
              <span class="muted-xs">Req Cap (0=∞)</span>
              <input id="cloud-or-cap" type="number" min="0" class="input input-sm mono" style="width:76px;flex:0 0 auto;" value="${Number(orp.session_request_cap || 0)}" aria-label="OpenRouter session request cap" />
            </label>
            <button type="submit" class="btn btn-secondary btn-sm">Save</button>
          </form>
          ${renderOpenRouterCatalogHtml(catalogState)}
        </div>

        <div class="subcard">
          <div class="subcard-title">
            <span>OpenAI-Compatible Endpoint</span>
            <span class="pill ${oai.connected ? "pill-emerald" : "pill-mono"}">${oai.connected ? `${escapeHtml(oai.masked_key)} · ${escapeHtml(formatStorageBackendBadge(oai.storage_backend))}` : "Disconnected"}</span>
          </div>
          <form id="cloud-oai-form" class="form-stack">
            <input id="cloud-oai-url" class="input input-sm mono" value="${escapeHtml(oai.base_url || "")}" placeholder="https://api.openai.com/v1/chat/completions" />
            <div class="form-row">
              <input id="cloud-oai-model" class="input input-sm mono" value="${escapeHtml(oai.default_model || "")}" placeholder="Model ID" />
              <input id="cloud-oai-key" type="password" autocomplete="off" class="input input-sm mono" placeholder="API key (stored server-side only)" />
              <button type="submit" class="btn btn-secondary btn-sm">Save</button>
              ${oai.connected ? `<button type="button" class="btn btn-danger-ghost btn-sm" data-cloud-disconnect="openai_compat">Disconnect</button>` : ""}
            </div>
          </form>
        </div>

        <div class="subcard">
          <div class="subcard-title">
            <span>Anthropic Messages API</span>
            <span class="pill ${ant.connected ? "pill-emerald" : "pill-mono"}">${ant.connected ? `${escapeHtml(ant.masked_key)} · ${escapeHtml(formatStorageBackendBadge(ant.storage_backend))}` : "Disconnected"}</span>
          </div>
          ${ant.base_url ? `<div class="muted-xs">Questions go to ${escapeHtml(ant.base_url)}</div>` : ""}
          <form id="cloud-ant-form" class="form-stack">
            <div class="form-row">
              <input id="cloud-ant-model" class="input input-sm mono" value="${escapeHtml(ant.default_model || "")}" placeholder="Model ID" />
              <input id="cloud-ant-key" type="password" autocomplete="off" class="input input-sm mono" placeholder="Anthropic API key (server-side only)" />
              <button type="submit" class="btn btn-secondary btn-sm">Save</button>
              ${ant.connected ? `<button type="button" class="btn btn-danger-ghost btn-sm" data-cloud-disconnect="anthropic">Disconnect</button>` : ""}
            </div>
          </form>
        </div>

        <div class="subcard">
          <div class="subcard-title">
            <span>Google Gemini API</span>
            <span class="pill ${gem.connected ? "pill-emerald" : "pill-mono"}">${gem.connected ? `${escapeHtml(gem.masked_key)} · ${escapeHtml(formatStorageBackendBadge(gem.storage_backend))}` : "Disconnected"}</span>
          </div>
          ${gem.base_url ? `<div class="muted-xs">Questions go to ${escapeHtml(gem.base_url)}</div>` : ""}
          <form id="cloud-gem-form" class="form-stack">
            <div class="form-row">
              <input id="cloud-gem-model" class="input input-sm mono" value="${escapeHtml(gem.default_model || "")}" placeholder="Model ID" />
              <input id="cloud-gem-key" type="password" autocomplete="off" class="input input-sm mono" placeholder="Gemini API key (server-side only)" />
              <button type="submit" class="btn btn-secondary btn-sm">Save</button>
              ${gem.connected ? `<button type="button" class="btn btn-danger-ghost btn-sm" data-cloud-disconnect="gemini">Disconnect</button>` : ""}
            </div>
          </form>
        </div>
        <div class="muted-xs" style="padding:4px 2px;">A connected Claude, Gemini or OpenAI model answers only where you choose it: in the chat, at the model's name.</div>`
          : `<div class="muted-xs" style="padding:4px 2px;">Cloud providers are hidden while local-only mode is active. Toggle Enable Cloud Models above to configure OpenRouter, OpenAI-compatible, Anthropic or Gemini endpoints.</div>`
      }
    `;

    bindEvents(host);
  }

  function bindEvents(host) {
    host.querySelector("#cloud-orchestrator-model")?.addEventListener("change", async (ev) => {
      try {
        cloudState = await api.updateCloudProviders({ orchestrator_model: ev.target.value });
        state.cloudProviders = cloudState;
        showToast(`Orchestrator → ${ev.target.value}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    host.querySelector("#cloud-executor-model")?.addEventListener("change", async (ev) => {
      try {
        cloudState = await api.updateCloudProviders({ executor_model: ev.target.value });
        state.cloudProviders = cloudState;
        showToast(`Executor → ${ev.target.value}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    host.querySelector("#cloud-enable-toggle")?.addEventListener("change", async (ev) => {
      try {
        cloudState = await api.updateCloudProviders({ enable_cloud_models: ev.target.checked });
        state.cloudProviders = cloudState;
        onCloudStateChanged(cloudState);
        renderInto(host);
        showToast(`Cloud Models ${ev.target.checked ? "ENABLED" : "OFF (local-only)"}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    host.querySelector("#btn-openrouter-pkce")?.addEventListener("click", async () => {
      try {
        const res = await api.startOpenRouterPkce();
        if (res.auth_url) {
          const popup = window.open(res.auth_url, "kvdeck_openrouter_oauth", "width=540,height=680");
          if (!popup) window.location.assign(res.auth_url);
          showToast("Opened OpenRouter OAuth PKCE authorization");
        }
      } catch (err) {
        showToast(`OpenRouter PKCE failed: ${err.message}`, true);
      }
    });

    host.querySelector("#btn-openrouter-disconnect")?.addEventListener("click", async () => {
      try {
        cloudState = await api.disconnectCloudProvider("openrouter");
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast("Disconnected OpenRouter & wiped stored key");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    host.querySelectorAll("[data-or-quick]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mid = btn.dataset.orQuick;
        cloudState = await api.updateCloudProviders({ provider: "openrouter", default_model: mid });
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast(`OpenRouter model → ${mid}`);
      });
    });

    host.querySelector("#cloud-or-config-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        cloudState = await api.updateCloudProviders({
          provider: "openrouter",
          default_model: host.querySelector("#cloud-or-model")?.value?.trim(),
          session_request_cap: Number(host.querySelector("#cloud-or-cap")?.value || 0),
        });
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast("Saved OpenRouter settings");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    host.querySelector("#or-cat-search")?.addEventListener("input", (ev) => {
      catalogState.query = ev.target.value;
      refreshCatalog({ forceRefresh: false }).catch(() => {});
    });
    host.querySelector("#or-cat-free-pill")?.addEventListener("click", () => {
      catalogState.freeOnly = !catalogState.freeOnly;
      refreshCatalog({ forceRefresh: false }).catch(() => {});
    });
    host.querySelector("#or-cat-sort")?.addEventListener("change", (ev) => {
      catalogState.sort = ev.target.value;
      refreshCatalog({ forceRefresh: false }).catch(() => {});
    });
    host.querySelector("#or-cat-refresh")?.addEventListener("click", () => {
      refreshCatalog({ forceRefresh: true }).catch(() => {});
    });

    host.querySelectorAll("[data-or-pick]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const role = btn.dataset.orPick;
        const mid = btn.dataset.modelId;
        const payload =
          role === "orchestrator"
            ? { orchestrator_model: `openrouter:${mid}` }
            : role === "executor"
              ? { executor_model: `openrouter:${mid}` }
              : { provider: "openrouter", default_model: mid };
        cloudState = await api.updateCloudProviders(payload);
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast(`Selected ${mid} (${role})`);
      });
    });

    host.querySelector("#cloud-oai-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const key = host.querySelector("#cloud-oai-key")?.value?.trim();
      const payload = {
        provider: "openai_compat",
        base_url: host.querySelector("#cloud-oai-url")?.value?.trim(),
        default_model: host.querySelector("#cloud-oai-model")?.value?.trim(),
      };
      if (key) payload.api_key = key;
      try {
        cloudState = await api.updateCloudProviders(payload);
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast("Saved OpenAI-compatible provider (key stored server-side)");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    for (const [short, provider, name] of [["ant", "anthropic", "Anthropic"], ["gem", "gemini", "Gemini"]]) {
      host.querySelector(`#cloud-${short}-form`)?.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const key = host.querySelector(`#cloud-${short}-key`)?.value?.trim();
        const payload = {
          provider,
          default_model: host.querySelector(`#cloud-${short}-model`)?.value?.trim(),
        };
        if (key) payload.api_key = key;
        try {
          cloudState = await api.updateCloudProviders(payload);
          state.cloudProviders = cloudState;
          renderInto(host);
          showToast(`Saved ${name} provider (key stored server-side)`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    host.querySelectorAll("[data-cloud-disconnect]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.dataset.cloudDisconnect;
        cloudState = await api.disconnectCloudProvider(pid);
        state.cloudProviders = cloudState;
        renderInto(host);
        showToast(`Disconnected ${pid} & wiped key`);
      });
    });
  }

  function wire() {
    if (typeof window === "undefined") return;
    window.addEventListener("message", (ev) => {
      if (ev.origin !== window.location.origin) return;
      if (ev.data?.type === "kvdeck_openrouter_connected" && ev.data?.ok) {
        refreshCloudState().then(() => {
          if (lastHost) renderInto(lastHost);
          showToast(`OpenRouter connected (${ev.data.masked_key || "key stored"})`);
        });
      }
    });
    if (window.location.search.includes("openrouter_connected=1")) {
      refreshCloudState().then(() => showToast("OpenRouter connected via OAuth PKCE"));
    }
  }

  return { wire, refreshCloudState, renderInto };
}
