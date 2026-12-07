/**
 * Starter Template for a KVLink Studio Skin.
 * Copy `studio/skins/_template/` to `studio/skins/<your_skin>/`, update `manifest.json`,
 * and validate with `python3 studio/validate_skin.py studio/skins/<your_skin>`.
 */

export async function mount(sdk, container, ctx) {
  let activeTab = ctx.activeTabId || "main";

  container.innerHTML = `
    <div class="tpl-root">
      <div class="tpl-panel ${activeTab === "main" ? "active" : ""}" data-tpl-panel="main">
        <h3>${ctx.manifest.name}</h3>
        <p class="muted-label">Connected to KVLink Studio SDK. Mounted bricks update reactively below.</p>
        <div id="tpl-bricks" class="brick-list"></div>
      </div>
      <div class="tpl-panel ${activeTab === "inspector" ? "active" : ""}" data-tpl-panel="inspector">
        <h3>Active Lens &amp; Graph</h3>
        <pre id="tpl-json" class="tpl-pre"></pre>
      </div>
    </div>
  `;

  function render(st) {
    if (!st) return;
    const bricksEl = container.querySelector("#tpl-bricks");
    bricksEl.innerHTML = (st.activeBricks || [])
      .map((b) => `<div class="brick-card"><strong>${b.title}</strong><span class="badge badge-${b.tier}">${b.tier} · ${b.tokens}t</span></div>`)
      .join("") || `<div class="muted-label">No bricks mounted yet.</div>`;
    container.querySelector("#tpl-json").textContent = JSON.stringify(
      { activeLens: st.activeLens, busRevision: st.busRevision, entityCount: Object.keys(st.entities || {}).length },
      null,
      2
    );
  }

  // Register a domain-namespaced WebMCP tool matching manifest.webmcp_namespace ("custom")
  sdk.webmcp.registerTool(
    {
      name: "custom.focus_tab",
      description: "Switch to a tab in the custom skin workbench.",
      inputSchema: {
        type: "object",
        properties: { tab_id: { type: "string" } },
        required: ["tab_id"],
      },
      risk: "read_ui",
      async handler({ tab_id }) {
        sdk.ui.openTab(String(tab_id || "main"));
        return { ok: true, activeTab: tab_id };
      },
    },
    ctx.manifest.id
  );

  const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => {
    activeTab = tabId;
    container.querySelectorAll(".tpl-panel").forEach((el) => {
      el.classList.toggle("active", el.dataset.tplPanel === tabId);
    });
  });

  const unsubState = sdk.subscribe(render);

  return {
    unmount() {
      unsubTab();
      unsubState();
    },
  };
}
