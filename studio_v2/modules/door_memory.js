/**
 * KVDeck Studio v2 — Door 2: KV-as-RAM Memory Lab (Slot Ribbon + 4-Layer .kvcore/)
 */
import { loadedBy } from "./agents_line.js";
import { DEFAULT_MAX_TOKENS, api } from "./api_client.js";
import { partName } from "./memory_list.js";
import {
  createLazyMemoryVizBridge,
  evaluateWorldInfoActivations,
  renderWorldInfoInspectorHtml,
} from "./memory_viz_bridge.js";
import { downloadJson, escapeHtml, fmtNum, shortHash, showToast } from "./utils.js";
import { workspaceFileOptionsHtml } from "./workspace_files.js";

/** Pin and Evict for one brick. The automatic T0 map has neither: it is rebuilt from the mounted files. */
export function brickActionsHtml(b) {
  if (b.evictable === false) return `<span class="muted-xs">KVDeck makes this list by itself, from the loaded files</span>`;
  const id = escapeHtml(b.id);
  const pinned = Boolean(b.pinned);
  return `
                  <button type="button" class="btn btn-ghost btn-sm" data-brick-pin="${id}" data-pinned="${pinned ? "0" : "1"}">${pinned ? "Unpin" : "Pin"}</button>
                  <button type="button" class="btn btn-danger-ghost btn-sm" data-brick-evict="${id}">Take out</button>`;
}

/** Where a loaded file is, and how it was loaded, in words. An unknown name is not shown. */
export const whereItIs = (residency) => ({ VRAM_ACTIVE: "stored on the model server", VRAM_WARM: "stored on the model server", RAM_WARM: "stored in the computer's memory", TEXT_ONLY: "goes along as text" })[residency] || "loaded";
const HOW = { T0: "always in front", T2: "worked on now", T3: "for a short time" };

/** Counted from the files themselves: the server's own sum is that of the last change it was told of. */
export function loadedLine(slots) {
  const tokens = slots.reduce((sum, s) => sum + (Number(s.tokens) || 0), 0);
  return `${slots.length} loaded · about ${fmtNum(tokens)} tokens`;
}

export function createMemoryLabController({ state, onRefreshLight, onRefreshCore, timeline }) {
  const $ = (id) => document.getElementById(id);
  const vizBridge = createLazyMemoryVizBridge({ state, timeline });
  let activeVizTab = "ruler";

  function renderSlotRibbon() {
    const st = state.studioState || {};
    const ribbon = st.busSlotRibbon || {};
    const slots = ribbon.slots || [];
    const bricks = st.activeBricks || [];
    const nativeLive = Boolean(state.capabilities?.features?.["kv.native_mount"]?.verified);

    if ($("rev-pill")) $("rev-pill").textContent = `rev ${st.busRevision ?? ribbon.bus_revision ?? 0}`;
    const resPill = $("residency-mode-pill");
    if (resPill) {
      if (nativeLive) {
        resPill.textContent = "Loaded files are stored";
        resPill.className = "pill pill-emerald";
      } else {
        resPill.textContent = "Loaded files go as text";
        resPill.className = "pill";
      }
    }
    if ($("ribbon-stats")) {
      const timing = ms => Number.isFinite(ms) ? String(ms) + " ms" : "—";
      $("ribbon-stats").innerHTML =
        loadedLine(slots) +
        `<span class="ribbon-blast-pills dev-only"><span class="pill pill-emerald mono">FRONT ${timing(ribbon.front_ms)}</span><span class="pill pill-emerald mono">BACK ${timing(ribbon.back_ms)}</span></span>`;
    }

    const bar = $("slot-ribbon-bar");
    if (bar) {
      if (!slots.length) {
        bar.innerHTML = `<div class="ribbon-empty">No file is loaded yet. Choose one above. What the model reads is loaded too.</div>`;
      } else {
        const total = Math.max(1, slots.reduce((acc, s) => acc + Math.max(32, Number(s.tokens) || 32), 0));
        bar.innerHTML = slots
          .map((s) => {
            const pct = Math.max(8, Math.round((Math.max(32, Number(s.tokens) || 32) / total) * 100));
            const tier = String(s.tier || "T1").toUpperCase();
            return `<div class="ribbon-seg seg-${escapeHtml(tier)}" style="flex:${pct} 1 0" title="${escapeHtml(s.title)} · ${escapeHtml(whereItIs(s.residency))} · ${fmtNum(s.tokens)} tokens">${escapeHtml(s.title)}</div>`;
          })
          .join("");
      }
    }

    const list = $("slot-brick-list");
    if (list) {
      if (!bricks.length) {
        list.innerHTML = `<div class="muted-xs">Loaded files stand here. Each can be pinned, so that it stays, or taken out.</div>`;
      } else {
        list.innerHTML = bricks
          .map((b) => {
            const pinned = Boolean(b.pinned);
            const residency = nativeLive ? b.residency || "TEXT_ONLY" : "TEXT_ONLY";
            return `
              <div class="brick-item">
                <div class="brick-head">
                  <span class="brick-title" title="${escapeHtml([b.file || b.id, partName(b)].filter(Boolean).join(", "))}">${escapeHtml(b.title || b.id)}</span>
                  ${pinned || HOW[b.tier] ? `<span class="status-pill ${pinned ? "st-applied" : "st-unsupported"}">${[HOW[b.tier], pinned && "pinned"].filter(Boolean).join(" · ")}</span>` : ""}
                </div>
                <div class="brick-meta">
                  <span>${escapeHtml(whereItIs(residency))}</span>
                  <span>·</span>
                  <span>${escapeHtml(fmtNum(b.tokens || 0))} tokens</span>
                  ${loadedBy(st, b.id) ? `<span>·</span><span>${escapeHtml(loadedBy(st, b.id))}</span>` : ""}
                </div>
                <div class="brick-actions">
                  ${brickActionsHtml(b)}
                </div>
              </div>
            `;
          })
          .join("");
      }
    }

    const mountSel = $("mount-file-select");
    if (mountSel) {
      const prev = mountSel.value;
      const files = state.files || [];
      mountSel.innerHTML = workspaceFileOptionsHtml(files, state.filesStatus);
      if (prev && files.some((f) => (typeof f === "string" ? f : f.path) === prev)) {
        mountSel.value = prev;
      }
    }
  }

  function renderCoreInspector() {
    const payload = state.canonicalCore;
    const host = $("core-layer-panel");
    if (!host) return;
    if (!payload || !payload.canonical_layers) {
      host.innerHTML = `<div class="muted-xs">Loading canonical 4-layer .kvcore/ cartridge…</div>`;
      return;
    }

    if ($("core-sha-pill")) $("core-sha-pill").textContent = `sha256: ${shortHash(payload.core_sha256)}`;
    if ($("core-meta-sub")) {
      $("core-meta-sub").textContent = `schema: ${payload.canonical_schema || "kvdeck.kvcore.4layer.v1"} · core_id: ${payload.core_id || "—"}`;
    }
    const layers = payload.canonical_layers;
    const active = state.activeLayer;

    if (active === "00_core") {
      const l0 = layers["00_core"] || {};
      const gp = l0.growth_policy || {};
      const hashes = l0.layer_hashes || payload.layer_hashes || {};
      host.innerHTML = `
        <div class="layer-grid">
          <div class="subcard">
            <h3 class="subcard-title">Cartridge Identity &amp; Growth Policy</h3>
            <div class="kv-mini"><div class="kv-mini-label">core_id</div><div class="kv-mini-val">${escapeHtml(l0.core_id || "—")}</div></div>
            <div class="kv-mini"><div class="kv-mini-label">core_sha256</div><div class="kv-mini-val">${escapeHtml(l0.core_sha256 || "—")}</div></div>
            <div class="kv-mini"><div class="kv-mini-label">Answer limit written in this cartridge</div><div class="kv-mini-val">${escapeHtml(fmtNum(gp.default_max_tokens || DEFAULT_MAX_TOKENS))}</div></div>
          </div>
          <div class="subcard">
            <h3 class="subcard-title">Per-Layer Integrity Hashes</h3>
            ${Object.entries(hashes)
              .map(([k, v]) => `<div class="kv-mini"><div class="kv-mini-label">${escapeHtml(k)}</div><div class="kv-mini-val">${escapeHtml(String(v))}</div></div>`)
              .join("")}
          </div>
        </div>
      `;
      return;
    }

    if (active === "01_soul") {
      const l1 = layers["01_soul"] || {};
      const principles = Array.isArray(l1.principles) ? l1.principles.join("\n") : "";
      host.innerHTML = `
        <form id="form-soul-edit" class="layer-grid">
          <div class="subcard">
            <h3 class="subcard-title">Persona &amp; Principles (01_soul)</h3>
            <div class="form-stack">
              <label class="muted-xs">Name</label>
              <input id="edit-soul-name" class="input" value="${escapeHtml(l1.name || "")}" />
              <label class="muted-xs">Description</label>
              <input id="edit-soul-desc" class="input" value="${escapeHtml(l1.description || "")}" />
              <label class="muted-xs">Principles (one per line)</label>
              <textarea id="edit-soul-principles" class="textarea">${escapeHtml(principles)}</textarea>
            </div>
          </div>
          <div class="subcard">
            <h3 class="subcard-title">Behavioral Policy &amp; Voice</h3>
            <div class="kv-mini"><div class="kv-mini-label">soul_id</div><div class="kv-mini-val">${escapeHtml(l1.soul_id || "—")}</div></div>
            <div class="kv-mini"><div class="kv-mini-label">voice_pack</div><div class="kv-mini-val">${escapeHtml(l1.voice_pack || "hero")}</div></div>
            <div class="kv-mini"><div class="kv-mini-label">VoE Deadzone / Escalate</div><div class="kv-mini-val">${escapeHtml(l1.voe_tau_deadzone ?? 0.25)} / ${escapeHtml(l1.voe_tau_escalate ?? 0.7)}</div></div>
            <button type="submit" class="btn btn-primary btn-sm">Save 01_soul Layer</button>
          </div>
        </form>
      `;
      return;
    }

    if (active === "02_episodic") {
      const l2 = layers["02_episodic"] || {};
      const facts = Array.isArray(l2.facts) ? l2.facts : [];
      const tombstones = Array.isArray(l2.tombstones) ? l2.tombstones : [];
      const bleedVal =
        l2.stale_bleed_pct !== null && l2.stale_bleed_pct !== undefined
          ? `${Number(l2.stale_bleed_pct).toFixed(1)}%`
          : String(l2.stale_bleed_status || "unmeasured");

      host.innerHTML = `
        <div class="layer-grid">
          <div class="subcard">
            <h3 class="subcard-title">
              <span>Active Episodic Facts</span>
              <span class="pill pill-emerald">${facts.length} active</span>
            </h3>
            <form id="form-fact-upsert" class="form-row">
              <input id="fact-key-input" class="input" placeholder="fact key (e.g. target_port)" required />
              <input id="fact-val-input" class="input" placeholder="active value" required />
              <button type="submit" class="btn btn-primary btn-sm">Upsert Fact</button>
            </form>
            <div class="item-list">
              ${
                facts.length
                  ? facts
                      .map(
                        (f) => `
                <div class="fact-row">
                  <div><span class="fact-key">${escapeHtml(f.key)}</span> = ${escapeHtml(f.value)}</div>
                  <button type="button" class="btn btn-danger-ghost btn-sm" data-tombstone-key="${escapeHtml(f.key)}">RetconShear</button>
                </div>
              `,
                      )
                      .join("")
                  : `<div class="muted-xs">No active B10 facts recorded yet.</div>`
              }
            </div>
            <label class="muted-xs">Episodic Lessons (<code>l3_lessons.md</code>)</label>
            <textarea id="edit-lessons-md" class="textarea">${escapeHtml(l2.lessons_md || "")}</textarea>
            <div><button type="button" id="btn-save-lessons" class="btn btn-secondary btn-sm">Save Lessons</button></div>
          </div>

          <div class="subcard">
            <h3 class="subcard-title">
              <span>RetconShear (B10) Superseded Audit History</span>
              <span class="pill pill-amber">${tombstones.length} tombstones · bleed: ${escapeHtml(bleedVal)}</span>
            </h3>
            <p class="muted-xs">Strictly isolated from active facts. Superseded entries remain auditable without contaminating active context.</p>
            <div class="item-list">
              ${
                tombstones.length
                  ? tombstones
                      .map(
                        (tb) => `
                <div class="fact-row is-tombstone">
                  <div>
                    <span class="fact-key">${escapeHtml(tb.key)}</span>
                    <span class="muted-xs"> → ${escapeHtml(tb.replaced_by || "[EXCISED]")}</span>
                    <div class="muted-xs mono">${escapeHtml(tb.superseded_value || "")} (${escapeHtml(tb.reason || "retcon_shear")})</div>
                  </div>
                </div>
              `,
                      )
                      .join("")
                  : `<div class="muted-xs">No superseded tombstones recorded yet.</div>`
              }
            </div>
          </div>
        </div>
      `;
      return;
    }

    const l3 = layers["03_indexed"] || {};
    const lexTerms = l3.lexicon?.terms || [];
    const procItems = l3.procedural?.items || [];
    const mounted = l3.world_mounts?.mounted_bricks || [];
    const lastUserTurn = [...(state.chatTurns || [])].reverse().find((t) => t.role === "user");
    const wiEntries = evaluateWorldInfoActivations(l3, {
      lastPrompt: lastUserTurn?.content || "",
      mountedBricks: state.studioState?.activeBricks || [],
    });
    host.innerHTML = `
      <div class="layer-grid">
        <div class="subcard">
          <h3 class="subcard-title">
            <span>World-Info <code>03_indexed</code> Activation Inspector</span>
            <span class="pill pill-emerald">${wiEntries.filter((e) => e.status !== "Dormant").length} active · 0 offset-0 splice</span>
          </h3>
          <div class="item-list">${renderWorldInfoInspectorHtml(wiEntries)}</div>
          <form id="form-lex-upsert" class="form-row" style="margin-top:8px;">
            <input id="lex-term-input" class="input" placeholder="term (e.g. PlatoEar)" required />
            <input id="lex-pron-input" class="input" placeholder="pronunciation" required />
            <button type="submit" class="btn btn-primary btn-sm">Add Term</button>
          </form>
        </div>
        <div class="subcard">
          <h3 class="subcard-title">World Mounts, Reflexes &amp; Procedural</h3>
          <div class="kv-mini"><div class="kv-mini-label">Mounted Bricks</div><div class="kv-mini-val">${escapeHtml(mounted.length ? mounted.join(", ") : "none")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Hebbian Reflex Edges</div><div class="kv-mini-val">${escapeHtml(fmtNum(l3.reflexes?.hebbian_edge_count ?? 0))} (step_t=${escapeHtml(l3.reflexes?.step_t ?? 0)})</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Procedural Items</div><div class="kv-mini-val">${escapeHtml(procItems.length ? procItems.map((i) => i.name).join(", ") : "none")}</div></div>
        </div>
      </div>
    `;
  }

  function selectVizTab(tab) {
    activeVizTab = tab || "ruler";
    if (activeVizTab !== "timeline") timeline?.()?.close($("memory-timeline-host"));
    document.querySelectorAll("[data-mviz-tab]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.mvizTab === activeVizTab);
    });
    document.querySelectorAll(".memory-viz-pane").forEach((p) => {
      p.classList.toggle("is-active", p.id === `mviz-pane-${activeVizTab}`);
    });
    if (activeVizTab === "ruler") vizBridge.renderPhysicalRuler();
    else if (activeVizTab === "w0") vizBridge.renderW0Card();
    else if (activeVizTab === "timeline") vizBridge.renderTimelineDaw();
    else if (activeVizTab === "swarm") vizBridge.renderSwarmGantt();
  }

  function wire() {
    $("btn-mount-file")?.addEventListener("click", async () => {
      const file = $("mount-file-select")?.value;
      const tier = $("mount-tier-select")?.value || "T1";
      if (!file) return;
      try {
        const res = await api.mountFile(file, tier);
        const restored = Number(res?.restored_excised_chars) || 0;
        showToast(`Mounted ${file} (${tier})${restored ? ` · ${fmtNum(restored)} cut characters are back` : ""}`);
        await onRefreshLight();
        await onRefreshCore();
      } catch (err) {
        showToast(`Mount failed: ${err.message}`, true);
      }
    });

    $("btn-kv-sync")?.addEventListener("click", async () => {
      try {
        await api.syncKv();
        showToast("KV bus synced");
        await onRefreshLight();
      } catch (err) {
        showToast(`Sync failed: ${err.message}`, true);
      }
    });

    $("slot-brick-list")?.addEventListener("click", async (evt) => {
      const pinBtn = evt.target.closest("[data-brick-pin]");
      if (pinBtn) {
        try {
          await api.pinBrick(pinBtn.dataset.brickPin, pinBtn.dataset.pinned === "1");
          await onRefreshLight();
        } catch (err) {
          showToast(err.message, true);
        }
        return;
      }
      const evBtn = evt.target.closest("[data-brick-evict]");
      if (evBtn) {
        try {
          await api.evictBrick(evBtn.dataset.brickEvict);
          showToast("Taken out. The file itself stays as it is.");
          await onRefreshLight();
        } catch (err) {
          showToast(err.message, true);
        }
      }
    });

    document.querySelectorAll(".layer-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeLayer = btn.dataset.layer;
        document.querySelectorAll(".layer-tab").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
        renderCoreInspector();
      });
    });

    $("btn-core-save")?.addEventListener("click", async () => {
      try {
        const res = await api.saveCoreBundle({ tag: "studio_v2" });
        showToast(`Saved .kvcore/ checkpoint (${shortHash(res.core_sha256)})`);
        await onRefreshCore();
      } catch (err) {
        showToast(`Save failed: ${err.message}`, true);
      }
    });

    $("btn-core-export")?.addEventListener("click", () => {
      if (!state.canonicalCore) return;
      downloadJson(`kvcore_${state.canonicalCore.core_id || "canonical"}_v1.json`, {
        schema: "kvdeck.kvcore.4layer.v1",
        exported_at_utc: new Date().toISOString(),
        core_id: state.canonicalCore.core_id,
        soul_id: state.canonicalCore.soul_id,
        core_sha256: state.canonicalCore.core_sha256,
        layer_hashes: state.canonicalCore.layer_hashes,
        canonical_layers: state.canonicalCore.canonical_layers,
      });
      showToast("Exported canonical 4-layer .kvcore/ bundle");
    });

    $("core-layer-panel")?.addEventListener("submit", async (evt) => {
      evt.preventDefault();
      if (evt.target.id === "form-soul-edit") {
        try {
          await api.editCoreLayer({
            layer: "01_soul",
            data: {
              name: $("edit-soul-name").value,
              description: $("edit-soul-desc").value,
              principles: $("edit-soul-principles").value,
            },
          });
          showToast("Updated 01_soul layer");
          await onRefreshCore();
        } catch (err) {
          showToast(err.message, true);
        }
      } else if (evt.target.id === "form-fact-upsert") {
        try {
          await api.editCoreLayer({
            layer: "02_episodic",
            action: "upsert_fact",
            data: { key: $("fact-key-input").value, value: $("fact-val-input").value },
          });
          showToast("Upserted active episodic fact");
          await onRefreshCore();
        } catch (err) {
          showToast(err.message, true);
        }
      } else if (evt.target.id === "form-lex-upsert") {
        try {
          await api.editCoreLayer({
            layer: "03_indexed",
            action: "upsert_term",
            data: { term: $("lex-term-input").value, pronunciation: $("lex-pron-input").value },
          });
          showToast("Added term to 03_indexed lexicon");
          await onRefreshCore();
        } catch (err) {
          showToast(err.message, true);
        }
      }
    });

    $("core-layer-panel")?.addEventListener("click", async (evt) => {
      const tbBtn = evt.target.closest("[data-tombstone-key]");
      if (tbBtn) {
        try {
          await api.editCoreLayer({
            layer: "02_episodic",
            action: "tombstone_fact",
            data: { key: tbBtn.dataset.tombstoneKey, reason: "retcon_shear_studio_v2" },
          });
          showToast(`RetconShear (B10) tombstoned '${tbBtn.dataset.tombstoneKey}'`);
          await onRefreshCore();
        } catch (err) {
          showToast(err.message, true);
        }
        return;
      }
      if (evt.target.id === "btn-save-lessons") {
        try {
          await api.editCoreLayer({
            layer: "02_episodic",
            action: "update_lessons",
            data: { lessons_md: $("edit-lessons-md").value },
          });
          showToast("Saved episodic lessons");
          await onRefreshCore();
        } catch (err) {
          showToast(err.message, true);
        }
      }
    });
    document.querySelectorAll("[data-mviz-tab]").forEach((btn) => {
      btn.addEventListener("click", () => selectVizTab(btn.dataset.mvizTab));
    });
  }

  return {
    renderSlotRibbon,
    renderCoreInspector,
    selectVizTab,
    resumeViz: () => selectVizTab(activeVizTab),
    renderSensorsAndOscilloscope: vizBridge.renderSensorsAndOscilloscope,
    wire,
  };
}
