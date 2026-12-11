/**
 * KVLink Studio — DAW / NLE + Advanced OTel Multi-Track Timeline,
 * Synchronized Time-Travel State Inspector, Transient Blind-Spot Scouts & Harness Replay Lab.
 *
 * Pure ES module, zero external deps, 100% theme-aware CSS custom properties.
 */

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtMs(ms) {
  const n = Number(ms || 0);
  if (!Number.isFinite(n) || n <= 0) return "0 ms";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${n.toFixed(0)} ms`;
}

function fmtTok(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

const TRACK_META = [
  { id: "user", label: "USER", icon: "◆", hint: "User prompts, amends, rewinds & forks" },
  { id: "kv_bus", label: "KV BUS", icon: "⚡", hint: "KV brick mounts, slices & bus revisions" },
  { id: "think", label: "THINK", icon: "🧠", hint: "Reasoning spans color-coded by p_loop & cutoffs" },
  { id: "tools", label: "TOOLS", icon: "🔧", hint: "File ops, shell, MCP & discovery tool spans" },
  { id: "scouts", label: "SCOUTS", icon: "🔭", hint: "Short-lived transient KV-Remix Blind-Spot Scouts" },
  { id: "subagents", label: "AGENTS", icon: "🤖", hint: "Transient shared-VRAM subagent runs" },
  { id: "output", label: "OUTPUT", icon: "✦", hint: "Final responses & W0 working-memory commits" },
];

export function mountTimelineDawPanel(container, sdk) {
  let timelineData = null;
  let selectedSpanId = null;
  let selectedFrameId = null;
  let inspectedFrame = null;
  let activeSubTab = "context"; // context | w0 | span | harness
  let zoomFactor = 1;
  let visibleTracks = new Set(TRACK_META.map((t) => t.id));
  let scoutRunning = false;
  let scoutError = null;
  let loading = false;

  container.innerHTML = `
    <div class="daw-root">
      <div class="daw-transport" role="toolbar" aria-label="DAW Timeline transport and filters">
        <div class="daw-transport-left">
          <span class="daw-title">🎞 OTel &amp; Time-Machine Timeline</span>
          <span id="daw-playhead-badge" class="badge">Live</span>
          <span id="daw-summary-meta" class="muted-label">0 spans</span>
        </div>
        <div class="daw-transport-actions">
          <div class="daw-zoom-group" role="group" aria-label="Timeline zoom">
            <button type="button" class="btn btn-xs daw-zoom-btn active" data-daw-zoom="1">Fit</button>
            <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="2">2×</button>
            <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="4">4×</button>
          </div>
          <button type="button" id="daw-btn-scout" class="btn btn-xs btn-accent" title="Run a short-lived transient KV-Remix Blind-Spot Scout across unmounted repo files">🔭 Blind-Spot Scout</button>
          <button type="button" id="daw-btn-refresh" class="btn btn-xs" aria-label="Refresh timeline">↻</button>
        </div>
      </div>

      <div id="daw-scout-drawer" class="daw-scout-drawer hidden">
        <div class="daw-scout-row">
          <input id="daw-scout-task" class="input-compact" aria-label="Scout task question" placeholder="What is your main agent working on? (blank = auto from last turn)" />
          <input id="daw-scout-paths" class="input-compact" aria-label="Optional unmounted file paths" placeholder="Optional unmounted paths (comma-separated, blank = auto mem.search)" />
          <button type="button" id="daw-scout-submit" class="btn btn-xs btn-accent">Run Scout</button>
          <button type="button" id="daw-scout-cancel" class="btn btn-xs">Close</button>
        </div>
        <div id="daw-scout-status" class="muted-label"></div>
      </div>

      <div class="daw-track-filters" id="daw-track-filters" role="group" aria-label="Track visibility filters"></div>

      <div class="daw-canvas-scroll" id="daw-canvas-scroll" tabindex="0" role="region" aria-label="Multi-track agent execution timeline">
        <div class="daw-canvas-inner" id="daw-canvas-inner">
          <div class="muted-label" style="padding:18px;">Send a chat message or run a Blind-Spot Scout to populate the DAW/OTel timeline.</div>
        </div>
      </div>

      <div class="daw-inspector">
        <div class="daw-inspector-hdr">
          <div class="daw-inspector-tabs" role="tablist" aria-label="Time-Travel Inspector views">
            <button type="button" class="daw-itab active" role="tab" aria-selected="true" data-daw-itab="context">Context Bus @ T_k</button>
            <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="w0">W0 Diff</button>
            <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="span">Span &amp; &lt;think&gt;</button>
            <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="harness">⑂ Fork &amp; Tweak Harness</button>
          </div>
          <div class="daw-inspector-meta" id="daw-inspector-meta"></div>
        </div>
        <div class="daw-inspector-body" id="daw-inspector-body" tabindex="0"></div>
      </div>
    </div>
  `;

  const playheadBadge = container.querySelector("#daw-playhead-badge");
  const summaryMeta = container.querySelector("#daw-summary-meta");
  const trackFiltersEl = container.querySelector("#daw-track-filters");
  const canvasInner = container.querySelector("#daw-canvas-inner");
  const inspectorMeta = container.querySelector("#daw-inspector-meta");
  const inspectorBody = container.querySelector("#daw-inspector-body");
  const scoutDrawer = container.querySelector("#daw-scout-drawer");
  const scoutStatus = container.querySelector("#daw-scout-status");

  function notifyBanner() {
    const st = sdk.getState();
    const thr = (st?.threads || []).find((t) => t.id === st?.activeThreadId);
    const totalTurns = (thr?.turns || []).length;
    if (inspectedFrame) {
      window.dispatchEvent(
        new CustomEvent("kvlink:timetravel-state", {
          detail: {
            active: true,
            turnIndex: inspectedFrame.turn_index,
            totalTurns,
            frameId: inspectedFrame.frame_id,
          },
        })
      );
    } else {
      window.dispatchEvent(new CustomEvent("kvlink:timetravel-state", { detail: { active: false } }));
    }
  }

  function renderTrackFilters() {
    trackFiltersEl.innerHTML = TRACK_META.map((t) => {
      const on = visibleTracks.has(t.id);
      return `
        <button
          type="button"
          class="daw-filter-chip daw-track-chip-${esc(t.id)} ${on ? "active" : ""}"
          data-daw-track-toggle="${esc(t.id)}"
          aria-pressed="${on ? "true" : "false"}"
          title="${esc(t.hint)}"
        >${t.icon} ${esc(t.label)}</button>
      `;
    }).join("");

    trackFiltersEl.querySelectorAll("[data-daw-track-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tid = btn.dataset.dawTrackToggle;
        if (visibleTracks.has(tid) && visibleTracks.size > 1) {
          visibleTracks.delete(tid);
        } else {
          visibleTracks.add(tid);
        }
        renderTrackFilters();
        renderCanvas();
      });
    });
  }

  async function loadFrame(frameId) {
    if (!frameId) {
      inspectedFrame = null;
      notifyBanner();
      renderInspector();
      return;
    }
    try {
      const res = await sdk.timeline.inspectFrame(frameId);
      inspectedFrame = res?.frame || null;
      selectedFrameId = frameId;
    } catch {
      inspectedFrame = null;
    }
    notifyBanner();
    renderInspector();
  }

  function renderCanvas() {
    const spans = timelineData?.spans || [];
    const totalMs = Math.max(250, Number(timelineData?.total_ms || 0));
    const frames = timelineData?.frames || [];
    summaryMeta.textContent = `${frames.length} turn(s) · ${spans.length} span(s) · ${fmtMs(totalMs)}`;

    if (!spans.length) {
      canvasInner.innerHTML = `<div class="muted-label" style="padding:18px;">No spans recorded yet on this conversation. Send a prompt or click <strong>🔭 Blind-Spot Scout</strong> to inspect unmounted repo files.</div>`;
      playheadBadge.textContent = "Empty";
      return;
    }

    const widthPct = Math.max(100, zoomFactor * 100);
    const tickCount = 6;
    const ticksHtml = Array.from({ length: tickCount + 1 }, (_, i) => {
      const pct = (i / tickCount) * 100;
      const t = (totalMs * i) / tickCount;
      return `<span class="daw-tick" style="left:${pct.toFixed(1)}%">${esc(fmtMs(t))}</span>`;
    }).join("");

    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || spans[spans.length - 1];
    const playheadPct = selSpan ? Math.min(100, Math.max(0, (selSpan.start_ms / totalMs) * 100)) : 100;
    if (selSpan) {
      playheadBadge.textContent = `${selSpan.track.toUpperCase()} · ${fmtMs(selSpan.start_ms)}`;
    }

    const activeTracks = TRACK_META.filter((tm) => visibleTracks.has(tm.id));
    const lanesHtml = activeTracks
      .map((tm) => {
        const laneSpans = spans.filter((s) => s.track === tm.id);
        const clipsHtml = laneSpans
          .map((sp) => {
            const leftPct = Math.max(0, Math.min(98, (sp.start_ms / totalMs) * 100));
            const rawWidth = Math.max(1.8, ((sp.end_ms - sp.start_ms) / totalMs) * 100);
            const wPct = Math.min(100 - leftPct, rawWidth);
            const isSel = sp.span_id === selectedSpanId || (sp.frame_id && sp.frame_id === selectedFrameId && !selectedSpanId);
            const statusCls = `daw-status-${sp.status || "ok"}`;
            const isMarker = sp.track === "user" && (sp.kind === "rewind" || sp.kind === "fork" || sp.kind === "amend" || sp.kind === "abort");
            return `
              <button
                type="button"
                class="daw-clip daw-clip-${esc(tm.id)} ${statusCls} ${isSel ? "selected" : ""} ${isMarker ? "daw-clip-marker" : ""}"
                style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"
                data-daw-span="${esc(sp.span_id)}"
                data-daw-frame="${esc(sp.frame_id || "")}"
                aria-label="${esc(`${tm.label}: ${sp.label} (${fmtMs(sp.duration_ms)}, status ${sp.status})`)}"
                title="${esc(`${sp.label} · ${fmtMs(sp.duration_ms)}${sp.tokens ? ` · ${fmtTok(sp.tokens)} tok` : ""}`)}"
              >
                <span class="daw-clip-lbl">${esc(sp.label)}</span>
              </button>
            `;
          })
          .join("");
        return `
          <div class="daw-lane" data-daw-lane="${esc(tm.id)}">
            <div class="daw-lane-hdr" title="${esc(tm.hint)}">
              <span class="daw-lane-icon" aria-hidden="true">${tm.icon}</span>
              <span class="daw-lane-name">${esc(tm.label)}</span>
              <span class="daw-lane-count">${laneSpans.length}</span>
            </div>
            <div class="daw-lane-track">
              <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
              ${clipsHtml || `<span class="daw-lane-empty">—</span>`}
            </div>
          </div>
        `;
      })
      .join("");

    canvasInner.innerHTML = `
      <div class="daw-grid" style="width:${widthPct}%;">
        <div class="daw-ruler">
          <div class="daw-ruler-corner">TRACK</div>
          <div class="daw-ruler-ticks">${ticksHtml}</div>
        </div>
        ${lanesHtml}
      </div>
    `;

    canvasInner.querySelectorAll("[data-daw-span]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        selectedSpanId = btn.dataset.dawSpan;
        const fid = btn.dataset.dawFrame || null;
        const sp = (timelineData?.spans || []).find((s) => s.span_id === selectedSpanId);
        if (sp && (sp.track === "scouts" || sp.track === "subagents" || sp.track === "tools")) {
          activeSubTab = "span";
          syncInspectorTabButtons();
        }
        renderCanvas();
        if (fid) {
          await loadFrame(fid);
        } else {
          renderInspector();
        }
      });
    });
  }

  function syncInspectorTabButtons() {
    container.querySelectorAll("[data-daw-itab]").forEach((b) => {
      const on = b.dataset.dawItab === activeSubTab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
  }

  function renderInspector() {
    const spans = timelineData?.spans || [];
    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || null;
    const frame = inspectedFrame;

    if (frame) {
      const oid = frame.world_inputs?.git_tree_oid ? ` · git ${frame.world_inputs.git_tree_oid.slice(0, 7)}` : "";
      inspectorMeta.innerHTML = `
        <span class="badge badge-warn">Turn ${Number(frame.turn_index) + 1}</span>
        <span class="muted-label">bus rev ${esc(frame.world_inputs?.bus_revision ?? "—")}${esc(oid)}</span>
        <button type="button" class="btn btn-xs" id="daw-btn-return-live">Return to Live</button>
      `;
      inspectorMeta.querySelector("#daw-btn-return-live")?.addEventListener("click", () => {
        inspectedFrame = null;
        selectedFrameId = null;
        selectedSpanId = null;
        notifyBanner();
        renderCanvas();
        renderInspector();
      });
    } else if (selSpan) {
      inspectorMeta.innerHTML = `<span class="badge">${esc(selSpan.track.toUpperCase())}</span> <span class="muted-label">${esc(fmtMs(selSpan.duration_ms))}</span>`;
    } else {
      inspectorMeta.innerHTML = `<span class="muted-label">Click any clip on the timeline to inspect frozen state</span>`;
    }

    if (activeSubTab === "context") {
      if (!frame) {
        inspectorBody.innerHTML = `<div class="muted-label">Select a turn clip (or click 🔍 Inspect on a chat bubble) to inspect the exact KV Context Bus and live drift diff at Turn K.</div>`;
        return;
      }
      const drifts = frame.drift?.bricks || [];
      if (!drifts.length) {
        inspectorBody.innerHTML = `<div class="muted-label">No non-T0 workspace bricks were mounted during Turn ${Number(frame.turn_index) + 1}.</div>`;
        return;
      }
      inspectorBody.innerHTML = `
        <div class="daw-drift-list">
          ${drifts
            .map((d) => {
              const badges = (d.statuses || [])
                .map((st) => {
                  const cls = st === "unchanged" ? "badge-emerald" : st === "modified_on_disk" ? "badge-warn" : "badge-danger";
                  const lbl =
                    st === "modified_on_disk"
                      ? "⚠ modified since T_k"
                      : st === "evicted_from_bus"
                      ? "👻 evicted since T_k"
                      : st === "tier_changed"
                      ? `tier ${d.tier_then}→${d.tier_now}`
                      : st;
                  return `<span class="badge ${cls}">${esc(lbl)}</span>`;
                })
                .join("");
              const diffBlock = d.diff_preview
                ? `<details class="daw-diff-details"><summary>View disk diff (T${Number(frame.turn_index) + 1} → live)</summary><pre class="daw-pre">${esc(d.diff_preview)}</pre></details>`
                : "";
              return `
                <div class="daw-drift-row">
                  <div class="daw-drift-top">
                    <span class="badge badge-${esc(d.tier_then || "T1")}">${esc(d.tier_then || "T1")}</span>
                    <strong>${esc(d.file || d.title)}</strong>
                    ${d.sliced_then ? `<span class="badge">AST sliced</span>` : ""}
                    <span class="muted-label">${fmtTok(d.tokens_then)}t</span>
                    <div class="daw-drift-badges">${badges}</div>
                  </div>
                  ${diffBlock}
                </div>
              `;
            })
            .join("")}
        </div>
      `;
      return;
    }

    if (activeSubTab === "w0") {
      if (!frame) {
        inspectorBody.innerHTML = `<div class="muted-label">Select a turn clip to inspect the exact W0 Working Memory before/after diff.</div>`;
        return;
      }
      const td = frame.drift?.w0_turn_diff || {};
      const ld = frame.drift?.w0_live_diff || {};
      const renderDiff = (title, diff) => `
        <div class="daw-w0-card">
          <div class="section-hdr"><span>${esc(title)}</span><span class="badge">rev ${esc(diff.before_rev ?? 0)} → ${esc(diff.after_rev ?? 0)}</span></div>
          ${
            !diff.changed
              ? `<div class="muted-label">No W0 changes.</div>`
              : `
                ${(diff.added || []).map((it) => `<div class="daw-w0-add">+ [${esc(it.id)}] (${esc(it.section)}) ${esc(it.text)}</div>`).join("")}
                ${(diff.updated || []).map((it) => `<div class="daw-w0-upd">~ [${esc(it.id)}] ${esc(it.before)} → ${esc(it.after)}</div>`).join("")}
                ${(diff.removed || []).map((it) => `<div class="daw-w0-rem">- [${esc(it.id)}] ${esc(it.text)}</div>`).join("")}
              `
          }
        </div>
      `;
      const afterMd = frame.world_inputs?.w0_after?.markdown || "";
      inspectorBody.innerHTML = `
        ${renderDiff(`Turn ${Number(frame.turn_index) + 1} W0 Delta`, td)}
        ${renderDiff(`Drift Since Turn ${Number(frame.turn_index) + 1} → Live`, ld)}
        ${afterMd ? `<details class="daw-diff-details" open><summary>Frozen W0 Markdown @ Turn ${Number(frame.turn_index) + 1}</summary><pre class="daw-pre">${esc(afterMd)}</pre></details>` : ""}
      `;
      return;
    }

    if (activeSubTab === "span") {
      if (selSpan && (selSpan.track === "scouts" || selSpan.track === "subagents")) {
        const a = selSpan.attributes || {};
        const files = a.scout_files || a.files || [];
        const bodyTxt = a.finding || a.output || "";
        const w0Fact = a.suggested_w0_fact || `[${selSpan.label}] ${bodyTxt.slice(0, 240)}`;
        inspectorBody.innerHTML = `
          <div class="daw-scout-card">
            <div class="section-hdr">
              <span>${esc(selSpan.label)}</span>
              <span class="badge badge-emerald">${esc(a.mode || selSpan.kind)} · ${esc(fmtMs(selSpan.duration_ms))}</span>
            </div>
            <div class="muted-label"><strong>Task:</strong> ${esc(a.task || "")}</div>
            ${a.visible_files ? `<div class="muted-label"><strong>Main agent saw:</strong> ${esc((a.visible_files || []).join(", ") || "(none)")}</div>` : ""}
            <div class="muted-label"><strong>Transient lane inspected:</strong> ${esc(files.join(", ") || "(none)")}</div>
            <div class="daw-scout-actions">
              <button type="button" class="btn btn-xs btn-accent" id="daw-btn-inject-w0">💉 Inject Finding into W0</button>
              ${files.length ? `<button type="button" class="btn btn-xs" id="daw-btn-mount-scout-files">📦 Mount ${files.length} File(s)</button>` : ""}
            </div>
            <pre class="daw-pre">${esc(bodyTxt)}</pre>
            ${a.thinking ? `<details class="daw-diff-details"><summary>Transient &lt;think&gt; trace (${a.thinking.length} chars)</summary><pre class="daw-pre">${esc(a.thinking)}</pre></details>` : ""}
          </div>
        `;
        inspectorBody.querySelector("#daw-btn-inject-w0")?.addEventListener("click", async () => {
          await sdk.kv.updateMemory([{ op: "add", section: "verified_facts", text: w0Fact }]);
          await sdk.refreshState();
          scoutStatus.textContent = "Injected scout finding into live W0 working memory.";
        });
        inspectorBody.querySelector("#daw-btn-mount-scout-files")?.addEventListener("click", async () => {
          for (const fp of files) {
            try {
              await sdk.kv.mountFile(fp, "T1");
            } catch {}
          }
          await sdk.refreshState();
        });
        return;
      }

      const parts = [];
      if (selSpan) {
        parts.push(`
          <div class="daw-w0-card">
            <div class="section-hdr"><span>Span: ${esc(selSpan.label)}</span><span class="badge">${esc(selSpan.track)} · ${esc(fmtMs(selSpan.duration_ms))}</span></div>
            <pre class="daw-pre">${esc(JSON.stringify(selSpan.attributes || {}, null, 2))}</pre>
          </div>
        `);
      }
      if (frame) {
        const thinkTxt = frame.thinking_text || "";
        const tevs = frame.exec_trace?.tool_events || frame.receipt?.tool_events || frame.receipt?.tool_calls || [];
        parts.push(`
          <details class="daw-diff-details" ${thinkTxt ? "open" : ""}>
            <summary>Archived &lt;think&gt; trace (${thinkTxt ? `${thinkTxt.length} chars` : "none captured"})</summary>
            <pre class="daw-pre">${esc(thinkTxt || "(no <think> stream captured on this turn)")}</pre>
          </details>
        `);
        if (tevs.length) {
          parts.push(`
            <details class="daw-diff-details" open>
              <summary>Tool Call Waterfall (${tevs.length} calls)</summary>
              <pre class="daw-pre">${esc(JSON.stringify(tevs, null, 2))}</pre>
            </details>
          `);
        }
      }
      inspectorBody.innerHTML = parts.join("") || `<div class="muted-label">Click any clip on the timeline to inspect its full OTel span, tool output, or archived &lt;think&gt; trace.</div>`;
      return;
    }

    if (activeSubTab === "harness") {
      const st = sdk.getState();
      const rp = st?.runtimeParams || {};
      const targetTurn = frame ? Number(frame.turn_index) : Math.max(0, (timelineData?.frames?.length || 1) - 1);
      inspectorBody.innerHTML = `
        <form id="daw-harness-form" class="daw-harness-form">
          <div class="muted-label">Fork a sibling shared-VRAM branch from <strong>Turn ${targetTurn}</strong> with a controlled harness tweak to compare Turn ${targetTurn + 1} vs Turn ${targetTurn + 1}' side by side:</div>
          <div class="daw-harness-grid">
            <label>DPO Scale
              <input id="dh-dpo" type="number" step="0.05" min="0" max="0.60" class="input-compact" value="${esc(rp.dpo_scale ?? 0.35)}" />
            </label>
            <label>Loop Profile
              <select id="dh-loop" class="select-compact">
                <option value="auto">auto</option>
                <option value="pooled_multilang">pooled_multilang</option>
                <option value="python">python</option>
                <option value="js-ts">js-ts</option>
                <option value="rust">rust</option>
              </select>
            </label>
            <label>+Mount Extra Bricks (paths, comma-separated)
              <input id="dh-extra" type="text" class="input-compact" placeholder="e.g. core/auth_engine.py" />
            </label>
            <label>-Drop Bricks (paths/ids, comma-separated)
              <input id="dh-drop" type="text" class="input-compact" placeholder="e.g. noisy_file.py" />
            </label>
            <label style="grid-column: 1 / -1;">Inject W0 Harness Fact / Steering Constraint
              <input id="dh-w0" type="text" class="input-compact" placeholder="e.g. Never mutate Slot #04 without running unit tests first" />
            </label>
          </div>
          <div class="daw-scout-actions">
            <button type="submit" class="btn btn-xs btn-accent">⑂ Fork Branch &amp; Apply Override</button>
          </div>
        </form>
      `;
      inspectorBody.querySelector("#daw-harness-form")?.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const extra = (inspectorBody.querySelector("#dh-extra")?.value || "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        const drop = (inspectorBody.querySelector("#dh-drop")?.value || "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        const overrides = {
          dpo_scale: Number(inspectorBody.querySelector("#dh-dpo")?.value || 0.35),
          loop_detector_profile: inspectorBody.querySelector("#dh-loop")?.value || "auto",
          extra_bricks: extra,
          drop_bricks: drop,
          w0_note: (inspectorBody.querySelector("#dh-w0")?.value || "").trim(),
        };
        const tid = sdk.getState()?.activeThreadId || null;
        await sdk.chat.fork(tid, `Harness Replay @T${targetTurn}`, {
          turnIndex: targetTurn,
          harnessOverrides: overrides,
        });
        inspectedFrame = null;
        selectedFrameId = null;
        notifyBanner();
        await sdk.refreshState();
        await refresh();
      });
    }
  }

  async function refresh() {
    if (loading) return;
    loading = true;
    try {
      const tid = sdk.getState()?.activeThreadId || null;
      timelineData = await sdk.timeline.get(tid);
      renderTrackFilters();
      renderCanvas();
      if (selectedFrameId) {
        const stillExists = (timelineData?.frames || []).some((f) => f.frame_id === selectedFrameId);
        if (stillExists) {
          await loadFrame(selectedFrameId);
        } else {
          inspectedFrame = null;
          selectedFrameId = null;
          notifyBanner();
          renderInspector();
        }
      } else {
        renderInspector();
      }
    } catch {
      // keep existing UI cleanly on transient poll errors
    } finally {
      loading = false;
    }
  }

  // Controls wiring
  container.querySelectorAll("[data-daw-zoom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      zoomFactor = Number(btn.dataset.dawZoom || 1);
      container.querySelectorAll("[data-daw-zoom]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCanvas();
    });
  });

  container.querySelectorAll("[data-daw-itab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSubTab = btn.dataset.dawItab;
      syncInspectorTabButtons();
      renderInspector();
    });
  });

  container.querySelector("#daw-btn-refresh")?.addEventListener("click", () => refresh());
  container.querySelector("#daw-btn-scout")?.addEventListener("click", () => {
    scoutDrawer.classList.toggle("hidden");
  });
  container.querySelector("#daw-scout-cancel")?.addEventListener("click", () => {
    scoutDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-scout-submit")?.addEventListener("click", async () => {
    if (scoutRunning) return;
    scoutRunning = true;
    scoutError = null;
    scoutStatus.textContent = "Running transient KV-Remix Blind-Spot Scout across unmounted files…";
    try {
      const task = container.querySelector("#daw-scout-task")?.value || "";
      const paths = (container.querySelector("#daw-scout-paths")?.value || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await sdk.scouts.runBlindspot({ task, scoutPaths: paths });
      scoutStatus.textContent = res.summary || "Scout complete.";
      selectedSpanId = res?.span?.span_id || null;
      activeSubTab = "span";
      syncInspectorTabButtons();
      await sdk.refreshState();
      await refresh();
    } catch (err) {
      scoutError = err?.message || "Scout failed";
      scoutStatus.textContent = `Scout error: ${scoutError}`;
    } finally {
      scoutRunning = false;
    }
  });

  // External triggers from Chat bubbles (`🔍 Inspect`) and Time-Travel Banner (`Return to Live`)
  const onInspectTurn = async (ev) => {
    const fid = ev?.detail?.frameId;
    if (!fid) return;
    selectedFrameId = fid;
    selectedSpanId = null;
    activeSubTab = ev?.detail?.tab || "context";
    syncInspectorTabButtons();
    await refresh();
    await loadFrame(fid);
  };
  const onReturnLive = () => {
    inspectedFrame = null;
    selectedFrameId = null;
    selectedSpanId = null;
    notifyBanner();
    renderCanvas();
    renderInspector();
  };
  window.addEventListener("kvlink:inspect-turn", onInspectTurn);
  window.addEventListener("kvlink:timetravel-return-live", onReturnLive);

  renderTrackFilters();
  refresh();

  return {
    refresh,
    destroy() {
      window.removeEventListener("kvlink:inspect-turn", onInspectTurn);
      window.removeEventListener("kvlink:timetravel-return-live", onReturnLive);
    },
  };
}
