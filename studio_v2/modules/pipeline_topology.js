/**
 * KVDeck Studio v2 — Honest 4-Slot Pipeline Topology UI & Live Backbone Switcher
 *
 * Visualizes Audio IN (Ear) -> LLM Backbone (Brain) -> Audio OUT (Mouth) (+ Reflex)
 * with unambiguous color-coded badges:
 *   - Emerald:   Neural Link (PlatoEar v5, Duplex-JEPA v5, future PlatoMouth)
 *   - Sky/Amber: TTS Pipeline (MOSS-TTS-Realtime), Affect-Linked TTS, ASR Pipeline
 *   - Muted:     Off / Local Mic Preview
 */
import { api } from "./api_client.js";
import { canLoad, keepingFocus } from "./load_model.js";
import { escapeHtml, showToast } from "./utils.js";
import { aboutLocal } from "./who_answers.js";

export function classifyLinkBadge(linkType) {
  const lt = String(linkType || "off").toLowerCase();
  if (lt === "neural_link") {
    return { dotClass: "link-neural", pillClass: "pill-emerald", shortType: "Neural Link" };
  }
  if (lt === "affect_linked_tts") {
    return { dotClass: "link-affect", pillClass: "pill-amber", shortType: "Neural Affect" };
  }
  if (lt === "tts_pipeline") {
    return { dotClass: "link-tts", pillClass: "pill-sky", shortType: "TTS Pipeline" };
  }
  if (lt === "asr_pipeline") {
    return { dotClass: "link-affect", pillClass: "pill-amber", shortType: "ASR Pipeline" };
  }
  if (lt === "cpu_fallback") {
    return { dotClass: "link-tts", pillClass: "pill-sky", shortType: "CPU Fallback" };
  }
  return { dotClass: "link-off", pillClass: "pill", shortType: "Off" };
}

export function renderVoicePipelinePill(containerEl, topology, { onOpenSlot = () => {} } = {}) {
  if (!containerEl) return;
  if (!topology) {
    containerEl.innerHTML = `<div class="pipeline-strip"><span class="muted-xs">Detecting pipeline topology…</span></div>`;
    return;
  }

  const audioIn = topology.audio_in || {};
  const brain = topology.brain?.active || {};
  const audioOut = topology.audio_out || {};
  const warnings = Array.isArray(topology.compatibility_warnings) ? topology.compatibility_warnings : [];

  const inBadge = classifyLinkBadge(audioIn.link_type);
  const outBadge = classifyLinkBadge(audioOut.link_type);
  const brainDot = brain.status === "live" ? "link-neural" : "link-off";
  const brainShort = String(brain.model_id || "Backbone").split("/").pop();
  const thinkingBadge = String(brain.thinking_badge || topology.thinking_badge || "").trim();
  const brainChipLabel =
    thinkingBadge && (brain.direct_audio_protocol === "flare_audio_embeds" || brain.direct_audio_protocol === "sglang_precomputed_embeddings")
      ? `${brainShort} · ${thinkingBadge}`
      : brainShort;
  const brainTooltip =
    brain.direct_audio_protocol === "flare_audio_embeds"
      ? `flare-h7-chimera-audio · ${brain.model_id || ""} (${brain.direct_audio_url || brain.backend_url || ""}) · ${thinkingBadge || "Thinking: On"}`
      : `Switch LLM Backbone (${brain.direct_audio_url || brain.backend_url || brain.adapter || ""}) · ${thinkingBadge || "Thinking: On"}`;

  const warnHtml = warnings.length
    ? warnings
        .map((w) => `<div class="compat-banner" role="alert"><strong>${escapeHtml(w.code || "WARNING")}:</strong> ${escapeHtml(w.message || String(w))}</div>`)
        .join("")
    : "";

  containerEl.innerHTML = `
    <div class="pipeline-strip" role="group" aria-label="Live Voice Pipeline Topology">
      <button type="button" class="pipe-chip" data-pipe-slot="audio_in" title="${escapeHtml(audioIn.pairing_label || audioIn.badge_label || "Audio IN")}">
        <span class="link-dot ${inBadge.dotClass}"></span>
        <span class="pipe-chip-slot">In</span>
        <span>${escapeHtml(audioIn.badge_label || inBadge.shortType)}</span>
      </button>
      <span class="pipe-arrow" aria-hidden="true">→</span>
      <button type="button" class="pipe-chip" data-pipe-slot="brain" title="${escapeHtml(brainTooltip)}">
        <span class="link-dot ${brainDot}"></span>
        <span class="pipe-chip-slot">Brain</span>
        <span>${escapeHtml(brainChipLabel)}</span>
      </button>
      <span class="pipe-arrow" aria-hidden="true">→</span>
      <button type="button" class="pipe-chip" data-pipe-slot="audio_out" title="${escapeHtml(audioOut.model_id || audioOut.badge_label || "Audio OUT")}">
        <span class="link-dot ${outBadge.dotClass}"></span>
        <span class="pipe-chip-slot">Out</span>
        <span>${escapeHtml(audioOut.badge_label || outBadge.shortType)}</span>
      </button>
    </div>
    ${warnHtml}
  `;

  containerEl.querySelectorAll("[data-pipe-slot]").forEach((btn) => {
    btn.addEventListener("click", () => onOpenSlot(btn.dataset.pipeSlot));
  });
}

/** The menu hangs at the box for the question, which stands in the middle of an empty chat: open to the side with more room, and no higher than that. */
function fitMenu(el) {
  const box = el.offsetParent?.getBoundingClientRect();
  if (!box) return;
  const above = box.top - 64, below = window.innerHeight - box.bottom - 22; // 64: the buttons at the top of the page
  el.style.top = below > above ? "calc(100% + 10px)" : "auto";
  el.style.bottom = below > above ? "auto" : "";
  el.style.maxHeight = `${Math.round(Math.max(above, below, 160))}px`;
}

export function renderBackbonePopover(
  popoverEl,
  topology,
  {
    policyMode = "kv_os",
    cloudAnswers = false,
    onSelectPolicy = () => {},
    onBackboneSelected = () => {},
    onProbeUpdated = () => {},
    onOpenSettings = () => {},
    whoHtml = "",
    onAnswerWith = () => {},
    bindWho = () => {},
    onLoad = () => {},
  } = {},
) {
  if (!popoverEl) return;
  const brain = topology?.brain || {};
  const active = brain.active || {};
  const backbones = Array.isArray(brain.available_backbones) ? brain.available_backbones : [];

  const typing = popoverEl.contains(document.activeElement) && document.activeElement.dataset.whoFind;
  const at = [popoverEl.scrollTop, typing && document.activeElement.selectionStart];
  const html = `${whoHtml}
    <div class="popover-section">
      <div class="popover-label">What goes along with a question</div>
      <div class="popover-row">
        <button type="button" class="chip-btn${policyMode === "kv_os" ? " is-active" : ""}" data-pop-policy="kv_os">Your loaded files</button>
        <button type="button" class="chip-btn${policyMode === "legacy" ? " is-active" : ""}" data-pop-policy="legacy">Only the conversation</button>
      </div>
    </div>
    <div class="popover-row" style="justify-content:space-between;">
      <span class="muted-xs">${escapeHtml(active.model_known === false || !active.context_window ? "" : `Takes ${Number(active.context_window).toLocaleString("en-US")} tokens`)}</span>
      <button type="button" class="btn btn-ghost btn-xs" data-pop-open-pipeline="1">More about models and voice…</button>
    </div>
  `;

  keepingFocus(popoverEl, () => { popoverEl.innerHTML = html; });
  bindWho(popoverEl);
  fitMenu(popoverEl);
  popoverEl.scrollTop = at[0];
  if (typing) {
    const input = popoverEl.querySelector(`[data-who-find="${typing}"]`);
    input?.focus({ preventScroll: true });
    input?.setSelectionRange(at[1], at[1]);
  }
  popoverEl.querySelectorAll("[data-answer-with]").forEach((btn) => btn.addEventListener("click", () => onAnswerWith(btn.dataset.answerWith)));
  popoverEl.querySelector("[data-connect-cloud]")?.addEventListener("click", () => {
    popoverEl.classList.add("is-hidden");
    onOpenSettings("models_cloud");
  });

  popoverEl.querySelectorAll("[data-pop-policy]").forEach((btn) => {
    btn.addEventListener("click", () => onSelectPolicy(btn.dataset.popPolicy));
  });

  popoverEl.querySelector("[data-pop-open-pipeline]")?.addEventListener("click", () => {
    popoverEl.classList.add("is-hidden");
    onOpenSettings("pipeline");
  });

  popoverEl.querySelector("[data-pop-probe]")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    btn.textContent = "Looking…";
    try {
      const res = await api.probeBackends({});
      if (res?.probes) {
        onProbeUpdated(res.probes, res.topology);
      }
    } catch (err) {
      showToast(`Could not look: ${err.message}`, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Look again";
    }
  });

  popoverEl.querySelectorAll("[data-local-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const row = backbones.find((b) => b.id === btn.dataset.localModel);
      if (!row) return;
      if (canLoad(row) || row.state === "loads") {
        onLoad(row.id);
        return;
      }
      const now = row.id === active.id && !brain.change;
      btn.disabled = true;
      try {
        if (!now) {
          const res = await changeLocalModel(row);
          onBackboneSelected(res);
          if (res.waiting) return; // the menu stays open: it says what is waited for
        }
        popoverEl.classList.add("is-hidden");
        if (cloudAnswers) await onAnswerWith("");
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
      }
    });
  });
  popoverEl.querySelectorAll("[data-local-change]").forEach((btn) => btn.addEventListener("click", async () => {
    try {
      onBackboneSelected(await api.swapBackbone({ waiting: btn.dataset.localChange }));
    } catch (err) {
      showToast(err.message, true);
    }
  }));
}

/** To another local model. The server answers at once; the files are read afterwards, and a line says when that is done. */
async function changeLocalModel(row) {
  const speech = row.direct_audio_url;
  const res = await api.swapBackbone({
    backbone_id: row.id,
    backend_url: row.backend_url,
    model_id: row.model_id,
    direct_audio_protocol: row.direct_audio_protocol,
    igor_audio_url: row.direct_audio_protocol === "sglang_precomputed_embeddings" ? speech : undefined,
    qwen4_audio_url: row.direct_audio_protocol === "flare_audio_embeds" ? speech : undefined,
  });
  const model = String(res.model_id || "").split("/").pop();
  const ear = res.topology?.audio_in?.endpoint_url && res.auto_synced_ear?.ear_version ? ` It hears with PlatoEar ${res.auto_synced_ear.ear_version}.` : "";
  showToast(res.waiting ? `${model} answers as soon as this has ended: ${res.waits_for}.` : `${model} answers from now on.${ear}`);
  return res;
}

export function renderPipelineManager(
  containerEl,
  topology,
  // `load`: {progress, under(b), beside(b)}, what stands above the list, under a row and beside it about loading a model (load_model.js)
  { probeMap = {}, onTopologyChanged = () => {}, onProbeUpdated = () => {}, onLoad = () => {}, load = {} } = {},
) {
  if (!containerEl) return;
  if (!topology) {
    containerEl.innerHTML = `<div class="muted-xs">Loading live pipeline topology…</div>`;
    return;
  }

  const audioIn = topology.audio_in || {};
  const brain = topology.brain || {};
  const activeBrain = brain.active || {};
  const backbones = Array.isArray(brain.available_backbones) ? brain.available_backbones : [];
  const audioOut = topology.audio_out || {};
  const reflex = topology.reflex || {};
  const warnings = Array.isArray(topology.compatibility_warnings) ? topology.compatibility_warnings : [];

  const inBadge = classifyLinkBadge(audioIn.link_type);
  const outBadge = classifyLinkBadge(audioOut.link_type);
  const reflexBadge = classifyLinkBadge(reflex.link_type);

  const adapters = Array.isArray(audioIn.available_adapters) ? audioIn.available_adapters : [];
  // The file of an ear that KVDeck knows itself is sent along, but it is no choice of the person's.
  const earFile = audioIn.checkpoint_path || audioIn.checkpoint || "";
  const shippedFile = adapters.some((x) => x.adapter_id === audioIn.adapter_id && x.metadata_source === "builtin" && [x.checkpoint_path, x.checkpoint].includes(earFile));
  const mouths = Array.isArray(audioOut.available_mouths) ? audioOut.available_mouths : [];

  containerEl.innerHTML = `
    ${warnings
      .map(
        (w) =>
          `<div class="compat-banner"><span><strong>${escapeHtml(w.code)}:</strong> ${escapeHtml(w.message)}</span>${
            w.recommended_backbone_id
              ? ` <button type="button" class="btn btn-secondary btn-xs" data-pm-fix-backbone="${escapeHtml(w.recommended_backbone_id)}">Sync Brain → ${escapeHtml(w.recommended_backbone_label || w.recommended_backbone_id)}</button>`
              : ""
          }</div>`,
      )
      .join("")}

    <div class="subcard">
      <div class="subcard-title">
        <span>1. Local models</span>
        <div class="popover-row">
          <span class="pill ${activeBrain.status === "live" ? "pill-emerald" : "pill"}">${activeBrain.status === "live" ? "Runs" : "No answer"}</span>
          <button type="button" class="btn btn-ghost btn-xs" id="pm-probe-btn">Look again</button>
        </div>
      </div>
      ${load.progress || ""}
      <div class="backbone-list">
        ${backbones
          .map((b) => {
            const isAct = b.id === activeBrain.id;
            const dot = b.state === "runs" ? "dot-live" : b.state === "off" ? "dot-idle" : "dot-warn";
            const beside = load.beside?.(b) || "";
            const html = `
              <button type="button" class="backbone-row${isAct ? " is-active" : ""}" data-pm-backbone="${escapeHtml(b.id)}">
                <span class="status-dot ${dot}"></span>
                <div class="backbone-row-main">
                  <div class="backbone-row-title">${escapeHtml(String(b.model_id || "").split("/").pop() || b.name || b.label)}</div>
                  <div class="backbone-row-sub">${escapeHtml([b.name, b.backend_url].filter(Boolean).join(", "))}</div>
                  <div class="backbone-row-sub">${escapeHtml(aboutLocal(b))}</div>
                </div>
                <span class="status-pill ${isAct ? "st-applied" : "st-unsupported"}">${canLoad(b) ? "Load" : b.state === "loads" ? "Loads" : !isAct ? "Choose" : b.state === "off" ? "Chosen" : "Answers"}</span>
              </button>
            `;
            return (beside ? `<div class="who-row">${html}${beside}</div>` : html) + (load.under?.(b) || "");
          })
          .join("")}
      </div>
      <form id="pm-custom-backbone-form" class="form-row">
        <select id="pm-custom-adapter" class="select select-sm" style="max-width:110px;">
          <option value="openai">openai</option>
          <option value="helios">helios</option>
          <option value="llama_cpp">llama_cpp</option>
        </select>
        <input id="pm-custom-url" class="input input-sm" placeholder="http://127.0.0.1:8010 or http://192.168.1.20:8000" required />
        <input id="pm-custom-model" class="input input-sm" placeholder="model_id (e.g. Qwen4-35B-A3B)" required />
        <button type="submit" class="btn btn-primary btn-sm">Connect</button>
      </form>
    </div>

    <div class="slot-grid">
      <form id="pm-ear-form" class="subcard">
        <div class="subcard-title">
          <span>2. Audio IN (Ear)</span>
          <span class="pill ${inBadge.pillClass}">${escapeHtml(inBadge.shortType)}</span>
        </div>
        <div class="muted-xs mono">${escapeHtml(audioIn.badge_label || "")} · ${escapeHtml(audioIn.hidden_size || 2048)}d</div>
        <select id="pm-ear-adapter" class="select select-sm" aria-label="PlatoEar Adapter">
          ${adapters
            .map(
              (a) =>
                `<option value="${escapeHtml(a.adapter_id)}"${a.adapter_id === audioIn.adapter_id ? " selected" : ""}>${escapeHtml(a.pairing_label)} (${escapeHtml(a.hidden_size)}d)</option>`,
            )
            .join("")}
        </select>
        <input id="pm-ear-url" class="input input-sm" value="${escapeHtml(audioIn.endpoint_url || "")}" placeholder="Ear sidecar URL (e.g. http://127.0.0.1:18825)" />
        <input id="pm-ear-ckpt" class="input input-sm" value="${escapeHtml(shippedFile ? "" : earFile)}" placeholder="Optional checkpoint path" />
        <div class="popover-row" style="justify-content:space-between;">
          <div class="popover-row">
            <label class="checkbox-label"><input id="pm-ear-reload" type="checkbox" checked /> <span>Reload sidecar</span></label>
            <label class="checkbox-label"><input id="pm-ear-sync-brain" type="checkbox" checked /> <span>Sync Brain</span></label>
          </div>
          <button type="submit" class="btn btn-secondary btn-sm">Apply Ear</button>
        </div>
      </form>

      <form id="pm-mouth-form" class="subcard">
        <div class="subcard-title">
          <span>3. Audio OUT (Mouth)</span>
          <span class="pill ${outBadge.pillClass}">${escapeHtml(outBadge.shortType)}</span>
        </div>
        <div class="muted-xs mono">${escapeHtml(audioOut.badge_label || "")}</div>
        <select id="pm-mouth-mode" class="select select-sm" aria-label="Audio OUT Engine">
          ${mouths
            .map((m) => {
              const sel = (!audioOut.enabled && m.mouth_mode === "off") || (audioOut.enabled && m.mouth_mode === audioOut.mouth_mode);
              return `<option value="${escapeHtml(m.mouth_mode)}"${sel ? " selected" : ""}>${escapeHtml(m.label)}</option>`;
            })
            .join("")}
        </select>
        <input id="pm-mouth-url" class="input input-sm" value="${escapeHtml(audioOut.endpoint_url || "")}" placeholder="Mouth URL (e.g. http://127.0.0.1:18826)" />
        <div class="popover-row" style="justify-content:space-between;">
          <label class="checkbox-label"><input id="pm-mouth-enabled" type="checkbox"${audioOut.enabled ? " checked" : ""} /> <span>Mouth enabled</span></label>
          <button type="submit" class="btn btn-secondary btn-sm">Apply Mouth</button>
        </div>
      </form>
    </div>

    <form id="pm-reflex-form" class="subcard">
      <div class="subcard-title">
        <span>4. Reflex (Duplex-JEPA + Detached SAD)</span>
        <span class="pill ${reflexBadge.pillClass}">${escapeHtml(reflex.badge_label || reflexBadge.shortType)}</span>
      </div>
      <div class="form-row">
        <select id="pm-reflex-ver" class="select select-sm" style="max-width:120px;">
          ${["v5", "v4b", "v4", "v3b"]
            .map((v) => `<option value="${v}"${v === reflex.version ? " selected" : ""}>Duplex ${v}</option>`)
            .join("")}
        </select>
        <input id="pm-reflex-url" class="input input-sm" value="${escapeHtml(reflex.endpoint_url || "")}" placeholder="Reflex sidecar URL (optional)" />
        <label class="checkbox-label"><input id="pm-reflex-enabled" type="checkbox"${reflex.enabled ? " checked" : ""} /> <span>Enabled</span></label>
        <button type="submit" class="btn btn-secondary btn-sm">Apply Reflex</button>
      </div>
    </form>
  `;

  containerEl.querySelector("#pm-probe-btn")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    btn.textContent = "Looking…";
    try {
      const res = await api.probeBackends({});
      if (res?.probes) onProbeUpdated(res.probes, res.topology);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Look again";
    }
  });

  containerEl.querySelectorAll("[data-pm-backbone]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const preset = backbones.find((b) => b.id === btn.dataset.pmBackbone);
      if (!preset) return;
      if (canLoad(preset) || preset.state === "loads") {
        onLoad(preset.id);
        return;
      }
      try {
        const res = await changeLocalModel(preset);
        onTopologyChanged(res.topology, res.capabilities);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  containerEl.querySelectorAll("[data-pm-fix-backbone]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const bid = btn.dataset.pmFixBackbone;
      if (!bid) return;
      try {
        const res = await api.swapBackbone({ backbone_id: bid, auto_sync_ear: false });
        showToast(`Synced Brain → ${res.model_id}`);
        onTopologyChanged(res.topology, res.capabilities);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  containerEl.querySelector("#pm-custom-backbone-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const res = await api.swapBackbone({
        adapter: containerEl.querySelector("#pm-custom-adapter").value,
        backend_url: containerEl.querySelector("#pm-custom-url").value.trim(),
        model_id: containerEl.querySelector("#pm-custom-model").value.trim(),
      });
      showToast(`Connected backbone → ${res.model_id}`);
      onTopologyChanged(res.topology, res.capabilities);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  containerEl.querySelector("#pm-ear-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const res = await api.swapEar({
        adapter_id: containerEl.querySelector("#pm-ear-adapter").value,
        ear_url: containerEl.querySelector("#pm-ear-url").value.trim(),
        checkpoint_path: containerEl.querySelector("#pm-ear-ckpt").value.trim()
          || (shippedFile && containerEl.querySelector("#pm-ear-adapter").value === audioIn.adapter_id ? earFile : null),
        reload_sidecar: containerEl.querySelector("#pm-ear-reload").checked,
        auto_sync_brain: containerEl.querySelector("#pm-ear-sync-brain")?.checked ?? true,
      });
      const brainNote = res?.auto_swapped_brain?.model_id ? ` · Brain → ${res.auto_swapped_brain.model_id}` : "";
      showToast(`Updated Audio IN (Ear) pipeline${brainNote}`);
      onTopologyChanged(res.topology, res.capabilities);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  containerEl.querySelector("#pm-mouth-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const mMode = containerEl.querySelector("#pm-mouth-mode").value;
    const enabled = mMode !== "off" && containerEl.querySelector("#pm-mouth-enabled").checked;
    try {
      const res = await api.selectChimeraPipeline({
        mouth_mode: mMode,
        mouth_url: containerEl.querySelector("#pm-mouth-url").value.trim(),
        mouth_enabled: enabled,
      });
      showToast("Updated Audio OUT (Mouth) pipeline");
      onTopologyChanged(res.topology, res.capabilities);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  containerEl.querySelector("#pm-reflex-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const res = await api.selectChimeraPipeline({
        duplex_version: containerEl.querySelector("#pm-reflex-ver").value,
        reflex_url: containerEl.querySelector("#pm-reflex-url").value.trim(),
        reflex_enabled: containerEl.querySelector("#pm-reflex-enabled").checked,
      });
      showToast("Updated Reflex pipeline");
      onTopologyChanged(res.topology, res.capabilities);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}
