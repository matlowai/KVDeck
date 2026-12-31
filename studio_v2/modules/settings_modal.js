/**
 * KVDeck Studio v2 — Google Flow-Style 4-Tab Blurred Settings Modal
 *
 * Tabs:
 *   1. General          (8 WCAG Themes, Developer Mode, Clear prompt on submit, Hardware/Context gauge, Shortcuts)
 *   2. Agent & Pipeline (Live Audio IN / LLM Backbone / Audio OUT / Reflex topology manager)
 *   3. Memory           (.kvcore/ 00_core / 01_soul / 02_episodic controls, SHY Sleep, link to Memory Lab)
 *   4. Avatar & Voice   (Echo Guard, Live dBFS meter, Test Voice Output, SteerSpeech 8-dial sliders)
 */
import { formatAecStatusBadge } from "./adaptive_aec.js";
import { api, requestJson } from "./api_client.js";
import { renderModelSampling } from "./model_sampling.js";
import { getDisplayFilters, saveDisplayFilters } from "./message_actions.js";
import { keepingFocus, progressHtml, questionHtml, unloadHtml } from "./load_model.js";
import { renderPipelineManager } from "./pipeline_topology.js";
import { showRecord } from "./record.js";
import { renderSwitches } from "./switches_card.js";
import {
  DEFAULT_VOICE_GREETING_MODE,
  DEFAULT_VOICE_GREETING_TEXT,
  applyDevMode,
  getClearPromptOnSubmit,
  getDevMode,
  getNeuralLinkXray,
  getShowVoiceTranscript,
  getVoiceGreetingMode,
  getVoiceGreetingText,
  setClearPromptOnSubmit,
  setNeuralLinkXray,
  setShowVoiceTranscript,
  setVoiceGreetingMode,
  setVoiceGreetingText,
} from "./theme_manager.js";
import { escapeHtml, fmtCtx, fmtNum, formatTierDisplay, shortHash, showToast } from "./utils.js";

const STEERSPEECH_AXES = [
  "calm",
  "happy",
  "excited",
  "warm",
  "curious",
  "sad",
  "whisper",
  "angry",
];

export function createSettingsModalController({
  state,
  onTopologyChanged,
  onProbeUpdated,
  onLoad = () => {},
  onOpenDoor,
  onRunTestMouth,
  onEchoModeChanged,
  onShowVoiceTranscriptChanged,
  onXrayPrefChanged,
  onThemeChanged,
  onRefreshCore,
  getTutorialsHubHtml = () => "",
  getGuardrailsSummaryHtml = () => "",
  onStartTutorial = () => {},
  onRecoverTutorials = () => {},
  getA11yPrefs = () => ({ srPassthrough: false, earconsEnabled: true }),
  onToggleSrPassthrough = () => {},
  onToggleEarcons = () => {},
  onDescribeView = () => {},
  onDisplayFiltersChanged = () => {},
  getGeneralAdditionsHtml = () => "",
  onBindGeneralAdditions = () => {},
  getLayoutMode = () => "knowledge",
  onSelectLayoutMode = () => {},
  onRenderAppearanceTab = () => {},
  onRenderModelsCloudTab = () => {},
  onRenderProjectsTab = () => {},
  onRenderShortcutsTab = () => {},
  onRenderNotificationsTab = () => {},
  onRenderAgentsTab = () => {},
}) {
  const $ = (id) => document.getElementById(id);
  let activeTab = "general";
  let isOpen = false;

  function renderGeneralTab() {
    const host = $("settings-pane-general");
    if (!host) return;
    const activeLayout = String(getLayoutMode() || state.layoutMode || "knowledge").toLowerCase();
    const devMode = getDevMode();
    const neuralXray =
      state.neuralLinkXray !== undefined ? Boolean(state.neuralLinkXray) : getNeuralLinkXray();
    const clearPrompt = getClearPromptOnSubmit();
    const caps = state.capabilities || {};
    const activeBrain = state.topology?.brain?.active || {};
    const ctxText = fmtCtx(activeBrain.context_window || caps?.limits?.context_tokens) || "window not reported";
    const maxTok = fmtNum(activeBrain.max_tokens || caps?.limits?.default_max_tokens || 262144);

    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>Layout</span>
          <span class="pill pill-mono">${escapeHtml(activeLayout === "engineering" ? "Software Engineering" : "Knowledge Work")}</span>
        </div>
        <div class="layout-card-grid">
          <button type="button" class="layout-choice-card${activeLayout !== "engineering" ? " is-active" : ""}" data-pick-layout="knowledge" aria-pressed="${String(activeLayout !== "engineering")}">
            <div class="layout-wireframe wf-knowledge" aria-hidden="true">
              <div class="wf-pane"></div>
              <div class="wf-pane wf-accent"></div>
            </div>
            <div class="layout-choice-title">Knowledge Work</div>
            <div class="layout-choice-desc">A calm conversation. Tools and further pages are in the menus.</div>
          </button>
          <button type="button" class="layout-choice-card${activeLayout === "engineering" ? " is-active" : ""}" data-pick-layout="engineering" aria-pressed="${String(activeLayout === "engineering")}">
            <div class="layout-wireframe wf-engineering" aria-hidden="true">
              <div class="wf-pane"></div>
              <div class="wf-pane"></div>
              <div class="wf-pane wf-accent"></div>
            </div>
            <div class="layout-choice-title">Software Engineering</div>
            <div class="layout-choice-desc">Changes, preview and terminal beside the conversation, and all pages in the front row.</div>
          </button>
        </div>
      </div>

      <div id="set-agent-commands-row" class="setting-row" hidden></div>
      <div id="set-agent-minutes-row" class="setting-row" hidden></div>
      <div id="set-connected-tool-minutes-row" class="setting-row" hidden></div>
      <div id="set-first-place-row" class="setting-row" hidden></div>
      <div id="set-loop-breaker-mode-row" class="setting-row" hidden></div>
      <div id="set-keep-thinking-row" class="setting-row" hidden></div>
      <div id="set-read-ahead-row" class="setting-row" hidden></div>
      <div id="set-sampling" class="subcard" hidden></div>
      <div id="set-switches" class="subcard" hidden></div>

      <div class="setting-row">
        <div>
          <div class="setting-row-title">Developer Mode</div>
          <div class="setting-row-desc">Shows the raw numbers of each answer, and the Inspector in the sidebar.</div>
        </div>
        <input id="set-dev-mode" type="checkbox"${devMode ? " checked" : ""} aria-label="Toggle Developer Mode" />
      </div>

      <div id="set-neural-xray-row" class="setting-row setting-row-sub${devMode ? "" : " is-hidden"}">
        <div>
          <div class="setting-row-title">Neural Link X-Ray</div>
          <div class="setting-row-desc">Inspect PlatoEar audio tokens mapped to LLM manifold neighbors ([PROS/JELAR], top-2 vocab &amp; cosine). Zero overhead when off.</div>
        </div>
        <input id="set-neural-xray" type="checkbox"${neuralXray ? " checked" : ""}${devMode ? "" : " disabled"} aria-label="Toggle Neural Link X-Ray" />
      </div>

      <div class="setting-row">
        <div>
          <div class="setting-row-title">Empty the box after sending</div>
        </div>
        <input id="set-clear-prompt" type="checkbox"${clearPrompt ? " checked" : ""} aria-label="Toggle clear prompt on submit" />
      </div>

      <div class="subcard">
        <div class="subcard-title"><span>Model and shortcuts</span></div>
        <div class="slot-grid">
          <div class="kv-mini"><div class="kv-mini-label">Model</div><div class="kv-mini-val">${escapeHtml(activeBrain.model_id || caps?.deployment?.model_id || "—")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Context window / Longest answer</div><div class="kv-mini-val">${escapeHtml(ctxText)} · up to ${escapeHtml(maxTok)}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Your files</div><div class="kv-mini-val">${escapeHtml(formatTierDisplay(caps).short)}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Keyboard Shortcuts</div><div class="kv-mini-val">Ctrl+K find anything · Ctrl+/ settings · Ctrl+Shift+I incognito</div></div>
        </div>
      </div>

      <div class="subcard" style="margin-top:12px;">
        <div class="subcard-title">
          <span>Screen reader and sounds</span>
          <button type="button" id="btn-set-describe-view" class="btn btn-ghost btn-xs">Describe this page (Alt+D)</button>
        </div>
        <div class="setting-row">
          <div>
            <div class="setting-row-title">Read answers to the screen reader (Alt+Shift+S)</div>
            <div class="setting-row-desc">For Orca, NVDA and JAWS. Without the thoughts of the model.</div>
          </div>
          <input id="set-sr-passthrough" type="checkbox"${getA11yPrefs().srPassthrough ? " checked" : ""} aria-label="Toggle Screen-Reader Passthrough" />
        </div>
        <div class="setting-row">
          <div>
            <div class="setting-row-title">Small sounds</div>
            <div class="setting-row-desc">When the microphone opens, a file is loaded or an answer is ready.</div>
          </div>
          <input id="set-earcons-enabled" type="checkbox"${getA11yPrefs().earconsEnabled ? " checked" : ""} aria-label="Toggle Procedural Earcons" />
        </div>
      </div>

      <div class="subcard" style="margin-top:12px;">
        <div class="subcard-title">
          <span>How answers are shown</span>
          <span class="pill">Only on the page; the model sees them unchanged</span>
        </div>
        <div class="setting-row">
          <div><div class="setting-row-title">Fold in parts marked <code>&lt;meta&gt;</code> or <code>&lt;note&gt;</code></div></div>
          <input id="set-df-meta" type="checkbox"${getDisplayFilters().collapseMetaTags ? " checked" : ""} />
        </div>
        <div class="setting-row">
          <div><div class="setting-row-title">Highlight speech in quotation marks</div></div>
          <input id="set-df-quotes" type="checkbox"${getDisplayFilters().styleDialogueQuotes ? " checked" : ""} />
        </div>
      </div>

      <div class="subcard" style="margin-top:12px;"><div id="set-kept-by-undo"></div></div>

      ${getGeneralAdditionsHtml()}
      ${getTutorialsHubHtml()}
    `;
    onBindGeneralAdditions(host);
    renderModelSampling(host.querySelector("#set-sampling"), showToast);
    renderSwitches(host.querySelector("#set-switches"), requestJson, showToast);
    renderChoiceRow(host.querySelector("#set-agent-commands-row"), "agent_commands");
    renderNumberRow(host.querySelector("#set-agent-minutes-row"), "agent_minutes");
    renderNumberRow(host.querySelector("#set-connected-tool-minutes-row"), "connected_tool_minutes");
    renderChoiceRow(host.querySelector("#set-first-place-row"), "first_place");
    renderChoiceRow(host.querySelector("#set-loop-breaker-mode-row"), "loop_breaker_mode");
    renderChoiceRow(host.querySelector("#set-keep-thinking-row"), "keep_thinking");
    renderChoiceRow(host.querySelector("#set-read-ahead-row"), "read_ahead");

    host.querySelectorAll("[data-pick-layout]").forEach((btn) => {
      btn.addEventListener("click", () => {
        onSelectLayoutMode(btn.dataset.pickLayout);
        renderGeneralTab();
      });
    });

    host.querySelector("#set-dev-mode")?.addEventListener("change", (ev) => {
      state.devMode = applyDevMode(ev.target.checked);
      const xrayRow = host.querySelector("#set-neural-xray-row");
      const xrayCb = host.querySelector("#set-neural-xray");
      if (xrayRow) xrayRow.classList.toggle("is-hidden", !state.devMode);
      if (xrayCb) xrayCb.disabled = !state.devMode;
      onXrayPrefChanged?.(Boolean(state.devMode && state.neuralLinkXray));
      showToast(`Developer Mode ${state.devMode ? "ON" : "OFF"}`);
    });

    host.querySelector("#set-neural-xray")?.addEventListener("change", (ev) => {
      state.neuralLinkXray = setNeuralLinkXray(ev.target.checked);
      const effective = Boolean(state.devMode && state.neuralLinkXray);
      onXrayPrefChanged?.(effective);
      showToast(`Neural Link X-Ray ${effective ? "ON" : "OFF"}`);
    });

    host.querySelector("#set-clear-prompt")?.addEventListener("change", (ev) => {
      state.clearPromptOnSubmit = setClearPromptOnSubmit(ev.target.checked);
    });
    host.querySelector("#set-sr-passthrough")?.addEventListener("change", (ev) => {
      onToggleSrPassthrough(ev.target.checked);
    });
    host.querySelector("#set-earcons-enabled")?.addEventListener("change", (ev) => {
      onToggleEarcons(ev.target.checked);
    });
    const updateDf = () => {
      const next = saveDisplayFilters({
        ...getDisplayFilters(),
        collapseMetaTags: Boolean(host.querySelector("#set-df-meta")?.checked),
        styleDialogueQuotes: Boolean(host.querySelector("#set-df-quotes")?.checked),
      });
      state.displayFilters = next;
      onDisplayFiltersChanged(next);
    };
    host.querySelector("#set-df-meta")?.addEventListener("change", updateDf);
    host.querySelector("#set-df-quotes")?.addEventListener("change", updateDf);
    host.querySelector("#btn-set-describe-view")?.addEventListener("click", () => {
      close();
      onDescribeView();
    });
    host.querySelectorAll("[data-tut-start]").forEach((btn) => {
      btn.addEventListener("click", () => {
        close();
        onStartTutorial(btn.dataset.tutStart, { runMode: btn.dataset.tutMode || "watch" });
      });
    });
    host.querySelector("#btn-tut-recover")?.addEventListener("click", () => {
      onRecoverTutorials();
    });
  }

  function renderPipelineTab() {
    const host = $("settings-pane-pipeline");
    if (!host) return;
    renderPipelineManager(host, state.topology, {
      probeMap: state.probeMap || {},
      load: { progress: progressHtml(state), under: (b) => questionHtml(state, b), beside: unloadHtml },
      onLoad,
      onTopologyChanged(topo, caps) {
        onTopologyChanged(topo, caps);
        renderPipelineTab();
      },
      onProbeUpdated(probes, topology) {
        onProbeUpdated(probes, topology);
        renderPipelineTab();
      },
    });
    const grHtml = getGuardrailsSummaryHtml();
    if (grHtml) {
      const wrap = document.createElement("div");
      wrap.innerHTML = grHtml;
      host.appendChild(wrap);
      host.querySelector("#btn-settings-open-guardrails")?.addEventListener("click", () => {
        close();
        onOpenDoor("guardrails");
      });
    }
  }

  /** A setting of this workspace with a few choices. Names and text come from the server, so a new choice needs no change here. */
  async function renderChoiceRow(row, key) {
    const id = `set-${key.replaceAll("_", "-")}`;
    const show = (config) => {
      const field = (config.schema || []).find((f) => f.key === key);
      if (!field?.choices) return;
      const now = config.values[key];
      row.innerHTML = `
        <div>
          <label class="setting-row-title" for="${id}">${escapeHtml(field.label)}</label>
          <div class="setting-row-desc">${escapeHtml(field.description)}</div>
        </div>
        <select id="${id}" class="select select-sm" style="flex:0 0 auto;">
          ${field.choices.map((c) => `<option value="${escapeHtml(c)}"${c === now ? " selected" : ""}>${escapeHtml(c)}</option>`).join("")}
        </select>`;
      row.hidden = false;
      row.querySelector("select").addEventListener("change", async (ev) => {
        try {
          show(await requestJson("/api/studio/config", { method: "POST", body: { [key]: ev.target.value } }));
          row.querySelector("select").focus();
        } catch (err) {
          ev.target.value = now;
          showToast(`Not saved: ${err.message}`, true);
        }
      });
    };
    try {
      show(await requestJson("/api/studio/config"));
    } catch {
      // without the settings the row stays hidden
    }
  }

  /** The same for a number. An empty field is 0. */
  async function renderNumberRow(row, key) {
    const id = `set-${key.replaceAll("_", "-")}`;
    const show = (config) => {
      const field = (config.schema || []).find((f) => f.key === key);
      if (!field) return;
      const now = config.values[key];
      row.innerHTML = `
        <div>
          <label class="setting-row-title" for="${id}">${escapeHtml(field.label)}</label>
          <div class="setting-row-desc">${escapeHtml(field.description)}</div>
        </div>
        <span style="flex:0 0 auto;"><input id="${id}" class="input input-sm" type="number" inputmode="decimal" min="${field.min ?? 0}" step="any" style="width:6em; min-width:0;"
          placeholder="none" value="${now || ""}" /> ${escapeHtml(field.unit || "")}</span>`;
      row.hidden = false;
      row.querySelector("input").addEventListener("change", async (ev) => {
        try {
          show(await requestJson("/api/studio/config", { method: "POST", body: { [key]: Number(ev.target.value || 0) } }));
        } catch (err) {
          ev.target.value = now || "";
          showToast(`Not saved: ${err.message}`, true);
        }
      });
    };
    try {
      show(await requestJson("/api/studio/config"));
    } catch {
      // without the settings the row stays hidden
    }
  }

  function renderMemoryTab() {
    const host = $("settings-pane-memory");
    if (!host) return;
    const core = state.canonicalCore || {};
    const layers = core.canonical_layers || {};
    const l1 = layers["01_soul"] || {};
    const l2 = layers["02_episodic"] || {};
    const factsCount = Array.isArray(l2.facts) ? l2.facts.length : 0;
    const tombCount = Array.isArray(l2.tombstones) ? l2.tombstones.length : 0;

    host.innerHTML = `
      <div class="subcard">
        <div class="subcard-title">
          <span>.kvcore/ 4-Layer Cartridge Quick View</span>
          <span class="pill pill-mono">sha256: ${escapeHtml(shortHash(core.core_sha256))}</span>
        </div>
        <div class="slot-grid">
          <div class="kv-mini"><div class="kv-mini-label">00_core</div><div class="kv-mini-val">${escapeHtml(core.core_id || "workspace_core")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">01_soul</div><div class="kv-mini-val">${escapeHtml(l1.name || core.soul_id || "Default")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">02_episodic</div><div class="kv-mini-val">${factsCount} active facts · ${tombCount} RetconShear tombstones</div></div>
          <div class="kv-mini"><div class="kv-mini-label">Active Bricks</div><div class="kv-mini-val">${(state.studioState?.activeBricks || []).length} mounted on KV bus</div></div>
        </div>
        <div class="popover-row">
          <button type="button" id="set-shy-sleep" class="btn btn-secondary btn-sm">Tidy up the memory</button>
          <button type="button" id="set-open-memory-lab" class="btn btn-primary btn-sm">Open Memory Lab</button>
        </div>
      </div>
      <div id="set-compose-mode-row" class="setting-row" hidden></div>
      <div id="set-second-reader-row" class="setting-row" hidden></div>
      <div id="set-second-try-row" class="setting-row" hidden></div>
      <div id="set-load-found-files-row" class="setting-row" hidden></div>
      <div id="set-asked-file-row" class="setting-row" hidden></div>
      <div id="set-after-edit-row" class="setting-row" hidden></div>
      <div id="set-store-behind-row" class="setting-row" hidden></div>
      <div id="set-keep-taken-out-row" class="setting-row" hidden></div>
      <div id="set-needed-files-row" class="setting-row" hidden></div>
      <div id="set-compile-on-save-row" class="setting-row" hidden></div>
      <div id="set-needed-files-line" class="setting-row" hidden></div>
    `;
    renderChoiceRow(host.querySelector("#set-compose-mode-row"), "compose_mode");
    renderChoiceRow(host.querySelector("#set-second-reader-row"), "second_reader");
    renderChoiceRow(host.querySelector("#set-second-try-row"), "second_try");
    renderChoiceRow(host.querySelector("#set-load-found-files-row"), "load_found_files");
    renderChoiceRow(host.querySelector("#set-asked-file-row"), "asked_file");
    renderChoiceRow(host.querySelector("#set-after-edit-row"), "after_edit");
    renderChoiceRow(host.querySelector("#set-store-behind-row"), "store_behind");
    renderChoiceRow(host.querySelector("#set-keep-taken-out-row"), "keep_taken_out");
    renderChoiceRow(host.querySelector("#set-needed-files-row"), "needed_files");
    renderChoiceRow(host.querySelector("#set-compile-on-save-row"), "compile_on_save");
    showRecord(host.querySelector("#set-needed-files-line"));

    host.querySelector("#set-shy-sleep")?.addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = "Tidying up…";
      try {
        const res = await api.runSleepConsolidate({});
        showToast(`The memory is tidied up. ${res.decayed_bricks ?? 0} notes count less now.`);
        await onRefreshCore();
        renderMemoryTab();
      } catch (err) {
        showToast(`Not tidied up: ${err.message}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Tidy up the memory";
      }
    });

    host.querySelector("#set-open-memory-lab")?.addEventListener("click", () => {
      close();
      onOpenDoor("memory");
    });
  }

  function renderAvatarTab() {
    const host = $("settings-pane-avatar");
    if (!host) return;
    const steering = state.topology?.audio_out?.steering || {};
    const axes = steering.axes?.length ? steering.axes : STEERSPEECH_AXES;
    const scales = steering.effective_scales || axes.map(() => 0);
    const voicePack = state.chimeraStatus?.voice_pack?.active_persona || "hero";
    const showTranscript =
      state.showVoiceTranscript !== undefined ? Boolean(state.showVoiceTranscript) : getShowVoiceTranscript();
    const effort = String(
      state.voiceReasoningEffort ||
        state.topology?.voice_reasoning_effort ||
        state.chimeraStatus?.voice_reasoning_effort ||
        "low",
    ).toLowerCase();
    const greetingMode = String(
      state.voiceGreetingMode || getVoiceGreetingMode() || DEFAULT_VOICE_GREETING_MODE,
    ).toLowerCase();
    const greetingText = String(
      state.voiceGreetingText || getVoiceGreetingText() || DEFAULT_VOICE_GREETING_TEXT,
    );
    const aecSnap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
    const aecBadge = formatAecStatusBadge(aecSnap, { greetingMode });

    const brainActive = state.topology?.brain?.active || {};
    const thinkingOffNative = brainActive.thinking_off_supported !== false;
    const effortSubLabel = thinkingOffNative
      ? "Native Thinking: Off (0 think tokens)"
      : "Thinking: On";

    host.innerHTML = `
      <div class="setting-row">
        <div>
          <div class="setting-row-title">Show live text &amp; thinking during voice</div>
          <div class="setting-row-desc">Streams live answer text and collapsible reasoning beneath the Voice Orb as the Brain generates.</div>
        </div>
        <input id="set-show-voice-transcript" type="checkbox"${showTranscript ? " checked" : ""} aria-label="Show live text and thinking during voice" />
      </div>

      <div class="subcard">
        <div class="subcard-title">
          <span>Opening Greeting (Auto-Calibrates AEC)</span>
          <span class="pill pill-mono">${escapeHtml(greetingMode)}</span>
        </div>
        <div class="form-row" style="align-items:center;">
          <select id="set-voice-greeting-mode" class="select select-sm" aria-label="Opening Greeting Mode">
            <option value="static"${greetingMode === "static" ? " selected" : ""}>Custom Greeting (Static · Instant AEC Lock)</option>
            <option value="llm_dynamic"${greetingMode === "llm_dynamic" ? " selected" : ""}>LLM Dynamic (Active Soul)</option>
            <option value="off"${greetingMode === "off" ? " selected" : ""}>Off (Silent)</option>
          </select>
        </div>
        <div id="set-voice-greeting-text-row" class="form-row${greetingMode === "static" ? "" : " is-hidden"}" style="margin-top:8px;align-items:center;">
          <input id="set-voice-greeting-text" type="text" class="input" maxlength="240" value="${escapeHtml(greetingText)}" placeholder="Yo! Ready when you are." aria-label="Custom Opening Greeting Text" />
          <button type="button" id="set-voice-greeting-save" class="btn btn-secondary btn-sm">Save</button>
        </div>
      </div>

      <div class="subcard">
        <div class="subcard-title">
          <span>Voice Thinking &amp; Reasoning Effort</span>
          <span class="pill pill-mono">${escapeHtml(effortSubLabel)}</span>
        </div>
        <div class="form-row" style="align-items:center;">
          <select id="set-voice-reasoning-effort" class="select select-sm" aria-label="Voice Reasoning Effort">
            <option value="off"${effort === "off" ? " selected" : ""}>Off (Instant Voice · 0 think tokens)</option>
            <option value="low"${effort === "low" ? " selected" : ""}>Low · Fast Voice (Reasoning strength: 8)</option>
            <option value="medium"${effort === "medium" ? " selected" : ""}>Medium · Balanced (Reasoning strength: 32)</option>
            <option value="high"${effort === "high" ? " selected" : ""}>High · Deep (Reasoning strength: 256)</option>
            <option value="xhigh"${effort === "xhigh" ? " selected" : ""}>Max · xHigh (Reasoning strength: 512)</option>
          </select>
        </div>
      </div>

      <div class="subcard">
        <div class="subcard-title">
          <span>Desktop-Speaker Adaptive AEC &amp; Mic Check</span>
          <span id="set-aec-badge" class="pill pill-mono">${escapeHtml(aecBadge)}</span>
        </div>
        <div class="form-row" style="align-items:center;">
          <select id="set-echo-mode" class="select select-sm" aria-label="Echo Guard Mode">
            <option value="full_duplex_aec"${state.echoMode === "full_duplex_aec" ? " selected" : ""}>Full-Duplex Adaptive AEC (5–420 ms NLMS)</option>
            <option value="half_duplex_mute"${state.echoMode === "half_duplex_mute" ? " selected" : ""}>Half-Duplex Auto-Mute</option>
            <option value="push_to_talk"${state.echoMode === "push_to_talk" ? " selected" : ""}>Push-to-Talk (Space)</option>
          </select>
          <button type="button" id="set-test-mouth" class="btn btn-secondary btn-sm">Test Voice Output</button>
        </div>
        <div class="popover-label-row">
          <span class="muted-xs">Live Mic Level</span>
          <span id="set-mic-dbfs" class="mono muted-xs">${Math.round(state.micDbfs ?? -54)} dB</span>
        </div>
        <div class="mic-meter-track">
          <div id="set-mic-fill" class="mic-meter-fill" style="width:${Math.round((state.micNormLevel || 0) * 100)}%"></div>
        </div>
        <div class="muted-xs mono">Active voice reference: ${escapeHtml(voicePack)} · 24 kHz output</div>
      </div>

      <form id="set-steerspeech-form" class="subcard">
        <div class="subcard-title">
          <span>SteerSpeech-CH3v5b (8/8 Dials · α=0 Exact Identity Bypass)</span>
          <div class="popover-row">
            <button type="button" id="set-dials-reset" class="btn btn-ghost btn-xs">Zero All</button>
            <button type="submit" class="btn btn-primary btn-xs">Apply Dials</button>
          </div>
        </div>
        <div class="dial-grid">
          ${axes
            .map((axis, i) => {
              const val = Number(scales[i] ?? 0);
              const max = axis === "angry" ? 0.75 : 1.0;
              return `
                <label class="dial-row">
                  <div class="dial-head"><span>${escapeHtml(axis)}</span><span data-dial-val="${escapeHtml(axis)}">${val.toFixed(2)}</span></div>
                  <input type="range" min="0" max="${max}" step="0.05" value="${val.toFixed(2)}" data-dial-axis="${escapeHtml(axis)}" />
                </label>
              `;
            })
            .join("")}
        </div>
      </form>
    `;

    host.querySelector("#set-show-voice-transcript")?.addEventListener("change", (ev) => {
      const enabled = setShowVoiceTranscript(ev.target.checked);
      state.showVoiceTranscript = enabled;
      onShowVoiceTranscriptChanged?.(enabled);
    });
    host.querySelector("#set-voice-greeting-mode")?.addEventListener("change", async (ev) => {
      const val = setVoiceGreetingMode(ev.target.value);
      state.voiceGreetingMode = val;
      host.querySelector("#set-voice-greeting-text-row")?.classList.toggle("is-hidden", val !== "static");
      try {
        const res = await api.selectChimeraPipeline({
          greeting_mode: val,
          greeting_text: state.voiceGreetingText || DEFAULT_VOICE_GREETING_TEXT,
        });
        if (res?.topology) onTopologyChanged(res.topology, res.capabilities || state.capabilities);
      } catch {
        // local preference already saved
      }
      renderAvatarTab();
      showToast(`Opening greeting → ${val}`);
    });
    const saveGreetingText = async () => {
      const inp = host.querySelector("#set-voice-greeting-text");
      if (!inp) return;
      const clean = setVoiceGreetingText(inp.value);
      state.voiceGreetingText = clean;
      inp.value = clean;
      try {
        const res = await api.selectChimeraPipeline({
          greeting_mode: state.voiceGreetingMode || DEFAULT_VOICE_GREETING_MODE,
          greeting_text: clean,
        });
        if (res?.topology) onTopologyChanged(res.topology, res.capabilities || state.capabilities);
      } catch {
        // local preference already saved
      }
      showToast("Saved opening greeting text");
    };
    host.querySelector("#set-voice-greeting-save")?.addEventListener("click", saveGreetingText);
    host.querySelector("#set-voice-greeting-text")?.addEventListener("change", saveGreetingText);
    host.querySelector("#set-voice-reasoning-effort")?.addEventListener("change", async (ev) => {
      const val = ev.target.value || "low";
      state.voiceReasoningEffort = val;
      try {
        const res = await api.selectChimeraPipeline({ voice_reasoning_effort: val });
        if (res?.topology) onTopologyChanged(res.topology, res.capabilities || state.capabilities);
        const toastMsg =
          val === "off"
            ? "Voice thinking → Off (Instant Voice)"
            : `Voice reasoning effort → ${val}`;
        showToast(toastMsg);
        renderAvatarTab();
      } catch (err) {
        showToast(`Failed to update voice reasoning effort: ${err.message}`, true);
      }
    });
    host.querySelector("#set-echo-mode")?.addEventListener("change", (ev) => {
      onEchoModeChanged(ev.target.value);
    });
    host.querySelector("#set-test-mouth")?.addEventListener("click", () => {
      onRunTestMouth();
    });

    host.querySelectorAll("[data-dial-axis]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const lbl = host.querySelector(`[data-dial-val="${inp.dataset.dialAxis}"]`);
        if (lbl) lbl.textContent = Number(inp.value).toFixed(2);
      });
    });

    host.querySelector("#set-dials-reset")?.addEventListener("click", () => {
      host.querySelectorAll("[data-dial-axis]").forEach((inp) => {
        inp.value = "0.00";
        const lbl = host.querySelector(`[data-dial-val="${inp.dataset.dialAxis}"]`);
        if (lbl) lbl.textContent = "0.00";
      });
    });

    host.querySelector("#set-steerspeech-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const map = {};
      host.querySelectorAll("[data-dial-axis]").forEach((inp) => {
        map[inp.dataset.dialAxis] = Number(inp.value) || 0;
      });
      try {
        await api.updateSteerSpeechLora({ steering_scales: map });
        const topo = await api.getPipelineTopology();
        onTopologyChanged(topo, state.capabilities);
        showToast("Updated SteerSpeech 8-dial scales");
        renderAvatarTab();
      } catch (err) {
        showToast(`SteerSpeech update failed: ${err.message}`, true);
      }
    });
  }

  function selectTab(tab) {
    activeTab = tab || "general";
    const sc = document.querySelector(".settings-content");
    if (sc) sc.scrollTop = 0;
    document.querySelectorAll(".settings-tab").forEach((b) => {
      const act = b.dataset.stab === activeTab;
      b.classList.toggle("is-active", act);
      b.setAttribute("aria-selected", String(act));
    });
    document.querySelectorAll(".settings-pane").forEach((p) => {
      p.classList.toggle("is-active", p.id === `settings-pane-${activeTab}`);
    });
    if (activeTab === "general") renderGeneralTab();
    else if (activeTab === "appearance") onRenderAppearanceTab($("settings-pane-appearance"));
    else if (activeTab === "models_cloud") onRenderModelsCloudTab($("settings-pane-models_cloud"));
    else if (activeTab === "pipeline") renderPipelineTab();
    else if (activeTab === "projects") onRenderProjectsTab($("settings-pane-projects"));
    else if (activeTab === "shortcuts") onRenderShortcutsTab($("settings-pane-shortcuts"));
    else if (activeTab === "notifications") onRenderNotificationsTab($("settings-pane-notifications"));
    else if (activeTab === "agents") onRenderAgentsTab($("settings-pane-agents"));
    else if (activeTab === "memory") renderMemoryTab();
    else if (activeTab === "avatar") renderAvatarTab();
  }

  function open(tab = "general") {
    isOpen = true;
    const bd = $("settings-modal-backdrop");
    if (bd) {
      bd.classList.remove("is-hidden");
      bd.setAttribute("aria-hidden", "false");
    }
    selectTab(tab);
  }

  function close() {
    isOpen = false;
    const bd = $("settings-modal-backdrop");
    if (bd) {
      bd.classList.add("is-hidden");
      bd.setAttribute("aria-hidden", "true");
    }
  }

  function updateMicMeter(normLevel, dbfs) {
    if (!isOpen || activeTab !== "avatar") return;
    const lbl = $("set-mic-dbfs");
    const fill = $("set-mic-fill");
    if (lbl) lbl.textContent = `${Math.round(dbfs)} dB`;
    if (fill) fill.style.width = `${Math.round(normLevel * 100)}%`;
  }

  function updateAecBadge(badgeText) {
    if (!isOpen || activeTab !== "avatar") return;
    const badge = $("set-aec-badge");
    if (badge && badgeText) badge.textContent = badgeText;
  }

  function wire() {
    document.querySelectorAll(".settings-tab").forEach((btn) => {
      btn.addEventListener("click", () => selectTab(btn.dataset.stab));
    });
    $("btn-settings-close")?.addEventListener("click", close);
    $("settings-modal-backdrop")?.addEventListener("click", (ev) => {
      if (ev.target.id === "settings-modal-backdrop") close();
    });
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && isOpen) {
        close();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key === "/") {
        ev.preventDefault();
        if (isOpen) close();
        else open(activeTab);
      }
    });
  }

  /** A model is being loaded, and the list is in sight. */
  function drawModels() {
    const host = $("settings-pane-pipeline");
    if (isOpen && activeTab === "pipeline" && host) keepingFocus(host, renderPipelineTab);
  }

  return { open, close, selectTab, drawModels, updateMicMeter, updateAecBadge, isOpen: () => isOpen, wire };
}
