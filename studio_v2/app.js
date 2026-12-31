/**
 * KVDeck Studio v2 — Thin Multi-Door Bootstrapper & Door 1 Chat Controller
 */
import { DBFS_FLOOR, DEFAULT_MAX_TOKENS, api, connectDirectAudioWs } from "./api.js";
import { createA11yAndWatchdogController } from "./modules/a11y_voice.js";
import { createAppearanceAndPrefsController } from "./modules/appearance_and_prefs.js";
import { createArenaCompareController } from "./modules/arena_compare.js";
import { createChallengeDrawerController } from "./modules/challenge_drawer.js";
import { createCloudProvidersUiController } from "./modules/cloud_providers_ui.js";
import { createCommandPaletteController } from "./modules/command_palette.js";
import { createMemoryLabController } from "./modules/door_memory.js";
import { createVoiceStageController } from "./modules/door_voice.js";
import { createLoadedLine } from "./modules/loaded_line.js";
import { oneAtATime } from "./modules/one_at_a_time.js";
import { createComeBack } from "./modules/come_back.js";
import { createFirstPlace } from "./modules/first_place.js";
import { createGuardrailsController } from "./modules/guardrails_panel.js";
import { createInspectorDrawerController } from "./modules/inspector_drawer.js";
import { createKvCoreWizardController } from "./modules/kvcore_wizard.js";
import { createLayoutModesController, placeTools } from "./modules/layout_modes.js";
import { createMissionControlController } from "./modules/mission_control.js";
import { createDeskController } from "./modules/desk.js";
import { createOverviewHudController } from "./modules/overview_hud.js";
import { createRightSplitStageController } from "./modules/right_split_stage.js";
import { createThreadMenuController } from "./modules/thread_menu.js";
import {
  applyDisplayRenderFilters,
  createMessageActionsController,
  ensureTurnSwipes,
  getDisplayFilters,
  renderMessageActionBarHtml,
} from "./modules/message_actions.js";
import { renderBackbonePopover } from "./modules/pipeline_topology.js";
import { createSettingsModalController } from "./modules/settings_modal.js";
import { createSigkvController } from "./modules/sigkv_steer.js";
import { reconcileHistory } from "./modules/thread_history.js";
import { createSkinHostController } from "./modules/skin_host.js";
import { createSlashComposerController, parseSlashInvocation } from "./modules/slash_commands.js";
import { applyTheme, initThemeAndPrefs } from "./modules/theme_manager.js";
import { createTutorialEngineController } from "./modules/tutorial_engine.js";
import { clientId as cockpitClient } from "./modules/cockpit_tools.js";
import { createWebMCPController } from "./modules/webmcp.js";
import { createAgentFiles } from "./modules/agent_files.js";
import { changes } from "./modules/changes.js";
import { createChatBeside } from "./modules/chat_beside.js";
import { createAgentsLine } from "./modules/agents_line.js";
import {
  TIER0_CHECK_SUBTITLE,
  escapeHtml,
  fmtCtx,
  fmtMs,
  fmtNum,
  formatTierDisplay,
  resolvePlatoEarPairing,
  resolveVoiceOrbPresentation,
  showToast,
} from "./modules/utils.js";
import { createNotices } from "./modules/notices.js";
import { renderApprovals } from "./modules/approvals.js";
import { showAwayFiles } from "./modules/away_files.js";
import { showCutNotes } from "./modules/cut_notes.js";
import { authFetch, requestJson } from "./modules/api_client.js";
import { createVoiceRecordings, makeVoiceTurn, renderVoiceBubbleHtml } from "./modules/voice_recordings.js";
import { workspaceFileOptionsHtml } from "./modules/workspace_files.js";
import { isPhone, startPhone } from "./modules/phone.js";
import { answerHtml } from "./modules/answer_text.js";
import { addStep, addWords, atEnd, circleLine, createLiveAnswer, fillRow, heard, nowDoes, stepsHtml, thinkOpen, thinkTitle, waitLine } from "./modules/live_answer.js";
import { createStopper, stoppedLine } from "./modules/stop_answer.js";
import { startLater, troubleOf } from "./modules/trouble.js";
import { testedLine } from "./modules/what_was_tested.js";
import { changedByCommand, wireWithout, withoutHtml } from "./modules/without_files.js";
import { createAddServer } from "./modules/add_server.js";
import { canLoad, createLoadModel, progressHtml } from "./modules/load_model.js";
import { bothHtml, lookAgain, versionsHtml } from "./modules/look_again.js";
import { answeredLine, bindWho, choiceOf, chosenModel, isMixed, modelLabel, noteHtml, whoSectionHtml } from "./modules/who_answers.js";

// Back-compat re-exports for existing unit tests & consumers
export {
  TIER0_CHECK_SUBTITLE,
  escapeHtml,
  formatTierDisplay,
  resolvePlatoEarPairing,
  resolveVoiceOrbPresentation,
};

const state = {
  activeDoor: "chat",
  voiceModeActive: false,
  sidebarCollapsed: false,
  activeLayer: "00_core",
  drawerOpen: false,
  drawerTab: "config",
  policyMode: "kv_os",
  ephemeralMode: false,
  codingAgentMode: false,
  enableToolsMode: true,
  activeAgentRun: null,
  displayFilters: getDisplayFilters(),
  theme: "obsidian-dark",
  layoutMode: "knowledge",
  chatWidth: "default",
  chatSteps: "default",
  overview: null,
  missionControl: null,
  cloudProviders: null,
  devMode: false,
  neuralLinkXray: false,
  lastEarXray: null,
  clearPromptOnSubmit: true,
  showVoiceTranscript: true,
  voiceReasoningEffort: "low",
  voiceGreetingMode: "static",
  voiceGreetingText: "Yo! Ready when you are.",
  voiceGreetingSent: false,
  capabilities: null,
  topology: null,
  probeMap: {},
  studioState: null,
  effectiveConfig: null,
  canonicalCore: null,
  presets: [],
  files: [],
  filesStatus: "loading",
  chimeraStatus: null,
  events: [],
  latestCursor: 0,
  chatTurns: [],
  chatStreaming: false,
  lastCompareResult: null,
  compareSelectedFiles: new Set(),
  sse: null,
  audioWs: null,
  audioWsStatus: "disconnected",
  audioReceiver: null,
  micStreamer: null,
  micActive: false,
  micMuted: false,
  micFramesSent: 0,
  micFramesSuppressed: 0,
  micRms: 0,
  micDbfs: DBFS_FLOOR,
  micNormLevel: 0,
  micPeakNorm: 0,
  micPeakHoldTs: 0,
  echoMode: "push_to_talk",
  pttPressed: false,
  lastAutoBargeInMs: 0,
  voiceCaption: "",
  voiceOrbState: "check",
  voiceSessionReady: null,
  voiceStatus: null,
  voiceLiveTurnId: null,
  voiceLiveThinking: "",
  voiceLiveText: "",
  voiceLiveThinkingOpen: true,
  voiceLiveThinkingUserToggled: false,
  voiceLiveStreaming: false,
  lastDuplexState: null,
  testingMouth: false,
  speechDetected: false,
  appendedVoiceTurnIds: new Set(),
};

const $ = (id) => document.getElementById(id);

let voiceStage = null;
let inspector = null;
let memoryLab = null;
let arenaCompare = null;
let settingsModal = null;
let skinHost = null;
let webmcp = null;
let agentsLine = null;
let firstPlace = null;
let loadedLine = null;
let agentFiles = null;
let guardrailsCtrl = null;
let missionControlCtrl = null;
let deskCtrl = null;
let slashComposer = null;
let tutorialsCtrl = null;
let cmdPalette = null;
let a11yCtrl = null;
let messageActions = null;
const stopper = createStopper({
  stopOnServer: (id) => requestJson("/api/studio/chat/stop", { method: "POST", body: { answer_id: id } }),
  onChange: () => syncComposerButtons(),
  isSpeaking: () => state.voiceOrbState === "speaking",
  silence: () => voiceStage?.triggerBargeIn("studio_v2_stop"),
});
const comeBack = createComeBack({
  state,
  join: joinAnswer,
  land: landAtLast,
  putBack(question) {
    const input = $("chat-input");
    if (!input || input.value.trim()) return;
    input.value = question;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  },
});
let challengeDrawer = null;
let sigkvCtrl = null;
let kvCoreWizard = null;
let layoutModes = null;
let overviewHud = null;
let rightSplit = null;
let threadMenu = null;
let cloudProvidersUi = null;
let appearancePrefs = null;

const chatBeside = createChatBeside({ inWorkspace: () => state.activeDoor === "workspace", moved: () => renderApprovalsChrome() });

let hinted = "";
/** Questions stand above the chat. Elsewhere one line says that somebody waits; closed, it comes again only for another question. */
function hintAtQuestions(pending) {
  const asks = state.activeDoor === "chat" || chatBeside.inSight() ? [] : pending.filter((a) => a.asks);
  const now = asks.map((a) => a.id).join(" ");
  if (now === hinted) return;
  hinted = now;
  if (!now) return void notices.drop("agent_asks");
  const more = asks.length > 1 ? ` ${asks.length - 1} more ${asks.length > 2 ? "questions wait" : "question waits"}.` : "";
  notices.add(`${asks[0].asks.title}.${more}`, "agent_asks", { button: "Show", run: async () => (state.activeDoor === "workspace" ? chatBeside.toggle(true) : switchDoor("chat")) });
}

function renderApprovalsChrome() {
  missionControlCtrl?.renderPending();
  const host = $("approval-chrome");
  if (!host) return;
  const pending = (state.studioState?.pendingApprovals || []).filter((a) => !a.cockpit && (!a.status || a.status === "pending"));
  hintAtQuestions(pending);
  const talk = $("chat-messages"), follow = talk && atEnd(talk), last = state.chatTurns.at(-1);
  if (questionsOpen() && last?.streaming) nowDoes(last, ""); // it does not think while it waits for the person
  if (follow) requestAnimationFrame(() => (talk.scrollTop = talk.scrollHeight)); // the question takes room from the talk
  renderApprovals(host, {
    pending,
    yes: state.studioState?.yesForRun || [],
    answer: async (a, { approved, forRun, keep }) => {
      try {
        const res = await api.resolveApproval({ approvalId: a.id || a.approval_id, callId: a.call_id || null, argsSha256: a.args_sha256 || null, approved, forRun, keep });
        if (!res || res.ok === false) throw new Error(res?.error || "Approval resolution rejected");
        showToast(!approved ? "Not allowed" : keep ? "Allowed from now on. You can change it on the older page, under External MCP Client Servers" : !forRun ? (a.reads ? "Allowed until this answer ends" : "Allowed once") : !a.asks ? "Commands of this run are allowed"
          : a.asks.all === "Yes for this session" ? "Allowed until this agent ends" : "Allowed for this run");
        await refreshLightState();
      } catch (err) {
        showToast(`That did not work: ${err.message}`, true);
        throw err;
      }
    },
    askAgain: (runId, reading) => api.askAgain(runId, reading).then(() => refreshLightState()),
  });
}

function renderChrome() {
  const caps = state.capabilities;
  const tierInfo = formatTierDisplay(caps);
  const activeBrain = state.topology?.brain?.active || {};
  const live = Boolean(activeBrain.status === "live" || caps?.deployment?.live);
  const modelId = activeBrain.model_known === false ? "No model yet" : activeBrain.model_id || caps?.deployment?.model_id || "KVDeck";
  const ctxStr = activeBrain.model_known === false ? "" : fmtCtx(activeBrain.context_window || caps?.limits?.context_tokens);
  const soulName =
    state.canonicalCore?.canonical_layers?.["01_soul"]?.name ||
    state.canonicalCore?.soul_id ||
    "Default";

  if ($("tier-label")) $("tier-label").textContent = tierInfo.short;
  if ($("tier-pill")) $("tier-pill").title = `${tierInfo.hint} Open the settings for the server and the model.`;
  if ($("model-sub")) $("model-sub").textContent = ctxStr ? `${modelId} · ${ctxStr}` : modelId;
  if ($("conn-dot")) $("conn-dot").className = `status-dot ${live ? "dot-live" : "dot-warn"}`;
  if ($("cursor-badge")) $("cursor-badge").textContent = `c${state.latestCursor}`;

  const note = state.studioState?.modelNote || "";
  if ($("model-note")) {
    $("model-note").textContent = note;
    $("model-note").classList.toggle("is-hidden", !note);
  }
  const cloud = chosenModel(state);
  const answers = modelLabel(state) || modelId;
  const shortModel = answers.length > 22 ? `${answers.slice(0, 20)}…` : answers;
  if ($("composer-model-label")) $("composer-model-label").textContent = shortModel;
  if ($("composer-policy-tag")) {
    $("composer-policy-tag").textContent = cloud ? "Cloud" : state.policyMode === "legacy" ? "without files" : "";
  }
  if ($("hero-subtitle")) {
    $("hero-subtitle").textContent = cloud ? [cloud.name, cloud.model].filter(Boolean).join(" · ") : `${modelId}${ctxStr ? ` · ${ctxStr}` : ""} · ${soulName}`;
  }
  agentsLine?.render();
  loadedLine?.render();
  firstPlace?.sync();
  const cloudNote = $("cloud-note");
  if (cloudNote) {
    const said = noteHtml(state);
    if (cloudNote.dataset.said !== said) cloudNote.innerHTML = cloudNote.dataset.said = said;
    cloudNote.classList.toggle("is-hidden", !said);
  }
  document.querySelectorAll(".chip-btn[data-policy]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.policy === state.policyMode);
  });
  const hlPolicy = $("btn-hairline-policy");
  if (hlPolicy) {
    hlPolicy.textContent = "Loaded files";
    hlPolicy.classList.toggle("is-active", state.policyMode === "kv_os");
  }
  const hlAgent = $("btn-hairline-coding-agent");
  if (hlAgent) {
    hlAgent.classList.toggle("is-active", Boolean(state.codingAgentMode));
    hlAgent.setAttribute("aria-pressed", String(Boolean(state.codingAgentMode)));
  }
  const hlTools = $("btn-hairline-tools");
  if (hlTools) {
    hlTools.classList.toggle("is-active", Boolean(state.enableToolsMode));
    hlTools.setAttribute("aria-pressed", String(Boolean(state.enableToolsMode)));
  }
  const ephBtn = $("btn-ephemeral-toggle");
  if (ephBtn) {
    ephBtn.classList.toggle("is-active", Boolean(state.ephemeralMode));
    ephBtn.setAttribute("aria-pressed", String(Boolean(state.ephemeralMode)));
    if ($("ephemeral-btn-label")) {
      $("ephemeral-btn-label").textContent = state.ephemeralMode ? "Incognito ON" : "Incognito";
    }
  }
}

function renderSidebarLists() {
  const soulsHost = $("sidebar-souls");
  const activeSoulId =
    state.canonicalCore?.soul_id ||
    state.canonicalCore?.canonical_layers?.["01_soul"]?.soul_id ||
    "";
  const presets = state.presets || [];

  if (soulsHost) {
    soulsHost.innerHTML = presets.length
      ? presets
          .map((p) => {
            const id = p.soul_id || p.id || String(p);
            const name = p.name || id;
            const active = id === activeSoulId ? " is-active" : "";
            return `<button type="button" class="rail-row${active}" data-swap-soul="${escapeHtml(id)}" title="Swap 01_soul to ${escapeHtml(name)}"><span class="rail-dot"></span><span class="rail-row-label">${escapeHtml(name)}</span></button>`;
          })
          .join("")
      : `<div class="muted-xs" style="padding:4px 10px;">No soul presets</div>`;
  }

  const sel = $("soul-select");
  if (sel) {
    sel.innerHTML = presets
      .map((p) => {
        const id = p.soul_id || p.id || String(p);
        const name = p.name || id;
        return `<option value="${escapeHtml(id)}"${id === activeSoulId ? " selected" : ""}>${escapeHtml(name)}</option>`;
      })
      .join("");
  }

  const quickSel = $("quick-mount-select");
  if (quickSel) {
    quickSel.innerHTML = workspaceFileOptionsHtml(state.files, state.filesStatus);
  }
}

function syncComposerButtons() {
  const hasText = String($("chat-input")?.value || "").trim().length > 0;
  $("btn-chat-send")?.classList.toggle("is-hidden", !hasText);
  stopper.show();
}

const answerBody = (t) => (t.content ? applyDisplayRenderFilters(t.content, state.displayFilters, answerHtml) : t.streaming ? "…" : "");

const questionsOpen = () => (state.studioState?.pendingApprovals || []).filter((a) => !a.cockpit && (!a.status || a.status === "pending")).length;

/** More words of the answer that is being written. */
const renderLiveAnswer = createLiveAnswer((turn) => {
  const host = $("chat-messages");
  const idx = state.chatTurns.indexOf(turn);
  if (idx < 0 || !host) return;
  const follow = atEnd(host); // who has scrolled up to read stays there
  if (!fillRow(host.children[idx], turn, answerBody, questionsOpen())) return renderChatMessages({ stay: !follow });
  if (follow) host.scrollTop = host.scrollHeight;
});

/** A line that comes at the top, or a row above the box, takes room from the talk. Whoever stands at its end stays there. */
function staysAtEnd(host) {
  let end = true;
  host.addEventListener("scroll", () => (end = atEnd(host)), { passive: true });
  new ResizeObserver(() => end && (host.scrollTop = host.scrollHeight)).observe(host);
}

/** `stay`: something changed within an answer, so the page does not jump to the end. */
function renderChatMessages({ stay = false } = {}) {
  const stage = $("chat-stage");
  const host = $("chat-messages");
  if (!stage || !host) return;
  const hasMsgs = state.chatTurns.length > 0;
  stage.classList.toggle("is-empty", !hasMsgs);
  stage.classList.toggle("has-messages", hasMsgs);
  if (!hasMsgs) {
    host.innerHTML = "";
    return;
  }
  const mixed = isMixed(state);
  const at = host.scrollTop;
  const readNow = new Set([...host.querySelectorAll(".msg-think[data-by-hand][open]")].map((d) => d.dataset.of)); // opened by the person
  host.innerHTML = state.chatTurns
    .map((t, idx) => {
      const actionBar = renderMessageActionBarHtml(t, idx);
      if (t.role === "user") {
        const bubble = t.voice ? renderVoiceBubbleHtml(t, idx) : `<div class="msg-user-bubble">${escapeHtml(t.content)}</div>`;
        return `<div class="msg-row is-user">${bubble}${actionBar}</div>`;
      }
      const thinkBlock = t.think
        ? `<details class="msg-think" data-of="${escapeHtml(t.id || "")}"${t.thinkByHand !== undefined || readNow.has(String(t.id)) ? " data-by-hand" : ""}${thinkOpen(t) || (t.thinkByHand === undefined && t.id && readNow.has(String(t.id))) ? " open" : ""}><summary>${escapeHtml(thinkTitle(t))}</summary><pre>${escapeHtml(t.think)}</pre></details>`
        : "";
      let metaLine = "";
      const repeatedText = t.receipt?.repeated || t.repeated;
      const repeatedLine = repeatedText ? `<div class="msg-meta-line">${escapeHtml(repeatedText)}</div>` : "";
      const circle = circleLine(t) ? `<div class="msg-meta-line">${escapeHtml(circleLine(t))}</div>` : "";
      const cardLine = t.cardFull ? `<div class="msg-meta-line">${escapeHtml(t.cardFull)}</div>` : "";
      if (t.receipt) {
        const r = t.receipt;
        const parts = [];
        if (r.cached_tokens !== null && r.cached_tokens !== undefined) parts.push(`${fmtNum(r.cached_tokens)} cached`);
        const elapsed = r.total_ms ?? (r.wall_s != null ? r.wall_s * 1000 : null);
        if (elapsed != null) parts.push(fmtMs(elapsed));
        if (r.context_mode) parts.push(r.context_mode);
        const effMax = r.config_receipt?.effective?.default_max_tokens ?? r.max_tokens;
        if (effMax) parts.push(`${fmtNum(effMax)} max`);
        metaLine = `<div class="msg-meta-line dev-only">${escapeHtml(parts.join(" · "))}</div>`;
      } else if (t.streaming) {
        metaLine = `<div class="msg-meta-line msg-wait" role="status">${escapeHtml(waitLine(t, Date.now(), questionsOpen()))}</div>`;
      }
      const noteOf = (turn) => [turn?.receipt?.second_reader?.note, turn?.receipt?.after_edit?.note].filter(Boolean).join(" ");
      const readAgain = noteOf(t) === noteOf(state.chatTurns.slice(0, idx).findLast((x) => x.role === "assistant")) ? "" : noteOf(t); // word for word once is enough
      const who = t.streaming ? "" : answeredLine(t, mixed);
      const whoLine = who ? `<div class="msg-meta-line msg-who">${escapeHtml(who)}</div>` : "";
      const trouble = t.trouble || (t.receipt?.stopped?.error ? troubleOf(t.receipt.stopped.error, { server: serverAddress(), loadable: loadable() }) : null);
      const stopped = trouble?.text || stoppedLine(t);
      const askAgain = stopped && !t.content && state.chatTurns[idx - 1]?.role === "user"
        ? `<button type="button" class="msg-act-btn" data-ask-again="edit" data-idx="${idx}">Edit question</button><button type="button" class="msg-act-btn" data-ask-again="send" data-idx="${idx}">Send again</button>`
        : "";
      const stoppedRow = stopped ? `<div class="msg-meta-line msg-stopped${trouble ? " is-trouble" : ""}"${trouble?.raw ? ` title="${escapeHtml(trouble.raw)}"` : ""}><span>${escapeHtml(stopped)}</span>${askAgain}</div>` : "";
      const sourceLine = readAgain ? `<div class="msg-meta-line">${escapeHtml(readAgain)}</div>` : "";
      const renderedBody = answerBody(t);
      return `
        <div class="msg-row is-assistant">
          <div class="msg-assistant-block">
            <div class="msg-assistant-mark" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 40 40" fill="none"><path d="M20 2C21.6 12.2 27.8 18.4 38 20C27.8 21.6 21.6 27.8 20 38C18.4 27.8 12.2 21.6 2 20C12.2 18.4 18.4 12.2 20 2Z" fill="var(--emerald-hi)"/></svg>
            </div>
            <div class="msg-assistant-content">
              ${thinkBlock}
              ${t.comparing && t.receipt?.second_look
                ? bothHtml(t.receipt.second_look, t.receipt.second_look.shown, `data-idx="${idx}"`)
                : `<div class="msg-body">${renderedBody}</div>`}
              ${stepsHtml(t, escapeHtml)}
              ${testedHtml(t)}
              ${t.looking ? `<div class="msg-meta-line" role="status">${escapeHtml(t.looking)}</div>` : versionsHtml(t, idx)}
              ${sourceLine}
              ${repeatedLine}${cardLine}${circle}${withoutHtml(t.receipt?.without, t.serverTurnId || t.id || idx)}${withoutHtml(changedByCommand(t.receipt, state.studioState?.activeBricks), t.serverTurnId || t.id || idx)}${stoppedRow}${whoLine}${metaLine}
              ${actionBar}
            </div>
          </div>
        </div>
      `;
    })
    .join("");
  host.scrollTop = stay ? at : host.scrollHeight;
  for (const box of host.querySelectorAll(".msg-row:last-child .msg-think[open] pre")) box.scrollTop = box.scrollHeight;
}

/** Below the steps of the coding agent: which tests ran, counted by KVDeck. */
function testedHtml(turn) {
  const said = turn.streaming ? "" : testedLine(turn.receipt);
  return said ? `<div class="msg-meta-line msg-tested">${escapeHtml(said)}</div>` : "";
}

/** The last question at the top of the view, with its answer below it. */
function landAtLast() {
  const host = $("chat-messages");
  const row = [...(host?.querySelectorAll(".msg-row.is-user") || [])].at(-1);
  if (row) host.scrollTop += row.getBoundingClientRect().top - host.getBoundingClientRect().top - 12;
}

/** An answer that is running without this page: another one has asked, or this one was loaded again. */
function joinAnswer(answer) {
  state.chatTurns = state.chatTurns.filter((t) => !t.cut);
  const assistantTurn = ensureTurnSwipes({ id: `a_${answer.id}`, role: "assistant", content: "", think: "", streaming: true, receipt: null });
  state.chatTurns.push({ id: `u_${answer.id}`, role: "user", content: answer.question }, assistantTurn);
  streamAssistantReply(answer.question, assistantTurn, { join: answer });
}

const voiceRecordings = createVoiceRecordings({
  connect: (handlers) => connectDirectAudioWs(handlers),
  render: () => renderChatMessages(),
  voiceSocket: () => state.audioWs,
});

function appendCompletedVoiceTurnToChat(msg) {
  const say = String(msg?.say || msg?.text || "").trim();
  if (!say) return;
  const turnKey = `${msg.session_id || "voice"}:${msg.turn_id ?? Date.now()}`;
  if (state.appendedVoiceTurnIds.has(turnKey)) return;
  state.appendedVoiceTurnIds.add(turnKey);
  const spoken = makeVoiceTurn(msg);
  state.chatTurns.push(spoken);
  state.chatTurns.push({
    role: "assistant",
    content: say,
    think: String(msg.think || ""),
    streaming: false,
    localOnly: true,
    receipt: { context_mode: "direct_audio", max_tokens: msg.max_tokens || DEFAULT_MAX_TOKENS },
  });
  renderChatMessages();
  voiceRecordings.follow(spoken);
}

async function handleSlashDispatch({ cmd, arg }) {
  try {
    if (cmd === "/mount") {
      if (!arg) return showToast("Usage: /mount <workspace/path>", true);
      await api.mountFile(arg, "T1");
      a11yCtrl?.playEarcon("mount_ok");
      showToast(`Loaded: ${arg}`);
      await refreshLightState();
    } else if (cmd === "/unmount") {
      if (!arg) return showToast("Usage: /unmount <file>", true);
      await api.evictBrick(arg);
      showToast(`Taken out: ${arg}. The file itself stays as it is.`);
      await refreshLightState();
    } else if (cmd === "/kql") {
      const res = await api.queryCatalog(arg || "SELECT path FROM files LIMIT 10");
      const rows = Array.isArray(res?.rows) ? res.rows.length : 0;
      showToast(`KQL returned ${rows} row(s)`);
      state.chatTurns.push({ role: "assistant", content: `KQL result (${rows} rows):\n${JSON.stringify(res?.rows || res, null, 2).slice(0, 1400)}`, think: "", streaming: false, localOnly: true });
      renderChatMessages();
    } else if (cmd === "/lens") {
      if (!arg) return showToast("Usage: /lens <lens_id>", true);
      const res = await api.activateLens(arg);
      if (!res || res.ok === false) throw new Error(res?.error || "Lens activation rejected");
      const out = res.neighbors_left_out || [];
      showToast(`Activated lens: ${res.active_lens || arg}` + (out.length ? `. Not loaded with it, no room in its budget: ${out.map((f) => f.title).join(", ")}` : ""));
      await refreshLightState();
    } else if (cmd === "/soul") {
      if (!arg) return showToast("Usage: /soul <preset_id>", true);
      await swapSoulByPreset(arg);
    } else if (cmd === "/retcon") {
      if (!arg) return showToast("Usage: /retcon <fact_key>", true);
      await api.editCoreLayer({ layer: "02_episodic", action: "tombstone_fact", data: { key: arg, reason: "slash_retcon" } });
      showToast(`Crossed out: ${arg}. It no longer counts.`);
      await refreshCoreAndEvents();
    } else if (cmd === "/compare") {
      switchDoor("compare");
    } else if (cmd === "/voice") {
      await enterVoiceMode();
    } else if (cmd === "/sleep") {
      const res = await api.runSleepConsolidate({});
      showToast(tidied(res));
      await refreshCoreAndEvents();
    } else if (cmd === "/guardrails") {
      switchDoor("guardrails");
    } else if (cmd === "/tutorials") {
      tutorialsCtrl?.start("t1_tetris_snake", { runMode: "watch" });
    } else if (cmd === "/chronicler") {
      await openWorkspace("chronicler");
    } else if (cmd === "/code") {
      await openWorkspace("code_ide");
    } else if (cmd === "/graph") {
      await openWorkspace("graph_explorer");
    } else if (cmd === "/3d") {
      await openWorkspace("spatial_lens");
    } else if (cmd === "/council") {
      showToast("Opening the blind comparison…");
      document.dispatchEvent(new CustomEvent("kvdeck:open_challenge", { detail: { mode: "council", prompt: arg } }));
    } else if (cmd === "/sigkv") {
      showToast(arg ? `Your hint goes along: ${arg}` : "Type a hint behind /sigkv while an answer is being written");
      document.dispatchEvent(new CustomEvent("kvdeck:sigkv_nudge", { detail: { text: arg } }));
    }
  } catch (err) {
    a11yCtrl?.playEarcon("error");
    showToast(`${cmd} failed: ${err.message}`, true);
  }
}

function toggleEphemeralMode() {
  state.ephemeralMode = !state.ephemeralMode;
  if (!state.ephemeralMode && state.privateDraft) {
    state.privateDraft = false;
    state.chatThreadId = undefined;
    if (reconcileHistory(state)) renderChatMessages();
  }
  renderChrome();
  const msg = state.ephemeralMode
    ? "Incognito is on. KVDeck keeps nothing of this chat, and an answer ends when you close the page."
    : "Incognito is off. The conversation is kept again.";
  a11yCtrl?.announceLive(msg);
  showToast(msg);
}

const whatGoesAlong = (policy) => (policy === "kv_os" ? "Your loaded files go along with a question." : "Only the conversation goes along. Loaded files stay out of it.");
const tidied = (res) => `The memory is tidied up. ${res.decayed_bricks ?? 0} notes count less now.`;

/** For this conversation, from the next question on. */
async function answerWith(choice) {
  try {
    if (state.privateDraft) state.draftAnswerWith = choice;
    else await requestJson("/api/studio/threads/answer_with", { method: "POST", body: { thread_id: state.studioState?.activeThreadId, choice } });
    $("backbone-popover")?.classList.add("is-hidden");
    await refreshLightState();
    renderChatMessages();
    if (agentWaits()) showToast(`Coding Agent ON${agentWaits()}`);
  } catch (err) {
    showToast(err.message, true);
  }
}

/** Why the coding agent does not take the next message although it is on. */
function agentWaits() {
  if (!state.codingAgentMode || !(choiceOf(state) || state.ephemeralMode)) return "";
  return state.ephemeralMode ? ". It does not work in an incognito chat" : `. It works with the local model only, so here ${modelLabel(state)} answers as before`;
}

/** `fresh`: a new request. The model is asked first where it belongs. `join`: nothing is asked, this running answer is read. */
async function streamAssistantReply(msg, assistantTurn, { fresh = false, join = null } = {}) {
  const allowNative = Boolean(state.capabilities?.features?.["kv.native_mount"]?.verified);
  const reqIncognito = Boolean(state.ephemeralMode);
  const streamThreadId = state.studioState?.activeThreadId || assistantTurn.threadId || null;
  const isMultiSwipe = Array.isArray(assistantTurn.swipes) && assistantTurn.swipes.length > 1;
  const choice = choiceOf(state);
  let agent = false;
  let answerId = "";
  state.chatStreaming = true;
  $("plus-popover")?.classList.add("is-hidden"); // the menu of the question that has gone
  $("btn-composer-plus")?.setAttribute("aria-expanded", "false");
  const run = stopper.begin();
  Object.assign(assistantTurn, { askedAt: join ? join.since * 1000 : Date.now(), heardAt: Date.now(), runs: false, doing: "", thinkMs: 0, thinkByHand: undefined, steps: [], afterStep: null, answerWith: "", trouble: null });
  renderChatMessages();
  const clock = setInterval(() => renderLiveAnswer(assistantTurn), 1000); // the time goes on, also when no word comes

  try {
    if (fresh) comeBack.asks(msg);
    if (fresh) await firstPlace.before(msg, run);
    if (stopper.ending()) throw new Error("Stopped");
    agent = join ? join.kind === "coding_agent" : state.codingAgentMode && !choice && !reqIncognito; // it works with the local model, and its answers are kept
    assistantTurn.answerWith = agent ? "The coding agent" : choice && (chosenModel(state).name || modelLabel(state));
    if (!choice && !agent) sigkvCtrl?.syncComposerStreamingMode(true); // only the local model can be steered while it thinks
    renderChatMessages();
    const ask = join ? (_what, handlers) => (handlers.onNamed(join.id), api.followAnswer(join.id, handlers, agent).then((there) => {
      if (!there) state.chatTurns = state.chatTurns.filter((t) => !t.id?.endsWith(`_${join.id}`)); // it has just ended, and stands in the conversation
    })) : (what, handlers) => api.streamChat(what, handlers);
    await ask(
      {
        message: msg,
        contextMode: reqIncognito ? "legacy" : state.policyMode,
        enableTools: Boolean(state.enableToolsMode),
        allowNativeBricks: allowNative,
        ephemeral: reqIncognito,
        incognito: reqIncognito,
        codingAgent: agent,
        answerWith: choice,
      },
      {
        signal: run.signal,
        onNamed(id) {
          answerId = id || "";
          run.named(id);
          comeBack.named(id, msg);
        },
        onHeard: (name) => heard(assistantTurn, name === "tool_call"),
        onEvent(evName, payload) {
          if (evName === "inline_commands") {
            const failed = (payload.actions || []).filter((a) => !a.ok);
            if (failed.length) showToast(failed.map((a) => `${a.cmd === "mount" ? "Could not load" : `/${a.cmd} failed:`} ${a.target}${a.error ? ` (${a.error})` : ""}`).join("; "), true);
          } else if (evName === "card_full" || evName === "files_found") {
            assistantTurn.cardFull = payload.text;
            renderChatMessages({ stay: !atEnd($("chat-messages")) });
          } else if (evName === "circle") {
            assistantTurn.circle = payload.text;
            heard(assistantTurn, "waits"); // until it asks the model again KVDeck itself waits
            renderChatMessages({ stay: !atEnd($("chat-messages")) });
          } else if (evName === "repeated") {
            assistantTurn.repeated = payload.text;
            renderChatMessages({ stay: !atEnd($("chat-messages")) });
          } else if (evName === "files") {
            agentFiles.wrote(payload.paths);
          } else if (evName === "step") {
            addStep(assistantTurn, payload.text);
            renderChatMessages({ stay: !atEnd($("chat-messages")) });
          } else if (evName === "think" && payload.delta) {
            addWords(assistantTurn, "think", payload.delta);
            nowDoes(assistantTurn, "think");
            renderLiveAnswer(assistantTurn);
          } else if (evName === "content" && payload.delta) {
            addWords(assistantTurn, "content", payload.delta);
            if (String(payload.delta).trim()) nowDoes(assistantTurn, "write");
            renderLiveAnswer(assistantTurn);
          } else if (evName === "done") {
            nowDoes(assistantTurn, "");
            assistantTurn.streaming = false;
            assistantTurn.receipt = payload?.turn?.receipt || payload?.receipt || null;
            const isEphemeralDone = Boolean(payload?.ephemeral ?? payload?.turn?.ephemeral ?? assistantTurn.receipt?.ephemeral);
            const isPersisted = payload?.persisted !== undefined ? Boolean(payload.persisted) : !isEphemeralDone;
            assistantTurn.ephemeral = isEphemeralDone;
            assistantTurn.persisted = isPersisted;
            if (reqIncognito && isPersisted) {
              showToast("Warning: server did not confirm non-persistent incognito retention for this turn", true);
            }
            if (isEphemeralDone || !isPersisted) {
              assistantTurn.localOnly = true;
              const aIdx = state.chatTurns.indexOf(assistantTurn);
              if (!isMultiSwipe && aIdx > 0 && state.chatTurns[aIdx - 1]?.role === "user") {
                state.chatTurns[aIdx - 1].localOnly = true;
              }
            } else {
              assistantTurn.localOnly = false;
            }
            const serverTurnId = isPersisted ? payload?.turn?.id || payload?.turn_id || null : null;
            const resolvedThreadId = payload?.turn?.thread_id || streamThreadId || null;
            if (serverTurnId) {
              assistantTurn.serverTurnId = String(serverTurnId);
              if (resolvedThreadId) assistantTurn.threadId = String(resolvedThreadId);
              if (payload?.turn?.turn_index !== undefined && payload?.turn?.turn_index !== null) {
                assistantTurn.turnIndex = Number(payload.turn.turn_index);
              }
              const aIdx = state.chatTurns.indexOf(assistantTurn);
              if (!isMultiSwipe && aIdx > 0 && state.chatTurns[aIdx - 1]?.role === "user" && !state.chatTurns[aIdx - 1].serverTurnId) {
                state.chatTurns[aIdx - 1].serverTurnId = String(serverTurnId);
                if (resolvedThreadId) state.chatTurns[aIdx - 1].threadId = String(resolvedThreadId);
                if (assistantTurn.turnIndex !== undefined) {
                  state.chatTurns[aIdx - 1].turnIndex = assistantTurn.turnIndex;
                }
              }
            }
            if ((agent || !assistantTurn.content) && payload?.turn?.content) {
              assistantTurn.content = String(payload.turn.content);
            }
            ensureTurnSwipes(assistantTurn);
            assistantTurn.swipes[assistantTurn.activeSwipe] = {
              content: assistantTurn.content,
              think: assistantTurn.think,
              receipt: assistantTurn.receipt,
              fieldLocks: { ...(assistantTurn.fieldLocks || {}) },
              serverTurnId: assistantTurn.serverTurnId ?? null,
              turnIndex: assistantTurn.turnIndex ?? null,
              threadId: assistantTurn.threadId ?? null,
              localOnly: Boolean(assistantTurn.localOnly),
            };
            if (!isEphemeralDone && isPersisted) {
              api
                .commitSnapshot({
                  message_id: assistantTurn.id,
                  swipe_index: assistantTurn.activeSwipe,
                  state: { content_len: assistantTurn.content.length },
                  field_locks: assistantTurn.fieldLocks || {},
                })
                .catch(() => {});
            }
            if (assistantTurn.receipt?.config_receipt) {
              state.effectiveConfig = assistantTurn.receipt.config_receipt;
              inspector?.renderEffectiveConfig();
            }
            renderChatMessages();
            comeBack.ended(Boolean(assistantTurn.content));
            if (assistantTurn.receipt?.stopped) {
              a11yCtrl?.announceLive(stoppedLine(assistantTurn));
              return;
            }
            a11yCtrl?.speakAssistantTurn(assistantTurn.content, { thinkTokens: assistantTurn.think.length });
            if (appearancePrefs?.getNotifyPrefs()?.completionSound) {
              a11yCtrl?.playEarcon("stream_done");
            }
          } else if (evName === "error") {
            assistantTurn.streaming = false;
            assistantTurn.trouble = troubleOf(payload.error, { server: serverAddress(), loadable: loadable() });
            renderChatMessages();
          }
        },
      },
    );
  } catch (err) {
    assistantTurn.streaming = false;
    const cut = Boolean(answerId) && !reqIncognito && !run.note() && !stopper.ending() && !err.status; // KVDeck keeps the question, and may still be answering
    assistantTurn.localOnly = !cut && (reqIncognito || !run.kept());
    if (cut) {
      comeBack.cut(answerId);
      for (const t of state.chatTurns.slice(Math.max(0, state.chatTurns.indexOf(assistantTurn) - 1))) t.cut = !t.serverTurnId;
    }
    if (run.note() || stopper.ending()) assistantTurn.receipt = { stopped: { note: run.note() } };
    else assistantTurn.trouble = troubleOf(err.message, { server: serverAddress(), loadable: loadable() });
    ensureTurnSwipes(assistantTurn);
    assistantTurn.swipes[assistantTurn.activeSwipe] = {
      ...(assistantTurn.swipes[assistantTurn.activeSwipe] || {}),
      content: assistantTurn.content,
      think: assistantTurn.think,
      receipt: assistantTurn.receipt,
      serverTurnId: null,
      turnIndex: null,
      localOnly: assistantTurn.localOnly,
    };
    const aIdx = state.chatTurns.indexOf(assistantTurn);
    if (assistantTurn.localOnly && !isMultiSwipe && aIdx > 0 && state.chatTurns[aIdx - 1]?.role === "user" && !state.chatTurns[aIdx - 1].serverTurnId) {
      state.chatTurns[aIdx - 1].localOnly = true;
    }
    if (!assistantTurn.trouble) showToast(run.note() || err.message, true);
  } finally {
    clearInterval(clock);
    nowDoes(assistantTurn, "");
    assistantTurn.streaming = false;
    state.chatStreaming = false;
    run.end();
    sigkvCtrl?.syncComposerStreamingMode(false);
    firstPlace.render();
    renderChatMessages();
    refreshLightState().catch(() => {});
  }
}

/** Another version of an answer is shown, and counts for the next question. */
function showVersion(turn, content, receipt) {
  ensureTurnSwipes(turn);
  Object.assign(turn, { content, receipt });
  Object.assign(turn.swipes[turn.activeSwipe], { content, receipt });
}

async function lookAtAnswerAgain(idx) {
  if (state.chatStreaming || state.changingThread) return showToast("Wait for the current answer to finish", true);
  const turn = state.chatTurns[idx];
  const choice = choiceOf(state);
  const who = choice ? chosenModel(state).name || modelLabel(state) : "The model";
  const question = state.chatTurns.slice(0, idx).reverse().find((t) => t.role === "user")?.content || "";
  const kept = turn.serverTurnId && !turn.localOnly;
  const progress = (text) => {
    turn.looking = text;
    renderChatMessages({ stay: true });
  };
  state.chatStreaming = true;
  const run = stopper.begin();
  progress(`${who} reads it again…`);
  try {
    const res = await lookAgain({
      thread_id: turn.threadId || state.studioState?.activeThreadId, context_mode: state.ephemeralMode ? "legacy" : state.policyMode, answer_with: choice,
      ...(kept ? { turn_id: turn.serverTurnId } : { task: question, draft: turn.content, behind: turn.receipt?.behind }),
    }, { who, progress, signal: run.signal, onNamed: run.named });
    if (res.look) showVersion(turn, res.look.texts[1], res.turn?.receipt || { ...turn.receipt, second_look: res.look });
    else showToast(res.error || (res.nothing ? `${who} found nothing to change.` : "Stopped. The answer is as it was."), Boolean(res.error));
  } catch (err) {
    showToast(run.note() || err.message, true);
  } finally {
    turn.looking = "";
    state.chatStreaming = false;
    run.end();
    renderChatMessages({ stay: true });
    refreshLightState().catch(() => {});
  }
}

/** `what`: "again", "both", or the number of a version. */
async function pickVersion(idx, what) {
  if (what === "again") return lookAtAnswerAgain(idx);
  const turn = state.chatTurns[idx];
  const look = turn?.receipt?.second_look;
  if (!look || state.chatStreaming) return;
  turn.comparing = what === "both" && !turn.comparing;
  const shown = Number(what);
  if (what !== "both" && shown !== look.shown) {
    try {
      const res = turn.localOnly ? null : await requestJson("/api/studio/chat/look_again/choose", {
        method: "POST", body: { thread_id: turn.threadId, turn_id: turn.serverTurnId, shown },
      });
      showVersion(turn, look.texts[shown], res?.turn?.receipt || { ...turn.receipt, second_look: { ...look, shown } });
    } catch (err) {
      showToast(err.message, true);
    }
  }
  renderChatMessages({ stay: true });
}

async function regenerateAssistantTurn(idx) {
  if (state.chatStreaming) return;
  const turn = state.chatTurns[idx];
  if (!turn || turn.role !== "assistant") return;
  const prevUser = state.chatTurns
    .slice(0, idx)
    .reverse()
    .find((t) => t.role === "user");
  const prompt = prevUser?.content || "Continue.";
  ensureTurnSwipes(turn);
  turn.swipes[turn.activeSwipe] = {
    content: turn.content,
    think: turn.think,
    receipt: turn.receipt,
    fieldLocks: { ...(turn.fieldLocks || {}) },
    serverTurnId: turn.serverTurnId ?? null,
    turnIndex: turn.turnIndex ?? null,
  };
  const nextSwipeIdx = turn.swipes.length;
  turn.swipes.push({
    content: "",
    think: "",
    receipt: null,
    fieldLocks: { ...(turn.fieldLocks || {}) },
    serverTurnId: null,
    turnIndex: null,
  });
  turn.activeSwipe = nextSwipeIdx;
  turn.content = "";
  turn.think = "";
  turn.receipt = null;
  turn.serverTurnId = null;
  turn.turnIndex = null;
  turn.streaming = true;
  await streamAssistantReply(prompt, turn);
}

/** The last request once more, in the place that the person has now chosen. */
async function askElsewhere() {
  if (state.chatStreaming) {
    stopper.stop();
    await stopper.ending();
  }
  const idx = state.chatTurns.findLastIndex((t) => t.role === "assistant");
  if (idx < 1) return;
  if (!state.chatTurns[idx - 1].localOnly) return regenerateAssistantTurn(idx);
  const input = $("chat-input");
  const draft = input.value;
  await askAgain(idx, false);
  $("chat-form").requestSubmit();
  input.value = draft;
  syncComposerButtons();
}

/** The question of an answer that was stopped before its first word: back into the box, or sent once more. */
async function askAgain(idx, send) {
  if (state.chatStreaming || state.changingThread) return;
  const question = state.chatTurns[idx - 1];
  const input = $("chat-input");
  if (question.localOnly) {
    state.chatTurns.splice(idx - 1, 2);
    input.value = question.content;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.focus();
    renderChatMessages();
  } else {
    await messageActions.handleAction("edit_rewind", idx - 1);
  }
  if (send && !state.chatTurns.includes(question)) $("chat-form").requestSubmit();
}

async function handleSendChat(evt) {
  evt.preventDefault();
  if (state.changingThread) return;
  const input = $("chat-input");
  // Without empty lines before and white space behind. The first line keeps its indentation: it may be code.
  const msg = String(input?.value || "").replace(/^(?:[^\S\n]*\n)+/, "").trimEnd();
  if (!msg) return;

  // Inline SIGKV mid-<think> steering while streaming without aborting!
  if (state.chatStreaming) {
    const ending = stopper.ending();
    if (ending) { // nobody is left to steer: it becomes the next question
      await ending;
      return handleSendChat(evt);
    }
    const looking = state.chatTurns.some((t) => t.looking);
    const writing = looking ? "The model" : state.chatTurns.find((t) => t.streaming)?.answerWith;
    if (writing) return showToast(`${writing} cannot be steered ${looking ? "while it looks at an answer" : "while it writes"}. Your text stays in the box; stop it or wait.`);
    if (input) {
      input.value = "";
      input.style.height = "auto";
    }
    syncComposerButtons();
    const res = await sigkvCtrl?.sendNudge(msg);
    if (!res?.ok && input) { // it has not arrived, so it goes back into the box
      input.value = [msg, input.value].filter(Boolean).join("\n");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }
    return;
  }

  const slashInv = parseSlashInvocation(msg);
  if (slashInv) {
    if (input) {
      input.value = "";
      input.style.height = "auto";
    }
    slashComposer?.hide();
    syncComposerButtons();
    await handleSlashDispatch(slashInv);
    return;
  }

  slashComposer?.hide();
  if (state.clearPromptOnSubmit) {
    input.value = "";
    input.style.height = "auto";
    syncComposerButtons();
  }

  state.chatTurns.push({ id: `u_${Date.now()}`, role: "user", content: msg });
  const assistantTurn = ensureTurnSwipes({
    id: `a_${Date.now()}`,
    role: "assistant",
    content: "",
    think: "",
    streaming: true,
    receipt: null,
  });
  state.chatTurns.push(assistantTurn);
  await streamAssistantReply(msg, assistantTurn, { fresh: true });
}

async function swapSoulByPreset(presetId) {
  if (!presetId) return;
  try {
    const res = await api.swapWorkspaceSoul({ soul_preset: presetId });
    showToast("From the next question on it works with you like that.");
    await refreshCoreAndEvents();
  } catch (err) {
    showToast(`Not changed: ${err.message}`, true);
  }
}

async function enterVoiceMode() {
  // Unlock playback AudioContext synchronously inside user click gesture BEFORE any await!
  voiceStage?.unlockSpeaker();
  await voiceStage?.startVoiceSession();
}

function setSidebarCollapsed(collapsed) {
  state.sidebarCollapsed = Boolean(collapsed);
  $("sidebar")?.classList.toggle("is-collapsed", state.sidebarCollapsed);
  $("btn-sidebar-expand")?.classList.toggle("is-hidden", !state.sidebarCollapsed);
}

/** Files need the width, so the bar at the left folds while they are open and comes back after them. A click of the person counts and is remembered. */
const BAR_AT_FILES = "kvdeck_v2_bar_at_files";
let foldedForFiles = false;
function makeRoomForFiles(open) {
  if (isPhone()) return;
  if (open && !foldedForFiles && !state.sidebarCollapsed && localStorage.getItem(BAR_AT_FILES) !== "open") {
    foldedForFiles = true;
    setSidebarCollapsed(true);
  } else if (!open && foldedForFiles) {
    foldedForFiles = false;
    setSidebarCollapsed(false);
  }
}
function barByHand(collapsed) {
  if (state.activeDoor === "workspace" && !isPhone()) {
    localStorage.setItem(BAR_AT_FILES, collapsed ? "folded" : "open");
    foldedForFiles = collapsed;
  }
  setSidebarCollapsed(collapsed);
}

function switchDoor(door) {
  if (door === "mission-control" && state.voiceModeActive) {
    missionControlCtrl?.focus("compact").catch(err=>showToast(err.message,true));
    return;
  }
  if (state.activeDoor === "mission-control" && door !== "mission-control") missionControlCtrl?.close();
  if (isPhone()) setSidebarCollapsed(true);
  if (door !== "desk") deskCtrl?.hide();
  if (door !== state.activeDoor) skinHost?.timeline.close();
  if (door !== "chat" && state.voiceModeActive) voiceStage?.exitVoiceMode();
  if (door !== "workspace" && skinHost?.getActiveWorkspaceId()) {
    skinHost.unmountWorkspace();
  }
  state.activeDoor = door;
  chatBeside.place();
  renderApprovalsChrome();
  $("plus-popover")?.classList.add("is-hidden");
  $("backbone-popover")?.classList.add("is-hidden");
  $("sidebar-more-flyout")?.classList.add("is-hidden");
  $("nav-more")?.setAttribute("aria-expanded", "false");
  document.querySelectorAll(".nav-item[data-door]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.door === door);
  });
  document.querySelectorAll(".door-view").forEach((view) => {
    view.classList.toggle("is-active", view.id === `door-${door}`);
  });
  const isCodeActive = door === "workspace" && skinHost?.getActiveWorkspaceId() === "code_ide";
  $("btn-mode-chat")?.classList.toggle("is-active", !isCodeActive);
  $("btn-mode-code")?.classList.toggle("is-active", isCodeActive);
  makeRoomForFiles(door === "workspace");
  if (door === "memory") memoryLab?.resumeViz();
  if (door === "chat") rightSplit?.resumeTimeline();
  if (door === "compare") {
    arenaCompare?.refreshElo();
    arenaCompare?.renderAll();
  } else if (door === "tools") {
    webmcp?.refreshPacksAndStatus();
  } else if (door === "guardrails") {
    guardrailsCtrl?.refresh();
  } else if (door === "mission-control") {
    missionControlCtrl?.refresh();
  } else if (door === "desk") {
    deskCtrl?.show();
  }
}

async function openWorkspace(workspaceId, opts = {}) {
  switchDoor("workspace");
  const res = await skinHost?.mountWorkspace(workspaceId, opts);
  const isCodeActive = workspaceId === "code_ide";
  $("btn-mode-chat")?.classList.toggle("is-active", !isCodeActive);
  $("btn-mode-code")?.classList.toggle("is-active", isCodeActive);
  return res;
}

/** The code view in front. If it is there already, it stays as it is. */
async function showCode() {
  if (state.activeDoor !== "workspace" || skinHost.getActiveWorkspaceId() !== "code_ide") await openWorkspace("code_ide");
}
/** Ctrl+`: from anywhere it opens; in the code view it closes too. */
async function showTerminal() {
  const there = state.activeDoor === "workspace" && skinHost.getActiveWorkspaceId() === "code_ide";
  await showCode();
  skinHost.codeView.terminal.toggle(there ? undefined : true);
}
async function openInEditor(path, place) {
  await showCode();
  skinHost.openFile(path, place);
}

function applyTopologyUpdate(topo, caps = null) {
  if (topo) {
    state.topology = topo;
    if (topo.voice_reasoning_effort) state.voiceReasoningEffort = topo.voice_reasoning_effort;
  }
  if (caps) state.capabilities = caps;
  renderChrome();
  voiceStage?.renderVoiceStage();
  renderBackboneMenu();
  arenaCompare?.renderAll();
}

const serverAddress = () => state.topology?.brain?.active?.backend_url || "";
/** The local models that KVDeck can load itself, by name. */
const loadable = () => (state.topology?.brain?.available_backbones || []).filter(canLoad).map((b) => String(b.model_id || b.name).split("/").pop());
const serverIsThere = () => Boolean(state.topology?.brain?.active?.status === "live" || state.capabilities?.deployment?.live);

function localModelLine() {
  const active = state.topology?.brain?.active;
  if (active && active.status !== "live") return `No model server answers at ${active.backend_url || "its address"}`;
  return active?.model_id || state.capabilities?.deployment?.model_id || "";
}

/** The menu shows at once what is kept, and again when the services and this computer have answered. */
function lookForModels() {
  addServer.told();
  cloudProvidersUi.askForModels().then(renderBackboneMenu);
  loadModel.look();
  whatRunsHere();
}

const whatRunsHere = () => api.probeBackends({ here: true }).then((res) => {
  state.probeMap = { ...state.probeMap, ...res.probes };
  applyTopologyUpdate(res.topology);
  settingsModal?.drawModels();
}).catch(() => {});

/** "Unload X and load Y?" */
const loadModel = createLoadModel({
  state,
  send: (body) => api.localModel(body),
  models: whatRunsHere,
  loaded: () => (choiceOf(state) ? answerWith("") : undefined), // the person has chosen a local model, so it answers here
  stop: () => api.swapBackbone({ waiting: "stop" }),
  render() {
    renderBackboneMenu();
    settingsModal?.drawModels();
    const line = $("load-line"), html = progressHtml(state);
    if (!line) return;
    if (line.dataset.said !== html) line.innerHTML = line.dataset.said = html;
    line.classList.toggle("is-hidden", !html);
  },
});

const addServer = createAddServer({ state, send: (body) => api.localModel(body), models: whatRunsHere, render: () => renderBackboneMenu() });

function renderBackboneMenu() {
  renderBackbonePopover($("backbone-popover"), state.topology, {
    policyMode: state.policyMode,
    cloudAnswers: Boolean(choiceOf(state)),
    whoHtml: whoSectionHtml(state, localModelLine()),
    onAnswerWith: answerWith,
    bindWho: (el) => bindWho(el, state, async (body) => {
      try {
        state.cloudProviders = await api.updateCloudProviders(body);
      } catch (err) {
        showToast(err.message, true);
      }
    }),
    onSelectPolicy(pol) {
      state.policyMode = pol;
      renderChrome();
      renderBackboneMenu();
      showToast(whatGoesAlong(pol));
    },
    onBackboneSelected(res) {
      applyTopologyUpdate(res.topology, res.capabilities);
      refreshLightState().catch(() => {});
    },
    onProbeUpdated(probes, topology) {
      state.probeMap = { ...state.probeMap, ...probes };
      state.topology = topology || state.topology;
      renderBackboneMenu();
    },
    onOpenSettings(tab) {
      settingsModal?.open(tab);
    },
    onLoad: (row) => loadModel.ask(row),
  });
}

async function changeThread(threadId = null, projectId = null) {
  if (state.chatStreaming || state.changingThread) {
    showToast("Wait for the current turn or thread change to finish", true);
    return;
  }
  if (state.voiceModeActive) voiceStage?.exitVoiceMode?.();
  if (!threadId && state.ephemeralMode) {
    // A new incognito conversation must not create a persistent thread.
    state.privateDraft = true;
    state.draftAnswerWith = "";
    state.chatTurns = [];
    switchDoor("chat");
    renderChatMessages();
    $("chat-input")?.focus();
    return;
  }
  state.changingThread = true;
  try {
    const res = threadId ? await api.selectThread(threadId) : await api.createThread(projectId);
    const target = threadId || res?.thread?.id;
    if (!target || res?.ok !== true) throw new Error("Thread change was not confirmed");
    if (state.privateDraft) {
      state.privateDraft = false;
      state.chatThreadId = undefined;
    }
    await refreshLightState();
    if (state.studioState?.activeThreadId !== target) throw new Error("Active thread changed. Check the selected chat.");
    switchDoor("chat");
    $("chat-input")?.focus();
    notices.drop("missing");
    if (res.missing?.length) notices.add(`Not found: ${res.missing.join(", ")}. Kept in this conversation.`, "missing");
  } catch (error) {
    showToast(error.message, true);
  } finally {
    state.changingThread = false;
  }
}

const notices = createNotices();
/** What the list "Kept by Undo" (`kept_by_undo.js`, the same for both pages) needs of this page. */
const keptWith = {
  call: (address, body) => requestJson(address, body ? { method: "PUT", body } : {}),
  fetchText: async (address) => {
    const resp = await authFetch(address);
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).error || `HTTP ${resp.status}`);
    return resp.arrayBuffer();
  },
  say: showToast,
  changed: () => refreshLightState().catch(() => {}),
};
/** Notices name files that are hidden, so they are taken out of the state before skins get it. */
function takeNotices(studioState) {
  const buttons = (studioState?.notice_buttons || []).map((b) => ({
    ...b,
    run: () => requestJson(b.call, { method: "PUT", body: b.body || {} }).then(() => refreshLightState(), (err) => {
      showToast(err.message, true);
      throw err;
    }),
    more: b.list ? () => import("/kept_by_undo.js").then((m) => m.openKept(keptWith)).catch((err) => showToast(err.message, true))
      : b.call?.includes("/agent/changes/undo") && (() => agentFiles.open()),
    close: b.close && (() => requestJson(b.close, { method: "PUT", body: b.body || {} }).catch((err) => showToast(err.message, true))),
  }));
  notices.setStanding(studioState?.notices, buttons);
  agentFiles?.setRuns(buttons.filter((b) => b.quiet && b.call?.includes("/agent/changes/")));
  if (studioState) delete studioState.notices;
  if (studioState) delete studioState.notice_buttons;
  showAwayFiles(studioState?.awayFiles, (file) => api.evictBrick(file).then(() => refreshLightState()).catch((err) => showToast(err.message, true)));
  if (studioState) delete studioState.awayFiles;
  showCutNotes(studioState?.cuts, (what, body) =>
    requestJson(`/api/studio/kv/cuts/${what}`, { method: "POST", body }).then(() => refreshLightState()).catch((err) => showToast(err.message, true)));
  if (studioState) delete studioState.cuts;
  return studioState;
}

const lookAfterNews = oneAtATime(() => refreshLightState());
let latestRead = 0, appliedRead = 0;
async function refreshLightState() {
  const request = ++latestRead;
  const [caps, st, eff, topo] = await Promise.all([
    api.getCapabilities(),
    api.getState(),
    api.getEffectiveConfig().catch(() => null),
    api.getPipelineTopology().catch(() => null),
  ]);
  if (request < appliedRead) return;
  appliedRead = request;
  state.capabilities = caps;
  state.studioState = takeNotices(st);
  const changed = reconcileHistory(state);
  if (changed) renderChatMessages();
  if (eff) state.effectiveConfig = eff;
  if (topo) {
    state.topology = topo;
    if (topo.voice_reasoning_effort) state.voiceReasoningEffort = topo.voice_reasoning_effort;
  }
  renderChrome();
  renderApprovalsChrome();
  renderSidebarLists();
  renderBackboneMenu();
  memoryLab?.renderSlotRibbon();
  inspector?.renderEffectiveConfig();
  inspector?.renderAudioDiagnostics();
  voiceStage?.renderVoiceStage();
  skinHost?.notifyState(state.studioState);
  layoutModes?.renderProjectRail();
  overviewHud?.refresh().catch(() => {});
  comeBack.look({ changed });
}

async function refreshCoreAndEvents() {
  const [core, replay] = await Promise.all([
    api.getCanonicalCoreLayers().catch(() => null),
    api.replayEvents({ afterCursor: 0, limit: 128 }).catch(() => null),
  ]);
  if (core) state.canonicalCore = core;
  if (replay && Array.isArray(replay.events)) {
    state.events = replay.events;
    state.latestCursor = Number(replay.latest_cursor || state.latestCursor);
  }
  renderChrome();
  renderApprovalsChrome();
  renderSidebarLists();
  memoryLab?.renderCoreInspector();
  arenaCompare?.renderAll();
  inspector?.renderEventsLog();
}

let lineWasCut = false;
function startSse() {
  if (state.sse) state.sse.close();
  state.sse = api.subscribeEvents({
    afterCursor: state.latestCursor,
    onStatus(st) {
      if (st === "open") {
        if (lineWasCut) refreshLightState().catch(() => {}); // KVDeck was away: what it has now may be something else
        lineWasCut = false;
        $("conn-dot").className = `status-dot ${state.capabilities?.deployment?.live ? "dot-live" : "dot-warn"}`;
      } else if (st === "error") {
        lineWasCut = true;
        $("conn-dot").className = "status-dot dot-err";
      }
    },
    onEvent(evName, payload) {
      if (evName === "desk_changed") deskCtrl?.refresh();
      if (evName === "pilots") {
        const { open, replayed, ...now } = payload; // all of it: also the rights that hold while nobody is here
        if (state.studioState) state.studioState.pilots = now;
        agentsLine?.render();
        if (open && !replayed) openWorkspace(open);
        return;
      }
      if (evName === "card_full") {
        notices.add(payload.text, "card_full", {
          button: "Undo",
          run: () => api.undoLast(payload.undo_event_id).then((res) => {
            notices.drop("card_full");
            if (!res?.ok) showToast(res?.error || "Nothing to undo", true);
            return refreshLightState();
          }),
        });
        return;
      }
      if (evName === "notice") {
        if (payload.quiet) showToast(payload.text);
        else notices.add(payload.text, payload.brick_id);
        refreshLightState().catch(() => {});
        return;
      }
      if (typeof payload.cursor === "number") {
        state.latestCursor = Math.max(state.latestCursor, payload.cursor);
        state.events.push({
          cursor: payload.cursor,
          kind: payload.kind || evName,
          legacy_type: evName,
          workspace_revision: payload.workspace_revision ?? state.studioState?.busRevision ?? 0,
          payload,
        });
        if (state.events.length > 200) state.events.shift();
        if ($("cursor-badge")) $("cursor-badge").textContent = `c${state.latestCursor}`;
        if (state.drawerOpen && state.drawerTab === "events") inspector?.renderEventsLog();
      } else if (evName === "connected" && typeof payload.latest_cursor === "number") {
        state.latestCursor = Math.max(state.latestCursor, payload.latest_cursor);
        if ($("cursor-badge")) $("cursor-badge").textContent = `c${state.latestCursor}`;
      }
      if (evName === "state_sync" || evName === "kv_mount" || evName === "kv_evict" || evName === "approval_required" || evName === "approval_resolved") {
        if (evName === "approval_required" && payload?.run_id) {
          state.activeAgentRun = { runId: payload.run_id, event: evName, status: "awaiting_approval" };
        } else if (evName === "approval_resolved" && state.activeAgentRun) {
          state.activeAgentRun = { ...state.activeAgentRun, event: evName, status: "resumed" };
        }
        lookAfterNews().catch(() => {});
        if (evName === "state_sync" && (!payload.reason || payload.reason === "loading")) loadModel.look(); // without a reason: the page has just come back
      }
      if (evName === "timeline_span_start" && payload?.span_id) {
        state.activeAgentRun = { runId: payload.span_id, event: evName, status: "running" };
      } else if (evName === "timeline_span_end" && state.activeAgentRun) {
        state.activeAgentRun = { ...state.activeAgentRun, event: evName, status: "idle" };
      }
      if (evName === "soul_swapped" || evName === "memory_diff") {
        refreshCoreAndEvents().catch(() => {});
      }
      if (evName === "webmcp_dispatch" && payload.name?.startsWith("cockpit.")) {
        webmcp?.dispatchCockpit(payload).catch(err=>showToast(err.message,true));
        return;
      }
      skinHost?.dispatchSseEvent(evName, payload);
      if (payload?.reason === "adapter_reconfigured") api.getPipelineTopology().then((topo) => applyTopologyUpdate(topo)).catch(() => {}); // a change that has waited
      if (payload?.reason === "guardrails_updated" && skinHost?.getActiveWorkspaceId() === "code_ide") skinHost.loadFiles(); // signs at hidden files
    },
  });
}

async function bootstrap(first = true) {
  const prefs = initThemeAndPrefs();
  state.theme = prefs.theme;
  state.devMode = prefs.devMode;
  state.neuralLinkXray = prefs.neuralLinkXray;
  state.clearPromptOnSubmit = prefs.clearPrompt;
  state.showVoiceTranscript = prefs.showVoiceTranscript;
  state.voiceGreetingMode = prefs.voiceGreetingMode;
  state.voiceGreetingText = prefs.voiceGreetingText;

  // Stage 1: Instant critical-path hydration (< 100 ms) — decoupled from file walks & overview
  try {
    const [caps, st, eff, core, presetsRes, replay, chimera, topo] = await Promise.all([
      api.getCapabilities(),
      api.getState(),
      api.getEffectiveConfig().catch(() => null),
      api.getCanonicalCoreLayers().catch(() => null),
      api.listCorePresets().catch(() => ({ presets: [] })),
      api.replayEvents({ afterCursor: 0, limit: 128 }).catch(() => ({ events: [], latest_cursor: 0 })),
      api.getChimeraStatus().catch(() => null),
      api.getPipelineTopology().catch(() => null),
    ]);
    state.capabilities = caps;
    state.studioState = takeNotices(st);
    reconcileHistory(state);
    state.effectiveConfig = eff;
    state.canonicalCore = core;
    state.presets = presetsRes?.presets || [];
    state.events = replay?.events || [];
    state.latestCursor = Number(replay?.latest_cursor || 0);
    state.chimeraStatus = chimera;
    state.topology = topo;
    if (topo?.voice_reasoning_effort) {
      state.voiceReasoningEffort = topo.voice_reasoning_effort;
    } else if (chimera?.voice_reasoning_effort) {
      state.voiceReasoningEffort = chimera.voice_reasoning_effort;
    }

    renderChrome();
    renderApprovalsChrome(); // a question may have waited before this page was opened, for example on the phone
    renderSidebarLists();
    layoutModes?.renderProjectRail();
    overviewHud?.renderPreComposerBar();
    renderBackboneMenu();
    loadModel.look(); // it may be at it since before this page was opened
    renderChatMessages();
    voiceStage?.renderVoiceStage();
    memoryLab?.renderSlotRibbon();
    memoryLab?.renderCoreInspector();
    arenaCompare?.renderAll();
    arenaCompare?.refreshElo();
    inspector?.renderEffectiveConfig();
    inspector?.renderEventsLog();
    inspector?.renderAudioDiagnostics();
    skinHost?.notifyState(state.studioState);
    webmcp?.mirrorToNativeWebMCP();
    webmcp?.loadCockpit().catch(() => {});
    webmcp?.loadActions().catch(() => {});
    startSse();
    comeBack.look({ changed: true });
  } catch (err) {
    startLater(err, () => bootstrap(false), { first, say: (text) => showToast(text, true) });
    return;
  }

  // Stage 2: Non-blocking background hydration for workspace files & overview snapshot
  changes.load();
  api.listFiles("", { includeHashes: false })
    .then((filesRes) => {
      state.files = filesRes?.files || [];
      state.filesStatus = "ready";
      if (state.files.length && state.compareSelectedFiles.size === 0) {
        const firstPath = typeof state.files[0] === "string" ? state.files[0] : state.files[0].path;
        if (firstPath) state.compareSelectedFiles.add(firstPath);
      }
      renderSidebarLists();
      memoryLab?.renderSlotRibbon();
      arenaCompare?.renderAll();
      if ($("chat-input")?.value?.includes("@")) {
        slashComposer?.handleInput();
      }
    })
    .catch(() => {
      state.filesStatus = "error";
      renderSidebarLists();
      memoryLab?.renderSlotRibbon();
      arenaCompare?.renderAll();
    });

  api.getOverview()
    .then((overviewSnap) => {
      if (!overviewSnap) return;
      state.overview = overviewSnap;
      layoutModes?.renderProjectRail();
      overviewHud?.renderPreComposerBar();
    })
    .catch(() => {});

  api.getMissionControlSnapshot()
    .then((mcSnap) => {
      if (!mcSnap) return;
      state.missionControl = mcSnap;
      missionControlCtrl?.updateSidebarBadge(mcSnap);
      placeTools(state.layoutMode);
    })
    .catch(() => {});
}

function wireEvents() {
  $("chat-messages")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-voice-examine]");
    const turn = btn && state.chatTurns[Number(btn.dataset.voiceExamine)];
    if (turn?.voice) voiceRecordings.open(turn);
  });
  voiceStage = createVoiceStageController({
    cockpitClient,
    onCockpitEvent: (event) => missionControlCtrl?.toolEvent(event),
    state,
    onAppendVoiceTurn: appendCompletedVoiceTurnToChat,
    onOpenPipelineSettings: () => settingsModal?.open("pipeline"),
    onDiagnosticsChanged: () => inspector?.renderAudioDiagnostics(),
    onMicMeterChanged: (norm, dbfs) => settingsModal?.updateMicMeter(norm, dbfs),
    onAecStatusChanged: (badge) => {
      settingsModal?.updateAecBadge(badge);
      inspector?.renderAudioDiagnostics();
    },
    onShowVoiceTranscriptChanged(enabled) {
      const cb = $("set-show-voice-transcript");
      if (cb) cb.checked = Boolean(enabled);
    },
  });
  inspector = createInspectorDrawerController({
    state,
    onTriggerBargeIn: (reason) => voiceStage?.triggerBargeIn(reason),
    onChromeUpdate: renderChrome,
    onRenderSigkv: () => sigkvCtrl?.refreshActive(),
    onRenderSensors: () => memoryLab?.renderSensorsAndOscilloscope(),
  });
  memoryLab = createMemoryLabController({
    timeline: () => skinHost?.timeline,
    state,
    onRefreshLight: refreshLightState,
    onRefreshCore: refreshCoreAndEvents,
  });
  arenaCompare = createArenaCompareController({
    state,
    onRefreshCore: refreshCoreAndEvents,
  });
  settingsModal = createSettingsModalController({
    state,
    onTopologyChanged: applyTopologyUpdate,
    onProbeUpdated(probes, topology) {
      state.probeMap = { ...state.probeMap, ...probes };
      state.topology = topology || state.topology;
      renderBackboneMenu();
    },
    onLoad: (row) => loadModel.ask(row),
    onOpenDoor: switchDoor,
    onRunTestMouth: () => voiceStage?.runTestMouthOutput().catch(() => {}),
    onEchoModeChanged(mode) {
      state.echoMode = mode || "full_duplex_aec";
      if ($("audio-echo-mode")) $("audio-echo-mode").value = state.echoMode;
      voiceStage?.renderVoiceStage();
    },
    onShowVoiceTranscriptChanged() {
      voiceStage?.renderVoiceStage();
    },
    onXrayPrefChanged(effectiveEnabled) {
      voiceStage?.syncXrayPreference(effectiveEnabled);
      inspector?.renderAudioDiagnostics();
    },
    onThemeChanged(themeId) {
      skinHost?.broadcastTheme(themeId);
    },
    onRefreshCore: refreshCoreAndEvents,
    getTutorialsHubHtml: () => tutorialsCtrl?.renderHubHtml() || "",
    getGuardrailsSummaryHtml: () => guardrailsCtrl?.renderSettingsSummaryHtml() || "",
    onStartTutorial: (id, opts) => tutorialsCtrl?.start(id, opts),
    onRecoverTutorials: async () => {
      await tutorialsCtrl?.stop({ restore: true });
      showToast("Workspace recovered from tutorial staging");
      await refreshLightState();
    },
    getA11yPrefs: () => a11yCtrl?.getPrefs() || { srPassthrough: false, earconsEnabled: true },
    onToggleSrPassthrough: (en) => a11yCtrl?.toggleSrPassthrough(en),
    onToggleEarcons: (en) => a11yCtrl?.setEarconsEnabled(en),
    onDescribeView: () => a11yCtrl?.describeCurrentView(),
    onDisplayFiltersChanged: () => renderChatMessages(),
    getGeneralAdditionsHtml: () => appearancePrefs?.renderGeneralAdditionsHtml() || "",
    onBindGeneralAdditions: (host) => {
      appearancePrefs?.bindGeneralAdditions(host);
      const row = host.querySelector("#set-kept-by-undo");
      if (row) import("/kept_by_undo.js").then((m) => m.mountKept(row, keptWith)).catch((err) => showToast(err.message, true));
    },
    getLayoutMode: () => state.layoutMode || "knowledge",
    onSelectLayoutMode: (mode) => layoutModes?.setLayoutMode(mode),
    onRenderAppearanceTab: (host) => appearancePrefs?.renderAppearanceTab(host),
    onRenderModelsCloudTab: (host) => {
      cloudProvidersUi?.renderInto(host);
      cloudProvidersUi?.refreshCloudState().then(() => cloudProvidersUi?.renderInto(host)).catch(() => {});
    },
    onRenderProjectsTab: (host) => appearancePrefs?.renderProjectsTab(host),
    onRenderShortcutsTab: (host) => appearancePrefs?.renderShortcutsTab(host),
    onRenderAgentsTab: (host) => agentsLine?.renderSettings(host),
    onRenderNotificationsTab: (host) => appearancePrefs?.renderNotificationsTab(host),
  });

  cloudProvidersUi = createCloudProvidersUiController({
    state,
    onCloudStateChanged: () => renderChrome(),
  });

  appearancePrefs = createAppearanceAndPrefsController({
    state,
    onThemeChanged: (t) => skinHost?.broadcastTheme(t),
    onLayoutPrefsChanged: ({ chatWidth, chatSteps }) => {
      if (chatWidth) layoutModes?.setChatWidth(chatWidth);
      if (chatSteps) layoutModes?.setChatSteps(chatSteps);
    },
    onPlayPreviewSound: () => a11yCtrl?.playEarcon("stream_done"),
    onShortcutAction: (act) => {
      if (act === "file_search" || act === "cmd_palette_alt") cmdPalette?.open(act === "file_search" ? "files" : "commands");
      else if (act === "terminal") showTerminal();
      else if (act === "prev_chat" || act === "next_chat") {
        const threads = state.studioState?.threads || [];
        if (threads.length < 2) return;
        const idx = threads.findIndex((t) => t.id === state.studioState?.activeThreadId);
        const nextIdx = act === "prev_chat" ? (idx - 1 + threads.length) % threads.length : (idx + 1) % threads.length;
        changeThread(threads[nextIdx].id);
      }
    },
  });

  challengeDrawer = createChallengeDrawerController({ state });
  sigkvCtrl = createSigkvController({ state });
  kvCoreWizard = createKvCoreWizardController({
    state,
    onRefreshCore: refreshCoreAndEvents,
    onRefreshLight: refreshLightState,
  });
  messageActions = createMessageActionsController({
    state,
    onRenderChat: renderChatMessages,
    onRegenerateTurn: regenerateAssistantTurn,
    onInspectTurn: (id) => rightSplit?.openTimeline(id),
    onOpenChallenge: (turn) => challengeDrawer?.openForTurn(turn, "crosscheck"),
    onSpeakTurn: (txt, opts) => a11yCtrl?.speakAssistantTurn(txt, opts),
    onRefreshLight: refreshLightState,
  });

  rightSplit = createRightSplitStageController({
    onReview: () => agentFiles.open(),
    onTerminal: () => showTerminal(),
    timeline: () => skinHost?.timeline,
    state,
  });

  overviewHud = createOverviewHudController({
    state,
    onOpenReview: () => rightSplit?.openReviewTab(),
    onOpenFiles: () => showCode(),
    onOpenTasks: () => rightSplit?.openTerminalTab(),
    onOpenPlugins: () => switchDoor("tools"),
    onOverviewUpdated: () => layoutModes?.renderProjectRail(),
  });

  layoutModes = createLayoutModesController({
    state,
    onLayoutChanged: () => overviewHud?.renderPreComposerBar(),
    onSelectThread: (id) => changeThread(id),
    onNewChatInProject: (name) => {
      const project = state.studioState?.threads?.find(t => (t.project || t.project_id || t.folder || t.lens_id) === name);
      changeThread(null, project?.project_id || project?.lens_id || null);
    },
    onOpenPlugins: () => switchDoor("tools"),
    onRunShySleep: async () => {
      try {
        const res = await api.runSleepConsolidate({});
        showToast(tidied(res));
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(`Not tidied up: ${err.message}`, true);
      }
    },
  });

  threadMenu = createThreadMenuController({
    state,
    isThreadPinned: (tid) => layoutModes?.isThreadPinned(tid) || false,
    onToggleLocalPin: (tid, val) => layoutModes?.toggleLocalPin(tid, val),
    onArchiveLocal: (tid, val) => {
      layoutModes?.toggleLocalArchive(tid, val);
      renderChrome();
      if (val && tid && tid === state.studioState?.activeThreadId) {
        const next = (state.studioState?.threads || []).find(
          (t) => t.id && t.id !== tid && !t.archived && !layoutModes?.isThreadArchived?.(t.id),
        );
        if (next) changeThread(next.id);
      }
    },
    onOpenSplit: () => rightSplit?.togglePane(true),
    onOpenOverview: () => overviewHud?.toggle(true),
    onRefreshLight: refreshLightState,
    onRefreshCore: refreshCoreAndEvents,
  });

  guardrailsCtrl = createGuardrailsController({
    state,
    getWebMCPTools: () => webmcp?.getAllToolDescriptors?.() || [],
  });

  missionControlCtrl = createMissionControlController({
    a11y: () => a11yCtrl,
    onOpen: (door) => {
      if (door==="code") return openWorkspace("code_ide");
      if (door==="canvas") return openWorkspace("spatial_lens");
      return switchDoor(({chat:"chat",arena:"compare",kb:"tools"})[door] || "mission-control");
    },
    state,
    onRefreshLight: refreshLightState,
  });

  deskCtrl = createDeskController({
    onOpen: () => switchDoor("desk"),
    onCount(n) {
      $("desk-badge").textContent = String(n);
      $("desk-badge").classList.toggle("is-hidden", n === 0);
      placeTools(state.layoutMode);
    },
  });

  tutorialsCtrl = createTutorialEngineController({
    onSwitchDoor: switchDoor,
    onOpenWorkspace: (wsId) => openWorkspace(wsId),
  });

  a11yCtrl = createA11yAndWatchdogController({
    describeCockpit: () => missionControlCtrl?.describe(),
    state,
    getActiveWorkspaceId: () => skinHost?.getActiveWorkspaceId() || null,
    onToggleEphemeral: toggleEphemeralMode,
    onLook: () => serverIsThere() || refreshLightState().catch(() => {}), // a model server that has come back does not tell KVDeck
  });

  slashComposer = createSlashComposerController({
    state,
    onDispatchSlash: handleSlashDispatch,
    onMountAtPath: async (path) => {
      try {
        await api.mountFile(path, "T1");
        a11yCtrl?.playEarcon("mount_ok");
        showToast(`Loaded: ${path}`);
        await refreshLightState();
      } catch (err) {
        showToast(`Not loaded: ${err.message}`, true);
      }
    },
    onSyncComposerButtons: syncComposerButtons,
  });

  cmdPalette = createCommandPaletteController({
    state,
    onSwitchDoor: switchDoor,
    onOpenWorkspace: (wsId) => openWorkspace(wsId),
    onSwapSoul: swapSoulByPreset,
    onApplyTheme: (tId) => {
      const chosen = applyTheme(tId);
      state.theme = chosen;
      skinHost?.broadcastTheme(chosen);
      showToast(`Theme → ${chosen}`);
    },
    onStartTutorial: (id, opts) => tutorialsCtrl?.start(id, opts),
    onToggleEphemeral: toggleEphemeralMode,
    onOpenSettings: (tab) => settingsModal?.open(tab),
    onToggleVoice: () => enterVoiceMode(),
    onToggleSrPassthrough: () => a11yCtrl?.toggleSrPassthrough(),
    onDescribeView: () => a11yCtrl?.describeCurrentView(),
    files: () => skinHost.codeView.files(),
    symbols: () => skinHost.codeView.symbols(),
    onOpenFile: openInEditor,
    onTerminal: () => showTerminal(),
    onSearchFiles: async (replace) => {
      await showCode();
      skinHost.codeView.startSearch("", replace);
    },
  });

  skinHost = createSkinHostController({
    state,
    onRefreshLight: refreshLightState,
    onCloseToChat: () => switchDoor("chat"),
    onReplay: (prompt) => {
      switchDoor("chat");
      rightSplit?.togglePane(false);
      $("chat-input").value = prompt;
      syncComposerButtons();
      $("chat-input").focus();
    },
    onWebMCPToolsChanged: (tools) => webmcp?.setSkinTools(tools),
    onToggleChatDrawer: () => chatBeside.toggle(),
  });

  skinHost.codeView.usePalette(cmdPalette);
  loadedLine = createLoadedLine({
    state, acts: skinHost.codeView.memoryActs, edit: openInEditor, stores: () => formatTierDisplay(state.capabilities).level > 0,
    opens() {
      for (const id of ["plus-popover", "backbone-popover"]) $(id)?.classList.add("is-hidden");
    },
  });
  loadedLine.wire();

  webmcp = createWebMCPController({
    cockpit: missionControlCtrl,
  });
  agentsLine = createAgentsLine({
    state, send: (body) => api.aboutAgent(body), say: showToast, onOpenThread: (id) => changeThread(id), onMore: () => settingsModal?.open("agents"),
  });

  agentFiles = createAgentFiles({
    pane: { show: rightSplit.openView, close: rightSplit.closeView, shown: (id) => rightSplit.getState().open && rightSplit.getState().activeId === id },
    changes, edit: openInEditor,
    onChange: () => firstPlace?.render(),
  });
  firstPlace = createFirstPlace({
    state, files: agentFiles, again: askElsewhere, isPhone,
    ask: (body) => requestJson("/api/studio/chat/place", { method: "POST", body }),
    cloud: () => choiceOf(state),
    setAgent: (on) => {
      if (state.codingAgentMode === on) return;
      state.codingAgentMode = on;
      renderChrome();
    },
    setLayout: (mode) => layoutModes.setLayoutMode(mode, { silent: true }),
  });

  staysAtEnd($("chat-messages"));
  voiceStage.wire();
  inspector.wire();
  memoryLab.wire();
  arenaCompare.wire();
  settingsModal.wire();
  skinHost.wire();
  webmcp.wire();
  guardrailsCtrl.wire();
  missionControlCtrl.wire();
  slashComposer.wire();
  tutorialsCtrl.wire();
  cmdPalette.wire();
  a11yCtrl.wire();
  challengeDrawer.wire();
  sigkvCtrl.wire();
  kvCoreWizard.wire();
  messageActions.wire();
  rightSplit.wire();
  overviewHud.wire();
  layoutModes.wire();
  threadMenu.wire();
  cloudProvidersUi.wire();
  cloudProvidersUi.refreshCloudState();
  loadModel.wire();
  addServer.wire();
  $("cloud-note")?.addEventListener("click", async (ev) => {
    if (ev.target.closest("[data-answer-with]")) await answerWith("");
    if (!ev.target.closest("[data-cloud-told]")) return;
    await requestJson("/api/studio/threads/answer_with", { method: "POST", body: { told: true } }).catch((err) => showToast(err.message, true));
    await refreshLightState();
  });
  appearancePrefs.wire();
  deskCtrl.wire();
  firstPlace.wire();

  let restoreSidebar = false;
  let wasMobileViewport = isPhone();
  if (wasMobileViewport) setSidebarCollapsed(true);
  if (typeof window !== "undefined") {
    window.addEventListener("resize", () => {
      const isMobile = isPhone();
      if (isMobile && !wasMobileViewport) {
        restoreSidebar = !state.sidebarCollapsed;
        setSidebarCollapsed(true);
        $("workspace-files-drawer")?.classList.add("is-hidden");
      }
      if (!isMobile && wasMobileViewport && restoreSidebar) setSidebarCollapsed(false);
      wasMobileViewport = isMobile;
    });
  }
  $("btn-sidebar-collapse")?.addEventListener("click", () => barByHand(true));
  $("btn-sidebar-expand")?.addEventListener("click", () => barByHand(false));

  $("nav-new-chat")?.addEventListener("click", () => changeThread());
  $("nav-memory")?.addEventListener("click", () => switchDoor("memory"));
  $("nav-compare")?.addEventListener("click", () => switchDoor("compare"));
  $("nav-mission-control")?.addEventListener("click", () => switchDoor("mission-control"));
  $("nav-desk")?.addEventListener("click", () => switchDoor("desk"));
  $("btn-mode-chat")?.addEventListener("click", () => switchDoor("chat"));
  $("btn-mode-code")?.addEventListener("click", () => openWorkspace("code_ide"));
  $("btn-memory-open-graph")?.addEventListener("click", () => openWorkspace("graph_explorer"));
  $("nav-more")?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const closed = $("sidebar-more-flyout")?.classList.toggle("is-hidden");
    $("nav-more")?.setAttribute("aria-expanded", String(!closed));
  });
  $("sidebar-more-flyout")?.addEventListener("click", (ev) => {
    const wsBtn = ev.target.closest("[data-open-workspace]");
    if (wsBtn) {
      openWorkspace(wsBtn.dataset.openWorkspace);
      return;
    }
    const doorBtn = ev.target.closest("[data-open-door]");
    if (doorBtn) {
      switchDoor(doorBtn.dataset.openDoor);
    }
  });
  $("btn-workspace-chat-close")?.addEventListener("click", () => chatBeside.toggle(false));
  chatBeside.wire();
  $("tier-pill")?.addEventListener("click", () => settingsModal.open("pipeline"));
  $("btn-sidebar-settings")?.addEventListener("click", () => settingsModal.open("general"));
  $("sidebar-souls")?.addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-swap-soul]");
    if (btn) swapSoulByPreset(btn.dataset.swapSoul);
  });

  $("chat-form")?.addEventListener("submit", handleSendChat);
  $("chat-messages")?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-ask-again]");
    if (b) askAgain(Number(b.dataset.idx), b.dataset.askAgain === "send");
    const box = e.target.closest("details > summary")?.parentElement;
    const turn = box && state.chatTurns[[...$("chat-messages").children].indexOf(box.closest(".msg-row"))];
    if (turn && box.matches(".msg-steps")) turn.stepsOpen = !box.open;
    if (turn && box.matches(".msg-think")) { // from now on it stays as the person has set it
      turn.thinkByHand = !box.open;
      box.dataset.byHand = "";
    }
    const version = e.target.closest("[data-look]");
    if (version) pickVersion(Number(version.dataset.idx), version.dataset.look);
  });
  if ($("chat-messages")) wireWithout($("chat-messages"), (files, fresh) => (fresh ? api.mountFiles(files).then((res) => (showToast(res.text, !res.ok), res)) : api.bringBack(files)).finally(() => refreshLightState().catch(() => {})));
  stopper.wire();
  $("chat-input")?.addEventListener("input", (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(160, e.target.scrollHeight)}px`;
    syncComposerButtons();
    slashComposer?.handleInput();
  });
  $("chat-input")?.addEventListener("keydown", (e) => {
    if (slashComposer?.handleKeyDown(e)) return;
    const sendKey = appearancePrefs?.getWorkflowPrefs()?.sendKey || "enter";
    if (sendKey === "ctrl_enter") {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        $("chat-form")?.requestSubmit();
      }
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form")?.requestSubmit();
    }
  });
  $("btn-ephemeral-toggle")?.addEventListener("click", () => toggleEphemeralMode());
  $("btn-hairline-policy")?.addEventListener("click", () => {
    state.policyMode = state.policyMode === "kv_os" ? "legacy" : "kv_os";
    renderChrome();
    renderBackboneMenu();
    showToast(whatGoesAlong(state.policyMode));
  });
  $("btn-hairline-coding-agent")?.addEventListener("click", () => {
    state.codingAgentMode = !state.codingAgentMode;
    renderChrome();
    showToast(`Coding Agent ${state.codingAgentMode ? "ON" : "OFF"}${agentWaits()}`);
  });
  $("btn-hairline-tools")?.addEventListener("click", () => {
    state.enableToolsMode = !state.enableToolsMode;
    renderChrome();
    showToast(`The model may ${state.enableToolsMode ? "use tools again" : "not use tools now"}.`);
  });
  $("btn-hairline-sync")?.addEventListener("click", async () => {
    try {
      await api.syncKv();
      a11yCtrl?.playEarcon("mount_ok");
      showToast(formatTierDisplay(state.capabilities).level > 0 ? "The model server has everything that is loaded." : "There is nothing to send now. This server gets the files as text with each question.");
      await refreshLightState();
    } catch (err) {
      showToast(`Not sent: ${err.message}`, true);
    }
  });
  $("btn-hairline-undo")?.addEventListener("click", async () => {
    try {
      const res = await api.undoLast();
      if (!res || res.ok === false) {
        showToast(res?.code === "CHANGED_SINCE" ? res.error : `Nothing taken back: ${res?.error || res?.reason || "there is no step to undo"}`, true);
        return;
      }
      showToast("The last step is taken back.");
      await refreshLightState();
    } catch (err) {
      showToast(`Undo failed: ${err.message}`, true);
    }
  });

  $("btn-composer-plus")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("backbone-popover")?.classList.add("is-hidden");
    const closed = $("plus-popover")?.classList.toggle("is-hidden");
    $("btn-composer-plus")?.setAttribute("aria-expanded", String(!closed));
  });
  $("btn-policy-chip")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("plus-popover")?.classList.add("is-hidden");
    const closed = $("backbone-popover")?.classList.toggle("is-hidden");
    if (!closed) lookForModels();
    renderBackboneMenu();
    $("btn-policy-chip")?.setAttribute("aria-expanded", String(!closed));
  });
  $("plus-popover")?.addEventListener("click", (e) => {
    const pol = e.target.closest("[data-policy]");
    if (pol) {
      state.policyMode = pol.dataset.policy;
      renderChrome();
      renderBackboneMenu();
    }
  });
  $("btn-quick-mount")?.addEventListener("click", async () => {
    const file = $("quick-mount-select")?.value;
    if (!file) return;
    try {
      await api.mountFile(file, "T1");
      $("plus-popover")?.classList.add("is-hidden");
      showToast(`Loaded: ${file}`);
      await refreshLightState();
    } catch (err) {
      showToast(err.message, true);
    }
  });
  $("btn-soul-swap")?.addEventListener("click", async () => {
    const preset = $("soul-select")?.value;
    if (!preset) return;
    $("plus-popover")?.classList.add("is-hidden");
    await swapSoulByPreset(preset);
  });

  $("btn-launch-voice")?.addEventListener("click", () => enterVoiceMode());
  $("mode-btn-voice")?.addEventListener("click", () => enterVoiceMode());
  $("mode-btn-chat")?.addEventListener("click", () => {
    if (state.voiceModeActive) voiceStage?.exitVoiceMode?.();
  });

  document.addEventListener("click", (evt) => {
    if (!evt.target.closest("#plus-popover") && !evt.target.closest("#btn-composer-plus")) {
      $("plus-popover")?.classList.add("is-hidden");
    }
    if (!evt.target.closest("#backbone-popover") && !evt.target.closest("#btn-policy-chip")) {
      $("backbone-popover")?.classList.add("is-hidden");
    }
    if (!evt.target.closest("#voice-settings-popover") && !evt.target.closest("#btn-voice-settings")) {
      $("voice-settings-popover")?.classList.add("is-hidden");
    }
    if (!evt.target.closest("#sidebar-more-flyout") && !evt.target.closest("#nav-more")) {
      $("sidebar-more-flyout")?.classList.add("is-hidden");
      $("nav-more")?.setAttribute("aria-expanded", "false");
    }
  });
}

if (typeof document !== "undefined") {
  startPhone();
  wireEvents();
  bootstrap();
}
