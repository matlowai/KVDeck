/**
 * KVLink Studio — Interactive Guided Tutorials & Post-Tutorial Recovery Hub (`tutorials.js`).
 *
 * UX & Accessibility Principles:
 *  - Pre-Tutorial Snapshot: Automatically saves the user's exact KV bus snapshot, active thread,
 *    skin, right-pane tab, left rail, context mode ([KV-OS | Legacy]), and Coding Agent toggle
 *    BEFORE any tutorial touches UI state. Chaining multiple tutorials preserves the original
 *    pre-tutorial restore point so "Return to Prior State" always lands back cleanly!
 *  - Zero Workspace Pollution: Tutorials NEVER write or mutate user repository files on disk.
 *  - Non-Blocking Guided Coach Dock: Highlights real controls (`data-target="..."`), detects
 *    hands-on user clicks automatically, and also provides "Do This Step" for keyboard/SR users.
 *  - Post-Tutorial Recovery Hub: On finish OR early exit, always offers:
 *      1. Return to Prior State (exact snapshot + thread + view restore)
 *      2. Try Another Tutorial (keeps original prior state banked!)
 *      3. Load a Project (Files explorer, Coding A/B 2-dir workspace config, or CLI relaunch)
 *      4. Start Fresh Session (clean empty thread + cleared non-T0 bus)
 *  - WCAG 2.2 AA+ Compliant: Modal focus trapping, Escape focus restoration, ARIA live regions,
 *    24x24+ hit targets, keyboard shortcuts (Alt+ArrowRight / Alt+ArrowLeft / Escape), zero
 *    color-only cues, and reduced-motion compliance.
 */

const COMPLETED_STORAGE_KEY = "kvlink-studio-tutorials-completed-v1";

function loadCompletedSet() {
  try {
    const raw = JSON.parse(localStorage.getItem(COMPLETED_STORAGE_KEY) || "[]");
    return new Set(Array.isArray(raw) ? raw.map(String) : []);
  } catch {
    return new Set();
  }
}

function saveCompletedSet(set) {
  try {
    localStorage.setItem(COMPLETED_STORAGE_KEY, JSON.stringify([...set]));
  } catch {}
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function activeRightTabId() {
  const activeTab = document.querySelector('#skin-tabbar [role="tab"][aria-selected="true"]');
  if (!activeTab) return "editor";
  return (
    activeTab.getAttribute("data-tab") ||
    activeTab.getAttribute("data-tab-id") ||
    activeTab.id.replace(/^skin-tab-/, "") ||
    "editor"
  );
}

function activeLeftRailId() {
  const activeRail = document.querySelector('.rail-tab.active[data-rail]');
  return activeRail?.getAttribute("data-rail") || "files";
}

function openLeftRail(railId) {
  const btn = document.querySelector(`.rail-tab[data-rail="${railId}"]`);
  if (btn) btn.click();
}

function createTutorialCatalog(deps) {
  const { sdk, ensureCodeIdeTab, openA11yDrawer, voiceWizardCtrl, announceLive } = deps;

  async function mountFirstWorkspaceFileSafe() {
    try {
      const st = sdk.getState() || {};
      const activeFiles = new Set((st.active_bricks || []).map((b) => b.file).filter(Boolean));
      const files = Array.isArray(st.files) ? st.files : [];
      const candidate =
        files.find((f) => {
          const p = typeof f === "string" ? f : f?.path;
          return p && !activeFiles.has(p) && /\.(md|py|js|ts|json|txt)$/i.test(p);
        }) || files[0];
      const rel = typeof candidate === "string" ? candidate : candidate?.path;
      if (rel) {
        await sdk.kv.mountFile(rel, "T1");
        await sdk.refreshState();
        return `Mounted ${rel} as a relocatable T1 KV brick (zero disk writes).`;
      }
      return "Workspace currently has no unmounted files — open Files rail to inspect mounted slots.";
    } catch (e) {
      return `Skipped mount (${e?.message || "read-only view"}).`;
    }
  }

  return [
    {
      id: "midbus_object_files",
      title: "1. Mid-Bus Swap, Eviction & Object-File Linking",
      duration: "~2 min",
      tagline: "Treat LLM KV cache like separately compiled object files + a linker instead of a fragile house of cards.",
      steps: [
        {
          title: "Inspect the Proportional Mid-Bus Slot Ribbon",
          target: '[data-target="studio.context_ribbon"]',
          body: "Standard prefix caching stacks your context like a house of cards: change file #4 in the middle and everything stacked after it collapses and re-prefills. KVLink compiles each file once behind an immutable T0 anchor so you can swap, evict, or reorder any middle slot.",
          why: "Notice the top slot ribbon shows exact proportional token widths (#1 T0 | #2..#k | Hot T2) and zero-recompute badges.",
          actionLabel: "Focus Slot Ribbon & KV Bus",
          perform: async () => {
            openLeftRail("lenses");
            return "Opened the KV Bus rail so you can watch active GPU slots and T4 Vault side by side.";
          },
        },
        {
          title: "Mount a Workspace File as a Relocatable Brick",
          target: '[data-target="studio.rail.files"]',
          body: "In the Files rail, every file can be mounted as an independent KV brick (or via @path/to/file in chat). Because each brick is compiled behind T0 rather than behind its neighbors, swapping or removing it leaves zero stale cross-attention ghosts in downstream files.",
          why: "Click 'Do This Step' to safely mount one read-only workspace file as a T1 brick without modifying any file on disk.",
          actionLabel: "Mount a Sample Brick",
          perform: async () => {
            openLeftRail("files");
            return await mountFirstWorkspaceFileSafe();
          },
        },
        {
          title: "Open KV Inspector & Live GPU Bus Controls",
          target: '[data-target="studio.sync_kv"]',
          body: "Click the Context Ribbon (or ⚡ Sync KV) to inspect page spans, RoPE/NoPE/RelPos relocation deltas, and RAM-Warm / NVMe Vault tiers. Evicting a brick moves it to T4 Vault (0 GPU attention tokens) and reloading it streams back as fast as your RAM/SSD can rip with 0 tokens re-prefilled.",
          why: "Client-side guardrails also protect unstripped [b0, f1] pairs with naive_last compose mode while multi-brick stripped reloads use decay_blend.",
          actionLabel: "Open KV Inspector Tab",
          perform: async () => {
            await ensureCodeIdeTab("kv_inspector");
            return "Opened KV Inspector — inspect mounted bricks, RAM Warm vault, and zero-recompute metrics.";
          },
        },
      ],
    },
    {
      id: "multi_agent_blast_radius",
      title: "2. Multi-Agent Shared Bricks & Blast Radius",
      duration: "~2 min",
      tagline: "See how 8 parallel agents share 1× VRAM bricks in arbitrary orders with 26× less recompute when 1 shared file changes.",
      steps: [
        {
          title: "Open the Swarm Gantt & Shared-VRAM View",
          target: '#skin-tabbar',
          body: "Classic engine shifting (like llama.cpp seq_rm/seq_add) only shifts spans inside ONE linear chat. Change file order or subsets across 8 parallel subagents ([A, C, F] vs [F, A, B]) and prefix-cache hit rate drops to 0%.",
          why: "KVLink compiles each shared file ONCE and lets all 8 agents link arbitrary subsets and orders from the same physical VRAM pages.",
          actionLabel: "Open Swarm Gantt Tab",
          perform: async () => {
            await ensureCodeIdeTab("swarm");
            return "Opened the Swarm tab to visualize multi-agent shared-VRAM timelines and blast radius.";
          },
        },
        {
          title: "Compare Blast Radius on a Single Shared File Edit",
          target: '[data-target="studio.perf_meter"]',
          body: "When Agent 1 edits shared file F_02 inside a 107k-token repo, Standard Prefix Caching wipes every agent behind F_02 (428k recomputed tokens). KVLink patches F_02 ONCE (16k tokens) and relinks all 8 tails in parallel — verified 8/8 PASS on both sides.",
          why: "Click the top Telemetry pill (⚡ · 💬) anytime to inspect live link latency vs full-prefill curves and historical receipts.",
          actionLabel: "Open Arena Replay Tab",
          perform: async () => {
            await ensureCodeIdeTab("arena");
            return "Opened Arena / Flight Recorder — replay multi-turn KV-OS vs append-only sprawl side by side.";
          },
        },
        {
          title: "Fork Shared-VRAM Threads with Zero Duplicate Prefill",
          target: '[data-target="studio.rail.threads"]',
          body: "Open the Threads rail and hit ⑂ Fork to branch a second agent off the exact same mounted KV bricks — ideal for running a zero-sunk-cost Amnesiac Twin code reviewer or parallel rule classifiers on shared VRAM.",
          why: "Every forked thread reuses the compiled file bricks at 1× VRAM cost instead of cloning the whole KV cache.",
          actionLabel: "Open Shared-VRAM Threads Rail",
          perform: async () => {
            openLeftRail("threads");
            return "Opened Shared-VRAM Threads rail — you can fork threads here without duplicating VRAM.";
          },
        },
      ],
    },
    {
      id: "live_hotswap_sigkv_3regime",
      title: "3. Live Mid-Decode Hot-Swap & 3-Regime Router (SIGKV)",
      duration: "~2 min",
      tagline: "Update code WHILE another agent is mid-<think> without breaking attention or leaking stale signatures.",
      steps: [
        {
          title: "Inspect the Live SIGKV Decoding Pill",
          target: '[data-target="studio.sigkv_pill"]',
          body: "When Agent B commits a v2 fix while Agent A is still generating <think>, the naive approach either waits or injects raw <kv_update> tags that trigger recurrent GDN ghosting. KV-OS v3 routes every live hot-swap through a locked 3-Regime Production Matrix.",
          why: "1) Unread / cosmetic -> SILENT_SWAP (0 inject tok) · 2) Read + shallow (<1500t, <64k) -> CANCEL_RESTART · 3) Read + deep -> declarative A3_new_notice_sig with exact AST signature · 4) Final answer open -> DEFER (Sterile Cockpit).",
          actionLabel: "Open KV Inspector (SIGKV Console)",
          perform: async () => {
            await ensureCodeIdeTab("kv_inspector");
            return "Opened KV Inspector where the Live Decoding Agents (SIGKV) console monitors active streams.";
          },
        },
        {
          title: "Check W0 Working Memory & Law #15 T0 Anchor Hygiene",
          target: '[data-target="studio.rail.lenses"]',
          body: "Never bake volatile v1 function signatures from mutable files into your immutable T0 anchor (Law #15). Pin verified facts cleanly in W0 Working Memory so hot-swapped v2 bricks never fight stale T0 text.",
          why: "Combined with Channel 2 flag_only=True (banning unverified draft shapes), Wave 1-A/B/D hit 100% strict accuracy and 0 chimeras across 114 live 64k runs.",
          actionLabel: "Show W0 Working Memory Card",
          perform: async () => {
            openLeftRail("lenses");
            const w0 = document.getElementById("w0-memory-rail-card");
            w0?.scrollIntoView({ behavior: "auto", block: "nearest" });
            return "Focused W0 Working Memory inside the KV Bus rail.";
          },
        },
      ],
    },
    {
      id: "coding_agent_ab_and_amend",
      title: "4. KV-OS Coding Agent vs Legacy A/B & Amend-in-Place",
      duration: "~3 min",
      tagline: "Dogfood Qwen4-35B with tools in [KV-OS] mode vs append-only [Legacy] or real pi --mode rpc side by side.",
      steps: [
        {
          title: "Flip Between [KV-OS] and [Legacy] Memory Modes",
          target: '[data-target="studio.context_mode"]',
          body: "Right in the composer bar, toggle between KV-OS (composable bricks, AST slicing >8k tok, Semantic Channel 3 superseding pytest outputs, RAM-warm paging) and Legacy (honest append-only linear history). Both enforce the hard 64k output floor.",
          why: "In KV-OS mode, a live Shadow Ledger continuously estimates what an identical append-only trajectory would have spent.",
          actionLabel: "Highlight [KV-OS | Legacy] Toggle",
          perform: async () => {
            const el = document.querySelector('[data-target="studio.context_mode"]');
            el?.scrollIntoView({ behavior: "auto", block: "nearest" });
            return "Focused the [KV-OS | Legacy] memory mode switch in the composer bar.";
          },
        },
        {
          title: "Enable the Coding Agent & Overthinking Controls",
          target: '[data-target="studio.loop_oscilloscope"]',
          body: "Check 'Coding Agent' to run multi-round read/grep/edit/run_command loops with Amend-in-Place mid-turn steering. Watch the Reasoning Oscilloscope (p_loop) and DPO query-adapter slider (0 brick invalidation) to curb overthinking loops without hurting accuracy.",
          why: "The 5.25 KiB per-language loop detector hot-swaps in <50 µs and enforces zero silent cutoffs at max_tokens >= 65,536.",
          actionLabel: "Focus Reasoning Oscilloscope",
          perform: async () => {
            const el = document.querySelector('[data-target="studio.loop_oscilloscope"]');
            el?.focus();
            return "Focused the Reasoning Oscilloscope (p_loop) and per-language loop detector profile.";
          },
        },
        {
          title: "Open the Side-by-Side ⚔ Coding A/B Workbench",
          target: '#skin-tabbar',
          body: "Open the ⚔ Coding A/B tab to point KV-OS (Left) and real pi --mode rpc or Legacy Linear (Right) at two separate project directories (or clone Dir A -> sandbox Dir B in 1 click!), watch both run the same prompt, log notes, and export a paired JSON receipt.",
          why: "This gives you an honest, apples-to-apples lab for tuning your own harnesses and inspecting exact trajectory diffs.",
          actionLabel: "Open ⚔ Coding A/B Tab",
          perform: async () => {
            await ensureCodeIdeTab("coding_ab");
            return "Opened the ⚔ Coding A/B workbench tab — point Left & Right at project directories to compare live!";
          },
        },
      ],
    },
    {
      id: "a11y_voice_and_kb",
      title: "5. Accessibility, Local Voice & Companion Knowledge Base",
      duration: "~2 min",
      tagline: "WCAG 2.2 AA/AAA themes (including Archmage Dark), Screen-Reader Pass-Through, Push-to-Talk, and 0-wear KB brick.",
      steps: [
        {
          title: "Explore the ♿ Accessibility & Theme Drawer",
          target: '[data-target="studio.a11y_drawer"]',
          body: "Click ♿ to customize 7 color themes (including Archmage Dark and AAA High Contrast Dark/Light), color-blind pattern overlays, OpenDyslexic / Atkinson font options, large hit targets, text scaling up to 150%, and reduced motion.",
          why: "Every setting persists in localStorage and passes strict zero-violation WCAG 2.2 AA automated & keyboard-only audits.",
          actionLabel: "Open Accessibility Drawer",
          perform: async () => {
            openA11yDrawer();
            return "Opened Accessibility Settings — press Escape anytime to close and return focus.";
          },
        },
        {
          title: "Try Screen-Reader Pass-Through & Push-to-Talk",
          target: '[data-target="studio.voice.sr_passthrough"]',
          body: "SR Pass (Alt+Shift+S) is ON by default so screen readers (Orca, NVDA, JAWS, VoiceOver) never collide with browser speech synthesis. Push-to-Talk (Alt+V) drafts locally with the microphone OFF by default and always lets you review before sending.",
          why: "Press Alt+D anytime to hear or announce a plain-language summary of the active KV bus and workbench view.",
          actionLabel: "Focus Voice & SR Pass Controls",
          perform: async () => {
            const btn = document.getElementById("btn-voice-sr-mode");
            btn?.focus();
            announceLive("Screen-Reader Pass-Through and Push-to-Talk controls focused.", "polite");
            return "Focused the SR Pass (Alt+Shift+S) and Push-to-Talk (Alt+V) buttons.";
          },
        },
        {
          title: "Search or Pin the Companion Knowledge Base Brick",
          target: '[data-target="studio.rail.tools"]',
          body: "Open the MCP rail to search KVLink's local SQLite FTS5 Companion Knowledge Base (zero VRAM, zero SSD wear) or pin canon:docs_md:v1 straight onto your GPU bus so your coding agent knows every KVLink law and CLI flag natively.",
          why: "You can also open Hardware Quick-Setup anytime from the backend pill or Command Palette (Ctrl+K).",
          actionLabel: "Open MCP & Companion KB Rail",
          perform: async () => {
            openLeftRail("tools");
            const inp = document.getElementById("kb-search-input");
            inp?.focus();
            return "Opened the MCP & Companion KB rail — try searching '64k', 'Alt+D', or 'webmcp'.";
          },
        },
      ],
    },
  ];
}

export function initTutorials(deps) {
  const {
    sdk,
    announceLive,
    showBreadcrumb,
    syncOverlayInert,
    trapFocusInModal,
    ensureCodeIdeTab,
    openA11yDrawer,
    voiceWizardCtrl,
  } = deps;

  const catalog = createTutorialCatalog(deps);
  let completed = loadCompletedSet();
  let priorSession = null; // Preserved across chained tutorials until restored or cleared!
  let activeTutorial = null;
  let activeStepIdx = 0;
  let highlightedEl = null;
  let targetClickListener = null;
  let lastTriggerEl = null;

  const hubOverlay = document.getElementById("tutorial-hub-overlay");
  const hubBody = document.getElementById("tutorial-hub-body");
  const hubSubtitle = document.getElementById("tutorial-hub-subtitle");
  const hubCloseBtn = document.getElementById("btn-close-tutorial-hub");

  const completeOverlay = document.getElementById("tutorial-complete-overlay");
  const completeTitle = document.getElementById("tutorial-complete-title");
  const completeSub = document.getElementById("tutorial-complete-sub");
  const completeGrid = document.getElementById("tutorial-complete-grid");
  const completeProjectPanel = document.getElementById("tutorial-project-panel");
  const completeCloseBtn = document.getElementById("btn-close-tutorial-complete");

  const coachDock = document.getElementById("tutorial-coach-dock");
  const coachKicker = document.getElementById("tut-coach-kicker");
  const coachProgressFill = document.getElementById("tut-coach-progress-fill");
  const coachStepTitle = document.getElementById("tut-coach-step-title");
  const coachStepText = document.getElementById("tut-coach-step-text");
  const coachWhy = document.getElementById("tut-coach-why");
  const coachStatus = document.getElementById("tut-coach-status");
  const btnCoachAction = document.getElementById("btn-tut-do-step");
  const btnCoachBack = document.getElementById("btn-tut-back");
  const btnCoachNext = document.getElementById("btn-tut-next");
  const btnCoachExit = document.getElementById("btn-tut-exit");

  function clearSpotlight() {
    if (highlightedEl) {
      highlightedEl.classList.remove("tut-spotlight-ring");
      if (targetClickListener) {
        highlightedEl.removeEventListener("click", targetClickListener);
        targetClickListener = null;
      }
      highlightedEl = null;
    }
  }

  async function capturePriorSessionIfNeeded() {
    if (priorSession !== null) return priorSession;
    const st = sdk.getState() || {};
    const codingChk = document.getElementById("chk-coding-agent");
    let snapshotId = null;
    try {
      const saved = await sdk.snapshots.save(
        "__tutorial_prior_state__",
        "Auto-captured before Interactive Studio Tutorial"
      );
      snapshotId = saved?.snapshot?.id || saved?.id || null;
    } catch {
      snapshotId = null;
    }
    priorSession = {
      snapshotId,
      threadId: st.active_thread_id || null,
      skinId: st.skinId || st.skin_id || "code_ide",
      tabId: activeRightTabId(),
      leftRail: activeLeftRailId(),
      contextMode: st.context_mode || "kv_os",
      codingAgentChecked: Boolean(codingChk?.checked),
      brickCount: Array.isArray(st.active_bricks) ? st.active_bricks.length : 0,
      workspaceName: st.workspace_name || "current workspace",
      capturedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };
    return priorSession;
  }

  async function cleanupPriorSnapshotOnly() {
    const snapId = priorSession?.snapshotId;
    priorSession = null;
    if (snapId) {
      try {
        await sdk.snapshots.remove(snapId);
      } catch {}
    }
  }

  async function restorePriorSession() {
    const snap = priorSession;
    priorSession = null;
    if (!snap) {
      showBreadcrumb("Returned to workspace.");
      return;
    }
    try {
      if (snap.snapshotId) {
        await sdk.snapshots.restore(snap.snapshotId);
        try {
          await sdk.snapshots.remove(snap.snapshotId);
        } catch {}
      }
      if (snap.threadId && sdk.chat?.selectThread) {
        try {
          await sdk.chat.selectThread(snap.threadId);
        } catch {}
      }
      if (snap.contextMode && sdk.agent?.setContextMode) {
        try {
          await sdk.agent.setContextMode(snap.contextMode, { threadId: snap.threadId });
        } catch {}
      }
      const codingChk = document.getElementById("chk-coding-agent");
      if (codingChk) {
        codingChk.checked = Boolean(snap.codingAgentChecked);
        codingChk.dispatchEvent(new Event("change", { bubbles: true }));
      }
      if (snap.leftRail) openLeftRail(snap.leftRail);
      if (snap.skinId && snap.skinId === "code_ide") {
        await ensureCodeIdeTab(snap.tabId || "editor");
      } else if (snap.skinId && sdk.skins?.switchTo) {
        try {
          await sdk.skins.switchTo(snap.skinId);
        } catch {}
      }
      await sdk.refreshState();
      showBreadcrumb(`Restored your prior session (${snap.brickCount} brick(s), ${snap.tabId} tab).`);
      announceLive("Returned to your prior Studio session cleanly.", "polite");
    } catch (e) {
      showBreadcrumb(`Partially restored prior session: ${e?.message || e}`);
    }
  }

  async function startFreshSession() {
    await cleanupPriorSnapshotOnly();
    try {
      const st = sdk.getState() || {};
      const nonT0Ids = (st.active_bricks || [])
        .filter((b) => b && b.tier !== "T0" && b.id && b.id !== "t0_repo_anchor")
        .map((b) => b.id);
      if (nonT0Ids.length) {
        await sdk.kv.applyIds({ action: "evict", ids: nonT0Ids });
      }
      if (sdk.chat?.createThread) {
        await sdk.chat.createThread({ title: "Fresh Session", select: true });
      }
      const codingChk = document.getElementById("chk-coding-agent");
      if (codingChk && codingChk.checked) {
        codingChk.checked = false;
        codingChk.dispatchEvent(new Event("change", { bubbles: true }));
      }
      openLeftRail("files");
      await ensureCodeIdeTab("editor");
      await sdk.refreshState();
      showBreadcrumb("Started a fresh Studio session (clean thread & cleared active bus).");
      announceLive("Started a fresh Studio session.", "polite");
      document.getElementById("chat-input")?.focus();
    } catch (e) {
      showBreadcrumb(`Fresh session setup note: ${e?.message || e}`);
    }
  }

  function closeHubModal(restoreFocus = true) {
    if (!hubOverlay) return;
    hubOverlay.classList.add("hidden");
    syncOverlayInert();
    if (restoreFocus && lastTriggerEl && document.contains(lastTriggerEl)) {
      lastTriggerEl.focus();
    }
  }

  function closeCompleteModal(restoreFocus = true) {
    if (!completeOverlay) return;
    completeOverlay.classList.add("hidden");
    completeProjectPanel?.classList.add("hidden");
    syncOverlayInert();
    if (restoreFocus && lastTriggerEl && document.contains(lastTriggerEl)) {
      lastTriggerEl.focus();
    }
  }

  function renderHubModal() {
    if (!hubBody) return;
    const doneCount = catalog.filter((t) => completed.has(t.id)).length;
    if (hubSubtitle) {
      hubSubtitle.textContent =
        `${doneCount} of ${catalog.length} completed · Interactive hands-on guides inside live Studio. Your current session is auto-saved before starting.`;
    }
    const priorNote = priorSession
      ? `<div class="tut-safety-banner"><strong>Prior Session Banked (${escHtml(priorSession.capturedAt)}):</strong> ${priorSession.brickCount} mounted brick(s) &amp; <code>${escHtml(priorSession.tabId)}</code> tab saved. You can chain tutorials and return anytime!</div>`
      : `<div class="tut-safety-banner"><strong>Safe Sandbox Promise:</strong> Starting any tutorial auto-snapshots your current mounted bricks, thread, and active tab — and NEVER writes or modifies files in your workspace.</div>`;

    const cards = catalog
      .map((t) => {
        const isDone = completed.has(t.id);
        return `
          <article class="tut-track-card">
            <div class="tut-track-main">
              <div class="tut-track-hdr">
                <span class="tut-track-title">${escHtml(t.title)}</span>
                <span class="tut-track-meta">${escHtml(t.duration)} · ${t.steps.length} steps</span>
                ${isDone ? '<span class="tut-track-done">✓ Completed</span>' : ""}
              </div>
              <p class="tut-track-desc">${escHtml(t.tagline)}</p>
            </div>
            <div class="tut-track-actions">
              <button type="button" class="btn btn-sm ${isDone ? "" : "btn-accent"}" data-start-tutorial="${escHtml(t.id)}">
                ${isDone ? "Replay" : "Start"}
              </button>
            </div>
          </article>
        `;
      })
      .join("");

    hubBody.innerHTML = `${priorNote}<div class="tut-track-grid">${cards}</div>`;
    hubBody.querySelectorAll("[data-start-tutorial]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-start-tutorial");
        if (id) startTutorial(id);
      });
    });
  }

  function openTutorialHub(triggerEl = null) {
    lastTriggerEl = triggerEl || document.activeElement;
    closeCompleteModal(false);
    renderHubModal();
    if (!hubOverlay) return;
    hubOverlay.classList.remove("hidden");
    syncOverlayInert();
    const firstBtn = hubOverlay.querySelector("[data-start-tutorial]") || hubCloseBtn;
    firstBtn?.focus();
    announceLive("Opened Interactive Tutorials picker.", "polite");
  }

  function renderCoachStep() {
    if (!activeTutorial || !coachDock) return;
    clearSpotlight();
    const step = activeTutorial.steps[activeStepIdx];
    const total = activeTutorial.steps.length;
    const pct = Math.round(((activeStepIdx + 1) / total) * 100);

    if (coachKicker) {
      coachKicker.textContent = `${activeTutorial.title} · Step ${activeStepIdx + 1} of ${total}`;
    }
    if (coachProgressFill) {
      coachProgressFill.style.width = `${pct}%`;
    }
    if (coachStepTitle) coachStepTitle.textContent = step.title;
    if (coachStepText) coachStepText.textContent = step.body;
    if (coachWhy) coachWhy.textContent = step.why;
    if (coachStatus) coachStatus.textContent = "";
    if (btnCoachAction) {
      btnCoachAction.textContent = step.actionLabel || "Do This Step";
      btnCoachAction.disabled = false;
    }
    if (btnCoachBack) btnCoachBack.disabled = activeStepIdx === 0;
    if (btnCoachNext) {
      btnCoachNext.textContent = activeStepIdx === total - 1 ? "Finish ✓" : "Next →";
    }

    if (step.target) {
      const targetEl = document.querySelector(step.target);
      if (targetEl) {
        highlightedEl = targetEl;
        targetEl.classList.add("tut-spotlight-ring");
        targetEl.scrollIntoView({ behavior: "auto", block: "nearest", inline: "nearest" });
        targetClickListener = () => {
          if (coachStatus) {
            coachStatus.textContent = "✓ Nice! You interacted with this control — click Next when ready.";
          }
          announceLive("Step action detected. Click Next to continue.", "polite");
        };
        targetEl.addEventListener("click", targetClickListener, { once: true });
      }
    }

    coachDock.classList.remove("hidden");
    announceLive(
      `Tutorial step ${activeStepIdx + 1} of ${total}: ${step.title}.`,
      "polite"
    );
  }

  async function startTutorial(tutorialId) {
    const tut = catalog.find((t) => t.id === tutorialId) || catalog[0];
    if (!tut) return;
    closeHubModal(false);
    closeCompleteModal(false);
    await capturePriorSessionIfNeeded();
    activeTutorial = tut;
    activeStepIdx = 0;
    renderCoachStep();
    btnCoachAction?.focus();
  }

  function openCompletionHub({ finished = true } = {}) {
    clearSpotlight();
    coachDock?.classList.add("hidden");
    const tut = activeTutorial;
    activeTutorial = null;
    if (finished && tut) {
      completed.add(tut.id);
      saveCompletedSet(completed);
    }

    const doneCount = catalog.filter((t) => completed.has(t.id)).length;
    const nextSuggested = catalog.find((t) => !completed.has(t.id)) || catalog[0];
    const st = sdk.getState() || {};
    const wsName = st.workspace_name || "workspace";

    if (completeTitle) {
      completeTitle.textContent = finished
        ? `🎉 Tutorial Complete: ${tut?.title || "KVLink Studio"}`
        : `Tutorial Paused: ${tut?.title || "KVLink Studio"}`;
    }
    if (completeSub) {
      completeSub.textContent =
        `${doneCount} of ${catalog.length} interactive tutorials completed. Choose where you'd like to jump next:`;
    }

    const hasPrior = priorSession !== null;
    const priorDesc = hasPrior
      ? `Restore your exact pre-tutorial session (${priorSession.brickCount} mounted brick(s), ${priorSession.tabId} tab, saved at ${priorSession.capturedAt}).`
      : "Return directly to your current active Studio workspace.";

    if (completeGrid) {
      completeGrid.innerHTML = `
        <button type="button" class="tut-hub-choice tut-hub-primary" data-hub-action="restore_prior">
          <span class="tut-hub-choice-title">↩ Return to Prior State</span>
          <span class="tut-hub-choice-sub">${escHtml(priorDesc)}</span>
        </button>
        <button type="button" class="tut-hub-choice" data-hub-action="another_tutorial">
          <span class="tut-hub-choice-title">🎓 Try Another Tutorial</span>
          <span class="tut-hub-choice-sub">Next up: ${escHtml(nextSuggested.title)} (keeps your prior session safely banked).</span>
        </button>
        <button type="button" class="tut-hub-choice" data-hub-action="load_project">
          <span class="tut-hub-choice-title">📂 Load a Project / Workspace</span>
          <span class="tut-hub-choice-sub">Browse current project files, compare two project dirs in ⚔ Coding A/B, or open a new folder.</span>
        </button>
        <button type="button" class="tut-hub-choice" data-hub-action="fresh_session">
          <span class="tut-hub-choice-title">✨ Start Fresh Session</span>
          <span class="tut-hub-choice-sub">Open a clean empty chat thread and clear non-T0 active bricks to T4 Vault.</span>
        </button>
      `;

      completeGrid.querySelectorAll("[data-hub-action]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const act = btn.getAttribute("data-hub-action");
          if (act === "restore_prior") {
            closeCompleteModal(false);
            await restorePriorSession();
          } else if (act === "another_tutorial") {
            openTutorialHub(lastTriggerEl);
          } else if (act === "load_project") {
            if (completeProjectPanel) {
              completeProjectPanel.classList.toggle("hidden");
              if (!completeProjectPanel.classList.contains("hidden")) {
                const cliEl = document.getElementById("tut-cli-launch-cmd");
                if (cliEl) {
                  cliEl.textContent = `kvlink-studio --workspace /path/to/your/project --port 8765`;
                }
                completeProjectPanel.querySelector("button")?.focus();
              }
            }
          } else if (act === "fresh_session") {
            closeCompleteModal(false);
            await startFreshSession();
          }
        });
      });
    }

    if (completeProjectPanel) {
      completeProjectPanel.classList.add("hidden");
      completeProjectPanel.innerHTML = `
        <div class="tut-track-title">Load or Switch Project Workspace (Active: ${escHtml(wsName)})</div>
        <div class="tut-coach-nav-group" style="flex-wrap:wrap;">
          <button type="button" class="btn btn-xs btn-accent" id="btn-tut-proj-files">Browse Current Files</button>
          <button type="button" class="btn btn-xs" id="btn-tut-proj-ab">Open ⚔ Coding A/B (Pick 2 Project Dirs)</button>
          <button type="button" class="btn btn-xs" id="btn-tut-proj-wizard">Hardware Quick-Setup</button>
        </div>
        <div class="tut-cli-box">
          <code id="tut-cli-launch-cmd">kvlink-studio --workspace /path/to/your/project --port 8765</code>
          <button type="button" class="btn btn-xs" id="btn-tut-copy-cli">Copy CLI</button>
        </div>
      `;
      completeProjectPanel.querySelector("#btn-tut-proj-files")?.addEventListener("click", async () => {
        closeCompleteModal(false);
        await cleanupPriorSnapshotOnly();
        openLeftRail("files");
        document.getElementById("file-filter")?.focus();
        showBreadcrumb("Opened Files explorer — filter or click + on any file to mount.");
      });
      completeProjectPanel.querySelector("#btn-tut-proj-ab")?.addEventListener("click", async () => {
        closeCompleteModal(false);
        await cleanupPriorSnapshotOnly();
        await ensureCodeIdeTab("coding_ab");
        showBreadcrumb("Opened ⚔ Coding A/B — configure Dir A and Dir B to work on any local project.");
      });
      completeProjectPanel.querySelector("#btn-tut-proj-wizard")?.addEventListener("click", async () => {
        closeCompleteModal(false);
        await cleanupPriorSnapshotOnly();
        voiceWizardCtrl?.openSetupWizard({ probePorts: true });
      });
      completeProjectPanel.querySelector("#btn-tut-copy-cli")?.addEventListener("click", async () => {
        const txt = "kvlink-studio --workspace /path/to/your/project --port 8765";
        try {
          await navigator.clipboard.writeText(txt);
          showBreadcrumb("Copied kvlink-studio workspace command to clipboard.");
        } catch {
          showBreadcrumb(txt);
        }
      });
    }

    if (completeOverlay) {
      completeOverlay.classList.remove("hidden");
      syncOverlayInert();
      const firstChoice = completeOverlay.querySelector(".tut-hub-choice") || completeCloseBtn;
      firstChoice?.focus();
    }
    announceLive(
      finished
        ? "Tutorial complete. Choose Return to Prior State, Try Another Tutorial, Load a Project, or Start Fresh Session."
        : "Tutorial paused. Choose your next action.",
      "polite"
    );
  }

  // Wire Coach Dock controls
  btnCoachAction?.addEventListener("click", async () => {
    if (!activeTutorial) return;
    const step = activeTutorial.steps[activeStepIdx];
    if (!step?.perform) return;
    btnCoachAction.disabled = true;
    try {
      const msg = await step.perform();
      if (coachStatus) coachStatus.textContent = `✓ ${msg || "Done!"}`;
      announceLive(msg || "Step completed.", "polite");
    } catch (e) {
      if (coachStatus) coachStatus.textContent = `Note: ${e?.message || e}`;
    } finally {
      btnCoachAction.disabled = false;
    }
  });

  btnCoachBack?.addEventListener("click", () => {
    if (!activeTutorial || activeStepIdx <= 0) return;
    activeStepIdx -= 1;
    renderCoachStep();
  });

  btnCoachNext?.addEventListener("click", () => {
    if (!activeTutorial) return;
    if (activeStepIdx < activeTutorial.steps.length - 1) {
      activeStepIdx += 1;
      renderCoachStep();
    } else {
      openCompletionHub({ finished: true });
    }
  });

  btnCoachExit?.addEventListener("click", () => {
    openCompletionHub({ finished: false });
  });

  // Wire Hub & Complete Modal close + focus trap + Escape
  hubCloseBtn?.addEventListener("click", () => closeHubModal(true));
  hubOverlay?.addEventListener("click", (ev) => {
    if (ev.target === hubOverlay) closeHubModal(true);
  });
  hubOverlay?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeHubModal(true);
      return;
    }
    if (ev.key === "Tab") trapFocusInModal(hubOverlay, ev);
  });

  completeCloseBtn?.addEventListener("click", () => closeCompleteModal(true));
  completeOverlay?.addEventListener("click", (ev) => {
    if (ev.target === completeOverlay) closeCompleteModal(true);
  });
  completeOverlay?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeCompleteModal(true);
      return;
    }
    if (ev.key === "Tab") trapFocusInModal(completeOverlay, ev);
  });

  // Global keyboard shortcuts while an interactive tutorial step is active
  document.addEventListener("keydown", (ev) => {
    if (!activeTutorial) return;
    if (ev.altKey && ev.key === "ArrowRight") {
      ev.preventDefault();
      btnCoachNext?.click();
    } else if (ev.altKey && ev.key === "ArrowLeft") {
      ev.preventDefault();
      btnCoachBack?.click();
    } else if (ev.key === "Escape") {
      const anyBlockingOpen = [
        "#cmd-palette-overlay",
        "#a11y-drawer-overlay",
        "#studio-prompt-overlay",
        "#setup-wizard-overlay",
        "#webmcp-guide-overlay",
      ].some((sel) => {
        const el = document.querySelector(sel);
        return el && !el.classList.contains("hidden");
      });
      if (!anyBlockingOpen) {
        ev.preventDefault();
        openCompletionHub({ finished: false });
      }
    }
  });

  // Topbar & Welcome card entry buttons
  document.getElementById("btn-open-tutorials")?.addEventListener("click", (ev) => {
    openTutorialHub(ev.currentTarget);
  });
  document.getElementById("btn-welcome-tutorials")?.addEventListener("click", (ev) => {
    openTutorialHub(ev.currentTarget);
  });

  const api = {
    openHub: openTutorialHub,
    start: startTutorial,
    openCompletionHub,
    list: () => catalog.map((t) => ({ id: t.id, title: t.title, steps: t.steps.length, completed: completed.has(t.id) })),
    getState: () => ({
      activeId: activeTutorial?.id || null,
      stepIndex: activeStepIdx,
      hasPriorSession: priorSession !== null,
      completed: [...completed],
    }),
  };
  window.KVLinkTutorials = api;
  return api;
}
