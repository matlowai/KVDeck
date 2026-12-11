/**
 * KVLink Studio — Interactive Penguin Cinema Tutorials, Multi-Widget Glow Beacons
 * & Built-In Browser-Agnostic UI Helper Agent (`tutorials.js`).
 *
 * Highlights:
 *  - Interactive Penguin Video Walkthroughs: Step through REAL ephemeral KV brick staging
 *    (Mini-Tetris <-> Mini-Snake whole-codebase swap, SPRING20 -> FLASH50 -> None store policy,
 *    3-issue SymPy paging + W0 Working Memory, Live SIGKV hot-swap + 3-Regime Router, and
 *    KV-OS Coding Agent A/B) WITH 1-click Live Inference in the real Studio chat!
 *  - Multi-Widget Glow Beacons: Lights up multiple related widgets simultaneously with a
 *    luminous Archmage glow halo + numbered floating callout pills (respects reduced motion!).
 *  - Built-In Browser-Agnostic Helper Agent: Ask questions inside the Tutorial Hub or Coach Dock
 *    at ANY time — explains concepts from the hot LLM + Companion KB and directly makes widgets
 *    glow, opens tabs/rails/popovers, stages scenes, or runs inference EVEN WHEN Chrome WebMCP
 *    (`navigator.modelContext`) is unsupported or disabled!
 *  - Zero Disk Pollution + Clean Pre-Tutorial Restore: Ephemeral tutorial bricks NEVER touch
 *    workspace files on disk, and exiting/finishing always offers the 4-choice Recovery Hub
 *    (Return to Prior State, Try Another Tutorial, Load a Project, Start Fresh Session).
 */

const COMPLETED_STORAGE_KEY = "kvlink-studio-tutorials-completed-v1";

const TARGET_LABELS = {
  "studio.context_ribbon": "Slot Ribbon",
  "studio.perf_meter": "Live Telemetry & Waterfall",
  "studio.sigkv_pill": "SIGKV Active Streams",
  "studio.dpo_slider": "DPO Scale (0 Invalidations)",
  "studio.loop_oscilloscope": "p_loop Oscilloscope",
  "studio.loop_profile": "Loop Detector Profile",
  "studio.context_mode": "[KV-OS | Legacy] Toggle",
  "studio.chat.coding_agent": "Coding Agent Mode",
  "studio.chat.input": "Live Chat Composer",
  "studio.chat.send": "Run Live Inference",
  "studio.sync_kv": "⚡ Sync KV Bus",
  "studio.rail.files": "Files Explorer",
  "studio.rail.lenses": "KV Bus · W0 · T4 Vault",
  "studio.rail.threads": "Shared-VRAM Threads",
  "studio.rail.guardrails": "Layer-1 Guardrails",
  "studio.rail.tools": "MCP & Companion KB",
  "studio.a11y_drawer": "♿ Accessibility & Themes",
  "studio.voice.sr_passthrough": "SR Pass (Alt+Shift+S)",
  "studio.voice.ptt": "Push-to-Talk (Alt+V)",
  "studio.backend_status": "Backend / Quick-Setup",
  "studio.cmd_palette": "Command Palette (Ctrl+K)",
};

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

function formatInlineMd(text) {
  return escHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br />");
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
  const activeRail = document.querySelector(".rail-tab.active[data-rail]");
  return activeRail?.getAttribute("data-rail") || "files";
}

function openLeftRail(railId) {
  const btn = document.querySelector(`.rail-tab[data-rail="${railId}"]`);
  if (btn) btn.click();
}

function createTutorialCatalog(deps) {
  const { sdk, ensureCodeIdeTab, openA11yDrawer, announceLive, runLiveInference } = deps;

  const TETRIS_PROMPT =
    "Inspect the mounted tutorial files. Report ACTIVE_MODULE, BUG_FUNCTION, FIX_SUMMARY, echo the Front and Back canary codes verbatim, and write a 3-line pytest assertion for the bug.";
  const TETRIS_EVICT_PROMPT =
    "Inspect the mounted tutorial files right now. What is ACTIVE_MODULE in Slot #4 (write NOT MOUNTED if absent), and echo the Front and Back canary codes verbatim?";
  const POLICY_PROMPT =
    "In 3 short bullet lines, list the exact mounted values for: 1) Free Shipping & Return Window, 2) Active Promo Code & Discount (or NOT MOUNTED if absent), 3) Wholesale Discount Tiers.";

  return [
    {
      id: "penguin_tetris_snake_swap",
      title: "1. 🐧 Penguin Demo: Mini-Tetris ↔ Mini-Snake Swap",
      duration: "~3 min",
      hasLiveInference: true,
      tagline:
        "Play the 0:59 Penguin video live! Mount Rubric + Mini-Tetris + Test Harness, run real inference, hot-swap longer Mini-Snake into Slot #4, then evict to RAM Warm.",
      steps: [
        {
          title: "Mount the 3-Layer Code Review Stack (Slot #4 = Mini-Tetris)",
          targets: ["studio.context_ribbon", "studio.rail.lenses", "studio.sync_kv"],
          body: "Just like the Penguin Whole-Codebase Swap video, let's mount an immutable Review Rubric in Front, a full Mini-Tetris engine in Slot #4, and a pytest Harness in Back — compiled separately behind T0 with zero files written to your repo!",
          why: "Because each block compiles behind T0 like a separate object file, editing or removing Slot #4 never collapses or re-prefills Front or Back.",
          actionLabel: "🐧 Stage Mini-Tetris Stack",
          perform: async () => {
            openLeftRail("lenses");
            const res = await sdk.tutorials.stage("tetris_setup");
            await sdk.refreshState();
            return res.headline || "Mounted Mini-Tetris stack on GPU KV bus!";
          },
        },
        {
          title: "Run Live Inference #1 — Catch the Real Bug in Mini-Tetris",
          targets: ["studio.chat.input", "studio.perf_meter", "studio.loop_oscilloscope"],
          livePrompt: TETRIS_PROMPT,
          body: "Watch the glowing Chat Composer, Live Telemetry pill (TTFT / tok/s), and Reasoning Oscilloscope (p_loop) as the model reads Slot #4 live and catches the counter-clockwise rotation bug in rotate_clockwise()!",
          why: "Notice it also echoes RUBRIC_FRONT_V9 and HARNESS_BACK_V7 from the untouched Front & Back bricks.",
          actionLabel: "▶ Run Live Inference (Tetris)",
          perform: async () => await runLiveInference(TETRIS_PROMPT),
        },
        {
          title: "Hot-Swap Slot #4 In Place: Mini-Tetris → Longer Mini-Snake",
          targets: ["studio.context_ribbon", "studio.perf_meter"],
          body: "Now replace the ENTIRE Slot #4 file with a completely different, longer Mini-Snake engine! Only Slot #4 re-indexes while RoPE/RelPos/NoPE shifts the Back Test Harness cleanly in place at 0 ms.",
          why: "Zero Tetris cross-attention ghosts remain because Back was compiled behind T0 — never behind Mini-Tetris.",
          actionLabel: "⚡ Swap Slot #4 → Mini-Snake",
          perform: async () => {
            await ensureCodeIdeTab("kv_inspector");
            const res = await sdk.tutorials.stage("tetris_to_snake_swap");
            await sdk.refreshState();
            return res.headline || "Swapped Slot #4 to longer Mini-Snake!";
          },
        },
        {
          title: "Run Live Inference #2 — Same Question, Zero Tetris Left Behind!",
          targets: ["studio.chat.input", "studio.perf_meter", "studio.context_ribbon"],
          livePrompt: TETRIS_PROMPT,
          body: "Ask the EXACT SAME question again! Watch the model immediately diagnose SnakeEngine.step()'s tail-collision bug with zero Tetris bleed — while Front & Back rules stayed cached at 0 ms!",
          why: "Check the glowing Telemetry pill to see link latency vs full prefill.",
          actionLabel: "▶ Run Live Inference (Snake)",
          perform: async () => await runLiveInference(TETRIS_PROMPT),
        },
        {
          title: "Evict Mini-Snake to T4 Vault (Host RAM) & Run Inference #3",
          targets: ["studio.rail.lenses", "studio.context_ribbon", "studio.chat.input"],
          livePrompt: TETRIS_EVICT_PROMPT,
          body: "Now evict Slot #4 to T4 Vault (0 GPU attention tokens) and ask again! Slot #4 reads NOT MOUNTED while Front & Back rules stay word-for-word — and you can reload it back from RAM anytime with 0 prefill.",
          why: "That's non-destructive context compaction: park finished modules verbatim instead of lossy /compact summaries.",
          actionLabel: "📦 Evict to Vault & Ask Live",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("snake_evict_ram");
            await sdk.refreshState();
            return await runLiveInference(TETRIS_EVICT_PROMPT);
          },
        },
      ],
    },
    {
      id: "penguin_store_policy_surgery",
      title: "2. 🐧 Penguin Demo: Store Policy Hot-Swap (SPRING20 → FLASH50)",
      duration: "~2 min",
      hasLiveInference: true,
      tagline:
        "Fast plain-English walkthrough: mount $50 Shipping + SPRING20 Promo + Wholesale Tiers, live-patch to FLASH50, and evict cleanly.",
      steps: [
        {
          title: "Mount Store Policy Docs & Run Baseline Inference (SPRING20)",
          targets: ["studio.context_ribbon", "studio.chat.input", "studio.perf_meter"],
          livePrompt: POLICY_PROMPT,
          body: "Mount Shipping ($50 free, 30-day returns), Slot #4 Active Promo (SPRING20 = 20% off), and Wholesale Tiers (35%/42%/48%), then query the model live!",
          why: "Every policy doc sits as its own relocatable KV brick behind T0.",
          actionLabel: "🐧 Stage Policy & Ask Live",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("policy_setup");
            await sdk.refreshState();
            return await runLiveInference(POLICY_PROMPT);
          },
        },
        {
          title: "Hot-Patch Slot #4 → FLASH50 (50% Off) & Re-Query Live",
          targets: ["studio.context_ribbon", "studio.perf_meter"],
          livePrompt: POLICY_PROMPT,
          body: "Hot-swap ONLY Slot #4 to FLASH50 (50% off). Shipping & Wholesale stay untouched at 0 ms — ask the exact same question and verify SPRING20 is gone!",
          why: "No cascading re-prefill and no stale SPRING20 ghosts lingering in the model's answer.",
          actionLabel: "⚡ Patch FLASH50 & Ask Live",
          perform: async () => {
            await sdk.tutorials.stage("policy_swap_flash50");
            await sdk.refreshState();
            return await runLiveInference(POLICY_PROMPT);
          },
        },
        {
          title: "Evict Promo Slot to T4 Vault & Verify NOT MOUNTED Live",
          targets: ["studio.rail.lenses", "studio.context_ribbon"],
          livePrompt: POLICY_PROMPT,
          body: "Evict Slot #4 to Host RAM / T4 Vault (0 GPU tokens) and ask again: the promo reads NOT MOUNTED while Shipping and Wholesale stay verbatim.",
          why: "Click 'Return to Prior State' when done to cleanly restore your original workspace.",
          actionLabel: "📦 Evict Promo & Ask Live",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("policy_evict");
            await sdk.refreshState();
            return await runLiveInference(POLICY_PROMPT);
          },
        },
      ],
    },
    {
      id: "penguin_flagship_swarm_paging",
      title: "3. 🐧 Penguin Flagship: 8-Agent Blast Radius & 3-Issue Paging",
      duration: "~3 min",
      hasLiveInference: true,
      tagline:
        "Experience the 2:14 Flagship video: park finished modules in RAM Warm + W0 Working Memory (-81% active attention) and inspect the 8-Agent Swarm Gantt.",
      steps: [
        {
          title: "Mount Issue #1 (SymPy Polys) & Diagnose Live",
          targets: ["studio.context_ribbon", "studio.chat.input"],
          livePrompt: "Diagnose the bug in tutorial/sympy_polys_rings.py (`as_expr_buggy`) in 2 sentences.",
          body: "In our 3-issue SymPy race, append-only chats bloat to 115k tokens across turns. Let's mount Issue #1 first and run a quick live diagnosis.",
          why: "Watch active tokens in the glowing Slot Ribbon before we page Issue #1 out.",
          actionLabel: "🐧 Stage Issue #1 & Ask Live",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("paging_issue1");
            await sdk.refreshState();
            return await runLiveInference("Diagnose the bug in tutorial/sympy_polys_rings.py (`as_expr_buggy`) in 2 sentences.");
          },
        },
        {
          title: "Park Issue #1 in T4 Vault, Pin W0 Fact & Mount Issue #2!",
          targets: ["studio.rail.lenses", "studio.context_ribbon", "studio.chat.input"],
          livePrompt: "Confirm the verified W0 fact from Issue #1 and diagnose the bug in tutorial/sympy_units_system.py in 2 sentences.",
          body: "Instead of lossy summarization, KVLink parks Issue #1 verbatim in T4 Vault (0 GPU tok), pins the verified outcome in W0 Working Memory, and mounts Issue #2 — cutting active attention up to 81%!",
          why: "Look at the glowing KV Bus rail to see Issue #1 sitting in T4 Vault alongside the pinned W0 fact.",
          actionLabel: "📦 Offload + Pin W0 + Ask Issue #2",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("paging_issue2_offload");
            await sdk.refreshState();
            return await runLiveInference("Confirm the verified W0 fact from Issue #1 and diagnose the bug in tutorial/sympy_units_system.py in 2 sentences.");
          },
        },
        {
          title: "Inspect the 8-Agent Shared-VRAM Swarm & Blast Radius",
          targets: ["studio.rail.threads", "studio.perf_meter"],
          body: "When 8 parallel agents mount different subsets of a 317k-token repo, editing 1 shared file forces Standard Prefix Caching to recompute 426k tokens. KVLink patches that 1 file once (16.4k tok, 26× less recompute) and shares 1× physical VRAM across forked threads!",
          why: "Open the Swarm tab and look at the glowing Shared-VRAM Threads rail (⑂ Fork) and Telemetry waterfall.",
          actionLabel: "🐝 Open Swarm Gantt Tab",
          perform: async () => {
            openLeftRail("threads");
            await ensureCodeIdeTab("swarm");
            return "Opened Swarm Gantt + Threads rail to visualize 8-agent blast radius & shared-VRAM forking.";
          },
        },
        {
          title: "Scrub the Interactive Arena / Flight Recorder",
          targets: ["studio.perf_meter"],
          body: "Open the Arena tab to replay full multi-turn KV-OS vs append-only sprawl timelines with real pytest verification and KVB3 O_DIRECT SSD cold-load waterfalls (0.25 s on 1× Gen5 NVMe, 0.14 s on 2× RAID-0).",
          why: "Cold compiled bricks are plain files — reload runs as fast as your SSD can read.",
          actionLabel: "🎬 Open Arena Flight Recorder",
          perform: async () => {
            await ensureCodeIdeTab("arena");
            return "Opened Arena / Flight Recorder!";
          },
        },
      ],
    },
    {
      id: "sigkv_hotswap_and_coding_ab",
      title: "4. 🔀 Live SIGKV Hot-Swap, 3-Regime Router & ⚔ Coding A/B",
      duration: "~3 min",
      hasLiveInference: true,
      tagline:
        "See Wave 1-A A3_new_notice_sig live hot-swapping, flip [KV-OS | Legacy], tune p_loop / DPO, and compare KV-OS vs real pi --mode rpc.",
      steps: [
        {
          title: "Stage core_auth.py v1 & Hot-Swap to v2 via A3_new_notice_sig",
          targets: ["studio.sigkv_pill", "studio.context_ribbon", "studio.rail.lenses"],
          livePrompt: "core_auth.py was hot-swapped to v2. Write the exact updated call to verify_session for billing_caller.py using the new signature from memory (do not use v1).",
          body: "When Agent B commits v2 while Agent A is mid-<think>, KV-OS v3 uses the Locked 3-Regime Router: unread → SILENT_SWAP, shallow → CANCEL_RESTART, deep → calm declarative A3_new_notice_sig with the exact AST signature (zero <kv_update> GDN ghosting!).",
          why: "Watch the glowing SIGKV pill & W0 card as core_auth.py swaps v1 → v2 and the model immediately adopts the v2 signature live!",
          actionLabel: "🔀 Hot-Swap v1→v2 & Ask Live",
          perform: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("sigkv_v1");
            await sdk.tutorials.stage("sigkv_v2_a3_notice");
            await sdk.refreshState();
            return await runLiveInference(
              "core_auth.py was hot-swapped to v2. Write the exact updated call to verify_session for billing_caller.py using the new signature from memory (do not use v1)."
            );
          },
        },
        {
          title: "Inspect [KV-OS | Legacy], Coding Agent, p_loop & DPO Controls",
          targets: ["studio.context_mode", "studio.chat.coding_agent", "studio.loop_oscilloscope", "studio.dpo_slider"],
          body: "Look at the 4 glowing controls: flip [KV-OS | Legacy] anytime, enable multi-round Coding Agent loops (with Shadow Ledger & Amend-in-Place), monitor the 5.25 KiB p_loop Oscilloscope, and adjust the DPO query adapter (0 brick invalidation).",
          why: "Both KV-OS and Legacy honor the hard 65,536 (64k) output floor so comparisons stay 100% honest.",
          actionLabel: "✨ Open KV Inspector (SIGKV)",
          perform: async () => {
            await ensureCodeIdeTab("kv_inspector");
            return "Opened KV Inspector & lit up [KV-OS | Legacy], Coding Agent, p_loop, and DPO controls.";
          },
        },
        {
          title: "Open the Side-by-Side ⚔ Coding A/B Workbench",
          targets: ["studio.context_mode", "studio.backend_status"],
          body: "Open ⚔ Coding A/B to run KV-OS (Left) vs real pi --mode rpc or Legacy Linear (Right) across two project directories (with 1-click Dir A → sandbox Dir B cloning, turn notes, and paired JSON export).",
          why: "Dogfood your own repos side-by-side and see exactly why KV-OS saves tokens and avoids stale context.",
          actionLabel: "⚔ Open Coding A/B Tab",
          perform: async () => {
            await ensureCodeIdeTab("coding_ab");
            return "Opened the ⚔ Coding A/B workbench!";
          },
        },
      ],
    },
    {
      id: "a11y_voice_kb_and_helper",
      title: "5. ♿ Accessibility, Voice, Companion KB & Built-In Helper",
      duration: "~2 min",
      hasLiveInference: false,
      tagline:
        "Explore WCAG 2.2 AA/AAA themes (incl. Archmage Dark), Screen-Reader Pass-Through, Push-to-Talk, Companion KB, and the browser-agnostic Helper Agent.",
      steps: [
        {
          title: "Customize Themes & WCAG 2.2 AA/AAA Accessibility",
          targets: ["studio.a11y_drawer"],
          body: "Open the glowing ♿ drawer for 7 themes (Sage Light, Evergreen Dark, Midnight, Archmage Dark, Manila, High Contrast Dark/Light AAA), color-blind patterns, OpenDyslexic/Atkinson fonts, large targets, 150% scaling, and reduced motion.",
          why: "All 7 themes and every tutorial modal pass strict 0-violation WCAG 2.2 AA live Playwright audits.",
          actionLabel: "♿ Open Accessibility Drawer",
          perform: async () => {
            openA11yDrawer();
            return "Opened Accessibility Settings (press Escape anytime to close and restore focus).";
          },
        },
        {
          title: "Screen-Reader Pass-Through & Local Push-to-Talk",
          targets: ["studio.voice.sr_passthrough", "studio.voice.ptt"],
          body: "SR Pass (Alt+Shift+S) is ON by default so Orca/NVDA/JAWS/VoiceOver never collide with browser TTS. Push-to-Talk (Alt+V) drafts locally with the mic OFF by default. Press Alt+D anytime to hear a plain-language summary of the current view.",
          why: "Designed from day one to exceed minimum legal accessibility requirements.",
          actionLabel: "🔊 Focus Voice & SR Controls",
          perform: async () => {
            document.getElementById("btn-voice-sr-mode")?.focus();
            announceLive("Screen-Reader Pass-Through and Push-to-Talk controls highlighted.", "polite");
            return "Highlighted SR Pass (Alt+Shift+S) and Push-to-Talk (Alt+V).";
          },
        },
        {
          title: "Search Companion KB & Ask the Built-In Helper Agent Anything!",
          targets: ["studio.rail.tools"],
          body: "Open the glowing MCP & Companion KB rail to search docs_kb or pin canon:docs_md:v1 (0 B SSD wear). And click '🤖 Ask Helper' right here in the dock anytime — it explains concepts, makes widgets glow, and drives Studio even in browsers without WebMCP!",
          why: "Try asking the Helper: 'What does p_loop do? Make it glow!' or 'Switch to Archmage Dark'.",
          actionLabel: "📚 Open MCP & Companion KB",
          perform: async () => {
            openLeftRail("tools");
            document.getElementById("kb-search-input")?.focus();
            return "Opened MCP & Companion KB rail — try asking the Helper Agent below too!";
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
    sendChatPrompt,
    openPerfPopover,
    openLoopPopover,
  } = deps;

  let completed = loadCompletedSet();
  let priorSession = null; // Preserved across chained tutorials until restored or cleared!
  let activeTutorial = null;
  let activeStepIdx = 0;
  let glowingElements = [];
  let targetCleanupListeners = [];
  let reachedTargets = new Set();
  let pointerWatchActive = false;
  let lastTriggerEl = null;
  let lastGlowSpecs = [];
  let glowClearTimer = null;
  let dockSettleTimer = null;
  let userDraggedThisStep = false;
  let lastDockTargetRect = null;

  const glowLayer = document.getElementById("tutorial-glow-layer");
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
  const coachHdr = document.getElementById("tut-coach-hdr") || coachDock?.querySelector(".tut-coach-hdr");
  const coachKicker = document.getElementById("tut-coach-kicker");
  const coachProgressFill = document.getElementById("tut-coach-progress-fill");
  const coachStepTitle = document.getElementById("tut-coach-step-title");
  const coachStepText = document.getElementById("tut-coach-step-text");
  const coachWhy = document.getElementById("tut-coach-why");
  const coachPromptBox = document.getElementById("tut-coach-prompt-box");
  const coachPromptText = document.getElementById("tut-coach-prompt-text");
  const coachStatus = document.getElementById("tut-coach-status");
  const btnCoachAction = document.getElementById("btn-tut-do-step");
  const btnCoachBack = document.getElementById("btn-tut-back");
  const btnCoachNext = document.getElementById("btn-tut-next");
  const btnCoachExit = document.getElementById("btn-tut-exit");
  const btnCoachToggleHelper = document.getElementById("btn-tut-toggle-helper");

  const helperBox = document.getElementById("tut-helper-box");
  const helperLog = document.getElementById("tut-helper-log");
  const helperForm = document.getElementById("tut-helper-form");
  const helperInput = document.getElementById("tut-helper-input");
  const helperBadge = document.getElementById("tut-helper-badge");
  const helperChips = document.getElementById("tut-helper-chips");
  const btnClearGlow = document.getElementById("btn-tut-clear-glow");

  // -------------------------------------------------------------------------
  // 2D Collision-Free Geometry + Glowing Theme-Matched Directional Arrows
  // + Cursor-Proximity Auto-Retire + Hopping Coach Box (Snap-inspired!)
  // -------------------------------------------------------------------------

  const CURSOR_RETIRE_PAD = 18;

  function rectOverlapArea(a, b) {
    if (!a || !b) return 0;
    const x = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const y = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    return x > 0 && y > 0 ? x * y : 0;
  }

  function inflateRect(r, pad) {
    return {
      left: r.left - pad,
      top: r.top - pad,
      right: r.right + pad,
      bottom: r.bottom + pad,
    };
  }

  function rectGapDist(a, b) {
    const dx = Math.max(0, b.left - a.right, a.left - b.right);
    const dy = Math.max(0, b.top - a.bottom, a.top - b.bottom);
    return Math.hypot(dx, dy);
  }

  function visibleRect(el) {
    if (!el || !document.contains(el)) return null;
    if (el.classList?.contains("hidden")) return null;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height };
  }

  function getOpenPopoverRects() {
    const rects = [];
    for (const sel of ["#perf-popover", "#loop-osc-popover"]) {
      const r = visibleRect(document.querySelector(sel));
      if (r) rects.push(r);
    }
    return rects;
  }

  function buildPointerArrowSvg(dir) {
    const rot = dir === "up" ? 180 : dir === "left" ? 90 : dir === "right" ? -90 : 0;
    return (
      `<svg class="tut-pointer-arrow" viewBox="0 0 38 38" aria-hidden="true" focusable="false">` +
      `<g transform="rotate(${rot} 19 19)">` +
      `<path class="tut-pointer-arrow-body" d="M19 34 L7.2 20.6 C6.2 19.5 7 17.8 8.5 17.8 L13.6 17.8 L13.6 7.4 C13.6 5.7 15.2 4.7 16.6 5.5 L19 7.1 L21.4 5.5 C22.8 4.7 24.4 5.7 24.4 7.4 L24.4 17.8 L29.5 17.8 C31 17.8 31.8 19.5 30.8 20.6 Z" />` +
      `<path class="tut-pointer-arrow-glint" d="M19 28.4 L14.6 22.3 L19 24.1 L23.4 22.3 Z" />` +
      `</g></svg>`
    );
  }

  function markTargetReached(tid) {
    if (!tid || reachedTargets.has(tid)) return;
    reachedTargets.add(tid);
    const spec = lastGlowSpecs.find((s) => s.id === tid);
    if (spec?.el) {
      spec.el.classList.add("tut-spotlight-reached");
    }
    if (spec?.arrowWrap) {
      spec.arrowWrap.classList.add("tut-arrow-reached");
      spec.arrowWrap.setAttribute("data-reached", "true");
    }
  }

  function onGlobalPointerMove(ev) {
    if (!lastGlowSpecs.length) return;
    const px = ev.clientX;
    const py = ev.clientY;
    for (const spec of lastGlowSpecs) {
      if (reachedTargets.has(spec.id)) continue;
      const r = visibleRect(spec.el);
      if (!r) continue;
      if (
        px >= r.left - CURSOR_RETIRE_PAD &&
        px <= r.right + CURSOR_RETIRE_PAD &&
        py >= r.top - CURSOR_RETIRE_PAD &&
        py <= r.bottom + CURSOR_RETIRE_PAD
      ) {
        markTargetReached(spec.id);
      }
    }
  }

  function setPointerWatch(active) {
    if (active && !pointerWatchActive) {
      document.addEventListener("pointermove", onGlobalPointerMove, { passive: true });
      pointerWatchActive = true;
    } else if (!active && pointerWatchActive) {
      document.removeEventListener("pointermove", onGlobalPointerMove);
      pointerWatchActive = false;
    }
  }

  function clearSpotlight() {
    if (glowClearTimer) {
      clearTimeout(glowClearTimer);
      glowClearTimer = null;
    }
    if (dockSettleTimer) {
      clearTimeout(dockSettleTimer);
      dockSettleTimer = null;
    }
    setPointerWatch(false);
    for (const { el, evt, fn } of targetCleanupListeners) {
      try {
        el.removeEventListener(evt, fn);
      } catch {}
    }
    targetCleanupListeners = [];
    for (const el of glowingElements) {
      el.classList.remove("tut-spotlight-ring", "tut-spotlight-reached");
    }
    glowingElements = [];
    lastGlowSpecs = [];
    reachedTargets = new Set();
    if (glowLayer) glowLayer.innerHTML = "";
  }

  function positionCoachDockNoOverlap({ instant = false, repositionArrows = true } = {}) {
    if (!coachDock || coachDock.classList.contains("hidden")) {
      lastDockTargetRect = null;
      return null;
    }
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 14;
    const dockW = Math.min(coachDock.offsetWidth || 444, Math.max(240, vw - margin * 2));
    const dockH = Math.min(coachDock.offsetHeight || 330, Math.max(180, vh - margin * 2));
    const minX = margin;
    const maxX = Math.max(minX, vw - dockW - margin);
    const minYTopbar = Math.min(56, Math.max(margin, vh - dockH - margin));
    const minYHard = margin;
    const maxY = Math.max(minYHard, vh - dockH - margin);

    if (userDraggedThisStep && !instant) {
      const curLeft = parseFloat(coachDock.style.left);
      const curTop = parseFloat(coachDock.style.top);
      if (Number.isFinite(curLeft) && Number.isFinite(curTop)) {
        const clampedL = Math.round(Math.max(minX, Math.min(maxX, curLeft)));
        const clampedT = Math.round(Math.max(minYHard, Math.min(maxY, curTop)));
        coachDock.style.left = `${clampedL}px`;
        coachDock.style.top = `${clampedT}px`;
        lastDockTargetRect = {
          left: clampedL,
          top: clampedT,
          right: clampedL + dockW,
          bottom: clampedT + dockH,
          width: dockW,
          height: dockH,
        };
        if (repositionArrows && lastGlowSpecs.length) positionGlowTags();
        return lastDockTargetRect;
      }
    }

    const glowRects = [];
    const obstacles = [];
    for (const spec of lastGlowSpecs) {
      const r = visibleRect(spec.el);
      if (!r) continue;
      glowRects.push(r);
      obstacles.push({ rect: inflateRect(r, 20), weight: 5 });
    }
    for (const pr of getOpenPopoverRects()) {
      obstacles.push({ rect: inflateRect(pr, 14), weight: 4 });
    }
    const topbarSoft = { left: 0, top: 0, right: vw, bottom: 52 };

    const primaryRect = glowRects[0] || null;
    let unionRect = null;
    if (glowRects.length) {
      unionRect = {
        left: Math.min(...glowRects.map((r) => r.left)),
        top: Math.min(...glowRects.map((r) => r.top)),
        right: Math.max(...glowRects.map((r) => r.right)),
        bottom: Math.max(...glowRects.map((r) => r.bottom)),
      };
    }

    const candidates = [];
    const seen = new Set();
    const pushCand = (x, y) => {
      const cx = Math.round(Math.max(minX, Math.min(maxX, x)));
      const cy = Math.round(Math.max(minYHard, Math.min(maxY, y)));
      const key = `${cx},${cy}`;
      if (!seen.has(key)) {
        seen.add(key);
        candidates.push({ left: cx, top: cy });
      }
    };

    const addOrbitAround = (r) => {
      if (!r) return;
      const gap = 28;
      const midX = (r.left + r.right) / 2 - dockW / 2;
      const midY = (r.top + r.bottom) / 2 - dockH / 2;
      // Right of target
      pushCand(r.right + gap, r.top);
      pushCand(r.right + gap, midY);
      pushCand(r.right + gap, r.bottom - dockH);
      // Left of target
      pushCand(r.left - dockW - gap, r.top);
      pushCand(r.left - dockW - gap, midY);
      pushCand(r.left - dockW - gap, r.bottom - dockH);
      // Below target
      pushCand(r.left, r.bottom + gap);
      pushCand(midX, r.bottom + gap);
      pushCand(r.right - dockW, r.bottom + gap);
      // Above target
      pushCand(r.left, r.top - dockH - gap);
      pushCand(midX, r.top - dockH - gap);
      pushCand(r.right - dockW, r.top - dockH - gap);
    };

    addOrbitAround(primaryRect);
    if (unionRect && glowRects.length > 1) addOrbitAround(unionRect);

    const midScreenX = Math.round((minX + maxX) / 2);
    const midScreenY = Math.round((minYTopbar + maxY) / 2);
    // Clean viewport anchors (below topbar)
    pushCand(maxX, maxY);
    pushCand(maxX, minYTopbar);
    pushCand(maxX, midScreenY);
    pushCand(minX, maxY);
    pushCand(minX, minYTopbar);
    pushCand(minX, midScreenY);
    pushCand(midScreenX, maxY);
    pushCand(midScreenX, minYTopbar);
    pushCand(midScreenX, midScreenY);

    // Uniform 6x5 sweep so any zero-overlap pocket on screen is guaranteed to be found!
    for (let ix = 0; ix <= 5; ix++) {
      const gx = minX + ((maxX - minX) * ix) / 5;
      for (let iy = 0; iy <= 4; iy++) {
        const gy = minYTopbar + ((maxY - minYTopbar) * iy) / 4;
        pushCand(gx, gy);
      }
    }

    let best = { left: maxX, top: maxY };
    let bestScore = Infinity;

    for (const c of candidates) {
      const box = { left: c.left, top: c.top, right: c.left + dockW, bottom: c.top + dockH };
      let hardOverlap = 0;
      for (const obs of obstacles) {
        hardOverlap += rectOverlapArea(box, obs.rect) * obs.weight;
      }
      const topbarPenalty = rectOverlapArea(box, topbarSoft) * 0.6;
      let proxScore = 0;
      if (primaryRect) {
        const gap = rectGapDist(box, primaryRect);
        proxScore = gap < 34 ? (34 - gap) * 12 : Math.abs(gap - 135) * 0.5;
        if (unionRect) {
          proxScore += rectGapDist(box, unionRect) * 0.12;
        }
      } else {
        // Standalone helper without glowing targets: favor clean bottom-right corner
        proxScore = Math.hypot(c.left - maxX, c.top - maxY) * 0.35;
      }
      const continuity = lastDockTargetRect
        ? Math.hypot(c.left - lastDockTargetRect.left, c.top - lastDockTargetRect.top) * 0.03
        : 0;
      // Gentle tie-breaker: when left vs right are both 0-overlap, avoid covering the left KV Bus rail (<250px)
      const leftRailSoft = c.left < 240 ? 24 : 0;
      const total = hardOverlap * 10000 + topbarPenalty + proxScore + continuity + leftRailSoft;
      if (total < bestScore) {
        bestScore = total;
        best = c;
      }
    }

    const targetLeft = Math.round(best.left);
    const targetTop = Math.round(best.top);

    if (instant) {
      coachDock.classList.add("tut-no-hop");
      coachDock.style.left = `${targetLeft}px`;
      coachDock.style.top = `${targetTop}px`;
      void coachDock.offsetWidth;
      requestAnimationFrame(() => coachDock.classList.remove("tut-no-hop"));
    } else {
      coachDock.style.left = `${targetLeft}px`;
      coachDock.style.top = `${targetTop}px`;
    }

    lastDockTargetRect = {
      left: targetLeft,
      top: targetTop,
      right: targetLeft + dockW,
      bottom: targetTop + dockH,
      width: dockW,
      height: dockH,
    };

    if (repositionArrows && lastGlowSpecs.length) {
      positionGlowTags();
    }
    return lastDockTargetRect;
  }

  function scheduleDockSettle(delayMs = 80) {
    if (dockSettleTimer) clearTimeout(dockSettleTimer);
    requestAnimationFrame(() => positionCoachDockNoOverlap());
    dockSettleTimer = setTimeout(() => {
      dockSettleTimer = null;
      positionCoachDockNoOverlap();
    }, delayMs);
  }

  function positionGlowTags() {
    if (!glowLayer) return;
    glowLayer.innerHTML = "";
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const dockBox =
      coachDock && !coachDock.classList.contains("hidden")
        ? lastDockTargetRect || visibleRect(coachDock)
        : null;
    const popoverBoxes = getOpenPopoverRects();
    const targetBoxes = lastGlowSpecs.map((s) => visibleRect(s.el));
    const placedBoxes = [];

    lastGlowSpecs.forEach((spec, idx) => {
      const rect = targetBoxes[idx];
      if (!rect) return;

      const wrap = document.createElement("div");
      wrap.className = "tut-arrow-wrap tut-dir-down";
      wrap.setAttribute("data-arrow-target", spec.id);
      if (reachedTargets.has(spec.id)) {
        wrap.classList.add("tut-arrow-reached");
        wrap.setAttribute("data-reached", "true");
      }

      const tag = document.createElement("div");
      tag.className = "tut-glow-tag";
      const num = lastGlowSpecs.length > 1 ? `${idx + 1}. ` : "✨ ";
      tag.textContent = `${num}${spec.label}`;

      const bob = document.createElement("span");
      bob.className = "tut-arrow-bob";
      bob.innerHTML = buildPointerArrowSvg("down");

      wrap.appendChild(tag);
      wrap.appendChild(bob);
      wrap.style.left = "-9999px";
      wrap.style.top = "-9999px";
      glowLayer.appendChild(wrap);

      // Measure pill dimensions to compute exact vertical vs horizontal wrapper bounding boxes
      const tagRect = tag.getBoundingClientRect();
      const pillW = Math.ceil(tagRect.width || 130);
      const pillH = Math.ceil(tagRect.height || 26);
      const arrowSize = 34;
      const flexGap = 5;
      const offset = 8;

      const vertW = Math.max(pillW, arrowSize);
      const vertH = pillH + flexGap + arrowSize;
      const horizW = pillW + flexGap + arrowSize;
      const horizH = Math.max(pillH, arrowSize);

      const cx = (rect.left + rect.right) / 2;
      const cy = (rect.top + rect.bottom) / 2;

      const nearBottom = rect.bottom > vh - 140;
      const sideChoices = [
        { dir: "down", w: vertW, h: vertH, left: cx - vertW / 2, top: rect.top - offset - vertH, pref: nearBottom ? 0 : 1 },
        { dir: "up", w: vertW, h: vertH, left: cx - vertW / 2, top: rect.bottom + offset, pref: nearBottom ? 2 : 0 },
        { dir: "left", w: horizW, h: horizH, left: rect.right + offset, top: cy - horizH / 2, pref: 2 },
        { dir: "right", w: horizW, h: horizH, left: rect.left - offset - horizW, top: cy - horizH / 2, pref: 3 },
      ];

      let chosen = sideChoices[0];
      let chosenScore = Infinity;

      for (const cand of sideChoices) {
        const clampedL = Math.max(8, Math.min(vw - cand.w - 8, cand.left));
        const clampedT = Math.max(8, Math.min(vh - cand.h - 8, cand.top));
        const shiftPenalty = Math.hypot(clampedL - cand.left, clampedT - cand.top) * 24;
        const box = { left: clampedL, top: clampedT, right: clampedL + cand.w, bottom: clampedT + cand.h };

        let overlap = 0;
        // Must not sit on top of its own glowing target
        overlap += rectOverlapArea(box, rect) * 60;
        // Must not overlap other glowing targets
        targetBoxes.forEach((tb, j) => {
          if (tb && j !== idx) overlap += rectOverlapArea(box, tb) * 35;
        });
        // Must not overlap the hopping Coach Dock
        if (dockBox) overlap += rectOverlapArea(box, inflateRect(dockBox, 6)) * 50;
        // Must not overlap open popovers
        for (const pb of popoverBoxes) overlap += rectOverlapArea(box, pb) * 30;
        // Must not overlap already-placed glowing arrows
        for (const prev of placedBoxes) overlap += rectOverlapArea(box, inflateRect(prev, 6)) * 45;

        const score = overlap + shiftPenalty + cand.pref * 15;
        if (score < chosenScore) {
          chosenScore = score;
          chosen = { ...cand, left: clampedL, top: clampedT, box };
        }
      }

      wrap.className = `tut-arrow-wrap tut-dir-${chosen.dir}${reachedTargets.has(spec.id) ? " tut-arrow-reached" : ""}`;
      bob.innerHTML = buildPointerArrowSvg(chosen.dir);
      wrap.style.left = `${Math.round(chosen.left)}px`;
      wrap.style.top = `${Math.round(chosen.top)}px`;
      spec.arrowWrap = wrap;
      placedBoxes.push(chosen.box);
    });
  }

  function glowTargets(targetIds, { note = "", onInteract = null, autoClearMs = 0, instantDock = false } = {}) {
    clearSpotlight();
    const list = Array.isArray(targetIds) ? targetIds : targetIds ? [targetIds] : [];
    const litLabels = [];

    for (const rawId of list) {
      const tid = String(rawId || "").trim();
      if (!tid) continue;
      const el =
        document.querySelector(`[data-target="${tid}"]`) ||
        (tid.startsWith("#") || tid.startsWith("[") || tid.startsWith(".") ? document.querySelector(tid) : null);
      if (!el) continue;
      el.classList.add("tut-spotlight-ring");
      glowingElements.push(el);
      const label = TARGET_LABELS[tid] || el.getAttribute("aria-label") || tid;
      litLabels.push(label);
      lastGlowSpecs.push({ id: tid, el, label, arrowWrap: null });

      const onReach = () => markTargetReached(tid);
      el.addEventListener("mouseenter", onReach, { passive: true });
      el.addEventListener("focusin", onReach, { passive: true });
      targetCleanupListeners.push({ el, evt: "mouseenter", fn: onReach });
      targetCleanupListeners.push({ el, evt: "focusin", fn: onReach });

      const onClick = () => {
        markTargetReached(tid);
        if (typeof onInteract === "function") onInteract(tid, label);
      };
      el.addEventListener("click", onClick, { once: true });
      targetCleanupListeners.push({ el, evt: "click", fn: onClick });
    }

    if (glowingElements.length > 0) {
      glowingElements[0].scrollIntoView({ behavior: "auto", block: "nearest", inline: "nearest" });
      setPointerWatch(true);
      if (coachDock && !coachDock.classList.contains("hidden")) {
        positionCoachDockNoOverlap({ instant: instantDock, repositionArrows: true });
      } else {
        positionGlowTags();
      }
      announceLive(
        `Highlighted ${litLabels.join(", ")}${note ? `: ${note}` : ""}.`,
        "polite"
      );
    } else if (coachDock && !coachDock.classList.contains("hidden")) {
      positionCoachDockNoOverlap({ instant: instantDock, repositionArrows: false });
    }

    if (autoClearMs > 0) {
      glowClearTimer = setTimeout(() => clearSpotlight(), autoClearMs);
    }
    return litLabels;
  }

  // Optional drag-by-header on the Coach Dock (clamped cleanly; resets on next step!)
  if (coachHdr && coachDock) {
    coachHdr.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0 || ev.target.closest("button, a, input, select")) return;
      ev.preventDefault();
      const rect = coachDock.getBoundingClientRect();
      const offsetX = ev.clientX - rect.left;
      const offsetY = ev.clientY - rect.top;
      coachDock.classList.add("tut-dragging");
      userDraggedThisStep = true;

      const onMove = (moveEv) => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const w = coachDock.offsetWidth || rect.width;
        const h = coachDock.offsetHeight || rect.height;
        const nextL = Math.round(Math.max(8, Math.min(vw - w - 8, moveEv.clientX - offsetX)));
        const nextT = Math.round(Math.max(8, Math.min(vh - h - 8, moveEv.clientY - offsetY)));
        coachDock.style.left = `${nextL}px`;
        coachDock.style.top = `${nextT}px`;
        lastDockTargetRect = { left: nextL, top: nextT, right: nextL + w, bottom: nextT + h, width: w, height: h };
        if (lastGlowSpecs.length) positionGlowTags();
      };
      const onUp = () => {
        coachDock.classList.remove("tut-dragging");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    });
  }

  window.addEventListener("resize", () => {
    if (coachDock && !coachDock.classList.contains("hidden")) {
      positionCoachDockNoOverlap({ instant: true, repositionArrows: true });
    } else if (lastGlowSpecs.length) {
      positionGlowTags();
    }
  });
  window.addEventListener(
    "scroll",
    () => {
      if (lastGlowSpecs.length) positionGlowTags();
    },
    true
  );

  // -------------------------------------------------------------------------
  // Live Inference Runner (Graceful online live chat OR offline setup guide)
  // -------------------------------------------------------------------------

  async function runLiveInference(promptText) {
    let st = sdk.getState() || {};
    let backendLive = Boolean(
      st.adapter?.live || st.backend_live || st.backend?.live || st.health?.live
    );
    if (!backendLive) {
      try {
        st = (await sdk.refreshState()) || st;
        backendLive = Boolean(
          st.adapter?.live || st.backend_live || st.backend?.live || st.health?.live
        );
      } catch {}
    }
    if (!backendLive) {
      glowTargets(["studio.backend_status", "studio.chat.input"], {
        note: "Connect a live backend in Hardware Quick-Setup to run live inference",
      });
      return "Backend is currently offline — click the glowing Backend pill (Quick-Setup Wizard) to connect Helios/llama.cpp/Ollama, or click Next → to keep stepping through!";
    }
    const modelName = st.adapter?.model_id || st.adapter?.adapter || "live GPU backend";
    if (coachStatus) {
      coachStatus.textContent = `⚡ Streaming live inference on ${modelName} (64k output floor)…`;
    }
    if (typeof sendChatPrompt === "function") {
      glowTargets(["studio.chat.input", "studio.perf_meter", "studio.loop_oscilloscope"], {
        note: "Streaming live GPU inference!",
      });
      await sendChatPrompt(promptText);
      await sdk.refreshState();
      return `Live inference complete on ${modelName}! Check the chat response, Telemetry pill (TTFT / compose ms), and p_loop Oscilloscope.`;
    }
    const inp = document.getElementById("chat-input");
    if (inp) {
      inp.value = promptText;
      inp.focus();
      document.getElementById("btn-send-chat")?.click();
    }
    return "Sent live prompt to Studio chat!";
  }

  const catalog = createTutorialCatalog({
    ...deps,
    runLiveInference,
  });

  // -------------------------------------------------------------------------
  // Built-In UI Action Dispatcher (Helper Agent works WITH or WITHOUT WebMCP!)
  // -------------------------------------------------------------------------

  async function executeHelperActions(actions) {
    const performed = [];
    for (const act of Array.isArray(actions) ? actions : []) {
      if (!act || typeof act !== "object") continue;
      try {
        if (act.type === "glow" && Array.isArray(act.targets)) {
          const lit = glowTargets(act.targets, { note: act.note || "" });
          if (lit.length) performed.push(`✨ Glowed: ${lit.join(" · ")}`);
        } else if (act.type === "open_tab" && act.tab) {
          await ensureCodeIdeTab(act.tab);
          performed.push(`🗂 Opened tab: ${act.tab}`);
        } else if (act.type === "open_left_rail" && act.rail) {
          openLeftRail(act.rail);
          performed.push(`◀ Opened rail: ${act.rail}`);
        } else if (act.type === "open_a11y_drawer") {
          openA11yDrawer();
          performed.push("♿ Opened Accessibility Drawer");
        } else if (act.type === "open_setup_wizard") {
          voiceWizardCtrl?.openSetupWizard({ probePorts: true });
          performed.push("⚙ Opened Quick-Setup Wizard");
        } else if (act.type === "open_perf_popover") {
          if (typeof openPerfPopover === "function") openPerfPopover();
          else document.getElementById("perf-meter-btn")?.click();
          performed.push("⚡ Opened Telemetry Waterfall");
        } else if (act.type === "open_loop_popover") {
          if (typeof openLoopPopover === "function") openLoopPopover();
          else document.getElementById("loop-pill")?.click();
          performed.push("📈 Opened p_loop Oscilloscope");
        } else if (act.type === "open_tutorial_hub") {
          openTutorialHub();
          performed.push("🎓 Opened Tutorials Hub");
        } else if (act.type === "set_theme" && act.theme) {
          const sel = document.getElementById("theme-select");
          if (sel) {
            sel.value = act.theme;
            sel.dispatchEvent(new Event("change", { bubbles: true }));
            performed.push(`🎨 Switched theme: ${act.theme}`);
          }
        } else if (act.type === "set_context_mode" && act.mode) {
          await sdk.agent.setContextMode(act.mode);
          await sdk.refreshState();
          performed.push(`🔁 Mode: ${act.mode}`);
        } else if (act.type === "stage_scene" && act.scene) {
          await capturePriorSessionIfNeeded();
          const stRes = await sdk.tutorials.stage(act.scene);
          await sdk.refreshState();
          performed.push(`🐧 Staged: ${act.scene}`);
          if (stRes?.glow_targets?.length) {
            glowTargets(stRes.glow_targets, { note: stRes.headline || "" });
          }
        } else if (act.type === "start_tutorial" && act.tutorial_id) {
          await startTutorial(act.tutorial_id);
          performed.push(`🎓 Started tutorial: ${act.tutorial_id}`);
        }
      } catch (e) {
        performed.push(`⚠ ${act.type}: ${e?.message || e}`);
      }
    }
    if (performed.length) {
      userDraggedThisStep = false;
      scheduleDockSettle(90);
    }
    return performed;
  }

  function appendHelperMsg(role, htmlBody, extraActions = []) {
    if (!helperLog) return;
    const div = document.createElement("div");
    div.className = `tut-helper-msg ${role}`;
    div.innerHTML = htmlBody;
    if (extraActions.length) {
      const row = document.createElement("div");
      row.className = "tut-helper-actions-row";
      for (const btnSpec of extraActions) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `btn btn-xs ${btnSpec.accent ? "btn-accent" : ""}`;
        b.textContent = btnSpec.label;
        b.addEventListener("click", btnSpec.onClick);
        row.appendChild(b);
      }
      div.appendChild(row);
    }
    helperLog.appendChild(div);
    helperLog.scrollTop = helperLog.scrollHeight;
    scheduleDockSettle(60);
  }

  async function askHelperQuestion(question) {
    const q = String(question || "").trim();
    if (!q) return;
    // If Helper was opened standalone outside a tutorial, ensure Coach Dock is visible in helper-focused mode
    if (!activeTutorial && coachDock?.classList.contains("hidden")) {
      openStandaloneHelper();
    }
    helperBox?.classList.remove("hidden");
    appendHelperMsg("user", escHtml(q));
    if (helperInput) helperInput.value = "";
    if (helperBadge) helperBadge.textContent = "Thinking…";

    try {
      const res = await sdk.tutorials.askHelper(q, {
        tutorialContext: activeTutorial
          ? {
              tutorial_id: activeTutorial.id,
              tutorial_title: activeTutorial.title,
              step_index: activeStepIdx,
              step_title: activeTutorial.steps[activeStepIdx]?.title || "",
            }
          : { mode: "standalone_helper" },
        useLlm: true,
      });

      if (helperBadge) {
        helperBadge.textContent = res.llm_used
          ? `Live Agent · ${res.model_id || "LLM"}`
          : "Local KB + UI Bridge · Any Browser";
      }

      const actions = Array.isArray(res.actions) ? res.actions : [];
      const immediate = actions.filter((a) => a.type !== "send_chat_prompt");
      const chatActions = actions.filter((a) => a.type === "send_chat_prompt");
      const performed = await executeHelperActions(immediate);

      const extraBtns = [];
      for (const ca of chatActions) {
        extraBtns.push({
          label: "▶ Run Prompt in Live Chat",
          accent: true,
          onClick: async () => {
            await runLiveInference(ca.prompt);
          },
        });
      }
      const glowAct = immediate.find((a) => a.type === "glow");
      if (glowAct) {
        extraBtns.push({
          label: "✨ Re-Glow Widgets",
          onClick: () => glowTargets(glowAct.targets, { note: glowAct.note || "" }),
        });
      }

      const footerNote = performed.length
        ? `<div class="muted-label" style="margin-top:5px;">${escHtml(performed.join(" · "))}</div>`
        : "";
      appendHelperMsg("assistant", `${formatInlineMd(res.reply || "Ready to help!")}${footerNote}`, extraBtns);
      announceLive(res.reply || "Helper response ready.", "polite");
    } catch (e) {
      if (helperBadge) helperBadge.textContent = "Offline fallback";
      appendHelperMsg("assistant", `Helper error: ${escHtml(e?.message || e)}`);
    }
  }

  function openStandaloneHelper() {
    closeHubModal(false);
    closeCompleteModal(false);
    if (!coachDock) return;
    const wasHidden = coachDock.classList.contains("hidden");
    userDraggedThisStep = false;
    if (coachKicker) coachKicker.textContent = "🤖 KVLink Studio Helper Agent · Works in Any Browser";
    if (coachProgressFill) coachProgressFill.style.width = "100%";
    if (coachStepTitle) coachStepTitle.textContent = "Ask Me Anything About Studio — I Can Explain, Glow Widgets & Drive UI!";
    if (coachStepText) {
      coachStepText.textContent =
        "No Chrome WebMCP flag required. Ask about any control, tell me to make widgets glow, switch tabs, or stage the Penguin Mini-Tetris → Mini-Snake demo live!";
    }
    if (coachWhy) {
      coachWhy.textContent =
        "Powered by your live connected LLM + zero-VRAM Companion KB (`docs_kb`), with strictly allowlisted safe UI tools.";
    }
    coachPromptBox?.classList.add("hidden");
    if (coachStatus) coachStatus.textContent = "";
    if (btnCoachAction) btnCoachAction.textContent = "🎓 Browse 5 Penguin Tutorials";
    if (btnCoachBack) btnCoachBack.disabled = true;
    if (btnCoachNext) btnCoachNext.textContent = "Done / Close";
    helperBox?.classList.remove("hidden");
    coachDock.classList.remove("hidden");
    positionCoachDockNoOverlap({ instant: wasHidden, repositionArrows: true });
    helperInput?.focus();
    announceLive("Opened KVLink Studio Helper Agent.", "polite");
  }

  // -------------------------------------------------------------------------
  // Pre-Tutorial Snapshot & Clean Post-Tutorial Recovery Hub
  // -------------------------------------------------------------------------

  async function capturePriorSessionIfNeeded() {
    if (priorSession !== null) return priorSession;
    const st = sdk.getState() || {};
    const codingChk = document.getElementById("chk-coding-agent");
    // Clean up any stale prior-state auto-snapshots left from interrupted tutorial sessions
    const staleSnaps = (Array.isArray(st.snapshots) ? st.snapshots : []).filter(
      (s) => s && s.name === "__tutorial_prior_state__" && s.id
    );
    for (const stale of staleSnaps) {
      try {
        await sdk.snapshots.remove(stale.id);
      } catch {}
    }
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
    const activeBricksList = Array.isArray(st.activeBricks)
      ? st.activeBricks
      : Array.isArray(st.active_bricks)
        ? st.active_bricks
        : [];
    priorSession = {
      snapshotId,
      threadId: st.activeThreadId || st.active_thread_id || null,
      skinId: st.skinId || st.skin_id || "code_ide",
      tabId: activeRightTabId(),
      leftRail: activeLeftRailId(),
      contextMode: st.contextMode || st.context_mode || "kv_os",
      codingAgentChecked: Boolean(codingChk?.checked),
      brickCount: activeBricksList.length,
      workspaceName: st.workspace_name || "current workspace",
      capturedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };
    return priorSession;
  }

  async function cleanupPriorSnapshotOnly() {
    const snapId = priorSession?.snapshotId;
    priorSession = null;
    try {
      await sdk.tutorials.stage("clear");
    } catch {}
    if (snapId) {
      try {
        await sdk.snapshots.remove(snapId);
      } catch {}
    }
  }

  async function restorePriorSession() {
    clearSpotlight();
    const snap = priorSession;
    priorSession = null;
    try {
      await sdk.tutorials.stage("clear");
    } catch {}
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
      showBreadcrumb(`Restored your prior session (${snap.brickCount} brick(s), ${snap.tabId} tab, ephemeral tutorial bricks cleared).`);
      announceLive("Returned to your prior Studio session cleanly.", "polite");
    } catch (e) {
      showBreadcrumb(`Partially restored prior session: ${e?.message || e}`);
    }
  }

  async function startFreshSession() {
    clearSpotlight();
    await cleanupPriorSnapshotOnly();
    try {
      const st = sdk.getState() || {};
      const activeList = Array.isArray(st.activeBricks)
        ? st.activeBricks
        : Array.isArray(st.active_bricks)
          ? st.active_bricks
          : [];
      const nonT0Ids = activeList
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
        `${doneCount} of ${catalog.length} completed · Interactive Penguin-video walkthroughs with live inference, glowing widgets & built-in Helper Agent.`;
    }
    const priorNote = priorSession
      ? `<div class="tut-safety-banner"><strong>Prior Session Banked (${escHtml(priorSession.capturedAt)}):</strong> ${priorSession.brickCount} mounted brick(s) &amp; <code>${escHtml(priorSession.tabId)}</code> tab saved. Chain tutorials freely and return anytime!</div>`
      : `<div class="tut-safety-banner"><strong>Zero-Risk Interactive Sandbox:</strong> Tutorials stage ephemeral Penguin demo bricks in memory (<strong>0 files written to disk</strong>), auto-snapshot your session, and work with the built-in <strong>🤖 Helper Agent</strong> in any browser — no Chrome WebMCP flag needed.</div>`;

    const helperBanner = `
      <div class="tut-track-card" style="border-color: var(--accent);">
        <div class="tut-track-main">
          <div class="tut-track-hdr">
            <span class="tut-track-title">🤖 Ask the Built-In Studio Helper Agent</span>
            <span class="tut-track-live-pill">Works in Every Browser</span>
          </div>
          <p class="tut-track-desc">Ask about any widget, say <em>"make p_loop glow"</em>, <em>"open Coding A/B"</em>, or <em>"stage Mini-Tetris → Mini-Snake"</em> — explains live and lights up the UI directly.</p>
        </div>
        <div class="tut-track-actions">
          <button type="button" class="btn btn-sm btn-accent" id="btn-hub-open-helper">Ask Helper</button>
        </div>
      </div>
    `;

    const cards = catalog
      .map((t) => {
        const isDone = completed.has(t.id);
        return `
          <article class="tut-track-card">
            <div class="tut-track-main">
              <div class="tut-track-hdr">
                <span class="tut-track-title">${escHtml(t.title)}</span>
                <span class="tut-track-meta">${escHtml(t.duration)} · ${t.steps.length} steps</span>
                ${t.hasLiveInference ? '<span class="tut-track-live-pill">⚡ Live Inference</span>' : ""}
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

    hubBody.innerHTML = `${priorNote}${helperBanner}<div class="tut-track-grid">${cards}</div>`;
    hubBody.querySelector("#btn-hub-open-helper")?.addEventListener("click", () => openStandaloneHelper());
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
    announceLive("Opened Interactive Penguin Studio Tutorials picker.", "polite");
  }

  function renderCoachStep() {
    if (!activeTutorial || !coachDock) return;
    const wasHidden = coachDock.classList.contains("hidden");
    userDraggedThisStep = false;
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
    if (coachPromptBox && coachPromptText) {
      if (step.livePrompt) {
        coachPromptText.textContent = step.livePrompt;
        coachPromptBox.classList.remove("hidden");
      } else {
        coachPromptBox.classList.add("hidden");
      }
    }
    if (coachStatus) coachStatus.textContent = "";
    if (btnCoachAction) {
      btnCoachAction.textContent = step.actionLabel || "Do This Step";
      btnCoachAction.disabled = false;
    }
    if (btnCoachBack) btnCoachBack.disabled = activeStepIdx === 0;
    if (btnCoachNext) {
      btnCoachNext.textContent = activeStepIdx === total - 1 ? "Finish ✓" : "Next →";
    }

    // Reveal coach dock first so offsetWidth/offsetHeight are real for collision-free hopping!
    coachDock.classList.remove("hidden");

    const targets = step.targets || (step.target ? [step.target] : []);
    // If any target lives in the center chat pane and Arena / Coding A/B Cinema Mode is hiding it, exit Cinema Mode first!
    const needsCenterPane = targets.some((t) =>
      t === "studio.context_ribbon" ||
      t === "studio.context_mode" ||
      t === "studio.loop_oscilloscope" ||
      t === "studio.loop_profile" ||
      t.startsWith("studio.chat.") ||
      t.startsWith("studio.voice.")
    );
    if (needsCenterPane && document.body.classList.contains("arena-cinema-mode")) {
      document.body.classList.remove("arena-cinema-mode", "arena-fullscreen-mode");
      Promise.resolve(ensureCodeIdeTab?.("editor")).then(() => scheduleDockSettle(80)).catch(() => {});
    }
    if (targets.length) {
      glowTargets(targets, {
        note: step.title,
        instantDock: wasHidden,
        onInteract: (_tid, label) => {
          if (coachStatus) {
            coachStatus.textContent = `✓ Nice! You interacted with ${label} — click Next or run the step action when ready.`;
          }
          announceLive(`Detected interaction with ${label}.`, "polite");
        },
      });
    } else {
      positionCoachDockNoOverlap({ instant: wasHidden, repositionArrows: false });
    }

    scheduleDockSettle(70);
    announceLive(`Tutorial step ${activeStepIdx + 1} of ${total}: ${step.title}.`, "polite");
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
    lastDockTargetRect = null;
    userDraggedThisStep = false;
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
      ? `Restore your exact pre-tutorial session (${priorSession.brickCount} mounted brick(s), ${priorSession.tabId} tab, saved at ${priorSession.capturedAt}) & clear ephemeral tutorial bricks.`
      : "Return directly to your active Studio workspace and clear ephemeral tutorial bricks.";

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
    if (!activeTutorial) {
      openTutorialHub();
      return;
    }
    const step = activeTutorial.steps[activeStepIdx];
    if (!step?.perform) return;
    btnCoachAction.disabled = true;
    if (coachStatus) coachStatus.textContent = "Running step…";
    try {
      const msg = await step.perform();
      const suffix = activeStepIdx < activeTutorial.steps.length - 1 ? " Click Next → to continue!" : " Click Finish ✓ for recovery options!";
      if (coachStatus) coachStatus.textContent = `✓ ${msg || "Done!"}${suffix}`;
      scheduleDockSettle(60);
      announceLive(msg || "Step completed.", "polite");
      // Only shift focus to Next if the step didn't intentionally open a blocking dialog (e.g., A11y Drawer)
      const blockingOpen = ["#a11y-drawer-overlay", "#setup-wizard-overlay"].some((sel) => {
        const el = document.querySelector(sel);
        return el && !el.classList.contains("hidden");
      });
      if (!blockingOpen && btnCoachNext && !String(msg || "").includes("currently offline")) {
        btnCoachNext.focus();
      }
    } catch (e) {
      if (coachStatus) coachStatus.textContent = `Note: ${e?.message || e}`;
    } finally {
      btnCoachAction.disabled = false;
    }
  });

  // Seamless flow-back whenever Hardware Quick-Setup Wizard connects a live backend mid-tutorial
  window.addEventListener("kvlink:backend-connected", (ev) => {
    if (!activeTutorial || !coachDock || coachDock.classList.contains("hidden")) return;
    const d = ev?.detail || {};
    const step = activeTutorial.steps[activeStepIdx];
    if (coachStatus) {
      coachStatus.textContent = `✓ Connected live to ${d.adapter || "backend"} (${d.base_url || "live"}) — press "${step?.actionLabel || "Do This Step"}" to run live now!`;
    }
    if (step) {
      const targets = step.targets || (step.target ? [step.target] : []);
      if (targets.length) glowTargets(targets, { note: step.title });
    }
    scheduleDockSettle(60);
  });

  btnCoachBack?.addEventListener("click", () => {
    if (!activeTutorial || activeStepIdx <= 0) return;
    activeStepIdx -= 1;
    renderCoachStep();
  });

  btnCoachNext?.addEventListener("click", () => {
    if (!activeTutorial) {
      clearSpotlight();
      coachDock?.classList.add("hidden");
      return;
    }
    if (activeStepIdx < activeTutorial.steps.length - 1) {
      activeStepIdx += 1;
      renderCoachStep();
    } else {
      openCompletionHub({ finished: true });
    }
  });

  btnCoachExit?.addEventListener("click", () => {
    if (!activeTutorial) {
      clearSpotlight();
      coachDock?.classList.add("hidden");
      if (priorSession) openCompletionHub({ finished: false });
      return;
    }
    openCompletionHub({ finished: false });
  });

  btnCoachToggleHelper?.addEventListener("click", () => {
    if (!helperBox) return;
    helperBox.classList.toggle("hidden");
    const isOpen = !helperBox.classList.contains("hidden");
    btnCoachToggleHelper.setAttribute("aria-expanded", String(isOpen));
    scheduleDockSettle(60);
    if (isOpen) helperInput?.focus();
  });

  btnClearGlow?.addEventListener("click", () => {
    clearSpotlight();
    announceLive("Cleared widget glow highlights.", "polite");
  });

  helperForm?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    askHelperQuestion(helperInput?.value || "");
  });

  helperChips?.querySelectorAll("[data-helper-q]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-helper-q");
      if (q) askHelperQuestion(q);
    });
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
      if (ev.defaultPrevented) return;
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
  document.getElementById("btn-welcome-helper")?.addEventListener("click", () => {
    openStandaloneHelper();
  });

  const api = {
    openHub: openTutorialHub,
    openHelper: openStandaloneHelper,
    askHelper: askHelperQuestion,
    start: startTutorial,
    openCompletionHub,
    glow: glowTargets,
    clearGlow: clearSpotlight,
    executeActions: executeHelperActions,
    list: () =>
      catalog.map((t) => ({
        id: t.id,
        title: t.title,
        steps: t.steps.length,
        hasLiveInference: Boolean(t.hasLiveInference),
        completed: completed.has(t.id),
      })),
    getState: () => ({
      activeId: activeTutorial?.id || null,
      stepIndex: activeStepIdx,
      hasPriorSession: priorSession !== null,
      glowingCount: glowingElements.length,
      activeArrowCount: lastGlowSpecs.filter((s) => !reachedTargets.has(s.id)).length,
      reachedCount: reachedTargets.size,
      dockRect: lastDockTargetRect ? { ...lastDockTargetRect } : null,
      completed: [...completed],
    }),
  };
  window.KVLinkTutorials = api;
  return api;
}
