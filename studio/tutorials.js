/**
 * KVLink Studio — Dual-Mode Interactive + Watch-Me Yellow-Orb Tutorials,
 * Real-UI Auto-Advance Listeners, MiniMax-H3 p302 Narration, Multi-Widget
 * Glow Beacons & Built-In Browser-Agnostic UI Helper Agent (`tutorials.js`).
 *
 * Highlights:
 *  - Two Seamless Modes (Switchable Live Anytime!):
 *      1. Watch Me (Auto-Play): Hit ▶ Play, sit back, listen to real CSTR VCTK p302
 *         MiniMax-H3 narration, and watch the glowing yellow orb glide across Studio,
 *         ripple-click real buttons, type prompts, and run live GPU inference for you!
 *      2. Interactive (Your Turn): The yellow orb + glowing arrows guide you to each
 *         real Studio button (`Send ↵`, brick hot-swap card, real `✕` evict, `Swarm`,
 *         `Arena`, `p_loop`, `Coding A/B`, `♿`, `SR Pass`, `MCP`, `Helper`). Next →
 *         stays locked until you complete the step, and clicking the real UI control
 *         immediately triggers emerald feedback and advances automatically!
 *  - Zero Disk Pollution + Clean Pre-Tutorial Restore: Ephemeral tutorial bricks NEVER
 *    touch workspace files on disk, and exiting/finishing always offers the Recovery Hub
 *    (Try It Yourself / Return to Prior State / Another Tutorial / Load Project / Fresh).
 */

const COMPLETED_STORAGE_KEY = "kvlink-studio-tutorials-completed-v1";
const VOICE_PREF_STORAGE_KEY = "kvlink-studio-tutorial-voice-v1";
const VOICE_ASSET_BASE = "/assets/tutorial_vo";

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
  "studio.chat.send": "Click Send ↵",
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
  '#btn-tut-do-step': "Click to Load Demo Bricks",
  '[data-brick-id="tut:slot4_game"]': "Click Slot #4 to Hot-Swap → Mini-Snake",
  '[data-evict="tut:slot4_game"]': "Click ✕ to Evict to T4 Vault",
  '[data-brick-id="tut:pol_promo"]': "Click Slot #4 to Patch → FLASH50",
  '[data-evict="tut:pol_promo"]': "Click ✕ to Evict Promo",
  '#skin-tabbar [data-wb-tab="swarm"]': "Click Swarm Tab",
  '#skin-tabbar [data-wb-tab="arena"]': "Click Arena Tab",
  '#skin-tabbar [data-wb-tab="kv_inspector"]': "Click KV Inspector Tab",
  '#skin-tabbar [data-wb-tab="coding_ab"]': "Click ⚔ Coding A/B Tab",
  '.tut-helper-chip[data-helper-q*="p_loop"]': "Click ✨ Glow p_loop",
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

function parseBoolFlag(raw) {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim().toLowerCase();
  if (["0", "false", "no", "off", "mute", "muted"].includes(s)) return false;
  if (["1", "true", "yes", "on", "unmute", "unmuted"].includes(s)) return true;
  return null;
}

function loadInitialVoicePreference() {
  try {
    const qs = new URLSearchParams(window.location.search || "");
    for (const key of ["tutorial_audio", "audio", "mute_tutorial_audio"]) {
      if (!qs.has(key)) continue;
      const parsed = parseBoolFlag(qs.get(key));
      if (parsed !== null) {
        return { enabled: key === "mute_tutorial_audio" ? !parsed : parsed, source: "url" };
      }
    }
  } catch {}
  if (typeof window !== "undefined" && window.__STUDIO_TUTORIAL_AUDIO_EXPLICIT__ === true) {
    return { enabled: window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__ !== false, source: "cli" };
  }
  try {
    const raw = localStorage.getItem(VOICE_PREF_STORAGE_KEY);
    if (raw !== null) {
      return { enabled: raw !== "false", source: "saved" };
    }
  } catch {}
  const serverDefault =
    typeof window !== "undefined" && typeof window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__ === "boolean"
      ? window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__
      : true;
  return { enabled: serverDefault, source: "default" };
}

function saveVoiceEnabled(val) {
  try {
    localStorage.setItem(VOICE_PREF_STORAGE_KEY, val ? "true" : "false");
  } catch {}
}

function prefersReducedMotion() {
  if (document.documentElement.dataset.a11yMotion === "reduce") return true;
  try {
    return Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
  } catch {
    return false;
  }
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
    activeTab.getAttribute("data-wb-tab") ||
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

function resolveTargetEl(rawId) {
  const tid = String(rawId || "").trim();
  if (!tid) return null;
  if (tid.startsWith("#") || tid.startsWith("[") || tid.startsWith(".")) {
    try {
      return document.querySelector(tid);
    } catch {
      return null;
    }
  }
  const safe = typeof CSS !== "undefined" && typeof CSS.escape === "function" ? CSS.escape(tid) : tid.replace(/"/g, '\\"');
  return document.querySelector(`[data-target="${safe}"]`);
}

function createTutorialCatalog(deps) {
  const { sdk, ensureCodeIdeTab } = deps;

  const TETRIS_PROMPT =
    "Inspect the mounted tutorial files. Report ACTIVE_MODULE, BUG_FUNCTION, FIX_SUMMARY, echo the Front and Back canary codes verbatim, and write a 3-line pytest assertion for the bug.";
  const TETRIS_EVICT_PROMPT =
    "Inspect the mounted tutorial files right now. What is ACTIVE_MODULE in Slot #4 (write NOT MOUNTED if absent), and echo the Front and Back canary codes verbatim?";
  const POLICY_PROMPT =
    "In 3 short bullet lines, list the exact mounted values for: 1) Free Shipping & Return Window, 2) Active Promo Code & Discount (or NOT MOUNTED if absent), 3) Wholesale Discount Tiers.";
  const ISSUE1_PROMPT =
    "Diagnose the bug in tutorial/sympy_polys_rings.py (`as_expr_buggy`) in 2 sentences.";
  const ISSUE2_PROMPT =
    "Confirm the verified W0 fact from Issue #1 and diagnose the bug in tutorial/sympy_units_system.py in 2 sentences.";
  const SIGKV_PROMPT =
    "core_auth.py was hot-swapped to v2. Write the exact updated call to verify_session for billing_caller.py using the new signature from memory (do not use v1).";

  const hasBrick = (brickId) => {
    const st = sdk.getState() || {};
    const list = Array.isArray(st.activeBricks) ? st.activeBricks : [];
    return list.some((b) => b && b.id === brickId);
  };

  return [
    // =========================================================================
    // TRACK 1: Mini-Tetris <-> Mini-Snake Whole-Codebase Swap (6 Steps)
    // =========================================================================
    {
      id: "penguin_tetris_snake_swap",
      title: "1. 🐧 Penguin Demo: Mini-Tetris ↔ Mini-Snake Swap",
      duration: "~2 min",
      hasLiveInference: true,
      tagline:
        "Follow the yellow orb (or hit ▶ Watch Me) through the live Penguin swap: load 3 bricks behind T0, ask live, click Slot #4 to swap to Mini-Snake, then click ✕ to evict to RAM.",
      steps: [
        {
          id: "t1_s1",
          voiceId: "t1_s1",
          kind: "stage",
          title: "Mount the 3-Layer Stack (Slot #4 = Mini-Tetris)",
          actionHint: 'Click "🐧 Mount Mini-Tetris Stack" below to load the demo bricks.',
          primaryTarget: "#btn-tut-do-step",
          targets: ["#btn-tut-do-step"],
          body: "First, click Mount Mini-Tetris Stack to load three separate bricks behind T0: our review rules, Mini-Tetris in Slot #4, and the test harness — with zero files written to disk.",
          why: "Because each block compiles separately behind T0, changing or removing Slot #4 never collapses Front or Back.",
          actionLabel: "🐧 Mount Mini-Tetris Stack",
          performStage: async () => {
            openLeftRail("lenses");
            const res = await sdk.tutorials.stage("tetris_setup");
            await sdk.refreshState();
            return res.headline || "Mounted Front Rubric + Mini-Tetris + Back Harness!";
          },
        },
        {
          id: "t1_s2",
          voiceId: "t1_s2",
          kind: "chat_send",
          title: "Run Live Inference #1 — Catch the Mini-Tetris Bug",
          actionHint: 'Click the glowing "Send ↵" button (or press Enter in Chat) to ask the GPU live.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.perf_meter", "studio.loop_oscilloscope"],
          livePrompt: TETRIS_PROMPT,
          body: "The question is ready in the chat box. Click Send to run live inference and watch the model catch the counter-clockwise rotation bug in Mini-Tetris.",
          why: "Notice it also echoes RUBRIC_FRONT_V9 and HARNESS_BACK_V7 from the untouched Front & Back bricks.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:slot4_game")) {
              openLeftRail("lenses");
              await sdk.tutorials.stage("tetris_setup");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t1_s3",
          voiceId: "t1_s3",
          kind: "brick_swap",
          brickId: "tut:slot4_game",
          title: "Click Slot #4 in KV Bus to Hot-Swap → Longer Mini-Snake",
          actionHint: 'Click the glowing "Slot #4 · Mini-Tetris" card in the KV Bus rail to hot-swap it.',
          primaryTarget: '[data-brick-id="tut:slot4_game"]',
          targets: ['[data-brick-id="tut:slot4_game"]'],
          body: "Now click the glowing Slot #4 card in the KV Bus rail to hot-swap Mini-Tetris out for a completely different, longer Mini-Snake engine.",
          why: "Only Slot #4 re-indexes while Back shifts cleanly in place — leaving zero Mini-Tetris cross-attention bleed.",
          onEnter: async () => {
            openLeftRail("lenses");
            if (!hasBrick("tut:slot4_game")) {
              await sdk.tutorials.stage("tetris_setup");
              await sdk.refreshState();
            }
          },
          performSwap: async () => {
            await ensureCodeIdeTab("kv_inspector");
            const res = await sdk.tutorials.stage("tetris_to_snake_swap");
            await sdk.refreshState();
            openLeftRail("lenses");
            return res.headline || "Hot-swapped Slot #4 → longer Mini-Snake!";
          },
        },
        {
          id: "t1_s4",
          voiceId: "t1_s4",
          kind: "chat_send",
          title: "Run Live Inference #2 — Same Question, Zero Tetris Left!",
          actionHint: 'Click the glowing "Send ↵" button to ask the exact same question again.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.perf_meter", "studio.context_ribbon"],
          livePrompt: TETRIS_PROMPT,
          body: "Click Send to ask the exact same question. Only Slot #4 re-indexed, and the model diagnoses SnakeEngine.step() with zero leftover Tetris details.",
          why: "Front & Back stayed cached at 0 ms re-prefill — check the live Telemetry pill.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:slot4_game")) {
              await sdk.tutorials.stage("tetris_setup");
              await sdk.tutorials.stage("tetris_to_snake_swap");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t1_s5",
          voiceId: "t1_s5",
          kind: "brick_evict",
          brickId: "tut:slot4_game",
          title: "Click ✕ on Slot #4 to Evict Mini-Snake to T4 Vault",
          actionHint: 'Click the small glowing "✕" button on Slot #4 · Mini-Snake in the KV Bus rail.',
          primaryTarget: '[data-evict="tut:slot4_game"]',
          targets: ['[data-evict="tut:slot4_game"]'],
          body: "Now click the small X button right on Slot #4 in the KV Bus rail to evict Mini-Snake down to host RAM in T4 Vault (0 GPU tokens).",
          why: "That's non-destructive compaction: park finished code verbatim in RAM and recall it later with 0 prefill.",
          onEnter: async () => {
            openLeftRail("lenses");
            if (!hasBrick("tut:slot4_game")) {
              await sdk.tutorials.stage("tetris_setup");
              await sdk.tutorials.stage("tetris_to_snake_swap");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t1_s6",
          voiceId: "t1_s6",
          kind: "chat_send",
          title: "Run Live Inference #3 — Confirm NOT MOUNTED",
          actionHint: 'Click the glowing "Send ↵" button to verify Slot #4 is cleanly gone.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.context_ribbon"],
          livePrompt: TETRIS_EVICT_PROMPT,
          body: "Click Send one more time. Slot #4 now reports NOT MOUNTED, while your Front rules and Back harness stayed word-for-word in memory.",
          why: "When finished, you can replay in Interactive Mode or hop straight back to your original workspace.",
        },
      ],
    },

    // =========================================================================
    // TRACK 2: Store Policy Hot-Swap (SPRING20 -> FLASH50 -> Evict, 6 Steps)
    // =========================================================================
    {
      id: "penguin_store_policy_surgery",
      title: "2. 🐧 Penguin Demo: Store Policy Hot-Swap (SPRING20 → FLASH50)",
      duration: "~2 min",
      hasLiveInference: true,
      tagline:
        "Plain-English walkthrough: mount $50 Shipping + SPRING20 + Wholesale, click Send, click Slot #4 to patch to FLASH50, then click ✕ to evict.",
      steps: [
        {
          id: "t2_s1",
          voiceId: "t2_s1",
          kind: "stage",
          title: "Mount the 3 Store Policy Docs (SPRING20)",
          actionHint: 'Click "🐧 Mount Policy Stack" below to load the three policy bricks.',
          primaryTarget: "#btn-tut-do-step",
          targets: ["#btn-tut-do-step"],
          body: "Let's load three plain-English policy docs behind T0: $50 free shipping, SPRING20 promo in Slot #4, and wholesale tiers.",
          why: "Each policy document sits as its own independent KV brick on the GPU bus.",
          actionLabel: "🐧 Mount Policy Stack",
          performStage: async () => {
            openLeftRail("lenses");
            const res = await sdk.tutorials.stage("policy_setup");
            await sdk.refreshState();
            return res.headline || "Mounted Shipping + SPRING20 + Wholesale bricks!";
          },
        },
        {
          id: "t2_s2",
          voiceId: "t2_s2",
          kind: "chat_send",
          title: "Baseline Live Query (SPRING20 = 20% Off)",
          actionHint: 'Click the glowing "Send ↵" button to check the baseline store policies.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.perf_meter"],
          livePrompt: POLICY_PROMPT,
          body: "Click Send to check the baseline answer. You should see $50 free shipping, SPRING20 for 20% off, and wholesale tiers.",
          why: "Baseline established — watch what happens next when we patch only Slot #4.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:pol_promo")) {
              openLeftRail("lenses");
              await sdk.tutorials.stage("policy_setup");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t2_s3",
          voiceId: "t2_s3",
          kind: "brick_swap",
          brickId: "tut:pol_promo",
          title: "Click Slot #4 to Hot-Patch SPRING20 → FLASH50",
          actionHint: 'Click the glowing "Slot #4 · SPRING20" card in the KV Bus rail to patch it.',
          primaryTarget: '[data-brick-id="tut:pol_promo"]',
          targets: ['[data-brick-id="tut:pol_promo"]'],
          body: "Now click the glowing SPRING20 card in the KV Bus rail to hot-patch Slot #4 to FLASH50 for 50% off.",
          why: "Shipping and Wholesale stay untouched at 0 ms re-prefill.",
          onEnter: async () => {
            openLeftRail("lenses");
            if (!hasBrick("tut:pol_promo")) {
              await sdk.tutorials.stage("policy_setup");
              await sdk.refreshState();
            }
          },
          performSwap: async () => {
            const res = await sdk.tutorials.stage("policy_swap_flash50");
            await sdk.refreshState();
            openLeftRail("lenses");
            return res.headline || "Patched Slot #4 → FLASH50 (50% off)!";
          },
        },
        {
          id: "t2_s4",
          voiceId: "t2_s4",
          kind: "chat_send",
          title: "Re-Query Live — FLASH50 Active, Zero SPRING20",
          actionHint: 'Click the glowing "Send ↵" button with the exact same question.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.perf_meter"],
          livePrompt: POLICY_PROMPT,
          body: "Click Send with the exact same question. FLASH50 appears right away, SPRING20 is gone, and Shipping and Wholesale never recomputed.",
          why: "Zero stale promo values leak into the answer.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:pol_promo")) {
              await sdk.tutorials.stage("policy_setup");
              await sdk.tutorials.stage("policy_swap_flash50");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t2_s5",
          voiceId: "t2_s5",
          kind: "brick_evict",
          brickId: "tut:pol_promo",
          title: "Click ✕ on Slot #4 to Evict Promo to T4 Vault",
          actionHint: 'Click the glowing "✕" button on Slot #4 · FLASH50 in the KV Bus rail.',
          primaryTarget: '[data-evict="tut:pol_promo"]',
          targets: ['[data-evict="tut:pol_promo"]'],
          body: "Click the X button on Slot #4 in the KV Bus rail to move the promo card down to T4 Vault, using zero GPU tokens.",
          why: "Evicted bricks sit ready in T4 Vault for instant zero-prefill recall.",
          onEnter: async () => {
            openLeftRail("lenses");
            if (!hasBrick("tut:pol_promo")) {
              await sdk.tutorials.stage("policy_setup");
              await sdk.tutorials.stage("policy_swap_flash50");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t2_s6",
          voiceId: "t2_s6",
          kind: "chat_send",
          title: "Verify Promo Is NOT MOUNTED Live",
          actionHint: 'Click the glowing "Send ↵" button to confirm promo removal.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.context_ribbon"],
          livePrompt: POLICY_PROMPT,
          body: "Click Send to verify. The promo reads NOT MOUNTED, while your Shipping and Wholesale policies stay intact verbatim.",
          why: "Done — pick Return to Prior State in the Recovery Hub to jump right back to your repo.",
        },
      ],
    },

    // =========================================================================
    // TRACK 3: Flagship 8-Agent Swarm & 3-Issue Virtual-Memory Paging (5 Steps)
    // =========================================================================
    {
      id: "penguin_flagship_swarm_paging",
      title: "3. 🐧 Penguin Flagship: 8-Agent Blast Radius & 3-Issue Paging",
      duration: "~2 min",
      hasLiveInference: true,
      tagline:
        "Experience the Flagship demo: mount Issue #1, park it in T4 Vault + W0 Working Memory, then click the real Swarm and Arena tabs.",
      steps: [
        {
          id: "t3_s1",
          voiceId: "t3_s1",
          kind: "stage",
          title: "Mount SymPy Issue #1 onto the Active Bus",
          actionHint: 'Click "🐧 Mount Issue #1" below to load sympy/polys.',
          primaryTarget: "#btn-tut-do-step",
          targets: ["#btn-tut-do-step"],
          body: "Let's mount SymPy Issue #1 onto the active bus so we can see how virtual-memory paging prevents context bloat across tasks.",
          why: "Watch the active token count in the glowing Slot Ribbon before we page Issue #1 out.",
          actionLabel: "🐧 Mount Issue #1",
          performStage: async () => {
            openLeftRail("lenses");
            const res = await sdk.tutorials.stage("paging_issue1");
            await sdk.refreshState();
            return res.headline || "Mounted SymPy Issue #1!";
          },
        },
        {
          id: "t3_s2",
          voiceId: "t3_s2",
          kind: "chat_send",
          title: "Diagnose Issue #1 Live",
          actionHint: 'Click the glowing "Send ↵" button to diagnose Issue #1.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.context_ribbon"],
          livePrompt: ISSUE1_PROMPT,
          body: "Click Send to diagnose Issue #1 live while watching your active token count in the slot ribbon above.",
          why: "In append-only chats, these completed files stay piled in VRAM forever.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:issue1_polys")) {
              openLeftRail("lenses");
              await sdk.tutorials.stage("paging_issue1");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t3_s3",
          voiceId: "t3_s3",
          kind: "stage",
          title: "Offload Issue #1 to T4 Vault, Pin W0 & Mount Issue #2",
          actionHint: 'Click "📦 Offload & Mount Issue #2" below to page Issue #1 out cleanly.',
          primaryTarget: "#btn-tut-do-step",
          targets: ["#btn-tut-do-step"],
          body: "Now click Offload and Mount Issue #2. Issue #1 parks verbatim in T4 Vault (0 GPU tok), the verified fix pins to W0 Working Memory, and Issue #2 mounts cleanly.",
          why: "This pattern cuts active attention up to 81% without lossy /compact summaries.",
          actionLabel: "📦 Offload & Mount Issue #2",
          performStage: async () => {
            openLeftRail("lenses");
            const res = await sdk.tutorials.stage("paging_issue2_offload");
            await sdk.refreshState();
            return res.headline || "Offloaded Issue #1, pinned W0 fact, and mounted Issue #2!";
          },
        },
        {
          id: "t3_s4",
          voiceId: "t3_s4",
          kind: "wb_tab",
          tabId: "swarm",
          title: "Click the Real Swarm Tab (8-Agent Blast Radius)",
          actionHint: 'Click the glowing "🐝 Swarm" tab in the right workbench tab bar.',
          primaryTarget: '#skin-tabbar [data-wb-tab="swarm"]',
          targets: ['#skin-tabbar [data-wb-tab="swarm"]'],
          body: "Click the glowing Swarm tab on the right to inspect the 8-agent blast radius (26× less recompute) and shared-VRAM thread forking.",
          why: "Editing 1 shared file recomputes 426k tokens under prefix caching vs 16.4k tokens with KVLink.",
          onEnter: async () => {
            await ensureCodeIdeTab("editor");
          },
        },
        {
          id: "t3_s5",
          voiceId: "t3_s5",
          kind: "wb_tab",
          tabId: "arena",
          title: "Click the Real Arena / Flight Recorder Tab",
          actionHint: 'Click the glowing "🎬 Arena" tab in the right workbench tab bar.',
          primaryTarget: '#skin-tabbar [data-wb-tab="arena"]',
          targets: ['#skin-tabbar [data-wb-tab="arena"]'],
          body: "Finally, click the glowing Arena tab to scrub the full flight recorder timeline and NVMe cold-load waterfall.",
          why: "Cold compiled bricks reload straight off NVMe as fast as your SSD can read.",
        },
      ],
    },

    // =========================================================================
    // TRACK 4: Live SIGKV Hot-Swap, p_loop & Coding A/B (4 Steps)
    // =========================================================================
    {
      id: "sigkv_hotswap_and_coding_ab",
      title: "4. 🔀 Live SIGKV Hot-Swap, p_loop & ⚔ Coding A/B",
      duration: "~2 min",
      hasLiveInference: true,
      tagline:
        "Stage core_auth.py v1 → v2 via A3_new_notice_sig, ask live, click the real p_loop Oscilloscope, and open ⚔ Coding A/B.",
      steps: [
        {
          id: "t4_s1",
          voiceId: "t4_s1",
          kind: "stage",
          title: "Stage core_auth.py v1 → v2 (A3_new_notice_sig)",
          actionHint: 'Click "🔀 Stage v2 Hot-Swap" below to apply the declarative v2 notice.',
          primaryTarget: "#btn-tut-do-step",
          targets: ["#btn-tut-do-step"],
          body: "Click Stage Version 2 Hot-Swap to replace core_auth.py mid-session using our declarative signature notice instead of noisy tag injection.",
          why: "Under the Locked 3-Regime Router, deep reads get the exact AST signature with zero GDN ghosting.",
          actionLabel: "🔀 Stage v2 Hot-Swap",
          performStage: async () => {
            openLeftRail("lenses");
            await sdk.tutorials.stage("sigkv_v1");
            const res = await sdk.tutorials.stage("sigkv_v2_a3_notice");
            await sdk.refreshState();
            return res.headline || "Applied SIGKV v1 → v2 hot-swap with A3_new_notice_sig!";
          },
        },
        {
          id: "t4_s2",
          voiceId: "t4_s2",
          kind: "chat_send",
          title: "Ask Live — Verify Immediate v2 Signature Adoption",
          actionHint: 'Click the glowing "Send ↵" button to test the hot-swapped v2 signature live.',
          primaryTarget: "studio.chat.send",
          targets: ["studio.chat.send"],
          streamTargets: ["studio.sigkv_pill"],
          livePrompt: SIGKV_PROMPT,
          body: "Click Send to ask the billing caller to update its call site. Watch the model adopt the version 2 signature right away.",
          why: "No stale v1 arguments — verified directly from live VRAM + W0 notice.",
          ensurePrereq: async () => {
            if (!hasBrick("tut:sigkv_auth")) {
              await sdk.tutorials.stage("sigkv_v1");
              await sdk.tutorials.stage("sigkv_v2_a3_notice");
              await sdk.refreshState();
            }
          },
        },
        {
          id: "t4_s3",
          voiceId: "t4_s3",
          kind: "click_el",
          clickSelector: "#loop-pill",
          title: "Click the Live p_loop Oscilloscope Pill",
          actionHint: 'Click the glowing "p_loop" pill near the chat composer to inspect live telemetry.',
          primaryTarget: "studio.loop_oscilloscope",
          targets: ["studio.loop_oscilloscope"],
          body: "Now click the glowing p_loop oscilloscope pill to inspect real-time overthinking detection, alongside the [KV-OS | Legacy] toggle and DPO slider.",
          why: "The 5.25 KiB loop sensor hot-swaps per language in <50 µs and DPO adjusts with 0 brick invalidation.",
          postCompleteHoldMs: 1400,
        },
        {
          id: "t4_s4",
          voiceId: "t4_s4",
          kind: "wb_tab",
          tabId: "coding_ab",
          title: "Click the Real ⚔ Coding A/B Tab",
          actionHint: 'Click the glowing "⚔ Coding A/B" tab in the right workbench tab bar.',
          primaryTarget: '#skin-tabbar [data-wb-tab="coding_ab"]',
          targets: ['#skin-tabbar [data-wb-tab="coding_ab"]'],
          body: "Click the glowing Coding A/B tab on the right to pit KV-OS directly against a standard linear coding agent (or real pi --mode rpc) across two project folders.",
          why: "Dogfood your own repos side-by-side at the same hard 64k output floor.",
          onEnter: async () => {
            await ensureCodeIdeTab("editor");
          },
        },
      ],
    },

    // =========================================================================
    // TRACK 5: Accessibility, Voice, Companion KB & Built-In Helper (4 Steps)
    // =========================================================================
    {
      id: "a11y_voice_kb_and_helper",
      title: "5. ♿ Accessibility, Voice, Companion KB & Built-In Helper",
      duration: "~2 min",
      hasLiveInference: false,
      tagline:
        "Click the real ♿ Drawer, SR Pass, MCP rail, and Built-In Helper Agent — zero-violation WCAG 2.2 AA/AAA across all 7 themes.",
      steps: [
        {
          id: "t5_s1",
          voiceId: "t5_s1",
          kind: "a11y_drawer",
          title: "Click the ♿ Accessibility & Themes Button",
          actionHint: 'Click the glowing "♿" button in the top bar (then close it with Done or Esc when ready).',
          primaryTarget: "studio.a11y_drawer",
          targets: ["studio.a11y_drawer"],
          body: "Click the glowing accessibility button in the top bar to explore 7 WCAG-compliant themes, colorblind patterns, reading fonts, and motion controls.",
          why: "All 7 themes (including Archmage Dark & AAA High Contrast) pass strict 0-violation WCAG 2.2 AA checks.",
        },
        {
          id: "t5_s2",
          voiceId: "t5_s2",
          kind: "click_el",
          clickSelector: "#btn-voice-sr-mode",
          title: "Inspect Screen-Reader Pass-Through & Push-to-Talk",
          actionHint: 'Click the glowing "SR Pass" button near the chat composer to test it.',
          primaryTarget: "studio.voice.sr_passthrough",
          targets: ["studio.voice.sr_passthrough"],
          body: "Click the SR Pass button near the chat box. Screen-Reader Pass-Through stays ON by default so Studio never talks over Orca, NVDA, JAWS, or VoiceOver.",
          why: "Push-to-Talk (Alt+V) keeps your mic OFF by default and writes editable drafts locally.",
        },
        {
          id: "t5_s3",
          voiceId: "t5_s3",
          kind: "left_rail",
          railId: "tools",
          title: "Click the Real MCP & Companion KB Rail Tab",
          actionHint: 'Click the glowing "MCP" tab in the left rail to open the Companion KB.',
          primaryTarget: "studio.rail.tools",
          targets: ["studio.rail.tools"],
          body: "Now click the MCP tab on the left rail to search the zero-VRAM Companion Knowledge Base or pin the docs brick.",
          why: "Companion KB answers docs queries with 0 B SSD wear and exposes WebMCP/MCP tools cleanly.",
          onEnter: async () => {
            if (activeLeftRailId() === "tools") openLeftRail("files");
          },
        },
        {
          id: "t5_s4",
          voiceId: "t5_s4",
          kind: "helper_chip",
          title: "Ask the Built-In Studio Helper Agent",
          actionHint: 'Click the glowing "✨ Glow p_loop" chip inside the Helper panel right here.',
          primaryTarget: '.tut-helper-chip[data-helper-q*="p_loop"]',
          targets: ['.tut-helper-chip[data-helper-q*="p_loop"]'],
          body: "Finally, click the glowing Ask Helper chip right here in the coach box. The built-in Helper lights up widgets and answers questions in any browser.",
          why: "Works in Firefox, Safari, and Chrome — no WebMCP experimental flag required.",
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
  let priorSession = null;
  let activeTutorial = null;
  let activeStepIdx = 0;
  let lastFinishedTrackId = null;
  let lastFinishedMode = "interactive";

  let tutorialMode = "interactive"; // "interactive" | "autoplay"
  let autoPlayRunning = false;
  let autoPlayRunId = 0;
  let stepRunId = 0;
  let stepDone = false;
  let stepAdvanceTimer = null;
  let stepCleanupFns = [];

  const initialVoicePref = loadInitialVoicePreference();
  let voiceEnabled = initialVoicePref.enabled;
  let voiceLaunchSource = initialVoicePref.source; // "url" | "cli" | "saved" | "default"
  let voiceAudio = null;
  let voiceToken = 0;
  let voicePlaying = false;
  let voicePaused = false;
  let currentVoiceId = null;
  let voiceSafetyTimer = null;
  let voiceResolveFn = null;
  const voiceBlobCache = new Map();

  let glowingElements = [];
  let targetCleanupListeners = [];
  let reachedTargets = new Set();
  let pointerWatchActive = false;
  let lastPointerX = -9999;
  let lastPointerY = -9999;
  let lastTriggerEl = null;
  let lastGlowSpecs = [];
  let glowClearTimer = null;
  let dockSettleTimer = null;
  let userDraggedThisStep = false;
  let lastDockTargetRect = null;
  let orbVisible = false;
  let orbEvaded = false;
  let orbTargetSelector = null;

  const glowLayer = document.getElementById("tutorial-glow-layer");
  const orbLayer = document.getElementById("tutorial-orb-layer");
  const yellowOrb = document.getElementById("tut-yellow-orb");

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
  const modePill = document.getElementById("tut-mode-pill");
  const btnAutoPlay = document.getElementById("btn-tut-autoplay");
  const btnVoicePlayPause = document.getElementById("btn-tut-voice-playpause");
  const btnVoice = document.getElementById("btn-tut-voice");
  const coachProgressFill = document.getElementById("tut-coach-progress-fill");
  const coachStepTitle = document.getElementById("tut-coach-step-title");
  const coachActionPill = document.getElementById("tut-coach-action-pill");
  const coachStepText = document.getElementById("tut-coach-step-text");
  const coachWhy = document.getElementById("tut-coach-why");
  const coachPromptBox = document.getElementById("tut-coach-prompt-box");
  const coachPromptText = document.getElementById("tut-coach-prompt-text");
  const coachStatus = document.getElementById("tut-coach-status");
  const btnCoachAction = document.getElementById("btn-tut-do-step");
  const btnCoachBack = document.getElementById("btn-tut-back");
  const btnCoachSkip = document.getElementById("btn-tut-skip");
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
  // MiniMax-H3 CSTR VCTK p302 Voiceover Audio Player (Blob-Preloaded + Play/Pause)
  // -------------------------------------------------------------------------

  function syncVoiceButtonUi() {
    if (btnVoice) {
      btnVoice.textContent = voiceEnabled ? "🔊" : "🔇";
      btnVoice.setAttribute("aria-pressed", String(voiceEnabled));
      btnVoice.title = voiceEnabled
        ? "Voice narration ON (MiniMax-H3 p302 · 48 kHz) — click to mute"
        : "Voice narration MUTED — click to unmute";
    }
    if (btnVoicePlayPause) {
      if (voicePlaying) {
        btnVoicePlayPause.textContent = "⏸ Voice";
        btnVoicePlayPause.setAttribute("aria-pressed", "true");
        btnVoicePlayPause.title = "Pause current tutorial voice clip";
      } else if (voicePaused) {
        btnVoicePlayPause.textContent = "▶ Voice";
        btnVoicePlayPause.setAttribute("aria-pressed", "false");
        btnVoicePlayPause.title = "Resume paused tutorial voice clip";
      } else {
        btnVoicePlayPause.textContent = "▶ Voice";
        btnVoicePlayPause.setAttribute("aria-pressed", "false");
        btnVoicePlayPause.title = voiceEnabled
          ? "Replay current step voice narration"
          : "Unmute & play current step voice narration";
      }
    }
    const hubChk = document.getElementById("tut-hub-voice-chk");
    if (hubChk && hubChk.checked !== voiceEnabled) hubChk.checked = voiceEnabled;
    const hubState = document.getElementById("tut-hub-voice-state");
    if (hubState) {
      hubState.textContent = voiceEnabled
        ? voiceLaunchSource === "cli" || voiceLaunchSource === "url"
          ? "ON (launch flag)"
          : "ON at launch"
        : voiceLaunchSource === "cli" || voiceLaunchSource === "url"
          ? "Muted (launch flag)"
          : "Muted at launch";
      hubState.classList.toggle("is-on", voiceEnabled);
    }
  }
  syncVoiceButtonUi();

  async function resolveVoiceBlobUrl(voiceId) {
    const directUrl = `${VOICE_ASSET_BASE}/${encodeURIComponent(voiceId)}.mp3`;
    if (voiceBlobCache.has(voiceId)) return voiceBlobCache.get(voiceId);
    try {
      const resp = await fetch(directUrl, { cache: "force-cache" });
      if (!resp.ok) return directUrl;
      const blob = await resp.blob();
      if (!blob || blob.size < 256) return directUrl;
      const objUrl = URL.createObjectURL(blob);
      voiceBlobCache.set(voiceId, objUrl);
      return objUrl;
    } catch {
      return directUrl;
    }
  }

  function settlePendingVoice(info) {
    if (voiceSafetyTimer) {
      clearTimeout(voiceSafetyTimer);
      voiceSafetyTimer = null;
    }
    const fn = voiceResolveFn;
    voiceResolveFn = null;
    voicePlaying = false;
    voicePaused = false;
    if (voiceAudio) {
      voiceAudio.onended = null;
      voiceAudio.onerror = null;
    }
    syncVoiceButtonUi();
    if (typeof fn === "function") fn(info);
  }

  function stopVoice() {
    voiceToken += 1;
    currentVoiceId = null;
    if (voiceAudio) {
      try {
        voiceAudio.pause();
        voiceAudio.currentTime = 0;
        voiceAudio.removeAttribute("src");
        voiceAudio.load?.();
      } catch {}
    }
    settlePendingVoice({ played: false, reason: "stopped" });
  }

  function pauseVoice() {
    if (!voiceAudio || !voicePlaying) return false;
    try {
      voiceAudio.pause();
    } catch {}
    voicePlaying = false;
    voicePaused = true;
    if (voiceSafetyTimer) {
      clearTimeout(voiceSafetyTimer);
      voiceSafetyTimer = null;
    }
    syncVoiceButtonUi();
    announceLive("Paused tutorial voice narration.", "polite");
    return true;
  }

  async function resumeOrReplayVoice() {
    if (voiceAudio && voicePaused && currentVoiceId) {
      voicePaused = false;
      voicePlaying = true;
      syncVoiceButtonUi();
      const myTok = voiceToken;
      if (voiceSafetyTimer) clearTimeout(voiceSafetyTimer);
      voiceSafetyTimer = setTimeout(() => {
        if (myTok === voiceToken) settlePendingVoice({ played: false, reason: "timeout" });
      }, 22000);
      try {
        await voiceAudio.play();
        announceLive("Resumed tutorial voice narration.", "polite");
        return true;
      } catch {
        settlePendingVoice({ played: false, reason: "resume_failed" });
        return false;
      }
    }
    const step = activeTutorial?.steps?.[activeStepIdx];
    const targetVoiceId = currentVoiceId || step?.voiceId;
    if (!targetVoiceId) return false;
    if (!voiceEnabled) {
      setVoiceEnabled(true, { autoPlayCurrent: false });
    }
    playVoiceClip(targetVoiceId).catch(() => {});
    announceLive("Playing tutorial voice narration.", "polite");
    return true;
  }

  function toggleVoicePlayPause() {
    if (voicePlaying) {
      pauseVoice();
      return "paused";
    }
    resumeOrReplayVoice().catch(() => {});
    return "playing";
  }

  function setVoiceEnabled(val, { autoPlayCurrent = true } = {}) {
    voiceEnabled = Boolean(val);
    voiceLaunchSource = "saved";
    saveVoiceEnabled(voiceEnabled);
    syncVoiceButtonUi();
    if (!voiceEnabled) {
      stopVoice();
    } else if (autoPlayCurrent && activeTutorial) {
      const step = activeTutorial.steps[activeStepIdx];
      if (step?.voiceId) playVoiceClip(step.voiceId).catch(() => {});
    }
    return voiceEnabled;
  }

  function playVoiceClip(voiceId) {
    stopVoice();
    if (!voiceEnabled || !voiceId) return Promise.resolve({ played: false, reason: "muted" });
    const myTok = voiceToken;
    currentVoiceId = voiceId;
    return new Promise((resolve) => {
      voiceResolveFn = resolve;
      (async () => {
        const audioUrl = await resolveVoiceBlobUrl(voiceId);
        if (myTok !== voiceToken) {
          settlePendingVoice({ played: false, reason: "cancelled" });
          return;
        }
        if (!voiceAudio) {
          voiceAudio = new Audio();
          voiceAudio.preload = "auto";
        }
        voiceSafetyTimer = setTimeout(() => {
          if (myTok === voiceToken) settlePendingVoice({ played: false, reason: "timeout" });
        }, 22000);
        voiceAudio.onended = () => {
          if (myTok === voiceToken) settlePendingVoice({ played: true });
        };
        voiceAudio.onerror = () => {
          if (myTok === voiceToken) settlePendingVoice({ played: false, reason: "missing_or_error" });
        };
        voiceAudio.src = audioUrl;
        voicePlaying = true;
        voicePaused = false;
        syncVoiceButtonUi();
        try {
          const p = voiceAudio.play();
          if (p && typeof p.catch === "function") {
            p.catch(() => {
              if (myTok === voiceToken) settlePendingVoice({ played: false, reason: "autoplay_blocked" });
            });
          }
        } catch {
          if (myTok === voiceToken) settlePendingVoice({ played: false, reason: "play_throw" });
        }
      })();
    });
  }

  function syncModeUi() {
    if (modePill) {
      if (autoPlayRunning) {
        modePill.textContent = "▶ Watch Me";
        modePill.classList.add("is-autoplay");
      } else {
        modePill.textContent = "🖱 Interactive";
        modePill.classList.remove("is-autoplay");
      }
    }
    if (btnAutoPlay) {
      btnAutoPlay.textContent = autoPlayRunning ? "⏸ Auto" : "▶ Auto";
      btnAutoPlay.setAttribute("aria-pressed", String(autoPlayRunning));
      btnAutoPlay.title = autoPlayRunning
        ? "Pause Watch Me auto-play and switch to Interactive mode"
        : "Start Watch Me auto-play — let the glowing yellow orb pilot Studio for you";
    }
    syncVoiceButtonUi();
  }

  // -------------------------------------------------------------------------
  // Glowing Yellow Orb Controller (Guides Interactive Mode + Pilots Watch Me)
  // -------------------------------------------------------------------------

  function sleepMs(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  function visibleRect(el) {
    if (!el || !document.contains(el)) return null;
    if (el.classList?.contains("hidden")) return null;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height };
  }

  function computeOrbAnchor(el) {
    const r = visibleRect(el);
    if (!r) return null;
    // For tall textareas (chat input), perch near upper-right interior so typed text stays readable
    if (el.tagName === "TEXTAREA" || r.height > 80) {
      return {
        x: Math.round(Math.min(r.right - 22, r.left + Math.min(r.width * 0.85, 280))),
        y: Math.round(r.top + Math.min(26, r.height * 0.4)),
      };
    }
    return {
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
    };
  }

  function spawnOrbRipple(x, y) {
    if (!orbLayer || prefersReducedMotion()) return;
    const ring = document.createElement("span");
    ring.className = "tut-orb-ripple";
    ring.style.left = `${x}px`;
    ring.style.top = `${y}px`;
    orbLayer.appendChild(ring);
    setTimeout(() => ring.remove(), 660);
  }

  const ORB_EVADE_DIST = 84;
  const ORB_TARGET_PAD = 42;
  const ORB_RETURN_DIST = 148;

  function setOrbEvaded(evade) {
    const next = Boolean(evade) && !autoPlayRunning;
    orbEvaded = next;
    if (yellowOrb) {
      yellowOrb.classList.toggle("tut-orb-evade", next);
      yellowOrb.setAttribute("data-evaded", String(next));
    }
  }

  function updateOrbProximity(px, py) {
    if (!orbVisible || !yellowOrb || yellowOrb.classList.contains("hidden")) return;
    if (autoPlayRunning) {
      if (orbEvaded) setOrbEvaded(false);
      return;
    }
    if (!Number.isFinite(px) || !Number.isFinite(py) || px < -1000 || py < -1000) return;

    const orbX = parseFloat(yellowOrb.style.left);
    const orbY = parseFloat(yellowOrb.style.top);
    const distToOrb =
      Number.isFinite(orbX) && Number.isFinite(orbY) ? Math.hypot(px - orbX, py - orbY) : Infinity;

    const targetEl = orbTargetSelector ? resolveTargetEl(orbTargetSelector) : null;
    const tr = targetEl ? visibleRect(targetEl) : null;
    const inNearTarget = Boolean(
      tr &&
        px >= tr.left - ORB_TARGET_PAD &&
        px <= tr.right + ORB_TARGET_PAD &&
        py >= tr.top - ORB_TARGET_PAD &&
        py <= tr.bottom + ORB_TARGET_PAD
    );

    if (distToOrb <= ORB_EVADE_DIST || inNearTarget) {
      if (!orbEvaded) setOrbEvaded(true);
      return;
    }

    if (orbEvaded && !stepDone) {
      const farPad = ORB_TARGET_PAD + 36;
      const outsideFarTarget =
        !tr ||
        px < tr.left - farPad ||
        px > tr.right + farPad ||
        py < tr.top - farPad ||
        py > tr.bottom + farPad;
      if (distToOrb >= ORB_RETURN_DIST && outsideFarTarget) {
        setOrbEvaded(false);
      }
    }
  }

  function hideOrb() {
    orbVisible = false;
    orbEvaded = false;
    orbTargetSelector = null;
    if (yellowOrb) {
      yellowOrb.classList.add("hidden");
      yellowOrb.classList.remove("tut-orb-clicking", "tut-orb-evade");
      yellowOrb.setAttribute("data-evaded", "false");
    }
  }

  async function moveOrbToElement(el, { instant = false, clickPulse = false } = {}) {
    if (!yellowOrb || !el) return null;
    const pt = computeOrbAnchor(el);
    if (!pt) return null;
    const wasHidden = yellowOrb.classList.contains("hidden");
    const useInstant = instant || prefersReducedMotion();

    if (autoPlayRunning) setOrbEvaded(false);

    if (wasHidden) {
      // Spawn cleanly near the Coach Dock center before gliding smoothly to the first target!
      const dockR = visibleRect(coachDock);
      const startX = dockR ? Math.round(dockR.left + dockR.width / 2) : pt.x;
      const startY = dockR ? Math.round(dockR.top + 30) : pt.y;
      yellowOrb.classList.add("tut-orb-instant");
      yellowOrb.style.left = `${useInstant ? pt.x : startX}px`;
      yellowOrb.style.top = `${useInstant ? pt.y : startY}px`;
      yellowOrb.classList.remove("hidden");
      void yellowOrb.offsetWidth;
      yellowOrb.classList.remove("tut-orb-instant");
    } else if (useInstant) {
      yellowOrb.classList.add("tut-orb-instant");
    }

    orbVisible = true;
    yellowOrb.style.left = `${pt.x}px`;
    yellowOrb.style.top = `${pt.y}px`;
    if (!autoPlayRunning) {
      updateOrbProximity(lastPointerX, lastPointerY);
    }
    if (useInstant) {
      void yellowOrb.offsetWidth;
      yellowOrb.classList.remove("tut-orb-instant");
    } else {
      await sleepMs(740);
    }
    if (!autoPlayRunning) {
      updateOrbProximity(lastPointerX, lastPointerY);
    }

    if (clickPulse) {
      setOrbEvaded(false);
      yellowOrb.classList.add("tut-orb-clicking");
      el.classList.add("tut-orb-pressing");
      spawnOrbRipple(pt.x, pt.y);
      await sleepMs(prefersReducedMotion() ? 80 : 210);
      yellowOrb.classList.remove("tut-orb-clicking");
      el.classList.remove("tut-orb-pressing");
    }
    return pt;
  }

  function snapOrbToActiveTarget() {
    if (!orbVisible || !orbTargetSelector || !yellowOrb || yellowOrb.classList.contains("hidden")) return;
    const el = resolveTargetEl(orbTargetSelector);
    if (!el) return;
    const pt = computeOrbAnchor(el);
    if (!pt) return;
    yellowOrb.classList.add("tut-orb-instant");
    yellowOrb.style.left = `${pt.x}px`;
    yellowOrb.style.top = `${pt.y}px`;
    void yellowOrb.offsetWidth;
    yellowOrb.classList.remove("tut-orb-instant");
    if (!autoPlayRunning) {
      updateOrbProximity(lastPointerX, lastPointerY);
    }
  }

  async function typeTextVisibly(inputEl, text, myRunId) {
    if (!inputEl) return;
    inputEl.focus();
    inputEl.value = "";
    if (prefersReducedMotion()) {
      inputEl.value = text;
      inputEl.dispatchEvent(new Event("input", { bubbles: true }));
      return;
    }
    // Crisp brisk typing (~1.1s total) so viewers see the prompt arrive without dragging!
    const chunkSize = Math.max(3, Math.ceil(text.length / 26));
    for (let i = 0; i < text.length; i += chunkSize) {
      if (myRunId !== stepRunId) return;
      inputEl.value = text.slice(0, Math.min(text.length, i + chunkSize));
      inputEl.scrollTop = inputEl.scrollHeight;
      await sleepMs(38);
    }
    inputEl.value = text;
    inputEl.dispatchEvent(new Event("input", { bubbles: true }));
  }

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
    return { left: r.left - pad, top: r.top - pad, right: r.right + pad, bottom: r.bottom + pad };
  }

  function rectGapDist(a, b) {
    const dx = Math.max(0, b.left - a.right, a.left - b.right);
    const dy = Math.max(0, b.top - a.bottom, a.top - b.bottom);
    return Math.hypot(dx, dy);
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
    if (spec?.el) spec.el.classList.add("tut-spotlight-reached");
    if (spec?.arrowWrap) {
      spec.arrowWrap.classList.add("tut-arrow-reached");
      spec.arrowWrap.setAttribute("data-reached", "true");
    }
  }

  function onGlobalPointerMove(ev) {
    const px = ev.clientX;
    const py = ev.clientY;
    lastPointerX = px;
    lastPointerY = py;
    updateOrbProximity(px, py);
    if (!lastGlowSpecs.length) return;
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

  // Always keep lastPointerX/Y fresh (passive) so Step 1 orb proximity is accurate immediately!
  document.addEventListener(
    "pointermove",
    (ev) => {
      lastPointerX = ev.clientX;
      lastPointerY = ev.clientY;
      if (orbVisible && !pointerWatchActive) {
        updateOrbProximity(lastPointerX, lastPointerY);
      }
    },
    { passive: true }
  );

  function clearSpotlight({ keepOrb = false } = {}) {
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
    if (!keepOrb) hideOrb();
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
    const dockH = Math.min(coachDock.offsetHeight || 340, Math.max(180, vh - margin * 2));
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
        snapOrbToActiveTarget();
        return lastDockTargetRect;
      }
    }

    const glowRects = [];
    const obstacles = [];
    for (const spec of lastGlowSpecs) {
      // Never try to hop the dock away from a control located INSIDE the dock itself!
      if (coachDock.contains(spec.el)) continue;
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
      pushCand(r.right + gap, r.top);
      pushCand(r.right + gap, midY);
      pushCand(r.right + gap, r.bottom - dockH);
      pushCand(r.left - dockW - gap, r.top);
      pushCand(r.left - dockW - gap, midY);
      pushCand(r.left - dockW - gap, r.bottom - dockH);
      pushCand(r.left, r.bottom + gap);
      pushCand(midX, r.bottom + gap);
      pushCand(r.right - dockW, r.bottom + gap);
      pushCand(r.left, r.top - dockH - gap);
      pushCand(midX, r.top - dockH - gap);
      pushCand(r.right - dockW, r.top - dockH - gap);
    };

    addOrbitAround(primaryRect);
    if (unionRect && glowRects.length > 1) addOrbitAround(unionRect);

    const midScreenX = Math.round((minX + maxX) / 2);
    const midScreenY = Math.round((minYTopbar + maxY) / 2);
    pushCand(maxX, maxY);
    pushCand(maxX, minYTopbar);
    pushCand(maxX, midScreenY);
    pushCand(minX, maxY);
    pushCand(minX, minYTopbar);
    pushCand(minX, midScreenY);
    pushCand(midScreenX, maxY);
    pushCand(midScreenX, minYTopbar);
    pushCand(midScreenX, midScreenY);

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
        if (unionRect) proxScore += rectGapDist(box, unionRect) * 0.12;
      } else {
        proxScore = Math.hypot(c.left - maxX, c.top - maxY) * 0.35;
      }
      const continuity = lastDockTargetRect
        ? Math.hypot(c.left - lastDockTargetRect.left, c.top - lastDockTargetRect.top) * 0.03
        : 0;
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

    if (repositionArrows && lastGlowSpecs.length) positionGlowTags();
    snapOrbToActiveTarget();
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
      const insideDock = Boolean(coachDock && coachDock.contains(spec.el));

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
        overlap += rectOverlapArea(box, rect) * 60;
        targetBoxes.forEach((tb, j) => {
          if (tb && j !== idx) overlap += rectOverlapArea(box, tb) * 35;
        });
        if (dockBox && !insideDock) overlap += rectOverlapArea(box, inflateRect(dockBox, 6)) * 50;
        for (const pb of popoverBoxes) overlap += rectOverlapArea(box, pb) * 30;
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

  function glowTargets(targetIds, { note = "", onInteract = null, autoClearMs = 0, instantDock = false, keepOrb = false } = {}) {
    clearSpotlight({ keepOrb });
    const list = Array.isArray(targetIds) ? targetIds : targetIds ? [targetIds] : [];
    const litLabels = [];

    for (const rawId of list) {
      const tid = String(rawId || "").trim();
      if (!tid) continue;
      const el = resolveTargetEl(tid);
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
      announceLive(`Highlighted ${litLabels.join(", ")}${note ? `: ${note}` : ""}.`, "polite");
    } else if (coachDock && !coachDock.classList.contains("hidden")) {
      positionCoachDockNoOverlap({ instant: instantDock, repositionArrows: false });
    }

    if (autoClearMs > 0) {
      glowClearTimer = setTimeout(() => clearSpotlight(), autoClearMs);
    }
    return litLabels;
  }

  // Drag-by-header on Coach Dock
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
        snapOrbToActiveTarget();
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
    snapOrbToActiveTarget();
  });
  window.addEventListener(
    "scroll",
    () => {
      if (lastGlowSpecs.length) positionGlowTags();
      snapOrbToActiveTarget();
    },
    true
  );

  // -------------------------------------------------------------------------
  // Backend Live Check & Helper Agent
  // -------------------------------------------------------------------------

  async function isBackendLive() {
    let st = sdk.getState() || {};
    let live = Boolean(st.adapter?.live || st.backend_live || st.backend?.live || st.health?.live);
    if (!live) {
      try {
        st = (await sdk.refreshState()) || st;
        live = Boolean(st.adapter?.live || st.backend_live || st.backend?.live || st.health?.live);
      } catch {}
    }
    return { live, state: st, modelName: st.adapter?.model_id || st.adapter?.adapter || "live GPU backend" };
  }

  async function runLiveInference(promptText) {
    const info = await isBackendLive();
    if (!info.live) {
      glowTargets(["studio.backend_status", "studio.chat.input"], {
        note: "Connect a live backend in Hardware Quick-Setup to run live inference",
      });
      return "Backend is currently offline — click the glowing Backend pill (Quick-Setup Wizard) to connect Helios/llama.cpp/Ollama!";
    }
    if (coachStatus) {
      coachStatus.textContent = `⚡ Streaming live inference on ${info.modelName} (64k output floor)…`;
    }
    if (typeof sendChatPrompt === "function") {
      await sendChatPrompt(promptText);
      await sdk.refreshState();
      return `Live inference complete on ${info.modelName}!`;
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
      window.dispatchEvent(new CustomEvent("kvlink:helper-answered", { detail: { question: q, performed } }));
    } catch (e) {
      if (helperBadge) helperBadge.textContent = "Offline fallback";
      appendHelperMsg("assistant", `Helper error: ${escHtml(e?.message || e)}`);
      window.dispatchEvent(new CustomEvent("kvlink:helper-answered", { detail: { question: q, error: true } }));
    }
  }

  function openStandaloneHelper() {
    stopAutoPlay();
    stopVoice();
    clearStepWatchers();
    closeHubModal(false);
    closeCompleteModal(false);
    if (!coachDock) return;
    const wasHidden = coachDock.classList.contains("hidden");
    userDraggedThisStep = false;
    if (coachKicker) coachKicker.textContent = "🤖 KVLink Studio Helper Agent · Any Browser";
    if (modePill) {
      modePill.textContent = "🤖 Helper";
      modePill.classList.remove("is-autoplay");
    }
    if (coachProgressFill) coachProgressFill.style.width = "100%";
    if (coachStepTitle) coachStepTitle.textContent = "Ask Me Anything About Studio — I Can Explain, Glow Widgets & Drive UI!";
    if (coachActionPill) coachActionPill.classList.add("hidden");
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
    if (btnCoachAction) {
      btnCoachAction.textContent = "🎓 Browse 5 Penguin Tutorials";
      btnCoachAction.classList.add("btn-accent");
      btnCoachAction.disabled = false;
    }
    if (btnCoachBack) btnCoachBack.disabled = true;
    if (btnCoachSkip) btnCoachSkip.classList.add("hidden");
    if (btnCoachNext) {
      btnCoachNext.disabled = false;
      btnCoachNext.textContent = "Done / Close";
    }
    helperBox?.classList.remove("hidden");
    coachDock.classList.remove("hidden");
    positionCoachDockNoOverlap({ instant: wasHidden, repositionArrows: true });
    helperInput?.focus();
    announceLive("Opened KVLink Studio Helper Agent.", "polite");
  }

  // -------------------------------------------------------------------------
  // Step Lifecycle, Real-UI Listeners, Strict Gating & Watch-Me Auto-Play
  // -------------------------------------------------------------------------

  function clearStepWatchers() {
    if (stepAdvanceTimer) {
      clearTimeout(stepAdvanceTimer);
      stepAdvanceTimer = null;
    }
    for (const fn of stepCleanupFns) {
      try {
        fn();
      } catch {}
    }
    stepCleanupFns = [];
  }

  function stopAutoPlay() {
    autoPlayRunning = false;
    autoPlayRunId += 1;
    tutorialMode = "interactive";
    syncModeUi();
  }

  function updateStepGateUi({ done, hint = "", statusMsg = "", isAuto = false } = {}) {
    stepDone = Boolean(done);
    if (coachActionPill) {
      coachActionPill.classList.remove("hidden", "is-done", "is-autoplay");
      if (stepDone) {
        coachActionPill.classList.add("is-done");
        coachActionPill.textContent = `✓ ${statusMsg || "Step complete!"}`;
      } else if (isAuto) {
        coachActionPill.classList.add("is-autoplay");
        coachActionPill.textContent = `🟡 Watch Me: ${hint}`;
      } else {
        coachActionPill.textContent = `🎯 Your Move: ${hint}`;
      }
    }
    if (btnCoachNext) {
      btnCoachNext.disabled = !stepDone;
      btnCoachNext.setAttribute("aria-disabled", String(!stepDone));
    }
    if (btnCoachSkip) {
      btnCoachSkip.classList.toggle("hidden", stepDone);
    }
  }

  function advanceToNextStep() {
    if (!activeTutorial) return;
    if (stepAdvanceTimer) {
      clearTimeout(stepAdvanceTimer);
      stepAdvanceTimer = null;
    }
    if (activeStepIdx < activeTutorial.steps.length - 1) {
      activeStepIdx += 1;
      renderCoachStep();
    } else {
      openCompletionHub({ finished: true });
    }
  }

  function markStepCompleted(summaryMsg, { autoAdvance = true, delayMs = 950 } = {}) {
    if (!activeTutorial || stepDone) return;
    const myStepRun = stepRunId;
    const isLast = activeStepIdx >= activeTutorial.steps.length - 1;
    const msg = summaryMsg || "Done!";
    updateStepGateUi({
      done: true,
      statusMsg: isLast ? `${msg} — Opening Recovery Hub…` : `${msg} — Moving to next step…`,
    });
    if (coachStatus) coachStatus.textContent = `✓ ${msg}`;
    announceLive(`${msg}${isLast ? " Tutorial complete." : " Advancing to next step."}`, "polite");
    scheduleDockSettle(60);

    // In Watch Me mode, the Auto-Play coordinator itself controls exact pacing after voice+action settle!
    if (autoAdvance && !autoPlayRunning) {
      if (stepAdvanceTimer) clearTimeout(stepAdvanceTimer);
      stepAdvanceTimer = setTimeout(() => {
        if (myStepRun === stepRunId && activeTutorial) {
          advanceToNextStep();
        }
      }, prefersReducedMotion() ? 220 : delayMs);
    }
  }

  async function executeStepViaOrb(step, myStepRun) {
    if (!step || myStepRun !== stepRunId) return;
    const orbEl = resolveTargetEl(step.primaryTarget);

    if (step.kind === "stage") {
      if (autoPlayRunning && orbEl) await moveOrbToElement(orbEl, { clickPulse: true });
      if (myStepRun !== stepRunId) return;
      if (coachStatus) coachStatus.textContent = "⚡ Mounting ephemeral demo bricks…";
      const msg = await step.performStage();
      if (myStepRun !== stepRunId) return;
      markStepCompleted(msg, { autoAdvance: !autoPlayRunning, delayMs: 850 });
      return;
    }

    if (step.kind === "chat_send") {
      if (typeof step.ensurePrereq === "function") await step.ensurePrereq();
      if (myStepRun !== stepRunId) return;
      const chatInp = document.getElementById("chat-input");
      const sendBtn = document.getElementById("btn-send-chat");
      const info = await isBackendLive();

      if (chatInp && step.livePrompt) {
        await moveOrbToElement(chatInp, { clickPulse: false });
        if (myStepRun !== stepRunId) return;
        await typeTextVisibly(chatInp, step.livePrompt, myStepRun);
      }
      if (myStepRun !== stepRunId) return;
      if (!info.live) {
        // Offline graceful preview (never hangs headless CI or offline users!)
        if (sendBtn) await moveOrbToElement(sendBtn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        markStepCompleted("Backend offline — connect Helios/llama.cpp in Quick-Setup to see live GPU answers!", {
          autoAdvance: !autoPlayRunning,
          delayMs: 1400,
        });
        return;
      }

      const waitDone = new Promise((resolve) => {
        const handler = (ev) => {
          window.removeEventListener("kvlink:chat-done", handler);
          resolve(ev?.detail || { ok: true });
        };
        window.addEventListener("kvlink:chat-done", handler);
        stepCleanupFns.push(() => window.removeEventListener("kvlink:chat-done", handler));
      });

      if (sendBtn) {
        await moveOrbToElement(sendBtn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        sendBtn.click();
      } else if (typeof sendChatPrompt === "function") {
        await sendChatPrompt(step.livePrompt);
      }
      await waitDone;
      return;
    }

    if (step.kind === "brick_swap") {
      openLeftRail("lenses");
      await sleepMs(90);
      const cardEl = resolveTargetEl(step.primaryTarget);
      if (cardEl) await moveOrbToElement(cardEl, { clickPulse: true });
      if (myStepRun !== stepRunId) return;
      const msg = await step.performSwap();
      if (myStepRun !== stepRunId) return;
      markStepCompleted(msg, { autoAdvance: !autoPlayRunning, delayMs: 950 });
      return;
    }

    if (step.kind === "brick_evict") {
      openLeftRail("lenses");
      await sleepMs(90);
      const evBtn = resolveTargetEl(step.primaryTarget);
      if (evBtn) {
        await moveOrbToElement(evBtn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        evBtn.click();
        return;
      }
      await sdk.kv.evict(step.brickId);
      await sdk.refreshState();
      markStepCompleted("Evicted brick to T4 Vault (0 GPU tok)!", { autoAdvance: !autoPlayRunning, delayMs: 900 });
      return;
    }

    if (step.kind === "wb_tab") {
      const tabBtn = resolveTargetEl(step.primaryTarget);
      if (tabBtn) {
        await moveOrbToElement(tabBtn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        tabBtn.click();
        return;
      }
      await ensureCodeIdeTab(step.tabId);
      markStepCompleted(`Opened ${step.tabId} tab!`, { autoAdvance: !autoPlayRunning, delayMs: 900 });
      return;
    }

    if (step.kind === "click_el") {
      const btn = document.querySelector(step.clickSelector) || orbEl;
      if (btn) {
        await moveOrbToElement(btn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        btn.click();
      }
      return;
    }

    if (step.kind === "a11y_drawer") {
      const btn = document.getElementById("btn-a11y-drawer");
      if (btn) {
        await moveOrbToElement(btn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        btn.click();
        if (autoPlayRunning) {
          // Preview the Accessibility Drawer briefly while p302 speaks, then click Done cleanly!
          await sleepMs(prefersReducedMotion() ? 250 : 2200);
          if (myStepRun !== stepRunId) return;
          const doneBtn = document.getElementById("btn-a11y-done");
          if (doneBtn && visibleRect(doneBtn)) {
            await moveOrbToElement(doneBtn, { clickPulse: true });
            if (myStepRun !== stepRunId) return;
            doneBtn.click();
          }
        }
      }
      return;
    }

    if (step.kind === "left_rail") {
      const railBtn = document.querySelector(`.rail-tab[data-rail="${step.railId}"]`);
      if (railBtn) {
        await moveOrbToElement(railBtn, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        railBtn.click();
      }
      return;
    }

    if (step.kind === "helper_chip") {
      helperBox?.classList.remove("hidden");
      btnCoachToggleHelper?.setAttribute("aria-expanded", "true");
      await sleepMs(100);
      const chip = document.querySelector(step.primaryTarget) || helperChips?.querySelector("[data-helper-q]");
      if (chip) {
        const waitHelper = new Promise((resolve) => {
          const handler = () => {
            window.removeEventListener("kvlink:helper-answered", handler);
            resolve();
          };
          window.addEventListener("kvlink:helper-answered", handler);
          stepCleanupFns.push(() => window.removeEventListener("kvlink:helper-answered", handler));
          setTimeout(handler, 25000);
        });
        await moveOrbToElement(chip, { clickPulse: true });
        if (myStepRun !== stepRunId) return;
        chip.click();
        await waitHelper;
      }
    }
  }

  function bindRealUiListenersForStep(step, myStepRun) {
    const addWin = (evt, fn) => {
      window.addEventListener(evt, fn);
      stepCleanupFns.push(() => window.removeEventListener(evt, fn));
    };
    const addEl = (el, evt, fn, opts) => {
      if (!el) return;
      el.addEventListener(evt, fn, opts);
      stepCleanupFns.push(() => el.removeEventListener(evt, fn, opts));
    };

    if (step.kind === "chat_send") {
      addWin("kvlink:chat-started", () => {
        if (myStepRun !== stepRunId || stepDone) return;
        hideOrb();
        if (Array.isArray(step.streamTargets) && step.streamTargets.length) {
          glowTargets(step.streamTargets, { note: "Live GPU streaming telemetry", keepOrb: false });
        }
        if (coachActionPill) {
          coachActionPill.classList.remove("is-done");
          coachActionPill.textContent = "⚡ Streaming live GPU inference (64k floor)…";
        }
        if (coachStatus) coachStatus.textContent = "⚡ Live inference running on GPU…";
      });
      addWin("kvlink:chat-done", (ev) => {
        if (myStepRun !== stepRunId || stepDone) return;
        const ok = ev?.detail?.ok !== false;
        const msg = ok ? "Live GPU inference complete!" : `Chat finished (${ev?.detail?.error || "note"})`;
        markStepCompleted(msg, { autoAdvance: !autoPlayRunning, delayMs: 1450 });
      });
      return;
    }

    if (step.kind === "brick_swap") {
      let swapInFlight = false;
      const onDocSwapClick = async (ev) => {
        if (myStepRun !== stepRunId || stepDone || swapInFlight) return;
        const target = ev.target;
        if (!target || typeof target.closest !== "function") return;
        const card = target.closest(`[data-brick-id="${step.brickId}"]`);
        if (!card) return;
        if (target.closest("[data-evict]")) {
          ev.preventDefault();
          ev.stopPropagation();
          if (coachStatus) {
            coachStatus.textContent = "Click the Slot #4 card itself to hot-swap (we'll use ✕ to evict two steps later!).";
          }
          return;
        }
        ev.preventDefault();
        ev.stopPropagation();
        swapInFlight = true;
        if (coachStatus) coachStatus.textContent = "⚡ Hot-swapping Slot #4 in place…";
        try {
          const msg = await step.performSwap();
          if (myStepRun !== stepRunId) return;
          markStepCompleted(msg, { autoAdvance: !autoPlayRunning, delayMs: 950 });
        } finally {
          swapInFlight = false;
        }
      };
      document.addEventListener("click", onDocSwapClick, true);
      stepCleanupFns.push(() => document.removeEventListener("click", onDocSwapClick, true));
      addWin("kvlink:bus-rendered", () => {
        if (myStepRun !== stepRunId || stepDone) return;
        refreshStepGlowAndOrb(step, { instantOrb: true });
      });
      return;
    }

    if (step.kind === "brick_evict") {
      addWin("kvlink:brick-evicted", (ev) => {
        if (myStepRun !== stepRunId || stepDone) return;
        if (!ev?.detail?.brickId || ev.detail.brickId === step.brickId) {
          markStepCompleted("Evicted Slot #4 to T4 Vault (0 GPU tokens)!", { autoAdvance: !autoPlayRunning, delayMs: 950 });
        }
      });
      addWin("kvlink:bus-rendered", () => {
        if (myStepRun !== stepRunId || stepDone) return;
        refreshStepGlowAndOrb(step, { instantOrb: true });
      });
      return;
    }

    if (step.kind === "wb_tab") {
      addWin("kvlink:tab-changed", (ev) => {
        if (myStepRun !== stepRunId || stepDone) return;
        if (ev?.detail?.tabId === step.tabId) {
          markStepCompleted(`Opened ${step.tabId.replace("_", " ")} tab!`, {
            autoAdvance: !autoPlayRunning,
            delayMs: 1100,
          });
        }
      });
      return;
    }

    if (step.kind === "click_el") {
      const onDocClickEl = (ev) => {
        if (myStepRun !== stepRunId || stepDone) return;
        const target = ev.target;
        if (!target || typeof target.closest !== "function") return;
        if (!target.closest(step.clickSelector)) return;
        markStepCompleted("Nice! Control activated!", {
          autoAdvance: !autoPlayRunning,
          delayMs: step.postCompleteHoldMs || 1050,
        });
      };
      document.addEventListener("click", onDocClickEl, true);
      stepCleanupFns.push(() => document.removeEventListener("click", onDocClickEl, true));
      return;
    }

    if (step.kind === "a11y_drawer") {
      let openedDrawer = false;
      addWin("kvlink:a11y-opened", () => {
        if (myStepRun !== stepRunId) return;
        openedDrawer = true;
        // Unlock Next immediately AND show friendly prompt to close when done browsing themes!
        updateStepGateUi({
          done: true,
          statusMsg: "Accessibility Drawer opened! Close with Done or Esc to continue.",
        });
        if (coachStatus) {
          coachStatus.textContent = "✓ Opened Accessibility Drawer — browse themes, then press Done or Esc to advance!";
        }
      });
      addWin("kvlink:a11y-closed", () => {
        if (myStepRun !== stepRunId || !openedDrawer) return;
        if (!autoPlayRunning) {
          if (stepAdvanceTimer) clearTimeout(stepAdvanceTimer);
          stepAdvanceTimer = setTimeout(() => {
            if (myStepRun === stepRunId && activeTutorial) advanceToNextStep();
          }, prefersReducedMotion() ? 180 : 650);
        }
      });
      return;
    }

    if (step.kind === "left_rail") {
      addWin("kvlink:rail-changed", (ev) => {
        if (myStepRun !== stepRunId || stepDone) return;
        if (ev?.detail?.railId === step.railId) {
          if (step.railId === "tools") document.getElementById("kb-search-input")?.focus();
          markStepCompleted("Opened MCP & Companion KB rail!", { autoAdvance: !autoPlayRunning, delayMs: 1000 });
        }
      });
      return;
    }

    if (step.kind === "helper_chip") {
      addWin("kvlink:helper-answered", () => {
        if (myStepRun !== stepRunId || stepDone) return;
        markStepCompleted("Studio Helper Agent responded & lit up p_loop!", {
          autoAdvance: !autoPlayRunning,
          delayMs: 1500,
        });
      });
    }
  }

  function refreshStepGlowAndOrb(step, { instantDock = false, instantOrb = false } = {}) {
    if (!step) return;
    const targets = step.targets || (step.target ? [step.target] : []);
    orbTargetSelector = step.primaryTarget || targets[0] || null;

    if (targets.length) {
      glowTargets(targets, {
        note: step.title,
        instantDock,
        keepOrb: true,
      });
    } else {
      positionCoachDockNoOverlap({ instant: instantDock, repositionArrows: false });
    }

    const orbEl = resolveTargetEl(orbTargetSelector);
    if (orbEl) {
      moveOrbToElement(orbEl, { instant: instantOrb, clickPulse: false }).catch(() => {});
    } else {
      hideOrb();
    }
  }

  async function renderCoachStep() {
    if (!activeTutorial || !coachDock) return;
    stepRunId += 1;
    const myStepRun = stepRunId;
    clearStepWatchers();
    stopVoice();

    const wasHidden = coachDock.classList.contains("hidden");
    userDraggedThisStep = false;
    clearSpotlight({ keepOrb: !wasHidden });

    const step = activeTutorial.steps[activeStepIdx];
    const total = activeTutorial.steps.length;
    const pct = Math.round(((activeStepIdx + 1) / total) * 100);

    // Run step entry hook (e.g. open KV Bus rail so real brick cards are visible)
    if (typeof step.onEnter === "function") {
      try {
        await step.onEnter();
      } catch {}
      if (myStepRun !== stepRunId) return;
    }
    if (step.kind === "helper_chip") {
      helperBox?.classList.remove("hidden");
      btnCoachToggleHelper?.setAttribute("aria-expanded", "true");
    }

    // Exit Arena / Coding A/B Cinema Mode automatically when step targets center pane
    const targets = step.targets || (step.target ? [step.target] : []);
    const needsCenterPane = targets.some(
      (t) =>
        t === "studio.context_ribbon" ||
        t === "studio.context_mode" ||
        t === "studio.loop_oscilloscope" ||
        t === "studio.loop_profile" ||
        t.startsWith("studio.chat.") ||
        t.startsWith("studio.voice.")
    );
    if (
      needsCenterPane &&
      (document.body.classList.contains("arena-cinema-mode") ||
        document.body.classList.contains("timeline-focus-mode"))
    ) {
      document.body.classList.remove("arena-cinema-mode", "arena-fullscreen-mode", "timeline-focus-mode");
      window.dispatchEvent(new CustomEvent("kvlink:timeline-focus-changed", { detail: { active: false } }));
      await Promise.resolve(ensureCodeIdeTab?.("editor")).catch(() => {});
      if (myStepRun !== stepRunId) return;
    }

    // Pre-fill chat prompt immediately in Interactive Mode so user just clicks Send ↵!
    if (step.kind === "chat_send" && step.livePrompt) {
      if (typeof step.ensurePrereq === "function") {
        await step.ensurePrereq().catch(() => {});
        if (myStepRun !== stepRunId) return;
      }
      const chatInp = document.getElementById("chat-input");
      if (chatInp && !autoPlayRunning) {
        chatInp.value = step.livePrompt;
      }
    }

    if (coachKicker) {
      coachKicker.textContent = `${activeTutorial.title.replace(/^\d+\.\s*/, "")} · ${activeStepIdx + 1}/${total}`;
    }
    if (coachProgressFill) coachProgressFill.style.width = `${pct}%`;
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

    // Configure primary helper/stage button honestly:
    // - Data-staging steps: accent CTA to load ephemeral demo bricks
    // - Real-UI steps: quiet secondary "✨ Do It For Me" so user's eyes follow the yellow orb to the REAL UI!
    if (btnCoachAction) {
      if (step.kind === "stage") {
        btnCoachAction.textContent = step.actionLabel || "Load Demo Bricks";
        btnCoachAction.classList.add("btn-accent");
      } else {
        btnCoachAction.textContent = "✨ Do It For Me";
        btnCoachAction.classList.remove("btn-accent");
      }
      btnCoachAction.disabled = false;
    }
    if (btnCoachBack) btnCoachBack.disabled = activeStepIdx === 0;
    if (btnCoachNext) {
      btnCoachNext.textContent = activeStepIdx === total - 1 ? "Finish ✓" : "Next →";
    }

    syncModeUi();
    updateStepGateUi({
      done: false,
      hint: step.actionHint || step.title,
      isAuto: autoPlayRunning,
    });

    // Reveal coach dock first so bounding box is real for collision-free hopping!
    coachDock.classList.remove("hidden");

    // Bind real UI interaction listeners BEFORE lighting targets or running Watch Me!
    bindRealUiListenersForStep(step, myStepRun);
    refreshStepGlowAndOrb(step, { instantDock: wasHidden, instantOrb: false });
    scheduleDockSettle(70);
    announceLive(`Step ${activeStepIdx + 1} of ${total}: ${step.title}. ${step.actionHint || ""}`, "polite");

    // Start real MiniMax-H3 p302 narration for this step!
    const voicePromise = playVoiceClip(step.voiceId);

    // If in Watch Me (Auto-Play) mode, pilot the step via the glowing yellow orb!
    if (autoPlayRunning) {
      const myAutoRun = autoPlayRunId;
      (async () => {
        // Brief visual orientation beat while p302 begins speaking
        await sleepMs(prefersReducedMotion() ? 160 : 950);
        if (myAutoRun !== autoPlayRunId || myStepRun !== stepRunId) return;

        await executeStepViaOrb(step, myStepRun);
        if (myAutoRun !== autoPlayRunId || myStepRun !== stepRunId) return;

        // Wait cleanly for voice narration to finish so steps never talk over each other!
        await voicePromise;
        if (myAutoRun !== autoPlayRunId || myStepRun !== stepRunId) return;

        // Breathing hold so viewer absorbs the live UI/GPU result
        await sleepMs(prefersReducedMotion() ? 220 : 1200);
        if (myAutoRun !== autoPlayRunId || myStepRun !== stepRunId) return;

        advanceToNextStep();
      })();
    }
  }

  async function startTutorial(tutorialId, { mode = "interactive" } = {}) {
    const tut = catalog.find((t) => t.id === tutorialId) || catalog[0];
    if (!tut) return;
    stopAutoPlay();
    stopVoice();
    clearStepWatchers();
    closeHubModal(false);
    closeCompleteModal(false);
    helperBox?.classList.add("hidden");
    btnCoachToggleHelper?.setAttribute("aria-expanded", "false");
    await capturePriorSessionIfNeeded();

    activeTutorial = tut;
    activeStepIdx = 0;
    tutorialMode = mode === "autoplay" ? "autoplay" : "interactive";
    autoPlayRunning = tutorialMode === "autoplay";
    autoPlayRunId += 1;

    await renderCoachStep();
  }

  function startAutoPlayFromCurrentStep() {
    if (!activeTutorial) return;
    tutorialMode = "autoplay";
    autoPlayRunning = true;
    autoPlayRunId += 1;
    setOrbEvaded(false);
    syncModeUi();
    if (stepDone) {
      advanceToNextStep();
    } else {
      renderCoachStep();
    }
  }

  // -------------------------------------------------------------------------
  // Pre-Tutorial Snapshot & Clean Post-Tutorial Recovery Hub
  // -------------------------------------------------------------------------

  async function capturePriorSessionIfNeeded() {
    if (priorSession !== null) return priorSession;
    const st = sdk.getState() || {};
    const codingChk = document.getElementById("chk-coding-agent");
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
    stopAutoPlay();
    stopVoice();
    clearStepWatchers();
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
    stopAutoPlay();
    stopVoice();
    clearStepWatchers();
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
        `${doneCount} of ${catalog.length} completed · Hit ▶ Watch Me for hands-free Yellow Orb + voice narration, or 🖱 Interactive to click along yourself!`;
    }
    const priorNote = priorSession
      ? `<div class="tut-safety-banner"><strong>Prior Session Banked (${escHtml(priorSession.capturedAt)}):</strong> ${priorSession.brickCount} mounted brick(s) &amp; <code>${escHtml(priorSession.tabId)}</code> tab saved. Chain tutorials freely and return anytime!</div>`
      : `<div class="tut-safety-banner"><strong>Two Ways to Learn (0 Files Touched on Disk):</strong> Click <strong>▶ Watch Me</strong> to sit back as the glowing yellow orb &amp; voice pilot Studio for you — or pick <strong>🖱 Interactive</strong> and follow the orb yourself (the yellow dot disappears as soon as your cursor approaches!).</div>`;

    const audioLaunchLabel = voiceEnabled
      ? voiceLaunchSource === "cli" || voiceLaunchSource === "url"
        ? "ON (launch flag)"
        : "ON at launch"
      : voiceLaunchSource === "cli" || voiceLaunchSource === "url"
        ? "Muted (launch flag)"
        : "Muted at launch";

    const audioLaunchBar = `
      <div class="tut-audio-launch-bar" role="region" aria-label="Tutorial voice narration launch setting">
        <label class="tut-audio-launch-toggle" for="tut-hub-voice-chk">
          <input type="checkbox" id="tut-hub-voice-chk" ${voiceEnabled ? "checked" : ""} />
          <span><strong>🔊 Tutorial Voice Narration</strong> (MiniMax-H3 p302 · 48 kHz · Play/Pause anytime)</span>
        </label>
        <span id="tut-hub-voice-state" class="tut-audio-launch-state ${voiceEnabled ? "is-on" : ""}">${escHtml(audioLaunchLabel)}</span>
      </div>
    `;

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
              <button type="button" class="btn btn-sm btn-accent" data-watch-tutorial="${escHtml(t.id)}" title="Hands-free Watch Me mode: yellow orb + voice narration">
                ▶ Watch Me
              </button>
              <button type="button" class="btn btn-sm" data-start-tutorial="${escHtml(t.id)}" title="Interactive hands-on mode: click glowing widgets yourself">
                🖱 ${isDone ? "Replay" : "Interactive"}
              </button>
            </div>
          </article>
        `;
      })
      .join("");

    hubBody.innerHTML = `${priorNote}${audioLaunchBar}${helperBanner}<div class="tut-track-grid">${cards}</div>`;
    hubBody.querySelector("#tut-hub-voice-chk")?.addEventListener("change", (ev) => {
      const checked = Boolean(ev.currentTarget?.checked);
      setVoiceEnabled(checked, { autoPlayCurrent: false });
      announceLive(checked ? "Tutorials will launch with voice narration ON." : "Tutorials will launch with voice narration muted.", "polite");
    });
    hubBody.querySelector("#btn-hub-open-helper")?.addEventListener("click", () => openStandaloneHelper());
    hubBody.querySelectorAll("[data-watch-tutorial]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-watch-tutorial");
        if (id) startTutorial(id, { mode: "autoplay" });
      });
    });
    hubBody.querySelectorAll("[data-start-tutorial]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-start-tutorial");
        if (id) startTutorial(id, { mode: "interactive" });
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
    const firstBtn = hubOverlay.querySelector("[data-watch-tutorial]") || hubCloseBtn;
    firstBtn?.focus();
    announceLive("Opened Interactive Penguin Studio Tutorials picker.", "polite");
  }

  function openCompletionHub({ finished = true } = {}) {
    const wasAuto = autoPlayRunning || tutorialMode === "autoplay";
    stopAutoPlay();
    clearStepWatchers();
    clearSpotlight();
    coachDock?.classList.add("hidden");
    lastDockTargetRect = null;
    userDraggedThisStep = false;

    const tut = activeTutorial;
    activeTutorial = null;
    if (tut) {
      lastFinishedTrackId = tut.id;
      lastFinishedMode = wasAuto ? "autoplay" : "interactive";
    }
    if (finished && tut) {
      completed.add(tut.id);
      saveCompletedSet(completed);
      playVoiceClip("tut_complete").catch(() => {});
    } else {
      stopVoice();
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
        `${doneCount} of ${catalog.length} tutorials completed. Choose where you'd like to jump next:`;
    }

    const hasPrior = priorSession !== null;
    const priorDesc = hasPrior
      ? `Restore your exact pre-tutorial session (${priorSession.brickCount} mounted brick(s), ${priorSession.tabId} tab, saved at ${priorSession.capturedAt}) & clear ephemeral tutorial bricks.`
      : "Return directly to your active Studio workspace and clear ephemeral tutorial bricks.";

    const tryYourselfCard =
      wasAuto && lastFinishedTrackId
        ? `
        <button type="button" class="tut-hub-choice tut-hub-primary" data-hub-action="try_interactive">
          <span class="tut-hub-choice-title">🖱 Try It Yourself (Interactive Mode)</span>
          <span class="tut-hub-choice-sub">Run this exact track hands-on — follow the glowing yellow orb and click the real UI buttons yourself!</span>
        </button>`
        : "";

    if (completeGrid) {
      completeGrid.innerHTML = `
        ${tryYourselfCard}
        <button type="button" class="tut-hub-choice ${tryYourselfCard ? "" : "tut-hub-primary"}" data-hub-action="restore_prior">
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
          if (act === "try_interactive" && lastFinishedTrackId) {
            await startTutorial(lastFinishedTrackId, { mode: "interactive" });
          } else if (act === "restore_prior") {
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
        ? "Tutorial complete. Choose Try It Yourself, Return to Prior State, Try Another Tutorial, Load a Project, or Start Fresh Session."
        : "Tutorial paused. Choose your next action.",
      "polite"
    );
  }

  // -------------------------------------------------------------------------
  // Coach Dock Control Wiring
  // -------------------------------------------------------------------------

  btnAutoPlay?.addEventListener("click", () => {
    if (!activeTutorial) {
      openTutorialHub();
      return;
    }
    if (autoPlayRunning) {
      stopAutoPlay();
      const step = activeTutorial.steps[activeStepIdx];
      updateStepGateUi({
        done: stepDone,
        hint: step?.actionHint || step?.title || "",
        statusMsg: stepDone ? "Step complete — click Next →" : "",
        isAuto: false,
      });
      if (coachStatus) coachStatus.textContent = "⏸ Paused Watch Me — click the glowing control yourself, or hit ▶ Play to resume!";
      announceLive("Paused Watch Me auto-play. Switched to Interactive mode.", "polite");
    } else {
      startAutoPlayFromCurrentStep();
      announceLive("Started Watch Me auto-play. The glowing yellow orb will pilot each step.", "polite");
    }
  });

  btnVoicePlayPause?.addEventListener("click", () => {
    toggleVoicePlayPause();
  });

  btnVoice?.addEventListener("click", () => {
    const next = setVoiceEnabled(!voiceEnabled, { autoPlayCurrent: true });
    announceLive(next ? "Tutorial voice narration enabled." : "Tutorial voice narration muted.", "polite");
  });

  btnCoachAction?.addEventListener("click", async () => {
    if (!activeTutorial) {
      openTutorialHub();
      return;
    }
    const step = activeTutorial.steps[activeStepIdx];
    if (!step) return;
    btnCoachAction.disabled = true;
    const myStepRun = stepRunId;
    try {
      await executeStepViaOrb(step, myStepRun);
    } catch (e) {
      if (coachStatus) coachStatus.textContent = `Note: ${e?.message || e}`;
    } finally {
      if (myStepRun === stepRunId && btnCoachAction) {
        btnCoachAction.disabled = false;
      }
    }
  });

  window.addEventListener("kvlink:backend-connected", (ev) => {
    if (!activeTutorial || !coachDock || coachDock.classList.contains("hidden")) return;
    const d = ev?.detail || {};
    const step = activeTutorial.steps[activeStepIdx];
    if (coachStatus) {
      coachStatus.textContent = `✓ Connected live to ${d.adapter || "backend"} (${d.base_url || "live"}) — follow the yellow orb to continue!`;
    }
    if (step) refreshStepGlowAndOrb(step, { instantOrb: true });
    scheduleDockSettle(60);
  });

  btnCoachBack?.addEventListener("click", () => {
    if (!activeTutorial || activeStepIdx <= 0) return;
    stopAutoPlay();
    activeStepIdx -= 1;
    renderCoachStep();
  });

  btnCoachSkip?.addEventListener("click", () => {
    if (!activeTutorial) return;
    stopAutoPlay();
    advanceToNextStep();
  });

  btnCoachNext?.addEventListener("click", () => {
    if (!activeTutorial) {
      clearSpotlight();
      coachDock?.classList.add("hidden");
      return;
    }
    if (!stepDone) {
      if (coachStatus) {
        coachStatus.textContent = "Complete the highlighted action first (follow the yellow orb!) — or click Skip.";
      }
      return;
    }
    advanceToNextStep();
  });

  btnCoachExit?.addEventListener("click", () => {
    stopAutoPlay();
    stopVoice();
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

  // Hub & Complete Modal close + focus trap + Escape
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

  document.addEventListener("keydown", (ev) => {
    if (!activeTutorial) return;
    if (ev.altKey && ev.key === "ArrowRight") {
      ev.preventDefault();
      if (stepDone) btnCoachNext?.click();
      else btnCoachSkip?.click();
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
    play: startAutoPlayFromCurrentStep,
    pause: stopAutoPlay,
    toggleVoicePlayPause,
    pauseVoice,
    resumeOrReplayVoice,
    setVoiceEnabled,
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
      mode: tutorialMode,
      autoPlaying: autoPlayRunning,
      stepDone,
      voiceEnabled,
      voicePlaying,
      voicePaused,
      voiceLaunchSource,
      orbVisible,
      orbEvaded,
      orbRect: yellowOrb && !yellowOrb.classList.contains("hidden") ? visibleRect(yellowOrb) : null,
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
