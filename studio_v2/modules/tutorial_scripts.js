/**
 * KVDeck Studio v2 — 5 Voiced Yellow-Orb Tutorial Scripts
 *
 * Directly reuses all 26 pre-rendered `/assets/tutorial_vo/*.mp3` clips + `/assets/archmage_penguin_64.png`.
 */
export const TUTORIAL_COMPLETE_AUDIO = "/assets/tutorial_vo/tut_complete.mp3";
export const PENGUIN_AVATAR_URL = "/assets/archmage_penguin_64.png";

export const V2_TUTORIALS = [
  {
    id: "t1_tetris_snake",
    title: "1. Instant Context Swap (Tetris ↔ Snake)",
    scene: "tetris_setup",
    summary: "See KV-as-RAM swap active workspace files with zero full-prefix re-prefill.",
    steps: [
      {
        id: "t1_s1",
        audio: "/assets/tutorial_vo/t1_s1.mp3",
        target: "studio.composer",
        door: "chat",
        title: "Calm Chat & Zero-Clutter Composer",
        body: "Start from the calm composer pill. Type /, @path, or click + to mount context without leaving chat.",
      },
      {
        id: "t1_s2",
        audio: "/assets/tutorial_vo/t1_s2.mp3",
        target: "studio.context_mode",
        door: "chat",
        title: "Your loaded files, or only the conversation",
        body: "Choose whether your loaded files go along with a question. With 'Only the conversation' they stay out of it.",
      },
      {
        id: "t1_s3",
        audio: "/assets/tutorial_vo/t1_s3.mp3",
        target: "studio.memory_nav",
        door: "memory",
        title: "Open Memory Lab (Door 2)",
        body: "Memory Lab reveals the live Context-as-RAM Slot Ribbon and canonical 4-layer .kvcore/ cartridge.",
      },
      {
        id: "t1_s4",
        audio: "/assets/tutorial_vo/t1_s4.mp3",
        target: "studio.context_ribbon",
        door: "memory",
        title: "Inspect Ordered KV-as-RAM Slots",
        body: "Each mounted file sits in an ordered slot (T0/T1/T2/T3) with pin and evict controls.",
      },
      {
        id: "t1_s5",
        audio: "/assets/tutorial_vo/t1_s5.mp3",
        target: "studio.mount_controls",
        door: "memory",
        title: "Swap Files Without Re-Prefilling Unchanged Bricks",
        body: "Mount or swap an active workspace file — unchanged slots keep their KV residency.",
      },
      {
        id: "t1_s6",
        audio: "/assets/tutorial_vo/t1_s6.mp3",
        target: "studio.compare_nav",
        door: "compare",
        title: "Verify Side-by-Side in Live Compare",
        body: "Compare Classic Linear Flat against KVDeck KV-as-RAM with matched SHA-256 receipts.",
      },
    ],
  },
  {
    id: "t2_policy_surgery",
    title: "2. Policy Surgery (SPRING20 → FLASH50)",
    scene: "policy_setup",
    summary: "Surgical RetconShear (B10) tombstoning and Layer 1 Guardrails enforcement.",
    steps: [
      { id: "t2_s1", audio: "/assets/tutorial_vo/t2_s1.mp3", target: "studio.memory_nav", door: "memory", title: "Inspect 4-Layer .kvcore/ Cartridge", body: "Active episodic facts live strictly separate from superseded tombstones." },
      { id: "t2_s2", audio: "/assets/tutorial_vo/t2_s2.mp3", target: "studio.kvcore_panel", door: "memory", title: "02_episodic Facts & RetconShear", body: "Tombstoning a superseded fact isolates it from active context with 0% stale bleed." },
      { id: "t2_s3", audio: "/assets/tutorial_vo/t2_s3.mp3", target: "studio.more_nav", door: "guardrails", title: "Layer 1 Kernel Guardrails", body: "Default ro/rw modes and deny patterns are enforced inside the kernel before any agent sees files." },
      { id: "t2_s4", audio: "/assets/tutorial_vo/t2_s4.mp3", target: "studio.guardrails_panel", door: "guardrails", title: "Deny Tags & Security Audit", body: "Add custom rules or deny tags and audit every access decision in real time." },
      { id: "t2_s5", audio: "/assets/tutorial_vo/t2_s5.mp3", target: "studio.souls_list", door: "chat", title: "01_soul Factorization", body: "Swap personas instantaneously with 02_episodic preserved and zero generation." },
      { id: "t2_s6", audio: "/assets/tutorial_vo/t2_s6.mp3", target: "studio.composer", door: "chat", title: "Confirm Updated Policy in Chat", body: "Ask a follow-up question or run /retcon directly from the composer." },
    ],
  },
  {
    id: "t3_blast_radius",
    title: "3. Blast Radius & Multi-Workspace Paging",
    scene: "paging_issue1",
    summary: "Navigate Chronicler, Code IDE, Knowledge Graph, and Spatial Lens 3D without clutter.",
    steps: [
      { id: "t3_s1", audio: "/assets/tutorial_vo/t3_s1.mp3", target: "studio.mode_toggle", door: "chat", title: "Chat | </> 2-Icon Toggle", body: "Switch seamlessly between Calm Chat and the full-canvas Code IDE Workbench." },
      { id: "t3_s2", audio: "/assets/tutorial_vo/t3_s2.mp3", target: "studio.more_nav", door: "chat", title: "... More Workspace Flyout", body: "Launch Chronicler Manuscript, Knowledge Graph, or Spatial Lens 3D on demand." },
      { id: "t3_s3", audio: "/assets/tutorial_vo/t3_s3.mp3", target: "studio.context_ribbon", door: "memory", title: "Mid-Bus Slot Blast Radius", body: "Editing or swapping one brick leaves upstream slots untouched on the KV bus." },
      { id: "t3_s4", audio: "/assets/tutorial_vo/t3_s4.mp3", target: "studio.kv_sync", door: "memory", title: "Sync & Reconcile Bus State", body: "Sync KV bus revisions and verify physical vs logical residency cleanly." },
      { id: "t3_s5", audio: "/assets/tutorial_vo/t3_s5.mp3", target: "studio.compare_nav", door: "compare", title: "Measure Parallel C2 or Strict Seq", body: "Inspect latency, cached tokens, and ELO votes inside Live Compare." },
    ],
  },
  {
    id: "t4_sigkv_ploop",
    title: "4. SIGKV Steering, Dev Inspector & Compare",
    scene: "sigkv_v1",
    summary: "Steer mid-thought with SIGKV and unlock Developer Mode diagnostics.",
    steps: [
      { id: "t4_s1", audio: "/assets/tutorial_vo/t4_s1.mp3", target: "studio.composer", door: "chat", title: "Live SIGKV Mid-Thought Nudges", body: "While the model is thinking, type directly into the composer or use /sigkv to steer without aborting." },
      { id: "t4_s2", audio: "/assets/tutorial_vo/t4_s2.mp3", target: "studio.settings_btn", door: "chat", title: "Developer Mode Progressive Disclosure", body: "Keep Calm Chat clean by default; toggle Developer Mode in Settings whenever you want deep telemetry." },
      { id: "t4_s3", audio: "/assets/tutorial_vo/t4_s3.mp3", target: "studio.tier_pill", door: "chat", title: "Honest Hardware & Backbone Routing", body: "Inspect your active Brain, Ear, Mouth, and Reflex pipeline with enforced 64k+ output ceilings." },
      { id: "t4_s4", audio: "/assets/tutorial_vo/t4_s4.mp3", target: "studio.compare_nav", door: "compare", title: "Blind Arena & Receipt Export", body: "Run blind comparisons and export immutable JSON receipts." },
    ],
  },
  {
    id: "t5_a11y_voice_kb",
    title: "5. Voice, Accessibility, WebMCP & Companion KB",
    scene: "a11y_voice_kb",
    summary: "Direct Neural Audio Voice Orb, screen-reader passthrough, WebMCP mirror & Companion KB.",
    steps: [
      { id: "t5_s1", audio: "/assets/tutorial_vo/t5_s1.mp3", target: "studio.voice_btn", door: "chat", title: "One-Click Direct Neural Audio Voice", body: "Launch the Voice Orb with 3-layer Adaptive AEC3 and SteerSpeech 8-dial emotion controls." },
      { id: "t5_s2", audio: "/assets/tutorial_vo/t5_s2.mp3", target: "studio.settings_btn", door: "chat", title: "Blind-Friendly A11y (Alt+Shift+S & Alt+D)", body: "Toggle Screen-Reader Passthrough (strips <think> blocks) and procedural Web Audio earcons." },
      { id: "t5_s3", audio: "/assets/tutorial_vo/t5_s3.mp3", target: "studio.more_nav", door: "tools", title: "Always-Active WebMCP & Companion KB", body: "Search zero-VRAM SQLite FTS5 docs or pin canon:docs_md:v1 with 0 B SSD wear." },
      { id: "t5_s4", audio: "/assets/tutorial_vo/t5_s4.mp3", target: "studio.ephemeral_btn", door: "chat", title: "Ephemeral Chat (Ctrl+Shift+I) & Ctrl+K", body: "Use Incognito mode for zero episodic writes and Ctrl+K to jump anywhere instantaneously." },
    ],
  },
];

export function listAllTutorialAudioClips() {
  const clips = [];
  for (const t of V2_TUTORIALS) {
    for (const s of t.steps) clips.push(s.audio);
  }
  clips.push(TUTORIAL_COMPLETE_AUDIO);
  return clips;
}
