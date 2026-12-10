/**
 * KV-GraphRAG OS Live Split-Screen Arena, Deterministic Flight Recorder Scrubber & Director Hook (Wave U4).
 *
 * Single pure event-sourced reducer `reduceArenaState(events, targetMs)` drives BOTH:
 *   - LIVE mode (real dual-lane SSE streaming from POST /api/studio/arena/turn)
 *   - REPLAY / SCRUB mode (instant deterministic seeking over /api/studio/arena/traces/<run_id>)
 *
 * Exposes `window.KVLinkArenaDirector` matching `hq/scripts/record_arena_directors_cut.py`.
 */

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTok(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(Math.round(v));
}

function fmtSec(ms) {
  const s = Math.max(0, Number(ms || 0)) / 1000;
  return s >= 60 ? `${Math.floor(s / 60)}m ${(s % 60).toFixed(1)}s` : `${s.toFixed(1)}s`;
}

const MARKER_SELECTORS = {
  indexed: '[data-director="tab-indexing"]',
  graph: '[data-director="tab-graph"]',
  mem_search: '[data-director="tab-graph"]',
  reload: '[data-director="rack-vram"]',
  offload: '[data-director="rack-ram-warm"]',
  memory_edit: '[data-director="memory-w0-card"]',
  sprawl: '[data-director="lane-sprawl"]',
  pytest: '[data-director="tab-grader"]',
  grade: '[data-director="tab-grader"]',
};

export function extractArenaMarkers(events) {
  const markers = [];
  let seenIdx = false;
  let seenGraph = false;
  const seenSprawlToolsByTurn = new Set();
  (events || []).forEach((ev, idx) => {
    const type = String(ev?.type || "");
    const t_ms = Number(ev?.t_ms || 0);
    const turn_index = Number(ev?.turn_index || 0);
    const lane = String(ev?.lane || "");
    if (type === "file_indexed" && !seenIdx) {
      seenIdx = true;
      markers.push({ id: `m_${idx}_idx`, t_ms, kind: "indexed", label: "🗂 Indexed", turn_index, target_selector: MARKER_SELECTORS.indexed });
    } else if (type === "graph_built" && !seenGraph) {
      seenGraph = true;
      markers.push({ id: `m_${idx}_graph`, t_ms, kind: "graph", label: `🕸 Graph (${(ev.nodes || []).length})`, turn_index, target_selector: MARKER_SELECTORS.graph });
    } else if (type === "tool_call" && ev.name === "mem.search") {
      markers.push({ id: `m_${idx}_ms`, t_ms, kind: "mem_search", label: "🔍 mem.search", turn_index, target_selector: MARKER_SELECTORS.mem_search });
    } else if (type === "tool_result" && lane === "sprawl" && !seenSprawlToolsByTurn.has(turn_index)) {
      seenSprawlToolsByTurn.add(turn_index);
      markers.push({ id: `m_${idx}_sptool`, t_ms, kind: "sprawl", label: `🔧 Agentic ${ev.name || "tool"} T${turn_index}`, turn_index, target_selector: MARKER_SELECTORS.sprawl });
    } else if (type === "kv_reload") {
      markers.push({ id: `m_${idx}_rel`, t_ms, kind: "reload", label: `⚡ Reload ${ev.elapsed_ms ?? 0}ms`, turn_index, target_selector: MARKER_SELECTORS.reload });
    } else if (type === "kv_offload") {
      markers.push({ id: `m_${idx}_off`, t_ms, kind: "offload", label: `↓ →RAM`, turn_index, target_selector: MARKER_SELECTORS.offload });
    } else if (type === "memory_diff") {
      markers.push({ id: `m_${idx}_w0`, t_ms, kind: "memory_edit", label: `🧠 W0 rev ${ev.revision ?? ""}`, turn_index, target_selector: MARKER_SELECTORS.memory_edit });
    } else if (type === "done" && lane === "sprawl") {
      markers.push({ id: `m_${idx}_sp`, t_ms, kind: "sprawl", label: `💥 Sprawl ${fmtTok(ev.prompt_tokens)}t`, turn_index, target_selector: MARKER_SELECTORS.sprawl });
    } else if (type === "grade_result") {
      markers.push({ id: `m_${idx}_gr`, t_ms, kind: "pytest", label: ev.kvos?.passed || ev.passed ? "✅ pytest PASS" : "🧪 pytest", turn_index, target_selector: MARKER_SELECTORS.pytest });
    }
  });
  return markers;
}

/**
 * Pure event-sourced reducer: deterministically reconstructs full Arena UI state at `targetMs`.
 */
export function reduceArenaState(events, targetMs = Infinity) {
  const st = {
    indexedFiles: [],
    graphNodes: [],
    graphEdges: [],
    pulsingPaths: new Set(),
    vramBricks: [],
    ramWarmBricks: [],
    recentMountIds: new Set(),
    recentOffloadIds: new Set(),
    evictedTokensCumulative: 0,
    pagedTurns: 0,
    composeMs: 0,
    lastReloadMs: null,
    lastOffloadMs: null,
    w0: {
      revision: 0,
      tokens: 0,
      extract_ms: 0,
      sections: { turn_capsules: [], verified_facts: [], active_hypotheses: [], call_graph_links: [], ruled_out: [] },
      lastAddedIds: new Set(),
      lastUpdatedIds: new Set(),
      history: [],
    },
    raceFinish: { order: [], sprawl: null, kvos: null },
    raceStartMs: null,
    isAgenticMode: false,
    turns: [], // [{ turn_index, t_ms, message }]
    sprawl: {
      turns: [], // [{ turn_index, user, tools: [], think, content, prompt_tokens, est_prompt_tokens, completion_tokens, ttft_ms, decode_tps, cutoff, paged_out, wfg_applied, wfg_spared, nov8_hits, nov8_window, p_loop, h_top20 }]
      promptTokens: 0,
      ttftMs: 0,
      decodeTps: 0,
      cutoffs: 0,
      toolCalls: 0,
      filesRead: new Set(),
      stepTokenBurn: [],
    },
    kvos: {
      turns: [], // [{ turn_index, user, tools: [], think, content, prompt_tokens, est_prompt_tokens, completion_tokens, ttft_ms, decode_tps, cutoff, paged_out, wfg_applied, wfg_spared, nov8_hits, nov8_window, p_loop, h_top20 }]
      activeTokens: 0,
      promptTokens: 0,
      ttftMs: 0,
      decodeTps: 0,
      cutoffs: 0,
      stepTokenBurn: [],
    },
    grade: null,
    appliedCount: 0,
  };

  const ensureLaneTurn = (laneObj, turnIdx) => {
    let t = laneObj.turns.find((x) => x.turn_index === turnIdx);
    if (!t) {
      t = {
        turn_index: turnIdx,
        user: "",
        tools: [],
        think: "",
        content: "",
        prompt_tokens: 0,
        est_prompt_tokens: 0,
        completion_tokens: 0,
        ttft_ms: 0,
        decode_tps: 0,
        cutoff: false,
        paged_out: false,
        wfg_applied: 0,
        wfg_spared: 0,
        nov8_hits: 0,
        nov8_window: 12,
        p_loop: null,
        h_top20: null,
      };
      laneObj.turns.push(t);
    }
    return t;
  };

  const mergeWfgTelemetry = (lt, src) => {
    if (!lt || !src || typeof src !== "object") return;
    const nested = src.kvlink_loop && typeof src.kvlink_loop === "object" ? src.kvlink_loop : {};
    const app = Number(src.wait_governor_applied ?? nested.wait_governor_applied ?? 0);
    const spr = Number(src.wait_governor_spared_high_conf ?? nested.wait_governor_spared_high_conf ?? 0);
    const hits = Number(
      src.phase1_nov8_hits ??
        nested.phase1_nov8_hits ??
        src.loop_hits ??
        nested.loop_hits ??
        src.consec_hits ??
        nested.consec_hits ??
        0
    );
    const win = Number(src.phase1_nov8_window ?? nested.phase1_nov8_window ?? lt.nov8_window ?? 12) || 12;
    const pVal = src.p_loop ?? nested.p_loop;
    const hVal = src.h_top20 ?? nested.h_top20 ?? src.h20;
    if (app > lt.wfg_applied) lt.wfg_applied = app;
    if (spr > lt.wfg_spared) lt.wfg_spared = spr;
    if (hits > lt.nov8_hits) lt.nov8_hits = hits;
    lt.nov8_window = win;
    if (pVal !== undefined && pVal !== null && !Number.isNaN(Number(pVal))) lt.p_loop = Number(pVal);
    if (hVal !== undefined && hVal !== null && !Number.isNaN(Number(hVal))) lt.h_top20 = Number(hVal);
  };

  for (const ev of events || []) {
    const tMs = Number(ev?.t_ms || 0);
    if (tMs > targetMs) break;
    st.appliedCount += 1;
    const type = String(ev?.type || "");
    const turnIdx = Number(ev?.turn_index || 1);
    const lane = String(ev?.lane || "");

    if (type === "file_indexed") {
      st.indexedFiles.push({
        ...ev,
        tokens: Number(ev.tokens ?? ev.est_tokens ?? 0),
        parse_ms: Number(ev.parse_ms ?? 0),
      });
    } else if (type === "graph_built") {
      st.graphNodes = Array.isArray(ev.nodes)
        ? ev.nodes.map((n) => ({ ...n, path: n.path || n.id, residency: n.residency || "INDEXED" }))
        : [];
      st.graphEdges = Array.isArray(ev.edges)
        ? ev.edges.map((e) => ({
            ...e,
            src: e.src || e.source || e.from,
            dst: e.dst || e.target || e.to,
          }))
        : [];
    } else if (type === "user_turn" || type === "turn_start") {
      if (st.raceStartMs === null) st.raceStartMs = tMs;
      const m = String(
        ev.message ||
          (ev.short_title ? `[${ev.task_id || ev.subsystem || `Turn ${turnIdx}`}] ${ev.short_title}` : ev.prompt_preview || "")
      );
      if (!st.turns.some((x) => x.turn_index === turnIdx)) {
        st.turns.push({ turn_index: turnIdx, t_ms: tMs, message: m });
      }
      if (!lane || lane === "sprawl") ensureLaneTurn(st.sprawl, turnIdx).user = m;
      if (!lane || lane === "kvos") {
        // Prior KV-OS turns are paged out to Audit DB / RAM once a new turn begins
        for (const prevT of st.kvos.turns) {
          if (prevT.turn_index < turnIdx) prevT.paged_out = true;
        }
        ensureLaneTurn(st.kvos, turnIdx).user = m;
      }
    } else if (type === "race_finish") {
      const fin = {
        lane: lane || ev.lane || "kvos",
        rank: Number(ev.rank || st.raceFinish.order.length + 1),
        finish_t_ms: Number(ev.finish_t_ms ?? tMs),
        total_wall_s: Number(ev.total_wall_s || 0),
      };
      st.raceFinish.order.push(fin);
      if (fin.lane === "sprawl") st.raceFinish.sprawl = fin;
      if (fin.lane === "kvos") st.raceFinish.kvos = fin;
    } else if (type === "rack_diff") {
      const normBrick = (x) => ({
        id: x.id || x.label || x.title || "brick",
        title: x.title || x.label || x.id || "brick",
        file: x.file || (Array.isArray(x.paths) && x.paths[0]) || x.label || null,
        tokens: Number(x.tokens || 0),
        tier: x.tier || (x.subsystem ? "T1" : "T1"),
      });
      if (Array.isArray(ev.kept)) {
        st.vramBricks = ev.kept.map(normBrick);
      } else {
        const offIds = new Set((ev.offloaded || []).map((x) => x.id));
        if (Array.isArray(ev.mounted) && ev.mounted.length > 0) {
          st.vramBricks = ev.mounted.map(normBrick);
        } else if (offIds.size > 0) {
          st.vramBricks = st.vramBricks.filter((b) => !offIds.has(b.id));
        }
      }
      if (Array.isArray(ev.ram_warm)) {
        st.ramWarmBricks = ev.ram_warm.map(normBrick);
      }
      st.recentMountIds = new Set((ev.mounted || []).map((x) => x.id));
      st.recentOffloadIds = new Set((ev.offloaded || []).map((x) => x.id));
      if (ev.active_tokens !== undefined) st.kvos.activeTokens = Number(ev.active_tokens || 0);
      if (ev.evicted_tokens_cumulative !== undefined) st.evictedTokensCumulative = Number(ev.evicted_tokens_cumulative || 0);
      if (ev.paged_turns !== undefined) st.pagedTurns = Number(ev.paged_turns || 0);
      if (ev.compose_ms !== undefined && Number(ev.compose_ms) > 0) st.composeMs = Number(ev.compose_ms);
      // Sync live residency onto graph nodes
      const vramFiles = new Set([
        ...st.vramBricks.map((b) => b.file).filter(Boolean),
        ...(Array.isArray(ev.active_graph_nodes) ? ev.active_graph_nodes : []),
      ]);
      const ramFiles = new Set(st.ramWarmBricks.map((b) => b.file).filter(Boolean));
      for (const n of st.graphNodes) {
        if (vramFiles.has(n.path) || vramFiles.has(n.id)) n.residency = "VRAM_ACTIVE";
        else if (ramFiles.has(n.path) || ramFiles.has(n.id)) n.residency = "RAM_WARM";
        else n.residency = "INDEXED";
      }
    } else if (type === "kv_reload") {
      st.lastReloadMs = Number(ev.elapsed_ms ?? ev.reload_ms ?? 0);
      if (ev.brick_id) st.recentMountIds.add(ev.brick_id);
      if (ev.brick_label) st.recentMountIds.add(ev.brick_label);
    } else if (type === "kv_offload") {
      st.lastOffloadMs = Number(ev.elapsed_ms ?? ev.offload_ms ?? 0);
      st.recentOffloadIds = new Set(ev.ids || (ev.helios_resp?.offloaded || []));
    } else if (type === "memory_diff") {
      const snap = ev.snapshot || {};
      st.w0.revision = Number(ev.revision ?? snap.revision ?? st.w0.revision + 1);
      st.w0.tokens = Number(ev.tokens ?? snap.tokens ?? st.w0.tokens);
      st.w0.extract_ms = Number(ev.extract_ms ?? st.w0.extract_ms);
      const sec = snap.sections || (snap.verified_facts || snap.active_hypotheses || snap.turn_capsules ? snap : null);
      if (sec) st.w0.sections = sec;
      st.w0.lastAddedIds = new Set(
        (ev.added || []).map((a) => a.id).concat((ev.resolved || []).map((r) => (typeof r.to === "string" ? r.to : r.to?.id)).filter(Boolean))
      );
      st.w0.lastUpdatedIds = new Set((ev.updated || []).map((u) => u.after?.id).filter(Boolean));
      st.w0.history.push({ t_ms: tMs, revision: st.w0.revision, added: (ev.added || []).length, updated: (ev.updated || []).length, resolved: (ev.resolved || []).length, removed: (ev.removed || []).length });
      if (ev.turn_summary || ev.compression_x || ev.raw_turn_tokens) {
        const kt = ensureLaneTurn(st.kvos, turnIdx);
        kt.microCompact = {
          authored_by: ev.authored_by || "model",
          turn_summary: String(ev.turn_summary || ""),
          raw_turn_tokens: Number(ev.raw_turn_tokens || 0),
          tokens: Number(ev.tokens || st.w0.tokens || 0),
          compression_x: Number(ev.compression_x || 0),
        };
      }
    } else if (type === "tool_call") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      const lt = ensureLaneTurn(target, turnIdx);
      lt.tools.push({ name: ev.name, args: ev.arguments || ev.args || {}, ok: null });
    } else if (type === "tool_result") {
      if (lane === "sprawl") {
        st.isAgenticMode = true;
        const lt = ensureLaneTurn(st.sprawl, turnIdx);
        lt.tools.push({
          name: ev.name || ev.tool_name || "tool",
          step_index: Number(ev.step_index || lt.tools.length + 1),
          args: ev.args || {},
          summary: String(ev.summary || ""),
          tool_note: String(ev.tool_note || ""),
          elapsed_ms: Number(ev.elapsed_ms || 0),
          est_prompt_tokens: Number(ev.est_prompt_tokens || 0),
          ok: ev.ok !== undefined ? Boolean(ev.ok) : !ev.error,
        });
        if (ev.est_prompt_tokens) {
          const est = Number(ev.est_prompt_tokens);
          lt.est_prompt_tokens = Math.max(lt.est_prompt_tokens || 0, est);
          lt.prompt_tokens = Math.max(lt.prompt_tokens, est);
          st.sprawl.promptTokens = Math.max(st.sprawl.promptTokens, est);
          st.sprawl.stepTokenBurn.push({
            label: `T${turnIdx}·S${Number(ev.step_index || lt.tools.length)}`,
            tool: String(ev.name || ev.tool_name || "tool"),
            turn_index: turnIdx,
            step_index: Number(ev.step_index || lt.tools.length),
            tokens: est,
            kind: "tool_step",
          });
        }
        st.sprawl.toolCalls += 1;
        if (Array.isArray(ev.files_read)) {
          ev.files_read.forEach((f) => st.sprawl.filesRead.add(String(f)));
        }
      } else {
        const kt = ensureLaneTurn(st.kvos, turnIdx);
        const lastT = [...kt.tools].reverse().find((x) => x.name === (ev.tool_name || ev.name));
        if (lastT) lastT.ok = ev.ok !== undefined ? Boolean(ev.ok) : !ev.error;
        if ((ev.tool_name || ev.name) === "mem.search") {
          if (Array.isArray(ev.result?.hits)) {
            st.pulsingPaths = new Set(ev.result.hits.map((h) => h.path));
          } else if (Array.isArray(ev.selected)) {
            st.pulsingPaths = new Set(ev.selected);
          }
        }
      }
    } else if (type === "ttft") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      const lt = ensureLaneTurn(target, turnIdx);
      if (ev.ttft_ms !== undefined && ev.ttft_ms !== null) {
        lt.ttft_ms = Number(ev.ttft_ms);
        target.ttftMs = Number(ev.ttft_ms);
      }
      if (ev.prompt_tokens) {
        lt.prompt_tokens = Number(ev.prompt_tokens);
        target.promptTokens = Number(ev.prompt_tokens);
      }
    } else if (type === "loop_telemetry" || type === "entropy") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      const lt = ensureLaneTurn(target, turnIdx);
      mergeWfgTelemetry(lt, ev);
    } else if (type === "think") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      ensureLaneTurn(target, turnIdx).think += String(ev.delta || "");
    } else if (type === "content") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      ensureLaneTurn(target, turnIdx).content += String(ev.delta || "");
    } else if (type === "done") {
      const target = lane === "sprawl" ? st.sprawl : st.kvos;
      const lt = ensureLaneTurn(target, turnIdx);
      mergeWfgTelemetry(lt, ev);
      if (ev.paged_out !== undefined) {
        lt.paged_out = Boolean(ev.paged_out);
      }
      if (ev.prompt_tokens) {
        const pt = Number(ev.prompt_tokens);
        lt.prompt_tokens = pt;
        lt.est_prompt_tokens = Math.max(lt.est_prompt_tokens || 0, pt);
        target.promptTokens = pt;
        const alreadyHasTurnBurn = target.stepTokenBurn.some(
          (b) => b.turn_index === turnIdx && b.kind === "turn_done"
        );
        if (!alreadyHasTurnBurn) {
          target.stepTokenBurn.push({
            label: `T${turnIdx}`,
            tool: lane === "kvos" ? "kv-os" : "prompt",
            turn_index: turnIdx,
            step_index: target.stepTokenBurn.length + 1,
            tokens: lane === "kvos" ? Math.max(st.kvos.activeTokens || 0, pt) : pt,
            kind: "turn_done",
          });
        }
      }
      if (ev.completion_tokens !== undefined) lt.completion_tokens = Number(ev.completion_tokens || 0);
      if (ev.ttft_ms !== undefined && ev.ttft_ms !== null) {
        lt.ttft_ms = Number(ev.ttft_ms);
        target.ttftMs = Number(ev.ttft_ms);
      }
      if (ev.decode_tps) {
        lt.decode_tps = Number(ev.decode_tps);
        target.decodeTps = Number(ev.decode_tps);
      }
      if (ev.cutoff) {
        lt.cutoff = true;
        target.cutoffs += 1;
      }
    } else if (type === "grade_result") {
      if (ev.lane === "sprawl" || ev.lane === "kvos") {
        if (!st.grade || !Array.isArray(st.grade.perTurn)) {
          st.grade = { perTurn: [], sprawl: { passed: 0, total: 0 }, kvos: { passed: 0, total: 0 } };
        }
        st.grade.perTurn.push(ev);
        const bucket = st.grade[ev.lane];
        bucket.total += 1;
        if (ev.passed) bucket.passed += 1;
      } else {
        st.grade = ev;
      }
    }
  }

  return st;
}

function renderMiniAstGraphSvg(nodes, edges, pulsingPaths, compact = true) {
  const w = compact ? 360 : 720;
  const h = compact ? 150 : 340;
  if (!nodes || !nodes.length) {
    return `<div class="muted-label" style="font-size:11px;padding:12px;">Click <strong>🗂 Capture Index</strong> or load a Flight Recorder trace to visualize live AST dependency residency.</div>`;
  }
  const subset = nodes.slice(0, compact ? 16 : 36);
  const pos = new Map();
  const cx = w / 2;
  const cy = h / 2;
  const rx = w * 0.39;
  const ry = h * 0.36;
  subset.forEach((n, idx) => {
    const angle = (idx / Math.max(1, subset.length)) * Math.PI * 2 - Math.PI / 2;
    pos.set(n.id, { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry, node: n });
  });

  const edgeSvg = (edges || [])
    .filter((e) => pos.has(e.src) && pos.has(e.dst))
    .map((e) => {
      const a = pos.get(e.src);
      const b = pos.get(e.dst);
      const hot = pulsingPaths?.has(a.node.path) || pulsingPaths?.has(b.node.path);
      return `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" class="arena-graph-edge ${hot ? "pulse" : ""}" />`;
    })
    .join("");

  const nodeSvg = subset
    .map((n) => {
      const p = pos.get(n.id);
      const cls =
        n.residency === "VRAM_ACTIVE"
          ? "node-vram"
          : n.residency === "RAM_WARM"
            ? "node-ram"
            : "node-disk";
      const r = compact ? 6 : 9;
      const lbl = String(n.label || n.path || "").slice(0, compact ? 14 : 22);
      return `
        <g class="arena-graph-node ${cls}" transform="translate(${p.x.toFixed(1)},${p.y.toFixed(1)})">
          <circle r="${r}"><title>${esc(`${n.path} · ${n.residency} · ${n.tokens}t`)}</title></circle>
          <text y="${r + 10}" text-anchor="middle">${esc(lbl)}</text>
        </g>
      `;
    })
    .join("");

  return `<svg class="arena-graph-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Live AST Dependency Graph">${edgeSvg}${nodeSvg}</svg>`;
}

export function mountArenaPanel(sdk, hostEl, { onActivateArenaTab } = {}) {
  let mode = "live"; // "live" | "replay"
  let activeSubTab = "arena"; // arena | indexing | graph | rack | memory | inspector | grader
  let runId = "";
  let traceMeta = { model_id: "WARMIND-Qwen4-35B-A3B", helios_commit: "live", scenario: "custom" };
  let events = [];
  let markers = [];
  let totalMs = 0;
  let currentMs = 0;
  let playing = false;
  let speed = 1;
  let rafId = null;
  let lastFrameTs = 0;
  let runningTurn = false;
  let autonomousKvOs = true;
  let scenarios = [];
  let savedTraces = [];
  let statusMsg = "Ready · 100% real telemetry (64k floor)";
  let showIntro = false;
  const expandedTurns = new Set();

  hostEl.innerHTML = `
    <div class="arena-root">
      <!-- Top Control & Sub-Tab Bar -->
      <div class="arena-topbar">
        <div class="arena-subtabs" role="tablist">
          <button class="arena-subtab active" data-director="tab-arena" data-arena-tab="arena">⚡ Split Arena</button>
          <button class="arena-subtab" data-director="tab-indexing" data-arena-tab="indexing">🗂 File Indexing</button>
          <button class="arena-subtab" data-director="tab-graph" data-arena-tab="graph">🕸 AST Graph</button>
          <button class="arena-subtab" data-director="tab-rack" data-arena-tab="rack">📦 KV Rack</button>
          <button class="arena-subtab" data-director="tab-memory" data-arena-tab="memory">🧠 W0 Memory</button>
          <button class="arena-subtab" data-director="tab-inspector" data-arena-tab="inspector">🧬 Inspector</button>
          <button class="arena-subtab" data-director="tab-grader" data-arena-tab="grader">🧪 Grader (pytest)</button>
        </div>
        <div class="arena-top-actions">
          <select id="arena-trace-select" class="select-compact" title="Load a real recorded Flight Recorder trace for instant replay/scrubbing">
            <option value="">● Live Session</option>
          </select>
          <button id="arena-btn-load-json" class="btn btn-xs" title="Load any Flight Recorder JSON trace directly into Studio Replay">📂 JSON</button>
          <input id="arena-file-input" type="file" accept=".json,application/json" style="display:none" />
          <select id="arena-scenario-select" class="select-compact" title="Load a verified benchmark preset prompt">
            <option value="">Preset Scenario…</option>
          </select>
          <button id="arena-btn-race" class="btn btn-xs btn-accent" data-director="btn-race" title="Run full-speed unsynchronized multi-turn race (zero inter-turn barriers)">🏁 Race</button>
          <label class="arena-toggle" title="Auto-approve workspace-safe mem.search, kv.update_memory & RAM offload/reload (NVMe stays confirm-gated)">
            <input id="arena-auto-chk" type="checkbox" checked />
            <span>Autonomous KV-OS</span>
          </label>
          <button id="arena-btn-index" class="btn btn-xs" title="Capture live workspace file indexing & AST graph snapshot (0 GPU cost)">🗂 Index</button>
          <button id="arena-btn-grade" class="btn btn-xs btn-emerald" data-director="btn-grade" title="Run real pytest grader">🧪 Grade</button>
          <button id="arena-btn-intro" class="btn btn-xs" data-director="btn-intro" title="Toggle 5-second Story Intro card">🎬 Intro</button>
          <button id="arena-btn-wide" class="btn btn-xs" data-director="btn-wide" title="Toggle full-width Cinema Mode (collapses left sidebar)">⤢ Wide</button>
          <button id="arena-btn-reset" class="btn btn-xs btn-danger" title="Reset both lanes & W0 working memory for a fresh take">↺ Reset Take</button>
        </div>
      </div>

      <!-- 4-Metric Live Comparison HUD -->
      <div id="arena-hud" class="arena-hud"></div>

      <!-- Synchronized Multi-Tab Body -->
      <div id="arena-body" class="arena-body"></div>

      <!-- Live Composer Strip -->
      <div class="arena-composer">
        <input id="arena-prompt-input" class="input-compact arena-prompt-input" placeholder="Send the exact same prompt to Standard Append-Only Chat (Left) vs KV-GraphRAG OS (Right)…" />
        <button id="arena-btn-send" class="btn btn-xs btn-accent">⚡ Run Dual-Lane Turn</button>
      </div>

      <!-- Bottom Flight Recorder Timeline Scrubber & Turn Audit Strip -->
      <div class="arena-scrubber-bar">
        <div class="arena-scrubber-top">
          <div class="arena-scrubber-left">
            <span id="arena-mode-pill" class="badge badge-emerald">● LIVE</span>
            <button id="arena-btn-play" class="btn btn-xs" data-director="btn-play" title="Play / Pause Flight Recorder replay">▶ Play</button>
            <select id="arena-speed-select" class="select-compact" title="Honest playback speed multiplier">
              <option value="1">1× real-time</option>
              <option value="2">2× speed</option>
              <option value="4">4× speed</option>
              <option value="8">8× speed</option>
            </select>
            <span id="arena-time-readout" class="arena-mono">0.0s / 0.0s</span>
          </div>
          <div id="arena-turn-chapters" class="arena-turn-chapters"></div>
          <span id="arena-status-txt" class="muted-label" style="font-size:10.5px;"></span>
        </div>
        <div id="arena-scrubber-track" class="arena-scrubber-track" data-director="scrubber-track" title="Drag or click to time-travel scrub across all Arena tabs">
          <div id="arena-scrubber-fill" class="arena-scrubber-fill" style="width:0%"></div>
          <div id="arena-scrubber-thumb" class="arena-scrubber-thumb" style="left:0%"></div>
          <div id="arena-scrubber-markers" class="arena-scrubber-markers"></div>
        </div>
      </div>
    </div>
  `;

  const hudEl = hostEl.querySelector("#arena-hud");
  const bodyEl = hostEl.querySelector("#arena-body");
  const modePill = hostEl.querySelector("#arena-mode-pill");
  const playBtn = hostEl.querySelector("#arena-btn-play");
  const speedSel = hostEl.querySelector("#arena-speed-select");
  const timeEl = hostEl.querySelector("#arena-time-readout");
  const chaptersEl = hostEl.querySelector("#arena-turn-chapters");
  const statusEl = hostEl.querySelector("#arena-status-txt");
  const trackEl = hostEl.querySelector("#arena-scrubber-track");
  const fillEl = hostEl.querySelector("#arena-scrubber-fill");
  const thumbEl = hostEl.querySelector("#arena-scrubber-thumb");
  const markersEl = hostEl.querySelector("#arena-scrubber-markers");
  const traceSel = hostEl.querySelector("#arena-trace-select");
  const scenarioSel = hostEl.querySelector("#arena-scenario-select");
  const promptInput = hostEl.querySelector("#arena-prompt-input");
  const sendBtn = hostEl.querySelector("#arena-btn-send");

  function stopPlayback() {
    playing = false;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (playBtn) playBtn.textContent = "▶ Play";
  }

  function stepPlayback(nowTs) {
    if (!playing) return;
    if (!lastFrameTs) lastFrameTs = nowTs;
    const dt = Math.min(120, nowTs - lastFrameTs) * speed;
    lastFrameTs = nowTs;
    currentMs = Math.min(totalMs, currentMs + dt);
    render();
    if (currentMs >= totalMs) {
      stopPlayback();
      return;
    }
    rafId = requestAnimationFrame(stepPlayback);
  }

  function startPlayback(mult = null) {
    if (mult !== null && mult !== undefined) {
      speed = Math.max(0.5, Number(mult) || 1);
      if (speedSel) speedSel.value = String(speed);
    }
    if (totalMs <= 0) return;
    if (currentMs >= totalMs) currentMs = 0;
    mode = "replay";
    playing = true;
    lastFrameTs = 0;
    if (playBtn) playBtn.textContent = "⏸ Pause";
    rafId = requestAnimationFrame(stepPlayback);
    renderScrubberChrome();
  }

  function selectSubTab(tabId) {
    const valid = new Set(["arena", "indexing", "graph", "rack", "memory", "inspector", "grader"]);
    const next = valid.has(tabId) ? tabId : "arena";
    activeSubTab = next;
    hostEl.querySelectorAll(".arena-subtab").forEach((b) => {
      b.classList.toggle("active", b.dataset.arenaTab === next);
    });
    render();
    return true;
  }

  function renderW0CardHtml(w0, compact = false) {
    const secs = w0.sections || {};
    const names = [
      ["turn_capsules", "Micro-Compact Capsules"],
      ["verified_facts", "Verified Facts"],
      ["active_hypotheses", "Active Hypotheses"],
      ["call_graph_links", "Call-Graph Links"],
      ["ruled_out", "Ruled-Out"],
    ];
    const secHtml = names
      .map(([k, lbl]) => {
        const items = Array.isArray(secs[k]) ? secs[k] : [];
        const rows = items.length
          ? items
              .slice(0, compact ? 3 : 12)
              .map((it) => {
                const isAdd = w0.lastAddedIds?.has(it.id);
                const isUpd = w0.lastUpdatedIds?.has(it.id);
                const cls = isAdd ? "w0-added" : isUpd ? "w0-updated" : "";
                return `<div class="w0-item ${cls}"><code>${esc(it.id)}</code> ${esc(it.text)}${it.source_file ? ` <span class="muted-label">[${esc(it.source_file)}]</span>` : ""}</div>`;
              })
              .join("")
          : `<div class="muted-label" style="font-size:10px;">(none)</div>`;
        return `<div class="w0-sec"><div class="w0-sec-hdr">${esc(lbl)} (${items.length})</div>${rows}</div>`;
      })
      .join("");
    return `
      <div class="arena-card arena-w0-card" data-director="memory-w0-card">
        <div class="arena-card-hdr">
          <span>🧠 Working Memory (W0 · In-KV)</span>
          <span class="badge badge-emerald">rev ${esc(w0.revision)} · ${esc(w0.tokens)}t${w0.extract_ms ? ` · ${esc(w0.extract_ms)}ms` : ""}</span>
        </div>
        <div class="w0-grid ${compact ? "compact" : ""}">${secHtml}</div>
      </div>
    `;
  }

  function renderRackCardHtml(st, compact = false) {
    const vramHtml = st.vramBricks.length
      ? st.vramBricks
          .map((b) => {
            const isNew = st.recentMountIds?.has(b.id);
            const srcBadge =
              b.source === "ram_reload"
                ? `<span class="badge badge-emerald">⚡ RELOAD ${esc(b.reload_ms ?? 0)}ms</span>`
                : `<span class="badge badge-${esc(b.tier || "T1")}">${esc(b.tier || "T1")}</span>`;
            return `
              <div class="arena-brick-chip ${isNew ? "slide-in-up" : ""}">
                <span><strong>${esc(b.title || b.id)}</strong> <span class="muted-label">${fmtTok(b.tokens)}t</span></span>
                <span class="arena-chip-right">${srcBadge}</span>
              </div>
            `;
          })
          .join("")
      : `<div class="muted-label" style="font-size:10.5px;">No active VRAM bricks yet.</div>`;

    const ramHtml = st.ramWarmBricks.length
      ? st.ramWarmBricks
          .map((b) => {
            const isNew = st.recentOffloadIds?.has(b.id);
            return `
              <div class="arena-brick-chip ram-warm ${isNew ? "slide-in-down" : ""}">
                <span><strong>${esc(b.title || b.id)}</strong> <span class="muted-label">${fmtTok(b.tokens)}t</span></span>
                <span class="badge badge-warn">0 Attn</span>
              </div>
            `;
          })
          .join("")
      : `<div class="muted-label" style="font-size:10.5px;">RAM Warm pool empty (0 Attn tok).</div>`;

    return `
      <div class="arena-rack-wrap ${compact ? "compact" : ""}">
        <div class="arena-card" data-director="rack-vram">
          <div class="arena-card-hdr">
            <span>⚡ VRAM Active Bus</span>
            <span class="badge badge-emerald">${st.vramBricks.length}b · ${fmtTok(st.kvos.activeTokens)}t</span>
          </div>
          <div class="arena-brick-stack">${vramHtml}</div>
        </div>
        <div class="arena-card" data-director="rack-ram-warm">
          <div class="arena-card-hdr">
            <span>🧊 RAM Warm Pool (0 Attn tok)</span>
            <span class="badge badge-warn">${st.ramWarmBricks.length}b${st.lastOffloadMs ? ` · →RAM ${st.lastOffloadMs}ms` : ""}</span>
          </div>
          <div class="arena-brick-stack">${ramHtml}</div>
        </div>
      </div>
    `;
  }

  function renderScrubberChrome(reduced = null) {
    const pct = totalMs > 0 ? Math.max(0, Math.min(100, (currentMs / totalMs) * 100)) : 0;
    if (fillEl) fillEl.style.width = `${pct.toFixed(2)}%`;
    if (thumbEl) thumbEl.style.left = `${pct.toFixed(2)}%`;
    if (timeEl) timeEl.textContent = `${fmtSec(currentMs)} / ${fmtSec(totalMs)}`;
    if (modePill) {
      if (mode === "replay") {
        modePill.className = "badge badge-T1";
        modePill.textContent = `⏯ REPLAY · ${runId || "trace"} · ${speed}×`;
      } else {
        modePill.className = "badge badge-emerald";
        modePill.textContent = `● LIVE · ${traceMeta.model_id || "Helios"}`;
      }
    }
    if (statusEl) statusEl.textContent = statusMsg;

    if (markersEl) {
      let lastPct = -2;
      markersEl.innerHTML = markers
        .map((m, idx) => {
          const rawPct = totalMs > 0 ? Math.max(0, Math.min(100, (m.t_ms / totalMs) * 100)) : 0;
          const mp = Math.min(99.2, Math.max(rawPct, lastPct + 1.4));
          lastPct = mp;
          return `<button class="arena-marker-dot kind-${esc(m.kind)}" style="left:${mp.toFixed(2)}%" data-marker-idx="${idx}" title="${esc(`${m.label} @ ${fmtSec(m.t_ms)}`)}"></button>`;
        })
        .join("");
      markersEl.querySelectorAll("[data-marker-idx]").forEach((btn) => {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const m = markers[Number(btn.dataset.markerIdx)];
          if (m) {
            stopPlayback();
            mode = "replay";
            currentMs = m.t_ms;
            render();
          }
        });
      });
    }

    if (chaptersEl && reduced) {
      chaptersEl.innerHTML = reduced.turns.length
        ? reduced.turns
            .map(
              (t) =>
                `<button class="btn btn-xs" data-director="turn-row-${esc(t.turn_index)}" data-jump-turn="${esc(t.t_ms)}" title="Rewind UI to Turn ${esc(t.turn_index)}: ${esc(t.message)}">T${esc(t.turn_index)}</button>`
            )
            .join("")
        : `<span class="muted-label" style="font-size:10.5px;">Turn Audit DB: 0 turns (0 VRAM tok)</span>`;
      chaptersEl.querySelectorAll("[data-jump-turn]").forEach((b) => {
        b.addEventListener("click", () => {
          stopPlayback();
          mode = "replay";
          currentMs = Number(b.dataset.jumpTurn || 0);
          render();
        });
      });
    }
  }

  function render() {
    const targetMs = mode === "live" ? Infinity : currentMs;
    const st = reduceArenaState(events, targetMs);
    const spTok = Math.max(0, st.sprawl.promptTokens);
    const kvTok = Math.max(0, st.kvos.activeTokens || st.kvos.promptTokens);
    const maxTok = Math.max(spTok, kvTok, 1000);
    const savePct = spTok > 0 ? Math.round(((spTok - kvTok) / spTok) * 100) : 0;
    const gradeVerdict = st.grade
      ? Array.isArray(st.grade.perTurn)
        ? `<span class="badge badge-emerald">KV-OS ${st.grade.kvos.passed}/${st.grade.kvos.total} PASS</span>`
        : st.grade.kvos?.passed
          ? `<span class="badge badge-emerald">✓ pytest PASS</span>`
          : `<span class="badge badge-danger">✗ pytest FAIL</span>`
      : `<span class="badge">64k floor · ${st.kvos.cutoffs} cut</span>`;

    const isAgentic = Boolean(st.isAgenticMode || traceMeta.demo_mode === "agentic_vs_kvos");
    const spLabelShort = isAgentic ? "Agentic" : "Sprawl";
    const raceBanner =
      st.raceFinish.order.length > 0
        ? st.raceFinish.order
            .map((f) => `${f.rank === 1 ? "🏁 1ST" : "#2"} ${f.lane === "kvos" ? "KV-OS" : spLabelShort} ${f.total_wall_s.toFixed(1)}s`)
            .join(" · ")
        : `${esc(traceMeta.model_id || "Helios")} · ${events.length} trace events`;

    hudEl.innerHTML = `
      <div class="arena-hud-tile">
        <div class="arena-hud-lbl">Active Attention Context</div>
        <div class="arena-hud-bars">
          <div class="arena-hud-bar-row"><span>${spLabelShort}</span><div class="arena-mini-track"><div class="arena-mini-fill fill-sprawl" style="width:${Math.min(100, (spTok / maxTok) * 100).toFixed(1)}%"></div></div><strong>${fmtTok(spTok)}t</strong></div>
          <div class="arena-hud-bar-row"><span>KV-OS</span><div class="arena-mini-track"><div class="arena-mini-fill fill-kvos" style="width:${Math.min(100, (kvTok / maxTok) * 100).toFixed(1)}%"></div></div><strong>${fmtTok(kvTok)}t${savePct > 0 ? ` (-${savePct}%)` : ""}</strong></div>
        </div>
      </div>
      <div class="arena-hud-tile">
        <div class="arena-hud-lbl">${isAgentic ? "Reclaimed &amp; Agentic Overhead" : "Reclaimed Dead Context"}</div>
        <div class="arena-hud-val">${fmtTok(st.evictedTokensCumulative)} tok</div>
        <div class="muted-label" style="font-size:10.5px;">${isAgentic ? `${st.sprawl.toolCalls} tool calls · ${st.sprawl.filesRead.size} files read vs 0 tool loops` : `${st.pagedTurns} paged turn(s) · Durable Audit DB (0 VRAM)`}</div>
      </div>
      <div class="arena-hud-tile">
        <div class="arena-hud-lbl">Real Latency Breakdown</div>
        <div class="arena-hud-val">${spLabelShort} ${Math.round(st.sprawl.ttftMs || 0)}ms vs KV-OS ${Math.round(st.kvos.ttftMs || 0)}ms</div>
        <div class="muted-label" style="font-size:10.5px;">Compose ${Number(st.composeMs || 0).toFixed(1)}ms · W0 ${Number(st.w0.extract_ms || 0).toFixed(1)}ms${st.lastReloadMs !== null ? ` · Reload ${st.lastReloadMs}ms` : ""}</div>
      </div>
      <div class="arena-hud-tile">
        <div class="arena-hud-lbl">Throughput &amp; Verdict</div>
        <div class="arena-hud-val">${Number(st.kvos.decodeTps || 0).toFixed(1)} tok/s · ${gradeVerdict}</div>
        <div class="muted-label" style="font-size:10.5px;">${esc(raceBanner)}</div>
      </div>
    `;

    if (activeSubTab === "arena") {
      const renderSprawlToolsHtml = (tools) => {
        if (!Array.isArray(tools) || !tools.length) return "";
        const iconFor = (n) => (n === "grep_code" ? "🔍" : n === "read_file" ? "📄" : n === "list_files" ? "📁" : "🔧");
        return `
          <div class="arena-agentic-tools" data-director="agentic-tools">
            ${tools
              .map((tl) => {
                const argStr = String(tl.args?.path || tl.args?.pattern || tl.args?.subdir || "");
                let sumClean = String(tl.summary || "").trim();
                if (argStr && sumClean.startsWith(argStr)) {
                  sumClean = sumClean.slice(argStr.length).replace(/^[\s(]+/, "").replace(/\)$/, "").trim();
                }
                const label = `${iconFor(tl.name)} <strong>${esc(tl.name)}</strong>${argStr ? `(${esc(argStr)})` : ""}`;
                const right = `${sumClean ? `${esc(sumClean)} · ` : ""}${tl.est_prompt_tokens ? `<span class="arena-tool-tok">~${fmtTok(tl.est_prompt_tokens)}t</span>` : ""}`;
                return `<div class="arena-tool-row"><span class="arena-tool-left" title="${esc(`${tl.name}(${argStr})`)}">${label}</span><span class="arena-tool-right">${right}</span></div>`;
              })
              .join("")}
          </div>
        `;
      };

      const renderWfgTurnBadge = (t) => {
        const app = Number(t?.wfg_applied || 0);
        const spr = Number(t?.wfg_spared || 0);
        const hits = Number(t?.nov8_hits || 0);
        const win = Number(t?.nov8_window || 12);
        if (!app && !spr && !hits) return "";
        const bits = [];
        if (app > 0) bits.push(`${app} applied`);
        if (spr > 0) bits.push(`${spr} spared`);
        if (hits > 0) bits.push(`${hits}/${win}`);
        const cls = app > 0 ? "badge-warn" : spr > 0 ? "badge-emerald" : "badge-T1";
        const tip = `R1-0 Wait-Frequency Governor · applied=${app} · spared_high_conf=${spr} · hits=${hits}/${win}${t.p_loop !== null && t.p_loop !== undefined ? ` · p_loop=${Number(t.p_loop).toFixed(2)}` : ""}`;
        return `<span class="badge ${cls} arena-wfg-pill" title="${esc(tip)}">R1-0 WFG${bits.length ? ` · ${esc(bits.join(" · "))}` : ""}</span>`;
      };

      const renderSprawlTapeHtml = (state) => {
        const spTurns = state.sprawl.turns || [];
        const kvTurns = state.kvos.turns || [];
        const vramBricks = state.vramBricks || [];
        const ramBricks = state.ramWarmBricks || [];
        const spSteps = state.sprawl.stepTokenBurn || [];
        const kvSteps = state.kvos.stepTokenBurn || [];

        const spTapeBlocks = spTurns.length
          ? spTurns
              .map((t, idx) => {
                const toks = Number(t.prompt_tokens || t.est_prompt_tokens || 0);
                const isDeadStacked = idx < spTurns.length - 1;
                const cls = isDeadStacked ? "tape-seg-sprawl-dead" : "tape-seg-sprawl-live";
                const grow = Math.max(400, toks || 1000);
                const tip = `Standard Turn ${t.turn_index} · ${toks.toLocaleString()}t prompt (${isDeadStacked ? "dead turn STILL IN PROMPT" : "active turn"})`;
                return `<span class="tape-seg ${cls}" style="flex:${grow} 1 54px;" title="${esc(tip)}">T${esc(t.turn_index)} ${toks ? `· ${esc(fmtTok(toks))}` : ""}</span>`;
              })
              .join("")
          : `<span class="tape-seg-idle">Awaiting turns…</span>`;

        const kvBlocks = [];
        kvTurns.forEach((t, idx) => {
          const isPaged = Boolean(t.paged_out || idx < kvTurns.length - 1);
          if (isPaged) {
            const rawT = Number(t.microCompact?.raw_turn_tokens || t.prompt_tokens || 0);
            const tip = `KV-OS Turn ${t.turn_index} paged_out=true → Audit DB / RAM (0 VRAM tok${rawT ? `, reclaimed ${rawT.toLocaleString()}t` : ""})`;
            kvBlocks.push(
              `<span class="tape-seg tape-seg-paged" style="flex:1 0 56px;" title="${esc(tip)}">☁ T${esc(t.turn_index)} RAM</span>`
            );
          }
        });
        if (state.w0.tokens > 0 || state.w0.revision > 0) {
          kvBlocks.push(
            `<span class="tape-seg tape-seg-w0" style="flex:${Math.max(400, state.w0.tokens)} 1 56px;" title="${esc(`W0 Working Memory · rev ${state.w0.revision} · ${state.w0.tokens}t`)}">🧠 W0 ${esc(state.w0.tokens)}t</span>`
          );
        }
        vramBricks.slice(0, 6).forEach((b) => {
          const bt = Number(b.tokens || 0);
          const lbl = String(b.title || b.id).replace(/\.[^.]+$/, "").slice(0, 10);
          kvBlocks.push(
            `<span class="tape-seg tape-seg-brick" style="flex:${Math.max(500, bt)} 1 54px;" title="${esc(`Live VRAM Brick: ${b.title || b.id} (${bt.toLocaleString()}t)`)}">⚡ ${esc(lbl)}</span>`
          );
        });
        ramBricks.slice(0, 3).forEach((b) => {
          const bt = Number(b.tokens || 0);
          const lbl = String(b.title || b.id).replace(/\.[^.]+$/, "").slice(0, 9);
          kvBlocks.push(
            `<span class="tape-seg tape-seg-paged" style="flex:1 0 50px;" title="${esc(`RAM Warm Brick (0 Attn): ${b.title || b.id} (${bt.toLocaleString()}t)`)}">🧊 ${esc(lbl)}</span>`
          );
        });
        const kvTapeBlocks = kvBlocks.length ? kvBlocks.join("") : `<span class="tape-seg-idle">Awaiting live bricks…</span>`;

        // Per-step token burn bar (driven by est_prompt_tokens & turn prompt tokens)
        const spBurnSeries = spSteps.slice(-16);
        const kvBurnSeries = kvSteps.slice(-16);
        const allVals = [
          ...spBurnSeries.map((s) => Number(s.tokens || 0)),
          ...kvBurnSeries.map((s) => Number(s.tokens || 0)),
          1000,
        ];
        const maxBurn = Math.max(...allVals);
        const peakSprawlBurn = spBurnSeries.length ? Math.max(...spBurnSeries.map((s) => Number(s.tokens || 0))) : spTok;
        const peakKvBurn = kvBurnSeries.length ? Math.max(...kvBurnSeries.map((s) => Number(s.tokens || 0))) : kvTok;

        const burnBarsHtml = spBurnSeries.length
          ? spBurnSeries
              .map((step, i) => {
                const sv = Number(step.tokens || 0);
                const hPct = Math.max(10, Math.round((sv / maxBurn) * 100));
                const kvMatch = kvBurnSeries[Math.min(i, kvBurnSeries.length - 1)] || null;
                const kvVal = kvMatch ? Number(kvMatch.tokens || 0) : kvTok;
                const kvPct = kvVal > 0 ? Math.max(8, Math.round((kvVal / maxBurn) * 100)) : 0;
                const tip = `${step.label} (${step.tool}): Sprawl ~${sv.toLocaleString()}t vs KV-OS ~${kvVal.toLocaleString()}t`;
                return `
                  <div class="burn-step-col" title="${esc(tip)}">
                    <div class="burn-step-bars">
                      <div class="burn-bar burn-bar-sprawl" style="height:${hPct}%"></div>
                      ${kvPct > 0 ? `<div class="burn-bar burn-bar-kvos" style="height:${kvPct}%"></div>` : ""}
                    </div>
                    <span class="burn-step-lbl">${esc(step.label)}</span>
                  </div>
                `;
              })
              .join("")
          : `<div class="muted-label" style="font-size:10.5px;">Per-step token burn populates live from tool <code>est_prompt_tokens</code> &amp; turn prompts.</div>`;

        const pagedCount = kvTurns.filter((t, idx) => Boolean(t.paged_out || idx < kvTurns.length - 1)).length;
        return `
          <div id="sprawl-tape" class="sprawl-tape-card" data-director="sprawl-tape">
            <div class="sprawl-tape-hdr">
              <span>🎞 <strong>Sprawl Tape vs Live KV Bricks</strong> (Dead Turns Paged Out vs Active VRAM)</span>
              <span class="sprawl-tape-badges">
                <span class="badge badge-danger">${spTurns.length} stacked · peak ${esc(fmtTok(peakSprawlBurn))}t</span>
                <span class="badge badge-emerald">${pagedCount} paged→RAM · ${vramBricks.length} live VRAM · ${esc(fmtTok(peakKvBurn))}t</span>
              </span>
            </div>
            <div class="sprawl-tape-grid">
              <div class="sprawl-tape-tracks">
                <div class="tape-row">
                  <span class="tape-row-lbl tape-lbl-sprawl">${esc(spLabelShort)}</span>
                  <div class="tape-track">${spTapeBlocks}</div>
                </div>
                <div class="tape-row">
                  <span class="tape-row-lbl tape-lbl-kvos">KV-OS</span>
                  <div class="tape-track">${kvTapeBlocks}</div>
                </div>
              </div>
              <div class="sprawl-burn-box">
                <div class="sprawl-burn-hdr">
                  <span>Per-Step Token Burn</span>
                  <span class="muted-label">${spBurnSeries.length} step(s)</span>
                </div>
                <div class="sprawl-burn-chart">${burnBarsHtml}</div>
              </div>
            </div>
          </div>
        `;
      };

      const renderTurns = (laneTurns, isKvos) => {
        if (!laneTurns.length) {
          return `<div class="muted-label" style="font-size:11px;padding:10px;">Send a prompt below, click <strong>🏁 Race</strong>, or load a real Flight Recorder trace.</div>`;
        }
        const laneKey = isKvos ? "kvos" : "sprawl";
        const lastIdx = laneTurns.length - 1;
        return laneTurns
          .map((t, idx) => {
            const isPrior = idx < lastIdx;
            const tKey = `${laneKey}:${t.turn_index}`;
            const isExp = expandedTurns.has(tKey);
            const mc = t.microCompact;
            const wfgPill = renderWfgTurnBadge(t);
            if (isPrior) {
              const statusBadge = isKvos
                ? mc
                  ? `<span class="badge badge-emerald">${fmtTok(mc.raw_turn_tokens)} raw → ${mc.tokens}t (${mc.compression_x}× in W0)</span><span class="badge">☁ Audit DB · 0 VRAM</span>`
                  : `<span class="badge badge-emerald">☁ Archived to Audit DB · 0 VRAM</span>`
                : isAgentic && t.tools?.length
                  ? `<span class="badge badge-warn">🔧 ${t.tools.length} tool(s)</span><span class="badge badge-danger">⚠ STILL IN PROMPT (+${fmtTok(t.prompt_tokens || 0)}t)</span>`
                  : `<span class="badge badge-danger">⚠ STILL FULL IN PROMPT (+${fmtTok(t.prompt_tokens || 0)}t)</span>`;
              const previewText = isKvos && mc?.turn_summary ? mc.turn_summary : t.user;
              return `
                <div class="arena-turn-bubble prior-turn ${isExp ? "expanded" : "collapsed"}">
                  <div class="arena-turn-hdr">
                    <div class="arena-turn-hdr-left">
                      <button class="btn btn-xs arena-turn-toggle" data-toggle-turn="${esc(tKey)}">${isExp ? "▾ Collapse" : "▸ Expand"}</button>
                      <strong>Turn ${esc(t.turn_index)}</strong>
                      <span class="muted-label">${t.ttft_ms ? `${Math.round(t.ttft_ms)}ms TTFT` : ""}</span>
                    </div>
                    <div class="arena-turn-badges">${wfgPill}${statusBadge}</div>
                  </div>
                  <div class="arena-turn-summary-line">${esc(previewText)}</div>
                  ${
                    isExp
                      ? `
                        <div class="arena-prior-expanded-body">
                          <div class="arena-turn-user">${esc(t.user)}</div>
                          ${!isKvos ? renderSprawlToolsHtml(t.tools) : ""}
                          ${t.think ? `<details class="think-details"><summary>Thinking (${t.think.length} chars)</summary><div class="think-body">${esc(t.think)}</div></details>` : ""}
                          <div class="arena-turn-ans">${esc(t.content || "")}</div>
                        </div>
                      `
                      : ""
                  }
                </div>
              `;
            }
            // Active / bottom turn stretches cleanly to fill remaining height
            const activeMcBadge =
              isKvos && mc
                ? `<div class="arena-turn-badges" style="margin-top:2px;"><span class="badge badge-emerald">✨ Micro-Compact (${esc(mc.authored_by)}): ${fmtTok(mc.raw_turn_tokens)} raw → ${mc.tokens}t (${mc.compression_x}×)</span></div>`
                : "";
            return `
              <div class="arena-turn-bubble active-turn">
                <div class="arena-turn-hdr">
                  <div class="arena-turn-hdr-left">
                    <strong>Turn ${esc(t.turn_index)} (Active)</strong>
                    ${wfgPill}
                  </div>
                  <span class="muted-label">${t.prompt_tokens ? `${fmtTok(t.prompt_tokens)}t prompt` : ""}${t.ttft_ms ? ` · ${Math.round(t.ttft_ms)}ms TTFT` : ""}${t.cutoff ? " · ⚠ CUTOFF" : ""}</span>
                </div>
                <div class="arena-turn-user">${esc(t.user)}</div>
                ${
                  isKvos && t.tools?.length
                    ? `<div class="arena-tool-pills">${t.tools.map((tl) => `<span class="badge ${tl.ok === false ? "badge-danger" : "badge-T1"}">${esc(tl.name)}</span>`).join("")}</div>`
                    : !isKvos
                      ? renderSprawlToolsHtml(t.tools)
                      : ""
                }
                ${activeMcBadge}
                <div class="arena-turn-active-scroll">
                  ${t.think ? `<details class="think-details"><summary>Thinking (${t.think.length} chars)</summary><div class="think-body">${esc(t.think)}</div></details>` : ""}
                  <div class="arena-turn-ans">${esc(t.content || (runningTurn ? "Streaming…" : ""))}</div>
                </div>
              </div>
            `;
          })
          .join("");
      };

      const spFin = st.raceFinish.sprawl;
      const kvFin = st.raceFinish.kvos;
      const nowMs = mode === "live" ? totalMs : currentMs;
      const raceOriginMs = st.raceStartMs !== null ? st.raceStartMs : 0;
      const liveElapsedS = st.raceStartMs !== null ? Math.max(0, (nowMs - raceOriginMs) / 1000) : 0;
      const spClockText = spFin
        ? `${spFin.rank === 1 ? "🏆 #1" : "🏁 #2"} · ${spFin.total_wall_s.toFixed(1)}s`
        : `⏱ ${liveElapsedS.toFixed(1)}s`;
      const kvClockText = kvFin
        ? `${kvFin.rank === 1 ? "🏆 #1" : "🏁 #2"} · ${kvFin.total_wall_s.toFixed(1)}s`
        : `⏱ ${liveElapsedS.toFixed(1)}s`;
      const spClockCls = spFin ? (spFin.rank === 1 ? "arena-clock frozen-win" : "arena-clock frozen-second") : "arena-clock ticking";
      const kvClockCls = kvFin ? (kvFin.rank === 1 ? "arena-clock frozen-win" : "arena-clock frozen-second") : "arena-clock ticking";

      const kvWaitingBanner =
        kvFin && kvFin.rank === 1 && !spFin
          ? `<div class="arena-lead-banner">🏆 ALL ${st.kvos.turns.length} ISSUES DONE IN ${kvFin.total_wall_s.toFixed(1)}s — WAITING FOR ${isAgentic ? "NORMAL AGENTIC CHAT" : "NORMAL CHAT"} (+${Math.max(0, liveElapsedS - kvFin.total_wall_s).toFixed(1)}s AHEAD…)</div>`
          : "";
      const spWaitingBanner =
        spFin && spFin.rank === 1 && !kvFin
          ? `<div class="arena-lead-banner warn">🏁 ALL ${st.sprawl.turns.length} ISSUES DONE IN ${spFin.total_wall_s.toFixed(1)}s — WAITING FOR KV-OS (+${Math.max(0, liveElapsedS - spFin.total_wall_s).toFixed(1)}s)</div>`
          : "";

      const introCardHtml = showIntro
        ? `
          <div class="arena-intro-card" data-director="story-intro-card">
            <div class="arena-intro-hdr">
              <span>🎬 <strong>Why KV-GraphRAG OS Matters:</strong> ${isAgentic ? "Context-Fair Agentic Tool Loop vs. Virtual-Memory KV OS" : "Append-Only Tape vs. Virtual-Memory KV OS"}</span>
              <button class="btn btn-xs" id="arena-btn-close-intro">✕ Dismiss</button>
            </div>
            <div class="arena-intro-grid">
              <div class="arena-intro-col sprawl">
                <strong>${isAgentic ? "Left · Normal Agentic Chat (0 Pre-Dumped Distractors)" : "Left · Standard Append-Only Chat"}</strong>
                <p>${isAgentic ? "Starts cold with only the GitHub issue and <code>list_files</code>/<code>grep_code</code>/<code>read_file</code> tools — organically accumulating <code>20+</code> steps, <code>11</code> read files, and <code>53k+</code> prompt tokens." : "Re-prefills every pasted file and every prior turn on every request (<code>41k → 82k → 115k</code> prompt tokens), driving TTFT up to <code>2–8 seconds</code> per turn."}</p>
              </div>
              <div class="arena-intro-col kvos">
                <strong>Right · KV-GraphRAG OS (Live Blackwell GPU 0)</strong>
                <p>Keeps pre-indexed files as stripped <strong>RAM Warm KV blocks</strong> (<code>0</code> attention tokens), hot-swaps modules via <code>~35–100 ms</code> DMA reload, and replaces verbose history with model-authored <strong><code>W0</code> Micro-Compact</strong> capsules.</p>
              </div>
            </div>
          </div>
        `
        : "";

      const spLaneTitle = isAgentic
        ? `<strong>Normal Agentic Chat</strong> (grep + read_file)`
        : `<strong>Standard Append-Only Chat</strong> (Turn Sprawl)`;
      const spLanePill = isAgentic
        ? `${fmtTok(spTok)}t · ${st.sprawl.toolCalls} tools · ${st.sprawl.filesRead.size} files`
        : `${fmtTok(spTok)}t · ${st.sprawl.turns.length} stacked turn(s)`;

      bodyEl.innerHTML = `
        ${introCardHtml}
        <div class="arena-os-strip">
          <div class="arena-card">
            <div class="arena-card-hdr">
              <span>🕸 Live AST Dependency Graph</span>
              <span class="badge">${st.graphNodes.length} files · ${st.graphEdges.length} edges</span>
            </div>
            ${renderMiniAstGraphSvg(st.graphNodes, st.graphEdges, st.pulsingPaths, true)}
          </div>
          ${renderRackCardHtml(st, true)}
          ${renderW0CardHtml(st.w0, true)}
        </div>
        ${renderSprawlTapeHtml(st)}
        <div class="arena-split-lanes">
          <div class="arena-lane arena-lane-sprawl" data-director="lane-sprawl">
            <div class="arena-lane-hdr">
              <span>${spLaneTitle}</span>
              <span class="arena-lane-hdr-badges">
                <span class="${spClockCls}" data-director="clock-sprawl">${esc(spClockText)}</span>
                <span class="badge badge-danger">${esc(spLanePill)}</span>
              </span>
            </div>
            ${spWaitingBanner}
            <div class="arena-lane-scroll">${renderTurns(st.sprawl.turns, false)}</div>
          </div>
          <div class="arena-lane arena-lane-kvos" data-director="lane-kvos">
            <div class="arena-lane-hdr">
              <span><strong>KV-GraphRAG OS</strong> (Self-Editing KV + W0)</span>
              <span class="arena-lane-hdr-badges">
                <span class="${kvClockCls}" data-director="clock-kvos">${esc(kvClockText)}</span>
                <span class="badge badge-emerald">${fmtTok(kvTok)}t · 0 dead turns</span>
              </span>
            </div>
            ${kvWaitingBanner}
            <div class="arena-lane-scroll">${renderTurns(st.kvos.turns, true)}</div>
          </div>
        </div>
      `;
      bodyEl.querySelector("#arena-btn-close-intro")?.addEventListener("click", () => {
        showIntro = false;
        render();
      });
      bodyEl.querySelectorAll("[data-toggle-turn]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const k = btn.dataset.toggleTurn;
          if (!k) return;
          if (expandedTurns.has(k)) expandedTurns.delete(k);
          else expandedTurns.add(k);
          render();
        });
      });
    } else if (activeSubTab === "indexing") {
      const rows = st.indexedFiles.length
        ? st.indexedFiles
            .map(
              (f) => `<tr><td><code>${esc(f.path)}</code></td><td>${esc(f.tokens)}</td><td>${esc((f.classes || []).slice(0, 3).join(", ") || "—")}</td><td>${esc((f.functions || []).slice(0, 4).join(", ") || "—")}</td><td>${esc(f.parse_ms)} ms</td></tr>`
            )
            .join("")
        : `<tr><td colspan="5" class="muted-label">No files indexed yet — click 🗂 Index or load a trace.</td></tr>`;
      bodyEl.innerHTML = `
        <div class="arena-card">
          <div class="arena-card-hdr"><span>🗂 Real File Indexing &amp; Symbol Extraction (Turn 0)</span><span class="badge">${st.indexedFiles.length} file(s)</span></div>
          <div class="arena-table-wrap"><table class="kql-table"><thead><tr><th>Path</th><th>Tokens</th><th>Classes</th><th>Functions</th><th>Parse</th></tr></thead><tbody>${rows}</tbody></table></div>
        </div>
      `;
    } else if (activeSubTab === "graph") {
      bodyEl.innerHTML = `
        <div class="arena-card">
          <div class="arena-card-hdr"><span>🕸 Live AST Dependency Graph Residency</span><span class="badge badge-emerald">Green = VRAM · Amber = RAM Warm · Slate = Indexed</span></div>
          ${renderMiniAstGraphSvg(st.graphNodes, st.graphEdges, st.pulsingPaths, false)}
        </div>
      `;
    } else if (activeSubTab === "rack") {
      bodyEl.innerHTML = renderRackCardHtml(st, false);
    } else if (activeSubTab === "memory") {
      const hist = st.w0.history.length
        ? st.w0.history.map((h) => `<div class="muted-label" style="font-size:11px;">@ ${fmtSec(h.t_ms)} · rev ${h.revision}: +${h.added} added, ~${h.updated} updated, ✓${h.resolved} resolved, -${h.removed} removed</div>`).join("")
        : `<div class="muted-label" style="font-size:11px;">No W0 edits recorded yet.</div>`;
      bodyEl.innerHTML = `${renderW0CardHtml(st.w0, false)}<div class="arena-card" style="margin-top:8px;"><div class="arena-card-hdr"><span>W0 Self-Edit Audit Log</span></div>${hist}</div>`;
    } else if (activeSubTab === "inspector") {
      bodyEl.innerHTML = `
        <div class="arena-card">
          <div class="arena-card-hdr"><span>🧬 Synchronized KV Residency &amp; Latency Snapshot @ ${fmtSec(currentMs)}</span><span class="badge">64k ceiling</span></div>
          <div class="wf-meta-row" style="margin-top:6px;">
            <span>Sprawl Prompt: <strong>${fmtTok(spTok)}t</strong></span>
            <span>KV-OS Active: <strong>${fmtTok(kvTok)}t</strong></span>
            <span>VRAM Bricks: <strong>${st.vramBricks.length}</strong></span>
            <span>RAM Warm: <strong>${st.ramWarmBricks.length}</strong> (0 Attn)</span>
            <span>W0 Rev: <strong>${st.w0.revision}</strong> (${st.w0.tokens}t)</span>
          </div>
          ${renderRackCardHtml(st, false)}
        </div>
      `;
    } else if (activeSubTab === "grader") {
      const g = st.grade;
      if (g && Array.isArray(g.perTurn)) {
        const rows = g.perTurn
          .map(
            (r) => `
              <tr>
                <td>T${esc(r.turn_index)} · <code>${esc(r.task_id || "")}</code></td>
                <td><span class="badge ${r.lane === "kvos" ? "badge-emerald" : "badge-danger"}">${esc(r.lane)}</span></td>
                <td>${r.applied ? "✓ Applied" : "✗ Not applied"} (${esc(r.apply_reason || "")})</td>
                <td><span class="badge ${r.passed ? "badge-emerald" : "badge-danger"}">${r.passed ? "✓ PASS" : "✗ FAIL"}</span></td>
              </tr>
            `
          )
          .join("");
        const lastTail = g.perTurn[g.perTurn.length - 1]?.test_tail || "";
        bodyEl.innerHTML = `
          <div class="arena-card">
            <div class="arena-card-hdr">
              <span>🧪 Live SWE-bench / pytest Grader Results</span>
              <span class="badge badge-emerald">KV-OS ${g.kvos.passed}/${g.kvos.total} PASS · Sprawl ${g.sprawl.passed}/${g.sprawl.total} PASS</span>
            </div>
            <div class="arena-table-wrap"><table class="kql-table"><thead><tr><th>Task</th><th>Lane</th><th>Patch</th><th>Verdict</th></tr></thead><tbody>${rows}</tbody></table></div>
            ${lastTail ? `<pre class="arena-grade-pre" style="margin-top:8px;">${esc(lastTail.slice(-1200))}</pre>` : ""}
          </div>
        `;
      } else {
        bodyEl.innerHTML = g
          ? `
            <div class="arena-card">
              <div class="arena-card-hdr">
                <span>🧪 Live Deterministic Grader Result</span>
                <span class="badge ${g.kvos?.passed ? "badge-emerald" : "badge-danger"}">${g.kvos?.passed ? "✓ KV-OS PASS" : "✗ KV-OS FAIL"} · ${esc(g.elapsed_ms ?? 0)}ms</span>
              </div>
              <div class="muted-label" style="font-size:11px;margin:4px 0;">Command: <code>${esc((g.cmd || []).join(" "))}</code> (exit ${esc(g.returncode)})</div>
              <pre class="arena-grade-pre">${esc(g.kvos?.stdout_tail || "(no output)")}</pre>
            </div>
          `
          : `<div class="arena-card"><div class="arena-card-hdr"><span>🧪 Grader (pytest)</span></div><div class="muted-label" style="padding:10px;">No grader run recorded yet. Click <strong>🧪 Grade</strong> above to run real verification.</div></div>`;
      }
      const gradePre = bodyEl.querySelector(".arena-grade-pre");
      if (gradePre) {
        gradePre.scrollTop = gradePre.scrollHeight;
      }
    }

    renderScrubberChrome(st);
  }

  async function refreshArenaMetadata() {
    try {
      const st = await sdk.arena.state();
      if (!runId && st.run_id) runId = st.run_id;
      scenarios = Array.isArray(st.scenarios) ? st.scenarios : [];
      savedTraces = Array.isArray(st.traces) ? st.traces : [];
      if (scenarioSel) {
        scenarioSel.innerHTML =
          `<option value="">Preset Scenario…</option>` +
          scenarios.map((sc) => `<option value="${esc(sc.id)}">${esc(sc.title)}</option>`).join("");
      }
      if (traceSel) {
        traceSel.innerHTML =
          `<option value="">● Live Session</option>` +
          savedTraces
            .map((tr) => `<option value="${esc(tr.run_id)}" ${tr.run_id === runId && mode === "replay" ? "selected" : ""}>⏯ ${esc(tr.run_id)} (${tr.turn_count}T · ${fmtSec(tr.total_ms)})</option>`)
            .join("");
      }
    } catch (_) {}
  }

  function loadTraceObject(tr, fallbackId = "uploaded_trace") {
    stopPlayback();
    if (!tr || !Array.isArray(tr.events)) throw new Error("Invalid trace JSON (missing events array)");
    if (typeof onActivateArenaTab === "function") onActivateArenaTab();
    mode = "replay";
    runId = tr.run_id || fallbackId;
    traceMeta = {
      model_id: tr.model_id || tr.summary?.model_id || "Helios",
      helios_commit: tr.helios_commit || tr.summary?.helios_commit || "",
      scenario: tr.scenario || "custom",
      demo_mode: tr.demo_mode || tr.summary?.demo_mode || "",
    };
    events = tr.events;
    markers = Array.isArray(tr.markers) && tr.markers.length ? tr.markers : extractArenaMarkers(events);
    totalMs = Number(tr.total_ms || events.reduce((m, e) => Math.max(m, Number(e.t_ms || 0)), 0));
    currentMs = totalMs;
    if (traceSel) {
      if (![...traceSel.options].some((o) => o.value === runId)) {
        const opt = document.createElement("option");
        opt.value = runId;
        opt.textContent = `⏯ ${runId}`;
        traceSel.appendChild(opt);
      }
      traceSel.value = runId;
    }
    statusMsg = `Loaded real trace ${runId} (${events.length} events · ${markers.length} markers)`;
    render();
    return { ok: true, runId, totalMs, markers, demo_mode: traceMeta.demo_mode };
  }

  async function loadTraceById(targetRunId) {
    stopPlayback();
    if (!targetRunId) {
      mode = "live";
      render();
      return { ok: true, mode: "live" };
    }
    if (typeof onActivateArenaTab === "function") onActivateArenaTab();
    const res = await sdk.arena.loadTrace(targetRunId);
    const tr = res?.trace;
    if (!tr) throw new Error(`Trace not found: ${targetRunId}`);
    return loadTraceObject(tr, targetRunId);
  }

  async function runDualLaneTurn() {
    if (runningTurn) return;
    const msg = String(promptInput?.value || "").trim();
    if (!msg) return;
    stopPlayback();
    mode = "live";
    runningTurn = true;
    if (sendBtn) sendBtn.disabled = true;
    statusMsg = "Streaming real dual-lane turn against Helios (:8010)…";
    render();
    try {
      await sdk.arena.streamTurn(
        { message: msg, autonomousKvOs, maxTokens: 65536 },
        {
          onEvent(evName, payload) {
            if (evName === "arena_turn_complete") {
              if (payload.run_id) runId = payload.run_id;
              markers = Array.isArray(payload.markers) ? payload.markers : extractArenaMarkers(events);
              statusMsg = `Saved real trace ${runId} (${events.length} events)`;
              return;
            }
            const rec = { ...payload, type: payload.type || evName };
            events.push(rec);
            totalMs = Math.max(totalMs, Number(rec.t_ms || 0));
            currentMs = totalMs;
            markers = extractArenaMarkers(events);
            render();
          },
        }
      );
      if (promptInput) promptInput.value = "";
      await refreshArenaMetadata();
    } catch (err) {
      statusMsg = `Arena turn error: ${err.message}`;
    } finally {
      runningTurn = false;
      if (sendBtn) sendBtn.disabled = false;
      render();
    }
  }

  async function runFullSpeedRace() {
    if (runningTurn) return;
    const scId = scenarioSel?.value || scenarios[0]?.id;
    if (!scId) {
      statusMsg = "Select a preset scenario before starting a full-speed race.";
      render();
      return;
    }
    stopPlayback();
    mode = "live";
    runningTurn = true;
    events = [];
    markers = [];
    totalMs = 0;
    currentMs = 0;
    if (sendBtn) sendBtn.disabled = true;
    statusMsg = `Racing ${scId} full-speed (zero inter-turn barriers)…`;
    render();
    try {
      await sdk.arena.streamRace(
        { scenario: scId, autonomousKvOs, maxTokens: 65536, resetBefore: true },
        {
          onEvent(evName, payload) {
            if (evName === "arena_race_complete") {
              if (payload.run_id) runId = payload.run_id;
              markers = Array.isArray(payload.markers) ? payload.markers : extractArenaMarkers(events);
              statusMsg = `Race complete · Saved real trace ${runId} (${events.length} events)`;
              return;
            }
            const rec = { ...payload, type: payload.type || evName };
            events.push(rec);
            totalMs = Math.max(totalMs, Number(rec.t_ms || 0));
            currentMs = totalMs;
            markers = extractArenaMarkers(events);
            render();
          },
        }
      );
      await refreshArenaMetadata();
    } catch (err) {
      statusMsg = `Race error: ${err.message}`;
    } finally {
      runningTurn = false;
      if (sendBtn) sendBtn.disabled = false;
      render();
    }
  }

  // Event bindings
  hostEl.querySelector("#arena-btn-race")?.addEventListener("click", () => runFullSpeedRace());
  hostEl.querySelectorAll(".arena-subtab").forEach((btn) => {
    btn.addEventListener("click", () => selectSubTab(btn.dataset.arenaTab));
  });
  hostEl.querySelector("#arena-auto-chk")?.addEventListener("change", (ev) => {
    autonomousKvOs = Boolean(ev.target.checked);
  });
  traceSel?.addEventListener("change", (ev) => {
    loadTraceById(ev.target.value).catch((err) => {
      statusMsg = `Load trace error: ${err.message}`;
      render();
    });
  });
  const fileInputEl = hostEl.querySelector("#arena-file-input");
  hostEl.querySelector("#arena-btn-load-json")?.addEventListener("click", () => {
    fileInputEl?.click();
  });
  fileInputEl?.addEventListener("change", async (ev) => {
    const f = ev.target.files?.[0];
    if (!f) return;
    try {
      const txt = await f.text();
      const parsed = JSON.parse(txt);
      loadTraceObject(parsed, f.name.replace(/\.json$/i, ""));
    } catch (err) {
      statusMsg = `JSON load error: ${err.message}`;
      render();
    } finally {
      ev.target.value = "";
    }
  });
  scenarioSel?.addEventListener("change", (ev) => {
    const sc = scenarios.find((s) => s.id === ev.target.value);
    if (sc && sc.turns?.[0]?.prompt && promptInput) {
      promptInput.value = sc.turns[0].prompt;
      statusMsg = `Loaded preset prompt: ${sc.turns[0].label}`;
      render();
    }
  });
  hostEl.querySelector("#arena-btn-intro")?.addEventListener("click", () => {
    showIntro = !showIntro;
    render();
  });
  hostEl.querySelector("#arena-btn-wide")?.addEventListener("click", () => {
    const isFull = document.body.classList.toggle("arena-fullscreen-mode");
    const btn = hostEl.querySelector("#arena-btn-wide");
    if (btn) btn.textContent = isFull ? "⤡ Sidebar" : "⤢ Wide";
  });
  hostEl.querySelector("#arena-btn-index")?.addEventListener("click", async () => {
    try {
      const res = await sdk.arena.indexSnapshot({ maxFiles: 30 });
      if (Array.isArray(res?.events)) {
        mode = "live";
        if (res.run_id) runId = res.run_id;
        events.push(...res.events);
        totalMs = Math.max(totalMs, ...res.events.map((e) => Number(e.t_ms || 0)));
        currentMs = totalMs;
        markers = extractArenaMarkers(events);
        statusMsg = `Captured real file index & AST graph (${res.events.length} events)`;
        await refreshArenaMetadata();
        render();
      }
    } catch (err) {
      statusMsg = `Index error: ${err.message}`;
      render();
    }
  });
  hostEl.querySelector("#arena-btn-grade")?.addEventListener("click", async () => {
    try {
      statusMsg = "Running real deterministic grader…";
      render();
      const res = await sdk.arena.grade({});
      if (res?.grade) {
        events.push(res.grade);
        totalMs = Math.max(totalMs, Number(res.grade.t_ms || 0));
        currentMs = totalMs;
        markers = extractArenaMarkers(events);
        statusMsg = `Grader finished (${res.grade.kvos?.passed ? "PASS" : "FAIL"})`;
        selectSubTab("grader");
      }
    } catch (err) {
      statusMsg = `Grade error: ${err.message}`;
      render();
    }
  });
  hostEl.querySelector("#arena-btn-reset")?.addEventListener("click", async () => {
    stopPlayback();
    const res = await sdk.arena.reset({ autonomousKvOs });
    mode = "live";
    runId = res?.run_id || "";
    events = [];
    markers = [];
    totalMs = 0;
    currentMs = 0;
    statusMsg = "Reset take · fresh dual-lane session ready";
    await refreshArenaMetadata();
    render();
  });
  sendBtn?.addEventListener("click", () => runDualLaneTurn());
  promptInput?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      runDualLaneTurn();
    }
  });
  playBtn?.addEventListener("click", () => {
    if (playing) stopPlayback();
    else startPlayback();
  });
  speedSel?.addEventListener("change", (ev) => {
    speed = Math.max(0.5, Number(ev.target.value) || 1);
    renderScrubberChrome();
  });

  const seekFromClientX = (clientX) => {
    if (!trackEl || totalMs <= 0) return;
    const rect = trackEl.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    stopPlayback();
    mode = "replay";
    currentMs = Math.round(frac * totalMs);
    render();
  };
  let dragging = false;
  trackEl?.addEventListener("mousedown", (ev) => {
    dragging = true;
    seekFromClientX(ev.clientX);
  });
  const onWinMove = (ev) => {
    if (dragging) seekFromClientX(ev.clientX);
  };
  const onWinUp = () => {
    dragging = false;
  };
  window.addEventListener("mousemove", onWinMove);
  window.addEventListener("mouseup", onWinUp);

  // Exact `window.KVLinkArenaDirector` contract for `hq/scripts/record_arena_directors_cut.py`
  const directorApi = {
    async loadTrace(targetRunId) {
      return loadTraceById(targetRunId);
    },
    loadTraceObject(traceObj, fallbackId) {
      return loadTraceObject(traceObj, fallbackId);
    },
    getInfo() {
      return {
        runId,
        totalMs,
        currentMs,
        playing,
        speed,
        mode,
        activeSubTab,
        markers: markers.slice(),
      };
    },
    getMarkers() {
      return markers.slice();
    },
    seek(tMs) {
      stopPlayback();
      mode = "replay";
      currentMs = Math.max(0, Math.min(totalMs, Number(tMs) || 0));
      render();
      return currentMs;
    },
    play(mult = null) {
      startPlayback(mult);
      return true;
    },
    pause() {
      stopPlayback();
      return true;
    },
    setSpeed(mult) {
      speed = Math.max(0.5, Number(mult) || 1);
      if (speedSel) speedSel.value = String(speed);
      renderScrubberChrome();
      return speed;
    },
    selectTab(tabId) {
      if (typeof onActivateArenaTab === "function") onActivateArenaTab();
      return selectSubTab(tabId);
    },
    selectSubTab(tabId) {
      if (typeof onActivateArenaTab === "function") onActivateArenaTab();
      return selectSubTab(tabId);
    },
    jumpToMarker(index) {
      const m = markers[Number(index)];
      if (!m) return false;
      stopPlayback();
      mode = "replay";
      currentMs = m.t_ms;
      render();
      return true;
    },
    setIntro(visible) {
      showIntro = Boolean(visible);
      render();
      return showIntro;
    },
  };
  window.KVLinkArenaDirector = directorApi;

  refreshArenaMetadata();
  render();

  return {
    refresh: () => {
      refreshArenaMetadata();
      render();
    },
    unmount() {
      stopPlayback();
      window.removeEventListener("mousemove", onWinMove);
      window.removeEventListener("mouseup", onWinUp);
      if (window.KVLinkArenaDirector === directorApi) {
        delete window.KVLinkArenaDirector;
      }
    },
  };
}
