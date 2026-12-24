/**
 * KVDeck Studio v2 — Door 3: LLM-Arena Style Live Compare Controller
 *
 * Supports:
 *   1. Shared Bottom Composer:
 *      - Parallel (C2 Live): fires BOTH SSE streams concurrently via `Promise.allSettled`
 *      - Strict Single-GPU Matched (Sequential): `POST /api/studio/compare/run`
 *   2. Independent Left-Only (`Send to A only`) & Right-Only (`Send to B only`) follow-ups
 *   3. Blind Mode (randomized A/B swap + strict masking of names, TTFT, tok/s, cached, RetconShear)
 *   4. 4-Way Arena Voting (`A is Better` · `Tie` · `Both Bad` · `B is Better` + `Reveal`) + Local ELO (K=32)
 */
import { DEFAULT_MAX_TOKENS, api } from "./api_client.js";
import {
  buildArenaReceiptV2,
  maskArenaMetricsForBlind,
  pickRandomSlotFlip,
} from "./arena_elo.js";
import { downloadJson, escapeHtml, shortHash, showToast } from "./utils.js";
import { workspaceFilesEmptyText } from "./workspace_files.js";

function makeRoundId() {
  return `arena_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

export function createArenaCompareController({ state, onRefreshCore }) {
  const $ = (id) => document.getElementById(id);

  const arena = {
    roundId: makeRoundId(),
    dispatchMode: "parallel_c2", // "parallel_c2" | "sequential"
    blindMode: false,
    revealed: true,
    slotFlip: false,
    syncScroll: true,
    vote: null,
    streamingA: false,
    streamingB: false,
    strictResult: null,
    eloSnapshot: null,
    lanes: {
      A: {
        threadId: `arena_a_${Date.now().toString(36)}`,
        sessionId: `cmp:${makeRoundId()}:lane:A`,
        config: { policy: "legacy", backboneId: "", soulPreset: "", systemPrompt: "" },
        turns: [],
        lastReceipt: null,
      },
      B: {
        threadId: `arena_b_${Date.now().toString(36)}`,
        sessionId: `cmp:${makeRoundId()}:lane:B`,
        config: { policy: "kv_os", backboneId: "", soulPreset: "", systemPrompt: "" },
        turns: [],
        lastReceipt: null,
      },
    },
  };

  function getDisplayLane(visualSide) {
    // When blindMode & slotFlip, visual A displays logical B and vice versa!
    if (arena.blindMode && arena.slotFlip) {
      return visualSide === "A" ? arena.lanes.B : arena.lanes.A;
    }
    return visualSide === "A" ? arena.lanes.A : arena.lanes.B;
  }

  function laneConfigSignature(lane) {
    const cfg = lane.config;
    const bb = (state.topology?.brain?.available_backbones || []).find((b) => b.id === cfg.backboneId);
    const modelName = bb?.model_id || state.topology?.brain?.active?.model_id || "active";
    const parts = [cfg.policy === "kv_os" ? "KVDeck" : "Flat", modelName.split("/").pop()];
    if (cfg.soulPreset) parts.push(`soul:${cfg.soulPreset}`);
    if (cfg.systemPrompt) parts.push("custom-prompt");
    return {
      id: `${cfg.policy}|${modelName}|${cfg.soulPreset || "default"}`,
      label: parts.join(" · "),
    };
  }

  function renderLaneConfigControls(side) {
    const host = $(`arena-config-${side.toLowerCase()}`);
    if (!host) return;
    const lane = arena.lanes[side];
    const masked = arena.blindMode && !arena.revealed;
    host.classList.toggle("is-masked", masked);

    const backbones = state.topology?.brain?.available_backbones || [];
    const presets = state.presets || [];

    host.innerHTML = `
      <select class="select select-sm" data-lane-cfg="${side}" data-field="policy" aria-label="Lane ${side} Policy">
        <option value="kv_os"${lane.config.policy === "kv_os" ? " selected" : ""}>KVDeck KV-as-RAM</option>
        <option value="legacy"${lane.config.policy === "legacy" ? " selected" : ""}>Classic Linear Flat</option>
      </select>
      <select class="select select-sm" data-lane-cfg="${side}" data-field="backboneId" aria-label="Lane ${side} Backbone">
        <option value="">Active Backbone</option>
        ${backbones
          .map(
            (b) =>
              `<option value="${escapeHtml(b.id)}"${lane.config.backboneId === b.id ? " selected" : ""}>${escapeHtml(b.label || b.model_id)}</option>`,
          )
          .join("")}
      </select>
      <select class="select select-sm" data-lane-cfg="${side}" data-field="soulPreset" aria-label="Lane ${side} Soul Preset">
        <option value="">Workspace Soul (Default)</option>
        ${presets
          .map((p) => {
            const pid = p.soul_id || p.id || String(p);
            const pname = p.name || pid;
            return `<option value="${escapeHtml(pid)}"${lane.config.soulPreset === pid ? " selected" : ""}>${escapeHtml(pname)}</option>`;
          })
          .join("")}
      </select>
      <input class="input input-sm" data-lane-cfg="${side}" data-field="systemPrompt" value="${escapeHtml(lane.config.systemPrompt)}" placeholder="Optional system prompt override…" />
    `;
  }

  function renderLanePanel(visualSide) {
    const s = visualSide.toLowerCase();
    const lane = getDisplayLane(visualSide);
    const masked = arena.blindMode && !arena.revealed;
    const sig = laneConfigSignature(lane);

    const titleEl = $(`arena-title-${s}`);
    const badgeEl = $(`arena-badge-${s}`);
    const cardEl = $(`arena-card-${s}`);
    if (titleEl) titleEl.textContent = masked ? `Model ${visualSide}` : sig.label;
    if (badgeEl) {
      badgeEl.textContent = masked ? "BLIND" : lane.config.policy === "kv_os" ? "kv_os" : "legacy_flat";
      badgeEl.className = `pill ${masked ? "pill-amber" : lane.config.policy === "kv_os" ? "pill-emerald" : "pill-mono"}`;
    }
    if (cardEl) {
      const won =
        arena.vote &&
        ((arena.vote.visualWinner === visualSide) || (!arena.blindMode && arena.vote.winner === visualSide));
      cardEl.classList.toggle("is-winner", Boolean(won));
    }

    const metrics = maskArenaMetricsForBlind(lane.lastReceipt, {
      blindMode: arena.blindMode,
      revealed: arena.revealed,
    });
    const mHost = $(`lane-${s}-metrics`);
    if (mHost) {
      mHost.classList.toggle("is-masked", metrics.masked);
      mHost.innerHTML = `
        <div class="kv-mini"><div class="kv-mini-label">TTFT</div><div class="kv-mini-val">${escapeHtml(metrics.ttft)}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">tok/s</div><div class="kv-mini-val">${escapeHtml(metrics.tps)}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">cached_tokens</div><div class="kv-mini-val">${escapeHtml(metrics.cached)}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">RetconShear</div><div class="kv-mini-val">${escapeHtml(metrics.retcon)}</div></div>
      `;
    }

    const outHost = $(`lane-${s}-output`);
    if (outHost) {
      if (!lane.turns.length) {
        outHost.innerHTML = `<div class="muted-xs">Send a shared prompt below (Parallel C2 or Strict Sequential) or nudge Lane ${visualSide} independently.</div>`;
      } else {
        outHost.innerHTML = lane.turns
          .map((t) => {
            if (t.role === "user") {
              return `<div class="arena-turn-user">${escapeHtml(t.content)}</div>`;
            }
            const thinkHtml = t.think
              ? `<details class="msg-think"><summary>Reasoning</summary><pre>${escapeHtml(t.think)}</pre></details>`
              : "";
            return `<div class="arena-turn-asst">${thinkHtml}<div>${escapeHtml(t.content || (t.streaming ? "…" : ""))}</div></div>`;
          })
          .join("");
        outHost.scrollTop = outHost.scrollHeight;
      }
    }
  }

  function renderProofAndControls() {
    const masked = arena.blindMode && !arena.revealed;
    const proofHost = $("compare-proof-strip");
    if (proofHost) {
      if (masked) {
        proofHost.innerHTML = `<span class="pill pill-amber">Blind Mode Active · Identities &amp; latency/cache metrics masked until vote or reveal</span>`;
      } else if (arena.strictResult) {
        const iso = arena.strictResult.isolation || {};
        const sha = iso.workspaces?.kvos?.workspace_manifest_sha256 || "—";
        proofHost.innerHTML = `
          <span class="pill pill-emerald">${escapeHtml(arena.strictResult.execution_order || "sequential_no_contention")}</span>
          <span class="pill pill-mono">manifest ${escapeHtml(shortHash(sha))}</span>
          <span class="pill ${iso.manifests_matched ? "pill-emerald" : "pill-amber"}">manifests_matched=${String(Boolean(iso.manifests_matched))}</span>
          <span class="pill ${iso.verified_non_overlapping ? "pill-emerald" : "pill-amber"}">verified_non_overlapping=${String(Boolean(iso.verified_non_overlapping))}</span>
          <span class="pill pill-mono">256k ceiling</span>
        `;
      } else {
        proofHost.innerHTML = `
          <span class="pill ${arena.dispatchMode === "parallel_c2" ? "pill-sky" : "pill-emerald"}">${
            arena.dispatchMode === "parallel_c2" ? "parallel_c2_streaming (concurrent)" : "sequential_no_contention (Strict Single-GPU)"
          }</span>
          <span class="pill pill-mono">256k allowance · 64k floor</span>
          <span class="pill pill-mono">isolated threads &amp; sessions</span>
        `;
      }
    }

    document.querySelectorAll("[data-arena-dispatch]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.arenaDispatch === arena.dispatchMode);
    });
    const blindBtn = $("btn-arena-blind");
    if (blindBtn) {
      blindBtn.classList.toggle("is-active", arena.blindMode);
      blindBtn.textContent = arena.blindMode ? (arena.revealed ? "Blind: Revealed" : "Blind: ON") : "Blind: OFF";
    }
    const syncBtn = $("btn-arena-sync-scroll");
    if (syncBtn) syncBtn.classList.toggle("is-active", arena.syncScroll);

    const hasReplies =
      arena.lanes.A.turns.some((t) => t.role === "assistant" && !t.streaming) &&
      arena.lanes.B.turns.some((t) => t.role === "assistant" && !t.streaming);
    const busy = arena.streamingA || arena.streamingB;

    document.querySelectorAll("[data-arena-vote]").forEach((btn) => {
      btn.disabled = !hasReplies || busy || Boolean(arena.vote);
    });
    const revBtn = $("btn-arena-reveal");
    if (revBtn) {
      revBtn.classList.toggle("is-hidden", !arena.blindMode || arena.revealed);
      revBtn.disabled = busy;
    }
    const expBtn = $("btn-compare-export");
    if (expBtn) {
      expBtn.disabled = !(arena.lanes.A.turns.length || arena.lanes.B.turns.length || arena.strictResult);
    }
  }

  function renderEloLeaderboard() {
    const host = $("arena-elo-board");
    if (!host) return;
    const rows = arena.eloSnapshot?.leaderboard || [];
    if (!rows.length) {
      host.innerHTML = `<div class="muted-xs">Vote on completed Arena rounds to build your local K=32 Elo leaderboard (<code>.kvdeck_state/arena_elo.json</code>).</div>`;
      return;
    }
    host.innerHTML = `
      <table class="elo-table">
        <thead><tr><th>Config</th><th>Elo</th><th>W-L-T</th><th>Matches</th></tr></thead>
        <tbody>
          ${rows
            .slice(0, 10)
            .map(
              (r) => `
            <tr>
              <td>${escapeHtml(r.label || r.id)}</td>
              <td class="mono"><strong>${escapeHtml(Number(r.rating).toFixed(1))}</strong></td>
              <td class="mono">${escapeHtml(r.wins)}-${escapeHtml(r.losses)}-${escapeHtml(r.ties)}</td>
              <td class="mono">${escapeHtml(r.matches)}</td>
            </tr>
          `,
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderFiles() {
    const host = $("compare-file-chips");
    if (!host) return;
    const files = state.files || [];
    if (!files.length) {
      host.innerHTML = `<span class="muted-xs">${workspaceFilesEmptyText(state.filesStatus)}</span>`;
      return;
    }
    const open = host.querySelector("details")?.open;
    const chips = files
      .map((f) => {
        const p = typeof f === "string" ? f : f.path;
        const checked = state.compareSelectedFiles.has(p) ? " checked" : "";
        return `<label class="file-chip"><input type="checkbox" data-compare-file="${escapeHtml(p)}"${checked} /><span>${escapeHtml(p)}</span></label>`;
      });
    host.innerHTML = chips.slice(0, 12).join("") + (chips.length > 12
      ? `<details${open ? " open" : ""}><summary class="muted-xs">${chips.length - 12} more files</summary>${chips.slice(12).join("")}</details>` : "");
  }

  function renderAll() {
    renderLaneConfigControls("A");
    renderLaneConfigControls("B");
    renderLanePanel("A");
    renderLanePanel("B");
    renderProofAndControls();
    renderEloLeaderboard();
    renderFiles();
  }

  async function streamSingleLane(logicalSide, message) {
    const lane = arena.lanes[logicalSide];
    const cfg = lane.config;
    const bb = (state.topology?.brain?.available_backbones || []).find((b) => b.id === cfg.backboneId);
    const allowNative =
      cfg.policy === "kv_os" && Boolean(state.capabilities?.features?.["kv.native_mount"]?.verified);

    lane.turns.push({ role: "user", content: message });
    const asst = { role: "assistant", content: "", think: "", streaming: true, receipt: null };
    lane.turns.push(asst);
    if (logicalSide === "A") arena.streamingA = true;
    else arena.streamingB = true;
    renderAll();

    try {
      await api.streamChat(
        {
          message,
          threadId: lane.threadId,
          sessionId: lane.sessionId,
          contextMode: cfg.policy,
          maxTokens: DEFAULT_MAX_TOKENS,
          enableTools: false,
          allowNativeBricks: allowNative,
          soulPreset: cfg.soulPreset || null,
          systemPromptOverride: cfg.systemPrompt || null,
          backendUrlOverride: bb?.backend_url || null,
          modelOverride: bb?.model_id || null,
          laneId: logicalSide,
        },
        {
          onEvent(evName, payload) {
            if (evName === "think" && payload.delta) {
              asst.think += String(payload.delta);
              renderLanePanel("A");
              renderLanePanel("B");
            } else if (evName === "content" && payload.delta) {
              asst.content += String(payload.delta);
              renderLanePanel("A");
              renderLanePanel("B");
            } else if (evName === "done") {
              asst.streaming = false;
              const rcpt = payload?.turn?.receipt || payload?.receipt || null;
              asst.receipt = rcpt;
              lane.lastReceipt = rcpt;
              if (!asst.content && payload?.turn?.content) {
                asst.content = String(payload.turn.content);
              }
            } else if (evName === "error") {
              asst.streaming = false;
              asst.content += `\n[Error: ${payload.error || "stream error"}]`;
            }
          },
        },
      );
    } catch (err) {
      asst.streaming = false;
      asst.content = `[Error: ${err.message}]`;
    } finally {
      asst.streaming = false;
      if (logicalSide === "A") arena.streamingA = false;
      else arena.streamingB = false;
      renderAll();
    }
  }

  async function handleSharedSubmit(evt) {
    evt.preventDefault();
    const input = $("compare-prompt");
    const prompt = String(input?.value || "").trim();
    if (!prompt) {
      showToast("Enter a prompt for Arena Compare", true);
      return;
    }
    if (arena.streamingA || arena.streamingB) return;

    if (arena.dispatchMode === "sequential") {
      const btn = $("btn-compare-run");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Running Sequentially…";
      }
      try {
        const res = await api.runMatchedCompare({
          message: prompt,
          mountFiles: [...state.compareSelectedFiles],
          maxTokens: DEFAULT_MAX_TOKENS,
          executionMode: "sequential",
          counterbalance: Boolean($("compare-counterbalance")?.checked),
        });
        arena.strictResult = res;
        state.lastCompareResult = res;
        const laneAData = res.lanes?.legacy_flat || {};
        const laneBData = res.lanes?.kv_os || {};
        arena.lanes.A.turns.push({ role: "user", content: prompt });
        arena.lanes.A.turns.push({ role: "assistant", content: laneAData.answer || "", think: "", streaming: false, receipt: laneAData.receipt || null });
        arena.lanes.A.lastReceipt = laneAData.receipt || null;
        arena.lanes.B.turns.push({ role: "user", content: prompt });
        arena.lanes.B.turns.push({ role: "assistant", content: laneBData.answer || "", think: "", streaming: false, receipt: laneBData.receipt || null });
        arena.lanes.B.lastReceipt = laneBData.receipt || null;
        showToast(`Strict sequential compare complete (${res.execution_order || "sequential_no_contention"})`);
        renderAll();
        onRefreshCore().catch(() => {});
      } catch (err) {
        showToast(`Compare failed: ${err.message}`, true);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Send to Both";
        }
      }
      return;
    }

    // Parallel C2 Live Streaming via Promise.allSettled
    arena.strictResult = null;
    if (input) input.value = "";
    await Promise.allSettled([
      streamSingleLane("A", prompt),
      streamSingleLane("B", prompt),
    ]);
    onRefreshCore().catch(() => {});
  }

  async function castVote(visualOutcome) {
    const laneVisA = getDisplayLane("A");
    const laneVisB = getDisplayLane("B");
    const sigA = laneConfigSignature(laneVisA);
    const sigB = laneConfigSignature(laneVisB);

    let canonicalWinner = visualOutcome;
    if (visualOutcome === "A" || visualOutcome === "B") {
      canonicalWinner = visualOutcome;
    }

    try {
      const res = await api.recordCompareVote({
        round_id: arena.roundId,
        winner: canonicalWinner,
        lane_a_id: sigA.id,
        lane_b_id: sigB.id,
        lane_a_label: sigA.label,
        lane_b_label: sigB.label,
        blind_mode: arena.blindMode,
        slot_flip: arena.slotFlip,
        execution_mode: arena.dispatchMode,
      });
      arena.eloSnapshot = res;
      arena.vote = { ...res.vote, visualWinner: visualOutcome };
      arena.revealed = true;
      showToast(`Vote recorded (${visualOutcome}) — Elo updated`);
      renderAll();
    } catch (err) {
      showToast(`Vote failed: ${err.message}`, true);
    }
  }

  function startNewRound() {
    arena.roundId = makeRoundId();
    arena.vote = null;
    arena.strictResult = null;
    arena.slotFlip = arena.blindMode ? pickRandomSlotFlip() : false;
    arena.revealed = !arena.blindMode;
    arena.lanes.A.threadId = `arena_a_${arena.roundId}`;
    arena.lanes.A.sessionId = `cmp:${arena.roundId}:lane:A`;
    arena.lanes.A.turns = [];
    arena.lanes.A.lastReceipt = null;
    arena.lanes.B.threadId = `arena_b_${arena.roundId}`;
    arena.lanes.B.sessionId = `cmp:${arena.roundId}:lane:B`;
    arena.lanes.B.turns = [];
    arena.lanes.B.lastReceipt = null;
    renderAll();
  }

  async function refreshElo() {
    try {
      arena.eloSnapshot = await api.getCompareElo();
      renderEloLeaderboard();
    } catch {
      // ignore offline
    }
  }

  function wire() {
    $("compare-form")?.addEventListener("submit", handleSharedSubmit);

    $("arena-solo-form-a")?.addEventListener("submit", (evt) => {
      evt.preventDefault();
      const inp = $("arena-solo-input-a");
      const msg = String(inp?.value || "").trim();
      if (!msg || arena.streamingA) return;
      inp.value = "";
      const targetSide = arena.blindMode && arena.slotFlip ? "B" : "A";
      streamSingleLane(targetSide, msg);
    });

    $("arena-solo-form-b")?.addEventListener("submit", (evt) => {
      evt.preventDefault();
      const inp = $("arena-solo-input-b");
      const msg = String(inp?.value || "").trim();
      if (!msg || arena.streamingB) return;
      inp.value = "";
      const targetSide = arena.blindMode && arena.slotFlip ? "A" : "B";
      streamSingleLane(targetSide, msg);
    });

    document.querySelectorAll("[data-arena-dispatch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        arena.dispatchMode = btn.dataset.arenaDispatch;
        renderProofAndControls();
      });
    });

    $("btn-arena-blind")?.addEventListener("click", () => {
      arena.blindMode = !arena.blindMode;
      arena.slotFlip = arena.blindMode ? pickRandomSlotFlip() : false;
      arena.revealed = !arena.blindMode;
      renderAll();
    });

    $("btn-arena-reveal")?.addEventListener("click", () => {
      arena.revealed = true;
      renderAll();
    });

    $("btn-arena-new-round")?.addEventListener("click", () => {
      startNewRound();
      showToast("Started fresh Arena round");
    });

    $("btn-arena-sync-scroll")?.addEventListener("click", () => {
      arena.syncScroll = !arena.syncScroll;
      renderProofAndControls();
    });

    // Synchronized scroll between Lane A and Lane B
    let syncing = false;
    const syncPair = (src, dst) => {
      src?.addEventListener("scroll", () => {
        if (!arena.syncScroll || syncing || !dst) return;
        syncing = true;
        dst.scrollTop = src.scrollTop;
        requestAnimationFrame(() => {
          syncing = false;
        });
      });
    };
    syncPair($("lane-a-output"), $("lane-b-output"));
    syncPair($("lane-b-output"), $("lane-a-output"));

    document.querySelectorAll("[data-arena-vote]").forEach((btn) => {
      btn.addEventListener("click", () => castVote(btn.dataset.arenaVote));
    });

    $("door-compare")?.addEventListener("change", (evt) => {
      const cfgEl = evt.target.closest("[data-lane-cfg]");
      if (cfgEl) {
        const side = cfgEl.dataset.laneCfg;
        const field = cfgEl.dataset.field;
        if (arena.lanes[side] && field) {
          arena.lanes[side].config[field] = cfgEl.value;
          renderLanePanel("A");
          renderLanePanel("B");
        }
        return;
      }
      const cb = evt.target.closest("[data-compare-file]");
      if (cb) {
        if (cb.checked) state.compareSelectedFiles.add(cb.dataset.compareFile);
        else state.compareSelectedFiles.delete(cb.dataset.compareFile);
      }
    });

    $("btn-compare-export")?.addEventListener("click", () => {
      const receipt = buildArenaReceiptV2({
        roundId: arena.roundId,
        dispatchMode: arena.dispatchMode,
        blindMode: arena.blindMode,
        revealed: arena.revealed,
        slotFlip: arena.slotFlip,
        vote: arena.vote,
        laneA: arena.lanes.A,
        laneB: arena.lanes.B,
        strictResult: arena.strictResult,
        maxTokens: DEFAULT_MAX_TOKENS,
      });
      downloadJson(`kvdeck_arena_${arena.roundId}.json`, receipt);
      showToast("Exported kvdeck.arena.receipt.v2 JSON");
    });
  }

  return { renderAll, renderFiles, refreshElo, wire };
}
