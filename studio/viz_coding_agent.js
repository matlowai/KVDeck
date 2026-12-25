/**
 * KVLink Studio — Dogfoodable KV-OS Coding Agent + Legacy vs KV-OS Memory Mode Toggle
 *
 * Modular controller providing:
 *  - Segmented `[KV-OS | Legacy]` memory mode toggle (`POST /api/studio/context-mode`,
 *    immutable per thread — switching on a used thread opens a clean sibling thread)
 *  - `Coding Agent` multi-round mode toggle routing composer submit through
 *    `POST /api/studio/agent/run` (shared `CodingToolbox`, `max_tokens >= 65536`)
 *  - Live Shadow Ledger pill (`projected, same trajectory` — Legacy projected vs KV-OS actual)
 *  - Mid-Turn `Amend in Place` steering button (`POST /api/studio/agent/amend`)
 */

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTokShort(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

export function renderShadowLedgerPillHtml(shadow, mode) {
  if (mode === "legacy") {
    return `<span class="badge agent-mode-badge is-legacy" title="Append-only linear history baseline (no KV bricks or W0 paging)">LEGACY · APPEND-ONLY</span>`;
  }
  if (!shadow || typeof shadow !== "object") {
    return `<span class="badge agent-mode-badge is-kvos" title="Composable KV-OS Agentic Memory">KV-OS AGENTIC</span>`;
  }
  const proj = Number(shadow.projected_legacy_cumulative_tokens || 0);
  const kvos = Number(shadow.kvos_cumulative_tokens || 0);
  const saved = Number(shadow.projected_cumulative_tokens_saved || 0);
  const tip = `Shadow Ledger (${shadow.label || "projected, same trajectory"}): Legacy projected ${proj.toLocaleString()}t vs KV-OS ${kvos.toLocaleString()}t (saved ~${saved.toLocaleString()}t)`;
  return `<span class="badge agent-mode-badge is-kvos" title="${escHtml(tip)}">KV-OS · ${escHtml(fmtTokShort(kvos))}t vs Legacy proj ${escHtml(fmtTokShort(proj))}t (${escHtml(shadow.label || "projected")})</span>`;
}

export function createCodingAgentController({
  sdk,
  toggleRootEl,
  agentChkEl,
  ribbonEl,
  onStatusBanner,
  openPrompt,
  renderMarkdown,
  refreshState,
}) {
  let currentMode = "kv_os";
  let runningThreadId = null;

  function syncToggleUI(mode) {
    currentMode = mode === "legacy" ? "legacy" : "kv_os";
    if (!toggleRootEl) return;
    toggleRootEl.querySelectorAll("[data-context-mode]").forEach((btn) => {
      const m = btn.dataset.contextMode;
      const isAct = m === currentMode;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-checked", isAct ? "true" : "false");
    });
    if (ribbonEl) {
      ribbonEl.classList.toggle("is-legacy-mode", currentMode === "legacy");
    }
  }

  function hydrateFromState(st) {
    const mode = st?.contextMode || st?.runtimeParams?.context_mode || "kv_os";
    syncToggleUI(mode);
  }

  if (toggleRootEl) {
    toggleRootEl.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("[data-context-mode]");
      if (!btn) return;
      const nextMode = btn.dataset.contextMode;
      if (!nextMode || nextMode === currentMode) return;
      try {
        const res = await sdk.agent.setContextMode(nextMode);
        syncToggleUI(res.context_mode || nextMode);
        if (typeof onStatusBanner === "function") {
          const sibNote = res.opened_sibling_thread
            ? " (opened clean sibling thread to prevent cross-mode bleed)"
            : "";
          onStatusBanner(
            `Memory mode -> ${nextMode === "legacy" ? "Legacy Turn-Based" : "KV-OS Agentic"}${sibNote}`,
          );
        }
        if (typeof refreshState === "function") await refreshState();
      } catch (err) {
        if (typeof onStatusBanner === "function") {
          onStatusBanner(`Mode switch failed: ${err.message}`);
        }
      }
    });
  }

  function isCodingAgentEnabled() {
    return Boolean(agentChkEl && agentChkEl.checked);
  }

  // Words that no agent has read go back into the box.
  function giveBack(texts) {
    const box = document.getElementById("chat-input");
    if (box && texts?.length) box.value = [box.value, ...texts].filter(Boolean).join("\n\n");
  }

  async function runTurn(message, { userBubbleEl, contentEl, metaEl, thinkEl }) {
    const mode = currentMode;
    runningThreadId = sdk.getState()?.activeThreadId || null;

    // Attach Amend-in-Place pencil button to active user bubble for live round-boundary steering
    let amendBtn = null;
    if (userBubbleEl) {
      amendBtn = document.createElement("button");
      amendBtn.type = "button";
      amendBtn.className = "btn btn-xs agent-amend-btn";
      amendBtn.textContent = "✏ Amend";
      amendBtn.title =
        "Write to the agent while it works. It reads this before its next step, and the task stays as it is";
      amendBtn.addEventListener("click", async () => {
        if (!runningThreadId) return;
        const promptFn = typeof openPrompt === "function" ? openPrompt : null;
        if (!promptFn) return;
        const updated = await promptFn({
          title: "Write to the agent",
          label: "It reads this before its next step. The task stays as it is:",
          defaultValue: "",
          confirmLabel: "Send",
        });
        if (!updated || !updated.trim()) return;
        try {
          await sdk.agent.amend(runningThreadId, updated.trim());
          amendBtn.textContent = "✏ Queued";
          if (typeof onStatusBanner === "function") {
            onStatusBanner("Waiting for the agent's next step.");
          }
        } catch (err) {
          giveBack([updated.trim()]);
          if (typeof onStatusBanner === "function") {
            onStatusBanner(`Not sent, your words are in the box: ${err.message}`);
          }
        }
      });
      userBubbleEl.appendChild(amendBtn);
    }

    const stepsEl = document.createElement("div");
    stepsEl.className = "agent-steps-feed";
    if (contentEl && contentEl.parentElement) {
      contentEl.parentElement.insertBefore(stepsEl, contentEl);
    }

    let contentAcc = "";
    let thinkAcc = "";
    try {
      await sdk.agent.run(
        message,
        {
          mount(d) {
            if (d.thread_id) runningThreadId = d.thread_id;
            const shadowHtml = renderShadowLedgerPillHtml(d.shadow_ledger, d.context_mode || mode);
            if (metaEl) {
              metaEl.innerHTML = `${shadowHtml} <span>Round ${escHtml(d.round)} · ${escHtml(fmtTokShort(d.prompt_tokens))}t prompt · compose ${escHtml(Number(d.compose_ms || 0).toFixed(1))}ms</span>`;
            }
          },
          agent_amendment(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-amend";
            row.textContent = `✏ Round ${d.round} amended (${d.mode}): ${String(d.new_request || "").slice(0, 120)}`;
            stepsEl.appendChild(row);
          },
          agent_message(d) {
            if (d.state === "too_late") giveBack(d.messages.map((m) => m.text));
          },
          context_relief(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-relief";
            row.textContent = `♻ Round ${d.round} relief (${d.action}): ${d.honest_label || d.offloaded || `${d.compacted_messages || 0} msgs compacted`}`;
            stepsEl.appendChild(row);
          },
          tool_call(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-call";
            const argPreview = JSON.stringify(d.arguments || {}).slice(0, 100);
            row.textContent = `⚙ R${d.round} ${d.tool}(${argPreview})`;
            stepsEl.appendChild(row);
          },
          tool_result(d) {
            const row = document.createElement("div");
            row.className = `agent-step-chip ${d.ok ? "is-ok" : "is-err"}`;
            row.textContent = `${d.ok ? "✓" : "✕"} R${d.round} ${d.tool}: ${String(d.summary || "").slice(0, 140)}`;
            stepsEl.appendChild(row);
          },
          tool_stream(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip";
            row.textContent = `↳ [${d.stream || "out"}] ${String(d.chunk || "").trim().slice(0, 140)}`;
            stepsEl.appendChild(row);
          },
          aborted() {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-amend";
            row.textContent = "⏹ Coding Agent stopped by human";
            stepsEl.appendChild(row);
          },
          agent_followup(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-amend";
            row.textContent = `↪ Running queued follow-up: ${String(d.message || "").slice(0, 120)}`;
            stepsEl.appendChild(row);
          },
          tool_parse_error(d) {
            const row = document.createElement("div");
            row.className = "agent-step-chip is-err";
            row.textContent = `⚠ R${d.round} tool JSON error bounced back (${(d.errors || []).length})`;
            stepsEl.appendChild(row);
          },
          reasoning(d) {
            thinkAcc += d.delta || "";
            if (thinkEl) {
              thinkEl.classList.remove("hidden");
              const body = thinkEl.querySelector(".think-body");
              if (body) body.textContent = thinkAcc;
            }
          },
          token(d) {
            contentAcc += d.delta || "";
            if (contentEl) contentEl.textContent = contentAcc;
          },
          error(d) {
            if (contentEl) contentEl.textContent = `Coding Agent error: ${d.error}`;
          },
          done(d) {
            if (d.timed_out && contentEl) {
              contentEl.textContent = "Time limit reached. The coding turn is incomplete.";
            } else if (contentAcc.trim() && contentEl) {
              contentEl.classList.add("assistant-md");
              contentEl.innerHTML =
                typeof renderMarkdown === "function" ? renderMarkdown(contentAcc) : escHtml(contentAcc);
            }
            if (metaEl) {
              const shadowHtml = renderShadowLedgerPillHtml(d.shadow_ledger, d.context_mode || mode);
              metaEl.innerHTML = `${shadowHtml} <span>${d.aborted ? "Stopped · " : ""}${escHtml(d.rounds || 1)} rd · MeanGen ${escHtml(d.mean_gen || 0)}t · MaxGen ${escHtml(d.max_gen || 0)}t · Cutoffs ${escHtml(d.cutoffs || 0)} · ${escHtml(d.wall_s || 0)}s</span>`;
            }
          },
        },
        {
          contextMode: mode,
          threadId: runningThreadId,
          interactiveApprovals: true,
        },
      );
    } finally {
      runningThreadId = null;
      if (amendBtn) amendBtn.remove();
      document.getElementById("btn-abort-agent")?.classList.add("hidden");
      document.getElementById("btn-followup-agent")?.classList.add("hidden");
      if (typeof refreshState === "function") await refreshState();
    }
  }

  return {
    getMode: () => currentMode,
    isCodingAgentEnabled,
    hydrateFromState,
    runTurn,
  };
}
