/**
 * KVDeck Studio — Side-by-Side Coding A/B Workbench (`KVDeck-OS` vs `Pi / Classic KV Chain`)
 *
 * Lets developers dogfood real Qwen4-35B coding tasks across two independent project
 * directories side by side:
 *  - Left Pane (`dir_a`): KVDeck-OS Agentic Harness (composable KV bricks, W0 working
 *    memory, AST slicing, bash 3-hash rescan, live Glue DPO LoRA scale & 5.25 KiB Loop
 *    Detector/Breaker overthinking controls, Amend-in-Place).
 *  - Right Pane (`dir_b`): Real `pi` CLI (`--mode rpc`, classic append-only KV prefix
 *    chain on the same local Qwen4 endpoint) OR built-in Pi-Linear fallback.
 *  - Per-turn inspection (`git diff --stat` + metrics) and persistent Lab Notes
 *    (`winner`, diagnostic tags, `why_better`, `harness_idea`) exported to Markdown.
 */

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTok(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

function fmtMs(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(2)}s`;
  return `${Math.round(v)}ms`;
}

// Keep reviewer observations entirely outside the SDK, model context and journal.
function mountPrivateNotes(host) {
  const dialog = document.createElement("dialog");
  dialog.className = "cab-private-dialog";
  dialog.setAttribute("aria-labelledby", "cab-private-title");
  dialog.innerHTML = `
    <h3 id="cab-private-title">Private note</h3>
    <p class="cab-private-target"></p>
    <label>Observation
      <textarea rows="5" maxlength="4000" autocomplete="off" spellcheck="false"
        placeholder="What went wrong? Which evidence would have helped?"></textarea>
    </label>
    <p>Notes only · This browser profile on this Studio origin. Excluded from model requests and journal exports.</p>
    <details><summary>Previous versions</summary><ol></ol></details>
    <p role="status"></p>
    <div class="cab-private-actions">
      <button type="button" class="btn" data-action="delete">Delete history</button>
      <button type="button" class="btn" data-action="cancel">Cancel</button>
      <button type="button" class="btn btn-accent" data-action="save">Save privately</button>
    </div>`;
  host.append(dialog);
  const find = selector => dialog.querySelector(selector);
  const text = find("textarea");
  const status = find('[role="status"]');
  const remove = find('[data-action="delete"]');
  const save = find('[data-action="save"]');
  let active, pending = false;
  let dbPromise;
  function database() {
    if (!dbPromise) {
      dbPromise = new Promise((resolve, reject) => {
        const open = indexedDB.open("kvdeck-private-observations", 1);
        open.onupgradeneeded = () => open.result.createObjectStore("notes");
        open.onsuccess = () => resolve(open.result);
        open.onerror = () => reject(open.error);
        open.onblocked = () => reject(new Error("Storage blocked"));
      }).catch(error => { dbPromise = null; throw error; });
    }
    return dbPromise;
  }
  async function access(key, change) {
    const db = await database();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("notes", change ? "readwrite" : "readonly");
      const store = tx.objectStore("notes");
      const read = store.get(key);
      let record;
      tx.oncomplete = () => resolve(record);
      tx.onabort = () => reject(tx.error || new Error("Conflict"));
      read.onsuccess = () => {
        record = read.result;
        if (!change) return;
        if (record?.version !== change.expected) {
          tx.abort();
          return;
        }
        if (change.erase) {
          store.delete(key);
          record = undefined;
        } else {
          record = { visibility: "notes_only", version: crypto.randomUUID(),
            history: [...(record?.history || []), { at: new Date().toISOString(), comment: change.comment }] };
          store.put(record, key);
        }
      };
    });
  }
  async function show(button) {
    if (dialog.open || pending) return;
    const target = { button, key: button.dataset.privateKey };
    active = target;
    find(".cab-private-target").textContent = button.title;
    text.disabled = save.disabled = true;
    remove.hidden = true;
    status.textContent = "Loading…";
    dialog.showModal();
    try {
      const record = await access(target.key);
      if (active !== target) return;
      target.version = record?.version;
      const history = record?.history || [];
      text.value = history.at(-1)?.comment || "";
      remove.hidden = !record;
      find("details").hidden = history.length < 2;
      for (const item of history.slice(0, -1).reverse()) {
        const li = document.createElement("li");
        li.textContent = new Date(item.at).toLocaleString() + " · " + item.comment;
        find("ol").append(li);
      }
      text.disabled = save.disabled = false;
      status.textContent = record ? "Saved on this browser" : "";
      text.focus();
    } catch {
      if (active === target) status.textContent = "Local storage unavailable. No note saved.";
    }
  }
  async function write(erase) {
    if (pending || !active || text.disabled) return;
    if (!erase && !text.value.trim()) {
      status.textContent = "Write an observation or cancel.";
      return;
    }
    if (erase && !active.confirm) {
      active.confirm = true;
      remove.textContent = "Confirm deletion";
      status.textContent = "This removes this note and all its versions.";
      return;
    }
    pending = true;
    try {
      const record = await access(active.key, {
        expected: active.version, erase, comment: text.value.trim()
      });
      active.button.textContent = record ? "● Private note" : "+ Private note";
      dialog.close();
    } catch {
      status.textContent = "Could not save. Check browser storage or reopen to review a newer version.";
    } finally { pending = false; }
  }
  save.onclick = () => write(false);
  remove.onclick = () => write(true);
  find('[data-action="cancel"]').onclick = () => { if (!pending) dialog.close(); };
  dialog.oncancel = event => { if (pending) event.preventDefault(); };
  dialog.onclose = () => {
    active = null;
    text.value = "";
    find("ol").replaceChildren();
    find("details").open = false;
    remove.textContent = "Delete history";
  };
  const handler = event => {
    const button = event.target.closest("[data-private-key]");
    if (button) show(button);
  };
  host.addEventListener("click", handler);
  return {
    refresh() {
      for (const button of host.querySelectorAll("[data-private-key]")) {
        access(button.dataset.privateKey).then(record => {
          if (record && button.isConnected) button.textContent = "● Private note";
        }).catch(() => {});
      }
    },
    destroy() {
      host.removeEventListener("click", handler);
      dialog.remove();
      dbPromise?.then(db => db.close()).catch(() => {});
    }
  };
}

export function mountCodingABPanel(sdk, hostEl, { onActivateTab } = {}) {
  if (!hostEl) {
    return { refresh: () => {}, unmount: () => {} };
  }

  let statusData = null;
  let running = false;
  let activeLiveTurn = null;

  hostEl.innerHTML = `
    <div class="cab-shell">
      <dialog id="cab-trial-dialog" aria-labelledby="cab-trial-title" style="color:var(--text);background:var(--bg-panel);border:1px solid var(--border);border-radius:12px;max-width:430px;padding:24px">
        <strong id="cab-trial-title">Start a matched trial?</strong>
        <p>Both agents get separate fresh copies of <code id="cab-trial-source" style="overflow-wrap:anywhere"></code>.</p>
        <p>Both can list, read, edit and write files. KVDeck runs first, then real pi. Studio checks opening cache reads on the shared server.</p>
        <label><input type="checkbox" id="cab-trial-shell" /> Allow shell on both sides</label>
        <p class="muted-label">Shell commands run automatically with Studio’s permissions. This setting stays fixed for the trial.</p>
        <form method="dialog"><button class="btn">Cancel</button>
          <button type="button" id="cab-create-trial" class="btn btn-accent">Create fresh copies</button>
        </form>
      </dialog>
      <div class="cab-header">
        <div class="cab-title-row">
          <div class="cab-title-left">
            <span class="cab-title">⚔ Coding A/B Workbench</span>
            <span id="cab-backend-pill" class="badge">Backend: checking…</span>
            <span id="cab-pi-pill" class="badge">pi CLI: checking…</span>
          </div>
          <div class="cab-title-actions">
            <button type="button" id="cab-btn-diff" class="btn btn-xs" title="Inspect git diff --stat across Dir A and Dir B">Diff A vs B</button>
            <button type="button" id="cab-btn-export" class="btn btn-xs" title="Download full A/B session metrics and Lab Notes as Markdown">↓ Export Notes (.md)</button>
            <button type="button" id="cab-btn-trial" class="btn btn-xs" title="Compare fresh copies with real pi and choose shared tools.">Matched trial</button>
            <button type="button" id="cab-btn-new" class="btn btn-xs" title="Start a clean A/B comparison session">New Session</button>
            <button type="button" id="cab-btn-fullscreen" class="btn btn-xs" aria-pressed="false" title="Toggle fullscreen Coding A/B workspace">⛶ Expand</button>
          </div>
        </div>

        <details id="cab-pi-settings">
          <summary class="cab-notes-hdr"><strong>Choose pi installation</strong> · <span id="cab-pi-location"></span></summary>
          <div class="cab-input-row">
            <label class="cab-lbl" for="cab-pi-path">pi executable on the Studio host</label>
            <input id="cab-pi-path" type="text" class="cab-input" spellcheck="false" autocomplete="off"
              placeholder="Absolute path, e.g. ~/.local/bin/pi" aria-describedby="cab-pi-help" />
            <button type="button" id="cab-pi-connect" class="btn btn-xs">Use this pi</button>
            <button type="button" id="cab-pi-auto" class="btn btn-xs">Auto-detect</button>
          </div>
          <div id="cab-pi-help" class="muted-label">Use a trusted npm installation on this host. Keep the two project directories separate.</div>
          <div id="cab-pi-result" role="status" class="cab-lbl"></div>
        </details>
        <div class="cab-config-grid">
          <div class="cab-cfg-group">
            <label class="cab-lbl" for="cab-dir-a">Dir A (KVDeck-OS)</label>
            <input id="cab-dir-a" class="cab-input" type="text" placeholder="/path/to/project-a" aria-label="Project Directory A for KVDeck-OS Agent" />
          </div>
          <div class="cab-cfg-group">
            <label class="cab-lbl" for="cab-dir-b">Dir B (Pi / Classic)</label>
            <div class="cab-input-row">
              <input id="cab-dir-b" class="cab-input" type="text" placeholder="Auto-cloned scratch copy or custom dir" aria-label="Project Directory B for Pi Classic Agent" />
              <button type="button" id="cab-btn-clone-b" class="btn btn-xs" title="Create a clean standalone scratch copy of Dir A for Dir B (zero git worktree)">⧉ Clone A → B</button>
            </div>
          </div>
          <div class="cab-cfg-group cab-cfg-controls">
            <label class="cab-lbl" for="cab-right-engine">Right Baseline</label>
            <select id="cab-right-engine" class="select-compact" aria-label="Right pane classic baseline engine">
              <option value="pi_cli">Real pi CLI (RPC)</option>
              <option value="legacy_builtin">Built-in Pi-Linear</option>
            </select>
          </div>
          <div class="cab-cfg-group cab-cfg-controls">
            <label class="cab-lbl" for="cab-exec-mode">Run Mode</label>
            <select id="cab-exec-mode" class="select-compact" aria-label="Execution mode for dual-pane runs">
              <option value="sequential">Sequential (A then B)</option>
              <option value="parallel">Parallel (Live Race)</option>
            </select>
          </div>
        </div>

        <div class="cab-overthink-bar">
          <span class="muted-label" id="cab-tool-policy">Agents can edit and run commands automatically.</span>
          <span class="cab-bar-label">KVDeck-OS Overthinking Controls:</span>
          <label class="cab-inline-ctrl">
            <span>DPO LoRA</span>
            <select id="cab-dpo-scale" class="select-compact" aria-label="KVDeck-OS Glue DPO LoRA scale">
              <option value="0">0.00 (off)</option>
              <option value="0.25">0.25</option>
              <option value="0.35" selected>0.35 (default)</option>
              <option value="0.5">0.50</option>
            </select>
          </label>
          <label class="cab-inline-ctrl">
            <span>Loop Breaker</span>
            <select id="cab-loop-mode" class="select-compact" aria-label="KVDeck-OS 5.25 KiB Loop Breaker mode">
              <option value="monitor">monitor</option>
              <option value="nudge">nudge</option>
              <option value="cut">cut</option>
            </select>
          </label>
          <label class="cab-inline-ctrl">
            <span>Profile</span>
            <select id="cab-loop-profile" class="select-compact" aria-label="KVDeck-OS loop detector language profile">
              <option value="auto">auto</option>
              <option value="pooled_multilang">pooled (0% FP)</option>
              <option value="python">python</option>
              <option value="js-ts">js/ts</option>
              <option value="rust">rust</option>
            </select>
          </label>
          <button type="button" id="cab-btn-apply" class="btn btn-xs btn-accent">Save Config</button>
          <span id="cab-status-msg" class="cab-status-msg" role="status" aria-live="polite"></span>
        </div>
      </div>

      <div class="cab-split-lanes">
        <!-- LEFT LANE: KVDeck-OS Agent -->
        <section class="cab-lane cab-lane-kvos" aria-label="KVDeck-OS Agentic Harness pane">
          <div class="cab-lane-hdr">
            <div class="cab-lane-title-wrap">
              <strong>KVDeck-OS Agent</strong>
              <span class="badge cab-badge-kvos">Composable Bricks · W0 · AST</span>
            </div>
            <div class="cab-lane-actions">
              <button type="button" id="cab-steer-left" class="btn btn-xs hidden" title="Amend active KVDeck-OS turn at next round boundary">✏ Amend</button>
            </div>
          </div>
          <div id="cab-left-stream" class="cab-lane-scroll"></div>
          <div class="cab-lane-solo-bar">
            <input id="cab-left-solo-input" class="cab-input" type="text" placeholder="Talk to KVDeck-OS (Dir A) only…" aria-label="Prompt for KVDeck-OS Agent only" />
            <button type="button" id="cab-left-solo-send" class="btn btn-xs">Send A</button>
          </div>
        </section>

        <!-- RIGHT LANE: Pi / Classic KV Chain -->
        <section class="cab-lane cab-lane-pi" aria-label="Pi Classic Linear KV Chain pane">
          <div class="cab-lane-hdr">
            <div class="cab-lane-title-wrap">
              <strong>Pi / Classic KV Chain</strong>
              <span id="cab-right-engine-badge" class="badge cab-badge-pi">Append-Only Linear</span>
            </div>
            <div class="cab-lane-actions">
              <button type="button" id="cab-steer-right" class="btn btn-xs hidden" title="Send steering message to Pi / Classic agent mid-turn">✏ Steer</button>
            </div>
          </div>
          <div id="cab-right-stream" class="cab-lane-scroll"></div>
          <div class="cab-lane-solo-bar">
            <input id="cab-right-solo-input" class="cab-input" type="text" placeholder="Talk to Pi / Classic (Dir B) only…" aria-label="Prompt for Pi Classic Agent only" />
            <button type="button" id="cab-right-solo-send" class="btn btn-xs">Send B</button>
          </div>
        </section>
      </div>

      <div id="cab-diff-drawer" class="cab-diff-drawer hidden" aria-label="Git diff comparison between Dir A and Dir B"></div>

      <div class="cab-composer">
        <textarea
          id="cab-both-prompt"
          class="cab-prompt-input"
          rows="2"
          aria-label="Shared coding task prompt for both KVDeck-OS and Pi Classic agents"
          placeholder="Give both agents a real coding task (e.g., 'Find the bug in X, write a regression test, run pytest, and summarize your fix') — Ctrl+Enter sends to Both (A + B)…"
        ></textarea>
        <div class="cab-composer-btns">
          <button type="button" id="cab-btn-send-both" class="btn btn-accent">⚔ Send to Both (A + B)</button>
        </div>
      </div>

      <details class="cab-notes-section" aria-label="Per-turn comparison notes and harness journal">
        <summary class="cab-notes-hdr">
          <strong>Turn Inspector &amp; Harness Lab Notes</strong>
          <span class="muted-label">Score each turn, tag failure modes, and capture KVDeck-OS harness upgrades</span>
        </summary>
        <div id="cab-notes-list" class="cab-notes-list"></div>
      </details>
    </div>
  `;

  const privateNotes = mountPrivateNotes(hostEl);
  const $ = (sel) => hostEl.querySelector(sel);

  function setStatus(msg) {
    const el = $("#cab-status-msg");
    if (el) el.textContent = msg || "";
  }

  function renderLaneReceiptChips(rec, lane) {
    if (!rec) return `<span class="muted-label">Not run on this turn</span>`;
    if (rec.ok === false) {
      return `<span class="badge cab-badge-err">Error: ${escHtml(String(rec.error || "failed").slice(0, 90))}</span>`;
    }
    const chips = [
      `Σ TTFT ${fmtMs(rec.total_ttft_ms)}`,
      `${rec.rounds || 1} rd`,
      `Gen ${fmtTok(rec.total_gen)}t (Mean ${fmtTok(rec.mean_gen)}t)`,
      `Think ${fmtTok(rec.think_tokens)}t`,
      `Cutoffs ${rec.cutoffs || 0}`,
      `${Number(rec.wall_s || 0).toFixed(1)}s`,
    ];
    if (lane === "right" && rec.engine) {
      chips.unshift(rec.engine === "pi_cli" ? `pi ${rec.pi_version || "RPC"}` : "Pi-Linear");
    }
    if (lane === "left" && rec.round_timings?.[0]?.cached_tokens != null) {
      const first = rec.round_timings[0];
      chips.push(`Start cached ${first.cached_tokens}t · mounted ${first.mounted_tokens}t`);
    }
    if (lane === "left" && rec.peak_p_loop) {
      chips.push(`peak p_loop ${Number(rec.peak_p_loop).toFixed(2)}`);
    }
    if (lane === "left" && rec.shadow_ledger) {
      chips.push(
        `KV-OS ${fmtTok(rec.shadow_ledger.kvos_cumulative_tokens)}t vs proj ${fmtTok(rec.shadow_ledger.projected_legacy_cumulative_tokens)}t`
      );
    }
    if (lane === "right" && rec.engine === "pi_cli") {
      const [first, ...later] = rec.cache_reads_by_call || [];
      const label = rec.pi_rpc_turn === 1 ? "RPC opening" : "Turn start";
      if (first == null) {
        chips.push("First call cache unknown");
        if (rec.cache_read_tokens) chips.push(`Σ cache reads ${fmtTok(rec.cache_read_tokens)}t`);
      } else {
        const flag = rec.pi_rpc_turn === 1 && first > 0 ? "⚠ " : "";
        chips.push(`${flag}${label} cached ${first}t`);
        if (later.length) {
          const count = later.some(n => n == null) ? "unknown" : `${later.reduce((a, b) => a + b, 0)}t`;
          chips.push(`Later calls cached ${count}`);
        }
      }
    }
    if (rec.compactions) chips.push(`compactions ${rec.compactions}`);
    if (rec.offloads) chips.push(`offloads ${rec.offloads}`);
    return chips.map((c) => `<span class="cab-metric-chip">${escHtml(c)}</span>`).join("");
  }

  function renderTurnCardHtml(turn, lane) {
    const rec = lane === "left" ? turn.left : turn.right;
    if (!rec) {
      return `
        <article class="cab-turn-card is-skipped">
          <div class="cab-turn-hdr"><span>Turn #${escHtml(turn.turn_idx)}</span><span class="muted-label">Skipped (other lane only)</span></div>
          <div class="cab-turn-prompt">${escHtml(turn.prompt)}</div>
        </article>
      `;
    }
    const tools = Array.isArray(rec.tool_events) ? rec.tool_events : [];
    const privateButton = (index, label) => {
      const key = JSON.stringify([1, statusData.session.session_id, turn.turn_idx, turn.timestamp, lane, index]);
      const caption = `Lane ${lane === "left" ? "A" : "B"} · Turn ${turn.turn_idx} · ${label}`;
      return `<button type="button" class="btn btn-xs cab-private-open" data-private-key="${escHtml(key)}"
        title="${escHtml(caption)}" aria-label="Private note for ${escHtml(caption)}">+ Private note</button>`;
    };
    const toolRows = tools
      .map(
        (te, i) =>
          `<div class="cab-private-row"><div class="agent-step-chip ${te.ok ? "is-ok" : "is-err"}">${te.ok ? "✓" : "✕"} R${escHtml(te.round || 1)} ${escHtml(te.tool)}: ${escHtml(String(te.summary || "").slice(0, 120))}</div>${privateButton(i, `Tool ${i + 1} · ${te.tool}`)}</div>`
      )
      .join("");
    const diff = lane === "left" ? turn.left_diff : turn.right_diff;
    const changed = Array.isArray(diff?.changed_files) ? diff.changed_files : [];
    const changedHtml = changed.length
      ? `<div class="cab-changed-files">Changed (${changed.length}): ${changed.slice(0, 6).map((f) => `<code>${escHtml(f)}</code>`).join(" ")}</div>`
      : "";
    return `
      <article class="cab-turn-card">
        <div class="cab-turn-hdr">
          <strong>Turn #${escHtml(turn.turn_idx)}</strong>
          <div class="cab-chip-row">${renderLaneReceiptChips(rec, lane)}</div>
        </div>
        <div class="cab-turn-prompt">${escHtml(turn.prompt)}</div>
        ${toolRows ? `<div class="agent-steps-feed">${toolRows}</div>` : ""}
        <div class="cab-turn-answer">${escHtml(rec.final_text || (rec.error ? `Error: ${rec.error}` : "(no text reply)"))}</div>
        ${changedHtml}
        ${privateButton(-1, "Response")}
      </article>
    `;
  }

  function renderNotesList(session, diagTags) {
    const listEl = $("#cab-notes-list");
    if (!listEl) return;
    const turns = Array.isArray(session?.turns) ? session.turns : [];
    if (!turns.length) {
      listEl.innerHTML = `<div class="muted-label cab-empty">Run a side-by-side turn above to inspect trajectories, diffs, and log your harness notes here.</div>`;
      return;
    }
    listEl.innerHTML = turns
      .slice()
      .reverse()
      .map((t) => {
        const note = t.note || {};
        const win = String(note.winner || "");
        const activeTags = new Set(Array.isArray(note.tags) ? note.tags : []);
        const fileCount = (diff) => diff?.available ? `${diff.changed_files.length} files` : "Git unavailable";
        return `
          <div class="cab-note-card" data-note-turn="${escHtml(t.turn_idx)}">
            <div class="cab-note-top">
              <div class="cab-note-title">
                <strong>Turn #${escHtml(t.turn_idx)}</strong>
                <span class="cab-note-prompt-preview">${escHtml(String(t.prompt || "").slice(0, 96))}</span>
              </div>
              <div class="cab-note-mini-stats">
                <span>A: ${t.left?.ok ? `${fmtMs(t.left.wall_s * 1000)} · ${fmtTok(t.left.total_gen)}t · ${fileCount(t.left_diff)}` : "—"}</span>
                <span>B: ${t.right?.ok ? `${fmtMs(t.right.wall_s * 1000)} · ${fmtTok(t.right.total_gen)}t · ${fileCount(t.right_diff)}` : "—"}</span>
              </div>
            </div>
            <div class="cab-winner-row" role="group" aria-label="Winner for Turn ${escHtml(t.turn_idx)}">
              <span class="cab-mini-lbl">Winner:</span>
              ${[
                ["kv_os", "KVDeck-OS"],
                ["tie", "Tie"],
                ["pi_classic", "Pi / Classic"],
                ["both_failed", "Both Failed"],
              ]
                .map(
                  ([val, lbl]) =>
                    `<button type="button" class="btn btn-xs cab-win-btn ${win === val ? "active" : ""}" data-win-val="${val}" aria-pressed="${win === val ? "true" : "false"}">${lbl}</button>`
                )
                .join("")}
            </div>
            <div class="cab-tags-row" role="group" aria-label="Diagnostic tags for Turn ${escHtml(t.turn_idx)}">
              ${(diagTags || [])
                .map(
                  (tg) =>
                    `<button type="button" class="cab-tag-pill ${activeTags.has(tg) ? "active" : ""}" data-tag="${escHtml(tg)}" aria-pressed="${activeTags.has(tg) ? "true" : "false"}">${escHtml(tg)}</button>`
                )
                .join("")}
            </div>
            <div class="cab-note-inputs">
              <textarea class="cab-note-why" rows="2" aria-label="Why one agent did better on Turn ${escHtml(t.turn_idx)}" placeholder="Why did one agent do better on this turn? (tool calls, context drift, overthinking, accuracy…)">${escHtml(note.why_better || "")}</textarea>
              <textarea class="cab-note-idea" rows="2" aria-label="KVDeck-OS harness optimization idea for Turn ${escHtml(t.turn_idx)}" placeholder="What KVDeck-OS superpower / harness tweak could improve this next? (SIGKV, W0 pin, AST slice, DPO scale, loop cut…)">${escHtml(note.harness_idea || "")}</textarea>
            </div>
            <div class="cab-note-actions">
              <button type="button" class="btn btn-xs btn-accent cab-btn-save-note">Save Turn #${escHtml(t.turn_idx)} Note</button>
              <span class="cab-note-saved muted-label">${note.updated_at ? "Saved ✓" : ""}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderAll() {
    if (!statusData) return;
    const sess = statusData.session || {};
    const pi = statusData.pi || {};
    const be = statusData.backend || {};

    const trial = Boolean(sess.trial_id);
    const check = sess.turns?.[0]?.opening_check;
    $("#cab-tool-policy").textContent = trial
      ? `Matched · list, read, edit, write · shell ${sess.allow_shell ? "on" : "off"} · Opening check: ${check || "pending"}`
      : "Agents can edit and run commands automatically.";
    for (const id of ["dir-a", "dir-b", "right-engine", "exec-mode", "btn-clone-b", "btn-apply",
                      "dpo-scale", "loop-mode", "loop-profile", "pi-path", "pi-connect", "pi-auto",
                      "left-solo-send", "right-solo-send", "left-solo-input", "right-solo-input"]) {
      $("#cab-" + id).disabled = trial || running;
    }
    $("#cab-btn-send-both").disabled = running || Boolean(trial && check && check !== "pass");
    const bePill = $("#cab-backend-pill");
    if (bePill) {
      bePill.textContent = `Model: ${be.model_id || "offline"} (${be.adapter_name || "adapter"})`;
    }
    const piPill = $("#cab-pi-pill");
    if (piPill) {
      piPill.textContent = pi.available ? `pi CLI: v${pi.version || "ready"}` : "pi CLI unavailable";
      piPill.classList.toggle("cab-badge-kvos", Boolean(pi.available));
    }

    $("#cab-pi-location").textContent = pi.error || pi.path || "Auto-detect or enter a path";
    if (!$("#cab-pi-settings").open) $("#cab-pi-path").value = sess.pi_binary || "";
    const dirAEl = $("#cab-dir-a");
    if (dirAEl && document.activeElement !== dirAEl) dirAEl.value = sess.dir_a || "";
    const dirBEl = $("#cab-dir-b");
    if (dirBEl && document.activeElement !== dirBEl) dirBEl.value = sess.dir_b || "";
    const reEl = $("#cab-right-engine");
    if (reEl) reEl.value = sess.right_engine || "legacy_builtin";
    const emEl = $("#cab-exec-mode");
    if (emEl) emEl.value = sess.execution_mode || "sequential";

    const lc = sess.left_controls || {};
    if ($("#cab-dpo-scale")) $("#cab-dpo-scale").value = String(lc.dpo_scale ?? 0.35);
    if ($("#cab-loop-mode")) $("#cab-loop-mode").value = String(lc.loop_breaker_mode || "monitor");
    if ($("#cab-loop-profile")) $("#cab-loop-profile").value = String(lc.loop_detector_profile || "auto");

    const rBadge = $("#cab-right-engine-badge");
    if (rBadge) {
      const usingRealPi = sess.right_engine === "pi_cli" && pi.available && be.live_http;
      rBadge.textContent = usingRealPi
        ? `Real pi v${pi.version || ""} · Linear KV`
        : sess.right_engine === "pi_cli" ? "Real pi unavailable" : "Built-in Pi-Linear · Append-Only";
    }

    const turns = Array.isArray(sess.turns) ? sess.turns : [];
    const leftHost = $("#cab-left-stream");
    const rightHost = $("#cab-right-stream");
    if (leftHost && !running) {
      leftHost.innerHTML = turns.length
        ? turns.map((t) => renderTurnCardHtml(t, "left")).join("")
        : `<div class="muted-label cab-empty">KVDeck-OS Agent ready on <code>${escHtml(sess.dir_a || "(workspace)")}</code>.<br/>Uses composable KV bricks, W0 working memory, AST slicing, bash 3-hash rescan &amp; overthinking controls.</div>`;
      leftHost.scrollTop = leftHost.scrollHeight;
    }
    if (rightHost && !running) {
      rightHost.innerHTML = turns.length
        ? turns.map((t) => renderTurnCardHtml(t, "right")).join("")
        : `<div class="muted-label cab-empty">Pi / Classic KV Chain ready on <code>${escHtml(sess.dir_b || "(auto-clones scratch copy of Dir A on first run)")}</code>.<br/>Uses classic append-only linear KV chains on the exact same model for an honest A/B baseline.</div>`;
      rightHost.scrollTop = rightHost.scrollHeight;
    }

    renderNotesList(sess, statusData.diagnostic_tags || []);
    privateNotes.refresh();
  }

  async function refresh() {
    try {
      statusData = await sdk.ab.status();
      renderAll();
    } catch (err) {
      setStatus(`Load failed: ${err.message}`);
    }
  }

  async function applyConfig({ reset = false, piPath } = {}) {
    if (running) return;
    const connecting = piPath !== undefined;
    try {
      statusData = await sdk.ab.configure({
        reset,
        dir_a: $("#cab-dir-a")?.value?.trim() || undefined,
        dir_b: $("#cab-dir-b")?.value?.trim(),
        ...(connecting ? { pi_binary: piPath } : {}),
        right_engine: connecting ? "pi_cli" : $("#cab-right-engine")?.value,
        execution_mode: $("#cab-exec-mode")?.value,
        left_controls: {
          dpo_scale: Number($("#cab-dpo-scale")?.value ?? 0.35),
          loop_breaker_mode: $("#cab-loop-mode")?.value || "monitor",
          loop_detector_profile: $("#cab-loop-profile")?.value || "auto",
        },
      });
      renderAll();
      if (connecting) {
        $("#cab-pi-settings").open = false;
        $("#cab-pi-path").value = statusData.session.pi_binary || "";
        $("#cab-pi-result").textContent = "";
        setStatus("Real pi selected for lane B.");
        return;
      }
      setStatus(reset ? "Started clean Coding A/B session." : "Configuration saved.");
    } catch (err) {
      if (connecting) $("#cab-pi-result").textContent = err.message;
      setStatus(`Config error: ${err.message}`);
    }
  }

  function appendLiveCard(lane, turnIdx, prompt) {
    const host = lane === "left" ? $("#cab-left-stream") : $("#cab-right-stream");
    if (!host) return null;
    host.querySelector(".cab-empty")?.remove();
    const card = document.createElement("article");
    card.className = "cab-turn-card is-live";
    card.innerHTML = `
      <div class="cab-turn-hdr">
        <strong>Turn #${escHtml(turnIdx)} (live)</strong>
        <div class="cab-chip-row"><span class="cab-metric-chip">Running…</span></div>
      </div>
      <div class="cab-turn-prompt">${escHtml(prompt)}</div>
      <details class="think-details hidden"><summary>Thinking (<span class="think-count">0</span>t)</summary><div class="think-body"></div></details>
      <div class="agent-steps-feed"></div>
      <div class="cab-turn-answer"></div>
    `;
    host.appendChild(card);
    host.scrollTop = host.scrollHeight;
    return {
      host,
      card,
      chips: card.querySelector(".cab-chip-row"),
      thinkDetails: card.querySelector(".think-details"),
      thinkBody: card.querySelector(".think-body"),
      thinkCount: card.querySelector(".think-count"),
      steps: card.querySelector(".agent-steps-feed"),
      answer: card.querySelector(".cab-turn-answer"),
      textAcc: "",
      thinkAcc: "",
    };
  }

  async function runTurn(promptText, target = "both") {
    const prompt = String(promptText || "").trim();
    if (!prompt || running) return;
    if (target !== "left" && ($("#cab-right-engine").value !== statusData?.session?.right_engine ||
        ($("#cab-right-engine").value === "pi_cli" && $("#cab-pi-settings").open && $("#cab-pi-path").value.trim() !== (statusData?.session?.pi_binary || "")))) {
      setStatus("Save the baseline or apply the pi path before sending.");
      $(target === "both" ? "#cab-both-prompt" : "#cab-right-solo-input").value = prompt;
      return;
    }
    running = true;
    setStatus(`Running ${target === "both" ? "KVDeck-OS + Pi Classic" : target}…`);
    $("#cab-btn-send-both").disabled = true;
    hostEl.querySelectorAll(".cab-header button, .cab-header input, .cab-header select").forEach(el => el.disabled = true);
    $("#cab-left-solo-send").disabled = true;
    $("#cab-right-solo-send").disabled = true;
    if (target === "both" || target === "left") $("#cab-steer-left")?.classList.remove("hidden");
    if (target === "both" || target === "right") $("#cab-steer-right")?.classList.remove("hidden");

    const liveCards = { left: null, right: null };
    activeLiveTurn = liveCards;

    try {
      await sdk.ab.run(
        {
          prompt,
          target,
          executionMode: $("#cab-exec-mode")?.value || "sequential",
        },
        {
          ab_start(d) {
            if (target === "both" || target === "left") {
              liveCards.left = appendLiveCard("left", d.turn_idx, prompt);
            }
            if (target === "both" || target === "right") {
              liveCards.right = appendLiveCard("right", d.turn_idx, prompt);
            }
          },
          lane_event(d) {
            const c = liveCards[d.lane];
            if (!c) return;
            const ev = d.event;
            const p = d.payload || {};
            if (ev === "mount") {
              c.chips.innerHTML = `<span class="cab-metric-chip">R${escHtml(p.round || 1)} · ${fmtTok(p.prompt_tokens)}t prompt · compose ${Number(p.compose_ms || 0).toFixed(1)}ms</span>`;
            } else if (ev === "reasoning") {
              c.thinkDetails.classList.remove("hidden");
              c.thinkAcc += p.delta || "";
              c.thinkBody.textContent = c.thinkAcc;
              c.thinkCount.textContent = String(p.tokens || c.thinkAcc.length);
            } else if (ev === "token") {
              c.textAcc += p.delta || "";
              c.answer.textContent = c.textAcc;
            } else if (ev === "tool_call") {
              const row = document.createElement("div");
              row.className = "agent-step-chip is-call";
              row.textContent = `⚙ R${p.round || 1} ${p.tool}(${JSON.stringify(p.arguments || {}).slice(0, 90)})`;
              c.steps.appendChild(row);
            } else if (ev === "tool_result") {
              const row = document.createElement("div");
              row.className = `agent-step-chip ${p.ok ? "is-ok" : "is-err"}`;
              row.textContent = `${p.ok ? "✓" : "✕"} R${p.round || 1} ${p.tool}: ${String(p.summary || "").slice(0, 120)}`;
              c.steps.appendChild(row);
            } else if (ev === "agent_amendment") {
              const row = document.createElement("div");
              row.className = "agent-step-chip is-amend";
              row.textContent = `✏ Amended R${p.round || 1}: ${String(p.new_request || "").slice(0, 100)}`;
              c.steps.appendChild(row);
            } else if (ev === "agent_message" && p.state === "too_late") {
              const row = document.createElement("div");
              row.className = "agent-step-chip is-amend";
              row.textContent = `Too late, not read: ${p.messages.map((m) => m.text).join(" · ")}`;
              c.steps.appendChild(row);
            } else if (ev === "context_relief") {
              const row = document.createElement("div");
              row.className = "agent-step-chip is-relief";
              row.textContent = `♻ R${p.round || 1}: ${p.honest_label || p.action || "relief"}`;
              c.steps.appendChild(row);
            } else if (ev === "error") {
              c.answer.textContent = `Error: ${p.error || "failed"}`;
            }
            c.host.scrollTop = c.host.scrollHeight;
          },
          lane_done(d) {
            const c = liveCards[d.lane];
            if (!c) return;
            c.card.classList.remove("is-live");
            c.chips.innerHTML = renderLaneReceiptChips(d.receipt, d.lane);
            if (!c.textAcc && d.receipt?.final_text) {
              c.answer.textContent = d.receipt.final_text;
            }
          },
          ab_done(d) {
            setStatus(d?.error || "Turn complete — add your observations in Turn Notes below.");
          },
          error(d) {
            setStatus(`Run error: ${d.error || "failed"}`);
          },
        }
      );
    } catch (err) {
      setStatus(`Run failed: ${err.message}`);
    } finally {
      running = false;
      hostEl.querySelectorAll(".cab-header button, .cab-header input, .cab-header select").forEach(el => el.disabled = false);
      activeLiveTurn = null;
      $("#cab-btn-send-both").disabled = false;
      $("#cab-left-solo-send").disabled = false;
      $("#cab-right-solo-send").disabled = false;
      $("#cab-steer-left")?.classList.add("hidden");
      $("#cab-steer-right")?.classList.add("hidden");
      await refresh();
    }
  }

  // Wire controls
  $("#cab-pi-connect").addEventListener("click", () => {
    const path = $("#cab-pi-path").value.trim();
    if (!path) {
      $("#cab-pi-result").textContent = "Enter a path or choose Auto-detect.";
      return;
    }
    applyConfig({ piPath: path });
  });
  $("#cab-pi-auto").addEventListener("click", () => applyConfig({ piPath: "" }));
  $("#cab-pi-path").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") $("#cab-pi-connect").click();
  });
  $("#cab-right-engine").addEventListener("change", (ev) => {
    if (ev.target.value === "pi_cli" && !statusData?.pi?.available) {
      $("#cab-pi-settings").open = true;
      $("#cab-pi-path").focus();
    }
  });
  $("#cab-btn-trial").addEventListener("click", async () => {
    const source = statusData?.session?.trial_source || $("#cab-dir-a").value.trim();
    if (!statusData?.pi?.available) {
      $("#cab-pi-settings").open = true;
      $("#cab-pi-path").focus();
      setStatus("Choose pi before starting a matched trial.");
      return;
    }
    $("#cab-trial-source").textContent = source;
    $("#cab-trial-shell").checked = Boolean(statusData.session.allow_shell);
    $("#cab-trial-dialog").showModal();
  });
  $("#cab-create-trial").addEventListener("click", async () => {
    const source = $("#cab-trial-source").textContent;
    $("#cab-trial-dialog").close();
    $("#cab-btn-trial").disabled = true;
    try {
      statusData = await sdk.ab.configure({ matched_trial: true, dir_a: source, allow_shell: $("#cab-trial-shell").checked });
      renderAll();
      setStatus("Fresh copies ready. Send the same prompt to both agents.");
    } catch (err) {
      setStatus(err.message);
    } finally {
      $("#cab-btn-trial").disabled = false;
    }
  });
  $("#cab-btn-apply")?.addEventListener("click", () => applyConfig({ reset: false }));
  $("#cab-btn-new")?.addEventListener("click", () => applyConfig({ reset: true }));
  $("#cab-btn-clone-b")?.addEventListener("click", async () => {
    setStatus("Cloning Dir A → standalone scratch Dir B…");
    try {
      const res = await sdk.ab.cloneDirB("pi_sandbox");
      setStatus(`Cloned Dir B: ${res.dir_b}`);
      await refresh();
    } catch (err) {
      setStatus(`Clone failed: ${err.message}`);
    }
  });
  $("#cab-btn-diff")?.addEventListener("click", async () => {
    const drawer = $("#cab-diff-drawer");
    if (!drawer) return;
    if (!drawer.classList.contains("hidden")) {
      drawer.classList.add("hidden");
      return;
    }
    try {
      const d = await sdk.ab.diff();
      drawer.innerHTML = `
        <div class="cab-diff-grid">
          <div class="cab-diff-col">
            <strong>Dir A (KVDeck-OS) Diff</strong>
            <pre>${escHtml(!d.left_diff?.available ? "Git diff unavailable in this directory" : d.left_diff?.diff_stat || (d.left_diff?.changed_files?.length ? d.left_diff.changed_files.join("\n") : "Clean (no changes)"))}</pre>
          </div>
          <div class="cab-diff-col">
            <strong>Dir B (Pi / Classic) Diff</strong>
            <pre>${escHtml(!d.right_diff?.available ? "Git diff unavailable in this directory" : d.right_diff?.diff_stat || (d.right_diff?.changed_files?.length ? d.right_diff.changed_files.join("\n") : "Clean (no changes)"))}</pre>
          </div>
        </div>
      `;
      drawer.classList.remove("hidden");
    } catch (err) {
      setStatus(`Diff error: ${err.message}`);
    }
  });
  $("#cab-btn-export")?.addEventListener("click", async () => {
    try {
      const res = await sdk.ab.exportMarkdown();
      const blob = new Blob([res.markdown || ""], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = res.filename || "kvlink_coding_ab_notes.md";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus(`Exported ${a.download}`);
    } catch (err) {
      setStatus(`Export failed: ${err.message}`);
    }
  });
  $("#cab-btn-fullscreen")?.addEventListener("click", (ev) => {
    const active = document.body.classList.toggle("arena-fullscreen-mode");
    ev.currentTarget.setAttribute("aria-pressed", active ? "true" : "false");
    ev.currentTarget.textContent = active ? "✕ Exit Fullscreen" : "⛶ Expand";
  });

  $("#cab-btn-send-both")?.addEventListener("click", () => {
    const inp = $("#cab-both-prompt");
    const txt = inp?.value?.trim();
    if (!txt) return;
    inp.value = "";
    runTurn(txt, "both");
  });
  $("#cab-both-prompt")?.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      $("#cab-btn-send-both")?.click();
    }
  });
  $("#cab-left-solo-send")?.addEventListener("click", () => {
    const inp = $("#cab-left-solo-input");
    const txt = inp?.value?.trim();
    if (!txt) return;
    inp.value = "";
    runTurn(txt, "left");
  });
  $("#cab-right-solo-send")?.addEventListener("click", () => {
    const inp = $("#cab-right-solo-input");
    const txt = inp?.value?.trim();
    if (!txt) return;
    inp.value = "";
    runTurn(txt, "right");
  });

  const handleSteer = async (lane) => {
    const label = lane === "left" ? "Write to the KVDeck-OS agent (it reads this before its next step):" : "Send mid-turn steering message to Pi / Classic:";
    const msg = window.prompt(label, "");
    if (!msg || !msg.trim()) return;
    try {
      const res = await sdk.ab.steer(lane, msg.trim());
      setStatus(res.ok ? `Steering queued for ${lane}.` : res.error || "Steer rejected.");
    } catch (err) {
      setStatus(`Not sent: ${msg.trim()} (${err.message})`);
    }
  };
  $("#cab-steer-left")?.addEventListener("click", () => handleSteer("left"));
  $("#cab-steer-right")?.addEventListener("click", () => handleSteer("right"));

  // Delegated Turn Note interactions
  $("#cab-notes-list")?.addEventListener("click", async (ev) => {
    const card = ev.target.closest(".cab-note-card");
    if (!card) return;
    const winBtn = ev.target.closest(".cab-win-btn");
    if (winBtn) {
      card.querySelectorAll(".cab-win-btn").forEach((b) => {
        const act = b === winBtn;
        b.classList.toggle("active", act);
        b.setAttribute("aria-pressed", act ? "true" : "false");
      });
      return;
    }
    const tagBtn = ev.target.closest(".cab-tag-pill");
    if (tagBtn) {
      const next = !tagBtn.classList.contains("active");
      tagBtn.classList.toggle("active", next);
      tagBtn.setAttribute("aria-pressed", next ? "true" : "false");
      return;
    }
    const saveBtn = ev.target.closest(".cab-btn-save-note");
    if (saveBtn) {
      const turnIdx = Number(card.dataset.noteTurn || 0);
      const winner = card.querySelector(".cab-win-btn.active")?.dataset?.winVal || "";
      const tags = Array.from(card.querySelectorAll(".cab-tag-pill.active")).map((b) => b.dataset.tag || "");
      const whyBetter = card.querySelector(".cab-note-why")?.value || "";
      const harnessIdea = card.querySelector(".cab-note-idea")?.value || "";
      const savedEl = card.querySelector(".cab-note-saved");
      try {
        await sdk.ab.saveNote({ turnIdx, winner, tags, whyBetter, harnessIdea });
        if (savedEl) savedEl.textContent = "Saved ✓";
        setStatus(`Saved Lab Note for Turn #${turnIdx}.`);
      } catch (err) {
        if (savedEl) savedEl.textContent = `Error: ${err.message}`;
      }
    }
  });

  return {
    refresh,
    unmount() {
      privateNotes.destroy();
      if (activeLiveTurn) activeLiveTurn = null;
    },
  };
}
