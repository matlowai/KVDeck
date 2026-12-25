/**
 * KVDeck Studio v2 — Wave E.1 Top-Right `⋯` Thread Context Menu
 *
 * Actions: Rename, Pin/Unpin, Archive, Split, Copy,
 * Fork -> `Fork in Current Folder` | `Fork as .kvcore/ Snapshot`
 * (Zero rogue git worktrees — strictly honors workspace hygiene!)
 */
import { api } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

/** Pure helper: build thread context menu items given pinned state. */
export function buildThreadMenuModel({ threadId = null, title = "Current Chat", pinned = false } = {}) {
  return {
    threadId,
    title,
    items: [
      { id: "rename", label: "Rename", kind: "action" },
      { id: "pin", label: pinned ? "Unpin Thread" : "Pin Thread", kind: "action" },
      { id: "overview", label: "Overview", kind: "action" },
      { id: "split", label: "Files and changes beside the talk", kind: "action" },
      { id: "copy", label: "Copy Transcript", kind: "action" },
      {
        id: "fork",
        label: "Fork",
        kind: "submenu",
        children: [
          {
            id: "fork_folder",
            label: "Fork in Current Folder",
            sub: "Instant KV thread branch (no git worktree)",
          },
          {
            id: "fork_kvcore",
            label: "Fork as .kvcore/ Snapshot",
            sub: "Saves checkpoint + branches thread",
          },
        ],
      },
      { id: "archive", label: "Archive Thread", kind: "danger" },
    ],
  };
}

/** Pure helper: serialize chat turns into clean copyable Markdown. */
export function formatThreadCopyMarkdown(turns = [], title = "KVDeck Chat") {
  const lines = [`# ${title}`, ""];
  for (const t of turns || []) {
    const role = t.role === "user" ? "User" : "KVDeck";
    lines.push(`## ${role}`, "", String(t.content || ""), "");
  }
  return lines.join("\n").trim() + "\n";
}

export function createThreadMenuController({
  state,
  isThreadPinned = () => false,
  onToggleLocalPin = () => false,
  onArchiveLocal = () => {},
  onOpenSplit = () => {},
  onOpenOverview = () => {},
  onRefreshLight = async () => {},
  onRefreshCore = async () => {},
} = {}) {
  const $ = (id) => document.getElementById(id);
  let open = false;
  let forkExpanded = false;

  function activeThread() {
    const threads = state.studioState?.threads || [];
    const activeId = state.studioState?.activeThreadId || null;
    return threads.find((t) => t.id === activeId) || threads[0] || { id: activeId || "local_chat", title: "Current Chat" };
  }

  function render() {
    const menu = $("thread-context-menu");
    const btn = $("btn-thread-menu");
    if (!menu) return;
    menu.classList.toggle("is-hidden", !open);
    btn?.setAttribute("aria-expanded", String(open));
    if (!open) return;

    const thr = activeThread();
    const pinned = isThreadPinned(thr.id);
    const model = buildThreadMenuModel({ threadId: thr.id, title: thr.title || "Current Chat", pinned });

    menu.innerHTML = model.items
      .map((item) => {
        if (item.kind === "submenu") {
          return `
            <div class="thread-menu-group">
              <button type="button" class="flyout-item" role="menuitem" data-tmenu-act="toggle_fork" aria-expanded="${String(forkExpanded)}">
                <span>${escapeHtml(item.label)}</span>
                <span class="flyout-item-sub">${forkExpanded ? "▾" : "▸"}</span>
              </button>
              <div class="thread-submenu${forkExpanded ? "" : " is-hidden"}">
                ${item.children
                  .map(
                    (ch) => `
                  <button type="button" class="flyout-item thread-subitem" role="menuitem" data-tmenu-act="${escapeHtml(ch.id)}">
                    <span>${escapeHtml(ch.label)}</span>
                    <span class="flyout-item-sub">${escapeHtml(ch.sub)}</span>
                  </button>`,
                  )
                  .join("")}
              </div>
            </div>`;
        }
        const dangerCls = item.kind === "danger" ? " is-danger" : "";
        return `<button type="button" class="flyout-item${dangerCls}" role="menuitem" data-tmenu-act="${escapeHtml(item.id)}"><span>${escapeHtml(item.label)}</span></button>`;
      })
      .join("");
  }

  function toggle(forceVal = null) {
    open = forceVal === null ? !open : Boolean(forceVal);
    if (!open) forkExpanded = false;
    render();
    return open;
  }

  async function runAction(actionId) {
    const thr = activeThread();
    if (actionId === "toggle_fork") {
      forkExpanded = !forkExpanded;
      render();
      return;
    }
    toggle(false);

    if (actionId === "rename") {
      const next = typeof window !== "undefined" ? window.prompt("Rename thread:", thr.title || "Current Chat") : null;
      if (!next || !next.trim()) return;
      try {
        if (thr.id && thr.id !== "local_chat") {
          await api.renameThread(thr.id, next.trim());
          await onRefreshLight();
        }
        showToast(`Renamed → ${next.trim()}`);
      } catch (err) {
        showToast(`Rename failed: ${err.message}`, true);
      }
      return;
    }

    if (actionId === "pin") {
      const nextPinned = !isThreadPinned(thr.id);
      onToggleLocalPin(thr.id, nextPinned);
      if (thr.id && thr.id !== "local_chat") {
        api.pinThread(thr.id, nextPinned).then(() => onRefreshLight()).catch(() => {});
      }
      showToast(nextPinned ? "Pinned thread to top rail" : "Unpinned thread");
      return;
    }

    if (actionId === "split") {
      onOpenSplit();
      return;
    }

    if (actionId === "overview") {
      onOpenOverview();
      return;
    }

    if (actionId === "copy") {
      const md = formatThreadCopyMarkdown(state.chatTurns, thr.title || "KVDeck Chat");
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(md).catch(() => {});
      }
      showToast("Copied thread transcript as Markdown");
      return;
    }

    if (actionId === "fork_folder") {
      try {
        await api.forkThread({
          thread_id: thr.id !== "local_chat" ? thr.id : undefined,
          title: `${thr.title || "Chat"} (Fork)`,
        });
        showToast("Forked thread in current folder");
        await onRefreshLight();
      } catch (err) {
        showToast(`Fork failed: ${err.message}`, true);
      }
      return;
    }

    if (actionId === "fork_kvcore") {
      try {
        await api.saveCoreBundle({ label: `fork_${Date.now()}` });
        await api.forkThread({
          thread_id: thr.id !== "local_chat" ? thr.id : undefined,
          title: `${thr.title || "Chat"} (.kvcore Snapshot)`,
        });
        showToast("Saved .kvcore/ snapshot & forked thread");
        await onRefreshCore();
        await onRefreshLight();
      } catch (err) {
        showToast(`Snapshot fork failed: ${err.message}`, true);
      }
      return;
    }

    if (actionId === "archive") {
      onArchiveLocal(thr.id, true);
      showToast("Archived thread from active rail");
    }
  }

  function wire() {
    $("btn-thread-menu")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      toggle();
    });

    $("thread-context-menu")?.addEventListener("click", (ev) => {
      const item = ev.target.closest("[data-tmenu-act]");
      if (!item) return;
      ev.stopPropagation();
      runAction(item.dataset.tmenuAct);
    });

    document.addEventListener("click", (ev) => {
      if (open && !ev.target.closest("#thread-context-menu") && !ev.target.closest("#btn-thread-menu")) {
        toggle(false);
      }
    });
  }

  return { wire, toggle, render, runAction, isOpen: () => open };
}
