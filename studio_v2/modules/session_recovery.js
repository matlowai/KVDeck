/**
 * Recovers an open page after the Studio server restarts with a new token.
 *
 * The new token is read from this origin's own /v2/ page, the same place the first one came from.
 * Nothing here runs on a timer: a refused request, the event stream or the tab starts it.
 */

export const RELOAD_TEXT = "KVDeck restarted and this page is out of date. Reload to continue.";

const TOKEN_RE = /window\.__STUDIO_HUMAN_TOKEN__\s*=\s*("(?:[^"\\]|\\.)*")/;
const BUILD_RE = /<meta name="kvdeck-build" content="([0-9a-f]+)">/;

// Which code and workspace this page was loaded from.
const pageBuild = globalThis.document?.querySelector?.('meta[name="kvdeck-build"]')?.content || "";

export function createSessionRecovery({ getToken, setToken }) {
  const listeners = new Set();
  let pending = null;
  let dead = false;

  function showReloadNotice() {
    const doc = globalThis.document;
    if (!doc?.body || doc.getElementById("studio-reload-notice")) return;
    const bar = doc.createElement("div");
    bar.id = "studio-reload-notice";
    bar.setAttribute("role", "alert");
    bar.style.cssText =
      "position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:100000;display:flex;gap:12px;" +
      "align-items:center;padding:10px 16px;border-radius:8px;background:#222;color:#fff;border:1px solid #e0a030;";
    const text = doc.createElement("span");
    text.textContent = RELOAD_TEXT;
    const button = doc.createElement("button");
    button.type = "button";
    button.textContent = "Reload";
    button.onclick = () => globalThis.location.reload();
    bar.append(text, button);
    doc.body.append(bar);
  }

  function giveUp() {
    dead = true;
    showReloadNotice();
    return false;
  }

  async function refresh() {
    let html;
    try {
      const resp = await fetch("/v2/", { cache: "no-store", mode: "same-origin", redirect: "error" });
      if (!resp.ok) return false;
      html = await resp.text();
    } catch {
      return false; // server is down; the next event tries again
    }
    let token = "";
    try {
      token = JSON.parse(TOKEN_RE.exec(html)?.[1] || '""');
    } catch {
      token = "";
    }
    if (!token) return giveUp();
    if (token === getToken()) return false;
    if (pageBuild && BUILD_RE.exec(html)?.[1] !== pageBuild) return giveUp();
    setToken(token);
    for (const fn of [...listeners]) fn();
    return true;
  }

  return {
    /** True when the current token is no longer `sent`, so sending again can work. */
    async renew(sent) {
      if (dead || !sent) return false;
      if (getToken() !== sent) return true;
      pending ||= refresh().finally(() => {
        pending = null;
      });
      await pending;
      return getToken() !== sent;
    },
    onRenewed(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    isDead: () => dead,
    showReloadNotice,
  };
}
