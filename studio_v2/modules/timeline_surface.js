/**
 * Adapt the existing Code IDE DAW to v2. The controller owns rendering, selection
 * and SSE subscriptions. Keep only one controller listening to window events.
 */
import { showToast } from "./utils.js";

export function createTimelineSession(sdk, onReplay) {
  const abort = new AbortController();
  const { signal } = abort;
  const currentId = () => sdk.getState()?.activeThreadId;
  let host, status, retry, scrub, label, resize, stopState;
  let snapshot, selected, problem = "", pendingReplay;
  let revision = 0, fetchSeq = 0;
  let nextFrame = null;
  let lastThread = currentId();
  let refreshTimer;
  const stamp = st => {
    const turns = st?.threads?.find(t => t.id === st.activeThreadId)?.turns;
    return [st?.activeThreadId, st?.busRevision, turns?.length, turns?.at(-1)?.id].join("/");
  };
  let lastStamp = stamp(sdk.getState());

  function scheduleRefresh() {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      if (!signal.aborted) host?.querySelector("#daw-btn-refresh")?.click();
    }, 180);
  }

  function showProblem(text = "") {
    problem = text;
    if (!host) return;
    host.classList.toggle("timeline-error", Boolean(text));
    status.textContent = text || "";
    retry.hidden = !text;
  }

  function updatePosition(frameId) {
    const frames = snapshot?.frames || [];
    const index = frames.findIndex(f => f.frame_id === frameId);
    selected = index < 0 ? null : frameId;
    if (!scrub) return;
    scrub.disabled = !frames.length;
    host.querySelector("[data-live]").disabled = selected == null;
    scrub.max = String(Math.max(0, frames.length - 1));
    scrub.value = String(index >= 0 ? index : Math.max(0, frames.length - 1));
    label.textContent = index >= 0
      ? 'Turn ' + (frames[index].turn_index + 1) + ' · historical'
      : snapshot ? 'Live · ' + frames.length + (frames.length === 1 ? ' frame' : ' frames') : 'Loading timeline…';
    scrub.setAttribute("aria-valuetext", label.textContent);
  }

  function inspect(frameId) {
    if (!host || signal.aborted) return;
    if (!snapshot) { nextFrame = frameId; return; }
    if (!snapshot.frames.some(f => f.frame_id === frameId)) {
      showToast("No recorded frame for this turn", true);
      return;
    }
    // Use the installed controller's selection path. Spans can outnumber frames.
    const clip = [...host.querySelectorAll("button.daw-clip[data-daw-frame]")]
      .find(el => el.dataset.dawFrame === frameId);
    if (clip) {
      clip.click();
      const match = [...host.querySelectorAll(".daw-clip.selected")].find(el => el.dataset.dawFrame === frameId);
      match?.scrollIntoView({ block: "nearest", inline: "center" });
    } else {
      window.dispatchEvent(new CustomEvent("kvlink:inspect-turn", { detail: { frameId, tab: "context" } }));
    }
  }

  async function get(threadId) {
    const seq = ++fetchSeq;
    try {
      const tl = await sdk.timeline.get(threadId);
      if (signal.aborted || seq !== fetchSeq || currentId() !== threadId) {
        if (!signal.aborted && currentId() !== threadId) scheduleRefresh();
        throw new Error("Timeline changed");
      }
      if (!tl || tl.ok === false || (threadId && tl.thread_id !== threadId) ||
          !Array.isArray(tl.frames) || !Array.isArray(tl.spans)) {
        throw new Error("Unexpected timeline response");
      }
      snapshot = tl;
      showProblem();
      updatePosition(selected);
      if (nextFrame) {
        const fid = nextFrame;
        nextFrame = null;
        requestAnimationFrame(() => inspect(fid));
      }
      return tl;
    } catch (error) {
      if (!signal.aborted && seq === fetchSeq && currentId() === threadId) {
        snapshot = null;
        showProblem("Timeline unavailable. Check the connection and retry.");
      }
      throw error;
    }
  }

  async function inspectFrame(id) {
    const thread = currentId();
    const ticket = ++revision;
    try {
      const result = await sdk.timeline.inspectFrame(id);
      if (signal.aborted || ticket !== revision || thread !== currentId()) throw new Error("Selection changed");
      if (result?.frame?.frame_id !== id || (thread && result.frame.thread_id !== thread)) {
        throw new Error("Frame no longer available");
      }
      return result;
    } catch (err) {
      if (!signal.aborted && ticket === revision) showToast("Frame unavailable. Refresh the timeline.", true);
      throw err;
    }
  }

  const scoped = {
    ...sdk,
    timeline: { ...sdk.timeline, get, inspectFrame },
    onEvent(type, fn) {
      return sdk.onEvent(type, ev => {
        if (!signal.aborted && (!ev?.thread_id || ev.thread_id === currentId())) fn(ev);
      });
    },
    chat: {
      ...sdk.chat,
      async fork(id, title, options) {
        if (id !== currentId() || !snapshot || snapshot.thread_id !== id || signal.aborted) {
          throw new Error("Refresh this thread before forking");
        }
        const result = await sdk.chat.fork(id, title, options);
        if (!result?.thread?.id || result.ok === false) throw new Error("Fork was not confirmed");
        if (result.thread.replay_prompt) pendingReplay = result.thread;
        return result;
      },
    },
    async refreshState() {
      const st = await sdk.refreshState();
      if (pendingReplay && pendingReplay.id === st.activeThreadId && !signal.aborted) {
        const prompt = pendingReplay.replay_prompt;
        pendingReplay = null;
        onReplay?.(prompt);
      }
      return st;
    },
  };

  function attach(container) {
    host = container;
    host.classList.add("timeline-surface");
    const names = { context: "Context", w0: "W0 changes", span: "Span details", harness: "Fork & adjust" };
    for (const button of host.querySelectorAll("[data-daw-itab]")) {
      button.textContent = names[button.dataset.dawItab] || button.textContent;
    }
    const strip = document.createElement("div");
    strip.className = "timeline-transport";
    strip.innerHTML = `
      <span class="timeline-position"></span>
      <input type="range" min="0" step="1" aria-label="Inspect recorded turn" disabled>
      <button type="button" class="btn btn-xs" data-live title="Return to the live timeline">Live</button>
      <span role="status"></span><button type="button" class="btn btn-xs" data-retry hidden>Retry</button>`;
    host.prepend(strip);
    label = strip.querySelector(".timeline-position");
    status = strip.querySelector("[role=status]");
    scrub = strip.querySelector("input");
    retry = strip.querySelector("[data-retry]");
    showProblem(problem);
    updatePosition(selected);
    retry.addEventListener("click", () => host.querySelector("#daw-btn-refresh")?.click(), { signal });
    scrub.addEventListener("input", () => {
      const f = snapshot?.frames[Number(scrub.value)];
      if (!f) return;
      label.textContent = "Turn " + (f.turn_index + 1);
      scrub.setAttribute("aria-valuetext", label.textContent);
    }, { signal });
    scrub.addEventListener("change", () => {
      const frame = snapshot?.frames[Number(scrub.value)];
      if (frame) inspect(frame.frame_id);
    }, { signal });
    function returnLive() {
      ++revision;
      nextFrame = null;
      window.dispatchEvent(new CustomEvent("kvlink:timetravel-return-live"));
    }
    strip.querySelector("[data-live]").addEventListener("click", returnLive, { signal });
    window.addEventListener("kvlink:timetravel-state", ev => updatePosition(ev.detail?.frameId), { signal });
    host.addEventListener("keydown", ev => {
      if (ev.key === "Escape" && document.body.classList.contains("timeline-focus-mode")) {
        host.querySelector("#daw-btn-focus")?.click();
      }
    }, { signal });
    // The DAW's live arc listener uses viewport events. A resized pane can
    // change width without resizing the viewport.
    let width;
    resize = new ResizeObserver(([entry]) => {
      const w = Math.round(entry.contentRect.width);
      if (!w || w === width || signal.aborted) return;
      width = w;
      if (selected) window.dispatchEvent(new Event("resize"));
    });
    resize.observe(host);
    stopState = sdk.subscribe(st => {
      const next = stamp(st);
      if (next === lastStamp) return;
      lastStamp = next;
      if (lastThread === st?.activeThreadId) {
        // Code IDE already refreshes on state updates in the skin.
        if (host.id !== "ide-timeline-daw-host") scheduleRefresh();
        return;
      }
      lastThread = st?.activeThreadId;
      ++fetchSeq;
      snapshot = null;
      returnLive();
      if (!lastThread) {
        showProblem("No active thread selected");
      } else {
        showProblem("Loading the selected thread…");
        scheduleRefresh();
      }
    });
  }

  function destroy() {
    abort.abort();
    clearTimeout(refreshTimer);
    stopState?.();
    resize?.disconnect();
    ++revision;
    ++fetchSeq;
  }
  return { sdk: scoped, attach, destroy, inspect };
}

// Memory and Split mount lazily. The IDE mounts its own instance inside skin.js.
export function createTimelineHost(sdk, onReplay) {
  let target, owner, controller, loading;
  function close(host = target) {
    if (!target || target !== host) return;
    owner?.destroy();
    controller?.destroy();
    target.replaceChildren();
    target.classList.remove("timeline-surface", "timeline-error");
    owner = controller = target = loading = null;
  }
  async function show(host, frameId) {
    if (!host) return;
    if (host !== target) {
      close();
      target = host;
      const session = owner = createTimelineSession(sdk, onReplay);
      host.textContent = "Loading timeline…";
      loading = import("/viz_timeline_daw.js").then(mod => {
        if (session !== owner) return;
        controller = mod.mountTimelineDawPanel(host, session.sdk);
        session.attach(host);
      }).catch(() => {
        if (session !== owner) return;
        close(host);
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "btn btn-secondary";
        retry.textContent = "Timeline unavailable · Retry";
        retry.onclick = () => show(host, frameId);
        host.replaceChildren(retry);
      });
    }
    const session = owner;
    await loading;
    if (session !== owner) return;
    if (frameId) session.inspect(frameId);
  }
  return { show, close };
}
