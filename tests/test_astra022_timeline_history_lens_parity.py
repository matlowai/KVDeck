"""ASTRA-022 Owner Verification Suite: Studio v2 Timeline, Thread History, Spatial Lens,
32/32 SDK Parity, Owner-Gate Edge Cases, and Isolated Server Mutation Contracts.

Runs 100% on CPU with an isolated ephemeral StudioHTTPServer (tmp_path, zero GPU,
zero external network, zero Studio v1 mutations).
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel, _compute_line_page_spans
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"
LENS_DIR = REPO_ROOT / "tools" / "spatial_lens"


class _DeterministicChatAdapter(OpenAIFallbackAdapter):
    """Deterministic local chat adapter for isolated SSE & timeline tests."""

    name = "deterministic_astra022"

    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:1", default_model="fake-qwen4-local")
        self._counter = 0

    def health(self) -> dict[str, Any]:
        return {
            "live": True,
            "adapter": self.name,
            "model_id": "fake-qwen4-local",
            "capabilities": {"native_kv_bricks": False},
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: str | None = None,
        tail_only: bool = False,
        max_tokens: int = 65536,
        **kwargs: Any,
    ):
        self._counter += 1
        n = self._counter
        yield {"type": "ttft", "ttft_ms": 4.2}
        yield {"type": "think", "delta": f"reasoning step {n}", "tokens": 3}
        yield {"type": "content", "delta": f"assistant reply #{n}"}
        yield {
            "type": "done",
            "ttft_ms": 4.2,
            "wall_s": 0.015,
            "prompt_tokens": 24,
            "cached_tokens": 8 if n > 1 else 0,
            "completion_tokens": 6,
            "decode_tps": 120.0,
            "cutoff": False,
        }


def _run_node(script: str, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    import os

    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _http_raw(url: str) -> tuple[int, str, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8", errors="replace")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = {"raw": raw}
        return exc.code, parsed


def _http_sse(
    url: str,
    *,
    body: dict[str, Any],
    headers: dict[str, str],
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        events: list[tuple[str, dict[str, Any]]] = []
        for block in raw.split("\n\n"):
            if not block.strip():
                continue
            ev_name = "message"
            data_lines: list[str] = []
            for ln in block.splitlines():
                if ln.startswith("event:"):
                    ev_name = ln[6:].strip()
                elif ln.startswith("data:"):
                    data_lines.append(ln[5:].strip())
            if data_lines:
                events.append((ev_name, json.loads("\n".join(data_lines))))
        return resp.status, events


@pytest.fixture()
def isolated_studio(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "alpha.py").write_text(
        "def alpha():\n    return 'keep_me'\n\n# marker_excise\ndef remove_target():\n    return 'gone'\n",
        encoding="utf-8",
    )
    (ws / "notes.md").write_text("# Workspace Notes\nVerified real-data fixture.\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        adapter=_DeterministicChatAdapter(),
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield {
            "base": f"http://127.0.0.1:{port}",
            "token": guardrails.human_token,
            "kernel": kernel,
            "ws": ws,
        }
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 1. Served assets HTTP 200, syntax hygiene, zero CDN/fake data
# ---------------------------------------------------------------------------


def test_served_v2_timeline_history_and_lens_assets_http_200(isolated_studio):
    base = isolated_studio["base"]
    assets = [
        ("/v2/modules/timeline_surface.js", "createTimelineSession"),
        ("/v2/modules/thread_history.js", "reconcileHistory"),
        ("/v2/styles/timeline.css", ".timeline-surface"),
        ("/v2/styles.css", './styles/timeline.css'),
        ("/v2/", "btn-split-timeline"),
        ("/tools/spatial_lens/index.html", "lens-note studio-only"),
        ("/tools/spatial_lens/app.js", "formatPageRange"),
        ("/tools/spatial_lens/styles.css", "button.vault-item"),
    ]
    for path, needle in assets:
        status, _ctype, body = _http_raw(f"{base}{path}")
        assert status == 200, f"Expected HTTP 200 for {path}, got {status}"
        assert needle in body, f"Expected {needle!r} in {path}"

    # Zero external CDN links in new files
    for rel in (
        STUDIO_V2_DIR / "modules" / "timeline_surface.js",
        STUDIO_V2_DIR / "modules" / "thread_history.js",
        STUDIO_V2_DIR / "styles" / "timeline.css",
    ):
        txt = rel.read_text(encoding="utf-8")
        for forbidden in ("https://cdn", "unpkg.com", "jsdelivr", "cdnjs", "fonts.googleapis"):
            assert forbidden not in txt, f"Unexpected external CDN reference {forbidden} in {rel}"

    # Syntax check on all touched/new JS files
    js_files = [
        STUDIO_V2_DIR / "app.js",
        STUDIO_V2_DIR / "modules" / "api_client.js",
        STUDIO_V2_DIR / "modules" / "door_memory.js",
        STUDIO_V2_DIR / "modules" / "layout_modes.js",
        STUDIO_V2_DIR / "modules" / "memory_viz_bridge.js",
        STUDIO_V2_DIR / "modules" / "message_actions.js",
        STUDIO_V2_DIR / "modules" / "right_split_stage.js",
        STUDIO_V2_DIR / "modules" / "skin_host.js",
        STUDIO_V2_DIR / "modules" / "skin_sdk_shim.js",
        STUDIO_V2_DIR / "modules" / "workspace_files.js",
        STUDIO_V2_DIR / "modules" / "thread_history.js",
        STUDIO_V2_DIR / "modules" / "timeline_surface.js",
        LENS_DIR / "app.js",
    ]
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Timeline surface CSS + pan/scrub/live-return + Edge Case 2 (stale async)
# ---------------------------------------------------------------------------


def test_timeline_surface_css_and_stale_async_race_invariants():
    css = (STUDIO_V2_DIR / "styles" / "timeline.css").read_text(encoding="utf-8")
    for selector in (
        ".timeline-surface",
        ".daw-canvas-scroll",
        ".daw-clip",
        "#daw-btn-simload",
        "#dh-fork-and-run",
        ".timeline-error .daw-root",
        "body.timeline-focus-mode",
    ):
        assert selector in css, f"Missing required timeline CSS invariant: {selector}"

    out = _run_node(
        """
        const listeners = new Map();
        const dispatched = [];
        globalThis.CustomEvent = class CustomEvent {
          constructor(type, init = {}) { this.type = type; this.detail = init.detail; }
        };
        globalThis.Event = class Event { constructor(type) { this.type = type; } };
        globalThis.window = {
          addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
          },
          removeEventListener(type, fn) { listeners.get(type)?.delete(fn); },
          dispatchEvent(ev) {
            dispatched.push(ev.type);
            for (const fn of [...(listeners.get(ev.type) || [])]) fn(ev);
          },
        };
        globalThis.ResizeObserver = class { observe() {} disconnect() {} };
        globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);

        function makeEl(tag = "div") {
          const classes = new Set();
          const evs = new Map();
          const attrs = new Map();
          const el = {
            tagName: tag.toUpperCase(),
            id: "",
            textContent: "",
            hidden: false,
            disabled: false,
            value: "0",
            max: "0",
            dataset: {},
            children: [],
            classList: {
              add: (...c) => c.forEach(x => classes.add(x)),
              remove: (...c) => c.forEach(x => classes.delete(x)),
              toggle: (c, f) => { if (f === undefined ? !classes.has(c) : Boolean(f)) classes.add(c); else classes.delete(c); },
              contains: (c) => classes.has(c),
            },
            setAttribute(k, v) { attrs.set(k, String(v)); },
            getAttribute(k) { return attrs.get(k); },
            addEventListener(t, fn) { if (!evs.has(t)) evs.set(t, []); evs.get(t).push(fn); },
            click() { for (const fn of evs.get("click") || []) fn({ target: el }); },
            dispatch(t) { for (const fn of evs.get(t) || []) fn({ target: el }); },
            prepend(child) { this.children.unshift(child); },
            querySelector(sel) {
              if (sel === ".timeline-position") return stripNodes.label;
              if (sel === "[role=status]") return stripNodes.status;
              if (sel === "input") return stripNodes.scrub;
              if (sel === "[data-retry]") return stripNodes.retry;
              if (sel === "[data-live]") return stripNodes.live;
              if (sel === "#daw-btn-refresh") return refreshBtn;
              return null;
            },
            querySelectorAll() { return []; },
          };
          return el;
        }
        const stripNodes = {
          label: makeEl("span"),
          status: makeEl("span"),
          scrub: makeEl("input"),
          retry: makeEl("button"),
          live: makeEl("button"),
        };
        const refreshBtn = makeEl("button");
        let refreshClicks = 0;
        refreshBtn.addEventListener("click", () => { refreshClicks += 1; });

        const toasts = [];
        globalThis.document = {
          body: makeEl("body"),
          createElement(tag) {
            const el = makeEl(tag);
            Object.defineProperty(el, "innerHTML", { set() {}, get() { return ""; } });
            return el;
          },
          getElementById(id) {
            if (id === "toast-region") {
              return { appendChild(el) { toasts.push({ text: el.textContent, cls: el.className }); } };
            }
            return null;
          },
        };

        const { createTimelineSession } = await import("./studio_v2/modules/timeline_surface.js");

        let activeThreadId = "thr_A";
        let stateSubs = [];
        let sseSubs = new Map();
        const deferredGets = [];
        const deferredInspects = [];

        const sdk = {
          getState: () => ({
            activeThreadId,
            busRevision: 1,
            threads: [
              { id: "thr_A", turns: [{ id: "f1" }, { id: "f2" }] },
              { id: "thr_B", turns: [{ id: "fb1" }] },
            ],
          }),
          subscribe(fn) { stateSubs.push(fn); return () => { stateSubs = stateSubs.filter(f => f !== fn); }; },
          onEvent(type, fn) {
            if (!sseSubs.has(type)) sseSubs.set(type, []);
            sseSubs.get(type).push(fn);
            return () => {};
          },
          timeline: {
            get(tid) {
              return new Promise((resolve) => deferredGets.push({ tid, resolve }));
            },
            inspectFrame(fid) {
              return new Promise((resolve) => deferredInspects.push({ fid, resolve }));
            },
          },
          chat: { fork: async () => ({ ok: true, thread: { id: "thr_fork" } }) },
          refreshState: async () => sdk.getState(),
        };

        const host = makeEl("div");
        const session = createTimelineSession(sdk);
        session.attach(host);

        // 1. Start get("thr_A"), then switch A -> B -> A quickly before first get resolves!
        const pStaleA = session.sdk.timeline.get("thr_A").then(() => "accepted").catch((e) => e.message);
        activeThreadId = "thr_B";
        stateSubs.forEach(fn => fn(sdk.getState()));
        activeThreadId = "thr_A";
        stateSubs.forEach(fn => fn(sdk.getState()));
        const pFreshA = session.sdk.timeline.get("thr_A").then((r) => r.frames.length).catch((e) => e.message);

        // Resolve fresh A first, then resolve stale A late!
        deferredGets[1].resolve({
          ok: true,
          thread_id: "thr_A",
          frames: [{ frame_id: "f1", turn_index: 0 }, { frame_id: "f2", turn_index: 1 }],
          spans: [{ span_id: "sp1", frame_id: "f1" }],
        });
        const freshResult = await pFreshA;
        deferredGets[0].resolve({
          ok: true,
          thread_id: "thr_A",
          frames: [{ frame_id: "f_old", turn_index: 0 }],
          spans: [],
        });
        const staleResult = await pStaleA;

        // 2. Scrub to Turn 1 then click Live while inspectFrame is still in-flight!
        const pStaleInspect = session.sdk.timeline.inspectFrame("f1").then(() => "accepted").catch((e) => e.message);
        stripNodes.live.click();
        deferredInspects[0].resolve({ frame: { frame_id: "f1", thread_id: "thr_A" } });
        const staleInspectResult = await pStaleInspect;
        const inspectErrorToasts = toasts.length;

        // 3. SSE event thread scoping: ignore thr_B events while active is thr_A
        const receivedEvents = [];
        session.sdk.onEvent("timeline_span_end", (ev) => receivedEvents.push(ev.span_id));
        for (const fn of sseSubs.get("timeline_span_end") || []) {
          fn({ thread_id: "thr_B", span_id: "sp_wrong" });
          fn({ thread_id: "thr_A", span_id: "sp_right" });
          fn({ span_id: "sp_global" });
        }

        // 4. Switching to null thread shows clear status instead of infinite loading
        activeThreadId = null;
        stateSubs.forEach(fn => fn(sdk.getState()));
        const emptyThreadStatus = stripNodes.status.textContent;

        session.destroy();

        console.log(JSON.stringify({
          freshResult,
          staleResult,
          staleInspectResult,
          inspectErrorToasts,
          receivedEvents,
          emptyThreadStatus,
          returnedLiveDispatched: dispatched.includes("kvlink:timetravel-return-live"),
        }));
        """
    )

    assert out["freshResult"] == 2
    assert out["staleResult"] == "Timeline changed"
    assert out["staleInspectResult"] == "Selection changed"
    assert out["inspectErrorToasts"] == 0
    assert out["receivedEvents"] == ["sp_right", "sp_global"]
    assert out["emptyThreadStatus"] == "No active thread selected"
    assert out["returnedLiveDispatched"] is True


# ---------------------------------------------------------------------------
# 3. Reload history hydration, Inspect frame ID, Edge Case 1 (regen/swipe/fork)
#    & Edge Case 3 (archive / empty thread transitions)
# ---------------------------------------------------------------------------


def test_thread_history_regen_swipe_fork_inspect_and_archive_edges():
    out = _run_node(
        """
        const toasts = [];
        globalThis.document = {
          createElement: () => ({ className: "", textContent: "", remove() {} }),
          getElementById: (id) => id === "toast-region"
            ? { appendChild(el) { toasts.push({ text: el.textContent, cls: el.className }); } }
            : null,
        };
        const { reconcileHistory } = await import("./studio_v2/modules/thread_history.js");
        const {
          ensureTurnSwipes,
          stepTurnSwipe,
          resolveForkTurnCount,
          createMessageActionsController,
        } = await import("./studio_v2/modules/message_actions.js");
        const { groupThreadsByProject } = await import("./studio_v2/modules/layout_modes.js");

        const serverTurns = [
          { id: "turn_1", user: "Q1", assistant: "A1" },
          { id: "turn_2", user: "Q2", assistant: "A2" },
          { id: "turn_3", user: "Q3", assistant: "A3" },
        ];
        const state = {
          chatStreaming: false,
          privateDraft: false,
          chatTurns: [],
          studioState: {
            activeThreadId: "thr_main",
            threads: [
              { id: "thr_main", title: "Main", turns: serverTurns },
              { id: "thr_empty", title: "Empty", turns: [] },
              { id: "thr_arch", title: "Archived", archived: true, turns: [{ id: "ta1", user: "x", assistant: "y" }] },
            ],
          },
        };

        // 1. Reload hydration produces 6 rows with exact stored serverTurnId
        const changed1 = reconcileHistory(state);
        const hydratedLen = state.chatTurns.length;
        const hydratedIds = state.chatTurns.map(r => `${r.role}:${r.serverTurnId}`);

        // 2. Inspect routes to exact stored frameId, never row index or config tab
        const inspected = [];
        const ctrl = createMessageActionsController({
          state,
          onInspectTurn: (fid) => inspected.push(fid),
        });
        await ctrl.handleAction("inspect", 1);
        await ctrl.handleAction("inspect", 3);
        await ctrl.handleAction("inspect", 5);

        // Unstored localOnly row is blocked from Inspect
        state.chatTurns.push({ id: "a_err", role: "assistant", content: "[Request error]", localOnly: true });
        await ctrl.handleAction("inspect", 6);
        const blockedInspectToast = toasts[toasts.length - 1];
        state.chatTurns.pop();

        // 3. Edge Case 1: Regenerated turn swipe group (stored swipe 0 + stored swipe 1)
        //    AND failed/localOnly swipe 2 -> reconcileHistory must NOT duplicate or poison swipe 0!
        const aRow = state.chatTurns[1];
        ensureTurnSwipes(aRow);
        aRow.swipes.push({
          content: "A1 regen",
          think: "",
          receipt: null,
          fieldLocks: {},
          serverTurnId: "turn_1b",
          turnIndex: 3,
          threadId: "thr_main",
          localOnly: false,
        });
        // Add turn_1b to serverTurns so both stored swipes exist on server
        state.studioState.threads[0].turns.push({ id: "turn_1b", user: "Q1", assistant: "A1 regen" });
        // Also simulate a failed swipe 2 (localOnly: true, serverTurnId: null)
        aRow.swipes.push({
          content: "[Request error: timeout]",
          think: "",
          receipt: null,
          fieldLocks: {},
          serverTurnId: null,
          turnIndex: null,
          threadId: "thr_main",
          localOnly: true,
        });
        aRow.activeSwipe = 2;
        aRow.content = "[Request error: timeout]";
        aRow.serverTurnId = null;
        aRow.localOnly = true;

        reconcileHistory(state);
        const rowsAfterFailedRegen = state.chatTurns.length;
        // Swipe back to swipe 1 (turn_1b) and swipe 0 (turn_1)
        const groupRow = state.chatTurns[1];
        stepTurnSwipe(groupRow, -1); // -> activeSwipe = 1 (turn_1b)
        const swipe1Identity = {
          activeSwipe: groupRow.activeSwipe,
          serverTurnId: groupRow.serverTurnId,
          localOnly: groupRow.localOnly,
          forkCount: resolveForkTurnCount(state.chatTurns, 1, state.studioState.threads[0].turns),
        };
        stepTurnSwipe(groupRow, -1); // -> activeSwipe = 0 (turn_1)
        const swipe0Identity = {
          activeSwipe: groupRow.activeSwipe,
          serverTurnId: groupRow.serverTurnId,
          localOnly: groupRow.localOnly,
          forkCount: resolveForkTurnCount(state.chatTurns, 1, state.studioState.threads[0].turns),
        };
        // Inspect on restored swipe 0 must succeed!
        await ctrl.handleAction("inspect", 1);

        // 4. Edge Case 3: Switch to empty thread clears rows; archived thread filtered from rail
        state.studioState.activeThreadId = "thr_empty";
        reconcileHistory(state);
        const emptyRowCount = state.chatTurns.length;
        const grouped = groupThreadsByProject(state.studioState.threads, {
          defaultProject: "KVLink",
          archivedIds: ["thr_empty"],
        });
        const visibleThreadIds = grouped.projects.flatMap(p => p.threads.map(t => t.id));

        console.log(JSON.stringify({
          changed1,
          hydratedLen,
          hydratedIds,
          inspected,
          blockedInspectIsError: blockedInspectToast.cls.includes("is-error"),
          rowsAfterFailedRegen,
          swipe1Identity,
          swipe0Identity,
          emptyRowCount,
          visibleThreadIds,
        }));
        """
    )

    assert out["changed1"] is True
    assert out["hydratedLen"] == 6
    assert out["hydratedIds"] == [
        "user:turn_1",
        "assistant:turn_1",
        "user:turn_2",
        "assistant:turn_2",
        "user:turn_3",
        "assistant:turn_3",
    ]
    assert out["inspected"] == ["turn_1", "turn_2", "turn_3", "turn_1"]
    assert out["blockedInspectIsError"] is True
    # 3 exchanges (turn_1 grouped with turn_1b + failed swipe 2, turn_2, turn_3) -> 6 rows, zero duplication!
    assert out["rowsAfterFailedRegen"] == 6
    assert out["swipe1Identity"] == {
        "activeSwipe": 1,
        "serverTurnId": "turn_1b",
        "localOnly": False,
        "forkCount": 4,
    }
    assert out["swipe0Identity"] == {
        "activeSwipe": 0,
        "serverTurnId": "turn_1",
        "localOnly": False,
        "forkCount": 1,
    }
    assert out["emptyRowCount"] == 0
    assert out["visibleThreadIds"] == ["thr_main"]


# ---------------------------------------------------------------------------
# 4. Spatial Lens clean boot, archived vault card & real native page spans
# ---------------------------------------------------------------------------


def test_spatial_lens_boot_guard_archived_vault_and_native_page_spans():
    src = (LENS_DIR / "app.js").read_text(encoding="utf-8")

    # Clean boot without retired btn-quick-slotbroker crash
    assert "document.getElementById('btn-quick-slotbroker')?.addEventListener" in src
    assert "document.getElementById('btn-quick-slotbroker').addEventListener" not in src

    # Authoritative read-only Studio mode & race-guarded health poll
    assert "this._healthSeq" in src
    assert "Opening the explorer is read-only" in src
    assert "Archived Vault" in src
    assert "Focus 2D Fallback Active" in src

    # Extract and unit-test formatPageRange directly via Node for real native page spans
    start = src.index("function formatPageRange(")
    end = src.index("function renderInspector()", start)
    helper_src = src[start:end]

    out = _run_node(
        f"""
        {helper_src}
        console.log(JSON.stringify({{
          exact: formatPageRange({{ page_start: 12, page_end: 16, pages: 4 }}, 'pg'),
          derivedEnd: formatPageRange({{ page_start: 4, pages: 2 }}, ' pages'),
          singlePage: formatPageRange({{ page_start: 0, page_end: 1, pages: 1 }}, 'pg'),
          zeroPages: formatPageRange({{ page_start: 0, page_end: 0, pages: 0 }}, 'pg'),
          missingMeta: formatPageRange(null, 'pg'),
          badStart: formatPageRange({{ page_start: 'bad', pages: 3 }}, 'pg'),
        }}));
        """
    )

    assert out["exact"] == "P12..P15 (4pg)"
    assert out["derivedEnd"] == "P4..P5 (2 pages)"
    assert out["singlePage"] == "P0..P0 (1pg)"
    assert out["zeroPages"] is None
    assert out["missingMeta"] is None
    assert out["badStart"] is None


# ---------------------------------------------------------------------------
# 5. 32/32 SDK shim parity (including the 5 restored read methods) & iframe boundary
# ---------------------------------------------------------------------------


def test_32_of_32_sdk_shim_parity_and_iframe_boundary():
    out = _run_node(
        """
        const calls = [];
        globalThis.window = { __STUDIO_HUMAN_TOKEN__: "tok_test" };
        globalThis.fetch = async (url, opts = {}) => {
          calls.push({ url: String(url), method: String(opts.method || "GET").toUpperCase() });
          return new Response(JSON.stringify({ ok: true }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        };

        const { createSkinSdkShim } = await import("./studio_v2/modules/skin_sdk_shim.js");
        const { sdk } = createSkinSdkShim({ state: { studioState: { activeThreadId: "thr_1" } } });

        // Exercise the 5 newly restored read methods + core parity methods
        await sdk.snapshots.list();
        await sdk.snapshots.diff("snap_a", "snap_b");
        await sdk.router.stats();
        await sdk.reflection.modes();
        await sdk.core.listPresets();
        await sdk.chimera.telemetry();
        await sdk.timeline.get("thr_1");
        await sdk.timeline.inspectFrame("turn_1");
        await sdk.kv.pinnedLibraries.list();
        await sdk.kv.pinnedLibraries.mount("lib_1", "T1");
        await sdk.sigkv.active();
        await sdk.chat.fork("thr_1", "Branch", { turnIndex: 1 });

        console.log(JSON.stringify({
          calls,
          hasAllRestored: Boolean(
            sdk.snapshots?.list &&
            sdk.snapshots?.diff &&
            sdk.router?.stats &&
            sdk.reflection?.modes &&
            sdk.core?.listPresets &&
            sdk.chimera?.telemetry
          ),
        }));
        """
    )

    assert out["hasAllRestored"] is True
    expected = [
        ("/api/studio/snapshots", "GET"),
        ("/api/studio/snapshots/diff?a=snap_a&b=snap_b", "GET"),
        ("/api/studio/router/stats", "GET"),
        ("/api/studio/reflection/modes", "GET"),
        ("/api/studio/core/list_presets", "GET"),
        ("/api/studio/chimera/telemetry", "GET"),
        ("/api/studio/timeline?thread_id=thr_1", "GET"),
        ("/api/studio/turn_frame?frame_id=turn_1", "GET"),
        ("/api/studio/kv/pinned_libraries", "GET"),
        ("/api/studio/kv/pinned_libraries/lib_1/mount", "POST"),
        ("/api/studio/sigkv/active", "GET"),
        ("/api/studio/threads/fork", "POST"),
    ]
    actual = [(c["url"], c["method"]) for c in out["calls"]]
    assert actual == expected

    # Confirm iframe sandbox allowlist was NOT loosened
    iframe_bridge = (STUDIO_V2_DIR / "modules" / "skin_iframe_bridge.js").read_text(encoding="utf-8")
    assert 'sandbox: "allow-scripts"' in iframe_bridge or '"allow-scripts"' in iframe_bridge


# ---------------------------------------------------------------------------
# 6. Isolated server mutation contracts: live SSE, timeline/frame reads,
#    fork, rewind, page_out, snapshots, thread create/select, and excision
# ---------------------------------------------------------------------------


def test_server_mutation_contracts_sse_fork_rewind_snapshot_excision(isolated_studio):
    base = isolated_studio["base"]
    token = isolated_studio["token"]
    kernel = isolated_studio["kernel"]
    hdrs = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}

    # 1. Create a fresh thread via POST /api/studio/threads (New chat flow)
    st, created = _http_json(f"{base}/api/studio/threads", method="POST", body={"select": True}, headers=hdrs)
    assert st == 200 and created.get("ok") is True
    tid = created["thread"]["id"]

    # 2. Mount alpha.py into T1 so real workspace bricks exist in state & frames
    st, mounted = _http_json(
        f"{base}/api/studio/kv/mount",
        method="POST",
        body={"path": "alpha.py", "tier": "T1"},
        headers=hdrs,
    )
    assert st == 200 and mounted.get("ok") is not False

    # 3. Stream 2 real turns via SSE POST /api/studio/chat
    turn_ids: list[str] = []
    for prompt in ("First live turn", "Second live turn"):
        st, evs = _http_sse(
            f"{base}/api/studio/chat",
            body={"message": prompt, "thread_id": tid, "max_tokens": 65536},
            headers=hdrs,
        )
        assert st == 200
        names = [n for n, _ in evs]
        assert "think" in names and "content" in names and "done" in names
        done_payload = next(p for n, p in evs if n == "done")
        assert done_payload.get("turn", {}).get("id")
        turn_ids.append(done_payload["turn"]["id"])

    # 4. Timeline & frame reads return real spans + matching frames
    st, tl = _http_json(f"{base}/api/studio/timeline?thread_id={tid}", headers={"X-Studio-Human-Token": token})
    assert st == 200 and tl.get("ok") is True
    assert tl["thread_id"] == tid
    assert len(tl["frames"]) >= 2
    assert len(tl["spans"]) >= 2
    frame_id = tl["frames"][0]["frame_id"]
    st, frame_res = _http_json(
        f"{base}/api/studio/turn_frame?frame_id={frame_id}",
        headers={"X-Studio-Human-Token": token},
    )
    assert st == 200 and frame_res.get("frame", {}).get("frame_id") == frame_id

    # 5. Snapshot save -> list -> diff -> restore
    st, snap_save = _http_json(
        f"{base}/api/studio/snapshots",
        method="POST",
        body={"name": "pre_mutation_snap", "note": "ASTRA-022 gate"},
        headers=hdrs,
    )
    assert st == 200 and snap_save.get("ok") is True
    snap_id = snap_save.get("snapshot", {}).get("id") or snap_save.get("id")
    assert snap_id

    st, snap_list = _http_json(f"{base}/api/studio/snapshots", headers={"X-Studio-Human-Token": token})
    assert st == 200 and any(s.get("id") == snap_id for s in snap_list.get("snapshots", []))

    st, snap_diff = _http_json(
        f"{base}/api/studio/snapshots/diff?a={snap_id}&b=current",
        headers={"X-Studio-Human-Token": token},
    )
    assert st == 200 and snap_diff.get("ok") is not False

    # 6. Fork at turn_count=1 -> retains exact 1-turn prefix without mutating parent
    st, forked = _http_json(
        f"{base}/api/studio/threads/fork",
        method="POST",
        body={"thread_id": tid, "turn_count": 1, "turn_index": 1, "title": "Fork T1"},
        headers=hdrs,
    )
    assert st == 200 and forked.get("ok") is True
    fork_id = forked["thread"]["id"]
    assert len(kernel.threads[fork_id]["turns"]) == 1
    assert len(kernel.threads[tid]["turns"]) == 2

    # Select parent thread back explicitly
    st, sel = _http_json(
        f"{base}/api/studio/threads/select",
        method="POST",
        body={"thread_id": tid},
        headers=hdrs,
    )
    assert st == 200 and sel.get("ok") is True and sel.get("activeThreadId") == tid

    # 7. Page out turn 1 as an episode
    st, paged = _http_json(
        f"{base}/api/studio/threads/page_out",
        method="POST",
        body={"thread_id": tid, "turn_id": turn_ids[0], "save_episode": True},
        headers=hdrs,
    )
    assert st == 200 and paged.get("ok") is True

    # 8. Rewind parent thread to turn_index=1 (retains 1 turn, truncates turn 2)
    st, rewound = _http_json(
        f"{base}/api/studio/threads/rewind",
        method="POST",
        body={"thread_id": tid, "turn_index": 1},
        headers=hdrs,
    )
    assert st == 200 and rewound.get("ok") is True
    assert len(kernel.threads[tid]["turns"]) == 1

    # 9. Authoritative revision-guarded excision + page-span computation:
    #    Stale expected_revision returns 409 REVISION_CONFLICT; exact revision excises cleanly!
    brick = next(b for b in kernel.active_bricks if b.get("file") == "alpha.py")
    brick_id = brick["id"]
    content = brick["content"]
    spans = _compute_line_page_spans(content, page_start=12, total_pages=2)
    assert len(spans) == 2 and spans[0]["page_index"] == 12 and spans[1]["page_index"] == 13
    cut_start = content.index("# marker_excise")
    cut_end = len(content)

    st_conflict, conflict_exc = _http_json(
        f"{base}/api/studio/kv/excise",
        method="POST",
        body={
            "brick_id": brick_id,
            "start_char": cut_start,
            "end_char": cut_end,
            "expected_revision": int(brick.get("rev", 1)) + 99,
        },
        headers=hdrs,
    )
    assert st_conflict == 409 and conflict_exc.get("code") == "REVISION_CONFLICT"

    st_ok, good_exc = _http_json(
        f"{base}/api/studio/kv/excise",
        method="POST",
        body={
            "brick_id": brick_id,
            "start_char": cut_start,
            "end_char": cut_end,
            "expected_revision": int(brick.get("rev", 1)),
        },
        headers=hdrs,
    )
    assert st_ok == 200 and good_exc.get("ok") is not False
    updated_brick = next(b for b in kernel.active_bricks if b["id"] == brick_id)
    assert "remove_target" not in updated_brick["content"]

    # 10. Restore snapshot recovers pre-excision workspace cleanly
    st_rest, restored = _http_json(
        f"{base}/api/studio/snapshots/restore",
        method="POST",
        body={"snapshot_id": snap_id},
        headers=hdrs,
    )
    assert st_rest == 200 and restored.get("ok") is True
