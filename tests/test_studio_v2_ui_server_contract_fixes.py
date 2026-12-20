"""Regression tests for the 3 Studio v2 UI-to-Server contract bugs:

1. `fork_thread` message index vs completed-turn count mismatch:
   - UI `resolveForkTurnCount` & `handleAction("fork", idx)` send completed-turn count
     rather than raw flat `chatTurns` row index.
   - Server `/api/studio/threads/fork` accepts `turn_count` (and preserves `turn_index`
     backwards compatibility), rejecting conflicting or negative values with HTTP 400.
2. Episode / `page_out` row index + content vs stored turn ID & silent `200 {"ok": false}`:
   - UI `resolveStoredTurnId` & `handleAction("page_out", idx)` send the real stored
     `turn_id` (`turn_...`) and guard on both non-2xx errors and `HTTP 200 {"ok": false}`.
   - Server `/api/studio/threads/page_out` rejects missing `turn_id` with HTTP 400 and
     unknown thread/turn with HTTP 404 instead of silent HTTP 200 `{"ok": false}`.
3. `skin_sdk_shim.js` `mem.dismiss(path)` re-staging bug:
   - `sdk.mem.dismiss(path)` calls `DELETE /api/studio/mem/staged/{encodedPath}`
     (matching Studio v1) instead of `POST /api/studio/mem/stage`.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"


def _run_node_module(script: str, env_extra: dict[str, str] | None = None) -> dict:
    import os

    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=25,
    )
    assert proc.returncode == 0, f"Node script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def _start_ephemeral_server(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "docs").mkdir(parents=True, exist_ok=True)
    (ws / "docs" / "alpha note.md").write_text("# Alpha Note\nKey memory candidate.\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    return srv, kernel, guardrails, base


def _seed_three_turns(kernel: StudioKernel) -> tuple[str, list[dict]]:
    thr = kernel.create_thread(title="Contract Thread", select=True)
    tid = thr["id"]
    seeded = [
        {"id": "turn_ex1", "user": "Prompt 1", "assistant": "Answer 1", "content": "Answer 1", "paged_out": False},
        {"id": "turn_ex2", "user": "Prompt 2", "assistant": "Answer 2", "content": "Answer 2", "paged_out": False},
        {"id": "turn_ex3", "user": "Prompt 3", "assistant": "Answer 3", "content": "Answer 3", "paged_out": False},
    ]
    with kernel._lock:
        kernel.threads[tid]["turns"] = [dict(t) for t in seeded]
    return tid, seeded


def test_modified_js_files_pass_node_check():
    for rel in ("app.js", "modules/message_actions.js", "modules/skin_sdk_shim.js"):
        jf = STUDIO_V2_DIR / rel
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"


def test_bug1_fork_turn_count_helpers_and_live_http_contract(tmp_path: Path):
    srv, kernel, guardrails, base = _start_ephemeral_server(tmp_path)
    try:
        tid, seeded = _seed_three_turns(kernel)
        token = guardrails.human_token

        # 1. Pure helper + real Node -> live ephemeral HTTP server fork test
        out = _run_node_module(
            """
            const BASE = process.env.TEST_BASE;
            const TOKEN = process.env.TEST_TOKEN;
            const TID = process.env.TEST_TID;

            // Minimal DOM + window shims so api_client.js and message_actions.js run live against BASE
            globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN };
            const toasts = [];
            globalThis.document = {
              getElementById: (id) => {
                if (id === "toast-region") {
                  return {
                    appendChild(el) { toasts.push({ text: el.textContent, cls: el.className }); },
                  };
                }
                return null;
              },
              createElement: () => ({ className: "", textContent: "", remove() {} }),
            };
            const origFetch = globalThis.fetch;
            globalThis.fetch = (url, opts) => origFetch(url.startsWith("http") ? url : `${BASE}${url}`, opts);

            const {
              resolveForkTurnCount,
              createMessageActionsController,
            } = await import("./studio_v2/modules/message_actions.js");

            const serverTurns = [
              { id: "turn_ex1", user: "Prompt 1", assistant: "Answer 1" },
              { id: "turn_ex2", user: "Prompt 2", assistant: "Answer 2" },
              { id: "turn_ex3", user: "Prompt 3", assistant: "Answer 3" },
            ];
            // 3 exchanges = 6 rendered rows, plus an extra local-only KQL row before Exchange 2
            const chatTurns = [
              { id: "u_1", role: "user", content: "Prompt 1", serverTurnId: "turn_ex1" },
              { id: "a_1", role: "assistant", content: "Answer 1", serverTurnId: "turn_ex1" },
              { id: "kql_1", role: "assistant", content: "KQL result (1 rows): []" },
              { id: "u_2", role: "user", content: "Prompt 2", serverTurnId: "turn_ex2" },
              { id: "a_2", role: "assistant", content: "Answer 2", serverTurnId: "turn_ex2" },
              { id: "u_3", role: "user", content: "Prompt 3", serverTurnId: "turn_ex3" },
              { id: "a_3", role: "assistant", content: "Answer 3", serverTurnId: "turn_ex3" },
            ];

            // Pure helper assertions:
            // - idx=4 is Exchange 2 assistant (with an extra local row ahead of it!) -> MUST be 2, not 4!
            // - idx=3 is Exchange 2 user -> MUST be 1 (before Exchange 2)
            // - idx=0 is Exchange 1 user -> MUST be 0
            // - Fallback without serverTurnId on standard 6-row array: idx=3 (Exchange 2 assistant) -> 2
            const plainRows = [
              { role: "user", content: "Prompt 1" },
              { role: "assistant", content: "Answer 1" },
              { role: "user", content: "Prompt 2" },
              { role: "assistant", content: "Answer 2" },
              { role: "user", content: "Prompt 3" },
              { role: "assistant", content: "Answer 3" },
            ];

            const state = {
              chatTurns,
              studioState: {
                activeThreadId: TID,
                threads: [{ id: TID, turns: serverTurns }],
              },
            };
            let refreshed = 0;
            const ctrl = createMessageActionsController({
              state,
              onRefreshLight: async () => { refreshed += 1; },
            });
            // Fork after Exchange 2 (row index 4 in chatTurns!)
            await ctrl.handleAction("fork", 4);

            console.log(JSON.stringify({
              afterEx2WithExtraRow: resolveForkTurnCount(chatTurns, 4, serverTurns),
              beforeEx2User: resolveForkTurnCount(chatTurns, 3, serverTurns),
              beforeEx1User: resolveForkTurnCount(chatTurns, 0, serverTurns),
              plainAfterEx2: resolveForkTurnCount(plainRows, 3, []),
              plainBeforeEx3User: resolveForkTurnCount(plainRows, 4, []),
              refreshed,
              toasts,
            }));
            """,
            env_extra={"TEST_BASE": base, "TEST_TOKEN": token, "TEST_TID": tid},
        )

        assert out["afterEx2WithExtraRow"] == 2
        assert out["beforeEx2User"] == 1
        assert out["beforeEx1User"] == 0
        assert out["plainAfterEx2"] == 2
        assert out["plainBeforeEx3User"] == 2
        assert out["refreshed"] == 1
        assert any("@ turn 2" in t["text"] for t in out["toasts"])

        # Verify server state: forked child retains EXACTLY 2 turns ([turn_ex1, turn_ex2])
        children = [thr for thr in kernel.threads.values() if thr.get("parent_id") == tid]
        assert len(children) == 1
        child = children[0]
        assert child["fork_turn_index"] == 2
        assert [t["id"] for t in child["turns"]] == ["turn_ex1", "turn_ex2"]

        # 2. Verify backwards compatibility (`turn_index=1` alone) and 400 on conflicting values
        hdrs = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}
        req_compat = urllib.request.Request(
            f"{base}/api/studio/threads/fork",
            data=json.dumps({"thread_id": tid, "turn_index": 1, "title": "Compat Fork"}).encode("utf-8"),
            method="POST",
            headers=hdrs,
        )
        compat_res = json.loads(urllib.request.urlopen(req_compat, timeout=5).read().decode("utf-8"))
        assert compat_res["ok"] is True
        assert [t["id"] for t in compat_res["thread"]["turns"]] == ["turn_ex1"]
        assert compat_res["thread"]["replay_prompt"] == "Prompt 2"

        req_conflict = urllib.request.Request(
            f"{base}/api/studio/threads/fork",
            data=json.dumps({"thread_id": tid, "turn_count": 2, "turn_index": 3}).encode("utf-8"),
            method="POST",
            headers=hdrs,
        )
        try:
            urllib.request.urlopen(req_conflict, timeout=5)
            raise AssertionError("Expected HTTP 400 on conflicting turn_count vs turn_index")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err_body = json.loads(exc.read().decode("utf-8"))
            assert err_body["ok"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_bug2_episode_page_out_stored_turn_id_and_ok_guard(tmp_path: Path):
    srv, kernel, guardrails, base = _start_ephemeral_server(tmp_path)
    try:
        tid, _seeded = _seed_three_turns(kernel)
        token = guardrails.human_token
        hdrs = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}

        # 1. Server rejects missing turn_id (legacy buggy payload {turn_index, content}) with HTTP 400
        req_missing = urllib.request.Request(
            f"{base}/api/studio/threads/page_out",
            data=json.dumps({"turn_index": 3, "content": "Answer 2"}).encode("utf-8"),
            method="POST",
            headers=hdrs,
        )
        try:
            urllib.request.urlopen(req_missing, timeout=5)
            raise AssertionError("Expected HTTP 400 when turn_id is missing")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            body = json.loads(exc.read().decode("utf-8"))
            assert body["ok"] is False

        # 2. Server rejects unknown turn_id with HTTP 404 (never silent 200 ok:false)
        req_unknown = urllib.request.Request(
            f"{base}/api/studio/threads/page_out",
            data=json.dumps({"thread_id": tid, "turn_id": "turn_nonexistent"}).encode("utf-8"),
            method="POST",
            headers=hdrs,
        )
        try:
            urllib.request.urlopen(req_unknown, timeout=5)
            raise AssertionError("Expected HTTP 404 when turn_id does not exist")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
            body = json.loads(exc.read().decode("utf-8"))
            assert body["ok"] is False

        # 3. Live Node -> ephemeral server: Episode click sends stored turn_id & succeeds;
        #    AND a synthetic HTTP 200 {"ok": false} fixture is rejected by UI guard!
        out = _run_node_module(
            """
            const BASE = process.env.TEST_BASE;
            const TOKEN = process.env.TEST_TOKEN;
            const TID = process.env.TEST_TID;

            globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN };
            const toasts = [];
            globalThis.document = {
              getElementById: (id) => {
                if (id === "toast-region") {
                  return {
                    appendChild(el) { toasts.push({ text: el.textContent, cls: el.className }); },
                  };
                }
                return null;
              },
              createElement: () => ({ className: "", textContent: "", remove() {} }),
            };
            let simulate200False = false;
            const origFetch = globalThis.fetch;
            globalThis.fetch = async (url, opts) => {
              if (simulate200False && String(url).includes("/api/studio/threads/page_out")) {
                return new Response(JSON.stringify({ ok: false, error: "Simulated 200-false rejection" }), {
                  status: 200,
                  headers: { "Content-Type": "application/json" },
                });
              }
              return origFetch(url.startsWith("http") ? url : `${BASE}${url}`, opts);
            };

            const {
              resolveStoredTurnId,
              createMessageActionsController,
            } = await import("./studio_v2/modules/message_actions.js");

            const serverTurns = [
              { id: "turn_ex1", user: "Prompt 1", assistant: "Answer 1" },
              { id: "turn_ex2", user: "Prompt 2", assistant: "Answer 2" },
              { id: "turn_ex3", user: "Prompt 3", assistant: "Answer 3" },
            ];
            // Hydrated stored rows carry serverTurnId; unstored rows without serverTurnId
            // are explicitly blocked from mutating stored turns (ASTRA-022 safety invariant).
            // Pure helper resolveStoredTurnId still resolves positional fallback when tested directly.
            const chatTurns = [
              { id: "u_1", role: "user", content: "Prompt 1", serverTurnId: "turn_ex1" },
              { id: "a_1", role: "assistant", content: "Answer 1", serverTurnId: "turn_ex1" },
              { id: "u_2", role: "user", content: "Prompt 2", serverTurnId: "turn_ex2" },
              { id: "a_2", role: "assistant", content: "Answer 2", serverTurnId: "turn_ex2" },
              { id: "u_3", role: "user", content: "Prompt 3", serverTurnId: "turn_ex3" },
              { id: "a_3", role: "assistant", content: "Answer 3", serverTurnId: "turn_ex3" },
              { id: "a_unstored", role: "assistant", content: "Unstored draft" },
            ];
            const positionalFixture = [
              { id: "u_1", role: "user", content: "Prompt 1" },
              { id: "a_1", role: "assistant", content: "Answer 1" },
              { id: "u_2", role: "user", content: "Prompt 2" },
              { id: "a_2", role: "assistant", content: "Answer 2" },
            ];

            const state = {
              chatTurns,
              studioState: {
                activeThreadId: TID,
                threads: [{ id: TID, turns: serverTurns }],
              },
            };
            let refreshed = 0;
            const ctrl = createMessageActionsController({
              state,
              onRefreshLight: async () => { refreshed += 1; },
            });

            // Real HTTP call to ephemeral server for Exchange 2 (row idx 3 -> turn_ex2)
            await ctrl.handleAction("page_out", 3);
            const afterLiveRefreshed = refreshed;
            const liveToast = toasts[toasts.length - 1];

            // Unstored row (idx 6, no serverTurnId) MUST be blocked without mutating server
            await ctrl.handleAction("page_out", 6);
            const afterUnstoredRefreshed = refreshed;
            const unstoredToast = toasts[toasts.length - 1];

            // Now test HTTP 200 {"ok": false} fixture on Exchange 3 (row idx 5 -> turn_ex3)
            simulate200False = true;
            await ctrl.handleAction("page_out", 5);
            const after200FalseRefreshed = refreshed;
            const falseToast = toasts[toasts.length - 1];

            console.log(JSON.stringify({
              resolvedRow3: resolveStoredTurnId(positionalFixture, 3, serverTurns),
              resolvedRow5: resolveStoredTurnId(chatTurns, 5, []),
              afterLiveRefreshed,
              liveToast,
              afterUnstoredRefreshed,
              unstoredToast,
              after200FalseRefreshed,
              falseToast,
            }));
            """,
            env_extra={"TEST_BASE": base, "TEST_TOKEN": token, "TEST_TID": tid},
        )

        assert out["resolvedRow3"] == "turn_ex2"
        assert out["resolvedRow5"] == "turn_ex3"
        assert out["afterLiveRefreshed"] == 1
        assert "turn_ex2" in out["liveToast"]["text"]
        assert "is-error" not in out["liveToast"]["cls"]
        assert out["afterUnstoredRefreshed"] == 1
        assert "is-error" in out["unstoredToast"]["cls"]

        # Verify HTTP 200 {"ok": false} did NOT refresh or claim success
        assert out["after200FalseRefreshed"] == 1
        assert "is-error" in out["falseToast"]["cls"]
        assert "Simulated 200-false rejection" in out["falseToast"]["text"]

        # Verify server actually paged out turn_ex2 and persisted ep_turn_ex2 in vault_bricks
        t2 = next(t for t in kernel.threads[tid]["turns"] if t["id"] == "turn_ex2")
        assert t2["paged_out"] is True
        assert "ep_turn_ex2" in kernel.vault_bricks
        assert kernel.vault_bricks["ep_turn_ex2"]["pinned"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_bug3_skin_sdk_shim_dismiss_deletes_staged_item_via_http(tmp_path: Path, monkeypatch):
    srv, kernel, guardrails, base = _start_ephemeral_server(tmp_path)
    # Keep unit test deterministic regardless of live host RAM load
    monkeypatch.setattr(kernel, "_read_host_mem_available_gib", lambda: 64.0)
    try:
        token = guardrails.human_token

        out = _run_node_module(
            """
            const BASE = process.env.TEST_BASE;
            const TOKEN = process.env.TEST_TOKEN;

            globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN };
            const seenCalls = [];
            const origFetch = globalThis.fetch;
            globalThis.fetch = (url, opts = {}) => {
              seenCalls.push({ method: opts.method || "GET", url: String(url) });
              return origFetch(url.startsWith("http") ? url : `${BASE}${url}`, opts);
            };

            const { createSkinSdkShim } = await import("./studio_v2/modules/skin_sdk_shim.js");
            const { sdk } = createSkinSdkShim({
              getState: () => ({}),
              setSkinTools: () => {},
              getHumanToken: () => TOKEN,
            });

            const stagedRes = await sdk.mem.stage({ path: "docs/alpha note.md", reason: "contract test" });
            const beforeDismiss = await sdk.mem.staged();
            const dismissRes = await sdk.mem.dismiss("docs/alpha note.md");
            const afterDismiss = await sdk.mem.staged();

            // Dismissing again must fail (404), NOT re-stage the item!
            let secondDismissStatus = null;
            try {
              await sdk.mem.dismiss("docs/alpha note.md");
            } catch (err) {
              secondDismissStatus = err.status || -1;
            }
            const afterSecondDismiss = await sdk.mem.staged();

            console.log(JSON.stringify({
              stagedOk: stagedRes.ok,
              beforeCount: (beforeDismiss.items || []).length,
              dismissOk: dismissRes.ok,
              dismissedPath: dismissRes.dismissed,
              afterCount: (afterDismiss.items || []).length,
              secondDismissStatus,
              afterSecondCount: (afterSecondDismiss.items || []).length,
              dismissCalls: seenCalls.filter((c) => c.method === "DELETE"),
            }));
            """,
            env_extra={"TEST_BASE": base, "TEST_TOKEN": token},
        )

        assert out["stagedOk"] is True
        assert out["beforeCount"] == 1
        assert out["dismissOk"] is True
        assert out["dismissedPath"] == "docs/alpha note.md"
        assert out["afterCount"] == 0
        assert out["secondDismissStatus"] == 404
        assert out["afterSecondCount"] == 0
        assert any(
            c["method"] == "DELETE" and c["url"] == "/api/studio/mem/staged/docs%2Falpha%20note.md"
            for c in out["dismissCalls"]
        )
        assert kernel.headroom_staged == {}
    finally:
        srv.shutdown()
        srv.server_close()
