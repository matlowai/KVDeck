"""ASTRA-015 Real-Data-Only, False-Sensor, & V1->V2 API Parity Regression Suite.

Covers all three remediation buckets deterministically on CPU with zero GPU or
live-service dependency:
  - Bucket 1 (P0-01..P0-08): Blind Reader proof verification, Search scope,
    Guardrails canonical keys, Incognito non-retention (local + cloud),
    Rewind ack-before-truncate & localOnly exclusion, Excise Page authoritative
    offset gate, Human-only approval wiring, and Sensor/Challenge/SIGKV/Watchdog
    truthfulness.
  - Bucket 2 (ASTRA-012): Spatial Lens unbound startup (zero INITIAL_BRICKS
    cloning or boot-time /api/kv/sync) and zero invented RTX PRO 6000 / 97887 /
    109888 / 972 fallbacks on GPU query failure.
  - Bucket 3: All 9 V1->V2 snake_case API contracts, sdk.kv.pinnedLibraries
    object API, Arena/Coding A/B SSE handler objects, and named SSE events.
"""

from __future__ import annotations

import json
import re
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


class _FakeLocalChatAdapter(OpenAIFallbackAdapter):
    """Minimal deterministic local adapter (no lint methods, streams 1 turn)."""

    name = "fake_local_no_lint"
    brick_health_lint_summary = None
    brick_health_lint_log = None

    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:1", default_model="fake-qwen4-local")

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
        yield {"type": "ttft", "ttft_ms": 5.0}
        yield {"type": "think", "delta": "internal thought", "tokens": 2}
        yield {"type": "content", "delta": "verified reply"}
        yield {
            "type": "done",
            "ttft_ms": 5.0,
            "wall_s": 0.01,
            "prompt_tokens": 12,
            "cached_tokens": 0,
            "completion_tokens": 4,
            "decode_tps": 100.0,
            "cutoff": False,
        }


def _run_node(script: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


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
def studio_srv(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "chapter1.md").write_text("# Chapter 1\nVisible at rank 0.\n", encoding="utf-8")
    (ws / "chapter2.md").write_text("# Chapter 2\nSpoiler at rank 2.\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        adapter=_FakeLocalChatAdapter(),
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdrs = {"X-Studio-Human-Token": guardrails.human_token, "Content-Type": "application/json"}
    try:
        yield base, hdrs, kernel
    finally:
        srv.shutdown()
        srv.server_close()


def test_p0_04_incognito_local_stream_non_retention(studio_srv):
    base, hdrs, kernel = studio_srv
    tid = kernel.active_thread_id
    before_turns = len(kernel.threads[tid]["turns"])

    status, events = _http_sse(
        f"{base}/api/studio/chat",
        body={"message": "private incognito question", "incognito": True, "max_tokens": 65536},
        headers=hdrs,
    )
    assert status == 200
    done_ev = [p for n, p in events if n == "done"][-1]
    assert done_ev["ok"] is True
    assert done_ev["ephemeral"] is True
    assert done_ev["persisted"] is False
    assert done_ev["turn"]["ephemeral"] is True
    assert done_ev["turn"]["persisted"] is False
    assert len(kernel.threads[tid]["turns"]) == before_turns

    # Non-incognito turn MUST still persist normally
    status2, events2 = _http_sse(
        f"{base}/api/studio/chat",
        body={"message": "normal persistent question", "max_tokens": 65536},
        headers=hdrs,
    )
    assert status2 == 200
    done2 = [p for n, p in events2 if n == "done"][-1]
    assert done2["ephemeral"] is False
    assert done2["persisted"] is True
    assert len(kernel.threads[tid]["turns"]) == before_turns + 1


def test_p0_03_p0_06_p0_08_backend_guardrails_sensors_and_page_spans(studio_srv):
    base, hdrs, _kernel = studio_srv

    # P0-03: canonical default_file_mode & webmcp_policy round-trip
    st_put, put_res = _http_json(
        f"{base}/api/studio/guardrails",
        method="PUT",
        body={"policy": {"default_file_mode": "rw", "webmcp_policy": {"book.open": "deny"}}},
        headers=hdrs,
    )
    assert st_put == 200 and put_res["policy"]["default_file_mode"] == "rw"
    st_get, get_res = _http_json(f"{base}/api/studio/guardrails", headers=hdrs)
    assert st_get == 200
    assert get_res["policy"]["default_file_mode"] == "rw"
    assert get_res["policy"]["webmcp_policy"]["book.open"] == "deny"

    # P0-08: /lifecycle/check_reset returns 400 when window is missing, 200 when provided
    st_bad, bad_res = _http_json(f"{base}/api/studio/lifecycle/check_reset", headers=hdrs)
    assert st_bad == 400 and bad_res["ok"] is False
    st_ok, ok_res = _http_json(
        f"{base}/api/studio/lifecycle/check_reset?current_tokens=1024&window_tokens=262144",
        headers=hdrs,
    )
    assert st_ok == 200 and ok_res["ok"] is True

    # P0-08: /kv/health_lint on adapter without lint methods explicitly flags supported=False, measured=False
    st_lint, lint_res = _http_json(f"{base}/api/studio/kv/health_lint", headers=hdrs)
    assert st_lint == 200
    assert lint_res["supported"] is False
    assert lint_res["measured"] is False

    # P0-06: proportional spans are explicitly marked non-authoritative
    spans = _compute_line_page_spans("line1\nline2\nline3\n", page_start=0, total_pages=2)
    assert len(spans) == 2
    assert all(s["authoritative"] is False and s["mapping_kind"] == "proportional_char_estimate" for s in spans)


def test_bucket3_live_server_snake_case_contracts(studio_srv):
    base, hdrs, kernel = studio_srv

    # 1. Create Blind Reader thread with horizon_rank=0 and strip_summaries=True
    st, thr_res = _http_json(
        f"{base}/api/studio/threads",
        method="POST",
        body={
            "title": "Blind Reader (<= Rank 0)",
            "project_id": "proj_alpha",
            "horizon_rank": 0,
            "strip_summaries": True,
            "select": True,
        },
        headers=hdrs,
    )
    assert st == 200 and thr_res["ok"] is True
    thr = thr_res["thread"]
    assert thr["id"]
    assert thr["project_id"] == "proj_alpha"
    assert thr["horizon_rank"] == 0
    assert thr["horizon_immutable"] is True
    assert thr["strip_summaries"] is True

    # 2. Search memory with top_k, horizon_rank, seed_entities
    st, mem_res = _http_json(
        f"{base}/api/studio/mem/search",
        method="POST",
        body={"query": "Chapter", "scope": "all", "top_k": 5, "horizon_rank": 0, "seed_entities": []},
        headers=hdrs,
    )
    assert st == 200 and mem_res["ok"] is True

    # 3. Save then activate lens using canonical action="activate", lens_id
    st_save, save_res = _http_json(
        f"{base}/api/studio/lenses",
        method="POST",
        body={"action": "save", "lens": {"id": "lens_test", "name": "Test Lens"}},
        headers=hdrs,
    )
    assert st_save == 200 and save_res["ok"] is True
    st_act, act_res = _http_json(
        f"{base}/api/studio/lenses",
        method="POST",
        body={"action": "activate", "lens_id": "lens_test"},
        headers=hdrs,
    )
    assert st_act == 200 and act_res["ok"] is True

    # 4. Graph reorder with ordered_child_ids + parent_id + rel
    kernel.graph.upsert_entity({"id": "book_root", "title": "Book", "type": "folder"})
    kernel.graph.upsert_entity({"id": "ch_1", "title": "Ch 1", "type": "scene", "path": "chapter1.md"})
    kernel.graph.upsert_entity({"id": "ch_2", "title": "Ch 2", "type": "scene", "path": "chapter2.md"})
    kernel.graph.add_edge("book_root", "ch_1", "contains", order=0)
    kernel.graph.add_edge("book_root", "ch_2", "contains", order=1)
    st_re, re_res = _http_json(
        f"{base}/api/studio/graph/reorder",
        method="POST",
        body={"parent_id": "book_root", "ordered_child_ids": ["ch_2", "ch_1"], "rel": "contains"},
        headers=hdrs,
    )
    assert st_re == 200 and re_res["ok"] is True

    # 5. Arena reset & index_snapshot snake_case keys
    st_ar, ar_res = _http_json(
        f"{base}/api/studio/arena/reset",
        method="POST",
        body={"scenario": "default", "autonomous_kv_os": True},
        headers=hdrs,
    )
    assert st_ar == 200 and ar_res["ok"] is True
    st_idx, idx_res = _http_json(
        f"{base}/api/studio/arena/index_snapshot",
        method="POST",
        body={"max_files": 12, "paths": ["chapter1.md"]},
        headers=hdrs,
    )
    assert st_idx == 200 and idx_res["ok"] is True

    # 6. Pinned libraries list
    st_pl, pl_res = _http_json(f"{base}/api/studio/kv/pinned_libraries", headers=hdrs)
    assert st_pl == 200 and pl_res.get("ok") is True and "libraries" in pl_res

    # 7. Reflection challenge valid 4-core mode_pack
    st_ch, ch_res = _http_json(
        f"{base}/api/studio/reflection/challenge",
        method="POST",
        body={"decision": "Ship ASTRA-015", "mode_pack": "4-core", "wave_size": 4},
        headers=hdrs,
    )
    assert st_ch == 200 and ch_res["mode_pack"] == "4-core" and len(ch_res["prompts"]) == 4


def test_bucket2_spatial_lens_server_zero_invented_gpu_fallbacks(monkeypatch):
    import tools.spatial_lens.server as sl

    def _fail_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi unavailable")

    monkeypatch.setattr(sl.subprocess, "check_output", _fail_smi)
    monkeypatch.setattr(sl, "helios_metrics", lambda: {})

    nv = sl.nvidia_smi_gpu0()
    assert nv["ok"] is False
    assert nv["available"] is False
    assert nv["name"] is None
    assert nv["total_mib"] is None
    assert nv["used_mib"] is None
    nv_no_ts = {k: v for k, v in nv.items() if k != "observed_at"}
    assert "RTX PRO 6000" not in json.dumps(nv_no_ts)
    assert "97887" not in json.dumps(nv_no_ts)

    vmap = sl.build_gpu_vram_map()
    assert vmap["gpu_available"] is False
    assert vmap["metrics_available"] is False
    assert vmap["total_kv_pages"] is None
    assert vmap["snapshot_capacity"] is None
    assert vmap["weights_resident_mib"] is None
    vmap_no_ts = {k: v for k, v in vmap.items() if k != "observed_at"}
    assert "109888" not in json.dumps(vmap_no_ts)
    assert not re.search(r"(?<![\d.])972(?!\d)", json.dumps(vmap_no_ts))  # as a number of its own: a time may hold these digits


def test_node_bucket3_all_9_serializers_pinned_libraries_and_sse_handlers():
    out = _run_node(
        """
        import { createSkinSdkShim } from "./studio_v2/modules/skin_sdk_shim.js";
        import { api } from "./studio_v2/modules/api_client.js";

        const calls = [];
        const sseText = (chunks) => {
          const enc = new TextEncoder();
          let i = 0;
          return {
            ok: true,
            status: 200,
            body: {
              getReader() {
                return {
                  async read() {
                    if (i >= chunks.length) return { done: true, value: undefined };
                    return { done: false, value: enc.encode(chunks[i++]) };
                  },
                };
              },
            },
            async text() { return ""; },
          };
        };

        globalThis.fetch = async (url, init = {}) => {
          const method = init.method || "GET";
          const body = init.body ? JSON.parse(init.body) : null;
          calls.push({ url, method, body });
          if (url === "/api/studio/arena/turn") {
            return sseText(["event: arena_turn_complete\\ndata: {\\"run_id\\":\\"r1\\"}\\n\\n"]);
          }
          if (url === "/api/studio/ab/run") {
            return sseText([
              "event: ab_start\\ndata: {\\"turn_idx\\":1}\\n\\n",
              "event: ab_done\\ndata: {\\"ok\\":true}\\n\\n",
            ]);
          }
          return { ok: true, status: 200, async text() { return JSON.stringify({ ok: true }); } };
        };

        const { sdk } = createSkinSdkShim({ state: { studioState: {} } });

        await sdk.chat.createThread({ title: "Blind", projectId: "p1", horizonRank: 0, stripSummaries: true, select: true });
        await sdk.mem.search({ query: "q", topK: 8, horizonRank: 2, seedEntities: ["e1"], actor: "agent" });
        await sdk.lenses.activate("lens_1");
        await api.activateLens("lens_2");
        await sdk.graph.reorder("root", ["c2", "c1"], "contains");
        await sdk.swarm.promote({ runId: "run_9", laneId: "lane_a", forkThread: true });
        await sdk.ab.steer("left", "check tests");
        await sdk.ab.saveNote({ turnIdx: 3, winner: "left", tags: ["fast"], whyBetter: "cleaner", harnessIdea: "pin t0" });
        await sdk.arena.indexSnapshot({ maxFiles: 30, paths: ["a.py"] });
        await sdk.arena.reset({ scenario: "s1", autonomousKvOs: true });

        await sdk.kv.pinnedLibraries.list();
        await sdk.kv.pinnedLibraries.pin({ name: "core", paths: ["a.py"], kvType: "q8_0", primerId: "p0", confirmOneTimeWrite: true });
        await sdk.kv.pinnedLibraries.mount("pack_1");
        await sdk.kv.pinnedLibraries.remove("pack_1");

        const arenaEvs = [];
        await sdk.arena.streamTurn({ message: "hi", autonomousKvOs: true }, { onEvent: (ev, p) => arenaEvs.push([ev, p.run_id]) });

        const abEvs = [];
        await sdk.ab.run({ prompt: "fix", target: "both", executionMode: "sequential" }, {
          ab_start: (d) => abEvs.push(["ab_start", d.turn_idx]),
          ab_done: (d) => abEvs.push(["ab_done", d.ok]),
        });

        const registeredEsEvents = [];
        globalThis.EventSource = class {
          constructor(u) { this.url = u; }
          addEventListener(name) { registeredEsEvents.push(name); }
        };
        api.subscribeEvents({});

        console.log(JSON.stringify({ calls, arenaEvs, abEvs, registeredEsEvents }));
        """
    )

    by_url = {}
    for c in out["calls"]:
        by_url.setdefault(f"{c['method']} {c['url']}", []).append(c["body"])

    # 1. Create thread
    assert by_url["POST /api/studio/threads"][0] == {
        "title": "Blind",
        "project_id": "p1",
        "pinned": False,
        "horizon_rank": 0,
        "strip_summaries": True,
        "select": True,
    }
    # 2. Search memory
    assert by_url["POST /api/studio/mem/search"][0] == {
        "query": "q",
        "scope": "all",
        "hops": 1,
        "top_k": 8,
        "seed_entities": ["e1"],
        "actor": "agent",
        "horizon_rank": 2,
    }
    # 3. Activate lens (both shim and api_client)
    assert by_url["POST /api/studio/lenses"][0] == {"action": "activate", "lens_id": "lens_1"}
    assert by_url["POST /api/studio/lenses"][1] == {"action": "activate", "lens_id": "lens_2"}
    # 4. Graph reorder
    assert by_url["POST /api/studio/graph/reorder"][0] == {
        "parent_id": "root",
        "ordered_child_ids": ["c2", "c1"],
        "rel": "contains",
    }
    # 5. Swarm promote
    assert by_url["POST /api/studio/swarm/promote"][0] == {
        "run_id": "run_9",
        "lane_id": "lane_a",
        "fork_thread": True,
    }
    # 6. Steer A/B
    assert by_url["POST /api/studio/ab/steer"][0] == {"lane": "left", "message": "check tests"}
    # 7. Save A/B note
    assert by_url["POST /api/studio/ab/note"][0] == {
        "turn_idx": 3,
        "winner": "left",
        "tags": ["fast"],
        "why_better": "cleaner",
        "harness_idea": "pin t0",
    }
    # 8. Arena index
    assert by_url["POST /api/studio/arena/index_snapshot"][0] == {"max_files": 30, "paths": ["a.py"]}
    # 9. Arena reset
    assert by_url["POST /api/studio/arena/reset"][0] == {"scenario": "s1", "autonomous_kv_os": True}

    # Pinned libraries object API
    assert "GET /api/studio/kv/pinned_libraries" in by_url
    assert by_url["POST /api/studio/kv/pinned_libraries"][0]["kv_type"] == "q8_0"
    assert "POST /api/studio/kv/pinned_libraries/pack_1/mount" in by_url
    assert "DELETE /api/studio/kv/pinned_libraries/pack_1" in by_url

    # SSE handler objects
    assert out["arenaEvs"] == [["arena_turn_complete", "r1"]]
    assert out["abEvs"] == [["ab_start", 1], ["ab_done", True]]

    # Named SSE events subscribed in api_client
    for ev_name in ("timeline_span_start", "timeline_span_end", "perf_sample", "kv_offload", "approval_required", "approval_resolved"):
        assert ev_name in out["registeredEsEvents"]


def test_node_p0_08_sensors_and_bucket1_ui_truth_checks():
    out = _run_node(
        """
        import { evaluateSensorsView } from "./studio_v2/modules/memory_viz_bridge.js";
        import { buildUpdatedGuardrailPolicy } from "./studio_v2/modules/guardrails_panel.js";
        import { computeWebMCPPolicyCounts } from "./studio_v2/modules/webmcp.js";
        import { buildBlindChallengePayload, extractChallengePrompts } from "./studio_v2/modules/challenge_drawer.js";
        import { computeWatchdogDotState } from "./studio_v2/modules/a11y_voice.js";
        import { resolveRewindTurnCount, createMessageActionsController } from "./studio_v2/modules/message_actions.js";
        import { createSigkvController } from "./studio_v2/modules/sigkv_steer.js";

        const blocked = evaluateSensorsView({
          lintResult: { ok: false, status: 0, error: "Failed to fetch" },
          driftResult: { ok: false, status: 0, error: "Failed to fetch" },
          resetResult: { ok: false, status: 0, error: "Failed to fetch" },
          oscLoaded: true,
        });
        const http400AndUnmeasured = evaluateSensorsView({
          lintResult: { ok: true, status: 200, data: { ok: true, supported: false, measured: false, entries: [], summary: { total_extracted: 0 } } },
          driftResult: { ok: true, status: 200, data: { ok: true, alerts: [], samples: [] } },
          resetResult: { ok: false, status: 400, error: "window_tokens must be positive" },
          oscLoaded: true,
        });
        const connected = evaluateSensorsView({
          lintResult: { ok: true, status: 200, data: { ok: true, supported: true, measured: true, entries: [{}], summary: { total_extracted: 4 } } },
          driftResult: { ok: true, status: 200, data: { ok: true, alerts: [], sample_count: 12 } },
          resetResult: { ok: true, status: 200, data: { ok: true, should_reset: false, current_tokens: 1200, window_tokens: 262144 } },
          oscLoaded: true,
        });

        const gr = buildUpdatedGuardrailPolicy({ default_file_mode: "ro", rules: [] }, { defaultMode: "rw" });
        const webmcpUndeval = computeWebMCPPolicyCounts([{ name: "book.open", risk: "read_ui" }], {});
        const webmcpEval = computeWebMCPPolicyCounts([{ name: "book.open", risk: "read_ui" }], { webmcp_policy: { "book.open": "deny" } });

        const chDefault = buildBlindChallengePayload({ content: "<think>secret</think>Ship it" });
        const chFull = buildBlindChallengePayload("Check", { modePack: "16-full" });
        const chBadMapped = buildBlindChallengePayload("Check", { modePack: "crosscheck_b4_b9" });
        const prompts = extractChallengePrompts({ waves: [{ prompts: [{ mode_id: "abductive", user_prompt: "test" }] }] });

        const wdNull = computeWatchdogDotState(null);
        const wdDisc = computeWatchdogDotState({ disconnected: true, error: "offline" });

        // Rewind skips localOnly rows and does NOT slice on rejected server call
        const mixedTurns = [
          { role: "user", content: "Q1", serverTurnId: "t1", turnIndex: 0 },
          { role: "assistant", content: "A1", serverTurnId: "t1", turnIndex: 0 },
          { role: "assistant", content: "KQL result", localOnly: true },
          { role: "user", content: "Q2", serverTurnId: "t2", turnIndex: 1 },
          { role: "assistant", content: "A2", serverTurnId: "t2", turnIndex: 1 },
        ];
        const rewindCount = resolveRewindTurnCount(mixedTurns, 3, [{ id: "t1" }, { id: "t2" }]);

        globalThis.document = { getElementById: () => null };
        globalThis.fetch = async (url) => {
          if (url === "/api/studio/threads/rewind") {
            return { ok: false, status: 400, async text() { return JSON.stringify({ ok: false, error: "denied" }); } };
          }
          if (url === "/api/studio/sigkv/active") {
            return { ok: true, status: 200, async text() { return JSON.stringify({ ok: true, supported: true, confirm_token: "tok1", slots: [] }); } };
          }
          if (url === "/api/studio/sigkv/hotswap") {
            return { ok: true, status: 200, async text() { return JSON.stringify({ ok: false, error: "no active slot" }); } };
          }
          return { ok: true, status: 200, async text() { return "{}"; } };
        };

        const st = { chatTurns: [...mixedTurns], studioState: { activeThreadId: "thr1", threads: [{ id: "thr1", turns: [{ id: "t1" }, { id: "t2" }] }] } };
        const ma = createMessageActionsController({ state: st });
        await ma.handleAction("edit_rewind", 3);
        const turnsAfterFailedRewind = st.chatTurns.length;

        const sig = createSigkvController({ state: {} });
        const sigRes = await sig.sendNudge("focus");

        console.log(JSON.stringify({
          blocked,
          http400AndUnmeasured,
          connected,
          gr,
          webmcpUndeval,
          webmcpEval,
          chDefault,
          chFull,
          chBadMapped,
          prompts,
          wdNull,
          wdDisc,
          rewindCount,
          turnsAfterFailedRewind,
          sigRes,
        }));
        """
    )

    # Sensors differentiation
    assert out["blocked"]["disconnected"] is True
    assert "Sensors disconnected" in out["blocked"]["banner"]
    assert "Unreported" in out["blocked"]["resetText"]
    assert "Nominal" not in json.dumps(out["blocked"])
    assert "0 leaked pages" not in json.dumps(out["blocked"])

    assert out["http400AndUnmeasured"]["disconnected"] is False
    assert "Reset check failed" in out["http400AndUnmeasured"]["resetText"]
    assert "No lint observations" in out["http400AndUnmeasured"]["lintText"]
    assert "Leak count unavailable" in out["http400AndUnmeasured"]["lintText"]
    assert "Nominal" not in json.dumps(out["http400AndUnmeasured"])
    assert "0 leaked pages" not in json.dumps(out["http400AndUnmeasured"])

    assert out["blocked"] != out["http400AndUnmeasured"]
    assert out["http400AndUnmeasured"] != out["connected"]
    assert "Within window" in out["connected"]["resetText"]

    # Guardrails & WebMCP
    assert out["gr"]["default_file_mode"] == "rw"
    assert out["webmcpUndeval"]["evaluatedByServer"] is False
    assert out["webmcpUndeval"]["label"] == "Declared tool risks"
    assert out["webmcpEval"]["evaluatedByServer"] is True
    assert out["webmcpEval"]["deny"] == 1

    # Challenge Drawer
    assert out["chDefault"]["mode_pack"] == "4-core"
    assert out["chFull"]["mode_pack"] == "16-full"
    assert out["chBadMapped"]["mode_pack"] == "4-core"
    assert len(out["prompts"]) == 1

    # Watchdog never fakes nominal on null/disconnected
    assert out["wdNull"]["severity"] == "unknown"
    assert "nominal" not in out["wdNull"]["title"].lower()
    assert out["wdDisc"]["severity"] == "unknown"

    # Rewind preserves transcript on rejection & computes exact server exchange count
    assert out["rewindCount"] == 1
    assert out["turnsAfterFailedRewind"] == 5

    # SIGKV checks ok !== false on HTTP 200
    assert out["sigRes"]["ok"] is False


def test_bucket2_and_p0_01_p0_06_source_invariants():
    lens_js = (REPO_ROOT / "tools" / "spatial_lens" / "app.js").read_text(encoding="utf-8")
    lens_html = (REPO_ROOT / "tools" / "spatial_lens" / "index.html").read_text(encoding="utf-8")
    chronicler_js = (REPO_ROOT / "studio" / "skins" / "chronicler" / "skin.js").read_text(encoding="utf-8")
    code_ide_js = (REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")
    challenge_js = (REPO_ROOT / "studio_v2" / "modules" / "challenge_drawer.js").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "studio_v2" / "app.js").read_text(encoding="utf-8")

    # Spatial Lens starts unbound with zero auto-sync of INITIAL_BRICKS
    assert "this.bricks = {};" in lens_js
    assert "this.turns = [];" in lens_js
    assert "structuredClone(INITIAL_BRICKS)" not in lens_js
    assert "structuredClone(INITIAL_TURNS)" not in lens_js
    assert "syncLiveGpuBus('initial boot')" not in lens_js
    assert "Waiting for workspace connection" in lens_js
    assert "Workspace connected · No bricks mounted · Native GPU mapping unavailable" in lens_js
    assert "Device query failed" in lens_js
    assert "Waiting for page offsets" in lens_js
    assert "num(gpu.total_mib, 97887)" not in lens_js
    assert "num(v.snapshot_capacity, 972)" not in lens_js
    assert "WARMIND-Qwen4 · SM120 Blackwell" not in lens_html
    assert "109,888-page" not in lens_html

    # P0-01 Blind Reader verification
    assert "horizon_immutable !== true" in chronicler_js
    assert "strip_summaries !== true" in chronicler_js

    # P0-06 Code IDE Excise Page offset gate
    assert "Waiting for page offsets" in code_ide_js
    assert "page_spans_authoritative === true" in code_ide_js

    # P0-08 Challenge Drawer never substitutes Go
    assert "Prepared · awaiting review" in challenge_js
    assert "Go (Blind CrossCheck Prepared)" not in challenge_js

    # P0-07 Approval caller wired in Studio v2
    assert "api.resolveApproval" in app_js
    assert "renderApprovalsChrome" in app_js
