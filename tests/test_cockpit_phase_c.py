"""Isolated CPU boundary checks using the Studio server, guardrails and dispatcher."""

import asyncio
import json
import shutil
from kvlink.chimera.direct_audio_ws_server import DirectAudioSkydiveSession
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvlink.studio.cockpit_actions import voice_session
from kvlink.studio.cockpit_telemetry import benchmark_receipts
from test_cockpit_phase_b_real_contract import _make_server, _http_req

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cockpit")
    # Replay the producer's public field layout. No live scheduler or device.
    queue = dict(id="t250", title="KVB3 verification", status="queued",
                 lane="box0:0", tier="P1_HIGH", priority_score=870, slot_ref="#1")
    snapshot = dict(generation=1, waiting_human=[
        dict(id="review", title="Review evidence", allowed_choices=["defer", "reject"]),
        dict(id="verdict", title="Confirm verdict")], ready_frontier=[queue])
    server, kernel, guards, ops = _make_server(folder, snapshot, wq_payload={"generation": 1, "items": [queue]})
    (ops / "heartbeat.json").write_text(json.dumps({"data": {
        "timestamp": "2026-12-21T06:57:44Z",
        "host_memory": {"mem_available_gb": 42.47, "mem_total_gb": 91.7},
        "http_endpoints": [{"name": "igor_sglang_box0_gpu1", "gpu_id": "box0:1", "ok": True}]
    }}))

    def request(path, body=None):
        status, _, data = _http_req(*server.server_address, "POST" if body is not None else "GET",
                                    "/api/" + path, headers={"X-Studio-Human-Token": guards.human_token}, body=body)
        return status, json.loads(data)
    try:
        yield request, kernel, server, ops
    finally:
        server.shutdown()
        server.server_close()


def preview(request, name, **args):
    return request("mission_control/cockpit/prepare", {"name": "cockpit." + name, "arguments": args})


def approve(request, p, **changes):
    body = {k: p[k] for k in ("call_id", "approval_id", "args_sha256")}
    return request("studio/approval", {**body, "approved": True, **changes})


def test_wire_preview_rejects_late_or_wrong_target(studio):
    request, kernel, _, ops = studio
    status, snap = request("mission_control/snapshot")
    assert status == 200 and snap["fleet_health"]["host_ram"]["available_gib"] == 42.47
    assert snap["local_llms"][0]["gpu_id"] == "box0:1"
    coll = snap["collections"]["waiting_human"]
    args = dict(ref="#1", choice="defer", rationale="Review later")
    assert preview(request, "resolve_inbox", **args)[0] == 409
    args.update(list_id=coll["list_id"], list_revision=coll["list_revision"])
    assert preview(request, "resolve_inbox", **{**args, "choice": "accept"})[0] == 409
    status, p = preview(request, "resolve_inbox", **args)
    assert status == 200 and p["needs_confirmation"] and p["arguments"]["decision_id"] == "review"
    assert not (ops / "mission_control_decisions.jsonl").exists()
    assert approve(request, p, args_sha256="0"*64)[0] == 400
    status, result = approve(request, p)
    assert status == 200 and result["receipt"]["delivery_state"] == "decision_recorded"
    assert not result["receipt"].get("action_completed")
    assert approve(request, p)[0] == 400
    assert len((ops / "mission_control_decisions.jsonl").read_text().splitlines()) == 1
    _, late = preview(request, "resolve_inbox", ref="verdict", choice="reject", rationale="Hold")
    kernel.pending_approvals[late["approval_id"]]["expires_at"] = time.time()-1
    assert approve(request, late)[0] == 409


def test_benchmark_receipts_keep_rates_distinct_and_reject_relative_counts():
    rows = benchmark_receipts({"items": [
        {"status": "done", "id": "t251", "result_summary":
         "Table 251 C8 Igor. Arm A 124.80 tok/s. Arm C 941.44 tok/s. Cutoffs=0/24."},
        {"status": "done", "id": "t260", "result_summary":
         "T260 COMPLETE (88/88 C8 Igor calls, 0 cutoffs). MeanGen -25.25%."},
        {"status": "done", "id": "t261", "result_summary":
         "Part 1 MeanGen=417. Part 2 MeanGen 1118.5 (-28.7% vs base)."},
        {"status": "running", "id": "not_a_receipt", "result_summary": "C8"},
    ]})
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"t251", "t260", "t261"}
    assert by_id["t261"]["mean_gen"] is None
    assert by_id["t251"]["rates"] == [124.8, 941.44]
    assert by_id["t251"]["cutoffs"] == by_id["t260"]["cutoffs"] == 0
    assert by_id["t260"]["mean_gen"] is None
    assert by_id["t260"]["max_gen"] is None


def test_queue_preview_and_confirm(studio):
    request, _, _, ops = studio
    db = ops / "work_queue.json"
    before = db.read_bytes()
    args = dict(action="bump", item_id="t250", tier="P0_CRITICAL", score=955)
    assert request("mission_control/queue/action", {**args, "dry_run": True})[0] == 400
    status, p = preview(request, "reprioritize_item", **args)
    assert status == 200 and db.read_bytes() == before
    status, res = approve(request, p)
    assert status == 200 and res["receipt"]["applied_local"]
    assert json.loads(db.read_text())["items"][0]["priority_score"] == 955
    # Writer advanced, but the old projection is still on disk.
    _, late = preview(request, "reprioritize_item", **args)
    stale, result = approve(request, late)
    assert stale == 409 and result["error_code"] == "REVISION_CHANGED"


def test_direct_audio_runner_dispatches_to_owner(studio):
    _, kernel, server, _ = studio

    async def exercise():
        session = voice_session(server.chimera, kernel, "voice-tab")
        req = SimpleNamespace(tool_name="cockpit.briefing", arguments={})
        run = asyncio.create_task(session._tool_runner_fn(req))
        for _ in range(100):
            with kernel._lock:
                pending = list(kernel._pending_webmcp)
            if pending:
                break
            await asyncio.sleep(.003)
        assert pending
        assert not kernel.submit_webmcp_result(pending[0], {}, owner_id="other-tab")["ok"]
        result = {"ok": True, "spoken_summary": "Review pending."}
        assert kernel.submit_webmcp_result(pending[0], result, owner_id="voice-tab")["ok"]
        assert await run == result

    asyncio.run(exercise())


def test_cancelled_voice_delivery_requeues_receipt_without_reexecuting():
    async def run():
        entered = asyncio.Event()
        calls = []

        async def tool(req):
            calls.append(req.tool_name)
            return {"ok": True}

        async def brain(ctx):
            entered.set()
            await asyncio.Event().wait()

        s = DirectAudioSkydiveSession(session_id="cockpit-interrupt", brain_turn_fn=brain, tool_runner_fn=tool)
        try:
            tid = await s.enqueue_tool_call("cockpit.briefing")
            await s._tool_queue.join()
            await s.commit_utterance(pcm16_override=bytes(5120))
            await asyncio.wait_for(entered.wait(), timeout=0.5)
            await s.handle_barge_in()
            assert [r["tool_id"] for r in s.drain_completed_tool_results()] == [tid]
            assert calls == ["cockpit.briefing"]
            assert s.drain_completed_tool_results() == []
        finally:
            await s.close()

    asyncio.run(run())


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required for browser module replay")
def test_real_manifest_browser_validation_and_scoped_selection(studio):
    request, _, _, _ = studio
    _, snap = request("mission_control/snapshot")
    code = """
      import {validate,resolveRef,briefing,freshness} from './studio_v2/modules/cockpit_tools.js';
      import assert from 'node:assert/strict';
      import fs from 'node:fs';
      const {m,s}=JSON.parse(fs.readFileSync(0,'utf8'));
      const {createCockpitTools}=await import('./studio_v2/modules/cockpit_tools.js');
      globalThis.fetch=async () => new Response(JSON.stringify(m));
      const tools=createCockpitTools({cockpit:{setManifest(){}, snapshot:async()=>s}, normalize:v=>v});
      await tools.load();
      assert.equal(tools.descriptors().length,11);
      assert.ok((await tools.execute('cockpit.briefing',{})).ok);
      const schema=m.tools.find(x=>x.name==='cockpit.reprioritize_item').inputSchema;
      assert.equal(validate(schema,{action:'pause_new_dispatch'}),false);
      assert.equal(validate(schema,{action:'pause_new_dispatch',lane:'box0:1'}),true);
      assert.equal(validate(schema,{action:'pause_new_dispatch',lane:'box0:1',dry_run:'false'}),false);
      const list=s.collections.waiting_human;
      assert.equal(resolveRef(s,'waiting_human','#1',list).id,'review');
      assert.throws(()=>resolveRef(s,'waiting_human','#1',{...list,list_revision:'old'}));
      assert.equal(freshness(null).stale,true);
      assert.ok(!briefing(s).includes('<think>'));
    """
    subprocess.run(["node", "--input-type=module", "-e", code], cwd=ROOT, text=True,
                   input=json.dumps({"m": request("mission_control/cockpit/manifest")[1], "s": snap}), check=True)
