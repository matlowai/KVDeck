"""Production Chimera parser → audio queue → Studio SSE event → canonical JS handler.

Replay bounded provider response shapes on loopback, without model weights or live services.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.cockpit_actions import voice_session
from kvlink.studio.cockpit_voice import extract_cockpit_calls
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

ROOT = Path(__file__).resolve().parents[1]


def tool(name="cockpit.briefing", args="{}"):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def packet(calls):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": calls},
                         "finish_reason": "tool_calls"}]}


def test_provider_calls_closed_to_malformed_or_ambiguous_batches():
    good = packet([tool()])
    assert extract_cockpit_calls([json.dumps(good)]) == [
        {"name": "cockpit.briefing", "arguments": {}, "safe_on_barge_in": True}
    ]
    assert extract_cockpit_calls([json.dumps({"tool_calls": [{"name": "cockpit.list_queue", "arguments": {}}]})])
    for bad in [
        tool("cockpit.unknown"), tool("ui.open_file"), tool(" cockpit.briefing"),
        tool(args='{"depth":"glance","depth":"full"}'), tool(args='{"depth":"invalid"}'),
        tool(args='{"dry_run":false}'), tool(args="[]"), tool(args='{"depth":'),
        tool("cockpit.resolve_inbox", {"ref": "#1", "choice": "accept", "rationale": ""}),
        tool("cockpit.agent_bridge", {"action": "follow_up", "target": "peer", "note": "<think>hidden"}),
        tool("cockpit.reprioritize_item", '{"ram_gb":NaN,"action":"pause_new_dispatch","lane":"box0:0"}'),
        {"name":"cockpit.briefing", "arguments":{}, "actor":"human"}, None,
    ]:
        assert extract_cockpit_calls([json.dumps(packet([tool(), bad]))]) == []
    for bad in [{"text":json.dumps(good)}, {"choices":[{"message":{"reasoning_content":json.dumps(good)}}]},
                {"choices":good["choices"]*2}, {"choices":[{**good["choices"][0],"finish_reason":"length"}]}]:
        assert extract_cockpit_calls([json.dumps(bad)]) == []
    assert extract_cockpit_calls([json.dumps(good), "invalid"], streamed=True, done=True) == []
    assert extract_cockpit_calls([json.dumps({"tool_calls":[tool()]})], streamed=True) == []


@pytest.fixture
def boundary(tmp_path):
    responses = queue.Queue()
    spoken = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_body(self, payload, mime="application/json"):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.send_body({"data":[{"id":"meta-models/Muse-Glimmer-1.5-30B-NVFP4"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/ear/project":
                self.send_body({"ok": True, "num_tokens": 4, "hidden_size": 6656,
                                "precomputed_embeddings_b64": base64.b64encode(bytes(4*6656*2)).decode()})
            elif self.path == "/generate" and "Repeat the spoken sentence" in json.dumps(body):
                self.send_body({"text": "Words he heard.", "output_ids": [9]})  # writing the turn down, after it
            elif self.path == "/generate":
                data = responses.get_nowait()
                if isinstance(data, list):
                    sse = "".join("data: " + json.dumps(row) + "\n\n" for row in data)
                    self.send_body((sse + "data: [DONE]\n\n").encode(), "text/event-stream")
                else:
                    self.send_body(data)
            elif self.path == "/v1/mouth/speak":
                spoken.append(body["text"])
                self.send_body({"ok":True, "pcm16_b64":base64.b64encode(bytes(960)).decode(), "sample_rate":24000})
            else:
                self.send_error(404)

    def start(server):
        threading.Thread(target=server.serve_forever, args=(.01,), daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    base = start(upstream)
    ws = tmp_path / "workspace"
    (ws / ".lab_ops").mkdir(parents=True)
    snapshot = {"schema":"kvdeck.mission_control.v1", "generation":1, "waiting_human":[
        {"decision_id":"review", "title":"Review recording", "allowed_choices":["accept","reject","defer"]}]}
    (ws / ".lab_ops/mission_control_v1.json").write_text(json.dumps(snapshot))
    guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(workspace_root=ws, state_dir=tmp_path/"state", guardrails=guard,
                          adapter=OpenAIFallbackAdapter(base_url=base, default_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
                          studio_ui_dir=ROOT/"studio", auto_persist=False)
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="live",
                           chimera_ear_url=base+"/v1/ear/project", chimera_mouth_url=base+"/v1/mouth/speak",
                           chimera_igor_audio_url=base+"/generate")
    try:
        yield srv, kernel, start(srv), responses, spoken
    finally:
        for server in [srv, upstream]:
            server.shutdown()
            server.server_close()


def dispatch_in_js(event, url, token):
    script = """
      import fs from 'node:fs';
      import assert from 'node:assert/strict';
      const {event,url,token}=JSON.parse(fs.readFileSync(0,'utf8'));
      globalThis.window={__STUDIO_HUMAN_TOKEN__:token};
      const realFetch=globalThis.fetch;
      globalThis.fetch=(p,options)=>realFetch(new URL(p,url),options);
      const {createCockpitTools}=await import('./studio_v2/modules/cockpit_tools.js');
      const {api}=await import('./studio_v2/modules/api_client.js');
      const tools=createCockpitTools({cockpit:{setManifest(){},snapshot:()=>api.getMissionControlSnapshot()},normalize:x=>x});
      await tools.dispatch(event);
      assert.equal(tools.descriptors().length,11);
    """
    subprocess.run(["node","--input-type=module","-e",script], cwd=ROOT, timeout=3, check=True,
                   input=json.dumps(dict(event=event,url=url,token=token)), text=True)


def test_structured_audio_to_kernel_to_browser_and_pending_gate(boundary, tmp_path):
    server, kernel, url, responses, spoken = boundary
    events = kernel.subscribe_events()

    async def run():
        session = voice_session(server.chimera, kernel, None)
        session.chunk_delay_s = 0

        async def turn(payload):
            responses.put(payload)
            await session.commit_utterance(pcm16_override=bytes(5120), wait_for_completion=True)
            assert responses.empty()
            return session.turn_history[-1]

        def next_event(key):
            while True:
                kind, event = events.get(timeout=1)
                if kind == key:
                    return event

        try:
            plain = "A plain response."
            result = await turn({"text":plain, "output_ids":[41,42]})
            assert result["say"] == plain and not session._in_flight_tools
            fragments = [
                {"choices":[{"index":0,"delta":{"role":"assistant","content":"<thi"}}]},
                {"choices":[{"index":0,"delta":{"content":"nk>PRIVATE</think><say>Checking.</say>",
                     "tool_calls":[{"id":"call_a","index":0,"type":"function",
                                    "function":{"name":"cockpit.brie","arguments":'{"dep'}}]}}]},
                {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{
                    "name":"fing","arguments":'th":"glance"}'}}]},"finish_reason":"tool_calls","token_ids":[51,52]}]},
                {"choices":[],"usage":{"completion_tokens":2}},
            ]
            result = await turn(fragments)
            assert result["say"] == "Checking."
            event = await asyncio.to_thread(next_event, "webmcp_dispatch")
            assert event["name"] == "cockpit.briefing" and event["arguments"] == {"depth":"glance"}
            await asyncio.to_thread(dispatch_in_js, event, url, kernel.guardrails.human_token)
            await asyncio.wait_for(session._tool_queue.join(), 1)
            receipt, = session.drain_completed_tool_results()
            assert receipt["ok"] is True
            assert "awaiting review" in receipt["result"]["spoken_summary"]
            # A complete but invalid mixed batch cannot dispatch a valid subset.
            await turn(packet([tool(), tool("unknown.call")]))
            assert not session._in_flight_tools and not session.drain_completed_tool_results()
            request = {"ref":"review","choice":"accept","rationale":"Read the evidence."}
            await turn(packet([tool("cockpit.resolve_inbox", json.dumps(request))]))
            await asyncio.wait_for(session._tool_queue.join(), 1)
            held, = session.drain_completed_tool_results()
            assert held["safe_on_barge_in"] is False
            assert held["result"]["needs_confirmation"] and not held["ok"]
            assert len(kernel.pending_approvals) == 1
            assert not (kernel.workspace_root / ".lab_ops/mission_control_decisions.jsonl").exists()
            assert spoken and all("PRIVATE" not in text and "cockpit." not in text for text in spoken)
            path = tmp_path / "state/chimera_direct_audio_audit.jsonl"
            log = [json.loads(line) for line in path.read_text().splitlines()]
            log = [row for row in log if row.get("route") != "recording_question"]
            assert log[0]["raw_content"] == plain and log[0]["token_ids"] == [41,42]
            assert [json.loads(line) for line in log[1]["tool_wire"]] == fragments
            assert log[1]["token_ids"] == [51,52] and log[3]["raw_response"]["choices"]
            assert os.stat(path).st_mode & 0o077 == 0
        finally:
            kernel.unsubscribe_events(events)
            await session.close()

    asyncio.run(run())
