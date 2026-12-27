"""Use the production file provider, double normalization and v2 rendering helpers."""
import json
import subprocess
from pathlib import Path

from kvlink.studio.mission_control_plugin import build_default_mission_control_registry
from kvlink.studio.cockpit_observations import quality_receipts

ROOT = Path(__file__).resolve().parents[1]


def test_render_context_real_file_projection_and_html(tmp_path):
    lab = tmp_path / ".lab_ops"
    lab.mkdir()
    task = dict(id="one", lane="blackforge:1", status="queued", provenance="live_render",
                skip_reasons=[{"code": "sniff_first_required"}])
    snap = {
        "generation": 435,
        "focus": {"mode":"ship_focus", "arcs":["arc3_h3_motion"], "p0_ram_shield":False,
                  "note":"<think>omit this</think>One clip first.", "updated_utc":"2026-12-21T06:56:23Z"},
        "residents": {
            "igor_sglang_box0_gpu1":{"state":"resident","port":18820,"ram_gb":8,"vram_gb":30.6,
                                     "lane":"box0:1","restore_cmd":"do not project","health_url":"private"},
            "flare_qwen4_gpu0":{"state":"evicted","port":0,"ram_gb":0,"vram_gb":0},
        },
        "queue_lanes":[{"lane":task["lane"],"tasks":[task]}],
        "ready_frontier":[task],
        "recent_done":[{"id":"kv_experiment","title":"KV quality","summary":"Arm A TRUE_KILL. Arm B PROMOTE."}],
    }
    queue = dict(generation=435, items=[
        {**task,"clip_budget":1,"requested_clip_budget":4,"effective_clip_budget":1,"sniff_clamped":True},
        {"id":"t259","stage":"kv_quality_tricks","status":"done","title":"Gate",
         "result_summary":"HIDDEN_WIN_RESCUED for the bounded arm."},
    ])
    (lab/"mission_control_v1.json").write_text(json.dumps(snap))
    (lab/"work_queue.json").write_text(json.dumps(queue))
    reg = build_default_mission_control_registry(tmp_path)
    live = reg.snapshot()
    assert live["focus"]["note"] == "One clip first."
    assert live["focus"]["p0_ram_shield"] is False
    assert live["residents"]["igor_sglang_box0_gpu1"]["vram_gb"] == 30.6
    assert "port" not in live["residents"]["flare_qwen4_gpu0"]
    assert live["residents"]["flare_qwen4_gpu0"]["ram_gb"] == 0
    for row in [live["ready_frontier"][0], live["queue_lanes"][0]["tasks"][0]]:
        assert row["clip_budget"] == row["effective_clip_budget"] == 1
        assert row["sniff_first_required"] and row["sniff_clamped"]
    assert {r["label"] for r in live["quality_receipts"]} == {"PROMOTE","HIDDEN_WIN_RESCUED","TRUE_KILL"}
    assert all(k not in json.dumps(live) for k in ("omit this","restore_cmd","health_url","do not project"))

    script = """
      import assert from 'node:assert/strict';
      import fs from 'node:fs';
      import {clipGuard,dispatchContext,qualityView} from './studio_v2/modules/cockpit_context.js';
      const s=JSON.parse(fs.readFileSync(0,'utf8'));
      const panel=dispatchContext(s);
      for(const text of ['Ship focus','arc3_h3_motion','Off','30.6','18820','evicted','Port unavailable'])
        assert.ok(panel.includes(text));
      assert.ok(!panel.includes(':0</span>'));
      assert.equal(dispatchContext({}),''); // nothing reported, nothing shown
      const guard=clipGuard(s.ready_frontier[0],s.queue_lanes[0].tasks[0]);
      for(const term of ['Requested 4','Effective 1','One-clip check required','Clamped']) assert.ok(guard.includes(term));
      assert.equal(clipGuard({provenance:'silicon_gate',clip_budget:3}),"");
      assert.ok(clipGuard({provenance:'live_render'}).includes('—'));
      assert.ok(!qualityView(s).includes('data-cp="decision"'));
      assert.ok(qualityView(s).includes("TRUE_KILL · 1"));
      assert.ok(!qualityView({}).includes('PROMOTE'));
    """
    subprocess.run(["node","--input-type=module","-e",script],text=True,input=json.dumps(live),
                   cwd=ROOT, check=True, timeout=4)

    # A fresh projection can race an earlier or later queue generation.
    queue["generation"] += 1
    (lab/"work_queue.json").write_text(json.dumps(queue))
    old = reg.snapshot()["ready_frontier"][0]
    assert "clip_budget" not in old and old["sniff_first_required"]
    snap["ready_frontier"][0]["clip_budget"] = 2
    (lab/"mission_control_v1.json").write_text(json.dumps(snap))
    assert reg.snapshot()["ready_frontier"][0]["clip_budget"] == 2


def test_no_verdict_from_note_negation_product_name_or_relative_alias():
    base = {"id":"t255","title":"KV quality"}
    for label in ("PROMOTED","TRUE_KILLING","HIDDEN_WIN_RESCUED_2","do not PROMOTE",
                  "PROMOTE?","<think>PROMOTE</think>","promote","HOLD"):
        assert quality_receipts([{**base,"summary":label}]) == []
    assert not quality_receipts([{**base,"notes":"PROMOTE"}])
    assert not quality_receipts([{**base,"summary":"PROMOTE","provenance":"synthetic"}])
    assert not quality_receipts([{"id":"kvdeck_t285","arc":"arc5_etm","title":"KVDeck","summary":"PROMOTE"}])
    result = quality_receipts([{**base,"summary":"PROMOTE arm A. TRUE_KILL arm B. PROMOTE arm C."}])
    assert len(result) == 2 and all(r["label"] in r["excerpt"] for r in result)
