"""Phase B Real-Contract CPU Fixtures for KVDeck Studio v2 Cockpit Backend (< 2 s, zero GPU)."""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import os
import stat
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import pytest

from kvlink.chimera.direct_audio_ws_server import DirectAudioSkydiveSession
from kvlink.studio.cockpit_contract import (
    COCKPIT_MANIFEST_VERSION,
    COCKPIT_NAMESPACE,
    COCKPIT_TOOL_NAMES,
    resolve_cockpit_action_risk,
    resolve_scoped_ordinal,
    sanitize_spoken_summary,
    validate_cockpit_tool_args,
)
from kvlink.studio.cockpit_telemetry import build_task_lineage
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.mission_control_plugin import MISSION_CONTROL_SCHEMA
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _http_req(host: str, port: int, method: str, path: str, *, headers: Optional[dict[str, str]] = None, body: Any = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        hdrs = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8") if not isinstance(body, (bytes, bytearray)) else bytes(body)
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _make_server(tmp_path: Path, snap_payload: dict[str, Any], *, wq_payload: Optional[dict[str, Any]] = None):
    ws = tmp_path / "ws"
    lab_ops = ws / ".lab_ops"
    lab_ops.mkdir(parents=True)
    (lab_ops / "mission_control_v1.json").write_text(json.dumps(snap_payload), encoding="utf-8")
    if wq_payload is not None:
        (lab_ops / "work_queue.json").write_text(json.dumps(wq_payload), encoding="utf-8")
    etm_seed = tmp_path / "secure_etm" / "hitl_etm_seeds.jsonl"
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(workspace_root=ws, guardrails=guardrails, state_dir=tmp_path / "state", studio_ui_dir=REPO_ROOT / "studio", auto_persist=False)
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo", mission_control_etm_seed=etm_seed)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, kernel, guardrails, lab_ops


def test_contract_manifest_validation_risk_and_scoped_ordinals() -> None:
    assert len(COCKPIT_TOOL_NAMES) == 11
    assert COCKPIT_MANIFEST_VERSION == "1.0.0"
    assert COCKPIT_NAMESPACE == "cockpit"

    # Strict schema validation: unknown keys, strict booleans, bounded ints
    ok, _ = validate_cockpit_tool_args("cockpit.list_inbox", {"include_resolved": False, "limit": 10})
    assert ok is True
    ok_bad_key, err = validate_cockpit_tool_args("cockpit.list_inbox", {"unknown_extra": 1})
    assert ok_bad_key is False and "additionalProperties" in (err or "")
    ok_bad_bool, err_b = validate_cockpit_tool_args("cockpit.list_inbox", {"include_resolved": "false"})
    assert ok_bad_bool is False and "strict boolean" in (err_b or "")

    # Action-specific risk on cockpit.agent_bridge (read ONLY for validated status!)
    r_status = resolve_cockpit_action_risk("cockpit.agent_bridge", {"action": "status"})
    assert r_status["risk"] == "read_ui" and r_status["tier"] == "auto"
    r_status_bad = resolve_cockpit_action_risk("cockpit.agent_bridge", {"action": "status", "extra": 1})
    assert r_status_bad["risk"] == "mutate" and r_status_bad["tier"] == "confirm"
    for write_act in ("ack", "follow_up", "steer", "interrupt"):
        r_w = resolve_cockpit_action_risk("cockpit.agent_bridge", {"action": write_act, "target": "astra", "note": "hi"})
        assert r_w["risk"] == "mutate" and r_w["tier"] == "confirm"

    # Scoped ordinal resolution: fail closed 409 REVISION_CHANGED with up to 3 scoped candidates
    items = [
        {"decision_id": "dec-1", "slot_ref": "#1", "title": "Merge feature A"},
        {"decision_id": "dec-2", "slot_ref": "#2", "title": "Merge feature B"},
    ]
    hit = resolve_scoped_ordinal(
        "#1", items, collection="waiting_human", provider_id="lab_ops",
        list_id="lab_ops:waiting_human", list_revision="lrev_cur",
        expected_list_id="lab_ops:waiting_human", expected_list_revision="lrev_cur",
    )
    assert hit["ok"] is True and hit["item"]["decision_id"] == "dec-1"

    stale = resolve_scoped_ordinal(
        "#1", items, collection="waiting_human", provider_id="lab_ops",
        list_id="lab_ops:waiting_human", list_revision="lrev_cur",
        expected_list_id="lab_ops:waiting_human", expected_list_revision="lrev_old",
    )
    assert stale["ok"] is False
    assert stale["status_code"] == 409
    assert stale["error_code"] == "REVISION_CHANGED"
    assert len(stale["candidates"]) == 2
    assert stale["candidates"][0]["list_revision"] == "lrev_cur"

    # Spoken summary strips <think> and HTML cleanly
    spoken = sanitize_spoken_summary("<b>Alert</b> <think>secret chain</think> Item 1 ready <think>unclosed")
    assert "<think>" not in spoken and "<b>" not in spoken and "secret" not in spoken
    assert "Alert" in spoken and "Item 1 ready" in spoken


def test_flat_snapshot_artifacts_media_session_rfc9110_and_stale_symlink(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    clip = media_dir / "clip_a.mp4"
    clip_bytes = b"FTYPMP4_HEADER_" + bytes(range(256)) * 4  # 1039 bytes
    clip.write_bytes(clip_bytes)
    clip_sha = hashlib.sha256(clip_bytes).hexdigest()

    # Symlink target inside media_dir pointing to another file -> must fail closed 403!
    secret_target = tmp_path / "outside.mp4"
    secret_target.write_bytes(b"SECRET_SYMLINK_PAYLOAD")
    sym_clip = media_dir / "escape.mp4"
    os.symlink(secret_target, sym_clip)

    snap_in = {
        "schema": MISSION_CONTROL_SCHEMA,
        "generation": 7,
        "waiting_human": [
            {
                "decision_id": "dec-media-1",
                "title": "Review Clip A",
                "prompt": f"Inspect render | Artifacts: {clip}",
                "cutoff_t0": "2026-12-21T02:00:00Z",
                "routing_hint": "Merge on accept",
                "parent_id": "parent-0",
                "tier": "P0_CRITICAL",
                "priority_score": 990,
                "artifacts": [
                    {
                        "artifact_id": "art_clip_a",
                        "local_path": str(clip),
                        "display_name": "clip_a.mp4",
                        "metrics": [{"name": "staircase_4f", "value": 1.08, "unit": "x"}],
                        "alt_text": "Clip A render preview",
                    },
                    {
                        "artifact_id": "art_symlink_bad",
                        "local_path": str(sym_clip),
                        "display_name": "escape.mp4",
                    },
                ],
            }
        ],
        "ready_frontier": [
            {"id": "q-run", "title": "[RUNNING] Active GPU job", "status": "running", "lane": "blackforge:1", "tier": "P0_CRITICAL", "priority_score": 995},
            {"id": "q-wait", "title": "[QUEUED] Queued job", "status": "queued", "lane": "blackforge:1", "tier": "P1_HIGH", "priority_score": 800},
        ],
        "recent_done": [
            {"id": "done-1", "title": "Earlier job", "outcome": "hold", "finished_utc": "2026-12-21T01:00:00Z"},
        ],
    }

    srv, _, guardrails, _ = _make_server(tmp_path, snap_in)
    try:
        port = srv.server_address[1]
        tok = guardrails.human_token
        h_auth = {"X-Studio-Human-Token": tok}

        # 1. Flat snapshot preserves typed artifacts through BOTH normalizations & leaks ZERO paths
        st, _, raw = _http_req("127.0.0.1", port, "GET", "/api/mission_control/snapshot", headers=h_auth)
        assert st == 200
        snap = json.loads(raw.decode("utf-8"))
        assert snap["schema"] == MISSION_CONTROL_SCHEMA
        assert snap["schema_version"] == "1.1.0"
        assert snap["generation"] == 7
        assert snap["observed_utc"] is None  # Missing timestamp stays None (never fabricated!)
        assert snap["revision"].startswith("rev_")
        assert snap["summary"]["ready_count"] == 1  # Running job NOT conflated into ready_count!
        assert snap["summary"]["running_count"] == 1
        assert snap["recent_done"][0]["outcome"] == "hold"
        assert len(snap["queue_lanes"]) == 1
        assert snap["queue_lanes"][0]["running_ids"] == ["q-run"]

        w0 = snap["waiting_human"][0]
        assert w0["slot_ref"] == "#1"
        assert w0["routing_hint"] == "Merge on accept"
        assert w0["parent_id"] == "parent-0"
        assert w0["allowed_choices"] == ["accept", "reject", "defer"]
        assert str(tmp_path) not in json.dumps(snap)  # ZERO local filesystem paths on wire!
        art0 = w0["artifacts"][0]
        assert art0["artifact_id"] == "art_clip_a"
        assert art0["sha256"] == clip_sha
        assert art0["size_bytes"] == len(clip_bytes)
        assert art0["media_type"] == "video/mp4"
        assert "local_path" not in art0

        # 2. Manifest endpoint returns 11 canonical verbs
        st_m, _, raw_m = _http_req("127.0.0.1", port, "GET", "/api/mission_control/cockpit/manifest", headers=h_auth)
        assert st_m == 200
        manifest = json.loads(raw_m.decode("utf-8"))
        assert manifest["manifest_version"] == "1.0.0"
        assert manifest["tool_count"] == 11

        # 3. Media session requires human principal, sets HttpOnly SameSite=Strict cookie, zero token in URL
        st_unauth, _, _ = _http_req("127.0.0.1", port, "POST", "/api/mission_control/media/session", body={})
        assert st_unauth == 403
        st_sess, sess_hdrs, raw_sess = _http_req("127.0.0.1", port, "POST", "/api/mission_control/media/session", headers=h_auth, body={})
        assert st_sess == 200
        set_cookie = sess_hdrs.get("set-cookie", "")
        assert "HttpOnly" in set_cookie and "SameSite=Strict" in set_cookie and "Path=/api/mission_control/media" in set_cookie
        cookie_pair = set_cookie.split(";", 1)[0]
        sess_body = json.loads(raw_sess.decode("utf-8"))
        assert sess_body["selector_count"] == 1  # Symlink artifact excluded from session!
        sel = sess_body["selectors"][0]
        assert tok not in sel["url"] and str(tmp_path) not in sel["url"]

        # 4. Query token forbidden on /api/mission_control/media
        st_qtok, _, qtok_raw = _http_req("127.0.0.1", port, "GET", f"{sel['url']}&token={tok}")
        assert st_qtok == 403 and json.loads(qtok_raw)["error_code"] == "MEDIA_QUERY_TOKEN_FORBIDDEN"

        # 5. HEAD + GET 200 + 206 closed/suffix/open + 416 + If-Range + multipart ignored
        c_hdr = {"Cookie": cookie_pair}
        st_head, h_hdrs, h_body = _http_req("127.0.0.1", port, "HEAD", sel["url"], headers=c_hdr)
        assert st_head == 200 and h_body == b""
        assert h_hdrs["accept-ranges"] == "bytes"
        assert h_hdrs["etag"] == f'"{clip_sha}"'
        assert h_hdrs["cache-control"] == "private, no-store"
        assert int(h_hdrs["content-length"]) == len(clip_bytes)

        st_full, _, full_body = _http_req("127.0.0.1", port, "GET", sel["url"], headers=c_hdr)
        assert st_full == 200 and full_body == clip_bytes

        st_r1, r1_hdrs, r1_body = _http_req("127.0.0.1", port, "GET", sel["url"], headers={**c_hdr, "Range": "bytes=0-15"})
        assert st_r1 == 206 and r1_body == clip_bytes[:16]
        assert r1_hdrs["content-range"] == f"bytes 0-15/{len(clip_bytes)}"

        st_suf, _, suf_body = _http_req("127.0.0.1", port, "GET", sel["url"], headers={**c_hdr, "Range": "bytes=-12"})
        assert st_suf == 206 and suf_body == clip_bytes[-12:]

        st_416, hdrs_416, _ = _http_req("127.0.0.1", port, "GET", sel["url"], headers={**c_hdr, "Range": "bytes=999999-"})
        assert st_416 == 416 and hdrs_416["content-range"] == f"bytes */{len(clip_bytes)}"

        # If-Range matching strong ETag -> 206; weak/mismatched If-Range -> full 200
        st_ir_ok, _, _ = _http_req("127.0.0.1", port, "GET", sel["url"], headers={**c_hdr, "Range": "bytes=0-7", "If-Range": f'"{clip_sha}"'})
        assert st_ir_ok == 206
        st_ir_bad, _, ir_body = _http_req("127.0.0.1", port, "GET", sel["url"], headers={**c_hdr, "Range": "bytes=0-7", "If-Range": f'W/"{clip_sha}"'})
        assert st_ir_bad == 200 and ir_body == clip_bytes

        # Direct symlink probe via human auth fails closed 403!
        st_sym, _, sym_raw = _http_req("127.0.0.1", port, "GET", "/api/mission_control/media?artifact_id=art_symlink_bad", headers=h_auth)
        assert st_sym == 403 and json.loads(sym_raw)["error_code"] == "FORBIDDEN_MEDIA_PATH"

        # 6. Modifying file on disk invalidates pinned version -> 409 STALE_EVIDENCE before serving bytes!
        clip.write_bytes(clip_bytes + b"_MUTATED")
        st_stale, _, stale_raw = _http_req("127.0.0.1", port, "GET", sel["url"], headers=c_hdr)
        assert st_stale == 409 and json.loads(stale_raw)["error_code"] == "STALE_EVIDENCE"
    finally:
        srv.shutdown()
        srv.server_close()


def test_inbox_idempotency_defer_rate_queue_bridge_and_retro(tmp_path: Path) -> None:
    media_dir = tmp_path / "media2"
    media_dir.mkdir()
    wav = media_dir / "voice.wav"
    wav_bytes = b"RIFF_WAV_TEST_BYTES_0123456789"
    wav.write_bytes(wav_bytes)
    wav_sha = hashlib.sha256(wav_bytes).hexdigest()

    snap_in = {
        "schema": MISSION_CONTROL_SCHEMA,
        "generated_utc": "2026-12-21T02:30:00Z",
        "waiting_human": [
            {
                "decision_id": "dec-gate-1",
                "title": "Approve release merge",
                "cutoff_t0": "2026-12-21T02:20:00Z",
                "artifacts": [{"artifact_id": "art_wav_1", "local_path": str(wav), "display_name": "voice.wav"}],
            }
        ],
        "ready_frontier": [
            {"id": "task-run", "title": "Running job", "status": "running", "lane": "blackforge:1", "tier": "P0_CRITICAL", "priority_score": 990},
            {"id": "task-q1", "title": "Queued job", "status": "queued", "lane": "blackforge:1", "tier": "P2_NORMAL", "priority_score": 500, "parent_id": "task-run", "depends_on": ["dep-x"]},
        ],
    }
    wq_in = {
        "schema_version": 1,
        "generation": 1,
        "items": [
            {"id": "task-run", "lane": "blackforge:1", "tier": "P0_CRITICAL", "priority_score": 990, "status": "running", "provenance": "live_render", "title": "Running job"},
            {"id": "task-q1", "lane": "blackforge:1", "tier": "P2_NORMAL", "priority_score": 500, "status": "queued", "provenance": "real_etm_git", "title": "Queued job", "parent_id": "task-run", "depends_on": ["dep-x"]},
        ],
    }

    srv, _, guardrails, lab_ops = _make_server(tmp_path, snap_in, wq_payload=wq_in)
    (lab_ops / "work_queue_history.jsonl").write_text(
        "\n".join(json.dumps({"ts_utc": f"2026-12-21T02:0{i}:00Z", "event": "add", "task_id": f"t-{i}", "title": f"Task {i}"}) for i in range(5)) + "\n",
        encoding="utf-8",
    )
    try:
        port = srv.server_address[1]
        h_auth = {"X-Studio-Human-Token": guardrails.human_token}

        # 1. rate_media succeeds with live sha256, sets authorizes_gate=False, does NOT resolve inbox gate!
        st_r, _, raw_r = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/media/rate", headers=h_auth,
            body={"artifact_id": "art_wav_1", "evidence_sha256": wav_sha, "verdict": "pass", "tags": ["clean"], "note": "Sounds crisp"},
        )
        assert st_r == 200
        rate_res = json.loads(raw_r)
        assert rate_res["authorizes_gate"] is False
        st_s, _, raw_s = _http_req("127.0.0.1", port, "GET", "/api/mission_control/snapshot", headers=h_auth)
        assert st_s == 200 and json.loads(raw_s)["waiting_human"][0]["resolved"] is False

        # Wrong sha256 -> 409 STALE_EVIDENCE
        st_rs, _, raw_rs = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/media/rate", headers=h_auth,
            body={"artifact_id": "art_wav_1", "evidence_sha256": "0" * 64, "verdict": "fail"},
        )
        assert st_rs == 409 and json.loads(raw_rs)["error_code"] == "STALE_EVIDENCE"

        # 2. resolve_inbox: unknown ID rejected (404), defer stays discoverable, idempotency replay vs 409 conflict
        st_unk, _, raw_unk = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/inbox/resolve", headers=h_auth,
            body={"decision_id": "does-not-exist", "choice": "accept", "rationale": "nope"},
        )
        assert st_unk == 404 and json.loads(raw_unk)["error_code"] == "ITEM_NOT_FOUND"

        st_def, _, raw_def = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/inbox/resolve", headers=h_auth,
            body={"decision_id": "dec-gate-1", "choice": "defer", "rationale": "Check later", "idempotency_key": "k-def-1"},
        )
        assert st_def == 200
        def_res = json.loads(raw_def)
        assert def_res["deferred"] is True and def_res["delivery_state"] == "decision_recorded" and def_res["worker_acknowledged"] is False

        # Deferral stays discoverable (resolved=False, deferred=True)!
        _, _, raw_s2 = _http_req("127.0.0.1", port, "GET", "/api/mission_control/snapshot", headers=h_auth)
        w_after_def = json.loads(raw_s2)["waiting_human"][0]
        assert w_after_def["deferred"] is True and w_after_def["resolved"] is False

        # Replay with same idempotency_key + same op -> original receipt
        st_rep, _, raw_rep = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/inbox/resolve", headers=h_auth,
            body={"decision_id": "dec-gate-1", "choice": "defer", "rationale": "Check later", "idempotency_key": "k-def-1"},
        )
        assert st_rep == 200 and json.loads(raw_rep)["idempotent_replay"] is True and json.loads(raw_rep)["event_id"] == def_res["event_id"]

        # Same idempotency_key + different choice -> 409 IDEMPOTENCY_CONFLICT
        st_conf, _, raw_conf = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/inbox/resolve", headers=h_auth,
            body={"decision_id": "dec-gate-1", "choice": "accept", "rationale": "Different", "idempotency_key": "k-def-1"},
        )
        assert st_conf == 409 and json.loads(raw_conf)["error_code"] == "IDEMPOTENCY_CONFLICT"

        # 3. Queue actions: pause_new_dispatch, cancel running rejected (409), cancel queued succeeds (200)
        st_p, _, _ = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/queue/action", headers=h_auth,
            body={"action": "pause_new_dispatch", "lane": "blackforge:1", "notes": "Cooling check"},
        )
        assert st_p == 200
        st_cr, _, raw_cr = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/queue/action", headers=h_auth,
            body={"action": "cancel_queued", "item_id": "task-run"},
        )
        assert st_cr == 409 and json.loads(raw_cr)["error_code"] == "CANNOT_CANCEL_NON_QUEUED"
        st_cq, _, _ = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/queue/action", headers=h_auth,
            body={"action": "cancel_queued", "item_id": "task-q1"},
        )
        assert st_cq == 200

        # 4. Bridge action ack persists disposition
        st_ba, _, raw_ba = _http_req(
            "127.0.0.1", port, "POST", "/api/mission_control/bridge/action", headers=h_auth,
            body={"action": "ack", "msg_id": "ASTRA-023", "seq": 23, "content_digest": "a" * 64, "disposition": "acted", "note": "Implemented Phase B"},
        )
        assert st_ba == 200 and json.loads(raw_ba)["ok"] is True
        assert (lab_ops / "bridge_dispositions.json").is_file()

        # 5. Retro cursor pagination + lineage distinguishing parent_id vs depends_on
        st_ret, _, raw_ret = _http_req("127.0.0.1", port, "GET", "/api/mission_control/retro?task_id=task-q1&last=2", headers=h_auth)
        assert st_ret == 200
        ret = json.loads(raw_ret)
        assert len(ret["retro_recent"]) == 2 and ret["next_cursor"] == "3"
        assert [a["id"] for a in ret["lineage"]["ancestors_to_task"]] == ["task-run", "task-q1"]
        assert ret["lineage"]["depends_on"] == ["dep-x"]
    finally:
        srv.shutdown()
        srv.server_close()

    # Lineage missing_parent & cycle flags
    cyc = build_task_lineage([{"id": "a", "parent_id": "b"}, {"id": "b", "parent_id": "a"}], "a")
    assert cyc["cycle_detected"] is True
    miss = build_task_lineage([{"id": "child", "parent_id": "ghost"}], "child")
    assert miss["missing_parent"] is True


def test_approval_strict_bool_kernel_namespace_timeout_owner_and_voice_error(tmp_path: Path) -> None:
    srv, kernel, guardrails, _ = _make_server(tmp_path, {"schema": MISSION_CONTROL_SCHEMA, "waiting_human": []})
    try:
        port = srv.server_address[1]
        h_auth = {"X-Studio-Human-Token": guardrails.human_token}

        # 1. Built-in cockpit namespace protected against external skins + validate before replace
        assert "cockpit.briefing" in kernel.webmcp_tools and kernel.webmcp_tools["cockpit.briefing"]["skin_id"] == "studio_core"
        res_ext = kernel.register_webmcp_tools("rogue_skin", [{"name": "cockpit.resolve_inbox", "description": "hijack"}], declared_namespaces=["cockpit"])
        assert res_ext["registered"] == [] and len(res_ext["blocked"]) == 1 and kernel.webmcp_tools["cockpit.resolve_inbox"]["skin_id"] == "studio_core"

        # 2. Action-specific risk in kernel.dispatch_tool_call: agent_bridge write -> confirm
        pending = kernel.dispatch_tool_call("cockpit.agent_bridge", {"action": "steer", "target": "astra", "note": "focus"}, actor="agent", wait_for_approval=False)
        assert pending["ok"] is False and pending["status"] == "pending_approval" and pending["tier"] == "confirm"

        # 3. /api/studio/approval rejects string "false" (never coerces bool("false") == True!)
        st_str, _, raw_str = _http_req("127.0.0.1", port, "POST", "/api/studio/approval", headers=h_auth, body={"approval_id": pending["approval_id"], "approved": "false", "call_id": pending["call_id"], "args_sha256": pending["args_sha256"]})
        assert st_str == 400 and json.loads(raw_str)["error_code"] == "INVALID_APPROVAL_BOOLEAN"
        st_bool, _, raw_bool = _http_req("127.0.0.1", port, "POST", "/api/studio/approval", headers=h_auth, body={"approval_id": pending["approval_id"], "approved": False, "call_id": pending["call_id"], "args_sha256": pending["args_sha256"]})
        assert st_bool == 200 and json.loads(raw_bool)["status"] == "rejected"

        # 4. UI ack timeout fails closed with ok=False and code=UI_ACK_TIMEOUT
        timeout_res = kernel.dispatch_tool_call("cockpit.briefing", {"depth": "glance"}, actor="agent", webmcp_timeout_s=0.05)
        assert timeout_res["ok"] is False and timeout_res["code"] == "UI_ACK_TIMEOUT"

        # 5. Single-owner call_id result resolution
        out_holder: list[dict[str, Any]] = []
        th = threading.Thread(target=lambda: out_holder.append(kernel.dispatch_tool_call("cockpit.briefing", {"depth": "glance"}, actor="agent", webmcp_timeout_s=2.0, owner_id="tab-owner-1")))
        th.start()
        # Wait briefly for pending slot to appear
        call_id = ""
        for _ in range(50):
            with kernel._lock:
                if kernel._pending_webmcp:
                    call_id = next(iter(kernel._pending_webmcp.keys()))
                    break
            threading.Event().wait(0.01)
        assert call_id
        wrong = kernel.submit_webmcp_result(call_id, {"hi": 1}, ok=True, owner_id="tab-intruder")
        assert wrong["ok"] is False and wrong["code"] == "RESULT_OWNER_MISMATCH"
        good = kernel.submit_webmcp_result(call_id, {"spoken_summary": "All clear"}, ok=True, owner_id="tab-owner-1")
        assert good["ok"] is True
        th.join(timeout=3.0)
        assert out_holder and out_holder[0]["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()

    # 6. DirectAudioSession propagates inner tool failure honestly (never outer ok=True!)
    async def _run_voice_tool_failure() -> dict[str, Any]:
        events: list[dict[str, Any]] = []

        async def _emit(msg: dict[str, Any]) -> None:
            events.append(msg)

        async def _failing_runner(req: Any) -> dict[str, Any]:
            return {"ok": False, "error_code": "REVISION_CHANGED", "error": "Stale list revision"}

        sess = DirectAudioSkydiveSession(session_id="test_voice", send_json_fn=_emit, tool_runner_fn=_failing_runner)
        await sess.enqueue_tool_call("cockpit.resolve_inbox", {"ref": "#1"})
        await sess._tool_queue.join()
        await sess.close()
        drained = sess.drain_completed_tool_results()
        return drained[0]

    completed = asyncio.run(_run_voice_tool_failure())
    assert completed["ok"] is False
    assert completed["error"] == "Stale list revision"
    assert completed["error_code"] == "REVISION_CHANGED"
