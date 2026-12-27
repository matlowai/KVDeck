"""Tests for Slice 2: Pluggable MissionControlProvider Plugin Seam + Studio v2 Tab.

Covers:
  - Custom third-party `MissionControlProvider` registration & activation via `MissionControlPluginRegistry`
  - `LabOpsFileProvider` snapshot parsing, `<think>` stripping, and graceful empty/corrupt fallback
  - `JsonSnapshotProvider` drop-in adapter (Beads / Backlog.md / Paperclip / custom JSON)
  - Fail-closed `resolve_inbox` validation + `0o700` dir / `0o600` file `cutoff_t0`-stamped ETM HITL seed write
  - `L0` frontier brick export: SHA-256 digest verification + strict `< 2000` token budget enforcement
  - Live `StudioHTTPServer` Guardrails-protected endpoints:
      GET  /api/mission_control/snapshot
      POST /api/mission_control/inbox/resolve
      GET  /api/mission_control/l0_brick
  - `Studio v2` HTML anchors, `node --check` syntax verification, `<= 450 LOC` budget, and JS helper tests
"""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.mission_control_plugin import (
    ETM_HITL_SEED_SCHEMA,
    L0_BRICK_SCHEMA,
    L0_MAX_TOKENS,
    MISSION_CONTROL_SCHEMA,
    BaseMissionControlProvider,
    JsonSnapshotProvider,
    LabOpsFileProvider,
    MissionControlPluginRegistry,
    MissionControlProvider,
    build_default_mission_control_registry,
    validate_safe_path,
)
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"


def _sample_snapshot() -> dict[str, Any]:
    return {
        "schema": MISSION_CONTROL_SCHEMA,
        "generated_utc": "2026-12-20T18:00:00Z",
        "arcs": [
            {
                "id": "arc-alpha",
                "title": "<think>secret internal plan</think>KVDeck Mission Control Seam",
                "goal_ancestry": ["KVDeck Platform", "Studio v2", "Plugin Seam"],
                "status": "active",
                "done_nodes": 3,
                "total_nodes": 4,
            }
        ],
        "ready_frontier": [
            {
                "id": "task-101",
                "title": "Run C8 parity check",
                "arc_id": "arc-alpha",
                "slot_class": "cpu-only",
                "gpu_need": "none",
                "priority": "P0",
                "triage_bucket": "A",
                "score_10": 9.2,
                "depends_on": [],
                "summary": "<think>hidden chain</think>Verify offline tests cleanly.",
            }
        ],
        "triage_board": {
            "axes": ["impact", "evidence", "novelty", "feasibility", "alignment", "leverage", "urgency"],
            "buckets": {
                "A": [
                    {
                        "id": "tri-a1",
                        "title": "Ship pluggable Mission Control seam",
                        "bucket": "A",
                        "scores": {
                            "impact": 9,
                            "evidence": 9,
                            "novelty": 8,
                            "feasibility": 9,
                            "alignment": 10,
                            "leverage": 9,
                            "urgency": 8,
                        },
                        "rationale": "Unlocks lab-ops + Beads + Backlog.md via one clean protocol.",
                    }
                ],
                "B": [{"id": "tri-b1", "title": "Add Beads bd entry-point", "bucket": "B", "score_10": 7.5}],
                "C": [{"id": "tri-c1", "title": "Webhook poll prototype", "bucket": "C", "score_10": 5.0}],
                "D": [{"id": "tri-d1", "title": "Monolithic hardcoded UI", "bucket": "D", "score_10": 2.0}],
            },
        },
        "waiting_human": [
            {
                "decision_id": "dec-001",
                "node_id": "node-42",
                "title": "Promote Mission Control plugin seam to default tab?",
                "prompt": "Confirm wiring into Studio v2 sidebar.<think>raw thoughts leak</think>",
                "arc_id": "arc-alpha",
                "recommended_choice": "accept",
                "cutoff_t0": "2026-12-20T17:55:00Z",
                "evidence_sha256": "a" * 64,
            }
        ],
        "recent_done": [
            {
                "id": "done-900",
                "title": "Freeze canonical envelope schema",
                "arc_id": "arc-alpha",
                "finished_utc": "2026-12-20T17:30:00Z",
                "outcome": "passed",
                "evidence_sha256": "b" * 64,
                "summary": "All schema assertions passed.",
            }
        ],
    }


class _CustomThirdPartyBeadsProvider(BaseMissionControlProvider):
    """Simulates a third-party plugin (e.g. Beads `bd`) attaching via the seam."""

    provider_id = "beads_custom"
    display_name = "Beads (bd) Custom Plugin"
    provider_kind = "third_party"

    def __init__(self) -> None:
        self.resolutions: list[dict[str, Any]] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": MISSION_CONTROL_SCHEMA,
            "generated_utc": "2026-12-20T18:05:00Z",
            "arcs": [{"id": "bd-epic-1", "title": "Beads Integration", "done_nodes": 1, "total_nodes": 2}],
            "waiting_human": [
                {
                    "decision_id": "bd-hitl-7",
                    "title": "Approve Beads issue sync?",
                    "cutoff_t0": "2026-12-20T18:01:00Z",
                    "resolved": any(r["decision_id"] == "bd-hitl-7" for r in self.resolutions),
                }
            ],
            "ready_frontier": [{"id": "bd-42", "title": "Close ready bead", "slot_class": "cpu-only"}],
            "triage_board": {"A": [{"id": "bd-42", "title": "Close ready bead", "score_10": 8.8}]},
            "recent_done": [],
        }

    def resolve_inbox(self, decision_id_or_node_id: str, choice: str, rationale: str = "") -> dict[str, Any]:
        rec = {"decision_id": decision_id_or_node_id, "choice": choice, "rationale": rationale}
        self.resolutions.append(rec)
        return {"ok": True, **rec}


def test_custom_third_party_plugin_registration_and_seam():
    prov = _CustomThirdPartyBeadsProvider()
    assert isinstance(prov, MissionControlProvider)

    reg = MissionControlPluginRegistry()
    pid = reg.register(prov, description="Third-party Beads adapter", activate=True)
    assert pid == "beads_custom"

    snap = reg.snapshot()
    assert snap["ok"] is True
    assert snap["schema"] == MISSION_CONTROL_SCHEMA
    assert snap["provider"]["id"] == "beads_custom"
    assert snap["plugins"]["active_id"] == "beads_custom"
    assert any(p["id"] == "beads_custom" and p["active"] for p in snap["plugins"]["registered"])
    assert snap["arcs"][0]["progress_pct"] == 50.0

    res = reg.resolve_inbox("bd-hitl-7", "accept", "Looks great <think>hidden</think>")
    assert res["ok"] is True
    assert res["choice"] == "accept"
    assert "<think>" not in res["rationale"]
    assert res["rationale"] == "Looks great"
    assert res["etm_seed"]["written"] is False  # ETM seed not configured on this registry
    assert len(prov.resolutions) == 1

    # Duplicate registration fails closed unless replace=True
    with pytest.raises(ValueError):
        reg.register(prov)


def test_lab_ops_file_provider_snapshot_and_graceful_empty_fallback(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()

    # 1. Missing `.lab_ops/mission_control_v1.json` degrades gracefully (zero crash)
    provider = LabOpsFileProvider(ws)
    empty_snap = provider.snapshot()
    assert empty_snap["schema"] == MISSION_CONTROL_SCHEMA
    assert empty_snap["provider"]["id"] == "lab_ops"
    assert empty_snap["provider"]["status"] == "empty"
    assert empty_snap["arcs"] == []
    assert empty_snap["waiting_human"] == []
    assert empty_snap["l0_frontier_markdown"].startswith("# KVDeck Mission Control")

    # 2. Corrupt JSON degrades gracefully (zero crash)
    mc_file = ws / ".lab_ops" / "mission_control_v1.json"
    mc_file.parent.mkdir(parents=True)
    mc_file.write_text("{not valid json", encoding="utf-8")
    degraded = provider.snapshot()
    assert degraded["provider"]["status"] == "degraded"

    # 3. Valid snapshot parses cleanly and strips all `<think>` traces
    mc_file.write_text(json.dumps(_sample_snapshot()), encoding="utf-8")
    live = provider.snapshot()
    assert live["provider"]["status"] == "live"
    assert live["arcs"][0]["title"] == "KVDeck Mission Control Seam"
    assert "<think>" not in json.dumps(live)
    assert live["summary"]["waiting_human_count"] == 1
    assert live["summary"]["triage_counts"] == {"A": 1, "B": 1, "C": 1, "D": 1}


def test_json_snapshot_provider_and_readonly_guard(tmp_path: Path):
    snap_path = tmp_path / "backlog_export.json"
    snap_path.write_text(json.dumps(_sample_snapshot()), encoding="utf-8")

    ro_prov = JsonSnapshotProvider(snap_path, provider_id="backlog_md", display_name="Backlog.md 2.0", allow_resolve=False)
    snap = ro_prov.snapshot()
    assert snap["provider"]["id"] == "backlog_md"
    assert snap["provider"]["status"] == "live"
    assert snap["ready_frontier"][0]["id"] == "task-101"
    with pytest.raises(PermissionError):
        ro_prov.resolve_inbox("dec-001", "accept", "test")


def test_fail_closed_resolve_validation_and_0600_etm_hitl_seed(tmp_path: Path):
    ws = tmp_path / "ws"
    mc_file = ws / ".lab_ops" / "mission_control_v1.json"
    mc_file.parent.mkdir(parents=True)
    mc_file.write_text(json.dumps(_sample_snapshot()), encoding="utf-8")

    seed_path = tmp_path / "etm_seeds" / "hitl_seeds.jsonl"
    reg = build_default_mission_control_registry(
        ws,
        etm_seed_path=seed_path,
        discover_entry_points=False,
    )

    # Fail-closed validation checks
    with pytest.raises(ValueError):
        reg.resolve_inbox("dec-001", "approve", "bad choice")
    with pytest.raises(ValueError):
        reg.resolve_inbox("../escape", "accept", "traversal")
    with pytest.raises(ValueError):
        reg.resolve_inbox("", "defer", "empty id")
    with pytest.raises(ValueError):
        validate_safe_path("/etc/passwd")
    with pytest.raises(ValueError):
        validate_safe_path("/mnt/vault/secret.json")

    # Valid resolution persists decision + 0700 dir / 0600 ETM seed stamped with cutoff_t0
    res = reg.resolve_inbox(
        "dec-001",
        "accept",
        "Shipped cleanly.\n<think>do not persist thinking</think> Ready for Studio v2.",
    )
    assert res["ok"] is True
    assert res["cutoff_t0"] == "2026-12-20T17:55:00Z"
    assert res["etm_seed"]["written"] is True
    assert seed_path.is_file()

    dir_mode = stat.S_IMODE(seed_path.parent.stat().st_mode)
    file_mode = stat.S_IMODE(seed_path.stat().st_mode)
    assert dir_mode == 0o700, f"Expected 0o700 seed dir, got {oct(dir_mode)}"
    assert file_mode == 0o600, f"Expected 0o600 seed file, got {oct(file_mode)}"

    lines = seed_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    seed_rec = json.loads(lines[0])
    assert seed_rec["schema"] == ETM_HITL_SEED_SCHEMA
    assert seed_rec["decision_id"] == "dec-001"
    assert seed_rec["choice"] == "accept"
    assert seed_rec["cutoff_t0"] == "2026-12-20T17:55:00Z"
    assert "<think>" not in seed_rec["rationale"]
    assert "\n" not in seed_rec["rationale"]
    assert len(seed_rec["seed_sha256"]) == 64

    # Snapshot immediately reflects resolved inbox item
    updated = reg.snapshot()
    assert updated["summary"]["waiting_human_count"] == 0
    assert updated["waiting_human"][0]["resolved"] is True
    assert updated["waiting_human"][0]["resolution"]["choice"] == "accept"


def test_l0_brick_sha256_and_strict_2k_token_budget(tmp_path: Path):
    ws = tmp_path / "ws"
    mc_file = ws / ".lab_ops" / "mission_control_v1.json"
    mc_file.parent.mkdir(parents=True)
    huge_snap = _sample_snapshot()
    huge_snap["l0_frontier_markdown"] = (
        "# Huge Frontier\n<think>must strip</think>\n"
        + "\n".join(f"- item {i}: " + ("telemetry " * 12) for i in range(400))
    )
    mc_file.write_text(json.dumps(huge_snap), encoding="utf-8")

    reg = build_default_mission_control_registry(ws, discover_entry_points=False)
    brick = reg.export_l0_brick_payload()
    assert brick["ok"] is True
    assert brick["schema"] == L0_BRICK_SCHEMA
    assert brick["within_budget"] is True
    assert brick["estimated_tokens"] < L0_MAX_TOKENS
    assert "<think>" not in brick["markdown"]
    expected_sha = hashlib.sha256(brick["markdown"].encode("utf-8")).hexdigest()
    assert brick["sha256"] == expected_sha


def _http_json(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: Any = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return e.code, parsed


def test_http_endpoints_guardrails_and_studio_v2_anchors(tmp_path: Path):
    ws = tmp_path / "ws"
    mc_file = ws / ".lab_ops" / "mission_control_v1.json"
    mc_file.parent.mkdir(parents=True)
    mc_file.write_text(json.dumps(_sample_snapshot()), encoding="utf-8")

    etm_seed = tmp_path / "secure_etm" / "hitl.jsonl"
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(
        ("127.0.0.1", 0),
        kernel,
        chimera_mode="loopback_echo",
        mission_control_etm_seed=etm_seed,
    )
    # Also register a custom plugin on the live registry to verify `?provider=...`
    srv.mission_control.register(_CustomThirdPartyBeadsProvider(), activate=False)

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        token = guardrails.human_token
        auth_hdr = {"X-Studio-Human-Token": token}
        json_hdr = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}

        # Studio v2 HTML anchors exist
        html = urllib.request.urlopen(f"{base}/v2/", timeout=5).read().decode("utf-8")
        for anchor in (
            'id="nav-mission-control"',
            'id="door-mission-control"',
            'id="mission-control-root"',
            'id="mission-control-inbox-badge"',
        ):
            assert anchor in html, f"Missing Studio v2 Mission Control anchor: {anchor}"

        # 1. GET /api/mission_control/snapshot — fails closed without token or as actor=agent
        st_unauth, _ = _http_json(f"{base}/api/mission_control/snapshot")
        assert st_unauth == 403
        st_agent, _ = _http_json(f"{base}/api/mission_control/snapshot?actor=agent", headers=auth_hdr)
        assert st_agent == 403

        st_ok, snap = _http_json(f"{base}/api/mission_control/snapshot", headers=auth_hdr)
        assert st_ok == 200
        assert snap["schema"] == MISSION_CONTROL_SCHEMA
        assert snap["provider"]["id"] == "lab_ops"
        assert snap["plugins"]["etm_seed_configured"] is True
        assert {p["id"] for p in snap["plugins"]["registered"]} >= {"lab_ops", "json_snapshot", "beads_custom"}
        assert "<think>" not in json.dumps(snap)

        # Query alternate registered provider cleanly
        st_alt, alt_snap = _http_json(f"{base}/api/mission_control/snapshot?provider=beads_custom", headers=auth_hdr)
        assert st_alt == 200
        assert alt_snap["provider"]["id"] == "beads_custom"

        # 2. GET /api/mission_control/l0_brick
        st_l0_unauth, _ = _http_json(f"{base}/api/mission_control/l0_brick")
        assert st_l0_unauth == 403
        st_l0, brick = _http_json(f"{base}/api/mission_control/l0_brick", headers=auth_hdr)
        assert st_l0 == 200
        assert brick["schema"] == L0_BRICK_SCHEMA
        assert brick["within_budget"] is True
        assert brick["estimated_tokens"] < L0_MAX_TOKENS
        assert brick["sha256"] == hashlib.sha256(brick["markdown"].encode("utf-8")).hexdigest()

        # 3. POST /api/mission_control/inbox/resolve — Guardrails + CSRF + Validation + 0600 ETM seed
        st_no_tok, _ = _http_json(
            f"{base}/api/mission_control/inbox/resolve",
            method="POST",
            headers={"Content-Type": "application/json"},
            body={"decision_id_or_node_id": "dec-001", "choice": "accept"},
        )
        assert st_no_tok == 403

        st_bad_ct, _ = _http_json(
            f"{base}/api/mission_control/inbox/resolve",
            method="POST",
            headers={"X-Studio-Human-Token": token, "Content-Type": "text/plain"},
            body={"decision_id_or_node_id": "dec-001", "choice": "accept"},
        )
        assert st_bad_ct == 415

        st_agent_post, _ = _http_json(
            f"{base}/api/mission_control/inbox/resolve",
            method="POST",
            headers=json_hdr,
            body={"decision_id_or_node_id": "dec-001", "choice": "accept", "actor": "agent"},
        )
        assert st_agent_post == 403

        st_bad_choice, _ = _http_json(
            f"{base}/api/mission_control/inbox/resolve",
            method="POST",
            headers=json_hdr,
            body={"decision_id_or_node_id": "dec-001", "choice": "yolo"},
        )
        assert st_bad_choice == 400

        st_res, resolved = _http_json(
            f"{base}/api/mission_control/inbox/resolve",
            method="POST",
            headers=json_hdr,
            body={
                "decision_id_or_node_id": "dec-001",
                "choice": "defer",
                "rationale": "Wait for nightly C8 run <think>hidden</think>",
            },
        )
        assert st_res == 200
        assert resolved["ok"] is True
        assert resolved["choice"] == "defer"
        assert resolved["rationale"] == "Wait for nightly C8 run"
        assert resolved["etm_seed"]["written"] is True
        assert stat.S_IMODE(etm_seed.stat().st_mode) == 0o600
        assert stat.S_IMODE(etm_seed.parent.stat().st_mode) == 0o700

        # Audit log recorded the human inbox resolution
        audit_events = guardrails.recent_audit(limit=10)
        assert any(ev.get("event") == "mission_control_inbox_resolve" and ev.get("decision") == "defer" for ev in audit_events)
    finally:
        srv.shutdown()
        srv.server_close()


def test_mission_control_js_syntax_loc_and_pure_helpers():
    mc_js = STUDIO_V2_DIR / "modules" / "mission_control.js"
    assert mc_js.is_file()
    loc = len(mc_js.read_text(encoding="utf-8").splitlines())
    assert loc <= 450, f"mission_control.js exceeded 450 LOC modular cap ({loc} lines)"

    for jf in (
        STUDIO_V2_DIR / "app.js",
        STUDIO_V2_DIR / "modules" / "api_client.js",
        STUDIO_V2_DIR / "modules" / "command_palette.js",
        mc_js,
    ):
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    proc = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
            import {
              stripThinkTracesClient,
              formatTriageBucketMeta,
              summarizeMissionControlState,
            } from "./studio_v2/modules/mission_control.js";

            const cleaned = stripThinkTracesClient("Hi <think>secret</think> Dylan <think>unclosed");
            const bucketA = formatTriageBucketMeta("A");
            const bucketD = formatTriageBucketMeta("d");
            const summary = summarizeMissionControlState({
              provider: { id: "lab_ops", name: "Work list in .lab_ops", status: "live" },
              arcs: [{ id: "a1", status: "active" }, { id: "a2", status: "done" }],
              waiting_human: [{ id: "w1", resolved: false }, { id: "w2", resolved: true }],
              ready_frontier: [{ id: "r1" }, { id: "r2" }],
              recent_done: [{ id: "d1" }],
              triage_board: { buckets: { A: [1], B: [2, 3], C: [], D: [4] } },
            });
            console.log(JSON.stringify({ cleaned, bucketA, bucketD, summary }));
            """,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    out = json.loads(proc.stdout.strip())
    assert out["cleaned"] == "Hi  Dylan"
    assert out["bucketA"]["pill"] == "pill-emerald"
    assert out["bucketD"]["pill"] == "pill-red"
    assert out["summary"]["pendingInbox"] == 1
    assert out["summary"]["activeArcs"] == 1
    assert out["summary"]["readyCount"] == 2
    assert out["summary"]["triageCounts"] == {"A": 1, "B": 2, "C": 0, "D": 1}
