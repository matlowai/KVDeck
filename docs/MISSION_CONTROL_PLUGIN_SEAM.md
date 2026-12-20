# KVDeck Mission Control Plugin Seam (`kvdeck.mission_control.v1`)

> **Architecture Goal:** Keep `KVDeck Studio v2` cleanly decoupled from any single orchestration or issue-tracking backend. Instead of hardcoding `autonomous-lab-ops`, `KVDeck` exposes a generic, zero-dependency Python plugin seam (`kvdeck.mission_control.v1`) so **`autonomous-lab-ops`**, **Beads (`bd`)**, **Backlog.md 2.0**, **Paperclip**, **GitHub Issues**, or any custom JSON/webhook script can plug in with identical UI, security guardrails, and `.kvb` L0 frontier mounting.

---

## 1. Python Provider Protocol (`kvlink/studio/mission_control_plugin.py`)

Any external plugin satisfies the runtime-checkable `MissionControlProvider` Protocol (or subclasses `BaseMissionControlProvider` for built-in L0 brick synthesis and metadata helpers):

```python
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class MissionControlProvider(Protocol):
    provider_id: str
    display_name: str

    def snapshot(self) -> dict[str, Any]:
        """Return canonical `kvdeck.mission_control.v1` envelope."""
        ...

    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        """Persist validated HITL choice (`accept` | `reject` | `defer`) + rationale."""
        ...

    def export_l0_brick_payload(self) -> dict[str, Any]:
        """Return compact `< 2k tok` L0 frontier Markdown + SHA-256 digest."""
        ...
```

### Registration & Discovery (`MissionControlPluginRegistry`)

Plugins can attach through three clean paths:

1. **Auto-Discovery (Zero Config):** By default, `LabOpsFileProvider` looks for `<workspace>/.lab_ops/mission_control_v1.json` and degrades cleanly to an empty/setup state if absent.
2. **CLI / Environment Source Selection:**
   - `--mission-control-source lab_ops:/path/to/mission_control_v1.json` (or `KVDECK_MISSION_CONTROL_SOURCE`)
   - `--mission-control-source json:/path/to/custom_snapshot.json` (drops in any Beads / Backlog.md / Paperclip / GitHub Issues exported JSON)
   - `--mission-control-etm-seed /path/to/etm_hitl_seeds.jsonl` (or `KVDECK_MISSION_CONTROL_ETM_SEED`)
3. **Python Entry Points & Runtime Registration:**
   - Declare an entry point under group `kvdeck.mission_control.v1` in `pyproject.toml`:
     ```toml
     [project.entry-points."kvdeck.mission_control.v1"]
     beads = "my_pkg.beads_adapter:create_beads_provider"
     ```
   - Or register dynamically via `registry.register(MyProvider(), activate=True)`.

---

## 2. Built-in Reference Providers

| Provider ID | Class | Purpose |
|---|---|---|
| `lab_ops` | `LabOpsFileProvider` | Built-in zero-dep adapter for `autonomous-lab-ops` (`.lab_ops/mission_control_v1.json`). Persists HITL inbox decisions to `mission_control_decisions.jsonl` (`0o600` in `0o700` dir) and degrades cleanly when absent or uninitialized. |
| `json_snapshot` | `JsonSnapshotProvider` | Generic file-backed adapter for any `kvdeck.mission_control.v1` JSON snapshot exported by Beads (`bd`), Backlog.md 2.0, Paperclip, GitHub Issues, or cron scripts. Supports sidecar `.decisions.jsonl` or read-only mode (`allow_resolve=False`). |

---

## 3. Canonical `kvdeck.mission_control.v1` Envelope

All providers are normalized by `normalize_mission_control_snapshot(...)` before leaving the server:

```json
{
  "schema": "kvdeck.mission_control.v1",
  "provider": {
    "id": "lab_ops",
    "name": "autonomous-lab-ops",
    "kind": "builtin_file",
    "status": "live",
    "source": "/path/to/.lab_ops/mission_control_v1.json",
    "capabilities": { "read_snapshot": true, "resolve_inbox": true, "export_l0_brick": true }
  },
  "generated_utc": "2026-12-20T18:00:00Z",
  "summary": {
    "total_arcs": 2,
    "active_arcs": 2,
    "ready_count": 3,
    "waiting_human_count": 1,
    "recent_done_count": 2,
    "triage_counts": { "A": 1, "B": 1, "C": 1, "D": 0 },
    "headline": "2 arcs · 1 waiting human · 3 ready"
  },
  "arcs": [
    {
      "id": "arc-kvdeck-seam",
      "title": "Mission Control Plugin Seam",
      "goal_ancestry": ["KVDeck Platform", "Studio v2", "Plugin Seam"],
      "status": "active",
      "progress_pct": 75.0,
      "done_nodes": 3,
      "total_nodes": 4
    }
  ],
  "ready_frontier": [
    {
      "id": "node-42",
      "title": "Run C8 verification pass",
      "arc_id": "arc-kvdeck-seam",
      "slot_class": "cpu-only",
      "gpu_need": "none",
      "priority": "P0",
      "triage_bucket": "A",
      "score_10": 9.1,
      "depends_on": []
    }
  ],
  "triage_board": {
    "axes": ["impact", "evidence", "novelty", "feasibility", "alignment", "leverage", "urgency"],
    "buckets": { "A": [], "B": [], "C": [], "D": [] }
  },
  "waiting_human": [
    {
      "id": "dec-001",
      "decision_id": "dec-001",
      "node_id": "node-42",
      "title": "Promote adapter to default?",
      "prompt": "Approve promoting the surgical patch after parity checks.",
      "arc_id": "arc-kvdeck-seam",
      "recommended_choice": "accept",
      "cutoff_t0": "2026-12-20T17:55:00Z",
      "evidence_sha256": "0123456789abcdef...",
      "resolved": false,
      "resolution": null
    }
  ],
  "recent_done": [
    {
      "id": "done-001",
      "title": "Ship L0 brick exporter",
      "arc_id": "arc-kvdeck-seam",
      "finished_utc": "2026-12-20T17:40:00Z",
      "outcome": "passed",
      "evidence_sha256": "fedcba9876543210...",
      "summary": "Verified under pytest -W error."
    }
  ],
  "l0_frontier_markdown": "# KVDeck Mission Control — L0 Frontier\n..."
}
```

---

## 4. Guardrails-Protected HTTP API (`kvlink/studio/server.py`)

All three endpoints enforce KVDeck Layer 1 Guardrails (strict `Host` validation, human principal token `X-Studio-Human-Token`, fail-closed `actor=agent` denial, JSON `Content-Type` CSRF lock on `POST`, and zero raw `<think>` trace leakage):

| Method & Path | Guardrail Scope | Response |
|---|---|---|
| `GET /api/mission_control/snapshot` | `mission_control.snapshot` (Human) | Canonical `kvdeck.mission_control.v1` snapshot + `plugins` registry metadata. Accepts optional `?provider=<id>`. |
| `POST /api/mission_control/inbox/resolve` | Human JSON + CSRF + Audit | Validates `decision_id_or_node_id`, `choice in {"accept", "reject", "defer"}`, sanitized 1-line `rationale`; persists via active provider; writes `cutoff_t0`-stamped `0o600` HITL preference seed JSONL for `epistemic-time-machine`; logs Layer 1 audit event. |
| `GET /api/mission_control/l0_brick` | `mission_control.l0_brick` (Human) | Returns `kvdeck.mission_control.l0_brick.v1` compact `< 2000` token Markdown + deterministic `sha256` digest ready to copy or mount as a KVDeck `.kvb` context brick. |

### Security & Epistemic Hygiene Invariants

- **Zero Shell Execution:** Built-in providers never invoke shell commands or untrusted executables.
- **Fail-Closed Path Validation:** Source paths, decision files, and ETM seed paths reject NUL bytes, `..` traversal, and restricted system prefixes (`/etc`, `/proc`, `/sys`, `/root`, `/dev`, `/mnt/vault`).
- **Owner-Only Persistence (`0o700` / `0o600`):** Every persisted HITL decision log and `epistemic-time-machine` preference seed (`etm.hitl_preference_seed.v1`) enforces `0o700` directory mode and `0o600` file mode via `os.open` + `os.fchmod`.
- **Zero `<think>` Leakage:** All snapshot fields, rationales, L0 brick exports, and ETM seeds strip `<think>...</think>` and unclosed `<think>` tails server-side and defensively in `studio_v2/modules/mission_control.js`.

---

## 5. Open-Source Attribution & Conceptual Lineage (MIT)

`KVDeck`'s Mission Control plugin seam is authored cleanly under **Apache-2.0** (pure Python stdlib + vanilla ES modules, zero third-party code copied) with explicit conceptual attribution to the following **MIT-licensed** open-source projects:

| Project | License | Conceptual Attribution |
|---|---|---|
| **Steve Yegge / `Beads` (`bd`)** | **MIT** | Lightweight git-friendly task graph / ready-frontier ergonomics and dependency-unblocked agent work queues. |
| **`Paperclip`** | **MIT** | Goal-ancestry hierarchy framing so active execution arcs stay anchored to top-level objectives rather than drifting across sessions. |
| **`beadcyte`** | **MIT** | Clean visual card density and compact status/evidence pill cues for multi-item agent boards. |
| **`Backlog.md` 2.0** | **MIT** | Human-readable Markdown-first backlog serialization inspiring our portable `< 2k tok` `L0` frontier Markdown `.kvb` brick export. |
| **`BeadBoard`** | **MIT** | Multi-column triage board & human-in-the-loop inbox layout patterns for rapid accept/reject/defer decision flow. |
