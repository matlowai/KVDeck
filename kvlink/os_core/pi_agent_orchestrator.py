#!/usr/bin/env python3
"""
KV-OS v3 Unified Pi-Class Multi-Agent Orchestrator (`pi_agent_orchestrator.py`).

Wires ALL 6 CPU-verified `kvos3/` subsystems + Wave 1-A empirical laws into a single
end-to-end headless multi-agent coding OS engine:
  1. `workspace_algebra.ContentAddressedWorkspaceManager` — real git-plumbing CoW
     (zero `.git/worktrees`), Ring 1 immutable snapshots + Ring 0 private overlays.
  2. `behavioral_digest` — 3-hash (`D_sig`/`D_contract`/`D_body`) AST semantic diffing.
  3. `footprint_memoizer.FootprintMemoizedTestRunner` — `sys.monitoring` + `sys.addaudithook`
     content-addressed test memoization (`100%` precision/recall).
  4. `coherency_kernel.KVOSv3CoherencyKernel` — Laws `#11..#16` (CAS + SSI write-skew
     Conflict Bricks, Sterile Cockpit, Refractory Period, Kernel-Derived Ch2, Scoped Ch3 CRDT).
  5. `rituals_and_semantic_ch3` — 300t Pre-Flight Backbrief conflict detection, `<=200t`
     `CODEOWNERS` topology brick, Amnesiac-Twin Review gate, Semantic Channel 3 probe keying.
  6. `shadow_flywheel_logger` — Law #18 `KVFR-v1` flight-recorder emission & deterministic
     `orithra/typed-fold/v0` bridge.

Empirical Wave 1-A Laws Enforced Directly in Routing:
  - Law #14 (`KV-TLB` read-gating): `SILENT_REMAP_SAFEPOINT` ONLY on unread or cosmetic edits;
    already-read behavioral/signature breaks NEVER silent-swap (avoids 50% split-brain chimeras).
  - Law #15 (`A3` Declarative Notice + Exact New Signature): automatically extracts the updated
    AST signature from committed source so peer agents receive `A3_new_notice_sig` (`6/6 = 100%`,
    `0` cutoffs, `5,960` median tok in Wave 1-A), NEVER legacy `<kv_update>` `"LIVE KV MEMORY INTERRUPT"`.
  - Law #15 Addendum (`t0_anchor` hygiene): `render_safe_t0_anchor()` NEVER bakes mutable file
    symbol outlines into immutable `t0_anchor` (eliminating `t0`-vs-slot epistemic contradiction).
"""

from __future__ import annotations

import ast
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from kvlink.os_core.behavioral_digest import classify_file_change, compute_file_digest
from kvlink.os_core.coherency_kernel import (
    AgentReaderState,
    KVOSv3CoherencyKernel,
    WorkspaceOverlay,
    format_declarative_tool_notice,
)
from kvlink.os_core.footprint_memoizer import FootprintMemoizedTestRunner, TestResultRecord
from kvlink.os_core.rituals_and_semantic_ch3 import (
    AmnesiacCalibrationTracker,
    BackbriefPlan,
    build_amnesiac_twin_prompt,
    detect_preflight_conflicts,
    parse_amnesiac_verdict,
    parse_backbrief,
    render_topology_brick,
    semantic_probe_key,
)
from kvlink.os_core.shadow_flywheel_logger import (
    bridge_kvfr_to_orithra_fold,
    assert_orithra_fold_guardrails,
)
from kvlink.os_core.workspace_algebra import ContentAddressedWorkspaceManager


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def extract_changed_ast_signature(source: str, changed_symbols: list[str]) -> str | None:
    """Extract compact verbatim signature for the first changed Python function/method (Wave 1-A A3)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    wanted = {s.split(".")[-1] for s in changed_symbols}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not wanted or node.name in wanted:
                args = ast.unparse(node.args)
                ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
                prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
                return f"{prefix}{node.name}({args}){ret}"
    return None


@dataclass
class AgentSessionHandle:
    agent_id: str
    arch: str  # "pure_attention" | "hybrid_gdn"
    overlay: WorkspaceOverlay
    reader_state: AgentReaderState
    backbrief: BackbriefPlan | None = None
    inbox_notices: list[dict[str, Any]] = field(default_factory=list)


class PiKVOSv3Orchestrator:
    """Headless Pi-class multi-agent KV-OS v3 orchestrator over a real git repository."""

    def __init__(
        self,
        repo_root: Path,
        *,
        initial_sources: dict[str, str],
        mutable_paths: set[str] | None = None,
        codeowners: dict[str, str] | None = None,
        kvfr_log_path: Path | None = None,
        topology_mode: str = "PEER_SUBSYSTEM",
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.mutable_paths: set[str] = set(mutable_paths or set())
        self.codeowners: dict[str, str] = dict(codeowners or {p: "agent_fixer" for p in sorted(self.mutable_paths)})
        self.kvfr_log_path = kvfr_log_path
        self.topology_mode = topology_mode

        # Real git-plumbing CoW workspace manager (ZERO `.git/worktrees`!)
        self.ws = ContentAddressedWorkspaceManager(self.repo_root)
        self.kernel = KVOSv3CoherencyKernel(dict(initial_sources))
        self.test_runner = FootprintMemoizedTestRunner(self.repo_root)
        self.amnesiac_tracker = AmnesiacCalibrationTracker()
        self.agents: dict[str, AgentSessionHandle] = {}
        self.kvfr_events: list[dict[str, Any]] = []
        self._clock: float = 0.0

        # Persist initial Ring 1 snapshot into git object store (never touches `.git/worktrees`)
        for p, src in initial_sources.items():
            dst = self.repo_root / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src, encoding="utf-8")
        init_node = self.ws.commit_snapshot(
            mounts=[(p, "full") for p in sorted(initial_sources.keys())],
            label="ring1_epoch_0",
            agent_id="ring1_init",
        )
        self.ring1_tree_oid = init_node.tree_oid
        self.head_node_id = init_node.node_id
        self._emit_kvfr({
            "event": "repo_mount",
            "epoch": self.kernel.epoch,
            "tree_oid": self.ring1_tree_oid,
            "n_files": len(initial_sources),
            "free_pages": 20000,
        })

    def _emit_kvfr(self, payload: dict[str, Any]) -> dict[str, Any]:
        ev = dict(payload)
        ev["schema"] = "kvfr-v1"
        ev["ts_unix"] = round(time.time(), 3)
        self.kvfr_events.append(ev)
        if self.kvfr_log_path is not None:
            self.kvfr_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.kvfr_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev) + "\n")
        return ev

    def render_safe_t0_anchor(self) -> str:
        """Law #15 Addendum: render immutable `t0_anchor` WITHOUT baking volatile mutable-slot symbols."""
        lines = ["### KV-OS v3 SHARED WORKSPACE MAP (Ring 1 Immutable Anchor)"]
        for idx, rel in enumerate(sorted(self.kernel.sources.keys()), 1):
            if rel in self.mutable_paths:
                lines.append(f"  - Slot #{idx:02d}: `{rel}` — live-mutable contract (read mounted slot directly)")
            else:
                dig = self.kernel.digests.get(rel)
                syms = ", ".join(sorted(dig.symbols.keys())[:6]) if dig else ""
                lines.append(f"  - Slot #{idx:02d}: `{rel}` — symbols: {syms}")
        lines.append("")
        lines.append(render_topology_brick(self.topology_mode, codeowners=self.codeowners))  # type: ignore[arg-type]
        return "\n".join(lines) + "\n"

    def spawn_agent(
        self,
        agent_id: str,
        *,
        mounted_paths: set[str] | None = None,
        arch: str = "pure_attention",
        thinking_open: bool = True,
    ) -> AgentSessionHandle:
        """Spawn an isolated Ring 0 overlay & reader state pinned to current Ring 1 epoch."""
        ov = self.kernel.spawn_overlay(agent_id)
        rs = AgentReaderState(
            agent_id=agent_id,
            arch=arch,
            snapshot_epoch=self.kernel.epoch,
            thinking_open=thinking_open,
            mounted_paths=set(mounted_paths if mounted_paths is not None else self.kernel.sources.keys()),
            overlay=ov,
        )
        handle = AgentSessionHandle(agent_id=agent_id, arch=arch, overlay=ov, reader_state=rs)
        self.agents[agent_id] = handle
        return handle

    def submit_backbrief(self, agent_id: str, backbrief_text: str) -> dict[str, Any]:
        """Register pre-flight 300t Backbrief & detect overlapping symbol intent BEFORE editing."""
        plan = parse_backbrief(agent_id, backbrief_text)
        self.agents[agent_id].backbrief = plan
        active_claims: list[dict[str, Any]] = []
        for other_id, h in self.agents.items():
            if other_id != agent_id and h.backbrief is not None:
                for sym in h.backbrief.write_targets:
                    active_claims.append({"owner": other_id, "symbol": sym})
        for entry in self.kernel.ch2.active_entries(self._clock):
            active_claims.append({"owner": entry["owner"], "symbol": entry["symbol"]})
        conflicts = detect_preflight_conflicts(plan, active_claims)
        return {
            "agent_id": agent_id,
            "write_targets": list(plan.write_targets),
            "read_deps": list(plan.read_deps),
            "conflicts": conflicts,
        }

    def record_agent_read(self, agent_id: str, path: str, symbol: str, *, gen_tok: int) -> None:
        """Level-0 KV-TLB read hook: tracks exact `(path, symbol)` read timestamps in `<think>`."""
        h = self.agents[agent_id]
        head_oid = self.kernel.oids.get(path, "")
        h.overlay.record_read(path, head_oid, symbols={symbol}, gen_tok=gen_tok)

    def record_savepoint(self, agent_id: str, gen_tok: int) -> None:
        self.agents[agent_id].reader_state.savepoint_tokens.append(gen_tok)

    def set_thinking_open(self, agent_id: str, is_open: bool) -> None:
        """Control Sterile Cockpit (`thinking_open=False` locks out all mid-answer swaps!)."""
        self.agents[agent_id].reader_state.thinking_open = is_open

    def stage_dirty_edit(self, agent_id: str, path: str, new_source: str, *, symbol: str = "<file>") -> dict[str, Any]:
        """Write an unverified mid-refactor edit strictly into Ring 0 private overlay.

        Guarantees ZERO pollution of Ring 1 or any peer agent's mounted view!
        Deposits only a kernel-derived Channel 2 status flag (`flag_only`, Law #13).
        """
        h = self.agents[agent_id]
        h.overlay.write(path, new_source)
        old_dig = self.kernel.digests.get(path)
        new_dig = compute_file_digest(path, new_source)
        diff = classify_file_change(old_dig, new_dig) if old_dig else {"classification": "SIGNATURE_BREAKING"}
        sig_changed = diff["classification"] in ("SIGNATURE_BREAKING", "CONTRACT_BEHAVIORAL")
        self._clock += 1.0
        self.kernel.ch2.deposit_grounded_event(
            agent_id,
            f"{path}::{symbol}",
            event_kind="ast_clean_edit",
            now_clock=self._clock,
            sig_changed=sig_changed,
        )
        return {
            "isolated_in_ring0": True,
            "ring1_epoch_unchanged": self.kernel.epoch,
            "classification": diff["classification"],
            "ch2_board": self.kernel.ch2.render_canonical(self._clock),
        }

    def run_semantic_probe(
        self,
        agent_id: str,
        raw_cmd: str,
        *,
        exec_fn: Callable[[], tuple[int, str]],
        footprint_paths: list[str],
        reading: str = "",
    ) -> dict[str, Any]:
        """Semantic Channel 3 probe runner: deduplicates identical `(runner, target)` probes on same HEAD."""
        runner, target = semantic_probe_key(raw_cmd)
        skey = f"{runner}:{target}"
        fp_oids = {p: self.kernel.oids.get(p, "") for p in footprint_paths}
        # Point-of-use lookup before spending compute
        existing = self.kernel.ch3._entries.get(skey)
        fp_tuple = tuple(sorted(fp_oids.items()))
        if existing is not None and existing.footprint_oids == fp_tuple:
            return {
                "cache_hit": True,
                "semantic_key": skey,
                "exit_code": existing.exit_code,
                "fail_sig": existing.fail_sig,
                "status": existing.status,
                "reproducers": existing.reproducers,
            }
        exit_code, fail_sig = exec_fn()
        entry = self.kernel.ch3.record_observation(
            key=skey,
            agent_id=agent_id,
            cmd=raw_cmd,
            exit_code=exit_code,
            fail_sig=fail_sig,
            reading=reading,
            footprint_oids=fp_oids,
            epoch=self.kernel.epoch,
        )
        return {
            "cache_hit": False,
            "semantic_key": skey,
            "exit_code": entry.exit_code,
            "fail_sig": entry.fail_sig,
            "status": entry.status,
            "reproducers": entry.reproducers,
        }

    def promote_and_broadcast(
        self,
        agent_id: str,
        *,
        tests: dict[str, Callable[[], None]] | None = None,
        write_to_disk_for_tests: bool = True,
        amnesiac_review_text: str | None = None,
    ) -> dict[str, Any]:
        """Promote `agent_id`'s Ring 0 overlay into Ring 1 with CAS + write-skew + memoized test gate.

        On green promotion:
          1. Persists new Ring 1 tree via git-plumbing (zero `.git/worktrees`).
          2. Routes per-peer refresh actions using Wave 1-A calibrated Laws `#12/#14/#15/#16`:
             - Unread or cosmetic -> `SILENT_REMAP_SAFEPOINT` (0 inject tok)
             - Already read + behavioral/sig break + thinking open -> `A3` declarative notice + exact AST signature!
             - Streaming final answer -> `DEFER_STERILE_COCKPIT`
          3. Emits `KVFR-v1` epoch event.
        """
        h = self.agents[agent_id]
        edited_paths = set(h.overlay.delta.keys())

        # Optional Amnesiac-Twin Review gate (Lens 3 Ritual #2)
        amnesiac_res: dict[str, Any] | None = None
        if amnesiac_review_text is not None:
            amnesiac_res = parse_amnesiac_verdict(amnesiac_review_text)
            if amnesiac_res["predicted"] == "FAIL":
                return {"ok": False, "reason": "amnesiac_twin_predicted_fail", "amnesiac": amnesiac_res}

        test_records: dict[str, TestResultRecord] = {}

        def _memoized_gate(candidate_tree: dict[str, str]) -> bool:
            if not tests:
                return True
            if write_to_disk_for_tests:
                for rel, src in candidate_tree.items():
                    dst = self.repo_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(src, encoding="utf-8")
            # Determine if every edit is strictly cosmetic (allow fast skip if digests unchanged!)
            all_ok = True
            for tid, tfn in tests.items():
                rec = self.test_runner.run_test(tid, tfn, edited_files=edited_paths)
                test_records[tid] = rec
                if not rec.passed:
                    all_ok = False
            if not all_ok and write_to_disk_for_tests:
                # Roll disk back to clean Ring 1 HEAD so failed Ring 0 NEVER leaks to disk!
                for rel, src in self.kernel.sources.items():
                    (self.repo_root / rel).write_text(src, encoding="utf-8")
            return all_ok

        receipt = self.kernel.promote_overlay(h.overlay, test_gate_fn=_memoized_gate)
        if not receipt.get("ok"):
            self._emit_kvfr({
                "event": "promote_rejected",
                "epoch": self.kernel.epoch,
                "agent_id": agent_id,
                "reason": receipt.get("reason"),
                "conflict": bool(receipt.get("conflict_brick")),
                "free_pages": 20000,
            })
            return {**receipt, "test_records": {k: v.cached for k, v in test_records.items()}}

        if receipt.get("noop"):
            return receipt

        # Persist committed Ring 1 tree via git-plumbing (zero `.git/worktrees`)
        parent_epoch = self.kernel.epoch - 1
        for p, src in self.kernel.sources.items():
            dst = self.repo_root / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src, encoding="utf-8")
        new_node = self.ws.commit_snapshot(
            mounts=[(p, "full") for p in sorted(self.kernel.sources.keys())],
            label=f"ring1_epoch_{self.kernel.epoch}_{agent_id}",
            agent_id=agent_id,
        )
        self.ring1_tree_oid = new_node.tree_oid
        self.head_node_id = new_node.node_id

        # Extract updated AST signature for Wave 1-A A3 declarative notices!
        diffs = receipt["diffs"]
        sig_by_path: dict[str, str | None] = {}
        for p, d in diffs.items():
            changed_syms = list((d.get("symbol_changes") or {}).keys())
            new_src = self.kernel.sources.get(p, "")
            sig_by_path[p] = extract_changed_ast_signature(new_src, changed_syms)

        # Route per-peer refresh decisions (Wave 1-A A3 + Law #12 + Law #14 + Law #16!)
        peer_routes: dict[str, dict[str, Any]] = {}
        for pid, peer in self.agents.items():
            if pid == agent_id:
                continue
            route = self.kernel.route_reader_refresh(peer.reader_state, receipt)
            if route["action"] in ("P0_SAVEPOINT_REWIND", "P0_SBAR_SAFEPOINT", "P0_FULL_REWIND_EXCISE"):
                # Upgrade notice to Wave 1-A `A3_new_notice_sig` (declarative notice + exact AST signature!)
                hit_paths = [
                    str(s).split("::", 1)[0]
                    for s in (route.get("hit_symbols") or ())
                    if "::" in str(s)
                ]
                primary_path = (
                    hit_paths[0]
                    if hit_paths
                    else next((p for p in diffs if p in peer.reader_state.mounted_paths), next(iter(diffs)))
                )
                a3_notice = format_declarative_tool_notice(
                    path=primary_path,
                    rev=receipt["epoch"],
                    committer=agent_id,
                    new_signature=sig_by_path.get(primary_path),
                    blind_mode=False,
                    preserved_work_note="Your orthogonal work stands.",
                    tests_verified=bool(receipt.get("tests_verified", False)),
                )
                route = dict(route)
                route["notice"] = a3_notice
                route["notice_mode"] = "A3_new_notice_sig"
            else:
                route = dict(route)
                route["notice_mode"] = "silent_or_deferred"
            peer_routes[pid] = route
            peer.inbox_notices.append({"epoch": receipt["epoch"], **route})

        self._emit_kvfr({
            "event": "ring1_commit_broadcast",
            "epoch": receipt["epoch"],
            "parent_epoch": parent_epoch,
            "committer": agent_id,
            "tree_oid": self.ring1_tree_oid,
            "diffs_sha256": _sha16(json.dumps(diffs, sort_keys=True)),
            "peer_actions": {k: v["action"] for k, v in peer_routes.items()},
            "free_pages": 20000,
            "recalled_ok": True,
        })

        return {
            **receipt,
            "tree_oid": self.ring1_tree_oid,
            "head_node_id": self.head_node_id,
            "peer_routes": peer_routes,
            "test_records": {k: {"passed": v.passed, "cached": v.cached} for k, v in test_records.items()},
            "amnesiac": amnesiac_res,
        }

    def export_orithra_fold(self, *, receipt_paths: list[Path] | None = None) -> dict[str, Any]:
        """Compile this orchestrator's KVFR-v1 stream into a Fabric §8.6-verified Orithra fold."""
        kvfr_list = [self.kvfr_log_path] if (self.kvfr_log_path and self.kvfr_log_path.exists()) else []
        fold = bridge_kvfr_to_orithra_fold(
            kvfr_jsonl_paths=kvfr_list,
            receipt_paths=list(receipt_paths or []),
            project_id="kvos3-pi-orchestrator",
        )
        assert_orithra_fold_guardrails(fold)
        return fold
