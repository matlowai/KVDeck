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
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from kvlink.shown_name import shown_name
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS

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
from kvlink.os_core.pattern_buffer import Aside
from kvlink.os_core.shadow_flywheel_logger import (
    bridge_kvfr_to_orithra_fold,
    assert_orithra_fold_guardrails,
)
from kvlink.os_core.tools import FileNotLoaded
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
        self.attached_runtime: Any = None

        # Persist initial Ring 1 snapshot into git object store (never touches `.git/worktrees`)
        self._written: dict[Path, bytes] = {}
        self._aside = Aside(Path.home() / ".local" / "state" / "kvlink" / "set_aside", self.repo_root.name)
        for p, src in initial_sources.items():
            self._to_disk(self.repo_root, p, src)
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
                lines.append(f"  - Slot #{idx:02d}: `{shown_name(rel)}` — live-mutable contract (read mounted slot directly)")
            else:
                dig = self.kernel.digests.get(rel)
                syms = ", ".join(sorted(dig.symbols.keys())[:6]) if dig else ""
                lines.append(f"  - Slot #{idx:02d}: `{shown_name(rel)}` — symbols: {syms}")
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

    def _to_disk(self, root: Path, rel: str, src: str, *, edited: bool = True) -> None:
        """Write a file of the agents. If the person has changed it since we wrote it last, their version is not lost: a file
        that no agent edited stays as they left it, and of any other one their version is kept in a folder of our own."""
        dst, data = root / rel, src.encode("utf-8")
        now = dst.read_bytes() if dst.is_file() else None
        if now != data:
            if now is not None and now != self._written.get(dst):
                if not edited:
                    return
                self._aside.keep(dst, rel, take=False)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        self._written[dst] = data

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
                    self._to_disk(self.repo_root, rel, src, edited=rel in edited_paths)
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
                    self._to_disk(self.repo_root, rel, src, edited=rel in edited_paths)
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
            self._to_disk(self.repo_root, p, src, edited=p in edited_paths)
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

    def attach_runtime(self, runtime: Any) -> dict[str, Any]:
        """Bind a live `KVOSRuntime` so lanes share its Soul, `.kvcore/`, and `StudioTimeMachineDB` WAL."""
        self.attached_runtime = runtime
        return {
            "ok": True,
            "repo_root": str(self.repo_root),
            "runtime_workspace": str(getattr(runtime, "workspace_root", "")),
            "epoch": self.kernel.epoch,
            "tree_oid": self.ring1_tree_oid,
        }

    def run_isolated_lane(
        self,
        agent_id: str,
        prompt: str,
        *,
        runtime: Optional[Any] = None,
        adapter: Optional[Any] = None,
        arch: str = "hybrid_gdn",
        mounted_paths: Optional[set[str]] = None,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tests: Optional[dict[str, Callable[[], None]]] = None,
        auto_promote: bool = True,
        harvest_delta: bool = True,
    ) -> dict[str, Any]:
        """Run an isolated coding lane over Ring 0 `WS=(base_tree, δ)` (ZERO `git worktree`!) and harvest `Δ_goodies`.

        1. Materializes current Ring 1 tree into an isolated ephemeral Ring 0 directory (zero `.git/worktrees`).
        2. Runs a scoped `KVOSRuntime` + `AgentLoop` using `adapter` (or attached runtime's adapter) & parent Soul.
        3. Stages all lane edits strictly into `agent_handle.overlay` (`stage_dirty_edit`).
        4. Optionally promotes via `promote_and_broadcast()` (CAS + write-skew + memoized test gate + Law #14/#15
           `A3_new_notice_sig` peer notices) and syncs promoted files back into parent `KVOSRuntime`.
        5. Runs Subagent-Close `Δ_goodies` / `L3_events` harvesting back into parent `.kvcore/` (256k allowance).
        """
        eff_rt = runtime if runtime is not None else self.attached_runtime
        eff_adapter = adapter if adapter is not None else (getattr(eff_rt, "adapter", None) if eff_rt is not None else None)
        if eff_adapter is None:
            raise ValueError("run_isolated_lane requires an `adapter` or an attached `KVOSRuntime`")

        from kvlink.os_core.runtime import KVOSRuntime

        handle = self.spawn_agent(agent_id, mounted_paths=mounted_paths, arch=arch)
        def may_load(rel: str) -> bool:  # the lane's own folder has no rules and no cuts
            return eff_rt is None or eff_rt.tools.may_load(rel) and not eff_rt.tools.has_cut(rel)

        base_sources = {rel: src for rel, src in self.kernel.sources.items() if may_load(rel)}
        edited_paths: list[str] = []
        read_paths: set[str] = set()
        promotion: Optional[dict[str, Any]] = None
        promoted = False

        with tempfile.TemporaryDirectory(prefix=f"kv_lane_{agent_id}_") as td:
            lane_root = Path(td) / "overlay"
            lane_root.mkdir(parents=True, exist_ok=True)
            for rel, src in base_sources.items():
                dst = lane_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(src, encoding="utf-8")

            soul_src = eff_rt.memory_core.soul if eff_rt is not None else "strict_systems_engineer"
            child_rt = KVOSRuntime(
                lane_root,
                eff_adapter,
                soul_preset=soul_src,
                max_loop_rounds=max_rounds,
                enable_time_machine=False,
                state_dir=lane_root / ".kv_os",  # it ends with the lane
            )
            try:
                loop_res = child_rt.agent_loop.run_to_completion(
                    prompt,
                    max_rounds=max_rounds,
                    max_tokens=max_tokens,
                )
                for te in loop_res.get("tool_events") or []:
                    tname = te.get("tool")
                    targs = te.get("arguments") or {}
                    p = str(targs.get("path") or "").strip()
                    if tname == "read" and p:
                        read_paths.add(p)
            finally:
                child_rt.close()

            for idx, rp in enumerate(sorted(read_paths)):
                if rp in base_sources:
                    self.record_agent_read(agent_id, rp, "<file>", gen_tok=idx + 1)

            # Collect exact Ring 0 delta `δ` from isolated overlay without touching Ring 1 yet
            for rel in sorted(base_sources.keys()):
                fp = lane_root / rel
                if not fp.exists():
                    handle.overlay.write(rel, None)
                    edited_paths.append(rel)
                else:
                    cur_txt = fp.read_text(encoding="utf-8", errors="replace")
                    if cur_txt != base_sources[rel]:
                        self.stage_dirty_edit(agent_id, rel, cur_txt)
                        edited_paths.append(rel)
            for fp in sorted(lane_root.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(lane_root).as_posix()
                if any(part.startswith(".kv") or part == "__pycache__" for part in fp.relative_to(lane_root).parts):
                    continue
                if rel not in base_sources and may_load(rel):
                    cur_txt = fp.read_text(encoding="utf-8", errors="replace")
                    self.stage_dirty_edit(agent_id, rel, cur_txt)
                    edited_paths.append(rel)

        if auto_promote and edited_paths:
            promotion = self.promote_and_broadcast(agent_id, tests=tests)
            promoted = bool(promotion.get("ok") and not promotion.get("noop"))
            if promoted and eff_rt is not None:
                # Sync promoted Ring 1 files into attached parent KVOSRuntime cleanly via AST-CoW!
                for rel in edited_paths:
                    if rel in self.kernel.sources:
                        self._to_disk(eff_rt.workspace_root, rel, self.kernel.sources[rel])
                        with suppress(FileNotLoaded):  # the file is written; it is then not among the loaded ones
                            if rel in eff_rt._handles:
                                eff_rt.patch_file_text(rel, self.kernel.sources[rel])
                            else:
                                eff_rt.mount_file_text(rel, self.kernel.sources[rel])

        harvest_plan_dict: Optional[dict[str, Any]] = None
        harvest_event_id: Optional[str] = None
        if harvest_delta and eff_rt is not None:
            lane_summary = (
                f"Subagent {agent_id} completed in {loop_res.get('rounds', 0)} round(s); "
                f"edited={edited_paths}; promoted={promoted}; "
                f"outcome={str(loop_res.get('final_text') or '')[:300]}"
            )
            plan = eff_rt.context_lifecycle.build_subagent_harvest_prompt(
                parent_l3_state=eff_rt.memory_core.history.render_ledger(),
                subagent_trace_summary=lane_summary,
                subagent_role=agent_id,
                max_tokens=max_tokens,
            )
            harvest_plan_dict = plan.to_dict()
            harvest_event_id = f"subagent:{agent_id}:ep{self.kernel.epoch}"
            eff_rt.memory_core.history.append_event(
                brick_id=edited_paths[0] if edited_paths else None,
                target=agent_id,
                change_summary=f"Subagent lane {agent_id} harvest (edited={edited_paths}, promoted={promoted})",
                why=str(loop_res.get("final_text") or "")[:300],
                source_tag="subagent_harvest",
                event_id=harvest_event_id,
                verification_tier="observed_test" if promoted else "hypothesis",
                metadata={"edited_paths": edited_paths, "promoted": promoted, "tree_oid": self.ring1_tree_oid},
            )
            eff_rt._wrap_deltas.append({
                "ts": round(time.time(), 6),
                "event_id": harvest_event_id,
                "reason": "subagent_close_harvest",
                "agent_id": agent_id,
                "edited_paths": edited_paths,
                "promoted": promoted,
                "max_tokens": plan.max_tokens,
            })
            eff_rt.sync_kvcore_workspace()

        if eff_rt is not None and hasattr(eff_rt, "_record_tm_span"):
            eff_rt._record_tm_span(
                track="subagents",
                kind="subagent_lane",
                label=f"lane:{agent_id}",
                touched_files=edited_paths,
                agent_id=agent_id,
                attributes={
                    "agent_id": agent_id,
                    "rounds": int(loop_res.get("rounds") or 0),
                    "promoted": promoted,
                    "epoch": self.kernel.epoch,
                    "tree_oid": self.ring1_tree_oid[:16],
                    "outcome_ok": bool(loop_res.get("ok", True)),
                },
            )

        return {
            "ok": bool(loop_res.get("ok", True)),
            "agent_id": agent_id,
            "rounds": int(loop_res.get("rounds") or 0),
            "final_text": str(loop_res.get("final_text") or ""),
            "edited_paths": edited_paths,
            "promoted": promoted,
            "promotion": promotion,
            "peer_routes": (promotion or {}).get("peer_routes", {}),
            "harvest_plan": harvest_plan_dict,
            "harvest_event_id": harvest_event_id,
            "tree_oid": self.ring1_tree_oid,
            "set_aside": str(self._aside.folder) if self._aside.folder is not None else None,
            "zero_worktrees": not (self.repo_root / ".git" / "worktrees").exists(),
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
