#!/usr/bin/env python3
"""
KV-OS v3 — Coherency Control Plane Reference Implementation (Laws #11..#16).

Implements the 6-lens Mythos 5.2 reconciled control plane in clean, zero-dependency Python:
  - Law #11: Content-addressed immutable bricks & workspace algebra `WS = (base_tree, delta)`
             (no `git worktree`, no mutable brick names, ABA-proof CAS keys).
  - Law #12: Two-Axis Coherency — Writer Commit Gate (validated strictly against `HEAD ⊕ δ`,
             catching write skew!) decoupled from Reader Snapshot Refresh Policy
             (GDN = turn snapshot; Pure-Attention = RCU `\n\n` safepoints + ARIES pack order).
  - Law #13: Kernel-Derived Evaporating Channel 2 (`τ[i,s]` grounded-progress pheromones with
             `p_loop` half-life collapse; zero hand-written LLM DRAFT shapes; canonical sorted
             renderer so identical views share 1 physical VRAM brick!).
  - Law #14: Footprint-Scoped Observation Channel 3 (`[tried]` vs `[refuted]`, auto-expired on
             Ring 1 footprint edit, point-of-use delivery, CRDT join across `/switch`, plus
             blind-replicator bypass!).
  - Law #15: Tool-Register Declarative Interrupt + SBAR Formatter (zero imperative "MEMORY/STALE"
             trigger words; explicit rev-1 quote provenance + "your Part 1 work stands").
  - Law #16: Refractory Period (max 1 P0 rewind/turn -> 2-turn pin), 20% Auxiliary Decode Cap
             (shed shadow_fork -> scout -> sentinel; never shed CAS/tests), and bounded GC roots.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from kvlink.shown_name import shown_name

from .behavioral_digest import FileDigest, classify_file_change, compute_file_digest

ArchKind = Literal["pure_attention", "hybrid_gdn"]
DeliveryAction = Literal[
    "DEFER_STERILE_COCKPIT",
    "DEFER_REFRACTORY",
    "SILENT_REMAP_SAFEPOINT",
    "TURN_BOUNDARY_DIGEST",
    "P0_SBAR_SAFEPOINT",
    "P0_SAVEPOINT_REWIND",
    "P0_FULL_REWIND_EXCISE",
]


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Law #11: Content-Addressed Workspace Algebra `WS = (base, δ)` (No Worktrees)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContentAddressedBrickKey:
    model_id: str
    codec_id: str
    t0_hash: str
    prefix_hash: str
    path: str
    selector: str
    blob_oid: str

    def id(self) -> str:
        raw = "|".join((
            self.model_id,
            self.codec_id,
            self.t0_hash,
            self.prefix_hash,
            self.path,
            self.selector,
            self.blob_oid,
        ))
        return f"kvb_{_sha16(raw)}"


@dataclass
class WorkspaceOverlay:
    """Private `&mut` Ring 2 delta over a Ring 1 base tree (zero repo clones / worktrees)."""

    agent_id: str
    base_epoch: int
    base_tree: dict[str, str]  # path -> blob_oid at base_epoch
    delta: dict[str, str | None] = field(default_factory=dict)  # path -> new source (None = delete)
    read_set_blobs: dict[str, str] = field(default_factory=dict)  # path -> blob_oid read by agent
    read_symbols: set[str] = field(default_factory=set)  # "path::sym" read by agent
    first_read_tok: dict[str, int] = field(default_factory=dict)  # "path::sym" -> first gen token idx

    def record_read(self, path: str, blob_oid: str, symbols: set[str] | None = None, gen_tok: int = 0) -> None:
        self.read_set_blobs.setdefault(path, blob_oid)
        if symbols:
            for s in symbols:
                key = f"{path}::{s}"
                self.read_symbols.add(key)
                self.first_read_tok.setdefault(key, gen_tok)

    def write(self, path: str, new_source: str | None) -> None:
        self.delta[path] = new_source

    def materialized_tree(self, ring1_sources: dict[str, str]) -> dict[str, str]:
        """Pure function `base ⊕ δ` (does NOT mutate shared Ring 1!)."""
        out = dict(ring1_sources)
        for p, src in self.delta.items():
            if src is None:
                out.pop(p, None)
            else:
                out[p] = src
        return out


# ---------------------------------------------------------------------------
# Law #13: Kernel-Derived Evaporating Channel 2 (`τ[i,s]` Pheromone Claims)
# ---------------------------------------------------------------------------

@dataclass
class PheromoneClaim:
    agent_id: str
    symbol: str
    tau: float
    last_clock: float
    sig_changed: bool = False
    is_locked_stub: bool = False
    stub_signature: str = ""  # ONLY populated once G2-cleared! Never free-form DRAFT!


class KernelChannel2Board:
    """Kernel-derived status board (zero hand-written LLM claims, zero abandoned locks).

    Intensity update (Lens 5 §2.1):
        τ[i,s] <- min(τ_max, τ[i,s] * 2^(-Δ / h_i) + d(event))
        h_i = h0 * (1 - p_loop_i)^2
        d(AST-clean edit) = 1.0 · d(newly green scoped test) = 3.0 · d(thinking/text) = 0.0
    """

    def __init__(self, *, tau_max: float = 8.0, h0: float = 60.0) -> None:
        self.tau_max = tau_max
        self.h0 = h0
        self._claims: dict[tuple[str, str], PheromoneClaim] = {}

    def _effective_tau(self, claim: PheromoneClaim, now_clock: float, p_loop: float) -> float:
        dt = max(0.0, now_clock - claim.last_clock)
        h_i = max(0.25, self.h0 * ((1.0 - max(0.0, min(0.99, p_loop))) ** 2))
        return claim.tau * (2.0 ** (-dt / h_i))

    def deposit_grounded_event(
        self,
        agent_id: str,
        symbol: str,
        *,
        event_kind: Literal["ast_clean_edit", "green_scoped_test", "thinking_only"],
        now_clock: float,
        p_loop: float = 0.0,
        sig_changed: bool = False,
    ) -> float:
        d_val = {"ast_clean_edit": 1.0, "green_scoped_test": 3.0, "thinking_only": 0.0}[event_kind]
        key = (agent_id, symbol)
        prev = self._claims.get(key)
        base = self._effective_tau(prev, now_clock, p_loop) if prev else 0.0
        new_tau = min(self.tau_max, base + d_val)
        if new_tau < 0.5 and prev is None:
            return 0.0
        self._claims[key] = PheromoneClaim(
            agent_id=agent_id,
            symbol=symbol,
            tau=new_tau,
            last_clock=now_clock,
            sig_changed=sig_changed or (prev.sig_changed if prev else False),
            is_locked_stub=prev.is_locked_stub if prev else False,
            stub_signature=prev.stub_signature if prev else "",
        )
        return new_tau

    def publish_g2_locked_stub(self, agent_id: str, symbol: str, signature: str, now_clock: float) -> None:
        """Contracts become visible ONLY once a typed interface stub clears G2 (Law #13)."""
        key = (agent_id, symbol)
        prev = self._claims.get(key)
        tau = max(prev.tau if prev else 2.5, 2.5)
        self._claims[key] = PheromoneClaim(
            agent_id=agent_id,
            symbol=symbol,
            tau=min(self.tau_max, tau),
            last_clock=now_clock,
            sig_changed=True,
            is_locked_stub=True,
            stub_signature=signature,
        )

    def clear_agent_overlay(self, agent_id: str, symbols: set[str] | None = None) -> None:
        """Hard Invariant: claim lifetime NEVER exceeds overlay lifetime (commit/abort/excise)."""
        to_del = [
            k for k in self._claims
            if k[0] == agent_id and (symbols is None or k[1] in symbols)
        ]
        for k in to_del:
            del self._claims[k]

    def active_entries(self, now_clock: float, p_loop_by_agent: dict[str, float] | None = None) -> list[dict[str, Any]]:
        p_map = p_loop_by_agent or {}
        live: list[dict[str, Any]] = []
        expired: list[tuple[str, str]] = []
        for key, claim in sorted(self._claims.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            eff = self._effective_tau(claim, now_clock, p_map.get(claim.agent_id, 0.0))
            if eff < 0.5:
                expired.append(key)
                continue
            tier = "EXCLUSIVE" if eff >= 2.0 else "ADVISORY"
            live.append({
                "symbol": claim.symbol,
                "owner": claim.agent_id,
                "tier": tier,
                "tau": round(eff, 2),
                "sig_changed": claim.sig_changed,
                "locked_stub": claim.stub_signature if claim.is_locked_stub else "",
            })
        for k in expired:
            del self._claims[k]
        return live

    def render_canonical(
        self,
        now_clock: float,
        *,
        scope_symbols: set[str] | None = None,
        p_loop_by_agent: dict[str, float] | None = None,
        flag_only: bool = True,
    ) -> str:
        """Canonical sorted renderer with ZERO timestamps/IDs so identical views share 1 VRAM brick.

        Wave 1-B Lock (`kill_proposed_draft_shapes: True`): `flag_only=True` defaults to
        kernel-derived status lines (4/4 = 100%, -39% vs isolate, -22% vs draft_true) and
        never leaks unverified DRAFT shapes into peer contexts.
        """
        entries = self.active_entries(now_clock, p_loop_by_agent)
        lines: list[str] = []
        for e in entries:
            if scope_symbols is not None and not any(
                e["symbol"] == s or e["symbol"].startswith(s + "::") or s.startswith(e["symbol"].split("::")[0])
                for s in scope_symbols
            ):
                continue
            if not flag_only and e["locked_stub"]:
                lines.append(
                    f"[contract {e['locked_stub']} · owner {e['owner']} · lands on green tests]"
                )
            else:
                sig_flag = "sig_changed=yes" if e["sig_changed"] else "body_only"
                lines.append(
                    f"[active_edit {e['symbol']} · owner {e['owner']} · {e['tier']} · {sig_flag}]"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Law #14: Footprint-Scoped Observation Channel 3 (CRDT Semilattice + Join)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ObservationEntry:
    key: str  # semantic key: e.g. "pytest:tests/test_auth.py::test_exp"
    agent_id: str
    cmd: str
    exit_code: int
    fail_sig: str
    reading: str  # agent's own hypothesis (explicitly labeled as reading, NOT truth!)
    footprint_oids: tuple[tuple[str, str], ...]  # sorted ((path, blob_oid), ...)
    epoch: int
    reproducers: tuple[str, ...] = ()

    @property
    def status(self) -> Literal["tried", "refuted"]:
        return "refuted" if len(set(self.reproducers)) >= 2 else "tried"


class ScopedChannel3CRDT:
    """Bounded join-semilattice for tool-verified observations (Law #14).

    Never monotone across repo mutations: entries auto-expire when HEAD touches any
    blob OID in `footprint_oids`. Join commutes with top-K truncation under total order.
    """

    def __init__(self, *, max_entries: int = 12) -> None:
        self.max_entries = max_entries
        self.epoch: int = 0
        self._entries: dict[str, ObservationEntry] = {}

    def record_observation(
        self,
        *,
        key: str,
        agent_id: str,
        cmd: str,
        exit_code: int,
        fail_sig: str,
        reading: str,
        footprint_oids: dict[str, str],
        epoch: int,
    ) -> ObservationEntry:
        self.epoch = max(self.epoch, epoch)
        fp_tuple = tuple(sorted(footprint_oids.items()))
        existing = self._entries.get(key)
        if existing and existing.footprint_oids == fp_tuple and existing.fail_sig == fail_sig:
            repro = tuple(sorted(set(existing.reproducers) | {agent_id}))
            entry = ObservationEntry(
                key=key,
                agent_id=existing.agent_id,
                cmd=existing.cmd,
                exit_code=exit_code,
                fail_sig=fail_sig,
                reading=existing.reading,
                footprint_oids=fp_tuple,
                epoch=max(existing.epoch, epoch),
                reproducers=repro,
            )
        else:
            entry = ObservationEntry(
                key=key,
                agent_id=agent_id,
                cmd=cmd,
                exit_code=exit_code,
                fail_sig=fail_sig,
                reading=reading,
                footprint_oids=fp_tuple,
                epoch=epoch,
                reproducers=(agent_id,),
            )
        self._entries[key] = entry
        self._truncate()
        return entry

    def _truncate(self) -> None:
        if len(self._entries) <= self.max_entries:
            return
        # Fixed total order: highest epoch, then refuted before tried, then lexicographical key
        ordered = sorted(
            self._entries.values(),
            key=lambda e: (-e.epoch, 0 if e.status == "refuted" else 1, e.key),
        )
        self._entries = {e.key: e for e in ordered[: self.max_entries]}

    def gc_against_head(self, head_oids: dict[str, str]) -> list[str]:
        """Auto-invalidate entries whose footprint blobs differ from Ring 1 HEAD."""
        stale: list[str] = []
        for k, e in list(self._entries.items()):
            for path, oid in e.footprint_oids:
                if head_oids.get(path) != oid:
                    stale.append(k)
                    del self._entries[k]
                    break
        return stale

    def join(self, other: "ScopedChannel3CRDT", head_oids: dict[str, str]) -> "ScopedChannel3CRDT":
        """Associative, commutative, idempotent join (used on `/switch` instead of overwrite!)."""
        merged = ScopedChannel3CRDT(max_entries=self.max_entries)
        merged.epoch = max(self.epoch, other.epoch)
        all_keys = sorted(set(self._entries.keys()) | set(other._entries.keys()))
        for k in all_keys:
            a = self._entries.get(k)
            b = other._entries.get(k)
            if a is None:
                pick = b
            elif b is None:
                pick = a
            elif a.footprint_oids == b.footprint_oids and a.fail_sig == b.fail_sig:
                repro = tuple(sorted(set(a.reproducers) | set(b.reproducers)))
                winner = a if (a.epoch, a.agent_id, a.cmd, a.reading) >= (b.epoch, b.agent_id, b.cmd, b.reading) else b
                pick = ObservationEntry(
                    key=k,
                    agent_id=min(a.agent_id, b.agent_id),
                    cmd=winner.cmd,
                    exit_code=winner.exit_code,
                    fail_sig=a.fail_sig,
                    reading=winner.reading,
                    footprint_oids=a.footprint_oids,
                    epoch=max(a.epoch, b.epoch),
                    reproducers=repro,
                )
            else:
                pick = a if (a.epoch, a.agent_id, a.key, a.fail_sig, a.reading) >= (b.epoch, b.agent_id, b.key, b.fail_sig, b.reading) else b
            assert pick is not None
            merged._entries[k] = pick
        merged.gc_against_head(head_oids)
        merged._truncate()
        return merged

    def query_point_of_use(
        self,
        *,
        head_oids: dict[str, str],
        target_paths: set[str],
        blind_replicator: bool = False,
    ) -> list[str]:
        """Deliver ONLY matching, non-stale observations at point of use (hidden for blind scout)."""
        if blind_replicator:
            return []
        self.gc_against_head(head_oids)
        out: list[str] = []
        for k in sorted(self._entries.keys()):
            e = self._entries[k]
            fp_paths = {p for p, _ in e.footprint_oids}
            if target_paths and not (fp_paths & target_paths):
                continue
            out.append(
                f"[{e.status} by {e.agent_id} @ ep{e.epoch} · {e.cmd} -> exit {e.exit_code} ({e.fail_sig}) "
                f"· {e.agent_id}'s reading: {e.reading} · reproduced: {len(set(e.reproducers)) - 1}]"
            )
        return out


# ---------------------------------------------------------------------------
# Laws #12, #15, #16: Two-Axis MVCC Ring 1 + Tool-Register SBAR + Refractory
# ---------------------------------------------------------------------------

@dataclass
class AgentReaderState:
    agent_id: str
    arch: ArchKind
    snapshot_epoch: int
    thinking_open: bool = True
    gen_tokens: int = 0
    turn_idx: int = 0
    p0_rewinds_this_turn: int = 0
    refractory_until_turn: int = -1
    savepoint_tokens: list[int] = field(default_factory=list)  # `\n\n` safepoints
    mounted_paths: set[str] = field(default_factory=set)
    overlay: WorkspaceOverlay | None = None


def format_declarative_tool_notice(
    *,
    path: str,
    rev: int,
    committer: str,
    new_signature: str | None = None,
    preserved_work_note: str | None = None,
    blind_mode: bool = False,
    tests_verified: bool = False,
) -> str:
    """Law #15: Calm third-person tool-result register + SBAR anchor (zero imperative/STALE/KV words)."""
    status_suffix = " · tests pass" if tests_verified else ""
    lines = [f"[file_changed {shown_name(path)} rev {rev} · {committer}{status_suffix}]"]
    if new_signature and not blind_mode:
        lines.append(new_signature)
    tail = f"Earlier quotes of this file in this reasoning are from rev {max(1, rev - 1)}."
    if preserved_work_note:
        tail += f" {preserved_work_note}"
    lines.append(tail)
    return "\n".join(lines) + "\n"


class AuxiliaryComputeBudget:
    """Law #16: Conserve swarm tok/s — cap auxiliary decode at <= 20% and enforce shed order."""

    def __init__(self, max_aux_fraction: float = 0.20) -> None:
        self.max_aux_fraction = max_aux_fraction
        self.builder_tokens: int = 0
        self.aux_tokens: int = 0

    def admit(self, kind: Literal["cas_commit", "test_exec", "sentinel", "scout", "shadow_fork"], est_tokens: int) -> bool:
        if kind in ("cas_commit", "test_exec"):
            return True  # NEVER shed commit CAS or test execution!
        total = max(1, self.builder_tokens + self.aux_tokens + est_tokens)
        proj_frac = (self.aux_tokens + est_tokens) / total
        # Shed priority: shadow_fork sheds first (>12%), scout next (>16%), sentinel last (>20%)
        cap = {
            "shadow_fork": self.max_aux_fraction * 0.60,
            "scout": self.max_aux_fraction * 0.80,
            "sentinel": self.max_aux_fraction,
        }[kind]
        if proj_frac > cap:
            return False
        self.aux_tokens += est_tokens
        return True


class KVOSv3CoherencyKernel:
    """Headless reference coordinator implementing Laws #11..#16 + #18."""

    def __init__(
        self,
        initial_sources: dict[str, str],
        *,
        codeowners: dict[str, str] | None = None,
    ) -> None:
        self.epoch: int = 1
        self.sources: dict[str, str] = dict(initial_sources)
        self.oids: dict[str, str] = {p: _sha16(s) for p, s in initial_sources.items()}
        self.digests: dict[str, FileDigest] = {
            p: compute_file_digest(p, s) for p, s in initial_sources.items()
        }
        self.codeowners: dict[str, str] = dict(codeowners or {})
        self.ch2 = KernelChannel2Board()
        self.ch3 = ScopedChannel3CRDT()
        self.budget = AuxiliaryComputeBudget()
        self.conflict_bricks: list[dict[str, Any]] = []

    def spawn_overlay(self, agent_id: str) -> WorkspaceOverlay:
        return WorkspaceOverlay(
            agent_id=agent_id,
            base_epoch=self.epoch,
            base_tree=dict(self.oids),
        )

    def promote_overlay(
        self,
        overlay: WorkspaceOverlay,
        *,
        test_gate_fn: Any = None,
    ) -> dict[str, Any]:
        """Axis A (Writer Commit Gate): validate BOTH write-set AND read-set against HEAD ⊕ δ!

        Prevents write skew (Lens 1 Flaw #4): if any file in `overlay.read_set_blobs` changed
        in Ring 1 since `overlay.base_epoch` with a SIGNATURE_BREAKING or CONTRACT_BEHAVIORAL
        diff, reject promotion and emit a First-Class Conflict Brick (Lens 4 Unlock #3)!
        """
        if not overlay.delta:
            return {"ok": True, "noop": True, "epoch": self.epoch}

        # 1) Write-set CAS conflict check against HEAD
        write_conflicts: list[dict[str, Any]] = []
        for path in sorted(overlay.delta.keys()):
            base_oid = overlay.base_tree.get(path)
            head_oid = self.oids.get(path)
            if base_oid != head_oid:
                write_conflicts.append({
                    "kind": "write_write_conflict",
                    "path": path,
                    "base_oid": base_oid,
                    "head_oid": head_oid,
                    "ours_src": overlay.delta[path],
                    "theirs_src": self.sources.get(path),
                })

        # 2) Read-set write-skew check against HEAD (SSI-lite!)
        skew_conflicts: list[dict[str, Any]] = []
        for rpath, read_oid in sorted(overlay.read_set_blobs.items()):
            if rpath in overlay.delta:
                continue
            head_oid = self.oids.get(rpath)
            if head_oid != read_oid:
                skew_conflicts.append({
                    "kind": "write_skew_read_stale",
                    "path": rpath,
                    "read_oid": read_oid,
                    "head_oid": head_oid,
                })

        if write_conflicts or skew_conflicts:
            conflict_brick = {
                "conflict_id": f"cfl_{self.epoch}_{overlay.agent_id}",
                "agent_id": overlay.agent_id,
                "base_epoch": overlay.base_epoch,
                "head_epoch": self.epoch,
                "write_conflicts": write_conflicts,
                "skew_conflicts": skew_conflicts,
            }
            self.conflict_bricks.append(conflict_brick)
            return {"ok": False, "reason": "cas_or_write_skew_conflict", "conflict_brick": conflict_brick}

        # 3) Validate candidate `HEAD ⊕ δ` (NEVER stale `base ⊕ δ`!)
        candidate_tree = overlay.materialized_tree(self.sources)
        if test_gate_fn is not None and not test_gate_fn(candidate_tree):
            return {"ok": False, "reason": "test_gate_failed_on_head_plus_delta", "epoch": self.epoch}

        # 4) Compute 3-hash behavioral diffs & atomically commit Ring 1
        diffs: dict[str, dict[str, Any]] = {}
        new_digests: dict[str, FileDigest] = {}
        for path, new_src in overlay.delta.items():
            if new_src is None:
                diffs[path] = {"path": path, "classification": "SIGNATURE_BREAKING", "symbol_changes": {"<file>": "SIGNATURE_BREAKING"}}
            else:
                nd = compute_file_digest(path, new_src)
                new_digests[path] = nd
                old_d = self.digests.get(path)
                if old_d is None:
                    diffs[path] = {"path": path, "classification": "SIGNATURE_BREAKING", "symbol_changes": {"<file>": "SIGNATURE_BREAKING"}}
                else:
                    diffs[path] = classify_file_change(old_d, nd)

        self.epoch += 1
        for path, new_src in overlay.delta.items():
            if new_src is None:
                self.sources.pop(path, None)
                self.oids.pop(path, None)
                self.digests.pop(path, None)
            else:
                self.sources[path] = new_src
                self.oids[path] = _sha16(new_src)
                self.digests[path] = new_digests[path]

        # Hard invariant (Law #13): clear agent's Channel 2 claims on commit + GC stale Channel 3 facts (Law #14)
        self.ch2.clear_agent_overlay(overlay.agent_id)
        expired_ch3 = self.ch3.gc_against_head(self.oids)

        return {
            "ok": True,
            "epoch": self.epoch,
            "committer": overlay.agent_id,
            "diffs": diffs,
            "expired_ch3": expired_ch3,
            "tests_verified": test_gate_fn is not None,
        }

    def route_reader_refresh(
        self,
        reader: AgentReaderState,
        commit_receipt: dict[str, Any],
    ) -> dict[str, Any]:
        """Axis B (Reader Snapshot Refresh Policy — Laws #12, #15, #16)."""
        # Hard physical invariant: NEVER inject while thinking_open == False (Sterile Cockpit!)
        if not reader.thinking_open:
            return {"action": "DEFER_STERILE_COCKPIT", "rewind_to_tok": None, "notice": ""}

        # Law #16 Refractory Period bound against livelock
        if reader.turn_idx <= reader.refractory_until_turn:
            return {"action": "DEFER_REFRACTORY", "rewind_to_tok": None, "notice": ""}

        diffs: dict[str, dict[str, Any]] = commit_receipt["diffs"]
        touched_mounted = [p for p in diffs if p in reader.mounted_paths]
        if not touched_mounted:
            return {"action": "SILENT_REMAP_SAFEPOINT", "rewind_to_tok": None, "notice": ""}

        # Check symbol-granular read intersection (ARIES physical-vs-logical split -> kills false sharing!)
        ov = reader.overlay
        read_hit_syms: list[str] = []
        earliest_read_tok: int | None = None
        highest_sev = "COSMETIC_SILENT"
        sev_rank = {"COSMETIC_SILENT": 0, "BODY_UNKNOWN": 1, "CONTRACT_BEHAVIORAL": 2, "SIGNATURE_BREAKING": 3}

        for p in touched_mounted:
            d = diffs[p]
            cls = d["classification"]
            if sev_rank[cls] > sev_rank[highest_sev]:
                highest_sev = cls
            if ov is not None:
                for sym in d.get("symbol_changes", {}):
                    full_key = f"{p}::{sym}"
                    if full_key in ov.read_symbols or f"{p}::<file>" in ov.read_symbols:
                        read_hit_syms.append(full_key)
                        tok_i = ov.first_read_tok.get(full_key, 0)
                        if earliest_read_tok is None or tok_i < earliest_read_tok:
                            earliest_read_tok = tok_i

        # False sharing / cosmetic / unread check
        if highest_sev == "COSMETIC_SILENT" or not read_hit_syms:
            if reader.arch == "hybrid_gdn":
                # Hard GDN physical invariant: NEVER in-place mid-decode swap on GDN!
                return {"action": "TURN_BOUNDARY_DIGEST", "rewind_to_tok": None, "notice": ""}
            return {"action": "SILENT_REMAP_SAFEPOINT", "rewind_to_tok": None, "notice": ""}

        # True read-set hit on a behavioral/signature break!
        if reader.p0_rewinds_this_turn >= 1:
            # Law #16: 2nd P0 in same turn triggers 2-turn refractory pin to turn boundary!
            reader.refractory_until_turn = reader.turn_idx + 2
            return {"action": "DEFER_REFRACTORY", "rewind_to_tok": None, "notice": ""}

        reader.p0_rewinds_this_turn += 1
        hit_paths = [
            s.split("::", 1)[0]
            for s in read_hit_syms
            if "::" in s
        ]
        primary_path = hit_paths[0] if hit_paths else touched_mounted[0]
        hit_syms_on_primary = [
            s.split("::", 1)[1]
            for s in read_hit_syms
            if s.startswith(f"{primary_path}::") and not s.endswith("::<file>")
        ]
        changed_syms = hit_syms_on_primary or list((diffs.get(primary_path, {}).get("symbol_changes") or {}).keys())
        new_sig = extract_changed_ast_signature(self.sources.get(primary_path, ""), changed_syms)
        notice = format_declarative_tool_notice(
            path=primary_path,
            rev=commit_receipt["epoch"],
            committer=commit_receipt["committer"],
            new_signature=new_sig,
            blind_mode=False if new_sig else True,
            preserved_work_note="Your orthogonal work stands.",
            tests_verified=bool(commit_receipt.get("tests_verified", False)),
        )

        # Lenses 1+3+4 Unlock: Self-Adjusting Savepoint Rewind (rewind to last clean `\n\n` BEFORE first read!)
        clean_savepoints = [sp for sp in reader.savepoint_tokens if earliest_read_tok is not None and sp < earliest_read_tok]
        if clean_savepoints:
            return {
                "action": "P0_SAVEPOINT_REWIND",
                "rewind_to_tok": max(clean_savepoints),
                "notice": notice,
                "notice_mode": "A3_new_notice_sig" if new_sig else "A3_declarative",
                "hit_symbols": read_hit_syms,
            }

        if reader.arch == "hybrid_gdn":
            return {
                "action": "P0_FULL_REWIND_EXCISE",
                "rewind_to_tok": 0,
                "notice": notice,
                "notice_mode": "A3_new_notice_sig" if new_sig else "A3_declarative",
                "hit_symbols": read_hit_syms,
            }

        # Pure-attention deep `<think>` with no earlier savepoint -> declarative SBAR notice at `\n\n` safepoint
        return {
            "action": "P0_SBAR_SAFEPOINT",
            "rewind_to_tok": None,
            "notice": notice,
            "notice_mode": "A3_new_notice_sig" if new_sig else "A3_declarative",
            "hit_symbols": read_hit_syms,
        }


def extract_changed_ast_signature(source: str, changed_symbols: list[str] | None = None) -> str | None:
    """Extract compact verbatim AST signature for the first changed Python function/method (Wave 1-A A3).

    `changed_symbols`: names as in `FileDigest.symbols`, such as `Reader.__init__`, or else that of one class would be shown for that of another."""
    if not source:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if changed_symbols:
        symbols = compute_file_digest("source.py", source).symbols
        begin = {symbols[s].lineno for s in changed_symbols if s in symbols}
        functions = [n for n in functions if n.lineno in begin]
    node = next(iter(functions), None)
    if node is None:
        return None
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{node.name}({ast.unparse(node.args)}){ret}"


def route_hotswap_regime(
    *,
    read_flag: bool,
    gen_tokens: int,
    behavioral_digest_changed: bool = True,
    context_tokens: int = 49152,
    thinking_open: bool = True,
    shallow_gen_threshold: int = 1500,
    deep_context_threshold: int = 65536,
) -> dict[str, Any]:
    """Locked 3-Regime Production Matrix validated across Wave 1-A + 1-B + 1-D (114 live 64k runs).

    1. `thinking_open == False` -> `DEFER_STERILE_COCKPIT` (Law #16 fail-closed).
    2. `read_flag == False` or `behavioral_digest_changed == False` -> `SILENT_SWAP` (0 inject tok, 8/8 = 100%).
    3. `read_flag == True` + shallow (`gen_tokens < 1500` & `context_tokens < 65536`) -> `CANCEL_RESTART` on 1x CoW v2 brick.
    4. `read_flag == True` + deep (`gen_tokens >= 1500` or `context_tokens >= 65536`) -> `A3_new_notice_sig` (6/6 = 100%, 0 chimeras).
    """
    if not thinking_open:
        return {
            "regime": "DEFER_STERILE_COCKPIT",
            "excise_think_mode": None,
            "inject_notice": False,
            "reason": "Sterile Cockpit active (thinking_open=False); defer until turn boundary.",
        }
    if not behavioral_digest_changed or not read_flag:
        return {
            "regime": "SILENT_SWAP",
            "excise_think_mode": "none",
            "inject_notice": False,
            "reason": "Unread slot or cosmetic change (KV-TLB bit=0); silent CoW swap preserves 100% orthogonal work with 0 inject tokens.",
        }
    if int(gen_tokens) < int(shallow_gen_threshold) and int(context_tokens) < int(deep_context_threshold):
        return {
            "regime": "CANCEL_RESTART",
            "excise_think_mode": "rewind_to_prompt",
            "inject_notice": False,
            "reason": "Read slot + shallow direct work (<1500t, <64k ctx); fast 1x CoW v2 cancel-and-restart avoids sunk-cost bleed.",
        }
    return {
        "regime": "A3_new_notice_sig",
        "excise_think_mode": "none",
        "inject_notice": True,
        "reason": "Read slot + deep reasoning/long-context; inject declarative A3 notice with exact AST new_signature= (never <kv_update>).",
    }
