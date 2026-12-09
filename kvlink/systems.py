"""KVLink 4-System Tick: CompileSystem, PagerSystem, BinderSystem, ThinkSystem."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from .ecs import Entity, TableKind, WorldKernel, sha256_short
from .join_table import (
    CuratorCandidate,
    CuratorPolicy,
    build_balanced_brick0,
    ensure_warm_manifold_floor,
    extract_file_join_entry,
    pack_cohesive_files,
    rank_files_by_prompt_overlap,
    verify_referential_integrity,
)

# Engine Law #1: Strictly in-domain software-engineering anchor used ONLY when the
# live entity registry has too few files to clear the >= 512-token warm-manifold floor.
# (Zero off-domain oceanography/dendrochronology prose!)
IN_DOMAIN_WARM_FLOOR_PROTOCOL = (
    "### [KVLINK WORKSPACE PROTOCOL — IN-DOMAIN STRUCTURAL ANCHOR]\n"
    "1. Every mounted [T1_REFERENCE] and [T2_LIVE_CODE] block holds the verbatim, authoritative\n"
    "   source state for the current workspace revision. Superseded edits are evicted before linking.\n"
    "2. Inspect function signatures, class methods, exported constants, module imports, and\n"
    "   cross-file dependency edges listed in the registry and back join-table before proposing edits.\n"
    "3. When tracing a failure across modules, verify callers, callees, default parameter values,\n"
    "   exception paths, type invariants, and unit-test assertions directly against the mounted code.\n"
    "4. Respect [STALE_SINCE_REV_*] dependency flags and [RULED_OUT_DEAD_ENDS] ledger notes so\n"
    "   previously invalidated hypotheses are not repeated across multi-turn debugging steps.\n"
    "5. Keep surgical patches minimal, syntactically valid, and strictly grounded in exact lines\n"
    "   present in the mounted repository files.\n"
)

TABLE_ORDER = {
    TableKind.T0_SCHEMA: 0,
    TableKind.T1_REFERENCE: 1,
    TableKind.T2_LIVE_CODE: 2,
    TableKind.T3_WORKING_MEM: 3,
    TableKind.T4_TRAJECTORY: 4,
}


class BinderSystem:
    """Projects T0 Entity Registry (Law #1/#9 Front Anchor >= 512t) and Live Back Join-Table Binder."""

    def render_t0_registry(self, world: WorldKernel, system_prompt: str) -> str:
        entities_sorted = sorted(world.entities.values(), key=lambda e: (TABLE_ORDER[e.table], e.id))
        code_files: List[Tuple[str, str]] = [
            (e.title or e.id, e.content)
            for e in entities_sorted
            if e.table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)
        ]

        header = (
            "<|im_start|>system\n"
            + system_prompt.strip()
            + "\n<|im_end|>\n<|im_start|>user\n"
            + f"### [T0_SCHEMA] KVLink Relational Attention Database Registry (rev={world.rev})\n"
            + "Mounted entities below are live, authoritative state tables. Older versions have been physically scrubbed.\n\n"
        )
        reg_lines = [
            f"- [{ent.table.value}] {ent.id} ({ent.title}) :: {ent.ast_signature}"
            for ent in entities_sorted
        ]

        # Law #9: Round-robin balanced Brick-0 symbol map when >= 2 code/ref files exist
        balanced_b0 = build_balanced_brick0(code_files, repo=f"kvlink-rev-{world.rev}") if len(code_files) >= 2 else ""
        body = header + "\n".join(reg_lines) + "\n"
        if balanced_b0:
            body += "\n" + balanced_b0 + "\n"

        # Law #1: Clear >= 512-token warm-manifold floor strictly with in-domain content (zero off-domain padding!)
        if len(body) < 2400:
            floor_sources: List[Tuple[str, str]] = list(code_files) if code_files else [
                ("workspace_protocol.md", IN_DOMAIN_WARM_FLOOR_PROTOCOL)
            ]
            if not any(len(src) >= 1600 for _, src in floor_sources):
                floor_sources.append(("workspace_protocol.md", IN_DOMAIN_WARM_FLOOR_PROTOCOL))
            body = ensure_warm_manifold_floor(body, floor_sources, min_tokens=600)
        return body + "\n"

    def render_back_join_binder(
        self,
        world: WorldKernel,
        active_fold_id: Optional[str],
        mounted_ids: List[str],
        use_stale_flags: bool = True,
        use_ledger_ruled_out: bool = True,
        use_rich_join_table: bool = True,
    ) -> str:
        mounted_set = set(mounted_ids)
        relevant_edges = [
            e for e in world.edges
            if e.src in mounted_set or e.dst in mounted_set
        ]
        has_ledger = bool(
            world.done_items
            or (use_ledger_ruled_out and world.ruled_out)
            or world.future_plans
            or (active_fold_id and active_fold_id in world.folds)
        )
        # Engine Law #7 (Single-File Guard): omit redundant multi-file join-table when <= 1 entity
        # is mounted and no cross-table edges or working ledger notes exist!
        if len(mounted_ids) <= 1 and not relevant_edges and not has_ledger:
            return ""

        lines = [
            f"\n### LIVE LINKAGE BINDER (rev={world.rev} — authoritative cross-table join state)",
        ]
        if active_fold_id and active_fold_id in world.folds:
            f = world.folds[active_fold_id]
            lines.append(f"- [ACTIVE_GOAL:{f.id}] {f.goal}")

        lines.append("- [MOUNTED_TABLES]:")
        for eid in mounted_ids:
            ent = world.entities[eid]
            if use_stale_flags and ent.stale_since_rev:
                stale_tag = f" [STALE_SINCE_REV_{ent.stale_since_rev}: {ent.stale_reason}]"
            else:
                stale_tag = " [FRESH]"
            if use_rich_join_table and ent.table in (TableKind.T2_LIVE_CODE, TableKind.T1_REFERENCE):
                sig = extract_file_join_entry(ent.title or ent.id, ent.content)
                lines.append(f"  * [{ent.table.value}] {ent.id} (rev={ent.rev}){stale_tag} :: {sig}")
            else:
                lines.append(f"  * [{ent.table.value}] {ent.id} (rev={ent.rev}){stale_tag}")

        if relevant_edges:
            lines.append("- [CROSS_TABLE_EDGES]:")
            for e in relevant_edges:
                st = (
                    f" [STALE_SINCE_REV_{e.stale_since_rev} — CONFLICT CHECK NEEDED]"
                    if (use_stale_flags and e.stale_since_rev)
                    else ""
                )
                nt = f" ({e.note})" if e.note else ""
                lines.append(f"  * [{e.src}] --{e.rel}--> [{e.dst}]{nt}{st}")

        if world.done_items:
            lines.append("- [RECENTLY_DONE]: " + " | ".join(world.done_items))
        if use_ledger_ruled_out and world.ruled_out:
            lines.append("- [RULED_OUT_DEAD_ENDS]: " + " | ".join(world.ruled_out))
        if world.future_plans:
            lines.append("- [FUTURE_PLANS]: " + " | ".join(world.future_plans))

        lines.append("")
        return "\n".join(lines) + "\n"


class CompileSystem:
    """Compiles dirty entities into Warm-Canonical .kvb3 bricks in O(brick) via writer_ctx."""

    def __init__(self, nvme_cache_dir: Optional[str] = None) -> None:
        self.nvme_cache_dir = Path(
            nvme_cache_dir
            or os.environ.get("KVLINK_KVB_CACHE_DIR")
            or str(Path.home() / ".cache" / "kvlink" / "kvb_cache")
        )
        self.last_primer_hash = "init"
        self.last_t0_text = ""
        self._tracked_bricks: Dict[str, str] = {}  # entity_id -> compiled_brick_id

    def sync(
        self,
        world: WorldKernel,
        client: KVLinkDaemonClient,
        binder_sys: BinderSystem,
        system_prompt: str,
        use_nvme_kvb_cache: bool = False,
        min_brick_tokens: int = 256,
    ) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "primer_rebuilt": False,
            "primer_ms": 0.0,
            "compiled_bricks": [],
            "nvme_loaded_bricks": [],
            "reused_bricks": [],
            "freed_orphan_bricks": [],
            "inline_tail_entities": [],
            "compile_total_ms": 0.0,
            "nvme_load_total_ms": 0.0,
            "nvme_load_total_bytes": 0,
            "early_cutoffs": world.early_cutoffs,
        }

        # Reclaim daemon RAM bricks for entities removed via WorldKernel.remove() (zero orphan leaks!)
        removed_eids = [eid for eid in list(self._tracked_bricks.keys()) if eid not in world.entities]
        for eid in removed_eids:
            orphan_bid = self._tracked_bricks.pop(eid)
            if orphan_bid:
                client.free_brick(orphan_bid)
                stats["freed_orphan_bricks"].append(orphan_bid)

        if world.schema_dirty:
            t0_text = binder_sys.render_t0_registry(world, system_prompt)
            self.last_t0_text = t0_text
            self.last_primer_hash = sha256_short(t0_text)
            r = client.set_primer(t0_text, keep_b0=True)
            world.schema_dirty = False
            world.schema_rebuilds += 1
            stats["primer_rebuilt"] = True
            stats["primer_ms"] = r["primer_ms"]
            stats["primer_tokens"] = r["primer_tokens"]
            stats["writer_hash"] = r["writer_hash"]

        if use_nvme_kvb_cache:
            self.nvme_cache_dir.mkdir(parents=True, exist_ok=True)

        min_chars = max(0, int(min_brick_tokens) * 4)
        for ent in sorted(world.entities.values(), key=lambda e: (TABLE_ORDER[e.table], e.id)):
            text = world.render_entity_brick_text(ent)
            # Engine Law #5: tiny/hot mutable entities (< min_brick_tokens) live in causally-fresh S2 tail!
            if min_chars > 0 and len(text) < min_chars:
                if ent.compiled_brick_id:
                    client.free_brick(ent.compiled_brick_id)
                    self._tracked_bricks.pop(ent.id, None)
                    ent.compiled_brick_id = None
                    ent.compiled_hash = None
                    ent.compiled_tokens = 0
                stats["inline_tail_entities"].append(ent.id)
                continue

            if ent.is_dirty:
                old_id = ent.compiled_brick_id
                new_id = f"{ent.id}@r{ent.rev}_{ent.content_hash[:6]}"
                base_stem = f"{self.last_primer_hash}_{ent.id.replace(':', '_').replace('/', '_')}_{ent.content_hash}"
                cache_kvb3 = self.nvme_cache_dir / f"{base_stem}.kvb3"
                cache_kvb1 = self.nvme_cache_dir / f"{base_stem}.kvb"
                existing_cache = cache_kvb3 if cache_kvb3.exists() else (cache_kvb1 if cache_kvb1.exists() else None)
                if use_nvme_kvb_cache and existing_cache is not None:
                    r = client.load_brick(new_id, str(existing_cache))
                    if old_id and old_id != new_id:
                        client.free_brick(old_id)
                    ent.compiled_brick_id = new_id
                    ent.compiled_hash = ent.content_hash
                    ent.compiled_tokens = int(r["tokens"])
                    self._tracked_bricks[ent.id] = new_id
                    brick_bytes = int(r.get("bytes", 0) or 0)
                    if brick_bytes == 0 and existing_cache.exists():
                        try:
                            brick_bytes = int(existing_cache.stat().st_size)
                        except OSError:
                            brick_bytes = 0
                    stats["nvme_loaded_bricks"].append({
                        "entity": ent.id,
                        "brick_id": new_id,
                        "tokens": ent.compiled_tokens,
                        "bytes": brick_bytes,
                        "load_ms": float(r["load_ms"]),
                        "read_ms": float(r.get("read_ms", r["load_ms"])),
                        "verify_ms": float(r.get("verify_ms", 0.0)),
                        "upload_ms": float(r.get("upload_ms", 0.0)),
                        "io_mode": str(r.get("io_mode", "pread")),
                        "brick_format": str(r.get("brick_format", "kvb3")),
                    })
                    stats["nvme_load_total_ms"] += float(r["load_ms"])
                    stats["nvme_load_total_bytes"] += brick_bytes
                    continue

                r = client.compile_brick(new_id, text)
                if old_id and old_id != new_id:
                    client.free_brick(old_id)
                ent.compiled_brick_id = new_id
                ent.compiled_hash = ent.content_hash
                ent.compiled_tokens = int(r["tokens"])
                self._tracked_bricks[ent.id] = new_id
                if use_nvme_kvb_cache:
                    client.save_brick(new_id, str(cache_kvb3))
                stats["compiled_bricks"].append({
                    "entity": ent.id,
                    "brick_id": new_id,
                    "tokens": ent.compiled_tokens,
                    "compile_ms": r["compile_ms"],
                    "compile_tok_s": r["compile_tok_s"],
                })
                stats["compile_total_ms"] += r["compile_ms"]
                stats["writer_hash"] = r["writer_hash"]
            else:
                if ent.compiled_brick_id:
                    self._tracked_bricks[ent.id] = ent.compiled_brick_id
                stats["reused_bricks"].append(ent.id)
        return stats


class PagerSystem:
    """Selects mounted T1..T4 entities + applies Law #8 (Open-Tab Last prompt-overlap ordering)."""

    def select(
        self,
        world: WorldKernel,
        active_fold_id: Optional[str],
        hops: int = 2,
        use_token_pager: bool = False,
        token_budget: int = 32768,
        prompt: str = "",
        curator: Optional[CuratorPolicy] = None,
    ) -> List[Entity]:
        fold_members = set(world.folds[active_fold_id].members) if (active_fold_id and active_fold_id in world.folds) else set()
        seeds: List[str] = [e.id for e in world.entities.values() if e.pinned]
        seeds.extend(fold_members)
        for e in world.entities.values():
            if e.table in (TableKind.T3_WORKING_MEM, TableKind.T4_TRAJECTORY):
                seeds.append(e.id)
        selected_ids = world.neighborhood(seeds, hops=hops)
        candidates = [world.entities[eid] for eid in selected_ids]

        # Optional pluggable CuratorPolicy (e.g., HeuristicCuratorPolicy / ShadowCurator)
        if curator is not None and prompt and candidates:
            code_cands = [e for e in candidates if e.table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)]
            other_cands = [e for e in candidates if e.table not in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)]
            if code_cands:
                by_id = {e.id: e for e in code_cands}
                cc_list = [
                    CuratorCandidate(
                        file_id=e.id,
                        content=e.content,
                        token_estimate=e.compiled_tokens or max(1, len(e.content) // 4),
                        pinned=bool(e.pinned or e.id in fold_members),
                        heat=float(e.heat),
                        stale_reason=e.stale_reason or "",
                    )
                    for e in code_cands
                ]
                eff_budget = token_budget if use_token_pager else sum(c.token_estimate for c in cc_list) + 1024
                dec = curator.rank_and_select(
                    prompt=prompt,
                    candidates=cc_list,
                    token_budget=eff_budget,
                    open_tabs=[eid for eid in fold_members if eid in by_id],
                )
                chosen_ids: List[str] = [fid for fid, _ in dec.mounted_files] + [fid for fid, _ in dec.inline_tail_files]
                ordered_code = [by_id[fid] for fid in chosen_ids if fid in by_id]
                ordered_other = sorted(other_cands, key=lambda e: (TABLE_ORDER[e.table], e.id))
                return ordered_other + ordered_code

        if use_token_pager:
            hop1 = world.neighborhood(list(fold_members), hops=1) if fold_members else set()

            def priority_key(e: Entity):
                must = 0 if (e.table in (TableKind.T3_WORKING_MEM, TableKind.T4_TRAJECTORY) or e.id in fold_members) else 1
                in_hop1 = 0 if e.id in hop1 else 1
                return (must, in_hop1, -e.heat, TABLE_ORDER[e.table], e.id)

            mounted: List[Entity] = []
            used_tokens = 0
            for ent in sorted(candidates, key=priority_key):
                est_toks = ent.compiled_tokens or max(1, len(ent.content) // 4)
                is_must = (ent.table in (TableKind.T3_WORKING_MEM, TableKind.T4_TRAJECTORY) or ent.id in fold_members)
                if is_must or (used_tokens + est_toks <= token_budget):
                    mounted.append(ent)
                    used_tokens += est_toks
            ordered = sorted(mounted, key=lambda e: (TABLE_ORDER[e.table], e.id))
        else:
            ordered = sorted(candidates, key=lambda e: (TABLE_ORDER[e.table], e.id))

        # Engine Law #8: Earned-Signal Open-Tab Last ordering (hottest prompt-overlapping code files mount last!)
        if prompt and len(ordered) >= 2:
            code_ents = [e for e in ordered if e.table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)]
            other_ents = [e for e in ordered if e.table not in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)]
            if len(code_ents) >= 2:
                by_id = {e.id: e for e in code_ents}
                ranked_pairs, _ = rank_files_by_prompt_overlap(prompt, [(e.id, e.content) for e in code_ents])
                code_ents = [by_id[eid] for eid, _ in ranked_pairs]
            ordered = other_ents + code_ents
        return ordered


def pack_world_cohesive_bricks(
    world: WorldKernel,
    *,
    target_chars: int = 18000,
    max_chars: int = 32000,
) -> List[Dict[str, Any]]:
    """Engine Law #2 helper: pack small sibling code entities into cohesive ~4k-8k package bricks."""
    code_files = [
        (e.title or e.id, e.content)
        for e in sorted(world.entities.values(), key=lambda x: (TABLE_ORDER[x.table], x.id))
        if e.table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)
    ]
    if not code_files:
        return []
    return list(pack_cohesive_files(code_files, target_chars=target_chars, max_chars=max_chars))


class ThinkSystem:
    """Links mounted KVBricks, decodes Back Linkage Binder, runs >=64k step, drops S3."""

    def step(
        self,
        world: WorldKernel,
        client: KVLinkDaemonClient,
        mounted: List[Entity],
        binder_text: str,
        question: str,
        lora_path: str = "",
        lora_scale: float = 1.0,
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
        gdn_decay_gamma: float = 0.65,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
    ) -> Dict[str, Any]:
        brick_ids = [e.compiled_brick_id for e in mounted if e.compiled_brick_id]
        prompt_text = (
            f"\n### QUERY\n{question.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        kwargs: Dict[str, Any] = dict(
            brick_ids=brick_ids,
            binder_text=binder_text,
            prompt_text=prompt_text,
            include_b0=True,
            use_seq_cp_pool=use_seq_cp_pool,
            gdn_compose_mode=gdn_compose_mode,
            lora_path=lora_path,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            capture_raw_output=capture_raw_output,
            loop_breaker_mode=loop_breaker_mode,
        )
        # Forward extended Flare-parity knobs cleanly while staying compatible with minimal mock clients
        if isinstance(client, KVLinkDaemonClient) or hasattr(client, "list_bricks"):
            kwargs.update(
                lora_scale=lora_scale,
                gdn_decay_gamma=gdn_decay_gamma,
                micro_loop_mode=micro_loop_mode,
                micro_loop_weights=micro_loop_weights,
                wait_governor=wait_governor,
                include_loop_telemetry=include_loop_telemetry,
                prompt_messages=[{"role": "user", "content": question.strip()}],
            )
        return client.link_and_step(**kwargs)


class KVLinkEngine:
    """High-level Split-Plane ECS Engine orchestrating the 4-System Tick."""

    def __init__(self, client: KVLinkDaemonClient, system_prompt: str, curator: Optional[CuratorPolicy] = None) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.curator = curator
        self.world = WorldKernel()
        self.binder_sys = BinderSystem()
        self.compile_sys = CompileSystem()
        self.pager_sys = PagerSystem()
        self.think_sys = ThinkSystem()

    def tick(
        self,
        question: str,
        active_fold_id: Optional[str] = None,
        use_back_binder: bool = True,
        use_stale_flags: bool = True,
        use_ledger_ruled_out: bool = True,
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
        gdn_decay_gamma: float = 0.65,
        use_nvme_kvb_cache: bool = False,
        use_token_pager: bool = False,
        token_budget: int = 32768,
        min_brick_tokens: int = 256,
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
    ) -> Dict[str, Any]:
        cstats = self.compile_sys.sync(
            self.world,
            self.client,
            self.binder_sys,
            self.system_prompt,
            use_nvme_kvb_cache=use_nvme_kvb_cache,
            min_brick_tokens=min_brick_tokens,
        )
        mounted = self.pager_sys.select(
            self.world,
            active_fold_id=active_fold_id,
            hops=2,
            use_token_pager=use_token_pager,
            token_budget=token_budget,
            prompt=question,
            curator=self.curator,
        )
        mounted_ids = [e.id for e in mounted]
        inline_chunks = [
            self.world.render_entity_brick_text(e)
            for e in mounted
            if not e.compiled_brick_id
        ]
        inline_s2_text = ("\n".join(inline_chunks) + "\n") if inline_chunks else ""
        binder_text = (
            self.binder_sys.render_back_join_binder(
                self.world,
                active_fold_id,
                mounted_ids,
                use_stale_flags=use_stale_flags,
                use_ledger_ruled_out=use_ledger_ruled_out,
            )
            if use_back_binder
            else ""
        )
        # Law #9 integrity check on mounted code files
        mounted_code = [(e.title or e.id, e.content) for e in mounted if e.table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)]
        integrity = verify_referential_integrity(self.compile_sys.last_t0_text, binder_text, mounted_code) if len(mounted_code) >= 2 else None

        tstats = self.think_sys.step(
            world=self.world,
            client=self.client,
            mounted=[e for e in mounted if e.compiled_brick_id],
            binder_text=inline_s2_text + binder_text,
            question=question,
            lora_path=lora_path,
            lora_scale=lora_scale,
            use_seq_cp_pool=use_seq_cp_pool,
            gdn_compose_mode=gdn_compose_mode,
            gdn_decay_gamma=gdn_decay_gamma,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            capture_raw_output=capture_raw_output,
            loop_breaker_mode=loop_breaker_mode,
            micro_loop_mode=micro_loop_mode,
            micro_loop_weights=micro_loop_weights,
            wait_governor=wait_governor,
            include_loop_telemetry=include_loop_telemetry,
        )
        return {
            "rev": self.world.rev,
            "mounted_entities": mounted_ids,
            "use_back_binder": use_back_binder,
            "use_stale_flags": use_stale_flags,
            "use_ledger_ruled_out": use_ledger_ruled_out,
            "law9_integrity_ok": True if integrity is None else integrity.ok,
            "compile": cstats,
            "step": tstats,
            "early_cutoffs_total": self.world.early_cutoffs,
            "schema_rebuilds_total": self.world.schema_rebuilds,
        }
