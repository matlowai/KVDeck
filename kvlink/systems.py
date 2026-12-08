"""KVLink 4-System Tick: CompileSystem, PagerSystem, BinderSystem, ThinkSystem."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from .ecs import Entity, TableKind, WorldKernel, sha256_short
from .join_table import extract_file_join_entry

# Neutral warm-floor padding (~520 tokens) used ONLY when the T0 Entity Registry
# is shorter than the 512-token warm-manifold entry threshold.
NEUTRAL_WARM_FLOOR_PAD = (
    "Calibration Anchor 01: Mid-latitude baroclinic wave dynamics balance thermal wind shear "
    "against Coriolis deflection across oceanic western boundary currents such as the Gulf Stream "
    "and Kuroshio. Sensible and latent heat fluxes destabilize the marine boundary layer over "
    "synoptic scales of thirty-six to seventy-two hours.\n"
    "Calibration Anchor 02: Multibeam bathymetric surveys resolve abyssal plains, fracture zones, "
    "and seamount chains by calibrating acoustic travel times against vertical salinity, pressure, "
    "and thermocline sound-speed profiles collected via expendable bathythermographs.\n"
    "Calibration Anchor 03: Marine chronometers and lunar-distance tables provided independent "
    "longitudinal verification across tropical shipping lanes, requiring sextant measurements "
    "reduced for horizontal parallax and atmospheric refraction.\n"
    "Calibration Anchor 04: Dendrochronology cross-dates annual conifer growth rings near upper "
    "and lower timberlines to reconstruct multi-century hydroclimate variability while separating "
    "regional snowpack signals from stand-level wildfire scars and canopy competition.\n"
    "Calibration Anchor 05: Estuarine circulation balances buoyant freshwater river outflow at "
    "the surface against landward saline intrusion along the channel bed, shifting the turbidity "
    "maximum upstream during summer low-flow regimes and flushing cohesive sediments seaward "
    "during spring freshets.\n"
    "Calibration Anchor 06: Geodetic leveling networks tie coastal tide gauges to continental "
    "benchmarks via spirit leveling, gravity anomaly corrections, and continuous GNSS receivers "
    "to separate glacial isostatic adjustment from steric ocean expansion.\n"
)

TABLE_ORDER = {
    TableKind.T0_SCHEMA: 0,
    TableKind.T1_REFERENCE: 1,
    TableKind.T2_LIVE_CODE: 2,
    TableKind.T3_WORKING_MEM: 3,
    TableKind.T4_TRAJECTORY: 4,
}


class BinderSystem:
    """Projects T0 Entity Registry (Front Anchor >= 512t) and Live Back Join-Table Binder."""

    def render_t0_registry(self, world: WorldKernel, system_prompt: str) -> str:
        lines = [
            "<|im_start|>system",
            system_prompt.strip(),
            "<|im_end|>",
            "<|im_start|>user",
            f"### [T0_SCHEMA] KVLink Relational Attention Database Registry (rev={world.rev})",
            "Mounted entities below are live, authoritative state tables. Older versions have been physically scrubbed.",
            "",
        ]
        for ent in sorted(world.entities.values(), key=lambda e: (TABLE_ORDER[e.table], e.id)):
            lines.append(f"- [{ent.table.value}] {ent.id} ({ent.title}) :: {ent.ast_signature}")
        lines.append("")
        body = "\n".join(lines)
        # Ensure we always clear the >= 512-token warm-manifold floor (~2200+ chars safe floor)
        if len(body) < 2400:
            body = (
                "<|im_start|>system\n"
                + system_prompt.strip()
                + "\n<|im_end|>\n<|im_start|>user\n"
                + "### [T0_WARM_ANCHOR]\n"
                + NEUTRAL_WARM_FLOOR_PAD
                + "\n"
                + "\n".join(lines[4:])
            )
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

        relevant_edges = [
            e for e in world.edges
            if e.src in mounted_set or e.dst in mounted_set
        ]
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
            lines.append("- [RECENTLY_DONE]: " + " | ".join(world.done_items[-6:]))
        if use_ledger_ruled_out and world.ruled_out:
            lines.append("- [RULED_OUT_DEAD_ENDS]: " + " | ".join(world.ruled_out[-6:]))
        if world.future_plans:
            lines.append("- [FUTURE_PLANS]: " + " | ".join(world.future_plans[:6]))

        lines.append("")
        return "\n".join(lines) + "\n"


class CompileSystem:
    """Compiles dirty entities into Warm-Canonical .kvb bricks in O(brick) via writer_ctx."""

    def __init__(self, nvme_cache_dir: str = "/mnt/weights/ai/kvlink/kvb_cache") -> None:
        self.nvme_cache_dir = Path(nvme_cache_dir)
        self.last_primer_hash = "init"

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
            "inline_tail_entities": [],
            "compile_total_ms": 0.0,
            "nvme_load_total_ms": 0.0,
            "nvme_load_total_bytes": 0,
            "early_cutoffs": world.early_cutoffs,
        }
        if world.schema_dirty:
            t0_text = binder_sys.render_t0_registry(world, system_prompt)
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
                    ent.compiled_brick_id = None
                    ent.compiled_hash = None
                    ent.compiled_tokens = 0
                stats["inline_tail_entities"].append(ent.id)
                continue

            if ent.is_dirty:
                old_id = ent.compiled_brick_id
                new_id = f"{ent.id}@r{ent.rev}_{ent.content_hash[:6]}"
                cache_file = self.nvme_cache_dir / f"{self.last_primer_hash}_{ent.id.replace(':', '_').replace('/', '_')}_{ent.content_hash}.kvb"
                if use_nvme_kvb_cache and cache_file.exists():
                    r = client.load_brick(new_id, str(cache_file))
                    if old_id and old_id != new_id:
                        client.free_brick(old_id)
                    ent.compiled_brick_id = new_id
                    ent.compiled_hash = ent.content_hash
                    ent.compiled_tokens = int(r["tokens"])
                    brick_bytes = int(r.get("bytes", 0) or 0)
                    if brick_bytes == 0 and cache_file.exists():
                        try:
                            brick_bytes = int(cache_file.stat().st_size)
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
                        "brick_format": str(r.get("brick_format", "kvb1")),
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
                if use_nvme_kvb_cache:
                    client.save_brick(new_id, str(cache_file))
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
                stats["reused_bricks"].append(ent.id)
        return stats


class PagerSystem:
    """Selects mounted T1..T4 entities via pinned + active fold + 1-2 hop graph neighborhood + optional token budget."""

    def select(
        self,
        world: WorldKernel,
        active_fold_id: Optional[str],
        hops: int = 2,
        use_token_pager: bool = False,
        token_budget: int = 32768,
    ) -> List[Entity]:
        fold_members = set(world.folds[active_fold_id].members) if (active_fold_id and active_fold_id in world.folds) else set()
        seeds: List[str] = [e.id for e in world.entities.values() if e.pinned]
        seeds.extend(fold_members)
        for e in world.entities.values():
            if e.table in (TableKind.T3_WORKING_MEM, TableKind.T4_TRAJECTORY):
                seeds.append(e.id)
        selected_ids = world.neighborhood(seeds, hops=hops)
        candidates = [world.entities[eid] for eid in selected_ids]

        if not use_token_pager:
            return sorted(candidates, key=lambda e: (TABLE_ORDER[e.table], e.id))

        # Priority-ordered token-budgeted mounting:
        # 1. T3 Working Mem + T4 Trajectory + direct active fold members (always included)
        # 2. Remaining graph neighbors ranked by (1-hop vs 2-hop, heat desc, smaller first)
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
        return sorted(mounted, key=lambda e: (TABLE_ORDER[e.table], e.id))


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
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
    ) -> Dict[str, Any]:
        brick_ids = [e.compiled_brick_id for e in mounted if e.compiled_brick_id]
        prompt_text = (
            f"\n### QUERY\n{question.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        return client.link_and_step(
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


class KVLinkEngine:
    """High-level Split-Plane ECS Engine orchestrating the 4-System Tick."""

    def __init__(self, client: KVLinkDaemonClient, system_prompt: str) -> None:
        self.client = client
        self.system_prompt = system_prompt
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
        use_nvme_kvb_cache: bool = False,
        use_token_pager: bool = False,
        token_budget: int = 32768,
        min_brick_tokens: int = 256,
        lora_path: str = "",
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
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
        )
        mounted_ids = [e.id for e in mounted]
        # Entities routed to causally-fresh S2 tail (Engine Law #5: < min_brick_tokens)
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
        tstats = self.think_sys.step(
            world=self.world,
            client=self.client,
            mounted=[e for e in mounted if e.compiled_brick_id],
            binder_text=inline_s2_text + binder_text,
            question=question,
            lora_path=lora_path,
            use_seq_cp_pool=use_seq_cp_pool,
            gdn_compose_mode=gdn_compose_mode,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            capture_raw_output=capture_raw_output,
            loop_breaker_mode=loop_breaker_mode,
        )
        return {
            "rev": self.world.rev,
            "mounted_entities": mounted_ids,
            "use_back_binder": use_back_binder,
            "use_stale_flags": use_stale_flags,
            "use_ledger_ruled_out": use_ledger_ruled_out,
            "compile": cstats,
            "step": tstats,
            "early_cutoffs_total": self.world.early_cutoffs,
            "schema_rebuilds_total": self.world.schema_rebuilds,
        }
