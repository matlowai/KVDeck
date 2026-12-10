"""ECS World Kernel with Typed Relational Planes, Graph Edges, and Salsa-Style Early Cutoff."""
from __future__ import annotations

import ast
import hashlib
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .os_core.behavioral_digest import FileDigest, compute_file_digest


class TableKind(str, Enum):
    T0_SCHEMA = "T0_SCHEMA"
    T1_REFERENCE = "T1_REFERENCE"
    T2_LIVE_CODE = "T2_LIVE_CODE"
    T3_WORKING_MEM = "T3_WORKING_MEM"
    T4_TRAJECTORY = "T4_TRAJECTORY"


def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def extract_ast_signature(path: str, source: str) -> str:
    """Extract canonical 3-hash structural/behavioral digest (Law #18 / BUG-21 fix).

    Uses single-pass canonical `compute_file_digest()` (`D_sig` + `D_contract`)
    so edits to defaults, annotations, return types, constant values, dict keys,
    comparison operators, exceptions, method signatures, and non-Python files
    are never missed, while cosmetic formatting/comments still early-cutoff cleanly.
    """
    fd = compute_file_digest(path, source)
    if fd.language == "python":
        syms = [
            f"{qn}:{sd.d_sig}:{sd.d_contract}"
            for qn, sd in sorted(fd.symbols.items())
        ]
        return f"py:{fd.file_sig}:{fd.file_contract}:" + ";".join(syms)
    return f"{fd.language}:{fd.file_sig}:{fd.file_contract}"


@dataclass
class Edge:
    src: str
    rel: str
    dst: str
    note: str = ""
    stale_since_rev: Optional[int] = None


@dataclass
class Fold:
    """Hyperedge grouping related entities into an active Orithra-style work context."""
    id: str
    goal: str
    members: List[str] = field(default_factory=list)


@dataclass
class Entity:
    id: str
    table: TableKind
    title: str
    content: str
    rev: int = 1
    content_hash: str = ""
    ast_signature: str = ""
    ast_hash: str = ""
    file_digest: Optional[FileDigest] = None
    d_sig: str = ""
    d_contract: str = ""
    d_body: str = ""
    compiled_brick_id: Optional[str] = None
    compiled_hash: Optional[str] = None
    compiled_t0_hash: Optional[str] = None
    compiled_tokens: int = 0
    heat: float = 1.0
    pinned: bool = False
    stale_since_rev: Optional[int] = None
    stale_reason: str = ""

    def __post_init__(self) -> None:
        self._recompute_digests()

    def _recompute_digests(self) -> None:
        self.content_hash = sha256_short(self.content)
        fd = compute_file_digest(self.title, self.content)
        self.file_digest = fd
        self.d_sig = fd.file_sig
        self.d_contract = fd.file_contract
        self.d_body = fd.file_body
        self.ast_signature = extract_ast_signature(self.title, self.content)
        self.ast_hash = sha256_short(self.ast_signature)

    def is_dirty_for_t0(self, current_t0_hash: Optional[str] = None) -> bool:
        if self.compiled_hash != self.content_hash:
            return True
        if current_t0_hash is not None and self.compiled_t0_hash != current_t0_hash:
            return True
        return False

    @property
    def is_dirty(self) -> bool:
        return self.compiled_hash != self.content_hash


class WorldKernel:
    """Relational Planes + Typed Graph + Salsa-Style Incremental Invalidation."""

    def __init__(self) -> None:
        self.rev: int = 0
        self.entities: Dict[str, Entity] = {}
        self.edges: List[Edge] = []
        self.folds: Dict[str, Fold] = {}
        self.schema_dirty: bool = True
        self.early_cutoffs: int = 0
        self.schema_rebuilds: int = 0
        self.ruled_out: List[str] = []
        self.done_items: List[str] = []
        self.future_plans: List[str] = []

    def upsert(
        self,
        entity_id: str,
        table: TableKind,
        title: str,
        content: str,
        pinned: bool = False,
        heat: float = 1.0,
        use_salsa_early_cutoff: bool = True,
        use_stale_flags: bool = True,
    ) -> Tuple[Entity, bool]:
        """Insert or mutate an entity. Returns (entity, schema_invalidated)."""
        self.rev += 1
        new_hash = sha256_short(content)
        new_sig = extract_ast_signature(title, content)
        new_ast_hash = sha256_short(new_sig)

        if entity_id not in self.entities:
            ent = Entity(
                id=entity_id,
                table=table,
                title=title,
                content=content,
                rev=self.rev,
                pinned=pinned,
                heat=heat,
            )
            self.entities[entity_id] = ent
            self.schema_dirty = True
            return ent, True

        ent = self.entities[entity_id]
        if ent.content_hash == new_hash:
            return ent, False

        old_ast_hash = ent.ast_hash
        ent.content = content
        ent.title = title
        ent.table = table
        ent.rev = self.rev
        ent._recompute_digests()
        ent.stale_since_rev = None
        ent.stale_reason = ""
        ent.heat = max(ent.heat, heat)

        # Salsa-style early cutoff: cosmetic/body-only edits with unchanged 3-hash sig+contract
        # do NOT dirty Brick 0 (T0 Schema), whereas behavioral/contract/signature edits DO!
        if not use_salsa_early_cutoff:
            schema_invalidated = True
            self.schema_dirty = True
        else:
            schema_invalidated = (old_ast_hash != ent.ast_hash) and (
                table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)
            )
            if schema_invalidated:
                self.schema_dirty = True
            else:
                self.early_cutoffs += 1

        # Dirty-propagate transitively to dependent edges & entities when enabled!
        if use_stale_flags:
            self._propagate_staleness(entity_id, self.rev)
        return ent, schema_invalidated

    def _propagate_staleness(self, changed_id: str, rev: int) -> None:
        visited: Set[str] = {changed_id}
        queue: deque[str] = deque([changed_id])
        while queue:
            cur = queue.popleft()
            for edge in self.edges:
                if edge.dst == cur and edge.rel in ("tests", "verifies", "depends_on", "tracks", "must_match"):
                    edge.stale_since_rev = rev
                    src_ent = self.entities.get(edge.src)
                    if src_ent and src_ent.id not in visited:
                        src_ent.stale_since_rev = rev
                        src_ent.stale_reason = f"{edge.rel} {cur} (mutated @ rev {rev})"
                        visited.add(src_ent.id)
                        queue.append(src_ent.id)
                elif edge.src == cur and edge.rel in ("implements", "must_match"):
                    edge.stale_since_rev = rev
                    dst_ent = self.entities.get(edge.dst)
                    if dst_ent and dst_ent.id not in visited:
                        dst_ent.stale_since_rev = rev
                        dst_ent.stale_reason = f"{cur} {edge.rel} {dst_ent.id} (mutated @ rev {rev})"
                        visited.add(dst_ent.id)
                        queue.append(dst_ent.id)

    def link(self, src: str, rel: str, dst: str, note: str = "") -> Edge:
        for e in self.edges:
            if e.src == src and e.rel == rel and e.dst == dst:
                e.note = note
                e.stale_since_rev = None
                return e
        e = Edge(src=src, rel=rel, dst=dst, note=note)
        self.edges.append(e)
        return e

    def remove(self, entity_id: str) -> bool:
        """Remove an entity from the world, its folds, and incident edges."""
        if entity_id not in self.entities:
            return False
        del self.entities[entity_id]
        for fold in self.folds.values():
            if entity_id in fold.members:
                fold.members = [m for m in fold.members if m != entity_id]
        self.edges = [e for e in self.edges if e.src != entity_id and e.dst != entity_id]
        return True

    def clear_stale(self, entity_id: str) -> None:
        ent = self.entities.get(entity_id)
        if ent:
            ent.stale_since_rev = None
            ent.stale_reason = ""
        for e in self.edges:
            if e.src == entity_id:
                e.stale_since_rev = None

    def set_fold(self, fold_id: str, goal: str, members: List[str]) -> Fold:
        f = Fold(id=fold_id, goal=goal, members=list(members))
        self.folds[fold_id] = f
        return f

    def neighborhood(self, seed_ids: List[str], hops: int = 1) -> Set[str]:
        visited: Set[str] = {sid for sid in seed_ids if sid in self.entities}
        frontier = set(visited)
        for _ in range(hops):
            nxt: Set[str] = set()
            for e in self.edges:
                if e.src in frontier and e.dst in self.entities and e.dst not in visited:
                    nxt.add(e.dst)
                if e.dst in frontier and e.src in self.entities and e.src not in visited:
                    nxt.add(e.src)
            visited |= nxt
            frontier = nxt
        return visited

    def render_entity_brick_text(self, ent: Entity) -> str:
        return (
            f"\n### [{ent.table.value}] {ent.id} (rev={ent.rev}, title={ent.title})\n"
            f"{ent.content.rstrip()}\n"
        )
