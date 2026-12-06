"""ECS World Kernel with Typed Relational Planes, Graph Edges, and Salsa-Style Early Cutoff."""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class TableKind(str, Enum):
    T0_SCHEMA = "T0_SCHEMA"
    T1_REFERENCE = "T1_REFERENCE"
    T2_LIVE_CODE = "T2_LIVE_CODE"
    T3_WORKING_MEM = "T3_WORKING_MEM"
    T4_TRAJECTORY = "T4_TRAJECTORY"


def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def extract_ast_signature(path: str, source: str) -> str:
    """Extract public structural AST signature (classes, functions, top-level constants).

    Used for Salsa-style early cutoff: edits inside function bodies do NOT change
    the structural digest, so Brick 0 (T0 Schema) stays valid without recompilation.
    """
    if not path.endswith(".py"):
        lines = [ln.strip() for ln in source.splitlines() if ln.strip().startswith("#")]
        return "; ".join(lines[:16]) or path
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return f"syntax_err:{sha256_short(source)}"
    items: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            items.append(f"class {node.name}({', '.join(methods[:12])})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            items.append(f"def {node.name}({', '.join(args)})")
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    items.append(f"const {t.id}")
    return "; ".join(items) or f"module:{path}"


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
    compiled_brick_id: Optional[str] = None
    compiled_hash: Optional[str] = None
    compiled_tokens: int = 0
    heat: float = 1.0
    pinned: bool = False
    stale_since_rev: Optional[int] = None
    stale_reason: str = ""

    def __post_init__(self) -> None:
        self.content_hash = sha256_short(self.content)
        self.ast_signature = extract_ast_signature(self.title, self.content)
        self.ast_hash = sha256_short(self.ast_signature)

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
        ent.content_hash = new_hash
        ent.ast_signature = new_sig
        ent.ast_hash = new_ast_hash
        ent.stale_since_rev = None
        ent.stale_reason = ""
        ent.heat = max(ent.heat, heat)

        # Salsa-style early cutoff: body-only edits do NOT dirty Brick 0 (T0 Schema)!
        if not use_salsa_early_cutoff:
            schema_invalidated = True
            self.schema_dirty = True
        else:
            schema_invalidated = (old_ast_hash != new_ast_hash) and (
                table in (TableKind.T1_REFERENCE, TableKind.T2_LIVE_CODE)
            )
            if schema_invalidated:
                self.schema_dirty = True
            else:
                self.early_cutoffs += 1

        # Dirty-propagate to dependent edges & entities when enabled!
        if use_stale_flags:
            self._propagate_staleness(entity_id, self.rev)
        return ent, schema_invalidated

    def _propagate_staleness(self, changed_id: str, rev: int) -> None:
        for edge in self.edges:
            if edge.dst == changed_id and edge.rel in ("tests", "verifies", "depends_on", "tracks", "must_match"):
                edge.stale_since_rev = rev
                src_ent = self.entities.get(edge.src)
                if src_ent and src_ent.id != changed_id:
                    src_ent.stale_since_rev = rev
                    src_ent.stale_reason = f"{edge.rel} {changed_id} (mutated @ rev {rev})"
            elif edge.src == changed_id and edge.rel in ("implements", "must_match"):
                edge.stale_since_rev = rev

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
