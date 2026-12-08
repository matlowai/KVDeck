"""Append-only JSONL Session Tree DAG (`/tree`, `/fork`, `/switch`) backed by KV bus manifests.

Inspired by `pi-coding-agent`'s single-file tree sessions — upgraded so every node stores
the lightweight live KV bus manifest (`t0_id`, `mounted_bricks`, `ram_warm_bricks`, `w0_capsules`).
Branching or rewinding to any historical node restores the exact live KV memory layout in
milliseconds via RAM-Warm reload / offload instead of forcing a full text re-prefill!
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class SessionNode:
    node_id: str
    parent_id: Optional[str]
    kind: str  # "root" | "turn" | "fork" | "compact" | "bookmark"
    timestamp: float
    label: str = ""
    user_text: str = ""
    assistant_text: str = ""
    turn_summary: str = ""
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    kv_manifest: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionNode":
        return cls(
            node_id=str(data["node_id"]),
            parent_id=data.get("parent_id"),
            kind=str(data.get("kind") or "turn"),
            timestamp=float(data.get("timestamp") or 0.0),
            label=str(data.get("label") or ""),
            user_text=str(data.get("user_text") or ""),
            assistant_text=str(data.get("assistant_text") or ""),
            turn_summary=str(data.get("turn_summary") or ""),
            tool_events=list(data.get("tool_events") or []),
            kv_manifest=dict(data.get("kv_manifest") or {}),
        )


class SessionTree:
    """Single-file append-only JSONL directed tree of KV-backed agent session states."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.nodes: dict[str, SessionNode] = {}
        self.children: dict[Optional[str], list[str]] = {}
        self.head_id: Optional[str] = None
        if self.path is not None and self.path.exists():
            self._load()
        if not self.nodes:
            root = self.append_node(
                kind="root",
                label="session-root",
                kv_manifest={"mounted_bricks": [], "ram_warm_bricks": [], "w0_capsules": []},
            )
            self.head_id = root.node_id

    def _new_id(self, prefix: str = "n") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def _index_node(self, node: SessionNode) -> None:
        self.nodes[node.node_id] = node
        self.children.setdefault(node.parent_id, [])
        if node.node_id not in self.children[node.parent_id]:
            self.children[node.parent_id].append(node.node_id)

    def _load(self) -> None:
        assert self.path is not None
        last_id: Optional[str] = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("_meta") == "head_switch":
                hid = obj.get("head_id")
                if hid in self.nodes:
                    last_id = hid
                continue
            node = SessionNode.from_dict(obj)
            self._index_node(node)
            last_id = node.node_id
        self.head_id = last_id

    def _persist_record(self, obj: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    @property
    def head(self) -> SessionNode:
        assert self.head_id is not None and self.head_id in self.nodes
        return self.nodes[self.head_id]

    def append_node(
        self,
        *,
        kind: str = "turn",
        parent_id: Optional[str] = None,
        label: str = "",
        user_text: str = "",
        assistant_text: str = "",
        turn_summary: str = "",
        tool_events: Optional[list[dict[str, Any]]] = None,
        kv_manifest: Optional[dict[str, Any]] = None,
    ) -> SessionNode:
        eff_parent = self.head_id if (parent_id is None and kind != "root") else parent_id
        if eff_parent is not None and eff_parent not in self.nodes:
            raise KeyError(f"Unknown parent node_id: {eff_parent!r}")
        node = SessionNode(
            node_id=self._new_id(kind[:2]),
            parent_id=eff_parent,
            kind=kind,
            timestamp=time.time(),
            label=label,
            user_text=user_text,
            assistant_text=assistant_text,
            turn_summary=turn_summary,
            tool_events=list(tool_events or []),
            kv_manifest=dict(kv_manifest or {}),
        )
        self._index_node(node)
        self.head_id = node.node_id
        self._persist_record(node.to_dict())
        return node

    def fork(self, from_node_id: Optional[str] = None, *, label: str = "") -> SessionNode:
        """Create a new branch node from `from_node_id` (default: current head), inheriting its KV manifest."""
        src_id = from_node_id or self.head_id
        if src_id is None or src_id not in self.nodes:
            raise KeyError(f"Cannot fork from unknown node_id: {src_id!r}")
        src = self.nodes[src_id]
        return self.append_node(
            kind="fork",
            parent_id=src_id,
            label=label or f"fork-from-{src_id}",
            turn_summary=f"Forked from {src_id}",
            kv_manifest=json.loads(json.dumps(src.kv_manifest)),
        )

    def switch_to(self, node_id: str) -> SessionNode:
        """Move active session head to any node in the tree and return it (with its KV manifest)."""
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id: {node_id!r}")
        self.head_id = node_id
        self._persist_record({"_meta": "head_switch", "head_id": node_id, "timestamp": time.time()})
        return self.nodes[node_id]

    def branch_path(self, node_id: Optional[str] = None) -> list[SessionNode]:
        """Return ordered lineage from root -> `node_id` (default: active head)."""
        cur = node_id or self.head_id
        path: list[SessionNode] = []
        seen: set[str] = set()
        while cur is not None and cur in self.nodes and cur not in seen:
            seen.add(cur)
            node = self.nodes[cur]
            path.append(node)
            cur = node.parent_id
        path.reverse()
        return path

    def render_tree(self) -> str:
        """Render a Pi-style ASCII session DAG with live KV bus counts and `*` head marker."""
        roots = self.children.get(None, [])
        lines: list[str] = []

        def _walk(nid: str, prefix: str, is_last: bool) -> None:
            node = self.nodes[nid]
            marker = "*" if nid == self.head_id else " "
            conn = "`-- " if is_last else "|-- "
            m = node.kv_manifest
            n_vram = len(m.get("mounted_bricks") or [])
            n_ram = len(m.get("ram_warm_bricks") or [])
            n_w0 = len(m.get("w0_capsules") or [])
            desc = node.label or node.turn_summary or (node.user_text[:48] if node.user_text else node.kind)
            lines.append(
                f"{prefix}{conn}[{marker}] {node.node_id} ({node.kind}) "
                f"[VRAM:{n_vram} RAM:{n_ram} W0:{n_w0}] {desc}"
            )
            kids = self.children.get(nid, [])
            next_prefix = prefix + ("    " if is_last else "|   ")
            for idx, kid in enumerate(kids):
                _walk(kid, next_prefix, idx == len(kids) - 1)

        for idx, r in enumerate(roots):
            _walk(r, "", idx == len(roots) - 1)
        return "\n".join(lines)
