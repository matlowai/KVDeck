"""Append-only JSONL Copy-on-Write Session Tree DAG (`/tree`, `/fork`, `/switch`, `/bookmark`, `/diff-branch`, `/gc`).

Inspired by `pi-coding-agent`'s single-file tree sessions — upgraded with true Copy-on-Write
(CoW) KV handle reference counting across all DAG nodes. Every `SessionNode.kv_manifest`
stores:
  - `t0_handle`: immutable Slot-0 anchor handle
  - `mounted_bricks`: ordered active VRAM logical IDs
  - `ram_warm_bricks`: logical IDs offloaded in Host CPU RAM
  - `handles`: `dict[str, str]` mapping logical_id -> exact engine brick handle
  - `content_shas`: `dict[str, str]` mapping logical_id -> content SHA-12
  - `w0_snapshot`: full serializable `WorkingMemoryBoard` snapshot
  - `w0_capsules`: lightweight capsule list

Editing a file whose old engine handle is still referenced by another tree node extracts a
fresh handle non-destructively and offloads the old handle to `RAM_WARM`, so switching back
to any historical branch restores BOTH the exact historical KV handles AND `W0` working memory
at 0 re-prefill!
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Iterable, Optional

if TYPE_CHECKING:
    from kvlink.talk_place import TalkPlace

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


def _normalize_manifest(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    m = copy.deepcopy(dict(raw or {}))
    m.setdefault("t0_handle", None)
    m.setdefault("mounted_bricks", [])
    m.setdefault("ram_warm_bricks", [])
    m.setdefault("handles", {})
    m.setdefault("content_shas", {})
    m.setdefault("w0_capsules", [])
    m.setdefault("w0_snapshot", {})
    return m


def leave_out(manifest: dict[str, Any], name: str, behind: Collection[str] = (), parts: bool = True) -> None:
    """`/forget` took this file out: a list of loaded files does not have it any more, nor the bricks that were compiled `behind` it.
    `parts`: nor its parts."""
    mine = lambda lid: name == str(lid) or parts and name == str(lid).partition("::")[0]  # noqa: E731
    for key in ("mounted_bricks", "ram_warm_bricks", "put_aside"):
        if key in manifest:
            manifest[key] = [lid for lid in manifest[key] if not mine(lid)]
    for key in ("handles", "content_shas"):  # without its handle a file is compiled anew when the bookmark is opened
        if key in manifest:
            manifest[key] = {lid: v for lid, v in manifest[key].items() if not mine(lid) and (key != "handles" or v not in behind)}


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

    def __post_init__(self) -> None:
        self.kv_manifest = _normalize_manifest(self.kv_manifest)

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
            kv_manifest=_normalize_manifest(data.get("kv_manifest")),
        )


class NotThere(KeyError):
    """The person has named something that is not there. `str` is a line for them."""

    def __str__(self) -> str:
        return str(self.args[0])


class SessionTree:
    """Single-file append-only JSONL directed tree of CoW KV-backed agent session states."""

    def __init__(self, path: Optional[str | Path] = None, *, place: Optional["TalkPlace"] = None) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.nodes: dict[str, SessionNode] = {}
        self.children: dict[Optional[str], list[str]] = {}
        self.bookmarks: dict[str, str] = {}  # bookmark_name -> node_id
        self.head_id: Optional[str] = None
        self.not_kept = ""  # why the last lines are not in the file. They go there with the next one, if it can be written then
        self._waiting: list[bytes] = []
        self._begun = b""  # a talk from another place that goes on here; its own file stays as it is
        self._place = place
        if self.path is not None and self.path.exists():
            self._load(self.path.read_bytes())
        elif place is not None and self.path in place.begins:
            self._begun = place.begins[self.path].read_bytes() + b"\n"
            self._load(self._begun)
        if self.nodes and place is not None:
            rows = place.forgotten_rows()
            some = [(name, at, False) for name, at in place.forgotten(rows).items()] + [(name, at, True) for name, at in place.forgotten(rows, whole=True).items()]
            some += [("::".join(filter(None, part)), at, False) for part, at in place.forgotten_parts(rows).items()]
            for name, at, parts in some:
                for node in self.nodes.values():
                    if node.timestamp <= at:  # one that is younger has it because the person has loaded it again
                        leave_out(node.kv_manifest, name, parts=parts)
        if not self.nodes:
            root = self.append_node(
                kind="root",
                label="session-root",
                kv_manifest=_normalize_manifest({}),
            )
            self.head_id = root.node_id

    def _new_id(self, prefix: str = "n") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def _index_node(self, node: SessionNode) -> None:
        self.nodes[node.node_id] = node
        self.children.setdefault(node.parent_id, [])
        if node.node_id not in self.children[node.parent_id]:
            self.children[node.parent_id].append(node.node_id)
        if node.kind == "bookmark" and node.label:
            self.bookmarks[node.label] = node.node_id

    def _load(self, data: bytes) -> None:
        last_id: Optional[str] = None
        for line in data.decode("utf-8", errors="replace").split("\n"):  # `splitlines` would also cut inside a text
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:  # cut off when the disk was full or the computer went down
                continue
            if not isinstance(obj, dict) or not (obj.get("_meta") or obj.get("node_id")):
                continue
            meta = obj.get("_meta")
            if meta == "head_switch":
                hid = obj.get("head_id")
                if hid in self.nodes:
                    last_id = hid
                continue
            if meta == "bookmark":
                bname = str(obj.get("name") or "").strip()
                nid = str(obj.get("node_id") or "").strip()
                if bname and nid in self.nodes:
                    self.bookmarks[bname] = nid
                continue
            node = SessionNode.from_dict(obj)
            self._index_node(node)
            last_id = node.node_id
        self.head_id = last_id

    def _persist_record(self, obj: dict[str, Any]) -> None:
        if self.path is None:
            return
        self._waiting.append((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8", errors="replace"))
        if obj.get("kind") == "root" and len(self._waiting) == 1:
            return  # a chat that is closed without a question leaves no file
        if self._place is not None:
            self._place.note()
        try:
            self._write(b"".join(self._waiting))
        except OSError as exc:
            self.not_kept = exc.strerror or str(exc)
            self._waiting, self._begun = [self._begun, *self._waiting], b""
        else:
            self._waiting, self._begun, self.not_kept = [], b"", ""

    def _write(self, data: bytes) -> None:
        """All of it at the end of the file. If it breaks off, a part may stay: it is written again whole, and `_load` takes the same line twice."""
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = 0o666 if self._place is not None and self._place.in_project else 0o600  # as the other files there: root in a container writes for a person outside
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), mode)
        try:
            alone = False  # another terminal may write to the same file
            if fcntl is not None:
                with contextlib.suppress(OSError):  # some network drives know no locks
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    alone = True
            size = os.fstat(fd).st_size
            if not size and self._begun:
                data = self._begun + data
            elif size:
                os.lseek(fd, size - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    data = b"\n" + data
            try:
                while data:
                    data = data[os.write(fd, data):]
            except OSError:
                if alone:
                    os.ftruncate(fd, size)
                raise
        finally:
            os.close(fd)

    @property
    def head(self) -> SessionNode:
        assert self.head_id is not None and self.head_id in self.nodes
        return self.nodes[self.head_id]

    def resolve_ref(self, node_id_or_bookmark: str) -> str:
        """A `node_id`, a bookmark, or the beginning of an id as `/tree` shows it, if only one begins so."""
        key = str(node_id_or_bookmark or "").strip()
        if key in self.nodes:
            return key
        if key in self.bookmarks and self.bookmarks[key] in self.nodes:
            return self.bookmarks[key]
        fits = [n for n in self.nodes if n.startswith(key)] if key[2:3] == "_" and len(key) > 3 else []
        if len(fits) == 1:
            return fits[0]
        if fits:
            raise NotThere(f"{key} is the beginning of several: {', '.join(fits)}")
        raise NotThere(f"There is no {key!r} here. /tree shows the ids and bookmarks." if key else "Which one? /tree shows the ids and bookmarks.")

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
            kv_manifest=_normalize_manifest(kv_manifest),
        )
        self._index_node(node)
        self.head_id = node.node_id
        self._persist_record(node.to_dict())
        return node

    def fork(
        self,
        from_node_id: Optional[str] = None,
        *,
        label: str = "",
        kv_manifest: Optional[dict[str, Any]] = None,
    ) -> SessionNode:
        """Create a new branch node from `from_node_id` (default: current head), inheriting its KV manifest."""
        src_id = self.resolve_ref(from_node_id) if from_node_id else self.head_id
        if src_id is None or src_id not in self.nodes:
            raise KeyError(f"Cannot fork from unknown node_id: {src_id!r}")
        src = self.nodes[src_id]
        eff_manifest = _normalize_manifest(kv_manifest if kv_manifest is not None else src.kv_manifest)
        return self.append_node(
            kind="fork",
            parent_id=src_id,
            label=label or f"fork-from-{src_id}",
            turn_summary=f"Forked from {src_id}",
            kv_manifest=eff_manifest,
        )

    def bookmark(
        self,
        name: str,
        *,
        node_id: Optional[str] = None,
        kv_manifest: Optional[dict[str, Any]] = None,
    ) -> SessionNode:
        """Record a named bookmark node preserving the live CoW KV manifest."""
        bname = str(name or "").strip()
        if not bname:
            raise ValueError("Bookmark name must be non-empty")
        parent_ref = self.resolve_ref(node_id) if node_id else self.head_id
        assert parent_ref is not None
        base_manifest = kv_manifest if kv_manifest is not None else self.nodes[parent_ref].kv_manifest
        node = self.append_node(
            kind="bookmark",
            parent_id=parent_ref,
            label=bname,
            turn_summary=f"Bookmark {bname}",
            kv_manifest=_normalize_manifest(base_manifest),
        )
        self.bookmarks[bname] = node.node_id
        self._persist_record(
            {"_meta": "bookmark", "name": bname, "node_id": node.node_id, "timestamp": time.time()}
        )
        return node

    def switch_to(self, node_id: str) -> SessionNode:
        """Move active session head to any node (or bookmark name) and return it."""
        resolved = self.resolve_ref(node_id)
        self.head_id = resolved
        self._persist_record({"_meta": "head_switch", "head_id": resolved, "timestamp": time.time()})
        return self.nodes[resolved]

    # ------------------------------------------------------------------
    # True Copy-on-Write (CoW) Engine Handle Refcounting & GC
    # ------------------------------------------------------------------

    def handle_refcounts(self) -> dict[str, int]:
        """Count how many SessionNodes in the tree reference each engine KV brick handle."""
        counts: dict[str, int] = {}
        for node in self.nodes.values():
            m = node.kv_manifest or {}
            seen_in_node: set[str] = set()
            t0 = m.get("t0_handle")
            if isinstance(t0, str) and t0:
                seen_in_node.add(t0)
            handles = m.get("handles") or {}
            if isinstance(handles, dict):
                for hid in handles.values():
                    if isinstance(hid, str) and hid:
                        seen_in_node.add(hid)
            for hid in seen_in_node:
                counts[hid] = counts.get(hid, 0) + 1
        return counts

    def referenced_handles(self) -> set[str]:
        """Return the set of all engine handles referenced by at least one tree node."""
        return set(self.handle_refcounts().keys())

    def is_handle_referenced(self, handle: str, *, exclude_node_id: Optional[str] = None) -> bool:
        """Return True if `handle` is referenced by any SessionNode (other than `exclude_node_id`)."""
        if not handle:
            return False
        for nid, node in self.nodes.items():
            if exclude_node_id is not None and nid == exclude_node_id:
                continue
            m = node.kv_manifest or {}
            if m.get("t0_handle") == handle:
                return True
            handles = m.get("handles") or {}
            if isinstance(handles, dict) and handle in handles.values():
                return True
        return False

    def garbage_collect_candidates(
        self,
        known_handles: Iterable[str],
        *,
        protected_handles: Iterable[str] = (),
    ) -> list[str]:
        """Return sorted handles in `known_handles` not referenced by any tree node or `protected_handles`."""
        live = self.referenced_handles() | {str(h) for h in protected_handles if h}
        return sorted({str(h) for h in known_handles if h and str(h) not in live})

    # ------------------------------------------------------------------
    # Lineage, Branch Diff & ASCII Tree Rendering
    # ------------------------------------------------------------------

    def branch_path(self, node_id: Optional[str] = None) -> list[SessionNode]:
        """Return ordered lineage from root -> `node_id` (default: active head)."""
        cur = self.resolve_ref(node_id) if node_id else self.head_id
        path: list[SessionNode] = []
        seen: set[str] = set()
        while cur is not None and cur in self.nodes and cur not in seen:
            seen.add(cur)
            node = self.nodes[cur]
            path.append(node)
            cur = node.parent_id
        path.reverse()
        return path

    def diff_branches(self, a_ref: str, b_ref: str) -> dict[str, Any]:
        """Compute structural & CoW KV-handle diff between two nodes or bookmarks."""
        a_id = self.resolve_ref(a_ref)
        b_id = self.resolve_ref(b_ref)
        node_a = self.nodes[a_id]
        node_b = self.nodes[b_id]

        path_a = [n.node_id for n in self.branch_path(a_id)]
        path_b = [n.node_id for n in self.branch_path(b_id)]
        lca_id: Optional[str] = None
        for pa, pb in zip(path_a, path_b):
            if pa == pb:
                lca_id = pa
            else:
                break

        ma = node_a.kv_manifest
        mb = node_b.kv_manifest
        mnt_a = set(ma.get("mounted_bricks") or [])
        mnt_b = set(mb.get("mounted_bricks") or [])
        ram_a = set(ma.get("ram_warm_bricks") or [])
        ram_b = set(mb.get("ram_warm_bricks") or [])
        h_a: dict[str, str] = dict(ma.get("handles") or {})
        h_b: dict[str, str] = dict(mb.get("handles") or {})
        sha_a: dict[str, str] = dict(ma.get("content_shas") or {})
        sha_b: dict[str, str] = dict(mb.get("content_shas") or {})

        all_files = sorted(set(h_a.keys()) | set(h_b.keys()) | mnt_a | mnt_b)
        same_handles: list[str] = []
        diverged_handles: list[dict[str, Any]] = []
        for lid in all_files:
            ha, hb = h_a.get(lid), h_b.get(lid)
            if ha and hb:
                if ha == hb:
                    same_handles.append(lid)
                else:
                    diverged_handles.append({
                        "path": lid,
                        "handle_a": ha,
                        "handle_b": hb,
                        "sha_a": sha_a.get(lid, ""),
                        "sha_b": sha_b.get(lid, ""),
                    })

        w0_a = ma.get("w0_snapshot") or {}
        w0_b = mb.get("w0_snapshot") or {}

        lines = [
            f"Diff {a_id} ({node_a.label or node_a.kind}) <-> {b_id} ({node_b.label or node_b.kind}) [LCA: {lca_id}]",
            f"  VRAM shared ({len(mnt_a & mnt_b)}): {', '.join(sorted(mnt_a & mnt_b)) or '(none)'}",
            f"  VRAM only in {a_id}: {', '.join(sorted(mnt_a - mnt_b)) or '(none)'}",
            f"  VRAM only in {b_id}: {', '.join(sorted(mnt_b - mnt_a)) or '(none)'}",
            f"  CoW diverged handles ({len(diverged_handles)}): "
            + (", ".join(f"{d['path']}({d['handle_a']}!={d['handle_b']})" for d in diverged_handles) or "(none)"),
            f"  W0 rev: {w0_a.get('revision', 0)} -> {w0_b.get('revision', 0)}",
        ]
        return {
            "ok": True,
            "a_id": a_id,
            "b_id": b_id,
            "lca_id": lca_id,
            "mounted_shared": sorted(mnt_a & mnt_b),
            "mounted_only_a": sorted(mnt_a - mnt_b),
            "mounted_only_b": sorted(mnt_b - mnt_a),
            "ram_only_a": sorted(ram_a - ram_b),
            "ram_only_b": sorted(ram_b - ram_a),
            "same_handles": same_handles,
            "diverged_handles": diverged_handles,
            "w0_rev_a": int(w0_a.get("revision", 0) or 0),
            "w0_rev_b": int(w0_b.get("revision", 0) or 0),
            "output": "\n".join(lines),
        }

    def render_tree(self) -> str:
        """Render a Pi-style ASCII session DAG with live KV bus counts, bookmarks, and `*` head marker."""
        roots = self.children.get(None, [])
        lines: list[str] = []
        node_to_bms: dict[str, list[str]] = {}
        for bname, nid in sorted(self.bookmarks.items()):
            node_to_bms.setdefault(nid, []).append(bname)

        def _walk(nid: str, prefix: str, is_last: bool) -> None:
            node = self.nodes[nid]
            marker = "*" if nid == self.head_id else " "
            conn = "`-- " if is_last else "|-- "
            m = node.kv_manifest
            n_vram = len(m.get("mounted_bricks") or [])
            n_ram = len(m.get("ram_warm_bricks") or [])
            w0_snap = m.get("w0_snapshot") or {}
            n_w0 = int(w0_snap.get("revision", 0) or 0) or len(m.get("w0_capsules") or [])
            bm_tag = f" @{','.join(node_to_bms[nid])}" if nid in node_to_bms else ""
            desc = node.label or node.turn_summary or (node.user_text[:48] if node.user_text else node.kind)
            lines.append(
                f"{prefix}{conn}[{marker}] {node.node_id} ({node.kind}) "
                f"[VRAM:{n_vram} RAM:{n_ram} W0:{n_w0}]{bm_tag} {desc}"
            )
            kids = self.children.get(nid, [])
            next_prefix = prefix + ("    " if is_last else "|   ")
            for idx, kid in enumerate(kids):
                _walk(kid, next_prefix, idx == len(kids) - 1)

        for idx, r in enumerate(roots):
            _walk(r, "", idx == len(roots) - 1)
        return "\n".join(lines)
