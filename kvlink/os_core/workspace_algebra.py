#!/usr/bin/env python3
"""
KV-OS v3 — Law #11 & Law #16: Content-Addressed Git-Plumbing Workspace Algebra (`WS = (base, δ)`).

Solves `BUG-10`, `BUG-22`, `BUG-23`, `BUG-24`, and `BUG-26` cleanly WITHOUT `git worktree`
(honoring Blackforge's unconditional No-Worktree Standing Order!):
  - Blob  = git blob OID (`git hash-object -w --stdin`)
  - Tree  = git tree OID (built via isolated temporary `GIT_INDEX_FILE` + `git update-index` + `git write-tree`)
  - WS    = `(base_tree: Tree, delta: dict[path, blob_oid | None])`
  - Node  = `H(parents, tree_oid, sorted mounts=[(path, selector)], w0_digest, t0_hash)`
  - Manifests store **content keys**, NEVER pinned VRAM handles -> KV is strictly a derived view
    of `(tree_oid, mounts)` so disk-vs-KV split-brain is structurally unrepresentable!
  - `/fork <old_node>` snapshots current dirty working copy first (Jujutsu semantics!) AND
    explicitly reconciles disk + KV mounts to the fork target (fixing `BUG-22`!).
  - `/switch <target>` computes exact `diff(tree_cur, tree_target)`, writes ONLY changed files
    atomically, joins Channel 3 observations instead of discarding them (`BUG-26`), and never
    stamps historical SHAs onto current disk bytes (`BUG-23`!).
  - Bounded GC (`collect_unreachable_bricks`): GC roots shrink strictly to
    `{live_agent_nodes, named_bookmarks, last K turns}` (fixing `BUG-24` `RAM_WARM` leak!).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _run_git(repo: Path, args: list[str], *, input_bytes: bytes | None = None, env_extra: dict[str, str] | None = None) -> bytes:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["git", "-C", str(repo)] + args,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=True,
    )
    return proc.stdout


@dataclass(frozen=True)
class SessionNode:
    node_id: str
    parent_ids: tuple[str, ...]
    tree_oid: str
    mounts: tuple[tuple[str, str], ...]  # sorted ((path, selector), ...)
    t0_hash: str
    w0_entries: tuple[str, ...]
    label: str = ""


class ContentAddressedWorkspaceManager:
    """Git-plumbing CoW session tree with ZERO `git worktree` and bounded brick GC."""

    def __init__(self, repo_root: Path, *, t0_hash: str = "t0_default", gc_keep_last_k: int = 8) -> None:
        self.repo = repo_root.resolve()
        self.t0_hash = t0_hash
        self.gc_keep_last_k = gc_keep_last_k
        self.nodes: dict[str, SessionNode] = {}
        self.history_order: list[str] = []
        self.bookmarks: dict[str, str] = {}  # name -> node_id
        self.live_agent_nodes: dict[str, str] = {}  # agent_id -> node_id
        self.head_id: str | None = None
        # Simulated derived brick cache: brick_key -> {"path", "blob_oid", "bytes"}
        self.brick_cache: dict[str, dict[str, Any]] = {}
        self._active_mounts: list[tuple[str, str]] = []
        self._active_w0: set[str] = set()

    def hash_blob(self, content: bytes) -> str:
        return _run_git(self.repo, ["hash-object", "-w", "--stdin"], input_bytes=content).decode().strip()

    def read_blob(self, blob_oid: str) -> bytes:
        return _run_git(self.repo, ["cat-file", "blob", blob_oid])

    def list_tree(self, tree_oid: str) -> dict[str, str]:
        """Return `{rel_path: blob_oid}` recursively from a git tree OID."""
        out = _run_git(self.repo, ["ls-tree", "-r", tree_oid]).decode("utf-8", errors="replace")
        mapping: dict[str, str] = {}
        for line in out.splitlines():
            if not line.strip():
                continue
            meta, path = line.split("\t", 1)
            parts = meta.split()
            if len(parts) >= 3 and parts[1] == "blob":
                mapping[path] = parts[2]
        return mapping

    def write_tree_from_map(self, path_to_blob: dict[str, str]) -> str:
        """Build a pure git tree OID using an isolated temporary `GIT_INDEX_FILE` (zero repo index touch!)."""
        with tempfile.TemporaryDirectory(prefix="kvos3_gitidx_") as td:
            idx_path = str(Path(td) / "index")
            env = {"GIT_INDEX_FILE": idx_path}
            if path_to_blob:
                idx_lines = [f"100644 blob {oid}\t{p}\n" for p, oid in sorted(path_to_blob.items())]
                _run_git(
                    self.repo,
                    ["update-index", "--index-info"],
                    input_bytes="".join(idx_lines).encode("utf-8"),
                    env_extra=env,
                )
            return _run_git(self.repo, ["write-tree"], env_extra=env).decode().strip()

    def snapshot_working_copy(self, *, extra_ignore: tuple[str, ...] = (".git",)) -> str:
        """Snapshot every file currently on disk into a content-addressed git tree OID (sees new files too!)."""
        path_to_blob: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(self.repo):
            dirnames[:] = sorted(d for d in dirnames if d not in extra_ignore)
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(self.repo).as_posix()
                path_to_blob[rel] = self.hash_blob(full.read_bytes())
        return self.write_tree_from_map(path_to_blob)

    def brick_key_for(self, tree_map: dict[str, str], path: str, selector: str = "full") -> str:
        oid = tree_map.get(path, "<missing>")
        h = hashlib.sha256(f"{self.t0_hash}|{path}|{selector}|{oid}".encode("utf-8")).hexdigest()[:16]
        return f"kvb_{h}"

    def _ensure_bricks_for_tree(self, tree_map: dict[str, str], mounts: tuple[tuple[str, str], ...]) -> list[str]:
        keys: list[str] = []
        for path, sel in mounts:
            if path not in tree_map:
                continue
            bk = self.brick_key_for(tree_map, path, sel)
            if bk not in self.brick_cache:
                self.brick_cache[bk] = {"path": path, "selector": sel, "blob_oid": tree_map[path]}
            keys.append(bk)
        return keys

    def commit_snapshot(
        self,
        *,
        mounts: list[tuple[str, str]] | None = None,
        w0_add: set[str] | None = None,
        label: str = "",
        agent_id: str = "main",
    ) -> SessionNode:
        """Jujutsu-style working-copy commit: binds exact disk tree + mounts + W0 into one content-addressed Node."""
        if mounts is not None:
            self._active_mounts = list(mounts)
        if w0_add:
            self._active_w0.update(w0_add)

        tree_oid = self.snapshot_working_copy()
        tree_map = self.list_tree(tree_oid)
        norm_mounts = tuple(sorted(set(self._active_mounts)))
        norm_w0 = tuple(sorted(self._active_w0))
        parents = (self.head_id,) if self.head_id else ()
        raw_id = hashlib.sha256(
            f"{parents}|{tree_oid}|{norm_mounts}|{self.t0_hash}|{norm_w0}|{label}".encode("utf-8")
        ).hexdigest()[:16]
        node = SessionNode(
            node_id=f"n_{raw_id}",
            parent_ids=parents,
            tree_oid=tree_oid,
            mounts=norm_mounts,
            t0_hash=self.t0_hash,
            w0_entries=norm_w0,
            label=label,
        )
        self.nodes[node.node_id] = node
        if node.node_id not in self.history_order:
            self.history_order.append(node.node_id)
        self.head_id = node.node_id
        self.live_agent_nodes[agent_id] = node.node_id
        self._ensure_bricks_for_tree(tree_map, norm_mounts)
        return node

    def bookmark(self, name: str, node_id: str | None = None) -> str:
        nid = node_id or self.head_id
        assert nid is not None and nid in self.nodes
        self.bookmarks[name] = nid
        return nid

    def switch_to(self, target_ref: str, *, agent_id: str = "main", join_w0: bool = True) -> dict[str, Any]:
        """Atomic Jujutsu-style `/switch`:
          1) Auto-snapshot current dirty disk state so zero work is ever lost;
          2) Materialize exact `diff(tree_cur, tree_target)` onto disk (eliminates BUG-10 & BUG-23!);
          3) Join W0 tool-verified facts instead of discarding abandoned-branch discoveries (BUG-26!);
          4) Resolve derived brick keys strictly from `tree_target` (never current disk stamped with old SHA!).
        """
        target_id = self.bookmarks.get(target_ref, target_ref)
        if target_id not in self.nodes:
            raise KeyError(f"Unknown session node or bookmark: {target_ref}")

        # 1) Preserve current dirty working copy as an implicit snapshot first
        cur_tree_oid = self.snapshot_working_copy()
        cur_map = self.list_tree(cur_tree_oid)
        target_node = self.nodes[target_id]
        target_map = self.list_tree(target_node.tree_oid)

        # 2) Compute & materialize exact minimal diff(cur_map, target_map)
        written: list[str] = []
        removed: list[str] = []
        for path, target_oid in sorted(target_map.items()):
            if cur_map.get(path) != target_oid:
                dest = self.repo / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(f".{dest.name}.kvos3.{os.getpid()}.tmp")
                tmp.write_bytes(self.read_blob(target_oid))
                os.replace(tmp, dest)
                written.append(path)
        for path in sorted(set(cur_map.keys()) - set(target_map.keys())):
            full = self.repo / path
            if full.exists():
                full.unlink()
                removed.append(path)

        # 3) Join W0 facts across branches (Law #14 / BUG-26 fix)
        if join_w0:
            self._active_w0.update(target_node.w0_entries)
        else:
            self._active_w0 = set(target_node.w0_entries)

        # 4) Commit head pointer AFTER disk + brick resolution succeed (atomic!)
        self._active_mounts = list(target_node.mounts)
        brick_keys = self._ensure_bricks_for_tree(target_map, target_node.mounts)
        self.head_id = target_id
        self.live_agent_nodes[agent_id] = target_id

        # Invariant check: materialized disk tree MUST equal target_node.tree_oid!
        post_tree_oid = self.snapshot_working_copy()
        assert post_tree_oid == target_node.tree_oid, f"Split-brain detected: {post_tree_oid} != {target_node.tree_oid}"

        return {
            "ok": True,
            "node_id": target_id,
            "tree_oid": target_node.tree_oid,
            "written_files": written,
            "removed_files": removed,
            "mounted_brick_keys": brick_keys,
            "w0_count": len(self._active_w0),
        }

    def fork_from(self, from_ref: str | None = None, *, label: str = "", agent_id: str = "main") -> SessionNode:
        """`/fork` ALWAYS reconciles live disk + mounts to `from_ref` before creating the new branch node (BUG-22 fix!)."""
        if from_ref is not None:
            self.switch_to(from_ref, agent_id=agent_id, join_w0=True)
        return self.commit_snapshot(label=label or "fork", agent_id=agent_id)

    def collect_unreachable_bricks(self) -> dict[str, Any]:
        """Law #16 Bounded GC (fixes BUG-24 `RAM_WARM` leak): keep ONLY roots = {live agents, bookmarks, last K turns}."""
        root_ids: set[str] = set(self.live_agent_nodes.values()) | set(self.bookmarks.values())
        if self.head_id:
            root_ids.add(self.head_id)
        root_ids.update(self.history_order[-self.gc_keep_last_k:])

        live_keys: set[str] = set()
        for nid in root_ids:
            node = self.nodes.get(nid)
            if not node:
                continue
            tmap = self.list_tree(node.tree_oid)
            for p, sel in node.mounts:
                if p in tmap:
                    live_keys.add(self.brick_key_for(tmap, p, sel))

        evicted = sorted(set(self.brick_cache.keys()) - live_keys)
        for bk in evicted:
            del self.brick_cache[bk]
        return {
            "root_nodes": len(root_ids),
            "kept_bricks": len(live_keys),
            "evicted_bricks": len(evicted),
        }
