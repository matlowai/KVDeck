"""KVLink Studio Kernel — Orchestrates Guardrails, Knowledge Graph, Lenses, KV Bus, WebMCP & Undo.

Includes Mythos 5.2 production hardening:
  - Immutable `bus_revision` pinned per active streaming generation (Ctrl+S edits never race in-flight decode).
  - Optimistic concurrency `expected_revision` check on `write_file` and `excise_brick_range` (`409 Conflict`).
  - Single-use approvals cryptographically bound to `(call_id, args_sha256)`.
  - Strict `webmcp_namespace` enforcement & host-decided skin trust (external skins forced to sandboxed `iframe`).
  - `DomainIndexer`-aware T0 Anchor builder preserving Markdown `#` headings & frontmatter.
  - Zero-existence-oracle agent reads (`FileNotFoundError` for both missing and denied files).
"""
from __future__ import annotations

import copy
import json
import os
import queue
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from kvlink.join_table import (
    build_balanced_brick0,
    build_rich_join_table,
    ensure_warm_manifold_floor,
    estimate_tokens,
)
from kvlink.studio.adapters import (
    MIN_THINKING_MAX_TOKENS,
    HeliosAdapter,
    KVBackendAdapter,
    enforce_thinking_max_tokens,
)
from kvlink.studio.graph import ContextLens, StudioGraph
from kvlink.studio.guardrails import (
    AccessDeniedByGuardrail,
    GuardrailsEngine,
    canonical_args_sha256,
)

ALLOWED_TEXT_EXTS: set[str] = {
    ".py", ".md", ".markdown", ".txt", ".json", ".toml", ".yaml", ".yml",
    ".js", ".mjs", ".ts", ".tsx", ".jsx", ".css", ".html", ".htm",
    ".rs", ".sh", ".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".sql", ".svg",
}
SKIP_DIRS: set[str] = {".git", "__pycache__", "node_modules", ".venv", ".kvstudio", "dist", "build"}

STUDIO_SYS_PROMPT = (
    "You are an engineering and workspace AI running inside KVLink Studio on a live virtual-memory KV bus. "
    "Your active working memory is composed dynamically from modular KVB2-FP8 bricks mounted in GPU VRAM "
    "(T0 Anchor, T1 Reference, T3 Ephemeral tool outputs, and T2 Hot Dock mounted last). "
    "Ground every answer strictly in the exact files and bricks currently mounted in your context — never fabricate missing code or files."
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class RevisionConflictError(RuntimeError):
    """Raised when a file write or excision targets a stale revision."""

    def __init__(self, target: str, expected: int, actual: int) -> None:
        self.target = target
        self.expected = expected
        self.actual = actual
        super().__init__(f"RevisionConflict on {target}: expected rev {expected}, actual rev {actual}")


def _format_brick_body(brick: dict[str, Any]) -> str:
    txt = str(brick.get("content") or "")
    name = brick.get("file") or brick.get("title") or brick.get("id")
    if brick.get("tier") == "T0":
        return txt if txt.endswith("\n") else (txt + "\n")
    stripped = txt.lstrip()
    if stripped.startswith(("### FILE:", "### BRICK:", "### EPISODE", "### TOOL:", "### MOUNTED")):
        return txt if txt.endswith("\n") else (txt + "\n")
    return f"### FILE: {name}\n{txt}\n"


def _compute_line_page_spans(content: str, page_start: int, total_pages: int) -> list[dict[str, Any]]:
    total_chars = max(1, len(content))
    pages = max(1, total_pages)
    spans: list[dict[str, Any]] = []
    lines = content.splitlines(keepends=True) or [""]
    line_offsets: list[int] = []
    acc = 0
    for ln in lines:
        line_offsets.append(acc)
        acc += len(ln)

    def char_to_line(ch: int) -> int:
        lo, hi = 0, len(line_offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_offsets[mid] <= ch:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(1, hi + 1)

    for p_idx in range(pages):
        c0 = int((p_idx / pages) * total_chars)
        c1 = int(((p_idx + 1) / pages) * total_chars)
        preview = content[c0 : min(c1, c0 + 140)].replace("\n", " ↵ ").strip()
        spans.append({
            "page_index": page_start + p_idx,
            "local_page": p_idx,
            "char_start": c0,
            "char_end": c1,
            "line_start": char_to_line(c0),
            "line_end": char_to_line(max(c0, c1 - 1)),
            "preview": preview,
        })
    return spans


class StudioKernel:
    """Headless KVLink Studio OS Kernel."""

    def __init__(
        self,
        workspace_root: Path | str,
        adapter: Optional[KVBackendAdapter] = None,
        guardrails: Optional[GuardrailsEngine] = None,
        graph: Optional[StudioGraph] = None,
        studio_ui_dir: Optional[Path | str] = None,
        auto_persist: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.guardrails = guardrails or GuardrailsEngine(self.workspace_root)
        self.graph = graph or StudioGraph(self.workspace_root, auto_persist=auto_persist)
        self.adapter: KVBackendAdapter = adapter or HeliosAdapter()
        self.studio_ui_dir = Path(studio_ui_dir) if studio_ui_dir else (Path(__file__).resolve().parents[2] / "studio")

        self._lock = threading.RLock()
        self.active_lens_id: str = "code_default"
        self.active_skin_id: str = "code_ide"
        self.active_bricks: list[dict[str, Any]] = []
        self.vault_bricks: dict[str, dict[str, Any]] = {}
        self.brick_page_map: dict[str, dict[str, Any]] = {}
        self.t3_tombstones: list[str] = []
        self.bus_revision: int = 1
        self._file_revisions: dict[str, int] = {}
        self._pinned_generations: dict[str, dict[str, Any]] = {}

        self.last_mount_info: dict[str, Any] = {
            "bus_revision": self.bus_revision,
            "checkpoint_id": None,
            "compose_ms": 0.0,
            "total_tokens": 0,
            "total_pages": 0,
            "inline_count": 0,
            "synced_at": None,
        }

        default_tid = "thr_main"
        self.threads: dict[str, dict[str, Any]] = {
            default_tid: {
                "id": default_tid,
                "title": "Main Workbench",
                "parent_id": None,
                "base_checkpoint_id": None,
                "turns": [],
                "created_at": round(time.time(), 3),
            }
        }
        self.active_thread_id: str = default_tid

        # WebMCP tool registry & dispatch coordination
        self.webmcp_tools: dict[str, dict[str, Any]] = {}
        self._pending_webmcp: dict[str, dict[str, Any]] = {}

        # Single-use approvals bound to (call_id, args_sha256)
        self.pending_approvals: dict[str, dict[str, Any]] = {}

        # Undoable StudioEvent log
        self.undo_stack: list[dict[str, Any]] = []

        # Live SSE event subscribers
        self._sse_lock = threading.Lock()
        self._sse_subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []

    # ------------------------------------------------------------------
    # SSE Event Bus
    # ------------------------------------------------------------------

    def subscribe_events(self) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=256)
        with self._sse_lock:
            self._sse_subscribers.append(q)
        return q

    def unsubscribe_events(self, q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._sse_lock:
            if q in self._sse_subscribers:
                self._sse_subscribers.remove(q)

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"ts": round(time.time(), 3), **data}
        with self._sse_lock:
            dead: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
            for q in self._sse_subscribers:
                try:
                    q.put_nowait((event_type, payload))
                except queue.Full:
                    dead.append(q)
            for q in dead:
                if q in self._sse_subscribers:
                    self._sse_subscribers.remove(q)

    # ------------------------------------------------------------------
    # Undo Log (`StudioEvent`)
    # ------------------------------------------------------------------

    def _push_undo(self, kind: str, label: str, revert_data: dict[str, Any]) -> dict[str, Any]:
        ev = {
            "id": f"ev_{uuid.uuid4().hex[:10]}",
            "kind": kind,
            "label": label,
            "ts": round(time.time(), 3),
            "revert": revert_data,
            "reverted": False,
        }
        with self._lock:
            self.undo_stack.append(ev)
            if len(self.undo_stack) > 80:
                self.undo_stack = self.undo_stack[-80:]
        self.emit("undo_event", {"event": {k: v for k, v in ev.items() if k != "revert"}})
        return ev

    def undo_event(self, event_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            if event_id:
                target = next((e for e in reversed(self.undo_stack) if e["id"] == event_id and not e["reverted"]), None)
            else:
                target = next((e for e in reversed(self.undo_stack) if not e["reverted"]), None)
            if not target:
                return {"ok": False, "error": "No undoable event found"}
            rev = target["revert"]
            kind = target["kind"]

        if kind == "file_write":
            rel = rev["path"]
            prev_content = rev["previous_content"]
            resolved, rel_posix, _ = self.guardrails.check_file_access(rel, op="write", actor="human")
            if prev_content is None:
                if resolved.exists():
                    resolved.unlink()
            else:
                resolved.parent.mkdir(parents=True, exist_ok=True)
                resolved.write_text(prev_content, encoding="utf-8")
                self._refresh_mounted_file_brick(rel_posix, prev_content, promote_hot=True)
            with self._lock:
                self._file_revisions[rel_posix] = self._file_revisions.get(rel_posix, 1) + 1
                self.bus_revision += 1
            self._try_sync_kv_nonfatal()
        elif kind in ("kv_mount", "kv_evict", "kv_excise", "lens_switch"):
            with self._lock:
                self.active_bricks = copy.deepcopy(rev["active_bricks"])
                self.vault_bricks = copy.deepcopy(rev["vault_bricks"])
                if "active_lens_id" in rev:
                    self.active_lens_id = rev["active_lens_id"]
                self.bus_revision += 1
            self._try_sync_kv_nonfatal()
        else:
            return {"ok": False, "error": f"Undo not supported for event kind '{kind}'"}

        with self._lock:
            target["reverted"] = True
        self.emit("state_sync", {"reason": f"undo:{kind}", "event_id": target["id"]})
        return {"ok": True, "undone_id": target["id"], "label": target["label"]}

    # ------------------------------------------------------------------
    # Guardrail-Filtered Filesystem Operations (Zero Existence Oracle)
    # ------------------------------------------------------------------

    def list_files(self, prefix: str = "", actor: str = "agent", limit: int = 300) -> list[dict[str, Any]]:
        pref = prefix.strip().lstrip("/").lower()
        results: list[dict[str, Any]] = []
        for root, dirs, files in os.walk(self.workspace_root):
            kept_dirs: list[str] = []
            for d in sorted(dirs):
                if d in SKIP_DIRS:
                    continue
                dp = Path(root) / d
                try:
                    rel_d = dp.relative_to(self.workspace_root).as_posix()
                except ValueError:
                    continue
                mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel_d)
                if resolved is None or mode == "deny":
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            for fn in sorted(files):
                p = Path(root) / fn
                try:
                    rel = p.relative_to(self.workspace_root).as_posix()
                except ValueError:
                    continue
                if pref and pref not in rel.lower():
                    continue
                if actor == "agent":
                    if not self.guardrails.is_path_visible_to_agent(rel):
                        continue
                    mode, _, _, _ = self.guardrails.evaluate_path_mode(rel)
                else:
                    mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel)
                    if resolved is None or mode == "deny":
                        continue
                if p.suffix.lower() not in ALLOWED_TEXT_EXTS and fn not in ("Makefile", "Dockerfile", "LICENSE"):
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if sz > 512_000:
                    continue
                brick = self._find_brick_by_path(rel)
                results.append({
                    "path": rel,
                    "name": fn,
                    "ext": p.suffix.lower(),
                    "size_bytes": sz,
                    "est_tokens": max(64, int(sz / 3.8)) if sz else 0,
                    "mode": mode,
                    "kv_tier": brick["tier"] if brick else None,
                    "brick_id": brick["id"] if brick else None,
                })
                if len(results) >= limit:
                    return results
        return results

    def read_file(self, rel_path: str, actor: str = "human") -> dict[str, Any]:
        """Read a workspace file via `O_NOFOLLOW`. For `actor='agent'`, denied and missing both raise FileNotFoundError."""
        try:
            text, rel_posix, mode, truncated = self.guardrails.safe_read_text(rel_path, actor=actor, max_bytes=120_000)
        except AccessDeniedByGuardrail:
            if actor == "agent":
                # Zero existence oracle: uniform NotFound for denied and missing files
                raise FileNotFoundError("File not found")
            raise
        if truncated:
            text = text + "\n# ... [truncated at 120,000 bytes]\n"
        brick = self._find_brick_by_path(rel_posix)
        page_info = self.brick_page_map.get(brick["id"]) if brick else None
        with self._lock:
            rev = self._file_revisions.setdefault(rel_posix, 1)
        return {
            "path": rel_posix,
            "name": Path(rel_posix).name,
            "ext": Path(rel_posix).suffix.lower(),
            "content": text,
            "chars": len(text),
            "est_tokens": estimate_tokens(text),
            "truncated": truncated,
            "mode": mode,
            "revision": rev,
            "kv_tier": brick["tier"] if brick else None,
            "brick_id": brick["id"] if brick else None,
            "page_info": page_info,
        }

    def write_file(
        self,
        rel_path: str,
        content: str,
        actor: str = "human",
        approval_granted: bool = False,
        auto_mount_hot: bool = True,
        expected_revision: Optional[int] = None,
    ) -> dict[str, Any]:
        resolved, rel_posix, mode = self.guardrails.check_file_access(
            rel_path,
            op="write",
            actor=actor,
            approval_granted=approval_granted,
        )
        with self._lock:
            cur_rev = self._file_revisions.get(rel_posix, 1)
            if expected_revision is not None and int(expected_revision) != cur_rev:
                raise RevisionConflictError(rel_posix, int(expected_revision), cur_rev)
            new_rev = cur_rev + 1
            self._file_revisions[rel_posix] = new_rev
            self.bus_revision += 1

        prev_content = resolved.read_text(encoding="utf-8", errors="replace") if resolved.exists() else None
        self._push_undo(
            "file_write",
            f"Saved {rel_posix}",
            {"path": rel_posix, "previous_content": prev_content},
        )
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(resolved.name + ".kvstudio.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, resolved)

        ent = self.graph.ensure_file_entity(rel_posix, content=content)
        brick = self._refresh_mounted_file_brick(rel_posix, content, promote_hot=auto_mount_hot, entity_id=ent["id"])
        # Evict old brick revision from GPU if currently active (safe even if an in-flight decode holds a pinned checkpoint!)
        if brick:
            try:
                self.adapter.evict_brick(brick["id"])
            except Exception:
                pass
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("file_saved", {
            "path": rel_posix,
            "revision": new_rev,
            "bus_revision": self.bus_revision,
            "brick_id": brick["id"] if brick else None,
            "sync": sync_res,
        })
        return {
            "ok": True,
            "path": rel_posix,
            "mode": mode,
            "revision": new_rev,
            "bus_revision": self.bus_revision,
            "chars": len(content),
            "est_tokens": estimate_tokens(content),
            "brick": brick,
            "sync": sync_res,
        }

    # ------------------------------------------------------------------
    # Brick & KV Bus Management
    # ------------------------------------------------------------------

    def _find_brick_by_path(self, rel_posix: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for b in self.active_bricks:
                if b.get("file") == rel_posix:
                    return b
        return None

    def _refresh_mounted_file_brick(
        self,
        rel_posix: str,
        content: str,
        promote_hot: bool = True,
        entity_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            existing = next((b for b in self.active_bricks if b.get("file") == rel_posix), None)
            if existing:
                old_id = existing["id"]
                existing["content"] = content
                existing["rev"] = int(existing.get("rev", 1)) + 1
                existing["tokens"] = max(64, estimate_tokens(content))
                existing["excised_ranges"] = []
                if promote_hot:
                    for other in self.active_bricks:
                        if other["id"] != old_id and other.get("tier") == "T2":
                            other["tier"] = "T1"
                    existing["tier"] = "T2"
                    self.active_bricks = [b for b in self.active_bricks if b["id"] != old_id] + [existing]
                self._update_active_lens_membership()
                return copy.deepcopy(existing)

            if not promote_hot:
                return None

            for other in self.active_bricks:
                if other.get("tier") == "T2":
                    other["tier"] = "T1"
            eid = entity_id or self.graph.ensure_file_entity(rel_posix, content=content)["id"]
            new_b = {
                "id": eid,
                "entity_id": eid,
                "title": Path(rel_posix).name,
                "file": rel_posix,
                "tier": "T2",
                "kind": "file",
                "rev": 1,
                "pinned": False,
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "excised_ranges": [],
            }
            self.active_bricks.append(new_b)
            self._update_active_lens_membership()
            return copy.deepcopy(new_b)

    def _update_active_lens_membership(self) -> None:
        lens = self.graph.get_lens(self.active_lens_id)
        if not lens:
            return
        lens.anchor_ids = [b["id"] for b in self.active_bricks if b.get("tier") == "T0" and not b.get("auto_generated")]
        lens.mounted_ids = [b["id"] for b in self.active_bricks if b.get("tier") == "T1"]
        lens.hot_id = next((b["id"] for b in self.active_bricks if b.get("tier") == "T2"), None)
        self.graph.save_lens(lens)

    def _build_domain_aware_brick0(self, pairs: list[tuple[str, str]]) -> str:
        """Build Brick-0 using DomainIndexers so Markdown `#` headings & frontmatter are preserved."""
        has_prose = any(self.graph.indexers.pick(fid).name == "markdown_prose" for fid, _ in pairs)
        if not has_prose:
            return build_balanced_brick0(pairs, repo=self.workspace_root.name)
        lines = [
            f"### MOUNTED WORKSPACE INDEX ({self.workspace_root.name}, {len(pairs)} mounted items)",
            "Every document listed below is mounted verbatim in the context that follows.",
            "",
        ]
        for fid, content in pairs:
            lines.extend(self.graph.indexers.build_anchor_lines(fid, content, max_lines=14))
        lines.append("### END MOUNTED WORKSPACE INDEX\n")
        text = "\n".join(lines)
        if estimate_tokens(text) < 512:
            text = ensure_warm_manifold_floor(text, pairs, min_tokens=512)
        return text

    def _ensure_t0_anchor_if_needed(self) -> None:
        with self._lock:
            file_bricks = [b for b in self.active_bricks if b.get("tier") != "T0" and b.get("content")]
            existing_t0 = next((b for b in self.active_bricks if b.get("tier") == "T0"), None)
            if len(file_bricks) < 2:
                if existing_t0 and existing_t0.get("auto_generated"):
                    self.active_bricks = [b for b in self.active_bricks if b["id"] != existing_t0["id"]]
                return
            if existing_t0 and not existing_t0.get("auto_generated"):
                return
            pairs = [(b.get("file") or b["title"], b["content"]) for b in file_bricks]
            anchor_text = self._build_domain_aware_brick0(pairs)
            if not anchor_text:
                return
            t0_brick = {
                "id": "t0_repo_anchor",
                "entity_id": "t0_repo_anchor",
                "title": f"{self.workspace_root.name} Map (T0 Anchor)",
                "file": None,
                "tier": "T0",
                "kind": "anchor",
                "rev": (existing_t0["rev"] + 1) if existing_t0 else 1,
                "pinned": True,
                "auto_generated": True,
                "tokens": estimate_tokens(anchor_text),
                "content": anchor_text,
            }
            rest = [b for b in self.active_bricks if b.get("tier") != "T0"]
            self.active_bricks = [t0_brick] + rest

    def _order_bricks_by_laws(self, bricks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enforce T0 first, T1 & T3 middle, T2 Hot Dock LAST (Engine Law #8)."""
        t0 = [b for b in bricks if b.get("tier") == "T0"]
        t1 = [b for b in bricks if b.get("tier") == "T1"]
        t3 = [b for b in bricks if b.get("tier") == "T3"]
        t2 = [b for b in bricks if b.get("tier") == "T2"]
        other = [b for b in bricks if b.get("tier") not in ("T0", "T1", "T2", "T3")]
        return t0 + t1 + other + t3 + t2

    def mount_file(
        self,
        rel_path: str,
        tier: str = "T1",
        actor: str = "human",
        insert_index: Optional[int] = None,
    ) -> dict[str, Any]:
        resolved, rel_posix, _ = self.guardrails.check_file_access(rel_path, op="mount", actor=actor)
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {rel_posix}")
        text, rel_posix, _, _ = self.guardrails.safe_read_text(rel_posix, actor=actor, max_bytes=80_000)
        ent = self.graph.ensure_file_entity(rel_posix, content=text)
        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        self.guardrails.check_entity_access(ent, op="mount", actor=actor, extra_deny_tags=extra_deny)

        with self._lock:
            self._push_undo(
                "kv_mount",
                f"Mounted {rel_posix} ({tier})",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            if tier == "T2":
                for b in self.active_bricks:
                    if b.get("tier") == "T2":
                        b["tier"] = "T1"
            existing = next((b for b in self.active_bricks if b["id"] == ent["id"] or b.get("file") == rel_posix), None)
            if existing:
                existing["tier"] = tier
                existing["content"] = text
                existing["tokens"] = max(64, estimate_tokens(text))
                brick = existing
            else:
                brick = {
                    "id": ent["id"],
                    "entity_id": ent["id"],
                    "title": resolved.name,
                    "file": rel_posix,
                    "tier": tier,
                    "kind": "file",
                    "rev": 1,
                    "pinned": False,
                    "tokens": max(64, estimate_tokens(text)),
                    "content": text,
                    "excised_ranges": [],
                }
                if insert_index is not None and tier == "T1":
                    idx = max(0, min(len(self.active_bricks), int(insert_index)))
                    self.active_bricks.insert(idx, brick)
                else:
                    self.active_bricks.append(brick)
                self.vault_bricks.pop(brick["id"], None)
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
            self._update_active_lens_membership()

        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_mount", "brick_id": brick["id"], "bus_revision": self.bus_revision})
        return {"ok": True, "brick": brick, "sync": sync_res}

    def mount_entity(self, entity_id: str, tier: Optional[str] = None, actor: str = "human") -> dict[str, Any]:
        with self._lock:
            if entity_id in self.vault_bricks:
                recalled = copy.deepcopy(self.vault_bricks.pop(entity_id))
                eff_tier = tier or (recalled.get("tier") if recalled.get("tier") != "T4" else "T1")
                recalled["tier"] = eff_tier
                ent_obj = self.graph.get_entity(entity_id) or recalled
                lens = self.graph.get_lens(self.active_lens_id)
                self.guardrails.check_entity_access(
                    ent_obj, op="mount", actor=actor, extra_deny_tags=lens.extra_deny_tags if lens else []
                )
                self._push_undo(
                    "kv_mount",
                    f"Recalled {recalled.get('title', entity_id)} from Vault",
                    {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
                )
                if eff_tier == "T2":
                    for b in self.active_bricks:
                        if b.get("tier") == "T2":
                            b["tier"] = "T1"
                self.active_bricks.append(recalled)
                self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
                self.bus_revision += 1
                sync_res = self._try_sync_kv_nonfatal()
                self.emit("state_sync", {"reason": "vault_recall", "brick_id": entity_id})
                return {"ok": True, "brick": recalled, "sync": sync_res}

        ent = self.graph.get_entity(entity_id)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_id}")
        lens = self.graph.get_lens(self.active_lens_id)
        self.guardrails.check_entity_access(
            ent, op="mount", actor=actor, extra_deny_tags=lens.extra_deny_tags if lens else []
        )
        lens_tier = lens.tier_for(entity_id) if lens else "T1"
        eff_tier = tier or (lens_tier if lens_tier != "T4" else "T1")
        uri = str(ent.get("uri") or "")
        if uri.startswith("file://"):
            return self.mount_file(uri[len("file://") :], tier=eff_tier, actor=actor)
        content = str(ent.get("content") or "")
        with self._lock:
            self._push_undo(
                "kv_mount",
                f"Mounted {ent['title']}",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            brick = {
                "id": ent["id"],
                "entity_id": ent["id"],
                "title": ent["title"],
                "file": None,
                "tier": eff_tier,
                "kind": ent.get("kind", "note"),
                "rev": 1,
                "pinned": bool(ent.get("pinned", False)),
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "ttl_turns": ent.get("ttl_turns"),
                "age_turns": ent.get("age_turns", 0),
                "tool_name": ent.get("tool_name"),
            }
            self.active_bricks = [b for b in self.active_bricks if b["id"] != brick["id"]] + [brick]
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_mount", "brick_id": brick["id"]})
        return {"ok": True, "brick": brick, "sync": sync_res}

    def evict_brick(self, brick_id_or_name: str, actor: str = "human", to_vault: bool = True) -> dict[str, Any]:
        needle = brick_id_or_name.strip().lower()
        with self._lock:
            target = next(
                (
                    b for b in self.active_bricks
                    if b.get("tier") != "T0"
                    and (
                        b["id"].lower() == needle
                        or str(b.get("title") or "").lower() == needle
                        or str(b.get("file") or "").lower() == needle
                        or (needle and needle in b["id"].lower())
                        or (needle and needle in str(b.get("title") or "").lower())
                    )
                ),
                None,
            )
            if not target:
                return {"ok": False, "error": f"Evictable brick not found: {brick_id_or_name}"}
            if target.get("pinned") and actor == "agent":
                self.guardrails.record_audit("kv_evict", actor, target["id"], "deny", "Pinned brick cannot be evicted by agent")
                raise AccessDeniedByGuardrail(target["id"], "Pinned brick requires human approval to evict", actor=actor, mode="confirm")

            self._push_undo(
                "kv_evict",
                f"Evicted {target.get('title', target['id'])}",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            self.active_bricks = [b for b in self.active_bricks if b["id"] != target["id"]]
            if to_vault:
                vcopy = copy.deepcopy(target)
                vcopy["tier"] = "T4"
                self.vault_bricks[target["id"]] = vcopy
            self.bus_revision += 1
            self._update_active_lens_membership()

        gpu_evict = self.adapter.evict_brick(target["id"])
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("kv_evict", {"brick_id": target["id"], "gpu_evict": gpu_evict, "bus_revision": self.bus_revision})
        return {"ok": True, "evicted_id": target["id"], "gpu_evict": gpu_evict, "sync": sync_res}

    def excise_brick_range(
        self,
        brick_id: str,
        start_char: int,
        end_char: int,
        actor: str = "human",
        expected_revision: Optional[int] = None,
    ) -> dict[str, Any]:
        """Surgically excise a character/page range with optimistic revision check."""
        with self._lock:
            target = next((b for b in self.active_bricks if b["id"] == brick_id), None)
            if not target:
                return {"ok": False, "error": f"Brick not mounted: {brick_id}"}
            cur_rev = int(target.get("rev", 1))
            if expected_revision is not None and int(expected_revision) != cur_rev:
                raise RevisionConflictError(brick_id, int(expected_revision), cur_rev)
            content = str(target.get("content") or "")
            s = max(0, min(len(content), int(start_char)))
            e = max(s, min(len(content), int(end_char)))
            if s == e:
                return {"ok": False, "error": "Empty excision range"}

            self._push_undo(
                "kv_excise",
                f"Excised chars {s}..{e} from {target.get('title', brick_id)}",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            removed = content[s:e]
            marker = f"\n[... EXCISED {len(removed)} chars from KV ...]\n"
            target["content"] = content[:s] + marker + content[e:]
            target["rev"] = cur_rev + 1
            target["tokens"] = max(64, estimate_tokens(target["content"]))
            target.setdefault("excised_ranges", []).append({"start": s, "end": e, "chars": len(removed)})
            self.bus_revision += 1

        gpu_evict = self.adapter.evict_brick(brick_id)
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_excise", "brick_id": brick_id, "bus_revision": self.bus_revision})
        return {
            "ok": True,
            "brick_id": brick_id,
            "revision": target["rev"],
            "removed_chars": len(removed),
            "gpu_evict": gpu_evict,
            "sync": sync_res,
        }

    def pin_brick(self, brick_id: str, pinned: bool = True) -> dict[str, Any]:
        with self._lock:
            target = next((b for b in self.active_bricks if b["id"] == brick_id), None)
            if not target:
                return {"ok": False, "error": f"Brick not found: {brick_id}"}
            target["pinned"] = bool(pinned)
            if pinned and target.get("tier") == "T3":
                target["tier"] = "T1"
                target["ttl_turns"] = None
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
        self.graph.set_entity_pinned(brick_id, pinned=pinned)
        self.emit("state_sync", {"reason": "kv_pin", "brick_id": brick_id, "pinned": pinned})
        return {"ok": True, "brick_id": brick_id, "pinned": pinned}

    def sync_kv(self, override_bricks: Optional[list[dict[str, Any]]] = None, model_id: str = "") -> dict[str, Any]:
        """Extract & mount all allowed bricks onto Layer 0 adapter and compute exact 64-tok page spans."""
        t0 = time.perf_counter()
        if override_bricks is not None:
            with self._lock:
                self.active_bricks = copy.deepcopy(override_bricks)
                self.bus_revision += 1

        self._ensure_t0_anchor_if_needed()

        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []

        with self._lock:
            ordered = self._order_bricks_by_laws(list(self.active_bricks))
            snap_rev = self.bus_revision

        # Defense-in-depth Layer 1 check before ANY token touches GPU VRAM
        safe_bricks: list[dict[str, Any]] = []
        for b in ordered:
            if b.get("tier") == "T0" and b.get("auto_generated"):
                safe_bricks.append(b)
                continue
            ent = self.graph.get_entity(b["id"]) or {
                "id": b["id"],
                "uri": f"file://{b['file']}" if b.get("file") else "",
                "tags": b.get("tags") or [],
            }
            if not self.guardrails.is_entity_visible(ent, actor="agent", extra_deny_tags=extra_deny):
                self.guardrails.record_audit("kv_sync_drop", "kernel", b["id"], "deny", "Stripped denied brick before GPU mount")
                continue
            safe_bricks.append(b)

        gpu_bricks: list[dict[str, Any]] = []
        inline_bricks: list[dict[str, Any]] = []
        for b in safe_bricks:
            body = _format_brick_body(b)
            if b.get("tier") == "T0" or b.get("force_gpu") or len(body) >= 900:
                gpu_bricks.append(b)
            else:
                inline_bricks.append(b)

        if not gpu_bricks and inline_bricks:
            gpu_bricks.append(inline_bricks.pop())

        if not gpu_bricks:
            with self._lock:
                self.brick_page_map = {}
                self.last_mount_info = {
                    "bus_revision": snap_rev,
                    "checkpoint_id": None,
                    "compose_ms": 0.0,
                    "extract_total_ms": 0.0,
                    "total_tokens": 0,
                    "total_pages": 0,
                    "inline_count": 0,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "synced_at": round(time.time(), 3),
                }
            return {**self.last_mount_info, "brick_meta": [], "vram_map": self.adapter.vram_map()}

        t0_brick = next((b for b in gpu_bricks if b.get("tier") == "T0"), None)
        primer_text = _format_brick_body(t0_brick) if t0_brick else None

        def _do_extract_and_mount() -> tuple[dict[str, Any], list[dict[str, Any]], float]:
            helios_ids: list[str] = []
            extract_total_ms = 0.0
            meta_list: list[dict[str, Any]] = []
            page_cursor = 0
            for b in gpu_bricks:
                body = _format_brick_body(b)
                info = self.adapter.extract_brick(
                    brick_id=b["id"],
                    body_text=body,
                    system_prompt=STUDIO_SYS_PROMPT,
                    primer_text=None if b.get("tier") == "T0" else primer_text,
                    model_id=model_id,
                )
                helios_ids.append(info["helios_brick_id"])
                if not info.get("cached"):
                    extract_total_ms += float(info.get("extract_ms", 0.0))
                p_start = page_cursor
                p_end = page_cursor + int(info["pages"])
                page_cursor = p_end
                meta_list.append({
                    "id": b["id"],
                    "title": b.get("title", b["id"]),
                    "file": b.get("file"),
                    "tier": b.get("tier", "T1"),
                    "helios_brick_id": info["helios_brick_id"],
                    "tokens": int(info["tokens"]),
                    "pages": int(info["pages"]),
                    "page_start": p_start,
                    "page_end": p_end,
                    "cached": bool(info.get("cached", False)),
                    "extract_ms": round(float(info.get("extract_ms", 0.0)), 2),
                    "page_spans": _compute_line_page_spans(str(b.get("content") or ""), p_start, int(info["pages"])),
                })
            try:
                mount_res = self.adapter.mount_bus(helios_ids, compose_mode="naive_last", gamma=0.65)
            except RuntimeError as e:
                if "unknown brick_id" in str(e).lower() and hasattr(self.adapter, "invalidate_cache_ids"):
                    self.adapter.invalidate_cache_ids(helios_ids)  # type: ignore[attr-defined]
                    return _do_extract_and_mount()
                raise
            return mount_res, meta_list, extract_total_ms

        mount_res, brick_meta, extract_total_ms = _do_extract_and_mount()
        page_map = {m["id"]: m for m in brick_meta}

        with self._lock:
            self.active_bricks = safe_bricks
            for b in self.active_bricks:
                if b["id"] in page_map:
                    b["tokens"] = page_map[b["id"]]["tokens"]
                    b["pages"] = page_map[b["id"]]["pages"]
                    b["page_start"] = page_map[b["id"]]["page_start"]
                    b["page_end"] = page_map[b["id"]]["page_end"]
            self.brick_page_map = page_map
            self.last_mount_info = {
                "bus_revision": snap_rev,
                "checkpoint_id": mount_res["checkpoint_id"],
                "compose_ms": round(float(mount_res["compose_ms"]), 2),
                "extract_total_ms": round(extract_total_ms, 2),
                "total_tokens": int(mount_res["total_tokens"]),
                "total_pages": int(mount_res["total_pages"]),
                "inline_count": len(inline_bricks),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "synced_at": round(time.time(), 3),
            }

        vmap = self.adapter.vram_map()
        res = {
            **self.last_mount_info,
            "brick_meta": brick_meta,
            "vram_map": vmap,
        }
        self.emit("kv_mount", {
            "bus_revision": snap_rev,
            "checkpoint_id": res["checkpoint_id"],
            "compose_ms": res["compose_ms"],
            "total_tokens": res["total_tokens"],
            "total_pages": res["total_pages"],
            "brick_count": len(brick_meta),
        })
        return res

    def _try_sync_kv_nonfatal(self) -> dict[str, Any]:
        try:
            return self.sync_kv()
        except Exception as e:
            return {"ok": False, "offline": True, "error": str(e)}

    # ------------------------------------------------------------------
    # Context Lenses Activation (Decoupled from Skins)
    # ------------------------------------------------------------------

    def activate_lens(self, lens_id: str, actor: str = "human") -> dict[str, Any]:
        allowed, reason = self.guardrails.check_lens_switch(lens_id, self.active_lens_id, actor=actor)
        if not allowed:
            raise AccessDeniedByGuardrail(lens_id, reason, actor=actor, mode="deny")

        lens = self.graph.get_lens(lens_id)
        if not lens:
            raise KeyError(f"Unknown lens: {lens_id}")

        with self._lock:
            self._push_undo(
                "lens_switch",
                f"Switched lens to {lens.name}",
                {
                    "active_bricks": copy.deepcopy(self.active_bricks),
                    "vault_bricks": copy.deepcopy(self.vault_bricks),
                    "active_lens_id": self.active_lens_id,
                },
            )
            self.active_lens_id = lens.id
            self.bus_revision += 1

        def _tok_est(ent: dict[str, Any]) -> int:
            if ent.get("content"):
                return estimate_tokens(ent["content"])
            uri = str(ent.get("uri") or "")
            if uri.startswith("file://"):
                try:
                    p, _, _ = self.guardrails.check_file_access(uri[7:], op="read", actor=actor, audit=False)
                    return max(64, int(p.stat().st_size / 3.8))
                except Exception:
                    return 512
            return 256

        def _is_ok(ent: dict[str, Any]) -> bool:
            return self.guardrails.is_entity_visible(ent, actor=actor, extra_deny_tags=lens.extra_deny_tags)

        neighbor_ids = self.graph.compute_auto_mount_neighbors(lens, _tok_est, is_allowed=_is_ok)

        new_bricks: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _load_brick(eid: str, tier: str) -> None:
            if eid in seen:
                return
            ent = self.graph.get_entity(eid)
            if not ent or not _is_ok(ent):
                return
            content = ent.get("content")
            rel_file = None
            uri = str(ent.get("uri") or "")
            if uri.startswith("file://"):
                rel_file = uri[7:]
                try:
                    content, rel_posix, _, _ = self.guardrails.safe_read_text(rel_file, actor=actor, max_bytes=80_000)
                    rel_file = rel_posix
                except Exception:
                    return
            if content is None:
                return
            seen.add(eid)
            new_bricks.append({
                "id": eid,
                "entity_id": eid,
                "title": ent.get("title", eid),
                "file": rel_file,
                "tier": tier,
                "kind": ent.get("kind", "file"),
                "rev": 1,
                "pinned": bool(ent.get("pinned", False)),
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "tags": list(ent.get("tags") or []),
            })

        for aid in lens.anchor_ids:
            _load_brick(aid, "T0")
        for mid in lens.mounted_ids:
            _load_brick(mid, "T1")
        for nid in neighbor_ids:
            _load_brick(nid, "T1")
        if lens.hot_id:
            _load_brick(lens.hot_id, "T2")

        with self._lock:
            self.active_bricks = self._order_bricks_by_laws(new_bricks)

        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "lens_switch", "lens_id": lens.id, "auto_neighbors": neighbor_ids})
        return {
            "ok": True,
            "lens": lens.to_dict(),
            "auto_mounted_neighbors": neighbor_ids,
            "sync": sync_res,
        }

    # ------------------------------------------------------------------
    # Skin Discovery (Host-Decided Trust) & WebMCP Namespace Enforcement
    # ------------------------------------------------------------------

    def discover_skins(self) -> list[dict[str, Any]]:
        """Discover built-in skins (trusted `module`) and external workspace skins (forced `iframe`)."""
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Built-in installed skins (`studio/skins/`) — host trusts `module` or `iframe`
        builtin_dir = self.studio_ui_dir / "skins"
        if builtin_dir.exists():
            for d in sorted(builtin_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                mf = d / "manifest.json"
                if not mf.exists():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    sid = str(data.get("id") or d.name)
                    data["id"] = sid
                    data["base_url"] = f"/skins/{d.name}"
                    data["source"] = "builtin"
                    data["trust_mode"] = "iframe" if data.get("isolation") == "iframe" else "module"
                    out.append(data)
                    seen_ids.add(sid)
                except Exception:
                    pass

        # 2. External workspace skins (`<workspace>/.kvstudio/skins/`) — HOST ALWAYS FORCES `iframe`
        ext_dir = self.workspace_root / ".kvstudio" / "skins"
        if ext_dir.exists():
            for d in sorted(ext_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                mf = d / "manifest.json"
                if not mf.exists():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    sid = str(data.get("id") or d.name)
                    if sid in seen_ids:
                        continue
                    data["id"] = sid
                    data["base_url"] = f"/ext_skins/{d.name}"
                    data["source"] = "workspace_external"
                    # Host decides trust: external/workspace skins NEVER run in host DOM as `module`
                    data["trust_mode"] = "iframe"
                    data["isolation"] = "iframe"
                    out.append(data)
                    seen_ids.add(sid)
                except Exception:
                    pass
        return out

    def _allowed_namespaces_for_skin(self, skin_id: str) -> list[str]:
        for sk in self.discover_skins():
            if sk.get("id") == skin_id:
                ns = sk.get("webmcp_namespaces") or sk.get("webmcp_namespace")
                if isinstance(ns, list):
                    return [str(x) for x in ns if str(x).strip()]
                if isinstance(ns, str) and ns.strip():
                    return [ns.strip()]
                return []
        return []

    def register_webmcp_tools(
        self,
        skin_id: str,
        tools: list[dict[str, Any]],
        declared_namespaces: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Register WebMCP tools strictly within the skin's declared `webmcp_namespace`."""
        allowed_ns = (
            list(declared_namespaces)
            if declared_namespaces is not None
            else self._allowed_namespaces_for_skin(skin_id)
        )
        accepted: list[dict[str, Any]] = []
        blocked: list[dict[str, str]] = []

        with self._lock:
            self.webmcp_tools = {k: v for k, v in self.webmcp_tools.items() if v.get("skin_id") != skin_id}
            for t in tools:
                name = str(t.get("name") or "").strip()
                if not name:
                    continue
                ns_ok, ns_reason = self.guardrails.check_webmcp_namespace(name, allowed_ns)
                if not ns_ok:
                    blocked.append({"name": name, "reason": ns_reason})
                    self.guardrails.record_audit("webmcp_register", skin_id, name, "deny", ns_reason)
                    continue
                tier = self.guardrails.get_webmcp_tier(name)
                if tier == "deny":
                    blocked.append({"name": name, "reason": "Tool denied by guardrails policy"})
                    self.guardrails.record_audit("webmcp_register", skin_id, name, "deny", "Tool denied by guardrails")
                    continue
                desc = {
                    "name": name,
                    "description": str(t.get("description") or ""),
                    "inputSchema": dict(t.get("inputSchema") or {"type": "object", "properties": {}}),
                    "risk": str(t.get("risk") or "ui"),
                    "policy_tier": tier,
                    "skin_id": skin_id,
                }
                self.webmcp_tools[name] = desc
                accepted.append(desc)
        self.emit("webmcp_tools_updated", {"skin_id": skin_id, "count": len(accepted)})
        return {"ok": True, "registered": accepted, "blocked": blocked}

    def submit_webmcp_result(self, call_id: str, result: Any, ok: bool = True, error: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            slot = self._pending_webmcp.get(call_id)
            if not slot:
                return {"ok": False, "error": f"Unknown or expired WebMCP call_id: {call_id}"}
            slot["result"] = result
            slot["ok"] = bool(ok)
            slot["error"] = error
            slot["event"].set()
        return {"ok": True, "call_id": call_id}

    def resolve_approval(
        self,
        approval_id: str,
        approved: bool,
        headers: dict[str, str],
        call_id: Optional[str] = None,
        args_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        """Single-use human approval cryptographically bound to `(call_id, args_sha256)`."""
        ok_tok, reason = self.guardrails.verify_human_request(headers)
        if not ok_tok:
            self.guardrails.record_audit("approval_resolve", "unknown", approval_id, "deny", reason)
            raise AccessDeniedByGuardrail(approval_id, reason, actor="unknown", mode="deny")

        with self._lock:
            req = self.pending_approvals.get(approval_id)
            if not req:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Unknown approval_id")
                return {"ok": False, "error": f"Unknown approval_id: {approval_id}"}
            if req.get("consumed") or req.get("status") != "pending":
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Replay of consumed approval rejected")
                return {"ok": False, "error": "Approval already consumed (replay rejected)"}
            if not call_id or call_id != req["call_id"]:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Forged or mismatched call_id")
                return {"ok": False, "error": "call_id mismatch (forged approval rejected)"}
            if not args_sha256 or args_sha256 != req["args_sha256"]:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "args_sha256 mismatch")
                return {"ok": False, "error": "args_sha256 mismatch (tampered arguments rejected)"}

            req["consumed"] = True
            req["status"] = "approved" if approved else "rejected"
            req["resolved_at"] = round(time.time(), 3)
            ev = req.get("_event")
            if ev:
                ev.set()

        self.guardrails.record_audit(
            "approval_resolve",
            "human",
            req["tool_name"],
            "allow" if approved else "deny",
            f"Human {'approved' if approved else 'rejected'} {req['tool_name']}",
            {"approval_id": approval_id, "call_id": req["call_id"], "args_sha256": req["args_sha256"]},
        )
        self.emit("approval_resolved", {
            "approval_id": approval_id,
            "call_id": req["call_id"],
            "status": req["status"],
            "tool_name": req["tool_name"],
        })
        return {"ok": True, "approval_id": approval_id, "call_id": req["call_id"], "status": req["status"]}

    def dispatch_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        actor: str = "agent",
        wait_for_approval: bool = True,
        approval_timeout_s: float = 120.0,
        webmcp_timeout_s: float = 12.0,
    ) -> dict[str, Any]:
        """Route a Core KV or WebMCP tool call through Layer 1 Guardrails (`auto` / `confirm` / `deny`)."""
        tier = self.guardrails.get_webmcp_tier(tool_name)
        call_id = f"call_{uuid.uuid4().hex[:10]}"
        args_hash = canonical_args_sha256(arguments)

        if tier == "deny":
            self.guardrails.record_audit("tool_dispatch", actor, tool_name, "deny", "Blocked by WebMCP deny policy", {"call_id": call_id})
            self.emit("audit_alert", {"tool_name": tool_name, "decision": "deny", "reason": "BlockedByGuardrail"})
            return {
                "ok": False,
                "status": "denied",
                "tier": "deny",
                "call_id": call_id,
                "tool_name": tool_name,
                "error": f"BlockedByGuardrail: tool '{tool_name}' is denied by Layer 1 policy",
            }

        if tier == "confirm" and actor == "agent":
            approval_id = f"apr_{uuid.uuid4().hex[:10]}"
            ev = threading.Event()
            record = {
                "id": approval_id,
                "call_id": call_id,
                "args_sha256": args_hash,
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "pending",
                "consumed": False,
                "created_at": round(time.time(), 3),
                "_event": ev,
            }
            with self._lock:
                self.pending_approvals[approval_id] = record
            self.emit("approval_required", {
                "approval_id": approval_id,
                "call_id": call_id,
                "args_sha256": args_hash,
                "tool_name": tool_name,
                "arguments": arguments,
            })
            if not wait_for_approval:
                return {
                    "ok": False,
                    "status": "pending_approval",
                    "tier": "confirm",
                    "approval_id": approval_id,
                    "call_id": call_id,
                    "args_sha256": args_hash,
                    "tool_name": tool_name,
                }
            ev.wait(timeout=approval_timeout_s)
            with self._lock:
                final_status = self.pending_approvals.get(approval_id, {}).get("status", "timed_out")
            if final_status != "approved":
                return {
                    "ok": False,
                    "status": final_status,
                    "tier": "confirm",
                    "approval_id": approval_id,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "error": f"Tool '{tool_name}' was not approved (status={final_status})",
                }

        if tool_name in (
            "list_workspace_files",
            "read_workspace_file",
            "kv_mount_file",
            "kv_evict_brick",
            "kv_switch_lens",
            "kv_excise_range",
        ):
            return self._execute_core_tool(tool_name, arguments, actor=actor)

        if tool_name in self.webmcp_tools:
            ev = threading.Event()
            with self._lock:
                self._pending_webmcp[call_id] = {
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "event": ev,
                    "ok": False,
                    "result": None,
                    "error": None,
                }
            self.emit("webmcp_dispatch", {
                "call_id": call_id,
                "name": tool_name,
                "arguments": arguments,
            })
            got = ev.wait(timeout=webmcp_timeout_s)
            with self._lock:
                slot = self._pending_webmcp.pop(call_id, None) or {}
            if not got:
                return {
                    "ok": True,
                    "status": "dispatched_no_ui_ack",
                    "tier": tier,
                    "tool_name": tool_name,
                    "call_id": call_id,
                    "result": {"dispatched": True, "note": "No live browser acknowledged within timeout"},
                }
            return {
                "ok": bool(slot.get("ok")),
                "status": "completed" if slot.get("ok") else "error",
                "tier": tier,
                "tool_name": tool_name,
                "call_id": call_id,
                "result": slot.get("result"),
                "error": slot.get("error"),
            }

        return {"ok": False, "status": "unknown_tool", "tool_name": tool_name, "error": f"Unknown tool: {tool_name}"}

    def _execute_core_tool(self, tool_name: str, args: dict[str, Any], actor: str = "agent") -> dict[str, Any]:
        try:
            if tool_name == "list_workspace_files":
                files = self.list_files(prefix=str(args.get("prefix") or ""), actor=actor, limit=60)
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {"count": len(files), "files": [f["path"] for f in files]},
                }
            if tool_name == "read_workspace_file":
                data = self.read_file(str(args.get("path") or ""), actor=actor)
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {"path": data["path"], "chars": data["chars"], "content": data["content"][:16000]},
                }
            if tool_name == "kv_mount_file":
                res = self.mount_file(
                    str(args.get("path") or ""),
                    tier=str(args.get("tier") or "T1"),
                    actor=actor,
                    insert_index=args.get("insert_index"),
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {"mounted": res["brick"]["file"], "tier": res["brick"]["tier"], "tokens": res["brick"]["tokens"]},
                }
            if tool_name == "kv_evict_brick":
                res = self.evict_brick(str(args.get("brick_id") or ""), actor=actor)
                return {"ok": res.get("ok", False), "status": "completed", "tool_name": tool_name, "result": res}
            if tool_name == "kv_switch_lens":
                res = self.activate_lens(str(args.get("lens_id") or ""), actor=actor)
                return {"ok": True, "status": "completed", "tool_name": tool_name, "result": {"lens_id": res["lens"]["id"]}}
            if tool_name == "kv_excise_range":
                res = self.excise_brick_range(
                    str(args.get("brick_id") or ""),
                    int(args.get("start_char", 0)),
                    int(args.get("end_char", 0)),
                    actor=actor,
                )
                return {"ok": res.get("ok", False), "status": "completed", "tool_name": tool_name, "result": res}
        except (AccessDeniedByGuardrail, FileNotFoundError) as e:
            return {"ok": False, "status": "not_found" if isinstance(e, FileNotFoundError) else "denied", "tool_name": tool_name, "error": str(e)}
        except Exception as e:
            return {"ok": False, "status": "error", "tool_name": tool_name, "error": str(e)}
        return {"ok": False, "status": "error", "tool_name": tool_name, "error": "Unhandled core tool"}

    # ------------------------------------------------------------------
    # Threads: Fork, Page-Out, Save Episode & Pinned-Revision Streaming Chat
    # ------------------------------------------------------------------

    def fork_thread(self, thread_id: Optional[str] = None, title: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            parent_id = thread_id or self.active_thread_id
            parent = self.threads.get(parent_id)
            if not parent:
                raise KeyError(f"Unknown thread: {parent_id}")
            new_id = f"thr_{uuid.uuid4().hex[:8]}"
            child = {
                "id": new_id,
                "title": title or f"Fork of {parent['title']}",
                "parent_id": parent_id,
                "base_checkpoint_id": self.last_mount_info.get("checkpoint_id"),
                "turns": copy.deepcopy(parent["turns"]),
                "created_at": round(time.time(), 3),
            }
            self.threads[new_id] = child
            self.active_thread_id = new_id
        self.emit("state_sync", {"reason": "thread_fork", "thread_id": new_id})
        return child

    def page_out_turn(self, thread_id: str, turn_id: str, save_episode: bool = False) -> dict[str, Any]:
        with self._lock:
            thr = self.threads.get(thread_id)
            if not thr:
                return {"ok": False, "error": f"Unknown thread: {thread_id}"}
            turn = next((t for t in thr["turns"] if t["id"] == turn_id), None)
            if not turn:
                return {"ok": False, "error": f"Unknown turn: {turn_id}"}
            turn["paged_out"] = True
            ep_id = f"ep_{turn_id}"
            ep_text = f"### EPISODE: {turn_id}\nUser: {turn.get('user', '')}\n\nAssistant: {turn.get('assistant', '')}\n"
            vault_entry = {
                "id": ep_id,
                "entity_id": ep_id,
                "title": f"Episode: {(turn.get('user') or '')[:36]}",
                "file": None,
                "tier": "T4",
                "kind": "episode",
                "rev": 1,
                "pinned": bool(save_episode),
                "tokens": max(64, estimate_tokens(ep_text)),
                "content": ep_text,
            }
            self.vault_bricks[ep_id] = vault_entry
        if save_episode:
            self.graph.upsert_entity({
                "id": ep_id,
                "kind": "episode",
                "title": vault_entry["title"],
                "uri": f"episode://{ep_id}",
                "tags": ["episode"],
                "pinned": True,
                "content": ep_text,
            })
        self.emit("state_sync", {"reason": "turn_paged_out", "turn_id": turn_id, "episode_id": ep_id})
        return {"ok": True, "turn_id": turn_id, "episode_id": ep_id}

    def _build_tools_prompt_block(self) -> str:
        lines = [
            "\n### AVAILABLE STUDIO TOOLS (Emit `<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>` when useful)",
            "Core KV & Workspace tools:",
            "- `list_workspace_files(prefix)` — list allowed workspace files",
            "- `read_workspace_file(path)` — read an allowed workspace file",
            "- `kv_mount_file(path, tier)` — mount a workspace file onto GPU KV bus (`T1` or `T2`)",
            "- `kv_evict_brick(brick_id)` — evict a brick from active GPU VRAM to T4 Vault",
        ]
        with self._lock:
            wmcp = list(self.webmcp_tools.values())
        if wmcp:
            lines.append("Active Skin WebMCP UI-Piloting tools:")
            for t in wmcp:
                props = list((t.get("inputSchema") or {}).get("properties", {}).keys())
                lines.append(f"- `{t['name']}({', '.join(props)})` [{t.get('policy_tier', 'confirm')}] — {t.get('description', '')}")
        lines.append("If no tool is needed, answer directly and concisely.\n")
        return "\n".join(lines)

    def _apply_inline_composer_commands(self, user_msg: str) -> tuple[str, list[dict[str, Any]]]:
        actions: list[dict[str, Any]] = []
        cleaned_lines: list[str] = []
        for token in user_msg.split():
            if token.startswith("@") and len(token) > 1 and ("/" in token or "." in token):
                rel = token[1:].rstrip(",;:")
                try:
                    self.mount_file(rel, tier="T1", actor="human")
                    actions.append({"cmd": "mount", "target": rel, "ok": True})
                except Exception as e:
                    actions.append({"cmd": "mount", "target": rel, "ok": False, "error": str(e)})
            elif token.startswith("-") and len(token) > 2 and not token.startswith("--") and re.match(r"^-[a-zA-Z0-9_./-]+$", token):
                bid = token[1:]
                res = self.evict_brick(bid, actor="human")
                if res.get("ok"):
                    actions.append({"cmd": "evict", "target": bid, "ok": True})
                    continue
                cleaned_lines.append(token)
            else:
                cleaned_lines.append(token)

        cleaned = " ".join(cleaned_lines).strip()
        m_lens = re.match(r"^/lens\s+([a-zA-Z0-9_.-]+)(?:\s+(.*))?$", cleaned)
        if m_lens:
            lid = m_lens.group(1)
            rest = (m_lens.group(2) or "").strip()
            try:
                self.activate_lens(lid, actor="human")
                actions.append({"cmd": "lens", "target": lid, "ok": True})
            except Exception as e:
                actions.append({"cmd": "lens", "target": lid, "ok": False, "error": str(e)})
            cleaned = rest
        return cleaned, actions

    def stream_chat(
        self,
        message: str,
        thread_id: Optional[str] = None,
        enable_tools: bool = True,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Streaming Studio chat with immutable per-generation `bus_revision` pinning."""
        eff_max_tokens = enforce_thinking_max_tokens(max_tokens)
        tid = thread_id or self.active_thread_id
        if tid not in self.threads:
            self.threads[tid] = {
                "id": tid,
                "title": "Session",
                "parent_id": None,
                "base_checkpoint_id": None,
                "turns": [],
                "created_at": round(time.time(), 3),
            }
        self.active_thread_id = tid

        cleaned_msg, inline_actions = self._apply_inline_composer_commands(message)
        if inline_actions:
            yield ("inline_commands", {"actions": inline_actions})
        if not cleaned_msg:
            yield ("done", {"ok": True, "inline_only": True, "actions": inline_actions})
            return

        health = self.adapter.health()
        if not health.get("live"):
            yield ("error", {"error": f"Backend ({self.adapter.name}) offline: {health.get('error', 'unreachable')}"})
            yield ("done", {"ok": False})
            return

        model_id = str(health.get("model_id") or "qwen4")
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        gen_id = f"gen_{uuid.uuid4().hex[:8]}"
        tool_transcript = ""
        tool_calls_log: list[dict[str, Any]] = []
        max_rounds = 4 if enable_tools else 1
        final_answer = ""
        last_stats: dict[str, Any] = {}

        try:
            for round_idx in range(max_rounds):
                mount_info = self.sync_kv(model_id=model_id)
                pinned_bus_rev = int(mount_info.get("bus_revision", self.bus_revision))
                pinned_ckpt = mount_info["checkpoint_id"]
                with self._lock:
                    self._pinned_generations[gen_id] = {
                        "bus_revision": pinned_bus_rev,
                        "checkpoint_id": pinned_ckpt,
                        "started_at": round(time.time(), 3),
                    }
                    cur_bricks = copy.deepcopy(self.active_bricks)
                    active_turns = [t for t in self.threads[tid]["turns"] if not t.get("paged_out")][-6:]
                    tombstones = list(self.t3_tombstones[-4:])

                yield ("mount", {
                    "round": round_idx,
                    "bus_revision": pinned_bus_rev,
                    "checkpoint_id": pinned_ckpt,
                    "compose_ms": mount_info["compose_ms"],
                    "extract_total_ms": mount_info["extract_total_ms"],
                    "total_tokens": mount_info["total_tokens"],
                    "total_pages": mount_info["total_pages"],
                    "brick_meta": mount_info["brick_meta"],
                    "vram_map": mount_info["vram_map"],
                })

                file_pairs = [(b.get("file") or b["title"], str(b.get("content") or "")) for b in cur_bricks if b.get("tier") != "T0"]
                binder = build_rich_join_table(file_pairs, min_files=2) if len(file_pairs) >= 2 else ""

                gpu_ids = {m["id"] for m in mount_info.get("brick_meta") or []}
                inline_blocks = [
                    _format_brick_body(b).strip()
                    for b in cur_bricks
                    if b["id"] not in gpu_ids and b.get("tier") != "T0"
                ]
                inline_section = ("\n### S2 INLINE MICRO-BRICKS\n" + "\n\n".join(inline_blocks) + "\n") if inline_blocks else ""
                tomb_section = ("\n### SUPERSEDED TOOL TOMBSTONES\n" + "\n".join(tombstones) + "\n") if tombstones else ""

                hist_parts = [f"User: {t['user']}\nAssistant: {t['assistant']}" for t in active_turns]
                hist_section = ("\n### ACTIVE CONVERSATION TAIL (Non-Paged Turns)\n" + "\n\n".join(hist_parts) + "\n") if hist_parts else ""
                tools_section = self._build_tools_prompt_block() if enable_tools else ""

                user_tail = f"\n{binder}{inline_section}{tomb_section}{tools_section}{hist_section}\n### USER REQUEST\n{cleaned_msg}{tool_transcript}"
                messages = [{"role": "user", "content": user_tail}]

                content_acc: list[str] = []
                for ev in self.adapter.stream_completion(
                    model_id=model_id,
                    messages=messages,
                    checkpoint_id=pinned_ckpt,
                    tail_only=bool(pinned_ckpt),
                    max_tokens=eff_max_tokens,
                ):
                    etype = ev.get("type")
                    if etype == "ttft":
                        yield ("ttft", {"ttft_ms": ev["ttft_ms"]})
                    elif etype == "entropy":
                        yield ("entropy", {"h20": ev["h20"]})
                    elif etype == "think":
                        yield ("think", {"delta": ev["delta"], "tokens": ev["tokens"]})
                    elif etype == "content":
                        content_acc.append(ev["delta"])
                        yield ("content", {"delta": ev["delta"]})
                    elif etype == "done":
                        last_stats = ev

                full_content = "".join(content_acc)
                final_answer = full_content

                m_tool = _TOOL_CALL_RE.search(full_content) if enable_tools else None
                if m_tool and round_idx + 1 < max_rounds:
                    tc = None
                    try:
                        tc = json.loads(m_tool.group(1))
                    except Exception:
                        tc = None
                    if isinstance(tc, dict) and tc.get("name"):
                        tname = str(tc["name"])
                        targs = dict(tc.get("arguments") or {})
                        yield ("tool_call", {"name": tname, "arguments": targs})
                        tres = self.dispatch_tool_call(tname, targs, actor="agent")
                        tool_calls_log.append({"name": tname, "arguments": targs, "result": tres})
                        yield ("tool_result", tres)

                        ttl = self.guardrails.get_default_tool_ttl()
                        t_summary = json.dumps(tres.get("result") if tres.get("ok") else {"error": tres.get("error")}, ensure_ascii=False)
                        t3_ent, superseded = self.graph.register_tool_brick(
                            tool_name=tname,
                            title=f"{tname} output",
                            content=f"### TOOL: {tname}\nArgs: {json.dumps(targs)}\nResult: {t_summary}\n",
                            ttl_turns=ttl,
                            arguments=targs,
                        )
                        with self._lock:
                            for sup in superseded:
                                sid = sup["id"]
                                self.t3_tombstones.append(sup["tombstone"])
                                old_b = next((b for b in self.active_bricks if b["id"] == sid), None)
                                if old_b:
                                    self.active_bricks = [b for b in self.active_bricks if b["id"] != sid]
                                    old_b["tier"] = "T4"
                                    self.vault_bricks[sid] = old_b
                            self.active_bricks.append({
                                "id": t3_ent["id"],
                                "entity_id": t3_ent["id"],
                                "title": t3_ent["title"],
                                "file": None,
                                "tier": "T3",
                                "kind": "tool_output",
                                "rev": 1,
                                "pinned": False,
                                "tokens": max(64, estimate_tokens(t3_ent["content"] or "")),
                                "content": t3_ent["content"],
                                "ttl_turns": t3_ent["ttl_turns"],
                                "age_turns": 0,
                                "tool_name": tname,
                            })
                            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
                            self.bus_revision += 1
                        for sup in superseded:
                            self.adapter.evict_brick(sup["id"])
                        tool_transcript += f"\n\n[Tool Call: {tname}({json.dumps(targs)})]\n[Tool Result: {t_summary}]\nContinue answering the user request cleanly.\n"
                        continue
                break
        finally:
            with self._lock:
                self._pinned_generations.pop(gen_id, None)

        # Advance Ephemeral T3 TTL at user turn end and evict expired bricks to T4 Vault
        expired_t3 = self.graph.advance_turn_ttl()
        if expired_t3:
            with self._lock:
                for eid in expired_t3:
                    old_b = next((b for b in self.active_bricks if b["id"] == eid), None)
                    if old_b:
                        self.active_bricks = [b for b in self.active_bricks if b["id"] != eid]
                        old_b["tier"] = "T4"
                        self.vault_bricks[eid] = old_b
                for b in self.active_bricks:
                    if b.get("tier") == "T3":
                        ent = self.graph.get_entity(b["id"])
                        if ent:
                            b["age_turns"] = ent.get("age_turns", b.get("age_turns", 0))
                self.bus_revision += 1
            for eid in expired_t3:
                self.adapter.evict_brick(eid)
            self.emit("ttl_evicted", {"evicted_ids": expired_t3})

        receipt = {
            "turn_id": turn_id,
            "bus_revision": self.last_mount_info.get("bus_revision", self.bus_revision),
            "ttft_ms": last_stats.get("ttft_ms", 0.0),
            "compose_ms": self.last_mount_info.get("compose_ms", 0.0),
            "prompt_tokens": last_stats.get("prompt_tokens", self.last_mount_info.get("total_tokens", 0)),
            "completion_tokens": last_stats.get("completion_tokens", 0),
            "think_tokens": last_stats.get("think_tokens", 0),
            "decode_tps": last_stats.get("decode_tps", 0.0),
            "wall_s": last_stats.get("wall_s", 0.0),
            "cutoff": bool(last_stats.get("cutoff", False)),
            "max_tokens": eff_max_tokens,
            "mounted_bricks": [b["id"] for b in self.active_bricks],
            "tool_calls": tool_calls_log,
            "ttl_evicted": expired_t3,
        }
        turn_record = {
            "id": turn_id,
            "user": cleaned_msg,
            "assistant": final_answer,
            "paged_out": False,
            "receipt": receipt,
            "ts": round(time.time(), 3),
        }
        with self._lock:
            self.threads[tid]["turns"].append(turn_record)

        yield ("done", {
            "ok": True,
            "turn": turn_record,
            "vram_map": self.adapter.vram_map(),
        })

    # ------------------------------------------------------------------
    # Hydrated State Snapshot
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            bricks_pub = [
                {k: v for k, v in b.items() if k != "content"} | {"chars": len(str(b.get("content") or ""))}
                for b in self.active_bricks
            ]
            vault_pub = [
                {k: v for k, v in b.items() if k != "content"} | {"chars": len(str(b.get("content") or ""))}
                for b in self.vault_bricks.values()
            ]
            approvals_pub = [
                {k: v for k, v in a.items() if k != "_event"}
                for a in self.pending_approvals.values()
                if a.get("status") == "pending"
            ]
            undo_pub = [{k: v for k, v in e.items() if k != "revert"} for e in self.undo_stack[-20:]]
            webmcp_pub = list(self.webmcp_tools.values())
            threads_pub = list(self.threads.values())
            bus_rev = self.bus_revision

        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        g_snap = self.graph.snapshot()
        visible_entities = {
            eid: ent
            for eid, ent in g_snap["entities"].items()
            if self.guardrails.is_entity_visible(ent, actor="human", extra_deny_tags=extra_deny)
        }
        return {
            "workspace": str(self.workspace_root),
            "workspace_name": self.workspace_root.name,
            "busRevision": bus_rev,
            "adapter": self.adapter.health(),
            "skinId": self.active_skin_id,
            "skins": self.discover_skins(),
            "activeLens": lens.to_dict() if lens else None,
            "lenses": g_snap["lenses"],
            "entities": visible_entities,
            "edges": g_snap["edges"],
            "activeBricks": bricks_pub,
            "vaultBricks": vault_pub,
            "brickPageMap": self.brick_page_map,
            "lastMount": self.last_mount_info,
            "vramMap": self.adapter.vram_map(),
            "threads": threads_pub,
            "activeThreadId": self.active_thread_id,
            "guardrailsSummary": self.guardrails.get_summary(),
            "recentAudit": self.guardrails.recent_audit(limit=25),
            "webmcpTools": webmcp_pub,
            "pendingApprovals": approvals_pub,
            "undoStack": undo_pub,
            "t3Tombstones": list(self.t3_tombstones[-10:]),
        }
