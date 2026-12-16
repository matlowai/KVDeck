"""Headless Pi-inspired KV-Block-Native Agent OS v2 Runtime (`KVOSRuntime`).

Unites:
  - `BackendBridge` normalizing any Layer-0 `KVBackendAdapter` (`HeliosAdapter` | `LlamaCppAdapter` |
    `TransformersKVAdapter` | `OpenAIFallbackAdapter`) with hard 64k floor & generation telemetry
  - Immutable Slot-0 `T0` repo anchor (Engine Law #10: `primer == Slot 0`, 0 cascade)
  - Minimalist KV-native workspace tools (`read`, `write`, `edit`, `bash` with hash-diff auto-refresh)
  - True Copy-on-Write (CoW) append-only JSONL `SessionTree` (`/tree`, `/fork`, `/switch`,
    `/bookmark`, `/diff-branch`, `/gc`) preserving referenced historical engine handles in `RAM_WARM`
    and restoring `W0` `WorkingMemoryBoard` state verbatim at 0 prefill
  - `ASTSymbolIndex` & `ASTQuickLinker` (`/ast-mount`) enforcing Laws #1, #3, #5, #8, #9
  - Two-layer `KVCompactor` (`/compact`, `/compact-auto`) combining lossless VRAM LRU offload
    and `W0` `<kv_commit>` ingestion
  - `ConstitutionalWatcher` (`/watch`) compiling standing-order rule packs ONCE behind `T0`
    and auditing candidate mutations at 0 workspace re-prefill
  - Minimalist bounded `AgentLoop` with veto bounce-back self-correction
  - Hot-reloadable `/reload` veto-capable `ExtensionManager`
"""
from __future__ import annotations

import hashlib
import json
import shlex
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from kvlink.join_table import ensure_warm_manifold_floor, estimate_tokens
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, KVBackendAdapter, MIN_THINKING_MAX_TOKENS

from .agent_loop import AgentLoop
from .ast_mount import ASTQuickLinker, ASTSymbolIndex
from .backend_bridge import BackendBridge
from .compactor import KVCompactor
from .extensions import ExtensionManager, GateDecision
from .session_tree import SessionNode, SessionTree
from .tools import WorkspaceKVTools
from .watcher import ConstitutionalWatcher, WatchReport


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _merge_gates(first: GateDecision, second: GateDecision) -> GateDecision:
    allowed = first.allowed and second.allowed
    if not allowed:
        action = "veto"
    elif first.action == "warn" or second.action == "warn":
        action = "warn"
    else:
        action = "allow"
    return GateDecision(
        allowed=allowed,
        action=action,
        reasons=list(first.reasons) + list(second.reasons),
        findings=list(first.findings) + list(second.findings),
    )


class KVOSRuntime:
    """Headless, adapter-agnostic KV-block agent operating system v2 runtime."""

    def __init__(
        self,
        workspace_root: str | Path,
        adapter: KVBackendAdapter,
        *,
        session_path: Optional[str | Path] = None,
        extension_dirs: Optional[Sequence[str | Path]] = None,
        system_prompt: str = (
            "You are KV-OS, a minimalist coding agent with addressable KV-block memory. "
            "Mounted workspace files live directly in your KV cache; rely on the LIVE MEMORY TABLE "
            "in the tail to know which files are currently mounted in VRAM vs offloaded in RAM."
        ),
        compose_mode: Optional[str] = None,
        watch_mode: str = "off",
        rules_dir: Optional[str | Path] = None,
        vram_token_budget: Optional[int] = None,
        is_thinking_model: Optional[bool] = None,
        classifier_adapter: Optional[KVBackendAdapter] = None,
        max_loop_rounds: int = 8,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.adapter = adapter
        self.bridge = BackendBridge(adapter, is_thinking_model=is_thinking_model)
        self.system_prompt = system_prompt
        self.compose_mode = compose_mode or self.bridge.select_compose_mode(adapter)

        state_dir = self.workspace_root / ".kv_os"
        self.session_tree = SessionTree(session_path or (state_dir / "session.jsonl"))
        ext_dirs = list(extension_dirs) if extension_dirs is not None else [state_dir / "extensions"]
        self.extensions = ExtensionManager(ext_dirs)
        self.extensions.reload()

        # Two-layer compactor (Layer-1 lossless LRU offload + Layer-2 W0 WorkingMemoryBoard)
        self.compactor = KVCompactor(vram_token_budget=vram_token_budget)

        # AST symbol index + Quick-Linker
        self.ast_index = ASTSymbolIndex(self.workspace_root, db_path=":memory:")
        self.ast_linker = ASTQuickLinker(self.workspace_root, self.ast_index, runtime=self)

        # KV-Remix ConstitutionalWatcher
        eff_rules_dir = Path(rules_dir) if rules_dir is not None else (state_dir / "rules")
        watch_adapter = classifier_adapter if classifier_adapter is not None else adapter
        watch_bridge = (
            BackendBridge(watch_adapter)
            if classifier_adapter is not None
            else self.bridge
        )
        self.watcher = ConstitutionalWatcher(
            watch_adapter,
            bridge=watch_bridge,
            mode=watch_mode,
            rules_dir=eff_rules_dir,
            extensions=self.extensions,
        )
        self.last_watch_report: Optional[WatchReport] = None

        # Live KV bus tracking (true CoW handle-level + logical tracking)
        self._t0_text: str = ""
        self._t0_handle: Optional[str] = None
        self._handles: dict[str, str] = {}  # logical_id -> active engine brick handle
        self._content_shas: dict[str, str] = {}  # logical_id -> sha12(content)
        self._handle_tokens: dict[str, int] = {}  # engine_handle -> token count
        self._handle_to_logical: dict[str, str] = {}  # engine_handle -> logical_id
        self._vram_handles: set[str] = set()  # engine handles currently in VRAM
        self._ram_handles: set[str] = set()  # engine handles currently in RAM_WARM
        self._mounted: list[str] = []  # ordered logical IDs active in VRAM (excluding t0)
        self._ram_warm: set[str] = set()  # logical IDs offloaded in Host CPU RAM
        self._pinned: set[str] = set()  # pinned logical IDs protected from LRU offload
        self._w0_capsules: list[dict[str, Any]] = []
        self._last_join_table: str = ""

        self.tools = WorkspaceKVTools(
            self.workspace_root,
            on_mount_file=self.mount_file_text,
            on_patch_file=self.patch_file_text,
            on_before_write=self._gate_write,
            on_before_edit=self._gate_edit,
            on_before_bash=self._gate_bash,
            on_list_tracked_files=self._tracked_workspace_files,
            on_file_deleted=self._handle_deleted_file,
        )
        self.agent_loop = AgentLoop(self, max_rounds=max_loop_rounds)

    def close(self) -> None:
        """Release internal resources cleanly (SQLite AST FTS5 connection)."""
        self.ast_index.close()

    # ------------------------------------------------------------------
    # Pre-Action Gates (ExtensionManager + ConstitutionalWatcher)
    # ------------------------------------------------------------------

    def _active_workspace_handles(self) -> list[str]:
        out: list[str] = []
        for lid in self._mounted:
            h = self._handles.get(lid)
            if h and h in self._vram_handles:
                out.append(h)
        return out

    def _active_workspace_tokens(self) -> int:
        return sum(self._handle_tokens.get(h, 0) for h in self._active_workspace_handles())

    def _evaluate_mutation_gate(
        self,
        action_kind: str,
        event_name: str,
        payload: dict[str, Any],
    ) -> GateDecision:
        ext_dec = self.extensions.emit_gate(event_name, payload)
        if self.watcher.mode == "off":
            return ext_dec
        self.ensure_t0_anchor()
        same_adapter = self.watcher.adapter is self.adapter
        report = self.watcher.audit_action(
            action_kind,
            payload,
            t0_handle=self._t0_handle if same_adapter else None,
            t0_text=self._t0_text,
            workspace_handles=self._active_workspace_handles() if same_adapter else [],
            workspace_tokens=self._active_workspace_tokens() if same_adapter else 0,
            t0_tokens=estimate_tokens(self._t0_text) if same_adapter else 0,
            system_prompt=self.system_prompt,
            compose_mode=self.compose_mode,
        )
        self.last_watch_report = report
        return _merge_gates(ext_dec, report.to_gate_decision())

    def _gate_write(self, rel_path: str, content: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "write",
            "on_before_write",
            {"path": rel_path, "content": content},
        )

    def _gate_edit(self, rel_path: str, old_text: str, new_text: str, after: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "edit",
            "on_before_edit",
            {"path": rel_path, "old_text": old_text, "new_text": new_text, "after": after},
        )

    def _gate_bash(self, command: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "bash",
            "on_before_bash",
            {"command": command},
        )

    def _tracked_workspace_files(self) -> list[str]:
        return sorted(set(self._mounted) | set(self._ram_warm) | set(self._handles.keys()))

    def _handle_deleted_file(self, rel_path: str) -> None:
        if rel_path in self._handles:
            old_h = self._handles[rel_path]
            if self.session_tree.is_handle_referenced(old_h):
                self.yoink_brick(rel_path, keep_in_ram=True)
            else:
                self.yoink_brick(rel_path, keep_in_ram=False)

    # ------------------------------------------------------------------
    # Engine Law #10: Immutable Slot-0 T0 Anchor + True CoW KV Lifecycle
    # ------------------------------------------------------------------

    def ensure_t0_anchor(self, force_text: Optional[str] = None) -> dict[str, Any]:
        """Build and freeze the immutable Slot-0 workspace repo anchor once per runtime."""
        if self._t0_handle is not None and force_text is None:
            return {"helios_brick_id": self._t0_handle, "cached": True}
        if force_text is not None:
            self._t0_text = force_text
        elif not self._t0_text:
            _skip_dirs = {".git", ".kv_os", ".kvstudio", "node_modules", "__pycache__", ".venv", "venv"}
            _secret_exts = {".pem", ".key", ".p12", ".pfx"}
            files = []
            for p in sorted(self.workspace_root.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(self.workspace_root)
                if any(part in _skip_dirs for part in rel.parts):
                    continue
                name_low = rel.name.lower()
                if name_low == ".env" or name_low.startswith(".env.") or rel.suffix.lower() in _secret_exts:
                    continue
                files.append(rel.as_posix())
                if len(files) >= 200:
                    break
            listing = "\n".join(f"- {f}" for f in files) or "- (empty workspace)"
            raw_t0 = (
                "# IMMUTABLE WORKSPACE T0 ANCHOR (SLOT 0)\n"
                f"Workspace: {self.workspace_root.name}\n"
                f"Files:\n{listing}\n"
            )
            self._t0_text = ensure_warm_manifold_floor(
                raw_t0,
                [("workspace_manifest.md", raw_t0)],
                min_tokens=512,
            )
        info = self.adapter.extract_brick(
            "t0_anchor",
            self._t0_text,
            system_prompt=self.system_prompt,
            primer_text=None,
            model_id=self.bridge.resolve_model_id(self.adapter),
        )
        self._t0_handle = str(info["helios_brick_id"])
        self._vram_handles.add(self._t0_handle)
        self._handle_tokens[self._t0_handle] = int(info.get("tokens") or estimate_tokens(self._t0_text))
        return info

    def _active_engine_ids(self) -> list[str]:
        self.ensure_t0_anchor()
        ids: list[str] = [self._t0_handle] if self._t0_handle else []
        for lid in self._mounted:
            h = self._handles.get(lid)
            if h:
                ids.append(h)
        return ids

    def _sync_bus_view(self) -> dict[str, Any]:
        active_ids = self._active_engine_ids()
        if self.bridge.supports_inline_brick_ids(self.adapter):
            return {
                "io_mode": "inline-ephemeral",
                "compose_mode": self.compose_mode,
                "brick_ids": list(active_ids),
                "total_tokens": sum(self._handle_tokens.get(h, 0) for h in active_ids),
            }
        return self.adapter.mount_bus(active_ids, compose_mode=self.compose_mode)

    def kv_manifest(self) -> dict[str, Any]:
        """Snapshot the complete CoW live KV bus manifest (stored in SessionTree nodes)."""
        tracked_lids = set(self._mounted) | set(self._ram_warm)
        return {
            "t0_handle": self._t0_handle,
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "handles": {k: self._handles[k] for k in tracked_lids if k in self._handles},
            "content_shas": {k: self._content_shas[k] for k in tracked_lids if k in self._content_shas},
            "compose_mode": self.compose_mode,
            "w0_capsules": list(self._w0_capsules),
            "w0_snapshot": self.compactor.export_w0_snapshot(),
        }

    def _has_any_referenced_handle_for(self, rel_path: str) -> bool:
        """True if ANY historical or active handle for `rel_path` is pinned by SessionTree."""
        refd = self.session_tree.referenced_handles()
        cur = self._handles.get(rel_path)
        if cur and cur in refd:
            return True
        for h, lid in self._handle_to_logical.items():
            if lid == rel_path and h in refd:
                return True
        return False

    def mount_file_text(self, rel_path: str, content: str, *, pin: bool = False) -> dict[str, Any]:
        """Extract/mount one file brick behind immutable T0 (Law #10) and emit extension hook."""
        self.ensure_t0_anchor()
        body = f"# FILE: {rel_path}\n{content}\n"
        sha = _sha12(content)
        old_handle = self._handles.get(rel_path)

        info = self.adapter.extract_brick(
            rel_path,
            body,
            system_prompt=self.system_prompt,
            primer_text=self._t0_text,
            model_id=self.bridge.resolve_model_id(self.adapter),
        )
        new_handle = str(info["helios_brick_id"])
        toks = int(info.get("tokens") or estimate_tokens(body))

        if old_handle and old_handle != new_handle and old_handle in self._vram_handles:
            if self.session_tree.is_handle_referenced(old_handle):
                is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
                strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail)
                self.adapter.offload_bricks([old_handle], target="ram", strip_state=strip)
                self._vram_handles.discard(old_handle)
                self._ram_handles.add(old_handle)
            else:
                if not self._has_any_referenced_handle_for(rel_path):
                    self._evict_exact_handle_safe(old_handle)
                    self._vram_handles.discard(old_handle)
                    self._handle_tokens.pop(old_handle, None)
                    self._handle_to_logical.pop(old_handle, None)

        self._handles[rel_path] = new_handle
        self._content_shas[rel_path] = sha
        self._handle_tokens[new_handle] = toks
        self._handle_to_logical[new_handle] = rel_path
        self._vram_handles.add(new_handle)
        self._ram_handles.discard(new_handle)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        if pin:
            self._pinned.add(rel_path)
        self.compactor.touch(rel_path, tokens=toks)
        self._last_join_table = ""

        mount_res = self._sync_bus_view()
        self.extensions.emit("on_brick_mount", {"path": rel_path, "info": info, "mount": mount_res})
        return {**info, "mount": mount_res}

    def patch_file_text(self, rel_path: str, content: str) -> dict[str, Any]:
        """CoW hot-patch `rel_path` in place (0 ms cascade on neighbors; preserves shared tree handles in RAM_WARM!)."""
        self.ensure_t0_anchor()
        body = f"# FILE: {rel_path}\n{content}\n"
        sha = _sha12(content)
        old_handle = self._handles.get(rel_path)
        cow_preserved = False

        # True Copy-on-Write: NEVER call prefix-evicting `patch_brick(rel_path)` if ANY
        # historical or active handle for `rel_path` is referenced by another SessionTree branch!
        any_refd = self._has_any_referenced_handle_for(rel_path)
        if any_refd:
            info = self.adapter.extract_brick(
                rel_path,
                body,
                system_prompt=self.system_prompt,
                primer_text=self._t0_text,
                model_id=self.bridge.resolve_model_id(self.adapter),
            )
            new_handle = str(info["helios_brick_id"])
            if old_handle and old_handle != new_handle and old_handle in self._vram_handles:
                if self.session_tree.is_handle_referenced(old_handle):
                    is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
                    strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail)
                    self.adapter.offload_bricks([old_handle], target="ram", strip_state=strip)
                    self._vram_handles.discard(old_handle)
                    self._ram_handles.add(old_handle)
                else:
                    self._vram_handles.discard(old_handle)
            cow_preserved = True
        else:
            info = self.adapter.patch_brick(
                rel_path,
                body,
                system_prompt=self.system_prompt,
                primer_text=self._t0_text,
                model_id=self.bridge.resolve_model_id(self.adapter),
            )
            new_handle = str(info["helios_brick_id"])
            if old_handle and old_handle != new_handle:
                self._vram_handles.discard(old_handle)
                self._ram_handles.discard(old_handle)
                self._handle_to_logical.pop(old_handle, None)
                self._handle_tokens.pop(old_handle, None)

        # Invalidate any stale surgical AST slices (`rel_path::Symbol`) derived from the old file text
        if "::" not in rel_path:
            stale_slices = [lid for lid in list(self._mounted) if lid.startswith(f"{rel_path}::")]
            for slid in stale_slices:
                try:
                    self.yoink_brick(slid, keep_in_ram=self._has_any_referenced_handle_for(slid))
                except Exception:
                    pass

        toks = int(info.get("tokens") or estimate_tokens(body))
        self._handles[rel_path] = new_handle
        self._content_shas[rel_path] = sha
        self._handle_tokens[new_handle] = toks
        self._handle_to_logical[new_handle] = rel_path
        self._vram_handles.add(new_handle)
        self._ram_handles.discard(new_handle)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        self.compactor.touch(rel_path, tokens=toks)
        self._last_join_table = ""

        mount_res = self._sync_bus_view()
        self.extensions.emit(
            "on_brick_edit",
            {"path": rel_path, "info": info, "mount": mount_res, "cow_preserved": cow_preserved},
        )
        return {**info, "cow_preserved": cow_preserved, "preserved_handle": old_handle if cow_preserved else None, "mount": mount_res}

    def yoink_brick(self, rel_path: str, *, keep_in_ram: bool = True) -> dict[str, Any]:
        """Move `rel_path` out of active VRAM into Host CPU RAM (or hard-evict if unreferenced)."""
        if rel_path not in self._handles:
            raise KeyError(f"Brick not mounted: {rel_path!r}")
        hid = self._handles[rel_path]
        is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
        is_sole = len(self._mounted) == 1 and is_tail
        if rel_path in self._mounted:
            self._mounted.remove(rel_path)

        # Protect CoW handles referenced by SessionTree from accidental hard eviction (active OR historical!)
        eff_keep_ram = keep_in_ram or self._has_any_referenced_handle_for(rel_path)
        if eff_keep_ram:
            strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail, is_sole_tail=is_sole)
            tier_res = self.adapter.offload_bricks([hid], target="ram", strip_state=strip)
            self._vram_handles.discard(hid)
            self._ram_handles.add(hid)
            self._ram_warm.add(rel_path)
            mode = "ram_offload"
        else:
            tier_res = self.adapter.evict_brick(rel_path)
            self._handles.pop(rel_path, None)
            self._content_shas.pop(rel_path, None)
            self._vram_handles.discard(hid)
            self._ram_handles.discard(hid)
            self._handle_to_logical.pop(hid, None)
            self._handle_tokens.pop(hid, None)
            self._ram_warm.discard(rel_path)
            self.compactor.remove_tracking(rel_path)
            mode = "hard_evict"

        self._last_join_table = ""
        mount_res = self._sync_bus_view()
        self.extensions.emit("on_brick_evict", {"path": rel_path, "mode": mode, "mount": mount_res})
        return {"ok": True, "path": rel_path, "mode": mode, "tier_res": tier_res, "mount": mount_res}

    def reload_brick(self, rel_path: str) -> dict[str, Any]:
        """DMA-reload an offloaded brick from Host CPU RAM back into VRAM (0 prefill!)."""
        if rel_path not in self._handles:
            raise KeyError(f"Brick not known (hard-evicted or never read): {rel_path!r}")
        hid = self._handles[rel_path]
        rel = self.adapter.reload_bricks([hid])
        self._ram_handles.discard(hid)
        self._vram_handles.add(hid)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        self.compactor.touch(rel_path, tokens=self._handle_tokens.get(hid))
        self._last_join_table = ""
        mount_res = self._sync_bus_view()
        return {**rel, "mount": mount_res}

    def _evict_exact_handle_safe(self, handle: str) -> None:
        """Evict an exact engine brick handle without appending a trailing '_' prefix (BUG-01 fix)."""
        evict_exact = getattr(self.adapter, "evict_exact_handle", None)
        if callable(evict_exact):
            try:
                evict_exact(handle)
                return
            except Exception:
                pass
        try:
            self.adapter.evict_brick(handle, exact=True)
        except TypeError:
            try:
                self.adapter.evict_brick(handle)
            except Exception:
                pass
        except Exception:
            pass

    # ------------------------------------------------------------------
    # True CoW Tree Branching (/fork, /switch, /bookmark, /diff-branch, /gc)
    # ------------------------------------------------------------------

    def fork_session(self, from_node_id: Optional[str] = None, *, label: str = "") -> SessionNode:
        """Fork the session tree at `from_node_id` (default: head) preserving & reconciling the CoW KV manifest."""
        prev_head = self.session_tree.head_id
        eff_manifest = self.kv_manifest() if from_node_id is None else None
        node = self.session_tree.fork(from_node_id, label=label, kv_manifest=eff_manifest)
        # BUG-22 fix: if forking from a historical node, reconcile live VRAM/RAM/W0 to match that fork!
        if from_node_id is not None and node.parent_id != prev_head:
            self.switch_session(node.node_id)
        self.extensions.emit("on_fork", {"node_id": node.node_id, "parent_id": node.parent_id, "label": node.label})
        return node

    def bookmark_session(self, name: str) -> SessionNode:
        """Create a named CoW bookmark node at the current head with the live KV manifest."""
        node = self.session_tree.bookmark(name, kv_manifest=self.kv_manifest())
        return node

    def diff_branches(self, a_ref: str, b_ref: str) -> dict[str, Any]:
        """Diff live KV manifests, CoW handles, and W0 state between two nodes or bookmarks."""
        return self.session_tree.diff_branches(a_ref, b_ref)

    def switch_session(self, node_id: str) -> dict[str, Any]:
        """Switch active head to `node_id` (or bookmark), atomically reconciling VRAM/RAM handles and joining W0!"""
        resolved_id = self.session_tree.resolve_ref(node_id)
        gate = self.extensions.emit_gate(
            "on_switch",
            {"from_node_id": self.session_tree.head_id, "to_node_id": resolved_id},
        )
        if not gate.allowed:
            return {"ok": False, "vetoed": True, "reasons": gate.reasons, "gate": gate.to_dict()}

        # BUG-23 fix: read target manifest BEFORE mutating head or local handle sets!
        target_node = self.session_tree.nodes[resolved_id]
        manifest = target_node.kv_manifest or {}
        want_mounted = list(manifest.get("mounted_bricks") or [])
        want_ram = set(manifest.get("ram_warm_bricks") or [])
        want_handles: dict[str, str] = dict(manifest.get("handles") or {})
        want_shas: dict[str, str] = dict(manifest.get("content_shas") or {})
        want_set = set(want_mounted)

        # Resolve target VRAM handles (prefer exact handle stored in target manifest!)
        target_vram_handle_by_lid: dict[str, str] = {}
        for lid in want_mounted:
            h = want_handles.get(lid) or self._handles.get(lid)
            if h:
                target_vram_handle_by_lid[lid] = h
        want_vram_handles = set(target_vram_handle_by_lid.values())

        # Plan offload sets without mutating local tracking until adapter calls succeed
        protected = ({self._t0_handle} if self._t0_handle else set()) | self.watcher.compiled_rule_handles()
        to_offload_strip: list[str] = []
        to_offload_keep: list[str] = []
        offload_ram_lids: set[str] = set()
        for idx, lid in enumerate(list(self._mounted)):
            cur_h = self._handles.get(lid)
            if cur_h and cur_h not in want_vram_handles and cur_h not in protected and cur_h in self._vram_handles:
                is_tail = idx == len(self._mounted) - 1
                is_sole = len(self._mounted) == 1
                if self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail, is_sole_tail=is_sole):
                    to_offload_strip.append(cur_h)
                else:
                    to_offload_keep.append(cur_h)
                if lid not in want_set:
                    offload_ram_lids.add(lid)

        for cur_h in list(self._vram_handles):
            if cur_h not in want_vram_handles and cur_h not in protected and cur_h not in to_offload_strip and cur_h not in to_offload_keep:
                to_offload_strip.append(cur_h)

        # Execute adapter offload calls FIRST (fail cleanly with zero partial local corruption!)
        if to_offload_strip:
            self.adapter.offload_bricks(to_offload_strip, target="ram", strip_state=True)
        if to_offload_keep:
            self.adapter.offload_bricks(to_offload_keep, target="ram", strip_state=False)

        offloaded_all = to_offload_strip + to_offload_keep
        offloaded_count = len(offloaded_all)
        for cur_h in offloaded_all:
            self._vram_handles.discard(cur_h)
            self._ram_handles.add(cur_h)
        self._ram_warm.update(offload_ram_lids)

        # Plan DMA reload FIRST, execute adapter reload BEFORE mutating local tracking
        to_reload_pairs: list[tuple[str, str]] = []
        already_vram_pairs: list[tuple[str, str]] = []
        missing_lids: list[str] = []
        re_extracted: list[str] = []
        for lid in want_mounted:
            th = target_vram_handle_by_lid.get(lid)
            if th and th in self._ram_handles:
                to_reload_pairs.append((lid, th))
            elif th and th in self._vram_handles:
                already_vram_pairs.append((lid, th))
            else:
                missing_lids.append(lid)

        to_reload = [th for _, th in to_reload_pairs]
        if to_reload:
            self.adapter.reload_bricks(to_reload)

        for lid, th in to_reload_pairs:
            self._ram_handles.discard(th)
            self._vram_handles.add(th)
            self._handles[lid] = th
            self._handle_to_logical[th] = lid
            self._ram_warm.discard(lid)
        for lid, th in already_vram_pairs:
            self._handles[lid] = th
            self._ram_warm.discard(lid)

        # Commit head pointer now that offload & reload succeeded
        target = self.session_tree.switch_to(resolved_id)

        # Re-extract missing bricks with BUG-02 real ASTSymbolIndex slice extraction (no swallowed AttributeError!)
        re_extracted_set: set[str] = set()
        if any("::" in lid for lid in missing_lids):
            self.ast_index.sync()
        for lid in missing_lids:
            if "::" in lid:
                base_rel, sym_name = lid.split("::", 1)
                full = self.workspace_root / base_rel
                if full.exists() and full.is_file():
                    raw_src = full.read_text(encoding="utf-8", errors="replace")
                    slice_res = self.ast_index.extract_surgical_slice(base_rel, raw_src, sym_name)
                    slice_text = str(slice_res.get("text") or raw_src)
                    self.mount_file_text(lid, slice_text)
                    re_extracted.append(lid)
                    re_extracted_set.add(lid)
                continue
            full = self.workspace_root / lid
            if full.exists() and full.is_file():
                self.mount_file_text(lid, full.read_text(encoding="utf-8", errors="replace"))
                re_extracted.append(lid)
                re_extracted_set.add(lid)

        # Restore logical handle bindings & SHAs ONLY for reused handles (never poison freshly re-extracted SHAs!)
        for lid, h in want_handles.items():
            if lid not in want_set and (h in self._ram_handles or h in self._vram_handles):
                self._handles[lid] = h
                self._handle_to_logical[h] = lid
        for lid, sha in want_shas.items():
            if lid not in re_extracted_set:
                self._content_shas[lid] = sha

        self._mounted = [lid for lid in want_mounted if lid in self._handles]
        self._ram_warm.update(lid for lid in want_ram if lid in self._handles and lid not in want_set)
        self._ram_warm.difference_update(want_set)

        # Restore CoW W0 snapshot verbatim for target branch (branch-isolated facts!)
        existing_capsules = list(self._w0_capsules)
        target_capsules = list(manifest.get("w0_capsules") or [])
        merged_capsules = list(target_capsules)
        for cap in existing_capsules:
            if cap not in merged_capsules:
                merged_capsules.append(cap)
        self._w0_capsules = merged_capsules[-24:]
        w0_snap = self.compactor.restore_w0_snapshot(manifest.get("w0_snapshot"))

        self._last_join_table = ""
        mount_res = self._sync_bus_view()
        return {
            "ok": True,
            "node_id": target.node_id,
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "handles": {lid: self._handles[lid] for lid in self._mounted if lid in self._handles},
            "offloaded_count": offloaded_count,
            "reloaded_count": len(to_reload),
            "re_extracted": re_extracted,
            "w0_revision": w0_snap.get("revision", 0),
            "mount": mount_res,
        }

    def garbage_collect(self) -> dict[str, Any]:
        """Evict unreferenced engine handles not pinned by active VRAM, T0, bookmarks, or watcher rules."""
        protected: set[str] = set(self._vram_handles) | self.watcher.compiled_rule_handles()
        if self._t0_handle:
            protected.add(self._t0_handle)
        known = set(self._vram_handles) | set(self._ram_handles) | set(self._handle_to_logical.keys())
        candidates = self.session_tree.garbage_collect_candidates(known, protected_handles=protected)

        evicted: list[str] = []
        for hid in candidates:
            lid = self._handle_to_logical.get(hid)
            self._evict_exact_handle_safe(hid)
            evicted.append(hid)
            self._ram_handles.discard(hid)
            self._vram_handles.discard(hid)
            self._handle_tokens.pop(hid, None)
            self._handle_to_logical.pop(hid, None)
            if lid and self._handles.get(lid) == hid:
                self._handles.pop(lid, None)
                self._content_shas.pop(lid, None)
                self._ram_warm.discard(lid)

        return {
            "ok": True,
            "evicted_handles": evicted,
            "evicted_count": len(evicted),
            "skipped_prefix_shared": [],
            "remaining_handles": len(self._handle_to_logical),
        }

    # ------------------------------------------------------------------
    # Two-Layer Compaction (/compact, /compact-auto)
    # ------------------------------------------------------------------

    def maybe_auto_compact(self, *, vram_token_budget: Optional[int] = None) -> dict[str, Any]:
        """Layer 1: lossless LRU offload of cold non-pinned VRAM bricks to `RAM_WARM` when over budget."""
        token_counts = {
            lid: self._handle_tokens.get(self._handles.get(lid, ""), 0)
            for lid in self._mounted
        }
        res = self.compactor.enforce_vram_budget(
            self._mounted,
            offload_fn=lambda lid: self.yoink_brick(lid, keep_in_ram=True),
            token_counts=token_counts,
            vram_token_budget=vram_token_budget,
            pinned=sorted(self._pinned),
        )
        if res.get("triggered"):
            self.extensions.emit("on_compact", {"layer": "vram_lru", **res})
        return res

    def commit_turn_capsule(
        self,
        summary: str,
        *,
        keep_facts: Optional[list[str]] = None,
        ruled_out: Optional[list[str]] = None,
        open_questions: Optional[list[str]] = None,
        call_graph_links: Optional[list[str]] = None,
    ) -> SessionNode:
        """Append a Layer-2 `W0` Micro-Compact capsule and record a `compact` node in the SessionTree."""
        cap = {
            "capsule_id": f"C{len(self._w0_capsules) + 1}",
            "summary": str(summary).strip(),
            "keep_facts": list(keep_facts or []),
            "ts": round(time.time(), 2),
        }
        self._w0_capsules.append(cap)
        diff = self.compactor.commit_capsule(
            cap["summary"],
            keep_facts=keep_facts or (),
            ruled_out=ruled_out or (),
            open_questions=open_questions or (),
            call_graph_links=call_graph_links or (),
        )
        node = self.session_tree.append_node(
            kind="compact",
            label=cap["capsule_id"],
            turn_summary=cap["summary"],
            kv_manifest=self.kv_manifest(),
        )
        self.extensions.emit("on_turn_commit", {"capsule": cap, "diff": diff, "node_id": node.node_id})
        self.extensions.emit("on_compact", {"layer": "w0_capsule", "node_id": node.node_id, "diff": diff})
        return node

    # ------------------------------------------------------------------
    # Query Tail Construction & Streaming Turn Execution
    # ------------------------------------------------------------------

    def build_live_memory_tail(self, user_prompt: str) -> str:
        """Engine Law #10 + Law #3: keep LIVE OS MEMORY TABLE, W0 board, and Rich Join-Table strictly in tail."""
        parts = [
            "### LIVE KV-OS MEMORY TABLE",
            f"VRAM_ACTIVE: {', '.join(self._mounted) if self._mounted else '(none)'}",
            f"RAM_WARM (0 VRAM cost, instant reload): {', '.join(sorted(self._ram_warm)) if self._ram_warm else '(none)'}",
        ]
        w0_md = self.compactor.render_w0_markdown()
        if w0_md:
            parts.append(w0_md.rstrip())
        elif self._w0_capsules:
            w0_lines = [f"- [{c['capsule_id']}] {c['summary']}" for c in self._w0_capsules]
            parts.append("### W0 MICRO-COMPACT CAPSULES\n" + "\n".join(w0_lines))
        if self._last_join_table:
            parts.append(self._last_join_table.rstrip())
        parts.append(f"### USER REQUEST\n{user_prompt}")
        return "\n".join(parts)

    def run_turn(
        self,
        user_prompt: str,
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        record_session_node: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Execute one turn against the active KV bus via `BackendBridge` and optionally persist a SessionTree node."""
        self.ensure_t0_anchor()
        self.extensions.emit("on_before_turn", {"prompt": user_prompt, "manifest": self.kv_manifest()})

        tail_text = self.build_live_memory_tail(user_prompt)
        msgs = [{"role": "user", "content": tail_text}]
        brick_ids = self._active_engine_ids()

        content_parts: list[str] = []
        done_ev: dict[str, Any] = {}
        for ev in self.bridge.stream_completion(
            messages=msgs,
            brick_ids=brick_ids,
            compose_mode=self.compose_mode,
            tail_only=True,
            max_tokens=max_tokens,
            is_classifier=False,
            lane="main",
        ):
            if ev.get("type") == "content":
                content_parts.append(str(ev.get("delta") or ""))
            elif ev.get("type") == "loop_telemetry" and ev.get("triggered"):
                self.extensions.emit("on_loop_detected", dict(ev))
            elif ev.get("type") == "done":
                done_ev = ev
            yield ev

        raw_assistant = "".join(content_parts)
        if not record_session_node:
            return

        cleaned_assistant, commit_diff = self.compactor.ingest_assistant_output(raw_assistant)
        if commit_diff is not None:
            self.extensions.emit("on_turn_commit", {"diff": commit_diff, "source": "kv_commit_block"})
            yield {"type": "w0_commit", "diff": commit_diff}

        node = self.session_tree.append_node(
            kind="turn",
            user_text=user_prompt,
            assistant_text=cleaned_assistant,
            turn_summary=user_prompt[:64],
            kv_manifest=self.kv_manifest(),
        )
        self.extensions.emit("on_after_turn", {"node_id": node.node_id, "done": done_ev})
        yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}

    def run_agent_loop(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        """Delegate a multi-round tool-calling turn to `AgentLoop`."""
        return self.agent_loop.run(user_prompt, max_rounds=max_rounds, max_tokens=max_tokens)

    # ------------------------------------------------------------------
    # Pi-Style Slash Command Router
    # ------------------------------------------------------------------

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        """Dispatch built-in Pi-style slash commands or dynamically loaded extension commands."""
        raw = line.strip()
        if not raw.startswith("/"):
            return {"ok": False, "error": "Not a slash command"}
        parts = raw[1:].split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "tree":
            return {"ok": True, "output": self.session_tree.render_tree()}
        if cmd == "bus":
            m = self.kv_manifest()
            return {"ok": True, "manifest": m, "output": json.dumps(m, indent=2)}
        if cmd == "fork":
            toks = arg.split(None, 1)
            src = None
            if toks:
                try:
                    src = self.session_tree.resolve_ref(toks[0])
                except KeyError:
                    src = None
            lbl = toks[1] if (src and len(toks) > 1) else (arg if not src else "")
            node = self.fork_session(src, label=lbl)
            return {"ok": True, "node_id": node.node_id, "output": f"Forked -> {node.node_id} ({node.label})"}
        if cmd == "switch":
            res = self.switch_session(arg)
            if not res.get("ok"):
                return {**res, "output": f"Switch vetoed: {res.get('reasons')}"}
            return {
                **res,
                "output": f"Switched to {res['node_id']} (VRAM={res['mounted_bricks']}, RAM={res['ram_warm_bricks']})",
            }
        if cmd == "bookmark":
            if not arg:
                return {"ok": False, "error": "Usage: /bookmark <name>"}
            node = self.bookmark_session(arg)
            return {"ok": True, "node_id": node.node_id, "name": arg, "output": f"Bookmarked {arg} -> {node.node_id}"}
        if cmd == "diff-branch":
            toks = arg.split()
            if len(toks) != 2:
                return {"ok": False, "error": "Usage: /diff-branch <a_id> <b_id>"}
            return self.diff_branches(toks[0], toks[1])
        if cmd == "gc":
            res = self.garbage_collect()
            return {
                **res,
                "output": f"GC evicted {res['evicted_count']} unreferenced handle(s); remaining={res['remaining_handles']}",
            }
        if cmd == "mount":
            res = self.tools.read(arg, mount_to_kv=True)
            return {**res, "output": f"Mounted {res['path']} ({res['total_lines']} lines) into VRAM"}
        if cmd == "ast-mount":
            if not arg:
                return {"ok": False, "error": "Usage: /ast-mount <query> [--budget N]"}
            budget = self.compactor.vram_token_budget or 16384
            try:
                toks = shlex.split(arg)
            except ValueError:
                toks = arg.split()
            q_parts: list[str] = []
            idx = 0
            while idx < len(toks):
                if toks[idx] == "--budget" and idx + 1 < len(toks):
                    budget = int(toks[idx + 1])
                    idx += 2
                else:
                    q_parts.append(toks[idx])
                    idx += 1
            query = " ".join(q_parts).strip()
            res = self.ast_linker.sync_working_set(query, budget_tokens=budget)
            return {
                **res,
                "output": (
                    f"AST-mounted {len(res['mounted'])} brick(s) ({res['total_tokens']}t/{res['budget_tokens']}t): "
                    f"{res['mounted']} | reloaded={res['reloaded_from_ram']} yoinked={res['yoinked_to_ram']}"
                ),
            }
        if cmd == "yoink":
            res = self.yoink_brick(arg, keep_in_ram=True)
            return {**res, "output": f"Yoinked {arg} -> RAM_WARM (0 VRAM cost)"}
        if cmd == "reload-brick":
            res = self.reload_brick(arg)
            return {**res, "output": f"Reloaded {arg} from RAM_WARM -> VRAM"}
        if cmd == "reload":
            res = self.extensions.reload()
            w_res = self.watcher.reload_custom_rules()
            return {
                "ok": True,
                **res,
                "rules": w_res,
                "output": (
                    f"Reloaded {len(res['loaded'])} extension(s); tools={res['tools']}; "
                    f"cmds={res['commands']}; rules={w_res['total_rules']}"
                ),
            }
        if cmd == "compact":
            node = self.commit_turn_capsule(arg or "Manual turn compaction")
            return {"ok": True, "node_id": node.node_id, "output": f"Committed W0 capsule {node.label}: {node.turn_summary}"}
        if cmd == "compact-auto":
            budget = int(arg) if arg.isdigit() else self.compactor.vram_token_budget
            if budget is None:
                return {"ok": False, "error": "No VRAM budget configured; pass /compact-auto <tokens> or --vram-budget"}
            res = self.maybe_auto_compact(vram_token_budget=budget)
            return {
                **res,
                "output": (
                    f"Auto-compact ({res['before_tokens']}t -> {res['after_tokens']}t, budget={budget}t): "
                    f"offloaded={res['offloaded']}"
                ),
            }
        if cmd == "watch":
            toks = arg.split(None, 1)
            sub = toks[0].lower() if toks else "status"
            rest = toks[1].strip() if len(toks) > 1 else ""
            if sub in ("off", "advisory", "enforce"):
                new_mode = self.watcher.set_mode(sub)
                return {"ok": True, "mode": new_mode, "output": f"ConstitutionalWatcher mode -> {new_mode}"}
            if sub == "rules":
                rules = self.watcher.list_rules()
                lines = [f"- {r['rule_id']} ({r['source']}, compiled={r['compiled']}): {r['title']}" for r in rules]
                return {"ok": True, "rules": rules, "output": "\n".join(lines)}
            if sub == "audit":
                self.ensure_t0_anchor()
                rep = self.watcher.audit_action(
                    "bash",
                    {"command": rest},
                    t0_handle=self._t0_handle,
                    t0_text=self._t0_text,
                    workspace_handles=self._active_workspace_handles(),
                    workspace_tokens=self._active_workspace_tokens(),
                    t0_tokens=estimate_tokens(self._t0_text),
                    system_prompt=self.system_prompt,
                    compose_mode=self.compose_mode,
                    force_run=True,
                )
                self.last_watch_report = rep
                return {
                    "ok": True,
                    "report": rep.to_dict(),
                    "output": f"Watch audit passed={rep.passed} violations={len(rep.violations)} lanes={rep.lanes} reused={rep.reused_tokens}t",
                }
            rules = self.watcher.list_rules()
            return {
                "ok": True,
                "mode": self.watcher.mode,
                "rules": rules,
                "telemetry": self.bridge.telemetry(),
                "output": f"ConstitutionalWatcher mode={self.watcher.mode}, rules={len(rules)}, lanes={self.bridge.max_parallel_lanes(self.watcher.adapter)}",
            }
        if cmd in self.extensions.commands:
            out = self.extensions.commands[cmd].handler(arg)
            return {"ok": True, "command": cmd, "result": out, "output": str(out)}
        return {"ok": False, "error": f"Unknown command: /{cmd}"}
