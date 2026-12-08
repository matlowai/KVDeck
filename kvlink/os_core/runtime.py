"""Headless Pi-inspired KV-Block-Native Agent OS Runtime (`KVOSRuntime`).

Unites:
  - Any Layer-0 `KVBackendAdapter` (`HeliosAdapter` | `LlamaCppAdapter` | `TransformersKVAdapter`)
  - Immutable Slot-0 `T0` repo anchor (Engine Law #10: `primer == Slot 0`, 0 cascade)
  - Minimalist KV-native workspace tools (`read`, `write`, `edit`, `bash`)
  - Append-only JSONL `SessionTree` (`/tree`, `/fork`, `/switch`) that restores live KV state
    across branches in milliseconds via RAM-Warm `reload_bricks` / `offload_bricks`
  - Two-layer compaction (`W0` `<kv_commit>` capsules + stripped `RAM_WARM` bricks)
  - Hot-reloadable `/reload` `ExtensionManager`
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from kvlink.studio.adapters import KVBackendAdapter, MIN_THINKING_MAX_TOKENS

from .extensions import ExtensionManager
from .session_tree import SessionNode, SessionTree
from .tools import WorkspaceKVTools


class KVOSRuntime:
    """Headless, adapter-agnostic KV-block agent operating system runtime."""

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
        compose_mode: str = "naive_last",
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.adapter = adapter
        self.system_prompt = system_prompt
        self.compose_mode = compose_mode

        state_dir = self.workspace_root / ".kv_os"
        self.session_tree = SessionTree(session_path or (state_dir / "session.jsonl"))
        ext_dirs = list(extension_dirs) if extension_dirs is not None else [state_dir / "extensions"]
        self.extensions = ExtensionManager(ext_dirs)
        self.extensions.reload()

        # Live KV bus tracking (logical path -> engine handle + metadata)
        self._t0_text: str = ""
        self._t0_handle: Optional[str] = None
        self._handles: dict[str, str] = {}  # logical_id -> engine brick handle
        self._mounted: list[str] = []  # ordered logical IDs active in VRAM (excluding t0)
        self._ram_warm: set[str] = set()  # logical IDs offloaded in Host CPU RAM
        self._w0_capsules: list[dict[str, Any]] = []

        self.tools = WorkspaceKVTools(
            self.workspace_root,
            on_mount_file=self.mount_file_text,
            on_patch_file=self.patch_file_text,
        )

    # ------------------------------------------------------------------
    # Engine Law #10: Immutable Slot-0 T0 Anchor + KV Brick Lifecycle
    # ------------------------------------------------------------------

    def ensure_t0_anchor(self, force_text: Optional[str] = None) -> dict[str, Any]:
        """Build and freeze the immutable Slot-0 workspace repo anchor once per runtime."""
        if self._t0_handle is not None and force_text is None:
            return {"helios_brick_id": self._t0_handle, "cached": True}
        if force_text is not None:
            self._t0_text = force_text
        elif not self._t0_text:
            files = sorted(
                p.relative_to(self.workspace_root).as_posix()
                for p in self.workspace_root.rglob("*")
                if p.is_file() and ".git" not in p.parts and ".kv_os" not in p.parts
            )[:200]
            listing = "\n".join(f"- {f}" for f in files) or "- (empty workspace)"
            self._t0_text = (
                "# IMMUTABLE WORKSPACE T0 ANCHOR (SLOT 0)\n"
                f"Workspace: {self.workspace_root.name}\n"
                f"Files:\n{listing}\n"
            )
        info = self.adapter.extract_brick(
            "t0_anchor",
            self._t0_text,
            system_prompt=self.system_prompt,
            primer_text=None,
        )
        self._t0_handle = info["helios_brick_id"]
        return info

    def _active_engine_ids(self) -> list[str]:
        self.ensure_t0_anchor()
        ids: list[str] = [self._t0_handle] if self._t0_handle else []
        for lid in self._mounted:
            h = self._handles.get(lid)
            if h:
                ids.append(h)
        return ids

    def kv_manifest(self) -> dict[str, Any]:
        """Snapshot the lightweight live KV bus manifest (stored in SessionTree nodes)."""
        return {
            "t0_handle": self._t0_handle,
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "handles": {k: self._handles[k] for k in set(self._mounted) | self._ram_warm if k in self._handles},
            "compose_mode": self.compose_mode,
            "w0_capsules": list(self._w0_capsules),
        }

    def mount_file_text(self, rel_path: str, content: str) -> dict[str, Any]:
        """Extract/mount one file brick behind immutable T0 (Law #10) and emit extension hook."""
        self.ensure_t0_anchor()
        body = f"# FILE: {rel_path}\n{content}\n"
        info = self.adapter.extract_brick(
            rel_path,
            body,
            system_prompt=self.system_prompt,
            primer_text=self._t0_text,
        )
        self._handles[rel_path] = info["helios_brick_id"]
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        mount_res = self.adapter.mount_bus(self._active_engine_ids(), compose_mode=self.compose_mode)
        self.extensions.emit("on_brick_mount", {"path": rel_path, "info": info, "mount": mount_res})
        return {**info, "mount": mount_res}

    def patch_file_text(self, rel_path: str, content: str) -> dict[str, Any]:
        """Hot-patch ONLY `rel_path` in place (0 ms cascade on all other mounted bricks!)."""
        self.ensure_t0_anchor()
        body = f"# FILE: {rel_path}\n{content}\n"
        info = self.adapter.patch_brick(
            rel_path,
            body,
            system_prompt=self.system_prompt,
            primer_text=self._t0_text,
        )
        self._handles[rel_path] = info["helios_brick_id"]
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        mount_res = self.adapter.mount_bus(self._active_engine_ids(), compose_mode=self.compose_mode)
        self.extensions.emit("on_brick_edit", {"path": rel_path, "info": info, "mount": mount_res})
        return {**info, "mount": mount_res}

    def yoink_brick(self, rel_path: str, *, keep_in_ram: bool = True) -> dict[str, Any]:
        """Move `rel_path` out of active VRAM into Host CPU RAM (or hard-evict)."""
        if rel_path not in self._handles:
            raise KeyError(f"Brick not mounted: {rel_path!r}")
        hid = self._handles[rel_path]
        if rel_path in self._mounted:
            self._mounted.remove(rel_path)
        if keep_in_ram:
            tier_res = self.adapter.offload_bricks([hid], target="ram", strip_state=True)
            self._ram_warm.add(rel_path)
            mode = "ram_offload"
        else:
            tier_res = self.adapter.evict_brick(rel_path)
            self._handles.pop(rel_path, None)
            self._ram_warm.discard(rel_path)
            mode = "hard_evict"
        mount_res = self.adapter.mount_bus(self._active_engine_ids(), compose_mode=self.compose_mode)
        self.extensions.emit("on_brick_evict", {"path": rel_path, "mode": mode, "mount": mount_res})
        return {"ok": True, "path": rel_path, "mode": mode, "tier_res": tier_res, "mount": mount_res}

    def reload_brick(self, rel_path: str) -> dict[str, Any]:
        """DMA-reload an offloaded brick from Host CPU RAM back into VRAM (0 prefill!)."""
        if rel_path not in self._handles:
            raise KeyError(f"Brick not known (hard-evicted or never read): {rel_path!r}")
        hid = self._handles[rel_path]
        rel = self.adapter.reload_bricks([hid])
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        mount_res = self.adapter.mount_bus(self._active_engine_ids(), compose_mode=self.compose_mode)
        return {**rel, "mount": mount_res}

    # ------------------------------------------------------------------
    # Pi-Style Tree Branching (/fork, /switch) With Instant KV Restore
    # ------------------------------------------------------------------

    def fork_session(self, from_node_id: Optional[str] = None, *, label: str = "") -> SessionNode:
        """Fork the session tree at `from_node_id` (default: head) preserving the KV manifest."""
        node = self.session_tree.fork(from_node_id, label=label)
        self.extensions.emit("on_fork", {"node_id": node.node_id, "parent_id": node.parent_id, "label": node.label})
        return node

    def switch_session(self, node_id: str) -> dict[str, Any]:
        """Switch active head to `node_id` and reconcile live VRAM/RAM bricks to match its manifest!"""
        target = self.session_tree.switch_to(node_id)
        manifest = target.kv_manifest or {}
        want_mounted = list(manifest.get("mounted_bricks") or [])
        want_ram = set(manifest.get("ram_warm_bricks") or [])
        want_set = set(want_mounted)

        # Offload currently-mounted bricks that aren't mounted on the target branch
        to_offload: list[str] = []
        for lid in list(self._mounted):
            if lid not in want_set and lid in self._handles:
                to_offload.append(self._handles[lid])
                self._ram_warm.add(lid)
        if to_offload:
            self.adapter.offload_bricks(to_offload, target="ram", strip_state=True)

        # Reload (or re-read from disk if absent) bricks mounted on the target branch
        to_reload: list[str] = []
        re_extracted: list[str] = []
        for lid in want_mounted:
            if lid in self._ram_warm and lid in self._handles:
                to_reload.append(self._handles[lid])
                self._ram_warm.discard(lid)
            elif lid not in self._handles:
                full = self.workspace_root / lid
                if full.exists() and full.is_file():
                    self.mount_file_text(lid, full.read_text(encoding="utf-8", errors="replace"))
                    re_extracted.append(lid)
        if to_reload:
            self.adapter.reload_bricks(to_reload)

        self._mounted = [lid for lid in want_mounted if lid in self._handles]
        self._ram_warm.update(lid for lid in want_ram if lid in self._handles and lid not in want_set)
        self._w0_capsules = list(manifest.get("w0_capsules") or [])
        mount_res = self.adapter.mount_bus(self._active_engine_ids(), compose_mode=self.compose_mode)
        return {
            "ok": True,
            "node_id": target.node_id,
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "offloaded_count": len(to_offload),
            "reloaded_count": len(to_reload),
            "re_extracted": re_extracted,
            "mount": mount_res,
        }

    def commit_turn_capsule(self, summary: str, *, keep_facts: Optional[list[str]] = None) -> SessionNode:
        """Append a compact `W0` Micro-Compact capsule and record a `compact` node in the SessionTree."""
        cap = {
            "capsule_id": f"C{len(self._w0_capsules) + 1}",
            "summary": str(summary).strip(),
            "keep_facts": list(keep_facts or []),
            "ts": round(time.time(), 2),
        }
        self._w0_capsules.append(cap)
        node = self.session_tree.append_node(
            kind="compact",
            label=cap["capsule_id"],
            turn_summary=cap["summary"],
            kv_manifest=self.kv_manifest(),
        )
        self.extensions.emit("on_turn_commit", {"capsule": cap, "node_id": node.node_id})
        return node

    # ------------------------------------------------------------------
    # Query Tail Construction & Streaming Turn Execution
    # ------------------------------------------------------------------

    def build_live_memory_tail(self, user_prompt: str) -> str:
        """Engine Law #10: keep dynamic LIVE OS MEMORY TABLE + W0 capsules strictly in the query tail."""
        w0_lines = [f"- [{c['capsule_id']}] {c['summary']}" for c in self._w0_capsules]
        parts = [
            "### LIVE KV-OS MEMORY TABLE",
            f"VRAM_ACTIVE: {', '.join(self._mounted) if self._mounted else '(none)'}",
            f"RAM_WARM (0 VRAM cost, instant reload): {', '.join(sorted(self._ram_warm)) if self._ram_warm else '(none)'}",
        ]
        if w0_lines:
            parts.append("### W0 MICRO-COMPACT CAPSULES\n" + "\n".join(w0_lines))
        parts.append(f"### USER REQUEST\n{user_prompt}")
        return "\n".join(parts)

    def run_turn(
        self,
        user_prompt: str,
        *,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        """Execute one turn against the active KV bus and persist a new SessionTree node."""
        self.ensure_t0_anchor()
        self.extensions.emit("on_before_turn", {"prompt": user_prompt, "manifest": self.kv_manifest()})

        tail_text = self.build_live_memory_tail(user_prompt)
        msgs = [{"role": "user", "content": tail_text}]
        brick_ids = self._active_engine_ids()

        content_parts: list[str] = []
        done_ev: dict[str, Any] = {}
        stream_kwargs: dict[str, Any] = {
            "model_id": getattr(self.adapter, "default_model", ""),
            "messages": msgs,
            "tail_only": True,
            "max_tokens": max_tokens,
        }
        import inspect

        sig = inspect.signature(self.adapter.stream_completion).parameters
        if "brick_ids" in sig:
            stream_kwargs["brick_ids"] = brick_ids
            stream_kwargs["compose_mode"] = self.compose_mode
        else:
            mres = self.adapter.mount_bus(brick_ids, compose_mode=self.compose_mode)
            stream_kwargs["checkpoint_id"] = mres.get("checkpoint_id")

        for ev in self.adapter.stream_completion(**stream_kwargs):
            if ev.get("type") == "content":
                content_parts.append(str(ev.get("delta") or ""))
            elif ev.get("type") == "loop_telemetry" and ev.get("triggered"):
                self.extensions.emit("on_loop_detected", dict(ev))
            elif ev.get("type") == "done":
                done_ev = ev
            yield ev

        assistant_text = "".join(content_parts)
        node = self.session_tree.append_node(
            kind="turn",
            user_text=user_prompt,
            assistant_text=assistant_text,
            turn_summary=user_prompt[:64],
            kv_manifest=self.kv_manifest(),
        )
        self.extensions.emit("on_after_turn", {"node_id": node.node_id, "done": done_ev})
        yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        """Dispatch built-in Pi-style slash commands (`/tree`, `/fork`, `/switch`, `/bus`, `/reload`, ...) or extension commands."""
        raw = line.strip()
        if not raw.startswith("/"):
            return {"ok": False, "error": "Not a slash command"}
        parts = raw[1:].split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "tree":
            return {"ok": True, "output": self.session_tree.render_tree()}
        if cmd == "bus":
            return {"ok": True, "manifest": self.kv_manifest(), "output": json.dumps(self.kv_manifest(), indent=2)}
        if cmd == "fork":
            toks = arg.split(None, 1)
            src = toks[0] if toks and toks[0] in self.session_tree.nodes else None
            lbl = toks[1] if (src and len(toks) > 1) else (arg if not src else "")
            node = self.fork_session(src, label=lbl)
            return {"ok": True, "node_id": node.node_id, "output": f"Forked -> {node.node_id} ({node.label})"}
        if cmd == "switch":
            res = self.switch_session(arg)
            return {**res, "output": f"Switched to {res['node_id']} (VRAM={res['mounted_bricks']}, RAM={res['ram_warm_bricks']})"}
        if cmd == "mount":
            res = self.tools.read(arg, mount_to_kv=True)
            return {**res, "output": f"Mounted {res['path']} ({res['total_lines']} lines) into VRAM"}
        if cmd == "yoink":
            res = self.yoink_brick(arg, keep_in_ram=True)
            return {**res, "output": f"Yoinked {arg} -> RAM_WARM (0 VRAM cost)"}
        if cmd == "reload-brick":
            res = self.reload_brick(arg)
            return {**res, "output": f"Reloaded {arg} from RAM_WARM -> VRAM"}
        if cmd == "reload":
            res = self.extensions.reload()
            return {"ok": True, **res, "output": f"Reloaded {len(res['loaded'])} extension(s); tools={res['tools']}; cmds={res['commands']}"}
        if cmd == "compact":
            node = self.commit_turn_capsule(arg or "Manual turn compaction")
            return {"ok": True, "node_id": node.node_id, "output": f"Committed W0 capsule {node.label}: {node.turn_summary}"}
        if cmd in self.extensions.commands:
            out = self.extensions.commands[cmd].handler(arg)
            return {"ok": True, "command": cmd, "result": out, "output": str(out)}
        return {"ok": False, "error": f"Unknown command: /{cmd}"}
