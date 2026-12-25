"""Split-Authority MCP Bridge for KVDeck Studio (Streamable HTTP + Stdio JSON-RPC 2.0).

Implements the `comfyui-snap`-style unified single-table tool contract with strict
split authority:
  - `kvlink-kb-mcp` (READ-ONLY DEFAULT): Zero workspace mutation authority. Exposes
    Companion KB search/sections, Chrome WebMCP flag guide, 7-layer instruction stack,
    Studio read-only status, `ui://kvlink/inspector` dual HTML+plain-text card,
    Resources, and pack-skill Prompts (`prompts/list`, `prompts/get`).
  - `kvlink-workspace-mcp` (OPT-IN ONLY): Explicitly enabled via `allow_workspace=True`
    (or `--mode workspace` CLI flag). Enforces Layer-1 Guardrails (`actor="agent"`),
    universal `if_revision` optimistic concurrency, `propose` / `dry_run` preview mode,
    `Idempotency-Key` deduplication (`202 in_flight` support), and single-driver tab
    leases (`use_page` claim/release).

Run as stdio MCP server:
    python3 -P -m kvlink.studio.mcp_bridge --workspace /path/to/repo --mode kb
    python3 -P -m kvlink.studio.mcp_bridge --workspace /path/to/repo --mode workspace
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from kvlink import __version__
from kvlink.shown_name import name_meant

MCP_PROTOCOL_VERSION: str = "2025-03-26"

PACK_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "kvlink-a11y-audit",
        "description": "Audit a Studio view or skin against WCAG 2.2 AA/AAA, keyboard parity, and Screen-Reader Pass-Through.",
        "arguments": [{"name": "target", "description": "Skin or panel to audit", "required": False}],
    },
    {
        "name": "kvlink-midbus-workflow",
        "description": "Walk through zero-recompute mid-bus editing (T0 anchor | T1 cached | Hot T2 patch | RoPE shift).",
        "arguments": [{"name": "file_path", "description": "Workspace file to edit hot", "required": False}],
    },
    {
        "name": "kvlink-webmcp-setup",
        "description": "Guide the user through enabling chrome://flags/#enable-webmcp-testing and verifying native modelContext.",
        "arguments": [],
    },
    {
        "name": "kvlink-7-thought-arcs",
        "description": "Explain the 7 Thought Arcs of KVDeck Studio with grounded Companion KB citations.",
        "arguments": [],
    },
)


def check_args(schema: Mapping[str, Any], arguments: Any) -> tuple[bool, Optional[dict[str, Any]]]:
    """Self-correcting schema validator returning LLM-actionable repair hints on invalid args."""
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return False, {
            "error": "arguments must be a JSON object",
            "expected_schema": dict(schema),
            "hint": "Pass a JSON object matching inputSchema.properties.",
        }

    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    missing = [k for k in required if k not in arguments or arguments[k] in (None, "")]
    if missing:
        return False, {
            "error": f"Missing required argument(s): {', '.join(missing)}",
            "missing": missing,
            "expected_properties": list(props.keys()),
            "hint": f"Provide non-empty values for: {', '.join(missing)}.",
        }

    type_errors: list[str] = []
    for key, val in arguments.items():
        if key not in props or val is None:
            continue
        spec = props[key]
        want = spec.get("type")
        if want == "string" and not isinstance(val, str):
            type_errors.append(f"'{key}' must be string (got {type(val).__name__})")
        elif want == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            type_errors.append(f"'{key}' must be integer (got {type(val).__name__})")
        elif want == "boolean" and not isinstance(val, bool):
            type_errors.append(f"'{key}' must be boolean (got {type(val).__name__})")
        elif want == "array" and not isinstance(val, list):
            type_errors.append(f"'{key}' must be array (got {type(val).__name__})")
        if "enum" in spec and val not in spec["enum"]:
            type_errors.append(f"'{key}' must be one of {spec['enum']} (got {val!r})")

    if type_errors:
        return False, {
            "error": "; ".join(type_errors),
            "type_errors": type_errors,
            "hint": "Fix the parameter types/enums above and retry.",
        }
    return True, None


def translate_data_urls_to_mcp_content(payload: Any) -> list[dict[str, Any]]:
    """Translate dual `dataUrls` (`data:image/...;base64,...`) into MCP image content blocks."""
    blocks: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        data_urls = payload.get("dataUrls")
        clean = {k: v for k, v in payload.items() if k != "dataUrls"}
        blocks.append({"type": "text", "text": json.dumps(clean, ensure_ascii=False, indent=2)})
        if isinstance(data_urls, list):
            for u in data_urls[:6]:
                if isinstance(u, str) and u.startswith("data:") and ";base64," in u:
                    hdr, b64 = u.split(";base64,", 1)
                    mime = hdr[5:] or "image/png"
                    # Validate base64 cleanly
                    try:
                        base64.b64decode(b64, validate=True)
                    except Exception:
                        continue
                    blocks.append({"type": "image", "data": b64, "mimeType": mime})
        return blocks
    return [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]


class StudioMCPBridge:
    """Split-authority MCP dispatcher backed by `StudioKernel` + `CompanionKBIndex`."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._lock = threading.RLock()
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._in_flight_keys: set[str] = set()
        self._tab_lease: Optional[dict[str, Any]] = None

    def _kb_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "kvlink_kb_search",
                "description": "Zero-VRAM SQLite FTS5 search over KVDeck Studio Companion KB (shortcuts, WCAG 2.2 AA, Chrome WebMCP flag, 7 Thought Arcs).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query (e.g. 'webmcp', 'Alt+D', '64k floor', 'Thought Arcs')."},
                        "top_k": {"type": "integer", "description": "Maximum sections to return (1-20)."},
                    },
                    "required": ["query"],
                },
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_kb_get_section",
                "description": "Read a specific Companion KB section by slug.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "slug": {"type": "string", "description": "Section slug (e.g. '3-enabling-native-browser-webmcp')."},
                    },
                    "required": ["slug"],
                },
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_kb_webmcp_guide",
                "description": "Return the step-by-step chrome://flags/#enable-webmcp-testing setup walkthrough.",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_instruction_stack",
                "description": "Return the 7-layer scoped instruction stack + touch-following context for the current Studio state.",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_studio_status",
                "description": "Read-only summary of KVDeck Studio adapter health, bus revision, mounted brick count, and skin.",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_ui_inspector_card",
                "description": "Return dual HTML + plain-text card for ui://kvlink/inspector (accessible to both visual MCP Apps & screen-reader/CLI clients).",
                "inputSchema": {"type": "object", "properties": {}},
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": False},
            },
        ]

    def _workspace_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "kvlink_workspace_list_files",
                "description": "List workspace files filtered strictly by Layer-1 Guardrails (agent view; denied paths are invisible).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prefix": {"type": "string", "description": "Optional path prefix filter."},
                    },
                },
                "annotations": {"readOnlyHint": True, "consequentialHint": False, "untrustedContentHint": True},
            },
            {
                "name": "kvlink_workspace_mount_brick",
                "description": "Mount a guardrailed workspace file onto the GPU KV bus. Supports if_revision, propose, and dry_run.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Workspace-relative file path."},
                        "tier": {"type": "string", "enum": ["T1", "T2"], "description": "Target KV brick tier."},
                        "if_revision": {"type": "integer", "description": "Optimistic busRevision guard."},
                        "propose": {"type": "boolean", "description": "Return proposal without mutating state."},
                        "dry_run": {"type": "boolean", "description": "Preview without mutating state."},
                    },
                    "required": ["path"],
                },
                "annotations": {"readOnlyHint": False, "consequentialHint": True, "untrustedContentHint": False},
            },
            {
                "name": "kvlink_use_page",
                "description": "Claim, inspect, or release the single-driver Studio browser tab lease so concurrent MCP clients never collide.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["status", "claim", "release"]},
                        "driver_id": {"type": "string", "description": "Unique client identifier."},
                        "ttl_seconds": {"type": "integer", "description": "Lease TTL in seconds (10-600)."},
                    },
                    "required": ["action"],
                },
                "annotations": {"readOnlyHint": False, "consequentialHint": False, "untrustedContentHint": False},
            },
        ]

    def list_tools(self, *, allow_workspace: bool = False) -> list[dict[str, Any]]:
        tools = list(self._kb_tools())
        if allow_workspace:
            tools.extend(self._workspace_tools())
        return tools

    def build_inspector_card(self) -> dict[str, Any]:
        st = self.kernel.get_state(actor="agent")
        bricks = st.get("activeBricks") or []
        adapter = st.get("adapter") or {}
        bus_rev = st.get("busRevision", 1)
        total_tok = sum(int(b.get("tokens") or 0) for b in bricks)
        plain = (
            f"KVDeck Studio Inspector (busRevision={bus_rev})\n"
            f"Adapter: {adapter.get('adapter', 'unknown')} ({'LIVE' if adapter.get('live') else 'OFFLINE'})\n"
            f"Mounted Bricks: {len(bricks)} ({total_tok} tokens / 196k)\n"
            f"Skin: {st.get('skinId', 'code_ide')}\n"
        )
        rows = "".join(
            f"<li><code>{html.escape(str(b.get('file') or b.get('id')))}</code> ({html.escape(str(b.get('tier', 'T1')))} · {int(b.get('tokens') or 0)}t)</li>"
            for b in bricks[:12]
        )
        card_html = (
            "<section aria-label='KVDeck Studio Inspector Card' style='font-family:system-ui,sans-serif;padding:12px;'>"
            f"<h3>KVDeck Studio Inspector · rev {int(bus_rev)}</h3>"
            f"<p><strong>Adapter:</strong> {html.escape(str(adapter.get('adapter', 'unknown')))} "
            f"({'LIVE' if adapter.get('live') else 'OFFLINE'}) · <strong>Mounted:</strong> {len(bricks)} brick(s) ({total_tok} tok)</p>"
            f"{f'<ul>{rows}</ul>' if rows else '<p>No active KV bricks mounted.</p>'}"
            "</section>"
        )
        return {
            "ok": True,
            "uri": "ui://kvlink/inspector",
            "plain_text": plain,
            "html": card_html,
            "bus_revision": bus_rev,
            "mounted_bricks": len(bricks),
        }

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "kvlink://kb/studio_help_kb.md",
                "name": "KVDeck Studio Companion KB",
                "mimeType": "text/markdown",
                "description": "Shortcuts, WCAG 2.2 AA/AAA accessibility guide, WebMCP setup, settings provenance, and 7 Thought Arcs.",
            },
            {
                "uri": "kvlink://kb/llms.txt",
                "name": "KVDeck llms.txt",
                "mimeType": "text/plain",
                "description": "Machine-readable documentation discovery index.",
            },
            {
                "uri": "kvlink://kb/webmcp-guide",
                "name": "Chrome WebMCP Flag Setup Walkthrough",
                "mimeType": "application/json",
                "description": "Step-by-step chrome://flags/#enable-webmcp-testing setup guide.",
            },
            {
                "uri": "ui://kvlink/inspector",
                "name": "KVDeck Inspector Dual Card (HTML + Plain Text)",
                "mimeType": "text/html",
                "description": "Accessible live inspector summary card.",
            },
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        u = str(uri or "").strip()
        if u == "kvlink://kb/studio_help_kb.md":
            doc = self.kernel.docs_kb.get_full_markdown()
            return {"contents": [{"uri": u, "mimeType": "text/markdown", "text": doc["markdown"]}]}
        if u == "kvlink://kb/llms.txt":
            return {"contents": [{"uri": u, "mimeType": "text/plain", "text": self.kernel.docs_kb.get_llms_txt(full=False)}]}
        if u == "kvlink://kb/webmcp-guide":
            g = self.kernel.docs_kb.get_webmcp_guide()
            return {"contents": [{"uri": u, "mimeType": "application/json", "text": json.dumps(g, indent=2)}]}
        if u == "ui://kvlink/inspector":
            card = self.build_inspector_card()
            return {
                "contents": [
                    {"uri": u, "mimeType": "text/html", "text": card["html"]},
                    {"uri": f"{u}#plain", "mimeType": "text/plain", "text": card["plain_text"]},
                ]
            }
        raise KeyError(f"Unknown MCP resource URI: {u}")

    def get_prompt(self, name: str, arguments: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "kvlink-a11y-audit":
            target = str(args.get("target") or "KVDeck Studio")
            return {
                "description": "WCAG 2.2 AA/AAA & Screen-Reader audit workflow",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": f"Audit {target} for WCAG 2.2 AA/AAA contrast, keyboard navigation, focus traps, Screen-Reader Pass-Through (Alt+Shift+S), and Alt+D view narration using the KVDeck Companion KB.",
                        },
                    }
                ],
            }
        if name == "kvlink-midbus-workflow":
            fp = str(args.get("file_path") or "app.py")
            return {
                "description": "Mid-Bus Hot-Swap workflow",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": f"Mount {fp} as Hot T2 between cached T1 bricks so edits re-extract only {fp} while FRONT stays 0ms and BACK RoPE-shifts at 0ms prefill.",
                        },
                    }
                ],
            }
        if name == "kvlink-webmcp-setup":
            guide = self.kernel.docs_kb.get_webmcp_guide()
            return {
                "description": "Native Chrome WebMCP setup walkthrough",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": f"Walk the user through enabling {guide['flag_url']} and confirming document.modelContext / navigator.modelContext on loopback http://127.0.0.1:8765/.",
                        },
                    }
                ],
            }
        if name == "kvlink-7-thought-arcs":
            sec = self.kernel.docs_kb.get_section("5-the-7-thought-arcs-of-kvlink-studio")
            return {
                "description": "Explain the 7 Thought Arcs of KVDeck Studio",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (sec["body"] if sec else "Explain the 7 Thought Arcs of KVDeck Studio."),
                        },
                    }
                ],
            }
        raise KeyError(f"Unknown MCP prompt: {name}")

    def _handle_use_page(self, args: Mapping[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "status")
        driver = str(args.get("driver_id") or "").strip()
        ttl = max(10, min(600, int(args.get("ttl_seconds") or 120)))
        now = time.time()
        with self._lock:
            if self._tab_lease and self._tab_lease["expires_at"] <= now:
                self._tab_lease = None
            if action == "status":
                return {"ok": True, "lease": self._tab_lease}
            if action == "claim":
                if not driver:
                    raise ValueError("driver_id is required to claim a tab lease")
                if self._tab_lease and self._tab_lease["driver_id"] != driver:
                    return {
                        "ok": False,
                        "code": "TAB_LEASE_HELD",
                        "error": f"Tab lease currently held by {self._tab_lease['driver_id']}",
                        "lease": self._tab_lease,
                    }
                self._tab_lease = {"driver_id": driver, "claimed_at": round(now, 3), "expires_at": round(now + ttl, 3)}
                return {"ok": True, "lease": self._tab_lease}
            if action == "release":
                if not driver:
                    raise ValueError("driver_id is required to release a tab lease")
                if self._tab_lease and self._tab_lease["driver_id"] != driver:
                    return {
                        "ok": False,
                        "code": "NOT_LEASE_HOLDER",
                        "error": f"Only holder {self._tab_lease['driver_id']} may release lease",
                    }
                self._tab_lease = None
                return {"ok": True, "lease": None}
            raise ValueError(f"Unknown use_page action: {action!r}")

    def call_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        allow_workspace: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Execute a tool call returning `(http_status, mcp_tool_result)`."""
        all_tools = {t["name"]: t for t in self.list_tools(allow_workspace=True)}
        allowed_tools = {t["name"]: t for t in self.list_tools(allow_workspace=allow_workspace)}

        if name not in all_tools:
            return 404, {"isError": True, "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}]}

        if name not in allowed_tools:
            return 403, {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "error": f"Tool '{name}' requires opt-in kvlink-workspace-mcp authority (server is in read-only kvlink-kb-mcp mode).",
                                "code": "WORKSPACE_AUTHORITY_REQUIRED",
                            }
                        ),
                    }
                ],
            }

        spec = allowed_tools[name]
        ok, err_hint = check_args(spec["inputSchema"], arguments or {})
        if not ok:
            return 400, {"isError": True, "content": [{"type": "text", "text": json.dumps(err_hint)}]}

        args = dict(arguments or {})

        # Idempotency-Key replay / 202 in_flight guard
        idem = str(idempotency_key or "").strip() or None
        if idem:
            cache_k = f"{name}:{idem}"
            with self._lock:
                if cache_k in self._in_flight_keys:
                    return 202, {
                        "in_flight": True,
                        "idempotency_key": idem,
                        "content": [{"type": "text", "text": json.dumps({"status": "in_flight", "idempotency_key": idem})}],
                    }
                if cache_k in self._idempotency_cache:
                    cached = dict(self._idempotency_cache[cache_k])
                    cached["replayed"] = True
                    return 200, cached
                self._in_flight_keys.add(cache_k)
        else:
            cache_k = None

        try:
            payload: dict[str, Any]
            if name == "kvlink_kb_search":
                payload = self.kernel.docs_kb.search(str(args["query"]), top_k=int(args.get("top_k") or 6))
            elif name == "kvlink_kb_get_section":
                sec = self.kernel.docs_kb.get_section(str(args["slug"]))
                if not sec:
                    return 404, {"isError": True, "content": [{"type": "text", "text": json.dumps({"error": f"Section not found: {args['slug']}"})}]}
                payload = {"ok": True, "section": sec}
            elif name == "kvlink_kb_webmcp_guide":
                payload = self.kernel.docs_kb.get_webmcp_guide()
            elif name == "kvlink_instruction_stack":
                payload = self.kernel.docs_kb.build_7layer_instruction_stack(self.kernel.get_state(actor="agent"))
            elif name == "kvlink_studio_status":
                st = self.kernel.get_state(actor="agent")
                payload = {
                    "ok": True,
                    "workspace_name": st.get("workspace_name"),
                    "busRevision": st.get("busRevision"),
                    "skinId": st.get("skinId"),
                    "adapter": st.get("adapter"),
                    "mountedBricks": len(st.get("activeBricks") or []),
                }
            elif name == "kvlink_ui_inspector_card":
                payload = self.build_inspector_card()
            elif name == "kvlink_workspace_list_files":
                prefix = str(args.get("prefix") or "")
                view = self.kernel.model_view()
                files = self.kernel.list_files(prefix=prefix, actor="agent", view=view)
                note = self.kernel.said_of_left_out(self.kernel.left_out_for_models(prefix), prefix, view)
                payload = {"ok": True, "files": files, "count": len(files), **({"left_out": note} if note else {})}
            elif name == "kvlink_workspace_mount_brick":
                rel_path = name_meant(str(args["path"]).strip(), self.kernel.workspace_root)
                tier = str(args.get("tier") or "T1")
                if_rev = args.get("if_revision")
                cur_rev = int(self.kernel.bus_revision)
                if if_rev is not None and int(if_rev) != cur_rev:
                    return 409, {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": f"Revision conflict: expected busRevision={if_rev}, current={cur_rev}",
                                        "code": "REVISION_CONFLICT",
                                        "current_revision": cur_rev,
                                    }
                                ),
                            }
                        ],
                    }
                # Enforce Layer-1 Guardrails (uniform denial for invisible paths!)
                if not self.kernel.model_may_see(rel_path):
                    return 404, {
                        "isError": True,
                        "content": [{"type": "text", "text": json.dumps({"error": f"File not found: {rel_path}"})}],
                    }
                if args.get("propose") or args.get("dry_run"):
                    payload = {
                        "ok": True,
                        "proposal_only": True,
                        "dry_run": bool(args.get("dry_run")),
                        "action": "mount_file",
                        "path": rel_path,
                        "tier": tier,
                        "bus_revision": cur_rev,
                    }
                else:
                    res = self.kernel.mount_file(rel_path, tier=tier, actor="agent")
                    payload = {"ok": True, "mounted": res, "bus_revision": self.kernel.bus_revision}
            elif name == "kvlink_use_page":
                payload = self._handle_use_page(args)
            else:
                return 404, {"isError": True, "content": [{"type": "text", "text": json.dumps({"error": f"Unhandled tool: {name}"})}]}

            result = {"isError": False, "content": translate_data_urls_to_mcp_content(payload), "structuredContent": payload}
            if cache_k:
                with self._lock:
                    self._idempotency_cache[cache_k] = result
            return 200, result
        finally:
            if cache_k:
                with self._lock:
                    self._in_flight_keys.discard(cache_k)

    def handle_jsonrpc(
        self,
        req: Mapping[str, Any],
        *,
        allow_workspace: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle a single JSON-RPC 2.0 MCP request."""
        req_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        def _ok(res: Any, http_code: int = 200) -> tuple[int, dict[str, Any]]:
            return http_code, {"jsonrpc": "2.0", "id": req_id, "result": res}

        def _err(code: int, message: str, http_code: int = 200, data: Any = None) -> tuple[int, dict[str, Any]]:
            err_obj: dict[str, Any] = {"code": code, "message": message}
            if data is not None:
                err_obj["data"] = data
            return http_code, {"jsonrpc": "2.0", "id": req_id, "error": err_obj}

        if method == "initialize":
            return _ok(
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {
                        "name": "kvlink-workspace-mcp" if allow_workspace else "kvlink-kb-mcp",
                        "version": __version__,
                    },
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                }
            )
        if method == "notifications/initialized":
            return _ok({})
        if method == "ping":
            return _ok({"pong": True})
        if method == "tools/list":
            return _ok({"tools": self.list_tools(allow_workspace=allow_workspace)})
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments")
            status, res = self.call_tool(
                tname,
                targs,
                allow_workspace=allow_workspace,
                idempotency_key=idempotency_key or params.get("idempotency_key"),
            )
            return _ok(res, http_code=202 if status == 202 else 200)
        if method == "resources/list":
            return _ok({"resources": self.list_resources()})
        if method == "resources/read":
            try:
                return _ok(self.read_resource(str(params.get("uri") or "")))
            except KeyError as e:
                return _err(-32002, str(e))
        if method == "prompts/list":
            return _ok({"prompts": [dict(p) for p in PACK_PROMPTS]})
        if method == "prompts/get":
            try:
                return _ok(self.get_prompt(str(params.get("name") or ""), params.get("arguments")))
            except KeyError as e:
                return _err(-32602, str(e))
        return _err(-32601, f"Method not found: {method}")


def run_stdio_mcp_server(*, workspace: Path, allow_workspace: bool = False) -> int:
    """Stdio JSON-RPC 2.0 MCP entrypoint (`python3 -P -m kvlink.studio.mcp_bridge`)."""
    from kvlink.studio.adapters import OpenAIFallbackAdapter
    from kvlink.studio.kernel import StudioKernel

    kernel = StudioKernel(workspace_root=workspace, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:1"))
    bridge = StudioMCPBridge(kernel)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
            continue
        _, resp = bridge.handle_jsonrpc(req, allow_workspace=allow_workspace)
        if req.get("id") is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KVDeck Studio Split-Authority MCP Bridge (stdio)")
    parser.add_argument("--workspace", default=".", help="Workspace directory path")
    parser.add_argument(
        "--mode",
        choices=("kb", "workspace"),
        default="kb",
        help="'kb' = read-only kvlink-kb-mcp (default); 'workspace' = opt-in guardrailed workspace tools",
    )
    args = parser.parse_args(argv)
    return run_stdio_mcp_server(workspace=Path(args.workspace).resolve(), allow_workspace=(args.mode == "workspace"))


if __name__ == "__main__":
    raise SystemExit(main())
