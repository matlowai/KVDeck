"""Standalone MCP JSON-RPC 2.0 Stdio Server for KVDeck Agentic Memory Gateway.

Exposes the 9 Seam 1 + Seam 2 + `.kvcore` production tools backed directly by
`StudioKernel` with a kernel of its own on a folder.
To let an agent use the Studio that is open, use `kvdeck mcp` (`mcp_connector.py`) instead. The nine tools:
  1. `kvdeck_classify_and_route(text_or_path, query)`
  2. `kvdeck_check_cow_edit(brick_id, old_source, new_source, lang)`
  3. `kvdeck_check_context_reset(current_tokens, window_tokens, l3_ledger)`
  4. `kvdeck_harvest_subagent_delta(parent_l3, subagent_transcript)`
  5. `kvdeck_telemetry_summary()`
  6. `kvdeck_core_save(core_id, tag, soul_preset, save_dir)`
  7. `kvdeck_core_load(bundle_dir)`
  8. `kvdeck_core_fork(src_bundle_dir, new_core_id, soul_preset_override, save_dir)`
  9. `kvdeck_core_diff(bundle_dir_a, bundle_dir_b)`

Run via stdio:
    python3 -P -m kvlink.studio.mcp_server --workspace /path/to/KVLink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, TextIO

from kvlink.studio.kernel import StudioKernel

MCP_PROTOCOL_VERSION: str = "2025-03-26"
MCP_SERVER_NAME: str = "kvdeck-memory-gateway"
MCP_SERVER_VERSION: str = "2.0.0"


TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "kvdeck_classify_and_route",
        "description": (
            "100% blind Auto-Router v2 ingest classification (>786k Super-Scout Hive K=8 JEPA-GDN-Ortho, "
            "compact json_player K=1 unsplit, multi-turn K=4 overlap, exemplar K=4, or L3 + Dual-Channel "
            "with prose-safe Ch1 IDF guard) + live HippocampalIndex query routing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text_or_path": {
                    "type": "string",
                    "description": "Raw document text OR a relative/absolute path inside the active workspace.",
                },
                "query": {
                    "type": "string",
                    "description": "Optional query string to route via Dual-Channel (L1 Symbol-IDF + L1.5 SIGReg).",
                },
                "est_tokens": {
                    "type": "integer",
                    "description": "Optional precomputed token count (estimated automatically if omitted).",
                },
                "compose_mode": {
                    "type": "string",
                    "description": "Optional explicit compose_mode override (default: Auto K-regime law).",
                },
                "max_k": {
                    "type": "integer",
                    "description": "Maximum bricks to mount in Dual-Channel mode (default 1).",
                },
            },
            "required": ["text_or_path"],
        },
        "annotations": {"readOnlyHint": True, "consequentialHint": False},
    },
    {
        "name": "kvdeck_check_cow_edit",
        "description": (
            "Deterministic AST-CoW cosmetic-vs-semantic edit gate (`canonical_ast_hash`). "
            "Skips KV brick invalidation on cosmetic edits (comments/whitespace/docstrings/local renames) "
            "and performs single-brick CoW methylation on semantic edits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "brick_id": {
                    "type": "string",
                    "description": "Target brick ID associated with the edited source file.",
                },
                "old_source": {
                    "type": "string",
                    "description": "Source code before the edit.",
                },
                "new_source": {
                    "type": "string",
                    "description": "Source code after the edit.",
                },
                "lang": {
                    "type": "string",
                    "description": "Programming language (default: 'python').",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional workspace-relative file path bound to the brick.",
                },
                "skip_cosmetic": {
                    "type": "boolean",
                    "description": "Override whether cosmetic edits skip invalidation (default: config value).",
                },
            },
            "required": ["brick_id", "old_source", "new_source"],
        },
        "annotations": {"readOnlyHint": False, "consequentialHint": False},
    },
    {
        "name": "kvdeck_check_context_reset",
        "description": (
            "75%-fill Context Watchdog & Residual Delta-Harvesting trigger. When fill >= threshold, "
            "returns Chronological State-Transition Ledger Wrap (`L3_chrono_ledger`) and Contrastive "
            "Residual Delta-Harvesting (`Δ_goodies`) prompts + 256k-enforced request payloads."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "current_tokens": {
                    "type": "integer",
                    "description": "Current active context tokens.",
                },
                "window_tokens": {
                    "type": "integer",
                    "description": "Total context window capacity in tokens.",
                },
                "l3_ledger": {
                    "type": "string",
                    "description": "Existing L3 base ledger text to audit with Contrastive Residual Delta-Harvesting.",
                },
                "episode_label": {
                    "type": "string",
                    "description": "Optional label for the active episode.",
                },
                "fill_threshold": {
                    "type": "number",
                    "description": "Optional override fill ratio threshold (default 0.75).",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Output token allowance for generated payloads (default 262144; hard floor >= 65536).",
                },
            },
            "required": ["current_tokens", "window_tokens"],
        },
        "annotations": {"readOnlyHint": True, "consequentialHint": False},
    },
    {
        "name": "kvdeck_harvest_subagent_delta",
        "description": (
            "Subagent-Close Delta Harvester: builds a 256k-compliant contrastive delta-harvesting "
            "prompt & request payload extracting ONLY net-new worker discoveries absent from parent L3."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "parent_l3": {
                    "type": "string",
                    "description": "Parent agent's current L3 memory ledger.",
                },
                "subagent_transcript": {
                    "type": "string",
                    "description": "Closing subagent findings or trace summary to harvest.",
                },
                "subagent_role": {
                    "type": "string",
                    "description": "Optional role label of the closing subagent (default 'worker').",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Output token allowance (default 262144; hard floor >= 65536).",
                },
            },
            "required": ["parent_l3", "subagent_transcript"],
        },
        "annotations": {"readOnlyHint": True, "consequentialHint": False},
    },
    {
        "name": "kvdeck_telemetry_summary",
        "description": (
            "Return Seam 3 zero-trace operational telemetry summary (routing branches, channel distribution, "
            "IDF/SIGReg margins, AST-CoW skip rates, prefill savings, context reset triggers)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_recent": {
                    "type": "boolean",
                    "description": "Include recent operational telemetry events (strictly zero-trace).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum recent events to include when include_recent=true (default 20).",
                },
            },
        },
        "annotations": {"readOnlyHint": True, "consequentialHint": False},
    },
    {
        "name": "kvdeck_core_save",
        "description": (
            "Sync active StudioKernel state into its 4-layer `.kvcore/` Memory Core and atomically "
            "save a SHA-256 verified checkpoint bundle."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "core_id": {
                    "type": "string",
                    "description": "Memory Core identifier (creates or updates the active core ID).",
                },
                "tag": {
                    "type": "string",
                    "description": "Optional checkpoint tag (e.g. 'step_10', 'pre_refactor').",
                },
                "soul_preset": {
                    "type": "string",
                    "description": (
                        "Optional starter Soul preset ('strict_systems_engineer', "
                        "'exploratory_architect', or 'minimal_control')."
                    ),
                },
                "save_dir": {
                    "type": "string",
                    "description": "Optional directory root where the `.kvcore/` bundle is saved.",
                },
            },
        },
        "annotations": {"readOnlyHint": False, "consequentialHint": False},
    },
    {
        "name": "kvdeck_core_load",
        "description": (
            "Load and SHA-256 verify a `.kvcore/` Memory Core bundle and attach its Soul overrides, "
            "episodic history, world mounts, and reflexes onto the active StudioKernel."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_dir": {
                    "type": "string",
                    "description": "Absolute or relative path to the `.kvcore/` checkpoint directory.",
                },
                "apply_overrides": {
                    "type": "boolean",
                    "description": "Whether to apply Soul router overrides onto the kernel (default true).",
                },
            },
            "required": ["bundle_dir"],
        },
        "annotations": {"readOnlyHint": False, "consequentialHint": False},
    },
    {
        "name": "kvdeck_core_fork",
        "description": (
            "Fork a `.kvcore/` Memory Core checkpoint with Git-like `parent_sha256` ancestry, "
            "deep-copied mutable layers, and optional Soul preset override."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "src_bundle_dir": {
                    "type": "string",
                    "description": "Path to the source `.kvcore/` bundle (defaults to active kernel core if omitted).",
                },
                "new_core_id": {
                    "type": "string",
                    "description": "Identifier for the newly forked Memory Core.",
                },
                "soul_preset_override": {
                    "type": "string",
                    "description": "Optional Soul preset to swap onto the fork while preserving history/world/reflexes.",
                },
                "save_dir": {
                    "type": "string",
                    "description": "Optional directory root where the forked `.kvcore/` bundle is saved.",
                },
                "tag": {
                    "type": "string",
                    "description": "Optional checkpoint tag for the forked bundle.",
                },
            },
            "required": ["new_core_id"],
        },
        "annotations": {"readOnlyHint": False, "consequentialHint": False},
    },
    {
        "name": "kvdeck_core_diff",
        "description": (
            "Verify and quantitatively diff two `.kvcore/` bundles across all 4 layers (SHA diff, "
            "invariant/dead-end Jaccard overlap, routing/Hebbian divergence, and convergence score 0..1)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_dir_a": {
                    "type": "string",
                    "description": "Path to the first `.kvcore/` bundle.",
                },
                "bundle_dir_b": {
                    "type": "string",
                    "description": "Path to the second `.kvcore/` bundle.",
                },
            },
            "required": ["bundle_dir_a", "bundle_dir_b"],
        },
        "annotations": {"readOnlyHint": True, "consequentialHint": False},
    },
)

TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_DEFINITIONS}


class KVDeckMemoryMCPServer:
    """Lightweight MCP JSON-RPC 2.0 dispatcher sharing live `StudioKernel` state."""

    def __init__(self, kernel: StudioKernel, *, actor: str = "agent") -> None:
        self.kernel = kernel
        self.actor = str(actor or "agent")

    def _place_for_cores(self, wanted: Any) -> str:
        """Agents save cores in the state folder of Studio or in the project, where they write files anyway. Nowhere else."""
        home = (Path(self.kernel.state_dir) / "cores").resolve()
        place = (home / str(wanted or "")).resolve()
        if place.is_relative_to(home):
            return str(place)
        root = self.kernel.workspace_root.resolve()
        mode = self.kernel.guardrails.evaluate_path_mode(place.relative_to(root).as_posix())[0] if place.is_relative_to(root) and place != root else "deny"
        if mode == "deny" or self.kernel.guardrails.is_locked_path(place.relative_to(root).as_posix()):
            raise ValueError(f"An agent can save cores only in {home} or in what it may see of the project. Leave save_dir out, or name a folder there.")
        return str(place)

    @staticmethod
    def _ok_response(req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err_response(req_id: Any, code: int, message: str, data: Optional[Any] = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def list_tools(self) -> list[dict[str, Any]]:
        return [dict(t) for t in TOOL_DEFINITIONS]

    def call_tool(self, name: str, arguments: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        args = dict(arguments or {})
        tool_name = str(name or "").strip()
        if tool_name not in TOOL_BY_NAME:
            raise KeyError(f"Unknown tool: {tool_name!r}")

        if tool_name == "kvdeck_classify_and_route":
            if "text_or_path" not in args:
                raise ValueError("Missing required argument: 'text_or_path'")
            return self.kernel.auto_route_document(
                str(args["text_or_path"]),
                query=str(args["query"]) if args.get("query") is not None else None,
                est_tokens=int(args["est_tokens"]) if args.get("est_tokens") is not None else None,
                requested_compose_mode=(
                    str(args["compose_mode"]) if args.get("compose_mode") is not None else None
                ),
                max_k=int(args.get("max_k", 1) or 1),
                actor=self.actor,
            )

        if tool_name == "kvdeck_check_cow_edit":
            for req in ("brick_id", "old_source", "new_source"):
                if req not in args or args[req] is None:
                    raise ValueError(f"Missing required argument: {req!r}")
            raw_skip = args.get("skip_cosmetic")
            return self.kernel.check_cow_file_edit(
                file_path=str(args.get("file_path") or ""),
                new_source=str(args["new_source"]),
                brick_id=str(args["brick_id"]),
                old_source=str(args["old_source"]),
                lang=str(args.get("lang") or "python"),
                skip_cosmetic=bool(raw_skip) if raw_skip is not None else None,
            )

        if tool_name == "kvdeck_check_context_reset":
            for req in ("current_tokens", "window_tokens"):
                if req not in args or args[req] is None:
                    raise ValueError(f"Missing required argument: {req!r}")
            return self.kernel.check_context_lifecycle_reset(
                int(args["current_tokens"]),
                int(args["window_tokens"]),
                l3_ledger=str(args.get("l3_ledger") or ""),
                episode_label=str(args.get("episode_label") or "active_session"),
                fill_threshold=float(args["fill_threshold"]) if args.get("fill_threshold") is not None else None,
                max_tokens=int(args["max_tokens"]) if args.get("max_tokens") is not None else None,
            )

        if tool_name == "kvdeck_harvest_subagent_delta":
            for req in ("parent_l3", "subagent_transcript"):
                if req not in args or args[req] is None:
                    raise ValueError(f"Missing required argument: {req!r}")
            return self.kernel.harvest_subagent_delta(
                str(args["parent_l3"]),
                str(args["subagent_transcript"]),
                subagent_role=str(args.get("subagent_role") or "worker"),
                max_tokens=int(args["max_tokens"]) if args.get("max_tokens") is not None else None,
            )

        if tool_name == "kvdeck_telemetry_summary":
            return self.kernel.get_agent_telemetry_summary(
                include_recent=bool(args.get("include_recent", False)),
                limit=int(args.get("limit", 20) or 20),
            )

        if tool_name in ("kvdeck_core_save", "kvdeck_core_fork") and self.actor != "human":
            args = {**args, "save_dir": self._place_for_cores(args.get("save_dir"))}

        if tool_name == "kvdeck_core_save":
            return self.kernel.save_memory_core(
                core_id=str(args["core_id"]) if args.get("core_id") is not None else None,
                tag=str(args["tag"]) if args.get("tag") is not None else None,
                soul_preset=str(args["soul_preset"]) if args.get("soul_preset") is not None else None,
                save_dir=str(args["save_dir"]) if args.get("save_dir") is not None else None,
            )

        if tool_name == "kvdeck_core_load":
            if "bundle_dir" not in args or not str(args["bundle_dir"] or "").strip():
                raise ValueError("Missing required argument: 'bundle_dir'")
            return self.kernel.load_memory_core(
                str(args["bundle_dir"]),
                apply_overrides=bool(args.get("apply_overrides", True)),
            )

        if tool_name == "kvdeck_core_fork":
            if "new_core_id" not in args or not str(args["new_core_id"] or "").strip():
                raise ValueError("Missing required argument: 'new_core_id'")
            return self.kernel.fork_memory_core(
                src_bundle_dir=str(args["src_bundle_dir"]) if args.get("src_bundle_dir") is not None else None,
                new_core_id=str(args["new_core_id"]),
                soul_preset_override=(
                    str(args["soul_preset_override"]) if args.get("soul_preset_override") is not None else None
                ),
                save_dir=str(args["save_dir"]) if args.get("save_dir") is not None else None,
                tag=str(args["tag"]) if args.get("tag") is not None else None,
            )

        if tool_name == "kvdeck_core_diff":
            for req in ("bundle_dir_a", "bundle_dir_b"):
                if req not in args or not str(args[req] or "").strip():
                    raise ValueError(f"Missing required argument: {req!r}")
            return self.kernel.diff_memory_cores(
                str(args["bundle_dir_a"]),
                str(args["bundle_dir_b"]),
            )

        raise KeyError(f"Unhandled tool: {tool_name!r}")

    def handle_message(self, msg: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request/notification dict and return a response dict (or None)."""
        if not isinstance(msg, Mapping):
            return self._err_response(None, -32600, "Invalid Request: expected JSON object")

        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        is_notification = ("id" not in msg) or method.startswith("notifications/")

        if method == "initialize":
            return self._ok_response(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                },
            )

        if method in ("notifications/initialized", "initialized"):
            return None if is_notification else self._ok_response(req_id, {})

        if method == "ping":
            return self._ok_response(req_id, {})

        if method == "tools/list":
            return self._ok_response(req_id, {"tools": self.list_tools()})

        if method == "tools/call":
            tool_name = str(params.get("name") or "").strip()
            arguments = params.get("arguments")
            if arguments is not None and not isinstance(arguments, Mapping):
                return self._err_response(req_id, -32602, "Invalid params: 'arguments' must be an object")
            try:
                payload = self.call_tool(tool_name, arguments)
                return self._ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            except KeyError as exc:
                return self._err_response(req_id, -32602, str(exc))
            except (ValueError, TypeError, FileNotFoundError) as exc:
                err_payload = {"ok": False, "error": str(exc)}
                return self._ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "structuredContent": err_payload,
                        "isError": True,
                    },
                )
            except Exception as exc:
                return self._err_response(req_id, -32603, f"Internal error: {exc}")

        if is_notification:
            return None
        return self._err_response(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        in_stream: Optional[TextIO] = None,
        out_stream: Optional[TextIO] = None,
    ) -> None:
        """Run newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = self._err_response(None, -32700, f"Parse error: {exc}")
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                writer.write(json.dumps(resp, ensure_ascii=False) + "\n")
                writer.flush()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="KVDeck Production Agentic Memory Gateway MCP JSON-RPC 2.0 stdio server."
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=".",
        help="Workspace directory root (default: current working directory).",
    )
    parser.add_argument(
        "--actor",
        type=str,
        default="agent",
        choices=("agent", "human"),
        help="Guardrails principal actor for workspace path reads (default: agent).",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Disable external state persistence (ephemeral in-memory telemetry & index).",
    )
    args = parser.parse_args(argv)
    ws = Path(args.workspace).resolve()
    kernel = StudioKernel(workspace_root=ws, auto_persist=(not args.no_persist))
    server = KVDeckMemoryMCPServer(kernel, actor=args.actor)
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KVDeckMemoryMCPServer",
    "MCP_PROTOCOL_VERSION",
    "MCP_SERVER_NAME",
    "MCP_SERVER_VERSION",
    "TOOL_BY_NAME",
    "TOOL_DEFINITIONS",
    "main",
]
