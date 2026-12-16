"""Minimalist Bounded Multi-Round Agent Loop (`AgentLoop`) for `kvlink.os_core`.

Executes bounded tool-calling turns (`max_rounds=8`) over:
  - Core workspace tools: `read`, `write`, `edit`, `bash`
  - KV-native tools: `mem.search`, `ast.mount`, `kv.yoink`, `kv.reload`,
    `kv.update_memory`, `kv.commit_turn`
  - Dynamic extension tools registered via `ExtensionManager`

Every tool call passes through `on_before_tool`, and mutating tools (`write`, `edit`,
`bash`) pass through `ConstitutionalWatcher` BEFORE touching disk. Under `enforce` mode,
a constitutional veto prevents the side effect and bounces structured violation reasons
back into the next round for 1-step self-correction.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator, Mapping, Optional

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS

_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S | re.I)
_TOOL_FENCE_RE = re.compile(r"```tool_call\s*(.*?)\s*```", re.S | re.I)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract structured tool calls from `<tool_call>{...}</tool_call>` or ```tool_call blocks."""
    raw = str(text or "")
    matches = list(_TOOL_TAG_RE.finditer(raw))
    if not matches:
        matches = list(_TOOL_FENCE_RE.finditer(raw))

    calls: list[dict[str, Any]] = []
    for m in matches:
        body = m.group(1).strip()
        if not body:
            continue
        try:
            obj = json.loads(body)
        except Exception:
            continue
        if isinstance(obj, dict):
            name = str(obj.get("name") or obj.get("tool") or "").strip()
            args = obj.get("arguments")
            if args is None:
                args = obj.get("args")
            if args is None:
                args = obj.get("params")
            if args is None:
                args = {}
            if name and isinstance(args, dict):
                calls.append({"name": name, "arguments": args})
    return calls


def _clip_head_tail(text: str, *, max_chars: int = 4800, head: int = 2200, tail: int = 2400) -> str:
    """Keep both head context and tail failure tracebacks instead of chopping off the bottom."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


class AgentLoop:
    """Bounded multi-round Pi-style tool loop with KV-native tools & watcher bounce-back."""

    def __init__(self, runtime: Any, *, max_rounds: int = 16) -> None:
        self.runtime = runtime
        self.max_rounds = max(1, int(max_rounds))

    def list_tools(self) -> list[dict[str, Any]]:
        builtin = [
            {
                "name": "read",
                "description": "Mount a workspace file into live KV VRAM (with optional line snippet).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "mount_to_kv": {"type": "boolean"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "write",
                "description": "Write/overwrite a workspace file and CoW hot-patch its KV brick.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "sync_kv": {"type": "boolean"},
                    },
                    "required": ["path", "content"],
                },
            },
            {
                "name": "edit",
                "description": "Exact string-replacement edit + CoW O(1) KV brick refresh.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                        "sync_kv": {"type": "boolean"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
            {
                "name": "bash",
                "description": "Run a thread-capped workspace shell command and auto-refresh mutated bricks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    },
                    "required": ["command"],
                },
            },
            {
                "name": "mem.search",
                "description": "BM25 + hub-normalized 1-hop PPR symbol/code search across workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                        "hops": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "ast.mount",
                "description": "AST Quick-Linker: sync working set within budget (RAM reload + 1-hop callees + Law #8).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "budget_tokens": {"type": "integer"},
                        "open_tabs": {"type": "array"},
                        "top_k": {"type": "integer"},
                        "pinned": {"type": "array"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "kv.yoink",
                "description": "Offload a brick from VRAM to RAM_WARM (0 attention tokens, lossless DMA reload).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "keep_in_ram": {"type": "boolean"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "kv.reload",
                "description": "DMA-reload a RAM_WARM brick back into VRAM at 0 prefill.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "kv.update_memory",
                "description": "Apply atomic ops (`add`, `update`, `resolve`, `remove`, `compact`) to W0 board.",
                "parameters": {
                    "type": "object",
                    "properties": {"ops": {"type": "array"}},
                    "required": ["ops"],
                },
            },
            {
                "name": "kv.commit_turn",
                "description": "Commit a compact turn micro-capsule to W0 and record a SessionTree compact node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "keep_facts": {"type": "array"},
                        "ruled_out": {"type": "array"},
                        "open_questions": {"type": "array"},
                        "call_graph_links": {"type": "array"},
                    },
                    "required": ["summary"],
                },
            },
        ]
        for tool in self.runtime.extensions.tools.values():
            builtin.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
                "schema": tool.schema,
                "source": tool.source,
            })
        return builtin

    def dispatch_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        round_idx: int = 1,
    ) -> dict[str, Any]:
        """Dispatch one core, KV-native, or extension tool with `on_before_tool` gate enforcement."""
        tname = str(name or "").strip()
        args = dict(arguments or {})

        gate = self.runtime.extensions.emit_gate(
            "on_before_tool",
            {"tool": tname, "arguments": args, "round": round_idx},
        )
        if not gate.allowed:
            return {
                "ok": False,
                "vetoed": True,
                "tool": tname,
                "reasons": list(gate.reasons),
                "violations": list(gate.findings),
                "gate": gate.to_dict(),
                "instruction": "Action was vetoed before execution. Revise parameters to satisfy rules and retry.",
            }

        try:
            if tname == "read":
                res = self.runtime.tools.read(
                    str(args["path"]),
                    mount_to_kv=bool(args.get("mount_to_kv", True)),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
            elif tname == "write":
                res = self.runtime.tools.write(
                    str(args["path"]),
                    str(args["content"]),
                    sync_kv=bool(args.get("sync_kv", True)),
                )
            elif tname == "edit":
                res = self.runtime.tools.edit(
                    str(args["path"]),
                    str(args["old_text"]),
                    str(args["new_text"]),
                    sync_kv=bool(args.get("sync_kv", True)),
                )
            elif tname == "bash":
                res = self.runtime.tools.bash(
                    str(args["command"]),
                    timeout=int(args.get("timeout", 120)),
                )
            elif tname == "mem.search":
                self.runtime.ast_index.sync()
                res = self.runtime.ast_index.search(
                    str(args.get("query") or ""),
                    top_k=int(args.get("top_k", 8)),
                    hops=int(args.get("hops", 1)),
                )
            elif tname == "ast.mount":
                res = self.runtime.ast_linker.sync_working_set(
                    str(args.get("query") or ""),
                    budget_tokens=int(args.get("budget_tokens", 16384)),
                    open_tabs=list(args.get("open_tabs") or ()),
                    top_k=int(args.get("top_k", 6)),
                    pinned=list(args.get("pinned") or ()),
                )
            elif tname == "kv.yoink":
                res = self.runtime.yoink_brick(
                    str(args["path"]),
                    keep_in_ram=bool(args.get("keep_in_ram", True)),
                )
            elif tname == "kv.reload":
                res = self.runtime.reload_brick(str(args["path"]))
            elif tname == "kv.update_memory":
                ops = args.get("ops") or []
                res = self.runtime.compactor.update_memory(ops)
            elif tname == "kv.commit_turn":
                node = self.runtime.commit_turn_capsule(
                    str(args.get("summary") or args.get("turn_summary") or "Turn capsule"),
                    keep_facts=list(args.get("keep_facts") or ()),
                    ruled_out=list(args.get("ruled_out") or ()),
                    open_questions=list(args.get("open_questions") or ()),
                    call_graph_links=list(args.get("call_graph_links") or ()),
                )
                res = {"ok": True, "tool": "kv.commit_turn", "node_id": node.node_id, "label": node.label}
            elif tname in self.runtime.extensions.tools:
                ext_tool = self.runtime.extensions.tools[tname]
                out = ext_tool.handler(**args) if args else ext_tool.handler()
                res = out if isinstance(out, dict) else {"ok": True, "tool": tname, "result": out}
            else:
                return {"ok": False, "tool": tname, "error": f"Unknown tool: {tname!r}"}
        except Exception as exc:
            return {"ok": False, "tool": tname, "error": str(exc)}

        if isinstance(res, dict) and res.get("vetoed"):
            res.setdefault(
                "instruction",
                "ConstitutionalWatcher vetoed this action before disk mutation. "
                "Fix every listed violation and retry.",
            )
        return res

    def format_tool_schema_prompt(self) -> str:
        """Render concise tool & <kv_commit> protocol schemas for injection into agent prompts (BUG-06 fix)."""
        lines = [
            "### AVAILABLE KV-OS TOOLS (call via <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>)",
        ]
        for tool in self.list_tools():
            name = str(tool.get("name") or "")
            desc = str(tool.get("description") or "")
            params = tool.get("parameters") or tool.get("schema") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            req = set(params.get("required") or []) if isinstance(params, dict) else set()
            sig_parts = []
            if isinstance(props, dict):
                for pname, pspec in props.items():
                    ptype = pspec.get("type", "any") if isinstance(pspec, dict) else "any"
                    sig_parts.append(f"{pname}{'*' if pname in req else ''}: {ptype}")
            lines.append(f"- `{name}({', '.join(sig_parts)})`: {desc}")
        lines.append(
            "When finished, emit your concise final answer and optional "
            "<kv_commit>{\"upsert\": [{\"key\": \"...\", \"value\": \"...\"}], \"resolve\": []}</kv_commit> "
            "to persist verified facts in W0 working memory."
        )
        return "\n".join(lines)

    def run(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        include_tool_schemas: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream a bounded multi-round agent execution loop with tool dispatch, full round history & veto bounce-back."""
        cap_rounds = max(1, int(max_rounds if max_rounds is not None else self.max_rounds))
        schema_block = self.format_tool_schema_prompt() if include_tool_schemas else ""
        current_prompt = f"{schema_block}\n\n### USER REQUEST\n{user_prompt}" if schema_block else user_prompt
        round_history: list[str] = []
        tool_events: list[dict[str, Any]] = []
        final_text = ""
        final_node_id: Optional[str] = None
        rounds_executed = 0

        for round_idx in range(1, cap_rounds + 1):
            rounds_executed = round_idx
            yield {"type": "round_start", "round": round_idx, "max_rounds": cap_rounds}

            content_parts: list[str] = []
            for ev in self.runtime.run_turn(
                current_prompt,
                max_tokens=max_tokens,
                record_session_node=False,
            ):
                if ev.get("type") == "content":
                    content_parts.append(str(ev.get("delta") or ""))
                yield ev

            raw_reply = "".join(content_parts)
            final_text = raw_reply
            calls = parse_tool_calls(raw_reply)

            if not calls:
                cleaned_text, commit_diff = self.runtime.compactor.ingest_assistant_output(raw_reply)
                final_text = cleaned_text
                if commit_diff is not None:
                    yield {"type": "w0_commit", "diff": commit_diff}
                node = self.runtime.session_tree.append_node(
                    kind="turn",
                    user_text=user_prompt,
                    assistant_text=final_text,
                    turn_summary=user_prompt[:64],
                    tool_events=tool_events,
                    kv_manifest=self.runtime.kv_manifest(),
                )
                final_node_id = node.node_id
                self.runtime.extensions.emit(
                    "on_turn_commit",
                    {"node_id": node.node_id, "user_text": user_prompt, "assistant_text": final_text},
                )
                self.runtime.extensions.emit(
                    "on_after_turn",
                    {"node_id": node.node_id, "rounds": rounds_executed, "final_text": final_text},
                )
                yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}
                yield {
                    "type": "loop_done",
                    "ok": True,
                    "rounds": rounds_executed,
                    "max_rounds_reached": False,
                    "node_id": final_node_id,
                    "final_text": final_text,
                    "tool_events": tool_events,
                    "telemetry": self.runtime.bridge.telemetry(),
                }
                return

            observations: list[str] = []
            for call in calls:
                tname = call["name"]
                targs = call["arguments"]
                yield {"type": "tool_call", "round": round_idx, "tool": tname, "arguments": targs}
                res = self.dispatch_tool(tname, targs, round_idx=round_idx)
                tool_events.append({"round": round_idx, "tool": tname, "arguments": targs, "result": res})

                if res.get("vetoed"):
                    yield {
                        "type": "watch_veto",
                        "round": round_idx,
                        "tool": tname,
                        "reasons": list(res.get("reasons") or []),
                        "violations": list(res.get("violations") or []),
                    }
                    obs_txt = (
                        f"[CONSTITUTIONAL_VETO tool={tname}]\n"
                        f"Reasons: {json.dumps(res.get('reasons') or [], ensure_ascii=False)}\n"
                        f"Violations: {json.dumps(res.get('violations') or [], ensure_ascii=False)}\n"
                        "Disk was NOT modified. Revise your proposed action to comply with all rules and retry."
                    )
                else:
                    compact_res = {k: v for k, v in res.items() if k != "mount"}
                    obs_txt = f"[TOOL_RESULT tool={tname}]\n{_clip_head_tail(json.dumps(compact_res, ensure_ascii=False))}"

                yield {"type": "tool_result", "round": round_idx, "tool": tname, "result": res}
                observations.append(obs_txt)

            # Enforce Layer-1 VRAM budget after tool wave
            compact_res = self.runtime.maybe_auto_compact()
            if compact_res and compact_res.get("triggered"):
                yield {"type": "auto_compact", "round": round_idx, "result": compact_res}

            # Preserve multi-round tool & assistant action history across rounds (BUG-06 fix)
            reply_excerpt = raw_reply.strip()[:800]
            round_entry = (
                f"#### Round {round_idx}\n"
                + (f"Assistant action:\n{reply_excerpt}\n\n" if reply_excerpt else "")
                + "\n\n".join(observations)
            )
            round_history.append(round_entry)
            history_block = "\n\n".join(round_history[-8:])
            prefix = f"{schema_block}\n\n" if schema_block else ""
            current_prompt = (
                f"{prefix}### USER REQUEST\n{user_prompt}\n\n"
                f"### TOOL OBSERVATIONS (ROUNDS 1..{round_idx})\n{history_block}\n\n"
                "Continue solving the request using tools or provide your final answer."
            )

        # Max rounds reached — persist node cleanly
        node = self.runtime.session_tree.append_node(
            kind="turn",
            user_text=user_prompt,
            assistant_text=final_text,
            turn_summary=f"[max_rounds={cap_rounds}] {user_prompt[:48]}",
            tool_events=tool_events,
            kv_manifest=self.runtime.kv_manifest(),
        )
        final_node_id = node.node_id
        self.runtime.extensions.emit(
            "on_turn_commit",
            {"node_id": node.node_id, "user_text": user_prompt, "assistant_text": final_text, "max_rounds_reached": True},
        )
        self.runtime.extensions.emit(
            "on_after_turn",
            {"node_id": node.node_id, "rounds": rounds_executed, "final_text": final_text, "max_rounds_reached": True},
        )
        yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}
        yield {
            "type": "loop_done",
            "ok": True,
            "rounds": rounds_executed,
            "max_rounds_reached": True,
            "node_id": final_node_id,
            "final_text": final_text,
            "tool_events": tool_events,
            "telemetry": self.runtime.bridge.telemetry(),
        }

    def run_to_completion(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> dict[str, Any]:
        """Execute `run(...)` to completion and return the final `loop_done` summary plus event trace."""
        events = list(self.run(user_prompt, max_rounds=max_rounds, max_tokens=max_tokens))
        done = next((e for e in reversed(events) if e.get("type") == "loop_done"), {})
        return {**done, "events": events}
