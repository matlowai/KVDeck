"""Unified Tool Registry, Pi Extensions Bridge & KV-Native Progressive Discovery.

Merges all 5 Studio tool worlds into a single queryable, guardrailed registry:
  1. Core Coding Tools (`list_files`, `grep_code`, `read_file`, `edit_file`, `write_file`,
     `run_command`, `kv_w0_pin`, `kv_offload`, `spawn_subagent`, `kv.scout_blindspots`)
  2. Core KV-OS & Discovery Tools (`mem.search`, `catalog.query`, `kv.mount_subdoc`,
     `kv.apply_ids`, `kv.update_memory`, `kv.commit_turn`, `docs_kb.search`, `docs_kb.get_section`)
  3. Meta-Discovery Tools (`tools.search`, `tools.describe`, `skills.list`, `skills.load`)
  4. Pi-Style Workspace Extensions (`kvlink.os_core.extensions.ExtensionManager` from `.kv_os/extensions/*.py`)
  5. External MCP Client Tools (`mcp.<server>.<tool>`) + Active Skin WebMCP Tools

KV-Native Progressive Discovery:
  - The coding agent is told only what the project has beside its declared tools: connected MCP servers,
    extensions, and `SKILL.md`/`AGENTS.md` files. If there is nothing of the kind, nothing is said.
  - Full JSON schemas & `SKILL.md` bodies consume 0 prompt tokens until hydrated on demand into
    ephemeral `T3` KV bricks via `tools.describe(...)`; `skills.load(...)` gives the text of a skill.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink.paths import without_dot_slash
from kvlink.join_table import estimate_tokens
from kvlink.shown_name import name_behind, shown_name, with_shown_names
from kvlink.studio import connected_tools, found_files, server_keys
from kvlink.studio.cut_note import cut_at_line

try:
    from kvlink.os_core.extensions import ExtensionManager as _OsCoreExtensionManager
except Exception:  # pragma: no cover
    _OsCoreExtensionManager = None


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


_ONLY_THE_PERSON = re.compile(r"(?mi)^disable-model-invocation:\s*[\"']?(?:true|1|yes|on)\b")
SKILL_DESCRIPTION_CHARS = 1024  # as long as the format for skills allows; it says when a skill is to be used


def _parse_skill_frontmatter(text: str, fallback_name: str) -> tuple[str, str]:
    """`name` and `description` of a SKILL.md without PyYAML. A description may go over several indented lines, also behind `>` or `|`."""
    name = fallback_name
    desc = ""
    m = _FRONTMATTER_RE.match(text or "")
    if m:
        block = re.sub(r"(?mi)^(description:)[ \t]*[>|][+-]?[ \t]*$", r"\1", m.group(1))
        block = re.sub(r"(?mi)^description:.*(?:\n(?:[ \t]+\S.*|[ \t]*(?=\n[ \t]+\S)))+", lambda d: " ".join(d.group(0).split()), block)
        for line in block.splitlines():
            s = line.strip()
            if s.lower().startswith("name:"):
                v = s.split(":", 1)[1].strip().strip("\"'")
                if v:
                    name = v
            elif s.lower().startswith("description:"):
                v = s.split(":", 1)[1].strip().strip("\"'")
                if v:
                    desc = v
    if not desc:
        for line in (text or "").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and s != "---":
                desc = s
                break
    return name[:64], desc[:SKILL_DESCRIPTION_CHARS]


CORE_DISCOVERY_AND_KVOS_SPECS: list[dict[str, Any]] = [
    {
        "name": "tools.search",
        "group": "discovery",
        "summary": "Search available tools, external MCP tools, extensions, and skills by keyword.",
        "schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "tools.describe",
        "group": "discovery",
        "summary": "Hydrate full JSON parameter schemas for specific tools/MCP tools into an ephemeral T3 brick.",
        "schema": {"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"}}}, "required": ["names"]},
    },
    {
        "name": "skills.list",
        "group": "discovery",
        "summary": "List discovered workspace SKILL.md & AGENTS.md guides (names + 1-line summaries, 0 KV bloat).",
        "schema": {"type": "object", "properties": {}},
    },
    {
        "name": "skills.load",
        "group": "discovery",
        "summary": "Get the text of a skill (SKILL.md) or of a file with rules (AGENTS.md).",
        "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "mem.search",
        "group": "kvos",
        "summary": "Hybrid Exact + FTS5 BM25 + 1-hop PPR symbol/file search across workspace.",
        "schema": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}, "skip": {"type": "integer"}}, "required": ["query"]},
    },
    {
        "name": "catalog.query",
        "group": "kvos",
        "summary": "Query Studio structured SQLite catalog (bricks, residency, benchmarks, facts) via KQL or JSON plan.",
        "schema": {"type": "object", "properties": {"kql": {"type": "string"}, "table": {"type": "string"}, "limit": {"type": "integer"}}},
    },
    {
        "name": "kv.mount_subdoc",
        "group": "kvos",
        "summary": "Mount a surgical slice (slice_key, JSON key, or char range) of a large file as a subdoc KV brick.",
        "schema": {"type": "object", "properties": {"path": {"type": "string"}, "slice_key": {"type": "string"}, "query": {"type": "string"}, "json_key": {"type": "string"}, "start_char": {"type": "integer"}, "end_char": {"type": "integer"}, "tier": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "kv.update_memory",
        "group": "kvos",
        "summary": "Edit W0 Working Memory (add, update, resolve, remove, or compact verified facts / hypotheses / ruled-out paths).",
        "schema": {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["add", "update", "resolve", "remove", "compact"]},
                            "section": {"type": "string"},
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["op"],
                    },
                },
            },
            "required": ["ops"],
        },
    },
    {
        "name": "kv.apply_ids",
        "group": "kvos",
        "summary": "Apply KV bus residency actions (mount, offload, reload, evict, pin) to brick IDs or file paths.",
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["mount", "offload", "reload", "evict", "pin"]},
                "ids": {"type": "array", "items": {"type": "string"}},
                "target": {"type": "string", "enum": ["ram", "nvme"]},
            },
            "required": ["action", "ids"],
        },
    },
    {
        "name": "kv.scout_blindspots",
        "group": "scouts",
        "summary": "Launch a fast transient KV-Remix Scout over unmounted files to check for hidden contracts, invariants, or callers relevant to the current task.",
        "schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "scout_paths": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string"},
            },
        },
    },
    {
        "name": "spawn_subagent",
        "group": "subagents",
        "summary": "Delegate a bounded read-only or research coding subtask to a transient subagent sharing 1x physical VRAM bricks.",
        "schema": {
            "type": "object",
            "properties": {
                "role": {"type": "string"},
                "task": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
                "read_only": {"type": "boolean"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "docs_kb.search",
        "group": "kvos",
        "summary": "Search the KVDeck Studio Companion Knowledge Base (0 B SSD wear).",
        "schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]},
    },
]


class StudioToolRegistry:
    """Unified registry + Pi ExtensionManager + Progressive Skill/Tool Discovery for KVDeck Studio."""

    def __init__(
        self,
        kernel: Any,
        *,
        mcp_client: Any = None,
    ) -> None:
        self.kernel = kernel
        self.mcp_client = mcp_client
        self._lock = threading.RLock()
        self._skills_cache: dict[str, dict[str, Any]] = {}
        self._rules_cache: list[dict[str, Any]] = []
        self._ext_mgr = None
        if _OsCoreExtensionManager is not None:
            try:
                ext_dir = Path(kernel.workspace_root) / ".kv_os" / "extensions"
                self._ext_mgr = _OsCoreExtensionManager([ext_dir])
                if ext_dir.is_dir():
                    self._ext_mgr.reload()
            except Exception:
                self._ext_mgr = None
        self.refresh_skills_and_rules()

    # ------------------------------------------------------------------
    # Pi Extensions (`.kv_os/extensions/*.py`)
    # ------------------------------------------------------------------

    def reload_extensions(self) -> dict[str, Any]:
        if self._ext_mgr is None:
            return {"ok": False, "error": "ExtensionManager unavailable", "loaded": [], "tools": [], "commands": []}
        try:
            res = self._ext_mgr.reload()
            return {
                "ok": True,
                "loaded": list(res.get("loaded") or []),
                "errors": list(res.get("errors") or []),
                "tools": [
                    {"name": t.name, "description": t.description, "source": t.source, "schema": t.schema}
                    for t in self._ext_mgr.tools.values()
                ],
                "commands": [
                    {"name": c.name, "description": c.description, "source": c.source}
                    for c in self._ext_mgr.commands.values()
                ],
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "loaded": [], "tools": [], "commands": []}

    def list_extensions(self) -> dict[str, Any]:
        if self._ext_mgr is None:
            return {"loaded": [], "tools": [], "commands": []}
        return {
            "loaded": list(getattr(self._ext_mgr, "loaded_files", []) or []),
            "tools": [
                {"name": t.name, "description": t.description, "source": t.source, "schema": t.schema}
                for t in self._ext_mgr.tools.values()
            ],
            "commands": [
                {"name": c.name, "description": c.description, "source": c.source}
                for c in self._ext_mgr.commands.values()
            ],
        }

    def emit_extension_gate(self, event: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self._ext_mgr is None:
            return {"allowed": True, "action": "allow", "reasons": []}
        try:
            dec = self._ext_mgr.emit_gate(event, dict(payload))
            return dec.to_dict() if hasattr(dec, "to_dict") else {"allowed": True, "action": "allow", "reasons": []}
        except Exception:
            return {"allowed": True, "action": "allow", "reasons": []}

    # ------------------------------------------------------------------
    # Progressive Skills (`SKILL.md`) & Rules (`AGENTS.md` / `CLAUDE.md`)
    # ------------------------------------------------------------------

    def refresh_skills_and_rules(self) -> dict[str, Any]:
        root = Path(self.kernel.workspace_root)
        skills: dict[str, dict[str, Any]] = {}
        rules: list[dict[str, Any]] = []

        # 1. Workspace rule files (`AGENTS.md`, `CLAUDE.md`)
        for rname in ("AGENTS.md", "CLAUDE.md"):
            fp = root / rname
            if not fp.is_file():
                continue
            try:
                text, rel_posix = self.kernel.read_for_model(rname)
            except Exception:
                continue
            headings = [ln.lstrip("#").strip() for ln in text.splitlines() if ln.strip().startswith("#")][:6]
            rules.append({
                "name": rname,
                "path": rel_posix,
                "est_tokens": max(32, estimate_tokens(text)),
                "headings": headings,
                "summary": " · ".join(headings[:3]) or "Workspace standing rules",
            })

        # 2. Progressive SKILL.md discovery (`.agents/skills/*/SKILL.md`, `skills/*/SKILL.md`)
        cand_roots = [root / ".agents" / "skills", root / "skills"]
        for sroot in cand_roots:
            if not sroot.is_dir():
                continue
            try:
                children = sorted(sroot.iterdir())
            except OSError:
                continue
            for child in children:
                sm = child / "SKILL.md"
                if not sm.is_file():
                    continue
                try:
                    rel = sm.relative_to(root).as_posix()
                    text, rel_posix = self.kernel.read_for_model(rel)
                except Exception:
                    continue
                sname, sdesc = _parse_skill_frontmatter(text, child.name)
                skills[sname] = {
                    "name": sname,
                    "description": sdesc,
                    "path": rel_posix,
                    "est_tokens": max(32, estimate_tokens(text)),
                    "only_the_person_starts_it": bool(_ONLY_THE_PERSON.search((_FRONTMATTER_RE.match(text) or [""])[0])),
                }

        with self._lock:
            self._skills_cache = skills
            self._rules_cache = rules
        return {"skills": list(skills.values()), "rules": list(rules)}

    def list_skills_and_rules(self) -> dict[str, Any]:
        with self._lock:
            mounted_files = {str(b.get("file") or "") for b in (self.kernel.active_bricks or [])}
            skills = [
                {**copy.deepcopy(v), "mounted": v["path"] in mounted_files}
                for v in self._skills_cache.values()
            ]
            rules = [
                {**copy.deepcopy(r), "mounted": r["path"] in mounted_files}
                for r in self._rules_cache
            ]
        return {"skills": skills, "rules": rules}

    def _skill_meant(self, name: str) -> Optional[dict[str, Any]]:
        key = str(name or "").strip()
        self.refresh_skills_and_rules()
        with self._lock:
            key = key if key in self._skills_cache else name_behind(key)
            target = self._skills_cache.get(key)
            if target is None:
                # Match case-insensitively or against rules (AGENTS.md / CLAUDE.md)
                low = key.lower()
                for sk, sv in self._skills_cache.items():
                    if sk.lower() == low or sv["path"].lower() == low:
                        target = sv
                        break
            if target is None:
                for rv in self._rules_cache:
                    if rv["name"].lower() == key.lower() or rv["path"].lower() == key.lower():
                        target = rv
                        break
        return target

    def skill_text(self, name: str, view: Optional[Any] = None) -> dict[str, Any]:
        """The text of a skill or a rules file for a model, as `read_file` gives it: without what the person has cut out, and not if it is hidden."""
        target = self._skill_meant(name)
        if target is None:
            return {"ok": False, "tool": "skills.load", "error": f"Unknown skill or rule: {str(name)!r}", "mutated_paths": []}
        text, path = self.kernel.read_for_model(target["path"], view)
        return {"ok": True, "tool": "skills.load", "path": path, "raw_text": f"### FILE: {shown_name(path)}\n{text}", "summary": f"Read {shown_name(path)}", "mutated_paths": []}

    def load_skill_brick(self, name: str, *, tier: str = "T3") -> dict[str, Any]:
        """For the button of the page: the file is loaded like any other."""
        target = self._skill_meant(name)
        if target is None:
            return {"ok": False, "error": f"Unknown skill or rule: {str(name)!r}"}
        eff_tier = "T1" if str(tier or "T3").upper() == "T1" else "T3"
        try:
            mounted = self.kernel.mount_file(target["path"], tier=eff_tier, actor="agent")
            return {
                "ok": True,
                "name": target["name"],
                "path": target["path"],
                "tier": eff_tier,
                "tokens": target["est_tokens"],
                "brick_id": mounted.get("brick", {}).get("id") if isinstance(mounted, dict) else None,
                "raw_text": f"Mounted skill/rule '{shown_name(target['name'])}' ({shown_name(target['path'])}, ~{target['est_tokens']}t) as {eff_tier} brick.",
                "summary": f"Loaded {shown_name(target['name'])} ({eff_tier})",
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Unified Tool Catalog & KV-Native Progressive Discovery
    # ------------------------------------------------------------------

    def all_tool_entries(self, *, include_coding: bool = True) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if include_coding:
            try:
                from kvlink.studio.coding_tools import CodingToolbox
                tb = CodingToolbox(self.kernel, mode="kv_os")
                for spec in tb.tool_specs():
                    entries.append({
                        "name": spec["name"],
                        "group": "coding",
                        "source": "studio_coding",
                        "summary": str(spec.get("description") or ""),
                        "schema": copy.deepcopy(spec.get("parameters") or {}),
                        "policy": "confirm" if spec["name"] in ("write_file", "edit_file", "run_command", "undo_last_answer") else "auto",
                    })
            except Exception:
                pass

        for sp in CORE_DISCOVERY_AND_KVOS_SPECS:
            entries.append({
                "name": sp["name"],
                "group": sp["group"],
                "source": "studio_kvos",
                "summary": sp["summary"],
                "schema": copy.deepcopy(sp["schema"]),
                "policy": "auto",
            })

        # Pi extensions
        if self._ext_mgr is not None:
            for t in self._ext_mgr.tools.values():
                entries.append({
                    "name": f"ext.{t.name}",
                    "raw_name": t.name,
                    "group": "extension",
                    "source": t.source or "extension",
                    "summary": str(t.description or ""),
                    "schema": copy.deepcopy(t.schema or {"type": "object", "properties": {}}),
                    "policy": "confirm",
                })

        # External MCP client tools
        if self.mcp_client is not None:
            for mt in self.mcp_client.list_all_tools():
                entries.append({
                    "name": mt["qualified_name"],
                    "raw_name": mt["raw_name"],
                    "server_id": mt["server_id"],
                    "group": "mcp",
                    "source": f"mcp:{mt['server_id']}",
                    "summary": str(mt.get("description") or ""),  # whole: it says how the tool is to be used
                    "schema": copy.deepcopy(mt.get("input_schema") or {}),
                    "policy": mt.get("policy", "confirm"),
                })

        # Skin WebMCP UI tools
        for wname, wspec in list(getattr(self.kernel, "webmcp_tools", {}).items()):
            entries.append({
                "name": str(wname),
                "group": "webmcp",
                "source": f"skin:{wspec.get('skin_id', 'ui')}",
                "summary": str(wspec.get("description") or ""),
                "schema": copy.deepcopy(wspec.get("input_schema") or wspec.get("parameters") or {}),
                "policy": str(wspec.get("policy_tier") or "confirm"),
            })

        return entries

    def manifest_sha(self) -> str:
        names = sorted(e["name"] for e in self.all_tool_entries())
        return hashlib.sha256("|".join(names).encode("utf-8")).hexdigest()[:16]

    def chat_tool_entries(self) -> list[dict[str, Any]]:
        """Extension and connected MCP tools: what chat can run beyond the kernel's own and the skin's.

        The coding toolbox is left out (chat cannot run it), and so is the discovery directory.
        """
        return [e for e in self.all_tool_entries(include_coding=False) if e["group"] in ("extension", "mcp")]

    def can_dispatch(self, name: str) -> bool:
        """Would `dispatch_unified_tool` run this name?"""
        if name in _UNIFIED_TOOL_NAMES:
            return True
        if self._ext_mgr is not None and (name[4:] if name.startswith("ext.") else name) in self._ext_mgr.tools:
            return True
        if not name.startswith("mcp.") or self.mcp_client is None:
            return False
        return any(e["name"] == name for e in self.chat_tool_entries()) or name.count(".") > 1 and self.mcp_client.is_starting(name.split(".", 2)[1])  # then its tools are not known yet

    def build_compact_directory(self, told: str = "") -> dict[str, Any]:
        """What this project has for the coding agent beside the tools that are declared to it. Nothing: an empty text.

        `told`: what the project says to agents, which goes along as well. A skill or a file of rules that stands in there is not named again.
        A skill is read with `read_file`: after `skills.load` its text reached the model only with the next question."""
        all_tools = self.all_tool_entries()
        sk = self.list_skills_and_rules()
        mcp_servers = self.mcp_client.list_servers() if self.mcp_client is not None else []
        exts = self.list_extensions()

        full_schema_tokens = sum(
            estimate_tokens(json.dumps({"name": e["name"], "description": e["summary"], "schema": e["schema"]}))
            for e in all_tools
        ) + sum(int(s.get("est_tokens") or 0) for s in sk["skills"])

        lines: list[str] = []
        connected_mcp = [s for s in mcp_servers if s.get("connected") or s.get("state") == "dead"]  # the next call starts that one again
        if connected_mcp or exts["tools"]:
            lines.append("More tools are connected. `tools.search(query)` finds them, `tools.describe(names)` gives their arguments, then call them by name.")
        if connected_mcp:
            mcp_parts = [f"{s['id']} ({s['tool_count']} tools)" for s in connected_mcp]
            lines.append(f"- Connected MCP Servers: {', '.join(mcp_parts)}")
        elif mcp_servers:
            lines.append(f"- Configured MCP Servers (disconnected): {', '.join(s['id'] for s in mcp_servers)}")
        if exts["tools"]:
            lines.append(f"- Extensions: {', '.join(t['name'] for t in exts['tools'])}")
        skills = [(f"`{shown_name(s['name'])}` (`{shown_name(s['path'])}`)", s["description"]) for s in sk["skills"]
                  if not s["only_the_person_starts_it"] and f"(`{shown_name(s['path'])}`)" not in told]
        if skills:
            lines.append("- Skills. When the work fits one, read its file with `read_file`: " + "; ".join(f"{name}: {what}" for name, what in skills[:10])
                         + ("; and by name only: " + ", ".join(name for name, _ in skills[10:]) if len(skills) > 10 else ""))
        if rules := [r["name"] for r in sk["rules"] if f"#### {r['name']} ({r['name']})\n" not in told]:
            lines.append("- Rules for agents in this project: " + ", ".join(rules))
        if lines:
            lines.insert(0, "### ALSO IN THIS PROJECT")

        compact_text = "\n".join(lines)
        compact_tokens = estimate_tokens(compact_text)
        return {
            "directory_text": compact_text,
            "compact_tokens": compact_tokens,
            "full_schema_tokens": full_schema_tokens,
            "tokens_saved": max(0, full_schema_tokens - compact_tokens),
            "tool_count": len(all_tools),
            "mcp_server_count": len(mcp_servers),
            "mcp_connected_count": len(connected_mcp),
            "skill_count": len(sk["skills"]),
            "rule_count": len(sk["rules"]),
            "extension_tool_count": len(exts["tools"]),
            "manifest_sha": self.manifest_sha(),
        }

    def search_tools(self, query: str, *, limit: int = 12) -> dict[str, Any]:
        q_terms = [t for t in re.split(r"[^a-z0-9_.-]+", str(query or "").lower()) if t]
        all_tools = self.all_tool_entries()
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in all_tools:
            hay = f"{entry['name']} {entry['group']} {entry['source']} {entry['summary']}".lower()
            if not q_terms:
                score = 1
            else:
                score = sum(3 if t in entry["name"].lower() else (1 if t in hay else 0) for t in q_terms)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: (-x[0], x[1]["name"]))
        hits = [
            {
                "name": e["name"],
                "group": e["group"],
                "source": e["source"],
                "policy": e["policy"],
                "summary": e["summary"],
            }
            for _, e in scored[: max(1, int(limit))]
        ]
        return {
            "ok": True,
            "query": query,
            "hits": hits,
            "total": len(scored),
            "raw_text": ("\n".join(f"- {h['name']} [{h['group']}/{h['policy']}]: {h['summary']}" for h in hits) or "No matching tools.")
            + (f"\n({len(scored) - len(hits)} more tools match. Ask for them with a higher `limit`.)" if len(scored) > len(hits) else ""),
            "summary": f"{len(scored)} matching tool(s)" + (f", {len(hits)} shown" if len(scored) > len(hits) else ""),
        }

    def describe_tools(self, names: Sequence[str], *, mount_t3: bool = True) -> dict[str, Any]:
        wanted = {str(n or "").strip() for n in (names or []) if str(n or "").strip()}
        if not wanted:
            return {"ok": False, "error": "names list is required"}
        by_name = {e["name"]: e for e in self.all_tool_entries()}
        found: list[dict[str, Any]] = []
        missing: list[str] = []
        for n in sorted(wanted):
            if n in by_name:
                found.append(by_name[n])
            else:
                missing.append(n)
        schema_doc = json.dumps(
            [{"name": f["name"], "policy": f["policy"], "description": f["summary"], "schema": f["schema"]} for f in found],
            indent=2,
            ensure_ascii=False,
        )
        brick_id = None
        if mount_t3 and found and hasattr(self.kernel, "mount_ephemeral_t3"):
            try:
                brick_id = f"t3_tools_{_short_hash(','.join(f['name'] for f in found))}"
                self.kernel.mount_ephemeral_t3(
                    brick_id=brick_id,
                    title=f"Tool Schemas ({len(found)})",
                    content=f"### HYDRATED TOOL SCHEMAS (T3 · On-Demand)\n```json\n{schema_doc}\n```\n",
                    ttl_turns=3,
                )
            except Exception:
                brick_id = None
        return {
            "ok": bool(found),
            "found": [f["name"] for f in found],
            "missing": missing,
            "t3_brick_id": brick_id,
            "schemas": found,
            "raw_text": cut_at_line(schema_doc, 12_000, of="these schemas"),
            "summary": f"Hydrated {len(found)} tool schema(s)" + (f" into {brick_id}" if brick_id else ""),
        }

    def dispatch_unified_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        actor: str = "agent",
        view: Optional[Any] = None,
        box: Optional[Any] = None,
    ) -> Optional[dict[str, Any]]:
        """Dispatch discovery, KV-OS, extension, or external MCP tools cleanly (returns None if core coding tool).

        `view`: that of the conversation the model works for (`kernel.model_view`). `box`: the tools of the coding agent's run that calls.
        """
        tname = str(name or "").strip()
        args = dict(arguments or {})
        if view is None and actor == "agent":
            view = self.kernel.model_view()

        if tname == "tools.search":
            return self.search_tools(str(args.get("query") or ""), limit=int(args.get("limit") or 12))
        if tname == "tools.describe":
            raw_names = args.get("names")
            if isinstance(raw_names, str):
                raw_names = [x.strip() for x in raw_names.split(",") if x.strip()]
            return self.describe_tools(list(raw_names or []))
        if tname == "skills.list":
            sk = self.list_skills_and_rules()
            lines = [f"- skill `{shown_name(s['name'])}` ({s['est_tokens']}t): {s['description']}" for s in sk["skills"]]
            lines += [f"- rule `{r['name']}` ({r['est_tokens']}t): {r['summary']}" for r in sk["rules"]]
            return {
                "ok": True,
                **sk,
                "raw_text": "\n".join(lines) or "No workspace skills/rules discovered.",
                "summary": f"{len(sk['skills'])} skills, {len(sk['rules'])} rules",
            }
        if tname == "skills.load":
            return self.skill_text(str(args.get("name") or ""), view)
        if tname == "mem.search":
            eff_view = self.kernel.resolve_view(view, actor=actor)
            res = self.kernel.mem_search_query(str(args.get("query") or ""), top_k=int(args.get("top_k") or 8), skip=int(args.get("skip") or 0), view=eff_view)
            hits = res.get("hits") or []
            txt = "\n".join(f"- {shown_name(h.get('path'))} (L{h.get('line_start')}-{h.get('line_end')}, score={h.get('score')})" + (f" {h['at']}" if h.get("at") else "") for h in hits)
            txt = "\n".join(x for x in (txt or "No hits.", found_files.how_many(res).get("not_shown"), res.get("note")) if x)
            return {"ok": True, "tool": "mem.search", "hits": hits, "raw_text": txt, "summary": f"{len(hits)} mem.search hit(s)", "mutated_paths": []}
        if tname == "catalog.query":
            eff_view = self.kernel.resolve_view(view, actor=actor)
            if args.get("kql"):
                res = self.kernel.query_catalog(kql=str(args["kql"]), view=eff_view)
            else:
                res = self.kernel.query_catalog(
                    plan={"from": str(args.get("from") or args.get("table") or "bricks"), "limit": int(args.get("limit") or 20)},
                    view=eff_view,
                )
            return {"ok": bool(res.get("ok", True)), "tool": "catalog.query", "raw_text": cut_at_line(json.dumps(with_shown_names(res), ensure_ascii=False), 8000, of="this result"), "summary": f"Catalog rows: {res.get('total', 0)}", "mutated_paths": []}
        if tname == "kv.mount_subdoc":
            skey = args.get("slice_key") or args.get("json_key") or args.get("query")
            res = self.kernel.mount_subdoc(
                str(args.get("path") or ""),
                slice_key=str(skey) if skey else None,
                start_char=int(args["start_char"]) if args.get("start_char") is not None else None,
                end_char=int(args["end_char"]) if args.get("end_char") is not None else None,
                tier=str(args.get("tier") or "T3"),
                actor=actor,
                view=view,
            )
            return {"ok": True, "tool": "kv.mount_subdoc", "raw_text": cut_at_line(json.dumps(with_shown_names(res), ensure_ascii=False), 4000, of="this result"), "summary": f"Mounted subdoc from {shown_name(args.get('path'))}", "mutated_paths": []}
        if tname == "kv.update_memory":
            raw_ops = args.get("ops")
            if not isinstance(raw_ops, list) or not raw_ops:
                return {"ok": False, "tool": "kv.update_memory", "error": "ops must be a non-empty list", "mutated_paths": []}
            diff = self.kernel.update_working_memory(raw_ops, actor=actor)
            if not diff.get("ok"):
                return {"ok": False, "tool": "kv.update_memory", "error": diff["error"], "mutated_paths": []}
            return {"ok": True, "tool": "kv.update_memory", "diff": diff, "raw_text": " ".join([f"W0 updated to rev {diff.get('revision', 0)} ({diff.get('tokens', 0)}t)", *(["Not noted:", "; ".join(diff["not_done"])] if diff.get("not_done") else [])]), "summary": f"W0 rev {diff.get('revision', 0)}", "mutated_paths": []}
        if tname == "kv.apply_ids":
            action = str(args.get("action") or "").strip().lower()
            raw_ids = [without_dot_slash(str(x).strip()) for x in (args.get("ids") or []) if str(x).strip()]
            # Resolve file paths to active/vault brick IDs so models can pass either path or brick ID!
            by_file: dict[str, str] = {}
            for b in list(getattr(self.kernel, "active_bricks", ()) or ()):
                if b.get("file") and b.get("id"):
                    by_file[without_dot_slash(str(b["file"]))] = str(b["id"])
            for vb in list((getattr(self.kernel, "vault_bricks", {}) or {}).values()):
                if vb.get("file") and vb.get("id"):
                    by_file.setdefault(without_dot_slash(str(vb["file"])), str(vb["id"]))
            ids = [by_file.get(rid, rid) for rid in raw_ids]
            res = self.kernel.apply_ids(
                action=action,
                ids=ids,
                target=str(args.get("target") or "ram"),
                actor=actor,
            )
            return {"ok": bool(res.get("ok", True)), "tool": "kv.apply_ids", "result": res, "raw_text": cut_at_line(json.dumps(with_shown_names(res), ensure_ascii=False), 4000, of="this result"), "summary": f"kv.apply_ids({action}) on {len(ids)} id(s)", "mutated_paths": []}
        if tname == "docs_kb.search":
            kb = getattr(self.kernel, "docs_kb", None)
            if kb is not None and hasattr(kb, "search"):
                sr = kb.search(str(args.get("query") or ""), top_k=int(args.get("limit") or 6))
                hits = sr.get("hits") if isinstance(sr, Mapping) else (sr if isinstance(sr, list) else [])
            else:
                hits = []
            txt = "\n".join(f"- [{h.get('id')}] {h.get('heading') or h.get('title', '')}: {h.get('snippet', '')}" for h in (hits or []))
            return {"ok": True, "tool": "docs_kb.search", "hits": list(hits or []), "raw_text": txt or "No KB matches.", "summary": f"{len(hits or [])} KB hit(s)", "mutated_paths": []}
        if tname == "kv.scout_blindspots":
            return self.kernel.run_blindspot_scout(
                task=str(args.get("task") or ""),
                scout_paths=list(args.get("scout_paths") or []),
                query=str(args.get("query") or ""),
                actor=actor,
                view=view,
            )
        if tname == "spawn_subagent":
            return self.kernel.run_transient_subagent(
                role=str(args.get("role") or "Codebase Scout"),
                task=str(args.get("task") or ""),
                paths=list(args.get("paths") or []),
                read_only=bool(args.get("read_only", True)),
                actor=actor,
                view=view,
            )

        # Pi extension tool (`ext.<name>` or raw name)
        if self._ext_mgr is not None:
            raw_ext = tname[4:] if tname.startswith("ext.") else tname
            if raw_ext in self._ext_mgr.tools:
                gate = self.emit_extension_gate("on_before_tool", {"tool": raw_ext, "arguments": args})
                if not gate.get("allowed", True):
                    return {"ok": False, "tool": tname, "denied": True, "error": "; ".join(gate.get("reasons") or ["Vetoed by extension"])}
                try:
                    out = self._ext_mgr.tools[raw_ext].handler(**args)
                    raw_txt = server_keys.of_studio(self.kernel).out_of(out if isinstance(out, str) else json.dumps(out, ensure_ascii=False))
                    return {"ok": True, "tool": tname, "raw_text": cut_at_line(raw_txt, 12_000, of="this result"), "summary": raw_txt[:200], "mutated_paths": []}
                except Exception as exc:
                    return {"ok": False, "tool": tname, "error": str(exc), "mutated_paths": []}

        # External MCP tool (`mcp.<server_id>.<tool_name>`)
        if tname.startswith("mcp.") and self.mcp_client is not None:
            if tname.count(".") > 1:
                return connected_tools.use(self.kernel, self.mcp_client, tname, args, actor=actor, view=view, box=box)

        return None


_UNIFIED_TOOL_NAMES = frozenset(
    [sp["name"] for sp in CORE_DISCOVERY_AND_KVOS_SPECS] + ["docs_kb.search", "kv.scout_blindspots", "spawn_subagent"]
)


def _short_hash(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:8]
