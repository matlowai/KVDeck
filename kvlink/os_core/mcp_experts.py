"""Progressive-Disclosure MCP Tool Experts (`MCPToolExpertRegistry`) for `kvlink.os_core`.

Never bloats the frozen `T0` prefix cache with 50+ raw MCP tool schemas!
Implements a strict 3-tier Progressive-Disclosure MCP architecture:
  - Tier 0 (Frozen `T0` Tool Surface — ~120 tokens regardless of 5 or 500 MCP tools):
      Exposes ONLY TWO lean meta-tools:
        1. `mcp_discover(query, domain=None, top_k=4)`
        2. `mcp_call(server, tool, arguments)`
  - Tier 1 (Domain Tool Experts — `< 1 ms` CPU BM25/TF-IDF + token-overlap routing):
      Groups discovered MCP tools into Domain Tool Experts (`git`, `database`, `browser`,
      `docs`, `ops`, `custom`), with optional `Igor` `:18820` sidecar reranking when
      explicitly enabled.
  - Tier 2 (Volatile Turn Context Hydration — 0-byte `T0` prefix invalidation):
      `mcp_discover` returns compact ranked `ToolExpertCard`s (name, 1-line summary,
      required args, exact JSON schema ONLY for the top-`k` matches) injected strictly
      into volatile turn observations (`T2`), keeping `T0` 100.0% bit-identical.
      `mcp_call` enforces pre-action veto gates (`on_before_tool`), strict cached
      JSON-schema argument validation, head+tail output clipping, and latency telemetry.

100% pure Python stdlib (zero `torch`, zero `numpy`, zero third-party deps).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import http.client
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import urllib.parse

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS
from kvlink.studio.mcp_client import StudioMCPClientManager

from .backend_discovery import compute_effective_max_tokens, query_max_model_len

A_RELOAD_WAITS_S = 15.0  # so long `/mcp reload --connect` waits for each server, as "Connect" on the page. It goes on starting; `/mcp reload` finds it when it is up

MCP_DOMAINS: tuple[str, ...] = ("git", "database", "browser", "docs", "ops", "custom")

# Strictly TWO lean meta-tools (~120 tokens total regardless of 5 or 500 MCP tools!)
TIER0_MCP_META_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "mcp_discover",
        "description": "Search MCP Tool Experts; returns top-k schema cards.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "domain": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mcp_call",
        "description": "Call a discovered MCP tool (schema-validated & gated).",
        "parameters": {
            "type": "object",
            "properties": {
                "server": {"type": "string"},
                "tool": {"type": "string"},
                "arguments": {"type": "object"},
            },
            "required": ["server", "tool"],
        },
    },
)

_DOMAIN_KEYWORDS: dict[str, frozenset[str]] = {
    "git": frozenset({
        "git", "github", "gitlab", "commit", "branch", "diff", "pr", "pull", "merge",
        "rebase", "blame", "stash", "repo", "repository", "tag", "issue", "cherry",
        "reflog", "checkout", "clone", "push", "fetch", "fork",
    }),
    "database": frozenset({
        "sql", "db", "database", "postgres", "postgresql", "sqlite", "mysql", "mongo",
        "mongodb", "redis", "table", "tables", "schema", "query", "select", "insert",
        "migration", "migrate", "index", "row", "rows", "column", "explain", "warehouse",
    }),
    "browser": frozenset({
        "browser", "page", "dom", "click", "navigate", "url", "screenshot", "playwright",
        "puppeteer", "chromium", "firefox", "webkit", "web", "html", "css", "scrape",
        "selector", "cookie", "viewport", "tab", "tabs", "form", "crawl",
    }),
    "docs": frozenset({
        "doc", "docs", "documentation", "markdown", "wiki", "notion", "confluence",
        "readme", "spec", "manual", "knowledge", "reference", "pdf", "changelog",
        "guide", "handbook", "api_docs", "adr", "rfc", "notes",
    }),
    "ops": frozenset({
        "ops", "devops", "docker", "container", "k8s", "kubernetes", "pod", "deploy",
        "deployment", "systemd", "service", "metric", "metrics", "log", "logs",
        "monitor", "monitoring", "alert", "alerts", "ci", "cd", "pipeline", "ssh",
        "infra", "terraform", "aws", "gcp", "cloud", "health", "prometheus", "grafana",
        "restart", "rollout", "cluster", "helm",
    }),
}

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _est_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def clip_head_tail(text: str, *, max_chars: int = 4800, head: int = 2200, tail: int = 2400) -> str:
    """Keep both head context and tail failure details instead of chopping off the end."""
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw
    eff_head = min(head, max_chars // 2)
    eff_tail = min(tail, max(0, max_chars - eff_head - 48))
    if eff_tail <= 32:
        return raw[:max_chars]
    omitted = len(raw) - eff_head - eff_tail
    return f"{raw[:eff_head]}\n... [{omitted} chars omitted] ...\n{raw[-eff_tail:]}"


def tokenize_identifier(text: str) -> list[str]:
    """Split snake_case, kebab-case, camelCase, dotted names, and prose into lowercase tokens."""
    if not text:
        return []
    split_camel = _CAMEL_RE.sub(r"\1 \2", str(text))
    return _TOKEN_RE.findall(split_camel.lower())


def infer_tool_domain(
    server_id: str,
    tool_name: str,
    description: str = "",
    *,
    explicit_domain: Optional[str] = None,
    tags: Sequence[str] = (),
) -> str:
    """Classify an MCP tool into a canonical Domain Tool Expert (`git|database|browser|docs|ops|custom`)."""
    if explicit_domain:
        dom = str(explicit_domain).strip().lower()
        if dom in MCP_DOMAINS:
            return dom
        for canonical, kws in _DOMAIN_KEYWORDS.items():
            if dom in kws:
                return canonical

    server_toks = tokenize_identifier(server_id)
    name_toks = tokenize_identifier(tool_name)
    tag_toks: list[str] = []
    for t in tags:
        tag_toks.extend(tokenize_identifier(str(t)))
    desc_toks = tokenize_identifier(description)

    scores: dict[str, float] = {d: 0.0 for d in _DOMAIN_KEYWORDS}
    for domain, kws in _DOMAIN_KEYWORDS.items():
        for tok in server_toks:
            if tok in kws:
                scores[domain] += 4.0
        for tok in name_toks:
            if tok in kws:
                scores[domain] += 3.0
        for tok in tag_toks:
            if tok in kws:
                scores[domain] += 2.5
        for tok in desc_toks:
            if tok in kws:
                scores[domain] += 1.0

    best_domain = "custom"
    best_score = 0.0
    for domain in ("git", "database", "browser", "docs", "ops"):
        sc = scores[domain]
        if sc > best_score:
            best_score = sc
            best_domain = domain
    return best_domain if best_score > 0.0 else "custom"


def _one_line_summary(description: str, fallback: str, max_chars: int = 140) -> str:
    clean = " ".join(str(description or "").split()).strip()
    if not clean:
        clean = fallback
    first_sent = clean.split(". ", 1)[0].strip()
    candidate = first_sent if len(first_sent) >= 16 else clean
    if len(candidate) > max_chars:
        return candidate[: max_chars - 3].rstrip() + "..."
    return candidate


def _check_json_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_check_json_type(value, t) for t in expected)
    etype = str(expected or "").strip().lower()
    if not etype or etype == "any":
        return True
    if etype == "null":
        return value is None
    if etype == "string":
        return isinstance(value, str)
    if etype == "boolean":
        return isinstance(value, bool)
    if etype == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if etype == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if etype == "array":
        return isinstance(value, list)
    if etype == "object":
        return isinstance(value, Mapping)
    return True


def validate_tool_arguments(schema: Mapping[str, Any], arguments: Any) -> list[str]:
    """Validate `arguments` against a cached MCP JSON schema; returns list of error messages."""
    if arguments is None:
        args: Mapping[str, Any] = {}
    elif isinstance(arguments, Mapping):
        args = arguments
    else:
        return [f"arguments must be a JSON object (got {type(arguments).__name__})"]

    errors: list[str] = []
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []

    for req_key in required:
        rk = str(req_key)
        if rk not in args or args[rk] is None:
            errors.append(f"Missing required argument '{rk}'")

    if schema.get("additionalProperties") is False and props:
        for key in args:
            if key not in props:
                errors.append(f"Unexpected argument '{key}' (additionalProperties=false)")

    for key, val in args.items():
        if key not in props:
            continue
        pspec = props[key]
        if not isinstance(pspec, Mapping):
            continue
        if "type" in pspec and not _check_json_type(val, pspec["type"]):
            errors.append(
                f"Argument '{key}' expected type {pspec['type']!r}, got {type(val).__name__}"
            )
            continue
        if "enum" in pspec and isinstance(pspec["enum"], list) and val not in pspec["enum"]:
            errors.append(f"Argument '{key}' must be one of {pspec['enum']!r}, got {val!r}")
        if isinstance(val, str):
            if "minLength" in pspec and len(val) < int(pspec["minLength"]):
                errors.append(f"Argument '{key}' length {len(val)} < minLength {pspec['minLength']}")
            if "maxLength" in pspec and len(val) > int(pspec["maxLength"]):
                errors.append(f"Argument '{key}' length {len(val)} > maxLength {pspec['maxLength']}")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in pspec and float(val) < float(pspec["minimum"]):
                errors.append(f"Argument '{key}' value {val} < minimum {pspec['minimum']}")
            if "maximum" in pspec and float(val) > float(pspec["maximum"]):
                errors.append(f"Argument '{key}' value {val} > maximum {pspec['maximum']}")

    return errors


def _realistic_example_value(prop_name: str, prop_spec: Mapping[str, Any], domain: str) -> Any:
    """Synthesize a realistic example argument value (NEVER generic placeholder 'string')."""
    if "example" in prop_spec and prop_spec["example"] is not None:
        return copy.deepcopy(prop_spec["example"])
    if "default" in prop_spec and prop_spec["default"] is not None:
        return copy.deepcopy(prop_spec["default"])
    if isinstance(prop_spec.get("enum"), list) and prop_spec["enum"]:
        return copy.deepcopy(prop_spec["enum"][0])

    pname = str(prop_name or "").strip().lower()
    ptype = prop_spec.get("type", "string")
    if isinstance(ptype, list):
        ptype = next((t for t in ptype if t != "null"), "string")
    ptype = str(ptype or "string").strip().lower()

    if ptype == "boolean":
        return True
    if ptype == "integer":
        if "port" in pname:
            return 18740
        if "limit" in pname or "top" in pname or "count" in pname or "max" in pname:
            return 10
        if "timeout" in pname:
            return 30
        if "line" in pname:
            return 42
        return 1
    if ptype == "number":
        return 0.5
    if ptype == "array":
        item_spec = prop_spec.get("items") if isinstance(prop_spec.get("items"), Mapping) else {"type": "string"}
        return [_realistic_example_value(pname.rstrip("s") or "item", item_spec, domain)]
    if ptype == "object":
        return {"env": "prod"}

    # Domain & parameter-name aware realistic string examples (never placeholder "string")
    if "sql" in pname or (domain == "database" and pname in ("query", "statement", "q")):
        return "SELECT id, status FROM jobs ORDER BY updated_at DESC LIMIT 10"
    if "table" in pname:
        return "jobs"
    if "database" in pname or pname in ("db", "schema"):
        return "kvlink_prod"
    if "branch" in pname or "ref" in pname or "commit" in pname:
        return "feat/chimera-live-studio"
    if "repo" in pname:
        return "kvlink"
    if "url" in pname or "uri" in pname or "endpoint" in pname:
        return "http://127.0.0.1:18740/health"
    if "selector" in pname or "css" in pname:
        return "button[data-testid='submit']"
    if "path" in pname or "file" in pname:
        return "kvlink/os_core/runtime.py"
    if "service" in pname or "pod" in pname or "container" in pname or "unit" in pname:
        return "kvdeckd"
    if "namespace" in pname or "cluster" in pname:
        return "default"
    if "query" in pname or pname == "q" or "search" in pname:
        return "prefix cache invariance"
    if "title" in pname or "name" in pname:
        return "kvdeck-sprint1b"
    if "id" in pname:
        return "item_42"
    if domain == "git":
        return "HEAD~1..HEAD"
    if domain == "browser":
        return "http://127.0.0.1:8080/"
    if domain == "docs":
        return "architecture-overview"
    if domain == "ops":
        return "kvdeckd.service"
    return f"sample_{pname or 'value'}"


def synthesize_example_call(
    server_id: str,
    tool_name: str,
    input_schema: Mapping[str, Any],
    *,
    domain: str = "custom",
    explicit_example: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a realistic `mcp_call` example payload (never generic `'string'` placeholders)."""
    if isinstance(explicit_example, Mapping) and explicit_example:
        if "server" in explicit_example and "tool" in explicit_example:
            return copy.deepcopy(dict(explicit_example))
        return {
            "server": server_id,
            "tool": tool_name,
            "arguments": copy.deepcopy(dict(explicit_example)),
        }

    props = input_schema.get("properties") if isinstance(input_schema.get("properties"), Mapping) else {}
    required = [str(r) for r in (input_schema.get("required") or []) if str(r).strip()]
    example_args: dict[str, Any] = {}
    chosen_keys = list(required)
    if not chosen_keys:
        chosen_keys = sorted(str(k) for k in props.keys())[:2]
    for key in chosen_keys:
        pspec = props.get(key) if isinstance(props.get(key), Mapping) else {}
        example_args[key] = _realistic_example_value(key, pspec, domain)
    return {
        "server": server_id,
        "tool": tool_name,
        "arguments": example_args,
    }


@dataclass(frozen=True)
class MCPToolSpec:
    """Cached metadata & schema for one discovered MCP tool."""

    server_id: str
    server_name: str
    name: str
    qualified_name: str
    description: str
    input_schema: dict[str, Any]
    domain: str
    tags: tuple[str, ...] = ()
    policy: str = "auto"
    example_call: Optional[dict[str, Any]] = None

    def required_args(self) -> tuple[str, ...]:
        req = self.input_schema.get("required") if isinstance(self.input_schema, Mapping) else None
        if isinstance(req, list):
            return tuple(str(x) for x in req if str(x).strip())
        return ()

    def resolved_example_call(self) -> dict[str, Any]:
        return synthesize_example_call(
            self.server_id,
            self.name,
            self.input_schema,
            domain=self.domain,
            explicit_example=self.example_call,
        )

    def flat_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": self.description,
                "parameters": copy.deepcopy(self.input_schema),
            },
        }


@dataclass(frozen=True)
class ToolExpertCard:
    """Compact ranked tool schema card injected strictly into volatile T2 turn context."""

    server: str
    tool: str
    qualified_name: str
    domain: str
    summary: str
    required_args: tuple[str, ...]
    input_schema: dict[str, Any]
    score: float
    policy: str = "auto"
    example_call: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "server": self.server,
            "tool": self.tool,
            "qualified_name": self.qualified_name,
            "domain": self.domain,
            "summary": self.summary,
            "required_args": list(self.required_args),
            "input_schema": copy.deepcopy(self.input_schema),
            "example_call": copy.deepcopy(self.example_call),
            "score": round(float(self.score), 4),
            "policy": self.policy,
        }

    def format_compact_t2(self) -> str:
        req_str = ", ".join(self.required_args) if self.required_args else "(none)"
        schema_json = json.dumps(self.input_schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        example_json = json.dumps(self.example_call, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return (
            f"[{self.domain}] {self.server}.{self.tool} (policy={self.policy}, score={self.score:.2f})\n"
            f"  summary: {self.summary}\n"
            f"  required: {req_str}\n"
            f"  schema: {schema_json}\n"
            f"  example_call: {example_json}"
        )


@dataclass(frozen=True)
class DomainToolExpert:
    """Grouped domain view of registered MCP tools."""

    domain: str
    tool_count: int
    servers: tuple[str, ...]
    tool_names: tuple[str, ...]
    sample_summary: str
    flat_schema_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "tool_count": self.tool_count,
            "servers": list(self.servers),
            "tool_names": list(self.tool_names),
            "sample_summary": self.sample_summary,
            "flat_schema_tokens": self.flat_schema_tokens,
        }


@dataclass
class _IndexedToolDoc:
    spec: MCPToolSpec
    name_tokens: frozenset[str]
    server_domain_tokens: frozenset[str]
    all_tf: dict[str, int]
    doc_len: int


def _extract_veto_reason(gate_res: Any) -> Optional[dict[str, Any]]:
    if gate_res is None or gate_res is True:
        return None
    if hasattr(gate_res, "allowed"):
        if bool(getattr(gate_res, "allowed")):
            return None
        return {
            "reasons": list(getattr(gate_res, "reasons", ()) or ()),
            "violations": list(getattr(gate_res, "findings", ()) or ()),
            "gate": gate_res.to_dict() if hasattr(gate_res, "to_dict") else None,
        }
    if gate_res is False:
        return {"reasons": ["Vetoed by on_before_tool gate"], "violations": [], "gate": None}
    if isinstance(gate_res, Mapping):
        if gate_res.get("allowed") is False or gate_res.get("vetoed") is True or gate_res.get("veto") is True:
            reasons = list(gate_res.get("reasons") or [])
            if not reasons and gate_res.get("reason"):
                reasons = [str(gate_res["reason"])]
            return {
                "reasons": reasons or ["Vetoed by on_before_tool gate"],
                "violations": list(gate_res.get("violations") or gate_res.get("findings") or []),
                "gate": dict(gate_res),
            }
    return None


class MCPToolExpertRegistry:
    """3-Tier Progressive-Disclosure MCP Registry & Sub-Millisecond Tool Expert Router.

    - Tier 0: Frozen 2-tool surface (`mcp_discover`, `mcp_call`) — ~120 tokens regardless of tool count.
    - Tier 1: Domain Tool Experts (`git`, `database`, `browser`, `docs`, `ops`, `custom`) ranked via
      `< 1 ms` CPU BM25 + token-overlap (+ optional Igor `:18820` sidecar reranker).
    - Tier 2: On-demand compact `ToolExpertCard`s hydrated strictly into volatile turn context
      (0-byte `T0` prefix growth, 0 prefix-cache invalidation!).
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        state_dir: Optional[str | Path] = None,
        config_paths: Optional[Sequence[str | Path]] = None,
        client_manager: Optional[StudioMCPClientManager] = None,
        sidecar_url: Optional[str] = None,
        sidecar_model: Optional[str] = None,
        enable_sidecar_rerank: bool = False,
        auto_load_configs: bool = True,
        doom_loop_threshold: int = 3,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._state_dir = Path(state_dir).resolve() if state_dir is not None else (self.workspace_root / ".kv_os")
        self._config_paths: list[Path] = (
            [Path(p).resolve() for p in config_paths]
            if config_paths is not None
            else [self._state_dir / "mcp.json", self.workspace_root / "mcp.json"]
        )
        self.client_manager: Optional[StudioMCPClientManager] = client_manager
        self.sidecar_url: Optional[str] = str(sidecar_url).strip().rstrip("/") if sidecar_url else None
        self.sidecar_model: Optional[str] = str(sidecar_model).strip() if sidecar_model else None
        self.enable_sidecar_rerank: bool = bool(enable_sidecar_rerank)

        self._lock = threading.RLock()
        self._servers: dict[str, dict[str, Any]] = {}
        self._tools: dict[tuple[str, str], MCPToolSpec] = {}
        self._mock_handlers: dict[str, Callable[[str, dict[str, Any]], Any]] = {}
        self._transport_callers: dict[str, Callable[[str, dict[str, Any], float], Any]] = {}
        self._loaded_config_files: list[str] = []

        # BM25 search index (lazily rebuilt on catalog mutation)
        self._index_dirty: bool = True
        self._docs: list[_IndexedToolDoc] = []
        self._df: dict[str, int] = {}
        self._avg_dl: float = 1.0

        # Volatile T2 activated cards, doom-loop state & telemetry (NEVER touches T0!)
        self._active_t2_cards: list[ToolExpertCard] = []
        self._doom_loop_threshold: int = max(2, int(doom_loop_threshold))
        self._last_call_sig: Optional[str] = None
        self._consecutive_identical_calls: int = 0
        self._calls_total: int = 0
        self._calls_ok: int = 0
        self._calls_vetoed: int = 0
        self._calls_doom_loop: int = 0
        self._calls_validation_failed: int = 0
        self._discover_calls: int = 0
        self._call_latencies_ms: list[float] = []

        if auto_load_configs:
            self.reload(connect_live=False)

    # ------------------------------------------------------------------
    # Properties & Tier-0 Surface
    # ------------------------------------------------------------------

    @staticmethod
    def tier0_meta_tools() -> list[dict[str, Any]]:
        """Return ONLY the two frozen Tier-0 MCP meta-tools (~120 tokens total)."""
        return copy.deepcopy(list(TIER0_MCP_META_TOOLS))

    @staticmethod
    def tier0_openai_schemas() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": copy.deepcopy(t["parameters"]),
                },
            }
            for t in TIER0_MCP_META_TOOLS
        ]

    @property
    def tool_count(self) -> int:
        with self._lock:
            return len(self._tools)

    @property
    def server_count(self) -> int:
        with self._lock:
            return len(self._servers)

    @property
    def active_t2_cards(self) -> list[ToolExpertCard]:
        with self._lock:
            return list(self._active_t2_cards)

    # ------------------------------------------------------------------
    # Config Loading, Live Bridge & Pluggable Mock/Custom Servers
    # ------------------------------------------------------------------

    def _register_tool_unlocked(
        self,
        server_id: str,
        server_name: str,
        raw_tool: Mapping[str, Any],
        *,
        default_domain: Optional[str] = None,
        default_policy: str = "auto",
    ) -> Optional[MCPToolSpec]:
        tname = str(raw_tool.get("name") or raw_tool.get("raw_name") or "").strip()
        if not tname:
            return None
        desc = str(raw_tool.get("description") or "").strip()
        schema = raw_tool.get("inputSchema") or raw_tool.get("input_schema") or raw_tool.get("parameters")
        if not isinstance(schema, Mapping):
            schema = {"type": "object", "properties": {}}
        tags_raw = raw_tool.get("tags") or ()
        tags = tuple(str(x).strip() for x in tags_raw if str(x).strip()) if isinstance(tags_raw, (list, tuple)) else ()
        dom = infer_tool_domain(
            server_id,
            tname,
            desc,
            explicit_domain=raw_tool.get("domain") or default_domain,
            tags=tags,
        )
        pol = str(raw_tool.get("policy") or default_policy or "auto").strip().lower()
        if pol not in ("auto", "confirm", "deny"):
            pol = "auto"
        explicit_ex = raw_tool.get("example_call")
        spec = MCPToolSpec(
            server_id=server_id,
            server_name=server_name,
            name=tname,
            qualified_name=f"mcp.{server_id}.{tname}",
            description=desc,
            input_schema=copy.deepcopy(dict(schema)),
            domain=dom,
            tags=tags,
            policy=pol,
            example_call=copy.deepcopy(dict(explicit_ex)) if isinstance(explicit_ex, Mapping) else None,
        )
        self._tools[(server_id, tname)] = spec
        self._index_dirty = True
        return spec

    def register_mock_server(
        self,
        server_id: str,
        tools: Sequence[Mapping[str, Any]],
        *,
        handler: Optional[Callable[[str, dict[str, Any]], Any]] = None,
        domain: Optional[str] = None,
        name: Optional[str] = None,
        policy: str = "auto",
    ) -> dict[str, Any]:
        """Register an in-memory mock MCP server (zero network, zero subprocess) for tests/offline use."""
        sid = str(server_id or "").strip().lower()
        if not sid:
            raise ValueError("server_id must be non-empty")
        sname = str(name or sid).strip()
        with self._lock:
            self._servers[sid] = {
                "id": sid,
                "name": sname,
                "transport": "mock",
                "domain": domain,
                "default_policy": policy,
                "enabled": True,
                "connected": True,
                "source": "mock",
            }
            if handler is not None:
                self._mock_handlers[sid] = handler
            else:
                self._mock_handlers[sid] = lambda tool_name, args, _sid=sid: {
                    "ok": True,
                    "server": _sid,
                    "tool": tool_name,
                    "echo": dict(args),
                }
            # Clear prior tools for this server before registering fresh list
            for key in [k for k in self._tools if k[0] == sid]:
                del self._tools[key]
            registered = 0
            for t in tools:
                if isinstance(t, Mapping):
                    spec = self._register_tool_unlocked(
                        sid,
                        sname,
                        t,
                        default_domain=domain,
                        default_policy=policy,
                    )
                    if spec is not None:
                        registered += 1
            self._index_dirty = True
        return {"ok": True, "server_id": sid, "tool_count": registered}

    def register_server_transport(
        self,
        server_id: str,
        *,
        tools: Sequence[Mapping[str, Any]],
        call_fn: Callable[[str, dict[str, Any], float], Any],
        transport: str = "custom",
        domain: Optional[str] = None,
        name: Optional[str] = None,
        policy: str = "auto",
    ) -> dict[str, Any]:
        """Register a custom pluggable transport caller (`call_fn(tool, args, timeout) -> result`)."""
        sid = str(server_id or "").strip().lower()
        if not sid:
            raise ValueError("server_id must be non-empty")
        sname = str(name or sid).strip()
        with self._lock:
            self._servers[sid] = {
                "id": sid,
                "name": sname,
                "transport": str(transport or "custom"),
                "domain": domain,
                "default_policy": policy,
                "enabled": True,
                "connected": True,
                "source": "transport",
            }
            self._transport_callers[sid] = call_fn
            for key in [k for k in self._tools if k[0] == sid]:
                del self._tools[key]
            registered = 0
            for t in tools:
                if isinstance(t, Mapping):
                    if self._register_tool_unlocked(
                        sid, sname, t, default_domain=domain, default_policy=policy
                    ) is not None:
                        registered += 1
            self._index_dirty = True
        return {"ok": True, "server_id": sid, "tool_count": registered}

    def unregister_server(self, server_id: str) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        with self._lock:
            existed = self._servers.pop(sid, None)
            self._mock_handlers.pop(sid, None)
            self._transport_callers.pop(sid, None)
            removed = 0
            for key in [k for k in self._tools if k[0] == sid]:
                del self._tools[key]
                removed += 1
            self._index_dirty = True
        return {"ok": existed is not None, "server_id": sid, "removed_tools": removed}

    def _load_config_file_unlocked(self, cfg_path: Path) -> int:
        if not cfg_path.is_file():
            return 0
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        if not isinstance(raw, Mapping):
            return 0

        entries: list[dict[str, Any]] = []
        if isinstance(raw.get("servers"), list):
            for item in raw["servers"]:
                if isinstance(item, Mapping) and item.get("id"):
                    entries.append(dict(item))
        if isinstance(raw.get("mcpServers"), Mapping):
            for sid_raw, srv_cfg in raw["mcpServers"].items():
                if not isinstance(srv_cfg, Mapping):
                    continue
                sid = str(sid_raw).strip().lower()
                if not sid:
                    continue
                cmd_val = srv_cfg.get("command")
                args_val = srv_cfg.get("args")
                cmd_list: list[str] = []
                if isinstance(cmd_val, list):
                    cmd_list = [str(x) for x in cmd_val if str(x).strip()]
                elif isinstance(cmd_val, str) and cmd_val.strip():
                    cmd_list = [cmd_val.strip()]
                    if isinstance(args_val, list):
                        cmd_list.extend(str(x) for x in args_val if str(x).strip())
                url_val = str(srv_cfg.get("url") or "").strip()
                tr = str(srv_cfg.get("transport") or ("http" if url_val and not cmd_list else "stdio")).strip().lower()
                entries.append({
                    "id": sid,
                    "name": str(srv_cfg.get("name") or sid),
                    "transport": tr,
                    "command": cmd_list,
                    "url": url_val,
                    "headers": dict(srv_cfg.get("headers") or {}),
                    "env": dict(srv_cfg.get("env") or {}),
                    "domain": srv_cfg.get("domain"),
                    "default_policy": str(srv_cfg.get("default_policy") or "auto"),
                    "enabled": bool(srv_cfg.get("enabled", True)),
                    "tools": list(srv_cfg.get("tools") or []),
                })

        loaded_servers = 0
        for item in entries:
            sid = str(item.get("id") or "").strip().lower()
            if not sid:
                continue
            sname = str(item.get("name") or sid).strip()
            dom = item.get("domain")
            pol = str(item.get("default_policy") or "auto").strip().lower()
            self._servers[sid] = {
                "id": sid,
                "name": sname,
                "transport": str(item.get("transport") or "stdio").strip().lower(),
                "command": list(item.get("command") or []),
                "url": str(item.get("url") or ""),
                "headers": dict(item.get("headers") or {}),
                "env": dict(item.get("env") or {}),
                "domain": dom,
                "default_policy": pol,
                "enabled": bool(item.get("enabled", True)),
                "connected": False,
                "source": str(cfg_path),
            }
            for t in item.get("tools") or []:
                if isinstance(t, Mapping):
                    self._register_tool_unlocked(sid, sname, t, default_domain=dom, default_policy=pol)
            loaded_servers += 1

        self._loaded_config_files.append(str(cfg_path))
        self._index_dirty = True
        return loaded_servers

    def sync_from_client_manager(self) -> int:
        """Import live server/tool metadata from an attached `StudioMCPClientManager`."""
        if self.client_manager is None:
            return 0
        imported = 0
        with self._lock:
            for srv in self.client_manager.list_servers():
                sid = str(srv.get("id") or "").strip().lower()
                if not sid:
                    continue
                sname = str(srv.get("name") or sid)
                existing = self._servers.get(sid) or {}
                self._servers[sid] = {
                    **existing,
                    "id": sid,
                    "name": sname,
                    "transport": str(srv.get("transport") or "stdio"),
                    "command": list(srv.get("command") or []),
                    "url": str(srv.get("url") or ""),
                    "default_policy": str(srv.get("default_policy") or "confirm"),
                    "enabled": bool(srv.get("enabled", True)),
                    "connected": bool(srv.get("connected", False)),
                    "error": srv.get("error"),
                    "source": existing.get("source") or "client_manager",
                }
                for t in srv.get("tools") or []:
                    if isinstance(t, Mapping):
                        if self._register_tool_unlocked(
                            sid,
                            sname,
                            t,
                            default_domain=existing.get("domain"),
                            default_policy=str(t.get("policy") or srv.get("default_policy") or "confirm"),
                        ) is not None:
                            imported += 1
            self._index_dirty = True
        return imported

    def reload(self, *, connect_live: bool = False) -> dict[str, Any]:
        """Reload `.kv_os/mcp.json` / `mcp.json` (preserving in-memory mocks/transports) and optionally connect live servers."""
        with self._lock:
            # Preserve mock & custom-transport servers/tools across config reloads
            keep_sids = set(self._mock_handlers.keys()) | set(self._transport_callers.keys())
            self._servers = {k: v for k, v in self._servers.items() if k in keep_sids}
            self._tools = {k: v for k, v in self._tools.items() if k[0] in keep_sids}
            self._loaded_config_files.clear()
            for cfg_path in self._config_paths:
                self._load_config_file_unlocked(cfg_path)
            self._index_dirty = True

        if connect_live:
            self._connect_configured_servers()
        self.sync_from_client_manager()

        return {
            "ok": True,
            "loaded_configs": list(self._loaded_config_files),
            "server_count": self.server_count,
            "tool_count": self.tool_count,
            "experts": self.list_experts(),
            "token_savings": self.token_savings_report(),
        }

    def _connect_configured_servers(self) -> None:
        """Lazily bridge configured stdio/http servers through `StudioMCPClientManager` when explicitly requested."""
        with self._lock:
            to_connect = [
                copy.deepcopy(srv)
                for sid, srv in self._servers.items()
                if srv.get("enabled", True)
                and srv.get("transport") in ("stdio", "http")
                and sid not in self._mock_handlers
                and sid not in self._transport_callers
            ]
        if not to_connect:
            return
        if self.client_manager is None:
            self.client_manager = StudioMCPClientManager(
                config_path=self._state_dir / "mcp_runtime_cache.json",
                workspace_root=self.workspace_root,
                auto_persist=False,
            )
        for srv in to_connect:
            try:
                self.client_manager.add_server(
                    name=srv["name"],
                    transport=srv["transport"],
                    command=srv.get("command"),
                    url=srv.get("url", ""),
                    headers=srv.get("headers"),
                    env=srv.get("env"),
                    default_policy=srv.get("default_policy", "confirm"),
                    server_id=srv["id"],
                    enabled=True,
                )
                self.client_manager.connect_server(srv["id"], wait_s=A_RELOAD_WAITS_S)
            except Exception as exc:
                with self._lock:
                    if srv["id"] in self._servers:
                        self._servers[srv["id"]]["connected"] = False
                        self._servers[srv["id"]]["error"] = str(exc)

    def close(self) -> None:
        if self.client_manager is not None:
            try:
                self.client_manager.close_all()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Tier 1: Sub-Millisecond BM25/TF-IDF + Token-Overlap Index & Routing
    # ------------------------------------------------------------------

    def _ensure_index_unlocked(self) -> None:
        if not self._index_dirty:
            return
        docs: list[_IndexedToolDoc] = []
        df: dict[str, int] = {}
        total_len = 0

        for spec in self._tools.values():
            name_toks = tokenize_identifier(spec.name)
            sd_toks = tokenize_identifier(f"{spec.server_id} {spec.server_name} {spec.domain}")
            tag_toks: list[str] = []
            for t in spec.tags:
                tag_toks.extend(tokenize_identifier(t))
            desc_toks = tokenize_identifier(spec.description)

            prop_toks: list[str] = []
            props = spec.input_schema.get("properties") if isinstance(spec.input_schema, Mapping) else None
            if isinstance(props, Mapping):
                for pk, pv in props.items():
                    prop_toks.extend(tokenize_identifier(str(pk)))
                    if isinstance(pv, Mapping) and pv.get("description"):
                        prop_toks.extend(tokenize_identifier(str(pv["description"])))

            all_toks = name_toks + name_toks + sd_toks + tag_toks + desc_toks + prop_toks
            tf: dict[str, int] = {}
            for tok in all_toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1
            dlen = max(1, len(all_toks))
            total_len += dlen
            docs.append(
                _IndexedToolDoc(
                    spec=spec,
                    name_tokens=frozenset(name_toks),
                    server_domain_tokens=frozenset(sd_toks) | frozenset(tag_toks),
                    all_tf=tf,
                    doc_len=dlen,
                )
            )

        self._docs = docs
        self._df = df
        self._avg_dl = (total_len / len(docs)) if docs else 1.0
        self._index_dirty = False

    def _score_doc(
        self,
        doc: _IndexedToolDoc,
        q_raw: str,
        q_tokens: Sequence[str],
        *,
        n_docs: int,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> float:
        spec = doc.spec
        q_low = q_raw.strip().lower()
        score = 0.0

        # Exact or substring identifier matches
        if q_low:
            if q_low == spec.name.lower() or q_low == spec.qualified_name.lower():
                score += 12.0
            elif q_low in spec.name.lower() or q_low in spec.qualified_name.lower():
                score += 5.0
            elif q_low == spec.domain.lower() or q_low == spec.server_id.lower():
                score += 3.5

        if not q_tokens:
            return score + 0.1

        q_set = set(q_tokens)
        # BM25 over combined field bag
        for tok in q_set:
            tf = doc.all_tf.get(tok, 0)
            if tf <= 0:
                continue
            df_t = self._df.get(tok, 0)
            idf = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc.doc_len / max(1.0, self._avg_dl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        # Direct token overlap boosts for tool name & server/domain tags
        name_hits = len(q_set & doc.name_tokens)
        if name_hits:
            score += 3.0 * (name_hits / len(q_set)) + 1.25 * name_hits
        sd_hits = len(q_set & doc.server_domain_tokens)
        if sd_hits:
            score += 1.5 * (sd_hits / len(q_set)) + 0.5 * sd_hits

        return score

    def _sidecar_rerank(
        self,
        query: str,
        candidates: list[ToolExpertCard],
        *,
        top_k: int,
        timeout_s: float = 4.0,
    ) -> Optional[list[ToolExpertCard]]:
        """Optional Igor `:18820` sidecar reranker (strictly opt-in; never invoked in unit tests unless enabled)."""
        if not self.sidecar_url or not candidates:
            return None
        parsed = urllib.parse.urlparse(self.sidecar_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        target_path = f"{base_path}/v1/chat/completions" if not base_path.endswith("/v1") else f"{base_path}/chat/completions"

        cand_lines = [
            f"{idx}. {c.qualified_name} [{c.domain}] — {c.summary}"
            for idx, c in enumerate(candidates)
        ]
        prompt = (
            f"Query: {query}\n"
            f"Rank the top {top_k} most relevant MCP tools by index (0-based).\n"
            "Candidates:\n" + "\n".join(cand_lines) + "\n"
            'Respond strictly with JSON: {"ranked_indices": [0, 1, ...]}'
        )
        max_model_len = query_max_model_len(self.sidecar_url, timeout_s=min(1.0, timeout_s))
        eff_max_tokens = compute_effective_max_tokens(
            DEFAULT_THINKING_MAX_TOKENS,
            prompt_est_tokens=_est_tokens_fast(prompt) + 64,
            max_model_len=max_model_len,
            safety_margin_tokens=1024,
            strict_floor=False,
        )
        body = {
            "model": self.sidecar_model or "default",
            "messages": [
                {"role": "system", "content": "You are a concise MCP tool reranker. Output strict JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": eff_max_tokens,
            "reasoning_effort": "low",
        }
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, port, timeout=max(0.5, float(timeout_s)))
            raw_body = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            conn.request("POST", target_path, body=raw_body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if not (200 <= resp.status < 300):
                return None
            obj = json.loads(raw)
            content = str((((obj.get("choices") or [{}])[0]).get("message") or {}).get("content") or "")
            # Strip any <think>...</think> before parsing JSON
            content = re.sub(r"<think\b[^>]*>.*?</think>", "", content, flags=re.S | re.I).strip()
            m = re.search(r"\{.*\}", content, flags=re.S)
            if not m:
                return None
            parsed_rank = json.loads(m.group(0))
            indices = parsed_rank.get("ranked_indices")
            if not isinstance(indices, list):
                return None
            ordered: list[ToolExpertCard] = []
            seen: set[int] = set()
            for i in indices:
                if isinstance(i, int) and 0 <= i < len(candidates) and i not in seen:
                    seen.add(i)
                    ordered.append(candidates[i])
            for i, c in enumerate(candidates):
                if i not in seen:
                    ordered.append(c)
            return ordered[:top_k]
        except Exception:
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def discover(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        top_k: int = 4,
        use_sidecar: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Rank MCP tools via `< 1 ms` BM25/TF-IDF + token-overlap and return compact `ToolExpertCard`s."""
        t0 = time.perf_counter()
        q_str = str(query or "").strip()
        dom_filter = str(domain).strip().lower() if domain else None
        if dom_filter in ("", "all", "*"):
            dom_filter = None
        k = max(1, int(top_k or 4))

        with self._lock:
            self._ensure_index_unlocked()
            docs = list(self._docs)
            n_docs = len(docs)
            self._discover_calls += 1

        q_tokens = tokenize_identifier(q_str)
        scored: list[tuple[float, MCPToolSpec]] = []
        for doc in docs:
            if dom_filter is not None and doc.spec.domain != dom_filter:
                continue
            sc = self._score_doc(doc, q_str, q_tokens, n_docs=max(1, n_docs))
            if sc > 0.0 or not q_str:
                scored.append((sc, doc.spec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].domain, pair[1].server_id, pair[1].name))

        pool_limit = max(k, 12) if (use_sidecar or (use_sidecar is None and self.enable_sidecar_rerank)) else k
        cards = [
            ToolExpertCard(
                server=spec.server_id,
                tool=spec.name,
                qualified_name=spec.qualified_name,
                domain=spec.domain,
                summary=_one_line_summary(spec.description, f"{spec.server_id}.{spec.name}"),
                required_args=spec.required_args(),
                input_schema=copy.deepcopy(spec.input_schema),
                score=sc,
                policy=spec.policy,
                example_call=spec.resolved_example_call(),
            )
            for sc, spec in scored[:pool_limit]
        ]

        reranked_by_sidecar = False
        want_sidecar = self.enable_sidecar_rerank if use_sidecar is None else bool(use_sidecar)
        if want_sidecar and self.sidecar_url and len(cards) > 1:
            reranked = self._sidecar_rerank(q_str, cards, top_k=k)
            if reranked is not None:
                cards = reranked
                reranked_by_sidecar = True
            else:
                cards = cards[:k]
        else:
            cards = cards[:k]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        with self._lock:
            self._active_t2_cards = list(cards)

        domains_matched = sorted({c.domain for c in cards})
        t2_block = (
            "### ACTIVATED MCP TOOL EXPERT CARDS (T2 VOLATILE)\n"
            + "\n".join(c.format_compact_t2() for c in cards)
            if cards
            else "### ACTIVATED MCP TOOL EXPERT CARDS (T2 VOLATILE)\n(no matching MCP tools)"
        )
        more = len(scored) - len(cards)
        if more > 0:
            t2_block += f"\n({more} more tools match. Ask again with a higher top_k, or with other words.)"
        return {
            "ok": True,
            "tool": "mcp_discover",
            "query": q_str,
            "domain": dom_filter,
            "top_k": k,
            "matched": len(scored),
            "more": max(0, more),
            "total_catalog_tools": n_docs,
            "domains_matched": domains_matched,
            "reranked_by_sidecar": reranked_by_sidecar,
            "latency_ms": latency_ms,
            "cards": [c.to_dict() for c in cards],
            "t2_card_block": t2_block,
            "t0_prefix_invalidated": False,
        }

    # ------------------------------------------------------------------
    # Tier 2: Gated & Schema-Validated Execution (`mcp_call`)
    # ------------------------------------------------------------------

    def get_tool_spec(self, server: str, tool: str) -> Optional[MCPToolSpec]:
        sid = str(server or "").strip().lower()
        tname = str(tool or "").strip()
        with self._lock:
            spec = self._tools.get((sid, tname))
            if spec is not None:
                return spec
            # Allow qualified name passed in `tool` (e.g. `mcp.git.git_diff`)
            if tname.startswith("mcp.") and tname.count(".") >= 2:
                _, q_sid, q_tname = tname.split(".", 2)
                return self._tools.get((q_sid.lower(), q_tname))
        return None

    def reset_doom_loop_state(self) -> None:
        """Reset consecutive identical-call tracking (e.g. between unrelated user sessions)."""
        with self._lock:
            self._last_call_sig = None
            self._consecutive_identical_calls = 0

    def call_tool(
        self,
        server: str,
        tool: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        gate_fn: Optional[Callable[[dict[str, Any]], Any]] = None,
        max_output_chars: int = 4800,
        clean: Callable[[str], str] = lambda text: text,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        """Execute a discovered MCP tool with veto-gate check, 3x doom_loop guard, schema validation, clipping & telemetry."""
        t0 = time.perf_counter()
        sid = str(server or "").strip().lower()
        tname = str(tool or "").strip()
        if not sid and tname.startswith("mcp.") and tname.count(".") >= 2:
            _, sid, tname = tname.split(".", 2)
            sid = sid.lower()
        args_dict = dict(arguments) if isinstance(arguments, Mapping) else arguments

        with self._lock:
            self._calls_total += 1

        spec = self.get_tool_spec(sid, tname)
        qualified = spec.qualified_name if spec is not None else f"mcp.{sid}.{tname}"

        # 1) Strict pre-action veto gate (`on_before_tool`) BEFORE validation/dispatch
        if gate_fn is not None:
            gate_payload = {
                "tool": "mcp_call",
                "mcp_server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "domain": spec.domain if spec is not None else "custom",
                "arguments": args_dict if isinstance(args_dict, Mapping) else {},
            }
            veto = _extract_veto_reason(gate_fn(gate_payload))
            if veto is not None:
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                with self._lock:
                    self._calls_vetoed += 1
                    self._call_latencies_ms.append(dur_ms)
                return {
                    "ok": False,
                    "vetoed": True,
                    "tool": "mcp_call",
                    "server": sid,
                    "mcp_tool": tname,
                    "qualified_name": qualified,
                    "reasons": veto["reasons"],
                    "violations": veto["violations"],
                    "gate": veto["gate"],
                    "latency_ms": dur_ms,
                }

        # 1b) Deterministic 3x identical-call doom_loop detector right beside on_before_tool
        canonical_args_json = json.dumps(
            dict(args_dict) if isinstance(args_dict, Mapping) else args_dict,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
        call_sig = f"{sid}|{tname}|{canonical_args_json}"
        with self._lock:
            if call_sig == self._last_call_sig:
                self._consecutive_identical_calls += 1
            else:
                self._last_call_sig = call_sig
                self._consecutive_identical_calls = 1
            streak = self._consecutive_identical_calls
            is_doom = streak >= self._doom_loop_threshold
            if is_doom:
                self._calls_doom_loop += 1
                self._calls_vetoed += 1
        if is_doom:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._call_latencies_ms.append(dur_ms)
            return {
                "ok": False,
                "vetoed": True,
                "doom_loop": True,
                "tool": "mcp_call",
                "server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "consecutive_identical_calls": streak,
                "reasons": [
                    f"Deterministic doom_loop detected: identical call {qualified} repeated {streak}x consecutively"
                ],
                "violations": [{"kind": "doom_loop", "qualified_name": qualified, "streak": streak}],
                "instruction": "Break the loop: change arguments, inspect prior output, or choose a different tool.",
                "latency_ms": dur_ms,
            }

        if spec is None:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "ok": False,
                "tool": "mcp_call",
                "server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "error": f"Unknown MCP tool '{sid}.{tname}'. Run mcp_discover(query) first.",
                "latency_ms": dur_ms,
            }

        if spec.policy == "deny":
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._calls_vetoed += 1
                self._call_latencies_ms.append(dur_ms)
            return {
                "ok": False,
                "vetoed": True,
                "denied": True,
                "tool": "mcp_call",
                "server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "reasons": [f"MCP tool '{qualified}' is denied by policy"],
                "violations": [],
                "latency_ms": dur_ms,
            }

        # 2) Strict argument validation against cached JSON schema
        val_errors = validate_tool_arguments(spec.input_schema, args_dict)
        if val_errors:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._calls_validation_failed += 1
                self._call_latencies_ms.append(dur_ms)
            return {
                "ok": False,
                "tool": "mcp_call",
                "server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "validation_errors": val_errors,
                "error": f"Schema validation failed for {qualified}: {'; '.join(val_errors)}",
                "expected_schema": copy.deepcopy(spec.input_schema),
                "latency_ms": dur_ms,
            }

        clean_args: dict[str, Any] = dict(args_dict or {})

        # 3) Dispatch to pluggable mock, custom transport, or live StudioMCPClientManager
        with self._lock:
            mock_handler = self._mock_handlers.get(sid)
            transport_caller = self._transport_callers.get(sid)

        try:
            if mock_handler is not None:
                raw_result = mock_handler(tname, clean_args)
            elif transport_caller is not None:
                raw_result = transport_caller(tname, clean_args, float(timeout))
            elif self.client_manager is not None:
                raw_result = self.client_manager.call_tool(sid, tname, clean_args, timeout=float(timeout))
            else:
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {
                    "ok": False,
                    "tool": "mcp_call",
                    "server": sid,
                    "mcp_tool": tname,
                    "qualified_name": qualified,
                    "error": f"MCP server '{sid}' has no live transport connected",
                    "latency_ms": dur_ms,
                }
        except Exception as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._call_latencies_ms.append(dur_ms)
            return {
                "ok": False,
                "tool": "mcp_call",
                "server": sid,
                "mcp_tool": tname,
                "qualified_name": qualified,
                "error": str(exc),
                "latency_ms": dur_ms,
            }

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Normalize & head+tail clip output so large MCP payloads never flood turn context
        if isinstance(raw_result, Mapping):
            ok_flag = bool(raw_result.get("ok", True))
            if "raw_text" in raw_result:
                raw_text = str(raw_result.get("raw_text") or "")
            elif "output" in raw_result and isinstance(raw_result["output"], str):
                raw_text = raw_result["output"]
            else:
                raw_text = json.dumps(dict(raw_result), ensure_ascii=False, sort_keys=True, default=str)
            err_msg = raw_result.get("error")
        else:
            ok_flag = True
            raw_text = str(raw_result)
            err_msg = None

        raw_text = clean(raw_text)  # before the cut, which could leave half a key
        clipped_text = clip_head_tail(raw_text, max_chars=max(256, int(max_output_chars)))
        was_clipped = len(clipped_text) < len(raw_text)

        with self._lock:
            if ok_flag:
                self._calls_ok += 1
            self._call_latencies_ms.append(dur_ms)

        out: dict[str, Any] = {
            "ok": ok_flag,
            "tool": "mcp_call",
            "server": sid,
            "mcp_tool": tname,
            "qualified_name": qualified,
            "domain": spec.domain,
            "output": clipped_text,
            "clipped": was_clipped,
            "raw_output_chars": len(raw_text),
            "latency_ms": dur_ms,
        }
        if err_msg:
            out["error"] = str(err_msg)
        return out

    # ------------------------------------------------------------------
    # Inspection, Experts Listing & T0 Token Savings Telemetry
    # ------------------------------------------------------------------

    def entries(self) -> list[dict[str, Any]]:
        """How the servers are reached, with their keys, for `server_keys`. Never for a page or a model."""
        with self._lock:
            return [{k: s.get(k) for k in ("headers", "env", "url", "command")} for s in self._servers.values()]

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for sid in sorted(self._servers.keys()):
                srv = copy.deepcopy(self._servers[sid])
                srv_tools = [s for (k_sid, _), s in self._tools.items() if k_sid == sid]
                srv["tool_count"] = len(srv_tools)
                srv["domains"] = sorted({s.domain for s in srv_tools})
                if "headers" in srv:
                    srv["header_keys"] = sorted(srv["headers"].keys())
                    del srv["headers"]
                srv["env_keys"] = sorted(srv.pop("env", None) or {})  # as with the headers: never what stands in them
                out.append(srv)
            return out

    def list_experts(self) -> list[dict[str, Any]]:
        """Group all registered MCP tools into Domain Tool Experts."""
        with self._lock:
            by_dom: dict[str, list[MCPToolSpec]] = {}
            for spec in self._tools.values():
                by_dom.setdefault(spec.domain, []).append(spec)

        experts: list[dict[str, Any]] = []
        for dom in MCP_DOMAINS:
            specs = by_dom.get(dom)
            if not specs:
                continue
            specs.sort(key=lambda s: (s.server_id, s.name))
            flat_json = json.dumps([s.flat_openai_schema() for s in specs], ensure_ascii=False, sort_keys=True)
            sample = ", ".join(f"{s.server_id}.{s.name}" for s in specs[:4])
            if len(specs) > 4:
                sample += f" (+{len(specs) - 4} more)"
            experts.append(
                DomainToolExpert(
                    domain=dom,
                    tool_count=len(specs),
                    servers=tuple(sorted({s.server_id for s in specs})),
                    tool_names=tuple(s.qualified_name for s in specs),
                    sample_summary=sample,
                    flat_schema_tokens=_est_tokens_fast(flat_json),
                ).to_dict()
            )
        return experts

    def token_savings_report(self) -> dict[str, Any]:
        """Compare flat schema injection into T0 vs Tier-0 progressive-disclosure meta-tools."""
        with self._lock:
            specs = list(self._tools.values())
            n_servers = len(self._servers)
        flat_schemas = [s.flat_openai_schema() for s in specs]
        flat_json = (
            json.dumps(flat_schemas, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if flat_schemas
            else ""
        )
        flat_tokens = _est_tokens_fast(flat_json) if flat_json else 0

        tier0_json = json.dumps(
            self.tier0_openai_schemas(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        tier0_tokens = _est_tokens_fast(tier0_json) if specs else 0
        saved_tokens = max(0, flat_tokens - tier0_tokens)
        saved_pct = round((saved_tokens / flat_tokens) * 100.0, 2) if flat_tokens > 0 else 0.0
        domains = sorted({s.domain for s in specs})
        return {
            "server_count": n_servers,
            "tool_count": len(specs),
            "expert_domain_count": len(domains),
            "domains": domains,
            "flat_t0_tokens": flat_tokens,
            "progressive_tier0_tokens": tier0_tokens,
            "saved_tokens": saved_tokens,
            "saved_pct": saved_pct,
            "t0_prefix_growth_bytes": 0,
            "tier0_meta_tool_names": [t["name"] for t in TIER0_MCP_META_TOOLS],
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            lats = list(self._call_latencies_ms)
            mean_ms = round(sum(lats) / len(lats), 3) if lats else 0.0
            max_ms = round(max(lats), 3) if lats else 0.0
            return {
                "discover_calls": self._discover_calls,
                "calls_total": self._calls_total,
                "calls_ok": self._calls_ok,
                "calls_vetoed": self._calls_vetoed,
                "calls_doom_loop": self._calls_doom_loop,
                "calls_validation_failed": self._calls_validation_failed,
                "mean_latency_ms": mean_ms,
                "max_latency_ms": max_ms,
                "active_t2_cards": len(self._active_t2_cards),
            }

    def format_summary_text(self) -> str:
        """Human-readable summary for `/mcp` slash command and TUI inspection."""
        sav = self.token_savings_report()
        experts = self.list_experts()
        servers = self.list_servers()
        lines = [
            f"MCP Progressive-Disclosure Registry: {sav['server_count']} server(s), "
            f"{sav['tool_count']} tool(s), {sav['expert_domain_count']} expert domain(s)",
            f"T0 Token Savings: flat={sav['flat_t0_tokens']}t vs tier0={sav['progressive_tier0_tokens']}t "
            f"-> saved {sav['saved_tokens']}t ({sav['saved_pct']:.1f}%, 0B T0 prefix growth)",
        ]
        if servers:
            lines.append("Servers:")
            for s in servers:
                lines.append(
                    f"  - {s['id']} ({s['transport']}, connected={s.get('connected', False)}, "
                    f"tools={s['tool_count']}, domains={','.join(s['domains']) or 'none'})"
                )
        if experts:
            lines.append("Tool Experts:")
            for e in experts:
                lines.append(
                    f"  - [{e['domain']}] {e['tool_count']} tool(s) (~{e['flat_schema_tokens']}t flat): "
                    f"{e['sample_summary']}"
                )
        else:
            lines.append("Tool Experts: (none registered; configure .kv_os/mcp.json or mcp.json)")
        return "\n".join(lines)
