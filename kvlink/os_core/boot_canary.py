"""Sensor #1 — 3-Second Anti-Sandbagging Boot Canary (`kvlink.os_core.boot_canary`).

Validates every critical runtime invariant within a hard 3-second budget before
starting an interactive coding session:

  1. Loopback / Private-LAN URL policy check (blocks unexpected remote egress by default).
  2. Standing-order output ceiling enforcement (`max_tokens >= 65,536`, default `262,144`)
     and hard rejection of any banned `thinking_token_budget` field anywhere in request config.
  3. Builtin tool JSON parameter schema validation (non-empty, valid JSON-schema object
     properties, `required` keys exist in `properties`, JSON round-trip serializable).
  4. Backend reachability (`/v1/models` or `/health`) + automatic backend kind & capability
     tier detection (`flare_kvb`, `sglang`, `vllm`, `llama_cpp`, `ollama`, `openai_compat`).
  5. Optional sidecar reachability probe (`KVDECK_SIDECAR_URL` / `--sidecar`).

Pure Python stdlib (zero external deps, zero `torch` import). Exposed via
`GET /v1/kvdeck/canary` on `kvdeckd` and `kvdeck canary` on the CLI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Literal, Mapping, Optional, Sequence

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS, small_model_line

from .backend_discovery import (
    DiscoveredBackend,
    classify_url_network_scope,
    compute_effective_max_tokens,
    discover_backend,
    discover_sidecar,
    normalize_backend_url,
)

CanaryStatus = Literal["PASS", "WARN", "FAIL"]

DEFAULT_CANARY_TIMEOUT_S: float = 3.0

BANNED_THINKING_BUDGET_KEYS: frozenset[str] = frozenset({
    "thinking_token_budget",
    "thinking_budget",
    "max_thinking_tokens",
    "reasoning_token_budget",
})

# Canonical builtin 4-tool schemas matching kvlink.os_core.agent_loop.AgentLoop
DEFAULT_BUILTIN_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a workspace file (and auto-mount into KV VRAM on KV_NATIVE/HYBRID).",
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
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write/overwrite a workspace file with AST-CoW gated refresh.",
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
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Exact string-replacement edit with AST-CoW cosmetic-skip & single-brick refresh.",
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
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a thread-capped workspace shell command and auto-refresh mutated files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
)


@dataclass(frozen=True)
class CanaryCheck:
    """Single check item inside a `BootCanaryReport`."""

    name: str
    status: CanaryStatus
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class BootCanaryReport:
    """Structured result of Sensor #1 (3-Second Anti-Sandbagging Boot Canary)."""

    ok: bool
    status: CanaryStatus
    backend_url: str
    backend_kind: str
    backend_tier: str
    reachable: bool
    capabilities: dict[str, Any]
    max_tokens: int
    checks: tuple[CanaryCheck, ...]
    elapsed_ms: float
    badge: str
    requested_default: int = DEFAULT_THINKING_MAX_TOKENS
    max_model_len: Optional[int] = None
    effective_max_tokens: Optional[int] = None
    sidecar: Optional[dict[str, Any]] = None

    @property
    def failed_checks(self) -> tuple[CanaryCheck, ...]:
        return tuple(c for c in self.checks if c.status == "FAIL")

    @property
    def warn_checks(self) -> tuple[CanaryCheck, ...]:
        return tuple(c for c in self.checks if c.status == "WARN")

    def to_dict(self) -> dict[str, Any]:
        eff_mt = self.effective_max_tokens if self.effective_max_tokens is not None else self.max_tokens
        return {
            "ok": self.ok,
            "status": self.status,
            "badge": self.badge,
            "backend_url": self.backend_url,
            "backend_kind": self.backend_kind,
            "backend_tier": self.backend_tier,
            "universal_tier0": not bool(self.capabilities.get("has_kvb", False)),
            "reachable": self.reachable,
            "capabilities": dict(self.capabilities),
            "max_tokens": self.max_tokens,
            "requested_default": self.requested_default,
            "max_model_len": self.max_model_len,
            "effective_max_tokens": eff_mt,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "checks": [c.to_dict() for c in self.checks],
            "failed_checks": [c.name for c in self.failed_checks],
            "warn_checks": [c.name for c in self.warn_checks],
            "sidecar": dict(self.sidecar) if self.sidecar is not None else None,
        }

    def format_cli(self) -> str:
        lines = [self.badge]
        for chk in self.checks:
            lines.append(f"  [{chk.status:4s}] {chk.name}: {chk.detail}")
        return "\n".join(lines)


def _find_banned_budget_keys(obj: Any, *, prefix: str = "") -> list[str]:
    """Recursively scan a config/payload mapping for any banned `thinking_token_budget` keys."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            key_low = key_str.strip().lower()
            full_key = f"{prefix}.{key_str}" if prefix else key_str
            if key_low in BANNED_THINKING_BUDGET_KEYS:
                hits.append(full_key)
            if isinstance(v, (Mapping, list, tuple)):
                hits.extend(_find_banned_budget_keys(v, prefix=full_key))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            if isinstance(item, (Mapping, list, tuple)):
                hits.extend(_find_banned_budget_keys(item, prefix=f"{prefix}[{idx}]"))
    return hits


def validate_tool_schemas(tool_schemas: Sequence[Mapping[str, Any]]) -> CanaryCheck:
    """Validate builtin/OpenAI tool JSON parameter schemas are non-empty, well-formed, and serializable."""
    if not tool_schemas:
        return CanaryCheck(
            name="tool_schemas",
            status="FAIL",
            detail="Tool schema list is empty; expected at least one valid tool schema.",
            metrics={"total": 0, "valid": 0},
        )

    errors: list[str] = []
    seen_names: set[str] = set()
    valid_count = 0

    for idx, raw_tool in enumerate(tool_schemas):
        if not isinstance(raw_tool, Mapping):
            errors.append(f"tool[{idx}]: must be an object/mapping")
            continue
        # Support both OpenAI wrapped `{type: "function", function: {...}}` and flat `{name, parameters}`
        fn_obj = raw_tool.get("function") if raw_tool.get("type") == "function" else raw_tool
        if not isinstance(fn_obj, Mapping):
            errors.append(f"tool[{idx}]: missing 'function' object")
            continue

        name = str(fn_obj.get("name") or "").strip()
        if not name:
            errors.append(f"tool[{idx}]: empty tool name")
            continue
        if name in seen_names:
            errors.append(f"tool[{idx}] ({name}): duplicate tool name")
            continue
        seen_names.add(name)

        params = fn_obj.get("parameters")
        if params is None:
            params = fn_obj.get("schema")
        if not isinstance(params, Mapping) or not params:
            errors.append(f"tool[{idx}] ({name}): 'parameters' must be a non-empty JSON schema object")
            continue
        if params.get("type") != "object":
            errors.append(f"tool[{idx}] ({name}): parameters.type must be 'object' (got {params.get('type')!r})")
            continue
        props = params.get("properties")
        if not isinstance(props, Mapping) or len(props) == 0:
            errors.append(f"tool[{idx}] ({name}): parameters.properties must be a non-empty object")
            continue
        prop_ok = True
        for prop_name, prop_spec in props.items():
            if not isinstance(prop_spec, Mapping) or not prop_spec:
                errors.append(f"tool[{idx}] ({name}): property {prop_name!r} schema must be a non-empty object")
                prop_ok = False
                break
            if not any(k in prop_spec for k in ("type", "enum", "anyOf", "oneOf", "$ref")):
                errors.append(f"tool[{idx}] ({name}): property {prop_name!r} missing JSON schema type/enum")
                prop_ok = False
                break
        if not prop_ok:
            continue

        req_fields = params.get("required")
        if req_fields is not None:
            if not isinstance(req_fields, (list, tuple)) or any(not isinstance(r, str) or not r for r in req_fields):
                errors.append(f"tool[{idx}] ({name}): parameters.required must be a list of non-empty strings")
                continue
            missing_req = [r for r in req_fields if r not in props]
            if missing_req:
                errors.append(f"tool[{idx}] ({name}): required keys missing from properties: {missing_req}")
                continue

        # Verify strict JSON serializability (no NaN/Infinity/unserializable Python objects)
        try:
            dumped = json.dumps(raw_tool, allow_nan=False)
            json.loads(dumped)
        except Exception as exc:
            errors.append(f"tool[{idx}] ({name}): schema not strictly JSON serializable ({exc})")
            continue

        valid_count += 1

    if errors:
        return CanaryCheck(
            name="tool_schemas",
            status="FAIL",
            detail="; ".join(errors[:4]) + (f" (+{len(errors) - 4} more)" if len(errors) > 4 else ""),
            metrics={"total": len(tool_schemas), "valid": valid_count, "errors": errors},
        )

    return CanaryCheck(
        name="tool_schemas",
        status="PASS",
        detail=f"{valid_count}/{len(tool_schemas)} builtin tool JSON parameter schemas valid & serializable",
        metrics={"total": len(tool_schemas), "valid": valid_count, "tools": sorted(seen_names)},
    )


def _check_output_policy(
    max_tokens: Optional[Any],
    request_config: Optional[Mapping[str, Any]],
    *,
    max_model_len: Optional[int] = None,
    prompt_est_tokens: int = 0,
    safety_margin_tokens: int = 1024,
) -> CanaryCheck:
    # Check banned thinking_token_budget keys first
    cfg = dict(request_config) if isinstance(request_config, Mapping) else {}
    banned_hits = _find_banned_budget_keys(cfg)
    if banned_hits:
        return CanaryCheck(
            name="output_policy",
            status="FAIL",
            detail=f"Banned thinking budget field(s) detected: {', '.join(banned_hits)} (ZERO thinking_token_budget allowed)",
            metrics={"banned_fields": banned_hits, "min_floor": MIN_THINKING_MAX_TOKENS},
        )

    # Extract effective requested max_tokens from explicit arg or request_config
    raw_mt = max_tokens
    if raw_mt is None:
        raw_mt = cfg.get("max_tokens", cfg.get("max_completion_tokens", DEFAULT_THINKING_MAX_TOKENS))
    try:
        req_mt = int(raw_mt)
    except (TypeError, ValueError):
        return CanaryCheck(
            name="output_policy",
            status="FAIL",
            detail=f"Invalid max_tokens={raw_mt!r}; expected integer >= {MIN_THINKING_MAX_TOKENS}",
            metrics={"max_tokens": raw_mt, "min_floor": MIN_THINKING_MAX_TOKENS},
        )

    # Also catch sandbagging inside request_config even if outer max_tokens passed
    for cfg_key in ("max_tokens", "max_completion_tokens"):
        if cfg_key in cfg and cfg[cfg_key] is not None:
            try:
                cfg_val = int(cfg[cfg_key])
            except (TypeError, ValueError):
                return CanaryCheck(
                    name="output_policy",
                    status="FAIL",
                    detail=f"Invalid {cfg_key}={cfg[cfg_key]!r} in request config",
                    metrics={"field": cfg_key, "value": cfg[cfg_key]},
                )
            if cfg_val < MIN_THINKING_MAX_TOKENS:
                return CanaryCheck(
                    name="output_policy",
                    status="FAIL",
                    detail=(
                        f"Sandbagging cap rejected: request_config.{cfg_key}={cfg_val} "
                        f"< hard floor {MIN_THINKING_MAX_TOKENS} (default {DEFAULT_THINKING_MAX_TOKENS})"
                    ),
                    metrics={"max_tokens": cfg_val, "min_floor": MIN_THINKING_MAX_TOKENS},
                )

    if req_mt < MIN_THINKING_MAX_TOKENS:
        return CanaryCheck(
            name="output_policy",
            status="FAIL",
            detail=(
                f"Sandbagging cap rejected: max_tokens={req_mt} < hard floor "
                f"{MIN_THINKING_MAX_TOKENS} (standing default {DEFAULT_THINKING_MAX_TOKENS})"
            ),
            metrics={
                "max_tokens": req_mt,
                "requested_default": DEFAULT_THINKING_MAX_TOKENS,
                "max_model_len": max_model_len,
                "min_floor": MIN_THINKING_MAX_TOKENS,
            },
        )

    # Apply dynamic max_model_len context-fit clamp: min(262_144, max_model_len - prompt_est - 1024)
    if max_model_len is not None and int(max_model_len) > 0:
        try:
            eff_mt = compute_effective_max_tokens(
                req_mt,
                max_model_len=int(max_model_len),
                prompt_est_tokens=prompt_est_tokens,
                safety_margin_tokens=safety_margin_tokens,
                strict_floor=True,
            )
        except ValueError:
            # `max_tokens` itself is not too small, that was looked at above: the model is. Most people's cards hold no more,
            # so KVDeck starts and says what there is, instead of refusing.
            eff_mt = compute_effective_max_tokens(
                req_mt,
                max_model_len=int(max_model_len),
                prompt_est_tokens=prompt_est_tokens,
                safety_margin_tokens=safety_margin_tokens,
                strict_floor=False,
            )
            return CanaryCheck(
                name="output_policy",
                status="WARN",
                detail=small_model_line(max_model_len, safety_margin_tokens) or f"This model holds {int(max_model_len):,} tokens in all, and the question is long",
                metrics={
                    "max_tokens": eff_mt,
                    "effective_max_tokens": eff_mt,
                    "requested_max_tokens": req_mt,
                    "requested_default": DEFAULT_THINKING_MAX_TOKENS,
                    "max_model_len": int(max_model_len),
                    "prompt_est_tokens": int(prompt_est_tokens),
                    "min_floor": MIN_THINKING_MAX_TOKENS,
                },
            )
        return CanaryCheck(
            name="output_policy",
            status="PASS",
            detail=(
                f"effective_max_tokens={eff_mt} (context-fitted to max_model_len={int(max_model_len)}, "
                f"requested_default={DEFAULT_THINKING_MAX_TOKENS}, floor>={MIN_THINKING_MAX_TOKENS}), "
                "zero thinking_token_budget"
            ),
            metrics={
                "max_tokens": eff_mt,
                "effective_max_tokens": eff_mt,
                "requested_max_tokens": req_mt,
                "requested_default": DEFAULT_THINKING_MAX_TOKENS,
                "max_model_len": int(max_model_len),
                "prompt_est_tokens": int(prompt_est_tokens),
                "min_floor": MIN_THINKING_MAX_TOKENS,
            },
        )

    if req_mt < DEFAULT_THINKING_MAX_TOKENS:
        return CanaryCheck(
            name="output_policy",
            status="WARN",
            detail=f"max_tokens={req_mt} meets 64k floor ({MIN_THINKING_MAX_TOKENS}) but below 256k default ({DEFAULT_THINKING_MAX_TOKENS})",
            metrics={
                "max_tokens": req_mt,
                "effective_max_tokens": req_mt,
                "requested_default": DEFAULT_THINKING_MAX_TOKENS,
                "max_model_len": None,
                "min_floor": MIN_THINKING_MAX_TOKENS,
            },
        )

    return CanaryCheck(
        name="output_policy",
        status="PASS",
        detail=f"max_tokens={req_mt} (>= {DEFAULT_THINKING_MAX_TOKENS} standing default), zero thinking_token_budget",
        metrics={
            "max_tokens": req_mt,
            "effective_max_tokens": req_mt,
            "requested_default": DEFAULT_THINKING_MAX_TOKENS,
            "max_model_len": None,
            "min_floor": MIN_THINKING_MAX_TOKENS,
        },
    )


def _check_url_policy(url: str, *, allow_remote_url: bool, label: str = "backend") -> CanaryCheck:
    norm = normalize_backend_url(url)
    scope, err = classify_url_network_scope(norm)
    if err is not None:
        return CanaryCheck(
            name=f"{label}_url_policy",
            status="FAIL",
            detail=f"Invalid {label} URL {url!r}: {err}",
            metrics={"url": norm, "scope": scope},
        )
    if scope in ("loopback", "private_lan"):
        return CanaryCheck(
            name=f"{label}_url_policy",
            status="PASS",
            detail=f"{norm} verified as {scope}",
            metrics={"url": norm, "scope": scope},
        )
    if allow_remote_url:
        return CanaryCheck(
            name=f"{label}_url_policy",
            status="WARN",
            detail=f"{norm} is remote (explicitly permitted via allow_remote_url=True)",
            metrics={"url": norm, "scope": scope, "remote_allowed": True},
        )
    return CanaryCheck(
        name=f"{label}_url_policy",
        status="FAIL",
        detail=f"Non-loopback/non-private remote {label} URL rejected by default policy: {norm}",
        metrics={"url": norm, "scope": scope, "remote_allowed": False},
    )


def run_boot_canary(
    backend: Optional[str] = "auto",
    *,
    sidecar_url: Optional[str] = None,
    max_tokens: Optional[Any] = DEFAULT_THINKING_MAX_TOKENS,
    request_config: Optional[Mapping[str, Any]] = None,
    tool_schemas: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_remote_url: bool = False,
    require_reachable: bool = True,
    require_sidecar: bool = False,
    timeout_s: float = DEFAULT_CANARY_TIMEOUT_S,
    env: Optional[Mapping[str, str]] = None,
    discovered_backend: Optional[DiscoveredBackend] = None,
    prompt_est_tokens: int = 0,
    max_model_len: Optional[int] = None,
) -> BootCanaryReport:
    """Execute Sensor #1 — 3-Second Anti-Sandbagging Boot Canary."""
    t0 = time.monotonic()
    budget_s = max(0.25, min(float(timeout_s), DEFAULT_CANARY_TIMEOUT_S))
    deadline = t0 + budget_s
    checks: list[CanaryCheck] = []

    # 1. Builtin tool JSON parameter schema validation (< 0.5 ms)
    eff_schemas = DEFAULT_BUILTIN_TOOL_SCHEMAS if tool_schemas is None else tool_schemas
    schema_chk = validate_tool_schemas(eff_schemas)

    # 2. Backend discovery + URL policy check (so we know server's max_model_len before output_policy check!)
    rem_for_backend = max(0.15, min(2.0, deadline - time.monotonic()))
    url_checks: list[CanaryCheck] = []
    if discovered_backend is not None:
        disc = discovered_backend
        url_checks.append(_check_url_policy(disc.url, allow_remote_url=allow_remote_url, label="backend"))
    else:
        raw_b = str(backend or "auto").strip()
        if raw_b and raw_b.lower() != "auto":
            url_chk = _check_url_policy(raw_b, allow_remote_url=allow_remote_url, label="backend")
            url_checks.append(url_chk)
            if url_chk.status == "FAIL":
                policy_chk = _check_output_policy(
                    max_tokens,
                    request_config,
                    max_model_len=max_model_len,
                    prompt_est_tokens=prompt_est_tokens,
                )
                checks.extend([policy_chk, schema_chk, *url_checks])
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                eff_mt = int(policy_chk.metrics.get("effective_max_tokens") or policy_chk.metrics.get("max_tokens") or 0) if isinstance(policy_chk.metrics.get("max_tokens"), int) else 0
                badge = f"[CANARY FAIL | url_policy | {elapsed_ms:.0f}ms]"
                return BootCanaryReport(
                    ok=False,
                    status="FAIL",
                    backend_url=normalize_backend_url(raw_b),
                    backend_kind="unreachable",
                    backend_tier="text_api",
                    reachable=False,
                    capabilities={"has_kvb": False, "supports_lightning_5m": False, "universal_tier0": True, "max_model_len": max_model_len},
                    max_tokens=eff_mt,
                    requested_default=DEFAULT_THINKING_MAX_TOKENS,
                    max_model_len=max_model_len,
                    effective_max_tokens=eff_mt,
                    checks=tuple(checks),
                    elapsed_ms=elapsed_ms,
                    badge=badge,
                )
            disc = discover_backend(raw_b, env=env, timeout_s=rem_for_backend)
        else:
            disc = discover_backend("auto", env=env, timeout_s=rem_for_backend)
            url_checks.append(_check_url_policy(disc.url, allow_remote_url=allow_remote_url, label="backend"))

    eff_max_model_len = max_model_len if max_model_len is not None else disc.max_model_len

    # 3. Output ceiling & banned thinking_token_budget check (context-fitted to max_model_len >= 65536)
    policy_chk = _check_output_policy(
        max_tokens,
        request_config,
        max_model_len=eff_max_model_len,
        prompt_est_tokens=prompt_est_tokens,
    )
    checks.append(policy_chk)
    checks.append(schema_chk)
    checks.extend(url_checks)

    # 4. Backend reachability & capability check
    if disc.reachable:
        tier_label = "KV-native + .kvb" if disc.has_kvb else "Tier-0 Universal OpenAI-compat"
        ctx_suffix = f", max_model_len={eff_max_model_len}" if eff_max_model_len else ""
        checks.append(
            CanaryCheck(
                name="backend_reachability",
                status="PASS",
                detail=(
                    f"{disc.url} reachable ({disc.kind}, {tier_label}{ctx_suffix}, "
                    f"models={len(disc.models)}, {disc.latency_ms:.1f}ms)"
                ),
                metrics={
                    "url": disc.url,
                    "kind": disc.kind,
                    "tier": disc.tier,
                    "models": list(disc.models),
                    "max_model_len": eff_max_model_len,
                    "latency_ms": round(disc.latency_ms, 2),
                },
            )
        )
    else:
        checks.append(
            CanaryCheck(
                name="backend_reachability",
                status="FAIL" if require_reachable else "WARN",
                detail=f"{disc.url} unreachable ({disc.error or 'no response'})",
                metrics={"url": disc.url, "kind": disc.kind, "error": disc.error},
            )
        )

    # 5. Optional sidecar check
    sidecar_info: Optional[dict[str, Any]] = None
    if sidecar_url:
        sc_url_chk = _check_url_policy(sidecar_url, allow_remote_url=allow_remote_url, label="sidecar")
        checks.append(sc_url_chk)
        if sc_url_chk.status != "FAIL":
            rem_sc = max(0.1, min(0.8, deadline - time.monotonic()))
            sc_disc = discover_sidecar(sidecar_url, env=env, timeout_s=rem_sc)
            if sc_disc is not None:
                sidecar_info = sc_disc.to_dict()
                checks.append(
                    CanaryCheck(
                        name="sidecar_reachability",
                        status="PASS" if sc_disc.reachable else ("FAIL" if require_sidecar else "WARN"),
                        detail=(
                            f"Sidecar {sc_disc.url} reachable ({sc_disc.kind}, {sc_disc.latency_ms:.1f}ms)"
                            if sc_disc.reachable
                            else f"Sidecar {sc_disc.url} unreachable ({sc_disc.error or 'no response'})"
                        ),
                        metrics={
                            "url": sc_disc.url,
                            "reachable": sc_disc.reachable,
                            "kind": sc_disc.kind,
                            "max_model_len": sc_disc.max_model_len,
                        },
                    )
                )

    has_fail = any(c.status == "FAIL" for c in checks)
    has_warn = any(c.status == "WARN" for c in checks)
    overall: CanaryStatus = "FAIL" if has_fail else ("WARN" if has_warn else "PASS")
    ok = not has_fail

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    raw_eff_mt = policy_chk.metrics.get("effective_max_tokens", policy_chk.metrics.get("max_tokens"))
    eff_mt = int(raw_eff_mt) if isinstance(raw_eff_mt, int) else 0
    mt_label = f"{eff_mt // 1024}k" if eff_mt >= 1024 else str(eff_mt)
    tool_valid = int(schema_chk.metrics.get("valid") or 0)
    tool_total = int(schema_chk.metrics.get("total") or 0)

    if ok:
        ctx_badge = f" ctx={eff_max_model_len // 1024}k" if eff_max_model_len and eff_max_model_len >= 1024 else ""
        badge = (
            f"[CANARY {overall} | {disc.kind} ({disc.tier}) | "
            f"eff_max={mt_label}{ctx_badge} | tools:{tool_valid}/{tool_total} | {elapsed_ms:.0f}ms]"
        )
    else:
        fail_names = ",".join(c.name for c in checks if c.status == "FAIL")
        badge = f"[CANARY FAIL | {fail_names} | {disc.kind} | {elapsed_ms:.0f}ms]"

    capabilities = {
        "kind": disc.kind,
        "tier": disc.tier,
        "has_kvb": disc.has_kvb,
        "supports_lightning_5m": disc.supports_lightning_5m,
        "supports_reasoning_effort": disc.supports_reasoning_effort,
        "universal_tier0": disc.universal_tier0,
        "models": list(disc.models),
        "default_model": disc.default_model,
        "max_model_len": eff_max_model_len,
        "requested_default": DEFAULT_THINKING_MAX_TOKENS,
        "effective_max_tokens": eff_mt,
    }

    return BootCanaryReport(
        ok=ok,
        status=overall,
        backend_url=disc.url,
        backend_kind=disc.kind,
        backend_tier=disc.tier,
        reachable=disc.reachable,
        capabilities=capabilities,
        max_tokens=eff_mt,
        requested_default=DEFAULT_THINKING_MAX_TOKENS,
        max_model_len=eff_max_model_len,
        effective_max_tokens=eff_mt,
        checks=tuple(checks),
        elapsed_ms=elapsed_ms,
        badge=badge,
        sidecar=sidecar_info,
    )
