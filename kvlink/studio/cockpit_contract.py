"""Single-Source Versioned Cockpit WebMCP & HTTP Contract (`cockpit.*`, v1.0.0)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

COCKPIT_MANIFEST_VERSION = "1.0.0"
COCKPIT_NAMESPACE = "cockpit"

APPROVED_RENDER_TEMPLATES: tuple[str, ...] = (
    "h3_critical_render",
    "h3_ab_comparison",
    "t214_temporal_upscale",
    "silicon_gate_replay",
)
VALID_INBOX_CHOICES: tuple[str, ...] = ("accept", "reject", "defer")
VALID_MEDIA_VERDICTS: tuple[str, ...] = ("pass", "fail", "flag")
VALID_BRIDGE_DISPOSITIONS: tuple[str, ...] = ("acted", "declined", "superseded", "deferred")
VALID_QUEUE_TIERS: tuple[str, ...] = ("P0_CRITICAL", "P1_HIGH", "P2_NORMAL", "P3_OPPORTUNISTIC")
VALID_PROVENANCES: tuple[str, ...] = (
    "live_render",
    "silicon_gate",
    "real_etm_git",
    "real_etm_replay",
    "prod_code",
    "local_flywheel",
    "human_gate",
)

_THINK_CLOSED_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ORDINAL_RE = re.compile(r"^#([1-9][0-9]{0,3})$")


def sanitize_spoken_summary(text: Any, *, max_words: int = 120) -> str:
    """Scrub `<think>` traces and HTML tags, yielding bounded plain speech text."""
    raw = str(text if text is not None else "")
    if not raw:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", raw)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _THINK_STRAY_CLOSE_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_words > 0:
        words = cleaned.split(" ")
        if len(words) > max_words:
            cleaned = " ".join(words[:max_words]).rstrip(".,;:") + "..."
    return cleaned


def build_cockpit_envelope(
    data: Any,
    *,
    revision: str = "",
    observed_utc: Optional[str] = None,
    stale: bool = False,
    spoken_summary: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a standardized success envelope for Cockpit JSON operations."""
    env: dict[str, Any] = {
        "ok": True,
        "revision": str(revision or ""),
        "observed_utc": observed_utc,
        "stale": bool(stale),
        "spoken_summary": sanitize_spoken_summary(spoken_summary),
        "data": data,
    }
    if extra:
        for k, v in extra.items():
            if k not in env:
                env[k] = v
    return env


def build_cockpit_error(
    error_code: str,
    message: str,
    *,
    recovery_hint: str = "",
    candidates: Optional[Sequence[Mapping[str, Any]]] = None,
    spoken_summary: Optional[str] = None,
    revision: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a self-correcting error body preserving legacy `code` & `error`."""
    clean_code = str(error_code or "COCKPIT_ERROR").strip().upper()
    clean_msg = sanitize_spoken_summary(message, max_words=80)
    clean_hint = sanitize_spoken_summary(recovery_hint, max_words=60)
    spoken = spoken_summary if spoken_summary is not None else f"{clean_msg} {clean_hint}".strip()
    body: dict[str, Any] = {
        "ok": False,
        "code": clean_code,
        "error_code": clean_code,
        "error": clean_msg,
        "recovery_hint": clean_hint,
        "candidates": [dict(c) for c in (candidates or [])[:3]],
        "spoken_summary": sanitize_spoken_summary(spoken, max_words=80),
    }
    if revision:
        body["revision"] = str(revision)
    if extra:
        for k, v in extra.items():
            if k not in body:
                body[k] = v
    return body


def _s(max_len: int = 160, *, min_len: int = 1, enum: Optional[Sequence[str]] = None) -> dict[str, Any]:
    p: dict[str, Any] = {"type": "string", "minLength": min_len, "maxLength": max_len}
    if enum is not None:
        p["enum"] = list(enum)
    return p


def _i(lo: int, hi: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": lo, "maximum": hi}


def _n(lo: float, hi: float) -> dict[str, Any]:
    return {"type": "number", "minimum": lo, "maximum": hi}


def _b() -> dict[str, Any]:
    return {"type": "boolean"}


def _obj(props: dict[str, Any], *, required: Optional[Sequence[str]] = None, one_of: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    sch: dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": props}
    if required:
        sch["required"] = list(required)
    if one_of:
        sch["oneOf"] = one_of
    return sch


def _build_tool_definitions() -> tuple[dict[str, Any], ...]:
    """Return the canonical 11 `cockpit.*` tool definitions."""
    return (
        {
            "name": "cockpit.briefing",
            "description": "Return a dated, bounded spoken cockpit briefing with omissions and list handles.",
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj({"depth": _s(16, enum=("glance", "full")), "provider_id": _s(64)}),
        },
        {
            "name": "cockpit.focus_view",
            "description": (
                "Open one of KVDeck's own panels for the user, or focus a scoped item. Use it when asked to open or show one. "
                "door: code = code editor, canvas = 3D bus, arena = live compare, kb = tools and packs, mission_control, chat."
            ),
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj({
                "door": _s(32, enum=("mission_control", "voice", "chat", "code", "canvas", "arena", "kb")),
                "mode": _s(16, enum=("compact", "console", "media")),
                "focus_ref": _s(160),
                "list_id": _s(128),
                "list_revision": _s(64),
                "provider_id": _s(64),
            }),
        },
        {
            "name": "cockpit.list_inbox",
            "description": "List waiting-on-human items with scoped #1..#N slot_refs. Read-only; never acks.",
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj({
                "include_resolved": _b(),
                "include_deferred": _b(),
                "detail": _s(16, enum=("brief", "full")),
                "provider_id": _s(64),
                "cursor": _s(128),
                "limit": _i(1, 50),
            }),
        },
        {
            "name": "cockpit.resolve_inbox",
            "description": "Resolve a pending human gate (accept|reject|defer) with confirmation and idempotency.",
            "risk": "mutate",
            "default_tier": "confirm",
            "inputSchema": _obj(
                {
                    "ref": _s(160), "decision_id": _s(160), "choice": _s(16, enum=VALID_INBOX_CHOICES),
                    "rationale": _s(512, min_len=0), "provider_id": _s(64), "list_id": _s(128),
                    "list_revision": _s(64), "if_revision": _s(64), "item_version": _s(128),
                    "evidence_sha256": _s(64, min_len=64), "idempotency_key": _s(128), "dry_run": _b(),
                },
                required=("choice", "rationale"),
            ),
        },
        {
            "name": "cockpit.inspect_media",
            "description": "Inspect media metrics and identity; contact sheet and playback require explicit flags.",
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj(
                {
                    "artifact_ref": _s(160), "comparison_id": _s(128), "include_contact_sheet": _b(),
                    "play": _b(), "provider_id": _s(64), "list_id": _s(128), "list_revision": _s(64),
                },
                required=("artifact_ref",),
            ),
        },
        {
            "name": "cockpit.rate_media",
            "description": "Record a sha256-bound media rating (pass|fail|flag); never authorizes a merge gate.",
            "risk": "mutate",
            "default_tier": "confirm",
            "inputSchema": _obj(
                {
                    "artifact_id": _s(160), "evidence_sha256": _s(64, min_len=64),
                    "verdict": _s(16, enum=VALID_MEDIA_VERDICTS),
                    "tags": {"type": "array", "maxItems": 12, "items": _s(48)},
                    "note": _s(512, min_len=0), "comparison_id": _s(128),
                    "companion_sha256": _s(64, min_len=64), "idempotency_key": _s(128),
                    "provider_id": _s(64), "dry_run": _b(),
                },
                required=("artifact_id", "evidence_sha256", "verdict"),
            ),
        },
        {
            "name": "cockpit.list_queue",
            "description": "List lane-scoped queue items with pause state, running IDs, eligibility, and skip reasons.",
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj({
                "lane": _s(64), "tier": _s(32, enum=VALID_QUEUE_TIERS),
                "include_done": _b(), "detail": _s(16, enum=("brief", "full")), "provider_id": _s(64),
            }),
        },
        {
            "name": "cockpit.reprioritize_item",
            "description": "Discriminated queue control union: bump, cancel_queued, pause/resume dispatch, or add_render.",
            "risk": "mutate",
            "default_tier": "confirm",
            "inputSchema": _obj(
                {
                    "action": _s(32, enum=("bump", "add_render", "pause_new_dispatch", "resume_dispatch", "cancel_queued")),
                    "ref": _s(160), "item_id": _s(160), "lane": _s(64),
                    "tier": _s(32, enum=VALID_QUEUE_TIERS), "score": _i(0, 1000), "title": _s(200),
                    "template": _s(64, enum=APPROVED_RENDER_TEMPLATES), "provenance": _s(32, enum=VALID_PROVENANCES),
                    "ram_gb": _n(0.0, 256.0), "vram_gb": _n(0.0, 192.0),
                    "depends_on": {"type": "array", "maxItems": 16, "items": _s(160)},
                    "notes": _s(512, min_len=0), "provider_id": _s(64), "list_id": _s(128),
                    "list_revision": _s(64), "if_revision": _s(64), "item_version": _s(128),
                    "idempotency_key": _s(128), "dry_run": _b(),
                },
                required=("action",),
                one_of=[
                    {"properties": {"action": {"const": "bump"}}},
                    {"properties": {"action": {"const": "cancel_queued"}}},
                    {"properties": {"action": {"const": "pause_new_dispatch"}}, "required": ["action", "lane"]},
                    {"properties": {"action": {"const": "resume_dispatch"}}, "required": ["action", "lane"]},
                    {"properties": {"action": {"const": "add_render"}}, "required": ["action", "title", "lane", "template", "provenance"]},
                ],
            ),
        },
        {
            "name": "cockpit.mount_l0_brick",
            "description": "Confirm and mount the active Mission Control L0 frontier brick (< 2k tok) into KV-as-RAM. tier: T1 = among the files, T2 = last, right before the question.",
            "risk": "mutate",
            "default_tier": "confirm",
            "inputSchema": _obj({
                "provider_id": _s(64), "tier": _s(8, enum=("T1", "T2")),
                "expected_sha256": _s(64, min_len=64), "expected_bus_revision": _i(0, 10_000_000),
                "destination": _s(128), "idempotency_key": _s(128), "dry_run": _b(),
            }),
        },
        {
            "name": "cockpit.agent_bridge",
            "description": "Read bridge status (auto) or submit ack/follow_up/steer/interrupt (confirm).",
            "risk": "mutate",
            "default_tier": "confirm",
            "action_risks": {
                "status": {"risk": "read_ui", "tier": "auto"},
                "ack": {"risk": "mutate", "tier": "confirm"},
                "follow_up": {"risk": "mutate", "tier": "confirm"},
                "steer": {"risk": "mutate", "tier": "confirm"},
                "interrupt": {"risk": "mutate", "tier": "confirm"},
            },
            "inputSchema": _obj(
                {
                    "action": _s(24, enum=("status", "ack", "follow_up", "steer", "interrupt")),
                    "target": _s(64), "msg_id": _s(64), "seq": _i(1, 10_000_000),
                    "content_digest": _s(64, min_len=64), "disposition": _s(24, enum=VALID_BRIDGE_DISPOSITIONS),
                    "note": _s(512, min_len=0), "worker_id": _s(128), "task_id": _s(160),
                    "generation": _i(0, 10_000_000), "limit": _i(1, 50), "cursor": _s(128),
                    "provider_id": _s(64), "idempotency_key": _s(128), "dry_run": _b(),
                },
                required=("action",),
                one_of=[
                    {"properties": {"action": {"const": "status"}}},
                    {"properties": {"action": {"const": "ack"}}, "required": ["action", "msg_id", "seq", "content_digest", "disposition"]},
                    {"properties": {"action": {"const": "follow_up"}}, "required": ["action", "target", "note"]},
                    {"properties": {"action": {"const": "steer"}}, "required": ["action", "target", "note"]},
                    {"properties": {"action": {"const": "interrupt"}}, "required": ["action", "target", "note"]},
                ],
            ),
        },
        {
            "name": "cockpit.trace_retro",
            "description": "Return bounded retro history pages and parent/dependency lineage for a task.",
            "risk": "read_ui",
            "default_tier": "auto",
            "inputSchema": _obj({
                "task_ref": _s(160), "task_id": _s(160), "last": _i(1, 100),
                "cursor": _s(128), "provider_id": _s(64),
            }),
        },
    )


COCKPIT_TOOLS: tuple[dict[str, Any], ...] = _build_tool_definitions()
COCKPIT_TOOL_MAP: dict[str, dict[str, Any]] = {t["name"]: t for t in COCKPIT_TOOLS}
COCKPIT_TOOL_NAMES: tuple[str, ...] = tuple(t["name"] for t in COCKPIT_TOOLS)


def told_to_chat(tool: Mapping[str, Any], work_list: bool) -> Optional[Mapping[str, Any]]:
    """What the chat hears of this tool of the page; None: nothing. All of `cockpit.*` is about a work list (`mission_control_plugin`), and most
    projects have none. For these one is left, with one argument: it opens the panels of KVDeck."""
    name = str(tool.get("name") or "")
    if work_list or not name.startswith(f"{COCKPIT_NAMESPACE}."):
        return tool
    if name != "cockpit.focus_view":
        return None
    schema = tool.get("inputSchema") or {}
    return {**tool, "inputSchema": {**schema, "properties": {k: v for k, v in (schema.get("properties") or {}).items() if k == "door"}}}


def get_cockpit_manifest(*, capabilities: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Return the versioned single-source Cockpit manifest served to browser & kernel."""
    return {
        "ok": True,
        "manifest_version": COCKPIT_MANIFEST_VERSION,
        "namespace": COCKPIT_NAMESPACE,
        "tool_count": len(COCKPIT_TOOLS),
        "tools": [dict(t) for t in COCKPIT_TOOLS],
        "capabilities": dict(capabilities or {}),
    }


def _validate_value(key: str, val: Any, spec: Mapping[str, Any]) -> Optional[str]:
    ptype = spec.get("type")
    if ptype == "boolean":
        return None if isinstance(val, bool) else f"Field '{key}' must be a strict boolean"
    if ptype == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return f"Field '{key}' must be an integer"
        if ("minimum" in spec and val < spec["minimum"]) or ("maximum" in spec and val > spec["maximum"]):
            return f"Field '{key}' out of bounds [{spec.get('minimum')}, {spec.get('maximum')}]"
        return None
    if ptype == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"Field '{key}' must be a number"
        if ("minimum" in spec and float(val) < float(spec["minimum"])) or ("maximum" in spec and float(val) > float(spec["maximum"])):
            return f"Field '{key}' out of bounds [{spec.get('minimum')}, {spec.get('maximum')}]"
        return None
    if ptype == "string":
        if not isinstance(val, str):
            return f"Field '{key}' must be a string"
        if ("minLength" in spec and len(val) < int(spec["minLength"])) or ("maxLength" in spec and len(val) > int(spec["maxLength"])):
            return f"Field '{key}' length out of bounds"
        if "enum" in spec and val not in spec["enum"]:
            return f"Field '{key}' must be one of {spec['enum']}"
        if key in ("evidence_sha256", "companion_sha256", "expected_sha256", "content_digest") and not _HEX64_RE.match(val):
            return f"Field '{key}' must be a 64-char hex sha256 digest"
        return None
    if ptype == "array":
        if not isinstance(val, list):
            return f"Field '{key}' must be an array"
        if "maxItems" in spec and len(val) > int(spec["maxItems"]):
            return f"Field '{key}' exceeds maxItems ({spec['maxItems']})"
        item_spec = spec.get("items")
        if isinstance(item_spec, Mapping):
            for i, item in enumerate(val):
                err = _validate_value(f"{key}[{i}]", item, item_spec)
                if err:
                    return err
    return None


def validate_cockpit_tool_args(tool_name: str, args: Any) -> tuple[bool, Optional[str]]:
    """Strictly validate arguments against the canonical Cockpit tool schema."""
    tool = COCKPIT_TOOL_MAP.get(str(tool_name or "").strip())
    if tool is None:
        return False, f"Unknown cockpit tool: {tool_name!r}"
    if not isinstance(args, Mapping):
        return False, "Tool arguments must be a JSON object"
    schema = tool["inputSchema"]
    props: Mapping[str, Any] = schema.get("properties") or {}
    for k in args.keys():
        if k not in props:
            return False, f"Unknown field '{k}' rejected (additionalProperties: false)"
    for req_k in schema.get("required") or []:
        if req_k not in args or args[req_k] is None:
            return False, f"Missing required field '{req_k}'"
    for k, v in args.items():
        err = _validate_value(k, v, props[k])
        if err:
            return False, err

    if tool_name == "cockpit.resolve_inbox" and not (args.get("ref") or args.get("decision_id")):
        return False, "Either 'ref' or 'decision_id' is required"
    if tool_name == "cockpit.reprioritize_item":
        act = args.get("action")
        if act in ("bump", "cancel_queued") and not (args.get("ref") or args.get("item_id")):
            return False, f"Action '{act}' requires 'ref' or 'item_id'"
        if act in ("pause_new_dispatch", "resume_dispatch") and not args.get("lane"):
            return False, f"Action '{act}' requires 'lane'"
        if act == "add_render":
            for fld in ("title", "lane", "template", "provenance"):
                if not args.get(fld):
                    return False, f"Action 'add_render' requires '{fld}'"
    elif tool_name == "cockpit.agent_bridge":
        act = args.get("action")
        if act == "ack":
            for fld in ("msg_id", "seq", "content_digest", "disposition"):
                if args.get(fld) is None:
                    return False, f"Action 'ack' requires '{fld}'"
        elif act in ("follow_up", "steer", "interrupt"):
            for fld in ("target", "note"):
                if not args.get(fld):
                    return False, f"Action '{act}' requires '{fld}'"
    return True, None


def resolve_cockpit_action_risk(tool_name: str, args: Optional[Mapping[str, Any]] = None) -> dict[str, str]:
    """Derive action-specific risk/tier strictly from validated arguments."""
    name = str(tool_name or "").strip()
    tool = COCKPIT_TOOL_MAP.get(name)
    if tool is None:
        return {"risk": "mutate", "tier": "confirm", "reason": "unknown_cockpit_tool"}
    if name == "cockpit.agent_bridge":
        if isinstance(args, Mapping) and args.get("action") == "status":
            valid, _ = validate_cockpit_tool_args(name, args)
            if valid:
                return {"risk": "read_ui", "tier": "auto", "reason": "validated_bridge_status_read"}
        return {"risk": "mutate", "tier": "confirm", "reason": "bridge_write_or_unvalidated"}
    return {
        "risk": str(tool.get("risk") or "mutate"),
        "tier": str(tool.get("default_tier") or "confirm"),
        "reason": "manifest_default",
    }


def _cand(item: Mapping[str, Any], idx: int, collection: str, provider_id: str, list_id: str, list_revision: str, id_keys: Sequence[str], title_key: str) -> dict[str, Any]:
    item_id = next((str(item.get(k) or "").strip() for k in id_keys if str(item.get(k) or "").strip()), "")
    return {
        "slot_ref": str(item.get("slot_ref") or f"#{idx}"),
        "id": item_id,
        "title": sanitize_spoken_summary(item.get(title_key) or item_id, max_words=20),
        "collection": collection,
        "provider_id": provider_id,
        "list_id": list_id,
        "list_revision": list_revision,
    }


def resolve_scoped_ordinal(
    ref: str,
    items: Sequence[Mapping[str, Any]],
    *,
    collection: str,
    provider_id: str,
    list_id: str,
    list_revision: str,
    expected_list_id: Optional[str] = None,
    expected_list_revision: Optional[str] = None,
    expected_provider_id: Optional[str] = None,
    id_keys: tuple[str, ...] = ("decision_id", "id", "artifact_id", "task_id"),
    title_key: str = "title",
) -> dict[str, Any]:
    """Resolve `#1..#N` or canonical ID strictly against `(collection, provider_id, list_id, list_revision)`."""
    cleaned_ref = str(ref or "").strip()
    candidates = [_cand(it, i + 1, collection, provider_id, list_id, list_revision, id_keys, title_key) for i, it in enumerate(items[:3])]
    if not cleaned_ref:
        return {"ok": False, "status_code": 400, **build_cockpit_error("MISSING_REF", "Reference is required.", recovery_hint="Specify a canonical ID or scoped #N slot_ref.", candidates=candidates)}

    m = _ORDINAL_RE.match(cleaned_ref)
    if m is not None:
        if expected_provider_id and str(expected_provider_id).strip() != provider_id:
            return {"ok": False, "status_code": 409, **build_cockpit_error("REVISION_CHANGED", f"Ordinal {cleaned_ref} belongs to a different provider.", recovery_hint="Refresh and reselect from current candidates.", candidates=candidates, revision=list_revision)}
        if not expected_list_id or not expected_list_revision or expected_list_id != list_id or expected_list_revision != list_revision:
            return {"ok": False, "status_code": 409, **build_cockpit_error("REVISION_CHANGED", f"List '{collection}' changed; refusing stale ordinal {cleaned_ref}.", recovery_hint="Review updated candidates and reselect explicitly.", candidates=candidates, revision=list_revision)}
        idx = int(m.group(1)) - 1
        if idx < 0 or idx >= len(items):
            return {"ok": False, "status_code": 409, **build_cockpit_error("REVISION_CHANGED", f"Ordinal {cleaned_ref} is out of range ({len(items)} items).", recovery_hint="Choose one of the listed candidates.", candidates=candidates, revision=list_revision)}
        return {"ok": True, "status_code": 200, "slot_ref": f"#{idx + 1}", "item": dict(items[idx]), "collection": collection, "provider_id": provider_id, "list_id": list_id, "list_revision": list_revision}

    for idx, it in enumerate(items):
        if any(str(it.get(k) or "").strip() == cleaned_ref for k in id_keys):
            return {"ok": True, "status_code": 200, "slot_ref": str(it.get("slot_ref") or f"#{idx + 1}"), "item": dict(it), "collection": collection, "provider_id": provider_id, "list_id": list_id, "list_revision": list_revision}

    low = cleaned_ref.lower()
    partial = [_cand(it, i + 1, collection, provider_id, list_id, list_revision, id_keys, title_key) for i, it in enumerate(items) if low in str(it.get(title_key) or "").lower()]
    if len(partial) > 1:
        return {"ok": False, "status_code": 409, **build_cockpit_error("AMBIGUOUS_REF", f"Reference {cleaned_ref!r} matches multiple items.", recovery_hint="Select an exact ID or scoped #N slot_ref.", candidates=partial[:3], revision=list_revision)}
    return {"ok": False, "status_code": 404, **build_cockpit_error("ITEM_NOT_FOUND", f"No item matching {cleaned_ref!r} in {collection}.", recovery_hint="Refresh the list and pick a current candidate.", candidates=candidates, revision=list_revision)}
