"""Composable, Versioned, Forkable Memory Core (`.kvcore/`) & Dual-Session Runner.

Implements the first-class 4-layer content-addressed `.kvcore/` OS primitive on top of
KVDeck Studio's Seam 1 + Seam 2 subsystems (`AutoRouterV2`, `HippocampalIndex`,
`WorkspaceCoWTracker`, `ContextLifecycleManager`, `AgentTelemetryLog`,
`SessionReflectionEngine`) so agents and operators can save, fork, cross-compose,
diff, and side-by-side benchmark adapting Memory Cores with explicit "Soul / Basis +
Growth Inclination".

Bundle Layout (`<name>.kvcore/`):
  - `basis.json`        — Layer 1: `SoulBasis` (principles + `GrowthPolicy`)
  - `l3_events.jsonl`   — Layer 2a: Append-only chronological `CausalEvent` ledger
  - `l3_lessons.md`     — Layer 2b: Consolidated episodic lessons & invariants
  - `world_mounts.json` — Layer 3: `WorldMountState` (decoupled repo/workspace `.kvb` mounts)
  - `reflexes.json`     — Layer 4: `ReflexState` (Hebbian edges, CoW stats, routing counters, `step_t`)
  - `manifest.json`     — Content-addressed SHA-256 per-file & per-layer hashes, `core_sha256`,
                          and Git-like `parent_sha256` / `lineage` ancestry.

Pure Python stdlib, thread-safe, zero `torch` import at load time, and strictly enforces
Dylan's `max_tokens = 262,144` (256k) standing default / `65,536` (64k) hard floor.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    QWEN4_THINKING_SAMPLING,
)
from kvlink.studio.hippocampal_index import (
    DEFAULT_RECONSOLIDATION_BOOST,
    HippocampalIndex,
    VALID_SURPRISE_KINDS,
    canonical_ast_hash,
    extract_temporal_anchors,
)
from kvlink.studio.part_ids import mark_of
from kvlink.studio.reflection_engine import CANONICAL_MODE_IDS

# ---------------------------------------------------------------------------
# Constants & Validation Helpers
# ---------------------------------------------------------------------------

KVCORE_FORMAT_VERSION: str = "1.0.0"
DEFAULT_CORE_MAX_TOKENS: int = DEFAULT_THINKING_MAX_TOKENS  # 262,144 (256k)
HARD_FLOOR_CORE_MAX_TOKENS: int = MIN_THINKING_MAX_TOKENS  # 65,536 (64k)

VALID_EVENT_SOURCE_TAGS: tuple[str, ...] = (
    "file_edit",
    "wrap_75",
    "subagent_harvest",
    "reflection",
)

# Synaptic Tagging & Capture (Frey & Morris 1997 / STC-SHY-30R; VALID_SURPRISE_KINDS imported from hippocampal_index)
VALID_STC_STATES: tuple[str, ...] = ("provisional", "captured")
DEFAULT_STC_TTL_WRAPS: int = 3
DEFAULT_STC_TAG_TAU_TURNS: float = 5.0
DEFAULT_STC_CAUSAL_WINDOW: int = 5
DEFAULT_STC_CAPTURE_THRESHOLD: float = 0.25

LAYER_FILENAMES: tuple[str, ...] = (
    "basis.json",
    "l3_events.jsonl",
    "l3_lessons.md",
    "world_mounts.json",
    "reflexes.json",
)

_CANONICAL_MODE_SET: frozenset[str] = frozenset(CANONICAL_MODE_IDS)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NORM_TOKEN_RE = re.compile(r"[^a-z0-9_./:-]+")


class CoreIntegrityError(ValueError):
    """Raised when a `.kvcore/` bundle fails SHA-256 or structural integrity verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    return text.encode("utf-8")


def _compact_json_line(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sanitize_slug(raw: str, fallback: str = "core") -> str:
    name = str(raw or "").strip()
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("._-")
    if len(cleaned) > 96 or not name.isascii():  # else two names have one folder, and the second takes the place of the first
        return f"{cleaned[:80] or fallback}_{mark_of(name)}"
    return cleaned or fallback


def _enforce_core_max_tokens(max_tokens: Optional[int]) -> int:
    eff = DEFAULT_CORE_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if eff < HARD_FLOOR_CORE_MAX_TOKENS:
        raise ValueError(
            f"max_tokens={eff} violates thinking-model hard floor (>= {HARD_FLOOR_CORE_MAX_TOKENS}; "
            f"standing default {DEFAULT_CORE_MAX_TOKENS})"
        )
    return eff


def _validate_reflection_modes(modes: Sequence[str], field_name: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in modes:
        m = str(raw or "").strip().lower()
        if not m:
            continue
        if m not in _CANONICAL_MODE_SET:
            raise ValueError(
                f"{field_name} contains unknown reflection mode {m!r}; "
                f"expected subset of {sorted(_CANONICAL_MODE_SET)}"
            )
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _normalize_invariant_text(raw: str) -> str:
    s = str(raw or "").strip().lower()
    s = _NORM_TOKEN_RE.sub(" ", s)
    return " ".join(s.split())


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 1.0
    return float(len(set_a & set_b)) / float(len(union))


def _distribution_tv_divergence(counts_a: Mapping[str, int], counts_b: Mapping[str, int]) -> float:
    """Total-variation distance in [0.0, 1.0] between two non-negative count distributions."""
    keys = set(counts_a.keys()) | set(counts_b.keys())
    if not keys:
        return 0.0
    tot_a = sum(max(0, int(counts_a.get(k, 0))) for k in keys)
    tot_b = sum(max(0, int(counts_b.get(k, 0))) for k in keys)
    if tot_a == 0 and tot_b == 0:
        return 0.0
    if tot_a == 0 or tot_b == 0:
        return 1.0
    l1 = 0.0
    for k in keys:
        pa = float(max(0, int(counts_a.get(k, 0)))) / float(tot_a)
        pb = float(max(0, int(counts_b.get(k, 0)))) / float(tot_b)
        l1 += abs(pa - pb)
    return min(1.0, max(0.0, 0.5 * l1))


def _hebbian_edge_divergence(edges_a: Mapping[str, float], edges_b: Mapping[str, float]) -> float:
    """Normalized L1 divergence in [0.0, 1.0] across union of Hebbian co-activation edges."""
    keys = set(edges_a.keys()) | set(edges_b.keys())
    if not keys:
        return 0.0
    num = 0.0
    denom = 0.0
    for k in keys:
        va = float(edges_a.get(k, 0.0))
        vb = float(edges_b.get(k, 0.0))
        num += abs(va - vb)
        denom += max(abs(va), abs(vb), 1e-6)
    if denom <= 1e-9:
        return 0.0
    return min(1.0, max(0.0, num / denom))


# ---------------------------------------------------------------------------
# Layer 1 — SoulBasis (`basis.json`)
# ---------------------------------------------------------------------------

@dataclass
class GrowthPolicy:
    """Explicit growth & adaptation inclination governing how a Memory Core evolves."""

    failure_reflection_modes: list[str] = field(default_factory=list)
    consolidation_reflection_modes: list[str] = field(default_factory=list)
    delta_harvest_focus: list[str] = field(default_factory=list)
    router_overrides: dict[str, Any] = field(default_factory=dict)
    lora_anchor: Optional[dict[str, Any]] = None
    default_max_tokens: int = DEFAULT_CORE_MAX_TOKENS

    def __post_init__(self) -> None:
        self.failure_reflection_modes = _validate_reflection_modes(
            self.failure_reflection_modes, "failure_reflection_modes"
        )
        self.consolidation_reflection_modes = _validate_reflection_modes(
            self.consolidation_reflection_modes, "consolidation_reflection_modes"
        )
        self.delta_harvest_focus = [
            str(x).strip() for x in self.delta_harvest_focus if str(x or "").strip()
        ]
        self.router_overrides = dict(self.router_overrides or {})
        if "default_max_tokens" in self.router_overrides and self.router_overrides["default_max_tokens"] is not None:
            self.router_overrides["default_max_tokens"] = _enforce_core_max_tokens(
                int(self.router_overrides["default_max_tokens"])
            )
        if "context_reset_fill_threshold" in self.router_overrides:
            ft = float(self.router_overrides["context_reset_fill_threshold"])
            if not math.isfinite(ft) or ft <= 0.0 or ft >= 1.0:
                raise ValueError(f"context_reset_fill_threshold must be in (0, 1) (got {ft!r})")
            self.router_overrides["context_reset_fill_threshold"] = round(ft, 6)
        if "compose_mode_k_threshold" in self.router_overrides:
            kt = int(self.router_overrides["compose_mode_k_threshold"])
            if kt < 2:
                raise ValueError(f"compose_mode_k_threshold must be >= 2 (got {kt!r})")
            self.router_overrides["compose_mode_k_threshold"] = kt
        if "router_sigreg_margin_threshold" in self.router_overrides:
            sm = float(self.router_overrides["router_sigreg_margin_threshold"])
            if not math.isfinite(sm) or sm < 0.0:
                raise ValueError(f"router_sigreg_margin_threshold must be >= 0 (got {sm!r})")
            self.router_overrides["router_sigreg_margin_threshold"] = round(sm, 6)
        self.default_max_tokens = _enforce_core_max_tokens(self.default_max_tokens)
        self.lora_anchor = copy.deepcopy(self.lora_anchor) if self.lora_anchor is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_reflection_modes": list(self.failure_reflection_modes),
            "consolidation_reflection_modes": list(self.consolidation_reflection_modes),
            "delta_harvest_focus": list(self.delta_harvest_focus),
            "router_overrides": copy.deepcopy(self.router_overrides),
            "lora_anchor": copy.deepcopy(self.lora_anchor),
            "default_max_tokens": int(self.default_max_tokens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GrowthPolicy:
        return cls(
            failure_reflection_modes=list(data.get("failure_reflection_modes") or []),
            consolidation_reflection_modes=list(data.get("consolidation_reflection_modes") or []),
            delta_harvest_focus=list(data.get("delta_harvest_focus") or []),
            router_overrides=dict(data.get("router_overrides") or {}),
            lora_anchor=copy.deepcopy(data.get("lora_anchor")) if data.get("lora_anchor") is not None else None,
            default_max_tokens=int(data.get("default_max_tokens", DEFAULT_CORE_MAX_TOKENS)),
        )


@dataclass
class SoulBasis:
    """Layer 1 (`basis.json`): Identity, invariants/taste, and growth inclination."""

    soul_id: str
    name: str
    description: str
    principles: list[str]
    growth_policy: GrowthPolicy

    def __post_init__(self) -> None:
        sid = str(self.soul_id or "").strip()
        if not sid:
            raise ValueError("soul_id must be a non-empty string")
        self.soul_id = sid
        self.name = str(self.name or sid).strip()
        self.description = str(self.description or "").strip()
        self.principles = [str(p).strip() for p in self.principles if str(p or "").strip()]
        if isinstance(self.growth_policy, Mapping):
            self.growth_policy = GrowthPolicy.from_dict(self.growth_policy)

    def build_request_config(
        self,
        *,
        purpose: str = "core_inference",
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        """Emit a thinking-model compliant inference config (`max_tokens = 262,144` default, `>= 65,536` floor)."""
        eff_max = _enforce_core_max_tokens(
            self.growth_policy.default_max_tokens if max_tokens is None else max_tokens
        )
        cfg: dict[str, Any] = {
            "soul_id": self.soul_id,
            "purpose": str(purpose or "core_inference"),
            "max_tokens": eff_max,
            "temperature": float(QWEN4_THINKING_SAMPLING["temperature"]),
            "top_p": float(QWEN4_THINKING_SAMPLING["top_p"]),
            "top_k": int(QWEN4_THINKING_SAMPLING["top_k"]),
            "lora_anchor": copy.deepcopy(self.growth_policy.lora_anchor),
        }
        if model:
            cfg["model"] = str(model)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "soul_id": self.soul_id,
            "name": self.name,
            "description": self.description,
            "principles": list(self.principles),
            "growth_policy": self.growth_policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SoulBasis:
        return cls(
            soul_id=str(data["soul_id"]),
            name=str(data.get("name") or data["soul_id"]),
            description=str(data.get("description") or ""),
            principles=list(data.get("principles") or []),
            growth_policy=GrowthPolicy.from_dict(data.get("growth_policy") or {}),
        )

    def canonical_bytes(self) -> bytes:
        return _canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return _sha256_bytes(self.canonical_bytes())


# ---------------------------------------------------------------------------
# 3 Concrete Built-In Starter Soul Presets
# ---------------------------------------------------------------------------

SOUL_PRESETS: dict[str, SoulBasis] = {
    "strict_systems_engineer": SoulBasis(
        soul_id="strict_systems_engineer",
        name="Strict Systems Engineer",
        description=(
            "High-rigor systems engineering soul prioritizing exact numeric bounds, "
            "AST invariants, falsification gates, and explicit preservation of failed dead-ends."
        ),
        principles=[
            "Preserve exact numeric bounds, thresholds, SHA hashes, and verification invariants.",
            "Protect AST-CoW semantic boundaries; never invalidate unchanged bricks on cosmetic edits.",
            "Promote failed dead-ends and do-not-revert locks immediately so regressions never repeat.",
            "Verify every claim against real consumers and executable checks before promoting.",
            "Enforce >= 65,536 (256k default) thinking-model output allowances with zero silent truncation.",
        ],
        growth_policy=GrowthPolicy(
            failure_reflection_modes=["deductive", "adversarial", "reductionist", "systems_thinking"],
            consolidation_reflection_modes=["deductive", "inversion", "systems_thinking", "information_theoretic"],
            delta_harvest_focus=[
                "exact_numeric_bounds",
                "ast_invariants",
                "failed_dead_ends",
                "verification_gates",
                "do_not_revert_locks",
            ],
            router_overrides={
                "router_sigreg_margin_threshold": 0.055,
                "context_reset_fill_threshold": 0.72,
                "compose_mode_k_threshold": 8,
                "ast_cow_skip_cosmetic": True,
            },
            lora_anchor={
                "anchor_type": "system_kvb",
                "anchor_id": "soul_strict_systems_engineer_v1",
                "lora_path": None,
                "dpo_scale": 0.35,
            },
            default_max_tokens=DEFAULT_CORE_MAX_TOKENS,
        ),
    ),
    "exploratory_architect": SoulBasis(
        soul_id="exploratory_architect",
        name="Exploratory Architect",
        description=(
            "Generative architecture soul prioritizing structural patterns, cross-domain "
            "mechanism transfers, composable abstractions, and counterfactual design exploration."
        ),
        principles=[
            "Extract transferable structural patterns and cross-domain mechanisms from concrete builds.",
            "Favor composable, orthogonal abstractions over tightly coupled one-off patches.",
            "Explore counterfactual and design-fiction hypotheses while stating falsification boundaries.",
            "Capture architectural tradeoffs and open design questions during consolidation.",
            "Enforce >= 65,536 (256k default) thinking-model output allowances with zero silent truncation.",
        ],
        growth_policy=GrowthPolicy(
            failure_reflection_modes=["analogical", "inductive", "first_principles", "abductive"],
            consolidation_reflection_modes=["analogical", "inductive", "design_fiction", "first_principles"],
            delta_harvest_focus=[
                "structural_patterns",
                "cross_domain_transfers",
                "composable_abstractions",
                "design_tradeoffs",
                "open_hypotheses",
            ],
            router_overrides={
                "router_sigreg_margin_threshold": 0.038,
                "context_reset_fill_threshold": 0.78,
                "compose_mode_k_threshold": 6,
                "ast_cow_skip_cosmetic": True,
            },
            lora_anchor={
                "anchor_type": "system_kvb",
                "anchor_id": "soul_exploratory_architect_v1",
                "lora_path": None,
                "dpo_scale": 0.25,
            },
            default_max_tokens=DEFAULT_CORE_MAX_TOKENS,
        ),
    ),
    "minimal_control": SoulBasis(
        soul_id="minimal_control",
        name="Minimal Control",
        description=(
            "Neutral baseline control core with minimal growth policy and standard default "
            "router thresholds for matched A/B experiments."
        ),
        principles=[
            "Maintain neutral baseline routing and minimal episodic overhead for controlled A/B comparison.",
            "Record verified state overrides and outcomes faithfully without stylistic bias.",
        ],
        growth_policy=GrowthPolicy(
            failure_reflection_modes=["abductive"],
            consolidation_reflection_modes=["inductive"],
            delta_harvest_focus=["state_overrides", "verified_outcomes"],
            router_overrides={
                "router_sigreg_margin_threshold": 0.047,
                "context_reset_fill_threshold": 0.75,
                "compose_mode_k_threshold": 8,
                "ast_cow_skip_cosmetic": True,
            },
            lora_anchor=None,
            default_max_tokens=DEFAULT_CORE_MAX_TOKENS,
        ),
    ),
}


def resolve_soul_preset(soul_preset: str | SoulBasis) -> SoulBasis:
    """Resolve a preset name or clone a `SoulBasis` instance cleanly."""
    if isinstance(soul_preset, SoulBasis):
        return copy.deepcopy(soul_preset)
    key = str(soul_preset or "").strip()
    if key not in SOUL_PRESETS:
        raise ValueError(
            f"Unknown soul_preset {key!r}; valid presets: {sorted(SOUL_PRESETS.keys())}"
        )
    return copy.deepcopy(SOUL_PRESETS[key])


def list_soul_presets() -> list[dict[str, Any]]:
    return [preset.to_dict() for preset in SOUL_PRESETS.values()]


# ---------------------------------------------------------------------------
# Layer 2 — EpisodicHistory (`l3_events.jsonl` + `l3_lessons.md`)
# ---------------------------------------------------------------------------

@dataclass
class CausalEvent:
    """Append-only chronological causal state-transition record in `l3_events.jsonl`."""

    turn_id: int
    timestamp: float
    brick_id: Optional[str]
    rev: int
    target: str
    change_summary: str
    why: str = ""
    do_not_revert: list[str] = field(default_factory=list)
    dead_ends_rejected: list[str] = field(default_factory=list)
    source_tag: str = "file_edit"
    metadata: dict[str, Any] = field(default_factory=dict)
    event_id: Optional[str] = None
    parent_event_ids: list[str] = field(default_factory=list)
    verification_tier: Optional[str] = None  # e.g. "observed_test" | "hypothesis" | "verified_edit" | "oracle"
    tainted: bool = False
    taint_reason: str = ""
    stc_state: Optional[str] = None  # None (legacy/permanent) | "provisional" | "captured"
    stc_tag_strength: Optional[float] = None
    stc_ttl_wraps: Optional[int] = None
    stc_captured_by: Optional[str] = None
    stc_surprise_kind: Optional[str] = None
    pinned_anchors: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.turn_id = int(self.turn_id)
        self.timestamp = round(float(self.timestamp), 6)
        self.brick_id = str(self.brick_id).strip() if self.brick_id is not None and str(self.brick_id).strip() else None
        self.rev = int(self.rev)
        self.target = str(self.target or "").strip()
        self.change_summary = str(self.change_summary or "").strip()
        self.why = str(self.why or "").strip()
        self.do_not_revert = [str(x).strip() for x in self.do_not_revert if str(x or "").strip()]
        self.dead_ends_rejected = [str(x).strip() for x in self.dead_ends_rejected if str(x or "").strip()]
        tag = str(self.source_tag or "").strip()
        if tag not in VALID_EVENT_SOURCE_TAGS:
            raise ValueError(
                f"Invalid source_tag {tag!r}; expected one of {list(VALID_EVENT_SOURCE_TAGS)}"
            )
        self.source_tag = tag
        self.metadata = copy.deepcopy(dict(self.metadata or {}))
        self.event_id = str(self.event_id).strip() if self.event_id is not None and str(self.event_id).strip() else None
        self.parent_event_ids = [str(x).strip() for x in self.parent_event_ids if str(x or "").strip()]
        self.verification_tier = (
            str(self.verification_tier).strip()
            if self.verification_tier is not None and str(self.verification_tier).strip()
            else None
        )
        self.tainted = bool(self.tainted)
        self.taint_reason = str(self.taint_reason or "").strip()
        if self.stc_state is not None and str(self.stc_state).strip():
            st = str(self.stc_state).strip().lower()
            if st not in VALID_STC_STATES:
                raise ValueError(f"Invalid stc_state {st!r}; expected one of {list(VALID_STC_STATES)}")
            self.stc_state = st
        else:
            self.stc_state = None
        if self.stc_tag_strength is not None:
            ts = float(self.stc_tag_strength)
            if not math.isfinite(ts) or ts < 0.0 or ts > 1.0:
                raise ValueError(f"stc_tag_strength must be in [0, 1] (got {self.stc_tag_strength!r})")
            self.stc_tag_strength = round(ts, 6)
        if self.stc_ttl_wraps is not None:
            tw = int(self.stc_ttl_wraps)
            if tw < 0:
                raise ValueError(f"stc_ttl_wraps must be >= 0 (got {self.stc_ttl_wraps!r})")
            self.stc_ttl_wraps = tw
        self.stc_captured_by = (
            str(self.stc_captured_by).strip()
            if self.stc_captured_by is not None and str(self.stc_captured_by).strip()
            else None
        )
        if self.stc_surprise_kind is not None and str(self.stc_surprise_kind).strip():
            sk = str(self.stc_surprise_kind).strip().lower()
            if sk not in VALID_SURPRISE_KINDS:
                raise ValueError(
                    f"Invalid stc_surprise_kind {sk!r}; expected one of {list(VALID_SURPRISE_KINDS)}"
                )
            self.stc_surprise_kind = sk
        else:
            self.stc_surprise_kind = None

        # B10 Verbatim Temporal-Anchor Pinning (SWC-Temporal guard: immutable tuple)
        raw_explicit = (
            (self.pinned_anchors,)
            if isinstance(self.pinned_anchors, str)
            else tuple(self.pinned_anchors or ())
        )
        extracted = extract_temporal_anchors(
            [
                self.target,
                self.change_summary,
                self.why,
                *self.do_not_revert,
                *self.dead_ends_rejected,
            ]
        )
        merged_anchors: list[str] = []
        seen_anchors: set[str] = set()
        for tok in (*raw_explicit, *extracted):
            clean_tok = str(tok or "").strip()
            if clean_tok and clean_tok not in seen_anchors:
                seen_anchors.add(clean_tok)
                merged_anchors.append(clean_tok)
        self.pinned_anchors = tuple(merged_anchors)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "turn_id": self.turn_id,
            "timestamp": self.timestamp,
            "brick_id": self.brick_id,
            "rev": self.rev,
            "target": self.target,
            "change_summary": self.change_summary,
            "why": self.why,
            "do_not_revert": list(self.do_not_revert),
            "dead_ends_rejected": list(self.dead_ends_rejected),
            "source_tag": self.source_tag,
        }
        if self.metadata:
            d["metadata"] = copy.deepcopy(self.metadata)
        if self.event_id:
            d["event_id"] = self.event_id
        if self.parent_event_ids:
            d["parent_event_ids"] = list(self.parent_event_ids)
        if self.verification_tier:
            d["verification_tier"] = self.verification_tier
        if self.tainted:
            d["tainted"] = True
            if self.taint_reason:
                d["taint_reason"] = self.taint_reason
        if self.stc_state is not None:
            d["stc_state"] = self.stc_state
        if self.stc_tag_strength is not None:
            d["stc_tag_strength"] = round(float(self.stc_tag_strength), 6)
        if self.stc_ttl_wraps is not None:
            d["stc_ttl_wraps"] = int(self.stc_ttl_wraps)
        if self.stc_captured_by is not None:
            d["stc_captured_by"] = self.stc_captured_by
        if self.stc_surprise_kind is not None:
            d["stc_surprise_kind"] = self.stc_surprise_kind
        if self.pinned_anchors:
            d["pinned_anchors"] = list(self.pinned_anchors)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CausalEvent:
        return cls(
            turn_id=int(data["turn_id"]),
            timestamp=float(data["timestamp"]),
            brick_id=data.get("brick_id"),
            rev=int(data.get("rev", 1)),
            target=str(data.get("target") or ""),
            change_summary=str(data.get("change_summary") or ""),
            why=str(data.get("why") or ""),
            do_not_revert=list(data.get("do_not_revert") or []),
            dead_ends_rejected=list(data.get("dead_ends_rejected") or []),
            source_tag=str(data.get("source_tag") or "file_edit"),
            metadata=dict(data.get("metadata") or {}),
            event_id=data.get("event_id"),
            parent_event_ids=list(data.get("parent_event_ids") or []),
            verification_tier=data.get("verification_tier"),
            tainted=bool(data.get("tainted", False)),
            taint_reason=str(data.get("taint_reason") or ""),
            stc_state=data.get("stc_state"),
            stc_tag_strength=data.get("stc_tag_strength"),
            stc_ttl_wraps=data.get("stc_ttl_wraps"),
            stc_captured_by=data.get("stc_captured_by"),
            stc_surprise_kind=data.get("stc_surprise_kind"),
            pinned_anchors=tuple(data.get("pinned_anchors") or ()),
        )


def _canonical_event_dedup_key(ev: CausalEvent) -> str:
    """Canonical exact-dedup signature preserving distinct temporal anchors verbatim.

    Events with different verbatim `pinned_anchors` (dates, SHAs, paths, ports, thresholds)
    ALWAYS map to distinct keys so cluster-merge / temporal collapse can never occur.
    """
    payload = {
        "target": ev.target.strip().lower(),
        "brick_id": (ev.brick_id or "").strip().lower(),
        "change_summary": _normalize_invariant_text(ev.change_summary),
        "why": _normalize_invariant_text(ev.why),
        "do_not_revert": sorted(_normalize_invariant_text(x) for x in ev.do_not_revert),
        "dead_ends_rejected": sorted(_normalize_invariant_text(x) for x in ev.dead_ends_rejected),
        "pinned_anchors": sorted(set(ev.pinned_anchors)),
    }
    return _sha256_bytes(_compact_json_line(payload).encode("utf-8"))


@dataclass
class EpisodicHistory:
    """Layer 2 (`l3_events.jsonl` + `l3_lessons.md`): Append-only causal episodic memory."""

    events: list[CausalEvent] = field(default_factory=list)
    lessons_md: str = ""

    def append_event(
        self,
        event: Optional[CausalEvent] = None,
        *,
        turn_id: Optional[int] = None,
        timestamp: Optional[float] = None,
        brick_id: Optional[str] = None,
        rev: Optional[int] = None,
        target: str = "",
        change_summary: str = "",
        why: str = "",
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
        source_tag: str = "file_edit",
        metadata: Optional[Mapping[str, Any]] = None,
        event_id: Optional[str] = None,
        parent_event_ids: Sequence[str] = (),
        verification_tier: Optional[str] = None,
        pinned_anchors: Sequence[str] = (),
    ) -> CausalEvent:
        """Append a chronological `CausalEvent` record."""
        if event is not None:
            ev = copy.deepcopy(event)
            if pinned_anchors:
                merged = list(ev.pinned_anchors)
                seen = set(merged)
                for tok in pinned_anchors:
                    c = str(tok or "").strip()
                    if c and c not in seen:
                        seen.add(c)
                        merged.append(c)
                ev.pinned_anchors = tuple(merged)
        else:
            next_turn = (self.events[-1].turn_id + 1) if self.events else 1
            next_rev = len(self.events) + 1
            ev = CausalEvent(
                turn_id=next_turn if turn_id is None else int(turn_id),
                timestamp=time.time() if timestamp is None else float(timestamp),
                brick_id=brick_id,
                rev=next_rev if rev is None else int(rev),
                target=target,
                change_summary=change_summary,
                why=why,
                do_not_revert=list(do_not_revert),
                dead_ends_rejected=list(dead_ends_rejected),
                source_tag=source_tag,
                metadata=dict(metadata or {}),
                event_id=event_id,
                parent_event_ids=list(parent_event_ids),
                verification_tier=verification_tier,
                pinned_anchors=tuple(pinned_anchors),
            )
        self.events.append(ev)
        return ev

    def superseded_events(
        self,
        *,
        target: Optional[str] = None,
        brick_id: Optional[str] = None,
    ) -> list[CausalEvent]:
        """Return all tainted (superseded / tombstoned) events for human audit inspection."""
        tgt_norm = str(target or "").strip()
        bid_norm = str(brick_id or "").strip()
        out: list[CausalEvent] = []
        for ev in self.events:
            if not ev.tainted:
                continue
            if tgt_norm and ev.target != tgt_norm:
                continue
            if bid_norm and ev.brick_id != bid_norm:
                continue
            out.append(ev)
        return out

    def active_events(
        self,
        *,
        target: Optional[str] = None,
        brick_id: Optional[str] = None,
    ) -> list[CausalEvent]:
        """Return all non-tainted (live, non-tombstoned) events matching optional target/brick filters."""
        tgt_norm = str(target or "").strip()
        bid_norm = str(brick_id or "").strip()
        out: list[CausalEvent] = []
        for ev in self.events:
            if ev.tainted:
                continue
            if tgt_norm and ev.target != tgt_norm:
                continue
            if bid_norm and ev.brick_id != bid_norm:
                continue
            out.append(ev)
        return out

    def supersede_event(
        self,
        *,
        target: str,
        change_summary: str,
        turn_id: Optional[int] = None,
        timestamp: Optional[float] = None,
        brick_id: Optional[str] = None,
        rev: Optional[int] = None,
        why: str = "",
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
        source_tag: str = "file_edit",
        metadata: Optional[Mapping[str, Any]] = None,
        event_id: Optional[str] = None,
        parent_event_ids: Sequence[str] = (),
        verification_tier: Optional[str] = None,
        pinned_anchors: Sequence[str] = (),
        tombstone_reason: str = "superseded",
        surprise_kind: Optional[str] = None,
        hippocampal_index: Optional[HippocampalIndex] = None,
        stale_file_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Hard cascading tombstone supersession (clears SleepGate's PI Depth-15 cliff).

        Atomically taints all prior active events for `target` AND all transitive
        `parent_event_ids` dependents before appending the new current-truth event with
        auto-pinned verbatim temporal anchors.
        """
        tgt_norm = str(target or "").strip()
        if not tgt_norm:
            raise ValueError("target must be a non-empty string for supersede_event()")
        tombstoned_ids = self.invalidate_event_cascade(target=tgt_norm, reason=tombstone_reason)
        if hippocampal_index is not None and stale_file_path:
            hippocampal_index.mark_stale(stale_file_path, reason=tombstone_reason)

        next_turn = (self.events[-1].turn_id + 1) if self.events else 1
        next_rev = len(self.events) + 1
        eff_turn = next_turn if turn_id is None else int(turn_id)
        eff_rev = next_rev if rev is None else int(rev)
        eff_eid = (
            str(event_id).strip()
            if event_id is not None and str(event_id).strip()
            else f"ev_{eff_turn}_{eff_rev}"
        )

        if surprise_kind is not None:
            new_ev = self.tag_provisional_event(
                turn_id=eff_turn,
                timestamp=timestamp,
                brick_id=brick_id,
                rev=eff_rev,
                target=tgt_norm,
                change_summary=change_summary,
                why=why,
                do_not_revert=do_not_revert,
                dead_ends_rejected=dead_ends_rejected,
                source_tag=source_tag,
                metadata=metadata,
                event_id=eff_eid,
                parent_event_ids=parent_event_ids,
                verification_tier=verification_tier,
                pinned_anchors=pinned_anchors,
                auto_capture_roots=False,
            )
            cap_summary = self.capture_tagged_events_on_surprise(
                new_ev.event_id or eff_eid,
                surprise_kind,
                causal_window=0,
                promote_to_lessons=True,
            )
        else:
            new_ev = self.append_event(
                turn_id=eff_turn,
                timestamp=timestamp,
                brick_id=brick_id,
                rev=eff_rev,
                target=tgt_norm,
                change_summary=change_summary,
                why=why,
                do_not_revert=do_not_revert,
                dead_ends_rejected=dead_ends_rejected,
                source_tag=source_tag,
                metadata=metadata,
                event_id=eff_eid,
                parent_event_ids=parent_event_ids,
                verification_tier=verification_tier,
                pinned_anchors=pinned_anchors,
            )
            cap_summary = None

        return {
            "event": new_ev,
            "event_id": new_ev.event_id,
            "target": tgt_norm,
            "tombstoned_event_ids": tombstoned_ids,
            "active_for_target": len(self.active_events(target=tgt_norm)),
            "pinned_anchors": list(new_ev.pinned_anchors),
            "capture_summary": cap_summary,
        }

    def invalidate_event_cascade(
        self,
        *,
        event_ids: Sequence[str] = (),
        target: Optional[str] = None,
        reason: str = "superseded",
    ) -> list[str]:
        """Cascading tombstones: taint root matching events and all transitive `parent_event_ids` dependents."""
        seed_ids: set[str] = {str(eid).strip() for eid in event_ids if str(eid or "").strip()}
        tgt_norm = str(target or "").strip()
        tainted_ids: list[str] = []
        queue: list[str] = []

        for idx, ev in enumerate(self.events):
            eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}_{idx}"
            matched = (ev.event_id and ev.event_id in seed_ids) or (
                tgt_norm and (ev.target == tgt_norm or ev.brick_id == tgt_norm)
            )
            if matched:
                if not ev.tainted:
                    ev.tainted = True
                    ev.taint_reason = reason
                    tainted_ids.append(eid)
                if ev.event_id:
                    queue.append(ev.event_id)

        visited: set[str] = set(queue)
        while queue:
            cur = queue.pop(0)
            for idx, ev in enumerate(self.events):
                if cur in ev.parent_event_ids:
                    eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}_{idx}"
                    if not ev.tainted:
                        ev.tainted = True
                        ev.taint_reason = f"cascade:{reason}<-{cur}"
                        tainted_ids.append(eid)
                    if ev.event_id and ev.event_id not in visited:
                        visited.add(ev.event_id)
                        queue.append(ev.event_id)
        return tainted_ids

    # --- Synaptic Tagging & Capture (STC-SHY-30R / Frey & Morris 1997) ---

    def _find_event_by_id(self, event_id: str) -> Optional[CausalEvent]:
        eid = str(event_id or "").strip()
        if not eid:
            return None
        for ev in reversed(self.events):
            if ev.event_id == eid:
                return ev
        return None

    def tag_provisional_event(
        self,
        event: Optional[CausalEvent] = None,
        *,
        turn_id: Optional[int] = None,
        timestamp: Optional[float] = None,
        brick_id: Optional[str] = None,
        rev: Optional[int] = None,
        target: str = "",
        change_summary: str = "",
        why: str = "",
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
        source_tag: str = "file_edit",
        metadata: Optional[Mapping[str, Any]] = None,
        event_id: Optional[str] = None,
        parent_event_ids: Sequence[str] = (),
        verification_tier: Optional[str] = None,
        pinned_anchors: Sequence[str] = (),
        ttl_wraps: int = DEFAULT_STC_TTL_WRAPS,
        tag_strength: float = 1.0,
        auto_capture_roots: bool = True,
    ) -> CausalEvent:
        """Record (or tag in-place) a provisional `CausalEvent` with a decaying synaptic tag.

        Routine exploratory turns receive `stc_state="provisional"` with `ttl_wraps` remaining
        `75%` wraps until `sweep_decayed_tags()` expires them. To prevent Silent Invariant
        Starvation (e.g., a quiet Turn-1 rule), events carrying explicit `do_not_revert` locks
        or `verification_tier="verified_edit"` are unconditionally captured along with their
        causal-parent DAG when `auto_capture_roots=True`.
        """
        ttl = int(ttl_wraps)
        if ttl < 1:
            raise ValueError(f"ttl_wraps must be >= 1 (got {ttl_wraps!r})")
        strength = float(tag_strength)
        if not math.isfinite(strength) or not (0.0 < strength <= 1.0):
            raise ValueError(f"tag_strength must be in (0, 1] (got {tag_strength!r})")

        ev: Optional[CausalEvent] = None
        if (
            event is None
            and event_id is not None
            and not target
            and not change_summary
            and not why
            and not do_not_revert
            and not dead_ends_rejected
            and not parent_event_ids
        ):
            existing = self._find_event_by_id(event_id)
            if existing is not None:
                ev = existing

        if ev is None:
            next_turn = (self.events[-1].turn_id + 1) if self.events else 1
            next_rev = len(self.events) + 1
            eff_turn = next_turn if (event is None and turn_id is None) else (event.turn_id if event is not None else int(turn_id))
            eff_rev = next_rev if (event is None and rev is None) else (event.rev if event is not None else int(rev))
            eff_eid = (
                (event.event_id if event is not None else None)
                or (str(event_id).strip() if event_id is not None and str(event_id).strip() else None)
                or f"ev_{eff_turn}_{eff_rev}"
            )
            if event is not None:
                ev_copy = copy.deepcopy(event)
                ev_copy.event_id = eff_eid
                ev = self.append_event(event=ev_copy, pinned_anchors=pinned_anchors)
            else:
                ev = self.append_event(
                    turn_id=eff_turn,
                    timestamp=timestamp,
                    brick_id=brick_id,
                    rev=eff_rev,
                    target=target,
                    change_summary=change_summary,
                    why=why,
                    do_not_revert=do_not_revert,
                    dead_ends_rejected=dead_ends_rejected,
                    source_tag=source_tag,
                    metadata=metadata,
                    event_id=eff_eid,
                    parent_event_ids=parent_event_ids,
                    verification_tier=verification_tier,
                    pinned_anchors=pinned_anchors,
                )

        if not ev.event_id:
            ev.event_id = f"ev_{ev.turn_id}_{ev.rev}"

        ev.stc_state = "provisional"
        ev.stc_tag_strength = round(strength, 6)
        ev.stc_ttl_wraps = ttl

        # Mandatory Silent-Invariant-Starvation Guard: explicit do_not_revert / verified_edit roots
        if auto_capture_roots and (ev.do_not_revert or ev.verification_tier == "verified_edit"):
            root_kind = "do_not_revert" if ev.do_not_revert else "verified_edit"
            self.capture_tagged_events_on_surprise(
                ev.event_id,
                root_kind,
                causal_window=0,
                prp_strength=1.0,
                promote_to_lessons=True,
            )
        return ev

    def deduplicate_events(
        self,
        *,
        only_captured_or_permanent: bool = False,
    ) -> dict[str, Any]:
        """Deduplicate-Never-Summarize guard (`arXiv:2605.08538` Cluster-Merge Decay protection).

        Collapses ONLY exact canonical duplicate live events (matching target, brick, summary,
        why, invariants, and exact verbatim `pinned_anchors`), updating `evidence_count` and
        recency metadata without lossy text merging or overwriting distinct temporal events.
        """
        events_before = len(self.events)
        anchors_before: set[str] = {
            a for ev in self.events if not ev.tainted for a in ev.pinned_anchors
        }

        kept: list[CausalEvent] = []
        canon_map: dict[str, CausalEvent] = {}
        deduplicated_ids: list[str] = []
        id_remap: dict[str, str] = {}

        for idx, ev in enumerate(self.events):
            eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}_{idx}"
            if ev.tainted or (only_captured_or_permanent and ev.stc_state == "provisional"):
                kept.append(ev)
                continue

            ckey = _canonical_event_dedup_key(ev)
            rep = canon_map.get(ckey)
            if rep is None:
                canon_map[ckey] = ev
                kept.append(ev)
                continue

            # Exact canonical duplicate -> merge recency & evidence count, NEVER rewrite text/anchors
            rep_eid = rep.event_id or f"ev_{rep.turn_id}_{rep.rev}"
            rep_count = int(rep.metadata.get("evidence_count", 1))
            dup_count = int(ev.metadata.get("evidence_count", 1))
            rep.metadata["evidence_count"] = rep_count + dup_count
            rep.metadata["last_seen_turn_id"] = max(
                int(rep.metadata.get("last_seen_turn_id", rep.turn_id)),
                int(ev.turn_id),
            )
            rep.metadata["last_seen_timestamp"] = round(
                max(
                    float(rep.metadata.get("last_seen_timestamp", rep.timestamp)),
                    float(ev.timestamp),
                ),
                6,
            )
            merged_ids = list(rep.metadata.get("dedup_merged_event_ids") or [])
            if eid not in merged_ids:
                merged_ids.append(eid)
            rep.metadata["dedup_merged_event_ids"] = merged_ids

            # Preserve stronger capture state if duplicate was captured
            if ev.stc_state == "captured" and rep.stc_state == "provisional":
                rep.stc_state = "captured"
                rep.stc_ttl_wraps = None
                if rep.stc_captured_by is None:
                    rep.stc_captured_by = ev.stc_captured_by
                if rep.stc_surprise_kind is None:
                    rep.stc_surprise_kind = ev.stc_surprise_kind
            if ev.stc_tag_strength is not None:
                cur_s = float(rep.stc_tag_strength or 0.0)
                rep.stc_tag_strength = round(max(cur_s, float(ev.stc_tag_strength)), 6)

            # Preserve parent causal links from duplicate onto representative (avoiding self-loops)
            for pid in ev.parent_event_ids:
                if pid != rep_eid and pid not in rep.parent_event_ids:
                    rep.parent_event_ids.append(pid)

            deduplicated_ids.append(eid)
            if ev.event_id and rep.event_id and ev.event_id != rep.event_id:
                id_remap[ev.event_id] = rep.event_id

        # Remap any downstream parent_event_ids pointing at deduplicated copies
        if id_remap:
            for ev in kept:
                if not ev.parent_event_ids:
                    continue
                new_parents: list[str] = []
                for pid in ev.parent_event_ids:
                    mapped = id_remap.get(pid, pid)
                    if mapped != ev.event_id and mapped not in new_parents:
                        new_parents.append(mapped)
                ev.parent_event_ids = new_parents

        self.events = kept
        anchors_after: set[str] = {
            a for ev in self.events if not ev.tainted for a in ev.pinned_anchors
        }
        survival_rate = (
            1.0
            if not anchors_before
            else round(len(anchors_before & anchors_after) / float(len(anchors_before)), 6)
        )
        return {
            "mode": "deduplicate_never_summarize",
            "events_before": events_before,
            "events_after": len(self.events),
            "deduplicated_count": len(deduplicated_ids),
            "deduplicated_event_ids": deduplicated_ids,
            "distinct_events_preserved": sum(1 for ev in self.events if not ev.tainted),
            "pinned_anchors_before": len(anchors_before),
            "pinned_anchors_after": len(anchors_after),
            "temporal_anchor_survival_rate": survival_rate,
        }

    def consolidate_sleep_dedup(
        self,
        *,
        only_captured_or_permanent: bool = False,
    ) -> dict[str, Any]:
        """Sleep consolidation via exact deduplication (never lossy cluster summarization)."""
        return self.deduplicate_events(only_captured_or_permanent=only_captured_or_permanent)

    def reconsolidate_on_recall(
        self,
        event_id: str,
        *,
        surprise_kind: str,
        ttl_refresh: int = DEFAULT_STC_TTL_WRAPS,
        tag_boost: float = 0.20,
        promote_on_recall: bool = False,
        hippocampal_index: Optional[HippocampalIndex] = None,
        salience_boost: float = DEFAULT_RECONSOLIDATION_BOOST,
    ) -> dict[str, Any]:
        """REALM-style post-retrieval reconsolidation obeying the grounded-surprise firewall.

        Refreshes active (non-tainted) episodic events verified useful by a grounded external
        signal (`VALID_SURPRISE_KINDS`) and optionally grants bounded homeostatic salience
        refresh to the linked `HippocampalIndex` brick. Preserves `pinned_anchors` verbatim
        and strictly refuses ungrounded signals and tainted/tombstoned events.
        """
        kind = str(surprise_kind or "").strip().lower()
        if kind not in VALID_SURPRISE_KINDS:
            raise ValueError(
                f"Ungrounded or unknown surprise_kind {surprise_kind!r}; "
                f"must be one of {list(VALID_SURPRISE_KINDS)}"
            )
        ttl = int(ttl_refresh)
        if ttl < 1:
            raise ValueError(f"ttl_refresh must be >= 1 (got {ttl_refresh!r})")
        boost = float(tag_boost)
        if not math.isfinite(boost) or boost <= 0.0:
            raise ValueError(f"tag_boost must be finite and > 0 (got {tag_boost!r})")

        eid = str(event_id or "").strip()
        ev = self._find_event_by_id(eid)
        if ev is None:
            raise KeyError(f"Unknown event_id: {event_id!r}")

        if ev.tainted:
            return {
                "event_id": eid,
                "reconsolidated": False,
                "reason": "event_tainted_tombstoned",
                "surprise_kind": kind,
                "stc_state": ev.stc_state,
                "pinned_anchors_preserved": len(ev.pinned_anchors),
                "brick_reconsolidation": None,
            }

        prev_strength = float(ev.stc_tag_strength) if ev.stc_tag_strength is not None else 1.0
        prev_ttl = ev.stc_ttl_wraps
        if ev.stc_state == "provisional":
            ev.stc_ttl_wraps = max(int(prev_ttl or 0), ttl)
            ev.stc_tag_strength = round(min(1.0, prev_strength + boost), 6)
            if promote_on_recall:
                self.capture_tagged_events_on_surprise(
                    eid,
                    kind,
                    causal_window=0,
                    prp_strength=1.0,
                    promote_to_lessons=True,
                )
        else:
            ev.stc_tag_strength = round(min(1.0, max(prev_strength, 0.85) + boost * 0.25), 6)

        rec_count = int(ev.metadata.get("recall_reconsolidation_count", 0)) + 1
        ev.metadata["recall_reconsolidation_count"] = rec_count
        ev.metadata["last_reconsolidation_kind"] = kind
        ev.metadata["last_reconsolidated_at"] = round(time.time(), 6)

        brick_res: Optional[dict[str, Any]] = None
        if hippocampal_index is not None and ev.brick_id and hippocampal_index.get_brick(ev.brick_id) is not None:
            brick_res = hippocampal_index.reconsolidate_on_recall(
                ev.brick_id,
                surprise_kind=kind,
                salience_boost=salience_boost,
            )

        return {
            "event_id": eid,
            "reconsolidated": True,
            "reason": "verified_recall_refresh",
            "surprise_kind": kind,
            "stc_state": ev.stc_state,
            "stc_ttl_wraps": ev.stc_ttl_wraps,
            "stc_tag_strength": ev.stc_tag_strength,
            "recall_reconsolidation_count": rec_count,
            "pinned_anchors_preserved": len(ev.pinned_anchors),
            "brick_reconsolidation": brick_res,
        }

    def capture_tagged_events_on_surprise(
        self,
        trigger_event_id: str,
        surprise_kind: str,
        causal_window: int = DEFAULT_STC_CAUSAL_WINDOW,
        *,
        prp_strength: float = 1.0,
        tag_tau_turns: float = DEFAULT_STC_TAG_TAU_TURNS,
        capture_threshold: float = DEFAULT_STC_CAPTURE_THRESHOLD,
        promote_to_lessons: bool = True,
        deduplicate: bool = True,
    ) -> dict[str, Any]:
        """Permanently capture a grounded surprise burst AND its retroactive causal-parent DAG.

        Only grounded external surprise signals (`VALID_SURPRISE_KINDS`) are accepted (never
        ungrounded LLM self-ratings). Propagates PRP capture both:
          1. Upward through transitive `parent_event_ids` causal ancestors (regardless of turn gap), and
          2. Retroactively/locally across `[trigger_turn - causal_window, trigger_turn + causal_window]`
             whenever `T_e * exp(-|Δturn| / tag_tau_turns) * prp_strength >= capture_threshold`.
        """
        kind = str(surprise_kind or "").strip().lower()
        if kind not in VALID_SURPRISE_KINDS:
            raise ValueError(
                f"Ungrounded or unknown surprise_kind {surprise_kind!r}; "
                f"must be one of {list(VALID_SURPRISE_KINDS)}"
            )
        win = int(causal_window)
        if win < 0:
            raise ValueError(f"causal_window must be >= 0 (got {causal_window!r})")
        prp = float(prp_strength)
        if not math.isfinite(prp) or not (0.0 < prp <= 1.0):
            raise ValueError(f"prp_strength must be in (0, 1] (got {prp_strength!r})")
        tau = float(tag_tau_turns)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"tag_tau_turns must be finite and > 0 (got {tag_tau_turns!r})")
        theta = float(capture_threshold)
        if not math.isfinite(theta) or not (0.0 <= theta <= 1.0):
            raise ValueError(f"capture_threshold must be in [0, 1] (got {capture_threshold!r})")

        trig_id = str(trigger_event_id or "").strip()
        trigger_ev = self._find_event_by_id(trig_id)
        if trigger_ev is None:
            raise KeyError(f"Unknown trigger_event_id: {trigger_event_id!r}")

        by_id: dict[str, CausalEvent] = {ev.event_id: ev for ev in self.events if ev.event_id}

        # 1. Walk retroactive causal-parent DAG upward from trigger_ev (cycle-safe BFS)
        dag_order: list[str] = []
        dag_set: set[str] = set()
        queue: list[str] = [trig_id]
        visited: set[str] = {trig_id}
        while queue:
            cur_id = queue.pop(0)
            cur_ev = by_id.get(cur_id)
            if cur_ev is None or cur_ev.tainted:
                continue
            dag_order.append(cur_id)
            dag_set.add(cur_id)
            for pid in cur_ev.parent_event_ids:
                if pid in by_id and pid not in visited:
                    visited.add(pid)
                    queue.append(pid)

        # 2. Evaluate retroactive temporal window around trigger_ev.turn_id
        window_candidates: list[tuple[CausalEvent, float]] = []
        if win > 0:
            for ev in self.events:
                if ev.tainted or ev.event_id in dag_set:
                    continue
                if ev.stc_state != "provisional":
                    continue
                dt = abs(int(ev.turn_id) - int(trigger_ev.turn_id))
                if dt > win:
                    continue
                base_tag = 1.0 if ev.stc_tag_strength is None else float(ev.stc_tag_strength)
                score = base_tag * math.exp(-float(dt) / tau) * prp
                if score >= theta:
                    window_candidates.append((ev, score))

        captured_ids: list[str] = []
        dag_captured_ids: list[str] = []
        window_captured_ids: list[str] = []
        newly_captured_ids: list[str] = []
        lessons_added = 0

        def _promote_event(ev: CausalEvent, score: float, path: str) -> None:
            nonlocal lessons_added
            eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}"
            was_captured = ev.stc_state == "captured"
            ev.stc_state = "captured"
            ev.stc_ttl_wraps = None
            ev.stc_tag_strength = round(max(float(ev.stc_tag_strength or 1.0), min(1.0, score)), 6)
            if not was_captured or ev.stc_captured_by is None:
                ev.stc_captured_by = trig_id
                ev.stc_surprise_kind = kind
            ev.metadata["stc_capture_score"] = round(score, 6)
            ev.metadata["stc_capture_path"] = path
            captured_ids.append(eid)
            if not was_captured:
                newly_captured_ids.append(eid)
            if promote_to_lessons:
                parts: list[str] = []
                if ev.change_summary:
                    missing_anchors = [a for a in ev.pinned_anchors if a not in ev.change_summary and a != ev.target]
                    anchor_suffix = f" [anchors: {', '.join(missing_anchors)}]" if missing_anchors else ""
                    parts.append(
                        f"[STC:{kind} | turn={ev.turn_id} | {shown_name(ev.target or eid)}] {ev.change_summary}{anchor_suffix}"
                    )
                if ev.do_not_revert:
                    parts.append(f"Do-Not-Revert: {'; '.join(ev.do_not_revert)}")
                if ev.dead_ends_rejected:
                    parts.append(f"Dead-End: {'; '.join(ev.dead_ends_rejected)}")
                for line in parts:
                    if self.append_lesson(line):
                        lessons_added += 1

        # Capture trigger + causal-parent DAG in chronological order
        dag_events = [by_id[eid] for eid in dag_order if eid in by_id]
        dag_events.sort(key=lambda e: (e.turn_id, e.rev))
        for ev in dag_events:
            eid = ev.event_id or ""
            is_trigger = eid == trig_id
            base_tag = 1.0 if ev.stc_tag_strength is None else float(ev.stc_tag_strength)
            score = prp if is_trigger else max(base_tag * prp, theta)
            _promote_event(ev, score, "trigger" if is_trigger else "causal_dag")
            dag_captured_ids.append(eid)

        # Capture surviving temporal-window provisional events
        for ev, score in window_candidates:
            eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}"
            _promote_event(ev, score, "temporal_window")
            window_captured_ids.append(eid)

        dedup_res: dict[str, Any]
        if deduplicate:
            dedup_res = self.deduplicate_events(only_captured_or_permanent=True)
        else:
            dedup_res = {
                "deduplicated_count": 0,
                "deduplicated_event_ids": [],
                "temporal_anchor_survival_rate": 1.0,
            }

        return {
            "trigger_event_id": trig_id,
            "surprise_kind": kind,
            "causal_window": win,
            "prp_strength": round(prp, 6),
            "captured_event_ids": captured_ids,
            "dag_captured_ids": dag_captured_ids,
            "window_captured_ids": window_captured_ids,
            "newly_captured_count": len(newly_captured_ids),
            "lessons_added": lessons_added,
            "deduplicated_count": dedup_res["deduplicated_count"],
            "deduplicated_event_ids": dedup_res["deduplicated_event_ids"],
            "temporal_anchor_survival_rate": dedup_res["temporal_anchor_survival_rate"],
        }

    def sweep_decayed_tags(
        self,
        *,
        wraps_elapsed: int = 1,
        decay_factor: float = 0.70,
        min_tag_strength: float = 0.05,
        prune_expired: bool = True,
        deduplicate: bool = True,
    ) -> dict[str, Any]:
        """Decay provisional synaptic tags across `75%` wrap boundaries and prune expired routine turns.

        Captured (`stc_state == "captured"`) and legacy permanent (`stc_state is None`) events
        are never touched or pruned.
        """
        wraps = int(wraps_elapsed)
        if wraps < 0:
            raise ValueError(f"wraps_elapsed must be >= 0 (got {wraps_elapsed!r})")
        dec = float(decay_factor)
        if not math.isfinite(dec) or not (0.0 < dec <= 1.0):
            raise ValueError(f"decay_factor must be in (0, 1] (got {decay_factor!r})")
        min_str = float(min_tag_strength)
        if not math.isfinite(min_str) or min_str < 0.0:
            raise ValueError(f"min_tag_strength must be >= 0 (got {min_tag_strength!r})")

        before_count = len(self.events)
        protected_anchors_before: set[str] = {
            a
            for ev in self.events
            if not ev.tainted and ev.stc_state != "provisional"
            for a in ev.pinned_anchors
        }
        kept: list[CausalEvent] = []
        expired_ids: list[str] = []
        pruned_ids: list[str] = []
        surviving_provisional = 0
        captured_count = 0
        permanent_count = 0

        for idx, ev in enumerate(self.events):
            eid = ev.event_id or f"ev_{ev.turn_id}_{ev.rev}_{idx}"
            if ev.stc_state != "provisional":
                kept.append(ev)
                if ev.stc_state == "captured":
                    captured_count += 1
                else:
                    permanent_count += 1
                continue

            cur_ttl = DEFAULT_STC_TTL_WRAPS if ev.stc_ttl_wraps is None else int(ev.stc_ttl_wraps)
            new_ttl = cur_ttl - wraps
            cur_str = 1.0 if ev.stc_tag_strength is None else float(ev.stc_tag_strength)
            new_str = round(cur_str * (dec ** wraps), 6) if wraps > 0 else cur_str

            if new_ttl <= 0 or new_str < min_str:
                expired_ids.append(eid)
                if prune_expired:
                    pruned_ids.append(eid)
                else:
                    ev.stc_ttl_wraps = 0
                    ev.stc_tag_strength = new_str
                    ev.tainted = True
                    ev.taint_reason = "stc_tag_expired"
                    kept.append(ev)
            else:
                ev.stc_ttl_wraps = new_ttl
                ev.stc_tag_strength = new_str
                surviving_provisional += 1
                kept.append(ev)

        self.events = kept
        dedup_count = 0
        dedup_ids: list[str] = []
        if deduplicate:
            dres = self.deduplicate_events(only_captured_or_permanent=True)
            dedup_count = int(dres["deduplicated_count"])
            dedup_ids = list(dres["deduplicated_event_ids"])
            captured_count = sum(1 for ev in self.events if ev.stc_state == "captured")
            permanent_count = sum(1 for ev in self.events if ev.stc_state is None)

        protected_anchors_after: set[str] = {
            a
            for ev in self.events
            if not ev.tainted and ev.stc_state != "provisional"
            for a in ev.pinned_anchors
        }
        anchor_survival_rate = (
            1.0
            if not protected_anchors_before
            else round(
                len(protected_anchors_before & protected_anchors_after)
                / float(len(protected_anchors_before)),
                6,
            )
        )
        return {
            "wraps_elapsed": wraps,
            "events_before": before_count,
            "events_after": len(self.events),
            "pruned_count": len(pruned_ids),
            "expired_event_ids": expired_ids,
            "surviving_provisional_count": surviving_provisional,
            "captured_count": captured_count,
            "permanent_count": permanent_count,
            "deduplicated_count": dedup_count,
            "deduplicated_event_ids": dedup_ids,
            "pinned_anchors_preserved": len(protected_anchors_after),
            "temporal_anchor_survival_rate": anchor_survival_rate,
        }

    def append_lesson(self, lesson: str) -> bool:
        """Append a deduplicated lesson line into `l3_lessons.md`."""
        clean = str(lesson or "").strip()
        if not clean:
            return False
        norm_new = _normalize_invariant_text(clean)
        existing_lines = [ln.strip() for ln in self.lessons_md.splitlines() if ln.strip()]
        for ln in existing_lines:
            if _normalize_invariant_text(ln.lstrip("-* ")) == norm_new:
                return False
        bullet = clean if clean.startswith(("-", "*", "#")) else f"- {clean}"
        if self.lessons_md.strip():
            self.lessons_md = self.lessons_md.rstrip() + "\n" + bullet + "\n"
        else:
            self.lessons_md = "# Episodic Lessons & Invariants\n\n" + bullet + "\n"
        return True

    def render_ledger(
        self,
        max_events: Optional[int] = None,
        *,
        include_superseded: bool = False,
    ) -> str:
        """Render the chronological L3 ledger as markdown.

        P0.4 contract: `include_superseded=False` (default) renders ONLY active
        (non-tainted) facts for eligible model prompt inputs so superseded /
        tombstoned values never leak into active context. Pass
        `include_superseded=True` or call `render_audit_history()` for full
        human inspection of tombstoned records.
        """
        source_events = list(self.events) if include_superseded else [ev for ev in self.events if not ev.tainted]
        total = len(source_events)
        omitted = 0
        if max_events is not None:
            lim = max(0, int(max_events))
            if lim < total:
                omitted = total - lim
                selected = source_events[total - lim :] if lim > 0 else []
            else:
                selected = list(source_events)
        else:
            selected = list(source_events)

        superseded_count = sum(1 for ev in self.events if ev.tainted)
        if include_superseded:
            header = f"# Chronological L3 Causal Ledger ({total} total events; {superseded_count} superseded)"
        else:
            header = f"# Chronological L3 Causal Ledger ({total} active events)"
        lines: list[str] = [header]
        if omitted > 0:
            lines.append(f"_Showing latest {len(selected)} events ({omitted} earlier events explicitly omitted via max_events={max_events})._")
        lines.append("")
        if not selected:
            lines.append("(no active episodic events recorded)" if not include_superseded else "(no episodic events recorded)")
        else:
            for ev in selected:
                brick_part = f" brick={shown_name(ev.brick_id)}" if ev.brick_id else ""
                sup_part = ""
                if ev.tainted:
                    reason = ev.taint_reason or "tombstoned"
                    sup_part = f" [SUPERSEDED: {reason}]"
                lines.append(
                    f"- [Turn {ev.turn_id} | rev={ev.rev} | {ev.source_tag}{brick_part}]{sup_part} "
                    f"`{shown_name(ev.target)}`: {ev.change_summary}"
                )
                if ev.why:
                    lines.append(f"  - Why: {ev.why}")
                if ev.do_not_revert:
                    lines.append(f"  - Do-Not-Revert: {'; '.join(ev.do_not_revert)}")
                if ev.dead_ends_rejected:
                    lines.append(f"  - Dead-Ends Rejected: {'; '.join(ev.dead_ends_rejected)}")
                if ev.pinned_anchors:
                    lines.append(f"  - Pinned Anchors: {', '.join(ev.pinned_anchors)}")

        if self.lessons_md.strip():
            lines.extend(["", self.lessons_md.strip()])
        return "\n".join(lines).rstrip() + "\n"

    def render_audit_history(self, max_events: Optional[int] = None) -> str:
        """Render superseded/tombstoned episodic events strictly for human audit inspection."""
        tainted_events = [ev for ev in self.events if ev.tainted]
        total = len(tainted_events)
        omitted = 0
        if max_events is not None:
            lim = max(0, int(max_events))
            if lim < total:
                omitted = total - lim
                selected = tainted_events[total - lim :] if lim > 0 else []
            else:
                selected = list(tainted_events)
        else:
            selected = list(tainted_events)

        lines: list[str] = [f"# L3 Superseded Audit History ({total} superseded events)"]
        if omitted > 0:
            lines.append(f"_Showing latest {len(selected)} superseded events ({omitted} earlier superseded events omitted via max_events={max_events})._")
        lines.append("")
        if not selected:
            lines.append("(no superseded or tombstoned episodic events)")
        else:
            for ev in selected:
                brick_part = f" brick={shown_name(ev.brick_id)}" if ev.brick_id else ""
                eid_part = f" id={ev.event_id}" if ev.event_id else ""
                reason = ev.taint_reason or "tombstoned"
                lines.append(
                    f"- [Turn {ev.turn_id} | rev={ev.rev} | {ev.source_tag}{brick_part}{eid_part}] "
                    f"[SUPERSEDED: {reason}] `{shown_name(ev.target)}`: {ev.change_summary}"
                )
                if ev.why:
                    lines.append(f"  - Why: {ev.why}")
                if ev.pinned_anchors:
                    lines.append(f"  - Pinned Anchors: {', '.join(ev.pinned_anchors)}")
        return "\n".join(lines).rstrip() + "\n"

    def extract_do_not_revert_set(self) -> set[str]:
        out: set[str] = set()
        for ev in self.events:
            for item in ev.do_not_revert:
                norm = _normalize_invariant_text(item)
                if norm:
                    out.add(norm)
        for line in self.lessons_md.splitlines():
            low = line.strip().lower()
            if "invariant:" in low or "do not revert:" in low or "do-not-revert:" in low:
                norm = _normalize_invariant_text(line.split(":", 1)[1])
                if norm:
                    out.add(norm)
        return out

    def extract_dead_end_set(self) -> set[str]:
        out: set[str] = set()
        for ev in self.events:
            for item in ev.dead_ends_rejected:
                norm = _normalize_invariant_text(item)
                if norm:
                    out.add(norm)
        for line in self.lessons_md.splitlines():
            low = line.strip().lower()
            if "dead-end:" in low or "dead end:" in low or "rejected:" in low:
                norm = _normalize_invariant_text(line.split(":", 1)[1])
                if norm:
                    out.add(norm)
        return out

    def extract_invariant_set(self) -> set[str]:
        """Extract canonical normalized invariants + rejected dead-ends for convergence scoring."""
        out: set[str] = set()
        for inv in self.extract_do_not_revert_set():
            out.add(f"dnr:{inv}")
        for de in self.extract_dead_end_set():
            out.add(f"dead_end:{de}")
        return out

    def events_jsonl_bytes(self) -> bytes:
        if not self.events:
            return b""
        text = "\n".join(_compact_json_line(ev.to_dict()) for ev in self.events) + "\n"
        return text.encode("utf-8")

    def lessons_md_bytes(self) -> bytes:
        if not self.lessons_md:
            return b""
        txt = self.lessons_md if self.lessons_md.endswith("\n") else (self.lessons_md + "\n")
        return txt.encode("utf-8")

    def sha256(self) -> str:
        combined = _sha256_bytes(self.events_jsonl_bytes()) + ":" + _sha256_bytes(self.lessons_md_bytes())
        return _sha256_bytes(combined.encode("utf-8"))

    @classmethod
    def from_files(cls, events_jsonl_text: str, lessons_md_text: str = "") -> EpisodicHistory:
        events: list[CausalEvent] = []
        for idx, raw_line in enumerate(events_jsonl_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CoreIntegrityError(f"Invalid JSON in l3_events.jsonl line {idx}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise CoreIntegrityError(f"Expected JSON object in l3_events.jsonl line {idx}")
            events.append(CausalEvent.from_dict(obj))
        return cls(events=events, lessons_md=lessons_md_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_count": len(self.events),
            "events": [ev.to_dict() for ev in self.events],
            "lessons_md": self.lessons_md,
            "invariant_count": len(self.extract_invariant_set()),
        }


# ---------------------------------------------------------------------------
# Layer 3 — WorldMountState (`world_mounts.json`)
# ---------------------------------------------------------------------------

@dataclass
class WorldMountState:
    """Layer 3 (`world_mounts.json`): Decoupled, swappable workspace / repo mount reference."""

    workspace_root: str = ""
    l3_concept_map_path: Optional[str] = None
    brick_ids: list[str] = field(default_factory=list)
    ast_hashes: dict[str, str] = field(default_factory=dict)
    sigreg_checkpoint_path: Optional[str] = None
    read_only_shared: bool = False

    def __post_init__(self) -> None:
        self.workspace_root = str(self.workspace_root or "")
        self.l3_concept_map_path = (
            str(self.l3_concept_map_path) if self.l3_concept_map_path else None
        )
        self.brick_ids = sorted(dict.fromkeys(str(b).strip() for b in self.brick_ids if str(b or "").strip()))
        self.ast_hashes = {
            str(k): str(v) for k, v in sorted((self.ast_hashes or {}).items()) if str(k or "").strip()
        }
        self.sigreg_checkpoint_path = (
            str(self.sigreg_checkpoint_path) if self.sigreg_checkpoint_path else None
        )
        self.read_only_shared = bool(self.read_only_shared)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_root": self.workspace_root,
            "l3_concept_map_path": self.l3_concept_map_path,
            "brick_ids": sorted(dict.fromkeys(self.brick_ids)),
            "ast_hashes": dict(sorted(self.ast_hashes.items())),
            "sigreg_checkpoint_path": self.sigreg_checkpoint_path,
            "read_only_shared": self.read_only_shared,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldMountState:
        return cls(
            workspace_root=str(data.get("workspace_root") or ""),
            l3_concept_map_path=data.get("l3_concept_map_path"),
            brick_ids=list(data.get("brick_ids") or []),
            ast_hashes=dict(data.get("ast_hashes") or {}),
            sigreg_checkpoint_path=data.get("sigreg_checkpoint_path"),
            read_only_shared=bool(data.get("read_only_shared", False)),
        )

    def canonical_bytes(self) -> bytes:
        return _canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return _sha256_bytes(self.canonical_bytes())


# ---------------------------------------------------------------------------
# Layer 4 — ReflexState (`reflexes.json`)
# ---------------------------------------------------------------------------

@dataclass
class ReflexState:
    """Layer 4 (`reflexes.json`): Fast-path learned routing, CoW, and Hebbian state."""

    hebbian_edges: dict[str, float] = field(default_factory=dict)
    cow_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "total_edits": 0,
            "cosmetic_skipped": 0,
            "semantic_refreshed": 0,
            "skip_rate": 0.0,
        }
    )
    routing_branch_counters: dict[str, int] = field(default_factory=dict)
    channel_counters: dict[str, int] = field(default_factory=dict)
    step_t: int = 0

    def __post_init__(self) -> None:
        self.hebbian_edges = {
            str(k): round(float(v), 6)
            for k, v in sorted((self.hebbian_edges or {}).items())
            if str(k or "").strip()
        }
        cs = dict(self.cow_stats or {})
        tot = int(cs.get("total_edits", 0))
        skipped = int(cs.get("cosmetic_skipped", 0))
        refreshed = int(cs.get("semantic_refreshed", 0))
        rate = round(float(skipped) / float(tot), 4) if tot > 0 else 0.0
        self.cow_stats = {
            "total_edits": tot,
            "cosmetic_skipped": skipped,
            "semantic_refreshed": refreshed,
            "skip_rate": rate,
        }
        self.routing_branch_counters = {
            str(k): int(v)
            for k, v in sorted((self.routing_branch_counters or {}).items())
            if str(k or "").strip()
        }
        self.channel_counters = {
            str(k): int(v)
            for k, v in sorted((self.channel_counters or {}).items())
            if str(k or "").strip()
        }
        self.step_t = max(0, int(self.step_t))

    def record_route(self, branch: str, channel: str = "abstain") -> None:
        b = str(branch or "unknown").strip() or "unknown"
        c = str(channel or "abstain").strip() or "abstain"
        self.routing_branch_counters[b] = self.routing_branch_counters.get(b, 0) + 1
        self.channel_counters[c] = self.channel_counters.get(c, 0) + 1
        self.step_t += 1

    def record_cow(self, action: str) -> None:
        self.cow_stats["total_edits"] = int(self.cow_stats.get("total_edits", 0)) + 1
        if action == "skip_cosmetic":
            self.cow_stats["cosmetic_skipped"] = int(self.cow_stats.get("cosmetic_skipped", 0)) + 1
        else:
            self.cow_stats["semantic_refreshed"] = int(self.cow_stats.get("semantic_refreshed", 0)) + 1
        tot = self.cow_stats["total_edits"]
        self.cow_stats["skip_rate"] = round(float(self.cow_stats["cosmetic_skipped"]) / float(tot), 4) if tot > 0 else 0.0
        self.step_t += 1

    def update_hebbian_edge(self, brick_a: str, brick_b: str, weight: float) -> None:
        a = str(brick_a or "").strip()
        b = str(brick_b or "").strip()
        if not a or not b or a == b:
            return
        pair_key = f"{a}<->{b}" if a < b else f"{b}<->{a}"
        self.hebbian_edges[pair_key] = round(max(-1.0, min(2.0, float(weight))), 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hebbian_edges": dict(sorted(self.hebbian_edges.items())),
            "cow_stats": {
                "total_edits": int(self.cow_stats.get("total_edits", 0)),
                "cosmetic_skipped": int(self.cow_stats.get("cosmetic_skipped", 0)),
                "semantic_refreshed": int(self.cow_stats.get("semantic_refreshed", 0)),
                "skip_rate": round(float(self.cow_stats.get("skip_rate", 0.0)), 4),
            },
            "routing_branch_counters": dict(sorted(self.routing_branch_counters.items())),
            "channel_counters": dict(sorted(self.channel_counters.items())),
            "step_t": int(self.step_t),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReflexState:
        return cls(
            hebbian_edges=dict(data.get("hebbian_edges") or {}),
            cow_stats=dict(data.get("cow_stats") or {}),
            routing_branch_counters=dict(data.get("routing_branch_counters") or {}),
            channel_counters=dict(data.get("channel_counters") or {}),
            step_t=int(data.get("step_t", 0)),
        )

    def canonical_bytes(self) -> bytes:
        return _canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return _sha256_bytes(self.canonical_bytes())


# ---------------------------------------------------------------------------
# Content-Addressed MemoryCore Bundle & Diff Structures
# ---------------------------------------------------------------------------

@dataclass
class MemoryCore:
    """First-class 4-layer composable, versioned, forkable `.kvcore/` Memory Core."""

    core_id: str
    soul: SoulBasis
    history: EpisodicHistory = field(default_factory=EpisodicHistory)
    world: WorldMountState = field(default_factory=WorldMountState)
    reflexes: ReflexState = field(default_factory=ReflexState)
    parent_sha256: Optional[str] = None
    lineage: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=lambda: round(time.time(), 6))
    updated_at: float = field(default_factory=lambda: round(time.time(), 6))
    tag: Optional[str] = None
    format_version: str = KVCORE_FORMAT_VERSION
    composition: Optional[dict[str, str]] = None

    def __post_init__(self) -> None:
        cid = str(self.core_id or "").strip()
        if not cid:
            raise ValueError("core_id must be a non-empty string")
        self.core_id = cid
        if isinstance(self.soul, str):
            self.soul = resolve_soul_preset(self.soul)
        self.lineage = [str(x).strip() for x in self.lineage if str(x or "").strip()]
        self.parent_sha256 = str(self.parent_sha256).strip() if self.parent_sha256 else None
        self.tag = str(self.tag).strip() if self.tag else None

    def serialized_files(self) -> dict[str, bytes]:
        """Exact deterministic byte representation of all 5 layer files."""
        return {
            "basis.json": self.soul.canonical_bytes(),
            "l3_events.jsonl": self.history.events_jsonl_bytes(),
            "l3_lessons.md": self.history.lessons_md_bytes(),
            "world_mounts.json": self.world.canonical_bytes(),
            "reflexes.json": self.reflexes.canonical_bytes(),
        }

    def file_hashes(self) -> dict[str, str]:
        return {name: _sha256_bytes(blob) for name, blob in self.serialized_files().items()}

    def layer_hashes(self) -> dict[str, str]:
        return {
            "soul": self.soul.sha256(),
            "history": self.history.sha256(),
            "world": self.world.sha256(),
            "reflexes": self.reflexes.sha256(),
        }

    def compute_core_sha256(self) -> str:
        """Content-addressed SHA-256 digest over all 4 canonical layer hashes."""
        lh = self.layer_hashes()
        return _sha256_bytes(_canonical_json_bytes(lh))

    def build_manifest(self, *, tag: Optional[str] = None) -> dict[str, Any]:
        eff_tag = str(tag).strip() if tag is not None and str(tag).strip() else self.tag
        fh = self.file_hashes()
        lh = self.layer_hashes()
        core_sha = _sha256_bytes(_canonical_json_bytes(lh))
        manifest: dict[str, Any] = {
            "format_version": self.format_version,
            "core_id": self.core_id,
            "soul_id": self.soul.soul_id,
            "tag": eff_tag,
            "core_sha256": core_sha,
            "parent_sha256": self.parent_sha256,
            "lineage": list(self.lineage),
            "layer_hashes": lh,
            "file_hashes": fh,
            "step_t": int(self.reflexes.step_t),
            "event_count": len(self.history.events),
            "default_max_tokens": int(self.soul.growth_policy.default_max_tokens),
            "created_at": round(float(self.created_at), 6),
            "updated_at": round(float(self.updated_at), 6),
        }
        if self.composition:
            manifest["composition"] = dict(self.composition)
        return manifest

    def deep_copy(self) -> MemoryCore:
        return copy.deepcopy(self)

    def tag_provisional_event(
        self,
        event: Optional[CausalEvent] = None,
        *,
        turn_id: Optional[int] = None,
        timestamp: Optional[float] = None,
        brick_id: Optional[str] = None,
        rev: Optional[int] = None,
        target: str = "",
        change_summary: str = "",
        why: str = "",
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
        source_tag: str = "file_edit",
        metadata: Optional[Mapping[str, Any]] = None,
        event_id: Optional[str] = None,
        parent_event_ids: Sequence[str] = (),
        verification_tier: Optional[str] = None,
        pinned_anchors: Sequence[str] = (),
        ttl_wraps: int = DEFAULT_STC_TTL_WRAPS,
        tag_strength: float = 1.0,
        auto_capture_roots: bool = True,
    ) -> CausalEvent:
        """Delegate to `self.history.tag_provisional_event(...)` and refresh `updated_at`."""
        ev = self.history.tag_provisional_event(
            event=event,
            turn_id=turn_id,
            timestamp=timestamp,
            brick_id=brick_id,
            rev=rev,
            target=target,
            change_summary=change_summary,
            why=why,
            do_not_revert=do_not_revert,
            dead_ends_rejected=dead_ends_rejected,
            source_tag=source_tag,
            metadata=metadata,
            event_id=event_id,
            parent_event_ids=parent_event_ids,
            verification_tier=verification_tier,
            pinned_anchors=pinned_anchors,
            ttl_wraps=ttl_wraps,
            tag_strength=tag_strength,
            auto_capture_roots=auto_capture_roots,
        )
        self.updated_at = round(time.time(), 6)
        return ev

    def capture_tagged_events_on_surprise(
        self,
        trigger_event_id: str,
        surprise_kind: str,
        causal_window: int = DEFAULT_STC_CAUSAL_WINDOW,
        *,
        prp_strength: float = 1.0,
        tag_tau_turns: float = DEFAULT_STC_TAG_TAU_TURNS,
        capture_threshold: float = DEFAULT_STC_CAPTURE_THRESHOLD,
        promote_to_lessons: bool = True,
        deduplicate: bool = True,
    ) -> dict[str, Any]:
        """Delegate to `self.history.capture_tagged_events_on_surprise(...)` and refresh `updated_at`."""
        res = self.history.capture_tagged_events_on_surprise(
            trigger_event_id=trigger_event_id,
            surprise_kind=surprise_kind,
            causal_window=causal_window,
            prp_strength=prp_strength,
            tag_tau_turns=tag_tau_turns,
            capture_threshold=capture_threshold,
            promote_to_lessons=promote_to_lessons,
            deduplicate=deduplicate,
        )
        self.updated_at = round(time.time(), 6)
        return res

    def sweep_decayed_tags(
        self,
        *,
        wraps_elapsed: int = 1,
        decay_factor: float = 0.70,
        min_tag_strength: float = 0.05,
        prune_expired: bool = True,
        deduplicate: bool = True,
    ) -> dict[str, Any]:
        """Delegate to `self.history.sweep_decayed_tags(...)` and refresh `updated_at`."""
        res = self.history.sweep_decayed_tags(
            wraps_elapsed=wraps_elapsed,
            decay_factor=decay_factor,
            min_tag_strength=min_tag_strength,
            prune_expired=prune_expired,
            deduplicate=deduplicate,
        )
        self.updated_at = round(time.time(), 6)
        return res

    def consolidate_sleep_dedup(
        self,
        *,
        only_captured_or_permanent: bool = False,
    ) -> dict[str, Any]:
        """Delegate to `self.history.consolidate_sleep_dedup(...)` and refresh `updated_at`."""
        res = self.history.consolidate_sleep_dedup(
            only_captured_or_permanent=only_captured_or_permanent,
        )
        self.updated_at = round(time.time(), 6)
        return res

    def reconsolidate_on_recall(
        self,
        event_id: str,
        *,
        surprise_kind: str,
        ttl_refresh: int = DEFAULT_STC_TTL_WRAPS,
        tag_boost: float = 0.20,
        promote_on_recall: bool = False,
        hippocampal_index: Optional[HippocampalIndex] = None,
        salience_boost: float = DEFAULT_RECONSOLIDATION_BOOST,
    ) -> dict[str, Any]:
        """Delegate to `self.history.reconsolidate_on_recall(...)` and refresh `updated_at`."""
        res = self.history.reconsolidate_on_recall(
            event_id,
            surprise_kind=surprise_kind,
            ttl_refresh=ttl_refresh,
            tag_boost=tag_boost,
            promote_on_recall=promote_on_recall,
            hippocampal_index=hippocampal_index,
            salience_boost=salience_boost,
        )
        self.updated_at = round(time.time(), 6)
        return res

    def active_events(
        self,
        *,
        target: Optional[str] = None,
        brick_id: Optional[str] = None,
    ) -> list[CausalEvent]:
        """Return live (non-tainted) episodic events matching optional filters."""
        return self.history.active_events(target=target, brick_id=brick_id)

    def superseded_events(
        self,
        *,
        target: Optional[str] = None,
        brick_id: Optional[str] = None,
    ) -> list[CausalEvent]:
        """Return tainted (superseded / tombstoned) episodic events for human audit inspection."""
        return self.history.superseded_events(target=target, brick_id=brick_id)

    def render_audit_history(self, max_events: Optional[int] = None) -> str:
        """Render superseded/tombstoned episodic history for human inspection."""
        return self.history.render_audit_history(max_events=max_events)

    def supersede_event(
        self,
        *,
        target: str,
        change_summary: str,
        turn_id: Optional[int] = None,
        timestamp: Optional[float] = None,
        brick_id: Optional[str] = None,
        rev: Optional[int] = None,
        why: str = "",
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
        source_tag: str = "file_edit",
        metadata: Optional[Mapping[str, Any]] = None,
        event_id: Optional[str] = None,
        parent_event_ids: Sequence[str] = (),
        verification_tier: Optional[str] = None,
        pinned_anchors: Sequence[str] = (),
        tombstone_reason: str = "superseded",
        surprise_kind: Optional[str] = None,
        hippocampal_index: Optional[HippocampalIndex] = None,
        stale_file_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Delegate to `self.history.supersede_event(...)` and refresh `updated_at`."""
        res = self.history.supersede_event(
            target=target,
            change_summary=change_summary,
            turn_id=turn_id,
            timestamp=timestamp,
            brick_id=brick_id,
            rev=rev,
            why=why,
            do_not_revert=do_not_revert,
            dead_ends_rejected=dead_ends_rejected,
            source_tag=source_tag,
            metadata=metadata,
            event_id=event_id,
            parent_event_ids=parent_event_ids,
            verification_tier=verification_tier,
            pinned_anchors=pinned_anchors,
            tombstone_reason=tombstone_reason,
            surprise_kind=surprise_kind,
            hippocampal_index=hippocampal_index,
            stale_file_path=stale_file_path,
        )
        self.updated_at = round(time.time(), 6)
        return res

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.build_manifest(),
            "soul": self.soul.to_dict(),
            "history": self.history.to_dict(),
            "world": self.world.to_dict(),
            "reflexes": self.reflexes.to_dict(),
        }


@dataclass(frozen=True)
class CoreDiff:
    """Quantitative structural, episodic, and behavioral diff between two Memory Cores."""

    core_id_a: str
    core_id_b: str
    core_sha_a: str
    core_sha_b: str
    identical: bool
    same_soul: bool
    same_world: bool
    soul_id_a: str
    soul_id_b: str
    layer_diffs: dict[str, dict[str, Any]]
    invariant_jaccard: float
    do_not_revert_jaccard: float
    dead_end_jaccard: float
    shared_invariants: list[str]
    only_in_a_invariants: list[str]
    only_in_b_invariants: list[str]
    event_count_a: int
    event_count_b: int
    event_count_delta: int
    routing_divergence: float
    hebbian_divergence: float
    cow_skip_rate_delta: float
    soul_mode_jaccard: float
    step_t_a: int
    step_t_b: int
    convergence_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_id_a": self.core_id_a,
            "core_id_b": self.core_id_b,
            "core_sha_a": self.core_sha_a,
            "core_sha_b": self.core_sha_b,
            "identical": self.identical,
            "same_soul": self.same_soul,
            "same_world": self.same_world,
            "soul_id_a": self.soul_id_a,
            "soul_id_b": self.soul_id_b,
            "layer_diffs": copy.deepcopy(self.layer_diffs),
            "invariant_jaccard": round(self.invariant_jaccard, 6),
            "do_not_revert_jaccard": round(self.do_not_revert_jaccard, 6),
            "dead_end_jaccard": round(self.dead_end_jaccard, 6),
            "shared_invariants": list(self.shared_invariants),
            "only_in_a_invariants": list(self.only_in_a_invariants),
            "only_in_b_invariants": list(self.only_in_b_invariants),
            "event_count_a": self.event_count_a,
            "event_count_b": self.event_count_b,
            "event_count_delta": self.event_count_delta,
            "routing_divergence": round(self.routing_divergence, 6),
            "hebbian_divergence": round(self.hebbian_divergence, 6),
            "cow_skip_rate_delta": round(self.cow_skip_rate_delta, 6),
            "soul_mode_jaccard": round(self.soul_mode_jaccard, 6),
            "step_t_a": self.step_t_a,
            "step_t_b": self.step_t_b,
            "convergence_score": round(self.convergence_score, 6),
        }


# ---------------------------------------------------------------------------
# First-Class Bundle Primitives
# ---------------------------------------------------------------------------

def create_core(
    core_id: str,
    soul_preset: str | SoulBasis = "strict_systems_engineer",
    workspace_root: str | Path = "",
    *,
    l3_concept_map_path: Optional[str] = None,
    brick_ids: Sequence[str] = (),
    ast_hashes: Optional[Mapping[str, str]] = None,
    sigreg_checkpoint_path: Optional[str] = None,
    read_only_shared: bool = False,
    tag: Optional[str] = None,
) -> MemoryCore:
    """Create a fresh 4-layer `MemoryCore` initialized from a built-in or custom `SoulBasis`."""
    soul = resolve_soul_preset(soul_preset)
    ws = str(Path(workspace_root).resolve(strict=False)) if str(workspace_root or "").strip() else ""
    world = WorldMountState(
        workspace_root=ws,
        l3_concept_map_path=l3_concept_map_path,
        brick_ids=list(brick_ids),
        ast_hashes=dict(ast_hashes or {}),
        sigreg_checkpoint_path=sigreg_checkpoint_path,
        read_only_shared=read_only_shared,
    )
    now = round(time.time(), 6)
    return MemoryCore(
        core_id=core_id,
        soul=soul,
        history=EpisodicHistory(),
        world=world,
        reflexes=ReflexState(),
        parent_sha256=None,
        lineage=[],
        created_at=now,
        updated_at=now,
        tag=tag,
    )


def save_checkpoint(
    core: MemoryCore,
    root_dir: str | Path,
    tag: Optional[str] = None,
) -> Path:
    """Atomically save a `.kvcore/` bundle with SHA-256 verification.

    Writes all 5 layer files + `manifest.json` into a temporary sibling staging directory,
    fsyncs every file, re-reads and verifies every SHA-256 against `manifest.json`, and
    atomically swaps the verified directory into `<root_dir>/<core_id>[_<tag>].kvcore`.
    """
    root = Path(root_dir).resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)

    core.updated_at = round(time.time(), 6)
    if tag is not None and str(tag).strip():
        core.tag = str(tag).strip()

    files_map = core.serialized_files()
    manifest = core.build_manifest(tag=tag)
    manifest_bytes = _canonical_json_bytes(manifest)

    safe_id = _sanitize_slug(core.core_id, "core")
    if tag is not None and str(tag).strip():
        bundle_name = f"{safe_id}_{_sanitize_slug(tag, 'snap')}.kvcore"
    else:
        bundle_name = f"{safe_id}_{manifest['core_sha256'][:12]}.kvcore"
    target_dir = root / bundle_name

    staging_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{safe_id}_", dir=str(root)))
    backup_dir: Optional[Path] = None
    try:
        for fname, blob in files_map.items():
            fpath = staging_dir / fname
            with open(fpath, "wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
        mpath = staging_dir / "manifest.json"
        with open(mpath, "wb") as fh:
            fh.write(manifest_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        # Post-write SHA-256 verification before atomic publish
        for fname, expected_sha in manifest["file_hashes"].items():
            actual_sha = _sha256_bytes((staging_dir / fname).read_bytes())
            if actual_sha != expected_sha:
                raise CoreIntegrityError(
                    f"Post-write SHA-256 verification failed for {fname}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        if target_dir.exists():
            backup_dir = root / f".old_{bundle_name}_{os.getpid()}_{time.time_ns()}"
            os.replace(target_dir, backup_dir)
        os.replace(staging_dir, target_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return target_dir
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise


def load_checkpoint(bundle_dir: str | Path) -> MemoryCore:
    """Load a `.kvcore/` bundle and strictly verify every file & layer SHA-256."""
    bdir = Path(bundle_dir).resolve(strict=False)
    if not (bdir / "manifest.json").is_file():
        from kvlink.talk_place import kept_at  # late: it asks this package

        bdir = kept_at(bdir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"MemoryCore bundle directory not found: {bundle_dir}")

    mpath = bdir / "manifest.json"
    if not mpath.is_file():
        raise CoreIntegrityError(f"Missing manifest.json in bundle: {bdir}")

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CoreIntegrityError(f"Corrupted manifest.json in {bdir}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise CoreIntegrityError(f"manifest.json must be a JSON object in {bdir}")

    expected_file_hashes = manifest.get("file_hashes")
    expected_layer_hashes = manifest.get("layer_hashes")
    expected_core_sha = manifest.get("core_sha256")
    if not isinstance(expected_file_hashes, Mapping) or not isinstance(expected_layer_hashes, Mapping):
        raise CoreIntegrityError(f"manifest.json missing file_hashes or layer_hashes in {bdir}")
    if not isinstance(expected_core_sha, str) or len(expected_core_sha) != 64:
        raise CoreIntegrityError(f"manifest.json missing valid core_sha256 in {bdir}")

    raw_files: dict[str, bytes] = {}
    for fname in LAYER_FILENAMES:
        fpath = bdir / fname
        if not fpath.is_file():
            raise CoreIntegrityError(f"Missing required layer file {fname!r} in {bdir}")
        blob = fpath.read_bytes()
        actual_sha = _sha256_bytes(blob)
        exp_sha = expected_file_hashes.get(fname)
        if actual_sha != exp_sha:
            raise CoreIntegrityError(
                f"SHA-256 integrity mismatch for {fname} in {bdir}: "
                f"expected {exp_sha}, got {actual_sha}"
            )
        raw_files[fname] = blob

    try:
        soul = SoulBasis.from_dict(json.loads(raw_files["basis.json"].decode("utf-8")))
        history = EpisodicHistory.from_files(
            raw_files["l3_events.jsonl"].decode("utf-8"),
            raw_files["l3_lessons.md"].decode("utf-8"),
        )
        world = WorldMountState.from_dict(json.loads(raw_files["world_mounts.json"].decode("utf-8")))
        reflexes = ReflexState.from_dict(json.loads(raw_files["reflexes.json"].decode("utf-8")))
    except CoreIntegrityError:
        raise
    except Exception as exc:
        raise CoreIntegrityError(f"Failed to parse .kvcore layer contents in {bdir}: {exc}") from exc

    # Verify per-layer and overall content-addressed SHA-256
    recomputed_layers = {
        "soul": _sha256_bytes(raw_files["basis.json"]),
        "history": _sha256_bytes(
            (_sha256_bytes(raw_files["l3_events.jsonl"]) + ":" + _sha256_bytes(raw_files["l3_lessons.md"])).encode("utf-8")
        ),
        "world": _sha256_bytes(raw_files["world_mounts.json"]),
        "reflexes": _sha256_bytes(raw_files["reflexes.json"]),
    }
    for layer_name, actual_lsha in recomputed_layers.items():
        if expected_layer_hashes.get(layer_name) != actual_lsha:
            raise CoreIntegrityError(
                f"Layer SHA-256 mismatch for {layer_name!r} in {bdir}: "
                f"expected {expected_layer_hashes.get(layer_name)}, got {actual_lsha}"
            )

    recomputed_core_sha = _sha256_bytes(_canonical_json_bytes(recomputed_layers))
    if recomputed_core_sha != expected_core_sha:
        raise CoreIntegrityError(
            f"Overall core_sha256 mismatch in {bdir}: "
            f"expected {expected_core_sha}, got {recomputed_core_sha}"
        )

    return MemoryCore(
        core_id=str(manifest.get("core_id") or bdir.stem),
        soul=soul,
        history=history,
        world=world,
        reflexes=reflexes,
        parent_sha256=manifest.get("parent_sha256"),
        lineage=list(manifest.get("lineage") or []),
        created_at=float(manifest.get("created_at", time.time())),
        updated_at=float(manifest.get("updated_at", time.time())),
        tag=manifest.get("tag"),
        format_version=str(manifest.get("format_version") or KVCORE_FORMAT_VERSION),
        composition=dict(manifest["composition"]) if isinstance(manifest.get("composition"), Mapping) else None,
    )


def fork_core(
    src_core: MemoryCore,
    new_core_id: str,
    soul_override: Optional[str | SoulBasis] = None,
) -> MemoryCore:
    """Fork a `MemoryCore` with Git-like `parent_sha256` ancestry and clean deep-copied mutable layers."""
    parent_sha = src_core.compute_core_sha256()
    new_lineage = list(src_core.lineage)
    if not new_lineage or new_lineage[-1] != parent_sha:
        new_lineage.append(parent_sha)

    new_soul = resolve_soul_preset(soul_override) if soul_override is not None else copy.deepcopy(src_core.soul)
    now = round(time.time(), 6)
    return MemoryCore(
        core_id=str(new_core_id).strip(),
        soul=new_soul,
        history=copy.deepcopy(src_core.history),
        world=copy.deepcopy(src_core.world),
        reflexes=copy.deepcopy(src_core.reflexes),
        parent_sha256=parent_sha,
        lineage=new_lineage,
        created_at=now,
        updated_at=now,
        tag=None,
    )


def compose_cores(
    soul_from: MemoryCore | SoulBasis | str,
    history_from: MemoryCore | EpisodicHistory,
    world_from: MemoryCore | WorldMountState,
    reflexes_from: MemoryCore | ReflexState,
    new_core_id: str,
) -> MemoryCore:
    """Compose a new `MemoryCore` from independent layer sources (enables 2×2 Soul-vs-Memory cross-swaps)."""
    if isinstance(soul_from, MemoryCore):
        soul = copy.deepcopy(soul_from.soul)
        soul_ref = f"{soul_from.core_id}@{soul_from.compute_core_sha256()[:12]}"
    else:
        soul = resolve_soul_preset(soul_from)
        soul_ref = f"soul:{soul.soul_id}"

    if isinstance(history_from, MemoryCore):
        history = copy.deepcopy(history_from.history)
        hist_ref = f"{history_from.core_id}@{history_from.compute_core_sha256()[:12]}"
        parent_sha = history_from.compute_core_sha256()
    elif isinstance(history_from, EpisodicHistory):
        history = copy.deepcopy(history_from)
        hist_ref = f"history:{history.sha256()[:12]}"
        parent_sha = soul_from.compute_core_sha256() if isinstance(soul_from, MemoryCore) else None
    else:
        raise TypeError("history_from must be a MemoryCore or EpisodicHistory")

    if isinstance(world_from, MemoryCore):
        world = copy.deepcopy(world_from.world)
        world_ref = f"{world_from.core_id}@{world_from.compute_core_sha256()[:12]}"
    elif isinstance(world_from, WorldMountState):
        world = copy.deepcopy(world_from)
        world_ref = f"world:{world.sha256()[:12]}"
    else:
        raise TypeError("world_from must be a MemoryCore or WorldMountState")

    if isinstance(reflexes_from, MemoryCore):
        reflexes = copy.deepcopy(reflexes_from.reflexes)
        reflex_ref = f"{reflexes_from.core_id}@{reflexes_from.compute_core_sha256()[:12]}"
    elif isinstance(reflexes_from, ReflexState):
        reflexes = copy.deepcopy(reflexes_from)
        reflex_ref = f"reflexes:{reflexes.sha256()[:12]}"
    else:
        raise TypeError("reflexes_from must be a MemoryCore or ReflexState")

    lineage: list[str] = []
    for src in (soul_from, history_from, world_from, reflexes_from):
        if isinstance(src, MemoryCore):
            sha = src.compute_core_sha256()
            if sha not in lineage:
                lineage.append(sha)

    now = round(time.time(), 6)
    return MemoryCore(
        core_id=str(new_core_id).strip(),
        soul=soul,
        history=history,
        world=world,
        reflexes=reflexes,
        parent_sha256=parent_sha,
        lineage=lineage,
        created_at=now,
        updated_at=now,
        composition={
            "soul_from": soul_ref,
            "history_from": hist_ref,
            "world_from": world_ref,
            "reflexes_from": reflex_ref,
        },
    )


def _soul_policy_signature(soul: SoulBasis) -> set[str]:
    sig: set[str] = set()
    for m in soul.growth_policy.failure_reflection_modes:
        sig.add(f"fail:{m}")
    for m in soul.growth_policy.consolidation_reflection_modes:
        sig.add(f"cons:{m}")
    for f in soul.growth_policy.delta_harvest_focus:
        sig.add(f"focus:{f.lower()}")
    return sig


def diff_cores(core_a: MemoryCore, core_b: MemoryCore) -> CoreDiff:
    """Compute layer-by-layer SHA diff, invariant/dead-end Jaccard, reflex divergence, and convergence score."""
    lh_a = core_a.layer_hashes()
    lh_b = core_b.layer_hashes()
    sha_a = core_a.compute_core_sha256()
    sha_b = core_b.compute_core_sha256()

    layer_diffs: dict[str, dict[str, Any]] = {}
    for layer in ("soul", "history", "world", "reflexes"):
        layer_diffs[layer] = {
            "sha_a": lh_a[layer],
            "sha_b": lh_b[layer],
            "identical": lh_a[layer] == lh_b[layer],
        }

    inv_a = core_a.history.extract_invariant_set()
    inv_b = core_b.history.extract_invariant_set()
    dnr_a = core_a.history.extract_do_not_revert_set()
    dnr_b = core_b.history.extract_do_not_revert_set()
    de_a = core_a.history.extract_dead_end_set()
    de_b = core_b.history.extract_dead_end_set()

    inv_jacc = _jaccard(inv_a, inv_b)
    dnr_jacc = _jaccard(dnr_a, dnr_b)
    de_jacc = _jaccard(de_a, de_b)

    routing_div = _distribution_tv_divergence(
        core_a.reflexes.routing_branch_counters,
        core_b.reflexes.routing_branch_counters,
    )
    hebbian_div = _hebbian_edge_divergence(
        core_a.reflexes.hebbian_edges,
        core_b.reflexes.hebbian_edges,
    )
    skip_a = float(core_a.reflexes.cow_stats.get("skip_rate", 0.0))
    skip_b = float(core_b.reflexes.cow_stats.get("skip_rate", 0.0))
    cow_skip_delta = round(skip_b - skip_a, 6)

    soul_mode_jacc = _jaccard(
        _soul_policy_signature(core_a.soul),
        _soul_policy_signature(core_b.soul),
    )

    convergence = (
        0.40 * inv_jacc
        + 0.25 * (1.0 - routing_div)
        + 0.20 * (1.0 - hebbian_div)
        + 0.15 * soul_mode_jacc
    )
    convergence = round(min(1.0, max(0.0, convergence)), 6)

    return CoreDiff(
        core_id_a=core_a.core_id,
        core_id_b=core_b.core_id,
        core_sha_a=sha_a,
        core_sha_b=sha_b,
        identical=(sha_a == sha_b),
        same_soul=(lh_a["soul"] == lh_b["soul"]),
        same_world=(lh_a["world"] == lh_b["world"]),
        soul_id_a=core_a.soul.soul_id,
        soul_id_b=core_b.soul.soul_id,
        layer_diffs=layer_diffs,
        invariant_jaccard=round(inv_jacc, 6),
        do_not_revert_jaccard=round(dnr_jacc, 6),
        dead_end_jaccard=round(de_jacc, 6),
        shared_invariants=sorted(inv_a & inv_b),
        only_in_a_invariants=sorted(inv_a - inv_b),
        only_in_b_invariants=sorted(inv_b - inv_a),
        event_count_a=len(core_a.history.events),
        event_count_b=len(core_b.history.events),
        event_count_delta=len(core_b.history.events) - len(core_a.history.events),
        routing_divergence=round(routing_div, 6),
        hebbian_divergence=round(hebbian_div, 6),
        cow_skip_rate_delta=cow_skip_delta,
        soul_mode_jaccard=round(soul_mode_jacc, 6),
        step_t_a=int(core_a.reflexes.step_t),
        step_t_b=int(core_b.reflexes.step_t),
        convergence_score=convergence,
    )


# ---------------------------------------------------------------------------
# MemoryCoreStore (Directory-Backed Repository of `.kvcore/` Bundles)
# ---------------------------------------------------------------------------

class MemoryCoreStore:
    """Content-addressed directory store managing `.kvcore/` bundles."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve(strict=False)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save(self, core: MemoryCore, *, tag: Optional[str] = None) -> Path:
        return save_checkpoint(core, self.root_dir, tag=tag)

    def load(self, bundle_name_or_path: str | Path) -> MemoryCore:
        cand = Path(bundle_name_or_path)
        if not cand.is_dir():
            cand = self.root_dir / str(bundle_name_or_path)
        return load_checkpoint(cand)

    def fork(
        self,
        src_bundle_or_core: str | Path | MemoryCore,
        new_core_id: str,
        *,
        soul_override: Optional[str | SoulBasis] = None,
        tag: Optional[str] = None,
    ) -> tuple[MemoryCore, Path]:
        src = src_bundle_or_core if isinstance(src_bundle_or_core, MemoryCore) else self.load(src_bundle_or_core)
        forked = fork_core(src, new_core_id, soul_override=soul_override)
        saved_path = self.save(forked, tag=tag)
        return forked, saved_path

    def diff(
        self,
        bundle_a: str | Path | MemoryCore,
        bundle_b: str | Path | MemoryCore,
    ) -> CoreDiff:
        ca = bundle_a if isinstance(bundle_a, MemoryCore) else self.load(bundle_a)
        cb = bundle_b if isinstance(bundle_b, MemoryCore) else self.load(bundle_b)
        return diff_cores(ca, cb)

    def list_checkpoints(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.root_dir.is_dir():
            return out
        for entry in sorted(self.root_dir.iterdir()):
            if not entry.is_dir() or not entry.name.endswith(".kvcore"):
                continue
            mpath = entry / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                out.append({
                    "bundle_dir": str(entry),
                    "name": entry.name,
                    "core_id": manifest.get("core_id"),
                    "soul_id": manifest.get("soul_id"),
                    "tag": manifest.get("tag"),
                    "core_sha256": manifest.get("core_sha256"),
                    "parent_sha256": manifest.get("parent_sha256"),
                    "step_t": manifest.get("step_t", 0),
                    "event_count": manifest.get("event_count", 0),
                })
            except Exception:
                continue
        return out


# ---------------------------------------------------------------------------
# HippocampalIndex <-> MemoryCore Sync Helpers
# ---------------------------------------------------------------------------

def snapshot_hebbian_edges(index: HippocampalIndex) -> dict[str, float]:
    """Thread-safe snapshot of Hebbian edges from `HippocampalIndex` -> canonical dict."""
    out: dict[str, float] = {}
    with index._lock:
        for (a, b), weight in index._hebbian_edges.items():
            key = f"{a}<->{b}" if a < b else f"{b}<->{a}"
            out[key] = round(float(weight), 6)
    return dict(sorted(out.items()))


def restore_hebbian_edges(index: HippocampalIndex, edges: Mapping[str, float]) -> int:
    """Thread-safe restore of canonical Hebbian edges into `HippocampalIndex`."""
    restored = 0
    with index._lock:
        for key, weight in edges.items():
            if "<->" not in str(key):
                continue
            a, b = str(key).split("<->", 1)
            a, b = a.strip(), b.strip()
            if not a or not b or a == b:
                continue
            pair = (a, b) if a < b else (b, a)
            w = max(-1.0, min(2.0, float(weight)))
            index._hebbian_edges[pair] = w
            index._hebbian_adj.setdefault(a, set()).add(b)
            index._hebbian_adj.setdefault(b, set()).add(a)
            restored += 1
    return restored


def snapshot_world_mounts(
    index: HippocampalIndex,
    *,
    workspace_root: str | Path = "",
    sigreg_checkpoint_path: Optional[str] = None,
    l3_concept_map_path: Optional[str] = None,
    read_only_shared: bool = False,
) -> WorldMountState:
    bricks = index.bricks_by_shelf("", include_stale=True)
    brick_ids = [b.brick_id for b in bricks]
    ast_hashes: dict[str, str] = {}
    for b in bricks:
        if b.canonical_ast_sha:
            key = b.file_paths[0] if b.file_paths else b.brick_id
            ast_hashes[key] = b.canonical_ast_sha
    return WorldMountState(
        workspace_root=str(Path(workspace_root).resolve(strict=False)) if str(workspace_root or "").strip() else "",
        l3_concept_map_path=l3_concept_map_path,
        brick_ids=brick_ids,
        ast_hashes=ast_hashes,
        sigreg_checkpoint_path=sigreg_checkpoint_path,
        read_only_shared=read_only_shared,
    )


# ---------------------------------------------------------------------------
# Side-by-Side Dual-Session Coordinator (`DualCoreSessionRunner`)
# ---------------------------------------------------------------------------

class DualCoreSessionRunner:
    """Side-by-side dual-session runner executing two isolated `StudioKernel` instances
    sharing the exact same read-only repo `.kvb` world mounts while maintaining isolated
    `MemoryCore` state (`L3_events`, `growth_policy`, `AgentTelemetryLog`, `WorkspaceCoWTracker`).
    """

    def __init__(
        self,
        session_a_core: MemoryCore,
        session_b_core: MemoryCore,
        shared_world: Optional[WorldMountState] = None,
        *,
        workspace_root: Optional[str | Path] = None,
        auto_persist: bool = False,
    ) -> None:
        # Lazy import avoids circular import between kernel.py and memory_core.py
        from kvlink.studio.kernel import StudioKernel

        self.core_a: MemoryCore = session_a_core.deep_copy()
        self.core_b: MemoryCore = session_b_core.deep_copy()

        if shared_world is not None:
            world_ro = copy.deepcopy(shared_world)
            world_ro.read_only_shared = True
            self.shared_world = world_ro
            self.core_a.world = copy.deepcopy(world_ro)
            self.core_b.world = copy.deepcopy(world_ro)
        else:
            ws_str = (
                str(Path(workspace_root).resolve(strict=False))
                if workspace_root is not None
                else (self.core_a.world.workspace_root or self.core_b.world.workspace_root or str(Path.cwd()))
            )
            self.shared_world = WorldMountState(
                workspace_root=ws_str,
                l3_concept_map_path=self.core_a.world.l3_concept_map_path or self.core_b.world.l3_concept_map_path,
                brick_ids=sorted(set(self.core_a.world.brick_ids) | set(self.core_b.world.brick_ids)),
                ast_hashes={**self.core_b.world.ast_hashes, **self.core_a.world.ast_hashes},
                sigreg_checkpoint_path=self.core_a.world.sigreg_checkpoint_path or self.core_b.world.sigreg_checkpoint_path,
                read_only_shared=True,
            )
            self.core_a.world = copy.deepcopy(self.shared_world)
            self.core_b.world = copy.deepcopy(self.shared_world)

        eff_ws = Path(
            workspace_root
            if workspace_root is not None
            else (self.shared_world.workspace_root or Path.cwd())
        ).resolve(strict=False)

        # Two completely isolated StudioKernel instances (separate state_dirs when persisted, or pure in-memory)
        self._ephemeral_tmp: Optional[tempfile.TemporaryDirectory[str]] = None
        state_a: Optional[Path] = None
        state_b: Optional[Path] = None
        if not auto_persist:
            self._ephemeral_tmp = tempfile.TemporaryDirectory(prefix="kvcore_dual_")
            base = Path(self._ephemeral_tmp.name)
            state_a = base / "state_a"
            state_b = base / "state_b"

        self.kernel_a = StudioKernel(
            workspace_root=eff_ws,
            auto_persist=auto_persist,
            state_dir=state_a,
            memory_core=self.core_a,
        )
        self.kernel_b = StudioKernel(
            workspace_root=eff_ws,
            auto_persist=auto_persist,
            state_dir=state_b,
            memory_core=self.core_b,
        )
        self.edit_log: list[dict[str, Any]] = []
        self.route_log: list[dict[str, Any]] = []

    def close(self) -> None:
        if self._ephemeral_tmp is not None:
            self._ephemeral_tmp.cleanup()
            self._ephemeral_tmp = None

    def register_shared_brick(
        self,
        brick_id: str,
        *,
        body_text: str = "",
        file_paths: Sequence[str] = (),
        domain: Optional[str] = None,
        sigreg_embedding: Optional[Any] = None,
        lang: Optional[str] = None,
    ) -> dict[str, Any]:
        """Mount an identical read-only `.kvb` brick into BOTH isolated kernels' world indexes."""
        rec_a = self.kernel_a.hippocampal_index.register_brick(
            brick_id,
            body_text=body_text,
            file_paths=file_paths,
            domain=domain,
            sigreg_embedding=sigreg_embedding,
        )
        rec_b = self.kernel_b.hippocampal_index.register_brick(
            brick_id,
            body_text=body_text,
            file_paths=file_paths,
            domain=domain,
            sigreg_embedding=sigreg_embedding,
        )
        fp = file_paths[0] if file_paths else ""
        ast_h = ""
        if body_text and fp:
            ast_h = self.kernel_a.cow_tracker.seed_source(fp, body_text, brick_id=brick_id, lang=lang)
            self.kernel_b.cow_tracker.seed_source(fp, body_text, brick_id=brick_id, lang=lang)
        elif body_text:
            ast_h = canonical_ast_hash(body_text, lang=lang or "python")

        if brick_id not in self.shared_world.brick_ids:
            self.shared_world.brick_ids = sorted(set(self.shared_world.brick_ids) | {brick_id})
        if ast_h:
            key = fp or brick_id
            self.shared_world.ast_hashes[key] = ast_h

        self.core_a.world = copy.deepcopy(self.shared_world)
        self.core_b.world = copy.deepcopy(self.shared_world)
        return {
            "brick_id": brick_id,
            "call_number_a": rec_a.call_number.canonical,
            "call_number_b": rec_b.call_number.canonical,
            "ast_hash": ast_h,
        }

    def broadcast_file_edit(
        self,
        brick_id: str,
        path: str,
        old_src: str,
        new_src: str,
        lang: str = "python",
        why: str = "",
        *,
        do_not_revert: Sequence[str] = (),
        dead_ends_rejected: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Apply the identical file edit to both isolated sessions and compare AST-CoW + causal ledger entries."""
        res_a = self.kernel_a.check_cow_file_edit(
            file_path=path,
            new_source=new_src,
            brick_id=brick_id,
            old_source=old_src,
            lang=lang,
            reason=why or "dual_session_file_edit",
        )
        res_b = self.kernel_b.check_cow_file_edit(
            file_path=path,
            new_source=new_src,
            brick_id=brick_id,
            old_source=old_src,
            lang=lang,
            reason=why or "dual_session_file_edit",
        )
        ev_a_cow = res_a["event"]
        ev_b_cow = res_b["event"]

        # Append structured CausalEvent into each session's isolated EpisodicHistory
        summary_a = (
            f"{ev_a_cow['action']} on {shown_name(path or brick_id)} "
            f"(preserved={ev_a_cow['preserved_bricks_pct']}%, soul={self.core_a.soul.soul_id})"
        )
        summary_b = (
            f"{ev_b_cow['action']} on {shown_name(path or brick_id)} "
            f"(preserved={ev_b_cow['preserved_bricks_pct']}%, soul={self.core_b.soul.soul_id})"
        )

        # Soul-shaped invariant extraction: strict_systems_engineer auto-locks AST hash invariants on semantic edits
        dnr_a = list(do_not_revert)
        dnr_b = list(do_not_revert)
        if not ev_a_cow["cosmetic"] and "ast_invariants" in self.core_a.soul.growth_policy.delta_harvest_focus:
            dnr_a.append(f"ast_hash:{shown_name(path or brick_id)}={ev_a_cow['new_ast_hash'][:16]}")
        if not ev_b_cow["cosmetic"] and "ast_invariants" in self.core_b.soul.growth_policy.delta_harvest_focus:
            dnr_b.append(f"ast_hash:{shown_name(path or brick_id)}={ev_b_cow['new_ast_hash'][:16]}")

        ledger_a = self.core_a.history.append_event(
            brick_id=brick_id,
            target=path or brick_id,
            change_summary=summary_a,
            why=why,
            do_not_revert=dnr_a,
            dead_ends_rejected=list(dead_ends_rejected),
            source_tag="file_edit",
            metadata={
                "cow_action": ev_a_cow["action"],
                "cosmetic": ev_a_cow["cosmetic"],
                "new_ast_hash": ev_a_cow["new_ast_hash"],
                "harvest_focus": list(self.core_a.soul.growth_policy.delta_harvest_focus),
            },
        )
        ledger_b = self.core_b.history.append_event(
            brick_id=brick_id,
            target=path or brick_id,
            change_summary=summary_b,
            why=why,
            do_not_revert=dnr_b,
            dead_ends_rejected=list(dead_ends_rejected),
            source_tag="file_edit",
            metadata={
                "cow_action": ev_b_cow["action"],
                "cosmetic": ev_b_cow["cosmetic"],
                "new_ast_hash": ev_b_cow["new_ast_hash"],
                "harvest_focus": list(self.core_b.soul.growth_policy.delta_harvest_focus),
            },
        )

        record = {
            "brick_id": brick_id,
            "path": path,
            "cow_action_match": ev_a_cow["action"] == ev_b_cow["action"],
            "preserved_pct_delta": round(
                float(ev_b_cow["preserved_bricks_pct"]) - float(ev_a_cow["preserved_bricks_pct"]), 4
            ),
            "session_a": {
                "core_id": self.core_a.core_id,
                "soul_id": self.core_a.soul.soul_id,
                "cow_event": ev_a_cow,
                "causal_event": ledger_a.to_dict(),
            },
            "session_b": {
                "core_id": self.core_b.core_id,
                "soul_id": self.core_b.soul.soul_id,
                "cow_event": ev_b_cow,
                "causal_event": ledger_b.to_dict(),
            },
            "ledger_lengths": (len(self.core_a.history.events), len(self.core_b.history.events)),
        }
        self.edit_log.append(record)
        return record

    def broadcast_route_query(
        self,
        text: str,
        est_tokens: Optional[int] = None,
        query: Optional[str] = None,
        *,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        max_k: int = 1,
    ) -> dict[str, Any]:
        """Route identically on both sessions under each core's active `router_overrides` and log divergence."""
        res_a = self.kernel_a.auto_route_document(
            text,
            query=query,
            est_tokens=est_tokens,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            max_k=max_k,
        )
        res_b = self.kernel_b.auto_route_document(
            text,
            query=query,
            est_tokens=est_tokens,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            max_k=max_k,
        )

        branch_diverged = res_a["final_branch"] != res_b["final_branch"]
        compose_diverged = res_a["compose_mode"] != res_b["compose_mode"]
        channel_diverged = res_a["channel_used"] != res_b["channel_used"]
        bricks_diverged = list(res_a["selected_brick_ids"]) != list(res_b["selected_brick_ids"])

        record = {
            "branch_diverged": branch_diverged,
            "compose_mode_diverged": compose_diverged,
            "channel_diverged": channel_diverged,
            "selected_bricks_diverged": bricks_diverged,
            "any_diverged": bool(branch_diverged or compose_diverged or channel_diverged or bricks_diverged),
            "session_a": {
                "core_id": self.core_a.core_id,
                "soul_id": self.core_a.soul.soul_id,
                "final_branch": res_a["final_branch"],
                "compose_mode": res_a["compose_mode"],
                "channel_used": res_a["channel_used"],
                "selected_brick_ids": list(res_a["selected_brick_ids"]),
                "sigreg_margin_threshold": self.kernel_a.auto_router.sigreg_margin_threshold,
                "compose_mode_k_threshold": self.kernel_a.auto_router.compose_mode_k_threshold,
                "result": res_a,
            },
            "session_b": {
                "core_id": self.core_b.core_id,
                "soul_id": self.core_b.soul.soul_id,
                "final_branch": res_b["final_branch"],
                "compose_mode": res_b["compose_mode"],
                "channel_used": res_b["channel_used"],
                "selected_brick_ids": list(res_b["selected_brick_ids"]),
                "sigreg_margin_threshold": self.kernel_b.auto_router.sigreg_margin_threshold,
                "compose_mode_k_threshold": self.kernel_b.auto_router.compose_mode_k_threshold,
                "result": res_b,
            },
        }
        self.route_log.append(record)
        return record

    def _sync_both(self) -> None:
        self.kernel_a.sync_active_memory_core()
        self.kernel_b.sync_active_memory_core()
        # Keep read-only shared world metadata synchronized
        self.core_a.world.read_only_shared = True
        self.core_b.world.read_only_shared = True

    def snapshot_pair(self, root_dir: str | Path, step_tag: str) -> dict[str, Any]:
        """Atomically save both sessions' `.kvcore/` checkpoints tagged with `step_tag`."""
        self._sync_both()
        path_a = save_checkpoint(self.core_a, root_dir, tag=step_tag)
        path_b = save_checkpoint(self.core_b, root_dir, tag=step_tag)
        return {
            "step_tag": str(step_tag),
            "bundle_a": str(path_a),
            "bundle_b": str(path_b),
            "core_id_a": self.core_a.core_id,
            "core_id_b": self.core_b.core_id,
            "core_sha_a": self.core_a.compute_core_sha256(),
            "core_sha_b": self.core_b.compute_core_sha256(),
        }

    def compare_pair(self) -> dict[str, Any]:
        """Return `diff_cores()`, telemetry deltas, and convergence score for benchmarking."""
        self._sync_both()
        diff = diff_cores(self.core_a, self.core_b)
        tel_a = self.kernel_a.get_agent_telemetry_summary()
        tel_b = self.kernel_b.get_agent_telemetry_summary()

        ta = tel_a["telemetry"]
        tb = tel_b["telemetry"]
        ca = tel_a["cow_tracker"]
        cb = tel_b["cow_tracker"]

        telemetry_delta = {
            "total_events_delta": int(tb.get("total_events", 0)) - int(ta.get("total_events", 0)),
            "cow_total_edits_delta": int(cb.get("total_edits", 0)) - int(ca.get("total_edits", 0)),
            "cow_skip_rate_delta": round(float(cb.get("skip_rate", 0.0)) - float(ca.get("skip_rate", 0.0)), 4),
            "mean_prefill_saved_pct_delta": round(
                float(tb.get("mean_prefill_saved_pct") or 0.0) - float(ta.get("mean_prefill_saved_pct") or 0.0), 4
            ),
            "reset_triggers_delta": int(tb.get("reset_triggers", 0)) - int(ta.get("reset_triggers", 0)),
            "route_divergences": sum(1 for r in self.route_log if r.get("any_diverged")),
            "total_routes_broadcast": len(self.route_log),
            "total_edits_broadcast": len(self.edit_log),
        }
        return {
            "ok": True,
            "diff": diff.to_dict(),
            "convergence_score": diff.convergence_score,
            "telemetry_a": tel_a,
            "telemetry_b": tel_b,
            "telemetry_delta": telemetry_delta,
        }


# ---------------------------------------------------------------------------
# Synaptic Tagging & Capture (STC-SHY-30R) Module-Level Helpers
# ---------------------------------------------------------------------------

def _resolve_episodic_history(target: MemoryCore | EpisodicHistory) -> EpisodicHistory:
    if isinstance(target, MemoryCore):
        return target.history
    if isinstance(target, EpisodicHistory):
        return target
    raise TypeError(f"Expected MemoryCore or EpisodicHistory (got {type(target).__name__})")


def tag_provisional_event(
    target: MemoryCore | EpisodicHistory,
    event: Optional[CausalEvent] = None,
    *,
    turn_id: Optional[int] = None,
    timestamp: Optional[float] = None,
    brick_id: Optional[str] = None,
    rev: Optional[int] = None,
    event_target: str = "",
    change_summary: str = "",
    why: str = "",
    do_not_revert: Sequence[str] = (),
    dead_ends_rejected: Sequence[str] = (),
    source_tag: str = "file_edit",
    metadata: Optional[Mapping[str, Any]] = None,
    event_id: Optional[str] = None,
    parent_event_ids: Sequence[str] = (),
    verification_tier: Optional[str] = None,
    pinned_anchors: Sequence[str] = (),
    ttl_wraps: int = DEFAULT_STC_TTL_WRAPS,
    tag_strength: float = 1.0,
    auto_capture_roots: bool = True,
) -> CausalEvent:
    """Attach a decaying provisional synaptic tag to an event in a `MemoryCore` or `EpisodicHistory`."""
    hist = _resolve_episodic_history(target)
    ev = hist.tag_provisional_event(
        event=event,
        turn_id=turn_id,
        timestamp=timestamp,
        brick_id=brick_id,
        rev=rev,
        target=event_target,
        change_summary=change_summary,
        why=why,
        do_not_revert=do_not_revert,
        dead_ends_rejected=dead_ends_rejected,
        source_tag=source_tag,
        metadata=metadata,
        event_id=event_id,
        parent_event_ids=parent_event_ids,
        verification_tier=verification_tier,
        pinned_anchors=pinned_anchors,
        ttl_wraps=ttl_wraps,
        tag_strength=tag_strength,
        auto_capture_roots=auto_capture_roots,
    )
    if isinstance(target, MemoryCore):
        target.updated_at = round(time.time(), 6)
    return ev


def capture_tagged_events_on_surprise(
    target: MemoryCore | EpisodicHistory,
    trigger_event_id: str,
    surprise_kind: str,
    causal_window: int = DEFAULT_STC_CAUSAL_WINDOW,
    *,
    prp_strength: float = 1.0,
    tag_tau_turns: float = DEFAULT_STC_TAG_TAU_TURNS,
    capture_threshold: float = DEFAULT_STC_CAPTURE_THRESHOLD,
    promote_to_lessons: bool = True,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Permanently capture a surprise burst & its retroactive causal-parent DAG in `.kvcore/`."""
    hist = _resolve_episodic_history(target)
    res = hist.capture_tagged_events_on_surprise(
        trigger_event_id=trigger_event_id,
        surprise_kind=surprise_kind,
        causal_window=causal_window,
        prp_strength=prp_strength,
        tag_tau_turns=tag_tau_turns,
        capture_threshold=capture_threshold,
        promote_to_lessons=promote_to_lessons,
        deduplicate=deduplicate,
    )
    if isinstance(target, MemoryCore):
        target.updated_at = round(time.time(), 6)
    return res


def sweep_decayed_tags(
    target: MemoryCore | EpisodicHistory,
    *,
    wraps_elapsed: int = 1,
    decay_factor: float = 0.70,
    min_tag_strength: float = 0.05,
    prune_expired: bool = True,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Decay provisional tags across `75%` wrap boundaries and prune expired routine events."""
    hist = _resolve_episodic_history(target)
    res = hist.sweep_decayed_tags(
        wraps_elapsed=wraps_elapsed,
        decay_factor=decay_factor,
        min_tag_strength=min_tag_strength,
        prune_expired=prune_expired,
        deduplicate=deduplicate,
    )
    if isinstance(target, MemoryCore):
        target.updated_at = round(time.time(), 6)
    return res


def consolidate_sleep_dedup(
    target: MemoryCore | EpisodicHistory,
    *,
    only_captured_or_permanent: bool = False,
) -> dict[str, Any]:
    """Run Deduplicate-Never-Summarize sleep consolidation on a `MemoryCore` or `EpisodicHistory`."""
    hist = _resolve_episodic_history(target)
    res = hist.consolidate_sleep_dedup(
        only_captured_or_permanent=only_captured_or_permanent,
    )
    if isinstance(target, MemoryCore):
        target.updated_at = round(time.time(), 6)
    return res


def reconsolidate_on_recall(
    target: MemoryCore | EpisodicHistory,
    event_id: str,
    *,
    surprise_kind: str,
    ttl_refresh: int = DEFAULT_STC_TTL_WRAPS,
    tag_boost: float = 0.20,
    promote_on_recall: bool = False,
    hippocampal_index: Optional[HippocampalIndex] = None,
    salience_boost: float = DEFAULT_RECONSOLIDATION_BOOST,
) -> dict[str, Any]:
    """REALM-style post-retrieval reconsolidation on a `MemoryCore` or `EpisodicHistory`."""
    hist = _resolve_episodic_history(target)
    res = hist.reconsolidate_on_recall(
        event_id,
        surprise_kind=surprise_kind,
        ttl_refresh=ttl_refresh,
        tag_boost=tag_boost,
        promote_on_recall=promote_on_recall,
        hippocampal_index=hippocampal_index,
        salience_boost=salience_boost,
    )
    if isinstance(target, MemoryCore):
        target.updated_at = round(time.time(), 6)
    return res


__all__ = [
    "CausalEvent",
    "CoreDiff",
    "CoreIntegrityError",
    "DEFAULT_CORE_MAX_TOKENS",
    "DEFAULT_STC_CAPTURE_THRESHOLD",
    "DEFAULT_STC_CAUSAL_WINDOW",
    "DEFAULT_STC_TAG_TAU_TURNS",
    "DEFAULT_STC_TTL_WRAPS",
    "DualCoreSessionRunner",
    "EpisodicHistory",
    "GrowthPolicy",
    "HARD_FLOOR_CORE_MAX_TOKENS",
    "KVCORE_FORMAT_VERSION",
    "LAYER_FILENAMES",
    "MemoryCore",
    "MemoryCoreStore",
    "ReflexState",
    "SOUL_PRESETS",
    "SoulBasis",
    "VALID_EVENT_SOURCE_TAGS",
    "VALID_STC_STATES",
    "VALID_SURPRISE_KINDS",
    "WorldMountState",
    "capture_tagged_events_on_surprise",
    "compose_cores",
    "consolidate_sleep_dedup",
    "create_core",
    "diff_cores",
    "extract_temporal_anchors",
    "fork_core",
    "list_soul_presets",
    "load_checkpoint",
    "reconsolidate_on_recall",
    "resolve_soul_preset",
    "restore_hebbian_edges",
    "save_checkpoint",
    "snapshot_hebbian_edges",
    "snapshot_world_mounts",
    "sweep_decayed_tags",
    "tag_provisional_event",
]
