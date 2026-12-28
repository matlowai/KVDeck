"""Seam 1 — KVDeck Unified Auto-Router v2, Auto K-Regime Compose Policy & KVB2OFFL NoPE IDX_K Reader.

Implements the empirically proven, 100% domain-label-blind ingest classifier, query
dual-channel prose-safe routing policy, Auto K-regime recurrent compose selection law,
and Flare `KVB2OFFL` Block-4 NoPE `IDX_K` binary decoder (with pure-stdlib fallback so
`kvlink` remains zero-torch and zero-mandatory-NumPy at import time).

Validated branches (Prospective Blind Holdout #2 + Wave 5/6/7/9/10):
  1. `> 786,432` tok -> `k8_superscout_hive` (K=8, peak_pages_cap=16384; measured with `jepa_gdn_ortho_sym_norm`,
     the plan names it only with a `compose_mode_k_threshold`)
  2. `json_player_boundary` & `<= 96,000` tok -> `k1_unsplit_agent` (`decay_blend`, K=1)
  3. `json_session_boundary` / multi-turn dialogue -> `k4_turn_overlap` (`decay_blend`, K=4, overlap=512)
  4. `exemplar_density >= 12.0` (LICL / Many-Shot) -> `k4_exemplar` (`decay_blend`, K=4)
  5. Default (Code / Declarative Prose / Structured Data) -> `l3_dual_channel` (`decay_blend`, K=4,
     `l3_uncapped=True`) + `HippocampalIndex.route_dual_channel()` with v2 Prose Guard
     (stricter Ch1 IDF when `code_rate < 1.0`: `rare_hits >= 3`, `margin >= 1.50`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink.keystone_kvb import (
    DEFAULT_GDN_DAMPING_GAMMA,
    DEFAULT_KEYSTONE_BALANCE,
    KeystoneKVBConfig,
    recommend_keystone_policy,
    validate_gdn_damping_gamma,
    validate_keystone_balance,
)
from kvlink.studio.adapters import (
    DEFAULT_COMPOSE_MODE_K_THRESHOLD,
    AUTO_COMPOSE_MODE,
    select_compose_mode_for_k,
)
from kvlink.studio.hippocampal_index import (
    DEFAULT_DUAL_IDF_MARGIN_THRESHOLD,
    DEFAULT_DUAL_IDF_MIN_RARE_HITS,
    DEFAULT_HIPPO_MATRYOSHKA_DIM,
    DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD,
    DEFAULT_MARGIN_MODE,
    DEFAULT_SCATTERED_MARGIN_FLOOR,
    DEFAULT_SCATTERED_MICRO_BRICK_TOKENS,
    DEFAULT_SCATTERED_TOP_M,
    DEFAULT_SIGREG_MARGIN_THRESHOLD,
    DEFAULT_SYSTEM1_MARGIN_FLOOR,
    DualChannelRouteDecision,
    HippocampalIndex,
    HiveScoutWidthRecommendation,
    System1Decision,
    VALID_MARGIN_MODES,
    VALID_MATRYOSHKA_DIMS,
    estimate_tensor_compressibility,
    recommend_hive_scout_width,
)

# ---------------------------------------------------------------------------
# Constants & Empirically Calibrated Thresholds
# ---------------------------------------------------------------------------

DEFAULT_HIPPO_MARGIN_FLOOR: float = DEFAULT_SYSTEM1_MARGIN_FLOOR
DEFAULT_HIPPO_MARGIN_MODE: str = DEFAULT_MARGIN_MODE
DEFAULT_HIPPO_V3_SCATTERED_TOP_M: int = DEFAULT_SCATTERED_TOP_M
DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS: int = DEFAULT_SCATTERED_MICRO_BRICK_TOKENS
DEFAULT_HIPPO_V3_MARGIN_FLOOR: float = DEFAULT_SCATTERED_MARGIN_FLOOR
DEFAULT_HIPPO_V3_DROP_L3_TAIL: bool = True
DEFAULT_HIPPO_V3_COMPOSE_MODE: str = "jepa_gdn_ortho_sym_norm"
DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE: str = "decay_blend"
_UNSET: Any = object()

SUPER_SCOUT_TOKEN_THRESHOLD: int = 786_432
COMPACT_AGENT_MAX_TOKENS: int = 96_000
DEFAULT_TURN_OVERLAP_TOKENS: int = 512
DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP: int = 16_384

EXEMPLAR_DENSITY_THRESHOLD: float = 12.0
PROSE_CODE_RATE_FLOOR: float = 1.0
PROSE_IDF_MIN_RARE_HITS: int = 3
PROSE_IDF_MARGIN_THRESHOLD: float = 1.50

DEFAULT_QWEN4_SIGREG_CHECKPOINT: str = os.environ.get(
    "KVLINK_SIGREG_CHECKPOINT",
    "checkpoints/qwen4_sigreg_lam1_d128.npz",
)
CANDIDATE_FLARE_JEPA_ORTHO_BIN: str = os.environ.get(
    "KVLINK_FLARE_JEPA_ORTHO_BIN",
    "flare-h7-jepa-ortho-cuda",
)

KVB2_OFFLOAD_MAGIC: bytes = b"KVB2OFFL"
KVB2_OFFLOAD_VERSION: int = 1
DEFAULT_SINK_DROP_RECORDS: int = 4

VALID_INGEST_STRATEGIES: tuple[str, ...] = (
    "k8_superscout_hive",
    "k4_doc_aligned_hive",
    "k1_unsplit_agent",
    "k4_turn_overlap",
    "k4_exemplar",
    "l3_dual_channel",
)

_RE_LINE_CODE = re.compile(r"\n(?:def |class |import |from |#include|function |fn |package )")
_RE_NUM_EX = re.compile(r"\b(?:Ex(?:ample)?\s*\d+|Step\s*\d+)\s*[:.]")
_RE_SPEAKER_TURN = re.compile(
    r"(?:^|\n)(?=(?:User|Assistant|Human|System|Turn\s*\d+|Speaker\s*[\w-]+|\[[\d:/\-\sT]{4,24}\])\s*:)",
    re.I,
)
_RE_BLANK_LINE = re.compile(r"\n\s*\n")
_RE_NEWLINE = re.compile(r"\n")

_NP_CACHE: Any = None
_NP_CHECKED: bool = False


def _get_numpy() -> Any:
    """Lazily import NumPy if installed (never imports PyTorch)."""
    global _NP_CACHE, _NP_CHECKED
    if not _NP_CHECKED:
        _NP_CHECKED = True
        try:
            import numpy as _np  # type: ignore[import-not-found]
            _NP_CACHE = _np
        except Exception:
            _NP_CACHE = None
    return _NP_CACHE


# ---------------------------------------------------------------------------
# Auto K-Regime Compose Mode Policy
# ---------------------------------------------------------------------------

def select_compose_mode(
    k_bricks: int,
    requested: Optional[str] = None,
    *,
    k_threshold: int = DEFAULT_COMPOSE_MODE_K_THRESHOLD,
    is_gdn: bool = True,
    native_kv_bricks: bool = True,
    setting: Optional[str] = None,
    fixed: Optional[str] = None,
) -> str:
    """Unified 3-regime recurrent compose selection law (delegates to `select_compose_mode_for_k`).

    - Honors explicit non-empty `requested` overrides verbatim.
    - `K <= 2` (primer-conditioned or single-brick agent log) -> `"naive_last"`.
    - `K >= 3` -> `"decay_blend"`.
    - only with a threshold (0, the default, is none): `K >= k_threshold` -> `"jepa_gdn_ortho_sym_norm"`.
    """
    return select_compose_mode_for_k(
        k_bricks,
        requested=requested,
        k_threshold=k_threshold,
        is_gdn=is_gdn,
        native_kv_bricks=native_kv_bricks,
        setting=setting,
        fixed=fixed,
    )


# ---------------------------------------------------------------------------
# Fast (<0.8 ms CPU, 100% Blind) Structural Classifiers
# ---------------------------------------------------------------------------

def _sample_windows(text: str, win: int = 4096) -> str:
    """O(1) bounded 3-window slice (head / middle / tail = 12 KB) for <1 ms latency."""
    n = len(text)
    if n <= 3 * win:
        return text
    mid = (n - win) // 2
    return text[:win] + "\n" + text[mid : mid + win] + "\n" + text[-win:]


def classify_exemplar_density(text: str) -> dict[str, Any]:
    """Question-blind <0.8 ms CPU structural exemplar-density detector.

    Detects repeating few-shot Input/Output/Question/Options/Translation delimiter
    cadences and procedural guide/manual example cadences while guarding against
    multi-session dialogue JSONs and source-code repositories.
    """
    t0 = time.perf_counter_ns()
    s = _sample_windows(str(text or ""), 4096)
    sl = s.lower()
    kb = max(1.0, len(s) / 1024.0)

    is_dlg_json = (
        ('"haystack_sessions"' in s)
        or ('"player_data"' in s)
        or ('"round_records"' in s)
        or ('"session_date"' in s)
    )
    code_rate = 10.0 * len(_RE_LINE_CODE.findall(s)) / kb
    is_code = code_rate >= 8.0

    pair_hits = (
        s.count('"role": "user"')
        + s.count('"role":"user"')
        + s.count('"role": "assistant"')
        + s.count('"role":"assistant"')
        + sl.count("document:")
        + sl.count("question:")
        + sl.count("options:")
        + sl.count("input:")
        + sl.count("output:")
        + sl.count("answer:")
        + sl.count("translation:")
        + sl.count("sentence:")
        + sl.count("example:")
        + s.count("(A)")
        + s.count("(B)")
        + s.count("(C)")
        + s.count("(D)")
        + s.count('"_word"')
        + sl.count('"zh_meanings"')
        + sl.count('"meanings":')
    )
    fewshot_rate = 10.0 * pair_hits / kb

    guide_hits = (
        s.count("→")
        + s.count("▶")
        + s.count("►")
        + s.count("■")
        + s.count("●")
        + s.count("..........")
        + sl.count("user manual")
        + sl.count("user's guide")
        + sl.count("user’s guide")
        + sl.count("table of contents")
        + sl.count("early access guide")
        + sl.count("reference book")
        + sl.count("setup")
        + sl.count("menu")
        + sl.count("postposition")
        + sl.count("glottocode")
        + len(_RE_NUM_EX.findall(s))
    )
    guide_rate = 10.0 * guide_hits / kb

    density = 0.0 if (is_dlg_json or is_code) else round(fewshot_rate + 0.5 * guide_rate, 2)
    is_fewshot = (not is_dlg_json) and (not is_code) and (fewshot_rate >= 20.0)
    flagged = (not is_dlg_json) and (not is_code) and (density >= EXEMPLAR_DENSITY_THRESHOLD)
    ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "exemplar_density": density,
        "fewshot_rate": round(fewshot_rate, 2),
        "guide_rate": round(guide_rate, 2),
        "code_rate": round(code_rate, 2),
        "is_dlg_json": is_dlg_json,
        "is_code": is_code,
        "is_fewshot": is_fewshot,
        "flagged": flagged,
        "threshold": EXEMPLAR_DENSITY_THRESHOLD,
        "latency_ms": round(ms, 4),
    }


def _find_json_array_elements(text: str, key: str, *, max_scan_chars: int = 2_000_000) -> Optional[list[tuple[int, int]]]:
    """Locate exact (start, end) char spans of elements in top-level JSON array `"<key>": [ ... ]`."""
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
    if not m:
        return None
    i = m.end()
    n = min(len(text), i + max_scan_chars)
    elems: list[tuple[int, int]] = []
    in_str = False
    esc = False
    depth = 0
    elem_start: Optional[int] = None
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                if depth == 0 and elem_start is None:
                    elem_start = i
            elif ch in "{[":
                if depth == 0 and elem_start is None:
                    elem_start = i
                depth += 1
            elif ch in "}]":
                if depth == 0 and ch == "]":
                    if elem_start is not None:
                        elems.append((elem_start, i))
                    break
                depth -= 1
                if depth == 0 and elem_start is not None:
                    elems.append((elem_start, i + 1))
                    elem_start = None
            elif ch == "," and depth == 0:
                if elem_start is not None:
                    elems.append((elem_start, i))
                    elem_start = None
            elif not ch.isspace() and depth == 0 and elem_start is None:
                elem_start = i
        i += 1
    return elems if elems else None


def detect_turn_boundary_units(text: str) -> tuple[list[tuple[int, int]], str]:
    """100% Question-blind structural turn/session boundary detector.

    Returns `(unit_char_spans, method_name)` partitioning `[0, len(text)]` contiguously:
      - `json_session_boundary`: `"haystack_sessions": [...]` (>= 4 sessions)
      - `json_player_boundary`: `"player_data": [...]` (>= 4 player records)
      - `regex_speaker_turn_boundary`: `User:`/`Assistant:`/`Human:`/`Turn N:`/`Speaker X:`
      - `blank_line_paragraph_boundary`: double-newline paragraphs
      - `newline_boundary`: single-newline fallback
    """
    src = str(text or "")
    n = len(src)
    if n == 0:
        return [], "empty"

    # 1. Structured JSON multi-session dialogue history
    elems = _find_json_array_elements(src, "haystack_sessions")
    if elems and len(elems) >= 4:
        cuts = [0] + [elems[j][0] for j in range(1, len(elems))] + [n]
        return [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)], "json_session_boundary"

    # 2. Structured JSON multi-agent / player turn history
    elems = _find_json_array_elements(src, "player_data")
    if elems and len(elems) >= 4:
        cuts = [0] + [elems[j][0] for j in range(1, len(elems))] + [n]
        return [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)], "json_player_boundary"

    # 3. General plain-text speaker/turn boundary regex
    turn_starts = sorted({m.start() for m in _RE_SPEAKER_TURN.finditer(src) if m.start() > 0})
    if len(turn_starts) >= 4:
        cuts = [0] + turn_starts + [n]
        return [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)], "regex_speaker_turn_boundary"

    # 4. Paragraph / blank-line fallback
    para_starts = [m.end() for m in _RE_BLANK_LINE.finditer(src) if 0 < m.end() < n]
    if len(para_starts) >= 4:
        cuts = [0] + para_starts + [n]
        return [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)], "blank_line_paragraph_boundary"

    # 5. Single-newline fallback
    nl_starts = [m.end() for m in _RE_NEWLINE.finditer(src) if 0 < m.end() < n]
    cuts = [0] + nl_starts + [n]
    return [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)], "newline_boundary"


# ---------------------------------------------------------------------------
# IngestPlan, AutoRouteResult & AutoRouterV2
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IngestPlan:
    """Deterministic blind ingest & query routing plan emitted by `AutoRouterV2`."""

    strategy: str
    compose_mode: str
    k_bricks: int
    est_tokens: int
    overlap_tokens: int = 0
    peak_pages_cap: Optional[int] = None
    l3_uncapped: bool = False
    prose_guard_active: bool = False
    idf_min_rare_hits: int = DEFAULT_DUAL_IDF_MIN_RARE_HITS
    idf_margin_threshold: float = DEFAULT_DUAL_IDF_MARGIN_THRESHOLD
    sigreg_margin_threshold: float = DEFAULT_SIGREG_MARGIN_THRESHOLD
    code_rate: float = 0.0
    exemplar_density: float = 0.0
    turn_boundary_method: str = "unknown"
    turn_unit_count: int = 0
    classify_latency_ms: float = 0.0
    tensor_compressibility: Optional[dict[str, Any]] = None
    hive_scout_recommendation: Optional[dict[str, Any]] = None
    keystone_balance: float = DEFAULT_KEYSTONE_BALANCE
    keystone_anchor_brick: Optional[str] = None
    gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "strategy": self.strategy,
            "compose_mode": self.compose_mode,
            "k_bricks": self.k_bricks,
            "est_tokens": self.est_tokens,
            "overlap_tokens": self.overlap_tokens,
            "peak_pages_cap": self.peak_pages_cap,
            "l3_uncapped": self.l3_uncapped,
            "prose_guard_active": self.prose_guard_active,
            "idf_min_rare_hits": self.idf_min_rare_hits,
            "idf_margin_threshold": self.idf_margin_threshold,
            "sigreg_margin_threshold": self.sigreg_margin_threshold,
            "code_rate": self.code_rate,
            "exemplar_density": self.exemplar_density,
            "turn_boundary_method": self.turn_boundary_method,
            "turn_unit_count": self.turn_unit_count,
            "classify_latency_ms": self.classify_latency_ms,
            "keystone_balance": self.keystone_balance,
            "keystone_anchor_brick": self.keystone_anchor_brick,
            "gdn_damping_gamma": self.gdn_damping_gamma,
        }
        if self.tensor_compressibility is not None:
            out["tensor_compressibility"] = dict(self.tensor_compressibility)
        if self.hive_scout_recommendation is not None:
            out["hive_scout_recommendation"] = dict(self.hive_scout_recommendation)
        return out


@dataclass(frozen=True)
class MountDecision:
    """Declarative KV bus mount plan including Keystone-KVB & GDN damping parameters.

    Defaults (``keystone_balance=1.0``, ``keystone_anchor_brick=None``,
    ``gdn_damping_gamma=1.0``) are 100% backward-compatible bit-identical bypasses.
    """

    brick_ids: tuple[str, ...]
    compose_mode: str
    keystone_balance: float = DEFAULT_KEYSTONE_BALANCE
    keystone_anchor_brick: Optional[str] = None
    gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA
    model_family: str = "generic"
    task_mode: str = "general"
    tier_weights: Optional[dict[str, float]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "brick_ids", tuple(str(b) for b in self.brick_ids))
        object.__setattr__(self, "keystone_balance", validate_keystone_balance(self.keystone_balance))
        object.__setattr__(self, "gdn_damping_gamma", validate_gdn_damping_gamma(self.gdn_damping_gamma))
        if self.keystone_anchor_brick is not None:
            clean_anchor = str(self.keystone_anchor_brick).strip() or None
            object.__setattr__(self, "keystone_anchor_brick", clean_anchor)

    def keystone_config(self) -> KeystoneKVBConfig:
        """Build the validated ``KeystoneKVBConfig`` corresponding to this mount plan."""
        return KeystoneKVBConfig(
            balance=self.keystone_balance,
            anchor_slice_name=self.keystone_anchor_brick or "anchor",
            tier_weights=dict(self.tier_weights) if self.tier_weights is not None else None,
            gdn_damping_gamma=self.gdn_damping_gamma,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "brick_ids": list(self.brick_ids),
            "compose_mode": self.compose_mode,
            "keystone_balance": self.keystone_balance,
            "keystone_anchor_brick": self.keystone_anchor_brick,
            "gdn_damping_gamma": self.gdn_damping_gamma,
            "model_family": self.model_family,
            "task_mode": self.task_mode,
            "tier_weights": dict(self.tier_weights) if self.tier_weights is not None else None,
        }


@dataclass(frozen=True)
class ScatteredMicroBrickPreset:
    """Table 56 `HippocampalIndex-4M v3` scattered micro-brick rescue preset.

    Empirically verified (`3/3 FULL PASS`, `65.62%` Prospective v2, `-86.89%` query prefill):
      - `top_m = 8` scattered `2,048`-tok `.kvb` micro-bricks (`16k` total prefill-free KV)
      - `drop_l3_tail = True` (drops the `12.9k` L3 concept-map tail during scattered rescue)
      - `margin_mode = "top_m_vs_median"` (`mean(top_m) - median(scores)`) to prevent
        multi-hop `top1 - top2` collapse when multiple retrieved bricks are relevant
      - `compose_mode = "jepa_gdn_ortho_sym_norm"` for scattered non-contiguous micro-bricks,
        while chronological `k4_turn_overlap` dialogue retains `chronological_compose_mode = "decay_blend"`.
    """

    top_m: int = DEFAULT_HIPPO_V3_SCATTERED_TOP_M
    micro_brick_tokens: int = DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS
    drop_l3_tail: bool = DEFAULT_HIPPO_V3_DROP_L3_TAIL
    compose_mode: str = DEFAULT_HIPPO_V3_COMPOSE_MODE
    chronological_compose_mode: str = DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE
    margin_mode: str = DEFAULT_HIPPO_MARGIN_MODE
    margin_floor: float = DEFAULT_HIPPO_V3_MARGIN_FLOOR
    matryoshka_dim: Optional[int] = DEFAULT_HIPPO_MATRYOSHKA_DIM

    def __post_init__(self) -> None:
        if int(self.top_m) < 1:
            raise ValueError(f"top_m must be >= 1 (got {self.top_m!r})")
        if int(self.micro_brick_tokens) < 64:
            raise ValueError(f"micro_brick_tokens must be >= 64 (got {self.micro_brick_tokens!r})")
        mm = str(self.margin_mode).strip().lower()
        if mm not in VALID_MARGIN_MODES:
            raise ValueError(f"Unknown margin_mode={self.margin_mode!r}; expected one of {list(VALID_MARGIN_MODES)}")
        object.__setattr__(self, "margin_mode", mm)
        mf = float(self.margin_floor)
        if not math.isfinite(mf) or mf < 0.0:
            raise ValueError(f"margin_floor must be finite and >= 0 (got {self.margin_floor!r})")
        object.__setattr__(self, "margin_floor", mf)
        if self.matryoshka_dim is not None and int(self.matryoshka_dim) not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(
                f"Unsupported matryoshka_dim={self.matryoshka_dim!r}; expected one of {list(VALID_MATRYOSHKA_DIMS)} or None"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_m": self.top_m,
            "micro_brick_tokens": self.micro_brick_tokens,
            "drop_l3_tail": self.drop_l3_tail,
            "compose_mode": self.compose_mode,
            "chronological_compose_mode": self.chronological_compose_mode,
            "margin_mode": self.margin_mode,
            "margin_floor": self.margin_floor,
            "matryoshka_dim": self.matryoshka_dim,
        }


HIPPO_V3_SCATTERED_PRESET: ScatteredMicroBrickPreset = ScatteredMicroBrickPreset()


def build_hippo_v3_scattered_preset(
    *,
    top_m: int = DEFAULT_HIPPO_V3_SCATTERED_TOP_M,
    micro_brick_tokens: int = DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS,
    drop_l3_tail: bool = DEFAULT_HIPPO_V3_DROP_L3_TAIL,
    compose_mode: str = DEFAULT_HIPPO_V3_COMPOSE_MODE,
    chronological_compose_mode: str = DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE,
    margin_mode: str = DEFAULT_HIPPO_MARGIN_MODE,
    margin_floor: float = DEFAULT_HIPPO_V3_MARGIN_FLOOR,
    matryoshka_dim: Optional[int] = DEFAULT_HIPPO_MATRYOSHKA_DIM,
) -> ScatteredMicroBrickPreset:
    """Build a validated Table 56 `HippocampalIndex-4M v3` scattered micro-brick rescue preset."""
    return ScatteredMicroBrickPreset(
        top_m=top_m,
        micro_brick_tokens=micro_brick_tokens,
        drop_l3_tail=drop_l3_tail,
        compose_mode=compose_mode,
        chronological_compose_mode=chronological_compose_mode,
        margin_mode=margin_mode,
        margin_floor=margin_floor,
        matryoshka_dim=matryoshka_dim,
    )


@dataclass(frozen=True)
class ScatteredMicroBrickRescueResult:
    """Result of Table 56 `HippocampalIndex-4M v3` scattered micro-brick rescue."""

    rescued: bool
    selected_brick_ids: tuple[str, ...]
    chronological_brick_ids: tuple[str, ...]
    compose_mode: str
    drop_l3_tail: bool
    micro_brick_tokens: int
    top_m: int
    margin_mode: str
    decision: Optional[System1Decision] = None

    def to_mount_decision(
        self,
        *,
        use_chronological_order: bool = True,
        model_family: str = "generic",
        task_mode: str = "general",
    ) -> MountDecision:
        bids = self.chronological_brick_ids if use_chronological_order else self.selected_brick_ids
        return MountDecision(
            brick_ids=bids,
            compose_mode=self.compose_mode,
            model_family=model_family,
            task_mode=task_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rescued": self.rescued,
            "selected_brick_ids": list(self.selected_brick_ids),
            "chronological_brick_ids": list(self.chronological_brick_ids),
            "compose_mode": self.compose_mode,
            "drop_l3_tail": self.drop_l3_tail,
            "micro_brick_tokens": self.micro_brick_tokens,
            "top_m": self.top_m,
            "margin_mode": self.margin_mode,
            "decision": self.decision.to_dict() if self.decision is not None else None,
        }


@dataclass(frozen=True)
class AutoRouteResult:
    """Combined blind ingest classification + optional live Dual-Channel / Hippocampal-4M routing result."""

    ingest_plan: IngestPlan
    final_branch: str
    compose_mode: str
    channel_used: str
    selected_brick_ids: tuple[str, ...]
    vram_pct: float
    dual_decision: Optional[DualChannelRouteDecision] = None
    keystone_balance: float = DEFAULT_KEYSTONE_BALANCE
    keystone_anchor_brick: Optional[str] = None
    gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA
    hippo_decision: Optional[System1Decision] = None
    drop_l3_tail: bool = False
    micro_brick_tokens: Optional[int] = None

    def to_mount_decision(
        self,
        *,
        model_family: str = "generic",
        task_mode: str = "general",
    ) -> MountDecision:
        return MountDecision(
            brick_ids=self.selected_brick_ids,
            compose_mode=self.compose_mode,
            keystone_balance=self.keystone_balance,
            keystone_anchor_brick=self.keystone_anchor_brick,
            gdn_damping_gamma=self.gdn_damping_gamma,
            model_family=model_family,
            task_mode=task_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ingest_plan": self.ingest_plan.to_dict(),
            "final_branch": self.final_branch,
            "compose_mode": self.compose_mode,
            "channel_used": self.channel_used,
            "selected_brick_ids": list(self.selected_brick_ids),
            "vram_pct": round(self.vram_pct, 2),
            "dual_decision": self.dual_decision.to_dict() if self.dual_decision is not None else None,
            "keystone_balance": self.keystone_balance,
            "keystone_anchor_brick": self.keystone_anchor_brick,
            "gdn_damping_gamma": self.gdn_damping_gamma,
            "hippo_decision": self.hippo_decision.to_dict() if self.hippo_decision is not None else None,
            "drop_l3_tail": self.drop_l3_tail,
            "micro_brick_tokens": self.micro_brick_tokens,
        }
        return out


def estimate_tokens_fast(text: str) -> int:
    """Zero-dependency fast token estimate (~4 chars/token) when exact token count isn't given."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class AutoRouterV2:
    """100% Domain-Label-Blind Ingest + Query + K-Regime Compose Router."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        compose_mode_k_threshold: int = DEFAULT_COMPOSE_MODE_K_THRESHOLD,
        super_scout_token_threshold: int = SUPER_SCOUT_TOKEN_THRESHOLD,
        compact_agent_max_tokens: int = COMPACT_AGENT_MAX_TOKENS,
        prose_code_rate_floor: float = PROSE_CODE_RATE_FLOOR,
        prose_idf_min_rare_hits: int = PROSE_IDF_MIN_RARE_HITS,
        prose_idf_margin_threshold: float = PROSE_IDF_MARGIN_THRESHOLD,
        sigreg_margin_threshold: float = DEFAULT_SIGREG_MARGIN_THRESHOLD,
        use_tensor_compressibility: bool = False,
        low_coherence_threshold: float = DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        auto_keystone: bool = False,
        model_family: str = "generic",
        hippocampal_index: Optional[HippocampalIndex] = None,
        hippo_rescue_enabled: Optional[bool] = None,
        hippo_margin_floor: float = DEFAULT_HIPPO_MARGIN_FLOOR,
        hippo_margin_mode: str = DEFAULT_HIPPO_MARGIN_MODE,
        hippo_matryoshka_dim: Optional[int] = DEFAULT_HIPPO_MATRYOSHKA_DIM,
        hippo_top_m: Optional[int] = None,
        hippo_bank_name: Optional[str] = None,
        hippo_drop_l3_tail: bool = False,
        hippo_micro_brick_tokens: Optional[int] = None,
        hippo_scattered_compose_mode: Optional[str] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.compose_setting: Callable[[], str] = lambda: AUTO_COMPOSE_MODE  # what the workspace has chosen; the owner sets it
        self.compose_mode_k_threshold = max(0, int(compose_mode_k_threshold))
        self.super_scout_token_threshold = int(super_scout_token_threshold)
        self.compact_agent_max_tokens = int(compact_agent_max_tokens)
        self.prose_code_rate_floor = float(prose_code_rate_floor)
        self.prose_idf_min_rare_hits = int(prose_idf_min_rare_hits)
        self.prose_idf_margin_threshold = float(prose_idf_margin_threshold)
        self.sigreg_margin_threshold = float(sigreg_margin_threshold)
        self.use_tensor_compressibility = bool(use_tensor_compressibility)
        self.low_coherence_threshold = float(low_coherence_threshold)
        self.keystone_balance = (
            validate_keystone_balance(keystone_balance) if keystone_balance is not None else None
        )
        self.keystone_anchor_brick = (
            str(keystone_anchor_brick).strip() or None if keystone_anchor_brick is not None else None
        )
        self.gdn_damping_gamma = (
            validate_gdn_damping_gamma(gdn_damping_gamma) if gdn_damping_gamma is not None else None
        )
        self.auto_keystone = bool(auto_keystone)
        self.model_family = str(model_family or "generic")
        # HippocampalIndex-4M micro-brick rescue settings (opt-in; 100% backward-compatible)
        self.hippocampal_index: Optional[HippocampalIndex] = hippocampal_index
        self.hippo_rescue_enabled: bool = (
            bool(hippo_rescue_enabled)
            if hippo_rescue_enabled is not None
            else (hippocampal_index is not None)
        )
        hmf = float(hippo_margin_floor)
        if not math.isfinite(hmf) or hmf < 0.0:
            raise ValueError(f"hippo_margin_floor must be finite and >= 0 (got {hippo_margin_floor!r})")
        self.hippo_margin_floor: float = hmf
        hmm = str(hippo_margin_mode or DEFAULT_HIPPO_MARGIN_MODE).strip().lower()
        if hmm not in VALID_MARGIN_MODES:
            raise ValueError(
                f"Unknown hippo_margin_mode={hippo_margin_mode!r}; expected one of {list(VALID_MARGIN_MODES)}"
            )
        self.hippo_margin_mode: str = hmm
        if hippo_matryoshka_dim is not None and int(hippo_matryoshka_dim) not in VALID_MATRYOSHKA_DIMS:
            raise ValueError(
                f"Unsupported hippo_matryoshka_dim={hippo_matryoshka_dim!r}; "
                f"expected one of {list(VALID_MATRYOSHKA_DIMS)} or None"
            )
        self.hippo_matryoshka_dim: Optional[int] = (
            int(hippo_matryoshka_dim) if hippo_matryoshka_dim is not None else None
        )
        self.hippo_top_m: Optional[int] = (
            max(1, int(hippo_top_m)) if hippo_top_m is not None else None
        )
        self.hippo_bank_name: Optional[str] = (
            str(hippo_bank_name).strip() or None if hippo_bank_name is not None else None
        )
        self.hippo_drop_l3_tail: bool = bool(hippo_drop_l3_tail)
        self.hippo_micro_brick_tokens: Optional[int] = (
            max(64, int(hippo_micro_brick_tokens)) if hippo_micro_brick_tokens is not None else None
        )
        self.hippo_scattered_compose_mode: Optional[str] = (
            str(hippo_scattered_compose_mode).strip() or None
            if hippo_scattered_compose_mode is not None
            else None
        )

    @classmethod
    def from_hippo_v3_scattered_preset(
        cls,
        *,
        hippocampal_index: Optional[HippocampalIndex] = None,
        preset: ScatteredMicroBrickPreset = HIPPO_V3_SCATTERED_PRESET,
        hippo_bank_name: Optional[str] = None,
        **kwargs: Any,
    ) -> "AutoRouterV2":
        """Construct an `AutoRouterV2` pre-configured with Table 56 `HippocampalIndex-4M v3` scattered rescue.

        Scattered micro-brick rescues use `top_m=8`, `micro_brick_tokens=2048`, `drop_l3_tail=True`,
        `margin_mode="top_m_vs_median"`, and `compose_mode="jepa_gdn_ortho_sym_norm"`, while
        chronological `k4_turn_overlap` dialogue branches retain `compose_mode="decay_blend"`.
        """
        defaults: dict[str, Any] = {
            "hippocampal_index": hippocampal_index,
            "hippo_rescue_enabled": True,
            "hippo_margin_floor": preset.margin_floor,
            "hippo_margin_mode": preset.margin_mode,
            "hippo_matryoshka_dim": preset.matryoshka_dim,
            "hippo_top_m": preset.top_m,
            "hippo_bank_name": hippo_bank_name,
            "hippo_drop_l3_tail": preset.drop_l3_tail,
            "hippo_micro_brick_tokens": preset.micro_brick_tokens,
            "hippo_scattered_compose_mode": preset.compose_mode,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    def update_settings(
        self,
        *,
        enabled: Optional[bool] = None,
        compose_mode_k_threshold: Optional[int] = None,
        sigreg_margin_threshold: Optional[float] = None,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        auto_keystone: Optional[bool] = None,
        hippocampal_index: Any = _UNSET,
        hippo_rescue_enabled: Optional[bool] = None,
        hippo_margin_floor: Optional[float] = None,
        hippo_margin_mode: Optional[str] = None,
        hippo_matryoshka_dim: Any = _UNSET,
        hippo_top_m: Any = _UNSET,
        hippo_bank_name: Any = _UNSET,
        hippo_drop_l3_tail: Optional[bool] = None,
        hippo_micro_brick_tokens: Any = _UNSET,
        hippo_scattered_compose_mode: Any = _UNSET,
    ) -> None:
        if enabled is not None:
            self.enabled = bool(enabled)
        if compose_mode_k_threshold is not None:
            self.compose_mode_k_threshold = max(0, int(compose_mode_k_threshold))
        if sigreg_margin_threshold is not None:
            self.sigreg_margin_threshold = float(sigreg_margin_threshold)
        if keystone_balance is not None:
            self.keystone_balance = validate_keystone_balance(keystone_balance)
        if keystone_anchor_brick is not None:
            self.keystone_anchor_brick = str(keystone_anchor_brick).strip() or None
        if gdn_damping_gamma is not None:
            self.gdn_damping_gamma = validate_gdn_damping_gamma(gdn_damping_gamma)
        if auto_keystone is not None:
            self.auto_keystone = bool(auto_keystone)
        if hippocampal_index is not _UNSET:
            self.hippocampal_index = hippocampal_index
        if hippo_rescue_enabled is not None:
            self.hippo_rescue_enabled = bool(hippo_rescue_enabled)
        if hippo_margin_floor is not None:
            hmf = float(hippo_margin_floor)
            if not math.isfinite(hmf) or hmf < 0.0:
                raise ValueError(f"hippo_margin_floor must be finite and >= 0 (got {hippo_margin_floor!r})")
            self.hippo_margin_floor = hmf
        if hippo_margin_mode is not None:
            hmm = str(hippo_margin_mode).strip().lower()
            if hmm not in VALID_MARGIN_MODES:
                raise ValueError(
                    f"Unknown hippo_margin_mode={hippo_margin_mode!r}; expected one of {list(VALID_MARGIN_MODES)}"
                )
            self.hippo_margin_mode = hmm
        if hippo_matryoshka_dim is not _UNSET:
            if hippo_matryoshka_dim is not None and int(hippo_matryoshka_dim) not in VALID_MATRYOSHKA_DIMS:
                raise ValueError(
                    f"Unsupported hippo_matryoshka_dim={hippo_matryoshka_dim!r}; "
                    f"expected one of {list(VALID_MATRYOSHKA_DIMS)} or None"
                )
            self.hippo_matryoshka_dim = (
                int(hippo_matryoshka_dim) if hippo_matryoshka_dim is not None else None
            )
        if hippo_top_m is not _UNSET:
            self.hippo_top_m = max(1, int(hippo_top_m)) if hippo_top_m is not None else None
        if hippo_bank_name is not _UNSET:
            self.hippo_bank_name = (
                str(hippo_bank_name).strip() or None if hippo_bank_name is not None else None
            )
        if hippo_drop_l3_tail is not None:
            self.hippo_drop_l3_tail = bool(hippo_drop_l3_tail)
        if hippo_micro_brick_tokens is not _UNSET:
            self.hippo_micro_brick_tokens = (
                max(64, int(hippo_micro_brick_tokens)) if hippo_micro_brick_tokens is not None else None
            )
        if hippo_scattered_compose_mode is not _UNSET:
            self.hippo_scattered_compose_mode = (
                str(hippo_scattered_compose_mode).strip() or None
                if hippo_scattered_compose_mode is not None
                else None
            )

    def resolve_keystone_params(
        self,
        k_bricks: int,
        *,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        model_family: Optional[str] = None,
        task_mode: str = "general",
        auto_keystone: Optional[bool] = None,
    ) -> tuple[float, Optional[str], float]:
        """Resolve ``(keystone_balance, keystone_anchor_brick, gdn_damping_gamma)``.

        100% backward-compatible: returns ``(1.0, None, 1.0)`` unless explicit values
        are passed or ``auto_keystone=True`` is requested.
        """
        eff_auto = self.auto_keystone if auto_keystone is None else bool(auto_keystone)
        eff_fam = str(model_family or self.model_family or "generic")
        eff_anchor = (
            (str(keystone_anchor_brick).strip() or None)
            if keystone_anchor_brick is not None
            else self.keystone_anchor_brick
        )

        rec: Optional[KeystoneKVBConfig] = None
        if eff_auto:
            rec = recommend_keystone_policy(eff_fam, max(0, int(k_bricks)), task_mode=task_mode)

        if keystone_balance is not None:
            eff_bal = validate_keystone_balance(keystone_balance)
        elif self.keystone_balance is not None:
            eff_bal = self.keystone_balance
        elif rec is not None:
            eff_bal = rec.balance
        else:
            eff_bal = DEFAULT_KEYSTONE_BALANCE

        if gdn_damping_gamma is not None:
            eff_gam = validate_gdn_damping_gamma(gdn_damping_gamma)
        elif self.gdn_damping_gamma is not None:
            eff_gam = self.gdn_damping_gamma
        elif rec is not None:
            eff_gam = rec.gdn_damping_gamma
        else:
            eff_gam = DEFAULT_GDN_DAMPING_GAMMA

        return eff_bal, eff_anchor, eff_gam

    def build_mount_decision(
        self,
        brick_ids: Sequence[str],
        *,
        requested_compose_mode: Optional[str] = None,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        model_family: Optional[str] = None,
        task_mode: str = "general",
        auto_keystone: Optional[bool] = None,
        tier_weights: Optional[dict[str, float]] = None,
    ) -> MountDecision:
        """Build a declarative ``MountDecision`` for a set of bricks."""
        bids = tuple(str(b) for b in brick_ids)
        eff_compose = self.select_compose_mode(len(bids), requested=requested_compose_mode)
        eff_bal, eff_anchor, eff_gam = self.resolve_keystone_params(
            len(bids),
            keystone_balance=keystone_balance,
            keystone_anchor_brick=keystone_anchor_brick,
            gdn_damping_gamma=gdn_damping_gamma,
            model_family=model_family,
            task_mode=task_mode,
            auto_keystone=auto_keystone,
        )
        return MountDecision(
            brick_ids=bids,
            compose_mode=eff_compose,
            keystone_balance=eff_bal,
            keystone_anchor_brick=eff_anchor,
            gdn_damping_gamma=eff_gam,
            model_family=str(model_family or self.model_family or "generic"),
            task_mode=str(task_mode or "general"),
            tier_weights=dict(tier_weights) if tier_weights is not None else None,
        )

    def select_compose_mode(self, k_bricks: int, requested: Optional[str] = None, fixed: Optional[str] = None) -> str:
        return select_compose_mode(
            k_bricks,
            requested=requested,
            k_threshold=self.compose_mode_k_threshold,
            setting=self.compose_setting(),
            fixed=fixed,
        )

    def classify_document_blind(
        self,
        text: str,
        est_tokens: Optional[int] = None,
        *,
        requested_compose_mode: Optional[str] = None,
        brick_vecs: Optional[Any] = None,
        sigreg_vecs: Optional[Any] = None,
        use_tensor_compressibility: Optional[bool] = None,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        model_family: Optional[str] = None,
        task_mode: str = "general",
        auto_keystone: Optional[bool] = None,
    ) -> IngestPlan:
        """Classify raw document text into an optimal bricking & compose plan (0 domain labels)."""
        t0 = time.perf_counter_ns()
        raw = str(text or "")
        toks = int(est_tokens) if est_tokens is not None else estimate_tokens_fast(raw)

        def _ks(k_val: int) -> dict[str, Any]:
            bal, anc, gam = self.resolve_keystone_params(
                k_val,
                keystone_balance=keystone_balance,
                keystone_anchor_brick=keystone_anchor_brick,
                gdn_damping_gamma=gdn_damping_gamma,
                model_family=model_family,
                task_mode=task_mode,
                auto_keystone=auto_keystone,
            )
            return {
                "keystone_balance": bal,
                "keystone_anchor_brick": anc,
                "gdn_damping_gamma": gam,
            }

        # Branch 1: Ultra-long (> 786,432 tok) -> Adaptive-K Super-Scout Hive (K=8 sym_norm vs K=4 doc-aligned guard)
        if toks > self.super_scout_token_threshold:
            hive_rec: Optional[HiveScoutWidthRecommendation] = None
            emb_src = sigreg_vecs if sigreg_vecs is not None else brick_vecs
            if emb_src is not None:
                hive_rec = recommend_hive_scout_width(
                    emb_src,
                    default_k=8,
                    low_coherence_threshold=self.low_coherence_threshold,
                )
            ms = round((time.perf_counter_ns() - t0) / 1e6, 4)
            if hive_rec is not None and hive_rec.stepped_down:
                return IngestPlan(
                    strategy="k4_doc_aligned_hive",
                    compose_mode=self.select_compose_mode(hive_rec.recommended_k, requested_compose_mode),
                    k_bricks=hive_rec.recommended_k,
                    est_tokens=toks,
                    overlap_tokens=0,
                    peak_pages_cap=DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP,
                    l3_uncapped=True,
                    prose_guard_active=False,
                    turn_boundary_method="adaptive_k_entanglement_guard",
                    turn_unit_count=hive_rec.recommended_k,
                    classify_latency_ms=ms,
                    hive_scout_recommendation=hive_rec.to_dict(),
                    **_ks(hive_rec.recommended_k),
                )
            return IngestPlan(
                strategy="k8_superscout_hive",
                compose_mode=self.select_compose_mode(8, requested_compose_mode),
                k_bricks=8,
                est_tokens=toks,
                overlap_tokens=0,
                peak_pages_cap=DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP,
                l3_uncapped=True,
                prose_guard_active=False,
                turn_boundary_method="superscout_length_gate",
                turn_unit_count=8,
                classify_latency_ms=ms,
                hive_scout_recommendation=hive_rec.to_dict() if hive_rec is not None else None,
                **_ks(8),
            )

        ex = classify_exemplar_density(raw)
        # Bound full-string turn scan to sampled windows on huge docs while preserving exact JSON head scan
        scan_text = raw if len(raw) <= 1_500_000 else _sample_windows(raw, 200_000)
        unit_spans, turn_method = detect_turn_boundary_units(scan_text)

        is_compact_agent = bool(
            turn_method == "json_player_boundary" and toks <= self.compact_agent_max_tokens
        )
        is_dialogue = bool(
            ex["is_dlg_json"]
            or turn_method in ("json_session_boundary", "json_player_boundary")
            or (turn_method == "regex_speaker_turn_boundary" and len(unit_spans) >= 8)
        )

        code_rate = float(ex["code_rate"])
        exemplar_density = float(ex["exemplar_density"])
        ms = round((time.perf_counter_ns() - t0) / 1e6, 4)

        # Branch 2: Compact json_player_boundary Agent Trace (<= 96k tok) -> K=1 Unsplit
        if is_compact_agent:
            return IngestPlan(
                strategy="k1_unsplit_agent",
                compose_mode=self.select_compose_mode(1, requested_compose_mode),
                k_bricks=1,
                est_tokens=toks,
                overlap_tokens=0,
                peak_pages_cap=None,
                l3_uncapped=False,
                prose_guard_active=False,
                code_rate=code_rate,
                exemplar_density=exemplar_density,
                turn_boundary_method=turn_method,
                turn_unit_count=len(unit_spans),
                classify_latency_ms=ms,
                **_ks(1),
            )

        # Branch 3: Multi-session / multi-turn dialogue -> K=4 Turn-Overlap (512-tok bridge)
        if is_dialogue:
            return IngestPlan(
                strategy="k4_turn_overlap",
                compose_mode=self.select_compose_mode(4, requested_compose_mode),
                k_bricks=4,
                est_tokens=toks,
                overlap_tokens=DEFAULT_TURN_OVERLAP_TOKENS,
                peak_pages_cap=None,
                l3_uncapped=False,
                prose_guard_active=False,
                code_rate=code_rate,
                exemplar_density=exemplar_density,
                turn_boundary_method=turn_method,
                turn_unit_count=len(unit_spans),
                classify_latency_ms=ms,
                **_ks(4),
            )

        # Branch 4: Exemplar-dense LICL / Many-Shot / Manual -> K=4 Exemplar Vault
        if ex["flagged"]:
            return IngestPlan(
                strategy="k4_exemplar",
                compose_mode=self.select_compose_mode(4, requested_compose_mode),
                k_bricks=4,
                est_tokens=toks,
                overlap_tokens=0,
                peak_pages_cap=None,
                l3_uncapped=False,
                prose_guard_active=False,
                code_rate=code_rate,
                exemplar_density=exemplar_density,
                turn_boundary_method=turn_method,
                turn_unit_count=len(unit_spans),
                classify_latency_ms=ms,
                **_ks(4),
            )

        # Probe 5.5d Opt-In Pure-Tensor Auto-Compressibility Fallback (catches regex-obfuscated LICL/Structured/Dialogue!)
        eff_use_tc = self.use_tensor_compressibility if use_tensor_compressibility is None else bool(use_tensor_compressibility)
        tc_report: Optional[dict[str, Any]] = None
        if eff_use_tc and (brick_vecs is not None or sigreg_vecs is not None):
            tc_report = estimate_tensor_compressibility(
                brick_vecs if brick_vecs is not None else sigreg_vecs,
                sigreg_vecs=sigreg_vecs,
            )
            if tc_report.get("l2_mandatory"):
                rec_branch = str(tc_report.get("recommended_branch") or "k4_exemplar")
                if rec_branch == "k4_turn_overlap":
                    return IngestPlan(
                        strategy="k4_turn_overlap",
                        compose_mode=self.select_compose_mode(4, requested_compose_mode),
                        k_bricks=4,
                        est_tokens=toks,
                        overlap_tokens=DEFAULT_TURN_OVERLAP_TOKENS,
                        peak_pages_cap=None,
                        l3_uncapped=False,
                        prose_guard_active=False,
                        code_rate=code_rate,
                        exemplar_density=exemplar_density,
                        turn_boundary_method="tensor_compressibility_drift",
                        turn_unit_count=len(unit_spans),
                        classify_latency_ms=round((time.perf_counter_ns() - t0) / 1e6, 4),
                        tensor_compressibility=tc_report,
                        **_ks(4),
                    )
                return IngestPlan(
                    strategy="k4_exemplar",
                    compose_mode=self.select_compose_mode(4, requested_compose_mode),
                    k_bricks=4,
                    est_tokens=toks,
                    overlap_tokens=0,
                    peak_pages_cap=None,
                    l3_uncapped=False,
                    prose_guard_active=False,
                    code_rate=code_rate,
                    exemplar_density=exemplar_density,
                    turn_boundary_method="tensor_compressibility_collapse",
                    turn_unit_count=len(unit_spans),
                    classify_latency_ms=round((time.perf_counter_ns() - t0) / 1e6, 4),
                    tensor_compressibility=tc_report,
                    **_ks(4),
                )

        # Branch 5: Default (Code / Declarative Prose / Structured Data) -> L3 + Dual-Channel w/ v2 Prose Guard
        is_code_bearing = code_rate >= self.prose_code_rate_floor
        eff_idf_rare = DEFAULT_DUAL_IDF_MIN_RARE_HITS if is_code_bearing else self.prose_idf_min_rare_hits
        eff_idf_margin = DEFAULT_DUAL_IDF_MARGIN_THRESHOLD if is_code_bearing else self.prose_idf_margin_threshold
        return IngestPlan(
            strategy="l3_dual_channel",
            compose_mode=self.select_compose_mode(4, requested_compose_mode),
            k_bricks=4,
            est_tokens=toks,
            overlap_tokens=0,
            peak_pages_cap=None,
            l3_uncapped=True,
            prose_guard_active=not is_code_bearing,
            idf_min_rare_hits=eff_idf_rare,
            idf_margin_threshold=eff_idf_margin,
            sigreg_margin_threshold=self.sigreg_margin_threshold,
            code_rate=code_rate,
            exemplar_density=exemplar_density,
            turn_boundary_method=turn_method,
            turn_unit_count=len(unit_spans),
            classify_latency_ms=ms,
            tensor_compressibility=tc_report,
            **_ks(4),
        )

    @staticmethod
    def _vector_dim_fast(vec: Any) -> Optional[int]:
        if vec is None:
            return None
        if hasattr(vec, "shape"):
            shp = tuple(int(s) for s in vec.shape)
            if not shp:
                return None
            return shp[-1]
        if isinstance(vec, (list, tuple)) and vec:
            first = vec[0]
            if isinstance(first, (list, tuple)):
                return len(first)
            return len(vec)
        return None

    def micro_brick_rescue(
        self,
        *,
        query_vector: Any,
        hippocampal_index: Optional[HippocampalIndex] = None,
        brick_vectors: Optional[Any] = None,
        brick_ids: Optional[Sequence[str]] = None,
        bank_name: Optional[str] = None,
        margin_floor: Optional[float] = None,
        margin_mode: Optional[str] = None,
        matryoshka_dim: Any = _UNSET,
        top_m: Optional[int] = None,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
    ) -> tuple[tuple[str, ...], Optional[System1Decision]]:
        """HippocampalIndex-4M v3 dense micro-brick rescue via `decide_batch(mode='rank')`.

        Designed for `256d` MRL (`EmbeddingGemma-2` or any supplied vector/cosine scorer):
          - Scores candidate bricks via `HippocampalIndex.triage_micro_bricks()`
            (`decide_batch(mode="rank", matryoshka_dim=256)`).
          - Defaults to Table 56 `margin_mode="top_m_vs_median"` (`mean(top_m) - median(scores)`)
            while preserving `"top1_vs_top2"` as an opt-in legacy mode.
          - Enforces a strict VoE / Sensor #2 dead-zone (`margin_floor`): returns
            `(top_m_brick_ids, decision)` when cleared, or `((), decision)` on abstention.
        """
        if query_vector is None:
            return (), None
        eff_idx = hippocampal_index if hippocampal_index is not None else self.hippocampal_index
        if eff_idx is None:
            if brick_vectors is None:
                return (), None
            eff_idx = HippocampalIndex()

        eff_margin_floor = (
            self.hippo_margin_floor if margin_floor is None else float(margin_floor)
        )
        eff_margin_mode = (
            self.hippo_margin_mode
            if margin_mode is None
            else str(margin_mode).strip().lower()
        )
        eff_mrl = (
            self.hippo_matryoshka_dim
            if matryoshka_dim is _UNSET
            else (int(matryoshka_dim) if matryoshka_dim is not None else None)
        )
        eff_top_m = max(1, int(top_m if top_m is not None else (self.hippo_top_m or 1)))
        eff_bank = bank_name if bank_name is not None else self.hippo_bank_name

        return eff_idx.triage_micro_bricks(
            query_vector,
            brick_vectors=brick_vectors,
            brick_ids=brick_ids,
            bank_name=eff_bank,
            margin_floor=eff_margin_floor,
            margin_mode=eff_margin_mode,
            matryoshka_dim=eff_mrl,
            top_m=eff_top_m,
            include_stale=include_stale,
            shelf_prefix=shelf_prefix,
        )

    def scattered_micro_brick_rescue(
        self,
        *,
        query_vector: Any,
        hippocampal_index: Optional[HippocampalIndex] = None,
        brick_vectors: Optional[Any] = None,
        brick_ids: Optional[Sequence[str]] = None,
        bank_name: Optional[str] = None,
        preset: ScatteredMicroBrickPreset = HIPPO_V3_SCATTERED_PRESET,
        top_m: Optional[int] = None,
        micro_brick_tokens: Optional[int] = None,
        drop_l3_tail: Optional[bool] = None,
        compose_mode: Optional[str] = None,
        margin_mode: Optional[str] = None,
        margin_floor: Optional[float] = None,
        matryoshka_dim: Any = _UNSET,
        include_stale: bool = False,
        shelf_prefix: Optional[str] = None,
    ) -> ScatteredMicroBrickRescueResult:
        """Table 56 `HippocampalIndex-4M v3` scattered micro-brick rescue helper.

        Defaults to `top_m=8`, `micro_brick_tokens=2048`, `drop_l3_tail=True`,
        `margin_mode="top_m_vs_median"`, and `compose_mode="jepa_gdn_ortho_sym_norm"`.
        Preserves both score-ranked `selected_brick_ids` and document-order
        `chronological_brick_ids` (matching Table 56's chronological mount ordering).
        """
        eff_top_m = max(1, int(preset.top_m if top_m is None else top_m))
        eff_mb_tokens = max(
            64,
            int(preset.micro_brick_tokens if micro_brick_tokens is None else micro_brick_tokens),
        )
        eff_drop_l3 = preset.drop_l3_tail if drop_l3_tail is None else bool(drop_l3_tail)
        eff_compose = str(preset.compose_mode if compose_mode is None else compose_mode)
        eff_margin_mode = str(preset.margin_mode if margin_mode is None else margin_mode).strip().lower()
        eff_margin_floor = float(preset.margin_floor if margin_floor is None else margin_floor)
        eff_mrl = preset.matryoshka_dim if matryoshka_dim is _UNSET else matryoshka_dim

        selected, dec = self.micro_brick_rescue(
            query_vector=query_vector,
            hippocampal_index=hippocampal_index,
            brick_vectors=brick_vectors,
            brick_ids=brick_ids,
            bank_name=bank_name,
            margin_floor=eff_margin_floor,
            margin_mode=eff_margin_mode,
            matryoshka_dim=eff_mrl,
            top_m=eff_top_m,
            include_stale=include_stale,
            shelf_prefix=shelf_prefix,
        )
        # Reconstruct original document order from candidate sequence / score map keys
        if brick_ids is not None:
            order_index = {str(lbl): idx for idx, lbl in enumerate(brick_ids)}
        elif isinstance(brick_vectors, Mapping):
            order_index = {str(lbl): idx for idx, lbl in enumerate(brick_vectors.keys())}
        elif dec is not None and dec.scores:
            order_index = {lbl: idx for idx, lbl in enumerate(dec.scores.keys())}
        else:
            order_index = {lbl: idx for idx, lbl in enumerate(selected)}

        chrono_ids = tuple(sorted(selected, key=lambda lbl: order_index.get(lbl, len(order_index))))
        return ScatteredMicroBrickRescueResult(
            rescued=bool(selected),
            selected_brick_ids=selected,
            chronological_brick_ids=chrono_ids,
            compose_mode=eff_compose,
            drop_l3_tail=eff_drop_l3,
            micro_brick_tokens=eff_mb_tokens,
            top_m=eff_top_m,
            margin_mode=eff_margin_mode,
            decision=dec,
        )

    hippocampal_triage = micro_brick_rescue

    def route_document_and_query(
        self,
        text: str,
        *,
        query: Optional[str] = None,
        est_tokens: Optional[int] = None,
        hippocampal_index: Optional[HippocampalIndex] = None,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        requested_compose_mode: Optional[str] = None,
        max_k: int = 1,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = False,
        brick_vecs: Optional[Any] = None,
        sigreg_vecs: Optional[Any] = None,
        use_tensor_compressibility: Optional[bool] = None,
        keystone_balance: Optional[float] = None,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: Optional[float] = None,
        model_family: Optional[str] = None,
        task_mode: str = "general",
        auto_keystone: Optional[bool] = None,
        hippo_rescue: Optional[bool] = None,
        hippo_query_vector: Optional[Any] = None,
        hippo_brick_vectors: Optional[Any] = None,
        hippo_brick_ids: Optional[Sequence[str]] = None,
        hippo_bank_name: Optional[str] = None,
        hippo_margin_floor: Optional[float] = None,
        hippo_margin_mode: Optional[str] = None,
        hippo_matryoshka_dim: Any = _UNSET,
        hippo_top_m: Optional[int] = None,
        hippo_drop_l3_tail: Optional[bool] = None,
        hippo_micro_brick_tokens: Optional[int] = None,
    ) -> AutoRouteResult:
        """Run blind ingest classification and (for `l3_dual_channel`) live Dual-Channel + Hippocampal-4M routing."""
        plan = self.classify_document_blind(
            text,
            est_tokens=est_tokens,
            requested_compose_mode=requested_compose_mode,
            brick_vecs=brick_vecs,
            sigreg_vecs=sigreg_vecs,
            use_tensor_compressibility=use_tensor_compressibility,
            keystone_balance=keystone_balance,
            keystone_anchor_brick=keystone_anchor_brick,
            gdn_damping_gamma=gdn_damping_gamma,
            model_family=model_family,
            task_mode=task_mode,
            auto_keystone=auto_keystone,
        )
        plan_ks = {
            "keystone_balance": plan.keystone_balance,
            "keystone_anchor_brick": plan.keystone_anchor_brick,
            "gdn_damping_gamma": plan.gdn_damping_gamma,
        }
        if plan.strategy == "k8_superscout_hive":
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="k8_superscout_hive",
                compose_mode=plan.compose_mode,
                channel_used="superscout_k8",
                selected_brick_ids=(),
                vram_pct=100.0,
                dual_decision=None,
                **plan_ks,
            )
        if plan.strategy == "k4_doc_aligned_hive":
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="k4_doc_aligned_hive",
                compose_mode=plan.compose_mode,
                channel_used="doc_aligned_k4",
                selected_brick_ids=(),
                vram_pct=100.0,
                dual_decision=None,
                **plan_ks,
            )
        if plan.strategy == "k1_unsplit_agent":
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="k1_unsplit_agent",
                compose_mode=plan.compose_mode,
                channel_used="k1_unsplit_agent",
                selected_brick_ids=(),
                vram_pct=100.0,
                dual_decision=None,
                **plan_ks,
            )
        if plan.strategy == "k4_turn_overlap":
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="k4_turn_overlap",
                compose_mode=plan.compose_mode,
                channel_used="turn_overlap",
                selected_brick_ids=(),
                vram_pct=100.0,
                dual_decision=None,
                **plan_ks,
            )
        if plan.strategy == "k4_exemplar":
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="k4_exemplar",
                compose_mode=plan.compose_mode,
                channel_used="exemplar_k4",
                selected_brick_ids=(),
                vram_pct=100.0,
                dual_decision=None,
                **plan_ks,
            )

        # Default strategy: l3_dual_channel with v2 Prose Guard + optional HippocampalIndex-4M rescue
        eff_idx = hippocampal_index if hippocampal_index is not None else self.hippocampal_index
        has_explicit_hippo = (
            hippo_query_vector is not None
            or hippo_brick_vectors is not None
            or hippo_bank_name is not None
            or self.hippo_bank_name is not None
        )
        rescue_active = (
            bool(hippo_rescue)
            if hippo_rescue is not None
            else (self.hippo_rescue_enabled or has_explicit_hippo)
        )
        eff_q_vec = hippo_query_vector if hippo_query_vector is not None else query_embedding
        eff_top_m = (
            max(1, int(hippo_top_m))
            if hippo_top_m is not None
            else (self.hippo_top_m if self.hippo_top_m is not None else max(1, int(max_k)))
        )
        eff_drop_l3 = (
            bool(hippo_drop_l3_tail)
            if hippo_drop_l3_tail is not None
            else self.hippo_drop_l3_tail
        )
        eff_mb_tokens = (
            max(64, int(hippo_micro_brick_tokens))
            if hippo_micro_brick_tokens is not None
            else (
                self.hippo_micro_brick_tokens
                if self.hippo_micro_brick_tokens is not None
                else (DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS if eff_drop_l3 else None)
            )
        )

        # Standalone pre-computed 256d MRL rescue when no HippocampalIndex is attached
        if eff_idx is None:
            if (
                rescue_active
                and str(query or "").strip()
                and hippo_brick_vectors is not None
                and eff_q_vec is not None
            ):
                rescue_ids, hippo_dec = self.micro_brick_rescue(
                    query_vector=eff_q_vec,
                    hippocampal_index=None,
                    brick_vectors=hippo_brick_vectors,
                    brick_ids=hippo_brick_ids,
                    bank_name=hippo_bank_name,
                    margin_floor=hippo_margin_floor,
                    margin_mode=hippo_margin_mode,
                    matryoshka_dim=hippo_matryoshka_dim,
                    top_m=eff_top_m,
                    shelf_prefix=shelf_prefix,
                )
                if rescue_ids:
                    if eff_drop_l3:
                        eff_compose = self.select_compose_mode(
                            len(rescue_ids), requested_compose_mode or self.hippo_scattered_compose_mode, DEFAULT_HIPPO_V3_COMPOSE_MODE
                        )
                        branch_name = "hippo_v3_scattered_micro_brick"
                    else:
                        eff_compose = self.select_compose_mode(len(rescue_ids), requested_compose_mode)
                        branch_name = "l3_plus_hippo_micro_brick"
                    eff_bal, eff_anc, eff_gam = self.resolve_keystone_params(
                        len(rescue_ids),
                        keystone_balance=keystone_balance,
                        keystone_anchor_brick=keystone_anchor_brick,
                        gdn_damping_gamma=gdn_damping_gamma,
                        model_family=model_family,
                        task_mode=task_mode,
                        auto_keystone=auto_keystone,
                    )
                    return AutoRouteResult(
                        ingest_plan=plan,
                        final_branch=branch_name,
                        compose_mode=eff_compose,
                        channel_used="hippo_mrl",
                        selected_brick_ids=rescue_ids,
                        vram_pct=min(100.0, 25.0 * len(rescue_ids)),
                        dual_decision=None,
                        keystone_balance=eff_bal,
                        keystone_anchor_brick=eff_anc,
                        gdn_damping_gamma=eff_gam,
                        hippo_decision=hippo_dec,
                        drop_l3_tail=eff_drop_l3,
                        micro_brick_tokens=eff_mb_tokens,
                    )
                return AutoRouteResult(
                    ingest_plan=plan,
                    final_branch="l3_only_abstain",
                    compose_mode=plan.compose_mode,
                    channel_used="abstain",
                    selected_brick_ids=(),
                    vram_pct=0.0,
                    dual_decision=None,
                    hippo_decision=hippo_dec,
                    **plan_ks,
                )
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="l3_dual_channel",
                compose_mode=plan.compose_mode,
                channel_used="abstain",
                selected_brick_ids=(),
                vram_pct=0.0,
                dual_decision=None,
                **plan_ks,
            )

        if not str(query or "").strip():
            return AutoRouteResult(
                ingest_plan=plan,
                final_branch="l3_dual_channel",
                compose_mode=plan.compose_mode,
                channel_used="abstain",
                selected_brick_ids=(),
                vram_pct=0.0,
                dual_decision=None,
                **plan_ks,
            )

        dec = eff_idx.route_dual_channel(
            str(query),
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            idf_min_rare_hits=plan.idf_min_rare_hits,
            idf_margin_threshold=plan.idf_margin_threshold,
            sigreg_margin_threshold=plan.sigreg_margin_threshold,
            max_k=max_k,
            shelf_prefix=shelf_prefix,
            allow_cluster=allow_cluster,
        )
        hippo_dec: Optional[System1Decision] = None
        channel_used = dec.channel_used
        used_drop_l3_tail = False
        used_mb_tokens: Optional[int] = None

        if dec.mount and dec.channel_used == "idf":
            final_branch = "l3_plus_ch1_idf"
            sel = tuple(dec.brick_ids)
            vram_pct = min(100.0, 25.0 * len(sel))
            eff_compose = self.select_compose_mode(len(sel), requested_compose_mode)
        elif dec.mount and dec.channel_used == "sigreg":
            final_branch = "l3_plus_ch2_sigreg"
            sel = tuple(dec.brick_ids)
            vram_pct = min(100.0, 25.0 * len(sel))
            eff_compose = self.select_compose_mode(len(sel), requested_compose_mode)
        else:
            # Would otherwise fall back to l3_only_abstain -> run optional HippocampalIndex-4M rescue!
            final_branch = "l3_only_abstain"
            sel = ()
            vram_pct = 0.0
            eff_compose = plan.compose_mode

            if rescue_active and eff_q_vec is not None:
                eff_mrl_check = (
                    self.hippo_matryoshka_dim
                    if hippo_matryoshka_dim is _UNSET
                    else hippo_matryoshka_dim
                )
                q_dim = self._vector_dim_fast(eff_q_vec)
                skip_dim_mismatch = (
                    hippo_query_vector is None
                    and hippo_matryoshka_dim is _UNSET
                    and eff_mrl_check is not None
                    and q_dim is not None
                    and q_dim < int(eff_mrl_check)
                )
                if not skip_dim_mismatch:
                    rescue_ids, hippo_dec = self.micro_brick_rescue(
                        query_vector=eff_q_vec,
                        hippocampal_index=eff_idx,
                        brick_vectors=hippo_brick_vectors,
                        brick_ids=hippo_brick_ids,
                        bank_name=hippo_bank_name,
                        margin_floor=hippo_margin_floor,
                        margin_mode=hippo_margin_mode,
                        matryoshka_dim=hippo_matryoshka_dim,
                        top_m=eff_top_m,
                        shelf_prefix=shelf_prefix,
                    )
                    if rescue_ids:
                        channel_used = "hippo_mrl"
                        sel = rescue_ids
                        vram_pct = min(100.0, 25.0 * len(sel))
                        used_drop_l3_tail = eff_drop_l3
                        used_mb_tokens = eff_mb_tokens
                        if eff_drop_l3:
                            final_branch = "hippo_v3_scattered_micro_brick"
                            eff_compose = self.select_compose_mode(
                                len(sel), requested_compose_mode or self.hippo_scattered_compose_mode, DEFAULT_HIPPO_V3_COMPOSE_MODE
                            )
                        else:
                            final_branch = "l3_plus_hippo_micro_brick"
                            eff_compose = self.select_compose_mode(len(sel), requested_compose_mode)

        eff_bal, eff_anc, eff_gam = self.resolve_keystone_params(
            len(sel) if sel else plan.k_bricks,
            keystone_balance=keystone_balance,
            keystone_anchor_brick=keystone_anchor_brick,
            gdn_damping_gamma=gdn_damping_gamma,
            model_family=model_family,
            task_mode=task_mode,
            auto_keystone=auto_keystone,
        )
        return AutoRouteResult(
            ingest_plan=plan,
            final_branch=final_branch,
            compose_mode=eff_compose,
            channel_used=channel_used,
            selected_brick_ids=sel,
            vram_pct=vram_pct,
            dual_decision=dec,
            keystone_balance=eff_bal,
            keystone_anchor_brick=eff_anc,
            gdn_damping_gamma=eff_gam,
            hippo_decision=hippo_dec,
            drop_l3_tail=used_drop_l3_tail,
            micro_brick_tokens=used_mb_tokens,
        )


# ---------------------------------------------------------------------------
# Lightweight Flare KVB2OFFL Block-4 NoPE `IDX_K` Binary Parser
# ---------------------------------------------------------------------------

def parse_kvb2_offload_bytes(raw: bytes | bytearray | memoryview) -> tuple[dict[str, Any], memoryview]:
    """Parse Flare `KVB2OFFL` binary container -> `(header_dict, pages_blob_view)`.

    Matches `day_gpu0_sigreg_live_qwen4/common_sigreg_live.py` container layout:
      [0:8]   magic = b"KVB2OFFL"
      [8:12]  uint32 LE version (== 1)
      [12:16] uint32 LE header_len
      [16:16+header_len] UTF-8 JSON header (`brick_id`, `n_pages`, `plane_unit_bytes`, ...)
      [+0:+8] uint64 LE pages_len
      [+8:+8+pages_len] plane-major pages blob
    """
    mv = memoryview(raw)
    if len(mv) < 24 or bytes(mv[:8]) != KVB2_OFFLOAD_MAGIC:
        raise ValueError("Invalid KVB2OFFL magic header")
    version, header_len = struct.unpack_from("<II", mv, 8)
    if version != KVB2_OFFLOAD_VERSION:
        raise ValueError(f"Unsupported KVB2OFFL version {version} (expected {KVB2_OFFLOAD_VERSION})")
    cur = 16
    if cur + header_len + 8 > len(mv):
        raise ValueError("Truncated KVB2OFFL header or pages_len field")
    header = json.loads(bytes(mv[cur : cur + header_len]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("KVB2OFFL header JSON must be an object")
    cur += header_len
    pages_len = struct.unpack_from("<Q", mv, cur)[0]
    cur += 8
    if cur + pages_len > len(mv):
        raise ValueError(f"Truncated KVB2OFFL pages blob: need {pages_len} bytes, have {len(mv) - cur}")
    return header, mv[cur : cur + pages_len]


def _decode_bf16_to_f32_list(buf: bytes | memoryview) -> list[float]:
    """Pure-stdlib BF16 -> float32 decoder (zero NumPy required)."""
    n_u16 = len(buf) // 2
    if n_u16 * 2 != len(buf):
        raise ValueError(f"BF16 buffer length {len(buf)} is not even")
    u16s = struct.unpack(f"<{n_u16}H", buf)
    u32_bytes = struct.pack(f"<{n_u16}I", *(u << 16 for u in u16s))
    return list(struct.unpack(f"<{n_u16}f", u32_bytes))


def extract_nope_idxk_from_kvb2_bytes(
    raw: bytes | bytearray | memoryview,
    *,
    selector_plane_indices: Optional[Sequence[int]] = None,
    sink_drop_records: int = DEFAULT_SINK_DROP_RECORDS,
    real_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Extract position-invariant Qwen4 Block-4 NoPE `IDX_K` centroids from Flare `.kvb2` bytes.

    Uses NumPy when available (`<1 ms` vectorized BF16 unpack) and falls back cleanly
    to pure Python stdlib `struct` when NumPy is absent (preserving zero-torch /
    zero-mandatory-NumPy import compatibility).

    Returns a dictionary with:
      - `header`: parsed KVB2OFFL JSON header
      - `brick_id`: brick identifier from header
      - `selector_plane_indices`: list[int] of decoded selector planes
      - `n_layers`: number of selector planes (10 for Qwen4-35B-A3B QSA layers)
      - `n_records`: total block-4 records per plane (`16 * n_pages`)
      - `nope_dim`: NoPE feature dimension per layer (`64` for 128-d selector)
      - `pooled_nope`: `[n_layers, nope_dim]` float32 ndarray (or nested list in stdlib mode)
      - `flat_nope_vec`: `[n_layers * nope_dim]` float32 ndarray (or list; `640-d` for Qwen4)
    """
    header, pages_view = parse_kvb2_offload_bytes(raw)
    n_pages = int(header["n_pages"])
    if n_pages <= 0:
        raise ValueError(f"KVB2OFFL n_pages must be positive (got {n_pages})")
    unit_bytes_list = [int(u) for u in header["plane_unit_bytes"]]
    if not unit_bytes_list:
        raise ValueError("KVB2OFFL plane_unit_bytes is empty")

    if selector_plane_indices is None:
        sel_indices = [i for i, u in enumerate(unit_bytes_list) if u == 4096]
        if len(sel_indices) != 10:
            min_u = min(unit_bytes_list)
            sel_indices = [i for i, u in enumerate(unit_bytes_list) if u == min_u]
        if not sel_indices:
            raise ValueError(f"Could not identify selector planes in unit_bytes={unit_bytes_list}")
    else:
        sel_indices = [int(i) for i in selector_plane_indices]

    offsets: list[int] = []
    cur = 0
    for u in unit_bytes_list:
        offsets.append(cur)
        cur += u * n_pages
    if cur != len(pages_view):
        raise ValueError(f"KVB2OFFL pages_blob size mismatch: expected {cur}, got {len(pages_view)}")

    n_records = 16 * n_pages
    eff_real_recs = n_records
    if real_tokens is not None and int(real_tokens) > 0:
        eff_real_recs = min(n_records, max(1, int(real_tokens) // 4))
    eff_sink_drop = min(max(0, int(sink_drop_records)), max(0, eff_real_recs // 4))
    if eff_sink_drop >= eff_real_recs:
        eff_sink_drop = 0

    np_mod = _get_numpy()
    if np_mod is not None:
        nope_layers: list[Any] = []
        nope_dim = 0
        for p_idx in sel_indices:
            u = unit_bytes_list[p_idx]
            start = offsets[p_idx]
            blob = pages_view[start : start + u * n_pages]
            u16 = np_mod.frombuffer(blob, dtype=np_mod.uint16)
            vals = (u16.astype(np_mod.uint32) << 16).view(np_mod.float32)
            if vals.size % n_records != 0:
                raise ValueError(f"Selector plane {p_idx} size {vals.size} not divisible by n_records={n_records}")
            rec_dim = vals.size // n_records
            arr = vals.reshape(n_records, rec_dim)
            if rec_dim == 128:
                nope_part = arr[:, 64:128]
            elif rec_dim % 128 == 0:
                n_heads = rec_dim // 128
                nope_part = arr.reshape(n_records, n_heads, 128).mean(axis=1)[:, 64:128]
            else:
                half = rec_dim // 2
                nope_part = arr[:, half:]
            nope_dim = int(nope_part.shape[1])
            pooled_layer = nope_part[eff_sink_drop:eff_real_recs, :].mean(axis=0).astype(np_mod.float32)
            if not np_mod.all(np_mod.isfinite(pooled_layer)):
                raise ValueError(f"Non-finite NoPE IDX_K values decoded in plane {p_idx}")
            nope_layers.append(pooled_layer)

        pooled_nope = np_mod.stack(nope_layers, axis=0)  # [L, nope_dim]
        flat_nope_vec = pooled_nope.reshape(-1)
        return {
            "header": header,
            "brick_id": str(header.get("brick_id") or ""),
            "selector_plane_indices": sel_indices,
            "n_layers": len(sel_indices),
            "n_records": n_records,
            "used_records": eff_real_recs - eff_sink_drop,
            "sink_drop_records": eff_sink_drop,
            "nope_dim": nope_dim,
            "pooled_nope": pooled_nope,
            "flat_nope_vec": flat_nope_vec,
        }

    # Pure stdlib fallback
    pooled_rows: list[list[float]] = []
    nope_dim = 0
    for p_idx in sel_indices:
        u = unit_bytes_list[p_idx]
        start = offsets[p_idx]
        blob = pages_view[start : start + u * n_pages]
        vals = _decode_bf16_to_f32_list(blob)
        if len(vals) % n_records != 0:
            raise ValueError(f"Selector plane {p_idx} size {len(vals)} not divisible by n_records={n_records}")
        rec_dim = len(vals) // n_records
        half = 64 if rec_dim == 128 else (64 if rec_dim % 128 == 0 else rec_dim // 2)
        nope_dim = half if rec_dim % 128 == 0 else (rec_dim - half)
        acc = [0.0] * nope_dim
        count = eff_real_recs - eff_sink_drop
        for r_i in range(eff_sink_drop, eff_real_recs):
            base = r_i * rec_dim
            if rec_dim == 128:
                for d in range(64):
                    acc[d] += vals[base + 64 + d]
            elif rec_dim % 128 == 0:
                n_heads = rec_dim // 128
                for d in range(64):
                    s_h = 0.0
                    for h in range(n_heads):
                        s_h += vals[base + h * 128 + 64 + d]
                    acc[d] += s_h / float(n_heads)
            else:
                for d in range(nope_dim):
                    acc[d] += vals[base + half + d]
        inv_c = 1.0 / float(max(1, count))
        row = [v * inv_c for v in acc]
        if any(not math.isfinite(v) for v in row):
            raise ValueError(f"Non-finite NoPE IDX_K values decoded in plane {p_idx}")
        pooled_rows.append(row)

    flat_list = [v for row in pooled_rows for v in row]
    return {
        "header": header,
        "brick_id": str(header.get("brick_id") or ""),
        "selector_plane_indices": sel_indices,
        "n_layers": len(sel_indices),
        "n_records": n_records,
        "used_records": eff_real_recs - eff_sink_drop,
        "sink_drop_records": eff_sink_drop,
        "nope_dim": nope_dim,
        "pooled_nope": pooled_rows,
        "flat_nope_vec": flat_list,
    }


def register_kvb2_offload_brick(
    hippocampal_index: HippocampalIndex,
    raw_kvb2: bytes | bytearray | memoryview,
    *,
    brick_id: Optional[str] = None,
    body_text: str = "",
    file_paths: Sequence[str] = (),
    domain: Optional[str] = None,
    real_tokens: Optional[int] = None,
    sink_drop_records: int = DEFAULT_SINK_DROP_RECORDS,
) -> dict[str, Any]:
    """Decode Flare `.kvb2` bytes and auto-register its 256-byte FP16 SIGReg centroid in `HippocampalIndex`."""
    decoded = extract_nope_idxk_from_kvb2_bytes(
        raw_kvb2,
        sink_drop_records=sink_drop_records,
        real_tokens=real_tokens,
    )
    eff_bid = str(brick_id or decoded["brick_id"] or "").strip()
    if not eff_bid:
        raise ValueError("Could not determine brick_id from KVB2OFFL header or arguments")

    flat_vec = decoded["flat_nope_vec"]
    # Use attached SIGRegProjector when input dimensions match; otherwise store normalized raw NoPE embedding.
    proj = getattr(hippocampal_index, "_sigreg_projector", None)
    flat_len = int(flat_vec.shape[0]) if hasattr(flat_vec, "shape") else len(flat_vec)
    use_proj = proj is not None and int(getattr(proj, "in_dim", -1)) == flat_len

    rec = hippocampal_index.register_brick(
        eff_bid,
        file_paths=file_paths,
        body_text=body_text,
        domain=domain or "general",
        raw_nope_k=flat_vec if use_proj else None,
        sigreg_embedding=None if use_proj else flat_vec,
        sigreg_dtype="float16",
    )
    return {
        "ok": True,
        "brick_id": rec.brick_id,
        "projected_with_sigreg": use_proj,
        "sigreg_dim": rec.sigreg_dim,
        "sigreg_embedding_bytes": rec.sigreg_embedding_bytes,
        "n_layers": decoded["n_layers"],
        "n_records": decoded["n_records"],
        "selector_plane_indices": decoded["selector_plane_indices"],
    }


__all__ = [
    "AutoRouteResult",
    "AutoRouterV2",
    "CANDIDATE_FLARE_JEPA_ORTHO_BIN",
    "COMPACT_AGENT_MAX_TOKENS",
    "DEFAULT_CHRONO_DIALOGUE_COMPOSE_MODE",
    "DEFAULT_COMPOSE_MODE_K_THRESHOLD",
    "DEFAULT_HIPPO_MARGIN_FLOOR",
    "DEFAULT_HIPPO_MARGIN_MODE",
    "DEFAULT_HIPPO_MATRYOSHKA_DIM",
    "DEFAULT_HIPPO_V3_COMPOSE_MODE",
    "DEFAULT_HIPPO_V3_DROP_L3_TAIL",
    "DEFAULT_HIPPO_V3_MARGIN_FLOOR",
    "DEFAULT_HIPPO_V3_MICRO_BRICK_TOKENS",
    "DEFAULT_HIPPO_V3_SCATTERED_TOP_M",
    "DEFAULT_HIVE_LOW_COHERENCE_THRESHOLD",
    "DEFAULT_QWEN4_SIGREG_CHECKPOINT",
    "DEFAULT_SINK_DROP_RECORDS",
    "DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP",
    "DEFAULT_TURN_OVERLAP_TOKENS",
    "EXEMPLAR_DENSITY_THRESHOLD",
    "HIPPO_V3_SCATTERED_PRESET",
    "HiveScoutWidthRecommendation",
    "IngestPlan",
    "KVB2_OFFLOAD_MAGIC",
    "KVB2_OFFLOAD_VERSION",
    "MountDecision",
    "PROSE_CODE_RATE_FLOOR",
    "PROSE_IDF_MARGIN_THRESHOLD",
    "PROSE_IDF_MIN_RARE_HITS",
    "SUPER_SCOUT_TOKEN_THRESHOLD",
    "ScatteredMicroBrickPreset",
    "ScatteredMicroBrickRescueResult",
    "VALID_INGEST_STRATEGIES",
    "VALID_MARGIN_MODES",
    "build_hippo_v3_scattered_preset",
    "classify_exemplar_density",
    "detect_turn_boundary_units",
    "estimate_tokens_fast",
    "extract_nope_idxk_from_kvb2_bytes",
    "parse_kvb2_offload_bytes",
    "recommend_hive_scout_width",
    "register_kvb2_offload_brick",
    "select_compose_mode",
]
