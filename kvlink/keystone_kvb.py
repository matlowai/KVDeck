"""Keystone-KVB: Exact O(N) 3-Way / Multi-Tier FlashDecoding Reweighting & Task-Adaptive GDN Damping.

Attribution & Lineage
---------------------
The pie-preserving ``S = p_K + p_C`` Keystone Attention split was originated by
``roycho87/geiru_context_suite`` for MiniMax-H3 long-horizon video continuation,
preventing anchor-frame drift without distorting non-anchor or rest-of-context
attention mass. KVDeck back-transferred this exact algebraic invariant to hybrid
LLM ``.kvb`` brick composition:

  * **Protocol W3** (``24/24`` PASS): Zero-regression preservation of anchor +
    carried + rest attention mass on hybrid full-attention / QSA layers.
  * **Protocol W3b / W3c** (``0% -> 80% / 90%``): Split-brick verbatim and
    multi-brick anchor recovery when composing ``K >= 8`` IMRoPE / MRoPE / NoPE
    bricks, with strict BOS / ``KVD_SYSTEM_PRIMER`` isolation in ``R``.
  * **Exp X7** (``3.24x`` NLL sharpening): Zero-retraining scalar damping
    (``gamma_gdn in [0.0, 1.0]``) of composed Gated DeltaNet (GDN) recurrent
    states for verbatim lexicon / exact-lookup regimes (``gamma_gdn = 0.50``
    verified on live 45.6k ``Qwen4-35B-A3B`` at ``0.0 pt`` Coding regression).
  * **Wave 5 A9** (Table 38 breakthroughs):
    1. **Relevance-Gated ``Keystone-AutoBoost``**: Soft-clamped dynamic boost
       computed from already-free 3-way LSE statistics ``p_K`` and ``S = p_K + p_C``,
       gated by ``p_K / (p_K + tau_gate)`` (eliminating naive ``psi / p_K``
       inverted query selectivity on Carried-Brick queries and cutting static
       ``b=20`` clamping KL by ``-80.9%``).
    2. **Bayram Per-Query-Head Exclusion Mask (``head_exempt_mask``)**: Pins
       exact-copy NoPE retrieval query heads (``[H_q]`` or ``[L, H_q]``) strictly
       to ``b_{l,h} = 1.0`` (bit-exact ``0.0`` diff, zero GQA KV-head collision).
    3. **``PRISM-Delta`` V-Only Anchor Steering (``v_scale_k``)**: Scales ``O_K``
       directly inside the 3-way LSE merge without perturbing softmax routing
       (``-37.7%`` live ``Qwen4`` Exact NLL & ``100.0%`` Zero-Shot Para at
       ``0.0 pt`` Coding regression).

Mathematical Invariant (Zero Extra KV Reads, O(N) Single-Pass FlashDecoding)
----------------------------------------------------------------------------
Partition KV positions into three disjoint subsets:
  * ``K``: Keystone / anchor brick slice (tile output ``o_k``, log-sum-exp ``lse_k``)
  * ``C``: Carried mounted bricks (tile output ``o_c``, log-sum-exp ``lse_c``)
  * ``R``: Untouched rest — system prompt, recent turns, query (``o_r``, ``lse_r``)

With ``m = max(lse_k, lse_c, lse_r)``, ``z_* = exp(lse_* - m)``, ``z_tot = z_k + z_c + z_r``:
  * ``s_num = z_k + z_c``, ``denom = b * z_k + z_c``
  * ``alpha_k = b * s_num / denom``, ``alpha_c = s_num / denom`` (``1.0`` if ``denom == 0``)
  * ``o = (alpha_k * z_k * o_k + alpha_c * z_c * o_c + z_r * o_r) / z_tot``

Key algebraic properties:
  1. **Exact bit-identical bypass** at ``b == 1.0`` (``alpha_k = alpha_c = 1.0``).
  2. **Exact pie preservation**: ``p_K' + p_C' = p_K + p_C = S`` and ``p_R' = p_R``.
  3. **Exact self-gating**: When ``p_K -> 0`` (a head does not attend to the anchor),
     ``alpha_c -> 1.0`` and the head is untouched.
  4. **Full-attention / QSA layers ONLY**: Keystone reweighting targets full/QSA
     attention layers (``target_layers``) and NEVER modifies GDN recurrent attention.

Dependency Safety
-----------------
Pure-stdlib at import time (ZERO eager ``torch`` or ``numpy`` import). Dispatches
cleanly at call time on PyTorch tensors, NumPy arrays, or Python floats/lists.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Lazy Backend Helpers (Zero Eager PyTorch / NumPy Import)
# ---------------------------------------------------------------------------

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


def _is_torch_tensor(x: Any) -> bool:
    mod = getattr(type(x), "__module__", "")
    return isinstance(mod, str) and (mod == "torch" or mod.startswith("torch."))


def _get_torch() -> Any:
    if "torch" in sys.modules:
        return sys.modules["torch"]
    import torch  # type: ignore[import-not-found]

    return torch


def _is_numpy_like(x: Any) -> bool:
    mod = getattr(type(x), "__module__", "")
    return isinstance(mod, str) and (mod == "numpy" or mod.startswith("numpy."))


def _validate_finite_float(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return v


def validate_keystone_balance(balance: float) -> float:
    """Validate ``keystone_balance`` (finite float ``>= 1.0``)."""
    b = _validate_finite_float("balance", balance)
    if b < 1.0:
        raise ValueError(f"balance must be >= 1.0 (1.0 = exact bypass), got {balance!r}")
    return b


def validate_gdn_damping_gamma(gamma_gdn: float) -> float:
    """Validate ``gdn_damping_gamma`` (finite float in ``[0.0, 1.0]``)."""
    g = _validate_finite_float("gdn_damping_gamma", gamma_gdn)
    if g < 0.0 or g > 1.0:
        raise ValueError(f"gdn_damping_gamma must be in [0.0, 1.0], got {gamma_gdn!r}")
    return g


VALID_KEYSTONE_MODES: tuple[str, ...] = (
    "static",
    "gated_autoboost",
    "gated_boost",
    "ratio_clip",
    "exact_target",
)


def validate_keystone_mode(mode: str) -> str:
    """Validate and canonicalize Keystone reweighting mode."""
    m = str(mode or "").strip().lower()
    if m == "gated_boost":
        return "gated_autoboost"
    if m not in ("static", "gated_autoboost", "ratio_clip", "exact_target"):
        raise ValueError(
            f"Unsupported keystone mode {mode!r}; expected one of {VALID_KEYSTONE_MODES}"
        )
    return m


def validate_prism_v_scale_k(v_scale_k: float) -> float:
    """Validate ``PRISM-Delta`` V-only anchor steering factor (finite float ``>= 1.0``)."""
    v = _validate_finite_float("v_scale_k", v_scale_k)
    if v < 1.0:
        raise ValueError(f"v_scale_k must be >= 1.0 (1.0 = exact identity), got {v_scale_k!r}")
    return v


def validate_autoboost_params(
    *,
    psi_target: float,
    eps_carry: float,
    tau_gate: float,
    b_cap: float,
    delta: float = 1e-6,
) -> tuple[float, float, float, float, float]:
    """Validate relevance-gated ``Keystone-AutoBoost`` hyperparameters."""
    psi = _validate_finite_float("psi_target", psi_target)
    if psi > 1.0:
        raise ValueError(f"psi_target must be <= 1.0 (<= 0.0 = exact bypass), got {psi_target!r}")
    eps_c = _validate_finite_float("eps_carry", eps_carry)
    if eps_c < 0.0 or eps_c > 1.0:
        raise ValueError(f"eps_carry must be in [0.0, 1.0], got {eps_carry!r}")
    tau = _validate_finite_float("tau_gate", tau_gate)
    if tau < 0.0:
        raise ValueError(f"tau_gate must be >= 0.0, got {tau_gate!r}")
    cap = float(b_cap)
    if math.isnan(cap) or cap < 1.0:
        raise ValueError(f"b_cap must be >= 1.0 (or +inf), got {b_cap!r}")
    dlt = _validate_finite_float("delta", delta)
    if dlt <= 0.0:
        raise ValueError(f"delta must be > 0.0, got {delta!r}")
    return psi, eps_c, tau, cap, dlt


def _normalize_head_exempt_mask_tuple(
    mask: Any,
) -> Optional[tuple[Any, ...]]:
    """Normalize an optional 1D ``[H_q]`` or 2D ``[L, H_q]`` boolean mask into immutable tuples."""
    if mask is None:
        return None
    if _is_torch_tensor(mask):
        raw = mask.detach().to(device="cpu").bool().tolist()
    elif _is_numpy_like(mask):
        raw = mask.astype(bool).tolist()
    elif isinstance(mask, (list, tuple)):
        raw = list(mask)
    else:
        raise ValueError(
            f"head_exempt_mask must be a 1D [H_q] or 2D [L, H_q] boolean sequence/array/tensor, got {type(mask).__name__}"
        )
    if not raw:
        raise ValueError("head_exempt_mask must be non-empty")
    first = raw[0]
    if isinstance(first, (list, tuple)):
        row_len = len(first)
        if row_len == 0:
            raise ValueError("head_exempt_mask 2D rows must be non-empty")
        rows: list[tuple[bool, ...]] = []
        for idx, row in enumerate(raw):
            if not isinstance(row, (list, tuple)) or len(row) != row_len:
                raise ValueError(f"head_exempt_mask row {idx} must have length {row_len}")
            rows.append(tuple(bool(v) for v in row))
        return tuple(rows)
    if any(isinstance(v, (list, tuple)) for v in raw):
        raise ValueError("head_exempt_mask has ragged dimensions")
    return tuple(bool(v) for v in raw)


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

DEFAULT_KEYSTONE_BALANCE: float = 1.0
DEFAULT_GDN_DAMPING_GAMMA: float = 1.0
DEFAULT_ANCHOR_SLICE_NAME: str = "anchor"
DEFAULT_KEYSTONE_MODE: str = "static"
DEFAULT_AUTOBOOST_MODE: str = "gated_autoboost"
DEFAULT_AUTOBOOST_PSI_TARGET: float = 0.80
DEFAULT_AUTOBOOST_EPS_CARRY: float = 0.05
DEFAULT_AUTOBOOST_TAU_GATE: float = 0.05
DEFAULT_AUTOBOOST_B_CAP: float = 5.0
DEFAULT_AUTOBOOST_DELTA: float = 1e-6
DEFAULT_PRISM_V_SCALE_K: float = 1.0
DEFAULT_W3C_A9_GDN_GAMMA: float = 0.50


@dataclass(frozen=True)
class KeystoneKVBConfig:
    """Production configuration for Keystone-KVB FlashDecoding, A9 AutoBoost, PRISM-V & GDN Damping.

    Attributes:
        balance: Static anchor reweighting factor ``>= 1.0`` (used when
            ``mode == "static"``). ``1.0`` is an exact bit-identical bypass.
        anchor_slice_name: Logical slice / brick role boosted (default ``"anchor"``).
        tier_weights: Optional multi-tier weight mapping (e.g.
            ``{"soul": 2.5, "lexicon": 2.0, "carried": 1.0}``) for generalized
            ``M >= 2`` pie-preserving reweighting.
        gdn_damping_gamma: Scalar damping ``gamma_gdn in [0.0, 1.0]`` applied to
            composed GDN recurrent state (``1.0`` = exact no-op; ``0.50`` = W3c/A9
            verified production damping; ``0.0`` = pure QSA verbatim mode per Exp X7).
        target_layers: Optional explicit tuple of full-attention / QSA layer
            indices. ``None`` defaults to all full-attention / QSA layers only —
            Keystone attention reweighting NEVER touches GDN recurrent layers.
        mode: Reweighting mode (``"static"``, ``"gated_autoboost"``,
            ``"ratio_clip"``, ``"exact_target"``). Defaults to ``"static"`` for
            100% backward compatibility with existing callers; ``recommend_keystone_policy``
            selects ``"gated_autoboost"`` for active multi-brick / A9 regimes.
        psi_target: Target anchor attention mass for dynamic AutoBoost modes
            (A9 default ``0.80``; ``<= 0.0`` triggers exact ``0.0`` bypass).
        eps_carry: Soft-clamp carried-context floor ``epsilon`` (A9 default ``0.05``).
        tau_gate: Smooth relevance-gate half-saturation constant ``tau``
            (A9 default ``0.05``; cures naive ``psi / p_K`` inverted selectivity).
        b_cap: Upper cap on dynamic boost before relevance gating (A9 default ``5.0``).
        delta: Denominator stabilizer for ``p_K + delta`` (default ``1e-6``).
        v_scale_k: Optional ``PRISM-Delta`` V-only anchor steering multiplier
            ``>= 1.0`` (``1.0`` = exact identity; scales ``O_K`` without perturbing
            softmax routing).
        head_exempt_mask: Optional Bayram per-query-head boolean exclusion mask
            (``[H_q]`` or ``[L, H_q]`` where ``True`` pins exact-copy retrieval
            query heads strictly to ``b_{l,h} = 1.0`` and ``v_scale_k = 1.0``).
    """

    balance: float = DEFAULT_KEYSTONE_BALANCE
    anchor_slice_name: str = DEFAULT_ANCHOR_SLICE_NAME
    tier_weights: Optional[dict[str, float]] = None
    gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA
    target_layers: Optional[tuple[int, ...]] = None
    mode: str = DEFAULT_KEYSTONE_MODE
    psi_target: float = DEFAULT_AUTOBOOST_PSI_TARGET
    eps_carry: float = DEFAULT_AUTOBOOST_EPS_CARRY
    tau_gate: float = DEFAULT_AUTOBOOST_TAU_GATE
    b_cap: float = DEFAULT_AUTOBOOST_B_CAP
    delta: float = DEFAULT_AUTOBOOST_DELTA
    v_scale_k: float = DEFAULT_PRISM_V_SCALE_K
    head_exempt_mask: Optional[tuple[Any, ...]] = None

    def __post_init__(self) -> None:
        b = validate_keystone_balance(self.balance)
        g = validate_gdn_damping_gamma(self.gdn_damping_gamma)
        m = validate_keystone_mode(self.mode)
        psi, eps_c, tau, cap, dlt = validate_autoboost_params(
            psi_target=self.psi_target,
            eps_carry=self.eps_carry,
            tau_gate=self.tau_gate,
            b_cap=self.b_cap,
            delta=self.delta,
        )
        vk = validate_prism_v_scale_k(self.v_scale_k)
        hem = _normalize_head_exempt_mask_tuple(self.head_exempt_mask)

        object.__setattr__(self, "balance", b)
        object.__setattr__(self, "gdn_damping_gamma", g)
        object.__setattr__(self, "anchor_slice_name", str(self.anchor_slice_name or DEFAULT_ANCHOR_SLICE_NAME))
        object.__setattr__(self, "mode", m)
        object.__setattr__(self, "psi_target", psi)
        object.__setattr__(self, "eps_carry", eps_c)
        object.__setattr__(self, "tau_gate", tau)
        object.__setattr__(self, "b_cap", cap)
        object.__setattr__(self, "delta", dlt)
        object.__setattr__(self, "v_scale_k", vk)
        object.__setattr__(self, "head_exempt_mask", hem)

        if self.tier_weights is not None:
            cleaned: dict[str, float] = {}
            for k, raw_w in self.tier_weights.items():
                name = str(k).strip()
                if not name:
                    raise ValueError("tier_weights keys must be non-empty strings")
                w = _validate_finite_float(f"tier_weights[{name!r}]", raw_w)
                if w < 0.0:
                    raise ValueError(f"tier_weights[{name!r}] must be >= 0.0, got {raw_w!r}")
                cleaned[name] = w
            object.__setattr__(self, "tier_weights", cleaned)

        if self.target_layers is not None:
            layers = tuple(int(idx) for idx in self.target_layers)
            if any(idx < 0 for idx in layers):
                raise ValueError(f"target_layers must be non-negative integers, got {layers!r}")
            object.__setattr__(self, "target_layers", layers)

    @property
    def is_keystone_bypass(self) -> bool:
        """True when Keystone attention reweighting and PRISM-V steering are exact identity no-ops."""
        if self.v_scale_k != 1.0:
            return False
        if self.tier_weights:
            vals = list(self.tier_weights.values())
            if len(vals) >= 2 and not (all(v > 0.0 and v == vals[0] for v in vals)):
                return False
        if self.mode == "static":
            return self.balance == 1.0
        return self.psi_target <= 0.0

    @property
    def is_gdn_damping_bypass(self) -> bool:
        """True when GDN recurrent state damping is an exact no-op."""
        return self.gdn_damping_gamma == 1.0

    @property
    def is_identity(self) -> bool:
        """True when both Keystone reweighting and GDN damping are exact no-ops."""
        return self.is_keystone_bypass and self.is_gdn_damping_bypass

    def to_dict(self) -> dict[str, Any]:
        hem_out: Any = None
        if self.head_exempt_mask is not None:
            if self.head_exempt_mask and isinstance(self.head_exempt_mask[0], tuple):
                hem_out = [list(row) for row in self.head_exempt_mask]
            else:
                hem_out = list(self.head_exempt_mask)
        return {
            "balance": self.balance,
            "anchor_slice_name": self.anchor_slice_name,
            "tier_weights": dict(self.tier_weights) if self.tier_weights is not None else None,
            "gdn_damping_gamma": self.gdn_damping_gamma,
            "target_layers": list(self.target_layers) if self.target_layers is not None else None,
            "mode": self.mode,
            "psi_target": self.psi_target,
            "eps_carry": self.eps_carry,
            "tau_gate": self.tau_gate,
            "b_cap": self.b_cap,
            "delta": self.delta,
            "v_scale_k": self.v_scale_k,
            "head_exempt_mask": hem_out,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeystoneKVBConfig":
        raw_layers = data.get("target_layers")
        raw_tiers = data.get("tier_weights")
        return cls(
            balance=float(data.get("balance", DEFAULT_KEYSTONE_BALANCE)),
            anchor_slice_name=str(data.get("anchor_slice_name", DEFAULT_ANCHOR_SLICE_NAME)),
            tier_weights=dict(raw_tiers) if isinstance(raw_tiers, Mapping) else None,
            gdn_damping_gamma=float(data.get("gdn_damping_gamma", DEFAULT_GDN_DAMPING_GAMMA)),
            target_layers=tuple(int(i) for i in raw_layers) if raw_layers is not None else None,
            mode=str(data.get("mode", DEFAULT_KEYSTONE_MODE)),
            psi_target=float(data.get("psi_target", DEFAULT_AUTOBOOST_PSI_TARGET)),
            eps_carry=float(data.get("eps_carry", DEFAULT_AUTOBOOST_EPS_CARRY)),
            tau_gate=float(data.get("tau_gate", DEFAULT_AUTOBOOST_TAU_GATE)),
            b_cap=float(data.get("b_cap", DEFAULT_AUTOBOOST_B_CAP)),
            delta=float(data.get("delta", DEFAULT_AUTOBOOST_DELTA)),
            v_scale_k=float(data.get("v_scale_k", DEFAULT_PRISM_V_SCALE_K)),
            head_exempt_mask=data.get("head_exempt_mask"),
        )


# ---------------------------------------------------------------------------
# Shape Normalization Helpers
# ---------------------------------------------------------------------------

def _align_lse_torch(lse: Any, o_ref: Any, compute_dtype: Any) -> tuple[Any, bool]:
    """Convert ``lse`` to a broadcastable tensor ``[..., 1]`` matching ``o_ref``."""
    torch = _get_torch()
    if _is_torch_tensor(lse):
        t = lse.to(device=o_ref.device, dtype=compute_dtype)
    else:
        t = torch.as_tensor(lse, device=o_ref.device, dtype=compute_dtype)
    if o_ref.ndim == 0:
        if t.ndim != 0:
            raise ValueError(f"Scalar output expects scalar lse, got shape {tuple(t.shape)}")
        return t, False
    if t.ndim == 0:
        # Broadcast scalar lse (e.g. float('-inf')) across all query positions
        t = t.expand(o_ref.shape[:-1]).unsqueeze(-1)
        return t, True
    if t.ndim == o_ref.ndim - 1 and tuple(t.shape) == tuple(o_ref.shape[:-1]):
        return t.unsqueeze(-1), True
    if t.ndim == o_ref.ndim and tuple(t.shape[:-1]) == tuple(o_ref.shape[:-1]) and t.shape[-1] == 1:
        return t, False
    raise ValueError(
        f"Incompatible lse shape {tuple(t.shape)} for output shape {tuple(o_ref.shape)}; "
        f"expected {tuple(o_ref.shape[:-1])} or {tuple(o_ref.shape[:-1]) + (1,)}"
    )


def _align_lse_numpy(lse: Any, o_ref: Any, compute_dtype: Any, np_mod: Any) -> tuple[Any, bool]:
    """Convert ``lse`` to a broadcastable ndarray ``[..., 1]`` matching ``o_ref``."""
    arr = np_mod.asarray(lse, dtype=compute_dtype)
    if o_ref.ndim == 0:
        if arr.ndim != 0:
            raise ValueError(f"Scalar output expects scalar lse, got shape {arr.shape}")
        return arr, False
    if arr.ndim == 0:
        arr = np_mod.broadcast_to(arr, o_ref.shape[:-1])[..., None]
        return arr, True
    if arr.ndim == o_ref.ndim - 1 and arr.shape == o_ref.shape[:-1]:
        return arr[..., None], True
    if arr.ndim == o_ref.ndim and arr.shape[:-1] == o_ref.shape[:-1] and arr.shape[-1] == 1:
        return arr, False
    raise ValueError(
        f"Incompatible lse shape {arr.shape} for output shape {o_ref.shape}; "
        f"expected {o_ref.shape[:-1]} or {o_ref.shape[:-1] + (1,)}"
    )


def _restore_lse_shape_torch(t: Any, unsqueezed: bool) -> Any:
    return t.squeeze(-1) if unsqueezed and t.ndim >= 1 else t


def _restore_lse_shape_numpy(arr: Any, unsqueezed: bool) -> Any:
    return arr[..., 0] if unsqueezed and arr.ndim >= 1 else arr


# ---------------------------------------------------------------------------
# Exact O(N) 3-Way FlashDecoding Reduction
# ---------------------------------------------------------------------------

def _combine_3way_torch(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    balance: float,
    return_stats: bool,
) -> Any:
    torch = _get_torch()
    out_dtype = o_k.dtype
    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    ok = o_k.to(dtype=compute_dtype)
    oc = o_c.to(device=ok.device, dtype=compute_dtype)
    or_ = o_r.to(device=ok.device, dtype=compute_dtype)
    if ok.shape != oc.shape or ok.shape != or_.shape:
        raise ValueError(
            f"o_k, o_c, o_r shapes must match, got {tuple(ok.shape)}, {tuple(oc.shape)}, {tuple(or_.shape)}"
        )

    lk, unsq_k = _align_lse_torch(lse_k, ok, compute_dtype)
    lc, _ = _align_lse_torch(lse_c, ok, compute_dtype)
    lr, _ = _align_lse_torch(lse_r, ok, compute_dtype)

    m = torch.maximum(torch.maximum(lk, lc), lr)
    all_neg_inf = torch.isinf(m) & (m < 0)
    m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)

    z_k = torch.exp(lk - m_safe)
    z_c = torch.exp(lc - m_safe)
    z_r = torch.exp(lr - m_safe)
    z_tot = z_k + z_c + z_r
    z_tot_safe = torch.where(z_tot > 0, z_tot, torch.ones_like(z_tot))

    zeros_o = torch.zeros_like(ok)
    if balance == 1.0:
        # Exact bit-identical bypass: alpha_k == 1.0, alpha_c == 1.0
        term_k = torch.where(z_k > 0, z_k * ok, zeros_o)
        term_c = torch.where(z_c > 0, z_c * oc, zeros_o)
        term_r = torch.where(z_r > 0, z_r * or_, zeros_o)
        o_comb = torch.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
        out = o_comb.to(dtype=out_dtype)
        if not return_stats:
            return out
        ones_lse = torch.ones_like(z_k)
        alpha_k = ones_lse
        alpha_c = ones_lse
    else:
        s_num = z_k + z_c
        denom = balance * z_k + z_c
        denom_pos = denom > 0
        denom_safe = torch.where(denom_pos, denom, torch.ones_like(denom))
        ones_lse = torch.ones_like(denom)
        alpha_k = torch.where(denom_pos, (balance * s_num) / denom_safe, ones_lse)
        alpha_c = torch.where(denom_pos, s_num / denom_safe, ones_lse)

        w_k = alpha_k * z_k
        w_c = alpha_c * z_c
        term_k = torch.where(z_k > 0, w_k * ok, zeros_o)
        term_c = torch.where(z_c > 0, w_c * oc, zeros_o)
        term_r = torch.where(z_r > 0, z_r * or_, zeros_o)
        o_comb = torch.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
        out = o_comb.to(dtype=out_dtype)
        if not return_stats:
            return out

    neg_inf = torch.full_like(m, float("-inf"))
    lse_total = torch.where(z_tot > 0, m_safe + torch.log(z_tot_safe), neg_inf)
    p_k = torch.where(z_tot > 0, z_k / z_tot_safe, torch.zeros_like(z_k))
    p_c = torch.where(z_tot > 0, z_c / z_tot_safe, torch.zeros_like(z_c))
    p_r = torch.where(z_tot > 0, z_r / z_tot_safe, torch.zeros_like(z_r))
    p_k_p = alpha_k * p_k
    p_c_p = alpha_c * p_c
    stats = {
        "balance": float(balance),
        "lse_total": _restore_lse_shape_torch(lse_total, unsq_k),
        "alpha_k": _restore_lse_shape_torch(alpha_k, unsq_k),
        "alpha_c": _restore_lse_shape_torch(alpha_c, unsq_k),
        "p_k": _restore_lse_shape_torch(p_k, unsq_k),
        "p_c": _restore_lse_shape_torch(p_c, unsq_k),
        "p_r": _restore_lse_shape_torch(p_r, unsq_k),
        "p_k_prime": _restore_lse_shape_torch(p_k_p, unsq_k),
        "p_c_prime": _restore_lse_shape_torch(p_c_p, unsq_k),
        "p_r_prime": _restore_lse_shape_torch(p_r, unsq_k),
        "pie_S": _restore_lse_shape_torch(p_k + p_c, unsq_k),
        "pie_S_prime": _restore_lse_shape_torch(p_k_p + p_c_p, unsq_k),
    }
    return out, stats


def _combine_3way_numpy(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    balance: float,
    return_stats: bool,
    np_mod: Any,
) -> Any:
    raw_ok = np_mod.asarray(o_k)
    out_dtype = raw_ok.dtype if np_mod.issubdtype(raw_ok.dtype, np_mod.floating) else np_mod.float32
    compute_dtype = np_mod.float64 if out_dtype == np_mod.float64 else np_mod.float32

    ok = raw_ok.astype(compute_dtype, copy=False)
    oc = np_mod.asarray(o_c, dtype=compute_dtype)
    or_ = np_mod.asarray(o_r, dtype=compute_dtype)
    if ok.shape != oc.shape or ok.shape != or_.shape:
        raise ValueError(f"o_k, o_c, o_r shapes must match, got {ok.shape}, {oc.shape}, {or_.shape}")

    lk, unsq_k = _align_lse_numpy(lse_k, ok, compute_dtype, np_mod)
    lc, _ = _align_lse_numpy(lse_c, ok, compute_dtype, np_mod)
    lr, _ = _align_lse_numpy(lse_r, ok, compute_dtype, np_mod)

    m = np_mod.maximum(np_mod.maximum(lk, lc), lr)
    all_neg_inf = np_mod.isinf(m) & (m < 0)
    m_safe = np_mod.where(all_neg_inf, compute_dtype(0.0), m)

    z_k = np_mod.exp(lk - m_safe)
    z_c = np_mod.exp(lc - m_safe)
    z_r = np_mod.exp(lr - m_safe)
    z_tot = z_k + z_c + z_r
    z_tot_safe = np_mod.where(z_tot > 0, z_tot, compute_dtype(1.0))

    zeros_o = np_mod.zeros_like(ok)
    with np_mod.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if balance == 1.0:
            term_k = np_mod.where(z_k > 0, z_k * ok, zeros_o)
            term_c = np_mod.where(z_c > 0, z_c * oc, zeros_o)
            term_r = np_mod.where(z_r > 0, z_r * or_, zeros_o)
            o_comb = np_mod.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
            out = o_comb.astype(out_dtype, copy=False)
            if not return_stats:
                return out
            alpha_k = np_mod.ones_like(z_k)
            alpha_c = np_mod.ones_like(z_c)
        else:
            b_val = compute_dtype(balance)
            s_num = z_k + z_c
            denom = b_val * z_k + z_c
            denom_pos = denom > 0
            denom_safe = np_mod.where(denom_pos, denom, compute_dtype(1.0))
            alpha_k = np_mod.where(denom_pos, (b_val * s_num) / denom_safe, compute_dtype(1.0))
            alpha_c = np_mod.where(denom_pos, s_num / denom_safe, compute_dtype(1.0))

            w_k = alpha_k * z_k
            w_c = alpha_c * z_c
            term_k = np_mod.where(z_k > 0, w_k * ok, zeros_o)
            term_c = np_mod.where(z_c > 0, w_c * oc, zeros_o)
            term_r = np_mod.where(z_r > 0, z_r * or_, zeros_o)
            o_comb = np_mod.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
            out = o_comb.astype(out_dtype, copy=False)
            if not return_stats:
                return out

        lse_total = np_mod.where(z_tot > 0, m_safe + np_mod.log(z_tot_safe), compute_dtype(-np_mod.inf))
        p_k = np_mod.where(z_tot > 0, z_k / z_tot_safe, compute_dtype(0.0))
        p_c = np_mod.where(z_tot > 0, z_c / z_tot_safe, compute_dtype(0.0))
        p_r = np_mod.where(z_tot > 0, z_r / z_tot_safe, compute_dtype(0.0))
        p_k_p = alpha_k * p_k
        p_c_p = alpha_c * p_c

    stats = {
        "balance": float(balance),
        "lse_total": _restore_lse_shape_numpy(lse_total, unsq_k),
        "alpha_k": _restore_lse_shape_numpy(alpha_k, unsq_k),
        "alpha_c": _restore_lse_shape_numpy(alpha_c, unsq_k),
        "p_k": _restore_lse_shape_numpy(p_k, unsq_k),
        "p_c": _restore_lse_shape_numpy(p_c, unsq_k),
        "p_r": _restore_lse_shape_numpy(p_r, unsq_k),
        "p_k_prime": _restore_lse_shape_numpy(p_k_p, unsq_k),
        "p_c_prime": _restore_lse_shape_numpy(p_c_p, unsq_k),
        "p_r_prime": _restore_lse_shape_numpy(p_r, unsq_k),
        "pie_S": _restore_lse_shape_numpy(p_k + p_c, unsq_k),
        "pie_S_prime": _restore_lse_shape_numpy(p_k_p + p_c_p, unsq_k),
    }
    return out, stats


def _combine_3way_pure_python(
    o_k: Sequence[float] | float,
    lse_k: float,
    o_c: Sequence[float] | float,
    lse_c: float,
    o_r: Sequence[float] | float,
    lse_r: float,
    balance: float,
    return_stats: bool,
) -> Any:
    """Pure-stdlib fallback for 1D vector or scalar inputs when NumPy is absent."""
    scalar_mode = not isinstance(o_k, (list, tuple))
    vk = [float(o_k)] if scalar_mode else [float(v) for v in o_k]
    vc = [float(o_c)] if scalar_mode else [float(v) for v in o_c]
    vr = [float(o_r)] if scalar_mode else [float(v) for v in o_r]
    if len(vk) != len(vc) or len(vk) != len(vr):
        raise ValueError(f"Vector lengths must match, got {len(vk)}, {len(vc)}, {len(vr)}")

    lk, lc, lr = float(lse_k), float(lse_c), float(lse_r)
    m = max(lk, lc, lr)
    if math.isinf(m) and m < 0:
        out_vec = [0.0] * len(vk)
        out_val: Any = out_vec[0] if scalar_mode else out_vec
        if not return_stats:
            return out_val
        return out_val, {
            "balance": float(balance),
            "lse_total": float("-inf"),
            "alpha_k": 1.0,
            "alpha_c": 1.0,
            "p_k": 0.0,
            "p_c": 0.0,
            "p_r": 0.0,
            "p_k_prime": 0.0,
            "p_c_prime": 0.0,
            "p_r_prime": 0.0,
            "pie_S": 0.0,
            "pie_S_prime": 0.0,
        }

    z_k = math.exp(lk - m)
    z_c = math.exp(lc - m)
    z_r = math.exp(lr - m)
    z_tot = z_k + z_c + z_r

    if balance == 1.0:
        alpha_k = 1.0
        alpha_c = 1.0
    else:
        s_num = z_k + z_c
        denom = balance * z_k + z_c
        if denom > 0.0:
            alpha_k = (balance * s_num) / denom
            alpha_c = s_num / denom
        else:
            alpha_k = 1.0
            alpha_c = 1.0

    wk = alpha_k * z_k
    wc = alpha_c * z_c
    out_vec = [
        ((wk * vk[i] if z_k > 0.0 else 0.0) + (wc * vc[i] if z_c > 0.0 else 0.0) + (z_r * vr[i] if z_r > 0.0 else 0.0))
        / z_tot
        for i in range(len(vk))
    ]
    out_val = out_vec[0] if scalar_mode else out_vec
    if not return_stats:
        return out_val
    p_k = z_k / z_tot
    p_c = z_c / z_tot
    p_r = z_r / z_tot
    return out_val, {
        "balance": float(balance),
        "lse_total": m + math.log(z_tot),
        "alpha_k": alpha_k,
        "alpha_c": alpha_c,
        "p_k": p_k,
        "p_c": p_c,
        "p_r": p_r,
        "p_k_prime": alpha_k * p_k,
        "p_c_prime": alpha_c * p_c,
        "p_r_prime": p_r,
        "pie_S": p_k + p_c,
        "pie_S_prime": alpha_k * p_k + alpha_c * p_c,
    }


def keystone_flash_decode_combine_3way(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    balance: float = 1.5,
    *,
    head_exempt_mask: Optional[Any] = None,
    layer_idx: Optional[int] = None,
    head_axis: Optional[int] = None,
    v_scale_k: float = DEFAULT_PRISM_V_SCALE_K,
    return_stats: bool = False,
) -> Any:
    """Exact O(N) 3-way FlashDecoding ``(O, lse)`` Keystone-KVB reduction.

    Combines partial attention outputs and log-sum-exp accumulators from:
      * ``(o_k, lse_k)``: Keystone / anchor brick slice
      * ``(o_c, lse_c)``: Carried mounted bricks
      * ``(o_r, lse_r)``: Untouched rest (system prompt, recent turns, query)

    while preserving the mounted pie ``p_K' + p_C' == p_K + p_C == S`` and leaving
    ``p_R' == p_R`` bit-for-bit untouched. At ``balance == 1.0`` (and
    ``v_scale_k == 1.0``), short-circuits directly to vanilla 3-way FlashDecoding
    (``alpha_k == 1.0, alpha_c == 1.0``).

    Optionally accepts A9 Bayram ``head_exempt_mask`` (``[H_q]`` or ``[L, H_q]``)
    and ``PRISM-Delta`` V-only anchor steering ``v_scale_k >= 1.0``.

    Works cleanly on PyTorch tensors, NumPy arrays, or Python floats/vectors.
    """
    b = validate_keystone_balance(balance)
    vk = validate_prism_v_scale_k(v_scale_k)
    if head_exempt_mask is not None or vk != 1.0:
        return keystone_flash_3way_autoboost(
            o_k,
            lse_k,
            o_c,
            lse_c,
            o_r,
            lse_r,
            mode="static",
            balance=b,
            head_exempt_mask=head_exempt_mask,
            layer_idx=layer_idx,
            head_axis=head_axis,
            v_scale_k=vk,
            return_stats=return_stats,
        )
    if _is_torch_tensor(o_k) or _is_torch_tensor(o_c) or _is_torch_tensor(o_r):
        return _combine_3way_torch(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats)
    np_mod = _get_numpy()
    if np_mod is not None:
        return _combine_3way_numpy(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats, np_mod)
    return _combine_3way_pure_python(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats)


# ---------------------------------------------------------------------------
# Wave 5 A9: Relevance-Gated Keystone-AutoBoost + Bayram Head-Mask + PRISM-V
# ---------------------------------------------------------------------------

def _resolve_head_exempt_broadcast_shape(
    mask_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    *,
    head_axis: Optional[int] = None,
) -> tuple[int, ...]:
    """Compute a broadcast shape aligning a 1D ``[H_q]`` or 2D ``[L, H_q]`` mask to ``target_shape``."""
    ndim = len(target_shape)
    if mask_shape == target_shape:
        return mask_shape

    if len(mask_shape) == 1:
        hq = mask_shape[0]
        if ndim == 0:
            raise ValueError(f"Cannot apply 1D head_exempt_mask {mask_shape} to scalar target")
        if head_axis is not None:
            ax = head_axis + ndim if head_axis < 0 else head_axis
            if ax < 0 or ax >= ndim or target_shape[ax] != hq:
                raise ValueError(
                    f"head_exempt_mask length {hq} does not match target_shape[{head_axis}] "
                    f"(target_shape={target_shape})"
                )
            bshape = [1] * ndim
            bshape[ax] = hq
            return tuple(bshape)

        # Unambiguous auto-detection matching standard [B, H_q, Q], [H_q, Q], [B, Q, H_q], [H_q]
        if ndim == 1:
            candidates = (0,)
        elif ndim == 2:
            candidates = (0, 1)
        elif ndim == 3:
            candidates = (1, 2, 0)
        else:
            candidates = (1, ndim - 2, ndim - 1, 2, 0)

        seen: set[int] = set()
        for ax in candidates:
            if 0 <= ax < ndim and ax not in seen:
                seen.add(ax)
                if target_shape[ax] == hq:
                    bshape = [1] * ndim
                    bshape[ax] = hq
                    return tuple(bshape)
        raise ValueError(
            f"Cannot align 1D head_exempt_mask of shape {mask_shape} with target shape {target_shape}; "
            f"specify head_axis explicitly if needed"
        )

    if len(mask_shape) == 2:
        n_layers, hq = mask_shape
        if ndim >= 2 and target_shape[0] == n_layers and target_shape[1] == hq:
            return (n_layers, hq) + (1,) * (ndim - 2)
        if ndim >= 3 and target_shape[0] == n_layers and target_shape[2] == hq:
            return (n_layers, 1, hq) + (1,) * (ndim - 3)
        raise ValueError(
            f"Cannot align 2D [L, H_q] head_exempt_mask of shape {mask_shape} with target shape {target_shape}; "
            f"pass layer_idx=<int> to select a layer row or pass [L, H_q, ...] inputs"
        )

    raise ValueError(
        f"head_exempt_mask must be 1D [H_q], 2D [L, H_q], or match target shape {target_shape}; "
        f"got {mask_shape}"
    )


def _align_head_exempt_mask_numpy(
    head_exempt_mask: Any,
    target_shape: tuple[int, ...],
    np_mod: Any,
    *,
    layer_idx: Optional[int] = None,
    head_axis: Optional[int] = None,
    trailing_singleton: bool = False,
) -> Any:
    """Return a boolean NumPy array broadcastable to ``target_shape`` (plus optional trailing ``1``)."""
    if _is_torch_tensor(head_exempt_mask):
        m = np_mod.asarray(head_exempt_mask.detach().to(device="cpu").bool().numpy(), dtype=bool)
    else:
        m = np_mod.asarray(head_exempt_mask, dtype=bool)
    if m.ndim == 0:
        out = np_mod.broadcast_to(m, target_shape)
        return out[..., None] if trailing_singleton else out
    if m.ndim == 2 and layer_idx is not None:
        idx = int(layer_idx)
        if idx < 0 or idx >= m.shape[0]:
            raise IndexError(f"layer_idx={idx} out of range for head_exempt_mask with L={m.shape[0]}")
        m = m[idx]
    bshape = _resolve_head_exempt_broadcast_shape(tuple(m.shape), target_shape, head_axis=head_axis)
    out = m.reshape(bshape)
    return out[..., None] if trailing_singleton else out


def _align_head_exempt_mask_torch(
    head_exempt_mask: Any,
    target_shape: tuple[int, ...],
    device: Any,
    *,
    layer_idx: Optional[int] = None,
    head_axis: Optional[int] = None,
    trailing_singleton: bool = False,
) -> Any:
    """Return a boolean PyTorch tensor broadcastable to ``target_shape`` (plus optional trailing ``1``)."""
    torch = _get_torch()
    if _is_torch_tensor(head_exempt_mask):
        m = head_exempt_mask.to(device=device, dtype=torch.bool)
    else:
        m = torch.as_tensor(head_exempt_mask, device=device, dtype=torch.bool)
    if m.ndim == 0:
        out = m.expand(target_shape)
        return out.unsqueeze(-1) if trailing_singleton else out
    if m.ndim == 2 and layer_idx is not None:
        idx = int(layer_idx)
        if idx < 0 or idx >= int(m.shape[0]):
            raise IndexError(f"layer_idx={idx} out of range for head_exempt_mask with L={int(m.shape[0])}")
        m = m[idx]
    bshape = _resolve_head_exempt_broadcast_shape(tuple(m.shape), target_shape, head_axis=head_axis)
    out = m.reshape(bshape)
    return out.unsqueeze(-1) if trailing_singleton else out


def _compute_boost_scalar(
    p_k: float,
    s_pie: float,
    *,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    mode: str,
    exempt: bool,
    eps: float,
) -> float:
    if exempt or psi <= 0.0:
        return 1.0
    p_c = max(s_pie - p_k, 0.0)
    if p_k <= eps or p_c <= eps:
        return 1.0
    if mode == "gated_autoboost":
        b_unclamped = psi / (p_k + dlt)
        b_soft = max(s_pie - eps_c, p_k) / (p_k + dlt)
        b_hi = max(min(cap, b_soft), 1.0)
        b_raw = min(max(b_unclamped, 1.0), b_hi)
        denom_gate = p_k + tau
        gate = (p_k / denom_gate) if denom_gate > 0.0 else 0.0
        return 1.0 + (b_raw - 1.0) * gate
    if mode == "ratio_clip":
        b_unclamped = psi / (p_k + dlt)
        b_soft = max(max(s_pie - eps_c, p_k) / (p_k + dlt), 1.0)
        return min(max(b_unclamped, 1.0), b_soft)
    if mode == "exact_target":
        if psi <= p_k:
            return 1.0
        psi_hi = max(s_pie - eps_c, p_k)
        psi_star = min(max(psi, p_k), psi_hi)
        rem_c = max(s_pie - psi_star, eps)
        b_exact = (psi_star * p_c) / max(rem_c * p_k, eps)
        return max(b_exact, 1.0)
    raise ValueError(f"compute_relevance_gated_boost does not support mode={mode!r}")


def _compute_boost_numpy(
    p_k: Any,
    s_pie: Any,
    *,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    mode: str,
    head_exempt_mask: Optional[Any],
    layer_idx: Optional[int],
    head_axis: Optional[int],
    eps: float,
    np_mod: Any,
) -> Any:
    pk_raw = np_mod.asarray(p_k)
    s_raw = np_mod.asarray(s_pie)
    out_dtype = (
        np_mod.float64
        if (pk_raw.dtype == np_mod.float64 or s_raw.dtype == np_mod.float64)
        else np_mod.float32
    )
    pk, s_arr = np_mod.broadcast_arrays(pk_raw.astype(out_dtype, copy=False), s_raw.astype(out_dtype, copy=False))
    ones = np_mod.ones(pk.shape, dtype=out_dtype)

    if psi <= 0.0:
        return ones

    p_c = np_mod.maximum(s_arr - pk, out_dtype(0.0))
    active = (pk > out_dtype(eps)) & (p_c > out_dtype(eps))

    with np_mod.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if mode == "gated_autoboost":
            b_unclamped = out_dtype(psi) / (pk + out_dtype(dlt))
            b_soft = np_mod.maximum(s_arr - out_dtype(eps_c), pk) / (pk + out_dtype(dlt))
            b_hi = np_mod.maximum(np_mod.minimum(out_dtype(cap), b_soft), out_dtype(1.0))
            b_raw = np_mod.minimum(np_mod.maximum(b_unclamped, out_dtype(1.0)), b_hi)
            gate_denom = pk + out_dtype(tau)
            gate = np_mod.where(gate_denom > 0, pk / np_mod.where(gate_denom > 0, gate_denom, out_dtype(1.0)), out_dtype(0.0))
            b_dyn = out_dtype(1.0) + (b_raw - out_dtype(1.0)) * gate
            b_eff = np_mod.where(active, b_dyn, ones)
        elif mode == "ratio_clip":
            b_unclamped = out_dtype(psi) / (pk + out_dtype(dlt))
            b_soft = np_mod.maximum(np_mod.maximum(s_arr - out_dtype(eps_c), pk) / (pk + out_dtype(dlt)), out_dtype(1.0))
            b_dyn = np_mod.minimum(np_mod.maximum(b_unclamped, out_dtype(1.0)), b_soft)
            b_eff = np_mod.where(active, b_dyn, ones)
        elif mode == "exact_target":
            psi_hi = np_mod.maximum(s_arr - out_dtype(eps_c), pk)
            psi_star = np_mod.minimum(np_mod.maximum(out_dtype(psi), pk), psi_hi)
            rem_c = np_mod.maximum(s_arr - psi_star, out_dtype(eps))
            b_exact = np_mod.maximum((psi_star * p_c) / np_mod.maximum(rem_c * pk, out_dtype(eps)), out_dtype(1.0))
            b_eff = np_mod.where(active & (out_dtype(psi) > pk), b_exact, ones)
        else:
            raise ValueError(f"compute_relevance_gated_boost does not support mode={mode!r}")

    if head_exempt_mask is not None:
        hm = _align_head_exempt_mask_numpy(
            head_exempt_mask,
            tuple(b_eff.shape),
            np_mod,
            layer_idx=layer_idx,
            head_axis=head_axis,
            trailing_singleton=False,
        )
        b_eff = np_mod.where(hm, ones, b_eff)
    return b_eff.astype(out_dtype, copy=False)


def _compute_boost_torch(
    p_k: Any,
    s_pie: Any,
    *,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    mode: str,
    head_exempt_mask: Optional[Any],
    layer_idx: Optional[int],
    head_axis: Optional[int],
    eps: float,
) -> Any:
    torch = _get_torch()
    ref = p_k if _is_torch_tensor(p_k) else s_pie
    device = ref.device
    compute_dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
    pk_t = p_k.to(device=device, dtype=compute_dtype) if _is_torch_tensor(p_k) else torch.as_tensor(p_k, device=device, dtype=compute_dtype)
    s_t = s_pie.to(device=device, dtype=compute_dtype) if _is_torch_tensor(s_pie) else torch.as_tensor(s_pie, device=device, dtype=compute_dtype)
    pk, s_arr = torch.broadcast_tensors(pk_t, s_t)
    ones = torch.ones_like(pk)

    if psi <= 0.0:
        return ones

    p_c = torch.clamp(s_arr - pk, min=0.0)
    active = (pk > eps) & (p_c > eps)

    if mode == "gated_autoboost":
        b_unclamped = float(psi) / (pk + float(dlt))
        b_soft = torch.maximum(s_arr - float(eps_c), pk) / (pk + float(dlt))
        b_hi = torch.clamp(torch.minimum(torch.full_like(pk, float(cap)), b_soft), min=1.0)
        b_raw = torch.minimum(torch.clamp(b_unclamped, min=1.0), b_hi)
        gate_denom = pk + float(tau)
        gate = torch.where(gate_denom > 0.0, pk / torch.where(gate_denom > 0.0, gate_denom, ones), torch.zeros_like(pk))
        b_dyn = 1.0 + (b_raw - 1.0) * gate
        b_eff = torch.where(active, b_dyn, ones)
    elif mode == "ratio_clip":
        b_unclamped = float(psi) / (pk + float(dlt))
        b_soft = torch.clamp(torch.maximum(s_arr - float(eps_c), pk) / (pk + float(dlt)), min=1.0)
        b_dyn = torch.minimum(torch.clamp(b_unclamped, min=1.0), b_soft)
        b_eff = torch.where(active, b_dyn, ones)
    elif mode == "exact_target":
        psi_hi = torch.maximum(s_arr - float(eps_c), pk)
        psi_star = torch.minimum(torch.maximum(torch.full_like(pk, float(psi)), pk), psi_hi)
        rem_c = torch.clamp(s_arr - psi_star, min=eps)
        b_exact = torch.clamp((psi_star * p_c) / torch.clamp(rem_c * pk, min=eps), min=1.0)
        b_eff = torch.where(active & (float(psi) > pk), b_exact, ones)
    else:
        raise ValueError(f"compute_relevance_gated_boost does not support mode={mode!r}")

    if head_exempt_mask is not None:
        hm = _align_head_exempt_mask_torch(
            head_exempt_mask,
            tuple(b_eff.shape),
            device,
            layer_idx=layer_idx,
            head_axis=head_axis,
            trailing_singleton=False,
        )
        b_eff = torch.where(hm, ones, b_eff)
    return b_eff


def compute_relevance_gated_boost(
    p_k: Any,
    s_pie: Any,
    *,
    psi_target: float = DEFAULT_AUTOBOOST_PSI_TARGET,
    eps_carry: float = DEFAULT_AUTOBOOST_EPS_CARRY,
    tau_gate: float = DEFAULT_AUTOBOOST_TAU_GATE,
    b_cap: float = DEFAULT_AUTOBOOST_B_CAP,
    delta: float = DEFAULT_AUTOBOOST_DELTA,
    mode: str = DEFAULT_AUTOBOOST_MODE,
    head_exempt_mask: Optional[Any] = None,
    layer_idx: Optional[int] = None,
    head_axis: Optional[int] = None,
    eps: float = 1e-12,
) -> Any:
    """Compute A9 relevance-gated soft-clamped dynamic anchor boost ``b_eff`` from free LSE stats.

    Uses the already-free 3-way FlashDecoding probabilities ``p_K = exp(lse_K - lse_tot)``
    and mounted pie ``S = p_K + p_C``:

    .. math::

        b_{\\text{raw}} = \\mathrm{clip}\\!\\left(
            \\frac{\\psi_{\\text{target}}}{p_K + \\delta},\\;
            1.0,\\;
            \\min\\!\\left(b_{\\text{cap}},\\; \\frac{\\max(S - \\epsilon, p_K)}{p_K + \\delta}\\right)
        \\right), \\qquad
        b_{\\text{eff}} = 1.0 + (b_{\\text{raw}} - 1.0) \\cdot \\frac{p_K}{p_K + \\tau}

    Properties verified by Wave 5 A9 (Table 38):
      * Eliminates naive ``psi / p_K`` inverted query selectivity on Carried-Brick
        queries (when ``p_K = 0.002``, ``b_eff`` stays tightly near ``1.0`` instead
        of exploding to ``~400x``).
      * Soft-clamp floor ``eps_carry`` guarantees ``p'_C >= min(p_C, eps_carry)``
        strictly, curing static ``b=20`` clamping KL by ``-80.9%``.
      * Exact ``1.0`` bypass at ``psi_target <= 0``, ``p_K <= eps``, ``p_C <= eps``,
        or on Bayram-exempt query heads (``head_exempt_mask == True``).

    Zero eager PyTorch import: dispatches to PyTorch only if given a Torch tensor,
    otherwise uses NumPy (or pure Python for scalar inputs).
    """
    m = validate_keystone_mode(mode)
    if m == "static":
        raise ValueError("compute_relevance_gated_boost requires a dynamic mode ('gated_autoboost', 'ratio_clip', or 'exact_target')")
    psi, eps_c, tau, cap, dlt = validate_autoboost_params(
        psi_target=psi_target,
        eps_carry=eps_carry,
        tau_gate=tau_gate,
        b_cap=b_cap,
        delta=delta,
    )

    if _is_torch_tensor(p_k) or _is_torch_tensor(s_pie) or _is_torch_tensor(head_exempt_mask):
        return _compute_boost_torch(
            p_k,
            s_pie,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            mode=m,
            head_exempt_mask=head_exempt_mask,
            layer_idx=layer_idx,
            head_axis=head_axis,
            eps=eps,
        )

    is_scalar_inputs = (
        isinstance(p_k, (int, float))
        and not isinstance(p_k, bool)
        and isinstance(s_pie, (int, float))
        and not isinstance(s_pie, bool)
        and (head_exempt_mask is None or isinstance(head_exempt_mask, bool))
    )
    if is_scalar_inputs:
        return _compute_boost_scalar(
            float(p_k),
            float(s_pie),
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            mode=m,
            exempt=bool(head_exempt_mask) if head_exempt_mask is not None else False,
            eps=eps,
        )

    np_mod = _get_numpy()
    if np_mod is not None:
        return _compute_boost_numpy(
            p_k,
            s_pie,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            mode=m,
            head_exempt_mask=head_exempt_mask,
            layer_idx=layer_idx,
            head_axis=head_axis,
            eps=eps,
            np_mod=np_mod,
        )

    # Pure-stdlib 1D list fallback when NumPy is absent
    pk_list = [float(v) for v in p_k] if isinstance(p_k, (list, tuple)) else [float(p_k)]
    s_list = [float(v) for v in s_pie] if isinstance(s_pie, (list, tuple)) else [float(s_pie)]
    if len(pk_list) == 1 and len(s_list) > 1:
        pk_list = pk_list * len(s_list)
    elif len(s_list) == 1 and len(pk_list) > 1:
        s_list = s_list * len(pk_list)
    if len(pk_list) != len(s_list):
        raise ValueError(f"p_k length {len(pk_list)} != s_pie length {len(s_list)}")
    if head_exempt_mask is None:
        ex_list = [False] * len(pk_list)
    elif isinstance(head_exempt_mask, bool):
        ex_list = [head_exempt_mask] * len(pk_list)
    else:
        raw_ex = list(head_exempt_mask)
        if raw_ex and isinstance(raw_ex[0], (list, tuple)):
            if layer_idx is None:
                raise ValueError("2D head_exempt_mask requires layer_idx in pure-Python fallback")
            raw_ex = list(raw_ex[int(layer_idx)])
        if len(raw_ex) != len(pk_list):
            raise ValueError(f"head_exempt_mask length {len(raw_ex)} != length {len(pk_list)}")
        ex_list = [bool(v) for v in raw_ex]
    return [
        _compute_boost_scalar(
            pk_i,
            s_i,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            mode=m,
            exempt=ex_i,
            eps=eps,
        )
        for pk_i, s_i, ex_i in zip(pk_list, s_list, ex_list)
    ]


def _autoboost_3way_torch(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    *,
    mode: str,
    balance: float,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    v_scale_k: float,
    head_exempt_mask: Optional[Any],
    layer_idx: Optional[int],
    head_axis: Optional[int],
    eps: float,
    return_stats: bool,
) -> Any:
    torch = _get_torch()
    ref_o = o_k if _is_torch_tensor(o_k) else (o_c if _is_torch_tensor(o_c) else o_r)
    out_dtype = ref_o.dtype
    device = ref_o.device
    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    ok = o_k.to(device=device, dtype=compute_dtype) if _is_torch_tensor(o_k) else torch.as_tensor(o_k, device=device, dtype=compute_dtype)
    oc = o_c.to(device=device, dtype=compute_dtype) if _is_torch_tensor(o_c) else torch.as_tensor(o_c, device=device, dtype=compute_dtype)
    or_ = o_r.to(device=device, dtype=compute_dtype) if _is_torch_tensor(o_r) else torch.as_tensor(o_r, device=device, dtype=compute_dtype)
    if ok.shape != oc.shape or ok.shape != or_.shape:
        raise ValueError(
            f"o_k, o_c, o_r shapes must match, got {tuple(ok.shape)}, {tuple(oc.shape)}, {tuple(or_.shape)}"
        )

    lk, unsq_k = _align_lse_torch(lse_k, ok, compute_dtype)
    lc, _ = _align_lse_torch(lse_c, ok, compute_dtype)
    lr, _ = _align_lse_torch(lse_r, ok, compute_dtype)

    m = torch.maximum(torch.maximum(lk, lc), lr)
    all_neg_inf = torch.isinf(m) & (m < 0)
    m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)

    z_k = torch.exp(lk - m_safe)
    z_c = torch.exp(lc - m_safe)
    z_r = torch.exp(lr - m_safe)
    z_tot = z_k + z_c + z_r
    z_tot_safe = torch.where(z_tot > 0, z_tot, torch.ones_like(z_tot))

    zeros_o = torch.zeros_like(ok)
    ones_lse = torch.ones_like(z_k)
    zeros_lse = torch.zeros_like(z_k)

    p_k = torch.where(z_tot > 0, z_k / z_tot_safe, zeros_lse)
    p_c = torch.where(z_tot > 0, z_c / z_tot_safe, zeros_lse)
    p_r = torch.where(z_tot > 0, z_r / z_tot_safe, zeros_lse)
    pie_s = p_k + p_c

    is_identity_bypass = (v_scale_k == 1.0) and (
        (mode == "static" and balance == 1.0) or (mode != "static" and psi <= 0.0)
    )
    if is_identity_bypass:
        term_k = torch.where(z_k > 0, z_k * ok, zeros_o)
        term_c = torch.where(z_c > 0, z_c * oc, zeros_o)
        term_r = torch.where(z_r > 0, z_r * or_, zeros_o)
        o_comb = torch.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
        out = o_comb.to(dtype=out_dtype)
        if not return_stats:
            return out
        b_eff = ones_lse
        v_k_eff = ones_lse
        alpha_k = ones_lse
        alpha_c = ones_lse
    else:
        lse_logical_shape = tuple(lk.shape[:-1]) if unsq_k else tuple(lk.shape)
        hm_aligned = (
            _align_head_exempt_mask_torch(
                head_exempt_mask,
                lse_logical_shape,
                device,
                layer_idx=layer_idx,
                head_axis=head_axis,
                trailing_singleton=unsq_k,
            )
            if head_exempt_mask is not None
            else None
        )

        if mode == "static":
            b_eff = torch.full_like(p_k, float(balance))
        else:
            b_eff = _compute_boost_torch(
                p_k,
                pie_s,
                psi=psi,
                eps_c=eps_c,
                tau=tau,
                cap=cap,
                dlt=dlt,
                mode=mode,
                head_exempt_mask=None,
                layer_idx=None,
                head_axis=None,
                eps=eps,
            )
        v_k_eff = torch.full_like(p_k, float(v_scale_k))
        if hm_aligned is not None:
            b_eff = torch.where(hm_aligned, ones_lse, b_eff)
            v_k_eff = torch.where(hm_aligned, ones_lse, v_k_eff)

        is_b1 = b_eff == 1.0
        s_num = z_k + z_c
        denom = b_eff * z_k + z_c
        active_rw = (denom > 0) & (~is_b1)
        denom_safe = torch.where(active_rw, denom, ones_lse)
        alpha_k = torch.where(active_rw, (b_eff * s_num) / denom_safe, ones_lse)
        alpha_c = torch.where(active_rw, s_num / denom_safe, ones_lse)

        # Bit-exact vanilla path on heads where b_eff == 1.0 and v_k_eff == 1.0 (0.0 ULP drift!)
        w_k = torch.where(active_rw, alpha_k * z_k, z_k)
        w_c = torch.where(active_rw, alpha_c * z_c, z_c)
        w_k_v = torch.where(v_k_eff != 1.0, w_k * v_k_eff, w_k)

        term_k = torch.where(z_k > 0, w_k_v * ok, zeros_o)
        term_c = torch.where(z_c > 0, w_c * oc, zeros_o)
        term_r = torch.where(z_r > 0, z_r * or_, zeros_o)
        o_comb = torch.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
        out = o_comb.to(dtype=out_dtype)
        if not return_stats:
            return out

    neg_inf = torch.full_like(m, float("-inf"))
    lse_total = torch.where(z_tot > 0, m_safe + torch.log(z_tot_safe), neg_inf)
    p_k_p = alpha_k * p_k
    p_c_p = alpha_c * p_c
    pie_s_p = p_k_p + p_c_p
    floor_target = torch.minimum(p_c, torch.full_like(p_c, float(eps_c)))
    clamp_viol = torch.clamp(floor_target - p_c_p, min=0.0)
    stats = {
        "mode": mode,
        "balance": float(balance),
        "psi_target": float(psi),
        "eps_carry": float(eps_c),
        "tau_gate": float(tau),
        "b_cap": float(cap),
        "v_scale_k": float(v_scale_k),
        "b_eff": _restore_lse_shape_torch(b_eff, unsq_k),
        "v_k_eff": _restore_lse_shape_torch(v_k_eff, unsq_k),
        "lse_total": _restore_lse_shape_torch(lse_total, unsq_k),
        "alpha_k": _restore_lse_shape_torch(alpha_k, unsq_k),
        "alpha_c": _restore_lse_shape_torch(alpha_c, unsq_k),
        "p_k": _restore_lse_shape_torch(p_k, unsq_k),
        "p_c": _restore_lse_shape_torch(p_c, unsq_k),
        "p_r": _restore_lse_shape_torch(p_r, unsq_k),
        "p_k_prime": _restore_lse_shape_torch(p_k_p, unsq_k),
        "p_c_prime": _restore_lse_shape_torch(p_c_p, unsq_k),
        "p_r_prime": _restore_lse_shape_torch(p_r, unsq_k),
        "pie_S": _restore_lse_shape_torch(pie_s, unsq_k),
        "pie_S_prime": _restore_lse_shape_torch(pie_s_p, unsq_k),
        "max_pie_err": float((pie_s_p - pie_s).abs().max().item()) if pie_s.numel() > 0 else 0.0,
        "max_clamp_floor_violation": float(clamp_viol.max().item()) if clamp_viol.numel() > 0 else 0.0,
    }
    return out, stats


def _autoboost_3way_numpy(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    *,
    mode: str,
    balance: float,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    v_scale_k: float,
    head_exempt_mask: Optional[Any],
    layer_idx: Optional[int],
    head_axis: Optional[int],
    eps: float,
    return_stats: bool,
    np_mod: Any,
) -> Any:
    raw_ok = np_mod.asarray(o_k)
    out_dtype = raw_ok.dtype if np_mod.issubdtype(raw_ok.dtype, np_mod.floating) else np_mod.float32
    compute_dtype = np_mod.float64 if out_dtype == np_mod.float64 else np_mod.float32

    ok = raw_ok.astype(compute_dtype, copy=False)
    oc = np_mod.asarray(o_c, dtype=compute_dtype)
    or_ = np_mod.asarray(o_r, dtype=compute_dtype)
    if ok.shape != oc.shape or ok.shape != or_.shape:
        raise ValueError(f"o_k, o_c, o_r shapes must match, got {ok.shape}, {oc.shape}, {or_.shape}")

    lk, unsq_k = _align_lse_numpy(lse_k, ok, compute_dtype, np_mod)
    lc, _ = _align_lse_numpy(lse_c, ok, compute_dtype, np_mod)
    lr, _ = _align_lse_numpy(lse_r, ok, compute_dtype, np_mod)

    m = np_mod.maximum(np_mod.maximum(lk, lc), lr)
    all_neg_inf = np_mod.isinf(m) & (m < 0)
    m_safe = np_mod.where(all_neg_inf, compute_dtype(0.0), m)

    z_k = np_mod.exp(lk - m_safe)
    z_c = np_mod.exp(lc - m_safe)
    z_r = np_mod.exp(lr - m_safe)
    z_tot = z_k + z_c + z_r
    z_tot_safe = np_mod.where(z_tot > 0, z_tot, compute_dtype(1.0))

    zeros_o = np_mod.zeros_like(ok)
    ones_lse = np_mod.ones_like(z_k)

    is_identity_bypass = (v_scale_k == 1.0) and (
        (mode == "static" and balance == 1.0) or (mode != "static" and psi <= 0.0)
    )

    with np_mod.errstate(invalid="ignore", divide="ignore", over="ignore"):
        p_k = np_mod.where(z_tot > 0, z_k / z_tot_safe, compute_dtype(0.0))
        p_c = np_mod.where(z_tot > 0, z_c / z_tot_safe, compute_dtype(0.0))
        p_r = np_mod.where(z_tot > 0, z_r / z_tot_safe, compute_dtype(0.0))
        pie_s = p_k + p_c

        if is_identity_bypass:
            term_k = np_mod.where(z_k > 0, z_k * ok, zeros_o)
            term_c = np_mod.where(z_c > 0, z_c * oc, zeros_o)
            term_r = np_mod.where(z_r > 0, z_r * or_, zeros_o)
            o_comb = np_mod.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
            out = o_comb.astype(out_dtype, copy=False)
            if not return_stats:
                return out
            b_eff = ones_lse
            v_k_eff = ones_lse
            alpha_k = ones_lse
            alpha_c = ones_lse
        else:
            lse_logical_shape = tuple(lk.shape[:-1]) if unsq_k else tuple(lk.shape)
            hm_aligned = (
                _align_head_exempt_mask_numpy(
                    head_exempt_mask,
                    lse_logical_shape,
                    np_mod,
                    layer_idx=layer_idx,
                    head_axis=head_axis,
                    trailing_singleton=unsq_k,
                )
                if head_exempt_mask is not None
                else None
            )

            if mode == "static":
                b_eff = np_mod.full(p_k.shape, compute_dtype(balance), dtype=compute_dtype)
            else:
                b_eff = _compute_boost_numpy(
                    p_k,
                    pie_s,
                    psi=psi,
                    eps_c=eps_c,
                    tau=tau,
                    cap=cap,
                    dlt=dlt,
                    mode=mode,
                    head_exempt_mask=None,
                    layer_idx=None,
                    head_axis=None,
                    eps=eps,
                    np_mod=np_mod,
                ).astype(compute_dtype, copy=False)

            v_k_eff = np_mod.full(p_k.shape, compute_dtype(v_scale_k), dtype=compute_dtype)
            if hm_aligned is not None:
                b_eff = np_mod.where(hm_aligned, ones_lse, b_eff)
                v_k_eff = np_mod.where(hm_aligned, ones_lse, v_k_eff)

            is_b1 = b_eff == compute_dtype(1.0)
            s_num = z_k + z_c
            denom = b_eff * z_k + z_c
            active_rw = (denom > 0) & (~is_b1)
            denom_safe = np_mod.where(active_rw, denom, compute_dtype(1.0))
            alpha_k = np_mod.where(active_rw, (b_eff * s_num) / denom_safe, compute_dtype(1.0))
            alpha_c = np_mod.where(active_rw, s_num / denom_safe, compute_dtype(1.0))

            # Bit-exact vanilla path on heads where b_eff == 1.0 and v_k_eff == 1.0 (0.0 ULP drift!)
            w_k = np_mod.where(active_rw, alpha_k * z_k, z_k)
            w_c = np_mod.where(active_rw, alpha_c * z_c, z_c)
            w_k_v = np_mod.where(v_k_eff != compute_dtype(1.0), w_k * v_k_eff, w_k)

            term_k = np_mod.where(z_k > 0, w_k_v * ok, zeros_o)
            term_c = np_mod.where(z_c > 0, w_c * oc, zeros_o)
            term_r = np_mod.where(z_r > 0, z_r * or_, zeros_o)
            o_comb = np_mod.where(z_tot > 0, (term_k + term_c + term_r) / z_tot_safe, zeros_o)
            out = o_comb.astype(out_dtype, copy=False)
            if not return_stats:
                return out

        lse_total = np_mod.where(z_tot > 0, m_safe + np_mod.log(z_tot_safe), compute_dtype(-np_mod.inf))
        p_k_p = alpha_k * p_k
        p_c_p = alpha_c * p_c
        pie_s_p = p_k_p + p_c_p
        floor_target = np_mod.minimum(p_c, compute_dtype(eps_c))
        clamp_viol = np_mod.maximum(floor_target - p_c_p, compute_dtype(0.0))

    stats = {
        "mode": mode,
        "balance": float(balance),
        "psi_target": float(psi),
        "eps_carry": float(eps_c),
        "tau_gate": float(tau),
        "b_cap": float(cap),
        "v_scale_k": float(v_scale_k),
        "b_eff": _restore_lse_shape_numpy(b_eff, unsq_k),
        "v_k_eff": _restore_lse_shape_numpy(v_k_eff, unsq_k),
        "lse_total": _restore_lse_shape_numpy(lse_total, unsq_k),
        "alpha_k": _restore_lse_shape_numpy(alpha_k, unsq_k),
        "alpha_c": _restore_lse_shape_numpy(alpha_c, unsq_k),
        "p_k": _restore_lse_shape_numpy(p_k, unsq_k),
        "p_c": _restore_lse_shape_numpy(p_c, unsq_k),
        "p_r": _restore_lse_shape_numpy(p_r, unsq_k),
        "p_k_prime": _restore_lse_shape_numpy(p_k_p, unsq_k),
        "p_c_prime": _restore_lse_shape_numpy(p_c_p, unsq_k),
        "p_r_prime": _restore_lse_shape_numpy(p_r, unsq_k),
        "pie_S": _restore_lse_shape_numpy(pie_s, unsq_k),
        "pie_S_prime": _restore_lse_shape_numpy(pie_s_p, unsq_k),
        "max_pie_err": float(np_mod.max(np_mod.abs(pie_s_p - pie_s))) if pie_s.size > 0 else 0.0,
        "max_clamp_floor_violation": float(np_mod.max(clamp_viol)) if clamp_viol.size > 0 else 0.0,
    }
    return out, stats


def _autoboost_3way_pure_python(
    o_k: Sequence[float] | float,
    lse_k: float,
    o_c: Sequence[float] | float,
    lse_c: float,
    o_r: Sequence[float] | float,
    lse_r: float,
    *,
    mode: str,
    balance: float,
    psi: float,
    eps_c: float,
    tau: float,
    cap: float,
    dlt: float,
    v_scale_k: float,
    head_exempt: bool,
    eps: float,
    return_stats: bool,
) -> Any:
    """Pure-stdlib fallback for 1D vector or scalar inputs when NumPy is absent."""
    scalar_mode = not isinstance(o_k, (list, tuple))
    vk = [float(o_k)] if scalar_mode else [float(v) for v in o_k]
    vc = [float(o_c)] if scalar_mode else [float(v) for v in o_c]
    vr = [float(o_r)] if scalar_mode else [float(v) for v in o_r]
    if len(vk) != len(vc) or len(vk) != len(vr):
        raise ValueError(f"Vector lengths must match, got {len(vk)}, {len(vc)}, {len(vr)}")

    lk, lc, lr = float(lse_k), float(lse_c), float(lse_r)
    m = max(lk, lc, lr)
    if math.isinf(m) and m < 0:
        out_vec = [0.0] * len(vk)
        out_val: Any = out_vec[0] if scalar_mode else out_vec
        if not return_stats:
            return out_val
        return out_val, {
            "mode": mode,
            "balance": float(balance),
            "psi_target": float(psi),
            "eps_carry": float(eps_c),
            "tau_gate": float(tau),
            "b_cap": float(cap),
            "v_scale_k": float(v_scale_k),
            "b_eff": 1.0,
            "v_k_eff": 1.0,
            "lse_total": float("-inf"),
            "alpha_k": 1.0,
            "alpha_c": 1.0,
            "p_k": 0.0,
            "p_c": 0.0,
            "p_r": 0.0,
            "p_k_prime": 0.0,
            "p_c_prime": 0.0,
            "p_r_prime": 0.0,
            "pie_S": 0.0,
            "pie_S_prime": 0.0,
            "max_pie_err": 0.0,
            "max_clamp_floor_violation": 0.0,
        }

    z_k = math.exp(lk - m)
    z_c = math.exp(lc - m)
    z_r = math.exp(lr - m)
    z_tot = z_k + z_c + z_r
    p_k = z_k / z_tot
    p_c = z_c / z_tot
    p_r = z_r / z_tot
    pie_s = p_k + p_c

    if mode == "static":
        b_eff = 1.0 if head_exempt else balance
    else:
        b_eff = _compute_boost_scalar(
            p_k,
            pie_s,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            mode=mode,
            exempt=head_exempt,
            eps=eps,
        )
    v_k_eff = 1.0 if head_exempt else v_scale_k

    if b_eff == 1.0:
        alpha_k = 1.0
        alpha_c = 1.0
        wk = z_k
        wc = z_c
    else:
        s_num = z_k + z_c
        denom = b_eff * z_k + z_c
        if denom > 0.0:
            alpha_k = (b_eff * s_num) / denom
            alpha_c = s_num / denom
            wk = alpha_k * z_k
            wc = alpha_c * z_c
        else:
            alpha_k = 1.0
            alpha_c = 1.0
            wk = z_k
            wc = z_c

    wk_v = (wk * v_k_eff) if v_k_eff != 1.0 else wk
    out_vec = [
        ((wk_v * vk[i] if z_k > 0.0 else 0.0) + (wc * vc[i] if z_c > 0.0 else 0.0) + (z_r * vr[i] if z_r > 0.0 else 0.0))
        / z_tot
        for i in range(len(vk))
    ]
    out_val = out_vec[0] if scalar_mode else out_vec
    if not return_stats:
        return out_val

    p_k_p = alpha_k * p_k
    p_c_p = alpha_c * p_c
    pie_s_p = p_k_p + p_c_p
    clamp_viol = max(min(p_c, eps_c) - p_c_p, 0.0)
    return out_val, {
        "mode": mode,
        "balance": float(balance),
        "psi_target": float(psi),
        "eps_carry": float(eps_c),
        "tau_gate": float(tau),
        "b_cap": float(cap),
        "v_scale_k": float(v_scale_k),
        "b_eff": b_eff,
        "v_k_eff": v_k_eff,
        "lse_total": m + math.log(z_tot),
        "alpha_k": alpha_k,
        "alpha_c": alpha_c,
        "p_k": p_k,
        "p_c": p_c,
        "p_r": p_r,
        "p_k_prime": p_k_p,
        "p_c_prime": p_c_p,
        "p_r_prime": p_r,
        "pie_S": pie_s,
        "pie_S_prime": pie_s_p,
        "max_pie_err": abs(pie_s_p - pie_s),
        "max_clamp_floor_violation": clamp_viol,
    }


def keystone_flash_3way_autoboost(
    o_k: Any,
    lse_k: Any,
    o_c: Any,
    lse_c: Any,
    o_r: Any,
    lse_r: Any,
    *,
    mode: str = DEFAULT_AUTOBOOST_MODE,
    balance: float = DEFAULT_KEYSTONE_BALANCE,
    psi_target: float = DEFAULT_AUTOBOOST_PSI_TARGET,
    eps_carry: float = DEFAULT_AUTOBOOST_EPS_CARRY,
    tau_gate: float = DEFAULT_AUTOBOOST_TAU_GATE,
    b_cap: float = DEFAULT_AUTOBOOST_B_CAP,
    delta: float = DEFAULT_AUTOBOOST_DELTA,
    head_exempt_mask: Optional[Any] = None,
    layer_idx: Optional[int] = None,
    head_axis: Optional[int] = None,
    v_scale_k: float = DEFAULT_PRISM_V_SCALE_K,
    eps: float = 1e-12,
    return_stats: bool = False,
) -> Any:
    """Exact O(N) 3-way FlashDecoding reduction with A9 Relevance-Gated ``Keystone-AutoBoost``,
    Bayram per-query-head exclusion (``head_exempt_mask``), and ``PRISM-Delta`` V-only anchor
    steering (``v_scale_k``).

    Defaults match Wave 5 A9 Table 38 verified production parameters:
      * ``mode = "gated_autoboost"``
      * ``psi_target = 0.80, eps_carry = 0.05, tau_gate = 0.05, b_cap = 5.0``
      * ``v_scale_k = 1.0`` (set ``> 1.0``, e.g. ``2.5`` with ``psi_target=0.0`` or
        ``mode="static", balance=1.0``, for pure V-only ``PRISM-Delta`` steering).

    Invariants guaranteed:
      1. Exact ``0.0`` diff bypass when ``psi_target <= 0`` (or ``mode="static", balance=1.0``)
         with ``v_scale_k == 1.0``.
      2. Strict pie invariance ``|p'_K + p'_C - S| <= 1e-6`` and untouched ``p'_R == p_R``.
      3. Strict carried-context floor ``p'_C >= min(p_C, eps_carry)`` under dynamic modes.
      4. Bit-exact ``0.0`` diff on Bayram-exempt query heads (``head_exempt_mask == True``),
         avoiding GQA KV-head collision even at 8:1 GQA.
      5. Zero eager PyTorch import (NumPy / pure-Python default; optional Torch path when
         passed Torch tensors).
    """
    m = validate_keystone_mode(mode)
    b = validate_keystone_balance(balance)
    psi, eps_c, tau, cap, dlt = validate_autoboost_params(
        psi_target=psi_target,
        eps_carry=eps_carry,
        tau_gate=tau_gate,
        b_cap=b_cap,
        delta=delta,
    )
    vk = validate_prism_v_scale_k(v_scale_k)

    if (
        _is_torch_tensor(o_k)
        or _is_torch_tensor(o_c)
        or _is_torch_tensor(o_r)
        or _is_torch_tensor(head_exempt_mask)
    ):
        return _autoboost_3way_torch(
            o_k,
            lse_k,
            o_c,
            lse_c,
            o_r,
            lse_r,
            mode=m,
            balance=b,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            v_scale_k=vk,
            head_exempt_mask=head_exempt_mask,
            layer_idx=layer_idx,
            head_axis=head_axis,
            eps=eps,
            return_stats=return_stats,
        )

    np_mod = _get_numpy()
    if np_mod is not None:
        return _autoboost_3way_numpy(
            o_k,
            lse_k,
            o_c,
            lse_c,
            o_r,
            lse_r,
            mode=m,
            balance=b,
            psi=psi,
            eps_c=eps_c,
            tau=tau,
            cap=cap,
            dlt=dlt,
            v_scale_k=vk,
            head_exempt_mask=head_exempt_mask,
            layer_idx=layer_idx,
            head_axis=head_axis,
            eps=eps,
            return_stats=return_stats,
            np_mod=np_mod,
        )

    return _autoboost_3way_pure_python(
        o_k,
        lse_k,
        o_c,
        lse_c,
        o_r,
        lse_r,
        mode=m,
        balance=b,
        psi=psi,
        eps_c=eps_c,
        tau=tau,
        cap=cap,
        dlt=dlt,
        v_scale_k=vk,
        head_exempt=bool(head_exempt_mask) if head_exempt_mask is not None else False,
        eps=eps,
        return_stats=return_stats,
    )


# ---------------------------------------------------------------------------
# Generalized M-Tier Pie-Preserving FlashDecoding Reduction
# ---------------------------------------------------------------------------

def _combine_multitier_torch(
    outputs: Sequence[Any],
    lses: Sequence[Any],
    weights: Sequence[float],
    rest_o: Any,
    rest_lse: Any,
    return_stats: bool,
) -> Any:
    torch = _get_torch()
    out_dtype = outputs[0].dtype
    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    ref_device = outputs[0].device
    ref_shape = outputs[0].shape

    o_list = [o.to(device=ref_device, dtype=compute_dtype) for o in outputs]
    for idx, o in enumerate(o_list):
        if o.shape != ref_shape:
            raise ValueError(f"outputs[{idx}] shape {tuple(o.shape)} != outputs[0] shape {tuple(ref_shape)}")

    l_list = []
    unsq_ref = False
    for idx, lse in enumerate(lses):
        lt, unsq = _align_lse_torch(lse, o_list[0], compute_dtype)
        if idx == 0:
            unsq_ref = unsq
        l_list.append(lt)

    has_rest = rest_o is not None
    if has_rest:
        or_ = rest_o.to(device=ref_device, dtype=compute_dtype)
        if or_.shape != ref_shape:
            raise ValueError(f"rest_o shape {tuple(or_.shape)} != outputs[0] shape {tuple(ref_shape)}")
        lr, _ = _align_lse_torch(rest_lse, o_list[0], compute_dtype)
    else:
        or_ = None
        lr = None

    m = l_list[0]
    for lt in l_list[1:]:
        m = torch.maximum(m, lt)
    if lr is not None:
        m = torch.maximum(m, lr)

    all_neg_inf = torch.isinf(m) & (m < 0)
    m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)

    z_list = [torch.exp(lt - m_safe) for lt in l_list]
    s_num = z_list[0]
    for z in z_list[1:]:
        s_num = s_num + z
    z_r = torch.exp(lr - m_safe) if lr is not None else None
    z_tot = s_num + z_r if z_r is not None else s_num
    z_tot_safe = torch.where(z_tot > 0, z_tot, torch.ones_like(z_tot))

    uniform_pos = all(w > 0.0 and w == weights[0] for w in weights)
    zeros_o = torch.zeros_like(o_list[0])
    ones_lse = torch.ones_like(z_list[0])

    if uniform_pos:
        alphas = [ones_lse for _ in z_list]
        acc = zeros_o
        for z, o in zip(z_list, o_list):
            acc = acc + torch.where(z > 0, z * o, zeros_o)
    else:
        denom = weights[0] * z_list[0]
        for w, z in zip(weights[1:], z_list[1:]):
            denom = denom + w * z
        denom_pos = denom > 0
        denom_safe = torch.where(denom_pos, denom, torch.ones_like(denom))
        alphas = [
            torch.where(denom_pos, (w * s_num) / denom_safe, ones_lse)
            for w in weights
        ]
        acc = zeros_o
        for alpha, z, o in zip(alphas, z_list, o_list):
            acc = acc + torch.where(z > 0, (alpha * z) * o, zeros_o)

    if z_r is not None and or_ is not None:
        acc = acc + torch.where(z_r > 0, z_r * or_, zeros_o)

    o_comb = torch.where(z_tot > 0, acc / z_tot_safe, zeros_o)
    out = o_comb.to(dtype=out_dtype)
    if not return_stats:
        return out

    neg_inf = torch.full_like(m, float("-inf"))
    lse_total = torch.where(z_tot > 0, m_safe + torch.log(z_tot_safe), neg_inf)
    zeros_lse = torch.zeros_like(z_list[0])
    p_tiers = [torch.where(z_tot > 0, z / z_tot_safe, zeros_lse) for z in z_list]
    p_tiers_prime = [a * p for a, p in zip(alphas, p_tiers)]
    pie_s = p_tiers[0]
    pie_s_p = p_tiers_prime[0]
    for p, pp in zip(p_tiers[1:], p_tiers_prime[1:]):
        pie_s = pie_s + p
        pie_s_p = pie_s_p + pp
    p_r = torch.where(z_tot > 0, z_r / z_tot_safe, zeros_lse) if z_r is not None else None
    stats = {
        "weights": tuple(float(w) for w in weights),
        "lse_total": _restore_lse_shape_torch(lse_total, unsq_ref),
        "alphas": [_restore_lse_shape_torch(a, unsq_ref) for a in alphas],
        "p_tiers": [_restore_lse_shape_torch(p, unsq_ref) for p in p_tiers],
        "p_tiers_prime": [_restore_lse_shape_torch(pp, unsq_ref) for pp in p_tiers_prime],
        "p_rest": _restore_lse_shape_torch(p_r, unsq_ref) if p_r is not None else None,
        "p_rest_prime": _restore_lse_shape_torch(p_r, unsq_ref) if p_r is not None else None,
        "pie_S": _restore_lse_shape_torch(pie_s, unsq_ref),
        "pie_S_prime": _restore_lse_shape_torch(pie_s_p, unsq_ref),
    }
    return out, stats


def _combine_multitier_numpy(
    outputs: Sequence[Any],
    lses: Sequence[Any],
    weights: Sequence[float],
    rest_o: Any,
    rest_lse: Any,
    return_stats: bool,
    np_mod: Any,
) -> Any:
    raw_0 = np_mod.asarray(outputs[0])
    out_dtype = raw_0.dtype if np_mod.issubdtype(raw_0.dtype, np_mod.floating) else np_mod.float32
    compute_dtype = np_mod.float64 if out_dtype == np_mod.float64 else np_mod.float32

    o_list = [np_mod.asarray(o, dtype=compute_dtype) for o in outputs]
    ref_shape = o_list[0].shape
    for idx, o in enumerate(o_list):
        if o.shape != ref_shape:
            raise ValueError(f"outputs[{idx}] shape {o.shape} != outputs[0] shape {ref_shape}")

    l_list = []
    unsq_ref = False
    for idx, lse in enumerate(lses):
        lt, unsq = _align_lse_numpy(lse, o_list[0], compute_dtype, np_mod)
        if idx == 0:
            unsq_ref = unsq
        l_list.append(lt)

    has_rest = rest_o is not None
    if has_rest:
        or_ = np_mod.asarray(rest_o, dtype=compute_dtype)
        if or_.shape != ref_shape:
            raise ValueError(f"rest_o shape {or_.shape} != outputs[0] shape {ref_shape}")
        lr, _ = _align_lse_numpy(rest_lse, o_list[0], compute_dtype, np_mod)
    else:
        or_ = None
        lr = None

    m = l_list[0]
    for lt in l_list[1:]:
        m = np_mod.maximum(m, lt)
    if lr is not None:
        m = np_mod.maximum(m, lr)

    all_neg_inf = np_mod.isinf(m) & (m < 0)
    m_safe = np_mod.where(all_neg_inf, compute_dtype(0.0), m)

    z_list = [np_mod.exp(lt - m_safe) for lt in l_list]
    s_num = z_list[0]
    for z in z_list[1:]:
        s_num = s_num + z
    z_r = np_mod.exp(lr - m_safe) if lr is not None else None
    z_tot = s_num + z_r if z_r is not None else s_num
    z_tot_safe = np_mod.where(z_tot > 0, z_tot, compute_dtype(1.0))

    uniform_pos = all(w > 0.0 and w == weights[0] for w in weights)
    zeros_o = np_mod.zeros_like(o_list[0])
    ones_lse = np_mod.ones_like(z_list[0])

    with np_mod.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if uniform_pos:
            alphas = [ones_lse for _ in z_list]
            acc = zeros_o.copy()
            for z, o in zip(z_list, o_list):
                acc = acc + np_mod.where(z > 0, z * o, zeros_o)
        else:
            w_vals = [compute_dtype(w) for w in weights]
            denom = w_vals[0] * z_list[0]
            for wv, z in zip(w_vals[1:], z_list[1:]):
                denom = denom + wv * z
            denom_pos = denom > 0
            denom_safe = np_mod.where(denom_pos, denom, compute_dtype(1.0))
            alphas = [
                np_mod.where(denom_pos, (wv * s_num) / denom_safe, compute_dtype(1.0))
                for wv in w_vals
            ]
            acc = zeros_o.copy()
            for alpha, z, o in zip(alphas, z_list, o_list):
                acc = acc + np_mod.where(z > 0, (alpha * z) * o, zeros_o)

        if z_r is not None and or_ is not None:
            acc = acc + np_mod.where(z_r > 0, z_r * or_, zeros_o)

        o_comb = np_mod.where(z_tot > 0, acc / z_tot_safe, zeros_o)
        out = o_comb.astype(out_dtype, copy=False)
        if not return_stats:
            return out

        lse_total = np_mod.where(z_tot > 0, m_safe + np_mod.log(z_tot_safe), compute_dtype(-np_mod.inf))
        p_tiers = [np_mod.where(z_tot > 0, z / z_tot_safe, compute_dtype(0.0)) for z in z_list]
        p_tiers_prime = [a * p for a, p in zip(alphas, p_tiers)]
        pie_s = p_tiers[0]
        pie_s_p = p_tiers_prime[0]
        for p, pp in zip(p_tiers[1:], p_tiers_prime[1:]):
            pie_s = pie_s + p
            pie_s_p = pie_s_p + pp
        p_r = np_mod.where(z_tot > 0, z_r / z_tot_safe, compute_dtype(0.0)) if z_r is not None else None

    stats = {
        "weights": tuple(float(w) for w in weights),
        "lse_total": _restore_lse_shape_numpy(lse_total, unsq_ref),
        "alphas": [_restore_lse_shape_numpy(a, unsq_ref) for a in alphas],
        "p_tiers": [_restore_lse_shape_numpy(p, unsq_ref) for p in p_tiers],
        "p_tiers_prime": [_restore_lse_shape_numpy(pp, unsq_ref) for pp in p_tiers_prime],
        "p_rest": _restore_lse_shape_numpy(p_r, unsq_ref) if p_r is not None else None,
        "p_rest_prime": _restore_lse_shape_numpy(p_r, unsq_ref) if p_r is not None else None,
        "pie_S": _restore_lse_shape_numpy(pie_s, unsq_ref),
        "pie_S_prime": _restore_lse_shape_numpy(pie_s_p, unsq_ref),
    }
    return out, stats


def keystone_flash_decode_combine_multitier(
    outputs: Sequence[Any],
    lses: Sequence[Any],
    weights: Sequence[float],
    rest_o: Optional[Any] = None,
    rest_lse: Optional[Any] = None,
    *,
    return_stats: bool = False,
) -> Any:
    """Generalized M-tier pie-preserving FlashDecoding ``(O, lse)`` reduction.

    Preserves the exact mounted pie invariant across arbitrary ``M >= 2`` brick
    tiers (e.g. ``soul``, ``lexicon``, ``carried``):
      ``sum_{i=1}^M p_i' == sum_{i=1}^M p_i == S``
    with relative odds ``p_i' / p_j' == (w_i / w_j) * (p_i / p_j)``, while leaving
    optional ``(rest_o, rest_lse)`` (system prompt, recent turns, query) bit-for-bit
    untouched (``p_rest' == p_rest``).
    """
    outs = list(outputs)
    lse_list = list(lses)
    if not outs:
        raise ValueError("outputs must be non-empty")
    if len(outs) != len(lse_list) or len(outs) != len(weights):
        raise ValueError(
            f"outputs ({len(outs)}), lses ({len(lse_list)}), and weights ({len(weights)}) must have equal length"
        )
    if (rest_o is None) != (rest_lse is None):
        raise ValueError("rest_o and rest_lse must either both be provided or both be None")

    w_clean: list[float] = []
    for idx, raw_w in enumerate(weights):
        w = _validate_finite_float(f"weights[{idx}]", raw_w)
        if w < 0.0:
            raise ValueError(f"weights[{idx}] must be >= 0.0, got {raw_w!r}")
        w_clean.append(w)

    use_torch = any(_is_torch_tensor(o) for o in outs) or (rest_o is not None and _is_torch_tensor(rest_o))
    if use_torch:
        return _combine_multitier_torch(outs, lse_list, w_clean, rest_o, rest_lse, return_stats)

    np_mod = _get_numpy()
    if np_mod is not None:
        return _combine_multitier_numpy(outs, lse_list, w_clean, rest_o, rest_lse, return_stats, np_mod)

    # Pure-stdlib 1D/scalar fallback
    scalar_mode = not isinstance(outs[0], (list, tuple))
    vecs = [[float(o)] if scalar_mode else [float(v) for v in o] for o in outs]
    dim = len(vecs[0])
    l_floats = [float(x) for x in lse_list]
    has_rest = rest_o is not None
    r_vec = ([float(rest_o)] if scalar_mode else [float(v) for v in rest_o]) if has_rest else None
    lr = float(rest_lse) if has_rest else None
    m = max(l_floats + ([lr] if lr is not None else []))
    if math.isinf(m) and m < 0:
        out_vec = [0.0] * dim
        out_val: Any = out_vec[0] if scalar_mode else out_vec
        if not return_stats:
            return out_val
        return out_val, {
            "weights": tuple(w_clean),
            "lse_total": float("-inf"),
            "alphas": [1.0] * len(vecs),
            "p_tiers": [0.0] * len(vecs),
            "p_tiers_prime": [0.0] * len(vecs),
            "p_rest": 0.0 if has_rest else None,
            "p_rest_prime": 0.0 if has_rest else None,
            "pie_S": 0.0,
            "pie_S_prime": 0.0,
        }
    zs = [math.exp(lf - m) for lf in l_floats]
    s_num = sum(zs)
    zr = math.exp(lr - m) if lr is not None else 0.0
    z_tot = s_num + zr
    uniform_pos = all(w > 0.0 and w == w_clean[0] for w in w_clean)
    if uniform_pos:
        alphas = [1.0] * len(zs)
    else:
        denom = sum(w * z for w, z in zip(w_clean, zs))
        alphas = [(w * s_num) / denom if denom > 0.0 else 1.0 for w in w_clean]
    out_vec = []
    for d in range(dim):
        num = sum((a * z * v[d] if z > 0.0 else 0.0) for a, z, v in zip(alphas, zs, vecs))
        if r_vec is not None and zr > 0.0:
            num += zr * r_vec[d]
        out_vec.append(num / z_tot)
    out_val = out_vec[0] if scalar_mode else out_vec
    if not return_stats:
        return out_val
    p_tiers = [z / z_tot for z in zs]
    p_tiers_p = [a * p for a, p in zip(alphas, p_tiers)]
    p_r = (zr / z_tot) if has_rest else None
    return out_val, {
        "weights": tuple(w_clean),
        "lse_total": m + math.log(z_tot),
        "alphas": alphas,
        "p_tiers": p_tiers,
        "p_tiers_prime": p_tiers_p,
        "p_rest": p_r,
        "p_rest_prime": p_r,
        "pie_S": sum(p_tiers),
        "pie_S_prime": sum(p_tiers_p),
    }


# ---------------------------------------------------------------------------
# Zero-Retraining Task-Adaptive GDN State Damping (Exp X7)
# ---------------------------------------------------------------------------

def apply_gdn_damping(
    gdn_state: Any,
    gamma_gdn: float = 1.0,
    *,
    in_place: bool = False,
) -> Any:
    """Apply zero-retraining scalar damping ``gamma_gdn in [0.0, 1.0]`` to composed GDN state.

    Calibrated per ``Exp X7`` (``3.24x`` NLL sharpening on verbatim lookup):
      * ``gamma_gdn == 1.0``: Exact no-op (returns ``gdn_state`` untouched, zero copy).
      * ``gamma_gdn == 0.0``: Pure QSA verbatim mode (zeros recurrent GDN tensors).
      * ``0.0 < gamma_gdn < 1.0`` (e.g. ``0.25-0.5``): Damped lookup mode, reducing
        recurrent interference while preserving coarse topic continuity.

    Recursively supports PyTorch tensors, NumPy arrays, ``dict`` layer maps
    (e.g. ``BrickKVPayload.recurrent_state``), ``list``/``tuple`` layer sequences,
    numeric scalars, and ``None`` slots (for full-attention layers).
    """
    g = validate_gdn_damping_gamma(gamma_gdn)
    if g == 1.0 or gdn_state is None:
        return gdn_state

    if _is_torch_tensor(gdn_state):
        torch = _get_torch()
        if g == 0.0:
            if in_place:
                return gdn_state.zero_()
            return torch.zeros_like(gdn_state)
        if in_place:
            if gdn_state.dtype in (torch.float16, torch.bfloat16):
                gdn_state.copy_((gdn_state.float() * g).to(dtype=gdn_state.dtype))
                return gdn_state
            return gdn_state.mul_(g)
        if gdn_state.dtype in (torch.float16, torch.bfloat16):
            return (gdn_state.float() * g).to(dtype=gdn_state.dtype)
        return gdn_state * g

    if _is_numpy_like(gdn_state):
        np_mod = _get_numpy()
        if g == 0.0:
            if in_place and hasattr(gdn_state, "fill"):
                gdn_state.fill(0)
                return gdn_state
            return np_mod.zeros_like(gdn_state)
        orig_dtype = getattr(gdn_state, "dtype", None)
        if in_place and hasattr(gdn_state, "__imul__") and orig_dtype is not None:
            if orig_dtype == np_mod.float16:
                gdn_state[...] = (gdn_state.astype(np_mod.float32) * g).astype(orig_dtype)
                return gdn_state
            gdn_state *= g
            return gdn_state
        if orig_dtype == np_mod.float16:
            return (gdn_state.astype(np_mod.float32) * g).astype(orig_dtype)
        scaled = gdn_state * g
        return scaled.astype(orig_dtype, copy=False) if orig_dtype is not None else scaled

    if isinstance(gdn_state, dict):
        if in_place:
            for k in list(gdn_state.keys()):
                gdn_state[k] = apply_gdn_damping(gdn_state[k], g, in_place=True)
            return gdn_state
        return {k: apply_gdn_damping(v, g, in_place=False) for k, v in gdn_state.items()}

    if isinstance(gdn_state, list):
        if in_place:
            for idx in range(len(gdn_state)):
                gdn_state[idx] = apply_gdn_damping(gdn_state[idx], g, in_place=True)
            return gdn_state
        return [apply_gdn_damping(v, g, in_place=False) for v in gdn_state]

    if isinstance(gdn_state, tuple):
        return tuple(apply_gdn_damping(v, g, in_place=in_place) for v in gdn_state)

    if isinstance(gdn_state, (int, float)) and not isinstance(gdn_state, bool):
        return 0.0 if g == 0.0 else float(gdn_state) * g

    # Preserve opaque metadata (strings, booleans, etc.) untouched
    return gdn_state


# ---------------------------------------------------------------------------
# BOS / KVD_SYSTEM_PRIMER Strict Sink Isolation Guard (W3c / A9 Pivot #4)
# ---------------------------------------------------------------------------

_FORBIDDEN_K_SINK_SLICE_NAMES: frozenset[str] = frozenset({
    "bos",
    "sink",
    "attention_sink",
    "system_primer",
    "kvd_system_primer",
    "primer",
})


def _extract_span_intervals(spec: Any, label: str) -> tuple[list[tuple[int, int]], Optional[list[bool]]]:
    """Parse a slice specification into half-open ``[(start, end), ...]`` spans or a 1D bool mask."""
    if spec is None:
        return [], None

    if _is_torch_tensor(spec):
        if spec.dtype == _get_torch().bool:
            if spec.ndim != 1:
                raise ValueError(f"{label} boolean mask must be 1D, got shape {tuple(spec.shape)}")
            return [], [bool(v) for v in spec.detach().to(device="cpu").tolist()]
        spec = spec.detach().to(device="cpu").tolist()
    elif _is_numpy_like(spec):
        if spec.dtype == bool:
            if spec.ndim != 1:
                raise ValueError(f"{label} boolean mask must be 1D, got shape {spec.shape}")
            return [], [bool(v) for v in spec.tolist()]
        spec = spec.tolist()

    # Single (start, end) tuple convenience
    if (
        isinstance(spec, tuple)
        and len(spec) == 2
        and isinstance(spec[0], int)
        and not isinstance(spec[0], bool)
        and isinstance(spec[1], int)
        and not isinstance(spec[1], bool)
    ):
        a, b = int(spec[0]), int(spec[1])
        if a < 0 or b < a:
            raise ValueError(f"{label} contains invalid span ({a}, {b})")
        return ([(a, b)] if b > a else []), None

    if isinstance(spec, (set, frozenset)):
        items = sorted(spec)
    elif isinstance(spec, (list, tuple)):
        items = list(spec)
    else:
        raise ValueError(f"{label} must be spans [(start, end), ...], token indices, or a 1D bool mask")

    if not items:
        return [], None

    if all(isinstance(v, bool) for v in items):
        return [], [bool(v) for v in items]

    if all(isinstance(v, int) and not isinstance(v, bool) for v in items):
        spans: list[tuple[int, int]] = []
        for pos in items:
            p = int(pos)
            if p < 0:
                raise ValueError(f"{label} contains negative token index {p}")
            spans.append((p, p + 1))
        return spans, None

    spans = []
    for item in items:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], int)
            and not isinstance(item[0], bool)
            and isinstance(item[1], int)
            and not isinstance(item[1], bool)
        ):
            a, b = int(item[0]), int(item[1])
            if a < 0 or b < a:
                raise ValueError(f"{label} contains invalid span ({a}, {b})")
            if b > a:
                spans.append((a, b))
        else:
            raise ValueError(f"{label} contains unsupported span element {item!r}")
    return spans, None


def assert_bos_in_rest_slice(
    k_spans: Optional[Any] = None,
    *,
    r_spans: Optional[Any] = None,
    c_spans: Optional[Any] = None,
    primer_len: int = 1,
    bos_token_pos: int = 0,
    k_slice_name: Optional[str] = None,
) -> None:
    """Enforce W3c/A9 strict sink isolation: BOS (token ``0``) and ``KVD_SYSTEM_PRIMER``
    must NEVER be placed in Keystone slice ``K`` (or carried slice ``C``), and must reside
    strictly in the untouched Rest slice ``R``.

    Placing token ``0`` / ``KVD_SYSTEM_PRIMER`` inside ``K`` amplifies the global
    attention sink and degrades paraphrase/carried recall (A9 Pivot #4: isolating
    ``R_sink = [0, 53)`` lifted live 45.6k Qwen4-35B Paraphrase EM ``81.2% -> 100.0%``).

    Args:
        k_spans: Keystone ``K`` slice as ``[(start, end), ...]`` half-open spans,
            a single ``(start, end)`` tuple, a collection of token indices, or a 1D
            boolean mask. Must NOT overlap ``[0, max(bos_token_pos + 1, primer_len))``.
        r_spans: Optional Rest ``R`` slice (same formats). When provided, must
            completely cover ``[0, max(bos_token_pos + 1, primer_len))``.
        c_spans: Optional Carried ``C`` slice (same formats). When provided, must
            NOT overlap ``[0, max(bos_token_pos + 1, primer_len))``.
        primer_len: Length of ``KVD_SYSTEM_PRIMER`` (including BOS) protected in ``R``
            (default ``1`` = BOS token ``0`` alone; e.g. ``53`` for full primer).
        bos_token_pos: Token position of BOS (default ``0``).
        k_slice_name: Optional logical slice name for ``K``; rejects sink/primer names.

    Raises:
        ValueError: If BOS token ``0`` or any ``KVD_SYSTEM_PRIMER`` position overlaps
            ``K`` (or ``C``), if ``r_spans`` fails to cover the protected prefix, or
            if ``k_slice_name`` names the system primer / BOS sink.
    """
    bos_pos = int(bos_token_pos)
    p_len = int(primer_len)
    if bos_pos < 0:
        raise ValueError(f"bos_token_pos must be >= 0, got {bos_token_pos!r}")
    if p_len < 1:
        raise ValueError(f"primer_len must be >= 1 (must include BOS token 0), got {primer_len!r}")

    protected_end = max(bos_pos + 1, p_len)

    if k_slice_name is not None:
        norm_name = str(k_slice_name).strip().lower()
        if norm_name in _FORBIDDEN_K_SINK_SLICE_NAMES:
            raise ValueError(
                f"BOS / KVD_SYSTEM_PRIMER slice {k_slice_name!r} must stay in Rest slice R, never in K"
            )

    def _check_disjoint(spec: Any, slice_label: str) -> None:
        if spec is None:
            return
        spans, bool_mask = _extract_span_intervals(spec, slice_label)
        if bool_mask is not None:
            check_end = min(protected_end, len(bool_mask))
            bad = [i for i in range(check_end) if bool_mask[i]]
            if bad:
                raise ValueError(
                    f"BOS / KVD_SYSTEM_PRIMER tokens [0, {protected_end}) must stay in Rest slice R, "
                    f"never in {slice_label} (overlapping positions: {bad[:8]})"
                )
            return
        for a, b in spans:
            if a < protected_end and b > 0:
                raise ValueError(
                    f"BOS / KVD_SYSTEM_PRIMER tokens [0, {protected_end}) must stay in Rest slice R, "
                    f"never in {slice_label} (violating span: ({a}, {b}))"
                )

    _check_disjoint(k_spans, "K")
    _check_disjoint(c_spans, "C")

    if r_spans is not None:
        spans, bool_mask = _extract_span_intervals(r_spans, "R")
        if bool_mask is not None:
            if len(bool_mask) < protected_end or not all(bool_mask[:protected_end]):
                raise ValueError(
                    f"Rest slice R must cover BOS / KVD_SYSTEM_PRIMER tokens [0, {protected_end})"
                )
            return
        # Merge overlapping/adjacent spans in R and verify complete coverage of [0, protected_end)
        merged: list[tuple[int, int]] = []
        for a, b in sorted(spans):
            if not merged or a > merged[-1][1]:
                merged.append((a, b))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        covered = any(a <= 0 and b >= protected_end for a, b in merged)
        if not covered:
            raise ValueError(
                f"Rest slice R must cover BOS / KVD_SYSTEM_PRIMER tokens [0, {protected_end}); "
                f"got R spans {merged!r}"
            )


# ---------------------------------------------------------------------------
# Empirically Calibrated Policy Recommender (W3 / W3b / W3c / Exp X7 / A9)
# ---------------------------------------------------------------------------

def default_full_attention_layers(model_family: str) -> Optional[tuple[int, ...]]:
    """Return canonical full-attention / QSA layer indices (NEVER GDN layers) when known."""
    fam = str(model_family or "").strip().lower()
    if any(tok in fam for tok in ("qwen4", "qwen4_gdn_mrope")):
        # Qwen4-35B-A3B: 30 GDN + 10 QSA sparse (3:1 cadence, every 4th layer)
        return tuple(range(3, 40, 4))
    if any(tok in fam for tok in ("qwen35", "qwen3.5", "qwen3.8", "qwen35_gdn_imrope")):
        # Qwen3.5/3.8-27B dense hybrid: 48 GDN + 16 Full-Attn (3:1 cadence)
        return tuple(range(3, 64, 4))
    if any(tok in fam for tok in ("olmicro", "olmicro_nope_gdn")):
        # Olmicro 2.7B: 24 GDN + 6 Global NoPE (4:1 cadence)
        return tuple(range(4, 30, 5))
    return None


def recommend_keystone_policy(
    model_family: str,
    k_bricks: int,
    task_mode: str = "general",
    *,
    anchor_slice_name: str = DEFAULT_ANCHOR_SLICE_NAME,
    tier_weights: Optional[dict[str, float]] = None,
    target_layers: Optional[tuple[int, ...]] = None,
    mode: Optional[str] = None,
    psi_target: Optional[float] = None,
    eps_carry: Optional[float] = None,
    tau_gate: Optional[float] = None,
    b_cap: Optional[float] = None,
    v_scale_k: Optional[float] = None,
    head_exempt_mask: Optional[Any] = None,
    gdn_damping_gamma: Optional[float] = None,
) -> KeystoneKVBConfig:
    """Recommend empirically calibrated ``KeystoneKVBConfig`` from W3 / W3b / W3c / Exp X7 / A9.

    Calibration table (reflecting W3c + A9 Table 38 verified production defaults):
      * ``task_mode in ("verbatim_lexicon", "verbatim", "lexicon", "damped_lookup")``:
        ``mode="gated_autoboost", psi_target=0.80, tau_gate=0.05, eps_carry=0.05, b_cap=5.0,
        balance=2.0, gdn_damping_gamma=0.50``.
      * ``task_mode in ("split_brick", "split_brick_recovery", "multi_brick_anchor",
        "a9_prod", "gated_autoboost")``:
        W3c + A9 production defaults: ``mode="gated_autoboost", psi_target=0.80,
        tau_gate=0.05, eps_carry=0.05, b_cap=5.0, gdn_damping_gamma=0.50``,
        ``balance=1.5`` (NoPE) or ``2.0`` (IMRoPE/MRoPE/Qwen).
      * ``task_mode in ("prism_v", "prism_v_steer", "v_only_steer")``:
        A9 ``PRISM-Delta`` V-only anchor steering: ``mode="static", balance=1.0,
        psi_target=0.0, v_scale_k=2.5, gdn_damping_gamma=0.50`` (zero softmax routing
        perturbation; ``-37.7%`` live Qwen4 Exact NLL at ``0.0 pt`` Coding regression).
      * ``task_mode in ("verbatim_pure_qsa", "pure_qsa", "zero_gdn")``:
        ``mode="gated_autoboost", psi_target=0.80, tau_gate=0.05, eps_carry=0.05, b_cap=5.0,
        balance=2.0, gdn_damping_gamma=0.0`` (Exp X7 pure QSA verbatim mode).
      * ``task_mode == "general"``:
        - ``K <= 4``: ``mode="static", balance=1.0, psi_target=0.0, gdn_damping_gamma=1.0``
          (exact bit-identical bypass).
        - ``K >= 8`` + IMRoPE/MRoPE (``imrope`` / ``mrope`` / ``qwen4`` / ``qwen3.5`` / ``qwen35``):
          ``mode="gated_autoboost", psi_target=0.80, tau_gate=0.05, eps_carry=0.05, b_cap=5.0,
          balance=2.0, gdn_damping_gamma=1.0``.
        - ``K >= 8`` + NoPE (``nope`` / ``olmicro`` / ``inkling``):
          ``mode="gated_autoboost", psi_target=0.80, tau_gate=0.05, eps_carry=0.05, b_cap=5.0,
          balance=1.5, gdn_damping_gamma=1.0``.
        - ``5 <= K <= 7`` (intermediate ramp): ``mode="gated_autoboost", balance=1.5``
          (IMRoPE/Qwen) or ``1.25`` (NoPE/other), ``gdn_damping_gamma=1.0``.

    Note:
        Pair with :func:`assert_bos_in_rest_slice` to guarantee token ``0`` /
        ``KVD_SYSTEM_PRIMER`` always resides in the untouched Rest slice ``R``.
    """
    k = int(k_bricks)
    if k < 0:
        raise ValueError(f"k_bricks must be >= 0, got {k_bricks!r}")

    fam = str(model_family or "").strip().lower()
    tmode = str(task_mode or "general").strip().lower()

    is_nope = any(tok in fam for tok in ("nope", "olmicro", "relative_bias", "inkling"))
    is_imrope_qwen = any(tok in fam for tok in ("imrope", "mrope", "qwen4", "qwen3.5", "qwen35", "qwen3.8", "qwen"))

    rec_mode = DEFAULT_AUTOBOOST_MODE
    rec_psi = DEFAULT_AUTOBOOST_PSI_TARGET
    rec_eps_carry = DEFAULT_AUTOBOOST_EPS_CARRY
    rec_tau_gate = DEFAULT_AUTOBOOST_TAU_GATE
    rec_b_cap = DEFAULT_AUTOBOOST_B_CAP
    rec_v_scale_k = DEFAULT_PRISM_V_SCALE_K

    if tmode in ("verbatim_lexicon", "verbatim", "lexicon", "damped_lookup"):
        balance = 2.0
        gamma_gdn = DEFAULT_W3C_A9_GDN_GAMMA
    elif tmode in ("verbatim_pure_qsa", "pure_qsa", "zero_gdn"):
        balance = 2.0
        gamma_gdn = 0.0
    elif tmode in ("split_brick", "split_brick_recovery", "multi_brick_anchor", "a9_prod", "gated_autoboost"):
        balance = 1.5 if is_nope else 2.0
        gamma_gdn = DEFAULT_W3C_A9_GDN_GAMMA
    elif tmode in ("prism_v", "prism_v_steer", "v_only_steer"):
        balance = 1.0
        gamma_gdn = DEFAULT_W3C_A9_GDN_GAMMA
        rec_mode = "static"
        rec_psi = 0.0
        rec_v_scale_k = 2.5
    else:
        # "general" (and any unrecognized mode falls back conservatively)
        gamma_gdn = 1.0
        if k <= 4:
            balance = 1.0
            rec_mode = "static"
            rec_psi = 0.0
        elif k >= 8:
            if is_nope:
                balance = 1.5
            elif is_imrope_qwen:
                balance = 2.0
            else:
                balance = 1.5
        else:
            # 5 <= k <= 7 smooth ramp
            balance = 1.5 if is_imrope_qwen else 1.25

    eff_layers = target_layers if target_layers is not None else default_full_attention_layers(fam)
    return KeystoneKVBConfig(
        balance=balance,
        anchor_slice_name=anchor_slice_name,
        tier_weights=dict(tier_weights) if tier_weights is not None else None,
        gdn_damping_gamma=gamma_gdn if gdn_damping_gamma is None else gdn_damping_gamma,
        target_layers=eff_layers,
        mode=rec_mode if mode is None else mode,
        psi_target=rec_psi if psi_target is None else psi_target,
        eps_carry=rec_eps_carry if eps_carry is None else eps_carry,
        tau_gate=rec_tau_gate if tau_gate is None else tau_gate,
        b_cap=rec_b_cap if b_cap is None else b_cap,
        v_scale_k=rec_v_scale_k if v_scale_k is None else v_scale_k,
        head_exempt_mask=head_exempt_mask,
    )


__all__ = [
    "DEFAULT_ANCHOR_SLICE_NAME",
    "DEFAULT_AUTOBOOST_B_CAP",
    "DEFAULT_AUTOBOOST_DELTA",
    "DEFAULT_AUTOBOOST_EPS_CARRY",
    "DEFAULT_AUTOBOOST_MODE",
    "DEFAULT_AUTOBOOST_PSI_TARGET",
    "DEFAULT_AUTOBOOST_TAU_GATE",
    "DEFAULT_GDN_DAMPING_GAMMA",
    "DEFAULT_KEYSTONE_BALANCE",
    "DEFAULT_KEYSTONE_MODE",
    "DEFAULT_PRISM_V_SCALE_K",
    "DEFAULT_W3C_A9_GDN_GAMMA",
    "VALID_KEYSTONE_MODES",
    "KeystoneKVBConfig",
    "apply_gdn_damping",
    "assert_bos_in_rest_slice",
    "compute_relevance_gated_boost",
    "default_full_attention_layers",
    "keystone_flash_3way_autoboost",
    "keystone_flash_decode_combine_3way",
    "keystone_flash_decode_combine_multitier",
    "recommend_keystone_policy",
    "validate_autoboost_params",
    "validate_gdn_damping_gamma",
    "validate_keystone_balance",
    "validate_keystone_mode",
    "validate_prism_v_scale_k",
]
