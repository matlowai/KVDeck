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
  * **Protocol W3b** (``0% -> 80% / 70%``): Split-brick verbatim and multi-brick
    anchor recovery when composing ``K >= 8`` IMRoPE / MRoPE / NoPE bricks.
  * **Exp X7** (``3.24x`` NLL sharpening): Zero-retraining scalar damping
    (``gamma_gdn in [0.0, 1.0]``) of composed Gated DeltaNet (GDN) recurrent
    states for verbatim lexicon / exact-lookup regimes.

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


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

DEFAULT_KEYSTONE_BALANCE: float = 1.0
DEFAULT_GDN_DAMPING_GAMMA: float = 1.0
DEFAULT_ANCHOR_SLICE_NAME: str = "anchor"


@dataclass(frozen=True)
class KeystoneKVBConfig:
    """Production configuration for Keystone-KVB FlashDecoding + GDN state damping.

    Attributes:
        balance: Anchor reweighting factor ``>= 1.0``. ``1.0`` is an exact
            bit-identical bypass; ``1.5-2.5`` is recommended for IMRoPE/MRoPE
            hybrids (``Qwen3.5`` / ``Qwen4``), and ``1.5`` for NoPE (``Olmicro``).
        anchor_slice_name: Logical slice / brick role boosted by ``balance``
            (default ``"anchor"``).
        tier_weights: Optional multi-tier weight mapping (e.g.
            ``{"soul": 2.5, "lexicon": 2.0, "carried": 1.0}``) for generalized
            ``M >= 2`` pie-preserving reweighting.
        gdn_damping_gamma: Scalar damping ``gamma_gdn in [0.0, 1.0]`` applied to
            composed GDN recurrent state (``1.0`` = exact no-op; ``0.5`` = damped
            lookup; ``0.0`` = pure QSA verbatim mode per Exp X7).
        target_layers: Optional explicit tuple of full-attention / QSA layer
            indices. ``None`` defaults to all full-attention / QSA layers only —
            Keystone attention reweighting NEVER touches GDN recurrent layers.
    """

    balance: float = DEFAULT_KEYSTONE_BALANCE
    anchor_slice_name: str = DEFAULT_ANCHOR_SLICE_NAME
    tier_weights: Optional[dict[str, float]] = None
    gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA
    target_layers: Optional[tuple[int, ...]] = None

    def __post_init__(self) -> None:
        b = validate_keystone_balance(self.balance)
        g = validate_gdn_damping_gamma(self.gdn_damping_gamma)
        object.__setattr__(self, "balance", b)
        object.__setattr__(self, "gdn_damping_gamma", g)
        object.__setattr__(self, "anchor_slice_name", str(self.anchor_slice_name or DEFAULT_ANCHOR_SLICE_NAME))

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
        """True when Keystone attention reweighting is an exact identity no-op."""
        if self.tier_weights:
            vals = list(self.tier_weights.values())
            if len(vals) >= 2 and not (all(v > 0.0 and v == vals[0] for v in vals)):
                return False
        return self.balance == 1.0

    @property
    def is_gdn_damping_bypass(self) -> bool:
        """True when GDN recurrent state damping is an exact no-op."""
        return self.gdn_damping_gamma == 1.0

    @property
    def is_identity(self) -> bool:
        """True when both Keystone reweighting and GDN damping are exact no-ops."""
        return self.is_keystone_bypass and self.is_gdn_damping_bypass

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance": self.balance,
            "anchor_slice_name": self.anchor_slice_name,
            "tier_weights": dict(self.tier_weights) if self.tier_weights is not None else None,
            "gdn_damping_gamma": self.gdn_damping_gamma,
            "target_layers": list(self.target_layers) if self.target_layers is not None else None,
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
    return_stats: bool = False,
) -> Any:
    """Exact O(N) 3-way FlashDecoding ``(O, lse)`` Keystone-KVB reduction.

    Combines partial attention outputs and log-sum-exp accumulators from:
      * ``(o_k, lse_k)``: Keystone / anchor brick slice
      * ``(o_c, lse_c)``: Carried mounted bricks
      * ``(o_r, lse_r)``: Untouched rest (system prompt, recent turns, query)

    while preserving the mounted pie ``p_K' + p_C' == p_K + p_C == S`` and leaving
    ``p_R' == p_R`` bit-for-bit untouched. At ``balance == 1.0``, short-circuits
    directly to vanilla 3-way FlashDecoding (``alpha_k == 1.0, alpha_c == 1.0``).

    Works cleanly on PyTorch tensors, NumPy arrays, or Python floats/vectors.
    """
    b = validate_keystone_balance(balance)
    if _is_torch_tensor(o_k) or _is_torch_tensor(o_c) or _is_torch_tensor(o_r):
        return _combine_3way_torch(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats)
    np_mod = _get_numpy()
    if np_mod is not None:
        return _combine_3way_numpy(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats, np_mod)
    return _combine_3way_pure_python(o_k, lse_k, o_c, lse_c, o_r, lse_r, b, return_stats)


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
# Empirically Calibrated Policy Recommender (W3 / W3b / Exp X7)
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
) -> KeystoneKVBConfig:
    """Recommend empirically calibrated ``KeystoneKVBConfig`` from W3 / W3b / Exp X7.

    Calibration table:
      * ``task_mode == "verbatim_lexicon"`` (or ``"verbatim"`` / ``"lexicon"``):
        ``balance=2.0, gdn_damping_gamma=0.5`` (damped lookup + anchor boost).
      * ``task_mode == "verbatim_pure_qsa"`` / ``"pure_qsa"``:
        ``balance=2.0, gdn_damping_gamma=0.0`` (Exp X7 pure QSA verbatim mode).
      * ``task_mode == "general"``:
        - ``K <= 4``: ``balance=1.0, gdn_damping_gamma=1.0`` (exact bit-identical bypass).
        - ``K >= 8`` + IMRoPE/MRoPE (``imrope`` / ``mrope`` / ``qwen4`` / ``qwen3.5`` / ``qwen35``):
          ``balance=2.0, gdn_damping_gamma=1.0``.
        - ``K >= 8`` + NoPE (``nope`` / ``olmicro`` / ``inkling``):
          ``balance=1.5, gdn_damping_gamma=1.0``.
        - ``5 <= K <= 7`` (intermediate ramp): ``balance=1.5`` (IMRoPE/Qwen) or
          ``1.25`` (NoPE/other), ``gdn_damping_gamma=1.0``.
    """
    k = int(k_bricks)
    if k < 0:
        raise ValueError(f"k_bricks must be >= 0, got {k_bricks!r}")

    fam = str(model_family or "").strip().lower()
    mode = str(task_mode or "general").strip().lower()

    is_nope = any(tok in fam for tok in ("nope", "olmicro", "relative_bias", "inkling"))
    is_imrope_qwen = any(tok in fam for tok in ("imrope", "mrope", "qwen4", "qwen3.5", "qwen35", "qwen3.8", "qwen"))

    if mode in ("verbatim_lexicon", "verbatim", "lexicon", "damped_lookup"):
        balance = 2.0
        gamma_gdn = 0.5
    elif mode in ("verbatim_pure_qsa", "pure_qsa", "zero_gdn"):
        balance = 2.0
        gamma_gdn = 0.0
    elif mode in ("split_brick", "split_brick_recovery", "multi_brick_anchor"):
        balance = 1.5 if is_nope else 2.0
        gamma_gdn = 1.0
    else:
        # "general" (and any unrecognized mode falls back conservatively)
        gamma_gdn = 1.0
        if k <= 4:
            balance = 1.0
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
        gdn_damping_gamma=gamma_gdn,
        target_layers=eff_layers,
    )


__all__ = [
    "DEFAULT_ANCHOR_SLICE_NAME",
    "DEFAULT_GDN_DAMPING_GAMMA",
    "DEFAULT_KEYSTONE_BALANCE",
    "KeystoneKVBConfig",
    "apply_gdn_damping",
    "default_full_attention_layers",
    "keystone_flash_decode_combine_3way",
    "keystone_flash_decode_combine_multitier",
    "recommend_keystone_policy",
    "validate_gdn_damping_gamma",
    "validate_keystone_balance",
]
