"""Pluggable KV Architecture Adapter (`KVArchAdapter`) interfaces and capability manifests.

Separates model-specific KV cache geometry (positional encoding relocation, recurrent/local
state composition, page alignment, chat framing, and seam-repair policies) from backend
inference engines (Helios/FLARE, llama.cpp, and PyTorch/Transformers).

Zero third-party dependencies at import time: PyTorch (`torch`) is only accessed inside
tensor-manipulation methods when running on the PyTorch/Transformers backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class PositionalStrategy(str, Enum):
    """How stored K tensors encode token positions when a brick is relocated."""

    NOPE = "nope"  # Zero positional encoding (e.g. Olmicro 2.7B) -> 0 rotation
    RELATIVE_BIAS = "relative_bias"  # Learned relative-position bias (e.g. Inkling 2 Mini) -> 0 K rotation
    ROPE_NEOX = "rope_neox"  # Standard split-half NeoX RoPE (Llama, Qwen2/2.5/3, Mistral)
    ROPE_PROPORTIONAL = "rope_proportional"  # Gemma 4 D/2-stride proportional RoPE (x[p] <-> x[p + D/2], zero-padded inv_freq)
    MROPE = "mrope"  # Multi-axis RoPE (Qwen4-35B-A3B; reduces to NeoX on text tokens)
    IMROPE = "imrope"  # Interleaved MRoPE (Qwen3.8-27B / qwen35; reduces to NeoX on text tokens)


class StateStrategy(str, Enum):
    """How non-KV sequential state (GDN matrices, sliding rings, short-convs) composes."""

    NONE = "none"  # Pure full-attention transformer
    GDN_RECURRENT = "gdn_recurrent"  # Persistent Gated DeltaNet matrices (decay_blend / jepa_gdn_ortho[_sym]_norm / naive_last / naive_zero)
    SLIDING_RING_SCONV = "sliding_ring_sconv"  # Bounded local sliding-window rings (pos mod ring) + short-conv


class SeamRepairPolicy(str, Enum):
    """Optional selective recomputation strategy at brick seams."""

    NONE = "none"  # Zero recomputation (pure KV link)
    BOUNDARY_WINDOW = "boundary_window"  # Stage 33D: recompute K tokens at brick seams
    CACHEBLEND_TOPK = "cacheblend_topk"  # Stage 33E: dependency-selected top-r% token recompute


@dataclass(frozen=True)
class ArchCapabilities:
    """Declarative capability & geometry manifest for one model architecture."""

    arch_id: str
    display_name: str
    family: str
    positional_strategy: PositionalStrategy
    state_strategy: StateStrategy
    page_tokens: int = 64
    head_dim: int = 128
    rotary_dim: int = 128
    rope_theta: float = 1_000_000.0
    num_global_layers: int = 0
    num_local_layers: int = 0
    num_recurrent_layers: int = 0
    local_window_tokens: int = 0
    local_ring_tokens: int = 0
    logical_layer_visits: int = 0
    loop_passes: int = 1
    short_conv_width: int = 0
    kv_bytes_per_page: Optional[int] = None
    chat_format: str = "chatml"  # "chatml" | "tml_v0" | "llama3" | "generic"
    thinking_open: str = "<think>"
    thinking_close: str = "</think>"
    default_compose_mode: str = "naive_last"
    default_seam_repair: SeamRepairPolicy = SeamRepairPolicy.NONE
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    supported_backends: tuple[str, ...] = ("transformers",)
    notes: str = ""

    @property
    def needs_key_rotation(self) -> bool:
        return self.positional_strategy not in (
            PositionalStrategy.NOPE,
            PositionalStrategy.RELATIVE_BIAS,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_id": self.arch_id,
            "display_name": self.display_name,
            "family": self.family,
            "positional_strategy": self.positional_strategy.value,
            "state_strategy": self.state_strategy.value,
            "needs_key_rotation": self.needs_key_rotation,
            "page_tokens": self.page_tokens,
            "head_dim": self.head_dim,
            "rotary_dim": self.rotary_dim,
            "rope_theta": self.rope_theta,
            "num_global_layers": self.num_global_layers,
            "num_local_layers": self.num_local_layers,
            "num_recurrent_layers": self.num_recurrent_layers,
            "local_window_tokens": self.local_window_tokens,
            "local_ring_tokens": self.local_ring_tokens,
            "logical_layer_visits": self.logical_layer_visits,
            "loop_passes": self.loop_passes,
            "short_conv_width": self.short_conv_width,
            "kv_bytes_per_page": self.kv_bytes_per_page,
            "chat_format": self.chat_format,
            "thinking_open": self.thinking_open,
            "thinking_close": self.thinking_close,
            "default_compose_mode": self.default_compose_mode,
            "default_seam_repair": self.default_seam_repair.value,
            "sampling_defaults": dict(self.sampling_defaults),
            "supported_backends": list(self.supported_backends),
            "notes": self.notes,
        }


@dataclass
class BrickKVPayload:
    """Backend-neutral container holding one extracted brick's KV + optional sequential state."""

    brick_id: str
    token_ids: list[int]
    orig_pos_offset: int
    # Per-layer `(k, v)` tensors of shape `[1, n_kv_heads, seq_len, head_dim]` (None for non-KV layers)
    kv_layers: list[Optional[tuple[Any, Any]]]
    # Optional recurrent matrices (e.g. GDN state dicts or per-layer tensors)
    recurrent_state: Optional[dict[str, Any]] = None
    # Optional bounded local sliding-window rings + short-conv histories (e.g. Inkling 2)
    local_state: Optional[dict[str, Any]] = None
    primer_tokens: int = 0
    tier: str = "vram"  # "vram" | "ram"
    state_stripped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


VALID_RECURRENT_COMPOSE_MODES: tuple[str, ...] = (
    "naive_zero",
    "naive_last",
    "decay_blend",
    "jepa_gdn_ortho_norm",
    "jepa_gdn_ortho_sym_norm",
)

DEFAULT_GDN_INTERFERENCE_THRESHOLD: float = 0.55


def _as_head_matrices(tensor: Any, *, device: Any = None) -> tuple[Any, tuple[int, ...]]:
    """Reshape a GDN recurrent state tensor to `(N_heads, d_k * d_v)` in float32.

    Supports standard GDN layouts:
      - 4D `(B, H, dk, dv)` -> `(B * H, dk * dv)` (e.g. Olmicro, Qwen3.5, Qwen4)
      - 3D `(H, dk, dv)` -> `(H, dk * dv)`
      - <=2D -> `(1, -1)`
    """
    orig_shape = tuple(tensor.shape)
    tf = tensor.to(device=device, dtype=__import__("torch").float32) if device is not None else tensor.float()
    if tf.ndim == 4:
        b, h, dk, dv = tf.shape
        return tf.reshape(b * h, dk * dv), orig_shape
    if tf.ndim == 3:
        h, dk, dv = tf.shape
        return tf.reshape(h, dk * dv), orig_shape
    return tf.reshape(1, -1), orig_shape


def _gs_orthogonalize_sum(deltas: Sequence[Any], *, eps: float = 1e-8) -> Any:
    """Sequential per-head Modified Gram-Schmidt orthogonalization + summation over `[H, D]` deltas.

    Uses two-pass re-orthogonalization and a relative residual threshold so exact/near-duplicate
    bricks are cleanly projected to zero without introducing floating-point ghost basis vectors.
    """
    import torch

    basis: list[Any] = []
    total = torch.zeros_like(deltas[0])
    rel_tol = 1e-6
    for d in deltas:
        d_norm = torch.linalg.norm(d, dim=-1, keepdim=True)
        u = d.clone()
        # Two-pass Modified Gram-Schmidt for high orthogonality precision across large K.
        for _ in range(2 if basis else 0):
            for q in basis:
                proj = (u * q).sum(dim=-1, keepdim=True)
                u = u - proj * q
        u_norm = torch.linalg.norm(u, dim=-1, keepdim=True)
        thresh = torch.maximum(torch.full_like(u_norm, eps), rel_tol * d_norm)
        keep = u_norm > thresh
        u_clean = torch.where(keep, u, torch.zeros_like(u))
        total = total + u_clean
        safe_q = torch.where(keep, u_clean / u_norm.clamp(min=eps), torch.zeros_like(u_clean))
        basis.append(safe_q)
    return total


def _lowdin_sym_orthogonalize_sum(deltas: Sequence[Any], *, eps: float = 1e-8) -> Any:
    """Order-invariant per-head Löwdin symmetric orthogonalization (`C^{+/2}`) over `[H, D]` deltas.

    Computes the symmetric pairwise cosine Gram matrix `C = D_hat @ D_hat^T` per head, forms its
    Moore-Penrose inverse square root `C^{+/2}` via eigendecomposition, and combines rows weighted
    by per-brick Frobenius norms (`w = C^{+/2} @ norms`, `delta = sum_i w_i * D_hat_i`).

    Invariants:
      - Exact permutation invariance under all K! brick orderings.
      - Exact reduction to `sum_i d_i` for mutually orthogonal deltas (equal weight across bricks).
      - Zero double-counting on duplicate bricks (singular modes cleanly zeroed via `eig_tol`).
    """
    import torch

    d_stack = torch.stack(list(deltas), dim=1)  # [H, K, D]
    norms = torch.linalg.norm(d_stack, dim=-1, keepdim=True)  # [H, K, 1]
    valid = norms > eps
    d_hat = torch.where(valid, d_stack / norms.clamp(min=eps), torch.zeros_like(d_stack))  # [H, K, D]

    gram = torch.bmm(d_hat, d_hat.transpose(1, 2))  # [H, K, K]
    gram = 0.5 * (gram + gram.transpose(1, 2))

    eigvals, eigvecs = torch.linalg.eigh(gram)  # [H, K], [H, K, K]
    eig_tol = max(eps, 1e-6)
    inv_sqrt = torch.where(
        eigvals > eig_tol,
        eigvals.clamp(min=eig_tol).rsqrt(),
        torch.zeros_like(eigvals),
    )
    # C^{+/2} = V diag(inv_sqrt) V^T
    gram_inv_sqrt = torch.bmm(eigvecs * inv_sqrt.unsqueeze(1), eigvecs.transpose(1, 2))  # [H, K, K]
    weights = torch.bmm(gram_inv_sqrt, norms)  # [H, K, 1]
    return torch.bmm(weights.transpose(1, 2), d_hat).squeeze(1)  # [H, D]


def measure_gdn_interference(
    states: Sequence[Any],
    s_warm: Optional[Any] = None,
    *,
    overlap_threshold: float = DEFAULT_GDN_INTERFERENCE_THRESHOLD,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute per-head & global pairwise off-diagonal cosine interference `C_ij` over `ΔS_i = S_i - S_warm`.

    Zero-forward-pass diagnostic separating orthogonal subsystem bricks (low `C_ij`) from
    overlapping / competing file bricks (high `C_ij`). Accepts either:
      - a sequence of per-brick recurrent state dicts `{layer_key: Tensor}` (matching
        `BrickKVPayload.recurrent_state`), with optional `s_warm: dict[str, Tensor]`, OR
      - a sequence of bare GDN state tensors of shape `(H, dk, dv)` or `(B, H, dk, dv)`,
        with optional `s_warm: Tensor`.

    Returns a JSON-serializable dict containing:
      - `mean_c_ij`: global mean off-diagonal cosine interference across layers, heads, and pairs.
      - `max_c_ij`: maximum off-diagonal cosine interference across layers, heads, and pairs.
      - `min_c_ij`: minimum off-diagonal cosine interference across layers, heads, and pairs.
      - `per_head_c_ij`: list of length `H` with mean off-diagonal `C_ij` per head.
      - `per_layer_c_ij`: dict mapping each layer key to its mean off-diagonal `C_ij`.
      - `per_layer_head_c_ij`: dict mapping each layer key to its per-head `list[float]`.
      - `mean_matrix`: `[K, K]` global mean pairwise cosine matrix.
      - `interference_regime`: `"overlapping"` if `mean_c_ij >= overlap_threshold` else `"orthogonal"`.
      - `overlap_threshold`: threshold used for regime classification.
      - `n_bricks`: number of non-empty brick states evaluated (`K`).
      - `n_layers`: number of GDN state keys evaluated.
    """
    import torch

    present = [
        s
        for s in states
        if s is not None and (not isinstance(s, Mapping) or len(s) > 0)
    ]
    k = len(present)
    threshold = float(overlap_threshold)
    if k == 0:
        return {
            "mean_c_ij": 0.0,
            "max_c_ij": 0.0,
            "min_c_ij": 0.0,
            "per_head_c_ij": [],
            "per_layer_c_ij": {},
            "per_layer_head_c_ij": {},
            "mean_matrix": [],
            "interference_regime": "orthogonal",
            "overlap_threshold": threshold,
            "n_bricks": 0,
            "n_layers": 0,
        }

    # Normalize bare tensor sequences to single-key dicts for unified handling.
    if not isinstance(present[0], Mapping):
        state_dicts: list[dict[str, Any]] = [{"state": s} for s in present]
        warm_dict: Optional[Mapping[str, Any]] = {"state": s_warm} if s_warm is not None else None
    else:
        state_dicts = [dict(s) for s in present]
        warm_dict = s_warm if isinstance(s_warm, Mapping) else None

    keys = sorted(
        key
        for key in state_dicts[0].keys()
        if all(key in sd and sd[key] is not None and hasattr(sd[key], "shape") for sd in state_dicts)
    )
    if not keys:
        return {
            "mean_c_ij": 0.0,
            "max_c_ij": 0.0,
            "min_c_ij": 0.0,
            "per_head_c_ij": [],
            "per_layer_c_ij": {},
            "per_layer_head_c_ij": {},
            "mean_matrix": [],
            "interference_regime": "orthogonal",
            "overlap_threshold": threshold,
            "n_bricks": k,
            "n_layers": 0,
        }

    per_layer_c_ij: dict[str, float] = {}
    per_layer_head_c_ij: dict[str, list[float]] = {}
    layer_mean_mats: list[Any] = []
    all_offdiag_vals: list[Any] = []
    max_heads = 0

    for key in keys:
        ref = state_dicts[0][key]
        w_t = warm_dict.get(key) if warm_dict is not None else None
        w_mat = _as_head_matrices(w_t, device=ref.device)[0] if w_t is not None else None

        vecs = []
        for sd in state_dicts:
            s_mat, _ = _as_head_matrices(sd[key], device=ref.device)
            vecs.append(s_mat - w_mat if w_mat is not None else s_mat)

        v_stack = torch.stack(vecs, dim=1)  # [H, K, D]
        n_heads = int(v_stack.shape[0])
        max_heads = max(max_heads, n_heads)
        norms = torch.linalg.norm(v_stack, dim=-1, keepdim=True)  # [H, K, 1]
        valid = norms > eps
        v_norm = torch.where(valid, v_stack / norms.clamp(min=eps), torch.zeros_like(v_stack))
        c_h = torch.bmm(v_norm, v_norm.transpose(1, 2))  # [H, K, K]
        layer_mean_mats.append(c_h.mean(dim=0).detach().cpu())

        if k > 1:
            off_mask = ~torch.eye(k, dtype=torch.bool, device=c_h.device)
            # Per-head off-diagonal values: [H, K * (K - 1)]
            off_h = c_h[:, off_mask]
            head_means = off_h.mean(dim=-1).detach().cpu().tolist()
            per_layer_head_c_ij[key] = [float(x) for x in head_means]
            per_layer_c_ij[key] = float(off_h.mean().item())
            all_offdiag_vals.append(off_h.reshape(-1).detach().cpu())
        else:
            per_layer_head_c_ij[key] = [0.0 for _ in range(n_heads)]
            per_layer_c_ij[key] = 0.0

    global_mat = torch.stack(layer_mean_mats, dim=0).mean(dim=0)  # [K, K]
    if k > 1 and all_offdiag_vals:
        flat_off = torch.cat(all_offdiag_vals, dim=0)
        mean_c_ij = float(flat_off.mean().item())
        max_c_ij = float(flat_off.max().item())
        min_c_ij = float(flat_off.min().item())
    else:
        mean_c_ij = max_c_ij = min_c_ij = 0.0

    # Aggregate per-head means across layers (supporting homogeneous or heterogeneous head counts).
    per_head_c_ij: list[float] = []
    for h_idx in range(max_heads):
        vals_h = [hl[h_idx] for hl in per_layer_head_c_ij.values() if h_idx < len(hl)]
        per_head_c_ij.append(float(sum(vals_h) / len(vals_h)) if vals_h else 0.0)

    regime = "overlapping" if (k > 1 and mean_c_ij >= threshold) else "orthogonal"
    return {
        "mean_c_ij": mean_c_ij,
        "max_c_ij": max_c_ij,
        "min_c_ij": min_c_ij,
        "per_head_c_ij": per_head_c_ij,
        "per_layer_c_ij": per_layer_c_ij,
        "per_layer_head_c_ij": per_layer_head_c_ij,
        "mean_matrix": [[float(x) for x in row] for row in global_mat.tolist()],
        "interference_regime": regime,
        "overlap_threshold": threshold,
        "n_bricks": k,
        "n_layers": len(keys),
    }


def compose_recurrent_tensors(
    states: Sequence[Optional[dict[str, Any]]],
    *,
    mode: str = "naive_last",
    gamma: float = 0.65,
    s_warm: Optional[dict[str, Any]] = None,
    eps: float = 1e-8,
) -> Optional[dict[str, Any]]:
    """Compose per-brick recurrent state dicts across K bricks.

    Supported modes:
      - `naive_zero`: zeroed recurrent state matching the final brick's shapes/dtypes.
      - `naive_last`: final brick's recurrent state (exact clone).
      - `decay_blend`: sequential exponential blend `acc = gamma * acc + (1 - gamma) * S_i`.
      - `jepa_gdn_ortho_norm`: `S_warm`-centered per-head sequential Gram-Schmidt
        orthogonalization over `ΔS_i = S_i - S_warm`, followed by per-head Frobenius norm
        matching to `mean_i ||ΔS_i||_F` (prevents `sqrt(K)` norm blowup).
      - `jepa_gdn_ortho_sym_norm`: `S_warm`-centered order-invariant per-head Löwdin
        symmetric orthogonalization (`C^{+/2}` over `ΔS_i = S_i - S_warm`), followed by
        per-head Frobenius norm matching to `mean_i ||ΔS_i||_F`.
    """
    present = [s for s in states if s]
    if not present:
        return None
    eff_mode = str(mode or "naive_last").strip().lower()
    if eff_mode not in VALID_RECURRENT_COMPOSE_MODES:
        raise ValueError(
            f"Unsupported compose_mode={mode!r}; expected one of {', '.join(VALID_RECURRENT_COMPOSE_MODES)}"
        )
    if eff_mode == "naive_zero":
        out: dict[str, Any] = {}
        for k, v in present[-1].items():
            out[k] = v.new_zeros(v.shape) if hasattr(v, "new_zeros") else 0.0
        return out
    if eff_mode == "naive_last" or len(present) == 1:
        out = {}
        for k, v in present[-1].items():
            out[k] = v.clone() if hasattr(v, "clone") else v
        return out
    if eff_mode == "decay_blend":
        g = max(0.0, min(1.0, float(gamma)))
        keys = list(present[-1].keys())
        out = {}
        for key in keys:
            tensors = [s[key] for s in present if key in s and s[key] is not None]
            if not tensors:
                continue
            acc = tensors[0].float().clone() if hasattr(tensors[0], "float") else float(tensors[0])
            for nxt in tensors[1:]:
                nxt_f = nxt.float() if hasattr(nxt, "float") else float(nxt)
                acc = g * acc + (1.0 - g) * nxt_f
            if hasattr(tensors[-1], "to"):
                out[key] = acc.to(dtype=tensors[-1].dtype, device=tensors[-1].device)
            else:
                out[key] = acc
        return out

    # Norm-matched JEPA-GDN-Ortho modes (`jepa_gdn_ortho_norm` / `jepa_gdn_ortho_sym_norm`).
    import torch

    keys = list(present[-1].keys())
    out = {}
    for key in keys:
        tensors = [s[key] for s in present if key in s and s[key] is not None]
        if not tensors:
            continue
        ref = tensors[-1]
        if not hasattr(ref, "shape"):
            # Scalar fallback: order-invariant arithmetic mean.
            out[key] = float(sum(float(x) for x in tensors) / len(tensors))
            continue
        if len(tensors) == 1:
            out[key] = ref.clone()
            continue

        w_t = s_warm.get(key) if isinstance(s_warm, Mapping) else None
        s_mats_and_shapes = [_as_head_matrices(t, device=ref.device) for t in tensors]
        orig_shape = s_mats_and_shapes[-1][1]
        if w_t is not None and hasattr(w_t, "shape"):
            w_mat, _ = _as_head_matrices(w_t, device=ref.device)
        else:
            w_mat = torch.zeros_like(s_mats_and_shapes[0][0])

        deltas = [s_mat - w_mat for s_mat, _ in s_mats_and_shapes]  # list of [H, D]
        if eff_mode == "jepa_gdn_ortho_norm":
            delta_raw = _gs_orthogonalize_sum(deltas, eps=eps)
        else:
            delta_raw = _lowdin_sym_orthogonalize_sum(deltas, eps=eps)

        # Per-head Frobenius norm matching to mean single-brick ||ΔS_i||_F (eliminates sqrt(K) growth).
        target_norm = torch.stack(
            [torch.linalg.norm(d, dim=-1, keepdim=True) for d in deltas],
            dim=0,
        ).mean(dim=0)  # [H, 1]
        cur_norm = torch.linalg.norm(delta_raw, dim=-1, keepdim=True)  # [H, 1]
        scale = torch.where(
            cur_norm > eps,
            target_norm / cur_norm.clamp(min=eps),
            torch.zeros_like(cur_norm),
        )
        delta_comp = delta_raw * scale
        composed = (w_mat + delta_comp).reshape(orig_shape)
        out[key] = composed.to(dtype=ref.dtype, device=ref.device)
    return out


def extract_model_rope_inv_freq(model: Any) -> Optional[Any]:
    """Best-effort extraction of exact `inv_freq` from a live Hugging Face `transformers` model."""
    candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        model,
    ]
    for obj in candidates:
        if obj is None:
            continue
        rotary = getattr(obj, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq"):
            inv = getattr(rotary, "inv_freq")
            if inv is not None:
                return inv
        layers = getattr(obj, "layers", None)
        if layers and len(layers) > 0:
            attn = getattr(layers[0], "self_attn", None)
            rotary = getattr(attn, "rotary_emb", None) if attn is not None else None
            if rotary is not None and hasattr(rotary, "inv_freq"):
                inv = getattr(rotary, "inv_freq")
                if inv is not None:
                    return inv
    return None


class KVArchAdapter(ABC):
    """Abstract base class for pluggable model/KV architecture adapters."""

    @abstractmethod
    def capabilities(self) -> ArchCapabilities:
        """Return the declarative capability & geometry manifest for this architecture."""

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "KVArchAdapter":
        """Optionally specialize geometry (head_dim, rotary_dim, rope_theta, inv_freq) from a live HF config/model."""
        return self

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        """Relocate a brick's K tensor `[B, H_kv, S, D]` by `delta_pos = new_start - orig_start`.

        Default implementation is a no-op (exact for `NoPE` and `RelativeBias` architectures).
        RoPE/MRoPE/IMRoPE subclasses override this to apply exact orthogonal key rotation.
        """
        del delta_pos, layer_idx, apply_relocation
        return k

    def compose_bricks(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        compose_mode: Optional[str] = None,
        gamma: float = 0.65,
        s_warm: Optional[dict[str, Any]] = None,
        apply_positional_relocation: bool = True,
        device: Any = None,
    ) -> tuple[list[Optional[tuple[Any, Any]]], Optional[dict[str, Any]], Optional[dict[str, Any]], dict[str, Any]]:
        """Assemble an ordered sequence of `BrickKVPayload`s into a single live KV + state view.

        Returns `(composed_kv_layers, composed_recurrent_state, composed_local_state, telemetry)`.
        """
        import torch  # Optional runtime import (PyTorch backend only)

        if not bricks:
            return [], None, None, {"total_tokens": 0, "rotated_bricks": 0, "relocation_skipped": False}

        caps = self.capabilities()
        n_layers = max(len(b.kv_layers) for b in bricks)
        eff_mode = compose_mode or caps.default_compose_mode

        layer_ks: list[list[Any]] = [[] for _ in range(n_layers)]
        layer_vs: list[list[Any]] = [[] for _ in range(n_layers)]

        cursor = 0
        rotated_bricks = 0
        brick_spans: list[dict[str, Any]] = []
        for brick in bricks:
            n_tok = brick.n_tokens
            delta_pos = cursor - brick.orig_pos_offset
            did_rotate = bool(apply_positional_relocation and caps.needs_key_rotation and delta_pos != 0)
            if did_rotate:
                rotated_bricks += 1
            for layer_idx in range(n_layers):
                pair = brick.kv_layers[layer_idx] if layer_idx < len(brick.kv_layers) else None
                if pair is None:
                    continue
                k, v = pair
                if device is not None:
                    k = k.to(device=device, non_blocking=True)
                    v = v.to(device=device, non_blocking=True)
                if did_rotate:
                    k = self.relocate_key_tensor(
                        k,
                        delta_pos=delta_pos,
                        layer_idx=layer_idx,
                        apply_relocation=True,
                    )
                layer_ks[layer_idx].append(k)
                layer_vs[layer_idx].append(v)
            brick_spans.append({
                "brick_id": brick.brick_id,
                "orig_pos_offset": brick.orig_pos_offset,
                "mounted_start": cursor,
                "mounted_end": cursor + n_tok,
                "n_tokens": n_tok,
                "delta_pos": delta_pos,
                "rotated": did_rotate,
            })
            cursor += n_tok

        composed_kv: list[Optional[tuple[Any, Any]]] = []
        for layer_idx in range(n_layers):
            if not layer_ks[layer_idx]:
                composed_kv.append(None)
            elif len(layer_ks[layer_idx]) == 1:
                composed_kv.append((layer_ks[layer_idx][0].clone(), layer_vs[layer_idx][0].clone()))
            else:
                composed_kv.append((
                    torch.cat(layer_ks[layer_idx], dim=-2),
                    torch.cat(layer_vs[layer_idx], dim=-2),
                ))

        composed_rec = self.compose_recurrent_state(bricks, mode=eff_mode, gamma=gamma, s_warm=s_warm)
        mounted_positions = [int(s["mounted_start"]) for s in brick_spans]
        composed_local = self.compose_local_state(
            bricks,
            total_tokens=cursor,
            mounted_positions=mounted_positions,
            apply_relocation=apply_positional_relocation,
            device=device,
        )
        telemetry = {
            "arch_id": caps.arch_id,
            "positional_strategy": caps.positional_strategy.value,
            "state_strategy": caps.state_strategy.value,
            "needs_key_rotation": caps.needs_key_rotation,
            "apply_positional_relocation": bool(apply_positional_relocation),
            "compose_mode": eff_mode,
            "total_tokens": cursor,
            "n_bricks": len(bricks),
            "rotated_bricks": rotated_bricks,
            "brick_spans": brick_spans,
        }
        return composed_kv, composed_rec, composed_local, telemetry

    def compose_recurrent_state(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        mode: str = "naive_last",
        gamma: float = 0.65,
        s_warm: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Compose optional recurrent states across bricks (default: `compose_recurrent_tensors`)."""
        return compose_recurrent_tensors(
            [b.recurrent_state for b in bricks],
            mode=mode,
            gamma=gamma,
            s_warm=s_warm,
        )

    def compose_local_state(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        total_tokens: int = 0,
        mounted_positions: Optional[Sequence[int]] = None,
        apply_relocation: bool = True,
        device: Any = None,
    ) -> Optional[dict[str, Any]]:
        """Compose optional local sliding-window / short-conv / QSA indexer states."""
        del total_tokens, mounted_positions, apply_relocation
        for b in reversed(bricks):
            if b.local_state:
                out: dict[str, Any] = {}
                for k, v in b.local_state.items():
                    if device is not None and hasattr(v, "to"):
                        out[k] = v.to(device=device, non_blocking=True)
                    elif hasattr(v, "clone"):
                        out[k] = v.clone()
                    else:
                        out[k] = v
                return out
        return None

    def strip_nonfinal_state_allowed(self, tokens_before_query: int) -> bool:
        """Whether a brick's sequential state can be dropped (`strip_state=True`) when not final."""
        caps = self.capabilities()
        if caps.state_strategy == StateStrategy.NONE:
            return True
        if caps.state_strategy == StateStrategy.SLIDING_RING_SCONV:
            return tokens_before_query >= max(1, caps.local_window_tokens)
        return True

    def estimate_kv_bytes_per_token(self, n_kv_heads: Optional[int] = None, dtype_bytes: int = 2) -> int:
        """Approximate KV cache bytes per token across stored attention layers."""
        caps = self.capabilities()
        if caps.kv_bytes_per_page and caps.page_tokens > 0:
            return max(1, caps.kv_bytes_per_page // caps.page_tokens)
        layers = max(1, caps.num_global_layers + caps.num_local_layers)
        heads = n_kv_heads or 8
        return layers * 2 * heads * caps.head_dim * dtype_bytes


def config_get(config: Any, *names: str, default: Any = None) -> Any:
    """Safely read nested or attribute/dict keys from an HF `PretrainedConfig` or plain dict."""
    if config is None:
        return default
    sources = [config]
    text_cfg = config.get("text_config") if isinstance(config, Mapping) else getattr(config, "text_config", None)
    if text_cfg is not None:
        sources.insert(0, text_cfg)
    for src in sources:
        for name in names:
            if isinstance(src, Mapping) and name in src and src[name] is not None:
                return src[name]
            try:
                val = getattr(src, name, None)
            except Exception:
                # Transformers 5.26+ heterogeneous configs (e.g. Gemma4TextConfig) raise
                # `AmbiguousGlobalPerLayerAttributeError` on direct global attribute access.
                val = getattr(src, "__dict__", {}).get(name)
            if val is not None:
                return val
    return default
