"""Standard NeoX split-half RoPE adapter (Llama, Qwen2/2.5/3, Gemma, Mistral, Phi, etc.).

Applies exact orthogonal position-delta rotation `R(delta_pos)` strictly to the rotary
dimensions `[0..rotary_dim)` of stored K tensors `[B, H_kv, S, D]` in float32, preserving
the original tensor dtype and leaving any NoPE tail `[rotary_dim..D)` untouched.

Automatically extracts live `rotary_emb.inv_freq` from a Hugging Face model when attached
(capturing Llama-3 smooth frequency scaling, YaRN, LongRoPE, and custom `rope_theta`
verbatim without duplicating `attention_scaling`).
"""
from __future__ import annotations

from typing import Any, Optional

from .base import (
    ArchCapabilities,
    KVArchAdapter,
    PositionalStrategy,
    StateStrategy,
    config_get,
    extract_model_rope_inv_freq,
)


def rotate_half(x: Any) -> Any:
    """Split-half NeoX rotation matching Hugging Face `transformers` `rotate_half`."""
    import torch

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def compute_neox_inv_freq(
    rotary_dim: int,
    rope_theta: float = 1_000_000.0,
    rope_scaling: Optional[dict[str, Any]] = None,
    *,
    device: Any = None,
) -> Any:
    """Compute NeoX inverse frequencies (including optional linear or Llama-3 smooth scaling)."""
    import math
    import torch

    idx = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (float(rope_theta) ** (idx / float(rotary_dim)))
    if not isinstance(rope_scaling, dict):
        return inv_freq
    rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "default").lower()
    if rtype == "linear":
        factor = float(rope_scaling.get("factor", 1.0))
        if factor > 0:
            inv_freq = inv_freq / factor
    elif rtype == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_f = float(rope_scaling.get("low_freq_factor", 1.0))
        high_f = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192))
        low_wavelen = old_ctx / low_f
        high_wavelen = old_ctx / high_f
        wavelen = 2.0 * math.pi / inv_freq
        inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (old_ctx / wavelen - low_f) / max(1e-6, high_f - low_f)
        smoothed = (1.0 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        inv_freq = torch.where(is_medium, smoothed, inv_freq_llama)
    return inv_freq


def apply_neox_rope_delta(
    k: Any,
    delta_pos: int,
    *,
    rotary_dim: int,
    rope_theta: float = 1_000_000.0,
    inv_freq: Any = None,
    rope_scaling: Optional[dict[str, Any]] = None,
) -> Any:
    """Apply exact `R(delta_pos)` shift to key tensor `k` of shape `[..., S, head_dim]`."""
    import torch

    if delta_pos == 0 or rotary_dim <= 0:
        return k
    head_dim = k.shape[-1]
    eff_rot = min(int(rotary_dim), int(head_dim))
    if eff_rot <= 0 or eff_rot % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer <= head_dim ({head_dim}), got {rotary_dim}")

    if inv_freq is not None:
        freqs_base = inv_freq.to(device=k.device, dtype=torch.float32)
        if freqs_base.numel() * 2 != eff_rot:
            freqs_base = compute_neox_inv_freq(eff_rot, rope_theta, rope_scaling, device=k.device)
    else:
        freqs_base = compute_neox_inv_freq(eff_rot, rope_theta, rope_scaling, device=k.device)

    angles = float(delta_pos) * freqs_base  # [eff_rot // 2]
    emb = torch.cat((angles, angles), dim=-1)  # [eff_rot]
    cos = torch.cos(emb)
    sin = torch.sin(emb)
    while cos.ndim < k.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    orig_dtype = k.dtype
    k_rot = k[..., :eff_rot].to(torch.float32)
    k_rot_shifted = (k_rot * cos) + (rotate_half(k_rot) * sin)
    k_rot_shifted = k_rot_shifted.to(orig_dtype)
    if eff_rot == head_dim:
        return k_rot_shifted
    return torch.cat((k_rot_shifted, k[..., eff_rot:]), dim=-1)


class StandardRoPEAdapter(KVArchAdapter):
    """Generic NeoX RoPE adapter for standard HF Transformers causal LMs."""

    def __init__(
        self,
        *,
        arch_id: str = "rope_standard",
        display_name: str = "Standard RoPE Transformer (Llama / Qwen / Gemma / Mistral)",
        family: str = "rope_transformer",
        head_dim: int = 128,
        rotary_dim: Optional[int] = None,
        rope_theta: float = 1_000_000.0,
        num_layers: int = 32,
        page_tokens: int = 64,
        chat_format: str = "chatml",
        rope_scaling: Optional[dict[str, Any]] = None,
        inv_freq: Any = None,
    ) -> None:
        self._arch_id = arch_id
        self._display_name = display_name
        self._family = family
        self._head_dim = int(head_dim)
        self._rotary_dim = int(rotary_dim) if rotary_dim is not None else int(head_dim)
        self._rope_theta = float(rope_theta)
        self._num_layers = int(num_layers)
        self._page_tokens = int(page_tokens)
        self._chat_format = chat_format
        self._rope_scaling = dict(rope_scaling) if isinstance(rope_scaling, dict) else None
        self._inv_freq = inv_freq

    def capabilities(self) -> ArchCapabilities:
        return ArchCapabilities(
            arch_id=self._arch_id,
            display_name=self._display_name,
            family=self._family,
            positional_strategy=PositionalStrategy.ROPE_NEOX,
            state_strategy=StateStrategy.NONE,
            page_tokens=self._page_tokens,
            head_dim=self._head_dim,
            rotary_dim=self._rotary_dim,
            rope_theta=self._rope_theta,
            num_global_layers=self._num_layers,
            num_local_layers=0,
            num_recurrent_layers=0,
            logical_layer_visits=self._num_layers,
            chat_format=self._chat_format,
            default_compose_mode="naive_last",
            sampling_defaults={"temperature": 0.7, "top_p": 0.95},
            supported_backends=("transformers", "llama_cpp"),
            notes="Exact orthogonal NeoX RoPE K-shift R(delta_pos); auto-extracts live inv_freq from HF models.",
        )

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "StandardRoPEAdapter":
        hidden = config_get(config, "hidden_size", default=None)
        n_heads = config_get(config, "num_attention_heads", default=None)
        head_dim = config_get(config, "head_dim", default=None)
        if head_dim is None and hidden and n_heads:
            head_dim = int(hidden) // int(n_heads)
        if head_dim is None:
            head_dim = self._head_dim

        rp = config_get(config, "rope_parameters", default=None)
        partial = config_get(config, "partial_rotary_factor", default=None)
        if partial is None and isinstance(rp, dict):
            partial = rp.get("partial_rotary_factor")
        rotary_dim = int(round(int(head_dim) * float(1.0 if partial is None else partial)))
        raw_theta = config_get(config, "rope_theta", default=None)
        if raw_theta is None and isinstance(rp, dict):
            raw_theta = rp.get("rope_theta")
        rope_theta = float(self._rope_theta if raw_theta is None else raw_theta)
        rope_scaling = config_get(config, "rope_scaling", default=self._rope_scaling)
        num_layers = int(config_get(config, "num_hidden_layers", default=self._num_layers))
        mtype = str(config_get(config, "model_type", default="") or "").lower()
        chat_fmt = "llama3" if "llama" in mtype else "chatml"
        inv_freq = extract_model_rope_inv_freq(model) if model is not None else self._inv_freq
        return StandardRoPEAdapter(
            arch_id=self._arch_id,
            display_name=f"Standard RoPE ({mtype or 'transformer'})",
            family=mtype or self._family,
            head_dim=int(head_dim),
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            num_layers=num_layers,
            page_tokens=self._page_tokens,
            chat_format=chat_fmt,
            rope_scaling=rope_scaling,
            inv_freq=inv_freq,
        )

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        del layer_idx
        if not apply_relocation or delta_pos == 0:
            return k
        return apply_neox_rope_delta(
            k,
            delta_pos,
            rotary_dim=self._rotary_dim,
            rope_theta=self._rope_theta,
            inv_freq=self._inv_freq,
            rope_scaling=self._rope_scaling,
        )
