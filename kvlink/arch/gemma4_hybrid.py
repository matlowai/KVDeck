"""Pluggable Architecture Adapter #5 (Rank #2 Pure-Attention): Gemma 4 Hybrid SWA + Proportional RoPE.

Critical geometric invariants (verified against `hyperflare-recipes/recipes/gemma4`):
  1. 100% Pure Attention (`sliding_attention` + `full_attention`): ZERO GDN recurrent state,
     ZERO short-convs, ZERO cyclic ring-buffer state (`STATE_ROWS` is partial pages + metadata only).
  2. Dual per-layer geometry:
       - Sliding layers: `head_dim = 256` (default/proportional RoPE from `rope_parameters["sliding_attention"]`).
       - Global full-attention layers: `global_head_dim = 512` with **proportional RoPE**
         (`inv_freq = cat([rotated(R), zeros(D/2 - R)]) / factor`).
  3. **CRITICAL D/2-STRIDE PAIRING:** `apply_rotary_pos_emb` splits K at `D // 2` (`x[p]` pairs
     with `x[p + D/2]`), NOT at `R`! Rotating `[0..2R)` with `StandardRoPEAdapter` silently
     corrupts every Gemma 4 global layer. `apply_proportional_rope_delta` splits at `D // 2`
     and rotates ONLY active indices where `inv_freq != 0`, leaving passive dims bit-identical!
"""
from __future__ import annotations

from typing import Any, Optional

from .base import ArchCapabilities, KVArchAdapter, PositionalStrategy, StateStrategy, config_get

GEMMA4_PAGE_TOKENS: int = 128


def build_proportional_inv_freq(
    head_dim: int,
    *,
    rope_theta: float = 1_000_000.0,
    partial_rotary_factor: float = 1.0,
    factor: float = 1.0,
    device: Any = None,
) -> Any:
    """Build exact Gemma 4 `D // 2` inverse frequency vector (zero-padded for unrotated tail)."""
    import torch  # type: ignore[import-not-found]

    half_d = head_dim // 2
    rotary_dim = int(round(head_dim * float(partial_rotary_factor)))
    rotary_dim = max(0, min(head_dim, rotary_dim - (rotary_dim % 2)))
    half_rot = rotary_dim // 2

    inv = torch.zeros(half_d, dtype=torch.float32, device=device)
    if half_rot > 0:
        # Gemma 4 proportional RoPE exponent denominator is `head_dim` (not `rotary_dim`)!
        idx = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
        freqs = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))
        inv[:half_rot] = freqs / max(1e-6, float(factor))
    return inv


def apply_proportional_rope_delta(
    k: Any,
    delta_pos: int,
    *,
    inv_freq: Any,
) -> Any:
    """Apply exact orthogonal Gemma 4 `D/2`-stride proportional RoPE shift `R(delta_pos)`.

    Splits `k` (`[..., head_dim]`) cleanly into `left = k[..., :D//2]` and `right = k[..., D//2:]`,
    rotates ONLY indices where `inv_freq != 0` by `theta = delta_pos * inv_freq`, and leaves
    indices where `inv_freq == 0` bit-identical (`cos=1, sin=0`).
    """
    if delta_pos == 0:
        return k
    import torch  # type: ignore[import-not-found]

    head_dim = int(k.shape[-1])
    half_d = head_dim // 2
    inv = inv_freq.to(device=k.device, dtype=torch.float32)
    if int(inv.shape[-1]) != half_d:
        raise ValueError(f"Gemma 4 proportional inv_freq len={inv.shape[-1]} != head_dim//2={half_d}")

    orig_dtype = k.dtype
    angles = float(delta_pos) * inv
    cos = torch.cos(angles).view(*([1] * (k.ndim - 1)), half_d)
    sin = torch.sin(angles).view(*([1] * (k.ndim - 1)), half_d)
    # Guarantee exact bitwise identity on unrotated dims (`inv_freq == 0`)
    active = (inv != 0).view(*([1] * (k.ndim - 1)), half_d)

    left = k[..., :half_d].to(torch.float32)
    right = k[..., half_d:].to(torch.float32)
    rot_left = torch.where(active, left * cos - right * sin, left)
    rot_right = torch.where(active, right * cos + left * sin, right)
    return torch.cat([rot_left, rot_right], dim=-1).to(orig_dtype)


class Gemma4HybridAdapter(KVArchAdapter):
    """Pure-attention Gemma 4 adapter supporting dual SWA/Global `D/2`-stride proportional RoPE."""

    def __init__(
        self,
        *,
        head_dim: int = 256,
        global_head_dim: int = 512,
        num_layers: int = 30,
        sliding_window: int = 1024,
        swa_theta: float = 10_000.0,
        global_theta: float = 1_000_000.0,
        global_partial_rotary_factor: float = 0.25,
        layer_types: Optional[list[str]] = None,
    ) -> None:
        self._head_dim = int(head_dim)
        self._global_head_dim = int(global_head_dim)
        self._num_layers = int(num_layers)
        self._sliding_window = int(sliding_window)
        self._swa_theta = float(swa_theta)
        self._global_theta = float(global_theta)
        self._global_partial = float(global_partial_rotary_factor)
        self._layer_types: list[str] = list(layer_types or [])
        self._layer_inv_freq: dict[int, Any] = {}
        self._swa_factor: float = 1.0
        self._global_factor: float = 1.0
        self._swa_partial: float = 1.0

    def configure_from_hf(self, config: Any, model: Any = None) -> "Gemma4HybridAdapter":
        del model
        if config is None:
            return self
        tc = getattr(config, "text_config", config)
        plc = getattr(tc, "per_layer_config", None)
        if plc is not None:
            try:
                swa_cfg = plc["sliding_attention"]
                if getattr(swa_cfg, "head_dim", None):
                    self._head_dim = int(swa_cfg.head_dim)
            except Exception:
                pass
            try:
                full_cfg = plc["full_attention"]
                if getattr(full_cfg, "head_dim", None):
                    self._global_head_dim = int(full_cfg.head_dim)
            except Exception:
                pass
        self._head_dim = int(config_get(tc, "head_dim", default=self._head_dim) or self._head_dim)
        self._global_head_dim = int(
            config_get(tc, "global_head_dim", default=self._global_head_dim) or self._global_head_dim
        )
        self._num_layers = int(config_get(tc, "num_hidden_layers", default=self._num_layers) or self._num_layers)
        self._sliding_window = int(
            config_get(tc, "sliding_window", default=self._sliding_window) or self._sliding_window
        )
        ltypes = config_get(tc, "layer_types", default=None)
        if isinstance(ltypes, (list, tuple)):
            self._layer_types = [str(x) for x in ltypes]
        rp = config_get(tc, "rope_parameters", default=None)
        if isinstance(rp, dict):
            swa_rp = rp.get("sliding_attention") or {}
            full_rp = rp.get("full_attention") or {}
            if isinstance(swa_rp, dict):
                if swa_rp.get("rope_theta") is not None:
                    self._swa_theta = float(swa_rp["rope_theta"])
                if swa_rp.get("partial_rotary_factor") is not None:
                    self._swa_partial = float(swa_rp["partial_rotary_factor"])
                if swa_rp.get("factor") is not None:
                    self._swa_factor = float(swa_rp["factor"])
            if isinstance(full_rp, dict):
                if full_rp.get("rope_theta") is not None:
                    self._global_theta = float(full_rp["rope_theta"])
                if full_rp.get("partial_rotary_factor") is not None:
                    self._global_partial = float(full_rp["partial_rotary_factor"])
                if full_rp.get("factor") is not None:
                    self._global_factor = float(full_rp["factor"])
        self._layer_inv_freq.clear()
        return self

    def is_global_layer(self, layer_idx: int) -> bool:
        if 0 <= layer_idx < len(self._layer_types):
            return self._layer_types[layer_idx] == "full_attention"
        return (layer_idx + 1) % 6 == 0

    def capabilities(self) -> ArchCapabilities:
        n_glob = sum(1 for i in range(self._num_layers) if self.is_global_layer(i))
        n_loc = max(0, self._num_layers - n_glob)
        return ArchCapabilities(
            arch_id="gemma4_hybrid_prop_rope",
            display_name="Gemma 4 (Pure Attn SWA + D/2-Stride Proportional RoPE)",
            family="gemma4",
            positional_strategy=PositionalStrategy.ROPE_PROPORTIONAL,
            state_strategy=StateStrategy.NONE,
            page_tokens=GEMMA4_PAGE_TOKENS,
            head_dim=self._global_head_dim,
            rotary_dim=int(round(self._global_head_dim * self._global_partial)),
            rope_theta=self._global_theta,
            num_global_layers=n_glob,
            num_local_layers=n_loc,
            num_recurrent_layers=0,
            local_window_tokens=self._sliding_window,
            logical_layer_visits=self._num_layers,
            chat_format="generic",
            thinking_open="<|thought|>",
            thinking_close="<|/thought|>",
            default_compose_mode="naive_last",
            supported_backends=("transformers", "helios", "llama_cpp"),
            notes="100% pure attention (0 GDN/short-conv); uses exact D/2-stride proportional RoPE on global layers.",
        )

    def _get_inv_freq(self, layer_idx: int, head_dim: int, device: Any) -> Any:
        is_glob = self.is_global_layer(layer_idx)
        key = (layer_idx, head_dim, str(device))
        if key not in self._layer_inv_freq:
            if is_glob:
                self._layer_inv_freq[key] = build_proportional_inv_freq(
                    head_dim,
                    rope_theta=self._global_theta,
                    partial_rotary_factor=self._global_partial,
                    factor=self._global_factor,
                    device=device,
                )
            else:
                self._layer_inv_freq[key] = build_proportional_inv_freq(
                    head_dim,
                    rope_theta=self._swa_theta,
                    partial_rotary_factor=self._swa_partial,
                    factor=self._swa_factor,
                    device=device,
                )
        return self._layer_inv_freq[key]

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        if not apply_relocation or delta_pos == 0:
            return k
        inv = self._get_inv_freq(layer_idx, int(k.shape[-1]), k.device)
        return apply_proportional_rope_delta(k, delta_pos, inv_freq=inv)
