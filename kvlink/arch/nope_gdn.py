"""Architecture #4 Adapter: Olmicro 2.7B (`allenai/olmicro-2.7b-base`, NoPE + GDN + Global Attn).

Key KVLink properties:
  - NoPE (No Positional Encoding): physical KV pages require ZERO positional rotation when
    reordered or mounted into differently ordered agent contexts (`needs_key_rotation == False`).
  - Hybrid 24 Gated DeltaNet recurrent + 6 global attention layers: composes GDN recurrent
    states via `naive_zero`, `naive_last`, or normalized `decay_blend(gamma)`.
  - Compact 2.7B footprint (~5.4 GB BF16): ideal for public Hugging Face Spaces running on
    standard hosted GPUs (T4 / L4 / A10G / ZeroGPU) via `TransformersKVAdapter`.
"""
from __future__ import annotations

from typing import Any

from .base import (
    ArchCapabilities,
    KVArchAdapter,
    PositionalStrategy,
    StateStrategy,
    config_get,
)


class OlmicroNoPEGDNAdapter(KVArchAdapter):
    """Zero-rotation NoPE + GDN hybrid adapter for Ai2 Olmicro 2.7B."""

    def __init__(
        self,
        *,
        head_dim: int = 128,
        num_global_layers: int = 6,
        num_recurrent_layers: int = 24,
        page_tokens: int = 64,
    ) -> None:
        self._head_dim = int(head_dim)
        self._num_global_layers = int(num_global_layers)
        self._num_recurrent_layers = int(num_recurrent_layers)
        self._page_tokens = int(page_tokens)

    def capabilities(self) -> ArchCapabilities:
        total = self._num_global_layers + self._num_recurrent_layers
        return ArchCapabilities(
            arch_id="olmicro_nope_gdn",
            display_name="Olmicro 2.7B (NoPE + Gated DeltaNet)",
            family="olmicro",
            positional_strategy=PositionalStrategy.NOPE,
            state_strategy=StateStrategy.GDN_RECURRENT,
            page_tokens=self._page_tokens,
            head_dim=self._head_dim,
            rotary_dim=0,
            rope_theta=0.0,
            num_global_layers=self._num_global_layers,
            num_local_layers=0,
            num_recurrent_layers=self._num_recurrent_layers,
            logical_layer_visits=total,
            chat_format="chatml",
            default_compose_mode="decay_blend",
            sampling_defaults={"temperature": 0.7, "top_p": 0.95},
            supported_backends=("transformers",),
            notes=(
                "NoPE eliminates key rotation completely (same physical KV pages mount at any "
                "position without copying/rotating); GDN recurrent state composes via decay_blend/naive_last."
            ),
        )

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "OlmicroNoPEGDNAdapter":
        del model
        if config is None:
            return self
        head_dim = config_get(config, "head_dim", default=None)
        if head_dim is None:
            hidden = config_get(config, "hidden_size", default=None)
            n_heads = config_get(config, "num_attention_heads", default=None)
            head_dim = (int(hidden) // int(n_heads)) if (hidden and n_heads) else self._head_dim
        total_layers = int(config_get(config, "num_hidden_layers", default=30))
        layer_types = config_get(config, "layer_types", default=None)
        if isinstance(layer_types, (list, tuple)) and len(layer_types) == total_layers:
            n_rec = sum(1 for t in layer_types if "delta" in str(t).lower() or "linear" in str(t).lower() or "gdn" in str(t).lower())
            n_glob = total_layers - n_rec
        else:
            n_glob = self._num_global_layers
            n_rec = max(0, total_layers - n_glob)
        return OlmicroNoPEGDNAdapter(
            head_dim=int(head_dim),
            num_global_layers=n_glob,
            num_recurrent_layers=n_rec,
            page_tokens=self._page_tokens,
        )

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        # NoPE: zero positional transformation needed at any target position!
        del delta_pos, layer_idx, apply_relocation
        return k
