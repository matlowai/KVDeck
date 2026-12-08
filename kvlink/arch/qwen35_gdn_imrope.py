"""Architecture #2 Adapter: Qwen3.8-27B (`qwen35` Dense Hybrid: 48 GDN + 16 Full-Attn, IMRoPE)."""
from __future__ import annotations

from typing import Any

from .base import ArchCapabilities, KVArchAdapter, PositionalStrategy, StateStrategy
from .rope_standard import apply_neox_rope_delta


class Qwen35GDNIMRoPEAdapter(KVArchAdapter):
    """Dense hybrid adapter for Qwen3.8-27B (`qwen35`: 48 GDN + 16 Full-Attn, IMRoPE n_rot=64)."""

    def capabilities(self) -> ArchCapabilities:
        return ArchCapabilities(
            arch_id="qwen35_gdn_imrope",
            display_name="Qwen3.8-27B Dense Hybrid (48 GDN + 16 Full-Attn, IMRoPE)",
            family="qwen35",
            positional_strategy=PositionalStrategy.IMROPE,
            state_strategy=StateStrategy.GDN_RECURRENT,
            page_tokens=64,
            head_dim=256,
            rotary_dim=64,
            rope_theta=1e7,
            num_global_layers=16,
            num_local_layers=0,
            num_recurrent_layers=48,
            logical_layer_visits=64,
            chat_format="chatml",
            thinking_open="<think>",
            thinking_close="</think>",
            default_compose_mode="decay_blend",
            sampling_defaults={
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
            },
            supported_backends=("llama_cpp", "transformers"),
            notes="IMRoPE sections [11, 11, 10, 0] reduce identically to NeoX on text tokens (verified Stage 31B/31C).",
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
            rotary_dim=64,
            rope_theta=1e7,
        )
