"""Reference Production Architecture Adapter: Qwen4-35B-A3B (`30` GDN + `10` QSA Sparse, MRoPE)."""
from __future__ import annotations

from typing import Any

from .base import ArchCapabilities, KVArchAdapter, PositionalStrategy, StateStrategy
from .rope_standard import apply_neox_rope_delta

QWEN4_HEAD_DIM: int = 256
QWEN4_ROTARY_DIM: int = 64
QWEN4_ROPE_THETA: float = 1e7
QWEN4_PAGE_TOKENS: int = 64
# 10 QSA layers * (64 tok * 2 KV heads * 256 dim * 2 [K+V FP8] + 16 compressed * 128 * 2 BF16)
QWEN4_KV_BYTES_PER_PAGE: int = 10 * (64 * 2 * 256 * 2 + 16 * 128 * 2)


class Qwen4GDNMRoPEAdapter(KVArchAdapter):
    """Calibrated production reference adapter for Qwen4-35B-A3B (Helios SM120 + llama.cpp + HF)."""

    def capabilities(self) -> ArchCapabilities:
        return ArchCapabilities(
            arch_id="qwen4_gdn_mrope",
            display_name="Qwen4-35B-A3B (30 GDN + 10 QSA Sparse, MRoPE)",
            family="qwen4",
            positional_strategy=PositionalStrategy.MROPE,
            state_strategy=StateStrategy.GDN_RECURRENT,
            page_tokens=QWEN4_PAGE_TOKENS,
            head_dim=QWEN4_HEAD_DIM,
            rotary_dim=QWEN4_ROTARY_DIM,
            rope_theta=QWEN4_ROPE_THETA,
            num_global_layers=10,
            num_local_layers=0,
            num_recurrent_layers=30,
            logical_layer_visits=40,
            kv_bytes_per_page=QWEN4_KV_BYTES_PER_PAGE,
            chat_format="chatml",
            thinking_open="<think>",
            thinking_close="</think>",
            default_compose_mode="decay_blend",
            sampling_defaults={
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
            },
            supported_backends=("helios", "llama_cpp", "transformers"),
            notes="Calibrated KVLink reference; partial MRoPE rotates dims [0..64) on text tokens identically to NeoX.",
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
            rotary_dim=QWEN4_ROTARY_DIM,
            rope_theta=QWEN4_ROPE_THETA,
        )
