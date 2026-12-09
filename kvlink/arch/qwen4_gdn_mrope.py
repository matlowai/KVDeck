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

    def compose_local_state(
        self,
        bricks: Any,
        *,
        total_tokens: int = 0,
        mounted_positions: Any = None,
        apply_relocation: bool = True,
        device: Any = None,
    ) -> Any:
        """Relocate and concatenate QSA compressed indexer keys (`comp_{L}_indexer`) + preserve tail conv/PLE."""
        del total_tokens
        if not bricks:
            return None
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:
            return super().compose_local_state(
                bricks, mounted_positions=mounted_positions, apply_relocation=apply_relocation, device=device
            )

        if mounted_positions is None:
            mounted_positions = []
            cur = 0
            for b in bricks:
                mounted_positions.append(cur)
                cur += int(getattr(b, "n_tokens", 0))

        out: dict[str, Any] = {}
        # 1. Copy non-compressed local states (GDN/PLE conv_states, compression_tails) from last present brick.
        for b in reversed(bricks):
            if b.local_state:
                for k, v in b.local_state.items():
                    if not k.startswith("comp_") or k.startswith("comp_tail_"):
                        if device is not None and hasattr(v, "to"):
                            out[k] = v.to(device=device, non_blocking=True)
                        else:
                            out[k] = v.clone() if hasattr(v, "clone") else v
                break

        # 2. Concatenate & MRoPE-shift QSA compressed indexer keys (`comp_{L}_{name}`) across all bricks!
        comp_keys: set[str] = set()
        for b in bricks:
            if b.local_state:
                for k in b.local_state:
                    if k.startswith("comp_") and not k.startswith("comp_tail_"):
                        comp_keys.add(k)

        for ck in sorted(comp_keys):
            parts = []
            for idx, b in enumerate(bricks):
                if not b.local_state or ck not in b.local_state:
                    continue
                t = b.local_state[ck]
                if t is None:
                    continue
                if device is not None and hasattr(t, "to"):
                    t = t.to(device=device, non_blocking=True)
                delta = int(mounted_positions[idx]) - int(b.orig_pos_offset)
                if apply_relocation and delta != 0 and t.ndim >= 3 and t.shape[-1] >= QWEN4_ROTARY_DIM:
                    # Handle both 3D `[B, n_groups, D]` and 4D `[B, H, n_groups, D]` QSA indexer tensors.
                    if t.ndim == 3:
                        t_rot = apply_neox_rope_delta(
                            t.unsqueeze(1),
                            delta,
                            rotary_dim=QWEN4_ROTARY_DIM,
                            rope_theta=QWEN4_ROPE_THETA,
                        ).squeeze(1)
                    else:
                        t_rot = apply_neox_rope_delta(
                            t,
                            delta,
                            rotary_dim=QWEN4_ROTARY_DIM,
                            rope_theta=QWEN4_ROPE_THETA,
                        )
                    parts.append(t_rot)
                else:
                    parts.append(t.clone())
            if parts:
                out[ck] = torch.cat(parts, dim=-2)

        return out or None
