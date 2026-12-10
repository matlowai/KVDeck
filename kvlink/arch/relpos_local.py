"""Architecture #3 Adapter: Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, Bounded-Local + RelPos).

Source-verified geometry against `hyperflare_recipes/recipes/inkling2/{config,pool,recipe}.py`:
  - 24 physical layers with a 3-pass looped core (`core_start=6, core_end=18, num_passes=3`) ->
    48 independent logical layer visits (`0..5` prelude + `3x(6..17)` + `18..23` postlude).
  - 0 persistent Gated DeltaNet matrices (zero recurrent-state `decay_blend` risk).
  - Learned relative-position biases (`d_rel=16, rel_extent=1024`) -> ZERO RoPE key rotation!
  - 8 global attention layers stored in 128-token FP8 pages (`8 kv_heads x 128 head_dim = 16 KiB/tok`).
  - 40 bounded local layers (`window=1024`, `ring=window+PAGE_TOKENS=1152`) + `48 x 4` BF16
    short-convolutions (`sconv_kernel_size=4`, history=3) stored in `STATE_ROWS` (~98.4 MiB plain).

Crucial Helios / PyTorch relocation primitive:
  - Non-final bricks ending `>= 1024` tokens before the query lie completely outside every local
    layer's sliding window and can strip `STATE_ROWS` completely (keeping only the 8 global layers!).
  - For the final brick(s) within the `1024`-token window, position `p` occupies circular ring slot
    `p mod 1152` inside `STATE_ROWS`. Relocating a brick from `orig_end` to `new_end` requires
    cyclically rotating the `ring` slots via `remap_sliding_window_ring(...)`!
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .base import (
    ArchCapabilities,
    BrickKVPayload,
    KVArchAdapter,
    PositionalStrategy,
    SeamRepairPolicy,
    StateStrategy,
    config_get,
)

INKLING2_PAGE_TOKENS: int = 128
INKLING2_WINDOW_TOKENS: int = 1024
INKLING2_RING_TOKENS: int = INKLING2_WINDOW_TOKENS + INKLING2_PAGE_TOKENS  # 1152 = 9 * 128
# 8 global layers * 2 (K+V) * 128 tok * 8 kv_heads * 128 head_dim * 1 B (FP8) = 2,097,152 B/page
INKLING2_GLOBAL_KV_BYTES_PER_PAGE: int = 8 * 2 * INKLING2_PAGE_TOKENS * 8 * 128


def expand_inkling2_logical_visits(
    num_physical_layers: int = 24,
    local_physical_layers: Sequence[int] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
    ),
    *,
    core_start: int = 6,
    core_end: int = 18,
    num_passes: int = 3,
) -> tuple[list[tuple[int, int]], frozenset[int], frozenset[int]]:
    """Expand Inkling 2 Mini's looped core into independent logical cache visits.

    Mirrors `hyperflare_recipes/recipes/inkling2/config.py:TextConfig.visits` and `cache_config`.
    Returns `(visits, local_visit_ids, global_visit_ids)`.
    """
    local_set = frozenset(int(i) for i in local_physical_layers)
    visits: list[tuple[int, int]] = []
    for i in range(core_start):
        visits.append((i, 0))
    for p in range(num_passes):
        for i in range(core_start, core_end):
            visits.append((i, p))
    for i in range(core_end, num_physical_layers):
        visits.append((i, 0))
    local_visits = frozenset(v for v, (layer_id, _) in enumerate(visits) if layer_id in local_set)
    global_visits = frozenset(v for v in range(len(visits)) if v not in local_visits)
    return visits, local_visits, global_visits


def remap_sliding_window_ring(
    ring_tensor: Any,
    *,
    orig_end_pos: int,
    new_end_pos: int,
    window: int = INKLING2_WINDOW_TOKENS,
    ring_size: int = INKLING2_RING_TOKENS,
    seq_dim: int = -3,
) -> Any:
    """Cyclically remap an Inkling 2 local-layer ring buffer from `orig_end_pos` to `new_end_pos`.

    In `hyperflare_recipes/recipes/inkling2/pool.py`, position `p` occupies slot `p mod ring_size`
    inside each local layer's `[ring, kv_heads, head_dim]` (or `[..., ring, kv_heads, head_dim]`)
    continuation buffer. Shifting a brick's end position by `delta = new_end_pos - orig_end_pos`
    maps every valid window position `p_orig in [max(0, orig_end_pos - window), orig_end_pos)` to
    `p_new = p_orig + delta` at slot `p_new mod ring_size` — which is an exact cyclic roll by
    `delta mod ring_size` along `seq_dim`!
    """
    import torch

    if ring_tensor.shape[seq_dim] != ring_size:
        raise ValueError(
            f"Expected ring dimension size {ring_size} at dim {seq_dim}, got {ring_tensor.shape[seq_dim]}"
        )
    delta = int(new_end_pos) - int(orig_end_pos)
    shift = delta % int(ring_size)
    if shift == 0:
        return ring_tensor.clone()
    return torch.roll(ring_tensor, shifts=shift, dims=seq_dim)


class Inkling2RelPosLocalAdapter(KVArchAdapter):
    """Bounded-local + learned-relative-position adapter for Thinking Machines Inkling 2 Mini."""

    def __init__(
        self,
        *,
        head_dim: int = 128,
        num_physical_layers: int = 24,
        core_start: int = 6,
        core_end: int = 18,
        num_passes: int = 3,
        window: int = INKLING2_WINDOW_TOKENS,
        page_tokens: int = INKLING2_PAGE_TOKENS,
        short_conv_width: int = 4,
        seam_repair: SeamRepairPolicy = SeamRepairPolicy.NONE,
        seam_repair_tokens: int = 0,
    ) -> None:
        self._head_dim = int(head_dim)
        self._window = int(window)
        self._page_tokens = int(page_tokens)
        self._ring_size = self._window + self._page_tokens
        self._num_passes = int(num_passes)
        self._short_conv_width = int(short_conv_width)
        self._seam_repair = seam_repair
        self._seam_repair_tokens = int(seam_repair_tokens)
        visits, local_v, global_v = expand_inkling2_logical_visits(
            num_physical_layers=num_physical_layers,
            core_start=core_start,
            core_end=core_end,
            num_passes=num_passes,
        )
        self.visits = visits
        self.local_visit_ids = local_v
        self.global_visit_ids = global_v

    def capabilities(self) -> ArchCapabilities:
        return ArchCapabilities(
            arch_id="inkling2_local_relpos",
            display_name="Inkling 2 Mini (Bounded-Local + Learned RelPos, 3-Pass Loop)",
            family="inkling2",
            positional_strategy=PositionalStrategy.RELATIVE_BIAS,
            state_strategy=StateStrategy.SLIDING_RING_SCONV,
            page_tokens=self._page_tokens,
            head_dim=self._head_dim,
            rotary_dim=0,
            rope_theta=0.0,
            num_global_layers=len(self.global_visit_ids),
            num_local_layers=len(self.local_visit_ids),
            num_recurrent_layers=0,
            local_window_tokens=self._window,
            local_ring_tokens=self._ring_size,
            logical_layer_visits=len(self.visits),
            loop_passes=self._num_passes,
            short_conv_width=self._short_conv_width,
            kv_bytes_per_page=INKLING2_GLOBAL_KV_BYTES_PER_PAGE,
            chat_format="tml_v0",
            thinking_open="<|content_thinking|>",
            thinking_close="<|end_message|>",
            default_compose_mode="naive_last",
            default_seam_repair=self._seam_repair,
            sampling_defaults={"temperature": 1.0, "top_p": 1.0, "top_k": -1, "reasoning_effort": 0.9},
            supported_backends=("helios", "transformers", "llama_cpp"),
            notes=(
                "0 persistent GDN matrices; learned relative-position biases require 0 RoPE K rotation; "
                "non-final bricks (>1024t from tail) drop all 40 local rings and store only 8 global layers "
                "(16 KiB/tok FP8); final brick's local rings remap cyclically via pos mod 1152."
            ),
        )

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "Inkling2RelPosLocalAdapter":
        del model
        if config is None:
            return self
        head_dim = int(config_get(config, "head_dim", default=self._head_dim))
        n_layers = int(config_get(config, "num_hidden_layers", default=24))
        window = int(config_get(config, "sliding_window_size", default=self._window))
        sconv = int(config_get(config, "sconv_kernel_size", default=self._short_conv_width))
        loop_cfg = config_get(config, "loop_config", default=None) or {}
        if isinstance(loop_cfg, dict):
            c_start = int(loop_cfg.get("core_start", 6))
            c_end = int(loop_cfg.get("core_end", 18))
            n_passes = int(loop_cfg.get("num_passes", 3))
        else:
            c_start = int(getattr(loop_cfg, "core_start", 6))
            c_end = int(getattr(loop_cfg, "core_end", 18))
            n_passes = int(getattr(loop_cfg, "num_passes", 3))
        return Inkling2RelPosLocalAdapter(
            head_dim=head_dim,
            num_physical_layers=n_layers,
            core_start=c_start,
            core_end=c_end,
            num_passes=n_passes,
            window=window,
            page_tokens=self._page_tokens,
            short_conv_width=sconv,
            seam_repair=self._seam_repair,
            seam_repair_tokens=self._seam_repair_tokens,
        )

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        # Learned relative-position biases are computed at attention time: zero K rotation!
        del delta_pos, layer_idx, apply_relocation
        return k

    def compose_local_state(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        total_tokens: int = 0,
        mounted_positions: Optional[Sequence[int]] = None,
        apply_relocation: bool = True,
        device: Any = None,
    ) -> Optional[dict[str, Any]]:
        """Remap the final brick's local sliding-window rings to `total_tokens mod 1152`."""
        del mounted_positions
        if not bricks:
            return None
        last = bricks[-1]
        if not last.local_state:
            return None
        orig_end = last.orig_pos_offset + last.n_tokens
        out: dict[str, Any] = {}
        for name, val in last.local_state.items():
            if device is not None and hasattr(val, "to"):
                val = val.to(device=device, non_blocking=True)
            if (
                apply_relocation
                and hasattr(val, "shape")
                and (name.endswith(".key") or name.endswith(".value"))
                and val.ndim >= 3
                and val.shape[-3] == self._ring_size
            ):
                out[name] = remap_sliding_window_ring(
                    val,
                    orig_end_pos=orig_end,
                    new_end_pos=total_tokens,
                    window=self._window,
                    ring_size=self._ring_size,
                    seq_dim=-3,
                )
            else:
                out[name] = val.clone() if hasattr(val, "clone") else val
        return out
