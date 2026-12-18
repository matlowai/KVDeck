"""Architecture Adapter: Mistral 5 / NemoChonk Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).

Key KVDeck properties:
  - 100% Pure NoPE (`PositionalStrategy.NOPE`, `rotary_dim == 0`, `needs_key_rotation == False`):
    all 8 Sparse MQA target layers (`16` Q heads, `1` KV head, `head_dim = 256`, FP8 E4M3 with
    block-128 FP32 scales), all planar FP8 DSA Lightning Indexer `index_k` planes (`4` heads,
    `head_dim = 128`, `topk = 2048`, `INDEX_132`), and all optional depth-3 MTP BF16 KV + FP8
    index planes require ZERO positional rotation when bricks are reordered or mounted!
  - 32 Gated DeltaProduct (GDP) recurrent layers (`24` heads, `v_head_dim = 64`,
    `qk_head_dim = 128`, `num_householder = 3`, `conv_kernel_size = 4`): FP32 associative
    memory matrices `H in R^{64 x 128}` (`8,192` elems/head; `786,432 B/layer` TP1,
    `393,216 B/layer` TP2) compose directly via `jepa_gdn_ortho_sym_norm` (`8,192`-elem heads),
    `decay_blend`, `naive_last`, or `naive_zero`.
  - Native `1,048,576`-token (1M) context with compact `5,280 B/tok` plain (`337,920 B/page`)
    or `6,436 B/tok` MTP (`411,904 B/page`) KV footprint, plus Tekken v15 chat framing
    (`[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`/`[ARGS]`/`[CALL_ID]`).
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

MISTRAL5_PAGE_TOKENS: int = 64
MISTRAL5_HEAD_DIM: int = 256
MISTRAL5_NUM_GLOBAL_LAYERS: int = 8
MISTRAL5_NUM_RECURRENT_LAYERS: int = 32
MISTRAL5_GDP_HEADS: int = 24
MISTRAL5_GDP_QK_HEAD_DIM: int = 128
MISTRAL5_GDP_V_HEAD_DIM: int = 64
MISTRAL5_GDP_HEAD_ELEMS: int = MISTRAL5_GDP_V_HEAD_DIM * MISTRAL5_GDP_QK_HEAD_DIM  # 8,192
MISTRAL5_GDP_CONV_KERNEL: int = 4
MISTRAL5_GDP_NUM_HOUSEHOLDER: int = 3
MISTRAL5_DSA_TOPK: int = 2048
MISTRAL5_PLAIN_KV_BYTES_PER_PAGE: int = 337_920  # 8 * (16384 + 16384 + 512 + 512 + 8448)
MISTRAL5_MTP_KV_BYTES_PER_PAGE: int = 411_904  # 337,920 + 32768 + 32768 + 8448
MISTRAL5_HYBRID_LAYER_PATTERN: str = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


class Mistral5NoPeGDPAdapter(KVArchAdapter):
    """Zero-rotation NoPE Sparse MQA + 32-layer GDP hybrid adapter for Mistral 5 / NemoChonk Nano."""

    def __init__(
        self,
        *,
        head_dim: int = MISTRAL5_HEAD_DIM,
        num_global_layers: int = MISTRAL5_NUM_GLOBAL_LAYERS,
        num_recurrent_layers: int = MISTRAL5_NUM_RECURRENT_LAYERS,
        page_tokens: int = MISTRAL5_PAGE_TOKENS,
        gdp_heads: int = MISTRAL5_GDP_HEADS,
        gdp_v_head_dim: int = MISTRAL5_GDP_V_HEAD_DIM,
        gdp_qk_head_dim: int = MISTRAL5_GDP_QK_HEAD_DIM,
        has_mtp: bool = True,
    ) -> None:
        self._head_dim = int(head_dim)
        self._num_global_layers = int(num_global_layers)
        self._num_recurrent_layers = int(num_recurrent_layers)
        self._page_tokens = int(page_tokens)
        self._gdp_heads = int(gdp_heads)
        self._gdp_v_head_dim = int(gdp_v_head_dim)
        self._gdp_qk_head_dim = int(gdp_qk_head_dim)
        self._has_mtp = bool(has_mtp)

    @property
    def gdp_head_elems(self) -> int:
        """Per-head FP32 element count for GDP recurrent state (`64 * 128 = 8,192`)."""
        return self._gdp_v_head_dim * self._gdp_qk_head_dim

    @property
    def has_mtp(self) -> bool:
        """Whether 1-token-shifted depth-3 MTP speculative draft planes are present."""
        return self._has_mtp

    def gdp_state_shape(self, tp_world_size: int = 1) -> tuple[int, int, int]:
        """Return per-rank FP32 GDP recurrent tensor shape `(local_heads, v_head_dim, qk_head_dim)`."""
        tp = int(tp_world_size)
        if tp <= 0 or self._gdp_heads % tp != 0:
            raise ValueError(
                f"tp_world_size={tp} must positively divide gdp_heads={self._gdp_heads}"
            )
        return (self._gdp_heads // tp, self._gdp_v_head_dim, self._gdp_qk_head_dim)

    def gdp_recurrent_layer_bytes(self, tp_world_size: int = 1) -> int:
        """Return byte size of one `block{B}.recurrent` FP32 span at `tp_world_size`."""
        local_heads, dv, dk = self.gdp_state_shape(tp_world_size)
        return local_heads * dv * dk * 4

    def capabilities(self) -> ArchCapabilities:
        total = self._num_global_layers + self._num_recurrent_layers
        kv_bytes = (
            MISTRAL5_MTP_KV_BYTES_PER_PAGE
            if self._has_mtp
            else MISTRAL5_PLAIN_KV_BYTES_PER_PAGE
        )
        return ArchCapabilities(
            arch_id="mistral5_nope_gdp",
            display_name="Mistral 5 / NemoChonk Nano 95B-A7B (NoPE Sparse MQA + GDP)",
            family="mistral5",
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
            short_conv_width=MISTRAL5_GDP_CONV_KERNEL,
            kv_bytes_per_page=kv_bytes,
            chat_format="mistral_tekken_v15",
            thinking_open="[THINK]",
            thinking_close="[/THINK]",
            default_compose_mode="jepa_gdn_ortho_sym_norm",
            sampling_defaults={
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.005,
            },
            supported_backends=("helios",),
            notes=(
                "100% pure NoPE Sparse MQA (8 layers, 1 KV head, head_dim=256) + planar FP8 DSA "
                "Lightning Indexer (topk=2048, INDEX_132) + 32 rank-3 Householder GDP recurrent "
                "layers (24 heads x 64x128 FP32, 8,192 elems/head) + Tekken v15 framing."
            ),
        )

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "Mistral5NoPeGDPAdapter":
        del model
        if config is None:
            return self
        head_dim = config_get(config, "head_dim", default=self._head_dim)
        pattern = config_get(config, "hybrid_layer_pattern", default=None)
        n_glob = self._num_global_layers
        n_rec = self._num_recurrent_layers
        if isinstance(pattern, str) and pattern:
            counted_rec = pattern.count("M")
            counted_glob = pattern.count("*")
            if counted_rec > 0 or counted_glob > 0:
                n_rec = counted_rec
                n_glob = counted_glob
        else:
            layer_types = config_get(config, "layer_types", default=None)
            if isinstance(layer_types, (list, tuple)) and layer_types:
                n_rec = sum(
                    1
                    for t in layer_types
                    if any(k in str(t).lower() for k in ("gdp", "delta", "recurrent", "linear"))
                )
                n_glob = sum(
                    1
                    for t in layer_types
                    if any(k in str(t).lower() for k in ("sparse_mqa", "mqa", "attention", "global"))
                )
                if n_rec == 0 and n_glob == 0:
                    n_rec = self._num_recurrent_layers
                    n_glob = self._num_global_layers

        gdp_cfg = config_get(config, "gdp", default=None)
        gdp_heads = int(
            config_get(gdp_cfg, "n_v_heads", "n_qk_heads", default=self._gdp_heads)
            if gdp_cfg is not None
            else config_get(config, "gdp_num_heads", default=self._gdp_heads)
        )
        gdp_v_head_dim = int(
            config_get(gdp_cfg, "v_head_dim", default=self._gdp_v_head_dim)
            if gdp_cfg is not None
            else config_get(config, "gdp_v_head_dim", default=self._gdp_v_head_dim)
        )
        gdp_qk_head_dim = int(
            config_get(gdp_cfg, "qk_head_dim", default=self._gdp_qk_head_dim)
            if gdp_cfg is not None
            else config_get(config, "gdp_qk_head_dim", default=self._gdp_qk_head_dim)
        )

        has_mtp = self._has_mtp
        if isinstance(config, dict):
            if "mtp" in config:
                has_mtp = bool(config["mtp"])
            elif "has_mtp" in config:
                has_mtp = bool(config["has_mtp"])
        elif hasattr(config, "mtp"):
            has_mtp = bool(getattr(config, "mtp"))
        elif hasattr(config, "has_mtp"):
            has_mtp = bool(getattr(config, "has_mtp"))

        return Mistral5NoPeGDPAdapter(
            head_dim=int(head_dim),
            num_global_layers=int(n_glob),
            num_recurrent_layers=int(n_rec),
            page_tokens=self._page_tokens,
            gdp_heads=gdp_heads,
            gdp_v_head_dim=gdp_v_head_dim,
            gdp_qk_head_dim=gdp_qk_head_dim,
            has_mtp=has_mtp,
        )

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        # 100% Pure NoPE: zero positional transformation needed at any target position!
        del delta_pos, layer_idx, apply_relocation
        return k
