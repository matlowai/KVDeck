"""Pluggable KV Architecture Adapter module system (`kvlink.arch`)."""
from .base import (
    DEFAULT_GDN_INTERFERENCE_THRESHOLD,
    VALID_RECURRENT_COMPOSE_MODES,
    ArchCapabilities,
    BrickKVPayload,
    KVArchAdapter,
    PositionalStrategy,
    SeamRepairPolicy,
    StateStrategy,
    compose_recurrent_tensors,
    measure_gdn_interference,
)
from .gemma4_hybrid import (
    GEMMA4_PAGE_TOKENS,
    Gemma4HybridAdapter,
    apply_proportional_rope_delta,
    build_proportional_inv_freq,
)
from .mistral5_nope_gdp import (
    MISTRAL5_DSA_TOPK,
    MISTRAL5_GDP_HEAD_ELEMS,
    MISTRAL5_GDP_HEADS,
    MISTRAL5_HEAD_DIM,
    MISTRAL5_MTP_KV_BYTES_PER_PAGE,
    MISTRAL5_NUM_GLOBAL_LAYERS,
    MISTRAL5_NUM_RECURRENT_LAYERS,
    MISTRAL5_PAGE_TOKENS,
    MISTRAL5_PLAIN_KV_BYTES_PER_PAGE,
    Mistral5NoPeGDPAdapter,
)
from .nope_gdn import OlmicroNoPEGDNAdapter
from .qwen35_gdn_imrope import Qwen35GDNIMRoPEAdapter
from .qwen4_gdn_mrope import Qwen4GDNMRoPEAdapter
from .relpos_local import (
    INKLING2_PAGE_TOKENS,
    INKLING2_RING_TOKENS,
    INKLING2_WINDOW_TOKENS,
    Inkling2RelPosLocalAdapter,
    expand_inkling2_logical_visits,
    remap_sliding_window_ring,
)
from .registry import (
    get_arch_adapter,
    list_arch_adapters,
    register_arch_adapter,
    resolve_arch_adapter,
)
from .rope_standard import StandardRoPEAdapter, apply_neox_rope_delta, compute_neox_inv_freq

__all__ = [
    "ArchCapabilities",
    "BrickKVPayload",
    "DEFAULT_GDN_INTERFERENCE_THRESHOLD",
    "GEMMA4_PAGE_TOKENS",
    "Gemma4HybridAdapter",
    "INKLING2_PAGE_TOKENS",
    "INKLING2_RING_TOKENS",
    "INKLING2_WINDOW_TOKENS",
    "Inkling2RelPosLocalAdapter",
    "KVArchAdapter",
    "MISTRAL5_DSA_TOPK",
    "MISTRAL5_GDP_HEAD_ELEMS",
    "MISTRAL5_GDP_HEADS",
    "MISTRAL5_HEAD_DIM",
    "MISTRAL5_MTP_KV_BYTES_PER_PAGE",
    "MISTRAL5_NUM_GLOBAL_LAYERS",
    "MISTRAL5_NUM_RECURRENT_LAYERS",
    "MISTRAL5_PAGE_TOKENS",
    "MISTRAL5_PLAIN_KV_BYTES_PER_PAGE",
    "Mistral5NoPeGDPAdapter",
    "OlmicroNoPEGDNAdapter",
    "PositionalStrategy",
    "Qwen35GDNIMRoPEAdapter",
    "Qwen4GDNMRoPEAdapter",
    "SeamRepairPolicy",
    "StandardRoPEAdapter",
    "StateStrategy",
    "VALID_RECURRENT_COMPOSE_MODES",
    "apply_neox_rope_delta",
    "apply_proportional_rope_delta",
    "build_proportional_inv_freq",
    "compose_recurrent_tensors",
    "compute_neox_inv_freq",
    "expand_inkling2_logical_visits",
    "get_arch_adapter",
    "list_arch_adapters",
    "measure_gdn_interference",
    "register_arch_adapter",
    "remap_sliding_window_ring",
    "resolve_arch_adapter",
]
