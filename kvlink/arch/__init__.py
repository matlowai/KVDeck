"""Pluggable KV Architecture Adapter module system (`kvlink.arch`)."""
from .base import (
    ArchCapabilities,
    BrickKVPayload,
    KVArchAdapter,
    PositionalStrategy,
    SeamRepairPolicy,
    StateStrategy,
    compose_recurrent_tensors,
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
    "INKLING2_PAGE_TOKENS",
    "INKLING2_RING_TOKENS",
    "INKLING2_WINDOW_TOKENS",
    "Inkling2RelPosLocalAdapter",
    "KVArchAdapter",
    "OlmicroNoPEGDNAdapter",
    "PositionalStrategy",
    "Qwen35GDNIMRoPEAdapter",
    "Qwen4GDNMRoPEAdapter",
    "SeamRepairPolicy",
    "StandardRoPEAdapter",
    "StateStrategy",
    "apply_neox_rope_delta",
    "compose_recurrent_tensors",
    "compute_neox_inv_freq",
    "expand_inkling2_logical_visits",
    "get_arch_adapter",
    "list_arch_adapters",
    "register_arch_adapter",
    "remap_sliding_window_ring",
    "resolve_arch_adapter",
]
