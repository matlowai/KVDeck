"""Auto-discovery registry for pluggable `KVArchAdapter` modules."""
from __future__ import annotations

from typing import Any, Callable, Optional

from .base import ArchCapabilities, KVArchAdapter, config_get
from .gemma4_hybrid import Gemma4HybridAdapter
from .mistral5_nope_gdp import Mistral5NoPeGDPAdapter
from .nope_gdn import OlmicroNoPEGDNAdapter
from .qwen35_gdn_imrope import Qwen35GDNIMRoPEAdapter
from .qwen4_gdn_mrope import Qwen4GDNMRoPEAdapter
from .relpos_local import Inkling2RelPosLocalAdapter
from .rope_standard import StandardRoPEAdapter

AdapterFactory = Callable[[], KVArchAdapter]

_REGISTRY: dict[str, AdapterFactory] = {
    "gemma4_hybrid_prop_rope": Gemma4HybridAdapter,
    "mistral5_nope_gdp": Mistral5NoPeGDPAdapter,
    "qwen4_gdn_mrope": Qwen4GDNMRoPEAdapter,
    "qwen35_gdn_imrope": Qwen35GDNIMRoPEAdapter,
    "inkling2_local_relpos": Inkling2RelPosLocalAdapter,
    "olmicro_nope_gdn": OlmicroNoPEGDNAdapter,
    "rope_standard": StandardRoPEAdapter,
}

_ALIASES: dict[str, str] = {
    "mistral5": "mistral5_nope_gdp",
    "nemochonk": "mistral5_nope_gdp",
    "ncnano": "mistral5_nope_gdp",
}


def register_arch_adapter(arch_id: str, factory: AdapterFactory, *, overwrite: bool = False) -> None:
    """Register a custom `KVArchAdapter` factory under `arch_id`."""
    key = str(arch_id or "").strip().lower()
    if not key:
        raise ValueError("arch_id must be a non-empty string")
    if key in _REGISTRY and not overwrite:
        raise ValueError(f"KVArchAdapter {key!r} is already registered (pass overwrite=True to replace)")
    _REGISTRY[key] = factory


def get_arch_adapter(arch_id: str) -> KVArchAdapter:
    """Instantiate a registered `KVArchAdapter` by canonical `arch_id` or registered alias."""
    key = str(arch_id or "").strip().lower()
    canonical = _ALIASES.get(key, key)
    if canonical not in _REGISTRY:
        raise KeyError(f"Unknown KVArchAdapter {arch_id!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[canonical]()


def list_arch_adapters() -> dict[str, ArchCapabilities]:
    """Return capability manifests for all registered architecture adapters."""
    return {aid: factory().capabilities() for aid, factory in sorted(_REGISTRY.items())}


def resolve_arch_adapter(
    *,
    arch_id: Optional[str] = None,
    model_id: str = "",
    config: Any = None,
    model: Any = None,
) -> KVArchAdapter:
    """Resolve and HF-configure the right `KVArchAdapter` from explicit ID, config, or model name."""
    if arch_id and str(arch_id).strip().lower() not in ("", "auto"):
        adapter = get_arch_adapter(arch_id)
        return adapter.configure_from_hf(config=config, model=model)

    mtype = str(config_get(config, "model_type", default="") or "").lower()
    archs = config_get(config, "architectures", default=[]) or []
    arch_blob = " ".join([mtype, str(model_id or "").lower()] + [str(a).lower() for a in archs])

    if "inkling" in arch_blob or "tml-d24" in arch_blob or "tml_d24" in arch_blob:
        chosen = Inkling2RelPosLocalAdapter()
    elif any(k in arch_blob for k in ("mistral5", "nemochonk", "ncnano")):
        chosen = Mistral5NoPeGDPAdapter()
    elif "gemma4" in arch_blob or "gemma-4" in arch_blob or "gemma_4" in arch_blob:
        chosen = Gemma4HybridAdapter()
    elif "olmicro" in arch_blob:
        chosen = OlmicroNoPEGDNAdapter()
    elif "qwen4" in arch_blob or "warmind" in arch_blob:
        chosen = Qwen4GDNMRoPEAdapter()
    elif any(k in arch_blob for k in ("qwen35", "qwen3_5", "qwen3.5", "qwen3.8", "qwen3_8")):
        chosen = Qwen35GDNIMRoPEAdapter()
    else:
        chosen = StandardRoPEAdapter()

    return chosen.configure_from_hf(config=config, model=model)
