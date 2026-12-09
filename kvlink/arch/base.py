"""Pluggable KV Architecture Adapter (`KVArchAdapter`) interfaces and capability manifests.

Separates model-specific KV cache geometry (positional encoding relocation, recurrent/local
state composition, page alignment, chat framing, and seam-repair policies) from backend
inference engines (Helios/FLARE, llama.cpp, and PyTorch/Transformers).

Zero third-party dependencies at import time: PyTorch (`torch`) is only accessed inside
tensor-manipulation methods when running on the PyTorch/Transformers backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class PositionalStrategy(str, Enum):
    """How stored K tensors encode token positions when a brick is relocated."""

    NOPE = "nope"  # Zero positional encoding (e.g. Olmicro 2.7B) -> 0 rotation
    RELATIVE_BIAS = "relative_bias"  # Learned relative-position bias (e.g. Inkling 2 Mini) -> 0 K rotation
    ROPE_NEOX = "rope_neox"  # Standard split-half NeoX RoPE (Llama, Qwen2/2.5/3, Mistral)
    ROPE_PROPORTIONAL = "rope_proportional"  # Gemma 4 D/2-stride proportional RoPE (x[p] <-> x[p + D/2], zero-padded inv_freq)
    MROPE = "mrope"  # Multi-axis RoPE (Qwen4-35B-A3B; reduces to NeoX on text tokens)
    IMROPE = "imrope"  # Interleaved MRoPE (Qwen3.8-27B / qwen35; reduces to NeoX on text tokens)


class StateStrategy(str, Enum):
    """How non-KV sequential state (GDN matrices, sliding rings, short-convs) composes."""

    NONE = "none"  # Pure full-attention transformer
    GDN_RECURRENT = "gdn_recurrent"  # Persistent Gated DeltaNet matrices (decay_blend / naive_last / naive_zero)
    SLIDING_RING_SCONV = "sliding_ring_sconv"  # Bounded local sliding-window rings (pos mod ring) + short-conv


class SeamRepairPolicy(str, Enum):
    """Optional selective recomputation strategy at brick seams."""

    NONE = "none"  # Zero recomputation (pure KV link)
    BOUNDARY_WINDOW = "boundary_window"  # Stage 33D: recompute K tokens at brick seams
    CACHEBLEND_TOPK = "cacheblend_topk"  # Stage 33E: dependency-selected top-r% token recompute


@dataclass(frozen=True)
class ArchCapabilities:
    """Declarative capability & geometry manifest for one model architecture."""

    arch_id: str
    display_name: str
    family: str
    positional_strategy: PositionalStrategy
    state_strategy: StateStrategy
    page_tokens: int = 64
    head_dim: int = 128
    rotary_dim: int = 128
    rope_theta: float = 1_000_000.0
    num_global_layers: int = 0
    num_local_layers: int = 0
    num_recurrent_layers: int = 0
    local_window_tokens: int = 0
    local_ring_tokens: int = 0
    logical_layer_visits: int = 0
    loop_passes: int = 1
    short_conv_width: int = 0
    kv_bytes_per_page: Optional[int] = None
    chat_format: str = "chatml"  # "chatml" | "tml_v0" | "llama3" | "generic"
    thinking_open: str = "<think>"
    thinking_close: str = "</think>"
    default_compose_mode: str = "naive_last"
    default_seam_repair: SeamRepairPolicy = SeamRepairPolicy.NONE
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    supported_backends: tuple[str, ...] = ("transformers",)
    notes: str = ""

    @property
    def needs_key_rotation(self) -> bool:
        return self.positional_strategy not in (
            PositionalStrategy.NOPE,
            PositionalStrategy.RELATIVE_BIAS,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_id": self.arch_id,
            "display_name": self.display_name,
            "family": self.family,
            "positional_strategy": self.positional_strategy.value,
            "state_strategy": self.state_strategy.value,
            "needs_key_rotation": self.needs_key_rotation,
            "page_tokens": self.page_tokens,
            "head_dim": self.head_dim,
            "rotary_dim": self.rotary_dim,
            "rope_theta": self.rope_theta,
            "num_global_layers": self.num_global_layers,
            "num_local_layers": self.num_local_layers,
            "num_recurrent_layers": self.num_recurrent_layers,
            "local_window_tokens": self.local_window_tokens,
            "local_ring_tokens": self.local_ring_tokens,
            "logical_layer_visits": self.logical_layer_visits,
            "loop_passes": self.loop_passes,
            "short_conv_width": self.short_conv_width,
            "kv_bytes_per_page": self.kv_bytes_per_page,
            "chat_format": self.chat_format,
            "thinking_open": self.thinking_open,
            "thinking_close": self.thinking_close,
            "default_compose_mode": self.default_compose_mode,
            "default_seam_repair": self.default_seam_repair.value,
            "sampling_defaults": dict(self.sampling_defaults),
            "supported_backends": list(self.supported_backends),
            "notes": self.notes,
        }


@dataclass
class BrickKVPayload:
    """Backend-neutral container holding one extracted brick's KV + optional sequential state."""

    brick_id: str
    token_ids: list[int]
    orig_pos_offset: int
    # Per-layer `(k, v)` tensors of shape `[1, n_kv_heads, seq_len, head_dim]` (None for non-KV layers)
    kv_layers: list[Optional[tuple[Any, Any]]]
    # Optional recurrent matrices (e.g. GDN state dicts or per-layer tensors)
    recurrent_state: Optional[dict[str, Any]] = None
    # Optional bounded local sliding-window rings + short-conv histories (e.g. Inkling 2)
    local_state: Optional[dict[str, Any]] = None
    primer_tokens: int = 0
    tier: str = "vram"  # "vram" | "ram"
    state_stripped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


def compose_recurrent_tensors(
    states: Sequence[Optional[dict[str, Any]]],
    *,
    mode: str = "naive_last",
    gamma: float = 0.65,
) -> Optional[dict[str, Any]]:
    """Compose per-brick recurrent state dicts (`naive_zero`, `naive_last`, or normalized `decay_blend`)."""
    present = [s for s in states if s]
    if not present:
        return None
    eff_mode = str(mode or "naive_last").strip().lower()
    if eff_mode == "naive_zero":
        out: dict[str, Any] = {}
        for k, v in present[-1].items():
            out[k] = v.new_zeros(v.shape) if hasattr(v, "new_zeros") else 0.0
        return out
    if eff_mode == "naive_last" or len(present) == 1:
        out = {}
        for k, v in present[-1].items():
            out[k] = v.clone() if hasattr(v, "clone") else v
        return out
    if eff_mode == "decay_blend":
        g = max(0.0, min(1.0, float(gamma)))
        keys = list(present[-1].keys())
        out = {}
        for key in keys:
            tensors = [s[key] for s in present if key in s and s[key] is not None]
            if not tensors:
                continue
            acc = tensors[0].float().clone() if hasattr(tensors[0], "float") else float(tensors[0])
            for nxt in tensors[1:]:
                nxt_f = nxt.float() if hasattr(nxt, "float") else float(nxt)
                acc = g * acc + (1.0 - g) * nxt_f
            if hasattr(tensors[-1], "to"):
                out[key] = acc.to(dtype=tensors[-1].dtype, device=tensors[-1].device)
            else:
                out[key] = acc
        return out
    raise ValueError(f"Unsupported compose_mode={mode!r}; expected naive_zero, naive_last, or decay_blend")


def extract_model_rope_inv_freq(model: Any) -> Optional[Any]:
    """Best-effort extraction of exact `inv_freq` from a live Hugging Face `transformers` model."""
    candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        model,
    ]
    for obj in candidates:
        if obj is None:
            continue
        rotary = getattr(obj, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq"):
            inv = getattr(rotary, "inv_freq")
            if inv is not None:
                return inv
        layers = getattr(obj, "layers", None)
        if layers and len(layers) > 0:
            attn = getattr(layers[0], "self_attn", None)
            rotary = getattr(attn, "rotary_emb", None) if attn is not None else None
            if rotary is not None and hasattr(rotary, "inv_freq"):
                inv = getattr(rotary, "inv_freq")
                if inv is not None:
                    return inv
    return None


class KVArchAdapter(ABC):
    """Abstract base class for pluggable model/KV architecture adapters."""

    @abstractmethod
    def capabilities(self) -> ArchCapabilities:
        """Return the declarative capability & geometry manifest for this architecture."""

    def configure_from_hf(self, config: Any = None, model: Any = None) -> "KVArchAdapter":
        """Optionally specialize geometry (head_dim, rotary_dim, rope_theta, inv_freq) from a live HF config/model."""
        return self

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        """Relocate a brick's K tensor `[B, H_kv, S, D]` by `delta_pos = new_start - orig_start`.

        Default implementation is a no-op (exact for `NoPE` and `RelativeBias` architectures).
        RoPE/MRoPE/IMRoPE subclasses override this to apply exact orthogonal key rotation.
        """
        del delta_pos, layer_idx, apply_relocation
        return k

    def compose_bricks(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        compose_mode: Optional[str] = None,
        gamma: float = 0.65,
        apply_positional_relocation: bool = True,
        device: Any = None,
    ) -> tuple[list[Optional[tuple[Any, Any]]], Optional[dict[str, Any]], Optional[dict[str, Any]], dict[str, Any]]:
        """Assemble an ordered sequence of `BrickKVPayload`s into a single live KV + state view.

        Returns `(composed_kv_layers, composed_recurrent_state, composed_local_state, telemetry)`.
        """
        import torch  # Optional runtime import (PyTorch backend only)

        if not bricks:
            return [], None, None, {"total_tokens": 0, "rotated_bricks": 0, "relocation_skipped": False}

        caps = self.capabilities()
        n_layers = max(len(b.kv_layers) for b in bricks)
        eff_mode = compose_mode or caps.default_compose_mode

        layer_ks: list[list[Any]] = [[] for _ in range(n_layers)]
        layer_vs: list[list[Any]] = [[] for _ in range(n_layers)]

        cursor = 0
        rotated_bricks = 0
        brick_spans: list[dict[str, Any]] = []
        for brick in bricks:
            n_tok = brick.n_tokens
            delta_pos = cursor - brick.orig_pos_offset
            did_rotate = bool(apply_positional_relocation and caps.needs_key_rotation and delta_pos != 0)
            if did_rotate:
                rotated_bricks += 1
            for layer_idx in range(n_layers):
                pair = brick.kv_layers[layer_idx] if layer_idx < len(brick.kv_layers) else None
                if pair is None:
                    continue
                k, v = pair
                if device is not None:
                    k = k.to(device=device, non_blocking=True)
                    v = v.to(device=device, non_blocking=True)
                if did_rotate:
                    k = self.relocate_key_tensor(
                        k,
                        delta_pos=delta_pos,
                        layer_idx=layer_idx,
                        apply_relocation=True,
                    )
                layer_ks[layer_idx].append(k)
                layer_vs[layer_idx].append(v)
            brick_spans.append({
                "brick_id": brick.brick_id,
                "orig_pos_offset": brick.orig_pos_offset,
                "mounted_start": cursor,
                "mounted_end": cursor + n_tok,
                "n_tokens": n_tok,
                "delta_pos": delta_pos,
                "rotated": did_rotate,
            })
            cursor += n_tok

        composed_kv: list[Optional[tuple[Any, Any]]] = []
        for layer_idx in range(n_layers):
            if not layer_ks[layer_idx]:
                composed_kv.append(None)
            elif len(layer_ks[layer_idx]) == 1:
                composed_kv.append((layer_ks[layer_idx][0].clone(), layer_vs[layer_idx][0].clone()))
            else:
                composed_kv.append((
                    torch.cat(layer_ks[layer_idx], dim=-2),
                    torch.cat(layer_vs[layer_idx], dim=-2),
                ))

        composed_rec = self.compose_recurrent_state(bricks, mode=eff_mode, gamma=gamma)
        mounted_positions = [int(s["mounted_start"]) for s in brick_spans]
        composed_local = self.compose_local_state(
            bricks,
            total_tokens=cursor,
            mounted_positions=mounted_positions,
            apply_relocation=apply_positional_relocation,
            device=device,
        )
        telemetry = {
            "arch_id": caps.arch_id,
            "positional_strategy": caps.positional_strategy.value,
            "state_strategy": caps.state_strategy.value,
            "needs_key_rotation": caps.needs_key_rotation,
            "apply_positional_relocation": bool(apply_positional_relocation),
            "compose_mode": eff_mode,
            "total_tokens": cursor,
            "n_bricks": len(bricks),
            "rotated_bricks": rotated_bricks,
            "brick_spans": brick_spans,
        }
        return composed_kv, composed_rec, composed_local, telemetry

    def compose_recurrent_state(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> Optional[dict[str, Any]]:
        """Compose optional recurrent states across bricks (default: `compose_recurrent_tensors`)."""
        return compose_recurrent_tensors([b.recurrent_state for b in bricks], mode=mode, gamma=gamma)

    def compose_local_state(
        self,
        bricks: Sequence[BrickKVPayload],
        *,
        total_tokens: int = 0,
        mounted_positions: Optional[Sequence[int]] = None,
        apply_relocation: bool = True,
        device: Any = None,
    ) -> Optional[dict[str, Any]]:
        """Compose optional local sliding-window / short-conv / QSA indexer states."""
        del total_tokens, mounted_positions, apply_relocation
        for b in reversed(bricks):
            if b.local_state:
                out: dict[str, Any] = {}
                for k, v in b.local_state.items():
                    if device is not None and hasattr(v, "to"):
                        out[k] = v.to(device=device, non_blocking=True)
                    elif hasattr(v, "clone"):
                        out[k] = v.clone()
                    else:
                        out[k] = v
                return out
        return None

    def strip_nonfinal_state_allowed(self, tokens_before_query: int) -> bool:
        """Whether a brick's sequential state can be dropped (`strip_state=True`) when not final."""
        caps = self.capabilities()
        if caps.state_strategy == StateStrategy.NONE:
            return True
        if caps.state_strategy == StateStrategy.SLIDING_RING_SCONV:
            return tokens_before_query >= max(1, caps.local_window_tokens)
        return True

    def estimate_kv_bytes_per_token(self, n_kv_heads: Optional[int] = None, dtype_bytes: int = 2) -> int:
        """Approximate KV cache bytes per token across stored attention layers."""
        caps = self.capabilities()
        if caps.kv_bytes_per_page and caps.page_tokens > 0:
            return max(1, caps.kv_bytes_per_page // caps.page_tokens)
        layers = max(1, caps.num_global_layers + caps.num_local_layers)
        heads = n_kv_heads or 8
        return layers * 2 * heads * caps.head_dim * dtype_bytes


def config_get(config: Any, *names: str, default: Any = None) -> Any:
    """Safely read nested or attribute/dict keys from an HF `PretrainedConfig` or plain dict."""
    if config is None:
        return default
    sources = [config]
    text_cfg = config.get("text_config") if isinstance(config, Mapping) else getattr(config, "text_config", None)
    if text_cfg is not None:
        sources.insert(0, text_cfg)
    for src in sources:
        for name in names:
            if isinstance(src, Mapping) and name in src and src[name] is not None:
                return src[name]
            try:
                val = getattr(src, name, None)
            except Exception:
                # Transformers 5.26+ heterogeneous configs (e.g. Gemma4TextConfig) raise
                # `AmbiguousGlobalPerLayerAttributeError` on direct global attribute access.
                val = getattr(src, "__dict__", {}).get(name)
            if val is not None:
                return val
    return default
