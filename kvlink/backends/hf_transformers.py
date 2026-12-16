"""Pure PyTorch / Hugging Face `transformers` KVLink Backend (`TransformersKVAdapter`).

Implements the full 13-method `KVBackendAdapter` Protocol from `kvlink.studio.adapters` so
any Hugging Face causal LM (Olmicro 2.7B NoPE, Inkling 2 Mini RelPos, Qwen, Llama, Gemma,
Mistral, etc.) plugs straight into:
  - KVLink Studio (`python3 -m kvlink.studio.server --adapter transformers --model <id>`)
  - Public Hugging Face Spaces (T4 / L4 / A10G / ZeroGPU — zero SM120 Blackwell requirement)
  - Interactive Mid-Bus Yoink Jupyter / Colab notebooks
  - Rapid PyTorch R&D (Stage 33D/33E/33F seam healing & variable-loop prototyping)

`torch` and `transformers` are strictly lazy-imported so core `kvlink` and Studio stay
zero-dependency when using Helios or llama.cpp.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from kvlink.arch import (
    ArchCapabilities,
    BrickKVPayload,
    KVArchAdapter,
    resolve_arch_adapter,
)
from kvlink.studio.adapters import (
    DEFAULT_DPO_SCALE,
    DEFAULT_NVME_ROOT,
    DEFAULT_TBW_24H_CAP_BYTES,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    _read_host_meminfo,
    _read_nvme_disk_usage,
    _RollingTBWTracker,
    enforce_thinking_max_tokens,
    make_delimited_brick_prefix,
    sha12,
    validate_dpo_scale,
    validate_loop_detector_profile,
)


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError as exc:
        raise RuntimeError(
            "TransformersKVAdapter requires PyTorch (`pip install torch transformers`)."
        ) from exc


def _import_transformers() -> Any:
    try:
        import transformers  # type: ignore[import-not-found]
        return transformers
    except ImportError as exc:
        raise RuntimeError(
            "TransformersKVAdapter requires Hugging Face transformers (`pip install torch transformers`)."
        ) from exc


def _ensure_offline_finegrained_fp8_fallback() -> bool:
    """Install a pure-PyTorch on-the-fly FP8 dequant fallback if `finegrained-fp8` hub kernels are unavailable.

    Keeps FP8 weights compact in VRAM (~1 byte/param) and dequantizes only active weight slices
    (e.g. the 8 routed experts out of 256 on Qwen4-35B-A3B-FP8) via `transformers`' own
    `_dequantize_fp8_weight`, avoiding remote hub kernel downloads and keeping peak VRAM minimal.
    """
    try:
        from transformers.integrations import finegrained_fp8 as _fp8
    except Exception:
        return False
    if getattr(_fp8, "_FINEGRAINED_FP8", None) is not None:
        return False
    try:
        _fp8.load_finegrained_fp8_kernel()
        return False
    except Exception:
        pass

    torch = _import_torch()
    F = torch.nn.functional
    dequant = _fp8._dequantize_fp8_weight

    def _pt_matmul(
        inp: Any,
        weight: Any,
        weight_scale_inv: Any,
        block_size: Any = None,
        output_dtype: Any = None,
        activation_scale: Any = None,
    ) -> Any:
        del activation_scale
        dt = output_dtype if output_dtype is not None else inp.dtype
        w = dequant(weight, weight_scale_inv, block_size, dt)
        return F.linear(inp.to(dt), w)

    def _pt_grouped_matmul(
        inp: Any,
        weight: Any,
        weight_scale_inv: Any,
        offsets: Any = None,
        tokens_per_expert: Any = None,
        block_size: Any = None,
    ) -> Any:
        dt = inp.dtype
        # Fast path for single-token decode (zero GPU->CPU sync, zero Python loop!):
        # When every active expert has exactly 1 row (`tokens_per_expert.max() == 1`, e.g. top-8 decode),
        # batch-dequantize only the active expert weights in one tensor op and dispatch 1 `torch.bmm`!
        if tokens_per_expert is not None and inp.size(0) <= weight.size(0):
            active = (tokens_per_expert > 0).nonzero(as_tuple=False).view(-1)
            n_act = int(active.numel())
            if n_act > 0 and n_act == int(inp.size(0)):
                w_act = dequant(weight[active], weight_scale_inv[active], block_size, dt)
                return torch.bmm(inp.unsqueeze(1), w_act.transpose(1, 2)).squeeze(1)
        out = inp.new_zeros((inp.size(0), weight.size(1)), dtype=dt)
        ends = offsets.tolist()
        lo = 0
        for e, hi in enumerate(ends):
            if hi > lo:
                w_e = dequant(weight[e], weight_scale_inv[e], block_size, dt)
                out[lo:hi] = F.linear(inp[lo:hi], w_e)
                lo = hi
        return out

    def _pt_batched_matmul(
        inp: Any,
        weight: Any,
        weight_scale_inv: Any,
        block_size: Any = None,
        expert_ids: Any = None,
    ) -> Any:
        dt = inp.dtype
        out = inp.new_zeros((inp.size(0), weight.size(1)), dtype=dt)
        num_experts = weight.size(0)
        for e in expert_ids.unique().tolist():
            if 0 <= e < num_experts:
                idx = (expert_ids == e).nonzero(as_tuple=False).view(-1)
                if idx.numel() > 0:
                    w_e = dequant(weight[e], weight_scale_inv[e], block_size, dt)
                    out[idx] = F.linear(inp[idx], w_e)
        return out

    _fp8._FINEGRAINED_FP8 = _fp8.FineGrainedFP8(
        matmul=_pt_matmul,
        batched_matmul=_pt_batched_matmul,
        grouped_matmul=_pt_grouped_matmul,
    )
    return True


def _extract_kv_pairs_from_cache(past_key_values: Any) -> list[Optional[tuple[Any, Any]]]:
    """Extract per-layer `(k, v)` tensor tuples across `transformers` 4.4x–4.57+ cache APIs."""
    if past_key_values is None:
        return []
    # Transformers 4.55+ DynamicCache uses `.layers[i].keys` / `.layers[i].values`
    if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, Sequence):
        pairs: list[Optional[tuple[Any, Any]]] = []
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                pairs.append(None)
            else:
                pairs.append((k, v))
        return pairs
    # Transformers 4.40–4.54 DynamicCache uses `.key_cache` / `.value_cache`
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return [
            (k, v) if (k is not None and v is not None) else None
            for k, v in zip(past_key_values.key_cache, past_key_values.value_cache)
        ]
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        return [(kv[0], kv[1]) if kv is not None else None for kv in legacy]
    if isinstance(past_key_values, (list, tuple)):
        return [(kv[0], kv[1]) if kv is not None else None for kv in past_key_values]
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)!r}")


def _get_output_cache(out: Any) -> Any:
    """Return the live KV/hybrid cache across transformers 4.x (`past_key_values`) and 5.26+ (`cache`)."""
    c = getattr(out, "past_key_values", None)
    if c is None:
        c = getattr(out, "cache", None)
    return c


def _extract_hybrid_state_from_cache(
    past_key_values: Any,
    *,
    slice_start: int = 0,
    compress_ratio: int = 4,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Extract recurrent (GDN), short-conv/PLE, and QSA compressed indexer states from hybrid caches."""
    if past_key_values is None:
        return None, None
    rec: dict[str, Any] = {}
    loc: dict[str, Any] = {}
    # 1. Top-level list layout (e.g. `OlmicroDynamicCache`, `Qwen3_5DynamicCache`)
    if hasattr(past_key_values, "recurrent_states") and isinstance(past_key_values.recurrent_states, Sequence):
        for i, t in enumerate(past_key_values.recurrent_states):
            if t is not None:
                rec[f"rec_{i}"] = t.detach().clone()
    for attr, prefix in (
        ("conv_states_q", "conv_q_"),
        ("conv_states_k", "conv_k_"),
        ("conv_states_v", "conv_v_"),
        ("conv_states", "conv_"),
    ):
        arr = getattr(past_key_values, attr, None)
        if isinstance(arr, Sequence):
            for i, t in enumerate(arr):
                if t is not None:
                    loc[f"{prefix}{i}"] = t.detach().clone()

    # 2. Per-layer object layout (`transformers 5.26+` `DynamicCache(config=...)`, e.g. Qwen4 GDN+QSA+PLE)
    if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, Sequence):
        grp_start = slice_start // max(1, int(compress_ratio))
        for i, layer in enumerate(past_key_values.layers):
            l_rec = getattr(layer, "recurrent_states", None)
            if isinstance(l_rec, dict):
                for sidx, t in l_rec.items():
                    if t is not None:
                        rec[f"lin_rec_{i}_{sidx}"] = t.detach().clone()
            l_conv = getattr(layer, "conv_states", None)
            if isinstance(l_conv, dict):
                for sidx, t in l_conv.items():
                    if t is not None:
                        loc[f"lin_conv_{i}_{sidx}"] = t.detach().clone()
            l_comp = getattr(layer, "compressed_states", None)
            if isinstance(l_comp, dict):
                for cname, t in l_comp.items():
                    if t is not None:
                        sliced = t[..., grp_start:, :] if (grp_start > 0 and t.ndim >= 3) else t
                        loc[f"comp_{i}_{cname}"] = sliced.detach().contiguous().clone()
            l_tails = getattr(layer, "compression_tails", None)
            if isinstance(l_tails, dict):
                for cname, t in l_tails.items():
                    if t is not None:
                        loc[f"comp_tail_{i}_{cname}"] = t.detach().clone()
    return (rec or None), (loc or None)


def _build_dynamic_cache(
    kv_layers: Sequence[Optional[tuple[Any, Any]]],
    *,
    recurrent_state: Optional[dict[str, Any]] = None,
    local_state: Optional[dict[str, Any]] = None,
    cache_cls: Any = None,
    model_config: Any = None,
    compose_mode: str = "naive_last",
    total_tokens: int = 0,
) -> Any:
    """Build a fresh Hugging Face `DynamicCache` or hybrid cache (`OlmicroDynamicCache`, `Qwen4` GDN+QSA)."""
    eff_cfg = getattr(model_config, "text_config", model_config) if model_config is not None else None
    if cache_cls is not None and model_config is not None and hasattr(cache_cls, "__name__") and "Olmicro" in cache_cls.__name__:
        cache = cache_cls(config=model_config)
        for layer_idx, pair in enumerate(kv_layers):
            if pair is not None and layer_idx < len(cache.key_cache):
                cache.key_cache[layer_idx] = pair[0].clone()
                cache.value_cache[layer_idx] = pair[1].clone()
        if recurrent_state:
            for k, v in recurrent_state.items():
                if k.startswith("rec_"):
                    idx = int(k[4:])
                    if idx < len(cache.recurrent_states) and v is not None:
                        cache.recurrent_states[idx] = v.clone()
        zero_conv = str(compose_mode or "").strip().lower() == "naive_zero"
        if local_state:
            for k, v in local_state.items():
                if v is None:
                    continue
                val = v.new_zeros(v.shape) if (zero_conv and hasattr(v, "new_zeros")) else v.clone()
                if k.startswith("conv_q_"):
                    idx = int(k[7:])
                    if idx < len(cache.conv_states_q):
                        cache.conv_states_q[idx] = val
                elif k.startswith("conv_k_"):
                    idx = int(k[7:])
                    if idx < len(cache.conv_states_k):
                        cache.conv_states_k[idx] = val
                elif k.startswith("conv_v_"):
                    idx = int(k[7:])
                    if idx < len(cache.conv_states_v):
                        cache.conv_states_v[idx] = val
        # Guard OlmicroDynamicCache.has_previous_state() invariant:
        # `has_previous_state()` returns `conv_states_q[last_linear_layer] is not None`.
        # If recurrent_states were mounted (e.g. after strip_state or partial conv metadata)
        # while conv_states are missing, synthesize zero conv buffers so OlmicroGatedDeltaNet
        # never silently discards all 24 recurrent states (`initial_state=None`)!
        has_any_rec = any(s is not None for s in getattr(cache, "recurrent_states", ()))
        if has_any_rec and hasattr(cache, "has_previous_state") and not cache.has_previous_state():
            torch = _import_torch()
            ref_t = next((s for s in cache.recurrent_states if s is not None), None)
            ref_kv = next((p[0] for p in kv_layers if p is not None), None)
            dev = ref_t.device if ref_t is not None else (ref_kv.device if ref_kv is not None else "cpu")
            conv_dtype = ref_kv.dtype if ref_kv is not None else torch.bfloat16
            qk_dim = int(getattr(model_config, "linear_num_key_heads", 16)) * int(
                getattr(model_config, "linear_key_head_dim", 128)
            )
            v_dim = int(getattr(model_config, "linear_num_value_heads", 16)) * int(
                getattr(model_config, "linear_value_head_dim", 256)
            )
            conv_w = max(1, int(getattr(model_config, "linear_conv_kernel_dim", 4)) - 1)
            layer_types = getattr(model_config, "layer_types", None) or []
            for idx in range(len(cache.conv_states_q)):
                is_lin = (idx < len(layer_types) and layer_types[idx] == "linear_attention") or (
                    idx < len(cache.recurrent_states) and cache.recurrent_states[idx] is not None
                )
                if not is_lin:
                    continue
                if cache.conv_states_q[idx] is None:
                    cache.conv_states_q[idx] = torch.zeros((1, qk_dim, conv_w), dtype=conv_dtype, device=dev)
                if cache.conv_states_k[idx] is None:
                    cache.conv_states_k[idx] = torch.zeros((1, qk_dim, conv_w), dtype=conv_dtype, device=dev)
                if cache.conv_states_v[idx] is None:
                    cache.conv_states_v[idx] = torch.zeros((1, v_dim, conv_w), dtype=conv_dtype, device=dev)
        return cache

    # Generic hybrid cache with top-level `recurrent_states` & `conv_states` (e.g. Qwen3_5DynamicCache)
    if (
        cache_cls is not None
        and model_config is not None
        and hasattr(cache_cls, "__name__")
        and "Olmicro" not in cache_cls.__name__
        and any(k.startswith("rec_") for k in (recurrent_state or {}))
    ):
        try:
            cache = cache_cls(config=model_config)
            if hasattr(cache, "recurrent_states") and hasattr(cache, "conv_states"):
                zero_conv = str(compose_mode or "").strip().lower() == "naive_zero"
                for layer_idx, pair in enumerate(kv_layers):
                    if pair is None:
                        continue
                    if hasattr(cache, "key_cache") and layer_idx < len(cache.key_cache):
                        cache.key_cache[layer_idx] = pair[0].clone()
                        cache.value_cache[layer_idx] = pair[1].clone()
                    elif hasattr(cache, "layers") and layer_idx < len(cache.layers):
                        cache.layers[layer_idx].keys = pair[0].clone()
                        cache.layers[layer_idx].values = pair[1].clone()
                        cache.layers[layer_idx].is_initialized = True
                if recurrent_state:
                    for k, v in recurrent_state.items():
                        if k.startswith("rec_") and v is not None:
                            idx = int(k[4:])
                            if idx < len(cache.recurrent_states):
                                cache.recurrent_states[idx] = v.clone()
                if local_state:
                    for k, v in local_state.items():
                        if k.startswith("conv_") and v is not None and not k.startswith(("conv_q_", "conv_k_", "conv_v_")):
                            idx = int(k[5:])
                            if idx < len(cache.conv_states):
                                cache.conv_states[idx] = (
                                    v.new_zeros(v.shape) if (zero_conv and hasattr(v, "new_zeros")) else v.clone()
                                )
                return cache
        except Exception:
            pass

    transformers = _import_transformers()
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    del transformers
    # Transformers 5.26+ hybrid DynamicCache(config=eff_cfg) — e.g. Qwen4 (GDN+QSA) & Gemma 4 (SWA+Global+KVSharing)
    layer_types = getattr(eff_cfg, "layer_types", None) if eff_cfg is not None else None
    is_hybrid_v5 = bool(
        layer_types
        and any(
            t in ("linear_attention", "indexed_attention", "compressed_sparse_attention", "sliding_attention")
            for t in layer_types
        )
    )
    if is_hybrid_v5:
        torch = _import_torch()
        cache = DynamicCache(config=eff_cfg)
        zero_conv = str(compose_mode or "").strip().lower() == "naive_zero"
        inferred_tokens = int(total_tokens)
        if inferred_tokens <= 0:
            for pair in kv_layers:
                if pair is not None:
                    inferred_tokens = max(inferred_tokens, int(pair[0].shape[-2]))
        for layer_idx, layer in enumerate(cache.layers):
            pair = kv_layers[layer_idx] if layer_idx < len(kv_layers) else None
            if pair is not None:
                k, v = pair
                if getattr(layer, "is_sliding", False):
                    sw = int(getattr(layer, "sliding_window", 0) or 0)
                    if sw > 1 and int(k.shape[-2]) >= sw:
                        k = k[:, :, -(sw - 1) :, :]
                        v = v[:, :, -(sw - 1) :, :]
                    layer.keys = k.clone()
                    layer.values = v.clone()
                    layer.cumulative_length = inferred_tokens if inferred_tokens > 0 else int(k.shape[-2])
                    if hasattr(layer, "_sliding_window_tensor") and hasattr(layer._sliding_window_tensor, "to"):
                        layer._sliding_window_tensor = layer._sliding_window_tensor.to(k.device)
                else:
                    layer.keys = k.clone()
                    layer.values = v.clone()
                layer.is_initialized = True
                layer.dtype = k.dtype
                layer.device = k.device
            # QSA compressed indexer states (`DynamicCompressedLayer`)
            if hasattr(layer, "compressed_states") and isinstance(layer.compressed_states, dict) and local_state:
                comp_pref = f"comp_{layer_idx}_"
                tail_pref = f"comp_tail_{layer_idx}_"
                for k_name, t in local_state.items():
                    if k_name.startswith(comp_pref) and t is not None:
                        cname = k_name[len(comp_pref):]
                        layer.compressed_states[cname] = t.clone()
                        layer.device = t.device
                    elif k_name.startswith(tail_pref) and t is not None:
                        cname = k_name[len(tail_pref):]
                        layer.compression_tails[cname] = t.clone()
            # GDN / PLE linear states (`LinearAttentionLayer`)
            if hasattr(layer, "recurrent_states") and isinstance(layer.recurrent_states, dict):
                rec_pref = f"lin_rec_{layer_idx}_"
                conv_pref = f"lin_conv_{layer_idx}_"
                dev = None
                if recurrent_state:
                    for k_name, t in recurrent_state.items():
                        if k_name.startswith(rec_pref) and t is not None:
                            sidx = int(k_name[len(rec_pref):])
                            layer.recurrent_states[sidx] = t.clone()
                            layer.is_recurrent_states_initialized[sidx] = True
                            layer.has_previous_state[sidx] = True
                            dev = t.device
                            layer.device = t.device
                            layer.dtype = t.dtype
                if local_state:
                    for k_name, t in local_state.items():
                        if k_name.startswith(conv_pref) and t is not None:
                            sidx = int(k_name[len(conv_pref):])
                            # Preserve PLE N-gram token history (`state_idx == 2`) even under `naive_zero`
                            val = (
                                t.new_zeros(t.shape)
                                if (zero_conv and sidx == 0 and hasattr(t, "new_zeros"))
                                else t.clone()
                            )
                            layer.conv_states[sidx] = val
                            layer.is_conv_states_initialized[sidx] = True
                            layer.conv_kernel_size[sidx] = int(val.shape[-1])
                            layer.has_previous_state[sidx] = True
                            dev = dev or val.device
                            layer.device = val.device
                            if layer.dtype is None:
                                layer.dtype = val.dtype
                if hasattr(layer, "cumulative_length_linear") and inferred_tokens > 0:
                    layer.cumulative_length_linear = torch.tensor(
                        inferred_tokens, dtype=torch.long, device=(dev or "cpu")
                    )
        return cache

    cache = DynamicCache()
    for layer_idx, pair in enumerate(kv_layers):
        if pair is None:
            continue
        k, v = pair
        # Clone so generation mutating `cache` in-place never corrupts stored bricks.
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def _tensor_nbytes(t: Any) -> int:
    if t is None:
        return 0
    if hasattr(t, "nelement") and hasattr(t, "element_size"):
        return int(t.nelement()) * int(t.element_size())
    return 0


def _brick_nbytes(payload: BrickKVPayload) -> int:
    total = 0
    for pair in payload.kv_layers:
        if pair is not None:
            total += _tensor_nbytes(pair[0]) + _tensor_nbytes(pair[1])
    if payload.recurrent_state:
        for v in payload.recurrent_state.values():
            total += _tensor_nbytes(v)
    if payload.local_state:
        for v in payload.local_state.values():
            total += _tensor_nbytes(v)
    return total


def _move_payload_to_device(payload: BrickKVPayload, device: Any) -> BrickKVPayload:
    """Move all tensors in a `BrickKVPayload` to `device` (`'cpu'` or CUDA device)."""
    new_kv: list[Optional[tuple[Any, Any]]] = []
    for pair in payload.kv_layers:
        if pair is None:
            new_kv.append(None)
        else:
            new_kv.append((
                pair[0].to(device=device, non_blocking=True),
                pair[1].to(device=device, non_blocking=True),
            ))
    new_rec = None
    if payload.recurrent_state:
        new_rec = {
            k: (v.to(device=device, non_blocking=True) if hasattr(v, "to") else v)
            for k, v in payload.recurrent_state.items()
        }
    new_loc = None
    if payload.local_state:
        new_loc = {
            k: (v.to(device=device, non_blocking=True) if hasattr(v, "to") else v)
            for k, v in payload.local_state.items()
        }
    payload.kv_layers = new_kv
    payload.recurrent_state = new_rec
    payload.local_state = new_loc
    return payload


def _sample_next_token(
    logits: Any,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> int:
    """Deterministic argmax (temperature <= 0) or top-k/top-p sampling on `[1, vocab]` logits."""
    torch = _import_torch()
    row = logits[0].float()
    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(row, dim=-1).item())
    row = row / max(1e-5, float(temperature))
    if top_k and int(top_k) > 0 and int(top_k) < row.shape[-1]:
        vals, _ = torch.topk(row, int(top_k))
        row = row.masked_fill(row < vals[-1], float("-inf"))
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(row, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        row = torch.full_like(row, float("-inf"))
        row.scatter_(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(row, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits[0], dim=-1).item())
    return int(torch.multinomial(probs, num_samples=1).item())


@dataclass
class _MountedView:
    checkpoint_id: str
    brick_ids: list[str]
    compose_mode: str
    gamma: float
    apply_positional_relocation: bool
    total_tokens: int
    compose_ms: float
    telemetry: dict[str, Any] = field(default_factory=dict)


class TransformersKVAdapter:
    """Pure PyTorch / Hugging Face `transformers` Layer-0 KVLink Backend Adapter.

    Can be constructed either:
      - By passing `model_name_or_path` (lazy-loads via `AutoModelForCausalLM` & `AutoTokenizer`), or
      - By injecting pre-loaded `(model, tokenizer)` directly (great for notebooks & unit tests!).
    """

    name: str = "transformers_pytorch"

    def __init__(
        self,
        model_name_or_path: str = "",
        *,
        model: Any = None,
        tokenizer: Any = None,
        arch_adapter: Optional[KVArchAdapter] = None,
        arch_id: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
        brick_ns: str = "sl",
        dpo_scale: float = DEFAULT_DPO_SCALE,
        is_thinking_model: Optional[bool] = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path or "")
        self.default_model = self.model_name_or_path or getattr(getattr(model, "config", None), "_name_or_path", "hf-local")
        self.device_pref = str(device or "auto")
        self.dtype_pref = str(dtype or "auto")
        self.trust_remote_code = bool(trust_remote_code)
        self.brick_ns = brick_ns
        self.dpo_scale = validate_dpo_scale(dpo_scale)
        self.loop_detector_profile: str = "pooled_multilang"
        self._explicit_arch_id = arch_id
        self._explicit_arch_adapter = arch_adapter is not None
        self._is_thinking_override = is_thinking_model

        self._lock = threading.RLock()
        self._model: Any = model
        self._tokenizer: Any = tokenizer
        self._device: Any = None
        self._dtype: Any = None
        self._arch: KVArchAdapter = arch_adapter or resolve_arch_adapter(
            arch_id=arch_id,
            model_id=self.default_model,
            config=getattr(model, "config", None) if model is not None else None,
            model=model,
        )
        self._bricks: dict[str, BrickKVPayload] = {}
        self._brick_meta: dict[str, dict[str, Any]] = {}
        self._views: dict[str, _MountedView] = {}
        self._sink_cache: dict[str, BrickKVPayload] = {}
        self._cache_cls: Any = None
        self._tbw_tracker = _RollingTBWTracker(cap_bytes=DEFAULT_TBW_24H_CAP_BYTES)
        self._last_compose_ms: float = 0.0

        if self._model is not None:
            self._init_loaded_model()

    # ------------------------------------------------------------------
    # Model Lifecycle & Arch Resolution
    # ------------------------------------------------------------------

    def _resolve_device_and_dtype(self) -> tuple[Any, Any]:
        torch = _import_torch()
        if self.device_pref == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(self.device_pref)

        dpref = self.dtype_pref.lower()
        if dpref == "auto":
            if dev.type == "cuda":
                dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dt = torch.float32
        elif dpref in ("bf16", "bfloat16"):
            dt = torch.bfloat16
        elif dpref in ("fp16", "float16"):
            dt = torch.float16
        elif dpref in ("fp32", "float32"):
            dt = torch.float32
        else:
            raise ValueError(f"Unsupported dtype={self.dtype_pref!r}")
        return dev, dt

    def _init_loaded_model(self) -> None:
        params = list(self._model.parameters())
        if params:
            self._device = params[0].device
            self._dtype = params[0].dtype
        else:
            self._device, self._dtype = self._resolve_device_and_dtype()
        if hasattr(self._model, "eval"):
            self._model.eval()
        if self._explicit_arch_adapter and self._arch is not None:
            self._arch.configure_from_hf(
                config=getattr(self._model, "config", None),
                model=self._model,
            )
        else:
            self._arch = resolve_arch_adapter(
                arch_id=self._explicit_arch_id,
                model_id=self.default_model,
                config=getattr(self._model, "config", None),
                model=self._model,
            )

    def ensure_loaded(self) -> None:
        """Load Hugging Face model & tokenizer lazily on first use."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            if not self.model_name_or_path:
                raise RuntimeError("TransformersKVAdapter requires `model_name_or_path` or injected `(model, tokenizer)`.")
            transformers = _import_transformers()
            dev, dt = self._resolve_device_and_dtype()
            if self._tokenizer is None:
                self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                    self.model_name_or_path,
                    trust_remote_code=self.trust_remote_code,
                )
            if self._model is None:
                cfg_obj = transformers.AutoConfig.from_pretrained(
                    self.model_name_or_path,
                    trust_remote_code=self.trust_remote_code,
                )
                has_quant = getattr(cfg_obj, "quantization_config", None) is not None
                archs = getattr(cfg_obj, "architectures", None) or []
                loader_cls = transformers.AutoModelForCausalLM
                # Support multimodal/conditional-gen text-capable models (e.g. Qwen4MoeForConditionalGeneration)
                if archs and hasattr(transformers, archs[0]) and "ForConditionalGeneration" in archs[0]:
                    loader_cls = getattr(transformers, archs[0])
                load_kwargs: dict[str, Any] = {
                    "trust_remote_code": self.trust_remote_code,
                }
                if has_quant and dev.type == "cuda":
                    # Stream quantized FP8/4-bit shards directly to target GPU (zero host-RAM CPU copy spike!)
                    load_kwargs["device_map"] = {"": dev}
                    _ensure_offline_finegrained_fp8_fallback()
                else:
                    load_kwargs["dtype"] = dt
                # Transformers 5.x auto-fetches remote hub kernels (`kernels-community/*`) unless
                # `use_kernels=False` is passed; disable hub kernel fetches for deterministic offline PyTorch.
                if hasattr(loader_cls, "set_use_kernels") or hasattr(transformers.PreTrainedModel, "set_use_kernels"):
                    load_kwargs["use_kernels"] = False
                try:
                    self._model = loader_cls.from_pretrained(self.model_name_or_path, **load_kwargs)
                except TypeError:
                    load_kwargs.pop("use_kernels", None)
                    if "dtype" in load_kwargs:
                        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                    self._model = loader_cls.from_pretrained(self.model_name_or_path, **load_kwargs)
                if "device_map" not in load_kwargs:
                    self._model = self._model.to(dev)
            self._init_loaded_model()

    @property
    def arch_adapter(self) -> KVArchAdapter:
        return self._arch

    @property
    def arch_capabilities(self) -> ArchCapabilities:
        return self._arch.capabilities()

    @property
    def is_thinking_model(self) -> bool:
        if self._is_thinking_override is not None:
            return self._is_thinking_override
        low = self.default_model.lower()
        return any(
            tag in low
            for tag in (
                "qwen4", "qwen3.8", "qwen3_8", "qwen3.5", "qwen3_5", "qwen3-8b",
                "qwq", "deepseek", "gemma4", "gemma-4", "thinking", "reason", "inkling",
            )
        )

    def set_loop_detector_profile(self, profile: str) -> dict[str, Any]:
        val = validate_loop_detector_profile(profile)
        self.loop_detector_profile = "pooled_multilang" if val == "auto" else val
        return {"loop_detector_profile": self.loop_detector_profile}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        self.dpo_scale = validate_dpo_scale(scale)
        return {
            "dpo_scale": self.dpo_scale,
            "supports_live_dpo_scale": False,
            "mode": "unavailable",
            "note": "PyTorch Transformers playground backend (no live DPO LoRA attached)",
        }

    def invalidate_cache_ids(self, brick_ids: Sequence[str]) -> None:
        with self._lock:
            for bid in brick_ids:
                self._bricks.pop(str(bid), None)
                self._brick_meta.pop(str(bid), None)

    def reset_last_alloc(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Layer-0 KVBackendAdapter Protocol Implementation (13 Methods)
    # ------------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        ac = self.arch_capabilities
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "rope_remount": True,
            "shared_vram_fork": True,
            "physical_vram_map": True,
            "kv_page_tokens": ac.page_tokens,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "supports_kv_bricks_list": True,
            "supports_kv_offload": True,
            "ram_warm_supported": True,
            "nvme_cold_supported": False,
            "supports_loop_telemetry": False,
            "supports_live_dpo_scale": False,
            "dpo_scale": self.dpo_scale,
            "dpo_scale_mode": "unavailable",
            "dpo_scale_note": "PyTorch/Transformers playground backend",
            "arch": ac.to_dict(),
        }

    def health(self) -> dict[str, Any]:
        loaded = self._model is not None and self._tokenizer is not None
        return {
            "live": True,
            "loaded": loaded,
            "adapter": self.name,
            "model_id": self.default_model,
            "endpoint": f"pytorch://{self._device or self.device_pref}/{self.default_model}",
            "capabilities": self.capabilities(),
            "gpu_metrics": {},
        }

    def list_engine_bricks(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for hid, payload in self._bricks.items():
                meta = self._brick_meta.get(hid, {})
                items.append({
                    "brick_id": hid,
                    "logical_id": meta.get("logical_id", hid),
                    "n_tokens": payload.n_tokens,
                    "orig_pos_offset": payload.orig_pos_offset,
                    "tier": payload.tier,
                    "state_stripped": payload.state_stripped,
                    "bytes": _brick_nbytes(payload),
                    "body_sha": meta.get("body_sha", ""),
                    "primer_sha": meta.get("primer_sha", ""),
                })
        return {"supported": True, "status": 200, "bricks": items, "count": len(items)}

    def vram_map(self) -> dict[str, Any]:
        ac = self.arch_capabilities
        page_tokens = max(1, ac.page_tokens)
        with self._lock:
            vram_bytes = sum(_brick_nbytes(b) for b in self._bricks.values() if b.tier == "vram")
            ram_bytes = sum(_brick_nbytes(b) for b in self._bricks.values() if b.tier == "ram")
            vram_toks = sum(b.n_tokens for b in self._bricks.values() if b.tier == "vram")
            total_toks = sum(b.n_tokens for b in self._bricks.values())
            total_pages = sum(max(1, math.ceil(b.n_tokens / page_tokens)) for b in self._bricks.values() if b.tier == "vram")

        gpu_info: dict[str, Any] = {
            "name": "PyTorch CPU",
            "used_mib": None,
            "total_mib": None,
            "util_pct": None,
            "provenance": "derived",
        }
        weights_mib: Optional[float] = None
        try:
            torch = _import_torch()
            if self._model is not None:
                w_bytes = sum(_tensor_nbytes(p) for p in self._model.parameters())
                weights_mib = round(w_bytes / (1024.0 * 1024.0), 1)
            if self._device is not None and self._device.type == "cuda" and torch.cuda.is_available():
                idx = self._device.index or 0
                props = torch.cuda.get_device_properties(idx)
                alloc = torch.cuda.memory_allocated(idx)
                gpu_info = {
                    "name": props.name,
                    "used_mib": round(alloc / (1024.0 * 1024.0), 1),
                    "total_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
                    "util_pct": None,
                    "provenance": "measured",
                }
        except Exception:
            pass

        host_ram = _read_host_meminfo()
        nvme = _read_nvme_disk_usage(DEFAULT_NVME_ROOT, fallback_root=Path.cwd())
        nvme["tbw_24h_bytes"] = self._tbw_tracker.total_24h_bytes()
        nvme["tbw_24h_gb"] = round(nvme["tbw_24h_bytes"] / (1024.0 ** 3), 3)
        nvme["tbw_24h_cap_bytes"] = self._tbw_tracker.cap_bytes
        nvme["tbw_24h_cap_gb"] = round(self._tbw_tracker.cap_bytes / (1024.0 ** 3), 1)
        nvme["tbw_provenance"] = "derived"
        nvme["immutable_only_policy"] = True

        kv_bpt = ac.estimate_kv_bytes_per_token() if hasattr(ac, "estimate_kv_bytes_per_token") else self._arch.estimate_kv_bytes_per_token()
        kv_bpp = ac.kv_bytes_per_page or (kv_bpt * page_tokens)
        vram_mib = round(vram_bytes / (1024.0 * 1024.0), 3)
        ram_mib = round(ram_bytes / (1024.0 * 1024.0), 3)

        return {
            "adapter": self.name,
            "gpu": gpu_info,
            "weights_resident_mib": weights_mib,
            "engram_ram_mib": 0.0,
            "runtime_graphs_mib": 0.0,
            "runtime_unaccounted_mib": None,
            "kv_arena_mib": vram_mib,
            "active_mounted_bus_mib": vram_mib,
            "cached_kv_mib": vram_mib,
            "snapshot_backing_mib": 0.0,
            "active_inflight_mib": 0.0,
            "free_kv_mib": None,
            "kv_bytes_per_page": kv_bpp,
            "kv_page_tokens": page_tokens,
            "total_kv_pages": total_pages,
            "free_kv_pages": None,
            "cached_kv_pages": total_pages,
            "snapshot_backing_pages": 0,
            "active_inflight_pages": 0,
            "snapshot_capacity": None,
            "free_snapshots": None,
            "snapshot_slots": {"free": None, "capacity": None, "used": 0, "provenance": "derived"},
            "cached_checkpoints": len(self._views),
            "active_requests": 0,
            "free_request_slots": 1,
            "host_cache_mib": ram_mib,
            "host_ram": host_ram,
            "helios_cgroup": {"pid": None, "cgroup_path": None, "used_mib": None, "cap_mib": None, "swap_cap_bytes": None, "provenance": "unavailable"},
            "nvme": nvme,
            "offload_capabilities": {
                "ram_warm_supported": True,
                "nvme_cold_supported": False,
                "supports_kv_bricks_list": True,
                "supports_kv_offload": True,
                "reason": "PyTorch GPU <-> Host CPU RAM tensor offload",
            },
            "segments": {"gpu_bar": [], "host_ram_bar": []},
            "provenance": {
                "gpu": gpu_info["provenance"],
                "weights": "measured" if weights_mib is not None else "unavailable",
                "arena": "measured",
                "snapshot_slots": "derived",
                "host_ram": host_ram.get("provenance", "unavailable"),
                "helios_cgroup": "unavailable",
                "nvme": nvme.get("provenance", "unavailable"),
                "tbw": "derived",
            },
            "session_alloc": {"tokens": vram_toks, "total_tokens_all_tiers": total_toks, "pages": total_pages},
        }

    def _encode_ids(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        out = self._tokenizer(text, add_special_tokens=add_special_tokens)
        ids = out["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def _chat_frame_parts(self, system_prompt: str = "") -> Optional[tuple[str, str]]:
        """Derive exact `(open_user_prefix, close_user_open_assistant_suffix)` from the model's native chat template.

        Mirrors Helios `render_kvlink_chat_tail` sentinel probing: uses `tokenizer.chat_template`
        when present, falls back to canonical ChatML (`<|im_start|>...<|im_end|>`) for Qwen4/Qwen3.5
        checkpoints whose `tokenizer_config.json` omits the jinja template, and returns `None` on
        raw base models (e.g. Olmicro-base) so plain-text framing works seamlessly there too.
        """
        if hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
            sentinel = "__KVLINK_CHAT_SENTINEL_7F3A__"
            msgs: list[dict[str, str]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": sentinel})
            try:
                rendered = self._tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                rendered = None
            if isinstance(rendered, str):
                idx = rendered.find(sentinel)
                if idx >= 0:
                    return rendered[:idx], rendered[idx + len(sentinel):]
        # Canonical ChatML fallback when tokenizer defines `<|im_start|>` & `<|im_end|>` (e.g. Qwen4-FP8)
        ac = self.arch_capabilities
        if ac.chat_format == "chatml" and hasattr(self._tokenizer, "get_vocab"):
            vocab = self._tokenizer.get_vocab()
            if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
                sys_part = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
                open_prefix = f"{sys_part}<|im_start|>user\n"
                close_suffix = "<|im_end|>\n<|im_start|>assistant\n"
                return open_prefix, close_suffix
        return None

    def _resolve_brick_key(self, brick_id: str) -> Optional[str]:
        if brick_id in self._bricks:
            return brick_id
        pref = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        matches = [k for k in self._bricks if k.startswith(pref)]
        return matches[-1] if matches else None

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """Compile a standalone KV brick in PyTorch (with optional primer slicing per Law #10)."""
        self.ensure_loaded()
        torch = _import_torch()
        t0 = time.perf_counter()

        eff_model = model_id or self.default_model
        b_hash = sha12(body_text)
        m_hash = sha12(eff_model)[:6]
        p_hash = "root" if not primer_text else sha12(primer_text)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        hid = f"{prefix}{b_hash}_{m_hash}_{p_hash}"

        with self._lock:
            if hid in self._bricks:
                payload = self._bricks[hid]
                if payload.tier != "vram":
                    _move_payload_to_device(payload, self._device)
                    payload.tier = "vram"
                meta = dict(self._brick_meta[hid])
                meta["cached"] = True
                meta["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                return meta

            # Encode primer + body cleanly so primer slice boundary matches Slot 0 verbatim (Law #10).
            # When the model provides a chat_template (Llama-3-Instruct, Qwen-Instruct, Inkling TMLv0),
            # frame Slot 0 / primer inside the exact open-user header so Instruct models stop cleanly on EOS.
            chat_frame = self._chat_frame_parts(system_prompt)
            prefix_ids: list[int] = []
            if primer_text:
                if chat_frame is not None:
                    full_primer = f"{chat_frame[0]}{primer_text}"
                    prefix_ids = self._encode_ids(full_primer, add_special_tokens=False)
                else:
                    full_primer = f"{system_prompt}\n{primer_text}" if system_prompt else primer_text
                    prefix_ids = self._encode_ids(full_primer, add_special_tokens=True)
            elif chat_frame is not None:
                prefix_ids = self._encode_ids(chat_frame[0], add_special_tokens=False)
            elif system_prompt:
                prefix_ids = self._encode_ids(system_prompt + "\n", add_special_tokens=True)

            body_ids = self._encode_ids(body_text, add_special_tokens=(len(prefix_ids) == 0))
            if not body_ids:
                body_ids = self._encode_ids("\n", add_special_tokens=False) or [0]

            # Align primer and body to QSA compression group size (`kpool=4`) when model uses
            # compressed sparse attention (e.g. Qwen4) so every brick slices cleanly on group bounds!
            eff_cfg = getattr(getattr(self._model, "config", None), "text_config", getattr(self._model, "config", None))
            kpool = int(getattr(eff_cfg, "indexer_compress_ratio", 1) or 1)
            if kpool > 1:
                pad_tok_list = self._encode_ids(" ", add_special_tokens=False) or [0]
                pad_tok = int(pad_tok_list[0])
                if primer_text and prefix_ids and (len(prefix_ids) % kpool != 0):
                    prefix_ids = prefix_ids + [pad_tok] * (kpool - (len(prefix_ids) % kpool))
                if primer_text:
                    if len(body_ids) % kpool != 0:
                        body_ids = body_ids + [pad_tok] * (kpool - (len(body_ids) % kpool))
                else:
                    total_pre = len(prefix_ids) + len(body_ids)
                    if total_pre % kpool != 0:
                        body_ids = body_ids + [pad_tok] * (kpool - (total_pre % kpool))

            if primer_text:
                full_ids = prefix_ids + body_ids
                slice_start = len(prefix_ids)
                orig_pos_offset = len(prefix_ids)
                stored_ids = list(body_ids)
            else:
                full_ids = prefix_ids + body_ids
                slice_start = 0
                orig_pos_offset = 0
                stored_ids = list(full_ids)

            t_fwd0 = time.perf_counter()
            input_t = torch.tensor([full_ids], dtype=torch.long, device=self._device)
            pos_t = torch.arange(len(full_ids), dtype=torch.long, device=self._device).unsqueeze(0)
            extract_kwargs: dict[str, Any] = {
                "input_ids": input_t,
                "position_ids": pos_t,
                "use_cache": True,
            }
            # Preserve full pre-window KV during extraction on sliding-window architectures (e.g. Gemma 4)
            # so `k[:, :, slice_start:, :]` always aligns cleanly with `[primer | body]` even past `sliding_window`!
            ltypes_ext = getattr(eff_cfg, "layer_types", None)
            if ltypes_ext and any(t == "sliding_attention" for t in ltypes_ext):
                try:
                    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]
                    ext_cache = DynamicCache(config=eff_cfg)
                    for _lyr in getattr(ext_cache, "layers", ()):
                        if hasattr(_lyr, "activate_past_recording"):
                            _lyr.activate_past_recording()
                    extract_kwargs["past_key_values"] = ext_cache
                except Exception:
                    pass
            with torch.no_grad():
                out = self._model(**extract_kwargs)
            extract_ms = (time.perf_counter() - t_fwd0) * 1000.0

            out_cache = _get_output_cache(out)
            if out_cache is not None and self._cache_cls is None:
                self._cache_cls = type(out_cache)
            raw_pairs = _extract_kv_pairs_from_cache(out_cache)
            rec_state, loc_state = _extract_hybrid_state_from_cache(
                out_cache,
                slice_start=slice_start,
                compress_ratio=kpool,
            )
            sliced_pairs: list[Optional[tuple[Any, Any]]] = []
            for pair in raw_pairs:
                if pair is None:
                    sliced_pairs.append(None)
                else:
                    k, v = pair
                    k_len = int(k.shape[-2])
                    # SWA layers (`DynamicSlidingWindowLayer`) crop K/V to `sliding_window - 1`
                    # when `len(full_ids) >= sliding_window`; slice from the tail so body tokens survive!
                    eff_slice = slice_start if k_len >= len(full_ids) else max(0, k_len - len(stored_ids))
                    sliced_pairs.append((
                        k[:, :, eff_slice:, :].detach().contiguous(),
                        v[:, :, eff_slice:, :].detach().contiguous(),
                    ))

            payload = BrickKVPayload(
                brick_id=hid,
                token_ids=stored_ids,
                orig_pos_offset=orig_pos_offset,
                kv_layers=sliced_pairs,
                recurrent_state=rec_state,
                local_state=loc_state,
                primer_tokens=len(prefix_ids) if primer_text else 0,
                tier="vram",
                state_stripped=False,
                meta={
                    "logical_id": brick_id,
                    "body_sha": b_hash,
                    "primer_sha": p_hash,
                    "body_text": body_text,
                    "system_prompt": system_prompt,
                },
            )
            page_tokens = max(1, self.arch_capabilities.page_tokens)
            pages = max(1, math.ceil(payload.n_tokens / page_tokens))
            nbytes = _brick_nbytes(payload)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            meta_out = {
                "helios_brick_id": hid,
                "logical_id": brick_id,
                "tokens": payload.n_tokens,
                "pages": pages,
                "bytes": nbytes,
                "orig_pos_offset": orig_pos_offset,
                "primer_tokens": payload.primer_tokens,
                "tokens_provenance": "measured",
                "pages_provenance": "derived",
                "extract_ms": round(extract_ms, 3),
                "wall_ms": wall_ms,
                "body_sha": b_hash,
                "primer_sha": p_hash,
                "model_id": eff_model,
                "tier": "vram",
                "cached": False,
                "arch_id": self.arch_capabilities.arch_id,
            }
            self._bricks[hid] = payload
            self._brick_meta[hid] = meta_out
            return dict(meta_out)

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """In-place mid-bus brick edit: evicts old revision and re-encodes ONLY this brick."""
        t0 = time.perf_counter()
        self.evict_brick(brick_id)
        out = self.extract_brick(
            brick_id,
            body_text,
            system_prompt=system_prompt,
            primer_text=primer_text,
            model_id=model_id,
        )
        return {**out, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3), "kind": "patch"}

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        """Move bricks from active device (VRAM) into Host CPU RAM (`0` VRAM attention cost)."""
        tgt = str(target or "ram").strip().lower()
        if tgt == "nvme":
            if not immutable:
                raise ValueError("NVMe offload strictly requires immutable=True")
            return {
                "ok": False,
                "status": 501,
                "supported": False,
                "error": "TransformersKVAdapter currently supports target='ram' offload (GPU <-> CPU RAM)",
            }
        t0 = time.perf_counter()
        moved: list[str] = []
        moved_bytes = 0
        with self._lock:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    continue
                payload = self._bricks[key]
                if strip_state:
                    payload.recurrent_state = None
                    payload.local_state = None
                    payload.state_stripped = True
                _move_payload_to_device(payload, "cpu")
                payload.tier = "ram"
                if key in self._brick_meta:
                    self._brick_meta[key]["tier"] = "ram"
                moved.append(key)
                moved_bytes += _brick_nbytes(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "status": 200,
            "target": "ram",
            "offloaded": moved,
            "count": len(moved),
            "bytes": moved_bytes,
            "elapsed_ms": elapsed_ms,
            "strip_state": bool(strip_state),
        }

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        """DMA-reload offloaded bricks from Host CPU RAM back to active compute device (0 prefill!)."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        reloaded: list[str] = []
        reloaded_bytes = 0
        with self._lock:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    continue
                payload = self._bricks[key]
                _move_payload_to_device(payload, self._device)
                payload.tier = "vram"
                if key in self._brick_meta:
                    self._brick_meta[key]["tier"] = "vram"
                reloaded.append(key)
                reloaded_bytes += _brick_nbytes(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "status": 200,
            "reloaded": reloaded,
            "count": len(reloaded),
            "bytes": reloaded_bytes,
            "elapsed_ms": elapsed_ms,
        }

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]:
        del brick_id, kvb3_path, primer_hash_hex, state_stripped
        return {
            "ok": False,
            "status": 501,
            "supported": False,
            "error": "Binary KVB3 O_DIRECT registration targets Helios / llama.cpp backends",
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        """Evict a brick (by exact handle or logical prefix) from live memory."""
        full_prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        with self._lock:
            keys = [k for k in self._bricks if k == brick_id or k.startswith(full_prefix)]
            for k in keys:
                self._bricks.pop(k, None)
                self._brick_meta.pop(k, None)
            rem = len(self._bricks)
        return {
            "ok": True,
            "status": 200,
            "prefix": full_prefix,
            "evicted": len(keys),
            "remaining": rem,
        }

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        *,
        apply_positional_relocation: bool = True,
    ) -> dict[str, Any]:
        """Validate & assemble a mounted KV bus view over `brick_ids` (resolving VRAM-active bricks)."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        with self._lock:
            resolved_keys: list[str] = []
            payloads: list[BrickKVPayload] = []
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    raise KeyError(f"Brick {bid!r} is not extracted in TransformersKVAdapter")
                p = self._bricks[key]
                if p.tier != "vram":
                    raise RuntimeError(
                        f"Brick {bid!r} is offloaded to {p.tier!r}; call reload_bricks([{bid!r}]) before mounting"
                    )
                resolved_keys.append(key)
                payloads.append(p)

            _, _, _, telemetry = self._arch.compose_bricks(
                payloads,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
                device=self._device,
            )
            compose_ms = (time.perf_counter() - t0) * 1000.0
            self._last_compose_ms = compose_ms
            total_toks = int(telemetry.get("total_tokens", 0))
            page_tokens = max(1, self.arch_capabilities.page_tokens)
            total_pages = max(1, math.ceil(total_toks / page_tokens)) if total_toks > 0 else 0

            ckpt_sig = f"{'|'.join(resolved_keys)}|{compose_mode}|{gamma:.4f}|{int(apply_positional_relocation)}"
            ckpt_id = f"tf_ckpt_{hashlib.sha256(ckpt_sig.encode('utf-8')).hexdigest()[:12]}"
            self._views[ckpt_id] = _MountedView(
                checkpoint_id=ckpt_id,
                brick_ids=resolved_keys,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
                total_tokens=total_toks,
                compose_ms=compose_ms,
                telemetry=telemetry,
            )
        return {
            "checkpoint_id": ckpt_id,
            "compose_ms": round(compose_ms, 3),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "total_tokens": total_toks,
            "total_pages": total_pages,
            "io_mode": "pytorch-kvlink",
            "arch_id": self.arch_capabilities.arch_id,
            "positional_strategy": self.arch_capabilities.positional_strategy.value,
            "needs_key_rotation": self.arch_capabilities.needs_key_rotation,
            "rotated_bricks": telemetry.get("rotated_bricks", 0),
            "brick_spans": telemetry.get("brick_spans", []),
        }

    def _get_or_build_bos_sink_brick(self, system_prompt: str = "") -> BrickKVPayload:
        """Build/cache a tiny `pos=0` BOS + open-user-header attention-sink brick.

        Prevents attention-sink collapse whenever a caller (e.g. Studio single-file Law #7)
        mounts a primer-sliced brick (`orig_pos_offset > 0`) at Slot 0 without a `T0` root brick.
        """
        key = sha12(system_prompt or "__default_sink__")
        cached = self._sink_cache.get(key)
        if cached is not None:
            return cached
        torch = _import_torch()
        chat_frame = self._chat_frame_parts(system_prompt)
        if chat_frame is not None:
            sink_ids = self._encode_ids(chat_frame[0], add_special_tokens=False)
        else:
            sink_text = f"{system_prompt}\n" if system_prompt else "\n"
            sink_ids = self._encode_ids(sink_text, add_special_tokens=True)
        if not sink_ids:
            bos = getattr(self._tokenizer, "bos_token_id", None)
            sink_ids = [int(bos)] if isinstance(bos, int) else [0]
        eff_cfg_s = getattr(getattr(self._model, "config", None), "text_config", getattr(self._model, "config", None))
        kpool_s = int(getattr(eff_cfg_s, "indexer_compress_ratio", 1) or 1)
        if kpool_s > 1 and (len(sink_ids) % kpool_s) != 0:
            rem = kpool_s - (len(sink_ids) % kpool_s)
            if callable(getattr(self._tokenizer, "decode", None)):
                from kvlink.bpe_seam import BpeValidPagePadder

                padder = BpeValidPagePadder(
                    lambda s: self._encode_ids(s, add_special_tokens=False),
                    lambda ids: self._tokenizer.decode(list(ids), skip_special_tokens=False),
                )
                sink_ids = list(sink_ids) + padder.build_pad_tokens(sink_ids, rem)
            else:
                pad_cand = self._encode_ids("#", add_special_tokens=False) or self._encode_ids(" ", add_special_tokens=False)
                pad_tok = pad_cand[0] if pad_cand else int(getattr(self._tokenizer, "eos_token_id", None) or 0)
                sink_ids = list(sink_ids) + [pad_tok] * rem
        inp = torch.tensor([sink_ids], dtype=torch.long, device=self._device)
        pos = torch.arange(len(sink_ids), dtype=torch.long, device=self._device).unsqueeze(0)
        with torch.no_grad():
            out = self._model(input_ids=inp, position_ids=pos, use_cache=True)
        sink_cache = _get_output_cache(out)
        pairs = [
            (p[0].detach().contiguous(), p[1].detach().contiguous()) if p is not None else None
            for p in _extract_kv_pairs_from_cache(sink_cache)
        ]
        rec_state, loc_state = _extract_hybrid_state_from_cache(sink_cache, slice_start=0, compress_ratio=kpool_s)
        sink = BrickKVPayload(
            brick_id=f"__bos_sink_{key}",
            token_ids=list(sink_ids),
            orig_pos_offset=0,
            kv_layers=pairs,
            recurrent_state=rec_state,
            local_state=loc_state,
            primer_tokens=0,
            tier="vram",
        )
        self._sink_cache[key] = sink
        return sink

    def _assemble_live_cache(
        self,
        *,
        brick_ids: Optional[Sequence[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        apply_positional_relocation: Optional[bool] = None,
    ) -> tuple[Any, int, float, dict[str, Any]]:
        t0 = time.perf_counter()
        resolved_ids: list[str] = []
        eff_mode = compose_mode
        eff_gamma = gamma
        eff_reloc = True if apply_positional_relocation is None else bool(apply_positional_relocation)
        if brick_ids:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    raise KeyError(f"Brick {bid!r} is not extracted")
                resolved_ids.append(key)
        elif checkpoint_id and checkpoint_id in self._views:
            v = self._views[checkpoint_id]
            resolved_ids = list(v.brick_ids)
            eff_mode = v.compose_mode
            eff_gamma = v.gamma
            if apply_positional_relocation is None:
                eff_reloc = v.apply_positional_relocation

        if not resolved_ids:
            return None, 0, 0.0, {"total_tokens": 0, "n_bricks": 0}

        payloads = []
        for key in resolved_ids:
            p = self._bricks[key]
            if p.tier != "vram":
                raise RuntimeError(f"Brick {key!r} is offloaded in {p.tier!r}; reload before querying")
            payloads.append(p)

        # Attention-sink guard: if Slot 0 is a primer-sliced brick (`orig_pos_offset > 0`),
        # prepend the model's exact `pos=0` BOS + open-user header so RoPE attention never collapses!
        if payloads and payloads[0].orig_pos_offset > 0 and (
            self._arch.capabilities().needs_key_rotation or self._chat_frame_parts("") is not None
        ):
            sys_p = str(payloads[0].meta.get("system_prompt") or "")
            payloads = [self._get_or_build_bos_sink_brick(sys_p), *payloads]

        composed_kv, composed_rec, composed_loc, telemetry = self._arch.compose_bricks(
            payloads,
            compose_mode=eff_mode,
            gamma=eff_gamma,
            apply_positional_relocation=eff_reloc,
            device=self._device,
        )
        cache = _build_dynamic_cache(
            composed_kv,
            recurrent_state=composed_rec,
            local_state=composed_loc,
            cache_cls=self._cache_cls,
            model_config=getattr(self._model, "config", None),
            compose_mode=eff_mode,
            total_tokens=int(telemetry.get("total_tokens", 0)),
        )
        compose_ms = (time.perf_counter() - t0) * 1000.0
        return cache, int(telemetry.get("total_tokens", 0)), compose_ms, telemetry

    def _render_tail_ids(self, messages: Sequence[dict[str, Any]], *, tail_only: bool) -> list[int]:
        """Encode query tail messages cleanly without re-emitting mounted bricks."""
        if not messages:
            return self._encode_ids("\n", add_special_tokens=False)
        chat_frame = self._chat_frame_parts("")
        if tail_only and chat_frame is not None:
            non_sys = [m for m in messages if str(m.get("role") or "user") != "system"]
            if non_sys:
                # Flatten any multi-turn tail cleanly into the open user frame + native assistant suffix
                parts = []
                for m in non_sys:
                    role = str(m.get("role") or "user")
                    txt = str(m.get("content") or "")
                    if role == "user":
                        parts.append(txt)
                    else:
                        parts.append(f"\n[{role}] {txt}")
                user_text = "\n".join(parts)
                return self._encode_ids(f"{user_text}{chat_frame[1]}", add_special_tokens=False)
        if not tail_only and hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
            try:
                ids = self._tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if isinstance(ids, dict) and "input_ids" in ids:
                    ids = ids["input_ids"]
                return [int(x) for x in ids]
            except Exception:
                pass
        chunks: list[str] = []
        for msg in messages:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "")
            if tail_only and role == "system":
                continue
            if role == "user":
                chunks.append(f"\nUser: {content}\nAssistant:")
            elif role == "assistant":
                chunks.append(f" {content}\n")
            else:
                chunks.append(f"\n[{role}] {content}\n")
        tail_text = "".join(chunks) or "\nAssistant:"
        return self._encode_ids(tail_text, add_special_tokens=False)

    def get_tail_logits(
        self,
        tail_text: str,
        *,
        brick_ids: Optional[Sequence[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        apply_positional_relocation: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run a single forward pass on `tail_text` over the mounted KV bus and return final-token logits.

        Ideal for exact KL divergence / Gold-vs-Linked-vs-Ugly-Twin verification in tests and notebooks.
        """
        self.ensure_loaded()
        torch = _import_torch()
        with self._lock:
            cache, n_linked, compose_ms, telemetry = self._assemble_live_cache(
                brick_ids=brick_ids,
                checkpoint_id=checkpoint_id,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
            )
            tail_ids = self._encode_ids(tail_text, add_special_tokens=(n_linked == 0))
            if not tail_ids:
                tail_ids = [0]
            t_fwd = time.perf_counter()
            inp = torch.tensor([tail_ids], dtype=torch.long, device=self._device)
            n_tail = len(tail_ids)
            pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=self._device).unsqueeze(0)
            attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=self._device)
            kwargs: dict[str, Any] = {
                "input_ids": inp,
                "position_ids": pos,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if cache is not None:
                kwargs["past_key_values"] = cache
                if not (self._cache_cls is not None and "Olmicro" in self._cache_cls.__name__):
                    kwargs["cache_position"] = pos[0]
            with torch.no_grad():
                out = self._model(**kwargs)
            fwd_ms = (time.perf_counter() - t_fwd) * 1000.0
            last_logits = out.logits[:, -1, :].detach().float().cpu()
            return {
                "logits": last_logits,
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
                "compose_ms": round(compose_ms, 3),
                "forward_ms": round(fwd_ms, 3),
                "telemetry": telemetry,
            }

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        apply_positional_relocation: bool = True,
        raw_tail_text: Optional[str] = None,
        enforce_64k_floor: Optional[bool] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream tokens directly from the live assembled PyTorch KV cache (0 re-prefill of mounted bricks!)."""
        del model_id, dpo_scale, loop_detector_profile
        self.ensure_loaded()
        torch = _import_torch()

        should_floor = self.is_thinking_model if enforce_64k_floor is None else bool(enforce_64k_floor)
        eff_max = enforce_thinking_max_tokens(max_tokens) if should_floor else max(1, int(max_tokens))

        t0 = time.perf_counter()
        with self._lock:
            cache, n_linked, compose_ms, telemetry = self._assemble_live_cache(
                brick_ids=brick_ids,
                checkpoint_id=checkpoint_id,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
            )
            if raw_tail_text is not None:
                tail_ids = self._encode_ids(raw_tail_text, add_special_tokens=(n_linked == 0))
            else:
                tail_ids = self._render_tail_ids(messages or [], tail_only=(tail_only or n_linked > 0))
            if not tail_ids:
                tail_ids = [0]

            eos_ids: set[int] = set()
            eff_cfg_gen = getattr(getattr(self._model, "config", None), "text_config", getattr(self._model, "config", None))
            for raw_eos in (
                getattr(self._tokenizer, "eos_token_id", None),
                getattr(getattr(self._model, "config", None), "eos_token_id", None),
                getattr(eff_cfg_gen, "eos_token_id", None),
                getattr(getattr(self._model, "generation_config", None), "eos_token_id", None),
            ):
                if isinstance(raw_eos, int):
                    eos_ids.add(raw_eos)
                elif isinstance(raw_eos, (list, tuple, set)):
                    eos_ids.update(int(x) for x in raw_eos if x is not None)

            n_tail = len(tail_ids)
            inp = torch.tensor([tail_ids], dtype=torch.long, device=self._device)
            pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=self._device).unsqueeze(0)
            attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=self._device)
            kwargs: dict[str, Any] = {
                "input_ids": inp,
                "position_ids": pos,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if cache is not None:
                kwargs["past_key_values"] = cache
                if not (self._cache_cls is not None and "Olmicro" in self._cache_cls.__name__):
                    kwargs["cache_position"] = pos[0]

            with torch.no_grad():
                out = self._model(**kwargs)
            live_cache = _get_output_cache(out)
            cur_len = n_linked + n_tail
            max_pos = getattr(eff_cfg_gen, "max_position_embeddings", None)
            if isinstance(max_pos, int) and max_pos > 0:
                eff_max = max(0, min(eff_max, max_pos - cur_len))

            first_t = time.perf_counter()
            ttft_ms = (first_t - t0) * 1000.0
            yield {
                "type": "ttft",
                "ttft_ms": round(ttft_ms, 2),
                "compose_ms": round(compose_ms, 3),
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
            }

            ac = self.arch_capabilities
            in_think = False
            if ac.thinking_open:
                try:
                    tail_suffix = self._tokenizer.decode(tail_ids[-8:], skip_special_tokens=False)
                    open_pos = tail_suffix.rfind(ac.thinking_open)
                    close_pos = tail_suffix.rfind(ac.thinking_close) if ac.thinking_close else -1
                    if open_pos >= 0 and open_pos > close_pos:
                        in_think = True
                except Exception:
                    pass
            think_toks = 0
            gen_ids: list[int] = []
            finish_reason = "length"
            tag_buf = ""
            # Rolling-window O(1) incremental token decoder (eliminates O(N^2) decode over 64k tokens!)
            _win = 8

            next_logits = out.logits[:, -1, :]
            for _ in range(eff_max):
                nxt = _sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
                if nxt in eos_ids:
                    finish_reason = "stop"
                    break
                prev_win = gen_ids[-_win:]
                gen_ids.append(nxt)
                cur_win = prev_win + [nxt]
                if prev_win:
                    p_txt = self._tokenizer.decode(prev_win, skip_special_tokens=False)
                    c_txt = self._tokenizer.decode(cur_win, skip_special_tokens=False)
                    delta = c_txt[len(p_txt):] if c_txt.startswith(p_txt) else self._tokenizer.decode([nxt], skip_special_tokens=False)
                else:
                    delta = self._tokenizer.decode([nxt], skip_special_tokens=False)

                if ac.thinking_open or ac.thinking_close:
                    tag_buf += delta
                    while tag_buf:
                        if not in_think and ac.thinking_open:
                            idx_o = tag_buf.find(ac.thinking_open)
                            if idx_o >= 0:
                                pre = tag_buf[:idx_o]
                                if pre:
                                    yield {"type": "content", "delta": pre}
                                in_think = True
                                tag_buf = tag_buf[idx_o + len(ac.thinking_open):]
                                continue
                            keep = max(len(ac.thinking_open) - 1, 0)
                            if len(tag_buf) > keep:
                                emit_c = tag_buf[:-keep] if keep else tag_buf
                                tag_buf = tag_buf[-keep:] if keep else ""
                                yield {"type": "content", "delta": emit_c}
                            break
                        elif in_think and ac.thinking_close:
                            idx_c = tag_buf.find(ac.thinking_close)
                            if idx_c >= 0:
                                pre_t = tag_buf[:idx_c]
                                if pre_t:
                                    think_toks += 1
                                    yield {"type": "think", "delta": pre_t, "tokens": think_toks}
                                in_think = False
                                tag_buf = tag_buf[idx_c + len(ac.thinking_close):]
                                continue
                            keep = max(len(ac.thinking_close) - 1, 0)
                            if len(tag_buf) > keep:
                                emit_t = tag_buf[:-keep] if keep else tag_buf
                                tag_buf = tag_buf[-keep:] if keep else ""
                                think_toks += 1
                                yield {"type": "think", "delta": emit_t, "tokens": think_toks}
                            break
                        else:
                            if in_think:
                                think_toks += 1
                                yield {"type": "think", "delta": tag_buf, "tokens": think_toks}
                            else:
                                yield {"type": "content", "delta": tag_buf}
                            tag_buf = ""
                            break
                elif delta:
                    yield {"type": "content", "delta": delta}

                step_inp = torch.tensor([[nxt]], dtype=torch.long, device=self._device)
                step_pos = torch.tensor([[cur_len]], dtype=torch.long, device=self._device)
                attn_mask = torch.ones((1, cur_len + 1), dtype=torch.long, device=self._device)
                step_kwargs: dict[str, Any] = {
                    "input_ids": step_inp,
                    "position_ids": step_pos,
                    "attention_mask": attn_mask,
                    "past_key_values": live_cache,
                    "use_cache": True,
                }
                if not (self._cache_cls is not None and "Olmicro" in self._cache_cls.__name__):
                    step_kwargs["cache_position"] = step_pos[0]
                with torch.no_grad():
                    out = self._model(**step_kwargs)
                live_cache = _get_output_cache(out)
                next_logits = out.logits[:, -1, :]
                cur_len += 1

            # Flush any trailing buffered characters held back for partial-tag matching
            if tag_buf:
                if in_think:
                    think_toks += 1
                    yield {"type": "think", "delta": tag_buf, "tokens": think_toks}
                else:
                    yield {"type": "content", "delta": tag_buf}
                tag_buf = ""

            t_end = time.perf_counter()
            gen_s = max(1e-4, t_end - first_t)
            comp_toks = len(gen_ids)
            yield {
                "type": "done",
                "ttft_ms": round(ttft_ms, 2),
                "compose_ms": round(compose_ms, 3),
                "wall_s": round(t_end - t0, 3),
                "prompt_tokens": n_linked + n_tail,
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
                "completion_tokens": comp_toks,
                "think_tokens": think_toks,
                "decode_tps": round(comp_toks / gen_s, 1),
                "finish_reason": finish_reason,
                "cutoff": finish_reason == "length",
                "max_tokens": eff_max,
                "dpo_scale": self.dpo_scale,
                "dpo_scale_applied": False,
                "dpo_scale_mode": "unavailable",
                "arch_id": ac.arch_id,
                "telemetry": telemetry,
            }

    def generate_text(
        self,
        prompt: str,
        *,
        brick_ids: Optional[list[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        apply_positional_relocation: bool = True,
        enforce_64k_floor: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Convenience synchronous helper for notebooks, scripts, and tests."""
        think_parts: list[str] = []
        content_parts: list[str] = []
        done: dict[str, Any] = {}
        for ev in self.stream_completion(
            raw_tail_text=prompt,
            brick_ids=brick_ids,
            checkpoint_id=checkpoint_id,
            compose_mode=compose_mode,
            gamma=gamma,
            max_tokens=max_new_tokens,
            temperature=temperature,
            apply_positional_relocation=apply_positional_relocation,
            enforce_64k_floor=enforce_64k_floor,
        ):
            et = ev.get("type")
            if et == "think":
                think_parts.append(str(ev.get("delta") or ""))
            elif et == "content":
                content_parts.append(str(ev.get("delta") or ""))
            elif et == "done":
                done = ev
        return {
            "text": "".join(content_parts),
            "thinking": "".join(think_parts),
            **done,
        }


def create_transformers_adapter(
    model_name_or_path: str,
    *,
    arch_id: Optional[str] = None,
    device: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = False,
) -> TransformersKVAdapter:
    """Factory used by `kvlink.studio.server` (`--adapter transformers`) and HF Spaces."""
    return TransformersKVAdapter(
        model_name_or_path=model_name_or_path,
        arch_id=arch_id,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
